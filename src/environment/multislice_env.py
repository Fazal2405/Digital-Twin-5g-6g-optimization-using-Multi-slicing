"""Multi-slice environment shared by every method.

Per slot:  Digital-Twin view (decision time) -> allocation -> physical slot
(arrivals, correlated channel, transmission, deadline expiry) -> measurement
report on sync slots -> twin advance -> rewards and metrics from the PHYSICAL
outcome (Algorithm 1, step 10).

Method-specific observation/action/reward wrappers:
  * ``SliceAwareAgentEnv``  - proposed multi-slice DT-DDPG (Method B) and its
    no-DT-prediction ablation; 27-dim slice-level state, 6-dim action
    (3 slice shares + 3 slice power levels), slice-aware reward.
  * ``OriginalAgentEnv``    - original DT-DDPG (Method A): the paper's per-UE
    10-feature state (no slice identity, no queue state), 2M per-UE action,
    Eq. 16 reward. It is slice-agnostic by design.
  * ``rule_policies``       - equal split, static load-proportional split and a
    queue-aware priority rule, all mapped through the same scheduler.
Every wrapper drives the same ``MultiSliceEnvironment``, so the physical
scenario (traffic, channel, mobility) depends only on the scenario seed.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from src.digital_twin.slice_twin import SliceDigitalTwin, TwinView
from src.environment.slice_allocation import (
    NUM_SLICES, bits_per_rb, decode_original_action, largest_remainder, power_from_action, shares_from_action,
    slice_allocation, slice_rb_need,
)
from src.environment.slice_reward import (
    paper_reward, paper_reward_components, slice_reward, slice_reward_components,
)
from src.metrics.slice_metrics import SLICE_NAMES, EpisodeMetrics
from src.network.multislice import MultiSliceNetwork, SliceAllocation
from src.network.simulator import dbm_to_watts


class MultiSliceEnvironment:
    def __init__(self, config: dict, twin_prediction: bool = True):
        self.config = config
        self.network = MultiSliceNetwork(config)
        self.twin_prediction = twin_prediction
        self.max_slots = int(config["simulation"]["slots_per_episode"])
        self.reward_cfg = config["reward"]
        load = self.network.nominal_load_bits_per_slot()
        self.nominal_load = np.array([load[name] for name in SLICE_NAMES])
        self.nominal_urllc_packets = (
            config["slices"]["urllc"]["packets_per_slot"] * config["slices"]["urllc"]["num_users"]
        )
        self.sync_error_unit = float(self.nominal_load.sum() / self.network.M)   # mean nominal bits/slot per user
        self.view: TwinView | None = None

    @property
    def M(self) -> int:
        return self.network.M

    def reset(self, scenario_seed: int) -> TwinView:
        self.network.reset(scenario_seed)
        self.twin = SliceDigitalTwin(self.network, predict=self.twin_prediction)
        self.view = self.twin.reset(self.network.measurement_report())
        self.previous_shares = np.full(NUM_SLICES, 1.0 / NUM_SLICES)
        self.previous_bandwidth_hz = np.zeros(self.M)
        self.metrics = EpisodeMetrics(self.network.slice_of_user, self.network.total_rbs, self.network.dt_s,
                                      self.network.total_bandwidth_hz, self.config["slo"])
        self.slot = 0
        return self.view

    def realized_shares(self, rbs: np.ndarray) -> np.ndarray:
        per_slice = np.array([rbs[self.network.slice_of_user == s].sum() for s in range(NUM_SLICES)], dtype=float)
        return per_slice / self.network.total_rbs

    def apply(self, allocation: SliceAllocation) -> tuple[TwinView, bool, dict[str, Any]]:
        if self.view is None:
            raise RuntimeError("reset() first")
        decision_view = self.view
        snap = self.network.step(allocation)
        self.slot = snap.slot
        report = self.network.measurement_report() if self.twin.sync_due(snap.slot) else None
        self.view = self.twin.advance(snap.slot, snap.allocation, report)
        self.metrics.record(snap)
        net, rc = self.network, self.reward_cfg
        shares = self.realized_shares(snap.allocation.rbs)
        power_fraction = (snap.allocation.power_w - net.min_power_w) / (net.max_power_w - net.min_power_w)
        slice_parts = slice_reward_components(
            snap.queue, net.slice_of_user, shares, self.previous_shares, power_fraction, self.nominal_load,
            self.nominal_urllc_packets, rc, net.queues.buffer_bits,
        )
        bandwidth = snap.allocation.rbs * net.rb_bandwidth_hz
        paper_parts = paper_reward_components(
            snap.queue, snap.rates_bps, bandwidth, self.previous_bandwidth_hz, snap.allocation.power_w,
            decision_view.sync_error_bits_per_slot, self.sync_error_unit, rc,
        )
        self.previous_shares = shares
        self.previous_bandwidth_hz = bandwidth
        # Offline-only fidelity log: decision-time twin estimate vs physical truth.
        gain_error_db = float(np.mean(np.abs(10 * np.log10(decision_view.gains / snap.channel_gains))))
        backlog_error_kbit = float(np.mean(np.abs(decision_view.backlog_bits - snap.queue.backlog_start_bits)) / 1e3)
        info = {
            "slot": snap.slot, "synchronized": report is not None, "terminal": False,
            "slice_reward": slice_reward(slice_parts, rc), "paper_reward": paper_reward(paper_parts),
            **{f"r_{k}": v for k, v in slice_parts.items()}, **{f"eq16_{k}": v for k, v in paper_parts.items()},
            **{f"share_{name}": float(shares[s]) for s, name in enumerate(SLICE_NAMES)},
            "twin_gain_error_db": gain_error_db, "twin_backlog_error_kbit": backlog_error_kbit,
            "allocated_rbs": int(snap.allocation.rbs.sum()),
            **{f"backlog_kbit_{name}": float(snap.queue.backlog_bits[net.slice_of_user == s].sum() / 1e3)
               for s, name in enumerate(SLICE_NAMES)},
        }
        return self.view, snap.slot >= self.max_slots, info


# Reward selector for the wrappers. Each method has a default (B: "slice",
# A: "paper"); the other value exists only for the A-vs-B decomposition runs
# (A-SR, B-Eq16), which isolate the reward from the observation/action design.
REWARD_KEYS = {"slice": "slice_reward", "paper": "paper_reward"}


# --------------------------------------------------------------------------- B
class SliceAwareAgentEnv:
    """Proposed method: slice-level state/action, slice-aware reward.

    ``config["proposal"]`` options (defaults = original B):
      share_mapping  "linear" | "softmax"  (change 2, finer lane control)
      need_features  False | True           (change 3, three per-slice RB-need features
                                             appended after the original 27)
      mobility_features True | False        (ablation: False drops the two FBS position features)
    """

    action_dim = 2 * NUM_SLICES

    def __init__(self, config: dict, twin_prediction: bool = True, reward: str = "slice"):
        if reward not in REWARD_KEYS:
            raise ValueError(f"reward must be one of {sorted(REWARD_KEYS)}")
        self.env = MultiSliceEnvironment(config, twin_prediction)
        self.net = self.env.network
        self.reward_key = REWARD_KEYS[reward]    # "paper" only for the B-Eq16 diagnostic
        self.previous_power_levels = np.full(NUM_SLICES, 0.5)
        options = config.get("proposal", {})
        self.share_mapping = str(options.get("share_mapping", "linear"))
        self.share_softmax_scale = float(options.get("share_softmax_scale", 3.0))
        self.need_features = bool(options.get("need_features", False))
        self.mobility_features = bool(options.get("mobility_features", True))
        self.state_dim = (7 * NUM_SLICES + 6 + (NUM_SLICES if self.need_features else 0)
                          - (0 if self.mobility_features else 2))

    def reset(self, scenario_seed: int) -> np.ndarray:
        self.env.reset(scenario_seed)
        self.previous_power_levels = np.full(NUM_SLICES, 0.5)
        return self.observe()

    def observe(self) -> np.ndarray:
        v, net, env = self.env.view, self.net, self.env
        sync_interval = env.config["digital_twin"]["sync_interval_slots"]
        se = bits_per_rb(net, v, np.full(net.M, net.max_power_w)) / (net.rb_bandwidth_hz * net.dt_s)
        features = []
        for s in range(NUM_SLICES):
            users = net.slice_of_user == s
            deadline = net.deadline_slots[users][0]
            hol_scale = deadline if deadline > 0 else 5 * sync_interval
            per_user_nominal = env.nominal_load[s] / users.sum()
            features += [
                v.backlog_bits[users].sum() / net.queues.buffer_bits[users].sum(),   # buffer occupancy
                v.demand_bits_per_slot[users].sum() / env.nominal_load[s],
                se[users].mean() / 15.0,
                float(np.mean(v.backlog_bits[users] > 0)),
                env.previous_shares[s],
                min(5.0, np.mean(np.abs(v.sync_error_bits_per_slot[users])) / per_user_nominal),
                min(1.0, v.hol_age_slots[users].max() / hol_scale),
            ]
        xmin, xmax, ymin, ymax = net.bounds
        features.append(v.slots_since_sync / sync_interval)
        if self.mobility_features:
            features += [(v.fbs_position_m[0] - xmin) / (xmax - xmin), (v.fbs_position_m[1] - ymin) / (ymax - ymin)]
        features += [*self.previous_power_levels]
        if self.need_features:
            # Change 3: RBs each slice needs now (twin estimate at P_max), as a fraction of all RBs.
            need = slice_rb_need(net, v, np.full(net.M, net.max_power_w)) / net.total_rbs
            features += [float(x) for x in np.minimum(need, 2.0)]
        return np.asarray(features, dtype=np.float32)

    def decode(self, action: np.ndarray) -> tuple[SliceAllocation, np.ndarray, np.ndarray]:
        action = np.asarray(action, dtype=float)
        if action.shape != (self.action_dim,):
            raise ValueError(f"expected action shape ({self.action_dim},)")
        shares = shares_from_action(action[:NUM_SLICES], self.share_mapping, self.share_softmax_scale)
        power = power_from_action(action[NUM_SLICES:], self.net)
        return slice_allocation(self.net, self.env.view, shares, power), shares, power

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        allocation, _, _ = self.decode(action)
        self.previous_power_levels = (np.clip(np.asarray(action[NUM_SLICES:]), -1, 1) + 1.0) / 2.0
        _, done, info = self.env.apply(allocation)
        return self.observe(), info[self.reward_key], done, info


# --------------------------------------------------------------------------- A
class OriginalAgentEnv:
    """Original DT-DDPG: per-UE paper state (Eq. 14 + CSI), 2M action, Eq. 16 reward.

    ``twin_prediction=False`` gives the Standalone DDPG baseline: the same agent
    without Digital-Twin prediction (it holds the last measurement report).
    """

    def __init__(self, config: dict, reward: str = "paper", twin_prediction: bool = True):
        if reward not in REWARD_KEYS:
            raise ValueError(f"reward must be one of {sorted(REWARD_KEYS)}")
        self.env = MultiSliceEnvironment(config, twin_prediction=twin_prediction)
        self.net = self.env.network
        self.reward_key = REWARD_KEYS[reward]    # "slice" only for the A-SR diagnostic
        self.state_dim = 10 * self.net.M
        self.action_dim = 2 * self.net.M

    def reset(self, scenario_seed: int) -> np.ndarray:
        self.env.reset(scenario_seed)
        return self.observe()

    def observe(self) -> np.ndarray:
        v, net = self.env.view, self.net
        xmin, xmax, ymin, ymax = net.bounds
        altitude = net.net["fbs_altitude_m"]
        csi_db = 10.0 * np.log10(np.maximum(v.gains, np.finfo(float).tiny))
        unit = self.env.sync_error_unit
        rows = np.column_stack((
            csi_db / 100.0, v.demand_bits_per_slot / unit,
            (v.ue_positions_m[:, 0] - xmin) / (xmax - xmin), (v.ue_positions_m[:, 1] - ymin) / (ymax - ymin),
            v.ue_positions_m[:, 2] / altitude,
            np.full(net.M, (v.fbs_position_m[0] - xmin) / (xmax - xmin)),
            np.full(net.M, (v.fbs_position_m[1] - ymin) / (ymax - ymin)),
            np.full(net.M, v.fbs_position_m[2] / altitude),
            v.sync_error_bits_per_slot / unit, csi_db / 100.0,
        ))
        return rows.astype(np.float32).ravel()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        _, done, info = self.env.apply(decode_original_action(self.net, action))
        return self.observe(), info[self.reward_key], done, info


# ----------------------------------------------------------------- C, D rules
RulePolicy = Callable[[MultiSliceEnvironment], tuple[np.ndarray, np.ndarray]]


def _static_power(env: MultiSliceEnvironment) -> np.ndarray:
    return np.full(NUM_SLICES, float(dbm_to_watts(env.config["baselines"]["static_power_dbm"])))


def equal_split(env: MultiSliceEnvironment) -> tuple[np.ndarray, np.ndarray]:
    """Method C: equal RB share per SLICE (1/3 each), fixed power."""
    return np.full(NUM_SLICES, 1.0 / NUM_SLICES), _static_power(env)


def load_proportional_split(env: MultiSliceEnvironment) -> tuple[np.ndarray, np.ndarray]:
    """Static shares proportional to the configured mean offered load (not realized traffic)."""
    return env.nominal_load / env.nominal_load.sum(), _static_power(env)


def queue_aware_priority(env: MultiSliceEnvironment) -> tuple[np.ndarray, np.ndarray]:
    """Method D: give URLLC, then mMTC, the RBs needed for their twin-estimated
    backlog + expected arrivals; eMBB receives the remainder. Deterministic."""
    power = _static_power(env)
    net, v = env.network, env.view
    per_rb = bits_per_rb(net, v, power[net.slice_of_user])
    expected = np.minimum(v.backlog_bits + v.demand_bits_per_slot, net.queues.buffer_bits)
    rb_demand = expected / per_rb                     # fractional RBs per user
    slice_need = np.array([np.ceil(rb_demand[net.slice_of_user == s].sum() - 1e-9) for s in range(NUM_SLICES)])
    rbs = np.zeros(NUM_SLICES)
    left = float(net.total_rbs)
    for s in (1, 2):                       # URLLC first, then mMTC
        rbs[s] = min(slice_need[s], left)
        left -= rbs[s]
    rbs[0] = left
    return rbs / rbs.sum(), power


RULES: dict[str, RulePolicy] = {
    "Equal split": equal_split,
    "Static load-proportional": load_proportional_split,
    "Queue-aware priority": queue_aware_priority,
}


def run_proportional_fair(env: MultiSliceEnvironment, scenario_seed: int, packet_activation: bool = False) -> tuple[dict, list[dict]]:
    """Proportional Fairness (per user, slice-agnostic), the proposal's PF baseline.

    ``packet_activation=False`` (PF, first version): every user whose expected data
    (estimated backlog + EMA arrivals) is non-zero is "active" and needs at least one
    whole RB. With many mMTC devices this hands whole RBs to devices expecting a
    fraction of a packet: at 120 devices PF gave 98% of RBs to mMTC while only 17% of
    devices held data. ``packet_activation=True`` (PF2): a user is scheduled only when
    its estimated backlog holds at least one whole packet, as a packet scheduler would.

    Each slot, users with data get RBs in proportion to
        (bits one RB would carry for them now) / (their average served bits per slot),
    i.e. good channel now relative to what they usually get, capped at their need.
    RBs left over go to users still below need, then by EMA demand. Fixed power.
    Uses the twin view (gains, backlog, demand) like every other method; the
    average served bits are what the base station itself transmitted.
    """
    env.reset(scenario_seed)
    net = env.network
    alpha = float(env.config["baselines"]["pf_averaging_alpha"])
    power = np.full(net.M, float(dbm_to_watts(env.config["baselines"]["static_power_dbm"])))
    average = np.ones(net.M)
    log = []
    while True:
        v = env.view
        per_rb = bits_per_rb(net, v, power)
        expected = np.minimum(v.backlog_bits + v.demand_bits_per_slot, net.queues.buffer_bits)
        need = np.ceil(expected / per_rb - 1e-9).astype(int)
        if packet_activation:
            need = np.where(v.backlog_bits >= env.network.queues.packet_bits, need, 0)
        weight = np.where(need > 0, per_rb / np.maximum(average, 1.0), 0.0)
        rbs = np.zeros(net.M, dtype=int)
        left = net.total_rbs
        for _ in range(net.M):                       # proportional rounds, capped at need
            open_users = (need - rbs > 0) & (weight > 0)
            if left <= 0 or not open_users.any():
                break
            share = largest_remainder(np.where(open_users, weight, 0.0), left)
            give = np.minimum(share, need - rbs)
            rbs += give
            left -= int(give.sum())
            if give.sum() == 0:
                break
        if left > 0:
            rbs += largest_remainder(v.demand_bits_per_slot + 1e-9, left)
        _, done, info = env.apply(net.validate_rbs(rbs, power))
        served = env.network.last_snapshot.queue.served_bits
        average = (1.0 - alpha) * average + alpha * served
        log.append(info)
        if done:
            return env.metrics.summary(), log


def run_fixed_original_action(env: OriginalAgentEnv, scenario_seed: int) -> tuple[dict, list[dict]]:
    """A-static: the original per-UE decoder with a constant all-zero action
    (equal bandwidth weights, mid-range power), no scheduler, no learning."""
    env.reset(scenario_seed)
    zero, log = np.zeros(env.action_dim, dtype=np.float32), []
    while True:
        _, _, done, info = env.step(zero)
        log.append(info)
        if done:
            return env.env.metrics.summary(), log


def run_rule(env: MultiSliceEnvironment, rule: RulePolicy, scenario_seed: int) -> tuple[dict, list[dict]]:
    env.reset(scenario_seed)
    log = []
    while True:
        shares, power = rule(env)
        _, done, info = env.apply(slice_allocation(env.network, env.view, shares, power))
        log.append(info)
        if done:
            return env.metrics.summary(), log
