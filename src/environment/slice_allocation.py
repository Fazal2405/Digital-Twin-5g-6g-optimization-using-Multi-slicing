"""Action-to-allocation mappings for the multi-slice network.

Two-level mapping used by the proposed method and the rule-based baselines:

1. inter-slice: non-negative slice shares (summing to 1) -> integer RB budgets
   per slice by largest-remainder rounding, so sum_s RB_s == total RBs exactly;
2. intra-slice: a fixed, transparent scheduler divides each slice's RBs among
   its users using only Digital-Twin information:
     need_i = ceil(min(backlog_i + D_i, buffer_i) / bits_per_RB_i)
   * deadline slices (URLLC): earliest-deadline-first (largest head-of-line
     age first), each user up to its need;
   * other slices: proportional to need, capped at need.
   RBs left after all needs are met are spread proportionally to the EMA
   demand D_i (a hedge against prediction error). They count as allocated but
   are only "used" if they actually carry traffic.

The original DT-DDPG keeps its own per-UE mapping (``decode_original_action``):
the first M actor outputs are bandwidth preferences, the next M are powers,
exactly as in src/environment/action_mapping.py, followed by the shared RB
projection (Eq. 11).
"""

from __future__ import annotations

import numpy as np

from src.digital_twin.slice_twin import TwinView
from src.network.multislice import MultiSliceNetwork, SliceAllocation

NUM_SLICES = 3


def largest_remainder(weights: np.ndarray, total: int) -> np.ndarray:
    """Integer split of ``total`` proportional to non-negative ``weights`` (sums to total)."""
    w = np.maximum(np.asarray(weights, dtype=float), 0.0)
    if total <= 0:
        return np.zeros(w.size, dtype=int)
    if w.sum() <= 0:
        w = np.ones(w.size)
    exact = w / w.sum() * total
    base = np.floor(exact).astype(int)
    spare = total - base.sum()
    if spare:
        base[np.argsort(-(exact - base), kind="stable")[:spare]] += 1
    return base


def shares_from_action(raw: np.ndarray, mapping: str = "linear", softmax_scale: float = 3.0) -> np.ndarray:
    """Map actor outputs in [-1, 1] to slice shares.

    linear  (original): share ∝ (a + 1)/2. A small share such as 5% needs a ≈ -0.9,
            at the edge of tanh's range, where exploration noise of ±0.05 changes
            the share by roughly ±50% and gradients are small.
    softmax (change 2): share = softmax(scale · a). Shares are set by differences
            of actor outputs, so 92 / 5 / 3% sits in the middle of the range
            (output gaps ≈ 1) and ±0.05 noise changes a share by ≈ ±15%.
    """
    a = np.clip(np.asarray(raw, dtype=float), -1.0, 1.0)
    if mapping == "linear":
        preferences = (a + 1.0) / 2.0 + 1e-6
        return preferences / preferences.sum()
    if mapping == "softmax":
        logits = softmax_scale * a
        weights = np.exp(logits - logits.max())
        return weights / weights.sum()
    raise ValueError(f"unknown share mapping {mapping!r}")


def slice_rb_need(network: MultiSliceNetwork, view: TwinView, power_w: np.ndarray) -> np.ndarray:
    """Twin-estimated RBs each slice needs this slot: the scheduler's per-user need
    ceil(min(backlog + D_i, buffer) / bits_per_RB), summed per slice."""
    per_rb = bits_per_rb(network, view, power_w)
    expected = np.minimum(view.backlog_bits + view.demand_bits_per_slot, network.queues.buffer_bits)
    need = np.ceil(expected / per_rb - 1e-9)
    return np.array([need[network.slice_of_user == s].sum() for s in range(NUM_SLICES)], dtype=float)


def power_from_action(raw: np.ndarray, network: MultiSliceNetwork) -> np.ndarray:
    fraction = (np.clip(np.asarray(raw, dtype=float), -1.0, 1.0) + 1.0) / 2.0
    return network.min_power_w + fraction * (network.max_power_w - network.min_power_w)


def bits_per_rb(network: MultiSliceNetwork, view: TwinView, power_w: np.ndarray) -> np.ndarray:
    one_rb = np.ones(network.M, dtype=int)
    return np.maximum(network.rates(one_rb, power_w, view.gains) * network.dt_s, 1.0)


def schedule_within_slices(network: MultiSliceNetwork, view: TwinView, slice_rbs: np.ndarray, power_w: np.ndarray) -> np.ndarray:
    rbs = np.zeros(network.M, dtype=int)
    per_rb = bits_per_rb(network, view, power_w)
    buffer_bits = network.queues.buffer_bits
    expected = np.minimum(view.backlog_bits + view.demand_bits_per_slot, buffer_bits)
    need = np.ceil(expected / per_rb - 1e-9).astype(int)
    for s in range(NUM_SLICES):
        users = np.flatnonzero(network.slice_of_user == s)
        budget = int(slice_rbs[s])
        if budget <= 0 or users.size == 0:
            continue
        user_need = need[users]
        if network.deadline_slots[users[0]] > 0:
            given = np.zeros(users.size, dtype=int)
            order = np.lexsort((-user_need, -view.hol_age_slots[users]))   # oldest head-of-line first
            left = budget
            for k in order:
                take = min(user_need[k], left)
                given[k] = take
                left -= take
                if left == 0:
                    break
        else:
            if user_need.sum() <= budget:
                given = user_need.copy()
            else:
                given = np.minimum(largest_remainder(user_need, budget), user_need)
        leftover = budget - int(given.sum())
        if leftover > 0:
            given += largest_remainder(view.demand_bits_per_slot[users] + 1e-9, leftover)
        rbs[users] = given
    return rbs


def slice_allocation(network: MultiSliceNetwork, view: TwinView, shares: np.ndarray, slice_power_w: np.ndarray) -> SliceAllocation:
    shares = np.asarray(shares, dtype=float)
    if shares.shape != (NUM_SLICES,) or np.any(shares < 0) or not np.isclose(shares.sum(), 1.0):
        raise ValueError("slice shares must be 3 non-negative values summing to 1")
    power = np.asarray(slice_power_w, dtype=float)[network.slice_of_user]
    slice_rbs = largest_remainder(shares, network.total_rbs)
    rbs = schedule_within_slices(network, view, slice_rbs, power)
    return network.validate_rbs(rbs, power)


def decode_original_action(network: MultiSliceNetwork, raw: np.ndarray) -> SliceAllocation:
    """Original DT-DDPG mapping (2M outputs) with the shared Eq. 11 projection."""
    action = np.clip(np.asarray(raw, dtype=float), -1.0, 1.0)
    if action.shape != (2 * network.M,):
        raise ValueError(f"expected action shape ({2 * network.M},)")
    weights = (action[: network.M] + 1.0) / 2.0 + 1e-6
    bandwidth = network.total_bandwidth_hz * weights / weights.sum()
    power = network.min_power_w + (action[network.M:] + 1.0) / 2.0 * (network.max_power_w - network.min_power_w)
    return network.project(bandwidth, power)
