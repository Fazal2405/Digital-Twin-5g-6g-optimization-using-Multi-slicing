"""Physical multi-slice network: slot-level queues, correlated fading, mobility.

Reuses the shared core: 3D geometry (Eq. 1), Rician path loss / K factor
(Eq. 2, now with temporal correlation), Shannon rate (Eq. 8), bounded FBS and
UE mobility, dBm conversion, and RB projection (Eq. 11).

Exogenous randomness is split into dedicated streams spawned from one scenario
seed (placement, mobility, each slice's traffic, fading, measurement noise).
None of these streams is touched by allocation decisions, so two methods run on
the same scenario seed face identical traffic, channels and mobility.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.channel.correlated import GaussMarkovRicianChannel, jakes_correlation
from src.metrics import shannon_rates_bps
from src.mobility import move_fbs_toward, move_ues_with_reflection
from src.network.geometry import distances_3d
from src.network.simulator import dbm_to_watts, project_to_resource_blocks
from src.traffic.queues import MultiUserPacketQueues, SlotQueueStats
from src.traffic.slice_traffic import SLICES, MultiSliceTraffic

STREAMS = ("placement", "mobility", "embb", "urllc", "mmtc", "fading", "measurement")


def scenario_streams(seed: int) -> dict[str, np.random.Generator]:
    children = np.random.SeedSequence(int(seed)).spawn(len(STREAMS))
    return {name: np.random.default_rng(child) for name, child in zip(STREAMS, children)}


@dataclass
class SliceAllocation:
    rbs: np.ndarray          # integer RBs per user
    power_w: np.ndarray      # per-user transmit power


@dataclass
class MeasurementReport:
    """What the physical network reports to the Digital Twin at a synchronization.

    Only current/past quantities, measured with configured noise. It never
    contains future arrivals or future channel values.
    """

    slot: int
    csi_estimate: np.ndarray          # estimated channel power gain per user
    backlog_bits: np.ndarray
    arrived_bits_since_last: np.ndarray
    slots_since_last: int
    hol_age_slots: np.ndarray
    ue_positions_m: np.ndarray        # measured (noisy)
    fbs_position_m: np.ndarray        # measured (noisy)


@dataclass
class SliceSnapshot:
    slot: int
    ue_positions_m: np.ndarray
    fbs_position_m: np.ndarray
    fbs_velocity_mps: np.ndarray
    distances_m: np.ndarray
    channel_gains: np.ndarray
    allocation: SliceAllocation
    rates_bps: np.ndarray
    queue: SlotQueueStats


class MultiSliceNetwork:
    def __init__(self, config: dict):
        self.config = config
        self.net = config["network"]
        self.ch = config["channel"]
        self.dt_s = float(config["simulation"]["slot_seconds"])
        self.total_rbs = int(self.net["num_resource_blocks"])
        self.total_bandwidth_hz = float(self.net["total_bandwidth_hz"])
        self.rb_bandwidth_hz = self.total_bandwidth_hz / self.total_rbs
        self.bounds = np.asarray(self.net["area_bounds_m"], dtype=float)
        self.min_power_w = float(dbm_to_watts(config["power"]["min_dbm"]))
        self.max_power_w = float(dbm_to_watts(config["power"]["max_dbm"]))
        self.default_power_w = float(dbm_to_watts(config["power"]["default_dbm"]))
        self.noise_psd_w_per_hz = float(dbm_to_watts(self.ch["noise_psd_dbm_per_hz"]))
        rho = self.ch.get("fading_correlation", "auto")
        self.fading_correlation = (
            jakes_correlation(self.net["fbs_speed_mps"], self.ch["carrier_frequency_hz"], self.dt_s)
            if rho == "auto" else float(rho)
        )
        self.slices = config["slices"]
        self.M = sum(int(self.slices[name]["num_users"]) for name in SLICES)
        self.reset(0)

    # ------------------------------------------------------------------ setup
    def reset(self, scenario_seed: int) -> SliceSnapshot:
        self.scenario_seed = int(scenario_seed)
        self._rng = scenario_streams(scenario_seed)
        self.traffic = MultiSliceTraffic(self.slices, self._rng)
        self.slice_of_user = self.traffic.slice_of_user
        deadlines = np.concatenate([
            np.full(self.slices[n]["num_users"], self.slices[n].get("deadline_slots") or 0) for n in SLICES
        ])
        buffers = np.concatenate([np.full(self.slices[n]["num_users"], float(self.slices[n]["buffer_bits"])) for n in SLICES])
        self.deadline_slots = deadlines.astype(int)
        self.queues = MultiUserPacketQueues(self.traffic.packet_bits, self.deadline_slots, buffers)
        xmin, xmax, ymin, ymax = self.bounds
        rng = self._rng["placement"]
        self.ue_positions_m = np.column_stack((
            rng.uniform(xmin, xmax, self.M), rng.uniform(ymin, ymax, self.M), np.full(self.M, self.net["ue_height_m"]),
        ))
        headings = rng.uniform(0.0, 2.0 * np.pi, self.M)
        speeds = rng.uniform(0.0, self.net["ue_max_speed_mps"], self.M)
        self.ue_velocities_mps = np.column_stack((speeds * np.cos(headings), speeds * np.sin(headings), np.zeros(self.M)))
        self.fbs_position_m = np.asarray(self.net["fbs_initial_position_m"], dtype=float).copy()
        self.fbs_velocity_mps = np.zeros(3)
        self.channel = GaussMarkovRicianChannel(
            self.M, self.ch["carrier_frequency_hz"], self.ch["rician_k_factor"], self.ch["path_loss_exponent"],
            self.fading_correlation, self._rng["fading"],
        )
        self.slot = 0
        self._arrived_since_report = np.zeros(self.M)
        self._slots_since_report = 0
        self.distances_m = distances_3d(self.fbs_position_m, self.ue_positions_m)
        self.channel_gains = self.channel.power_gains(self.distances_m)
        empty = self.queues.step(-1, np.zeros(self.M, int), np.zeros(self.M))  # no-op slot to build zeroed stats
        self.queues.reset()
        self.last_snapshot = SliceSnapshot(
            slot=0, ue_positions_m=self.ue_positions_m.copy(), fbs_position_m=self.fbs_position_m.copy(),
            fbs_velocity_mps=self.fbs_velocity_mps.copy(), distances_m=self.distances_m.copy(),
            channel_gains=self.channel_gains.copy(),
            allocation=SliceAllocation(np.zeros(self.M, int), np.full(self.M, self.default_power_w)),
            rates_bps=np.zeros(self.M), queue=empty,
        )
        return self.last_snapshot

    # ------------------------------------------------------------ allocation
    def project(self, bandwidth_hz: np.ndarray, power_w: np.ndarray) -> SliceAllocation:
        """Enforce sum(RB) <= total, RB >= 0 and P_min <= P <= P_max (Eq. 11)."""
        bandwidth = np.asarray(bandwidth_hz, dtype=float)
        power = np.asarray(power_w, dtype=float)
        if bandwidth.shape != (self.M,) or power.shape != (self.M,):
            raise ValueError(f"allocation vectors must have shape ({self.M},)")
        if np.any(~np.isfinite(bandwidth)) or np.any(~np.isfinite(power)):
            raise ValueError("allocation contains non-finite values")
        rbs = project_to_resource_blocks(bandwidth, self.rb_bandwidth_hz, self.total_rbs,
                                         int(self.net.get("minimum_resource_blocks_per_ue", 0)))
        return SliceAllocation(rbs, np.clip(power, self.min_power_w, self.max_power_w))

    def validate_rbs(self, rbs: np.ndarray, power_w: np.ndarray) -> SliceAllocation:
        rbs = np.asarray(rbs)
        if rbs.shape != (self.M,) or np.any(rbs < 0) or rbs.sum() > self.total_rbs:
            raise ValueError("RB allocation must be non-negative with sum <= total RBs")
        return SliceAllocation(rbs.astype(int), np.clip(np.asarray(power_w, dtype=float), self.min_power_w, self.max_power_w))

    def rates(self, rbs: np.ndarray, power_w: np.ndarray, gains: np.ndarray) -> np.ndarray:
        return shannon_rates_bps(rbs * self.rb_bandwidth_hz, power_w, gains, self.noise_psd_w_per_hz,
                                 self.ch["noise_figure_db"], self.ch["interference_w"])

    # ------------------------------------------------------------------ step
    def step(self, allocation: SliceAllocation) -> SliceSnapshot:
        """One slot: exogenous evolution, arrivals, transmission, deadline expiry."""
        allocation = self.validate_rbs(allocation.rbs, allocation.power_w)
        self.slot += 1
        self.ue_positions_m, self.ue_velocities_mps = move_ues_with_reflection(
            self.ue_positions_m, self.ue_velocities_mps, self.dt_s, self.bounds)
        previous = self.fbs_position_m.copy()
        self.fbs_position_m = move_fbs_toward(self.fbs_position_m, np.mean(self.ue_positions_m[:, :2], axis=0),
                                              self.net["fbs_speed_mps"], self.dt_s, self.bounds)
        self.fbs_velocity_mps = (self.fbs_position_m - previous) / self.dt_s
        self.channel.advance()
        self.distances_m = distances_3d(self.fbs_position_m, self.ue_positions_m)
        self.channel_gains = self.channel.power_gains(self.distances_m)
        arrivals = self.traffic.sample()
        rates = self.rates(allocation.rbs, allocation.power_w, self.channel_gains)
        stats = self.queues.step(self.slot, arrivals, rates * self.dt_s)
        self._arrived_since_report += stats.offered_bits
        self._slots_since_report += 1
        self.last_snapshot = SliceSnapshot(
            slot=self.slot, ue_positions_m=self.ue_positions_m.copy(), fbs_position_m=self.fbs_position_m.copy(),
            fbs_velocity_mps=self.fbs_velocity_mps.copy(), distances_m=self.distances_m.copy(),
            channel_gains=self.channel_gains.copy(), allocation=allocation, rates_bps=rates, queue=stats,
        )
        return self.last_snapshot

    def measurement_report(self) -> MeasurementReport:
        """Noisy report of the current state, consumed by the DT at a sync."""
        rng = self._rng["measurement"]
        dt_cfg = self.config["digital_twin"]
        csi = self.channel_gains * 10.0 ** (rng.normal(0.0, dt_cfg["csi_estimation_error_db"], self.M) / 10.0)
        pos_std = dt_cfg["position_measurement_std_m"]
        ue_meas = self.ue_positions_m + np.column_stack((rng.normal(0, pos_std, (self.M, 2)), np.zeros(self.M)))
        fbs_meas = self.fbs_position_m + np.append(rng.normal(0, pos_std, 2), 0.0)
        report = MeasurementReport(
            slot=self.slot, csi_estimate=csi, backlog_bits=self.queues.backlog.copy(),
            arrived_bits_since_last=self._arrived_since_report.copy(), slots_since_last=max(self._slots_since_report, 1),
            hol_age_slots=self.last_snapshot.queue.hol_age_slots.copy(), ue_positions_m=ue_meas, fbs_position_m=fbs_meas,
        )
        self._arrived_since_report[:] = 0.0
        self._slots_since_report = 0
        return report

    def nominal_load_bits_per_slot(self) -> dict[str, float]:
        return self.traffic.mean_bits_per_slot()
