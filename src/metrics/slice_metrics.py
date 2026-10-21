"""Episode-level evaluation metrics for the multi-slice network.

All metrics are computed from physical (actual) outcomes, never from Digital
Twin predictions. Definitions (units in brackets):

throughput_mbps[_<slice>]   delivered bits / episode duration                          [Mb/s]
spectral_efficiency         delivered bits / (total bandwidth * duration)               [b/s/Hz]
resource_utilization        sum_t sum_i RB_i(t) * min(1, served_i / capacity_i) / (T * RB_total)
                            = fraction of RB-slots that actually carried traffic        [0, 1]
allocated_fraction          sum_t sum_i RB_i(t) / (T * RB_total)                        [0, 1]
mean_delay_ms_<slice>       mean delay of packets completed in the episode              [ms]
p95_delay_ms_<slice>        95th percentile of the same                                 [ms]
delay_std_ms_embb           standard deviation of eMBB packet delay (jitter proxy)      [ms]
urllc_violation_rate        (deadline drops + overflow drops) / (completed + those drops), URLLC [0, 1]
delivery_ratio_<slice>      completed / (completed + dropped) packets; packets still queued at the
                            end of the episode are excluded and reported separately   [0, 1]
drop_rate_<slice>           dropped packets / offered packets                           [0, 1]
mean_queue_kbit_<slice>     time-average slice backlog                                  [kbit]
served_fraction_<slice>     delivered bits / offered bits                               [0, 1]
mmtc_served_devices         fraction of mMTC devices that offered >= 1 packet and had >= 1 delivered
slo_met_<slice>             1 if the slice met its SLO (configured thresholds) in this episode
slice_fairness_jain         Jain index of the three served_fraction / (1 - violation) satisfaction ratios
"""

from __future__ import annotations

import numpy as np

from src.network.multislice import SliceSnapshot

SLICE_NAMES = ("embb", "urllc", "mmtc")


class EpisodeMetrics:
    def __init__(self, slice_of_user: np.ndarray, total_rbs: int, slot_seconds: float, total_bandwidth_hz: float, slo: dict):
        self.slice_of_user = slice_of_user
        self.total_rbs = total_rbs
        self.dt = slot_seconds
        self.bandwidth = total_bandwidth_hz
        self.slo = slo
        M = slice_of_user.size
        self.slots = 0
        self.served = np.zeros(M)
        self.offered = np.zeros(M)
        self.offered_packets = np.zeros(M)
        self.completed = np.zeros(M)
        self.deadline_drops = np.zeros(M)
        self.overflow_drops = np.zeros(M)
        self.used_rb_slots = 0.0
        self.allocated_rb_slots = 0.0
        self.backlog_sum = np.zeros(3)
        self.delays = {name: [] for name in SLICE_NAMES}
        self.final_queued_packets = 0

    def record(self, snap: SliceSnapshot) -> None:
        q, rbs = snap.queue, snap.allocation.rbs
        self.slots += 1
        self.served += q.served_bits
        self.offered += q.offered_bits
        self.offered_packets += q.offered_packets
        self.completed += q.completed_packets
        self.deadline_drops += q.deadline_violations
        self.overflow_drops += q.overflow_dropped_packets
        capacity = snap.rates_bps * self.dt
        with np.errstate(divide="ignore", invalid="ignore"):
            busy = np.where(capacity > 0, np.minimum(1.0, q.served_bits / np.maximum(capacity, 1e-300)), 0.0)
        self.used_rb_slots += float(np.sum(rbs * busy))
        self.allocated_rb_slots += float(np.sum(rbs))
        for s, name in enumerate(SLICE_NAMES):
            users = np.flatnonzero(self.slice_of_user == s)
            self.backlog_sum[s] += float(np.sum(q.backlog_bits[users]))
            for i in users:
                if q.completed_delay_slots[i].size:
                    self.delays[name].extend(q.completed_delay_slots[i].tolist())

    def summary(self) -> dict[str, float]:
        duration = self.slots * self.dt
        out: dict[str, float] = {
            "throughput_mbps": float(self.served.sum() / duration / 1e6),
            "spectral_efficiency": float(self.served.sum() / (self.bandwidth * duration)),
            "resource_utilization": self.used_rb_slots / (self.slots * self.total_rbs),
            "allocated_fraction": self.allocated_rb_slots / (self.slots * self.total_rbs),
        }
        satisfaction = []
        for s, name in enumerate(SLICE_NAMES):
            m = self.slice_of_user == s
            served, offered = self.served[m].sum(), self.offered[m].sum()
            completed = self.completed[m].sum()
            dropped = self.deadline_drops[m].sum() + self.overflow_drops[m].sum()
            delays_ms = np.asarray(self.delays[name], dtype=float) * self.dt * 1e3
            out[f"throughput_mbps_{name}"] = float(served / duration / 1e6)
            out[f"served_fraction_{name}"] = float(served / offered) if offered > 0 else 1.0
            out[f"delivery_ratio_{name}"] = float(completed / (completed + dropped)) if completed + dropped > 0 else 1.0
            out[f"drop_rate_{name}"] = float(dropped / self.offered_packets[m].sum()) if self.offered_packets[m].sum() > 0 else 0.0
            out[f"mean_delay_ms_{name}"] = float(delays_ms.mean()) if delays_ms.size else float("nan")
            out[f"p95_delay_ms_{name}"] = float(np.percentile(delays_ms, 95)) if delays_ms.size else float("nan")
            out[f"mean_queue_kbit_{name}"] = float(self.backlog_sum[s] / self.slots / 1e3)
            if name == "embb":
                out["delay_std_ms_embb"] = float(delays_ms.std()) if delays_ms.size else float("nan")
            if name == "urllc":
                out["urllc_violation_rate"] = 1.0 - out["delivery_ratio_urllc"]
                satisfaction.append(1.0 - out["urllc_violation_rate"])
            else:
                satisfaction.append(out[f"served_fraction_{name}"])
            if name == "mmtc":
                active = self.offered_packets[m] > 0
                ok = self.completed[m] > 0
                out["mmtc_served_devices"] = float(np.sum(active & ok) / max(np.sum(active), 1))
        sat = np.asarray(satisfaction)
        out["slice_fairness_jain"] = float(sat.sum() ** 2 / (3 * np.sum(sat**2))) if np.sum(sat**2) > 0 else 1.0
        out["slo_met_embb"] = float(out["served_fraction_embb"] >= self.slo["embb_min_served_fraction"]
                                    and out["p95_delay_ms_embb"] <= self.slo["embb_max_p95_delay_ms"])
        out["slo_met_urllc"] = float(out["urllc_violation_rate"] <= self.slo["urllc_max_violation_rate"])
        out["slo_met_mmtc"] = float(out["delivery_ratio_mmtc"] >= self.slo["mmtc_min_delivery_ratio"])
        return out
