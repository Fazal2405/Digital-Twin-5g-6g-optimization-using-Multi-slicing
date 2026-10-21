"""Digital Twin for the multi-slice network.

Information boundary (enforced by construction and tested):
  * physical network  : true gains, true arrivals, true queue contents (hidden);
  * Digital Twin      : MeasurementReport at each synchronization (every
                        ``sync_interval_slots``), the allocations it applied
                        (control information it issued itself), and static
                        configuration (slice traffic profiles, radio params);
  * offline evaluation: the environment may compare twin predictions with the
                        physical state for logging only; never fed to agents.

At a synchronization the twin applies paper Eq. 13 (e_i = observed - predicted
traffic) and Eq. 12 (EMA traffic prediction), corrects the FBS track with the
shared ``KalmanFilter3D`` (Eqs. 3-4), and adopts the reported CSI and queues.
Between synchronizations it predicts:
  * FBS position with the Kalman filter;
  * channel gain: path loss at the predicted distance times a fading factor
    that relaxes toward its unit mean as rho^(2n) (Gauss-Markov fading);
  * queues: backlog + EMA arrivals - predicted service of the applied allocation;
  * URLLC head-of-line age: +1 per slot while backlog is predicted.

With ``predict=False`` the twin degenerates to "hold the last report" (no
prediction, no EMA, e_i = 0), used for the no-DT-prediction ablation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.channel.rician import path_gain
from src.digital_twin.kalman import KalmanFilter3D
from src.metrics import shannon_rates_bps
from src.network.geometry import distances_3d
from src.network.multislice import MeasurementReport, MultiSliceNetwork, SliceAllocation


@dataclass
class TwinView:
    """The only network state an agent or scheduler may observe."""

    slot: int
    slots_since_sync: int
    synchronized: bool
    gains: np.ndarray
    backlog_bits: np.ndarray
    demand_bits_per_slot: np.ndarray     # D_i, Eq. 12
    sync_error_bits_per_slot: np.ndarray # e_i, Eq. 13 (last measured)
    hol_age_slots: np.ndarray
    ue_positions_m: np.ndarray
    fbs_position_m: np.ndarray


class SliceDigitalTwin:
    def __init__(self, network: MultiSliceNetwork, predict: bool = True):
        # Static parameters only; the twin keeps no reference to the network's
        # dynamic state or random streams.
        cfg = network.config
        self.predict = predict
        self.M = network.M
        self.dt_s = network.dt_s
        self.slice_of_user = network.slice_of_user.copy()
        self.deadline_slots = network.deadline_slots.copy()
        self.buffer_bits = network.queues.buffer_bits.copy()
        self.rho = network.fading_correlation
        self.fc = cfg["channel"]["carrier_frequency_hz"]
        self.ple = cfg["channel"]["path_loss_exponent"]
        rb_hz, noise = network.rb_bandwidth_hz, network.noise_psd_w_per_hz
        nf, interference = cfg["channel"]["noise_figure_db"], cfg["channel"]["interference_w"]
        self._rates = lambda rbs, power, gains: shannon_rates_bps(rbs * rb_hz, power, gains, noise, nf, interference)
        tw = cfg["digital_twin"]
        self.sync_interval = int(tw["sync_interval_slots"])
        self.alpha = float(tw["traffic_ema_alpha"])
        self.kf = KalmanFilter3D(self.dt_s, tw["position_measurement_std_m"], tw["fbs_process_std_mps2"])
        load = network.nominal_load_bits_per_slot()
        per_user = {name: load[name] / cfg["slices"][name]["num_users"] for name in load}
        names = ("embb", "urllc", "mmtc")
        self.nominal_demand = np.array([per_user[names[s]] for s in self.slice_of_user])
        self.view: TwinView | None = None

    # ----------------------------------------------------------------- sync
    def reset(self, report: MeasurementReport) -> TwinView:
        self.kf.reset(report.fbs_position_m, np.zeros(3))
        self._fading_at_sync = self._fading_factor(report.csi_estimate, report.ue_positions_m, report.fbs_position_m)
        demand = self.nominal_demand.copy() if self.predict else np.zeros(self.M)
        self.view = TwinView(
            slot=report.slot, slots_since_sync=0, synchronized=True, gains=report.csi_estimate.copy(),
            backlog_bits=report.backlog_bits.copy(), demand_bits_per_slot=demand,
            sync_error_bits_per_slot=np.zeros(self.M), hol_age_slots=report.hol_age_slots.copy(),
            ue_positions_m=report.ue_positions_m.copy(), fbs_position_m=report.fbs_position_m.copy(),
        )
        return self.view

    def sync_due(self, slot: int) -> bool:
        return slot % self.sync_interval == 0

    def advance(self, slot: int, applied: SliceAllocation, report: MeasurementReport | None) -> TwinView:
        """Move the twin to ``slot`` after ``applied`` was used in that slot.

        ``report`` must be given exactly on synchronization slots.
        """
        if self.view is None:
            raise RuntimeError("reset() first")
        if (report is not None) != self.sync_due(slot):
            raise ValueError("a measurement report must be supplied exactly on synchronization slots")
        v = self.view
        fbs_pred, _ = self.kf.predict()
        if report is not None:
            observed = report.arrived_bits_since_last / report.slots_since_last         # k_hat_i
            if self.predict:
                error = observed - v.demand_bits_per_slot                               # Eq. 13
                demand = self.alpha * observed + (1.0 - self.alpha) * v.demand_bits_per_slot  # Eq. 12
            else:
                error, demand = np.zeros(self.M), observed
            fbs, _ = self.kf.update(report.fbs_position_m)
            self._fading_at_sync = self._fading_factor(report.csi_estimate, report.ue_positions_m, report.fbs_position_m)
            self.view = TwinView(
                slot=slot, slots_since_sync=0, synchronized=True, gains=report.csi_estimate.copy(),
                backlog_bits=report.backlog_bits.copy(), demand_bits_per_slot=demand, sync_error_bits_per_slot=error,
                hol_age_slots=report.hol_age_slots.copy(), ue_positions_m=report.ue_positions_m.copy(),
                fbs_position_m=fbs if self.predict else report.fbs_position_m.copy(),
            )
            return self.view
        n = v.slots_since_sync + 1
        if not self.predict:
            self.view = TwinView(**{**v.__dict__, "slot": slot, "slots_since_sync": n, "synchronized": False})
            return self.view
        distances = distances_3d(fbs_pred, v.ue_positions_m)
        relax = self.rho ** (2 * n)
        fading = relax * self._fading_at_sync + (1.0 - relax)
        gains = np.maximum(path_gain(distances, self.fc, self.ple) * fading, np.finfo(float).tiny)
        capacity = self._rates(applied.rbs, applied.power_w, gains) * self.dt_s
        available = np.minimum(v.backlog_bits + v.demand_bits_per_slot, self.buffer_bits)
        backlog = np.maximum(available - capacity, 0.0)
        has_deadline = self.deadline_slots > 0
        hol = np.where(backlog > 0, v.hol_age_slots + 1, 0)
        hol = np.where(has_deadline, np.minimum(hol, np.maximum(self.deadline_slots - 1, 0)), hol)
        self.view = TwinView(
            slot=slot, slots_since_sync=n, synchronized=False, gains=gains, backlog_bits=backlog,
            demand_bits_per_slot=v.demand_bits_per_slot, sync_error_bits_per_slot=v.sync_error_bits_per_slot,
            hol_age_slots=hol.astype(int), ue_positions_m=v.ue_positions_m, fbs_position_m=fbs_pred,
        )
        return self.view

    def _fading_factor(self, csi: np.ndarray, ue_positions: np.ndarray, fbs_position: np.ndarray) -> np.ndarray:
        large_scale = path_gain(distances_3d(fbs_position, ue_positions), self.fc, self.ple)
        return csi / large_scale
