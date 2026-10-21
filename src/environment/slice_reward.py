"""Reward functions for the multi-slice environment.

Slice-aware reward (proposed method), per slot t; s indexes eMBB (e), URLLC (u), mMTC (m):

  U_e = served_e / min(available_e, L_e)  eMBB bits sent relative to what could
                                           reasonably be sent: the deliverable bits,
                                           capped at the nominal per-slot load L_e
                                           (so a large backlog does not make U_e ~ 0;
                                           backlog is penalised separately by Q)     [0, 1]
  U_u = completed_u / resolved_u           URLLC packets delivered among those that
                                           were completed or lost (deadline or
                                           buffer overflow) in this slot              [0, 1]
  U_m = completed_m / resolved_m           same delivery ratio for mMTC, whose SLO is
                                           delivery (delay-tolerant); its backlog is
                                           penalised through Q                        [0, 1]
        (a ratio with an empty denominator is defined as 1: nothing to serve)
  Q   = mean_s backlog_s / buffer_s         mean buffer occupancy across slices        [0, 1]
  D   = (deadline violations_u + overflow drops_u) / nominal URLLC packets per slot
  F   = 1 - Jain(U_e, U_u, U_m)            inter-slice unfairness                    [0, 2/3]
  S   = 0.5 * sum_s |share_s(t) - share_s(t-1)|   allocation instability            [0, 1]
  P   = mean_i (P_i - P_min) / (P_max - P_min)    normalised power                   [0, 1]

  r_t = (w_e U_e + w_u U_u + w_m U_m) / (w_e + w_u + w_m)
        - lambda_q Q - lambda_d D - lambda_f F - lambda_s S - beta P

These are SOFT penalties: a weighted reward does not guarantee any SLO.

Paper Eq. 16 reward (original DT-DDPG), applied to the queueing model with
k_i := bits available to UE i in the slot (backlog + arrivals):
  L_i = min(L_cap, T_proc + k_i / R_i)  (L_i = T_proc when k_i = 0)
  r_t = -sum L_i - lambda sum|B_i - B_i^prev| - gamma sum|e_i| - beta sum P_i
"""

from __future__ import annotations

import numpy as np

from src.traffic.queues import SlotQueueStats

EMBB, URLLC, MMTC = 0, 1, 2


def jain_index(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=float)
    denominator = x.size * np.sum(x**2)
    return float(np.sum(x) ** 2 / denominator) if denominator > 0 else 1.0


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 1e-9 else 1.0


def slice_service_ratios(stats: SlotQueueStats, slice_of_user: np.ndarray, nominal_load_bits: np.ndarray) -> np.ndarray:
    def total(arr, s):
        return float(np.sum(arr[slice_of_user == s]))

    def delivery_ratio(s):
        lost = total(stats.deadline_violations, s) + total(stats.overflow_dropped_packets, s)
        completed = total(stats.completed_packets, s)
        return _ratio(completed, completed + lost)

    reference = min(total(stats.available_bits, EMBB), float(nominal_load_bits[EMBB]))
    u_e = min(1.0, _ratio(total(stats.served_bits, EMBB), reference))
    return np.array([u_e, delivery_ratio(URLLC), delivery_ratio(MMTC)])


def slice_reward_components(
    stats: SlotQueueStats, slice_of_user: np.ndarray, shares: np.ndarray, previous_shares: np.ndarray,
    power_fraction: np.ndarray, nominal_load_bits: np.ndarray, nominal_urllc_packets: float, cfg: dict,
    buffer_bits: np.ndarray,
) -> dict[str, float]:
    ratios = slice_service_ratios(stats, slice_of_user, nominal_load_bits)
    backlog = np.array([np.sum(stats.backlog_bits[slice_of_user == s]) for s in range(3)])
    capacity = np.array([np.sum(buffer_bits[slice_of_user == s]) for s in range(3)])
    queue = float(np.mean(np.minimum(1.0, backlog / capacity)))
    mask_u = slice_of_user == URLLC
    lost_u = float(np.sum(stats.deadline_violations[mask_u]) + np.sum(stats.overflow_dropped_packets[mask_u]))
    weights = np.array([cfg["w_embb"], cfg["w_urllc"], cfg["w_mmtc"]], dtype=float)
    return {
        "utility_embb": float(ratios[EMBB]),
        "utility_urllc": float(ratios[URLLC]),
        "utility_mmtc": float(ratios[MMTC]),
        "weighted_utility": float(np.dot(weights, ratios) / weights.sum()),
        "queue_penalty": queue,
        "deadline_penalty": lost_u / max(nominal_urllc_packets, 1e-9),
        "fairness_penalty": 1.0 - jain_index(ratios),
        "stability_penalty": 0.5 * float(np.sum(np.abs(np.asarray(shares) - np.asarray(previous_shares)))),
        "power_penalty": float(np.mean(power_fraction)),
    }


def slice_reward(components: dict[str, float], cfg: dict) -> float:
    return float(
        components["weighted_utility"]
        - cfg["lambda_queue"] * components["queue_penalty"]
        - cfg["lambda_deadline"] * components["deadline_penalty"]
        - cfg["lambda_fairness"] * components["fairness_penalty"]
        - cfg["lambda_stability"] * components["stability_penalty"]
        - cfg["beta_power"] * components["power_penalty"]
    )


def paper_reward_components(
    stats: SlotQueueStats, rates_bps: np.ndarray, bandwidth_hz: np.ndarray, previous_bandwidth_hz: np.ndarray,
    power_w: np.ndarray, sync_error_bits: np.ndarray, sync_error_unit_bits: float, cfg: dict,
) -> dict[str, float]:
    k = stats.available_bits
    rates = np.asarray(rates_bps, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        transmission = np.where(rates > 0, k / np.maximum(rates, 1e-300), np.inf)
    latency = np.where(k > 0, np.minimum(cfg["latency_cap_s"], cfg["processing_delay_s"] + transmission), cfg["processing_delay_s"])
    return {
        "latency_term": float(np.sum(latency)),
        "bandwidth_change_term": float(cfg["bandwidth_change_weight"] * np.sum(np.abs(bandwidth_hz - previous_bandwidth_hz)) / cfg["bandwidth_change_unit_hz"]),
        "sync_error_term": float(cfg["sync_error_weight"] * np.sum(np.abs(sync_error_bits)) / sync_error_unit_bits),
        "power_term": float(cfg["power_weight"] * np.sum(power_w) / cfg["power_unit_w"]),
        "mean_latency_s": float(np.mean(latency)),
    }


def paper_reward(components: dict[str, float]) -> float:
    return -float(components["latency_term"] + components["bandwidth_change_term"]
                  + components["sync_error_term"] + components["power_term"])
