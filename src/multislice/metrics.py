"""Calculate per-slice and network metrics for one simulation step."""

from math import isfinite
from typing import Sequence

from .slices import SliceType
from .users import User


def _mean(values: list[float], default: float = 0.0) -> float:
    return sum(values) / len(values) if values else default


def calculate_step_metrics(
    users: Sequence[User],
    offered_mbps: Sequence[float],
    served_mbps: Sequence[float],
    latency_ms: Sequence[float],
    deadline_missed: Sequence[bool],
    *,
    previous_latency_ms: Sequence[float] | None = None,
    bandwidth_utilization: float = 0.0,
    power_utilization: float = 0.0,
) -> dict:
    """Calculate metrics from per-user values for one simulation step.

    URLLC reliability is the fraction of active URLLC users served before their
    deadline. mMTC connectivity is successful active devices divided by all
    mMTC devices; packet delivery rate is divided by active mMTC devices.
    """

    count = len(users)
    if count == 0:
        raise ValueError("At least one user is required.")

    arrays = {
        "offered_mbps": offered_mbps,
        "served_mbps": served_mbps,
        "latency_ms": latency_ms,
        "deadline_missed": deadline_missed,
    }
    if previous_latency_ms is not None:
        arrays["previous_latency_ms"] = previous_latency_ms

    for name, values in arrays.items():
        if len(values) != count:
            raise ValueError(f"{name} must have one value per user.")

    numeric_values = [*offered_mbps, *served_mbps, *latency_ms]
    if previous_latency_ms is not None:
        numeric_values.extend(previous_latency_ms)
    if any(
        not isfinite(float(value)) or float(value) < 0.0
        for value in numeric_values
    ):
        raise ValueError(
            "Traffic, service, and latency values must be finite and non-negative."
        )

    for name, value in (
        ("bandwidth_utilization", bandwidth_utilization),
        ("power_utilization", power_utilization),
    ):
        if not isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1.")

    def indices_for(slice_type: SliceType) -> list[int]:
        return [
            index
            for index, user in enumerate(users)
            if user.slice_type == slice_type
        ]

    embb_indices = indices_for(SliceType.EMBB)
    urllc_indices = indices_for(SliceType.URLLC)
    mmtc_indices = indices_for(SliceType.MMTC)

    embb_active = [i for i in embb_indices if offered_mbps[i] > 0.0]
    urllc_active = [i for i in urllc_indices if offered_mbps[i] > 0.0]
    mmtc_active = [i for i in mmtc_indices if offered_mbps[i] > 0.0]

    embb_jitter = []
    if previous_latency_ms is not None:
        embb_jitter = [
            abs(latency_ms[i] - previous_latency_ms[i])
            for i in embb_active
        ]

    urllc_misses = [bool(deadline_missed[i]) for i in urllc_active]
    urllc_violation_rate = _mean(
        [float(missed) for missed in urllc_misses]
    )
    urllc_reliability = _mean(
        [
            float(not missed and served_mbps[i] > 0.0)
            for i, missed in zip(urllc_active, urllc_misses)
        ],
        default=1.0,
    )

    mmtc_delivered = [
        i for i in mmtc_active if served_mbps[i] > 0.0
    ]
    mmtc_delivery_rate = (
        len(mmtc_delivered) / len(mmtc_active)
        if mmtc_active
        else 1.0
    )
    mmtc_connectivity = (
        len(mmtc_delivered) / len(mmtc_indices)
        if mmtc_indices
        else 1.0
    )

    total_served = sum(served_mbps)
    squared_served = sum(rate * rate for rate in served_mbps)
    fairness = (
        total_served * total_served / (count * squared_served)
        if squared_served > 0.0
        else 0.0
    )

    return {
        "embb": {
            "throughput_mbps": sum(
                served_mbps[i] for i in embb_indices
            ),
            "latency_ms": _mean(
                [latency_ms[i] for i in embb_active]
            ),
            "jitter_ms": _mean(embb_jitter),
        },
        "urllc": {
            "latency_ms": _mean(
                [latency_ms[i] for i in urllc_active]
            ),
            "deadline_violation_rate": urllc_violation_rate,
            "reliability": urllc_reliability,
        },
        "mmtc": {
            "connectivity": mmtc_connectivity,
            "access_delay_ms": _mean(
                [latency_ms[i] for i in mmtc_delivered]
            ),
            "packet_delivery_rate": mmtc_delivery_rate,
        },
        "network": {
            "bandwidth_utilization": bandwidth_utilization,
            "power_utilization": power_utilization,
            "fairness": fairness,
        },
    }
