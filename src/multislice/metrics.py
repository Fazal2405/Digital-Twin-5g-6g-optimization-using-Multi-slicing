"""Validated metrics for evaluating multi-slice NTN experiments.

All rates are returned as fractions in the inclusive range [0, 1], except
throughput, which is returned in Mbps.  Empty observation sequences produce
0.0 so a simulation step without generated traffic remains measurable.
"""

from __future__ import annotations

from collections.abc import Sequence


def _validate_non_negative(values: Sequence[float], name: str) -> None:
    if any(value < 0.0 for value in values):
        raise ValueError(f"{name} values must be non-negative.")


def _validate_counts(successes: int, attempts: int, metric_name: str) -> None:
    if attempts < 0 or successes < 0:
        raise ValueError(f"{metric_name} counts must be non-negative.")
    if successes > attempts:
        raise ValueError(
            f"{metric_name} successes cannot exceed total attempts."
        )


def throughput_mbps(delivered_bytes: float, duration_s: float) -> float:
    """Return successfully delivered traffic in megabits per second."""

    if delivered_bytes < 0.0:
        raise ValueError("delivered_bytes must be non-negative.")
    if duration_s <= 0.0:
        raise ValueError("duration_s must be positive.")

    return delivered_bytes * 8.0 / 1_000_000.0 / duration_s


def mean_latency_ms(latencies_ms: Sequence[float]) -> float:
    """Return mean packet latency, or 0.0 when no packet was delivered."""

    _validate_non_negative(latencies_ms, "latency")
    return sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0


def jitter_ms(latencies_ms: Sequence[float]) -> float:
    """Return mean absolute difference between consecutive packet latencies."""

    _validate_non_negative(latencies_ms, "latency")
    if len(latencies_ms) < 2:
        return 0.0

    differences = [
        abs(current - previous)
        for previous, current in zip(latencies_ms, latencies_ms[1:])
    ]
    return sum(differences) / len(differences)


def deadline_violation_rate(
    latencies_ms: Sequence[float], deadline_ms: float
) -> float:
    """Return the fraction of packets whose latency is strictly above deadline."""

    _validate_non_negative(latencies_ms, "latency")
    if deadline_ms <= 0.0:
        raise ValueError("deadline_ms must be positive.")
    if not latencies_ms:
        return 0.0

    violations = sum(latency > deadline_ms for latency in latencies_ms)
    return violations / len(latencies_ms)


def reliability(latencies_ms: Sequence[float], deadline_ms: float) -> float:
    """Return the fraction of packets delivered on or before their deadline."""

    return 1.0 - deadline_violation_rate(latencies_ms, deadline_ms)


def connectivity_success_rate(successful_devices: int, attempted_devices: int) -> float:
    """Return mMTC devices that connected successfully divided by attempts."""

    _validate_counts(successful_devices, attempted_devices, "connectivity")
    return successful_devices / attempted_devices if attempted_devices else 0.0


def packet_delivery_rate(delivered_packets: int, generated_packets: int) -> float:
    """Return successfully delivered packets divided by generated packets."""

    _validate_counts(delivered_packets, generated_packets, "packet delivery")
    return delivered_packets / generated_packets if generated_packets else 0.0


def resource_utilization(allocated: float, available: float) -> float:
    """Return the used proportion of a bounded bandwidth or power resource."""

    if available <= 0.0:
        raise ValueError("available resource must be positive.")
    if allocated < 0.0:
        raise ValueError("allocated resource must be non-negative.")
    tolerance = 1e-9 * max(1.0, available)
    if allocated - available > tolerance:
        raise ValueError("allocated resource cannot exceed available resource.")
    return min(allocated / available, 1.0)


def jain_fairness(values: Sequence[float]) -> float:
    """Return Jain's fairness index for user throughputs or allocations."""

    _validate_non_negative(values, "fairness")
    if not values:
        return 0.0

    total = sum(values)
    squared_total = sum(value * value for value in values)
    if squared_total == 0.0:
        return 0.0
    return total * total / (len(values) * squared_total)


def allocation_stability(allocations: Sequence[Sequence[float]]) -> float:
    """Return mean absolute per-component allocation change between steps."""

    if len(allocations) < 2:
        return 0.0

    width = len(allocations[0])
    if width == 0:
        return 0.0

    for allocation in allocations:
        if len(allocation) != width:
            raise ValueError("Every allocation vector must have the same length.")
        _validate_non_negative(allocation, "allocation")

    differences = [
        abs(current_value - previous_value)
        for previous, current in zip(allocations, allocations[1:])
        for previous_value, current_value in zip(previous, current)
    ]
    return sum(differences) / len(differences)
