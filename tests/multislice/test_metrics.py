import pytest

from src.multislice.metrics import (
    allocation_stability,
    connectivity_success_rate,
    deadline_violation_rate,
    jain_fairness,
    jitter_ms,
    mean_latency_ms,
    packet_delivery_rate,
    reliability,
    resource_utilization,
    throughput_mbps,
)


def test_throughput_uses_delivered_data_and_duration():
    assert throughput_mbps(delivered_bytes=2_500_000, duration_s=2.0) == 10.0


@pytest.mark.parametrize("duration_s", [0.0, -1.0])
def test_throughput_requires_positive_duration(duration_s):
    with pytest.raises(ValueError):
        throughput_mbps(delivered_bytes=1.0, duration_s=duration_s)


def test_latency_and_jitter_are_calculated_from_delivery_order():
    latencies = [4.0, 7.0, 5.0]

    assert mean_latency_ms(latencies) == pytest.approx(16.0 / 3.0)
    assert jitter_ms(latencies) == 2.5


def test_empty_latency_observations_have_zero_metrics():
    assert mean_latency_ms([]) == 0.0
    assert jitter_ms([]) == 0.0


def test_urllc_deadline_metrics_count_only_late_packets():
    latencies = [5.0, 10.0, 10.1, 12.0]

    assert deadline_violation_rate(latencies, deadline_ms=10.0) == 0.5
    assert reliability(latencies, deadline_ms=10.0) == 0.5


def test_empty_urllc_observations_have_no_violation():
    assert deadline_violation_rate([], deadline_ms=10.0) == 0.0
    assert reliability([], deadline_ms=10.0) == 1.0


def test_mmtc_success_metrics_are_fractions():
    assert connectivity_success_rate(9, 10) == 0.9
    assert packet_delivery_rate(19, 20) == 0.95


def test_success_counts_cannot_exceed_attempts():
    with pytest.raises(ValueError):
        connectivity_success_rate(11, 10)

    with pytest.raises(ValueError):
        packet_delivery_rate(11, 10)


def test_resource_utilization_respects_available_budget():
    assert resource_utilization(allocated=15.0, available=20.0) == 0.75
    assert resource_utilization(allocated=20.0 + 1e-12, available=20.0) == 1.0

    with pytest.raises(ValueError):
        resource_utilization(allocated=21.0, available=20.0)


def test_jain_fairness_identifies_equal_and_unequal_allocations():
    assert jain_fairness([5.0, 5.0, 5.0]) == 1.0
    assert jain_fairness([1.0, 0.0]) == 0.5
    assert jain_fairness([]) == 0.0


def test_allocation_stability_is_mean_component_change_between_steps():
    allocations = [
        [5.0, 3.0],
        [7.0, 1.0],
        [6.0, 4.0],
    ]

    assert allocation_stability(allocations) == 2.0


def test_allocation_stability_rejects_different_vector_sizes():
    with pytest.raises(ValueError):
        allocation_stability([[1.0, 2.0], [1.0]])
