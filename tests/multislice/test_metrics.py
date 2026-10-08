import pytest

from src.multislice.metrics import calculate_step_metrics
from src.multislice.slices import SliceType
from src.multislice.users import create_users


def test_metrics_include_each_slice_and_network():
    users = create_users(6, seed=7)
    offered = [1.0] * 6
    served = [0.5] * 6
    latency = [10.0] * 6
    missed = [False] * 6

    urllc_indices = [
        i for i, user in enumerate(users)
        if user.slice_type == SliceType.URLLC
    ]
    missed[urllc_indices[0]] = True

    metrics = calculate_step_metrics(
        users,
        offered,
        served,
        latency,
        missed,
        previous_latency_ms=[8.0] * 6,
        bandwidth_utilization=0.8,
        power_utilization=0.7,
    )

    assert set(metrics) == {"embb", "urllc", "mmtc", "network"}
    assert metrics["embb"]["throughput_mbps"] == 1.0
    assert metrics["embb"]["jitter_ms"] == 2.0
    assert metrics["urllc"]["deadline_violation_rate"] == 0.5
    assert metrics["urllc"]["reliability"] == 0.5
    assert metrics["network"]["bandwidth_utilization"] == 0.8


def test_mmtc_connectivity_differs_from_active_packet_delivery():
    users = create_users(6, seed=7)
    offered = [0.0] * 6
    served = [0.0] * 6
    latency = [0.0] * 6
    missed = [False] * 6

    mmtc_indices = [
        i for i, user in enumerate(users)
        if user.slice_type == SliceType.MMTC
    ]
    active_user = mmtc_indices[0]
    offered[active_user] = 0.05
    served[active_user] = 0.05
    latency[active_user] = 5.0

    metrics = calculate_step_metrics(
        users, offered, served, latency, missed
    )

    assert metrics["mmtc"]["connectivity"] == 0.5
    assert metrics["mmtc"]["packet_delivery_rate"] == 1.0


def test_wrong_number_of_user_values_is_rejected():
    users = create_users(6, seed=7)

    with pytest.raises(ValueError):
        calculate_step_metrics(
            users,
            [1.0] * 5,
            [0.5] * 6,
            [10.0] * 6,
            [False] * 6,
        )
