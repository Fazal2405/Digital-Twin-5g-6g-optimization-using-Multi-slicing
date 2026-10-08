import pytest

from src.multislice.reward import RewardWeights, ServiceAwareReward


def good_metrics():
    return {
        "embb": {
            "throughput_mbps": 20.0,
            "latency_ms": 50.0,
            "jitter_ms": 5.0,
        },
        "urllc": {
            "latency_ms": 5.0,
            "deadline_violation_rate": 0.0,
            "reliability": 1.0,
        },
        "mmtc": {
            "connectivity": 1.0,
            "access_delay_ms": 20.0,
            "packet_delivery_rate": 1.0,
        },
        "network": {
            "bandwidth_utilization": 0.9,
            "power_utilization": 0.8,
            "fairness": 0.9,
        },
    }


def poor_metrics():
    return {
        "embb": {
            "throughput_mbps": 5.0,
            "latency_ms": 200.0,
            "jitter_ms": 50.0,
        },
        "urllc": {
            "latency_ms": 50.0,
            "deadline_violation_rate": 0.5,
            "reliability": 0.5,
        },
        "mmtc": {
            "connectivity": 0.4,
            "access_delay_ms": 300.0,
            "packet_delivery_rate": 0.4,
        },
        "network": {
            "bandwidth_utilization": 0.3,
            "power_utilization": 0.2,
            "fairness": 0.3,
        },
    }


def test_good_metrics_receive_higher_reward():
    reward_function = ServiceAwareReward()

    action = [0.4, 0.35, 0.25, 0.4, 0.35, 0.25]
    previous_action = action

    good_reward = reward_function.compute(
        good_metrics(),
        action,
        previous_action,
    )

    poor_reward = reward_function.compute(
        poor_metrics(),
        action,
        previous_action,
    )

    assert good_reward > poor_reward


def test_reward_is_finite():
    reward_function = ServiceAwareReward()

    reward = reward_function.compute(
        good_metrics(),
        [0.4, 0.35, 0.25, 0.4, 0.35, 0.25],
        [0.4, 0.35, 0.25, 0.4, 0.35, 0.25],
    )

    assert isinstance(reward, float)


def test_invalid_action_length_is_rejected():
    reward_function = ServiceAwareReward()

    with pytest.raises(ValueError):
        reward_function.compute(
            good_metrics(),
            [0.5, 0.5],
            [0.5, 0.5],
        )


def test_negative_reward_weight_is_rejected():
    with pytest.raises(ValueError):
        RewardWeights(latency=-1.0)


def test_missing_metric_is_rejected():
    reward_function = ServiceAwareReward()
    incomplete_metrics = good_metrics()
    del incomplete_metrics["urllc"]["reliability"]

    with pytest.raises(ValueError):
        reward_function.compute(
            incomplete_metrics,
            [0.4, 0.35, 0.25, 0.4, 0.35, 0.25],
            [0.4, 0.35, 0.25, 0.4, 0.35, 0.25],
        )