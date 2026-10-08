import pytest

from src.multislice.environment import (
    EnvironmentConfig,
    MultiSliceEnvironment,
    SliceAllocation,
)
from src.multislice.slices import SliceType
from src.multislice.traffic import TrafficConfig


def _full_allocation(bandwidth_mhz=20.0, power_watts=100.0):
    return {
        SliceType.EMBB: SliceAllocation(bandwidth_mhz / 3, power_watts / 3),
        SliceType.URLLC: SliceAllocation(bandwidth_mhz / 3, power_watts / 3),
        SliceType.MMTC: SliceAllocation(bandwidth_mhz / 3, power_watts / 3),
    }


def _small_environment(episode_steps=3):
    return MultiSliceEnvironment(
        config=EnvironmentConfig(num_users=3, episode_steps=episode_steps),
        traffic_config=TrafficConfig(
            embb_packets_per_step=1,
            embb_burst_probability=0.0,
            urllc_packets_per_step=1,
            mmtc_activity_probability=1.0,
            mmtc_packets_when_active=1,
        ),
        seed=42,
    )


def test_reset_assigns_every_user_to_exactly_one_slice():
    environment = MultiSliceEnvironment(
        config=EnvironmentConfig(num_users=50), seed=42
    )

    user_slices = environment.reset()

    assert len(user_slices) == 50
    assert list(user_slices.values()).count(SliceType.EMBB) == 20
    assert list(user_slices.values()).count(SliceType.URLLC) == 15
    assert list(user_slices.values()).count(SliceType.MMTC) == 15


def test_step_serves_slice_traffic_and_reports_metrics():
    environment = _small_environment()

    result = environment.step(_full_allocation())

    embb = result.slice_results[SliceType.EMBB]
    urllc = result.slice_results[SliceType.URLLC]
    mmtc = result.slice_results[SliceType.MMTC]
    assert embb.generated_packets == embb.delivered_packets == 1
    assert urllc.generated_packets == urllc.delivered_packets == 1
    assert mmtc.generated_packets == mmtc.delivered_packets == 1
    assert all(item.queued_packets == 0 for item in result.slice_results.values())
    assert result.bandwidth_utilization == pytest.approx(1.0)
    assert result.power_utilization == pytest.approx(1.0)
    assert result.fairness > 0.0


def test_zero_urllc_allocation_creates_backlog_and_late_delivery():
    environment = _small_environment()
    no_urllc_service = _full_allocation()
    no_urllc_service[SliceType.URLLC] = SliceAllocation(0.0, 0.0)

    first = environment.step(no_urllc_service)
    second = environment.step(no_urllc_service)
    third = environment.step(_full_allocation())

    assert first.slice_results[SliceType.URLLC].queued_packets == 1
    assert second.slice_results[SliceType.URLLC].queued_packets == 2
    assert third.slice_results[SliceType.URLLC].delivered_packets == 3
    assert third.slice_results[SliceType.URLLC].deadline_violation_rate == pytest.approx(1 / 3)
    assert third.slice_results[SliceType.URLLC].reliability == pytest.approx(2 / 3)


def test_allocation_must_cover_each_slice_and_respect_budget():
    environment = _small_environment()

    with pytest.raises(ValueError):
        environment.step({SliceType.EMBB: SliceAllocation(1.0, 1.0)})

    with pytest.raises(ValueError):
        environment.step(
            {
                SliceType.EMBB: SliceAllocation(20.0, 30.0),
                SliceType.URLLC: SliceAllocation(1.0, 30.0),
                SliceType.MMTC: SliceAllocation(0.0, 30.0),
            }
        )


def test_environment_stops_at_episode_limit_until_reset():
    environment = _small_environment(episode_steps=1)

    result = environment.step(_full_allocation())

    assert result.done is True
    with pytest.raises(RuntimeError):
        environment.step(_full_allocation())

    environment.reset()
    assert environment.done is False


def test_observation_contains_normalized_queue_and_previous_action_features():
    environment = _small_environment()

    initial = environment.observation()
    environment.step(_full_allocation())
    next_observation = environment.observation()

    assert len(initial.vector) == 16
    assert initial.progress == 0.0
    assert next_observation.progress == pytest.approx(1 / 3)
    assert next_observation.slice_states[SliceType.EMBB].previous_bandwidth_fraction == pytest.approx(1 / 3)
