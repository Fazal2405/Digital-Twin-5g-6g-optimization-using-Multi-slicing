import pytest

from src.multislice.environment import EnvironmentConfig, MultiSliceEnvironment, SliceAllocation
from src.multislice.reward import RewardConfig, ServiceAwareReward
from src.multislice.slices import SliceType
from src.multislice.traffic import TrafficConfig


def _environment():
    return MultiSliceEnvironment(
        config=EnvironmentConfig(num_users=3, episode_steps=2),
        traffic_config=TrafficConfig(
            embb_packets_per_step=1,
            embb_burst_probability=0.0,
            mmtc_activity_probability=1.0,
        ),
        seed=42,
    )


def _balanced_allocation():
    return {
        slice_type: SliceAllocation(20.0 / 3, 100.0 / 3)
        for slice_type in SliceType
    }


def test_reward_prefers_serving_all_three_slices():
    good_environment = _environment()
    good_result = good_environment.step(_balanced_allocation())

    poor_environment = _environment()
    poor_result = poor_environment.step(
        {
            SliceType.EMBB: SliceAllocation(0.0, 0.0),
            SliceType.URLLC: SliceAllocation(0.0, 0.0),
            SliceType.MMTC: SliceAllocation(0.0, 0.0),
        }
    )
    reward = ServiceAwareReward()
    good = reward.calculate(good_result, 20.0, 100.0)
    poor = reward.calculate(poor_result, 20.0, 100.0)

    assert good.total > poor.total
    assert good.urllc > poor.urllc
    assert good.mmtc > poor.mmtc


def test_reward_penalizes_large_allocation_changes():
    environment = _environment()
    result = environment.step(_balanced_allocation())
    previous = _balanced_allocation()
    changed = {
        SliceType.EMBB: SliceAllocation(20.0, 100.0),
        SliceType.URLLC: SliceAllocation(0.0, 0.0),
        SliceType.MMTC: SliceAllocation(0.0, 0.0),
    }
    reward = ServiceAwareReward(RewardConfig(allocation_change_penalty_weight=1.0))

    stable = reward.calculate(result, 20.0, 100.0, previous, previous)
    unstable = reward.calculate(result, 20.0, 100.0, previous, changed)

    assert stable.allocation_change_penalty == 0.0
    assert unstable.allocation_change_penalty > 0.0
    assert unstable.total < stable.total


def test_reward_weights_must_not_be_negative():
    with pytest.raises(ValueError):
        RewardConfig(fairness_weight=-1.0)
