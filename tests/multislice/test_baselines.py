import pytest

from src.multislice.baselines import StaticAllocationConfig, StaticSliceAllocator
from src.multislice.environment import EnvironmentConfig, MultiSliceEnvironment
from src.multislice.slices import SliceType


def test_static_allocator_uses_all_available_resources():
    environment_config = EnvironmentConfig(
        total_bandwidth_mhz=20.0, total_power_watts=100.0
    )

    allocations = StaticSliceAllocator().allocate(environment_config)

    assert sum(item.bandwidth_mhz for item in allocations.values()) == 20.0
    assert sum(item.power_watts for item in allocations.values()) == 100.0
    assert allocations[SliceType.EMBB].bandwidth_mhz == 8.0
    assert allocations[SliceType.URLLC].power_watts == 40.0


def test_static_allocator_does_not_change_with_environment_step():
    environment = MultiSliceEnvironment(
        config=EnvironmentConfig(num_users=3, episode_steps=2), seed=42
    )
    allocator = StaticSliceAllocator()

    first = allocator.allocate(environment.config)
    environment.step(first)
    second = allocator.allocate(environment.config)

    assert second == first


@pytest.mark.parametrize(
    "kwargs",
    [
        {"embb_bandwidth_share": -0.1, "urllc_bandwidth_share": 0.8,
         "mmtc_bandwidth_share": 0.3},
        {"embb_power_share": 0.5, "urllc_power_share": 0.4,
         "mmtc_power_share": 0.2},
    ],
)
def test_static_allocation_rejects_invalid_resource_shares(kwargs):
    with pytest.raises(ValueError):
        StaticAllocationConfig(**kwargs)
