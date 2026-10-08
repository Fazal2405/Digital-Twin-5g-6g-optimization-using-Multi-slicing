import pytest

from src.multislice.digital_twin import DigitalTwinConfig, SliceAwareDigitalTwin
from src.multislice.environment import EnvironmentConfig, MultiSliceEnvironment, SliceAllocation
from src.multislice.slices import SliceType
from src.multislice.traffic import TrafficConfig


def _environment():
    return MultiSliceEnvironment(
        config=EnvironmentConfig(num_users=3, episode_steps=3),
        traffic_config=TrafficConfig(
            embb_packets_per_step=1,
            embb_burst_probability=0.0,
            mmtc_activity_probability=1.0,
        ),
        seed=42,
    )


def _no_service_action():
    return {slice_type: SliceAllocation(0.0, 0.0) for slice_type in SliceType}


def _generated_packets(result):
    return {
        slice_type: slice_result.generated_packets
        for slice_type, slice_result in result.slice_results.items()
    }


def test_twin_tracks_forecast_and_sync_error_between_updates():
    environment = _environment()
    twin = SliceAwareDigitalTwin(
        DigitalTwinConfig(sync_interval_steps=2, demand_smoothing=0.5)
    )
    twin.reset(environment.observation())

    first_result = environment.step(_no_service_action())
    first_update = twin.update(
        environment.observation(), _generated_packets(first_result), environment.current_step
    )

    assert first_update.synchronized is False
    assert first_update.synchronization_error > 0.0
    assert first_update.predicted_demand_packets[SliceType.EMBB] == 0.5
    assert first_update.predicted_demand_packets[SliceType.URLLC] == 0.5

    second_result = environment.step(_no_service_action())
    second_update = twin.update(
        environment.observation(), _generated_packets(second_result), environment.current_step
    )

    assert second_update.synchronized is True
    assert second_update.synchronization_error == 0.0
    assert second_update.predicted_demand_packets[SliceType.EMBB] == 0.75


def test_twin_validates_sync_configuration_and_input_keys():
    with pytest.raises(ValueError):
        DigitalTwinConfig(sync_interval_steps=0)
    with pytest.raises(ValueError):
        DigitalTwinConfig(demand_smoothing=0.0)

    environment = _environment()
    twin = SliceAwareDigitalTwin()
    twin.reset(environment.observation())
    with pytest.raises(ValueError):
        twin.update(environment.observation(), {SliceType.EMBB: 1}, step=1)
