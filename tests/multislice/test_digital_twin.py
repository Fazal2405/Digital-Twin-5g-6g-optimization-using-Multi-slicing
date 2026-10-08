import numpy as np
import pytest

from src.multislice.digital_twin import (
    DigitalTwin,
    PhysicalState,
    SlicePhysicalState,
)
from src.multislice.slices import SliceType


def make_physical_state(embb_demand=100.0):
    return PhysicalState(
        slices={
            SliceType.EMBB: SlicePhysicalState(
                traffic_demand=embb_demand,
                channel_quality=0.8,
                queue_length=100.0,
                active_users=20.0,
                previous_bandwidth_share=0.4,
                previous_power_share=0.4,
            ),
            SliceType.URLLC: SlicePhysicalState(
                traffic_demand=20.0,
                channel_quality=0.9,
                queue_length=20.0,
                active_users=15.0,
                previous_bandwidth_share=0.35,
                previous_power_share=0.35,
            ),
            SliceType.MMTC: SlicePhysicalState(
                traffic_demand=5.0,
                channel_quality=0.7,
                queue_length=10.0,
                active_users=15.0,
                previous_bandwidth_share=0.25,
                previous_power_share=0.25,
            ),
        },
        fbs_x=500.0,
        fbs_y=200.0,
        fbs_speed=10.0,
        synchronization_error=0.05,
    )


def test_digital_twin_synchronizes_physical_state():
    twin = DigitalTwin()

    state = twin.synchronize(make_physical_state())

    assert state.slices[SliceType.EMBB].traffic_demand == 100.0
    assert state.predicted_demand[SliceType.EMBB] == 100.0


def test_observation_has_expected_shape_and_dtype():
    twin = DigitalTwin()

    state = twin.synchronize(make_physical_state())
    observation = twin.build_observation(state)

    assert isinstance(observation, np.ndarray)
    assert observation.shape == (22,)
    assert observation.dtype == np.float32


def test_observation_values_are_normalized():
    twin = DigitalTwin()

    state = twin.synchronize(make_physical_state())
    observation = twin.build_observation(state)

    assert np.all(observation >= 0.0)
    assert np.all(observation <= 1.0)


def test_prediction_changes_after_new_observation():
    twin = DigitalTwin()

    twin.synchronize(make_physical_state(embb_demand=100.0))
    state = twin.synchronize(make_physical_state(embb_demand=200.0))

    assert state.predicted_demand[SliceType.EMBB] == 150.0


def test_missing_slice_is_rejected():
    physical_state = make_physical_state()
    incomplete_slices = dict(physical_state.slices)
    del incomplete_slices[SliceType.URLLC]

    incomplete_state = PhysicalState(
        slices=incomplete_slices,
        fbs_x=physical_state.fbs_x,
        fbs_y=physical_state.fbs_y,
        fbs_speed=physical_state.fbs_speed,
    )

    twin = DigitalTwin()

    with pytest.raises(ValueError):
        twin.synchronize(incomplete_state)


def test_reset_clears_twin_state():
    twin = DigitalTwin()

    twin.synchronize(make_physical_state())
    twin.reset()

    with pytest.raises(ValueError):
        twin.build_observation()