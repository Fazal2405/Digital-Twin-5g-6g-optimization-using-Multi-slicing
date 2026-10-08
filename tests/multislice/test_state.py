import pytest

from src.multislice.slices import SliceType
from src.multislice.state import StateBuilder, StateConfig


USER_SLICES = {
    0: SliceType.EMBB,
    1: SliceType.EMBB,
    2: SliceType.URLLC,
    3: SliceType.MMTC,
}
QUEUE_PACKETS = {
    SliceType.EMBB: 50,
    SliceType.URLLC: 10,
    SliceType.MMTC: 0,
}
QUEUE_BYTES = {
    SliceType.EMBB: 5000,
    SliceType.URLLC: 1000,
    SliceType.MMTC: 0,
}
PREVIOUS_BANDWIDTH = {
    SliceType.EMBB: 10.0,
    SliceType.URLLC: 5.0,
    SliceType.MMTC: 5.0,
}
PREVIOUS_POWER = {
    SliceType.EMBB: 50.0,
    SliceType.URLLC: 30.0,
    SliceType.MMTC: 20.0,
}


def test_state_builder_returns_a_bounded_ordered_vector():
    state = StateBuilder(
        StateConfig(max_queue_packets_per_slice=100, max_queue_bytes_per_slice=10_000)
    ).build(
        current_step=25,
        episode_steps=100,
        user_slices=USER_SLICES,
        queue_packets=QUEUE_PACKETS,
        queue_bytes=QUEUE_BYTES,
        previous_bandwidth_mhz=PREVIOUS_BANDWIDTH,
        previous_power_watts=PREVIOUS_POWER,
        total_bandwidth_mhz=20.0,
        total_power_watts=100.0,
    )

    assert state.progress == 0.25
    assert len(state.vector) == 16
    assert state.slice_states[SliceType.EMBB].queue_packet_fraction == 0.5
    assert state.slice_states[SliceType.EMBB].user_fraction == 0.5
    assert state.slice_states[SliceType.URLLC].previous_power_fraction == 0.3
    assert all(0.0 <= value <= 1.0 for value in state.vector)


def test_state_builder_requires_all_slice_values():
    incomplete_packets = dict(QUEUE_PACKETS)
    incomplete_packets.pop(SliceType.MMTC)

    with pytest.raises(ValueError):
        StateBuilder().build(
            current_step=0,
            episode_steps=1,
            user_slices=USER_SLICES,
            queue_packets=incomplete_packets,
            queue_bytes=QUEUE_BYTES,
            previous_bandwidth_mhz=PREVIOUS_BANDWIDTH,
            previous_power_watts=PREVIOUS_POWER,
            total_bandwidth_mhz=20.0,
            total_power_watts=100.0,
        )
