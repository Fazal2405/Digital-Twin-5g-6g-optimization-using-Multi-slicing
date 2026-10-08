import pytest

from src.multislice.slices import SliceType
from src.multislice.traffic import TrafficConfig, TrafficGenerator


USER_SLICES = {
    0: SliceType.EMBB,
    1: SliceType.URLLC,
    2: SliceType.MMTC,
}


def test_identical_seed_produces_identical_traffic_trace():
    first = TrafficGenerator(seed=42).generate_trace(USER_SLICES, steps=10)
    second = TrafficGenerator(seed=42).generate_trace(USER_SLICES, steps=10)

    assert first == second


def test_reset_restores_the_initial_seeded_stream():
    generator = TrafficGenerator(seed=42)
    expected = generator.generate_step(USER_SLICES, step=0)
    generator.generate_step(USER_SLICES, step=1)

    generator.reset()

    assert generator.generate_step(USER_SLICES, step=0) == expected


def test_slice_models_generate_their_expected_demand_patterns():
    generator = TrafficGenerator(
        config=TrafficConfig(
            embb_packets_per_step=2,
            embb_burst_probability=0.0,
            urllc_packets_per_step=1,
            mmtc_activity_probability=1.0,
            mmtc_packets_when_active=4,
        ),
        seed=42,
    )

    embb, urllc, mmtc = generator.generate_step(USER_SLICES, step=3)

    assert embb.packet_count == 2
    assert embb.packet_size_bytes == 12_000
    assert embb.total_bytes == 24_000
    assert urllc.packet_count == 1
    assert urllc.packet_size_bytes == 256
    assert mmtc.packet_count == 4
    assert mmtc.packet_size_bytes == 100


def test_inactive_mmtc_device_is_retained_with_zero_demand():
    generator = TrafficGenerator(
        config=TrafficConfig(mmtc_activity_probability=0.0), seed=42
    )

    mmtc_demand = generator.generate_step({2: SliceType.MMTC}, step=0)[0]

    assert mmtc_demand.user_id == 2
    assert mmtc_demand.packet_count == 0
    assert mmtc_demand.total_bytes == 0


def test_generated_trace_has_each_user_at_every_step():
    trace = TrafficGenerator(seed=42).generate_trace(USER_SLICES, steps=4)

    assert len(trace) == 4
    assert all(len(step_demands) == 3 for step_demands in trace)
    assert [demand.step for demand in trace[3]] == [3, 3, 3]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"embb_packets_per_step": 0},
        {"embb_burst_probability": 1.1},
        {"embb_burst_factor": 0},
        {"urllc_packets_per_step": 0},
        {"mmtc_activity_probability": -0.1},
        {"mmtc_packets_when_active": 0},
    ],
)
def test_invalid_traffic_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        TrafficConfig(**kwargs)


def test_unknown_slice_type_is_rejected():
    generator = TrafficGenerator(seed=42)

    with pytest.raises(ValueError):
        generator.generate_step({0: "unknown"}, step=0)
