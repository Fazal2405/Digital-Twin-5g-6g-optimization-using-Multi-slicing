from src.multislice.slices import SliceType
from src.multislice.traffic import TrafficGenerator


def test_same_seed_generates_same_traffic():
    user_slices = [
        SliceType.EMBB,
        SliceType.URLLC,
        SliceType.MMTC,
        SliceType.EMBB,
    ]

    first = TrafficGenerator(seed=12).generate_demand(user_slices)
    second = TrafficGenerator(seed=12).generate_demand(user_slices)

    assert first == second


def test_generation_returns_one_nonnegative_demand_per_user():
    user_slices = [
        SliceType.EMBB,
        SliceType.URLLC,
        SliceType.MMTC,
        SliceType.EMBB,
        SliceType.URLLC,
        SliceType.MMTC,
    ]

    demand = TrafficGenerator(seed=12).generate_demand(user_slices)

    assert len(demand) == len(user_slices)
    assert all(value >= 0.0 for value in demand)


def test_slice_demands_follow_their_ranges():
    generator = TrafficGenerator(seed=12)

    embb = generator.sample_user_demand(SliceType.EMBB)
    urllc = generator.sample_user_demand(SliceType.URLLC)
    mmtc = generator.sample_user_demand(SliceType.MMTC)

    assert 2.0 <= embb <= 18.0
    assert 0.1 <= urllc <= 0.5
    assert mmtc == 0.0 or 0.02 <= mmtc <= 0.1
