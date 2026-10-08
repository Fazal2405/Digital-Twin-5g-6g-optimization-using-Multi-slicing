from collections import Counter

from src.multislice.slices import SliceType
from src.multislice.users import create_users


def test_six_users_are_split_equally_across_slices():
    users = create_users(6, seed=7)
    counts = Counter(user.slice_type for user in users)

    assert counts == {
        SliceType.EMBB: 2,
        SliceType.URLLC: 2,
        SliceType.MMTC: 2,
    }


def test_user_ids_and_positions_are_valid():
    users = create_users(50, area_size_m=1_000.0, seed=7)

    assert [user.user_id for user in users] == list(range(50))
    assert all(0.0 <= user.x_m <= 1_000.0 for user in users)
    assert all(0.0 <= user.y_m <= 1_000.0 for user in users)


def test_same_seed_creates_same_users():
    first = create_users(10, seed=21)
    second = create_users(10, seed=21)

    assert first == second
