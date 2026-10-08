import pytest

from src.multislice.slices import (
    DEFAULT_SLICES,
    SliceSpec,
    SliceType,
    allocate_user_counts,
    validate_slice_mix,
)


def test_default_slice_mix_is_valid():
    validate_slice_mix(DEFAULT_SLICES)


def test_default_slice_types_are_present():
    slice_types = {spec.slice_type for spec in DEFAULT_SLICES}

    assert slice_types == {
        SliceType.EMBB,
        SliceType.URLLC,
        SliceType.MMTC,
    }


def test_user_counts_sum_to_requested_population():
    counts = allocate_user_counts(50)

    assert sum(counts.values()) == 50
    assert counts[SliceType.EMBB] == 20
    assert counts[SliceType.URLLC] == 15
    assert counts[SliceType.MMTC] == 15


def test_invalid_slice_mix_is_rejected():
    invalid_slices = (
        SliceSpec(
            slice_type=SliceType.EMBB,
            user_fraction=0.5,
            priority=1.0,
            traffic_model="bursty",
        ),
        SliceSpec(
            slice_type=SliceType.URLLC,
            user_fraction=0.2,
            priority=3.0,
            traffic_model="low_latency",
        ),
    )

    with pytest.raises(ValueError):
        validate_slice_mix(invalid_slices)


def test_invalid_latency_is_rejected():
    with pytest.raises(ValueError):
        SliceSpec(
            slice_type=SliceType.EMBB,
            user_fraction=1.0,
            priority=1.0,
            traffic_model="bursty",
            latency_target_ms=0.0,
        )