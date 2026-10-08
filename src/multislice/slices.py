from dataclasses import dataclass
from enum import Enum
from math import floor
from typing import Dict, Optional, Sequence, Tuple


class SliceType(str, Enum):
    """Supported 5G/6G service slices."""

    EMBB = "eMBB"
    URLLC = "URLLC"
    MMTC = "mMTC"


@dataclass(frozen=True)
class SliceSpec:
    """Service requirements and traffic settings for one slice."""

    slice_type: SliceType
    user_fraction: float
    priority: float
    traffic_model: str
    latency_target_ms: Optional[float] = None
    reliability_target: Optional[float] = None
    throughput_target_mbps: Optional[float] = None
    packet_size_bytes: Optional[int] = None

    def __post_init__(self) -> None:
        if not 0.0 < self.user_fraction <= 1.0:
            raise ValueError("user_fraction must be greater than 0 and at most 1.")

        if self.priority <= 0.0:
            raise ValueError("priority must be positive.")

        if not self.traffic_model:
            raise ValueError("traffic_model cannot be empty.")

        if self.latency_target_ms is not None and self.latency_target_ms <= 0:
            raise ValueError("latency_target_ms must be positive.")

        if self.reliability_target is not None:
            if not 0.0 < self.reliability_target <= 1.0:
                raise ValueError("reliability_target must be between 0 and 1.")

        if (
            self.throughput_target_mbps is not None
            and self.throughput_target_mbps <= 0
        ):
            raise ValueError("throughput_target_mbps must be positive.")

        if self.packet_size_bytes is not None and self.packet_size_bytes <= 0:
            raise ValueError("packet_size_bytes must be positive.")


DEFAULT_SLICES: Tuple[SliceSpec, ...] = (
    SliceSpec(
        slice_type=SliceType.EMBB,
        user_fraction=0.40,
        priority=1.0,
        traffic_model="bursty",
        latency_target_ms=100.0,
        throughput_target_mbps=20.0,
        packet_size_bytes=12_000,
    ),
    SliceSpec(
        slice_type=SliceType.URLLC,
        user_fraction=0.30,
        priority=3.0,
        traffic_model="low_latency",
        latency_target_ms=10.0,
        reliability_target=0.999,
        packet_size_bytes=256,
    ),
    SliceSpec(
        slice_type=SliceType.MMTC,
        user_fraction=0.30,
        priority=1.5,
        traffic_model="intermittent",
        reliability_target=0.95,
        packet_size_bytes=100,
    ),
)


def validate_slice_mix(slices: Sequence[SliceSpec]) -> None:
    """Validate that slice fractions form a complete user population."""

    if not slices:
        raise ValueError("At least one slice is required.")

    slice_types = [spec.slice_type for spec in slices]
    if len(slice_types) != len(set(slice_types)):
        raise ValueError("Each slice type may appear only once.")

    total_fraction = sum(spec.user_fraction for spec in slices)
    if abs(total_fraction - 1.0) > 1e-9:
        raise ValueError(
            f"Slice user fractions must sum to 1.0, got {total_fraction:.6f}."
        )


def allocate_user_counts(
    num_users: int,
    slices: Sequence[SliceSpec] = DEFAULT_SLICES,
) -> Dict[SliceType, int]:
    """
    Allocate users across slices using the largest-remainder method.

    This guarantees that the returned counts sum exactly to num_users.
    """

    if num_users <= 0:
        raise ValueError("num_users must be positive.")

    validate_slice_mix(slices)

    exact_counts = [num_users * spec.user_fraction for spec in slices]
    counts = [floor(value) for value in exact_counts]

    remaining_users = num_users - sum(counts)

    remainders = [
        (exact_counts[index] - counts[index], index)
        for index in range(len(slices))
    ]
    remainders.sort(reverse=True)

    for _, index in remainders[:remaining_users]:
        counts[index] += 1

    return {
        spec.slice_type: count
        for spec, count in zip(slices, counts)
    }