"""Create users with reproducible slice assignments and locations."""

from collections import Counter
from dataclasses import dataclass
import math
import random
from typing import Sequence

from .slices import DEFAULT_SLICES, SliceSpec, SliceType, allocate_user_counts


@dataclass(frozen=True)
class User:
    """One user equipment in the simulated area."""

    user_id: int
    slice_type: SliceType
    x_m: float
    y_m: float


def create_users(
    num_users: int,
    area_size_m: float = 1_000.0,
    seed: int = 42,
    slices: Sequence[SliceSpec] = DEFAULT_SLICES,
) -> list[User]:
    """Create users with the configured slice proportions and random positions."""

    if not math.isfinite(area_size_m) or area_size_m <= 0.0:
        raise ValueError("area_size_m must be a finite positive number.")

    counts = allocate_user_counts(num_users, slices)
    assignments = [
        slice_type
        for slice_type, count in counts.items()
        for _ in range(count)
    ]

    rng = random.Random(seed)
    rng.shuffle(assignments)

    return [
        User(
            user_id=user_id,
            slice_type=slice_type,
            x_m=rng.uniform(0.0, area_size_m),
            y_m=rng.uniform(0.0, area_size_m),
        )
        for user_id, slice_type in enumerate(assignments)
    ]
