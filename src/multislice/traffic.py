"""Simple, reproducible traffic demand models for the three network slices."""

from dataclasses import dataclass
import random
from typing import Sequence

from .slices import SliceType


@dataclass(frozen=True)
class TrafficConfig:
    """Starting traffic assumptions; demand values are in Mbps."""

    embb_min_mbps: float = 2.0
    embb_max_mbps: float = 6.0
    embb_burst_probability: float = 0.05
    embb_burst_multiplier: float = 3.0

    urllc_min_mbps: float = 0.1
    urllc_max_mbps: float = 0.5

    mmtc_activity_probability: float = 0.15
    mmtc_min_mbps: float = 0.02
    mmtc_max_mbps: float = 0.1

    def __post_init__(self) -> None:
        ranges = (
            (self.embb_min_mbps, self.embb_max_mbps),
            (self.urllc_min_mbps, self.urllc_max_mbps),
            (self.mmtc_min_mbps, self.mmtc_max_mbps),
        )
        if any(low < 0 or high < low for low, high in ranges):
            raise ValueError("Traffic ranges must be non-negative and ordered.")
        if not 0.0 <= self.embb_burst_probability <= 1.0:
            raise ValueError("embb_burst_probability must be between 0 and 1.")
        if not 0.0 <= self.mmtc_activity_probability <= 1.0:
            raise ValueError("mmtc_activity_probability must be between 0 and 1.")
        if self.embb_burst_multiplier < 1.0:
            raise ValueError("embb_burst_multiplier must be at least 1.")


class TrafficGenerator:
    """Generate one demand value per user using a seeded random generator."""

    def __init__(
        self,
        seed: int = 42,
        config: TrafficConfig | None = None,
    ) -> None:
        self.config = config or TrafficConfig()
        self.rng = random.Random(seed)

    def sample_user_demand(self, slice_type: SliceType) -> float:
        """Return one user's offered traffic demand in Mbps."""

        if slice_type == SliceType.EMBB:
            demand = self.rng.uniform(
                self.config.embb_min_mbps,
                self.config.embb_max_mbps,
            )
            if self.rng.random() < self.config.embb_burst_probability:
                demand *= self.config.embb_burst_multiplier
            return demand

        if slice_type == SliceType.URLLC:
            return self.rng.uniform(
                self.config.urllc_min_mbps,
                self.config.urllc_max_mbps,
            )

        if slice_type == SliceType.MMTC:
            if self.rng.random() >= self.config.mmtc_activity_probability:
                return 0.0
            return self.rng.uniform(
                self.config.mmtc_min_mbps,
                self.config.mmtc_max_mbps,
            )

        raise ValueError(f"Unsupported slice type: {slice_type!r}")

    def generate_demand(
        self,
        user_slices: Sequence[SliceType],
    ) -> list[float]:
        """Return demands in the same order as the provided users."""

        return [
            self.sample_user_demand(slice_type)
            for slice_type in user_slices
        ]

