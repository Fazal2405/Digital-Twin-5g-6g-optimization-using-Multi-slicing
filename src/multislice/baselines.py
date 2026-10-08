"""Non-learning allocation policies used as fair comparison baselines."""

from __future__ import annotations

from dataclasses import dataclass

from src.multislice.environment import EnvironmentConfig, SliceAllocation
from src.multislice.slices import SliceType


@dataclass(frozen=True)
class StaticAllocationConfig:
    """Fixed fractions of total bandwidth and power for each slice.

    The default gives URLLC a larger share than mMTC because URLLC traffic has
    a strict deadline. The policy remains static: it never looks at queues,
    traffic, or results before making its next allocation.
    """

    embb_bandwidth_share: float = 0.40
    urllc_bandwidth_share: float = 0.40
    mmtc_bandwidth_share: float = 0.20
    embb_power_share: float = 0.40
    urllc_power_share: float = 0.40
    mmtc_power_share: float = 0.20

    def __post_init__(self) -> None:
        self._validate_shares(
            (self.embb_bandwidth_share, self.urllc_bandwidth_share,
             self.mmtc_bandwidth_share),
            "bandwidth",
        )
        self._validate_shares(
            (self.embb_power_share, self.urllc_power_share, self.mmtc_power_share),
            "power",
        )

    @staticmethod
    def _validate_shares(shares: tuple[float, float, float], resource: str) -> None:
        if any(share < 0.0 for share in shares):
            raise ValueError(f"{resource} shares must be non-negative.")
        if abs(sum(shares) - 1.0) > 1e-9:
            raise ValueError(f"{resource} shares must sum to 1.0.")


class StaticSliceAllocator:
    """Return the same valid slice allocation at every environment step."""

    def __init__(self, config: StaticAllocationConfig = StaticAllocationConfig()):
        self.config = config

    def allocate(
        self, environment_config: EnvironmentConfig
    ) -> dict[SliceType, SliceAllocation]:
        """Convert configured shares into allocations for one environment."""

        return {
            SliceType.EMBB: SliceAllocation(
                bandwidth_mhz=(
                    environment_config.total_bandwidth_mhz
                    * self.config.embb_bandwidth_share
                ),
                power_watts=(
                    environment_config.total_power_watts
                    * self.config.embb_power_share
                ),
            ),
            SliceType.URLLC: SliceAllocation(
                bandwidth_mhz=(
                    environment_config.total_bandwidth_mhz
                    * self.config.urllc_bandwidth_share
                ),
                power_watts=(
                    environment_config.total_power_watts
                    * self.config.urllc_power_share
                ),
            ),
            SliceType.MMTC: SliceAllocation(
                bandwidth_mhz=(
                    environment_config.total_bandwidth_mhz
                    * self.config.mmtc_bandwidth_share
                ),
                power_watts=(
                    environment_config.total_power_watts
                    * self.config.mmtc_power_share
                ),
            ),
        }
