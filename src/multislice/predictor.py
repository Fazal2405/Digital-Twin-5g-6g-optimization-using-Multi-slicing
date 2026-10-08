from typing import Dict, Mapping, Optional

from .slices import SliceType


class EMATrafficPredictor:
    """
    Exponential Moving Average traffic predictor.

    The predictor keeps one traffic estimate for each network slice.
    """

    def __init__(self, alpha: float = 0.5) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be greater than 0 and at most 1.")

        self.alpha = alpha
        self._estimates: Dict[SliceType, float] = {}

    def reset(self) -> None:
        """Clear all stored traffic estimates."""

        self._estimates.clear()

    def update(
        self,
        observed_demand: Mapping[SliceType, float],
    ) -> Dict[SliceType, float]:
        """
        Update the predictor using current observed traffic.

        For the first observation of a slice, the observed value becomes
        the initial estimate.
        """

        self._validate_observations(observed_demand)

        updated_estimates: Dict[SliceType, float] = {}

        for slice_type, observed_value in observed_demand.items():
            previous_value: Optional[float] = self._estimates.get(slice_type)

            if previous_value is None:
                estimate = float(observed_value)
            else:
                estimate = (
                    self.alpha * float(observed_value)
                    + (1.0 - self.alpha) * previous_value
                )

            updated_estimates[slice_type] = estimate

        self._estimates = updated_estimates
        return dict(self._estimates)

    def predict(self) -> Dict[SliceType, float]:
        """
        Return the latest stored prediction without changing it.
        """

        return dict(self._estimates)

    @staticmethod
    def _validate_observations(
        observed_demand: Mapping[SliceType, float],
    ) -> None:
        if not observed_demand:
            raise ValueError("At least one slice observation is required.")

        for slice_type, value in observed_demand.items():
            if not isinstance(slice_type, SliceType):
                raise ValueError(
                    "Traffic observations must use SliceType keys."
                )

            if value < 0.0:
                raise ValueError(
                    "Traffic demand cannot be negative."
                )