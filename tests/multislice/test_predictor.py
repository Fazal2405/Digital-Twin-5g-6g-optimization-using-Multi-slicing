import pytest

from src.multislice.predictor import EMATrafficPredictor
from src.multislice.slices import SliceType


def test_first_observation_becomes_initial_estimate():
    predictor = EMATrafficPredictor(alpha=0.5)

    prediction = predictor.update(
        {
            SliceType.EMBB: 100.0,
            SliceType.URLLC: 20.0,
            SliceType.MMTC: 5.0,
        }
    )

    assert prediction[SliceType.EMBB] == 100.0
    assert prediction[SliceType.URLLC] == 20.0
    assert prediction[SliceType.MMTC] == 5.0


def test_ema_combines_current_and_previous_values():
    predictor = EMATrafficPredictor(alpha=0.5)

    predictor.update({SliceType.EMBB: 100.0})

    prediction = predictor.update(
        {
            SliceType.EMBB: 200.0,
        }
    )

    assert prediction[SliceType.EMBB] == 150.0


def test_alpha_controls_new_observation_weight():
    predictor = EMATrafficPredictor(alpha=0.8)

    predictor.update({SliceType.EMBB: 100.0})

    prediction = predictor.update(
        {
            SliceType.EMBB: 200.0,
        }
    )

    expected = 0.8 * 200.0 + 0.2 * 100.0

    assert prediction[SliceType.EMBB] == expected


def test_reset_clears_predictions():
    predictor = EMATrafficPredictor(alpha=0.5)

    predictor.update({SliceType.EMBB: 100.0})
    predictor.reset()

    assert predictor.predict() == {}


def test_invalid_alpha_is_rejected():
    with pytest.raises(ValueError):
        EMATrafficPredictor(alpha=0.0)


def test_negative_traffic_is_rejected():
    predictor = EMATrafficPredictor()

    with pytest.raises(ValueError):
        predictor.update(
            {
                SliceType.URLLC: -10.0,
            }
        )