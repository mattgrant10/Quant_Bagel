import pytest
from ah.models.calibration import expected_calibration_error


def test_upper_endpoint_is_in_the_last_bin():
    assert expected_calibration_error([0, 0], [0.0, 1.0]) == 0.5


def test_invalid_probabilities_do_not_disappear_from_bins():
    with pytest.raises(ValueError):
        expected_calibration_error([1], [1.01])
