import numpy as np
import pytest

from scripts import seuils


def test_strict_threshold_abstains_on_tie_and_invalid_atr():
    p = np.array([[0.3, 0.6, 0.1], [0.4, 0.2, 0.4], [0.6, 0.3, 0.1], [0.1, 0.3, 0.6], [0.1, 0.5, 0.4]])
    u = np.array([1, 1, np.nan, 0, 1])
    np.testing.assert_array_equal(seuils.alert(p, u, 0.3, 1), [0, 0, 0, 0, 1])


def test_thresholds_are_nested_and_not_quantiles():
    p = np.array([[0.1, 0.61, 0.29], [0.4, 0.5, 0.1], [0.1, 0.57, 0.33]])
    seq = [seuils.alert(p, np.ones(3), 0.3, m) for m in seuils.MULTIPLIERS]
    assert [np.count_nonzero(x) for x in seq] == [3, 2, 1, 1]
    for s in seq:
        assert s[1] == -1
    with pytest.raises(ValueError, match="Seuil"):
        seuils.alert(p, np.ones(3), 0.3, 0.8)


def test_malformed_probabilities():
    for p in [[1, 0, 1], [-1, 2, 0], [0, np.nan, 1]]:
        with pytest.raises(ValueError, match="Probabilités"):
            seuils.alert(np.array([p]), np.ones(1), 0.3, 1)


def test_calendar_restricts_annual_period():
    assert seuils.bounds(2023)[2] == 365
    assert seuils.bounds(2024)[2] == 366
    with pytest.raises(ValueError, match="interdite"):
        seuils.bounds(2025)


def test_parity_rejects_modified_metrics_but_allows_new_family_size():
    row = {"net": -1, "threshold": 0.3, "lower_simultaneous": -2}
    seuils.parity(row, {**row, "lower_simultaneous": -3})
    with pytest.raises(AssertionError, match="net"):
        seuils.parity(row, {**row, "net": 0})
