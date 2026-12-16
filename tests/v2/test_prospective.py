import numpy as np
import pytest

from vol25.v2.prospective import frozen
from vol25.v2.scoring import MEMBERS


def test_calibration_conflict_and_missing_member():
    raw = {m: np.array([[0.4, 0.7], [0.8, 0.6], [0.3, 0.3]]) for m in MEMBERS}
    cal = {
        m: {"down": {"fallback": "classe unique"}, "up": {"intercept": 0, "slope": 1}} for m in MEMBERS
    }
    threshold = {"consensus": [0.5, 0.5]}
    p, signals = frozen(raw, cal, threshold)
    np.testing.assert_allclose(p, raw["logit"])
    assert list(signals) == [1, -1, 0]
    del raw["logit"]
    with pytest.raises(ValueError):
        frozen(raw, cal, threshold)
