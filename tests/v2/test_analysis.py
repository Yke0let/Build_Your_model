import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from vol25.v2.analysis import curves, episode_table, risk_table, wilson, window


def example():
    return pd.DataFrame(
        {
            "fill_time": [600, 660, 720, 780, 840, 900, -1],
            "decision_time": np.arange(540, 960, 60),
            "observed": [6] * 6 + [0],
            "first_target": [3, 3, 2, 3, 2, 1, 0],
            "first_adverse": [0, 0, 2, 1, 0, 0, 0],
            "priority": np.zeros(7, dtype=int),
        }
    )


def test_cutoff():
    lab = example().astype({"first_target": "int32", "first_adverse": "int32"})
    d, s, ep = window(lab, 900, 6)
    assert s.tolist() == [1, 1, 3, 2, -1, -1, -1]
    assert d.tolist() == [3, 3, 2, 1, 1, 0, 0]
    assert ep.tolist() == [600, 600, -1, -1, -1, -1, -1]
    e = episode_table(lab, d, ep, np.array([0, 1, 1, 0, 0, 1, 0], bool))
    assert len(e) == 1 and e.lag[0] == 1 and e.until_contact[0] == 4
    assert pd.isna(episode_table(lab, d, ep, np.zeros(7, bool)).alert[0])


def test_cohort():
    r = risk_table(example(), 1200, 2022, "down", {"horizons": [1, 3, 6]})
    assert r[0]["cohort"] == 1 and r[1]["aj_low"] == 1
    assert r[1]["ambiguous"] == 1 and r[1]["target_high"] == r[1]["target"] + 1
    assert r[0]["survival"] == 1
    assert np.isnan(wilson(0, 0)[0])
    assert wilson(1, 1)[1] == pytest.approx(1)


def test_average_precision():
    y = np.array([True, True, False, False])
    p = np.array([0.9, 0.4, 0.4, 0.2])
    bins = []
    data = curves({}, y, p, bins, [])
    assert data["pr_auc_ap"] == pytest.approx(average_precision_score(y, p))
    assert sum(b["n"] for b in bins) == 4
    with pytest.raises(ValueError):
        curves({}, y, p + 1, [], [])
