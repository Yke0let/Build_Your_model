from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.risque_annuel import KEYS, forecast, score
from vol25.core import RESERVED, epoch


def detector(t):
    day = "2024-01-01"
    times = np.array(t)
    scale = np.array([2, 2, 2, 0.0])
    probabilities = np.array([[0.1, 0.2, 0.7], [0.6, 0.1, 0.3], [0.65, 0.1, 0.25], [0.1, 0.2, 0.7]])
    forest = SimpleNamespace(
        estimators_=[
            SimpleNamespace(predict=lambda x: np.zeros((len(x), 10))),
            SimpleNamespace(predict=lambda x: np.ones((len(x), 10))),
        ]
    )
    fold = {"day": day, "cut": epoch(day), "cal_begin": epoch(day) - 500}
    return forecast(times, scale, probabilities, forest, np.ones((4, 3)), 0.6, 2024, 42, fold, "test")


def test_year_and_strict_decisions():
    times = epoch("2024-01-01") + np.arange(4) * 60
    df = detector(times)
    assert df.signal.tolist() == [1, 0, -1, 0]
    np.testing.assert_equal(df[KEYS].to_numpy(), 0.5)
    np.testing.assert_equal(df[[k + "_sd" for k in KEYS]].to_numpy(), 0.5)
    for wrong in (times[::-1], times - 60, times - times[-1] + RESERVED):
        with pytest.raises(ValueError):
            detector(wrong)


def test_risk_constants_and_censorship():
    times = epoch("2024-01-01") + np.arange(4) * 60
    df = detector(times)
    labels = pd.DataFrame({"decision_time": times, "y": [1, 0, None, None], "scale": 2.0})
    for side in ("down", "up"):
        labels[side + "_minutes"] = [60, 20, 0, 0]
        labels[side + "_reason"] = ["target", "pullback", "invalid", "censored"]
        for what in ("mae", "mfe", "pullback"):
            labels[side + "_" + what] = [4, 0, 300, 300]
    table = score(df, labels, np.ones(10)).set_index(["target", "scope"])
    assert table.at[("down_correction", "resolved"), "mse"] == 0.25
    assert table.at[("down_minutes", "alerts"), "n"] == 0
    assert table.at[("up_minutes", "alerts"), "mae"] == 59.5
    assert table.at[("up_mfe_atr", "resolved"), "mse_constant"] == 1
    assert table.at[("down_pullback_atr", "resolved"), "observed"] == 1
    with pytest.raises(AssertionError):
        score(df, labels.iloc[::-1], np.ones(10))
