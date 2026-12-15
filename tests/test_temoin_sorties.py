"""Tests des décalages sur calendrier UTC et des barrières de sortie."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
import pytest

MODULE = run_path(str(Path(__file__).resolve().parents[1] / "scripts/temoin_sorties.py"))
COUNT, DAY, minutes, offsets, replay, shifted, summarize = (
    MODULE[name] for name in ("COUNT", "DAY", "minutes", "offsets", "replay", "shifted", "summarize")
)


def test_missing_minutes_do_not_shift_the_clock_or_create_data():
    ix = minutes([0, 60, DAY, 2 * DAY, 2 * DAY + 60], 0, 3)
    sig = np.array([1, 1, -1, 0, -1])
    np.testing.assert_array_equal(shifted(sig, ix, 3, 0), sig)
    np.testing.assert_array_equal(shifted(sig, ix, 3, 1), [0, -1, 1, -1, 0])
    with pytest.raises(ValueError):
        shifted(sig, ix, 3, 3)


@pytest.mark.parametrize("calendar", [[-60, 0], [0, 1], [0, DAY], [0, 0], [60, 0]])
def test_missing_or_invalid_times(calendar):
    with pytest.raises(ValueError):
        minutes(calendar, 0, 1)


def test_leap_and_nonleap_days():
    for year, days in [(2023, 365), (2024, 366)]:
        sample = offsets(days, year)
        assert len(np.unique(sample)) == COUNT
        assert np.all((sample > 0) & (sample < days))
        np.testing.assert_equal(sample, offsets(days, year))
        ix = np.array([0, (days - 1) * 1440])
        np.testing.assert_equal(shifted([0, 1], ix, days, 1), [1, 0])


def test_same_stop_same_latency_and_no_concurrent_positions():
    frame = pd.DataFrame(
        {"time": np.arange(6) * 60, "open": 100.0, "high": 100.2, "low": 99.9, "close": 100.0}
    )
    frame.loc[3, "low"] = 98.0
    result = replay(frame, np.ones(6), np.array([1, 1, 1, 0, 0, 0]), 1)
    assert result["trades"] == 1
    assert result["net"] == pytest.approx(-1.1)
    assert result["exposure"] == pytest.approx(2 / 1440)
    frame.loc[3, "low"] = 99.9
    frame.loc[3, "high"] = 102.5
    assert replay(frame, np.ones(6), np.array([1, 0, 0, 0, 0, 0]), 1)["net"] == pytest.approx(1.9)


def test_zero_shift_guard_and_sign_of_differences():
    rows = pd.DataFrame(
        {
            "year": 2023,
            "seed": 42,
            "name": "stacking",
            "lag_days": [0, *offsets(365, 2023)],
            "net": -365,
            "trades": 10,
            "exposure": 0.1,
            "net_day": -1.0,
            "gross_day": 0.0,
            "stress_day": -2.0,
            "trades_day": 10 / 365,
            "alerts": 20,
            "tradable_alerts": 19,
        }
    )
    ref = pd.DataFrame(
        [
            {
                "year": 2023,
                "seed": 42,
                "name": "stacking",
                "net": -365,
                "trades": 10,
                "exposure": 0.1,
                "net_per_day": -1.0,
                "mean": 0.5,
                "random_net_day": -1.5,
                "p_holm": 0.03,
            }
        ]
    ).set_index(["year", "seed", "name"])
    rows.loc[1:, "net_day"] = -0.8
    rows.loc[1:, "exposure"] = 0.11
    out = summarize(rows, ref).iloc[0]
    assert out.shifted_gap == pytest.approx(-0.2)
    assert out.exposure_delta_pp == pytest.approx(1.0)
    assert out.observed_above == 0
    rows.loc[0, "trades"] = 11
    with pytest.raises(AssertionError):
        summarize(rows, ref)
