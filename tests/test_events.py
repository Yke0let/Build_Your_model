import numpy as np
import pandas as pd
import pytest

from vol25.events import Scale, catalogue, labels, matched_failures, partitioned_labels, snapshots


def bars(path):
    c = np.array(path, dtype=float) + 100
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame(
        {
            "time": 60 * np.arange(len(c)),
            "open": o,
            "high": np.maximum(o, c),
            "low": np.minimum(o, c),
            "close": c,
        }
    )


@pytest.mark.parametrize("side", [-1, 1])
def test_clean(side):
    df = bars(np.array([0, 0, 0.6, 1.2, 1.8, 2.4, 2, 2]) * side)
    r = labels(df, np.ones(len(df)), horizon=4).iloc[0]
    assert (r.decision_time, r.fill_time, r.label_end, r.y) == (60, 120, 360, side)
    assert r.fill_price == 100


def test_neutral_gaps_and_end():
    df = bars([0] * 8)
    events = labels(df, np.ones(8), horizon=3)
    assert events.y[:4].eq(0).all()
    assert events.y[4:].isna().all()
    assert events.status.iloc[-1] == "censored"
    df.loc[3:, "time"] += 60
    assert labels(df, np.ones(8), horizon=3).iloc[0].status == "gap"


def test_simultaneous_bar_is_ambiguous():
    df = bars([0] * 8)
    df.loc[2, ["high", "low"]] = (103, 97)
    row = labels(df, np.ones(8), horizon=3).iloc[0]
    assert np.isnan(row.y) and row.status == "ambiguous"
    assert row.label_end == 180


def test_false_breakout():
    df = bars([0, 0, 0.8, 1.6, 0.0, 3.0, 4.0])
    row = labels(df, np.ones(7), horizon=5).iloc[0]
    assert row.y == 0 and row.hard_negative
    assert row.up_reason == "pullback"
    assert row.up_mae == 0 and row.up_pullback == pytest.approx(1.6)


def test_partition_and_oracle():
    rng = np.random.default_rng(42)
    path = np.r_[np.linspace(0, 12, 50), np.cumsum(rng.normal(0, 0.55, 200)) + 12]
    df = bars(path)
    df.loc[100:, "time"] += 60
    units = np.ones(len(df))
    units[105] = np.nan
    events = labels(df, units, 30)
    pd.testing.assert_frame_equal(events, labels(df, units, 30, reference=True))
    pd.testing.assert_frame_equal(events, partitioned_labels(df, units, 30, partition=16))
    assert events.episode_id[0:18].nunique() == 1 and events.episode_id.iloc[0] > 0
    assert (events.fill_time.dropna() > events.decision_time.loc[events.fill_time.notna()]).all()


def test_catalogue_and_snapshot():
    df = bars([0, 0, -1, 0, 1, 2, 1, 0, 1, 2])
    e = catalogue(df, np.ones(len(df)))
    row = e[e.direction == 1].iloc[0]
    assert (row.start_time, row.peak_time, row.correction_time) == (180, 360, 420)
    assert row.amplitude == 3 and row.minutes_to_target == 2 and row.max_pullback == 0
    assert row.kaufman == 1 and row.hits_30 == 2
    s = snapshots(df, e, leads=(0, 5))
    assert (s.decision_time < s.start_time).all()
    assert s.loc[s.episode_id.eq(180) & s.lead.eq(0), "close"].item() == 100


def test_quantile_trained_only_and_points(tmp_path):
    df = bars([0] * 6)
    q = Scale.quantile([1, 1, 1, 9, 9, 9], df.time + 60, before=240)
    q.save(tmp_path / "scale.json")
    assert Scale.load(tmp_path / "scale.json") == q
    assert q.value == 1
    with pytest.raises(ValueError):
        q.transform(df, [])
    with pytest.raises(ValueError):
        Scale("points").transform(df, [])
    assert (Scale("points", 2.0, 0.1).transform(df, []) == 0.2).all()


def test_matched_failures():
    data = pd.DataFrame({"x": [0.0, 1.0, 2.0]})
    targets = pd.DataFrame(
        {"decision_time": [0, 60, 60000], "y": [1, 0, 0], "hard_negative": [False, True, True]}
    )
    assert matched_failures(data, targets).failure_id.item() == 60000
