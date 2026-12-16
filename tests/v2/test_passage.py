import numpy as np
import pandas as pd
import pytest

from V25_LAB_16000.vol25_v21.labels import first_passage
from vol25.core import RESERVED
from vol25.v2.barriers import label, outcome
from vol25.v2.passage import candidates, groups, plan, prices
from vol25.v2.scoring import calibrate, decide, history_signal


def bars(rows):
    a = pd.DataFrame(rows, columns=["open", "high", "low", "close"], dtype=float)
    a["time"] = np.arange(len(a)) * 60 + 1609459200
    return a


def flat(n=6):
    return bars([[100000] * 4] * n)


@pytest.mark.parametrize("d", [1, -1])
@pytest.mark.parametrize(("delta", "expected"), [(15999.99, 0), (16000, 0), (16000.01, 1)])
def test_tick(d, delta, expected):
    f = flat()
    f.loc[2, "high" if d == 1 else "low"] = 100000 + delta * d
    p = plan() | {"horizon": 3, "horizons": [3, 5]}
    lab = label(f, d, p)
    assert lab.status.iloc[0] == expected
    assert lab.fill_time.iloc[0] == f.time.iloc[2]
    assert lab.status.iloc[-1] == -1
    assert lab.status.iloc[-2] == -1
    assert lab.duration.iloc[0] == (1 if expected else 3)


@pytest.mark.parametrize("d", [1, -1])
def test_tie_open_first_gap(d):
    f = flat()
    f.loc[3, ["high", "low"]] = [120000, 80000]
    assert label(f, d).status.iloc[0] == 3
    f.loc[3, "open"] = 100000 + 17000 * d
    assert label(f, d).status.iloc[0] == 1
    assert label(f, -d).status.iloc[0] == 2
    f.loc[3:, "time"] += 60
    assert label(f, d).status.iloc[0] == -1
    assert label(f, d).duration.iloc[0] == 1
    assert label(f, d).duration.iloc[1] == 0


@pytest.mark.parametrize("d", [1, -1])
def test_exact_scanner(d):
    rng = np.random.default_rng(4)
    f = flat(1200)
    op = 110000 + rng.normal(0, 1350, len(f)).cumsum()
    hi = op + rng.uniform(0, 4700, len(f))
    lo = op - rng.uniform(0, 4700, len(f))
    f[["open", "high", "low", "close"]] = np.round(np.column_stack([op, hi, lo, (hi + lo) / 2]), 2)
    f.loc[623:, "time"] += 60
    f.loc[1000:, "time"] += 600
    p = plan() | {"horizon": 50, "horizons": [50, 100]}
    t, (o, h, l, _c) = prices(f)
    seg = np.cumsum(np.r_[1, np.diff(t) != 60])
    ix = candidates(t) + 2
    y = label(f, d, p)
    duration, status = first_passage(
        h, l, ix, o[ix], np.full(len(ix), d), horizon=50, target=1600000, adverse=800000, segment=seg
    )
    np.testing.assert_array_equal(duration, y.duration.to_numpy()[ix - 2])
    np.testing.assert_array_equal(status, y.status.to_numpy()[ix - 2])
    for i in ix:
        stop = i
        best = worst = dd = 0
        code = 0
        for j in range(i, i + 50):
            if j == len(f) or seg[j] != seg[i]:
                code = -1
                break
            upper, lower = (h[j] - o[i], l[j] - o[i]) if d > 0 else (o[i] - l[j], o[i] - h[j])
            best = max(best, upper)
            worst = max(worst, -lower)
            dd = max(dd, best - lower)
            stop = j + 1
            if best > 1600000 or worst >= 800000:
                code = int(best > 1600000) + 2 * int(worst >= 800000)
                break
        row = y.iloc[i - 2]
        assert row.status == code and row.duration == stop - i
        assert (row.mfe, row.mae, row.drawdown) == (best / 100, worst / 100, dd / 100)
    subset = label(f.iloc[100:750], d, p)
    pd.testing.assert_frame_equal(
        subset.iloc[:-103].drop(columns=["episode", "episode28"]),
        y.iloc[100:647].reset_index(drop=True).drop(columns=["episode", "episode28"]),
    )


def test_trailing_priority_and_forbidden():
    f = flat()
    f.loc[3, ["open", "high", "low", "close"]] = [115000, 120000, 109000, 119000]
    assert label(f, 1).trail_low.iloc[0] == 1
    f.loc[5, "time"] = RESERVED
    with pytest.raises(ValueError):
        label(f, 1)
    assert outcome(200, 0, 0, 0, 60)[1] == 0


def test_groups_and_thresholds():
    np.testing.assert_array_equal(
        groups(np.array([1, 2, 6, 10]), np.array([5, 7, 10, 11]), np.ones(4, bool)), [1, 1, 1, 10]
    )
    x = np.array([[0.2, 0.8], [0.8, 0.8], [0.8, 0.6], [0.5, 0.5]])
    assert decide(x, np.array([0.5, 0.5])).tolist() == [1, 0, -1, 0]
    p = np.random.default_rng(3).uniform(size=(3000, 2))
    t = np.arange(len(p)) * 60
    a = history_signal(t, p, 0.99)
    p[2000:] = 1 - p[2000:]
    np.testing.assert_array_equal(a[:2000], history_signal(t, p, 0.99)[:2000])
    original, info = calibrate(x[:, 0], np.arange(4), np.full(4, 2))
    assert info["fallback"] and np.array_equal(original, x[:, 0])
