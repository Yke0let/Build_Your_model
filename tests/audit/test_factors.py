"""Contrôles V2.2 sur grilles M1 synthétiques, sans ajustement sur les archives."""

import numpy as np
import pandas as pd
import pytest

from vol25.audit.factors import describe, paths
from vol25.audit.factors_kernel import (
    BASE,
    FIXED,
    account,
    blocks,
    bootstrap,
    execute,
    factors,
    paired_dates,
    strata,
    trajectories,
)
from vol25.core import RESERVED, epoch
from vol25.v2.portfolio_engine import FEE, HORIZON, STOP, TARGET, leg


def fixture(n=3001):
    t = epoch("2023-01-01") - 60 + 60 * np.arange(n, dtype=np.int64)
    p = np.full((n, 4), 4_000_000, dtype=np.int64)
    p[:, 1] += 5
    p[:, 2] -= 5
    return t, p


def test_scope():
    with pytest.raises(ValueError, match="Pli interdit"):
        paths(2022, 42)
    with pytest.raises(ValueError, match="Pli interdit"):
        paths(2023, 17)
    t, p = fixture(15)
    with pytest.raises(ValueError):
        strata(t + RESERVED - t[-1], p)
    t[-1] = t[0]
    with pytest.raises(ValueError):
        strata(t, p)


@pytest.mark.parametrize(("last", "bin_no"), [(7, 0), (8, 1), (11, 1), (12, 2)])
def test_volatility_boundaries_past_only_and_gap(last, bin_no):
    t, p = fixture()
    p[1440:1500, 1] = p[1440:1500, 2] + last
    x = strata(t, p)
    assert (x[:1499] % 4 == 3).all()
    assert x[1499] % 4 == bin_no
    p[1500:, 1] += 1000
    np.testing.assert_array_equal(x[:1500], strata(t, p)[:1500])
    t[1500:] += 60
    assert (strata(t, p)[1500:2999] % 4 == 3).all()


def test_paired_without_replacement():
    t, p = fixture()
    key = strata(t, p)
    src = np.r_[np.arange(240), [855, 900, 1580, 1599, 1900, 2976, 3000]]
    dst = paired_dates(blocks(key, src), len(src), np.random.default_rng(123))
    assert len(set(dst)) == len(src)
    np.testing.assert_array_equal(key[dst], key[src])
    # La tranche des premières heures existe également le lendemain.
    full = np.flatnonzero(key == key[0])
    entire = paired_dates(blocks(key, full), len(full), np.random.default_rng(123))
    assert set(entire) == set(full)


def test_lookup_agrees_with_original_v2_each_candidate_each_side():
    t, p = fixture(320)
    rng = np.random.default_rng(542)
    p += np.cumsum(rng.integers(-90_000, 90_001, len(p)))[:, None]
    p[:, 1] += rng.integers(0, STOP // 2, len(t))
    p[:, 2] -= rng.integers(0, STOP // 2, len(t))
    t[92:] += 60
    t[213:] += 180
    p[12, 1] = p[12, 0] + TARGET + 1
    p[12, 2] = p[12, 0] - STOP
    p[31, 1] = p[31, 0] + STOP
    p[31, 2] = p[31, 0] - TARGET - 1
    out = trajectories(t, p)
    assert (out[-2:] == -1).all()
    for i in range(len(t) - 2):
        if t[i + 2] - t[i] != 120:
            assert (out[i] == -1).all()
            continue
        np.testing.assert_equal(out[i, 1, 0], out[i, 1, 1] * [1, -1, 1])
        for k, side in enumerate([-1, 1]):
            b, gross, *_, when = leg(
                t,
                p,
                np.zeros((1, 2)),
                i + 2,
                side,
                0,
                np.zeros((1, 3), np.int8),
                np.zeros((0, 5)),
                HORIZON,
            )
            np.testing.assert_array_equal(out[i, 0, k], [b, gross, when])


@pytest.mark.parametrize("side", [-1, 1])
def test_threshold_exact_and_fixed_no_stop(side):
    t, p = fixture()
    k = (side + 1) // 2
    adverse = 2 if side == 1 else 1
    p[2, adverse] = p[2, 0] - side * (STOP - 1)
    p[3, adverse] = p[2, 0] - side * STOP
    p[FIXED + 1, 3] -= side * 4
    out = trajectories(t, p)
    np.testing.assert_array_equal(out[0, 0, k], [3, -STOP, t[3] + 60])
    np.testing.assert_array_equal(out[0, 1, k], [FIXED + 1, -4, t[FIXED + 1] + 60])
    p[3, :] = p[2, 0] - side * (STOP + 3)
    np.testing.assert_array_equal(trajectories(t, p)[0, 0, k], [3, -STOP - 3, t[3]])


def test_gap_liquidation_and_blocking():
    t, p = fixture(12)
    p[5:, :] += 50
    t[5:] += 120
    out = trajectories(t, p)
    np.testing.assert_array_equal(out[0, 1, 1], [5, 50, t[5]])
    idx = np.arange(12)
    side = np.ones(12, dtype=np.int8)
    a, blocked, rejected = execute(t, out, idx, side, 1, False)
    b, others, unfilled = execute(t, out, idx, side, 1, True)
    np.testing.assert_array_equal(a[:, 0], [0, 6])
    assert blocked == 10 and rejected == 0
    assert len(b) == 8 and others == 0 and unfilled == 4
    assert a[0, 4] == (t[5] - t[2]) // 60
    assert b[0, 2] == 50


def test_daily_midnight_in_previous_day_fee_once():
    t, _ = fixture()
    midnight = (t[0] + 60) + 86400
    rows = np.array(
        [[0, -1, FEE + 1, midnight, 1439, 1440], [1441, 1, FEE - 2, midnight + 180, 1, 1443]]
    )
    info, perday = account(rows, t, 3, 1, 2)
    np.testing.assert_array_equal(perday, [0.01, -0.02, 0])
    assert info["alerts"] == 5
    assert info["minutes"] == 1440
    assert info["net_day"] == pytest.approx(-0.01 / 3)
    assert info["gross_day"] - info["fee_day"] == pytest.approx(info["net_day"])
    with pytest.raises(ValueError, match="calendrier"):
        account(rows, t, 1, 0, 0)


def test_bootstrap_matches_naive_circular_blocks_with_remainder():
    diff = np.arange(1, 16) - 6
    block, reps = 4, 100
    computed = bootstrap(diff, block, 13, reps)
    draws = np.random.default_rng(13).integers(len(diff), size=(reps, 4))
    means = [
        np.mean([diff[(start + j) % len(diff)] for start in row for j in range(block)][: len(diff)])
        for row in draws
    ]
    expected = np.quantile(means, [0.025, 0.975])
    p = (1 + np.sum(np.abs(np.asarray(means) - diff.mean()) >= abs(diff.mean()))) / (1 + reps)
    np.testing.assert_allclose(
        [computed["lo"], computed["hi"], computed["effect"], computed["p"]], [*expected, diff.mean(), p]
    )
    for v in (diff[:7], np.ones(15), np.r_[np.zeros(12), 1, 2, 3]):
        assert np.isnan(bootstrap(v, block, 0, reps)["p"])
    with pytest.raises(ValueError):
        bootstrap([1, np.nan], block, 0, reps)


def test_ties_positivity_and_exposure_are_distinct():
    tape = pd.DataFrame({"net": [2.0, 2.0], "side": [1, -1]})
    draws = pd.DataFrame(
        {
            "net_day": [-1.0, 0.0, 1.0, 2.0, 3.0],
            "exposure": [0.1, 0.2, 0.3, 0.51, 0.7],
            "trades": [2] * 5,
            "up_trades": [1] * 5,
            "without_best": [-3.0] * 5,
            "without_worst": [3.0] * 5,
        }
    )
    row = describe({}, draws, 2.0, tape, 2, 1440)
    assert row["rank"] == 2
    assert row["positive"] == 3 / 5
    assert row["above"] == 2 / 5
    assert row["matched_n"] == 1 and row["matched_gap"] == 0
    miss = describe({}, draws, 2.0, tape, 2, 0)
    assert miss["matched_n"] == 0 and np.isnan(miss["matched_gap"])


def test_grid_synthetic_end_to_end():
    t, p = fixture()
    p += (np.arange(len(p)) * 500)[:, None]
    sig = np.zeros(len(p), np.int8)
    sig[[0, 5, 200, 600, 1500, 1600, 2500, 3000]] = [-1, 1, -1, 1, 1, -1, 1, 1]
    base = {"year": 2023, "seed": 42, "name": "consensus"}
    summary, contrasts, rows, trades, daily = factors(t, p, sig, base, 3, reps=3)
    grid = pd.DataFrame(summary)
    assert len(grid) == 16 and grid.identified.sum() == 12
    assert ((grid.timing == "matched") & (grid.direction == "observed")).equals(~grid.identified)
    assert len(contrasts) == 12 and all(np.isnan(c["p"]) for c in contrasts)
    assert (trades.fill_time - trades.decision_time == 60).all()
    assert len(rows) == 2 * (2 + 3 * 4)
    assert len(daily) == 3
    for row in grid.loc[grid.identified].itertuples():
        key = f"{row.mode}/{row.timing}/{row.direction}/{row.exit}"
        assert row.cost_100_net_day == pytest.approx(row.net_day)
        assert daily[key].mean() == pytest.approx(row.net_day)
        if (row.timing, row.direction, row.exit) == BASE:
            assert (row.trades == 7) == (row.mode == "isolated")
    random = pd.DataFrame(rows).query("direction == 'random'")
    assert random.groupby("draw").up_alerts.nunique().eq(1).all()
