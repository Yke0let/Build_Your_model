"""Contraintes algébriques, calendrier partagé, témoins et censures."""

import numpy as np
import pandas as pd
import pytest

from vol25.v3.paths import IDS, VIDEO, A, C
from vol25.v3.stats_blocks import audit_daily, calendar, circular, holm, independent, specs, validate
from vol25.v3.stats_patterns import frequency, matched, outside


@pytest.mark.parametrize(
    "changed,target",
    [
        ({}, (0, 0, 0)),
        ({"FI": 9, "FM": 9}, (9, 0, 0)),
        ({"FI": 11}, (5.5, 5.5, 11)),
        ({"SM": 4}, (-2, -2, 4)),
    ],
)
def test_signed(changed, target):
    x = {key: 13.0 + changed.get(key, 0) for key in IDS}
    np.testing.assert_allclose(independent(x), target)
    np.testing.assert_allclose(
        [sum(x[k] * v for k, v in row.items()) for row in list(specs().values())[:3]], target
    )


def test_holm():
    np.testing.assert_allclose(holm([0.5, 0.01, 0.012]), [0.5, 0.03, 0.03])
    np.testing.assert_allclose(holm([0.9, 0.9]), [1, 1])


def test_boot_exact():
    val = np.arange(71)
    x = np.column_stack([val, 2 * val, np.ones_like(val)])
    boot = circular(x, 17, 121)
    start = np.random.default_rng(42).integers(len(x), size=(121, 5))
    naive = np.array(
        [
            np.concatenate([x[(i + np.arange(17)) % len(x)] for i in starts])[:71].sum(0)
            for starts in start
        ]
    )
    np.testing.assert_array_equal(boot, naive)
    np.testing.assert_array_equal(boot[:, 1], 2 * boot[:, 0])
    np.testing.assert_array_equal(boot[:, 2], 71)
    for bad in (0, 72):
        with pytest.raises(ValueError):
            circular(x, bad)


def basic():
    rows = [
        {
            "day": i * 86400,
            "policy": p,
            "net": float(i),
            "latent": float(i),
            "realized": 0.0,
            "start_value": 0.0,
            "end_value": float(i),
            "minutes": 1440,
            "complete": True,
            "status": "simulé",
        }
        for p in IDS
        for i in range(2)
    ]
    return pd.DataFrame(rows)


def test_missing_policy_is_not_zero():
    x = basic()
    audit_daily(x)
    for bad in (
        x.iloc[1:],
        x[~x.policy.eq("FM")],
        pd.concat([x, x.iloc[:1]]),
        x.assign(status="manquant"),
        x.assign(minutes=1439),
        x.assign(day=x.day * 2),
    ):
        with pytest.raises(ValueError):
            audit_daily(bad)


def test_mutate_actual_balance():
    x = basic()
    x.loc[2, "end_value"] = 100.0
    with pytest.raises(AssertionError):
        audit_daily(x)


def test_calendar():
    start, end = VIDEO
    days = np.arange(start - 86400 * 3, end + 86400 * 3, 86400)
    d = pd.DataFrame({"policy": "SI", "day": days, "date": "a", "minutes": 1440, "complete": True})
    b = pd.DataFrame({"fill_time": [start - 86450, end - 100], "exit_time": [start + 61, end + 86401]})
    cal = calendar(d, b)
    assert cal[cal.outside].index.tolist() == [days[0], days[-1]]
    f = pd.DataFrame({"t": [start - 12 * 86400, end + 1200, end + 24 * 14400]})
    assert outside(f).tolist() == [False, False, True]


def test_match_controls():
    y = pd.DataFrame(
        {
            "fold": [2021] * 5,
            "cell": [0, 0, 0, 1, 2],
            "active": [True, False, False, True, False],
            "win": [1.0, 0.0, 0.0, -5.0, 999],
            "t": np.arange(5) * 86400,
        }
    )
    z = matched(y, "win", block=3, draws=500)
    assert z["mean"] == z["delta"] == 1 and z["controls"] == 2 and z["treated"] == 1


def test_ambiguity_bounds():
    frame = pd.DataFrame(
        {
            "status_240": [0, 1, 2, 3, -1],
            "duration_240": [240, 2, 13, 19, 30],
            "fill_time": 42,
            "valid": True,
            "selected": True,
        }
    )
    result = frequency(frame, 1, 240)
    for row in result:
        assert row["worst"] == 0.25 and row["best"] == 0.5
        assert row["precision"] == pytest.approx(1 / 3) and row["gap"] == 1


@pytest.mark.skipif(not (C / "contrastes.csv").exists(), reason="nécessite les sorties indépendantes")
def test_real_contrasts():
    recalc = validate()
    assert recalc["days"] > 0 and len(recalc["effect"]) == 3
    table = pd.read_csv(C / "contrastes.csv")
    assert len(table) == len(specs()) * 6
    assert not table.duplicated(["contrast", "sample", "block"]).any()
    assert table.confirmatory.sum() == 3
    assert (table.p_holm >= table.p).all()


@pytest.mark.skipif(
    not (A / "stats/episodes.parquet").exists(), reason="nécessite la réconciliation locale"
)
def test_episode_containment():
    ep = pd.read_parquet(A / "stats/episodes.parquet")
    assert ((ep.cluster <= ep.episode) & (ep.episode < ep["last"])).all()
    assert not ep.duplicated(["side", "episode"]).any()
    groups = ep.groupby("cluster")["last"].max()
    assert (groups.index.to_numpy()[1:] >= groups.to_numpy()[:-1]).all()
