"""Contrôles des alertes V2.2 sur bandes synthétiques et sortie locale disponible."""

import numpy as np
import pandas as pd
import pytest

from vol25.audit.triggers import DEST, first_contact, period_labels, pulse, stream
from vol25.audit.triggers_stats import alert_episodes, bootstrap, contrast
from vol25.core import RESERVED
from vol25.v2.barriers import outcome
from vol25.v2.pivots import _legs
from vol25.v2.portfolio_engine import HORIZON, STOP, TARGET


@pytest.mark.parametrize("d", [-1, 1])
def test_confirmation_et_premier_extreme_egal(d):
    x = np.array([0, STOP - 1, STOP, STOP, 0, 0, STOP]) * d
    t = np.arange(len(x)) * 60
    side, a = pulse(t, x, x)
    assert side.tolist() == [0, 0, d, 0, -d, 0, d]
    assert a[side != 0].tolist() == [0, 2, 4]
    t[3:] += 120
    side, a = pulse(t, x, x)
    assert a[4] == 3


def test_extension_prioritaire_et_limite_interdite():
    h = np.array([0, STOP, STOP + 1, STOP])
    l = np.array([0, STOP, 0, 1])
    s, a = pulse(np.arange(4) * 60, h, l)
    assert s.tolist() == [0, 1, 0, -1]
    assert a[3] == 2
    assert pulse(np.arange(4) * 60 + RESERVED - 240, h, l)[0].tolist() == [0, 1, 0, 0]


def test_reference_catalogue_et_futur_modifie():
    rng = np.random.default_rng(200)
    t = np.arange(24000) * 60
    t[5000:] += 600
    x = np.cumsum(rng.integers(-70000, 70000, len(t)))
    h = x + rng.integers(0, 150000, len(x))
    l = x - rng.integers(0, 150000, len(x))
    sides, anchors = pulse(t, h, l)
    old = _legs(t, h, l, np.full(len(t), STOP))
    assert [(anchors[i], sides[i], i) for i in np.flatnonzero(sides)] == [
        (r[0], r[2], r[3]) for r in old
    ]
    altered = x.copy()
    altered[13800:] *= -10
    new = pulse(t, altered + h - x, altered + l - x)
    np.testing.assert_equal(new[0][:13800], sides[:13800])
    np.testing.assert_equal(new[1][:13800], anchors[:13800])
    for k in range(4):

        def replay(series, side, width=k):
            p = np.column_stack((series, h, l, series + 1))
            return stream(t, p, side, width, t[-1] + 60)

        a = replay(x, sides)
        b = replay(altered, new[0])
        np.testing.assert_equal(a[0][:13800], b[0][:13800])
        np.testing.assert_equal(a[1][:13800], b[1][:13800])


@pytest.mark.parametrize("direction", [-1, 1])
def test_h4_entieres_non_consecutives_et_annulations(direction):
    t = np.arange(1400) * 60
    p = np.zeros((len(t), 4), np.int64)
    p[:, 3] = direction
    p[719, 3] = -direction
    sig = np.zeros(len(t), np.int8)
    sig[1] = direction
    for k, end in enumerate([1, 479, 959, 1199]):
        decision, source, _ = stream(t, p, sig, k, t[-1] + 60)
        assert np.flatnonzero(decision).tolist() == [end]
        assert source[end] == 1
    assert stream(t, p, sig, 1, 240 * 60)[2].cancel.iloc[0] == "boundary"
    sig[479] = -direction
    assert stream(t, p, sig, 1, t[-1] + 60)[2].cancel.iloc[0] == "opposite"
    t[350:] += 60
    assert stream(t, p, sig, 1, t[-1] + 60)[2].cancel.iloc[0] == "gap"


@pytest.mark.parametrize("d", [-1, 1])
def test_premier_contact_ouverture_stricte_ou_cloture(d):
    t = np.arange(5) * 60
    p = np.zeros((len(t), 4), np.int64)
    for gap, good, expected in [
        (TARGET, True, 180),
        (TARGET + 1, True, 120),
        (-STOP, False, 120),
        (-STOP + 1, False, 180),
    ]:
        p[2, 0] = d * gap
        assert first_contact(t, p, 1, 0, d, 2, good) == expected
    assert first_contact(t, p, 1, 0, d, 0, True) is None
    assert first_contact(t, p, 1, 0, d, HORIZON + 1, True) is None


def test_censure_frontiere_et_double_contact():
    obs = np.full(4, 3)
    _, status = outcome(obs, obs, obs, np.array([1, 2, 0, 1]), 3)
    assert status.tolist() == [1, 2, 3, 1]
    label = {
        "decision_time": np.arange(60, 300, 60),
        "fill_time": np.arange(120, 360, 60),
        "label_end": np.arange(300, 540, 60),
        "status": status,
    }
    part = period_labels(label, 0, 4, 60, 300)
    assert part["status"].tolist() == [1, -1, -1, -2]
    assert part["episode"].tolist() == [120, -1, -1, -1]


def test_union_transitive_inclut_tous_les_suivis():
    rows = pd.DataFrame(
        {
            "fill_time": [1, 3, 6, 9, 12],
            "label_end": [5, 7, 9, 10, 13],
            "status": [-1, 2, 1, 0, 3],
            "id": list("ABCDE"),
            "side": [1, -1, 1, -1, 1],
            "k": 0,
            "executable": 1,
            "executed": 0,
            "drawdown": 15,
            "net": np.nan,
            "delay_minutes": 1,
            "timely": 0,
        }
    )
    events, summary = alert_episodes(rows, 0, 14)
    assert events.loc[events.side == 0, "alerts"].tolist() == [3, 1, 1]
    assert events.loc[events.side == 0, "status"].tolist() == [1, 0, 3]
    totals = summary.set_index("side").loc[0]
    assert totals.precision == 0.5 and totals.first_precision == 0 and totals.fp_week == 0.5
    assert totals.all_lower == pytest.approx(1 / 3)
    assert totals.all_upper == pytest.approx(2 / 3)


def test_blocs_circulaires_et_incertitude():
    x = np.arange(61)
    starts = np.array([[60, 15, 58], [4, 26, 36]])
    expected = [sum(x[(np.arange(61) % 28 + indices[np.arange(61) // 28]) % 61]) for indices in starts]
    np.testing.assert_equal(bootstrap(x, starts, 28), expected)
    f = pd.DataFrame(
        {
            "year": 2020,
            "side": 1,
            "k": 0,
            "day": np.arange(112),
            "n": 1,
            "wins": 0,
            "matched": 0.4,
            "base_n": 10,
            "base_wins": 4,
        }
    )
    assert all(pd.isna(row["p"]) for row in contrast(f))
    f.loc[:55, "wins"] = 1
    for row in contrast(f):
        assert row["effect"] == pytest.approx(0.1)
        assert 0 < row["p"] <= 1 and row["lo"] < row["effect"] < row["hi"]


@pytest.mark.skipif(
    not (DEST / ".checkpoints/triggers.json").is_file(), reason="Résultats locaux non générés"
)
def test_toutes_les_alertes_historiques():
    s = pd.read_csv(DEST / "summary.csv").query("year==0 and side==0").sort_values("k")
    f = pd.read_csv(DEST / "alerts.csv")
    assert f.id.is_unique and len(f) == 935 * 4
    assert list(s.detected) == [112, 89, 71, 62] and set(s.catalog) == {308}
    assert set(s.episode_catalog) == {195}
    p = pd.read_csv(DEST / "overlap.csv").query("source=='descriptive'").sort_values("k")
    assert list(p.movements) == [112, 111, 87, 69] and set(p.n_clusters) == {69}
    assert p.clusters.iloc[-1] == 39
    assert (f.groupby("movement_id").k.nunique() == 4).all()
    assert (f.confirm_time < RESERVED).all()
    for record in s.itertuples(index=False):
        a = f[(f.k == record.k) & (f.executable == 1)]
        assert len(a) == record.executable and (a.fill_time < RESERVED).all()
        assert len(a) == record.resolved + record.ambiguous + record.censored
        assert ((a.fill_time - a.decision_time) == 60).all() and (
            a.decision_time >= a.confirm_time
        ).all()
        assert (a[a.status == 1].first_target <= a[a.status == 1].label_end).all()
        assert (a[a.status == 2].first_adverse <= a[a.status == 2].label_end).all()
        assert a[a.status.isin([-1, 0])].first_target.isna().all()
        assert a[a.status.isin([-1, 0])].first_adverse.isna().all()
        np.testing.assert_allclose(a.target - a.entry_price, a.side * 16000)
        np.testing.assert_allclose(a.stop - a.entry_price, -a.side * 8000)
        tr = a[a.executed == 1].sort_values("fill_time")
        assert len(tr) == record.trades and len(a) - len(tr) == record.refused
        np.testing.assert_allclose(tr.side * (tr.exit_price - tr.entry_price) - 100, tr.net, atol=1e-6)
        assert tr.net.sum() / record.days == pytest.approx(record.net_day)
        assert (tr.fill_time.to_numpy()[1:] > tr.exit_time.to_numpy()[:-1]).all()
    analogues = pd.read_csv(DEST / "analogues.csv")
    assert analogues.id.is_unique and len(analogues) == 8
    assert (analogues.groupby("route").result.nunique() == 2).all()
    assert analogues.id.isin(f.id).all()
    episode = pd.read_csv(DEST / "by_episode.csv").query("year==0 and side==0").sort_values("k")
    np.testing.assert_allclose(episode.net_day, s.net_day)
