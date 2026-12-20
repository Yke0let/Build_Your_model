"""Contrôles de régression pour la contre-expertise de l'audit historique V2.2."""

import json

import numpy as np
import pandas as pd
import pytest

from vol25.audit.common import LIMIT
from vol25.audit.review import OUT, action, cents, decision_tape, transform
from vol25.audit.review_kernel import (
    FEE,
    LEVEL,
    STOP,
    confirmations,
    first_passage,
    trajectory,
)
from vol25.audit.review_windows import resolve


def test_conflicts_are_resolved_on_absolute_score():
    p = np.array([[0.6, 0.5], [0.61, 0.49], [0.49, 0.51], [0.61, 0.55], [0.61, 0.61], [0.66, 0.67]])
    np.testing.assert_array_equal(action(p, [0.6, 0.5]), [0, -1, 1, -1, 0, 1])


def test_calibration_and_precision_at_strict_threshold():
    p = np.array([[0.001830804318024315, 0.34838601668430125]])
    levels = [0.0018308042806370166, 0.5266827901171504]
    assert action(p, levels).item() == -1
    assert action(p.astype(np.float32).astype(float), levels).item() == 0
    empty = transform(p, {"down": {"fallback": "unique"}})
    np.testing.assert_array_equal(empty, p)
    out = transform(np.array([[0.0, 1.0]]), {"down": {"slope": 1.0, "intercept": 0.0}})
    np.testing.assert_allclose(out, [[1e-6, 1.0]])


def test_cent_grid_rejects_fraction():
    np.testing.assert_array_equal(cents([0.1 + 0.2, -16000.01]), [30, -1600001])
    with pytest.raises(AssertionError):
        cents([16000.009])


@pytest.mark.parametrize("d", [-1, 1])
@pytest.mark.parametrize("offset", [0, 1])
def test_mirrored_threshold_and_net(d, offset):
    op = 100_000_000
    p = np.full((4, 4), op, np.int64)
    i = 1 if d > 0 else 2
    p[2, i] += d * (LEVEL + offset)
    p[2, 3] += d * (LEVEL + offset)
    p[3] = p[2, 3]
    t = np.arange(4) * 60
    first = first_passage(t, p[:, 0], p[:, 1], p[:, 2], d)
    assert first[0, 1] == offset
    dur, status = resolve(first)
    assert (dur[0], status[0]) == ((1, 1) if offset else (2, -1))
    gross, net, mfe, mae, dd, at, when, tie = trajectory(
        t, p, 2, 3, d, 240, "boundary", False, False, 20160
    )
    assert gross == mfe == LEVEL + offset and net == gross - FEE
    assert mae == dd == tie == 0
    assert (at, when) == ((2, 180) if offset else (-1, -1))


@pytest.mark.parametrize("d", [-1, 1])
def test_both_contacts_no_imposed_intrabar_order(d):
    op = np.full(4, 100_000_000, np.int64)
    h, lo = op.copy(), op.copy()
    h[3] += LEVEL + 1 if d > 0 else STOP
    lo[3] -= STOP if d > 0 else LEVEL + 1
    t = np.arange(4) * 60
    unknown = first_passage(t, op, h, lo, d)
    assert resolve(unknown)[1][0] == 3
    op[3] = op[2] - d * STOP
    adverse = first_passage(t, op, h, lo, d)
    assert resolve(adverse)[1][0] == 2
    assert resolve(adverse, np.ones(4, int))[1][0] == -1


@pytest.mark.parametrize("d", [-1, 1])
def test_future_and_holes_do_not_enter_visible_window(d):
    rng = np.random.default_rng(37)
    n = 600
    t = np.arange(n) * 60
    t[147:] += 60
    op = 100_000_000 + rng.integers(-10000, 10001, n).cumsum()
    hi = op + rng.integers(0, 850000, n)
    lo = op - rng.integers(0, 850000, n)
    original = first_passage(t, op, hi, lo, d)
    hi[147:] += 2 * LEVEL
    lo[147:] -= 2 * LEVEL
    changed = first_passage(t, op, hi, lo, d)
    assert not original[145:147].any()
    np.testing.assert_array_equal(original[:147], changed[:147])
    assert np.any(original[147:] != changed[147:])


def test_order_book_rejections_occupancy_and_expired_trigger():
    t = np.arange(13) * 60
    t[8:] += 60
    alerts = np.array([1, 1, 0, 0, 1, 1, 1, 1, 0, 1, 0, 1, 1])
    origins = np.arange(len(t))
    origins[5] = 4
    entries = pd.DataFrame(
        {"decision": [0, 9], "b": [4, 11], "trigger_time": [60, t[9] + 60], "side": [1, 1]}
    )
    stats, refused = decision_tape(t, alerts, entries, origins)
    assert stats["occupied"] == 3 and stats["stale"] == 1
    assert stats["rejected_end"] == 1 and stats["rejected_gap"] == 2
    np.testing.assert_array_equal(refused, [6, 7, 12])


def test_confirmation_needs_full_post_alert_candles():
    t = np.arange(10) * 60
    price = np.full((10, 4), 1000000)
    price[:, 3] += 3
    base = np.zeros(len(t), np.int8)
    base[1] = 1
    alert, source = confirmations(t, price, base, 3, 2)
    assert alert[8] == 1 and alert.sum() == 1 and source[8] == 1
    t[6:] += 60
    assert not confirmations(t, price, base, 3, 2)[0].any()


def test_cannot_skip_a_stop():
    t = np.arange(7) * 60
    p = np.full((7, 4), 10000000)
    p[3, 2] -= STOP
    with pytest.raises(ValueError, match="terminal"):
        trajectory(t, p, 2, 6, 1, 420, "boundary", False, False, 20160)


@pytest.mark.skipif(not (OUT / "parity.csv").exists(), reason="Exécuter la revue des scores")
def test_complete_scans_are_reconciled():
    scan = pd.read_csv(OUT / "parity.csv")
    assert scan.groupby(["year", "seed"]).size().eq(46).all()
    assert scan.rows.sum() == 96810864 and scan.delta.sum() == 0
    assert scan.float32_changed.sum() == 1792587 and scan.float32_filled.sum() == 67
    assert scan.query("method=='consensus'").float32_changed.sum() == 2
    replay = pd.read_csv(OUT / "decisions.csv")
    n = replay[["occupied", "stale", "rejected", "trades"]].sum(axis=1)
    np.testing.assert_array_equal(n, replay.alerts)
    assert len(replay) == 420 and replay.trades.sum() == 78062
    refused = pd.read_csv(OUT / "rejections.csv")
    assert len(refused) == replay.rejected.sum() == 142 and refused.reason.eq("gap").all()
    assert refused.decision_time.max() < LIMIT


@pytest.mark.skipif(not (OUT / "clocks.csv").exists(), reason="Exécuter la revue des contacts")
def test_all_labels_and_multiplicity():
    times = pd.read_csv(OUT / "clocks.csv")
    n = times[["wins", "adverse", "expired", "ambiguous", "censored", "unavailable"]].sum(axis=1)
    np.testing.assert_array_equal(n, times.rows)
    all_times = times.query("year==0")
    assert all_times.rows.sum() == 4813806 and all_times.episodes.sum() == 195
    assert all_times.trades.sum() == 943 and all_times.alerts.sum() == 2896
    assert times.query("side=='down' and year!=0").cal_wins.tolist() == [1, 284]
    checks = json.loads((OUT / "crosschecks.json").read_text())
    assert checks["calibration"] == {"tests": 978, "significant": 20}
    assert checks["global"] == {"tests": 422, "significant": 1}
    assert checks["legacy"]["trades"] + checks["factor"]["trades"] == 928006


@pytest.mark.skipif(not (OUT / "reader.json").exists(), reason="Exécuter la revue de Chromium")
def test_browser_parity_record():
    summary = json.loads((OUT / "reader.json").read_text())
    checks = pd.read_csv(OUT / "reader.csv")
    assert not summary["external"] and not summary["errors"]
    assert len(checks) == 140 and checks.total.sum() == summary["total"] == 73660440
    assert checks.changed.sum() == summary["changed"] == 0
    assert summary["checked"] == checks.checked.sum() >= 18060


@pytest.mark.skipif(not (OUT / "stale.csv").exists(), reason="Exécuter la revue des confirmations")
def test_every_stale_origin_in_previous_occupancy():
    stale = pd.read_csv(OUT / "stale.csv")
    assert len(stale) == 5934 and not stale.duplicated(["year", "seed", "name", "i"]).any()
    tr = pd.read_parquet(OUT.parent / "accounts/trades.parquet").set_index("id")
    past = tr.loc[stale.prior_id].reset_index(drop=True)
    np.testing.assert_array_equal(stale[["year", "seed", "name"]], past[["year", "seed", "name"]])
    assert (stale.trigger_time >= past.decision_time).all()
    assert (stale.trigger_time <= past.exit_time + 60).all()
    assert (stale.decision_time > past.exit_time).all()
    assert (stale.trigger_time < stale.decision_time).all()
