"""Independent statistical, availability and forecast checks for the coordinator's modules."""

from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
import pytest

from vol25 import data, validation
from vol25.core import RESERVED, epoch, protocol, sha
from vol25.economy import matched
from vol25.events import labels
from vol25.feeds import Cursor, MinuteDecisions, Quote
from vol25.longstudy import _predict
from vol25.supervised import alert, combine, risks


def test_protocol_preregistration():
    for entry in Path("docs/PROTOCOLE.sha256").read_text().splitlines():
        digest, filename = entry.split()
        assert sha(filename) == digest
    c, _ = protocol()
    assert not c["eligible"] and epoch(c["reserved"]) == RESERVED
    assert c["min_episodes"] >= int(np.ceil((1.96 * 0.5 / 0.05) ** 2))
    assert c["embargo_minutes"] >= max(c["horizons"]) + 1


def test_long_rolling_poison_delayed_labels():
    # Saturate the calibration tail with unresolved positives. A strictly past fit
    # must ignore them even if the historical labels appear to be in the train window.
    rng = np.random.default_rng(34)
    t = np.arange(epoch("2022-11-01"), RESERVED, 7200)
    y = np.tile(np.arange(3), len(t) // 3 + 1)[: len(t)]
    x = rng.normal(size=(len(t), 4))
    r = t + 3600
    meta = epoch("2023-01-01") - 5 * 86400
    poisoned = (t >= meta - 10 * 86400) & (t < meta - 86400)
    r[poisoned] = meta + 60
    e = np.full(len(t), -1)
    plan = (45, 30, "rolling", ("M1",), "atr", False, 42)
    c, _ = protocol()
    _, a, sig, fold, fa = _predict(t, x, y, r, e, plan, c)
    y[poisoned] = (y[poisoned] + 1) % 3
    _, b, two, _, fb = _predict(t, x, y, r, e, plan, c)
    np.testing.assert_array_equal(a[fold == 0], b[fold == 0])
    np.testing.assert_array_equal(sig[fold == 0], two[fold == 0])
    assert fa[0]["max_label_end"] == fb[0]["max_label_end"] < meta


def test_embargo_groups_and_exit():
    t = np.arange(20) * 60
    resolved = t + 60
    episode = np.full(20, -1)
    episode[3:9] = 11
    closed = t + 60
    closed[2] = 600
    tr, te = validation.split(t, resolved, episode, 600, 1200, embargo=3, exit_time=closed)
    assert tr.tolist() == [0, 1]
    assert te.tolist() == list(range(10, 20))


def test_matched_calendar_size_and_exposure():
    # Constant unit slope returns exactly the signed duration at every insertion.
    n = 4000
    df = pd.DataFrame(
        {"time": np.arange(n) * 60, "open": 100 + np.arange(n), "close": 101 + np.arange(n)}
    )
    trades = pd.DataFrame(
        {
            "fill_time": [60 * 3, 60 * 31, 60 * 1999],
            "side": [1, -1, 1],
            "bars": [3, 6, 11],
            "size": [1.0, 0.5, 0.2],
        }
    )
    baseline = matched(df, trades, np.ones(n), seed=4, reps=53)
    assert baseline.shape == (53, 3)
    np.testing.assert_allclose(baseline.sum(1), 3.0 - 3.0 + 2.2 - 0.1 * 1.7)
    with pytest.raises(ValueError):
        matched(df, trades, np.full(n, np.nan))


def test_atr_gap_and_close_by_hand():
    n = 15 * 15
    t = epoch("2023-12-31") + np.arange(n) * 60
    op = 100 + np.arange(n) // 15 * 3.0
    df = pd.DataFrame({"time": t, "open": op, "high": op + 1.0, "low": op - 0.5, "close": op + 0.5})
    # First TR = 1.5, subsequent TR = 3.5 from previous close to next high.
    for partial in (False, True):
        x = data.features(df, ("M15",), partial)
        assert np.isnan(x.M15_atr14.iloc[208])
        assert x.M15_atr14.iloc[209] == pytest.approx((1.5 + 13 * 3.5) / 14)
        assert x.M15_atr14.iloc[224] == pytest.approx(3.5)
        missing = data.features(df.drop(210), ("M15",), partial)
        assert not missing.M15_mask.iloc[-1]


def test_tick_decision_ignores_trigger_price():
    left = epoch("2023-12-31 23:59:00")

    def replay(trigger):
        feed = MinuteDecisions(lambda f: f.M1_close.item())
        for k in range(61):
            px = 100.0 + k if k < 60 else trigger
            row = feed.append(Quote((left + k) * 1000, px, perf_counter_ns(), "mock", True))
        return row

    assert replay(12345.0)["decision"] == replay(1.0)["decision"] == 159.0
    cursor = Cursor(clock=lambda: 10.0)
    with pytest.raises(ValueError):
        cursor.ingest(9000, 105.0, perf_counter_ns(), "mt5_bid", ask=104.0)


def test_consensus_invariant_to_future_targets(tmp_path):
    n, cal = 3600, 2700
    rng = np.random.default_rng(7)
    raw = {name: rng.dirichlet([1.0, 3.0, 1.0], size=n) for name in ["model1", "model2", "model3"]}
    t = np.arange(n) * 60
    lab = pd.DataFrame({"y": np.tile([-1, 0, 1], n // 3), "label_end": t + 3600})
    first, mask = combine(raw, lab, t, cal, t[cal], tmp_path, 42, 241)
    lab.loc[cal:, "y"] *= -1
    second, mask2 = combine(raw, lab, t, cal, t[cal], tmp_path, 42, 241)
    np.testing.assert_array_equal(mask, mask2)
    assert not mask[cal:].any() and mask.sum() == cal // 3
    for name in first:
        np.testing.assert_allclose(first[name], second[name], atol=1.0e-12)
        a, h = alert(first[name], mask)
        changed = second[name].copy()
        changed[cal + 10 :] = [0.95, 0.04, 0.01]
        b, q = alert(changed, mask)
        np.testing.assert_array_equal(a[: cal + 10], b[: cal + 10])
        assert q == h


def test_risk_predictors_ignore_score_targets(tmp_path):
    rng = np.random.default_rng(7)
    n = 1600
    x = rng.normal(size=(n, 3))
    op = 100 + rng.normal(0, 0.05, n).cumsum()
    df = pd.DataFrame(
        {"time": np.arange(n) * 60, "open": op, "low": op - 0.2, "high": op + 0.2, "close": op}
    )
    lab = labels(df, np.ones(n), horizon=10)
    tr, te = np.arange(1200), np.arange(1300, 1500)
    a = risks(x, lab, tr, te, tmp_path, 42)
    lab.loc[te, "up_mfe"] = 1e9
    b = risks(x, lab, tr, te, tmp_path, 42)
    pd.testing.assert_frame_equal(a, b)


def test_replay_frozen_future_and_boundary(tmp_path):
    import json

    import joblib
    from sklearn.linear_model import LogisticRegression

    from vol25.preparation import synthetic, tabular
    from vol25.replay import replay
    from vol25.sim import simulate

    bars = synthetic(550)
    f = data.features(bars)
    x = tabular(f)
    y = np.arange(len(x)) % 3
    model = LogisticRegression(max_iter=500).fit(x[:220], y[:220])
    z = np.log(model.predict_proba(x).astype(float).clip(1.0e-8, 1))
    cal = LogisticRegression().fit(z[220:300], y[220:300])
    p = cal.predict_proba(z[300:510])
    subset = bars.iloc[300:510].reset_index(drop=True)
    unit = f.M15_atr14.to_numpy()[300:510]
    sig = np.sign(p[:, 2] - p[:, 0])
    base = tmp_path / "2023-01-01"
    part = base / "42"
    part.mkdir(parents=True)
    joblib.dump(model, part / "logit.joblib")
    joblib.dump({"calibrators": {"logit": cal}}, part / "consensus.joblib")
    (part / "thresholds.json").write_text(json.dumps({"logit": 0.0}))
    pd.DataFrame(
        {
            "model": "logit",
            "decision_time": subset.time + 60,
            "decision_id": subset.time + 60,
            "model_version": "mock",
            "train_cutoff": int(subset.time.iloc[0]),
            "fold": "2023-01-01",
            "base_cutoff": int(bars.time.iloc[220]),
            "seed": 42,
            "down": p[:, 0],
            "neutral": p[:, 1],
            "up": p[:, 2],
            "signal": sig,
        }
    ).to_parquet(part / "predictions.parquet")
    simulate(subset, sig, unit, source="logit").to_parquet(part / "trades.parquet")
    bars.loc[510:, ["open", "high", "low", "close"]] += 1000
    bars.to_parquet(base / "bars.parquet")
    assert replay(tmp_path, "paper", chunk=11)["parity"]
    bars.iloc[:510].to_parquet(base / "bars.parquet")
    assert replay(tmp_path, "demo", chunk=61)["parity"]
    pd.testing.assert_frame_equal(
        pd.read_parquet(tmp_path / "paper" / "decisions.parquet"),
        pd.read_parquet(tmp_path / "demo" / "decisions.parquet"),
        rtol=1.0e-9,
        atol=1.0e-9,
    )


def test_ineligible_manifest_is_not_user_override(monkeypatch, tmp_path):
    import json

    from vol25 import pipeline

    real = protocol()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pipeline, "protocol", lambda: real)
    fake = tmp_path / "forged.json"
    fake.write_text(json.dumps({"eligible": True, "run_id": "fake"}))
    decision = pipeline.evaluate(fake)
    assert not decision["consumed"] and decision["status"] == "refusé"
    with pytest.raises(ValueError):
        pipeline.location("../arbitrary")
