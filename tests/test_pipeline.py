"""Small offline end-to-end checks, including a real Parquet layout."""

import json

import numpy as np
import pandas as pd
import pytest

from vol25 import pipeline
from vol25.core import epoch, save
from vol25.economy import economic
from vol25.jobs import prepare_fold, work
from vol25.preparation import prepare, synthetic
from vol25.supervised import alert, baselines, combine
from vol25.validation import bootstrap


def test_final_closed_even_if_manifest_claims_otherwise(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "save", lambda *args: None)
    f = tmp_path / "forged.json"
    save(f, {"eligible": True})
    assert not pipeline.evaluate(f)["consumed"]
    with pytest.raises(ValueError):
        prepare(start="2024-12-01", end="2025-01-02", out=tmp_path)
    with pytest.raises(ValueError):
        pipeline.location("../Data")


def test_fold_full_inference_and_costs(tmp_path):
    df = synthetic(n=17 * 1440)
    df.time += epoch("2022-06-15") - epoch("2022-01-01")
    df.to_parquet(tmp_path / "Volatility_25_1s_Index_M1_test.parquet", index=False)
    base = tmp_path / "fold"
    info = {"profile": "smoke", "day": "2022-06-26", "base": str(base), "root": str(tmp_path)}
    digest = prepare_fold(info)
    x, y, train, infer, times, pos = [
        np.load(base / f"{k}.npy") for k in ("tab", "y", "train", "infer", "times", "pos")
    ]
    assert np.all(y[infer] == -1)
    task = work(
        {
            "name": "gru",
            "base": str(base),
            "dest": str(base / "gru"),
            "seed": 42,
            "batch_size": 256,
            "epochs": 1,
            "digest": digest,
        },
        "cpu",
    )
    assert task["infer"] == len(infer)
    models = baselines(x, y, train, infer, times, base, 42, 2)
    models["gru"] = np.load(base / "gru" / "proba.npy")
    lab = pd.read_parquet(base / "labels_60.parquet").iloc[pos[infer]].reset_index(drop=True)
    meta = json.loads((base / "fold.json").read_text())
    pred, ref = combine(models, lab, times[infer], meta["n_cal"], meta["cut"], base, 42, 241)
    t = times[infer] >= meta["cut"]
    # Changing later outcomes may change diagnostics, never a forecast.
    altered = lab.copy()
    altered.loc[t, "y"] = 0
    after, _ = combine(models, altered, times[infer], meta["n_cal"], meta["cut"], base, 42, 241)
    for key in pred:
        np.testing.assert_array_equal(pred[key], after[key])
    sig, _ = alert(pred["logit"], ref)
    bars = df.iloc[pos[infer[t]]].reset_index(drop=True)
    tr, d = economic(bars, sig[t], lab.scale.to_numpy()[t], 42, "logit")
    assert np.isclose(d["net"], tr.gross.sum() - len(tr) * 0.1)
    assert d["paired_lo"] is None
    assert (tr.fill_time > tr.decision_time).all()
    assert set(pd.read_parquet(base / "decisions.parquet")).isdisjoint(
        {"y", "label_end", "fill_price", "episode_id"}
    )


def test_bootstrap_equivalent_to_materialized():
    a = np.arange(47.0)
    idx = np.random.default_rng(42).integers(len(a), size=(500, 7))
    draws = (idx[:, :, None] + np.arange(7)).reshape(500, -1)[:, : len(a)] % len(a)
    expected = np.quantile(a[draws].mean(1), [0.025, 0.975])
    b = bootstrap(a, 7, reps=500)
    np.testing.assert_allclose([b["lo"], b["hi"]], expected)
