"""Rejeu local du détecteur logistique figé. Aucune émission d'ordre."""

import json
import time

import joblib
import numpy as np
import pandas as pd

from .core import save, table
from .data import FeatureStream
from .preparation import tabular
from .sim import diagnostics, simulate
from .validation import check_time


def replay(out, mode="paper", chunk=97):
    if mode not in ("paper", "demo") or chunk < 1:
        raise ValueError("Rejeu fictif uniquement")
    path = max(out.glob("????-??-??/*/logit.joblib"))
    folder = path.parent
    base = folder.parent
    model = joblib.load(path)
    calibration = joblib.load(folder / "consensus.joblib")["calibrators"]["logit"]
    threshold = json.loads((folder / "thresholds.json").read_text())["logit"]
    stored = pd.read_parquet(folder / "predictions.parquet", filters=[("model", "=", "logit")])
    first = stored.decision_time.iloc[0]
    bars = pd.read_parquet(base / "bars.parquet")
    stream = FeatureStream()
    view = bars.loc[
        (bars.time + 60 >= first) & (bars.time + 60 <= stored.decision_time.iloc[-1])
    ].reset_index(drop=True)
    stream.update(bars.loc[bars.time + 60 < first])
    batches = []
    durations = []
    for left in range(0, len(view), chunk):
        tic = time.perf_counter_ns()
        b = view.iloc[left : left + chunk]
        f = stream.update(b)
        raw = model.predict_proba(tabular(f))
        p = calibration.predict_proba(np.log(raw.astype(float).clip(1e-8, 1)))
        signal = np.where(p[:, [0, 2]].max(1) > threshold, np.sign(p[:, 2] - p[:, 0]), 0)
        u = f.M15_atr14.to_numpy()
        signal[~(u > 0)] = 0
        durations.append((time.perf_counter_ns() - tic) / 1e6)
        batches.append(
            pd.DataFrame(
                {
                    "decision_time": b.time.to_numpy() + 60,
                    "available_at": b.time.to_numpy() + 60,
                    "down": p[:, 0],
                    "neutral": p[:, 1],
                    "up": p[:, 2],
                    "signal": signal,
                    "scale": u,
                }
            )
        )
    log = pd.concat(batches, ignore_index=True)
    np.testing.assert_array_equal(log.decision_time, stored.decision_time)
    np.testing.assert_allclose(
        log[["down", "neutral", "up"]], stored[["down", "neutral", "up"]], atol=1e-9
    )
    np.testing.assert_array_equal(log.signal, stored.signal)
    for k in ("decision_id", "model_version", "model", "fold", "train_cutoff", "base_cutoff", "seed"):
        log[k] = stored[k].to_numpy()
    check_time(log.available_at, log.decision_time)
    tr = simulate(view, log.signal, log.scale, source="logit")
    expected = pd.read_parquet(folder / "trades.parquet", filters=[("source", "=", "logit")])
    pd.testing.assert_frame_equal(
        tr, expected.reset_index(drop=True), check_categorical=False, check_dtype=not tr.empty
    )
    dest = out / mode
    table(dest / "decisions.parquet", log)
    table(dest / "trades.parquet", tr)
    summary = {
        "mode": mode,
        "path": str(folder),
        "parity": True,
        "n": len(log),
        "model": "logit",
        "chunk": chunk,
        "milliseconds_per_chunk": dict(
            zip(("p50", "p95", "p99"), np.percentile(durations, [50, 95, 99]))
        ),
        "portfolio": diagnostics(tr, len(view)),
    }
    save(dest / "summary.json", summary)
    return summary
