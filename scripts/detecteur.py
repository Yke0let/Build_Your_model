"""Reconstruction CPU du consensus et des risques à partir des seuls poids locaux figés."""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from vol25 import discovery
from vol25.core import RESERVED, epoch, save, sha, table
from vol25.data import FeatureStream
from vol25.models import METHODS, Model
from vol25.pipeline import location
from vol25.preparation import sequences, tabular
from vol25.supervised import BASE


def read_json(file):
    return json.loads(file.read_text())


def checked(root, files, file):
    expected = files.get(str(file.relative_to(root)))
    if not expected or sha(file) != expected:
        raise ValueError(f"Fichier absent du gel ou altéré {file}")
    return file


class Detector:
    """Aucun ajustement et aucune lecture de cible. Les dates sont en secondes UTC."""

    def __init__(self, root, day, seed):
        self.date = epoch(day)
        if self.date >= RESERVED or pd.Timestamp(self.date, unit="s").strftime("%Y-%m-%d") != day:
            raise ValueError("Pli en dehors du développement")
        self.seed = int(seed)
        self.day = day
        self.path = root / day / str(self.seed)
        self.version = read_json(root / "state.json")["version"]
        frozen = read_json(root / "frozen.json")

        def verify(file):
            return checked(root, frozen["files"], file)

        self.threshold = read_json(verify(self.path / "thresholds.json"))["stacking"]
        self.bundle = joblib.load(verify(self.path / "consensus.joblib"))
        self.risk = joblib.load(verify(self.path / "risk.joblib"))
        self.models = {}
        self.probes = {}
        for name in self.bundle["methods"]:
            if name in BASE:
                self.models[name] = joblib.load(verify(self.path / f"{name}.joblib"))
                continue
            state = torch.load(
                verify(self.path / name / "weights.pt"), map_location="cpu", weights_only=True
            )
            if name in METHODS:
                model = Model(name)
                if state["config"]["name"] != name or state["config"]["drop"] is not None:
                    raise ValueError("Mauvais modèle temporel")
            else:
                if state["last_train"] >= self.date or state["name"] != name:
                    raise ValueError("Poids postérieurs ou erronés")
                model = discovery.build(name)
                if name in discovery.REPRESENTATIONS:
                    self.probes[name] = joblib.load(verify(self.path / name / "probe.joblib"))
            model.load_state_dict(state["model"])
            self.models[name] = model.eval()

    @torch.inference_mode()
    def predict(self, bars, features, indices):
        times = bars.time.to_numpy()[indices] + 60
        if len(times) == 0 or times.min() < self.date or times.max() >= RESERVED:
            raise ValueError("Horodatages non admissibles")
        known = features.iloc[indices]
        x = tabular(known)
        raw = torch.from_numpy(sequences(bars, features, indices))
        preds = []
        for name, model in self.models.items():
            if name in BASE:
                p = model.predict_proba(pd.DataFrame(x) if name == "lightgbm" else x)
            elif name in METHODS:
                p = model(raw).softmax(-1).numpy()
            else:
                p = discovery._infer(
                    name, model, self.probes.get(name), raw, np.arange(len(x)), times, 128, None
                )
            z = np.log(np.asarray(p, float).clip(1e-8, 1.0))
            preds.append(self.bundle["calibrators"][name].predict_proba(z))
        p = self.bundle["meta"].predict_proba(np.column_stack(preds))
        signal = np.where(p[:, [0, 2]].max(1) > self.threshold, np.sign(p[:, 2] - p[:, 0]), 0)
        signal[~(known.M15_atr14.to_numpy() > 0)] = 0
        result = pd.DataFrame(
            {
                "decision_time": times,
                "available_at": times,
                "fold": self.day,
                "seed": self.seed,
                "train_cutoff": self.date,
                "model_version": "0.1.0-" + self.version,
                "signal": signal.astype("int8"),
                "down": p[:, 0],
                "neutral": p[:, 1],
                "up": p[:, 2],
                "entropy": -(p * np.log(p.clip(1e-10))).sum(1),
            }
        )
        keys = [
            f"{d}_{v}"
            for d in ("down", "up")
            for v in ("mfe_atr", "mae_atr", "pullback_atr", "minutes", "correction")
        ]
        trees = np.stack([m.predict(x) for m in self.risk.estimators_])
        result[keys] = trees.mean(0)
        result[[k + "_sd" for k in keys]] = trees.std(0)
        return result


def stream_prediction(model, source, size=128):
    """Les attributs récurrents et les 31 pas précédents sont l'unique contexte conservé."""
    if not 1 <= size <= 1024:
        raise ValueError("Lot incorrect")
    stream = FeatureStream()
    before = source.loc[source.time + 60 < model.date]
    if len(before) < 32:
        raise ValueError("Contexte insuffisant")
    state = stream.update(before).tail(31)
    history = before.tail(31)
    view = source.iloc[len(before) :]
    for j in range(0, len(view), size):
        batch = view.iloc[j : j + size]
        b = pd.concat([history, batch], ignore_index=True)
        f = pd.concat([state, stream.update(batch)], ignore_index=True)
        yield model.predict(b, f, np.arange(len(history), len(b)))
        history, state = b.tail(31), f.tail(31)


def verify_detector(run_id, day, seed, chunk, limit=None):
    root = location(run_id)
    path = root / day / str(seed)
    torch.set_num_threads(2)
    model = Detector(root, day, seed)
    bars = pd.read_parquet(path.parent / "bars.parquet")
    stop = read_json(path.parent / "fold.json")["end"]
    view = bars.loc[bars.time + 60 < stop]
    if limit:
        view = view.iloc[: int((view.time + 60 < model.date).sum()) + limit]
    tic = time.perf_counter()
    result = pd.concat(stream_prediction(model, view, chunk), ignore_index=True)
    elapsed = time.perf_counter() - tic
    # La table de référence n'est ouverte qu'après le dernier calcul.
    ref = pd.read_parquet(path / "detector.parquet").iloc[: len(result)]
    keys = ["down", "neutral", "up"]
    np.testing.assert_array_equal(ref.decision_time, result.decision_time)
    gap = np.abs(ref[keys].to_numpy() - result[keys].to_numpy())
    risk = [c for c in ref if c.endswith(("_sd", "_atr", "_minutes", "_correction"))]
    np.testing.assert_allclose(result[risk], ref[risk], rtol=1e-9, atol=1e-9)
    diag = {
        "models": len(model.models),
        "n": len(result),
        "batch": chunk,
        "seconds": elapsed,
        "probability_max_delta": gap.max(),
        "probability_mean_delta": gap.mean(),
        "different_signals": int((result.signal != ref.signal).sum()),
        "alerts": int((result.signal != 0).sum()),
        "risk_max_delta": np.abs(ref[risk].to_numpy() - result[risk].to_numpy()).max(),
    }
    folder = Path("artifacts/detector") / run_id / day / str(seed)
    table(folder / "predictions.parquet", result)
    save(folder / "parity.json", diag)
    return diag


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-id", default="recherche-v2")
    cli.add_argument("--day", default="2024-01-01")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--chunk", type=int, default=128)
    cli.add_argument("--limit", type=int)
    args = cli.parse_args()
    print(verify_detector(args.run_id, args.day, args.seed, args.chunk, args.limit))
