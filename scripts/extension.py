"""Comparaison supplémentaire sans réajustement des paramètres ou du seuil."""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from detecteur import Detector, checked, read_json

from vol25 import discovery, hpc
from vol25.core import RESERVED, array, epoch, save, sha, table
from vol25.data import MAIN_SCALES, features, load_m1
from vol25.economy import matched
from vol25.events import labels
from vol25.models import METHODS, Model
from vol25.pipeline import location
from vol25.preparation import sequences, tabular
from vol25.sim import diagnostics, simulate
from vol25.supervised import BASE
from vol25.validation import bootstrap, classification, holm

CONFIG = Path("docs/EXTENSION.json")


def dates(plan, yr):
    start = epoch(f"{yr}-{plan['first_day']}")
    stop = start + plan["days"] * 86400
    if stop >= RESERVED or start < epoch(f"{yr}-01-06"):
        raise ValueError("Plage de développement non autorisée")
    return start, stop


@torch.inference_mode()
def forecasts(model, x, inputs, t, batch, device, files):
    """One shared input, all amplitudes and labels hidden until final probabilities are saved."""
    raw = torch.as_tensor(inputs, device=device)
    root = model.path.parents[1]

    def verify(f):
        return checked(root, files, f)

    def calibrate(key, p):
        z = np.log(np.asarray(p, float).clip(1e-8, 1))
        return model.bundle["calibrators"][key].predict_proba(z)

    def evaluate(net, drop=None):
        net = net.eval().to(device)
        predictions = []
        for part in raw.split(batch):
            if drop is not None:
                part = part.clone()
                part[:, :, drop] = 0
            predictions.append(net(part).softmax(-1))
        return torch.cat(predictions).cpu().numpy()

    pred = {"frequency": joblib.load(verify(model.path / "frequency.joblib")).predict_proba(x)}
    for name, net in model.models.items():
        if name in BASE:
            p = net.predict_proba(pd.DataFrame(x) if name == "lightgbm" else x)
        elif name in METHODS:
            p = evaluate(net)
        else:
            net = net.to(device)
            p = discovery._infer(
                name, net, model.probes.get(name), raw, np.arange(len(x)), t, batch, None
            )
            if name == "gan":
                real = torch.cat([net(part)[1].softmax(-1) for part in raw.split(batch)]).cpu().numpy()
                pred["gan_real_only"] = calibrate("gan_real_only", real)
        pred[name] = calibrate(name, p)
    for key in model.bundle["calibrators"]:
        if "_no_" in key:
            name, drop = key.split("_no_")
            state = torch.load(
                verify(model.path / key / "weights.pt"), map_location="cpu", weights_only=True
            )
            if state["config"]["drop"] != MAIN_SCALES.index(drop):
                raise ValueError("Branche inattendue")
            net = Model(name)
            net.load_state_dict(state["model"])
            pred[key] = calibrate(key, evaluate(net, MAIN_SCALES.index(drop)))
    ps = np.stack([pred[k] for k in model.bundle["methods"]], axis=1)
    pred["mean"] = ps.mean(axis=1)
    pred["weighted_mean"] = (ps * model.bundle["weights"][None, :, None]).sum(axis=1)
    pred["vote"] = (np.eye(3)[ps.argmax(2)].sum(1) + 1) / (ps.shape[1] + 3)
    pred["stacking"] = model.bundle["meta"].predict_proba(ps.reshape(len(ps), -1))
    return pred


def score(job, device):
    torch.set_num_threads(2)
    tic = time.monotonic()
    plan = job["plan"]
    yr, seed = job["year"], job["seed"]
    start, stop = dates(plan, yr)
    base = location(plan["source"])
    target = location(plan["id"]) / str(yr) / str(seed)
    target.mkdir(exist_ok=True, parents=True)
    day = f"{yr}-01-01"
    model = Detector(base, day, seed)
    files = read_json(base / "frozen.json")["files"]
    threshold = read_json(model.path / "thresholds.json")
    frame = load_m1("Data", start - 86400, stop - 60)
    feat = features(frame)
    used = np.flatnonzero(frame.time.to_numpy() + 60 >= start)
    df = frame.iloc[used].reset_index(drop=True)
    t = df.time.to_numpy() + 60
    unit = feat.M15_atr14.to_numpy()[used]
    pred = forecasts(
        model,
        tabular(feat.iloc[used]),
        sequences(frame, feat, used),
        t,
        job["batch_size"],
        device,
        files,
    )
    if len(pred) != plan["families"] or set(pred) != set(threshold):
        raise ValueError("Registre incomplet")
    names = sorted(pred)
    matrix = np.stack([pred[name] for name in names], axis=0)
    array(target / "probabilities.npy", matrix)
    array(target / "times.npy", t)
    save(
        target / "index.json",
        {
            "methods": names,
            "model_version": model.version,
            "train_cutoff": epoch(day),
            "fold": day,
            "seed": seed,
            "start": start,
            "stop": stop,
            "n": len(t),
            "device": device,
        },
    )
    # No selection by outcomes. Targets only enter the workflow here.
    lab = labels(df, unit)
    y = lab.y.fillna(-2).to_numpy(int) + 1
    valid = y >= 0
    rows = []
    logs = []
    daily = []
    for name in names:
        p = pred[name]
        strength = p[:, [0, 2]].max(1)
        sig = np.where((strength > threshold[name]) & (unit > 0), np.sign(p[:, 2] - p[:, 0]), 0)
        metrics, _ = classification(
            y,
            p,
            lab.episode_id,
            sig,
            plan["days"],
            {0: lab.down_minutes.to_numpy(), 2: lab.up_minutes.to_numpy()},
        )
        for key, cls in [("bas", 0), ("haut", 2)]:
            # Ranking diagnostic only. Top-k never drives trades.
            k = plan["budget_per_day_per_direction"] * plan["days"]
            top = np.argsort(-p[:, cls], kind="stable")[:k]
            obs = top[valid[top]]
            metrics["precision_budget_" + key] = float((y[obs] == cls).mean()) if len(obs) else None
            metrics["resolus_budget_" + key] = len(obs)
        trades = simulate(df, sig, unit, cost=plan["cost"], source=name)
        risk = diagnostics(trades, plan["days"] * 1440)
        risk.pop("rejections")
        trades.attrs.clear()
        logs.append(trades)
        random = matched(df, trades, unit, seed, cost=plan["cost"]).mean(0)
        if df.time.iloc[0] < start:
            assert random[0] == 0
            random = random[1:]
        short = plan["days"] - len(random)
        random = np.pad(random, (0, short))
        actual = np.bincount(
            (trades.exit_time.to_numpy() - 1 - start) // 86400,
            weights=trades.net.to_numpy(),
            minlength=plan["days"],
        )
        delta = actual - random
        daily.append(delta)
        paired = bootstrap(
            delta,
            plan["block"],
            seed,
            plan["bootstrap_reps"],
            plan["families"] * len(plan["years"]) * len(plan["seeds"]),
        )
        rows.append(
            dict(
                year=yr,
                seed=seed,
                name=name,
                threshold=threshold[name],
                stress_net=risk["gross"] - len(trades) * plan["stress"],
                random_net_day=float(random.mean()),
                **metrics,
                **risk,
                **paired,
            )
        )
    table(target / "trades.parquet", pd.concat(logs, ignore_index=True))
    table(target / "metrics.parquet", pd.DataFrame(rows))
    array(target / "paired_daily.npy", np.stack(daily))
    info = {
        "path": str(target),
        "seconds": time.monotonic() - tic,
        "peak_allocated": torch.cuda.max_memory_allocated() if device != "cpu" else 0,
        "files": {f.name: sha(f) for f in target.iterdir() if f.name != "complete.json"},
    }
    save(target / "complete.json", info)
    return info


def run():
    plan = read_json(CONFIG)
    root = location(plan["source"])
    dest = location(plan["id"])
    manifest = read_json(root / "frozen.json")
    if sha(root / "frozen.json") != plan["manifest"]:
        raise ValueError("Manifeste modifié")
    for file, digest in manifest["signature"].items():
        if sha(file) != digest:
            raise ValueError(file)
    key = hpc.cache_key(plan, sha(__file__), sha(Path(__file__).with_name("detecteur.py")))
    jobs = [
        {"year": y, "seed": s, "plan": plan, "digest": key, "batch_size": plan["batch_size"]}
        for y in plan["years"]
        for s in plan["seeds"]
    ]
    results = hpc.dispatch(
        score,
        jobs,
        devices="auto",
        workers=plan["workers"],
        run_dir=dest / "scheduler",
        timeout_s=plan["max_seconds_per_job"],
    )
    for record in results:
        if not all(sha(Path(record["path"]) / f) == h for f, h in record["files"].items()):
            raise ValueError("Sorties corrompues")
    scores = pd.concat(
        [pd.read_parquet(Path(r["path"]) / "metrics.parquet") for r in results], ignore_index=True
    )
    scores["p_holm"] = holm(scores.p)
    scores.to_csv(dest / "results.csv", index=False)
    stats = {
        "digest": key,
        "tasks": results,
        "comparisons": len(scores),
        "min_holm": scores.p_holm.min(),
        "positive_both": int((scores.groupby(["name", "seed"]).net.min() > 0).sum()),
        "stress_positive_both": int((scores.groupby(["name", "seed"]).stress_net.min() > 0).sum()),
    }
    save(dest / "summary.json", stats)
    print(json.dumps(stats, default=str))


if __name__ == "__main__":
    run()
