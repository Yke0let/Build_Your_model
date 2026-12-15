"""Parité de l'inférence après rechargement du gel recherche-v2."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("artifacts/recherche-v2")
OUT = Path("artifacts/parite_modeles")
DAYS = ("2023-01-01", "2024-01-01")
SEEDS = (42, 137)
BATCH = 256


def inputs(day, files):
    from detecteur import checked

    from vol25.core import epoch

    def path(name):
        return checked(ROOT, files, ROOT / day / name)

    times = np.load(path("times.npy"))
    test = np.flatnonzero(times >= epoch(day))
    t = times[test]
    if not len(t) or np.any(np.diff(t) <= 0) or t.max() >= epoch(day) + 5 * 86400:
        raise ValueError("Dates hors bloc")
    raw = np.load(path("x.npy"), mmap_mode="r")[test]
    x = np.load(path("tab.npy"), mmap_mode="r")[test]
    positions = np.load(path("pos.npy"))[test]
    latest = pd.read_parquet(path("decisions.parquet"), columns=["M15_atr14", "decision_time"])
    if not np.array_equal(t, latest.decision_time.to_numpy()[positions]):
        raise ValueError("Décalage des décisions")
    return t, x, raw, latest.M15_atr14.to_numpy()[positions]


def boundary(model, raw, t, device):
    """Examiner la projection HDBSCAN au maximum de l'écart CPU du consensus."""
    import torch

    tick = 1672752840
    batch_start = int(np.flatnonzero(t == tick)[0]) // BATCH * BATCH
    offset = int(np.flatnonzero(t == tick)[0]) - batch_start
    with torch.inference_mode():
        data = torch.as_tensor(raw[batch_start : batch_start + BATCH], device=device)
        z = model.models["hdbscan"].encode(data).cpu().numpy()
    meta = model.probes["hdbscan"]["families"]
    scaled = meta["scale"].transform(z)
    rows = []
    for tag, (partition, _) in meta["variants"].items():
        dist, neighbors = partition.index.kneighbors(scaled, n_neighbors=2)
        idx = neighbors[offset, 0]
        label = partition.labels[idx]
        row = {
            "method": tag,
            "device": device,
            "decision_time": tick,
            "closest": int(meta["train_indices"][idx]),
            "distance": float(dist[offset, 0]),
            "second_distance": float(dist[offset, 1]),
            "nearest_label": int(label),
            "assigned": int(partition.assign(scaled)[offset]),
        }
        if label in partition.cutoff:
            center, radius = partition.cutoff[label]
            row["radius"] = float(radius)
            row["center_distance"] = float(np.linalg.norm(scaled[offset] - center))
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / f"hdbscan_{device}.csv", index=False)


def infer(devices=("cpu", "cuda")):
    import torch
    from detecteur import Detector, read_json
    from extension import forecasts
    from threadpoolctl import threadpool_limits

    from vol25 import hpc
    from vol25.core import sha

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    cards = hpc.devices_for("single") if "cuda" in devices else []
    frozen = ROOT / "frozen.json"
    files = read_json(frozen)["files"]
    metadata = {
        "gpu": cards,
        "hardware": torch.cuda.get_device_name(0) if cards else None,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "batch": BATCH,
        "source": sha(frozen),
        "timings": [],
    }
    OUT.mkdir(exist_ok=True, parents=True)
    if devices == ("cuda",):
        previous = read_json(OUT / "inference.json")
        if not all(previous[k] == metadata[k] for k in ("torch", "source", "batch")):
            raise ValueError("Reprise incompatible")
        metadata["timings"] = [row for row in previous["timings"] if row["device"] == "cpu"]
    for day in DAYS:
        t, x, raw, _atr = inputs(day, files)
        print(day, t.shape, x.shape, raw.shape, flush=True)
        for seed in SEEDS:
            for device in devices:
                with hpc.reserve(cards if device == "cuda" else []), threadpool_limits(limits=3):
                    start = time.perf_counter()
                    model = Detector(ROOT, day, seed)
                    p = forecasts(model, x, raw, t, BATCH, device, files)
                    if day == DAYS[0] and seed == 42:
                        boundary(model, raw, t, device)
                    del model
                    if device == "cuda":
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()
                    elapsed = time.perf_counter() - start
                if len(p) != 61:
                    raise ValueError("Couverture incomplète")
                print(day, seed, device, len(p), elapsed, flush=True)
                np.savez(OUT / f"{day}_{seed}_{device}.npz", decision_time=t, **p)
                metadata["timings"].append(
                    {"day": day, "seed": seed, "device": device, "seconds": elapsed}
                )
                hpc.atomic_json(OUT / "inference.json", metadata)


PAIRS = (("cpu", "ref"), ("cuda", "ref"), ("cpu", "cuda"))


def alarms(p, atr, threshold):
    if not 0 <= threshold <= 1:
        raise ValueError("Seuil invalide")
    p = np.asarray(p)
    if p.shape != (len(atr), 3) or not len(p) or not np.isfinite(p).all():
        raise ValueError("Forme ou valeur invalide")
    if p.min() < 0 or p.max() > 1 or not np.allclose(p.sum(1), 1, rtol=0, atol=1e-7):
        raise ValueError("Distribution invalide")
    return np.where((p[:, [0, 2]].max(1) > threshold) & (atr > 0), np.sign(p[:, 2] - p[:, 0]), 0).astype(
        "int8"
    )


def compare(probs, atr, threshold, saved):
    signals = {k: alarms(p, atr, threshold) for k, p in probs.items()}
    if not np.array_equal(saved, signals["ref"]):
        raise ValueError("Alertes archivées incohérentes")
    result = {"n": len(atr), "threshold": threshold}
    for key, sig in signals.items():
        result[f"alerts_{key}"] = np.count_nonzero(sig)
    changed = np.zeros(len(atr), bool)
    for a, b in PAIRS:
        if a not in probs or b not in probs:
            continue
        label = f"{a}_{b}"
        delta = np.abs(probs[a] - probs[b])
        diff = signals[a] != signals[b]
        changed |= diff
        result[f"max_{label}"] = delta.max()
        result[f"mae_{label}"] = delta.mean()
        result[f"argmax_{label}"] = np.count_nonzero(probs[a].argmax(1) != probs[b].argmax(1))
        result[f"changed_{label}"] = np.count_nonzero(diff)
        result[f"over_1e-6_{label}"] = np.count_nonzero(delta.max(1) > 1e-6)
    events = {}
    for key, p in probs.items():
        events[f"signal_{key}"] = signals[key][changed]
        events[f"down_{key}"] = p[changed, 0]
        events[f"up_{key}"] = p[changed, 2]
    return result, changed, events


def families():
    from vol25.data import MAIN_SCALES
    from vol25.discovery import LANGUAGE, REPRESENTATIONS, VISION
    from vol25.models import FUSION, SEQUENCE
    from vol25.supervised import BASE

    groups = {
        "baselines": BASE,
        "sequences": SEQUENCE,
        "fusion": FUSION,
        "ablations": [f"{m}_no_{s}" for m in FUSION for s in MAIN_SCALES],
        "representations": REPRESENTATIONS,
        "vision": VISION,
        "language": LANGUAGE,
        "graph": ["gnn"],
        "gan": ["gan", "gan_real_only"],
        "consensus": ["mean", "weighted_mean", "stacking", "vote"],
    }
    return {model: family for family, names in groups.items() for model in names}


def aggregate(df):
    totals = {"n": int(df.n.sum()), "models": df.model.nunique()}
    for column in df.columns:
        if column.startswith(("changed_", "over_", "alerts_", "argmax_")):
            totals[column] = int(df[column].sum())
        elif column.startswith("mae_"):
            totals[column] = float(np.average(df[column], weights=df.n))
        elif column.startswith("max_"):
            totals[column] = float(df[column].max())
    return totals


def aligned(path, t, names):
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(names) | {"decision_time"} or not np.array_equal(
            t, archive["decision_time"]
        ):
            raise ValueError("Mauvais alignement")
        return {name: archive[name] for name in names}


def attribution(bundle, ref, test):
    """Composante du plus grand écart de stacking, une substitution à la fois."""
    row = int(np.argmax(np.abs(ref["stacking"] - test["stacking"]).max(axis=1)))
    base = ref["stacking"][row]
    names = bundle["methods"]
    features = np.array([test[m][row] for m in names])
    matrix = np.repeat(features[None], len(names), axis=0)
    matrix[np.arange(len(names)), np.arange(len(names))] = [ref[m][row] for m in names]
    outputs = bundle["meta"].predict_proba(matrix.reshape(len(names), -1))
    errors = np.abs(outputs - base).max(1)
    idx = int(errors.argmin())
    return row, names[idx], float(errors[idx])


def report(devices=("cpu", "cuda"), days=DAYS, seeds=SEEDS):
    import joblib
    from detecteur import checked, read_json

    from vol25 import hpc
    from vol25.core import sha

    family = families()
    frozen = ROOT / "frozen.json"
    files = read_json(frozen)["files"]
    records, events, drivers = [], [], []
    for day in days:
        t, _, _, atr = inputs(day, files)
        for seed in seeds:

            def verify(filename, day=day, seed=seed):
                return checked(ROOT, files, ROOT / day / str(seed) / filename)

            thresholds = read_json(verify("thresholds.json"))
            if len(thresholds) != 61 or set(thresholds) != set(family):
                raise ValueError("Registre incohérent")
            source = pd.read_parquet(verify("predictions.parquet"))
            if (
                set(source.model) != set(family)
                or not (source.fold.eq(day) & source.seed.eq(seed)).all()
            ):
                raise ValueError("Hors pli")
            pred = {k: aligned(OUT / f"{day}_{seed}_{k}.npz", t, family) for k in devices}
            ref = {}
            for name, block in source.groupby("model", sort=False):
                if not np.array_equal(t, block.decision_time):
                    raise ValueError("Horodatages décalés")
                ref[name] = block[["down", "neutral", "up"]].to_numpy()
                probs = {"ref": ref[name], **{k: d[name] for k, d in pred.items()}}
                metrics, changed, columns = compare(
                    probs, atr, thresholds[name], block.signal.to_numpy()
                )
                info = {"day": day, "seed": seed, "model": name, "family": family[name]}
                records.append(dict(**info, **metrics))
                events.append(
                    pd.DataFrame(
                        dict(**info, decision_time=t[changed], threshold=thresholds[name], **columns)
                    )
                )
            bundle = joblib.load(verify("consensus.joblib"))
            for device, forecast in pred.items():
                row, name, residual = attribution(bundle, ref, forecast)
                drivers.append(
                    {
                        "day": day,
                        "seed": seed,
                        "device": device,
                        "decision_time": t[row],
                        "model": name,
                        "stacking_abs_error": np.abs(
                            ref["stacking"][row] - forecast["stacking"][row]
                        ).max(),
                        "model_abs_error": np.abs(ref[name][row] - forecast[name][row]).max(),
                        "residual_abs_error": residual,
                    }
                )
    detail = pd.DataFrame(records)
    detail.to_csv(OUT / "detail.csv", index=False)
    pd.concat(events, ignore_index=True).to_csv(OUT / "divergences.csv", index=False)
    pd.DataFrame(drivers).to_csv(OUT / "attribution.csv", index=False)
    summary = {
        "source": sha(frozen),
        "devices": list(devices),
        "blocks": len(days) * len(seeds),
        "total": aggregate(detail),
        "families": {k: aggregate(g) for k, g in detail.groupby("family")},
    }
    hpc.atomic_json(OUT / "summary.json", summary)
    print(json.dumps(summary["total"], indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["both", "cpu", "resume-gpu", "report"], default="both")
    mode = parser.parse_args().mode
    if mode != "report":
        infer({"both": ("cpu", "cuda"), "cpu": ("cpu",), "resume-gpu": ("cuda",)}[mode])
    report(("cpu",) if mode == "cpu" else ("cpu", "cuda"))
