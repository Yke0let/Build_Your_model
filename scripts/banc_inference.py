"""Débit de l'inférence après calibration sur les réseaux du gel recherche-v2."""

import json
import os
import statistics
import time
from pathlib import Path

import numpy as np

from vol25 import hpc
from vol25.core import sha

OUT = Path("artifacts/banc_inference")
DAY = "2024-01-01"
SEED = 42
REPEATS = 3
TOL = 1e-4
CPU = (128, 256, 512)
CUDA = (128, 256, 512, 1024)


def stable(maximum, changed, classes, repeat_delta):
    return bool(
        np.isfinite(maximum) and maximum <= TOL and changed == classes == 0 and repeat_delta <= 1e-7
    )


def summary(times, n):
    if len(times) < 3 or any(not np.isfinite(t) or t <= 0 for t in times):
        raise ValueError("Chronométrage incomplet")
    median = float(statistics.median(times))
    return {"median_s": median, "examples_s": n / median, "seconds": times}


def choose(rows):
    reference = next(r for r in rows if r["device"] == "cpu" and r["batch"] == 256)
    valid = [r for r in rows if r["stable"]]
    if not valid:
        return None
    winner = min(valid, key=lambda r: r["median_s"])
    return {
        **winner,
        "speedup_vs_cpu256": reference["median_s"] / winner["median_s"],
        "cpu256_stable": reference["stable"],
    }


def process(job, device):
    import resource

    import pandas as pd
    import torch
    from detecteur import Detector, checked, read_json
    from parite_modeles import ROOT, alarms, families, inputs
    from threadpoolctl import threadpool_limits

    from vol25 import discovery
    from vol25.data import MAIN_SCALES
    from vol25.models import Model

    gpu = device.startswith("cuda")
    threads = 1 if gpu else 2
    torch.set_num_threads(threads)
    batch = job["batch_size"]
    start = time.perf_counter()
    files = read_json(ROOT / "frozen.json")["files"]

    def verified(name):
        return checked(ROOT, files, ROOT / DAY / str(SEED) / name)

    t, _, raw, atr = inputs(DAY, files)
    model = Detector(ROOT, DAY, SEED)
    reference = pd.read_parquet(
        verified("predictions.parquet"),
        columns=["model", "decision_time", "down", "neutral", "up", "signal"],
    )
    thresholds = read_json(verified("thresholds.json"))
    group = families()
    registry = {k: v for k, v in group.items() if v not in ("baselines", "consensus")}
    if len(t) != 7200 or len(registry) != 52:
        raise ValueError("Couverture incomplète")
    expected = {}
    for key, frame in reference.groupby("model", sort=False):
        if key not in registry:
            continue
        if not np.array_equal(t, frame.decision_time):
            raise ValueError("Dates non alignées")
        p = frame[["down", "neutral", "up"]].to_numpy()
        sig = alarms(p, atr, thresholds[key])
        if not np.array_equal(sig, frame.signal):
            raise ValueError("Seuil invalide")
        expected[key] = p, sig
    if set(expected) != set(registry):
        raise ValueError("Prédictions manquantes")
    setup = time.perf_counter() - start

    def sync():
        if gpu:
            torch.cuda.synchronize()

    sync()
    transfer = time.perf_counter()
    data = torch.as_tensor(raw, device=device)
    sync()
    transfer = time.perf_counter() - transfer
    rows = []

    def run(key, net, drop):
        if key in discovery.METHODS and key != "gan":
            p = discovery._infer(
                key, net, model.probes.get(key), data, np.arange(len(t)), t, batch, None
            )
        else:
            outputs = []
            for part in data.split(batch):
                if drop is not None:
                    part = part.clone()
                    part[:, :, drop] = 0
                if key in ("gan", "gan_real_only"):
                    head = net.augmented if key == "gan" else net.real_only
                    logits = head(net.normalize(part))
                else:
                    logits = net(part)
                outputs.append(logits.softmax(-1))
            p = torch.cat(outputs).cpu().numpy()
        return model.bundle["calibrators"][key].predict_proba(np.log(np.asarray(p, float).clip(1e-8, 1)))

    with torch.inference_mode(), threadpool_limits(limits=threads):
        for key, family in registry.items():
            drop = None
            if "_no_" in key:
                name, scale = key.split("_no_")
                drop = MAIN_SCALES.index(scale)
                weights = torch.load(
                    verified(f"{key}/weights.pt"), map_location="cpu", weights_only=True
                )
                if drop != weights["config"]["drop"]:
                    raise ValueError("Mauvaise ablation")
                net = Model(name)
                net.load_state_dict(weights["model"])
            else:
                net = model.models["gan" if key == "gan_real_only" else key]
            net = net.eval().to(device)
            if gpu:
                torch.cuda.reset_peak_memory_stats()
            times = []
            delta = changed = classes = jitter = 0
            truth, sig = expected[key]
            for rep in range(REPEATS + 1):
                sync()
                tic = time.perf_counter()
                p = run(key, net, drop)
                sync()
                elapsed = time.perf_counter() - tic
                if rep == 0:
                    warm = elapsed
                    initial = p.copy()
                else:
                    times.append(elapsed)
                    jitter = max(jitter, float(np.abs(p - initial).max()))
                alerts = alarms(p, atr, thresholds[key])
                delta = max(delta, float(np.abs(p - truth).max()))
                changed = max(changed, int(np.count_nonzero(alerts != sig)))
                classes = max(classes, int(np.count_nonzero(p.argmax(1) != truth.argmax(1))))
            rows.append(
                {
                    "model": key,
                    "family": family,
                    "warmup_s": warm,
                    "max_error": delta,
                    "changed": changed,
                    "classes": classes,
                    "repeat_error": jitter,
                    "stable": stable(delta, changed, classes, jitter),
                    "peak_vram_bytes": torch.cuda.max_memory_allocated() if gpu else 0,
                    **summary(times, len(t)),
                }
            )
            print(device, batch, key, round(rows[-1]["median_s"], 5), rows[-1]["stable"], flush=True)

    return {
        "rows": rows,
        "device": "cuda" if gpu else "cpu",
        "batch": batch,
        "threads": threads,
        "gpu": os.getenv("CUDA_VISIBLE_DEVICES"),
        "hardware": torch.cuda.get_device_name() if gpu else "cpu",
        "setup_s": setup,
        "input_transfer_s": transfer,
        "inputs_bytes": raw.nbytes,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }


def group_stats(rows, n):
    return {
        "stable": all(row["stable"] for row in rows),
        "count": len(rows),
        "max_error": max(row["max_error"] for row in rows),
        "changed": sum(row["changed"] for row in rows),
        **summary(
            [sum(series) for series in zip(*(row["seconds"] for row in rows), strict=True)],
            n * len(rows),
        ),
    }


def launch(kind):
    import torch
    from parite_modeles import ROOT

    gpu = kind == "cuda"
    cards = hpc.devices_for("l40s") if gpu else []
    config = {
        "day": DAY,
        "seed": SEED,
        "manifest": sha(ROOT / "frozen.json"),
        "torch": str(torch.__version__),
        "helpers": {
            name: sha(Path(__file__).with_name(name + ".py")) for name in ("parite_modeles", "detecteur")
        },
        "cards": cards,
        "tolerance": TOL,
        "repeats": REPEATS,
    }
    jobs = [{**config, "batch_size": b} for b in (CUDA if gpu else CPU)]
    results = hpc.dispatch(
        process,
        jobs,
        devices="l40s" if gpu else "cpu",
        workers=len(jobs),
        run_dir=OUT / kind,
        retries=0,
        timeout_s=240,
    )
    hpc.atomic_json(OUT / f"{kind}.json", {"config": config, "results": results})


def report():
    source = [json.loads((OUT / f"{kind}.json").read_text()) for kind in ("cpu", "cuda")]
    a, b = source
    if any(a["config"][k] != b["config"][k] for k in a["config"] if k != "cards"):
        raise ValueError("Campagnes incompatibles")
    models = {}
    families = {}
    for data in source:
        for job in data["results"]:
            config = {k: job[k] for k in ("device", "batch", "threads", "gpu")}
            for row in job["rows"]:
                models.setdefault(row["model"], []).append({**config, **row})
            for family in sorted({r["family"] for r in job["rows"]}):
                subset = [r for r in job["rows"] if r["family"] == family]
                families.setdefault(family, []).append({**config, **group_stats(subset, 7200)})
    if len(models) != 52 or any(len(x) != len(CPU) + len(CUDA) for x in models.values()):
        raise ValueError("Grille incomplète")
    best = {
        "config": b["config"],
        "by_model": {k: choose(v) for k, v in models.items()},
        "by_family": {k: choose(v) for k, v in families.items()},
        "rejected": [
            [k, r["device"], r["batch"]] for k, v in models.items() for r in v if not r["stable"]
        ],
    }
    hpc.atomic_json(OUT / "families.json", families)
    hpc.atomic_json(OUT / "best.json", best)
    print(json.dumps(best["by_family"], indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["cpu", "cuda", "report"])
    step = parser.parse_args().step
    if step == "report":
        report()
    else:
        launch(step)
