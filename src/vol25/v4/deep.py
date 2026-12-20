"""Campagne locale de représentations V4 et reprise contrôlée à la dernière époque complète."""

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from vol25 import hpc
from vol25.core import atomic, save, sha, table
from vol25.data import ALL_SCALES
from vol25.v2.runner import Campaign, manifest

from . import deep_data as data
from .deep_families import neighbours, project, variants
from .deep_net import METHODS, SEEDS, Encoder, benchmark, deterministic, fit
from .paths import PROFILE, RUNS, TEST, A, D, authorize

CODE = Path(__file__).resolve().parent
SOURCES = [*sorted(CODE.glob("deep*.py")), CODE / "paths.py", CODE.parent / "discovery_models.py"]
JOBS = [(m, s) for s in SEEDS for m in METHODS]
ROOT = A / RUNS[0] / "deep"


def path(run):
    return A / run / "deep"


def dependencies(run):
    r = A / run
    return [
        r / "grid.parquet",
        r / "events/labels.parquet",
        D / "GEL.sha256",
        CODE / "deep_data.py",
        CODE / "scales.py",
        *[
            r / f"scales/{u}.npy"
            for u in (*ALL_SCALES, "mask", "partial", "end", "start", "partial_start")
        ],
    ]


def sample(card, device):
    """Mesure de charge séparée, sans entraînement et sans données historiques."""
    import torch

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    n = 256
    x = rng.normal(size=(n, 20, len(ALL_SCALES), 5)).astype(np.float32)
    p = rng.normal(size=(n, len(ALL_SCALES), 6)).astype(np.float32)
    x[..., 4] = p[..., 5] = 1
    _, g = variants("fusion", 42)
    _, cost = benchmark(Encoder("fusion").to(device).eval(), x, p, g[:4], device)
    return {
        "synthetic": True,
        "device": card,
        "throughput": cost,
        "estimated_inference_seconds_54x2x10027": sum(
            54 * 2 * 10027 / v["per_second"] for v in cost.values()
        ),
    }


def execute(method, seed, device):
    name = f"{method}_{seed}"
    model = ROOT / "models" / name
    params = {"method": method, "seed": seed, "device": device}
    training = ROOT / "inputs"
    with Campaign(ROOT / "state" / name) as c:
        needs = [training, D / "GEL.sha256", *SOURCES]
        token = hpc.cache_key(manifest(needs), params)

        def train():
            fit(
                method,
                seed,
                data.training(training, method not in ("ae", "ts2vec")),
                device,
                model,
                c.out / "epoch.pt",
                token,
            )

        c.stage(
            "train",
            train,
            inputs=needs,
            outputs=[model / "weights.pt", model / "training.json"],
            params=params,
        )
        for run in RUNS:
            main = None if run == RUNS[0] else ROOT / "results" / name
            inputs = path(run) / "inputs"
            dest = path(run) / "results" / name

            def compute(dest=dest, inputs=inputs, main=main):
                project(method, seed, model / "weights.pt", device, inputs, dest, main)

            c.stage(
                "predict-" + run,
                compute,
                inputs=[
                    inputs,
                    *SOURCES,
                    model / "weights.pt",
                    *([main / "centres.npy"] if main else []),
                ],
                outputs=[
                    dest / f
                    for f in (
                        "centres.npy",
                        "embedding.npy",
                        "parity.json",
                        "assign.parquet",
                        "knn.parquet",
                    )
                ],
                params=params,
            )


def worker(args):
    card, jobs = args
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if card is None else str(card)
    authorize(PROFILE)
    device = "cuda:0" if card is not None else "cpu"
    deterministic(device)
    for method, seed in jobs:
        print(card, method, seed, flush=True)
        execute(method, seed, device)


def score_exact(folder):
    result = folder / "results"
    inputs = folder / "inputs"
    neighbours(inputs, "raw", data.windows(inputs)["x"], folder / "raw.parquet")
    predictions = pd.concat(
        [
            pd.read_parquet(f)
            for f in [folder / "raw.parquet", *(result / f"{m}_{s}/knn.parquet" for m, s in JOBS)]
        ],
        ignore_index=True,
    )
    y = pd.read_parquet(folder.parent / "events/labels.parquet", columns=["t", "side", "y", "complete"])
    g = pd.read_parquet(folder.parent / "grid.parquet", columns=["t", "part", "eligible"])
    parts = []
    for side, field in ((1, "up"), (-1, "down")):
        obs = y[(y.side == side) & y.complete].merge(g[g.eligible], on="t", validate="one_to_one")
        obs = predictions.merge(obs, on="t", validate="many_to_one")
        obs["error"] = (obs[field] - obs.y) ** 2
        stats = (
            obs.groupby(["method", "part"]).agg(n=("t", "size"), brier=("error", "mean")).reset_index()
        )
        if stats.groupby("part").n.nunique().max() != 1:
            raise ValueError("Calendriers d'analogues incompatibles")
        stats["side"] = side
        stats["delta_raw"] = stats.brier - stats.part.map(
            stats[stats.method == "raw"].set_index("part").brier
        )
        parts.append(stats)
    atomic(folder / "knn.csv", lambda f: pd.concat(parts).to_csv(f, index=False))


def publish(folder):
    jobs = [folder / f"results/{m}_{s}" for m, s in JOBS]
    frames = pd.concat([pd.read_parquet(k / "assign.parquet") for k in jobs], ignore_index=True)
    n = len(data.windows(folder / "inputs")["t"])
    if (
        frames.duplicated(["t", "method"]).any()
        or len(frames) != 54 * n
        or frames.method.nunique() != 54
    ):
        raise ValueError("Grille de publication incomplète")
    if folder != ROOT:
        old = pd.read_parquet(ROOT / "assign.parquet")
        columns = ["t", "family", "method", "ref_t"]
        pd.testing.assert_frame_equal(
            old.loc[old.t < TEST, columns].reset_index(drop=True),
            frames.loc[frames.t < TEST, columns].reset_index(drop=True),
        )
    table(folder / "assign.parquet", frames)
    proof = [json.loads((p / "parity.json").read_text()) for p in jobs]
    parity = pd.DataFrame([v for p in proof for v in p["families"]])
    atomic(folder / "parity.csv", lambda f: parity.to_csv(f, index=False))
    stability = []
    test = frames[frames.t >= TEST].pivot(index="t", columns="method", values="family")
    for method in METHODS:
        u, v = (test[f"deep_{method}_{s}"] for s in SEEDS)
        overlap = (u >= 0) & (v >= 0)
        stability.append(
            {
                "method": method,
                "n_test": overlap.sum(),
                "ari_test": adjusted_rand_score(u[overlap], v[overlap]),
            }
        )
    atomic(folder / "stability.csv", lambda f: pd.DataFrame(stability).to_csv(f, index=False))
    score_exact(folder)
    save(
        folder / "summary.json",
        {
            "jobs": len(jobs),
            "variants": len(parity),
            "rows": len(frames),
            "support": parity.support_total.sum(),
            "differences": {k: parity[k].sum() for k in ("fp32_changed", "bf16_changed") if k in parity},
            "peak_bytes": max(v.get("gpu_bytes") or 0 for p in proof for v in p["benchmark"].values()),
            "assign_sha256": sha(folder / "assign.parquet"),
        },
    )


def campaign(profile):
    authorize(profile)
    hpc.ROOT = ROOT / "resources"
    limits = hpc.budget(4)
    n = limits["workers"]
    cards = hpc.devices_for()[:n]
    slots = cards or [None] * n
    start = time.monotonic()
    with Campaign(ROOT / "state") as pipeline, hpc.reserve(cards):
        save(
            ROOT / "allocation.json",
            {
                "pid": os.getpid(),
                "job": os.getenv("SLURM_JOB_ID"),
                "resources": limits,
                "cards": cards,
                "profile": profile,
                "protocol": sha(D / "GEL.sha256"),
            },
        )

        def probe():
            device = "cuda:0" if cards else "cpu"
            deterministic(device)
            save(ROOT / "benchmark.json", sample(slots[0], device))

        pipeline.stage(
            "benchmark", probe, inputs=SOURCES, outputs=[ROOT / "benchmark.json"], params=cards
        )
        for run in RUNS:
            folder = path(run) / "inputs"
            pipeline.stage(
                "prepare-" + run,
                lambda run=run, folder=folder: data.prepare(A / run, folder),
                inputs=dependencies(run),
                outputs=[folder / f for f in data.FILES],
            )
        data.same_history(*(path(run) / "inputs" for run in RUNS))
        with ProcessPoolExecutor(
            max_workers=len(slots), mp_context=mp.get_context("spawn"), max_tasks_per_child=1
        ) as pool:
            list(pool.map(worker, [(card, JOBS[j :: len(slots)]) for j, card in enumerate(slots)]))
        for run in RUNS:
            dest = path(run)
            pipeline.stage(
                "publish-" + run,
                lambda dest=dest: publish(dest),
                inputs=[
                    *SOURCES,
                    dest / "results",
                    dest / "inputs",
                    A / run / "grid.parquet",
                    A / run / "events/labels.parquet",
                    *([ROOT / "assign.parquet"] if dest != ROOT else []),
                ],
                outputs=[
                    dest / f
                    for f in (
                        "assign.parquet",
                        "summary.json",
                        "parity.csv",
                        "stability.csv",
                        "knn.csv",
                        "raw.parquet",
                    )
                ],
            )
    print("V4 réseaux terminés", round(time.monotonic() - start, 2), "s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=[PROFILE], required=True)
    campaign(parser.parse_args().profile)


if __name__ == "__main__":
    main()
