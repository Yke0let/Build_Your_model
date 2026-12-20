"""Campagne isolée des modèles V3. Une file bornée par GPU et une reprise par étape."""

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from vol25 import hpc
from vol25.core import save, sha
from vol25.v2.runner import Campaign, manifest

from .forecast_data import ROOT, A, C, F, R, prepare, read_arrays
from .paths import SEEDS, D, authorize

CODE = Path(__file__).parent
YEARS = (2023, 2024)
JOBS = [(y, s) for y in YEARS for s in SEEDS]
RESEARCH = "research-v3"
PILOT = ROOT / "pilot/validation.json"


def permit(profile):
    if profile != RESEARCH:
        raise PermissionError("Le profil de recherche V3 doit être explicite")
    authorize(profile)
    pilot = json.loads(PILOT.read_text())
    if pilot["valid"] is not True or pilot.get("profile") != profile:
        raise PermissionError("Pilote non vérifié")


def shared(batch):
    permit(RESEARCH)
    for year in batch:
        out = A / f"common-{year}"
        print(year, "H4 et analogues", flush=True)
        with Campaign(A / "state" / f"common-{year}") as c:
            c.stage(
                "construction",
                lambda year=year, out=out: prepare(year, out),
                inputs=[
                    F,
                    R / f"splits/{year}.npz",
                    D / "GEL.sha256",
                    CODE / "forecast_data.py",
                    CODE / "forecast_math.py",
                    *[R / f"labels/{s}.parquet" for s in ("up", "down")],
                    *[CODE.parent / f"v2/{s}.py" for s in ("barriers", "passage", "tab_risk", "native")],
                ],
                outputs=[out],
                params={"year": year},
            )


def train_data(d):
    """Les modèles en ajustement n'ont pas de variable de test ni d'issue hors train/valid."""
    limit = int(d["valid"][-1]) + 1
    keep = np.zeros(limit, bool)
    keep[d["train"]] = keep[d["valid"]] = True
    return {
        "train": d["train"],
        "valid": d["valid"],
        "x": d["x"][:limit],
        "t": d["t"][:limit],
        **{k: np.where(keep[:, None], d[k][:limit], np.nan) for k in ("status", "potential", "mae")},
    }


def execute(year, seed, device, card):
    from .forecast_archives import sources
    from .forecast_eval import OUTPUTS, evaluate
    from .forecast_net import VARIANTS, train
    from .forecast_stats import compute

    key = f"{year}-{seed}"
    out = A / key
    common = A / f"common-{year}"
    base = common / "bundle.npz"
    state = A / "state" / key
    params = {"year": year, "seed": seed, "precision": "cpu64" if device == "cpu" else "fp32"}
    data = read_arrays(base)
    with Campaign(state) as c:
        deps = [
            base,
            D / "GEL.sha256",
            CODE / "forecast_net.py",
            CODE / "forecast_math.py",
            CODE / "forecast_data.py",
        ]
        training = train_data(data)
        for name in VARIANTS:
            print(key, card, name, flush=True)
            token = hpc.cache_key(manifest(deps), params, name)
            c.stage(
                name,
                lambda name=name, token=token: train(
                    training,
                    name == "multi_partial",
                    seed,
                    device,
                    out / name,
                    state / f"{name}.pt",
                    token,
                ),
                inputs=deps,
                outputs=[out / name],
                params=params,
            )
        print(key, "vérification V2 et parité", flush=True)
        preds = [out / k for k in OUTPUTS]
        c.stage(
            "forecasts",
            lambda: evaluate(year, seed, data, device, out),
            inputs=[
                *sources(year, seed),
                common,
                D / "GEL.sha256",
                A / "alignment.json",
                *[out / name / "weights.pt" for name in VARIANTS],
                *[CODE / f"forecast_{s}.py" for s in ("data", "archives", "eval", "net", "math")],
                *[CODE.parent / f"v2/{s}.py" for s in ("scoring", "neural")],
            ],
            outputs=preds,
            params=params,
        )
        print(key, "évaluation", flush=True)
        c.stage(
            "evaluation",
            lambda: compute((year, seed), A / "stats" / key),
            inputs=[
                *preds,
                *[out / name / "training.json" for name in VARIANTS],
                CODE / "forecast_stats.py",
                CODE / "forecast_math.py",
                common / "retrospectif.parquet",
            ],
            outputs=[A / "stats" / key],
        )
    print(key, "terminé", flush=True)


def worker(args):
    card, jobs = args
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if card is None else str(card)
    import torch

    permit(RESEARCH)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    torch.use_deterministic_algorithms(True)
    if card is not None:
        torch.cuda.set_device(0)
    device = "cuda:0" if card is not None else "cpu"
    for year, seed in jobs:
        execute(year, seed, device, card)


def run_batch(fn, groups):
    # Une tâche par processus et pas d'exécuteur imbriqué.
    with ProcessPoolExecutor(
        max_workers=len(groups), mp_context=mp.get_context("spawn"), max_tasks_per_child=1
    ) as pool:
        for _ in pool.map(fn, groups):
            pass


def verify_native():
    native = R / "native/descriptors.npy"
    digest = sha(native)
    if digest != json.loads((R / ".checkpoints/native.json").read_text())["outputs"][str(native)]:
        raise ValueError("Descripteurs V2 modifiés")
    save(A / "alignment.json", {"native": digest, "features": sha(F)})


def campaign(profile):
    permit(profile)
    from .forecast_stats import publish

    hpc.ROOT = A / "resources"
    allowed = hpc.budget(4)
    n = allowed["workers"]
    cards = hpc.devices_for()[:n]
    start = time.monotonic()
    with Campaign(A) as c, hpc.reserve(cards):
        save(
            A / "budget.json",
            {
                "workers": allowed,
                "devices": cards,
                "jobs": JOBS,
                "profile": profile,
                "pid": os.getpid(),
                "protocol": sha(D / "GEL.sha256"),
            },
        )
        c.stage(
            "alignment",
            verify_native,
            inputs=[F, R / "native/descriptors.npy", R / ".checkpoints/native.json"],
            outputs=[A / "alignment.json"],
        )
        m = min(n, len(YEARS))
        run_batch(shared, [YEARS[k::m] for k in range(m)])
        slots = cards or [None] * n
        run_batch(worker, [(card, JOBS[k :: len(slots)]) for k, card in enumerate(slots)])
        c.stage(
            "publish",
            lambda: publish(JOBS),
            inputs=[
                A / "stats",
                CODE / "forecast_stats.py",
                *[A / f"{y}-{s}/coherence.json" for y, s in JOBS],
            ],
            outputs=[C],
        )
        print(
            "Campagne modèles vérifiée",
            len(JOBS),
            "travaux",
            round(time.monotonic() - start, 2),
            "s",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=[RESEARCH], required=True)
    args = parser.parse_args()
    campaign(args.profile)


if __name__ == "__main__":
    main()
