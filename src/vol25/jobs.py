"""Bounded tasks for independent GPU models. Inference labels are unavailable."""

import json
import time
from pathlib import Path

import numpy as np

from .core import array, protocol, save, sha
from .data import MAIN_SCALES
from .preparation import fold


def work(job, device):
    import torch

    from .models import METHODS, train_network

    torch.set_num_threads(2)
    if device != "cpu":
        torch.cuda.reset_peak_memory_stats()
    base = Path(job["base"])
    dest = Path(job["dest"])
    dest.mkdir(exist_ok=True, parents=True)
    tic = time.monotonic()
    x, y, train, infer, times = [
        np.load(base / f"{k}.npy", mmap_mode="r") for k in ("x", "y", "train", "infer", "times")
    ]
    name, _, drop = job["name"].partition("_no_")
    if (y[infer] != -1).any() or times[train].max() >= times[infer].min():
        raise ValueError("Séparation incorrecte")
    args = (dest, device, job["seed"], job["epochs"], job["batch_size"])
    if name in METHODS:
        p = train_network(
            name,
            x,
            y,
            train,
            infer,
            *args,
            drop=MAIN_SCALES.index(drop) if drop else None,
            accumulation=job.get("accumulation", 1),
            digest=job["digest"],
        )
    else:
        import pandas as pd

        from .discovery import experiment

        episode_ids = np.full(len(times), -1, dtype=np.int64)
        ix = np.load(base / "pos.npy")[train]
        episode_ids[train] = pd.read_parquet(
            base / "labels_60.parquet", columns=["episode_id"]
        ).episode_id.to_numpy()[ix]
        p = experiment(name, x, y, train, infer, times, *args, episode_ids=episode_ids)
    if (
        p.shape != (len(infer), 3)
        or not np.isfinite(p).all()
        or np.any(p < 0)
        or not np.allclose(p.sum(1), 1, atol=1e-5)
    ):
        raise ValueError(f"Probabilités incorrectes {name}")
    path = dest / "proba.npy"
    array(path, p)
    evidence = dict(
        **job,
        elapsed=time.monotonic() - tic,
        device=device,
        train=len(train),
        infer=len(infer),
        sha=sha(path),
        vram=torch.cuda.max_memory_allocated() if device != "cpu" else 0,
    )
    save(dest / "task.json", evidence)
    return evidence


def directories(profile, out):
    return [
        (day, out / day)
        for day in (["2022-07-01"] if profile == "smoke" else ["2023-01-01", "2024-01-01"])
    ]


def prepare_fold(j):
    base = Path(j["base"])
    from .data import discover
    from .hpc import cache_key

    marker = base / "hashes.json"
    tag = cache_key(
        j,
        protocol(j["profile"]),
        {str(k): sha(k) for k in discover(j["root"])[0]["M1"]},
        [
            sha(Path(__file__).parent / f)
            for f in ["data.py", "events.py", "preparation.py", "validation.py"]
        ],
    )
    if not marker.exists():
        fold(j["root"], j["profile"], j["day"], base)
        hashes = {f.name: sha(f) for f in base.iterdir() if f.is_file()}
        save(marker, {"source": tag, "files": hashes})
    recorded = json.loads(marker.read_text())
    if recorded["source"] != tag or any(sha(base / f) != v for f, v in recorded["files"].items()):
        raise ValueError("Entrées de pli altérées")
    return cache_key(recorded)


def tasks(profile, out, root="Data", group="all", devices="auto"):
    from .hpc import dispatch, parallel_map
    from .models import FUSION, METHODS

    _, p = protocol(profile)
    items = directories(profile, out)
    digests = parallel_map(
        prepare_fold,
        [{"day": day, "base": str(base), "profile": profile, "root": root} for day, base in items],
        workers=len(items),
    )
    names = []
    if group in ("all", "temporal"):
        names.extend(METHODS)
        if profile == "research":
            names.extend(f"{n}_no_{s}" for n in FUSION for s in MAIN_SCALES)
    if group in ("all", "discovery"):
        from .discovery import METHODS as extensions

        names.extend(extensions)
    jobs = []
    for name in names:
        for (_, base), digest in zip(items, digests):
            for seed in p["seeds"]:
                dest = base / str(seed) / name
                j = {
                    "base": str(base),
                    "dest": str(dest),
                    "name": name,
                    "seed": seed,
                    "digest": digest,
                    "epochs": p["epochs"],
                    "batch_size": p["batch_size"],
                }
                jobs.append(j)
    result = dispatch(
        work,
        jobs,
        devices=devices,
        workers=p["workers"],
        run_dir=out / "scheduler" / group,
        timeout_s=min(p["seconds"], 1200),
    )
    for j, r in zip(jobs, result):
        if sha(Path(j["dest"]) / "proba.npy") != r["sha"]:
            raise ValueError("Prévisions altérées")
    save(out / f"{group}.json", result)
    return result
