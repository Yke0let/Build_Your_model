"""Budgeted device comparison on the exact same pre-2023 training fold."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, basic
from xgboost import XGBClassifier, core

from .core import epoch, save, sha
from .hpc import ROOT, _config, devices_for, reserve


def _trial(name, accelerator, x, y, infer):
    options = {"random_state": 42, "learning_rate": 0.05, "n_jobs": 2, "n_estimators": 72}
    if name == "xgboost":
        model = XGBClassifier(device=accelerator, max_depth=4, tree_method="hist", **options)
    else:
        model = LGBMClassifier(device_type=accelerator, num_leaves=15, verbosity=-1, **options)
        x = pd.DataFrame(x)
        infer = pd.DataFrame(infer)
    times = []
    for _ in range(1 + _config()["repeats"]):
        start = perf_counter()
        model.fit(x, y)
        if name == "xgboost":
            backend = json.loads(model.get_booster().save_config())["learner"]["generic_param"]["device"]
            if not backend.startswith(accelerator):
                raise RuntimeError(f"Device requested {accelerator}, used {backend}")
        p = model.predict_proba(infer)
        times.append(perf_counter() - start)
    if not np.isfinite(p).all() or not np.allclose(p.sum(axis=1), 1.0, atol=1.0e-5):
        raise RuntimeError("Invalid probabilities")
    return {
        "first_s": times[0],
        "seconds": times[1:],
        "median_s": median(times[1:]),
        "rows_s": len(x) / median(times[1:]),
    }, p


def compare(base, devices="auto"):
    base = Path(base)
    files = [base / f"{k}.npy" for k in ("tab", "train", "infer", "y", "times")]
    tab, tr, cal, y, t = [np.load(f, mmap_mode="r") for f in files]
    if t[tr].max() >= epoch("2023-01-01") or t[cal].max() >= epoch("2025-01-01") or (y[cal] != -1).any():
        raise ValueError("Training interval or holdout mask is inadmissible")
    result = {
        "fold": str(base),
        "sha256": {f.name: sha(f) for f in files},
        "n_train": len(tr),
        "n_infer": len(cal),
        "accelerators": {},
    }
    cards = devices_for(devices)[:1]
    with reserve(cards):
        for name in ("xgboost", "lightgbm"):
            runs = result["accelerators"][name] = {}
            backends = ["cpu"]
            if cards:
                backends.append("cuda")
                # OpenCL selection does not obey a CUDA mask. Restrict to a full-node run.
                if name == "lightgbm" and not (
                    {"CUDA_VISIBLE_DEVICES", "SLURM_JOB_ID", "PBS_JOBID"} & os.environ.keys()
                ):
                    backends.append("gpu")
            ref = None
            for kind in backends:
                try:
                    record, p = _trial(name, kind, tab[tr], y[tr], tab[cal])
                    if kind == "cpu":
                        ref = p
                    record["max_abs_delta"] = float(np.abs(p - ref).max())
                    record["mean_abs_delta"] = float(np.abs(p - ref).mean())
                    record["same_label_fraction"] = float((p.argmax(1) == ref.argmax(1)).mean())
                    record["stable"] = record["max_abs_delta"] <= _config()["max_logit_delta"]
                except (
                    RuntimeError,
                    ValueError,
                    OSError,
                    basic.LightGBMError,
                    core.XGBoostError,
                ) as error:
                    if kind == "cpu":
                        raise
                    record = {"error": str(error), "stable": False}
                runs[kind] = record
                print(name, kind, record, flush=True)
                save(ROOT / "trees.json", result)
            runs["best"] = min(
                (k for k, v in runs.items() if v["stable"]), key=lambda k: runs[k]["median_s"]
            )
    save(ROOT / "trees.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--devices", default="auto")
    args = parser.parse_args()
    compare(args.base, args.devices)
