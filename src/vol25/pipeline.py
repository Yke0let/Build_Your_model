"""Idempotent local experiments and a closed final-test gate."""

import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import psutil

from .core import atomic, protocol, save, sha, signature
from .hpc import _lock


def location(run_id):
    if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9._-]{0,70}", run_id):
        raise ValueError("Identifiant local interdit")
    return Path("artifacts") / run_id


def evaluate(frozen):
    c, _ = protocol()
    # No untouched historical interval is attested. The eligibility decision is
    # independent of caller-provided metadata, even for a forged "eligible" flag.
    if not frozen.is_file():
        raise FileNotFoundError(frozen)
    info = json.loads(frozen.read_text())
    decision = {
        "status": "refusé",
        "reason": c["reason"],
        "manifest": sha(frozen),
        "run_id": info.get("run_id"),
        "consumed": False,
        "earliest_reserved": c["reserved"],
    }
    save("artifacts/refusal.json", decision)
    return decision


def checks(out):
    import pandas as pd

    from .data import features
    from .preparation import prepare, synthetic
    from .rules import signals
    from .sim import simulate
    from .validation import controls, witness

    bars = synthetic(5400)
    evidence = prepare(out=out / "synthetic", frame=bars)
    sig = signals(bars).momentum
    scale = features(bars).M15_atr14.to_numpy()
    tr = simulate(bars, sig, scale)
    pd.testing.assert_frame_equal(tr, simulate(bars, sig, scale, fast=False))
    save(
        out / "controls.json",
        {"witness": witness(), "synthetic": controls(), "n_trades": len(tr), "synthetic_data": evidence},
    )


def freeze(out, state):
    files = sorted(
        f
        for f in out.rglob("*")
        if f.is_file()
        and f.suffix in (".pt", ".joblib", ".zip", ".npy", ".parquet", ".csv")
        and not set(f.parts) & {"demo", "paper"}
    )
    files.extend(out.glob("????-??-??/*/thresholds.json"))
    save(
        out / "frozen.json",
        {
            "run_id": out.name,
            "eligible": False,
            "consumed": False,
            "signature": state["signature"],
            "files": {str(f.relative_to(out)): sha(f) for f in files},
        },
    )


def launch(run_id=None, profile="smoke", devices="auto", root="Data", resume=False):
    from .data import load_m1
    from .economy import compare_long
    from .evaluation import evaluate_runs
    from .jobs import tasks
    from .replay import replay
    from .validation import controls

    out = location(run_id or f"{profile}-{time.time_ns()}")
    manifest = out / "state.json"
    if resume and not manifest.is_file():
        raise FileNotFoundError(manifest)
    with _lock(out / "run.lock"):
        if resume:
            state = json.loads(manifest.read_text())
            profile, devices, root = [state[k] for k in ("profile", "devices", "root")]
            current = signature(root)
            if state["signature"] != current:
                diff = [
                    k
                    for k in set(current) | set(state["signature"])
                    if current.get(k) != state["signature"].get(k)
                ]
                raise ValueError(f"Empreintes différentes, nouvelle campagne requise {diff}")
        else:
            if manifest.exists():
                raise FileExistsError("Identifiant utilisé. Employer resume.")
            state = {
                "run_id": out.name,
                "profile": profile,
                "devices": devices,
                "root": root,
                "signature": signature(root),
                "stages": {},
                "created": time.time(),
            }
        _, p = protocol(profile)
        version = hashlib.sha256(json.dumps(state["signature"], sort_keys=True).encode()).hexdigest()[
            :16
        ]
        state.update(pid=os.getpid(), status="actif", version=version)
        save(manifest, state)
        print("Campagne", out.name, flush=True)
        start = time.monotonic()

        def run_stage(key, fn):
            if key in state["stages"]:
                for name, digest in state["stages"][key]["outputs"].items():
                    if not (out / name).is_file() or sha(out / name) != digest:
                        raise ValueError(f"Fichier altéré ou manquant {name}")
                return
            used = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
            if used > p["disk_gb"] * 1e9 or time.monotonic() - start > p["seconds"]:
                raise TimeoutError("Budget de la session atteint")
            if psutil.virtual_memory().available < min(4, p["ram_gb"]) * 1024**3:
                raise MemoryError("RAM insuffisante")
            state.update(stage=key)
            save(manifest, state)
            tic = time.monotonic()
            print(key, flush=True)
            fn()
            prior = {name for stage in state["stages"].values() for name in stage["outputs"]}
            outputs = {
                str(f.relative_to(out)): sha(f)
                for f in out.rglob("*")
                if f.is_file()
                and f != manifest
                and f.suffix not in (".lock", ".jsonl")
                and str(f.relative_to(out)) not in prior
                and "scheduler" not in f.parts
                and str(f.relative_to(out)) != "paper/summary.json"
            }
            state["stages"][key] = {
                "seconds": time.monotonic() - tic,
                "finished": time.time(),
                "outputs": outputs,
            }
            save(manifest, state)

        try:
            run_stage("synthetic", lambda: checks(out))

            def negative():
                df = load_m1(root, "2022-01-01", "2022-04-01")
                # Scale the injected signal to the series using only the early training period.
                returns = np.diff(np.log(df.close))
                sigma = returns[: len(returns) // 3].std()
                if not sigma > 0:
                    raise ValueError("Variance insuffisante pour le contrôle positif")
                save(out / "real_controls.json", controls(returns / sigma))

            run_stage("controls", negative)
            run_stage("networks", lambda: tasks(profile, out, root, devices=devices))
            trials = json.loads((out / "all.json").read_text())
            run_stage("scoring", lambda: evaluate_runs(profile, out, trials, version))
            run_stage("paper", lambda: replay(out))
            if profile == "research":

                def long():
                    import shutil

                    from .longstudy import run

                    run(root)
                    compare_long()
                    for key in ["results.csv", "summary.json", "paired.csv"]:
                        shutil.copyfile(Path("artifacts/long") / key, out / f"long_{key}")

                run_stage("long", long)
            run_stage("freeze", lambda: freeze(out, state))
            frozen = json.loads((out / "frozen.json").read_text())
            if any(not (out / k).is_file() or sha(out / k) != v for k, v in frozen["files"].items()):
                raise ValueError("Artefacts de campagne altérés")
            from .report import report

            run_stage("report", lambda: report(out))
            state.pop("error", None)
            state.update(status="terminé")
            atomic("artifacts/latest", lambda f: f.write_text(out.name))
        except BaseException as exc:
            state.update(status="interrompu", error=repr(exc))
            raise
        finally:
            save(manifest, state)
        return {
            "run_id": out.name,
            "status": state["status"],
            "seconds": {k: s["seconds"] for k, s in state["stages"].items()},
        }
