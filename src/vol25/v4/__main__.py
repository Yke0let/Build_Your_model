"""Lanceur local V4. Toutes les commandes restent dans la racine active."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from vol25.v2.runner import Campaign

from .paths import KIT, PROFILE, RUNS, A, W, authorize, ensure, read, save, sha

CODE = Path("src/vol25/v4")
RESEARCH = ("discover", "calibrate", "evaluate", "atlas", "reports", "resume")
PHASES = (
    "doctor",
    "prepare",
    "pilot",
    "discover",
    "calibrate",
    "evaluate",
    "atlas",
    "reports",
    "verify",
)


def active():
    busy = []
    for file in A.rglob("active.lock"):
        with file.open("rb") as fd:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                busy.append(str(file.parent.parent))
    return busy


def status():
    markers = [p for p in A.rglob("*.json") if p.parent.name == ".checkpoints"]
    try:
        authorize(PROFILE)
        valid = True
    except (PermissionError, ValueError, KeyError, OSError):
        valid = False
    data = {
        "active": active(),
        "stages": len(markers),
        "profile": PROFILE,
        "pilot_present": (A / "pilot/validation.json").is_file(),
        "validated": valid,
        "outputs": {},
    }
    for r in RUNS:
        root = A / r
        data[r] = {
            "ready": [
                k
                for k in [
                    "grid.parquet",
                    "events/labels.parquet",
                    "scales/contract.json",
                    "simple/assign.parquet",
                    "classic/assign.parquet",
                    "deep/assign.parquet",
                    "scores/frozen.json",
                    "evaluation.parquet",
                ]
                if (root / k).exists()
            ]
        }
        if (root / "source.json").is_file():
            data[r]["eligible"] = read(root / "source.json")["eligible"]
    for p in (
        "index.html",
        "validation.csv",
        "familles.csv",
        "occurrences.parquet",
        "AUDIT.md",
        "RETOUR_CHAT.md",
    ):
        data["outputs"][p] = (W / p).is_file()
    print(json.dumps(data, ensure_ascii=False, indent=2))
    return data


def run(*args, **options):
    print(" →", " ".join(map(str, args)), flush=True)
    subprocess.run(list(map(str, args)), check=True, **options)


def module(name, *args):
    run(sys.executable, "-m", "vol25.v4." + name, *args)


def kit_demo():
    log = A / "logs/kit.log"
    target = A / "synthetic/demo"
    if log.exists() and target.exists() and "64 cas vérifiés" in log.read_text():
        for f, k in read(target / "empreintes.json").items():
            assert sha(target / f) == k
        return
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        out = Path(tmp).resolve() / "demo"
        with (Path(tmp) / "kit.log").open("w") as stream:
            opts = {"cwd": KIT, "stdout": stream, "stderr": subprocess.STDOUT}
            run(sys.executable, "-m", "unittest", "discover", "-v", **opts)
            run(sys.executable, "pilote.py", "--demo", "--workers", "2", "--out", out, **opts)
            run(os.environ["NODE_V4"], "test_atelier.js", out / "index.html", **opts)
        if target.exists():
            target.rename(target.with_name("archived-" + str(os.getpid())))
        out.rename(target)
        (Path(tmp) / "kit.log").replace(log)


def run_phase(name, profile):
    print(datetime.now(UTC).isoformat(), name, flush=True)
    if name == "doctor":
        from vol25.v2.runner import probe

        from .inventory import inventory

        inventory()
        info = probe(A / "checks/current")
        print(len(info["gpu"]), "GPU", info["python"])
    if name == "prepare":
        module("source")
        ensure()
        module("scales", "--workers", "4")
        module("events")
        module("scales_events")
    if name == "pilot":
        kit_demo()
        module("pilot")
    if name in RESEARCH:
        authorize(profile)
    if name == "discover":
        module("simple", profile)
        module("classic", "--profile", profile)
        module("deep", "--profile", profile)
    if name == "calibrate":
        module("predict", profile)
    if name == "evaluate":
        module("controls")
        module("stats")
        module("diagnosis")
        module("portraits")
    if name == "atlas":
        module("atlas")
        run(".venv-qa/bin/python", "scripts/v4/atlas_browser.py")
    if name == "reports":
        module("report")
    if name == "verify":
        module("verify")


def main():
    if Path.cwd().resolve() != Path(__file__).resolve().parents[3] or not (KIT / "README.md").is_file():
        raise SystemExit("Racine du projet requise")
    if not __debug__:
        raise SystemExit("Exécution optimisée sans assertions interdite")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=[*PHASES, "resume", "status"])
    parser.add_argument("--profile", choices=[PROFILE])
    args = parser.parse_args()
    name = args.action
    if name == "status":
        status()
        return
    if name in RESEARCH and args.profile != PROFILE:
        parser.error("Profil explicite requis pour la recherche V4")
    occupied = active()
    if occupied:
        raise SystemExit("Verrou actif, aucun doublon lancé " + str(occupied))
    with Campaign(A / "state/orchestration"):
        phases = PHASES if name == "resume" else [name]
        release = A / "checks/release.json"
        if name == "resume" and release.exists():
            from .verify import compare

            try:
                authorize(args.profile)
                expected = read(release)
                compare(expected)
                # Campagne déjà achevée. Ne créer aucun autre processus GPU.
                print(len(expected), "empreintes conformes, livraison déjà complète", flush=True)
                phases = []
            except (ValueError, OSError, PermissionError):
                print("Reprise par étapes après contrôle des fichiers", flush=True)
        for phase in phases:
            save(
                A / "state/current.json",
                {
                    "phase": phase,
                    "pid": os.getpid(),
                    "time": datetime.now(UTC).isoformat(),
                    "command": sys.argv,
                    "scheduler": os.getenv("SLURM_JOB_ID") or os.getenv("PBS_JOBID"),
                },
            )
            run_phase(phase, args.profile)
        save(
            A / "state/current.json",
            {"phase": "complete", "action": name, "time": datetime.now(UTC).isoformat()},
        )


if __name__ == "__main__":
    main()
