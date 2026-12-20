"""Orchestration locale explicite, manifeste et reprise."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import psutil

from vol25.core import save, sha
from vol25.hpc import budget
from vol25.v2.runner import Campaign, manifest, probe

from .paths import IDS, PLAN, V22, A, C, D, W, ensure, read

PROFILE = "research-v3"
CHECK = A / "checks"
STATE = A / "orchestration"
SRC = Path("src/vol25/v3")
SUITE = [
    "tests/v3",
    *[f"tests/v2/test_{k}.py" for k in ("passage", "pivots", "controls", "native")],
    "tests/audit/test_reader.py::test_contacts_and_holm",
]
STEPS = [
    "doctor",
    "prepare",
    "pilot",
    "primary",
    "research",
    "compare",
    "review",
    "replay",
    "test",
    "report",
    "verify",
]
PARTS = {
    "doctor": ["doctor"],
    "prepare": ["doctor", "prepare"],
    "pilot": ["doctor", "prepare", "pilot"],
    "research": STEPS,
    "replay": ["replay"],
    "compare": ["compare"],
    "report": ["report"],
    "verify": ["review", "test", "verify"],
}


def now():
    return datetime.now(UTC).isoformat()


def check_processes():
    peers = []
    for p in psutil.process_iter(["pid", "name", "cmdline", "username"], ad_value=None):
        args = p.info["cmdline"] or []
        if p.pid == os.getpid() or not (p.info["name"] or "").startswith("python"):
            continue
        if not any(x.startswith(("vol25.v3", "scripts/v3/")) for x in args):
            continue
        try:
            if Path(p.cwd()) == Path.cwd():
                peers.append({"pid": p.pid, "command": " ".join(args[:7])})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return peers


def versions():
    files = [
        CHECK / "initial.sha256",
        Path("docs/LIVRAISON.sha256"),
        Path("docs/v2_16000/LIVRAISON.sha256"),
        Path("docs/v2_16000/protocole.sha256"),
        V22 / "LIVRAISON.sha256",
    ]
    out = []
    known = {".gitignore", "README.md"}
    for f in files:
        expected = {}
        for line in f.read_text().splitlines():
            digest, filename = line.split(maxsplit=1)
            path = Path(filename)
            if not path.resolve().is_relative_to(Path.cwd()) or ".git" in path.parts:
                raise ValueError(filename)
            expected[path] = digest
        bad = [
            str(path) for path, digest in expected.items() if not path.exists() or sha(path) != digest
        ]
        permitted = known if f == files[1] else set()
        if set(bad) - permitted:
            raise ValueError(f"Archive altérée {f} {bad[:5]}")
        out.append({"path": str(f), "files": len(expected), "initial_discrepancies": bad})
    save(CHECK / "preserved.json", out)
    return out


def doctor():
    ensure()
    info = probe(CHECK)
    info.update(
        active=check_processes(),
        scheduler={k: shutil.which(k) for k in ["squeue", "sbatch", "qstat", "qsub"]},
        job={
            k: os.getenv(k)
            for k in ["PBS_JOBID", "PBS_WALLTIME", "SLURM_JOB_ID", "SLURM_JOB_END_TIME", "LSB_JOBID"]
        },
        quota=budget(16),
        archive=versions(),
        protocol=sha(D / "GEL.sha256"),
    )
    save(CHECK / "doctor.json", info)
    print(
        "Contrôle local",
        info["quota"]["cpus"],
        "CPU, GPU",
        [g["name"] for g in info["gpu"]],
        info["job"],
        "actifs",
        info["active"],
    )


def execute(args, log):
    path = A / "logs" / log
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a", encoding="utf8") as stream:
        stream.write(f"\n{now()} {' '.join(args)}\n")
        stream.flush()
        out = subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, check=False)
    print(path, path.read_text()[-480:])
    out.check_returncode()


def python(module, *args):
    execute([sys.executable, "-m", "vol25.v3." + module, *args], module + ".log")


def prepare():
    from . import data, data_audit, data_marks, reference

    data_marks.main()
    data.main()
    data_audit.main()
    reference.prepare(True)


def pilot():
    from . import first, grid, manual

    first.build()
    execute([".venv-qa/bin/python", "scripts/v3/first.py"], "first-test.log")
    grid.pilot()
    manual.run()


def primary():
    from .grid import primary

    primary()


def research():
    from .paths import authorize

    authorize(PROFILE)
    from .controls import run

    run()
    python("forecast", "--profile", PROFILE)
    python("sequential", "--profile", PROFILE)


def replay():
    python("studio")
    execute([".venv-qa/bin/python", "scripts/v3/studio_browser.py"], "studio-test.log")


def tests():
    cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-ra", *SUITE]
    execute(cmd, "tests.log")
    last = (A / "logs/tests.log").read_text().rstrip().splitlines()[-1]
    if "passed" not in last or "skipped" in last or "failed" in last:
        raise RuntimeError(last)
    save(CHECK / "tests.json", {"command": cmd, "result": last})


def provenance():
    paths = [
        SRC,
        Path("scripts/v3"),
        Path("tests/v3"),
        W,
        D,
        A / "data/features.parquet",
        A / "pilot/validation.json",
        A / "market",
        A / "main",
        A / "sequential",
        A / "review/results.json",
        A / "stats/review.json",
        A / "data/availability.json",
        A / "pilot/inspection.csv",
        A / "pilot/manual.csv",
        A / "pilot/imposed.csv",
        A / "pilot/imposed_transitions.parquet",
        A / "pilot/resume",
        A / "variants",
        A / "studio/browser.json",
        A / "studio/blind.json",
        A / "studio/checks.json",
        A / "studio/neighbors.parquet",
    ]
    paths.extend(A / f"models/{year}-{seed}" for year in (2023, 2024) for seed in (42, 137))
    return {k: v for k, v in manifest(paths).items() if v != "dir" and not k.endswith(".pyc")}


def report():
    python("report")
    save(CHECK / "release.json", provenance())
    save(CHECK / "release_tests.json", read(CHECK / "tests.json"))


def verify():
    from .engine import validate_registry

    ensure()
    versions()
    assert read(A / "review/results.json")["valid"]
    assert read(A / "studio/browser.json")["valid"]
    passed = read(CHECK / "tests.json")["result"].split(" in ")[0]
    assert "passed" in passed and passed == read(CHECK / "release_tests.json")["result"].split(" in ")[0]
    assert validate_registry(read(PLAN)) == IDS and read(A / "pilot/validation.json")["valid"]
    assert read(A / "batches/progress.json")["total"] == len(
        read(A / "batches/progress.json")["completed"]
    )
    for p in [
        W / "index.html",
        W / "VIDEOS.md",
        W / "SYNTHESE.md",
        D / "COUVERTURE.csv",
        D / "REPRISE.md",
        *[
            C / (f + ".csv")
            for f in ("portefeuilles_journaliers", "transitions", "decisions_divergentes", "contrastes")
        ],
    ]:
        assert p.stat().st_size > 0, p
    current = provenance()
    existing = read(CHECK / "release.json")
    drift = sorted(k for k in set(current) | set(existing) if current.get(k) != existing.get(k))
    if drift:
        raise RuntimeError(f"Empreintes différentes pour {len(drift)} fichiers. Examiner {drift[:10]}")
    print("Empreintes V3 conformes. Archives antérieures préservées.")


def main():
    parser = argparse.ArgumentParser(description="Volatility 25 | simulation locale V3")
    parser.add_argument("command", choices=[*PARTS, "resume", "status"])
    parser.add_argument("--profile", choices=[PROFILE])
    args = parser.parse_args()
    path = STATE / "session.json"
    if args.command == "status":
        print(
            json.dumps(
                {"current": read(path) if path.is_file() else None, "processes": check_processes()},
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    def verify_audits():
        python("review")
        python("stats_review")

    callbacks = {
        "doctor": doctor,
        "prepare": prepare,
        "pilot": pilot,
        "primary": primary,
        "research": research,
        "compare": lambda: python("stats"),
        "review": verify_audits,
        "replay": replay,
        "test": tests,
        "report": report,
        "verify": verify,
    }
    with Campaign(STATE):
        cmd = args.command
        if cmd == "resume":
            state = read(path)
            if state["protocol"] != sha(D / "GEL.sha256") or not state["steps"]:
                raise RuntimeError("Manifeste de reprise incompatible")
            cmd = state["request"]
            if args.profile and args.profile != state.get("profile"):
                parser.error("La reprise ne peut pas changer le profil.")
        else:
            if (cmd == "research") != (args.profile == PROFILE):
                parser.error("Seul research --profile research-v3 autorise un ajustement.")
            state = {
                "request": cmd,
                "steps": PARTS[cmd],
                "protocol": sha(D / "GEL.sha256"),
                "profile": args.profile,
                "started": now(),
            }
            if (
                cmd not in ("research", "pilot", "prepare")
                or cmd != "research"
                and path.exists()
                and read(path)["request"] == "research"
            ):
                path = STATE / (cmd + ".json")
        if state["steps"] != PARTS[cmd] or cmd == "research" and state["profile"] != PROFILE:
            raise PermissionError("Profil initial invalide")
        peers = check_processes()
        if peers and cmd != "doctor":
            raise RuntimeError(f"Calcul local actif {peers}")
        if args.command == "resume" and state.get("status") == "complete" and cmd == "research":
            try:
                verify()
                save(
                    STATE / "last_resume.json",
                    {
                        "verified": now(),
                        "profile": state["profile"],
                        "protocol": state["protocol"],
                        "reused": True,
                    },
                )
                print(
                    "Reprise vérifiée. Résultats intacts, aucune simulation ou entraînement supplémentaire."
                )
                return
            except (OSError, RuntimeError, AssertionError, ValueError) as err:
                print("Restauration des étapes invalidées", err, flush=True)
        if path.exists():
            save(STATE / "history" / (str(time.time_ns()) + "-" + path.name), read(path))
        state.update(pid=os.getpid(), completed=[], status="running")
        state.pop("error", None)
        for step in state["steps"]:
            state.update(step=step, changed=now())
            save(path, state)
            print(now(), step, flush=True)
            t = time.monotonic()
            try:
                callbacks[step]()
            except BaseException as exc:
                state.update(status="interrupted", error=str(exc), changed=now())
                save(path, state)
                raise
            state["completed"].append({"name": step, "seconds": time.monotonic() - t})
        state.update(status="complete", changed=now())
        save(path, state)
