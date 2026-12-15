"""Entrée unique, sans flux externe ni ordre réel."""

import argparse
import json
import os
from pathlib import Path


def main():
    for name in (
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "POLARS_MAX_THREADS",
    ):
        os.environ[name] = "2"
    cli = argparse.ArgumentParser(prog="python -m vol25")
    parsers = cli.add_subparsers(dest="action", required=True)
    for name in [
        "doctor",
        "audit",
        "prepare",
        "benchmark",
        "run",
        "resume",
        "evaluate",
        "replay",
        "report",
        "controls",
        "long",
    ]:
        sub = parsers.add_parser(name)
        if name in ("audit", "prepare", "run", "long"):
            sub.add_argument("--root", "--path", default="Data")
        if name in ("run", "benchmark"):
            sub.add_argument("--devices", default="auto")
        if name in ("run", "resume", "report", "replay"):
            sub.add_argument("--run-id", required=name in ("resume", "report"))
        if name == "run":
            sub.add_argument("--profile", choices=["smoke", "research"], default="smoke")
        if name == "prepare":
            sub.add_argument("--start", default="2020-06-04")
            sub.add_argument("--end", default="2025-01-01")
            sub.add_argument("--partial", action="store_true")
            sub.add_argument("--out", default="artifacts/prepared")
        if name == "evaluate":
            sub.add_argument("--frozen", required=True)
        if name == "replay":
            sub.add_argument("--mode", choices=["paper", "demo"], default="paper")
    args = cli.parse_args()
    if args.action in ("doctor", "benchmark"):
        from .hpc import benchmark, doctor

        result = doctor() if args.action == "doctor" else benchmark(args.devices)
    elif args.action == "audit":
        from .data import audit

        result = audit(args.root)
    elif args.action == "prepare":
        from .preparation import prepare

        result = prepare(args.root, args.start, args.end, args.out, args.partial)
    elif args.action == "report":
        from .pipeline import location
        from .report import report

        result = report(location(args.run_id))
    elif args.action == "long":
        from .economy import compare_long
        from .longstudy import run

        result = run(args.root)
        result["paired"] = compare_long()
    elif args.action == "replay":
        from .pipeline import location
        from .replay import replay

        result = replay(location(args.run_id or Path("artifacts/latest").read_text().strip()), args.mode)
    elif args.action == "controls":
        from .validation import controls, witness

        result = {"witness": witness(), "controls": controls()}
    elif args.action == "evaluate":
        from .pipeline import evaluate

        result = evaluate(Path(args.frozen))
    else:
        from .pipeline import launch

        result = (
            launch(args.run_id, resume=True)
            if args.action == "resume"
            else launch(args.run_id, args.profile, args.devices, args.root)
        )
    print(json.dumps(result, default=str, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
