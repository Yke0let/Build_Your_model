"""Parcours CLI V2 distinct du gel V1."""

import argparse
from pathlib import Path

import pandas as pd

from vol25 import hpc
from vol25.core import RESERVED, epoch, table
from vol25.data import load_m1

from .passage import CONFIG, plan
from .runner import Campaign, probe

BASE = Path("artifacts/v2_16000")
SRC = Path("src/vol25/v2")
STAGES = (
    "audit",
    "catalogue",
    "prepare",
    "reference",
    "networks",
    "tabular",
    "train",
    "predict",
    "replay",
    "evaluate",
    "report",
)


def run(action, profile):
    cfg = plan()
    p = cfg[profile]
    root = BASE / profile
    if (
        cfg["unit"] != "price_units"
        or cfg["steps_per_unit"] != 100
        or cfg["threshold"] != 16000
        or cfg["operator"] != ">"
        or epoch(p["stop"]) > RESERVED
    ):
        raise ValueError("Campagne incompatible ou unité MT5 non certifiée")
    hpc.ROOT = BASE / "hpc"
    with Campaign(root) as c:

        def stage(name, fn, modules, inputs, outputs):
            sources = [SRC / f"{s}.py" for s in modules.split()]
            print(profile, name, flush=True)
            c.stage(
                name,
                fn,
                inputs=[CONFIG, Path("requirements.lock"), *sources, *inputs],
                outputs=outputs,
                params={"profile": profile},
            )

        def bars():
            frame = load_m1("Data", epoch(p["start"]), epoch(p["stop"]))
            if (frame.time >= RESERVED).any():
                raise ValueError("Période réservée")
            table(root / "bars.parquet", frame)

        feed = root / "bars.parquet"
        if action in ("audit", "run", "resume", "prepare", "catalogue"):
            stage("prices", bars, "units", ["Data", "src/vol25/data.py"], [feed])
        if action in ("audit", "run", "resume"):
            from .units import audit

            stage(
                "audit",
                lambda: audit("Data", root / "audit"),
                "units",
                ["Data", "src/vol25/data.py"],
                [root / "audit"],
            )
            stage(
                "probe",
                lambda: probe(root / "allocation"),
                "runner",
                ["configs/hpc.json"],
                [root / "allocation"],
            )
        if action in ("catalogue", "run", "resume"):
            from .pivots import build

            stage(
                "catalogue",
                lambda: build(pd.read_parquet(feed), root / "catalogue"),
                "pivots",
                [feed],
                [root / "catalogue"],
            )
        if action in ("prepare", "run", "resume"):
            from . import barriers, native, splits

            stage(
                "labels", lambda: barriers.prepare(root), "barriers passage", [feed], [root / "labels"]
            )
            stage(
                "splits",
                lambda: splits.build(root, profile),
                "splits",
                [feed, root / "labels"],
                [root / "splits"],
            )
            stage(
                "native",
                lambda: native.build(pd.read_parquet(feed), root / "native"),
                "native units",
                [feed],
                [root / "native"],
            )
        downstream(c, root, profile, action, stage)
        print("OK", profile, action, flush=True)


def downstream(c, root, profile, action, stage):
    if action in (
        "resume",
        "run",
        "reference",
        "networks",
        "tabular",
        "train",
        "predict",
        "replay",
        "evaluate",
        "report",
    ):
        from .workflow import dispatch

        dispatch(root, profile, action, stage)
    elif action == "prospective":
        from .prospective import seal

        print(seal(root, profile), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=[*STAGES, "resume", "run", "prospective"])
    cli.add_argument("--profile", choices=["smoke", "research"], default="smoke")
    args = cli.parse_args()
    run(args.action, args.profile)


if __name__ == "__main__":
    main()
