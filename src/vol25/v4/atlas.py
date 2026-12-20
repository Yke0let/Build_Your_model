"""Atlas statique consultable directement depuis le disque du cluster."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from vol25.data import ALL_SCALES
from vol25.v2.runner import Campaign

from .atlas_data import AUDIT, OUT, ROOT, coverage, generate_blind, price
from .paths import RUNS, A, D, ensure

ENGINE = [ROOT / "atlas_data.py", ROOT.parent / "v3/studio.py", D / "GEL.sha256"]


def parallel(fn):
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        list(pool.map(fn, RUNS))


def build(opts="full"):
    ensure()
    with Campaign(AUDIT / "state") as c:
        if opts in ("full", "data"):
            base = [*ENGINE, *[A / run / "grid.parquet" for run in RUNS]]
            scales = [
                *base,
                *[
                    A / run / "scales" / (name + ".npy")
                    for run in RUNS
                    for name in [
                        "end",
                        "partial_start",
                        "partial_ohlc",
                        *["bars_" + u for u in ALL_SCALES],
                    ]
                ],
            ]
            c.stage("prices", lambda: parallel(price), inputs=scales, outputs=[OUT / "prices"])
            c.stage(
                "blind",
                lambda: parallel(generate_blind),
                inputs=scales,
                outputs=[OUT / "blind", *[AUDIT / (run + "-blind.json") for run in RUNS]],
            )
            c.stage(
                "coverage",
                lambda: parallel(coverage),
                inputs=[
                    *base,
                    *[
                        A / run / name
                        for run in RUNS
                        for name in [
                            "m1.parquet",
                            "events/catalogue.parquet",
                            "events/windows.parquet",
                            "events/coverage.csv",
                            "events/labels.parquet",
                            "events/h4_periods.parquet",
                            "scores/v3.parquet",
                            "events/cluster_access.csv",
                            "events/delays.csv",
                            "scales/coverage.csv",
                        ]
                    ],
                ],
                outputs=[OUT / "grid"],
            )
        if opts == "data":
            return
        from .atlas_report import frontend, reports

        if opts in ("full", "reports"):
            reports(c)
        if opts in ("full", "web"):
            frontend(c)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["full", "data", "reports", "web"], default="full")
    build(p.parse_args().stage)


if __name__ == "__main__":
    main()
