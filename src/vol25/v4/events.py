"""Campagne des issues et événements V4, verrouillée et reprise par empreintes."""

import argparse
from pathlib import Path

from vol25.v2.runner import Campaign

from . import events_labels as lab


def run(root, task):
    common = [*lab.INPUTS, root / "m1.parquet", root / "grid.parquet"]
    out = root / "events"
    with Campaign(out) as work:
        work.stage(
            "h4",
            lambda: lab.labels(root),
            common,
            [out / f for f in ("labels.parquet", "censor.csv", "parity.json")],
        )
        if task in ("all", "catalogue"):
            from . import events_catalogue as legs

            work.stage(
                "legs",
                lambda: legs.catalogue(root),
                [*common, *legs.INPUTS, out / "labels.parquet"],
                [out / f for f in legs.OUTPUTS],
            )
        if task in ("all", "minute"):
            from . import events_minute as minute

            work.stage(
                "minute",
                lambda: minute.minute(root),
                [*common, Path(minute.__file__), out / "labels.parquet"],
                [out / f for f in minute.OUTPUTS],
            )

        if task == "all":
            from . import events_access as combine

            work.stage(
                "access",
                lambda: combine.access(out),
                [
                    Path(combine.__file__),
                    root / "grid.parquet",
                    *[
                        out / name
                        for name in (
                            "periods.csv",
                            "episodes.parquet",
                            "delays.parquet",
                            "catalogue.parquet",
                            "m1_up.parquet",
                            "m1_down.parquet",
                            "h4_periods.parquet",
                        )
                    ],
                ],
                [out / "cluster_access.csv"],
            )


def main():
    from .paths import RUNS, A

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=("all", "labels", "minute", "catalogue"), default="all")
    ap.add_argument("--run", choices=(*RUNS, "both"), default="both")
    args = ap.parse_args()
    for name in RUNS if args.run == "both" else (args.run,):
        run(A / name, args.task)


if __name__ == "__main__":
    main()
