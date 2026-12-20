"""Validation V4 après gel. Aucun ajustement ne s'exécute dans ce module."""

import multiprocessing as mp
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from vol25.v2.runner import Campaign

from .paths import RUNS, TEST, A, D, W, atomic, csv, ensure, read, save, sha, table
from .stats_blocks import DRAWS, LENGTHS, holm, spans
from .stats_methods import FUSION, comparisons, quality, secondary
from .stats_pairs import annotate, geometry_history, label_movements

ROOT = A / "stats"
SOURCES = sorted(Path(__file__).parent.glob("stats*.py"))
FILENAMES = [
    "occurrences.parquet",
    "validation.csv",
    "familles.csv",
    "stats_intervalles.csv",
    "stats_calibration.csv",
    "stats_v3.csv",
]
KEY = ["run", "method", "family", "side"]


def assignments(run):
    r = A / run
    return [r / key / "assign.parquet" for key in ["simple", "deep", "classic"]]


def inputs(run):
    r = A / run
    return [
        *SOURCES,
        D / "GEL.sha256",
        A / "quarantine.json",
        *assignments(run),
        *[
            r / name
            for name in [
                "evaluation.parquet",
                "grid.parquet",
                "scales/H4.npy",
                "events/windows.parquet",
                "events/catalogue.parquet",
                "events/labels.parquet",
                "scores/horizons.parquet",
                "scores/frozen.json",
            ]
        ],
    ]


def plan(run):
    frozen = read(A / run / "scores/frozen.json")
    for name, digest in frozen.items():
        if sha(A / run / "scores" / name) != digest:
            raise ValueError("Prévisions altérées")
    branches = pd.concat(
        [pd.read_parquet(p, columns=["method", "family", "ref_t"]) for p in assignments(run)],
        ignore_index=True,
    )
    register = branches.groupby(["method", "family"], as_index=False).ref_t.max()
    methods = sorted(pd.read_parquet(A / run / "evaluation.parquet", columns=["method"]).method.unique())
    if methods != sorted(register.method.unique()):
        raise ValueError("Affectations non retrouvées dans l’évaluation")
    names = {
        m: {int(k): int(t) for k, t in f[["family", "ref_t"]].itertuples(index=False)}
        for m, f in register.groupby("method")
    }
    return [(run, j, {m: names[m] for m in methods[j::8]}) for j in range(8)]


def worker(job):
    run, j, registered = job
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    root = A / run
    dest = ROOT / "parts" / run / str(j)
    methods = list(registered)
    fusion_needed = any(m.startswith(FUSION + "_") for m in methods)
    read_methods = sorted(set(methods) | ({FUSION} if fusion_needed else set()))
    z = pd.read_parquet(root / "evaluation.parquet", filters=[("method", "in", read_methods)])
    if not z.part.eq("test").all() or (z.t < TEST).any():
        raise ValueError("Périmètre d'évaluation")
    z["run"] = run
    z["full"] = z.complete & z.eligible
    z = z.merge(label_movements(run), on=["t", "side"], how="left", validate="m:1")
    fusion = z[z.method == FUSION].sort_values(["t", "side"]) if fusion_needed else None
    geo = geometry_history(run)
    if j == 0:
        save(dest / "context.json", geo["params"])
    events = []
    families = []
    intervals = []
    effects = []
    reliability = []
    strata = []
    for method, x in z[z.method.isin(methods)].groupby("method"):
        effects.extend(comparisons(run, method, x, fusion=fusion))
        if method == "pilot":
            effects.extend(secondary(run, x))
        quality_v3, bins = quality(run, method, x)
        reliability.extend(bins)
        strata.extend(quality_v3)
        for side, d in x.groupby("side"):
            y, rows, uncertainty = annotate(run, side, method, d, geo, registered[method])
            events.append(y)
            families.extend(rows)
            intervals.extend(uncertainty)
    table(dest / "cases.parquet", pd.concat(events, ignore_index=True))
    for key, result in [
        ("families", families),
        ("intervals", intervals),
        ("effects", effects),
        ("reliability", reliability),
        ("strata", strata),
    ]:
        table(dest / f"{key}.parquet", pd.DataFrame(result))
    print(run, j, len(events), len(families), len(effects), flush=True)


def parallel(jobs):
    with ProcessPoolExecutor(8, mp_context=mp.get_context("spawn")) as pool:
        list(pool.map(worker, jobs))


def assemble():
    batches = [ROOT / "parts" / r / str(j) for r in RUNS for j in range(8)]

    def collect(key):
        return pd.concat(
            [pd.read_parquet(folder / f"{key}.parquet") for folder in batches], ignore_index=True
        )

    effects = collect("effects")
    intervals = collect("intervals")
    assert effects.primary.sum() == 1
    all_p = np.r_[effects.p.mask(effects.primary), intervals.p]
    corrected = holm(all_p)
    m = np.isfinite(corrected).sum()
    for df, values in [(effects, corrected[: len(effects)]), (intervals, corrected[len(effects) :])]:
        df["p_holm"] = values
        df["tests"] = m
        df["significant"] = df.p_holm <= 0.05
    # Le contraste principal est séparé et ne subit aucune correction.
    ix = effects.primary
    effects.loc[ix, "significant"] = effects.p[ix] <= 0.05
    families = collect("families").merge(intervals[intervals.block_days == 56], on=KEY, validate="1:1")
    assert not effects.duplicated(
        ["run", "method", "side", "year", "minutes", "target", "block_days", "candidate", "reference"]
    ).any()
    csv(W / "validation.csv", effects)
    csv(W / "familles.csv", families)
    csv(W / "stats_intervalles.csv", intervals)
    csv(W / "stats_calibration.csv", collect("reliability"))
    csv(W / "stats_v3.csv", collect("strata"))

    def append(path):
        schema = pq.read_schema(batches[0] / "cases.parquet")
        with pq.ParquetWriter(path, schema, compression="zstd") as writer:
            for b in batches:
                piece = pq.read_table(b / "cases.parquet")
                writer.write_table(piece.cast(schema), row_group_size=32000)

    atomic(W / "occurrences.parquet", append)
    nr = pq.ParquetFile(W / "occurrences.parquet").metadata.num_rows
    assert nr == families.total.sum()
    selected = effects.loc[ix].iloc[0].dropna().to_dict()
    info = {
        "primary": selected,
        "exploratory_tests": m,
        "significant": int(np.count_nonzero(corrected <= 0.05)),
        "draws": DRAWS,
        "occurrences": nr,
        "blocks": {r: {k: spans(r, k).tolist() for k in LENGTHS} for r in RUNS},
    }
    save(ROOT / "summary.json", info)
    print(info["primary"], flush=True)


def main():
    ensure()
    with Campaign(ROOT) as c:
        for run in RUNS:
            c.stage(
                run,
                lambda run=run: parallel(plan(run)),
                inputs=inputs(run),
                outputs=[ROOT / "parts" / run],
            )
        c.stage(
            "aggregate",
            assemble,
            inputs=[ROOT / "parts", *SOURCES],
            outputs=[W / f for f in FILENAMES] + [ROOT / "summary.json"],
        )
        audit = Path("tests/v4/test_stats_audit.py")
        c.stage(
            "independent",
            lambda: subprocess.run([sys.executable, str(audit)], check=True),
            inputs=[
                audit,
                W / "validation.csv",
                A / "quarantine.json",
                *[
                    p
                    for run in RUNS
                    for p in [
                        A / run / "grid.parquet",
                        A / run / "m1.parquet",
                        A / run / "scales/H4.npy",
                        A / run / "scores/shards/simple",
                        A / run / "evaluation.parquet",
                        A / "pilot" / run / "parametres.npz",
                        A / run / "classic/candidates.csv",
                        A / run / "classic/assign.parquet",
                        A / run / "classic/locations.parquet",
                        *sorted((A / run / "classic").glob("*/density.csv")),
                        *sorted((A / run / "classic").glob("*/profiles.parquet")),
                    ]
                ],
            ],
            outputs=[ROOT / "reproduction.json"],
        )


if __name__ == "__main__":
    main()
