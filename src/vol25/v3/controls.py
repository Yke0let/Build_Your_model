"""Répliques indépendantes en processus spawn. Aucun portefeuille n'est découpé."""

import multiprocessing as mp
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from vol25.core import atomic, save, table
from vol25.hpc import budget
from vol25.v2.runner import Campaign

from . import engine as e
from .grid import M, P, audit, clip, stack
from .paths import IDS, VIDEO, A, C, D, R, bars, csv, ensure, read
from .reference import PILOT_END

V = A / "variants"
B = A / "batches"
T = B / "mmap"
STRESS = {
    "zero": {"spread": 0},
    "half": {"spread": 50},
    "double": {"spread": 200},
    "slip": {"slippage": 25},
    "carry": {"carry": 5},
    "plus2": {"latency": 2},
    "plus5": {"latency": 5},
}
MODES = [
    "flat",
    "calendar",
    "resume",
    "winning",
    "trailing",
    "reduce",
    "h4",
    "lower",
    "delay",
    "unfiltered",
]


def pack():
    tape = e.prepare(bars(), pd.read_parquet(A / "market/signals.parquet"))
    for key in ["times", "prices", "ends"]:

        def dump(p, k=key):
            with p.open("wb") as f:
                np.save(f, getattr(tape, k), allow_pickle=False)

        atomic(T / (key + ".npy"), dump)
    save(T / "id.json", {"sha": tape.fingerprint})
    daily = pd.read_parquet(M / "daily.parquet")
    q = {}
    for year in sorted(daily.fold.unique()):
        ref = daily.loc[daily.fold < year].groupby("policy").exposure.sum()
        denominator = ref.get("NI", 0.0)
        q[str(year)] = float(np.clip(0.25 * ref.FI / denominator, 0.25, 1)) if denominator else 0.25
    save(T / "size.json", q)


def setup():
    global MARKET, PILOT, SIGNAL, KEYS, BINS
    arrays = [
        np.load(T / (k + ".npy"), mmap_mode="r", allow_pickle=False) for k in ["times", "prices", "ends"]
    ]
    s = pd.read_parquet(A / "market/signals.parquet")
    idx = np.searchsorted(arrays[0], s.t.to_numpy() - 60)
    assert (arrays[0][idx] + 60 == s.t).all()
    MARKET = e.Tape(
        *arrays,
        {
            int(i): {k: v if pd.notna(v) else None for k, v in row.items()}
            for i, row in zip(idx, s.to_dict("records"), strict=True)
        },
        read(T / "id.json")["sha"],
    )
    PILOT = None
    KEYS = idx[(s.t % 14400 == 0) & s.valid]
    SIGNAL = np.array([MARKET.signals[k]["signal"] for k in KEYS])
    dates = pd.to_datetime([MARKET.signals[k]["t"] for k in KEYS], unit="s", utc=True)
    BINS = list(
        pd.Series(np.arange(len(KEYS))).groupby([dates.year, dates.month, dates.hour]).indices.values()
    )


def perturb(name, seed):
    rng = np.random.default_rng(np.random.SeedSequence([42, seed]))
    out = SIGNAL.copy()
    if name == "dates":
        for group in BINS:
            out[group] = rng.permutation(out[group])
    elif name == "sens":
        out = out * rng.choice([-1, 1], size=len(KEYS))
    else:
        src = {MARKET.signals[k]["t"]: v for k, v in zip(KEYS, SIGNAL, strict=True)}
        out = np.array([src.get(MARKET.signals[k]["t"] - int(name[-1]) * 86400, 0) for k in KEYS])
    changed = MARKET.signals.copy()
    for k, value in zip(KEYS, out, strict=True):
        changed[k] = dict(changed[k], signal=int(value))
    return replace(MARKET, signals=changed, fingerprint=f"{MARKET.fingerprint}:{name}:{seed}")


def experiment(job):
    name, policy, seed = job
    suffix = f"{name}-{policy}" + (f"-{seed:02}" if seed is not None else "")
    path = V / suffix
    study = name in ["pilot", "main"]
    with Campaign(B / suffix) as c:

        def run():
            global PILOT
            start = monotonic()
            if study:
                if name == "pilot" and PILOT is None:
                    PILOT = clip(
                        bars(PILOT_END),
                        pd.read_parquet(P / "inputs/signals.parquet"),
                        VIDEO[0],
                        PILOT_END,
                    )
                result = e.studies(PILOT if name == "pilot" else MARKET, None, policy)
                report = {k: len(v) for k, v in result.items()}
            else:
                options = STRESS.get(name, {})
                data = MARKET
                if name in MODES:
                    options = {"mode": name}
                elif name == "exposition":
                    options = {"qty_by_year": read(T / "size.json")}
                elif name in ["dates", "sens", "lag1", "lag7"]:
                    data = perturb(name, seed or 0)
                result = e.simulate(data, None, policy, **options)
                report = audit(result)
                d = result["daily"]
                report.update(
                    per_day=float(d[d.complete].net.mean()),
                    fees=float(d.fees.sum()),
                    exposure=float(d.exposure.sum()),
                    additions=int(result["baskets"].adds.sum()),
                    active=int((d.exposure > 0).sum()),
                    settings=str(options),
                )
            for k, df in result.items():
                table(path / (k + ".parquet"), df)
            save(
                path / "report.json",
                dict(
                    name=name,
                    policy=policy,
                    seed=seed,
                    pid=os.getpid(),
                    seconds=monotonic() - start,
                    **report,
                ),
            )

        inputs = [Path(__file__), Path(e.__file__), D / "GEL.sha256", T / "id.json"]
        if name == "exposition":
            inputs.append(T / "size.json")
        if name == "pilot":
            inputs.append(P / "inputs/signals.parquet")
        c.stage("simulate", run, inputs=inputs, outputs=[path], params={"job": job})
    return suffix, read(path / "report.json")


def jobs():
    return (
        [(k, p, None) for k in ["main", "pilot"] for p in IDS]
        + [(k, "FI", None) for k in MODES]
        + [("exposition", "NI", None)]
        + [(k, p, None) for k in list(STRESS) + ["lag1", "lag7"] for p in IDS]
        + [(k, "FI", seed) for k in ["dates", "sens"] for seed in range(64)]
    )


def bounded(pool, tasks, width):
    pending = set()
    iterator = iter(tasks)
    while True:
        while len(pending) < 2 * width:
            task = next(iterator, None)
            if task is None:
                break
            pending.add(pool.submit(experiment, task))
        if not pending:
            break
        ready, pending = wait(pending, return_when=FIRST_COMPLETED)
        for f in ready:
            yield f.result()


def combine(k):
    root = M if k == "main" else P
    for table_name in ["divergences", "ablations"]:
        df = stack([pd.read_parquet(V / f"{k}-{p}" / (table_name + ".parquet")) for p in IDS])
        table(root / (table_name + ".parquet"), df)
        if k == "main":
            csv(
                C / ("decisions_divergentes.csv" if table_name == "divergences" else "ablations.csv"), df
            )


def run(workers=16):
    ensure()
    assert read(P / "validation.json")["valid"] and len(read(M / "summary.json")) == 9
    limit = budget(workers)
    width = max(1, min(limit["workers"], limit["ram_budget_bytes"] // (2 << 30)))
    with Campaign(B) as c:
        if (B / "timings.json").exists():
            save(B / "runs" / f"{c.session}.json", read(B / "timings.json"))
        c.stage(
            "pack",
            pack,
            inputs=[
                Path(__file__),
                Path(e.__file__),
                R / "bars.parquet",
                A / "market/signals.parquet",
                M / "daily.parquet",
            ],
            outputs=[T],
        )
        start = monotonic()
        tasks = jobs()
        summary = {}
        with ProcessPoolExecutor(width, mp_context=mp.get_context("spawn"), initializer=setup) as pool:
            for suffix, listing in bounded(pool, tasks, width):
                summary[suffix] = listing
                if len(summary) % 10 == 0 or len(summary) == len(tasks):
                    save(
                        B / "progress.json",
                        {
                            "completed": sorted(summary),
                            "total": len(tasks),
                            "elapsed": monotonic() - start,
                        },
                    )
                    print(len(summary), len(tasks), round(monotonic() - start, 2), flush=True)
        for k in ("main", "pilot"):
            combine(k)
        info = (
            pd.DataFrame.from_dict(summary, orient="index")
            .rename_axis("scenario")
            .sort_index()
            .reset_index()
        )
        csv(C / "temoins.csv", info[~info.name.isin(["main", "pilot"])])
        save(
            B / "timings.json",
            {
                "seconds": monotonic() - start,
                "width": width,
                "allocation": limit,
                "queue": width * 2,
                "jobs": len(summary),
            },
        )


if __name__ == "__main__":
    run()
