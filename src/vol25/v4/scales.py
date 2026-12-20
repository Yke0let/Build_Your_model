"""Préfixes causaux V4, UTC en secondes, prix en centièmes, aucune cible."""

import argparse
import multiprocessing as mp
import os
import resource
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, fields
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from vol25.core import RESERVED, array, atomic, epoch, save
from vol25.data import ALL_SCALES, _bounds
from vol25.v2.native import FORMING
from vol25.v2.runner import Campaign

DEPTHS = (5, 10, 20, 50, 100, 200)
DESCRIPTORS = (
    "body",
    "upper",
    "lower",
    "body_last",
    "upper_last",
    "lower_last",
    "position",
    "position_last",
    "trend",
    "ret_last",
    "ret_previous",
    "ret_rms",
    "acceleration",
    "autocorrelation",
    "switches",
    "compression",
    "amplitude",
    "efficiency",
    "drawdown",
    "rebound",
    "from_high",
    "from_low",
    "age_high",
    "age_low",
    "age_switch",
    "switch_present",
    "lag_vs_finer_h4",
    "lag_observed",
)
NATIVE = ("start", "end", "o", "h", "l", "c", "segment")
BATCH = 768


@dataclass
class Branch:
    """Chaque tableau porte un axe initial identique à la grille H4."""

    available: np.ndarray
    start: np.ndarray
    end: np.ndarray
    mask: np.ndarray
    partial: np.ndarray
    partial_start: np.ndarray
    partial_ohlc: np.ndarray
    turn: np.ndarray
    descriptors: np.ndarray


def check_time(t, segment, idx, run):
    release = "2024-02-06" if run == "main" else "2024-03-20"
    if (
        not len(t)
        or t.dtype.kind != "i"
        or t[0] < epoch("2020-01-01")
        or t[-1] >= RESERVED
        or np.any(np.diff(t) <= 0)
        or np.any(t % 60)
        or np.any((t >= epoch("2023-12-28")) & (t <= epoch(release)))
    ):
        raise ValueError("Dates M1 invalides, scellées ou en quarantaine")
    if (
        segment.dtype.kind != "i"
        or len(t) != len(segment)
        or np.any(np.diff(segment) < 0)
        or np.any((np.diff(t) != 60) & (np.diff(segment) == 0))
    ):
        raise ValueError("Identifiants de segment non croissants ou trou non coupé")
    for year in ("2022", "2023"):
        change = epoch(year + "-01-01")
        k = np.searchsorted(t, change)
        if k < len(t) and (t[k] == change or (k > 0 and segment[k - 1] == segment[k])):
            raise ValueError("Frontière de partition franchie")
    if (
        idx.dtype.kind not in "iu"
        or not len(idx)
        or idx[0] < 0
        or idx[-1] >= len(t)
        or np.any(idx[1:] <= idx[:-1])
        or np.any(t[idx] % 14400)
    ):
        raise ValueError("Index H4 invalide")


def check_price(p):
    o, h, l, c = p.T
    if (
        p.dtype.kind != "i"
        or np.any(p <= 0)
        or np.any(p > 10**13)
        or np.any(h < np.maximum(o, c))
        or np.any(l > np.minimum(o, c))
    ):
        raise ValueError("OHLC entiers en centièmes requis")


def native(t, p, segment, unit):
    """Toutes les bougies U complètes regroupées sans traverser un changement de segment."""
    if unit == "M1":
        return np.column_stack((t - 60, t, p, segment))
    left, right = _bounds(t - 60, unit)
    first = np.r_[0, 1 + np.flatnonzero((left[1:] != left[:-1]) | (segment[1:] != segment[:-1]))]
    last = np.r_[first[1:] - 1, len(t) - 1]
    good = (t[first] == left[first] + 60) & (t[last] == right[last])
    high = np.maximum.reduceat(p[:, 1], first)
    low = np.minimum.reduceat(p[:, 2], first)
    a, b = first[good], last[good]
    return np.column_stack((left[a], t[b], p[a, 0], high[good], low[good], p[b, 3], segment[a]))


def forming(t, p, segment, idx, unit):
    """Une partielle exige sa vraie ouverture et toutes les M1 jusqu'à la décision."""
    close = t[idx]
    left, right = _bounds(close - 60, unit)
    start = np.searchsorted(t, left, side="right")
    valid = (close < right) & (t[start] == left + 60) & (segment[start] == segment[idx])
    raw = np.zeros((len(idx), 4), dtype=np.int64)
    for q in np.flatnonzero(valid):
        a, b = start[q], idx[q]
        raw[q] = p[a, 0], p[a : b + 1, 1].max(), p[a : b + 1, 2].min(), p[b, 3]
    result = np.zeros((len(idx), len(FORMING)), dtype=np.float32)
    o, h, l, c = raw[valid].T
    scale = np.maximum(1, h - l)
    result[valid] = np.column_stack(
        (
            (c - o) / scale,
            (h - np.maximum(o, c)) / scale,
            (np.minimum(o, c) - l) / scale,
            np.log(c / o) * 1000,
            (close[valid] - left[valid]) / (right[valid] - left[valid]),
            np.ones(len(c)),
        )
    )
    return result, np.where(valid, left, 0), raw


def pointers(bars, close, segment):
    """Index de fin exclusif dans bars et longueur contiguë disponible."""
    edge = np.searchsorted(bars[:, 1], close, side="right")
    begin = np.searchsorted(bars[:, 6], segment, side="left")
    return edge, np.maximum(0, edge - begin)


def windows(bars, close, segment):
    edge, count = pointers(bars, close, segment)
    n = len(edge)
    ends = np.zeros(n, dtype=np.int64)
    ends[count > 0] = bars[edge[count > 0] - 1, 1]
    starts = np.zeros((n, len(DEPTHS)), dtype=np.int64)
    mask = count[:, None] >= DEPTHS
    for k, depth in enumerate(DEPTHS):
        rows = mask[:, k]
        starts[rows, k] = bars[edge[rows] - depth, 0]
    # Le fond nul est réservé aux prix indisponibles.
    shape = (n, DEPTHS[-1])
    x = np.zeros((*shape, 4), dtype=np.int64)
    times = np.zeros(shape, dtype=np.int64)
    delta = np.arange(DEPTHS[-1], 0, -1)
    for a in range(0, n, BATCH):
        sl = slice(a, a + BATCH)
        i, j = np.nonzero(count[sl, None] >= delta)
        index = edge[i + a] - delta[j]
        x[i + a, j] = bars[index, 2:6]
        times[i + a, j] = bars[index, 1]
    return x, times, count, starts, ends, mask


def describe(x, times):
    """Résumé par ligne du préfixe sans ajustement intertemporel ni prix futur."""
    n, depth = x.shape[:2]
    o, h, l, c = x.astype(np.float64).transpose(2, 0, 1)
    widths = h - l
    scale = np.maximum(1, widths.mean(axis=1))
    # Variation de la première clôture depuis sa propre ouverture.
    ret = np.diff(c, axis=1, prepend=o[:, :1])
    body = c - o
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l
    pos = (c - l) / np.maximum(1, widths)
    high = h.max(axis=1)
    low = l.min(axis=1)
    span = np.maximum(1, high - low)
    step = c[:, -1] - o[:, 0]
    # Changement entre deux rendements non nuls consécutifs.
    opposite = ret[:, 1:] * ret[:, :-1] < 0
    turn = np.where(opposite, times[:, 1:], 0).max(axis=1)
    age = opposite[:, ::-1].argmax(axis=1)
    # Les extrêmes de la même bougie ne sont jamais ordonnés entre eux.
    dd = (np.maximum.accumulate(h, axis=1) - c).max(axis=1) / span
    rebound = (c - np.minimum.accumulate(l, axis=1)).max(axis=1) / span
    k = max(1, depth // 4)
    attr = np.column_stack(
        (
            body.mean(axis=1) / scale,
            upper.mean(axis=1) / scale,
            lower.mean(axis=1) / scale,
            body[:, -1] / scale,
            upper[:, -1] / scale,
            lower[:, -1] / scale,
            pos.mean(axis=1),
            pos[:, -1],
            step / (scale * np.sqrt(depth)),
            ret[:, -1] / scale,
            ret[:, -2] / scale,
            np.sqrt((ret**2).mean(axis=1)) / scale,
            (ret[:, -1] - ret[:, -2]) / scale,
            (ret[:, 1:] * ret[:, :-1]).sum(axis=1) / np.maximum(1, (ret**2).sum(axis=1)),
            opposite.mean(axis=1),
            widths[:, -k:].mean(axis=1) / scale,
            (high - low) / (scale * np.sqrt(depth)),
            step / np.maximum(1, np.abs(ret).sum(axis=1)),
            dd,
            rebound,
            (high - c[:, -1]) / span,
            (c[:, -1] - low) / span,
            h[:, ::-1].argmax(axis=1) / depth,
            l[:, ::-1].argmin(axis=1) / depth,
            age / depth,
            turn > 0,
            np.zeros(n),
            np.zeros(n),
        )
    ).astype(np.float32)
    return attr, turn


def summaries(x, times, mask):
    stats = np.zeros((*mask.shape, len(DESCRIPTORS)), dtype=np.float32)
    turns = np.zeros(mask.shape, dtype=np.int64)
    for k, depth in enumerate(DEPTHS):
        ids = np.flatnonzero(mask[:, k])
        for a in range(0, len(ids), BATCH):
            q = ids[a : a + BATCH]
            stats[q, k], turns[q, k] = describe(x[q, -depth:], times[q, -depth:])
    return stats, turns


def extract(t, p, segment, idx, unit):
    bars = native(t, p, segment, unit)
    x, times, count, starts, ends, mask = windows(bars, t[idx], segment[idx])
    partial, partial_start, raw = forming(t, p, segment, idx, unit)
    stats, turns = summaries(x, times, mask)
    return bars, x, Branch(count, starts, ends, mask, partial, partial_start, raw, turns, stats)


def attach_lags(turn, descriptors):
    """Ordre observable entre deux dernières inversions, comparées à profondeur égale."""
    u, v = turn[:, 1:], turn[:, :-1]
    valid = (u > 0) & (v > 0)
    delta = (u - v) / 14400
    descriptors[:, 1:, :, -2] = np.where(valid, delta, 0)
    descriptors[:, 1:, :, -1] = valid


def audit(t, p, segment, idx, unit, x, branch):
    """Compare la série réelle au calcul sur troncature puis sur futur remplacé."""
    # Une décision éloignée du redémarrage couvre les branches lentes. Le contrôle
    # reste borné à 200 bougies et à un seul segment réel.
    options = np.flatnonzero(branch.partial_start > 0)
    if not len(options):
        options = np.arange(len(idx))
    q = options[branch.available[options].argmax()]
    i = int(idx[q])
    a = np.searchsorted(segment, segment[i])
    if branch.mask[q, -1]:
        a = np.searchsorted(t, branch.start[q, -1], side="right")
    b = min(len(t), i + 1441, np.searchsorted(segment, segment[i], side="right"))
    for future in (False, True):
        stop = b if future else i + 1
        r = p[a:stop].copy()
        r[i - a + 1 :] = 10**12
        _, small, check = extract(t[a:stop], r, segment[a:stop], np.array([i - a]), unit)
        np.testing.assert_array_equal(small[0], x[q])
        for key in fields(Branch):
            lhs, rhs = getattr(check, key.name)[0], getattr(branch, key.name)[q]
            if key.name == "available":
                lhs, rhs = min(lhs, 200), min(rhs, 200)
            np.testing.assert_array_equal(lhs, rhs, err_msg=f"{unit} / {key.name}")
    return {"t": int(t[i]), "future_rows": int(b - i - 1), "prefix_rows": int(i - a + 1)}


def mapped(root, name):
    return np.load(root / f"{name}.npy", mmap_mode="r", allow_pickle=False)


def worker(args):
    unit, root, tmp = args
    begin = perf_counter()
    t, p, segment, idx = (mapped(tmp, k) for k in ("t", "p", "segment", "idx"))
    bars, x, branch = extract(t, p, segment, idx, unit)
    proof = audit(t, p, segment, idx, unit, x, branch)
    array(root / f"{unit}.npy", x)
    array(root / f"bars_{unit}.npy", bars)
    for key in fields(Branch):
        array(tmp / f"{unit}_{key.name}.npy", getattr(branch, key.name))
    return {
        "unit": unit,
        "closed": len(bars),
        "partial": int((branch.partial_start > 0).sum()),
        "seconds": round(perf_counter() - begin, 3),
        "truncation": proof,
    }


def read_frames(root, run):
    from .source import admissible, cuts

    grid = pd.read_parquet(root / "grid.parquet", columns=["i", "t", "segment", "part", "prefix20"])
    # Contrôle indépendant des horodatages dans la vue déjà purgée avant les prix.
    t, segment = (
        v.to_numpy()
        for v in pq.read_table(root / "m1.parquet", columns=["t", "segment"], use_threads=False).columns
    )
    idx = grid.i.to_numpy()
    check_time(t, segment, idx, run)
    if not admissible(t, cuts(run)).all():
        raise ValueError("Quarantaine étendue traversée")
    np.testing.assert_array_equal(t[idx], grid.t)
    np.testing.assert_array_equal(segment[idx], grid.segment)
    p = pq.read_table(root / "m1.parquet", columns=["o", "h", "l", "c"], use_threads=False)
    p = np.column_stack([v.to_numpy() for v in p.columns])
    check_price(p)
    return t, p, segment, idx, grid


def probe(folder, run, workers):
    t, p, segment, idx, grid = read_frames(folder, run)
    end = min(32 * 1440, len(t))
    small = idx[idx < end]
    pilot = np.ones(len(small), bool)
    source = perf_counter()
    for unit in ALL_SCALES:
        _, x, branch = extract(t[:end], p[:end], segment[:end], small, unit)
        audit(t[:end], p[:end], segment[:end], small, unit, x, branch)
        if unit in ("M5", "H1", "H4"):
            pilot &= branch.mask[:, DEPTHS.index(20)]
    np.testing.assert_array_equal(pilot, grid.prefix20.iloc[: len(small)])
    seconds = perf_counter() - source
    estimate = {
        "rows": end,
        "decisions": len(small),
        "seconds_serial": seconds,
        "workers": workers,
        "estimate_compute_seconds": seconds * len(idx) / len(small) / workers,
        "process_peak_MiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "working_budget_MiB": 1200 * (workers + 1),
    }
    save(folder / "scales/probe.json", estimate)
    print(run, estimate, flush=True)


def save_outputs(root, tmp, proof, grid):
    def combine(name):
        return np.stack([mapped(tmp, f"{unit}_{name}") for unit in ALL_SCALES], axis=1)

    for field in fields(Branch):
        values = combine(field.name)
        if field.name == "descriptors":
            attach_lags(mapped(root, "turn"), values)
            if not np.isfinite(values).all():
                raise ValueError("Descripteurs non finis")
        array(root / f"{field.name}.npy", values)
    mask = mapped(root, "mask")
    pilot = [ALL_SCALES.index(u) for u in ("M5", "H1", "H4")]
    np.testing.assert_array_equal(mask[:, pilot, DEPTHS.index(20)].all(axis=1), grid.prefix20)
    count = mapped(root, "available")
    partial = mapped(root, "partial")
    rows = []
    for part in ("train", "cal", "test"):
        q = np.flatnonzero(grid.part == part)
        for j, unit in enumerate(ALL_SCALES):
            for k, depth in enumerate(DEPTHS):
                rows.append(
                    {
                        "part": part,
                        "unit": unit,
                        "depth": depth,
                        "n_grid": len(q),
                        "n_closed": int(mask[q, j, k].sum()),
                        "n_partial": int(partial[q, j, -1].sum()),
                        "max_depth": int(count[q, j].max(initial=0)),
                    }
                )
    atomic(root / "coverage.csv", lambda temp: pd.DataFrame(rows).to_csv(temp, index=False))
    save(
        root / "contract.json",
        {
            "units": ALL_SCALES,
            "depths": DEPTHS,
            "n_grid": len(grid),
            "native": NATIVE,
            "time": "UTC seconds [start,end)",
            "price_scale": 100,
            "partial": FORMING,
            "descriptors": DESCRIPTORS,
            "rows": "grid.parquet",
            "proof": proof,
        },
    )


def build(folder, run, workers):
    root = folder / "scales"
    t, p, segment, idx, grid = read_frames(folder, run)
    with TemporaryDirectory(dir=root) as scratch:
        tmp = Path(scratch)
        for name, x in (("t", t), ("p", p), ("segment", segment), ("idx", idx)):
            array(tmp / f"{name}.npy", x)
        jobs = [(u, root, tmp) for u in ALL_SCALES]
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
                proof = []
                for start in range(0, len(jobs), 2 * workers):
                    proof.extend(pool.map(worker, jobs[start : start + 2 * workers]))
        else:
            proof = [worker(job) for job in jobs]
        save_outputs(root, tmp, proof, grid)


def run_scales(run, workers=4, probe_only=False):
    from .paths import RUNS, A

    if run not in RUNS or workers < 1:
        raise ValueError("Protocole ou nombre de processus invalide")
    parent = A / run
    root = parent / "scales"
    files = [root / f"{field.name}.npy" for field in fields(Branch)]
    files += [root / f"{prefix}{u}.npy" for u in ALL_SCALES for prefix in ("bars_", "")]
    files += [root / "coverage.csv", root / "contract.json"]
    code = Path(__file__).resolve()
    with Campaign(root) as job:
        sources = [
            parent / "grid.parquet",
            parent / "m1.parquet",
            A / "quarantine.json",
            code,
            code.parent / "source.py",
            code.parent.parent / "data.py",
            code.parent.parent / "v2/native.py",
        ]
        job.stage(
            "probe",
            lambda: probe(parent, run, workers),
            inputs=sources,
            outputs=[root / "probe.json"],
            params={"workers": workers},
        )
        if probe_only:
            return
        job.stage(
            "scales",
            lambda: build(parent, run, workers),
            inputs=sources,
            outputs=files,
            params={"run": run, "depths": DEPTHS, "scales": ALL_SCALES},
        )
    print(run, "unités prêtes", root / "coverage.csv", flush=True)


def main():
    from .paths import RUNS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=RUNS)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    cpus = min(len(os.sched_getaffinity(0)), int(os.getenv("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    for run in (args.run,) if args.run else RUNS:
        run_scales(run, min(args.workers, cpus, len(ALL_SCALES)), args.probe)


if __name__ == "__main__":
    main()
