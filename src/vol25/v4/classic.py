"""V4. Recherche des motifs classiques à partir des H4 sans trou."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from V4_VOL25 import motifs as kit
from vol25.v2.runner import Campaign
from .classic_distances import compare, verify, recurrent, LENGTHS, WIDTH
from .classic_shapes import fit_shape, SEC, FOLLOW
from .paths import A, D, CAL, TEST, RESERVED, PROFILE, RUNS, authorize, save, read, csv, table, KIT

SOURCES = [*sorted(Path(__file__).parent.glob("classic*.py")), KIT / "motifs.py", D / "GEL.sha256"]
AUX = ["H4.npy", "mask.npy", "start.npy", "end.npy", "contract.json"]
OUTPUTS = [
    "assign.parquet",
    "profiles.parquet",
    "recurrences.csv",
    "density.csv",
    "diagnostic.json",
    "candidates.csv",
    "locations.parquet",
]


def history(root):
    g = pd.read_parquet(root / "grid.parquet", columns=["t", "part", "eligible", "segment"])
    t = g.t.to_numpy()
    if np.any(np.diff(t) <= 0) or t.max() >= RESERVED or not np.array_equal(t < CAL, g.part == "train"):
        raise ValueError("Grille interdite ou non ordonnée")
    s = root / "scales"
    spec = read(s / "contract.json")
    i = spec["units"].index("H4")
    assert tuple(spec["depths"]) == LENGTHS

    def arr(n):
        return np.load(s / (n + ".npy"), mmap_mode="r", allow_pickle=False)

    raw = arr("H4")
    assert raw.shape == (len(t), 200, 4)
    valid = raw[:, -np.array(LENGTHS), 0] > 0
    assert np.array_equal(valid, arr("mask")[:, i])
    assert np.array_equal(np.where(valid, t[:, None] - SEC * np.array(LENGTHS), 0), arr("start")[:, i])
    assert np.all((raw[:, -1, 0] == 0) | (arr("end")[:, i] == t))
    return g, raw


def density(z, t, train):
    x = z[train]
    names, medoids = kit.density_fit(x, 10, 0.90)
    codes = kit.density_assign(z, medoids)
    in_sample = adjusted_rand_score(names, codes[train])
    # Stabilité sous suppression déterministe de blocs hebdomadaires.
    keep = (t[train] // 604800) % 5 != 0
    sub, _ = kit.density_fit(x[keep], 10, 0.90)
    ari = adjusted_rand_score(names[keep], sub)
    codes[train] = names
    refs = np.full(len(t), -1, dtype="int64")
    d = np.full(len(t), np.nan)
    trace = []
    for key, (center, radius) in medoids.items():
        ref = t[train][np.flatnonzero((x == center).all(1) & (names == key))[0]]
        refs[codes == key] = ref
        d[codes == key] = np.linalg.norm(z[codes == key] - center, axis=1)
        trace.append(dict(code=key, ref_t=ref, radius=radius, discovery=sum(names == key)))
    trace.append(dict(code=-1, ref_t=-1, radius=np.nan, discovery=sum(names == -1)))
    return (
        codes,
        d,
        refs,
        trace,
        dict(
            ari_80pct=ari,
            ari_surrogate=in_sample,
            hdbscan_clusters=len(medoids),
            noise_train=int((names == -1).sum()),
        ),
    )


def prepare(g, raw, length):
    t = g.t.to_numpy()
    x = raw[:, -length:, 3]
    valid = x[:, 0] > 0
    std = x.std(1)
    idx = np.flatnonzero(valid & (std > 0))
    z = np.ascontiguousarray(kit.zrows(x[idx]))
    ts = t[idx]
    train = ts < CAL
    counts = np.searchsorted(ts[train] + FOLLOW, ts - SEC * length, side="left")
    return t, idx, z, ts, train, counts, int((valid & (std == 0)).sum())


def benchmark(root, out, workers):
    g, raw = history(root)
    stats = []
    for length in LENGTHS:
        _, _, z, _, train, counts, _ = prepare(g, raw, length)
        a = z[train][:256].copy()
        b = z[train][-64:].copy()
        count = np.full(len(b), len(a))
        compare(b[:1], a, count[:1])
        start = perf_counter()
        e, d, _ = compare(b, a, count)
        elapsed = perf_counter() - start
        stats.append(
            dict(
                length=length,
                rows=len(b),
                bank=len(a),
                seconds=elapsed,
                estimated_cpu_seconds=elapsed * counts.sum() / count.sum(),
                **verify(b, a, count, e, d),
            )
        )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    save(
        out,
        dict(
            workers=workers,
            rows=stats,
            peak_rss_kib=rss,
            estimated_peak_kib=workers * (rss + 512 * 1024),
            estimated_cpu=sum(s["estimated_cpu_seconds"] for s in stats),
        ),
    )


def process(root, out, length):
    start = perf_counter()
    g, raw = history(root)
    t, idx, z, ts, train, counts, constants = prepare(g, raw, length)
    eu, dtw, pruned = compare(z, z[train], counts)
    audit = verify(z, z[train], counts, eu, dtw)
    info = dict(t=ts, start=ts - length * SEC, n=counts)
    frames = []
    recs = []

    def expand(method, code, distance, ref):
        a = pd.DataFrame(dict(t=t, method=method, family=-2, distance=np.nan, ref_t=-1))
        a.loc[idx, "family"] = code
        a.loc[idx, "distance"] = np.where(np.isfinite(distance), distance, np.nan)
        a.loc[idx, "ref_t"] = ref
        frames.append(a)

    for label, (dist, k) in [("matrix", eu), ("dtw", dtw)]:
        method = f"{label}_H4_{length}"
        nearest = np.where(k >= 0, ts[train][k], -1)
        assert np.all(nearest[k >= 0] + FOLLOW < info["start"][k >= 0])
        info[label + "_t"] = nearest
        info[label + "_distance"] = np.where(k >= 0, dist, np.nan)
        codes, refs, anchors = recurrent(z, ts, train, dist, k, label == "dtw", length * SEC)
        recs += [dict(method=method, **a) for a in anchors]
        expand(method, codes, dist, refs)
    table(out / "profiles.parquet", pd.DataFrame(info))
    csv(out / "recurrences.csv", pd.DataFrame(recs))
    codes, dist, refs, medoids, density_audit = density(z, ts, train)
    expand(f"hdbscan_H4_{length}", codes, dist, refs)
    csv(out / "density.csv", pd.DataFrame(medoids))
    candidates = []
    locations = []
    for side in [-1, 1]:
        df, trace, loc = fit_shape(root, g, raw, length, side)
        frames.append(df)
        candidates.append(trace)
        locations.append(loc)
    csv(out / "candidates.csv", pd.concat(candidates))
    table(out / "locations.parquet", pd.concat(locations, ignore_index=True))
    table(out / "assign.parquet", pd.concat(frames, ignore_index=True))
    known = counts > 0
    save(
        out / "diagnostic.json",
        dict(
            length=length,
            band=WIDTH,
            library=int(train.sum()),
            valid=len(ts),
            n_scanned=counts.sum(),
            pruned=pruned,
            unavailable=len(t) - len(ts),
            constant=constants,
            profile_matches=int(known.sum()),
            no_prior=int((~known).sum()),
            anchor_until=int(ts[train].max()),
            neighbors_identical=int((eu[1][known] == dtw[1][known]).sum()),
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            seconds=perf_counter() - start,
            **audit,
            **density_audit,
        ),
    )


def task(args):
    run, length = args
    root = A / run
    out = root / "classic" / str(length)
    with Campaign(out) as c:
        inputs = [
            *SOURCES,
            root / "grid.parquet",
            root / "events/labels.parquet",
            *[root / "scales" / s for s in AUX],
        ]
        c.stage(
            "extract",
            lambda: process(root, out, length),
            inputs=inputs,
            outputs=[out / k for k in OUTPUTS],
            params={"length": length, "profile": PROFILE},
        )
    print(run, length, "ok", flush=True)


def collect(out, reference):
    def load(fname, read_fn=pd.read_parquet):
        return pd.concat(
            [read_fn(out / str(n) / fname).assign(length=n) for n in LENGTHS], ignore_index=True
        )

    assignments = load("assign.parquet").drop(columns="length")
    g = pd.read_parquet(out.parent / "grid.parquet", columns=["t", "part", "eligible"])
    assert len(assignments) == 30 * len(g) and not assignments.duplicated(["t", "method"]).any()
    assert not (assignments.ref_t >= CAL).any()
    if reference is not None:
        ref = pd.read_parquet(reference, filters=[("t", "<", TEST)])
        pd.testing.assert_frame_equal(
            assignments[assignments.t < TEST].reset_index(drop=True), ref, check_exact=True
        )
    z = assignments.merge(g, on="t", validate="m:1")
    z = z.assign(
        valid=z.family >= 0,
        noise=z.family == -1,
        missing=z.family == -2,
        usable=z.eligible & (z.family >= 0),
    )
    csv(
        out / "coverage.csv",
        z.groupby(["method", "part"], as_index=False).agg(
            n=("t", "size"),
            valid=("valid", "sum"),
            noise=("noise", "sum"),
            missing=("missing", "sum"),
            usable=("usable", "sum"),
        ),
    )
    trace = load("candidates.csv", pd.read_csv)
    best = trace[trace.selected].sort_values("p_max_internal", kind="stable")
    adjusted = best.p_max_internal.to_numpy() * np.arange(len(best), 0, -1)
    trace.loc[best.index, "p_holm_internal"] = np.minimum(1, np.maximum.accumulate(adjusted))
    csv(out / "candidates.csv", trace)
    csv(out / "diagnostics.csv", pd.DataFrame([read(out / str(n) / "diagnostic.json") for n in LENGTHS]))
    table(out / "locations.parquet", load("locations.parquet"))
    table(out / "assign.parquet", assignments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=[PROFILE])
    parser.add_argument("--workers", type=int, default=min(12, len(os.sched_getaffinity(0))))
    args = parser.parse_args()
    authorize(args.profile)
    if not 1 <= args.workers <= min(12, len(os.sched_getaffinity(0))):
        raise ValueError("Quota")
    first = A / "main/classic"
    with Campaign(first / "control") as c:
        c.stage(
            "benchmark",
            lambda: benchmark(first.parent, first / "benchmark.json", args.workers),
            inputs=[*SOURCES, first.parent / "scales/H4.npy"],
            outputs=[first / "benchmark.json"],
            params={"workers": args.workers},
        )
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
            list(pool.map(task, [(run, n) for n in LENGTHS for run in RUNS]))
        for run in RUNS:
            out = A / run / "classic"
            ref = first / "assign.parquet" if run == "wide" else None
            c.stage(
                "publish-" + run,
                lambda: collect(out, ref),
                inputs=[
                    *SOURCES,
                    out.parent / "grid.parquet",
                    *[out / str(n) / s for n in LENGTHS for s in OUTPUTS],
                    *([ref] if ref else []),
                ],
                outputs=[
                    out / s
                    for s in [
                        "coverage.csv",
                        "candidates.csv",
                        "diagnostics.csv",
                        "locations.parquet",
                        "assign.parquet",
                    ]
                ],
            )


if __name__ == "__main__":
    main()
