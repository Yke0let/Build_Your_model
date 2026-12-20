"""Revue indépendante du lot 2. Aucune importation du projet ni écriture de résultats."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

A = Path("artifacts/v4_motifs")
H = 20160
LIMITS = (240, 720, 1440, 4320, 10080, 20160, 40320)
EQ = np.testing.assert_array_equal


@njit
def first_contact(segment, opening, magnitude, threshold):
    """Pile décroissante des records du suffixe. Cherche le contact depuis l'ouverture j."""
    n = len(segment)
    stack = np.empty(n, np.int64)
    hits = np.zeros(n, np.int32)
    top = 0
    for j in range(n - 1, -1, -1):
        if j == n - 1 or segment[j] != segment[j + 1]:
            top = 0
        while top and magnitude[stack[top - 1]] <= magnitude[j]:
            top -= 1
        stack[top] = j
        top += 1
        if j < 2 or segment[j - 2] != segment[j]:
            continue
        a, b = 0, top
        target = opening[j] + threshold
        while a < b:
            mid = (a + b) // 2
            if magnitude[stack[mid]] >= target:
                a = mid + 1
            else:
                b = mid
        if a and stack[a - 1] - j < 40320:
            hits[j - 2] = stack[a - 1] - j + 1
    return hits


@njit
def swings(high, low, segment):
    """Retournements de 8 000. Les indices sont (départ, sommet, confirmation, sens)."""
    ans = []
    direction = 0
    high_id = low_id = start = confirm = extreme = 0
    for i in range(len(segment) + 1):
        if i == len(segment) or (i and segment[i] != segment[i - 1]):
            if direction:
                ans.append((start, extreme, confirm, direction))
            if i == len(segment):
                break
            direction = 0
            high_id = low_id = i
        if not direction:
            if high[i] > high[high_id]:
                high_id = i
            if low[i] < low[low_id]:
                low_id = i
            if high_id != low_id and high[high_id] - low[low_id] >= 800000:
                start = min(low_id, high_id)
                extreme = max(low_id, high_id)
                confirm = i
                direction = 1 if extreme == high_id else -1
            continue
        if direction == 1:
            if high[i] > high[extreme]:
                extreme = i
            elif low[i] <= high[extreme] - 800000:
                ans.append((start, extreme, confirm, 1))
                start, extreme, confirm, direction = extreme, i, i, -1
        elif low[i] < low[extreme]:
            extreme = i
        elif high[i] >= low[extreme] + 800000:
            ans.append((start, extreme, confirm, -1))
            start, extreme, confirm, direction = extreme, i, i, 1
    return ans


@njit
def union(left, right):
    """Fusion stricte sans appeler la logique de production."""
    out = []
    a, b, count = left[0], right[0], 1
    for j in range(1, len(left)):
        if left[j] >= b:
            out.append((a, b, count))
            a = left[j]
            count = 0
        b = max(b, right[j])
        count += 1
    out.append((a, b, count))
    return np.asarray(out)


def catalogue(folder, t, seg, o, h, l, c):
    cat = pd.read_parquet(folder / "catalogue.parquet")
    s = cat.query('mode=="hl" & level=="8000"')
    trial = np.asarray(swings(h, l, seg))
    EQ(trial, s[["a", "b", "confirmed_at", "side"]].to_numpy())
    a, b, d = cat.a.to_numpy(), cat.b.to_numpy(), cat.side.to_numpy()
    EQ(seg[a], seg[b])
    EQ(seg[a], seg[cat.confirmed_at.to_numpy()])
    EQ(seg[a], seg[cat["last"].to_numpy()])
    large = (
        np.where(cat["mode"] == "hl", np.where(d == 1, h[b] - l[a], h[a] - l[b]), (c[b] - c[a]) * d)
        > 1600000
    )
    EQ(large, cat.large)
    EQ(cat.confirm_time, t[cat.confirmed_at.to_numpy()])
    EQ(cat.start_time, t[a] - 60)
    EQ(cat.end_time, t[b] - 60)
    delay = pd.read_parquet(folder / "delays.parquet")
    ref = delay.merge(
        cat[["movement_id", "a", "b", "confirmed_at", "large"]], on="movement_id", validate="many_to_one"
    )
    assert ref.large.all() and len(ref) == 16 * large.sum()
    k = np.where(ref.source == "confirmed", ref.confirmed_at, ref.a)
    j = k + 1 + ref.delay.to_numpy()
    EQ(ref.entry_time, t[k] + ref.delay * 60)
    b, d = ref.b.to_numpy(), ref.side.to_numpy()
    j = np.minimum(j, len(o) - 1)
    peak = np.where(ref["mode"] == "hl", np.where(d == 1, h[b], l[b]), c[b])
    good = (ref.entry_time <= t[b] - 60) & ((peak - o[j]) * d > 1600000)
    EQ(good, ref.enough)
    ref = ref.query('level=="8000" & mode=="hl"').copy()
    ref["i"] = np.searchsorted(t, ref.entry_time - 60)
    print(
        "jambes, grandes, accessibles",
        len(cat),
        large.sum(),
        s.large.sum(),
        ref.groupby(["source", "delay"]).enough.sum().to_dict(),
        flush=True,
    )
    return ref[ref.enough]


def check_censor(folder, labels, grid):
    metrics = pd.read_csv(folder / "censor.csv")
    x = labels.merge(grid[["t", "part", "eligible"]], on="t", validate="many_to_one")
    x["year"] = pd.to_datetime(x.t, unit="s", utc=True).dt.year
    years = x.groupby(["part", "year", "side"])
    assert len(metrics) == len(years) * 2 * 2 * len(LIMITS)
    for row in metrics.itertuples(index=False):
        q = years.get_group((row.part, row.year, row.side))
        if row.scope == "eligible":
            q = q[q.eligible]
        full = q.observed >= row.minutes
        y = q[f"{row.target}_{row.minutes}"]
        win = y == 1
        unknown = (y == 3) | (y == -1)
        EQ(
            (
                len(q),
                full.sum(),
                (~full).sum(),
                (win & full).sum(),
                (win & ~full).sum(),
                (y == -1).sum(),
                (y == 3).sum(),
                (q.observed == 0).sum(),
                ((y == 2) & ~full).sum(),
            ),
            (
                row.n,
                row.full,
                row.removed,
                row.full_hits,
                row.hit_before_cut,
                row.unresolved,
                row.ambiguous,
                row.no_entry,
                row.adverse_before_cut,
            ),
        )
        np.testing.assert_allclose(
            [win.mean(), (win | unknown).mean(), win[full & ~unknown].mean(), win[~unknown].mean()],
            [row.lower, row.upper, row.full_rate, row.resolved_rate],
            rtol=1e-11,
            atol=1e-14,
        )
    print("censure", len(metrics), "cellules")
    for d, z in x.query('eligible & part=="test"').groupby("side"):
        b = z[z.complete]
        print(
            "test",
            d,
            len(z),
            len(b),
            (b.y == 1).sum(),
            (b.race == 1).sum(),
            (z[~z.complete].y == 1).sum(),
            (z.y == -1).sum(),
            flush=True,
        )


def outcomes(folder, t, seg, o, h, l, grid, ref):
    n = len(t)
    stop = np.empty(n, np.int64)
    for k in np.r_[np.flatnonzero(np.diff(seg)) + 1, n]:
        # Borne du premier segment suivant, calculée sans reprendre le scanner de production.
        start = np.searchsorted(seg, seg[k - 1])
        stop[start:k] = k
    length = np.clip(stop - np.arange(n) - 2, 0, 40320)
    entry = np.where(length, t + 60, -1)
    full = length >= H
    eq = pd.read_parquet(folder / "labels.parquet")
    ii = np.flatnonzero(t % 14400 == 0)
    EQ(ii, grid.i)
    EQ(t[ii], grid.t)
    assert len(eq) == 2 * len(ii)
    successes = {}
    for d, name in ((-1, "down"), (1, "up")):
        hit = first_contact(seg, d * o, h if d > 0 else -l, 1600001)
        bad = first_contact(seg, -d * o, h if d < 0 else -l, 800000)
        tick = pd.read_parquet(
            folder / f"m1_{name}.parquet",
            columns=[
                "t",
                "fill_t",
                "entry_cents",
                "observed",
                "complete",
                "hit",
                "bad",
                "y",
                "race",
                "y_end",
                "race_end",
            ],
        )
        for key, val in (
            ("t", t),
            ("fill_t", entry),
            ("entry_cents", np.where(length, np.roll(o, -2), 0)),
            ("observed", length),
            ("complete", full),
            ("hit", hit),
            ("bad", bad),
        ):
            EQ(val, tick[key], err_msg=key)
        hh = np.where(hit == 0, 99999, hit)
        bb = np.where(bad == 0, 99999, bad)
        tie = np.flatnonzero((hh == bb) & (hh < 99999))
        who = np.where(hh < bb, 1, 2)
        gap = d * (o[tie + hh[tie] + 1] - o[tie + 2])
        who[tie] = np.where(gap > 1600000, 1, np.where(gap <= -800000, 2, 3))
        lab = eq[eq.side == d].sort_values("t")
        for key in tick.columns:
            EQ(tick[key].to_numpy()[ii], lab[key], err_msg=key)
        for horizon in LIMITS:
            default = np.where(length[ii] < horizon, -1, 0)
            EQ(np.where(hh[ii] <= horizon, 1, default), lab[f"y_{horizon}"])
            EQ(np.where(np.minimum(hh[ii], bb[ii]) <= horizon, who[ii], default), lab[f"race_{horizon}"])
        for target, first, result in [("y", hh, 1), ("race", np.minimum(hh, bb), who)]:
            val = np.where(first <= H, result, np.where(full, 0, -1))
            end = np.where(length, entry + 60 * np.minimum(np.minimum(first, H), length), -1)
            EQ(val, tick[target], err_msg=target)
            EQ(end, tick[target + "_end"])
            for scope in ("known", "full"):
                good = val == 1
                if scope == "full":
                    good &= full
                ids = np.flatnonzero(good)
                tests = ref[(ref.side == d) & (ref.i < n)]
                tests = tests[good[tests.i] & (end[tests.i] <= t[tests.b])]
                successes[d, target, scope] = (ids, end[ids], tests)
        del tick
    check_censor(folder, eq, grid)
    periods = pd.read_csv(folder / "periods.csv")
    access = pd.read_csv(folder / "cluster_access.csv")
    for (target, scope), z in periods.groupby(["target", "scope"]):
        blocks = [successes[d, target, scope] for d in (-1, 1)]
        ix = np.concatenate([b[0] for b in blocks])
        ends = np.concatenate([b[1] for b in blocks])
        order = np.argsort(ix)
        merged = union(entry[ix[order]], ends[order])
        EQ(merged, z.sort_values("cluster")[["cluster", "last", "windows"]])
        samples = pd.concat([b[2] for b in blocks])
        cluster = merged[:, 0]
        h4 = ix[t[ix] % 14400 == 0]
        good_h4 = h4[np.isin(h4, grid.i[grid.eligible])]

        def counts(rows, cluster=cluster):
            return np.bincount(
                np.searchsorted(cluster, entry[rows], side="right") - 1, minlength=len(cluster)
            )

        block = access[(access.target == target) & (access.scope == scope)]
        result = {}
        for (src, lag), sub in block.groupby(["source", "delay"]):
            sub = sub.sort_values("cluster")
            EQ(sub.cluster, cluster)
            EQ(sub.h4_all, counts(h4))
            EQ(sub.h4_eligible, counts(good_h4))
            q = samples[(samples.source == src) & (samples.delay == lag)]
            EQ(sub.legs, counts(q.i))
            if lag == 1:
                result[src] = (sub.legs > 0).sum().item()
        print(
            target,
            scope,
            len(ix),
            len(merged),
            result,
            "H4",
            np.count_nonzero(counts(good_h4)),
            flush=True,
        )


def review(run):
    root = A / run
    print("Revue", run, flush=True)
    t, seg = pd.read_parquet(root / "m1.parquet", columns=["t", "segment"]).to_numpy().T
    assert t[-1] < 1735689600 and (np.diff(t) > 0).all() and (np.diff(seg) >= 0).all()
    assert np.all((np.diff(t) == 60) | (np.diff(seg) > 0))
    cuts = json.loads((A / "quarantine.json").read_text())
    for span in [cuts[run], *cuts["boundaries"]]:
        lo, hi = span["blocked"]
        assert np.all((t < lo) | (t > hi))
    o, h, l, c = pd.read_parquet(root / "m1.parquet", columns=list("ohlc")).to_numpy().T
    folder = root / "events"
    ref = catalogue(folder, t, seg, o, h, l, c)
    grid = pd.read_parquet(root / "grid.parquet", columns=["t", "i", "part", "eligible"])
    outcomes(folder, t, seg, o, h, l, grid, ref)


if __name__ == "__main__":
    for run in ("main", "wide"):
        review(run)
