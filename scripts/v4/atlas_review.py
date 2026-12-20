"""Relecture du lot 1 indépendant de scales et de source, par recomposition des M1."""

import numpy as np
import pandas as pd

from vol25.v4.paths import RESERVED, RUNS, V3, A, read, save


def quarantine(r):
    q = read(A / "quarantine.json")
    source = pd.read_parquet(V3 / "stats/episodes.parquet").sort_values("episode")
    output = []
    for block in [*q["boundaries"], q[r]]:
        a, b = block["calendar"]
        direct = source[(source.episode <= b) & (source["last"] >= a)]
        assert sorted(direct.episode.tolist()) == sorted(block["direct"])
        while True:
            same = source[(source.episode <= b) & (source["last"] >= a)]
            x, y = min(a, same.episode.min()), max(b, same["last"].max())
            if a == x and b == y:
                break
            a, b = x, y
        assert [a, b] == block["blocked"]
        assert sorted(same.episode.tolist()) == sorted(x["episode"] for x in block["connected"])
        output.append([a, b])
    return output


def check(r):
    root = A / r
    blocked = quarantine(r)
    t = pd.read_parquet(root / "m1.parquet", columns=["t"]).t.to_numpy()
    assert np.all(np.diff(t) > 0) and np.all(t < RESERVED)
    for a, b in blocked:
        assert ((t < a) | (t > b)).all()
    m = pd.read_parquet(root / "m1.parquet", columns=["o", "h", "l", "c", "segment"])
    p = m[["o", "h", "l", "c"]].to_numpy()
    segments = m.segment.to_numpy()
    np.testing.assert_array_equal(np.diff(segments) != 0, np.diff(t) > 60)
    g = pd.read_parquet(root / "grid.parquet")
    np.testing.assert_array_equal(t[t % 14400 == 0], g.t)
    np.testing.assert_array_equal(t[g.i], g.t)
    count = 0
    for q in g[g.eligible].itertuples():
        assert t[q.i - 10080] == q.t - 604800
        z = np.log(p[q.i - 10080 : q.i + 1, 3])
        np.testing.assert_allclose(
            [q.vol7, q.vol24, q.trend24],
            [
                np.sqrt(np.sum(np.diff(z) ** 2)),
                np.sqrt(np.sum(np.diff(z[-1441:]) ** 2)),
                z[-1] - z[-1441],
            ],
            atol=1e-12,
        )
        count += 1
    folder = root / "scales"

    def get(name):
        return np.load(folder / (name + ".npy"), mmap_mode="r", allow_pickle=False)

    mask, begin, end = get("mask"), get("start"), get("end")
    partial = get("partial_ohlc")
    part_start = get("partial_start")
    params = read(folder / "contract.json")
    sample_count, full_count, part_count = 0, 0, 0
    starts = np.flatnonzero(np.r_[True, np.diff(t) != 60])
    by_segment = t[starts] - 60
    for j, u in enumerate(params["units"]):
        bars = get("bars_" + u)
        begin_t, right = bars[:, 0], bars[:, 1]
        left_idx = np.searchsorted(t, begin_t, side="right")
        right_idx = np.searchsorted(t, right)
        assert np.all(t[left_idx] == begin_t + 60) and np.all(t[right_idx] == right)
        assert np.all(segments[left_idx] == segments[right_idx])
        assert np.array_equal(p[left_idx, 0], bars[:, 2]) and np.array_equal(p[right_idx, 3], bars[:, 5])
        if u == "W1":
            assert (pd.to_datetime(begin_t, unit="s", utc=True).day_of_week == 6).all()
            assert np.all((right - begin_t) == 7 * 86400)
        elif u == "MN":
            d = pd.to_datetime(begin_t, unit="s", utc=True)
            assert (d.day == 1).all() and (
                d + pd.offsets.MonthBegin(1) == pd.to_datetime(right, unit="s", utc=True)
            ).all()
        else:
            step = int(u[1:]) * {"M": 60, "H": 3600, "D": 86400}[u[0]]
            assert np.all(begin_t % step == 0) & np.all(right - begin_t == step)
        for v in np.unique(np.linspace(0, len(bars) - 1, 100, dtype=int)):
            b = p[left_idx[v] : right_idx[v] + 1]
            assert b[:, 1].max() == bars[v, 3] and b[:, 2].min() == bars[v, 4]
            sample_count += 1
        full_count += len(bars)
        last = np.searchsorted(right, g.t, side="right") - 1
        nonempty = (last >= 0) & (right[last] > by_segment[g.segment])
        assert np.array_equal(np.where(nonempty, right[last], 0), end[:, j])
        for k, n in enumerate(params["depths"]):
            ii = last - n + 1
            valid = (ii >= 0) & (np.take(begin_t, np.maximum(0, ii)) >= by_segment[g.segment])
            np.testing.assert_array_equal(valid, mask[:, j, k])
            np.testing.assert_array_equal(
                np.where(valid, np.take(begin_t, np.maximum(0, ii)), 0), begin[:, j, k]
            )
        for i in np.flatnonzero(part_start[:, j] > 0):
            first = np.searchsorted(t, part_start[i, j], side="right")
            stop = g.i.iat[i]
            assert t[first] == part_start[i, j] + 60 and segments[first] == segments[stop]
            a = p[first : stop + 1]
            assert tuple(partial[i, j]) == (a[0, 0], a[:, 1].max(), a[:, 2].min(), a[-1, 3])
            part_count += 1
    return {
        "run": r,
        "blocked": blocked,
        "m1": len(t),
        "h4": len(g),
        "eligible": count,
        "full_open_close": full_count,
        "high_low_sample": sample_count,
        "partial_all": part_count,
        "mask_checks": int(np.prod(mask.shape)),
    }


if __name__ == "__main__":
    save(A / "atlas/review1.json", [check(r) for r in RUNS])
