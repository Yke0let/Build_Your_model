"""Recherche exacte en arbre des premiers contacts et des excursions par décision."""

from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from vol25.core import table
from vol25.hpc import parallel_map

from .passage import groups, plan, prices

INF = 1 << 50


@njit(cache=True)
def tree(o, h, l, c):
    n = len(h)
    m = 1
    while m < n:
        m *= 2
    a = np.empty((2 * m, 4), np.int64)
    for i in range(m):
        if i < n:
            a[m + i, 0] = h[i]
            a[m + i, 1] = l[i]
            a[m + i, 2] = h[i] - l[i]
            a[m + i, 3] = max(o[i] - l[i], h[i] - c[i])
        else:
            a[m + i, 0] = -INF
            a[m + i, 1] = INF
            a[m + i, 2] = 0
            a[m + i, 3] = 0
    for i in range(m - 1, 0, -1):
        j = 2 * i
        a[i, 0] = max(a[j, 0], a[j + 1, 0])
        a[i, 1] = min(a[j, 1], a[j + 1, 1])
        for k in (2, 3):
            a[i, k] = max(a[j, k], a[j + 1, k], a[j, 0] - a[j + 1, 1])
    return a


@njit(cache=True, inline="always")
def test_node(a, i, mode, level, best):
    if mode == 0:
        return a[i, 0] > level
    if mode == 1:
        return a[i, 1] <= level
    return max(a[i, mode], best - a[i, 1]) >= level


@njit(cache=True)
def contact(a, start, stop, mode, level, entry):
    m = len(a) // 2
    p = m + start
    best = entry
    while True:
        while p % 2 == 0:
            p //= 2
        if test_node(a, p, mode, level, best):
            while p < m:
                p *= 2
                if not test_node(a, p, mode, level, best):
                    best = max(best, a[p, 0])
                    p += 1
            return min(p - m, stop)
        best = max(best, a[p, 0])
        p += 1
        if (p & -p) == p:
            return stop


@njit(cache=True)
def excursion(a, start, stop, entry):
    m = len(a) // 2
    x = m + start
    y = m + stop
    hi = entry
    lo = entry
    dd = 0
    right_low = INF
    while x < y:
        if x % 2:
            dd = max(dd, hi - a[x, 1], a[x, 2])
            hi = max(hi, a[x, 0])
            lo = min(lo, a[x, 1])
            x += 1
        if y % 2:
            y -= 1
            dd = max(dd, a[y, 0] - right_low, a[y, 2])
            right_low = min(right_low, a[y, 1])
            lo = min(lo, a[y, 1])
        x //= 2
        y //= 2
    dd = max(dd, hi - right_low)
    x = m + start
    y = m + stop
    while x < y:
        if x % 2:
            hi = max(hi, a[x, 0])
            x += 1
        if y % 2:
            y -= 1
            hi = max(hi, a[y, 0])
        x //= 2
        y //= 2
    return hi - entry, entry - lo, dd


@njit(cache=True)
def scan(t, o, h, l, c, target, adverse, trailing, primary, longest):
    n = len(t)
    a = tree(o, h, l, c)
    result = np.zeros((n, 12), np.int64)
    end = n
    for j in range(n - 1, 1, -1):
        if j < n - 1 and t[j + 1] - t[j] != 60:
            end = j + 1
        if t[j] - t[j - 2] != 120:
            continue
        px = o[j]
        stop = min(end, j + longest)
        good = contact(a, j, stop, 0, px + target, px)
        bad = contact(a, j, stop, 1, px - adverse, px)
        possible = contact(a, j, stop, 2, trailing, px)
        certain = contact(a, j, stop, 3, trailing, px)
        r = result[j - 2]
        r[0] = stop - j
        for k, pos in enumerate((good, bad, possible, certain)):
            if pos < stop:
                r[k + 1] = pos - j + 1
        if good == bad and good < stop:
            if o[good] - px > target:
                r[5] = 1
            elif px - o[good] >= adverse:
                r[5] = 2
        limit = min(j + primary, stop)
        resolution = min(good + 1, bad + 1, limit)
        r[6], r[7], r[8] = excursion(a, j, resolution, px)
        r[9] = excursion(a, j, min(bad + 1, limit), px)[0]
        r[10] = excursion(a, j, limit, px)[0]
        if good < stop and (good == possible or good == certain):
            prev = px if j == good else px + excursion(a, j, good, px)[0]
            if o[good] - px > target:
                r[11] = 1
            elif prev - o[good] >= trailing:
                r[11] = 2
            elif max(prev, px + target) - l[good] < trailing:
                r[11] = 1
    return result


def outcome(n, hit, stop, priority, horizon):
    good = np.where(hit > 0, hit, INF)
    bad = np.where(stop > 0, stop, INF)
    contact = np.minimum(good, bad)
    duration = np.minimum(np.minimum(n, horizon), contact)
    code = np.where(n >= horizon, 0, -1)
    mode = np.where(good < bad, 1, np.where(good > bad, 2, np.where(priority > 0, priority, 3)))
    code = np.where(contact <= np.minimum(horizon, n), mode, code)
    return duration.astype(np.int32), code.astype(np.int8)


def label(bars, d, config=None):
    if d not in (-1, 1):
        raise ValueError("Sens invalide")
    cfg = config or plan()
    t, (o, h, l, c) = prices(bars)
    if d < 0:
        o, h, l, c = -o, -l, -h, -c
    primary = cfg["horizon"]
    longest = max(cfg["horizons"])
    r = scan(
        t, o, h, l, c, *[cfg[k] * 100 for k in ("threshold", "adverse", "trailing")], primary, longest
    )
    n, hit, bad, pos, sure, priority = r.T[:6]
    fill = np.where(n > 0, t + 120, -1)
    q = {
        "decision_time": t + 60,
        "fill_time": fill,
        "fill_price": np.where(n > 0, np.roll(d * o, -2) / 100, np.nan),
        "observed": n.astype("int32"),
        "first_target": hit.astype("int32"),
        "first_adverse": bad.astype("int32"),
        "first_trail_possible": pos.astype("int32"),
        "first_trail_certain": sure.astype("int32"),
        "priority": priority.astype("int8"),
    }
    for horizon, suffix in [(primary, ""), (longest, "28")]:
        duration, code = outcome(n, hit, bad, priority, horizon)
        end = np.where(n > 0, fill + duration * 60, -1)
        q["duration" + suffix] = duration
        q["status" + suffix] = code
        q["label_end" + suffix] = end
        q["episode" + suffix] = groups(fill, end, code == 1)
    q["observation_end"] = np.where(n > 0, fill + n * 60, -1)
    for j, k in enumerate(["mfe", "mae", "drawdown", "potential", "unrestricted"], 6):
        q[k] = np.where(n > 0, r[:, j] / 100, np.nan)
    q["without_stop"] = outcome(n, hit, 0, 0, primary)[1]
    q["trail_low"] = outcome(n, hit, pos, r[:, 11], primary)[1]
    # Optimistic assumption for intrabar order applies only to ties.
    q["trail_high"] = outcome(n, hit, sure, r[:, 11], primary)[1]
    return pd.DataFrame(q)


def job(pair):
    root, d = pair
    base = Path(root)
    bars = pd.read_parquet(base / "bars.parquet")
    name = "down" if d < 0 else "up"
    lab = label(bars, d)
    table(base / "labels" / f"{name}.parquet", lab)
    return name, lab.status.value_counts().to_dict()


def prepare(root):
    return parallel_map(job, [(str(root), d) for d in (-1, 1)], workers=2)
