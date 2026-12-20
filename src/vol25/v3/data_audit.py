"""Contrôle indépendant des agrégats et de la disponibilité des deux branches."""

from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from vol25.core import RESERVED, save
from vol25.data import ALL_SCALES, OHLC, _bounds
from vol25.v2.native import FIELDS, FORMING
from vol25.v2.runner import Campaign
from vol25.v2.units import exact

from .data import archive, grid, inputs
from .data_charts import render
from .data_marks import A, N, R, csv, iso, verified


@njit(cache=True, nogil=True)
def recompute(t, prices, left, right, edges, m1=False):
    """Agrégation par blocs de calendrier. Une ligne manquante invalide le suffixe."""
    n = len(t)
    complete = np.full((len(edges) - 1, 4), np.nan)
    prefix = np.zeros((n, 6), np.float32)
    seen = np.zeros(len(edges) - 1, np.int32)
    slot = 0
    first = 0
    while first < n:
        while slot < len(edges) - 1 and edges[slot] < left[first]:
            slot += 1
        if edges[slot] != left[first]:
            raise ValueError("Début de bloc hors calendrier")
        last = first
        op, hi, lo, cl = prices[first]
        while last < n and left[last] == left[first]:
            hi = max(hi, prices[last, 1])
            lo = min(lo, prices[last, 2])
            cl = prices[last, 3]
            count = last - first + 1
            if slot < len(seen):
                seen[slot] = count
            if 60 * count == t[last] + 60 - left[first]:
                if t[last] + 60 == right[first]:
                    if slot >= len(seen) or edges[slot + 1] != right[first]:
                        raise ValueError("Fin de bloc hors calendrier")
                    complete[slot, 0] = op
                    complete[slot, 1] = hi
                    complete[slot, 2] = lo
                    complete[slot, 3] = cl
                elif not m1:
                    width = hi - lo if hi != lo else 1.0
                    prefix[last, 0] = (cl - op) / width
                    prefix[last, 1] = (hi - max(cl, op)) / width
                    prefix[last, 2] = (min(cl, op) - lo) / width
                    prefix[last, 3] = np.log(cl / op) * 1000.0
                    prefix[last, 4] = 60 * count / (right[first] - left[first])
                    prefix[last, 5] = 1.0
            last += 1
        first = last
    return complete, prefix, seen


@njit(cache=True, nogil=True)
def temporal(t, edges, candles, descriptors):
    """Vérifie masque, âge, géométrie et remplissage de la branche clôturée."""
    slot = -1
    present = 0
    for i in range(len(t)):
        while slot + 2 < len(edges) and edges[slot + 2] <= t[i]:
            slot += 1
        if slot < 0 or np.isnan(candles[slot, 0]):
            for k in range(17):
                if descriptors[i, k] != 0:
                    raise ValueError("Information disponible dans un créneau absent")
            continue
        present += 1
        op, hi, lo, cl = candles[slot]
        width = hi - lo if hi != lo else 1.0
        age = (t[i] - edges[slot + 1]) / (edges[slot + 1] - edges[slot])
        if (
            descriptors[i, 15] != 1
            or descriptors[i, 16] != np.float32(age)
            or descriptors[i, 0] != np.float32((cl - op) / width)
            or descriptors[i, 1] != np.float32((hi - max(cl, op)) / width)
            or descriptors[i, 2] != np.float32((min(cl, op) - lo) / width)
        ):
            raise ValueError("Disponibilité ou contenu discordant")
    return present


def validate(bars):
    t = bars.time.to_numpy()
    grid(t + 60)
    prices = np.ascontiguousarray(bars[list(OHLC)].to_numpy(float))
    q = exact(prices)
    op, hi, lo, cl = q.T
    if (
        t.dtype.kind not in "iu"
        or t[0] < 0
        or (lo <= 0).any()
        or (np.maximum(op, cl) > hi).any()
        or (np.minimum(op, cl) < lo).any()
    ):
        raise ValueError("Prix ou horodatage invalide")
    return t, prices


def openings(m, t, prices):
    checks = []
    for mark in m.itertuples():
        for name, dec in (("ouverture", mark.pointed), ("clôture", mark.closed)):
            i = int(np.searchsorted(t, dec)) - 1
            if i < 0 or t[i] != dec - 60:
                raise ValueError("Décision hors flux")
            available = i + 2 < len(t) and t[i + 1] == dec and t[i + 2] == dec + 60
            checks.append(
                {
                    "id": mark.id,
                    "hypothesis": name,
                    "i": i,
                    "known_m1_open": int(t[i]),
                    "known_close": prices[i, 3],
                    "decision": dec,
                    "possible_send": dec,
                    "possible_fill": dec + 60 if available else None,
                    "reference_open_after": prices[i + 2, 0] if available else None,
                }
            )
    return pd.DataFrame(checks)


def audit():
    bars = pd.read_parquet(
        R / "bars.parquet", columns=["time", *OHLC], filters=[("time", "<", RESERVED - 60)]
    )
    t, prices = validate(bars)
    times = t + 60
    n = len(t)
    np.testing.assert_array_equal(times, np.load(N / "times.npy", mmap_mode="r")[:n])
    f = pd.read_parquet(A / "features.parquet")
    ix = grid(times)
    np.testing.assert_array_equal(f.i, ix)
    np.testing.assert_array_equal(f.t, times[ix])
    delta = np.diff(t) // 60 - 1
    gaps = np.flatnonzero(delta)
    csv(
        pd.DataFrame(
            {
                "start": [iso(x) for x in times[gaps]],
                "end": [iso(x) for x in t[gaps + 1]],
                "missing": delta[gaps],
            }
        ),
        "gaps.csv",
    )
    mask = np.load(N / "descriptors.npy", mmap_mode="r")[:n]
    parts = np.load(N / "partial.npy", mmap_mode="r")[:n]
    checks = []
    for j, u in enumerate(ALL_SCALES):
        edges, archived = archive(u, times[-1])
        if edges[-1] > times[-1] or np.any(edges[1:] != _bounds(edges[:-1], u)[1]):
            raise ValueError("Calendrier invalide")
        left, right = _bounds(t, u)
        candles, prefix, seen = recompute(t, prices, left, right, edges, u == "M1")
        np.testing.assert_array_equal(candles, archived)
        valid = np.isfinite(candles[:, 0])
        np.testing.assert_array_equal(valid, seen * 60 == np.diff(edges))
        present = temporal(times, edges, candles, mask[:, j * len(FIELDS) : (j + 1) * len(FIELDS)])
        if u != "M1":
            actual = parts[:, (j - 1) * len(FORMING) : j * len(FORMING)]
            np.testing.assert_array_equal(prefix, actual)
        if u == "H4":
            decision = np.isin(edges[1:], times[ix])
            np.testing.assert_array_equal(valid[decision], f.H4_mask.astype(bool))
            np.testing.assert_array_equal(
                candles[valid], f.loc[f.H4_mask.astype(bool), ["H4_" + k for k in OHLC]].to_numpy()
            )
            csv(
                pd.DataFrame(
                    {
                        "open_time": edges[:-1],
                        "t": edges[1:],
                        "m1": seen,
                        "valid": valid,
                        "decision": decision,
                    }
                ),
                "h4_coverage.csv",
            )
        checks.append(
            {
                "unit": u,
                "slots": len(seen),
                "complete": valid.sum(),
                "incomplete": (~valid).sum(),
                "empty": (seen == 0).sum(),
                "m1_observations": n,
                "closed_at_m1": present,
                "partial_at_m1": int(prefix[:, 5].sum()),
                "ohlc_diff": 0,
                "prefix_diff": 0,
                "time_diff": 0,
            }
        )
        print(u, checks[-1]["complete"], "validées", flush=True)
    csv(pd.DataFrame(checks), "coverage.csv")
    csv(openings(pd.read_csv(A / "marks.csv"), t, prices), "openings.csv")
    save(
        A / "availability.json",
        {
            "m1": n,
            "start_utc": iso(t[0]),
            "last_availability_utc": iso(times[-1]),
            "duplicates": 0,
            "offgrid": 0,
            "missing": delta.sum(),
            "gaps": len(gaps),
            "max_gap": delta.max(),
            "h4_decisions": len(f),
            "h4_valid": int(f.H4_mask.sum()),
            "TF": len(checks),
            "shadowed_since_utc": iso(RESERVED),
            "tick_data": False,
        },
    )


def main():
    with Campaign(A) as c:
        c.stage(
            "availability",
            audit,
            inputs=[
                Path(__file__),
                Path(__file__).with_name("data.py"),
                Path(__file__).with_name("data_marks.py"),
                A / "features.parquet",
                A / "marks.csv",
            ],
            outputs=[
                A / k
                for k in (
                    "coverage.csv",
                    "gaps.csv",
                    "h4_coverage.csv",
                    "openings.csv",
                    "availability.json",
                )
            ],
            params=verified([R / "bars.parquet", *inputs()]),
        )

        c.stage(
            "illustrations",
            render,
            inputs=[
                Path(__file__).with_name("data_charts.py"),
                Path(__file__).with_name("data_marks.py"),
                A / "rulers.csv",
                A / "marks.csv",
            ],
            outputs=[A / "movements.svg"],
            params=verified([N / "H4_edges.npy", N / "H4_ohlc.npy"]),
        )


if __name__ == "__main__":
    main()
