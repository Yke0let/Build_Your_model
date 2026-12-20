"""Huit catalogues descriptifs, indépendants des dates de recherche et des prédictions."""

from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from vol25 import data
from vol25.core import RESERVED, save, table
from vol25.v2 import passage, pivots
from vol25.v3.paths import A as V3

from .events_labels import csv, market

OLD = V3 / "stats/catalogue.parquet"
INPUTS = [Path(__file__), OLD, Path(passage.__file__), Path(data.__file__)]
OUTPUTS = (
    "catalogue.parquet",
    "windows.parquet",
    "delays.parquet",
    "delays.csv",
    "movements.csv",
    "catalogue_checks.json",
    "coverage.csv",
)


def describe(f, p, stops):
    """Reprend le code V2, en réinitialisant l'ATR et l'automate à chaque coupure."""
    t = f.t.to_numpy() - 60
    starts = np.r_[0, stops[:-1]]
    _, h, l, c = p.T
    atr = np.full(len(f), np.nan)
    for a, b in zip(starts, stops, strict=True):
        bars = pd.DataFrame(p[a:b] / 100, columns=["open", "high", "low", "close"])
        bars["time"] = t[a:b]
        atr[a:b] = data.features(bars, ("H4",)).H4_atr14
    fixed = {str(v): np.full(len(f), v * 100, np.int64) for v in (4000, 8000, 16000)}
    fixed["atr3"] = np.maximum(1, np.rint(np.nan_to_num(atr, nan=8000 / 3) * 300)).astype(np.int64)
    records = []
    number = 0
    for mode, high, low in (("hl", h, l), ("close", c, c)):
        strata = []
        for level, limits in fixed.items():
            all_legs = []
            for a, b in zip(starts, stops, strict=True):
                for i, j, d, x, y, amb, gap, last in pivots._legs(
                    t[a:b], high[a:b], low[a:b], limits[a:b]
                ):
                    all_legs.append(
                        (
                            a + i,
                            a + j,
                            d,
                            a + x,
                            a + y if y >= 0 else -1,
                            amb,
                            gap or (y < 0 and b < len(f)),
                            a + last,
                        )
                    )
            leg = pivots._frame(all_legs)
            frame = pivots._describe(leg, t, high, low, c, atr, limits, number, mode, level)
            number += len(frame)
            frame["segment"] = f.segment.to_numpy()[frame.a]
            frame["part"] = f.part.to_numpy()[frame.a]
            frame["first_of_segment"] = ~frame.segment.duplicated()
            frame["gap_start"] = frame.first_of_segment & (frame.segment != f.segment.iloc[0])
            for key in ("b", "confirmed_at", "last"):
                np.testing.assert_array_equal(f.segment.to_numpy()[frame[key]], frame.segment)
            strata.append(frame)
        for child, parent in pairwise(strata[:3]):
            pivots._parent(child, parent)
        records.extend(strata)
    z = pd.concat(records, ignore_index=True)
    z["previous"] = z.groupby(["mode", "level", "segment"]).movement_id.shift().fillna(-1).astype(int)
    by_id = z.set_index("movement_id")
    z["parent_side"] = z.parent_id.map(by_id.side)
    z["parent_large"] = z.parent_id.map(by_id.large)
    z["relation"] = np.select(
        [z.parent_id < 0, z.side != z.parent_side, z.previous.map(by_id.parent_id) == z.parent_id],
        ["racine", "correction", "reprise"],
        default="impulsion",
    )
    z["latency"] = (z.confirm_time - z.start_time) // 60
    z["duration_to_cross"] = (z.cross_time - z.confirm_time).where(z.large) / 60
    z["size"] = np.select(
        [z.large, z.amplitude == 16000, z.amplitude >= 12000],
        ["large", "egalite", "proche"],
        default="petit",
    )
    z["period"] = -1
    for _, rows in z[z.large].groupby(["mode", "level"]):
        frame = rows.sort_values("start_time")
        z.loc[frame.index, "period"] = passage.groups(
            frame.start_time.to_numpy(), frame.end_time.to_numpy(), np.ones(len(frame), bool)
        )
    if ((z.observed_to >= RESERVED) | (z.large != (z.cross_time >= 0))).any():
        raise AssertionError("Catalogue incohérent")
    return z


def compare(z, f, stops):
    """Vérifie la parité V3 sur les segments naturels inchangés avant la première coupure."""
    start = int(f.t.iloc[0] - 60)
    limit = int(f.t.iloc[stops[0] - 1])
    for stop in stops[:-1]:
        if f.part.iloc[stop - 1] != f.part.iloc[0]:
            break
        limit = int(f.t.iloc[stop - 1])
    keys = ["mode", "level", "start_time", "end_time", "confirm_time", "side", "large", "amplitude"]
    old = pd.read_parquet(
        OLD, columns=keys, filters=[("start_time", ">=", start), ("observed_to", "<", limit)]
    )
    new = z[(z.start_time >= start) & (z.observed_to < limit)]
    matched = old.merge(new[keys], on=keys, validate="one_to_one")
    if not len(old) == len(new) == len(matched) or old.empty:
        raise AssertionError(("Parité V3", len(old), len(new), len(matched)))
    return {
        "start": start,
        "limit_exclusive": limit,
        "v3_legs": len(old),
        "matched": len(matched),
        "all": len(z),
        "large": int(z.large.sum()),
    }


def delays(t, p, large):
    """Diagnostic après chacun des deux repères, même latence minimale d'une minute."""
    o, h, l, c = p.T
    records = []
    for mode, high, low in (("hl", h, l), ("close", c, c)):
        sample = large[large["mode"] == mode]
        for delay in pivots.DELAYS:
            rows = pivots._diagnose(t, o, high, low, sample, delay, "pivot_close_strict")
            records.extend(rows)
            shifted = sample.assign(confirm_time=sample.confirm_time + (delay - 1) * 60)
            records.extend(pivots._diagnose(t, o, high, low, shifted, delay, "confirmed"))
    frame, _ = pivots._summarize_delays(records)
    frame = frame.merge(
        large[["movement_id", "mode", "level", "part", "period"]],
        on="movement_id",
        validate="many_to_one",
    )
    keys = ["mode", "level", "source", "delay"]
    summary = []
    for group in [keys, [*keys, "side"], [*keys, "side", "year"]]:
        summary.append(
            frame.groupby(group, as_index=False).agg(
                n=("movement_id", "size"),
                enough=("enough", "sum"),
                late=("late", "sum"),
                missed=("missed", "sum"),
                unobservable=("unobservable", "sum"),
                before_stop_14d=("before_stop_14d", "sum"),
                median_remaining=("remaining", "median"),
            )
        )
    return frame, pd.concat(summary, ignore_index=True).fillna({"year": 0, "side": 0})


def windows(grid, labels, large):
    """Toutes les H4 avec ouverture réalisable entre pivot initial et extrême final inclus."""
    samples = {}
    for d in (-1, 1):
        x = (
            grid[["t", "segment", "eligible"]]
            .merge(labels[labels.side == d], on="t", validate="one_to_one")
            .sort_values("t")
        )
        samples[d] = x.reset_index(drop=True), x.t.to_numpy()
    rows = []
    for r in large.itertuples(index=False):
        x, t = samples[r.side]
        # Une H4 de départ à l'heure de l'ouverture du pivot n'en connaît aucun prix.
        a, b = t.searchsorted([r.start_time, r.end_time])
        for j in range(a, b):
            rows.append(
                (
                    r.movement_id,
                    j,
                    r.side,
                    r.confirm_time,
                    r.end_time,
                    r.segment,
                    round(r.end_price * 100),
                )
            )
    links = pd.DataFrame(
        rows,
        columns=["movement_id", "j", "side", "confirm_time", "end_time", "event_segment", "end_cents"],
    )
    merged = []
    for d, (x, _) in samples.items():
        merged.append(
            links[links.side == d].merge(
                x.drop(columns="side"), left_on="j", right_index=True, validate="many_to_one"
            )
        )
    w = pd.concat(merged, ignore_index=True)
    w = w[(w.fill_t != -1) & (w.event_segment == w.segment)].copy()
    w["remaining"] = (w.end_cents - w.entry_cents) * w.side / 100
    # Le sens est celui du catalogue. Les issues H4 restent fondées sur les extrêmes M1.
    w["timely"] = (w.y == 1) & (w.y_end <= w.end_time + 60)
    w["before_adverse"] = w.timely & (w.race == 1)
    w["phase"] = np.select(
        [w.t < w.confirm_time, w.t < w.confirm_time + 14400],
        ["avant_confirmation", "confirmation"],
        default="tardif",
    )
    return w[
        [
            "movement_id",
            "t",
            "i",
            "side",
            "segment",
            "eligible",
            "complete",
            "fill_t",
            "entry",
            "remaining",
            "timely",
            "before_adverse",
            "phase",
            "y",
            "race",
            "hit",
            "bad",
        ]
    ]


def coverage(large, w):
    out = large[
        [
            "movement_id",
            "mode",
            "level",
            "year",
            "side",
            "part",
            "start_time",
            "end_time",
            "confirm_time",
            "period",
            "relation",
            "amplitude",
            "duration",
            "latency",
        ]
    ].copy()
    for prefix, frame in [("all", w), ("eligible", w[w.eligible & w.complete])]:
        valid = frame[frame.timely]
        counts = frame.groupby("movement_id").size()
        out[prefix + "_decisions"] = out.movement_id.map(counts).fillna(0).astype(int)
        for label, sub in [
            ("first", valid),
            ("prior", valid[valid.phase == "avant_confirmation"]),
            ("early", valid[valid.phase == "confirmation"]),
            ("late", valid[valid.phase == "tardif"]),
            ("ordered", valid[valid.before_adverse]),
        ]:
            dates = sub.groupby("movement_id").t.min()
            out[prefix + "_" + label] = out.movement_id.map(dates).fillna(-1).astype(np.int64)
    return out


def catalogue(root):
    out = root / "events"
    f, p, stops = market(root)
    z = describe(f, p, stops)
    save(out / "catalogue_checks.json", compare(z, f, stops))
    large = z[z.large]
    ages, summary = delays(f.t.to_numpy() - 60, p, large)
    table(out / "delays.parquet", ages)
    csv(out / "delays.csv", summary)
    grid = pd.read_parquet(root / "grid.parquet")
    lab = pd.read_parquet(out / "labels.parquet")
    w = windows(grid, lab, large)
    csv(out / "coverage.csv", coverage(large, w))
    csv(out / "movements.csv", pivots._counts(z))
    table(out / "catalogue.parquet", z)
    table(out / "windows.parquet", w)
