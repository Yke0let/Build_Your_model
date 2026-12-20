"""Grille M1 secondaire, unités statistiques par premier dépassement et anticipation H4."""

import numpy as np
import pandas as pd

from vol25.core import atomic, table
from vol25.hpc import parallel_map
from vol25.v2.passage import groups

from .events_labels import H, compare_reference, csv, market, scan

OUTPUTS = (
    "m1_up.parquet",
    "m1_down.parquet",
    "episodes.parquet",
    "periods.csv",
    "anticipation.csv",
    "h4_periods.parquet",
    "minute_checks.csv",
)


def episodes(frame, side):
    """Fermeture transitive des intervalles de succès, sans fusion des simples adjacences."""
    rows = []
    for target in ("y", "race"):
        starts = frame.fill_t.to_numpy()
        ends = frame[target + "_end"].to_numpy()
        for scope in ("known", "full"):
            hit = (frame[target] == 1).to_numpy()
            if scope == "full":
                hit = hit & frame.complete.to_numpy()
            episode = groups(starts, ends, hit)
            frame[f"{target}_{scope}"] = episode
            ids, idx, count = np.unique(episode[hit], return_index=True, return_counts=True)
            rows.append(
                pd.DataFrame(
                    {
                        "episode": ids,
                        "last": np.maximum.reduceat(ends[hit], idx),
                        "windows": count,
                        "side": side,
                        "target": target,
                        "scope": scope,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def merged_episodes(ep):
    blocks = []
    for _, x in ep.groupby(["target", "scope"]):
        x = x.sort_values(["episode", "side"]).copy()
        x["cluster"] = groups(x.episode.to_numpy(), x["last"].to_numpy(), np.ones(len(x), bool))
        blocks.append(x)
    return pd.concat(blocks, ignore_index=True)


def anticipation(f, m, side):
    """Décisions M1 décalées de 1 à 239 minutes par rapport à la clôture H4 suivante."""
    t = f.t.to_numpy()
    lead = (-t // 60) % 240
    i = np.flatnonzero((lead > 0) & (np.arange(len(t)) + lead < len(t)))
    j = i + lead[i]
    seg = f.segment.to_numpy()
    full = m.complete.to_numpy()
    ok = (seg[i] == seg[j]) & full[i] & full[j]
    i, j = i[ok], j[ok]
    year = pd.to_datetime(t[i], unit="s", utc=True).year
    data = pd.DataFrame(
        {
            "year": year,
            "lead_max": np.select(
                [lead[i] <= 15, lead[i] <= 60, lead[i] <= 120], [15, 60, 120], default=239
            ),
        }
    )
    shapes = []
    for target in ("y", "race"):
        a = m[target].to_numpy()
        valid = (a[i] != 3) & (a[j] != 3)
        start, final = a[i] == 1, a[j] == 1
        ids = m[target + "_full"].to_numpy()
        subset = data.assign(
            m1=start,
            h4=final,
            m1_only=start & ~final,
            h4_only=final & ~start,
            episode=np.where(start, ids[i], np.nan),
        )
        view = (
            subset[valid]
            .groupby(["year", "lead_max"], as_index=False)
            .agg(
                n=("m1", "size"),
                m1=("m1", "sum"),
                h4=("h4", "sum"),
                m1_only=("m1_only", "sum"),
                h4_only=("h4_only", "sum"),
                episodes=("episode", "nunique"),
            )
        )
        shapes.append(view.assign(side=side, target=target))
    return pd.concat(shapes, ignore_index=True)


def job(args):
    root, side = args
    out = root / "events"
    f, p, stops = market(root)
    m = scan(f.t.to_numpy(), p, stops, np.arange(len(f)), side, all_horizons=False)
    h4 = pd.read_parquet(out / "labels.parquet", filters=[("side", "=", side)]).reset_index(drop=True)
    pd.testing.assert_frame_equal(m.iloc[h4.i].reset_index(drop=True), h4[m.columns])
    oracle = compare_reference(m.iloc[::617], p, stops, horizons=(H,))
    ep = episodes(m, side)
    links = ["t", "side", "y_known", "y_full", "race_known", "race_full"]
    h4 = m.loc[h4.i, links].reset_index(drop=True)
    comparison = anticipation(f, m, side)
    checks = {
        "side": side,
        "minutes": len(m),
        "complete": m.complete.sum(),
        "known_y": (m.y == 1).sum(),
        "known_race": (m.race == 1).sum(),
        "oracle": oracle,
        "h4": len(h4),
        "mismatch": 0,
    }
    path = out / ("m1_up.parquet" if side == 1 else "m1_down.parquet")
    atomic(path, lambda tmp: m.to_parquet(tmp, index=False, compression="zstd", row_group_size=100000))
    return ep, comparison, h4, checks


def minute(root):
    out = root / "events"
    batches = parallel_map(job, [(root, d) for d in (-1, 1)], workers=2)
    ep, comp, link, checks = zip(*batches, strict=True)
    z = merged_episodes(pd.concat(ep, ignore_index=True))
    table(out / "episodes.parquet", z)
    period = z.groupby(["target", "scope", "cluster"], as_index=False).agg(
        last=("last", "max"),
        windows=("windows", "sum"),
        episodes=("episode", "size"),
        sides=("side", "nunique"),
    )
    t = pd.concat(link, ignore_index=True)
    for (target, scope), g in z.groupby(["target", "scope"]):
        key = target + "_" + scope
        m = g.set_index(["side", "episode"]).cluster
        t[key + "_cluster"] = (
            m.reindex(pd.MultiIndex.from_arrays([t.side, t[key]])).fillna(-1).to_numpy(np.int64)
        )
        if ((t[key] < 0) != (t[key + "_cluster"] < 0)).any():
            raise AssertionError("Épisode M1 absent pour une H4")
    csv(out / "periods.csv", period)
    table(out / "h4_periods.parquet", t)
    csv(out / "anticipation.csv", pd.concat(comp, ignore_index=True))
    csv(out / "minute_checks.csv", pd.DataFrame(checks))
