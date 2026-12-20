"""Impulsions multirésolution et anticipation M1. Tout ce module est rétrospectif."""

from itertools import pairwise

import numpy as np
import pandas as pd

from vol25.core import save, table
from vol25.data import features
from vol25.v2 import pivots
from vol25.v2.barriers import label
from vol25.v2.passage import groups

from .paths import LIMIT, SEEDS, V22, VIDEO, A, C, R, bars, csv
from .stats_blocks import S


def catalogue(b):
    t, o, h, l, c = pivots._prices(b)
    atr = features(b, ("H4",)).H4_atr14.to_numpy()
    levels = {str(x): np.full(len(t), x * 100, dtype="i8") for x in (4000, 8000, 16000)}
    levels["atr3"] = np.maximum(1, np.rint(np.nan_to_num(atr, nan=8000 / 3) * 300)).astype("i8")
    rows = []
    number = 0
    for mode, hi, lo in (("hl", h, l), ("close", c, c)):
        strata = []
        for level, lim in levels.items():
            x = pivots._frame(pivots._legs(t, hi, lo, lim))
            z = pivots._describe(x, t, hi, lo, c, atr, lim, number, mode, level)
            number += len(z)
            strata.append(z)
        for child, parent in pairwise(strata[:3]):
            pivots._parent(child, parent)
        rows.extend(strata)
    result = pd.concat(rows, ignore_index=True)
    # Les lignes indisponibles dans l'ancienne archive à la borne sont recalculées sur l'extrait autorisé.
    old = pd.read_parquet(R / "catalogue/catalogue.parquet", filters=[("observed_to", "<", LIMIT)])
    keys = ["mode", "level", "start_time", "end_time", "confirm_time", "side", "large", "amplitude"]
    assert len(old) == len(old.merge(result, on=keys, validate="one_to_one"))
    assert (result.observed_to < LIMIT).all()
    parent = result.set_index("movement_id")
    result["parent_side"] = result.parent_id.map(parent.side)
    result["parent_large"] = result.parent_id.map(parent.large)
    result["relation"] = np.select(
        [result.parent_id < 0, result.parent_side == result.side],
        ["racine", "impulsion"],
        default="correction",
    )
    result["previous"] = result.groupby(["mode", "level", "segment"]).movement_id.shift(1)
    previous = result.previous.map(parent.parent_id)
    result.loc[(result.relation == "impulsion") & (previous == result.parent_id), "relation"] = "reprise"
    result["outside"] = (result.start_time >= VIDEO[1]) | (result.observed_to < VIDEO[0])
    result["latency"] = (result.confirm_time - result.start_time) // 60
    # Les pivots et confirmations ont des horloges séparées.
    result["duration_to_cross"] = (result.cross_time - result.confirm_time).where(result.large) / 60
    main = result[(result["mode"] == "hl") & (result.level == "8000")]
    legacy = pd.read_csv(
        V22 / "triggers/alerts.csv",
        usecols=[
            "k",
            "decision_time",
            "confirm_time",
            "movement_id",
            "side",
            "status",
            "timely",
            "executable",
        ],
    )
    legacy = legacy[(legacy.k == 0) & (legacy.confirm_time < LIMIT) & (legacy.executable == 1)]
    key = ["movement_id", "side", "confirm_time"]
    assert len(legacy) == len(main.merge(legacy, on=key, validate="one_to_one"))
    assert (legacy.decision_time == legacy.confirm_time).all()
    table(S / "catalogue.parquet", result)
    summary = []
    for sample, subset in (("all", result), ("outside", result[result.outside])):
        for (mode, level, side), g in subset.groupby(["mode", "level", "side"]):
            big = g[g.large]
            details = pivots._diagnose(
                t, o, h if mode == "hl" else c, l if mode == "hl" else c, big, 0, "confirmed"
            )
            summary.append(
                {
                    "sample": sample,
                    "mode": mode,
                    "level": level,
                    "side": side,
                    "n": len(g),
                    "large": len(big),
                    "accessible": sum(r[8] == "enough" for r in details),
                    "before_stop": sum(r[9] for r in details),
                    "unconfirmed": (big.end_confirm_time < 0).sum(),
                    "median_minutes": big.duration.median(),
                    "median_latency": big.latency.median(),
                    "no_atr": g.atr_h4.isna().sum(),
                    "corrections": (big.relation == "correction").sum(),
                    "resumptions": (big.relation == "reprise").sum(),
                }
            )
    csv(C / "impulsions.csv", pd.DataFrame(summary))
    return legacy, main


def minute(b, side):
    name = "up" if side == 1 else "down"
    tail = b.tail(40324)
    columns = [
        "decision_time",
        "fill_time",
        "status",
        "label_end",
        "potential",
        "observed",
        "first_adverse",
    ]
    old = pd.read_parquet(
        R / f"labels/{name}.parquet",
        columns=columns,
        filters=[("decision_time", "<", int(tail.time.iloc[0]) + 60)],
    )
    # La résolution jusqu'à 28 jours de l'archive ne peut ainsi atteindre la borne.
    frame = pd.concat([old, label(tail, side)[columns]], ignore_index=True)
    np.testing.assert_array_equal(frame.decision_time, b.time + 60)
    if (frame.label_end >= LIMIT).any() or (frame.fill_time >= LIMIT).any():
        raise ValueError("Issue hors périmètre")
    frame["episode"] = groups(
        frame.fill_time.to_numpy(), frame.label_end.to_numpy(), frame.status.to_numpy() == 1
    )
    frame.loc[
        (frame.observed < 20160) & ((frame.first_adverse == 0) | (frame.first_adverse > 20160)),
        "potential",
    ] = np.nan
    return frame


def consensus(year, seed):
    d = pd.read_parquet(
        R / f"scores/{year}/{seed}/decisions.parquet",
        filters=[("decision_time", "<", LIMIT), ("available_at", "<", LIMIT)],
    )
    assert (d.available_at == d.decision_time).all() and d.signal.isin([-1, 0, 1]).all()
    return d


def early(v, m1, ref, side, year, seed):
    valid = v.signal.eq(side)
    t = v.loc[valid, "decision_time"].to_numpy()
    ii = v.loc[valid, "i"].to_numpy()
    x = m1.iloc[ii].reset_index(drop=True)
    np.testing.assert_array_equal(t, x.decision_time)
    aligned = (t + 14399) // 14400 * 14400
    after = ref.reindex(aligned).reset_index(drop=True)
    # Le comparateur de délai conserve le sens initial même si le signal a disparu.
    x["h4"] = np.where(after.valid.eq(True), aligned, np.nan)
    x["lead"] = (x.h4 - t) / 60
    x["h4_status"] = after.status.where(x.h4.notna())
    x["h4_signal"] = after.signal.where(x.h4.notna())
    x["h4_potential"] = after.potential.where(x.h4.notna())
    x["score"] = v.loc[valid, "up" if side == 1 else "down"].to_numpy()
    x["first"] = np.r_[True, np.diff(t) > 60] if len(t) else np.array([], bool)
    x["side"] = side
    x["year"] = year
    x["seed"] = seed
    out = []
    for trigger, g in (("all", x), ("first", x[x["first"]])):
        for scope, f in (("all", g), ("intrabar", g[g.decision_time % 14400 != 0])):
            hit = f.status == 1
            ok = f.status.isin([0, 1, 2])
            paired = f[ok & f.h4_status.isin([0, 1, 2])]
            out.append(
                {
                    "year": year,
                    "seed": seed,
                    "side": side,
                    "trigger": trigger,
                    "scope": scope,
                    "decisions": len(v),
                    "alerts": len(f),
                    "wins": hit.sum(),
                    "resolved": ok.sum(),
                    "epochs": f.loc[hit, "episode"].nunique(),
                    "lead_min": f.lead.median(),
                    "invalid_h4": f.h4.isna().sum(),
                    "paired": len(paired),
                    "wins_m1": (paired.status == 1).sum(),
                    "wins_h4": (paired.h4_status == 1).sum(),
                    "lost": ((paired.status == 1) & (paired.h4_status != 1)).sum(),
                    "gained": ((paired.status != 1) & (paired.h4_status == 1)).sum(),
                    "delta_potential": (paired.potential - paired.h4_potential).mean(),
                    "aligned": (paired.h4_signal == side).sum(),
                }
            )
    return x, out


def main():
    b = bars()
    alerts, legs = catalogue(b)
    ref = pd.read_parquet(A / "market/signals.parquet", columns=["t", "valid", "signal"])
    h4 = pd.read_parquet(A / "market/labels.parquet")
    episodes = []
    summaries = []
    traces = []
    n = w = seen = success = 0
    for side in (-1, 1):
        df = minute(b, side)
        n += int(df.status.isin([0, 1, 2]).sum())
        w += int((df.status == 1).sum())
        sub = alerts[alerts.side == side]
        check = df.set_index("decision_time").loc[sub.confirm_time]
        np.testing.assert_array_equal(check.status, sub.status)
        seen += int(check.status.isin([0, 1, 2]).sum())
        success += int((check.status == 1).sum())
        h = h4[h4.side == side].merge(ref, on="t", validate="one_to_one")
        np.testing.assert_array_equal(df.iloc[h.i].status, h.status)
        np.testing.assert_array_equal(df.iloc[h.i].episode, h.episode)
        h.loc[
            (h.observed < 20160) & ((h.first_adverse == 0) | (h.first_adverse > 20160)), "potential"
        ] = np.nan
        episode = (
            df[df.episode != -1]
            .groupby("episode", as_index=False)
            .agg(last=("label_end", "max"), windows=("label_end", "size"))
        )
        episodes.append(episode.assign(side=side))
        for year in (2023, 2024):
            for seed in SEEDS:
                x, z = early(consensus(year, seed), df, h.set_index("t"), side, year, seed)
                traces.append(x)
                summaries.extend(z)
    ep = pd.concat(episodes, ignore_index=True).sort_values("episode")
    ep["cluster"] = groups(ep.episode.to_numpy(), ep["last"].to_numpy(), np.ones(len(ep), bool))
    table(S / "episodes.parquet", ep)
    table(S / "anticipation.parquet", pd.concat(traces, ignore_index=True))
    csv(C / "anticipation.csv", pd.DataFrame(summaries))
    save(
        S / "reconciliation.json",
        {
            "minutes": len(b),
            "resolved": n,
            "wins": w,
            "base": w / n,
            "legs": len(legs),
            "large": int(legs.large.sum()),
            "confirmations": len(alerts),
            "timely": int(alerts.timely.sum()),
            "confirmed_resolved": seen,
            "confirmed_wins": success,
            "precision": success / seen,
            "episodes": len(ep),
            "clusters": int(ep.cluster.nunique()),
        },
    )
