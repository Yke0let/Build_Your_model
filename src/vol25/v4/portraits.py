"""Portraits calculés sur les seules bougies de découverte, puis annotation rétrospective séparée."""

import re

import numpy as np
import pandas as pd

from .paths import CAL, RUNS, A, H, W, csv, read


def portraits(run):
    r = A / run
    s = r / "scales"
    meta = read(s / "contract.json")
    g = pd.read_parquet(r / "grid.parquet")
    train = g[g.part == "train"].copy()
    matrix = np.load(s / "descriptors.npy", mmap_mode="r")
    mask = np.load(s / "mask.npy", mmap_mode="r")
    x = pd.concat(
        [
            pd.read_parquet(
                r / k / "assign.parquet",
                filters=[("t", "<", CAL)],
                columns=["method", "family", "ref_t", "t"],
            )
            for k in ("classic", "simple", "deep")
        ],
        ignore_index=True,
    )
    features = [
        "body",
        "upper",
        "lower",
        "body_last",
        "position_last",
        "trend",
        "acceleration",
        "compression",
        "efficiency",
        "drawdown",
        "rebound",
    ]
    columns = [meta["descriptors"].index(k) for k in features]
    rows = []
    for method, block in x.groupby("method"):
        separate = re.fullmatch(r"simple_([A-Z0-9]+)_(\d+)", method)
        if separate:
            unit, depth = separate.group(1), int(separate.group(2))
        elif "_H4_" in method:
            unit, depth = "H4", int(method.split("_")[-1])
        else:
            unit, depth = "H4", 20
        j, k = meta["units"].index(unit), meta["depths"].index(depth)
        p = train.reset_index(names="idx")[["idx", "t"]].merge(block, on="t", validate="1:1")
        ii = p.idx.to_numpy()
        valid = mask[ii, j, k]
        a = matrix[ii, j, k][:, columns].astype(float)
        a[~valid] = np.nan
        p[features] = a
        centered = p.groupby("family")[features].median()
        grouped = p.groupby("family").agg(
            n_discovery=("t", "size"), n_visible=("body", "count"), representative=("ref_t", "first")
        )
        rows.append(grouped.join(centered).reset_index().assign(method=method, unit=unit, depth=depth))
    out = pd.concat(rows, ignore_index=True)
    assert (out.representative < CAL).all()
    return out.assign(run=run)


def descriptions(run):
    r = A / run
    w = pd.read_parquet(
        r / "events/windows.parquet", columns=["t", "side", "movement_id", "timely", "phase"]
    )
    leg = pd.read_parquet(
        r / "events/catalogue.parquet", columns=["movement_id", "mode", "level", "large", "relation"]
    )
    keys = leg[(leg["mode"] == "hl") & (leg.level.astype(str) == "8000") & leg.large]
    w = w[w.timely].merge(keys, on="movement_id", validate="m:1")
    w = w.sort_values("movement_id").drop_duplicates(["t", "side"])
    w = w[["t", "side", "phase", "relation"]]
    x = pd.read_parquet(
        r / "evaluation.parquet",
        columns=["method", "family", "side", "t", "eligible", "complete", "mfe", "race", "y", "v3"],
    )
    x = x[x.eligible & x.complete].merge(w, on=["t", "side"], how="left", validate="m:1")
    x["early"] = x.phase == "avant_confirmation"
    x["on_time"] = x.phase == "confirmation"
    x["late"] = x.phase == "tardif"
    x["resumption"] = x.relation == "reprise"
    x["without_leg"] = x.phase.isna()
    x["missed"] = (x.v3 != "accepted") & (x.y == 1)
    x["after_stop"] = (x.race == 2) & (x.y == 1)
    x["near"] = x.mfe.between(12000, 16000)
    x["fail"] = x.y == 0
    x["opposite"] = x.race == 2
    x["year"] = pd.to_datetime(x.t, unit="s", utc=True).dt.year
    counts = x.groupby(["method", "family", "side", "year"])[
        [
            "y",
            "fail",
            "early",
            "on_time",
            "late",
            "resumption",
            "without_leg",
            "missed",
            "after_stop",
            "near",
            "opposite",
        ]
    ].sum()
    assert (
        counts.y + counts.fail == counts.early + counts.on_time + counts.late + counts.without_leg
    ).all()
    return counts.reset_index().assign(run=run)


def horizons(run):
    """Tous les profils × deux sens × sept suivis. Descriptif sans nouveau test."""
    r = A / run
    x = pd.read_parquet(
        r / "evaluation.parquet",
        columns=["method", "family", "side", "eligible", "observed"]
        + [f"{q}_{h}" for h in H for q in ["y", "race"]],
    )
    x = x[x.eligible]
    out = []
    for h in H:
        z = x.loc[x.observed >= h, ["method", "family", "side", f"y_{h}", f"race_{h}"]].copy()
        z["wide_hits"] = z[f"y_{h}"] == 1
        z["before_stop"] = z[f"race_{h}"] == 1
        z["ambiguous"] = z[f"race_{h}"] == 3
        z["n"] = 1
        out.append(
            z.groupby(["method", "family", "side"])[["n", "wide_hits", "before_stop", "ambiguous"]]
            .sum()
            .reset_index()
            .assign(minutes=h, run=run)
        )
    return pd.concat(out, ignore_index=True)


def main():
    for name, func in [
        ("portraits", portraits),
        ("etapes_retrospectives", descriptions),
        ("horizons_familles", horizons),
    ]:
        csv(W / (name + ".csv"), pd.concat([func(r) for r in RUNS], ignore_index=True))


if __name__ == "__main__":
    main()
