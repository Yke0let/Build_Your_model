"""Rattache les entrées de la segmentation HL 8000 aux périodes disjointes M1."""

import numpy as np
import pandas as pd

from .events_labels import csv


def access(out):
    period = pd.read_csv(out / "periods.csv")
    ep = pd.read_parquet(out / "episodes.parquet")
    frame = pd.read_parquet(
        out / "delays.parquet", filters=[("mode", "=", "hl"), ("level", "=", "8000")]
    )
    cat = pd.read_parquet(out / "catalogue.parquet", columns=["movement_id", "end_time"])
    frame = frame.merge(cat, on="movement_id", validate="many_to_one")
    candidates = frame[frame.enough].copy()
    candidates["t"] = candidates.entry_time - 60
    records = []
    for side, name in [(-1, "down"), (1, "up")]:
        part = candidates[candidates.side == side]
        m = pd.read_parquet(
            out / f"m1_{name}.parquet",
            columns=["t", "fill_t", "y_end", "race_end", "y_full", "race_full", "y_known", "race_known"],
            filters=[("t", "in", part.t.unique().tolist())],
        )
        tmp = part.merge(m, on="t", validate="many_to_one")
        np.testing.assert_array_equal(tmp.entry_time, tmp.fill_t)
        if len(tmp) != len(part):
            raise AssertionError("Remplissage M1 associé introuvable")
        records.append(tmp)
    ref = pd.concat(records, ignore_index=True)
    labels = pd.read_parquet(out / "h4_periods.parquet")
    grid = pd.read_parquet(out.parent / "grid.parquet", columns=["t", "eligible"])
    labels = labels.merge(grid, on="t", validate="many_to_one")
    sections = []
    for (target, scope), z in ep.groupby(["target", "scope"]):
        key = target + "_" + scope
        success = ref[(ref[key] >= 0) & (ref[target + "_end"] <= ref.end_time + 60)]
        comp = success.merge(
            z, left_on=["side", key], right_on=["side", "episode"], validate="many_to_one"
        )
        if len(comp) != len(success):
            raise AssertionError("Cluster non résolu")
        block = period[(period.target == target) & (period.scope == scope)].copy()
        for phase, mask in [("all", labels), ("eligible", labels[labels.eligible])]:
            n = mask.groupby(key + "_cluster").size()
            block["h4_" + phase] = block.cluster.map(n).fillna(0).astype(int)
        for source, delay in frame[["source", "delay"]].drop_duplicates().itertuples(index=False):
            line = comp[(comp.source == source) & (comp.delay == delay)]
            count = line.groupby("cluster").size()
            sections.append(
                block.assign(
                    source=source, delay=delay, legs=block.cluster.map(count).fillna(0).astype(int)
                )
            )
    result = pd.concat(sections, ignore_index=True)
    csv(out / "cluster_access.csv", result)
