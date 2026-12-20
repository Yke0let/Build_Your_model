"""Étude exclusivement rétrospective. Les pivots et les phases sont inconnus à la décision."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from vol25.core import array, atomic, table
from vol25.v2.runner import Campaign

from . import scales as s
from .paths import RUNS, A


def anchors(legs, windows):
    keys = ["movement_id", "parent_id", "segment", "mode", "level", "part", "side", "relation", "large"]
    base = legs.loc[legs.large, keys]
    # L'ouverture de la M1 pivot délimite le passé. Sa clôture est encore inconnue.
    arrivals = base.assign(t=legs.start_time, phase="depart")
    confirmed = base.assign(t=legs.confirm_time, phase="pivot_confirme")
    repeats = legs[(legs.relation == "reprise") & (legs.large | legs.parent_large.eq(True))]
    starts = repeats[keys].assign(t=repeats.start_time, phase="reprise")
    h4 = windows.merge(base, how="left", on=["movement_id", "segment", "side"], validate="many_to_one")
    if h4.large.isna().any():
        raise ValueError("Mouvement inconnu")
    h4 = h4[[*keys, "phase", "t", "complete", "timely", "remaining", "eligible"]]
    h4 = h4.assign(phase="h4_" + h4.phase)
    out = pd.concat([arrivals, confirmed, starts, h4], ignore_index=True)
    # Une fenêtre identique peut correspondre à plusieurs catalogues.
    out["moment"] = out.groupby(["t", "segment"], sort=True).ngroup()
    return out


def distinct(frame):
    moments = frame.drop_duplicates("moment").sort_values("moment")
    np.testing.assert_array_equal(moments.moment, np.arange(len(moments)))
    return moments.t.to_numpy(), moments.segment.to_numpy()


def measure(root, frame):
    """Localise tout préfixe exact, puis calcule les moyennes descriptives par catalogue."""
    t, seg = distinct(frame)
    moment = frame.moment.to_numpy()
    side = frame.side.to_numpy()
    keys = ["mode", "level", "part", "side", "phase"]
    groups = frame.groupby(keys, sort=True)
    group = groups.ngroup().to_numpy()
    base = groups.agg(n=("movement_id", "size"), movements=("movement_id", "nunique")).reset_index()
    pointers = np.zeros((len(t), len(s.ALL_SCALES), 2), dtype=np.int64)
    rows = []

    def mean(ids, values, n):
        total = np.bincount(ids, weights=values, minlength=len(base))
        return np.divide(total, n, where=n > 0, out=np.full(len(n), np.nan))

    for col, unit in enumerate(s.ALL_SCALES):
        bars = s.mapped(root, "bars_" + unit)
        edge, count = s.pointers(bars, t, seg)
        pointers[:, col, 0] = edge
        pointers[:, col, 1] = count
        x, times, _, starts, ends, mask = s.windows(bars, t, seg)
        if np.any(ends > t) or np.any(starts > ends[:, None]):
            raise ValueError("Préfixe d'événement invalide")
        stats, _ = s.summaries(x, times, mask)
        for k, depth in enumerate(s.DEPTHS):
            valid = mask[moment, k]
            ids = group[valid]
            n = np.bincount(ids, minlength=len(base))
            values = stats[moment[valid], k]

            def feature(name, values=values):
                return values[:, s.DESCRIPTORS.index(name)]

            direction = side[valid]
            summary = base.assign(
                unit=unit,
                depth=depth,
                n_observed=n,
                trend_signed=mean(ids, direction * feature("trend"), n),
                last_body_signed=mean(ids, direction * feature("body_last"), n),
                compression=mean(ids, feature("compression"), n),
                amplitude=mean(ids, feature("amplitude"), n),
                adverse_pullback=mean(
                    ids, np.where(direction > 0, feature("drawdown"), feature("rebound")), n
                ),
            )
            rows.append(summary)
    return pointers, pd.concat(rows, ignore_index=True)


def build(folder):
    root = folder / "scales"
    legs = pd.read_parquet(folder / "events/catalogue.parquet")
    windows = pd.read_parquet(folder / "events/windows.parquet")
    frame = anchors(legs, windows)
    pointers, summary = measure(root, frame)
    table(root / "events.parquet", frame)
    array(root / "event_index.npy", pointers)
    atomic(root / "event_coverage.csv", lambda p: summary.to_csv(p, index=False))
    print(folder, len(frame), "liens rétrospectifs", len(pointers), "moments", flush=True)


def run(folder):
    root = folder / "scales"
    sources = [
        Path(__file__),
        Path(s.__file__),
        folder / "events/catalogue.parquet",
        folder / "events/windows.parquet",
        root / "contract.json",
    ]
    sources.extend(root / f"bars_{unit}.npy" for unit in s.ALL_SCALES)
    with Campaign(root) as campaign:
        campaign.stage(
            "events",
            lambda: build(folder),
            inputs=sources,
            outputs=[
                root / name for name in ("events.parquet", "event_index.npy", "event_coverage.csv")
            ],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=RUNS)
    args = parser.parse_args()
    for name in (args.run,) if args.run else RUNS:
        run(A / name)


if __name__ == "__main__":
    main()
