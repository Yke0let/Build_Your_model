"""Vérifier les chiffres cités dans la livraison contre leurs tables sources."""

from pathlib import Path

import pandas as pd
import pytest

A = Path("artifacts/v4_motifs")
W = Path("reports/v4_motifs")


@pytest.mark.parametrize(
    ("run", "legs", "pivot", "confirmed", "periods", "available"),
    [("main", 270, 258, 97, 63, 40), ("wide", 255, 245, 95, 59, 39)],
)
def test_legs_and_periods(run, legs, pivot, confirmed, periods, available):
    events = A / run / "events"
    delays = pd.read_csv(events / "delays.csv", dtype={"level": str})
    first = delays[
        (delays["mode"] == "hl")
        & (delays.level == "8000")
        & (delays.delay == 1)
        & (delays.side == 0)
        & (delays.year == 0)
    ].set_index("source")
    assert first.n.eq(legs).all()
    assert first.at["pivot_close_strict", "enough"] == pivot
    assert first.at["confirmed", "enough"] == confirmed
    clusters = pd.read_csv(events / "cluster_access.csv")
    hits = clusters.query("target == 'y' and scope == 'known' and source == 'confirmed' and delay == 1")
    assert hits.cluster.nunique() == len(hits) == periods
    assert (hits.legs > 0).sum() == available


def test_v3_loosened_and_directional():
    rows = pd.read_csv(W / "hors_signal_v3.csv").query("run == 'main' and scope == 'eligible'")
    assert rows.full.sum() == 920
    refused = rows[rows.v3 != "accepted"]
    assert (refused.hits.sum(), refused.false_if_all.sum()) == (415, 459)
    assert rows.groupby("side").hits.sum().to_dict() == {-1: 135, 1: 304}
    assert rows.groupby("side").ordered.sum().to_dict() == {-1: 81, 1: 254}


def test_intervals_and_exemplar():
    data = pd.read_csv(W / "validation.csv")
    ref = data[data.primary].iloc[0]
    assert ref.lo < 0 < ref.hi and ref.effect > 0
    families = pd.read_csv(W / "familles.csv")
    example = families.query("method == 'pilot' and family == 2 and side == 1 and run == 'main'").iloc[0]
    assert (example.hits, example.failures, example.controls, example.episodes) == (54, 24, 61, 8)
    assert example.control_rate * example.matched == pytest.approx(44)
    assert example.p_holm == 1
    assert not (data.significant.any() or families.significant.any())


def test_common_dates_for_horizon_table():
    s = pd.read_csv(W / "sensibilites.csv").query("run == 'main'")
    expected = {
        (-1, "y"): [0, 4, 33, 176, 210, 135, 0],
        (1, "y"): [0, 4, 39, 337, 562, 304, 91],
        (-1, "race"): [0, 4, 33, 174, 175, 81, 0],
        (1, "race"): [0, 4, 39, 325, 468, 254, 78],
    }
    for key, part in s.sort_values("minutes").groupby(["side", "target"]):
        assert part.full.tolist() == [2030, 1972, 1885, 1583, 1120, 460, 91]
        assert part.hits.tolist() == expected[key]


def test_illustrated_pair_and_control():
    z = (
        pd.read_parquet(
            W / "occurrences.parquet",
            filters=[
                ("run", "=", "main"),
                ("method", "=", "pilot"),
                ("side", "=", 1),
                ("t", "in", [1673582400, 1675742400, 1687838400]),
            ],
            columns=["t", "family", "entry", "p", "race", "y", "mfe", "opposite_t", "match_t", "full"],
        )
        .set_index("t")
        .sort_index()
    )
    assert z.full.all() and (z.p < 0.50).all()
    assert z.family.tolist() == [2, 2, 0]
    assert z.y.tolist() == [1, 0, 1] and z.race.tolist() == [1, 2, 1]
    assert z.iloc[0].opposite_t == z.index[1] and z.iloc[0].match_t == z.index[2]
    assert z.entry.iloc[:2].tolist() == [413308.33, 469005.55]
    assert z.mfe.iloc[:2].tolist() == [41524.19, 6521.63]
