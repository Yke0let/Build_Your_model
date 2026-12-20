"""Réconciliation indépendante des journaux publiés. Aucun recalcul de campagne ici."""

import numpy as np
import pandas as pd
import pytest

from vol25.audit.factors import DEST, ROOT
from vol25.core import RESERVED, epoch

pytestmark = pytest.mark.skipif(
    not (DEST / ".checkpoints/attribution.json").exists(), reason="Diagnostic des facteurs à produire"
)


@pytest.mark.parametrize("year", [2023, 2024])
def test_exact_fold_positions(year):
    t = pd.read_parquet(
        ROOT / "bars.parquet", columns=["time"], filters=[("time", "<", RESERVED)]
    ).time.to_numpy()
    begin = epoch(f"{year}-01-01")
    end = min(RESERVED, epoch(f"{year + 1}-01-01"))
    ix = np.flatnonzero((t + 60 >= begin) & (t + 60 < end))
    with np.load(ROOT / "splits" / f"{year}.npz") as plan:
        np.testing.assert_array_equal(ix, plan["test"])


@pytest.mark.parametrize("legacy", [True, False])
def test_archived_draw_journal(legacy):
    keys = ["year", "seed", "name", "draw"]
    if legacy:
        tape = pd.read_parquet(DEST / "draw_trades.parquet")
        stats = pd.read_csv(DEST / "draws.csv")
        assert len(stats) == 8192
    else:
        keys += ["timing", "direction", "exit"]
        tape = pd.read_parquet(DEST / "factor_trades.parquet")
        stats = pd.read_csv(DEST / "factor_draws.csv").query("mode=='portfolio'")
        assert len(stats) == 1548
    assert (tape.exit_time < RESERVED).all()
    assert (tape.fill_time == tape.decision_time + 60).all()
    assert (tape.exit_time > tape.fill_time).all()
    assert not tape.duplicated(keys + ["trade"]).any()
    assert (tape.gross_cents == tape.side * (tape.exit_cents - tape.entry_cents)).all()
    np.testing.assert_allclose(tape.net, (tape.gross_cents - 10000) / 100, rtol=0, atol=1e-8)
    tape["mins"] = (tape.exit_time - tape.fill_time) // 60
    groups = tape.groupby(keys)
    assert (groups.fill_time.shift(-1).fillna(RESERVED) > tape.exit_time).all()
    stats = stats.set_index(keys).sort_index()
    np.testing.assert_array_equal(groups.size(), stats.trades)
    np.testing.assert_array_equal(groups.mins.sum(), stats.minutes)
    days = np.where(stats.index.get_level_values("year") == 2024, 366, 365)
    np.testing.assert_allclose(groups.net.sum() / days, stats.net_day, rtol=0, atol=1e-8)


def test_contrasts_reconstruct_daily_and_holm():
    rows = pd.read_csv(DEST / "contrasts.csv")
    assert len(rows) == 72 and rows.p.notna().all()
    daily = (
        pd.read_parquet(DEST / "factor_daily.parquet").set_index(["year", "seed", "name"]).sort_index()
    )
    for rec in rows.itertuples(index=False):
        periods = daily.loc[(rec.year, rec.seed, rec.name)]
        diff = periods[f"{rec.mode}/{rec.left}"] - periods[f"{rec.mode}/{rec.right}"]
        assert len(diff) == rec.days
        assert diff.mean() == pytest.approx(rec.effect)
    by_p = rows.sort_values("p")
    ranks = len(rows) - np.arange(len(rows))
    holm = np.minimum(1, np.maximum.accumulate(ranks * by_p.p.to_numpy()))
    np.testing.assert_allclose(by_p.holm, holm, rtol=0, atol=1e-11)
