"""Audit des 978 tests V2 et revue indépendante de la comptabilité V2.2."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from vol25.audit.calibration import DAY, DEST, SEEDS, YEARS, check, csv, inputs
from vol25.audit.common import LIMIT, A, R, load
from vol25.core import epoch, sha
from vol25.v2.passage import plan

ACC = A / "accounts"
LEDGER = R / "portfolio"
BY = ["year", "seed", "name"]
KEY = [*BY, "reference", "block"]


def adjust(prob):
    """Holm sur les seules valeurs définies. Le plus petit p multiplie la taille de famille."""
    observed = prob.dropna().sort_values(kind="stable")
    check(observed.between(0, 1).all(), "p hors domaine")
    adjusted = (observed * np.arange(len(observed), 0, -1)).cummax().clip(upper=1)
    return adjusted.reindex(prob.index)


def block_test(diff, length, starts):
    """V2 initial. Test unilatéral de supériorité sur moyenne recentrée."""
    if not len(diff) or not np.isfinite(diff).all() or length <= 0:
        raise ValueError("Calendrier ou série non admissible")
    n, tail = divmod(len(diff), length)
    check(n >= 2 and starts.shape[1] == n + bool(tail), "Taille du bloc")
    c = np.r_[0.0, np.cumsum(np.r_[diff, diff[:length]])]
    full = (c[length:] - c[:-length])[starts[:, :n]]
    total = full.sum(axis=1)
    if tail:
        last = starts[:, -1]
        total += c[last + tail] - c[last]
    z = total / len(diff)
    mean = diff.mean()
    lo, hi = np.quantile(z, [0.025, 0.975])
    count = (z - mean >= mean).sum()
    p = (1 + count) / (len(starts) + 1) if diff.any() else np.nan
    return {"mean": mean, "lo": lo, "hi": hi, "p": p, "more": count if diff.any() else np.nan}


def comparisons(name):
    yield "random"
    if name.startswith("fixed_") and name != "fixed_hold":
        yield "fixed_hold"
    if name.startswith("portfolio_") and name != "portfolio_selected":
        yield "portfolio_selected"
    if name in {"common_threshold", "uncalibrated", "with_neighbors", "v1_32", "native_32"}:
        yield "consensus"


def audit_book(year, seed, frame, daily):
    """Vérifier les lignes sources, les prix au centième et le rattachement aux jours calendaires."""
    original = pd.read_parquet(LEDGER / str(year) / str(seed) / "trades.parquet")
    tx = frame[(frame.year == year) & (frame.seed == seed)].reset_index(drop=True)
    np.testing.assert_array_equal(tx.id, [f"{year}-{seed}-{i}" for i in range(len(original))])
    for col in original:
        pd.testing.assert_series_equal(tx[col], original[col])
    check((tx.exit_time < LIMIT).all() and (tx.fill_time == tx.decision_time + 60).all(), "Dates")
    check((tx.fill_time <= tx.exit_time).all() and tx.side.abs().eq(1).all(), "Sens ou date")
    net = (np.rint(tx.exit_price * 100) - np.rint(tx.entry_price * 100)) * tx.side - 10000
    np.testing.assert_allclose(net, tx.net * 100, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(net > 1600000, tx.realized)
    np.testing.assert_array_equal(np.rint(100 * tx.mfe) > 1600000, tx.crossed)
    day = (tx.exit_time - 1) // DAY * DAY
    total = net.groupby([day, tx.name]).sum().unstack()
    expected = total.reindex(index=daily.index, columns=daily.columns).fillna(0)
    np.testing.assert_allclose(expected, daily * 100, rtol=0, atol=1e-5)
    return tx


def replay(job):
    year, seed, frame, cfg = job
    root = LEDGER / str(year) / str(seed)
    daily = pd.read_parquet(root / "daily.parquet").set_index("day")
    random = pd.read_parquet(root / "paired_daily.parquet").set_index("day")
    np.testing.assert_array_equal(
        daily.index, np.arange(epoch(f"{year}-01-01"), epoch(f"{year + 1}-01-01"), DAY)
    )
    pd.testing.assert_index_equal(daily.index, random.index)
    pd.testing.assert_index_equal(daily.columns, random.columns)
    audit_book(year, seed, frame, daily)
    rows = []
    for block in (cfg["block_days"], cfg["block_days"] * 2):
        length = (len(daily) + block - 1) // block
        start = np.random.default_rng(seed).integers(len(daily), size=(cfg["bootstrap"], length))
        for name in daily:
            obs = daily[name].to_numpy()
            for ref in comparisons(name):
                x = random[name].to_numpy() if ref == "random" else obs - daily[ref].to_numpy()
                rows.append(
                    dict(
                        year=year,
                        seed=seed,
                        name=name,
                        reference=ref,
                        block=block,
                        days=len(x),
                        net_day=obs.mean(),
                        ref_net_day=(obs - x).mean(),
                        nonzero=np.count_nonzero(x),
                        **block_test(x, block, start),
                    )
                )
    return rows


def verify_fixed(frame):
    """Recalcul des contrastes V2.2 de sorties imposées, cette fois au jour d'entrée commun."""
    fixed = frame[frame.name.str.startswith("fixed_")].copy()
    hold = fixed[fixed.name == "fixed_hold"]
    merged = fixed.merge(
        hold[["base_id", "id", "net", "entry_price", "fill_time", "side"]],
        on="base_id",
        suffixes=("", "_hold"),
        validate="m:1",
    )
    check(len(merged) == len(fixed), "Entrées perdues")
    for col in ("entry_price", "fill_time", "side"):
        np.testing.assert_array_equal(merged[col], merged[col + "_hold"])
    old = pd.read_csv(ACC / "contrasts.csv")
    for key, df in merged.groupby(BY):
        year, seed, name = key
        if name == "fixed_hold":
            continue
        start = epoch(f"{year}-01-01")
        days = (epoch(f"{year + 1}-01-01") - start) // DAY
        delta = np.rint(100 * (df.net - df.net_hold))
        x = delta.groupby((df.fill_time - start) // DAY).sum().reindex(range(days), fill_value=0)
        rows = old.loc[old.year.eq(year) & old.seed.eq(seed) & old.name.eq(name)]
        check(len(rows) == 2, key)
        np.testing.assert_allclose(rows.effect, x.mean() / 100, rtol=0, atol=1e-8)
        check(rows.nonzero.eq(x.ne(0).sum()).all(), key)
    np.testing.assert_allclose(adjust(old.p), old.holm_family, equal_nan=True, rtol=0, atol=1e-11)


def compute():
    frame = pd.read_parquet(ACC / "trades.parquet")
    check(frame.id.is_unique and len(frame) == 78062, "Livre")
    verify_fixed(frame)
    cfg = plan()
    with ThreadPoolExecutor(max_workers=2) as pool:
        groups = pool.map(replay, [(y, s, frame, cfg) for y in YEARS for s in SEEDS])
        out = pd.DataFrame([x for group in groups for x in group])
    out["holm"] = adjust(out.p)
    out["significant"] = out.holm.le(cfg["alpha"]).astype(int)
    prior = pd.read_csv(R / "evaluation/paired.csv")
    merged = prior.merge(out, on=KEY, validate="1:1", suffixes=("_old", ""))
    check(len(prior) == len(merged) == len(out) == 1016, "Dénominateur")
    for col in ("mean", "days", "lo", "hi", "p", "holm"):
        np.testing.assert_allclose(
            merged[col + "_old"], merged[col], rtol=1e-12, atol=1e-12, equal_nan=True
        )
    check(out.p.count() == 978 and out.significant.sum() == 20, "Correction multiple")
    check(out.loc[out.significant.eq(1), "net_day"].lt(0).all(), "Signe du net")
    summary = pd.read_csv(ACC / "summary.csv").query("side == 0")
    result = out.merge(summary, on=BY, validate="m:1")
    check(len(result) == len(out), "Couverture des résumés")
    np.testing.assert_allclose(result.net_day, result.net_per_day, rtol=0, atol=1e-8)
    csv("holm", out)
    csv(
        "holm_summary",
        out.groupby(["reference", "block"], as_index=False).agg(
            planned=("name", "size"), calculable=("p", "count"), significant=("significant", "sum")
        ),
    )


def economics(campaign):
    files = [R / "evaluation/paired.csv", Path("docs/v2_16000/protocole.json")]
    files += [
        LEDGER / str(y) / str(s) / f"{k}.parquet"
        for y in YEARS
        for s in SEEDS
        for k in ("trades", "daily", "paired_daily")
    ]
    seal = ACC / ".checkpoints/accounts.json"
    outputs = load(seal)["outputs"]
    books = [ACC / x for x in ("trades.parquet", "summary.csv", "contrasts.csv")]
    for book in books:
        check(sha(book) == outputs.get(str(book)), book)
    campaign.stage(
        "holm",
        compute,
        inputs=inputs(files, [Path(__file__), *books]),
        outputs=[DEST / "holm.csv", DEST / "holm_summary.csv"],
    )
