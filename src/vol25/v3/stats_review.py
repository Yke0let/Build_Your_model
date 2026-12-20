"""Relecteur indépendant des lots 3 et 6, sans entraînement ni import de forecast."""

from pathlib import Path

import numpy as np
import pandas as pd

from vol25.core import epoch, save, sha
from vol25.v2.runner import Campaign

from . import review_ledger as ledger
from . import review_market as market
from .paths import HORIZONS, LIMIT, SEEDS, A, ensure
from .stats_blocks import S


def verify_forecast(year, seed):
    dest = A / f"models/{year}-{seed}"
    source = A / f"models/common-{year}"
    with np.load(source / "bundle.npz", allow_pickle=False) as data:
        t = data["t"]
        stop = epoch(f"{year + 1}-01-01")
        assert (t < stop).all() and stop <= LIMIT
        for l, r in (("train", "valid"), ("valid", "cal"), ("cal", "tune")):
            assert t[data[l]].max() + 40321 * 60 < t[data[r]].min()
            for field in ["known_at", "amp_known_at"]:
                assert data[field][data[l]].max() < t[data[r]].min()
        cutoff = t[data["valid"][0]]
        calendar = t[data["test"]]
    tab = pd.read_parquet(dest / "atelier.parquet")
    assert not tab.duplicated(["t", "method", "side"]).any()
    assert len(tab) == len(calendar) * 2 * tab.method.nunique()
    np.testing.assert_array_equal(np.unique(tab.t), calendar)
    assert (tab.groupby(["t", "method"]).signal.nunique() == 1).all()
    valid = tab[tab.threshold.notna()].copy()
    valid["vote"] = valid.probability.where(valid.probability > valid.threshold, 0) * valid.side
    pair = valid.groupby(["t", "method"]).agg(vote=("vote", "sum"), signal=("signal", "first"))
    np.testing.assert_array_equal(np.sign(pair.vote), pair.signal)
    labels = pd.read_parquet(dest / "statuts.parquet")
    source_labels = pd.read_parquet(A / "market/labels.parquet")
    y = labels.merge(source_labels, on=["t", "side", "i"], validate="one_to_one")
    assert len(y) == len(labels)
    cap = np.minimum(y.observed_y, np.maximum(0, (stop - 60 - y.fill_time) // 60))
    for h in HORIZONS:
        span = np.minimum(cap, h)
        good = np.where(y.first_target > 0, y.first_target, 10**6)
        bad = np.where(y.first_adverse > 0, y.first_adverse, 10**6)
        known = np.minimum(good, bad) <= span
        verdict = np.where(
            good < bad, 1, np.where(good > bad, 2, np.where(y.priority > 0, y.priority, 3))
        )
        expected = np.where(known, verdict, np.where(span == h, 0, -1))
        np.testing.assert_array_equal(expected, y[f"status{h}"])
    n = pd.read_parquet(dest / "neighbors.parquet")
    assert ((n.ref_t < n.known_at) & (n.known_at < cutoff) & (cutoff < n.t) & (n.t < LIMIT)).all()
    assert not n.duplicated(["t", "method", "side", "group"]).any()
    for key in ["rank", "distance"]:
        assert (n.groupby(["t", "method", "side"])[key].diff().fillna(0) >= 0).all()
    p = pd.read_parquet(dest / "precision.parquet")
    confirm = p.merge(tab, on=["t", "i", "method", "side"], validate="m:1")
    assert len(confirm) == len(p)
    np.testing.assert_array_equal(confirm.signal_cpu64, confirm.signal)
    np.testing.assert_allclose(confirm.p_cpu64, confirm.probability, equal_nan=True)
    return {
        "year": year,
        "seed": seed,
        "methods": int(tab.method.nunique()),
        "predictions": len(tab),
        "calendar": len(calendar),
        "matched_votes": len(pair),
        "label_checks": len(y) * len(HORIZONS),
        "neighbors": len(n),
        "censored_neighbors": int((n.status < 0).sum()),
        "precision_rows": len(p),
        "gpu_changes": int(p.changed.sum()),
    }


def adversarial():
    prices = np.array([[100.0, 100.0, 100.0, 100.0], [90.0, 91.0, 89.0, 90.0], [90.0, 90.0, 90.0, 90.0]])
    times = np.array([86340, 86400, 172800])
    lines = np.array([[86340.0, 86400.0, 1.0, 0.25, 100.0]])
    d, _, _ = ledger.ledger(
        times, prices, np.array([], dtype="i8"), lines, np.array([0, 86400, 172800]), 100.0, 0.0
    )
    np.testing.assert_allclose(d[:, 5], [-25.0, -27.5, -27.5])
    np.testing.assert_allclose(d[:, 7], [25.0, 27.5, 27.5])
    np.testing.assert_allclose(d[:, 2], [25.0, 0.0, 0.0])
    cases = []
    for side in [1, -1]:
        for distance, expected in [(1599999, 0), (1600000, 0), (1600001, 1), (1600001, 3)]:
            p = np.full((3, 4), 5000000, dtype="i8")
            p[-1, 1 if side == 1 else 2] += distance * side
            if expected == 3:
                p[-1, 2 if side == 1 else 1] -= 800000 * side
            tape = market.scan(np.arange(3) * 60, p, np.array([0]), side)
            assert market.classify(tape, 1)[1][0] == expected
            cases.append(int(expected))
    for t, k in [(LIMIT, LIMIT - 1), (LIMIT - 1, LIMIT)]:
        try:
            market.check_time(t, k)
        except AssertionError:
            continue
        raise AssertionError("Réserve ou information future non rejetée")
    return {"contact_cases": cases, "flat_day_drawdown": d[:, 7].tolist(), "boundary_rejections": 2}


def run():
    results = [verify_forecast(y, s) for y in (2023, 2024) for s in SEEDS]
    save(
        S / "review.json",
        {
            "forecasts": results,
            "audit": adversarial(),
            "code": {Path(m.__file__).name: sha(Path(m.__file__)) for m in (ledger, market)},
        },
    )


def main():
    ensure()
    files = [Path(__file__), Path(market.__file__), Path(ledger.__file__), A / "market/labels.parquet"]
    files.extend(Path(__file__).parent.glob("forecast*.py"))
    for y in [2023, 2024]:
        files.append(A / f"models/common-{y}/bundle.npz")
        for s in SEEDS:
            files.extend(
                A / f"models/{y}-{s}/{k}.parquet"
                for k in ("statuts", "atelier", "precision", "neighbors")
            )
    with Campaign(S / "review") as c:
        c.stage("crosscheck", run, inputs=files, outputs=[S / "review.json"])


if __name__ == "__main__":
    main()
