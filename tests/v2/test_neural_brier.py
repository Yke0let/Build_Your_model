"""Contrôle statistique complémentaire, postérieur au gel des prévisions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from vol25.core import atomic, epoch, sha
from vol25.v2.passage import groups, plan
from vol25.validation import holm

ROOT = Path("artifacts/v2_16000")


def _draw(n, block, reps, seed):
    if block * 2 > n:
        raise ValueError("Période trop courte pour les blocs")
    return np.random.default_rng(seed).integers(n, size=(reps, (n + block - 1) // block))


def _aggregate(x, draw, block):
    n, tail = divmod(len(x), block)
    sums = np.r_[0.0, np.r_[x, x[:block]].cumsum()]
    total = (sums[draw[:, :n] + block] - sums[draw[:, :n]]).sum(1)
    if tail:
        total += sums[draw[:, -1] + tail] - sums[draw[:, -1]]
    return total


def _compare(gain, counts, draw, block):
    if not counts.sum():
        raise ValueError("Aucune minute résolue")
    size = _aggregate(counts, draw, block)
    raw = _aggregate(gain, draw, block)
    values = raw[size > 0] / size[size > 0]
    obs = gain.sum() / counts.sum()
    lo, hi = np.quantile(values, [0.025, 0.975])
    # Test unilatéral centré sous H0. Un gain positif indique une baisse du Brier.
    p = (1 + (values - obs >= obs).sum()) / (len(values) + 1) if np.ptp(values) > 1e-13 else np.nan
    return {"gain": obs, "lo": lo, "hi": hi, "p": p, "bootstrap_valid": len(values)}


def test_ratios_hold_under_circular_blocks():
    d = _draw(13, 4, 4096, 42)
    n = np.arange(13)
    q = _compare(n / 2, n, d, 4)
    assert q["gain"] == 0.5 and q["lo"] == 0.5 and q["hi"] == 0.5
    assert np.isnan(q["p"])
    np.testing.assert_array_equal(_aggregate(np.ones(13), d, 4), 13)
    for i, row in enumerate(d[:12]):
        ix = ((row[:, None] + np.arange(4)) % 13).ravel()[:13]
        assert _aggregate(n, d, 4)[i] == n[ix].sum()
    assert _compare(n - 1, np.ones(13), d, 4)["p"] < 0.05
    assert _compare(1 - n, np.ones(13), d, 4)["p"] > 0.95


def summarize(profile):
    cfg = plan()
    root = ROOT / profile
    out = ROOT / "neural_tests" / profile
    out.mkdir(parents=True, exist_ok=True)
    key = root / ".checkpoints/scores.json"
    initial = sha(key)
    block = cfg["block_days"]
    rows = []
    for year in cfg[profile]["folds"]:
        start = epoch(f"{year}-01-01")
        stop = min(epoch(f"{year + 1}-01-01"), epoch(cfg[profile]["stop"]))
        n = (stop - start) // 86400
        draw = _draw(n, block, cfg["bootstrap"], year)
        with np.load(root / "splits" / f"{year}.npz") as sp:
            test = sp["test"]
        for j, side in enumerate(("down", "up")):
            cols = ["decision_time", "fill_time", "status", "label_end"]
            frame = pd.read_parquet(root / "labels" / f"{side}.parquet", columns=cols).iloc[test]
            status = frame.status.to_numpy()
            ends = frame.label_end.to_numpy()
            take = np.isin(status, [0, 1, 2]) & (ends <= stop)
            eps = groups(frame.fill_time.to_numpy(), ends, take & (status == 1))
            events = len(np.unique(eps[eps >= 0]))
            y = status[take] == 1
            day = (frame.decision_time.to_numpy()[take] - start) // 86400
            counts = np.bincount(day, minlength=n)
            for seed in cfg[profile]["seeds"]:
                path = root / "scores" / str(year) / str(seed) / "probabilities"
                daily = {}
                for loc in sorted(path.glob("*.npy")):
                    pred = np.load(loc, mmap_mode="r")[take, j].astype(float)
                    if not np.isfinite(pred).all():
                        raise ValueError(loc.name)
                    daily[loc.stem] = np.bincount(day, weights=(pred - y) ** 2, minlength=n)
                # Les probabilités de common_threshold et consensus sont identiques.
                pairs = [(m, "frequency") for m in daily if m not in ("frequency", "common_threshold")]
                pairs.extend(
                    (m, m.removesuffix("_neighbors"))
                    for m in daily
                    if m.endswith("_neighbors") and m != "with_neighbors"
                )
                pairs.extend(
                    [("with_neighbors", "consensus"), ("native_32", "v1_32"), ("kit_pair", "knn")]
                )
                for method, reference in pairs:
                    a, b = daily[method], daily[reference]
                    result = _compare(b - a, counts, draw, block)
                    rows.append(
                        {
                            "year": year,
                            "seed": seed,
                            "side": side,
                            "method": method,
                            "reference": reference,
                            "days": n,
                            "block": block,
                            "n": len(y),
                            "events": events,
                            "brier": a.sum() / len(y),
                            "reference_brier": b.sum() / len(y),
                            **result,
                        }
                    )
    data = pd.DataFrame(rows)
    ok = data.p.notna()
    data.loc[ok, "holm"] = holm(data.loc[ok, "p"])
    assert sha(key) == initial
    atomic(out / "paired_brier.csv", lambda p: data.to_csv(p, index=False))
    print(
        profile,
        len(data),
        "comparaisons,",
        int(ok.sum()),
        "tests,",
        int((data.holm < 0.05).sum()),
        "sous 5 % après Holm",
    )
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=["smoke", "research"])
    summarize(parser.parse_args().profile)
