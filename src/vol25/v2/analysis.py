"""Évaluation en lecture seule des prévisions et des livres simulés."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from V25_LAB_16000.vol25_v21.risks import incidence
from vol25.core import atomic, epoch, save, table
from vol25.hpc import parallel_map
from vol25.validation import bootstrap, controls, holm

from .barriers import outcome
from .passage import groups, plan


def write_csv(path, frame):
    atomic(path, lambda p: frame.to_csv(p, index=False))


def window(lab, stop, horizon):
    """N'accepter que les barres intégralement observées avant la clôture du bloc."""
    fill = lab.fill_time.to_numpy()
    n = np.where(fill > 0, np.minimum(lab.observed.to_numpy(), np.maximum(0, (stop - fill) // 60)), 0)
    duration, status = outcome(
        n,
        lab.first_target.to_numpy(dtype=np.int64),
        lab.first_adverse.to_numpy(dtype=np.int64),
        lab.priority.to_numpy(),
        horizon,
    )
    ep = groups(fill, fill + 60 * duration, status == 1)
    return duration, status, ep


def wilson(k, n):
    if not n:
        return np.nan, np.nan
    z = 1.959963985
    p = k / n
    mid = p + z * z / (2 * n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0, (mid - half) / (1 + z * z / n)), min(1, (mid + half) / (1 + z * z / n))


def risk_table(lab, stop, year, side, cfg):
    hs = cfg["horizons"]
    d, s, _ = window(lab, stop, max(hs))
    fill = lab.fill_time.to_numpy()
    good = np.flatnonzero(d > 0)
    starts_obs = fill[good]
    picks = []
    # La sélection des origines ne dépend d'aucune issue.
    j = 0
    while j < len(good):
        picks.append(good[j])
        j = np.searchsorted(starts_obs, fill[good[j]] + max(hs) * 60)
    if not picks:
        raise ValueError("Aucune entrée observée")
    aj = incidence(d[picks], s[picks], hs, horizon=max(hs))
    rows = []
    for i, h in enumerate(hs):
        delay, status, ep = window(lab, stop, h)
        hit = status == 1
        valid = (status >= 0) & (status < 3)
        counts = np.bincount(status[good] + 1, minlength=5)
        success = status[picks] == 1
        k = int(success.sum())
        n = int(valid[picks].sum())
        lo, hi = wilson(k, n)
        starts = np.flatnonzero(hit & (ep == fill))
        q = np.quantile(delay[starts], [0.1, 0.5, 0.9]) if len(starts) else [np.nan] * 3
        rows.append(
            {
                "year": year,
                "side": side,
                "horizon": h,
                "candidates": len(status),
                "entries": len(good),
                "unavailable": len(status) - len(good),
                "censored": counts[0],
                "expired": counts[1],
                "target": counts[2],
                "adverse": counts[3],
                "ambiguous": counts[4],
                "target_high": counts[2] + counts[4],
                "episodes": len(starts),
                "episode_delay_p10": q[0],
                "episode_delay_p50": q[1],
                "episode_delay_p90": q[2],
                "cohort": len(picks),
                "cohort_censored": int((status[picks] < 0).sum()),
                "cohort_complete": n,
                "cohort_target": k,
                "complete_rate": k / n if n else np.nan,
                "wilson_low": lo,
                "wilson_high": hi,
                "aj_low": aj.target_lower[i],
                "aj_high": aj.target_upper[i],
                "aj_stop_low": aj.adverse_lower[i],
                "aj_stop_high": aj.adverse_upper[i],
                "survival": aj.survival[i],
                "at_risk": aj.at_risk[i],
                "supported": aj.supported[i],
            }
        )
    return rows


def describe(job):
    path, profile, side, direction = job
    root = Path(path)
    cfg = plan()
    block = cfg[profile]
    lab = pd.read_parquet(root / "labels" / f"{side}.parquet")
    lab = lab.loc[lab.decision_time < epoch(block["stop"])]
    mask = lab.fill_time > 0
    checked = 0
    if profile == "research":
        cols = ["decision_time", "fill_time", "status", "duration", "label_end", "episode"]
        ref = pd.read_parquet(root.parent / "faisabilite" / f"primary_{direction}.parquet", columns=cols)
        for col in cols:
            np.testing.assert_array_equal(
                ref[col].to_numpy(), lab.loc[mask, col].to_numpy(), err_msg=col
            )
        checked = len(ref)
    s = lab.status.to_numpy()
    rows = risk_table(lab, epoch(block["stop"]), "all", side, cfg)
    for year in block["folds"]:
        with np.load(root / "splits" / f"{year}.npz") as data:
            test = lab.iloc[data["test"]]
        rows.extend(
            risk_table(test, min(epoch(f"{year + 1}-01-01"), epoch(block["stop"])), year, side, cfg)
        )
    detail = {
        "side": side,
        "kit_checked": checked,
        "eligible": int(mask.sum()),
        "late_14_to_28": int(((s == 0) & lab.status28.eq(1)).sum()),
        "without_stop": int(lab.without_stop.eq(1).sum()),
        "trail_low": int(lab.trail_low.eq(1).sum()),
        "trail_high": int(lab.trail_high.isin([1, 3]).sum()),
        "censored_end": int(((s < 0) & mask & (lab.observation_end >= epoch(block["stop"]))).sum()),
        "censored_gap": int(((s < 0) & mask & (lab.observation_end < epoch(block["stop"]))).sum()),
    }
    for attr in ("mfe", "mae", "drawdown", "potential", "unrestricted"):
        for q, val in zip([10, 50, 90], lab.loc[mask, attr].quantile([0.1, 0.5, 0.9]), strict=True):
            detail[f"{attr}_p{q}"] = float(val)
    return rows, detail


def episode_table(lab, duration, ep, alert):
    good = np.flatnonzero(ep >= 0)
    unique, first, num = np.unique(ep[good], return_index=True, return_counts=True)
    hits = good[alert[good]]
    found, indices = np.unique(ep[hits], return_index=True)
    idx = hits[indices]
    dt = lab.decision_time.to_numpy()
    frame = pd.DataFrame({"episode": unique, "first_decision": dt[good[first]], "positive_minutes": num})
    true = pd.DataFrame(
        {
            "episode": found,
            "alert": dt[idx],
            "until_contact": duration[idx] + 1,
            "lag": (lab.fill_time.to_numpy()[idx] - found) // 60,
        }
    )
    return frame.merge(true, on="episode", how="left")


def curves(key, y, p, bins, curves_out):
    if np.any((p < 0) | (p > 1) | ~np.isfinite(p)):
        raise ValueError("Probabilité invalide")
    b = np.minimum((10 * p).astype(int), 9)
    n = np.bincount(b, minlength=10)
    obs = np.bincount(b, weights=y, minlength=10)
    expected = np.bincount(b, weights=p, minlength=10)
    for i in np.flatnonzero(n):
        bins.append(
            {**key, "lower": i / 10, "n": n[i], "mean": expected[i] / n[i], "rate": obs[i] / n[i]}
        )
    precision, recall, threshold = precision_recall_curve(y, p)
    for i in np.unique(np.linspace(0, len(threshold) - 1, min(101, len(threshold))).astype(int)):
        curves_out.append(
            {**key, "threshold": threshold[i], "precision": precision[i], "recall": recall[i]}
        )
    return {
        "brier": np.mean((p - y.astype(float)) ** 2),
        "ece": np.abs(expected - obs).sum() / len(y),
        "p_avg": p.mean(),
        "pr_auc_ap": -np.dot(np.diff(recall), precision[:-1]) if y.any() else np.nan,
    }


def scores(job):
    path, profile, year, seed = job
    root = Path(path)
    cfg = plan()
    stop = min(epoch(f"{year + 1}-01-01"), epoch(cfg[profile]["stop"]))
    days = (stop - epoch(f"{year}-01-01")) // 86400
    folder = root / "scores" / str(year) / str(seed)
    with np.load(root / "splits" / f"{year}.npz") as data:
        ix = data["test"]
    dec = pd.read_parquet(folder / "decisions.parquet")
    np.testing.assert_array_equal(dec.i.to_numpy(), ix)
    signals = pd.read_parquet(folder / "signals.parquet")
    results, bins, pr, episodes, drift = [], [], [], [], []
    labels = {}
    for side in ("down", "up"):
        lab = pd.read_parquet(root / "labels" / f"{side}.parquet").iloc[ix].reset_index(drop=True)
        np.testing.assert_array_equal(lab.decision_time, dec.decision_time)
        labels[side] = (lab, *window(lab, stop, cfg["horizon"]))
    for col, (side, direction, opposite) in enumerate([("down", -1, "up"), ("up", 1, "down")]):
        lab, d, s, ep = labels[side]
        valid = (s >= 0) & (s < 3)
        y = s[valid] == 1
        fill = lab.fill_time.to_numpy()
        months = pd.to_datetime(dec.decision_time, unit="s", utc=True).dt.month.to_numpy()
        # L'excursion jusqu'à la résolution inclut la barre terminale.
        hard = (lab.mfe.to_numpy() >= 12000) & (lab.mfe.to_numpy() <= 16000) & valid & (s != 1)
        for name in signals.columns:
            key = {"year": year, "seed": seed, "side": side, "method": name}
            sig = signals[name].to_numpy()
            alert = sig == direction
            a = alert[valid]
            tp = int(y[a].sum())
            fp = int(a.sum() - tp)
            e = episode_table(lab, d, ep, alert)
            nh = int(e.alert.notna().sum())
            lo, hi = wilson(nh, len(e))
            episodes.append(e.assign(**key))
            row = {
                **key,
                "decisions": len(sig),
                "resolved": len(y),
                "positives": int(y.sum()),
                "base": y.mean(),
                "alerts": int(alert.sum()),
                "abstention": np.mean(sig == 0),
                "coverage": alert.mean(),
                "unresolved_alerts": int((alert & ~valid).sum()),
                "no_fill": int((alert & ((fill < 0) | (fill >= stop))).sum()),
                "tp": tp,
                "fp": fp,
                "fp_week": fp * 7 / days,
                "precision": tp / (tp + fp) if tp + fp else np.nan,
                "recall": tp / y.sum() if y.any() else np.nan,
                "episodes": len(e),
                "detected": nh,
                "episode_recall": nh / len(e) if len(e) else np.nan,
                "wilson_low": lo,
                "wilson_high": hi,
                "median_lead": e.until_contact.dropna().median() if nh else np.nan,
                "median_lag": e.lag.dropna().median() if nh else np.nan,
                "hard_negatives": int(hard.sum()),
                "hard_alerts": int((hard & alert).sum()),
                "opposite_success": int((alert & (labels[opposite][2] == 1)).sum()),
            }
            file = folder / "probabilities" / f"{name}.npy"
            if file.exists():
                p = np.load(file, mmap_mode="r")[:, col].astype(float)
                row.update(curves(key, y, p[valid], bins, pr))
                for m in np.unique(months):
                    ok = (months == m) & valid
                    if ok.any():
                        drift.append(
                            {
                                **key,
                                "month": m,
                                "n": int(ok.sum()),
                                "base": np.mean(s[ok] == 1),
                                "mean": p[ok].mean(),
                                "alerts": int(alert[months == m].sum()),
                                "brier": np.mean((p[ok] - (s[ok] == 1)) ** 2),
                            }
                        )
            results.append(row)
    dest = root / "evaluation" / str(year) / str(seed)
    table(dest / "episodes.parquet", pd.concat(episodes, ignore_index=True))
    return results, bins, pr, drift


def paired(job):
    path, _, year, seed = job
    cfg = plan()
    base = Path(path) / "portfolio" / str(year) / str(seed)
    daily = pd.read_parquet(base / "daily.parquet").set_index("day")
    delta = pd.read_parquet(base / "paired_daily.parquet").set_index("day")
    if not daily.index.equals(delta.index) or np.any(np.diff(daily.index) != 86400):
        raise ValueError("Calendriers désalignés")
    rows = []
    for block in (cfg["block_days"], cfg["block_days"] * 2):
        for name in daily:
            compare = {"random": delta[name]}
            if name.startswith("fixed_") and name != "fixed_hold":
                compare["fixed_hold"] = daily[name] - daily.fixed_hold
            if name.startswith("portfolio_") and name != "portfolio_selected":
                compare["portfolio_selected"] = daily[name] - daily.portfolio_selected
            if name in ("with_neighbors", "common_threshold", "uncalibrated", "v1_32", "native_32"):
                compare["consensus"] = daily[name] - daily.consensus
            for ref, a in compare.items():
                x = bootstrap(a, block, seed, cfg["bootstrap"])
                if not np.any(a):
                    x["p"] = None
                rows.append(
                    {
                        "year": year,
                        "seed": seed,
                        "name": name,
                        "reference": ref,
                        "block": block,
                        "days": len(a),
                        **x,
                    }
                )
    return rows


def evaluate(root, profile):
    root = Path(root)
    dest = root / "evaluation"
    dest.mkdir(parents=True, exist_ok=True)
    cfg = plan()[profile]
    info = parallel_map(
        describe, [(str(root), profile, "down", -1), (str(root), profile, "up", 1)], workers=2
    )
    write_csv(dest / "incidence.csv", pd.DataFrame([r for rows, _ in info for r in rows]))
    write_csv(dest / "sensitivity.csv", pd.DataFrame([v for _, v in info]))
    jobs = [(str(root), profile, y, s) for y in cfg["folds"] for s in cfg["seeds"]]
    stats = parallel_map(scores, jobs, workers=len(jobs))
    for i, name in enumerate(("classification", "calibration", "pr", "drift")):
        write_csv(dest / f"{name}.csv", pd.DataFrame([r for item in stats for r in item[i]]))
    df = pd.DataFrame([r for rows in parallel_map(paired, jobs, workers=len(jobs)) for r in rows])
    ok = df.p.notna()
    df.loc[ok, "holm"] = holm(df.loc[ok, "p"])
    df = df.drop(columns=["lower_simultaneous"], errors="ignore")
    write_csv(dest / "paired.csv", df)
    save(dest / "controls.json", controls(seed=42))
