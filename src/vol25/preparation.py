from pathlib import Path

import numpy as np
import pandas as pd

from .core import RESERVED, array, epoch, protocol, save, table
from .data import MAIN_SCALES, MINUTES, SYMBOL, FeatureStream, features, load_m1
from .events import catalogue, labels, matched_failures, snapshots, summary
from .validation import check_time, split


def synthetic(n=22000, seed=42):
    rng = np.random.default_rng(seed)
    raw = 10000 + rng.normal(size=(n, 10)).ravel().cumsum().reshape(n, -1)
    return pd.DataFrame(
        {
            "time": epoch("2022-01-01") + np.arange(n) * 60,
            "open": raw[:, 0],
            "high": raw.max(1),
            "low": raw.min(1),
            "close": raw[:, -1],
            "spread": 0,
            "tick_volume": 10,
            "real_volume": 0,
        }
    )


def prepare(
    root="Data",
    start="2020-06-04",
    end="2025-01-01",
    out="artifacts/prepared",
    partial=False,
    frame=None,
):
    c, _ = protocol()
    if epoch(end) > RESERVED or epoch(start) >= epoch(end):
        raise ValueError("Période réservée ou vide")
    out = Path(out)
    bars = load_m1(root, start, end) if frame is None else frame
    if len(bars) < 300 or bars.time.iloc[-1] + 60 > RESERVED:
        raise ValueError("Fenêtre trop courte ou réservée")
    feat = features(bars, partial=partial)
    check_time(bars.time + 60, bars.time + 60)
    sample = bars.iloc[: min(3000, len(bars))]
    stream = FeatureStream(partial=partial)
    pd.testing.assert_frame_equal(
        feat.iloc[: len(sample)],
        pd.concat(
            [stream.update(piece) for piece in (sample.iloc[:101], sample.iloc[101:])], ignore_index=True
        ),
        check_exact=True,
    )
    atr = feat.M15_atr14.to_numpy()
    table(out / "bars.parquet", bars)
    ids = pd.DataFrame(
        {
            "symbol": SYMBOL,
            "timeframe": "M1",
            "decision_id": bars.time + 60,
            "decision_time": bars.time + 60,
            "open_time": bars.time,
            "close_time": bars.time + 60,
            "available_at": bars.time + 60,
        }
    )
    table(out / "decisions.parquet", pd.concat([ids, feat], axis=1))
    cat = catalogue(bars, atr, c["horizons"], c["target"], c["pullback"])
    table(out / "catalogue.parquet", cat)
    table(out / "precurseurs.parquet", snapshots(bars, cat, features=feat))
    stats = {
        "rows": len(bars),
        "episodes": len(cat),
        "partial": partial,
        "first": bars.time.iloc[0],
        "last": bars.time.iloc[-1],
    }
    for h in c["horizons"]:
        lab = labels(bars, atr, h, c["target"], c["stop"], c["pullback"])
        done = lab.fill_time.notna()
        check_time(lab.available_at[done], lab.decision_time[done], lab.fill_time[done])
        table(out / f"labels_{h}.parquet", lab)
        stats[str(h)] = summary(lab)
        if h == c["primary"]:
            n = min(65000, int((lab.decision_time < epoch(c["validation"])).sum()))
            cols = ["M1_body", "M1_upper", "M1_lower", "M5_ret", "M15_ret", "H1_ret"]
            table(out / "similar_failures.parquet", matched_failures(feat[cols].iloc[:n], lab.iloc[:n]))
    save(out / "summary.json", stats)
    return stats


def sequences(bars, feat, indices, length=32):
    """Gather only requested windows. Reset missing minutes, with no backfill."""
    fields = ["open", "high", "low", "close", "ret", "mask", "age"]
    a = np.stack([feat[[f"{s}_{k}" for k in fields]].to_numpy(float) for s in MAIN_SCALES], axis=1)
    a[:, :, 6] /= np.array([MINUTES[s] * 60 for s in MAIN_SCALES])
    t = bars.time.to_numpy()
    offsets = np.arange(length - 1, -1, -1)
    out = np.empty((len(indices), length, len(MAIN_SCALES), len(fields)), np.float32)
    for j in range(0, len(indices), 2048):
        ix = indices[j : j + 2048]
        rows = ix[:, None] - offsets
        window = a[rows.clip(min=0)].copy()
        price = bars.close.to_numpy()[ix, None, None]
        scale = feat.M15_atr14.to_numpy()[ix, None, None]
        scale = np.where(scale > 0, scale, 1.0)
        window[:, :, :, :4] = (window[:, :, :, :4] - price[..., None]) / scale[..., None]
        window[:, :, :, 4] *= price / scale
        window[(rows < 0) | (t[rows.clip(min=0)] != t[ix, None] - 60 * offsets)] = 0
        window[window[:, :, :, 5] == 0] = 0
        out[j : j + len(ix)] = np.nan_to_num(window).clip(-50, 50)
    return out


def tabular(f):
    cols = ["body", "upper", "lower", "ret", "mask", "age"]
    parts = []
    for s in MAIN_SCALES:
        vals = f[[f"{s}_{k}" for k in cols]].to_numpy(float, copy=True)
        vals[:, 3] *= 1e4
        vals[:, 5] /= MINUTES[s] * 60
        parts.append(vals)
    return np.nan_to_num(np.column_stack(parts)).clip(-100, 100).astype(np.float32)


def fold(root, profile, day, out):
    c, p = protocol(profile)
    cut = epoch(day)
    end = cut + 86400 * p["observe"]
    meta = cut - p["observe"] * 86400
    start = meta - p["days"] * 86400
    if end > RESERVED:
        raise ValueError("Test réservé")
    stats = prepare(root, start - 86400, end, out)
    bars = pd.read_parquet(out / "bars.parquet")
    f = pd.read_parquet(out / "decisions.parquet")
    lab = pd.read_parquet(out / f"labels_{c['primary']}.parquet")
    t = lab.decision_time.to_numpy()
    tr, _ = split(t, lab.label_end, lab.episode_id, meta, end, c["embargo_minutes"], start)
    tr = tr[lab.y.notna().to_numpy()[tr]]
    if len(tr) > p["max_train"]:
        tr = tr[np.linspace(0, len(tr) - 1, p["max_train"], dtype=int)]
    cal = np.flatnonzero((t >= meta) & (t < cut))
    test = np.flatnonzero((t >= cut) & (t < end))
    if min(len(tr), len(cal), len(test)) < 100:
        raise ValueError("Couverture de pli insuffisante")
    pos = np.r_[tr, cal, test]
    check_time(t[test], t[test], resolved=lab.label_end.to_numpy()[tr], cutoff=meta)
    idx = np.arange(len(pos))
    train = idx[: len(tr)]
    infer = idx[len(tr) :]
    y = lab.y.fillna(-2).astype(int).to_numpy()[pos] + 1
    y[len(tr) :] = -1
    examples = {
        "x": sequences(bars, f, pos),
        "tab": tabular(f)[pos],
        "y": y,
        "train": train,
        "infer": infer,
        "times": t[pos],
        "pos": pos,
    }
    for key, a in examples.items():
        array(out / f"{key}.npy", a)
    saved = {
        "day": day,
        "cal_begin": meta,
        "cut": cut,
        "end": end,
        "n_train": len(tr),
        "n_cal": len(cal),
        "n_test": len(test),
        "stats": stats,
    }
    save(out / "fold.json", saved)
    return saved
