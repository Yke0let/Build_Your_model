"""Référence structurelle sans ajustement. Inputs et cibles sont strictement séparés."""

from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from vol25.core import epoch, save, sha, table
from vol25.v2.barriers import label as scan_labels
from vol25.v2.barriers import outcome
from vol25.v2.runner import Campaign

from .paths import HORIZONS, LIMIT, A, D, R, bars, csv, ensure

DAY = 86400
PILOT_END = epoch("2024-03-20")


def observations(b):
    """Deux fenêtres par horloge. Aucun remplissage du calendrier en cas de trou."""
    ts = b.time.to_numpy("i8") + 60
    assert ts[-1] < LIMIT and np.all(np.diff(ts) > 0) and not np.any(ts % 60)
    pos = np.flatnonzero(np.isin(ts % 14400, [0, 120, 180, 360]))
    t = ts[pos]
    anchors = ts // 14400 * 14400 + (ts % 14400 > 0) * 14400
    cents = np.rint(b[["open", "high", "low", "close"]].to_numpy() * 100).astype(np.int64)
    cl = cents[:, 3]
    h = (
        pd.DataFrame({"t": anchors, "hi": cents[:, 1], "lo": cents[:, 2], "cl": cl})
        .groupby("t", sort=False)
        .agg(hi=("hi", "max"), lo=("lo", "min"), cl=("cl", "last"), n=("cl", "size"))
    )
    h = h.loc[h.n == 240].copy()
    a = t - t % 14400
    idx = h.index.get_indexer(a)
    valid = (idx >= 20) & (pos >= 240) & (ts[pos] - ts[np.maximum(0, pos - 240)] == 14400)
    val = h.hi - h.lo
    scale = val.rolling(20).mean().shift().reindex(a).to_numpy() / 100

    def change(k):
        return (cl[pos] - cl[np.maximum(0, pos - k)]) / 100

    price = cl[pos] / 100
    quick = change(60)
    slow = change(240)

    def sign(x):
        return np.where(valid, np.sign(x), 0).astype(np.int8)

    def breaks(n):
        high = h.hi.rolling(n).max().shift().reindex(a).to_numpy()
        low = h.lo.rolling(n).min().shift().reindex(a).to_numpy()
        return np.where(valid, (cl[pos] > high).astype(int) - (cl[pos] < low), 0)

    d = np.where((quick * slow > 0) & (np.abs(slow) > 0.35 * scale), sign(slow), 0)
    local = np.where(np.abs(quick) > 0.30 * scale, sign(quick), 0)
    previous = h.cl.diff().shift().reindex(a).to_numpy() / 100
    m = (cl[pos] - h.cl.shift(6).reindex(a).to_numpy()) / 100
    cont = np.where(d == breaks(3), d, 0)
    resume = np.where(d * previous <= 0, d, 0)
    regime = np.where(valid, np.where(scale > 4000, "large", "étroit"), "lacune/historique")
    trend = breaks(12)
    motif = np.select(
        [~valid, trend != 0, cont != 0, resume != 0, d != 0, local != 0],
        [
            "historique incomplet",
            "rupture 12 H4",
            "cassure 3 H4",
            "reprise",
            "impulsion concordante",
            "alerte horaire",
        ],
        default="sans accord",
    )
    return pd.DataFrame(
        {
            "t": t,
            "i": pos,
            "fold": pd.to_datetime(t, unit="s", utc=True).year,
            "valid": valid,
            "price": price,
            "signal": d,
            "local": local,
            "lower": sign(change(15)),
            "trend": trend,
            "continuation": cont,
            "resume": resume,
            "regime": regime,
            "motif": motif,
            "move60": quick,
            "move240": slow,
            "scale": scale,
            "momentum": m,
            "body4": (
                h.cl.reindex(a).to_numpy() - cents[np.maximum(0, pos - (t % 14400) // 60 - 239), 0]
            )
            / 100,
        }
    )


@njit(cache=True)
def held_returns(times, op, close, indices, trends, first_gap, side):
    # Proxy d'une tranche indépendante. Les limites sont contrôlées aux clôtures H4.
    result = np.full(len(indices), np.nan)
    ends = np.full(len(indices), -1, np.int64)
    for j in range(len(indices)):
        i = indices[j]
        f = i + 2
        if f >= len(op) or times[f] - times[i] != 120:
            continue
        peak = 0
        gap = first_gap[f]
        v = f
        for z in range(j + 1, len(indices)):
            k = indices[z]
            if k >= gap:
                if gap < len(op):
                    result[j] = ((op[gap] - op[f]) * side - 10000) / 100.0
                    ends[j] = times[gap]
                break
            for r in range(v, k + 1):
                peak = max(peak, (close[r] - op[f]) * side - 10000)
            v = k + 1
            pnl = (close[k] - op[f]) * side - 10000
            if (
                trends[z] == -side
                or pnl <= -800000
                or peak - pnl >= 1200000
                or times[k] + 60 - times[f] >= 42 * 86400
            ):
                end = min(k + 2, gap)
                if end < len(op):
                    result[j] = ((op[end] - op[f]) * side - 10000) / 100.0
                    ends[j] = times[end]
                break
    return result, ends


def prior(b, obs, side):
    x = obs.loc[obs.t % 14400 == 0].copy()
    idx = x.i.to_numpy()
    t = b.time.to_numpy("i8")
    gaps = np.r_[np.flatnonzero(np.diff(t) != 60) + 1, len(t)]
    first = gaps[np.searchsorted(gaps, np.arange(len(t)), side="right")]
    op = np.rint(b.open.to_numpy() * 100).astype("i8")
    cl = np.rint(b.close.to_numpy() * 100).astype("i8")
    x["prior_pnl"], x["closed"] = held_returns(t, op, cl, idx, x.trend.to_numpy(), first, side)
    return x


def historical(side, stop=LIMIT):
    # Ne charger que les résultats matures pour le pli. L'évaluation complète est distincte.
    out = pd.read_parquet(
        R / "labels" / ("up.parquet" if side > 0 else "down.parquet"),
        columns=["decision_time", "status", "label_end", "episode"],
        filters=[("decision_time", "<", stop), ("label_end", "<", stop)],
    )
    return out.loc[(out.decision_time % 14400 == 0) & out.status.isin([0, 1, 2])]


def cell(frame, d):
    return (frame.scale.to_numpy() > 4000).astype(int) * 2 + (frame.momentum.to_numpy() * d > 0)


def reference(b, years):
    obs = observations(b)
    test = obs.loc[obs.fold.isin(years)].copy()
    diagnostics = []
    for d, label in [(-1, "down"), (1, "up")]:
        for k in ["p", "edge", "q10", "q50", "q90", "n", "wins", "events", "n_edge"]:
            test[k + "_" + label] = np.nan
        for y in years:
            start = epoch(str(y) + "-01-01")
            if start <= b.time.iloc[0]:
                continue
            # Calcul du témoin d'ajout sur la seule copie antérieure du pli.
            sub = b.loc[b.time + 60 < start]
            x = prior(sub, obs.loc[obs.t < start], d)
            ylab = historical(d, start)
            blocked = ylab.loc[
                (ylab.decision_time >= start - 43 * DAY) & (ylab.episode >= 0), "episode"
            ].unique()
            past = x.loc[x.valid & (x.t < start - 43 * DAY)].merge(
                ylab, how="left", left_on="t", right_on="decision_time"
            )
            for k in range(4):
                z = past[cell(past, d) == k]
                r = z[z.status.notna() & ~z.episode.isin(blocked)]
                gain = z.loc[(z.closed > 0) & (z.closed < start), "prior_pnl"]
                n = len(r)
                w = int((r.status == 1).sum())
                e = r.loc[r.status == 1, "episode"].nunique()
                p = (w + 1) / (n + 2) if n >= 80 and e >= 3 else np.nan
                edge = gain.mean() if len(gain) >= 80 else np.nan
                q = gain.quantile([0.1, 0.5, 0.9]).to_numpy() if len(gain) >= 80 else [np.nan] * 3
                params = {
                    "p": p,
                    "edge": edge,
                    "q10": q[0],
                    "q50": q[1],
                    "q90": q[2],
                    "n": n,
                    "wins": w,
                    "events": e,
                    "n_edge": len(gain),
                }
                diagnostics.append(
                    dict(
                        fold=y,
                        side=d,
                        cell=k,
                        cut=start - 43 * DAY,
                        latest=r.label_end.max(),
                        last_edge=gain.index.map(z.closed).max() if len(gain) else None,
                        **params,
                    )
                )
                sel = (test.fold == y) & test.valid & (cell(test, d) == k)
                for key, v in params.items():
                    test.loc[sel, key + "_" + label] = v
    return test.reset_index(drop=True), pd.DataFrame(diagnostics)


def labels(sig):
    tail = bars().tail(40324)
    rows = []
    for d, name in [(-1, "down"), (1, "up")]:
        lab = pd.read_parquet(
            R / f"labels/{name}.parquet",
            filters=[("decision_time", "<", LIMIT)],
            columns=[
                "decision_time",
                "fill_time",
                "observed",
                "first_target",
                "first_adverse",
                "priority",
                "episode",
                "mfe",
                "mae",
                "potential",
            ],
        )
        base = sig.loc[sig.t % 14400 == 0]
        f = lab.iloc[base.i].copy()
        assert np.array_equal(f.decision_time, base.t)
        f["side"] = d
        f["i"] = base.i.to_numpy()
        f["t"] = f.decision_time
        # Reconstruire les excursions dont le support V2 comprend la minute
        # ouverte en 2024 mais clôturée à la borne réservée.
        affected = (f.fill_time > 0) & (f.fill_time + f.observed.astype("i8") * 60 >= LIMIT)
        safe = scan_labels(tail, d).set_index("decision_time")
        for col in (
            "fill_time",
            "observed",
            "first_target",
            "first_adverse",
            "priority",
            "mfe",
            "mae",
            "potential",
        ):
            f.loc[affected, col] = safe.loc[f.loc[affected, "t"], col].to_numpy()
        count = np.minimum(f.observed, np.maximum(0, (LIMIT - 60 - f.fill_time) // 60)).to_numpy()
        for h in HORIZONS:
            duration, status = outcome(
                count,
                f.first_target.to_numpy("i8"),
                f.first_adverse.to_numpy("i8"),
                f.priority.to_numpy(),
                h,
            )
            f[f"status_{h}"] = status
            f[f"duration_{h}"] = duration
        f["status"] = f.status_20160
        f["label_end"] = np.where(count > 0, f.fill_time + f.duration_20160 * 60, -1)
        f["cause"] = np.select(
            [
                count <= 0,
                f.status == 1,
                f.status == 2,
                f.status == 3,
                f.status == 0,
                f.label_end >= LIMIT - 60,
            ],
            ["sans ouverture", "franchi", "invalidation", "double", "expiration", "borne"],
            default="trou",
        )
        f.loc[f.status != 1, "episode"] = -1
        assert np.array_equal(count, f.observed.to_numpy()) and (f.label_end < LIMIT).all()
        rows.append(f)
    return pd.concat(rows, ignore_index=True)


def prepare(pilot=True):
    ensure()
    out = A / ("pilot/inputs" if pilot else "market")
    years = [2023, 2024] if pilot else list(range(2020, 2025))

    def job():
        b = bars(PILOT_END if pilot else LIMIT)
        sig, info = reference(b, years)
        if pilot:
            from .paths import VIDEO

            sig = sig[sig.t >= VIDEO[0]].copy()
        table(out / "signals.parquet", sig)
        csv(out / "calibration.csv", info)
        save(
            out / "reference.json",
            {
                "years": years,
                "rows": len(sig),
                "H4": int((sig.t % 14400 == 0).sum()),
                "protocol": sha(D / "GEL.sha256"),
                "seed": "déterministe",
            },
        )
        if not pilot:
            table(out / "labels.parquet", labels(sig))

    with Campaign(A / "reference") as c:
        c.stage(
            "pilot_inputs" if pilot else "market",
            job,
            inputs=[
                D / "GEL.sha256",
                Path(__file__),
                Path(__file__).with_name("paths.py"),
                R / "bars.parquet",
                R / "labels/down.parquet",
                R / "labels/up.parquet",
            ],
            outputs=[out],
        )
    return pd.read_parquet(out / "signals.parquet")
