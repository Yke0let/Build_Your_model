"""Lecture après gel des prédictions. Groupes ignorés, censure et simulation secondaire."""

import numpy as np
import pandas as pd

from .paths import RUNS, A, H, W, csv, table


def trade(row, p):
    """Sorties conditionnelles sur la première M1 admissible, prix affichés en centièmes."""
    base = row.i + 2
    if row.observed == 0:
        return ("absente", None, None)
    entry = p[base, 0]
    assert entry == row.entry_cents
    if row.race == -1:
        return ("censure", None, None)
    if row.race == 0:
        idx = base + 20160 - 1
        return ("expiration", int(p[idx, -1]), idx)
    stop = row.race in (2, 3)
    idx = base + (row.bad if stop else row.hit) - 1
    assert base <= idx < base + min(20160, row.observed)
    limit = entry + row.side * (-800000 if stop else 1600001)
    opening = p[idx, 0]
    crossed = (opening - limit) * row.side
    actual = opening if (crossed <= 0 if stop else crossed >= 0) else limit
    assert p[idx, 2] <= actual <= p[idx, 1]
    return ("ambigu_stop" if row.race == 3 else "stop" if stop else "cible", int(actual), idx)


def economic(f, run):
    x = f.loc[f.eligible].copy()
    alt = x.set_index(["t", "side"]).p
    other = alt.reindex(pd.MultiIndex.from_arrays([x.t, -x.side])).to_numpy()
    candidates = x[(x.p >= 0.5) & (x.p > other)].sort_values("t")
    executed = []
    with np.load(A / run / "m1.npz") as data:
        p = data["ohlc_cents"]
    until = 0
    for row in candidates.itertuples():
        if row.t < until:
            continue
        until = row.t + 14 * 86400
        reason, price, j = trade(row, p)
        gross = None if price is None else (price - row.entry_cents) * row.side / 100
        executed.append(
            {
                "run": run,
                "t": row.t,
                "side": row.side,
                "p": row.p,
                "entry": row.entry,
                "reason": reason,
                "exit": None if price is None else price / 100,
                "exit_bar": j,
                "gross": gross,
            }
        )
    summary = []
    for fee in [0, 100, 300]:
        z = [t["gross"] - fee for t in executed if t["gross"] is not None]
        summary.append(
            {
                "run": run,
                "fee": fee,
                "candidates": len(candidates),
                "trades": len(executed),
                "resolved": len(z),
                "censored": len(executed) - len(z),
                "mean": np.mean(z) if z else np.nan,
                "min": min(z) if z else np.nan,
                "max": max(z) if z else np.nan,
                "profitable": sum(a > 0 for a in z),
            }
        )
    return executed, summary


def describe(f, run):
    records = []
    for scope, selected in [("grid", f), ("eligible", f[f.eligible])]:
        for (d, k, reason), z in selected.groupby(["side", "v3", "v3_reason"]):
            full = z[z.complete]
            w = full[full.y == 1]
            records.append(
                {
                    "run": run,
                    "scope": scope,
                    "side": d,
                    "v3": k,
                    "reason": reason,
                    "n": len(z),
                    "full": len(full),
                    "hit_before_cut": ((~z.complete) & (z.y == 1)).sum(),
                    "unknown": (z.y == -1).sum(),
                    "hits": len(w),
                    "false_if_all": len(full) - len(w),
                    "groups": w.y_full_cluster.nunique(),
                    "ordered": (full.race == 1).sum(),
                    "alerts": (full.p >= 0.5).sum(),
                    "false_alerts": ((full.p >= 0.5) & (full.y == 0)).sum(),
                    "against": (full.race == 2).sum(),
                    "missed_threshold": ((full.mfe >= 12000) & (full.mfe <= 16000)).sum(),
                }
            )
    return records


def late(f, run):
    root = A / run / "events"
    legs = pd.read_parquet(root / "catalogue.parquet")
    legs = legs[
        (legs["mode"] == "hl") & (legs.level.astype(str) == "8000") & (legs.part == "test") & legs.large
    ]
    w = pd.read_parquet(root / "windows.parquet")
    w = w[w.movement_id.isin(legs.movement_id)].merge(
        f[["t", "side", "signal", "v3", "v3_reason", "p", "family"]], on=["t", "side"], validate="m:1"
    )
    table(A / run / "scores/decisions_by_leg.parquet", w)
    rows = []
    for a in legs.itertuples():
        v = w[(w.movement_id == a.movement_id) & w.eligible].sort_values("t")
        x = v[v.timely]
        accepted = x[x.v3 == "accepted"]
        after = x[x.t >= a.confirm_time] if a.confirm_time > 0 else x.iloc[:0]
        first = x.iloc[0] if len(x) else None
        rows.append(
            {
                "run": run,
                "movement_id": a.movement_id,
                "side": a.side,
                "start": a.start_time,
                "end": a.end_time,
                "confirm": a.confirm_time,
                "n": len(v),
                "opportunities": len(x),
                "post_confirmation": len(after),
                "first": int(first.t) if first is not None else -1,
                "first_refusal": first.v3_reason if first is not None else "indisponible",
                "remaining": first.remaining if first is not None else np.nan,
                "accepted": len(accepted),
                "accepted_at": accepted.t.min() if len(accepted) else -1,
                "initially_missed_then_accepted": bool(len(accepted) and accepted.t.min() > first.t),
                "post_confirmation_only": bool(len(after) and len(after) == len(x)),
            }
        )
    return rows


def censor(f, run):
    out = []
    for d, z in f[f.eligible].groupby("side"):
        for h in H:
            for target in ["y", "race"]:
                v = z[f"{target}_{h}"]
                full = (z.observed >= h) & v.isin([0, 1, 2])
                unknown = (v < 0) | (v == 3)
                known = v == 1
                out.append(
                    {
                        "run": run,
                        "side": d,
                        "minutes": h,
                        "target": target,
                        "n": len(v),
                        "full": full.sum(),
                        "hits": known[full].sum(),
                        "failures": (full & ~known).sum(),
                        "unresolved": unknown.sum(),
                        "known_before_cut": (known & ~full).sum(),
                        "rate": known[full].mean(),
                        "lower": known.mean(),
                        "upper": (known | unknown).mean(),
                        "after_stop": (known & full & (z[f"race_{h}"] == 2)).sum(),
                        "avg_price_full": z.price[full].mean(),
                        "avg_price_removed": z.price[~full].mean(),
                        "avg_vol7_full": z.vol7[full].mean(),
                        "avg_vol7_removed": z.vol7[~full].mean(),
                        "avg_p14_full": z.p[full].mean(),
                        "avg_p14_removed": z.p[~full].mean(),
                    }
                )
    return out


def main():
    records, legs, issues, fills, scenarios = [], [], [], [], []
    for run in RUNS:
        z = pd.read_parquet(A / run / "evaluation.parquet", filters=[("method", "=", "pilot")])
        records.extend(describe(z, run))
        legs.extend(late(z, run))
        issues.extend(censor(z, run))
        t, s = economic(z, run)
        fills.extend(t)
        scenarios.extend(s)
    csv(W / "hors_signal_v3.csv", pd.DataFrame(records))
    csv(W / "retards_v3.csv", pd.DataFrame(legs))
    csv(W / "sensibilites.csv", pd.DataFrame(issues))
    csv(W / "simulation.csv", pd.DataFrame(scenarios))
    csv(
        W / "ordres_simules.csv",
        pd.DataFrame(
            fills, columns=["run", "t", "side", "p", "entry", "reason", "exit", "exit_bar", "gross"]
        ),
    )


if __name__ == "__main__":
    main()
