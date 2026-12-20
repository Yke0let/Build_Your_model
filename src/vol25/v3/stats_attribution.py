"""Repérage des divergences et décomposition du résultat effectivement marqué."""

import numpy as np
import pandas as pd

from vol25.core import table

from .paths import IDS, VIDEO, A, C, bars, csv
from .stats_blocks import DAY, MAIN, S, circular, specs


def attribute(lines, decisions, baskets, d):
    """Reconstitution indépendante de la variation quotidienne par ligne et régime d'ouverture."""
    b = bars()
    ts = b.time.to_numpy()
    px = b.close.to_numpy()
    obs = decisions.set_index(["policy", "t"]).regime.to_dict()
    lookup = {}
    rows = []
    for r in lines.sort_values("fill_time").itertuples():
        key = (r.policy, r.basket_id)
        if not r.action.startswith("ADD"):
            lookup[key] = obs[(r.policy, r.t)]
        prev = r.entry_price
        start = r.fill_time
        first = True
        while True:
            day = start // DAY * DAY
            last = r.exit_time < day + DAY
            if last:
                end, price = r.exit_time, r.exit_price
            else:
                at = np.searchsorted(ts, day + DAY) - 1
                end, price = ts[at] + 60, px[at]
            fee = r.fees if first else 0
            value = (price - prev) * r.qty * r.side - fee
            rows.append(
                {
                    "policy": r.policy,
                    "day": day,
                    "line_id": r.line_id,
                    "basket_id": r.basket_id,
                    "side": r.side,
                    "regime": lookup[key],
                    "net": value,
                    "exposure": (end - start) * r.qty / 60,
                    "fees": fee,
                    "adds": int(first and r.action.startswith("ADD")),
                    "reversals": int(first and r.action == "REVERSE"),
                    "openings": int(first and not r.action.startswith("ADD")),
                }
            )
            if last:
                break
            if end != day + DAY:
                raise ValueError("Lacune sur la frontière journalière d'une ligne")
            prev, start, first = price, end, False
    x = pd.DataFrame(rows)
    amounts = ["net", "fees", "exposure"]
    comp = x.groupby(["day", "policy"])[amounts].sum()
    expected = d.set_index(["day", "policy"])[amounts]
    np.testing.assert_allclose(comp.reindex(expected.index, fill_value=0), expected, atol=1e-6)
    l = x.groupby(["policy", "line_id"]).net.sum()
    np.testing.assert_allclose(l, lines.set_index(["policy", "line_id"]).net.reindex(l.index), atol=1e-7)
    x["fold"] = pd.to_datetime(x.day, unit="s", utc=True).dt.year
    table(S / "attribution_jour.parquet", x)
    rows = []
    inv = set(map(tuple, lines.loc[lines.action.eq("REVERSE"), ["policy", "basket_id"]].to_numpy()))
    baskets = baskets.copy()
    baskets["regime"] = [lookup[(v.policy, v.basket_id)] for v in baskets.itertuples()]
    baskets["reversed"] = [(v.policy, v.basket_id) in inv for v in baskets.itertuples()]
    baskets["exit_year"] = pd.to_datetime(baskets.exit_time, unit="s", utc=True).dt.year
    for p in IDS:
        for year in sorted(d.fold.unique()):
            days = d[(d.policy == p) & (d.fold == year)].day
            for side in (-1, 1):
                for regime in ["étroit", "large"]:
                    z = x[(x.policy == p) & (x.fold == year) & (x.side == side) & (x.regime == regime)]
                    t = baskets[
                        (baskets.policy == p)
                        & (baskets.exit_year == year)
                        & (baskets.side == side)
                        & (baskets.regime == regime)
                    ]
                    by_day = z.groupby("day").net.sum().reindex(days, fill_value=0.0).to_numpy()
                    acc = np.r_[0, np.cumsum(by_day)]
                    boot = circular(by_day, 56, draws=2000)[:, 0] / len(days)
                    losses = int((t.reversed & (t.net <= 0)).sum())
                    rows.append(
                        {
                            "policy": p,
                            "seed": "déterministe",
                            "fold": year,
                            "side": side,
                            "regime": regime,
                            "days": len(days),
                            "net": by_day.sum(),
                            "per_day": by_day.mean(),
                            "active": z.day.nunique(),
                            "adds": z.adds.sum(),
                            "exposure": z.exposure.sum(),
                            "fees": z.fees.sum(),
                            "openings": z.openings.sum(),
                            "reversals_closed": t.reversed.sum(),
                            "losing_reverse": losses,
                            "useless_rate": losses / t.reversed.sum() if t.reversed.sum() else np.nan,
                            "closed": len(t),
                            "given_back": t.given_back.sum(),
                            "worst_basket": t.net.min(),
                            "worst_day": by_day.min(),
                            "drawdown_basket": t.drawdown.max(),
                            "drawdown_daily": (np.maximum.accumulate(acc) - acc).max(),
                            "lo": np.quantile(boot, 0.025),
                            "hi": np.quantile(boot, 0.975),
                        }
                    )
    csv(C / "performance_stratifiee.csv", pd.DataFrame(rows))


def branches():
    x = pd.read_parquet(MAIN / "divergences.parquet")
    # Chaque état est comparé exclusivement à lui-même. Une politique fournit le préfixe.
    assert not x.duplicated(["state_id", "branch"]).any()
    assert (
        x.groupby("state_id")
        .size()
        .eq(x.groupby("state_id").kind.first().map({"add": 3, "alert": 6, "trend": 5}))
        .all()
    )
    pairs = {
        "add": [("F", "S"), ("F", "N"), ("S", "N")],
        "alert": [
            ("I", "M"),
            ("I", "E"),
            ("E", "M"),
            ("delay", "E"),
            ("confirm", "E"),
            ("unfiltered", "I"),
        ],
        "trend": [("I", "E"), ("delay", "E"), ("confirm", "E"), ("unfiltered", "I")],
    }
    out = []
    rows = []
    for (p, kind), z in x.groupby(["policy", "kind"]):
        for left, right in pairs[kind]:
            a = z[z.branch == left].set_index("state_id").sort_index()
            b = z[z.branch == right].set_index("state_id").sort_index()
            assert a.index.equals(b.index)
            if left == "F" and right == "S":
                assert (~b.action.str.startswith("ADD") | a.action.str.startswith("ADD")).all()
            w = a[
                [
                    "policy",
                    "side",
                    "t",
                    "kind",
                    "p",
                    "edge",
                    "threshold",
                    "regime",
                    "basket_id",
                    "lines",
                    "risk",
                    "exposure",
                ]
            ].copy()
            w["pair"] = f"{left}-{right}"
            w["different"] = (a.action != b.action) | (
                (a.reanalysis_action == "REVERSE") != (b.reanalysis_action == "REVERSE")
            )
            w["censored"] = a.censored | b.censored
            w["gap"] = a.gap | b.gap
            w["outside"] = (w.t >= VIDEO[1]) | (w.t + 7 * DAY < VIDEO[0])
            for col in ["net", "fees", "drawdown", "qty_minutes"]:
                w[col] = a[col] - b[col]
            for col in [
                "action",
                "reason",
                "fill_time",
                "reverse",
                "useless",
                "next_net",
                "delay_minutes",
                "reanalysis_action",
            ]:
                w["left_" + col] = a[col]
                w["right_" + col] = b[col]
            rows.append(w.reset_index())
            for sample, sel in (
                ("all", ~w.censored),
                ("outside", ~w.censored & w.outside),
                ("no_gap", ~w.censored & ~w.gap),
            ):
                y = w[sel]
                diff = y[y.different]
                inv = y[y.left_reverse]
                out.append(
                    {
                        "policy": p,
                        "kind": kind,
                        "pair": left + "-" + right,
                        "sample": sample,
                        "total": len(w),
                        "censored": w.censored.sum(),
                        "n": len(y),
                        "divergences": len(diff),
                        "dates": diff.t.nunique(),
                        "positive": (diff.net > 1e-8).sum(),
                        "negative": (diff.net < -1e-8).sum(),
                        "mean": y.net.mean(),
                        "mean_divergent": diff.net.mean() if len(diff) else np.nan,
                        "drawdown_delta": diff.drawdown.mean(),
                        "exposure_delta": diff.qty_minutes.mean(),
                        "fees_delta": diff.fees.mean(),
                        "median_minutes_flat": y.left_delay_minutes.dropna().median()
                        if y.left_delay_minutes.notna().any()
                        else np.nan,
                        "no_next": int(y.left_delay_minutes.isna().sum()),
                        "reversals": len(inv),
                        "settled": inv.left_useless.notna().sum(),
                        "losing": inv.left_useless.eq(True).sum(),
                        "opportunities_missed": (
                            y.right_reverse & ~y.left_reverse & (y.right_next_net > 0)
                        ).sum(),
                    }
                )
    table(S / "paires.parquet", pd.concat(rows, ignore_index=True))
    csv(C / "effets_locaux.csv", pd.DataFrame(out))
    ab = pd.read_parquet(MAIN / "ablations.parquet")
    assert (
        len(ab)
        == pd.read_parquet(MAIN / "lines.parquet", columns=["action"]).action.str.startswith("ADD").sum()
    )
    np.testing.assert_allclose(
        ab.effect_fixed, (ab.exit_price - ab.entry_price) * ab.qty * ab.side - ab.fees, atol=1e-7
    )
    stats = ab.assign(
        harmful=ab.effect_fixed < 0,
        replay_harmful=ab.effect_replay < 0,
        changed=ab.following_effect.abs() > 1e-6,
    )
    s = (
        stats.groupby(["policy", "add_filter", "side"], dropna=False)
        .agg(
            n=("line_id", "size"),
            baskets=("basket_id", "nunique"),
            mean=("effect_fixed", "mean"),
            replay_mean=("effect_replay", "mean"),
            harmful=("harmful", "sum"),
            replay_harmful=("replay_harmful", "sum"),
            changed=("changed", "sum"),
            max_risk=("risk", "max"),
        )
        .reset_index()
    )
    csv(C / "apport_ajouts.csv", s)
    csv(C / "echecs.csv", stats[stats.harmful | stats.replay_harmful].sort_values("effect_replay"))


def sensitivity(d):
    control = pd.read_csv(C / "temoins.csv")
    days = d.loc[(d.policy == "FI") & d.complete, "day"]
    aligned = d[d.complete].pivot(index="day", columns="policy", values="net").loc[days]
    compare = []
    groups = []
    for name, g in control.groupby("name"):
        net = {}
        for z in g.itertuples():
            df = pd.read_parquet(A / "variants" / z.scenario / "daily.parquet")
            assert np.array_equal(df[df.complete].day, days)
            draw = df[df.complete].net.to_numpy()
            np.testing.assert_allclose(draw.mean(), z.per_day, atol=1e-8)
            if len(g) == 9:
                net[z.policy] = draw
        if len(net) == 9:
            for key, coeff in specs().items():
                delta = sum(weight * net[p] for p, weight in coeff.items())
                base = sum(weight * aligned[p] for p, weight in coeff.items())
                compare.append(
                    {
                        "variant": name,
                        "contrast": key,
                        "days": len(days),
                        "effect": delta.mean(),
                        "base": base.mean(),
                        "difference": delta.mean() - base.mean(),
                    }
                )
        for p, s in g.groupby("policy"):
            ref = "FI" if name == "exposition" else p
            base = aligned[ref].mean()
            vals = s.per_day
            groups.append(
                {
                    "name": name,
                    "policy": p,
                    "reference": ref,
                    "n": len(s),
                    "days": len(days),
                    "per_day": vals.mean(),
                    "base": base,
                    "reference_minus_control": base - vals.mean(),
                    "p025": vals.quantile(0.025),
                    "p975": vals.quantile(0.975),
                    "control_as_good": (vals >= base).mean(),
                    "mean_dd": s.dd.mean(),
                    "mean_fees": s.fees.mean(),
                    "mean_exposure": s.exposure.mean(),
                }
            )
    csv(C / "stress.csv", pd.DataFrame(compare))
    csv(C / "controles.csv", pd.DataFrame(groups))


def main():
    d = pd.read_parquet(MAIN / "daily.parquet")
    attribute(
        pd.read_parquet(MAIN / "lines.parquet"),
        pd.read_parquet(MAIN / "decisions.parquet"),
        pd.read_parquet(MAIN / "baskets.parquet"),
        d,
    )
    branches()
    sensitivity(d)
