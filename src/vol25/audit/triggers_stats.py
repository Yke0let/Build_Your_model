"""Dénominateurs, témoins et incertitude des alertes de retournement V2.2."""

import numpy as np
import pandas as pd

from vol25.v2.passage import groups

DAY = 86400
REPS = 20000


def daily_counts(labels, rows, begin, stop, year):
    """Jours UTC complets ou partiels, y compris tous les jours sans alerte."""
    dates = np.arange(begin // DAY, (stop + DAY - 1) // DAY)
    n = len(dates)
    times = pd.to_datetime(dates * DAY, unit="s", utc=True)
    months = (times.year * 12 + times.month).to_numpy()
    pieces = []

    def day(t):
        return np.asarray(t, np.int64) // DAY - dates[0]

    def cell(t):
        return (months[day(t)] - months[0]) * 6 + np.asarray(t, np.int64) // 14400 % 6

    def count(stamps, w=None):
        return np.bincount(day(stamps), weights=w, minlength=n)

    for d, lab in labels.items():
        t = lab["decision_time"]
        s = lab["status"]
        known = (s >= 0) & (s < 3)
        base = {
            "base_candidates": count(t[lab["take"]]),
            "base_entries": count(t[s >= -1]),
            "base_n": count(t[known]),
            "base_wins": count(t[s == 1]),
            "base_censored": count(t[s == -1]),
            "base_ambiguous": count(t[s == 3]),
        }
        b = cell(t[known])
        m = np.bincount(b, minlength=n * 6)
        rate = np.bincount(b, weights=(s[known] == 1), minlength=n * 6) / np.maximum(m, 1)
        for k in range(4):
            valid = rows[(rows.k == k) & (rows.side == d) & rows.status.isin([0, 1, 2])]
            at = valid.decision_time
            if not m[cell(at)].all():
                raise ValueError("Alerte sans strate témoin")
            pieces.append(
                pd.DataFrame(
                    dict(
                        year=year,
                        side=d,
                        k=k,
                        day=dates * DAY,
                        **base,
                        n=count(at),
                        wins=count(at[valid.status == 1]),
                        matched=count(at, rate[cell(at)]),
                    )
                )
            )
    both = pd.concat(pieces, ignore_index=True)
    total = both.drop(columns="side").groupby(["year", "k", "day"], as_index=False).sum().assign(side=0)
    return pd.concat([both, total], ignore_index=True)


def ratio(a, b):
    return float(a / b) if b else np.nan


def summary(rows, daily, labs, year):
    totals = []
    for (side, k), block in daily.groupby(["side", "k"], sort=True):
        a = rows[(rows.k == k) & ((rows.side == side) if side else True)]
        known = a[a.status.isin([0, 1, 2])]
        real = a[a.executed == 1].sort_values("exit_time")
        counts = block.sum()
        n, w, inconclusive, cens = len(known), int(counts.wins), sum(a.status == 3), sum(a.status == -1)
        eligible = int(a.executable.sum())
        if counts.n != n or eligible != n + inconclusive + cens or w != sum(known.status == 1):
            raise AssertionError("Dénominateurs non additifs")
        if counts.base_entries != counts.base_n + counts.base_censored + counts.base_ambiguous:
            raise AssertionError("Référence non additive")
        precision = ratio(w, n)
        base = ratio(counts.base_wins, counts.base_n)
        matched = ratio(counts.matched, n)
        if len(real):
            line = np.r_[0.0, real.net.cumsum().to_numpy()]
        else:
            line = np.zeros(1)
        catalog = int(a.large.sum())
        detected = int(a.timely.sum())
        n_episodes = sum(
            np.count_nonzero((lab["status"] == 1) & (lab["fill_time"] == lab["episode"]))
            for d, lab in labs.items()
            if not side or d == side
        )
        hit = a[a.status == 1][["episode", "side"]].drop_duplicates()
        fill = a[a.executable == 1]
        totals.append(
            dict(
                year=year,
                side=side,
                k=k,
                days=len(block),
                triggers=len(a),
                alerts=a.alert.sum(),
                executable=eligible,
                resolved=n,
                wins=w,
                adverse=sum(a.status == 2),
                expired=sum(a.status == 0),
                ambiguous=inconclusive,
                censored=cens,
                cancelled=len(a) - a.alert.sum(),
                unknown_fill=a.alert.sum() - eligible,
                precision=precision,
                precision_low=ratio(w, n + inconclusive),
                precision_high=ratio(w + inconclusive, n + inconclusive),
                all_lower=ratio(w, eligible),
                all_upper=ratio(w + inconclusive + cens, eligible),
                base=base,
                lift=precision - base,
                base_matched=matched,
                lift_matched=precision - matched,
                base_candidates=counts.base_candidates,
                base_entries=counts.base_entries,
                base_n=counts.base_n,
                base_wins=counts.base_wins,
                base_censored=counts.base_censored,
                base_ambiguous=counts.base_ambiguous,
                fp_week=(n - w) * 7 / len(block),
                catalog=catalog,
                detected=detected,
                recall=ratio(detected, catalog),
                episode_catalog=n_episodes,
                episode_detected=len(hit),
                episode_recall=ratio(len(hit), n_episodes),
                trades=len(real),
                refused=eligible - len(real),
                portfolio_detected=real.timely.sum(),
                portfolio_resolved=real.status.isin([0, 1, 2]).sum(),
                portfolio_wins=sum(real.status == 1),
                median_delay=fill.delay_minutes.median(),
                max_delay=fill.delay_minutes.max(),
                max_recoil=fill.drawdown.max(),
                net=line[-1],
                net_day=line[-1] / len(block),
                max_drawdown=(np.maximum.accumulate(line) - line).max(),
                exposure_minutes=real.bars.sum(),
                **{
                    f"net_day_fee_{fee}": (real.gross.sum() - len(real) * fee) / len(block)
                    for fee in (0, 50, 100, 200)
                },
            )
        )
    return pd.DataFrame(totals)


def bootstrap(values, starts, block):
    """Somme, sur blocs circulaires appariés, avec dernier bloc tronqué."""
    n = len(values)
    m, r = divmod(n, block)
    c = np.r_[0.0, np.cumsum(np.r_[values, values[:block]])]
    result = (c[starts[:, :m] + block] - c[starts[:, :m]]).sum(axis=1)
    if r:
        result += c[starts[:, m] + r] - c[starts[:, m]]
    return result


def contrast(daily):
    year = int(daily.year.iloc[0])
    days = daily.day.nunique()
    rows = []
    for block in (28, 56):
        rng = np.random.default_rng([22042, year, block])
        starts = rng.integers(days, size=(REPS, (days + block - 1) // block))
        for (side, k), f in daily.groupby(["side", "k"], sort=True):
            f = f.sort_values("day")
            n = f.n.sum()
            b = f.base_n.sum()
            w = f.wins.sum()
            valid = days >= 2 * block and n >= 10 and 0 < w < n and b > 0
            if valid:
                reps = {
                    col: bootstrap(f[col].to_numpy(), starts, block)
                    for col in ["n", "wins", "base_n", "base_wins", "matched"]
                }
                keep = (reps["n"] > 0) & (reps["base_n"] > 0)
                reps = {key: value[keep] for key, value in reps.items()}
            for ref in ("base", "base_matched"):
                base = ratio(f.base_wins.sum(), b) if ref == "base" else ratio(f.matched.sum(), n)
                effect = ratio(w, n) - base
                row = {
                    "year": year,
                    "k": k,
                    "side": side,
                    "block": block,
                    "reference": ref,
                    "n": n,
                    "wins": w,
                    "base_n": b,
                    "days": days,
                    "valid": 0,
                    "effect": effect,
                    "lo": np.nan,
                    "hi": np.nan,
                    "p": np.nan,
                }
                rows.append(row)
                if not valid:
                    continue
                sample = reps["wins"] / reps["n"] - (
                    reps["base_wins"] / reps["base_n"] if ref == "base" else reps["matched"] / reps["n"]
                )
                row["valid"] = len(sample)
                if len(sample) < REPS * 0.95 or np.ptp(sample) < 1.0e-12:
                    continue
                lo, hi = np.quantile(sample, [0.025, 0.975])
                p = (1 + np.count_nonzero(np.abs(sample - effect) >= abs(effect))) / (1 + len(sample))
                row.update(lo=lo, hi=hi, p=p)
    return rows


def examples(full):
    """Exemples narratifs choisis après coup. Les annotations originales n'ont pas de date."""
    past = full[full.k == 0].sort_values("confirm_time").copy()
    past["context_start_time"] = past.start_time.shift(2)
    past["context_start_price"] = past.start_price.shift(2)
    past["middle_time"] = past.start_time.shift(1)
    past["middle_price"] = past.start_price.shift(1)
    nested = (
        (past.side == 1)
        & (past.start_time == past.end_time.shift())
        & (past.start_time.shift() == past.end_time.shift(2))
    )
    nested &= (past.start_price.shift() - past.start_price).between(8000, 16000, inclusive="left")
    nested &= (
        (past.parent_id >= 0)
        & (past.parent_id == past.parent_id.shift(2))
        & (past.parent_id == past.parent_id.shift())
    )
    peaks = (
        (past.side == -1)
        & (past.start_time == past.end_time.shift())
        & (past.start_time.shift() == past.end_time.shift(2))
    )
    peaks &= (past.start_price - past.start_price.shift(2)).abs() <= 8000
    h4 = full[full.executable == 1].groupby("movement_id").size()
    routes = [
        (
            "18-22",
            0,
            past.loc[nested],
            "Reprise haussière après une correction de 8 000 à moins de 16 000, trois jambes contiguës de même parent 16 000.",
        ),
        (
            "2-3",
            0,
            past.loc[peaks],
            "Retournement baissier après deux sommets distants de 8 000 unités au plus, même segment.",
        ),
        (
            "4-5",
            1,
            past[(past.side == -1) & past.movement_id.isin(h4[h4 == 4].index)],
            "Vente après une H4 rouge entière, avec les trois délais H4 comparables.",
        ),
        (
            "1-2",
            0,
            past[past.side == 1],
            "Rebond haussier de 8 000 depuis un creux, entrée immédiate réalisable.",
        ),
    ]
    rows = []
    used = set()
    for route, k, cases, criterion in routes:
        candidates = full[
            (full.k == k)
            & (full.movement_id.isin(cases.movement_id))
            & ~full.movement_id.isin(used)
            & (full.year >= 2023)
        ]
        good = candidates[candidates.status == 1]
        bad = candidates[candidates.status.isin([0, 2])]

        def dist(a, b):
            return abs(a.consumed - b.consumed) / 16000 + abs(a.delay_minutes - b.delay_minutes) / 1440

        pairs = [(a, b) for a in good.itertuples() for b in bad.itertuples()]
        if not pairs:
            raise ValueError(f"Aucun couple observé pour {route}")
        pair = min(
            pairs, key=lambda pair: (pair[0].year != pair[1].year, dist(*pair), pair[0].id, pair[1].id)
        )
        for case, result in zip(pair, ("success", "failure"), strict=True):
            used.add(case.movement_id)
            context = cases[cases.movement_id == case.movement_id].iloc[0]
            multi = route in ("18-22", "2-3")
            rows.append(
                {
                    "route": route,
                    "result": result,
                    "criterion": criterion,
                    "distance": dist(*pair),
                    "id": case.id,
                    "movement_id": case.movement_id,
                    "k": k,
                    "side": case.side,
                    "decision_time": case.decision_time,
                    "fill_time": case.fill_time,
                    "parent_id": case.parent_id,
                    "status": case.status,
                    "context_start_time": context.context_start_time if multi else case.start_time,
                    "context_start_price": context.context_start_price if multi else case.start_price,
                    "middle_time": context.middle_time if multi else None,
                    "middle_price": context.middle_price if multi else None,
                }
            )
    return pd.DataFrame(rows).sort_values(
        "route", key=lambda x: x.str.split("-").str[0].astype(int), kind="stable"
    )


def alert_episodes(rows, year, days):
    """Union transitive de tous les suivis, sans sélection préalable sur le résultat."""
    summaries = []
    pieces = []
    for k, slice_ in rows.loc[rows.executable == 1].groupby("k"):
        for side in (-1, 1, 0):
            f = (slice_[slice_.side == side] if side else slice_).sort_values(["fill_time", "id"])
            if not len(f):
                continue
            event_id = groups(
                f.fill_time.astype("int64").to_numpy(),
                f.label_end.astype("int64").to_numpy(),
                np.ones(len(f), bool),
            )
            bins = f.assign(win=f.status.eq(1), unknown=f.status.eq(-1), tie=f.status.eq(3)).groupby(
                event_id
            )
            events = bins.agg(
                first_id=("id", "first"),
                first_status=("status", "first"),
                first=("fill_time", "min"),
                last=("label_end", "max"),
                alerts=("id", "size"),
                wins=("win", "sum"),
                unknown=("unknown", "sum"),
                ambiguous=("tie", "sum"),
                trades=("executed", "sum"),
                net=("net", "sum"),
                max_recoil=("drawdown", "max"),
                delay=("delay_minutes", "first"),
                timely=("timely", "sum"),
            )
            events["status"] = np.select(
                [events.wins > 0, events.unknown > 0, events.ambiguous > 0], [1, -1, 3], 0
            )
            w = sum(events.status == 1)
            wrong = sum(events.status == 0)
            n = w + wrong
            summaries.append(
                {
                    "year": year,
                    "side": side,
                    "k": k,
                    "days": days,
                    "alerts": len(f),
                    "episodes": len(events),
                    "wins": w,
                    "false": wrong,
                    "resolved": n,
                    "censored": sum(events.status == -1),
                    "ambiguous": sum(events.status == 3),
                    "precision": ratio(w, n),
                    "all_lower": w / len(events),
                    "all_upper": 1 - wrong / len(events),
                    "first_precision": ratio(
                        sum(events.first_status == 1), sum(events.first_status.isin([0, 1, 2]))
                    ),
                    "fp_week": wrong * 7 / days,
                    "median_delay": events.delay.median(),
                    "max_recoil": events.max_recoil.max(),
                    "trades": events.trades.sum(),
                    "net_day": events.net.sum() / days,
                }
            )
            pieces.append(events.assign(year=year, side=side, k=k))
    return pd.concat(pieces, ignore_index=True), pd.DataFrame(summaries)
