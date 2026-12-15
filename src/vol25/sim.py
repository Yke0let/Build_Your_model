"""Single-position M1 simulation. Quotes in price units; outcomes in frozen ATR."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit

from .events import _arrays

ENTRIES = ["immediate", "confirmation", "pullback", "invalidation", "abstain"]
EXITS = ["horizon", "target", "stop", "incident", "end"]
COLUMNS = [
    "decision_time",
    "fill_time",
    "exit_time",
    "side",
    "gross",
    "net",
    "entry_price",
    "exit_price",
    "spread_cost",
    "slippage_cost",
    "commission_cost",
    "holding_cost",
    "ambiguous",
    "reason",
    "scale",
    "size",
    "mae",
    "mfe",
    "resolved_by_ticks",
    "bars",
]


@njit(cache=True)
def _engine(
    t,
    p,
    u,
    valid,
    sig,
    spread,
    target,
    stop,
    horizon,
    entry,
    optimistic,
    latency,
    slippage,
    commission,
    holding,
    size,
    tick,
    pullback,
    waiting,
    rejected,
    tick_times,
    tick_quotes,
):
    rows = np.empty((len(t), 20))
    stats = np.zeros(6, np.int64)
    n = len(t)
    i = count = 0
    while i < n:
        d = sig[i]
        unit = u[i]
        if d == 0 or entry == 4:
            i += 1
            continue
        if not valid[i] or not np.isfinite(unit) or unit <= 0:
            stats[0] += 1
            i += 1
            continue
        if rejected[i]:
            stats[1] += 1
            i += 1
            continue
        # Signal at close of i, strict latency of at least one extra minute.
        k = i + 1 + latency
        if k >= n:
            stats[2] += 1
            break
        bad = False
        for j in range(i + 1, k + 1):
            if not valid[j] or t[j] != t[i] + (j - i) * 60:
                bad = True
                break
        if bad:
            stats[3] += 1
            i += 1
            continue
        if entry == 1 or entry == 3:
            move = d * (p[k - 1, 3] - p[i, 3])
            if (entry == 1 and move <= 0) or (entry == 3 and move <= -pullback * unit):
                stats[4] += 1
                i = k - 1
                continue
            # Confirmation known at close k-1; execute strictly later.
            k += 1
            if k >= n or not valid[k] or t[k] != t[k - 1] + 60:
                stats[3] += 1
                i = k - 1
                continue
        entry_bid = p[k, 0]
        limit_inside = False
        if entry == 2:
            limit = p[i, 3] - d * pullback * unit
            if tick > 0:
                limit = d * np.floor(d * limit / tick + 1e-9) * tick
            max_k = min(n, k + waiting)
            found = False
            while k < max_k and t[k] == t[i] + (k - i) * 60 and valid[k]:
                spread_in = spread[k] if d > 0 else 0.0
                traded = (p[k, 2] if d > 0 else p[k, 1]) + spread_in
                if d * (traded - limit) <= 0:
                    found = True
                    entry_bid = p[k, 0]
                    if d * (entry_bid + spread_in - limit) > 0:
                        limit_inside = True
                        entry_bid = limit - spread_in
                    break
                k += 1
            if not found:
                stats[5] += 1
                i = k - 1
                continue
        entry_quote = entry_bid + (spread[k] if d > 0 else 0.0)
        # Market slippage paid once per leg. A resting limit cannot slip past its price.
        paid_slip = 0.0 if entry == 2 else slippage * unit
        paid = entry_quote + d * paid_slip
        if tick > 0:
            paid = d * np.ceil(d * paid / tick - 1e-9) * tick
            paid_slip = d * (paid - entry_quote)
        take = paid + d * target * unit
        cut = paid - d * stop * unit
        if tick > 0:
            take = d * np.ceil(d * take / tick - 1e-9) * tick
            cut = d * np.floor(d * cut / tick + 1e-9) * tick
        reason = 0
        uncertain = resolved = False
        mae = mfe = 0.0
        exit_quote = entry_quote
        j = k
        while j < k + horizon:
            if j >= n or not valid[j] or t[j] != t[k] + (j - k) * 60:
                reason = 4 if j >= n else 3
                j -= 1
                break
            ask = spread[j] if d < 0 else 0.0
            exit_quote = p[j, 3] + ask
            first = p[j, 0] + ask
            high = (p[j, 1] if d > 0 else p[j, 2]) + ask
            low = (p[j, 2] if d > 0 else p[j, 1]) + ask
            hit = d * (high - take) >= 0
            loss = d * (low - cut) <= 0
            pending = j == k and limit_inside
            if not pending and d * (first - cut) <= 0:
                reason = 2
                exit_quote = first
                mae = max(mae, d * (paid - first))
                break
            if not pending and d * (first - take) >= 0:
                reason = 1
                exit_quote = first
                mfe = max(mfe, d * (first - paid))
                break
            # Full-bar excursions are bounds in the absence of ticks.
            mae = max(mae, d * (paid - low))
            mfe = max(mfe, d * (high - paid))
            if hit and (loss or pending):
                # Require an actual crossing in the bar, and wait for the limit fill.
                arrived = not pending
                for ti in range(
                    np.searchsorted(tick_times, t[j]), np.searchsorted(tick_times, t[j] + 60)
                ):
                    if not arrived:
                        offer = tick_quotes[ti, 1 if d > 0 else 0]
                        if d * (offer - entry_quote) > 0:
                            continue
                        arrived = True
                    quote = tick_quotes[ti, 0 if d > 0 else 1]
                    if d * (quote - cut) <= 0 or d * (quote - take) >= 0:
                        reason = 2 if d * (quote - cut) <= 0 else 1
                        exit_quote = quote if reason == 2 else take
                        resolved = True
                        break
                if resolved:
                    break
                uncertain = True
                # For a limit with no stop, ignore a high that could predate entry.
                hit = optimistic or (not loss and d * (exit_quote - take) >= 0)
            if hit or loss:
                reason = 1 if hit else 2
                exit_quote = take if hit else cut
                break
            if j == k + horizon - 1:
                break
            j += 1
        exit_paid = exit_quote - d * slippage * unit
        if tick > 0:
            exit_paid = d * np.floor(d * exit_paid / tick + 1e-9) * tick
        spread_cost = (spread[k] if d > 0 else spread[j]) / unit
        slip = (paid_slip + d * (exit_quote - exit_paid)) / unit
        duration = j - k + 1
        gross = d * (exit_quote - entry_quote) / unit + spread_cost
        net = gross - spread_cost - slip - commission - holding * duration
        row = rows[count]
        row[0], row[1], row[2], row[3] = t[i] + 60, t[k], t[j] + 60, d
        row[4], row[5], row[6], row[7] = gross * size, net * size, paid, exit_paid
        row[8], row[9], row[10], row[11] = (
            spread_cost * size,
            slip * size,
            commission * size,
            holding * duration * size,
        )
        row[12], row[13], row[14], row[15] = uncertain, reason, unit, size
        row[16], row[17], row[18], row[19] = mae / unit, mfe / unit, resolved, duration
        count += 1
        i = j + 1
    return rows[:count].copy(), stats


def simulate(
    df,
    signal,
    scale,
    cost=0.1,
    target=2.0,
    stop=1.0,
    horizon=60,
    entry="immediate",
    optimistic=False,
    *,
    latency=1,
    slippage=0.0,
    commission=0.0,
    holding=0.0,
    size=1.0,
    min_size=0.0,
    max_size=1.0,
    size_step=0.0,
    tick=0.0,
    point_size=None,
    pullback=0.25,
    pending_minutes=5,
    rejected=None,
    ticks=None,
    fast=True,
    source="rule",
):
    """Use one spread model only: scenario in ATR, or provider points with verified conversion.

    Ticks are optional complete bid/ask sequences with Unix-second time and stable row order.
    All monetary-looking parameters denote synthetic units. No live trading operations.
    """
    t, p, u, valid = _arrays(df, scale)
    sig = np.asarray(signal)
    if sig.shape != u.shape or not np.isin(sig, [-1, 0, 1]).all():
        raise ValueError("One signed signal per decision required")
    if entry not in ENTRIES or any(
        not isinstance(x, (int, np.integer)) or x < 1 for x in (horizon, latency, pending_minutes)
    ):
        raise ValueError("Bad entry policy or timing")
    values = [
        cost,
        target,
        stop,
        slippage,
        commission,
        holding,
        size,
        min_size,
        max_size,
        size_step,
        tick,
        pullback,
    ]
    if not np.isfinite(values).all() or min(values) < 0 or min(target, stop, size) <= 0:
        raise ValueError("Invalid price, risk or size")
    if size_step:
        size = np.floor(size / size_step + 1e-10) * size_step
    if not min_size <= size <= max_size or size <= 0:
        raise ValueError("Size outside contract bounds")
    if point_size is not None:
        if cost != 0 or point_size <= 0 or not np.isfinite(point_size):
            raise ValueError("For native spread, set cost=0 and verify point_size")
        spread = np.asarray(df.spread, float) * point_size
        valid &= np.isfinite(spread) & (spread >= 0)
    else:
        # Scenario spread is frozen at the decision. The engine handles it via
        # normalized round-trip commission, without importing a future scale.
        spread = np.zeros(len(df))
        commission += cost
    rejected = np.zeros(len(df), bool) if rejected is None else np.asarray(rejected, bool)
    if rejected.shape != u.shape:
        raise ValueError("One rejection flag per decision")
    times = np.empty(0, np.int64)
    quotes = np.empty((0, 2))
    if ticks is not None:
        times = ticks.time.to_numpy(dtype=np.int64)
        quotes = ticks[["bid", "ask"]].to_numpy(dtype=np.float64)
        if (
            np.any(np.diff(times) < 0)
            or np.any(quotes[:, 1] < quotes[:, 0])
            or not np.isfinite(quotes).all()
            or np.min(quotes, initial=1.0) <= 0
        ):
            raise ValueError("Invalid ordered ticks")
    engine = _engine if fast else _engine.py_func
    rows, stats = engine(
        t,
        p,
        u,
        valid,
        sig.astype(np.int8),
        spread,
        target,
        stop,
        horizon,
        ENTRIES.index(entry),
        optimistic,
        latency,
        slippage,
        commission,
        holding,
        size,
        tick,
        pullback,
        pending_minutes,
        rejected,
        times,
        quotes,
    )
    trades = pd.DataFrame(rows, columns=COLUMNS)
    for col in ("decision_time", "fill_time", "exit_time", "side", "bars"):
        trades[col] = trades[col].astype(np.int64)
    trades["reason"] = pd.Categorical.from_codes(trades.reason.astype(int), EXITS)
    for col in ("ambiguous", "resolved_by_ticks"):
        trades[col] = trades[col].astype(bool)
    trades["decision_id"] = trades.decision_time
    trades["source"] = source
    trades["scenario_cost"] = cost * size
    trades["commission_cost"] -= trades.scenario_cost
    trades.attrs["rejections"] = dict(
        zip(["invalid", "rejected", "end", "gap", "cancelled", "expired"], map(int, stats))
    )
    return trades


def diagnostics(trades, minutes):
    """Trade-level metrics. Rate statistics use calendar UTC days, including idle days in range."""
    y = trades.net.to_numpy()
    gains, losses = y[y > 0], -y[y < 0]
    equity = np.r_[0.0, y.cumsum()]
    dd = np.maximum.accumulate(equity) - equity
    duration = 0
    if len(y):
        t = np.r_[trades.fill_time.iloc[0], trades.exit_time.to_numpy()]
        previous_peak = np.maximum.accumulate(np.where(dd <= 0, t, t[0]))
        duration = int(np.max(np.where((dd[1:] > 0) | (dd[:-1] > 0), t[1:] - previous_peak[:-1], 0)))
    daily = np.zeros(max(1, int(np.ceil(minutes / 1440))))
    if len(y):
        days = (trades.exit_time.to_numpy() - 1) // 86400
        daily = np.bincount(days - days.min(), weights=y, minlength=len(daily))
    std = daily.std(ddof=1) if len(daily) > 1 else 0.0
    down = np.sqrt(np.mean(np.minimum(daily, 0) ** 2))
    return {
        "trades": len(y),
        "gross": float(trades.gross.sum()),
        "net": float(y.sum()),
        "expectancy": float(y.mean()) if len(y) else None,
        "net_per_day": float(y.sum() * 1440 / minutes) if minutes else None,
        "profit_factor": float(gains.sum() / losses.sum()) if len(losses) else None,
        "realized_ratio": float(gains.mean() / losses.mean()) if len(gains) and len(losses) else None,
        "exposure": float((trades.bars * trades["size"]).sum() / minutes) if minutes else None,
        "turnover": float(2 * trades["size"].sum()),
        "max_drawdown": float(dd.max()),
        "underwater_seconds": duration,
        "tail_01": float(np.quantile(y, 0.01)) if len(y) else None,
        "sharpe": float(daily.mean() / std * np.sqrt(365)) if std else None,
        "sortino": float(daily.mean() / down * np.sqrt(365)) if down else None,
        "ambiguous": int(trades.ambiguous.sum()),
        "ticks": int(trades.resolved_by_ticks.sum()),
        "rejections": trades.attrs["rejections"],
    }
