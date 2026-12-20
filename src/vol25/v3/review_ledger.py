"""Reconstitution indépendante, ligne par ligne, à partir des prix et des demandes archivées."""

import ast

import numpy as np
import pandas as pd
from numba import njit

from .paths import IDS, LIMIT, A, read

DAY = 86400


def eq(found, expected, label):
    np.testing.assert_allclose(
        np.asarray(found, dtype=float),
        np.asarray(expected, dtype=float),
        rtol=0,
        atol=1e-6,
        err_msg=label,
    )


def must(ok, label):
    if not np.all(ok):
        raise AssertionError(label)


@njit(cache=True)
def ledger(times, prices, decisions, lines, days, cost, carry):
    """Scanner M1 simple, positions réévaluées une à une, initialement à plat."""
    daily = np.zeros((len(days), 8))
    snapshots = np.zeros((len(decisions), 8))
    excursions = np.zeros((len(lines), 2))
    opened = np.full(4, -1, np.int64)
    trade = step = 0
    realized = peak = book = 0.0
    day = -1
    for i in range(len(times)):
        t = times[i]
        if i == 0 or t // 86400 != times[i - 1] // 86400:
            day += 1
            if day >= len(days) or days[day] != t // 86400 * 86400:
                raise ValueError("Journée absente ou mal alignée")
        daily[day, 0] += 1
        event = False
        for slot, j in enumerate(opened):
            if j < 0:
                continue
            start, end, direction, qty, price = lines[j]
            if i > 0:
                skipped = (t - times[i - 1]) / 60 - 1
                daily[day, 1] += qty * skipped
                daily[day, 2] += qty * skipped * carry / 1440
            if end < t:
                raise ValueError("Sortie sans prix")
            if end == t:
                excursions[j, 0] = max(excursions[j, 0], direction * (prices[i, 0] - price))
                excursions[j, 1] = max(excursions[j, 1], direction * (price - prices[i, 0]))
                realized += qty * (
                    direction * (prices[i, 0] - price) - cost - carry * (t - start) / 86400
                )
                opened[slot] = -1
                event = True
        if trade < len(lines) and lines[trade, 0] == t:
            if lines[trade, 1] <= t:
                raise ValueError("Durée nulle")
            idx = -1
            for slot, j in enumerate(opened):
                if j < 0:
                    idx = slot
                elif lines[j, 2] != lines[trade, 2]:
                    raise ValueError("Couverture de sens opposés")
            if idx < 0:
                raise ValueError("Plus de quatre lignes")
            opened[idx] = trade
            daily[day, 2] += cost * lines[trade, 3]
            event = True
            trade += 1
        if event:
            value = realized
            for j in opened:
                if j >= 0:
                    start, end, direction, qty, price = lines[j]
                    value += qty * (
                        direction * (prices[i, 0] - price) - cost - carry * (t - start) / 86400
                    )
            peak = max(peak, value)
            daily[day, 3] = max(daily[day, 3], peak - value)
            daily[day, 4] = 1
        book = realized
        average = size = side = n = 0.0
        for j in opened:
            if j < 0:
                continue
            start, end, direction, qty, price = lines[j]
            n += 1
            side = direction
            size += qty
            average += qty * price
            excursions[j, 0] = max(
                excursions[j, 0], direction * (prices[i, 1 if direction > 0 else 2] - price)
            )
            excursions[j, 1] = max(
                excursions[j, 1], direction * (price - prices[i, 2 if direction > 0 else 1])
            )
            book += qty * (direction * (prices[i, 3] - price) - cost - carry * (t + 60 - start) / 86400)
        if size > 1.000000000001:
            raise ValueError("Exposition hors budget")
        daily[day, 1] += size
        daily[day, 2] += size * carry / 1440
        peak = max(peak, book)
        if n > 0:
            daily[day, 3] = max(daily[day, 3], peak - book)
        daily[day, 7] = max(daily[day, 7], daily[day, 3], peak - book)
        if step < len(decisions) and decisions[step] == t + 60:
            snapshots[step, 0] = prices[i, 3]
            snapshots[step, 1] = realized
            snapshots[step, 2] = book - realized
            snapshots[step, 3] = book
            snapshots[step, 4] = side
            snapshots[step, 5] = size
            snapshots[step, 6] = average / size if n > 0 else 0
            snapshots[step, 7] = n
            step += 1
        if i == len(times) - 1 and n > 0:
            for j in opened:
                if j >= 0 and lines[j, 1] != t + 60:
                    raise ValueError("Reliquat terminal")
            realized = book
            daily[day, 4] = 1
        daily[day, 5] = book
        daily[day, 6] = realized
    if step != len(decisions) or trade != len(lines) or day + 1 != len(days):
        raise ValueError("Journal tronqué")
    return daily, snapshots, excursions


def check_fills(times, prices, dec, orders, lines, baskets, transitions, cost, carry, latency):
    if not len(orders):
        must(not len(lines) and not len(baskets) and not len(transitions), "Portefeuille sans ordre")
        return
    o = orders[orders.status == "filled"].copy()
    must(orders.status.isin(["filled", "cancelled"]), "Ordre en suspens")
    eq(orders.order_id, np.arange(1, len(orders) + 1), "Identifiants ordres")
    eq(orders.send_time, orders.t, "Date envoi")
    must(o.fill_time < LIMIT, "Date de remplissage réservée")
    must(o.fill_time.is_monotonic_increasing, "Ordres désynchronisés")
    emergency = o.reason.isin(["gap", "boundary"])
    eq(o.fill_time, o.t + (~emergency) * 60 * latency, "Latence")
    eq(o.fill_time, o.due, "Échéance")
    boundary = o.reason.eq("boundary")
    off = np.searchsorted(times, o.fill_time)
    must(np.array_equal(boundary.to_numpy(), off == len(times)), "Borne")
    eq(o.loc[boundary, "price"], prices[-1, 3], "Prix de liquidation terminale")
    eq(times[off[~boundary]], o.loc[~boundary, "fill_time"], "Date de négociation")
    eq(prices[off[~boundary], 0], o.loc[~boundary, "price"], "Prix d’ouverture")
    if emergency.any():
        gaps = off[o.reason == "gap"]
        must((times[gaps] - times[gaps - 1]) > 60, "Sortie pour trou inexistant")
    booked = o[~emergency]
    q = dec.set_index("t").loc[booked.t]
    eq(booked.order_id, q.order_id, "Décision non liée")
    must(booked.action.to_numpy() == q.action.to_numpy(), "Action non liée")
    enter = o[~o.action.isin(["REDUCE", "CLOSE_ALL"])]
    close = o[o.action.isin(["REDUCE", "CLOSE_ALL"])]
    must(np.array_equal(enter.order_id.to_numpy(), lines.order_id.to_numpy()), "Ordre répété")
    eq(enter.price, lines.entry_price, "Entrée ligne")
    eq(enter.qty, lines.qty, "Taille ligne")
    eq(enter.side, lines.side, "Direction ligne")
    eq(enter.fill_time, lines.fill_time, "Exécution ligne")
    eq(enter.fees, lines.qty * cost, "Coût unique")
    eq(close.fees, 0.0, "Double coût")
    eq(close.qty, lines.groupby("exit_order_id").qty.sum(), "Liquidation partielle")
    match = close.set_index("order_id").loc[lines.exit_order_id]
    eq(match.price, lines.exit_price, "Sortie ligne")
    eq(match.fill_time, lines.exit_time, "Date de sortie ligne")
    eq(match.basket_id, lines.basket_id, "Panier liquidé")
    eq(lines.gross, (lines.exit_price - lines.entry_price) * lines.qty * lines.side, "Brut")
    eq(lines.fees, lines.qty * (cost + carry * (lines.exit_time - lines.fill_time) / DAY), "Frais")
    eq(lines.net, lines.gross - lines.fees, "Net")
    eq(lines.given_back, lines.qty * lines.mfe - lines.gross, "Gain rendu")
    eq(lines.crossed.astype(float), np.rint(lines.mfe * 100) > 1600000, "Seuil strict")
    grouped = lines.groupby("basket_id")
    eq(baskets.basket_id, np.arange(1, len(baskets) + 1), "Identifiants paniers")
    eq(baskets.exit_time, grouped.exit_time.max(), "Liquidation")
    eq(baskets.fill_time, grouped.fill_time.min(), "Première entrée")
    must(baskets.fill_time.values[1:] > baskets.exit_time.values[:-1], "Chevauchement ou simultanéité")
    eq(baskets.adds, grouped.size() - 1, "Ajouts")
    eq(baskets.opening, baskets.net.cumsum() - baskets.net, "Solde initial")
    eq(
        baskets.exposure,
        ((lines.exit_time - lines.fill_time) * lines.qty / 60).groupby(lines.basket_id).sum(),
        "Quantité × minutes",
    )
    for c in ["fees", "gross", "net"]:
        eq(baskets[c], grouped[c].sum(), c)
    if not len(transitions):
        return
    x = transitions
    must(not x.duplicated(["transition_id", "decision_time"]).any(), "Réévaluation répétée")
    eq(
        x.liquidation_time,
        baskets.set_index("basket_id").loc[x.basket_id, "exit_time"],
        "Temps liquidation",
    )
    must(x.decision_time > x.liquidation_time, "Réanalyse prématurée")
    d = dec.set_index("t").loc[x.decision_time]
    eq(d.exposure, 0.0, "Réanalyse pendant exposition")
    eq(d.signal, x.signal, "Signal modifié")
    eq(d.p, x.p, "Filtre modifié")
    rev = x.loc[x.action == "REVERSE"]
    must(rev.event.eq("special") & rev.signal.eq(-rev.side), "Inversion injustifiée")
    placed = x[x.fill_time.notna()]
    eq(placed.fill_time, placed.liquidation_time + 60 * placed.delay_minutes, "Délai")
    nxt = baskets.set_index("basket_id").loc[placed.next_basket_id]
    eq(nxt.fill_time, placed.fill_time, "Entrée de transition")
    eq(nxt.net, placed.net, "Net de transition")
    eq(nxt.fees, placed.fees, "Frais de transition")


def check_rules(dec, orders, policy, times):
    # Contrôle par une seconde machine à états aux seules décisions archivées.
    gaps = times[1:][np.diff(times) > 60]
    latest = lastsig = continuation = 0
    suspended = False
    previous = 0
    positions = orders[
        orders.action.str.startswith(("BUY", "SELL", "REVERSE", "ADD")) & orders.status.eq("filled")
    ]
    fills = positions.fill_time.to_numpy()
    for row in dec.itertuples():
        t, d = row.t, row.side
        if np.searchsorted(gaps, t) != np.searchsorted(gaps, latest):
            lastsig = continuation = 0
        if not d:
            suspended = False
        if row.suspended != suspended and d:
            raise AssertionError(f"Réarmement {policy} {t}")
        expected = "WAIT" if not d else "HOLD"
        if row.event != "ordinary":
            if d or row.t % 14400 != 120:
                raise AssertionError("Occasion spéciale non admissible")
            if row.signal == -previous and row.signal and row.p > 0.33:
                expected = "REVERSE"
        elif not d:
            if row.signal and row.signal != lastsig and row.p > 0.33:
                expected = "BUY" if row.signal == 1 else "SELL"
        elif row.basket_net <= -8000 or row.drawdown >= 12000 or row.age >= 42 * 1440 or row.trend == -d:
            expected = "CLOSE_ALL"
        elif row.local == -d:
            if not suspended and policy[1] != "M":
                expected = "CLOSE_ALL"
            suspended = True
        else:
            recovery = suspended and row.resume == d
            suspended = suspended and not recovery
            fresh = recovery or (row.continuation == d and continuation != d)
            if fresh and not suspended and policy[0] != "N":
                fill = fills[np.searchsorted(fills, t) - 1]
                if (
                    t >= fill + 28740
                    and row.lines < 4
                    and row.risk <= 8000
                    and row.edge > 0
                    and (policy[0] == "F" or row.p > 0.33)
                ):
                    expected = "ADD_BUY" if d == 1 else "ADD_SELL"
        if row.action != expected:
            raise AssertionError(f"{t} {policy} {row.action} au lieu de {expected}")
        if d:
            previous = d
        if row.event == "ordinary":
            continuation = row.continuation
        lastsig = row.signal
        latest = t


def check_account(scenario, ts, prices, frames, options=None, strict=False, drawdowns=None):
    opts = options or {}
    cost = opts.get("spread", 100) + opts.get("commission", 0) + 2 * opts.get("slippage", 0)
    carry = opts.get("carry", 0)
    dec, orders, lines, baskets, trans, daily = frames
    lines = lines.sort_values("fill_time", kind="stable").reset_index(drop=True)
    policy = daily.policy.iloc[0]
    must(not dec.t.duplicated().any(), "Décision doublonnée")
    must(not daily.day.duplicated().any(), "Journée doublonnée")
    check_fills(ts, prices, dec, orders, lines, baskets, trans, cost, carry, opts.get("latency", 1))
    if strict:
        check_rules(dec, orders, policy, ts)
        enter = dec.action.isin(["BUY", "SELL", "REVERSE"])
        must(dec.loc[enter, "p"] > 0.33, "Filtre manquant")
        risk = np.maximum(0, -dec.basket_net) + 8000 * dec.exposure
        eq(dec.risk_now, risk, "Budget actuel")
        eq(dec.risk, risk + 2000, "Budget après ligne")
        must(dec.loc[dec.action.str.startswith("ADD"), "risk"] <= 8000, "Ajout au-delà du risque")
    arr = lines[["fill_time", "exit_time", "side", "qty", "entry_price"]].to_numpy(float)
    d, s, m = ledger(
        ts,
        prices,
        dec.t.to_numpy("i8"),
        np.ascontiguousarray(arr),
        daily.day.to_numpy("i8"),
        cost,
        carry,
    )
    if scenario == "main" and drawdowns is not None:
        drawdowns.append(
            daily[["day", "date", "policy", "drawdown"]].assign(
                drawdown_calendar=d[:, 7], drawdown_active=d[:, 3], delta=d[:, 7] - d[:, 3]
            )
        )
    d[:, 3] = d[:, 7]
    cols = ["minutes", "exposure", "fees", "drawdown", "traded", "end_value"]
    eq(d[:, :6], daily[cols].to_numpy(float), "Grand livre quotidien " + scenario)
    eq(np.diff(np.r_[0, d[:, 6]]), daily.realized, "Réalisé")
    eq(np.diff(np.r_[0, d[:, 5] - d[:, 6]]), daily.latent, "Variation latente")
    eq(np.diff(np.r_[0, d[:, 5]]), daily.net, "Variation nette")
    eq(d[:, 0] == 1440, daily.complete, "Jour complet")
    fields = ["price", "realized", "latent", "equity", "side", "exposure", "avg_price", "lines"]
    eq(s, dec[fields].fillna(0).to_numpy(float), "État avant décision")
    eq(m, lines[["mfe", "mae"]].to_numpy(float), "Excursions")
    return {
        "scenario": scenario,
        "policy": policy,
        "rows": len(ts),
        "decisions": len(dec),
        "orders": len(orders),
        "lines": len(lines),
        "baskets": len(baskets),
        "days": len(daily),
        "transitions": len(trans),
        "net": d[-1, 5],
        "error": np.max(abs(d[:, 5] - daily.end_value.to_numpy())),
        "rules_checked": strict,
    }


def accounts(b, include_variants=True, drawdowns=None):
    ts = b.time.to_numpy("i8")
    price = np.ascontiguousarray(b[["open", "high", "low", "close"]].to_numpy(float))
    names = ["decisions", "orders", "lines", "baskets", "transitions", "daily"]
    paths = [A / "main", A / "pilot", *sorted((A / "pilot/isolated").glob("*"))]
    for root in paths:
        frames = [pd.read_parquet(root / (key + ".parquet")) for key in names]
        for policy in IDS:
            rows = [frame[frame.policy == policy].reset_index(drop=True) for frame in frames]
            if root == A / "main":
                left = 0
                right = len(ts)
            else:
                daily = rows[-1]
                left = np.searchsorted(ts, daily.iloc[0].day)
                left += 1440 - int(daily.iloc[0].minutes)
                right = left + int(daily.minutes.sum())
            yield check_account(
                str(root.relative_to(A)),
                ts[left:right],
                price[left:right],
                rows,
                strict=True,
                drawdowns=drawdowns,
            )
    if include_variants:
        for root in [*sorted((A / "variants").glob("*")), *sorted((A / "sequential").glob("*"))]:
            if not (root / "daily.parquet").exists():
                continue
            opts = (
                ast.literal_eval(read(root / "report.json")["settings"])
                if root.parent.name == "variants"
                else {}
            )
            rows = [pd.read_parquet(root / (key + ".parquet")) for key in names]
            yield check_account(str(root.relative_to(A)), ts, price, rows, opts)
