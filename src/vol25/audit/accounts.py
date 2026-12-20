"""Audit comptable V2.2. Aucun ajustement, uniquement des actions archivées."""

import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from vol25.core import RESERVED, atomic, epoch, save, sha, table
from vol25.v2.portfolio import _potential, shifted
from vol25.v2.portfolio_engine import (
    ACTIONS,
    FEE,
    FIELDS,
    HORIZON,
    REASONS,
    TARGET,
    Tape,
    confirm,
    ledger,
)
from vol25.v2.runner import Campaign
from vol25.v2.units import exact
from vol25.validation import holm

ROOT = Path("artifacts/v2_16000")
OUT = ROOT / "audit_attribution/accounts"
PROTOCOL = Path("docs/audit_attribution/PROTOCOLE.md")
KEYS = [
    ("smoke", 2022, 42),
    ("research", 2023, 42),
    ("research", 2023, 137),
    ("research", 2024, 42),
    ("research", 2024, 137),
]
EXPECTED = {
    (2023, 42): (87, 13, 5, -789.53),
    (2023, 137): (87, 14, 5, -784.33),
    (2024, 42): (88, 14, 10, -374.39),
    (2024, 137): (78, 15, 5, -646.73),
}
DAY = 86400


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def csv(path, x):
    atomic(path, lambda p: x.to_csv(p, index=False, float_format="%.14g"))


def verify_inputs():
    paths = []
    proto = PROTOCOL.with_suffix(".sha256")
    for checksum in (proto, Path("docs/v2_16000/LIVRAISON.sha256")):
        for line in checksum.read_text().splitlines():
            digest, file = line.split("  ", 1)
            if file == str(PROTOCOL) or file.endswith("/.checkpoints/portfolio.json"):
                require(sha(Path(file)) == digest, file)
                paths.append(Path(file))
    require(PROTOCOL in paths, "Protocole non vérifié")
    for profile in ("smoke", "research"):
        marker = ROOT / profile / ".checkpoints/portfolio.json"
        require(marker in paths, str(marker))
        record = json.loads(marker.read_text())
        for path, expected in {**record["outputs"], **record["key"]["inputs"]}.items():
            if expected == "dir":
                continue
            if not (
                "/portfolio/" in path
                or path.endswith(
                    ("signals.parquet", "decisions.parquet", "bars.parquet", ".py", "protocole.json")
                )
                or "/splits/" in path
            ):
                continue
            if path.endswith((".zip", "_rewards.parquet")):
                continue
            require(sha(Path(path)) == expected, path)
            paths.append(Path(path))
    return [*sorted(set(paths)), proto, Path(__file__)]


@njit(cache=True)
def excursion_times(t, p, starts, ends, exits, sides, gross):
    """Bornes OHLC et prix d'ouverture après la latence, séparés du suivi postérieur."""
    n = len(t)
    run = np.empty(n, np.int64)
    run[-1] = n
    for i in range(n - 2, -1, -1):
        run[i] = run[i + 1] if t[i + 1] - t[i] == 60 else i + 1
    result = np.full((len(starts), 10), -1, np.int64)
    for k in range(len(starts)):
        a, b, d = starts[k], ends[k], sides[k]
        px = p[a, 0]
        # L'ordre de sortie peut être décidé après la première barre tenue, servi à a+2.
        best = gross[k]
        when = exits[k]
        first = exits[k] if best > TARGET else -1
        for j in range(a + 2, min(b + 1, run[a])):
            change = d * (p[j, 0] - px)
            if change > best or (change == best and t[j] < when):
                best, when = change, t[j]
            if change > TARGET and result[k, 0] < 0:
                result[k, 0] = t[j]
                first = t[j]
        result[k, 1] = first
        result[k, 2] = best - FEE
        result[k, 3] = when
        # Ne compter que les barres entières dès la sortie. Jamais de saut de trou.
        start = b + int(exits[k] != t[b])
        stop = min(run[a], a + HORIZON)
        result[k, 4] = 0 if stop == a + HORIZON else (1 if stop < n else 2)
        result[k, 5] = t[stop - 1] + 60
        if start >= stop:
            continue
        result[k, 6] = stop - start
        peak = -(2**60)
        for j in range(start, stop):
            hi = d * (p[j, 1 if d == 1 else 2] - px)
            if hi > peak:
                peak = hi
                result[k, 8] = t[j] + (0 if hi == d * (p[j, 0] - px) else 60)
            if hi > TARGET and result[k, 9] < 0:
                result[k, 9] = t[j] + (0 if d * (p[j, 0] - px) > TARGET else 60)
        result[k, 7] = peak
    return result


def enrich(tr, tape, year, seed):
    tr = tr.copy()
    tr["id"] = [f"{year}-{seed}-{i}" for i in tr.index]
    tr["year"], tr["seed"] = year, seed
    tr["crossed"] = tr.first_target.ge(0)
    tr["realized"] = exact(tr.net) > TARGET
    tr["best_net"] = (exact(tr.mfe) - FEE) / 100
    outputs = excursion_times(
        tape.t,
        tape.p,
        tr.a.to_numpy(),
        tr.b.to_numpy(),
        tr.exit_time.to_numpy(),
        tr.side.to_numpy(),
        exact(tr.gross),
    )
    (
        tr["first_market_time"],
        tr["first_exec_time"],
        best,
        tr["best_exec_time"],
        reason,
        tr["post_end"],
        count,
        peak,
        tr["post_peak_time"],
        tr["post_first_target"],
    ) = outputs.T
    tr["best_exec_net"] = best / 100
    tr["post_peak"] = np.where(count > 0, peak / 100, np.nan)
    tr["post_best_net"] = np.where(count > 0, (peak - FEE) / 100, np.nan)
    tr["post_minutes"] = count.clip(min=0)
    tr["post_reason"] = np.array(["horizon", "gap", "boundary"])[reason]
    require((tr.best_exec_net <= tr.best_net).all(), "Ouverture hors MFE")
    require((~tr.realized | tr.crossed).all(), "Gain strict sans franchissement")
    require(tr.crossed.eq(exact(tr.mfe) > TARGET).all(), "Franchissement et MFE incompatibles")
    return tr


def bridge(tape, signals, portfolio):
    """Reconstituer toutes les instructions de l'archive à partir des journaux gelés."""
    t = tape.t
    n = len(t)
    for key in signals.columns:
        yield key, signals[key].to_numpy(), "hold", {}
    for delay in (1, 7, 28):
        yield f"shift_{delay}d", shifted(t, tape.signal, delay), "hold", {}
    for width in (1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30, 240):
        for kth in (1, 2, 3):
            sig, origin = confirm(t, tape.p, tape.signal, width, kth)
            yield (
                f"entry_{'H4' if width == 240 else 'M' + str(width)}_{kth}",
                sig,
                "hold",
                {"triggers": origin},
            )
    sig, origin = confirm(t, tape.p, tape.signal, 0, 1)
    yield "entry_pullback", sig, "hold", {"triggers": origin}
    with np.load(portfolio / "exit_policy.npz") as data:
        policy = data["parameters"]
    q = pd.read_parquet(portfolio / "transition.parquet")
    cmd = np.zeros((n, 3), np.int8)
    i = np.searchsorted(t + 60, q.decision_time)
    np.testing.assert_array_equal(t[i] + 60, q.decision_time)
    cmd[i, q.side.to_numpy() + 1] = q.close.to_numpy()
    exits = [
        ("hold", "hold", {}),
        ("target", "target", {}),
        ("trailing", "trailing", {}),
        ("reverse", "reverse", {}),
        ("target_high", "target_high", {}),
        ("policy", "policy", {"policy": policy}),
        ("transition", "model", {"commands": cmd}),
        ("time24", "hold", {"horizon": 1441}),
    ]
    rl = pd.read_parquet(portfolio / "rl_actions.parquet")
    i = np.searchsorted(t + 60, rl.decision_time)
    np.testing.assert_array_equal(t[i] + 60, rl.decision_time)
    for name in ("dqn", "ppo"):
        sig = np.zeros(n, np.int8)
        sig[i] = rl[name + "_flat"]
        cmd = np.zeros((n, 3), np.int8)
        cmd[i, 0] = rl[name + "_short"] != -1
        cmd[i, 2] = rl[name + "_long"] != 1
        exits.append((name, "model", {"commands": cmd}))
        yield "portfolio_" + name, sig, "model", {"commands": cmd}
    # L'entrée imposée est le sous-ensemble accepté par la politique de référence.
    base = pd.read_parquet(
        portfolio / "trades.parquet", columns=["decision", "side"], filters=[("name", "=", "consensus")]
    )
    ref = np.zeros(n, np.int8)
    ref[base.decision] = base.side
    for name, kind, opts in exits:
        yield "fixed_" + name, ref, kind, opts
        if name not in ("hold", "target_high", "dqn", "ppo"):
            yield "portfolio_" + name, tape.signal, kind, opts
    best = json.loads((portfolio / "simple.json").read_text())["selected"]
    yield (
        "portfolio_selected",
        np.zeros(n, np.int8) if best == "abstain" else tape.signal,
        "hold" if best == "abstain" else best,
        {},
    )


def check_book(tape, tr):
    """Tests directs de la chronologie, des prix et de la comptabilité au centième."""
    t, p = tape.t, tape.p
    a, b, d = tr.a.to_numpy(), tr.b.to_numpy(), tr.side.to_numpy()
    np.testing.assert_array_equal(t[tr.decision] + 60, tr.decision_time)
    np.testing.assert_array_equal(tr.decision + 2, a)
    np.testing.assert_array_equal(t[a], tr.fill_time)
    np.testing.assert_array_equal(t[a], tr.decision_time + 60)
    np.testing.assert_array_equal(tr.bars * 60, tr.exit_time - tr.fill_time)
    np.testing.assert_array_equal(tr.exit_decision_time, np.where(tr.order >= 0, t[tr.order] + 60, -1))
    require(tr.exit_time.between(t[b], t[b] + 60).all(), "Liquidation hors barre")
    require(tr.exit_time.lt(RESERVED).all(), "Période non admise")
    require((tr.trigger_time <= tr.decision_time).all(), "Alerte tardive")
    require(
        (
            tr.first_target.le(tr.exit_time) & (tr.first_target.lt(0) | tr.first_target.ge(tr.fill_time))
        ).all(),
        "Chronologie de la cible",
    )
    require(
        (tr.groupby("name").fill_time.shift(-1).fillna(RESERVED) > tr.exit_time).all(),
        "Collision de positions",
    )
    np.testing.assert_array_equal(exact(tr.entry_price), p[a, 0])
    gross = d * (exact(tr.exit_price) - p[a, 0])
    np.testing.assert_array_equal(gross, exact(tr.gross))
    np.testing.assert_array_equal(gross - FEE, exact(tr.net))
    np.testing.assert_allclose(tr.given_back, tr.mfe - tr.gross, atol=1e-8)
    at_open = tr.exit_time.to_numpy() == t[b]
    np.testing.assert_array_equal(exact(tr.exit_price)[at_open], p[b[at_open], 0])
    closed = tr.reason.isin(["boundary", "horizon"]).to_numpy()
    np.testing.assert_array_equal(exact(tr.exit_price)[closed], p[b[closed], 3])
    np.testing.assert_array_equal(
        np.where(
            tr["first"] >= 0,
            t[tr["first"]] + np.where(d * (p[tr["first"], 0] - p[a, 0]) > TARGET, 0, 60),
            -1,
        ),
        tr.first_target,
    )


def reconstruct(tape, signals, portfolio, tr, results):
    n = len(tape.t)
    default = np.arange(n)
    cmds = np.zeros((n, 3), np.int8)
    params = np.empty((0, 5))
    seen = set()
    for name, sig, kind, opts in bridge(tape, signals, portfolio):
        require(name not in seen, name)
        seen.add(name)
        ref = tr.loc[tr.name.eq(name)]
        origin = opts.get("triggers", default)
        rows, rejected = ledger(
            tape.t,
            tape.p,
            tape.probs,
            np.ascontiguousarray(sig, dtype=np.int8),
            origin,
            ACTIONS[kind],
            opts.get("commands", cmds),
            opts.get("policy", params),
            opts.get("horizon", HORIZON),
        )
        require(rejected == results.loc[name, "rejected"], f"Rejets {name}")
        require(len(rows) == len(ref), f"Nombre de lignes {name}")
        np.testing.assert_array_equal(ref.trigger_time, tape.t[origin[rows[:, 0]]] + 60)
        for j, key in enumerate(FIELDS):
            if key == "reason":
                np.testing.assert_array_equal(np.asarray(REASONS)[rows[:, j]], ref.reason)
            else:
                val = (
                    exact(ref[key])
                    if key in ("gross", "mfe", "mae", "drawdown")
                    else ref[key].to_numpy()
                )
                np.testing.assert_array_equal(val, rows[:, j], err_msg=f"{name}/{key}")
    require(seen == set(results.index), "Politique absente")


def totals(x, days):
    hit = x.crossed.to_numpy()
    gain = x.realized.to_numpy()
    cross_only = int((hit & ~gain).sum())
    net_only = int((gain & ~hit).sum())
    both = int((gain & hit).sum())
    net = exact(x.net).sum() / 100
    return {
        "days": days,
        "trades": len(x),
        "crossed": int(hit.sum()),
        "realized": int(gain.sum()),
        "both": both,
        "cross_only": cross_only,
        "net_only": net_only,
        "neither": int((~hit & ~gain).sum()),
        "gross": exact(x.gross).sum() / 100,
        "cost": len(x) * FEE / 100,
        "net": net,
        "net_per_day": net / days,
        "retention": both / hit.sum() if hit.any() and not net_only else np.nan,
        "never_cross_net": exact(x.net[~hit]).sum() / 100,
        "never_cross_losses": exact(x.net[(~hit) & (x.net < 0)]).sum() / 100,
        "never_cross_loss_count": int(((~hit) & (x.net < 0)).sum()),
        "crossed_net": exact(x.net[hit]).sum() / 100,
        "market_crossed": int(x.first_market_time.ge(0).sum()),
        "observed_exit_crossed": int(x.first_exec_time.ge(0).sum()),
        "post_target_without_cross": int((x.post_first_target.ge(0) & ~hit).sum()),
        "minutes": int(x.bars.sum()),
        "exposure": x.bars.sum() / (days * 1440),
        "break_even": x.gross.mean(),
    }


def block(job):
    profile, year, seed = job
    root = ROOT / profile
    key = Path(str(year)) / str(seed)
    portfolio = root / "portfolio" / key
    scores = root / "scores" / key
    start = epoch(f"{year}-01-01")
    cutoff = min(RESERVED, epoch("2022-04-01") if profile == "smoke" else epoch(f"{year + 1}-01-01"))
    days = (cutoff - start) // DAY
    bars = pd.read_parquet(
        root / "bars.parquet",
        columns=["time", "open", "high", "low", "close"],
        filters=[("time", ">=", start - 60), ("time", "<", cutoff - 60)],
    )
    dec = pd.read_parquet(scores / "decisions.parquet")
    sig = pd.read_parquet(scores / "signals.parquet")
    np.testing.assert_array_equal(dec.available_at, dec.decision_time)
    np.testing.assert_array_equal(dec.signal, sig.consensus)
    tape = Tape.from_data(bars, dec, np.ones(len(bars)))
    tr = pd.read_parquet(portfolio / "trades.parquet")
    results = pd.read_parquet(portfolio / "results.parquet").set_index("name")
    daily = pd.read_parquet(portfolio / "daily.parquet")
    np.testing.assert_array_equal(daily.day, np.arange(start, cutoff, DAY))
    check_book(tape, tr)
    reconstruct(tape, sig, portfolio, tr, results)
    np.testing.assert_array_equal(
        tr.remaining, _potential(tape.t, tape.p, tape.probs, tr.a.to_numpy(), tr.side.to_numpy())
    )
    np.testing.assert_allclose(tr.retained, tr.net / tr.remaining.where(tr.remaining > 0))
    np.testing.assert_array_equal(tr.premature, (tr.remaining > 16000) & (tr.first_target < 0))
    np.testing.assert_array_equal(
        tr.post_target, (tr.first_target > 0) & (tr.exit_time > tr.first_target)
    )
    np.testing.assert_allclose(tr.net_atr, tr.net / tr.atr.where(tr.atr > 0))
    tr = enrich(tr, tape, year, seed)
    target = tr.query("name=='fixed_target'")
    base = tr.query("name=='consensus'")
    tr["base_id"] = ""
    for name in results.index:
        if name.startswith("fixed_") or name == "consensus":
            mask = tr.name.eq(name)
            np.testing.assert_array_equal(
                tr.loc[mask, ["fill_time", "side", "entry_price"]],
                base[["fill_time", "side", "entry_price"]],
            )
            tr.loc[mask, "base_id"] = base.id.to_numpy()
            if name.startswith("fixed_"):
                np.testing.assert_array_equal(tr.hit_reference[mask], target.crossed)
                np.testing.assert_allclose(
                    tr.net_minus_target[mask], tr.net[mask].to_numpy() - target.net.to_numpy()
                )
    rows = []
    for name, v in results.iterrows():
        sel = tr[tr.name == name]
        days_net = np.bincount(
            ((sel.exit_time - 1 - start) // DAY).to_numpy(), weights=sel.net.to_numpy(), minlength=days
        )
        np.testing.assert_allclose(days_net, daily[name], atol=1e-7)
        for side in (0, 1, -1):
            stats = totals(sel if side == 0 else sel[sel.side == side], days)
            if not side:
                for field in ("trades", "days", "net", "gross", "net_per_day", "exposure", "break_even"):
                    np.testing.assert_allclose(stats[field], v[field], atol=1e-8, rtol=1e-10)
                require(v.cost == FEE / 100, name)
                np.testing.assert_allclose(
                    [
                        sel.crossed.mean(),
                        sel.realized.mean(),
                        (sel.gross > 16000).mean(),
                        sel.premature.sum(),
                        sel.given_back.mean(),
                        sel.bars.mean(),
                        sel.mae.mean(),
                        sel.drawdown.max(),
                        sel.ambiguous.sum(),
                        sel.reason.eq("gap").sum(),
                    ],
                    [
                        v.hit_rate,
                        v.net_rate,
                        v.realized_rate,
                        v.early_exits,
                        v.mean_given_back,
                        v.mean_duration,
                        v.mean_adverse,
                        v.intratrade_dd,
                        v.ambiguities,
                        v.gap_exits,
                    ],
                )
            rows.append({"year": year, "seed": seed, "name": name, "side": side, **stats})
    summary = pd.DataFrame(rows)
    stats = summary.query("side==0 and name=='consensus'").iloc[0]
    if profile == "research":
        require(
            (stats.trades, stats.crossed, stats.realized, round(stats.net_per_day, 2))
            == EXPECTED[year, seed],
            f"Écart au consensus {year}-{seed}",
        )
    else:
        require(
            days == 90 and stats.trades == 12 and stats.crossed == 4 and stats.realized == 1, "Pilote"
        )
    fees = pd.read_parquet(portfolio / "costs.parquet").assign(profile=profile)
    require(set(fees.cost) == {0, 50, 100, 200}, "Grille")
    all_totals = summary.query("side==0").set_index("name")
    fees["gross"] = all_totals.gross.reindex(fees.name).to_numpy()
    fees["trades"] = all_totals.trades.reindex(fees.name).to_numpy()
    fees["days"] = days
    np.testing.assert_allclose(fees.net, fees.gross - fees.trades * fees.cost, atol=1e-7)
    np.testing.assert_allclose(fees.net_day, fees.net / days, atol=1e-7)
    return tr, summary, fees


def pair_entries(tr):
    cols = ["year", "name", "fill_time", "side"]
    attrs = [
        "id",
        "net",
        "crossed",
        "realized",
        "reason",
        "entry_price",
        "exit_time",
        "first_target",
        "mfe",
    ]

    def one(seed):
        return tr.loc[tr.seed == seed, cols + attrs].rename(columns={k: f"{k}_{seed}" for k in attrs})

    pairs = one(42).merge(one(137), on=cols, how="outer", validate="1:1", indicator="pair_state")
    common = pairs[pairs.pair_state == "both"]
    mapping = {
        **dict(zip(common.id_42, common.id_137, strict=True)),
        **dict(zip(common.id_137, common.id_42, strict=True)),
    }
    ref = common[common.name == "consensus"]
    for attr in attrs[1:]:
        np.testing.assert_array_equal(ref[attr + "_42"], ref[attr + "_137"])
    tx = tr.assign(pair_id=tr.id.map(mapping).astype("string").fillna(""))
    require(tx.id.is_unique and tx.pair_id.ne("").sum() == 2 * len(common), "Appariement")
    return tx, pairs


def policies(year, seed):
    root = ROOT / "research"
    key = Path(str(year)) / str(seed)
    dec = pd.read_parquet(root / "scores" / key / "decisions.parquet")
    sig = pd.read_parquet(root / "scores" / key / "signals.parquet")
    begin, end = int(dec.decision_time.min() - 60), int(dec.decision_time.max())
    require(end < RESERVED and begin >= epoch(str(year) + "-01-01") - 60, "Grille non admise")
    bars = pd.read_parquet(
        root / "bars.parquet",
        columns=["time", "open", "high", "low", "close"],
        filters=[("time", ">=", begin), ("time", "<", end)],
    )
    tape = Tape.from_data(bars, dec, np.ones(len(bars)))
    for name, s, _, _ in bridge(tape, sig, root / "portfolio" / key):
        yield name, tape.t, s


def agreement(year, tx):
    rows = []
    for left, right in zip(policies(year, 42), policies(year, 137), strict=True):
        name, t, s1 = left
        require(name == right[0], "Signaux non alignés")
        np.testing.assert_array_equal(t, right[1])
        s2 = right[2]
        active = np.count_nonzero((s1 != 0) | (s2 != 0))
        same = int((s1 == s2).sum())
        same_active = np.count_nonzero((s1 != 0) & (s1 == s2))
        n = len(t)
        arrays = []
        for seed in (42, 137):
            x = tx[(tx.name == name) & (tx.year == year) & (tx.seed == seed)]
            order = np.zeros(n, np.int8)
            order[x.decision] = x.side
            pos = np.zeros(n, np.int8)
            pos[x.a] = x.side
            stop = np.searchsorted(t, x.exit_time)
            pos[stop[stop < n]] -= x.side.to_numpy()[stop < n]
            arrays.append((order, pos.cumsum(dtype=np.int8)))
        (o1, p1), (o2, p2) = arrays
        rows.append(
            {
                "year": year,
                "name": name,
                "decisions": n,
                "same": same,
                "same_rate": same / n,
                "active": active,
                "same_active": same_active,
                "same_active_rate": same_active / active if active else np.nan,
                "buy_both": int(((s1 == s2) & (s1 == 1)).sum()),
                "sell_both": int(((s1 == s2) & (s1 == -1)).sum()),
                "opposite": int((s1 * s2 == -1).sum()),
                "orders_union": int(((o1 != 0) | (o2 != 0)).sum()),
                "same_orders": int((o1 == o2).sum()),
                "common_orders": int(((o1 == o2) & (o1 != 0)).sum()),
                "held_union": int(((p1 != 0) | (p2 != 0)).sum()),
                "held_common": int(((p1 != 0) & (p1 == p2)).sum()),
            }
        )
    return pd.DataFrame(rows)


def bootstrap(values, length, seed):
    a = np.asarray(values, float)
    days = len(a)
    effect = a.mean()
    n, tail = divmod(days, length)
    out = {
        "days": days,
        "nonzero": int((a != 0).sum()),
        "effect": effect,
        "block": length,
        "lo": np.nan,
        "hi": np.nan,
        "p": np.nan,
        "draws": 0,
    }
    if n < 2 or out["nonzero"] < 2 or np.ptp(a) == 0:
        return out
    pool = np.r_[0.0, np.r_[a, a[:length]].cumsum()]
    draws = 20000
    starts = np.random.default_rng(seed).integers(0, days, size=(draws, n + int(tail > 0)))
    complete = starts[:, :n]
    total = (pool[complete + length] - pool[complete]).sum(axis=1)
    if tail:
        total += pool[starts[:, -1] + tail] - pool[starts[:, -1]]
    dist = total / days
    if np.ptp(dist) == 0:
        return out
    out["lo"], out["hi"] = np.quantile(dist, [0.025, 0.975])
    out["p"] = (1 + np.count_nonzero(np.abs(dist - effect) >= abs(effect))) / (draws + 1)
    out["draws"] = draws
    return out


def contrasts(tx):
    out = []
    fixed = tx[tx.name.str.startswith("fixed_")]
    for (year, seed), g in fixed.groupby(["year", "seed"]):
        start = epoch(f"{year}-01-01")
        days = (epoch(f"{year + 1}-01-01") - start) // DAY
        ref = g[g.name == "fixed_hold"].set_index("base_id")
        entry = (ref.fill_time.to_numpy() - start) // DAY
        for i, (name, x) in enumerate(g.groupby("name")):
            if name == "fixed_hold":
                continue
            other = x.set_index("base_id").loc[ref.index]
            d = exact(other.net) - exact(ref.net)
            series = np.bincount(entry, weights=d, minlength=days)
            for length in (28, 56):
                stats = bootstrap(series, length, [22042, year, seed, i, length])
                for k in ("lo", "hi", "effect"):
                    stats[k] /= 100
                out.append(
                    dict(
                        year=year,
                        seed=seed,
                        name=name,
                        reference="fixed_hold",
                        entries=len(x),
                        better=int((d > 0).sum()),
                        worse=int((d < 0).sum()),
                        equal=int((d == 0).sum()),
                        **stats,
                    )
                )
    frame = pd.DataFrame(out)
    mask = frame.p.notna()
    frame.loc[mask, "holm_family"] = holm(frame.p[mask])
    return frame


FILES = [
    "trades.parquet",
    "consensus.csv",
    "fixed.csv",
    "summary.csv",
    "pilot.csv",
    "fees.csv",
    "pairs.csv",
    "seeds.csv",
    "contrasts.csv",
    "audit.json",
]


def compute():
    with ProcessPoolExecutor(max_workers=3, mp_context=mp.get_context("spawn")) as pool:
        result = list(pool.map(block, KEYS))
    tx, pairs = pair_entries(pd.concat([t for t, s, f in result[1:]], ignore_index=True))
    summary = pd.concat([s for t, s, f in result[1:]], ignore_index=True)
    fees = pd.concat([f for t, s, f in result], ignore_index=True)
    table(OUT / "trades.parquet", tx)
    csv(OUT / "consensus.csv", tx[tx.name == "consensus"])
    csv(OUT / "fixed.csv", tx[tx.name.str.startswith("fixed_")])
    csv(OUT / "summary.csv", summary)
    csv(OUT / "pilot.csv", result[0][1])
    csv(OUT / "fees.csv", fees)
    csv(OUT / "pairs.csv", pairs)
    csv(OUT / "contrasts.csv", contrasts(tx))
    seeds = pd.concat([agreement(y, tx) for y in (2023, 2024)])
    common = pairs[pairs.pair_state == "both"].groupby(["year", "name"]).size()
    np.testing.assert_array_equal(
        seeds.common_orders, common.reindex(seeds.set_index(["year", "name"]).index, fill_value=0)
    )
    csv(OUT / "seeds.csv", seeds)
    save(
        OUT / "audit.json",
        {
            "profiles": KEYS,
            "rows": len(tx),
            "pilot_rows": len(result[0][0]),
            "fee": FEE / 100,
            "threshold_strict": TARGET / 100,
            "price": "mid_assumed",
            "ambiguous": int(tx.ambiguous.sum()),
            "last_exit": tx.exit_time.max(),
            "last_post": tx.post_end.max(),
            "scenarios": int(summary.name.nunique()),
            "missing_fills_without_target": int((tx.realized & ~tx.crossed).sum()),
        },
    )


def main():
    with Campaign(OUT) as c:
        c.stage("accounts", compute, inputs=verify_inputs(), outputs=[OUT / f for f in FILES])
    print((OUT / "audit.json").read_text())


if __name__ == "__main__":
    main()
