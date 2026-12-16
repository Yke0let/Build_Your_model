"""Comparaison des décisions sur une horloge et un moteur d'exécution communs."""

from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from vol25.core import atomic, save, table
from vol25.data import features
from vol25.hpc import parallel_map

from .passage import plan
from .portfolio_engine import FEE, HORIZON, Tape, confirm, leg, net_cents, simulate
from .portfolio_rl import fit_policy, learn, transition


@njit(cache=True)
def _potential(t, p, pr, entries, sides):
    # Contrefactuel ex post, indépendant de la décision et borné au pli.
    cmd = np.zeros((1, 3), np.int8)
    pars = np.zeros((1, 5))
    result = np.empty(len(entries))
    for k in range(len(entries)):
        v = leg(t, p, pr, entries[k], sides[k], 0, cmd, pars, HORIZON)
        result[k] = v[3] / 100
    return result


def matched(tape, tr, seed, reps=32):
    """Témoins postérieurs conditionnés par les durées effectivement réalisées."""
    t, p = tape.t, tape.p
    day = (t[0] + 60) // 86400
    n = (t[-1] + 60) // 86400 - day + 1
    result = np.zeros((reps, n))
    if tr.empty:
        return result, 0, 0, 0.0
    starts = tr.fill_time.to_numpy() // 60
    ends = tr.exit_time.to_numpy() // 60
    bars = ends - starts
    edges = (ends[:-1] + starts[1:]) // 2
    low = np.r_[t[2] // 60, edges]
    high = np.r_[edges, t[-1] // 60 + 1] - bars
    if np.any(low > high) or np.any(bars <= 0):
        raise ValueError("Calendrier hors limites")
    rng = np.random.default_rng(seed)
    draw = rng.integers(low, high + 1, size=(reps, len(tr)))
    for j in range(9):
        a = np.searchsorted(t, draw * 60).clip(2, len(t) - 1)
        b = (a + bars - 1).clip(0, len(t) - 1)
        bad = (t[a] != draw * 60) | (t[b] - t[a - 2] != (bars + 1) * 60)
        if not bad.any() or j == 8:
            break
        draw[bad] = rng.integers(low, high + 1, size=draw.shape)[bad]
    # Si la position faisait elle-même face à un trou, conserver son montant réel.
    net = net_cents((p[b, 3] - p[a, 0]) * tr.side.to_numpy()) / 100
    # Durées reconstituées aux deux prix observés. Un repli conserve la transaction source.
    actual = np.where(bad, bars, (t[b] + 60 - t[a]) // 60)
    delta = float(np.abs(actual - bars).sum(axis=1).max() / (1440 * n))
    net = np.where(bad, tr.net.to_numpy(), net)
    days = np.where(bad, ends - 1, draw + bars - 1) // 1440 - day
    np.add.at(result, (np.arange(reps)[:, None], days), net)
    return result, int(bad.sum()), int(((draw == starts) | bad).sum()), delta


def shifted(t, sig, days):
    previous = t - days * 86400
    ix = np.searchsorted(t, previous).clip(max=len(t) - 1)
    return np.where(t[ix] == previous, sig[ix], 0)


def report(tape, tr, seed):
    t = tape.t
    first = (t[0] + 60) // 86400
    n = (t[-1] + 60) // 86400 - first + 1
    daily = np.bincount(
        (tr.exit_time.to_numpy() - 1) // 86400 - first, weights=tr.net.to_numpy(), minlength=n
    )
    ref, fallback, same, exposure_delta = matched(tape, tr, seed)
    gross, net = tr.gross.sum(), tr.net.sum()
    dd = np.r_[0.0, tr.net.cumsum()]
    tr["remaining"] = _potential(t, tape.p, tape.probs, tr.a.to_numpy(), tr.side.to_numpy())
    tr["retained"] = tr.net / tr.remaining.where(tr.remaining > 0)
    tr["premature"] = (tr.remaining > 16000) & (tr.first_target < 0)
    eligible = tr.remaining > 16000
    result = {
        "trades": len(tr),
        "gross": gross,
        "net": net,
        "net_per_day": net / n,
        "expectancy": tr.net.mean(),
        "net_atr": tr.net_atr.sum(min_count=1),
        "days": n,
        "trades_per_week": len(tr) * 7 / n,
        "exposure": tr.bars.sum() / (n * 1440),
        "max_drawdown": float((np.maximum.accumulate(dd) - dd).max()),
        "break_even": tr.gross.mean(),
        "hit_rate": (tr.first_target >= 0).mean(),
        "realized_rate": (tr.gross > 16000).mean(),
        "net_rate": (tr.net > 16000).mean(),
        "early_exits": tr.premature.sum(),
        "mean_given_back": tr.given_back.mean(),
        "mean_duration": tr.bars.mean(),
        "mean_adverse": tr.mae.mean(),
        "intratrade_dd": tr.drawdown.max(),
        "reentries": tr.reentry.sum(),
        "flips": tr.flip.sum(),
        "unnecessary_flips": tr.unnecessary_flip.sum(),
        "post_target": tr.post_target.sum(),
        "retained": tr.loc[eligible, "retained"].mean(),
        "delay": tr.delay_minutes.mean(),
        "ambiguities": tr.ambiguous.sum(),
        "gap_exits": tr.reason.eq("gap").sum(),
        "random_net_day": ref.sum(1).mean() / n,
        "mean": (net - ref.sum(1).mean()) / n,
        "random_fallbacks": fallback,
        "random_same_entry": same,
        "random_exposure_delta": exposure_delta,
        "stress_net": net_cents(round(gross * 100), len(tr), 20000) / 100,
        "cost": FEE / 100,
    }
    return result, daily, daily - ref.mean(0)


def _tape(root, df, bars, atr, indices):
    np.testing.assert_array_equal(df.i, indices)
    return Tape.from_data(bars.iloc[indices], df, atr[indices])


def block(job):
    root = Path(job["root"])
    year = job["year"]
    seed = job["seed"]
    src = root / "scores" / str(year) / str(seed)
    out = root / "portfolio" / str(year) / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    bars = pd.read_parquet(root / "bars.parquet", columns=["time", "open", "high", "low", "close"])
    atr = features(bars, ("M15",)).M15_atr14.to_numpy()
    with np.load(root / "splits" / f"{year}.npz") as data:
        tape = _tape(root, pd.read_parquet(src / "decisions.parquet"), bars, atr, data["test"])
        history = _tape(root, pd.read_parquet(src / "history.parquet"), bars, atr, data["tune"])
    del bars, atr
    if history.t[-1] >= tape.t[0]:
        raise ValueError("Apprentissage hors période")
    signals = pd.read_parquet(src / "signals.parquet")
    np.testing.assert_array_equal(tape.signal, signals.consensus)
    policy = fit_policy(history, out)
    transition_cmd = transition(history, tape, out)
    # Sélection de la meilleure sortie simple sur le dernier tiers du bloc antérieur.
    internal = history.part(len(history.t) * 2 // 3, None)
    simple = {"abstain": 0.0}
    for variant in ["hold", "target", "trailing", "reverse"]:
        tr, _ = simulate(internal, internal.signal, variant)
        simple[variant] = float(tr.net.sum())
    best = max(simple, key=simple.get)
    save(out / "simple.json", {"candidate_net": simple, "selected": best, "cutoff": tape.t[0] + 60})
    models = learn(history, tape, out, seed, job["steps"])
    rows = []
    traces = []
    paired = {}
    series = {}
    costs = []
    calendar = {}
    flat = np.zeros(len(tape.t), np.int8)

    def record(name, sig, kind="hold", **opts):
        if name in paired:
            raise ValueError("Scénario dupliqué " + name)
        tr, rejected = simulate(tape, sig, kind, **opts)
        metrics, daily, delta = report(tape, tr, seed)
        rows.append({"name": name, "year": year, "seed": seed, "rejected": rejected, **metrics})
        tr["name"] = name
        traces.append(tr)
        paired[name] = delta
        series[name] = daily
        for fee in job["costs"]:
            stress = net_cents(round(metrics["gross"] * 100), len(tr), round(fee * 100)) / 100
            costs.append(
                {
                    "year": year,
                    "seed": seed,
                    "name": name,
                    "cost": fee,
                    "net": stress,
                    "net_day": stress / len(daily),
                }
            )
        return tr

    # Toutes les sources utilisent l'invalidation et l'échéance, le franchissement seul ne ferme rien.
    base = record("consensus", tape.signal)
    for method in signals.columns:
        if method != "consensus":
            record(method, signals[method].to_numpy())
    if "abstain" not in paired:
        record("abstain", flat)
    for delay in (1, 7, 28):
        record(f"shift_{delay}d", shifted(tape.t, tape.signal, delay))
    for width in (1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30, 240):
        for kth in (1, 2, 3):
            s, origin = confirm(tape.t, tape.p, tape.signal, width, kth)
            record(f"entry_{'H4' if width == 240 else 'M' + str(width)}_{kth}", s, triggers=origin)
    s, origin = confirm(tape.t, tape.p, tape.signal, 0, 1)
    record("entry_pullback", s, triggers=origin)
    ref = tape.signal.copy()
    ref[:] = 0
    ref[base.decision.to_numpy()] = base.side
    fixed = {}
    exits = [
        ("hold", "hold", {}),
        ("target", "target", {}),
        ("trailing", "trailing", {}),
        ("reverse", "reverse", {}),
        ("target_high", "target_high", {}),
        ("policy", "policy", {"policy": policy}),
        ("transition", "model", {"commands": transition_cmd}),
        ("time24", "hold", {"horizon": 1441}),
    ]
    for name, (sig, cmd, _) in models.items():
        exits.append((name, "model", {"commands": cmd}))
        record("portfolio_" + name, sig, "model", commands=cmd)
    for name, kind, opts in exits:
        common = record("fixed_" + name, ref, kind, **opts)
        np.testing.assert_array_equal(common[["fill_time", "side"]], base[["fill_time", "side"]])
        fixed[name] = common
        if name not in ("hold", "target_high", "dqn", "ppo"):
            record("portfolio_" + name, tape.signal, kind, **opts)
    record(
        "portfolio_selected",
        flat if best == "abstain" else tape.signal,
        "hold" if best == "abstain" else best,
    )
    for name, a in fixed.items():
        for other, b in fixed.items():
            calendar[name + "__" + other] = int((a.exit_time.to_numpy() == b.exit_time.to_numpy()).sum())
    hit = fixed["target"].first_target.ge(0)
    for name, tr in fixed.items():
        tr["net_minus_target"] = tr.net - fixed["target"].net
        tr["hit_reference"] = hit
    save(
        out / "same_exits.json",
        {
            "fixed_n": len(base),
            "same": calendar,
            "hit_target": int(hit.sum()),
            "gain_beyond": {name: tr.net_minus_target[hit].sum() for name, tr in fixed.items()},
        },
    )
    indices = np.arange(len(paired["consensus"])) * 86400 + (tape.t[0] + 60) // 86400 * 86400
    table(out / "paired_daily.parquet", pd.DataFrame({"day": indices, **paired}))
    table(out / "daily.parquet", pd.DataFrame({"day": indices, **series}))
    table(out / "trades.parquet", pd.concat(traces, ignore_index=True))
    table(out / "results.parquet", pd.DataFrame(rows))
    table(out / "costs.parquet", pd.DataFrame(costs))
    return str(out)


def run(root, profile):
    from .portfolio_irl import recovery

    cfg = plan()
    if (cfg["cost"], cfg["horizon"], cfg["threshold"], cfg["adverse"]) != (100, 20160, 16000, 8000):
        raise ValueError("Grille de liquidation inattendue")
    out = Path(root) / "portfolio"
    out.mkdir(exist_ok=True, parents=True)
    jobs = [
        {
            "root": str(root),
            "year": year,
            "seed": seed,
            "costs": cfg["costs"],
            "steps": 256 if profile == "smoke" else 2048,
        }
        for year in cfg[profile]["folds"]
        for seed in cfg[profile]["seeds"]
    ]
    outputs = parallel_map(block, jobs, workers=min(4, len(jobs)))
    for key in ("results", "costs"):
        result = pd.concat(
            [pd.read_parquet(Path(d) / f"{key}.parquet") for d in outputs], ignore_index=True
        )
        atomic(out / f"{key}.csv", lambda p, result=result: result.to_csv(p, index=False))
    recovery(out)
    return outputs
