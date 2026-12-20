"""Interventions demandées sur les repères, entièrement disjointes des stratégies."""

import numpy as np
import pandas as pd

from .grid import P, sec
from .paths import A, bars, csv, utc
from .reference import PILOT_END


def pinned(b, id, t, side, branch, entries, end, comment):
    # Positions fictives sous liquidation imposée, arrêt impératif à la première lacune.
    start = min(entries) + 60
    times = b.index.to_numpy()
    j = times.searchsorted(start)
    k = times.searchsorted(end + 60)
    assert times[j] == start and times[k] == end + 60
    gaps = np.flatnonzero(np.diff(times[j : k + 1]) != 60)
    if len(gaps):
        k = j + int(gaps[0]) + 1
    when = int(times[k])
    assert t < when and when > max(entries) + 60
    cl = b.close.to_numpy()[j:k]
    out = float(b.open.iloc[k])
    curve = np.zeros(len(cl) + 1)
    rows = []
    for key in entries:
        entry = key + 60
        px = float(b.loc[entry, "open"])
        begin = times.searchsorted(entry) - j
        gross = 0.25 * side * (out - px)
        curve[begin:] += 0.25 * (side * (np.r_[cl[begin:], out] - px) - 100)
        rows.append({"fill_time": entry, "price": px, "gross": gross})
    qty = 0.25 * len(rows)
    dd = np.maximum.accumulate(np.maximum(curve, 0)) - curve
    assert np.isclose(curve[-1], sum(x["gross"] for x in rows) - 100 * qty)
    return {
        "id": id,
        "t": t,
        "side": side,
        "branch": branch,
        "qty": qty,
        "entry": rows[-1]["price"],
        "exit": out,
        "net": curve[-1],
        "drawdown": dd.max(),
        "fees": 100 * qty,
        "comment": comment,
        "fill_time": rows[-1]["fill_time"],
        "exit_time": when,
        "first_fill": start,
        "duration": (when - start) // 60,
        "utc": utc(t),
        "exit_utc": utc(when),
        "gross": curve[-1] + 100 * qty,
        "gap": bool(len(gaps)),
        "risk": qty * 8000,
        "carry5": 5 * sum(0.25 * (when - x["fill_time"]) / 86400 for x in rows),
        "imposed": True,
    }


def run():
    b = bars(PILOT_END).set_index("time")
    m = pd.read_csv(A / "data/marks.csv").set_index("id")
    a = m.closed.to_dict()
    s = m.pointed.to_dict()
    rows = []

    def add(*args):
        rows.append(pinned(b, *args))

    for h in [s["A2"], a["A2"]]:
        add(
            "A1",
            a["A1"],
            -1,
            "vente imposée " + utc(h),
            [a["A1"]],
            h,
            "Ouverture puis clôture de la rouge",
        )
    for key in ["B1", "B2", "B3", "B4", "B5", "B6"]:
        add(key, a[key], 1, "achat isolé", [a[key]], s["BC1"], "Arrêt au premier trou ou le 27 à 00 h")
    for h in [s["BC1"], a["BC1"], a["BC2"], a["B6"] + 7 * 86400]:
        for yes in [False, True]:
            add(
                "B6",
                a["B6"],
                1,
                ("avec" if yes else "sans") + " ajout · " + utc(h),
                [a["B5"]] + [a["B6"]] * yes,
                h,
                "Même ligne imposée du 18 après les lacunes des 14 et 15",
            )
    for h in [s["CD1"], a["CD1"], a["CD2"]]:
        add(
            "BC2",
            s["BC2"],
            -1,
            "vente isolée · " + utc(h),
            [s["BC2"]],
            h,
            "Vente sans achat préalable à solder",
        )
    for key in ["CD1", "CD2"]:
        add(key, a[key], 1, "retour imposé", [a[key]], a["D1"], "Achat isolé, premier trou le 30")
    for delta in [0, 14400, 86400, 7 * 86400]:
        add(
            "D1",
            a["D1"],
            1,
            "attente " + str(delta // 3600) + " h",
            [sec("2024-02-03 00:00")],
            a["D1"] + delta,
            "Une ligne distincte imposée après les lacunes du 2",
        )
    df = pd.DataFrame(rows)
    csv(P / "manual.csv", df)
    interventions(m)
    return df


def interventions(m):
    from copy import deepcopy
    from dataclasses import replace

    from vol25.core import table

    from . import engine as e
    from .grid import clip

    data = bars(PILOT_END)
    sig = pd.read_parquet(P / "inputs/signals.parquet")
    rows = []
    logs = []
    for key, prior, side in [
        ("B6", m.loc["B5", "closed"], 1),
        ("BC1", m.loc["B5", "closed"], 1),
        ("BC2", m.loc["B5", "closed"], 1),
        ("CD1", m.loc["BC2", "closed"], -1),
        ("CD2", m.loc["BC2", "closed"], -1),
        ("D1", sec("2024-02-03"), 1),
    ]:
        for pos in ["pointed", "closed"]:
            t = int(m.loc[key, pos])
            src = clip(data, sig, prior, t + 7 * 86400)
            # Une entrée indépendante, conservée manuellement jusqu'à ce point.
            # Aucune fausse direction ou probabilité n'est ajoutée au signal.
            tape = replace(src, signals={k: v for k, v in src.signals.items() if v["t"] >= t})
            prefix = e.Engine(tape, e.Config("FI"))
            prefix.run(prior, final=False)
            prefix._request(int(prior), "BUY" if side == 1 else "SELL", "manual", side)
            prefix.run(t - 60, final=False)
            state = deepcopy(prefix.s)
            ix = state.seq
            prefix._bar_range(ix, ix)
            assert prefix.s.last_time == t and prefix.s.side == side
            start = deepcopy(prefix.s)
            prefix._decide(tape.signals[ix])
            actual = prefix.out["decisions"][-1]
            for branch in (
                ["S", "F", "N", "ajout imposé"] if key == "B6" else ["I", "M", "E", "confirm", "delay"]
            ):
                sim = e.Engine(tape, e.Config("FI"))
                sim.s = deepcopy(start)
                sim.s.seq = ix + 1
                sim.s.top = sim.s.equity
                reason = "manual"
                if branch in ("S", "F", "N"):
                    # Une seule décision change. Le moteur reprend ensuite FI.
                    sim.override = branch
                    sim._decide(tape.signals[ix])
                    action = sim.first["action"]
                    reason = sim.first["reason"]
                else:
                    close = branch not in ("ajout imposé", "M")
                    action = (
                        "CLOSE_ALL" if close else ("ADD_BUY" if branch == "ajout imposé" else "HOLD")
                    )
                    if action != "HOLD":
                        assert action != "ADD_BUY" or actual["risk"] <= 8000
                        sim._request(t, action, "local" if close else "manual", side)
                        sim.s.pending.update(
                            reassess=branch in ("I", "delay", "confirm"), reanalysis=branch
                        )
                    sim.s.last_signal = actual["signal"]
                    sim.s.last_cont = actual["continuation"]
                    sim.s.last_resume = actual["resume"]
                    sim.s.last_alert = actual["local"] == -side
                    if branch == "M":
                        sim.s.suspended = True
                sim.run(t + 7 * 86400, final=False)
                out = sim.tables()
                tr = out["transitions"]
                first = tr.loc[tr.basket_id.eq(start.basket_id)]
                sub = first.iloc[0].to_dict() if len(first) else {}
                filled = first[first.fill_time.notna()]
                executed = filled.iloc[0].to_dict() if len(filled) else {}
                order = next((o for o in sim.out["orders"] if o["t"] == t), {})
                label = f"{key}-{pos}"
                logs.append(tr.assign(id=key, rep=pos, branch=branch, state_id=label))
                rows.append(
                    dict(
                        **{
                            k: actual[k]
                            for k in (
                                "t",
                                "fold",
                                "side",
                                "regime",
                                "motif",
                                "price",
                                "basket_id",
                                "equity",
                                "exposure",
                                "risk",
                                "risk_now",
                                "signal",
                                "local",
                                "trend",
                                "lines",
                                "avg_price",
                                "add_filter",
                                "can_add",
                                "p",
                                "edge",
                                "threshold",
                                "basket_net",
                            )
                        },
                        id=key,
                        rep=pos,
                        state_id=label,
                        branch=branch,
                        policy="manuelle",
                        imposed=True,
                        kind="add" if key == "B6" else "alert",
                        main_action=actual["action"],
                        main_reason=actual["reason"],
                        action=action,
                        reason=reason,
                        fill_time=order.get("fill_time"),
                        fee_order=order.get("fees"),
                        fees=out["daily"].fees.sum() + sim.s.day["fees"] - start.day["fees"],
                        liquidation_time=sub.get("liquidation_time"),
                        reanalysis=sub.get("decision_time"),
                        reanalysis_action=sub.get("action"),
                        reanalysis_p=sub.get("p"),
                        reanalysis_reason=sub.get("reason"),
                        next_entry=executed.get("fill_time"),
                        next_side=executed.get("new_side"),
                        delay_minutes=executed.get("delay_minutes"),
                        reverse=executed.get("action") == "REVERSE",
                        next_net=executed.get("net"),
                        drawdown=sim.max_dd,
                        net=sim.s.equity - start.equity,
                        end_time=sim.s.last_time,
                        censored=sim.s.last_time < t + 7 * 86400,
                        gap=bool(np.any(np.diff(tape.times[ix:]) != 60)),
                    )
                )
    from .grid import stack

    df = pd.DataFrame(rows)
    df["difference"] = df.net - df.state_id.map(df[df.branch.isin(["E", "N"])].set_index("state_id").net)
    csv(P / "imposed.csv", df)
    table(P / "imposed_transitions.parquet", stack(logs))


if __name__ == "__main__":
    run()
