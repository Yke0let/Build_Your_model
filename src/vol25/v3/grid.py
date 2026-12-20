"""Portefeuilles autonomes. Contrôles du pilote, journal comptable et interventions locales."""

import warnings
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd

from vol25.core import save, sha, table
from vol25.v2.runner import Campaign

from . import engine as e
from .paths import IDS, PLAN, VIDEO, A, C, D, R, bars, csv, ensure, read, utc
from .reference import PILOT_END, observations, prepare

P = A / "pilot"
M = A / "main"
DATES = {
    "A": ("2023-12-29", "2023-12-31 08:00"),
    "B": ("2023-12-31 08:00", "2024-01-27 08:00"),
    "C": ("2024-01-27 04:00", "2024-01-29 08:00"),
    "D": ("2024-01-29", "2024-02-04 08:00"),
}


def sec(t):
    return int(pd.Timestamp(t, tz="UTC").timestamp())


def stack(rows):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return pd.concat(rows, ignore_index=True)


def audit(results):
    d, o, x, l, b = [results[k] for k in ["daily", "orders", "transitions", "lines", "baskets"]]
    assert not d.day.duplicated().any()
    assert np.allclose(d.net, d.realized + d.latent, atol=1e-6)
    assert np.allclose(d.net, d.end_value - d.start_value, atol=1e-6)
    assert np.allclose(d.start_value.iloc[1:], d.end_value.iloc[:-1], atol=1e-6)
    assert np.allclose(
        [d.net.sum(), d.end_value.iloc[-1], l.net.sum(), b.net.sum()], l.net.sum(), atol=1e-6
    )
    assert not o.order_id.duplicated().any()
    if len(b):
        assert (b.fill_time.iloc[1:].to_numpy() >= b.exit_time.iloc[:-1].to_numpy()).all()
    if len(x):
        assert (x.liquidation_time < x.decision_time).all()
        lookup = {v.basket_id: v for v in b.itertuples()}
        for r in x.itertuples():
            old = lookup[r.basket_id]
            assert old.exit_time == r.liquidation_time
            if pd.notna(r.fill_time):
                new = lookup[r.next_basket_id]
                assert new.fill_time == r.fill_time > r.decision_time and (
                    r.event == "ordinary" or new.side == -old.side
                )
    return {
        "days": len(d),
        "net": float(d.net.sum()),
        "trades": len(l),
        "orders": len(o),
        "transitions": len(x),
        "dd": float(d.drawdown.max()),
    }


def parity(x, y):
    for k in x:
        pd.testing.assert_frame_equal(
            x[k], y[k], check_dtype=False, check_like=True, rtol=1e-10, atol=1e-7, obj=k
        )


def simulate_grid(tape, path, scanner=False):
    reports = {}
    rows = {k: [] for k in e.COLUMNS}
    for policy in IDS:
        start = monotonic()
        result = e.simulate(tape, None, policy)
        reports[policy] = audit(result)
        if scanner:
            parity(result, e.simulate(tape, None, policy, fast=False))
        for k, df in result.items():
            rows[k].append(df)
        print(path, policy, reports[policy], round(monotonic() - start, 3), flush=True)
    for k, v in rows.items():
        table(path / (k + ".parquet"), stack(v))
    save(path / "summary.json", reports)
    return reports


def clip(b, s, start, end):
    return e.prepare(b[(b.time >= start - 60) & (b.time < end)], s[s.t.between(start, end)])


def hide(b, s, tape, marks):
    # L'historique du calcul est supérieur à la plus longue fenêtre et identique aux deux branches.
    source = b.loc[b.time >= VIDEO[0] - 60 * 86400].reset_index(drop=True)
    base = observations(source).drop(columns="i")
    records = []
    for t in sorted(set(marks.closed) | set(marks.pointed)):
        alt = source.copy()
        alt.loc[alt.time >= t, ["open", "high", "low", "close"]] += 100000.0
        z = s.copy()
        z.loc[z.t > t, ["signal", "trend", "local"]] *= -1
        z.loc[z.t > t, ["p_up", "p_down"]] = 1.0
        prefix = base[base.t <= t]
        same = prefix[prefix.t >= VIDEO[0]].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            same, s.loc[s.t <= t, same.columns].reset_index(drop=True), check_dtype=False
        )
        for future in [source[source.time < t], alt]:
            vv = observations(future).drop(columns="i")
            pd.testing.assert_frame_equal(prefix, vv[vv.t <= t])
        altered = clip(alt, z, VIDEO[0], PILOT_END)
        cut = clip(source, s, VIDEO[0], t)
        for policy in IDS:
            a = e.simulate(tape, None, policy, until=t)
            for test in (altered, cut):
                parity(a, e.simulate(test, None, policy, until=t))
            records.append(
                {
                    "t": t,
                    "utc": utc(t),
                    "policy": policy,
                    "action": a["decisions"].iloc[-1].action,
                    "truncate": True,
                    "mutate": True,
                    "net": a["decisions"].iloc[-1].equity,
                }
            )
    csv(P / "future.csv", pd.DataFrame(records))
    return len(records)


def interrupt(tape):
    original = e.simulate(tape, None, "FI")
    first = original["lines"].iloc[0]
    times = [int(first.t), int(first.fill_time + 120)]
    result = []
    for t in times:
        key = P / "resume" / f"{t}.json"
        before = e.simulate(tape, None, "FI", checkpoint=key, until=t)
        state = read(key)["state"]
        assert state["pending"] or state["positions"]
        saved = P / "resume" / f"restarted-{t}.json"
        save(saved, read(key))
        again = e.simulate(tape, None, "FI", checkpoint=saved, resume=True)
        parity(original, again)
        result.append(
            {
                "t": t,
                "pending": bool(state["pending"]),
                "positions": len(state["positions"]),
                "initial_orders": len(before["orders"]),
                "restored_orders": len(again["orders"]),
                "identical": True,
            }
        )
    return result


def outputs(path):
    return [path / (k + ".parquet") for k in e.COLUMNS] + [path / "summary.json"]


def pilot():
    ensure()
    assert e.validate_registry(read(PLAN)) == IDS
    assert read(P / "first_browser.json")["valid"]
    s = prepare(True)

    def job():
        save(P / "validation.json", {"valid": False})
        b = bars(PILOT_END)
        tape = clip(b, s, VIDEO[0], PILOT_END)
        totals = simulate_grid(tape, P, True)
        for name, (start, end) in DATES.items():
            simulate_grid(clip(b, s, sec(start), sec(end)), P / "isolated" / name)
        marks = pd.read_csv(A / "data/marks.csv")
        d = pd.read_parquet(P / "decisions.parquet")
        v = stack(
            [marks[["id", k]].rename(columns={k: "t"}).assign(rep=k) for k in ["pointed", "closed"]]
        ).merge(d, on="t", how="left")
        assert len(v) == len(marks) * 18 and v.action.notna().all()
        csv(P / "inspection.csv", v)
        resume = interrupt(tape)
        future = hide(b, s, tape, marks)
        save(
            P / "validation.json",
            {
                "valid": True,
                "protocol": sha(D / "GEL.sha256"),
                "profile": "research-v3",
                "policies": totals,
                "calendar": VIDEO,
                "cases": list(DATES),
                "resume": resume,
                "checks": future,
                "scanner": True,
            },
        )

    with Campaign(A / "grid") as c:
        c.stage(
            "pilot",
            job,
            inputs=[
                Path(__file__),
                Path(e.__file__),
                D / "GEL.sha256",
                P / "inputs",
                P / "first_browser.json",
                A / "data/marks.csv",
                R / "bars.parquet",
            ],
            outputs=[
                *outputs(P),
                P / "validation.json",
                P / "isolated",
                P / "future.csv",
                P / "inspection.csv",
                P / "resume",
            ],
        )


def primary():
    ensure()
    assert read(P / "validation.json")["valid"]
    s = prepare(False)

    def job():
        simulate_grid(e.prepare(bars(), s), M)
        daily = pd.read_parquet(M / "daily.parquet")
        daily["model"] = "cellules"
        daily["seed"] = "déterministe"
        daily["status"] = np.where(
            daily.groupby(["policy", "fold"]).traded.transform("any"), "simulé", "simulé à plat"
        )
        daily["execution_id"] = sha(D / "GEL.sha256")[:12] + "-" + daily.policy
        csv(C / "portefeuilles_journaliers.csv", daily)
        x = pd.read_parquet(M / "transitions.parquet")
        x["horizon_min"] = 20160
        x["target_strict"] = 16000
        for k in ["t", "liquidation_time", "decision_time", "fill_time"]:
            x[k + "_utc"] = x[k].map(lambda t: utc(t) if pd.notna(t) else "")
        csv(C / "transitions.csv", x)

    with Campaign(A / "grid") as c:
        c.stage(
            "primary",
            job,
            inputs=[
                Path(__file__),
                Path(e.__file__),
                D / "GEL.sha256",
                A / "market/signals.parquet",
                R / "bars.parquet",
            ],
            outputs=outputs(M) + [C / "portefeuilles_journaliers.csv", C / "transitions.csv"],
        )


if __name__ == "__main__":
    pilot()
    primary()
