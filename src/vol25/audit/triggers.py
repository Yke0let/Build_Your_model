"""V2.2, section 2. Émettre les alertes avant d'ouvrir les résultats futurs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from vol25.core import RESERVED, atomic, epoch, sha
from vol25.hpc import parallel_map
from vol25.v2.passage import groups, prices
from vol25.v2.portfolio_engine import FEE, HORIZON, STOP, TARGET, Tape, confirm, leg, net_cents, simulate
from vol25.v2.runner import Campaign
from vol25.validation import holm

from .triggers_stats import alert_episodes, contrast, daily_counts, examples, summary

ROOT = Path("artifacts/v2_16000/research")
DEST = ROOT.parent / "audit_attribution/triggers"
PROTOCOL = Path("docs/audit_attribution/PROTOCOLE.md")
SETS = (
    "alerts",
    "annual_alerts",
    "summary",
    "daily",
    "contrasts",
    "episodes",
    "overlap",
    "legacy",
    "analogues",
    "alert_episodes",
    "by_episode",
)


@njit(cache=True)
def pulse(t, h, l):
    """Signal à la clôture de la minute courante, extrêmes antérieurs connus seulement."""
    side = np.zeros(len(t), np.int8)
    anchor = np.full(len(t), -1, np.int64)
    hi = lo = extreme = direction = 0
    for i in range(len(t)):
        if t[i] + 60 >= RESERVED:
            break
        if i == 0 or t[i] - t[i - 1] != 60:
            hi = lo = extreme = i
            direction = 0
        if not direction:
            if h[i] > h[hi]:
                hi = i
            if l[i] < l[lo]:
                lo = i
            if hi != lo and h[hi] - l[lo] >= STOP:
                direction = 1 if hi > lo else -1
                extreme = max(hi, lo)
                anchor[i] = min(hi, lo)
                side[i] = direction
            continue
        # Priorité à une extension. Un haut/bas égal conserve le premier instant.
        if (direction == 1 and h[i] > h[extreme]) or (direction == -1 and l[i] < l[extreme]):
            extreme = i
            continue
        retreat = h[extreme] - l[i] if direction == 1 else h[i] - l[extreme]
        if retreat >= STOP:
            direction = -direction
            anchor[i] = extreme
            side[i] = direction
            extreme = i
    return side, anchor


def stream(t, p, signal, k, stop):
    """Génère chaque option sur le même flux causal de confirmations 8 000."""
    current = signal.copy()
    current[t + 60 >= stop] = 0
    if k:
        sig, triggers = confirm(t, p, current, 240, k)
        sig[t + 60 >= stop] = 0
    else:
        sig, triggers = current.copy(), np.arange(len(t))
    origins = np.flatnonzero(current)
    fired = np.flatnonzero(sig)
    src = triggers[fired]
    if not np.isin(src, origins).all() or len(np.unique(src)) != len(fired):
        raise AssertionError("Origine de signal incohérente")
    report = pd.DataFrame({"origin": origins, "decision": -1, "cancel": ""})
    report.loc[np.searchsorted(origins, src), "decision"] = fired
    breaks = np.flatnonzero(np.diff(t) != 60) + 1
    for i in np.flatnonzero(report.decision.to_numpy() < 0):
        origin = origins[i]
        # La priorité reproduit portfolio_engine.confirm.
        gaps = np.searchsorted(breaks, origin, side="right")
        gap = int(breaks[gaps]) if gaps < len(breaks) else len(t) + 1
        following = origins[i + 1] if i + 1 < len(origins) else len(t) + 1
        limit = np.searchsorted(t, stop - 60)
        reason = min(
            [
                (gap, 0, "gap"),
                (origin + 4321, 1, "timeout"),
                (following, 2, "opposite"),
                (limit, -1, "boundary"),
            ]
        )
        report.loc[i, "cancel"] = reason[2]
    return sig, triggers, report


def first_contact(t, p, a, cents, d, hit, good):
    """Heure de la première ouverture qualifiante ou de disponibilité du haut ou bas."""
    if hit <= 0 or hit > HORIZON or a + hit > len(t):
        return None
    j = a + hit - 1
    delta = d * (p[j, 0] - cents)
    at_open = delta > TARGET if good else delta <= -STOP
    return int(t[j]) if at_open else int(t[j] + 60)


def cohorts(root):
    """Lire les étiquettes alignées après formation des signaux. Vérifier les groupes V2."""
    cols = [
        "decision_time",
        "fill_time",
        "label_end",
        "status",
        "episode",
        "first_target",
        "first_adverse",
    ]
    labs = {}
    intervals = []
    for d, name in ((1, "up"), (-1, "down")):
        frame = pd.read_parquet(
            root / "labels" / f"{name}.parquet", columns=cols, filters=[("decision_time", "<", RESERVED)]
        )
        labs[d] = {col: frame[col].to_numpy() for col in cols}
        ix = frame.status.eq(1)
        records = (
            frame.loc[ix]
            .groupby("episode", as_index=False)
            .agg(first=("fill_time", "min"), last=("label_end", "max"), n=("fill_time", "size"))
        )
        intervals.append(records.assign(side=d))
    eps = pd.concat(intervals, ignore_index=True).sort_values("first", kind="stable")
    eps["cluster"] = groups(eps["first"].to_numpy(), eps["last"].to_numpy(), np.ones(len(eps), bool))
    return labs, eps


def period_labels(lab, left, right, begin, stop):
    """Décisions du pli, résolution de la dernière M1 observée admise à la borne droite."""
    use = slice(left, min(len(lab["status"]), right))
    lt = {a: b[use] for a, b in lab.items()}
    take = (lt["decision_time"] >= begin) & (lt["decision_time"] < stop)
    fill = lt["fill_time"]
    valid = take & (fill > 0) & (fill < stop)
    s = np.where(valid, np.where(lt["label_end"] > stop, -1, lt["status"]), -2)
    ids = groups(fill, lt["label_end"], s == 1)
    return {**lt, "status": s, "episode": ids, "take": take}


def classify_period(t, p, origin_side, origin_anchor, signals, catalog, labs, start, stop, left, year):
    """Le futur ne détermine que les mesures. La position antérieure reste bloquante."""
    orig = np.flatnonzero(origin_side)
    if np.any(t[orig] + 60 < start) or np.any(t[orig] + 60 >= stop):
        raise ValueError("Origine hors période")
    meta = catalog.loc[t[orig] + 60]
    if not np.array_equal(meta.side, origin_side[orig]) or not np.array_equal(
        meta.a, origin_anchor[orig]
    ):
        raise AssertionError("Confirmation différente du catalogue")
    probs = np.zeros((len(t), 2))
    tape = Tape(t, p, probs, origin_side, np.zeros(len(t)))
    commands, pars = np.zeros((1, 3), np.int8), np.zeros((1, 5))
    records = []
    for k, (sig, prior, flow) in enumerate(signals):
        tr, rejected = simulate(tape, sig, "hold", triggers=prior)
        ledger = {row.decision: row for row in tr.itertuples(index=False)}
        unfilled = 0
        earliest = 0
        for form in flow.itertuples(index=False):
            i = int(form.origin)
            j = int(form.decision)
            d = int(origin_side[i])
            when = int(t[i] + 60)
            m = catalog.loc[when]
            b = min(int(m.b) - left, len(t) - 1)
            # Pour les bilans annuels tronquer l'extrême à la dernière minute disponible.
            if m.b - left >= len(t):
                area = p[i:, 1 if d > 0 else 2]
                b = i + int(np.argmax(d * area))
            end_price = p[b, 1 if d > 0 else 2] / 100
            large = int(m.cross_time > 0 and m.cross_time <= stop)
            row = {
                "id": f"C{when}-{k}",
                "year": year or pd.Timestamp(when, unit="s", tz="UTC").year,
                "k": k,
                "side": d,
                "movement_id": int(m.movement_id),
                "parent_id": int(m.parent_id),
                "start_time": int(m.start_time),
                "start_price": float(m.start_price),
                "confirm_time": when,
                "confirm_price": p[i, 3] / 100,
                "end_time": int(t[b]),
                "end_price": end_price,
                "large": large,
                "timely": 0,
                "executed": 0,
                "rejection": form.cancel,
                "status": -2,
                "executable": 0,
                "alert": 0,
                "decision_time": None,
                "fill_time": None,
                "entry_price": None,
                "episode": None,
                "first_target": None,
                "first_adverse": None,
                "label_end": None,
                "exit_time": None,
                "exit_price": None,
                "net": None,
                "delay_minutes": None,
                "consumed": None,
                "remaining": None,
                "mfe": None,
                "mae": None,
                "drawdown": None,
            }
            records.append(row)
            if j < 0:
                continue
            row.update(alert=1, decision_time=t[j] + 60)
            a = j + 2
            if a >= len(t) or t[a] != t[j] + 120:
                if i >= earliest:
                    unfilled += 1
                row.update(rejection="gap_fill" if a < len(t) else "boundary_fill")
                continue
            lab = labs[d]
            status = int(lab["status"][j])
            if lab["fill_time"][j] != t[a] or status == -2:
                raise ValueError("Entrée différente des archives V2")
            px = p[a, 0]
            row.update(
                fill_time=int(t[a]),
                entry_price=px / 100,
                executable=1,
                target=(px + d * TARGET) / 100,
                stop=(px - d * STOP) / 100,
                delay_minutes=int(t[a] - when) // 60,
                consumed=d * (px / 100 - m.start_price),
                remaining=d * (end_price - px / 100) if a <= b else None,
                status=status,
                label_end=int(min(lab["label_end"][j], stop)),
                episode=int(lab["episode"][j]) if status == 1 else None,
            )
            row["first_target"] = first_contact(t, p, a, px, d, int(lab["first_target"][j]), True)
            row["first_adverse"] = first_contact(t, p, a, px, d, int(lab["first_adverse"][j]), False)
            row["timely"] = int(large and status == 1 and a <= b and row["label_end"] <= t[b] + 60)
            # Le portefeuille peut refuser l'alerte. Sa trajectoire isolée reste mesurable.
            result = leg(t, p, probs, a, d, 0, commands, pars, HORIZON)
            row.update(
                mfe=result[3] / 100,
                mae=result[4] / 100,
                drawdown=result[5] / 100,
                isolated_net=net_cents(result[1]) / 100,
                isolated_exit_time=int(result[9]),
                isolated_exit_price=(px + d * result[1]) / 100,
                post_target=int(result[6] >= 0 and int(result[9]) > (row["first_target"] or 0)),
            )
            # Ouverture déjà au-delà du seuil, avant la résolution finale du risque.
            # Exclure la première ouverture après un trou et la minute postérieure à un stop.
            last = result[0] + 1 - int(result[2] == 7)
            possible = np.flatnonzero(d * (p[a:last, 0] - px) > TARGET)
            row["first_open_target"] = int(t[a + possible[0]]) if len(possible) else None
            if j not in ledger:
                if i >= earliest:
                    raise AssertionError("Refus sans cause")
                row.update(rejection="occupied" if j < earliest else "origin_occupied")
                continue
            deal = ledger[j]
            if (
                deal.trigger_time != when
                or deal.fill_time != t[a]
                or abs(deal.net - row["isolated_net"]) > 1e-7
            ):
                raise AssertionError("Montant ou latence divergent")
            earliest = deal.b + 1
            row.update(
                executed=1,
                exit_price=float(deal.exit_price),
                exit_time=int(deal.exit_time),
                gross=float(deal.gross),
                net=float(deal.net),
                fee=FEE / 100,
                reason=deal.reason,
                bars=int(deal.bars),
            )
        if unfilled != rejected:
            raise AssertionError("Nombre d'alertes indisponibles différent du grand livre")
    return pd.DataFrame(records)


def legacy(root, full, labs, eps):
    """Rapprocher les anciens délais descriptifs des périodes de succès et de l'essai causal."""
    prior = pd.read_parquet(root / "catalogue/delay_cases.parquet")
    prior = prior[prior.source.isin(["confirmed", "H4"])].copy()
    prior["k"] = prior.delay
    rows = []
    for item in prior.loc[prior.before_stop_14d].itertuples(index=False):
        a = labs[item.side]
        pos = np.searchsorted(a["decision_time"], item.entry_time - 60)
        if a["fill_time"][pos] != item.entry_time or a["status"][pos] != 1:
            raise AssertionError("Le franchissement descriptif n'est pas confirmé")
        rows.append({"k": item.k, "movement_id": item.movement_id, "episode": a["episode"][pos]})
    link = prior.merge(pd.DataFrame(rows), on=["movement_id", "k"], how="left", validate="one_to_one")
    link = link.merge(
        eps[["side", "episode", "cluster"]], on=["side", "episode"], how="left", validate="many_to_one"
    )
    link = link.merge(
        full[["movement_id", "k", "id", "decision_time", "fill_time", "timely"]],
        on=["movement_id", "k"],
        validate="one_to_one",
    )
    return link


def produce():
    bars = pd.read_parquet(ROOT / "bars.parquet", filters=[("time", "<", RESERVED)])
    t, ohlc = prices(bars)
    p = ohlc.T.copy()
    del bars, ohlc
    side, anchor = pulse(t, p[:, 1], p[:, 2])
    windows = [(0, int(t[0]), RESERVED)] + [
        (y, max(epoch(f"{y}-01-01"), int(t[0])), epoch(f"{y + 1}-01-01")) for y in range(2020, 2025)
    ]
    periods = []
    # L'intégralité des signaux précède ici toute lecture des pivots ou des étiquettes.
    for year, begin, stop in windows:
        left, right = t.searchsorted(begin - 60), t.searchsorted(stop)
        idx = slice(left, right)
        current = side[idx].copy()
        current[t[idx] + 60 >= stop] = 0
        sig = [stream(t[idx], p[idx], current, k, stop) for k in range(4)]
        periods.append((year, begin, stop, left, right, current, sig))
    catalog = pd.read_parquet(
        ROOT / "catalogue/catalogue.parquet", filters=[("mode", "=", "hl"), ("level", "=", "8000")]
    ).set_index("confirm_time")
    np.testing.assert_array_equal(t[side != 0] + 60, catalog.index)
    labs, eps = cohorts(ROOT)
    outputs = []
    daily = []
    summaries = []
    tracked = []
    grouped = []
    for year, begin, stop, left, right, current, sig in periods:
        lt = {d: period_labels(a, left, right, begin, stop) for d, a in labs.items()}
        periods_labels = classify_period(
            t[left:right],
            p[left:right],
            current,
            anchor[left:right],
            sig,
            catalog,
            lt,
            begin,
            stop,
            left,
            year,
        )
        outputs.append(periods_labels)
        key = daily_counts(lt, periods_labels, begin, stop, year)
        daily.append(key)
        summaries.append(summary(periods_labels, key, lt, year))
        detail, counts = alert_episodes(periods_labels, year, key.day.nunique())
        tracked.append(detail)
        grouped.append(counts)
    full = outputs[0].merge(
        eps[["episode", "cluster", "side"]], how="left", on=["episode", "side"], validate="many_to_one"
    )
    old = legacy(ROOT, full, labs, eps)
    # Une comparaison des périodes de réussite peut relier plusieurs impulsions au même épisode.
    covered = []
    for k in range(4):
        matched = full.loc[(full.k == k) & (full.status == 1)]
        historic = old.loc[(old.k == k) & old.before_stop_14d]
        overlap = matched.loc[matched.timely == 1]
        for source, block in (("descriptive", historic), ("all_success", matched), ("timely", overlap)):
            covered.append(
                {
                    "k": k,
                    "source": source,
                    "movements": block.movement_id.nunique(),
                    "episodes": block[["side", "episode"]].drop_duplicates().shape[0],
                    "clusters": block.cluster.nunique(),
                    "n_clusters": eps.cluster.nunique(),
                    "n_episodes": len(eps),
                }
            )
    for k in range(4):
        s = full[full.k.eq(k) & full.status.eq(1)]
        e = s.groupby(["episode", "side"], as_index=False).agg(
            alerts=("id", "size"), orders=("executed", "sum"), timely=("timely", "sum")
        )
        eps = eps.merge(
            e.rename(columns={col: f"{col}_{k}" for col in ("alerts", "orders", "timely")}),
            how="left",
            on=["episode", "side"],
        )
    day = pd.concat(daily, ignore_index=True)
    results = parallel_map(contrast, daily, workers=3)
    comp = pd.DataFrame([row for result in results for row in result])
    ok = comp.p.notna()
    comp.loc[ok, "holm"] = holm(comp.loc[ok, "p"])
    all_results = {
        "alerts": full,
        "annual_alerts": pd.concat(outputs[1:]),
        "summary": pd.concat(summaries),
        "daily": day,
        "contrasts": comp,
        "episodes": eps.fillna(0),
        "overlap": pd.DataFrame(covered),
        "legacy": old,
        "analogues": examples(full),
        "alert_episodes": pd.concat(tracked),
        "by_episode": pd.concat(grouped),
    }
    for name, frame in all_results.items():
        atomic(
            DEST / f"{name}.csv",
            lambda f, frame=frame: frame.to_csv(f, index=False, float_format="%.12g"),
        )
    print(all_results["summary"].query("year==0 and side==0").to_string(index=False), flush=True)


def main():
    if sha(PROTOCOL) != PROTOCOL.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Protocole modifié")
    ck = [ROOT / ".checkpoints" / f"{step}.json" for step in ("prices", "labels", "catalogue")]
    inputs = [
        ROOT / "bars.parquet",
        ROOT / "labels/up.parquet",
        ROOT / "labels/down.parquet",
        ROOT / "catalogue/catalogue.parquet",
        ROOT / "catalogue/delay_cases.parquet",
    ]
    code = [
        *sorted(Path(__file__).parent.glob("triggers*.py")),
        Path("src/vol25/v2/portfolio_engine.py"),
        Path("src/vol25/v2/passage.py"),
        Path("src/vol25/v2/runner.py"),
        Path("src/vol25/validation.py"),
    ]
    with Campaign(DEST) as manager:
        outputs = {k: v for f in ck for k, v in json.loads(f.read_text())["outputs"].items()}
        if any(sha(f) != outputs[str(f)] for f in inputs):
            raise ValueError("Archive V2 modifiée")
        manager.stage(
            "triggers",
            produce,
            inputs=[*inputs, *ck, *code, PROTOCOL],
            outputs=[DEST / f"{name}.csv" for name in SETS],
        )


if __name__ == "__main__":
    main()
