"""Tests exploratoires des motifs par sens. Les issues et prix futurs sont assemblés après la sélection."""

import numpy as np
import pandas as pd

from vol25.core import table

from .paths import HORIZONS, LIMIT, VIDEO, A, C, bars, csv
from .stats_blocks import DAY, S, circular, holm


def motifs(f, side):
    # Drapeaux disponibles avant l'ouverture d'une position.
    d = side
    quick = f.move60 * d
    return {
        "structure": f.signal == d,
        "filtré": (f.signal == d) & (f.p > 0.33),
        "rupture": f.trend == d,
        "continuation": f.continuation == d,
        "reprise": f.resume == d,
        "compression": (f.H4_compression < 0.75) & (quick > 0) & (f.H4_ret * d > 0),
        "accélération": (f.H4_accel * d > 0) & (f.H4_streak * d >= 3),
        "échec opposé": (f.H4_failed_low if d == 1 else f.H4_failed_high).eq(1) & (quick > 0),
        "épuisement opposé": (f.H4_streak * d <= -3) & (quick > 0) & (f.lower == d),
        "précurseur H1": (f.H1_before_H4 > 0) & (f.H1_breakout == d) & (quick > 0),
        "confirmation H4 après H1": (f.H1_before_H4 > 0) & (f.H4_breakout == d) & (quick > 0),
        "corps absolu": f.body4 * d > 2000,
        "rendement": f.H4_ret * d > 4,
        "corps relatif": f.body4 * d > f.scale * 0.5,
        "partielle H3": (f.partial_H3_mask == 1) & (f.partial_H3_body * d > 0.5) & (quick > 0),
        "clôturée H3": (f.partial_H3_mask == 1) & (f.H3_mask == 1) & (f.H3_body * d > 0.5) & (quick > 0),
    }


def outside(f):
    # Aucune résolution, référence de 20 H4 ou sortie conventionnelle ne doit recouvrir la vidéo.
    return (f.t >= VIDEO[1] + 20 * 14400) | ((f.t + 14 * DAY + 180) < VIDEO[0])


def scorecard(z, calendar_days):
    scored = z[z.p.notna()]
    test = scored[scored.status.isin([0, 1, 2])]
    hit = test.status.eq(1)
    fired = test.selected
    pos = test[hit]
    taken = test[fired & hit]
    e = pos.episode.nunique()
    return {
        "n": len(z),
        "scored": len(scored),
        "coverage": len(scored) / len(z),
        "resolved": len(test),
        "wins": len(pos),
        "alerts": int(scored.selected.sum()),
        "alerts_resolved": int(fired.sum()),
        "tp": len(taken),
        "precision": hit[fired].mean(),
        "fp_week": 7 * (fired & ~hit).sum() / calendar_days,
        "episodes": e,
        "episodes_taken": taken.episode.nunique(),
        "recall": taken.episode.nunique() / e if e else np.nan,
        "delay_min": ((taken.fill_time - taken.episode) / 60).median() if len(taken) else np.nan,
        "lead_target": taken.duration_20160.median() if len(taken) else np.nan,
        "potential_median": test.loc[fired, "known_potential"].dropna().median()
        if test.loc[fired, "known_potential"].notna().any()
        else np.nan,
        "forecast": test.p.mean(),
        "observed": hit.mean(),
        "brier": ((hit.astype(float) - test.p) ** 2).mean(),
        "nonsignal": int((~z.selected).sum()),
        "ambiguous": int(z.status.eq(3).sum()),
        "missing": int((z.status < 0).sum()),
    }


def reliability(f):
    rows = []
    for (fold, cell), group in f[f.p.notna()].groupby(["fold", "cell"]):
        z = group[group.status.isin([0, 1, 2])]
        if z.empty:
            continue
        valid = z.status.eq(1).to_numpy(float)
        a = int(z.t.min() // DAY)
        b = int(z.t.max() // DAY)
        n = max(56, b - a + 1)
        daily = np.zeros((n, 3))
        np.add.at(
            daily,
            z.t.to_numpy() // DAY - a,
            np.column_stack((valid, (valid - z.p) ** 2, np.ones(len(z)))),
        )
        boot = circular(daily, 56)
        boot = boot[boot[:, -1] > 0]
        p = boot[:, 0] / boot[:, 2]
        loss = boot[:, 1] / boot[:, 2]
        assert z.p.nunique() == 1
        num = z[z.status == 1].episode.value_counts()
        rows.append(
            {
                "side": int(z.side.iloc[0]),
                "fold": fold,
                "cell": cell,
                "p": z.p.iloc[0],
                "n_train": z.n_train.iloc[0],
                "episodes_train": z.ep_train.iloc[0],
                "n": len(group),
                "resolved": len(z),
                "wins": int(valid.sum()),
                "events": len(num),
                "largest_share": (num.max() / num.sum() if len(num) else np.nan),
                "observed": valid.mean(),
                "lo": np.quantile(p, 0.025),
                "hi": np.quantile(p, 0.975),
                "brier": daily[:, 1].sum() / len(z),
                "brier_lo": np.quantile(loss, 0.025),
                "brier_hi": np.quantile(loss, 0.975),
                "blocks": n / 56,
                "draws": len(boot),
                "weak": bool(len(num) < 3 or n < 8 * 56),
            }
        )
    return rows


def frequency(f, side, h):
    outcomes = []
    status = f[f"status_{h}"]
    dur = f[f"duration_{h}"]
    end = f.fill_time + dur * 60
    valid = status.isin([0, 1, 2])
    for tag, sel in (("total", np.ones(len(f), bool)), ("valid", f.valid), ("filtered", f.selected)):
        x = status[sel]
        n = int(valid[sel].sum())
        w = int(x.eq(1).sum())
        a = int(x.eq(3).sum())
        m = sel & (status == -1) & (f.fill_time > 0)
        outcomes.append(
            {
                "side": side,
                "scope": tag,
                "horizon": h,
                "n": len(x),
                "resolved": n,
                "wins": w,
                "adverse": int(x.eq(2).sum()),
                "expiry": int(x.eq(0).sum()),
                "ambiguous": a,
                "no_fill": int((sel & (f.fill_time < 0)).sum()),
                "gap": int((m & (end < LIMIT - 60)).sum()),
                "boundary": int((m & (end >= LIMIT - 60)).sum()),
                "precision": w / n if n else np.nan,
                "worst": w / (n + a) if n + a else np.nan,
                "best": (w + a) / (n + a) if n + a else np.nan,
            }
        )
    return outcomes


def treated_net(b, f, side):
    # Observations isolées, 0,25 unité. Même règle de latence à la sortie après révélation d'un contact.
    entry = f.i.to_numpy() + 2
    exit_i = entry + f.duration_20160.to_numpy() + 1
    times = b.time.to_numpy()
    px = np.rint(b.open.to_numpy() * 100).astype("i8")
    net = np.full(len(f), np.nan)
    valid = f.status.isin([0, 1, 2]).to_numpy() & (entry < len(b)) & (exit_i < len(b))
    k = np.flatnonzero(valid)
    k = k[
        (times[exit_i[k]] == f.label_end.to_numpy()[k] + 60)
        & (times[entry[k]] == f.fill_time.to_numpy()[k])
    ]
    net[k] = 0.25 * (side * (px[exit_i[k]] - px[entry[k]]) / 100 - 100)
    return net


def matched(z, outcome, block=56, draws=5000):
    """Appariement par cellule et année avec remise, poids des témoins fixés avant rééchantillonnage."""
    x = z[z[outcome].notna()].copy()
    if not len(x):
        return {}
    structure = x.groupby(["fold", "cell"]).active
    n = structure.transform("sum")
    m = structure.transform("size") - n
    mask = (n > 0) & (m > 0)
    if not mask.any():
        return {}
    weight = np.where(x.active, 1, n / m.where(m > 0, 1)) * mask
    x = x[mask]
    weight = weight[mask]
    y = x[outcome].to_numpy(float)
    a = weight * x.active.to_numpy()
    b = weight * (~x.active).to_numpy()
    day = x.t.to_numpy() // DAY
    stats = np.zeros((max(block, day.max() - day.min() + 1), 4))
    np.add.at(stats, day - day.min(), np.column_stack((a * y, b * y, a, b)))
    diff = (y @ a / a.sum()) - (y @ b / b.sum())
    boot = circular(stats, block, draws)
    boot = boot[(boot[:, 2] > 0) & (boot[:, 3] > 0)]
    if not len(boot):
        return {}
    sim = boot[:, 0] / boot[:, 2] - boot[:, 1] / boot[:, 3]
    lo, hi = np.quantile(sim, [0.025, 0.975])
    p = (1 + int((abs(sim - diff) >= abs(diff) - 1e-10).sum())) / (len(sim) + 1)
    return {
        "treated": int((a > 0).sum()),
        "controls": int((b > 0).sum()),
        "mean": y @ a / a.sum(),
        "counterfactual": y @ b / b.sum(),
        "delta": diff,
        "lo": lo,
        "hi": hi,
        "p": p,
        "draws": len(sim),
    }


def analyze(f, pattern, side, scope):
    data = f[f.valid & f.status.isin([0, 1, 2])]
    if scope == "outside":
        data = data[outside(data)]
    rows = []
    for name, present in pattern.items():
        x = data.assign(active=present.loc[data.index])
        on = x[x.active]
        kept = on[on.win]
        row = {
            "pattern": name,
            "side": side,
            "sample": scope,
            "n": len(on),
            "wins": len(kept),
            "events": kept.episode.nunique(),
            "dates": on.t.nunique(),
            "rate": on.win.mean(),
            "opposite": int((on.outcome == "inverse").sum()),
            "medium": int((on.outcome == "12 à 16 k").sum()),
            "quiet": int((on.outcome == "sans franchissement").sum()),
            "unknown": int((on.outcome == "incomplet").sum()),
            "first": on.t.min(),
            "last": on.t.max(),
            "weak": bool(len(on) < 80 or kept.episode.nunique() < 3),
        }
        for key in ("win", "net"):
            values = matched(x, key)
            row.update({key + "_" + k: v for k, v in values.items()})
        rows.append(row)
    return rows


def main():
    sig = pd.read_parquet(A / "market/signals.parquet")
    sig = sig[sig.t % 14400 == 0]
    label = pd.read_parquet(A / "market/labels.parquet")
    columns = [
        "i",
        "t",
        "H4_mask",
        "H4_compression",
        "H4_ret",
        "H4_accel",
        "H4_streak",
        "H4_failed_low",
        "H4_failed_high",
        "H4_breakout",
        "H1_before_H4",
        "H1_breakout",
        "H3_body",
        "H3_mask",
        "partial_H3_body",
        "partial_H3_mask",
    ]
    features = pd.read_parquet(A / "data/features.parquet", columns=columns)
    b = bars()
    rows = []
    horizons = []
    tests = []
    calibration = []
    periods = []
    for side, name in [(-1, "down"), (1, "up")]:
        f = sig.merge(features, on=["i", "t"], validate="one_to_one")
        f["p"] = f["p_" + name]
        f["n_train"] = f["n_" + name]
        f["ep_train"] = f["events_" + name]
        f["cell"] = 2 * (f.scale > 4000).astype(int) + (f.momentum * side > 0)
        f["selected"] = f.valid & (f.signal == side) & (f.p > 0.33)
        assert not (f.selected & (f.H4_mask == 0)).any()
        pattern = motifs(f, side)
        traces = pd.DataFrame(pattern)
        # Jointure rétrospective uniquement.
        f = f.merge(label[label.side == side], on=["i", "t"], validate="one_to_one")
        opposite = label[label.side == -side].set_index("t").status
        f["opposite"] = f.t.map(opposite)
        observed = (f.observed >= 20160) | ((f.first_adverse > 0) & (f.first_adverse <= 20160))
        f["known_potential"] = f.potential.where(observed)
        f["win"] = f.status.eq(1)
        f["outcome"] = np.select(
            [
                f.win,
                ~f.status.isin([0, 1, 2]),
                f.known_potential.between(12000, 16000),
                f.opposite.eq(1),
                ~f.opposite.isin([0, 1, 2]),
            ],
            ["succès", "incomplet", "12 à 16 k", "inverse", "incomplet"],
            default="sans franchissement",
        )
        f["net"] = treated_net(b, f, side)
        f["outside"] = outside(f)
        traces.loc[~f.valid] = False
        keys = [
            "t",
            "i",
            "side",
            "regime",
            "outside",
            "status",
            "episode",
            "p",
            "selected",
            "outcome",
            "net",
            "known_potential",
        ]
        rows.append(pd.concat([f[keys], traces], axis=1))
        for h in HORIZONS:
            horizons.extend(frequency(f, side, h))
        calibration.extend(reliability(f))
        for sample in ("all", "outside"):
            tests.extend(analyze(f, pattern, side, sample))
        for (year, regime), z in f.groupby(["fold", "regime"]):
            periods.append(
                dict(
                    fold=year,
                    side=side,
                    regime=regime,
                    seed="déterministe",
                    **scorecard(z, int((f[f.fold == year].t // DAY).nunique())),
                )
            )
    table(S / "motifs.parquet", pd.concat(rows, ignore_index=True))
    result = pd.DataFrame(tests)
    # Une famille exploratoire conjointe motifs × sens × métrique, par échantillon.
    for sample, g in result.groupby("sample"):
        vals = np.column_stack((g.win_p, g.net_p)).reshape(-1)
        adj = holm(vals).reshape(-1, 2)
        result.loc[g.index, "win_holm"] = adj[:, 0]
        result.loc[g.index, "net_holm"] = adj[:, 1]
    csv(C / "motifs.csv", result)
    csv(C / "horizons.csv", pd.DataFrame(horizons))
    csv(C / "calibration_reference.csv", pd.DataFrame(calibration))
    csv(C / "detection_reference.csv", pd.DataFrame(periods))
