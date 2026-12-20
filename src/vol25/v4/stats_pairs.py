"""Témoins hors famille et suites opposées. Ces liens restent postérieurs à la prédiction."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .paths import FEATURES, TEST, A
from .stats_blocks import DAY, LENGTHS, NA, Blocks
from .stats_methods import curves


def separated(t, flag):
    """Les alertes sont espacées avant d'observer la suite et sa complétude."""
    if (np.diff(t) <= 0).any():
        raise ValueError("Chronologie invalide")
    out = np.zeros(len(flag), bool)
    last = -14 * DAY
    for j in np.flatnonzero(flag):
        if t[j] - last >= 14 * DAY:
            out[j] = True
            last = t[j]
    return out


def geometry(train, full):
    """Discrétisation en tertiles de découverte. L'appariement n'utilise aucune issue."""
    buckets = []
    params = {}
    for k in ["price", "vol7"]:
        edges = np.quantile(train[k], [1 / 3, 2 / 3])
        buckets.append(np.searchsorted(edges, full[k], side="right"))
        params[k] = edges.tolist()
    regime = 3 * buckets[0] + buckets[1]
    x = train[FEATURES].to_numpy()
    mu = x.mean(0)
    sd = np.maximum(x.std(0), 1.0e-12)
    z = (full[FEATURES].to_numpy() - mu) / sd
    params.update(features=FEATURES, mean=mu.tolist(), sd=sd.tolist())
    t = full.t.to_numpy()
    eligible = np.abs(t[:, None] - t) >= 14 * DAY
    same = regime[:, None] == regime
    dist = np.where(eligible & same, cdist(z, z), np.inf)
    return dist, regime, params


def geometry_history(run):
    root = A / run
    g = pd.read_parquet(root / "grid.parquet")
    train = g[(g.part == "train") & g.eligible]
    z = g[(g.part == "test") & g.eligible].copy()
    marks = pd.read_parquet(
        root / "events/labels.parquet",
        filters=[("side", "=", 1), ("t", ">=", TEST)],
        columns=["t", "complete"],
    )
    z = z.merge(marks, on="t", validate="1:1")
    idx = z.index[z.complete].to_numpy()
    dist, regime, params = geometry(train, z)
    # Rendu pédagogique du même passé, 20 H4 (aucune normalisation globale).
    positions = g.index[g.t.isin(z.t[idx])]
    candles = np.load(root / "scales/H4.npy", mmap_mode="r")[positions, -20:, :].astype(float)
    assert (candles > 0).all()
    candles -= candles[:, 0:1, 0:1].copy()
    scale = np.maximum((candles[:, :, 1] - candles[:, :, 2]).mean(1), 1)
    shape = cdist(
        (candles / scale[:, None, None]).reshape(len(candles), -1),
        (candles / scale[:, None, None]).reshape(len(candles), -1),
    )
    tt = z.t.to_numpy()[idx]
    shape[np.abs(tt[:, None] - tt) < 14 * DAY] = np.inf
    # Pour l'analyse de sélection, appariement additionnel de tous les passés avant censure.
    order = np.argsort(dist, axis=1, kind="stable")
    return {
        "t": z.t.to_numpy(),
        "order": order,
        "dist": dist,
        "regime": regime,
        "full_dist": dist[np.ix_(idx, idx)],
        "shape": shape,
        "params": params,
        "blocks": {k: Blocks.build(run, tt, k) for k in LENGTHS},
    }


def nearest(dist, family, y=None):
    """Témoin hors groupe si y est absent. Sinon voisin pédagogique de suite opposée."""
    different = family[:, None] != family
    allowed = different if y is None else (~different & (y[:, None] != y))
    ok = allowed & (family[:, None] != -2) & (family != -2)
    cost = np.where(ok, dist, np.inf)
    j = cost.argmin(1)
    best = cost[np.arange(len(j)), j]
    return np.where(np.isfinite(best), j, -1), np.where(np.isfinite(best), best, np.nan)


def gross_match(geo, family):
    """Premier contrôle éligible sur la grille avant sélection par le suivi.
    Le tableau des coûts est commun à toutes les méthodes, calcul par lots de rangs.
    """
    out = np.full(len(family), -1)
    active = np.flatnonzero(family != -2)
    for k in range(0, len(family), 32):
        if not len(active):
            break
        contenders = geo["order"][active, k : k + 32]
        cost = geo["dist"][active[:, None], contenders]
        match = (family[contenders] != family[active, None]) & (family[contenders] != -2)
        success = match & np.isfinite(cost)
        j = success.argmax(1)
        winners = np.flatnonzero(success.any(1))
        out[active[winners]] = contenders[winners, j[winners]]
        active = active[(out[active] < 0) & np.isfinite(cost[:, -1])]
    return out


def label_movements(run):
    root = A / run / "events"
    cat = pd.read_parquet(
        root / "catalogue.parquet",
        filters=[
            ("part", "=", "test"),
            ("mode", "=", "hl"),
            ("level", "=", "8000"),
            ("large", "=", True),
        ],
        columns=["movement_id", "start_time", "confirm_time", "end_time", "relation"],
    )
    w = pd.read_parquet(
        root / "windows.parquet",
        filters=[("t", ">=", TEST)],
        columns=["t", "side", "phase", "movement_id", "timely"],
    )
    q = w.merge(cat, on="movement_id", validate="m:1")
    if q.duplicated(["t", "side"]).any():
        raise ValueError("Double rattachement HL8000")
    return q


def means(x):
    return float(np.mean(x)) if len(x) else NA


def sensitivity(x):
    if not len(x):
        return {"denom": 0, "lower": NA, "upper": NA}
    return {"denom": len(x), "lower": means(x == 1), "upper": means(x != 0)}


def annotate(run, side, method, z, geo, registered):
    """Renvoie une occurrence par date de test, y compris les censures et échecs."""
    out = z.sort_values("t").reset_index(drop=True)
    idx = out.index[out.eligible].to_numpy()
    ids = out.index[out.full].to_numpy()
    assert np.array_equal(out.t.to_numpy()[idx], geo["t"])
    date = out.t.to_numpy()
    family = out.family.to_numpy()
    same = family[ids]
    y = out.y.to_numpy()[ids]
    t = date[ids]
    p = out.p.to_numpy()[ids]
    alert = (out.p.to_numpy() >= 0.5) & out.eligible.to_numpy()
    one = np.zeros(len(out), bool)
    for name in ["match_t", "opposite_t", "match_y", "risk_t", "regime"]:
        out[name] = -1
    out["match_distance"] = np.nan
    out.loc[idx, "regime"] = geo["regime"]
    match, cost = nearest(geo["full_dist"], same)
    other, _ = nearest(geo["shape"], same, y)
    out.loc[ids, "opposite_t"] = np.where(other >= 0, t[other], -1)
    out.loc[ids, "match_t"] = np.where(match >= 0, t[match], -1)
    out.loc[ids, "match_y"] = np.where(match >= 0, y[match], -1)
    out.loc[ids, "match_distance"] = cost
    risk = gross_match(geo, family[idx])
    out.loc[idx, "risk_t"] = np.where(risk >= 0, date[idx][risk], -1)
    family_rows = []
    uncertainty = []
    codes = set(registered) | set(np.unique(family))
    full_cluster = out.y_full_cluster.to_numpy()[ids]
    hit = out.hit.to_numpy()[ids]
    cal = out.cal_n.to_numpy()
    reps = out.ref_t.to_numpy()
    start = out.start_time.to_numpy()[ids]
    confirm = out.confirm_time.to_numpy()[ids]
    timely = out.timely.eq(True).to_numpy()[ids]
    for k in sorted(codes):
        all_idx = np.flatnonzero(family == k)
        q = np.flatnonzero(same == k)
        one[all_idx] = separated(date[all_idx], alert[all_idx])
        sel = q[match[q] >= 0]
        controls = match[sel]
        hits = y[q].sum()
        assert np.isin(y[q], [0, 1]).all()
        key = {"run": run, "method": method, "side": side, "family": k}
        for length in LENGTHS:
            blk = geo["blocks"][length]
            info = blk.family(sel, controls, y)
            # Intervalle du taux sur l'ensemble des occurrences, indépendamment des témoins.
            if len(q) != len(sel):
                unpaired = blk.family(q, np.array([], dtype=int), y)
                info["matched_blocks"] = info["blocks"]
                for a in ["lo", "hi", "blocks", "effective"]:
                    info[a] = unpaired[a]
            else:
                info["matched_blocks"] = info["blocks"]
            uncertainty.append(dict(**key, block_days=length, **info))
        ic = uncertainty[-len(LENGTHS)]
        status = (
            "indisponible"
            if k == -2
            else "bruit"
            if k == -1
            else "sans_suivi"
            if not len(q)
            else "sans_temoin"
            if not len(sel)
            else "fragile"
            if min(ic["effective"], ic["control_blocks"]) < 10
            else "mesure"
        )
        raw = idx[family[idx] == k]
        u = q[one[ids][q]]
        exact = q[timely[q]]
        # Comparer des semaines de temps réellement interrogé (42 clôtures H4).
        first = q[timely[q] & one[ids][q]]
        known = out.y.to_numpy()[raw]
        summary = curves(y[q], p[q])
        pred = means(p[q])
        rep = int(reps[all_idx[0]]) if len(all_idx) else int(registered[k])
        g = full_cluster[q]
        row = dict(
            **key,
            status=status,
            ref_t=rep if rep > 0 and k >= 0 else -1,
            total=len(all_idx),
            n=len(q),
            hits=hits,
            failures=len(q) - hits,
            episodes=len(np.unique(g[g >= 0])),
            rate=means(y[q]),
            coverage=len(q) / len(y),
            matched=len(sel),
            unmatched=len(q) - len(sel),
            controls=len(np.unique(controls)),
            matched_rate=means(y[sel]),
            control_rate=means(y[controls]),
            lift=means(y[sel] - y[controls]),
            match_distance=means(cost[sel]),
            match_eligible=(risk[family[idx] == k] >= 0).sum(),
            mean_p=pred,
            cal_n=int(cal[all_idx[0]]) if len(all_idx) else 0,
            brier=means((p[q] - y[q]) ** 2),
            bias=pred - means(y[q]),
            alert_unique=len(u),
            alert_unique_eligible=one[all_idx].sum(),
            false_unique=(y[u] == 0).sum(),
            false_per_week=(y[u] == 0).sum() / (len(y) / 42),
            delay_minutes=means(hit[q][y[q] == 1]),
            captured=len(exact),
            detection_minutes=means((t[exact] - start[exact]) / 60),
            confirmation_minutes=means((t[exact] - confirm[exact]) / 60),
            alert_detection_minutes=means((t[first] - start[first]) / 60),
            opposite_available=(other[q] >= 0).sum(),
            **summary,
            **sensitivity(known),
        )
        family_rows.append(row)
    out["alert"] = alert
    out["alert_unique"] = one
    return out, family_rows, uncertainty
