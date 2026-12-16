"""Étude de premier passage sur un petit pli préparé par le projet local."""
import argparse
import json
import numpy as np
from .analogues import LOCK, PatternBank
from .labels import first_passage
from .hazard import DiscreteHazard
from .metric import PairEncoder, StandardEncoder
from .risks import incidence, integer_vector


def _int(v):
    x = np.asarray(v)
    if x.ndim != 0 or x.dtype.kind not in "iu":
        raise ValueError("scalaire entier attendu")
    return int(x)


def label_fold(data):
    """Vérifie le contrat temporel et convertit les seuils dans la grille fournie.

    Une seule direction. Les timestamps sont des minutes UTC et les prix des
    entiers de cotation. Toute barre de la période verrouillée est refusée.
    """
    times = integer_vector(data["minutes"], "minutes")
    if np.any(times < 0) or np.any(times >= LOCK) or np.any(np.diff(times) <= 0):
        raise ValueError("barres M1 non ordonnées ou période verrouillée")
    if len(data["high"]) != len(times) or len(data["low"]) != len(times):
        raise ValueError("extrêmes et dates désalignés")
    side = _int(data["side"])
    scale = _int(data["steps_per_unit"])
    h = _int(data["horizon"])
    cutoff = _int(data["cutoff"])
    if side not in (-1, 1) or scale <= 0 or str(data["unit"]) not in ("price_units", "mt5_points"):
        raise ValueError("sens ou convention de cotation incorrects")
    if not 0 < h < 2**31 or not 0 < cutoff < LOCK:
        raise ValueError("horizon ou coupure invalide")
    idx = integer_vector(data["entry_index"], "entry_index")
    t = integer_vector(data["decision"], "decision")
    ready = integer_vector(data["available"], "available")
    if (idx.shape != t.shape or t.shape != ready.shape or np.any(idx < 0)
            or np.any(idx >= len(times)) or np.any(ready > t)
            or np.any(ready < 0) or np.any(t >= times[idx]) or np.any(t[1:] < t[:-1])):
        raise ValueError("descripteurs indisponibles ou décision/entrée incorrecte")
    seg = np.r_[0, np.cumsum(np.diff(times) != 1)]
    d, s = first_passage(data["high"], data["low"], idx, data["entry_price"],
                         np.full(len(idx), side), horizon=h, target=16000*scale,
                         adverse=8000*scale, segment=seg)
    return d, s, times[idx]


def _score(y, scores, complete):
    ok = complete & np.isfinite(scores)
    return {"n": int(ok.sum()),
            "brier": float(np.mean((y[ok] - scores[ok]) ** 2)) if ok.any() else None}


def evaluate(data, k=16, seed=0):
    """Sortie JSON et prédictions par décision pour une comparaison CPU exploratoire.

    Brier à échéance sur issues non ambiguës et complètement résolues. Le
    sous-ensemble commun aux méthodes est signalé. Le biais lié aux censures
    informatives reste à examiner. Aucun seuil de trading n'est optimisé.
    """
    d, s, entry = label_fold(data)
    t, g = (integer_vector(data[key], key) for key in ("decision", "groups"))
    x = np.asarray(data["X"], dtype=float)
    cutoff, h = _int(data["cutoff"]), _int(data["horizon"])
    train, test = entry + h < cutoff, t >= cutoff
    if len(g) != len(t) or x.ndim != 2 or len(x) != len(t) or not test.any() or not train.any():
        raise ValueError("pli vide ou variables désalignées")
    if np.intersect1d(g[train], g[test]).size:
        raise ValueError("groupes à cheval sur deux périodes, revoir la purge du pli")
    # Fréquence de base sur le premier candidat de chaque groupe historique.
    rows = np.flatnonzero(train)[np.unique(g[train], return_index=True)[1]]
    base = incidence(d[rows], s[rows], [h], horizon=h)
    ii = np.flatnonzero(test)
    usable = np.isin(s[ii], [0, 1, 2])
    y = (s[ii] == 1).astype(float)
    preds = {"index": ii, "duration": d[ii], "status": s[ii],
             "base_low": np.full(ii.size, base.target_lower[0]),
             "base_high": np.full(ii.size, base.target_upper[0])}
    grid = [v for v in (240,720,1440,4320,10080,20160) if v < h] + [h]
    hazard = DiscreteHazard(grid).fit(x[train], d[train], s[train], g[train])
    forecast = hazard.predict(x[ii])
    preds["echeances"] = forecast.horizons
    for field in ("target_lower","target_upper","adverse_lower","adverse_upper","survival"):
        preds["risques_" + field] = getattr(forecast, field)
    preds["risques_low"] = forecast.target_lower[:, -1]
    preds["risques_high"] = forecast.target_upper[:, -1]
    methods = ["base", "risques"]
    skipped = {}
    for name, encoder in (("euclidien", StandardEncoder()), ("siamois", PairEncoder(seed=seed))):
        if name == "siamois" and any(len(np.unique(g[train & cls])) < 2
                                     for cls in (s == 1, np.isin(s, [0, 2]))):
            skipped[name] = "moins de deux groupes dans au moins une classe"
            continue
        if not np.any(train & np.isin(s, [0, 1, 2])):
            skipped[name] = "aucun cas résolu"
            continue
        bank = PatternBank(encoder, horizon=h, k=k)
        bank.fit(x, d, s, g, t, entry, cutoff=cutoff)
        low, high = np.full(ii.size, np.nan), np.full(ii.size, np.nan)
        ids = np.full((ii.size, k), -1, dtype=np.int64)
        for i, j in enumerate(ii):
            neighbors, _, curve = bank.query(x[j], minute=t[j], group=g[j], horizons=[h])
            ids[i, :len(neighbors)] = neighbors
            if curve is not None:
                low[i], high[i] = curve.target_lower[0], curve.target_upper[0]
        preds[name + "_low"], preds[name + "_high"] = low, high
        preds[name + "_neighbors"] = ids
        methods.append(name)
    common = usable.copy()
    for name in methods:
        common &= np.isfinite(preds[name + "_low"])
    result = {
        "sens": _int(data["side"]), "unite": str(data["unit"]),
        "pas_par_unite": _int(data["steps_per_unit"]), "horizon_M1": h,
        "k": int(k), "graine": int(seed), "coupure_minute_UTC": cutoff,
        "groupes_apprentissage": len(rows), "decisions_test": len(ii),
        "groupes_test": len(np.unique(g[test])), "lignes_purgees": int((~(test | train)).sum()),
        "statuts_test": {str(code): int((s[ii] == code).sum()) for code in (-1, 0, 1, 2, 3)},
        "non_entraines": skipped, "observations_par_intervalle": hazard.n_risk_,
        "echeances": grid,
        "scores_par_decision": {
            name: {"couverture": float(np.isfinite(preds[name + "_low"]).mean()),
                   "scenario_cible_derniere": _score(y, preds[name + "_low"], common),
                   "scenario_cible_premiere": _score(y, preds[name + "_high"], common)}
            for name in methods}
    }
    return result, preds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", help="archive NPZ locale, un seul sens")
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", help="nouvelle archive de prédictions NPZ")
    args = parser.parse_args()
    with np.load(args.fold, allow_pickle=False) as f:
        result, preds = evaluate(f, k=args.k, seed=args.seed)
    if args.out:
        with open(args.out, "xb") as out:
            np.savez_compressed(out, **preds)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
