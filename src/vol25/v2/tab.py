"""Références tabulaires, risques, ablations et actualisations sur plis purgés."""

import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from vol25.core import RESERVED, array, atomic, epoch, save, table
from vol25.data import ALL_SCALES
from vol25.hpc import parallel_map

from .passage import plan
from .tab_risk import cohort, competing, evaluate_risks, limited, neighbor, records, weights

DAY = 86400
KEYS = [
    "status",
    "status28",
    "duration",
    "duration28",
    "decision_time",
    "fill_time",
    "label_end",
    "label_end28",
    "episode",
    "episode28",
    "drawdown",
    "potential",
    "observed",
    "first_adverse",
]
RISK_NAMES = ("knn", "kit_pair", "hazard")


def columns(names, omit=None, short=False, order=True):
    cols = []
    for i, name in enumerate(names):
        if omit and (name.startswith(omit + "_") or name.endswith("_before_" + omit)):
            continue
        if not order and "_before_" in name:
            continue
        if short and name.split("_", 1)[1] not in {"body", "upper", "lower", "ret", "mask", "age"}:
            continue
        cols.append(i)
    return np.array(cols)


def resolved(lab, ids, budget):
    s = lab.status.to_numpy()
    return limited(ids[np.isin(s[ids], [0, 1, 2])], budget)


def fit_linear(x, y, w, c=0.003):
    if not len(y):
        raise ValueError("Apprentissage sans cible résolue")
    if y.min() == y.max():
        return np.zeros(x.shape[1]), float(logit((y.sum() + 0.5) / (len(y) + 1))), 0
    loc = x.mean(axis=0, dtype=float)
    scale = x.std(axis=0, dtype=float)
    scale = np.where(scale > 1.0e-8, scale, 1.0)
    z = (x - loc) / scale
    model = LogisticRegression(C=c, max_iter=80, tol=1e-5).fit(z, y, sample_weight=w)
    beta = model.coef_[0] / scale
    return beta, float(model.intercept_[0] - loc @ beta), int(model.n_iter_[0])


def linear_predict(model, x):
    b, a, _ = model
    return expit(x @ b + a)


def select_linear(x, y, w, xv, yv):
    candidates = []
    for c in (0.0003, 0.003, 0.03):
        lin = fit_linear(x, y, w, c)
        loss = float(np.mean((linear_predict(lin, xv) - yv) ** 2)) if len(yv) else None
        candidates.append((c, loss, lin))
    best = min(candidates, key=lambda r: r[1] if r[1] is not None else np.inf)
    return (
        best[0],
        best[2],
        [{"C": c, "brier_valid": loss, "iterations": lin[2]} for c, loss, lin in candidates],
    )


def validate_fold(t, lab, fold, year):
    if year not in (2022, 2023, 2024) or np.any(np.diff(t) <= 0):
        raise ValueError("Dates du pli invalides")
    v = fold["infer"]
    if np.any(t[v] >= RESERVED) or not np.all(np.diff(v) == 1):
        raise ValueError("Inférence non contiguë ou réservée")
    np.testing.assert_array_equal(t, lab.decision_time)
    for train, valid in [("train", "valid"), ("valid", "cal"), ("cal", "tune")]:
        i = fold[train]
        cut = t[fold[valid][0]]
        if (
            t[i].max() + 40321 * 60 >= cut
            or lab.label_end28.to_numpy()[i].max() >= cut
            or (lab.fill_time.to_numpy()[i] <= t[i]).any()
        ):
            raise ValueError("Purge ou latence invalide")


def updating_rows(t, lab, cutoff):
    """Le masque n'utilise que des groupes déjà résolus dans la marge de sécurité."""
    boundary = np.searchsorted(t, cutoff - 40321 * 60)
    right = np.searchsorted(t, cutoff)
    s = lab.status.to_numpy()[:right]
    r = lab.label_end.to_numpy()[:right]
    ep = lab.episode.to_numpy()[:right]
    margin = ep[boundary:][(r[boundary:] < cutoff) & (ep[boundary:] >= 0)]
    ok = np.isin(s[:boundary], [0, 1, 2]) & (r[:boundary] > t[:boundary]) & (r[:boundary] < cutoff)
    pool = np.flatnonzero(ok)
    return pool[~np.isin(ep[pool], np.unique(margin))]


def updates(x, t, lab, fold, budget, feature_ix, c, models):
    """Routine logistique compacte, même grille de scores et même budget de mise à jour."""
    infer = fold["infer"]
    ts = t[infer]
    probs = {}
    notes = []
    cache = {}
    for mode in ("frozen", "monthly", "weekly"):
        if mode == "monthly":
            change = (
                np.flatnonzero(np.diff(ts.astype("datetime64[s]").astype("datetime64[M]").astype(int)))
                + 1
            )
        elif mode == "weekly":
            change = np.flatnonzero(np.diff((ts - ts[0]) // (7 * DAY))) + 1
        else:
            change = np.empty(0, dtype=int)
        cuts = np.r_[0, change, len(ts)]
        p = np.empty(len(ts))
        for j in range(len(cuts) - 1):
            a, b = cuts[j], cuts[j + 1]
            cutoff = ts[a]
            if cutoff not in cache:
                pool = updating_rows(t, lab, cutoff)
                ix = limited(pool, budget)
                y = lab.status.to_numpy()[ix] == 1
                w = weights(y, cohort(lab, ix))
                model = fit_linear(x[np.ix_(ix, feature_ix)], y, w, c)
                info = {
                    "cutoff": int(cutoff),
                    "n": len(ix),
                    "last": int(t[ix[-1]]),
                    "max_label_end": int(lab.label_end.to_numpy()[ix].max()),
                    "positive": int(y.sum()),
                    "events": len(np.unique(lab.episode.to_numpy()[ix[y]])),
                }
                cache[cutoff] = (model, info)
            model, info = cache[cutoff]
            p[a:b] = linear_predict(model, x[np.ix_(infer[a:b], feature_ix)])
            notes.append({"mode": mode, "last_decision": int(ts[b - 1]), **info})
        probs["logit_" + mode] = p
    models["updates"] = (feature_ix, cache)
    return probs, notes


def quantiles(x, iq, features, lab, infer, test, seed, models, folder, stop):
    """Quantiles des trajectoires entièrement observées jusqu'à invalidation ou 14 jours."""
    seen = (lab.observed.to_numpy() >= 20160) | (
        (lab.first_adverse.to_numpy() > 0) & (lab.first_adverse.to_numpy() <= 20160)
    )
    valid = seen[test] & (lab.fill_time.to_numpy()[test] + 20160 * 60 <= stop)
    cut = iq[seen[iq]]
    if not len(cut):
        return {"status": "Aucune trajectoire complète"}
    train = x[np.ix_(cut, features)]
    query = x[np.ix_(infer, features)]
    groups = cohort(lab, cut)
    w = weights(lab.status.to_numpy()[cut], groups)
    pos = np.searchsorted(infer, test)
    values = {"decision_time": lab.decision_time.to_numpy()[infer]}
    metrics = {"n_train": len(cut), "n_test": int(valid.sum())}
    for col in ("potential", "duration", "drawdown"):
        true = lab[col].to_numpy()
        if col == "drawdown":
            true = (true >= 8000).astype(float)
        levels = (0.1, 0.5, 0.9) if col != "drawdown" else (0.5,)
        raw = []
        for q in levels:
            params = {
                "num_leaves": 7,
                "n_estimators": 18,
                "learning_rate": 0.08,
                "n_jobs": 1,
                "verbosity": -1,
                "min_child_samples": 32,
                "random_state": seed,
                "deterministic": True,
                "force_col_wise": True,
            }
            if col == "drawdown":
                model = lgb.LGBMRegressor(objective="regression", **params)
            else:
                model = lgb.LGBMRegressor(objective="quantile", alpha=q, **params)
            model.fit(train, true[cut], sample_weight=w)
            raw.append(model.booster_.predict(query, num_threads=1))
            models[f"risk_{col}_{q}"] = (features, model)
        sorted_pred = np.sort(np.stack(raw), axis=0)
        for q, p in zip(levels, sorted_pred, strict=True):
            key = f"{col}_{q}"
            values[key] = p.astype(np.float32)
            if valid.any():
                err = true[test[valid]] - p[pos[valid]]
                metrics[key] = {
                    "bias": float(-err.mean()),
                    "mae": float(np.abs(err).mean()),
                    "pinball": float(np.maximum(err * q, err * (q - 1)).mean()),
                }
                if col == "drawdown":
                    metrics[key]["brier"] = float(np.mean(err**2))
        if len(raw) > 1 and valid.any():
            hit = (sorted_pred[0, pos] <= true[test]) & (sorted_pred[-1, pos] >= true[test])
            metrics[col + "_coverage"] = float(hit[valid].mean())
    table(folder / "quantiles.parquet", pd.DataFrame(values))
    return metrics


def side_run(root, year, seed, cfg, x, t, names, fold, side, folder):
    tic = time.monotonic()
    folder.mkdir(parents=True, exist_ok=True)
    lab = pd.read_parquet(root / "labels" / f"{side}.parquet", columns=KEYS)
    validate_fold(t, lab, fold, year)
    budget = cfg["budget"]
    tr = resolved(lab, fold["train"], budget)
    valid = resolved(lab, fold["valid"], budget)
    infer, test = fold["infer"], fold["test"]
    pos = np.searchsorted(infer, test)
    stop = min(epoch(f"{year + 1}-01-01"), epoch(cfg["stop"]))
    xq = x[infer[0] : infer[-1] + 1]
    xt = x[tr]
    y = lab.status.to_numpy() == 1
    w = weights(y[tr], cohort(lab, tr))
    c, lin, curve = select_linear(xt, y[tr], w, x[valid], y[valid])
    prior = y[tr].mean()
    probs = {"frequency": np.full(len(infer), prior), "logit": linear_predict(lin, xq)}
    models = {"logit": lin, "frequency": prior}
    info = {
        "training_rows": len(tr),
        "training_successes": int(y[tr].sum()),
        "training_episodes": int(np.unique(lab.episode.to_numpy()[tr[y[tr]]]).size),
        "logit": curve,
        "C": c,
        "skipped": [],
    }
    booster = lgb.LGBMClassifier(
        n_estimators=70,
        num_leaves=7,
        min_child_samples=32,
        learning_rate=0.06,
        random_state=seed,
        n_jobs=1,
        verbosity=-1,
        feature_fraction=0.75,
        deterministic=True,
        force_col_wise=True,
    )
    if len(np.unique(y[valid])) == 2:
        booster.fit(
            xt,
            y[tr],
            sample_weight=w,
            eval_set=[(x[valid], y[valid])],
            callbacks=[lgb.early_stopping(7, verbose=False)],
        )
    else:
        booster.fit(xt, y[tr], sample_weight=w)
    probs["lightgbm"] = booster.booster_.predict(xq, num_threads=1)
    models["lightgbm"] = booster
    info["lightgbm"] = {"best": booster.best_iteration_, "history": booster.evals_result_}
    deltas = []
    cols = {}
    for scale in ALL_SCALES:
        cols["no_" + scale] = columns(names, omit=scale)
    cols["without_order"] = columns(names, order=False)
    cols["short_context"] = columns(names, short=True)
    # Toutes les ablations sont réajustées. Une seule multiplication calcule les logits.
    coefficients = []
    offsets = []
    for method, use in cols.items():
        model = fit_linear(xt[:, use], y[tr], w, c)
        models[method] = (use, model)
        padded = np.zeros(len(names))
        padded[use] = model[0]
        coefficients.append(padded)
        offsets.append(model[1])
    variants = expit(xq @ np.stack(coefficients).T + offsets)
    eligible = np.isin(lab.status.to_numpy()[test], [0, 1, 2]) & (lab.label_end.to_numpy()[test] <= stop)
    truth = y[test[eligible]]
    for j, method in enumerate(cols):
        if method.startswith("no_"):
            candidate = variants[pos[eligible], j]
            base = probs["logit"][pos[eligible]]
            delta = (candidate - truth) ** 2 - (base - truth) ** 2
            deltas.append(
                {
                    "name": method,
                    "n": len(delta),
                    "brier": float(((candidate - truth) ** 2).mean()),
                    "delta_vs_all": delta.mean(),
                    "seed": seed,
                    "year": year,
                    "side": side,
                }
            )
        else:
            probs[method] = variants[:, j]
    table(folder / "ablation.parquet", pd.DataFrame(deltas))
    array(folder / "ablation.npy", variants[:, : len(ALL_SCALES)].astype(np.float32))
    del variants
    partial = np.load(root / "native/partial.npy", mmap_mode="r")
    augment = fit_linear(np.column_stack([xt, partial[tr]]), y[tr], w, c)
    k = xt.shape[1]
    probs["partial"] = expit(
        xq @ augment[0][:k] + partial[infer[0] : infer[-1] + 1] @ augment[0][k:] + augment[1]
    )
    models["partial"] = augment
    for months in [3, 6, 12, 24]:
        end = pd.Timestamp(int(t[fold["train"][-1]]), unit="s", tz="UTC")
        start = int((end - pd.DateOffset(months=months)).timestamp())
        if start < t[0]:
            info["skipped"].append(f"logit_{months}m historique trop court")
            continue
        pool = fold["train"]
        ix = resolved(lab, pool[t[pool] >= start], budget)
        key = f"logit_{months}m"
        lin = fit_linear(x[ix], y[ix], weights(y[ix], cohort(lab, ix)), c)
        probs[key] = linear_predict(lin, xq)
        models[key] = lin
    compact = np.array([j for j, n in enumerate(names) if n.split("_", 1)[1] in ("ret", "trend")])
    dynamic, trace = updates(x, t, lab, fold, budget, compact, c, models)
    probs.update(dynamic)
    table(folder / "updates.parquet", pd.DataFrame(trace))
    dense = np.array(
        [
            names.index(f"{s}_{what}")
            for s in ("M1", "M5", "M15", "H1", "H4")
            for what in ("ret", "trend")
        ]
    )
    ix = limited(fold["train"], budget)
    curves = {}
    curves["hazard"], info["risk_counts"] = competing(x, infer, lab, ix, compact, folder, models)
    for method in ("knn", "kit_pair"):
        curve, audit = neighbor(x, infer, lab, ix, dense, method, seed, cfg["epochs"], folder, models)
        info[method] = audit
        if curve is not None:
            curves[method] = curve
        else:
            info["skipped"].append(method)
    for method, est in curves.items():
        array(folder / f"{method}_incidence.npy", est)
        raw = est[:, 5, 0]
        info[method + "_prior_substitutions"] = int((~np.isfinite(raw)).sum())
        probs[method] = np.where(np.isfinite(raw), raw, prior)
    info["quantiles"] = quantiles(x, tr, compact, lab, infer, test, seed, models, folder, stop)
    evaluate_risks(lab, test, pos, curves, folder, stop)
    comp = []
    for key, p in probs.items():
        result, _ = records(p[pos[eligible]], truth)
        comp.append({"name": key, "year": year, "seed": seed, "side": side, **result})
    table(folder / "scores.parquet", pd.DataFrame(comp))
    atomic(folder / "models.joblib", lambda p: joblib.dump(models, p))
    info["seconds"] = time.monotonic() - tic
    save(folder / "summary.json", info)
    print(year, seed, side, info["seconds"], "s", flush=True)
    return probs


def job(args):
    root, year, seed, cfg = args
    with threadpool_limits(limits=1):
        x = np.load(root / "native/descriptors.npy", mmap_mode="r")
        t = np.load(root / "native/times.npy", mmap_mode="r")
        names = json.loads((root / "native/descriptor_names.json").read_text())
        directory = root / "tab" / str(year) / str(seed)
        with np.load(root / "splits" / f"{year}.npz") as z:
            fold = {k: z[k] for k in z.files}
        results = [
            side_run(root, year, seed, cfg, x, t, names, fold, s, directory / "extras" / s)
            for s in ("down", "up")
        ]
        if set(results[0]) != set(results[1]):
            raise ValueError("Sens manquant, consulter extras")
        for method in results[0]:
            values = np.stack([r[method] for r in results], axis=1).astype(np.float32)
            if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
                raise ValueError(f"Score invalide {method}")
            array(directory / f"{method}.npy", values)
        return {
            "year": year,
            "seed": seed,
            "models": list(results[0]),
            "predictions": len(fold["infer"]),
        }


def run(root, profile):
    root = Path(root)
    cfg = plan()[profile]
    jobs = [(root, year, seed, cfg) for year in cfg["folds"] for seed in cfg["seeds"]]
    data = parallel_map(job, jobs, workers=min(4, len(jobs)))
    save(root / "tab" / "summary.json", data)
    return data
