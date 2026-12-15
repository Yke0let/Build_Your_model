"""References, calibrated forecasts, chronological ensembles and risk regressions."""

import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .core import atomic, save
from .validation import check_time

BASE = ["frequency", "logit", "forest", "xgboost", "lightgbm"]


def fitted(model, x, y, test, path):
    model.fit(x, y)
    atomic(path, lambda p: joblib.dump(model, p))
    p = model.predict_proba(test)
    loaded = joblib.load(path)
    np.testing.assert_allclose(p[:32], loaded.predict_proba(test[:32]), atol=1e-7)
    return p


def tune(x, y, times, seed, limit, out):
    """Bounded chronological holdout. Maximally delayed labels resolve before validation."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=2),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=2),
    )

    def trial_fn(trial):
        c = trial.suggest_float("C", 1.0e-4, 2.0, log=True)
        losses = []
        for j, r in enumerate((0.60, 0.80)):
            cut = times[int(r * len(y))]
            selected = times < cut - 241 * 60
            val = slice(int(r * len(y)), int((r + 0.20) * len(y)))
            model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=400))
            model.fit(x[selected], y[selected])
            losses.append(log_loss(y[val], model.predict_proba(x[val]), labels=[0, 1, 2]))
            trial.report(np.mean(losses), j)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return np.mean(losses)

    study.optimize(trial_fn, n_trials=limit)
    study.trials_dataframe().to_csv(out / "trials.csv", index=False)
    return study.best_params["C"]


def baselines(x, y, train, infer, times, out, seed, max_trials):
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    c = tune(x[train], y[train], times[train], seed, max_trials, out)
    models = {
        "frequency": DummyClassifier(strategy="prior"),
        "logit": make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=400)),
        "forest": RandomForestClassifier(
            n_estimators=80, max_depth=9, min_samples_leaf=24, n_jobs=2, random_state=seed
        ),
        "xgboost": XGBClassifier(
            device="cpu",
            disable_default_eval_metric=1,
            n_estimators=72,
            max_depth=4,
            learning_rate=0.05,
            n_jobs=2,
            tree_method="hist",
            random_state=seed,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=72, num_leaves=15, learning_rate=0.05, n_jobs=2, verbosity=-1, random_state=seed
        ),
    }
    result = {}
    for name, model in models.items():
        features = pd.DataFrame(x) if name == "lightgbm" else x
        result[name] = fitted(
            model,
            features.iloc[train] if name == "lightgbm" else x[train],
            y[train],
            features.iloc[infer] if name == "lightgbm" else x[infer],
            out / f"{name}.joblib",
        )
    return result


def risks(x, lab, train, test, out, seed):
    cols = {}
    u = lab.scale.to_numpy()
    for side in ("down", "up"):
        for key in ("mfe", "mae", "pullback"):
            cols[f"{side}_{key}_atr"] = lab[f"{side}_{key}"].to_numpy() / u
        cols[f"{side}_minutes"] = lab[f"{side}_minutes"].to_numpy()
        cols[f"{side}_correction"] = lab[f"{side}_reason"].eq("pullback").to_numpy(float)
    target = pd.DataFrame(cols)
    keep = np.isfinite(target.iloc[train]).all(axis=1)
    model = ExtraTreesRegressor(
        n_estimators=48, min_samples_leaf=48, max_depth=10, n_jobs=2, random_state=seed
    )
    model.fit(x[train[keep]], target.iloc[train[keep]])
    atomic(out / "risk.joblib", lambda p: joblib.dump(model, p))
    trees = joblib.load(out / "risk.joblib").estimators_
    pred = np.stack([e.predict(x[test]) for e in trees])
    result = pd.DataFrame(pred.mean(0), columns=target.columns)
    for j, key in enumerate(target.columns):
        result[f"{key}_sd"] = pred[:, :, j].std(0)
    return result


def combine(raw, lab, times, ncal, cut, out, seed, embargo):
    # The first sub-block calibrates. The second fits consensus. The last fixes the alert budget.
    t1 = times[ncal // 3]
    t2 = times[2 * ncal // 3]
    resolved = lab.label_end.to_numpy()
    y = lab.y.fillna(-2).astype(int).to_numpy() + 1
    a = (times < t1 - embargo * 60) & (resolved < t1) & (y >= 0)
    b = (times >= t1) & (times < t2 - embargo * 60) & (resolved < t2) & (y >= 0)
    if any(len(np.unique(y[s])) < 3 for s in (a, b)):
        raise ValueError("Calibration sans trois classes")
    check_time(times[ncal:], times[ncal:], resolved=resolved[a | b], cutoff=cut)
    methods = []
    calibrated = {}
    calibrators = {}
    for key, values in raw.items():
        if key == "frequency":
            calibrated[key] = values
            continue
        z = np.log(np.asarray(values, float).clip(1e-8, 1))
        model = LogisticRegression(C=0.1, max_iter=400).fit(z[a], y[a])
        calibrated[key] = model.predict_proba(z)
        calibrators[key] = model
        if "_no_" not in key and key not in ("gan_real_only",):
            methods.append(key)
    allp = np.stack([calibrated[k] for k in methods], axis=1)
    z = allp.reshape(len(times), -1)
    meta = LogisticRegression(C=0.2, max_iter=400, random_state=seed).fit(z[b], y[b])
    calibrated["stacking"] = meta.predict_proba(z)
    calibrated["mean"] = allp.mean(1)
    loss = np.array([log_loss(y[b], p[b], labels=[0, 1, 2]) for p in allp.transpose(1, 0, 2)])
    weights = softmax(-loss * 100)
    calibrated["weighted_mean"] = (allp * weights[None, :, None]).sum(1)
    counts = np.eye(3)[allp.argmax(2)].sum(1)
    calibrated["vote"] = (counts + 1) / (len(methods) + 3)
    bundle = {
        "methods": methods,
        "calibrators": calibrators,
        "meta": meta,
        "weights": weights,
        "cal_end": t1,
        "meta_end": t2,
    }
    atomic(out / "consensus.joblib", lambda p: joblib.dump(bundle, p))
    saved = joblib.load(out / "consensus.joblib")
    np.testing.assert_allclose(saved["meta"].predict_proba(z[:20]), calibrated["stacking"][:20])
    valid = (times >= cut) & (y >= 0)
    errors = allp[valid].argmax(2) != y[valid, None]
    joint = errors.astype(float).T @ errors / len(errors)
    pd.DataFrame(joint, index=methods, columns=methods).to_csv(out / "joint_errors.csv")
    consensus_loss = log_loss(y[valid], calibrated["mean"][valid], labels=[0, 1, 2])
    save(
        out / "marginal.json",
        {
            method: float(
                log_loss(
                    y[valid],
                    (allp[valid].sum(1) - allp[valid, j]) / (len(methods) - 1),
                    labels=[0, 1, 2],
                )
                - consensus_loss
            )
            for j, method in enumerate(methods)
        },
    )
    return calibrated, (times >= t2) & (times < cut)


def alert(prob, reference, q=0.99):
    scores = np.maximum(prob[:, 0], prob[:, 2])
    threshold = float(np.quantile(scores[reference], q))
    return np.where(scores > threshold, np.sign(prob[:, 2] - prob[:, 0]), 0).astype(np.int8), threshold
