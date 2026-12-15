"""Score every predeclared decision. No ex-post event filtering for the portfolios."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .core import VERSION, atomic, protocol, save, sha, table
from .economy import economic
from .rules import failures, signals
from .supervised import alert, baselines, combine, risks
from .validation import check_time, classification


def score(j):
    from .discovery import score_families
    from .rl import experiment

    base = Path(j["base"])
    seed = j["seed"]
    out = base / str(seed)
    out.mkdir(exist_ok=True)
    c, p = protocol(j["profile"])
    meta = json.loads((base / "fold.json").read_text())
    ncal = meta["n_cal"]
    cut = meta["cut"]
    X, Y, train, infer, pos, clock = [
        np.load(base / f"{k}.npy") for k in ("tab", "y", "train", "infer", "pos", "times")
    ]
    positions = pos[infer]
    times = clock[infer]
    bars = pd.read_parquet(base / "bars.parquet")
    lab = pd.read_parquet(base / f"labels_{c['primary']}.parquet").iloc[pos].reset_index(drop=True)
    check_time(times, times, resolved=lab.label_end.to_numpy()[train], cutoff=meta["cal_begin"])
    tab = baselines(X, Y, train, infer, clock, out, seed, p["max_trials"])
    risk = risks(X, lab, train, infer[ncal:], out, seed)
    samples = lab.iloc[infer].reset_index(drop=True)
    labels = samples.iloc[ncal:].reset_index(drop=True)
    evaluation = bars.iloc[positions[ncal:]].reset_index(drop=True)
    unit = labels.scale.to_numpy()
    y = labels.y.fillna(-2).to_numpy(int) + 1
    targets = np.full(len(pos), -1)
    targets[infer[ncal:]] = y
    for task in j["tasks"]:
        name = task["name"]
        file = out / name / "proba.npy"
        if sha(file) != task["sha"]:
            raise ValueError(f"Empreinte incorrecte {name}")
        tab[name] = np.load(file)
        if name in ["hdbscan", "gmm", "kmeans"]:
            score_families(out / name, targets, clock, seed)
        if name == "gan":
            tab["gan_real_only"] = np.load(out / name / "gan_real_only.npy")
    probs, ref = combine(tab, samples, times, ncal, cut, out, seed, c["embargo_minutes"])
    rows = []
    curves = {}
    all_trades = []
    costs = []
    predictions = []
    thresholds = {}
    model_version = f"{VERSION}-{j['version']}"

    def run(name, sig, metrics=None, **opts):
        tr, d = economic(evaluation, sig, unit, seed, name, cost=c["primary_cost"], **opts)
        d.update(name=name, fold=meta["day"], seed=seed)
        d.update(metrics or {})
        rows.append(d)
        tr.attrs.clear()
        all_trades.append(tr)
        for cost in c["cost_atr"]:
            costs.append(
                {
                    "name": name,
                    "fold": meta["day"],
                    "seed": seed,
                    "cost": cost,
                    "net": d["gross"] - len(tr) * cost,
                }
            )

    valid = y >= 0
    lead = {0: labels.down_minutes.to_numpy(), 2: labels.up_minutes.to_numpy()}
    for name, pred in probs.items():
        full, threshold = alert(pred, ref, c["alert_quantile"])
        sig = full[ncal:]
        sig[~(unit > 0)] = 0
        prob = pred[ncal:]
        metrics, curve = classification(y, prob, labels.episode_id, sig, p["observe"], lead)
        curves[name] = curve
        thresholds[name] = threshold
        record = pd.DataFrame(
            {
                "decision_id": times[ncal:],
                "decision_time": times[ncal:],
                "fold": meta["day"],
                "seed": seed,
                "model": name,
                "model_version": model_version,
                "base_cutoff": meta["cal_begin"],
                "train_cutoff": cut,
                "down": prob[:, 0],
                "neutral": prob[:, 1],
                "up": prob[:, 2],
                "signal": sig,
                "entropy": -(prob * np.log(prob.clip(1e-10))).sum(1),
            }
        )
        predictions.append(record)
        run(name, sig, metrics)
        if name == "stacking":
            table(out / "detector.parquet", pd.concat([record, risk], axis=1))
            for entry in ("confirmation", "pullback", "invalidation", "abstain"):
                run(f"entry_{entry}", sig, entry=entry)
            run("upper_bound", sig, optimistic=True)
            run("ratio_10", sig, target=10.0)
            run("delayed", sig, latency=3)
    table(out / "predictions.parquet", pd.concat(predictions, ignore_index=True))
    save(out / "thresholds.json", thresholds)
    save(out / "curves.json", curves)
    rule = signals(bars).iloc[positions[ncal:]].reset_index(drop=True)
    failures(rule, labels).to_csv(out / "failures.csv", index=False)
    for key, s in rule.items():
        run("rule_" + key, s.to_numpy())
    # Only raw out-of-fit probabilities. No calibrator that uses later outcomes.
    oof = tab["logit"]
    history = bars.iloc[positions].reset_index(drop=True)
    policy = experiment(
        history,
        oof,
        samples.scale.to_numpy(),
        ncal,
        out / "rl",
        seed,
        steps=128 if j["profile"] == "smoke" else 2048,
    )
    for name, sig in policy.items():
        run("rl_" + name, sig)
    table(out / "policy_signals.parquet", pd.DataFrame(dict(decision_time=times[ncal:], **policy)))
    table(out / "trades.parquet", pd.concat(all_trades, ignore_index=True))
    table(out / "costs.parquet", pd.DataFrame(costs))
    table(out / "results.parquet", pd.DataFrame(rows))
    save(
        out / "scored.json",
        {
            "rows": len(rows),
            "n_test": len(y),
            "resolved": int(valid.sum()),
            "version": model_version,
            "cut": cut,
        },
    )
    return str(out)


def evaluate_runs(profile, out, tasks, version):
    from .hpc import parallel_map
    from .jobs import directories

    _, p = protocol(profile)
    work = []
    for _, base in directories(profile, out):
        for seed in p["seeds"]:
            subset = [t for t in tasks if t["base"] == str(base) and t["seed"] == seed]
            if not subset:
                raise ValueError(f"Aucune tâche pour {base} / {seed}")
            work.append(
                {
                    "base": str(base),
                    "seed": seed,
                    "profile": profile,
                    "tasks": subset,
                    "version": version,
                }
            )
    dirs = parallel_map(score, work, workers=min(p["workers"], len(work)))
    for key in ["costs", "results"]:
        combined = pd.concat(
            [pd.read_parquet(Path(d) / f"{key}.parquet") for d in dirs], ignore_index=True
        )
        atomic(out / f"{key}.csv", lambda f, combined=combined: combined.to_csv(f, index=False))
    return dirs
