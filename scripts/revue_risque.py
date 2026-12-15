"""Audit CPU des feuilles ExtraTrees, des prévisions et des erreurs annuelles."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa

from vol25.data import FeatureStream, load_m1

SOURCE = Path("artifacts/recherche-v2")
ANNUAL = Path("artifacts/annuel-v1")
RISK = Path("artifacts/risque_annuel")
SIDES = ("down", "up")
NAMES = [
    s + "_" + k for s in SIDES for k in ("mfe_atr", "mae_atr", "pullback_atr", "minutes", "correction")
]
pa.set_cpu_count(2)
pa.set_io_thread_count(2)


def read(path):
    return json.loads(path.read_text())


def checked(folder, name, manifest):
    p = folder / name
    with p.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != manifest[name]:
        raise ValueError(f"Empreinte incorrecte {p}")
    return p


def targets(lab):
    out = {}
    for side in SIDES:
        prefix = side + "_"
        for measure in ("mfe", "mae", "pullback"):
            out[prefix + measure + "_atr"] = lab[prefix + measure] / lab.scale
        out[prefix + "minutes"] = lab[prefix + "minutes"]
        known = lab[prefix + "reason"].isin(["timeout", "target", "adverse", "pullback"])
        np.testing.assert_equal(known.to_numpy(), lab[prefix + "minutes"].notna().to_numpy())
        out[prefix + "correction"] = lab[prefix + "reason"].eq("pullback").astype(float).where(known)
    return pd.DataFrame(out, index=lab.index)


def training(year, seed):
    manifest = read(SOURCE / "frozen.json")["files"]
    day = f"{year}-01-01"

    def frozen(name):
        return checked(SOURCE, day + "/" + name, manifest)

    forest = joblib.load(frozen(f"{seed}/risk.joblib"))
    assert forest.random_state == seed and len(forest.estimators_) == 48
    assert not forest.bootstrap and forest.n_outputs_ == 10
    train = np.load(frozen("train.npy"))
    pos = np.load(frozen("pos.npy"))[train]
    x = np.load(frozen("tab.npy"))[train]
    lab = pd.read_parquet(frozen("labels_60.parquet")).iloc[pos]
    begin = int(pd.Timestamp(day, tz="UTC").timestamp()) - 5 * 86400
    assert lab.label_end.notna().all() and lab.label_end.max() < begin
    assert lab.y.notna().all() and lab.decision_time.max() + 241 * 60 < begin
    y = targets(lab)[NAMES].to_numpy()
    assert np.isfinite(y).all()
    maximum = 0
    leaves = 0
    for estimator in forest.estimators_:
        tree = estimator.tree_
        pos = estimator.apply(x)
        leaf = np.flatnonzero(tree.children_left < 0)
        size = np.bincount(pos, minlength=tree.node_count)[leaf]
        np.testing.assert_equal(size, tree.n_node_samples[leaf])
        assert size.min() >= 48
        rebuilt = np.column_stack(
            [np.bincount(pos, weights=col, minlength=tree.node_count)[leaf] / size for col in y.T]
        )
        maximum = max(maximum, float(abs(rebuilt - tree.value[leaf, :, 0]).max()))
        leaves += len(leaf)
    assert maximum < 1e-9
    stats = {
        "training": len(train),
        "leaves": leaves,
        "max_leaf_error": maximum,
        "latest_end": int(lab.label_end.max()),
    }
    return forest, y.mean(axis=0), stats


def inputs(year, clock):
    start, end = [int(pd.Timestamp(f"{k}-01-01", tz="UTC").timestamp()) for k in (year, year + 1)]
    assert start <= clock[0] < clock[-1] < end <= 1735689600
    bars = load_m1("Data", start - 86400, end - 60)
    dates = bars.time.to_numpy() + 60
    np.testing.assert_equal(dates[dates >= start], clock)
    rng = np.random.default_rng([20261215, year])
    # Tirage uniforme complété par les bords des années et les deux côtés des lacunes.
    gaps = np.flatnonzero(np.diff(clock) > 60)
    sample = np.unique(
        np.r_[0, len(clock) - 1, gaps, gaps + 1, rng.choice(len(clock), 8192, replace=False)]
    )
    stream = FeatureStream()
    parts = []
    pick = dates.searchsorted(clock[sample])
    for offset in range(0, len(bars), 32768):
        feat = stream.update(bars.iloc[offset : offset + 32768])
        ix = pick[(pick >= offset) & (pick < offset + len(feat))] - offset
        parts.append(feat.iloc[ix])
    features = pd.concat(parts, ignore_index=True)
    columns = []
    for scale, seconds in (("M1", 60), ("M5", 300), ("M15", 900), ("H1", 3600), ("H4", 14400)):
        for name in ("body", "upper", "lower", "ret", "mask", "age"):
            col = features[f"{scale}_{name}"].to_numpy()
            if name == "ret":
                col = col * 1e4
            if name == "age":
                col = col / seconds
            columns.append(col)
    x = np.nan_to_num(np.column_stack(columns)).clip(-100, 100).astype(np.float32)
    return sample, x


def means_and_sd(forest, x):
    # Lecture des feuilles sans appel à predict, puis mise à jour séquentielle de la variance.
    mean = np.zeros((len(x), 10))
    ss = np.zeros_like(mean)
    for n, estimator in enumerate(forest.estimators_, 1):
        values = estimator.tree_.value[estimator.apply(x), :, 0]
        delta = values - mean
        mean += delta / n
        ss += delta * (values - mean)
    return mean, np.sqrt(np.maximum(0, ss / len(forest.estimators_)))


def audit(block):
    year, seed = block["year"], block["seed"]
    folder = RISK / str(year) / str(seed)
    ann = ANNUAL / str(year) / str(seed)
    files = read(ann / "complete.json")
    assert files in read(ANNUAL / "summary.json")["tasks"]
    assert year in (2023, 2024) and seed in (42, 137)
    model, constant, stats = training(year, seed)
    result = pd.read_parquet(checked(folder, "detector.parquet", block["files"]))
    table = pd.read_parquet(checked(folder, "risk.parquet", block["files"]))
    lab = pd.read_parquet(checked(ann, "outcomes.parquet", files["files"]))
    signals = pd.read_parquet(checked(ann, "signals.parquet", files["files"]), columns=["stacking"])
    clock = lab.decision_time.to_numpy()
    for k in ("decision_time", "available_at", "decision_id"):
        np.testing.assert_array_equal(result[k], clock)
    assert (result.seed == seed).all() and (result.base_cutoff < result.train_cutoff).all()
    assert (result.base_cutoff > stats["latest_end"]).all() and (result.train_cutoff <= clock).all()
    assert len(result) == block["n"] and (result.signal != 0).sum() == block["alerts"]
    np.testing.assert_array_equal(result.signal, signals.stacking)
    np.testing.assert_array_equal(result.scale_at_decision, lab.scale)
    sample, x = inputs(year, clock)
    avg, sd = means_and_sd(model, x)
    sample_frame = result.iloc[sample]
    sd_names = [k + "_sd" for k in NAMES]
    stats.update(
        sample=len(sample),
        prediction_error=float(abs(sample_frame[NAMES].to_numpy() - avg).max()),
        dispersion_error=float(abs(sample_frame[sd_names].to_numpy() - sd).max()),
    )
    assert max(stats["prediction_error"], stats["dispersion_error"]) < 1e-10
    assert np.isfinite(result[NAMES + sd_names].to_numpy()).all() and (result[sd_names] >= 0).all().all()
    errors = []
    truth = targets(lab)
    assert len(table) == 20 and not table.duplicated(["scope", "target"]).any()
    for row in table.itertuples(index=False):
        idx = NAMES.index(row.target)
        eligible = lab.y.notna().to_numpy(copy=True)
        if row.scope == "alerts":
            eligible &= result.signal.to_numpy() == (-1 if idx < 5 else 1)
        else:
            assert row.scope == "resolved"
        assert eligible.sum() == row.n and row.year == year and row.seed == seed
        y = truth[row.target].to_numpy()[eligible]
        pred = result[row.target].to_numpy()[eligible]
        sd = result[row.target + "_sd"].to_numpy()[eligible]
        assert np.isfinite(y).all()
        values = [
            constant[idx],
            pred.mean(),
            y.mean(),
            pred.mean() - y.mean(),
            abs(pred - y).mean(),
            np.linalg.norm(y - pred) ** 2 / len(y),
            np.linalg.norm(y - constant[idx]) ** 2 / len(y),
            sd.mean(),
            ((y >= pred - sd) & (y <= pred + sd)).mean(),
        ]
        published = [
            row.constant,
            row.predicted,
            row.observed,
            row.bias,
            row.mae,
            row.mse,
            row.mse_constant,
            row.mean_sd,
            row.within_one_sd,
        ]
        np.testing.assert_allclose(values, published, rtol=0, atol=1e-9)
        errors.append(float(np.max(np.abs(np.subtract(values, published)))))
    stats["metrics_error"] = max(errors)
    print(year, seed, json.dumps(stats), flush=True)
    return table


def main():
    manifest = read(RISK / "summary.json")
    for key, path in [
        ("source", ANNUAL / "summary.json"),
        ("script", Path("scripts/risque_annuel.py")),
        ("metrics", RISK / "results.csv"),
    ]:
        checked(path.parent, path.name, {path.name: manifest[key]})
    tables = pd.concat([audit(b) for b in manifest["blocks"]], ignore_index=True)
    assert len(tables) == 80 and not tables.duplicated(["year", "seed", "scope", "target"]).any()
    pd.testing.assert_frame_equal(tables, pd.read_csv(RISK / "results.csv"), rtol=0, atol=1e-10)
    for scope, rows in tables.groupby("scope"):
        relative = 100 * (rows.mse / rows.mse_constant - 1)
        print(
            scope,
            len(rows),
            int((relative < 0).sum()),
            "améliorations, extrêmes (%)",
            relative.min(),
            relative.max(),
        )
        print("Intervalle empirique à un écart type", rows.within_one_sd.min(), rows.within_one_sd.max())


if __name__ == "__main__":
    main()
