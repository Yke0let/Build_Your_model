"""Audit CPU post-gel sur artefacts réels. Voir docs/v2_16000/RESEAUX.md."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from scipy.special import expit, logit

from V25_LAB_16000.vol25_v21.risks import incidence
from vol25.core import RESERVED, save, sha
from vol25.v2 import neural
from vol25.v2.passage import plan

SIDES = ("down", "up")
ROOT = Path("artifacts/v2_16000")


def decode(p, calibration, threshold):
    p = p.astype(float).copy()
    for j, side in enumerate(SIDES):
        c = calibration[side]
        if "fallback" not in c:
            p[:, j] = expit(c["intercept"] + c["slope"] * logit(p[:, j].clip(1e-6, 1 - 1e-6)))
    eligible = np.where(p > np.array(threshold), p, 0.0)
    return np.sign(eligible[:, 1] - eligible[:, 0])


def test_calibration_preserves_gate_and_conflict():
    p = np.array([[0.4, 0.5], [0.7, 0.8], [0.7, 0.7], [0.8, 0.5]])
    calibration = {"down": {"fallback": "absent"}, "up": {"slope": 1.0, "intercept": 0.0}}
    np.testing.assert_equal(decode(p, calibration, [0.4, 0.5]), [0, 1, 0, -1])


def _bank_audit(root, path, side, test, infer, t):
    """Référence brute sur points de test régulièrement espacés et incidences du kit."""
    f = path / "extras" / side
    models = joblib.load(f / "models.joblib")
    test = test[np.linspace(0, len(test) - 1, 256, dtype=int)]
    ix = np.searchsorted(infer, test)
    lab = pd.read_parquet(
        root / "labels" / f"{side}.parquet",
        columns=["status28", "duration28", "episode28", "label_end28"],
    )
    grid = plan()["horizons"]
    x = np.load(root / "native/descriptors.npy", mmap_mode="r")
    records = []
    for name in ("knn", "kit_pair"):
        if name not in models:
            continue
        encoder, columns, ids, embeddings = models[name]
        assert lab.label_end28.to_numpy()[ids].max() < t[infer[0]]
        episodes = lab.episode28.to_numpy()[ids]
        groups = np.where(episodes >= 0, episodes, -1 - t[ids] // 86400)
        assert len(np.unique(groups)) == len(groups)
        points = encoder.transform(x[np.ix_(test, columns)])
        distances = cdist(points, embeddings)
        selected = np.load(f / f"{name}_indices.npy", mmap_mode="r")[ix]
        k = selected.shape[1]
        exact = ids[np.argsort(distances, axis=1, kind="stable")[:, :k]]
        recall = (selected[:, :, None] == exact[:, None, :]).any(2).mean()
        got = np.load(f / f"{name}_distances.npy", mmap_mode="r")[ix]
        np.testing.assert_allclose(np.sort(distances, axis=1)[:, :k], got, rtol=1e-5, atol=1e-6)
        predicted = np.load(f / f"{name}_incidence.npy", mmap_mode="r")[ix]
        duration, status = lab.duration28.to_numpy(), lab.status28.to_numpy()
        ref = []
        for rows in selected:
            est = incidence(duration[rows], status[rows], grid, horizon=max(grid))
            ref.append(np.column_stack([est.target_lower, est.adverse_upper, est.survival]))
        np.testing.assert_allclose(predicted, ref, rtol=1e-5, atol=1e-6, equal_nan=True)
        records.append(
            {
                "method": name,
                "side": side,
                "bank": len(ids),
                "queries": len(ix),
                "recall": recall,
                "horizons": len(grid),
                "unsupported_14d": np.isnan(predicted[:, 5, 0]).sum(),
                "max_delta": np.nanmax(np.abs(predicted - ref)),
            }
        )
    return records


def _check_learned(data, pack, raw, broadcast, z, test_at):
    query = (z - data["center"]) / data["scale"]
    train = data["train_z"]
    votes, alternative_votes = [], []
    tr = pack["train_i"]
    ordered = np.searchsorted(tr, data["indices"])
    np.testing.assert_array_equal(tr[ordered], data["indices"])
    result = []
    for j, side in enumerate(SIDES):
        rows = ordered[:, j]
        g = pack["groups"][rows, j]
        assert (np.diff(np.sort(g, axis=1), axis=1) != 0).all()
        y = pack["y"][rows, j]
        p = (y.sum(1) + 1) / (y.shape[1] + 2)
        np.testing.assert_allclose(p[broadcast], raw[:, j], rtol=1e-6)
        # Reconstruction indépendante des représentants, puis distances exhaustives.
        refs, alternate = [], []
        membership = pack["groups"][:, j]
        for group in np.unique(membership):
            candidate = np.flatnonzero(membership == group)
            a = train[candidate]
            # La règle de production départage les ex aequo avant la racine.
            # Tester séparément la sensibilité au calcul de la norme arrondie.
            d = a - a.mean(0)
            refs.append(candidate[(d * d).sum(1).argmin()])
            alternate.append(candidate[np.linalg.norm(d, axis=1).argmin()])
        refs = np.asarray(refs)
        exact = refs[np.argsort(cdist(query, train[refs]), kind="stable", axis=1)[:, : rows.shape[1]]]
        vote = (pack["y"][exact, j].sum(1) + 1) / (rows.shape[1] + 2)
        votes.append(vote)
        alt = np.asarray(alternate)
        second = alt[np.argsort(cdist(query, train[alt]), kind="stable", axis=1)[:, : rows.shape[1]]]
        second_vote = (pack["y"][second, j].sum(1) + 1) / (rows.shape[1] + 2)
        alternative_votes.append(second_vote)
        result.append(
            {
                "side": side,
                "exact_checks": len(test_at),
                "alternative_representatives": (alt != refs).sum(),
                "alternative_vote_changes": (vote != second_vote).sum(),
                "cpu_exact_recall": (exact[:, :, None] == rows[test_at, None, :]).any(2).mean(),
                "cpu_vote_changes": (p[test_at] != vote).sum(),
                "updates": len(g),
                "groups": len(np.unique(g)),
                "k": g.shape[1],
                "mixed_outcomes": ((y.sum(1) > 0) & (y.sum(1) < g.shape[1])).sum(),
            }
        )
    return result, np.column_stack(votes), np.column_stack(alternative_votes)


@torch.inference_mode()
def _model_audit(path, score, pack, x, test, infer, year, seed):
    n, m = len(pack["train_i"]), len(pack["valid_i"])
    valid_at = np.linspace(0, m - 1, min(m, 512), dtype=int)
    valid = torch.tensor(x[n + valid_at])
    truth = pack["valid_y"][valid_at]
    query_i = pack["query_i"]
    test_at = np.flatnonzero((query_i >= test[0]) & (query_i <= test[-1]))
    all_updates = test_at.copy()
    test_at = test_at[np.linspace(0, len(test_at) - 1, 512, dtype=int)]
    rows = np.searchsorted(test, query_i[test_at])
    at = np.searchsorted(infer, query_i[test_at])
    query = torch.tensor(x[n + m + test_at])
    thresholds = json.loads((score / "thresholds.json").read_text())
    cal = json.loads((score / "calibration.json").read_text())
    history = pd.read_parquet(
        score / "signals.parquet", columns=[*neural.METHODS, *[v + "_neighbors" for v in neural.REPS]]
    )
    signals = history.iloc[rows]
    masks, measures, checks = [], [], []
    info = {"year": year, "seed": seed}
    for name in neural.METHODS:
        details = info | {"method": name}
        model = neural.build_model(name)
        model.load_state_dict(
            torch.load(path / name / "weights.pt", map_location="cpu", weights_only=True)["state"]
        )
        model.eval()
        ref = model(valid).sigmoid().numpy()
        for k, scale in enumerate(neural.SCALES):
            v = valid.clone()
            v[:, :, k] = 0
            estimate = model(v).sigmoid().numpy()
            for j, side in enumerate(SIDES):
                masks.append(
                    details
                    | {
                        "scale": scale,
                        "side": side,
                        "n": len(v),
                        "positive": truth[:, j].sum(),
                        "delta_brier": np.mean(
                            (estimate[:, j] - truth[:, j]) ** 2 - (ref[:, j] - truth[:, j]) ** 2
                        ),
                        "mean_abs_delta": np.abs(estimate[:, j] - ref[:, j]).mean(),
                    }
                )
        p = model(query).sigmoid().numpy()
        gpu = np.load(path / f"{name}.npy", mmap_mode="r")[at]
        raw = decode(gpu, cal[name], thresholds[name])
        np.testing.assert_array_equal(raw, signals[name].to_numpy())
        cpu = decode(p, cal[name], thresholds[name])
        # Échantillon distinct et enrichi au voisinage des deux seuils de décision de test.
        # Le choix des lignes utilise les prévisions publiées, sans consulter les étiquettes.
        ix = np.searchsorted(test, query_i[all_updates])
        published = np.load(score / "probabilities" / f"{name}.npy", mmap_mode="r")[ix]
        margin = np.abs(published - np.asarray(thresholds[name])).min(1)
        close = np.argsort(margin, kind="stable")[:512]
        x_near = torch.tensor(x[n + m + all_updates[close]])
        local = decode(model(x_near).sigmoid().numpy(), cal[name], thresholds[name])
        archived = history[name].to_numpy()[ix[close]]
        metrics = json.loads((path / name / "metrics.json").read_text())
        precision = metrics["precision"]
        summary = details | {
            "queries": len(p),
            "cpu_gpu_delta": np.abs(p - gpu).max(),
            "cpu_changes_calibrated": (cpu != raw).sum(),
            "cpu_near_calibrated": (local != archived).sum(),
            "max_near_margin": margin[close].max(),
            "memory_mb": metrics["peak_bytes"] / 1e6,
            "best": metrics["best"],
            "epochs": len(metrics["history"]),
            "seconds": metrics["seconds"],
            "near": precision["n"],
            "fallbacks": ",".join(s for s in SIDES if "fallback" in cal[name][s]),
        }
        for dtype in ("fp32", "cpu", "bf16"):
            if dtype in precision:
                summary[dtype + "_changes"] = precision[dtype]["different_alerts"]
                summary[dtype + "_per_sec"] = precision[dtype]["per_second"]
        measures.append(summary)
        if name in neural.REPS:
            with np.load(path / name / "neighbors.npz") as f:
                raw = np.load(path / f"{name}_neighbors.npy", mmap_mode="r")
                results, votes, alternative = _check_learned(
                    f, pack, raw, pack["broadcast"], model.encoder.encode(query).numpy(), test_at
                )
                key = name + "_neighbors"
                alerts = decode(votes, cal[key], thresholds[key])
                second_alerts = decode(alternative, cal[key], thresholds[key])
                summary["alternative_alert_changes"] = (second_alerts != alerts).sum()
                summary["cpu_exact_alert_changes"] = (alerts != signals[key].to_numpy()).sum()
                checks.extend([details | r for r in results])
    return masks, measures, checks


def audit(profile):
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    root = ROOT / profile
    out = ROOT / "neural_tests" / profile
    out.mkdir(parents=True, exist_ok=True)
    paths = [root / ".checkpoints" / f"{s}.json" for s in ("neural", "tabular", "scores", "splits")]
    digests = {str(p): sha(p) for p in paths}
    cfg = plan()[profile]
    t = np.load(root / "native/times.npy", mmap_mode="r")
    results = {"mask_validation": [], "parity": [], "distinct": [], "tab_cross_review": []}
    for year in cfg["folds"]:
        fold = root / "neural/inputs" / str(year)
        x = np.load(fold / "x.npy", mmap_mode="r")
        with np.load(fold / "pack.npz") as p:
            pack = {k: p[k] for k in p}
        with np.load(root / "splits" / f"{year}.npz") as sp:
            infer, test = sp["infer"], sp["test"]
        assert pack["latest_train_end"] < pack["cut"] < RESERVED and t[test[-1]] < RESERVED
        q = pack["query_i"][pack["broadcast"]]
        assert np.all((t[q] <= t[infer]) & (t[infer] - t[q] < 900))
        np.testing.assert_array_equal(
            q[np.r_[True, np.diff(t[infer]) > 60]], infer[np.r_[True, np.diff(t[infer]) > 60]]
        )
        for seed in cfg["seeds"]:
            suffix = f"{year}/{seed}"
            for side in SIDES:
                refs = _bank_audit(root, root / "tab" / suffix, side, test, infer, t)
                results["tab_cross_review"].extend([{"year": year, "seed": seed} | r for r in refs])
            a, b, c = _model_audit(
                root / "neural" / suffix, root / "scores" / suffix, pack, x, test, infer, year, seed
            )
            results["mask_validation"].extend(a)
            results["parity"].extend(b)
            results["distinct"].extend(c)
    assert digests == {str(p): sha(p) for p in paths}
    for k, v in results.items():
        pd.DataFrame(v).to_csv(out / f"{k}.csv", index=False)
        print(k, len(v))
    save(out / "checkpoints.json", digests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=["smoke", "research"])
    audit(parser.parse_args().profile)
