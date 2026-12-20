"""Contrôles après campagne sur sorties réelles, sans réentraînement."""

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.spatial.distance import cdist

from vol25.core import RESERVED, epoch
from vol25.v3.forecast import JOBS
from vol25.v3.forecast_data import NAMES, A, C, F, R, read_arrays
from vol25.v3.forecast_math import causal_windows, decide, matrix_dtw, transform
from vol25.v3.forecast_net import predict, restore
from vol25.v3.paths import read

pytestmark = pytest.mark.skipif(
    not (C / "registre.json").is_file(),
    reason="Contrôle lié aux quatre sorties de la campagne de recherche",
)


@pytest.mark.parametrize("year,seed", JOBS)
def test_historical_ledger(year, seed):
    root = A / f"{year}-{seed}"
    scores = pd.read_parquet(root / "atelier.parquet")
    t = scores.t.unique()
    assert len(scores) == len(t) * 53 * 2
    assert t.max() < min(RESERVED, epoch(f"{year + 1}-01-01"))
    assert t.min() >= epoch(f"{year}-01-01")
    assert not scores.duplicated(["method", "side", "t"]).any()
    idx = np.load(R / f"splits/{year}.npz")["test"]
    archived = pd.read_parquet(R / f"scores/{year}/{seed}/signals.parquet")
    pivot = scores[scores.side == 1].pivot(index="i", columns="method", values="signal")
    np.testing.assert_array_equal(
        pivot[archived.columns], archived.iloc[np.searchsorted(idx, pivot.index)]
    )
    labels = pd.read_parquet(root / "statuts.parquet")
    assert (labels.known_at < epoch(f"{year + 1}-01-01")).all()
    assert (labels.amp_known_at < epoch(f"{year + 1}-01-01")).all()
    assert labels.loc[labels.status.isin([-1, 3]), "mae"].isna().all()
    neighbors = pd.read_parquet(root / "neighbors.parquet")
    assert (neighbors.ref_t < neighbors.known_at).all()
    assert (neighbors.known_at < neighbors.t).all()
    assert not neighbors.duplicated(["method", "side", "t", "group"]).any()
    assert {names["method"] for names in read(root / "recherche.json")} == {
        "knn",
        "kit_pair",
        "siamese_neighbors",
        "ts2vec_neighbors",
        "triplet_neighbors",
        "supcon_neighbors",
    }
    ablation = pd.read_parquet(root / "branches.parquet")
    assert len(ablation) == 2 * 2 * 21 * len(t)
    grouped = ablation.groupby(["side", "method", "t"])
    assert grouped.omit.nunique().eq(21).all()
    np.testing.assert_allclose(grouped.attention.sum(), 1, atol=1e-12)


def test_december_blind_replay_analogs():
    stop = epoch("2023-12-29T16:00Z")
    d = read_arrays(A / "common-2023/bundle.npz")
    f = pd.read_parquet(
        F,
        columns=[
            "t",
            "H4_mask",
            "H4_ret",
            "H4_body",
            "H4_upper",
            "H4_lower",
            "H4_compression",
            "H4_rel_range",
        ],
        filters=[("t", "<", epoch("2024-01-01"))],
    )
    f = f[f.H4_mask == 1]
    ix = np.searchsorted(d["t"], stop)
    assert d["t"][ix] == stop
    x = f.iloc[:, 2:].to_numpy(float)
    assert len(x) > ix + 1
    peers = pd.read_parquet(A / "common-2023/neighbors.parquet")
    for end in [ix + 1, len(x)]:
        x[ix + 1 :] = 1000.0
        w, complete = causal_windows(((x[:end] - d["nn_mean"]) / d["nn_std"]).clip(-8, 8), d["t"][:end])
        assert complete[ix]
        for side in (-1, 1):
            bank = d["bank" + str(side)]
            q = w[ix : ix + 1]
            for key, dst in [
                ("euclidean", cdist(q.reshape(1, -1), w[bank].reshape(len(bank), -1))),
                ("dtw", matrix_dtw(q, w[bank])),
            ]:
                k = np.argsort(dst[0], kind="stable")[:7]
                actual = peers[
                    (peers.method == key) & (peers.side == side) & (peers.t == stop)
                ].sort_values("rank")
                np.testing.assert_array_equal(actual.ref_i, d["i"][bank[k]])
                np.testing.assert_allclose(actual.distance, dst[0, k], atol=1e-12)


@pytest.mark.parametrize("seed", [42, 137])
@pytest.mark.parametrize("name", ["multi", "multi_partial"])
def test_december_blind_replay_network(seed, name):
    stop = epoch("2023-12-29T16:00Z")
    root = A / f"2023-{seed}"
    scores = pd.read_parquet(
        root / "atelier.parquet", filters=[("t", "==", stop), ("method", "==", name)]
    ).sort_values("side")
    data = read_arrays(A / "common-2023/bundle.npz")
    i = np.searchsorted(data["t"], stop)
    assert data["t"][i] == stop
    model = restore(
        torch.load(root / name / "weights.pt", weights_only=True, map_location="cpu"),
        name == "multi_partial",
        "cpu",
        torch.float64,
    )
    details = read(root / "calibration.json")[name]
    x = data["x"]
    for end in [i + 1, len(x)]:
        x[i + 1 :] = 1000.0
        w, _ = causal_windows(x[i - 11 : end], data["t"][i - 11 : end])
        a, q, _ = predict(model, torch.as_tensor(w[11:12], dtype=torch.float64))
        p = np.column_stack([transform(a[:, j], details[k]) for j, k in enumerate(NAMES)])
        np.testing.assert_allclose(a[0], scores.raw, atol=1e-12, rtol=0)
        np.testing.assert_allclose(p[0], scores.probability, atol=1e-12, rtol=0)
        np.testing.assert_allclose(q[0, :, 1], scores.q50, atol=1e-8, rtol=0)
        np.testing.assert_array_equal(decide(p, scores.threshold.to_numpy()), scores.signal.iloc[0])
