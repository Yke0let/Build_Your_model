"""Validation indépendante du trajet source → modèle et des bornes de résolution."""

import numpy as np
import pandas as pd
import pytest
import torch

from vol25.data import features
from vol25.events import labels, partitioned_labels
from vol25.jobs import work
from vol25.models import METHODS, Model
from vol25.preparation import sequences, synthetic, tabular


@pytest.mark.parametrize("partial", [True, False])
def test_past_predictions_unchanged_for_frozen_networks(partial):
    df = synthetic(n=1810)
    stop = 1440
    ids = np.array([1, 32, 239, 600, 1438, 1439])
    altered = df.copy()
    altered.loc[stop:, ["open", "high", "low", "close"]] += 1000

    def observe(source):
        values = features(source, partial=partial)
        return (tabular(values)[ids], torch.from_numpy(sequences(source, values, ids)))

    expected, x = observe(df)
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(42)
            frozen = [Model(name).eval() for name in METHODS]
            for source in (altered, df.iloc[:stop]):
                manual, raw = observe(source)
                np.testing.assert_array_equal(expected, manual)
                torch.testing.assert_close(raw, x, rtol=0, atol=0)
                for model in frozen:
                    torch.testing.assert_close(model(raw), model(x), atol=0, rtol=0)
    finally:
        torch.set_num_threads(old)


def test_label_boundary_after_gaps():
    bars = synthetic(1000, seed=179).drop(index=[350, 351, 748]).reset_index(drop=True)
    atr = np.full(len(bars), 6.0)
    all_labels = labels(bars, atr)
    split_labels = partitioned_labels(bars, atr, partition=91)
    pd.testing.assert_frame_equal(all_labels, split_labels, check_categorical=False)
    before = bars.iloc[:810]
    partial = labels(before, atr[: len(before)])
    resolved = partial.index[partial.label_end.notna()]
    assert len(resolved) > 500
    pd.testing.assert_frame_equal(
        all_labels.loc[resolved], partial.loc[resolved], check_categorical=False
    )
    assert all((all_labels.fill_time > all_labels.decision_time)[all_labels.fill_time.notna()])
    assert all((all_labels.label_end > all_labels.fill_time)[all_labels.label_end.notna()])


@pytest.mark.parametrize("leak", ["clock", "label"])
def test_work_refuses_future(tmp_path, leak):
    t = np.array([100, 200, 300, 400])
    y = np.array([1, 2, -1, -1])
    if leak == "clock":
        t[1] = 300
    else:
        y[-1] = 2
    inputs = {
        "x": np.zeros((4, 32, 5, 7)),
        "times": t,
        "y": y,
        "train": np.array([0, 1]),
        "infer": np.array([2, 3]),
    }
    for name, value in inputs.items():
        np.save(tmp_path / (name + ".npy"), value)
    job = {"name": "cnn", "base": str(tmp_path), "dest": str(tmp_path / "dest")}
    old = torch.get_num_threads()
    try:
        with pytest.raises(ValueError, match="Séparation"):
            work(job, "cpu")
    finally:
        torch.set_num_threads(old)


def test_prefix_shorter_than_lookback():
    bars = synthetic(n=5)
    windows = sequences(bars, features(bars), np.arange(len(bars)))
    assert windows.shape == (5, 32, 5, 7)
    assert not windows[:, :-5].any()
    assert windows[:, -1, 0, 5].all()


def test_fold_hash_includes_training_labels(tmp_path, monkeypatch):
    from vol25 import jobs

    root = tmp_path / "source"
    root.mkdir()
    (root / "Volatility_25_1s_Index_M1_fact.parquet").write_bytes(b"mock")
    base = tmp_path / "fold"
    base.mkdir()

    def fake(*args):
        np.save(base / "x.npy", np.zeros(20))
        np.save(base / "y.npy", np.arange(20))

    monkeypatch.setattr(jobs, "fold", fake)
    job = {"root": str(root), "base": str(base), "profile": "smoke", "day": "2022-07-01"}
    first = jobs.prepare_fold(job)
    assert first == jobs.prepare_fold(job)
    np.save(base / "y.npy", np.zeros(20))
    with pytest.raises(ValueError, match="altérées"):
        jobs.prepare_fold(job)


def test_checkpoint_changed_digest(tmp_path):
    from vol25.models import train_network

    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        x = np.random.default_rng(4).normal(size=(20, 32, 5, 7)).astype(np.float32)

        def fit(y, digest):
            return train_network(
                "cnn", x, y, np.arange(16), np.arange(16, 20), tmp_path, "cpu", 42, 1, 8, digest=digest
            )

        y = np.arange(20) % 3
        first = fit(y, "hash_one")
        again = fit(y, "hash_one")
        np.testing.assert_array_equal(first, again)
        changed = fit((y + 1) % 3, "hash_two")
        assert not np.allclose(changed, first)
    finally:
        torch.set_num_threads(old)
