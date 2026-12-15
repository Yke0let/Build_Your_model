"""Parité sur données synthétiques, sans réservation GPU ni lecture des poids."""

import numpy as np
import pandas as pd
import pytest

from scripts.parite_modeles import aggregate, alarms, aligned, attribution, compare, families


def test_coverage():
    groups = families()
    assert len(groups) == 61
    assert list(groups.values()).count("ablations") == 20
    assert list(groups.values()).count("consensus") == 4
    assert groups["gan_real_only"] == "gan"


@pytest.mark.parametrize("p", [[[1, 0]], [[1, -0.1, 0.1]], [[0, 0, 0.9]], [[np.nan, 1, 0]]])
def test_bad_probabilities(p):
    with pytest.raises(ValueError):
        alarms(np.array(p), np.ones(1), 0.4)


def test_strict_and_unavailable():
    p = np.array([[0.4, 0.4, 0.2], [0.2, 0.3, 0.5], [0.1, 0.3, 0.6], [0.7, 0.2, 0.1], [0.5, 0, 0.5]])
    assert alarms(p, np.array([1, 0, np.nan, 1, 1]), 0.4).tolist() == [0, 0, 0, -1, 0]
    with pytest.raises(ValueError):
        alarms(p, np.ones(5), np.nan)


def test_threshold_crossing():
    x = np.array([[0.10, 0.6, 0.3], [0.5, 0.3, 0.2]])
    y = x.copy()
    y[0] += [0, -1e-8, 1e-8]
    data = {"ref": x, "cpu": y, "cuda": x}
    metrics, changed, events = compare(data, np.ones(2), 0.3, [0, -1])
    assert changed.tolist() == [True, False]
    assert metrics["changed_cpu_ref"] == metrics["changed_cpu_cuda"] == 1
    assert metrics["argmax_cpu_cuda"] == metrics["changed_cuda_ref"] == 0
    assert events["signal_cpu"].tolist() == [1]
    with pytest.raises(ValueError, match="archivées"):
        compare(data, np.ones(2), 0.3, [1, -1])


def test_alignment(tmp_path):
    path = tmp_path / "data.npz"
    np.savez(path, decision_time=[10, 11], net=np.array([[0, 1, 0], [1, 0, 0]]))
    assert aligned(path, [10, 11], ["net"])["net"].shape == (2, 3)
    for t, names in [([11, 10], ["net"]), ([10, 11], ["other"])]:
        with pytest.raises(ValueError):
            aligned(path, t, names)


def test_weighted_aggregation():
    df = pd.DataFrame(
        {"n": [2, 1], "model": ["x", "x"], "mae_cpu_ref": [0, 0.3], "max_cpu_ref": [0, 0.7]}
    )
    out = aggregate(df)
    assert out["mae_cpu_ref"] == pytest.approx(0.1)
    assert out["max_cpu_ref"] == 0.7 and out["models"] == 1


def test_local_attribution():
    class Meta:
        def predict_proba(self, values):
            return values[:, 3:6]

    base = np.array([[0, 1, 0], [1, 0, 0]])
    changed = np.array([[0, 1, 0], [0, 1, 0]])
    ref = {"a": base, "b": base, "stacking": base}
    test = {"a": base, "b": changed, "stacking": changed}
    assert attribution({"methods": ["a", "b"], "meta": Meta()}, ref, test) == (1, "b", 0)
