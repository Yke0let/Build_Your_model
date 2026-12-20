"""Contrôles sur données artificielles isolées, sans référence aux résultats historiques."""

import numpy as np
import pandas as pd
import pytest
import torch

from vol25.core import array, table
from vol25.v4 import deep_data as data
from vol25.v4.deep import campaign
from vol25.v4.deep_families import assignments, neighbours, project, variants
from vol25.v4.deep_net import METHODS, UNITS, Encoder, deterministic, fit
from vol25.v4.paths import CAL, TEST


def synthetic(n=48):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(n, 20, UNITS, 5)).astype(np.float32)
    partial = rng.normal(size=(n, UNITS, 6)).astype(np.float32)
    partial[..., 5] = x[..., 4] = 1
    x[:, :, -1, :] = 0
    partial[:, -1, :] = 0
    y = np.column_stack((np.arange(n) % 2, np.arange(n) % 3 == 0))
    t = np.arange(n) * 7 * 86400
    return {"x": x, "partial": partial, "y": y, "pairs": data.mine(x, t, t - 7 * 86400, y)}


def test_guard():
    with pytest.raises(PermissionError):
        campaign("ancien_profil")


def test_pairs_nonoverlap_and_hardness():
    d = synthetic()
    time = np.arange(len(d["x"])) * 7 * 86400
    for i, p, n in d["pairs"]:
        separate = np.abs(time[i] - time) >= 7 * 86400 + data.EXTRA
        same = (d["y"] == d["y"][i]).all(1)
        assert separate[p] and separate[n] and same[p] and not same[n]
        dist = np.linalg.norm((d["x"] - d["x"][i]).reshape(len(time), -1), axis=1)
        assert dist[n] == dist[separate & ~same].min()
        assert dist[p] == dist[separate & same].min()


def test_mutate_future():
    deterministic("cpu")
    rng = np.random.default_rng(42)
    raw = rng.integers(2000, 3000, size=(3, 20, 4))
    original = data.encode(raw, np.ones(3, bool))
    raw[:, 13:] *= 10**9
    changed = data.encode(raw, np.ones(3, bool))
    np.testing.assert_array_equal(original[:, :13], changed[:, :13])
    model = Encoder("ts2vec").eval()

    def run(x):
        return model.sequence(torch.as_tensor(x[:, :, None, :]).expand(-1, -1, UNITS, -1))

    torch.testing.assert_close(run(original)[:, :13], run(changed)[:, :13], rtol=0, atol=0)
    torch.testing.assert_close(run(original)[:, :13], run(original[:, :13]), rtol=0, atol=0)


@pytest.mark.parametrize("method", METHODS)
def test_resume(method, tmp_path):
    deterministic("cpu")
    d = synthetic()

    def run(name, n):
        root = tmp_path / name
        fit(method, 42, d, "cpu", root, root / "epoch.pt", "seed42", epochs=n)
        return torch.load(root / "weights.pt", weights_only=True)

    old = run("resumed", 1)
    result = run("resumed", 2)
    direct = run("direct", 2)
    assert not torch.equal(old["start.weight"], result["start.weight"])
    for key in result:
        torch.testing.assert_close(result[key], direct[key], atol=0, rtol=0)


def test_empty_family():
    z = np.eye(9)
    t = np.arange(9)
    mask = t >= 0
    frame, obs, _ = assignments("test", t, mask, mask, {"cpu64": z}, 42)
    assert (frame.family == -2).all() and "warning" in obs


def test_frozen_centres():
    z = np.random.default_rng(42).normal(size=(45, 32))
    t = np.arange(45)
    args = ("test", t, t < 24, t >= 0)
    a, _, ca = assignments(*args, {"cpu64": z}, 42)
    z[24:] *= -1e6
    b, _, cb = assignments(*args, {"cpu64": z}, 42)
    np.testing.assert_array_equal(ca, cb)
    pd.testing.assert_frame_equal(a[:24], b[:24])
    assert b.ref_t.max() < 24


def test_partial_ablation_and_neighbours(tmp_path):
    deterministic("cpu")
    d = synthetic()
    n = len(d["x"])
    t = TEST + np.arange(n + 10) * 14400
    t[:n] = CAL - 86400 * 450 + np.arange(n) * 7 * 86400
    t[n : n + 5] -= TEST - CAL
    train = t < CAL
    for k in ("x", "partial"):
        array(tmp_path / f"{k}.npy", np.concatenate([d[k], d[k][:10]]))
    for k, x in zip(("t", "train", "prefix", "start"), (t, train, t > 0, t - 7 * 86400)):
        array(tmp_path / f"{k}.npy", x)
    np.savez(tmp_path / "train.npz", labelled=train, y=d["y"], pairs=d["pairs"])
    root = tmp_path / "fit"
    fit("fusion", 42, d, "cpu", root, root / "epoch.pt", "seed42", epochs=1)
    project("fusion", 42, root / "weights.pt", "cpu", tmp_path, root)
    assign = pd.read_parquet(root / "assign.parquet")
    assert len(assign) == 43 * len(t) and not assign.duplicated(["method", "t"]).any()
    assert (assign[assign.method == "deep_fusion_42_only_MN"].family == -2).all()
    assert len(variants("fusion", 137)[0]) == 1
    neighbours(tmp_path, "raw", data.windows(tmp_path)["x"], tmp_path / "knn.parquet")
    nn = pd.read_parquet(tmp_path / "knn.parquet")
    assert len(nn) == 10
    np.testing.assert_array_equal(nn.ref1, t[:10])


def test_history_filter(tmp_path):
    t = CAL - 86400 * 450 + np.arange(48) * 7 * 86400
    t[-4:] = TEST + np.arange(4) * 14400
    y = np.arange(len(t)) % 2
    table(
        tmp_path / "grid.parquet",
        pd.DataFrame(
            {"t": t, "part": np.where(t < CAL, "train", "test"), "eligible": True, "prefix20": True}
        ),
    )
    obs = pd.concat([pd.DataFrame({"t": t, "side": s, "y": y, "complete": True}) for s in (1, -1)])
    mask = np.ones((len(t), UNITS, 6), bool)
    scales = tmp_path / "scales"
    array(scales / "mask.npy", mask)
    array(scales / "start.npy", t[:, None, None] - mask * 86400)
    array(scales / "end.npy", np.repeat(t[:, None], UNITS, axis=1))
    array(scales / "partial.npy", np.zeros((len(t), UNITS, 6), np.float32))
    array(scales / "partial_start.npy", np.zeros((len(t), UNITS), np.int64))
    for unit in data.ALL_SCALES:
        array(scales / f"{unit}.npy", np.ones((len(t), 20, 4), np.int64))
    for num in (1, 2):
        table(tmp_path / "events/labels.parquet", obs)
        data.prepare(tmp_path, tmp_path / str(num))
        obs.loc[obs.t >= TEST, "y"] = -1
    a, b = tmp_path / "1", tmp_path / "2"
    data.same_history(a, b)
    for k, value in data.training(a, True).items():
        np.testing.assert_array_equal(value, data.training(b, True)[k])
