import json

import numpy as np
import pytest
import torch

from vol25.discovery import METHODS, build, experiment, predict, score_families
from vol25.discovery_models import metric_loss
from vol25.discovery_vision import annotate, candles, localize


def sample():
    x = np.random.default_rng(5).normal(size=(106, 32, 5, 7)).astype("float32")
    x[..., 1] = np.maximum(x[..., 0], x[..., 3]) + 0.1
    x[..., 2] = np.minimum(x[..., 0], x[..., 3]) - 0.1
    x[..., 5] = 1
    return x, np.arange(len(x)) % 3, np.arange(96), np.arange(96, 106), np.arange(len(x)) * 8640


@pytest.mark.parametrize("name", METHODS)
def test_discovery(tmp_path, name):
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        x, y, tr, te, t = sample()
        hidden = y.copy()
        hidden[te] = -1
        p = experiment(name, x, hidden, tr, te, t, tmp_path, "cpu", 42, 1, 32)
        assert p.shape == (len(te), 3)
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
        assert np.all((p >= 0) & (p <= 1))
        x[te[5:]] *= 9
        check = predict(tmp_path, x, te[:5], t)
        np.testing.assert_allclose(p[:5], check, atol=1e-5)
        if name in ("kmeans", "hdbscan", "gmm"):
            assert sum(s["n"] for s in score_families(tmp_path, y, t)) == 2 * len(te)
        if name == "gan":
            assert np.load(tmp_path / "gan_real_only.npy").shape == p.shape
        if name == "yolo":
            assert json.loads((tmp_path / "localization.json").read_text())["annotations"] > 0
    finally:
        torch.set_num_threads(old)


def test_annotation_geometry():
    x = torch.tensor(
        [[[1.0, 2.0, 1.0, 1.0], [1.0, 4.0, 1.0, 3.0], [3.0, 4.0, 2.0, 3.0], [3.0, 3.0, 1.0, 1.0]]]
    )
    image, norm = candles(x)
    target = annotate(norm)
    assert target[..., 0].sum() == 2
    assert target[..., 5].sum() == 1
    assert image.shape == (1, 3, 32, 4)
    counts = localize(torch.logit(target, eps=1e-6), target)
    assert counts[2] == 2


def test_metric_ignores_same_episode():
    z = torch.randn(8, 24)
    for name in ("siamese", "triplet"):
        assert metric_loss(name, z, torch.arange(8) % 2, torch.arange(8) * 60) == 0


@pytest.mark.parametrize("name", ["gpt", "llama"])
def test_autoregressive(name):
    model = build(name).eval()
    ids = torch.arange(32)[None]
    a = model.encode(ids)
    ids[:, 13:] = 1
    b = model.encode(ids)
    torch.testing.assert_close(a[:, :13], b[:, :13])


def test_episode_exclusion():
    from vol25.discovery_families import spaced

    times = np.array([0, 92 * 60, 93 * 60, 250 * 60, 300 * 60])
    episodes = np.array([18, 19, 20, 18, 21])
    assert spaced(times, episodes).tolist() == [0, 2, 4]
    z = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    for separation in (92, 250):
        clock = torch.tensor([0, separation * 60])
        same_episode = torch.tensor([55, 55])
        assert metric_loss("siamese", z, torch.ones(2), clock, same_episode) == 0
    assert metric_loss("siamese", z, torch.ones(2), clock, torch.tensor([55, 56])) > 0


def test_masked_candles():
    p = torch.tensor(
        [[[1.0, 2.0, 1.0, 1.0], [1.0, 4.0, 1.0, 3.0], [3.0, 4.0, 2.0, 3.0], [3.0, 3.0, 1.0, 1.0]]]
    )
    mask = torch.tensor([[False, True, True, True]])
    a, points = candles(p, mask=mask)
    assert annotate(points, mask=mask)[..., 0].sum() == 1
    p[:, 0] *= 1000
    b, _ = candles(p, mask=mask)
    torch.testing.assert_close(a, b)
    empty, v = candles(p, mask=~torch.ones_like(mask))
    assert empty.sum() == 0 and torch.all(torch.isfinite(v))
