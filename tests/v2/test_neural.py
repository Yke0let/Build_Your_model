import numpy as np
import pytest
import torch

from vol25.core import RESERVED
from vol25.v2 import native, neural


def test_updates():
    t = np.array([60, 120, 900, 960, 1020, 1140, 1200, 1800])
    fresh, b = neural.updates(t)
    np.testing.assert_array_equal(fresh, [0, 2, 5, 7])
    assert np.all(t[fresh[b]] <= t)
    np.testing.assert_array_equal(fresh[b], [0, 0, 2, 2, 2, 5, 5, 7])
    with pytest.raises(ValueError):
        neural.updates(np.r_[t, RESERVED])


def test_compress():
    d = {}
    for name in neural.SCALES:
        n = native.LENGTHS[name]
        x = np.zeros((2, n, 7), dtype=np.float32)
        x[:, :, :4] = np.arange(n)[None, :, None]
        x[:, :, 5] = 1
        x[1, 0, 5] = 0
        d[name] = x
    a = neural.compress(d)
    assert a.shape == (2, 32, 5, 7)
    np.testing.assert_equal(a[0, 0, 0, :4], [0, 15, 0, 15])
    np.testing.assert_equal(a[0, 1, 1, :4], [8, 15, 8, 15])
    assert not a[1, 0].any()
    assert a[1, 1, :, 5].all()


def test_weights_and_neighbors():
    ep = np.array([[8, -1], [8, -1], [8, -1], [9, -1], [-1, 14], [-1, 15]])
    y = (ep >= 0).astype(float)
    g, w = neural.groups_and_weights(y, ep, np.arange(6))
    np.testing.assert_allclose(w.sum(0), [6, 6])
    assert np.isclose(w[:3, 0].sum(), w[3, 0])
    z = np.arange(12).reshape(-1, 2).astype(float)
    scores, ids, d, quality = neural.bank(z, z[3:], g, y, np.arange(len(z)))
    assert (scores > 0).all() and (scores < 1).all()
    assert len(quality) == 2
    for s in (0, 1):
        for row in ids[:, s]:
            selected = g[row[row >= 0], s]
            assert len(np.unique(selected)) == len(selected)
        assert np.isinf(d[:, s, -1]).all()
    with pytest.raises(ValueError):
        neural.groups_and_weights(y, np.full_like(ep, -1), np.arange(len(y)))


def test_supcon_one_episode():
    z = torch.randn(9, 8, requires_grad=True)
    value = neural.supervised_contrastive(z, torch.zeros(9), torch.zeros(9))
    assert value == 0
    value.backward()
    assert torch.count_nonzero(z.grad) == 0


@pytest.mark.parametrize("name", neural.METHODS)
def test_causality_and_gradients(name):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    x = torch.randn(16, 32, 5, 7)
    x[:, :, :, 5] = 1
    x[0] = 0
    model = neural.build_model(name)
    y = torch.randint(2, (16, 2)).float()
    times = torch.arange(16) * 86400
    groups = times[:, None].expand(-1, 2)
    loss = neural.loss(model, name, x, y, torch.ones_like(y), groups, times)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    with torch.no_grad():
        reference = model(x)[:8]
        x[8:] += 100
        assert torch.equal(model(x)[:8], reference)
        torch.testing.assert_close(model(x[:8]), reference, atol=2e-5, rtol=1e-5)
