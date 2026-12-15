import numpy as np
import pytest
import torch

from vol25.models import METHODS, CausalConv, train_network


@pytest.mark.parametrize("name", METHODS)
def test_neural(name, tmp_path):
    torch.set_num_threads(1)
    x = np.random.default_rng(1).normal(size=(50, 32, 5, 7)).astype("f")
    x[..., 5] = 1
    x[-1, ...] = 0
    args = (name, x, np.arange(50) % 3, np.arange(32), np.arange(32, 50), tmp_path, "cpu", 42, 1, 16)
    p = train_network(*args)
    x[-1] = 100
    q = train_network(*args)
    np.testing.assert_allclose(p[:-1], q[:-1], atol=1e-6)
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)


def test_causal_conv():
    c = CausalConv(1, 3, 5, dilation=4)
    x = torch.rand(2, 1, 32)
    torch.testing.assert_close(c(x)[:, :, :20], c(x[:, :, :20]))
