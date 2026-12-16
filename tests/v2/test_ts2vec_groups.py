import torch

from scripts.v2_ts2vec import allowed, instance
from vol25.discovery_models import _contrast


def test_masks_both_directions_except_own_view():
    groups = torch.tensor([[0, 2], [0, 1], [1, 2], [2, 0]])
    mask = allowed(groups)
    assert mask[0].tolist() == [False, False, False, True, True, False, False, True]
    assert torch.equal(mask, mask.T)
    assert not mask.diagonal().any()
    assert mask.diagonal(4).all()


def test_no_duplicates_same_as_original():
    u = torch.randn(7, 24, 11, requires_grad=True)
    v = torch.randn_like(u)
    loss = instance(u, v, allowed(torch.arange(7)[:, None]))
    original = _contrast(u.transpose(0, 1), v.transpose(0, 1))
    torch.testing.assert_close(loss, original)
    loss.backward()
    assert torch.isfinite(u.grad).all()
    assert instance(u, v, allowed(torch.zeros(7, 2))).item() == 0.0
