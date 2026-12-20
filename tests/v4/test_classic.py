"""Contrôles indépendants de la recherche classique. Toutes ces séries sont artificielles."""

import numpy as np
import pytest

from V4_VOL25 import motifs as kit
from vol25.v4.classic import density
from vol25.v4.classic_distances import LENGTHS, compare
from vol25.v4.classic_shapes import FOLLOW, SEC, SPLIT, candidates, locations, select


@pytest.mark.parametrize("depth", LENGTHS)
def test_neighbours_exact(depth):
    z = kit.zrows(np.random.default_rng(13).normal(size=(13, depth)).cumsum(1))
    counts = np.array([0, 1, 4, 8])
    (de, ie), (dd, idt), _ = compare(z[-4:], z[:8], counts, 3)
    for j, k in enumerate(counts):
        if k == 0:
            assert np.isinf(de[j]) and np.isinf(dd[j]) and ie[j] == idt[j] == -1
        else:
            ref = [kit.dtw(z[j - 4, :, None], a[:, None], 4) for a in z[:k]]
            assert np.argmin(ref) == idt[j]
            np.testing.assert_allclose(dd[j], min(ref))
            np.testing.assert_allclose(de[j], np.linalg.norm(z[:k] - z[j - 4], axis=1).min())
            assert ie[j] < k
            assert dd[j] <= de[j] + 1e-12


def test_neighbor_tie_future():
    z = kit.zrows(np.array([[3, 2, 1], [3, 2, 1], [1, 2, 3]]))
    e, d, _ = compare(z, z, np.array([0, 1, 2]))
    for _, ids in (e, d):
        np.testing.assert_array_equal(ids, [-1, 0, 0])
    with pytest.raises(ValueError):
        compare(z, z, np.array([1, 2, 4]))


def test_density_frozen():
    rng = np.random.default_rng(18)
    z = np.r_[rng.normal(-2, 0.1, (50, 2)), rng.normal(2, 0.1, (50, 2)), [[200, 300]]]
    t = np.arange(len(z)) * SEC
    f, _, ref, *_ = density(z, t, t < 100 * SEC)
    assert f[-1] == -1 and ref[-1] == -1
    assert len(set(f)) >= 3
    z[-1] = [-2, -2]
    g, _, other, *_ = density(z, t, t < 100 * SEC)
    np.testing.assert_array_equal(f[:-1], g[:-1])
    np.testing.assert_array_equal(ref[:-1], other[:-1])


def test_shape_location_and_gaps():
    seq = np.random.default_rng(28).normal(size=24)
    z = kit.zrows(np.lib.stride_tricks.sliding_window_view(seq, 5))
    t = np.arange(len(z)) * SEC
    idx = np.array([10, 11, 12, 15, 16])
    cand = np.array([7, 14])
    d, k = locations(z, t, idx, cand, 10)
    for i, ii in enumerate(idx):
        for j, jj in enumerate(cand):
            ref, offset = kit.shapelet_distance(seq[ii - 5 : ii + 5], seq[jj : jj + 5])
            np.testing.assert_allclose(d[i, j], ref, atol=1e-12)
            assert k[i, j] == offset
    t[10:] += 60
    with pytest.raises(ValueError):
        locations(z, t, idx, cand, 10)


def test_shape_separation():
    rng = np.random.default_rng(38)
    t = np.arange(200) * SEC * 4
    y = (np.arange(200) % 2).astype(int)
    z = rng.normal(size=(200, 5))
    a = candidates(z, t, y, np.arange(200) < 180, 16).reshape(-1, 2)
    assert len(a) <= 64 and len(set(a.ravel())) == a.size
    assert np.all(y[a[:, 1]] == 0) and np.all(y[a[:, 0]] == 1)
    assert np.all(np.abs(t[a[:, 1]] - t[a[:, 0]]) > FOLLOW + 16 * SEC)


def test_shape_validation_only():
    d = np.random.default_rng(42).uniform(size=(300, 4))
    t = SPLIT + 86400 * (np.arange(300) - 100)
    y = (d[:, 2] < 0.25).astype(int)
    fit = t < SPLIT
    valid = (t >= SPLIT) & (t < SPLIT + 145 * 86400)
    result = select(d, y, t, fit, valid)
    assert result[0] == 2 and np.all((result[3] >= 0) & (result[3] <= 1))
    d[~(fit | valid)] *= 10000
    y[~valid] = 1 - y[~valid]
    after = select(d, y, t, fit, valid)
    for x, z in zip(result, after):
        np.testing.assert_array_equal(x, z)
