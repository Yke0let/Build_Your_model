import unittest
import numpy as np
from vol25_v21.risks import incidence
from vol25_v21.analogues import PatternBank, LOCK
from vol25_v21.metric import StandardEncoder, PairEncoder


class RisksTest(unittest.TestCase):
    def test_exact_order_bounds(self):
        c = incidence([1, 2, 3, 4], [1, 2, 3, 0], [1, 2, 3, 4], horizon=4)
        np.testing.assert_allclose(c.target_lower, .25)
        np.testing.assert_allclose(c.target_upper, [.25, .25, .5, .5])
        np.testing.assert_allclose(c.target_lower+c.adverse_upper+c.survival, 1.)
        np.testing.assert_allclose(c.target_upper+c.adverse_lower+c.survival, 1.)
        np.testing.assert_array_equal(c.at_risk, [4, 3, 2, 1])

    def test_censor_at_same_time(self):
        c = incidence([1, 1, 2], [-1, 2, 1], [1, 2, 3], horizon=3)
        np.testing.assert_allclose(c.target_lower, [0., 2/3, 2/3])
        np.testing.assert_allclose(c.adverse_lower, 1/3)
        self.assertTrue(c.supported.all())

    def test_no_extrapolation(self):
        c = incidence([3, 2], [-1, 1], [3, 4], horizon=4)
        self.assertFalse(c.supported[1])
        self.assertTrue(np.isnan(c.target_lower[1]))
        self.assertEqual(c.target_upper[0], .5)

    def test_invalid_duration(self):
        for args in [([1], [0], [1]), ([3], [-1], [2]), ([1], [1], [4]),
                     ([0], [1], [1]), ([2], [7], [2]), ([2], [1], [0])]:
            with self.assertRaises(ValueError):
                incidence(*args, horizon=3)


class BankTest(unittest.TestCase):
    def fit(self, k=2, encoder=StandardEncoder, tail=1.):
        # La dernière ligne commence avant la coupure mais expire à celle-ci.
        return PatternBank(encoder(), horizon=10, k=k).fit(
            [[0], [0], [1], [2], [3], [tail]], [1, 2, 10, 3, 2, 1], [1, 2, 0, 1, 2, 1],
            [11, 11, 12, 13, 14, 15], [1, 2, 3, 4, 5, 89],
            [2, 3, 4, 5, 6, 90], cutoff=100)

    def test_deduplicate_and_exclude(self):
        b = self.fit()
        ids, _, c = b.query([0], minute=100, group=15, horizons=[10])
        self.assertEqual(ids.tolist(), [0, 2])
        self.assertEqual(c.target_lower.item(), .5)
        ids, _, _ = b.query([0], minute=100, group=11, horizons=[10])
        self.assertEqual(ids.tolist(), [2, 3])

    def test_purge_before_fit(self):
        for enc in (StandardEncoder, PairEncoder):
            a = self.fit(encoder=enc)
            b = self.fit(encoder=enc, tail=1.e10)
            np.testing.assert_array_equal(a.emb, b.emb)
            self.assertEqual(len(b.groups), 5)

    def test_abstain_and_dates(self):
        b = self.fit(k=4)
        self.assertIsNone(b.query([0], minute=101, group=11, horizons=[10])[2])
        for minute in (99, LOCK, LOCK+1):
            with self.assertRaises(ValueError):
                b.query([0], minute=minute, group=10, horizons=[1])

    def test_low_dimension_index_vs_exhaustive(self):
        rng = np.random.default_rng(14)
        n = 1600
        x = rng.integers(-10, 11, (n, 3))
        x[:100] = 0
        t = np.arange(n) + 2
        g = t // 4
        b = PatternBank(StandardEncoder(), horizon=10, k=12)
        b.fit(x, np.ones(n,int), np.ones(n,int), g, t, t+1, cutoff=2000)
        index = b._tree
        for q in ([0,0,0], [5,5,5], [8,-4,5]):
            z = b.encoder.transform([q])[0]
            dist = np.linalg.norm(b.emb-z, axis=1)
            seen, target = {3}, []
            for j in np.argsort(dist, kind='stable'):
                if g[j] not in seen:
                    target.append(j)
                    seen.add(g[j])
                if len(target) == 12:
                    break
            for tree in (index,None):
                b._tree = tree
                ids, d, _ = b.query(q, minute=2100, group=3, horizons=[2])
                np.testing.assert_array_equal(ids, target)
                np.testing.assert_allclose(d, dist[ids])
