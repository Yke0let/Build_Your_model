"""Validation mécanique des deux représentations sur des données artificielles."""
import unittest

import numpy as np

from vol25_v21.metric import PairEncoder, StandardEncoder, _objective, _pairs, _pools


class TestMetric(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(888)
        self.y = np.arange(100) % 2
        self.g = np.arange(100) // 2  # Deux issues différentes par épisode.
        self.X = r.normal(size=(100, 8))
        self.X[:, 0] = self.y * 4 + r.normal(0, 0.1, 100)

    def test_paires_equilibrees(self):
        y = np.r_[np.zeros(101), np.ones(3)]
        g = np.array(["long"] * 100 + ["b", "b", "d", "e"], dtype=object)
        pools = _pools(y, g, len(g))
        a, b, same = _pairs(pools, np.random.default_rng(7), 2000)
        self.assertFalse((g[a] == g[b]).any())
        np.testing.assert_array_equal(y[a] == y[b], same)
        for i in range(2):
            for j in range(2):
                self.assertEqual(np.sum((y[a] == i) & (y[b] == j)), 2000)
        # Les cent lignes d'un épisode ne monopolisent pas les tirages.
        self.assertTrue(1800 < (g[a] == "long").sum() < 2200)

    def test_perte_et_reproductibilite(self):
        model = PairEncoder(embedding_dim=5, epochs=12, seed=0)
        model.fit(self.X, self.y, self.g)
        z = model.transform(self.X)
        self.assertEqual(z.shape, (100, 5))
        self.assertEqual(len(model.loss_history_), 13)
        self.assertLess(model.loss_history_[-1], model.loss_history_[0] / 10)
        model.fit(self.X, self.y, self.g)
        np.testing.assert_allclose(z, model.transform(self.X), atol=1e-12)

    def test_pas_d_ajustement_sur_le_futur(self):
        for model in [PairEncoder(epochs=2), StandardEncoder()]:
            model.fit(self.X, self.y, self.g)
            x = self.X[:3]
            a = model.transform(x)
            b = model.transform(np.vstack([x, 1e6 * x]))
            np.testing.assert_allclose(a, b[:3], atol=1e-12)

    def test_colonne_constante_et_standardisation(self):
        model = StandardEncoder().fit([[0, 3], [2, 3]])
        np.testing.assert_allclose(model.transform([[3, 3]]), [[2, 0]])

    def test_gradient_deux_branches(self):
        rng = np.random.default_rng(4)
        xa, xb = rng.normal(size=(2, 12, 3))
        same = np.arange(12) % 2 == 0
        params = [rng.normal(scale=0.1, size=(3, 2)), np.zeros(2)]
        _, grads = _objective(xa, xb, same, params)
        eps = 1e-6
        for p, grad in zip(params, grads):
            for index in np.ndindex(p.shape):
                old = p[index]
                p[index] = old + eps
                hi, _ = _objective(xa, xb, same, params)
                p[index] = old - eps
                lo, _ = _objective(xa, xb, same, params)
                p[index] = old
                self.assertAlmostEqual(grad[index], (hi - lo) / (2 * eps), places=6)

    def test_controles(self):
        for bad in ({"epochs": 0}, {"seed": -1}, {"embedding_dim": 1.5}):
            with self.assertRaises(ValueError):
                PairEncoder(**bad)
        for model in [PairEncoder(epochs=1), StandardEncoder()]:
            with self.assertRaises(RuntimeError):
                model.transform(self.X)
            model.fit(self.X, self.y, self.g)
            for x in [np.ones((2, 3)), self.X[0], self.X[:1] * np.nan]:
                with self.assertRaises(ValueError):
                    model.transform(x)
        for y, groups in [
            (self.y, self.g[:-1]),
            (self.y, np.zeros(100)),
            (self.y, np.where(self.y == 1, 0, self.g)),
            (self.y, self.g * np.nan),
            (self.y, [""] * 100),
            (self.y + 1, self.g),
            (self.y[:-1], self.g),
            (np.ones(100), self.g),
        ]:
            with self.assertRaises(ValueError):
                PairEncoder(epochs=1).fit(self.X, y, groups)


if __name__ == "__main__":
    unittest.main()
