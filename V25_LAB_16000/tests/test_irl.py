"""Tests artificiels de calcul. Aucune démonstration de marché n'est chargée."""

import unittest
from dataclasses import replace

import numpy as np

from vol25_v21.irl import CausalExitIRL, ExitDemo, _dual


def synthetic_demo(n):
    ticks = np.arange(1, n + 1)
    return ExitDemo([0] * n, [0] * (n - 1) + [1], ticks - 1, ticks,
                    provenance="synthetic_test", oracle=False)


class TestCausalExit(unittest.TestCase):
    P = np.ones((1, 1))
    # Une unité par pas de maintien, aucune à la sortie.
    phi = np.array([[[1.0], [0.0]]])

    def fit_toy(self, demos, **kwargs):
        return CausalExitIRL(4, synthetic_test=True, **kwargs).fit(
            self.P, self.phi, demos, cutoff=20, model_available_at=15)

    def test_preference_et_sortie_forcee(self):
        short = self.fit_toy([synthetic_demo(i) for i in (1, 1, 2)])
        long = self.fit_toy([synthetic_demo(i) for i in (4, 3, 4)])
        for m in (short, long):
            self.assertTrue(m.converged_)
            self.assertEqual(m.n_episodes_, 3)
            self.assertTrue(np.all(np.diff(m.loss_history_) <= 0))
            self.assertLess(m.loss_history_[-1], m.loss_history_[0])
            np.testing.assert_allclose(m.policy_.sum(axis=-1), 1)
            np.testing.assert_array_equal(m.policy_[-1, 0], [0.0, 1.0])
        self.assertGreater(short.policy_[0, 0, 1], long.policy_[0, 0, 1])
        self.assertGreater(long.coef_[0], 0)
        self.assertLess(short.coef_[0], 0)

    def test_uniforme_sur_dates_de_sortie(self):
        # Si tous les temps d'arrêt sont équiprobables, w=0 et P(sortir)=1/T restant.
        model = self.fit_toy([synthetic_demo(i) for i in range(1, 5)])
        np.testing.assert_allclose(model.policy_[:, 0, 1], [1 / 4, 1 / 3, 1 / 2, 1])
        self.assertEqual(model.n_iter_, 0)

    def test_gradient_dynamique_stochastique(self):
        rng = np.random.default_rng(74)
        P = np.array([[0.6, 0.4], [0.1, 0.9]])
        args = (P, rng.normal(size=(2, 2, 3)), np.array([0.75, 0.25]),
                np.array([0.2, 0.3, -0.1]), 7, 0.02)
        w = np.array([-0.3, 0.5, 0.9])
        _, gradient, _ = _dual(w, *args)
        h = 1e-6
        fd = [(_dual(w + h * e, *args)[0] - _dual(w - h * e, *args)[0]) / (2 * h)
              for e in np.eye(3)]
        np.testing.assert_allclose(gradient, fd, rtol=1e-6, atol=1e-7)

    def test_horizon_84_sur_chaine_synthetique(self):
        rng = np.random.default_rng(42)
        P = rng.dirichlet(np.ones(5), size=5)
        phi = rng.normal(size=(5, 2, 4))
        demos = []
        for j in range(40):
            n = rng.integers(10, 84)
            tm = np.arange(j * 100, j * 100 + n)
            states = [int(rng.integers(5))]
            for _ in range(n - 1):
                states.append(rng.choice(5, p=P[states[-1]]))
            demos.append(replace(synthetic_demo(n), states=states, decided_at=tm, available_at=tm))
        model = CausalExitIRL(84, synthetic_test=True, tol=1e-5).fit(
            P, phi, demos, cutoff=5000, model_available_at=4999)
        self.assertTrue(model.converged_)
        self.assertTrue(np.isfinite(model.reward_).all())
        np.testing.assert_allclose(model.policy_.sum(axis=-1), 1)

    def test_provenance_obligatoire_et_separation(self):
        d = synthetic_demo(2)
        for source in ("synthetic_test", "retrospective", None):
            with self.subTest(source=source), self.assertRaises(ValueError):
                CausalExitIRL(4).fit(self.P, self.phi, [replace(d, provenance=source)],
                                    cutoff=20, model_available_at=15)
        for change in (dict(oracle=True), dict(oracle=None), dict(provenance=None),
                       dict(provenance="blind_replay")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.fit_toy([replace(d, **change)])
        with self.assertRaises(ValueError):
            self.fit_toy([])

    def test_chronologie_et_actions(self):
        d = synthetic_demo(2)
        for change in (dict(available_at=[0, 3]), dict(decided_at=[1, 20]),
                       dict(decided_at=[2, 1]), dict(decided_at=[2, 2]),
                       dict(available_at=[0.0, 1.0]), dict(states=[1, 0]),
                       dict(states=[0]), dict(actions=[1, 1]), dict(actions=[0, 0]),
                       dict(actions=[2, 1])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.fit_toy([replace(d, **change)])
        with self.assertRaises(ValueError):
            self.fit_toy([synthetic_demo(5)])
        with self.assertRaises(ValueError):
            CausalExitIRL(4, synthetic_test=True).fit(
                self.P, self.phi, [d], cutoff=20, model_available_at=20)

    def test_matrice_et_support(self):
        d = replace(synthetic_demo(2), states=[0, 1])
        for matrix in (np.eye(2), [[0.2, 0.3], [0.2, 0.8]],
                       [[-0.1, 1.1], [0.2, 0.8]], [[np.nan, 0.0], [0.2, 0.8]]):
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                CausalExitIRL(4, synthetic_test=True).fit(
                    matrix, np.repeat(self.phi, 2, axis=0), [d],
                    cutoff=20, model_available_at=19)


if __name__ == "__main__":
    unittest.main()
