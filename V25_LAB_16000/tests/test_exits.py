import unittest

import numpy as np

from vol25_v21.exits import ExitPolicy, barrier_exit, hold_exit, trailing_exit


def toy():
    # Dans ce simulateur seulement, le régime connu à l'entrée indique
    # si la correction de 17 000 à 9 000 sera suivie d'une reprise.
    regime = np.tile([1, -1], 30)
    gains = np.tile([-100, 17_000, 9_000, 31_000], (len(regime), 1))
    gains[regime < 0, -1] = -100
    return np.stack((gains, np.broadcast_to(regime[:, None], gains.shape)), axis=2)


class ExitTests(unittest.TestCase):
    def setUp(self):
        self.x = toy()
        self.policy = ExitPolicy().fit(self.x, self.x[:, :, 0])

    def test_signal_et_temoin(self):
        x = self.x[:2].copy()
        x[:, -1, 0] = [30_000, -500]
        np.testing.assert_array_equal(self.policy.predict_exit(x), [3, 1])
        np.testing.assert_array_equal(hold_exit(x), [3, 3])
        np.testing.assert_array_equal(barrier_exit(x, target=16_000, adverse=8_000), [1, 1])
        np.testing.assert_array_equal(trailing_exit(x, setback=8_000), [2, 2])
        np.testing.assert_array_equal(self.policy.should_exit(1, x[:, 1]), [False, True])

    def test_cibles_sur_bloc_ulterieur(self):
        # Auxiliaire appris sur deux pertes. Au pas 1, il encaisse 1 sur les
        # épisodes suivants, sans apprendre de leurs gains terminaux de 13.
        g = np.array([[2, 1, -3]] * 2 + [[2, 1, 13]] * 2)
        p = ExitPolicy(blocks=2).fit(g[:, :, None], g)
        np.testing.assert_array_equal(p.should_exit(0, [[2]]), [True])
        np.testing.assert_array_equal(p.should_exit(1, [[1]]), [False])

    def test_avenir_invisible_apres_sortie(self):
        x = self.x[1:2].astype(float)
        for change in (1e15, -1e15, np.nan):
            x[0, 2:] = change
            np.testing.assert_array_equal(self.policy.predict_exit(x), [1])

    def test_reproductibilite_et_non_mutation(self):
        x = self.x.copy()
        p = ExitPolicy().fit(x, x[:, :, 0])
        np.testing.assert_array_equal(p.predict_exit(x), self.policy.predict_exit(self.x))
        np.testing.assert_array_equal(x, self.x)

    def test_echeance_et_egalite(self):
        for g, expected in [([[10]], 0), ([[0, 3]], 1), ([[1, 1]], 0)]:
            x = np.asarray(g)[:, :, None]
            p = ExitPolicy().fit(x, g)
            np.testing.assert_array_equal(p.predict_exit(x), [expected])
            np.testing.assert_array_equal(p.should_exit(len(g[0]) - 1, [[-1e8]]), [True])

    def test_seuil_strict_et_invalidation_inclusive(self):
        x = np.array([[16_000, 16_001, 7], [-8_000, 1, 2], [0, 0, 0]])[:, :, None]
        np.testing.assert_array_equal(barrier_exit(x, target=16_000, adverse=8_000), [1, 0, 2])

    def test_erreurs(self):
        x = self.x
        with self.assertRaises(RuntimeError):
            ExitPolicy().predict_exit(x)
        for invalid in (x[:0], x[:, :1], x[:, :, :1], x[:, :, 0]):
            with self.assertRaises(ValueError):
                self.policy.predict_exit(invalid)
        for invalid in (x[:, :, 0] + 1, x[:, -1, 0], x[:, :, 0] * np.nan):
            with self.assertRaises(ValueError):
                ExitPolicy().fit(x, invalid)
        with self.assertRaises(ValueError):
            ExitPolicy().fit(x[:1], x[:1, :, 0])
        with self.assertRaises(ValueError):
            ExitPolicy(ridge=0)
        with self.assertRaises(ValueError):
            trailing_exit(x, setback=-8)


if __name__ == "__main__":
    unittest.main()
