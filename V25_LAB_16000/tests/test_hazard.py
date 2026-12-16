import unittest
import numpy as np
from vol25_v21.hazard import DiscreteHazard


class TestHazard(unittest.TestCase):
    def test_bin_mask_and_mass(self):
        x = np.array([[1],[2],[3],[4],[5],[6]])
        model = DiscreteHazard([2,4,6]).fit(x,[2,1,3,4,6,6],[1,-1,3,2,1,0],np.arange(6))
        self.assertEqual(model.n_risk_,[5,4,2])
        curve = model.predict(x)
        np.testing.assert_allclose(curve.target_lower+curve.adverse_upper+curve.survival,1.)
        np.testing.assert_allclose(curve.target_upper+curve.adverse_lower+curve.survival,1.)
        self.assertTrue((np.diff(curve.target_lower,axis=1) >= 0).all())
        self.assertTrue((np.diff(curve.survival,axis=1) <= 0).all())
        self.assertTrue((curve.target_upper[:,1] > curve.target_lower[:,1]).all())

    def test_train_signal(self):
        x = np.arange(-40,41)[:,None]
        y = np.where(x[:,0]>0, 1, 2)
        m = DiscreteHazard([1,3]).fit(x,np.ones(len(x),int),y,np.arange(len(x)))
        c = m.predict([[-30],[30]])
        self.assertLess(c.target_lower[0,-1], .2)
        self.assertGreater(c.target_lower[1,-1], .8)
        np.testing.assert_array_equal(c.survival, 0)

    def test_right_censor_prevents_extrapolation(self):
        m = DiscreteHazard([1,3]).fit([[1],[2]],[1,2],[-1,-1],[1,2])
        c = m.predict([[1]])
        self.assertEqual(c.survival[0,0],1)
        self.assertTrue(np.isnan(c.target_lower[0,1]))

    def test_equal_episode_weight(self):
        m = DiscreteHazard([1]).fit([[1],[1],[1]],[1,1,1],[1,1,2],[1,1,2])
        self.assertAlmostEqual(m.predict([[1]]).target_lower[0,0], .5)

    def test_bad_grid(self):
        for grid in ([1,1],[2,1],[0,2]):
            with self.assertRaises(ValueError):
                DiscreteHazard(grid)
