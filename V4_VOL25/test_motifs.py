import unittest
import numpy as np
import motifs as m


class Motifs(unittest.TestCase):
    def test_past_only(self):
        a=[[0,2,3,5],[1,2,3,4],[0,3,1,5]]
        d,k=m.past_profile(a,[5,10,12],[[1,2,3,4]]*4,[5,10,11,12],block=2)
        np.testing.assert_array_equal(k,[-1,0,1,1])
        self.assertTrue(np.isinf(d[0]))
        self.assertGreater(d[1],0)
        self.assertAlmostEqual(d[2],0)

    def test_temporal_warp(self):
        a=[[1],[2],[2],[3]]
        b=[[1],[2],[3]]
        self.assertEqual(m.dtw(a,b,1),0.)
        self.assertTrue(np.isinf(m.dtw(a,b,0)))
        self.assertEqual(m.dtw(a,b),m.dtw(b,a))

    def test_shape(self):
        d,i=m.shapelet_distance([7,7,12,15,9,12,4],[2,3,1,2])
        self.assertAlmostEqual(d,0)
        self.assertEqual(i,2)
        self.assertEqual(m.shapelet_distance([3,3,3],[1,2])[1],-1)

    def test_constant(self):
        with self.assertRaises(ValueError):
            m.past_profile([[1,1]],[2],[[1,3]],[3])

    def test_reject_unknown(self):
        rng=np.random.default_rng(38)
        x=np.r_[rng.normal(-2,.1,(32,2)),rng.normal(2,.1,(32,2))]
        labels,refs=m.density_fit(x,10)
        self.assertGreaterEqual(len(refs),2)
        pred=m.density_assign([[-2,-2],[2,2],[100,100]],refs)
        self.assertEqual(pred[-1],-1)
        self.assertEqual(len(set(pred.tolist())),3)
