import unittest
import numpy as np
from vol25_v21.fold import evaluate, label_fold
from vol25_v21.native import describe
from vol25_v21.analogues import LOCK


class TestFold(unittest.TestCase):
    def setUp(self):
        n = 12
        start = 100+np.arange(n)*10
        # Une cotation à deux décimales. 16000,00 échoue, 16000,01 réussit.
        base = 90000000
        high = np.full((n, 3), base + 1600000)
        high[::2, 2] += 1
        self.p = dict(minutes=(start[:,None] + np.arange(3)).ravel(), high=high.ravel(),
                      low=np.full(n*3, base-100), X=np.arange(2*n).reshape(n, 2),
                      decision=start-1, available=start-1, groups=np.arange(n),
                      entry_index=np.arange(n)*3, entry_price=np.full(n, base),
                      unit="price_units", side=1, steps_per_unit=100, horizon=3,
                      cutoff=179)

    def test_units_horizon_and_cutoff(self):
        d,s,_ = label_fold(self.p)
        np.testing.assert_array_equal(s, [1,0]*6)
        np.testing.assert_array_equal(d, [3]*12)
        report, pred = evaluate(self.p, k=3)
        self.assertEqual(report["groupes_apprentissage"], 8)
        self.assertEqual(report["decisions_test"], 4)
        self.assertTrue((pred["siamois_neighbors"] < 8).all())

    def test_reflect_direction(self):
        d, s, _ = label_fold(self.p)
        alt = dict(self.p, side=-1, high=180000000-self.p["low"], low=180000000-self.p["high"])
        dd, ss, _ = label_fold(alt)
        np.testing.assert_array_equal(dd, d)
        np.testing.assert_array_equal(ss, s)

    def test_gap(self):
        self.p["minutes"][2:] += 1
        self.assertEqual(label_fold(self.p)[1][0], -1)

    def test_future_changes_cannot_alter_neighbors_or_prediction(self):
        _, first = evaluate(self.p, k=3)
        self.p["high"][24:] += 99999
        _, second = evaluate(self.p, k=3)
        self.assertFalse(np.array_equal(first["status"], second["status"]))
        for name in ("siamois_low", "siamois_neighbors", "euclidien_high", "base_low"):
            np.testing.assert_array_equal(first[name],second[name])

    def test_unknowns_and_lock(self):
        for key in ("available", "decision", "minutes"):
            corrupt = self.p[key].copy()
            corrupt[-1] = LOCK
            with self.assertRaises(ValueError):
                label_fold(dict(self.p, **{key:corrupt}))
        self.p["groups"][-1] = 0
        with self.assertRaises(ValueError):
            evaluate(self.p, k=2)

    def test_no_positive_class(self):
        self.p["high"][:] = 90000000
        result, _ = evaluate(self.p, k=3)
        self.assertIn("siamois",result["non_entraines"])
        self.assertIn("euclidien",result["scores_par_decision"])


class TestNative(unittest.TestCase):
    def test_incomplete_last_candle_hidden(self):
        ohlc = np.array([[100,102,99,101],[101,103,101,103],[103,122,102,121]])
        a, valid = describe([240,480,720],ohlc,[479,480,617,720],period=240,length=2)
        self.assertEqual(valid.tolist(),[False,True,True,True])
        ohlc[2,1] += 50000
        b,_ = describe([240,480,720],ohlc,[479,480,617,720],period=240,length=2)
        np.testing.assert_array_equal(a[:3],b[:3])
        self.assertFalse(np.array_equal(a[-1],b[-1]))

    def test_gap_not_filled(self):
        ohlc = np.array([[100,102,99,101],[101,103,101,103],[103,122,102,121]])
        _, valid = describe([60,120,240],ohlc,[60,120,180,240],period=60,length=2)
        self.assertEqual(valid.tolist(),[False,True,False,False])
