"""Tests du moteur de première atteinte, sans dépendance aux données réelles."""

import unittest

import numpy as np

from vol25_v21.labels import first_passage


def naive(high, low, idx, prices, sides, horizon, target, adverse, segments):
    durations, codes = [], []
    for first, entry, side in zip(idx, prices, sides):
        duration = 0
        code = -1
        for k in range(first, min(first + horizon, len(high))):
            if segments[k] != segments[first]:
                break
            duration += 1
            gain = (high[k] - entry) if side == 1 else (entry - low[k])
            loss = (entry - low[k]) if side == 1 else (high[k] - entry)
            hit = int(gain > target) + 2 * int(loss >= adverse)
            if hit:
                code = hit
                break
            if duration == horizon:
                code = 0
        durations.append(duration)
        codes.append(code)
    return durations, codes


class FirstPassageTests(unittest.TestCase):
    def test_price_distance_after_entry_and_ties(self):
        for sign in [1, -1]:
            entry = 900000
            if sign == 1:
                high, low = [920000], [900000]
            else:
                high, low = [900000], [880000]
            # Restent 20 000, 16 001, 16 000, 15 999 puis 15 000.
            prices = entry + sign * np.array([0, 3999, 4000, 4001, 5000])
            duration, status = first_passage(
                high, low, [0] * 5, prices, [sign] * 5, horizon=1)
            np.testing.assert_array_equal(duration, [1] * 5)
            np.testing.assert_array_equal(status, [1, 1, 0, 0, 0])

    def test_ambiguous_and_exact_stop(self):
        for side in [-1, 1]:
            if side == 1:
                high, low = [16001, 16000], [-8000, -8000]
            else:
                high, low = [8000, 8000], [-16001, -16000]
            d, s = first_passage(high, low, [0, 1], [0, 0], [side, side])
            np.testing.assert_array_equal(d, [1, 1])
            np.testing.assert_array_equal(s, [3, 2])

    def test_gap_horizon_and_censoring(self):
        # L'extrême de la quatrième barre doit rester invisible avant le trou.
        d, s = first_passage([1, 1, 1, 20000, 1], [0] * 5,
                             np.arange(5), [0] * 5, [1] * 5,
                             horizon=3, segment=[2, 2, 2, 7, 7])
        np.testing.assert_array_equal(d, [3, 2, 1, 1, 1])
        np.testing.assert_array_equal(s, [0, -1, -1, 1, -1])

    def test_default_horizon_boundaries(self):
        n = 20162
        h = np.zeros(n, dtype=np.int64)
        h[20160] = 16001
        d, s = first_passage(h, [0] * n, [0, 1, 2], [0] * 3, [1] * 3)
        np.testing.assert_array_equal(d, [20160, 20160, 20159])
        np.testing.assert_array_equal(s, [0, 1, 1])

    def test_matches_reference(self):
        rng = np.random.default_rng(123)
        for n in [1, 2, 3, 11, 34, 127, 128, 129, 257]:
            mid = rng.integers(-4, 5, n).cumsum()
            high = mid + rng.integers(0, 4, n)
            low = mid - rng.integers(0, 4, n)
            for horizon in [1, 2, 3, 4, 7, 16, 27, 256, 345]:
                idx = rng.permutation(np.repeat(np.arange(n), 2))
                prices = mid[idx] + rng.integers(-2, 3, len(idx))
                side = rng.choice([-1, 1], len(idx))
                seg = (rng.random(n) < 0.03).cumsum()
                for use_segments in [True, False]:
                    want = naive(high, low, idx, prices, side, horizon, 15, 8,
                                 seg if use_segments else np.zeros(n))
                    got = first_passage(high, low, idx, prices, side,
                                        horizon=horizon, target=15, adverse=8,
                                        segment=seg if use_segments else None)
                    for a, b in zip(want, got):
                        np.testing.assert_array_equal(a, b)

    def test_empty_and_multiple_batches(self):
        self.assertEqual(first_passage([], [], [], [], [])[0].size, 0)
        idx = np.arange(70001) % 2
        d, s = first_passage([0, 16001], [0, 0], idx, idx * 0, idx * 0 + 1)
        np.testing.assert_array_equal(d, 2 - idx)
        np.testing.assert_array_equal(s, np.ones_like(idx))

    def test_validation(self):
        valid = dict(high=[2, 3], low=[0, 0], entry_index=[0],
                     entry_price=[0], side=[1])
        for invalid in [dict(horizon=0), dict(side=[0]), dict(high=[3.0, 4.0]),
                        dict(high=[1]), dict(low=[3, 0]), dict(entry_index=[-1]),
                        dict(entry_index=[2]), dict(entry_price=[]),
                        dict(segment=[1, 0]), dict(segment=[0]), dict(target=-1),
                        dict(adverse=0), dict(target=1.1), dict(side=[[1]])]:
            with self.assertRaises(ValueError):
                first_passage(**(valid | invalid))
        for value in [2**63 - 1, -(2**63), np.uint64(2**63)]:
            with self.assertRaises(OverflowError):
                first_passage(**(valid | dict(entry_price=[value])))


if __name__ == "__main__":
    unittest.main()
