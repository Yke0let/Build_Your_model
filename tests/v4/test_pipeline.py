"""Contrats de bout en bout V4. Contrôles synthétiques et horloges disjointes."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from vol25.v2.runner import Campaign
from vol25.v4 import controls, diagnosis, predict, simple, source, structural
from vol25.v4 import paths as v


def minute_sample():
    t = v.epoch("2021-01-01") + 60 * np.arange(1, 17000)
    p = np.tile([10000000, 10000050, 9999940, 10000003], (len(t), 1))
    return t, p


def test_no_research_default():
    with pytest.raises(PermissionError):
        v.authorize(None)
    with pytest.raises(PermissionError):
        v.authorize("research-v3")


def test_window_does_not_know_next_gap():
    t, p = minute_sample()
    j = 11040
    _, g = source.build(t, p, [])
    _, short = source.build(t[:j], p[:j], [])
    pd.testing.assert_frame_equal(g[g.t <= t[j - 1]], short)
    assert short.eligible.iloc[-1]
    _, gap = source.build(np.delete(t, j), np.delete(p, j, axis=0), [])
    assert gap.eligible[gap.t == t[j - 1]].iloc[0]
    assert not gap.eligible[gap.t > t[j]].any()


def test_never_read_reserved_close():
    t, p = minute_sample()
    t[-1] = v.RESERVED
    with pytest.raises(ValueError):
        source.build(t, p, [])


def test_cut_inclusive():
    t, p = minute_sample()
    interval = [(t[11], t[15])]
    assert (~source.admissible(t, interval)).sum() == 5
    with pytest.raises(ValueError):
        source.build(t, p, interval)


def test_extreme_values_and_shift():
    assert len(controls.mutation()) == 64
    assert controls.controls()["leak_rejected"]


def test_bad_availability():
    with pytest.raises(ValueError):
        controls.assert_timing(np.arange(4), np.array([0, 1, 2, 4]))


def test_distinct_fit_and_calibration():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(300, 4))
    t = np.arange(300)
    y = (x[:, 0] + rng.normal(size=len(t)) > 0).astype(float)
    p, _ = predict.calibrate(t < 100, (t >= 100) & (t < 200), y, x, 0.1)
    y[t >= 200] = 1 - y[t >= 200]
    alt, _ = predict.calibrate(t < 100, (t >= 100) & (t < 200), y, x, 0.1)
    np.testing.assert_equal(p, alt)


def test_fixed_weight_shrinkage_and_missing():
    prior, rates, n = predict.rates(
        np.array([0, 1, 0, 2, -2]),
        np.array([0, 1, 1, 0, 1.0]),
        np.array([False] * 5),
        np.array([True, True, True, False, False]),
    )
    assert prior == 2 / 3
    assert rates[1] == (1 + prior * 30) / 31
    assert rates[3] == rates[4] == prior
    assert n[3] == n[4] == 0


def test_fallback_one_class():
    y = np.r_[np.zeros(40), np.ones(60)]
    i = np.arange(100)
    p, fit = predict.calibrate(i < 40, (i >= 40) & (i < 90), y, i[:, None], 0.1)
    assert (p == 1).all() and fit["cal"]["fallback"] == 1


def test_empty_family_not_invented():
    z = np.arange(12)
    f, params = simple.assignment(z[:, None], z, z > 0, z < 8, "toy")
    assert params is None and (f.family == -2).all() and (f.ref_t == -1).all()


def test_fit_fixed_when_changing_queries():
    z = np.arange(100)
    x = np.random.default_rng(42).normal(size=(100, 4))
    f, a = simple.assignment(x, z, z >= 0, z < 80, "toy")
    x[80:] *= 1000
    g, b = simple.assignment(x, z, z >= 0, z < 80, "toy")
    for i, j in zip(a, b):
        np.testing.assert_equal(i, j)
    pd.testing.assert_frame_equal(f[:80], g[:80])


def test_gate_strict_and_direction():
    x = pd.DataFrame(
        {"signal": [0, -1, 1, 1, 1], "valid": True, "v3_p": [0.2, 0.3, np.nan, 0.33, 0.33000001]}
    )
    assert structural.classify(x, 1).tolist() == [
        "silence",
        "oppose",
        "effectif_insuffisant",
        "sous_seuil",
        "accepte",
    ]


@pytest.mark.parametrize("side", [-1, 1])
def test_entry_exit_and_adverse_priority(side):
    _, p = minute_sample()
    a = 10000000
    p[1, 1] = a + 5000000
    p[2, 1:3] = a + 1600001, a - 1600001
    r = SimpleNamespace(i=0, observed=1, race=1, entry_cents=a, side=side, hit=1, bad=1)
    assert diagnosis.trade(r, p) == ("cible", a + side * 1600001, 2)
    r.race = 3
    assert diagnosis.trade(r, p) == ("ambigu_stop", a - side * 800000, 2)
    r.race = -1
    assert diagnosis.trade(r, p) == ("censure", None, None)


def test_lock_rejects_duplicate(tmp_path):
    with Campaign(tmp_path), pytest.raises(RuntimeError), Campaign(tmp_path):
        pass
