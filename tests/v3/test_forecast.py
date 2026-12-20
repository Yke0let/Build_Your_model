"""Séries artificielles, sans entraînement, sans accès aux archives."""

import numpy as np
import pandas as pd
import pytest
import torch

from vol25.core import RESERVED
from vol25.data import ALL_SCALES
from vol25.v3 import forecast
from vol25.v3.forecast_archives import verify_search
from vol25.v3.forecast_data import CLOSED, FORMING, multi_features, positions
from vol25.v3.forecast_math import (
    bootstrap,
    calibrate,
    causal_windows,
    decide,
    descriptive_smoother,
    dtw,
    filtered,
    matrix_dtw,
    observed_labels,
    pava_holm,
    standard,
    train_bank,
)
from vol25.v3.forecast_net import TemporalBranches, loss
from vol25.v3.forecast_stats import metrics, reliability


def test_locked_profile(monkeypatch, tmp_path):
    with pytest.raises(PermissionError):
        forecast.permit("")
    monkeypatch.setattr(forecast, "authorize", lambda _: None)
    p = tmp_path / "invalid.json"
    monkeypatch.setattr(forecast, "PILOT", p)
    for v in ("false", "1", '"valid"'):
        p.write_text('{"valid":' + v + "}")
        with pytest.raises(PermissionError):
            forecast.permit("research-v3")


def test_cut_is_exclusive_and_ambiguous_is_unknown():
    lab = pd.DataFrame(
        {
            "decision_time": [RESERVED - 240] * 5,
            "fill_time": [RESERVED - 180] * 5,
            "first_target": [1, 2, 3, 2, 1],
            "first_adverse": [0, 2, 0, 2, 2],
            "priority": [0, 2, 0, 0, 0],
            "observed": [20160] * 5,
            "potential": [16500.0] * 5,
            "mae": [8000.0] * 5,
        }
    )
    lab = lab.astype({"first_target": "int32", "first_adverse": "int32", "priority": "int8"})
    y = observed_labels(lab, RESERVED)
    np.testing.assert_array_equal(y["status"], [1, 2, -1, 3, 1])
    np.testing.assert_array_equal(y["observed"], 2)
    np.testing.assert_array_equal(np.isfinite(y["potential"]), [False, True, False, False, True])
    assert y["known_at"].max() == RESERVED - 60
    assert np.isnan(y["mae"][2])
    with pytest.raises(ValueError):
        observed_labels(lab, RESERVED + 1)


def test_training_excludes_test_and_purge_rows():
    d = {
        "x": np.arange(9),
        "t": np.arange(9),
        "train": np.array([0, 1]),
        "valid": np.array([4, 5]),
        **{key: np.ones((9, 2)) for key in ["potential", "mae", "status"]},
    }
    v = forecast.train_data(d)
    assert len(v["x"]) == 6
    assert np.isnan(v["status"][2:4]).all()
    np.testing.assert_array_equal(v["mae"][4:6], 1)


def test_truncate_and_change_future():
    t = np.array([0, 1, 2, 4, 5, 6, 7, 8, 9, 10]) * 14400
    x = np.array([0.0, 1.0, -1.0, 1.0, 1.0, -1.0, -2.0, -2.0, -1.0, 0.0])

    def stream(x, t):
        v, _m, _s = standard(x[:, None], np.arange(3))
        alpha, flag, bp, _ = filtered(v.ravel(), t)
        w, full = causal_windows(x, t, 3)
        return alpha, flag, bp, w, full

    short = stream(x[:7], t[:7])
    assert not short[-1][3] and short[-1][5]
    for future in (10.0, -2000.0):
        x[7:] = future
        for past, s in zip(stream(x, t), short, strict=True):
            np.testing.assert_array_equal(past[:7], s)
    # Une fuite artificielle d'une H4 doit échouer.
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(np.roll(x, -1)[:7], np.roll(x[:7], -1))


def test_filtered_is_distinct_from_smoothing_and_resets():
    t = 14400 * np.array([0, 1, 2, 3, 5, 6])
    z = np.array([0.0, 0.5, 3.0, 2.0, 0.0, 0.0])
    a, flag, _, trans = filtered(z, t)
    np.testing.assert_allclose(a.sum(1), 1)
    smooth = descriptive_smoother(a, t, trans)
    np.testing.assert_allclose(smooth.sum(1), 1)
    assert not np.allclose(a[0], smooth[0])
    np.testing.assert_allclose(a[0], a[4])
    assert flag[2] == 1 and flag[4] == 0


def test_dtw_reference():
    a = np.array([[0.0], [1.0], [1.0], [1.0], [2.0]])
    b = np.array([[0.0], [0.0], [0.0], [1.0], [2.0]])
    assert dtw(a, b) == 0
    assert dtw(a, b, 0) == pytest.approx(np.linalg.norm(a - b))
    x = np.stack([a, b])
    np.testing.assert_allclose(matrix_dtw(x, x), np.zeros((2, 2)))


def test_dedup_and_unknown():
    t = 14400 * np.arange(6)
    ids, groups = train_bank(t + 60, np.array([1, 1, 2, -1, -1, -1]), t, np.arange(6), 100000)
    np.testing.assert_array_equal(ids, [1, 2, 4])
    assert len(np.unique(groups[ids])) == 3
    with pytest.raises(ValueError):
        train_bank(t + 60, -np.ones(6), t, np.arange(6), t[-1])
    with pytest.raises(ValueError):
        positions(ids, np.array([6]))


def test_verify_search_detects_permutation():
    q = np.array([[0.0], [1.0]])
    bank = np.array([12, 15, 18])
    ids = np.array([[12, 15], [12, 15]])
    distances = np.array([[0.0, 1.0], [0.0, 1.0]])
    res, exact, _ = verify_search(q, np.arange(3.0)[:, None], bank, ids, distances)
    assert res["rank_changes"] == 1
    np.testing.assert_array_equal(exact[1], [15, 12])


def test_threshold_and_conflict():
    score = np.array([[0.5, 0.5], [0.7, 0.7], [0.6, 0.8], [0.7, np.nan], [0.49, 0.4]])
    np.testing.assert_array_equal(decide(score, [0.5, 0.5]), [0, 0, 1, -1, 0])
    p, th, info = calibrate(np.ones(21) * 0.1, np.zeros(21), np.arange(21), np.array([], int))
    assert np.isnan(p).all() and np.isnan(th) and "missing" in info


def test_features_masks_and_partial_availability():
    data = {}
    for tf in ALL_SCALES:
        data.update({tf + "_" + name: np.array([0.0, 1.0, -1.0]) for name in CLOSED})
        data[tf + "_mask"] = [1.0, 1.0, 0.0]
        if tf != "M1":
            data.update({"partial_" + tf + "_" + name: np.ones(3) for name in FORMING})
    x, _ = multi_features(pd.DataFrame(data), np.arange(2))
    assert x.shape == (3, 21, len(CLOSED) + len(FORMING))
    assert not x[2, :, : len(CLOSED)].any()
    assert not x[:, list(ALL_SCALES).index("M1"), len(CLOSED) :].any()


@pytest.mark.parametrize("partial", [False, True])
def test_forward_mask_and_quantiles(partial):
    net = TemporalBranches(partial).eval()
    rows = torch.ones(4, 12, 21, len(CLOSED) + len(FORMING))
    rows[:, :, 0] = 0
    with torch.inference_mode():
        logits, q, att = net(rows)
        assert not att[:, 0].any()
        assert torch.all(q.diff(dim=-1) > 0)
        assert torch.isfinite(logits).all()
        torch.testing.assert_close(att.sum(-1), torch.ones(4))
        a, b = loss(logits, q, torch.full((4, 2), float("nan")), torch.full((4, 2, 2), float("nan")))
        assert a == b == 0
        rows[:, :, 0, 0] = 100
        torch.testing.assert_close(net(rows)[0], logits)
        rows[:, :, :, len(CLOSED)] = 50
        if not partial:
            torch.testing.assert_close(net(rows)[0], logits)
        rows[:, :, 3] = 0
        torch.testing.assert_close(net(rows, 3)[0], net(rows)[0])


def test_inference_diagnostics():
    days = np.arange(365) * 86400
    obs = np.ones(len(days)) * 0.1
    result = bootstrap(obs, days, 56, 2023)
    np.testing.assert_allclose([result[k] for k in ("effect", "lo", "hi")], 0.1)
    np.testing.assert_allclose(
        pava_holm([0.04, 0.001, np.nan, 0.5]), [0.08, 0.003, np.nan, 0.5], equal_nan=True
    )
    rows, ece = reliability(np.array([0.0, 0.1, 1.0, np.nan]), np.array([0.0, 1.0, 1.0, 0.0]), {})
    assert ece == pytest.approx(0.3) and sum(r["count"] for r in rows) == 3
    t = days[:6]
    score = np.full(6, 0.5)
    summary, _ = metrics(
        t,
        np.array([1, 1, 1, 1, 1, 0]),
        np.array([1, 1, 2, -1, 3, 0]),
        np.array([60, 60, -1, -1, -1, -1]),
        t + 60,
        score,
        score,
        1,
        52,
        {},
    )
    assert summary["precision"] == pytest.approx(2 / 3)
    assert summary["recall"] == 1 and summary["found"] == 1
