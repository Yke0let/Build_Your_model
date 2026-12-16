"""Contrôles autonomes de la banque historique et du rapport après gel."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from vol25.v2 import neural
from vol25.v2 import neural_families as families


def test_windows_mask_gaps_and_future():
    times = np.array([60, 120, 240, 300, 360, 420])
    bars = np.arange(24, dtype=float).reshape(-1, 4)
    assert families._window(times, 3) == slice(2, 4)
    assert families._window(times, 4, n=2) == slice(3, 5)
    expected = families.candle(times, bars, 3, "historique")
    bars[4:] = 1e9
    bars[:2] = -1e9
    assert families.candle(times, bars, 3, "historique") == expected
    assert expected.count("<rect ") == 2


def test_fold_edge_and_unresolved_amplitudes():
    df = pd.DataFrame(
        {
            "fill_time": [60, 120, 180, 240, 300, -1],
            "label_end": [180, 240, 300, 360, 420, -1],
            "status": [1, 1, 2, 1, 1, -1],
            "first_adverse": [3, 0, 2, 0, 0, 0],
            "observed": [3, 1, 3, 3, 3, 0],
            "potential": [16900.0, 18000.0, 13000.0, 16500.0, 17000.0, 0],
            "drawdown": [30.0, 30.0, 9000.0, 30.0, 30.0, 0],
        }
    )
    a = families._labels(df, np.arange(len(df)), 360, 3)
    np.testing.assert_equal(a["ep"], [60, 60, -1, 240, -1, -1])
    np.testing.assert_equal(a["status"], [1, 1, 2, 1, -1, -1])
    np.testing.assert_equal(a["amp"], [16900.0, np.nan, 13000.0, np.nan, np.nan, np.nan])
    assert a["deep"].sum() == 1


def test_block_bootstrap_absent_family_and_gain():
    blocks = np.array([0, 0, 1, 1])
    weights = np.array([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    ok = np.ones(4, bool)
    hit = np.array([True, False, False, False])
    amp = np.array([17000.0, 13000.0, 0.0, np.nan])
    result = families.bootstrap(blocks, weights, ok, hit, amp, blocks == 0)
    assert result["rate_valid"] == 2
    assert result["lift_pp"] == 25
    assert result["amplitude"] == 15000.0
    assert result["base_valid"] == 3
    result = families.bootstrap(blocks, weights, ok, hit, amp, blocks == 10)
    assert result["amplitude_valid"] == 0 and np.isnan(result["rate_lo"])


def test_alert_graph_archive_dedup(tmp_path):
    t = np.arange(16) * 60
    test = np.array([12, 13])
    data = {
        "query_i": np.array([12]),
        "indices": np.array([[[1, 2, -1], [3, 4, -1]]]),
        "distances": np.array([[[1.0, 2.0, np.inf], [0.75, 1.5, np.inf]]]),
        "family": np.array([1]),
    }
    signals = pd.DataFrame(
        {"siamese": [1, 1], "siamese_neighbors": [-1, 0], "consensus": [0, 0], "with_neighbors": [0, 0]}
    )
    counts = [{"status": np.array([1, 2])}, {"status": np.array([2, 1])}]
    labs = [pd.DataFrame({"status": np.arange(len(t)) % 2})] * 2
    loc = np.zeros(len(test), dtype=int)
    args = (signals, "siamese", test, t, loc, data, labs, counts)
    a = families._alerts(*args)
    assert len(a) == 3 and (a.distinct == 2).all()
    assert a.status.tolist() == [2, 1, 1]
    path = tmp_path / "test.html"
    families._alert_view(path, t, np.ones((len(t), 4)) * 10, a, "Mesures")
    js = path.read_text().split("const rows=", 1)[1].split(";\n", 1)[0]
    rows, d = js.split(", bars=")
    bars, aliases = d.split(", refs=")
    assert len(json.loads(rows)) == 3
    assert max(map(int, json.loads(bars))) == 13
    lookup = json.loads(aliases)
    assert set(lookup) == {"12", "-12"}
    assert lookup["12"]["ids"] == [3, 4, -1]
    assert lookup["-12"]["distance"] == [1, 2, None]
    data["indices"][0, 1, 0] = 12
    with pytest.raises(ValueError, match="historique"):
        families._alerts(*args)


@pytest.mark.parametrize("name", neural.REPS)
@torch.no_grad()
def test_frozen_neighbors_and_decision_ignore_future(name):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    x = torch.randn(40, 32, 5, 7)
    x[:, :, :, 5] = 1
    model = neural.build_model(name).eval()
    labels = np.c_[np.arange(20) % 2, (1 + np.arange(20)) % 2]
    ids = np.arange(20)
    groups = np.c_[ids, ids]

    def predict():
        z = model.encoder.encode(x).numpy().astype(float)
        votes, idx, dist, _ = neural.bank(z[:20], z[20:], groups, labels, ids)
        p = model(x[20:]).sigmoid().numpy()
        signal = neural._signal((votes + p) / 2, np.array([0.38, 0.38]))
        return votes, idx, dist, p, signal

    before = predict()
    x[30:] = torch.randn_like(x[30:]) * 10
    after = predict()
    for a, b in zip(before, after, strict=True):
        np.testing.assert_array_equal(a[:10], b[:10])
    assert np.any(after[2][10:] != before[2][10:])


@torch.no_grad()
def test_raw_future_perturbation_to_neighbor_alert(tmp_path):
    """La perturbation commence à l’ouverture suivante, tous les prix futurs changent."""
    from vol25.v2 import native

    torch.manual_seed(23)
    torch.set_num_threads(1)
    t = np.arange(5800, dtype="int64")
    px = np.round(800000 + 300 * np.sin(t / 40) + 30 * np.cos(t / 15), 2)
    frame = pd.DataFrame(
        {"time": 1672531200 + t * 60, "open": px, "high": px + 80, "low": px - 50, "close": px + 17}
    )
    changed = frame.copy()
    cut = 5039
    changed.loc[cut + 1 :, ["open", "high", "low", "close"]] += 125000
    train_i = np.arange(2200, 4300, 100)
    query_i = np.array([4679, 4799, 4904, cut, cut + 15])
    model = neural.build_model("siamese").eval()
    groups = np.column_stack([train_i, train_i])
    y = np.column_stack([train_i % 300 > 0, train_i % 400 > 0])

    def evaluate(f, path):
        native.build(f, path)
        x = neural.compress(native.Store(path, neural.SCALES).batch(np.r_[train_i, query_i]))
        z = model.encoder.encode(torch.tensor(x)).numpy().astype(float)
        probs, ids, d, _ = neural.bank(z[: len(train_i)], z[len(train_i) :], groups, y, train_i)
        signal = neural._signal(probs, np.array([0.4, 0.4]))
        return x, probs, ids, d, signal

    base = evaluate(frame, tmp_path / "base")
    perturbed = evaluate(changed, tmp_path / "perturbed")
    for a, b in zip(base, perturbed, strict=True):
        np.testing.assert_array_equal(a[:-1], b[:-1])
    assert not np.array_equal(base[0][-1], perturbed[0][-1])
    assert (base[2] < query_i[0]).all()
