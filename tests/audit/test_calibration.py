"""Garde-fous de l'audit de calibration et des contrastes économiques archivés."""

import numpy as np
import pandas as pd
import pytest

from vol25.audit.calibration import DEST, frozen, resolve, sampled, summarize
from vol25.audit.calibration_holm import adjust, block_test, comparisons


def test_resolution_at_cut_and_after_gap():
    # Les premier et dernier contacts sont connus. Le deuxième dépasse la coupure,
    # le troisième suit un trou et le quatrième ne dispose d'aucune ouverture.
    df = pd.DataFrame(
        {
            "fill_time": [600, 600, 600, -1, 600],
            "observed": [8, 8, 1, 0, 8],
            "first_target": np.array([2, 3, 0, 0, 1], dtype=np.int32),
            "first_adverse": [0, 0, 0, 0, 1],
            "priority": [0, 0, 0, 0, 0],
        }
    )
    fill, end, y = resolve(df, np.arange(5), 720, 8)
    assert y.tolist() == [1, -1, -1, -1, 3]
    assert end.tolist() == [720, 720, 660, -1, 660]
    assert fill.tolist() == [600, 600, 600, -1, 600]
    valid, keep = sampled(np.arange(5), y)
    assert valid.tolist() == keep.tolist() == [0]


def test_filter_precedes_stride():
    statuses = np.r_[3, -1, 0, np.full(59, 2), -1, 1, 1]
    valid, keep = sampled(np.arange(len(statuses)), statuses)
    assert keep.tolist() == [2, 63] and len(valid) == 62


def test_minute_overlap_and_bounds():
    t = np.array([60, 120, 240, 300, 360, 420])
    a = t + 60
    # Les deux premières fenêtres se recouvrent. La troisième est contiguë.
    b = np.array([240, 300, 360, 480, 540, 600])
    status = np.array([1, 1, 1, 2, -1, 3])
    row, episodes, ep = summarize({}, t, np.arange(len(t)), t, t, a, b, status)
    assert ep.tolist() == [120, 120, 300, -1, -1, -1]
    assert row["rate"] == 0.75 and row["min_rate"] == 0.5 and row["max_rate"] == 5 / 6
    assert row["peak"] == 2 and row["windows"] == 3 and len(episodes) == 2
    assert row["largest"] == 2 and row["censored"] == 1 and row["ambiguous"] == 1


def test_frozen_switches():
    raw = np.array([0.0, 0.25, 1.0])
    np.testing.assert_array_equal(frozen(raw, None), raw)
    np.testing.assert_array_equal(frozen(raw, {"fallback": "unique"}), raw)
    np.testing.assert_allclose(frozen(raw, {"intercept": 0.0, "slope": -1.0}), [1 - 1e-6, 0.75, 1e-6])
    with pytest.raises(ValueError):
        frozen(np.array([np.nan]), None)


def test_holm_family_and_null():
    p = pd.Series([0.3, 0.02, 0.01, np.nan, 0.02])
    np.testing.assert_allclose(adjust(p), [0.3, 0.06, 0.04, np.nan, 0.06], equal_nan=True)
    assert list(comparisons("fixed_ppo")) == ["random", "fixed_hold"]
    assert list(comparisons("portfolio_selected")) == ["random"]
    assert list(comparisons("with_neighbors")) == ["random", "consensus"]
    starts = np.array([[0, 1, 2], [4, 4, 4], [2, 1, 0]])
    assert np.isnan(block_test(np.zeros(5), 2, starts)["p"])
    x = np.array([1.0, -5.0, 4.0, 8.0, 1.0])
    z = np.array([x[((row[:, None] + np.arange(2)) % 5).flatten()[:5]].mean() for row in starts])
    result = block_test(x, 2, starts)
    np.testing.assert_allclose([result["lo"], result["hi"]], np.quantile(z, [0.025, 0.975]))
    assert result["p"] == (1 + np.sum(z - x.mean() >= x.mean())) / 4


@pytest.mark.skipif(
    not (DEST / "holm.csv").exists(), reason="Exécuter le calcul local pour la recette sur archives"
)
def test_archive_totals():
    s = pd.read_csv(DEST / "stages.csv")
    kept = s[(s.stage == "keep") & (s.side == "down")]
    assert kept[["positives", "n", "groups"]].values.tolist() == [[1, 573, 1], [284, 534, 3]]
    assert s.censored.eq(s.censored_gap + s.censored_cut).all()
    k = pd.read_csv(DEST / "keep.csv")
    assert len(k) == 2253 and not k.duplicated(["year", "side", "i"]).any()
    h = pd.read_csv(DEST / "holm.csv")
    assert (len(h), h.p.count(), int(h.significant.sum())) == (1016, 978, 20)
    assert h.loc[h.significant.eq(1), "net_day"].lt(0).all()
