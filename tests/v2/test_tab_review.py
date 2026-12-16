"""Contrôles des archives consultables hors ligne, sur données synthétiques."""

import json

import numpy as np
import pandas as pd
import pytest

from vol25.core import RESERVED
from vol25.v2 import tab_review as review


def test_windows_intraday_stop_at_gap_and_unchanged_future():
    t = (np.arange(90) + 1) * 60
    t[42:] += 60
    x = np.arange(360, dtype=float).reshape(-1, 4) / 100
    points = np.array([35, 35, 46])
    before = review.windows(t, x, points)
    bars = json.loads(before)
    assert list(map(int, bars)) == [*range(6, 36), *range(42, 47)]
    assert bars["46"] == [int(t[46]), 184, 185, 186, 187]
    x[47:] += 1e6
    assert review.windows(t, x, points) == before
    with pytest.raises(ValueError):
        review.windows(t + RESERVED, x, points)
    with pytest.raises(ValueError):
        review.windows(t, x, np.array([-1]))


def test_source_union_and_direction():
    signals = pd.DataFrame(
        {"knn": [1, -1, 0, 1, 0], "consensus": [1, 0, -1, -1, 0], "with_neighbors": [0, -1, -1, 1, 0]}
    )
    rows, src = review.sources(signals, "knn", -1)
    np.testing.assert_array_equal(rows, [1, 2, 3])
    np.testing.assert_array_equal(
        src, ["knn + with_neighbors", "consensus + with_neighbors", "consensus"]
    )
    rows, src = review.sources(signals, "knn", 1)
    np.testing.assert_array_equal(rows, [0, 3])
    np.testing.assert_array_equal(src, ["knn + consensus", "knn + with_neighbors"])
    assert not len(review.sources(signals * 0, "knn", 1)[0])


def test_alerts_serialization_status_and_rejection(tmp_path):
    t = 60 * np.arange(1, 51)
    f = pd.DataFrame(
        {
            "decision_time": t,
            "episode28": np.arange(50),
            "duration28": np.where(t == 60, 20160, 400),
            "label_end": t + 120,
            "status": np.where(t == 60, 1, 2),
        }
    )
    test, pos = np.array([46, 47, 48, 49]), np.arange(1, 5)
    signals = pd.DataFrame(
        {"knn": [-1, 0, -1, 0], "consensus": [0, 0, -1, 0], "with_neighbors": [0, 0, 0, 0]}
    )
    x = np.arange(200, dtype=float).reshape(-1, 4)
    ids = np.tile([0, 2, 4], (5, 1))
    np.save(tmp_path / "knn_indices.npy", ids)
    np.save(tmp_path / "knn_distances.npy", np.tile([0.3, 0.5, 0.75], (5, 1)))
    inc = np.full((5, 7, 3), 1 / 3)
    inc[3, 5] = np.nan
    np.save(tmp_path / "knn_incidence.npy", inc)
    (tmp_path / "probabilities").mkdir()
    np.save(tmp_path / "probabilities" / "knn.npy", np.full((4, 2), 0.32))

    def consult():
        return review.consultations(tmp_path, tmp_path, test, pos, signals, f, 0, "knn", 3000)

    frame = consult()
    np.testing.assert_array_equal(frame.status, [2, -1])
    np.testing.assert_array_equal(frame.groups, [3, 3])
    np.testing.assert_array_equal(frame.at_risk, [1, 1])
    np.testing.assert_array_equal(frame.supported, [True, False])
    np.testing.assert_array_equal(frame.outcomes.iloc[0], [1, 2, 2])
    dest = tmp_path / "view.html"
    review.page(dest, "Essai", frame, t, x, False)
    page = dest.read_text()
    assert "calibration indisponible" in page
    data = page.split("const bars=", 1)[1].split(";</script>", 1)[0]
    a, b = data.split(", rows=", 1)
    bars = json.loads(a)
    rows = json.loads(b)
    assert len(rows) == 2 and rows[1][4] is None
    for row in rows:
        i, _, _, _, _, _, refs, dist, states = row
        assert refs == [0, 2, 4] and dist == [0.3, 0.5, 0.75] and states == [1, 2, 2]
        for j in [i, *refs]:
            assert isinstance(bars[str(j)], list)
            assert bars[str(j)][0] == t[j]
    review.page(dest, "Essai", frame.iloc[0:0], t, x, False)
    assert "Aucune consultation" in dest.read_text()
    f.loc[0, "episode28"] = f.episode28.iloc[2]
    with pytest.raises(ValueError, match="répété"):
        consult()
    ids[1, 0] = 46
    np.save(tmp_path / "knn_indices.npy", ids)
    with pytest.raises(ValueError, match="inadmissible"):
        consult()


def test_common_scores_exclude_unresolved_and_prior(tmp_path):
    extra = tmp_path / "extras" / "down"
    extra.mkdir(parents=True)
    p = np.full((6, 2), 0.3)
    for name in ("frequency", "logit", "lightgbm"):
        np.save(tmp_path / (name + ".npy"), p)
    for i, name in enumerate(("hazard", "knn", "kit_pair")):
        inc = np.full((6, 7, 3), 0.3)
        inc[i, 5] = np.nan
        np.save(extra / (name + "_incidence.npy"), inc)
    results = review.compare(tmp_path, np.arange(6), 0, np.array([0, 1, 2, 1, -1, 3]))
    assert len(results) == 6
    for row in results:
        assert row["resolved"] == 4 and row["common_n"] == 1
        assert row["common_brier"] == pytest.approx(0.49)


def test_unknown_profile_rejected():
    with pytest.raises(ValueError, match="Profil"):
        review.run("other")
