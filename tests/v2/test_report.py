import numpy as np
import pandas as pd

from vol25.v2.directions import replay
from vol25.v2.report import overlap


def test_transitive_overlap_and_disjoint(tmp_path):
    (tmp_path / "labels").mkdir()
    # Deux grappes en hausse reliées par un succès en baisse. L'égalité des bornes ne relie pas.
    for side, rows in [
        ("up", [(60, 60, 1, 180), (60, 120, 1, 180), (300, 300, 1, 420), (-1, 360, 2, 420)]),
        ("down", [(120, 120, 1, 360), (420, 420, 1, 600)]),
    ]:
        pd.DataFrame(rows, columns=["episode", "fill_time", "status", "label_end"]).to_parquet(
            tmp_path / "labels" / f"{side}.parquet"
        )
    result = overlap(tmp_path, tmp_path)
    assert result == {"directions": 4, "disjoint": 3, "pooled": 2}
    assert pd.read_csv(tmp_path / "episodes.csv").n.sum() == 5


def test_null_reuses_cost_and_strict_latency():
    n = 64
    t = np.arange(n) * 60 + 1591228800
    p = np.repeat((90000000 + np.arange(n) * 10000)[:, None], 4, 1)
    sig = np.zeros(n, np.int8)
    assert replay(t, p, sig, np.arange(n)) == (0, 0, 0)
    sig[0] = 1
    assert replay(t, p, sig, np.arange(n)) == (6000, 62, 1)
    sig[0] = -1
    assert replay(t, p, sig, np.arange(n)) == (-6200, 62, 1)
