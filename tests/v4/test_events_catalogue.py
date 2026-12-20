import numpy as np
import pandas as pd

from vol25.v4.events_catalogue import describe, windows
from vol25.v4.events_labels import H, censor, scan
from vol25.v4.events_minute import episodes, merged_episodes


def test_transitive_periods_across_sides_and_adjacency():
    def frame(starts, ends, side):
        m = pd.DataFrame(
            {
                "fill_t": starts,
                "y_end": ends,
                "race_end": ends,
                "complete": [True, False],
                "y": [1, 1],
                "race": [1, 1],
            }
        )
        return episodes(m, side)

    z = merged_episodes(pd.concat([frame([10, 50], [30, 60], -1), frame([20, 55], [50, 65], 1)]))
    a = z[(z.target == "y") & (z.scope == "known")]
    assert a.cluster.tolist() == [10, 10, 50, 50]
    assert z[(z.target == "race") & (z.scope == "full")].cluster.tolist() == [10, 10]


def test_catalogue_resets_and_unconfirmed_legs():
    c = np.array([10000000, 11600000, 10400000, 12800000, 9930000, 12400000] * 2)
    p = np.repeat(c[:, None], 4, axis=1)
    f = pd.DataFrame(
        {
            "t": 60 + np.arange(len(p)) * 60,
            "segment": [0] * 6 + [1] * 6,
            "part": ["train"] * 6 + ["cal"] * 6,
        }
    )
    z = describe(f, p, np.array([6, 12]))
    assert len(z.groupby(["mode", "level"])) == 8
    assert not ((z.a < 6) & (z.b >= 6)).any()
    assert not z[z.amplitude == 16000].large.any()
    assert z[z.end_confirm_time < 0].shape[0] > 0
    assert (z.confirm_time > z.start_time).all()
    assert (z.loc[z.parent_id != -1, "relation"] != "racine").all()


def test_access_before_peak_and_selection_bounds():
    t = np.arange(H + 3, dtype=np.int64) * 60
    p = np.full((len(t), 4), 10000000, dtype=np.int64)
    p[9, 1] += 1600001
    stop = np.array([len(t)])
    ii = np.array([0, 8, 10])
    x = scan(t, p, stop, ii, 1)
    g = pd.DataFrame({"t": t[ii], "segment": 0, "eligible": True, "part": "train"})
    pairs = pd.DataFrame(
        {
            "start_time": [0, 0],
            "end_time": [7 * 60, 8 * 60],
            "side": 1,
            "segment": 0,
            "movement_id": [1, 2],
            "confirm_time": 240,
            "end_price": [101000, 116000.01],
        }
    )
    w = windows(g, x, pairs)
    assert w.loc[w.t == 0, "timely"].tolist() == [False, True]
    q = censor(g, x)
    sub = q[(q.scope == "grid") & (q.target == "y") & (q.minutes == H)].iloc[0]
    assert sub.full == 1 and sub.removed == 2 and sub.unresolved == 2
    assert sub.lower == 1 / 3 and sub.upper == 1
