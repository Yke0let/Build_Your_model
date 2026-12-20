"""Parité du lecteur, absence d'issue dans les préfixes et chronologie des paquets."""

import base64
import gzip
import json

import numpy as np
import pandas as pd
import pytest

from vol25.v3 import studio as s


def data(name):
    path = s.OUT / (name + ".js")
    return json.loads(gzip.decompress(base64.b64decode(path.read_text().split('"')[3])))


def test_prefix_invariant_and_tripwire():
    frame = np.array([[100, 1, 3, 1, 2], [200, 2, 7, 1, 6], [300, 6, 8, 5, 7]])
    expected = s.prefix({"H4": frame[:2]}, 200)
    frame[2, 1:] = [30000, 40000, 20000, 30000]
    assert s.prefix({"H4": frame}, 200) == expected
    with pytest.raises(ValueError):
        s.prefix({"H4": frame}, s.LIMIT)
    with pytest.raises(AssertionError):
        assert max(s.prefix({"H4": frame}, 300)["H4"][::5]) <= 200


def test_blind_schema_erases_prices_and_action_after_t():
    d = {k: 0 for k in s.COLUMNS} | {"t": 250, "exposure": 0.25, "p": 1, "action": "SELL"}
    l = {k: 0 for k in s.PRELINE} | {"fill_time": 200, "qty": 0.25, "exit_time": 300, "net": 9999}
    before = s.prestate(d, [l], 250)
    assert s.prestate(d | {"action": "BUY"}, [l | {"exit_time": 600, "net": -999}], 250) == before
    assert "action" not in before and "net" not in before["positions"][0]
    with pytest.raises(ValueError):
        s.prestate(d, [], 250)


def test_selection_uses_clock_only():
    times = np.arange(1591243200, s.LIMIT, 14400, dtype="i8")
    a = s.calendar(times)
    assert len(np.unique(a[:, None] + 14400 * np.arange(s.STEPS))) == s.BLIND * s.STEPS
    assert not ((a >= 1703808000) & (a <= 1707091200)).any()
    np.testing.assert_array_equal(a, s.calendar(times))


@pytest.mark.skipif(not (s.STATE / "blind.json").exists(), reason="Atelier à construire")
def test_every_blind_packet():
    starts = s.read(s.STATE / "blind.json")["starts"]
    for i, start in enumerate(starts):
        for j in range(s.STEPS):
            x = data(f"w{i}_{j}")
            assert set(x) == {"state", "bars"}
            assert set(x["state"]) == set(s.COLUMNS) | {"positions"}
            assert set(x["bars"]) == set(s.ALL_SCALES)
            t = x["state"]["t"]
            assert t == start + j * s.PERIOD < s.LIMIT
            for series in x["bars"].values():
                assert len(series) % 5 == 0 and max(series[::5], default=0) <= t
            assert x["state"]["price"] == x["bars"]["M1"][-1] / 100
            for line in x["state"]["positions"]:
                assert set(line) == set(s.PRELINE)
                assert line["fill_time"] < t


@pytest.mark.skipif(not (s.OUT / "data.js").exists(), reason="Atelier à construire")
def test_display_matches_executed_books():
    m = data("data")
    z = pd.read_csv(s.C / "portefeuilles_journaliers.csv")
    for k in s.IDS:
        table = data("main-" + k)["daily"]
        rows = pd.DataFrame(table["data"], columns=table["columns"])
        expected = z[z.policy == k]
        assert len(rows) == len(expected)
        for col in ["drawdown", "net", "fees", "exposure", "end_value"]:
            np.testing.assert_allclose(rows[col], expected[col], rtol=1e-12, atol=1e-9)
        x = m["totals"]["main"][k]
        assert np.isclose(rows.net.sum(), x["net"])
        assert np.isclose(rows.drawdown.max(), x["dd"])
    all_main = pd.DataFrame(m["tables"]["contrasts"])
    daily = z[z.complete].pivot(index="day", columns="policy", values="net")
    for key, coeff in m["plan"]["primary_contrasts"].items():
        diff = sum(daily[k] * v for k, v in coeff.items())
        row = all_main.loc[
            (all_main.contrast == key) & (all_main["sample"] == "all") & (all_main.block == 56)
        ]
        assert len(row) == 1
        assert np.isclose(diff.mean(), row.effect.item(), rtol=1e-12, atol=1e-9)


@pytest.mark.skipif(not (s.OUT / "guide.js").exists(), reason="Atelier à construire")
def test_known_points_before_and_after():
    records = pd.read_parquet(s.A / "pilot/decisions.parquet")
    for x in data("guide"):
        for which in ["pointed", "closed"]:
            t = x[which]
            packet = data(f"p{t}")
            assert packet["bars"]["M1"][-5] == t
            expected = records[records.t == t].set_index("policy")
            for r in packet["decisions"]:
                assert r["t"] == t
                for k in ["action", "reason", "price", "exposure", "risk"]:
                    assert r[k] == expected.at[r["policy"], k]


@pytest.mark.skipif(not (s.STATE / "neighbors.parquet").exists(), reason="Modèles à publier")
def test_neighbor_packets():
    refs = pd.read_parquet(s.STATE / "neighbors.parquet", columns=["i", "t"])
    assert refs.t.is_unique and refs.t.max() < s.LIMIT
    pairs = set(zip(refs.i, refs.t, strict=True))
    for p in (s.A / "models").glob("202[34]-[0-9]*/neighbors.parquet"):
        neighbors = pd.read_parquet(
            p, columns=["t", "ref_i", "ref_t", "known_at", "method", "group", "side"]
        )
        assert (neighbors.ref_t < neighbors.known_at).all()
        assert (neighbors.known_at < neighbors.t).all()
        assert neighbors.t.max() < s.LIMIT
        assert not neighbors.duplicated(["t", "method", "side", "group"]).any()
        assert set(zip(neighbors.ref_i, neighbors.ref_t, strict=True)) <= pairs
        # Vérifier une partition complète réellement lue par JavaScript.
        n = int(neighbors.t.min() // 2592000)
        x = data("neighbors-" + p.parent.name + "-" + str(n))
        visible = pd.DataFrame(x["data"], columns=x["columns"])
        wanted = neighbors[neighbors.t // 2592000 == n]
        for c in neighbors.columns:
            np.testing.assert_array_equal(visible[c], wanted[c])
