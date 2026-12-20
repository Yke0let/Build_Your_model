"""Tests des paquets autonomes et du rapport de consultation."""

import base64
import gzip
import json

import numpy as np
import pandas as pd
import pytest

from vol25.v4.atlas_data import N_BLIND, OUT, STEPS, blind_path, calendar, pack
from vol25.v4.paths import RUNS, A, W, read, sha


def packet(group, key):
    s = (OUT / group / (key + ".js")).read_text()
    assert s.startswith("put(") and s.endswith(")")
    k, b64 = json.loads("[" + s[4:-1] + "]")
    assert key == k
    return json.loads(gzip.decompress(base64.b64decode(b64)))


def test_no_labels_in_selection():
    n = 1000
    a = pd.DataFrame(
        {
            "part": ["train"] * 20 + ["test"] * (n - 20),
            "eligible": np.arange(n) % 2 == 0,
            "t": np.arange(n) * 14400,
            "y": np.arange(n) % 3,
        }
    )
    before = calendar(a)
    np.testing.assert_array_equal(before, calendar(a.drop(columns="y")))
    np.testing.assert_array_equal(before, calendar(a.assign(y=42)))
    assert len(set(before)) == N_BLIND
    assert (before >= 20 * 14400).all() and (before % (2 * 14400) == 0).all()


def test_no_gap_jump():
    g = pd.DataFrame({"t": [0, 14400, 28800, 43200], "segment": [0, 0, 1, 1]}).set_index("t")
    cells = list(blind_path(g, 0))
    assert len(cells) == STEPS + 1
    assert cells[1][1] is not None
    assert all(r is None for _, r in cells[2:])


def test_reject_nonlocal_name():
    with pytest.raises(ValueError):
        pack("blind", "../autre", {})


@pytest.mark.parametrize("run", RUNS)
def test_blind_packets(run):
    if not (OUT / "blind").exists():
        pytest.skip("publication requise")
    for n in (0, N_BLIND // 2, N_BLIND - 1):
        for step in range(STEPS + 1):
            z = packet("blind", f"b-{run}-{n}-{step}")
            assert sorted(z) == ["bars", "forming", "t"]
            for b in z["bars"].values():
                assert 0 < len(b) <= 200 and all(v[0] <= z["t"] for v in b)
            assert all(a[0] < z["t"] for a in z["forming"].values())


@pytest.mark.parametrize("run", RUNS)
def test_pilot_fidelity(run):
    if not (OUT / "model").exists():
        pytest.skip("publication requise")
    q = packet("model", "cases-" + run + "-pilot")["observations"]
    result = pd.DataFrame(q["data"], columns=q["columns"])
    expected = pd.read_parquet(
        A / run / "scores/predictions.parquet",
        filters=[("method", "=", "pilot")],
        columns=["t", "side", "family", "p", "p_ctx"],
    ).sort_values(["side", "t"])
    assert not result.duplicated(["t", "side"]).any()
    for col in expected:
        np.testing.assert_allclose(result[col], expected[col], equal_nan=True, atol=1e-14)


def test_files_and_provenance():
    if not (A / "atlas/publication.json").exists():
        pytest.skip("publication requise")
    q = read(A / "atlas/publication.json")
    assert packet("model", "evidence") == q
    for name, value in q["sources"].items():
        assert sha(W / name.split("/")[-1]) == value
    assert "<script src=" not in (W / "aveugle.html").read_text()
