"""Recette des données effectivement publiées, sans réapprentissage."""

import base64
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vol25.audit.assets import FOLDS
from vol25.audit.common import LIMIT, WEB, A, R, load
from vol25.audit.links import holm
from vol25.core import sha


def blob(name, folder="annex", dtype=None):
    s = (WEB / folder / (name + ".js")).read_bytes().split(b'"')
    assert s[1].decode() == name and len(s) == 5
    z = gzip.decompress(base64.b64decode(s[3], validate=True))
    return json.loads(z) if dtype is None else np.frombuffer(z, dtype)


@pytest.fixture(scope="module")
def meta():
    return blob("meta")


def test_contacts_and_holm():
    p = pd.Series([0.20, 0.01, None, 0.04, 0.01])
    np.testing.assert_allclose(holm(p), [0.20, 0.04, np.nan, 0.08, 0.04])
    c = pd.read_csv(A / "contrasts.csv")
    assert c.p.notna().sum() == 422 and (c.global_holm <= 0.05).sum() == 1
    np.testing.assert_allclose(c.global_holm, holm(c.p), atol=1e-12)
    hit = c.loc[c.global_holm <= 0.05].iloc[0]
    assert (hit.year, hit.seed, hit["name"], hit.block) == (2023, 137, "fixed_trailing", 56)


def test_metadata(meta):
    assert len(meta["families"]) == 160 and len(meta["legs"]) == 308 and len(meta["groups"]) == 195
    assert len(meta["alerts"]) == 3740 and len(meta["draws"]) == 8192 and len(meta["grid"]) == 96
    assert len(meta["layout"]["features"]) == 482 and len(meta["layout"]["lengths"]) == 21
    assert sum(z["holm"] is not None and z["holm"] <= 0.05 for z in meta["paired"]) == 20
    assert len(meta["review"]["stale"]) == 5934
    assert len(meta["review"]["rejections"]) == 142
    for source in meta["code"].values():
        p = Path(source["path"])
        assert source["sha"] == sha(p) and source["lines"] == p.read_text().splitlines()
        for first, last in source["fn"].values():
            assert 1 <= first <= last <= len(source["lines"])
    assert meta["protocol"] == sha(Path("docs/audit_attribution/PROTOCOLE.md"))


def test_bars(meta):
    for unit in meta["layout"]["lengths"]:
        b = blob("bar-" + unit, "data", "<i4").reshape(-1, 5)
        assert (np.diff(b[:, 0]) > 0).all() and b[-1, 0] < LIMIT
        assert np.all(b[:, 2] >= np.maximum(b[:, 1], b[:, 4]))
        assert np.all(b[:, 3] <= np.minimum(b[:, 1], b[:, 4]))
        if unit == "M1":
            assert len(b) == 2406903 and (np.diff(b[:, 0]) > 60).any()


@pytest.mark.parametrize("key", FOLDS)
def test_published_ledger(meta, key):
    f = meta["folds"][key]
    df = pd.DataFrame(blob("trades-" + key))
    tr = pd.read_parquet(Path(f["port"]) / "trades.parquet")
    assert (df.id == [key + "-" + str(i) for i in range(len(tr))]).all()
    np.testing.assert_array_equal(
        df[["name", "side", "decision", "decision_time", "fill_time", "exit_time", "reason"]],
        tr[["name", "side", "decision", "decision_time", "fill_time", "exit_time", "reason"]],
    )
    assert (df.exit_time < LIMIT).all()
    np.testing.assert_allclose(
        df[["net", "gross", "mfe", "mae"]], tr[["net", "gross", "mfe", "mae"]], atol=1e-8, rtol=0
    )
    sig = blob("signals-" + key, "data", "i1").reshape(-1, f["n"])
    assert sig.shape[0] == 105
    t = pd.read_parquet(Path(f["base"]) / "decisions.parquet")
    joint = t[t.decision_time.isin(row["decision_time"] for row in f["joint"])]
    for field in ["decision_time", "signal", "down", "up"]:
        np.testing.assert_array_equal(joint[field].to_numpy(), [z[field] for z in f["joint"]])
    for j, name in enumerate(f["signals"]):
        part = df[df.name == name]
        np.testing.assert_array_equal(sig[j, part.decision], part.side)
        if name.startswith("entry_"):
            lag = blob("origin-" + key + "-" + name, "data", "<i2")
            nz = np.flatnonzero(sig[j])
            assert np.array_equal(np.flatnonzero(lag), nz)
            assert (lag[nz] > 0).all() and (lag <= 4320).all()
            np.testing.assert_array_equal(sig[j, nz], t.signal.to_numpy()[nz - lag[nz]])
            np.testing.assert_array_equal(
                t.decision_time.to_numpy()[part.decision - lag[part.decision]], part.trigger_time
            )


@pytest.mark.parametrize("key", FOLDS)
def test_blocks(meta, key):
    f = meta["folds"][key]
    for i in [0, 4095, 4096, f["n"] - 1]:
        k = i // 4096
        n = min(4096, f["n"] - k * 4096)
        assert blob(f"features-{f['year']}-{k}", "data", "<f4").size == 482 * n
        assert blob(f"raw-{key}-{k}", "data", "<f8").size == 62 * n
        for d in ["down", "up"]:
            z = blob(f"aux-{key}-{d}-{k}", "data", "<f4").reshape(n, 139)
            curves = z[:, 48:111].reshape(n, 3, 7, 3)
            supported = np.isfinite(curves).all(axis=-1)
            assert supported[:, 0].all()
            assert (supported | np.isnan(curves).all(axis=-1)).all()
            assert not (supported[:, :, 1:] & ~supported[:, :, :-1]).any()
            np.testing.assert_allclose(curves[supported].sum(axis=-1), 1, atol=2e-6)
            for j, method in enumerate(["hazard", "knn", "kit_pair"]):
                file = R / "tab" / key.replace("-", "/") / "extras" / d / (method + "_incidence.npy")
                archived = np.load(file, mmap_mode="r")[-f["n"] :]
                np.testing.assert_array_equal(curves[:, j], archived[k * 4096 : k * 4096 + n])
    for side in ["up", "down"]:
        edge = blob(f"edge-{f['year']}-{side}", "links", "<i4").reshape(-1, 3)
        row = next(
            x
            for x in meta["perf"]
            if x["method"] == "consensus"
            and x["side"] == side
            and x["year"] == f["year"]
            and x["seed"] == f["seed"]
        )
        assert (edge[:, 1] == 1).sum() == row["positives"]
        assert np.isin(edge[:, 1], [0, 1, 2]).sum() == row["resolved"]
    for method in f["metrics"]:
        bank = blob(f"bank-{key}-{method}", "data", "<f4").reshape(-1, 30)
        assert (np.diff(bank[:, 0]) > 0).all() and bank[:, 2:16].max() < f["start"]
    assert (R / "portfolio" / str(f["year"]) / str(f["seed"])).is_dir()


def test_browser_and_exports():
    qa = load(A / "checks/qa.json")
    assert {x["profile"] for x in qa} == {"bureau", "mobile"}
    for row in qa:
        assert not row["errors"] and not row["external"] and len(row["tests"]) >= 10
        assert (A / "checks" / row["trace"]).stat().st_size > 0
    for tag in ["gain", "perte", "abstention", "lacune", "origine"]:
        x = load(A / "checks" / f"mutation-{tag}.json")
        assert x["before"] == x["after"] and len(x["after"]) == 9 and x["futureMinutes"] > 0
    assert len(list((WEB / "lots").glob("lot-*.json"))) == 322
    assert load(A / "review/reader.json")["changed"] == 0
