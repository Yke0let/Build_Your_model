"""Revue indépendante des paquets locaux. Aucune exécution du JavaScript de production."""

import base64
import gzip
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

A = Path("artifacts/v4_motifs")
W = Path("reports/v4_motifs")
RUNS = ("main", "wide")
MINUTES = {f"M{n}": n for n in [1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30]}
MINUTES.update({f"H{n}": n * 60 for n in [1, 2, 3, 4, 6, 8, 12]})
MINUTES.update(D1=1440, W1=10080, MN=None)
LOCK = 1735689600
TEST = 1672531200


def sha(path):
    with Path(path).open("rb") as fd:
        return hashlib.file_digest(fd, "sha256").hexdigest()


def decode(bucket, key, binary=False):
    # Refuser tout script auxiliaire, attribut ou suffixe, y compris un commentaire.
    raw = (W / "assets" / bucket / (key + ".js")).read_bytes()
    start = f'put("{key}","'.encode()
    assert raw.startswith(start) and raw.endswith(b'")')
    z = gzip.decompress(base64.b64decode(raw[len(start) : -2], validate=True))
    return np.frombuffer(z, "<i4").reshape(-1, 5) if binary else json.loads(z)


def frame(payload):
    assert set(payload) == {"columns", "data"}
    return pd.DataFrame(payload["data"], columns=payload["columns"])


def compare(actual, source):
    assert set(actual) == set(source), set(actual) ^ set(source)
    assert len(actual) == len(source)
    for k in source:
        left = actual[k]
        right = source[k]
        if pd.api.types.is_numeric_dtype(right):
            x = left.to_numpy(np.float64, na_value=np.nan)
            y = right.to_numpy(np.float64, na_value=np.nan)
            if pd.api.types.is_float_dtype(right):
                np.testing.assert_allclose(x, y, rtol=1e-13, atol=1e-13, equal_nan=True, err_msg=k)
            else:
                np.testing.assert_array_equal(x, y, err_msg=k)
        else:
            assert left.fillna("").tolist() == right.fillna("").tolist(), k


def floor_clock(t, unit):
    # Dimanche 00 UTC pour la semaine du courtier. Les mois ont leur vraie longueur civile.
    if unit == "MN":
        return t.astype("datetime64[s]").astype("datetime64[M]").astype("datetime64[s]").astype("i8")
    origin = 3 * 86400 if unit == "W1" else 0
    period = MINUTES[unit] * 60
    return t - (t - origin) % period


def expected_native(t, p, seg, unit):
    if unit == "M1":
        return np.column_stack((t, p)), seg
    start = floor_clock(t - 60, unit)
    i = np.r_[0, np.flatnonzero((np.diff(start) != 0) | (np.diff(seg) != 0)) + 1]
    last = np.r_[i[1:] - 1, len(seg) - 1]
    close = t[last]
    ok = (start[i] == t[i] - 60) & (floor_clock(close, unit) == close)
    prices = np.column_stack(
        (close, p[i, 0], np.maximum.reduceat(p[:, 1], i), np.minimum.reduceat(p[:, 2], i), p[last, 3])
    )
    return prices[ok], seg[i[ok]]


def expected_partial(t, p, seg, unit, rows):
    close = t[rows]
    start = floor_clock(close, unit)
    left = np.searchsorted(t, start, side="right")
    good = (
        (start < close)
        & (t[np.minimum(left, len(t) - 1)] == start + 60)
        & (seg[np.minimum(left, len(t) - 1)] == seg[rows])
    )
    return {
        int(t[j]): [
            int(t[i] - 60),
            int(p[i, 0]),
            int(p[i : j + 1, 1].max()),
            int(p[i : j + 1, 2].min()),
            int(p[j, 3]),
        ]
        for i, j in zip(left[good], rows[good], strict=True)
    }


def check_history(run):
    root = A / run
    m = pd.read_parquet(root / "m1.parquet", columns=["t", "segment", "o", "h", "l", "c"])
    t = m.t.to_numpy()
    assert np.all((t > 1577836800) & (t < LOCK)) and np.all(np.diff(t) > 0)
    q = json.loads((A / "quarantine.json").read_text())
    for item in [*q["boundaries"], q[run]]:
        a, b = item["blocked"]
        assert not ((t >= a) & (t <= b)).any()
    p = m[["o", "h", "l", "c"]].to_numpy()
    seg = m.segment.to_numpy()
    g = pd.read_parquet(root / "grid.parquet")
    rows = g.i.to_numpy()
    np.testing.assert_array_equal(t[rows], g.t)
    np.testing.assert_array_equal(seg[rows], g.segment)
    assert (g.t % 14400 == 0).all()
    # Le tirage doit correspondre à une liste indépendante de tout prix et de toute issue.
    eligible = g.loc[(g.t >= TEST) & g.eligible, "t"].to_numpy()
    sample = np.random.default_rng(42).choice(eligible, size=96, replace=False)
    assert len(np.unique(sample)) == 96
    g = g.set_index("t")
    pages = {}
    expected_names = set()
    holes = 0
    for j, initial in enumerate(sample):
        segment = g.at[initial, "segment"]
        for step in range(7):
            key = f"b-{run}-{j}-{step}"
            expected_names.add(key + ".js")
            pack = decode("blind", key)
            end = int(initial) + step * 14400
            assert set(pack) == {"t", "bars", "forming"} and pack["t"] == end < LOCK
            assert not (set(pack["bars"]) | set(pack["forming"])) - set(MINUTES)
            if end not in g.index or g.at[end, "segment"] != segment:
                assert pack["bars"] == pack["forming"] == {}
                holes += 1
            else:
                pages[key] = pack
    assert expected_names == {p.name for p in (W / "assets/blind").glob(f"b-{run}-*.js")}
    forming = decode("prices", f"parts-{run}")
    assert {int(k) for k in forming} == set(g.index)
    assert all(not set(v) - set(MINUTES) for v in forming.values())
    n = windows = partial = 0
    for unit in MINUTES:
        truth, segment = expected_native(t, p, seg, unit)
        key = f"bar-{run}-{unit}"
        chunks = decode("prices", key)
        cursor = 0
        for j, interval in enumerate(chunks):
            got = decode("prices", key + f"-{j}", True)
            assert [got[0, 0], got[-1, 0]] == interval
            np.testing.assert_array_equal(
                truth[cursor : cursor + len(got)], got, err_msg=f"{run} {unit}"
            )
            cursor += len(got)
        assert cursor == len(truth)
        n += cursor
        parts = expected_partial(t, p, seg, unit, rows)
        assert parts == {int(k): v[unit] for k, v in forming.items() if unit in v}, unit
        for page in pages.values():
            end = page["t"]
            pos = np.searchsorted(truth[:, 0], end, side="right")
            sl = slice(max(0, pos - 200), pos)
            expected = truth[sl][segment[sl] == g.at[end, "segment"]]
            assert page["bars"].get(unit, []) == expected.tolist(), (run, end, unit)
            assert page["forming"].get(unit) == parts.get(end), (run, end, unit)
            windows += len(expected)
            partial += end in parts
    print(run, "chandeliers et paquets vérifiés", flush=True)
    return {
        "cases": len(sample),
        "packets": len(expected_names),
        "empty": holes,
        "blind_closed": windows,
        "blind_forming": partial,
        "closed": n,
        "grid": len(g),
    }


def check_labels(run):
    root = A / run
    got = frame(decode("grid", f"labels-{run}"))
    expected = pd.read_parquet(root / "grid.parquet").merge(
        pd.read_parquet(root / "events/labels.parquet"), on=["t", "i"], validate="1:m"
    )
    for name in ("events/h4_periods", "scores/v3"):
        expected = expected.merge(
            pd.read_parquet(root / f"{name}.parquet"), how="left", on=["t", "side"], validate="1:1"
        )
    expected["year"] = pd.to_datetime(expected.t, unit="s", utc=True).dt.year
    compare(got, expected)
    cover = decode("grid", "cover-" + run)
    big = frame(cover["movements"])
    legs = pd.read_parquet(root / "events/catalogue.parquet")
    legs = legs[legs.large]
    summary = pd.read_csv(root / "events/coverage.csv", dtype={"level": str})
    cols = ["movement_id", *[k for k in summary if k.startswith(("all_", "eligible_"))]]
    compare(big, legs.merge(summary[cols], on="movement_id", validate="1:1"))
    for key, src in [("windows", "windows"), ("cat", "catalogue")]:
        compare(
            frame(decode("grid", key + "-" + run)), pd.read_parquet(root / "events" / (src + ".parquet"))
        )
    return {"labels": len(got), "legs": len(big)}


def check_scores(run):
    root = A / run
    info = decode("model", "index-" + run)
    assert info["protocol"] == sha("docs/v4_motifs/GEL.sha256")
    for name, checksum in info["freeze"].items():
        assert sha(root / "scores" / name) == checksum
    methods = set(info["methods"])
    assert len(methods) == 213
    cases = 0
    columns = [
        "method",
        "t",
        "side",
        "family",
        "ref_t",
        "distance",
        "p",
        "p_ctx",
        "p_freq",
        "p_family",
        "cal_n",
        "alert",
        "alert_unique",
        "full",
        "match_t",
        "match_y",
        "opposite_t",
        "match_distance",
    ]
    source = pd.read_parquet(W / "occurrences.parquet", filters=[("run", "=", run)], columns=columns)
    assert set(source.method) == methods
    assert not source.duplicated(["method", "t", "side"]).any()
    for m, group in source.groupby("method", sort=False):
        bundle = decode("model", f"cases-{run}-{m}")
        obs = frame(bundle["observations"])
        assert "params" in bundle and all(f"{m}_y_20160_{d}" in bundle["params"] for d in [1, -1])
        compare(obs, group.drop(columns="method").sort_values(["side", "t"]))
        cases += len(obs)
    assert cases == len(source) == info["count"]
    coverage = {}
    for key, filename in [("fam", "familles"), ("val", "validation")]:
        data = pd.read_csv(W / (filename + ".csv"))
        got = frame(decode("model", key + "-" + run))
        compare(got, data[data.run == run])
        coverage[filename] = len(got)
    horizons = frame(decode("model", "hor-" + run))
    compare(
        horizons, pd.read_parquet(root / "scores/horizons.parquet", columns=horizons.columns.tolist())
    )
    return {"methods": len(methods), "cases_with_scores": cases, "horizons": len(horizons), **coverage}


def review(run):
    return {**check_history(run), **check_labels(run), **check_scores(run)}


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as pool:
        result = dict(zip(RUNS, pool.map(review, RUNS)))
    proof = decode("model", "evidence")
    for p, k in proof["sources"].items():
        assert sha(p) == k
    print(
        json.dumps(
            {"checks": result, "files": list(proof["sources"]), "review": sha(__file__)}, indent=2
        )
    )
