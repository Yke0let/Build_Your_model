"""Contrôles de livraison sans évaluer une nouvelle hypothèse."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .paths import CAL, KIT, RESERVED, RUNS, TEST, V3, A, D, W, ensure, load, read, save, sha
from .source import admissible, cuts

CHECK = A / "checks"
CODE = Path("src/vol25/v4")


def digests(paths):
    items = sorted(set(map(Path, paths)))
    if any(p.is_symlink() or not p.resolve().is_relative_to(Path.cwd()) for p in items):
        raise ValueError("Chemin extérieur ou lien")
    with ThreadPoolExecutor(12) as threads:
        return dict(zip(map(str, items), threads.map(sha, items)))


def compare(expected):
    current = digests(expected.keys())
    invalid = [k for k in expected if expected[k] != current[k]]
    if invalid:
        raise ValueError("Différence d’intégrité " + str(invalid[:5]))
    return len(expected)


def preserved():
    rel = read(V3 / "checks/release.json")
    assert all(
        p.startswith(
            (
                "artifacts/v3_vol25/",
                "reports/v3_vol25/",
                "docs/v3_vol25/",
                "scripts/v3/",
                "tests/v3/",
                "src/vol25/v3/",
            )
        )
        for p in rel
    )
    old = compare(rel)
    kit = compare(
        {
            str(KIT / f): h
            for h, f in [line.split("  ", 1) for line in load(KIT / "SHA256SUMS").splitlines()]
        }
    )
    refs = pd.read_csv(A / "reuse.csv")
    reused = compare(dict(zip(refs.source, refs.sha256)))
    result = {"v3": old, "kit": kit, "inventoried": reused}
    save(CHECK / "prior.json", result)
    return result


def scientific():
    ensure()
    counts = {}
    summary = read(A / "stats/summary.json")
    validation = pd.read_csv(W / "validation.csv")
    family = pd.read_csv(W / "familles.csv")
    assert validation.primary.sum() == 1
    nr = pq.ParquetFile(W / "occurrences.parquet").metadata.num_rows
    assert nr == summary["occurrences"] == family.total.sum()
    for r in RUNS:
        root = A / r
        g = pd.read_parquet(root / "grid.parquet")
        m = pd.read_parquet(root / "m1.parquet", columns=["t", "segment"])
        t = m.t.to_numpy()
        assert admissible(t, cuts(r)).all()
        assert np.array_equal(t[g.i], g.t)
        assert np.array_equal((np.diff(t) != 60), (np.diff(m.segment) != 0))
        reports = read(root / "scores/frozen.json")
        compare({str(root / "scores" / k): v for k, v in reports.items()})
        pf = root / "scores/predictions.parquet"
        names = pq.read_schema(pf).names
        assert not set(names) & {
            "y",
            "race",
            "complete",
            "hit",
            "bad",
            "fill_t",
            "mfe",
            "mae",
            "observed",
            "entry",
            "phase",
        }
        pred = pd.read_parquet(pf, columns=["t", "side", "method", "p", "eligible", "ref_t", "family"])
        assert pred.t.min() > TEST and pred.ref_t.max() < CAL and pred.t.max() < RESERVED
        assert pred.p.notna().equals(pred.eligible) and pred.loc[pred.eligible, "p"].between(0, 1).all()
        assert not pred.duplicated(["method", "t", "side"]).any()
        n_test = (g.part == "test").sum()
        assert (pred.groupby(["method", "side"]).size() == n_test).all()
        assert (
            set(pred.method)
            == set(validation.loc[validation.run == r, "method"])
            == set(family.loc[family.run == r, "method"])
        )
        scores = pd.read_parquet(root / "evaluation.parquet", filters=[("method", "=", "pilot")])
        valid = scores.loc[scores.eligible & scores.complete]
        assert (valid.groupby("t").size() == 2).all()
        bydate = ((valid.y - valid.p) ** 2 - (valid.y - valid.p_ctx) ** 2).groupby(valid.t).mean()
        delta = bydate.groupby(bydate.index // 86400).mean().mean()
        audit = read(A / "stats/reproduction.json")[r]["contrast"]
        assert abs(delta - audit["effect"]) < 1e-12
        assert not read(root / "events/parity.json")["discrepancies"]
        counts[r] = {
            "h4": len(g),
            "predictions": len(pred),
            "methods": pred.method.nunique(),
            "pairs": len(bydate),
            "delta": delta,
            "episodes": valid[valid.y == 1].y_full_cluster.nunique(),
        }
    save(CHECK / "numeric.json", counts)
    return counts


def tests():
    log = A / "logs/pytest.log"
    with log.open("w") as f:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-o",
                "cache_dir=" + str(A / "cache/pytest"),
                "tests/v4",
            ],
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )
    passed = load(log).strip().splitlines()[-1]
    print(passed, flush=True)
    save(
        CHECK / "tests.json",
        {"summary": passed, "inputs": digests(sorted(Path("tests/v4").glob("*.py")))},
    )


def manifest():
    files = []
    for base in [D, W, CODE, Path("tests/v4"), Path("scripts/v4")]:
        files.extend(p for p in base.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    for r in RUNS:
        for p in (A / r).rglob("*"):
            if (
                p.is_file()
                and p.suffix in (".json", ".pt", ".parquet", ".npz", ".npy", ".csv")
                and not (
                    ".checkpoints" in p.parts or p.name == "allocation.json" or "resources" in p.parts
                )
            ):
                files.append(p)
    files.extend(
        [
            A / k
            for k in [
                "quarantine.json",
                "reuse.csv",
                "inventory.json",
                "pilot/validation.json",
                "stats/summary.json",
                "stats/reproduction.json",
                "checks/numeric.json",
                "atlas/publication.json",
            ]
        ]
    )
    for r in RUNS:
        files.extend(p for p in (A / "pilot" / r).iterdir() if p.is_file())
    files.extend(
        [
            A / "atlas/browser.json",
            A / "checks/temporal.json",
            A / "checks/delay.csv",
            A / "synthetic/controls.json",
            A / "checks/prior.json",
            A / "gel_utc.txt",
        ]
    )
    return digests(files)


def main():
    preserved()
    print(scientific(), flush=True)
    compare(read(A / "atlas/publication.json")["sources"])
    for p in [
        D / "COUVERTURE.csv",
        D / "REPRISE.md",
        W / "RETOUR_CHAT.md",
        W / "AUDIT.md",
        W / "index.html",
        W / "aveugle.html",
        *[D / f"REVUE_{n}.md" for n in range(1, 7)],
    ]:
        if not p.stat().st_size:
            raise ValueError(str(p))
    assert read(A / "atlas/browser.json")["passed"]
    import re

    for doc in list(W.glob("*.md")) + [D / "REPRISE.md"]:
        for ref in re.findall(r"\]\(([^)]+)\)", load(doc)):
            dest = (doc.parent / ref.split("#")[0]).resolve()
            assert dest.is_relative_to(Path.cwd()) and dest.is_file(), ref
    tests()
    record = manifest()
    name = CHECK / "release.json"
    if name.exists():
        old = read(name)
        if old != record:
            # Conserver les manifestes antérieurs et refuser une modification inexpliquée.
            save(CHECK / "candidate.json", record)
            raise RuntimeError(
                "Différences de livraison à examiner "
                + str([k for k in set(old) | set(record) if old.get(k) != record.get(k)][:8])
            )
    else:
        save(name, record)
    print(len(record), "empreintes validées", flush=True)


if __name__ == "__main__":
    main()
