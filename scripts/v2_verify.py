"""Après les deux reprises, rapprocher sorties et sources sans exécuter les modèles."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from vol25.core import RESERVED, save, sha
from vol25.v2.passage import plan
from vol25.v2.runner import manifest

BASE = Path("artifacts/v2_16000")


def check_profile(profile):
    root = BASE / profile
    cfg = plan()[profile]
    journal = [json.loads(s) for s in (root / "journal.jsonl").read_text().splitlines()]
    last = [r for r in journal if "resume" in r.get("argv", [])][-1]
    rows = [r for r in journal if r["session"] == last["session"]]
    cached = [r["stage"] for r in rows if r["event"] == "cached"]
    markers = sorted((root / ".checkpoints").glob("*.json"))
    if not rows[-1].get("success") or sorted(cached) != [f.stem for f in markers]:
        raise ValueError(f"Reprise intégrale sans recalcul non attestée pour {profile}")
    for marker in markers:
        rec = json.loads(marker.read_text())
        for fn, d in rec["key"]["inputs"].items():
            if fn.endswith((".py", ".html", ".json", ".lock", ".md")) and sha(Path(fn)) != d:
                raise ValueError(f"Entrée modifiée {fn}")
    seal = json.loads((root / "prospective.json").read_text())
    assert not seal["consumed"]
    ref = json.loads(Path(seal["manifest"]).read_text())
    assert not ref["consumed"] and ref["decision_changes"] == 0
    assert manifest(ref["sha256"]) == ref["sha256"]
    data = pd.read_parquet(root / "bars.parquet", columns=["time"])
    assert data.time.max() < RESERVED
    assert data.time.is_monotonic_increasing and data.time.is_unique
    measures = pd.read_csv(root / "evaluation/incidence.csv")
    assert (
        (measures.target + measures.adverse + measures.censored + measures.expired + measures.ambiguous)
        == measures.entries
    ).all()
    assert ((measures.unavailable + measures.entries) == measures.candidates).all()
    a = measures[measures.supported]
    np.testing.assert_allclose(a.aj_low + a.aj_stop_high + a.survival, 1)
    p = measures.query("year=='all' and horizon==20160")
    reports = Path("reports/v2_16000") / profile
    e = pd.read_csv(reports / "episodes.csv")
    assert p.episodes.sum() == len(e)
    np.testing.assert_array_equal(p.sort_values("side").target, e.groupby("side").n.sum())
    assert (reports / "index.html").stat().st_size > 10000
    cls = pd.read_csv(root / "evaluation/classification.csv")
    eco = pd.read_csv(root / "portfolio/results.csv")
    costs = pd.read_csv(root / "portfolio/costs.csv")
    np.testing.assert_allclose(eco.net, eco.gross - eco.trades * plan()["cost"], atol=1e-6)
    assert sorted(costs.cost.unique()) == plan()["costs"]
    assert eco.random_exposure_delta.eq(0).all()
    np.testing.assert_allclose(eco.net_per_day * eco.days, eco.net, atol=1e-6)
    rows = []
    for year in cfg["folds"]:
        fold = json.loads((root / "splits" / f"{year}.json").read_text())
        for name in ("train", "valid", "cal"):
            part = fold[name]
            assert part["latest_resolution"] < part["cutoff"]
            assert part["end"] + plan()["embargo_minutes"] * 60 < part["cutoff"]
        for seed in cfg["seeds"]:
            loc = Path(str(year)) / str(seed)
            dec = pd.read_parquet(root / "scores" / loc / "decisions.parquet")
            assert (
                len(dec) == fold["test"]["n"]
                and dec.decision_time.max() < fold["test"]["cutoff"] <= RESERVED
            )
            assert dec.available_at.le(dec.decision_time).all()
            tr = pd.read_parquet(root / "portfolio" / loc / "trades.parquet")
            assert tr.exit_time.max() <= fold["test"]["cutoff"]
            assert tr.first_target.le(tr.exit_time).all()
            assert tr.fill_time.eq(tr.decision_time + 60).all()
            assert (tr.groupby("name").fill_time.shift(-1).fillna(RESERVED) >= tr.exit_time).all()
            sub = eco.query("year==@year and seed==@seed")
            assert sub.trades.sum() == len(tr)
            for side in ("up", "down"):
                inc = measures[
                    (measures.year == str(year)) & (measures.side == side) & (measures.horizon == 20160)
                ].iloc[0]
                scores = cls.query("year==@year and seed==@seed and side==@side")
                assert len(scores) > 0 and scores.episodes.eq(inc.episodes).all()
                assert scores.decisions.eq(len(dec)).all()
                assert scores.resolved.eq(inc.target + inc.expired + inc.adverse).all()
            focus = tr.loc[tr.name.eq("consensus")]
            rows.append(
                {
                    "year": year,
                    "seed": seed,
                    "decisions": len(dec),
                    "trades_all": len(tr),
                    "scenarios": len(sub),
                    "entries": len(focus),
                    "crossed": focus.first_target.ge(0).sum(),
                    "realized_net": focus.net.gt(16000).sum(),
                    "net": focus.net.sum(),
                }
            )
    tests = pd.read_csv(root / "evaluation/paired.csv")
    selected = tests[tests.holm.le(0.05)].merge(eco, on=["year", "seed", "name"])
    return {
        "profile": profile,
        "resume": last["session"],
        "cached": cached,
        "M1": len(data),
        "sides": len(e),
        "clusters": e.cluster.nunique(),
        "disjoint": len(pd.read_csv(reports / "disjoint.csv")),
        "trials": rows,
        "holm_tests": tests.holm.notna().sum(),
        "holm_significant": len(selected),
        "positive_and_significant": selected.net.gt(0).sum(),
        "sealed": seal["id"],
    }


def main():
    n = 0
    for f in (BASE / "avant.sha256", Path("docs/v2_16000/protocole.sha256")):
        for line in f.read_text().splitlines():
            digest, filename = line.split("  ", 1)
            if sha(Path(filename)) != digest:
                raise ValueError(f"Empreinte différente pour {filename}")
            n += 1
    report = {
        "original_and_protocol": n,
        "profiles": [check_profile(profile) for profile in ("smoke", "research")],
    }
    out = BASE / "controle/final.json"
    save(out, report)
    print(out.read_text())


if __name__ == "__main__":
    main()
