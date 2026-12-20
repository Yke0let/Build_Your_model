"""Assembler les vues locales à partir des traces auditées et de la configuration réellement utilisée."""

import ast
import base64
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from vol25.core import atomic, sha

from .assets import FOLDS
from .common import ROOT, WEB, A, R, load, read

UI = Path(__file__).with_name("web")


def records(x):
    return json.loads(x.to_json(orient="records", double_precision=15))


def csv(p):
    return records(pd.read_csv(p)) if p.exists() else []


def package(name, value, folder=WEB / "annex"):
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    payload = base64.b64encode(gzip.compress(encoded, compresslevel=4, mtime=0))
    atomic(
        folder / (name + ".js"),
        lambda p: p.write_bytes(b'put("' + name.encode() + b'","' + payload + b'");'),
    )


def extract():
    found = {}
    for mod in [
        "data",
        "rules",
        "v2/native",
        "v2/scoring",
        "v2/tab",
        "v2/neural",
        "v2/tab_risk",
        "v2/barriers",
        "v2/portfolio_engine",
        "v2/portfolio_rl",
        "v2/portfolio",
        "v2/analysis",
        "v2/pivots",
        "v2/reference",
        "v2/splits",
        "v2/portfolio_irl",
        "models",
        "discovery_models",
        "v2/prospective",
        "audit/triggers",
        "audit/accounts",
        "audit/factors",
        "audit/calibration",
        "audit/review",
        "audit/links",
    ]:
        path = Path("src/vol25") / (mod + ".py")
        if not path.is_file():
            continue
        source = read(path)
        functions = {}
        for fn in ast.walk(ast.parse(source)):
            if isinstance(fn, (ast.FunctionDef, ast.ClassDef)):
                functions.setdefault(fn.name, [fn.lineno, fn.end_lineno])
        found[path.stem] = {
            "path": str(path),
            "sha": sha(path),
            "lines": source.splitlines(),
            "fn": functions,
        }
    return found


def datasets():
    M = {
        "layout": load(A / "assets/layout.json"),
        "code": extract(),
        "folds": {},
        "version": "V2.2 · r1",
        "protocol": sha(Path("docs/audit_attribution/PROTOCOLE.md")),
    }
    data = load(A / "checks/archives.json")
    M["hashes"] = {
        p: v
        for p, v in data.items()
        if p.startswith(str(R))
        and (
            "/weights" in p
            or p.endswith(
                (
                    ".joblib",
                    ".zip",
                    "exit_policy.npz",
                    "bars.parquet",
                    "trades.parquet",
                    "decisions.parquet",
                    "signals.parquet",
                    "/descriptors.npy",
                )
            )
        )
    }
    M["feed"] = load(R / "audit/audit.json")["scales"]["M1"]
    M["times"] = load(R / "native/coverage.json")["scales"]
    for name, file in {
        "eco": "portfolio/results",
        "perf": "evaluation/classification",
        "paired": "evaluation/paired",
        "inc": "evaluation/incidence",
        "calibration": "evaluation/calibration",
        "curves": "evaluation/pr",
        "drift": "evaluation/drift",
        "delays": "catalogue/delays",
        "families": "families/families",
        "stability": "families/stability",
    }.items():
        M[name] = csv(R / (file + ".csv"))
    for name, file in {
        "triggers": "triggers/summary",
        "alerts": "triggers/alerts",
        "annual": "triggers/annual_alerts",
        "counts": "triggers/episodes",
        "analogues": "triggers/analogues",
        "legacy": "factors/legacy",
        "grid": "factors/grid",
        "draws": "factors/draws",
        "redundancy": "factors/redundancy",
        "contrasts": "contrasts",
        "books": "accounts/summary",
        "episodes": "triggers/by_episode",
        "oldAlerts": "triggers/legacy",
        "cells": "factors/factor_draws",
        "positive": "factors/positives",
        "seeds": "accounts/seeds",
    }.items():
        M[name] = csv(A / (file + ".csv"))
    M["review"] = {p.stem: csv(p) for p in (A / "review").glob("*.csv") if p.stat().st_size < 1000000}
    M["numeric"] = csv(ROOT / "neural_tests/research/parity.csv")
    M["calAudit"] = {
        p.stem: csv(p) for p in (A / "calibration").glob("*.csv") if p.stat().st_size < 1000000
    }
    M["legs"] = records(
        pd.read_parquet(
            R / "catalogue/catalogue.parquet",
            filters=[("level", "=", "8000"), ("mode", "=", "hl"), ("large", "=", True)],
        )
    )
    M["delaycases"] = records(
        pd.read_parquet(
            R / "catalogue/delay_cases.parquet",
            filters=[("source", "in", ["pivot_open", "confirmed", "H4"])],
        )
    )
    M["groups"] = csv(Path("reports/v2_16000/research/episodes.csv"))
    trades = A / "accounts/trades.parquet"
    allrows = pd.read_parquet(trades)
    jobs = load(R / "neural/summary.json")["jobs"]
    for f in FOLDS:
        fold = load(A / "assets" / f"{f}.json")
        y, s = map(int, f.split("-"))
        rel = f.replace("-", "/")
        port = R / "portfolio" / rel
        tr = allrows.loc[allrows.year.eq(y) & allrows.seed.eq(s)].copy()
        indices = np.unique(allrows.loc[allrows.year.eq(y) & allrows.name.eq("consensus"), "decision"])
        dec = pd.read_parquet(R / "scores" / rel / "decisions.parquet")
        fold["joint"] = dec.iloc[indices][["decision_time", "down", "up", "signal"]].to_dict("records")
        assert all(row["decision_time"] < M["layout"]["limit"] for row in fold["joint"])
        assert tr.id.is_unique and len(tr) == fold["trades"]
        package("trades-" + f, records(tr))
        fold["tabinfo"] = {}
        fold["ablate"] = []
        fold["updates"] = {}
        for side in ("up", "down"):
            folder = R / "tab" / rel / "extras" / side
            fold["tabinfo"][side] = load(folder / "summary.json")
            fold["ablate"] += records(pd.read_parquet(folder / "ablation.parquet"))
            fold["updates"][side] = records(pd.read_parquet(folder / "updates.parquet"))
        fold["hist"] = {
            j["name"]: {k: j[k] for k in ("history", "best", "seconds", "peak_bytes")}
            for j in jobs
            if j["year"] == y and j["seed"] == s
        }
        fold["split"] = load(R / f"splits/{y}.json")
        fold["fees"] = load(Path("docs/v2_16000/protocole.json"))["costs"]
        fold["simple"] = load(port / "simple.json")
        fold["rl"] = load(port / "rl.json")
        with np.load(port / "exit_policy.npz") as policy:
            fold["policy"] = policy["parameters"].tolist()
        M["folds"][f] = fold
    package("meta", M)


def main():
    (WEB / "annex").mkdir(exist_ok=True)
    datasets()
    page_only()


def page_only():
    template = read(UI / "index.html").replace("@@STYLE@@", read(UI / "style.css"))
    parts = ["reader", "charts", "replay", "models", "dash", "notes", "main"]
    script = "\n".join(read(UI / (k + ".js")) for k in parts)
    page = template.replace("@@SCRIPT@@", script)
    atomic(WEB / "index.html", lambda p: p.write_text(page))
    print(WEB / "index.html", len(page))


if __name__ == "__main__":
    main()
