"""Données de publication et assemblage du lecteur V4. Aucune mutation des ateliers antérieurs."""

import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pandas as pd

from vol25.data import ALL_SCALES

from .atlas_data import AUDIT, N_BLIND, OUT, ROOT, STEPS, WEB, pack, records, tab
from .paths import RUNS, A, D, W, load, read, save, sha, write

CODE = Path(__file__)
COLS = [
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


def models(run):
    c = A / run
    f = pd.read_csv(W / "familles.csv")
    f = f[f.run == run]
    v = pd.read_csv(W / "validation.csv")
    v = v[v.run == run]
    data = pd.read_parquet(W / "occurrences.parquet", filters=[("run", "=", run)], columns=COLS)
    assert not data.duplicated(["method", "t", "side"]).any()
    m = sorted(data.method.unique())
    assert set(m) == set(f.method.unique()) and set(m) == set(v.method.unique())
    data_ext = {}
    for filename in ("portraits", "etapes_retrospectives", "horizons_familles"):
        z = pd.read_csv(W / (filename + ".csv"))
        data_ext[filename] = tab(z[z.run == run])
    pack("model", "portrait-" + run, data_ext)
    pack("model", "fam-" + run, tab(f))
    pack("model", "val-" + run, tab(v))
    loc = pd.read_parquet(c / "classic/locations.parquet")
    for name, group in data.groupby("method", sort=False):
        key = f"{run}-{name}"
        group = group.sort_values(["side", "t"])
        params = None
        for folder in (c / "scores/shards").iterdir():
            if folder.is_dir():
                for file in sorted(folder.glob("*.json")):
                    raw = load(file)
                    if f'"{name}_y_20160_1"' in raw:
                        params = {
                            k: p
                            for k, p in json.loads(raw).items()
                            if k.startswith((f"{name}_y_20160_", "ctx_y_20160_"))
                        }
                        break
                if params:
                    break
        pack(
            "model",
            "cases-" + key,
            {
                "observations": tab(group.drop(columns="method")),
                "params": params,
                "locations": tab(loc[loc.method == name]) if name.startswith("shape_") else None,
            },
        )
    h = pd.read_parquet(
        c / "scores/horizons.parquet",
        columns=["t", "side", "target", "minutes", "p", "p_ctx", "p_family", "p_freq"],
    )
    pack("model", "hor-" + run, tab(h))
    info = {
        "methods": m,
        "choice": read(c / "scores/choice.json"),
        "freeze": read(c / "scores/frozen.json"),
        "cells": records(pd.read_csv(c / "scores/v3_cells.csv")),
        "stability": records(pd.read_csv(c / "deep/stability.csv")),
        "parity": records(pd.read_csv(c / "deep/parity.csv")),
        "diagnostics": records(pd.read_csv(c / "classic/diagnostics.csv")),
        "protocol": sha(D / "GEL.sha256"),
        "run": run,
        "primary": records(v[v.primary]),
        "count": len(data),
        "families": len(f),
    }
    pack("model", "index-" + run, info)
    return run, len(data), len(f), len(m), len(v)


def publish():
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as workers:
        totals = list(workers.map(models, RUNS))
    files = [
        W / p
        for p in [
            "occurrences.parquet",
            "familles.csv",
            "validation.csv",
            "portraits.csv",
            "etapes_retrospectives.csv",
            "horizons_familles.csv",
        ]
    ]
    proof = {
        "columns": ["run", "occurrences", "families", "methods", "contrasts"],
        "totals": totals,
        "sources": {str(p): sha(p) for p in files},
    }
    pack("model", "evidence", proof)
    save(AUDIT / "publication.json", proof)


def reports(c):
    inputs = [
        CODE,
        ROOT / "atlas_data.py",
        D / "GEL.sha256",
        *[
            W / p
            for p in [
                "occurrences.parquet",
                "familles.csv",
                "validation.csv",
                "portraits.csv",
                "etapes_retrospectives.csv",
                "horizons_familles.csv",
            ]
        ],
        *[
            A / r / p
            for r in RUNS
            for p in [
                "scores/choice.json",
                "scores/frozen.json",
                "scores/v3_cells.csv",
                "scores/horizons.parquet",
                "scores/shards",
                "deep/stability.csv",
                "deep/parity.csv",
                "classic/locations.parquet",
                "classic/diagnostics.csv",
            ]
        ],
    ]
    c.stage("models", publish, inputs=inputs, outputs=[OUT / "model", AUDIT / "publication.json"])


def render():
    page = load(WEB / "index.html")
    css = load(WEB / "style.css")
    for blind in [False, True]:
        scripts = ["shared", "chart", "notes", ("blind" if blind else "study"), "actions"]
        code = "\n".join(load(WEB / (s + ".js")) for s in scripts)
        cfg = json.dumps({"blind": blind, "total": N_BLIND, "steps": STEPS, "units": ALL_SCALES})
        html = page.replace("/*STYLE*/", css).replace("/*CONFIG*/", cfg).replace("/*SCRIPT*/", code)
        write(W / ("aveugle.html" if blind else "index.html"), html)


def frontend(c):
    c.stage(
        "web",
        render,
        inputs=[WEB, CODE, ROOT / "atlas_data.py"],
        outputs=[W / "index.html", W / "aveugle.html"],
    )
