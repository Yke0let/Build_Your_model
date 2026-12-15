"""Contrats communs et persistance atomique des calculs locaux."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

RESERVED = 1735689600
VERSION = "0.1.0"


def epoch(date):
    if isinstance(date, (int, np.integer)):
        return int(date)
    return int(pd.to_datetime(date, utc=True).timestamp())


def protocol(profile="research"):
    c = json.loads(Path("configs/protocole.json").read_text())
    p = c[profile]
    if (
        c["primary"] not in c["horizons"]
        or epoch(c["reserved"]) != RESERVED
        or c["embargo_minutes"] <= max(c["horizons"])
        or not 0 < c["alert_quantile"] < 1
        or c["primary_cost"] not in c["cost_atr"]
        or not p["seeds"]
        or any(not isinstance(v, int) or v < 1 for k, v in p.items() if k != "seeds")
    ):
        raise ValueError("Protocole ou budget incohérent")
    return c, p


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signature(root):
    from .data import discover

    files = sorted(
        [
            *Path("src/vol25").glob("*.py"),
            *Path("configs").glob("*.json"),
            Path("requirements.lock"),
            *(p for paths in discover(root)[0].values() for p in paths),
        ]
    )
    return {str(f): sha(f) for f in files if f.name != "report.py"}


def atomic(path, write):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        write(tmp)
        os.replace(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)


def save(path, obj):
    atomic(
        path,
        lambda tmp: tmp.write_text(
            json.dumps(
                obj,
                ensure_ascii=False,
                indent=2,
                default=lambda x: x.item() if isinstance(x, np.generic) else str(x),
                allow_nan=False,
            )
        ),
    )


def table(path, df):
    atomic(path, lambda tmp: df.to_parquet(tmp, index=False))


def array(path, a):
    def write(tmp):
        with tmp.open("wb") as f:
            np.save(f, a, allow_pickle=False)

    atomic(path, write)
