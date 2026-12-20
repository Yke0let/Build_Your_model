"""Limites et utilitaires du dossier V3."""

import json
from pathlib import Path

import pandas as pd

from vol25.core import RESERVED, atomic, sha

A = Path("artifacts/v3_vol25")
R = Path("artifacts/v2_16000/research")
D = Path("docs/v3_vol25")
W = Path("reports/v3_vol25")
C = W / "comparaisons"
V22 = Path("artifacts/v2_16000/audit_attribution")
LIMIT = RESERVED
SPEC = Path("PROMPT_CODEX_V3_VOL25_FINAL.md")
PLAN = D / "PLAN_EXPERIENCES.json"
IDS = ("SI", "SM", "FI", "FM", "NI", "NM", "NE", "SE", "FE")
VIDEO = (1703808000, 1707091200)
SEEDS = (42, 137)
HORIZONS = (240, 720, 1440, 4320, 10080, 20160, 40320)


def load(p):
    return Path(p).read_text(encoding="utf8")


def read(p):
    return json.loads(load(p))


def write(p, s):
    atomic(Path(p), lambda f: f.write_text(s, encoding="utf8"))


def csv(p, df):
    atomic(Path(p), lambda f: df.to_csv(f, index=False))


def utc(x):
    return pd.Timestamp(int(x), unit="s", tz="UTC").strftime("%Y-%m-%d %H:%M")


def bars(end=LIMIT):
    if end > LIMIT:
        raise ValueError("Période réservée")
    b = pd.read_parquet(
        R / "bars.parquet",
        columns=["time", "open", "high", "low", "close"],
        filters=[("time", "<", int(end) - 60)],
    )
    if b.empty or b.time.max() + 60 >= end or not (b.time.diff().dropna() > 0).all():
        raise ValueError("Grille incompatible")
    return b.reset_index(drop=True)


def ensure():
    for line in load(D / "GEL.sha256").splitlines():
        digest, path = line.split("  ", 1)
        if sha(Path(path)) != digest:
            raise ValueError("Protocole modifié " + path)


def authorize(profile):
    ensure()
    pilot = read(A / "pilot/validation.json")
    if profile != "research-v3" or not pilot["valid"] or pilot["protocol"] != sha(D / "GEL.sha256"):
        raise PermissionError("Recherche sans profil explicite ou pilote non vérifié")
