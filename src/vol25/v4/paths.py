"""Contrats V4. Aucune création au moment d'un import."""
from pathlib import Path
from vol25.core import RESERVED, atomic, save, table, epoch, sha
from vol25.v3.paths import csv, write, read, utc, load, HORIZONS as H, R, A as V3

A = Path("artifacts/v4_motifs")
D = Path("docs/v4_motifs")
W = Path("reports/v4_motifs")
KIT = Path("V4_VOL25")
PROFILE = "research-v4-motifs"
RUNS = ("main","wide")
CAL, TEST = epoch("2022-01-01"), epoch("2023-01-01")
FEATURES = ["ratio","vol24","vol7","trend24"]

def ensure():
    for line in load(D/"GEL.sha256").splitlines():
        digest, path = line.split("  ", 1)
        if sha(Path(path)) != digest:
            raise ValueError("Gel rompu pour "+path)

def authorize(profile):
    if profile!=PROFILE or not (A/"pilot/validation.json").is_file():
        raise PermissionError("Profil V4 requis après validation du pilote")
    ensure()
    pilot=read(A/"pilot/validation.json")
    if not pilot["valid"] or pilot["protocol"] != sha(D/"GEL.sha256"):
        raise PermissionError("Pilote V4 non validé")
    for name, digest in pilot["evidence"].items():
        if sha(Path(name)) != digest:
            raise ValueError("Preuve altérée "+name)

