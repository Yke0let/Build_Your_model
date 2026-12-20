"""Lecture locale figée. Toutes les dates exposées sont des secondes UTC."""

import json
from pathlib import Path

ROOT = Path("artifacts/v2_16000")
R = ROOT / "research"
A = ROOT / "audit_attribution"
WEB = Path("reports/v2_16000/audit_attribution")
LIMIT = 1735689600


def read(p):
    return Path(p).read_text(encoding="utf8")


def load(p):
    return json.loads(read(p))
