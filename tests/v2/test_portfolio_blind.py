"""Audit local et conversion en ExitDemo des saisies masquées, sans apprentissage."""

import json
import re
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from V25_LAB_16000.vol25_v21.irl import ExitDemo
from vol25.core import epoch
from vol25.v2.portfolio_engine import Tape
from vol25.v2.portfolio_irl import collect

KEYS = {"buy": "a", "sell": "v", "abstain": "n", "keep": "c", "leave": "s"}


def check_episode(tape, rows, cutoff, *, synthetic=False):
    """Écarter les censures, refaire l'épisode et comparer tout sauf le temps de saisie."""
    source = "synthetic_test" if synthetic else "blind_replay"
    if not rows or any(r.get("provenance") != source or r.get("oracle") is not False for r in rows):
        raise ValueError("Provenance ou indicateur oracle inadmissible")
    if rows[-1].get("action") != "executed" or rows[-1].get("reason") != "model":
        raise ValueError("Aucune sortie volontaire exécutée")
    if tape.t[-1] + 60 >= cutoff or rows[-1]["time"] >= cutoff:
        raise ValueError("Résolution hors bloc")
    if any(r["logged_ns"] <= 0 for r in rows) or np.any(np.diff([r["logged_ns"] for r in rows]) < 0):
        raise ValueError("Ordre de saisie incohérent")
    replies = []
    for r in rows[:-1]:
        if r["action"] == "invalid":
            replies.append(r["input"])
        elif r["action"] in KEYS:
            replies.append(KEYS[r["action"]])
        else:
            raise ValueError("Action non admissible")
    flow = iter(replies)
    copy = StringIO()
    # Ce rejeu d'audit ne crée aucun nouveau témoignage humain.
    collect(tape, copy, ask=lambda _: next(flow, "q"))

    def state(r):
        return {k: v for k, v in r.items() if k not in {"logged_ns", "provenance"}}

    replayed = [state(json.loads(s)) for s in copy.getvalue().splitlines()]
    if replayed != [state(r) for r in rows]:
        raise ValueError("Rejeu ou états incompatibles")
    decisions = [r for r in rows if r["action"] in ("keep", "leave")]
    dates = [r["decided_at"] for r in decisions]
    if not decisions or len(decisions) > 12 or not np.all(np.diff(dates) == 7200):
        raise ValueError("Pas de décision irrégulier")
    return ExitDemo(
        [r["state"] for r in decisions],
        [int(r["action"] == "leave") for r in decisions],
        [r["available_at"] for r in decisions],
        dates,
        source,
        False,
    )


def fixture():
    n = 500
    tape = Tape(
        np.arange(n) * 60 + 1640995200,
        np.full((n, 4), 90000000, np.int64),
        np.full((n, 2), 0.5),
        np.zeros(n, np.int8),
        np.ones(n),
    )
    flow = iter(["n", "erreur", "a", "c", "s"])
    f = StringIO()
    collect(tape, f, ask=lambda _: next(flow))
    return tape, [json.loads(x) for x in f.getvalue().splitlines()]


def test_convertible_only_by_declared_source():
    tape, rows = fixture()
    bound = tape.t[-1] + 120
    with pytest.raises(ValueError, match="Provenance"):
        check_episode(tape, rows, bound)
    demo = check_episode(tape, rows, bound, synthetic=True)
    assert demo.actions == [0, 1] and demo.states == [1, 1] and demo.provenance == "synthetic_test"
    with pytest.raises(ValueError, match="bloc"):
        check_episode(tape, rows, tape.t[-1], synthetic=True)


@pytest.mark.parametrize(
    ("field", "value"), [("close", 900001), ("decided_at", 1), ("mark", 400), ("oracle", True)]
)
def test_tampered_log(field, value):
    tape, rows = fixture()
    rows[-2][field] = value
    with pytest.raises(ValueError):
        check_episode(tape, rows, tape.t[-1] + 120, synthetic=True)


def audit_logs():
    root = Path("artifacts/v2_16000")
    source = root / "research"
    count = 0
    for path in sorted((root / "blind").glob("*.jsonl")):
        match = re.fullmatch(r"(2023|2024)-(42|137)-(\d+)-(\d+)\.jsonl", path.name)
        if not match or path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Fichier hors périmètre {path}")
        year, seed, offset, _ = match.groups()
        records = [json.loads(x) for x in path.read_text().splitlines()]
        history = pd.read_parquet(source / "scores" / year / seed / "history.parquet")
        bars = pd.read_parquet(
            source / "bars.parquet", columns=["time", "open", "high", "low", "close"]
        ).iloc[history.i]
        tape = Tape.from_data(bars, history, np.ones(len(history))).part(int(offset), None)
        try:
            demo = check_episode(tape, records, epoch(f"{year}-01-01"))
        except ValueError as exc:
            print(f"{path.name} exclu, {exc}")
            continue
        count += 1
        print(f"{path.name} valide techniquement, {len(demo.actions)} décisions en position")
    print(
        f"{count} épisodes techniquement compatibles. Identité humaine et absence de visibilité future à attester séparément."
    )


if __name__ == "__main__":
    audit_logs()
