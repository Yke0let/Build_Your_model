"""Contrat du lecteur simplifié et rapprochement indépendant avec les Parquet."""

import json

import numpy as np
import pandas as pd
import pytest

from vol25.audit.exports import (
    BOOK,
    BYTES,
    CANDLES,
    EVENTS,
    LIMIT,
    LOTS,
    OHLC,
    enc,
    event,
    iso,
    score_path,
    trade_path,
    window,
)
from vol25.core import sha


def test_open_belongs_to_the_new_bar():
    t = np.array([60, 120, 180, 300])
    assert event(t, 120, "observation", "Lecture")["i"] == 1
    assert event(t, 120, "attente", "Ouverture", True)["i"] == 2
    assert event(t, 240, "censure", "Lacune", True)["i"] == 3
    with pytest.raises(ValueError):
        event(t, 300, "attente", "Hors série", True)
    with pytest.raises(ValueError):
        iso(LIMIT)
    with pytest.raises(ValueError):
        enc({"score": float("nan")})
    with pytest.raises(AssertionError):
        event(t, 120, "maintien", "Net anticipé", net=0)


def test_native_gap_and_end_of_fold():
    t = np.array([LIMIT - 2700, LIMIT - 900, LIMIT])
    assert window(t, LIMIT - 2700, LIMIT - 900, False, 2024) == (0, 2)
    assert window(t, LIMIT - 2700, LIMIT - 900, True, 2024) is None
    cache = OHLC.build(t[:2], np.array([[1.0, 1.01, 0.95, 0.96], [0.94, 0.99, 0.90, 0.91]]))
    z = json.loads(cache.episode({"id": "temps", "source": "test", "events": []}, 0, 2))
    assert z["bars"] == [[iso(t[0]), 1, 1.01, 0.95, 0.96], [iso(t[1]), 0.94, 0.99, 0.9, 0.91]]


def test_consensus_and_abstentions():
    df = pd.read_parquet(BOOK)
    for page, y in [(1, 2024), (2, 2023)]:
        z = json.loads((LOTS / f"lot-{page:03d}.json").read_bytes())["episodes"]
        records = {ep["id"]: ep for ep in z}
        active = df.loc[df.year.eq(y) & df.name.eq("consensus")]
        assert len(z) == len(active) + 2
        assert len(records) == len(z)
        for seed in [42, 137]:
            f = active.loc[active.seed.eq(seed)]
            assert f.pair_id.ne("").sum() == (17 if y == 2024 else 28)
            assert f.id.isin(records).all()
            assert (f.net < 0).any() and f.realized.any() and (f.crossed & ~f.realized).any()
            q = pd.read_parquet(score_path(y, seed))
            obs = q.iloc[60]
            uid = f"{y}-{seed}-D{int(obs.i)}"
            e = records[uid]["events"]
            assert len(e) == 1 and e[0]["type"] == "abstention" and "net" not in e[0]
            assert not q.signal.iloc[:61].any() and f.decision.min() > 60
            assert e[0]["utc"] == iso(obs.decision_time)
            for r in f.itertuples():
                ev = records[r.id]["events"][0]
                field = "down" if r.side == -1 else "up"
                assert ev["score"] == q[field].iat[r.decision]
                assert ev["seuil"] == q["threshold_" + field].iat[r.decision]


def test_all_ledger_rows_and_contract():
    """Examiner les événements et la provenance de chaque séquence publiée."""
    manifest = pd.read_csv(LOTS / "lots.csv")
    map_df = pd.read_csv(LOTS / "correspondance.csv")
    assert len(map_df) == 78066 and map_df.id.is_unique
    assert len(manifest) == 322
    assert set(LOTS.glob("lot-*.json")) == {LOTS / f for f in manifest.fichier}
    sources = {}
    for y in (2023, 2024):
        for seed in (42, 137):
            src = trade_path(y, seed)
            rows = pd.read_parquet(src)
            clocks = pd.read_parquet(
                score_path(y, seed), columns=["decision_time"]
            ).decision_time.to_numpy()
            sources[str(src)] = (list(rows.itertuples(index=False)), clocks)
    m = iter(map_df.itertuples(index=False))
    seen = set()
    for file in manifest.itertuples(index=False):
        path = LOTS / file.fichier
        assert path.stat().st_size == file.octets <= BYTES and sha(path) == file.sha256
        payload = json.loads(path.read_bytes())
        seq = payload["episodes"]
        assert payload["version"] == 1 and len(seq) == file.episodes <= 250
        assert 0 < sum(len(x["bars"]) for x in seq) == file.bougies <= CANDLES
        for j, z in enumerate(seq, start=1):
            a = next(m)
            assert (file.lot, j, z["id"], z["source"], z["tf"]) == (
                a.lot,
                a.numero,
                a.id,
                a.source,
                a.tf,
            )
            bars, ev = z["bars"], z["events"]
            assert 2 <= len(bars) == a.bougies <= 50000 and 1 <= len(ev) <= 5000
            assert bars[0][0] == a.debut and bars[-1][0] == a.fin < "2025-01-01"
            assert ev == sorted(ev, key=lambda e: (e["i"], e["utc"]))
            for e in ev:
                i = e["i"]
                assert e["type"] in EVENTS and 1 <= len(e["raison"]) <= 1200
                assert (
                    0 <= i < len(bars)
                    and (not i or bars[i - 1][0] <= e["utc"])
                    and e["utc"] <= bars[i][0]
                )
                assert ("net" in e) == (e["type"] == "sortie")
            if a.livre == "decisions":
                assert [e["type"] for e in ev] == ["abstention"]
                continue
            records, t = sources[a.source]
            r = records[a.ligne]
            assert a.id == f"{a.annee}-{a.graine}-{a.ligne}" and a.id not in seen
            seen.add(a.id)
            assert a.scenario == r.name and a.decision == iso(r.decision_time)
            assert ev[0]["type"] == "alerte" and ev[0]["utc"] == iso(r.trigger_time)
            (en,) = [e for e in ev if e["type"] == "entree"]
            (ex,) = [e for e in ev if e["type"] == "sortie"]
            assert en["utc"] == iso(r.fill_time) < bars[en["i"]][0]
            assert en["prix"] == r.entry_price and en["sens"] == ("achat" if r.side > 0 else "vente")
            assert ex["utc"] == iso(r.exit_time) and ex["prix"] == r.exit_price
            assert ex["net"] == r.net
            if t[r.b] > r.exit_time:
                assert ex["utc"] < bars[ex["i"]][0]
            assert (
                round(ex["net"] * 100)
                == r.side * (round(ex["prix"] * 100) - round(en["prix"] * 100)) - 10000
            )
            hits = [e for e in ev if e["type"] == "cible"]
            assert len(hits) == (round(100 * r.mfe) > 1_600_000)
            if hits:
                assert hits[0]["utc"] == iso(r.first_target)
            assert sum(e["type"] == "censure" for e in ev) == (r.reason in {"boundary", "gap"})
    assert len(seen) == 78062 and next(m, None) is None
