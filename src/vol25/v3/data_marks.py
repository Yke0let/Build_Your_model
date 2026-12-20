"""Concordance descriptive des curseurs. Aucun de ces repères ne sert de signal."""

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from vol25.core import RESERVED, atomic, epoch, save, sha
from vol25.data import OHLC
from vol25.v2.runner import Campaign

R = Path("artifacts/v2_16000/research")
N = R / "native"
A = Path("artifacts/v3_vol25/data")
SEAL = R.parent / "audit_attribution/checks/archives.json"
H4 = 14400
# Heures graphiques de la transcription. Les cas composés gardent deux rôles distincts.
MARKS = (
    ("A1", "A", "2023-12-29 12", "1", "Dernière verte envisagée"),
    ("A2", "A", "2023-12-31 04", "1", "Comparer ouverture et clôture de la rouge"),
    ("B1", "B", "2023-12-31 08", "2", "Premier achat envisagé"),
    ("B2", "B", "2024-01-04 08", "2", "Premier ajout envisagé"),
    (
        "B3",
        "B",
        "2024-01-08 04",
        "2",
        "Curseur lundi 8 janvier 04 h, voix « lundi 4 janvier ». Le 4 était un jeudi.",
    ),
    ("B4", "B", "2024-01-10 08", "2", "Amplitude restante"),
    ("B5", "B", "2024-01-18 00", "2", "Accélération et risque agrégé"),
    ("B6", "B", "2024-01-24 12", "2", "Ajout tardif envisagé"),
    ("BC1", "BC", "2024-01-27 00", "2-3", "Fin de mesure B, examen des achats"),
    ("BC2", "BC", "2024-01-27 04", "2-3", "Réévaluation et début de mesure C"),
    ("CD1", "CD", "2024-01-29 00", "3", "Fin C à 11 intervalles et début distinct de D"),
    ("CD2", "CD", "2024-01-29 04", "3", "Fin C à 12 intervalles et examen de reprise"),
    ("D1", "D", "2024-02-04 04", "3", "Sortie finale envisagée"),
)
RULER = (
    ("A", "A1", "B1", 447013.47, 425313.71),
    ("B", "B1", "BC1", 425259.97, 536918.19),
    ("C", "BC2", "CD1", 533246.95, 510928.51),
    ("C", "BC2", "CD2", 533246.95, 510928.51),
    ("D", "CD1", "D1", 511924.87, 557558.10),
)


def verified(paths):
    sealed = json.loads(SEAL.read_text())
    return {str(p): verify_file(p, sealed) for p in paths}


def verify_file(path, sealed):
    actual = sha(path)
    if actual != sealed.get(str(path)):
        raise ValueError(f"Empreinte d'entrée V2 discordante {path}")
    return actual


def csv(frame, name):
    atomic(A / name, lambda tmp: frame.to_csv(tmp, index=False, float_format="%.10g"))


def iso(t):
    return datetime.fromtimestamp(int(t), UTC).isoformat().replace("+00:00", "Z")


def h4_window():
    edges = np.load(N / "H4_edges.npy", mmap_mode="r")
    stop = np.searchsorted(edges, RESERVED)
    start = np.searchsorted(edges, epoch("2023-12-28"))
    last = min(stop - 1, np.searchsorted(edges, epoch("2024-02-06")))
    df = pd.DataFrame(np.load(N / "H4_ohlc.npy", mmap_mode="r")[start:last], columns=OHLC)
    df["open_time"] = edges[start:last]
    df["available"] = edges[start + 1 : last + 1]
    return df.set_index("open_time")


def marks(bars):
    starts = {a: x for _, a, _, x, _ in RULER}
    ends = {b: y for _, _, b, _, y in RULER}
    rows = []
    for key, case, when, video, comment in MARKS:
        t = epoch(when + ":00")
        q = bars.loc[t]
        closed = int(q.available)
        rows.append(
            {
                "id": key,
                "cas": case,
                "pointed": t,
                "closed": closed,
                "pointed_utc": iso(t),
                "closed_utc": iso(closed),
                **{k: q[k] for k in OHLC},
                "complete": q[list(OHLC)].notna().all(),
                "cursor_start": starts.get(key),
                "cursor_end": ends.get(key),
                "video": video,
                "comment": comment,
            }
        )
    return pd.DataFrame(rows)


def compare_clocks(marks, bars):
    """Deux conventions d'affichage évaluées sans choisir de décalage optimisé."""
    rows = []
    for row in marks.itertuples():
        for label, shift in [("ouverture", 0), ("clôture", -H4)]:
            bar = bars.loc[row.pointed + shift]
            for endpoint, cursor in [("départ", row.cursor_start), ("fin", row.cursor_end)]:
                if pd.isna(cursor):
                    continue
                high, low = bar.high, bar.low
                delta = round(cursor - np.clip(cursor, low, high), 2)
                rows.append(
                    {
                        "id": row.id,
                        "cas": row.cas,
                        "role": endpoint,
                        "screen": label,
                        "pointed": row.pointed,
                        "available": int(bar.available),
                        "cursor": cursor,
                        "low": low,
                        "high": high,
                        "distance_low": round(cursor - low, 2),
                        "distance_high": round(cursor - high, 2),
                        "outside": delta,
                        "inside": delta == 0,
                    }
                )
    return pd.DataFrame(rows)


def concordance():
    meta = json.loads((R / "audit/audit.json").read_text())
    for unit in ["M1", "H4"]:
        item = meta["scales"][unit]
        if "UTC" not in item["schema"]["datetime"] or any(
            item[k] for k in ("utc_errors", "out_of_order", "duplicates", "disagreements")
        ):
            raise ValueError("Horloge ou cotations incohérentes")
    local = h4_window()
    m = marks(local)
    csv(m, "marks.csv")
    csv(compare_clocks(m, local), "clocks.csv")
    refs = m.set_index("id")
    distances = []
    for case, start, end, x, y in RULER:
        ta, tb = map(int, (refs.loc[start, "pointed"], refs.loc[end, "pointed"]))
        rows = local.loc[(local.index >= ta) & (local.index < tb)]
        distances.append(
            {
                "cas": case,
                "from_id": start,
                "to_id": end,
                "from_t": ta,
                "to_t": tb,
                "intervals": (tb - ta) // H4,
                "complete": int(rows.close.count()),
                "cursor_start": x,
                "cursor_end": y,
                "cursor_signed": round(y - x, 2),
                "local_low": rows.low.min(),
                "local_high": rows.high.max(),
                "local_open_at_start": local.at[ta, "open"],
                "local_open_at_end": local.at[tb, "open"],
            }
        )
    csv(pd.DataFrame(distances), "rulers.csv")
    save(
        A / "clock.json",
        {
            "source": "artifacts/v2_16000/research/audit/audit.json",
            "epoch_unit": "seconds UTC",
            "recorded_timestamp": "opening",
            "video_display": "opening",
            "assumed_utc_offset_s": 0,
            "video_clock_certified": False,
            "basis": "Parquet UTC, bornes H4 UTC, concordance de la verte et de la rouge du cas A. Horloge vidéo non certifiée.",
            "cursor_usage": "comparaison descriptive uniquement",
            "live_units": "prix affiché provisoire",
            "source_h4": meta["scales"]["H4"],
            "available_before": RESERVED,
        },
    )
    print("Repères", len(m), "H4 complètes", m.complete.sum(), flush=True)


def main():
    source = [R / "audit/audit.json", N / "H4_edges.npy", N / "H4_ohlc.npy"]
    with Campaign(A) as c:
        c.stage(
            "videos",
            concordance,
            inputs=[Path(__file__), Path("PROMPT_CODEX_V3_VOL25_FINAL.md")],
            outputs=[A / k for k in ("marks.csv", "clocks.csv", "rulers.csv", "clock.json")],
            params=verified(source),
        )


if __name__ == "__main__":
    main()
