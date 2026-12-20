"""Lots ATELIER v1 à partir du livre V2 gelé. Pas de nouvelle politique."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from vol25.core import atomic, save, sha
from vol25.v2.runner import Campaign

from .common import LIMIT, WEB, A, R

OUT = A / "exports"
LOTS = WEB / "lots"
BOOK = A / "accounts/trades.parquet"
YEARS = (2024, 2023)
SEEDS = (42, 137)
EVENTS = {
    "observation",
    "alerte",
    "attente",
    "abstention",
    "entree",
    "maintien",
    "cible",
    "invalidation",
    "sortie",
    "ambiguite",
    "censure",
    "expiration",
}
PROFILE = Path(__file__).with_name("exports_index.html")
REASON = {
    "horizon": "L’échéance est atteinte.",
    "boundary": "Le pli se termine ici.",
    "gap": "La série est interrompue. Liquidation au premier prix après la lacune.",
    "stop": "La perte atteint au moins 8 000 depuis l’entrée.",
    "trailing": "Le prix atteint le stop suiveur, placé 8 000 sous le meilleur gain des minutes déjà terminées.",
    "model": "Le modèle de sortie a demandé la liquidation.",
    "policy": "La politique de continuation a demandé la liquidation.",
    "target": "La limite stricte de gain est franchie.",
    "reverse": "Le score adverse et le mouvement de la dernière minute ont déclenché la fermeture.",
}
BYTES = 16_000_000
CANDLES = 100_000
START = b'{"version":1,"episodes":['
END = b"]}"


def enc(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf8")


@lru_cache(maxsize=300_000)
def iso(t):
    if not 0 < t < LIMIT:
        raise ValueError(f"Seconde UTC hors périmètre · {t}")
    return datetime.fromtimestamp(int(t), UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def trade_path(y, s):
    return R / f"portfolio/{y}/{s}/trades.parquet"


def score_path(y, s):
    return R / f"scores/{y}/{s}/decisions.parquet"


def cents(x):
    return np.rint(np.asarray(x) * 100).astype(np.int64)


def prices():
    """Comparer indépendamment les OHLC M15 aux fenêtres M1 entières."""
    raw = pd.read_parquet(
        R / "bars.parquet",
        columns=["time", "open", "high", "low", "close"],
        filters=[("time", ">=", 1672444800), ("time", "<", LIMIT - 60)],
    )
    t = raw.pop("time").to_numpy() + 60
    p = raw.to_numpy()
    assert np.isfinite(p).all() and np.all(np.diff(t) >= 60)
    assert np.all(np.max(p[:, [0, 3]], axis=1) <= p[:, 1]) and np.all(
        np.min(p[:, [0, 3]], axis=1) >= p[:, 2]
    )
    assert np.all(np.abs(p * 100 - cents(p)) < 1e-6) and t[-1] < LIMIT
    h = np.load(R / "native/M15_edges.npy")[1:]
    idx = np.flatnonzero((h >= t[0] + 14 * 60) & (h < LIMIT))
    slot = np.load(R / "native/M15_ohlc.npy", mmap_mode="r")[idx]
    h = h[idx]
    tail = np.flatnonzero((t % 900 == 0) & (np.arange(len(t)) >= 14))
    tail = tail[(t[tail] - t[tail - 14]) == 840]
    active = np.isfinite(slot).all(axis=1)
    np.testing.assert_array_equal(h[active], t[tail])
    blocks = p[tail[:, None] + np.arange(-14, 1)]
    np.testing.assert_array_equal(
        slot[active],
        np.column_stack(
            [blocks[:, 0, 0], blocks[:, :, 1].max(1), blocks[:, :, 2].min(1), blocks[:, -1, 3]]
        ),
    )
    return {"M1": (t, p), "M15": (h[active], slot[active])}


def check_book(df, y, s, m1):
    """Contrôle des 55 colonnes disponibles, dont toutes les colonnes du livre V2."""
    raw = pd.read_parquet(trade_path(y, s))
    pd.testing.assert_frame_equal(df[raw.columns].reset_index(drop=True), raw, check_exact=True)
    assert df.id.tolist() == [f"{y}-{s}-{i}" for i in range(len(df))]
    q = pd.read_parquet(score_path(y, s))
    t, p = m1
    first = int(t.searchsorted(q.decision_time.iloc[0]))
    u = t[first : first + len(q)]
    np.testing.assert_array_equal(q.decision_time, u)
    np.testing.assert_array_equal(q.available_at, u)
    np.testing.assert_array_equal(df.decision_time, u[df.decision])
    np.testing.assert_array_equal(df.fill_time, u[df.a] - 60)
    np.testing.assert_array_equal(df.entry_price, p[first + df.a, 0])
    np.testing.assert_array_equal(df.a, df.decision + 2)
    np.testing.assert_array_equal(df.fill_time, df.decision_time + 60)
    np.testing.assert_array_equal(
        cents(df.gross), df.side * (cents(df.exit_price) - cents(df.entry_price))
    )
    np.testing.assert_array_equal(cents(df.net), cents(df.gross) - 10000)
    np.testing.assert_array_equal(df.crossed, cents(df.mfe) > 1600000)
    np.testing.assert_array_equal(df.realized, cents(df.net) > 1600000)
    np.testing.assert_array_equal(df.crossed, df.first_target > 0)
    assert np.all(np.isin(u[df.b] - df.exit_time, [0, 60]))
    assert np.all(df.fill_time < df.exit_time) and np.all(df.exit_time < LIMIT)
    hit = df.loc[df.crossed]
    assert np.all(np.isin(u[hit["first"]] - hit.first_target, [0, 60]))
    assert (hit.fill_time <= hit.first_target).all() and (hit.first_target <= hit.exit_time).all()
    on_open = (u[df.b] - df.exit_time) == 60
    opening = df.loc[on_open]
    np.testing.assert_array_equal(opening.exit_price, p[first + opening.b, 0])
    base = df.loc[df.name.eq("consensus")]
    np.testing.assert_array_equal(q.signal.to_numpy()[base.decision], base.side)
    assert not df.ambiguous.any(), "Si un cas double apparaît, publier les deux scénarios."
    assert u[60] == u[0] + 3600 and not q.signal.iloc[:61].any() and base.decision.min() > 60
    return q


def boundary(y):
    return 1704067200 if y == 2023 else LIMIT


def window(t, start, end, at_open, year):
    """Inclure la barre d'ouverture portant l'événement même en cas d'égalité de date."""
    lo = max(0, int(t.searchsorted(start)) - 16)
    hi = int(t.searchsorted(end + int(at_open))) + 1
    if hi > len(t) or t[hi - 1] >= boundary(year) or hi - lo > 50000:
        return None
    return lo, hi


def event(t, when, kind, why, opening=False, **kwargs):
    i = int(t.searchsorted(when + int(opening)))
    if not (0 <= i < len(t) and (i == 0 or t[i - 1] <= when) and when <= t[i] < LIMIT):
        raise ValueError("Événement hors fenêtre")
    if opening and t[i] == when:
        raise ValueError("Ouverture anticipée")
    assert kind in EVENTS and 0 < len(why) <= 1200
    if kind == "entree":
        assert kwargs["sens"] in ("achat", "vente") and np.isfinite(kwargs["prix"])
    assert "net" not in kwargs or kind == "sortie"
    return dict(i=i, utc=iso(when), type=kind, raison=why, **kwargs)


def abstention(y, s, q, prices):
    # Instant fixé d'avance, sans filtrage par issue. Aucune position du consensus dans la fenêtre.
    j = 60
    x = q.iloc[j]
    assert x.signal == 0 and x.up <= x.threshold_up and x.down <= x.threshold_down
    start = int(x.decision_time)
    t = prices["M1"][0]
    hi = int(t.searchsorted(start)) + 1
    lo = hi - 17
    why = (
        f"Consensus, graine {s}. Vente {x.down:.9f} ≤ {x.threshold_down:.9f}. "
        f"Achat {x.up:.9f} ≤ {x.threshold_up:.9f}. Les deux scores restent sous leurs seuils ou à égalité."
    )
    ev = event(t[lo:hi], start, "abstention", why)
    return (
        {"id": f"{y}-{s}-D{int(x.i)}", "source": str(score_path(y, s)), "tf": "M1", "events": [ev]},
        lo,
        hi,
    )


def is_consensus(name):
    return (name == "consensus" or name.startswith(("fixed_", "entry_", "portfolio_"))) and name not in (
        "portfolio_dqn",
        "portfolio_ppo",
    )


def sequence(r, q, dec, clocks):
    """Une seule position par séquence. Conserver les horloges M1 même en vue M15."""
    y, s = r.year, r.seed
    at_open = dec[r.b] > r.exit_time
    tf = "M1" if ((r.exit_time - r.trigger_time) <= 4 * 3600 or r.id == f"{y}-{s}-0") else "M15"
    bounds = window(clocks[tf], r.trigger_time, r.exit_time, at_open, y)
    if bounds is None:
        tf = "M1"
        bounds = window(clocks[tf], r.trigger_time, r.exit_time, at_open, y)
    assert bounds is not None
    lo, hi = bounds
    t = clocks[tf][lo:hi]
    events = []

    def add(*args, **kwargs):
        events.append(event(t, *args, **kwargs))

    direction = "achat" if r.side == 1 else "vente"
    kwargs = {}
    why = f"Scénario {r.name} · graine {s}. "
    if is_consensus(r.name):
        j = int(dec.searchsorted(r.trigger_time))
        assert q["signal"][j] == r.side and dec[j] == r.trigger_time
        k = "up" if r.side == 1 else "down"
        kwargs = {"score": float(q[k][j]), "seuil": float(q["threshold_" + k][j])}
        assert kwargs["score"] > kwargs["seuil"]
        why += f"Le score du consensus en {direction} dépasse son seuil strict."
    elif r.name.startswith("rule_"):
        why += (
            f"La règle V1 signale un {direction}."
            if direction == "achat"
            else "La règle V1 signale une vente."
        )
    else:
        why += f"Le signal retenu par le moteur demande une opération de type {direction}."
    add(r.trigger_time, "alerte", why, sens=direction, **kwargs)
    if r.trigger_time < r.decision_time:
        add(
            r.decision_time,
            "attente",
            "Confirmation enregistrée. Une minute de latence précède l’ouverture admissible.",
        )
    add(
        r.fill_time,
        "entree",
        "Ouverture M1 simulée une minute après la décision. Les repères de 16 000 et 8 000 partent de ce prix.",
        True,
        prix=r.entry_price,
        sens=direction,
    )
    if r.crossed:
        assert r.first_target <= r.exit_time
        add(
            r.first_target,
            "cible",
            "Le gain brut dépasse strictement 16 000. Le premier contact est daté à la résolution M1.",
            dec[r.first] > r.first_target,
        )
    if r.exit_decision_time > 0:
        add(
            r.exit_decision_time,
            "attente",
            "Ordre de liquidation simulé. Le prix de sortie n’est pas encore connu.",
        )
    typ = {"stop": "invalidation", "gap": "censure", "boundary": "censure", "horizon": "expiration"}.get(
        r.reason
    )
    if typ:
        add(r.exit_time, typ, REASON[r.reason], at_open)
    reason = (
        "Position liquidée." if typ else REASON[r.reason]
    ) + " Le net déduit une fois 100 unités pour l’aller-retour."
    add(r.exit_time, "sortie", reason, at_open, prix=r.exit_price, net=r.net)
    events.sort(key=lambda e: (e["i"], e["utc"]))
    assert events[-1]["type"] == "sortie" and events[-1]["i"] == len(t) - 1
    return {"id": r.id, "source": str(trade_path(y, s)), "tf": tf, "events": events}, lo, hi


@dataclass
class OHLC:
    """Index de sous-tableaux JSON. Aucune réinterpolation des bougies."""

    t: np.ndarray
    data: bytes
    left: np.ndarray
    right: np.ndarray

    @classmethod
    def build(cls, t, p):
        frame = pd.DataFrame(p)
        frame.insert(0, "date", pd.to_datetime(t, unit="s", utc=True))
        blob = frame.to_json(
            orient="values", date_format="iso", date_unit="s", double_precision=2
        ).encode()
        a = np.frombuffer(blob, dtype="u1")
        left = np.flatnonzero(a == ord("["))[1:]
        right = np.flatnonzero(a == ord("]"))[:-1] + 1
        assert len(left) == len(right) == len(t)
        return cls(t, blob, left, right)

    def episode(self, z, lo, hi):
        assert 2 <= hi - lo <= 50_000
        assert (
            z["id"] and len(z["id"]) <= 120 and 1 <= len(z["source"]) <= 250 and len(z["events"]) <= 5000
        )
        return enc(z)[:-1] + b',"bars":[' + self.data[self.left[lo] : self.right[hi - 1]] + b"]}"


class Pages:
    def __init__(self):
        self.items = []
        self.total = 0
        self.size = len(START) + len(END)
        self.rows = []
        self.pages = []
        self.ids = set()

    def append(self, seq, cache, record):
        z, lo, hi = seq
        ref = cache[z["tf"]]
        b = ref.episode(z, lo, hi)
        n = hi - lo
        if len(self.items) == 250 or self.total + n > CANDLES or len(b) + self.size + 1 > BYTES:
            self.write()
        assert z["id"] not in self.ids
        self.ids.add(z["id"])
        self.size += int(bool(self.items)) + len(b)
        self.total += n
        self.items.append(b)
        self.rows.append(
            dict(
                lot=len(self.pages) + 1,
                numero=len(self.items),
                id=z["id"],
                **record,
                tf=z["tf"],
                bougies=n,
                debut=iso(ref.t[lo]),
                fin=iso(ref.t[hi - 1]),
                source=z["source"],
            )
        )

    def write(self):
        if not self.items:
            return
        num = len(self.pages) + 1
        path = LOTS / f"lot-{num:03d}.json"
        buf = START + b",".join(self.items) + END
        assert (
            len(buf) == self.size
            and self.size <= BYTES
            and self.total <= CANDLES
            and len(self.items) <= 250
        )
        if not path.is_file() or path.read_bytes() != buf:
            atomic(path, lambda p: p.write_bytes(buf))
        self.pages.append(
            {
                "lot": num,
                "fichier": path.name,
                "episodes": len(self.items),
                "bougies": self.total,
                "octets": self.size,
                "sha256": sha(path),
            }
        )
        self.items = []
        self.total = 0
        self.size = len(START) + len(END)


def csv(path, frame):
    atomic(path, lambda p: frame.to_csv(p, index=False))


def generate():
    df = pd.read_parquet(BOOK)
    assert len(df) == 78062 and df.id.is_unique
    p = prices()
    cache = {k: OHLC.build(*v) for k, v in p.items()}
    clocks = {k: v[0] for k, v in p.items()}
    pages = Pages()
    scores = {}
    report = []
    for y in YEARS:
        for s in SEEDS:
            f = df.loc[(df.year == y) & (df.seed == s)]
            q = check_book(f, y, s, p["M1"])
            scores[y, s] = {k: q[k].to_numpy() for k in q}
            sample = f.loc[f.name.eq("consensus")]
            for r in sample.itertuples(index=False):
                pages.append(
                    sequence(r, scores[y, s], scores[y, s]["decision_time"], clocks), cache, record(r)
                )
            pages.append(
                abstention(y, s, q, p),
                cache,
                {
                    "annee": y,
                    "graine": s,
                    "scenario": "consensus",
                    "ligne": 60,
                    "decision": iso(q.decision_time.iloc[60]),
                    "livre": "decisions",
                },
            )
            report.append(
                {
                    "annee": y,
                    "graine": s,
                    "positions": len(sample),
                    "communes": sample.pair_id.ne("").sum(),
                    "divergentes": sample.pair_id.eq("").sum(),
                    "gains": (sample.net > 0).sum(),
                    "pertes": (sample.net < 0).sum(),
                    "franchies": sample.crossed.sum(),
                    "rendues": (sample.crossed & (cents(sample.net) < 1600000)).sum(),
                    "strictes": sample.realized.sum(),
                    "abstentions": 1,
                    "absentes": 0,
                }
            )
        pages.write()
        assert len(pages.pages) == YEARS.index(y) + 1
        print(y, pages.pages[-1], flush=True)
    for y in YEARS:
        for s in SEEDS:
            f = df.loc[(df.year == y) & (df.seed == s) & ~df.name.eq("consensus")]
            cols = scores[y, s]
            for r in f.itertuples(index=False):
                pages.append(sequence(r, cols, cols["decision_time"], clocks), cache, record(r))
            pages.write()
            print(y, s, len(pages.ids), len(pages.pages), flush=True)
    frame = pd.DataFrame(pages.rows)
    trades = frame[frame.livre.eq("trades")]
    assert set(df.id) == set(trades.id) and len(trades) == len(df)
    assert len(frame) == len(df) + 4 and sum(x["episodes"] for x in pages.pages) == len(frame)
    csv(LOTS / "correspondance.csv", frame)
    csv(LOTS / "lots.csv", pd.DataFrame(pages.pages))
    csv(LOTS / "selection.csv", pd.DataFrame(report))
    summary = {
        "positions": len(trades),
        "absentes": len(df) - len(trades),
        "abstentions": len(frame) - len(trades),
        "lots": len(pages.pages),
        "episodes": len(frame),
        "bougies": sum(x["bougies"] for x in pages.pages),
        "octets": sum(x["octets"] for x in pages.pages),
        "par_unite": frame.tf.value_counts().to_dict(),
        "couverture": report,
    }
    save(OUT / "counts.json", summary)
    scan = frame[["lot", "numero", "id", "scenario", "tf", "decision"]].values.tolist()
    html = PROFILE.read_text(encoding="utf8").replace(
        "@@INDEX@@",
        enc([json.loads((OUT / "counts.json").read_bytes()), pages.pages, scan])
        .decode()
        .replace("<", "\\u003c"),
    )
    atomic(LOTS / "index.html", lambda p: p.write_text(html, encoding="utf8"))


def record(r):
    return {
        "annee": r.year,
        "graine": r.seed,
        "scenario": r.name,
        "ligne": int(r.id.split("-")[-1]),
        "decision": iso(r.decision_time),
        "livre": "trades",
    }


def main():
    inputs = [
        BOOK,
        Path(__file__),
        Path(__file__).with_name("common.py"),
        PROFILE,
        Path("ATELIER_VOL25.html"),
        R / "bars.parquet",
        R / "native/M15_ohlc.npy",
        R / "native/M15_edges.npy",
    ]
    for y in YEARS:
        for s in SEEDS:
            inputs.extend([trade_path(y, s), score_path(y, s)])
    with Campaign(OUT) as c:
        c.stage("lots", generate, inputs=inputs, outputs=[LOTS, OUT / "counts.json"])
    print((OUT / "counts.json").read_text())


if __name__ == "__main__":
    main()
