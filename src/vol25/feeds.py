"""Cotations publiques en lecture seule, démarrage explicite, aucune clé ni ordre."""

import json
import math
import time
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from .data import MAIN_SCALES, SYMBOL, FeatureStream

URL = "wss://api.derivws.com/trading/v1/options/ws/public"


@dataclass(frozen=True)
class Quote:
    epoch_ms: int
    price: float
    received_ns: int
    source: str
    fresh: bool
    recovered: bool = False
    ask: float | None = None


class Cursor:
    """Déduplication des reprises inclusives, y compris plusieurs prix dans une ms."""

    def __init__(self, max_age_s=5.0, clock=time.time):
        self.last_ms = None
        self.at_last = set()
        self.max_age_s = max_age_s
        self.clock = clock
        self.duplicates = 0

    def ingest(self, epoch_ms, price, received_ns, source, *, recovered=False, ask=None):
        if not math.isfinite(epoch_ms) or epoch_ms < 0 or int(epoch_ms) != epoch_ms:
            raise ValueError("Horodatage en millisecondes non valide")
        if not math.isfinite(price) or price <= 0:
            raise ValueError("Prix non valide")
        if ask is not None and (not math.isfinite(ask) or ask < price):
            raise ValueError("Ask non valide")
        age = self.clock() - epoch_ms / 1000
        if age < -1.0:
            raise ValueError("Décalage d'horloge vers le futur")
        key = (price, ask)
        if self.last_ms is not None and (
            epoch_ms < self.last_ms or (epoch_ms == self.last_ms and key in self.at_last)
        ):
            self.duplicates += 1
            return None
        if self.last_ms != epoch_ms:
            self.at_last.clear()
        self.last_ms = epoch_ms
        self.at_last.add(key)
        return Quote(epoch_ms, price, received_ns, source, age <= self.max_age_s, recovered, ask)


def _receive(ws):
    raw = ws.recv(timeout=10.0)
    now = time.perf_counter_ns()
    msg = json.loads(raw)
    if "error" in msg:
        raise ValueError(f"Refus Deriv {msg['error'].get('code')}")
    return msg, now


def _subscription(ws, cursor, backfill_s):
    ws.send(json.dumps({"active_symbols": "brief"}))
    msg, _ = _receive(ws)
    symbols = [
        row.get("underlying_symbol", row.get("symbol"))
        for row in msg.get("active_symbols", [])
        if row.get("underlying_symbol_name", row.get("display_name")) == SYMBOL
    ]
    if len(symbols) != 1 or not symbols[0]:
        raise ValueError("Produit 1s absent ou ambigu")
    symbol = symbols[0]
    if cursor.last_ms is None:
        request = {"ticks": symbol, "subscribe": 1}
    else:
        start = cursor.last_ms // 1000
        if cursor.clock() - start > backfill_s:
            raise ValueError("Rupture trop longue pour un rattrapage borné")
        request = {
            "ticks_history": symbol,
            "subscribe": 1,
            "start": start,
            "count": backfill_s + 2,
            "end": "latest",
            "style": "ticks",
        }
    ws.send(json.dumps(request))
    while True:
        msg, received = _receive(ws)
        if msg.get("msg_type") == "history":
            history = msg["history"]
            ticks = zip(history["times"], history["prices"], strict=True)
            recovered = True
        elif msg.get("msg_type") == "tick":
            tick = msg["tick"]
            if tick.get("symbol", symbol) != symbol:
                raise ValueError("Symbole inattendu")
            ticks = [(tick["epoch"], tick["quote"])]
            recovered = False
        else:
            continue
        for sec, price in ticks:
            epoch = int(sec) * 1000
            if cursor.last_ms is not None and epoch - cursor.last_ms > 1000:
                # Procéder au rattrapage. Aucune interpolation d'une seconde.
                raise ConnectionError("Séquence Deriv incomplète")
            q = cursor.ingest(epoch, float(price), received, "deriv_quote", recovered=recovered)
            if q is not None:
                yield q
                if not q.fresh and not q.recovered:
                    raise ConnectionError("Flux Deriv périmé")


def deriv_quotes(
    *, enabled=False, connect=None, cursor=None, retries=3, backfill_s=600, wait=time.sleep
):
    """Flux opt-in avec nombre total de reconnexions borné et rattrapage des seules interruptions."""
    if not enabled:
        raise PermissionError("Le suivi externe requiert enabled=True")
    from websockets.exceptions import ConnectionClosed

    if connect is None:
        from websockets.sync.client import connect
    cursor = cursor or Cursor()
    for attempt in range(retries + 1):
        try:
            with connect(URL, open_timeout=10, close_timeout=3) as ws:
                yield from _subscription(ws, cursor, backfill_s)
        except (OSError, ConnectionClosed):
            if attempt >= retries:
                raise
            wait(min(2**attempt, 10))


def mt5_quotes(*, enabled=False, client=None, cursor=None, retries=3, backfill_s=600, wait=time.sleep):
    """Sur le poste du terminal MT5, sans appel d'ordre et sans secret."""
    if not enabled:
        raise PermissionError("Le suivi externe requiert enabled=True")
    if client is None:
        import MetaTrader5 as client
    cursor = cursor or Cursor()
    for attempt in range(retries + 1):
        try:
            if not client.initialize():
                raise ConnectionError("Terminal indisponible")
            if client.symbol_info(SYMBOL) is None:
                raise ValueError("Symbole MT5 1s non confirmé")
            since = cursor.clock() - 1 if cursor.last_ms is None else cursor.last_ms / 1000
            while True:
                end = cursor.clock()
                if end - since > backfill_s:
                    raise ValueError("Rupture MT5 trop longue")
                ticks = client.copy_ticks_range(
                    SYMBOL,
                    datetime.fromtimestamp(since, UTC),
                    datetime.fromtimestamp(end, UTC),
                    client.COPY_TICKS_ALL,
                )
                received = time.perf_counter_ns()
                if ticks is None:
                    raise ConnectionError("Lecture MT5 indisponible")
                for tick in ticks:
                    q = cursor.ingest(
                        int(tick["time_msc"]),
                        float(tick["bid"]),
                        received,
                        "mt5_bid",
                        ask=float(tick["ask"]),
                        recovered=end - tick["time_msc"] / 1000 > 1.5,
                    )
                    if q is not None:
                        since = q.epoch_ms / 1000
                        yield q
                if end - since > cursor.max_age_s:
                    raise ConnectionError("Flux MT5 périmé")
                wait(0.25)
        except OSError:
            if attempt >= retries:
                raise
            wait(min(2**attempt, 10))
        finally:
            client.shutdown()


class MinuteDecisions:
    """Publie après constat de la frontière, seulement sur flux frais et continu."""

    def __init__(self, decide, scales=MAIN_SCALES, partial=False):
        self.stream = FeatureStream(scales, partial)
        self.decide = decide
        self.latencies = []
        self.buffer = []
        self.source = None
        self.missing_minutes = 0

    def append(self, q):
        if self.source is None:
            self.source = q.source
        if q.source != self.source:
            raise ValueError("Mélange entre flux de prix")
        if self.buffer and q.epoch_ms < self.buffer[-1].epoch_ms:
            raise ValueError("Tick désordonné")
        if not self.buffer or self.buffer[0].epoch_ms // 60000 == q.epoch_ms // 60000:
            self.buffer.append(q)
            return None
        prior = self.buffer
        self.buffer = [q]
        opening = prior[0].epoch_ms // 60000 * 60
        # Hypothèse de cadence 1s vérifiée pour chaque minute publiée.
        if len({p.epoch_ms // 1000 for p in prior}) != 60:
            self.missing_minutes += 1
            return None
        values = [p.price for p in prior]
        frame = pd.DataFrame(
            [
                {
                    "time": opening,
                    "open": values[0],
                    "high": max(values),
                    "low": min(values),
                    "close": values[-1],
                    "tick_volume": len(prior),
                }
            ]
        )
        features = self.stream.update(frame)
        if q.recovered or not q.fresh or q.epoch_ms // 1000 != opening + 60:
            return None
        decision = self.decide(features)
        self.latencies.append((time.perf_counter_ns() - q.received_ns) / 1e6)
        return {
            "open_time": opening,
            "close_time": opening + 60,
            "available_at_ms": q.epoch_ms,
            "source": q.source,
            "decision": decision,
            "latency_ms": self.latencies[-1],
        }

    def latency(self):
        report = {"count": len(self.latencies)}
        for p in (50, 95, 99):
            report[f"p{p}_ms"] = float(np.percentile(self.latencies, p)) if self.latencies else None
        return report


def _demo_rule(features):
    row = features.iloc[-1]
    if row.M1_ret > 0 and row.M5_ret > 0:
        return 1
    if row.M1_ret < 0 and row.M5_ret < 0:
        return -1
    return 0


def benchmark(n=1000, seed=31):
    """Rejoue n+1 minutes synthétiques, vérifie les décisions et isole la première."""
    from .data import features

    vals = 1000 + np.cumsum(np.random.default_rng(seed).normal(size=60 * (n + 1) + 1) * 0.05)
    engine = MinuteDecisions(_demo_rule)
    pred = []
    for s, p in enumerate(vals):
        out = engine.append(Quote(s * 1000, p, time.perf_counter_ns(), "offline", True))
        if out is not None:
            pred.append(out["decision"])
    v = vals[:-1].reshape(-1, 60)
    df = pd.DataFrame(
        {
            "open": v[:, 0],
            "close": v[:, -1],
            "high": v.max(1),
            "low": v.min(1),
            "time": np.arange(len(v)) * 60,
        }
    )
    f = features(df)
    expected = ((f.M1_ret > 0) & (f.M5_ret > 0)).astype(int) - ((f.M1_ret < 0) & (f.M5_ret < 0)).astype(
        int
    )
    np.testing.assert_array_equal(expected, pred)
    cold = engine.latencies.pop(0)
    return {"seed": seed, "parity": True, "warm": engine.latency(), "first_ms": cold}


def main():
    import argparse
    import contextlib

    cli = argparse.ArgumentParser(description="Suivi local en lecture seule")
    cli.add_argument("--source", choices=("synthetic", "deriv", "mt5"), default="synthetic")
    cli.add_argument("--external", action="store_true", help="Permet la connexion à la source choisie")
    cli.add_argument("--minutes", type=int, default=10)
    args = cli.parse_args()
    if args.minutes < 1:
        cli.error("Durée invalide")
    if args.source == "synthetic":
        print(json.dumps(benchmark(n=args.minutes), indent=2))
        return
    if not args.external:
        cli.error("Le suivi externe requiert --external")
    engine = MinuteDecisions(_demo_rule)
    feed = deriv_quotes if args.source == "deriv" else mt5_quotes
    start = time.monotonic()
    with contextlib.closing(feed(enabled=True)) as stream:
        for q in stream:
            decision = engine.append(q)
            if decision is not None:
                print(json.dumps(decision), flush=True)
            if time.monotonic() - start >= args.minutes * 60:
                break
    print(json.dumps(engine.latency()))


if __name__ == "__main__":
    main()
