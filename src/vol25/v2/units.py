"""Contrôle des unités et calendrier admissible pour le Volatility 25 (1s)."""

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from vol25.core import RESERVED, save
from vol25.data import OHLC, SYMBOL, _bounds, _read, _valid, aggregate, discover, load_m1


def _decimal(value):
    val = Decimal(str(value))
    if not val.is_finite():
        raise ValueError("Prix non fini")
    return val


@dataclass(frozen=True)
class Grid:
    """step est le quantum numérique de stockage. Le contrat a un pas distinct."""

    unit: str = "price_units"
    step: Decimal = Decimal("0.01")
    point: Decimal | None = None
    trade_tick_size: Decimal | None = None

    def __post_init__(self):
        if self.unit not in ("price_units", "mt5_points"):
            raise ValueError("Unité non gérée")
        for field in ("step", "point", "trade_tick_size"):
            val = getattr(self, field)
            if val is not None:
                val = _decimal(val)
                if val <= 0:
                    raise ValueError("Unité non positive")
                object.__setattr__(self, field, val)
        if self.unit == "mt5_points" and self.point is None:
            raise ValueError("Point du contrat MT5 absent")
        self.level(1)
        if self.trade_tick_size is not None:
            self.encode(self.trade_tick_size)

    def encode(self, value):
        x = _decimal(value) / self.step
        if x != x.to_integral_value():
            raise ValueError("Précision de grille insuffisante")
        return int(x)

    def quote(self, price):
        n = self.encode(price)
        if self.trade_tick_size is not None and n % self.encode(self.trade_tick_size):
            raise ValueError("Prix hors du pas négociable")
        return n

    def level(self, value=16000):
        return self.encode(_decimal(value) * (self.point if self.unit == "mt5_points" else 1))

    def eligible(self, start, end, side=1, threshold=16000):
        if side not in (-1, 1):
            raise ValueError("Direction attendue ±1")
        return side * (self.quote(end) - self.quote(start)) > self.level(threshold)

    def statistics(self, start, end, side=1, atr=None):
        if side not in (-1, 1) or _decimal(start) <= 0:
            raise ValueError("Prix ou sens invalide")
        delta = (self.quote(end) - self.quote(start)) * side * self.step
        return {
            "start": float(start),
            "end": float(end),
            "price_units": float(delta),
            "mt5_points": float(delta / self.point) if self.point is not None else None,
            "pct": float(100 * delta / _decimal(start)),
            "atr": float(delta / _decimal(atr)) if atr is not None and _decimal(atr) > 0 else None,
            "eligible": self.eligible(start, end, side),
        }


def exact(values, steps=100):
    """Échoue si la grille n'explique pas les nombres binaires à 4 ULP près."""
    x = np.asarray(values, dtype=np.float64) * steps
    if not np.isfinite(x).all() or np.any(np.abs(x) > 2**51):
        raise ValueError("Prix hors plage de conversion exacte")
    z = np.rint(x)
    if np.any(np.abs(x - z) > 4 * np.spacing(np.abs(x))):
        raise ValueError("Prix non aligné sur la grille de stockage")
    return z.astype(np.int64)


def ticks(path, start=0, end=RESERVED):
    """Ingestion locale de Bid/Ask MT5 ordonnés par time_msc Unix, borne droite exclue."""
    if not 0 <= start < end <= RESERVED:
        raise ValueError("Période de ticks interdite")
    t = pq.read_table(
        path,
        columns=["symbol", "time_msc", "bid", "ask"],
        use_threads=False,
        filters=[("time_msc", ">=", start * 1000), ("time_msc", "<", end * 1000)],
    ).to_pandas()
    if (
        not t.symbol.eq(SYMBOL).all()
        or not pd.api.types.is_integer_dtype(t.time_msc)
        or not t.time_msc.is_monotonic_increasing
        or not t.bid.gt(0).all()
        or not t.ask.ge(t.bid).all()
        or not np.isfinite(t[["bid", "ask"]]).all(axis=None)
    ):
        raise ValueError("Ticks incohérents")
    return t.reset_index(drop=True)


def audit(root="Data", out="artifacts/v2_16000/native"):
    files, ignored = discover(root)
    bars = load_m1(root, end=RESERVED)
    if bars.empty:
        raise ValueError("Aucune ouverture M1 admissible")
    t = bars.time.to_numpy()
    x = bars[list(OHLC)].to_numpy()
    ints = exact(x)
    quantum = np.gcd.reduce(np.abs(ints - ints[0, 0]).ravel())
    breaks = np.diff(t) // 60 - 1
    info = {
        "symbol": SYMBOL,
        "symbol_from": "nom du fichier",
        "locked_from": RESERVED,
        "unit": "price_units",
        "provisional": True,
        "storage_step": 0.01,
        "digits": None,
        "point": None,
        "trade_tick_size": None,
        "mt5_points": "conversion bloquée en l’absence de contrat",
        "max_abs_roundoff_cents": float(np.max(np.abs(x * 100 - ints))),
        "grid_gcd_cents": int(quantum),
        "M1": len(t),
        "first": t[0],
        "last": t[-1],
        "gaps": int((breaks > 0).sum()),
        "max_missing_minutes": int(breaks.max(initial=0)),
        "missing_minutes": int(breaks.sum()),
        "ignored": ignored,
        "ticks": None,
        "scales": {},
    }
    if "spread" in bars and bars.spread.notna().any():
        info["raw_spread_quantiles"] = bars.spread.quantile([0.0, 0.5, 1.0]).tolist()
    for name, paths in files.items():
        # Un calendrier W1 qui déborde en 2025 est écarté dès le scan.
        left, right = _bounds(np.array([RESERVED - 60]), name)
        cutoff = RESERVED if right[0] <= RESERVED else int(left[0])
        obs = pd.concat([_read(p, [("time", "<", cutoff)]) for p in paths], ignore_index=True)
        stamps = obs.time.to_numpy()
        dupe = obs.time.duplicated(keep=False)
        starts, ends = _bounds(stamps, name)
        ok = ~dupe & _valid(obs) & (starts == stamps) & (ends <= RESERVED)
        mismatch = 0
        if "datetime" in obs:
            aligned = pd.to_datetime(stamps, unit="s", utc=True) == obs.datetime
            mismatch = int((~aligned).sum())
            ok &= aligned
        raw = obs.loc[ok].set_index("time")[list(OHLC)]
        rebuilt = aggregate(bars, name).set_index("time")[list(OHLC)]
        matched = raw.index.intersection(rebuilt.index)
        same = (exact(raw.loc[matched]) == exact(rebuilt.loc[matched])).all(axis=1)
        schema = pq.read_schema(paths[0])
        info["scales"][name] = {
            "paths": [str(p) for p in paths],
            "exclusive_cutoff": cutoff,
            "metadata_keys": [k.decode(errors="replace") for k in (schema.metadata or {})],
            "schema": {k.name: str(k.type) for k in schema},
            "utc_errors": mismatch,
            "out_of_order": int((np.diff(stamps) < 0).sum()),
            "duplicates": int(dupe.sum()),
            "rows": len(obs),
            "rejected": int((~ok).sum()),
            "reproduced": int(same.sum()),
            "disagreements": int((~same).sum()),
            "unreconstructed": len(raw) - len(matched),
            "absent_from_export": len(rebuilt) - len(matched),
        }
    save(Path(out) / "audit.json", info)
    return info
