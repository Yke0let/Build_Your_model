"""Moteur local de paniers. Temps UTC en secondes et prix comparés en centièmes.

Les décisions, demandes, exécutions, lignes, flux et transitions sont conservés
séparément. La règle de décision ne reçoit pas d’observation postérieure.
"""

from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from vol25.core import RESERVED, save

H4 = 14400
DAY = 86400
TARGET = 1_600_000
POLICIES = ("SI", "SM", "FI", "FM", "NI", "NM", "NE", "SE", "FE")


def validate_registry(plan):
    """Registre gelé, comparaisons signées et neuf cellules réellement distinctes."""
    names = plan["primary"] + plan["controls"]
    if (
        len(names) != 9
        or set(names) != {a + b for a in "SFN" for b in "IME"}
        or set(plan["primary"]) != set(POLICIES[:4])
        or sorted(plan["sides"]) != ["buy", "sell"]
        or plan["simulation_only"] is not True
        or plan["exclusive_end_utc"] != "2025-01-01T00:00:00Z"
        or plan["threshold"] != {"value": 16000, "operator": ">", "unit": "price_units"}
        or plan["reference_target"] != {"adverse_gte": 8000, "horizon_days": 14}
        or plan["primary_contrasts"]
        != {
            "flexible_minus_strict": {"FI": 0.5, "FM": 0.5, "SI": -0.5, "SM": -0.5},
            "inversion_minus_hold": {"SI": 0.5, "FI": 0.5, "SM": -0.5, "FM": -0.5},
            "interaction": {"FI": 1, "SI": -1, "FM": -1, "SM": 1},
        }
    ):
        raise ValueError("Registre V3 non conforme")
    return tuple(names)


def cents(price):
    """Arrondi uniquement des erreurs binaires, pas de niveaux sous le centième."""
    raw = float(price) * 100.0
    if not math.isfinite(raw) or abs(raw - round(raw)) > 1e-5:
        raise ValueError("Prix hors grille")
    return round(raw)


def crossed(entry, price, side):
    if side not in (-1, 1):
        raise ValueError("Sens inconnu")
    return side * (cents(price) - cents(entry)) > TARGET


@dataclass(frozen=True)
class Config:
    policy: str
    mode: str = "normal"
    latency: int = 1
    spread: float = 100.0
    slippage: float = 0.0
    commission: float = 0.0
    carry: float = 0.0
    threshold: float = 0.33
    qty: float = 0.25
    qty_by_year: dict | None = None
    skip_add: int | None = None
    force_add: int | None = None
    max_loss: float = 8000.0
    max_drawdown: float = 12000.0
    shock: float = 8000.0
    max_days: int = 42
    max_lines: int = 4
    spacing: int = 2

    def __post_init__(self):
        if self.qty_by_year is not None:
            schedule = {str(int(k)): float(v) for k, v in self.qty_by_year.items()}
            if not self.policy.startswith("N") or any(not 0 < v <= 1 for v in schedule.values()):
                raise ValueError("Dimension annuelle réservée au témoin à ligne unique")
            object.__setattr__(self, "qty_by_year", schedule)
        if self.policy not in POLICIES:
            raise ValueError("Politique V3 inconnue")
        if self.mode not in (
            "normal",
            "flat",
            "unfiltered",
            "delay",
            "calendar",
            "resume",
            "winning",
            "reduce",
            "lower",
            "h4",
            "trailing",
        ):
            raise ValueError("Variante V3 inconnue")
        if self.latency not in (1, 2, 5) or not 0 < self.qty <= 1 or not 0 <= self.threshold <= 1:
            raise ValueError("Latence, exposition ou seuil invalide")
        if any(
            not math.isfinite(v) or v <= 0
            for v in (
                self.max_loss,
                self.max_drawdown,
                self.max_days,
                self.max_lines,
                self.shock,
                self.spacing,
            )
        ):
            raise ValueError("Limite de risque invalide")
        if any(
            not math.isfinite(v) or v < 0
            for v in (self.spread, self.slippage, self.commission, self.carry)
        ):
            raise ValueError("Coût invalide")

    @property
    def cost(self):
        return self.spread + self.slippage * 2 + self.commission

    def size(self, t):
        return self.qty_by_year.get(_date(t)[:4], self.qty) if self.qty_by_year else self.qty


@dataclass(frozen=True)
class Tape:
    times: np.ndarray
    prices: np.ndarray
    # index de la M1 clôturée, drapeau trou suivant, signal de marché éventuel
    ends: np.ndarray
    signals: dict[int, dict]
    fingerprint: str


def prepare(bars, signals):
    ts = np.ascontiguousarray(bars.time.to_numpy(np.int64))
    if (
        not len(ts)
        or not np.array_equal(ts, bars.time)
        or ts[-1] + 60 >= RESERVED
        or (np.diff(ts) <= 0).any()
        or (ts % 60).any()
    ):
        raise ValueError("Grille M1 hors périmètre")
    a = bars[["open", "high", "low", "close"]].to_numpy(float)
    p = np.rint(100 * a).astype(np.int64)
    if (
        not np.isfinite(a).all()
        or np.max(np.abs(100 * a - p)) > 1e-5
        or (p <= 0).any()
        or (p[:, 1] < np.maximum(p[:, 0], p[:, 3])).any()
        or (p[:, 2] > np.minimum(p[:, 0], p[:, 3])).any()
    ):
        raise ValueError("Prix M1 invalide")
    st = signals.t.to_numpy(np.int64)
    indices = np.searchsorted(ts, st - 60)
    if len(st) and (
        not np.array_equal(st, signals.t)
        or st[-1] >= RESERVED
        or (np.diff(st) <= 0).any()
        or indices.max() >= len(ts)
        or not np.array_equal(ts[indices] + 60, st)
    ):
        raise ValueError("Signal sans clôture valide ou doublon")
    if (
        not signals[["signal", "local", "trend", "continuation", "resume", "lower"]]
        .isin([-1, 0, 1])
        .all()
        .all()
    ):
        raise ValueError("Direction invalide")
    for name in ("p_up", "p_down"):
        if not signals[name].dropna().between(0, 1).all():
            raise ValueError("Probabilité invalide")
    obs = {}
    for j, row in zip(indices, signals.to_dict("records"), strict=True):
        obs[int(j)] = {k: v if pd.notna(v) else None for k, v in row.items()}
    stops = np.flatnonzero((np.diff(ts) != 60) | ((ts[1:] // DAY) != (ts[:-1] // DAY)))
    ends = np.unique(np.r_[indices, stops, len(ts) - 1])
    h = hashlib.sha256()
    p = np.ascontiguousarray(p)
    for values in (ts, p, pd.util.hash_pandas_object(signals, index=False).to_numpy()):
        h.update(values)
    return Tape(ts, p, ends, obs, h.hexdigest())


@dataclass
class State:
    seq: int = 0
    order_id: int = 0
    basket_id: int = 0
    line_id: int = 0
    transition_id: int = 0
    side: int = 0
    current: dict = field(default_factory=dict)
    positions: list = field(default_factory=list)
    pending: dict = field(default_factory=dict)
    exit: dict = field(default_factory=dict)
    last_signal: int = 0
    last_cont: int = 0
    last_resume: int = 0
    suspended: bool = False
    last_alert: bool = False
    last_fill: int = 0
    realized: float = 0.0
    equity: float = 0.0
    top: float = 0.0
    last_time: int = 0
    last_price: int = 0
    day: dict = field(default_factory=dict)

    @property
    def qty(self):
        return sum(x["qty"] for x in self.positions)

    @property
    def avg(self):
        return (
            sum(x["entry_price"] * x["qty"] for x in self.positions) / self.qty
            if self.positions
            else None
        )

    @property
    def net(self):
        return self.equity - self.current["opening"] if self.current else 0.0


def _fee(cfg, qty, start, now):
    return qty * (cfg.cost + cfg.carry * (now - start) / DAY)


def _side(row, key, d):
    return row[key + ("_up" if d > 0 else "_down")] if d else None


def _gate(p, cfg):
    return p is not None and math.isfinite(p) and p > cfg.threshold


def _action(d, add=False):
    return ("ADD_" if add else "") + ("BUY" if d > 0 else "SELL")


def _date(t):
    return str(np.datetime64(int(t), "s").astype("datetime64[D]"))


class Engine:
    """État d'un seul portefeuille. Aucun accès au catalogue des résultats."""

    def __init__(self, tape, cfg, callback=None, *, fast=True, record=True):
        self.tape = tape
        self.cfg = cfg
        self.callback = callback
        self.fast = fast
        self.record = record
        self.s = State()
        self.out = {k: [] for k in ("daily", "decisions", "orders", "lines", "baskets", "transitions")}
        self.candidates = []
        self.track = False
        self.override = None
        self.rejoin = None
        self.rejoined = None
        self.max_dd = 0.0
        self.first = None

    def _day(self, t):
        s = self.s
        day = t // DAY * DAY
        if not s.day:
            s.day = {
                "day": day,
                "start_value": s.equity,
                "realized_start": s.realized,
                "fees": 0.0,
                "exposure": 0.0,
                "minutes": 0,
                "drawdown": 0.0,
                "traded": False,
            }
        if day != s.day["day"]:
            self._end_day()
            self._day(t)

    def _end_day(self):
        s = self.s
        a = s.day
        if not a:
            return
        if self.record:
            d = _date(a["day"])
            realized = s.realized - a.pop("realized_start")
            net = s.equity - a["start_value"]
            self.out["daily"].append(
                dict(
                    **a,
                    date=d,
                    fold=int(d[:4]),
                    end_value=s.equity,
                    realized=realized,
                    net=net,
                    latent=net - realized,
                    complete=a["minutes"] == 1440,
                )
            )
        s.day = {}

    def _mark(self, value):
        s = self.s
        s.equity = value
        s.top = max(s.top, value)
        dd = s.top - value
        s.day["drawdown"] = max(s.day["drawdown"], dd)
        self.max_dd = max(self.max_dd, dd)
        if s.current:
            q = s.current
            q["peak"] = max(q["peak"], s.net)
            q["drawdown"] = max(q["drawdown"], q["peak"] - s.net)

    def _carry(self, dt):
        if not self.s.side or dt <= 0:
            return
        s = self.s
        exposure = s.qty * dt / 60
        s.day["exposure"] += exposure
        s.day["fees"] += exposure * self.cfg.carry / 1440
        s.current["exposure"] += exposure

    def _segment(self, a, b):
        """M1 a à b inclus, quantité inchangée. Valorisation à chaque clôture."""
        if b < a:
            return
        s = self.s
        ts = self.tape.times
        p = self.tape.prices
        s.day["minutes"] += b + 1 - a
        s.last_time = int(ts[b]) + 60
        s.last_price = int(p[b, 3])
        if not s.side:
            # Même à plat, le capital peut rester sous son sommet passé.
            s.day["drawdown"] = max(s.day["drawdown"], s.top - s.equity)
            return
        self._carry((b + 1 - a) * 60)
        if not self.fast or a == b:
            for j in range(a, b + 1):
                val = s.realized
                for x in s.positions:
                    high = int(p[j, 1 if s.side == 1 else 2])
                    low = int(p[j, 2 if s.side == 1 else 1])
                    x["mfe"] = max(x["mfe"], s.side * (high - x["entry_cents"]) / 100)
                    x["mae"] = max(x["mae"], s.side * (x["entry_cents"] - low) / 100)
                    val += s.side * (int(p[j, 3]) - x["entry_cents"]) * x["qty"] / 100 - _fee(
                        self.cfg, x["qty"], x["fill_time"], int(ts[j]) + 60
                    )
                self._mark(val)
            return
        # L'accélération ne change ni l'ordre ni les seuils en centièmes.
        d = s.side
        q = s.current
        window = p[a : b + 1]
        high = int(window[:, 1].max() if d == 1 else window[:, 2].min())
        low = int(window[:, 2].min() if d == 1 else window[:, 1].max())
        values = np.full(len(window), s.realized)
        for x in s.positions:
            price = x["entry_cents"]
            x["mfe"] = max(x["mfe"], d * (high - price) / 100)
            x["mae"] = max(x["mae"], d * (price - low) / 100)
            fee = (
                _fee(self.cfg, x["qty"], x["fill_time"], ts[a : b + 1] + 60)
                if self.cfg.carry
                else self.cfg.cost * x["qty"]
            )
            values += d * (window[:, 3] - price) * x["qty"] / 100 - fee
        highs = np.maximum.accumulate(values)
        dd = float((np.maximum(s.top, highs) - values).max())
        s.top = max(s.top, float(highs[-1]))
        s.day["drawdown"] = max(s.day["drawdown"], dd)
        self.max_dd = max(self.max_dd, dd)
        q["drawdown"] = max(
            q["drawdown"], float((np.maximum(q["opening"] + q["peak"], highs) - values).max())
        )
        q["peak"] = max(q["peak"], float(highs[-1]) - q["opening"])
        s.equity = float(values[-1])

    def _cancel(self, reason, t):
        if not self.s.pending:
            return
        order = self.s.pending
        order.update(status="cancelled", cancel_reason=reason, cancel_time=t)
        self.s.pending = {}

    def _request(self, t, action, reason, d, transition_id=None):
        s = self.s
        if s.pending:
            if action not in ("REDUCE", "CLOSE_ALL"):
                raise ValueError("Ordre déjà en attente")
            self._cancel("superseded", t)
        s.order_id += 1
        qty = (
            s.qty
            if action == "CLOSE_ALL"
            else s.positions[-1]["qty"]
            if action == "REDUCE"
            else self.cfg.size(t)
        )
        order = {
            "order_id": s.order_id,
            "basket_id": s.basket_id + (not s.side),
            "action": action,
            "reason": reason,
            "side": d,
            "t": t,
            "send_time": t,
            "due": t + self.cfg.latency * 60,
            "fill_time": None,
            "price": None,
            "qty": qty,
            "fees": 0.0,
            "status": "pending",
            "transition_id": transition_id,
            "execution": _action(-d if action in ("REDUCE", "CLOSE_ALL") else d),
        }
        s.pending = order
        if self.record:
            self.out["orders"].append(order)
        return order["order_id"]

    def _entry(self, o, t, price):
        s = self.s
        d = o["side"]
        if s.side and s.side != d:
            raise ValueError("Couverture interdite")
        if not s.side:
            s.basket_id += 1
            s.side = d
            s.current = {
                "basket_id": s.basket_id,
                "side": d,
                "opening": s.realized,
                "fill_time": t,
                "adds": 0,
                "peak": 0.0,
                "drawdown": 0.0,
                "gross": 0.0,
                "fees": 0.0,
                "net": 0.0,
                "exposure": 0.0,
                "transition_id": o["transition_id"],
            }
            s.suspended = False
            s.last_alert = False
            s.exit = {}
        else:
            s.current["adds"] += 1
        s.last_fill = t
        s.line_id += 1
        s.positions.append(
            {
                "basket_id": s.basket_id,
                "line_id": s.line_id,
                "order_id": o["order_id"],
                "action": o["action"],
                "t": o["t"],
                "fill_time": t,
                "side": d,
                "qty": o["qty"],
                "entry_price": price / 100,
                "entry_cents": price,
                "mfe": 0.0,
                "mae": 0.0,
            }
        )
        fee = o["qty"] * self.cfg.cost
        s.day["fees"] += fee
        o["fees"] = fee
        if s.qty > 1 + 1e-12 or len(s.positions) > self.cfg.max_lines:
            raise AssertionError("Plafond dépassé")
        val = s.realized + sum(
            d * (price - x["entry_cents"]) * x["qty"] / 100 - _fee(self.cfg, x["qty"], x["fill_time"], t)
            for x in s.positions
        )
        self._mark(val)

    def _liquidate(self, o, t, price):
        s = self.s
        if not s.side:
            raise ValueError("Aucun panier à clôturer")
        q = s.current
        closing = s.positions[-1:] if o["action"] == "REDUCE" else s.positions
        for x in closing:
            favorable = s.side * (price - x["entry_cents"]) / 100
            x.update(
                exit_time=t,
                exit_price=price / 100,
                reason=o["reason"],
                exit_order_id=o["order_id"],
                gross=favorable * x["qty"],
                fees=_fee(self.cfg, x["qty"], x["fill_time"], t),
                mfe=max(x["mfe"], favorable),
                mae=max(x["mae"], -favorable),
            )
            x["net"] = x["gross"] - x["fees"]
            x["given_back"] = x["mfe"] * x["qty"] - x["gross"]
            x["crossed"] = x["mfe"] > 16000
            s.realized += x["net"]
            for k in ("fees", "gross", "net"):
                q[k] += x[k]
            if self.record:
                self.out["lines"].append(x)
        s.positions = s.positions[: -len(closing)]
        val = s.realized + sum(
            s.side * (price - x["entry_cents"]) * x["qty"] / 100
            - _fee(self.cfg, x["qty"], x["fill_time"], t)
            for x in s.positions
        )
        self._mark(val)
        if s.positions:
            return
        reason = o["reason"]
        q.update(exit_time=t, reason=reason, given_back=q["peak"] - q["net"])
        if self.record:
            self.out["baskets"].append(q)
        s.transition_id += 1
        special = reason == "trend_break" or reason == "local" and o.get("reassess", False)
        variant = o.get("reanalysis")
        if variant == "E":
            special = False
        later = (self.cfg.mode == "delay" or variant in ("delay", "confirm")) and special
        due = o["t"] + 360 if later else t + 60
        s.exit = {
            "transition_id": s.transition_id,
            "basket_id": s.basket_id,
            "side": s.side,
            "t": o["t"],
            "liquidation_time": t,
            "exit_reason": reason,
            "special": special,
            "reanalysis": variant,
            "due": due if reason in ("trend_break", "local") else None,
        }
        s.side = 0
        s.suspended = False
        s.current = {}
        s.last_alert = False
        if s.positions or s.pending:
            raise AssertionError("Reliquat après liquidation")

    def _fill(self, t, price):
        s = self.s
        o = s.pending
        if not o or t != o["due"]:
            raise ValueError("Prix non admissible")
        s.pending = {}
        o.update(fill_time=t, price=price / 100, status="filled")
        s.day["traded"] = True
        if o["action"] in ("CLOSE_ALL", "REDUCE"):
            self._liquidate(o, t, price)
        else:
            self._entry(o, t, price)

    def _emergency(self, t, price, reason):
        self._cancel(reason, t)
        if not self.s.side:
            return
        self._request(t, "CLOSE_ALL", reason, self.s.side)
        self.s.pending["due"] = t
        self.s.pending["accounting"] = True
        self._fill(t, price)

    def _ordinary(self, row, info):
        """Décision pure sur l'information déjà reçue et l'état antérieur."""
        s = self.s
        cfg = self.cfg
        t = int(row["t"])
        d = s.side
        mode = cfg.mode
        sig = row["signal"]
        if mode == "flat":
            return "WAIT", "flat"
        if not d:
            if not sig:
                return "WAIT", "no_signal"
            if sig == s.last_signal:
                return "WAIT", "not_rearmed"
            if s.exit and t <= s.exit["liquidation_time"]:
                return "WAIT", "not_flat_before"
            if info["risk"] > cfg.max_loss:
                return "WAIT", "budget"
            if info["p"] is None:
                return "WAIT", "no_probability"
            if not info["add_filter"]:
                return "WAIT", "below_threshold"
            return _action(sig), "new_signal"
        if s.net <= -cfg.max_loss:
            return "CLOSE_ALL", "loss"
        if info["drawdown"] >= cfg.max_drawdown:
            return "CLOSE_ALL", "drawdown"
        if mode == "trailing" and info["drawdown"] >= 8000:
            return "CLOSE_ALL", "trailing"
        if t - s.current["fill_time"] >= cfg.max_days * DAY:
            return "CLOSE_ALL", "deadline"
        if row["trend"] == -d:
            return "CLOSE_ALL", "trend_break"
        if row["local"] == -d:
            if s.suspended:
                return "HOLD", "suspended"
            if mode == "h4" and not s.last_alert:
                return "HOLD", "need_h4"
            if mode == "lower" and row["lower"] != -d:
                return "HOLD", "need_lower"
            info["alert"] = True
            if mode == "reduce":
                return ("REDUCE", "partial") if len(s.positions) > 1 else ("HOLD", "single_line")
            alt = self.override or cfg.policy[1]
            if self.callback is not None:
                act = self.callback(t, d, dict(info))
                if act not in (None, "HOLD", "CLOSE_ALL"):
                    raise ValueError("Action non admissible")
                if act == "HOLD":
                    alt = "M"
                elif act == "CLOSE_ALL" and alt == "M":
                    alt = "E"
            info["reassess"] = alt == "I"
            return ("HOLD", "correction") if alt == "M" else ("CLOSE_ALL", "local")
        resume = s.suspended and row["resume"] == d
        info["recovered"] = resume
        if s.suspended and not resume:
            return "HOLD", "suspended"
        fresh = (row["continuation"] == d and s.last_cont != d) or resume
        if mode == "calendar":
            fresh = t - s.last_fill >= 6 * H4 - self.cfg.latency * 60
        if mode == "resume":
            fresh = row["resume"] == d and (resume or s.last_resume != d)
        manual = cfg.force_add == t
        if not fresh and not manual:
            return "HOLD", "no_new_continuation"
        info["candidate"] = True
        if t - s.last_fill < cfg.spacing * H4 - cfg.latency * 60:
            return "HOLD", "spacing"
        if len(s.positions) >= cfg.max_lines:
            return "HOLD", "max_lines"
        if s.qty + cfg.size(t) > 1 + 1e-12:
            return "HOLD", "exposure"
        if info["risk"] > cfg.max_loss:
            return "HOLD", "budget"
        if mode == "winning" and s.net <= 0:
            return "HOLD", "not_winning"
        if manual:
            return _action(d, True), "manual"
        if info["edge"] is None or not math.isfinite(info["edge"]):
            return "HOLD", "no_edge"
        if info["edge"] <= 0:
            return "HOLD", "nonpositive_edge"
        info["can_add"] = True
        addition = self.override or cfg.policy[0]
        if cfg.skip_add == t:
            return "HOLD", "omitted"
        if addition == "N":
            return "HOLD", "no_add"
        if addition == "S" and not info["add_filter"]:
            return "HOLD", "no_probability" if info["p"] is None else "below_threshold"
        return _action(d, True), "resumption" if resume else "continuation"

    def _special(self, info):
        s = self.s
        sig = info["signal"]
        if not s.exit["special"]:
            return "WAIT", "wait_ordinary"
        if sig != -s.exit["side"]:
            return "WAIT", "no_opposite"
        if s.exit.get("reanalysis") == "confirm" and info["lower"] != sig:
            return "WAIT", "need_lower"
        if info["risk"] > self.cfg.max_loss:
            return "WAIT", "budget"
        if self.cfg.mode != "unfiltered" and s.exit.get("reanalysis") != "unfiltered":
            if info["p"] is None:
                return "WAIT", "no_probability"
            if not info["add_filter"]:
                return "WAIT", "below_threshold"
        return "REVERSE", "independent_signal"

    def _decide(self, row):
        s = self.s
        cfg = self.cfg
        t = int(row["t"])
        regular = (t % H4) == 0
        if not regular and (not s.exit or s.exit.get("due") != t or s.side):
            return
        d = s.side
        sig = row["signal"]
        test_side = d or (-s.exit["side"] if not regular else sig)
        p = _side(row, "p", test_side)
        info = {
            **row,
            "t": t,
            "event": "ordinary" if regular else "special",
            "side": d,
            "basket_id": s.basket_id if d else None,
            "price": s.last_price / 100,
            "risk": max(0.0, -s.net) + cfg.shock * (s.qty + cfg.size(t)),
            "exposure": s.qty,
            "avg_price": s.avg,
            "realized": s.realized,
            "latent": s.equity - s.realized,
            "equity": s.equity,
            "peak": s.current.get("peak", 0.0),
            "drawdown": s.current.get("peak", 0.0) - s.net,
            "can_add": False,
            "candidate": False,
            "alert": False,
            "recovered": False,
            "reassess": False,
            "add_filter": _gate(p, cfg) if p is not None else None,
            "edge": _side(row, "edge", d or sig),
            "p": p,
            "threshold": cfg.threshold,
            "risk_now": max(0.0, -s.net) + cfg.shock * s.qty,
            "shock_now": cfg.shock * s.qty,
            "shock_projected": cfg.shock * (s.qty + cfg.size(t)),
            "risk_cap": cfg.max_loss,
            "exposure_projected": s.qty + cfg.size(t),
            "fees_open": sum(_fee(cfg, x["qty"], x["fill_time"], t) for x in s.positions),
            "suspended": s.suspended,
            "side_test": test_side,
            "age": (t - s.current["fill_time"]) // 60 if d else 0,
            "lines": len(s.positions),
            "basket_net": s.net,
            "order_id": None,
        }
        action, reason = self._ordinary(row, info) if regular else self._special(info)
        info.update(action=action, reason=reason)
        if self.track and (info["candidate"] or info["alert"] or reason == "trend_break"):
            self.candidates.append((deepcopy(s), info))
        if self.rejoin and regular and not d and t in self.rejoin:
            # À plat, même décision et même signal consommé. Les règles gelées
            # ne dépendent ni du solde absolu ni des identifiants historiques.
            other = self.rejoin[t]
            if other["action"] == action:
                self.rejoined = (t, s.equity - other["equity"])
        if self.first is None:
            self.first = info
        if regular:
            s.last_cont = row["continuation"]
            s.last_resume = row["resume"]
            s.last_alert = bool(d and row["local"] == -d)
            if info["recovered"]:
                s.suspended = False
            if info["alert"] and action in ("HOLD", "REDUCE"):
                s.suspended = True
        else:
            s.exit["due"] = None
        s.last_signal = sig
        transition_id = None
        if not d and s.exit:
            transition_id = s.exit["transition_id"]
        if action not in ("HOLD", "WAIT"):
            info["order_id"] = self._request(t, action, reason, d or sig, transition_id)
            s.pending["reassess"] = info["reassess"]
        if transition_id and self.record:
            self.out["transitions"].append(
                {
                    **s.exit,
                    "decision_time": t,
                    "signal": sig,
                    "motif": row["motif"],
                    "p": p,
                    "threshold": cfg.threshold,
                    "risk": info["risk"],
                    "action": action,
                    "reason": reason,
                    "order_id": info["order_id"],
                    "event": info["event"],
                    "reference": s.last_price / 100,
                    "signal_time": t,
                    "regime": row["regime"],
                    "lower": row["lower"],
                    "flat_equity": s.realized,
                    "new_side": sig if action not in ("WAIT", "HOLD") else None,
                    "horizon_days": 14,
                    "execution": _action(sig) if action not in ("WAIT", "HOLD") else None,
                }
            )
        if self.record:
            self.out["decisions"].append(info)
        self.override = None

    def _bar_range(self, a, b):
        """Dérouler les minutes a..b, en scindant à l'ouverture du prix d'exécution."""
        s = self.s
        ts = self.tape.times
        t = int(ts[a])
        self._day(t)
        if s.last_time and s.last_time < t:
            self._carry(t - s.last_time)
            self._emergency(t, int(self.tape.prices[a, 0]), "gap")
            if s.exit:
                s.exit["due"] = None
            s.last_signal = s.last_cont = s.last_resume = 0
        if s.pending and s.pending["due"] <= ts[b]:
            j = a + (s.pending["due"] - t) // 60
            if j < a:
                raise ValueError("Ordre oublié")
            self._segment(a, j - 1)
            self._fill(int(ts[j]), int(self.tape.prices[j, 0]))
            a = j
        self._segment(a, b)

    def run(self, until=None, *, final=True):
        ts = self.tape.times
        stop = len(ts) - 1 if until is None else int(np.searchsorted(ts, until - 60, side="right")) - 1
        start = self.s.seq
        if start > stop + 1:
            raise ValueError("Instant antérieur à l’état sauvegardé")
        s = self.s
        ends = self.tape.ends
        for raw in ends[np.searchsorted(ends, start) : np.searchsorted(ends, stop, side="right")]:
            end = int(raw)
            self._bar_range(s.seq, end)
            obs = self.tape.signals.get(end)
            if obs:
                self._decide(obs)
            s.seq = end + 1
            if self.rejoined is not None:
                return s.equity
        if s.seq <= stop:
            self._bar_range(s.seq, stop)
            s.seq = stop + 1
        if final and s.seq:
            self._emergency(s.last_time, s.last_price, "boundary")
            self._end_day()
            if s.side or s.pending or abs(s.equity - s.realized) > 1e-6:
                raise AssertionError("État final non soldé")
        return s.equity

    def checkpoint(self, path):
        if self.callback is not None:
            raise ValueError("Sauvegarder séparément l'état du modèle externe")
        save(
            path,
            {
                "config": asdict(self.cfg),
                "data": self.tape.fingerprint,
                "state": asdict(self.s),
                "version": 1,
                "history": self.out,
                "max_dd": self.max_dd,
            },
        )

    def restore(self, path):
        rec = json.loads(Path(path).read_text())
        if (
            rec["version"] != 1
            or rec["data"] != self.tape.fingerprint
            or rec["config"] != asdict(self.cfg)
            or self.callback
        ):
            raise ValueError("Point de reprise incompatible")
        self.out = rec["history"]
        self.s = State(**rec["state"])
        self.max_dd = rec["max_dd"]
        if self.s.pending:
            last = self.out["orders"][-1]
            if last != self.s.pending:
                raise ValueError("Ordre pendant incompatible")
            self.s.pending = last

    def tables(self):
        ts = self.tape.times
        prices = self.tape.prices
        # Enrichissement rétrospectif seulement, exclu des décisions et des points de reprise.
        for line in self.out["lines"]:
            start = int(np.searchsorted(ts, line["exit_time"]))
            limit = min(line["exit_time"] + 7 * DAY, self.s.last_time)
            end = int(np.searchsorted(ts, limit))
            if line["reason"] == "gap":
                end = start
            if start < end and ts[start] == line["exit_time"]:
                breaks = np.flatnonzero(np.diff(ts[start:end]) != 60)
                if len(breaks):
                    end = start + int(breaks[0]) + 1
                peak = prices[start:end, 1].max() if line["side"] == 1 else prices[start:end, 2].min()
                line["post_mfe"] = max(0.0, line["side"] * (int(peak) - line["entry_cents"]) / 100)
                line["post_minutes"] = end - start
            else:
                line["post_mfe"] = None
                line["post_minutes"] = 0
        fills = {o["order_id"]: o for o in self.out["orders"] if o["status"] == "filled"}
        closed = {q["basket_id"]: q for q in self.out["baskets"]}
        for x in self.out["transitions"]:
            o = fills.get(x["order_id"])
            if o:
                new = closed.get(o["basket_id"], {})
                x.update(
                    fill_time=o["fill_time"],
                    entry_price=o["price"],
                    next_basket_id=o["basket_id"],
                    fees=new.get("fees"),
                    net=new.get("net"),
                    delay_minutes=(o["fill_time"] - x["liquidation_time"]) // 60,
                )
        result = {}
        for k, rows in self.out.items():
            df = pd.DataFrame(rows)
            for key in COLUMNS[k].split():
                if key not in df:
                    df[key] = None
            df["policy"] = self.cfg.policy
            result[k] = df
        return result


COLUMNS = {
    "daily": "day date fold start_value end_value net realized latent fees exposure drawdown minutes complete traded",
    "decisions": "t fold event side basket_id signal p_up p_down edge_up edge_down local trend continuation resume lower regime motif price action reason order_id risk exposure avg_price realized latent equity peak drawdown can_add candidate add_filter alert p edge threshold",
    "lines": "basket_id line_id action t fill_time exit_time side qty entry_price exit_price reason gross fees net mfe mae post_mfe given_back",
    "orders": "order_id basket_id action reason side t fill_time price qty fees status execution",
    "baskets": "basket_id side fill_time exit_time adds reason gross fees net peak drawdown exposure",
    "transitions": "transition_id basket_id side t liquidation_time decision_time signal motif p threshold risk action reason fill_time entry_price next_basket_id fees net delay_minutes execution",
}


def simulate(
    bars,
    signals,
    policy,
    *,
    callback=None,
    fast=True,
    checkpoint=None,
    until=None,
    resume=False,
    **options,
):
    """Simulation continue, ou préfixe sans liquidation comptable si until est fourni."""
    tape = bars if isinstance(bars, Tape) else prepare(bars, signals)
    engine = Engine(tape, Config(policy, **options), callback, fast=fast)
    if resume:
        engine.restore(checkpoint)
    engine.run(until, final=until is None)
    if checkpoint is not None:
        engine.checkpoint(checkpoint)
    return engine.tables()


def _fork(main, state, info, branch, *, record):
    """Le préfixe a déjà été valorisé jusqu'à t inclus, la décision reste à prendre."""
    run = Engine(main.tape, main.cfg, fast=main.fast, record=record)
    run.s = deepcopy(state)
    s = run.s
    s.seq = int(np.searchsorted(main.tape.times, info["t"]))
    if s.last_time != info["t"] or s.pending:
        raise AssertionError("Origine non reproductible")
    s.top = s.equity
    run.override = "I" if branch in ("delay", "confirm", "unfiltered") else branch
    run._decide(main.tape.signals[s.seq - 1])
    if not info["candidate"] and s.pending:
        s.pending["reanalysis"] = branch
    return run


def _local(main, state, info, branch):
    t = info["t"]
    run = _fork(main, state, info, branch, record=True)
    limit = t + 7 * DAY
    run.run(limit)
    end = run.s.last_time
    net = run.s.equity - state.equity
    order = next((o for o in run.out["orders"] if o["status"] == "filled"), {})
    ids = [x["basket_id"] for x in run.out["baskets"]]
    closed = run.out["baskets"][0] if ids else {}
    inv = next(
        (
            o
            for o in run.out["orders"]
            if o["status"] == "filled" and o["basket_id"] == state.basket_id + 1
        ),
        {},
    )
    after = next((q for q in run.out["baskets"] if q["basket_id"] == state.basket_id + 1), {})
    reverse = inv.get("action") == "REVERSE"
    adverse = (after["net"] <= 0) if after else None
    signal = next(
        (
            x
            for x in run.out["decisions"]
            if x["event"] == "special" and x["t"] < (inv.get("fill_time") or limit)
        ),
        {},
    )
    kind = "add" if info["candidate"] else "alert" if info["alert"] else "trend"
    cost = sum(x["fees"] for x in run.out["daily"]) - state.day["fees"]
    exposure = sum(x["exposure"] for x in run.out["daily"]) - state.day["exposure"]
    # Évaluer les branches sur les mêmes observations. Distinguer les trous de la censure finale.
    minutes = sum(x["minutes"] for x in run.out["daily"]) - state.day["minutes"]
    out = {
        key: info[key]
        for key in (
            "t",
            "side",
            "fold",
            "regime",
            "motif",
            "basket_id",
            "price",
            "equity",
            "exposure",
            "risk",
            "risk_now",
            "signal",
            "local",
            "trend",
            "lines",
            "avg_price",
            "add_filter",
            "can_add",
            "p",
            "edge",
            "threshold",
            "basket_net",
        )
    }
    out.update(
        kind=kind,
        policy=main.cfg.policy,
        state_id=f"{main.cfg.policy}_{t}",
        branch=branch,
        main_action=info["action"],
        main_reason=info["reason"],
        action=run.first["action"],
        reason=run.first["reason"],
        fill_time=order.get("fill_time")
        if order.get("t") == t and not order.get("accounting")
        else None,
        fee_order=order.get("fees") if order.get("t") == t and not order.get("accounting") else None,
        fees=cost,
        cost=cost,
        qty_minutes=exposure,
        liquidation_time=closed.get("exit_time"),
        reanalysis=signal.get("t"),
        reanalysis_action=signal.get("action"),
        reanalysis_p=signal.get("p"),
        reanalysis_reason=signal.get("reason"),
        next_entry=inv.get("fill_time"),
        next_side=inv.get("side"),
        reverse=reverse,
        useless=adverse if reverse else None,
        delay_minutes=(inv.get("fill_time", end) - closed["exit_time"]) // 60 if closed else None,
        next_net=after.get("net"),
        drawdown=run.max_dd,
        net=net,
        end_time=end,
        censored=end < limit,
        gap=minutes * 60 < end - t,
    )
    return out


def _remove(main, state, info, line, flat, full_replay):
    run = _fork(main, state, info, "N", record=False)
    if not full_replay:
        run.rejoin = flat
    run.run()
    original = main.s.equity
    without = run.s.equity if run.rejoined is None else original + run.rejoined[1]
    return {
        "t": info["t"],
        "policy": main.cfg.policy,
        "side": info["side"],
        "fold": info["fold"],
        "basket_id": line["basket_id"],
        "line_id": line["line_id"],
        "p": info["p"],
        "edge": info["edge"],
        "risk": info["risk"],
        "exposure": info["exposure"],
        "threshold": info["threshold"],
        "regime": info["regime"],
        "add_filter": info["add_filter"],
        "fill_time": line["fill_time"],
        "exit_time": line["exit_time"],
        "qty": line["qty"],
        "entry_price": line["entry_price"],
        "exit_price": line["exit_price"],
        "fees": line["fees"],
        "mfe": line["mfe"],
        "mae": line["mae"],
        "with_net": original,
        "without_fixed": original - line["net"],
        "effect_fixed": line["net"],
        "without_replay": without,
        "effect_replay": original - without,
        "following_effect": original - without - line["net"],
        "rejoined": run.rejoined[0] if run.rejoined else None,
    }


def studies(bars, signals, policy, *, fast=True, full_replay=False, **options):
    """Branches à sept jours et ablations sur toute la trajectoire, jamais agrégées."""
    tape = bars if isinstance(bars, Tape) else prepare(bars, signals)
    main = Engine(tape, Config(policy, **options), fast=fast)
    if main.cfg.mode != "normal" or main.cfg.force_add is not None or main.cfg.skip_add is not None:
        raise ValueError("Les interventions sont hors du registre principal")
    main.track = True
    main.run()
    local = []
    removals = []
    additions = {x["t"]: x for x in main.out["lines"] if x["action"].startswith("ADD_")}
    flat = {x["t"]: x for x in main.out["decisions"] if not x["side"] and x["event"] == "ordinary"}
    for state, info in main.candidates:
        branches = (
            ("S", "F", "N")
            if info["candidate"]
            else (
                ("I", "M", "E", "delay", "confirm", "unfiltered")
                if info["alert"]
                else ("I", "E", "delay", "confirm", "unfiltered")
            )
        )
        rows = {b: _local(main, state, info, b) for b in branches}
        if info["candidate"]:
            if rows["S"]["action"].startswith("ADD") and rows["S"]["action"] != rows["F"]["action"]:
                raise AssertionError("Inclusion de S dans F violée à état commun")
            if info["t"] in additions:
                removals.append(_remove(main, state, info, additions[info["t"]], flat, full_replay))
        keys = {(r["action"], r["reanalysis_action"]) for r in rows.values()}
        baseline = rows["N" if info["candidate"] else "E"]
        for r in rows.values():
            r["divergent"] = len(keys) > 1
            r["difference"] = r["net"] - baseline["net"]
            r["reference_branch"] = baseline["branch"]
            local.append(r)
    if len(removals) != len(additions):
        raise AssertionError("Ablation manquante")
    return {
        "divergences": pd.DataFrame(local)
        if local
        else pd.DataFrame(
            columns=[
                "policy",
                "t",
                "side",
                "fold",
                "basket_id",
                "kind",
                "branch",
                "action",
                "reason",
                "fees",
                "net",
                "drawdown",
                "censored",
                "state_id",
                "divergent",
                "difference",
                "gap",
                "p",
                "edge",
                "threshold",
                "exposure",
                "risk",
            ]
        ),
        "ablations": pd.DataFrame(removals)
        if removals
        else pd.DataFrame(
            columns=[
                "policy",
                "t",
                "side",
                "fold",
                "basket_id",
                "line_id",
                "fees",
                "with_net",
                "without_fixed",
                "without_replay",
                "effect_fixed",
                "effect_replay",
                "following_effect",
            ]
        ),
    }
