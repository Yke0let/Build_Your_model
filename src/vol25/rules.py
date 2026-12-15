"""Deterministic candle baselines, evaluated only at completed M1 bars."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RuleConfig:
    body: float = 0.66
    wick: float = 0.55
    tolerance: float = 0.15
    momentum: float = 1.5
    reversion: float = 2.0

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self)))

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))


def signals(df, config=RuleConfig()):
    if not all(v > 0 and np.isfinite(v) for v in asdict(config).values()):
        raise ValueError("Positive finite thresholds required")
    o, h, l, c = (df[x].astype(float) for x in ("open", "high", "low", "close"))
    if (df.time.diff() <= 0).any():
        raise ValueError("Bars must be strictly ordered")
    valid = np.isfinite(df[["open", "high", "low", "close"]]).all(axis=1) & (
        (l <= np.minimum(o, c)) & (h >= np.maximum(o, c)) & (l > 0)
    )
    run = (df.time.diff().ne(60) | ~valid | ~valid.shift(fill_value=False)).cumsum()
    age = df.groupby(run, sort=False).cumcount()
    span = h - l
    scale = span.replace(0, np.nan)
    width = span.rolling(20).mean().shift()
    body = (c - o) / scale
    lower = (np.minimum(o, c) - l) / scale
    upper = (h - np.maximum(o, c)) / scale
    up = c > o
    down = c < o
    # First and second extremes in disjoint lookbacks; test the neckline only now.
    neck_up = h.shift(5).rolling(4).max()
    neck_down = l.shift(5).rolling(4).min()
    first_low, second_low = l.shift(9).rolling(5).min(), l.shift().rolling(4).min()
    first_high, second_high = h.shift(9).rolling(5).max(), h.shift().rolling(4).max()
    recent_high, recent_low = h.shift().rolling(20).max(), l.shift().rolling(20).min()
    z = (c - c.shift().rolling(20).mean()) / c.shift().rolling(20).std().replace(0, np.nan)
    mean_move = c - c.shift(5)
    tol = width * config.tolerance
    compressed = span.shift().rolling(5).mean() < 0.7 * width
    output = {}

    def signed(key, a, b, history):
        # A conflicting bar contributes no direction.
        output[key] = (a.astype(np.int8) - b.astype(np.int8)).where(valid & (age >= history), 0)

    signed("body", body >= config.body, body <= -config.body, 0)
    signed("wick", lower >= config.wick, upper >= config.wick, 0)
    signed(
        "engulfing",
        up & down.shift(fill_value=False) & (o <= c.shift()) & (c >= o.shift()),
        down & up.shift(fill_value=False) & (o >= c.shift()) & (c <= o.shift()),
        1,
    )
    signed(
        "tweezers",
        up & down.shift(fill_value=False) & (l.diff().abs() <= tol),
        down & up.shift(fill_value=False) & (h.diff().abs() <= tol),
        20,
    )
    signed(
        "double_w_m",
        ((first_low - second_low).abs() <= tol)
        & (neck_up - first_low > width)
        & (c > neck_up)
        & (c.shift() <= neck_up),
        ((first_high - second_high).abs() <= tol)
        & (first_high - neck_down > width)
        & (c < neck_down)
        & (c.shift() >= neck_down),
        20,
    )
    signed(
        "rejection",
        (l < recent_low) & (c >= recent_low) & (lower > 0.4),
        (h > recent_high) & (c <= recent_high) & (upper > 0.4),
        20,
    )
    signed(
        "compression",
        compressed & (c > h.shift().rolling(5).max()),
        compressed & (c < l.shift().rolling(5).min()),
        20,
    )
    signed("breakout", c > recent_high, c < recent_low, 20)
    signed("momentum", mean_move > config.momentum * width, mean_move < -config.momentum * width, 20)
    signed("mean_reversion", z < -config.reversion, z > config.reversion, 20)
    return pd.DataFrame(output, index=df.index, dtype=np.int8)


def failures(signal, outcomes):
    if not signal.index.equals(outcomes.index):
        raise ValueError("Misaligned decisions")
    y = outcomes.y
    n = y.notna().sum()
    records = []
    for name, pred in signal.items():
        alert = (pred != 0) & y.notna()
        for direction in [-1, 1]:
            use = alert & pred.eq(direction)
            correct = use & y.eq(direction)
            count = int(use.sum())
            errors = int(count - correct.sum())
            records.append(
                {
                    "rule": name,
                    "direction": direction,
                    "alerts": count,
                    "failures": errors,
                    "precision": 1 - errors / count if count else np.nan,
                    "false_per_day": errors * 1440 / n if n else np.nan,
                    "ambiguities": int((pred.eq(direction) & outcomes.status.eq("ambiguous")).sum()),
                    "hard_negatives": int((use & outcomes.hard_negative).sum()),
                }
            )
    return pd.DataFrame(records)
