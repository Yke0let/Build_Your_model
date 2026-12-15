"""Lecture MT5 sans modification des sources et calcul causal multirésolution."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit

SYMBOL = "Volatility 25 (1s) Index"
OHLC = ("open", "high", "low", "close")
MAIN_SCALES = ("M1", "M5", "M15", "H1", "H4")
MINUTES = {f"M{i}": i for i in (1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30)}
MINUTES.update({f"H{i}": 60 * i for i in (1, 2, 3, 4, 6, 8, 12)})
MINUTES.update(D1=1440, W1=10080, MN=0)
ALL_SCALES = tuple(MINUTES)
FIELDS = (*OHLC, "atr14", "body", "upper", "lower", "ret", "age", "mask")
PATTERN = re.compile(r"^Volatility_25_1s_Index_(M\d+|H\d+|D1|W1|MN1?)(?:_.*)?\.parquet$", re.IGNORECASE)


def scale_name(scale):
    if isinstance(scale, (int, np.integer)) and scale > 0:
        return next((name for name, n in MINUTES.items() if n == scale), f"M{scale}")
    name = str(scale).upper()
    if name == "MN1":
        return "MN"
    if name in MINUTES:
        return name
    if name.startswith("M") and name[1:].isdigit() and int(name[1:]) > 0:
        return name
    raise ValueError(f"Unité non prise en charge {scale!r}")


def discover(root="Data"):
    path = Path(root)
    paths = [path] if path.is_file() else sorted(path.rglob("*.parquet"))
    result, ignored = {}, []
    for p in paths:
        match = PATTERN.fullmatch(p.name)
        if match and (name := match[1].upper()) in (*ALL_SCALES, "MN1"):
            result.setdefault(scale_name(name), []).append(p)
        else:
            ignored.append(os.path.relpath(p))
    return result, ignored


def _epoch(x):
    if isinstance(x, (int, np.integer)):
        return int(x)
    stamp = pd.to_datetime(x, utc=True)
    return int(stamp.timestamp())


def _valid(df):
    op, hi, lo, cl = (df[k].to_numpy() for k in OHLC)
    return np.isfinite(hi) & (lo > 0) & (hi >= np.maximum(op, cl)) & (lo <= np.minimum(op, cl))


def _clean(df):
    # Une répétition est ambiguë. On exclut toutes ses occurrences.
    bad = df.time.duplicated(keep=False).to_numpy() | ~_valid(df) | df.time.isna().to_numpy()
    if "datetime" in df:
        bad |= (pd.to_datetime(df.time, unit="s", utc=True) != df.datetime).to_numpy()
    if bad.any():
        df = df.loc[~bad]
    if not df.time.is_monotonic_increasing:
        df = df.sort_values("time")
    return df.reset_index(drop=True)


def _read(path, filters=None):
    schema = pq.read_schema(path)
    requested = ["time", *OHLC]
    for name in ("datetime", "spread", "tick_volume", "real_volume", "symbol"):
        if name in schema.names:
            requested.append(name)
    df = pq.read_table(path, columns=requested, filters=filters, use_threads=False).to_pandas()
    if "symbol" in df and not df.symbol.isin([SYMBOL, "Volatility_25_1s_Index"]).all():
        raise ValueError(f"Symbole incompatible dans {path}")
    return df


def load_m1(root="Data", start=None, end=None):
    """Retourne les ouvertures M1 de [start, end), instants Unix ou ISO UTC."""
    paths = discover(root)[0].get("M1", [])
    if not paths:
        raise FileNotFoundError(f"Aucune source M1 pour {SYMBOL} dans {root}")
    filters = []
    if start is not None:
        filters.append(("time", ">=", _epoch(start)))
    if end is not None:
        filters.append(("time", "<", _epoch(end)))
    df = _clean(pd.concat([_read(p, filters or None) for p in paths], ignore_index=True))
    df = df.loc[df.time % 60 == 0].reset_index(drop=True)
    for col in ("spread", "tick_volume", "real_volume"):
        if col not in df:
            df[col] = np.nan
    return df[["time", *OHLC, "spread", "tick_volume", "real_volume"]]


def _bounds(t, name):
    """L'export W1 commence le dimanche à 00 h UTC. MN suit les mois civils."""
    if name == "MN":
        months = t.astype("datetime64[s]").astype("datetime64[M]")
        start = months.astype("datetime64[s]").astype(np.int64)
        end = (months + np.timedelta64(1, "M")).astype("datetime64[s]").astype(np.int64)
    else:
        width = (MINUTES[name] if name in MINUTES else int(name[1:])) * 60
        offset = 3 * 86400 if name == "W1" else 0
        start = (t - offset) // width * width + offset
        end = start + width
    return start, end


@njit(cache=True, nogil=True)
def _stream(t, bars, left, right, partial, state):
    """Une seule transition par minute. État privé de l'échelle et du flux."""
    out = np.empty((len(t), 11), np.float64)
    out[:] = np.nan
    for i in range(len(t)):
        opened = t[i]
        available = opened + 60
        if state[0] != opened:
            state[:] = np.nan
            state[13] = 0
        state[0] = available
        if opened == left[i]:
            state[1:5] = bars[i]
        else:
            state[2] = max(state[2], bars[i, 1])
            state[3] = min(state[3], bars[i, 2])
            state[4] = bars[i, 3]
        # Si le début de la période est absent, l'open reste NaN.
        if available == right[i] and np.isfinite(state[1]):
            prev = state[8]
            tr = state[2] - state[3]
            if np.isfinite(prev):
                tr = max(tr, abs(prev - state[2]), abs(prev - state[3]))
            state[14 + int(state[13]) % 14] = tr
            state[13] += 1
            if state[13] >= 14:
                state[12] = state[14:28].sum() / 14
            state[5:9] = state[1:5]
            state[9] = available
            state[10] = prev
        if partial and available < right[i]:
            out[i, :4] = state[1:5]
            previous = state[8]
            age = 0.0
        else:
            out[i, :4] = state[5:9]
            previous = state[10]
            age = available - state[9]
        out[i, 4] = state[12]
        if not np.isfinite(out[i, 0]):
            out[i, :4] = np.nan
            out[i, 10] = 0
            continue
        op, hi, lo, cl = out[i, 0], out[i, 1], out[i, 2], out[i, 3]
        height = hi - lo if hi > lo else 1.0
        out[i, 5] = (cl - op) / height
        out[i, 6] = (hi - max(op, cl)) / height
        out[i, 7] = (min(op, cl) - lo) / height
        out[i, 8] = np.log(cl / previous)
        out[i, 9] = age
        out[i, 10] = 1
    return out


class FeatureStream:
    """Conserve l'état exact entre lots, y compris en milieu d'heure ou de mois."""

    def __init__(self, scales=MAIN_SCALES, partial=False):
        self.scales = tuple(scale_name(s) for s in scales)
        if not self.scales or len(set(self.scales)) != len(self.scales):
            raise ValueError("Échelles vides ou dupliquées")
        self.partial = bool(partial)
        self.states = {s: np.full(28, np.nan) for s in self.scales}

    def update(self, df):
        t = df["time"].to_numpy(dtype=np.int64)
        if np.any(t % 60) or np.any(np.diff(t) <= 0):
            raise ValueError("Le flux attend des ouvertures M1 ordonnées et uniques")
        if len(t) and t[0] < self.states[self.scales[0]][0]:
            raise ValueError("Chevauchement avec la partition précédente")
        if not _valid(df).all():
            raise ValueError("Barre OHLC invalide")
        bars = np.ascontiguousarray(df[list(OHLC)].to_numpy(dtype=np.float64))
        out = {}
        for s in self.scales:
            values = _stream(t, bars, *_bounds(t, s), self.partial, self.states[s])
            for j, key in enumerate(FIELDS):
                out[f"{s}_{key}"] = values[:, j]
        return pd.DataFrame(out, copy=False)


def features(df, scales=MAIN_SCALES, partial=False):
    """Une ligne par clôture M1, sans lecture des échelles natives."""
    return FeatureStream(scales, partial).update(df)


def aggregate(df, scale):
    """Agrégation de contrôle, uniquement sur des séquences M1 complètes."""
    name = scale_name(scale)
    t = df.time.to_numpy(dtype=np.int64)
    if np.any(t % 60) or np.any(np.diff(t) <= 0):
        raise ValueError("M1 non trié, dupliqué ou décalé")
    if not len(t):
        return pd.DataFrame(columns=["time", *OHLC, "close_time", "available_at"])
    left, right = _bounds(t, name)
    ix = np.r_[0, np.flatnonzero(np.diff(left)) + 1]
    end = np.r_[ix[1:], len(t)]
    ok = (end - ix) * 60 == (right[ix] - left[ix])
    data = {
        "time": left[ix],
        "open": df.open.to_numpy()[ix],
        "high": np.maximum.reduceat(df.high.to_numpy(), ix),
        "low": np.minimum.reduceat(df.low.to_numpy(), ix),
        "close": df.close.to_numpy()[end - 1],
        "close_time": right[ix],
        "available_at": right[ix],
    }
    for col in ("tick_volume", "real_volume", "spread"):
        if col in df:
            op = np.minimum if col == "spread" else np.add
            data[col] = op.reduceat(df[col].to_numpy(), ix)
    return pd.DataFrame({k: v[ok] for k, v in data.items()})


def _iso(t):
    return datetime.fromtimestamp(int(t), UTC).isoformat()


def _record(path, name, df):
    """Diagnostics bruts. Aucune correction de prix ou imputation."""
    schema = pq.read_schema(path)
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    rec = {
        "path": os.path.relpath(path),
        "sha256": sha,
        "schema": {f.name: str(f.type) for f in schema},
        "scale": name,
        "symbol_evidence": "column+filename" if "symbol" in df else "filename",
        "rows": len(df),
        "bytes": path.stat().st_size,
    }
    if df.empty:
        rec["quality"] = {"empty": True}
        return rec, pd.DataFrame()
    valid_time = df.time.notna().to_numpy()
    t = df.time.fillna(0).to_numpy(dtype=np.int64)
    left, right = _bounds(t, name)
    unique = np.unique(t[valid_time])
    flags = {
        "duplicate": df.time.duplicated(keep=False).to_numpy(),
        "invalid_time": ~valid_time | (t != left),
        "out_of_order": np.r_[False, np.diff(t) < 0],
        "invalid_ohlc": ~_valid(df),
        "incomplete_now": right > datetime.now(UTC).timestamp(),
    }
    if "datetime" in df:
        flags["inconsistent_datetime"] = (
            pd.to_datetime(df.time, unit="s", utc=True) != df.datetime
        ).to_numpy()
    step = None
    if len(unique):
        rec.update(first_open_utc=_iso(unique[0]), last_open_utc=_iso(unique[-1]))
        if len(unique) > 1:
            delta = np.diff(unique)
            step = int(np.median(delta))
            expected_next = _bounds(unique[:-1], name)[1]
            missing = unique[1:] > expected_next
            if name == "MN":
                months = unique.astype("datetime64[s]").astype("datetime64[M]").astype(np.int64)
                rec["missing_bars"] = int(np.maximum(np.diff(months) - 1, 0).sum())
            else:
                rec["missing_bars"] = int(np.maximum(delta // (MINUTES[name] * 60) - 1, 0).sum())
            rec["gaps"] = int(missing.sum())
            rec["max_gap_s"] = int(max(0, (unique[1:] - expected_next).max()))
            flags["after_gap"] = np.isin(t, unique[1:][missing])
    rec["median_step_s"] = step
    # Bornes robustes réservées au rapport, jamais utilisées par le détecteur.
    ranges = (df.high - df.low).to_numpy()
    typical = float(np.nanmedian(ranges))
    flags["range_gt_10x_median"] = ranges > 10 * typical
    for col in ("spread", "tick_volume", "real_volume"):
        if col in df:
            a = df[col].to_numpy()
            flags["invalid_" + col] = (~np.isfinite(a)) | (a < 0)
            if col == "tick_volume":
                flags["zero_tick_volume"] = a == 0
            if col == "spread" and np.any(a > 0):
                flags["spread_gt_10x_median_positive"] = a > 10 * np.nanmedian(a[a > 0])
            if np.any(np.isfinite(a)):
                rec[col] = {
                    "min": float(np.nanmin(a)),
                    "median": float(np.nanmedian(a)),
                    "max": float(np.nanmax(a)),
                    "nonzero": int(np.sum(a > 0)),
                }
    rec["quality"] = {key: int(v.sum()) for key, v in flags.items()}
    subset = np.flatnonzero(np.logical_or.reduce(list(flags.values())))
    details = pd.DataFrame(
        {
            "file": path.name,
            "row": subset,
            "time": t[subset],
            **{key: v[subset] for key, v in flags.items()},
        }
    )
    return rec, details


def _compare(base, native, scale):
    rebuilt = aggregate(base, scale)
    pos = pd.Index(native.time).get_indexer(rebuilt.time)
    match = pos >= 0
    ix = pos[match]
    a = rebuilt.time.to_numpy()[match]
    report = {
        "matched": len(ix),
        "native_unreconstructable": len(native) - len(ix),
        "rebuilt_only": len(rebuilt) - len(ix),
    }
    changes = {}
    for col in (*OHLC, "tick_volume", "spread", "real_volume"):
        if col in native and col in rebuilt:
            delta = np.abs(
                rebuilt[col].to_numpy()[match].astype(float) - native[col].to_numpy()[ix].astype(float)
            )
            report[col + "_different"] = int(np.sum(delta > 1e-9))
            report[col + "_max_abs"] = float(delta.max()) if len(delta) else None
            changes[col] = delta
    changed = np.logical_or.reduce([v > 1e-9 for v in changes.values()])
    report["ohlc_different"] = int(np.logical_or.reduce([changes[k] > 1e-9 for k in OHLC]).sum())
    detail = pd.DataFrame(
        {
            "time": a[changed],
            "scale": scale,
            "reason": "value",
            **{k: v[changed] for k, v in changes.items()},
        }
    )
    missing = pd.DataFrame(
        {"time": native.time[~native.time.isin(a)], "scale": scale, "reason": "incomplete_m1"}
    )
    extra = pd.DataFrame({"time": rebuilt.time[~match], "scale": scale, "reason": "missing_native"})
    return report, pd.concat([detail, missing, extra], ignore_index=True)


def _atomic(path, obj):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        if isinstance(obj, pd.DataFrame):
            obj.to_parquet(tmp, index=False)
        else:
            tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def audit(root="Data", out="artifacts/audit"):
    paths, ignored = discover(root)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "version": 1,
        "symbol": SYMBOL,
        "origin": "Export MT5 local, provenance déclarée",
        "timezone": "UTC",
        "clock": "time = ouverture Unix s, fin exclusive",
        "units": "Prix de l'export. Point, tick, conversion monétaire et côté non vérifiés.",
        "policy": "Exclure doublons, prix OHLC invalides, horodatages contradictoires et M1 désalignées. Trier. Ne pas imputer.",
        "ignored": ignored,
        "files": [],
        "comparisons": {},
        "m1_rows": 0,
    }
    issues, differences = [], []
    base = None
    for name in ALL_SCALES:
        if name not in paths:
            continue
        parts = []
        for p in paths[name]:
            df = _read(p)
            record, detail = _record(p, name, df)
            issues.append(detail)
            manifest["files"].append(record)
            parts.append(df)
        native = _clean(pd.concat(parts, ignore_index=True))
        if name == "M1":
            base = native.loc[native.time % 60 == 0].reset_index(drop=True)
            manifest["m1_rows"] = len(base)
            manifest["m1_excluded"] = sum(map(len, parts)) - len(base)
        elif base is not None and len(base):
            report, problems = _compare(base, native, name)
            manifest["comparisons"][name] = report
            differences.append(problems)
        del parts, native, df
    manifest["missing"] = [name for name in ALL_SCALES if name not in paths]
    for filename, frames in (("anomalies", issues), ("differences", differences)):
        _atomic(
            out / (filename + ".parquet"),
            pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(),
        )
    _atomic(out / "manifest.json", manifest)
    return manifest
