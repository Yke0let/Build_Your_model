"""Catalogue rétrospectif V2. Ne pas utiliser les pivots comme signaux en ligne."""

from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from vol25.core import RESERVED, atomic, save, table
from vol25.data import aggregate, features, load_m1
from vol25.v2.units import exact

TARGET = 1_600_000
STOP = 800_000
DELAYS = (1, 5, 15, 30, 60, 240, 480, 720)
HORIZONS = (240, 720, 1440, 4320, 10080, 20160, 40320)
DEFAULT = Path("artifacts/v2_16000/pivots")


def _prices(bars):
    if not len(bars) or not pd.api.types.is_integer_dtype(bars.time):
        raise ValueError("Ouvertures M1 entières requises")
    t = bars.time.to_numpy(np.int64)
    if t[-1] >= RESERVED or np.any(t % 60) or np.any(np.diff(t) <= 0):
        raise ValueError("Hors développement ou dates incohérentes")
    o, h, l, c = exact(bars[["open", "high", "low", "close"]].to_numpy(float)).T
    if np.any((h < np.maximum(o, c)) | (l > np.minimum(o, c)) | (l <= 0)):
        raise ValueError("OHLC incohérent")
    return t, o, h, l, c


@njit(cache=True)
def _legs(t, h, l, limits):
    # Une extension incertaine conserve la direction, sans inventer l'ordre intraminute.
    rows = []
    a = b = upper = lower = 0
    d = 0
    confirm = -1
    unclear = False
    for i in range(len(t) + 1):
        if i == len(t) or (i > 0 and t[i] - t[i - 1] != 60):
            if d != 0:
                rows.append((a, b, d, confirm, -1, unclear, i < len(t), i - 1))
            if i == len(t):
                break
            upper = lower = i
            d = 0
            unclear = False
            confirm = -1
        if d == 0:
            if h[i] > h[upper]:
                upper = i
            if l[i] < l[lower]:
                lower = i
            if h[upper] - l[lower] >= limits[max(upper, lower)]:
                if upper == lower:
                    unclear = True
                    continue
                d = 1 if upper > lower else -1
                a = min(lower, upper)
                b = max(lower, upper)
                confirm = i
            continue
        extends = h[i] > h[b] if d == 1 else l[i] < l[b]
        if extends:
            b = i
            if h[i] - l[i] >= limits[i]:
                unclear = True
            continue
        retreat = h[b] - l[i] if d == 1 else h[i] - l[b]
        if retreat >= limits[b]:
            rows.append((a, b, d, confirm, i, unclear, False, i))
            a = b
            b = i
            d = -d
            confirm = i
            unclear = False
    return rows


def _diagnose(t, o, h, l, legs, delay, source="pivot_open", triggers=None):
    """Durée D mesurée en minutes, entrée à l'ouverture, fin à l'extrême initial."""
    outputs = []
    for row in legs.itertuples(index=False):
        a, b, d = row.a, row.b, row.side
        if source == "confirmed":
            desired = row.confirm_time + 60
        elif source == "pivot_open":
            desired = t[a] + delay * 60
        elif source == "pivot_close_strict":
            desired = t[a] + (delay + 1) * 60
        else:
            ts = triggers[d]
            pos = ts.searchsorted(row.confirm_time, side="right") + delay - 1
            desired = ts[pos] + 60 if pos < len(ts) else -1
        status = "missed"
        remaining = np.nan
        entry_price = np.nan
        peak_mfe = peak_mae = np.nan
        success = False
        entry = np.searchsorted(t, desired)
        if desired < 0 or desired > t[b]:
            if row.end_confirm_time < 0 and (desired < 0 or desired >= row.observed_to):
                status = "unobservable"
        elif entry >= len(t) or desired != t[entry]:
            status = "unobservable"
        else:
            entry_price = o[entry] / 100
            potential = d * ((h[b] if d > 0 else l[b]) - o[entry])
            remaining = potential / 100
            peak_mfe = remaining
            peak_mae = (
                max(
                    0,
                    (o[entry] - l[entry : b + 1].min())
                    if d == 1
                    else (h[entry : b + 1].max() - o[entry]),
                )
                / 100
            )
            status = "late"
            if potential > TARGET:
                status = "enough"
                end = min(b + 1, entry + 20160)
                extreme = h[entry:end] if d > 0 else l[entry:end]
                reverse = l[entry:end] if d > 0 else h[entry:end]
                hits = np.flatnonzero((extreme - o[entry]) * d > TARGET)
                stops = np.flatnonzero((reverse - o[entry]) * d <= -STOP)
                if len(hits):
                    win = hits[0]
                    success = (
                        not len(stops)
                        or win < stops[0]
                        or (win == stops[0] and d * (o[entry + win] - o[entry]) > TARGET)
                    )
        outputs.append(
            (
                row.movement_id,
                row.year,
                d,
                source,
                delay,
                int(desired),
                entry_price,
                remaining,
                status,
                success,
                peak_mfe,
                peak_mae,
            )
        )
    return outputs


def _frame(rows):
    return pd.DataFrame(
        np.asarray(rows, dtype=np.int64).reshape(-1, 8),
        columns=["a", "b", "side", "confirmed_at", "end_confirmed_at", "ambiguity", "gap_end", "last"],
    ).astype({"ambiguity": bool, "gap_end": bool})


def _summarize_delays(rows):
    df = pd.DataFrame(
        rows,
        columns=[
            "movement_id",
            "year",
            "side",
            "source",
            "delay",
            "entry_time",
            "entry_price",
            "remaining",
            "status",
            "before_stop_14d",
            "mfe_to_peak",
            "mae_to_peak",
        ],
    )
    for v in ("enough", "late", "missed", "unobservable"):
        df[v] = df.status.eq(v)
    parts = []
    for group in (["year", "side"], ["side"], []):
        parts.append(
            df.groupby(["source", "delay", *group], as_index=False).agg(
                denominator=("movement_id", "size"),
                enough=("enough", "sum"),
                late=("late", "sum"),
                missed=("missed", "sum"),
                unobservable=("unobservable", "sum"),
                before_stop_14d=("before_stop_14d", "sum"),
                median_remaining=("remaining", "median"),
            )
        )
    return df, pd.concat(parts, ignore_index=True).fillna({"year": 0, "side": 0})


def _timing(df, t, h, l):
    a, b, d = [df[col].to_numpy(int) for col in ("a", "b", "side")]
    x = np.where(d > 0, l[a], h[a])
    y = np.where(d > 0, h[b], l[b])
    df["movement_id"] = np.arange(len(df))
    df["start_time"] = t[a]
    df["end_time"] = t[b]
    df["confirm_time"] = t[df.confirmed_at.to_numpy(int)] + 60
    df["end_confirm_time"] = np.where(
        df.end_confirmed_at < 0, -1, t[df.end_confirmed_at.to_numpy(int)] + 60
    )
    df["observed_to"] = t[df["last"].to_numpy(int)] + 60
    df["start_price"] = x / 100
    df["end_price"] = y / 100
    df["amplitude"] = (y - x) * d / 100
    df["large"] = (y - x) * d > TARGET
    df["year"] = pd.to_datetime(df.start_time, unit="s", utc=True).dt.year
    df["duration"] = b - a
    return df


def diagnostic(bars, t, o, h, l, legs):
    rows = []
    for d in DELAYS:
        rows.extend(_diagnose(t, o, h, l, legs, d))
        rows.extend(_diagnose(t, o, h, l, legs, d, "pivot_close_strict"))
    rows.extend(_diagnose(t, o, h, l, legs, 0, "confirmed"))
    for unit in ("M1", "M2", "M3", "M4", "M5", "M6", "M10", "M12", "M15", "M20", "M30", "H4"):
        block = aggregate(bars, unit)
        triggers = {
            side: block.loc[(block.close - block.open) * side > 0, "available_at"].to_numpy()
            for side in (1, -1)
        }
        for d in (1, 2, 3):
            rows.extend(_diagnose(t, o, h, l, legs, d, unit, triggers))
    return _summarize_delays(rows)


def _write_csv(df, path):
    atomic(path, lambda tmp: df.to_csv(tmp, index=False))


def _describe(frame, t, h, l, c, atr, limits, number, mode, level):
    df = _timing(frame, t, h, l)
    df["mode"] = mode
    df["level"] = level
    df["movement_id"] += number
    df["parent_id"] = -1
    a = df.a.to_numpy()
    b = df.b.to_numpy()
    df["percent"] = 100 * df.amplitude / df.start_price
    df["speed"] = df.amplitude / df.duration
    df["atr_h4"] = atr[a]
    df["in_atr"] = df.amplitude / df.atr_h4
    df["mt5_points"] = np.nan
    df["reversal"] = limits[b] / 100
    gap = np.cumsum(np.r_[False, np.diff(t) > 60])
    df["segment"] = gap[a]
    df["first_of_segment"] = ~df.segment.duplicated()
    df["gap_start"] = df.first_of_segment & (df.segment > 0)
    first = []
    efficiency = []
    retreat = []
    lower = []
    for leg in df.itertuples(index=False):
        i, j, d = leg.a, leg.b, leg.side
        # Les extrêmes de départ et d'arrivée bornent le chemin des clôtures.
        favorable = h[i : j + 1] if d == 1 else -l[i : j + 1]
        adverse = l[i : j + 1] if d == 1 else -h[i : j + 1]
        start = adverse[0]
        move = favorable[-1] - start
        hit = np.flatnonzero(favorable[1:] - start > TARGET)
        first.append(t[i + 1 + hit[0]] + 60 if len(hit) else -1)
        path = np.r_[start, d * c[i:j], favorable[-1]]
        efficiency.append(move / max(1, np.abs(np.diff(path)).sum()))
        peak = np.maximum.accumulate(favorable)
        # Tout prix de la barre j peut avoir précédé son extrême final.
        retreat.append((peak - adverse).max() / 100)
        # Écarter les deux extrêmes de bord dont la position intrabarre est incertaine.
        definite_peak = np.maximum.accumulate(np.r_[d * c[i], favorable[1:-1]])
        lower.append(max(0, (definite_peak[:-1] - adverse[1:-1]).max(initial=0)) / 100)
    df["cross_time"] = np.array(first, dtype=np.int64)
    df["cross_delay"] = np.where(df.cross_time >= 0, (df.cross_time - df.start_time) / 60, np.nan)
    df["efficiency"] = efficiency
    df["max_recoil_upper"] = retreat
    df["max_recoil_lower"] = lower
    return df


def _parent(child, parent):
    if child.empty or parent.empty:
        return
    ix = np.searchsorted(parent.a.to_numpy(), child.a.to_numpy(), side="right") - 1
    sub = parent.iloc[ix]
    valid = (ix >= 0) & (sub.b.to_numpy() >= child.b.to_numpy())
    child["parent_id"] = np.where(valid, sub.movement_id.to_numpy(), -1)


def _counts(catalogue):
    large = catalogue[catalogue.large]
    all_years = sorted(catalogue.year.unique())
    parts = []
    for keys in (["year", "side"], ["side"], []):
        grouping = ["mode", "level", *keys]
        for horizon in (*HORIZONS, 0):
            view = large if not horizon else large[large.cross_delay <= horizon]
            df = view.groupby(grouping, as_index=False).agg(
                n=("movement_id", "size"),
                duration_q10=("duration", lambda x: x.quantile(0.1)),
                duration_median=("duration", "median"),
                duration_q90=("duration", lambda x: x.quantile(0.9)),
                crossing_q10=("cross_delay", lambda x: x.quantile(0.1)),
                crossing_median=("cross_delay", "median"),
                crossing_q90=("cross_delay", lambda x: x.quantile(0.9)),
                median_amplitude=("amplitude", "median"),
                unconfirmed=("end_confirm_time", lambda x: (x < 0).sum()),
                ended_at_gap=("gap_end", "sum"),
                ambiguous=("ambiguity", "sum"),
                with_parent=("parent_id", lambda x: (x >= 0).sum()),
            )
            grid = pd.MultiIndex.from_product(
                [
                    {
                        "mode": ["hl", "close"],
                        "level": ["4000", "8000", "16000", "atr3"],
                        "year": all_years,
                        "side": [-1, 1],
                    }[k]
                    for k in grouping
                ],
                names=grouping,
            )
            df = df.set_index(grouping).reindex(grid).reset_index()
            for col in ["n", "unconfirmed", "ended_at_gap", "ambiguous", "with_parent"]:
                df[col] = df[col].fillna(0).astype(np.int64)
            df["horizon"] = horizon
            parts.append(df)
    return pd.concat(parts, ignore_index=True).fillna({"year": 0, "side": 0})


def build(bars, out=DEFAULT):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t, o, h, l, c = _prices(bars)
    atr = features(bars, ("H4",)).H4_atr14.to_numpy()
    levels = {
        "4000": np.full(len(t), STOP // 2, dtype=np.int64),
        "8000": np.full(len(t), STOP, dtype=np.int64),
        "16000": np.full(len(t), STOP * 2, dtype=np.int64),
        "atr3": np.maximum(1, np.rint(np.nan_to_num(atr, nan=8000 / 3) * 300)).astype(np.int64),
    }
    tables = []
    number = 0
    for mode, hh, ll in (("hl", h, l), ("close", c, c)):
        group = []
        for label, threshold in levels.items():
            frame = _frame(_legs(t, hh, ll, threshold))
            result = _describe(frame, t, hh, ll, c, atr, threshold, number, mode, label)
            number += len(frame)
            group.append(result)
        _parent(group[0], group[1])
        _parent(group[1], group[2])
        tables.extend(group)
    catalogue = pd.concat(tables, ignore_index=True)
    primary = tables[1]
    large = primary[primary.large]
    table(out / "catalogue.parquet", catalogue)
    counts = _counts(catalogue)
    _write_csv(counts, out / "counts.csv")
    rows, totals = diagnostic(bars, t, o, h, l, large)
    table(out / "delay_cases.parquet", rows)
    _write_csv(totals, out / "delays.csv")
    info = {
        "primary": {
            "level": 8000,
            "mode": "hl",
            "legs": len(primary),
            "large": len(large),
            "up": int((large.side == 1).sum()),
            "down": int((large.side == -1).sum()),
            "unconfirmed": int((large.end_confirm_time < 0).sum()),
            "after_14d": int((large.cross_delay > 20160).sum()),
        },
        "first_open": int(t[0]),
        "last_open": int(t[-1]),
        "rows": len(bars),
        "threshold": 16000,
        "unit": "price_units",
        "operator": ">",
        "atr14_h4_available": int(np.isfinite(atr).sum()),
    }
    save(out / "summary.json", info)
    return info


if __name__ == "__main__":
    print(build(load_m1("Data", end=RESERVED)))
