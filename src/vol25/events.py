"""Directional labels and strictly separate, retrospective, closing-price swings."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

SYMBOL = "Volatility 25 (1s) Index"
BAR = 60
HIT, STOP, RETRACE, EXPIRED, UNCERTAIN, GAP, CENSORED, INVALID = range(8)
REASONS = ["target", "adverse", "pullback", "timeout", "ambiguous", "gap", "censored", "invalid"]
FIELDS = ["open", "high", "low", "close"]


@dataclass(frozen=True)
class Scale:
    """Frozen scale specification. Quantiles are learned only before the supplied cut."""

    mode: str = "atr"
    value: float = 1.0
    point_size: float | None = None
    trained_before: int | None = None

    @classmethod
    def quantile(cls, atr, decision_time, before, q=0.6):
        atr, t = np.asarray(atr, float), np.asarray(decision_time)
        sample = atr[(t < before) & np.isfinite(atr) & (atr > 0)]
        if not len(sample):
            raise ValueError("No past ATR to fit quantile")
        return cls("quantile", float(np.quantile(sample, q)), None, int(before))

    def transform(self, df, atr):
        if self.value <= 0 or not np.isfinite(self.value):
            raise ValueError("Scale must be finite and positive")
        if self.mode == "atr":
            return np.asarray(atr, float) * self.value
        if self.mode == "relative":
            return df.close.to_numpy() * self.value
        if self.mode == "points":
            if not (self.point_size and self.point_size > 0 and np.isfinite(self.point_size)):
                raise ValueError("Supply a verified contract point_size")
            return np.full(len(df), self.point_size * self.value)
        if self.mode == "quantile" and self.trained_before is not None:
            if np.any(df.time.to_numpy() + BAR < self.trained_before):
                raise ValueError("Quantile fitted using later data")
            return np.full(len(df), self.value)
        raise ValueError("Unknown or unfitted scale")

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self)))

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))


def _arrays(df, scale):
    t = np.ascontiguousarray(df.time, dtype=np.int64)
    p = np.ascontiguousarray(df[FIELDS], dtype=np.float64)
    unit = np.ascontiguousarray(scale, dtype=np.float64)
    if unit.shape != t.shape or np.any(np.diff(t) <= 0):
        raise ValueError("Need one scale per strictly ordered M1 bar")
    o, h, l, c = p.T
    ok = np.isfinite(p).all(axis=1) & (l > 0) & (h >= np.maximum(o, c)) & (l <= np.minimum(o, c))
    return t, p, unit, ok


@njit(cache=True)
def _scan(t, p, units, ok, horizon, target, adverse, pullback):
    # Compare paths with most and least possible adverse ordering. Track uncertainty
    # until either a possible hit occurs, or even the optimistic path has failed.
    n = len(t)
    out = np.full((n, 2, 6), np.nan)
    for i in range(n):
        for side in range(2):
            d = 1 - 2 * side
            u = units[i]
            if not ok[i] or not np.isfinite(u) or u <= 0:
                out[i, side, 0] = INVALID
                continue
            k = i + 2
            if k >= n:
                out[i, side, 0] = CENSORED
                continue
            if not ok[i + 1] or t[i + 1] != t[i] + 60:
                out[i, side, 0] = GAP
                continue
            entry = p[k, 0]
            a, b, r = target * u, adverse * u, pullback * u
            best = worst = retrace = 0.0
            maybe = False
            status = EXPIRED
            for j in range(k, k + horizon):
                if j >= n:
                    status = CENSORED
                    break
                if not ok[j] or t[j] != t[i] + 60 * (j - i):
                    status = GAP
                    break
                opened = d * (p[j, 0] - entry)
                hi = d * (p[j, 1 + side] - entry)
                lo = d * (p[j, 2 - side] - entry)
                closed = d * (p[j, 3] - entry)
                if opened >= a:
                    status = UNCERTAIN if maybe else HIT
                    best = max(best, opened)
                    break
                if opened <= -b or best - opened >= r:
                    status = STOP if opened <= -b else RETRACE
                    retrace = max(retrace, best - opened)
                    worst = max(worst, -opened)
                    break
                old = max(best, opened)
                best, worst = max(old, hi), max(worst, -lo)
                # A high followed by the low is possible, but not guaranteed.
                retrace = max(retrace, best - lo)
                if hi >= a:
                    # A sub-target excursion followed by the low may precede the hit.
                    possible_failure = lo <= -b or old - lo >= r or a - lo > r
                    status = UNCERTAIN if maybe or possible_failure else HIT
                    break
                if lo <= -b:
                    status = STOP
                    break
                if max(old - lo, best - closed) >= r:
                    status = RETRACE
                    break
                maybe = maybe or best - lo >= r
            out[i, side, 0] = status
            if status < GAP:
                out[i, side, 1] = j - k + 1
                out[i, side, 2] = best
                out[i, side, 3] = worst
                out[i, side, 4] = retrace
                out[i, side, 5] = t[j] + 60
    return out


def _reference(t, p, units, ok, horizon, target, adverse, pullback):
    """Small, independent, path-wise oracle for normalized barriers in price units."""
    out = np.full((len(t), 2, 6), np.nan)
    for i, u in enumerate(units):
        for col, sign in enumerate((1, -1)):
            row = out[i, col]
            if not ok[i] or not np.isfinite(u) or u <= 0:
                row[0] = INVALID
                continue
            if i + 2 >= len(t):
                row[0] = CENSORED
                continue
            if not ok[i + 1] or t[i + 1] != t[i] + 60:
                row[0] = GAP
                continue
            max_price, minimum, reversal = 0.0, 0.0, 0.0
            uncertain = False
            a, b, r = target * u, adverse * u, pullback * u
            for elapsed in range(1, horizon + 1):
                k = i + 1 + elapsed
                if k >= len(t):
                    row[0] = CENSORED
                    break
                if not ok[k] or t[k] != t[i] + (k - i) * 60:
                    row[0] = GAP
                    break
                op, x, y, cl = sign * (p[k] - p[i + 2, 0])
                low, high = sorted([x, y])

                def process(seq, max_price=max_price, a=a, b=b, r=r):
                    peak = max_price
                    for value in seq:
                        if value >= a:
                            return HIT
                        if value <= -b:
                            return STOP
                        if peak - value >= r:
                            return RETRACE
                        peak = max(peak, value)
                    return EXPIRED

                opening = process([op])
                favorable = process([op, high, low, cl] if high >= a else [op, low, high, cl])
                unfavorable = process([op, low, high, cl] if high >= a else [op, high, low, cl])
                if opening == EXPIRED:
                    if high >= a and a - low > r:
                        uncertain = True
                    if favorable != unfavorable:
                        uncertain = True
                    max_price, minimum = max(max_price, high), min(minimum, low)
                    reversal = max(reversal, max_price - low)
                else:
                    max_price, minimum = max(max_price, op), min(minimum, op)
                    reversal = max(reversal, max_price - op)
                if favorable == HIT and uncertain:
                    favorable = UNCERTAIN
                if favorable != EXPIRED or elapsed == horizon:
                    row[:] = favorable, elapsed, max_price, -minimum, reversal, t[k] + 60
                    break
    return out


@njit(cache=True)
def _episodes(directions, starts, ends):
    """Connected intersections of successful positions, separately for each side."""
    groups = np.full(len(starts), -1, np.int64)
    last_end = np.zeros(2)
    ids = np.zeros(2, np.int64)
    for i in range(len(starts)):
        if directions[i] == 1 or directions[i] == -1:
            j = int(directions[i] == 1)
            if starts[i] >= last_end[j]:
                ids[j] = int(starts[i])
            last_end[j] = max(ends[i], last_end[j])
            groups[i] = ids[j]
    return groups


def labels(df, scale, horizon=60, target=2.0, adverse=1.0, pullback=1.0, *, reference=False):
    """One row per M1 decision. Censored, invalid and ambiguous labels remain missing."""
    if (
        not isinstance(horizon, (int, np.integer))
        or horizon < 1
        or any(not np.isfinite(x) or x <= 0 for x in (target, adverse, pullback))
    ):
        raise ValueError("Invalid barrier configuration")
    t, p, u, ok = _arrays(df, scale)
    scan = _reference if reference else _scan
    arr = scan(t, p, u, ok, horizon, target, adverse, pullback)
    n = len(t)
    side = arr[:, :, 0].astype(np.int8)
    pending = (side >= GAP).any(axis=1)
    ambiguous = (side == UNCERTAIN).any(axis=1)
    simultaneous = (side == HIT).all(axis=1)
    y = (side[:, 0] == HIT).astype(float) - (side[:, 1] == HIT)
    y[pending | ambiguous | simultaneous] = np.nan
    status = np.select(
        [(side == k).any(axis=1) for k in (INVALID, GAP, CENSORED)]
        + [simultaneous, ambiguous, y == 1, y == -1],
        ["invalid", "gap", "censored", "simultaneous", "ambiguous", "up", "down"],
        default="neutral",
    )
    end = arr[:, :, 5].max(axis=1)
    filled = np.zeros(n, bool)
    px = np.full(n, np.nan)
    filled[:-2] = (t[2:] == t[:-2] + 120) & (t[1:-1] == t[:-2] + 60) & ok[:-2] & ok[1:-1] & ok[2:]
    px[:-2] = p[2:, 0]
    starts = np.where(filled, t + 120, np.nan)
    hard = ((arr[:, :, 2] >= 0.75 * target * u[:, None]) & ((side == STOP) | (side == RETRACE))).any(
        axis=1
    )
    data = {
        "symbol": pd.Categorical.from_codes(np.zeros(n, np.int8), [SYMBOL]),
        "timeframe": pd.Categorical.from_codes(np.zeros(n, np.int8), ["M1"]),
        "decision_id": t + 60,
        "available_at": t + 60,
        "decision_time": t + 60,
        "fill_time": starts,
        "fill_price": np.where(filled, px, np.nan),
        "label_end": end,
        "horizon": np.full(n, horizon, dtype=np.int32),
        "y": y,
        "status": pd.Categorical(status),
        "episode_id": _episodes(y, starts, end),
        "hard_negative": hard & (y == 0),
        "scale": u,
    }
    for k, name in enumerate(["up", "down"]):
        data[name + "_reason"] = pd.Categorical.from_codes(side[:, k], REASONS)
        for j, key in enumerate(["minutes", "mfe", "mae", "pullback", "end"], 1):
            data[name + "_" + key] = arr[:, k, j]
    return pd.DataFrame(data, index=df.index)


def partitioned_labels(df, scale, horizon=60, partition=50000, **kwargs):
    """Time partitions use a future halo only for labels. Merge episodes after trimming."""
    if partition <= 0:
        raise ValueError("partition must be positive")
    if not len(df):
        return labels(df, scale, horizon, **kwargs)
    parts = []
    for i in range(0, len(df), partition):
        section = slice(i, i + partition + horizon + 1)
        part = labels(df.iloc[section], np.asarray(scale)[section], horizon, **kwargs)
        parts.append(part.iloc[:partition].copy())
    data = pd.concat(parts)
    data["status"] = data.status.astype("category")
    data["episode_id"] = _episodes(
        data.y.to_numpy(), data.fill_time.to_numpy(), data.label_end.to_numpy()
    )
    return data


@njit(cache=True)
def _swings(t, p, u, ok, target, pullback, horizons):
    # At most one swing ends on a bar. Restart at each gap or unusable scale.
    n = len(t)
    result = np.empty((n, 15 + 2 * len(horizons)))
    c = p[:, 3]
    lo = hi = start = peak = -1
    direction = count = 0
    for j in range(n + 1):
        valid = j < n and ok[j] and np.isfinite(u[j]) and u[j] > 0
        boundary = not valid or (j > 0 and t[j] - t[j - 1] != 60)
        if direction and not boundary and direction * (c[j] - c[peak]) > 0:
            peak = j
        if direction and (boundary or direction * (c[peak] - c[j]) >= pullback * u[start]):
            end = j - 1 if boundary else j
            minutes = peak - start
            mid = start + minutes // 2
            change = direction * (c[peak] - c[start])
            acceleration = 0.0
            if mid > start:
                v1 = (c[mid] - c[start]) / (mid - start)
                v2 = (c[peak] - c[mid]) / (peak - mid)
                acceleration = 2 * direction * (v2 - v1) / minutes
            best = worst = path = reversal = 0.0
            threshold = -1
            for m in range(start + 1, peak + 1):
                path += abs(c[m] - c[m - 1])
                move = direction * (c[m] - c[start])
                best = max(best, move)
                worst = max(worst, -move)
                reversal = max(reversal, best - move)
                if threshold < 0 and move >= target * u[start]:
                    threshold = m
            r = result[count]
            r[0], r[1], r[2], r[3] = start, peak, end, direction
            r[4], r[5], r[6], r[7] = change, acceleration, change / path if path else 0.0, reversal
            r[8], r[9], r[10], r[11] = best, worst, threshold, int(boundary)
            r[12], r[13], r[14] = direction * (c[peak] - c[end]), 0, 0
            # Sliding starts within the swing, clipped to the retained peak. Store
            # support and maximal excursion for each predeclared horizon.
            for q in range(len(horizons)):
                hits = 0
                largest = 0.0
                for first in range(start, peak):
                    local_best = 0.0
                    for m in range(first + 1, min(first + horizons[q], peak) + 1):
                        move = direction * (c[m] - c[first])
                        if local_best - move >= pullback * u[first]:
                            break
                        local_best = max(local_best, move)
                    largest = max(local_best, largest)
                    hits += int(local_best >= target * u[first])
                r[15 + 2 * q] = hits
                r[16 + 2 * q] = largest
                if hits and (r[13] == 0 or horizons[q] < r[13]):
                    r[13] = horizons[q]
                r[14] = max(r[14], hits)
            count += 1
            start, peak, direction = peak, j, -direction
        if boundary:
            direction = 0
            lo = hi = -1
        if valid and not direction:
            if lo < 0 or c[j] < c[lo]:
                lo = j
            if hi < 0 or c[j] > c[hi]:
                hi = j
            if c[j] - c[lo] >= pullback * u[lo]:
                start, peak, direction = lo, j, 1
            elif c[hi] - c[j] >= pullback * u[hi]:
                start, peak, direction = hi, j, -1
    return result[:count].copy()


def catalogue(df, scale, horizons=(30, 60, 240), target=2.0, pullback=1.0):
    """One row per retrospective directional-change swing; never a predictor."""
    if (
        not len(horizons)
        or any(not isinstance(h, (int, np.integer)) or h < 1 for h in horizons)
        or not np.isfinite([target, pullback]).all()
        or min(target, pullback) <= 0
    ):
        raise ValueError("Invalid swing parameters")
    t, p, u, valid = _arrays(df, scale)
    c = p[:, 3]
    m = _swings(t, p, u, valid, target, pullback, np.asarray(horizons))
    start, peak, end, direction = m[:, :4].astype(np.int64).T
    duration = peak - start
    amplitude = m[:, 4]
    threshold = m[:, 10].astype(int)
    hit = threshold >= 0
    censored = m[:, 11] > 0
    families = np.select(
        [
            hit & (threshold - start <= max(horizons)),
            hit,
            censored,
            amplitude >= 0.75 * target * u[start],
        ],
        ["impulse", "slow", "censored", "failed_breakout"],
        default="subthreshold",
    )
    logc = np.log(np.where(c > 0, c, np.nan))
    returns = pd.Series(logc).diff().where(pd.Series(t).diff().eq(60) & valid)
    prior_vol = returns.rolling(30).std().shift().to_numpy()
    data = {
        "episode_id": t[start] + 60,
        "start_index": start,
        "peak_index": peak,
        "end_index": end,
        "start_time": t[start] + 60,
        "peak_time": t[peak] + 60,
        "end_time": t[end] + 60,
        "correction_time": np.where(censored, np.nan, t[end] + 60),
        "correction": m[:, 12],
        "confirmed_at": np.where(censored, np.nan, t[end] + 60),
        "censored": censored,
        "direction": direction,
        "family": families,
        "start_price": c[start],
        "peak_price": c[peak],
        "amplitude": amplitude,
        "relative": amplitude / c[start],
        "log_return": logc[peak] - logc[start],
        "duration": duration,
        "speed": amplitude / duration,
        "acceleration": m[:, 5],
        "prior_volatility": prior_vol[start],
        "atr": u[start],
        "kaufman": m[:, 6],
        "max_pullback": m[:, 7],
        "mfe": m[:, 8],
        "mae": m[:, 9],
        "minutes_to_target": np.where(hit, threshold - start, np.nan),
        "before_correction": amplitude,
        "first_horizon": np.where(m[:, 13] > 0, m[:, 13], np.nan),
        "nested_count": m[:, 14].astype(int),
    }
    for i, h in enumerate(horizons):
        data[f"hits_{h}"] = m[:, 15 + 2 * i].astype(int)
        data[f"excursion_{h}"] = m[:, 16 + 2 * i]
    return pd.DataFrame(data)


def snapshots(df, episodes, leads=(0, 5, 15, 60), features=None):
    """At lead zero the pivot's own M1 bar is still unobserved. Preserve holes."""
    if not len(leads) or min(leads) < 0:
        raise ValueError("Use nonnegative leads in minutes")
    if features is not None and not features.index.equals(df.index):
        raise ValueError("Misaligned causal features")
    base = df[["time", *FIELDS]].copy()
    if features is not None:
        base = base.join(features, rsuffix="_feature")
    base["decision_time"] = base.time + 60
    dates = episodes[["episode_id", "start_time"]].merge(pd.DataFrame({"lead": leads}), how="cross")
    dates["decision_time"] = dates.start_time - (dates.lead + 1) * 60
    return dates.merge(base, on="decision_time", how="left", validate="many_to_one")


def matched_failures(features, outcomes, separation=240):
    """Offline diagnostic pairs. Fit scaling and neighbor index on supplied training rows only."""
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    if not features.index.equals(outcomes.index) or separation < 1:
        raise ValueError("Misaligned rows or invalid separation")
    matrix = features.to_numpy(dtype=float)
    good = np.isfinite(matrix).all(axis=1)
    t = outcomes.decision_time.to_numpy()
    idx = np.flatnonzero(good & outcomes.hard_negative.to_numpy())
    positives = np.flatnonzero(good & (outcomes.y.abs() == 1).to_numpy())
    rows = []
    if len(positives) and len(idx):
        x = StandardScaler().fit(matrix[good]).transform(matrix[good])
        index = np.full(len(good), -1, dtype=int)
        index[good] = np.arange(len(x))
        nn = NearestNeighbors(n_neighbors=min(len(idx), 64), algorithm="kd_tree").fit(x[index[idx]])
        distances, neighbors = nn.kneighbors(x[index[positives]])
        for q, i in enumerate(positives):
            for d, k in zip(distances[q], neighbors[q]):
                j = idx[k]
                if abs(t[i] - t[j]) > separation * 60:
                    rows.append((t[i], t[j], d))
                    break
    return pd.DataFrame(rows, columns=["success_id", "failure_id", "distance"])


def summary(outcomes):
    n = len(outcomes)
    valid = int(outcomes.y.notna().sum())
    days = n / 1440
    count = int(outcomes.loc[outcomes.episode_id != -1, "episode_id"].nunique())
    return {
        "decisions": n,
        "resolved": valid,
        "coverage": valid / n if n else None,
        "statuses": {str(k): int(v) for k, v in outcomes.status.value_counts().items()},
        "hard_negatives": int(outcomes.hard_negative.sum()),
        "episodes": count,
        "episodes_per_observed_day": count / days if days else None,
    }


def study(config="configs/events.json", out="artifacts/quant"):
    """Predefined scale sensitivities and training-only hard-negative diagnostics."""
    from time import perf_counter

    from .data import features, load_m1
    from .rules import failures, signals

    cfg = json.loads(Path(config).read_text())
    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    params = cfg["research"]
    cut = int(pd.Timestamp(params["validation_start"], tz="UTC").timestamp())
    if pd.Timestamp(params["end"]) > pd.Timestamp("2025-01-01"):
        raise ValueError("Development only")
    df = load_m1(start=params["train_start"], end=params["end"])
    f = features(df, ("M1", "M15"))
    atr = f.M15_atr14.to_numpy()
    q = Scale.quantile(atr, df.time + 60, cut, cfg["scale"]["quantile"])
    q.save(root / "quantile.json")
    n = int((df.time < cut).sum())
    ytrain = labels(df.iloc[:n], atr[:n])
    paired = matched_failures(f.loc[: n - 1, ["M1_ret", "M1_body", "M15_body", "M15_ret"]], ytrain)
    paired.to_parquet(root / "training_pairs.parquet")
    test = df.iloc[n:].reset_index(drop=True)
    atr_test = atr[n:]
    records = []
    sig = signals(df).iloc[n:].reset_index(drop=True)
    for setting in [Scale(), q, Scale("relative", cfg["scale"]["relative"])]:
        units = setting.transform(test, atr_test)
        for h in cfg["horizons"]:
            then = perf_counter()
            y = labels(test, units, h, cfg["target"], cfg["adverse"], cfg["pullback"])
            elapsed = perf_counter() - then
            records.append(dict(scale=setting.mode, horizon=h, elapsed=elapsed, **summary(y)))
            if setting.mode == "atr" and h == 60:
                failures(sig, y).to_csv(root / "rules.csv", index=False)
    sub = test.iloc[:5000]
    timings = {}
    for reference in (True, False):
        then = perf_counter()
        sublabels = labels(sub, atr_test[: len(sub)], reference=reference)
        timings["reference" if reference else "optimized"] = perf_counter() - then
        if reference:
            check = sublabels
        else:
            pd.testing.assert_frame_equal(sublabels, check)
    episodes = catalogue(test, atr_test, cfg["horizons"], cfg["target"], cfg["pullback"])
    episodes.to_parquet(root / "swings.parquet")
    snapshots(test, episodes, cfg["snapshots"]).to_parquet(root / "snapshots.parquet")
    info = {
        "study": params,
        "sensitivities": records,
        "matched_training_pairs": len(paired),
        "seconds_5000": timings,
        "swings": episodes.family.value_counts().to_dict(),
    }
    (root / "results.json").write_text(json.dumps(info, indent=2))
    return info


if __name__ == "__main__":
    print(study())
