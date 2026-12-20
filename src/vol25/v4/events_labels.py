"""Évaluateur V4. Aucun champ de cette table ne peut servir de prédicteur."""

from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from V4_VOL25 import pilote
from vol25.core import RESERVED, atomic, save, table
from vol25.v2 import barriers, pivots

HORIZONS = pivots.HORIZONS
H = 20160
LONGEST = max(HORIZONS)
BASE = Path(__file__).parent
INPUTS = [
    Path(__file__),
    Path(barriers.__file__),
    Path(pivots.__file__),
    Path(pilote.__file__),
    pilote.ROOT / "protocole.json",
]


def csv(file, df):
    atomic(file, lambda p: df.to_csv(p, index=False))


def market(root):
    """Refuse une chronologie invalide avant chargement des prix de la vue V4."""
    file = root / "m1.parquet"
    f = pd.read_parquet(file, columns=["t", "segment", "part"])
    t = f.t.to_numpy()
    if t.dtype != np.int64 or np.any(t % 60) or not pilote.mask_instant(t // 60).all():
        raise ValueError("Cadence ou réserve")
    if not len(t) or (np.diff(t) < 60).any() or f.isnull().any().any():
        raise ValueError("Chronologie invalide")
    if not f.part.isin(["train", "cal", "test"]).all():
        raise ValueError("Partition inconnue")
    edge = np.r_[True, np.diff(f.segment.to_numpy()) != 0]
    forced = np.r_[True, (np.diff(t) != 60) | (f.part.to_numpy()[1:] != f.part.to_numpy()[:-1])]
    if (forced & ~edge).any() or f.segment[edge].duplicated().any():
        raise ValueError("Segment réutilisé ou traversant une coupure")
    p = np.ascontiguousarray(pd.read_parquet(file, columns=list("ohlc")).to_numpy())
    pilote.check_config()
    pilote.validate(t // 60, p)
    stops = np.r_[np.flatnonzero(edge)[1:], len(t)]
    return f, p, stops


@njit(cache=True)
def _scan(o, h, l, c, ii, ends):
    """Index V2 sur les centièmes. Chaque requête est bornée à son propre segment."""
    data = barriers.tree(o, h, l, c)
    z = np.zeros((len(ii), 6), dtype=np.int32)
    for pos, i in enumerate(ii):
        j = i + 2
        stop = min(ends[pos], j + LONGEST)
        if j >= stop:
            continue
        px = o[j]
        a = barriers.contact(data, j, stop, 0, px + 1600000, px)
        b = barriers.contact(data, j, stop, 1, px - 800000, px)
        z[pos, 0] = stop - j
        if a < stop:
            z[pos, 1] = a - j + 1
        if b < stop:
            z[pos, 2] = b - j + 1
        if a == b and a < stop:
            z[pos, 3] = 1 if o[a] > px + 1600000 else 2 if o[a] <= px - 800000 else 3
        x, y, _ = barriers.excursion(data, j, min(j + H, stop), px)
        if max(x, y) > 2147483647:
            raise OverflowError("Excursion en centièmes hors domaine")
        z[pos, 4] = x
        z[pos, 5] = y
    return z


def scan(t, p, stops, ii, side, all_horizons=True):
    """Entrées continues à T + 1 minute. Aucun arrondi aux minutes effectivement présentes."""
    if side not in (-1, 1) or (np.diff(ii) <= 0).any() or (ii < 0).any() or (ii >= len(t)).any():
        raise ValueError("Index de décision ou sens invalide")
    ends = stops[stops.searchsorted(ii, side="right")]
    o, h, l, c = p.T
    args = (o, h, l, c) if side == 1 else (-o, -l, -h, -c)
    n, hit, bad, priority, mfe, mae = _scan(*args, ii, ends).T
    fill = n > 0
    raw = np.zeros(len(ii), np.int64)
    raw[fill] = o[ii[fill] + 2]
    result = {
        "t": t[ii],
        "side": np.full(len(ii), side, np.int8),
        "i": ii.astype(np.int32),
        "fill_t": np.where(fill, t[ii] + 60, -1),
        "entry": np.where(fill, raw / 100, np.nan),
        "entry_cents": raw,
        "observed": n,
        "complete": n >= H,
        "hit": hit,
        "bad": bad,
        "priority": priority,
        "mfe": np.where(fill, mfe / 100, np.nan),
        "mae": np.where(fill, mae / 100, np.nan),
        "observed_to": np.where(fill, t[ii] + (n + 1) * 60, -1),
        "follow_to": np.where(fill, t[ii] + (np.minimum(n, H) + 1) * 60, -1),
    }
    for minutes in HORIZONS:
        y = np.where((hit > 0) & (hit <= minutes), 1, np.where(n >= minutes, 0, -1))
        duration, race = barriers.outcome(
            n.astype(np.int64), hit.astype(np.int64), bad.astype(np.int64), priority, minutes
        )
        if minutes == H:
            result.update(
                y=y.astype(np.int8),
                race=race,
                race_end=np.where(fill, result["fill_t"] + duration * 60, -1),
                y_end=np.where(
                    fill, result["fill_t"] + np.where(y == 1, hit, np.minimum(H, n)) * 60, -1
                ),
            )
        if all_horizons:
            result[f"y_{minutes}"] = y.astype(np.int8)
            result[f"race_{minutes}"] = race
    df = pd.DataFrame(result)
    if (df.observed_to >= RESERVED).any() or (df.observed_to.to_numpy() > t[ends - 1]).any():
        raise AssertionError("Futur hors périmètre")
    if not np.array_equal((df.y == 1), (df.mfe > 16000)):
        raise AssertionError("Contact et excursion incohérents")
    return df


def compare_reference(df, p, stops, horizons=HORIZONS):
    """Oracle indépendant sans arbre, appliqué aux deux sens et au chemin tronqué."""
    count = 0
    for r in df.itertuples(index=False):
        end = stops[stops.searchsorted(r.i, side="right")]
        start = r.i + 2
        x = p[start : min(end, start + LONGEST)]
        if r.observed != len(x) or (len(x) and r.entry_cents != x[0, 0]):
            raise AssertionError((r.t, r.side, "remplissage"))
        if len(x):
            hi = x[:H, 1].max() - r.entry_cents
            lo = r.entry_cents - x[:H, 2].min()
            if (r.mfe, r.mae) != ((hi / 100, lo / 100) if r.side > 0 else (lo / 100, hi / 100)):
                raise AssertionError((r.t, r.side, "excursions"))
        for minutes in horizons:
            y, ordered, a, b = pilote.outcome(x, r.side, minutes)
            actual = (
                getattr(r, f"y_{minutes}") if minutes != H else r.y,
                pilote.STATUS[getattr(r, f"race_{minutes}") if minutes != H else r.race],
                r.hit if 0 < r.hit <= minutes else None,
                r.bad if 0 < r.bad <= minutes else None,
            )
            if actual != (y, ordered, a, b):
                raise AssertionError((r.t, r.side, minutes, actual, (y, ordered, a, b)))
            count += 1
    return count


def censor(grid, labels):
    """Analyse de sélection à dates communes puis bornes d'identification sans imputation."""
    rows = []
    cohort = labels.merge(grid[["t", "part", "eligible"]], on="t", validate="many_to_one")
    cohort["year"] = pd.to_datetime(cohort.t, unit="s", utc=True).dt.year
    for scope, frame in [("grid", cohort), ("eligible", cohort[cohort.eligible])]:
        for (phase, year, side), block in frame.groupby(["part", "year", "side"], observed=True):
            for minutes in HORIZONS:
                full = block.observed >= minutes
                for outcome in ("y", "race"):
                    q = block[f"{outcome}_{minutes}"]
                    uncertain = q.isin([-1, 3])
                    success = q == 1
                    n = len(q)
                    complete_rate = success[full & ~uncertain].mean()
                    pmin, pmax = success.mean(), (success | uncertain).mean()
                    rows.append(
                        {
                            "scope": scope,
                            "part": phase,
                            "year": year,
                            "side": side,
                            "minutes": minutes,
                            "target": outcome,
                            "n": n,
                            "full": full.sum(),
                            "removed": (~full).sum(),
                            "no_entry": (block.observed == 0).sum(),
                            "full_hits": (success & full).sum(),
                            "hit_before_cut": (success & ~full).sum(),
                            "adverse_before_cut": ((q == 2) & ~full).sum(),
                            "ambiguous": (q == 3).sum(),
                            "unresolved": (q == -1).sum(),
                            "full_rate": complete_rate,
                            "resolved_rate": success[~uncertain].mean(),
                            "lower": pmin,
                            "upper": pmax,
                            "selection_low": complete_rate - pmax,
                            "selection_high": complete_rate - pmin,
                        }
                    )
    return pd.DataFrame(rows)


def labels(root):
    f, p, stops = market(root)
    grid = pd.read_parquet(root / "grid.parquet")
    ii = grid.i.to_numpy(np.int64)
    np.testing.assert_array_equal(f.t.to_numpy()[ii], grid.t)
    np.testing.assert_array_equal(f.segment.to_numpy()[ii], grid.segment)
    np.testing.assert_array_equal(f.part.to_numpy()[ii], grid.part)
    np.testing.assert_array_equal(np.flatnonzero(f.t.to_numpy() % 14400 == 0), ii)
    lab = pd.concat(
        [scan(f.t.to_numpy(), p, stops, ii, d) for d in (-1, 1)], ignore_index=True
    ).sort_values(["t", "side"], ignore_index=True)
    np.testing.assert_array_equal(lab.observed.to_numpy()[::2], lab.observed.to_numpy()[1::2])
    exact = compare_reference(lab, p, stops)
    out = root / "events"
    save(
        out / "parity.json",
        {"h4": len(grid), "directions": len(lab), "tests": exact, "discrepancies": 0},
    )
    csv(out / "censor.csv", censor(grid, lab))
    table(out / "labels.parquet", lab)
