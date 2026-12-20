"""Contrôles indépendants. Prix en centièmes et temps UTC d'ouverture en secondes."""

import numpy as np
from numba import njit

LEVEL = 1_600_000
STOP = 800_000
LIMIT_M1 = 20160
FEE = 10000


@njit
def first_passage(t, op, high, low, d):
    """Deux piles monotones de nouveaux records, sans arbre de segments V2."""
    n = len(t)
    answer = np.zeros((n, 4), np.int32)
    more = np.empty(n, np.int32)
    less = np.empty(n, np.int32)
    end = n
    for j in range(n - 1, 1, -1):
        if j + 1 < n and t[j + 1] != t[j] + 60:
            end = j + 1
        u = j + 1
        while u < end and high[u] <= high[j]:
            u = more[u]
        more[j] = u
        v = j + 1
        while v < end and low[v] >= low[j]:
            v = less[v]
        less[j] = v
        i = j - 2
        if t[j] != t[i] + 120:
            continue
        right = min(j + 40320, end)
        answer[i, 0] = right - j
        up = op[j] + (LEVEL + 1 if d > 0 else STOP)
        down = op[j] - (STOP if d > 0 else LEVEL + 1)
        a, b = j, j
        while a < right and high[a] < up:
            a = more[a]
        while b < right and low[b] > down:
            b = less[b]
        if a < right:
            answer[i, 1 if d > 0 else 2] = a - j + 1
        if b < right:
            answer[i, 2 if d > 0 else 1] = b - j + 1
        if a == b and a < right:
            if op[a] >= up:
                answer[i, 3] = 1 if d > 0 else 2
            if op[a] <= down:
                answer[i, 3] = 2 if d > 0 else 1
    return answer


@njit
def confirmations(t, p, base, width, count):
    """Contrôle de la minute d'origine et des confirmations sur la grille UTC."""
    origins = np.arange(len(t))
    out = np.zeros(len(t), np.int8)
    start = -1
    remaining = count
    pullback = False
    for i in range(len(t)):
        if start >= 0 and (i - start > 4320 or t[i] - t[i - 1] != 60 or base[i] == -base[start]):
            start = -1
        if start < 0:
            if base[i] != 0:
                start = i
                remaining = count
                pullback = False
            continue
        side = base[start]
        if width:
            if (
                (t[i] // 60 + 1) % width == 0
                and i >= start + width
                and side * (p[i, 3] - p[i - width + 1, 0]) > 0
            ):
                remaining -= 1
        else:
            if pullback and side * (p[i, 3] - p[i, 0]) > 0:
                remaining = 0
            if side * (p[i, 3] - p[start, 3]) <= -100000:
                pullback = True
        if not remaining:
            out[i] = side
            origins[i] = start
            start = -1
    return out, origins


@njit
def trajectory(t, p, a, b, d, exit_time, reason, trailing, target, horizon):
    """Vérification OHLC conditionnelle aux indices de sortie archivés. Aucun prix futur simulé."""
    entry = p[a, 0]
    peak = 0
    trough = 0
    giveback = 0
    first = -1
    crossed = -1
    hi_idx = 1 if d > 0 else 2
    lo_idx = 2 if d > 0 else 1
    tied = 0
    gross = 0
    for j in range(a, b + 1):
        o = d * (p[j, 0] - entry)
        h = d * (p[j, hi_idx] - entry)
        lo = d * (p[j, lo_idx] - entry)
        c = d * (p[j, 3] - entry)
        floor = peak - STOP if trailing else -STOP
        gap = j > a and t[j] - t[j - 1] != 60
        regular = j < b or reason == "horizon" or reason == "boundary"
        if regular:
            if gap or lo <= floor or (target and h > LEVEL):
                raise ValueError("Position ouverte après un événement terminal")
            gross = c
            if j == b and exit_time != t[j] + 60:
                raise ValueError("Liquidation en clôture attendue")
        else:
            if gap != (reason == "gap"):
                raise ValueError("Lacune de marché")
            if exit_time == t[j]:
                gross = o
                if not gap:
                    if (o <= floor) != (reason == "stop" or reason == "trailing"):
                        raise ValueError("Barrière à l'ouverture")
                    if (target and o > LEVEL) != (reason == "target"):
                        raise ValueError("Cible à l'ouverture")
            elif exit_time == t[j] + 60:
                if gap or o <= floor or (target and o > LEVEL):
                    raise ValueError("Décision intrabar tardive")
                if lo <= floor and h > LEVEL and first < 0:
                    tied = 1
                if reason == "target" and h > LEVEL and target:
                    gross = LEVEL + 1
                elif (
                    reason == "stop"
                    and floor == -STOP
                    and lo <= floor
                    or reason == "trailing"
                    and trailing
                    and floor > -STOP
                    and lo <= floor
                ):
                    gross = floor
                else:
                    raise ValueError("Prix de contact hors barre")
            else:
                raise ValueError("Horodatage de sortie introuvable")
            h = max(o, gross)
            lo = min(o, gross)
        if h > LEVEL and first < 0:
            first = j
            crossed = t[j] + (60 if o <= LEVEL else 0)
        giveback = max(giveback, peak - lo, h - gross)
        peak = max(peak, h)
        trough = min(trough, lo)
    if (
        b - a + 1 > horizon
        or (reason == "horizon" and b - a + 1 != horizon)
        or (reason == "boundary" and b != len(t) - 1)
    ):
        raise ValueError("Durée hors horizon")
    return gross, gross - FEE, peak, -trough, giveback, first, crossed, tied


@njit
def check_paths(t, p, records, reasons, trailing, target, horizon):
    out = np.empty((len(records), 8), np.int64)
    for k in range(len(records)):
        a, b, d, end, reason = records[k]
        out[k, :] = trajectory(t, p, a, b, d, end, reasons[reason], trailing[k], target[k], horizon[k])
    return out
