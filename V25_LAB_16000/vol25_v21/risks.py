"""Incidences cumulées avec deux risques concurrents et cas indécidables."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Incidence:
    horizons: np.ndarray
    target_lower: np.ndarray
    target_upper: np.ndarray
    adverse_lower: np.ndarray
    adverse_upper: np.ndarray
    survival: np.ndarray
    at_risk: np.ndarray
    supported: np.ndarray


def integer_vector(values, name):
    a = np.asarray(values)
    if a.ndim != 1 or not len(a) or a.dtype.kind not in 'iu':
        raise ValueError(f"{name} doit être un vecteur entier non vide")
    if a.dtype.kind == 'u' and np.any(a > np.iinfo(np.int64).max):
        raise ValueError(f"{name} hors plage int64")
    return a.astype(np.int64, copy=False)


def validate_outcomes(duration, status, horizon):
    """Schéma commun de first_passage. L'expiration est observée à horizon."""
    d = integer_vector(duration, 'duration')
    s = integer_vector(status, 'status')
    if (not isinstance(horizon, (int, np.integer)) or isinstance(horizon, bool)
            or not 0 < horizon < 2**31):
        raise ValueError('horizon entier positif requis')
    if (s.shape != d.shape or np.any(d < 1) or np.any(d > horizon)
            or np.any(~np.isin(s, [-1, 0, 1, 2, 3]))
            or np.any((s == 0) & (d != horizon))
            or np.any((s == -1) & (d >= horizon))):
        raise ValueError('issues incohérentes avec la durée ou l’horizon')
    return d, s


def incidence(duration, status, horizons, *, horizon=20160):
    """Aalen–Johansen non paramétrique sur une cohorte (une ligne par épisode).

    Événements traités avant les censures à temps égal. Les doubles contacts
    forment une troisième cause dont la masse borne les deux autres.
    L'estimation suppose la censure non informative conditionnellement à la
    cohorte. Les bornes portent sur l'ordre intrabarre, pas sur l'incertitude
    d'échantillonnage. Pas d'extrapolation après épuisement du suivi.
    """
    d, s = validate_outcomes(duration, status, horizon)
    h = integer_vector(horizons, 'horizons')
    if np.any((h < 1) | (h > horizon)):
        raise ValueError('échéance hors du suivi programmé')
    t, ix, counts = np.unique(d, return_inverse=True, return_counts=True)
    n_risk = np.cumsum(counts[::-1])[::-1]
    events = np.column_stack(
        [np.bincount(ix[s == code], minlength=len(t)) for code in (1, 2, 3)]
    )
    hazard = events / n_risk[:, None]
    surv = np.r_[1., np.cumprod(1. - events.sum(axis=1) / n_risk)]
    cumulative = np.vstack([np.zeros(3), (surv[:-1, None] * hazard).cumsum(axis=0)])
    j = np.searchsorted(t, h, side='right')
    risk = np.r_[n_risk, 0][np.searchsorted(t, h, side='left')]
    enough = (risk > 0) | (surv[j] == 0)
    a, b, tie = np.where(enough[:, None], cumulative[j], np.nan).T
    return Incidence(h, a, a + tie, b, b + tie, np.where(enough, surv[j], np.nan),
                     risk, enough)
