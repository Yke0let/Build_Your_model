"""Régressions multinomiales par intervalle de premier passage, NumPy CPU."""
from dataclasses import dataclass
import numpy as np
from .metric import StandardEncoder
from .risks import integer_vector, validate_outcomes


@dataclass(frozen=True)
class Forecast:
    # Une ligne par décision, une colonne par échéance croissante.
    horizons: np.ndarray
    target_lower: np.ndarray
    target_upper: np.ndarray
    adverse_lower: np.ndarray
    adverse_upper: np.ndarray
    survival: np.ndarray


def _softmax(a):
    p = np.exp(a - a.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def _logit(x, y, weights, ridge, iterations):
    """Descente accélérée à pas borné par la courbure du logit régularisé."""
    classes, codes = np.unique(y, return_inverse=True)
    weights = weights / weights.sum()
    if len(classes) == 1:
        return classes, np.zeros((x.shape[1], 1))
    truth = np.eye(len(classes))[codes]
    gram = x.T @ (weights[:, None] * x)
    lip = 0.5 * np.linalg.eigvalsh(gram)[-1] + ridge
    beta = np.zeros((x.shape[1], len(classes)))
    work = beta.copy()
    for i in range(iterations):
        grad = x.T @ (weights[:, None] * (_softmax(x @ work) - truth))
        grad[1:] += ridge * work[1:]
        update = work - grad/lip
        work = update + (i / (i+3.)) * (update-beta)
        beta = update
    return classes, beta


class DiscreteHazard:
    """Apprendre sur un passé purgé. Les entrées sont fixées à la décision.

    Chaque intervalle prédit, sous condition de survie, soit aucun événement,
    soit une première cible, une première invalidation ou une ambiguïté. Une
    cause absente du passé d'un intervalle reçoit une masse nulle. C'est une
    limite de cette référence sur les événements rares. Une censure dans un
    intervalle retire son étiquette incomplète. Quantifier le biais possible
    par des bornes et des grilles de temps plus fines en présence de trous.
    """
    def __init__(self, horizons=(240,720,1440,4320,10080,20160), *, ridge=.1, iterations=100):
        h = integer_vector(horizons, "horizons")
        if np.any(h < 1) or np.any(h[1:] <= h[:-1]) or not np.isfinite(ridge) or ridge <= 0:
            raise ValueError("échéances strictement croissantes et pénalité positive requises")
        if not isinstance(iterations, (int, np.integer)) or iterations < 1:
            raise ValueError("nombre de pas incorrect")
        self.horizons, self.ridge, self.iterations = h.copy(), ridge, iterations

    def fit(self, X, duration, status, groups):
        d, s = validate_outcomes(duration, status, int(self.horizons[-1]))
        g = integer_vector(groups, "groups")
        if len(g) != len(d) or len(X) != len(d):
            raise ValueError("données désalignées")
        self.scaler_ = StandardEncoder().fit(X)
        x = np.column_stack([np.ones(len(d)), self.scaler_.transform(X)])
        self.models_, self.n_risk_ = [], []
        left = 0
        for right in self.horizons:
            keep = (d > left) & ((d >= right) | (s > 0))
            self.n_risk_.append(int(keep.sum()))
            if not keep.any():
                self.models_.append(None)
            else:
                _, codes, counts = np.unique(g[keep], return_inverse=True, return_counts=True)
                y = np.where((d[keep] <= right) & (s[keep] > 0), s[keep], 0)
                self.models_.append(_logit(x[keep], y, 1/counts[codes],
                                           self.ridge, self.iterations))
            left = right
        return self

    def predict(self, X):
        """Incidences cumulées par horizon, NaN si le suivi ne permet pas d'extrapoler."""
        z = np.column_stack([np.ones(len(X)), self.scaler_.transform(X)])
        survival = np.ones(len(z))
        mass = np.zeros((len(z), 3))
        all_steps = []
        for model in self.models_:
            if model is None:
                missing = survival != 0
                mass[missing] = np.nan
                survival[missing] = np.nan
            else:
                classes, beta = model
                p = np.zeros((len(z),4))
                p[:,classes] = _softmax(z @ beta)
                mass += survival[:,None] * p[:,1:]
                survival *= p[:,0]
            all_steps.append(np.column_stack([mass, survival]))
        a,b,tie,remaining = np.stack(all_steps,axis=1).transpose(2,0,1)
        return Forecast(self.horizons.copy(), a, a+tie, b, b+tie, remaining)
