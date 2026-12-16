"""Deux distances CPU sur des descripteurs déjà calculés à la date de décision.

L'appelant isole un sens et un pli d'apprentissage purgé. Il exclut les cas
ambigus ou censurés de l'apprentissage supervisé. Les distances ne sont pas des
probabilités. La recherche historique et sa calibration restent hors du module.
"""
from numbers import Integral

import numpy as np


def _matrix(X, n_features=None):
    a = np.asarray(X)
    if a.ndim != 2 or not a.shape[1] or (n_features is None and not len(a)):
        raise ValueError("X doit être une matrice de descripteurs non vide.")
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("Descripteurs numériques réels et finis requis.")
    if n_features is not None and n_features != a.shape[1]:
        raise ValueError("Le nombre de descripteurs a changé.")
    return a


class StandardEncoder:
    """Témoin de distance euclidienne après centrage et réduction du passé."""

    def fit(self, X, y=None, groups=None):
        a = _matrix(X)
        self.mean_ = a.mean(axis=0, dtype=np.float64)
        std = a.std(axis=0, dtype=np.float64)
        self.scale_ = np.where(std > 0, std, 1.0)
        return self

    def transform(self, X):
        if not hasattr(self, "mean_"):
            raise RuntimeError("Appeler fit avant transform.")
        a = _matrix(X, len(self.mean_))
        return (a - self.mean_) / self.scale_


class _Pool:
    """Index des lignes d'une classe, trié une seule fois par épisode."""

    def __init__(self, rows, codes):
        self.rows = rows[np.argsort(codes[rows], kind="stable")]
        self.ids, self.starts, self.counts = np.unique(
            codes[self.rows], return_index=True, return_counts=True
        )
        if len(self.ids) < 2:
            raise ValueError("Il faut au moins deux épisodes distincts par classe.")

    def draw(self, rng, size, excluded=None):
        # Tirer un épisode puis une ligne évite de surpondérer les longues séries.
        if excluded is None:
            i = rng.integers(len(self.ids), size=size)
        else:
            pos = np.searchsorted(self.ids, excluded)
            skip = self.ids[np.minimum(pos, len(self.ids) - 1)] == excluded
            i = rng.integers(len(self.ids) - skip)
            i += skip & (i >= pos)
        row = self.rows[self.starts[i] + rng.integers(self.counts[i])]
        return row, self.ids[i]


def _pools(y, groups, n):
    y, g = np.asarray(y), np.asarray(groups)
    if y.shape != (n,) or y.dtype.kind not in "biuf" or not np.isin(y, [0, 1]).all():
        raise ValueError("y doit contenir une issue résolue 0 ou 1 par ligne.")
    if g.shape != (n,):
        raise ValueError("Un identifiant d'épisode par ligne est requis.")
    if g.dtype.kind == "O" and all(isinstance(v, str) for v in g):
        g = g.astype(str)
    if g.dtype.kind in "iuf":
        valid = np.isfinite(g).all()
    else:
        valid = g.dtype.kind in "US" and (np.char.str_len(g) > 0).all()
    if not valid:
        raise ValueError("Identifiants d'épisodes non vides et homogènes requis.")
    _, codes = np.unique(g, return_inverse=True)
    return [_Pool(np.flatnonzero(y == c), codes) for c in (0, 1)]


def _pairs(pools, rng, per_kind):
    # Les quatre directions de paires 00, 01, 10 et 11 sont équiprobables.
    left, right, same = [], [], []
    for i in range(2):
        a, ids = pools[i].draw(rng, 2 * per_kind)
        left.append(a)
        for j in range(2):
            excluded = ids[j * per_kind : (j + 1) * per_kind]
            b, _ = pools[j].draw(rng, per_kind, excluded)
            right.append(b)
            same.append(np.full(per_kind, i == j))
    return np.concatenate(left), np.concatenate(right), np.concatenate(same)


def _objective(xa, xb, same, params):
    # Deux branches partagent exactement les mêmes poids et biais.
    w, bias = params
    a, b = np.tanh(xa @ w + bias), np.tanh(xb @ w + bias)
    delta = a - b
    d = np.linalg.norm(delta, axis=1)
    # Perte contrastive euclidienne avec une marge de 1.
    loss = np.mean(np.where(same, d**2, np.maximum(1.0 - d, 0.0)**2))
    coef = np.where(same, 1.0, np.minimum(d - 1.0, 0.0) / np.maximum(d, 1e-12))
    grad = (2.0 / len(d)) * coef[:, None] * delta
    da, db = grad * (1 - a**2), -grad * (1 - b**2)
    return float(loss), (xa.T @ da + xb.T @ db, (da + db).sum(axis=0))


class PairEncoder:
    """Petit réseau siamois à projection tanh, entraîné par Adam sur CPU.

    Le nombre de pas par époque est borné de 8 à 1024, avec 256 paires par
    pas. loss_history_ suit des paires fixes du jeu d'apprentissage, avant
    entraînement puis après chaque époque. Ce suivi ne mesure pas la qualité
    des voisins sur de nouvelles périodes.
    """

    def __init__(self, embedding_dim=8, epochs=12, seed=0):
        for value, lower in ((embedding_dim, 1), (epochs, 1), (seed, 0)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < lower:
                raise ValueError("Dimensions et époques positives, graine entière ≥ 0.")
        self.embedding_dim, self.epochs, self.seed = embedding_dim, epochs, seed

    def fit(self, X, y, groups):
        a = _matrix(X)
        pools = _pools(y, groups, len(a))
        scaler = StandardEncoder().fit(a)
        rng = np.random.default_rng(self.seed)
        shape = (a.shape[1], self.embedding_dim)
        params = [rng.normal(0, 1 / np.sqrt(shape[0]), shape), np.zeros(shape[1])]
        first, second = ([np.zeros_like(p) for p in params] for _ in range(2))

        def batch(per_kind):
            i, j, same = _pairs(pools, rng, per_kind)
            return scaler.transform(a[i]), scaler.transform(a[j]), same

        check = batch(128)
        history = [_objective(*check, params)[0]]
        steps = min(1024, max(8, sum(len(p.ids) for p in pools) // 128))
        t = 0
        for _ in range(self.epochs):
            for _ in range(steps):
                t += 1
                _, grads = _objective(*batch(64), params)
                for p, m, v, g in zip(params, first, second, grads):
                    m *= 0.9
                    m += 0.1 * g
                    v *= 0.999
                    v += 0.001 * g**2
                    p -= 0.01 * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
            history.append(_objective(*check, params)[0])
        if not np.isfinite(history).all():
            raise FloatingPointError("Perte contrastive non finie.")
        self.scaler_, self.params_, self.loss_history_ = scaler, params, history
        return self

    def transform(self, X):
        if not hasattr(self, "params_"):
            raise RuntimeError("Appeler fit avant transform.")
        w, bias = self.params_
        return np.tanh(self.scaler_.transform(X) @ w + bias)
