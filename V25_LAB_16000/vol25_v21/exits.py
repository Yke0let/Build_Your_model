"""Arrêt optimal hors ligne pour une position simulée déjà ouverte.

À chaque date t, sortir vaut le gain net réalisable de suite. Conserver vaut
l'espérance estimée du gain à une sortie ultérieure. Le dernier pas impose la
liquidation. La récompense est terminale, sans actualisation. Le gain fourni
inclut déjà sens, frais et latence, tous comptés une seule fois.

Hypothèses : pas d'impact, historique complet après chaque entrée admissible,
même grille de décision pour tous les épisodes. Inclure les échecs et les
périodes ordinaires. Les données censurées ne doivent pas être complétées avec
un gain fictif. Ce modèle ne décide ni de l'entrée, ni du sens, ni de la taille.
"""

import operator

import numpy as np


def _panel(X):
    x = np.asarray(X, dtype=float)
    if x.ndim != 3 or min(x.shape) < 1:
        raise ValueError("X doit avoir la forme (épisodes, dates, variables) non vide.")
    return x


def _positive(v):
    v = float(v)
    if not np.isfinite(v) or v <= 0:
        raise ValueError("Valeur strictement positive et finie requise.")
    return v


def _fit_value(x, y, ridge):
    # Ridge sur une erreur moyenne. L'ordonnée à l'origine reste libre.
    center, base = x.mean(axis=0), y.mean()
    scale = x.std(axis=0)
    scale[(np.ptp(x, axis=0) == 0) | (scale == 0)] = 1
    z = (x - center) / scale
    gram = z.T @ z + len(z) * ridge * np.eye(z.shape[1])
    beta = np.linalg.solve(gram, z.T @ (y - base)) / scale
    return center, beta, base


def _value(model, x):
    center, beta, base = model
    return base + (x - center) @ beta


class ExitPolicy:
    """Régression à rebours de type Longstaff-Schwartz à blocs croissants.

    X[i, t] contient seulement les informations disponibles à la décision.
    La première colonne est le gain de liquidation net au pas t. Trier les
    épisodes indépendants du plus ancien au plus récent et purger les
    chevauchements avant l'appel. Les sorties de modèles utilisées comme
    variables doivent elles-mêmes être obtenues hors entraînement.

    Pour tout bloc sauf le premier, une politique auxiliaire apprise sur
    les blocs antérieurs produit les gains de continuation réalisés. Ces
    cibles entraînent la politique finale. À l'avant-dernier pas, toutes
    les lignes sont utilisables car la liquidation future est obligatoire.
    Réserver une période ultérieure distincte pour évaluer la politique.
    """

    def __init__(self, *, ridge=1e-3, blocks=4):
        self.ridge = _positive(ridge)
        self.blocks = operator.index(blocks)
        if self.blocks < 2:
            raise ValueError("Prévoir au moins deux blocs.")

    def fit(self, X, net):
        x = _panel(X)
        gains = np.asarray(net, dtype=float)
        n, steps, dim = x.shape
        if not np.isfinite(x).all() or not np.array_equal(gains, x[:, :, 0]):
            raise ValueError("Données finies et net identique à X[:, :, 0] requis.")
        if steps >= 3 and n < 2:
            raise ValueError("Deux épisodes indépendants au minimum sont requis.")
        cuts = np.linspace(0, n, min(self.blocks, n) + 1, dtype=np.intp)
        # future[a:b] = gain à la sortie décidée après t sur le bloc [a,b[.
        # Les trajectoires des politiques auxiliaires restent séparées.
        future = gains[:, -1].copy()
        train = [future[:a].copy() for a in cuts[1:-1]]
        models = []
        for t in range(steps - 2, -1, -1):
            first = 0 if t == steps - 2 else cuts[1]
            models.append(_fit_value(x[first:, t], future[first:], self.ridge))
            if t == 0:
                break
            for j, (a, b) in enumerate(zip(cuts[1:-1], cuts[2:])):
                aux = _fit_value(x[:a, t], train[j], self.ridge)
                close = gains[:b, t] >= _value(aux, x[:b, t])
                train[j] = np.where(close[:a], gains[:a, t], train[j])
                future[a:b] = np.where(close[a:b], gains[a:b, t], future[a:b])
        self.models_ = tuple(reversed(models))
        self.n_features_ = dim
        return self

    def should_exit(self, t, X_t):
        """Décision causale sur un lot d'états courants. Sortir en cas d'égalité."""
        if not hasattr(self, "models_"):
            raise RuntimeError("Entraîner la politique avant le rejeu.")
        t = operator.index(t)
        x = np.asarray(X_t, dtype=float)
        if not 0 <= t <= len(self.models_):
            raise ValueError("Date de décision hors horizon.")
        if x.ndim != 2 or x.shape[1] != self.n_features_ or not np.isfinite(x).all():
            raise ValueError("États courants non finis ou de dimension incorrecte.")
        if t == len(self.models_):
            return np.ones(len(x), dtype=bool)
        return x[:, 0] >= _value(self.models_[t], x)

    def predict_exit(self, X):
        """Premier indice de sortie par épisode. Le rejeu ignore les états après sortie."""
        if not hasattr(self, "models_"):
            raise RuntimeError("Entraîner la politique avant le rejeu.")
        x = _panel(X)
        if x.shape[1:] != (len(self.models_) + 1, self.n_features_):
            raise ValueError("Horizon ou nombre de variables incompatible.")
        exits = np.empty(len(x), dtype=np.intp)
        live = np.arange(len(x))
        for t in range(x.shape[1]):
            close = self.should_exit(t, x[live, t])
            exits[live[close]] = t
            live = live[~close]
            if not live.size:
                break
        return exits


def hold_exit(X):
    """Référence de liquidation à échéance."""
    x = _panel(X)
    return np.full(len(x), x.shape[1] - 1, dtype=np.intp)


def _first_or_end(mask):
    mask[:, -1] = True
    return mask.argmax(axis=1)


def _gains(X):
    gains = _panel(X)[:, :, 0]
    if not np.isfinite(gains).all():
        raise ValueError("Les gains doivent être finis.")
    return gains


def barrier_exit(X, *, target, adverse):
    """Gain net > cible ou perte nette >= limite à une date de décision.

    Comparateur de sortie discret. Pour les événements haute/basse fréquence,
    calculer séparément les franchissements sur les prix exécutables M1.
    """
    gains = _gains(X)
    return _first_or_end((gains > _positive(target)) | (gains <= -_positive(adverse)))


def trailing_exit(X, *, setback):
    """Sortir si le recul depuis le meilleur gain net observé atteint setback."""
    gains = _gains(X)
    return _first_or_end(np.maximum.accumulate(gains, axis=1) - gains >= _positive(setback))
