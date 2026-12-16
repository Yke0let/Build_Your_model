"""IRL expérimental à entropie causale maximale pour l'arrêt en position.

Un pas est une décision, 0 signifie conserver et 1 liquider. Une liquidation
termine l'épisode. Elle est imposée au dernier pas. Le modèle reçoit la loi
P(s'|s,conserver) et des descripteurs fixes par couple (état, action). Il
estime les poids d'une récompense linéaire par appariement des occupations
attendues à celles des démonstrations. Température 1 et horizon fini, sans
actualisation. En présence de transitions stochastiques, ce critère diffère
de la vraisemblance empirique des seules actions.

Hypothèses à vérifier en dehors de cette API
- Décisions complètes, à pas régulier, en rejeu sans visibilité du futur.
- États et descripteurs observables, coûts cohérents, transitions stationnaires
  apprises sur le passé du pli et valables pour une position conservée.
- L'horodatage et la provenance sont déclaratifs. Ces contrôles ne peuvent
  détecter une fuite à l'intérieur d'un état, une sélection de gagnants ou une
  déclaration inexacte. La récompense n'est généralement pas identifiable de
  façon unique. Son échelle ne mesure aucun rendement financier.
- Avec peu de trajectoires ou une dynamique mal estimée, certaines occupations
  observées peuvent être irréalisables en moyenne. Le dual peut devenir négatif.
  Vérifier la sensibilité à la pénalisation et aux transitions sur le passé.

Pour la validation, figer la politique puis rejouer des épisodes ultérieurs
avec le même moteur d'exécution que les témoins. Le choix d'entrer, de rester
hors marché ou d'inverser le sens ne fait pas partie de ce modèle.
"""

from collections import deque
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ExitDemo:
    """Un épisode entier à partir de l'entrée, sortie comprise.

    Chaque ligne donne l'état connu, l'action, l'heure de disponibilité des
    informations de l'état, puis celle de la décision. Utiliser des dates UTC
    Unix entières, toutes dans la même unité. Déclarer explicitement
    provenance="blind_replay" et oracle=False pour les démonstrations réelles.
    """

    states: Sequence[int]
    actions: Sequence[int]
    available_at: Sequence[int]
    decided_at: Sequence[int]
    provenance: str | None = None
    oracle: bool | None = None


def _int_at_least(value, floor, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < floor:
        raise ValueError(f"{name} doit être un entier ≥ {floor}")
    return int(value)


def _dual(w, P, features, initial, observed, horizon, l2):
    """Valeur du dual régularisé, gradient d'occupation et politique causale."""
    reward = features @ w
    prob = np.empty((horizon, len(P), 2))
    prob[-1] = (0.0, 1.0)
    value = reward[:, 1]
    for t in range(horizon - 2, -1, -1):
        keep = reward[:, 0] + P @ value
        leave = reward[:, 1]
        value = np.logaddexp(keep, leave)
        prob[t, :, 0] = np.exp(keep - value)
        prob[t, :, 1] = np.exp(leave - value)

    # Masse non terminale uniquement. Sortir retire la trajectoire du risque.
    live = initial
    visits = np.zeros_like(prob[0])
    for t in range(horizon):
        flow = live[:, None] * prob[t]
        visits += flow
        if t + 1 < horizon:
            live = flow[:, 0] @ P
    expected = np.einsum("sa,saf->f", visits, features)
    loss = initial @ value - observed @ w + 0.5 * l2 * (w @ w)
    return loss, expected - observed + l2 * w, prob


def _precondition(gradient, memory):
    """Produit de l'inverse hessien approché par le gradient, via L-BFGS."""
    q = gradient.copy()
    if not memory:
        return q
    coefficients = []
    for delta, change, rho in reversed(memory):
        a = rho * (delta @ q)
        coefficients.append(a)
        q -= a * change
    delta, change, _ = memory[-1]
    q *= (delta @ change) / (change @ change)
    for (delta, change, rho), a in zip(memory, reversed(coefficients)):
        q += (a - rho * (change @ q)) * delta
    return q


class CausalExitIRL:
    """Estime une politique discrète de maintien ou de liquidation.

    Une instance de test accepte exclusivement la provenance "synthetic_test".
    En mode normal, seules les déclarations "blind_replay" sont admissibles.
    Indiquer explicitement le mode empêche un mélange accidentel des cohortes.
    """

    def __init__(self, horizon, *, l2=0.01, max_iter=300, tol=1e-7, synthetic_test=False):
        self.horizon = _int_at_least(horizon, 2, "horizon")
        self.max_iter = _int_at_least(max_iter, 1, "max_iter")
        for name, v in (("l2", l2), ("tol", tol)):
            if isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v) or v <= 0:
                raise ValueError(f"{name} doit être fini et strictement positif")
        if not isinstance(synthetic_test, bool):
            raise ValueError("synthetic_test doit être booléen")
        self.l2, self.tol, self.synthetic_test = float(l2), float(tol), synthetic_test

    def _statistics(self, demos, P, features, cutoff):
        source = "synthetic_test" if self.synthetic_test else "blind_replay"
        initial = np.zeros(len(P))
        observed = np.zeros(features.shape[2])
        count = 0
        for d in demos:
            if not isinstance(d, ExitDemo) or d.provenance != source or d.oracle is not False:
                raise ValueError(f"Déclarer provenance={source!r} et oracle=False")
            rows = tuple(np.asarray(v) for v in (d.states, d.actions, d.available_at, d.decided_at))
            if any(x.ndim != 1 or x.dtype.kind not in "iu" for x in rows):
                raise ValueError("Quatre vecteurs entiers sont requis")
            s, a, known, times = rows
            if not 1 <= len(s) <= self.horizon or any(len(x) != len(s) for x in rows):
                raise ValueError("Épisode vide, désaligné ou dépassant l'horizon")
            if np.any(s < 0) or np.any(s >= len(P)):
                raise ValueError("État hors de la grille")
            if a[-1] != 1 or np.any(a[:-1] != 0):
                raise ValueError("La sortie doit être unique et terminer la trajectoire")
            if (np.any(known < 0) or np.any(known > times)
                    or np.any(times[1:] <= times[:-1]) or int(times[-1]) >= cutoff):
                raise ValueError("Chronologie invalide, état indisponible ou décision hors pli")
            if np.any(P[s[:-1], s[1:]] <= 0):
                raise ValueError("Transition de maintien impossible selon la matrice fournie")
            initial[s[0]] += 1
            observed += features[s, a].sum(axis=0)
            count += 1
        if count == 0:
            raise ValueError("Aucune démonstration recevable")
        return initial / count, observed / count, count

    def fit(self, transition, features, demonstrations, *, cutoff, model_available_at):
        """Apprend sur des épisodes résolus avant la borne exclusive cutoff.

        transition a la forme (S,S) et features la forme (S,2,F). Les
        descripteurs doivent être mis à l'échelle sur le passé. model_available_at
        désigne la dernière disponibilité des données ayant servi à établir
        cette grille et sa dynamique, dans la même unité temporelle que cutoff.

        Après fit, policy_[t,s,a] est une probabilité d'action, coef_ le vecteur de
        poids, reward_[s,a] la récompense et loss_history_ le critère minimisé.
        Vérifier converged_ avant toute interprétation. Une convergence numérique
        n'atteste ni la qualité des données ni la fiabilité hors échantillon.
        """
        cutoff = _int_at_least(cutoff, 1, "cutoff")
        if _int_at_least(model_available_at, 0, "model_available_at") >= cutoff:
            raise ValueError("Grille ou transitions estimées hors pli")
        P = np.asarray(transition, dtype=float)
        phi = np.asarray(features, dtype=float)
        if (P.ndim != 2 or len(P) == 0 or P.shape[1] != len(P)
                or not np.isfinite(P).all() or np.any(P < 0)
                or not np.allclose(P.sum(axis=1), 1.0, rtol=0, atol=1e-7)):
            raise ValueError("Matrice de transition non stochastique")
        P = P / P.sum(axis=1, keepdims=True)
        if (phi.ndim != 3 or phi.shape[:2] != (len(P), 2)
                or not phi.shape[2] or not np.isfinite(phi).all()):
            raise ValueError("Descripteurs finis attendus au format (S,2,F)")
        initial, observed, count = self._statistics(demonstrations, P, phi, cutoff)
        args = (P, phi, initial, observed, self.horizon, self.l2)
        w = np.zeros(phi.shape[2])
        loss, grad, prob = _dual(w, *args)
        history = [float(loss)]
        memory = deque(maxlen=10)
        for _ in range(self.max_iter):
            if np.max(np.abs(grad)) <= self.tol:
                break
            direction = _precondition(grad, memory)
            slope = grad @ direction
            if slope <= 0 or not np.isfinite(slope):
                memory.clear()
                direction, slope = grad, grad @ grad
            # Recherche linéaire d'Armijo. Une paire à courbure douteuse
            # n'entre jamais dans l'approximation de l'inverse hessien.
            step = 1.0
            for _ in range(60):
                trial = w - step * direction
                val, g, pi = _dual(trial, *args)
                if np.isfinite(val) and val <= loss - 1e-4 * step * slope:
                    delta, change = trial - w, g - grad
                    curvature = delta @ change
                    if curvature > 1e-10 * np.linalg.norm(delta) * np.linalg.norm(change):
                        memory.append((delta, change, 1.0 / curvature))
                    w, loss, grad, prob = trial, val, g, pi
                    history.append(float(loss))
                    break
                step *= 0.5
            else:
                break
        self.coef_, self.policy_, self.reward_ = w, prob, phi @ w
        self.loss_history_, self.n_iter_ = history, len(history) - 1
        self.n_episodes_, self.cutoff_ = count, cutoff
        self.converged_ = bool(np.max(np.abs(grad)) <= self.tol)
        return self
