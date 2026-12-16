"""Banque exacte pour un pli, une direction et une unité de prix."""
import numpy as np
from .risks import incidence, integer_vector, validate_outcomes


# Minutes UTC depuis 1970-01-01. Fin 2024 exclusive pour le profil de recherche.
LOCK = int(np.datetime64('2025-01-01T00:00', 'm').astype('int64'))


def _matrix(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not x.size or not np.all(np.isfinite(x)):
        raise ValueError('X doit être une matrice finie non vide')
    return x


class PatternBank:
    """Référence CPU. Fournir une nouvelle instance d'encodeur par banque.

    Les groupes doivent être définis sans information future. Le même groupe
    ne peut fournir qu'un voisin. Les groupes d'analyse rétrospectifs du test
    ne sont jamais des descripteurs ni des clés de recherche.
    """
    def __init__(self, encoder, *, horizon=20160, k=32):
        if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 1:
            raise ValueError('k doit être positif')
        self.encoder, self.horizon, self.k = encoder, horizon, k

    def fit(self, X, duration, status, groups, decision, entry, *, cutoff):
        """Temps en minutes UTC. cutoff = première minute de validation.

        Fenêtre complète imposée même aux succès rapides pour éviter de ne
        garder que les issues rapides à la frontière de l'apprentissage.
        L'appelant élimine 2025 AVANT l'étiquetage. Il borne chaque pli et
        calcule X et les identifiants causaux en amont.
        """
        d, s = validate_outcomes(duration, status, self.horizon)
        if not isinstance(cutoff, (int, np.integer)) or not 0 < cutoff < LOCK:
            raise ValueError('coupure UTC invalide ou période verrouillée')
        x = _matrix(X)
        g = integer_vector(groups, 'groups')
        t = integer_vector(decision, 'decision')
        e = integer_vector(entry, 'entry')
        if (len(x) != len(d) or any(len(v) != len(d) for v in (g, t, e))
                or np.any(t < 0) or np.any(e <= t) or np.any(e >= LOCK)
                or np.any(t[1:] < t[:-1])):
            raise ValueError('alignement ou horodatage non conforme')
        # La dernière barre se termine à e + horizon. Marge stricte.
        take = e + self.horizon < cutoff
        resolved = take & np.isin(s, [0, 1, 2])
        if not np.any(resolved):
            raise ValueError('aucune issue résolue admissible')
        self.encoder.fit(x[resolved], (s[resolved] == 1).astype(int), g[resolved])
        # Les censures et ambiguïtés sont conservées pour les incidences.
        self.emb = self.encoder.transform(x[take])
        self.groups = g[take]
        self.duration, self.status = d[take], s[take]
        self.row_id = np.flatnonzero(take)
        self.cutoff = int(cutoff)
        self._tree = None
        if len(self.emb) >= 1024 and self.emb.shape[1] <= 20:
            try:
                from scipy.spatial import cKDTree
            except ImportError:
                pass
            else:
                self._tree = cKDTree(self.emb)
        return self

    def _nearest(self, z, group):
        # En dimension réduite, le KD-tree est facultatif. Si les derniers
        # candidats sont à égalité, élargir la sélection avant le tri stable.
        n = len(self.emb)
        limit = min(n, max(32, 2*self.k))
        if self._tree is not None:
            while limit < n:
                dist, rows = self._tree.query(z, k=limit)
                order = np.lexsort((rows, dist))
                rows, dist = rows[order], dist[order]
                allowed = np.flatnonzero(self.groups[rows] != group)
                first = np.unique(self.groups[rows[allowed]], return_index=True)[1]
                pick = allowed[np.sort(first)[:self.k]]
                if len(pick) == self.k and dist[pick[-1]] < dist[-1]:
                    return rows[pick], dist[pick]
                limit = min(2*limit, n)
        # Calcul de référence par blocs, sans différence n x d en mémoire.
        dist = np.empty(n)
        for start in range(0, n, 8192):
            sl = slice(start, start+8192)
            dist[sl] = np.linalg.norm(self.emb[sl] - z, axis=1)
        dist[self.groups == group] = np.inf
        limit = min(n, max(32, 2*self.k))
        while True:
            bound = np.partition(dist, limit-1)[limit-1]
            candidates = np.flatnonzero((dist <= bound) & np.isfinite(dist))
            rank = candidates[np.argsort(dist[candidates], kind='stable')]
            pos = np.unique(self.groups[rank], return_index=True)[1]
            if len(pos) >= self.k or limit == n or not np.isfinite(bound):
                idx = rank[np.sort(pos)[:self.k]]
                return idx, dist[idx]
            limit = min(2*limit, n)

    def query(self, state, *, minute, group, horizons):
        """Indices d'origine des voisins, distances euclidiennes, et incidences.

        Un groupe absent peut être représenté par un identifiant propre à
        la ligne. Ne jamais passer un identifiant issu du futur du test.
        Retourne None pour la courbe si moins de k groupes sont disponibles.
        """
        if (not isinstance(minute, (int, np.integer)) or not self.cutoff <= minute < LOCK
                or not isinstance(group, (int, np.integer))):
            raise ValueError('date hors pli autorisé ou groupe incorrect')
        z = self.encoder.transform(_matrix([state]))[0]
        idx, dist = self._nearest(z, group)
        curve = None
        if len(idx) == self.k:
            curve = incidence(self.duration[idx], self.status[idx], horizons,
                              horizon=self.horizon)
        return self.row_id[idx], dist, curve
