"""Petites références de comparaison CPU pour l'intégration sur le cluster.

Ces briques ne s'exécutent pas implicitement dans le pilote K-means. Le code appelant
sépare les plis, applique les exclusions et normalise sur le passé uniquement.
"""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import HDBSCAN


def matrix(a):
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or min(a.shape) == 0 or not np.isfinite(a).all():
        raise ValueError("Une matrice finie non vide est attendue")
    return a


def integer(x):
    if isinstance(x,(bool,np.bool_)) or not isinstance(x,(int,np.integer)) or x < 1:
        raise ValueError("Entier strictement positif attendu")
    return int(x)


def zrows(x):
    x = matrix(x)
    s = x.std(axis=1, keepdims=True)
    if (s < 1e-12).any():
        raise ValueError("Retirer et tracer les fenêtres constantes avant normalisation")
    return (x - x.mean(axis=1,keepdims=True))/s


def past_profile(bank, available_at, queries, starts, block=128):
    """Profil de type AB-join exact sur fenêtres 1D pré-extraites et non constantes.

    Pour chaque requête, n'autorise qu'un candidat entièrement résolu et disponible
    AVANT le début de son préfixe. Temps dans une même unité entière. Si seules les
    formes sont étudiées, available_at indique la fin du préfixe candidat. Utiliser
    la date de résolution complète pour exploiter son résultat.
    """
    a, b = zrows(bank), zrows(queries)
    block = integer(block)
    t, q = np.asarray(available_at), np.asarray(starts)
    if (t.shape != (len(a),) or q.shape != (len(b),) or a.shape[1] != b.shape[1]
            or t.dtype.kind not in "iu" or q.dtype.kind not in "iu"):
        raise ValueError("Tailles ou temps incompatibles")
    dist = np.full(len(b),np.inf)
    idx = np.full(len(b),-1,dtype=int)
    for i in range(0,len(b),block):
        rows = slice(i,i+block)
        m = cdist(b[rows],a)
        m[t[None,:] >= q[rows,None]] = np.inf
        k = np.argmin(m,axis=1)
        d = m[np.arange(len(k)),k]
        idx[rows],dist[rows] = np.where(np.isfinite(d),k,-1),d
    return dist,idx


def dtw(a,b,width=4):
    """DTW multivariée, coût quadratique, bande symétrique. Aucune donnée future."""
    x,y=matrix(a),matrix(b)
    if x.shape[1]!=y.shape[1] or not isinstance(width,int) or width<0:
        raise ValueError("Dimensions ou largeur incompatibles")
    n,m=len(x),len(y)
    if abs(n-m)>width:
        return float("inf")
    prev=np.full(m+1,np.inf)
    prev[0]=0
    for i in range(1,n+1):
        row=np.full(m+1,np.inf)
        for j in range(max(1,i-width),min(m,i+width)+1):
            diff=x[i-1]-y[j-1]
            row[j]=diff@diff+min(row[j-1],prev[j],prev[j-1])
        prev=row
    return float(np.sqrt(prev[-1]))


def shapelet_distance(prefix, shape):
    """Distance minimale normalisée et début d'un motif 1D dans un préfixe."""
    p=np.asarray(prefix,float)
    s=np.asarray(shape,float)
    if (p.ndim!=1 or s.ndim!=1 or len(s)>len(p) or len(s)<2 or
            not np.isfinite(p).all()):
        raise ValueError("Séquences incompatibles")
    target=zrows(s[None,:])[0]
    windows=np.lib.stride_tricks.sliding_window_view(p,len(s))
    valid=np.flatnonzero(windows.std(axis=1)>=1e-12)
    if not len(valid):
        return float("inf"),-1
    d=np.linalg.norm(zrows(windows[valid])-target,axis=1)
    i=int(np.argmin(d))
    return float(d[i]),int(valid[i])


def density_fit(train,min_size=10,quantile=.90):
    """HDBSCAN dans le seul pli de découverte. Conserver -1 pour le bruit.

    Pour une affectation ultérieure, construit un classifieur de substitution
    explicite par médoïde et rayon. Ce classifieur n'est pas predict de HDBSCAN.
    """
    x=matrix(train)
    min_size=integer(min_size)
    if min_size<2 or min_size>len(x) or not 0<quantile<=1:
        raise ValueError("Vérifier effectifs et quantile")
    labels=HDBSCAN(min_cluster_size=min_size, copy=True, n_jobs=1).fit_predict(x)
    reps={}
    for name in sorted(set(labels)-{-1}):
        sample=x[labels==name]
        scores=np.concatenate([cdist(sample[i:i+128],sample).sum(axis=1)
                               for i in range(0,len(sample),128)])
        medoid=sample[int(np.argmin(scores))].copy()
        radius=float(np.quantile(np.linalg.norm(sample-medoid,axis=1),quantile))
        reps[int(name)]=(medoid,radius)
    return labels,reps


def density_assign(x,reps):
    """Médoïde le plus proche parmi les classes admissibles, sinon -1."""
    a=matrix(x)
    best=np.full(len(a),np.inf)
    codes=np.full(len(a),-1,dtype=int)
    for code,(rep,radius) in sorted(reps.items()):
        if rep.shape!=(a.shape[1],) or radius<0 or not np.isfinite(radius):
            raise ValueError("Prototype invalide")
        d=np.linalg.norm(a-rep,axis=1)
        hit=(d<=radius)&(d<best)
        best[hit]=d[hit]
        codes[hit]=code
    return codes
