"""Référence V4 en lecture seule sur un export M1 préalablement autorisé."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "protocole.json").read_text("utf8"))
H = CFG["horizon_minutes"]
G = CFG["grid_minutes"]
A = CFG["target_price_units"] * CFG["price_scale"]
B = CFG["secondary_adverse_units"] * CFG["price_scale"]
D = CFG["delay_minutes"]
SPAN = CFG["length"] * max(CFG["branches_minutes"])
STATUS = ("expiration", "cible", "adverse", "ambigu", "censure")


def minute(s):
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp() // 60)


def iso(t):
    return datetime.fromtimestamp(int(t) * 60, timezone.utc).strftime("%Y-%m-%d %H:%M")


LOCK = minute("2025-01-01")
CAL = minute(CFG["calibration_start"])
TEST = minute(CFG["evaluation_start"])
CUTS = [(minute(a), minute(b)) for a, b in CFG["exclusions_utc"]]


def check_config():
    fixed = (CFG["strict"] is True and CFG["price_scale"] == 100 and A == 1600000
             and B == 800000 and G == 240 and H == 20160 and D == 1 and
             minute(CFG["exclusive_end"]) == LOCK and CAL < TEST < LOCK and
             (minute("2023-12-28"), minute("2024-02-06")) in CUTS)
    if not fixed or any(a >= b for a, b in CUTS):
        raise ValueError("Le protocole de référence est incohérent ou le verrou a changé")


def mask_instant(t):
    # Une barre estampillée t couvre [t-1, t). La frontière finale est exclue.
    ok = (t >= 1) & (t < LOCK)
    for a, b in CUTS:
        ok &= (t < a) | (t > b)
    return ok


def validate(t, p):
    if t.ndim != 1 or t.dtype != np.int64 or len(t) == 0:
        raise ValueError("Dates M1 entières attendues")
    if (t < 1).any() or (t >= LOCK).any() or (np.diff(t) <= 0).any():
        raise ValueError("Verrou 2025, doublons ou dates invalides")
    if p.shape != (len(t), 4) or p.dtype != np.int64:
        raise ValueError("Matrice O,H,L,C en centièmes int64 attendue")
    if (p <= 0).any() or (p > 10**13).any():
        raise ValueError("Prix hors domaine")
    o, h, l, c = p.T
    if (h < np.maximum(o, c)).any() or (l > np.minimum(o, c)).any():
        raise ValueError("OHLC incohérent")


def fold(t):
    # Le préfixe et le délai maximal de résolution doivent tenir dans une seule partition.
    start, end = t - SPAN, t + H + D
    if start < 0 or end >= LOCK or any(start <= b and end >= a for a, b in CUTS):
        return "purge"
    if end < CAL:
        return "decouverte"
    if start >= CAL and end < TEST:
        return "calibration"
    if start >= TEST:
        return "evaluation"
    return "purge"


def bars(p, period, length):
    x = p.reshape(length, period, 4)
    return np.stack([x[:, 0, 0], x[:, :, 1].max(axis=1),
                     x[:, :, 2].min(axis=1), x[:, -1, 3]], axis=1)


def descriptor(p):
    # Invariance de niveau, normalisation indépendante dans chaque préfixe.
    parts = []
    m = CFG["length"]
    for period in CFG["branches_minutes"]:
        o, h, l, c = bars(p[-period*m:], period, m).T.astype(float)
        scale = max(1.0, np.mean(h-l))
        parts.extend([(c-o)/scale, (h-np.maximum(o,c))/scale,
                      (np.minimum(o,c)-l)/scale, (c-o[0])/(scale*np.sqrt(m))])
    return np.concatenate(parts)


def candidates(t, p):
    indices = np.flatnonzero(t % G == 0)
    out, features, count = [], [], dict(grille=len(indices), purge=0, historique_incomplet=0)
    for j in indices:
        d = int(t[j])
        stage = fold(d)
        if stage == "purge":
            count["purge"] += 1
            continue
        i = j + 1 - SPAN
        if i < 0 or t[i] != d-SPAN+1:
            count["historique_incomplet"] += 1
            continue
        out.append((int(j), d, stage))
        features.append(descriptor(p[i:j+1]))
    if not out:
        raise ValueError("Aucune fenêtre complète et admissible")
    return out, np.asarray(features), count


def outcome(path, side, horizon=H):
    """Deux cibles distinctes. path commence à l’ouverture simulée, sans lacune."""
    if side not in (1,-1) or horizon < 1:
        raise ValueError("Sens ou horizon invalide")
    path = path[:horizon]
    n = len(path)
    if not n:
        return (-1, "censure", None, None)
    price = int(path[0,0])
    good = path[:,1]-price if side == 1 else price-path[:,2]
    bad = price-path[:,2] if side == 1 else path[:,1]-price
    def first(cond):
        i = int(cond.argmax())
        return i if cond[i] else n
    a, b = first(good > A), first(bad >= B)
    plain = 1 if a < n else (0 if n == horizon else -1)
    if a == b == n:
        ordered = "expiration" if n == horizon else "censure"
    elif a == b:
        at_open = (int(path[a,0])-price)*side
        ordered = "cible" if at_open > A else "adverse" if at_open <= -B else "ambigu"
    else:
        ordered = "cible" if a < b else "adverse"
    return plain, ordered, a+1 if a < n else None, b+1 if b < n else None


def evaluate_row(p, t, j, stop):
    idx = j+D+1
    # Ne jamais déplacer l’entrée vers la prochaine cotation après une lacune.
    if idx >= stop or t[idx] != t[j]+D+1:
        return [outcome(p[:0], side) for side in (1,-1)]
    path = p[idx:min(idx+H,stop)]
    return [outcome(path, side) for side in (1,-1)]


def end_segments(t):
    return np.r_[np.flatnonzero(np.diff(t) != 1)+1, len(t)]


def batch(args):
    root, jobs = args
    t = np.load(root / "time.npy", mmap_mode="r", allow_pickle=False)
    p = np.load(root / "ohlc.npy", mmap_mode="r", allow_pickle=False)
    return [evaluate_row(p,t,j,stop) for j, stop in jobs]


def labels(t, p, rows, workers, tmp):
    ends = end_segments(t)
    jobs = [(j,int(ends[np.searchsorted(ends,j,side="right")])) for j,_,_ in rows]
    if workers == 1:
        return [evaluate_row(p,t,j,stop) for j,stop in jobs]
    np.save(tmp / "time.npy", t)
    np.save(tmp / "ohlc.npy", p)
    tasks = [(tmp, jobs[a:a+128]) for a in range(0,len(jobs),128)]
    with ProcessPoolExecutor(min(workers,len(tasks)),mp_context=mp.get_context("spawn")) as pool:
        return [r for block in pool.map(batch,tasks) for r in block]


def learn(x, stages):
    fit = (stages == "decouverte")
    if fit.sum() < 5*CFG["n_clusters"]:
        raise ValueError("Découverte insuffisante")
    scaler = StandardScaler().fit(x[fit])
    z = scaler.transform(x)
    model = KMeans(n_clusters=CFG["n_clusters"], n_init=10,
                   random_state=CFG["seed"]).fit(z[fit])
    if len(set(model.labels_)) != CFG["n_clusters"]:
        raise ValueError("Motifs insuffisamment distincts")
    return model.predict(z), scaler, model


def forecast(family, primary, stages, k):
    c = (stages == "calibration") & (primary >= 0)
    if not np.any(c):
        raise ValueError("Calibration sans issue observée")
    prior = float(primary[c].mean())
    n = np.bincount(family[c], minlength=k)
    hits = np.bincount(family[c], weights=primary[c], minlength=k)
    alpha = CFG["shrinkage_count"]
    return prior, (hits+alpha*prior)/(n+alpha), n


def summary(y, families, stages):
    k = CFG["n_clusters"]
    test = stages == "evaluation"
    if not test.any():
        raise ValueError("Aucune date d’évaluation")
    results, probs = [], []
    for side, name in enumerate(("hausse","baisse")):
        primary = np.array([r[side][0] for r in y])
        ordered = np.array([r[side][1] for r in y])
        base, prediction, ncal = forecast(families,primary,stages,k)
        probs.append(prediction[families])
        valid = test & (primary >= 0)
        if not valid.any():
            raise ValueError("Évaluation sans issue observée")
        delta = (prediction[families[valid]]-primary[valid])**2 - (base-primary[valid])**2
        metrics = {"sens":name,"n":int(valid.sum()),"base_cal":base,
                   "frequence_test":float(primary[valid].mean()), "delta_brier":float(delta.mean()),
                   "familles":[]}
        for i in range(k):
            ii = test & (families == i)
            n = int((ii & valid).sum())
            hits = int((ii & (primary == 1)).sum())
            metrics["familles"].append(dict(id=i+1, calibration=int(ncal[i]),
                p=float(prediction[i]), n=n, hits=hits, cens=int(ii.sum())-n,
                secondary={s:int((ii & (ordered == s)).sum()) for s in STATUS}))
        results.append(metrics)
    return results, np.array(probs).T


def examples(rows, f, y, p, t, result):
    ends = end_segments(t)
    for s,meta in enumerate(result):
        for m in meta["familles"]:
            chosen = []
            for klass in (1,0):
                last = -10**12
                used = 0
                for r,(j,d,stage) in enumerate(rows):
                    if stage != "evaluation" or f[r]+1 != m["id"] or y[r][s][0] != klass:
                        continue
                    if d-last < H+D+SPAN:
                        continue
                    stop = int(ends[np.searchsorted(ends,j,side="right")])
                    a = j+D+1
                    n = min(H,stop-a)//G
                    if n == 0:
                        continue
                    before = bars(p[j+1-SPAN:j+1],G,SPAN//G)
                    after = bars(p[a:a+n*G],G,n)
                    chosen.append(dict(t=iso(d), status=klass, barrier=y[r][s][1],
                                     before=before.tolist(), after=after.tolist(),
                                     entry=int(p[a,0]), contact=y[r][s][2]))
                    used += 1
                    last = d
                    if used >= CFG["examples_per_class"]:
                        break
            m["examples"] = chosen


def synthetic():
    """Séries artificielles à régimes persistants. Aucune donnée du courtier."""
    rng = np.random.default_rng(202612)
    arrays = []
    for start in ["2020-07-01","2021-04-01","2022-01-01","2022-06-01","2023-02-01","2024-05-01"]:
        n = 120*1440
        blocks = np.repeat(rng.choice([-1,0,1],size=25), 7*1440)[:n]
        sigma = np.repeat(rng.choice([4200,6000,8100],size=25), 7*1440)[:n]
        r = np.rint(rng.normal(0,sigma)+blocks*118).astype(np.int64)
        c = 50_000_000 + np.cumsum(r)
        o = np.r_[50_000_000,c[:-1]]
        hi = np.maximum(o,c)+rng.integers(1,3000,size=n)
        lo = np.minimum(o,c)-rng.integers(1,3000,size=n)
        arrays.append((minute(start)+np.arange(1,n+1,dtype=np.int64),np.stack([o,hi,lo,c],axis=1)))
    return tuple(np.concatenate(series) for series in zip(*arrays))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda:stream.read(1048576), b""):
            h.update(data)
    return h.hexdigest()


def save_json(path, x):
    path.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")


def run(t,p,out,workers,origin):
    import tempfile
    check_config()
    validate(t,p)
    keep = mask_instant(t)
    t, p = t[keep], p[keep]
    rows, x, count = candidates(t,p)
    stages = np.array([r[2] for r in rows])
    f, scaler, model = learn(x,stages)
    out.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        y = labels(t,p,rows,workers,Path(tmp))
    ends = end_segments(t)
    # Indicateur de disponibilité future réservé à l'analyse. Aucune dépendance dans learn().
    complete = np.array([j+D+H < ends[np.searchsorted(ends,j,side="right")] for j,_,_ in rows])
    analysis = np.where(complete,stages,"incomplet")
    result, prob = summary(y,f,analysis)
    np.savez_compressed(out/"parametres.npz",means=scaler.mean_,scale=scaler.scale_,
                        centres=model.cluster_centers_)
    with (out/"observations.csv").open("w",encoding="utf8",newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["decision_utc","phase","famille","sens","fenetre_complete","p_cal",
                    "depassement","ordre_avec_barriere","minute_cible","minute_adverse"])
        for r,(_,d,stage) in enumerate(rows):
            for s,name in enumerate(("hausse","baisse")):
                prediction = prob[r,s] if stage == "evaluation" else ""
                w.writerow([iso(d),stage,int(f[r])+1,name,int(complete[r]),prediction,*y[r][s]])
    counts = {a:int(sum(stages == a)) for a in ("decouverte","calibration","evaluation")}
    data = dict(source=origin, config=CFG, grille=count, effectifs=counts,
                incompletes=int(sum((stages=="evaluation") & ~complete)), resultats=result)
    save_json(out/"mesures.json",data)
    examples([(j,d,str(a)) for (j,d,_),a in zip(rows,analysis)],f,y,p,t,result)
    template = (ROOT / "atelier.html").read_text(encoding="utf8")
    raw = json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
    (out/"index.html").write_text(template.replace("/*V4_DATA*/null",raw),encoding="utf8")
    save_json(out/"empreintes.json",{fn.name:digest(fn) for fn in sorted(out.iterdir()) if fn.is_file()})
    print(origin, counts, "évaluation sur",result[0]["n"],"fenêtres complètes par sens")
    print(out/"index.html")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo",action="store_true")
    source.add_argument("--npz",type=Path,help="Export M1 autorisé et filtré en amont")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=1)
    a=parser.parse_args()
    if a.workers<1 or a.workers>min(32,len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else os.cpu_count() or 1):
        parser.error("Nombre de processus invalide pour cette machine")
    if a.demo:
        t,p=synthetic()
        origin="simulation"
    else:
        # Le fichier doit provenir d'une vue admissible locale. Contrôle des dates avant les prix.
        with np.load(a.npz,allow_pickle=False) as z:
            t=z["close_minute"]
            if t.ndim != 1 or t.dtype != np.int64 or (t>=LOCK).any() or not mask_instant(t).all():
                raise ValueError("Export non admissible. Exclure la réserve et les vidéos en amont.")
            p=z["ohlc_cents"]
        origin="export local · SHA-256 "+digest(a.npz)
    run(t,p,a.out,a.workers,origin)


if __name__=="__main__":
    main()
