"""Fiches locales de voisinage après gel des modèles, hors entraînement et hors CLI V2."""

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import pandas as pd

from vol25.core import RESERVED, atomic, epoch, save, sha, table

from .passage import CONFIG, plan

BASE = Path("artifacts/v2_16000")
METHODS = ("knn", "kit_pair")
STAGES = ("prices", "labels", "splits", "tabular", "scores")
PAGE_SIZE = 16000

HEAD = """<!doctype html><html lang="fr"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>V25 · Analogues historiques</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;color:#153443;background:#f2f6f7;margin:auto;
     max-width:1240px;padding:1.4rem}
a{color:#036874}h1{font-size:1.7em;line-height:1.2}small{font-size:.85em}
article,figure{background:white;padding:1rem;border:1px solid #cfdadb;border-radius:8px;margin:0}
figure{font-size:.88em;font-variant-numeric:tabular-nums}
section{display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(250px,1fr))}
canvas{display:block;width:100%;height:auto}button,input,select{padding:.26rem;font:inherit}
input[type=number]{width:7rem}button{cursor:pointer}
table{border-collapse:collapse;width:100%;background:white}
td,th{padding:.55rem;border-bottom:1px solid #cfdadb;text-align:left}
nav{display:flex;gap:.5rem;flex-wrap:wrap;align-items:center}#focus figure{max-width:560px}
</style><body>"""

VIEW = """
<nav><button id="prev">Précédente</button>
<label>N° <input id="num" type="number" min="1" value="1"></label><span id="total"></span>
<button id="next">Suivante</button>
<label><input type="checkbox" id="reveal"> Afficher l’issue de la décision</label>
</nav><p id="summary"></p><div id="focus"></div><h2 id="count"></h2><section id="plots"></section>
<noscript>Activer JavaScript pour parcourir les graphiques locaux.</noscript>
<script>
const el=id=>document.getElementById(id),num=el('num');
const state=s=>['censure','expiration','succès','invalidation','ambiguïté'][s+1];
function draw(root,i,text){
  const v=bars[i],candles=[];
  for(let j=i;j>=i-29 && bars[j] && v[0]-bars[j][0]===60*(i-j);j--)candles.unshift(bars[j].slice(1));
  const f=document.createElement('figure'), can=document.createElement('canvas');
  can.width=600;can.height=226;
  const ctx=can.getContext('2d'),floor=Math.min(...candles.flat()),top=Math.max(...candles.flat());
  const y=a=>8+210*(top-a)/Math.max(1,top-floor);
  candles.forEach(([o,h,l,c],j)=>{
    const x=10+20*(j+30-candles.length);
    ctx.fillStyle=c>=o?'#007967':'#c25427';
    ctx.fillRect(x-1,y(h),2,Math.max(1,y(l)-y(h)));
    ctx.fillRect(x-6,y(Math.max(o,c)),12,Math.max(2,Math.abs(y(o)-y(c))));
  });
  const date=new Date(1000*v[0]).toISOString().slice(0,16).replace('T',' ');
  f.append(text,document.createElement('br'),date+' UTC · i '+i,can,
    (floor/100).toFixed(2)+' à '+(top/100).toFixed(2)+' · '+candles.length+' M1');
  el(root).append(f);
}
function update(step){
  const n=Math.min(rows.length,Math.max(1,Math.floor(+num.value)+step));
  num.value=n;
  const [i,source,status,score,estimate,risk,ids,dist,states]=rows[n-1];
  el('total').textContent='sur '+rows.length;
  el('summary').textContent=source+' · score final de la banque '+score.toFixed(5)+
    (estimate===null?' · suivi insuffisant, repli sur la fréquence avant calibration':
     ' · incidence empirique à 14 jours '+estimate.toFixed(5));
  el('focus').replaceChildren();el('plots').replaceChildren();
  draw('focus',i,el('reveal').checked?'Issue rétrospective · '+state(status):'Clôture de décision');
  el('count').textContent=ids.length+' groupes distincts · '+risk+' encore à risque avant 14 jours';
  ids.forEach((j,k)=>draw('plots',j,'Rang '+(k+1)+' · distance '+dist[k].toFixed(5)+' · '+state(states[k])));
}
num.onchange=()=>update(0);el('prev').onclick=()=>update(-1);el('next').onclick=()=>update(1);
el('reveal').onchange=()=>update(0);update(0);
</script></body></html>"""


def text(path, data):
    atomic(path, lambda p: p.write_text(data, encoding="utf-8"))


def windows(t, ohlc, points):
    """Dictionnaire des trente dernières bougies M1 consécutives à chaque décision."""
    points = np.unique(points)
    if not len(points) or points[0] < 0 or points[-1] >= len(t) or t[points].max() >= RESERVED:
        raise ValueError("Fenêtre de décision invalide")
    # Accumuler les fenêtres qui se recouvrent sans recopier leurs bougies.
    begin = points.copy()
    for _ in range(29):
        old = np.maximum(0, begin - 1)
        begin = np.where(t[begin] - t[old] == 60, old, begin)
    mask = np.zeros(len(t) + 1, dtype=np.int32)
    np.add.at(mask, begin, 1)
    mask[points + 1] -= 1
    ids = np.flatnonzero(np.cumsum(mask[:-1]) > 0)
    values = np.column_stack([t[ids], np.rint(100 * ohlc[ids]).astype(np.int64)])
    return json.dumps(dict(zip(ids.tolist(), values.tolist(), strict=True)), separators=(",", ":"))


def page(path, title, part, t, ohlc, calibrated):
    kind = "calibré sur le bloc antérieur" if calibrated else "brut, calibration indisponible"
    header = HEAD + f'<a href="index.html">Toutes les banques</a><h1>{title}</h1>'
    if part.empty:
        text(path, header + "<p>Aucune consultation.</p></body></html>")
        return
    points = np.r_[part.i.to_numpy(), np.stack(part.ids).ravel()]
    candles = windows(t, ohlc, points)
    columns = ["i", "source", "status", "score", "estimate", "at_risk", "ids", "distance", "outcomes"]
    rows = part[columns].to_json(orient="values")
    text(
        path,
        header
        + f"""<p>Signaux simulés. La source désigne le ou les modèles ayant émis une alerte dans
        ce sens. Le score affiché est celui de cette banque, {kind}. Le consensus seul n’utilise
        aucune banque. Le consensus enrichi utilise kNN et quatre banques temporelles.</p>
        <p>Chaque graphique couvre au plus 30 bougies M1 consécutives, jusqu’à la clôture
        indiquée. Les échelles de prix sont propres à chaque graphique. Les issues sont
        rétrospectives, sur 14 jours.</p>
        <script>const bars={candles}, rows={rows};</script>"""
        + VIEW,
    )


def sources(signals, method, direction):
    cols = [method, "consensus", "with_neighbors"]
    mask = (signals[cols].to_numpy() == direction).astype(np.uint8)
    codes = mask @ np.array([1, 2, 4], np.uint8)
    rows = np.flatnonzero(codes)
    labels = [" + ".join(c for j, c in enumerate(cols) if value & (1 << j)) for value in range(8)]
    return rows, np.asarray(labels)[codes[rows]]


def clipped_status(lab, cutoff):
    end = lab.label_end.to_numpy()
    return np.where((end > 0) & (end <= cutoff), lab.status.to_numpy(), -1)


def compare(path, pos, side_col, test_status):
    """Méthodes brutes sur support commun à 14 j, sans imputer les incidences absentes."""
    valid = np.isin(test_status, [0, 1, 2])
    y = test_status == 1
    predictions = {
        name: np.load(path / (name + ".npy"), mmap_mode="r")[pos, side_col].astype(float)
        for name in ("frequency", "logit", "lightgbm")
    }
    extra = path / "extras" / ("down" if side_col == 0 else "up")
    for method in ("hazard", *METHODS):
        p = np.load(extra / (method + "_incidence.npy"), mmap_mode="r")
        predictions[method] = p[pos, 5, 0].astype(float)
    common = valid.copy()
    for p in predictions.values():
        common &= np.isfinite(p)
    return [
        {
            "method": method,
            "test": len(pos),
            "resolved": int(valid.sum()),
            "unsupported_all": int(np.isnan(p).sum()),
            "common_n": int(common.sum()),
            "common_rate": float(y[common].mean()) if common.any() else None,
            "common_brier": float(np.mean((p[common] - y[common]) ** 2)) if common.any() else None,
        }
        for method, p in predictions.items()
    ]


def consultations(loc, scores, test, pos, signals, lab, side_col, method, cutoff):
    """Une ligne par décision, sens et banque, y compris les replis faute de suivi."""
    direction = -1 if side_col == 0 else 1
    flags, src = sources(signals, method, direction)
    rows = test[flags]
    query = pos[flags]

    def read(kind):
        return np.load(loc / f"{method}_{kind}.npy", mmap_mode="r")[query]

    ids = read("indices")
    dist = read("distances")
    if len(rows) and (ids.min() < 0 or ids.max() >= test[0] or np.any(np.diff(dist, axis=1) < 0)):
        raise ValueError("Voisin inadmissible")
    t = lab.decision_time.to_numpy()
    ep = lab.episode28.to_numpy()[ids]
    groups = np.where(ep >= 0, ep, -1 - t[ids] // 86400)
    if np.any(np.diff(np.sort(groups, axis=1), axis=1) == 0):
        raise ValueError("Groupe de voisins répété")
    status = clipped_status(lab, cutoff)
    estimate = read("incidence")[:, 5, 0]
    calibrated = np.load(scores / "probabilities" / f"{method}.npy", mmap_mode="r")[flags, side_col]
    return pd.DataFrame(
        {
            "source": src,
            "i": rows,
            "decision_time": t[rows],
            "status": status[rows],
            "score": calibrated,
            "estimate": estimate,
            "supported": np.isfinite(estimate),
            "groups": ids.shape[1],
            "at_risk": (lab.duration28.to_numpy()[ids] >= 20160).sum(axis=1),
            "ids": list(ids),
            "times": list(t[ids]),
            "distance": list(dist),
            "outcomes": list(status[ids]),
        }
    )


def stamps(root):
    return {name: sha(root / ".checkpoints" / f"{name}.json") for name in STAGES} | {
        "protocol": sha(CONFIG),
        "code": sha(__file__),
    }


def build(root, out, cfg):
    bars = pd.read_parquet(root / "bars.parquet", columns=["time", "open", "high", "low", "close"])
    t = bars.time.to_numpy() + 60
    if t[-1] > RESERVED or np.any(np.diff(t) <= 0):
        raise ValueError("Calendrier M1 invalide")
    ohlc = bars[["open", "high", "low", "close"]].to_numpy()
    summary, comparison = [], []
    for side_col, side in enumerate(("down", "up")):
        lab = pd.read_parquet(
            root / "labels" / f"{side}.parquet",
            columns=["decision_time", "label_end", "status", "episode28", "duration28"],
        )
        np.testing.assert_array_equal(t, lab.decision_time)
        for year in cfg["folds"]:
            cutoff = min(epoch(cfg["stop"]), epoch(f"{year + 1}-01-01"))
            with np.load(root / "splits" / f"{year}.npz") as split:
                test, infer = split["test"], split["infer"]
            pos = np.searchsorted(infer, test)
            np.testing.assert_array_equal(test, infer[pos])
            if t[test[-1]] >= cutoff or cutoff > RESERVED:
                raise ValueError("Test hors calendrier")
            truth = clipped_status(lab, cutoff)[test]
            for seed in cfg["seeds"]:
                key = {"year": year, "seed": seed, "side": side}
                loc = Path(str(year)) / str(seed)
                path = root / "tab" / loc
                scores = root / "scores" / loc
                signals = pd.read_parquet(
                    scores / "signals.parquet", columns=[*METHODS, "consensus", "with_neighbors"]
                )
                if len(signals) != len(test):
                    raise ValueError("Alignement des scores")
                cal = json.loads((scores / "calibration.json").read_text())
                comparison.extend(key | row for row in compare(path, pos, side_col, truth))
                for method in METHODS:
                    title = f"{year} · graine {seed} · {method} · " + (
                        "baisse" if side == "down" else "hausse"
                    )
                    frame = consultations(
                        path / "extras" / side, scores, test, pos, signals, lab, side_col, method, cutoff
                    )
                    label = f"{year}-{seed}-{method}-{side}"
                    calibrated = "fallback" not in cal[method][side]
                    links = []
                    for rank, start in enumerate(range(0, max(len(frame), 1), PAGE_SIZE), 1):
                        part = frame.iloc[start : start + PAGE_SIZE]
                        name = f"{label}-{rank}.html"
                        page(out / name, title, part, t, ohlc, calibrated)
                        links.append(f'<a href="{name}">{rank}</a>')
                    frame["page"] = np.arange(len(frame)) // PAGE_SIZE + 1
                    frame["ordinal"] = np.arange(len(frame)) % PAGE_SIZE + 1
                    table(out / (label + ".parquet"), frame)
                    stats = key | {
                        "method": method,
                        "title": title,
                        "alerts": len(frame),
                        "direct": int(frame.source.str.contains(method).sum()),
                        "missing": int((~frame.supported).sum()),
                        "calibrated": calibrated,
                        "pages": len(links),
                    }
                    summary.append(stats)
                    yield stats, " · ".join(links)
    text(out / "common.csv", pd.DataFrame(comparison).to_csv(index=False))
    text(out / "consultations.csv", pd.DataFrame(summary).to_csv(index=False))


def run(profile):
    if profile not in ("smoke", "research"):
        raise ValueError("Profil non déclaré")
    root = BASE / profile
    out = BASE / "tab_tests" / profile
    out.mkdir(parents=True, exist_ok=True)
    with (out / "active.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = stamps(root)
        marker = out / "summary.json"
        if marker.exists():
            previous = json.loads(marker.read_text())
            if previous["inputs"] == before and all(
                (out / p).is_file() and sha(out / p) == h for p, h in previous["files"].items()
            ):
                print("Fiches déjà à jour", out / "index.html")
                return previous
        html = (
            HEAD
            + """<h1>V25 · Voisins des alertes simulées</h1>
        <p>Une consultation par minute, sens et banque lorsqu’une alerte provient
        de cette banque, du consensus ou du consensus enrichi. Les consultations peuvent
        se recouper entre les deux banques. Le repli signale un suivi insuffisant à 14 jours.
        La série de pages suit l’ordre chronologique, par lots de 16 000 consultations.</p>
        <p><a href="consultations.csv">Effectifs</a> · <a href="common.csv">Brier sur support commun à 14 jours</a></p>
        <table><tr><th>Banque</th><th>Consultations</th><th>Alertes propres</th>
        <th>Replis</th><th>Pages</th></tr>"""
        )
        records = []
        for row, links in build(root, out, plan()[profile]):
            records.append(row)
            html += f"""<tr><td>{row["title"]}</td><td>{row["alerts"]}</td><td>{row["direct"]}</td>
            <td>{row["missing"]}</td><td>{links}</td></tr>"""
        text(out / "index.html", html + "</table></body></html>")
        if before != stamps(root):
            raise RuntimeError("Entrées modifiées, relancer après stabilisation de la campagne")
        files = {
            p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in (".html", ".parquet", ".csv")
        }
        data = {"inputs": before, "summary": records, "files": files}
        save(marker, data)
        print(out / "index.html", sum(row["alerts"] for row in records), "consultations")
        return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["smoke", "research"], required=True)
    run(parser.parse_args().profile)
