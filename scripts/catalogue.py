"""Consultation rétrospective locale du catalogue produit par vol25 prepare."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from vol25.core import RESERVED, atomic, epoch, table

DEFAULT = Path("artifacts/prepared")
OUTPUT = Path("artifacts/catalogue")
FAMILIES = {
    "impulse": "Impulsion",
    "failed_breakout": "Faux départ",
    "slow": "Mouvement lent",
    "censored": "Censuré",
    "subthreshold": "Sous le seuil",
}
CONTEXT = ("bars", "decisions", "labels", "hard-negatives")
ORDER = ("start_time", "speed", "amplitude", "duration", "max_pullback")


def read(root, name, filters, cols=None):
    return pq.read_table(
        root / f"{name}.parquet", filters=filters, columns=cols, use_threads=False
    ).to_pandas(use_threads=False)


def select(
    root=DEFAULT,
    *,
    start="2020-06-04",
    end="2025-01-01",
    episode=None,
    direction=None,
    family=None,
    min_amp=0.0,
    max_amp=None,
    min_speed=0.0,
    max_speed=None,
    order="start_time",
    confirmed=False,
):
    """Intersect all constraints on the pivot close. Upper date exclusive, numeric bounds inclusive."""
    start, end = epoch(start), epoch(end)
    if not 0 <= start < end <= RESERVED:
        raise ValueError("Dates invalides ou période réservée à partir de 2025")
    if order not in ORDER or direction not in (None, -1, 1) or (family and family not in FAMILIES):
        raise ValueError("Filtre ou tri inconnu")
    filters = [("start_time", ">=", start), ("start_time", "<", end), ("end_time", "<=", RESERVED)]
    for col, value in [("episode_id", episode), ("direction", direction), ("family", family)]:
        if value is not None:
            filters.append((col, "==", value))
    if confirmed:
        filters.append(("censored", "==", False))
    for col, lo, hi in [("amplitude", min_amp, max_amp), ("speed", min_speed, max_speed)]:
        if not np.isfinite(lo) or lo < 0 or (hi is not None and (not np.isfinite(hi) or hi < lo)):
            raise ValueError(f"Bornes invalides pour {col}")
        filters.append((col, ">=", lo))
        if hi is not None:
            filters.append((col, "<=", hi))
    df = read(root, "catalogue", filters)
    if df.episode_id.duplicated().any() or not df.episode_id.equals(df.start_time):
        raise ValueError("Identifiant descriptif incohérent")
    return df.sort_values([order, "episode_id"], ascending=False).reset_index(drop=True)


def snapshots(root, episodes, cols=None):
    # Avoid a giant 'in' scan of unselected rows when the filter covers the whole period.
    selection = episodes.episode_id.to_numpy()
    filters = (
        [("episode_id", "in", selection.tolist())]
        if 0 < len(selection) < 4096
        else [("episode_id", "<", RESERVED)]
    )
    before = read(root, "precurseurs", filters, cols)
    before = before.loc[before.episode_id.isin(selection)].copy()
    if (
        before.duplicated(["episode_id", "lead"]).any()
        or not (before.decision_time == before.episode_id - (before.lead + 1) * 60).all()
    ):
        raise ValueError("Horodatage des instantanés incohérent")
    return before.sort_values(["episode_id", "lead"], ascending=False)


def context(root, episodes, view, horizon=60):
    """One pivot and its 61-minute prehistory including the oldest snapshot's M1 bar."""
    if len(episodes) != 1 or view not in CONTEXT or horizon not in (30, 60, 240):
        raise ValueError("Choisir un seul épisode, une vue et un horizon pris en charge")
    event = episodes.iloc[0]
    col = "time" if view == "bars" else "decision_time"
    shift = 60 if view == "bars" else 0
    lo = int(event.start_time) - 61 * 60 - shift
    hi = int(event.end_time) - shift
    filters = [(col, ">=", lo), (col, "<=", hi)]
    if view == "hard-negatives":
        filters.append(("hard_negative", "==", True))
    name = f"labels_{horizon}" if view in ("labels", "hard-negatives") else view
    data = read(root, name, filters).rename(columns={"episode_id": "success_group_id"})
    if view == "decisions" and (data.available_at > data.decision_time).any():
        raise ValueError("Information future détectée")
    data.insert(0, "catalogue_id", event.episode_id)
    data.insert(1, "phase", np.where(data[col] + shift < event.start_time, "avant", "mouvement"))
    return data


def render(root, episodes):
    prec = snapshots(root, episodes, ["episode_id", "lead", "decision_time", "close"])
    cols = [
        "episode_id",
        "direction",
        "family",
        "amplitude",
        "speed",
        "duration",
        "atr",
        "max_pullback",
        "peak_time",
        "end_time",
        "censored",
    ]
    # The page contains only four previous closes, plus the descriptive pivot statistics.
    prior = prec.pivot(index="episode_id", columns="lead", values="close").reindex(
        columns=[60, 15, 5, 0]
    )
    rows = episodes[cols].join(prior, on="episode_id")
    payload = rows.to_json(orient="values", double_precision=12).replace("<", r"\u003c")
    return HTML.replace("FAMILIES_JSON", json.dumps(FAMILIES, ensure_ascii=False)).replace(
        "PAYLOAD_JSON", payload
    )


HTML = """<!doctype html>
<html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Volatility 25 · Catalogue des mouvements</title>
<style>
body{font:16px/1.5 system-ui;color:#182f39;background:#f7f8f6;margin:0}
main{max-width:1160px;margin:auto;padding:28px 4%}
h1{font-weight:650;font-size:clamp(25px,4vw,38px);letter-spacing:-.04em;margin:0}
small{font-weight:700;letter-spacing:.08em;color:#007665}
p{max-width:85ch;margin:8px 0 20px}
form,.nav{display:flex;flex-wrap:wrap;gap:12px;align-items:end;padding:16px 0}
input,select,button{display:block;padding:8px;border:1px solid #adbec2;border-radius:5px;background:white;color:#18333c;font:inherit}
input[type=number]{width:105px}button{cursor:pointer}button:hover,button:focus{border-color:#04786b}
label{font-size:14px}button:disabled{opacity:.4;cursor:default}.nav{align-items:center}.nav strong{margin-right:auto}
#detail{border-left:4px solid #087469;background:#e6f3ef;padding:14px;margin-bottom:10px}
code{display:block;white-space:normal;overflow-wrap:anywhere}
table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:8px 10px;border-bottom:1px solid #d8dfdd}
th{background:#1e414b;color:white}td:first-child,th:first-child{text-align:left}
tr{background:white}tr:hover,tr.active{background:#d7ece6}td button{border:0;background:transparent;padding:0;color:#005f60;text-decoration:underline}
.up{color:#046751}.down{color:#a73129}
</style>
<main><small>VOLATILITY 25 (1s) · M1 · UTC</small><h1>Catalogue des mouvements</h1>
<p>Les pivots sont repérés après coup. La date indique la clôture de la bougie de départ. La confirmation peut arriver bien plus tard. Une étoile indique une fin non confirmée.</p>
<form id="filters">
<label>Du jour inclus<input type="date" id="start"></label>
<label>Au jour exclu<input type="date" id="end"></label>
<label>Direction<select id="direction"><option value="">Les deux</option><option value="1">Hausse</option><option value="-1">Baisse</option></select></label>
<label>Famille<select id="family"><option value="">Toutes</option></select></label>
<label>Amplitude min.<input id="amp" type="number" step="any" min="0"></label>
<label>Vitesse min.<input id="speed" type="number" step="any" min="0"></label>
<label>Classer par<select id="sort"><option value="0">Départ récent</option><option value="3">Amplitude</option><option value="4">Vitesse</option><option value="5">Durée</option></select></label>
<button type="reset">Réinitialiser</button>
</form>
<div class="nav"><strong id="count" aria-live="polite"></strong><button id="prev">Précédent</button><button id="next">Suivant</button></div>
<section id="detail" aria-live="polite"></section>
<div style="overflow:auto"><table><thead><tr><th>Départ UTC</th><th>Direction</th><th>Famille</th><th>Amplitude</th><th>Prix / min</th><th>Min au pic</th><th>Amplitude / ATR</th><th>Recul max.</th></tr></thead><tbody id="body"></tbody></table></div>
<p>Amplitude et recul en unités de prix. Choisir une date dans le tableau pour consulter les clôtures antérieures. Les prix seuls ne permettent pas de calculer un gain monétaire.</p></main>
<script>
const rows=PAYLOAD_JSON,families=FAMILIES_JSON;
const el=id=>document.getElementById(id),value=id=>el(id).value;
const stamp=s=>new Date(s*1000).toISOString().slice(0,16).replace('T',' ');
const fr=new Intl.NumberFormat('fr-FR',{maximumFractionDigits:2}),num=n=>Number.isFinite(n)?fr.format(n):'—';
for(const [key,text] of Object.entries(families))el('family').add(new Option(text,key));
let page=0,items=[];const size=25;
function detail(index){
 const r=items[index],panel=el('detail'); panel.replaceChildren();
 if(!r){panel.textContent='Aucun résultat. Élargissez les filtres.';return}
 const line=document.createElement('strong'),cmd=document.createElement('code');
 line.textContent='Pic '+stamp(r[8])+' UTC · '+(r[10]?'Fin non confirmée ':'Confirmation ')+stamp(r[9])+' UTC';
 const prices=document.createElement('div');
 prices.textContent='Clôtures avant la bougie du pivot · '+[60,15,5,0].map((k,j)=>(k?'−'+k+' min':'juste avant')+'  '+num(r[j+11])).join('   /   ');
 cmd.textContent='python scripts/catalogue.py --episode '+r[0]+' --view bars';
 panel.append(line,prices,cmd);
 for(const tr of el('body').rows)tr.classList.toggle('active',Number(tr.dataset.i)===index);
}
function draw(){
 const first=page*size;el('count').textContent=num(items.length)+' mouvements · page '+(page+1)+' / '+Math.max(1,Math.ceil(items.length/size));
 el('prev').disabled=page===0;el('next').disabled=first+size>=items.length;
 const body=el('body');body.replaceChildren();
 items.slice(first,first+size).forEach((r,i)=>{
 const tr=body.insertRow();tr.dataset.i=i+first;
 const btn=document.createElement('button');btn.textContent=stamp(r[0]);btn.onclick=()=>detail(i+first);tr.insertCell().append(btn);
 const side=tr.insertCell();side.className=r[1]>0?'up':'down';side.textContent=r[1]>0?'↗ Hausse':'↘ Baisse';
 for (let v of [families[r[2]]+(r[10]?' *':''),num(r[3]),num(r[4]),r[5],num(r[3]/r[6]),num(r[7])]) tr.insertCell().textContent=v;
 });detail(first);
}
function update(){
 const start=value('start')?Date.parse(value('start'))/1000:0,end=value('end')?Date.parse(value('end'))/1000:Infinity;
 const dir=Number(value('direction')),family=value('family'),a=Number(value('amp')),v=Number(value('speed')),col=Number(value('sort'));
 items=rows.filter(r=>r[0]>=start&&r[0]<end&&(!dir||r[1]===dir)&&(!family||r[2]===family)&&r[3]>=a&&r[4]>=v);
 items.sort((a,b)=>b[col]-a[col]||b[0]-a[0]);page=0;draw();
}
el('filters').oninput=update;el('filters').onreset=()=>setTimeout(update,0);
el('filters').onsubmit=e=>e.preventDefault();
el('prev').onclick=()=>{if(page>0){page--;draw()}};
el('next').onclick=()=>{if((page+1)*size<items.length){page++;draw()}};
update();
</script></html>"""


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=DEFAULT)
    cli.add_argument("--start", default="2020-06-04")
    cli.add_argument("--end", default="2025-01-01")
    cli.add_argument("--episode", type=int)
    cli.add_argument("--direction", choices=["up", "down"])
    cli.add_argument("--family", choices=FAMILIES)
    cli.add_argument("--confirmed", action="store_true")
    for key in ("amp", "speed"):
        cli.add_argument("--min-" + key, type=float, default=0.0)
        cli.add_argument("--max-" + key, type=float)
    cli.add_argument("--order", choices=ORDER, default="start_time")
    cli.add_argument("--view", choices=("episodes", "snapshots", *CONTEXT), default="episodes")
    cli.add_argument("--horizon", choices=(30, 60, 240), default=60, type=int)
    cli.add_argument(
        "--export",
        type=Path,
        help="Nom du fichier dans artifacts/catalogue, suffixe .parquet, .csv ou .html",
    )
    cli.add_argument("--limit", type=int, default=10, help="Limite du terminal uniquement")
    args = vars(cli.parse_args())
    view, horizon, output, limit = [args.pop(k) for k in ("view", "horizon", "export", "limit")]
    args["direction"] = {"up": 1, "down": -1, None: None}[args["direction"]]
    root = args["root"]
    if limit < 1 or limit > 10000:
        cli.error("Limite de 1 à 10 000 lignes")
    if view in CONTEXT and args["episode"] is None:
        cli.error("Cette vue requiert --episode")
    if output:
        if (
            output.parent != Path(".")
            or output.suffix not in {".parquet", ".csv", ".html"}
            or (output.suffix == ".html" and view != "episodes")
        ):
            cli.error("Nom local attendu, page HTML uniquement pour episodes")
        output = OUTPUT / output
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    try:
        events = select(**args)
        if view == "episodes":
            data = events
        elif view == "snapshots":
            data = snapshots(root, events)
        else:
            data = context(root, events, view, horizon)
    except (ValueError, FileNotFoundError) as err:
        cli.error(str(err))
    if output:
        if output.suffix == ".parquet":
            table(output, data)
        elif output.suffix == ".csv":
            atomic(output, lambda f: data.to_csv(f, index=False))
        else:
            html = render(root, events)
            atomic(output, lambda f: f.write_text(html, encoding="utf-8"))
        print(output)
    print(f"Épisodes retenus {len(events)} · Lignes disponibles {len(data)} · Aperçu limité à {limit}")
    if not data.empty:
        columns = {
            "episodes": [
                "episode_id",
                "direction",
                "family",
                "amplitude",
                "speed",
                "duration",
                "atr",
                "censored",
            ],
            "snapshots": ["episode_id", "lead", "decision_time", "close", "M15_atr14", "H1_age"],
            "decisions": ["decision_time", "available_at", "M1_close", "M15_atr14", "H1_age", "H4_age"],
            "bars": ["time", "open", "high", "low", "close", "tick_volume", "spread"],
        }
        names = columns.get(
            view,
            [
                "decision_time",
                "fill_time",
                "status",
                "label_end",
                "up_reason",
                "down_reason",
                "hard_negative",
            ],
        )
        section = data[names].head(limit).copy()
        for name in names:
            if name.endswith("time") or name in ("label_end", "available_at"):
                section[name] = pd.to_datetime(section[name], unit="s", utc=True)
        if view == "episodes":
            section.insert(1, "pivot_utc", pd.to_datetime(section.episode_id, unit="s", utc=True))
        print(section.to_string(index=False))


if __name__ == "__main__":
    main()
