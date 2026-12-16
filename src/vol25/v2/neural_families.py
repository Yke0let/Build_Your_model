"""Audit hors entraînement. Les décisions et les modèles doivent être gelés auparavant."""

import json
from itertools import combinations

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import adjusted_rand_score

from vol25.core import RESERVED, atomic, save, table

from .neural import REPS, build_model
from .passage import groups, plan

SIDES = ("down", "up")
HEADER = """<!doctype html><html lang="fr"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Précurseurs V25</title>
<style>
body{font:16px/1.48 system-ui;color:#163141;max-width:1180px;margin:auto;padding:2em;background:#faf9f5}
h1,h2{line-height:1.1} a{color:#0a606c}summary{cursor:pointer;font-weight:bold}
details,figure,article{margin:.5em;padding:.8em;border:1px solid #d8dedb;border-radius:6px;background:white}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(225px,1fr))}
figure{font-size:.86em}svg,canvas{width:100%;height:auto}figcaption{font-variant-numeric:tabular-nums}
input{width:8em}button,input{font:inherit;margin:.4em;padding:.2em}
</style><body>"""


def _text(path, text):
    atomic(path, lambda p: p.write_text(text, encoding="utf-8"))


def _stamp(t):
    return pd.Timestamp(int(t), unit="s", tz="UTC").strftime("%Y-%m-%d %H:%M")


def _window(t, i, n=24):
    start = max(i - n + 1, 0)
    breaks = np.flatnonzero(np.diff(t[start : i + 1]) != 60)
    if len(breaks):
        start += breaks[-1] + 1
    return slice(start, i + 1)


def candle(t, ohlc, i, name):
    if i < 0:
        return f"<figure>{name} · aucun exemple</figure>"
    bars = ohlc[_window(t, i)]
    floor, ceiling = bars[:, 2].min(), bars[:, 1].max()

    def scale(v):
        return 5 + 100 * (ceiling - v) / max(0.01, ceiling - floor)

    out = [f"<figure>{name}<br>{_stamp(t[i])} UTC · n° {i}<svg viewBox='0 0 240 110'>"]
    for j, (o, h, low, c) in enumerate(bars):
        x = 5 + 10 * j
        color = "#008477" if c >= o else "#b84b25"
        out.append(
            f"<path stroke='{color}' d='M{x},{scale(h):.1f}V{scale(low):.1f}'/>"
            f"<rect fill='{color}' x='{x - 3}' y='{scale(max(o, c)):.1f}' width='6' height='{max(1, abs(scale(c) - scale(o))):.1f}'/>"
        )
    return (
        "".join(out)
        + f"</svg><figcaption>{floor:.2f} à {ceiling:.2f} · {len(bars)} M1</figcaption></figure>"
    )


def _labels(lab, test, cut, horizon):
    f = lab.iloc[test]
    t = f.fill_time.to_numpy()
    end = f.label_end.to_numpy()
    status = np.where((end <= cut) & (end > 0), f.status.to_numpy(), -1)
    bad = f.first_adverse.to_numpy()
    needed = np.where((bad > 0) & (bad < horizon), bad, horizon)
    full = (t > 0) & (t + 60 * needed <= cut) & (needed <= f.observed.to_numpy())
    amp = np.where(full, f.potential.to_numpy(), np.nan)
    return {
        "status": status,
        "ep": groups(t, end, status == 1),
        "amp": amp,
        "deep": f.drawdown.to_numpy() >= 8000,
    }


def _ratio(a, b):
    return np.divide(a, b, out=np.full(np.shape(a), np.nan), where=np.asarray(b) > 0)


def bootstrap(blocks, weights, ok, hit, amp, selected):
    """Tirages appariés, dénominateurs recalculés à chaque réplication."""
    full = ok & np.isfinite(amp)
    counts = np.stack(
        [
            np.bincount(blocks, weights=flag.astype(float), minlength=weights.shape[1])
            for flag in (
                ok,
                hit,
                ok & selected,
                hit & selected,
                full & selected,
                np.where(full & selected, amp, 0),
            )
        ],
        axis=1,
    )

    def ratios(values):
        n, w, m, u, a, b = values.T
        p = _ratio(u, m)
        base = _ratio(w, n)
        return {"base": base, "rate": p, "lift_pp": 100 * (p - base), "amplitude": _ratio(b, a)}

    stats = ratios(counts.sum(0))
    result = {k: float(v) for k, v in stats.items()}
    for k, v in ratios(weights @ counts).items():
        valid = v[np.isfinite(v)]
        result[k + "_valid"] = len(valid)
        result[k + "_lo"], result[k + "_hi"] = (
            np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
        )
    return result


def _example(test, mask):
    i = np.flatnonzero(mask)
    return int(test[i[0]]) if len(i) else -1


def _ci(row, key, factor=1):
    if not np.isfinite(row[key]):
        return "indéterminé"
    fmt = ".0f" if key == "amplitude" else ".2f"
    x, a, b = [format(row[key + s] * factor, fmt) for s in ("", "_lo", "_hi")]
    return f"{x} [{a} à {b}]"


def _card(t, bars, row):
    y, s, name, k, d = (row[a] for a in ("year", "seed", "method", "family", "side"))
    title = f"{y} · graine {s} · {name} · famille {k} · " + ("hausse" if d == "up" else "baisse")
    return f"""<details><summary>{title} · {row["episodes"]} épisodes</summary>
    <p>{row["wins"]} succès sur {row["resolved"]} minutes résolues. Base {_ci(row, "base", 100)} %,
    famille {_ci(row, "rate", 100)} %, écart {_ci(row, "lift_pp")} points de pourcentage.
    Amplitude moyenne disponible {_ci(row, "amplitude")} unités sur {row["complete"]} observations complètes.
    {row["near_miss"]} échecs entre 12 000 et 16 000. {row["opposite"]} succès opposés.
    {row["missed"]} épisodes sans alerte de la sonde sur tout le pli pour ce sens.</p>
    <section>{candle(t, bars, row["prototype"], "Prototype appris")}
    {candle(t, bars, row["winner"], "Succès de test")}
    {candle(t, bars, row["loser"], "Échec de test")}
    {candle(t, bars, row["missed_example"], "Épisode manqué")}</section>
    <a href="{y}-{s}-{name}.html">Examiner les alertes et les voisins</a></details>"""


@torch.no_grad()
def _anchor(folder, name, x, data):
    model = build_model(name)
    model.load_state_dict(
        torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)["state"]
    )
    z = model.eval().encoder.encode(x).numpy()
    z = (z - data["center"]) / data["scale"]
    return np.linalg.norm(z[:, None] - data["centers"], axis=-1).argmin(1)


def _alert_view(path, t, ohlc, alerts, title):
    """Autonome hors ligne, dictionnaire de fenêtres partagé par les signaux répétés."""
    header = HEADER + f"<a href='index.html'>Toutes les familles</a><h1>{title}</h1>"
    if not len(alerts):
        _text(path, header + "<p>Aucune alerte.</p></body></html>")
        return
    ix = np.unique(np.r_[alerts.decision_i.to_numpy(), np.vstack(alerts.ids).ravel()])
    points = ix[ix >= 0]
    # Les séquences M1 voisines partagent la quasi-totalité de leurs bougies.
    flag = np.zeros(len(t) + 1, dtype=int)
    np.add.at(flag, np.maximum(0, points - 23), 1)
    flag[points + 1] -= 1
    indexes = np.flatnonzero(np.cumsum(flag[:-1]) > 0)
    candles = pd.DataFrame(
        np.column_stack([t[indexes], np.rint(ohlc[indexes] * 100).astype(int)]), index=indexes
    ).to_json(orient="index")
    refs = alerts.drop_duplicates(["query_i", "signal"])
    js = alerts[["source", "decision_i", "signal", "query_i", "family", "status"]].to_json(
        orient="values"
    )
    reference = (
        refs[["ids", "distance", "outcomes"]]
        .set_axis(refs.query_i * refs.signal)
        .to_json(orient="index")
    )
    _text(
        path,
        header
        + """
    <p>Alertes simulées. Minute de décision et sept voisins historiques au maximum par direction.
    Horaires UTC. Les graphiques s’arrêtent à la clôture de décision. Les étiquettes sont rétrospectives.</p>
    <button id="back">Précédente</button><input type="number" id="num" min="1" value="1"><button id="next">Suivante</button>
    <span id="count"></span><div id="caption"></div><section id="plot"></section>
    <script>const rows="""
        + js
        + ", bars="
        + candles
        + ", refs="
        + reference
        + """;
    const el=id=>document.getElementById(id),num=el("num"),plot=el("plot");
    const state=x=>({"-1":"censure","0":"expiration","1":"succès","2":"invalidation","3":"ambiguïté"})[x];
    function draw(i,text){
      const date=new Date(1000*bars[i][0]).toISOString().slice(0,16).replace("T"," "),cs=[];
      for(let j=i;j>=i-23 && bars[j] && bars[i][0]-bars[j][0]===60*(i-j);j--)cs.unshift([1,2,3,4].map(k=>bars[j][k]));
      const fig=document.createElement("figure"),canvas=document.createElement("canvas");
      canvas.width=240;canvas.height=110;const ctx=canvas.getContext("2d");
      const low=Math.min(...cs.flat()),hi=Math.max(...cs.flat()),Y=v=>5+100*(hi-v)/Math.max(1,hi-low);
      cs.forEach(([o,h,l,c],j)=>{ctx.fillStyle=c>=o?"#008477":"#b84b25";
        ctx.fillRect(5+10*j,Y(h),1,Math.max(1,Y(l)-Y(h)));ctx.fillRect(2+10*j,Y(Math.max(o,c)),7,Math.max(1,Math.abs(Y(o)-Y(c))))});
      fig.append(text,document.createElement("br"),date+" · n° "+i,canvas,low/100+" à "+hi/100);plot.append(fig);
    }
    function update(step=0){num.value=Math.max(1,Math.min(rows.length,Math.floor(+num.value)+step));
      const [src,i,side,q,k,out]=rows[num.value-1], {ids,distance:dist,outcomes:labels}=refs[q*side];
      el("count").textContent=" sur "+rows.length+" alertes";
      el("caption").textContent=src+" · "+(side===1?"hausse":"baisse")+" · famille "+k+" · dernier calcul à la barre "+q;
      plot.replaceChildren();draw(i,"Décision · "+state(out));
      ids.forEach((j,r)=>{if(j>=0)draw(j,"Distance "+dist[r].toFixed(3)+" · "+state(labels[r]))});
    }
    num.onchange=()=>update();el("back").onclick=()=>update(-1);el("next").onclick=()=>update(1);update();
    </script></body></html>""",
    )


def _alerts(signals, method, test, t, loc, data, labs, counts):
    frames = []
    for src in (method, method + "_neighbors", "consensus", "with_neighbors"):
        signal = signals[src].to_numpy()
        j = np.flatnonzero(signal)
        if not len(j):
            continue
        side = (signal[j] > 0).astype(int)
        q = loc[j]
        ids = data["indices"][q, side]
        d = data["distances"][q, side]
        if (ids >= test[j, None]).any():
            raise ValueError("Voisin non historique")
        outcomes = np.where(
            side[:, None] == 1, labs[1].status.to_numpy()[ids], labs[0].status.to_numpy()[ids]
        )
        outcomes = np.where(ids >= 0, outcomes, -1)
        frames.append(
            pd.DataFrame(
                {
                    "source": src,
                    "decision_i": test[j],
                    "decision_time": t[test[j]],
                    "signal": signal[j],
                    "query_i": data["query_i"][q],
                    "family": data["family"][q],
                    "status": np.where(side == 1, counts[1]["status"][j], counts[0]["status"][j]),
                    "ids": list(ids),
                    "distance": list(d),
                    "outcomes": list(outcomes),
                    "neighbor_times": list(np.where(ids >= 0, t[ids], -1)),
                    "distinct": (ids >= 0).sum(1),
                }
            )
        )
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values("decision_i", kind="stable")


def evaluate(root, profile, out):
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True, parents=True)
    protocol = plan()
    cfg = protocol[profile]
    bars = pd.read_parquet(root / "bars.parquet", columns=["time", "open", "high", "low", "close"])
    t = bars.time.to_numpy() + 60
    if t[-1] > RESERVED:
        raise ValueError("Période interdite")
    prices = bars[["open", "high", "low", "close"]].to_numpy()
    labs = [
        pd.read_parquet(
            root / "labels" / (side + ".parquet"),
            columns=[
                "fill_time",
                "label_end",
                "status",
                "observed",
                "first_adverse",
                "potential",
                "drawdown",
            ],
        )
        for side in SIDES
    ]
    first = root / "neural" / "inputs" / str(cfg["folds"][0])
    with np.load(first / "pack.npz") as base:
        n = len(base["train_i"])
    x = torch.tensor(
        np.load(first / "x.npy", mmap_mode="r")[np.linspace(0, n - 1, min(512, n), dtype=int)]
    )
    anchors = {}
    rows, stability, alert_tables = [], [], []
    sections = [
        HEADER,
        """<h1>Familles de précurseurs · V25</h1><p>Test historique, montants en unités de prix.
    Les taux portent sur des minutes fortement corrélées. Un épisode de succès peut recouvrir plusieurs familles.
    Les intervalles descriptifs à 95 % rééchantillonnent des blocs calendaires de 28 jours, y compris le dernier bloc partiel.
    Le potentiel va jusqu’à l’invalidation ou 14 jours, bougie terminale incluse, sous réserve d’observation complète.
    Horaires UTC. Les exemples s’arrêtent à la clôture M1 indiquée. Chaque graphique a sa propre échelle.
    Identifiants locaux aux modèles. Voir <a href="families.csv">les mesures</a> et
    <a href="stability.csv">la stabilité</a>.</p>""",
    ]
    for year in cfg["folds"]:
        with np.load(root / "splits" / f"{year}.npz") as sp:
            test = sp["test"]
        cut = min(
            int(t[test[-1]] + 60), int(pd.Timestamp(f"{year + 1}-01-01", tz="UTC").timestamp()), RESERVED
        )
        counts = [_labels(lab, test, cut, protocol["horizon"]) for lab in labs]
        blocks = (t[test] - t[test[0]]) // (86400 * protocol["block_days"])
        nb = int(blocks.max() + 1)
        weights = (
            np.random.default_rng(year)
            .multinomial(nb, np.full(nb, 1 / nb), size=protocol["bootstrap"])
            .astype(float)
        )
        first_half = (t[test] - t[test[0]]) < (t[test[-1]] - t[test[0]]) / 2
        for seed in cfg["seeds"]:
            suffix = f"{year}/{seed}"
            signals = pd.read_parquet(
                root / "scores" / suffix / "signals.parquet",
                columns=["consensus", "with_neighbors", *REPS, *[n + "_neighbors" for n in REPS]],
            )
            if len(signals) != len(test):
                raise ValueError("Horloges d’alerte incompatibles")
            for method in REPS:
                title = f"{method} · {year} · graine {seed}"
                sections.append(f"<h2>{title}</h2>")
                folder = root / "neural" / suffix / method
                with np.load(folder / "neighbors.npz") as f:
                    data = {
                        k: f[k]
                        for k in (
                            "query_i",
                            "indices",
                            "distances",
                            "family",
                            "center",
                            "scale",
                            "centers",
                        )
                    }
                loc = np.searchsorted(data["query_i"], test, side="right") - 1
                if loc.min() < 0 or (t[test] - t[data["query_i"][loc]] >= 900).any():
                    raise ValueError("Actualisation invalide")
                family = data["family"][loc]
                anchors[method, year, seed] = _anchor(folder, method, x, data)
                a = _alerts(signals, method, test, t, loc, data, labs, counts)
                _alert_view(out / f"{year}-{seed}-{method}.html", t, prices, a, title)
                if len(a):
                    alert_tables.append(a.assign(year=year, seed=seed, representation=method))
                for d, side in enumerate(SIDES):
                    status = counts[d]["status"]
                    ok = np.isin(status, [0, 1, 2])
                    hit = status == 1
                    amp = counts[d]["amp"]
                    ep = counts[d]["ep"]
                    sign = 2 * d - 1
                    caught = np.unique(ep[hit & (signals[method].to_numpy() == sign)])
                    missed = hit & ~np.isin(ep, caught)
                    near = ok & ~hit & (amp >= 12000) & (amp <= 16000)
                    for proto in json.loads((folder / "families.json").read_text()):
                        k = proto["family"]
                        take = family == k
                        fail = take & ok & ~hit
                        row = {
                            "year": year,
                            "seed": seed,
                            "method": method,
                            "family": k,
                            "side": side,
                            "prototype": proto["prototype"],
                            "n_train": proto["n"],
                            "train_rate": proto["rates"][d],
                            "n": int(take.sum()),
                            "blocks": nb,
                            "active_blocks": len(np.unique(blocks[take])),
                            "resolved": int((take & ok).sum()),
                            "wins": int((take & hit).sum()),
                            "censored": int((take & (status == -1)).sum()),
                            "ambiguous": int((take & (status == 3)).sum()),
                            "episodes": len(np.unique(ep[take & hit])),
                            "complete": int((take & ok & np.isfinite(amp)).sum()),
                            "near_miss": int((near & take).sum()),
                            "opposite": int((take & (counts[1 - d]["status"] == 1)).sum()),
                            "deep": int((take & ok & counts[d]["deep"]).sum()),
                            "missed": len(np.unique(ep[take & missed])),
                            "missed_example": _example(test, take & missed),
                            "winner": _example(test, take & hit),
                            "loser": _example(test, take & near if (take & near).any() else fail),
                        }
                        for period, which in (("early", first_half), ("late", ~first_half)):
                            freq = float(take[which].mean())
                            rate = _ratio((take & hit & which).sum(), (take & ok & which).sum())
                            row[period + "_frequency"] = freq
                            row[period + "_lift_pp"] = float(
                                100 * (rate - _ratio((hit & which).sum(), (ok & which).sum()))
                            )
                        for key in ("prototype", "winner", "loser", "missed_example"):
                            row[key + "_utc"] = _stamp(t[row[key]]) if row[key] >= 0 else ""
                        row.update(bootstrap(blocks, weights, ok, hit, amp, take))
                        rows.append(row)
                        sections.append(_card(t, prices, row))
    for a, b in combinations(anchors, 2):
        if a[0] == b[0]:
            stability.append(
                {
                    "method": a[0],
                    "year_a": a[1],
                    "seed_a": a[2],
                    "year_b": b[1],
                    "seed_b": b[2],
                    "n": len(x),
                    "ari": adjusted_rand_score(anchors[a], anchors[b]),
                }
            )
    for file, df in (
        ("families", pd.DataFrame(rows)),
        (
            "stability",
            pd.DataFrame(
                stability, columns=["method", "year_a", "seed_a", "year_b", "seed_b", "n", "ari"]
            ),
        ),
    ):
        _text(out / f"{file}.csv", df.to_csv(index=False))
    alerts = (
        pd.concat(alert_tables, ignore_index=True)
        if alert_tables
        else pd.DataFrame(columns=["decision_i", "distinct"])
    )
    table(out / "alerts.parquet", alerts)
    _text(out / "index.html", "".join(sections) + "</body></html>")
    result = {
        "families": len(rows),
        "comparisons": len(stability),
        "consultations": len(alerts),
        "insufficient": int((alerts.distinct < 7).sum()),
    }
    save(out / "summary.json", result)
    return result
