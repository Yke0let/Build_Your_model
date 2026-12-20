"""Édition locale de l'atelier. Les préfixes aveugles sont des objets physiques autonomes."""

import ast
import base64
import gzip
import hashlib
import json
import re
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from vol25.core import epoch, save, sha, table
from vol25.data import ALL_SCALES
from vol25.v2.runner import Campaign

from .data import archive
from .paths import IDS, LIMIT, PLAN, A, C, D, R, W, ensure, load, read, write

ROOT = Path("src/vol25/v3")
WEB = ROOT / "web"
LEGACY = ROOT.parent / "audit/web"
OUT = W / "studio"
STATE = A / "studio"
DATA = A / "data"
BARS = Path("reports/v2_16000/audit_attribution/data")
BOOK = ("decisions", "orders", "lines", "baskets", "daily", "transitions")
DIRS = {"main": A / "main", "pilot": A / "pilot", **{x: A / "pilot/isolated" / x for x in "ABCD"}}
COLUMNS = [
    "policy",
    "t",
    "price",
    "side",
    "basket_id",
    "exposure",
    "avg_price",
    "realized",
    "latent",
    "equity",
    "peak",
    "drawdown",
    "risk_now",
    "fees_open",
    "age",
]
PRELINE = ["basket_id", "line_id", "t", "fill_time", "side", "qty", "entry_price"]
MODELS = ("atelier", "neighbors", "branches", "precision", "amplitudes", "risques")
BLIND, STEPS, PERIOD = 256, 4, 14400


def pack(key, data):
    assert re.fullmatch(r"[a-zA-Z0-9_-]+", key)
    raw = (
        data
        if isinstance(data, bytes)
        else json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    )
    z = base64.b64encode(gzip.compress(raw, compresslevel=3, mtime=0)).decode("ascii")
    file = OUT / f"{key}.js"
    result = f'put("{key}","{z}")'
    if not file.exists() or load(file) != result:
        write(file, result)


def records(frame):
    return json.loads(frame.to_json(orient="records", double_precision=15, force_ascii=False))


def tab(frame):
    return json.loads(
        frame.reset_index(drop=True).to_json(
            orient="split", index=False, double_precision=15, force_ascii=False
        )
    )


def calendar(ts):
    """Aléa fixé avant toute lecture de résultat. On demande seulement une grille d'observation."""
    ts = np.asarray(ts, dtype="i8")
    t = ts[(ts >= epoch("2021-01-01")) & ((ts < epoch("2023-11-01")) | (ts >= epoch("2024-04-01")))]
    ok = np.isin(t[:, None] + np.arange(STEPS) * PERIOD, ts).all(axis=1)
    # Fenêtres disjointes sur une grille de seize heures.
    t = t[ok & (t % (PERIOD * STEPS) == 0)]
    return np.random.default_rng(137).choice(t, size=BLIND, replace=False)


def prefixes():
    out = {}
    for unit in ALL_SCALES:
        edges, ohlc = archive(unit, LIMIT - 1)
        out[unit] = np.column_stack([edges[1:], np.rint(100 * np.nan_to_num(ohlc))]).astype("<i4")
    return out


def prefix(matrix, t):
    cuts = {}
    if t >= LIMIT:
        raise ValueError("Heure hors échantillon")
    for unit, rows in matrix.items():
        end = np.searchsorted(rows[:, 0], t, "right")
        sample = rows[max(0, end - (240 if unit == "M1" else 72)) : end]
        if len(sample) and sample[-1, 0] > t:
            raise AssertionError("Fuite")
        cuts[unit] = sample.ravel().tolist()
    return cuts


def prestate(d, lines, t):
    if int(d["t"]) != t:
        raise ValueError("Décision décalée")
    active = [{k: x[k] for k in PRELINE} for x in lines if x["fill_time"] < t <= x["exit_time"]]
    state = {k: d[k] for k in COLUMNS}
    if abs(sum(x["qty"] for x in active) - d["exposure"]) > 1e-8:
        raise ValueError("Pré-état incohérent")
    return state | {"positions": active}


def blind_packets():
    d = pd.read_parquet(
        A / "main/decisions.parquet", columns=COLUMNS, filters=[("policy", "=", "FI"), ("t", "<", LIMIT)]
    ).sort_values("t")
    frames = {r["t"]: r for r in records(d[d.t % PERIOD == 0])}
    lines = records(pd.read_parquet(A / "main/lines.parquet", filters=[("policy", "=", "FI")]))
    windows = calendar(sorted(frames))
    matrix = prefixes()
    for i, start in enumerate(windows):
        for j in range(STEPS):
            t = int(start + j * PERIOD)
            state = prestate(frames[t], lines, t)
            pack(f"w{i}_{j}", {"state": state, "bars": prefix(matrix, t)})
    save(
        STATE / "blind.json",
        {"starts": windows.tolist(), "steps": STEPS, "keys": COLUMNS, "line_keys": PRELINE, "seed": 137},
    )


def booklet():
    m = pd.read_csv(DATA / "marks.csv")
    pack("guide", records(m[["id", "cas", "pointed", "closed", "video", "comment"]]))
    matrix = prefixes()
    d = pd.read_parquet(A / "pilot/decisions.parquet")
    ll = pd.read_parquet(A / "pilot/lines.parquet")
    lines = {k: records(ll[ll.policy == k]) for k in IDS}
    for t in set(m.pointed) | set(m.closed):
        sample = records(d[d.t == t])
        views = {x["policy"]: prestate(x, lines[x["policy"]], t) for x in sample}
        pack(
            f"p{t}",
            {"state": views["FI"], "states": views, "bars": prefix(matrix, t), "decisions": sample},
        )


def check_prices(unit):
    """Réutilisation exacte de la série V2.2 après contrôle contre les tableaux natifs."""
    content = load(BARS / f"bar-{unit}.js")
    b = content.split('"')[3]
    matrix = np.frombuffer(gzip.decompress(base64.b64decode(b)), dtype="<i4").reshape(-1, 5)
    if matrix[-1, 0] >= LIMIT:
        raise AssertionError(unit)
    edges, ohlc = archive(unit, LIMIT - 1)
    if unit == "M1":
        keep = np.isfinite(ohlc[:, 0])
        ohlc = ohlc[keep]
        edges = np.concatenate((edges[:1], edges[1:][keep]))
    np.testing.assert_array_equal(matrix[:, 0], edges[1:])
    np.testing.assert_array_equal(matrix[:, 1:], np.rint(100 * np.nan_to_num(ohlc)))
    write(OUT / f"bar-{unit}.js", content)


def portfolios(key, path, policies=IDS):
    book = {}
    for table_name in BOOK:
        data = pd.read_parquet(path / f"{table_name}.parquet")
        for col in ["t", "fill_time", "exit_time", "day", "decision_time"]:
            if col in data and (data[col] >= LIMIT).any():
                raise ValueError(f"{key}/{table_name} hors période")
        for pol in policies:
            part = data.loc[data.policy == pol]
            if table_name == "decisions":
                if not len(part) or part.t.duplicated().any():
                    raise ValueError(f"{pol} absent ou dupliqué")
                part = part.sort_values("t")
            book.setdefault(pol, {})[table_name] = tab(part)
    for pol, logs in book.items():
        pack(key + "-" + pol, logs)


def split_panels(path, key):
    frame = pd.read_parquet(path)
    if len(frame) and "t" in frame:
        if (frame.t >= LIMIT).any():
            raise ValueError("Date interdite")
        if "ref_t" in frame and ((frame.ref_t >= frame.t) | (frame.known_at >= frame.t)).any():
            raise ValueError("Voisin non connu")
        for n, l in frame.groupby(frame.t // (30 * 86400)):
            pack(key + "-" + str(int(n)), tab(l))


def neighbor_features(paths):
    # Références déjà résolues, indexées par la clôture M1 d'origine.
    refs = (
        pd.concat([pd.read_parquet(f, columns=["ref_t", "ref_i"]) for f in paths])
        .drop_duplicates()
        .sort_values("ref_t")
    )
    idx = refs.ref_i.to_numpy("i8")
    times = np.load(R / "native/times.npy", mmap_mode="r")
    n = np.searchsorted(times, LIMIT)
    if not len(idx) or min(idx) < 0 or max(idx) >= n or not refs.ref_t.is_unique:
        raise ValueError("Indices de référence incompatibles")
    np.testing.assert_array_equal(times[idx], refs.ref_t)
    parts = [refs.rename(columns={"ref_t": "t", "ref_i": "i"}).reset_index(drop=True)]
    for stem, name, pre in [
        ("descriptors", "descriptor_names", ""),
        ("partial", "partial_names", "partial_"),
    ]:
        columns = [pre + x for x in read(R / f"native/{name}.json")]
        m = np.load(R / f"native/{stem}.npy", mmap_mode="r")
        parts.append(pd.DataFrame(m[idx], columns=columns))
    table(STATE / "neighbors.parquet", pd.concat(parts, axis=1))


def code(src):
    lines = load(src)
    tree = ast.parse(lines)
    fn = {
        n.name: [n.lineno, n.end_lineno]
        for n in ast.walk(tree)
        if isinstance(n, (ast.ClassDef, ast.FunctionDef))
    }
    return {"path": str(src), "lines": lines.splitlines(), "sha": sha(src), "fn": fn}


def tablefile(path):
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def summary(paths, tables, variants, models, sources):
    files = {name: records(tablefile(path)) for name, path in tables.items()}
    proofs = {str(k): sha(k) for k in paths}
    keys = [*DIRS, *variants]
    totals = {}
    for key in keys:
        path = DIRS.get(key, A / "variants" / key)
        daily = pd.read_parquet(path / "daily.parquet")
        totals[key] = {}
        for p, dd in daily.groupby("policy"):
            totals[key][p] = {
                "net": float(dd.net.sum()),
                "dd": float(dd.drawdown.max()),
                "fees": float(dd.fees.sum()),
                "exposure": float(dd.exposure.sum()),
                "mean": float(dd.loc[dd.complete, "net"].mean()) if dd.complete.any() else None,
                "n": int(dd.complete.sum()),
            }
    lookup = {name: str(path) for name, path in tables.items()}
    pack(
        "data",
        {
            "variants": variants,
            "models": models,
            "hashes": proofs,
            "tables": files,
            "paths": lookup,
            "totals": totals,
            "plan": read(PLAN),
            "gel": sha(D / "GEL.sha256"),
        },
    )
    pack("source", {src.stem: code(src) for src in sources})
    save(
        STATE / "checks.json",
        {"sources": proofs, "models": models, "variants": variants, "totals": totals},
    )


def assets():
    # Réutilisation des primitives SVG, tableaux, formatage et code exacts du V2.2.
    legacy = load(LEGACY / "reader.js")
    tools = legacy[legacy.index("const esc=") : legacy.index("function modal(")]
    tools += legacy[legacy.index("function code(") : legacy.index("const proof=")]
    tools += legacy[legacy.index("function upper(") : legacy.index("function focusTrade(")]
    charts = load(LEGACY / "charts.js").split("function levels(")[0]
    write(OUT / "primitives.js", tools + charts)
    for p in WEB.iterdir():
        if p.is_file():
            write((W if p.name == "index.html" else OUT) / p.name, load(p))


def build():
    import inspect

    ensure()
    with Campaign(STATE) as c:

        def stage(name, fn, inputs, keys, *dependencies, params=None):
            # Le cache est propre à chaque bloc de données et à ses transformateurs.
            h = hashlib.sha256()
            for f in [fn.func if isinstance(fn, partial) else fn, *dependencies, pack, tab, records]:
                h.update(inspect.getsource(f).encode())
            c.stage(
                name,
                fn,
                inputs=list(inputs),
                outputs=[OUT / f"{k}.js" for k in keys],
                params=[params, h.hexdigest()],
            )

        def archive_book(name, path, pols=IDS):
            files = [path / f"{k}.parquet" for k in BOOK]
            stage(name, partial(portfolios, name, path, pols), files, [name + "-" + p for p in pols])
            return files

        paths = [D / "GEL.sha256", PLAN, DATA / "features.parquet", R / "bars.parquet"]
        for k, p in DIRS.items():
            paths.extend(archive_book(k, p))
        variants = []
        for p in sorted((A / "variants").glob("*-FI")):
            if p.stem.split("-")[0] not in [
                "calendar",
                "resume",
                "winning",
                "trailing",
                "reduce",
                "h4",
                "lower",
                "delay",
                "unfiltered",
                "flat",
            ]:
                continue
            if all((p / f"{k}.parquet").is_file() for k in BOOK):
                variants.append(p.name)
                paths.extend(archive_book(p.name, p, ("FI",)))
        native = [R / f"native/{k}_{j}.npy" for k in ALL_SCALES for j in ["edges", "ohlc"]]
        for j, u in enumerate(ALL_SCALES):
            k = "bar-" + u
            stage(
                k, partial(check_prices, u), [BARS / f"{k}.js", *native[2 * j : 2 * j + 2]], [k], archive
            )
        pack_inputs = [
            DATA / "marks.csv",
            *native,
            A / "pilot/decisions.parquet",
            A / "pilot/lines.parquet",
        ]
        mm = pd.read_csv(DATA / "marks.csv")
        stage(
            "guided",
            booklet,
            pack_inputs,
            ["guide", *[f"p{v}" for v in sorted(set(mm.pointed) | set(mm.closed))]],
            prefix,
            prefixes,
            prestate,
            archive,
            params=[COLUMNS, PRELINE],
        )
        stage(
            "prefix",
            blind_packets,
            [*native, A / "main/decisions.parquet", A / "main/lines.parquet"],
            [f"w{i}_{j}" for i in range(BLIND) for j in range(STEPS)],
            prefix,
            prefixes,
            prestate,
            archive,
            calendar,
            params=[COLUMNS, PRELINE, BLIND, STEPS],
        )

        def split(path, key):
            available = pd.read_parquet(path, columns=["t"]).t
            if available.empty:
                return False
            keys = [key + "-" + str(i) for i in sorted((available // (86400 * 30)).unique())]
            stage(key, partial(split_panels, path, key), [path], keys)
            paths.append(path)
            return True

        split(DATA / "features.parquet", "features")
        models = {}
        for p in sorted((A / "models").glob("202[34]-[0-9]*")):
            if (p / "coherence.json").is_file():
                models[p.name] = [
                    k
                    for k in MODELS
                    if (p / f"{k}.parquet").exists()
                    and len(pq.read_schema(p / f"{k}.parquet")) > 0
                    and split(p / f"{k}.parquet", k + "-" + p.name)
                ]
                paths.append(p / "coherence.json")
        references = [
            A / "models" / k / "neighbors.parquet" for k, v in models.items() if "neighbors" in v
        ]
        if references:
            sources = [
                R / "native" / k
                for k in (
                    "times.npy",
                    "descriptors.npy",
                    "descriptor_names.json",
                    "partial.npy",
                    "partial_names.json",
                )
            ]
            dst = STATE / "neighbors.parquet"
            c.stage(
                "prefixes_neighbors",
                partial(neighbor_features, references),
                inputs=[*references, *sources],
                outputs=[dst],
                params=inspect.getsource(neighbor_features),
            )
            split(dst, "refs")
        tables = {
            "rulers": DATA / "rulers.csv",
            "marks": DATA / "marks.csv",
            "labels": A / "market/labels.parquet",
            "manual": A / "pilot/manual.csv",
            "contrasts": C / "contrastes.csv",
            "imposed": A / "pilot/imposed.csv",
            "imposed_tr": A / "pilot/imposed_transitions.parquet",
            "sequences": C / "sequentiel.csv",
            "controls": C / "temoins.csv",
            "impulses": C / "impulsions.csv",
        }
        for k in ["main", "pilot"]:
            for table in ["divergences", "ablations"]:
                tables[k + table] = A / k / f"{table}.parquet"
        tables.update(
            {
                "patternRows": A / "stats/motifs.parquet",
                "catalog": A / "stats/catalogue.parquet",
                "patterns": C / "motifs.csv",
                "horizons": C / "horizons.csv",
                "detection": C / "detection_reference.csv",
                "stress": C / "stress.csv",
            }
        )
        for k in ("previsions", "fiabilite", "effets", "regimes", "ablation", "survie"):
            tables["forecast_" + k] = C / "modeles" / (k + ".csv")
        for p in sorted((A / "sequential").glob("*/choices.parquet")):
            tables["choices/" + p.parent.name] = p
        tables = {k: v for k, v in tables.items() if v.is_file()}
        paths.extend(tables.values())
        paths.extend(
            p for p in [C / "transitions.csv", C / "portefeuilles_journaliers.csv"] if p.is_file()
        )
        sources = [
            ROOT / k
            for k in (
                "engine.py",
                "reference.py",
                "forecast_data.py",
                "forecast_math.py",
                "forecast_net.py",
                "forecast_eval.py",
                "forecast_archives.py",
                "sequential.py",
                "stats_patterns.py",
                "stats_events.py",
            )
            if (ROOT / k).is_file()
        ]
        paths.extend(sources)
        summary(paths, tables, variants, models, sources)
        assets()
        print(
            "Atelier",
            W / "index.html",
            len(models),
            "plis et graines",
            len(variants),
            "variantes",
            len(tables),
            "tables",
        )


if __name__ == "__main__":
    build()
