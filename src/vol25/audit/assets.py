"""Sérialisation par blocs pour lecteur file://. Aucun ajustement ou appel réseau."""

import base64
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from vol25.core import atomic, save
from vol25.hpc import parallel_map
from vol25.v2.native import LENGTHS
from vol25.v2.portfolio import shifted
from vol25.v2.portfolio_engine import confirm
from vol25.v2.prospective import frozen
from vol25.v2.runner import Campaign
from vol25.v2.scoring import MEMBERS, NEIGHBORS

from .common import LIMIT, WEB, A, R, load

B = 4096
OUT = WEB / "data"
FOLDS = ("2024-42", "2024-137", "2023-42", "2023-137")
METRICS = ("siamese", "supcon", "triplet", "ts2vec")


def pack(key, data):
    """Colonne typée ou JSON. Gzip déterministe et enveloppe de script local."""
    if isinstance(data, np.ndarray):
        payload = data.tobytes()
    else:
        payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    code = (
        b'put("'
        + key.encode()
        + b'","'
        + base64.b64encode(gzip.compress(payload, compresslevel=2, mtime=0))
        + b'");'
    )
    atomic(OUT / (key + ".js"), lambda p: p.write_bytes(code))


def mm(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def candles(tf):
    if tf == "M1":
        bars = pd.read_parquet(
            R / "bars.parquet",
            columns=["time", "open", "high", "low", "close"],
            filters=[("time", "<", LIMIT - 60)],
        )
        t = bars.pop("time").to_numpy() + 60
        ohlc = bars.to_numpy()
    else:
        edges = mm(R / "native" / f"{tf}_edges.npy")[1:]
        t = edges[edges < LIMIT]
        ohlc = mm(R / "native" / f"{tf}_ohlc.npy")[: len(t)]
    prices = np.rint(np.nan_to_num(ohlc) * 100)
    assert np.all((prices >= 0) & (prices < 2**31)) and np.all(np.diff(t) > 0)
    mat = np.column_stack([t, prices]).astype("<i4")
    pack("bar-" + tf, mat)
    return len(t)


def features(year):
    idx = np.load(R / f"splits/{year}.npz")["test"]
    assert np.all(np.diff(idx) == 1)
    d, p = (mm(R / f"native/{k}.npy") for k in ("descriptors", "partial"))
    for a in range(0, len(idx), B):
        i = idx[a : a + B]
        # Colonnes adjacentes par minute. Chaque bloc est lisible indépendamment.
        pack(f"features-{year}-{a // B}", np.column_stack([d[i], p[i]]).astype("<f4"))
    return len(idx)


def labels(side):
    frame = pd.read_parquet(
        R / f"labels/{side}.parquet",
        columns=[
            "decision_time",
            "status",
            "duration",
            "episode",
            "first_target",
            "first_adverse",
            "observed",
            "priority",
        ],
        filters=[("decision_time", "<", LIMIT)],
    )
    t = frame.pop("decision_time").to_numpy()
    np.testing.assert_array_equal(t, mm(R / "native/times.npy")[: len(t)])
    pack("labels-" + side, frame.to_numpy(dtype="<i4"))
    return len(t)


def fold(key):
    year, seed = key.split("-")
    f = Path(year) / seed
    folder = R / "scores" / f
    port = R / "portfolio" / f
    tab = R / "tab" / f
    net = R / "neural" / f
    with np.load(R / f"splits/{year}.npz") as z:
        test = z["test"]
        pos = np.searchsorted(z["infer"], test)
        np.testing.assert_array_equal(z["infer"][pos], test)
    ix = slice(pos[0], pos[-1] + 1)
    dec = pd.read_parquet(folder / "decisions.parquet")
    np.testing.assert_array_equal(test, dec.i)
    assert dec.decision_time.max() < LIMIT and np.all(np.diff(pos) == 1)
    sig = pd.read_parquet(folder / "signals.parquet")
    methods = list(sig)
    times = dec.decision_time.to_numpy()
    tr = pd.read_parquet(port / "trades.parquet")
    selected = load(port / "simple.json")["selected"]
    base = dec.signal.to_numpy()
    t = times - 60
    bars = pd.read_parquet(R / "bars.parquet", columns=["open", "high", "low", "close"]).iloc[test]
    prices = np.ascontiguousarray(np.rint(bars.to_numpy() * 100).astype("int64"))
    for delay in (1, 7, 28):
        sig[f"shift_{delay}d"] = shifted(t, base, delay)
    # Sauvegarder aussi les origines sans remplissage. Elles sont connues à i,
    # y compris quand la cotation future manque ou que le livre est occupé.
    for w in (0, 1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30, 240):
        for k in range(1, 4 if w else 2):
            name = f"entry_{'H4' if w == 240 else 'M' + str(w)}_{k}" if w else "entry_pullback"
            signal, origins = confirm(t, prices, base, w, k)
            sig[name] = signal
            active = np.flatnonzero(signal)
            np.testing.assert_array_equal(signal[active], base[origins[active]])
            ago = np.arange(len(t)) - origins
            assert ago.min() >= 0 and ago.max() <= 4320
            rows = tr.loc[tr.name.eq(name)]
            np.testing.assert_array_equal(times[origins[rows.decision.to_numpy()]], rows.trigger_time)
            pack(f"origin-{key}-{name}", ago.astype("<i2"))
    rl = pd.read_parquet(port / "rl_actions.parquet")
    loc = np.searchsorted(times, rl.decision_time)
    np.testing.assert_array_equal(times[loc], rl.decision_time)
    for method in ("dqn", "ppo"):
        v = np.zeros(len(t), np.int8)
        v[loc] = rl[method + "_flat"]
        sig["portfolio_" + method] = v
    fixed = np.zeros(len(t), np.int8)
    ref = tr[tr.name.eq("consensus")]
    fixed[ref.decision.to_numpy()] = ref.side
    for name in pd.read_parquet(port / "results.parquet").name:
        if name not in sig:
            sig[name] = (
                fixed
                if name.startswith("fixed_")
                else (
                    np.zeros(len(t), np.int8)
                    if name == "portfolio_selected" and selected == "abstain"
                    else base
                )
            )
        rows = tr[tr.name.eq(name)]
        np.testing.assert_array_equal(sig[name].to_numpy()[rows.decision], rows.side)
    pack("signals-" + key, sig.to_numpy(dtype="i1").T)
    pack("rl-" + key, json.loads(rl.to_json(orient="records")))
    steps = pd.read_parquet(port / "transition.parquet")
    pack("transition-" + key, json.loads(steps.to_json(orient="records", double_precision=14)))
    sources = {}
    raw = {}
    for kind in ("neural", "tab", "witness"):
        for path in sorted((R / kind / f).glob("*.npy")):
            sources[path.stem] = str(path)
            raw[path.stem] = mm(path)[ix]
    cal = load(folder / "calibration.json")
    th = load(folder / "thresholds.json")
    # Vérification par recomposition seulement, jamais de fit.
    probs, signal = frozen({k: raw[k] for k in MEMBERS}, cal, th)
    np.testing.assert_allclose(probs, dec[["down", "up"]], rtol=0, atol=1e-13)
    np.testing.assert_array_equal(signal, base)
    for method in th:
        frozen_p = mm(folder / "probabilities" / f"{method}.npy")
        assert len(frozen_p) == len(t)
    precision = {name: str(values.dtype) for name, values in raw.items()}
    for a in range(0, len(test), B):
        s = slice(a, a + B)
        # Le type float64 préserve les sorties doubles et les seuils à égalité.
        pack(f"raw-{key}-{a // B}", np.column_stack([x[s] for x in raw.values()]).astype("<f8"))
    for method in METRICS:
        with np.load(net / method / "neighbors.npz") as z:
            q = z["query_i"]
            idx = z["indices"]
            assert np.all(idx < test[0])
            mat = np.column_stack(
                [q, z["family"], idx.reshape(len(q), -1), z["distances"].reshape(len(q), -1)]
            )
            pack("bank-" + key + "-" + method, mat.astype("<f4"))
    for side in ("down", "up"):
        folder2 = tab / "extras" / side
        arrays = []
        for method in ("knn", "kit_pair"):
            ids = mm(folder2 / f"{method}_indices.npy")[ix]
            assert ids.max() < test[0]
            arrays.extend([ids, mm(folder2 / f"{method}_distances.npy")[ix]])
        arrays.extend(
            [
                mm(folder2 / f"{k}_incidence.npy")[ix].reshape(len(test), -1)
                for k in ("hazard", "knn", "kit_pair")
            ]
        )
        arrays.append(mm(folder2 / "ablation.npy")[ix])
        arrays.append(pd.read_parquet(folder2 / "quantiles.parquet").iloc[ix, 1:].to_numpy())
        for a in range(0, len(test), B):
            pack(
                f"aux-{key}-{side}-{a // B}",
                np.column_stack([x[a : a + B] for x in arrays]).astype("<f4"),
            )
    report = {
        "key": key,
        "year": int(year),
        "seed": int(seed),
        "start": int(test[0]),
        "n": len(test),
        "methods": methods,
        "signals": list(sig),
        "sources": sources,
        "raw": list(raw),
        "dtypes": precision,
        "cal": cal,
        "th": th,
        "selected": selected,
        "members": list(MEMBERS),
        "neighbors": list(NEIGHBORS),
        "metrics": list(METRICS),
        "trades": len(tr),
        "decisions": len(dec),
        "no_delta": True,
        "base": str(folder),
        "port": str(port),
    }
    save(A / "assets" / f"{key}.json", report)
    return len(tr)


def work(job):
    kind, key = job
    result = {"bar": candles, "feat": features, "fold": fold, "label": labels}[kind](key)
    print(kind, key, result, flush=True)
    return result


def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    jobs = (
        [("bar", k) for k in LENGTHS]
        + [("label", k) for k in ("down", "up")]
        + [("feat", y) for y in (2024, 2023)]
        + [("fold", f) for f in FOLDS]
    )
    parallel_map(work, jobs, workers=5)
    save(
        A / "assets/layout.json",
        {
            "lengths": LENGTHS,
            "size": B,
            "features": load(R / "native/descriptor_names.json")
            + ["partial_" + s for s in load(R / "native/partial_names.json")],
            "limit": LIMIT,
        },
    )


def main():
    with Campaign(A / "asset_runs") as c:
        c.stage(
            "data",
            prepare,
            inputs=[Path(__file__), Path(__file__).with_name("common.py"), A / "checks/archives.json"],
            outputs=[A / "assets", OUT],
        )


if __name__ == "__main__":
    main()
