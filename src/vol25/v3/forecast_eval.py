"""Décisions, comparaisons de précision et contributions locales gelées."""

import numpy as np
import pandas as pd
import torch

from vol25.core import save, table
from vol25.data import ALL_SCALES

from .forecast_archives import archive
from .forecast_data import NAMES, A, Q
from .forecast_math import SIDES, H, calibrate, causal_windows, decide, transform
from .forecast_net import VARIANTS, benchmark, predict, restore

OUTPUTS = (
    "atelier.parquet",
    "neighbors.parquet",
    "risques.parquet",
    "amplitudes.parquet",
    "precision.parquet",
    "branches.parquet",
    "calibration.json",
    "recherche.json",
    "ecarts.parquet",
    "performance.json",
    "statuts.parquet",
    "coherence.json",
)


def after_calibration(d, a):
    p = np.full_like(a, np.nan)
    levels = np.empty(2)
    details = {}
    for j, name in enumerate(NAMES):
        p[:, j], levels[j], details[name] = calibrate(a[:, j], d["status"][:, j], d["cal"], d["tune"])
    test = d["test"]
    return (a[test], p[test], levels, decide(p[test], levels)), details


def apply(a, levels, details):
    p = np.column_stack([transform(a[:, s], details[k]) for s, k in enumerate(NAMES)])
    return p, decide(p, levels)


def precision(d, name, device, out):
    partial = name == "multi_partial"
    weights = torch.load(out / name / "weights.pt", map_location="cpu", weights_only=True)
    w, _ = causal_windows(d["x"], d["t"])
    test = d["test"]
    idx = np.r_[d["cal"], d["tune"], test]
    cpu = restore(weights, partial, "cpu", torch.float64)
    x = torch.as_tensor(w[idx], dtype=torch.float64)
    (a, q, att), speed = benchmark(cpu, x, "cpu")
    raw = np.full(d["status"].shape, np.nan)
    raw[idx] = a
    method, details = after_calibration(d, raw)
    ref, proba, threshold, signals = method
    nt = len(test)
    speeds = {"CPU64": speed}
    att = att[-nt:]
    q = q[-nt:]
    common = {"t": d["t"][test], "i": d["i"][test], "method": name}
    comparisons = []
    ablations = []
    if device != "cpu":
        gpu = restore(weights, partial, device, torch.float32)
        gx = x.to(device=device, dtype=torch.float32)
        for tag in ["FP32", "BF16"] if torch.cuda.is_bf16_supported() else ["FP32"]:
            (b, r, _), timing = benchmark(gpu, gx, device, tag == "BF16")
            b = b[-nt:]
            max_q = np.abs(q - r[-nt:]).max()
            est, sig = apply(b, threshold, details)
            speeds[tag] = {
                **timing,
                "max_delta_score": np.abs(ref - b).max(),
                "max_delta_quantiles": max_q,
                "decision_changes": int((sig != signals).sum()),
                "compared": nt,
            }
            for h, side in enumerate(SIDES):
                gap = np.abs(proba[:, h] - threshold[h])
                near = np.zeros(nt, bool)
                near[np.argsort(gap, kind="stable")[:128]] = True
                comparisons.append(
                    pd.DataFrame(
                        {
                            **common,
                            "precision": tag,
                            "side": side,
                            "threshold": threshold[h],
                            "cpu64": ref[:, h],
                            "gpu": b[:, h],
                            "p_cpu64": proba[:, h],
                            "p_gpu": est[:, h],
                            "gap": gap,
                            "near": near & np.isfinite(gap),
                            "signal_cpu64": signals,
                            "signal_gpu": sig,
                            "changed": signals != sig,
                            "crossed": (proba[:, h] > threshold[h]) != (est[:, h] > threshold[h]),
                        }
                    )
                )
    for k, tf in enumerate(ALL_SCALES):
        b, r, _ = predict(cpu, x[-nt:], k)
        est, sig = apply(b, threshold, details)
        for h, side in enumerate(SIDES):
            ablations.append(
                pd.DataFrame(
                    {
                        **common,
                        "side": side,
                        "omit": tf,
                        "attention": att[:, k],
                        "raw": b[:, h],
                        "probability": est[:, h],
                        "delta": est[:, h] - proba[:, h],
                        "signal": sig,
                        "delta_q50": r[:, h, 1] - q[:, h, 1],
                        "delta_mae50": r[:, h, 4] - q[:, h, 4],
                        "changed": sig != signals,
                    }
                )
            )
    return method, q, details, speeds, comparisons, ablations


def as_table(d, methods, quant):
    test = d["test"]
    common = {
        "i": d["i"][test],
        "t": d["t"][test],
        "regime": d["regime_state"][test],
        "continuation": d["continuation"][test],
    }
    rows = []
    amplitudes = []
    for j, side in enumerate(SIDES):
        for key, (a, p, levels, sig) in methods.items():
            rows.append(
                pd.DataFrame(
                    {
                        **common,
                        "side": side,
                        "method": key,
                        "raw": a[:, j],
                        "probability": p[:, j],
                        "threshold": levels[j],
                        "signal": sig,
                        **{
                            name: quant[key][:, j, h] if key in quant else np.nan
                            for h, name in enumerate(Q)
                        },
                    }
                )
            )
        for key, q in quant.items():
            amplitudes.append(
                pd.DataFrame(
                    {
                        **common,
                        "side": side,
                        "method": key,
                        **{name: q[:, j, h] for h, name in enumerate(Q)},
                    }
                )
            )
    return pd.concat(rows, ignore_index=True), pd.concat(amplitudes, ignore_index=True)


def incidence(d, risk):
    rows = []
    test = d["test"]
    for name, a in risk.items():
        for h, minutes in enumerate(H):
            for j, side in enumerate(SIDES):
                rows.append(
                    pd.DataFrame(
                        {
                            "t": d["t"][test],
                            "i": d["i"][test],
                            "side": side,
                            "method": name,
                            "horizon_min": minutes,
                            "success": a[:, j, h, 0],
                            "adverse": a[:, j, h, 1],
                            "survival": a[:, j, h, 2],
                        }
                    )
                )
    return pd.concat(rows, ignore_index=True)


def labels(d):
    test = d["test"]
    common = {"i": d["i"][test], "t": d["t"][test]}
    col = [
        "status",
        "known_at",
        "episode",
        "mae",
        "potential",
        "amp_known_at",
        "duration",
        "observed",
        *[f"status{h}" for h in H],
    ]
    return pd.concat(
        [
            pd.DataFrame({**common, "side": side, **{k: d[k][test, j] for k in col}})
            for j, side in enumerate(SIDES)
        ],
        ignore_index=True,
    )


def evaluate(year, seed, d, device, out):
    methods, risk, amplitude, peers, checks, drift, cal = archive(year, seed, d, device)
    test = d["test"]
    count_v2 = len(methods)
    if count_v2 != 46:
        raise ValueError("Inventaire des archives incomplet")
    cal["frequency"] = {s: {"prior": True} for s in NAMES}
    quant = {"quantiles_v2": amplitude}
    for name in ("euclidean", "dtw", "regime", "structure", "cusum"):
        if name in methods:
            raise ValueError("Collision de noms")
        methods[name], cal[name] = after_calibration(d, d[name])
        if name + "_q" in d:
            quant[name] = d[name + "_q"][test]
            risk[name] = d[name + "_risk"][test]
    speeds = {}
    precision_rows = []
    ablation_rows = []
    for name in VARIANTS:
        methods[name], quant[name], cal[name], speeds[name], compare, ablate = precision(
            d, name, device, out
        )
        precision_rows.extend(compare)
        ablation_rows.extend(ablate)
    signals, amp = as_table(d, methods, quant)
    all_peers = pd.concat(
        [peers, pd.read_parquet(A / f"common-{year}/neighbors.parquet", use_threads=False)],
        ignore_index=True,
    )
    if (all_peers.known_at >= all_peers.t).any() or all_peers.duplicated(
        ["t", "side", "method", "group"]
    ).any():
        raise ValueError("Audit des références")
    if signals.duplicated(["t", "side", "method"]).any() or len(signals) != 2 * len(test) * len(methods):
        raise ValueError("Matrice de prévisions incomplète")
    table(out / "atelier.parquet", signals)
    table(out / "neighbors.parquet", all_peers)
    table(out / "risques.parquet", incidence(d, risk))
    table(out / "amplitudes.parquet", amp)
    table(out / "statuts.parquet", labels(d))
    table(
        out / "precision.parquet",
        pd.concat(precision_rows, ignore_index=True) if precision_rows else pd.DataFrame(),
    )
    table(out / "branches.parquet", pd.concat(ablation_rows, ignore_index=True))
    save(out / "calibration.json", cal)
    save(out / "recherche.json", checks)
    table(out / "ecarts.parquet", drift)
    save(out / "performance.json", speeds)
    save(
        out / "coherence.json",
        {
            "year": year,
            "seed": seed,
            "closed": len(test),
            "v2_official": count_v2,
            "chronological_neighbors": len(all_peers),
            "predictions": len(signals),
            "methods": list(methods),
            "total_methods": len(methods),
            "cpu_reference": True,
            "device": device,
        },
    )
