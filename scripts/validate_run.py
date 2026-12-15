"""Vérification indépendante hors ligne d'une campagne vol25 v1, sans chargement de poids."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import median

# Inventaire de référence indépendant du registre d'entraînement.
SEQUENCES = ["cnn", "tcn", "lstm", "gru", "transformer", "patchtst", "tft", "mamba"]
FUSION = ["concat", "weighted", "branches", "cross"]
UNITS = ["M1", "M5", "M15", "H1", "H4"]
DISCOVERY = [
    "siamese",
    "triplet",
    "ts2vec",
    "ae",
    "vae",
    "knn",
    "kmeans",
    "hdbscan",
    "gmm",
    "resnet",
    "efficientnet",
    "vit",
    "convlstm",
    "yolo",
    "bert",
    "gpt",
    "llama",
    "gnn",
    "gan",
]
EXTRA = [
    "frequency",
    "logit",
    "forest",
    "xgboost",
    "lightgbm",
    "gan_real_only",
    "vote",
    "mean",
    "weighted_mean",
    "stacking",
    "entry_confirmation",
    "entry_pullback",
    "entry_invalidation",
    "entry_abstain",
    "upper_bound",
    "ratio_10",
    "delayed",
    "rule_body",
    "rule_wick",
    "rule_engulfing",
    "rule_tweezers",
    "rule_double_w_m",
    "rule_rejection",
    "rule_compression",
    "rule_breakout",
    "rule_momentum",
    "rule_mean_reversion",
    "rl_same_signal_rule",
    "rl_bc",
    "rl_bc_oracle_train_only",
    "rl_dqn",
    "rl_ppo",
    "rl_ppo_cont",
    "rl_sac",
    "rl_airl",
]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_hashes(folder, checksums):
    for name, expected in checksums.items():
        path = folder / name
        require(path.is_file() and digest(path) == expected, f"Fichier absent ou altéré {path}")


def exact(actual, expected, kind):
    counts = Counter(actual)
    missing = expected - counts.keys()
    extra = counts.keys() - expected
    duplicates = [key for key, n in counts.items() if n != 1]
    require(
        not (missing or extra or duplicates),
        f"{kind} incomplet ou dupliqué, absents {sorted(missing)[:3]}, inattendus {sorted(extra)[:3]}, doublons {duplicates[:3]}",
    )


def coverage(profile, protocol, trials, results, costs):
    names = SEQUENCES + FUSION + DISCOVERY
    dates = ["2022-07-01"]
    if profile == "research":
        names.extend(f"{name}_no_{unit}" for name, unit in itertools.product(FUSION, UNITS))
        dates = [protocol["validation"], protocol["selection"]]
    else:
        require(profile == "smoke", "Profil inconnu")
    seeds = protocol[profile]["seeds"]
    exact(
        ((Path(t["base"]).name, t["seed"], t["name"]) for t in trials),
        set(itertools.product(dates, seeds, names)),
        "Essais",
    )
    combinations = set(itertools.product(dates, seeds, names + EXTRA))

    def key(row):
        return row["fold"], int(row["seed"]), row["name"]

    exact(map(key, results), combinations, "Scénarios")
    exact(
        ((*key(row), float(row["cost"])) for row in costs),
        {(*k, c) for k in combinations for c in protocol["cost_atr"]},
        "Coûts",
    )


def scheduler(trials, events, hardware):
    """Une reprise peut répéter une tâche. Seule sa dernière fin validée est retenue."""
    running = {}
    interrupted = 0
    last = {}
    counts = Counter()
    for record in events:
        i, status = record["job"], record["status"]
        require(0 <= i < len(trials), f"Index de tâche invalide {i}")
        key = (i, record["key"])
        counts[status] += 1
        if status == "started":
            interrupted += key in running
            running[key] = record
        elif status == "cached":
            require(i in last and last[i]["key"] == record["key"], f"Cache sans origine {i}")
        elif status in ("completed", "failed"):
            require(key in running, f"Fin sans démarrage {i}")
            start = running.pop(key)
            if status == "completed":
                require(
                    start["card"] == record["card"] and start["time"] <= record["time"],
                    f"Affectation incohérente {i}",
                )
                last[i] = record
        else:
            raise ValueError(f"État inconnu {status}")
    exact(last.keys(), set(range(len(trials))), "Journal")
    devices = {}
    for i, t in enumerate(trials):
        event = last[i]
        card = event["card"]
        require(
            (card in hardware and t["device"] == "cuda:0") if card else t["device"] == "cpu",
            f"Carte inconnue {card}",
        )
        require(0 < t["elapsed"] <= event["seconds"] + 0.01, f"Durée incohérente {i}")
        require(0 <= t["vram"] <= hardware.get(card, {}).get("total_bytes", 0), f"Pic impossible {i}")
        device = devices.setdefault(
            card or "cpu",
            {"index": hardware.get(card, {}).get("index"), "tasks": 0, "peak_tensor_mib": 0},
        )
        device["tasks"] += 1
        device["peak_tensor_mib"] = max(device["peak_tensor_mib"], t["vram"] / 2**20)
    return {
        "events": dict(counts),
        "starts_without_end": interrupted + len(running),
        "final_assignments": devices,
    }


def annual_variants():
    """Liste prescrite hors des résultats pour détecter une substitution."""
    scales = "M1+M2+M3+M4+M5+M6+M10+M12+M15+M20+M30+H1+H2+H3+H4+H6+H8+H12+D1+W1+MN"
    main = "+".join(UNITS)
    combinations = {scales, main, "H1+H4", "M1+M5+M15", *scales.split("+")}
    combinations.update("+".join(k for k in UNITS if k != excluded) for excluded in UNITS)
    variants = {("long/366", "annual", setting, "atr", "False") for setting in combinations}
    variants.update(
        ("long/366", "annual", main, level, "False")
        for level in ("atr_0.8", "atr_1.2", "relative_0.002", "q60")
    )
    variants.add(("long/366", "annual", main, "atr", "True"))
    variants.update(("long/30", mode, main, "atr", "False") for mode in ("expanding", "resume"))
    variants.update(
        (duration, "rolling", main, "atr", "False") for duration in ("10/3", "30/5", "45/5", "45/30")
    )
    return variants


def annual(out, protocol):
    long = Path("artifacts/long")
    annual_rows = rows(out / "long_results.csv")
    paired = rows(out / "long_paired.csv")
    summary = read(out / "long_summary.json")
    ids = {r["id"] for r in annual_rows}
    n = 41 * len(protocol["research"]["seeds"])
    require(len(ids) == summary["profiles"] == n, "Nombre d'essais longs incorrect")
    expected = set(itertools.product(ids, ["2023", "2024"]))
    exact(((r["id"], r["period"]) for r in annual_rows), expected, "Bilans annuels")
    exact(((r["id"], r["year"]) for r in paired), expected, "Appariements")
    variants = annual_variants()
    exact(
        (
            (
                r["period"],
                int(r["seed"]),
                (r["profile"], r["mode"], r["scales"], r["threshold"], r["partial"]),
            )
            for r in annual_rows
        ),
        set(itertools.product(["2023", "2024"], protocol["research"]["seeds"], variants)),
        "Variantes annuelles",
    )
    require(sum(int(r["n_folds"]) for r in annual_rows) == summary["folds"], "Nombre de plis incorrect")
    for k in ids:
        require(re.fullmatch("[0-9a-f]{20}", k), "Identifiant long non conforme")
        data = read(long / "jobs" / f"{k}.json")
        paths = [f"predictions/{k}.parquet", f"trades/{k}.parquet", f"models/{k}.json"]
        check_hashes(long, dict(zip(paths, data["sha256"], strict=True)))
        model = read(long / paths[2])
        require(
            len(model["folds"]) == sum(int(row["n_folds"]) for row in annual_rows if row["id"] == k),
            f"Plis absents {k}",
        )
        require(
            model["inputs"] == summary["inputs"] and model["version"] == summary["version"],
            f"Origine longue incohérente {k}",
        )
        require(
            all(
                f["max_label_end"] < f["cutoff"] < f["start"] < f["stop"] <= 1735689600
                for f in model["folds"]
            ),
            f"Frontière non respectée {k}",
        )
    return {
        "profiles": n,
        "year_rows": len(annual_rows),
        "files_checked": 3 * n,
        "folds": summary["folds"],
    }


def check_benchmark(data):
    result = {}
    for count, modes in data["gpu"].items():
        result[count] = {}
        for mode, row in modes.items():
            reference = data["gpu"]["1"][mode]
            current = median(row["seconds"])
            speed = median(reference["seconds"]) / current
            require(
                math.isclose(current, row["median_s"]) and math.isclose(speed, row["speedup_vs_gpu1"]),
                "Accélération incohérente",
            )
            require(
                math.isclose(row["examples_s"] * current, reference["n"] * reference["tasks"]),
                "Charge incohérente",
            )
            result[count][mode] = speed
    return result


def validate(run_id):
    require(re.fullmatch("[A-Za-z0-9][A-Za-z0-9._-]{0,70}", run_id), "Identifiant invalide")
    out = Path("artifacts") / run_id
    report = Path("reports") / run_id
    info = read(out / "state.json")
    frozen = read(out / "frozen.json")
    protocol = read(Path("configs/protocole.json"))
    require(
        info["run_id"] == frozen["run_id"] == run_id and info["status"] == "terminé",
        "Campagne absente ou inachevée",
    )
    require(frozen["eligible"] is False and frozen["consumed"] is False, "Période réservée")
    require(frozen["signature"] == info["signature"], "Signature du gel incohérente")
    version = hashlib.sha256(json.dumps(info["signature"], sort_keys=True).encode()).hexdigest()[:16]
    require(version == info["version"], "Version incohérente")
    check_hashes(Path("."), info["signature"])
    outputs = {k: v for stage in info["stages"].values() for k, v in stage["outputs"].items()}
    require(frozen["files"].items() <= outputs.items(), "Désaccord entre le gel et les étapes")
    check_hashes(out, outputs)
    trials = read(out / "all.json")
    results = rows(out / "results.csv")
    costs = rows(out / "costs.csv")
    coverage(info["profile"], protocol, trials, results, costs)
    for t in trials:
        require(
            t["epochs"] == protocol[info["profile"]]["epochs"]
            and 0 < t["batch_size"] <= protocol[info["profile"]]["batch_size"],
            "Budget d'apprentissage incohérent",
        )
        base = Path(t["base"])
        directory = base / str(t["seed"]) / t["name"]
        require(
            base.parent == out and str(directory) == t["dest"] and read(directory / "task.json") == t,
            "Tâche incohérente",
        )
        require(
            frozen["files"][str(directory.relative_to(out) / "proba.npy")] == t["sha"],
            f"Prévision altérée {directory}",
        )
        require(
            str(directory.relative_to(out) / "weights.pt") in frozen["files"],
            f"Poids absents {directory}",
        )
    for base in {Path(t["base"]) for t in trials}:
        for name, checksum in read(base / "hashes.json")["files"].items():
            require(outputs[str(base.relative_to(out) / name)] == checksum, f"Pli altéré {base}")
    provenance = read(report / "provenance.json")
    check_hashes(Path("."), provenance["external"])
    require(
        provenance["frozen"] == digest(out / "frozen.json")
        and provenance["report"] == digest(Path("src/vol25/report.py")),
        "Rapport périmé",
    )
    for file in ("results.csv", "costs.csv"):
        require(digest(report / file) == outputs[file], f"Copie de rapport incohérente {file}")
    hardware = (
        {row["uuid"]: row for row in read(Path("artifacts/hpc/doctor.json"))["gpu"]}
        if any(t["device"] != "cpu" for t in trials)
        else {}
    )
    events = [
        json.loads(line) for line in (out / "scheduler/all/journal.jsonl").read_text().splitlines()
    ]
    elapsed = info["stages"]["networks"]["finished"] - info["stages"]["controls"]["finished"]
    require(math.isfinite(elapsed) and elapsed > 0, "Durée réseau invalide")
    output = {
        "run": run_id,
        "source_files": len(info["signature"]),
        "stage_outputs": len(outputs),
        "frozen_files": len(frozen["files"]),
        "tasks": len(trials),
        "scenarios": len(results),
        "costs": len(costs),
        "network_wall_s": elapsed,
        "unique_trials_h": len(trials) * 3600 / elapsed,
        "scheduler": scheduler(trials, events, hardware),
    }
    if info["profile"] == "research":
        output["annual"] = annual(out, protocol)
    if "artifacts/hpc/benchmark.json" in provenance["external"]:
        output["benchmark_speedups"] = check_benchmark(read(Path("artifacts/hpc/benchmark.json")))
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-id", required=True)
    try:
        result = validate(cli.parse_args().run_id)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        print(f"Vérification refusée — {exc}", file=sys.stderr)
        sys.exit(1)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
