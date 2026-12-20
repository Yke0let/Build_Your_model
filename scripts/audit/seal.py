"""Clôture vérifiable de l'audit local. Pas de lecture des données sources brutes."""

import csv
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vol25.audit.common import WEB, A, load, read
from vol25.core import atomic, save

DOC = Path("docs/audit_attribution")
CHECK = A / "checks"


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify():
    logs = read(A / "logs/tests.log")
    match = re.search(r"(\d+) passed", logs)
    assert match and "failed" not in logs and int(match.group(1)) >= 76
    qa = load(CHECK / "qa.json")
    assert {z["profile"] for z in qa} == {"bureau", "mobile"}
    for z in qa:
        assert not z["errors"] and not z["external"] and len(z["tests"]) >= 10
        assert (CHECK / z["trace"]).stat().st_size > 1000
    originals = load(A / "exports/browser/resultats.json")
    assert digest(Path("ATELIER_VOL25.html")) == originals["original"]
    assert len(originals["validation"]) == 322
    for mode in ["bureau", "mobile"]:
        assert not originals[mode]["erreurs"] and not originals[mode]["externes"]
        assert originals[mode]["mutation_futur"]
    for case in ["gain", "perte", "abstention", "lacune", "origine"]:
        z = load(CHECK / f"mutation-{case}.json")
        assert z["equal"] and z["before"] == z["after"] and len(z["after"]) == 9
    ui = load(A / "review/reader.json")
    assert not ui["changed"] and not ui["external"] and not ui["errors"]
    for path, sha in ui["source_sha256"].items():
        assert digest(Path(path)) == sha
    with (DOC / "MATRICE.csv").open() as f:
        matrix = list(csv.DictReader(f))
    for row in matrix:
        assert None not in row and all(row.values())
        for group in row["preuve"].split(", "):
            if group in {"ETAT.json", "LIVRAISON.sha256"}:
                continue
            assert list(A.glob(group)), group
    for file in [WEB / "RAPPORT.md", DOC / "REPRISE.md"]:
        for link in re.findall(r"\]\(([^)]+)\)", read(file)):
            if (file.parent / link).resolve() == (A / "ETAT.json").resolve():
                continue
            assert (file.parent / link.split("#")[0]).exists(), link
    assert len(load(CHECK / "archives.json")) == 1127
    assert digest(WEB / "verticale.html") == load(CHECK / "trace.json")["html"]
    return int(match.group(1)), len(matrix), qa, ui["chromium"]


def main():
    tests, rows, qa, chromium = verify()
    checkpoints = {}
    for lot in [
        "accounts",
        "triggers",
        "factors",
        "calibration",
        "review",
        "exports",
        "asset_runs",
        "link_runs",
    ]:
        items = sorted((A / lot / ".checkpoints").glob("*.json"))
        assert items, lot
        for item in items:
            meta = load(item)
            assert meta["outputs"]
            checkpoints[str(item)] = {"fin": meta["completed"], "secondes": meta["seconds"]}
    state = {
        "version": "V2.2",
        "statut": "recette réussie",
        "borne_exclusive_utc": 1735689600,
        "protocole_sha256": digest(DOC / "PROTOCOLE.md"),
        "archives_vérifiées": 1127,
        "entraînement": False,
        "ordres_réels": False,
        "calcul_gpu_nouveau": False,
        "rapport": str(WEB / "index.html"),
        "synthèse": str(WEB / "RAPPORT.md"),
        "matrice": str(DOC / "MATRICE.csv"),
        "exigences_groupées": rows,
        "tests": tests,
        "chromium": chromium,
        "recette": [
            {k: z[k] for k in ("profile", "viewport", "requests", "errors", "external")} for z in qa
        ],
        "reprise": "bash scripts/audit/run.sh",
        "étapes": checkpoints,
        "limites": [
            "années déjà connues",
            "prix provisoire",
            "pas de ticks S1",
            "intervalles individuels indisponibles",
            "écran mobile émulé",
        ],
    }
    save(A / "ETAT.json", state)
    roots = [DOC, Path("src/vol25/audit"), Path("scripts/audit"), Path("tests/audit"), WEB, A]

    def include(p):
        if p.is_relative_to(A):
            parts = p.relative_to(A).parts
            if parts[0] in {"tmp", "cache"} or p == A / "LIVRAISON.sha256":
                return False
            if p.suffix in {".log", ".lock", ".jsonl", ".tsv"} and p != A / "logs/tests.log":
                return False
        return "__pycache__" not in p.parts and p.is_file()

    files = sorted({p for root in roots for p in root.rglob("*") if include(p)})
    # Vérifier au passage les empreintes des livrables déjà scellés par les étapes.
    sealed = {}
    for marker in checkpoints:
        sealed.update({k: v for k, v in load(marker)["outputs"].items() if v != "dir"})

    def line(p):
        sha = digest(p)
        if str(p) in sealed:
            assert sha == sealed[str(p)], p
        return sha + "  " + str(p) + "\n"

    with ThreadPoolExecutor(min(6, len(os.sched_getaffinity(0)))) as pool:
        payload = "".join(pool.map(line, files))
    assert set(sealed).issubset(map(str, files)), set(sealed) - set(map(str, files))
    atomic(A / "LIVRAISON.sha256", lambda p: p.write_text(payload))
    print(
        json.dumps(
            {
                "fichiers": len(files),
                "octets": sum(p.stat().st_size for p in files),
                "tests": tests,
                "exigences": rows,
                "étapes": len(checkpoints),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
