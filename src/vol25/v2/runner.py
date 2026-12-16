"""Reprise vérifiée des étapes de la campagne V2, pour un seul auteur à la fois."""

import fcntl
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from vol25.hpc import atomic_json, budget, devices_for

ROOT = Path(__file__).resolve().parents[3]


def _now():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _path(path):
    p = Path(path).resolve()
    if not p.is_relative_to(ROOT) or ".git" in p.relative_to(ROOT).parts:
        raise ValueError(f"Chemin non admissible {path}")
    return p


def _canonical(params):
    return json.loads(json.dumps(params, allow_nan=False, sort_keys=True, default=os.fspath))


def _hash(p):
    stat = p.stat()
    with p.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if stat.st_mtime_ns != p.stat().st_mtime_ns:
        raise RuntimeError(f"Fichier modifié pendant la lecture {p}")
    return digest


def manifest(paths):
    """Une entrée par fichier, y compris la structure des répertoires vides."""
    records = {}
    for path in paths:
        p = _path(path)
        if p.is_file():
            records[str(p.relative_to(ROOT))] = _hash(p)
            continue
        if not p.is_dir():
            raise FileNotFoundError(p)
        if p == ROOT:
            raise ValueError("Déclarer seulement les sous-répertoires nécessaires")
        records[str(p.relative_to(ROOT)) + "/"] = "dir"
        for member in sorted(p.rglob("*")):
            if member.is_symlink():
                raise ValueError(f"Lien non accepté dans un manifeste {member}")
            if member.is_file() and "__pycache__" not in member.parts:
                records[str(member.relative_to(ROOT))] = _hash(member)
    return records


def probe(out):
    """Mesure l'allocation visible, sans lancement d'entraînement, en respectant le masque."""
    import torch

    directory = _path(out)
    directory.mkdir(parents=True, exist_ok=True)
    devices = devices_for()
    cards = []
    for i, identifier in enumerate(devices):
        prop = torch.cuda.get_device_properties(i)
        cards.append(
            {
                "id": identifier,
                "name": prop.name,
                "bytes": prop.total_memory,
                "compute": [prop.major, prop.minor],
            }
        )
    fields = ("SLURM_JOB_ID", "SLURM_CPUS_PER_TASK", "SLURM_GPUS_ON_NODE", "CUDA_VISIBLE_DEVICES")
    info = {
        "time": _now(),
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "allocation": budget(),
        "gpu": cards,
        "disk_free_bytes": shutil.disk_usage(directory).free,
        "sbatch": shutil.which("sbatch"),
        "environment": {k: os.environ.get(k) for k in fields},
    }
    atomic_json(directory / "probe.json", info)
    return info


class Campaign:
    """Le verrou OS protège les auteurs. Un marqueur valide les sorties après le dernier calcul."""

    def __init__(self, out):
        self.out = _path(out)
        self.checkpoints = self.out / ".checkpoints"
        self.session = uuid.uuid4().hex
        self._lock = None

    def _log(self, event, **fields):
        row = {
            "time": _now(),
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "session": self.session,
            "event": event,
            **fields,
        }
        with (self.out / "journal.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def __enter__(self):
        if self._lock is not None:
            raise RuntimeError("Session déjà ouverte")
        self.checkpoints.mkdir(parents=True, exist_ok=True)
        lock = (self.checkpoints / "active.lock").open("a+b")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._log("open", argv=sys.argv)
        except BlockingIOError as exc:
            lock.close()
            raise RuntimeError(f"Campagne déjà active sous {self.out}") from exc
        except BaseException:
            lock.close()
            raise
        self._lock = lock
        return self

    def __exit__(self, kind, exc, tb):
        try:
            self._log("close", success=kind is None)
        finally:
            self._lock.close()
            self._lock = None

    def stage(self, name, fn, inputs=(), outputs=(), params=None):
        if self._lock is None:
            raise RuntimeError("Campagne hors contexte")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise ValueError("Nom d’étape incorrect")
        inputs = tuple(inputs)
        outputs = tuple(outputs)
        if not outputs:
            raise ValueError("Indiquer les sorties à vérifier")
        key = {"inputs": manifest(inputs), "params": _canonical(params), "version": 1}
        marker = self.checkpoints / (name + ".json")
        if marker.exists():
            try:
                previous = json.loads(marker.read_text())
                if previous.get("key") == key and previous.get("outputs") == manifest(outputs):
                    self._log("cached", stage=name)
                    return
            except (FileNotFoundError, json.JSONDecodeError):
                self._log("damaged", stage=name)
            marker.unlink()
            self._log("invalidated", stage=name)
        start = time.monotonic()
        self._log("start", stage=name)
        try:
            fn()
            changes = manifest(outputs)
            if not any(v != "dir" for v in changes.values()):
                raise RuntimeError("L’étape n’a produit aucun fichier")
            if manifest(inputs) != key["inputs"]:
                raise RuntimeError(f"Entrées modifiées pendant l'étape {name}")
            record = {
                "key": key,
                "outputs": changes,
                "completed": _now(),
                "seconds": time.monotonic() - start,
                "session": self.session,
            }
            atomic_json(marker, record)
        except BaseException as exc:
            self._log(
                "interrupted", stage=name, error=repr(exc)[:4096], seconds=time.monotonic() - start
            )
            raise
        self._log("completed", stage=name, seconds=record["seconds"])
