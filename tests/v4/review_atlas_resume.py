"""Revue CLI, reprise CPU/GPU et intégrité des jalons V4 sans ajustement historique."""

import fcntl
import json
import multiprocessing as mp
import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from vol25.core import sha
from vol25.v2.runner import Campaign
from vol25.v4.paths import PROFILE, A

ROOT = A / "main/deep"


def read(path):
    return json.loads(path.read_text())


def check_cli(temp):
    from vol25.v4 import __main__ as cli

    command = ["scripts/v4/run.sh"]
    status = json.loads(subprocess.check_output(command + ["status"]))
    assert status["validated"] and status["pilot_present"]
    for run in ["main", "wide"]:
        assert len(status[run]["ready"]) == 8
    denied = subprocess.run(command + ["resume"], check=False, capture_output=True, text=True)
    assert denied.returncode == 2 and "Profil explicite" in denied.stderr
    # Simulation d'un autre auteur, entièrement confinée à un répertoire éphémère.
    with (
        patch.object(cli, "A", temp),
        patch.object(cli, "run_phase") as start,
        Campaign(temp / "occupied"),
        patch.object(sys, "argv", ["vol25.v4", "resume", "--profile", PROFILE]),
    ):
        try:
            cli.main()
        except SystemExit as exc:
            assert "Verrou actif" in str(exc)
        else:
            raise AssertionError("Une campagne identique aurait été lancée")
        start.assert_not_called()
    proof = read(A / "pilot/restart.json")
    assert proof["exit"] == 75 and proof["identical"] and proof["cache"] and proof["lots"] == 3
    return {"checked_profile": True, "duplicate_rejected": True, "pilot_interrupt_exit": 75}


def check_cache():
    import torch

    dirs = [ROOT / "state", *(p for p in (ROOT / "state").iterdir() if (p / "epoch.pt").is_file())]
    for run in ["main", "wide"]:
        dirs += [A / run / "simple", *(A / run / f"classic/{k}" for k in [5, 10, 20, 50, 100, 200])]
    records = {}
    stages = epochs = 0
    owners = set()
    for folder in dirs:
        events = [json.loads(line) for line in (folder / "journal.jsonl").read_text().splitlines()]
        for path in (folder / ".checkpoints").glob("*.json"):
            stage = path.stem
            m = read(path)
            done = [
                e
                for e in events
                if e.get("stage") == stage and e["event"] == "completed" and e["session"] == m["session"]
            ]
            assert done, stage
            assert any(
                e["event"] == "cached" and e.get("stage") == stage and e["time"] >= done[-1]["time"]
                for e in events
            ), (folder, stage)
            if stage == "train":
                owners.add(done[-1]["pid"])
            for group in [m["key"]["inputs"], m["outputs"]]:
                for file, h in group.items():
                    assert Path(file).resolve().is_relative_to(Path.cwd())
                    if h == "dir":
                        assert Path(file).is_dir()
                        continue
                    assert records.setdefault(file, h) == h, file
            stages += 1
        if (folder / "epoch.pt").is_file():
            params = read(ROOT / "models" / folder.name / "training.json")
            state = torch.load(folder / "epoch.pt", map_location="cpu", weights_only=True)
            weights = torch.load(
                ROOT / "models" / folder.name / "weights.pt", map_location="cpu", weights_only=True
            )
            assert params["loss"] == state["history"] and params["token"] == state["token"]
            assert state["optimizer"]["state"] and state["cpu_rng"].numel() and state["gpu_rng"].numel()
            assert all(torch.equal(w, state["model"][k]) for k, w in weights.items())
            epochs += len(state["history"])
    assert epochs == 144 and len(owners) == 4
    for file, h in records.items():
        assert sha(file) == h, file
    return {
        "cached_stages": stages,
        "hashes": len(records),
        "epochs": epochs,
        "worker_pids": len(owners),
    }


def artificial(destination, device, abort):
    from vol25.v4 import deep_net as deep

    deep.deterministic(device)
    rng = np.random.default_rng(8000)
    x = rng.normal(size=(36, 20, 21, 5)).astype(np.float32)
    x[..., 4] = 1
    p = np.zeros((36, 21, 6), np.float32)
    checkpoint = destination / "epoch.pt"
    write = deep.atomic

    def fail_after_write(path, fn):
        write(path, fn)
        if path == checkpoint and abort:
            os._exit(75)

    with patch.object(deep, "atomic", side_effect=fail_after_write):
        deep.fit(
            "ts2vec",
            137,
            {"x": x, "partial": p},
            device,
            destination,
            checkpoint,
            "independent",
            epochs=2,
        )


def simulate(temp, device):
    import torch

    first = temp / "continue"
    direct = temp / "direct"
    proc = mp.get_context("spawn").Process(target=artificial, args=(first, device, True))
    proc.start()
    proc.join(180)
    assert proc.exitcode == 75, proc.exitcode
    one = torch.load(first / "epoch.pt", map_location="cpu", weights_only=True)
    assert len(one["history"]) == 1 and not (first / "weights.pt").exists()
    artificial(first, device, False)
    artificial(direct, device, False)

    def load(folder):
        return torch.load(folder / "epoch.pt", map_location="cpu", weights_only=True)

    a, b = load(first), load(direct)
    assert len(a["history"]) == 2 and a["history"] == b["history"]
    assert all(torch.equal(v, b["model"][k]) for k, v in a["model"].items())
    assert torch.equal(a["cpu_rng"], b["cpu_rng"])
    if device.startswith("cuda"):
        assert torch.equal(a["gpu_rng"], b["gpu_rng"])
    return {
        "exit": proc.exitcode,
        "epochs": len(a["history"]),
        "weights": len(a["model"]),
        "identical": True,
    }


if __name__ == "__main__":
    from vol25 import hpc

    with tempfile.TemporaryDirectory(dir=A / "tmp") as folder:
        tmp = Path(folder)
        print(check_cli(tmp), flush=True)
        print(check_cache(), flush=True)
        print("CPU", simulate(tmp / "cpu", "cpu"), flush=True)
        cards = hpc.devices_for()
        if cards:
            lock = ROOT / "resources/locks" / f"{socket.gethostname()}-{cards[0]}.lock"
            with lock.open("rb") as fd:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                print("GPU", simulate(tmp / "gpu", "cuda:0"), flush=True)
        else:
            print("Pas de GPU alloué pour la simulation")
