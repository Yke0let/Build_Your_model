"""Independent allocation and recovery checks. No GPU or external account."""

import json
import os
from pathlib import Path

import pytest

from vol25 import hpc


def _job(job, device):
    if job.get("oom") and job["batch_size"] > 4:
        raise MemoryError("out of memory")
    if job.get("crash"):
        crashed = Path(job["crash"])
        if not crashed.exists():
            crashed.touch()
            os._exit(13)
    return job, device, os.getenv("CUDA_VISIBLE_DEVICES")


def test_profil_et_empreinte(monkeypatch):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "1")
    assert hpc.budget(4)["workers"] == 1
    assert hpc.cache_key({"b": 1, "a": 2}) == hpc.cache_key({"a": 2, "b": 1})
    assert hpc.cache_key({"fold": 1}) != hpc.cache_key({"fold": 2})
    monkeypatch.setattr(hpc, "_visible", lambda: ["GPU-2", "GPU-3"])
    assert hpc.devices_for("auto") == ["GPU-2", "GPU-3"]
    assert hpc.devices_for("cpu") == []
    assert hpc.devices_for("single") == ["GPU-2"]
    with pytest.raises(ValueError):
        hpc.devices_for("4")


def test_verrou(monkeypatch, tmp_path):
    monkeypatch.setattr(hpc, "ROOT", tmp_path)
    with hpc.reserve(["GPU-X"]), pytest.raises(RuntimeError), hpc.reserve(["GPU-A", "GPU-X"]):
        pytest.fail("verrou réentrant")
    with hpc.reserve(["GPU-A", "GPU-X"]):
        pass


def test_spawn_order_and_cache(tmp_path):
    jobs = [{"i": i} for i in range(6)]
    assert hpc.parallel_map(abs, [-2, -4, 3], workers=2) == [2, 4, 3]
    result = hpc.dispatch(_job, jobs, devices="cpu", workers=2, run_dir=tmp_path)
    assert result == [(j, "cpu", "") for j in jobs]
    path = next(tmp_path.glob("*.result"))
    path.write_bytes(b"broken")
    assert hpc.dispatch(_job, jobs, devices="cpu", workers=2, run_dir=tmp_path) == result
    logs = [json.loads(line) for line in (tmp_path / "journal.jsonl").read_text().splitlines()]
    assert sum(m["status"] == "cached" for m in logs) == len(jobs) - 1


def test_worker_interruption_and_memory(tmp_path):
    jobs = [{"crash": str(tmp_path / "interrupted")}, {"oom": True, "batch_size": 8}]
    results = hpc.dispatch(_job, jobs, devices="cpu", workers=1, run_dir=tmp_path)
    assert results[0][0] == jobs[0]
    assert results[1][0]["batch_size"] == 4
    assert results[1][0]["accumulation"] == 2
    log = (tmp_path / "journal.jsonl").read_text()
    assert log.count('"failed"') == 2


def test_real_training_resume(tmp_path):
    import random

    import numpy as np
    import torch

    from vol25.hpc_train import checkpoint, restore

    def make():
        net = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Dropout(0.2), torch.nn.Linear(8, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.02)
        scheduler = torch.optim.lr_scheduler.StepLR(opt, 1)
        return net, opt, scheduler, torch.amp.GradScaler("cuda", enabled=False)

    def epoch(objects):
        net, opt, scheduler, _ = objects
        opt.zero_grad()
        z = torch.randn(4, 4) * np.random.random() + random.random()
        loss = net(z).square().sum()
        loss.backward()
        opt.step()
        scheduler.step()
        return loss.item()

    objects = make()
    metrics = [epoch(objects)]
    path = tmp_path / "model.pt"
    checkpoint(path, *objects, step=1, metrics=metrics, config={"fold": 3}, trial=17)
    expected = epoch(objects)
    del objects
    resumed = make()
    with pytest.raises(ValueError):
        restore(path, *resumed, {"fold": 2})
    assert restore(path, *resumed, {"fold": 3}) == (1, metrics, 17)
    assert epoch(resumed) == expected
