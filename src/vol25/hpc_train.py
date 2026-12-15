"""Benchmark of independent tasks, DDP and temporal attention kernels.

The synthetic sample count is exactly divisible by the fixed global batch.
No feature, label or hyperparameter from any historical holdout enters this file.
"""

import argparse
import json
import os
import random
import resource
import time
from contextlib import nullcontext
from pathlib import Path
from statistics import median

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset


class Temporal(nn.Module):
    """A small causal attention block with a three-way prediction head."""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(8, 3 * 128)
        self.head = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 128), nn.LayerNorm(128))
        self.predict = nn.Linear(128, 3)

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, 4, 32).permute(2, 0, 3, 1, 4).unbind()
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.predict(self.head(y.transpose(1, 2).reshape(b, t, 128)).mean(1))


def checkpoint(path, model, optimizer, scheduler, scaler, *, step, metrics, config, trial=None):
    """Save on a completed optimizer update, without uncommitted gradients."""
    import tempfile

    state = {
        "weights": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler else None,
        "scaler": scaler.state_dict() if scaler else None,
        "step": step,
        "metrics": metrics,
        "config": config,
        "trial": trial,
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def restore(path, model, optimizer, scheduler, scaler, config):
    """Only use trusted local checkpoints, checking the exact experiment contract."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["config"] != config:
        raise ValueError("Checkpoint incompatible avec la configuration demandée")
    model.load_state_dict(state["weights"])
    optimizer.load_state_dict(state["optimizer"])
    for key, value in (("scheduler", scheduler), ("scaler", scaler)):
        if value is not None:
            value.load_state_dict(state[key])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
    return state["step"], state["metrics"], state["trial"]


def timed(cfg, data, device, mode, *, distributed=False, experiments=1):
    rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    gpu = device.type == "cuda"
    use_ddp = distributed and world > 1
    tf32 = mode == "tf32"
    torch.set_float32_matmul_precision("high" if tf32 else "highest")
    pin = mode in ("pinned", "workers")
    workers = int(mode == "workers")
    accum = 2 if mode == "accum" else 1
    precision = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(mode)
    sampler = DistributedSampler(data, world, rank, seed=cfg["seed"], shuffle=True)
    if len(data) % cfg["batch_size"] or cfg["batch_size"] % (accum * world):
        raise ValueError("Exemples ou lot non divisibles, refus de dupliquer des observations")
    batch = cfg["batch_size"] // accum // world
    loader = DataLoader(
        data,
        batch_size=batch,
        sampler=sampler,
        pin_memory=pin,
        num_workers=workers,
        multiprocessing_context="spawn" if workers else None,
        persistent_workers=bool(workers),
        prefetch_factor=2 if workers else None,
    )
    torch.manual_seed(cfg["seed"])
    base = Temporal().to(device)
    state = {n: v.detach().clone() for n, v in base.state_dict().items()}
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    if mode == "compile":
        model = torch.compile(base)
    elif use_ddp:
        model = nn.parallel.DistributedDataParallel(base, device_ids=[device.index])
    else:
        model = base
    times, waits = [], []
    elapsed_first = None
    metrics = None
    for iteration in range(cfg["repeats"] + 1):
        if dist.is_initialized():
            dist.barrier()
        if gpu:
            torch.cuda.synchronize()
        start = time.perf_counter()
        wait = 0.0
        for exp in range(experiments):
            sampler.set_epoch(
                exp + (dist.get_rank() * experiments if dist.is_initialized() and not distributed else 0)
            )
            base.load_state_dict(state)
            optim = torch.optim.SGD(model.parameters(), lr=0.005, momentum=0.5, fused=mode == "fused")
            optim.zero_grad(set_to_none=True)
            scaler = torch.amp.GradScaler("cuda", enabled=mode == "fp16", init_scale=1024.0)
            metrics = torch.zeros(3, dtype=torch.float64, device=device)
            prev = time.perf_counter()
            for i, (x, y) in enumerate(loader):
                wait += time.perf_counter() - prev
                x, y = x.to(device, non_blocking=pin), y.to(device, non_blocking=pin)
                update = (i + 1) % accum == 0
                sync = model.no_sync() if use_ddp and not update else nullcontext()
                backend = (
                    torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
                    if mode == "math"
                    else nullcontext()
                )
                with (
                    sync,
                    backend,
                    torch.autocast(device.type, enabled=bool(precision), dtype=precision),
                ):
                    logits = model(x)
                    loss = F.cross_entropy(logits.float(), y)
                    metrics[0] += loss.detach().double() * len(y)
                    metrics[1] += (logits.detach().argmax(1) == y).sum()
                    metrics[2] += len(y)
                    scaler.scale(loss / accum).backward()
                if update:
                    scaler.step(optim)
                    scaler.update()
                    optim.zero_grad(set_to_none=True)
                prev = time.perf_counter()
            if use_ddp:
                dist.all_reduce(metrics)
        if gpu:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if dist.is_initialized():
            durations = torch.tensor([elapsed, wait], device=device, dtype=torch.float64)
            dist.all_reduce(durations, op=dist.ReduceOp.MAX)
            elapsed, wait = durations.tolist()
        if iteration:
            times.append(elapsed)
            waits.append(wait)
        else:
            elapsed_first = elapsed
    loss_sum, correct, n = metrics.tolist()
    if n != len(data):
        raise AssertionError(f"Comptage distribué invalide {n}")
    with torch.no_grad():
        checksum = base(data.tensors[0][:8].to(device)).cpu().flatten().tolist()
    n_tasks = experiments * (dist.get_world_size() if dist.is_initialized() and not distributed else 1)
    row = {
        "mode": mode,
        "batch_size": cfg["batch_size"],
        "n": n,
        "tasks": n_tasks,
        "first_s": elapsed_first,
        "seconds": times,
        "median_s": median(times),
        "examples_s": len(data) * n_tasks / median(times),
        "data_wait_s": median(waits),
        "trials_h": 3600 * n_tasks / median(times),
        "loss": loss_sum / n,
        "accuracy": correct / n,
        "logits": checksum,
        "peak_vram_bytes": torch.cuda.max_memory_allocated() if gpu else 0,
        "rss_peak_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }
    if dist.is_initialized():
        mem = torch.tensor(
            [row["peak_vram_bytes"], row["rss_peak_bytes"]], dtype=torch.long, device=device
        )
        all_mem = [torch.empty_like(mem) for _ in range(dist.get_world_size())]
        dist.all_gather(all_mem, mem)
        row["memory_per_rank_bytes"] = [x.tolist() for x in all_mem]
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--mode", choices=["CPU", "GPU", "optim"], required=True)
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    rank, world = int(os.getenv("LOCAL_RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
    threads = cfg["omp_threads"]
    torch.set_num_threads(threads)
    if args.mode != "CPU":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
        if world > 1:
            dist.init_process_group("nccl", device_id=device)
    else:
        device = torch.device("cpu")
    torch.manual_seed(cfg["seed"])
    x = torch.randn(cfg["samples"], cfg["sequence_length"], 8)
    y = torch.randint(0, 3, (len(x),))
    data = TensorDataset(x, y)
    results = {}

    def save(key, row):
        if rank == 0:
            print(
                key,
                {k: row[k] for k in ("mode", "median_s", "examples_s", "loss") if k in row},
                flush=True,
            )
            results[key] = row
            tmp = args.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(results, indent=2))
            os.replace(tmp, args.output)

    try:
        if args.mode == "optim":
            for mode in [
                "fp32",
                "bf16",
                "fp16",
                "tf32",
                "accum",
                "pinned",
                "workers",
                "math",
                "fused",
                "compile",
            ]:
                try:
                    save(mode, timed(cfg, data, device, mode))
                except (RuntimeError, ValueError, OSError, ImportError) as e:
                    import traceback

                    traceback.print_exc()
                    save(mode, {"error": f"{type(e).__name__}: {str(e)[:700]}"})
        else:
            if args.mode == "GPU":
                save("independent", timed(cfg, data, device, "fp32", experiments=4 // world))
            save("single", timed(cfg, data, device, "fp32", distributed=world > 1))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
