"""Local allocation, process scheduling and measured compute profiles.

Always launch dispatch and parallel_map from a guarded entry point. Jobs must
reference immutable data by path and include the fold and source fingerprint.
"""

from __future__ import annotations

import collections
import concurrent.futures
import contextlib
import hashlib
import inspect
import json
import multiprocessing as mp
import os
import pickle
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from statistics import median

import psutil

ROOT = Path("artifacts/hpc")
CONFIG = Path("configs/hpc.json")
GIB = 1 << 30


def _config():
    return json.loads(CONFIG.read_text())


def cache_key(*parts) -> str:
    encoded = json.dumps(
        parts, sort_keys=True, separators=(",", ":"), allow_nan=False, default=lambda x: os.fspath(x)
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def _write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(payload)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def atomic_json(path, data):
    _write(path, (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())


def _run(*cmd):
    try:
        return subprocess.check_output(cmd, stderr=subprocess.STDOUT, timeout=12, text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _cgroup_paths():
    source = Path("/proc/self/cgroup")
    if not source.exists():
        return
    for line in source.read_text().splitlines():
        _, controllers, path = line.split(":", 2)
        root = Path("/sys/fs/cgroup") / controllers
        current = root / path.strip("/")
        if ".." in current.parts:
            current = root
        while current.is_relative_to(root):
            yield current
            current = current.parent


def _read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def budget(workers=4):
    """Cgroup v1/v2 ancestor minima, Slurm, affinity and project maxima."""
    cfg = _config()
    affinity = (
        sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else list(range(os.cpu_count() or 1))
    )
    cpus = len(affinity)
    ram = psutil.virtual_memory()
    available = ram.available
    quotas = {}
    for path in _cgroup_paths():
        q = _read(path / "cpu.max").split()
        if not q:
            q = [_read(path / "cpu.cfs_quota_us"), _read(path / "cpu.cfs_period_us")]
        if len(q) == 2 and q[0].isdigit() and int(q[1]) > 0:
            quotas[str(path) + "/cpu"] = int(q[0]) / int(q[1])
            cpus = min(cpus, max(1, int(quotas[str(path) + "/cpu"])))
        cap = _read(path / "memory.max") or _read(path / "memory.limit_in_bytes")
        used = _read(path / "memory.current") or _read(path / "memory.usage_in_bytes")
        if cap.isdigit() and int(cap) < (1 << 60):
            quotas[str(path) + "/memory"] = int(cap)
            available = min(available, max(0, int(cap) - int(used or 0)))
    if "SLURM_CPUS_PER_TASK" in os.environ:
        cpus = min(cpus, int(os.environ["SLURM_CPUS_PER_TASK"]))
    for key, scale in [("SLURM_MEM_PER_NODE", 1), ("SLURM_MEM_PER_CPU", cpus)]:
        limit = os.getenv(key, "")
        if limit.isdigit() and int(limit):
            available = min(available, int(limit) * scale * 2**20)
    usable = min(cfg["cpu_cap"], cpus)
    ram_budget = min(available, cfg["ram_cap_gib"] * GIB)
    count = min(int(workers), usable, max(1, ram_budget // (cfg["worker_gib"] * GIB)))
    if count < 1:
        raise ValueError("Nombre de processus invalide")
    return {
        "affinity": affinity,
        "cpus": cpus,
        "logical": psutil.cpu_count(),
        "physical": psutil.cpu_count(False),
        "quotas": quotas,
        "ram_bytes": ram.total,
        "available_bytes": available,
        "ram_budget_bytes": ram_budget,
        "workers": count,
        "threads": min(cfg["omp_threads"], max(1, usable // count)),
        "loader_workers": max(0, min(1, usable // count - cfg["omp_threads"])),
    }


def _env(count):
    n = str(budget(count)["threads"])
    env = {
        k: n
        for k in [
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "POLARS_MAX_THREADS",
            "NUMBA_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "BLIS_NUM_THREADS",
        ]
    }
    return {
        **env,
        "VOL25_WORKER": "1",
        "TORCHINDUCTOR_COMPILE_THREADS": str(_config()["compile_threads"]),
    }


@contextlib.contextmanager
def _settings(changes):
    previous = {k: os.environ.get(k) for k in changes}
    try:
        os.environ.update(changes)
        yield
    finally:
        for k, v in previous.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _visible():
    import torch

    n = torch.cuda.device_count()
    count = os.getenv("SLURM_GPUS_ON_NODE", "")
    if count.isdigit():
        n = min(n, int(count))
    env = os.getenv("CUDA_VISIBLE_DEVICES")
    if "SLURM_JOB_ID" in os.environ and env is None:
        ids = os.getenv("SLURM_STEP_GPUS") or os.getenv("SLURM_JOB_GPUS")
        if not ids:
            return []
        return ids.split(",")[:n]
    # CUDA ordinals need not be the same as the nvidia-smi indices.
    return [f"GPU-{torch.cuda.get_device_properties(i).uuid}" for i in range(n)]


def devices_for(devices="auto"):
    if devices == "cpu":
        return []
    allowed = _visible()
    if devices == "auto":
        return allowed
    if devices in ("single", "cuda", "gpu"):
        n = 1
    elif devices in ("l40s", "4xl40s"):
        import torch

        if not all("L40S" in torch.cuda.get_device_name(i) for i in range(min(4, len(allowed)))):
            raise RuntimeError("Le profil L40S n'est pas applicable")
        n = 4
    else:
        n = int(devices)
    if not 1 <= n <= len(allowed):
        raise ValueError(f"Allocation insuffisante pour {n} GPU")
    return allowed[:n]


@contextlib.contextmanager
def _lock(path):
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Ressource déjà réservée {path}") from exc
        yield


@contextlib.contextmanager
def reserve(cards):
    """Reserve a whole group before opening any CUDA training context."""
    with contextlib.ExitStack() as stack:
        for card in sorted(set(cards)):
            stack.enter_context(_lock(ROOT / "locks" / f"{socket.gethostname()}-{card}.lock"))
        yield


def doctor():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    host = dict(
        os=platform.platform(),
        python=sys.version,
        torch=str(torch.__version__),
        runtime=torch.version.cuda,
        nccl=torch.distributed.is_nccl_available(),
        slurm={
            k: os.getenv(k)
            for k in (
                "SLURM_JOB_ID",
                "SLURM_STEP_GPUS",
                "SLURM_CPUS_PER_TASK",
                "CUDA_VISIBLE_DEVICES",
                "PBS_JOBID",
            )
        },
        **budget(),
        disk_free_bytes=shutil.disk_usage(ROOT).free,
        shm_free_bytes=shutil.disk_usage("/dev/shm").free if Path("/dev/shm").exists() else None,
        topology=_run("nvidia-smi", "topo", "-m"),
        driver_inventory=_run(
            "nvidia-smi", "--query-gpu=uuid,name,driver_version,memory.total,memory.free", "--format=csv"
        ),
        model=_run("lscpu"),
        gpu=[],
    )
    if host["nccl"] and torch.cuda.is_available():
        host["nccl_version"] = torch.cuda.nccl.version()
    size = 16 * 1024**2
    data = os.urandom(size)
    with tempfile.TemporaryFile(dir=ROOT) as f:
        start = time.perf_counter()
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
        host["write_mib_s"] = 16 / (time.perf_counter() - start)
        f.seek(0)
        start = time.perf_counter()
        if f.read() != data:
            raise OSError("Erreur de lecture")
        host["cached_read_mib_s"] = 16 / (time.perf_counter() - start)
    cards = devices_for()
    with reserve(cards):
        for idx, uuid in enumerate(cards):
            with torch.cuda.device(idx):
                p = torch.cuda.get_device_properties(idx)
                x = torch.arange(1, 101, dtype=torch.float32)
                y = x.to(idx)
                ok = bool(torch.dot(y, y).cpu() == torch.dot(x, x))
                free, total = torch.cuda.mem_get_info()
                host["gpu"].append(
                    {
                        "index": idx,
                        "uuid": uuid,
                        "model": p.name,
                        "capability": [p.major, p.minor],
                        "free_bytes": free,
                        "total_bytes": total,
                        "bf16": torch.cuda.is_bf16_supported(),
                        "roundtrip": ok,
                    }
                )
    atomic_json(ROOT / "doctor.json", host)
    return host


def parallel_map(fn, jobs, workers=4):
    """Dynamically feed at most two outstanding CPU tasks per worker."""
    workers = budget(workers)["workers"]
    if workers == 1 or os.getenv("VOL25_WORKER"):
        return list(map(fn, jobs))
    iterator = iter(enumerate(jobs))
    result = {}
    with (
        _settings({**_env(workers), "CUDA_VISIBLE_DEVICES": ""}),
        concurrent.futures.ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool,
    ):
        todo = {}
        while True:
            while len(todo) < workers * 2:
                item = next(iterator, None)
                if item is None:
                    break
                i, job = item
                todo[pool.submit(fn, job)] = i
            if not todo:
                break
            done, _ = concurrent.futures.wait(todo, return_when=concurrent.futures.FIRST_COMPLETED)
            for task in done:
                result[todo.pop(task)] = task.result()
    return [result[i] for i in range(len(result))]


def _worker(connection, fn, device):
    while True:
        try:
            command = connection.recv()
        except EOFError:
            break
        if command is None:
            return
        job, path = command
        try:
            value = fn(job, device)
            encoded = pickle.dumps(value, protocol=5)
            _write(path, encoded)
            atomic_json(
                path.with_suffix(".json"),
                {"sha256": hashlib.sha256(encoded).hexdigest(), "bytes": len(encoded)},
            )
            del value, encoded
            connection.send((True, None))
        except Exception:  # noqa: BLE001 - erreur transmise au processus parent avec trace.
            connection.send((False, traceback.format_exc()))
            return


def _cached(path):
    try:
        marker = json.loads(path.with_suffix(".json").read_text())
        encoded = path.read_bytes()
        if len(encoded) != marker["bytes"] or hashlib.sha256(encoded).hexdigest() != marker["sha256"]:
            return False, None
        return True, pickle.loads(encoded)
    except (OSError, ValueError, KeyError, TypeError, pickle.UnpicklingError, EOFError):
        return False, None


def _fingerprint(fn):
    source = inspect.getsourcefile(fn)
    files = list(Path(__file__).parent.glob("*.py"))
    if source:
        files.append(Path(source))
    return cache_key(
        fn.__module__,
        fn.__qualname__,
        {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    )


def _shutdown(slot):
    process, pipe = slot["process"], slot["pipe"]
    if process is not None:
        if process.is_alive() and slot.get("task") is None:
            try:
                pipe.send(None)
            except (EOFError, BrokenPipeError):
                pass
            process.join(3)
        if process.is_alive():
            process.terminate()
            process.join(3)
        if process.is_alive():
            process.kill()
        process.join()
        pipe.close()
        slot.update(process=None, pipe=None)


def _adjust(job, error):
    if "out of memory" in error.lower() and isinstance(job, dict):
        batch = job.get("batch_size")
        if isinstance(batch, int) and batch > 1 and batch % 2 == 0:
            return {**job, "batch_size": batch // 2, "accumulation": job.get("accumulation", 1) * 2}
    return job


def dispatch(
    fn, jobs, devices="auto", workers=4, run_dir="artifacts/hpc/jobs", retries=1, timeout_s=1800
):
    """Ordered independent trials using persistent, exclusive, masked spawn workers.

    fn(job, device) must be importable. Use a dedicated output folder per campaign.
    Jobs must include a content fingerprint, period and fold for any source files.
    Only resume from a trusted folder. A checksum detects corruption, not forgery.
    """
    if os.getenv("VOL25_WORKER"):
        raise RuntimeError("Pas de planificateur imbriqué")
    jobs = list(jobs)
    if not jobs:
        return []
    if retries < 0 or timeout_s <= 0:
        raise ValueError("Budget négatif ou nul")
    directory = Path(run_dir)
    directory.mkdir(parents=True, exist_ok=True)
    cards = devices_for(devices)
    count = min(budget(workers)["workers"], len(jobs), len(cards) or len(jobs))
    cards = cards[:count]
    source = _fingerprint(fn)
    run_device = "cuda:0" if cards else "cpu"
    keys = [cache_key(source, run_device, i, j) for i, j in enumerate(jobs)]
    paths = [directory / f"{key}.result" for key in keys]
    results = [None] * len(jobs)
    queue = collections.deque()
    failures = {}
    slots = [
        {"card": card, "process": None, "pipe": None, "task": None} for card in (cards or [""] * count)
    ]
    mpctx = mp.get_context("spawn")
    with (
        _lock(directory / "run.lock"),
        reserve(cards),
        (directory / "journal.jsonl").open("a", buffering=1) as log,
    ):

        def event(i, status, **detail):
            log.write(
                json.dumps(dict(time=time.time(), key=keys[i], job=i, status=status, **detail)) + "\n"
            )

        for i, job in enumerate(jobs):
            valid, results[i] = _cached(paths[i])
            if valid:
                event(i, "cached")
            else:
                queue.append((i, job, 0))
        try:
            while queue or any(s["task"] is not None for s in slots):
                for slot in slots:
                    if slot["task"] is None:
                        if not queue:
                            continue
                        if slot["process"] is not None and not slot["process"].is_alive():
                            _shutdown(slot)
                        if slot["process"] is None:
                            with _settings({**_env(count), "CUDA_VISIBLE_DEVICES": slot["card"]}):
                                parent, child = mpctx.Pipe()
                                worker = mpctx.Process(target=_worker, args=(child, fn, run_device))
                                worker.start()
                                child.close()
                                slot.update(process=worker, pipe=parent)
                        i, job, attempt = queue.popleft()
                        event(
                            i,
                            "started",
                            attempt=attempt,
                            card=slot["card"],
                            pid=slot["process"].pid,
                            batch=job.get("batch_size") if isinstance(job, dict) else None,
                            accumulation=job.get("accumulation", 1) if isinstance(job, dict) else None,
                        )
                        slot.update(task=(i, job, attempt), start=time.monotonic())
                        slot["pipe"].send((job, paths[i]))
                    else:
                        i, job, attempt = slot["task"]
                        elapsed = time.monotonic() - slot["start"]
                        success = False
                        if slot["pipe"].poll():
                            try:
                                success, error = slot["pipe"].recv()
                            except (OSError, EOFError):
                                error = "Worker interrompu"
                        elif elapsed > timeout_s:
                            error = "Délai dépassé"
                        elif not slot["process"].is_alive():
                            error = f"Arrêt du worker {slot['process'].exitcode}"
                        else:
                            continue
                        if success:
                            success, results[i] = _cached(paths[i])
                            if not success:
                                error = "Artefact incomplet ou corrompu"
                        if success:
                            event(i, "completed", seconds=elapsed, card=slot["card"])
                        else:
                            event(
                                i,
                                "failed",
                                seconds=elapsed,
                                attempt=attempt,
                                error=error,
                                card=slot["card"],
                            )
                            _shutdown(slot)
                            if attempt < retries:
                                queue.append((i, _adjust(job, error), attempt + 1))
                            else:
                                failures[i] = error
                        slot["task"] = None
                time.sleep(0.01)
        finally:
            for slot in slots:
                _shutdown(slot)
    if failures:
        raise RuntimeError(f"{len(failures)} essais en échec dans {directory} {failures}")
    return results


def _cpu_task(job):
    """Time-block bootstrap on a read-only return array. A fixed seed per replica block."""
    import numpy as np

    path, seed = job
    data = np.load(path, mmap_mode="r")
    rng = np.random.default_rng(seed)
    samples = rng.integers(len(data) - 6, size=(1024, 104))
    values = np.mean(data[samples[:, :, None] + np.arange(7)], axis=(1, 2))
    return np.quantile(values, [0.025, 0.5, 0.975]).tolist()


def _cpu_bench():
    import numpy as np

    repeats = _config()["repeats"]
    workers = budget(4)["workers"]
    with tempfile.TemporaryDirectory() as tmp:
        x = Path(tmp) / "returns.npy"
        np.save(x, np.random.default_rng(42).standard_normal(730))
        jobs = [(x, k) for k in range(32)]
        output = {}
        expected = None
        for count in sorted({1, workers}):
            with _settings({**_env(count), "CUDA_VISIBLE_DEVICES": ""}):
                context = (
                    concurrent.futures.ProcessPoolExecutor(count, mp_context=mp.get_context("spawn"))
                    if count > 1
                    else contextlib.nullcontext()
                )
                with context as pool:
                    durations = []
                    for _ in range(repeats + 1):
                        start = time.perf_counter()
                        result = list((pool.map if pool else map)(_cpu_task, jobs))
                        durations.append(time.perf_counter() - start)
                        if expected is None:
                            expected = result
                        if result != expected:
                            raise AssertionError("Divergence séquentielle et parallèle")
                    elapsed = median(durations[1:])
                    output[str(count)] = {
                        "first_s": durations[0],
                        "seconds": durations[1:],
                        "median_s": elapsed,
                        "replicates_s": len(jobs) * 1024 / elapsed,
                        "speedup": 1 if count == 1 else output["1"]["median_s"] / elapsed,
                        "max_delta": 0.0,
                    }
    atomic_json(ROOT / "bootstrap.json", output)
    return output


def _summary(widths, util_file):
    from collections import defaultdict
    from statistics import mean

    def read(name):
        return json.loads((ROOT / f"{name}.json").read_text())

    cpu = read("cpu")["single"]
    out = {"CPU": cpu, "bootstrap": read("bootstrap"), "gpu": {}, "optim": {}}
    if widths:
        optim = read("optim")
        for mode, row in optim.items():
            if "error" not in row:
                row["max_delta"] = max(
                    abs(x - y) for x, y in zip(row["logits"], optim["fp32"]["logits"])
                )
                row["speedup"] = optim["fp32"]["median_s"] / row["median_s"]
                row["stable"] = (
                    row["max_delta"] <= _config()["max_logit_delta"]
                    and abs(row["loss"] - optim["fp32"]["loss"]) < 0.005
                )
        out["optim"] = optim
        out["best_attention"] = min(
            (k for k, v in optim.items() if v.get("stable")), key=lambda k: optim[k]["median_s"]
        )
        for width in widths:
            results = read(f"gpu{width}")
            out["gpu"][str(width)] = results
            for mode, row in results.items():
                base = out["gpu"]["1"][mode]
                row["speedup_vs_gpu1"] = base["median_s"] / row["median_s"]
                if mode == "single":
                    row["speedup_vs_cpu"] = cpu["median_s"] / row["median_s"]
                    row["max_delta_cpu"] = max(abs(x - y) for x, y in zip(row["logits"], cpu["logits"]))
        usage = defaultdict(list)
        if util_file.exists():
            for line in util_file.read_text().splitlines():
                fields = [x.strip() for x in line.split(",")]
                if len(fields) == 4 and fields[-1].isdigit() and fields[-2].isdigit():
                    usage[fields[1]].append((int(fields[2]), int(fields[3])))
        out["monitor"] = {
            k: {
                "samples": len(v),
                "utilization_pct": mean(p[0] for p in v),
                "max_utilization_pct": max(p[0] for p in v),
                "max_mib": max(p[1] for p in v),
            }
            for k, v in usage.items()
        }
    out["disk_bytes"] = sum(p.stat().st_size for p in ROOT.glob("*") if p.is_file())
    atomic_json(ROOT / "benchmark.json", out)
    return out


def benchmark(devices="auto"):
    """Synchronously execute a fixed-work CPU, independent CUDA and DDP benchmark."""
    ROOT.mkdir(parents=True, exist_ok=True)
    cards = devices_for(devices)
    widths = [i for i in (1, 2, 4) if i <= len(cards)]
    cfg = _config()
    util_file = ROOT / "util.csv"
    with (
        _lock(ROOT / "benchmark.lock"),
        reserve(cards),
        (ROOT / "measure.log").open("a", buffering=1) as log,
    ):

        def launch(mode, n=None):
            tag = f"gpu{n}" if n else mode.lower()
            command = [sys.executable, "-m"]
            if n:
                command += ["torch.distributed.run", "--standalone", f"--nproc-per-node={n}", "-m"]
            command += [
                "vol25.hpc_train",
                "--mode",
                mode,
                "--config",
                str(CONFIG),
                "--output",
                str(ROOT / f"{tag}.json"),
            ]
            env = dict(
                os.environ,
                **{
                    **_env(n or 1),
                    "CUDA_VISIBLE_DEVICES": ",".join(cards[: n or 1]) if mode != "CPU" else "",
                },
            )
            log.write(f"Start {tag} {time.time()}\n")
            subprocess.run(
                command,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                timeout=cfg["timeout_s"],
            )
            log.write(f"Stop {tag} {time.time()}\n")

        _cpu_bench()
        launch("CPU")
        if widths:
            with util_file.open("w") as metrics:
                monitor = (
                    subprocess.Popen(
                        [
                            "nvidia-smi",
                            "--query-gpu=timestamp,uuid,utilization.gpu,memory.used",
                            "--format=csv,noheader,nounits",
                            "-lms",
                            "250",
                        ],
                        stdout=metrics,
                    )
                    if shutil.which("nvidia-smi")
                    else None
                )
                try:
                    for n in widths:
                        launch("GPU", n)
                    launch("optim")
                finally:
                    if monitor:
                        monitor.terminate()
                        monitor.wait()
        return _summary(widths, util_file)
