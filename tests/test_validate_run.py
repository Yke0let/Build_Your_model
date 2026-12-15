import pytest

from scripts import validate_run as audit


def test_tampered_and_missing(tmp_path):
    path = tmp_path / "weights.pt"
    path.write_bytes(b"before")
    expected = {path.name: audit.digest(path)}
    audit.check_hashes(tmp_path, expected)
    path.write_bytes(b"after")
    with pytest.raises(ValueError, match="altéré"):
        audit.check_hashes(tmp_path, expected)
    path.unlink()
    with pytest.raises(ValueError, match="absent"):
        audit.check_hashes(tmp_path, expected)


def test_smoke_duplicate_replacing_trial_and_missing_cost():
    cfg = {"smoke": {"seeds": [1]}, "cost_atr": [0.0, 0.1]}
    names = audit.SEQUENCES + audit.FUSION + audit.DISCOVERY
    trials = [{"base": "run/2022-07-01", "seed": 1, "name": n} for n in names]
    results = [{"fold": "2022-07-01", "seed": "1", "name": n} for n in names + audit.EXTRA]
    costs = [dict(row, cost=str(c)) for row in results for c in cfg["cost_atr"]]
    assert len(trials) == 31 and len(results) == 66
    audit.coverage("smoke", cfg, trials, results, costs)
    with pytest.raises(ValueError, match="Coûts"):
        audit.coverage("smoke", cfg, trials, results, costs[:-1])
    trials[-1] = trials[0]
    with pytest.raises(ValueError, match="Essais"):
        audit.coverage("smoke", cfg, trials, results, costs)


def test_annual_inventory():
    variants = audit.annual_variants()
    assert len(variants) == 41
    assert ("long/366", "annual", "MN", "atr", "False") in variants
    assert ("45/30", "rolling", "M1+M5+M15+H1+H4", "atr", "False") in variants


def test_device_and_replay():
    trials = [{"device": "cuda:0", "vram": 123, "elapsed": 1}]
    hardware = {"GPU-a": {"index": 2, "total_bytes": 1024}}
    first = {"job": 0, "status": "started", "key": "a", "time": 0, "card": "GPU-a"}
    done = dict(first, time=2, status="completed", seconds=2)
    journal = [first, first, done, dict(done, status="cached")]
    stats = audit.scheduler(trials, journal, hardware)
    assert stats["starts_without_end"] == 1
    assert stats["final_assignments"]["GPU-a"] == {
        "index": 2,
        "tasks": 1,
        "peak_tensor_mib": 123 / 2**20,
    }
    with pytest.raises(ValueError, match="Carte"):
        audit.scheduler(trials, journal, {})
    with pytest.raises(ValueError, match="Journal"):
        audit.scheduler(trials, [first], hardware)
    with pytest.raises(ValueError, match="Pic"):
        audit.scheduler([dict(trials[0], vram=1025)], journal, hardware)


def test_cpu_and_timing():
    first = {"job": 0, "status": "started", "key": "a", "time": 0, "card": None}
    done = dict(first, time=2, status="completed", seconds=2)
    trial = {"device": "cpu", "vram": 0, "elapsed": 1}
    assert audit.scheduler([trial], [first, done], {})["final_assignments"]["cpu"]["tasks"] == 1
    with pytest.raises(ValueError, match="Durée"):
        audit.scheduler([dict(trial, elapsed=9)], [first, done], {})


def test_falsified_speedup():
    row = {
        "seconds": [4, 3, 5],
        "median_s": 4,
        "speedup_vs_gpu1": 1.0,
        "n": 10,
        "tasks": 2,
        "examples_s": 5.0,
    }
    data = {"gpu": {"1": {"independent": row}}}
    assert audit.check_benchmark(data)["1"]["independent"] == 1
    row["speedup_vs_gpu1"] = 4.0
    with pytest.raises(ValueError, match="Accélération"):
        audit.check_benchmark(data)


def test_invalid_id():
    with pytest.raises(ValueError, match="Identifiant"):
        audit.validate("../other")
