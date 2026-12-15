"""Vérification de la sélection sans importer CUDA ni charger de poids gelés."""

import json

import pytest

from scripts import banc_inference as bench


@pytest.mark.parametrize(
    "errors",
    [(0.00010001, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1.1e-7), (float("nan"), 0, 0, 0)],
)
def test_stability(errors):
    assert not bench.stable(*errors)
    assert bench.stable(1e-4, 0, 0, 1e-7)


@pytest.mark.parametrize("times", [[2, 3], [0, 2, 3], [1, float("nan"), 3], [3, 2, -1]])
def test_measurement_integrity(times):
    with pytest.raises(ValueError):
        bench.summary(times, 4)


def test_fastest_invalid():
    rows = [
        {"device": "cpu", "batch": 256, "stable": True, "median_s": 4},
        {"device": "cuda", "batch": 256, "stable": False, "median_s": 1},
        {"device": "cuda", "batch": 512, "stable": True, "median_s": 2},
    ]
    out = bench.choose(rows)
    assert out["batch"] == 512 and out["speedup_vs_cpu256"] == 2
    assert bench.choose([{**row, "stable": False} for row in rows]) is None


def test_family_median_after_sum():
    a = {"stable": True, "max_error": 0.00001, "changed": 0, "seconds": [1, 2, 3]}
    b = {"stable": False, "max_error": 0.00002, "changed": 2, "seconds": [9, 1, 1]}
    stats = bench.group_stats([a, b], 10)
    assert stats["seconds"] == [10, 3, 4] and stats["median_s"] == 4
    assert stats["examples_s"] == 5 and not stats["stable"] and stats["changed"] == 2


def test_selection_complete_grid(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "OUT", tmp_path)
    for device, batches in (("cpu", bench.CPU), ("cuda", bench.CUDA)):
        grid = []
        for batch in batches:
            rows = [
                {
                    "model": str(i),
                    "family": "x",
                    "stable": device == "cpu" or batch != 1024,
                    "max_error": 0,
                    "changed": 0,
                    **bench.summary([1 / batch] * 3, 7200),
                }
                for i in range(52)
            ]
            grid.append({"device": device, "batch": batch, "threads": 1, "gpu": None, "rows": rows})
        data = {"results": grid, "config": {"manifest": "a"}}
        (tmp_path / f"{device}.json").write_text(json.dumps(data))
    bench.report()
    best = json.loads((tmp_path / "best.json").read_text())
    assert best["by_family"]["x"]["batch"] == 512
    assert len(best["by_model"]) == len(best["rejected"]) == 52
    data["config"]["manifest"] = "other"
    (tmp_path / "cuda.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="incompatibles"):
        bench.report()
