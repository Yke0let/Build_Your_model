import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

from vol25.v2.runner import ROOT, Campaign, manifest

DIRECTORY = ROOT / "artifacts/v2_16000/controle"


@pytest.fixture
def work():
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DIRECTORY) as tmp:
        yield Path(tmp)


def test_hashes(work):
    src = work / "source"
    dest = work / "products"
    dest.mkdir()
    src.write_text("first")
    n = []

    def run():
        n.append(1)
        (dest / "value").write_text(src.read_text())

    def execute(seed=42):
        with Campaign(work) as c:
            c.stage("stage", run, [src], [dest], params={"seed": seed})

    execute()
    execute()
    assert len(n) == 1
    src.write_text("second")
    execute()
    assert (dest / "value").read_text() == "second"
    execute(137)
    assert len(n) == 3
    (dest / "value").write_text("overwrite")
    execute(137)
    (dest / "value").unlink()
    execute(137)
    assert len(n) == 5
    (work / "unrelated").write_text("ok")
    execute(137)
    assert len(n) == 5


def test_incomplete(work):
    with Campaign(work) as c:
        with pytest.raises(FileNotFoundError):
            c.stage("missing", lambda: None, outputs=[work / "missing"])
        with pytest.raises(ValueError):
            c.stage("../fail", lambda: None, outputs=[work / "extra"])
        with pytest.raises(ValueError):
            c.stage("empty", lambda: None)
        with pytest.raises(ValueError):
            manifest([ROOT.parent / "other"])
    assert not list((work / ".checkpoints").glob("*.json"))


def test_change_during_compute(work):
    src = work / "source"
    src.write_text("A")
    dst = work / "output"

    def run():
        dst.write_text("first")
        src.write_text("B")

    with Campaign(work) as c, pytest.raises(RuntimeError, match="modifiées"):
        c.stage("double", run, [src], [dst])
    assert not (work / ".checkpoints" / "double.json").exists()


def test_recovery(work):
    subprocess_code = """
import sys
import time
from pathlib import Path
from vol25.v2.runner import Campaign
out=Path(sys.argv[1])
def interrupted():
    (out/"partial").write_text("incomplete")
    time.sleep(90)
with Campaign(out) as c:
    c.stage("one",lambda:(out/"first").write_text("unchanged"),outputs=[out/"first"])
    c.stage("two",interrupted,[out/"first"],[out/"partial"])
"""
    child = subprocess.Popen(
        [sys.executable, "-c", subprocess_code, str(work)],
        env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"},
    )
    try:
        until = time.monotonic() + 30
        while not (work / "partial").exists():
            assert child.poll() is None and time.monotonic() < until
            time.sleep(0.05)
        with pytest.raises(RuntimeError, match="déjà active"), Campaign(work):
            pytest.fail("un seul écrivain")
        child.send_signal(signal.SIGINT)
        assert child.wait(timeout=15) != 0
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=10)
    for _ in range(2):
        with Campaign(work) as c:
            c.stage("one", lambda: pytest.fail("doublon"), outputs=[work / "first"])
            c.stage(
                "two",
                lambda: (work / "partial").write_text("complete"),
                [work / "first"],
                [work / "partial"],
            )
    records = [json.loads(line) for line in (work / "journal.jsonl").read_text().splitlines()]
    assert [r["stage"] for r in records if r["event"] == "completed"] == ["one", "two"]
    assert [r["stage"] for r in records if r["event"] == "interrupted"] == ["two"]
    assert [r["stage"] for r in records if r["event"] == "cached"] == ["one", "one", "two"]
    assert (work / "partial").read_text() == "complete"


if __name__ == "__main__":
    path = Path(tempfile.mkdtemp(dir=DIRECTORY, prefix="interruption-"))
    test_recovery(path)
    print(path)
