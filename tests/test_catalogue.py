"""Contrôles sur mini-tables synthétiques, sans accès aux archives réelles."""

import json
import sys

import pandas as pd
import pytest

from scripts import catalogue as cat
from vol25.core import RESERVED, epoch
from vol25.data import features
from vol25.events import catalogue, labels, snapshots
from vol25.preparation import synthetic


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    bars = synthetic(3800)
    feats = features(bars)
    scale = feats.M15_atr14.to_numpy()
    events = catalogue(bars, scale)
    events.to_parquet(root / "catalogue.parquet", index=False)
    snapshots(bars, events, features=feats).to_parquet(root / "precurseurs.parquet", index=False)
    bars.to_parquet(root / "bars.parquet", index=False)
    lab = labels(bars, scale)
    lab.to_parquet(root / "labels_60.parquet", index=False)
    decision = lab[["decision_time", "available_at"]].copy()
    decision.to_parquet(root / "decisions.parquet", index=False)
    return root, events


def test_utc_and_intersection(source):
    root, df = source
    row = df.loc[df.family == "failed_breakout"].iloc[0]
    result = cat.select(
        root,
        start=row.start_time,
        end=row.start_time + 60,
        direction=row.direction,
        family="failed_breakout",
        min_amp=row.amplitude,
        max_amp=row.amplitude,
        min_speed=row.speed,
        max_speed=row.speed,
    )
    assert result.episode_id.tolist() == [row.episode_id]
    assert cat.select(root, start=row.start_time - 60, end=row.start_time).empty
    assert cat.select(root, order="speed").speed.is_monotonic_decreasing
    assert not cat.select(root, confirmed=True).censored.any()
    assert cat.select(root, start="2022-01-01T02:00+02:00").equals(
        cat.select(root, start=epoch("2022-01-01"))
    )


@pytest.mark.parametrize(
    "where",
    [
        {"end": RESERVED + 1},
        {"min_amp": -1},
        {"max_speed": float("nan")},
        {"family": "unknown"},
        {"min_speed": 2, "max_speed": 1},
    ],
)
def test_invalid_inputs(source, where):
    with pytest.raises(ValueError):
        cat.select(source[0], **where)


def test_bar_decision_context(source):
    root, df = source
    event = df.iloc[[2]]
    before = cat.snapshots(root, event)
    assert before.lead.tolist() == [60, 15, 5, 0]
    assert (before.decision_time < event.iloc[0].start_time).all()
    bars = cat.context(root, event, "bars")
    decision = cat.context(root, event, "decisions")
    outcome = cat.context(root, event, "labels")
    failed = cat.context(root, event, "hard-negatives")
    assert (bars.time.to_numpy() + 60 == decision.decision_time.to_numpy()).all()
    assert bars.close.iloc[0] == before.close.iloc[0]
    assert bars.time.iloc[-1] + 60 == event.iloc[0].end_time
    assert set(failed.decision_time) == set(outcome.loc[outcome.hard_negative, "decision_time"])
    assert "success_group_id" in outcome and "episode_id" not in outcome
    with pytest.raises(ValueError):
        cat.context(root, df, "bars")


def test_html_data_and_empty(source):
    root, df = source
    for sub in (df, df.iloc[:0]):
        page = cat.render(root, sub)
        payload = page.split("const rows=")[1].split(",families=")[0]
        array = json.loads(payload)
        assert len(array) == len(sub)
        assert "https://" not in page
        if array:
            assert len(array[0]) == 15
            assert array[0][0] == df.episode_id.iloc[0]


@pytest.mark.parametrize("suffix", ["csv", "parquet", "html"])
def test_export(source, monkeypatch, tmp_path, suffix):
    root, df = source
    monkeypatch.setattr(cat, "OUTPUT", tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["catalogue", "--root", str(root), "--limit", "1", "--export", "test." + suffix]
    )
    cat.main()
    path = tmp_path / ("test." + suffix)
    assert path.stat().st_size
    if suffix != "html":
        data = (pd.read_csv if suffix == "csv" else pd.read_parquet)(path)
        assert len(data) == len(df)
    monkeypatch.setattr(sys, "argv", ["catalogue", "--root", str(root), "--export", "../x." + suffix])
    with pytest.raises(SystemExit):
        cat.main()
