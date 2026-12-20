"""Contre-vérifications des chiffres des rapports et des protections de la CLI."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vol25.v2.runner import Campaign
from vol25.v3 import operation, report
from vol25.v3.paths import A, C, D, W, read


def test_concurrent_cli_protection(tmp_path):
    path = tmp_path / "single"
    with Campaign(path), pytest.raises(RuntimeError, match="déjà active"), Campaign(path):
        pytest.fail("verrou ignoré")


def test_non_implicit_authorization(tmp_path, monkeypatch):
    monkeypatch.setattr(operation, "STATE", tmp_path)
    monkeypatch.setattr(operation.sys, "argv", ["vol25.v3", "research"])
    with pytest.raises(SystemExit) as info:
        operation.main()
    assert info.value.code == 2 and not (tmp_path / "session.json").exists()


def test_evidence_manual():
    p = A / "pilot"
    x = pd.read_csv(p / "inspection.csv")
    q = x[(x.policy == "FI") & (x.rep == "closed")]
    assert not q.loc[q.id.isin([f"B{i}" for i in range(1, 7)]), "action"].isin(["ADD_BUY", "BUY"]).any()
    d = pd.read_csv(p / "manual.csv")
    z = d[d.id.eq("B6") & d.branch.str.contains("27 04:00")]
    np.testing.assert_allclose(z.net.diff().iloc[1], 3130.095)
    np.testing.assert_allclose(z.drawdown.diff().iloc[1], 473.4525)
    b = pd.read_csv(p / "imposed.csv")
    a = b[(b.id == "BC1") & (b.rep == "closed") & (b.branch == "I")].iloc[0]
    assert a.reverse and a.delay_minutes == 2 and a.next_entry > a.reanalysis > a.liquidation_time
    assert a.reanalysis_p > a.threshold
    t = pd.read_csv(C / "transitions.csv")
    rev = t[(t.action == "REVERSE") & t.fill_time.notna()]
    assert len(rev) == 12 and rev.t.nunique() == 2 and rev.net.lt(0).all()
    assert set(rev.exit_reason) == {"trend_break"}


def test_agreement_with_synthesis():
    a = pd.read_csv(C / "contrastes.csv")
    z = a.query("block==56 and family=='primary' and sample=='all'")
    assert len(z) == 3 and (z.p_holm == 1).all()
    np.testing.assert_allclose(z.effect, [0.27834, 43.97617, -4.23027], atol=0.00001)
    levels = pd.read_csv(C / "niveaux.csv").query("sample=='continuous'").set_index("policy")
    assert (levels.net < 0).all()
    for k in ("S", "F", "N"):
        assert levels.loc[k + "I", "net"] == levels.loc[k + "E", "net"]
    q = pd.read_csv(C / "modeles/effets.csv")
    assert q.p.notna().sum() == 942 and not q.significant.any()
    res = read(A / "review/results.json")
    assert res["valid"] and res["policies"] == 298 and res["sequential"]["alerts"] == 661
    assert res["fp32"] == 0 and res["bf16"] == 377


def test_report_and_coverage(monkeypatch, tmp_path):
    saved = {}
    monkeypatch.setattr(report, "W", tmp_path)

    def capture(p, v):
        saved[W / p.name] = v
        p.write_text(v)

    monkeypatch.setattr(report, "write", capture)
    monkeypatch.setattr(report, "csv", lambda p, v: saved.update({p: v}))
    read_real = report.read

    def recorded(p):
        if p == A / "checks/tests.json":
            return {"result": "validation en mémoire"}
        return read_real(p)

    monkeypatch.setattr(report, "read", recorded)
    report.main()
    assert "29,93 %" in saved[W / "VIDEOS.md"]
    assert "Aucun avantage robuste" in saved[W / "SYNTHESE.md"]
    coverage = saved[D / "COUVERTURE.csv"]
    assert not coverage.exigence.duplicated().any()
    assert len(coverage) >= 50 and set(coverage.section.str[0]) == set("0123456789")
    for col in ["test", "code", "documentation"]:
        assert all(Path(p).is_file() for p in coverage[col])
