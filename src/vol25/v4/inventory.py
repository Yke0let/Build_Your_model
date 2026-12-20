"""Registre de réemploi. Les archives de contrôle ne circulent pas vers les poids."""

import pandas as pd
import pyarrow.parquet as pq

from vol25.v2.runner import probe

from .paths import KIT, V3, A, H, Path, csv, load, read, save, sha
from .source import OLD


def inventory():
    item = []
    rel = read(V3 / "checks/release.json")
    for line in load(KIT / "SHA256SUMS").splitlines():
        digest, name = line.split("  ", 1)
        assert sha(KIT / name) == digest

    def track(path, use, kind="inventaire"):
        f = Path(path)
        digest = sha(f)
        if str(f) in rel:
            assert digest == rel[str(f)], str(f)
        if f.suffix == ".parquet":
            n = pq.ParquetFile(f).metadata.num_rows
        else:
            n = len(load(f).splitlines())
        item.append(
            {
                "source": str(f),
                "sha256": digest,
                "rows_or_lines": n,
                "V3_checked": str(f) in rel,
                "scope": kind,
                "usage": use,
            }
        )

    for name in [
        "docs/COUVERTURE.md",
        "docs/v2_16000/COUVERTURE.md",
        "docs/audit_attribution/MATRICE.csv",
        "docs/v3_vol25/PROTOCOLE.md",
        "docs/v3_vol25/AUDIT.md",
        "docs/v3_vol25/COUVERTURE.csv",
        "reports/v3_vol25/SYNTHESE.md",
    ]:
        track(name, "Périmètre et limites des études antérieures")
    comp = Path("reports/v3_vol25/comparaisons")
    for f in sorted(comp.rglob("*.csv")):
        track(f, "Rapprochement uniquement, évaluations antérieures non purgées", "V3")
    for f in [
        V3 / "main/decisions.parquet",
        V3 / "market/signals.parquet",
        V3 / "market/labels.parquet",
        V3 / "stats/reconciliation.json",
        V3 / "data/availability.json",
        *sorted((V3 / "models/2023-42").glob("*.parquet")),
    ]:
        track(f, "Contrôles de cohérence uniquement, aucun paramètre importé", "V3")
    track(OLD, "Bornes de quarantaine uniquement, composantes connexes", "V3")
    for f, use in [
        ("core", "Centièmes, temps et écritures atomiques"),
        ("data", "Nomenclature des 21 unités"),
        ("v2/runner", "Verrous et reprise"),
        ("v3/reference", "Signal et cellules recalculés après coupures"),
        ("v3/paths", "Utilitaires de sérialisation et bornes"),
    ]:
        track("src/vol25/" + f + ".py", use, "code seul")
    for f in KIT.glob("*.py"):
        track(f, "Référence et contrôles techniques", "kit")
    csv(A / "reuse.csv", pd.DataFrame(item))
    avail = read(V3 / "data/availability.json")
    assert [avail[k] for k in ["m1", "gaps", "missing", "h4_decisions", "h4_valid"]] == [
        2406903,
        98,
        776,
        10027,
        9952,
    ]
    r = read(V3 / "stats/reconciliation.json")
    assert [r[k] for k in ["large", "timely", "clusters"]] == [308, 112, 69]
    y = pd.read_parquet(
        V3 / "market/labels.parquet", columns=["t", "side"] + ["status_" + str(h) for h in H]
    )
    wins = y[y.status_20160 == 1].groupby("side").size().to_dict()
    assert len(y) * len(H) == 140378 and wins == {-1: 2261, 1: 2923}
    scores = pd.read_csv(comp / "modeles/effets.csv")
    assert scores.p.notna().sum() == 942 and not scores.significant.any()
    save(
        A / "inventory.json",
        {
            "availability": avail,
            "reference": r,
            "wins": wins,
            "method_tests": 942,
            "labels": len(y) * len(H),
            "checked": len(item),
            "V3_checked": sum(x["V3_checked"] for x in item),
        },
    )


def main():
    inventory()
    probe(A / "checks")


if __name__ == "__main__":
    main()
