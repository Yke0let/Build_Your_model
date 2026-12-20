"""Livraison de la campagne gelée. Vérifier les dénominateurs cités avant publication."""

import pandas as pd

from .paths import A, D, W, csv, load, read, write
from .verify import scientific


def main():
    proof = scientific()
    assert [proof[r]["pairs"] for r in ["main", "wide"]] == [460, 418]
    stat = read(A / "stats/summary.json")
    assert (
        stat["exploratory_tests"] == 46637
        and stat["significant"] == 0
        and stat["occurrences"] == 3256770
    )
    assert abs(stat["primary"]["effect"] - 0.00022176466) < 1e-10
    assert pd.read_csv(W / "simulation.csv").trades.sum() == 0
    f = pd.read_csv(W / "familles.csv")
    z = (
        f[(f.run == "main") & (f.family >= 0)]
        .groupby(["method", "family"])
        .agg({"total": "max", "n": "max", "matched": "max"})
    )
    assert [len(z), *(z > 0).sum().tolist()] == [1786, 1674, 1588, 1561]
    pre = pd.read_csv(W / "retards_v3.csv").query("run=='main'")
    assert [
        len(pre),
        (pre.opportunities > 0).sum(),
        (pre.accepted > 0).sum(),
        pre.initially_missed_then_accepted.sum(),
    ] == [145, 56, 12, 7]
    for r in ["main", "wide"]:
        assert read(A / r / "scores/choice.json")["C"] == 0.1
    notes = pd.read_csv(D / "exigences.csv", sep="|")
    assert notes.exigence.is_unique
    for i in range(1, 7):
        assert (D / f"REVUE_{i}.md").is_file()
    csv(D / "COUVERTURE.csv", notes.assign(revue=notes.lot.map(lambda n: f"REVUE_{n}.md")))
    for name in ["RETOUR_CHAT", "AUDIT"]:
        write(W / (name + ".md"), load(D / (name + ".md.in")))
    print("Rapports contrôlés", len(notes), "lignes de couverture")


if __name__ == "__main__":
    main()
