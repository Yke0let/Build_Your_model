"""Graphe des expériences. Une signature de modules par étape."""

from pathlib import Path


def dispatch(root, profile, action, stage):
    common = [root / "splits", root / "labels", root / "bars.parquet", root / "native"]
    kit = Path("V25_LAB_16000/vol25_v21")

    def active(*names):
        return action in (*names, "run", "resume")

    if active("reference"):
        from .reference import sample

        stage(
            "reference",
            lambda: sample(root, profile),
            "reference passage",
            [*common, kit],
            [root / "reference"],
        )
    if active("networks", "train"):
        from . import neural

        stage(
            "neural",
            lambda: neural.run(root, profile),
            "neural native passage",
            [*common, "src/vol25/models.py", "src/vol25/discovery_models.py", "src/vol25/hpc.py"],
            [root / "neural"],
        )
        from .reference import witness

        stage(
            "witness",
            lambda: witness(root, profile),
            "reference",
            [root / "neural" / "inputs", root / "bars.parquet", "src/vol25/preparation.py"],
            [root / "witness"],
        )
    if active("tabular", "train"):
        from . import tab

        stage("tabular", lambda: tab.run(root, profile), "tab tab_risk", [*common, kit], [root / "tab"])
    if active("predict"):
        from . import scoring

        stage(
            "scores",
            lambda: scoring.run(root, profile),
            "scoring",
            [root / s for s in ("neural", "tab", "witness", "labels", "splits", "bars.parquet")]
            + ["src/vol25/rules.py"],
            [root / "scores"],
        )
    if active("replay"):
        from . import portfolio

        modules = " ".join(sorted(f.stem for f in Path(__file__).parent.glob("portfolio*.py")))
        stage(
            "portfolio",
            lambda: portfolio.run(root, profile),
            modules,
            [*common, root / "scores", kit],
            [root / "portfolio"],
        )
    if active("evaluate"):
        from . import analysis, neural

        stage(
            "families",
            lambda: neural.evaluate_families(root, profile, root / "families"),
            "neural_families",
            [root / "neural", root / "labels", root / "bars.parquet", root / "scores", root / "splits"],
            [root / "families"],
        )
        stage(
            "evaluation",
            lambda: analysis.evaluate(root, profile),
            "analysis barriers passage",
            [root / s for s in ("labels", "splits", "scores", "portfolio", "catalogue", "bars.parquet")]
            + [kit / "risks.py", "src/vol25/validation.py", "docs/v2_16000/DECISIONS.md"]
            + ([root.parent / "faisabilite"] if profile == "research" else []),
            [root / "evaluation"],
        )
    if active("report"):
        from . import report

        dest = Path("reports/v2_16000") / profile
        stage(
            "report",
            lambda: report.render(root, profile, dest),
            "report passage",
            [
                root / s
                for s in (
                    "scores",
                    "portfolio",
                    "evaluation",
                    "catalogue",
                    "families",
                    "allocation",
                    "labels",
                    "bars.parquet",
                )
            ]
            + [
                Path(__file__).with_name("page.html"),
                root / "native" / "H4_edges.npy",
                root / "native" / "H4_ohlc.npy",
                root / "neural" / "summary.json",
            ],
            [dest],
        )
