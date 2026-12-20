"""Analyse statistique locale. Aucun entraînement ni réexécution des politiques."""

from pathlib import Path

import pandas as pd

from vol25.v2 import barriers, pivots
from vol25.v2.runner import Campaign

from . import stats_attribution as attribution
from . import stats_blocks as blocks
from . import stats_events as events
from . import stats_patterns as patterns
from .paths import SEEDS, V22, A, C, D, R, ensure, read
from .stats_blocks import MAIN, S


def main():
    ensure()
    assert read(A / "pilot/validation.json")["valid"]
    common = [
        D / "GEL.sha256",
        Path(__file__),
        Path(blocks.__file__),
        Path(__file__).with_name("paths.py"),
    ]
    main_logs = [MAIN / (k + ".parquet") for k in ["daily", "baskets", "lines", "decisions"]]
    market = [A / "market/signals.parquet", A / "market/labels.parquet", R / "bars.parquet"]
    with Campaign(S) as c:
        c.stage(
            "contrasts",
            blocks.main,
            inputs=common + main_logs + [C / "portefeuilles_journaliers.csv"],
            outputs=[S / "controle.json", C / "niveaux.csv", C / "contrastes.csv", C / "calendrier.csv"],
        )
        c.stage(
            "events",
            events.main,
            inputs=common
            + market
            + [
                Path(events.__file__),
                Path(pivots.__file__),
                Path(barriers.__file__),
                R / "catalogue/catalogue.parquet",
                V22 / "triggers/alerts.csv",
                R / "labels/up.parquet",
                R / "labels/down.parquet",
                *[R / f"scores/{yr}/{seed}/decisions.parquet" for yr in (2023, 2024) for seed in SEEDS],
            ],
            outputs=[
                S / "catalogue.parquet",
                S / "episodes.parquet",
                S / "reconciliation.json",
                S / "anticipation.parquet",
                C / "anticipation.csv",
                C / "impulsions.csv",
            ],
        )
        c.stage(
            "patterns",
            patterns.main,
            inputs=common + market + [Path(patterns.__file__), A / "data/features.parquet"],
            outputs=[
                S / "motifs.parquet",
                C / "motifs.csv",
                C / "calibration_reference.csv",
                C / "detection_reference.csv",
                C / "horizons.csv",
            ],
        )
        witnesses = pd.read_csv(C / "temoins.csv")
        c.stage(
            "attribution",
            attribution.main,
            inputs=common
            + main_logs
            + [
                Path(attribution.__file__),
                MAIN / "divergences.parquet",
                MAIN / "ablations.parquet",
                R / "bars.parquet",
                C / "temoins.csv",
                *[A / f"variants/{k}/daily.parquet" for k in witnesses.scenario],
            ],
            outputs=[
                S / "attribution_jour.parquet",
                S / "paires.parquet",
                *[
                    C / (k + ".csv")
                    for k in (
                        "performance_stratifiee",
                        "effets_locaux",
                        "apport_ajouts",
                        "echecs",
                        "stress",
                        "controles",
                    )
                ],
            ],
        )
    print(blocks.validate())


if __name__ == "__main__":
    main()
