"""Support des courbes archivées et contrôle du repli à l'horizon 14 jours."""

from pathlib import Path

import numpy as np
import pandas as pd

from vol25.audit.assets import FOLDS
from vol25.audit.common import A, R, load
from vol25.core import atomic
from vol25.v2.runner import Campaign
from vol25.v2.tab_risk import HORIZONS, check_mass

DEST = A / "review/support.csv"


def run():
    rows = []
    for key in FOLDS:
        year, seed = map(int, key.split("-"))
        fold = load(A / f"assets/{key}.json")
        base = R / "tab" / key.replace("-", "/")
        n = fold["n"]
        prior = np.load(base / "frequency.npy", mmap_mode="r")[-n:]
        for j, side in enumerate(["down", "up"]):
            for method in ["hazard", "knn", "kit_pair"]:
                scores = np.load(base / (method + ".npy"), mmap_mode="r")[-n:, j]
                curves = np.load(base / "extras" / side / (method + "_incidence.npy"), mmap_mode="r")[
                    -n:
                ]
                check_mass(curves)
                good = np.isfinite(curves).all(-1)
                assert (good | np.isnan(curves).all(-1)).all()
                assert not (good[:, 1:] & ~good[:, :-1]).any()
                if method == "hazard":
                    assert good.all()
                np.testing.assert_allclose(
                    scores, np.where(good[:, 5], curves[:, 5, 0], prior[:, j]), atol=1e-7, rtol=0
                )
                for h, mask in zip(HORIZONS, good.T, strict=True):
                    rows.append(
                        {
                            "year": year,
                            "seed": seed,
                            "method": method,
                            "side": side,
                            "horizon": h,
                            "n": n,
                            "supported": int(mask.sum()),
                            "missing": int((~mask).sum()),
                            "fallback_14d": int((~mask).sum()) if h == 20160 else None,
                        }
                    )
    df = pd.DataFrame(rows)
    print(df[df.horizon == 20160].groupby("method")[["n", "missing"]].sum())
    atomic(DEST, lambda p: df.to_csv(p, index=False))


if __name__ == "__main__":
    with Campaign(A / "review") as c:
        c.stage(
            "support",
            run,
            inputs=[Path(__file__), A / "checks/archives.json", A / "assets"],
            outputs=[DEST],
        )
