"""Index locaux des populations de contrôle et correction commune du protocole r1."""

import base64
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from vol25.core import atomic
from vol25.v2.analysis import window
from vol25.v2.runner import Campaign

from .assets import FOLDS
from .common import WEB, A, R, load
from .publish import package, records

OUT = WEB / "links"


def pack(key, value, folder):
    payload = base64.b64encode(gzip.compress(value.tobytes(), compresslevel=2, mtime=0))
    atomic(
        folder / (key + ".js"),
        lambda p: p.write_bytes(b'put("' + key.encode() + b'","' + payload + b'");'),
    )


def holm(p):
    good = p.dropna().sort_values(kind="stable")
    assert good.between(0, 1).all()
    return (good * np.arange(len(good), 0, -1)).cummax().clip(upper=1).reindex(p.index)


def contrasts():
    tables = []
    for name in ["accounts", "factors", "triggers"]:
        table = pd.read_csv(A / name / "contrasts.csv").rename(columns={"holm": "holm_family"})
        tables.append(table.assign(source=name))
    out = pd.concat(tables, ignore_index=True)
    out["global_holm"] = holm(out.p)
    atomic(A / "contrasts.csv", lambda t: out.to_csv(t, index=False, float_format="%.16g"))
    print(
        out.groupby("source").p.count(),
        out.loc[
            out.global_holm <= 0.05, ["source", "year", "seed", "name", "block", "effect", "global_holm"]
        ],
    )


def associations():
    for name in ["draw", "factor"]:
        df = pd.read_parquet(A / "factors" / f"{name}_trades.parquet")
        fields = ["year", "seed", "name"] + (["timing", "direction", "exit"] if name == "factor" else [])
        for key, rows in df.groupby(fields):
            package(name + "-" + "-".join(map(str, key)), records(rows.drop(columns=fields)), OUT)
    for year in (2023, 2024):
        idx = np.load(R / f"splits/{year}.npz")["test"]
        for side in ["up", "down"]:
            lab = pd.read_parquet(R / f"labels/{side}.parquet").iloc[idx].reset_index(drop=True)
            dur, status, ep = window(lab, int(pd.Timestamp(str(year + 1), tz="UTC").timestamp()), 20160)
            pack(f"edge-{year}-{side}", np.column_stack([dur, status, ep]).astype("<i4"), OUT)
    for key in FOLDS:
        f = load(A / "assets" / f"{key}.json")
        for m in f["th"]:
            nums = np.load(Path(f["base"]) / "probabilities" / f"{m}.npy")
            assert nums.shape == (f["n"], 2) and nums.dtype == np.float32
            pack(f"prob-{key}-{m}", nums, OUT)


def main():
    with Campaign(A / "link_runs") as c:
        contrasts()
        c.stage(
            "links",
            associations,
            inputs=[
                Path(__file__),
                A / "checks/archives.json",
                A / "factors/draw_trades.parquet",
                A / "factors/factor_trades.parquet",
                A / "assets",
            ],
            outputs=[OUT],
        )


if __name__ == "__main__":
    main()
