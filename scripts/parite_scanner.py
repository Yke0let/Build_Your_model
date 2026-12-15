"""Mesure hors ligne à charge constante, entrées M1 partagées par mémoire mappée."""

import itertools
import json
import time
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd

from vol25.core import array, save
from vol25.events import _episodes, labels
from vol25.hpc import parallel_map


def batch(task):
    source, left, right, horizon, output = task
    values = np.load(source, mmap_mode="r")[left : right + horizon + 1]
    frame = pd.DataFrame(values[:, :5], columns=["time", "open", "high", "low", "close"])
    frame["time"] = frame.time.astype("int64")
    result = labels(frame, values[:, 5], horizon)
    result.iloc[: right - left].to_parquet(output, index=False)
    return output


def compare(destination, period=2023, horizon=60):
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(
        "artifacts/long/m1.parquet", columns=["time", "open", "high", "low", "close", "atr"]
    )
    first = int(pd.Timestamp(f"{period}-01-01", tz="UTC").timestamp())
    end = int(pd.Timestamp(f"{period + 1}-01-01", tz="UTC").timestamp())
    df = df.loc[(df.time >= first) & (df.time < end)].reset_index(drop=True)
    source = root / "input.npy"
    array(source, df.to_numpy(float))
    cuts = np.linspace(0, len(df), 9, dtype=int)
    jobs = [
        (source, int(i), int(j), horizon, root / f"{i}.parquet") for i, j in itertools.pairwise(cuts)
    ]
    reference = labels(df, df.atr, horizon)
    info = {"period": period, "n": len(df), "horizon": horizon}
    for count in [1, 4]:
        duration = []
        for _ in range(4):
            tic = time.monotonic()
            paths = parallel_map(batch, jobs, count)
            result = pd.concat([pd.read_parquet(f) for f in paths], ignore_index=True)
            result["episode_id"] = _episodes(
                result.y.to_numpy(), result.fill_time.to_numpy(), result.label_end.to_numpy()
            )
            duration.append(time.monotonic() - tic)
            for key in ("symbol", "timeframe", "status", "up_reason", "down_reason"):
                result[key] = result[key].astype(reference[key].dtype)
            pd.testing.assert_frame_equal(result, reference, check_exact=True)
        info[str(count)] = {
            "initial": duration[0],
            "repetitions": duration[1:],
            "median_s": median(duration[1:]),
            "decisions_s": len(df) / median(duration[1:]),
            "parity": True,
        }
    info["ratio"] = info["1"]["median_s"] / info["4"]["median_s"]
    info["retained"] = 1 if info["ratio"] < 1 else 4
    save(root / "results.json", info)
    return info


if __name__ == "__main__":
    print(json.dumps(compare("artifacts/scanner"), indent=2))
