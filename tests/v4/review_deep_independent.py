"""Relecture du lot 4 depuis les archives calculées, sans réentraînement."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from vol25.data import ALL_SCALES
from vol25.v4.deep_net import Encoder
from vol25.v4.paths import CAL, RESERVED, RUNS, TEST, A, ensure, read, save, sha


def check_pairs(inputs):
    pairs = pd.read_parquet(inputs / "pairs.parquet")
    close = lambda a: pairs[a].to_numpy() + 20161 * 60
    start = lambda a: pairs[a + "_start"].to_numpy()
    label = lambda a: 2 * pairs[a + "_up"].to_numpy() + pairs[a + "_down"].to_numpy()
    apart = lambda a, b: (close(a) <= start(b)) | (close(b) <= start(a))
    assert apart("anchor", "positive").all() and apart("anchor", "negative").all()
    assert (label("anchor") == label("positive")).all()
    assert (label("anchor") != label("negative")).all()
    assert max(close(a).max() for a in ("anchor", "negative", "positive")) < CAL
    return len(pairs), int((~apart("positive", "negative")).sum())


@torch.inference_mode()
def review(run):
    main = A / "main/deep"
    work = A / run / "deep"
    inputs = work / "inputs"

    def get(field):
        return np.load(inputs / (field + ".npy"), mmap_mode="r")

    t = get("t")
    train = get("train")
    g = pd.read_parquet(work.parent / "grid.parquet")
    np.testing.assert_array_equal(t, g.t)
    np.testing.assert_array_equal(train, (t < CAL) & g.eligible)
    assert t.max() < RESERVED
    labels = pd.read_parquet(
        work.parent / "events/labels.parquet",
        columns=["t", "side", "y", "complete"],
        filters=[("t", "<", CAL), ("complete", "=", True)],
    )
    obs = labels.pivot(index="t", columns="side", values="y").reindex(index=t, columns=[1, -1])
    with np.load(inputs / "train.npz") as z:
        sup = z["labelled"]
        np.testing.assert_array_equal(sup, train & obs.notna().all(axis=1))
        np.testing.assert_array_equal(z["y"], obs.to_numpy()[sup])
    n, overlap = check_pairs(inputs)
    jobs = 0
    verified_knn = 0
    verified_rows = 0
    masks = 0
    test = np.flatnonzero((t >= TEST) & g.eligible.to_numpy())
    sample = test[np.linspace(0, len(test) - 1, 13, dtype=int)]
    x = torch.tensor(get("x")[sample], dtype=torch.double)
    p = torch.tensor(get("partial")[sample], dtype=torch.double)
    for file in sorted((main / "models").glob("*/weights.pt")):
        folder = work / "results" / file.parent.name
        metadata = read(file.parent / "training.json")
        assert metadata["weights_sha256"] == sha(file)
        assert len(metadata["loss"]) == metadata["epochs"] == 12
        assert np.isfinite(metadata["loss"]).all() and metadata["gpu"] == "NVIDIA L40S"
        net = Encoder(metadata["method"])
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        net = net.double().eval()
        # Mutation des rangs 11 à 19. Les onze premiers rangs doivent rester identiques.
        future = x.clone()
        future[:, 11:] += 1e4
        assert torch.equal(net.sequence(x)[:, :11], net.sequence(future)[:, :11])
        enc = np.load(folder / "embedding.npy")
        np.testing.assert_allclose(net(x, p).numpy(), enc[sample], atol=1e-12, rtol=1e-12)
        centers = np.load(folder / "centres.npy")
        np.testing.assert_array_equal(centers, np.load(main / "results" / folder.name / "centres.npy"))
        family = pd.read_parquet(folder / "assign.parquet")
        assert (family.ref_t < CAL).all()
        for j, (name, group) in enumerate(family.groupby("method", sort=False)):
            gate = np.ones(len(ALL_SCALES))
            if "_drop_" in name:
                gate[ALL_SCALES.index(name.split("_drop_")[-1])] = 0
            if "_only_" in name:
                gate[:] = 0
                gate[ALL_SCALES.index(name.split("_only_")[-1])] = 1
            valid = group.family.to_numpy()[sample] >= 0
            masks += int((~valid).sum())
            if not valid.any():
                continue
            keep = torch.tensor(gate[:, None])
            value = net(x * keep, p * keep).numpy()
            d = np.linalg.norm(value[valid, None, :] - centers[j], axis=-1)
            np.testing.assert_array_equal(d.argmin(1), group.family.to_numpy()[sample[valid]])
            np.testing.assert_allclose(
                d.min(1), group.distance.to_numpy()[sample[valid]], atol=1e-12, rtol=1e-12
            )
            verified_rows += int(valid.sum())
        knn = pd.read_parquet(folder / "knn.parquet").set_index("t")
        for row in sample:
            ids = np.argsort(np.linalg.norm(enc[sup] - enc[row], axis=1), kind="stable")[:7]
            before = t[sup][ids]
            assert (before + 20161 * 60 < get("start")[row]).all()
            np.testing.assert_array_equal(before, knn.loc[t[row], [f"ref{i}" for i in range(1, 8)]])
            np.testing.assert_allclose(
                obs.loc[before].mean().to_numpy(), knn.loc[t[row], ["up", "down"]].to_numpy(float)
            )
            verified_knn += 1
        jobs += 1
    assert jobs == 12
    parity = pd.read_csv(work / "parity.csv")
    assert len(parity) == 54
    card = read(main / "allocation.json")
    assert len(set(card["cards"])) == 4
    return {
        "jobs": jobs,
        "rows": verified_rows,
        "masks": masks,
        "knn": verified_knn,
        "pair_count": n,
        "secondary_overlap": overlap,
        "fp32": int(parity.fp32_changed.sum()),
        "bf16": int(parity.bf16_changed.sum()),
        "cpu64_assigned": int(parity.support_total.sum()),
        "training": int(train.sum()),
        "labelled": int(sup.sum()),
    }


if __name__ == "__main__":
    ensure()
    torch.set_num_threads(1)
    result = {run: review(run) for run in RUNS}
    result["review_source"] = sha(Path(__file__))
    save(A / "main/classic/review_deep.json", result)
    print(result)
