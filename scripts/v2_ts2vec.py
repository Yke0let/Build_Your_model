"""Sensibilité hors sélection. Masquer les négatifs TS2Vec partageant un groupe de train."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from vol25 import hpc
from vol25.core import RESERVED, array, atomic, epoch, save, sha
from vol25.discovery_models import _contrast
from vol25.v2 import neural
from vol25.v2.passage import plan
from vol25.v2.runner import Campaign
from vol25.v2.scoring import calibrate, decide


def allowed(groups):
    n = len(groups)
    # Seule l'autre vue de l'ancre reste admissible au sein d'un même groupe.
    permit = (groups[:, None, :] != groups[None, :, :]).all(-1).repeat(2, 2)
    i = torch.arange(2 * n, device=groups.device)
    permit[i, (i + n) % (2 * n)] = True
    return permit


def instance(u, v, mask):
    n = len(u)
    z = F.normalize(torch.cat([u, v], 0).transpose(0, 1), dim=-1)
    logits = (z @ z.transpose(1, 2) / 0.2).masked_fill(~mask, -1e6)
    labels = (torch.arange(2 * n, device=u.device) + n) % (2 * n)
    return F.cross_entropy(logits.flatten(0, 1), labels.repeat(len(z)))


def objective(model, name, x, y, w, g, t):
    if name != "ts2vec":
        raise ValueError("Contrôle réservé à TS2Vec")
    u = model.encoder.sequence(x[:, :-4], True)[:, 4:]
    v = model.encoder.sequence(x[:, 4:], True)[:, :-4]
    mask = allowed(g)
    losses = []
    while True:
        losses.append(instance(u, v, mask))
        if u.size(1) == 1:
            break
        losses.append(_contrast(u, v))
        u, v = (F.max_pool1d(z.transpose(1, 2), 2).transpose(1, 2) for z in (u, v))
    probe = model.head(model.encoder.encode(x).detach())
    return (F.binary_cross_entropy_with_logits(probe, y, reduction="none") * w).mean() + torch.stack(
        losses
    ).mean()


def fit(job, device):
    root = Path(job["root"])
    year, seed = job["year"], job["seed"]
    inputs = root / "neural/inputs" / str(year)
    dest = Path(job["dest"]) / str(year) / str(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    with np.load(inputs / "pack.npz") as raw:
        pack = dict(raw)
    assert pack["latest_train_end"] < pack["cut"] < RESERVED
    t, y, g, w, vy = [
        torch.as_tensor(pack[k], device=device) for k in ("time", "y", "groups", "weights", "valid_y")
    ]
    x, vx, query = torch.tensor(np.load(inputs / "x.npy", mmap_mode="r"), device=device).split(
        [len(y), len(vy), len(pack["query_i"])]
    )
    model = neural.build_model("ts2vec").to(device)
    with patch.object(neural, "loss", objective):
        history, best, state = neural._fit(model, "ts2vec", x, y, w, g, t, vx, vy, job)
    model.eval()
    weight = dest / "weights.pt"
    atomic(weight, lambda p: torch.save(state, p))
    with torch.no_grad():
        predicted = neural._forward(model, query, 512).sigmoid().cpu().numpy()[pack["broadcast"]]
    array(dest / "raw.npy", predicted)
    save(dest / "curve.json", {"history": history, "best": best, "device": device, "seed": seed})
    return {str(f): sha(f) for f in (weight, dest / "raw.npy", dest / "curve.json")}


def report(root, out, jobs):
    rows = []
    for job in jobs:
        year, seed = job["year"], job["seed"]
        rel = Path(str(year)) / str(seed)
        prediction = np.load(out / rel / "raw.npy")
        stop = min(epoch(plan()[job["profile"]]["stop"]), epoch(f"{year + 1}-01-01"))
        with np.load(root / "splits" / f"{year}.npz") as data:
            cal, tune, test, infer = (data[k] for k in ("cal", "tune", "test", "infer"))
        pos = np.searchsorted(infer, test)
        adjusted = np.empty_like(prediction, dtype=float)
        labs = []
        for j, d in enumerate(("down", "up")):
            lab = pd.read_parquet(root / "labels" / f"{d}.parquet", columns=["status", "label_end"])
            assert lab.label_end.to_numpy()[cal].max() < epoch(f"{year}-01-01") - 30 * 86400
            adjusted[:, j], _ = calibrate(
                prediction[:, j].astype(float), np.searchsorted(infer, cal), lab.status.to_numpy()[cal]
            )
            labs.append(lab.iloc[test])
        threshold = np.quantile(adjusted[np.searchsorted(infer, tune)], plan()["alert_quantile"], axis=0)
        sig = decide(adjusted[pos], threshold)
        folder = root / "scores" / rel
        old = pd.read_parquet(folder / "signals.parquet", columns=["ts2vec"]).ts2vec.to_numpy()
        ref = np.load(folder / "probabilities/ts2vec.npy")
        array(out / rel / "signals.npy", sig)
        for j, d in enumerate(("down", "up")):
            lab = labs[j]
            valid = lab.status.isin([0, 1, 2]).to_numpy() & (lab.label_end.to_numpy() <= stop)
            y = (lab.status.to_numpy()[valid] == 1).astype(float)
            mask = sig[valid] == 2 * j - 1
            rows.append(
                {
                    "year": year,
                    "seed": seed,
                    "side": d,
                    "n": len(y),
                    "positive": y.sum(),
                    "new_brier": np.mean((adjusted[pos[valid], j] - y) ** 2),
                    "reference_brier": np.mean((ref[valid, j] - y) ** 2),
                    "different_signals": np.sum(sig != old),
                    "alerts": mask.sum(),
                    "precision": y[mask].mean() if mask.any() else np.nan,
                }
            )
    atomic(out / "sensitivity.csv", lambda p: pd.DataFrame(rows).to_csv(p, index=False))


def run(profile):
    base = Path("artifacts/v2_16000")
    root = base / profile
    dest = base / "ts2vec_groups" / profile
    cfg = plan()[profile]
    jobs = []
    for year in cfg["folds"]:
        source = root / "neural/inputs" / str(year)
        digest = hpc.cache_key(sha(source / "x.npy"), sha(source / "pack.npz"), sha(neural.__file__))
        for seed in cfg["seeds"]:
            jobs.append(
                {
                    "root": str(root),
                    "dest": str(dest),
                    "name": "ts2vec",
                    "year": year,
                    "seed": seed,
                    "batch_size": 128,
                    "digest": digest,
                    "epochs": cfg["epochs"],
                    "profile": profile,
                }
            )

    def compute():
        with patch.object(hpc, "ROOT", base / "hpc"):
            hashes = hpc.dispatch(fit, jobs, workers=4, run_dir=dest / "schedule")
        for item in hashes:
            for path, digest in item.items():
                assert sha(Path(path)) == digest
        report(root, dest, jobs)

    with Campaign(dest) as c:
        c.stage(
            "masked",
            compute,
            inputs=[
                Path(__file__),
                neural.__file__,
                root / "neural/inputs",
                root / "splits",
                root / "labels",
                root / "scores",
                "src/vol25/discovery_models.py",
                "src/vol25/v2/scoring.py",
                "docs/v2_16000/protocole.json",
            ],
            outputs=[dest / "sensitivity.csv", *[dest / str(y) for y in cfg["folds"]]],
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--profile", choices=["smoke", "research"], required=True)
    run(cli.parse_args().profile)
