"""Scellement local du candidat défini avant comparaison, aucune ouverture de nouvelles dates."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from vol25.core import save

from .passage import CONFIG, plan
from .runner import manifest
from .scoring import MEMBERS, decide


def frozen(raw, cal, thresholds):
    if set(raw) != set(MEMBERS):
        raise ValueError("Consensus incomplet")
    total = 0
    for name in MEMBERS:
        x = np.clip(raw[name].astype(float), 0.0, 1.0)
        if not np.isfinite(x).all() or x.ndim != 2 or x.shape[1] != 2:
            raise ValueError("Prévisions invalides")
        for i, d in enumerate(("down", "up")):
            fit = cal[name][d]
            if "fallback" not in fit:
                z = logit(x[:, i].clip(1e-6, 1 - 1e-6))
                x[:, i] = expit(fit["intercept"] + fit["slope"] * z)
        total = total + x
    p = total / len(MEMBERS)
    return p, decide(p, np.array(thresholds["consensus"]))


def seal(root, profile):
    import pandas as pd

    root = Path(root)
    cfg = plan()[profile]
    yr, seed = cfg["folds"][-1], cfg["seeds"][0]
    rel = Path(str(yr)) / str(seed)
    folder = root / "scores" / rel
    cal = folder / "calibration.json"
    threshold = folder / "thresholds.json"
    paths = [
        CONFIG,
        CONFIG.with_name("DECISIONS.md"),
        Path("requirements.lock"),
        cal,
        threshold,
        root / "native/descriptor_names.json",
        "src/vol25/models.py",
        "src/vol25/discovery_models.py",
        "src/vol25/data.py",
        *sorted(Path("src/vol25/v2").glob("*.py")),
        *sorted(Path("V25_LAB_16000/vol25_v21").glob("*.py")),
    ]
    raw = {}
    with np.load(root / "splits" / f"{yr}.npz") as data:
        at = np.searchsorted(data["infer"], data["test"])
    for name in MEMBERS:
        net = root / "neural" / rel
        if name in ("logit", "hazard", "lightgbm"):
            net = root / "tab" / rel
        else:
            paths.append(net / name / "weights.pt")
        raw[name] = np.load(net / f"{name}.npy", mmap_mode="r")[at]
    paths.extend(root / "tab" / rel / "extras" / d / "models.joblib" for d in ("down", "up"))
    scores, actions = frozen(raw, json.loads(cal.read_text()), json.loads(threshold.read_text()))
    ref = pd.read_parquet(folder / "decisions.parquet")
    np.testing.assert_allclose(scores, ref[["down", "up"]], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(actions, ref.signal)
    info = {
        "profile": profile,
        "reference_fold": yr,
        "seed": seed,
        "members": list(MEMBERS),
        "reference_decisions": len(actions),
        "decision_changes": 0,
        "cost": 100,
        "exit": "hold",
        "status": "bloqué",
        "consumed": False,
        "locked_years": [2025],
        "reason": "Aucune période future inédite attestée. Aucune source de nouvelles cotations n'est ouverte.",
        "metric": "net quotidien contre calendriers appariés, blocs de 28 et 56 jours",
        "sha256": manifest(paths),
    }
    digest = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    dest = root / "frozen" / f"{digest}.json"
    if dest.exists():
        if json.loads(dest.read_text()) != info:
            raise ValueError("Scellement altéré")
    else:
        save(dest, info)
    save(
        root / "prospective.json",
        {
            "id": digest,
            "manifest": str(dest),
            "consumed": False,
            "status": info["status"],
            "reason": info["reason"],
        },
    )
    return digest
