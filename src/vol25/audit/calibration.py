"""V2.2. Reconstruction de l'échantillon et des transformations gelées, sans ajustement."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from vol25.audit.common import LIMIT, A, R, load
from vol25.core import atomic, epoch, sha
from vol25.v2.barriers import outcome
from vol25.v2.passage import groups, plan
from vol25.v2.runner import Campaign

DEST = A / "calibration"
DAY = 86400
YEARS = (2023, 2024)
SEEDS = (42, 137)
SIDES = ("down", "up")
CATEGORIES = ("tab", "neural", "witness")
OUTPUTS = ("stages", "keep", "phases", "episodes", "purge", "transform", "ranges", "bins")
COLS = [
    "decision_time",
    "fill_time",
    "label_end",
    "label_end28",
    "status",
    "status28",
    "observed",
    "first_target",
    "first_adverse",
    "priority",
]


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def csv(name, frame):
    atomic(DEST / f"{name}.csv", lambda path: frame.to_csv(path, index=False))


def inputs(files, source):
    manifest = A / "checks/archives.json"
    sealed = load(manifest)
    for path in files:
        check(str(path) in sealed and sha(path) == sealed[str(path)], str(path))
    protocol = Path("docs/audit_attribution/PROTOCOLE.md")
    digest = protocol.with_suffix(".sha256")
    check(sha(protocol) == digest.read_text().split()[0], "Protocole modifié")
    return [
        *files,
        manifest,
        protocol,
        digest,
        Path(__file__),
        Path(__file__).with_name("common.py"),
        *source,
    ]


def calendar():
    bars = pd.read_parquet(
        R / "bars.parquet", columns=["time", "close"], filters=[("time", "<", LIMIT - 60)]
    )
    t = bars.time.to_numpy() + 60
    check(np.all(np.diff(t) > 0) and t[-1] < LIMIT and not np.any(t % 60), "M1")
    price = bars.close.to_numpy()
    # Trous exclus de la fenêtre entière de 60 incréments.
    dp = bars.close.diff().where(bars.time.diff() == 60)
    vol = dp.rolling(60, min_periods=60).std(ddof=0).to_numpy()
    frames = {}
    for side in SIDES:
        lab = pd.read_parquet(
            R / f"labels/{side}.parquet", columns=COLS, filters=[("decision_time", "<", LIMIT)]
        )
        np.testing.assert_array_equal(lab.decision_time, t)
        frames[side] = lab
    return t, price, vol, frames


def purge(t, labs, year, cfg):
    """Rejouer la sélection V2 en détaillant toutes les exclusions, dans l'ordre du code."""
    fold = epoch(f"{year}-01-01")
    cut = fold - 30 * DAY
    left = fold - cfg["calibration_days"] * DAY
    border = cut - cfg["embargo_minutes"] * 60
    all_minutes = (t >= left) & (t < cut)
    pre = all_minutes & (t < border)
    valid = pre.copy()
    counts = []

    def exclude(reason, bad):
        counts.append(
            {
                "year": year,
                "reason": reason,
                "before": valid.sum(),
                "total": (pre & bad).sum(),
                "removed": (valid & bad).sum(),
                "remaining": (valid & ~bad).sum(),
            }
        )
        valid[bad] = False

    for side in SIDES:
        lab = labs[side]
        end28 = lab.label_end28.to_numpy()
        exclude(f"{side}_invalid28", (end28 <= t) | (end28 >= cut))
        for suffix in ("", "28"):
            end = lab["label_end" + suffix].to_numpy()
            win = (lab["status" + suffix].to_numpy() == 1) & (end < cut)
            ep = groups(t + 60, end, win)
            known = (t >= border) & (t < cut) & (end28 < cut) & (ep >= 0)
            exclude(f"{side}_overlap{suffix or '14'}", np.isin(ep, np.unique(ep[known])))
    return cut, np.flatnonzero(all_minutes), np.flatnonzero(pre), np.flatnonzero(valid), counts


def resolve(lab, ix, cut, horizon):
    """S'arrêter au changement de bloc même si une résolution postérieure existe ailleurs."""
    z = lab.iloc[ix]
    fill = z.fill_time.to_numpy()
    n = np.where(fill > 0, np.maximum(0, np.minimum(z.observed.to_numpy(), (cut - fill) // 60)), 0)
    d, code = outcome(
        n,
        z.first_target.to_numpy(np.int64),
        z.first_adverse.to_numpy(np.int64),
        z.priority.to_numpy(),
        horizon,
    )
    end = np.where(n > 0, fill + d * 60, -1)
    return np.where(n > 0, fill, -1), end, code


def sampled(ix, status):
    valid = ix[np.isin(status, (0, 1, 2))]
    return valid, valid[::60]


def quartiles(name, data):
    q = (
        np.quantile(data[np.isfinite(data)], [0.1, 0.5, 0.9])
        if np.isfinite(data).any()
        else [np.nan] * 3
    )
    return {f"{name}_p{k}": v for k, v in zip((10, 50, 90), q, strict=True)}


def summarize(key, t, ix, price, vol, fill, end, s):
    good = fill > 0
    valid = (s >= 0) & (s < 3)
    win = s == 1
    ep = groups(fill, end, win)
    # Regroupement par chevauchements transitifs de toutes les issues résolues.
    wet = groups(fill, end, valid)
    count = pd.Series(ep[win]).value_counts()
    if win.any():
        check((ep[win] >= 0).all(), "Succès sans épisode")
    episodes = [
        dict(
            **key,
            episode=k,
            positives=v,
            start=t[ix[ep == k]].min(),
            end=end[ep == k].max(),
            share=v / win.sum(),
        )
        for k, v in count.items()
    ]
    n = int(valid.sum())
    m = int(good.sum())
    unknown = ((s < 0) & good) | (s == 3)
    # Nombre maximal de fenêtres résolues simultanément ouvertes sur le bloc.
    peak = 0
    if n:
        departures = np.searchsorted(np.sort(end[valid]), fill[valid], side="right")
        peak = (np.arange(1, n + 1) - departures).max()
    row = dict(
        **key,
        start=t[ix[0]],
        end=t[ix[-1]],
        n=len(ix),
        available=m,
        unavailable=len(ix) - m,
        censored=int((good & (s < 0)).sum()),
        ambiguous=int((s == 3).sum()),
        expired=int((s == 0).sum()),
        adverse=int((s == 2).sum()),
        resolved=n,
        positives=int(win.sum()),
        rate=win.sum() / n if n else np.nan,
        min_rate=win.sum() / m if m else np.nan,
        max_rate=(win.sum() + unknown.sum()) / m if m else np.nan,
        groups=len(count),
        largest=int(count.max()) if len(count) else 0,
        windows=len(np.unique(wet[valid])),
        peak=peak,
        distinct_days=np.unique(t[ix] // DAY).size,
        vol_n=np.isfinite(vol[ix]).sum(),
        **quartiles("price", price[ix]),
        **quartiles("vol", vol[ix]),
    )
    check(row["resolved"] + row["censored"] + row["ambiguous"] == m, "Décomposition")
    return row, episodes, ep


def frozen(raw, params):
    if not np.isfinite(raw).all() or np.any((raw < -1e-5) | (raw > 1 + 1e-5)):
        raise ValueError("Score hors domaine")
    x = np.clip(raw.astype(float), 0.0, 1.0)
    if params is None or "fallback" in params:
        return x
    return expit(params["intercept"] + params["slope"] * logit(x.clip(1e-6, 1 - 1e-6)))


def transforms(key, selected, infer):
    """Contributions et fiabilité apparente sur l'échantillon effectivement retenu."""
    side, year = key["side"], key["year"]
    pos = np.searchsorted(infer, selected.i)
    np.testing.assert_array_equal(infer[pos], selected.i)
    y = selected.status.to_numpy() == 1
    rows, bins = [], []
    for seed in SEEDS:
        suffix = Path(str(year)) / str(seed)
        out = R / "scores" / suffix
        members = load(out / "index.json")["members"]
        params = load(out / "calibration.json")
        raw, scores = {}, {}
        for cat in CATEGORIES:
            for path in sorted((R / cat / suffix).glob("*.npy")):
                m = path.stem
                check(m not in scores and (m in params or m == "frequency"), m)
                x = np.load(path, mmap_mode="r", allow_pickle=False)
                check(x.shape == (len(infer), 2), path)
                v = x[pos, SIDES.index(side)].astype(float)
                a = None if m == "frequency" else params[m][side]
                if a is not None:
                    check(a["n"] == len(y) and a["positives"] == y.sum(), f"{path}, {side}")
                scores[m] = frozen(v, a)
                raw[m] = np.clip(v, 0.0, 1.0)
        check(set(scores) == set(params) | {"frequency"}, "Archives brutes incomplètes")
        for X in (raw, scores):
            X["consensus"] = sum(X[m] for m in members) / len(members)
        selected[f"raw_{seed}"] = raw["consensus"]
        selected[f"score_{seed}"] = scores["consensus"]
        for m, pred in scores.items():
            k = {**key, "seed": seed, "method": m}
            a = params[m][side] if m in params else {}
            x = raw[m]
            rows.append(
                dict(
                    **k,
                    member=int(m in members),
                    fallback=a.get("fallback"),
                    n=len(y),
                    positives=y.sum(),
                    raw_mean=x.mean(),
                    score_mean=pred.mean(),
                    raw_brier=np.mean((x - y) ** 2),
                    score_brier=np.mean((pred - y) ** 2),
                    logit_clips=((x < 1e-6) | (x > 1 - 1e-6)).sum() if "slope" in a else 0,
                    intercept=a.get("intercept"),
                    slope=a.get("slope"),
                    **quartiles("raw", x),
                    **quartiles("score", pred),
                )
            )
            for kind, p in (("raw", x), ("score", pred)):
                index = np.minimum((p * 10).astype(int), 9)
                for j in np.unique(index):
                    mask = index == j
                    bins.append(
                        dict(
                            **k,
                            kind=kind,
                            lower=j / 10,
                            n=mask.sum(),
                            mean=p[mask].mean(),
                            positives=y[mask].sum(),
                            rate=y[mask].mean(),
                        )
                    )
    return rows, bins


def measure():
    t, price, vol, labs = calendar()
    cfg = plan()
    store = {k: [] for k in OUTPUTS}
    for year in YEARS:
        split = load(R / f"splits/{year}.json")
        cut, every, pre, both, counts = purge(t, labs, year, cfg)
        store["purge"] += counts
        with np.load(R / f"splits/{year}.npz") as archive:
            np.testing.assert_array_equal(both, archive["cal"])
            infer, test = archive["infer"], archive["test"]
            np.testing.assert_array_equal(t[archive["tune"][0]], cut)
        check(t[test[-1]] < LIMIT and t[both[-1]] < cut and t[test[0]] > cut, "Borne temporelle")
        for side, lab in labs.items():
            key = {"year": year, "side": side}
            valid, keep = sampled(both, lab.status.to_numpy()[both])
            for phase in range(60):
                sample = valid[phase::60]
                y = lab.status.to_numpy()[sample] == 1
                store["phases"].append(
                    dict(**key, phase=phase, n=len(y), positives=y.sum(), rate=y.mean())
                )
            for stage, ix in [
                ("all", every),
                ("pre", pre),
                ("both", both),
                ("valid", valid),
                ("keep", keep),
                ("test", test),
            ]:
                stop = split["test"]["cutoff"] if stage == "test" else cut
                fill, end, s = resolve(lab, ix, stop, cfg["horizon"])
                if stage not in ("all", "test"):
                    np.testing.assert_array_equal(lab.status.to_numpy()[ix], s)
                    np.testing.assert_array_equal(lab.label_end.to_numpy()[ix], end)
                row, episodes, ep = summarize(dict(**key, stage=stage), t, ix, price, vol, fill, end, s)
                row["censored_cut"] = int(((s < 0) & (end == stop)).sum())
                row["censored_gap"] = row["censored"] - row["censored_cut"]
                check((end[s >= 0] < LIMIT).all(), "Résolution hors de l’historique autorisé")
                store["stages"].append(row)
                store["episodes"] += episodes
                if stage == "keep":
                    check(np.all(end < cut) and np.all(fill == t[ix] + 60), "Latence et résolution")
                    selected = pd.DataFrame(
                        dict(
                            **key,
                            i=ix,
                            decision_time=t[ix],
                            fill_time=fill,
                            label_end=end,
                            status=s,
                            episode=ep,
                            price=price[ix],
                            vol=vol[ix],
                        )
                    )
                    scores, bins = transforms(key, selected, infer)
                    store["transform"] += scores
                    store["bins"] += bins
                    store["keep"].extend(selected.to_dict(orient="records"))
                if stage in ("all", "both", "keep", "test"):
                    for group, mask in [
                        ("success", s == 1),
                        ("loss", s == 2),
                        ("expired", s == 0),
                        ("censored", (s < 0) & (fill > 0)),
                    ]:
                        z = ix[mask]
                        if z.size:
                            store["ranges"].append(
                                dict(
                                    **key,
                                    stage=stage,
                                    group=group,
                                    n=len(z),
                                    vol_n=np.isfinite(vol[z]).sum(),
                                    **quartiles("price", price[z]),
                                    **quartiles("vol", vol[z]),
                                    **quartiles("duration", (end[mask] - fill[mask]) / 60),
                                )
                            )
    for k, rows in store.items():
        csv(k, pd.DataFrame(rows))


def run(campaign):
    files = [R / "bars.parquet", Path("docs/v2_16000/protocole.json")]
    files += [R / f"labels/{side}.parquet" for side in SIDES]
    for year in YEARS:
        files.extend([R / f"splits/{year}.npz", R / f"splits/{year}.json"])
        for seed in SEEDS:
            suffix = Path(str(year)) / str(seed)
            files.extend([R / "scores" / suffix / x for x in ("index.json", "calibration.json")])
            for cat in CATEGORIES:
                files.extend(sorted((R / cat / suffix).glob("*.npy")))
    campaign.stage(
        "sampling", measure, inputs=inputs(files, []), outputs=[DEST / f"{k}.csv" for k in OUTPUTS]
    )


def main():
    from .calibration_holm import economics

    with Campaign(DEST) as campaign:
        run(campaign)
        economics(campaign)
    print(pd.read_csv(DEST / "stages.csv").query("stage == 'keep'").to_string(index=False))


if __name__ == "__main__":
    main()
