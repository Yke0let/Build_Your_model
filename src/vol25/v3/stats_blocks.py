"""Contrastes en calendrier UTC. Les journées incomplètes gardent leur place avec un poids nul."""

import json

import numpy as np
import pandas as pd

from vol25.core import save

from .paths import IDS, LIMIT, PLAN, VIDEO, A, C, csv, read

DAY = 86400
DRAWS = 20_000
S = A / "stats"
MAIN = A / "main"


def specs():
    primary = read(PLAN)["primary_contrasts"]
    pairs = [("FI", "SI"), ("FM", "SM"), ("SI", "SM"), ("FI", "FM")]
    pairs += [(a + b, "N" + b) for b in "IME" for a in "SF"]
    pairs += [(a + x, a + y) for a in "SFN" for x, y in [("I", "E"), ("E", "M")]]
    return primary | {left + "-" + right: {left: 1, right: -1} for left, right in pairs}


def independent(x):
    a = x["FI"] - x["SI"]
    b = x["FM"] - x["SM"]
    c = x["SI"] - x["SM"]
    d = x["FI"] - x["FM"]
    return (a + b) / 2, (c + d) / 2, d - c


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    out = np.full(len(p), np.nan)
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return out


def circular(x, block, draws=DRAWS, seed=42):
    """Sommes des mêmes blocs pour toutes les colonnes, y compris les dénominateurs.
    Le dernier bloc est tronqué pour conserver exactement n jours calendaires.
    """
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    n, k = x.shape
    if not 1 <= block <= n or not np.isfinite(x).all():
        raise ValueError("Blocs ou valeurs invalides")
    prefix = np.vstack([np.zeros((1, k)), np.cumsum(np.concatenate((x, x[:block])), axis=0)])
    q, r = divmod(n, block)
    rng = np.random.default_rng(seed)
    out = np.empty((draws, k))
    for offset in range(0, draws, 512):
        ix = slice(offset, min(draws, offset + 512))
        starts = rng.integers(n, size=(ix.stop - offset, q + int(r > 0)))
        full = starts[:, :q]
        out[ix] = (prefix[full + block] - prefix[full]).sum(axis=1)
        if r:
            out[ix] += prefix[starts[:, -1] + r] - prefix[starts[:, -1]]
    return out


def intervals(boot, effect):
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    delta = abs(boot - effect)
    p = (1 + (delta >= abs(effect) - 1e-10).sum(axis=0)) / (1 + len(boot))
    return lo, hi, p


def wide(daily, field):
    return daily.pivot(index="day", columns="policy", values=field).reindex(columns=IDS)


def audit_daily(d):
    if set(d.policy) != set(IDS) or d.duplicated(["policy", "day"]).any():
        raise ValueError("Grille incomplète ou dupliquée")
    if "status" in d and not d.status.isin(["simulé", "simulé à plat"]).all():
        raise ValueError("Portefeuille indisponible")
    x = wide(d, "net")
    if (
        x.isna().any().any()
        or not np.isfinite(x).all().all()
        or not (np.diff(x.index) == DAY).all()
        or x.index.max() >= LIMIT
        or (x.index % DAY).any()
    ):
        raise ValueError("Calendrier absent, incomplet ou hors période")
    if (wide(d, "minutes").nunique(axis=1) != 1).any() or not (d.complete == d.minutes.eq(1440)).all():
        raise ValueError("Disponibilités incohérentes")
    start = wide(d, "start_value")
    end = wide(d, "end_value")
    for a, b in (
        (start.iloc[0], 0),
        (start.iloc[1:], end.iloc[:-1]),
        (end - start, x),
        (d.net, d.realized + d.latent),
        (x.sum(), end.iloc[-1] - start.iloc[0]),
    ):
        np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-11)
    return x


def calendar(d, b):
    z = (
        d.loc[d.policy == IDS[0], ["day", "date", "complete", "minutes"]]
        .sort_values("day")
        .set_index("day")
    )
    ts = z.index.to_numpy()
    z["video"] = (ts < VIDEO[1]) & (ts + DAY > VIDEO[0])
    hit = b[(b.fill_time < VIDEO[1]) & (b.exit_time >= VIDEO[0])]
    z["crossing"] = False
    for r in hit.itertuples():
        z.loc[(ts <= r.exit_time) & (ts + DAY > r.fill_time), "crossing"] = True
    z["all"] = z.complete
    z["outside"] = z.complete & ~z.video & ~z.crossing
    return z


def divergence(decisions, W, index):
    wide = decisions.pivot(index="t", columns="policy", values="action").reindex(columns=IDS)
    if wide.loc[wide.index % 14400 == 0].isna().any().any():
        raise ValueError("Absence de décision ordinaire")
    # Une réévaluation sans ordre n'est pas une divergence si l'autre scénario est resté à plat.
    data = wide.fillna("WAIT").to_numpy()
    dif = np.zeros((len(data), W.shape[1]), bool)
    for action in np.unique(data):
        dif |= ((data == action) @ W) != 0
    return (
        pd.DataFrame(dif, index=wide.index // DAY * DAY)
        .groupby(level=0)
        .any()
        .reindex(index, fill_value=False)
    )


def verdict(row):
    if row["divergent_days"] == 0 or row["nonzero_days"] == 0:
        return "non identifiable"
    if row["divergent_days"] < 10 or row["days"] < 8 * row["block"]:
        return "effectif insuffisant"
    if row["lo"] <= 0 <= row["hi"] or row["p_holm"] >= 0.05:
        return "indéterminé"
    return "écart positif" if row["effect"] > 0 else "écart négatif"


def contrasts(d, cal, dec, draws=DRAWS):
    x = audit_daily(d)
    registry = specs()
    W = pd.DataFrame(registry).reindex(index=IDS).fillna(0.0).to_numpy()
    effects = x.to_numpy() @ W
    np.testing.assert_allclose(effects[:, :3], np.column_stack(independent(x)), atol=1e-8)
    dif = divergence(dec, W, x.index)
    records = []
    for sample in ("all", "outside"):
        ok = cal[sample].to_numpy()
        xx = effects[ok]
        est = xx.mean(0)
        dd = wide(d, "drawdown").loc[ok].max().to_numpy() @ W
        exposure = wide(d, "exposure").loc[ok].sum().to_numpy() @ W
        diff = dif[ok].sum().to_numpy()
        for block in (56, 28, 84):
            raw = circular(np.column_stack((ok, x.to_numpy() * ok[:, None])), block, draws)
            boot = raw[:, 1:] @ W / raw[:, 0, None]
            lo, hi, p = intervals(boot, est)
            adj = np.r_[holm(p[:3]), holm(p[3:])]
            for j, (name, spec) in enumerate(registry.items()):
                row = {
                    "contrast": name,
                    "coefficients": json.dumps(spec),
                    "sample": sample,
                    "family": "primary" if j < 3 else "secondary",
                    "block": block,
                    "days": int(ok.sum()),
                    "divergent_days": int(diff[j]),
                    "effect": est[j],
                    "lo": lo[j],
                    "hi": hi[j],
                    "p": p[j],
                    "p_holm": adj[j],
                    "drawdown_delta": dd[j],
                    "exposure_delta": exposure[j],
                    "nonzero_days": int((abs(xx[:, j]) > 1e-7).sum()),
                    "start": cal.loc[ok, "date"].iloc[0],
                    "end": cal.loc[ok, "date"].iloc[-1],
                    "seed": 42,
                    "draws": draws,
                    "confirmatory": bool(j < 3 and sample == "all" and block == 56),
                }
                records.append(row | {"conclusion": verdict(row)})
    return pd.DataFrame(records)


def covariates(d, cal, dec, b):
    rows = []
    for policy in IDS:
        z = d[d.policy == policy].sort_values("day")
        dz = dec[dec.policy == policy]
        bp = b[b.policy == policy]
        inv = set(
            pd.read_parquet(
                MAIN / "lines.parquet",
                columns=["basket_id"],
                filters=[("policy", "=", policy), ("action", "=", "REVERSE")],
            ).basket_id
        )
        for sample in ["all", "outside", "continuous", "incomplete"]:
            mask = (
                cal[sample]
                if sample in cal
                else (np.ones(len(cal), bool) if sample == "continuous" else ~cal.complete)
            )
            vals = z.loc[mask.to_numpy() if isinstance(mask, pd.Series) else mask]
            t = dz[(dz.t // DAY * DAY).isin(vals.day)]
            bb = bp[(bp.fill_time // DAY * DAY).isin(vals.day)]
            if not len(vals):
                continue
            pos = vals.net[vals.net > 0]
            rows.append(
                {
                    "policy": policy,
                    "sample": sample,
                    "days": len(vals),
                    "net": vals.net.sum(),
                    "per_day": vals.net.mean(),
                    "gross": vals.net.sum() + vals.fees.sum(),
                    "active": (vals.exposure > 0).sum(),
                    "complete": int(vals.complete.sum()),
                    "fees": vals.fees.sum(),
                    "drawdown": vals.drawdown.max(),
                    "exposure": vals.exposure.sum(),
                    "worst": vals.net.min(),
                    "top5_share": pos.nlargest(5).sum() / pos.sum() if len(pos) else None,
                    "net_ex_top5": vals.net.sum() - pos.nlargest(5).sum(),
                    "baskets": len(bb),
                    "adds": t.action.str.startswith("ADD").sum(),
                    "alerts": t.alert.sum(),
                    "candidates": t.candidate.sum(),
                    "valid": t.can_add.sum(),
                    "filter_missing": (t.can_add & t.p.isna()).sum(),
                    "filter_fails": (t.can_add & t.p.le(0.33)).sum(),
                    "reverse": t.action.eq("REVERSE").sum(),
                    "losing_reverse": (bb.basket_id.isin(inv) & (bb.net <= 0)).sum(),
                }
            )
    return pd.DataFrame(rows)


def validate():
    import csv as reader
    from math import fsum

    # Deuxième calcul indépendant, sur des montants de fin et début de journée lus en texte.
    raw = {}
    with (C / "portefeuilles_journaliers.csv").open(encoding="utf8") as f:
        for row in reader.DictReader(f):
            if row["complete"] == "True":
                raw.setdefault(row["date"], {})[row["policy"]] = float(row["end_value"]) - float(
                    row["start_value"]
                )
    obs = np.array([independent(d) for d in raw.values()])
    n = len(obs)
    result = {}
    df = pd.read_csv(C / "contrastes.csv")
    for j, key in enumerate(read(PLAN)["primary_contrasts"]):
        effect = fsum(obs[:, j]) / n
        select = df[(df["sample"] == "all") & (df["contrast"] == key)]
        assert len(select) == 3 and (select.days == n).all()
        np.testing.assert_allclose(select.effect, effect, atol=1e-9)
        result[key] = effect
    return {"days": n, "effect": result}


def main():
    d = pd.read_csv(C / "portefeuilles_journaliers.csv")
    p = pd.read_parquet(MAIN / "daily.parquet")
    pd.testing.assert_frame_equal(d[p.columns], p, check_dtype=False, atol=1e-8)
    b = pd.read_parquet(MAIN / "baskets.parquet")
    dec = pd.read_parquet(MAIN / "decisions.parquet")
    cal = calendar(d, b)
    result = contrasts(d, cal, dec)
    csv(C / "calendrier.csv", cal.reset_index())
    csv(C / "contrastes.csv", result)
    csv(C / "niveaux.csv", covariates(d, cal, dec, b))
    save(S / "controle.json", validate())
