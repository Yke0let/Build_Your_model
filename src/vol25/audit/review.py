"""Revue V2.2 hors ligne. Ni ajustement, ni accès au flux réservé, ni import du moteur de trading."""

import base64
import gzip
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from vol25.core import atomic, epoch, sha
from vol25.rules import signals as original_rules
from vol25.v2.runner import Campaign

from .common import LIMIT, WEB, A, R, load
from .review_kernel import (
    FEE,
    LEVEL,
    LIMIT_M1,
    check_paths,
    confirmations,
)

OUT = A / "review"
BARS = R / "bars.parquet"
ARCHIVES = A / "checks/archives.json"
PLAN = Path("docs/v2_16000/protocole.json")
KEYS = [(y, s) for y in (2023, 2024) for s in (42, 137)]
OHLC = ["open", "high", "low", "close"]
SIDES = ("down", "up")
COLUMNS = [
    "decision_time",
    "fill_time",
    "observed",
    "first_target",
    "first_adverse",
    "priority",
    "status",
    "label_end",
    "episode",
    "duration",
]
REASONS = ("boundary", "horizon", "gap", "target", "trailing", "stop", "policy", "reverse", "model")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def equal(actual, expected, name):
    np.testing.assert_array_equal(actual, expected, err_msg=name)


def save_csv(name, rows):
    atomic(OUT / (name + ".csv"), lambda p: pd.DataFrame(rows).to_csv(p, index=False))


def cents(x):
    value = np.asarray(x, dtype=float) * 100
    np.testing.assert_allclose(value, np.rint(value), rtol=0, atol=1e-6)
    return np.rint(value).astype(np.int64)


def action(score, limits):
    """Deux seuils stricts. À égalité entre deux seuils actifs, aucun ordre."""
    left, right = score.T
    active_left = left > limits[0]
    active_right = right > limits[1]
    sell = active_left & (~active_right | (left > right))
    buy = active_right & (~active_left | (right > left))
    return buy.astype(np.int8) - sell.astype(np.int8)


def transform(raw, model):
    out = raw.copy()
    for j, s in enumerate(SIDES):
        param = model.get(s, {})
        if "slope" in param:
            x = logit(np.clip(raw[:, j], 1e-6, 1 - 1e-6))
            out[:, j] = expit(param["intercept"] + param["slope"] * x)
    return out


def decision_tape(t, sig, entries, origins=None):
    """Déduire l'éligibilité depuis les seuls intervalles occupés, sans moteur V2."""
    active = np.flatnonzero(sig)
    seen = entries.decision.to_numpy()
    closed = entries.b.to_numpy()
    require(np.all(seen[1:] > closed[:-1]), "Position double")
    prev = np.searchsorted(seen, active, side="left") - 1
    blocked_until = np.r_[-1, closed][prev + 1]
    busy = active <= blocked_until
    stale = (
        np.zeros(len(active), bool) if origins is None else (~busy) & (origins[active] <= blocked_until)
    )
    last = active + 2 >= len(t)
    hole = (~last) & (t[np.minimum(active + 2, len(t) - 1)] != t[active] + 120)
    free = ~(busy | stale)
    reject = free & (last | hole)
    good = active[free & ~reject]
    equal(good, seen, "Entrées identifiées")
    equal(sig[good], entries.side, "Sens remplis")
    trigger = good if origins is None else origins[good]
    equal(t[trigger] + 60, entries.trigger_time, "Déclenchement")
    return {
        "alerts": len(active),
        "occupied": busy.sum(),
        "stale": stale.sum(),
        "rejected": reject.sum(),
        "rejected_gap": (free & hole).sum(),
        "rejected_end": (free & last).sum(),
        "trades": len(good),
    }, active[reject]


def signed_scores(key, meta, signals, dec, trades, raw_to_test, raw_to_tune, rules):
    y, s = key
    suffix = Path(str(y)) / str(s)
    src = R / "scores" / suffix
    results = []
    examples = []
    members = meta["members"]
    voters = members + meta["neighbors"]
    models = meta["cal"]
    thresholds = meta["th"]
    q = load(PLAN)["alert_quantile"]
    need = np.r_[raw_to_tune, raw_to_test]
    n = len(raw_to_tune)
    vals = {}
    total = np.zeros((len(need), 2))
    for family in ("tab", "neural", "witness"):
        for file in sorted((R / family / suffix).glob("*.npy")):
            k = file.stem
            require(k not in vals and str(file) == meta["sources"][k], f"Source {k}")
            raw = np.asarray(np.load(file, mmap_mode="r")[need], float)
            require(np.isfinite(raw).all() and np.all((raw >= -1e-5) & (raw < 1.00001)), k)
            raw = np.clip(raw, 0, 1)
            if k in members:
                total += raw
            vals[k] = transform(raw, models.get(k, {}))
    vals["consensus"] = sum(vals[name] for name in members) / len(members)
    vals["common_threshold"] = vals["consensus"]
    vals["with_neighbors"] = sum(vals[name] for name in voters) / len(voters)
    vals["uncalibrated"] = total / len(members)
    require(set(vals) == set(thresholds) and len(vals) == 35, "Méthodes numériques")
    equal(vals["consensus"][n:], dec[["down", "up"]], "Valeurs du consensus")
    for method in signals:
        base = {"year": y, "seed": s, "method": method, "rows": len(dec)}
        stored = signals[method].to_numpy()
        if method in vals:
            v = vals[method]
            prep, score = v[:n], v[n:]
            lim = np.array(thresholds[method], float)
            reference = np.quantile(prep, q, axis=0)
            if method == "common_threshold":
                reference[:] = np.quantile(prep.max(axis=1), q)
            equal(lim, reference, method + " seuil antérieur")
            replay = action(score, lim)
            single = np.load(src / "probabilities" / (method + ".npy"))
            equal(score.astype(np.float32), single, method + " probabilité stockée")
            altered = action(single.astype(float), lim)
            changed = np.flatnonzero(altered != stored)
            actual = trades.loc[trades.name.eq(method), "decision"].to_numpy()
            diff_filled = np.intersect1d(changed, actual)
            active = score > lim
            base.update(
                down=float(lim[0]),
                up=float(lim[1]),
                double_active=active.all(1).sum(),
                score_ties=(active.all(1) & (score[:, 0] == score[:, 1])).sum(),
                threshold_ties=(score == lim).any(1).sum(),
                float32_error=np.max(np.abs(score - single)),
                float32_changed=len(changed),
                rounded_both_changed=np.count_nonzero(action(single, lim.astype(np.float32)) != stored),
                float32_filled=len(diff_filled),
            )
            for i in np.union1d(diff_filled, changed[:50]):
                examples.append(
                    {
                        "year": y,
                        "seed": s,
                        "method": method,
                        "i": i,
                        "g": int(dec.i.iat[i]),
                        "decision_time": int(dec.decision_time.iat[i]),
                        "down": score[i, 0],
                        "up": score[i, 1],
                        "rounded_down": float(single[i, 0]),
                        "rounded_up": float(single[i, 1]),
                        "threshold_down": lim[0],
                        "threshold_up": lim[1],
                        "signal": stored[i],
                        "rounded_signal": altered[i],
                        "filled": int(i in diff_filled),
                    }
                )
        elif method == "abstain":
            replay = np.zeros(len(dec), np.int8)
        else:
            replay = rules[method.removeprefix("rule_")].to_numpy()
        base.update(alarms=np.count_nonzero(stored), delta=np.count_nonzero(replay != stored))
        equal(replay, stored, f"{y}/{s}/{method}")
        results.append(base)
    require(len(results) == 46, "46 méthodes attendues")
    return results, examples


def actions(year, seed, meta, t, p, signals, trades, portfolio):
    key = f"{year}-{seed}"
    wrapped = (WEB / "data" / f"signals-{key}.js").read_bytes()
    require(wrapped.startswith(f'put("signals-{key}","'.encode()), key)
    content = gzip.decompress(base64.b64decode(wrapped.split(b'"')[3], validate=True))
    values = np.frombuffer(content, np.int8).reshape(len(meta["signals"]), len(t))
    result = pd.read_parquet(portfolio / "results.parquet").set_index("name")
    require(set(result.index) == set(meta["signals"]) and len(result) == 105, "Scénarios")
    anchors = pd.read_parquet(portfolio / "rl_actions.parquet")
    base = signals.consensus.to_numpy()
    fixed = np.zeros_like(base)
    accepted = trades.loc[trades.name.eq("consensus")]
    fixed[accepted.decision] = accepted.side
    summary = []
    refused = []
    for name, sig in zip(meta["signals"], values, strict=True):
        origins = None
        if name in signals:
            expected = signals[name].to_numpy()
        elif name.startswith("fixed_"):
            expected = fixed
        elif name.startswith("entry_"):
            if name == "entry_pullback":
                width, k = 0, 1
            else:
                _, unit, number = name.split("_")
                width, k = 240 if unit == "H4" else int(unit[1:]), int(number)
            expected, origins = confirmations(t, p, base, width, k)
        elif name.startswith("shift_"):
            delay = int(name[6:-1]) * 86400
            expected = pd.Series(base, index=t).reindex(t - delay, fill_value=0).to_numpy()
        elif name in ("portfolio_dqn", "portfolio_ppo"):
            col = name[10:] + "_flat"
            expected = anchors.set_index("decision_time")[col].reindex(t + 60, fill_value=0).to_numpy()
        elif name == "portfolio_selected" and meta["selected"] == "abstain":
            expected = np.zeros_like(base)
        elif name.startswith("portfolio_"):
            expected = base
        else:
            raise ValueError(name)
        equal(sig, expected, "Carte des signaux " + name)
        current = trades[trades.name.eq(name)]
        counts, rejected = decision_tape(t, sig, current, origins)
        observed = result.loc[name]
        require(counts["rejected"] == observed.rejected and counts["trades"] == observed.trades, name)
        require(observed.cost == FEE / 100 and observed.days == (366 if year == 2024 else 365), name)
        net = cents(current.net).sum()
        gross = cents(current.gross).sum()
        require(net == cents(observed.net) and gross == cents(observed.gross), name)
        summary.append(
            dict(
                year=year,
                seed=seed,
                name=name,
                rows=len(t),
                **counts,
                gaps=current.reason.eq("gap").sum(),
                boundary=current.reason.eq("boundary").sum(),
                gross=gross / 100,
                fee=FEE * len(current) / 100,
                net=net / 100,
            )
        )
        for j in rejected:
            refused.append(
                {
                    "year": year,
                    "seed": seed,
                    "name": name,
                    "i": j,
                    "decision_time": t[j] + 60,
                    "side": sig[j],
                    "trigger_time": t[j if origins is None else origins[j]] + 60,
                    "reason": "gap" if j + 2 < len(t) else "boundary",
                }
            )
    return summary, refused


def fill_check(year, seed, t, p, trades, meta):
    rows = trades.copy()
    reference = pd.read_parquet(
        A / "accounts/trades.parquet", filters=[("year", "=", year), ("seed", "=", seed)]
    ).reset_index(drop=True)
    equal(reference.id, [f"{year}-{seed}-{i}" for i in range(len(rows))], "Identifiants")
    pd.testing.assert_frame_equal(reference[rows.columns], rows, check_dtype=False)
    equal(t[rows.decision] + 60, rows.decision_time, "Horloge de décision")
    equal(rows.decision + 2, rows.a, "Latence sur indices")
    equal(t[rows.a], rows.fill_time, "Remplissage")
    equal(rows.trigger_time + rows.delay_minutes * 60, rows.fill_time, "Délai depuis alerte")
    equal(rows.decision_time + 60, rows.fill_time, "Latence en temps réel")
    equal(rows.bars * 60, rows.exit_time - rows.fill_time, "Durée")
    equal(cents(rows.entry_price), p[rows.a, 0], "Prix à l’ouverture")
    equal((cents(rows.exit_price) - cents(rows.entry_price)) * rows.side, cents(rows.gross), "Brut")
    equal(cents(rows.gross) - cents(rows.net), FEE, "Débit unique")
    require((rows.exit_time < LIMIT).all(), "Borne de liquidation")
    equal(
        np.where(rows.order >= 0, t[rows.order] + 60, -1), rows.exit_decision_time, "Signal de clôture"
    )
    by_order = rows.reason.isin(["policy", "reverse", "model"])
    equal(
        rows.loc[by_order, "exit_decision_time"] + 60,
        rows.loc[by_order, "exit_time"],
        "Latence de sortie",
    )
    records = rows[["a", "b", "side", "exit_time"]].copy()
    records["reason"] = [REASONS.index(k) for k in rows.reason]
    kind = rows.name.str.replace(r"^(fixed|portfolio)_", "", regex=True).replace(
        "selected", meta["selected"]
    )
    expected = check_paths(
        t,
        p,
        records.to_numpy(dtype=np.int64),
        REASONS,
        kind.eq("trailing").to_numpy(),
        kind.isin(["target", "target_high"]).to_numpy(),
        np.where(kind == "time24", 1441, LIMIT_M1),
    )
    equal(expected[:, :5], cents(rows[["gross", "net", "mfe", "mae", "drawdown"]]), "Trajectoire")
    equal(expected[:, 5:], rows[["first", "first_target", "ambiguous"]], "Franchissement")
    equal(reference.crossed, expected[:, 2] > LEVEL, "Cible")
    equal(reference.realized, expected[:, 1] > LEVEL, "Résultat")
    equal(cents(rows.given_back), expected[:, 2] - expected[:, 0], "Rendu")


def run_fold(key):
    year, seed = key
    suffix = Path(str(year)) / str(seed)
    folder = R / "scores" / suffix
    portfolio = R / "portfolio" / suffix
    meta = load(A / f"assets/{year}-{seed}.json")
    for k, file in [("cal", "calibration"), ("th", "thresholds")]:
        require(meta[k] == load(folder / (file + ".json")), "Métadonnée " + k)
    source = load(folder / "index.json")
    for k in ("members", "neighbors", "methods"):
        require(meta[k] == source[k], "Composition " + k)
    require(meta["selected"] == load(portfolio / "simple.json")["selected"], "Sortie simple")
    dec = pd.read_parquet(folder / "decisions.parquet")
    sig = pd.read_parquet(folder / "signals.parquet")
    tr = pd.read_parquet(portfolio / "trades.parquet")
    equal(dec.signal, sig.consensus, "Décision gelée")
    equal(dec.available_at, dec.decision_time, "Disponibilité")
    for j, side in enumerate(SIDES):
        equal(dec["threshold_" + side], meta["th"]["consensus"][j], "Seuil gelé")
    start = epoch(f"{year}-01-01")
    end = min(epoch(f"{year + 1}-01-01"), LIMIT)
    candles = pd.read_parquet(BARS, columns=["time", *OHLC], filters=[("time", "<", end - 60)])
    rules = original_rules(candles)
    with np.load(R / f"splits/{year}.npz") as z:
        test, tune, infer, cal = (z[k] for k in ("test", "tune", "infer", "cal"))
    equal(dec.i, test, "Indices de décision")
    equal(
        candles.time.to_numpy()[tune[0]] + 60, source["thresholds_start"], "Seuil connu antérieurement"
    )
    require(cal[-1] < tune[0] and tune[-1] < test[0] and test[-1] == len(candles) - 1, "Fuite de seuil")
    test_pos = np.searchsorted(infer, test)
    tune_pos = np.searchsorted(infer, tune)
    equal(infer[test_pos], test, "Alignement test")
    equal(infer[tune_pos], tune, "Alignement seuils")
    candles = candles.iloc[test]
    rules = rules.iloc[test]
    t = candles.time.to_numpy(np.int64)
    require(
        t[0] + 60 == start and t[-1] + 60 < end and np.all(t % 60 == 0) and np.all(np.diff(t) > 0),
        "Calendrier",
    )
    equal(t + 60, dec.decision_time, "Clôtures M1")
    p = cents(candles[OHLC])
    fill_check(year, seed, t, p, tr, meta)
    decisions, rejections = actions(year, seed, meta, t, p, sig, tr, portfolio)
    parity, rounding = signed_scores(key, meta, sig, dec, tr, test_pos, tune_pos, rules)
    print(f"Validation {key} / {len(dec)} minutes / {len(tr)} positions", flush=True)
    return decisions, rejections, parity, rounding


def folds():
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as pool:
        output = list(pool.map(run_fold, KEYS))
    for j, k in enumerate(("decisions", "rejections", "parity", "rounding")):
        save_csv(k, [r for block in output for r in block[j]])


def checked_folds():
    snapshots = load(ARCHIVES)
    asset_manifest = A / "asset_runs/.checkpoints/data.json"
    archive = [PLAN, BARS, Path("src/vol25/rules.py")]
    web_files = []
    for y, s in KEYS:
        fold = f"{y}-{s}"
        suffix = Path(str(y)) / str(s)
        web_files.extend([WEB / f"data/signals-{fold}.js", A / f"assets/{fold}.json"])
        archive.append(R / f"splits/{y}.npz")
        for category in ("scores", "portfolio"):
            root = R / category / suffix
            files = (
                [
                    "index.json",
                    "thresholds.json",
                    "calibration.json",
                    "decisions.parquet",
                    "signals.parquet",
                ]
                if category == "scores"
                else ["simple.json", "trades.parquet", "results.parquet", "rl_actions.parquet"]
            )
            archive.extend(root / k for k in files)
        archive.extend((R / "scores" / suffix / "probabilities").glob("*.npy"))
        for category in ("neural", "tab", "witness"):
            archive.extend((R / category / suffix).glob("*.npy"))
    sealed = load(asset_manifest)["outputs"]
    for file in set(archive + web_files):
        digest = (sealed if file in web_files else snapshots).get(str(file))
        require(digest and sha(file) == digest, "Empreinte " + str(file))
    return [*set(archive), *web_files, asset_manifest, A / "accounts/trades.parquet"]


CODE = [
    Path(__file__),
    Path(__file__).with_name("review_kernel.py"),
    Path(__file__).with_name("common.py"),
    ARCHIVES,
]


def main():
    with Campaign(OUT) as c:
        c.stage(
            "scores",
            folds,
            inputs=CODE + checked_folds(),
            outputs=[OUT / (f + ".csv") for f in ["decisions", "rejections", "parity", "rounding"]],
        )


if __name__ == "__main__":
    main()
