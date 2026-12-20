"""Audit autonome des comptes et des observations V3. Aucun appel d'entraînement."""

from pathlib import Path

import numpy as np
import pandas as pd

from vol25.core import epoch, save, sha
from vol25.v2.runner import Campaign

from .paths import IDS, PLAN, SEEDS, A, C, D, R, csv, ensure, read
from .review_ledger import accounts, eq, must
from .review_market import check_time, leak_checks, validate_targets, validate_time

OUT = A / "review"
P = A / "pilot"
Z = A / "sequential"
MAIN = A / "main"
APPS = ["multi", "multi_partial"]


def simulations():
    curves = []
    b = pd.read_parquet(
        R / "bars.parquet",
        columns=["time", "open", "high", "low", "close"],
        filters=[("time", "<", 1735689540)],
    )
    df = pd.DataFrame(accounts(b, drawdowns=curves))
    must(len(df) == 54 + 220 + 24, "Portefeuille absent")
    must(df.rules_checked.sum() == 54, "Contrôle des règles incomplet")
    csv(OUT / "accounts.csv", df)
    csv(OUT / "drawdowns.csv", pd.concat(curves))
    return df


def observations():
    b = pd.read_parquet(
        R / "bars.parquet",
        columns=["time", "open", "high", "low", "close"],
        filters=[("time", "<", 1735689540)],
    )
    csv(OUT / "units.csv", validate_time(b))
    csv(OUT / "targets.csv", validate_targets(b))
    save(OUT / "leaks.json", leak_checks())


def gate():
    marker = read(P / "validation.json")
    must(marker["valid"] and marker["protocol"] == sha(D / "GEL.sha256"), "Pilote")
    checkpoint = marker["resume"]
    must(
        any(r["pending"] for r in checkpoint) and any(r["positions"] for r in checkpoint),
        "Reprise manquante",
    )
    history = []
    for item in checkpoint:
        prefix = read(P / "resume" / f"{item['t']}.json")
        final = read(P / "resume" / f"restarted-{item['t']}.json")
        must(
            prefix["data"] == final["data"] and prefix["config"] == final["config"],
            "Empreinte de reprise",
        )
        must(
            prefix["state"]["last_time"] == item["t"]
            and not final["state"]["positions"]
            and not final["state"]["pending"],
            "Exposition de reprise",
        )
        must(item["identical"], "Reprise différente")
        ids = [o["order_id"] for o in final["history"]["orders"]]
        must(ids == list(range(1, len(ids) + 1)), "Ordre répété à la reprise")
        if history:
            must(final["history"] == history, "Résultats de reprise distincts")
        history = final["history"]
    marks = read(A / "batches/progress.json")
    must(len(set(marks["completed"])) == marks["total"] == 238, "Travaux CPU incomplets")
    workers = set()
    for job in marks["completed"]:
        report = read(A / "variants" / job / "report.json")
        workers.add(report["pid"])
        must((A / "batches" / job / ".checkpoints/simulate.json").exists(), "Point de reprise absent")
    times = read(A / "batches/timings.json")
    must(
        times["width"] <= times["allocation"]["cpus"] and times["queue"] <= 2 * times["width"],
        "Budget CPU",
    )
    size = read(A / "batches/mmap/size.json")
    d = pd.read_parquet(MAIN / "daily.parquet")
    for year, qty in size.items():
        hist = d.loc[d.fold < int(year)].groupby("policy").exposure.sum()
        weight = 0.25 if not hist.get("NI", 0) else min(1, max(0.25, 0.25 * hist.FI / hist.NI))
        eq(qty, weight, "Taille du témoin")
    return {
        "orders_restored": len(history["orders"]),
        "restarts": len(checkpoint),
        "jobs": len(marks["completed"]),
        "workers": len(workers),
        "width": times["width"],
        "queue": times["queue"],
    }


def sequential():
    x = pd.read_parquet(Z / "samples.parquet")
    g = x.groupby(["policy", "basket_id"])
    eq(g.hold.sum(), g.final_net.first() - g.opening_net.first(), "Récompenses de maintien")
    eq(g.terminal.sum(), 1, "Fin de trajectoire")
    d = pd.read_parquet(MAIN / "decisions.parquet").set_index(["t", "policy"])
    key = pd.MultiIndex.from_frame(x[["t", "policy"]])
    original = d.loc[key]
    must(original.alert, "Alerte absente")
    eq(x.opening_net, original.basket_net, "État du modèle")
    eq(x.p, original.p, "Prévision hors échantillon")
    holds = read(Z / "train.json")
    for job in holds:
        stop = epoch(f"{job['fold']}-01-01") - 43 * 86400
        must(
            stop == job["cut"] and job["last"] < stop and job["n"] == int((x.closed_at < stop).sum()),
            "Purge RL",
        )
        must(job["observations"] <= 8192, "Budget séquentiel")
    choices = 0
    for path in Z.glob("*/choices.parquet"):
        actions = pd.read_parquet(path)
        must(actions.chosen.isin(["CLOSE_ALL", "HOLD"]), "Action impossible")
        d = pd.read_parquet(path.parent / "decisions.parquet")
        eq(d.loc[d.alert & d.fold.isin([2023, 2024]), "t"], actions.t, "Calendrier des alertes")
        must(
            d.set_index("t").loc[actions.t, "action"].to_numpy() == actions.chosen.to_numpy(),
            "Action exécutée",
        )
        choices += len(actions)
    must(len(holds) == 10 and choices > 0, "Politique absente")
    irl = read(Z / "irl_recovery.json")
    must(
        irl["source"] == "synthetic_test" and irl["train"] == 1500 and irl["test"] == 500, "Origine IRL"
    )
    return {
        "trajectories": len(g),
        "alerts": len(x),
        "choices": choices,
        "fits": len(holds),
        "human": False,
    }


def forecasts():
    results = []
    for year in (2023, 2024):
        with np.load(A / f"models/common-{year}/bundle.npz", allow_pickle=False) as npz:
            t = npz["t"]
            for l, r in [("train", "valid"), ("valid", "cal"), ("cal", "tune")]:
                border = t[npz[r][0]]
                must(t[npz[l][-1]] + 40321 * 60 < border, "Purge temporelle")
                for k in ["known_at", "amp_known_at"]:
                    check_time(border, npz[k][npz[l]], True)
            must(t[npz["tune"][-1]] < epoch(f"{year}-01-01"), "Scores de réglage futurs")
            test_times = t[npz["test"]]
            must(t[-1] < epoch(f"{year + 1}-01-01"), "H4 future")
        for seed in SEEDS:
            root = A / f"models/{year}-{seed}"
            peers = pd.read_parquet(root / "neighbors.parquet")
            check_time(peers.t, peers.known_at, True)
            must(peers.ref_t < peers.known_at, "Référence non résolue")
            must(not peers.duplicated(["t", "method", "side", "group"]).any(), "Voisins répétés")
            ranking = read(root / "recherche.json")
            must(len(ranking) == 12, "Banques manquantes")
            precision = pd.read_parquet(root / "precision.parquet")
            scores = pd.read_parquet(root / "atelier.parquet")
            must(not scores.duplicated(["t", "method", "side"]).any(), "Prédictions répétées")
            eq(np.sort(scores.t.unique()), test_times, "Test incomplet")
            must(len(scores) == len(test_times) * 53 * 2, "Prédictions absentes")
            perf = read(root / "performance.json")
            row = {
                "year": year,
                "seed": seed,
                "peers": len(peers),
                "forecasts": len(scores),
                "banks": len(ranking),
                "mismatches": sum(j["set_changes"] for j in ranking),
            }
            for app in APPS:
                info = read(root / app / "training.json")
                must(info["checkpoint"] == sha(root / app / "weights.pt"), "Poids modifiés")
                must(
                    info["epoch"] == 1 + np.argmin([item["valid_bce"] for item in info["history"]]),
                    "Sélection interne",
                )
                must(len(info["history"]) <= 16, "Budget réseau")
                official = scores[scores.method == app].set_index(["t", "side"])
                row[app + "_card"] = info["card"]
                row[app + "_memory"] = info["memory"]
                row[app + "_rows_per_second"] = info["rows_per_second"]
                for dtype in ["FP32", "BF16"]:
                    p = precision.loc[(precision.method == app) & (precision.precision == dtype)]
                    index = pd.MultiIndex.from_frame(p[["t", "side"]])
                    ref = official.loc[index]
                    eq(ref.raw, p.cpu64, "Score publié")
                    eq(ref.probability, p.p_cpu64, "Calibration publiée")
                    eq(ref.signal, p.signal_cpu64, "Décision publiée")
                    eq(p.changed, p.signal_gpu != p.signal_cpu64, "Changement de signal")
                    changed = p.loc[p.changed, "t"].nunique()
                    must(changed == perf[app][dtype]["decision_changes"], "Décompte des changements")
                    row[app + "_" + dtype] = changed
            results.append(row)
    csv(OUT / "models.csv", pd.DataFrame(results))


def verify_results():
    gate_status = gate()
    rl = sequential()
    account = pd.read_csv(OUT / "accounts.csv")
    dd = pd.read_csv(OUT / "drawdowns.csv")
    scores = pd.read_csv(OUT / "models.csv")
    eq(dd.drawdown, dd.drawdown_calendar, "Repli calendaire")
    ledger = pd.read_csv(C / "portefeuilles_journaliers.csv")
    df = ledger.pivot(index="day", columns="policy", values="net")
    must(set(df.columns) == set(IDS) and not df.isna().any(axis=None), "Portefeuille manquant")
    complete = ledger.groupby("day").complete.all()
    coef = read(PLAN)["primary_contrasts"]
    effects = {}
    for name, terms in coef.items():
        effects[name] = float(sum(df.loc[complete, k].mean() * v for k, v in terms.items()))
    contrasts = C / "contrastes.csv"
    if contrasts.exists():
        exported = pd.read_csv(contrasts)
        official = exported.loc[
            exported.family.eq("primary") & exported.block.eq(56) & exported["sample"].eq("all")
        ].set_index("contrast")
        must(len(official) == 3, "Contrastes incomplets")
        for name, value in effects.items():
            eq(official.loc[name, "effect"], value, "Contraste exporté")
    primary = account.loc[account.scenario == "main"].set_index("policy")
    eq(primary.net, df.sum()[primary.index], "Concordance des exports")
    summary = {
        "valid": True,
        "policies": len(account),
        "order_checks": int(account.orders.sum()),
        "total_decisions": int(account.decisions.sum()),
        "actions_checked": int(account.loc[account.rules_checked, "decisions"].sum()),
        "worst_error": float(account.error.max()),
        "calendar_corrections": int((dd.delta > 1e-6).sum()),
        "primary_orders": int(primary.orders.sum()),
        "primary_lines": int(primary.lines.sum()),
        "primary_baskets": int(primary.baskets.sum()),
        "primary_transitions": int(primary.transitions.sum()),
        "primary_decisions": int(primary.decisions.sum()),
        "complete_days": int(complete.sum()),
        "effects": effects,
        "targets": int(pd.read_csv(OUT / "targets.csv").total.sum()),
        "units": len(pd.read_csv(OUT / "units.csv")),
        "forecasts": int(scores.forecasts.sum()),
        "peers": int(scores.peers.sum()),
        "fp32": int(scores[[k for k in scores if k.endswith("FP32")]].sum().sum()),
        "bf16": int(scores[[k for k in scores if k.endswith("BF16")]].sum().sum()),
        "resume": gate_status,
        "sequential": rl,
        "leaks": read(OUT / "leaks.json"),
    }
    save(OUT / "results.json", summary)
    return summary


def run():
    ensure()
    sources = [
        Path(__file__),
        Path(__file__).with_name("review_ledger.py"),
        D / "GEL.sha256",
    ]
    with Campaign(OUT) as c:
        c.stage(
            "clock",
            observations,
            inputs=[
                Path(__file__).with_name("review_market.py"),
                *sources,
                R / "bars.parquet",
                A / "data/features.parquet",
                A / "market/labels.parquet",
                A / "data/marks.csv",
                P / "future.csv",
            ],
            outputs=[OUT / k for k in ["leaks.json", "targets.csv", "units.csv"]],
        )
        c.stage(
            "forecasts",
            forecasts,
            inputs=[
                *sources,
                *[A / f"models/common-{y}/bundle.npz" for y in (2023, 2024)],
                *[A / f"models/{year}-{s}" for year in (2023, 2024) for s in SEEDS],
            ],
            outputs=[OUT / "models.csv"],
        )
        c.stage(
            "cash",
            simulations,
            inputs=[
                *sources,
                R / "bars.parquet",
                MAIN,
                *P.glob("*.parquet"),
                P / "isolated",
                Z,
                A / "variants",
            ],
            outputs=[OUT / "accounts.csv", OUT / "drawdowns.csv"],
        )
        try:
            return verify_results()
        except Exception as err:
            save(OUT / "results.json", {"valid": False, "error": str(err)})
            raise


if __name__ == "__main__":
    print(run())
