"""Apprentissage hors ligne limité à l'arrêt d'un panier sur alerte admissible."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from vol25.core import atomic, epoch, save, table
from vol25.v2.portfolio_irl import recovery
from vol25.v2.runner import Campaign

from . import engine as e
from .grid import M, audit
from .paths import SEEDS, A, C, D, R, authorize, bars, csv

Z = A / "sequential"
YEARS = [2023, 2024]
UNIT = 8000.0
FEATURES = [
    "p",
    "edge",
    "slope60",
    "slope240",
    "slope24",
    "scale",
    "exposure",
    "age",
    "basket_net",
    "drawdown",
    "lower",
    "side",
]
METHODS = ["arrêt", "DQN", "PPO", "hiérarchie"]


def features(r):
    d = r["side"]
    x = [
        r["p"],
        (r["edge"] or 0) / UNIT,
        d * r["move60"] / UNIT,
        d * r["move240"] / UNIT,
        d * r["momentum"] / UNIT,
        r["scale"] / UNIT,
        r["exposure"],
        r["age"] / 1440,
        r["basket_net"] / UNIT,
        r["drawdown"] / UNIT,
        d * r["lower"],
        d,
    ]
    return np.nan_to_num(np.asarray(x, dtype=float)).clip(-5, 5)


def samples():
    ds = pd.read_parquet(M / "decisions.parquet")
    b = pd.read_parquet(M / "baskets.parquet").set_index(["policy", "basket_id"])
    op = bars().set_index("time").open
    rows = []
    for key, q in ds[ds.policy.isin(["FM", "NM"]) & ds.alert].groupby(["policy", "basket_id"]):
        final = b.loc[key]
        q = q.sort_values("t")
        fills = op.reindex(q.t + 60).to_numpy()
        # Toutes les alertes observées ont un prix accessible. Une liquidation
        # future sur trou reste dans la récompense et ne sélectionne pas le préfixe.
        if np.isnan(fills).any() or op.reindex(q.t).isna().any():
            raise ValueError("Simulation de clôture à reconstruire à la première ouverture après trou")

        end = float(final.net)
        held = np.diff(np.r_[q.basket_net.to_numpy(), end])
        assert abs(held.sum() + q.basket_net.iloc[0] - end) < 1e-6
        closed = q.side.to_numpy() * q.exposure.to_numpy() * (fills - q.price.to_numpy())
        for i, r in enumerate(q.to_dict("records")):
            rows.append(
                dict(
                    policy=key[0],
                    basket_id=key[1],
                    t=r["t"],
                    closed_at=int(final.exit_time),
                    hold=held[i],
                    stop=closed[i],
                    terminal=i == len(q) - 1,
                    opening_net=r["basket_net"],
                    exit_reason=final.reason,
                    final_net=end,
                    **dict(zip(FEATURES, features(r), strict=True)),
                )
            )
    return (
        pd.DataFrame(rows)
        .sort_values(["closed_at", "policy", "basket_id", "t"], kind="stable")
        .reset_index(drop=True)
    )


def tensors(frame):
    end = frame.terminal.to_numpy()
    nxt = np.where(end, 0, np.arange(len(frame)) + 1)
    assert end[-1] and np.all(frame.t.to_numpy()[~end] < frame.t.to_numpy()[nxt[~end]])
    return (
        torch.tensor(frame[FEATURES].to_numpy(), dtype=torch.float32),
        torch.tensor(frame[["hold", "stop"]].to_numpy() / UNIT, dtype=torch.float32),
        torch.tensor(nxt),
        torch.tensor(~end, dtype=torch.float32),
    )


def regression(x, r, nxt, live):
    # Moindres carrés à horizon fini avec régularisation de la continuation.
    a = torch.cat([torch.ones(len(x), 1), x, x**2], 1).double()
    solve = torch.linalg.solve(a.T @ a + torch.eye(a.size(1)) * 0.3, a.T)
    v = torch.zeros(len(x), dtype=torch.float64)
    longest = 1
    for _ in range(len(x)):
        if not live.any():
            break
        longest += 1
        live = live * live[nxt]
    live = (nxt != 0).float()
    for _ in range(longest):
        y = r.double().clone()
        y[:, 0] += live * v[nxt]
        w = solve @ y
        v = (a @ w).amax(1)
    return w.float()


def net():
    return nn.Sequential(nn.Linear(len(FEATURES), 24), nn.Tanh(), nn.Linear(24, 2))


def dqn(x, r, nxt, live):
    online = net()
    target = net()
    target.load_state_dict(online.state_dict())
    opt = torch.optim.Adam(online.parameters(), lr=0.003)
    for step in range(128):
        ix = torch.randint(len(x), (64,))
        actions = torch.randint(2, (64,))
        with torch.no_grad():
            y = r[ix, actions] + (actions == 0) * live[ix] * target(x[nxt[ix]]).amax(1)
        q = online(x[ix])[torch.arange(len(ix)), actions]
        loss = nn.functional.smooth_l1_loss(q, y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(online.parameters(), 1.0)
        opt.step()
        if step % 8 == 7:
            target.load_state_dict(online.state_dict())
    return online.eval()


def ppo(x, r, nxt, live):
    actor = net()
    critic = nn.Sequential(nn.Linear(x.size(1), 24), nn.Tanh(), nn.Linear(24, 1))
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=0.002)
    # Un déploiement de 128 agents. Chaque maintien rejoint la prochaine alerte du même panier.
    starts = torch.where(torch.cat([torch.ones(1), 1 - live[:-1]]).bool())[0]

    def reset():
        return starts[torch.randint(len(starts), (128,))]

    ix = reset()
    for _ in range(64):
        with torch.no_grad():
            old = torch.distributions.Categorical(logits=actor(x[ix]))
            a = old.sample()
            lp = old.log_prob(a)
            continue_mask = (a == 0) & live[ix].bool()
            y = r[ix, a] + continue_mask * critic(x[nxt[ix]]).view(-1)
            adv = y - critic(x[ix]).view(-1)
        for _ in range(4):
            pi = torch.distributions.Categorical(logits=actor(x[ix]))
            ratio = (pi.log_prob(a) - lp).exp()
            surrogate = torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2))
            loss = (
                -surrogate.mean()
                + 0.5 * ((critic(x[ix]).view(-1) - y) ** 2).mean()
                - 0.01 * pi.entropy().mean()
            )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], 1.0)
            opt.step()
        ix = torch.where(continue_mask, nxt[ix], reset())
    return actor.eval()


def fit(frame, year, seed, method):
    stop = epoch(f"{year}-01-01") - 43 * 86400
    train = frame.loc[frame.closed_at < stop]
    assert len(train) > 10 and (train.t < train.closed_at).all()
    torch.manual_seed(seed)
    data = tensors(train)
    model = {"arrêt": regression, "DQN": dqn, "PPO": ppo}[method](*data)
    weights = model if method == "arrêt" else model.state_dict()
    meta = {
        "fold": year,
        "method": method,
        "seed": seed,
        "n": len(train),
        "last": int(train.closed_at.max()),
        "cut": stop,
        "observations": 8192 if method != "arrêt" else len(train),
        "features": FEATURES,
    }
    atomic(
        Z / f"{year}-{method}-{seed}.pt",
        lambda f: torch.save({"meta": meta, "weights": weights, "rng": torch.get_rng_state()}, f),
    )
    return model, meta


def apply(tape, models, method, seed, policy, allow):
    log = []

    def select(t, d, info):
        year = info["fold"]
        if year not in YEARS:
            return None
        x = torch.tensor(features(info), dtype=torch.float32)
        if method == "hiérarchie":
            # La tendance dirige l'autorisation de conserver et la branche F ou N gère les tranches.
            scores = np.array(
                [d * info["momentum"] / UNIT + info["basket_net"] / UNIT, info["drawdown"] / UNIT]
            )
        else:
            model = models[method, seed, year]
            with torch.inference_mode():
                scores = (
                    (torch.cat([torch.ones(1), x, x * x]) @ model) if method == "arrêt" else model(x)
                ).numpy()
        action = "HOLD" if scores[0] > scores[1] else "CLOSE_ALL"
        log.append(
            {
                "t": t,
                "fold": year,
                "basket_id": info["basket_id"],
                "side": d,
                "hold": float(scores[0]),
                "close": float(scores[1]),
                "chosen": action,
            }
        )
        return action

    ident = f"{method}-{seed}-{policy}"
    r = e.simulate(tape, None, policy, callback=select)
    audit(r)
    history = pd.DataFrame(log)
    assert len(history) == int((r["decisions"].alert & r["decisions"].fold.isin(YEARS)).sum())
    assert allow or not r["orders"].action.eq("REVERSE").any()
    table(Z / ident / "choices.parquet", history)
    for key, v in r.items():
        table(Z / ident / (key + ".parquet"), v)
    out = []
    for year in YEARS:
        d = r["daily"].loc[r["daily"].fold == year]
        actions = history.loc[history.fold == year]
        orders = r["orders"]
        reverse = orders[
            (orders.action == "REVERSE")
            & orders.status.eq("filled")
            & (orders.t >= d.day.min())
            & (orders.t < d.day.max() + 86400)
        ]
        error = abs(d.net.sum() - d.end_value.iloc[-1] + d.start_value.iloc[0])
        assert error < 1e-6
        out.append(
            {
                "year": year,
                "method": method,
                "seed": seed,
                "policy": policy,
                "reverse_enabled": allow,
                "identifier": ident,
                "alerts": len(actions),
                "held": int((actions.chosen == "HOLD").sum()),
                "inversions": len(reverse),
                "days": int(d.complete.sum()),
                "daily": d[d.complete].net.mean(),
                "net": d.net.sum(),
                "fees": d.fees.sum(),
                "exposure": d.exposure.sum(),
                "ledger_error": error,
                "drawdown": d.drawdown.max(),
            }
        )
    return out


def run(profile):
    authorize(profile)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    def job():
        frame = samples()
        table(Z / "samples.parquet", frame)
        m = {}
        diagnostics = []
        for method in METHODS[:-1]:
            for seed in SEEDS if method != "arrêt" else SEEDS[:1]:
                for year in YEARS:
                    m[method, seed, year], info = fit(frame, year, seed, method)
                    diagnostics.append(info)
        save(Z / "train.json", diagnostics)
        sig = pd.read_parquet(A / "market/signals.parquet")
        full = e.prepare(bars(), sig)
        # Sans ouverture spéciale, seuls les instants H4 sont interrogés.
        single = e.prepare(bars(), sig.loc[sig.t % 14400 == 0])
        rows = []
        for method in METHODS:
            for seed in SEEDS if method in ("DQN", "PPO") else SEEDS[:1]:
                for policy in ("FI", "NI", "FE", "NE"):
                    allow = policy[1] == "I"
                    rows += apply(full if allow else single, m, method, seed, policy, allow)
                    print(method, seed, policy, flush=True)
        csv(C / "sequentiel.csv", pd.DataFrame(rows))
        recovery(Z)

    with Campaign(A / "learning") as c:
        c.stage(
            "stop",
            job,
            inputs=[
                Path(__file__),
                Path(e.__file__),
                Path(e.__file__).parent.parent / "v2/portfolio_irl.py",
                Path("V25_LAB_16000/vol25_v21/irl.py"),
                D / "GEL.sha256",
                A / "market/signals.parquet",
                M / "decisions.parquet",
                M / "baskets.parquet",
                R / "bars.parquet",
            ],
            outputs=[Z, C / "sequentiel.csv"],
            params={"profile": profile},
        )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--profile", required=True)
    run(p.parse_args().profile)
