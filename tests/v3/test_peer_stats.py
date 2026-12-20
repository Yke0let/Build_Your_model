"""Contre-calcul indépendant du lot 2 sur les exports. Aucun import du moteur ni des estimateurs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

A = Path("artifacts/v3_vol25")
C = Path("reports/v3_vol25/comparaisons")
S = A / "stats"
R = Path("artifacts/v2_16000/research")
LIMIT = 1735689600
DAY = 86400
VIDEO = (1703808000, 1707091200)
pytestmark = pytest.mark.skipif(not (S / "reconciliation.json").exists(), reason="Exports V3 absents")


def bootstrap(days, included, block):
    """Rééchantillonner les écarts signés directement, avec fenêtres glissantes circulaires."""
    x = np.column_stack((np.where(included[:, None], days, 0.0), included))
    n = len(x)
    q, r = divmod(n, block)
    start = np.random.default_rng(42).integers(0, n, (20000, q + int(r > 0)))

    def windows(k):
        z = np.vstack([x, x[: k - 1]])
        return np.lib.stride_tricks.sliding_window_view(z, k, axis=0).sum(axis=2)

    sums = windows(block)[start[:, :q]].sum(axis=1)
    if r:
        sums += windows(r)[start[:, -1]]
    return sums[:, :-1] / sums[:, [-1]]


def test_matched_calendar_and_inference():
    d = pd.read_parquet(A / "main/daily.parquet")
    assert not d.duplicated(["policy", "day"]).any()
    x = d.assign(change=d.end_value - d.start_value).pivot(
        index="day", columns="policy", values="change"
    )
    assert x.shape == (1672, 9) and np.diff(x.index).tolist() == [DAY] * (len(x) - 1)
    assert x.index[-1] < LIMIT and x.notna().all(axis=None)
    cal = pd.read_csv(C / "calendrier.csv").set_index("day")
    assert cal.index.equals(x.index)
    complete = d.groupby("day").minutes.min() == 1440
    b = pd.read_parquet(A / "main/baskets.parquet")
    overlap = b[(b.fill_time < VIDEO[1]) & (b.exit_time >= VIDEO[0])]
    banned = set(range(VIDEO[0], VIDEO[1], DAY))
    cross = set()
    for row in overlap.itertuples():
        cross.update(range(row.fill_time // DAY * DAY, row.exit_time + 1, DAY))
    np.testing.assert_array_equal(cal.crossing, x.index.isin(cross))
    outside = complete & ~x.index.isin(banned | cross)
    np.testing.assert_array_equal(cal.outside, outside)
    np.testing.assert_array_equal(cal["all"], complete)
    vals = pd.read_csv(C / "niveaux.csv")
    contrasts = pd.read_csv(C / "contrastes.csv")
    daily = contrasts[contrasts.confirmatory]
    assert len(daily) == 3 and (daily.block == 56).all()
    a = x.FI - x.SI
    b = x.FM - x.SM
    v = {
        "flexible_minus_strict": (a + b) / 2,
        "inversion_minus_hold": (x.FI - x.FM + x.SI - x.SM) / 2,
        "interaction": a - b,
    }
    for sample, mask in [("all", complete), ("outside", outside)]:
        tab = vals[vals["sample"] == sample].set_index("policy")
        np.testing.assert_allclose(tab.loc[x.columns, "per_day"], x.loc[mask].mean())
        for length in [28, 56, 84]:
            group = contrasts[(contrasts["sample"] == sample) & (contrasts.block == length)].set_index(
                "contrast"
            )
            assert len(group) == 19
            for key in group.index:
                if key not in v:
                    left, right = key.split("-")
                    v[key] = x[left] - x[right]
            days = pd.DataFrame(v)[group.index].to_numpy()
            est = days[mask].mean(axis=0)
            np.testing.assert_allclose(est, group.effect, atol=1e-7)
            assert (mask.sum() == group.days).all()
            # Vérifier les coefficients, même si les trajectoires I et E sont identiques.
            registry = json.loads(Path("docs/v3_vol25/PLAN_EXPERIENCES.json").read_text())
            for key, coeff in registry["primary_contrasts"].items():
                assert json.loads(group.loc[key, "coefficients"]) == coeff
            main = group.family.eq("primary").to_numpy()
            draws = bootstrap(days[:, main], mask.to_numpy(), length)
            lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
            np.testing.assert_allclose(lo, group.lo[main], atol=1e-7)
            np.testing.assert_allclose(hi, group.hi[main], atol=1e-7)
            p = (1 + (np.abs(draws - est[main]) >= np.abs(est[main]) - 1e-10).sum(axis=0)) / 20001
            np.testing.assert_allclose(p, group.p[main])
            for _, family in group.groupby("family"):
                last = 0.0
                for rank, entry in enumerate(family.sort_values("p").itertuples()):
                    last = min(1.0, max(last, (len(family) - rank) * entry.p))
                    assert entry.p_holm == pytest.approx(last)


def test_m1_to_h4():
    a = pd.read_parquet(S / "anticipation.parquet")
    assert max(a.decision_time.max(), a.label_end.max(), a.h4.max()) < LIMIT
    assert ((a.fill_time == -1) | (a.fill_time == a.decision_time + 60)).all()
    assert not a.duplicated(["seed", "decision_time"]).any()
    h = pd.read_parquet(A / "market/signals.parquet", columns=["t", "valid", "signal"])
    lab = pd.read_parquet(A / "market/labels.parquet", columns=["t", "side", "status"])
    ref = lab.merge(h[h.valid], on="t", validate="many_to_one").set_index(["t", "side"])
    summary = pd.read_csv(C / "anticipation.csv")
    for (yr, seed), signals in a.groupby(["year", "seed"]):
        dec = pd.read_parquet(
            R / f"scores/{yr}/{seed}/decisions.parquet",
            columns=["decision_time", "available_at", "signal", "up", "down"],
            filters=[("decision_time", "<", LIMIT), ("available_at", "<", LIMIT)],
        )
        assert (dec.decision_time == dec.available_at).all()
        valid = dec[dec.signal != 0].set_index("decision_time").sort_index()
        assert valid.index.equals(signals.set_index("decision_time").sort_index().index)
        for side, g in signals.groupby("side"):
            ticks = g.decision_time.to_numpy()
            assert (valid.loc[ticks, "signal"] == side).all()
            np.testing.assert_array_equal(valid.loc[ticks, "up" if side == 1 else "down"], g.score)
            np.testing.assert_array_equal(g["first"], g.decision_time.diff().ne(60))
            ceiling = ticks + (-ticks) % 14400
            h4 = ref.xs(side, level="side").reindex(ceiling)
            expected = np.where(h4.status.isna(), np.nan, ceiling)
            np.testing.assert_array_equal(g.h4, expected)
            np.testing.assert_array_equal(g.lead, (expected - ticks) / 60)
            np.testing.assert_array_equal(g.h4_status, h4.status)
            np.testing.assert_array_equal(g.h4_signal, h4.signal)
            for s in summary[
                (summary.year == yr) & (summary.seed == seed) & (summary.side == side)
            ].itertuples():
                zz = g[g["first"]] if s.trigger == "first" else g
                if s.scope == "intrabar":
                    zz = zz[zz.decision_time % 14400 != 0]
                joined = zz[zz.status.between(0, 2) & zz.h4_status.between(0, 2)]
                assert len(dec) == s.decisions and len(zz) == s.alerts and len(joined) == s.paired
                assert s.wins_m1 == joined.status.eq(1).sum()
                assert s.wins_h4 == joined.h4_status.eq(1).sum()
                assert s.lead_min == zz.lead.median() and s.invalid_h4 == zz.h4.isna().sum()
                assert s.delta_potential == pytest.approx(
                    (joined.potential - joined.h4_potential).mean()
                )


def test_catalogue_and_episodes():
    cat = pd.read_parquet(S / "catalogue.parquet")
    assert (cat.observed_to < LIMIT).all() and (cat.confirm_time > cat.start_time).all()
    m = pd.read_parquet(
        R / "bars.parquet", columns=["time", "open"], filters=[("time", "<", LIMIT - 60)]
    )
    op = m.set_index("time").open
    stats = pd.read_csv(C / "impulsions.csv")
    stats = stats[stats["sample"] == "all"].set_index(["mode", "level", "side"])
    for key, z in cat.groupby(["mode", "level", "side"]):
        amplitude = np.rint(z.end_price * 100) - np.rint(z.start_price * 100)
        np.testing.assert_array_equal(z.large, z.side * amplitude > 1600000)
        x = z[z.large]
        t = x.confirm_time + 60
        px = op.reindex(t).to_numpy()
        available = (t <= x.end_time) & (
            x.side * (np.rint(x.end_price * 100) - np.rint(px * 100)) > 1600000
        )
        assert stats.loc[key, "large"] == len(x)
        assert stats.loc[key, "accessible"] == available.sum()
    ep = pd.read_parquet(S / "episodes.parquet").sort_values("episode")
    check = json.loads((S / "reconciliation.json").read_text())
    assert len(ep) == check["episodes"] and ep.windows.sum() == check["wins"]
    end = -1
    for row in ep.itertuples():
        if row.episode >= end:
            start = row.episode
        end = max(row.last, end)
        assert row.cluster == start
    assert ep.cluster.nunique() == check["clusters"]


def test_causal_calibration_and_patterns():
    diag = pd.read_csv(A / "market/calibration.csv")
    outcomes = pd.read_parquet(A / "market/labels.parquet")
    signals = pd.read_parquet(A / "market/signals.parquet")
    motifs = pd.read_parquet(S / "motifs.parquet")
    for side, tag in [(1, "up"), (-1, "down")]:
        raw = outcomes[outcomes.side == side].merge(signals, on=["i", "t"], validate="one_to_one")
        raw["cell"] = 2 * raw.scale.gt(4000).astype(int) + (raw.momentum * side > 0)
        raw["prob"] = raw["p_" + tag]
        archive = motifs[motifs.side == side].set_index("t").loc[raw.t]
        assert (raw.t < LIMIT).all() and (raw.label_end < LIMIT).all()
        np.testing.assert_array_equal(archive.p, raw.prob)
        np.testing.assert_array_equal(
            archive.selected, raw.valid & raw.signal.eq(side) & raw.prob.gt(0.33)
        )
        np.testing.assert_array_equal(
            archive.outside, (raw.t >= VIDEO[1] + 20 * 14400) | (raw.t + 14 * DAY + 180 < VIDEO[0])
        )
        for row in diag[diag.side == side].itertuples():
            start = int(pd.Timestamp(f"{row.fold}-01-01", tz="UTC").timestamp())
            assert row.cut == start - 43 * DAY and row.last_edge < start
            mature = raw[raw.status.between(0, 2) & raw.label_end.lt(start)]
            blocked = mature[mature.t.ge(row.cut) & mature.episode.ge(0)].episode
            fit = mature[
                mature.valid
                & mature.t.lt(row.cut)
                & mature.cell.eq(row.cell)
                & ~mature.episode.isin(blocked)
            ]
            assert row.n == len(fit) and row.wins == fit.status.eq(1).sum()
            assert row.events == fit.loc[fit.status.eq(1), "episode"].nunique()
            expect = (row.wins + 1) / (row.n + 2) if row.n >= 80 and row.events >= 3 else np.nan
            test = raw[raw.fold.eq(row.fold) & raw.valid & raw.cell.eq(row.cell)]
            np.testing.assert_allclose(test.prob, expect)
            if np.isfinite(expect):
                scored = test[test.status.between(0, 2)]
                cards = pd.read_csv(C / "calibration_reference.csv")
                rep = cards[
                    cards.side.eq(side) & cards.fold.eq(row.fold) & cards.cell.eq(row.cell)
                ].iloc[0]
                assert rep.brier == pytest.approx((scored.status.eq(1).sub(expect) ** 2).mean())
                assert (
                    rep.resolved == len(scored)
                    and rep.events == scored.loc[scored.status.eq(1), "episode"].nunique()
                )


def test_state_contrasts_and_additions():
    shared = pd.read_parquet(A / "main/divergences.parquet")
    before = [
        "t",
        "side",
        "policy",
        "basket_id",
        "price",
        "risk",
        "equity",
        "lines",
        "exposure",
        "p",
        "edge",
        "threshold",
    ]
    assert shared.groupby("state_id")[before].nunique(dropna=False).eq(1).all(axis=None)
    index = shared.set_index(["state_id", "branch"])
    pairs = pd.read_parquet(S / "paires.parquet")
    for key, g in pairs.groupby("pair"):
        a, b = key.split("-")
        left = index.xs(a, level="branch").loc[g.state_id]
        right = index.xs(b, level="branch").loc[g.state_id]
        for field in ["net", "drawdown", "qty_minutes", "fees"]:
            np.testing.assert_allclose(g[field], left[field] - right[field], atol=1e-7)
        np.testing.assert_array_equal(g.censored, left.censored | right.censored)
    ab = pd.read_parquet(A / "main/ablations.parquet")
    lines = pd.read_parquet(A / "main/lines.parquet")
    adds = lines[lines.action.str.startswith("ADD")].set_index(["policy", "line_id"])
    reference = ab.set_index(["policy", "line_id"])
    assert len(reference) == len(adds) and reference.index.is_unique
    np.testing.assert_allclose(reference.effect_fixed, adds.loc[reference.index, "net"], atol=1e-7)
    np.testing.assert_allclose(
        reference.effect_replay, reference.with_net - reference.without_replay, atol=1e-7
    )
    harmful = reference[(reference.effect_fixed < 0) | (reference.effect_replay < 0)]
    errors = pd.read_csv(C / "echecs.csv").set_index(["policy", "line_id"])
    assert set(harmful.index) == set(errors.index)


def test_variants_and_outcomes():
    controls = pd.read_csv(C / "temoins.csv")
    summary = pd.read_csv(C / "controles.csv")
    days = pd.read_csv(C / "calendrier.csv")
    complete = days.loc[days.complete, "day"]
    for row in controls.itertuples():
        z = pd.read_parquet(A / f"variants/{row.scenario}/daily.parquet")
        np.testing.assert_array_equal(z.day, days.day)
        np.testing.assert_array_equal(z.loc[z.complete, "day"], complete)
        assert z.net.sum() == pytest.approx(row.net, abs=1e-7)
        assert z.net[z.complete].mean() == pytest.approx(row.per_day)
    base = pd.read_csv(C / "niveaux.csv")
    ref = base[base["sample"] == "all"].set_index("policy").per_day
    for row in summary.itertuples():
        matched = controls[controls.policy.eq(row.policy) & controls.name.eq(row.name)]
        assert row.n == len(matched)
        assert row.control_as_good == pytest.approx(matched.per_day.ge(ref[row.reference]).mean())
    motifs = pd.read_parquet(S / "motifs.parquet")
    signals = pd.read_parquet(
        A / "market/signals.parquet", columns=["t", "valid", "fold", "scale", "momentum"]
    )
    m = motifs.merge(signals, on="t", validate="many_to_one")
    m = m[m.valid & m.status.between(0, 2)].copy()
    m["win"] = m.status == 1
    m["trend"] = m.side * m.momentum > 0
    m["wide"] = m.scale > 4000
    for r in pd.read_csv(C / "motifs.csv").itertuples():
        f = m[m.side.eq(r.side)]
        if r.sample == "outside":
            f = f[f.outside]
        on = f[f[r.pattern]]
        assert r.n == len(on) == r.wins + r.opposite + r.medium + r.quiet + r.unknown
        assert r.wins == on.win.sum() and r.events == on.loc[on.win, "episode"].nunique()
        for field in ("win", "net"):
            z = f[f[field].notna()]
            parts = (
                z.groupby(["fold", "wide", "trend", r.pattern])[field].agg(["mean", "size"]).unstack()
            )
            effect = getattr(r, field + "_delta")
            if not np.isfinite(effect):
                continue
            keep = parts.dropna()
            assert len(keep) > 0
            delta = keep["mean"][True] - keep["mean"][False]
            assert effect == pytest.approx(np.average(delta, weights=keep["size"][True]), abs=1e-7)


def test_overlap_sensitivity():
    """Diagnostic postérieur, exclusion des jours de tous les groupes de succès touchant les vidéos."""
    ep = pd.read_parquet(S / "episodes.parquet")
    v = ep[(ep.episode < VIDEO[1]) & (ep["last"] > VIDEO[0])]
    days = pd.read_csv(C / "calendrier.csv").set_index("day")
    clean = days.outside.copy()
    for row in v.itertuples():
        clean[(days.index < row.last) & (days.index + DAY > row.episode)] = False
    d = (
        pd.read_parquet(A / "main/daily.parquet")
        .pivot(index="day", columns="policy", values="net")
        .loc[clean]
    )
    x = d.mean()
    print(
        "Sensibilité étendue",
        len(d),
        [(x.FI + x.FM - x.SI - x.SM) / 2, (x.FI + x.SI - x.FM - x.SM) / 2, x.FI - x.FM - x.SI + x.SM],
    )
    motifs = pd.read_parquet(S / "motifs.parquet")
    for side in (-1, 1):
        z = motifs[motifs.selected & motifs.status.between(0, 2) & motifs.side.eq(side)]
        z = z[(z.t // DAY * DAY).isin(clean[clean].index)]
        assert not z.episode.isin(v.episode).any()
        print("Filtré", side, z.status.eq(1).sum(), len(z), z.loc[z.status.eq(1), "episode"].nunique())
