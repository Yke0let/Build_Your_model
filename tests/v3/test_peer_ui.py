"""Lot 4. Rapprochement indépendant des tableaux physiques publiés par le lot 5."""

import base64
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ASSETS = Path("reports/v3_vol25/studio")
A = Path("artifacts/v3_vol25")
POLICIES = ("SI", "SM", "FI", "FM", "NI", "NM", "NE", "SE", "FE")


def packet(name):
    path = ASSETS / (name + ".js")
    if not path.is_file():
        pytest.skip("Publication locale absente")
    statement = path.read_text()
    assert statement.startswith(f'put("{name}","') and statement.endswith('")')
    return json.loads(gzip.decompress(base64.b64decode(statement.split('"')[3], validate=True)))


def frame(tab):
    return pd.DataFrame(tab["data"], columns=tab["columns"])


@pytest.mark.parametrize("policy", POLICIES)
def test_exposed_ledger_and_transitions(policy):
    book = packet("main-" + policy)
    d = frame(book["decisions"])
    lines = frame(book["lines"])
    t = d.t.to_numpy()
    assert np.all(np.diff(t) > 0) and t[-1] < 1735689600
    # Interface avant la décision. Les événements à l'ouverture t viennent ensuite.
    start = t.searchsorted(lines.fill_time, side="right")
    stop = t.searchsorted(lines.exit_time, side="right")

    def step(ix, weights):
        return np.bincount(ix, weights, minlength=len(t) + 1).cumsum()[:-1]

    def active(v):
        return step(start, v) - step(stop, v)

    qty = active(lines.qty)
    open_value = active(lines.qty * lines.entry_price)
    cost = active(lines.qty * 100)
    latent = d.side * (qty * d.price - open_value) - cost
    realised = step(stop, lines.qty * (lines.side * (lines.exit_price - lines.entry_price) - 100))
    assert np.allclose(qty, d.exposure)
    assert np.allclose(open_value, d.avg_price.fillna(0) * qty, atol=1e-7)
    assert np.allclose(d.fees_open, cost)
    np.testing.assert_allclose(d.latent, latent, rtol=1e-12, atol=1e-7)
    np.testing.assert_allclose(d.realized, realised, rtol=1e-12, atol=1e-7)
    np.testing.assert_allclose(d.equity, latent + realised, rtol=1e-12, atol=1e-7)
    np.testing.assert_allclose(d.risk_now, 8000 * qty + np.maximum(0, -latent), atol=1e-7)
    tr = frame(book["transitions"])
    assert (tr.decision_time > tr.liquidation_time).all()
    assert np.allclose(tr.liquidation_time, lines.groupby("basket_id").exit_time.max().loc[tr.basket_id])
    matched = d.set_index("t").loc[tr.decision_time]
    np.testing.assert_array_equal(matched.action, tr.action)
    np.testing.assert_array_equal(matched.reason, tr.reason)
    np.testing.assert_allclose(matched.price, tr.reference)
    np.testing.assert_allclose(matched.exposure, 0)
    inv = tr.loc[tr.action == "REVERSE"]
    assert (inv.signal == -inv.side).all() and (inv.p > inv.threshold).all()
    assert (inv.fill_time.dropna() > inv.decision_time.loc[inv.fill_time.notna()]).all()


def test_pinned_versus_policy():
    path = A / "pilot/imposed.csv"
    if not path.exists():
        pytest.skip("Interventions en attente")
    data = pd.read_csv(path)
    assert data.imposed.all()
    assert data.policy.eq("manuelle").all()
    for state, rows in data.groupby("state_id"):
        assert (
            rows[["equity", "t", "price", "risk", "side", "exposure", "basket_net"]].nunique().max() == 1
        )
        if state.startswith("B6-"):
            assert set(rows.branch) == {"S", "F", "N", "ajout imposé"}
            ordinary = rows[rows.branch.isin(["S", "F", "N"])]
            assert ordinary.action.eq("HOLD").all()
            assert ordinary.reason.eq("no_new_continuation").all()
            assert ordinary.net.nunique() == 1
            forced = rows[rows.branch == "ajout imposé"].iloc[0]
            assert forced.action == "ADD_BUY" and forced.fill_time == forced.t + 60


def test_policy_samples_ledger():
    path = A / "sequential/samples.parquet"
    if not path.exists():
        pytest.skip("Échantillons en attente")
    s = pd.read_parquet(path)
    assert (s.t < s.closed_at).all()
    by = ["policy", "basket_id"]
    keys = [*by, "t"]
    rows = pd.read_parquet(A / "main/decisions.parquet", columns=[*keys, "alert", "basket_net"])
    alerts = rows[rows.policy.isin(("FM", "NM")) & rows.alert]
    assert not s.duplicated(keys).any()
    assert not alerts.duplicated(keys).any()
    expected = alerts.set_index(keys).basket_net.sort_index()
    actual = s.set_index(keys).opening_net.sort_index()
    assert actual.index.equals(expected.index)
    np.testing.assert_allclose(actual, expected)
    baskets = pd.read_parquet(A / "main/baskets.parquet").set_index(by)
    q = s.groupby(by)
    ordered = q.first().index
    # Le rendement de maintien entre alertes retrouve exactement le panier complet.
    outcome = q.first().opening_net + q.hold.sum()
    np.testing.assert_allclose(outcome, baskets.loc[ordered].net, rtol=1e-12, atol=1e-7)
    assert q.terminal.sum().eq(1).all() and q.last().terminal.all()
    assert (q.last().closed_at == baskets.loc[ordered].exit_time).all()
    plan = json.loads((A / "sequential/train.json").read_text())
    for run in plan:
        subset = s[s.closed_at < run["cut"]]
        assert run["last"] == subset.closed_at.max() and run["n"] == len(subset)
        assert "exit_reason" not in run["features"] and "final_net" not in run["features"]
        assert run["cut"] == pd.Timestamp(f"{run['fold']}-01-01", tz="UTC").timestamp() - 43 * 86400
