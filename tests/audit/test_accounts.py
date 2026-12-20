"""Vérifications autonomes de la chronologie et des contrastes de sortie."""

import numpy as np
import pandas as pd
import pytest

from vol25.audit.accounts import bootstrap, check_book, enrich, pair_entries, totals
from vol25.v2.portfolio_engine import STOP, TARGET, Tape, simulate


def scenario(side=1):
    n = 9
    t = np.arange(n, dtype=np.int64) * 60 + 1704067200
    sig = np.zeros(n, np.int8)
    sig[0] = side
    return Tape(t, np.full((n, 4), 42000000, np.int64), np.zeros((n, 2)), sig, np.ones(n))


def ledger(tape, kind="hold", seed=42):
    tx, rejected = simulate(tape, tape.signal, kind)
    assert not rejected
    tx["name"] = "consensus"
    check_book(tape, tx)
    return enrich(tx, tape, 2024, seed)


@pytest.mark.parametrize("side", [-1, 1])
def test_threshold_market_and_net(side):
    tape = scenario(side)
    ix = 1 if side > 0 else 2
    tape.p[2, ix] += side * TARGET
    assert not ledger(tape).crossed.item()
    tape.p[2, ix] += side
    tape.p[3, :] += side * (TARGET + 90000)
    tape.p[4, :] += side * (TARGET + 10000)
    tape.p[5, :] += side * (TARGET + 10001)
    tx = ledger(tape)
    x = tx.iloc[0]
    assert x.first_target == tape.t[2] + 60
    assert x.first_exec_time == tape.t[4]
    assert x.best_exec_net == 16000.01 and x.best_net == 16800
    assert x.net == -100 and x.given_back == 16900
    assert totals(tx, 366)["cross_only"] == 1
    assert ledger(tape, "target").net.item() == 15900.01
    tape.p[-1, :] += side * (TARGET + 10000)
    assert not ledger(tape).realized.item()
    tape.p[-1, :] += side
    assert ledger(tape).realized.item()


def test_simultaneous_gap_and_post():
    tape = scenario()
    tape.p[2, 1] += TARGET + 1
    tape.p[2, 2] -= STOP
    tape.p[3, 1] += TARGET + 5
    tape.t[4:] += 60
    tape.p[5, 1] += TARGET + 20
    x = ledger(tape, "target").iloc[0]
    assert x.ambiguous and x.net == -8100 and not x.crossed
    assert x.post_minutes == 1 and x.post_reason == "gap"
    assert x.post_peak == 16000.05 and x.post_best_net == 15900.05
    assert ledger(tape, "target_high").crossed.item()
    tape.t[2:] += 60
    tr, rejected = simulate(tape, tape.signal)
    assert tr.empty and rejected == 1


def test_daily_pair_and_reject_bad_prices():
    tape = scenario()
    one = ledger(tape)
    two = ledger(tape, seed=137)
    tx, pairs = pair_entries(pd.concat([one, two]))
    assert tx.pair_id.tolist() == ["2024-137-0", "2024-42-0"] and len(pairs) == 1
    tx, pairs = pair_entries(pd.concat([one, ledger(scenario(-1), seed=137)]))
    assert tx.pair_id.eq("").all() and len(pairs) == 2
    with pytest.raises(AssertionError):
        check_book(tape, one.assign(net=0))


def test_block_support():
    a = np.zeros(365)
    a[-1] = 1
    assert np.isnan(bootstrap(a, 28, 1)["p"])
    a[1::7] = 1
    b = bootstrap(a, 56, 1)
    assert b == bootstrap(a, 56, 1)
    assert b["lo"] <= a.mean() <= b["hi"] and b["p"] > 0 and b["draws"] == 20000
