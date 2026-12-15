import numpy as np
import pandas as pd

from vol25.events import labels
from vol25.rules import RuleConfig, failures, signals


def test_rules_unaffected_by_future(tmp_path):
    n = 640
    x = np.random.default_rng(42).normal(size=n).cumsum() + 100
    o = np.r_[x[0], x[:-1]]
    df = pd.DataFrame(
        {
            "time": np.arange(n) * 60,
            "open": o,
            "close": x,
            "high": np.maximum(o, x) + 0.1,
            "low": np.minimum(o, x) - 0.1,
        }
    )
    rule = RuleConfig()
    rule.save(tmp_path / "rules.json")
    expected = signals(df, RuleConfig.load(tmp_path / "rules.json"))
    assert len(failures(expected, labels(df, np.full(n, 5.0)))) == 20
    for k in (1, 60, 240, 319):
        pd.testing.assert_frame_equal(signals(df.iloc[:k]), expected.iloc[:k])
        changed = df.copy()
        changed.loc[k:, ["open", "close", "high", "low"]] += 100
        pd.testing.assert_frame_equal(signals(changed).iloc[:k], expected.iloc[:k])
    df.loc[300:, "time"] += 60
    assert not signals(df).breakout.iloc[300:320].any()
