import pandas as pd
import pytest

from scripts.bilan import family, num, validate


def sample():
    return pd.DataFrame(
        [
            {
                "name": "frequency",
                "year": year,
                "seed": seed,
                "gross": 2.0,
                "net": 1.9,
                "stress_net": 1.8,
                "trades": 1,
                "p": 1.0,
                "p_holm": 1.0,
                "logloss": 0.6,
            }
            for year in (2023, 2024)
            for seed in (42, 137)
        ]
    )


def test_grid():
    x = sample()
    validate(x, 1, 1)
    x.loc[0, "seed"] = 137
    with pytest.raises(ValueError):
        validate(x, 1, 1)


def test_net():
    x = sample()
    x.loc[0, "stress_net"] = 1.7
    with pytest.raises(AssertionError):
        validate(x, 1, 1)


def test_display():
    assert num(None) == "—"
    assert num(-12.213) == "−12,21"
    assert family("cross_no_H4") == "Ablation"
    assert family("rl_airl") == "Politiques"
