"""Contrôles hors ligne de la livraison et des deux prolongements du calcul gelé."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from vol25.core import RESERVED, epoch, sha
from vol25.preparation import sequences


@pytest.fixture(scope="module")
def code():
    with pytest.MonkeyPatch.context() as changes:
        changes.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import annuel
        import detecteur
        import extension

        yield SimpleNamespace(annual=annuel, detector=detecteur, extension=extension)


def test_identity(code, tmp_path):
    file = tmp_path / "weights.pt"
    file.write_bytes(b"abc")
    signed = {"weights.pt": sha(file)}
    assert code.detector.checked(tmp_path, signed, file) == file
    with pytest.raises(ValueError):
        code.detector.checked(tmp_path, {}, file)
    file.write_bytes(b"x")
    with pytest.raises(ValueError):
        code.detector.checked(tmp_path, signed, file)


def test_protected_year(code, tmp_path):
    with pytest.raises(ValueError):
        code.detector.Detector(tmp_path, "2025-01-01", 42)
    for yr in [2022, 2025, 2026]:
        with pytest.raises(ValueError):
            code.annual.bounds(yr)
    assert code.annual.bounds(2024) == (epoch("2024-01-01"), RESERVED, 366)
    assert code.annual.bounds(2023)[2] == 365
    plan = {"days": 90, "first_day": "01-06"}
    assert code.extension.dates(plan, 2024) == (epoch("2024-01-06"), epoch("2024-04-05"))
    for bad in [plan | {"days": 365}, plan | {"first_day": "01-01"}]:
        with pytest.raises(ValueError):
            code.extension.dates(bad, 2024)


def test_budget_ties_censored_and_midnight(code):
    stamp = np.array([0, 60, 120, 86400, 86460])
    truth = np.array([-1, 0, 2, 0, 2])
    p = np.array([[0.6, 0.4, 0], [0.6, 0.3, 0.1], [0.1, 0.1, 0.8], [0.8, 0.1, 0.1], [0.1, 0.1, 0.8]])
    summary = code.annual.precision_at_budget(truth, p, stamp, 0, 2, 1)
    assert summary == {
        "resolus_budget_bas": 1,
        "precision_budget_bas": 1.0,
        "resolus_budget_haut": 2,
        "precision_budget_haut": 1.0,
    }
    with pytest.raises(ValueError):
        code.annual.precision_at_budget(truth, p, stamp, 0, 1, 1)


def test_loss_per_calendar_day(code):
    stamp = np.array([0, 60, 120, 86400])
    y = np.array([0, 1, -1, 2])
    p = np.array([[0.25, 0.5, 0.25], [0.19, 0.81, 0], [0, 0, 1], [0.1, 0.5, 0.4]])
    loss = code.annual.daily_score(y, p, stamp, 0, 2)
    np.testing.assert_allclose(loss, -np.log([0.45, 0.4]))
    with pytest.raises(ValueError):
        code.annual.daily_score(y, p, stamp, 0, 3)


def test_stream_boundaries_and_causality(code):
    n = 3800
    time = epoch("2023-01-01") + np.arange(n) * 60
    price = 150 + np.sin(np.arange(n) / 20)
    src = pd.DataFrame(
        {"time": time, "open": price, "high": price + 2, "low": price - 1, "close": price + 0.5}
    )

    class Probe:
        date = time[3000] + 60

        def predict(self, bars, feat, ix):
            return sequences(bars, feat, ix)

    def stream(frame, size):
        return np.concatenate(list(code.detector.stream_prediction(Probe(), frame, size)))

    a = stream(src, 128)
    np.testing.assert_allclose(a, stream(src, 79), atol=1e-6)
    alt = src.copy()
    alt.loc[3300:, ["open", "high", "low", "close"]] += 80
    np.testing.assert_array_equal(a[:300], stream(alt, 128)[:300])
    np.testing.assert_allclose(a[:300], stream(src.iloc[:3300], 128), atol=1e-6)
    with pytest.raises(ValueError):
        stream(src, 0)
    with pytest.raises(ValueError):
        stream(src.iloc[2999:], 128)
