import numpy as np

from vol25.v2.controls import walk


def test_observable_signal():
    a, i, x = walk(False, blocks=10)
    b, j, y = walk(True, blocks=10)
    np.testing.assert_array_equal(i, j)
    np.testing.assert_array_equal(x, y)
    # Seule la variation postérieure à l'entrée contient le signal.
    for k in (0, 1):
        np.testing.assert_allclose((b.close - b.open).iloc[i + k], (a.close - a.open).iloc[i + k])
    np.testing.assert_allclose(
        ((b.close - b.open) - (a.close - a.open)).iloc[i + 2], 2450 * np.sign(x[:, 0])
    )
