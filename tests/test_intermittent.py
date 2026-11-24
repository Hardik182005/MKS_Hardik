"""Croston-SBA / TSB baselines: hand-checked values, and no reads after the origin T."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from celeris.models import _croston_tsb  # noqa: E402


def test_hand_checked_croston_sba():
    # 0 0 4 0 0 0 2, alpha 0.5: size 4 -> 3, interval 3 -> 3.5, SBA = (1 - 0.25) * 3 / 3.5
    sba, _ = _croston_tsb(np.array([[0, 0, 4, 0, 0, 0, 2.0]]), 6, alpha=0.5)
    assert abs(sba[0] - 0.75 * 3 / 3.5) < 1e-12


def test_months_after_origin_are_never_read():
    rng = np.random.default_rng(0)
    Y = rng.poisson(0.4, (50, 40)).astype(float)
    Y[:5, :10] = np.nan                      # not yet launched
    a = _croston_tsb(Y, 25)
    Z = Y.copy()
    Z[:, 26:] = rng.poisson(5, (50, 14))
    b = _croston_tsb(Z, 25)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    # positive control: changing month T itself must change the forecast
    Z[:, 25] += 3
    c = _croston_tsb(Z, 25)
    assert not np.array_equal(a[0], c[0])


def test_tsb_decays_on_a_dead_series_sba_does_not():
    Y = np.array([[5, 5, 5] + [0] * 9], dtype=float)
    sba, tsb = _croston_tsb(Y, 11)
    assert tsb[0] < 0.5 * sba[0]
    assert np.isfinite(sba).all() and np.isfinite(tsb).all()


def test_never_sold_series_forecasts_zero():
    sba, tsb = _croston_tsb(np.array([[np.nan, 0, 0, 0.0]]), 3)
    assert sba[0] == 0 and tsb[0] == 0
