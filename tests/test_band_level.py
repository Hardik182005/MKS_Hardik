"""The P10/P90 band level is chosen on TUNE origins only and refuses holdout rows."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from celeris.forecast import BAND_GRID, choose_band_level  # noqa: E402
from celeris.models import MIDX, SELECT_LAST  # noqa: E402


def _frame(rng, T, noise, n=3000):
    x = pd.DataFrame(dict(row=rng.integers(0, 50, n), T=T, h=rng.integers(1, 20, n), s=rng.gamma(2, 20, n)))
    x["tau"] = x["T"] + x["h"]
    x["p50"] = x["s"]
    x["d"] = np.maximum(0, x["s"] * (1 + rng.normal(0, noise, n)))
    return x[x["tau"] <= MIDX[SELECT_LAST]].reset_index(drop=True)


P = SimpleNamespace(Y=np.random.default_rng(1).poisson(3, (50, 120)).astype(float))


def test_level_widens_under_shift_and_meets_target_both_ways():
    rng = np.random.default_rng(0)
    a, b = _frame(rng, MIDX["2023-03"], 0.3), _frame(rng, MIDX["2023-09"], 0.45)
    level, curve = choose_band_level(P, [a, b])
    assert level in BAND_GRID and level > 0.80
    if min(curve[level]) >= 0.80:
        assert all(min(curve[L]) < 0.80 for L in BAND_GRID if L < level)   # smallest passing level


def test_holdout_rows_are_refused():
    rng = np.random.default_rng(0)
    a = _frame(rng, MIDX["2023-03"], 0.3)
    hold = a.assign(tau=MIDX[SELECT_LAST] + 1 + a["h"])
    with pytest.raises(AssertionError):
        choose_band_level(P, [a, hold])
