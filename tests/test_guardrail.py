"""A guard is switched on only if it gains at EVERY TUNE origin, not just on the pooled rows."""
import numpy as np
import pandas as pd
import pytest

from celeris import guardrail as G
from celeris.features import MIDX
from celeris.models import HoldoutLeak

TAU = MIDX["2024-06"]   # a selection-window target month


def _stats(n):
    z = np.zeros(n)
    return pd.DataFrame(dict(max24=z + 30.0, nobs=np.full(n, 40), mean_all=z + 20, ma12=z + 20,
                             dormant=np.zeros(n, bool), ood=np.zeros(n, bool)))


def test_guard_needs_gain_at_every_origin():
    rng = np.random.default_rng(1)
    n = 4000
    g = np.repeat([0, 1], n // 2)
    y = rng.gamma(2, 10, n)
    y = np.where(g == 1, 2 * y, y)            # origin 1: true values often above the cap
    p = np.where(g == 0, 3 * y, y)            # origin 0 over-forecasts (cap helps), origin 1 is honest
    st = _stats(n)
    quiet = dict(log=lambda *a: None)
    tau = np.full(n, TAU)
    assert np.isfinite(G.fit(y, p, st, tau, **quiet)[0]["k_cap"])                 # pooled rule turns the cap on
    assert not np.isfinite(G.fit(y, p, st, tau, groups=g, **quiet)[0]["k_cap"])   # per-origin rule refuses


def test_guard_on_when_it_helps_both_origins():
    rng = np.random.default_rng(2)
    n = 4000
    g = np.repeat([0, 1], n // 2)
    y = rng.gamma(2, 10, n)
    p = 3 * y                                  # both origins over-forecast
    prm, _ = G.fit(y, p, _stats(n), np.full(n, TAU), log=lambda *a: None, groups=g)
    assert np.isfinite(prm["k_cap"])


def test_guard_refuses_holdout_rows():
    n = 100
    y = np.ones(n)
    tau = np.full(n, TAU)
    tau[-1] = MIDX["2025-04"]                  # one holdout month slipped in
    with pytest.raises(HoldoutLeak):
        G.fit(y, y, _stats(n), tau, log=lambda *a: None)
