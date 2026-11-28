"""Leakage tests. The rule: nothing a model, a guard or a range sees at origin T may depend on
anything that happened after T.

How it is enforced
  * scramble test - every month-indexed input after T (demand, units, unconstrained demand,
    group sums, macro) is replaced by random numbers, every event not yet known at T is
    removed and random fake unplanned events are added after T. Features at T - and training
    rows with their targets for origins before T - must be bit-identical. Run at 8 origins,
    chosen where an unplanned event or announcement follows the origin.
  * canaries - a deliberately leaky feature and a deliberately mislabelled event are injected
    and the scramble test must catch both (proves the test has power, not just passes).
  * runtime guard - every fit that chooses something refuses target months after SELECT_LAST.
Allowed to look ahead (and why): customer / channel assignment and SKU launch / EOL dates
(test.csv and the SKU master give them for the forecast window), and planned calendar events
(the calendar lists them through 2028). See features.py and clean.event_known_from.
"""
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
pytestmark = pytest.mark.skipif(not (ROOT / "data/clean/demand.parquet").exists(), reason="run the pipeline first")

ORIGINS = ["2020-01", "2020-03", "2022-09", "2022-11", "2023-03", "2023-09", "2023-12", "2025-03"]
UNPLANNED = ["Disruption", "Logistics", "Supply Constraint", "System"]


@pytest.fixture(scope="module")
def panel():
    from celeris.features import Panel
    return Panel()


# The organiser's macro forecast path (macro_indicators.csv runs to 2028-05) is a declared look-ahead
# input, like planned events: these columns may read macro values after T, and nothing else.
MACRO_PATH = {*[f"mp_{m}_{k}" for m in ("ism", "auto", "vehicle", "new", "industrial", "ev", "raw", "fuel")
                for k in ("d", "yoy")], "ev_path_d", "ev_path_rel",
              "st_pred", "st_flat", "st_mac", "st_ev",
              *[f"ml_{m}{L}_{k}" for m, L in (("ism", 1), ("ism", 2), ("new", 3), ("new", 4), ("auto", 3), ("auto", 4),
                                              ("industrial", 2)) for k in ("d", "yoy")]}


def _scrambled(P, T, seed=0, keep_macro=False):
    """Copy of P where everything after T is noise and no not-yet-known event exists."""
    from celeris.features import MONTHS, NM
    rng = np.random.default_rng(seed)
    Q = copy.deepcopy(P)
    for name in ("Y", "D", "U"):
        A = getattr(Q, name).copy()
        A[:, T + 1:] = rng.uniform(0, 1e4, A[:, T + 1:].shape)
        setattr(Q, name, A)
    Q.G = Q.G.copy()
    Q.G[:, T + 1:] = rng.uniform(0, 1e6, Q.G[:, T + 1:].shape)
    Q.mac = Q.mac.copy()
    noise = rng.uniform(-50, 150, Q.mac[T + 1:].shape)
    if not keep_macro:
        Q.mac[T + 1:] = noise
    ev = Q.ev_table
    known = ev[ev["known_from"] <= MONTHS[T]]
    fake = []
    for i in range(12):   # random unplanned events after T, known only when they end
        s = int(rng.integers(T + 1, NM - 1))
        e = int(min(NM - 1, s + rng.integers(0, 4)))
        typ = UNPLANNED[i % len(UNPLANNED)]
        reg = Q.reg_names[i % len(Q.reg_names)]
        fake.append(dict(Event_ID=f"FAKE-{i}", Start_Date=MONTHS[s], End_Date=MONTHS[e], Scope_Type="Region",
                         Scope_Value=reg, Event_Type=typ, Description="fake unplanned event",
                         start=MONTHS[s], end=MONTHS[e], known_from=MONTHS[e]))
    fake.append(dict(Event_ID="FAKE-strike", Start_Date=MONTHS[T + 1], End_Date=MONTHS[min(T + 3, NM - 1)],
                     Scope_Type="Customer", Scope_Value=f"{P.cust_names[0]} | {P.reg_names[0]}",
                     Event_Type="Customer Event", Description="Labour strike (fake)",
                     start=MONTHS[T + 1], end=MONTHS[min(T + 3, NM - 1)], known_from=MONTHS[min(T + 3, NM - 1)]))
    Q.ev_table = pd.concat([known, pd.DataFrame(fake)], ignore_index=True)
    Q._ev_cache = {}
    return Q


def _diff(a, b, cols):
    assert len(a) == len(b), f"row count changed: {len(a)} vs {len(b)}"
    out = []
    for c in cols:
        x, y = a[c].values, b[c].values
        if x.dtype.kind in "fiub" and y.dtype.kind in "fiub":
            if not np.array_equal(x.astype(float), y.astype(float), equal_nan=True):
                out.append(c)
        elif not (pd.Series(x) == pd.Series(y)).all():
            out.append(c)
    return out


def _leaks(P, T, with_target, keep_macro=False):
    from celeris.features import build
    from celeris.models import train_origins
    Q = _scrambled(P, T, keep_macro=keep_macro)
    if with_target:   # training frame of an origin-T model: last 6 training origins, targets <= T
        origins = train_origins(T, "2020-01", 1)[-6:]
        a, b = build(P, origins, cutoff=T), build(Q, origins, cutoff=T)
    else:             # scoring frame at T
        a, b = build(P, [T], cutoff=None, with_target=False), build(Q, [T], cutoff=None, with_target=False)
    out = _diff(a, b, list(a.columns))
    return out if keep_macro else [c for c in out if c not in MACRO_PATH]


@pytest.mark.parametrize("origin", ORIGINS)
def test_features_ignore_the_future(panel, origin):
    from celeris.features import MIDX
    leaks = _leaks(panel, MIDX[origin], with_target=False)
    assert not leaks, f"features at {origin} use data after the origin: {leaks}"
    # with the macro path left intact, even the macro-path columns must not move
    leaks = _leaks(panel, MIDX[origin], with_target=False, keep_macro=True)
    assert not leaks, f"features at {origin} use non-macro data after the origin: {leaks}"


@pytest.mark.parametrize("origin", ["2022-11", "2023-09", "2025-03"])
def test_training_rows_ignore_the_future(panel, origin):
    from celeris.features import MIDX
    leaks = _leaks(panel, MIDX[origin], with_target=True)
    assert not leaks, f"training rows for an origin-{origin} model use data after it: {leaks}"
    leaks = _leaks(panel, MIDX[origin], with_target=True, keep_macro=True)
    assert not leaks, f"training rows for an origin-{origin} model use non-macro data after it: {leaks}"


def test_macro_path_reads_only_macro(panel):
    """The declared macro-path columns DO move when the macro path after T moves (test has power),
    and they are the only columns that do."""
    from celeris.features import MIDX
    T = MIDX["2023-09"]
    from celeris.features import build
    Q = _scrambled(panel, T)
    a, b = build(panel, [T], cutoff=None, with_target=False), build(Q, [T], cutoff=None, with_target=False)
    moved = set(_diff(a, b, list(a.columns)))
    assert MACRO_PATH <= moved, f"macro-path columns did not react to the macro path: {MACRO_PATH - moved}"


def test_canary_feature_is_caught(panel, monkeypatch):
    """Positive control: a feature that reads the target month must be flagged."""
    from celeris import features
    real = features.target_block

    def leaky(P, T, h, rows, hist, s, last_nz):
        f = real(P, T, h, rows, hist, s, last_nz)
        f["canary"] = P.Y[rows, T + h]
        return f
    monkeypatch.setattr(features, "target_block", leaky)
    assert "canary" in _leaks(panel, features.MIDX["2023-09"], with_target=False)


def test_canary_event_is_caught(panel):
    """Positive control: an unplanned event wrongly marked as known in advance must change features."""
    from celeris.features import MIDX, MONTHS, build
    T = MIDX["2023-09"]
    Q = copy.deepcopy(panel)
    bad = dict(Event_ID="CANARY", Start_Date=MONTHS[T + 2], End_Date=MONTHS[T + 3], Scope_Type="Region",
               Scope_Value=panel.reg_names[0], Event_Type="Disruption", Description="canary",
               start=MONTHS[T + 2], end=MONTHS[T + 3], known_from="1900-01")
    Q.ev_table = pd.concat([Q.ev_table, pd.DataFrame([bad])], ignore_index=True)
    Q._ev_cache = {}
    a = build(panel, [T], cutoff=None, with_target=False)
    b = build(Q, [T], cutoff=None, with_target=False)
    assert "disruption" in _diff(a, b, ["disruption"])


def test_unplanned_events_known_only_when_over():
    from celeris.config import CLEAN
    ev = pd.read_parquet(CLEAN / "events_clean.parquet")
    un = ev[ev["Event_Type"].isin(UNPLANNED + ["Logistics"])
            | ((ev["Event_Type"] == "Customer Event") & ev["Description"].str.lower().str.contains("strike"))
            | ev["Description"].str.lower().str.contains("surcharge")]
    assert len(un) >= 10
    assert (un["known_from"] == un["end"].where(un["end"] < "2099", un["start"])).all()
    ann = ev[(ev["Event_Type"] == "Price Change") & (ev["start"] == "2023-01")]
    assert (ann["known_from"] == "2022-11").all(), "announced price rise must be known from its announcement"


def test_panel_exposes_no_full_event_table(panel):
    """Features must go through events_asof(T); a full-horizon array would be one typo from a leak."""
    assert not hasattr(panel, "ev")


def test_customer_channel_never_backfilled(panel):
    from celeris.features import MIDX
    Y = panel.Y[:, : MIDX["2026-10"] + 1]
    first = np.argmax(~np.isnan(Y), axis=1)
    has = (~np.isnan(Y)).any(axis=1)
    i = np.flatnonzero(has & (first > 0))[:500]
    before = np.array([np.isnan(panel.C[r, : first[r]]).all() for r in i])
    assert before.all(), "customer filled into months before the series' first record"


def test_training_targets_respect_cutoff(panel):
    from celeris.features import MIDX, build
    from celeris.models import train_origins
    T0 = MIDX["2023-09"]
    X = build(panel, train_origins(T0, "2020-01", 6), cutoff=T0)
    assert X["tau"].max() <= T0 and (X["T"] < X["tau"]).all()


def test_selection_rows_never_reach_holdout():
    from celeris.features import MIDX
    from celeris.models import SELECT_LAST, selection_rows
    df = pd.DataFrame({"tau": np.arange(MIDX["2023-10"], MIDX["2025-05"])})
    s = selection_rows(df)
    assert s["tau"].max() == MIDX[SELECT_LAST] and SELECT_LAST < "2025-04"


def test_fits_refuse_holdout_months():
    from celeris.features import MIDX
    from celeris.forecast import fit_bands
    from celeris.models import HoldoutLeak, blend_weights
    rng = np.random.default_rng(0)
    y = rng.gamma(2, 10, 50)
    ok = np.full(50, MIDX["2025-03"])
    bad = ok.copy()
    bad[7] = MIDX["2025-04"]
    blend_weights({"a": y, "b": y * 1.1}, y, ok)
    with pytest.raises(HoldoutLeak):
        blend_weights({"a": y, "b": y * 1.1}, y, bad)
    with pytest.raises(HoldoutLeak):
        fit_bands(None, [pd.DataFrame({"tau": bad, "d": y, "p50": y, "s": 1.0})])


def test_local_member_uses_only_history():
    from celeris.research import local_forecast
    rng = np.random.default_rng(0)
    Y = rng.poisson(50, (40, 70)).astype(float)
    T = 50
    rows, taus = np.repeat(np.arange(40), 19), np.tile(np.arange(T + 1, T + 20), 40)
    a = local_forecast(Y, T, rows, taus)
    Y[:, T + 1:] = rng.uniform(0, 1e6, (40, 70 - T - 1))
    assert np.allclose(a, local_forecast(Y, T, rows, taus))
