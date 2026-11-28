"""Feature provenance: least privilege for look-ahead inputs.

tests/test_leakage.py proves no feature reads demand / macro / unknown events after the origin T.
Three inputs ARE legitimately read after T, because a planner has them:
  assign - customer / channel per month (C, H; test.csv gives them for the forecast window)
  life   - SKU launch and EOL dates (SKU master)
  event  - calendar events already known at T (Panel.events_asof)
Each one is a door a leak could walk through - e.g. a lag feature written as P.C[rows, tau]
or a history statistic that peeks at a known event's future months. So every feature column
must be declared here with the look-ahead inputs it may read, and each input is perturbed after
T on its own: only the columns declared for it may change. A new, undeclared feature fails the
test until someone writes down where its information comes from.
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

# column -> look-ahead inputs it may read (empty: months <= T, calendar arithmetic or statics only)
LOOKAHEAD = {
    "customer": {"assign"}, "channel": {"assign"}, "cust_change": {"assign"},
    "age": {"life"}, "to_eol": {"life"},
    "holiday": {"event"}, "disruption": {"event"}, "price_rise": {"event"}, "announce": {"event"},
    "post_buy": {"event"}, "cust_event": {"event", "assign"}, "export_dis": {"event", "assign"},
    # the organiser's macro forecast path to the target month (macro_indicators.csv runs to 2028-05)
    **{f"mp_{m}_{k}": {"macro_path"} for m in ("ism", "auto", "vehicle", "new", "industrial", "ev", "raw", "fuel")
       for k in ("d", "yoy")},
    "ev_path_d": {"macro_path"}, "ev_path_rel": {"macro_path"},
    **{c: {"macro_path"} for c in ("st_mac", "st_ev")},
    "st_pred": {"macro_path", "life"}, "st_flat": {"macro_path", "life"},   # launch ramp reads SKU launch dates
    **{c: {"macro_path"} for c in [*[f"ml_{m}{L}_{k}" for m, L in (("ism", 1), ("ism", 2), ("new", 3), ("new", 4), ("auto", 3), ("auto", 4), ("industrial", 2)) for k in ("d", "yoy")]]},
}
HISTORY_ONLY = {
    "log_s", "m1", "m3", "m6", "m24", "std12", "nzmean12", "zero12", "zero36", "nobs", "tr6", "tr12",
    "m12_prev", "msl", "gap", "grp_tr12", "grp_tr3", "seas1", "seas3", "seas_nz3",
    "ph2_v", "ph2_nz", "ph3_v", "ph3_nz", "ph4_v", "ph4_nz", "ph6_v", "ph6_nz",
    "dist_last_nz", "phase_match", "grp_seas",
    *[f"mac_{m}{s}" for m in ("ism0", "auto1", "vehicle2", "new3", "industrial4", "ev5") for s in ("", "_d")],
    # celeris.lab candidates (features.CANDIDATES): months <= T only; cus_* groups by the customer AT T
    *[f"lag{k}" for k in range(2, 13)], "ewm5", "ewm2", "med12", "max12", "yoy3",
    *[f"{g}_{k}" for g in ("fam", "sku", "cus") for k in ("yoy3", "yoy12", "mom3")],
    *[f"mx_{m}_{k}" for m in ("ism", "auto", "vehicle", "new", "industrial", "ev", "raw", "fuel") for k in ("yoy", "d3")],
    "seas2", "seas_nb", "sku_seas", "fam_seas",
    *[f"ph{g}_{k}" for g in (2, 3, 4, 6) for k in ("va", "vmed")],
    *[f"cc{g}" for g in (1, 2, 3, 4, 6, 12)], "cc_best",
    "ev_mom12", "m36", "m48", "st_seas", "st_acc",
    "sba", "tsb", "tsb_prob", "cro_size", "cro_int", "adida3", "adida6",
}
CALENDAR_STATIC_META = {"h", "month", "region", "family", "size", "power", "sku_code", "row", "T", "tau", "s"}
ORIGINS = ["2023-09", "2025-03"]


@pytest.fixture(scope="module")
def panel():
    from celeris.features import Panel
    return Panel()


def _frame(P, T):
    from celeris.features import build
    return build(P, [T], cutoff=None, with_target=False)


def _changed(a, b, rows_may_change=False):
    """Columns whose values differ on the (series, target month) rows both frames have. Only the
    lifecycle input may change which rows exist (no rows before launch / after EOL)."""
    ka, kb = a.set_index(["row", "tau"]), b.set_index(["row", "tau"])
    if not rows_may_change:
        assert ka.index.equals(kb.index), "row set changed - only launch / EOL may do that"
    common = ka.index.intersection(kb.index)
    assert len(common) > 0.5 * len(ka)
    ka, kb = ka.loc[common], kb.loc[common]
    return {c for c in ka.columns
            if not np.array_equal(ka[c].values.astype(float), kb[c].values.astype(float), equal_nan=True)}


def _perturb(P, T, door, seed=0):
    from celeris.features import MONTHS, NM
    rng = np.random.default_rng(seed)
    Q = copy.deepcopy(P)
    if door == "assign":
        Q.C = Q.C.copy()
        Q.H = Q.H.copy()
        Q.C[:, T + 1:] = rng.integers(0, len(P.cust_names), Q.C[:, T + 1:].shape)
        Q.H[:, T + 1:] = rng.integers(0, len(P.chan_names), Q.H[:, T + 1:].shape)
    elif door == "life":
        Q.launch = P.launch + rng.integers(-30, 31, len(P.launch))
        Q.eol = rng.integers(T + 1, NM + 30, len(P.eol)).astype(float)
    elif door == "event":   # drop every known event that ends after T, add fake planned ones after T
        ev = P.ev_table
        keep = ev[ev["end"] <= MONTHS[T]]
        fake = []
        for i in range(10):
            s = MONTHS[int(rng.integers(T + 1, NM))]
            reg = P.reg_names[i % len(P.reg_names)]
            fake.append(dict(Event_ID=f"FAKE-{i}", Start_Date=s, End_Date=s, Scope_Type="Region", Scope_Value=reg,
                             Event_Type="Holiday", Description="fake planned holiday", start=s, end=s,
                             known_from="1900-01"))
        Q.ev_table = pd.concat([keep, pd.DataFrame(fake)], ignore_index=True)
    Q._ev_cache = {}
    return Q


def test_every_feature_is_declared(panel):
    from celeris.features import MIDX
    cols = set(_frame(panel, MIDX["2023-09"]).columns)
    declared = set(LOOKAHEAD) | HISTORY_ONLY | CALENDAR_STATIC_META
    assert not cols - declared, f"undeclared features (add them to LOOKAHEAD or HISTORY_ONLY): {cols - declared}"
    assert not declared - cols, f"declared but no longer built (remove): {declared - cols}"
    assert not set(LOOKAHEAD) & HISTORY_ONLY


@pytest.mark.parametrize("origin", ORIGINS)
@pytest.mark.parametrize("door", ["assign", "life", "event"])
def test_lookahead_inputs_reach_only_declared_features(panel, origin, door):
    from celeris.features import MIDX
    T = MIDX[origin]
    changed = _changed(_frame(panel, T), _frame(_perturb(panel, T, door), T), rows_may_change=door == "life")
    allowed = {c for c, doors in LOOKAHEAD.items() if door in doors}
    assert changed, f"perturbing '{door}' changed nothing - the test lost its power"
    assert changed <= allowed, f"'{door}' input after {origin} leaks into {sorted(changed - allowed)}"


def test_canary_history_feature_reading_customer_is_caught(panel, monkeypatch):
    """Positive control: a 'history' feature that peeks at next month's customer must be flagged."""
    from celeris import features
    real = features.history_block

    def leaky(P, T, rows):
        f, s, last_nz = real(P, T, rows)
        f["m1"] = f["m1"] + np.nan_to_num(P.C[rows, T + 1]) * 1e-9
        return f, s, last_nz
    monkeypatch.setattr(features, "history_block", leaky)
    T = features.MIDX["2023-09"]
    changed = _changed(_frame(panel, T), _frame(_perturb(panel, T, "assign"), T))
    assert "m1" in changed
