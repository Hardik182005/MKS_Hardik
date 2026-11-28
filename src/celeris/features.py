"""Step 3 - features for a direct multi-horizon global model.

One training row = (series, origin T, horizon h). Every history feature uses only
months <= T. Target-month features are things a planner knows at T:
  * calendar events through `Panel.events_asof(T)` - only events whose `known_from` month
    (clean.event_known_from) is <= T; unplanned events are never visible before they end;
  * lifecycle dates from the SKU master and the customer / channel assignment (test.csv
    gives both for the forecast window);
  * macro indicators at their last value <= T (no realised future path).
Values are divided by the series scale s (mean of the last 12 observed months) so one
model serves all series. tests/test_leakage.py scrambles every month after T and checks
that nothing changes.
"""
from __future__ import annotations

import re

import warnings

import numpy as np
import pandas as pd

from .config import CLEAN, HORIZON

MONTHS = pd.period_range("2019-01", "2028-05", freq="M").strftime("%Y-%m").tolist()
MIDX = {m: i for i, m in enumerate(MONTHS)}
NM = len(MONTHS)
MACRO_COLS = ["ISM_Manufacturing_PMI", "Auto_Production_YoY_Pct", "Vehicle_Inventory_Days",
              "New_Vehicle_Orders_Index", "Industrial_Util_Rate_Pct", "EV_Adoption_Index",
              "Raw_Material_Cost_Index", "Fuel_Price_Index"]
CAT_COLS = ["region", "family", "channel", "customer", "size", "power", "sku_code"]


def _nanmean(a, axis=1):
    with np.errstate(all="ignore"):
        c = np.sum(~np.isnan(a), axis=axis)
        return np.where(c > 0, np.nansum(a, axis=axis) / np.maximum(c, 1), np.nan)


class Panel:
    """Dense series x month arrays plus static and known-in-advance covariates."""

    def __init__(self):
        d = pd.read_parquet(CLEAN / "demand.parquet")
        te = pd.read_parquet(CLEAN / "test_clean.parquet")
        sku = pd.read_parquet(CLEAN / "sku_master_clean.parquet").set_index("SKU_ID")
        ev = pd.read_parquet(CLEAN / "events_clean.parquet")
        mac = pd.read_parquet(CLEAN / "macro_clean.parquet").set_index("Date")

        keys = pd.concat([d[["SKU_ID", "Region"]], te[["SKU_ID", "Region"]]]).drop_duplicates()
        keys = keys.sort_values(["SKU_ID", "Region"]).reset_index(drop=True)
        self.keys = keys
        n = len(keys)
        sid = {k: i for i, k in enumerate(zip(keys.SKU_ID, keys.Region))}
        self.sid = sid
        ri = np.array([sid[k] for k in zip(d.SKU_ID, d.Region)])
        mi = d["Date"].map(MIDX).values
        self.Y = np.full((n, NM), np.nan, dtype=np.float64)       # model target (spikes capped)
        self.D = np.full((n, NM), np.nan, dtype=np.float64)       # unconstrained demand
        self.U = np.full((n, NM), np.nan, dtype=np.float64)       # shipped units
        self.Y[ri, mi] = d["Demand_Model"].values
        self.D[ri, mi] = d["Demand"].values
        self.U[ri, mi] = d["Units_Sold"].values
        self.last_hist = MIDX["2026-10"]

        # customer / channel per month (history from train, future from test). Forward-fill
        # only: a month never takes its customer from a later month.
        cust = pd.concat([d[["SKU_ID", "Region", "Date", "Customer_Name", "Sales_Channel"]],
                          te[["SKU_ID", "Region", "Date", "Customer_Name", "Sales_Channel"]]])
        self.cust_names = sorted(cust["Customer_Name"].dropna().unique())
        self.chan_names = sorted(cust["Sales_Channel"].dropna().unique())
        C = np.full((n, NM), np.nan)
        H = np.full((n, NM), np.nan)
        ci = np.array([sid[k] for k in zip(cust.SKU_ID, cust.Region)])
        cm = cust["Date"].map(MIDX).values
        C[ci, cm] = cust["Customer_Name"].map({c: i for i, c in enumerate(self.cust_names)}).values
        H[ci, cm] = cust["Sales_Channel"].map({c: i for i, c in enumerate(self.chan_names)}).values
        self.C = pd.DataFrame(C).ffill(axis=1).values
        self.H = pd.DataFrame(H).ffill(axis=1).values

        # statics
        k = keys
        fam = k.SKU_ID.map(sku["Product_Family"])
        self.fam_names = sorted(fam.unique())
        self.reg_names = sorted(k.Region.unique())
        st = pd.DataFrame({
            "region": k.Region.map({r: i for i, r in enumerate(self.reg_names)}),
            "family": fam.map({f: i for i, f in enumerate(self.fam_names)}),
            "size": k.SKU_ID.map(sku["Size_Class"]).astype("category").cat.codes,
            "power": k.SKU_ID.map(sku["Powertrain_Application"]).map({"ICE": 0, "EV": 1, "Universal": 2}),
            "sku_code": k.SKU_ID.astype("category").cat.codes,
        })
        self.static = st
        self.fam = st["family"].values
        self.reg = st["region"].values
        lau = k.SKU_ID.map(sku["Launch_Date"]).map(lambda x: MIDX.get(x, -1 if str(x) < "2019-01" else NM))
        lau = np.where(k.SKU_ID.map(sku["Launch_Date"]).fillna("1900-01") < "2019-01",
                       -(pd.PeriodIndex(["2019-01"] * n, freq="M") -
                         pd.PeriodIndex(k.SKU_ID.map(sku["Launch_Date"]).fillna("2019-01"), freq="M")).map(lambda p: p.n),
                       lau)
        self.launch = np.asarray(lau, dtype=float)
        eol = k.SKU_ID.map(sku["EOL_Date"])
        self.eol = np.array([MIDX.get(e, 999) if isinstance(e, str) else 999 for e in eol], dtype=float)
        self.replaces = k.SKU_ID.map(sku["Replaces_SKU"])

        # family x region aggregate (for seasonal index / group trend)
        g = self.fam * 10 + self.reg
        self.grp = g
        self.ug = np.unique(g)
        self.G = np.vstack([np.nansum(np.where(np.isnan(self.Y[g == u]), 0, self.Y[g == u]), axis=0) for u in self.ug])
        self.gpos = np.searchsorted(self.ug, g)

        # events per (region, month) and (customer, region, month), rebuilt per origin
        assert "known_from" in ev.columns, "events_clean.parquet predates known_from: rerun clean"
        self.ev_table = ev
        self._ev_cache = {}
        self.mac = mac.reindex(MONTHS)[MACRO_COLS].ffill().values

    def events_asof(self, T: int) -> dict:
        """Event arrays as a planner saw them at origin T: events with known_from <= T only."""
        if T not in self._ev_cache:
            ev = self.ev_table
            self._ev_cache[T] = self._events(ev[ev["known_from"] <= MONTHS[T]])
        return self._ev_cache[T]

    def _events(self, ev):
        nr = len(self.reg_names)
        hol = np.zeros((nr, NM))
        dis = np.zeros((nr, NM))
        price = np.zeros(NM)
        announce = np.zeros(NM)
        cust_evt = {}
        exp_dis = np.zeros(NM)
        for _, e in ev.iterrows():
            s = MIDX.get(e["start"], None)
            en = MIDX.get(e["end"], NM - 1) if e["end"] < "2099" else NM - 1
            if s is None:
                continue
            sl = slice(s, en + 1)
            typ, sc, val = e["Event_Type"], e["Scope_Type"], e["Scope_Value"]
            if typ == "Holiday" and sc == "Region":
                hol[self.reg_names.index(val), sl] = 1
            elif typ == "Disruption" and sc == "Region":
                dis[self.reg_names.index(val), sl] = 1
            elif typ == "Price Change" and sc == "Global" and "surcharge" not in e["Description"].lower():
                p = re.search(r"([\d.]+)%", e["Description"])
                price[s] = float(p.group(1)) if p else 0
            elif typ == "Announcement":
                p = re.search(r"about ([\d.]+)%", e["Description"])
                announce[sl] = float(p.group(1)) if p else 1
                if s + 1 < NM:
                    announce[s + 1] = announce[s]
            elif typ == "Customer Event" and "shutdown" in e["Description"].lower() + " strike" and "strike" in e["Description"].lower() or \
                    (typ == "Customer Event" and ("shutdown" in e["Description"].lower() or "strike" in e["Description"].lower())):
                c, r = [x.strip() for x in val.split("|")]
                cust_evt.setdefault((c, r), np.zeros(NM))[sl] = 1
            elif typ == "Logistics" and sc == "Channel":
                exp_dis[sl] = 1
        post = np.zeros(NM)  # payback months after an announced increase
        for i in np.flatnonzero(price):
            if announce[max(i - 2, 0):i].any():
                post[i:i + 2] = 1
        cev = np.zeros((len(self.keys), NM))
        for (c, r), arr in cust_evt.items():
            ci = self.cust_names.index(c) if c in self.cust_names else -1
            ridx = self.reg_names.index(r)
            rows = (self.reg == ridx)
            cev[rows] = np.maximum(cev[rows], (self.C[rows] == ci) * arr)
        return dict(hol=hol, dis=dis, price=price, announce=announce, post=post, cev=cev, exp_dis=exp_dis)


def history_block(P: Panel, T: int, rows: np.ndarray):
    """Features that depend only on months <= T. Returns dict of arrays and scale s."""
    Y = P.Y[rows, : T + 1]
    n = len(rows)
    l12 = Y[:, -12:]
    s = _nanmean(l12)
    s24 = _nanmean(Y[:, -24:])
    sall = _nanmean(Y)
    s = np.where(np.isnan(s) | (s <= 0), s24, s)
    s = np.where(np.isnan(s) | (s <= 0), sall, s)
    s = np.where(np.isnan(s) | (s <= 0), 1.0, s)
    nz = (np.nan_to_num(Y, nan=0) > 0)
    obs = ~np.isnan(Y)
    f = {}
    f["log_s"] = np.log1p(s)
    for w in (1, 3, 6, 24):
        f[f"m{w}"] = _nanmean(Y[:, -w:]) / s
    with np.errstate(all="ignore"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # <2 observed months -> NaN by design
            f["std12"] = np.nanstd(l12, axis=1) / s
        nzv = np.where(nz[:, -12:], l12, np.nan)
        f["nzmean12"] = _nanmean(nzv) / s
        f["zero12"] = np.nansum((l12 == 0), axis=1) / np.maximum(np.sum(obs[:, -12:], axis=1), 1)
        f["zero36"] = np.nansum((Y[:, -36:] == 0), axis=1) / np.maximum(np.sum(obs[:, -36:], axis=1), 1)
        f["nobs"] = np.sum(obs, axis=1).astype(float)
        f["tr6"] = _nanmean(Y[:, -6:]) / _nanmean(Y[:, -12:-6])
        f["tr12"] = _nanmean(Y[:, -12:]) / _nanmean(Y[:, -24:-12])
        f["m12_prev"] = _nanmean(Y[:, -24:-12]) / s
    for k in ("tr6", "tr12"):
        f[k] = np.where(np.isfinite(f[k]), f[k], np.nan)
    last_nz = np.where(nz.any(axis=1), nz.shape[1] - 1 - np.argmax(nz[:, ::-1], axis=1), -999)
    f["msl"] = np.where(last_nz > -999, T - last_nz, 99).astype(float)
    # dominant gap between orders over the last 12 months
    gap = np.full(n, np.nan)
    rec = nz[:, -13:]
    for i in range(n):
        idx = np.flatnonzero(rec[i])
        if len(idx) >= 2:
            d = np.diff(idx)
            vals, cnt = np.unique(d, return_counts=True)
            gap[i] = vals[np.argmax(cnt)]
    f["gap"] = gap
    # group (family x region) level and trend
    G = P.G[P.gpos[rows], : T + 1]
    with np.errstate(all="ignore"):
        f["grp_tr12"] = G[:, -12:].sum(1) / G[:, -24:-12].sum(1)
        f["grp_tr3"] = G[:, -3:].sum(1) / G[:, -15:-12].sum(1)
    for k in ("grp_tr12", "grp_tr3"):
        f[k] = np.where(np.isfinite(f[k]), f[k], np.nan)
    f.update(candidate_history(P, T, rows, Y, s))
    return f, s, last_nz


# ------------------------------------------------------------------ candidate features
# Built for every row but only fed to a model once adopted in outputs/experiments/features.json
# (see feature_list). Each group was tested by celeris.lab on the two TUNE origins. All of them
# read months <= T only, straight from P.Y / P.mac, so tests/test_leakage.py's scramble covers them.
CANDIDATES = {
    "lags": [f"lag{k}" for k in range(2, 13)],
    "ewm": ["ewm5", "ewm2"],
    "qstats": ["med12", "max12", "yoy3"],
    "fam_agg": ["fam_yoy3", "fam_yoy12", "fam_mom3"],
    "sku_agg": ["sku_yoy3", "sku_yoy12", "sku_mom3"],
    "cus_agg": ["cus_yoy3", "cus_yoy12", "cus_mom3"],
    "macro_mom": [f"mx_{m}_{k}" for m in ("ism", "auto", "vehicle", "new", "industrial", "ev", "raw", "fuel")
                  for k in ("yoy", "d3")],
    "seas_more": ["seas2", "seas_nb", "sku_seas", "fam_seas"],
    "phase_more": [f"ph{g}_{k}" for g in (2, 3, 4, 6) for k in ("va", "vmed")],
    # intermittent-demand decomposition (Croston / SBA / TSB / ADIDA) as inputs for LightGBM:
    # order probability, size when an order comes, interval between orders, aggregated rates
    # the organiser's macro path to the TARGET month (macro_indicators.csv runs to 2028-05 as a forecast):
    # level change from the origin and year-on-year change at the target month. Look-ahead input
    # (declared door "macro_path"); in a backtest the path is the realised one, i.e. a perfect path.
    "macro_path": [f"mp_{m}_{k}" for m in ("ism", "auto", "vehicle", "new", "industrial", "ev", "raw", "fuel")
                   for k in ("d", "yoy")],
    # customer ordering calendar: share of a customer x region's series that ordered in the months at the
    # same cycle position as the target month (cycles of 1, 2, 3, 4, 6 and 12 months), months <= T only
    "cus_cal": [f"cc{g}" for g in (1, 2, 3, 4, 6, 12)] + ["cc_best"],
    # EV shift: the known EV-index path signed by powertrain (EV +1, ICE -1, Universal 0), so EV-only and
    # ICE-only series follow the index (which plateaus from late 2024) instead of extrapolating momentum;
    # plus 36 / 48-month levels. ev_path_* read the target month (door "macro_path").
    "ev_shift": ["ev_path_d", "ev_path_rel", "ev_mom12", "m36", "m48"],
    "ev_core": ["ev_path_d", "ev_path_rel"],          # the EV fix alone, without the long levels
    "ev_mom": ["ev_mom12"],
    "long_lvl": ["m36", "m48"],
    # leading indicators read at (target month - lead): PMI leads by 1-2 months, new vehicle orders and auto
    # production by 3-4, industrial utilisation by 2. Before T it is history, after T the organiser's path.
    "macro_lead": [f"ml_{m}{L}_{k}" for m, L in (("ism", 1), ("ism", 2), ("new", 3), ("new", 4), ("auto", 3), ("auto", 4), ("industrial", 2)) for k in ("d", "yoy")],
    # structural factors as of T (celeris.structural): latent level x season x family macro multiplier x EV
    # class factor, placed on the ordering cycle. Reads the macro path at the target month (door "macro_path").
    "struct": ["st_pred", "st_flat", "st_mac", "st_ev", "st_seas", "st_acc"],
    "struct_core": ["st_pred", "st_mac", "st_ev"],
    "intermittent": ["sba", "tsb", "tsb_prob", "cro_size", "cro_int", "adida3", "adida6"],
}
CANDIDATE_COLS = {c for g in CANDIDATES.values() for c in g}   # groups may share columns
MX_NAMES = ("ism", "auto", "vehicle", "new", "industrial", "ev", "raw", "fuel")
assert len(MX_NAMES) == len(MACRO_COLS)


def _ratio(a, b):
    with np.errstate(all="ignore"):
        r = a / b
    return np.where(np.isfinite(r), r, np.nan)


def _agg(P, T, key):
    """Sum of P.Y over series sharing `key`, months 0..T (NaN = 0). Returns (A, inverse index)."""
    u, inv = np.unique(key, return_inverse=True)
    A = np.zeros((len(u), T + 1))
    np.add.at(A, inv, np.nan_to_num(P.Y[:, : T + 1], nan=0.0))
    return A, inv


def candidate_history(P: Panel, T: int, rows: np.ndarray, Y, s) -> dict:
    n = len(rows)
    nan = np.full(n, np.nan)
    f = {}
    for k in range(2, 13):
        f[f"lag{k}"] = Y[:, -k] / s if Y.shape[1] >= k else nan
    for a in (0.5, 0.2):
        e = np.full(n, np.nan)
        for t in range(max(0, Y.shape[1] - 36), Y.shape[1]):
            v = Y[:, t]
            e = np.where(np.isnan(v), e, np.where(np.isnan(e), v, a * v + (1 - a) * e))
        f[f"ewm{int(a * 10)}"] = e / s
    l12 = Y[:, -12:]
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            f["med12"] = np.nanmedian(l12, axis=1) / s
            f["max12"] = np.nanmax(l12, axis=1) / s
    f["yoy3"] = _ratio(_nanmean(Y[:, -3:]), _nanmean(Y[:, -15:-12])) if T >= 14 else nan
    keys = {"fam": P.fam, "sku": P.static["sku_code"].values,
            "cus": np.nan_to_num(P.C[:, T], nan=-1) * 10 + P.reg}   # customer x region at the origin
    for name, key in keys.items():
        A, inv = _agg(P, T, key)
        A = A[inv[rows]]
        f[f"{name}_yoy3"] = _ratio(A[:, -3:].sum(1), A[:, -15:-12].sum(1)) if T >= 14 else nan
        f[f"{name}_yoy12"] = _ratio(A[:, -12:].sum(1), A[:, -24:-12].sum(1)) if T >= 23 else nan
        f[f"{name}_mom3"] = _ratio(4 * A[:, -3:].sum(1), A[:, -12:].sum(1)) if T >= 11 else nan
    f.update(_intermittent(Y, s, n))
    sign = np.select([P.static["power"].values[rows] == 1, P.static["power"].values[rows] == 0], [1.0, -1.0], 0.0)
    ev = MACRO_COLS.index("EV_Adoption_Index")
    f["ev_mom12"] = sign * ((P.mac[T, ev] / P.mac[T - 12, ev] - 1) if T >= 12 else np.nan)
    f["m36"] = _nanmean(Y[:, -36:]) / s
    f["m48"] = _nanmean(Y[:, -48:]) / s
    M = P.mac
    for j, m in enumerate(MX_NAMES):   # same order as MACRO_COLS
        f[f"mx_{m}_yoy"] = np.full(n, M[T, j] - M[T - 12, j] if T >= 12 else np.nan)
        f[f"mx_{m}_d3"] = np.full(n, M[T, j] - M[T - 3, j] if T >= 3 else np.nan)
    return f


def _intermittent(Y, s, n, alpha=0.1, beta=0.1):
    """Croston / SBA / TSB state after the last month of Y (months <= T only), scaled by s."""
    z, p, pr = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    q = np.zeros(n)
    for t in range(Y.shape[1]):
        y = Y[:, t]
        live = ~np.isnan(y)
        q[live] += 1
        nz = live & (y > 0)
        first = nz & np.isnan(z)
        upd = nz & ~first
        z[first], p[first] = y[first], q[first]
        z[upd] += alpha * (y[upd] - z[upd])
        p[upd] += alpha * (q[upd] - p[upd])
        q[nz] = 0
        pr[live & np.isnan(pr)] = 0.0
        pr[live] += beta * (nz[live].astype(float) - pr[live])
    f = {"sba": (1 - alpha / 2) * z / np.maximum(p, 1) / s, "tsb": pr * z / s, "tsb_prob": pr,
         "cro_size": z / s, "cro_int": p}
    # ADIDA: mean demand rate over non-overlapping 3- and 6-month buckets of the last 24 months
    for k in (3, 6):
        W = Y[:, -(24 // k) * k:] if Y.shape[1] >= 24 else Y[:, -(Y.shape[1] // k) * k:]
        if W.shape[1] < k:
            f[f"adida{k}"] = np.full(n, np.nan)
            continue
        B = np.nansum(W.reshape(n, -1, k), axis=2) / k       # bucket demand rates, oldest first
        e = B[:, 0].copy()
        for j in range(1, B.shape[1]):                        # simple exponential smoothing, alpha 0.3
            e = 0.3 * B[:, j] + 0.7 * e
        f[f"adida{k}"] = e / s
    return f


def candidate_target(P: Panel, T: int, h: int, rows: np.ndarray, Y, s) -> dict:
    """Target-month candidates; every month index read is <= T."""
    tau = T + h
    n = len(rows)
    k1 = int(np.ceil(h / 12)) * 12
    f = {}
    j2 = tau - k1 - 12
    f["seas2"] = Y[:, j2] / s if j2 >= 0 else np.full(n, np.nan)
    nb = [tau - k1 + d for d in (-1, 0, 1) if 0 <= tau - k1 + d <= T]
    f["seas_nb"] = _nanmean(Y[:, nb]) / s
    # same ordering-cycle phase over more cycles (ph{g}_v uses only the 2 latest): mean and median
    # of every same-phase month in the last 24 months
    for g in (2, 3, 4, 6):
        d0 = tau - g * int(np.ceil(h / g))
        idx = [d0 - g * j for j in range(24 // g) if d0 - g * j >= 0]
        vals = Y[:, idx]
        f[f"ph{g}_va"] = _nanmean(vals) / s
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                f[f"ph{g}_vmed"] = np.nanmedian(vals, axis=1) / s
    # customer calendar: R[c, t] = share of the customer-region's live series with an order in month t
    key = np.nan_to_num(P.C[:, T], nan=-1) * 10 + P.reg
    u, inv = np.unique(key, return_inverse=True)
    Yh = P.Y[:, : T + 1]
    live = ~np.isnan(Yh)
    num, den = np.zeros((len(u), T + 1)), np.zeros((len(u), T + 1))
    np.add.at(num, inv, (np.nan_to_num(Yh, nan=0) > 0).astype(float))
    np.add.at(den, inv, live.astype(float))
    with np.errstate(all="ignore"):
        R = (num / den)[inv[rows]]
    best, bestv = np.full(n, np.nan), np.full(n, -1.0)
    for g in (1, 2, 3, 4, 6, 12):
        d0 = tau - g * int(np.ceil(h / g))
        idx = [d0 - g * j for j in range(max(12 // g, 2)) if d0 - g * j >= 0][:4]
        v = _nanmean(R[:, idx]) if idx else np.full(n, np.nan)
        f[f"cc{g}"] = v
    # calendar strength: how far the best cycle's off-phase months sit below its on-phase months
    f["cc_best"] = np.nanmax(np.vstack([f[f"cc{g}"] for g in (2, 3, 4, 6)]), axis=0) - f["cc1"]
    from .structural import struct_block
    f.update(struct_block(P, T, h, rows, s))
    M = P.mac
    ev = MACRO_COLS.index("EV_Adoption_Index")
    sign = np.select([P.static["power"].values[rows] == 1, P.static["power"].values[rows] == 0], [1.0, -1.0], 0.0)
    f["ev_path_d"] = sign * (M[tau, ev] - M[T, ev])
    f["ev_path_rel"] = sign * (M[tau, ev] / M[T, ev] - 1)
    for m, L in (("ism", 1), ("ism", 2), ("new", 3), ("new", 4), ("auto", 3), ("auto", 4), ("industrial", 2)):
        j, t = MX_NAMES.index(m), tau - L
        f[f"ml_{m}{L}_d"] = np.full(n, M[t, j] - M[T, j])
        f[f"ml_{m}{L}_yoy"] = np.full(n, M[t, j] - M[t - 12, j] if t >= 12 else np.nan)
    for j, m in enumerate(MX_NAMES):
        f[f"mp_{m}_d"] = np.full(n, M[tau, j] - M[T, j])
        f[f"mp_{m}_yoy"] = np.full(n, M[tau, j] - M[tau - 12, j] if tau >= 12 else np.nan)
    mon = int(MONTHS[tau][5:])
    cols = [i for i in range(max(0, T - 35), T + 1) if int(MONTHS[i][5:]) == mon]
    for name, key in (("sku", P.static["sku_code"].values), ("fam", P.fam)):
        A, inv = _agg(P, T, key)
        A = A[inv[rows]]
        f[f"{name}_seas"] = _ratio(A[:, cols].mean(1), A[:, max(0, T - 35):].mean(1))
    return f


def target_block(P: Panel, T: int, h: int, rows: np.ndarray, hist: dict, s, last_nz):
    tau = T + h
    Y = P.Y[rows]
    f = {}
    f["h"] = np.full(len(rows), h, dtype=float)
    f["month"] = np.full(len(rows), int(MONTHS[tau][5:]), dtype=float)
    # same calendar month: latest year <= T, and mean of up to 3 years
    k1 = int(np.ceil(h / 12)) * 12
    v = [Y[:, tau - k1 - 12 * j] if tau - k1 - 12 * j >= 0 else np.full(len(rows), np.nan) for j in range(3)]
    f["seas1"] = v[0] / s
    f["seas3"] = _nanmean(np.vstack(v).T) / s
    f["seas_nz3"] = _nanmean((np.nan_to_num(np.vstack(v).T, nan=-1) > 0).astype(float)
                            + np.where(np.isnan(np.vstack(v).T), np.nan, 0))
    # ordering-cycle phase features
    for g in (2, 3, 4, 6):
        d0 = tau - g * int(np.ceil(h / g))
        idx = [d0 - g * j for j in range(max(12 // g, 2)) if d0 - g * j >= 0]
        vals = Y[:, idx]
        f[f"ph{g}_v"] = _nanmean(vals[:, :2]) / s
        f[f"ph{g}_nz"] = _nanmean((np.nan_to_num(vals, nan=-1) > 0) + np.where(np.isnan(vals), np.nan, 0))
    gap = hist["gap"]
    with np.errstate(all="ignore"):
        dist = tau - last_nz
        f["dist_last_nz"] = np.where(last_nz > -999, dist, 99).astype(float)
        f["phase_match"] = np.where(np.isnan(gap), np.nan, (dist % np.where(np.isnan(gap), 1, gap)) == 0).astype(float)
    # family x region seasonal index for target month (3y, <= T)
    G = P.G[P.gpos[rows], : T + 1]
    mon = int(MONTHS[tau][5:])
    cols = [i for i in range(max(0, T - 35), T + 1) if int(MONTHS[i][5:]) == mon]
    with np.errstate(all="ignore"):
        f["grp_seas"] = G[:, cols].mean(1) / G[:, max(0, T - 35):].mean(1)
    # lifecycle
    f["age"] = tau - P.launch[rows]
    f["to_eol"] = np.clip(P.eol[rows] - tau, -24, 60)
    # customer / channel at target month, and whether it changed since T
    f["customer"] = P.C[rows, tau]
    f["channel"] = P.H[rows, tau]
    f["cust_change"] = (P.C[rows, tau] != P.C[rows, T]).astype(float)
    # events
    reg = P.reg[rows]
    E = P.events_asof(T)
    f["holiday"] = E["hol"][reg, tau]
    f["disruption"] = E["dis"][reg, tau]
    f["price_rise"] = np.full(len(rows), E["price"][tau])
    f["announce"] = np.full(len(rows), E["announce"][tau])
    f["post_buy"] = np.full(len(rows), E["post"][tau])
    f["cust_event"] = E["cev"][rows, tau]
    f["export_dis"] = E["exp_dis"][tau] * (P.H[rows, tau] == P.chan_names.index("Export"))
    # macro: value 2 months before the target, but never later than the origin (no realised path)
    M = P.mac
    mi = min(tau - 2, T)
    for j, c in enumerate(MACRO_COLS[:6]):
        short = c.split("_")[0].lower() + str(j)
        f[f"mac_{short}"] = np.full(len(rows), M[mi, j])
        f[f"mac_{short}_d"] = np.full(len(rows), M[mi, j] - M[T, j])
    f.update(candidate_target(P, T, h, rows, Y[:, : T + 1], s))
    return f


def build(P: Panel, origins, cutoff: int | None, rows_mask=None, horizons=range(1, HORIZON + 1),
          with_target=True):
    """Stack (series, origin, h) rows. Targets after `cutoff` are excluded."""
    out = []
    allrows = np.arange(len(P.keys))
    for T in origins:
        rows = allrows if rows_mask is None else allrows[rows_mask]
        # series must exist and have some history by T
        has = (~np.isnan(P.Y[rows, : T + 1])).sum(1) >= 3
        rows = rows[has]
        if len(rows) == 0:
            continue
        hist, s, last_nz = history_block(P, T, rows)
        for h in horizons:
            tau = T + h
            if tau >= NM or (cutoff is not None and with_target and tau > cutoff):
                continue
            tb = target_block(P, T, h, rows, hist, s, last_nz)
            df = pd.DataFrame({**hist, **tb})
            df["row"] = rows
            df["T"] = T
            df["tau"] = tau
            df["s"] = s
            if with_target:
                df["y"] = P.Y[rows, tau]
                df["d"] = P.D[rows, tau]
                df = df[df["y"].notna()]
            # no demand before launch / after EOL (rule 5)
            df = df[(df["age"] >= 0) & (df["to_eol"] >= 0)]
            out.append(df)
    X = pd.concat(out, ignore_index=True)
    st = P.static.iloc[X["row"].values].reset_index(drop=True)
    for c in st.columns:
        X[c] = st[c].values
    for c in X.columns:
        if X[c].dtype == np.float64 and c not in ("y", "d", "s"):
            X[c] = X[c].astype(np.float32)
    return X


FEATURES_EXCLUDE = {"row", "T", "tau", "s", "y", "d"}


def adopted_candidates():
    """Candidate feature groups adopted by celeris.lab (outputs/experiments/features.json)."""
    import json
    from .config import OUT
    f = OUT / "experiments" / "features.json"
    if not f.exists():
        return set()
    return {c for g in json.load(open(f))["adopted"] for c in CANDIDATES[g]}


def feature_list(X, drop=(), adopted=None):
    """Model features: every built column except meta, `drop`, and candidate columns that are not
    adopted. `adopted` (a set of columns) overrides features.json - celeris.lab uses it for A/B."""
    use = adopted_candidates() if adopted is None else set(adopted)
    return [c for c in X.columns if c not in FEATURES_EXCLUDE and c not in drop
            and (c not in CANDIDATE_COLS or c in use)]
