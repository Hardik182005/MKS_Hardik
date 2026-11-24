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
    return f, s, last_nz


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


def feature_list(X, drop=()):
    return [c for c in X.columns if c not in FEATURES_EXCLUDE and c not in drop]
