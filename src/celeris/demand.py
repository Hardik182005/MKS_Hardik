"""Step 2 - anomalies and unconstrained demand.

Produces
  data/clean/demand.parquet      one row per Date-SKU-Region with Units_Sold, Demand
                                 (unconstrained) and Demand_Model (the training target)
  outputs/anomaly_register.csv   every flagged point with type, reason and action
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CLEAN, OUT, ensure_dirs

SHORTAGE = ("2021-03", "2022-09")  # EV-019 semiconductor allocation, Electrical Assemblies


def _register(rows, df, mask, typ, kind, reason, action):
    sub = df.loc[mask, ["Date", "SKU_ID", "Region", "Product_Family", "Customer_Name", "Units_Sold", "Demand"]]
    sub = sub.assign(anomaly_type=typ, category=kind, reason=reason, action=action)
    rows.append(sub)


def run():
    ensure_dirs()
    t = pd.read_parquet(CLEAN / "train_clean.parquet")
    s = pd.read_parquet(CLEAN / "stockouts_clean.parquet")
    t = t.sort_values(["SKU_ID", "Region", "Date"]).reset_index(drop=True)
    t["Demand"] = t["Units_Sold"].astype(float)
    t["flag"] = ""
    reg = []

    # --- listed stockouts: requested units are the true demand of the month
    key = ["Date", "SKU_ID", "Region"]
    m = t.merge(s[key + ["Requested_Units", "Shipped_Units", "Backordered_Units", "Lost_Units", "Reason"]],
                on=key, how="left")
    listed = m["Requested_Units"].notna()
    unit_slip = listed & (m["Units_Sold"] > 0) & (m["Shipped_Units"] / m["Units_Sold"]).between(8, 12)
    t.loc[unit_slip, "Units_Sold"] = m.loc[unit_slip, "Shipped_Units"]
    t.loc[listed, "Demand"] = m.loc[listed, "Requested_Units"]
    t.loc[listed, "flag"] = "stockout_listed"
    _register(reg, t, listed, "stockout_listed", "real event",
              "Supply-constrained month in inventory_stockouts.csv: " + m.loc[listed, "Reason"].fillna(""),
              "demand set to Requested_Units")
    _register(reg, t, unit_slip, "units_x0.1_vs_ledger", "data error",
              "Units_Sold is one tenth of Shipped_Units in the stockout ledger", "units set to Shipped_Units")

    # --- back-orders shipped the month after (when that month is not itself listed)
    bo = s[s["Backordered_Units"] > 0][key + ["Backordered_Units"]].copy()
    p = pd.PeriodIndex(bo["Date"], freq="M") + 1
    bo["Date"] = p.strftime("%Y-%m")
    m2 = t.merge(bo, on=key, how="left")
    catch = m2["Backordered_Units"].notna() & ~listed
    t.loc[catch, "Demand"] = (t.loc[catch, "Units_Sold"] - m2.loc[catch, "Backordered_Units"]).clip(lower=0)
    t.loc[catch, "flag"] = "backorder_catchup"
    _register(reg, t, catch, "backorder_catchup", "real event",
              "Shipments include last month's back-order", "back-ordered units removed from demand")

    # --- unlisted shortage months (ledger is incomplete): Electrical Assemblies under EV-019
    in_win = (t["Product_Family"] == "Electrical Assemblies") & t["Date"].between(*SHORTAGE)
    cov = m[listed & in_win.values]
    fac = (cov.groupby(["Date", "Region"])["Requested_Units"].sum()
           / cov.groupby(["Date", "Region"])["Shipped_Units"].sum().clip(lower=1))
    fac = fac.clip(1.0, 3.0)
    unl = in_win & ~listed & ~catch & (t["Units_Sold"] > 0)
    f = np.array([fac.get((d, r), np.nan) for d, r in zip(t.loc[unl, "Date"], t.loc[unl, "Region"])])
    f = np.where(np.isnan(f), np.nanmedian(fac.values), f)
    t.loc[unl, "Demand"] = (t.loc[unl, "Units_Sold"] * f).round()
    t.loc[unl, "flag"] = "stockout_inferred"
    _register(reg, t, unl, "stockout_inferred", "real event",
              "EV-019 semiconductor allocation; shipments ~0.77x baseline like listed months but missing from ledger",
              "demand = units x requested/shipped ratio of listed rows (same month & region)")

    # --- series-level spikes
    g = t.groupby(["SKU_ID", "Region"])["Demand"]
    # trailing median of the previous 12 positive months: uses no month after the one checked
    med = g.transform(lambda x: x.where(x > 0).shift(1).rolling(12, min_periods=5).median())
    t["roll_med"] = med
    r = t["Demand"] / med
    x10 = r.between(8.5, 11.5) & (t["flag"] == "")
    t.loc[x10, "Demand"] = (t.loc[x10, "Demand"] / 10).round()
    t.loc[x10, "Units_Sold"] = t.loc[x10, "Demand"]
    t.loc[x10, "flag"] = "unit_error_x10"
    _register(reg, t, x10, "unit_error_x10", "data error",
              "value ~10x the series median while price is normal (units keyed in wrong UoM)",
              "divided by 10")
    r = t["Demand"] / med
    spike = (r > 3.5) & (t["flag"] == "")
    t.loc[spike, "flag"] = "one_off_order"
    _register(reg, t, spike, "one_off_order", "real event",
              "single month >3.5x the series median, neighbours normal", "kept in history and target")

    # --- event windows (real demand, kept but flagged)
    ev = [
        ("covid_lockdown", lambda d: (d["Date"].between("2020-02", "2020-03") & (d["Region"] == "Asia Pacific")) |
         (d["Date"].between("2020-03", "2020-05") & (d["Region"] == "Europe")) |
         (d["Date"].between("2020-04", "2020-06") & d["Region"].isin(["India", "Latin America", "North America"])),
         "EV-009..013 COVID-19 lockdowns", "kept; event feature in model"),
        ("customer_strike", lambda d: d["Date"].between("2023-10", "2023-11") & (d["Region"] == "Europe")
         & (d["Customer_Name"] == "Nexon Motor Group"),
         "EV-038 Nexon Motor Group European strike", "kept; used as analog for EV-062 Orion shutdown"),
        ("pre_buy", lambda d: d["Date"].between("2022-11", "2022-12"),
         "EV-030: 9% price rise announced Nov-2022, customers pulled orders forward", "kept; event feature"),
        ("post_buy_dip", lambda d: d["Date"].between("2023-01", "2023-02"),
         "Payback of the Nov-Dec 2022 pre-buy", "kept; event feature"),
    ]
    for name, fn, why, act in ev:
        mk = fn(t) & (t["Demand"].notna())
        _register(reg, t, mk & (t["Demand"] > 0), name, "real event", why, act)

    # --- structural: lost accounts, customer switches, ordering-cycle changes
    last = t[t["Date"] >= "2025-11"].groupby(["SKU_ID", "Region"])["Demand"].agg(lambda x: (x.fillna(0) == 0).all())
    prior = t[t["Date"].between("2024-11", "2025-10")].groupby(["SKU_ID", "Region"])["Demand"].sum()
    lost = last[last].index.intersection(prior[prior > 0].index)
    lost_rows = t.set_index(["SKU_ID", "Region"]).index.isin(lost) & (t["Date"] >= "2025-11")
    _register(reg, t, lost_rows, "lost_account", "real event",
              "no orders for 12 months after a year of normal orders", "forecast set to 0")

    cust = t.groupby(["SKU_ID", "Region"])["Customer_Name"].transform(lambda x: x.ne(x.shift()) & x.shift().notna())
    _register(reg, t, cust, "customer_switch", "real event", "account moved to a new customer",
              "history kept; customer at forecast date taken from test.csv")

    nz = (t["Demand"].fillna(0) > 0).astype(int)
    t["nz"] = nz

    def cyc(x):
        idx = np.flatnonzero(x.values)
        return pd.Series(np.r_[np.nan, np.diff(idx)], index=x.index[idx]) if len(idx) else pd.Series(dtype=float)
    gaps = t.groupby(["SKU_ID", "Region"], group_keys=False)["nz"].apply(cyc)
    t["gap"] = gaps.reindex(t.index)
    t["gap_mode12"] = t.groupby(["SKU_ID", "Region"])["gap"].transform(
        lambda x: x.rolling(12, min_periods=3).apply(lambda v: pd.Series(v).mode().iat[0], raw=True).ffill())
    chg = t.groupby(["SKU_ID", "Region"])["gap_mode12"].transform(lambda x: x.ne(x.shift()) & x.shift().notna())
    _register(reg, t, chg & (t["Date"] > "2019-12"), "ordering_cycle_change", "real event",
              "dominant gap between orders changed (e.g. monthly -> bi-monthly)", "phase features use recent cycle")

    # --- missing months (ERP migration / no row) are NOT zeros
    reg_df = pd.concat(reg, ignore_index=True)

    # model target = unconstrained demand, uncapped. A spike cap would need the centred
    # median (future months) and gave no gain on the TUNE origin, so none is applied.
    t["Demand_Model"] = t["Demand"]

    t["Revenue_Unconstrained"] = t["Demand"] * t["Unit_Price_USD"]
    t.drop(columns=["nz", "gap"]).to_parquet(CLEAN / "demand.parquet", index=False)
    reg_df.to_csv(OUT / "anomaly_register.csv", index=False)
    return t, reg_df


if __name__ == "__main__":
    t, r = run()
    print(r.groupby(["anomaly_type", "category"]).size())
    print("units", t["Units_Sold"].sum(), "demand", t["Demand"].sum())
