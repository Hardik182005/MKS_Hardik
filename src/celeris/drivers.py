"""Step 3b - drivers: which indicator leads which family and at what lag, whether that
lag is stable, the shift to EV, and an intermittency class per series.

Lead/lag is measured on year-over-year growth (removes level and seasonality) of family
demand vs the year-over-year change of each indicator shifted by 0..12 months.
COVID months (2020-02..2021-06 growth) are excluded so the lockdown shock does not
dominate the correlation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CLEAN, OUT
from .features import MACRO_COLS


def _yoy(s):
    return s / s.shift(12) - 1


def leadlag(fam_m, mac, window=None, maxlag=12):
    rows = []
    for fam, s in fam_m.items():
        g = _yoy(s)
        for c in MACRO_COLS:
            x = mac[c] - mac[c].shift(12)
            for lag in range(0, maxlag + 1):
                df = pd.concat([g, x.shift(lag)], axis=1, keys=["g", "x"]).dropna()
                df = df[~df.index.to_series().between("2020-02", "2021-06")]
                if window:
                    df = df[df.index.to_series().between(*window)]
                if len(df) < 12:
                    continue
                rows.append((fam, c, lag, df["g"].corr(df["x"]), len(df)))
    return pd.DataFrame(rows, columns=["family", "indicator", "lag", "corr", "n"])


def intermittency(d):
    """Syntetos-Boylan classes on observed months (missing rows are not zeros)."""
    out = []
    for (s, r), g in d.groupby(["SKU_ID", "Region"]):
        y = g.sort_values("Date")["Demand"].dropna().values
        nz = y[y > 0]
        if len(nz) < 2:
            out.append((s, r, np.nan, np.nan, "insufficient"))
            continue
        adi = len(y) / len(nz)
        cv2 = (nz.std() / nz.mean()) ** 2
        cls = ("smooth" if adi < 1.32 and cv2 < 0.49 else "erratic" if adi < 1.32 else
               "intermittent" if cv2 < 0.49 else "lumpy")
        out.append((s, r, adi, cv2, cls))
    return pd.DataFrame(out, columns=["SKU_ID", "Region", "ADI", "CV2", "demand_class"])


def pmi_elasticity(fam_m, mac, maxlag=6):
    """Per family: slope of demand YoY growth on the YoY change of ISM PMI, at the lag
    0..maxlag with the strongest positive correlation (COVID months excluded). Longer
    lags are excluded: at ~12 months YoY growth mean-reverts and gives spurious negative
    slopes. Used for the PMI what-if."""
    c = "ISM_Manufacturing_PMI"
    out = []
    for fam, s in fam_m.items():
        g = _yoy(s)
        best = None
        for lag in range(maxlag + 1):
            x = (mac[c] - mac[c].shift(12)).shift(lag)
            df = pd.concat([g, x], axis=1, keys=["g", "x"]).dropna()
            df = df[~df.index.to_series().between("2020-02", "2021-06")]
            if len(df) < 12:
                continue
            r = df["g"].corr(df["x"])
            if best is None or r > best[2]:
                best = (lag, np.polyfit(df["x"], df["g"], 1)[0], r, len(df))
        lag, slope, r, n = best
        out.append((fam, lag, max(slope, 0.0) if r > 0.2 else 0.0, r, n))
    return pd.DataFrame(out, columns=["family", "lag", "growth_per_pmi_point", "corr", "n"])


def run(log=print):
    d = pd.read_parquet(CLEAN / "demand.parquet")
    mac = pd.read_parquet(CLEAN / "macro_clean.parquet").set_index("Date")[MACRO_COLS].sort_index()
    sku = pd.read_parquet(CLEAN / "sku_master_clean.parquet").set_index("SKU_ID")
    fam_m = {f: g.groupby("Date")["Demand"].sum().sort_index() for f, g in d.groupby("Product_Family")}

    ll = leadlag(fam_m, mac)
    ll.to_csv(OUT / "macro_leadlag.csv", index=False)
    best = ll.loc[ll.groupby(["family", "indicator"])["corr"].apply(lambda s: s.abs().idxmax())]
    # stability: best lag found separately in each half of the history
    a = leadlag(fam_m, mac, ("2019-01", "2022-12"))
    b = leadlag(fam_m, mac, ("2023-01", "2026-10"))
    stab = []
    for (f, c), _ in best.groupby(["family", "indicator"]):
        ra = a[(a.family == f) & (a.indicator == c)]
        rb = b[(b.family == f) & (b.indicator == c)]
        if len(ra) and len(rb):
            ia, ib = ra["corr"].abs().idxmax(), rb["corr"].abs().idxmax()
            stab.append((f, c, ra.loc[ia, "lag"], ra.loc[ia, "corr"], rb.loc[ib, "lag"], rb.loc[ib, "corr"]))
    stab = pd.DataFrame(stab, columns=["family", "indicator", "lag_2019_22", "corr_2019_22", "lag_2023_26", "corr_2023_26"])
    stab["stable"] = ((stab.lag_2019_22 - stab.lag_2023_26).abs() <= 2) & (
        np.sign(stab.corr_2019_22) == np.sign(stab.corr_2023_26))
    best = best.merge(stab, on=["family", "indicator"], how="left")
    best.to_csv(OUT / "macro_best_lag.csv", index=False)

    el = pmi_elasticity(fam_m, mac)
    el.to_csv(OUT / "pmi_elasticity.csv", index=False)
    log("PMI elasticity (demand growth per PMI point): " +
        ", ".join(f"{r.family} {r.growth_per_pmi_point:+.3f}@lag{r.lag}" for r in el.itertuples()))

    # EV shift: share of demand by powertrain application per year
    d["power"] = d["SKU_ID"].map(sku["Powertrain_Application"])
    ev = d.groupby([d["Date"].str[:4], "power"])["Demand"].sum().unstack().fillna(0)
    ev = ev.div(ev.sum(1), axis=0).reset_index().rename(columns={"Date": "Year"})
    ev.to_csv(OUT / "ev_shift.csv", index=False)

    ic = intermittency(d)
    ic.to_csv(OUT / "intermittency.csv", index=False)
    top = best.loc[best.groupby("family")["corr"].apply(lambda s: s.abs().idxmax())]
    log("strongest leading indicator per family:")
    for _, r in top.iterrows():
        log(f"  {r.family:28s} {r.indicator:26s} lag {int(r.lag):2d}  corr {r['corr']:+.2f}  stable={r.stable}")
    log(f"EV share: {ev.set_index('Year').get('EV', pd.Series()).round(3).to_dict()}")
    log(f"intermittency classes: {ic.demand_class.value_counts().to_dict()}")
    return best, ic


if __name__ == "__main__":
    run()
