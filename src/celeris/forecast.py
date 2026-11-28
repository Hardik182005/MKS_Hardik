"""Step 5 - final ensemble, ranges, business rules, submission.

Uses the configuration frozen by experiments.py (features dropped, member params,
rounds, blend weights). Trains every member on all targets up to 2026-10 and
forecasts h = 1..19 from origin 2026-10.

Ranges: scale-normalised residuals r = (actual - P50) / s from the TUNE backtest are
bucketed by horizon band and intermittency; their 10th/90th percentiles give P10/P90.
Coverage is measured on the holdout (never used for calibration of the reported
number); the final bands are re-calibrated on TUNE + holdout residuals.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import CLEAN, OUT
from .features import MIDX, MONTHS, Panel, build, feature_list
from . import guardrail
from .models import MEMBERS, apply_blend, member_params, selection_rows, fit_predict, train_origins

EXP = OUT / "experiments"
FC_T = MIDX["2026-10"]


# ------------------------------------------------------------------ ranges
def _buckets(P, df):
    hb = pd.cut(df["h"], [0, 3, 6, 12, 19], labels=False)
    Y = P.Y
    z = np.array([np.nanmean(Y[r, max(0, t - 11):t + 1] == 0) if not np.all(np.isnan(Y[r, max(0, t - 11):t + 1]))
                  else 0 for r, t in zip(df["row"].values, df["T"].values)])
    zb = np.digitize(z, [0.05, 0.3])
    return hb.values * 3 + zb


def fit_bands(P, frames, selection=True, level=0.80):
    """P10/P90 residual quantiles at nominal `level` (quantiles (1-level)/2, (1+level)/2).
    With selection=True (the calibration whose coverage is reported) every frame must stop at
    SELECT_LAST; only the final production bands, fitted after the holdout is scored, pass
    selection=False to add the holdout residuals."""
    from .models import assert_selection
    res = []
    for f in frames:
        if selection:
            assert_selection(f["tau"].values, "fit_bands")
        r = (f["d"] - f["p50"]) / f["s"]
        res.append(pd.DataFrame({"b": _buckets(P, f), "r": r.values}))
    R = pd.concat(res)
    lo, hi = (1 - level) / 2, (1 + level) / 2
    q = R.groupby("b")["r"].quantile([lo, hi]).unstack()
    q.columns = ["q10", "q90"]
    glob = R["r"].quantile([lo, hi]).values
    return q, glob


BAND_GRID = [0.80, 0.82, 0.84, 0.86, 0.88, 0.90, 0.92]


def choose_band_level(P, tunes, target=0.80):
    """Shift margin for the ranges, chosen on the TUNE origins only. Bands fitted on one past
    origin under-cover the next when demand shifts. Fit on TUNE A, measure coverage on TUNE B and
    the other way round; take the smallest nominal level whose coverage is >= target in BOTH
    directions (the idea of adaptive conformal inference, Gibbs & Candes 2021, with the coverage
    loss measured between two past origins). Returns (level, {level: (cov A->B, cov B->A)})."""
    if len(tunes) < 2:
        return target, {}
    a, b = tunes[:2]
    curve = {}
    for L in BAND_GRID:
        cov = []
        for src, dst in ((a, b), (b, a)):
            p10, p90 = apply_bands(P, dst, *fit_bands(P, [src], level=L))
            cov.append(float(((dst["d"] >= p10) & (dst["d"] <= p90)).mean()))
        curve[L] = tuple(cov)
    ok = [L for L in BAND_GRID if min(curve[L]) >= target]
    return (ok[0] if ok else BAND_GRID[-1]), curve


def apply_bands(P, df, q, glob):
    b = _buckets(P, df)
    q10 = pd.Series(b).map(q["q10"]).fillna(glob[0]).values
    q90 = pd.Series(b).map(q["q90"]).fillna(glob[1]).values
    p10 = np.clip(df["p50"].values + q10 * df["s"].values, 0, None)
    p90 = np.clip(df["p50"].values + q90 * df["s"].values, 0, None)
    return np.minimum(p10, df["p50"].values), np.maximum(p90, df["p50"].values)


# ------------------------------------------------------------------ rules learned from history
def launch_curves(d, sku):
    """Successor ramp (share of predecessor pre-launch level, total over regions) by month
    since launch, and predecessor run-down between successor launch and its EOL."""
    ramps, runs = [], []
    for new, r in sku[sku["Replaces_SKU"].notna() & (sku["Launch_Date"] < "2026-01")].iterrows():
        old = d[d["SKU_ID"] == r["Replaces_SKU"]].groupby("Date")["Demand"].sum()
        nw = d[d["SKU_ID"] == new].groupby("Date")["Demand"].sum()
        base = old[old.index < r["Launch_Date"]].tail(12).mean()
        if not base or np.isnan(base):
            continue
        nw = nw[nw.index >= r["Launch_Date"]]
        ramps.append((nw.values[:24] / base))
        runs += list(old[old.index >= r["Launch_Date"]].values / base)
    L = max(len(x) for x in ramps)
    M = np.full((len(ramps), L), np.nan)
    for i, x in enumerate(ramps):
        M[i, :len(x)] = x
    ramp = pd.Series(np.nanmedian(M, axis=0)).rolling(3, center=True, min_periods=1).mean().to_numpy(copy=True)
    ramp[:2] = np.nanmedian(M[:, :2], axis=0)  # keep the slow start unsmoothed
    return ramp, float(np.median(runs))


def strike_factor(d):
    """Nexon Motor Group Europe strike (EV-038, 2023-10..11): demand vs the 6 months before."""
    n = d[(d["Customer_Name"] == "Nexon Motor Group") & (d["Region"] == "Europe")].groupby("Date")["Demand"].sum()
    base = n["2023-03":"2023-09"].drop("2023-08", errors="ignore").mean()
    return float(n["2023-10":"2023-11"].mean() / base)


# ------------------------------------------------------------------ main
def run(log=print):
    cfg_a = json.load(open(EXP / "ablation.json"))
    best = json.load(open(EXP / "best_params.json"))
    rw = json.load(open(EXP / "rounds_weights.json"))
    drop, rounds = cfg_a["drop"], rw["rounds"]   # blend weights: apply_blend(..., rw)
    P = Panel()
    d = pd.read_parquet(CLEAN / "demand.parquet")
    sku = pd.read_parquet(CLEAN / "sku_master_clean.parquet").set_index("SKU_ID")
    te = pd.read_parquet(CLEAN / "test_clean.parquet")

    test_rows = np.array(sorted({P.sid[k] for k in zip(te.SKU_ID, te.Region)}))
    mask = np.zeros(len(P.keys), bool)
    mask[test_rows] = True

    vf = EXP / "variants.json"
    var = json.load(open(vf)) if vf.exists() else dict(stride=2, seeds=[42])
    X = build(P, train_origins(FC_T, "2020-01", var["stride"]), cutoff=FC_T)
    F = build(P, [FC_T], cutoff=None, rows_mask=mask, with_target=False)
    feats = feature_list(X, drop)
    log(f"final train rows {len(X):,}  forecast rows {len(F):,}  features {len(feats)}")
    preds = {}
    for name in MEMBERS:
        preds[name] = fit_predict(name, X, F, feats, member_params(best, name, var), rounds[name], var["seeds"])
        log(f"  {name} done; total {preds[name].sum():,.0f}")
    F["p50"] = apply_blend(preds, F["h"].values, rw)
    F["p50_raw"] = F["p50"]
    F["risk"] = ""
    if (EXP / "guardrail.json").exists():
        prm, _ = guardrail.load()
        rng = guardrail.ranges(P, train_origins(FC_T, "2020-01", var["stride"]))
        st = guardrail.stats(P, F, rng)
        F["p50"] = guardrail.apply(F["p50"].values, st, prm)
        # risk flags for the early-warning view (whether or not a guard changed the number)
        F["risk"] = np.select(
            [st["nobs"].values < 12, st["dormant"].values, st["ood"].values,
             F["p50_raw"].values > 2 * st["max24"].values],
            ["short history (<12 months)", "dormant (last 6 months zero)", "inputs outside training range",
             "model > 2x 24-month peak"], "")
        log(f"guardrails {prm}: total {F.p50_raw.sum():,.0f} -> {F.p50.sum():,.0f} "
            f"(dormant {st.dormant.mean():.1%}, ood {st.ood.mean():.1%})")

    # ---- PMI what-if: the whole PMI path moves by +/-3 points from the origin; each family
    # responds with its measured growth-per-PMI-point after its lead time (drivers.py)
    el = pd.read_csv(OUT / "pmi_elasticity.csv").set_index("family")
    fam = np.array(P.fam_names)[F["family"].astype(int)]
    slope = pd.Series(fam).map(el["growth_per_pmi_point"]).fillna(0).values
    lag = pd.Series(fam).map(el["lag"]).fillna(3).values
    hit = F["h"].values > lag
    for k, dv in {"pmi_m3": -3.0, "pmi_p3": 3.0}.items():
        F[k] = F["p50"] * np.where(hit, np.clip(1 + slope * dv, 0, None), 1.0)

    # ---- ranges
    tunes = []
    for f in ("tune_preds.parquet", "tune2_preds.parquet"):   # both TUNE origins when available
        if (EXP / f).exists():
            t = selection_rows(pd.read_parquet(EXP / f))   # bands never see a holdout target month
            t["p50"] = t["final"] if "final" in t else apply_blend(t, t["h"].values, rw)
            tunes.append(t)
    hold = pd.read_parquet(EXP / "holdout_19m.parquet")
    hold["p50"] = hold["final"] if "final" in hold else hold["blend"]
    level, curve = choose_band_level(P, tunes)            # TUNE only, frozen before the holdout
    log("band level cross-origin coverage: " + "  ".join(f"{k:.2f}:{v[0]:.3f}/{v[1]:.3f}" for k, v in curve.items()))
    log(f"band level chosen on TUNE: {level:.2f}")
    q, g = fit_bands(P, tunes, level=level)
    p10, p90 = apply_bands(P, hold, q, g)
    cov = float(((hold["d"] >= p10) & (hold["d"] <= p90)).mean())
    log(f"holdout P10-P90 coverage (bands from {len(tunes)} TUNE origin(s) only): {cov:.3f}")
    q, g = fit_bands(P, [*tunes, hold], selection=False, level=level)   # production bands, after holdout scoring
    F["p10"], F["p90"] = apply_bands(P, F, q, g)
    json.dump(dict(holdout_coverage=cov, band_level=level,
                   cross_origin_coverage={f"{k:.2f}": v for k, v in curve.items()}),
              open(EXP / "coverage.json", "w"), indent=1)

    F["SKU_ID"] = P.keys.SKU_ID.values[F["row"]]
    F["Region"] = P.keys.Region.values[F["row"]]
    F["Date"] = [MONTHS[t] for t in F["tau"]]
    out = te[["Date", "SKU_ID", "Region", "Product_Family", "Customer_Name", "Sales_Channel"]].merge(
        F[["Date", "SKU_ID", "Region", "p10", "p50", "p90", "pmi_m3", "pmi_p3", "risk"]], on=["Date", "SKU_ID", "Region"], how="left")
    out["rule"] = ""

    # ---- lost accounts: zero demand in every observed month of the last 12
    # same definition as the anomaly register (demand.py): 12 zero months after a year with orders.
    # Replayed at 2023-03..2025-03 this never fires; without the prior-year check it fired on
    # 1-2-month-old series that all came back, so the check matters.
    last = d[d["Date"] >= "2025-11"].groupby(["SKU_ID", "Region"])["Demand"].agg(lambda x: (x.fillna(0) == 0).all())
    prior = d[d["Date"].between("2024-11", "2025-10")].groupby(["SKU_ID", "Region"])["Demand"].sum()
    lost = set(last[last].index.intersection(prior[prior > 0].index))
    lm = np.array([(s, r) in lost for s, r in zip(out.SKU_ID, out.Region)])
    out.loc[lm, ["p10", "p50", "p90", "pmi_m3", "pmi_p3"]] = 0
    out.loc[lm, "rule"] = "lost_account"

    # ---- zero after EOL. (A predecessor run-down multiplier after the successor launches was
    # replayed at both TUNE origins by `celeris.research rundown` and raised WAPE on the affected
    # rows at both - 0.477 -> 0.577 and 0.450 -> 0.520 - so it is not applied; the model's own
    # lifecycle features (age, to_eol) carry the run-down.)
    ramp, _ = launch_curves(d, sku)
    log(f"launch ramp (first 8 months) {np.round(ramp[:8], 2).tolist()}")
    vals = ["p10", "p50", "p90", "pmi_m3", "pmi_p3"]
    eol = out.SKU_ID.map(sku["EOL_Date"])
    m = eol.notna() & (out.Date > eol)
    out.loc[m, vals] = 0
    out.loc[m, "rule"] = "after_eol"

    # ---- new launches with no history: predecessor level x ramp, split over launch regions
    for new, r in sku[sku["Replaces_SKU"].notna() & (sku["Launch_Date"] >= "2026-11")].iterrows():
        old = d[d["SKU_ID"] == r["Replaces_SKU"]].groupby("Date")["Demand"].sum()
        base = old.tail(12).mean()
        m = (out.SKU_ID == new)
        nreg = out.loc[m, "Region"].nunique()
        k = (pd.PeriodIndex(out.loc[m, "Date"], freq="M") - pd.Period(r["Launch_Date"], freq="M")).map(lambda p: p.n)
        k = np.asarray(k)
        lvl = np.where(k >= 0, base * ramp[np.clip(k, 0, len(ramp) - 1)] / nreg, 0)
        out.loc[m, "p50"] = lvl
        out.loc[m, "p10"] = lvl * 0.4
        out.loc[m, "p90"] = lvl * 1.8
        out.loc[m, "pmi_m3"] = out.loc[m, "pmi_p3"] = lvl
        out.loc[m, "rule"] = np.where(k >= 0, "new_launch_ramp", "before_launch")

    # ---- EV-062 Orion Driveline NA shutdown 2027-07..08: Nexon strike analog
    f = strike_factor(d)
    m = (out.Customer_Name == "Orion Driveline") & (out.Region == "North America") & out.Date.between("2027-07", "2027-08")
    ref = (out.Customer_Name == "Orion Driveline") & (out.Region == "North America") & out.Date.isin(
        ["2027-04", "2027-05", "2027-06", "2027-09", "2027-10", "2027-11"])
    base = out[ref].groupby(["SKU_ID"])["p50"].mean()
    adj = out.loc[m, "SKU_ID"].map(base).fillna(0) * f
    for c in vals:
        out.loc[m, c] = np.minimum(out.loc[m, c], adj * (out.loc[m, c] / out.loc[m, "p50"].replace(0, np.nan)).fillna(1))
    out.loc[m, "rule"] = "customer_shutdown_EV062"
    log(f"EV-062 analog factor {f:.2f} applied to {int(m.sum())} rows")

    # ---- anything still missing (series with < 3 observed months): their mean
    miss = out["p50"].isna()
    if miss.any():
        mean = d.groupby(["SKU_ID", "Region"])["Demand"].mean()
        mv = [mean.get((s, r), 0.0) for s, r in zip(out.loc[miss, "SKU_ID"], out.loc[miss, "Region"])]
        out.loc[miss, "p50"] = mv
        out.loc[miss, ["pmi_m3", "pmi_p3"]] = np.c_[mv, mv]
        out.loc[miss, "p10"] = np.array(mv) * 0.4
        out.loc[miss, "p90"] = np.array(mv) * 1.8
        out.loc[miss, "rule"] = "short_history_mean"
    log(f"rules: {out['rule'].value_counts().to_dict()}")

    for c in vals:
        out[c] = out[c].fillna(0).clip(lower=0).round().astype(int)
    out["p10"] = np.minimum(out["p10"], out["p50"])
    out["p90"] = np.maximum(out["p90"], out["p50"])
    price = d[d["Unit_Price_USD"] > 0].sort_values("Date").groupby("SKU_ID")["Unit_Price_USD"].last()
    # list prices rise 4.5% on 2027-01 (EV-059) and 4.0% on 2028-01 (EV-065)
    yrf = np.where(out.Date >= "2028-01", 1.045 * 1.04, np.where(out.Date >= "2027-01", 1.045, 1.0))
    out["Price_USD"] = out.SKU_ID.map(price).fillna(d["Unit_Price_USD"].median()) * yrf
    out["Revenue_P50"] = out["p50"] * out["Price_USD"]

    sub = out[["Date", "SKU_ID", "Region"]].copy()
    sub["Units_Sold_Forecast"] = out["p50"].values
    assert len(sub) == len(te) and sub["Units_Sold_Forecast"].notna().all() and (sub["Units_Sold_Forecast"] >= 0).all()
    sub.to_csv(OUT / "submission.csv", index=False)
    out.to_csv(OUT / "forecast_detail.csv", index=False)

    # hierarchy: bottom-up totals (every level is a sum of SKU-region rows, so they add up)
    for lvl in (["Date"], ["Date", "Product_Family"], ["Date", "Region"], ["Date", "Sales_Channel"]):
        name = "total" if len(lvl) == 1 else lvl[1].lower()
        out.groupby(lvl)[["p10", "p50", "p90", "Revenue_P50"]].sum().reset_index().to_csv(
            OUT / f"forecast_by_{name}.csv", index=False)
    log(f"submission rows {len(sub):,}  total P50 {sub['Units_Sold_Forecast'].sum():,}  "
        f"P10 {out['p10'].sum():,}  P90 {out['p90'].sum():,}")
    return out


if __name__ == "__main__":
    run()
