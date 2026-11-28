"""Step 6 - tables the dashboard reads: data profile before vs after cleaning and
backtest accuracy by family, region, channel and horizon."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import CLEAN, OUT, RAW
from .models import MEMBERS, intermittent_baselines

EXP = OUT / "experiments"
TS_ALARM = 3.0


def profile():
    raw = pd.read_csv(RAW / "train.csv", low_memory=False)
    for c in ("Units_Sold", "Unit_Price_USD", "Revenue_USD"):
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    cl = pd.read_parquet(CLEAN / "train_clean.parquet")
    iso = raw["Date"].astype(str).str.fullmatch(r"\d{4}-\d{2}")
    rows = [
        ("rows", len(raw), len(cl)),
        ("duplicate Record_ID", int(raw["Record_ID"].duplicated().sum()), 0),
        ("non-ISO date strings", int((~iso).sum()), 0),
        ("distinct region labels", raw["Region"].nunique(), cl["Region"].nunique()),
        ("distinct channel labels", raw["Sales_Channel"].nunique(), cl["Sales_Channel"].nunique()),
        ("distinct customer labels", raw["Customer_Name"].nunique(), cl["Customer_Name"].nunique()),
        ("distinct SKU labels", raw["SKU_ID"].nunique(), cl["SKU_ID"].nunique()),
        ("missing region", int(raw["Region"].isna().sum()), int(cl["Region"].isna().sum())),
        ("missing family", int(raw["Product_Family"].isna().sum()), int(cl["Product_Family"].isna().sum())),
        ("missing units", int(raw["Units_Sold"].isna().sum()), int(cl["Units_Sold"].isna().sum())),
        ("negative units", int((raw["Units_Sold"] < 0).sum()), int((cl["Units_Sold"] < 0).sum())),
        ("units x price != revenue (>1%)",
         int(((raw["Units_Sold"] * raw["Unit_Price_USD"] - raw["Revenue_USD"]).abs() > 0.01 * raw["Revenue_USD"].abs()).sum()),
         int(((cl["Units_Sold"] * cl["Unit_Price_USD"] - cl["Revenue_USD"]).abs() > 0.01 * cl["Revenue_USD"].abs() + 0.01).sum())),
        ("total units", float(raw["Units_Sold"].sum()), float(cl["Units_Sold"].sum())),
    ]
    df = pd.DataFrame(rows, columns=["metric", "before", "after"])
    df.to_csv(OUT / "cleaning_before_after.csv", index=False)
    return df


def _metrics(df, by, col):
    g = df.groupby(by)
    return pd.DataFrame({
        "actual": g["d"].sum(),
        "forecast": g[col].sum(),
        "abs_err": g.apply(lambda x: np.abs(x["d"] - x[col]).sum(), include_groups=False),
    }).assign(WAPE=lambda x: x.abs_err / x.actual, bias=lambda x: (x.forecast - x.actual) / x.actual).reset_index()


def accuracy():
    from .features import MONTHS, Panel
    P = Panel()
    out = []
    from .features import MIDX
    from .models import SELECT_LAST
    for tag in ("19m", "18m", "12m"):
        # 18m = the 19m holdout without its first month (2025-04), which TUNE 2023-09 reaches at
        # h=19: the stages run before this fix saw that month, so 18m is the fully clean figure
        f = EXP / f"holdout_{'19m' if tag == '18m' else tag}.parquet"
        if not f.exists():
            continue
        h = pd.read_parquet(f)
        if tag == "18m":
            h = h[h["tau"] > MIDX[SELECT_LAST] + 1].reset_index(drop=True)
        for k, v in intermittent_baselines(P, h).items():   # history <= each row's origin T only
            h[k] = v
        h["sku"] = P.keys["SKU_ID"].values[h["row"].astype(int)]   # names, so the dashboard's SKU and
        cn = np.array([*P.cust_names, ""], dtype=object)             # customer filters reach the backtest
        h["customer_name"] = cn[np.nan_to_num(h["customer"].values, nan=len(P.cust_names)).astype(int)]
        h["family"] = np.array(P.fam_names)[h["family"].astype(int)]
        h["region"] = np.array(P.reg_names)[h["region"].astype(int)]
        h["channel"] = np.array(P.chan_names)[h["channel"].astype(int)]
        h["date"] = np.array(MONTHS)[h["tau"].astype(int)]
        models = [*(["final"] if "final" in h else []), "blend", *MEMBERS, "seasonal_naive", "ma12", "croston_sba", "tsb"]
        for m in models:
            for dim in ("all", "family", "region", "channel", "h", "date"):
                t = _metrics(h.assign(all="all"), dim, m)
                t.columns = ["key", *t.columns[1:]]
                t.insert(0, "dimension", dim)
                t.insert(0, "model", m)
                t.insert(0, "holdout", tag)
                out.append(t)
        h.to_parquet(OUT / f"backtest_{tag}.parquet")
    acc = pd.concat(out, ignore_index=True)
    acc.to_csv(OUT / "backtest_metrics.csv", index=False)
    s = acc[(acc.dimension == "all")][["holdout", "model", "WAPE", "bias"]]
    summary = {f"{r.holdout}|{r.model}": dict(WAPE=round(r.WAPE, 4), bias=round(r.bias, 4)) for r in s.itertuples()}
    cov = EXP / "coverage.json"
    if cov.exists():
        summary["coverage_p10_p90"] = json.load(open(cov))["holdout_coverage"]
    json.dump(summary, open(OUT / "backtest_summary.json", "w"), indent=1)
    return acc


def early_warning():
    """Per SKU-region tracking signal on the 19-month holdout.

    The classic signal (cumulative error / MAD, alarm at |TS| > 4) is calibrated for a few
    periods: summed over 19 months it fires on ~52% of perfectly unbiased series. We report it
    as ts_raw and alarm on the length-normalised signal cum_err / (1.25 * MAD * sqrt(n))
    (1.25 * MAD ~ sigma), which is ~N(0,1) for unbiased errors: |TS| > TS_ALARM (3) flags ~0.3%
    of unbiased series."""
    from .features import Panel
    f = EXP / "holdout_19m.parquet"
    if not f.exists():
        return None
    P = Panel()
    h = pd.read_parquet(f).sort_values(["row", "tau"])
    col = "final" if "final" in h else "blend"
    h["e"] = h[col] - h["d"]
    g = h.groupby("row")
    ew = pd.DataFrame({
        "actual": g["d"].sum(), "forecast": g[col].sum(), "abs_err": g["e"].apply(lambda x: x.abs().sum()),
        "cum_err": g["e"].sum(), "mad": g["e"].apply(lambda x: x.abs().mean()), "months": g.size()})
    ew["ts_raw"] = ew.cum_err / ew.mad.replace(0, np.nan)
    ew["tracking_signal"] = ew.cum_err / (1.25 * ew.mad.replace(0, np.nan) * np.sqrt(ew.months))
    ew["WAPE"] = ew.abs_err / ew.actual.replace(0, np.nan)
    ew["bias"] = ew.cum_err / ew.actual.replace(0, np.nan)
    ew["SKU_ID"] = P.keys.SKU_ID.values[ew.index]
    ew["Region"] = P.keys.Region.values[ew.index]
    ew = ew.reset_index(drop=True)
    ew.to_csv(OUT / "early_warning_backtest.csv", index=False)
    return ew


def run(log=print):
    p = profile()
    log(p.to_string(index=False))
    a = accuracy()
    ew = early_warning()
    if ew is not None:
        log(f"tracking-signal alarms (|TS|>{TS_ALARM}, length-normalised) on the 19-month holdout: "
            f"{(ew.tracking_signal.abs() > TS_ALARM).sum()} "
            f"of {len(ew)} series")
    log(a[(a.dimension == "all")][["holdout", "model", "WAPE", "bias"]].to_string(index=False))


if __name__ == "__main__":
    run()
