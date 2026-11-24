"""Checks on cleaning rules and on the pipeline outputs.

    pytest -q
Output checks are skipped when the pipeline has not been run yet.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from celeris.clean import norm_channel, norm_region, norm_sku, parse_month  # noqa: E402

OUT, CLEAN, RAW = ROOT / "outputs", ROOT / "data" / "clean", ROOT / "data" / "raw"
need = lambda p: pytest.mark.skipif(not p.exists(), reason=f"{p.name} not built - run run_pipeline.py")


# ------------------------------------------------------------ cleaning rules
@pytest.mark.parametrize("raw,exp", [
    ("2024-03", "2024-03"), ("2024/3", "2024-03"), ("03-2024", "2024-03"), ("Mar 2024", "2024-03"),
    ("March-2024", "2024-03"), ("2024-03-15", "2024-03"), ("2062-05", "2026-05"), (None, None)])
def test_parse_month(raw, exp):
    got = parse_month(raw)
    assert (got == exp) if exp else pd.isna(got)


@pytest.mark.parametrize("raw,exp", [("hyd-7", "HYD-007"), ("HYD_007", "HYD-007"), (" hyd 12 ", "HYD-012"),
                                     ("HYD007", "HYD-007")])
def test_norm_sku(raw, exp):
    assert norm_sku(raw) == exp


def test_norm_region_and_channel():
    assert norm_region("apac") == "Asia Pacific"
    assert norm_region("N. America") == "North America"
    assert norm_region("ME&A") == "Middle East & Africa"
    assert norm_channel("Tier 1 Distributor") == "Tier-1 Distributor"
    assert norm_channel("OEM-Direct") == "Direct OEM"
    assert pd.isna(norm_region("Mars"))


@need(CLEAN / "train_clean.parquet")
def test_clean_train_is_tidy():
    t = pd.read_parquet(CLEAN / "train_clean.parquet")
    assert t["Date"].str.fullmatch(r"\d{4}-\d{2}").all()
    assert not t.duplicated(["Date", "SKU_ID", "Region"]).any()
    assert t["Region"].nunique() == 6 and t["Sales_Channel"].nunique() == 4
    assert (t["Units_Sold"].dropna() >= 0).all()


@need(CLEAN / "train_clean.parquet")
def test_price_rule_4():
    """One price per SKU-month in every region, changing only on 1 January (2022-07..12 carry the
    EV-027 surcharge on top), and never 0."""
    t = pd.read_parquet(CLEAN / "train_clean.parquet")
    p = t["Unit_Price_USD"].round(2)
    assert (p > 0).all()
    assert (p.groupby([t["SKU_ID"], t["Date"]]).nunique() == 1).all(), "price differs across regions"
    base = p.where(~t["Date"].between("2022-07", "2022-12"))
    assert (base.groupby([t["SKU_ID"], t["Date"].str[:4]]).nunique() <= 1).all(), "price moved within a year"


@need(CLEAN / "demand.parquet")
def test_demand_never_below_shipments():
    d = pd.read_parquet(CLEAN / "demand.parquet")
    ok = d["Units_Sold"].notna() & d["Demand"].notna() & ~d["flag"].fillna("").str.contains("unit|one_off|dup")
    assert (d.loc[ok, "Demand"] >= d.loc[ok, "Units_Sold"] - 1e-6).mean() > 0.99


# ------------------------------------------------------------ submission
@need(OUT / "submission.csv")
def test_submission_shape_and_values():
    sub = pd.read_csv(OUT / "submission.csv")
    test = pd.read_csv(RAW / "test.csv")
    assert list(sub.columns) == ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]
    assert len(sub) == len(test) == 58219
    v = sub["Units_Sold_Forecast"]
    assert v.notna().all() and (v >= 0).all() and np.issubdtype(v.dtype, np.integer)
    assert sub["Date"].min() == "2026-11" and sub["Date"].max() == "2028-05"
    key = ["Date", "SKU_ID", "Region"]
    assert (sub[key].values == test[key].values).all(), "rows must match test.csv one to one"


@need(OUT / "forecast_detail.csv")
def test_forecast_revenue_uses_a_real_price():
    f = pd.read_csv(OUT / "forecast_detail.csv")
    assert (f["Price_USD"] > 0).all()


@need(OUT / "forecast_detail.csv")
def test_no_sales_after_eol_and_quantile_order():
    f = pd.read_csv(OUT / "forecast_detail.csv")
    sku = pd.read_parquet(CLEAN / "sku_master_clean.parquet").set_index("SKU_ID")
    eol = f["SKU_ID"].map(sku["EOL_Date"])
    after = eol.notna() & (f["Date"] > eol)
    assert (f.loc[after, "p50"] == 0).all()
    launch = f["SKU_ID"].map(sku["Launch_Date"])
    assert (f.loc[launch.notna() & (f["Date"] < launch), "p50"] == 0).all()
    assert ((f["p10"] <= f["p50"]) & (f["p50"] <= f["p90"])).all()


@need(OUT / "forecast_by_total.csv")
def test_hierarchy_sums():
    f = pd.read_csv(OUT / "forecast_detail.csv")
    tot = pd.read_csv(OUT / "forecast_by_total.csv").set_index("Date")["p50"]
    for lvl in ("product_family", "region", "sales_channel"):
        g = pd.read_csv(OUT / f"forecast_by_{lvl}.csv").groupby("Date")["p50"].sum()
        assert (g - tot).abs().max() == 0
    assert f["p50"].sum() == tot.sum()
