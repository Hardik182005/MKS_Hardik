"""Cleaning must be prefix-invariant: running clean + demand on the raw files cut at origin T
has to reproduce the stored history <= T exactly. A cleaning rule that compares a month with
later months (a centred median, a backfill, a full-sample threshold) breaks this and fails here.
Runs the pipeline twice in a temp dir (about a minute); nothing in the project is written."""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RAW = ROOT / "data/raw"
pytestmark = pytest.mark.skipif(not (RAW / "train.csv").exists(), reason="raw data not present")

DATED = {"train.csv": "Date", "inventory_stockouts.csv": "Date", "macro_indicators.csv": "Date"}
KEY = ["Date", "SKU_ID", "Region"]
COLS = ["Units_Sold", "Unit_Price_USD", "Demand", "Demand_Model", "Customer_Name", "Sales_Channel", "flag"]


def _run(tmp, monkeypatch, T):
    from celeris import clean, demand
    from celeris.clean import parse_month
    raw, cl, out = tmp / "raw", tmp / "clean", tmp / "out"
    for p in (raw, cl, out):
        p.mkdir(parents=True)
    for f in RAW.glob("*.csv"):
        if f.name in DATED and T is not None:
            d = pd.read_csv(f, dtype=str)
            d[d[DATED[f.name]].map(parse_month) <= T].to_csv(raw / f.name, index=False)
        else:
            shutil.copy(f, raw / f.name)
    for mod, attrs in ((clean, dict(RAW=raw, CLEAN=cl, OUT=out)), (demand, dict(CLEAN=cl, OUT=out))):
        for k, v in attrs.items():
            monkeypatch.setattr(mod, k, v)
        monkeypatch.setattr(mod, "ensure_dirs", lambda: None)
    clean.run()
    demand.run()
    return pd.read_parquet(cl / "demand.parquet")


@pytest.mark.parametrize("origin", ["2023-09"])
def test_cleaning_is_prefix_invariant(tmp_path, monkeypatch, origin):
    full = _run(tmp_path / "full", monkeypatch, None)
    cut = _run(tmp_path / "cut", monkeypatch, origin)
    a = full[full.Date <= origin].set_index(KEY).sort_index()
    b = cut.set_index(KEY).sort_index()
    assert a.index.equals(b.index), "cut run has different (Date, SKU, Region) keys"
    bad = []
    for c in (c for c in COLS if c in a.columns):
        x, y = a[c], b[c]
        if x.dtype.kind in "fi":
            same = np.isclose(x.values.astype(float), y.values.astype(float), equal_nan=True)
        else:
            same = ((x == y) | (x.isna() & y.isna())).values
        if not same.all():
            bad.append(f"{c}: {int((~same).sum())} rows")
    assert not bad, f"history <= {origin} depends on later months: {bad}"
