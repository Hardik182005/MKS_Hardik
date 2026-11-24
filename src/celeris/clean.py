"""Step 1 - cleaning.

Turns the raw ERP extract into one clean row per Date-SKU-Region and logs every
fix in a machine-readable data-quality register (outputs/dq_issues.csv).
"""
from __future__ import annotations

import difflib
import re

import numpy as np
import pandas as pd

from .config import CLEAN, OUT, RAW, REGIONS, ensure_dirs

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


class DQLog:
    """Collects issue counts: (file, issue_type, rows_affected, action)."""

    def __init__(self):
        self.rows = []

    def add(self, file, issue, n, action, detail=""):
        n = int(n)
        if n:
            self.rows.append(dict(file=file, issue_type=issue, rows_affected=n,
                                  action=action, detail=detail))

    def frame(self):
        return pd.DataFrame(self.rows, columns=["file", "issue_type", "rows_affected", "action", "detail"])


# ---------------------------------------------------------------- parsers
def parse_month(x) -> str | float:
    """Parse the seven date spellings seen in the extract into YYYY-MM."""
    if not isinstance(x, str):
        return np.nan
    s = x.strip()
    m = re.fullmatch(r"(\d{4})[-/](\d{1,2})(?:[-/]\d{1,2})?", s)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
    else:
        m = re.fullmatch(r"(\d{1,2})[-/](\d{4})", s)
        if m:
            mo, y = int(m.group(1)), int(m.group(2))
        else:
            m = re.fullmatch(r"([A-Za-z]{3})[a-z]*[\s-](\d{4})", s)
            if not m:
                return np.nan
            mo, y = MONTHS[m.group(1).lower()], int(m.group(2))
    if y == 2062:  # transposed digits of 2026 (Year column confirms)
        y = 2026
    return f"{y:04d}-{mo:02d}"


def norm_sku(s):
    if not isinstance(s, str):
        return np.nan
    s = s.strip().upper().replace("_", "-").replace(" ", "")
    m = re.fullmatch(r"([A-Z]{3})-?(\d{1,3})", s)
    return f"{m.group(1)}-{int(m.group(2)):03d}" if m else np.nan


REGION_ALIASES = {
    "APAC": "Asia Pacific", "ASIA-PACIFIC": "Asia Pacific", "EU": "Europe",
    "LATAM": "Latin America", "LATIN-AMERICA": "Latin America",
    "N. AMERICA": "North America", "ME&A": "Middle East & Africa", "MEA": "Middle East & Africa",
    "MIDDLE EAST AND AFRICA": "Middle East & Africa",
}


def norm_region(s):
    if not isinstance(s, str):
        return np.nan
    u = s.strip().upper()
    for r in REGIONS:
        if u == r.upper():
            return r
    return REGION_ALIASES.get(u, np.nan)


def norm_channel(s):
    if not isinstance(s, str):
        return np.nan
    k = re.sub(r"[^a-z0-9]", "", s.lower())
    return {"directoem": "Direct OEM", "oemdirect": "Direct OEM",
            "tier1distributor": "Tier-1 Distributor", "t1distributor": "Tier-1 Distributor",
            "aftermarket": "Aftermarket", "export": "Export"}.get(k, np.nan)


def build_customer_mapper(names: pd.Series):
    """Map typos/case/suffix variants to the canonical customer list.

    Canonical names are the frequent spellings (>1% of rows). Everything else
    is matched on a squashed key with difflib.
    """
    vc = names.value_counts()
    canon = vc[vc > len(names) * 0.01].index.tolist()
    sq = lambda x: re.sub(r"[^a-z]", "", re.sub(r"\binc\.?$", "", x.strip().lower()))
    keys = {sq(c): c for c in canon}
    out = {}
    for n in vc.index:
        k = sq(n)
        if k in keys:
            out[n] = keys[k]
        else:
            best = difflib.get_close_matches(k, list(keys), n=1, cutoff=0.8)
            out[n] = keys[best[0]] if best else n
    return out, canon


# ---------------------------------------------------------------- train
def clean_train(sku: pd.DataFrame, events: pd.DataFrame, log: DQLog):
    raw = pd.read_csv(RAW / "train.csv", dtype=str)
    F = "train.csv"
    n0 = len(raw)
    t = raw.copy()

    # 1. duplicate loads: keep latest Load_Timestamp per Record_ID
    t["Load_Timestamp"] = pd.to_datetime(t["Load_Timestamp"], errors="coerce")
    dup = t.duplicated("Record_ID", keep=False)
    t = t.sort_values("Load_Timestamp", na_position="first").drop_duplicates("Record_ID", keep="last")   # an untimed load never wins
    log.add(F, "duplicate_record_id", n0 - len(t), "kept latest Load_Timestamp",
            f"{int(dup.sum())} rows shared a Record_ID")

    # 2. dates
    t["Date_raw"] = t["Date"]
    t["Date"] = t["Date_raw"].map(parse_month)
    nonstd = ~t["Date_raw"].str.fullmatch(r"\d{4}-\d{2}")
    log.add(F, "non_standard_date_format", nonstd.sum(), "parsed to YYYY-MM")
    log.add(F, "corrupt_year_2062", t["Date_raw"].str.startswith("2062").sum(), "corrected to 2026")
    ym = t["Year"].astype(str) + "-" + t["Month"].astype(str).str.zfill(2)
    log.add(F, "year_month_disagree_with_date", (ym != t["Date"]).sum(), "Date trusted, Year/Month rebuilt")
    t["Year"] = t["Date"].str[:4].astype(int)
    t["Month"] = t["Date"].str[5:].astype(int)

    # 3. keys and labels
    t["SKU_raw"] = t["SKU_ID"]
    t["SKU_ID"] = t["SKU_raw"].map(norm_sku)
    log.add(F, "sku_id_format", (t["SKU_raw"] != t["SKU_ID"]).sum(), "normalised to AAA-NNN")
    unknown = ~t["SKU_ID"].isin(sku["SKU_ID"])
    log.add(F, "sku_not_in_master", unknown.sum(), "dropped")
    t = t[~unknown]

    reg = t["Region"].map(norm_region)
    log.add(F, "region_label_variant", (t["Region"].notna() & (reg != t["Region"])).sum(), "mapped to canonical")
    t["Region"] = reg
    ch = t["Sales_Channel"].map(norm_channel)
    log.add(F, "channel_label_variant", (ch != t["Sales_Channel"]).sum(), "mapped to canonical")
    t["Sales_Channel"] = ch
    cmap, canon_c = build_customer_mapper(t["Customer_Name"].fillna(""))
    cc = t["Customer_Name"].map(cmap)
    log.add(F, "customer_name_variant", (cc != t["Customer_Name"]).sum(),
            "fuzzy-matched to 12 canonical customers")
    t["Customer_Name"] = cc

    m = sku.set_index("SKU_ID")
    for col in ["Product_Family", "Business_Unit", "SKU_Description"]:
        want = t["SKU_ID"].map(m[col])
        miss = t[col].isna()
        log.add(F, f"missing_{col.lower()}", miss.sum(), "filled from sku_master")
        bad = t[col].notna() & (t[col] != want)
        log.add(F, f"{col.lower()}_contradicts_master", bad.sum(), "master value used")
        t[col] = want

    # 4. region missing -> infer from SKU+customer pairs that have no row that month
    miss_r = t["Region"].isna()
    known = t[~miss_r]
    pairs = known.groupby(["SKU_ID", "Customer_Name"])["Region"].agg(lambda s: set(s))
    sku_regs = known.groupby("SKU_ID")["Region"].agg(lambda s: set(s))
    have = set(zip(known["Date"], known["SKU_ID"], known["Region"]))
    fixed = 0
    for i, r in t[miss_r].iterrows():
        cands = pairs.get((r.SKU_ID, r.Customer_Name), sku_regs.get(r.SKU_ID, set()))
        cands = [c for c in cands if (r.Date, r.SKU_ID, c) not in have]
        if len(cands) != 1:
            cands = [c for c in sku_regs.get(r.SKU_ID, set()) if (r.Date, r.SKU_ID, c) not in have]
        if len(cands) == 1:
            t.at[i, "Region"] = cands[0]
            have.add((r.Date, r.SKU_ID, cands[0]))
            fixed += 1
    log.add(F, "missing_region", miss_r.sum(), "inferred from SKU/customer gap",
            f"{fixed} inferred, {int(miss_r.sum()) - fixed} unresolved and dropped")
    t = t[t["Region"].notna()]
    ch_miss = t["Sales_Channel"].isna()
    if ch_miss.any():
        mode = t.groupby(["SKU_ID", "Region"])["Sales_Channel"].agg(
            lambda s: s.mode().iat[0] if s.notna().any() else np.nan)
        t.loc[ch_miss, "Sales_Channel"] = [mode.get((a, b)) for a, b in t.loc[ch_miss, ["SKU_ID", "Region"]].values]

    # 5. numbers
    u_raw = t["Units_Sold"]
    t["Units_Sold"] = pd.to_numeric(u_raw.str.strip(), errors="coerce")
    t["Unit_Price_USD"] = pd.to_numeric(t["Unit_Price_USD"], errors="coerce")
    t["Revenue_USD"] = pd.to_numeric(t["Revenue_USD"], errors="coerce")
    t["fix_units"] = ""

    neg = t["Units_Sold"] < 0
    log.add(F, "negative_units", neg.sum(), "sign flipped (revenue confirms magnitude)")
    t.loc[neg, "Units_Sold"] = -t.loc[neg, "Units_Sold"]
    t.loc[neg, "fix_units"] = "sign"
    t.loc[t["Revenue_USD"] < 0, "Revenue_USD"] *= -1

    # reference list price per SKU-year (most common price, surcharge months excluded)
    t["surcharge"] = t["Date"].between("2022-07", "2022-12")
    ok = (t["Unit_Price_USD"] > 0) & ~t["surcharge"]
    ref = (t[ok].assign(p=t["Unit_Price_USD"].round(2))
           .groupby(["SKU_ID", "Year"])["p"].agg(lambda s: s.mode().iat[0]))
    # a SKU launched inside the surcharge window has only surcharged prices that year: list = p / 1.06
    sur = (t["Unit_Price_USD"] > 0) & t["surcharge"]
    ref_s = (t[sur].assign(p=(t["Unit_Price_USD"] / 1.06).round(2))
             .groupby(["SKU_ID", "Year"])["p"].agg(lambda s: s.mode().iat[0]))
    t["ref_price"] = [ref.get(k, ref_s.get(k, np.nan)) for k in zip(t["SKU_ID"], t["Year"])]
    # forward-fill only: a year's reference price never comes from a later year
    t["ref_price"] = t.groupby("SKU_ID")["ref_price"].transform(lambda s: s.ffill())
    t["list_price"] = (t["ref_price"] * np.where(t["surcharge"], 1.06, 1.0)).round(2)

    # price errors: x100 (cents), x10, or a non-USD currency
    pr = t["Unit_Price_USD"] / t["list_price"]
    is_zero_order = (t["Unit_Price_USD"] == 0)
    # Business rule 4: one price per SKU, the same in every region, changing only on 1 January,
    # apart from surcharges in the events calendar (EV-027, 6% in 2022-07..12, already in
    # list_price). So any positive price more than 2% off the list price is an entry error.
    wrong = (t["Unit_Price_USD"] > 0) & ((pr - 1).abs() > 0.02)
    kind = np.select([pr.between(95, 105), pr.between(9.5, 10.5), pr.between(0.095, 0.105),
                      pr.between(0.8, 1.25)], ["x100", "x10", "x0.1", "off_list"], "currency")
    for k in ["x100", "x10", "x0.1", "off_list", "currency"]:
        log.add(F, f"unit_price_error_{k}", (wrong & (kind == k)).sum(), "replaced by SKU-year list price")
    t["price_fixed"] = wrong
    t.loc[wrong, "Unit_Price_USD"] = t.loc[wrong, "list_price"]

    # units vs revenue: implied units from revenue
    implied = t["Revenue_USD"] / t["Unit_Price_USD"]
    ratio = t["Units_Sold"] / implied
    miss_u = t["Units_Sold"].isna()
    rec = miss_u & implied.notna() & (t["Unit_Price_USD"] > 0)
    t.loc[rec, "Units_Sold"] = implied[rec].round()
    t.loc[rec, "fix_units"] = "from_revenue"
    zero_rec = miss_u & ~rec & is_zero_order
    t.loc[zero_rec, "Units_Sold"] = 0
    log.add(F, "missing_units", miss_u.sum(), "recovered as Revenue / Price",
            f"{int(rec.sum())} from revenue, {int(zero_rec.sum())} zero-price rows set to 0, "
            f"{int((miss_u & ~rec & ~zero_rec).sum())} left missing")

    # units and revenue disagree by x10 / x100 / x0.1: either the units or the revenue
    # was keyed wrong. Decide per row by which reading is closer to the series' TRAILING median
    # (previous 12 clean months only: a correction at month m never looks at months after m).
    t["_k"] = t["SKU_ID"] + "|" + t["Region"]
    t = t.sort_values(["_k", "Date"])
    ratio = ratio.reindex(t.index)
    miss_u = miss_u.reindex(t.index)
    clean_u = t["Units_Sold"].where((ratio - 1).abs() < 0.05)
    loc_med = (clean_u.where(clean_u > 0).groupby(t["_k"])
               .transform(lambda x: x.shift(1).rolling(12, min_periods=3).median()))
    for fac, lo, hi, name in [(100, 95, 105, "units_x100"), (10, 9.5, 10.5, "units_x10"),
                              (0.1, 0.095, 0.105, "units_div10")]:
        sel = ~miss_u & ratio.between(lo, hi) & (t["Units_Sold"] > 0)
        u, alt = t.loc[sel, "Units_Sold"], (t.loc[sel, "Units_Sold"] / fac)
        md = loc_med[sel]
        use_alt = md.isna() | ((np.log(alt / md)).abs() < (np.log(u / md)).abs())
        idx = use_alt[use_alt].index
        t.loc[idx, "Units_Sold"] = alt[use_alt].round()
        t.loc[idx, "fix_units"] = name
        log.add(F, f"{name}_vs_revenue", len(idx), "units rescaled (closer to series median)")
        log.add(F, f"revenue_typo_{name}", int((~use_alt).sum()), "units kept, revenue rebuilt")
    t = t.drop(columns="_k")
    # rule 4 again: a price of 0 (zero order, or units shipped with no price keyed) is not the
    # SKU's price - take the price the other regions paid that same month (rule 4: one price in
    # every region), else the list price, so price is one value per SKU-month
    no_p = ~(t["Unit_Price_USD"] > 0)
    month_p = (t[~no_p].assign(p=t["Unit_Price_USD"].round(2))
               .groupby(["SKU_ID", "Date"])["p"].agg(lambda s: s.mode().iat[0]))
    fill = pd.Series([month_p.get(k, np.nan) for k in zip(t["SKU_ID"], t["Date"])], index=t.index)
    fill = fill.fillna(t["list_price"])
    no_p &= fill.notna()
    log.add(F, "zero_or_missing_price", int(no_p.sum()), "set to the SKU's price that month (rule 4)",
            f"{int((no_p & (t['Units_Sold'] > 0)).sum())} of them had units > 0")
    t.loc[no_p, "Unit_Price_USD"] = fill[no_p]
    # revenue slips (units fine, revenue x10/x0.1) - revenue rebuilt below
    t["Revenue_USD_raw"] = t["Revenue_USD"]
    t["Revenue_USD"] = (t["Units_Sold"] * t["Unit_Price_USD"]).round(2)
    rev_bad = (t["Revenue_USD_raw"] - t["Revenue_USD"]).abs() > 0.02 * t["Revenue_USD"].abs() + 1
    log.add(F, "revenue_not_units_x_price", rev_bad.sum(), "revenue recomputed as units x price")

    # 6. one row per Date-SKU-Region
    t = t.sort_values("Load_Timestamp", na_position="first")
    key = ["Date", "SKU_ID", "Region"]
    same = t.duplicated(key + ["Units_Sold", "Customer_Name"], keep="last")
    log.add(F, "duplicate_key_same_values", same.sum(), "re-keyed reload dropped")
    t = t[~same]
    still = t.duplicated(key, keep="last")
    log.add(F, "duplicate_key_conflicting_values", still.sum(), "kept latest Load_Timestamp")
    t = t[~still]

    # 7. lifecycle contradictions (sales before launch / after EOL)
    life = sku.set_index("SKU_ID")
    lau = t["SKU_ID"].map(life["Launch_Date"])
    eol = t["SKU_ID"].map(life["EOL_Date"])
    pre = (t["Date"] < lau) & (t["Units_Sold"] > 0)
    post = eol.notna() & (t["Date"] > eol) & (t["Units_Sold"] > 0)
    log.add(F, "sale_before_launch_date", pre.sum(), "kept; master launch date flagged")
    log.add(F, "sale_after_eol_date", post.sum(), "set to 0 (rule 5)")
    t.loc[post, "Units_Sold"] = 0
    t.loc[post, "fix_units"] = "after_eol"

    cols = ["Date", "Year", "Month", "Product_Family", "Business_Unit", "SKU_ID", "SKU_Description",
            "Customer_Name", "Sales_Channel", "Region", "Units_Sold", "Unit_Price_USD", "Revenue_USD",
            "fix_units", "price_fixed"]
    t = t[cols].sort_values(key).reset_index(drop=True)
    log.add(F, "rows_in_out", n0, "raw rows", f"{len(t)} clean Date-SKU-Region rows")
    return t


# ---------------------------------------------------------------- other files
def clean_macro(log: DQLog):
    m = pd.read_csv(RAW / "macro_indicators.csv")
    F = "macro_indicators.csv"
    d = m.duplicated("Date", keep="last")
    log.add(F, "duplicate_month", d.sum(), "kept last row")
    m = m[~d].copy()
    m["Date"] = m["Date"].map(parse_month)
    m = m.sort_values("Date").reset_index(drop=True)   # trailing checks below need time order
    cols = [c for c in m.columns if c not in ("Date", "Year", "Month")]
    # 2019 auto-production growth stored as fractions, not percent
    frac = m["Date"].str.startswith("2019") & (m["Auto_Production_YoY_Pct"].abs() < 1)
    log.add(F, "auto_production_as_fraction", frac.sum(), "multiplied by 100")
    m.loc[frac, "Auto_Production_YoY_Pct"] *= 100
    # decimal-shift outliers (e.g. PMI 4.79)
    for c in cols:
        med = m[c].shift(1).rolling(6, min_periods=3).median()   # trailing: earlier months only
        r = m[c] / med
        shift = r.between(0.08, 0.12)
        if shift.any():
            log.add(F, f"decimal_shift_{c}", shift.sum(), "multiplied by 10")
            m.loc[shift, c] *= 10
    na = m[cols].isna().sum().sum()
    log.add(F, "missing_values", na, "carried forward from the previous month")
    m[cols] = m[cols].ffill().bfill()   # bfill only touches leading months (2019-01), before any origin
    m["Year"] = m["Date"].str[:4].astype(int)
    m["Month"] = m["Date"].str[5:].astype(int)
    return m.sort_values("Date").reset_index(drop=True)


def clean_sku(log: DQLog):
    s = pd.read_csv(RAW / "sku_master.csv")
    F = "sku_master.csv"
    d = s.duplicated("SKU_ID")
    log.add(F, "duplicate_sku", d.sum(), "dropped")
    s = s[~d].copy()
    for c in ["Launch_Date", "EOL_Date"]:
        s[c] = s[c].map(lambda x: parse_month(x) if isinstance(x, str) else np.nan)
    return s


def clean_stockouts(log: DQLog):
    s = pd.read_csv(RAW / "inventory_stockouts.csv")
    F = "inventory_stockouts.csv"
    s["Date"] = s["Date"].map(parse_month)
    s["SKU_ID"] = s["SKU_ID"].map(norm_sku)
    s["Region"] = s["Region"].map(norm_region)
    d = s.duplicated(["Date", "SKU_ID", "Region"], keep="last")
    log.add(F, "duplicate_key", d.sum(), "kept last")
    s = s[~d]
    bal = s.Requested_Units + s.Carried_In_Units - s.Shipped_Units - s.Backordered_Units - s.Lost_Units
    log.add(F, "unbalanced_ledger", (bal != 0).sum(), "flagged")
    return s.reset_index(drop=True)


ALWAYS_KNOWN = "1900-01"


def event_known_from(e: pd.DataFrame) -> pd.Series:
    """Month from which a planner could have known the event's full window.

    Planned items (holidays, the scheduled annual list-price change, planned customer shutdowns,
    marketing / corporate dates) are calendar facts - the calendar we are given lists them up to
    2028, as far ahead as any forecast here reaches - so they are known in advance. A price change
    that was *announced* is known only from its announcement. Everything unplanned (strikes,
    lockdowns, logistics, shortages, surcharges, system outages) is known only once it has ended:
    an origin never sees an unplanned event's future months.
    """
    typ, desc = e["Event_Type"], e["Description"].str.lower()
    out = e["end"].where(e["end"] < "2099", e["start"]).copy()          # unplanned: known when over
    planned = (typ.isin(["Holiday", "Marketing", "Corporate", "Market Entry"])
               | ((typ == "Price Change") & desc.str.contains("annual"))
               | ((typ == "Customer Event") & desc.str.contains("planned")))
    out[planned] = ALWAYS_KNOWN
    out[typ == "Announcement"] = e.loc[typ == "Announcement", "start"]
    ann = e[typ == "Announcement"]
    for i in e.index[(typ == "Price Change") & planned]:
        yr = e.at[i, "start"][:4]
        hit = ann[ann["Description"].str.contains(yr) & (ann["start"] < e.at[i, "start"])]
        if len(hit):
            out[i] = hit["start"].min()                                  # known from the announcement
    return out


def clean_events(log: DQLog):
    e = pd.read_csv(RAW / "events_calendar.csv")
    e["start"] = e["Start_Date"].map(parse_month)
    e["end"] = e["End_Date"].map(lambda x: parse_month(x) if isinstance(x, str) else "2099-12")
    e["known_from"] = event_known_from(e)
    return e


def clean_test(sku, log: DQLog):
    t = pd.read_csv(RAW / "test.csv")
    F = "test.csv"
    for c, f in [("SKU_ID", norm_sku), ("Region", norm_region), ("Sales_Channel", norm_channel)]:
        bad = t[c].map(f) != t[c]
        log.add(F, f"{c.lower()}_variant", bad.sum(), "normalised")
    log.add(F, "duplicate_key", t.duplicated(["Date", "SKU_ID", "Region"]).sum(), "none expected")
    return t


def run():
    ensure_dirs()
    log = DQLog()
    sku = clean_sku(log)
    events = clean_events(log)
    macro = clean_macro(log)
    stock = clean_stockouts(log)
    test = clean_test(sku, log)
    train = clean_train(sku, events, log)
    train.to_parquet(CLEAN / "train_clean.parquet", index=False)
    macro.to_parquet(CLEAN / "macro_clean.parquet", index=False)
    stock.to_parquet(CLEAN / "stockouts_clean.parquet", index=False)
    sku.to_parquet(CLEAN / "sku_master_clean.parquet", index=False)
    events.to_parquet(CLEAN / "events_clean.parquet", index=False)
    test.to_parquet(CLEAN / "test_clean.parquet", index=False)
    dq = log.frame()
    dq.to_csv(OUT / "dq_issues.csv", index=False)
    return dict(train=train, macro=macro, stock=stock, sku=sku, events=events, test=test, dq=dq)


if __name__ == "__main__":
    r = run()
    print(r["dq"].to_string())
