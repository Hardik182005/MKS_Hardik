"""Celeris Automobili - Demand Forecasting & Planning Control Tower (local web dashboard).

Run:   python dashboard/app.py                    opens http://127.0.0.1:8050 in the browser
       python dashboard/app.py --port 8060 --no-browser

A small local Flask server renders plain HTML pages with matplotlib + seaborn charts.
It reads only pipeline outputs (data/clean/*.parquet, outputs/*); nothing is typed in
and nothing leaves the machine.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import threading
import traceback
import webbrowser
from pathlib import Path
from urllib.parse import urlencode

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from flask import Flask, Response, abort, request, send_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLEAN, OUT = ROOT / "data" / "clean", ROOT / "outputs"

# ---------------------------------------------------------------- style
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
HIST, FCST, UNC = "#0b0b0b", "#2a78d6", "#eb6834"
CRIT, GOOD, SERIOUS, WARN = "#d03b3b", "#0ca30c", "#ff8000", "#fad200"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 9, "lines.linewidth": 2,
    "legend.frameon": False, "legend.fontsize": 8, "text.color": INK,
})
pd.set_option("styler.render.max_elements", 2_000_000)

CSS = """
:root{--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--grid:#e1e0d9;--line:#c3c2b7;--accent:#2a78d6}
*{box-sizing:border-box}
html,body{background:#ffffff;color:var(--ink)}
body{margin:0;font:14px/1.45 "Segoe UI",system-ui,-apple-system,Helvetica,Arial,sans-serif}
.wrap{max-width:1400px;margin:0 auto;padding:22px 24px 48px}
h1{font-size:22px;margin:0 0 2px;font-weight:650;letter-spacing:-.01em}
h2{font-size:17px;margin:20px 0 6px;font-weight:650}
h3{font-size:14px;margin:20px 0 6px;font-weight:650}
p{margin:6px 0}
ul{margin:6px 0 6px 18px;padding:0}
.sub,.note{color:var(--ink2);font-size:13px}
.filters{display:flex;flex-wrap:wrap;gap:10px 14px;align-items:flex-end;padding:14px 0 12px;border-bottom:1px solid var(--grid)}
.filters label,.ctl label{display:flex;flex-direction:column;font-size:12px;color:var(--ink2);gap:3px}
select{font:inherit;font-size:13px;color:var(--ink);background:#fff;border:1px solid var(--line);border-radius:4px;padding:5px 8px;min-width:150px;max-width:260px}
select:focus,button:focus,a:focus{outline:2px solid var(--accent);outline-offset:1px}
nav{display:flex;flex-wrap:wrap;gap:2px;border-bottom:1px solid var(--grid);margin:4px 0 6px}
nav a{padding:9px 12px;color:var(--ink2);text-decoration:none;border-bottom:2px solid transparent;font-size:13.5px}
nav a:hover{color:var(--ink)}
nav a.on{color:var(--ink);border-bottom-color:var(--accent);font-weight:600}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px;margin:12px 0 6px}
.metric{border:1px solid var(--grid);border-left:3px solid var(--accent);border-radius:6px;padding:10px 14px;background:#fff}
.ml{font-size:12px;color:var(--ink2)}
.mv{font-size:22px;font-weight:600;margin-top:2px;color:var(--ink)}
.ms{font-size:12px;color:var(--muted)}
.cols{display:grid;gap:18px;align-items:start}
@media (max-width:900px){.cols{grid-template-columns:1fr!important}.wrap{padding:16px}}
img.chart{width:100%;height:auto;display:block;margin:8px 0 10px}
.tbl{overflow:auto;max-height:440px;border:1px solid var(--grid);border-radius:6px;margin:6px 0 12px}
.tbl table{border-collapse:collapse;width:100%;font-size:12.5px}
.tbl th{position:sticky;top:0;background:#f6f6f3;color:var(--ink);text-align:left;font-weight:600;padding:6px 10px;border-bottom:1px solid var(--grid);white-space:nowrap}
.tbl td{padding:5px 10px;border-bottom:1px solid #efeee9;vertical-align:top}
.tbl tr:hover td{background:#fafaf7}
.info{padding:10px 14px;border:1px solid var(--grid);border-left:3px solid #fad200;border-radius:6px;margin:12px 0}
.err{border-left-color:#d03b3b}
.ctl{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;margin:10px 0}
.ctl .chk{flex-direction:row;align-items:center;gap:5px;font-size:13px;color:var(--ink)}
a.btn,button{font:inherit;font-size:13px;color:var(--ink);background:#fff;border:1px solid var(--line);border-radius:4px;padding:5px 11px;text-decoration:none;cursor:pointer;display:inline-block}
a.btn:hover,button:hover{border-color:var(--ink)}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:4px;overflow:hidden}
.seg a{padding:5px 12px;color:var(--ink2);text-decoration:none;font-size:13px;border-right:1px solid var(--line)}
.seg a:last-child{border-right:0}
.seg a.on{background:var(--ink);color:#fff}
.dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:8px;margin:10px 0}
.dl a{display:block;padding:9px 12px;border:1px solid var(--grid);border-radius:6px;color:var(--ink);text-decoration:none}
.dl a:hover{border-color:var(--accent)}
.dl span{color:var(--muted);font-size:12px;margin-left:6px}
footer{margin-top:28px;padding-top:10px;border-top:1px solid var(--grid);color:var(--muted);font-size:12px}
"""


# ---------------------------------------------------------------- small html helpers
def esc(s):
    return html.escape(str(s))


def fig(w=11, h=3.4):
    return plt.subplots(figsize=(w, h))


def png(f):
    """Render a matplotlib figure as an inline PNG."""
    title = next((a.get_title(loc) for a in f.axes for loc in ("left", "center", "right") if a.get_title(loc)), "chart")
    f.tight_layout()
    buf = io.BytesIO()
    f.savefig(buf, format="png", dpi=125)
    plt.close(f)
    return f'<img class="chart" alt="{esc(title)}" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def metric(label, value, sub="", color=FCST):
    return (f'<div class="metric" style="border-left-color:{color}"><div class="ml">{esc(label)}</div>'
            f'<div class="mv">{esc(value)}</div><div class="ms">{esc(sub)}</div></div>')


def metrics(items):
    return '<div class="metrics">' + "".join(items) + "</div>"


def cols(*parts, widths=None):
    tpl = " ".join(f"{w}fr" for w in (widths or [1] * len(parts)))
    return f'<div class="cols" style="grid-template-columns:{tpl}">' + "".join(f"<div>{p}</div>" for p in parts) + "</div>"


def info(msg, err=False):
    return f'<div class="info{" err" if err else ""}">{esc(msg)}</div>'


def note(msg):
    return f'<p class="note">{msg}</p>'


def table(df, fmt=None, max_rows=500, index=False, height=None):
    n = len(df)
    d = df.head(max_rows)
    sty = d.style.format(na_rep="–", precision=2, thousands=",", escape="html")
    if fmt:
        sty = sty.format({k: v for k, v in fmt.items() if k in d.columns}, na_rep="–")
    if not index:
        sty = sty.hide(axis="index")
    num = [c for c in d.columns if pd.api.types.is_numeric_dtype(d[c])]
    if num:
        sty = sty.set_table_styles({c: [{"selector": "td", "props": "text-align:right"}] for c in num}, overwrite=False)
    more = f'<div class="note">Showing the first {max_rows:,} of {n:,} rows (download the CSV for all).</div>' if n > max_rows else ""
    st_ = f' style="max-height:{height}px"' if height else ""
    return f'<div class="tbl"{st_}>{sty.to_html()}</div>{more}'


def fmt_k(x):
    return f"{x/1e6:.2f}M" if abs(x) >= 1e6 else f"{x/1e3:.1f}k" if abs(x) >= 1e3 else f"{x:.0f}"


def thousands(ax, axis="y"):
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: fmt_k(v)))


def to_dt(s):
    return pd.to_datetime(pd.Series(s).astype(str) + "-01")


def forecast_marker(ax, label=True):
    x = pd.Timestamp("2026-10-16")
    ax.axvline(x, color=MUTED, lw=1, ls="--")
    if label:
        ax.text(x, 1.0, "  forecast →", transform=ax.get_xaxis_transform(), va="top", ha="left",
                color=INK2, fontsize=8)


# ---------------------------------------------------------------- data (loaded once)
def load():
    D = dict(hist=pd.read_parquet(CLEAN / "demand.parquet"), sku=pd.read_parquet(CLEAN / "sku_master_clean.parquet"))
    for name, path in {
        "fc": OUT / "forecast_detail.csv", "dq": OUT / "dq_issues.csv", "anom": OUT / "anomaly_register.csv",
        "ba": OUT / "cleaning_before_after.csv", "acc": OUT / "backtest_metrics.csv",
        "ll": OUT / "macro_leadlag.csv", "llbest": OUT / "macro_best_lag.csv", "ev": OUT / "ev_shift.csv",
        "ic": OUT / "intermittency.csv", "ew": OUT / "early_warning_backtest.csv",
        "pmi": OUT / "pmi_elasticity.csv",
    }.items():
        D[name] = pd.read_csv(path) if path.exists() else None
    for name, path in {"bt19": OUT / "backtest_19m.parquet", "so": CLEAN / "stockouts_clean.parquet"}.items():
        D[name] = pd.read_parquet(path) if path.exists() else None
    p = OUT / "backtest_summary.json"
    D["summary"] = json.load(open(p)) if p.exists() else {}
    return D


D = load()
H, FC, SKU = D["hist"], D["fc"], D["sku"]
FAM_OF = SKU.set_index("SKU_ID")["Product_Family"]
FKEYS = {"fam": "Product_Family", "sku": "SKU_ID", "reg": "Region", "chn": "Sales_Channel", "cus": "Customer_Name"}
FLABEL = {"fam": "Product family", "sku": "SKU", "reg": "Region", "chn": "Channel", "cus": "Customer"}


def _opts(col, fam=""):
    vals = set(H.loc[H.Product_Family == fam, col] if fam else H[col])
    if FC is not None and col in FC:
        vals |= set(FC.loc[FC.Product_Family == fam, col] if fam else FC[col])
    return sorted(v for v in vals if isinstance(v, str))


OPTS = {k: _opts(c) for k, c in FKEYS.items()}
SKU_BY_FAM = {f: _opts("SKU_ID", f) for f in OPTS["fam"]}


def monthly_hist(df):
    g = df.groupby("Date").agg(units=("Units_Sold", "sum"), demand=("Demand", "sum"),
                               revenue=("Revenue_USD", "sum"), revenue_unc=("Revenue_Unconstrained", "sum"))
    g.index = to_dt(g.index).values
    return g


def monthly_fc(df):
    if df is None or not len(df):
        return None
    g = df.groupby("Date")[["p10", "p50", "p90", "Revenue_P50"]].sum()
    g.index = to_dt(g.index).values
    return g


class Ctx:
    """Shared filters (family, SKU, region, channel, customer) for one request."""

    def __init__(self, args):
        self.args = args
        self.tab = args.get("tab", "overview")
        self.sel = {k: args.get(k, "") for k in FKEYS}
        for k in FKEYS:
            if self.sel[k] and self.sel[k] not in OPTS[k]:
                self.sel[k] = ""
        if self.sel["fam"] and self.sel["sku"] and FAM_OF.get(self.sel["sku"]) != self.sel["fam"]:
            self.sel["sku"] = ""
        self.filt = {FKEYS[k]: v for k, v in self.sel.items() if v}
        self.h = self.apply(H)
        self.fc = self.apply(FC)
        self.mh = monthly_hist(self.h) if len(self.h) else None
        self.mf = monthly_fc(self.fc)

    def apply(self, df):
        if df is None:
            return None
        m = pd.Series(True, index=df.index)
        for c, v in self.filt.items():
            if c in df:
                m &= df[c] == v
        return df[m]

    def base(self, **over):
        q = {k: v for k, v in self.sel.items() if v}
        q["tab"] = self.tab
        q.update({k: v for k, v in over.items() if v is not None})
        return q

    def url(self, path="/", **over):
        return path + "?" + urlencode(self.base(**over), doseq=True)

    def hidden(self):
        return "".join(f'<input type="hidden" name="{esc(k)}" value="{esc(v)}">' for k, v in self.base().items())


def select(name, options, value, label, auto=True, blank="(all)"):
    o = [f'<option value="">{esc(blank)}</option>'] if blank is not None else []
    o += [f'<option value="{esc(v)}"{" selected" if v == value else ""}>{esc(v)}</option>' for v in options]
    js = ' onchange="this.form.submit()"' if auto else ""
    return f'<label>{esc(label)}<select name="{esc(name)}"{js}>{"".join(o)}</select></label>'


def seg(c, param, options, current):
    return '<div class="seg">' + "".join(
        f'<a href="{esc(c.url(**{param: v}))}" class="{"on" if v == current else ""}">{esc(lab)}</a>'
        for v, lab in options) + "</div>"


def view_form(c, controls, drop=()):
    """A form for view-specific controls that keeps the shared filters and tab."""
    hid = "".join(f'<input type="hidden" name="{esc(k)}" value="{esc(v)}">'
                  for k, v in c.base().items() if k not in drop)
    return f'<form class="ctl" method="get">{hid}{controls}</form>'


# ---------------------------------------------------------------- shared chart
def timeline(ax, mh, mf, band=True, shipped=True):
    if shipped:
        ax.plot(mh.index, mh["units"], color=MUTED, lw=1.2, label="Shipped units")
    ax.plot(mh.index, mh["demand"], color=HIST, lw=1.8, label="Unconstrained demand")
    if mf is not None:
        x0, y0 = mh.index[-1], mh["demand"].iloc[-1]
        ax.plot([x0, *mf.index], [y0, *mf["p50"]], color=FCST, lw=2, label="Forecast P50")
        if band:
            ax.fill_between(mf.index, mf["p10"], mf["p90"], color=FCST, alpha=0.15, lw=0, label="P10–P90")
    forecast_marker(ax)
    ax.set_ylabel("units / month")
    thousands(ax)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left", ncol=4, bbox_to_anchor=(0, -0.12))
    ax.set_ylim(bottom=0)


# ================================================================ 1. Executive overview
def v_overview(c):
    if c.mh is None:
        return info("No history for the selected filters.")
    mh, mf, P = c.mh, c.mf, []
    last12 = mh["demand"].iloc[-12:].sum()
    m = [metric("Demand, last 12 months", fmt_k(last12), "unconstrained, Nov-2025 → Oct-2026")]
    if mf is not None:
        n12 = mf["p50"].iloc[:12].sum()
        m += [metric("Forecast, next 12 months", fmt_k(n12),
                     f"{(n12 / last12 - 1) * 100:+.1f}% vs last 12" if last12 else ""),
              metric("19-month forecast (P50)", fmt_k(mf["p50"].sum()),
                     f"P10 {fmt_k(mf['p10'].sum())} · P90 {fmt_k(mf['p90'].sum())}"),
              metric("19-month revenue (P50)", "$" + fmt_k(mf["Revenue_P50"].sum()), "list price +4.5% 2027, +4.0% 2028")]
    s = D["summary"].get("19m|final") or D["summary"].get("19m|blend")
    if s:
        m.append(metric("Backtest WAPE, 19-month holdout", f"{s['WAPE']*100:.2f}%",
                        f"bias {s['bias']*100:+.2f}% · all series", color=GOOD))
    P.append(metrics(m))
    f, ax = fig(12, 3.6)
    timeline(ax, mh, mf)
    ax.set_title("Units: history into forecast")
    P.append(png(f))
    f, ax = fig(12, 3.0)
    ax.plot(mh.index, mh["revenue_unc"], color=HIST, lw=1.8, label="Revenue at unconstrained demand")
    ax.plot(mh.index, mh["revenue"], color=MUTED, lw=1.2, label="Booked revenue")
    if mf is not None:
        ax.plot([mh.index[-1], *mf.index], [mh["revenue_unc"].iloc[-1], *mf["Revenue_P50"]], color=FCST,
                label="Forecast revenue P50")
    forecast_marker(ax)
    thousands(ax)
    ax.set_ylabel("USD / month")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, -0.12))
    ax.set_title("Revenue: history into forecast")
    P.append(png(f))
    if c.fc is not None and len(c.fc):
        P.append("<h3>Mix: last 12 months of history vs first 12 months of forecast</h3>")
        charts = []
        for dim, lab in [("Product_Family", "Family"), ("Region", "Region"), ("Sales_Channel", "Channel")]:
            a = c.h[c.h.Date >= "2025-11"].groupby(dim)["Demand"].sum()
            b = c.fc[c.fc.Date <= "2027-10"].groupby(dim)["p50"].sum()
            mm = pd.DataFrame({"Last 12m": a, "Next 12m": b}).fillna(0).sort_values("Next 12m")
            f, ax = fig(4.2, 0.35 * len(mm) + 1.3)
            y = np.arange(len(mm))
            ax.barh(y + 0.2, mm["Last 12m"], 0.38, color=AXIS, label="Last 12m (history)")
            ax.barh(y - 0.2, mm["Next 12m"], 0.38, color=FCST, label="Next 12m (forecast)")
            ax.set_yticks(y, mm.index)
            thousands(ax, "x")
            ax.grid(axis="y", visible=False)
            ax.set_title(lab)
            ax.legend(loc="lower right")
            charts.append(png(f))
        P.append(cols(*charts))
    return "".join(P)


# ================================================================ 2. Data health
def v_health(c):
    P = []
    if D["ba"] is not None:
        P.append("<h3>Before vs after cleaning (train.csv)</h3>")
        ba = D["ba"].copy()
        ba["change"] = ba["after"] - ba["before"]
        P.append(table(ba, {"before": "{:,.0f}", "after": "{:,.0f}", "change": "{:+,.0f}"}))
    dq = D["dq"]
    if dq is not None:
        g = dq.groupby(["issue_type", "file"])["rows_affected"].sum().reset_index().sort_values("rows_affected")
        g = g[g.rows_affected > 0]
        f, ax = fig(7, 0.24 * len(g) + 1.3)
        for i, fl in enumerate(dict.fromkeys(dq["file"])):
            s = g[g.file == fl]
            ax.barh(s["issue_type"], s["rows_affected"], color=SERIES[i % 8], label=fl, height=0.7)
        ax.set_xscale("log")
        ax.set_xlabel("rows affected (log scale)")
        ax.grid(axis="y", visible=False)
        ax.legend(loc="lower right")
        ax.set_title("Issues by type and file")
        byf = dq.groupby("file")["rows_affected"].sum().sort_values(ascending=False).rename("rows").reset_index()
        P.append(cols(png(f), "<h3>Rows affected by file</h3>" + table(byf), widths=[3, 2]))
        P.append("<h3>Data-quality register</h3>" + note("Machine-readable copy: <code>outputs/dq_issues.csv</code>"))
        P.append(table(dq, height=340))
    return "".join(P) or info("Run the pipeline to create the data-quality outputs.")


# ================================================================ 3. Demand explorer
def v_explorer(c):
    P = [note("Drill down with the filters at the top: family → SKU → region → customer. "
              "Pick one SKU and one region to see zero months, missing rows and the lifecycle dates.")]
    h4 = c.h
    if not len(h4):
        return "".join(P) + info("No history for this selection.")
    sk, rg = c.sel["sku"], c.sel["reg"]
    g = monthly_hist(h4)
    g = g.reindex(pd.date_range(g.index.min(), "2026-10-01", freq="MS"))
    f, ax = fig(12, 3.2)
    ax.plot(g.index, g["units"], color=MUTED, lw=1.2, label="Shipped units")
    ax.plot(g.index, g["demand"], color=HIST, lw=1.8, marker="o" if sk else None, ms=3, label="Unconstrained demand")
    if sk and rg:
        z = g[g["demand"] == 0]
        ax.scatter(z.index, z["demand"], color=UNC, s=28, zorder=3, label="Zero month (no order)")
        miss = g[g["demand"].isna()]
        ax.scatter(miss.index, np.zeros(len(miss)), marker="|", color=CRIT, s=80, zorder=3,
                   label="Missing row (not a zero)")
    if sk:
        inf = SKU.set_index("SKU_ID").loc[sk]
        for lab, dt in (("launch", inf["Launch_Date"]), ("EOL", inf["EOL_Date"])):
            if isinstance(dt, str) and "2019-01" <= dt <= "2026-10":
                ax.axvline(pd.Timestamp(dt + "-01"), color=INK2, ls=":", lw=1)
                ax.text(pd.Timestamp(dt + "-01"), 1, f" {lab}", transform=ax.get_xaxis_transform(),
                        va="top", fontsize=8, color=INK2)
    thousands(ax)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", ncol=4, bbox_to_anchor=(0, -0.12))
    ax.set_title("Monthly demand")
    P.append(png(f))
    hm = h4.groupby(["Year", "Month"])["Demand"].sum().unstack()
    f, ax = fig(7, 2.9)
    sns.heatmap(hm, cmap=sns.light_palette(FCST, as_cmap=True), ax=ax, cbar_kws={"label": "units"},
                linewidths=0.5, linecolor="white", annot=bool(sk and rg), fmt=".0f", annot_kws={"size": 7})
    ax.set_title("Seasonality: demand by year × month")
    ax.set_xlabel("month")
    ax.set_ylabel("")
    side = [metrics([metric("Zero months (share of observed)", f"{(h4['Demand'] == 0).mean()*100:.1f}%"),
                     metric("Series in selection", f"{h4.groupby(['SKU_ID', 'Region']).ngroups:,}")])]
    if D["ic"] is not None:
        ic = D["ic"].merge(h4[["SKU_ID", "Region"]].drop_duplicates(), on=["SKU_ID", "Region"])
        side.append("<h3>Demand class (Syntetos–Boylan)</h3>" +
                    table(ic["demand_class"].value_counts().rename_axis("class").rename("series").reset_index()))
    if sk:
        side.append("<h3>Lifecycle</h3>" + table(
            SKU[SKU.SKU_ID == sk][["Launch_Date", "EOL_Date", "Replaces_SKU", "Lifecycle_Status",
                                   "Powertrain_Application"]].T.reset_index().set_axis(["field", "value"], axis=1)))
    P.append(cols(png(f), "".join(side), widths=[3, 2]))
    return "".join(P)


# ================================================================ 4. Anomaly monitor
DEFAULT_TYPES = ["stockout_listed", "stockout_inferred", "one_off_order", "unit_error_x10", "customer_strike"]


def v_anomaly(c):
    if D["anom"] is None:
        return info("Anomaly register not found - run the pipeline.")
    an = c.apply(D["anom"].merge(H[["Date", "SKU_ID", "Region", "Sales_Channel"]], on=["Date", "SKU_ID", "Region"],
                                 how="left"))
    if not len(an):
        return info("No anomalies for this selection.")
    types = an["anomaly_type"].value_counts()
    sel = c.args.getlist("types") if c.args.get("an") else [t for t in DEFAULT_TYPES if t in types.index]
    tb = an.groupby(["anomaly_type", "category"]).size().rename("points").reset_index().sort_values(
        "points", ascending=False)
    boxes = "".join(f'<label class="chk"><input type="checkbox" name="types" value="{esc(t)}"'
                    f'{" checked" if t in sel else ""}>{esc(t)}</label>' for t in types.index)
    form = view_form(c, f'<input type="hidden" name="an" value="1">{boxes}<button type="submit">Update chart</button>',
                     drop=("types", "an"))
    g = monthly_hist(c.h)
    f, ax = fig(8, 3.3)
    ax.plot(g.index, g["demand"], color=HIST, lw=1.6, label="Unconstrained demand (filtered)")
    ax.plot(g.index, g["units"], color=MUTED, lw=1.1, label="Shipped units")
    for i, t in enumerate(sel):
        cnt = an[an.anomaly_type == t].groupby("Date").size()
        x = to_dt(cnt.index).values
        ax.scatter(x, g["demand"].reindex(x).values, s=np.clip(cnt.values, 1, 400) ** 0.5 * 9, color=SERIES[i % 8],
                   alpha=0.85, edgecolor="white", lw=1, zorder=3, label=f"{t} (size = # points)")
    thousands(ax)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0, -0.12))
    ax.set_title("Flagged points on the demand series")
    P = [cols("<h3>Flagged points by type</h3>" + table(tb, height=330), form + png(f), widths=[2, 3])]
    rt = c.args.get("rtype", "")
    P.append("<h3>Anomaly register (type, reason, action)</h3>")
    P.append(view_form(c, select("rtype", list(types.index), rt, "Filter register by type"), drop=("rtype",)))
    a2 = an if not rt else an[an.anomaly_type == rt]
    P.append(table(a2[["Date", "SKU_ID", "Region", "Customer_Name", "anomaly_type", "category", "Units_Sold", "Demand",
                       "reason", "action"]].sort_values("Date"), height=380))
    return "".join(P)


# ================================================================ 5. Forecast & accuracy
def v_accuracy(c):
    P = []
    if c.mh is not None:
        f, ax = fig(12, 3.4)
        timeline(ax, c.mh[c.mh.index >= pd.Timestamp("2023-01-01")], c.mf)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.set_title("Forecast continues the history (2023 onward)")
        P.append(png(f))
    acc = D["acc"]
    if acc is None:
        return "".join(P) + info("Backtest metrics not found - run the pipeline.")
    tag = c.args.get("hz", "19m")
    P.append(seg(c, "hz", [("19m", "19-month holdout (origin 2025-03)"), ("18m", "Same, May-2025 on (never seen by selection)"),
                           ("12m", "12-month check (origin 2025-10)")], tag))
    a = acc[acc.holdout == tag]
    MAIN = "final" if (a.model == "final").any() else "blend"
    tot = a[a.dimension == "all"][["model", "WAPE", "bias"]].sort_values("WAPE")
    lines = [(MAIN, "LightGBM blend + guardrails", FCST, "-"), ("seasonal_naive", "Seasonal naive", UNC, "-"),
             ("ma12", "12-month average", MUTED, "-"), ("croston_sba", "Croston-SBA", MUTED, ":")]
    dd = a[(a.dimension == "h") & a.model.isin([m for m, *_ in lines])]
    f, (ax, bx) = plt.subplots(1, 2, figsize=(9, 3))
    for m, lab, colr, ls in lines:
        s = dd[dd.model == m].sort_values("key", key=lambda x: x.astype(float))
        if len(s):
            ax.plot(s["key"].astype(float), s["WAPE"] * 100, color=colr, ls=ls, marker="o", ms=3, label=lab)
            bx.plot(s["key"].astype(float), s["bias"] * 100, color=colr, ls=ls, marker="o", ms=3, label=lab)
    bx.axhline(0, color=AXIS, lw=1)
    for x, t, yl in ((ax, "WAPE by horizon", "WAPE %"), (bx, "Bias by horizon", "bias % (+ = over-forecast)")):
        x.set_xlabel("horizon (months ahead)")
        x.set_ylabel(yl)
        x.set_title(t)
    ax.legend(loc="upper left", fontsize=7)
    f.tight_layout()
    P.append(cols("<h3>All series: WAPE and bias by model</h3>" +
                  table(tot, {"WAPE": "{:.2%}", "bias": "{:+.2%}"}) +
                  note("Weights and settings were chosen on two earlier origins (2023-09 and 2023-03) using only "
                       "months up to 2025-03, before the holdout was scored. Baselines: seasonal naive, 12-month "
                       "moving average, and the intermittent-demand methods Croston-SBA and TSB."),
                  png(f), widths=[2, 3]))
    charts = []
    for dim, lab in [("family", "Family"), ("region", "Region"), ("channel", "Channel")]:
        s = a[(a.dimension == dim) & (a.model == MAIN)].sort_values("WAPE")
        f, ax = fig(4.2, 0.36 * len(s) + 1.2)
        ax.barh(s["key"], s["WAPE"] * 100, color=FCST, height=0.6)
        for y, (w, b) in enumerate(zip(s["WAPE"], s["bias"])):
            ax.text(w * 100, y, f" {w*100:.1f}%  (bias {b*100:+.1f}%)", va="center", fontsize=7, color=INK2)
        ax.set_xlim(0, s["WAPE"].max() * 100 * 1.6)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"WAPE by {lab.lower()}")
        charts.append(png(f))
    P.append(cols(*charts))
    bt = D["bt19"]
    if bt is not None and tag == "19m":
        b2 = bt
        for k, col in (("family", "Product_Family"), ("region", "Region"), ("channel", "Sales_Channel"),
                       ("sku", "SKU_ID"), ("customer_name", "Customer_Name")):
            if col in c.filt and k in b2:
                b2 = b2[b2[k] == c.filt[col]]
        if len(b2) and MAIN in b2:
            g = b2.groupby("date")[["d", MAIN, "seasonal_naive"]].sum()
            g.index = to_dt(g.index).values
            f, ax = fig(12, 2.9)
            ax.plot(g.index, g["d"], color=HIST, label="Actual demand")
            ax.plot(g.index, g[MAIN], color=FCST, label="LightGBM blend + guardrails")
            ax.plot(g.index, g["seasonal_naive"], color=UNC, lw=1.3, ls="--", label="Seasonal naive")
            thousands(ax)
            ax.set_ylim(bottom=0)
            w = np.abs(b2["d"] - b2[MAIN]).sum() / b2["d"].sum()
            ax.set_title(f"Holdout Apr-2025 → Oct-2026: actual vs forecast (WAPE in this filter {w*100:.2f}%)")
            ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, -0.12))
            P.append(png(f))
            P.append(note("All five filters apply to this backtest chart (customer = the account that month)."))
    return "".join(P)


# ================================================================ 6. Macro lead/lag
def v_macro(c):
    if D["llbest"] is None:
        return info("Run the drivers step.")
    b = D["llbest"]
    cmap = sns.diverging_palette(250, 15, s=75, l=50, center="light", as_cmap=True)
    piv = b.pivot(index="family", columns="indicator", values="corr")
    lag = b.pivot(index="family", columns="indicator", values="lag")
    ann = piv.round(2).astype(str) + "\nlag " + lag.astype(int).astype(str)
    f, ax = fig(12, 4)
    sns.heatmap(piv, cmap=cmap, center=0, vmin=-1, vmax=1, annot=ann, fmt="", annot_kws={"size": 7}, linewidths=1,
                linecolor="white", ax=ax, cbar_kws={"label": "correlation (YoY growth)"})
    ax.set_title("Strongest lead of each indicator on family demand (correlation, best lag in months)")
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    P = [png(f)]
    fams = sorted(D["ll"].family.unique())
    fam = c.args.get("mfam") or (c.sel["fam"] if c.sel["fam"] in fams else fams[0])
    P.append(view_form(c, select("mfam", fams, fam, "Family: correlation by lag", blank=None), drop=("mfam",)))
    l2 = D["ll"][D["ll"].family == fam].pivot(index="indicator", columns="lag", values="corr")
    f, ax = fig(12, 3)
    sns.heatmap(l2, cmap=cmap, center=0, vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 7},
                linewidths=1, linecolor="white", ax=ax)
    ax.set_title(f"{fam}: correlation by lead (months the indicator moves first)")
    ax.set_ylabel("")
    P.append(png(f))
    P.append("<h3>Is the lag stable?</h3>" + note("Best lag found separately in 2019-22 and 2023-26."))
    P.append(table(b[["family", "indicator", "lag", "corr", "lag_2019_22", "corr_2019_22", "lag_2023_26",
                      "corr_2023_26", "stable"]].sort_values(["family", "corr"], key=lambda s: s if s.dtype == object
                                                             else -s.abs()), height=320))
    if D["ev"] is not None:
        e = D["ev"].set_index("Year")
        f, ax = fig(12, 2.7)
        bottom = np.zeros(len(e))
        for i, c_ in enumerate([x for x in ["ICE", "Universal", "EV"] if x in e]):
            ax.bar(e.index.astype(str), e[c_] * 100, bottom=bottom, color=[AXIS, SERIES[0], SERIES[2]][i],
                   label=c_, width=0.6, edgecolor="white", lw=2)
            bottom += e[c_].values * 100
        for x, v in zip(e.index.astype(str), e.get("EV", pd.Series(0, index=e.index))):
            ax.text(x, 101, f"EV {v*100:.1f}%", ha="center", fontsize=8, color=INK2)
        ax.set_ylim(0, 108)
        ax.set_ylabel("% of demand")
        ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, -0.1))
        ax.set_title("Shift to electric vehicles: demand share by powertrain application")
        P.append(png(f))
    return "".join(P)


# ================================================================ 7. What-if
def v_whatif(c):
    fc = c.fc
    if fc is None or "pmi_m3" not in fc or not len(fc):
        return info("Scenario forecasts not found - run the pipeline.")
    g = fc.groupby("Date")[["p50", "pmi_m3", "pmi_p3"]].sum()
    g.index = to_dt(g.index).values
    base = g["p50"].sum()
    P = [metrics([metric("Base P50 (19 months)", fmt_k(base)),
                  metric("ISM PMI −3 points", fmt_k(g["pmi_m3"].sum()), f"{(g['pmi_m3'].sum()/base-1)*100:+.2f}% vs base", CRIT),
                  metric("ISM PMI +3 points", fmt_k(g["pmi_p3"].sum()), f"{(g['pmi_p3'].sum()/base-1)*100:+.2f}% vs base", GOOD)])]
    f, ax = fig(12, 3)
    ax.plot(g.index, g["p50"], color=FCST, label="Base")
    ax.plot(g.index, g["pmi_m3"], color=CRIT, ls="--", label="PMI −3")
    ax.plot(g.index, g["pmi_p3"], color=GOOD, ls="--", label="PMI +3")
    thousands(ax)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, -0.12))
    ax.set_title("Forecast under a shifted ISM Manufacturing PMI path")
    P.append(png(f))
    P.append(note("The ISM PMI path is moved by ±3 points from Nov-2026. Each family responds with its measured demand "
                  "growth per PMI point after its lead time (YoY regression, COVID excluded; "
                  "<code>outputs/pmi_elasticity.csv</code>). Families with no positive PMI link are unchanged."))
    if D["pmi"] is not None:
        P.append(table(D["pmi"], {"growth_per_pmi_point": "{:+.2%}", "corr": "{:.2f}"}))
    return "".join(P)


# ================================================================ 8. Procurement (P90)
PLAN_BY = {"Product_Family": "Family", "Region": "Region", "SKU_ID": "SKU"}


def procurement(c, lvl):
    g = c.fc.groupby(["Date", lvl])["p90"].sum().reset_index()
    piv = g.pivot(index=lvl, columns="Date", values="p90").fillna(0).round().astype(int)
    piv.insert(0, "Total P90", piv.sum(1))
    return piv.sort_values("Total P90", ascending=False)


def v_procure(c):
    if c.fc is None or not len(c.fc):
        return info("Forecast not found - run the pipeline.")
    lvl = c.args.get("plan", "Product_Family")
    lvl = lvl if lvl in PLAN_BY else "Product_Family"
    tot = c.fc.groupby("Date")[["p50", "p90"]].sum()
    tot.index = to_dt(tot.index).values
    f, ax = fig(12, 3)
    ax.bar(tot.index, tot["p50"], width=20, color=FCST, label="P50 (expected)")
    ax.bar(tot.index, tot["p90"] - tot["p50"], bottom=tot["p50"], width=20, color="#b7d3f6", label="Buffer to P90")
    thousands(ax)
    ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0, -0.12))
    ax.set_title("Units to secure per month: plan to P90 (P50 + buffer)")
    P = [metrics([metric("P50, 19 months", fmt_k(tot["p50"].sum())),
                  metric("P90, 19 months", fmt_k(tot["p90"].sum()),
                         f"buffer {fmt_k(tot['p90'].sum() - tot['p50'].sum())} units")]), png(f)]
    P.append(seg(c, "plan", list(PLAN_BY.items()), lvl) +
             f' &nbsp; <a class="btn" href="{esc(c.url("/export/procurement", plan=lvl))}">Download P90 plan (CSV)</a>')
    P.append(table(procurement(c, lvl).reset_index(), height=380))
    return "".join(P)


# ================================================================ 9. Lifecycle
def v_lifecycle(c):
    lc = SKU[(SKU.EOL_Date.fillna("") >= "2026-11") | (SKU.Launch_Date >= "2026-11") | SKU.Replaces_SKU.notna()]
    if c.sel["fam"]:
        lc = lc[lc.Product_Family == c.sel["fam"]]
    P = [note("Launches, replacements and EOLs. New launches are forecast from the predecessor's level × the ramp-up "
              "curve seen on the six past replacements; predecessors run down after the launch and are 0 after EOL."),
         table(lc[["SKU_ID", "Product_Family", "SKU_Description", "Launch_Date", "EOL_Date", "Replaces_SKU",
                   "Lifecycle_Status"]].sort_values("Launch_Date"), height=320)]
    if FC is not None:
        pairs = lc[lc.Replaces_SKU.notna() & (lc.Launch_Date >= "2026-11")]
        for _, r in pairs.iterrows():
            hn = H[H.SKU_ID == r.Replaces_SKU].groupby("Date")["Demand"].sum()
            fo = FC[FC.SKU_ID == r.Replaces_SKU].groupby("Date")["p50"].sum()
            fn = FC[FC.SKU_ID == r.SKU_ID].groupby("Date")["p50"].sum()
            f, ax = fig(12, 2.5)
            ax.plot(to_dt(hn.index), hn.values, color=HIST, label=f"{r.Replaces_SKU} history")
            ax.plot(to_dt(fo.index), fo.values, color=MUTED, ls="--",
                    label=f"{r.Replaces_SKU} forecast (EOL {SKU.set_index('SKU_ID').loc[r.Replaces_SKU, 'EOL_Date']})")
            ax.plot(to_dt(fn.index), fn.values, color=FCST, label=f"{r.SKU_ID} forecast (launch {r.Launch_Date})")
            forecast_marker(ax, False)
            ax.set_xlim(pd.Timestamp("2024-01-01"), pd.Timestamp("2028-06-01"))
            ax.set_ylim(bottom=0)
            ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, -0.14))
            ax.set_title(f"{r.Replaces_SKU} → {r.SKU_ID}: {r.SKU_Description}")
            P.append(png(f))
    return "".join(P)


# ================================================================ 10. Stockouts & lost sales
def v_stockouts(c):
    so = D["so"]
    if so is None:
        return info("Stockout file not found - run the pipeline.")
    so = c.apply(so.merge(H[["Date", "SKU_ID", "Region", "Product_Family", "Sales_Channel", "Customer_Name"]],
                          on=["Date", "SKU_ID", "Region"], how="left"))
    if not len(so):
        return info("No stockouts for this selection.")
    P = [metrics([metric("Stockout months (SKU-region)", f"{len(so):,}"),
                  metric("Requested units", fmt_k(so.Requested_Units.sum())),
                  metric("Lost units", fmt_k(so.Lost_Units.sum()), color=CRIT),
                  metric("Back-ordered units", fmt_k(so.Backordered_Units.sum()), color=SERIOUS)])]
    g = so.groupby(["Date", "Reason"])["Lost_Units"].sum().unstack().fillna(0)
    g.index = to_dt(g.index).values
    f, ax = fig(12, 3)
    bottom = np.zeros(len(g))
    for i, c_ in enumerate(g.columns):
        ax.bar(g.index, g[c_], bottom=bottom, width=25, color=SERIES[i % 8], label=c_, edgecolor="white", lw=0.5)
        bottom += g[c_].values
    thousands(ax)
    ax.legend(loc="upper left", ncol=4, bbox_to_anchor=(0, -0.12))
    ax.set_title("Lost units by month and reason")
    P.append(png(f))
    g2 = c.h.groupby("Date")[["Units_Sold", "Demand"]].sum()
    g2.index = to_dt(g2.index).values
    f, ax = fig(12, 2.7)
    ax.fill_between(g2.index, g2["Units_Sold"], g2["Demand"], where=g2["Demand"] > g2["Units_Sold"], color=UNC,
                    alpha=0.35, lw=0, label="Demand not shipped (corrected)")
    ax.plot(g2.index, g2["Demand"], color=HIST, lw=1.4, label="Unconstrained demand")
    ax.plot(g2.index, g2["Units_Sold"], color=MUTED, lw=1.1, label="Shipped")
    thousands(ax)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, -0.12))
    ax.set_title("Shipped vs unconstrained demand")
    P.append(png(f))
    t = (so.groupby("Reason")[["Requested_Units", "Shipped_Units", "Lost_Units", "Backordered_Units"]].sum()
         .assign(fill_rate=lambda x: x.Shipped_Units / x.Requested_Units).reset_index())
    P.append(table(t, {"fill_rate": "{:.1%}", "Requested_Units": "{:,.0f}", "Shipped_Units": "{:,.0f}",
                       "Lost_Units": "{:,.0f}", "Backordered_Units": "{:,.0f}"}))
    return "".join(P)


# ================================================================ 11. Early warning
LEVELS = ["Critical", "Serious", "Warning", "OK"]
ICONS = {"Critical": "⛔", "Serious": "▲", "Warning": "●", "OK": "✓"}
LCOL = {"Critical": CRIT, "Serious": SERIOUS, "Warning": WARN, "OK": GOOD}


def _join(s):
    return ", ".join(sorted(set(x for x in s if isinstance(x, str) and x)))


def alerts(c):
    """One row per SKU-region with its alert level and the reasons."""
    fc, h = c.fc, c.h
    if fc is None or not len(fc):
        return None
    last = h[h.Date >= "2025-11"].groupby(["SKU_ID", "Region"])["Demand"].sum().rename("last_12m")
    agg = dict(next_12m=("p50", "sum"), p10=("p10", "sum"), p90=("p90", "sum"), rule=("rule", _join))
    if "risk" in fc:
        agg["risk"] = ("risk", _join)
    ex = fc[fc.Date <= "2027-10"].groupby(["SKU_ID", "Region"]).agg(**agg).join(last, how="left")
    ex["last_12m"] = ex["last_12m"].fillna(0)
    if "risk" not in ex:
        ex["risk"] = ""
    if D["ew"] is not None:
        ex = ex.join(D["ew"].set_index(["SKU_ID", "Region"])[["tracking_signal"]], how="left")
    else:
        ex["tracking_signal"] = np.nan
    ex["change"] = (ex.next_12m - ex.last_12m) / ex.last_12m.replace(0, np.nan)
    ex["band"] = (ex.p90 - ex.p10) / ex.next_12m.replace(0, np.nan)
    ex["volume"] = ex[["next_12m", "last_12m"]].max(axis=1)
    big = ex.volume >= ex.volume.quantile(0.8)
    bias_al = ex.tracking_signal.abs() > 4
    move = ex.change.abs() > 0.4
    risk = ex.risk.fillna("").str.len() > 0
    wide = ex.band > 1.2
    ex["level"] = np.select([big & (bias_al | move | risk), bias_al | (risk & move), move | risk | wide],
                            LEVELS[:3], "OK")
    why = []
    for r in ex.itertuples():
        w = []
        if pd.notna(r.tracking_signal) and abs(r.tracking_signal) > 4:
            w.append(f"bias alarm (TS {r.tracking_signal:+.1f}, backtest {'over' if r.tracking_signal > 0 else 'under'}-forecast)")
        if r.risk:
            w.append("model risk: " + r.risk)
        if pd.notna(r.change) and abs(r.change) > 0.4:
            w.append(f"moves {r.change:+.0%} vs last 12m")
        if pd.notna(r.band) and r.band > 1.2:
            w.append("wide P10-P90")
        if r.rule:
            w.append("rule: " + r.rule)
        why.append("; ".join(w))
    ex["why"] = why
    rank = {lv: i for i, lv in enumerate(LEVELS)}
    ex = ex.reset_index()
    return ex.assign(_r=ex.level.map(rank)).sort_values(["_r", "volume"], ascending=[True, False]).drop(columns="_r")


def v_warning(c):
    P = [note("Every SKU-region in the forecast is checked for four warning signs and given an alert level."),
         "<ul>"
         "<li><b>Bias alarm.</b> Tracking signal = cumulative error ÷ mean absolute error on the 19-month holdout. "
         "|TS| &gt; 4 means the model ran persistently high or low for that series.</li>"
         "<li><b>Model risk.</b> Raised by the out-of-distribution guardrail: short history, dormant series, inputs "
         "outside the training range, or a raw model value above 2× the 24-month peak.</li>"
         "<li><b>Big move.</b> The next 12 months differ from the last 12 by more than 40%.</li>"
         "<li><b>Wide range.</b> P90 − P10 is more than 1.2× P50.</li></ul>",
         note("<b>Critical</b>: a top-20% volume series with a bias alarm, model risk or a big move. "
              "<b>Serious</b>: a bias alarm, or model risk together with a big move. <b>Warning</b>: any other sign.")]
    ex = alerts(c)
    if ex is None:
        return "".join(P) + info("Forecast not found - run the pipeline.")
    tot = max(ex.next_12m.sum(), 1)
    P.append(metrics([metric(f"{ICONS[lv]} {lv}", f"{(ex.level == lv).sum():,} series",
                             f"{ex.loc[ex.level == lv, 'next_12m'].sum() / tot:.0%} of next-12m volume", LCOL[lv])
                      for lv in LEVELS]))
    f, ax = fig(6, 3.1)
    ts = ex.tracking_signal.dropna().clip(-15, 15)
    if len(ts):
        bins = np.linspace(-15, 15, 61)
        ax.hist(ts, bins=bins, color=AXIS, edgecolor="white", lw=0.5, label="within ±4")
        ax.hist(ts[ts.abs() > 4], bins=bins, color=SERIOUS, edgecolor="white", lw=0.5, label="|TS| > 4 (bias alarm)")
        for v in (-4, 4):
            ax.axvline(v, color=INK2, lw=1, ls="--")
        ax.legend(loc="upper left")
    else:
        ax.text(0.5, 0.5, "backtest tracking signal not available yet", ha="center", transform=ax.transAxes, color=INK2)
    ax.set_xlabel("tracking signal (− under-forecast, + over-forecast)")
    ax.set_ylabel("series")
    ax.set_title("Bias alarm: tracking signal per series")
    h1 = png(f)
    cnt = ex.groupby("level").size().reindex(LEVELS).fillna(0)
    f, ax = fig(6, 3.1)
    ax.barh(LEVELS[::-1], cnt[LEVELS[::-1]], color=[LCOL[lv] for lv in LEVELS[::-1]], height=0.6)
    for i, v in enumerate(cnt[LEVELS[::-1]]):
        ax.text(v, i, f"  {int(v):,}", va="center", color=INK, fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("SKU-region series")
    ax.set_title("Alert levels")
    P.append(cols(h1, png(f)))
    lv = c.args.getlist("lv") if c.args.get("ewf") else LEVELS[:3]
    boxes = "".join(f'<label class="chk"><input type="checkbox" name="lv" value="{v}"{" checked" if v in lv else ""}>'
                    f'{ICONS[v]} {v}</label>' for v in LEVELS)
    P.append(view_form(c, '<input type="hidden" name="ewf" value="1">' + boxes + '<button type="submit">Show</button>'
                       f' <a class="btn" href="{esc(c.url("/export/alerts", lv=lv))}">Download alert list (CSV)</a>',
                       drop=("lv", "ewf")))
    out = ex[ex.level.isin(lv)].copy()
    out["level"] = out["level"].map(lambda v: f"{ICONS[v]} {v}")
    P.append(f"<p><b>{len(out):,} series to review</b>, most severe and largest first.</p>")
    P.append(table(out[["level", "SKU_ID", "Region", "last_12m", "next_12m", "change", "tracking_signal", "why"]],
                   {"last_12m": "{:,.0f}", "next_12m": "{:,.0f}", "change": "{:+.0%}", "tracking_signal": "{:+.1f}"},
                   height=480))
    return "".join(P)


# ================================================================ 12. Download
FILES = {
    "submission.csv": "the competition submission",
    "forecast_detail.csv": "P10/P50/P90, rules, risk flags, scenarios",
    "anomaly_register.csv": "every flagged point with reason and action",
    "dq_issues.csv": "data-quality register",
    "cleaning_before_after.csv": "profile before vs after cleaning",
    "backtest_metrics.csv": "WAPE and bias by model and dimension",
    "early_warning_backtest.csv": "tracking signal per series",
    "macro_leadlag.csv": "indicator correlation by lag",
    "macro_best_lag.csv": "best lag per family and indicator",
    "pmi_elasticity.csv": "demand growth per PMI point",
    "intermittency.csv": "Syntetos–Boylan class per series",
}


def v_download(c):
    P = [note("All files are produced by <code>python run_pipeline.py</code>.")]
    P.append('<div class="dl">' + "".join(f'<a href="/files/{n}">{n}<span>{esc(d)}</span></a>'
                                          for n, d in FILES.items() if (OUT / n).exists()) + "</div>")
    P.append("<h3>Filtered by the current selection</h3>")
    P.append('<div class="dl">'
             f'<a href="{esc(c.url("/export/history"))}">history_filtered.csv<span>history in the filter</span></a>'
             f'<a href="{esc(c.url("/export/forecast"))}">forecast_filtered.csv<span>forecast in the filter</span></a>'
             "</div>")
    return "".join(P)


# ---------------------------------------------------------------- app
TABS = [("overview", "Executive overview", v_overview), ("health", "Data health", v_health),
        ("explorer", "Demand explorer", v_explorer), ("anomaly", "Anomaly monitor", v_anomaly),
        ("accuracy", "Forecast & accuracy", v_accuracy), ("macro", "Macro lead/lag", v_macro),
        ("whatif", "What-if", v_whatif), ("procure", "Procurement (P90)", v_procure),
        ("lifecycle", "Lifecycle", v_lifecycle), ("stockouts", "Stockouts & lost sales", v_stockouts),
        ("warning", "Early warning", v_warning), ("download", "Download", v_download)]
VIEWS = {k: (t, f) for k, t, f in TABS}
LOCK = threading.Lock()   # pyplot is not thread-safe
app = Flask(__name__)


def page(c, body):
    sku_opts = SKU_BY_FAM.get(c.sel["fam"], OPTS["sku"]) if c.sel["fam"] else OPTS["sku"]
    filters = "".join(select(k, sku_opts if k == "sku" else OPTS[k], c.sel[k], FLABEL[k]) for k in FKEYS)
    clear = f'<a class="btn" href="/?tab={c.tab}">Clear filters</a>' if c.filt else ""
    active = " · ".join(f"{FLABEL[k]}: {esc(v)}" for k, v in c.sel.items() if v) or \
        "All families, SKUs, regions, channels and customers"
    nav = "".join(f'<a href="{esc(c.url(tab=k))}" class="{"on" if k == c.tab else ""}">{esc(t)}</a>' for k, t, _ in TABS)
    warn = info("Forecast outputs not found - run `python run_pipeline.py` first. History views still work.") \
        if FC is None else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Celeris Control Tower</title>
<style>{CSS}</style></head><body><div class="wrap">
<h1>Celeris Automobili · Demand Control Tower</h1>
<div class="sub">History Jan-2019 → Oct-2026 · Forecast Nov-2026 → May-2028 · {active}</div>
<form class="filters" method="get"><input type="hidden" name="tab" value="{esc(c.tab)}">{filters}{clear}</form>
<nav>{nav}</nav>{warn}
<h2>{esc(VIEWS[c.tab][0])}</h2>
{body}
<footer>Unconstrained demand = shipments corrected for stockouts and back-orders. Forecast = P50 of a six-model
LightGBM blend with out-of-distribution guardrails; band = P10–P90. Filters apply to every view.</footer>
</div></body></html>"""


@app.route("/")
def index():
    c = Ctx(request.args)
    if c.tab not in VIEWS:
        c.tab = "overview"
    with LOCK:
        try:
            body = VIEWS[c.tab][1](c)
        except Exception as e:  # show the problem in the page instead of a blank error
            traceback.print_exc()
            plt.close("all")
            body = info(f"This view could not be drawn: {type(e).__name__}: {e}", err=True)
    return page(c, body)


@app.route("/files/<name>")
def files(name):
    if name not in FILES or not (OUT / name).exists():
        abort(404)
    return send_file(OUT / name, as_attachment=True)


def _csv(df, name, index=False):
    return Response(df.to_csv(index=index), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename={name}"})


@app.route("/export/<kind>")
def export(kind):
    c = Ctx(request.args)
    if kind == "history":
        return _csv(c.h.drop(columns=["roll_med"], errors="ignore"), "history_filtered.csv")
    if c.fc is None:
        abort(404)
    if kind == "forecast":
        return _csv(c.fc, "forecast_filtered.csv")
    if kind == "procurement":
        lvl = request.args.get("plan", "Product_Family")
        return _csv(procurement(c, lvl if lvl in PLAN_BY else "Product_Family"), "procurement_plan_p90.csv", index=True)
    if kind == "alerts":
        ex = alerts(c)
        lv = request.args.getlist("lv") or LEVELS[:3]
        return _csv(ex[ex.level.isin(lv)].drop(columns=["p10", "p90", "band"]), "early_warning.csv")
    abort(404)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Celeris control tower (local)")
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}"
    print(f"Celeris control tower: {url}   (Ctrl+C to stop)")
    if not a.no_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    app.run(host="127.0.0.1", port=a.port, debug=False, threaded=True)
