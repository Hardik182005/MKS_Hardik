"""Celeris Automobili - Demand Forecasting & Planning Control Tower (local web dashboard).

Run:   python dashboard/app.py                    opens http://127.0.0.1:8050 in the browser
       python dashboard/app.py --port 8060 --no-browser

A small local Flask server renders plain HTML pages with interactive Plotly charts (hover,
zoom, legend toggles, PNG export). plotly.js is served from the installed `plotly` package,
so the page works offline. It reads only pipeline outputs (data/clean/*.parquet, outputs/*);
nothing is typed in and nothing leaves the machine.

Colour rules: white page, black text. Green and red carry meaning only - good / bad
(beats the baseline, growth vs decline, OK vs critical, gained vs lost) - and always come with
an arrow, a sign or a label, so colour is never the only cue. Blue is the forecast.
"""
from __future__ import annotations

import argparse
import html
import itertools
import json
import threading
import traceback
import webbrowser
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd
from flask import Flask, Response, abort, request, send_file

ROOT = Path(__file__).resolve().parents[1]
CLEAN, OUT = ROOT / "data" / "clean", ROOT / "outputs"

# ---------------------------------------------------------------- tokens
INK, INK2, MUTED, GRID, AXIS = "#000000", "#4a4a4a", "#8a8a8a", "#ededed", "#c9c9c9"
FCST, BAND, FCST_LIGHT = "#257de0", "rgba(37,125,224,0.15)", "#b6d5f8"
GOOD, GOOD_TXT, BAD, BAD_TXT = "#0aac23", "#006c10", "#dc3c3d", "#b42318"
WARN, SERIOUS = "#fbb315", "#f18a59"
# categorical slots, fixed order (validated: adjacent CVD dE >= 11.8, normal-vision dE >= 20.5)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ORANGE = SERIES[1]
DIV_GOOD_BAD = [[0, BAD], [0.5, "#f2f2f2"], [1, GOOD]]          # growth: decline <-> growth
DIV_SIGN = [[0, "#1757ac"], [0.5, "#efefef"], [1, "#c0392b"]]      # correlation sign (not good/bad)
SEQ = [[0, "#f4f8fe"], [0.35, "#9dc8f7"], [0.7, "#2370cd"], [1, "#0e3d7e"]]
FONT = '-apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'
FC_START = "2026-10-16"   # between the last history month and the first forecast month

CSS = """
:root{--ink:#000;--ink2:#4a4a4a;--muted:#8a8a8a;--rule:#e3e3e3;--line:#c9c9c9;--fcst:#257de0;
--good:#0aac23;--good-t:#006c10;--bad:#dc3c3d;--bad-t:#b42318;--warn:#fbb315;--serious:#f18a59}
*{box-sizing:border-box}
html,body{background:#fff;color:var(--ink)}
body{margin:0;font:14px/1.5 -apple-system,BlinkMacSystemFont,"SF Pro Text","Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
-webkit-font-smoothing:antialiased}
.wrap{max-width:1440px;margin:0 auto;padding:20px 28px 56px}
header.top{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-end;gap:8px 32px;padding-bottom:14px}
.brand{font-size:13px;color:var(--ink2);margin:0}
h1{font-size:26px;line-height:1.15;margin:2px 0 0;font-weight:700;letter-spacing:-.015em}
.period{display:flex;gap:22px;font-size:13px;color:var(--ink2)}
.period b{display:block;color:var(--ink);font-weight:600;font-variant-numeric:tabular-nums}
.period .f b{color:var(--fcst)}
h2{font-size:19px;margin:22px 0 4px;font-weight:700;letter-spacing:-.01em}
h3{font-size:14px;margin:0;font-weight:650}
p{margin:6px 0}
ul{margin:6px 0 6px 18px;padding:0}
.note{color:var(--ink2);font-size:13px;max-width:78ch}
.filters{display:flex;flex-wrap:wrap;gap:10px 14px;align-items:flex-end;padding:12px 0;border-top:1px solid var(--rule)}
.filters label,.ctl label{display:flex;flex-direction:column;font-size:12px;color:var(--ink2);gap:3px}
select{font:inherit;font-size:13px;color:var(--ink);background:#fff;border:1px solid var(--line);border-radius:4px;padding:5px 8px;min-width:150px;max-width:260px}
select:focus-visible,button:focus-visible,a:focus-visible,input:focus-visible{outline:2px solid var(--fcst);outline-offset:2px}
nav{display:flex;flex-wrap:wrap;gap:0 2px;border-bottom:1px solid var(--rule);border-top:1px solid var(--rule)}
nav a{padding:10px 12px 9px;color:var(--ink2);text-decoration:none;border-bottom:2px solid transparent;font-size:13.5px;margin-bottom:-1px}
nav a:hover{color:var(--ink)}
nav a.on{color:var(--ink);border-bottom-color:var(--ink);font-weight:650}
.scope{font-size:12.5px;color:var(--ink2);margin:10px 0 0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));margin:14px 0 8px;border-top:2px solid var(--ink);border-bottom:1px solid var(--rule)}
.kpi{padding:12px 18px 14px 0;margin-right:18px}
.kpi+.kpi{border-left:1px solid var(--rule);padding-left:18px;margin-right:0}
.kpi .l{font-size:12.5px;color:var(--ink2)}
.kpi .v{font-size:28px;line-height:1.15;font-weight:650;margin-top:4px;font-variant-numeric:tabular-nums;letter-spacing:-.01em}
.kpi .s{font-size:12.5px;color:var(--ink2);margin-top:3px}
.kpi.tone{border-top:4px solid var(--tone);padding-top:9px}
.d{font-weight:650;font-variant-numeric:tabular-nums;white-space:nowrap}
.d.good{color:var(--good-t)}.d.bad{color:var(--bad-t)}.d.flat{color:var(--ink2)}
.row{display:grid;gap:28px;align-items:start;margin-top:18px}
.c2{grid-template-columns:1fr 1fr}.c3{grid-template-columns:1fr 1fr 1fr}.c21{grid-template-columns:2fr 1fr}.c12{grid-template-columns:1fr 2fr}
@media (max-width:1000px){.c2,.c3,.c21,.c12{grid-template-columns:1fr}.wrap{padding:16px}}
figure.ch{margin:18px 0 0}
.row figure.ch{margin-top:0}
.ch .hd{display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap}
.ch .sub{font-size:12.5px;color:var(--ink2);margin:2px 0 0;max-width:90ch}
.plot{width:100%}
.tbl{overflow:auto;max-height:440px;border-top:2px solid var(--ink);border-bottom:1px solid var(--rule);margin:8px 0 12px}
.tbl table{border-collapse:collapse;width:100%;font-size:12.5px;font-variant-numeric:tabular-nums}
.tbl th{position:sticky;top:0;background:#fff;color:var(--ink);text-align:left;font-weight:650;padding:7px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
.tbl td{padding:5px 10px;border-bottom:1px solid #f0f0f0;vertical-align:top}
.tbl tr:hover td{background:#f7f9fc}
.info{padding:10px 14px;border-left:3px solid var(--warn);background:#fffaf0;margin:12px 0}
.err{border-left-color:var(--bad);background:#fff5f5}
.ctl{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;margin:12px 0}
.ctl .chk{flex-direction:row;align-items:center;gap:5px;font-size:13px;color:var(--ink)}
a.btn,button{font:inherit;font-size:13px;color:var(--ink);background:#fff;border:1px solid var(--line);border-radius:4px;padding:5px 11px;text-decoration:none;cursor:pointer;display:inline-block}
a.btn:hover,button:hover{border-color:var(--ink)}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:4px;overflow:hidden;margin:10px 0}
.seg a{padding:5px 12px;color:var(--ink2);text-decoration:none;font-size:13px;border-right:1px solid var(--line)}
.seg a:last-child{border-right:0}
.seg a.on{background:var(--ink);color:#fff}
.dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:0 28px;margin:10px 0}
.dl a{display:block;padding:10px 0;border-bottom:1px solid var(--rule);color:var(--ink);text-decoration:none;font-weight:600}
.dl a:hover{color:var(--fcst)}
.dl span{display:block;color:var(--ink2);font-size:12.5px;font-weight:400}
.legend-inline{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:12.5px;color:var(--ink2);margin:6px 0}
.legend-inline i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
footer{margin-top:36px;padding-top:12px;border-top:1px solid var(--rule);color:var(--ink2);font-size:12.5px;max-width:110ch}
@media (prefers-reduced-motion:reduce){*{transition:none!important}}
"""

JS_HEAD = """
const CFG={displaylogo:false,responsive:true,displayModeBar:"hover",
 modeBarButtonsToRemove:["lasso2d","select2d","autoScale2d","toggleSpikelines","hoverClosestCartesian","hoverCompareCartesian"],
 toImageButtonOptions:{format:"png",scale:2}};
function P(id,d,l){Plotly.newPlot(id,d,l,CFG);}
"""


# ---------------------------------------------------------------- html helpers
def esc(s):
    return html.escape(str(s))


def _clean(o):
    """JSON-safe copy: arrays to lists, NaN/inf to null, timestamps to ISO dates."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (pd.Series, pd.Index, np.ndarray)):
        return _clean(list(o))
    if isinstance(o, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(o).strftime("%Y-%m-%d")
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _merge(a, b):
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _axis(**kw):
    return _merge(dict(gridcolor=GRID, linecolor=AXIS, zeroline=False, ticks="outside", tickcolor=AXIS, ticklen=4,
                       tickfont=dict(color=INK2, size=11), title=dict(font=dict(color=INK2, size=11)),
                       automargin=True, showline=True), kw)


def layout(time=False, legend=True, **kw):
    base = dict(
        paper_bgcolor="#fff", plot_bgcolor="#fff", font=dict(family=FONT, color=INK, size=12),
        margin=dict(l=6, r=14, t=34 if legend else 10, b=6),
        xaxis=_axis(showgrid=not time, hoverformat="%b %Y" if time else None),
        yaxis=_axis(),
        showlegend=legend,
        legend=dict(orientation="h", x=0, xanchor="left", y=1.02, yanchor="bottom", font=dict(size=11.5, color=INK2),
                    bgcolor="rgba(0,0,0,0)", traceorder="normal", itemclick="toggle", itemdoubleclick="toggleothers"),
        hovermode="x unified" if time else "closest",
        hoverlabel=dict(bgcolor="#fff", bordercolor=AXIS, font=dict(color=INK, family=FONT, size=12), align="left"),
        bargap=0.28, barcornerradius=3,
    )
    if not time:
        base["xaxis"].pop("hoverformat")
    return _merge(base, kw)


_IDS = itertools.count()


def chart(data, lay=None, h=320, title="", sub="", right=""):
    cid = f"c{next(_IDS)}"
    hd = ""
    if title or sub:
        hd = (f'<div class="hd"><h3>{esc(title)}</h3>{right}</div>' +
              (f'<p class="sub">{sub}</p>' if sub else ""))
    payload = json.dumps(_clean(data), separators=(",", ":"))
    lay_js = json.dumps(_clean(lay or layout()), separators=(",", ":"))
    return (f'<figure class="ch">{hd}<div id="{cid}" class="plot" style="height:{h}px" role="img" '
            f'aria-label="{esc(title or "chart")}"></div><script>P("{cid}",{payload},{lay_js})</script></figure>')


def kpi(label, value, sub="", tone=None):
    st = f' tone" style="--tone:{tone}' if tone else ""
    return f'<div class="kpi{st}"><div class="l">{esc(label)}</div><div class="v">{esc(value)}</div><div class="s">{sub}</div></div>'


def kpis(items):
    return '<section class="kpis">' + "".join(items) + "</section>"


def delta(v, text="", good="up"):
    """Signed change with an arrow; green when it moves the good way, red when it moves the bad way."""
    if v is None or not np.isfinite(v):
        return esc(text)
    if abs(v) < 0.0005:
        return f'<span class="d flat">● 0.0%</span> {esc(text)}'
    up = v > 0
    cls = "good" if up == (good == "up") else "bad"
    return f'<span class="d {cls}">{"▲" if up else "▼"} {abs(v) * 100:.1f}%</span> {esc(text)}'


def row(*parts, cls="c2"):
    return f'<div class="row {cls}">' + "".join(f"<div>{p}</div>" for p in parts) + "</div>"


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
    more = f'<div class="note">Showing the first {max_rows:,} of {n:,} rows. Download the CSV for all of them.</div>' if n > max_rows else ""
    st_ = f' style="max-height:{height}px"' if height else ""
    return f'<div class="tbl"{st_}>{sty.to_html()}</div>{more}'


def fmt_k(x):
    return f"{x/1e6:.2f}M" if abs(x) >= 1e6 else f"{x/1e3:.1f}k" if abs(x) >= 1e3 else f"{x:.0f}"


def to_dt(s):
    return pd.to_datetime(pd.Series(s).astype(str) + "-01")


def fc_marker(label=True, y_label=1.0):
    """Dashed line between history and forecast, as a layout shape + annotation."""
    shapes = [dict(type="line", x0=FC_START, x1=FC_START, y0=0, y1=1, yref="paper", line=dict(color=MUTED, width=1, dash="dash"))]
    ann = [dict(x=FC_START, y=y_label, yref="paper", text="Forecast", showarrow=False, xanchor="left", yanchor="top",
                xshift=6, font=dict(color=FCST, size=11.5))] if label else []
    return shapes, ann


def line(x, y, name, color, width=2, dash=None, fmt=",.0f", **kw):
    return dict(type="scatter", mode="lines", x=x, y=y, name=name, line=dict(color=color, width=width, dash=dash),
                hovertemplate=f"%{{y:{fmt}}}", **kw)


def hbar(labels, values, colors, text=None, hover=None, customdata=None):
    t = dict(type="bar", orientation="h", y=labels, x=values, marker=dict(color=colors), showlegend=False,
             cliponaxis=False)
    if text is not None:
        t.update(text=text, textposition="outside", textfont=dict(color=INK, size=11.5))
    if hover:
        t["hovertemplate"] = hover
    if customdata is not None:
        t["customdata"] = customdata
    return t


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
    for name, path in {"bt19": OUT / "backtest_19m.parquet", "so": CLEAN / "stockouts_clean.parquet",
                       "mac": CLEAN / "macro_clean.parquet"}.items():
        D[name] = pd.read_parquet(path) if path.exists() else None
    p = OUT / "backtest_summary.json"
    D["summary"] = json.load(open(p)) if p.exists() else {}
    p = OUT / "experiments" / "coverage.json"
    D["coverage"] = json.load(open(p)) if p.exists() else {}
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


# ---------------------------------------------------------------- shared timeline
RANGE_BUTTONS = dict(buttons=[dict(count=2, label="2 years", step="year", stepmode="backward"),
                              dict(count=4, label="4 years", step="year", stepmode="backward"),
                              dict(step="all", label="All")],
                     x=1, xanchor="right", y=1.02, yanchor="bottom", bgcolor="#fff", activecolor="#e8e8e8",
                     bordercolor=AXIS, borderwidth=1, font=dict(size=11.5, color=INK))


def timeline_traces(mh, mf, col="demand", fcol="p50", band=True, shipped=True, names=None):
    names = names or dict(ship="Shipped units", hist="Unconstrained demand", fc="Forecast P50")
    tr = []
    if shipped:
        tr.append(line(mh.index, mh["units"], names["ship"], MUTED, 1.2))
    tr.append(line(mh.index, mh[col], names["hist"], INK, 2))
    if mf is not None and len(mf):
        if band:
            tr.append(dict(type="scatter", mode="lines", x=mf.index, y=mf["p10"], line=dict(width=0, color=FCST),
                           name="P10", showlegend=False, hovertemplate="P10 %{y:,.0f}<extra></extra>"))
            tr.append(dict(type="scatter", mode="lines", x=mf.index, y=mf["p90"], line=dict(width=0, color=FCST),
                           fill="tonexty", fillcolor=BAND, name="P10–P90 range",
                           hovertemplate="P90 %{y:,.0f}<extra></extra>"))
        x = [mh.index[-1], *mf.index]
        y = [mh[col].iloc[-1], *mf[fcol]]
        tr.append(line(x, y, names["fc"], FCST, 2.5))
    return tr


# ================================================================ 1. Executive overview
def growth(c, dim):
    a = c.h[c.h.Date >= "2025-11"].groupby(dim)["Demand"].sum()
    b = c.fc[c.fc.Date <= "2027-10"].groupby(dim)["p50"].sum()
    m = pd.DataFrame({"last": a, "next": b}).fillna(0)
    m = m[m["last"] > 0]
    m["chg"] = m["next"] / m["last"] - 1
    return m.sort_values("chg")


def growth_chart(c, dim, lab):
    m = growth(c, dim)
    if not len(m):
        return ""
    data = [hbar(list(m.index), m["chg"] * 100, [GOOD if v >= 0 else BAD for v in m["chg"]],
                 text=[f"{'▲' if v >= 0 else '▼'} {v:+.1%}" for v in m["chg"]],
                 customdata=np.c_[m["last"], m["next"]],
                 hover="<b>%{y}</b><br>Last 12 months %{customdata[0]:,.0f}<br>Next 12 months "
                       "%{customdata[1]:,.0f}<br>Change %{x:+.1f}%<extra></extra>")]
    lim = max(5, float(np.nanmax(np.abs(m["chg"]))) * 100 * 1.45)
    lay = layout(legend=False, xaxis=dict(ticksuffix="%", range=[-lim, lim], zeroline=True, zerolinecolor=INK2,
                                          zerolinewidth=1, showgrid=True), yaxis=dict(showgrid=False, showline=False))
    return chart(data, lay, h=36 * len(m) + 60, title=f"By {lab}", sub="Next 12 months vs last 12 months")


def v_overview(c):
    if c.mh is None:
        return info("No history for the selected filters.")
    mh, mf, P = c.mh, c.mf, []
    last12, prev12 = mh["demand"].iloc[-12:].sum(), mh["demand"].iloc[-24:-12].sum()
    k = [kpi("Demand, last 12 months", fmt_k(last12),
             delta(last12 / prev12 - 1 if prev12 else np.nan, "vs the 12 months before"))]
    if mf is not None:
        n12 = mf["p50"].iloc[:12].sum()
        k += [kpi("Forecast, next 12 months", fmt_k(n12), delta(n12 / last12 - 1 if last12 else np.nan, "vs last 12 months")),
              kpi("19-month forecast (P50)", fmt_k(mf["p50"].sum()),
                  f"Range {fmt_k(mf['p10'].sum())} to {fmt_k(mf['p90'].sum())} (P10 to P90)"),
              kpi("19-month revenue (P50)", "$" + fmt_k(mf["Revenue_P50"].sum()), "List prices +4.5% in 2027, +4.0% in 2028")]
    s, sn = D["summary"].get("19m|final") or D["summary"].get("19m|blend"), D["summary"].get("19m|seasonal_naive")
    if s:
        rel = (s["WAPE"] - sn["WAPE"]) / sn["WAPE"] if sn else np.nan
        k.append(kpi("Backtest error (WAPE, 19-month holdout)", f"{s['WAPE'] * 100:.1f}%",
                     delta(rel, "vs seasonal naive", good="down")))
    P.append(kpis(k))
    shapes, ann = fc_marker()
    lay = layout(time=True, xaxis=dict(rangeselector=RANGE_BUTTONS, type="date"),
                 yaxis=dict(title=dict(text="units per month"), rangemode="tozero", tickformat="~s"),
                 shapes=shapes, annotations=ann, margin=dict(t=44))
    P.append(chart(timeline_traces(mh, mf), lay, h=430, title="Units: history into the 19-month forecast",
                   sub="Black is unconstrained demand (shipments corrected for stockouts), blue is the forecast with its "
                       "P10–P90 range. Drag to zoom, double-click to reset."))
    if c.fc is not None and len(c.fc):
        P.append("<h2>Where demand is heading</h2>")
        P.append(row(growth_chart(c, "Product_Family", "family"), growth_chart(c, "Region", "region"),
                     growth_chart(c, "Sales_Channel", "channel"), cls="c3"))
        a = c.h[c.h.Date >= "2025-11"].groupby(["Product_Family", "Region"])["Demand"].sum()
        b = c.fc[c.fc.Date <= "2027-10"].groupby(["Product_Family", "Region"])["p50"].sum()
        g = (b / a.replace(0, np.nan) - 1).unstack()
        if g.size > 1:
            lim = max(0.05, float(np.nanpercentile(np.abs(g.values), 95)))
            txt = [[("" if not np.isfinite(v) else f"{v:+.0%}") for v in r] for r in g.values]
            hm = [dict(type="heatmap", z=g.values * 100, x=list(g.columns), y=list(g.index), zmid=0, zmin=-lim * 100,
                       zmax=lim * 100, colorscale=DIV_GOOD_BAD, text=txt, texttemplate="%{text}",
                       textfont=dict(color=INK, size=12), xgap=3, ygap=3,
                       colorbar=dict(title=dict(text="change", side="right"), ticksuffix="%", thickness=10, len=0.9,
                                     outlinewidth=0),
                       hovertemplate="<b>%{y}</b> in %{x}<br>Next 12 vs last 12: %{z:+.1f}%<extra></extra>")]
            hl = layout(legend=False, xaxis=dict(showline=False, side="top", ticks=""), yaxis=dict(showline=False, ticks="",
                                                                                                    autorange="reversed"))
            P.append(chart(hm, hl, h=40 * len(g) + 90, title="Family × region: next 12 months vs last 12",
                           sub="Green cells grow, red cells shrink. The label in each cell is the change."))
    rl = layout(time=True, yaxis=dict(rangemode="tozero", tickprefix="$", tickformat="~s"),
                shapes=fc_marker(False)[0])
    rev = [line(mh.index, mh["revenue"], "Booked revenue", MUTED, 1.2, fmt="$,.0f"),
           line(mh.index, mh["revenue_unc"], "Revenue at unconstrained demand", INK, 2, fmt="$,.0f")]
    if mf is not None:
        rev.append(line([mh.index[-1], *mf.index], [mh["revenue_unc"].iloc[-1], *mf["Revenue_P50"]], "Forecast revenue P50",
                        FCST, 2.5, fmt="$,.0f"))
    mix = ""
    if c.fc is not None and len(c.fc):
        sh = c.fc.groupby("Product_Family")["p50"].sum().sort_values()
        sh = sh / sh.sum()
        mix = chart([hbar(list(sh.index), sh * 100, FCST, text=[f"{v:.1%}" for v in sh],
                          hover="<b>%{y}</b><br>%{x:.1f}% of forecast units<extra></extra>")],
                    layout(legend=False, xaxis=dict(ticksuffix="%", range=[0, float(sh.max()) * 140]),
                           yaxis=dict(showgrid=False, showline=False)),
                    h=34 * len(sh) + 60, title="Forecast mix by family", sub="Share of 19-month P50 units")
    P.append(row(chart(rev, rl, h=300, title="Revenue: history into forecast"), mix, cls="c21"))
    return "".join(P)


# ================================================================ 2. Data health
def v_health(c):
    P = []
    dq, ba = D["dq"], D["ba"]
    if dq is None:
        return info("Run the pipeline to create the data-quality outputs.")
    k = [kpi("Issue types found", f"{dq.issue_type.nunique():,}", f"in {dq.file.nunique()} files"),
         kpi("Rows affected", f"{int(dq.rows_affected.sum()):,}", "each one fixed, flagged or dropped")]
    if ba is not None:
        b = ba.set_index("metric")
        if "rows" in b.index:
            k.append(kpi("Rows after cleaning", f"{int(b.loc['rows', 'after']):,}",
                         delta(b.loc["rows", "after"] / b.loc["rows", "before"] - 1, "vs raw rows", good="flat")))
        if "distinct SKU labels" in b.index:
            k.append(kpi("SKU labels", f"{int(b.loc['distinct SKU labels', 'before']):,} → {int(b.loc['distinct SKU labels', 'after']):,}",
                         "spelling variants merged"))
    P.append(kpis(k))
    g = dq.groupby(["issue_type", "file"])["rows_affected"].sum().reset_index()
    g = g[g.rows_affected > 0].sort_values("rows_affected")
    tr = []
    for i, fl in enumerate(dict.fromkeys(dq["file"])):
        s = g[g.file == fl]
        tr.append(dict(type="bar", orientation="h", y=s["issue_type"], x=s["rows_affected"], name=fl,
                       marker=dict(color=SERIES[i % 8]), hovertemplate="<b>%{y}</b><br>%{x:,} rows<extra>" + fl + "</extra>"))
    issues = chart(tr, layout(xaxis=dict(type="log", title=dict(text="rows affected (log scale)")),
                              yaxis=dict(showgrid=False, showline=False, categoryorder="array",
                                         categoryarray=list(g["issue_type"])), barmode="group"),
                   h=22 * len(g) + 90, title="Issues by type and file")
    side = ""
    if ba is not None:
        bb = ba[~ba.metric.isin(["rows", "total units"])].copy()
        bb = bb[bb.before > 0]
        tr2 = [dict(type="bar", orientation="h", y=bb["metric"], x=bb["before"], name="Before cleaning",
                    marker=dict(color=BAD), hovertemplate="%{x:,.0f}<extra>before</extra>"),
               dict(type="bar", orientation="h", y=bb["metric"], x=bb["after"].clip(lower=0.8), name="After cleaning",
                    marker=dict(color=GOOD), customdata=bb["after"], hovertemplate="%{customdata:,.0f}<extra>after</extra>")]
        side = chart(tr2, layout(barmode="group", xaxis=dict(type="log", title=dict(text="count (log scale)")),
                                 yaxis=dict(showgrid=False, showline=False, autorange="reversed")),
                     h=34 * len(bb) + 90, title="Before vs after cleaning (train.csv)",
                     sub="Red is the raw file, green is after cleaning. A missing green bar means the problem is gone.")
    P.append(row(issues, side))
    if ba is not None:
        t = ba.copy()
        t["change"] = t["after"] - t["before"]
        P.append(row("<h3>Profile before vs after</h3>" + table(t, {"before": "{:,.0f}", "after": "{:,.0f}", "change": "{:+,.0f}"}),
                     "<h3>Data-quality register</h3>" + note("Machine-readable copy: <code>outputs/dq_issues.csv</code>") +
                     table(dq, height=380)))
    return "".join(P)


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
    last12, prev12 = g["demand"].iloc[-12:].sum(), g["demand"].iloc[-24:-12].sum()
    k = [kpi("Series in selection", f"{h4.groupby(['SKU_ID', 'Region']).ngroups:,}"),
         kpi("Demand, last 12 months", fmt_k(last12), delta(last12 / prev12 - 1 if prev12 else np.nan, "year on year")),
         kpi("Zero months", f"{(h4['Demand'] == 0).mean() * 100:.1f}%", "share of observed SKU-region months")]
    if D["ic"] is not None:
        ic = D["ic"].merge(h4[["SKU_ID", "Region"]].drop_duplicates(), on=["SKU_ID", "Region"])
        if len(ic):
            top = ic["demand_class"].value_counts()
            k.append(kpi("Most common demand class", top.index[0].capitalize(), f"{top.iloc[0] / top.sum():.0%} of series"))
    P.append(kpis(k))
    tr = [line(g.index, g["units"], "Shipped units", MUTED, 1.2),
          dict(line(g.index, g["demand"], "Unconstrained demand", INK, 2), mode="lines+markers" if sk else "lines",
               marker=dict(size=5, color=INK))]
    if sk and rg:
        z = g[g["demand"] == 0]
        tr.append(dict(type="scatter", mode="markers", x=z.index, y=z["demand"], name="Zero month (no order)",
                       marker=dict(color=BAD, size=9, line=dict(color="#fff", width=2)), hovertemplate="zero month<extra></extra>"))
        miss = g[g["demand"].isna()]
        tr.append(dict(type="scatter", mode="markers", x=miss.index, y=np.zeros(len(miss)), name="Missing row (not a zero)",
                       marker=dict(color=BAD, size=10, symbol="x-thin", line=dict(color=BAD, width=2)),
                       hovertemplate="missing row<extra></extra>"))
    shapes, ann = [], []
    if sk:
        inf = SKU.set_index("SKU_ID").loc[sk]
        for lab, dt in (("Launch", inf["Launch_Date"]), ("EOL", inf["EOL_Date"])):
            if isinstance(dt, str) and "2019-01" <= dt <= "2026-10":
                shapes.append(dict(type="line", x0=dt + "-01", x1=dt + "-01", y0=0, y1=1, yref="paper",
                                   line=dict(color=INK2, width=1, dash="dot")))
                ann.append(dict(x=dt + "-01", y=1, yref="paper", text=lab, showarrow=False, xanchor="left", xshift=4,
                                font=dict(size=11, color=INK2)))
    P.append(chart(tr, layout(time=True, yaxis=dict(rangemode="tozero", tickformat="~s"),
                              xaxis=dict(rangeselector=RANGE_BUTTONS, type="date"), shapes=shapes, annotations=ann,
                              margin=dict(t=44)), h=360, title="Monthly demand"))
    hm = h4.groupby(["Year", "Month"])["Demand"].sum().unstack()
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    heat = dict(type="heatmap", z=hm.values, x=[months[m - 1] for m in hm.columns], y=[str(y) for y in hm.index],
                colorscale=SEQ, xgap=2, ygap=2, colorbar=dict(title=dict(text="units", side="right"), thickness=10,
                                                              outlinewidth=0),
                hovertemplate="%{x} %{y}: %{z:,.0f} units<extra></extra>")
    if sk and rg:
        heat.update(text=[[("" if np.isnan(v) else f"{v:.0f}") for v in r] for r in hm.values], texttemplate="%{text}",
                    textfont=dict(size=10))
    seas = chart([heat], layout(legend=False, xaxis=dict(showline=False, ticks="", side="top"),
                                yaxis=dict(showline=False, ticks="", autorange="reversed")),
                 h=30 * len(hm) + 80, title="Seasonality: demand by year and month")
    # seasonal profile: each full year indexed to its own monthly mean
    yrs = [y for y in hm.index if hm.loc[y].notna().sum() == 12][-4:]
    prof = []
    for i, y in enumerate(yrs):
        v = hm.loc[y] / hm.loc[y].mean() * 100
        prof.append(dict(type="scatter", mode="lines+markers", x=months, y=v.values, name=str(y),
                         line=dict(color=SERIES[i], width=2), marker=dict(size=6),
                         hovertemplate=f"{y} %{{x}}: %{{y:.0f}}<extra></extra>"))
    profile = chart(prof, layout(yaxis=dict(title=dict(text="index (year average = 100)")),
                                 shapes=[dict(type="line", x0=0, x1=1, xref="paper", y0=100, y1=100,
                                              line=dict(color=AXIS, width=1))]),
                    h=300, title="Seasonal profile", sub="Each full year scaled to its own average, so the shapes compare")
    P.append(row(seas, profile))
    side = []
    if D["ic"] is not None:
        ic = D["ic"].merge(h4[["SKU_ID", "Region"]].drop_duplicates(), on=["SKU_ID", "Region"])
        vc = ic["demand_class"].value_counts().sort_values()
        side.append(chart([hbar([v.capitalize() for v in vc.index], vc.values, FCST, text=[f"{v:,}" for v in vc.values],
                                hover="%{y}: %{x:,} series<extra></extra>")],
                          layout(legend=False, xaxis=dict(range=[0, vc.max() * 1.25]), yaxis=dict(showgrid=False, showline=False)),
                          h=34 * len(vc) + 60, title="Demand class (Syntetos–Boylan)",
                          sub="Smooth: regular orders. Intermittent: gaps between orders. Erratic or lumpy: volatile sizes."))
    if sk:
        side.append("<h3>Lifecycle</h3>" + table(
            SKU[SKU.SKU_ID == sk][["Launch_Date", "EOL_Date", "Replaces_SKU", "Lifecycle_Status",
                                   "Powertrain_Application"]].T.reset_index().set_axis(["field", "value"], axis=1)))
    if side:
        P.append(row(*side))
    return "".join(P)


# ================================================================ 4. Anomaly monitor
DEFAULT_TYPES = ["stockout_listed", "stockout_inferred", "one_off_order", "unit_error_x10", "customer_strike"]


def v_anomaly(c):
    if D["anom"] is None:
        return info("Anomaly register not found. Run the pipeline.")
    an = c.apply(D["anom"].merge(H[["Date", "SKU_ID", "Region", "Sales_Channel"]], on=["Date", "SKU_ID", "Region"],
                                 how="left"))
    if not len(an):
        return info("No anomalies for this selection.")
    types = an["anomaly_type"].value_counts()
    sel = c.args.getlist("types") if c.args.get("an") else [t for t in DEFAULT_TYPES if t in types.index]
    cat = an["category"].value_counts()
    P = [kpis([kpi("Flagged points", f"{len(an):,}", f"{an.groupby(['SKU_ID', 'Region']).ngroups:,} series affected"),
               kpi("Real events", f"{int(cat.get('real event', 0)):,}", "kept in demand, explained"),
               kpi("Data errors", f"{int(cat.get('data error', 0)):,}", "corrected in cleaning",
                   tone=BAD if cat.get("data error", 0) else None),
               kpi("Anomaly types", f"{len(types)}")])]
    boxes = "".join(f'<label class="chk"><input type="checkbox" name="types" value="{esc(t)}"'
                    f'{" checked" if t in sel else ""}>{esc(t)}</label>' for t in types.index)
    form = view_form(c, f'<input type="hidden" name="an" value="1">{boxes}<button type="submit">Update chart</button>',
                     drop=("types", "an"))
    g = monthly_hist(c.h)
    tr = [line(g.index, g["units"], "Shipped units", MUTED, 1.2), line(g.index, g["demand"], "Unconstrained demand", INK, 1.8)]
    order = list(types.index)
    for t in sel:
        cnt = an[an.anomaly_type == t].groupby("Date").size()
        x = to_dt(cnt.index).values
        i = order.index(t)
        tr.append(dict(type="scatter", mode="markers", x=x, y=g["demand"].reindex(x).values, name=t,
                       customdata=cnt.values,
                       marker=dict(size=np.clip(np.sqrt(cnt.values) * 3.2, 8, 34), color=SERIES[i % 8], opacity=0.85,
                                   line=dict(color="#fff", width=2)),
                       hovertemplate=f"{t}: %{{customdata:,}} points<extra></extra>"))
    over = chart(tr, layout(time=True, yaxis=dict(rangemode="tozero", tickformat="~s")), h=380,
                 title="Flagged points on the demand series", sub="Marker size grows with the number of flagged SKU-region points that month.")
    tb = an.groupby(["anomaly_type", "category"]).size().rename("points").reset_index().sort_values("points")
    bars = chart([hbar(list(tb["anomaly_type"]), tb["points"], [BAD if v == "data error" else FCST for v in tb["category"]],
                       text=[f"{v:,}" for v in tb["points"]], customdata=tb["category"],
                       hover="<b>%{y}</b><br>%{x:,} points<br>%{customdata}<extra></extra>")],
                 layout(legend=False, xaxis=dict(range=[0, tb.points.max() * 1.22]), yaxis=dict(showgrid=False, showline=False)),
                 h=26 * len(tb) + 60, title="Flagged points by type",
                 sub='<span style="color:#257de0">■</span> real event &nbsp; <span style="color:#dc3c3d">■</span> data error')
    P.append(row(bars, form + over, cls="c12"))
    rt = c.args.get("rtype", "")
    P.append("<h2>Anomaly register</h2>" + note("Every flagged point with its type, the reason and the action taken."))
    P.append(view_form(c, select("rtype", list(types.index), rt, "Filter by type"), drop=("rtype",)))
    a2 = an if not rt else an[an.anomaly_type == rt]
    P.append(table(a2[["Date", "SKU_ID", "Region", "Customer_Name", "anomaly_type", "category", "Units_Sold", "Demand",
                       "reason", "action"]].sort_values("Date"), height=380))
    return "".join(P)


# ================================================================ 5. Forecast & accuracy
def v_accuracy(c):
    acc = D["acc"]
    P = []
    if acc is None:
        return info("Backtest metrics not found. Run the pipeline.")
    tag = c.args.get("hz", "19m")
    a = acc[acc.holdout == tag]
    MAIN = "final" if (a.model == "final").any() else "blend"
    tot = a[a.dimension == "all"].set_index("model")
    s, sn = tot.loc[MAIN], tot.loc["seasonal_naive"] if "seasonal_naive" in tot.index else None
    k = [kpi("WAPE, blend + guardrails", f"{s.WAPE * 100:.1f}%",
             delta((s.WAPE - sn.WAPE) / sn.WAPE, "vs seasonal naive", good="down") if sn is not None else ""),
         kpi("Bias", f"{s.bias * 100:+.1f}%", "over-forecast" if s.bias > 0 else "under-forecast",
             tone=GOOD if abs(s.bias) <= 0.03 else BAD)]
    if sn is not None:
        k.append(kpi("Seasonal naive WAPE", f"{sn.WAPE * 100:.1f}%", "same month last year, the baseline to beat"))
    cov = D["coverage"].get("holdout_coverage")
    if cov and tag == "19m":
        k.append(kpi("P10–P90 coverage", f"{cov * 100:.1f}%", "of actuals inside the range (target 80%)",
                     tone=GOOD if cov >= 0.78 else BAD))
    P.append(seg(c, "hz", [("19m", "19-month holdout, origin Mar 2025"), ("18m", "May 2025 onward (fully unseen)"),
                           ("12m", "12-month check, origin Oct 2025")], tag))
    P.append(kpis(k))
    bt = D["bt19"]
    if bt is not None and tag in ("19m", "18m"):
        b2 = bt if tag == "19m" else bt[bt["date"] >= "2025-05"]
        for kk, col in (("family", "Product_Family"), ("region", "Region"), ("channel", "Sales_Channel"),
                        ("sku", "SKU_ID"), ("customer_name", "Customer_Name")):
            if col in c.filt and kk in b2:
                b2 = b2[b2[kk] == c.filt[col]]
        if len(b2) and MAIN in b2:
            g = b2.groupby("date")[["d", MAIN, "seasonal_naive"]].sum()
            g.index = to_dt(g.index).values
            w = np.abs(b2["d"] - b2[MAIN]).sum() / b2["d"].sum()
            ws = np.abs(b2["d"] - b2["seasonal_naive"]).sum() / b2["d"].sum()
            tr = [line(g.index, g["d"], "Actual demand", INK, 2.2),
                  line(g.index, g[MAIN], "LightGBM blend + guardrails", FCST, 2.2),
                  line(g.index, g["seasonal_naive"], "Seasonal naive", ORANGE, 1.6, dash="dash")]
            gap = g[MAIN] - g["d"]
            tr.append(dict(type="bar", x=g.index, y=gap, name="Forecast − actual", yaxis="y2", showlegend=True,
                           marker=dict(color=[BAD if v > 0 else FCST_LIGHT for v in gap]),
                           hovertemplate="gap %{y:+,.0f}<extra></extra>"))
            lay = layout(time=True, yaxis=dict(domain=[0.32, 1], rangemode="tozero", tickformat="~s",
                                               title=dict(text="units")),
                         yaxis2=_axis(domain=[0, 0.22], anchor="x", tickformat="~s", title=dict(text="gap"),
                                      zeroline=True, zerolinecolor=INK2),
                         xaxis=dict(anchor="y2"))
            P.append(chart(tr, lay, h=440, title="Holdout: actual vs forecast, month by month",
                           sub=f"WAPE in this filter <b>{w * 100:.1f}%</b> against {ws * 100:.1f}% for seasonal naive. "
                               "Lower panel: red bars are months the model ran high, light blue months it ran low."))
    lines_ = [(MAIN, "LightGBM blend + guardrails", FCST, None, 2.4), ("seasonal_naive", "Seasonal naive", ORANGE, None, 1.8),
              ("ma12", "12-month average", MUTED, None, 1.6), ("croston_sba", "Croston-SBA", MUTED, "dot", 1.6)]
    dd = a[(a.dimension == "h") & a.model.isin([m for m, *_ in lines_])]
    tw = []
    for m, lab, colr, ls, wd in lines_:
        sdf = dd[dd.model == m].sort_values("key", key=lambda x: x.astype(float))
        if len(sdf):
            tw.append(dict(type="scatter", mode="lines+markers", x=sdf["key"].astype(float), y=sdf["WAPE"] * 100, name=lab,
                           line=dict(color=colr, width=wd, dash=ls), marker=dict(size=6),
                           hovertemplate="%{y:.1f}%"))
    wl = layout(xaxis=dict(title=dict(text="months ahead"), dtick=2, showgrid=False), yaxis=dict(ticksuffix="%"),
                hovermode="x unified")
    bm = dd[dd.model == MAIN].sort_values("key", key=lambda x: x.astype(float))
    tb = [dict(type="bar", x=bm["key"].astype(float), y=bm["bias"] * 100,
               marker=dict(color=[BAD if v > 0 else FCST for v in bm["bias"]]), showlegend=False,
               hovertemplate="h=%{x}: %{y:+.1f}%<extra></extra>")]
    bl = layout(legend=False, xaxis=dict(title=dict(text="months ahead"), dtick=2, showgrid=False),
                yaxis=dict(ticksuffix="%", zeroline=True, zerolinecolor=INK2, title=dict(text="+ over, − under")))
    P.append(row(chart(tw, wl, h=320, title="Error by horizon", sub="WAPE of the blend and the baselines"),
                 chart(tb, bl, h=320, title="Bias by horizon",
                       sub='<span style="color:#dc3c3d">■</span> over-forecast &nbsp; <span style="color:#257de0">■</span> under-forecast')))
    charts = []
    for dim, lab in [("family", "family"), ("region", "region"), ("channel", "channel")]:
        sdf = a[(a.dimension == dim) & (a.model == MAIN)].set_index("key")
        base = a[(a.dimension == dim) & (a.model == "seasonal_naive")].set_index("key")["WAPE"]
        sdf = sdf.assign(sn=base).sort_values("WAPE", ascending=False)
        tr = [dict(type="bar", orientation="h", y=list(sdf.index), x=sdf["WAPE"] * 100, name="Blend",
                   marker=dict(color=FCST), customdata=np.c_[sdf["bias"] * 100, sdf["sn"] * 100],
                   text=[f"{w * 100:.1f}%" for w in sdf["WAPE"]], textposition="inside", insidetextanchor="end",
                   textfont=dict(color="#fff", size=11),
                   hovertemplate="<b>%{y}</b><br>WAPE %{x:.1f}%<br>bias %{customdata[0]:+.1f}%<br>seasonal naive "
                                 "%{customdata[1]:.1f}%<extra></extra>"),
              dict(type="scatter", mode="markers", y=list(sdf.index), x=sdf["sn"] * 100, name="Seasonal naive",
                   marker=dict(color=ORANGE, symbol="diamond", size=11, line=dict(color="#fff", width=1.5)),
                   hovertemplate="seasonal naive %{x:.1f}%<extra></extra>")]
        charts.append(chart(tr, layout(xaxis=dict(ticksuffix="%", rangemode="tozero"),
                                       yaxis=dict(showgrid=False, showline=False)),
                            h=34 * len(sdf) + 80, title=f"WAPE by {lab}"))
    P.append("<h2>Where the error sits</h2>" + note("Blue bars are the blend, orange diamonds the seasonal-naive baseline. "
                                                     "Hover a bar for its bias."))
    P.append(row(*charts, cls="c3"))
    t = a[a.dimension == "all"][["model", "WAPE", "bias"]].sort_values("WAPE")
    P.append(row("<h3>All series: every model scored</h3>" + table(t, {"WAPE": "{:.2%}", "bias": "{:+.2%}"}) +
                 note("Weights and settings were chosen on two earlier origins (2023-09 and 2023-03) using only months up "
                      "to 2025-03, before the holdout was scored."),
                 _history_fc(c), cls="c12"))
    return "".join(P)


def _history_fc(c):
    if c.mh is None:
        return ""
    mh = c.mh[c.mh.index >= pd.Timestamp("2023-01-01")]
    shapes, ann = fc_marker()
    return chart(timeline_traces(mh, c.mf), layout(time=True, yaxis=dict(rangemode="tozero", tickformat="~s"),
                                                    shapes=shapes, annotations=ann),
                 h=330, title="The forecast continues the history", sub="2023 onward, P10–P90 range shaded")


# ================================================================ 6. Macro lead/lag
MACRO_SHORT = {"ISM_Manufacturing_PMI": "ISM PMI", "Auto_Production_YoY_Pct": "Auto production YoY",
               "Vehicle_Inventory_Days": "Vehicle inventory days", "New_Vehicle_Orders_Index": "New vehicle orders",
               "Industrial_Util_Rate_Pct": "Industrial utilisation", "EV_Adoption_Index": "EV adoption",
               "Raw_Material_Cost_Index": "Raw material cost", "Fuel_Price_Index": "Fuel price"}


def v_macro(c):
    if D["llbest"] is None:
        return info("Run the drivers step.")
    b = D["llbest"]
    piv = b.pivot(index="family", columns="indicator", values="corr")
    lag = b.pivot(index="family", columns="indicator", values="lag")
    txt = [[f"{v:+.2f}<br>lag {int(l)}" for v, l in zip(r, lr)] for r, lr in zip(piv.values, lag.values)]
    hm = dict(type="heatmap", z=piv.values, x=[MACRO_SHORT.get(x, x) for x in piv.columns], y=list(piv.index),
              zmid=0, zmin=-1, zmax=1, colorscale=DIV_SIGN, text=txt, texttemplate="%{text}",
              textfont=dict(size=11, color=INK), xgap=3, ygap=3, customdata=lag.values,
              colorbar=dict(title=dict(text="correlation", side="right"), thickness=10, outlinewidth=0),
              hovertemplate="<b>%{y}</b><br>%{x}<br>corr %{z:+.2f} at lag %{customdata} months<extra></extra>")
    P = [chart([hm], layout(legend=False, xaxis=dict(showline=False, ticks="", side="top"),
                            yaxis=dict(showline=False, ticks="", autorange="reversed")),
               h=48 * len(piv) + 110, title="Which indicator leads which family",
               sub="Correlation of year-on-year demand growth with each indicator's year-on-year change, at the lead "
                   "(months the indicator moves first) where it is strongest. COVID months excluded.")]
    fams = sorted(D["ll"].family.unique())
    fam = c.args.get("mfam") or (c.sel["fam"] if c.sel["fam"] in fams else fams[0])
    fb = b[b.family == fam].assign(a=lambda x: x["corr"].abs()).sort_values("a", ascending=False)
    inds = list(MACRO_SHORT)
    ind = c.args.get("mind") or (fb["indicator"].iloc[0] if len(fb) else inds[0])
    ind = ind if ind in inds else inds[0]
    P.append(view_form(c, select("mfam", fams, fam, "Family", blank=None) +
                       select("mind", inds, ind, "Indicator", blank=None), drop=("mfam", "mind")))
    l2 = D["ll"][D["ll"].family == fam].pivot(index="indicator", columns="lag", values="corr")
    byl = chart([dict(type="heatmap", z=l2.values, x=[str(x) for x in l2.columns], y=[MACRO_SHORT.get(x, x) for x in l2.index],
                      zmid=0, zmin=-1, zmax=1, colorscale=DIV_SIGN, xgap=2, ygap=2,
                      text=[[f"{v:+.2f}" for v in r] for r in l2.values], texttemplate="%{text}", textfont=dict(size=10),
                      colorbar=dict(thickness=10, outlinewidth=0),
                      hovertemplate="%{y}, lead %{x} months: %{z:+.2f}<extra></extra>")],
                layout(legend=False, xaxis=dict(title=dict(text="lead (months)"), showline=False, ticks=""),
                       yaxis=dict(showline=False, ticks="", autorange="reversed")),
                h=36 * len(l2) + 90, title=f"{fam}: correlation by lead")
    lead = ""
    if D["mac"] is not None:
        m = D["mac"].set_index("Date")[ind]
        fam_m = H[H.Product_Family == fam].groupby("Date")["Demand"].sum()
        gy = (fam_m / fam_m.shift(12) - 1) * 100
        mx = m - m.shift(12)
        x1, x2 = to_dt(mx.index).values, to_dt(gy.index).values
        best = fb[fb.indicator == ind]
        lg = int(best["lag"].iloc[0]) if len(best) else 0
        tr = [dict(type="scatter", mode="lines", x=x1, y=mx.values, name=f"{MACRO_SHORT[ind]}, change vs a year ago",
                   line=dict(color=SERIES[6], width=2), hovertemplate="%{y:+.1f}", xaxis="x", yaxis="y"),
              dict(type="scatter", mode="lines", x=x2, y=gy.values, name=f"{fam} demand, YoY growth",
                   line=dict(color=INK, width=2), hovertemplate="%{y:+.1f}%", xaxis="x", yaxis="y2")]
        lay = layout(time=True, yaxis=dict(domain=[0.55, 1], zeroline=True, zerolinecolor=AXIS, title=dict(text="indicator")),
                     yaxis2=_axis(domain=[0, 0.45], anchor="x", ticksuffix="%", zeroline=True, zerolinecolor=AXIS,
                                  title=dict(text="demand")),
                     shapes=[dict(type="rect", x0="2020-02-01", x1="2021-06-01", y0=0, y1=1, yref="paper",
                                  fillcolor="#f2f2f2", line=dict(width=0), layer="below")],
                     annotations=[dict(x="2020-10-01", y=1, yref="paper", text="COVID (excluded)", showarrow=False,
                                       font=dict(size=10.5, color=INK2), yanchor="top")])
        lead = chart(tr, lay, h=380, title="Does the indicator move first?",
                     sub=f"Two panels, one time axis. Best lead for this pair: <b>{lg} months</b>.")
    P.append(row(byl, lead))
    P.append("<h2>Is the lag stable?</h2>" + note("Best lag found separately in 2019–22 and 2023–26."))
    P.append(table(b[["family", "indicator", "lag", "corr", "lag_2019_22", "corr_2019_22", "lag_2023_26",
                      "corr_2023_26", "stable"]].sort_values(["family", "corr"], key=lambda s: s if pd.api.types.is_string_dtype(s)
                                                             else -s.abs()), height=320))
    if D["ev"] is not None:
        e = D["ev"].set_index("Year")
        tr = []
        for col, colr in (("ICE", "#b8b8b8"), ("Universal", SERIES[0]), ("EV", SERIES[2])):
            if col in e:
                tr.append(dict(type="bar", x=e.index.astype(str), y=e[col] * 100, name=col, marker=dict(color=colr),
                               hovertemplate=f"{col} %{{y:.1f}}%<extra></extra>"))
        evs = e.get("EV", pd.Series(0, index=e.index))
        ann = [dict(x=str(y), y=101, text=f"EV {v * 100:.1f}%", showarrow=False, yanchor="bottom", font=dict(size=11, color=INK2))
               for y, v in evs.items()]
        P.append(chart(tr, layout(barmode="stack", yaxis=dict(ticksuffix="%", range=[0, 112]), annotations=ann,
                                  xaxis=dict(showgrid=False), bargap=0.35),
                       h=300, title="Shift to electric vehicles", sub="Share of demand by powertrain application"))
    return "".join(P)


# ================================================================ 7. What-if
def v_whatif(c):
    fc = c.fc
    if fc is None or "pmi_m3" not in fc or not len(fc):
        return info("Scenario forecasts not found. Run the pipeline.")
    g = fc.groupby("Date")[["p50", "pmi_m3", "pmi_p3"]].sum()
    g.index = to_dt(g.index).values
    base = g["p50"].sum()
    P = [kpis([kpi("Base forecast, 19 months", fmt_k(base), "P50 units"),
               kpi("ISM PMI 3 points lower", fmt_k(g["pmi_m3"].sum()), delta(g["pmi_m3"].sum() / base - 1, "vs base")),
               kpi("ISM PMI 3 points higher", fmt_k(g["pmi_p3"].sum()), delta(g["pmi_p3"].sum() / base - 1, "vs base")),
               kpi("Units at stake", fmt_k(g["pmi_p3"].sum() - g["pmi_m3"].sum()), "between the two scenarios")])]
    tr = [dict(type="scatter", mode="lines", x=g.index, y=g["pmi_m3"], line=dict(width=0), showlegend=False,
               hoverinfo="skip"),
          dict(type="scatter", mode="lines", x=g.index, y=g["pmi_p3"], line=dict(width=0), fill="tonexty",
               fillcolor="rgba(0,0,0,0.05)", name="Scenario spread", hoverinfo="skip"),
          line(g.index, g["pmi_p3"], "PMI +3", GOOD, 2, dash="dash"),
          line(g.index, g["p50"], "Base", FCST, 2.6),
          line(g.index, g["pmi_m3"], "PMI −3", BAD, 2, dash="dash")]
    P.append(chart(tr, layout(time=True, yaxis=dict(tickformat="~s", title=dict(text="units per month"))), h=380,
                   title="Forecast under a shifted ISM Manufacturing PMI path",
                   sub="The PMI path moves by ±3 points from Nov 2026. Each family responds with its measured growth per "
                       "PMI point after its lead time; families with no positive PMI link stay flat."))
    fam = fc.groupby("Product_Family")[["p50", "pmi_m3", "pmi_p3"]].sum()
    fam = fam.assign(dn=fam.pmi_m3 - fam.p50, up=fam.pmi_p3 - fam.p50).sort_values("up")
    tr = [dict(type="bar", orientation="h", y=list(fam.index), x=fam["dn"], name="PMI −3", marker=dict(color=BAD),
               hovertemplate="%{y}: %{x:+,.0f} units<extra>PMI −3</extra>"),
          dict(type="bar", orientation="h", y=list(fam.index), x=fam["up"], name="PMI +3", marker=dict(color=GOOD),
               hovertemplate="%{y}: %{x:+,.0f} units<extra>PMI +3</extra>")]
    imp = chart(tr, layout(barmode="relative", xaxis=dict(tickformat="~s", zeroline=True, zerolinecolor=INK2,
                                                          title=dict(text="units vs base, 19 months")),
                           yaxis=dict(showgrid=False, showline=False)),
                h=40 * len(fam) + 90, title="Impact by family")
    tbl = ""
    if D["pmi"] is not None:
        tbl = "<h3>Sensitivity used</h3>" + table(D["pmi"], {"growth_per_pmi_point": "{:+.2%}", "corr": "{:.2f}"}) + \
              note("Source: <code>outputs/pmi_elasticity.csv</code> (YoY regression, COVID excluded).")
    P.append(row(imp, tbl))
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
        return info("Forecast not found. Run the pipeline.")
    lvl = c.args.get("plan", "Product_Family")
    lvl = lvl if lvl in PLAN_BY else "Product_Family"
    tot = c.fc.groupby("Date")[["p50", "p90"]].sum()
    tot.index = to_dt(tot.index).values
    buf = tot["p90"].sum() - tot["p50"].sum()
    P = [kpis([kpi("Expected units (P50), 19 months", fmt_k(tot["p50"].sum())),
               kpi("Plan to secure (P90), 19 months", fmt_k(tot["p90"].sum())),
               kpi("Safety buffer", fmt_k(buf), f"{buf / tot['p50'].sum():.0%} on top of P50"),
               kpi("Peak month to secure", fmt_k(tot["p90"].max()), pd.Timestamp(tot["p90"].idxmax()).strftime("%b %Y"))])]
    tr = [dict(type="bar", x=tot.index, y=tot["p50"], name="P50, expected", marker=dict(color=FCST),
               hovertemplate="P50 %{y:,.0f}<extra></extra>"),
          dict(type="bar", x=tot.index, y=tot["p90"] - tot["p50"], name="Buffer to P90", marker=dict(color=FCST_LIGHT),
               customdata=tot["p90"], hovertemplate="buffer %{y:,.0f}<br>P90 %{customdata:,.0f}<extra></extra>")]
    main = chart(tr, layout(time=True, barmode="stack", yaxis=dict(tickformat="~s"), bargap=0.18), h=340,
                 title="Units to secure each month", sub="Plan to P90: expected demand plus a buffer for the high case")
    fb = c.fc.groupby("Product_Family")[["p50", "p90"]].sum().assign(b=lambda x: x.p90 - x.p50).sort_values("b")
    side = chart([hbar(list(fb.index), fb["b"], FCST_LIGHT, text=[fmt_k(v) for v in fb["b"]],
                       customdata=(fb["b"] / fb["p50"] * 100), hover="<b>%{y}</b><br>buffer %{x:,.0f} units "
                                                                       "(%{customdata:.0f}% of P50)<extra></extra>")],
                 layout(legend=False, xaxis=dict(tickformat="~s", range=[0, fb.b.max() * 1.25]),
                        yaxis=dict(showgrid=False, showline=False)),
                 h=34 * len(fb) + 60, title="Buffer by family")
    P.append(row(main, side, cls="c21"))
    P.append(seg(c, "plan", list(PLAN_BY.items()), lvl) +
             f' &nbsp; <a class="btn" href="{esc(c.url("/export/procurement", plan=lvl))}">Download P90 plan (CSV)</a>')
    P.append(table(procurement(c, lvl).reset_index(), height=380))
    return "".join(P)


# ================================================================ 9. Lifecycle
def v_lifecycle(c):
    lc = SKU[(SKU.EOL_Date.fillna("") >= "2026-11") | (SKU.Launch_Date >= "2026-11") | SKU.Replaces_SKU.notna()]
    if c.sel["fam"]:
        lc = lc[lc.Product_Family == c.sel["fam"]]
    P = [kpis([kpi("Launches in the forecast window", f"{(lc.Launch_Date >= '2026-11').sum():,}", "new SKUs from Nov 2026",
                   tone=GOOD),
               kpi("End of life in the window", f"{(lc.EOL_Date.fillna('') >= '2026-11').sum():,}", "forecast drops to 0 after EOL",
                   tone=BAD),
               kpi("Replacement pairs", f"{lc.Replaces_SKU.notna().sum():,}", "successor replaces a predecessor")])]
    tl = lc.copy()
    tl["start"] = tl["Launch_Date"].where(tl["Launch_Date"] >= "2023-01", "2023-01")
    tl["end"] = tl["EOL_Date"].fillna("2028-05").where(tl["EOL_Date"].fillna("2028-05") <= "2028-05", "2028-05")
    tl = tl.sort_values(["start", "SKU_ID"], ascending=[False, True])
    s0, s1 = pd.to_datetime(tl["start"] + "-01"), pd.to_datetime(tl["end"] + "-01")
    kind = np.where(tl["Launch_Date"] >= "2026-11", "launch", np.where(tl["EOL_Date"].fillna("") >= "2026-11", "eol", "other"))
    colr = {"launch": GOOD, "eol": BAD, "other": "#b8b8b8"}
    name = {"launch": "Launches in the window", "eol": "Reaches EOL in the window", "other": "Other replacement SKUs"}
    tr = []
    for kd in ("launch", "eol", "other"):
        m = kind == kd
        if m.any():
            tr.append(dict(type="bar", orientation="h", y=tl["SKU_ID"][m], base=s0[m].dt.strftime("%Y-%m-%d"),
                           x=((s1[m] - s0[m]).dt.days * 86400000).values, name=name[kd], marker=dict(color=colr[kd]),
                           customdata=np.c_[tl["Launch_Date"][m], tl["EOL_Date"][m].fillna("none"), tl["SKU_Description"][m]],
                           hovertemplate="<b>%{y}</b> %{customdata[2]}<br>launch %{customdata[0]}, EOL %{customdata[1]}"
                                         "<extra></extra>"))
    shapes, ann = fc_marker()
    gantt = chart(tr, layout(barmode="overlay", xaxis=dict(type="date", range=["2023-01-01", "2028-06-01"]),
                             yaxis=dict(showgrid=False, showline=False, type="category", tickfont=dict(size=10.5)),
                             shapes=shapes, annotations=ann, bargap=0.35),
                  h=min(18 * len(tl) + 90, 900), title="SKU lives, 2023 to the end of the forecast",
                  sub="Each bar runs from launch to EOL (or to May 2028). Green launches in the forecast window, red reaches EOL in it.")
    P.append(row(gantt, "<h3>Launches, replacements and EOLs</h3>" + table(
        lc[["SKU_ID", "Product_Family", "Launch_Date", "EOL_Date", "Replaces_SKU", "Lifecycle_Status"]]
        .sort_values("Launch_Date"), height=min(18 * len(tl) + 90, 900)) +
        note("New launches are forecast from the predecessor's level times the ramp-up curve seen on past replacements. "
             "Predecessors run down after the launch and are 0 after EOL."), cls="c21"))
    if FC is not None:
        pairs = lc[lc.Replaces_SKU.notna() & (lc.Launch_Date >= "2026-11")]
        charts = []
        for _, r in pairs.iterrows():
            hn = H[H.SKU_ID == r.Replaces_SKU].groupby("Date")["Demand"].sum()
            fo = FC[FC.SKU_ID == r.Replaces_SKU].groupby("Date")["p50"].sum()
            fn = FC[FC.SKU_ID == r.SKU_ID].groupby("Date")["p50"].sum()
            eol = SKU.set_index("SKU_ID").loc[r.Replaces_SKU, "EOL_Date"]
            tr = [line(to_dt(hn.index).values, hn.values, f"{r.Replaces_SKU} history", INK),
                  line(to_dt(fo.index).values, fo.values, f"{r.Replaces_SKU} forecast (EOL {eol})", BAD, 2, dash="dash"),
                  line(to_dt(fn.index).values, fn.values, f"{r.SKU_ID} forecast (launch {r.Launch_Date})", GOOD, 2.4)]
            charts.append(chart(tr, layout(time=True, xaxis=dict(range=["2024-01-01", "2028-06-01"]),
                                           yaxis=dict(rangemode="tozero"), shapes=fc_marker(False)[0], margin=dict(t=54)),
                                h=280, title=f"{r.Replaces_SKU} → {r.SKU_ID}", sub=esc(r.SKU_Description)))
        for i in range(0, len(charts), 2):
            P.append(row(*charts[i:i + 2]))
    return "".join(P)


# ================================================================ 10. Stockouts & lost sales
def v_stockouts(c):
    so = D["so"]
    if so is None:
        return info("Stockout file not found. Run the pipeline.")
    so = c.apply(so.merge(H[["Date", "SKU_ID", "Region", "Product_Family", "Sales_Channel", "Customer_Name"]],
                          on=["Date", "SKU_ID", "Region"], how="left"))
    if not len(so):
        return info("No stockouts for this selection.")
    fr = so.Shipped_Units.sum() / max(so.Requested_Units.sum(), 1)
    P = [kpis([kpi("Stockout months", f"{len(so):,}", "SKU-region months short of stock"),
               kpi("Requested units", fmt_k(so.Requested_Units.sum()), "in those months"),
               kpi("Lost units", fmt_k(so.Lost_Units.sum()), f"{so.Lost_Units.sum() / max(so.Requested_Units.sum(), 1):.1%} of requested",
                   tone=BAD),
               kpi("Back-ordered units", fmt_k(so.Backordered_Units.sum()), "shipped later", tone=SERIOUS),
               kpi("Fill rate", f"{fr:.1%}", "shipped ÷ requested in stockout months")])]
    g = so.groupby(["Date", "Reason"])["Lost_Units"].sum().unstack().fillna(0)
    g = g[g.sum().sort_values(ascending=False).index]
    g.index = to_dt(g.index).values
    tr = [dict(type="bar", x=g.index, y=g[r], name=r, marker=dict(color=SERIES[i % 8]),
               hovertemplate=f"{r}: %{{y:,.0f}}<extra></extra>") for i, r in enumerate(g.columns)]
    P.append(chart(tr, layout(time=True, barmode="stack", yaxis=dict(tickformat="~s", title=dict(text="lost units")),
                              bargap=0.12), h=330, title="Lost units by month and reason"))
    g2 = c.h.groupby("Date")[["Units_Sold", "Demand"]].sum()
    g2.index = to_dt(g2.index).values
    tr = [line(g2.index, g2["Units_Sold"], "Shipped", MUTED, 1.3),
          dict(line(g2.index, g2["Demand"], "Unconstrained demand", INK, 1.8), fill="tonexty",
               fillcolor="rgba(220,60,61,0.28)"),
          ]
    gap_note = "The red area between the lines is demand that could not be shipped, recovered in cleaning."
    t = (so.groupby("Reason")[["Requested_Units", "Shipped_Units", "Lost_Units", "Backordered_Units"]].sum()
         .assign(fill_rate=lambda x: x.Shipped_Units / x.Requested_Units).sort_values("fill_rate", ascending=False))
    frc = chart([hbar(list(t.index), t["fill_rate"] * 100, [GOOD if v >= 0.85 else BAD for v in t["fill_rate"]],
                      text=[f"{v:.1%}" for v in t["fill_rate"]], hover="<b>%{y}</b><br>fill rate %{x:.1f}%<extra></extra>")],
                layout(legend=False, xaxis=dict(ticksuffix="%", range=[0, 112]), yaxis=dict(showgrid=False, showline=False,
                                                                                           autorange="reversed")),
                h=36 * len(t) + 60, title="Fill rate by reason", sub="Green at or above 85%, red below")
    P.append(row(chart(tr, layout(time=True, yaxis=dict(rangemode="tozero", tickformat="~s")), h=320,
                       title="Shipped vs unconstrained demand", sub=gap_note), frc, cls="c21"))
    P.append(table(t.reset_index(), {"fill_rate": "{:.1%}", "Requested_Units": "{:,.0f}", "Shipped_Units": "{:,.0f}",
                                     "Lost_Units": "{:,.0f}", "Backordered_Units": "{:,.0f}"}))
    return "".join(P)


# ================================================================ 11. Early warning
LEVELS = ["Critical", "Serious", "Warning", "OK"]
ICONS = {"Critical": "⛔", "Serious": "▲", "Warning": "●", "OK": "✓"}
LCOL = {"Critical": BAD, "Serious": SERIOUS, "Warning": WARN, "OK": GOOD}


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
    bias_al = ex.tracking_signal.abs() > TS_ALARM
    move = ex.change.abs() > 0.4
    risk = ex.risk.fillna("").str.len() > 0
    wide = ex.band > 1.2
    ex["level"] = np.select([big & (bias_al | move | risk), bias_al | (risk & move), move | risk | wide],
                            LEVELS[:3], "OK")
    why = []
    for r in ex.itertuples():
        w = []
        if pd.notna(r.tracking_signal) and abs(r.tracking_signal) > TS_ALARM:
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
    ex = alerts(c)
    if ex is None:
        return info("Forecast not found. Run the pipeline.")
    tot = max(ex.next_12m.sum(), 1)
    P = [kpis([kpi(f"{ICONS[lv]} {lv}", f"{(ex.level == lv).sum():,} series",
                   f"{ex.loc[ex.level == lv, 'next_12m'].sum() / tot:.0%} of next-12-month volume", LCOL[lv])
               for lv in LEVELS])]
    tr = []
    for lv in LEVELS[::-1]:
        m = ex[ex.level == lv]
        if not len(m):
            continue
        tr.append(dict(type="scattergl", mode="markers", x=m["volume"].clip(lower=1), y=(m["change"] * 100).clip(-150, 150),
                       name=f"{ICONS[lv]} {lv}",
                       marker=dict(color=LCOL[lv], size=7 if lv == "OK" else 9, opacity=0.45 if lv == "OK" else 0.9,
                                   line=dict(color="#fff", width=1)),
                       customdata=np.c_[m["SKU_ID"], m["Region"], m["why"].str.slice(0, 140)],
                       hovertemplate="<b>%{customdata[0]}</b> %{customdata[1]}<br>volume %{x:,.0f}, change %{y:+.0f}%<br>"
                                     "%{customdata[2]}<extra></extra>"))
    shapes = [dict(type="line", x0=0, x1=1, xref="paper", y0=v, y1=v, line=dict(color=INK2, width=1, dash="dot"))
              for v in (-40, 40)] + [dict(type="line", x0=0, x1=1, xref="paper", y0=0, y1=0, line=dict(color=AXIS, width=1))]
    scat = chart(tr, layout(xaxis=dict(type="log", title=dict(text="units, larger of last or next 12 months (log)")),
                            yaxis=dict(ticksuffix="%", title=dict(text="next 12 vs last 12"), range=[-160, 160]),
                            shapes=shapes), h=420, title="Every series: size against expected change",
                 sub="Dotted lines mark a ±40% move. Hover a point for the reasons. Click a level in the legend to hide it.")
    ts = ex.tracking_signal.dropna().clip(-8, 8)
    hist = ""
    if len(ts):
        bins = dict(start=-8, end=8, size=0.25)
        hist = chart([dict(type="histogram", x=ts[ts.abs() <= TS_ALARM], xbins=bins, name="within ±3", marker=dict(color="#c4c4c4"),
                           hovertemplate="%{y} series<extra>within ±3</extra>"),
                      dict(type="histogram", x=ts[ts.abs() > TS_ALARM], xbins=bins, name="|TS| > 3, bias alarm",
                           marker=dict(color=BAD), hovertemplate="%{y} series<extra>bias alarm</extra>")],
                     layout(barmode="overlay", bargap=0.05,
                            xaxis=dict(title=dict(text="tracking signal (− under, + over)")),
                            yaxis=dict(title=dict(text="series")),
                            shapes=[dict(type="line", x0=v, x1=v, y0=0, y1=1, yref="paper",
                                         line=dict(color=INK2, width=1, dash="dash")) for v in (-TS_ALARM, TS_ALARM)]),
                     h=420, title="Bias alarm: tracking signal per series",
                     sub="Cumulative error ÷ (1.25 × MAE × √months) on the 19-month holdout")
    P.append(row(scat, hist))
    P.append("<h2>Review list</h2>")
    P.append("<ul class='note'>"
             "<li><b>Bias alarm.</b> |tracking signal| above 3: the model ran persistently high or low for that series (signal scaled for the 19 backtest months, so about 0.3% of series would cross it by chance).</li>"
             "<li><b>Model risk.</b> Short history, dormant series, inputs outside the training range, or a raw model value "
             "above 2× the 24-month peak.</li>"
             "<li><b>Big move.</b> The next 12 months differ from the last 12 by more than 40%.</li>"
             "<li><b>Wide range.</b> P90 − P10 is more than 1.2× P50.</li></ul>")
    P.append(note("<b>Critical</b>: a top-20% volume series with a bias alarm, model risk or a big move. "
                  "<b>Serious</b>: a bias alarm, or model risk together with a big move. <b>Warning</b>: any other sign."))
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
    P.append("<h2>Filtered by the current selection</h2>")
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
TS_ALARM = 3.0
app = Flask(__name__)


@lru_cache(maxsize=1)
def plotly_js():
    from plotly.offline import get_plotlyjs
    return get_plotlyjs()


def page(c, body):
    sku_opts = SKU_BY_FAM.get(c.sel["fam"], OPTS["sku"]) if c.sel["fam"] else OPTS["sku"]
    filters = "".join(select(k, sku_opts if k == "sku" else OPTS[k], c.sel[k], FLABEL[k]) for k in FKEYS)
    clear = f'<a class="btn" href="/?tab={c.tab}">Clear filters</a>' if c.filt else ""
    active = ", ".join(f"{FLABEL[k]} {esc(v)}" for k, v in c.sel.items() if v)
    scope = f"Showing {active}" if active else "Showing every family, SKU, region, channel and customer"
    nav = "".join(f'<a href="{esc(c.url(tab=k))}" class="{"on" if k == c.tab else ""}">{esc(t)}</a>' for k, t, _ in TABS)
    warn = info("Forecast outputs not found. Run `python run_pipeline.py` first; the history views still work.") \
        if FC is None else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Celeris Control Tower</title>
<style>{CSS}</style><script src="/static/plotly.js"></script><script>{JS_HEAD}</script></head><body><div class="wrap">
<header class="top"><div><p class="brand">Celeris Automobili</p><h1>Demand control tower</h1></div>
<div class="period"><div>History<b>Jan 2019 – Oct 2026</b></div><div class="f">Forecast<b>Nov 2026 – May 2028</b></div></div></header>
<form class="filters" method="get"><input type="hidden" name="tab" value="{esc(c.tab)}">{filters}{clear}</form>
<nav>{nav}</nav>{warn}
<p class="scope">{scope}</p>
<h2>{esc(VIEWS[c.tab][0])}</h2>
{body}
<footer>Unconstrained demand is shipments corrected for stockouts and back-orders. The forecast is the P50 of a six-model
LightGBM blend with out-of-distribution guardrails; the shaded band is P10 to P90. Filters apply to every view.
Green and red mark good and bad moves and always come with an arrow, a sign or a label.</footer>
</div></body></html>"""


@app.route("/")
def index():
    c = Ctx(request.args)
    if c.tab not in VIEWS:
        c.tab = "overview"
    try:
        body = VIEWS[c.tab][1](c)
    except Exception as e:  # show the problem in the page instead of a blank error
        traceback.print_exc()
        body = info(f"This view could not be drawn: {type(e).__name__}: {e}", err=True)
    return page(c, body)


@app.route("/static/plotly.js")
def static_plotly():
    return Response(plotly_js(), mimetype="application/javascript", headers={"Cache-Control": "public, max-age=86400"})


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
