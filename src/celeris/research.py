"""Stage r - post-hoc research tests on the two TUNE origins (no LightGBM retrain).

Every test is pre-registered with the same rule as the rest of selection: it is scored by
cross-origin validation (fit on TUNE 2023-09 -> score on TUNE 2023-03, and the reverse), on
selection rows only (target month <= 2025-03), and it passes only if it beats the reference
in BOTH directions by >= MIN_GAIN WAPE. The holdout is never read.

  local7  : a local per-series model added as a 7th blend member, weights re-fitted by
            Nelder-Mead. Evidence that local models help a global model inside a learned
            ensemble on monthly counts: Godahewa et al. 2021, https://arxiv.org/abs/2012.15059
            (Table 5) and https://arxiv.org/abs/2010.08158 (learned weights, not averages).
            Our local model (own design, numpy): 36-month multiplicative seasonal index
            shrunk toward 1 by n/(n+0.25) (n = years seen), simple exponential smoothing of the
            de-seasonalised series with alpha in {0.1,0.2,0.3,0.5} picked per series by
            in-sample one-step absolute error. Uses months <= origin only.
  levelmult: post-hoc multiplier per horizon band x predicted-level quintile = WAPE-optimal
            weighted median of y/p (weights p), shrunk 50% toward 1, clipped to [0.85, 1.15].
            Idea from https://arxiv.org/abs/2208.12264 (bias that differs by volume level).
  robust  : where the 6 members disagree (std/mean above a quantile of the spread), use their
            median or trimmed mean instead of the fitted blend; action + quantile picked on the source
            origin. Trimmed combinations beat the mean when forecasts disperse more:
            Jose & Winkler 2008, https://ideas.repec.org/a/eee/intfor/v24y2008i1p163-169.html
  hurdle7 : the hurdle member from experiments stage e as a 7th blend member (same rule as local7).
  rundown : the predecessor run-down business rule replayed at each TUNE origin (successors
            launching inside the window, factor estimated from data <= origin); kept only if
            it lowers WAPE on the affected rows at both origins.
Reference for the first two = the 6-member fitted blend, fitted on the same source origin.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from .experiments import EXP, log
from .models import MEMBERS, blend_weights, hband, selection_rows, wape

MIN_GAIN = 0.0005
ALPHAS = (0.1, 0.2, 0.3, 0.5)


def local_forecast(Y, T, rows, taus, win=36):
    """Local seasonal-SES forecast for (rows[i], target month taus[i]) from origin T.
    Y: series x month array (NaN = not observed). Only columns <= T are read."""
    lo = max(0, T - win + 1)
    H = Y[:, lo:T + 1]
    moy = (np.arange(lo, T + 1) % 12)
    obs = ~np.isnan(H)
    Hz = np.where(obs, H, 0.0)
    mean = Hz.sum(1) / np.maximum(obs.sum(1), 1)
    idx = np.ones((len(Y), 12))
    for m in range(12):
        c = moy == m
        n = obs[:, c].sum(1)
        sm = Hz[:, c].sum(1) / np.maximum(n, 1)
        raw = np.where((n > 0) & (mean > 0), sm / np.where(mean > 0, mean, 1), 1.0)
        k = n / (n + 0.25)   # 3 years seen -> 92% of the raw index
        idx[:, m] = np.clip(1 + k * (raw - 1), 0.2, 5.0)
    D = H / idx[:, moy]
    best_lvl, best_err = np.zeros(len(Y)), np.full(len(Y), np.inf)
    for a in ALPHAS:
        lvl = np.where(np.isnan(D[:, 0]), mean, D[:, 0])
        err = np.zeros(len(Y))
        for j in range(1, D.shape[1]):
            x = D[:, j]
            ok = ~np.isnan(x)
            err += np.where(ok, np.abs(x - lvl), 0.0)
            lvl = np.where(ok, lvl + a * (x - lvl), lvl)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_lvl = np.where(better, lvl, best_lvl)
    best_lvl = np.nan_to_num(np.clip(best_lvl, 0, None))
    return best_lvl[rows] * idx[rows, np.asarray(taus) % 12]


def _blend(df, names, w):
    return sum(w[n] * df[n].values for n in names)


def level_mult_fit(y, p, h):
    """Multiplier per (horizon band, predicted-level quintile) fitted on (y, p)."""
    edges = np.quantile(p[p > 0], [0.2, 0.4, 0.6, 0.8]) if (p > 0).any() else np.zeros(4)
    b, q = hband(h), np.digitize(p, edges)
    mult = {}
    for kb in np.unique(b):
        for kq in range(5):
            m = (b == kb) & (q == kq) & (p > 0)
            if m.sum() < 50:
                continue
            r, wt = y[m] / p[m], p[m]
            o = np.argsort(r)
            cw = np.cumsum(wt[o])
            med = r[o][np.searchsorted(cw, cw[-1] / 2)]
            mult[(int(kb), kq)] = float(np.clip(1 + 0.5 * (med - 1), 0.85, 1.15))
    return edges, mult


def level_mult_apply(p, h, edges, mult):
    b, q = hband(h), np.digitize(p, edges)
    f = np.array([mult.get((int(x), int(z)), 1.0) for x, z in zip(b, q)])
    return p * f


def robust_combo(df, names, w, act, thr=None):
    """Where the members disagree (relative spread above thr), replace the fitted blend by a
    robust combination: 'median' of the members or 'trim1' (mean without the min and the max).
    Returns (prediction, spread)."""
    M = np.vstack([df[n].values for n in names]).T
    spread = M.std(1) / (M.mean(1) + 1.0)
    if act == "median":
        r = np.median(M, 1)
    else:
        Ms = np.sort(M, 1)
        r = Ms[:, 1:-1].mean(1)
    p = _blend(df, names, w)
    if thr is not None:
        p = np.where(spread > thr, r, p)
    return p, spread


def robust_fit(src, names, w):
    """Pick action and spread quantile on the SOURCE origin only."""
    best = (wape(src["d"], _blend(src, names, w)), None, None)
    _, spread = robust_combo(src, names, w, "median")
    for act in ("median", "trim1"):
        for q in (0.0, 0.5, 0.8, 0.9, 0.95):
            thr = float(np.quantile(spread, q)) if q else -1.0
            e = wape(src["d"], robust_combo(src, names, w, act, thr)[0])
            if e < best[0]:
                best = (e, act, q)
    return best


def rundown_test(t, origin, P, d, sku, names, w):
    """Predecessor run-down rule (forecast.py) replayed on one TUNE origin: successors that
    launch inside the forecast window; the run-down factor is estimated from data <= origin."""
    from .features import MONTHS
    from .forecast import launch_curves
    dT = d[d["Date"] <= origin]
    skT = sku[sku["Launch_Date"] <= origin]
    try:
        _, rundown = launch_curves(dT, skT)
    except ValueError:
        return None
    p = _blend(t, names, w)
    skus = P.keys.SKU_ID.values[t["row"].values]
    dates = np.array([MONTHS[x] for x in t["tau"].values], dtype=object)
    last = MONTHS[int(t["tau"].max())]
    m = np.zeros(len(t), bool)
    for new, r in sku[sku["Replaces_SKU"].notna()].iterrows():
        if not (origin < r["Launch_Date"] <= last):
            continue
        old = r["Replaces_SKU"]
        m |= (skus == old) & (dates >= r["Launch_Date"]) & (dates <= sku.loc[old, "EOL_Date"])
    if not m.any():
        return None
    y = t["d"].values[m]
    return dict(rows=int(m.sum()), rundown=rundown, model=wape(y, p[m]), rule=wape(y, p[m] * rundown))


def run(tests=("levelmult", "local7", "rundown")):
    log("\n=== Stage r: post-hoc research tests (cross-origin, TUNE only) ===")
    t1, t2 = (selection_rows(pd.read_parquet(EXP / f)) for f in ("tune_preds.parquet", "tune2_preds.parquet"))
    names = list(MEMBERS)
    P = None
    if "local7" in tests:
        from .features import MIDX, Panel
        P = Panel()
        for t, o in ((t1, "2023-09"), (t2, "2023-03")):
            assert (t["T"] == MIDX[o]).all()
            t["local"] = local_forecast(P.Y, MIDX[o], t["row"].values, t["tau"].values)
        log(f"  local member alone   09: {wape(t1['d'], t1['local']):.4f}  03: {wape(t2['d'], t2['local']):.4f}")
    if "hurdle7" in tests:   # predictions of the hurdle member written by experiments stage e
        n0 = (len(t1), len(t2))
        t1 = t1.merge(pd.read_parquet(EXP / "hurdle_preds_2023-09.parquet"), on=["row", "tau"], how="inner")
        t2 = t2.merge(pd.read_parquet(EXP / "hurdle_preds_2023-03.parquet"), on=["row", "tau"], how="inner")
        assert (len(t1), len(t2)) == n0, "hurdle predictions do not cover the TUNE rows"
    res = {}
    for src, dst, tag in ((t1, t2, "09->03"), (t2, t1, "03->09")):
        w6 = blend_weights({k: src[k].values for k in names}, src["d"].values, src["tau"].values)[0]
        ref = wape(dst["d"], _blend(dst, names, w6))
        r = {"ref": ref}
        if "levelmult" in tests:
            ps = _blend(src, names, w6)
            edges, mult = level_mult_fit(src["d"].values, ps, src["h"].values)
            r["levelmult"] = wape(dst["d"], level_mult_apply(_blend(dst, names, w6), dst["h"].values, edges, mult))
        if "local7" in tests:
            n7 = names + ["local"]
            w7 = blend_weights({k: src[k].values for k in n7}, src["d"].values, src["tau"].values)[0]
            r["local7"] = wape(dst["d"], _blend(dst, n7, w7))
            r["local7_weight"] = w7["local"]
        if "robust" in tests:   # action + quantile chosen on src; threshold = that quantile of DST's own spread
            _, act, q = robust_fit(src, names, w6)
            if act is None:
                r["robust"] = ref
            else:
                _, sp = robust_combo(dst, names, w6, act)
                thr = float(np.quantile(sp, q)) if q else -1.0
                r["robust"] = wape(dst["d"], robust_combo(dst, names, w6, act, thr)[0])
            r["robust_pick"] = f"{act}@q{q}"
        if "hurdle7" in tests:
            n7 = names + ["hurdle"]
            w7 = blend_weights({k: src[k].values for k in n7}, src["d"].values, src["tau"].values)[0]
            r["hurdle7"] = wape(dst["d"], _blend(dst, n7, w7))
            r["hurdle7_weight"] = w7["hurdle"]
        res[tag] = r
        log(f"  {tag}: " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    verdict = {k: all(res[d]["ref"] - res[d][k] >= MIN_GAIN for d in res) for k in tests if k != "rundown"}
    if "rundown" in tests:   # business rule: kept only if it lowers WAPE on the affected rows at both origins
        from .config import CLEAN
        from .features import Panel
        P = P if "local7" in tests else Panel()
        d = pd.read_parquet(CLEAN / "demand.parquet", columns=["SKU_ID", "Region", "Date", "Demand"])
        d["Date"] = d["Date"].astype(str).str[:7]
        sku = pd.read_parquet(CLEAN / "sku_master_clean.parquet").set_index("SKU_ID")
        for c in ("Launch_Date", "EOL_Date"):
            sku[c] = sku[c].astype(str).str[:7]
        rd = {}
        for t, o in ((t1, "2023-09"), (t2, "2023-03")):
            w = blend_weights({k: t[k].values for k in names}, t["d"].values, t["tau"].values)[0]
            rd[o] = rundown_test(t, o, P, d, sku, names, w)
            log(f"  rundown rule @ {o}: {rd[o]}")
        res["rundown"] = rd
        verdict["rundown"] = bool(all(r is not None for r in rd.values())
                                  and all(r["model"] - r["rule"] >= MIN_GAIN for r in rd.values()))
    for k, v in verdict.items():
        log(f"  -> {k}: {'PASS' if v else 'fail'} (needs >= {MIN_GAIN} in both directions)")
    json.dump({"results": res, "pass": verdict, "min_gain": MIN_GAIN}, open(EXP / "research.json", "w"), indent=1)
    return verdict


if __name__ == "__main__":
    run(tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("levelmult", "local7", "rundown"))
