"""Post-model macro adjustment along the organiser's macro path (TUNE origins only).

The trees could not use 16 raw path columns (too few training origins - they overfit them).
Here the path enters with a handful of coefficients instead:

    p' = p * clip(1 + sum_k b_k * z_k, 0.5, 1.5),   z_k = yoy_k(tau - L_k) - yoy_k(T)

z_k is how much indicator k's year-on-year change moves between the origin and the target month
minus its lead L_k (PMI leads demand by ~1-2 months, new vehicle orders / auto production by ~3-4).
Coefficients are fitted on one TUNE origin and scored on the other, both ways; a variant passes only
if it beats the unadjusted forecast in BOTH directions by >= MIN_GAIN.

    python -m celeris.macro_adjust <tag>      # reads outputs/cache/lab_<tag>_<origin>.parquet
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .config import OUT
from .features import MACRO_COLS, Panel
from .lab import MIN_GAIN, TUNES, log
from .models import assert_selection, wape

IND = {"ism": "ISM_Manufacturing_PMI", "new": "New_Vehicle_Orders_Index", "auto": "Auto_Production_YoY_Pct",
       "util": "Industrial_Util_Rate_Pct", "ev": "EV_Adoption_Index"}
VARIANTS = {
    "ism2": [("ism", 2)],
    "ism1": [("ism", 1)],
    "ism2+new4": [("ism", 2), ("new", 4)],
    "ism2+new4+auto3": [("ism", 2), ("new", 4), ("auto", 3)],
    "ism2+util2": [("ism", 2), ("util", 2)],
    "ism2_fam": "per_family",
    "util0": [("util", 0)], "util1": [("util", 1)], "util2": [("util", 2)], "util3": [("util", 3)],
    "util4": [("util", 4)], "util6": [("util", 6)],
}


def signals(P, df, terms):
    M = P.mac
    T, tau = df["T"].values.astype(int), df["tau"].values.astype(int)
    Z = []
    for k, L in terms:
        j = MACRO_COLS.index(IND[k])
        yoy = lambda t: M[t, j] - M[np.maximum(t - 12, 0), j]
        Z.append(yoy(tau - L) - yoy(T))
    return np.vstack(Z).T


def apply(p, Z, b, fam=None):
    if fam is not None:   # per-family single coefficient on Z[:, 0]
        mult = 1 + b[fam] * Z[:, 0]
    else:
        mult = 1 + Z @ b
    return p * np.clip(mult, 0.5, 1.5)


def fit(df, Z, per_family=False):
    assert_selection(df["tau"].values, "macro_adjust")
    y, p = df["d"].values, df["p"].values
    if per_family:
        fam = df["family"].astype("category").cat.codes.values
        nf = fam.max() + 1
        obj = lambda b: wape(y, apply(p, Z, b, fam))
        r = minimize(obj, np.zeros(nf), method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-5, fatol=1e-8))
        return dict(zip(df["family"].astype("category").cat.categories, r.x))
    obj = lambda b: wape(y, apply(p, Z, b))
    r = minimize(obj, np.zeros(Z.shape[1]), method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-5, fatol=1e-8))
    return r.x


def run(tag="mom"):
    P = Panel()
    d = {o: pd.read_parquet(OUT / "cache" / f"lab_{tag}_{o}.parquet") for o in TUNES}
    log(f"\n=== macro_adjust on '{tag}' predictions (fit one TUNE origin, score the other) ===")
    base = {o: wape(d[o]["d"], d[o]["p"]) for o in TUNES}
    log(f"  unadjusted  09 {base[TUNES[0]]:.4f}  03 {base[TUNES[1]]:.4f}")
    res = {}
    for name, terms in VARIANTS.items():
        pf = terms == "per_family"
        terms = [("ism", 2)] if pf else terms
        sc = {}
        for src, dst in ((TUNES[0], TUNES[1]), (TUNES[1], TUNES[0])):
            Zs, Zd = signals(P, d[src], terms), signals(P, d[dst], terms)
            b = fit(d[src], Zs, pf)
            if pf:
                fam = d[dst]["family"].map(b).fillna(0).values
                pr = d[dst]["p"].values * np.clip(1 + fam * Zd[:, 0], 0.5, 1.5)
            else:
                pr = apply(d[dst]["p"].values, Zd, b)
            sc[dst] = wape(d[dst]["d"], pr)
            coef = {k: round(float(v), 4) for k, v in b.items()} if pf else np.round(b, 4).tolist()
            log(f"  {name:16s} fit {src} -> score {dst}: {sc[dst]:.4f} (base {base[dst]:.4f})  b={coef}")
        ok = all(base[o] - sc[o] >= MIN_GAIN for o in TUNES)
        res[name] = dict(score=[sc[o] for o in TUNES], ok=ok)
        log(f"  -> {name}: {'PASS' if ok else 'fail'}")
    json.dump(dict(base=[base[o] for o in TUNES], results=res), open(OUT / "experiments" / "macro_adjust.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "mom")
