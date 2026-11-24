"""Step 4 - LightGBM ensemble, baselines, backtest and blending.

Six LightGBM members differ in loss and target transform. All predict the scaled
target y/s; members trained on y/s use sample weight s, so their loss is the
absolute (or squared) error in units - the quantity WAPE sums.
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .config import CACHE, SEED
from .features import CAT_COLS, MIDX, MONTHS, Panel, build, feature_list


def wape(y, p):
    y = np.asarray(y, float)
    return float(np.abs(y - p).sum() / max(y.sum(), 1e-9))


def bias(y, p):
    y = np.asarray(y, float)
    return float((np.asarray(p) - y).sum() / max(y.sum(), 1e-9))


BASE = dict(learning_rate=0.03, num_leaves=127, min_data_in_leaf=200, feature_fraction=0.7,
            bagging_fraction=0.7, bagging_freq=1, lambda_l2=1.0, max_bin=255,
            verbose=-1, num_threads=8, seed=SEED, cat_smooth=20, max_cat_to_onehot=8)

# name -> (params, target transform, n_rounds)
MEMBERS = {
    "l1": (dict(objective="l1"), "ratio", 1400),
    "l2": (dict(objective="l2"), "ratio", 900),
    "huber": (dict(objective="huber", alpha=0.9), "ratio", 1100),
    "tweedie": (dict(objective="tweedie", tweedie_variance_power=1.3), "raw", 1100),
    "l1_deep": (dict(objective="l1", num_leaves=255, min_data_in_leaf=100, feature_fraction=0.5,
                     learning_rate=0.02), "ratio", 1800),
    "fair": (dict(objective="fair", fair_c=0.5), "ratio", 1100),
}
QUANTILES = {"p10": 0.1, "p90": 0.9}


def _prep(X, feats, kind):
    if kind == "raw":
        y = X["y"].values
        w = None
    else:
        y = (X["y"] / X["s"]).values
        w = X["s"].values
    return y, w


SELECT_LAST = "2025-03"   # last target month any selection step may see (the 19m holdout starts after it)


def selection_rows(df):
    """Rows a selection step may score: target month <= SELECT_LAST. TUNE 2023-09 reaches
    2025-04 at h=19, the first holdout month - those rows are never used to choose anything."""
    return df[df["tau"] <= MIDX[SELECT_LAST]].reset_index(drop=True)


class HoldoutLeak(AssertionError):
    """A fitting step was handed a target month after SELECT_LAST."""


def assert_selection(tau, what):
    """Runtime guard for every step that CHOOSES something (blend weights, guard strengths,
    ranges, research verdicts): it must be handed the target month of each row it fits on,
    and none may be after SELECT_LAST. Raises instead of silently fitting on the holdout."""
    t = np.asarray(tau, dtype=float)
    if t.size == 0 or not np.isfinite(t).all():
        raise HoldoutLeak(f"{what}: no / missing target months to check")
    if t.max() > MIDX[SELECT_LAST]:
        raise HoldoutLeak(f"{what}: fitted on target month {MONTHS[int(t.max())]}, "
                          f"after SELECT_LAST {SELECT_LAST} (holdout)")


def decay_weights(X, w, hl):
    """Recency weighting: a target month `age` months before the newest one counts 0.5**(age/hl)."""
    if not hl:
        return w
    age = X["tau"].max() - X["tau"].values
    return (1.0 if w is None else w) * 0.5 ** (age / hl)


def fit_member(name, X, feats, params_override=None, rounds=None):
    params, kind, n = MEMBERS[name]
    p = {**BASE, **params, **(params_override or {})}
    y, w = _prep(X, feats, kind)
    w = decay_weights(X, w, p.pop("decay_hl", None))
    ds = lgb.Dataset(X[feats], y, weight=w, categorical_feature=[c for c in CAT_COLS if c in feats],
                     free_raw_data=False)
    if kind == "raw":  # tweedie on raw units: give it the scale as a feature (already log_s)
        pass
    m = lgb.train(p, ds, num_boost_round=rounds or n)
    return m


def fit_hier_l2(X, feats, params, rounds, lam, keys=("family", "region", "T", "tau")):
    """Squared loss on the ratio target plus a penalty on the family x region total of each
    (origin, target month): the error of the group aggregate is pushed back to its members
    (sparse hierarchical loss, Sprangers et al. 2023, bol.com).
      L = sum_i s_i e_i^2 + lam * sum_g (sum_{i in g} s_i e_i)^2 / S_g,   e_i = p_i - y_i/s_i
    grad_i = s_i (e_i + lam * ebar_g),  hess_i = s_i (1 + lam * s_i / S_g)
    Returns (booster, init) - add `init` to booster.predict()."""
    y, w = _prep(X, feats, "ratio")
    g = X.groupby(list(keys), sort=False).ngroup().values
    S = np.bincount(g, w)
    init = float(np.sum(w * y) / np.sum(w))

    def obj(pred, ds):
        e = pred - y
        eg = np.bincount(g, w * e) / S
        return w * (e + lam * eg[g]), w * (1 + lam * w / S[g])

    p = {**BASE, **{k: v for k, v in params.items() if k not in ("objective", "decay_hl")}, "objective": obj}
    ds = lgb.Dataset(X[feats], y, init_score=np.full(len(y), init),
                     categorical_feature=[c for c in CAT_COLS if c in feats])
    return lgb.train(p, ds, num_boost_round=rounds), init


def member_params(best, name, var):
    """Frozen params of one member: tuned values, LR 0.03, and the recency half-life if adopted."""
    p = {**best[name], "learning_rate": 0.03}
    hl = var.get("decay_hl")
    hl = hl.get(name) if isinstance(hl, dict) else hl   # per-member half-life, e.g. {"l1": 24}
    if hl:
        p["decay_hl"] = hl
    return p


def predict_member(name, m, X, feats):
    kind = MEMBERS[name][1]
    p = m.predict(X[feats], num_threads=8)
    return np.clip(p if kind == "raw" else p * X["s"].values, 0, None)


def fit_predict(name, X, V, feats, params_override=None, rounds=None, seeds=(SEED,)):
    """Train one member once per seed and average its predictions on V."""
    out = 0.0
    for sd in seeds:
        m = fit_member(name, X, feats, {**(params_override or {}), "seed": int(sd)}, rounds)
        out = out + predict_member(name, m, V, feats)
    return out / len(seeds)


def fit_quantile(q, X, feats, rounds=900):
    p = {**BASE, "objective": "quantile", "alpha": q}
    y, w = _prep(X, feats, "ratio")
    ds = lgb.Dataset(X[feats], y, weight=w, categorical_feature=[c for c in CAT_COLS if c in feats])
    return lgb.train(p, ds, num_boost_round=rounds)


def baselines(P: Panel, V: pd.DataFrame):
    """Seasonal naive and 12-month moving average, aligned to rows of V."""
    T = V["T"].values
    tau = V["tau"].values
    r = V["row"].values
    k = np.ceil((tau - T) / 12).astype(int) * 12
    sn = P.Y[r, tau - k]
    ma = V["s"].values.copy()
    sn = np.where(np.isnan(sn), ma, sn)
    return dict(seasonal_naive=sn, ma12=ma)


def _croston_tsb(Y, T, alpha=0.1, beta=0.1):
    """Intermittent-demand forecasts made at origin T from months 0..T only (own code, from the
    published formulas). Croston (1972) smooths non-zero sizes z and intervals p apart, forecast
    z / p; Syntetos & Boylan (2005) multiply by (1 - alpha/2) to remove its upward bias (SBA);
    Teunter, Syntetos & Babai (2011) smooth the probability of a non-zero month every month
    instead of the interval (TSB), so the forecast decays when a series stops selling.
    Y: (series, months), NaN before launch. Returns (sba, tsb), flat over the horizon."""
    n = Y.shape[0]
    z, p, pr = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    q = np.zeros(n)                       # months since the last non-zero
    for t in range(T + 1):
        y = Y[:, t]
        live = ~np.isnan(y)
        q[live] += 1
        nz = live & (y > 0)
        first = nz & np.isnan(z)
        upd = nz & ~first
        z[first], p[first] = y[first], q[first]
        z[upd] += alpha * (y[upd] - z[upd])
        p[upd] += alpha * (q[upd] - p[upd])
        q[nz] = 0
        pr[live & np.isnan(pr)] = 0.0
        pr[live] += beta * (nz[live].astype(float) - pr[live])
    sba = np.where(np.isnan(z), 0.0, (1 - alpha / 2) * z / np.maximum(p, 1))
    tsb = np.where(np.isnan(z), 0.0, np.nan_to_num(pr) * z)
    return sba, tsb


def intermittent_baselines(P: Panel, V: pd.DataFrame):
    """Croston-SBA and TSB, aligned to rows of V (columns row, T). Reported baselines only."""
    r, T = V["row"].values.astype(int), V["T"].values.astype(int)
    sba, tsb = np.zeros(len(V)), np.zeros(len(V))
    for t0 in np.unique(T):
        m = T == t0
        a, b = _croston_tsb(P.Y, int(t0))
        sba[m], tsb[m] = a[r[m]], b[r[m]]
    return dict(croston_sba=sba, tsb=tsb)


def train_origins(cutoff, start="2020-01", stride=1):
    return list(range(MIDX[start], cutoff, stride))


def blend_weights(preds: dict, y, tau):
    """Non-negative Nelder-Mead weights on WAPE. `tau` (target month per row) is required
    so the holdout guard can run."""
    assert_selection(tau, "blend_weights")
    names = list(preds)
    M = np.vstack([preds[k] for k in names]).T

    def obj(w):
        w = np.abs(w)
        return np.abs(y - M @ w).sum() / y.sum()

    w0 = np.ones(len(names)) / len(names)
    r = minimize(obj, w0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-4, fatol=1e-7))
    w = np.abs(r.x)
    return dict(zip(names, w.tolist())), float(r.fun)


H_EDGES = [3.5, 6.5, 12.5]   # horizon bands 1-3, 4-6, 7-12, 13-19


def hband(h):
    return np.digitize(np.asarray(h, float), H_EDGES)


def apply_blend(preds, h, rw):
    """Blend member predictions with the frozen scheme in rounds_weights.json:
    one weight set, or (blend_scheme == 'per_h') one weight set per horizon band."""
    if rw.get("blend_scheme") == "per_h":
        b = hband(h)
        out = np.zeros(len(b))
        for k, w in rw["weights_h"].items():
            m = b == int(k)
            out[m] = sum(w[n] * np.asarray(preds[n], float)[m] for n in w)
        return out
    w = rw["weights"]
    return sum(w[n] * np.asarray(preds[n], float) for n in w)


def run_backtest(P, origin, members, feats_drop=(), stride=1, start="2020-01", log=print,
                 overrides=None, rounds=None, cache_key=None):
    """Train on targets <= origin, forecast h=1..19 from origin. Returns frame with member preds."""
    T0 = MIDX[origin]
    t = time.time()
    X = build(P, train_origins(T0, start, stride), cutoff=T0)
    V = build(P, [T0], cutoff=None)
    feats = feature_list(X, feats_drop)
    log(f"[{origin}] train rows {len(X):,}  valid rows {len(V):,}  feats {len(feats)}  ({time.time()-t:.0f}s)")
    out = V[["row", "T", "tau", "s", "y", "d", "h", "family", "region", "channel", "customer"]].copy()
    for k, v in baselines(P, V).items():
        out[k] = v
    for name in members:
        t = time.time()
        m = fit_member(name, X, feats, (overrides or {}).get(name), (rounds or {}).get(name))
        out[name] = predict_member(name, m, V, feats)
        log(f"   {name:9s} WAPE {wape(out['d'], out[name]):.4f}  bias {bias(out['d'], out[name]):+.4f}  ({time.time()-t:.0f}s)")
    if cache_key:
        out.to_parquet(CACHE / f"bt_{cache_key}.parquet")
    return out
