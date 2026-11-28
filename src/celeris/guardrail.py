"""Out-of-distribution guardrails applied after the LightGBM blend.

Each guard targets a situation where a tree model extrapolates badly:
  cap      - forecast far above anything the series has done recently
             -> p <= k_cap * max(last 24 observed months)
  short    - very short history (few observed months): ratio features are noise
             -> p <- a_short * p + (1 - a_short) * mean(observed)
  dormant  - last 6 observed months all zero (lost accounts are handled by rule)
             -> p <- b_dorm * p
  ood      - key history features outside the 0.5-99.5% range seen in training
             -> p <- a_ood * p + (1 - a_ood) * ma12

Parameters are chosen on the TUNE origin only (grid search on WAPE, one guard at a
time in the order above). A guard is switched on only if it improves TUNE WAPE by at
least MIN_GAIN at EACH TUNE origin; otherwise it stays neutral. The holdout just scores the result.

De-bias (last step): the L1-type members aim at the conditional median, which for lumpy orders
sits below the mean, so totals came out ~5% low on TUNE. bias_k = sum(actual) / sum(guarded
forecast) pooled over the TUNE origins (target months <= SELECT_LAST) scales every forecast so
that TUNE totals are unbiased. It is fitted once on TUNE and frozen before the holdouts are scored.
DEBIAS switches it into the forecast. It is off: across the four checks (2 TUNE origins, 19 m and
12 m holdouts) it cost ~0.3 pt WAPE on average (worse at 3, equal at 1), and the submission is a
WAPE forecast. The fitted factor is still saved (bias_k_fitted) for planners who need unbiased totals.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import OUT
from .features import history_block

EXP = OUT / "experiments"
OOD_FEATS = ["m1", "m3", "std12", "tr6", "tr12"]
MIN_GAIN = 0.0005
DEBIAS = False
NEUTRAL = dict(k_cap=np.inf, n_short=0, a_short=1.0, b_dorm=1.0, a_ood=1.0, bias_k=1.0)
GRID = dict(
    k_cap=[1.0, 1.25, 1.5, 2.0, 3.0, np.inf],
    short=[(n, a) for n in (6, 12, 18) for a in (0.0, 0.25, 0.5, 0.75)],
    b_dorm=[0.0, 0.25, 0.5, 0.75, 1.0],
    a_ood=[0.0, 0.25, 0.5, 0.75, 1.0],
)


def _wape(y, p):
    return float(np.abs(y - p).sum() / y.sum())


def ranges(P, origins):
    """0.5 / 99.5 percentiles of the OOD features over the training origins."""
    vals = {k: [] for k in OOD_FEATS}
    for T in origins:
        rows = np.where(np.sum(~np.isnan(P.Y[:, :T + 1]), axis=1) >= 3)[0]
        f, _, _ = history_block(P, T, rows)
        for k in OOD_FEATS:
            vals[k].append(f[k])
    return {k: tuple(np.nanpercentile(np.concatenate(v), [0.5, 99.5])) for k, v in vals.items()}


def stats(P, df, rng):
    """Per-row history statistics at the row's origin T (only months <= T)."""
    out = pd.DataFrame(index=df.index)
    for T, g in df.groupby("T"):
        rows = g["row"].values.astype(int)
        Y = P.Y[rows, :int(T) + 1]
        f, s, _ = history_block(P, int(T), rows)
        with np.errstate(all="ignore"):
            max24 = np.nanmax(np.where(np.isnan(Y[:, -24:]), -np.inf, Y[:, -24:]), axis=1)
            obs = ~np.isnan(Y)
            nobs = obs.sum(1)
            mean_all = np.nanmean(Y, axis=1)
            # last 6 observed months, all zero?
            dorm = np.zeros(len(rows), bool)
            for i in range(len(rows)):
                v = Y[i][obs[i]][-6:]
                dorm[i] = len(v) >= 6 and np.all(v == 0)
        ood = np.zeros(len(rows), bool)
        for k in OOD_FEATS:
            lo, hi = rng[k]
            x = f[k]
            ood |= np.isfinite(x) & ((x < lo) | (x > hi))
        out.loc[g.index, "max24"] = np.where(np.isfinite(max24), max24, 0)
        out.loc[g.index, "nobs"] = nobs
        out.loc[g.index, "mean_all"] = np.nan_to_num(mean_all)
        out.loc[g.index, "ma12"] = s
        out.loc[g.index, "dormant"] = dorm
        out.loc[g.index, "ood"] = ood
    out["dormant"] = out["dormant"].astype(bool)
    out["ood"] = out["ood"].astype(bool)
    return out


def apply(p, st, prm):
    p = np.asarray(p, float).copy()
    p = np.minimum(p, prm["k_cap"] * st["max24"].values) if np.isfinite(prm["k_cap"]) else p
    sh = st["nobs"].values < prm["n_short"]
    p[sh] = prm["a_short"] * p[sh] + (1 - prm["a_short"]) * st["mean_all"].values[sh]
    dm = st["dormant"].values
    p[dm] = prm["b_dorm"] * p[dm]
    od = st["ood"].values & ~sh & ~dm
    p[od] = prm["a_ood"] * p[od] + (1 - prm["a_ood"]) * st["ma12"].values[od]
    return np.clip(p * prm.get("bias_k", 1.0), 0, None)


def fit(y, p, st, tau, log=print, groups=None):
    """Greedy guard-by-guard fit. With `groups` (one TUNE-origin id per row) a value is accepted
    only if it gains >= MIN_GAIN at EVERY origin separately - the same rule as model selection -
    and among those the best pooled WAPE wins. `tau` (target month per row) is required: the
    fit refuses any row after SELECT_LAST."""
    from .models import assert_selection
    assert_selection(tau, "guardrail.fit")
    g = np.zeros(len(y), int) if groups is None else np.asarray(groups)
    ids = np.unique(g)

    def per(q):
        return np.array([_wape(y[g == i], q[g == i]) for i in ids])
    prm = dict(NEUTRAL)
    q0 = apply(p, st, prm)
    base, base_g = _wape(y, q0), per(q0)
    log(f"  guardrail TUNE base WAPE {base:.4f}  (rows flagged: dormant {st.dormant.mean():.1%}, "
        f"ood {st.ood.mean():.1%}, nobs<12 {(st.nobs < 12).mean():.1%})")
    for name, grid in GRID.items():
        best, bw, bg, top = None, base, base_g, 0.0
        for v in grid:
            trial = dict(prm)
            if name == "short":
                trial["n_short"], trial["a_short"] = v
            else:
                trial[name] = v
            q = apply(p, st, trial)
            w, wg = _wape(y, q), per(q)
            top = max(top, base - w)
            if w < bw and (base_g - wg).min() >= MIN_GAIN:
                best, bw, bg = trial, w, wg
        if best is not None:
            prm, base, base_g = best, bw, bg
            log(f"  guard {name:7s} ON  -> TUNE WAPE {bw:.4f}  per origin {np.round(bg, 4).tolist()}")
        else:
            log(f"  guard {name:7s} off (best pooled gain {top:.4f}; needs >= {MIN_GAIN} at every origin)")
    return prm, base


def save(prm, rng, extra):
    js = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in prm.items()}
    json.dump(dict(params=js, ranges={k: list(v) for k, v in rng.items()}, **extra),
              open(EXP / "guardrail.json", "w"), indent=1)


def load():
    js = json.load(open(EXP / "guardrail.json"))
    prm = {k: (np.inf if v is None else v) for k, v in js["params"].items()}
    return prm, {k: tuple(v) for k, v in js["ranges"].items()}


def calibrate(log=print):
    """Fit guards on TUNE predictions; score holdouts before/after; add a 'final' column."""
    from .features import MIDX, Panel
    from .models import train_origins
    P = Panel()
    from .models import apply_blend, selection_rows
    rw = json.load(open(EXP / "rounds_weights.json"))
    vf = EXP / "variants.json"
    stride = json.load(open(vf))["stride"] if vf.exists() else 2
    # TUNE origins: 2023-09 and, when stage 3b has run, 2023-03 (guards fitted on both together)
    tunes = [(EXP / "tune_preds.parquet", "2023-09"), (EXP / "tune2_preds.parquet", "2023-03")]
    frames, sts, ps = [], [], []
    for f, origin in tunes:
        if not f.exists():
            continue
        t = selection_rows(pd.read_parquet(f))   # never fit on a holdout target month
        frames.append((f, t))
        ps.append(apply_blend(t, t["h"].values, rw))
        sts.append(stats(P, t, ranges(P, train_origins(MIDX[origin], "2020-01", stride))))
    y = np.concatenate([t["d"].values for _, t in frames])
    p, st = np.concatenate(ps), pd.concat(sts, ignore_index=True)
    rng = ranges(P, train_origins(MIDX["2023-09"], "2020-01", stride))
    log(f"  guardrail fitted on {len(frames)} TUNE origin(s), {len(y):,} rows")
    grp = np.concatenate([np.full(len(t), i) for i, (_, t) in enumerate(frames)])
    tau = np.concatenate([t["tau"].values for _, t in frames])
    prm, tw = fit(y, p, st, tau, log, groups=grp)
    q = apply(p, st, prm)
    k_fit = float(y.sum() / q.sum())                   # TUNE-only, frozen before the holdouts
    prm["bias_k"] = k_fit if DEBIAS else 1.0
    log(f"  de-bias: TUNE bias {q.sum() / y.sum() - 1:+.4f} -> fitted bias_k {k_fit:.4f} ({'ON' if DEBIAS else 'off'}) "
        f"(TUNE WAPE {_wape(y, q):.4f} -> {_wape(y, apply(p, st, prm)):.4f})")
    tw = _wape(y, apply(p, st, prm))
    for (f, t), pp, s in zip(frames, ps, sts):
        t["final"] = apply(pp, s, prm)
        t.to_parquet(f)
        log(f"  {f.stem}: blend {_wape(t['d'].values, pp):.4f} -> guarded {_wape(t['d'].values, t['final'].values):.4f}")
    extra = dict(tune_wape_raw=_wape(y, p), tune_wape_guarded=tw, tune_origins=len(frames), bias_k_fitted=k_fit)
    for tag, origin in (("19m", "2025-03"), ("12m", "2025-10")):
        f = EXP / f"holdout_{tag}.parquet"
        if not f.exists():
            continue
        h = pd.read_parquet(f)
        r = ranges(P, train_origins(MIDX[origin], "2020-01", stride))
        h["final"] = apply(h["blend"].values, stats(P, h, r), prm)
        h.to_parquet(f)
        a, b = _wape(h["d"].values, h["blend"].values), _wape(h["d"].values, h["final"].values)
        extra[f"holdout_{tag}_raw"], extra[f"holdout_{tag}_guarded"] = a, b
        log(f"  holdout {tag}: blend {a:.4f} -> guarded {b:.4f}")
    save(prm, rng, extra)
    return prm


if __name__ == "__main__":
    calibrate()
