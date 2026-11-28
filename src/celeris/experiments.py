"""Model selection protocol (run once, long). Writes outputs/experiments/*.

Selection never touches the holdout:
  * TUNE origin 2023-09 (targets 2023-10..2025-03; its h=19 month 2025-04 is the first
    holdout month and is excluded from every selection score): feature ablations,
    per-member hyper-parameter search, blend weights.
  * HOLDOUT origin 2025-03 (targets 2025-04..2026-10): scored once with the frozen
    configuration. A 12-month check from 2025-10 is reported alongside.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

from .config import OUT, SEED
from .features import MIDX, Panel, build, feature_list
from .models import (BASE, MEMBERS, SELECT_LAST, decay_weights, member_params, fit_hier_l2, selection_rows, baselines, bias, blend_weights, fit_member, fit_predict, predict_member,
                     train_origins, wape)

EXP = OUT / "experiments"
EXP.mkdir(parents=True, exist_ok=True)
LOG = open(EXP / "log.txt", "a", encoding="utf-8")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


def data(P, origin, stride, drop=()):
    T0 = MIDX[origin]
    X = build(P, train_origins(T0, "2020-01", stride), cutoff=T0)
    V = build(P, [T0], cutoff=None)
    if T0 < MIDX[SELECT_LAST]:   # selection origin: never score a holdout target month
        V = selection_rows(V)
    return X, V, feature_list(X, drop)


def score(name, V, X, feats, ov=None, rounds=None):
    t = time.time()
    m = fit_member(name, X, feats, ov, rounds)
    p = predict_member(name, m, V, feats)
    return p, wape(V["d"], p), time.time() - t


def stage_ablation(P):
    log("\n=== Stage 1: feature ablations (TUNE 2023-09, stride 3, l1 fast) ===")
    X, V, feats = data(P, "2023-09", 3)
    fast = dict(learning_rate=0.08)
    groups = {
        "all": [],
        "no_macro": [c for c in feats if c.startswith("mac_")],
        "no_sku_code": ["sku_code"],
        "no_customer": ["customer", "cust_change"],
        "no_phase": [c for c in feats if c.startswith("ph") or c in ("phase_match", "gap")],
        "no_group": ["grp_tr12", "grp_tr3", "grp_seas"],
    }
    res = {}
    for g, drop in groups.items():
        f = [c for c in feats if c not in drop]
        _, w, sec = score("l1", V, X, f, fast, 500)
        res[g] = w
        log(f"  {g:12s} WAPE {w:.4f} ({sec:.0f}s)")
    # capped vs uncapped training target
    Y0 = P.Y.copy()
    P.Y = P.D.copy()
    Xu, _, _ = data(P, "2023-09", 3)
    P.Y = Y0
    _, w, sec = score("l1", V, Xu, feats, fast, 500)
    res["uncapped_target"] = w
    log(f"  {'uncapped':12s} WAPE {w:.4f} ({sec:.0f}s)")
    drop = []
    for g in ["no_macro", "no_sku_code", "no_customer", "no_group"]:
        if res[g] < res["all"] - 0.0005:
            drop += groups[g]
    log(f"  -> dropping: {drop}")
    json.dump(dict(results=res, drop=drop), open(EXP / "ablation.json", "w"), indent=1)
    return drop


SPACE = dict(
    num_leaves=[63, 127, 255, 511],
    min_data_in_leaf=[50, 100, 200, 400, 800],
    feature_fraction=[0.4, 0.5, 0.6, 0.7, 0.85],
    bagging_fraction=[0.6, 0.7, 0.8, 0.9],
    lambda_l2=[0.0, 1.0, 5.0, 20.0],
    min_sum_hessian_in_leaf=[1e-3, 1e-1, 1.0],
)


def stage_search(P, drop, trials=8):
    log(f"\n=== Stage 2: per-member random search ({trials} trials each, TUNE 2023-09, stride 3) ===")
    X, V, feats = data(P, "2023-09", 3, drop)
    rng = np.random.default_rng(SEED)
    part = EXP / "best_params_partial.json"   # resume point: members finished in an interrupted run
    best = json.load(open(part)) if part.exists() else {}
    for name in MEMBERS:
        base_ov = {k: v for k, v in MEMBERS[name][0].items() if k != "objective"}
        cands = [dict(base_ov)]
        for _ in range(trials - 1):  # drawn even when skipping, so later members get the same candidates
            c = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
            cands.append({**base_ov, **c})
        if name in best:
            log(f"  -> {name} best (resumed) {best[name]}")
            continue
        scores = []
        for c in cands:
            ov = {**c, "learning_rate": 0.06}
            _, w, sec = score(name, V, X, feats, ov, int(MEMBERS[name][2] * 0.5))
            scores.append(w)
            log(f"  {name:8s} {w:.4f} ({sec:.0f}s) {c}")
        i = int(np.argmin(scores))
        best[name] = cands[i]
        log(f"  -> {name} best {scores[i]:.4f} {cands[i]}")
        json.dump(best, open(part, "w"), indent=1)
    json.dump(best, open(EXP / "best_params.json", "w"), indent=1)
    part.unlink(missing_ok=True)
    return best


SEEDS3 = (SEED, SEED + 101, SEED + 202)


def stage_variants(P, drop, best):
    """More training origins (stride 1 vs 2) or seed averaging (3 seeds)? Decided on TUNE
    with the l1 member at its tuned params; one change is adopted at most (cost <= 3x)."""
    log("\n=== Stage 2b: training variants (TUNE 2023-09, l1, lr 0.06) ===")
    ov = {**best["l1"], "learning_rate": 0.06}
    n = int(MEMBERS["l1"][2] * 0.5)
    res = {}
    for stride in (2, 1):
        X, V, feats = data(P, "2023-09", stride, drop)
        for seeds in ((SEED,), SEEDS3) if stride == 2 else ((SEED,),):
            t = time.time()
            p = fit_predict("l1", X, V, feats, ov, n, seeds)
            res[(stride, len(seeds))] = wape(V["d"], p)
            log(f"  stride {stride} seeds {len(seeds)}: WAPE {res[(stride, len(seeds))]:.4f} ({time.time()-t:.0f}s)")
        del X
    base = res[(2, 1)]
    choice = min(res, key=res.get)
    if base - res[choice] < 0.0005:
        choice = (2, 1)
    v = dict(stride=choice[0], seeds=list(SEEDS3[:choice[1]]), results={f"{k[0]}x{k[1]}": r for k, r in res.items()})
    log(f"  -> stride {v['stride']}, {len(v['seeds'])} seed(s)")
    json.dump(v, open(EXP / "variants.json", "w"), indent=1)
    return v


def stage_rounds(P, drop, best, var):
    """Pick the number of rounds at the final learning rate (0.03) on TUNE."""
    log(f"\n=== Stage 3: rounds at lr 0.03 (TUNE 2023-09, stride {var['stride']}, {len(var['seeds'])} seed(s)) ===")
    X, V, feats = data(P, "2023-09", var["stride"], drop)
    import lightgbm as lgb
    from .features import CAT_COLS
    from .models import _prep
    rounds, preds = {}, {}
    for name in MEMBERS:
        params, kind, n = MEMBERS[name]
        y, w = _prep(X, feats, kind)
        mp = member_params(best, name, var)
        w = decay_weights(X, w, mp.pop("decay_hl", None))   # same weighting as tune2 / holdout / forecast
        from .models import member_feats
        fm = member_feats(name, feats)
        ds = lgb.Dataset(X[fm], y, weight=w, categorical_feature=[c for c in CAT_COLS if c in fm],
                         free_raw_data=False)
        grid = [int(g) for g in os.environ.get("CELERIS_ROUND_GRID", "400,700,1000,1400,1900,2500").split(",")]
        t = time.time()
        acc = {g: 0.0 for g in grid}
        for sd in var["seeds"]:
            p = {**BASE, **params, **mp, "seed": int(sd)}
            m = lgb.train(p, ds, num_boost_round=grid[-1])
            for g in grid:
                pr = m.predict(V[fm], num_iteration=g, num_threads=8)
                acc[g] = acc[g] + np.clip(pr if kind == "raw" else pr * V["s"].values, 0, None) / len(var["seeds"])
        sc = {g: wape(V["d"], acc[g]) for g in grid}
        g = min(sc, key=sc.get)
        rounds[name] = g
        preds[name] = acc[g]
        log(f"  {name:8s} " + " ".join(f"{k}:{v:.4f}" for k, v in sc.items()) + f" -> {g} ({time.time()-t:.0f}s)")
    w, fw = blend_weights(preds, V["d"].values, V["tau"].values)
    log(f"  blend on TUNE: WAPE {fw:.4f} weights {json.dumps({k: round(v, 3) for k, v in w.items()})}")
    for k, v in baselines(P, V).items():
        log(f"  baseline {k}: {wape(V['d'], v):.4f}")
    json.dump(dict(rounds=rounds, weights=w, tune_wape=fw), open(EXP / "rounds_weights.json", "w"), indent=1)
    V2 = V[["row", "T", "tau", "s", "y", "d", "h", "family", "region"]].copy()
    for k, v in preds.items():
        V2[k] = v
    V2.to_parquet(EXP / "tune_preds.parquet")
    return rounds, w


TUNE2 = "2023-03"   # second selection origin: targets 2023-04..2024-10, still before the holdout


def stage_tune2(P, drop, best, rounds, var):
    """Second TUNE origin. A single origin is a noisy basis for selection (Tashman 2000), so
    the blend weights are re-fitted on TUNE 2023-09 + TUNE 2023-03 together. This rule was fixed
    before any holdout result was seen and is applied whatever the holdout says. Guardrails and
    P10/P90 bands (guardrail.py, forecast.py) also use both origins."""
    import pandas as pd
    log(f"\n=== Stage 3b: second TUNE origin {TUNE2} (frozen params and rounds) ===")
    X, V, feats = data(P, TUNE2, var["stride"], drop)
    preds = {}
    for name in MEMBERS:
        t = time.time()
        preds[name] = fit_predict(name, X, V, feats, member_params(best, name, var), rounds[name],
                                  var["seeds"])
        log(f"  {name:8s} WAPE {wape(V['d'], preds[name]):.4f} ({time.time()-t:.0f}s)")
    del X
    V2 = V[["row", "T", "tau", "s", "y", "d", "h", "family", "region"]].copy()
    for k, v in preds.items():
        V2[k] = v
    V2.to_parquet(EXP / "tune2_preds.parquet")
    t1 = selection_rows(pd.read_parquet(EXP / "tune_preds.parquet"))
    rw = json.load(open(EXP / "rounds_weights.json"))
    w1 = rw.get("weights_tune1", rw["weights"])
    both = pd.concat([t1[["d", "tau", *MEMBERS]], V2[["d", "tau", *MEMBERS]]], ignore_index=True)
    w, fw = blend_weights({k: both[k].values for k in MEMBERS}, both["d"].values, both["tau"].values)
    for lab, ww in (("TUNE-1 weights", w1), ("2-origin weights", w)):
        a = wape(t1["d"], sum(ww[k] * t1[k] for k in ww))
        b = wape(V2["d"], sum(ww[k] * V2[k] for k in ww))
        log(f"  {lab:17s} WAPE 2023-09 {a:.4f} | 2023-03 {b:.4f} | both {wape(both['d'], sum(ww[k] * both[k] for k in ww)):.4f}")
    for k, v in baselines(P, V).items():
        log(f"  baseline {k} at {TUNE2}: {wape(V['d'], v):.4f}")
    log(f"  -> blend weights (2 origins) {json.dumps({k: round(v, 3) for k, v in w.items()})}")
    rw.update(weights_tune1=w1, weights=w, tune2_wape=fw)
    json.dump(rw, open(EXP / "rounds_weights.json", "w"), indent=1)
    reblend_holdouts(rw)
    return w


def reblend_holdouts(rw):
    """Member predictions on the holdouts do not depend on the blend: re-blend if already scored."""
    import pandas as pd
    from .models import apply_blend
    for tag in ("19m", "12m"):
        f = EXP / f"holdout_{tag}.parquet"
        if f.exists():
            h = pd.read_parquet(f)
            h["blend"] = apply_blend(h, h["h"].values, rw)
            h.drop(columns=["final"], errors="ignore").to_parquet(f)
    for f in ("tune_preds.parquet", "tune2_preds.parquet"):   # guarded blend is stale too: guardrail re-adds it
        if (EXP / f).exists():
            pd.read_parquet(EXP / f).drop(columns=["final"], errors="ignore").to_parquet(EXP / f)


def stage_blend_scheme():
    """Which blend scheme? Decided by cross-origin validation on the two TUNE origins only:
    fit on 2023-09 -> score on 2023-03, and fit on 2023-03 -> score on 2023-09.
      fitted : one non-negative weight set (Nelder-Mead on WAPE)   <- default
      equal  : simple average (the 'forecast combination puzzle': estimated weights add noise)
      per_h  : one weight set per horizon band (1-3, 4-6, 7-12, 13-19)
      shrinkL: fitted weights shrunk a share L toward equal shares of the same total
               (Diebold-Pauly style shrinkage; keeps the fitted level, damps the mix)
    A challenger replaces 'fitted' only if it is better in BOTH directions by >= MIN_GAIN.
    The adopted scheme is then re-fitted on both origins together."""
    import pandas as pd
    from .models import hband
    MIN_GAIN = 0.0005
    log("\n=== Stage 3c: blend scheme by cross-origin validation (TUNE 2023-09 <-> 2023-03) ===")
    t1, t2 = (selection_rows(pd.read_parquet(EXP / f)) for f in ("tune_preds.parquet", "tune2_preds.parquet"))
    names = list(MEMBERS)

    def fit(scheme, df):
        if scheme == "equal":
            return {"weights": {k: 1 / len(names) for k in names}}
        if scheme == "fitted":
            return {"weights": blend_weights({k: df[k].values for k in names}, df["d"].values, df["tau"].values)[0]}
        if scheme.startswith("shrink"):
            lam = float(scheme[6:])
            w = blend_weights({k: df[k].values for k in names}, df["d"].values, df["tau"].values)[0]
            eq = sum(w.values()) / len(w)
            return {"weights": {k: (1 - lam) * v + lam * eq for k, v in w.items()}}
        b = hband(df["h"].values)
        return {"blend_scheme": "per_h", "weights_h": {
            str(i): blend_weights({k: df[k].values[b == i] for k in names}, df["d"].values[b == i],
                                  df["tau"].values[b == i])[0]
            for i in np.unique(b)}}

    def score(cfg, df):
        from .models import apply_blend
        return wape(df["d"], apply_blend(df, df["h"].values, cfg))

    res = {}
    schemes = ("fitted", "equal", "per_h", "shrink0.25", "shrink0.5", "shrink0.75")
    for s in schemes:
        a, b = score(fit(s, t1), t2), score(fit(s, t2), t1)
        res[s] = (a, b)
        log(f"  {s:10s} fit 09->score 03: {a:.4f} | fit 03->score 09: {b:.4f} | mean {(a + b) / 2:.4f}")
    best = "fitted"
    for s in schemes[1:]:
        if all(res["fitted"][i] - res[s][i] >= MIN_GAIN for i in (0, 1)) and \
                sum(res[s]) < sum(res[best]):
            best = s
    both = pd.concat([t1, t2], ignore_index=True)
    cfg = fit(best, both)
    rw = json.load(open(EXP / "rounds_weights.json"))
    rw.pop("weights_h", None)
    rw["blend_scheme"] = best if best == "per_h" else "global"
    if best != "per_h":
        rw["weights"] = cfg["weights"]
    elif best == "per_h":
        rw["weights_h"] = cfg["weights_h"]
    rw["blend_scheme_cv"] = {k: list(v) for k, v in res.items()}
    log(f"  -> blend scheme: {best}  (TUNE both origins {score(rw, both):.4f})")
    json.dump(rw, open(EXP / "rounds_weights.json", "w"), indent=1)
    reblend_holdouts(rw)
    return rw


def stage_holdout(P, drop, best, rounds, weights, origin, tag, var):
    log(f"\n=== Holdout {tag}: origin {origin} (frozen config) ===")
    X, V, feats = data(P, origin, var["stride"], drop)
    preds = {}
    for name in MEMBERS:
        ov = member_params(best, name, var)
        t = time.time()
        p = fit_predict(name, X, V, feats, ov, rounds[name], var["seeds"])
        preds[name] = p
        log(f"  {name:8s} WAPE {wape(V['d'], p):.4f} bias {bias(V['d'], p):+.4f} ({time.time()-t:.0f}s)")
    from .models import apply_blend
    bl = apply_blend(preds, V["h"].values, json.load(open(EXP / "rounds_weights.json")))
    log(f"  BLEND    WAPE {wape(V['d'], bl):.4f} bias {bias(V['d'], bl):+.4f}")
    for k, v in baselines(P, V).items():
        log(f"  baseline {k}: {wape(V['d'], v):.4f}")
    out = V[["row", "T", "tau", "s", "y", "d", "h", "family", "region", "channel", "customer"]].copy()
    for k, v in preds.items():
        out[k] = v
    out["blend"] = bl
    for k, v in baselines(P, V).items():
        out[k] = v
    out.to_parquet(EXP / f"holdout_{tag}.parquet")
    return out


def stage_decay(P, drop, best, rounds, var):
    """Stage d - data-side diversity for the l1 member, each idea from a paper with a measured gain.
    Tested on the l1 member (tuned params, one seed) at BOTH TUNE origins; nothing uses the holdout.
      decay_hl  : time-decayed sample weights, half-life 12/24/36 months
                  (Liu, Godahewa, Bandara & Bergmeir 2023: lower error than plain LightGBM under drift)
      recent    : mean of the full-history l1 and an l1 trained on the last 24 months of origins only
                  (same paper: combining a recent-history and a full-history model handled drift best)
      family    : mean of the global l1 and one l1 per product family
                  (M5 winner: equal-weight mean of LightGBMs trained on different data groupings)
    A variant is adopted only if it beats plain l1 at both origins by >= MIN_GAIN.
    Adopting one means re-running stages 3, b, 4 and the forecast with it."""
    MIN_GAIN = 0.0005
    log("\n=== Stage d: recency weighting / recent window / per-family models (l1, both TUNE origins) ===")
    res = {}
    for origin in ("2023-09", TUNE2):
        T0 = MIDX[origin]
        X, V, feats = data(P, origin, var["stride"], drop)
        base = {**best["l1"], "learning_rate": 0.03, "seed": SEED}

        def rec(key, p, sec):
            w = wape(V["d"], p)
            res.setdefault(key, []).append(w)
            log(f"  [{origin}] {key:12s} WAPE {w:.4f}  ({sec:.0f}s)")
        plain, w0, sec = score("l1", V, X, feats, base, rounds["l1"])
        rec("plain", plain, sec)
        p_s2, _, sec = score("l1", V, X, feats, {**base, "seed": SEED + 1}, rounds["l1"])
        rec("plain_2seed", (plain + p_s2) / 2, sec)   # fair baseline for 2-model averages (variance only)
        for hl in (12, 24, 36):
            p, _, sec = score("l1", V, X, feats, {**base, "decay_hl": hl}, rounds["l1"])
            rec(f"decay_hl{hl}", p, sec)
        t = time.time()
        p, _, _ = score("l1", V, X[X["T"] >= T0 - 24], feats, base, rounds["l1"])
        rec("recent24", p, time.time() - t)
        rec("full+recent", (plain + p) / 2, 0)
        t = time.time()
        pf = np.zeros(len(V))
        for fam in V["family"].unique():
            mv, mx = (V["family"] == fam).values, (X["family"] == fam).values
            pf[mv] = predict_member("l1", fit_member("l1", X[mx], feats, base, rounds["l1"]), V[mv], feats)
        rec("per_family", pf, time.time() - t)
        rec("global+family", (plain + pf) / 2, 0)
        # hierarchical squared loss on the l2 member (compared with the plain l2 member)
        b2 = {**best["l2"], "learning_rate": 0.03, "seed": SEED}
        p2, _, sec = score("l2", V, X, feats, b2, rounds["l2"])
        rec("l2_plain", p2, sec)
        for lam in (1.0, 4.0):
            t = time.time()
            m, init = fit_hier_l2(X, feats, b2, rounds["l2"], lam)
            rec(f"l2_hier{lam:g}", np.clip((m.predict(V[feats], num_threads=8) + init) * V["s"].values, 0, None),
                time.time() - t)
    ref = lambda k: ("l2_plain" if k.startswith("l2") else
                     "plain_2seed" if k in ("full+recent", "global+family") else "plain")
    bases = ("plain", "plain_2seed", "l2_plain")
    ok = [k for k in res if k not in bases and all(res[ref(k)][i] - res[k][i] >= MIN_GAIN for i in (0, 1))]
    pick = {b: min((k for k in ok if ref(k) == b), key=lambda k: sum(res[k]), default=None) for b in bases}
    for k in res:
        log(f"  {k:14s} 09: {res[k][0]:.4f}  03: {res[k][1]:.4f}  "
            f"{'PASS' if k in ok else ('base' if k in bases else 'fail')}  (vs {ref(k)})")
    l1_ok = [k for k in ok if ref(k) != "l2_plain"]
    pick = {"l1": min(l1_ok, key=lambda k: sum(res[k]), default=None), "l2": pick["l2_plain"],
            "wired": ["decay_hl*"],   # only decay_hl is wired into tune2/holdout/forecast; others need code
            }
    log(f"  -> stage d pick: l1 side {pick['l1'] or 'none'} | l2 side {pick['l2'] or 'none'}"
        f"  (only decay_hl variants are adoptable without new code)")
    json.dump({"results": res, "adopted": pick, "min_gain": MIN_GAIN}, open(EXP / "decay.json", "w"), indent=1)
    return pick


def stage_round2(P, drop, best, rounds, var):
    """Stage e - research round 2, each idea from a paper with a measured gain; TUNE origins only.
      huber_lin0/1 : the huber member with linear leaves (linear_tree, linear_lambda 0 / 1).
                     Long et al. 2023, https://arxiv.org/abs/2311.00993 Table 2 (lower WSPL on
                     intermittent series; worse on lumpy ones). Member-level test vs plain huber:
                     adopted only if better at BOTH origins by >= MIN_GAIN.
      hurdle       : P(y>0) classifier x size model (l1 on y/s, rows with y>0) = a 7th member.
                     Svetunkov & Sroginis 2025, https://arxiv.org/abs/2504.05894 Table 3.
                     Its predictions are saved; research.py decides it by cross-origin blend
                     validation (7 vs 6 members, both directions).
      <m>_r150/250 : l1/l2/huber at 150/250 rounds vs 400 (stage 3 chose 400 = its grid edge, from one
                     origin only). Our own check; passes at both origins by >= MIN_GAIN or not at all."""
    import lightgbm as lgb
    import pandas as pd
    from .features import CAT_COLS
    MIN_GAIN = 0.0005
    log("\n=== Stage e: research round 2 (linear leaves, hurdle member; both TUNE origins) ===")
    res = {}
    for origin in ("2023-09", TUNE2):
        X, V, feats = data(P, origin, var["stride"], drop)

        def rec(key, p, sec):
            w = wape(V["d"], p)
            res.setdefault(key, []).append(w)
            log(f"  [{origin}] {key:12s} WAPE {w:.4f}  ({sec:.0f}s)")
        hb = {**member_params(best, "huber", {}), "seed": SEED}
        p, _, sec = score("huber", V, X, feats, hb, rounds["huber"])
        rec("huber_plain", p, sec)
        for lam in (0.0, 1.0):
            p, _, sec = score("huber", V, X, feats, {**hb, "linear_tree": True, "linear_lambda": lam}, rounds["huber"])
            rec(f"huber_lin{lam:g}", p, sec)
        t = time.time()
        cat = [c for c in CAT_COLS if c in feats]
        clf = lgb.train({**BASE, "objective": "binary", "seed": SEED},
                        lgb.Dataset(X[feats], (X["y"].values > 0).astype(int), categorical_feature=cat), 600)
        pos = X["y"].values > 0
        size = fit_member("l1", X[pos], feats, {**member_params(best, "l1", {}), "seed": SEED}, rounds["l1"])
        ph = clf.predict(V[feats], num_threads=8) * predict_member("l1", size, V, feats)
        rec("hurdle", ph, time.time() - t)
        # fewer boosting rounds: stage 3 picked 400, the smallest value of its grid (edge), on one origin
        for name in ("l1", "l2", "huber"):
            if rounds[name] > 400:
                continue
            t = time.time()
            m = fit_member(name, X, feats, {**member_params(best, name, var), "seed": SEED}, 400)
            for k in (150, 250, 400):
                pk = np.clip(m.predict(V[feats], num_iteration=k, num_threads=8) * V["s"].values, 0, None)
                rec(f"{name}_r{k}", pk, time.time() - t)
        pd.DataFrame({"row": V["row"].values, "tau": V["tau"].values, "hurdle": ph}).to_parquet(
            EXP / f"hurdle_preds_{origin}.parquet")
    ok = [k for k in res if k.startswith("huber_lin")
          and all(res["huber_plain"][i] - res[k][i] >= MIN_GAIN for i in (0, 1))]
    ok += [k for k in res if "_r" in k and not k.endswith("_r400")
           and all(res[k.split("_r")[0] + "_r400"][i] - res[k][i] >= MIN_GAIN for i in (0, 1))]
    for k in res:
        log(f"  {k:12s} 09: {res[k][0]:.4f}  03: {res[k][1]:.4f}  {'PASS' if k in ok else ''}")
    log(f"  -> fewer rounds: {[k for k in ok if '_r' in k] or 'fail'}")
    log(f"  -> linear leaves: {min(ok, key=lambda k: sum(res[k])) if ok else 'fail'}"
        f"  | hurdle: decided by `python -m celeris.research hurdle7`")
    json.dump({"results": res, "pass": ok, "min_gain": MIN_GAIN}, open(EXP / "round2.json", "w"), indent=1)


def main(stages="12v3b4"):
    P = Panel()
    t0 = time.time()
    log(f"\n##### experiments start {time.ctime()}  stages={stages}")
    drop = stage_ablation(P) if "1" in stages else json.load(open(EXP / "ablation.json"))["drop"]
    best = stage_search(P, drop, int(os.environ.get("CELERIS_TRIALS", 8))) if "2" in stages else json.load(open(EXP / "best_params.json"))
    var = stage_variants(P, drop, best) if "v" in stages else (
        json.load(open(EXP / "variants.json")) if (EXP / "variants.json").exists() else dict(stride=2, seeds=[SEED]))
    if "3" in stages:
        rounds, w = stage_rounds(P, drop, best, var)
    else:
        rw = json.load(open(EXP / "rounds_weights.json"))
        rounds, w = rw["rounds"], rw["weights"]
    if "d" in stages:
        stage_decay(P, drop, best, rounds, var)
    if "e" in stages:
        stage_round2(P, drop, best, rounds, var)
    if "b" in stages:
        w = stage_tune2(P, drop, best, rounds, var)
        w = stage_blend_scheme()["weights"]
    if "4" in stages:
        stage_holdout(P, drop, best, rounds, w, "2025-03", "19m", var)
        stage_holdout(P, drop, best, rounds, w, "2025-10", "12m", var)
    log(f"##### done in {(time.time()-t0)/3600:.2f} h")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "12v3b4")
