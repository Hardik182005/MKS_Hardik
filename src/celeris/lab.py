"""Research harness: paired A/B tests on the two TUNE origins (never the holdout).

    python -m celeris.lab groups          # each candidate feature group added on its own
    python -m celeris.lab forward a,b,c   # greedy forward selection over the named groups

Every comparison trains the l1 member at its frozen params (best_params.json, lr 0.03, frozen
rounds) with the same seed on stride-2 origins <= T0, and scores the selection rows of TUNE
2023-09 and TUNE 2023-03 (target month <= SELECT_LAST). A change passes only if it lowers WAPE
at BOTH origins by >= MIN_GAIN - the same rule experiments.py uses. Results are appended to
outputs/experiments/lab_log.txt and lab.json.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from .config import OUT, SEED
from .features import CANDIDATES, MIDX, Panel, build, feature_list
from .models import (MEMBERS, assert_selection, bias, fit_member, member_params, predict_member,
                     selection_rows, train_origins, wape)

EXP = OUT / "experiments"
TUNES = ("2023-09", "2023-03")
MIN_GAIN = 0.0005
LOG = open(EXP / "lab_log.txt", "a", encoding="utf-8")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


class Lab:
    def __init__(self, stride=2, tunes=None):
        self.P = Panel()
        self.stride = stride
        self.best = json.load(open(EXP / "best_params.json"))
        self.drop = json.load(open(EXP / "ablation.json"))["drop"]
        self.rounds = json.load(open(EXP / "rounds_weights.json"))["rounds"]
        self.data = {}
        self.tunes = tuple(tunes or TUNES)
        for o in self.tunes:
            T0 = MIDX[o]
            X = build(self.P, train_origins(T0, "2020-01", stride), cutoff=T0)
            V = selection_rows(build(self.P, [T0], cutoff=None))
            assert_selection(V["tau"].values, "lab")
            self.data[o] = (X, V)
        self.res = {}

    def cols(self, groups):
        return {c for g in groups for c in CANDIDATES[g]}

    def run(self, key, groups=(), member="l1", ov=None, rounds=None, drop_extra=(), seed=SEED,
            train_mask=None, quiet=False, save=None):
        """WAPE at both TUNE origins for one configuration. Returns [w09, w03] and predictions."""
        out, preds = [], {}
        for o in self.tunes:
            X, V = self.data[o]
            feats = feature_list(X, [*self.drop, *drop_extra], adopted=self.cols(groups))
            p = {**member_params(self.best, member, {}), **(ov or {}), "seed": int(seed)}
            Xt = X if train_mask is None else X[train_mask(X, MIDX[o])]
            t = time.time()
            m = fit_member(member, Xt, feats, p, rounds or self.rounds[member])
            pr = predict_member(member, m, V, feats)
            preds[o] = pr
            if save:
                V[["row", "T", "tau", "h", "family", "region", "s", "d"]].assign(p=pr).to_parquet(
                    OUT / "cache" / f"lab_{save}_{o}.parquet")
            out.append(wape(V["d"], pr))
            if not quiet:
                log(f"  [{o}] {key:28s} WAPE {out[-1]:.4f} bias {bias(V['d'], pr):+.4f} "
                    f"feats {len(feats)} ({time.time() - t:.0f}s)")
        self.res[key] = out
        self.save()
        return out, preds

    def save(self):
        old = json.load(open(EXP / "lab.json")) if (EXP / "lab.json").exists() else {}
        old.update(self.res)
        json.dump(old, open(EXP / "lab.json", "w"), indent=1)


def passes(base, new):
    return all(b - n >= MIN_GAIN for b, n in zip(base, new))


def verdict(key, base, new):
    g = [b - n for b, n in zip(base, new)]
    log(f"  {key:30s} 09 {new[0]:.4f} ({g[0]:+.4f})  03 {new[1]:.4f} ({g[1]:+.4f})  "
        f"{'PASS' if passes(base, new) else 'fail'}")


def exp_groups(L, groups=None):
    log(f"\n=== lab: candidate groups one at a time ({time.ctime()}) ===")
    base, _ = L.run("base")
    for g in groups or CANDIDATES:
        new, _ = L.run(f"+{g}", [g])
        verdict(f"+{g}", base, new)


def exp_forward(L, groups):
    """Greedy forward selection: add the group with the largest summed gain that passes at both
    origins against the current set; stop when none passes."""
    log(f"\n=== lab: forward selection over {groups} ({time.ctime()}) ===")
    cur, base = [], L.run("base")[0]
    left = list(groups)
    while left:
        trials = {g: L.run("+".join(["base", *cur, g]), [*cur, g])[0] for g in left}
        ok = {g: r for g, r in trials.items() if passes(base, r)}
        for g, r in trials.items():
            verdict("+".join([*cur, g]), base, r)
        if not ok:
            break
        g = min(ok, key=lambda k: sum(ok[k]))
        cur.append(g)
        left.remove(g)
        base = ok[g]
        log(f"  -> adopt {g}: {cur}  09 {base[0]:.4f}  03 {base[1]:.4f}")
    log(f"  => forward selection result: {cur}")
    return cur, base


COVID = (MIDX["2020-03"], MIDX["2021-06"])
PARAM_VARIANTS = {
    "decay_hl12": dict(decay_hl=12),
    "decay_hl24": dict(decay_hl=24),
    "decay_hl36": dict(decay_hl=36),
    "extra_trees": dict(extra_trees=True),
    "path_smooth10": dict(path_smooth=10.0),
    "min_leaf300": dict(min_data_in_leaf=300),
    "leaves255": dict(num_leaves=255),
    "ff0.6": dict(feature_fraction=0.6),
    "lambda_l2_50": dict(lambda_l2=50.0),
    "cat_smooth50": dict(cat_smooth=50, cat_l2=20.0),
}
ROW_VARIANTS = {
    # training rows whose target month falls in the COVID shock (2020-03..2021-06) are dropped
    "no_covid_target": lambda X, T0: ~X["tau"].between(*COVID).values,
    # ... or whose origin or target month does
    "no_covid_any": lambda X, T0: ~(X["tau"].between(*COVID) | X["T"].between(*COVID)).values,
}


def exp_params(L, groups=(), names=None, rounds_mult=(1.0,)):
    log(f"\n=== lab: l1 param / row variants on groups {list(groups)} ({time.ctime()}) ===")
    base, _ = L.run("+".join(["base", *groups]), list(groups))
    for k in names or [*PARAM_VARIANTS, *ROW_VARIANTS]:
        if k in PARAM_VARIANTS:
            new, _ = L.run(f"{'+'.join(groups)}|{k}", list(groups), ov=PARAM_VARIANTS[k])
        else:
            new, _ = L.run(f"{'+'.join(groups)}|{k}", list(groups), train_mask=ROW_VARIANTS[k])
        verdict(k, base, new)
    r0 = L.rounds["l1"]
    for m in rounds_mult:
        if m != 1.0:
            new, _ = L.run(f"{'+'.join(groups)}|rounds{int(r0 * m)}", list(groups), rounds=int(r0 * m))
            verdict(f"rounds {int(r0 * m)}", base, new)


def exp_hurdle(L, groups):
    """Intermittent-demand split with LightGBM only: P(order) from a binary classifier times the order
    size from an l1 model trained on rows with an order. Scored alone and as a 50/50 mix with plain l1."""
    import lightgbm as lgb
    from .features import CAT_COLS
    from .models import BASE
    log(f"\n=== lab: hurdle (P(order) x size) on groups {list(groups)} ({time.ctime()}) ===")
    base, bp = L.run("+".join(["base", *groups]), list(groups))
    hur, mix = [], []
    for o in TUNES:
        X, V = L.data[o]
        feats = feature_list(X, L.drop, adopted=L.cols(groups))
        cat = [c for c in CAT_COLS if c in feats]
        t = time.time()
        clf = lgb.train({**BASE, "objective": "binary", "learning_rate": 0.03, "num_leaves": 63,
                         "min_data_in_leaf": 200, "feature_fraction": 0.5, "seed": SEED},
                        lgb.Dataset(X[feats], (X["y"].values > 0).astype(int), categorical_feature=cat), 500)
        pos = X["y"].values > 0
        size = fit_member("l1", X[pos], feats, {**member_params(L.best, "l1", {}), "seed": SEED}, L.rounds["l1"])
        pz = clf.predict(V[feats], num_threads=8)
        sz = predict_member("l1", size, V, feats)
        ph = pz * sz
        ph_med = np.where(pz >= 0.5, sz, 0.0)    # median of the hurdle mixture (WAPE-optimal per row)
        for nm, pr in (("hurdle_mean", ph), ("hurdle_median", ph_med), ("mix_l1_hurdle", 0.5 * (bp[o] + ph))):
            L.res.setdefault(nm, []).append(wape(V["d"], pr))
        log(f"  [{o}] hurdle mean {L.res['hurdle_mean'][-1]:.4f}  median {L.res['hurdle_median'][-1]:.4f}  "
            f"mix {L.res['mix_l1_hurdle'][-1]:.4f}  ({time.time() - t:.0f}s)")
    for nm in ("hurdle_mean", "hurdle_median", "mix_l1_hurdle"):
        verdict(nm, base, L.res[nm])
    L.save()


CANDS = {   # name -> (member, extra groups on top of macro_mom, params override)
    "l1_r24": ("l1", [], dict(decay_hl=24)),
    "l1_r12": ("l1", [], dict(decay_hl=12)),
    "l1_ev": ("l1", ["ev_shift"], None),
    "l1_long": ("l1", ["long_lvl"], None),
    "l1_cal": ("l1", ["cus_cal"], None),
    "tw_r24": ("tweedie", [], dict(decay_hl=24)),
    "deep_r24": ("l1_deep", [], dict(decay_hl=24)),
    "huber_r24": ("huber", [], dict(decay_hl=24)),
    "fair_r24": ("fair", [], dict(decay_hl=24)),
    "l1_long_r24": ("l1", ["long_lvl"], dict(decay_hl=24)),
    "l1_ev_r24": ("l1", ["ev_shift"], dict(decay_hl=24)),
    "tw_ev": ("tweedie", ["ev_shift"], None),
    "tw_long": ("tweedie", ["long_lvl"], None),
}


def exp_cands(L, names):
    """Single-seed predictions of candidate blend members at both TUNE origins, saved for celeris.blendsel."""
    log(f"\n=== lab: candidate blend members {names} ({time.ctime()}) ===")
    for nm in names:
        if nm == "hurdle":
            for o in TUNES:
                import lightgbm as lgb
                from .features import CAT_COLS
                from .models import BASE
                X, V = L.data[o]
                feats = feature_list(X, L.drop, adopted=L.cols(["macro_mom"]))
                cat = [c for c in CAT_COLS if c in feats]
                clf = lgb.train({**BASE, "objective": "binary", "learning_rate": 0.03, "num_leaves": 63,
                                 "min_data_in_leaf": 200, "feature_fraction": 0.5, "seed": SEED},
                                lgb.Dataset(X[feats], (X["y"].values > 0).astype(int), categorical_feature=cat), 500)
                pos = X["y"].values > 0
                size = fit_member("l1", X[pos], feats, {**member_params(L.best, "l1", {}), "seed": SEED}, L.rounds["l1"])
                pz = clf.predict(V[feats], num_threads=8)
                pr = np.where(pz >= 0.5, predict_member("l1", size, V, feats), 0.0)
                V[["row", "tau", "d"]].assign(p=pr).to_parquet(OUT / "cache" / f"cand_hurdle_{o}.parquet")
                log(f"  [{o}] hurdle WAPE {wape(V['d'], pr):.4f}")
            continue
        mem, g, ov = CANDS[nm]
        _, pr = L.run(f"cand:{nm}", ["macro_mom", *g], member=mem, ov=ov)
        for o in TUNES:
            L.data[o][1][["row", "tau", "d"]].assign(p=pr[o]).to_parquet(OUT / "cache" / f"cand_{nm}_{o}.parquet")


H_BANDS = [(1, 3), (4, 6), (7, 12), (13, 19)]


def exp_hband(L, groups=("macro_mom",), save=True):
    """M5-winner style: one model per horizon block instead of one model over all horizons.
    Each band model is trained only on rows of its band (same params, rounds scaled to the row count)."""
    log(f"\n=== lab: horizon-band models {H_BANDS} on {list(groups)} ({time.ctime()}) ===")
    base, bp = L.run("+".join(["base", *groups]), list(groups))
    out = []
    for o in L.tunes:
        X, V = L.data[o]
        feats = feature_list(X, L.drop, adopted=L.cols(groups))
        pr = np.zeros(len(V))
        t = time.time()
        for a, b in H_BANDS:
            mx, mv = X["h"].between(a, b).values, V["h"].between(a, b).values
            m = fit_member("l1", X[mx], feats, {**member_params(L.best, "l1", {}), "seed": SEED}, L.rounds["l1"])
            pr[mv] = predict_member("l1", m, V[mv], feats)
        out.append(wape(V["d"], pr))
        mix = wape(V["d"], 0.5 * (pr + bp[o]))
        log(f"  [{o}] hband WAPE {out[-1]:.4f}  50/50 with global {mix:.4f}  ({time.time() - t:.0f}s)")
        if save:
            V[["row", "tau", "d"]].assign(p=pr).to_parquet(OUT / "cache" / f"cand_l1_hband_{o}.parquet")
    L.res["hband"] = out
    (verdict4 if len(L.tunes) == 4 else verdict)("hband (replacing global l1)", base, out)
    L.save()


TUNES4 = ("2022-09", "2023-03", "2023-09", "2024-03")


def passes4(base, new):
    """Wider-origin rule (4 TUNE origins, targets <= SELECT_LAST): mean gain >= MIN_GAIN and a win at
    >= 3 of the 4 origins."""
    g = [b - n for b, n in zip(base, new)]
    return float(np.mean(g)) >= MIN_GAIN and sum(x > 0 for x in g) >= 3


def verdict4(key, base, new):
    g = [b - n for b, n in zip(base, new)]
    log(f"  {key:34s} " + "  ".join(f"{o[2:]} {n:.4f} ({x:+.4f})" for o, n, x in zip(TUNES4, new, g)) +
        f"  mean {np.mean(g):+.4f}  {'PASS' if passes4(base, new) else 'fail'}")


def exp_four(L, tests, base_groups=("macro_mom",)):
    base_groups = list(base_groups)
    log(f"\n=== lab4: 4 TUNE origins {TUNES4} on {base_groups}, rule: mean gain >= {MIN_GAIN} and wins >= 3/4 ({time.ctime()}) ===")
    base, _ = L.run("4|" + "+".join(base_groups), base_groups)
    log("  base " + "  ".join(f"{o} {w:.4f}" for o, w in zip(TUNES4, base)))
    for key, groups, ov in tests:
        new, _ = L.run(f"4|{'+'.join(base_groups)}{key}", [*base_groups, *groups], ov=ov)
        verdict4(key, base, new)


def exp_forward4(L, options, start=("macro_mom",)):
    """Greedy forward selection under the 4-origin rule. options: name -> (groups, params override)."""
    log(f"\n=== lab4: forward selection over {list(options)} from {list(start)} ({time.ctime()}) ===")
    cur_g, cur_ov, cur = list(start), {}, []
    base, _ = L.run("4|" + "+".join(cur_g), cur_g)
    left = dict(options)
    while left:
        trial = {}
        for k, (g, ov) in left.items():
            trial[k] = L.run("4|" + "+".join([*cur, k]), [*cur_g, *g], ov={**cur_ov, **(ov or {})} or None)[0]
            verdict4("+".join([*cur, k]), base, trial[k])
        ok = {k: r for k, r in trial.items() if passes4(base, r)}
        if not ok:
            break
        k = max(ok, key=lambda q: np.mean([b - n for b, n in zip(base, ok[q])]))
        cur.append(k)
        cur_g += left[k][0]
        cur_ov.update(left[k][1] or {})
        base = ok[k]
        del left[k]
        log(f"  -> adopt {k}: {cur}  mean WAPE {np.mean(base):.4f}")
    log(f"  => 4-origin forward result: {cur}  groups {cur_g}  params {cur_ov}")
    json.dump(dict(adopted=cur, groups=cur_g, params=cur_ov, wape=base), open(EXP / "forward4.json", "w"), indent=1)


TUNE4_GRID = {
    "leaves63": dict(num_leaves=63), "leaves255": dict(num_leaves=255),
    "minleaf50": dict(min_data_in_leaf=50), "minleaf200": dict(min_data_in_leaf=200),
    "ff0.3": dict(feature_fraction=0.3), "ff0.6": dict(feature_fraction=0.6),
    "l2_5": dict(lambda_l2=5.0), "l2_60": dict(lambda_l2=60.0),
    "bag0.6": dict(bagging_fraction=0.6), "bag0.95": dict(bagging_fraction=0.95),
    "pathsmooth5": dict(path_smooth=5.0), "maxbin127": dict(max_bin=127),
    "ff0.2": dict(feature_fraction=0.2), "pathsmooth20": dict(path_smooth=20.0),
    "minleaf400": dict(min_data_in_leaf=400), "l2_100": dict(lambda_l2=100.0),
}


def exp_tune4(L, groups, names, base_ov=None):
    log(f"\n=== lab4: l1 hyper-parameters one at a time on {groups} {base_ov or ''} ({time.ctime()}) ===")
    base, _ = L.run("4|" + "+".join(groups) + f"|{base_ov or ''}", groups, ov=base_ov)
    log(f"  l1 tuned params now: {member_params(L.best, 'l1', {})}")
    for k in names or TUNE4_GRID:
        new, _ = L.run(f"4|{'+'.join(groups)}|{base_ov or ''}|{k}", groups, ov={**(base_ov or {}), **TUNE4_GRID[k]})
        verdict4(k, base, new)


def exp_tune4b(L, groups):
    """Carry the passing l1 setting to the heavy blend members, and combine with path smoothing."""
    log(f"\n=== lab4: feature_fraction 0.3 on other members, + path smoothing ({time.ctime()}) ===")
    tests = [("l1", "ff0.3+ps5", dict(feature_fraction=0.3, path_smooth=5.0)),
             ("l1_deep", "ff0.3", dict(feature_fraction=0.3)), ("tweedie", "ff0.3", dict(feature_fraction=0.3))]
    bases = {}
    for mem, key, ov in tests:
        if mem not in bases:
            bases[mem] = L.run(f"4|{mem}|" + "+".join(groups), groups, member=mem)[0]
            if mem != "l1":
                log(f"  {mem} base " + "  ".join(f"{w:.4f}" for w in bases[mem]))
        new, _ = L.run(f"4|{mem}|{'+'.join(groups)}|{key}", groups, member=mem, ov=ov)
        verdict4(f"{mem} {key}", bases[mem], new)


def exp_sratio(L, groups, ov):
    """Residual LightGBM: target = demand / structural rate (st_flat x s) instead of demand / s."""
    from .models import MEMBERS, SRATIO
    MEMBERS.update(SRATIO)
    log(f"\n=== lab4: residual (structural-ratio) members on {groups} ({time.ctime()}) ===")
    base, _ = L.run("4|" + "+".join(groups) + "|l1", groups, ov=ov)
    for mem in ("l1_sr", "deep_sr"):
        new, _ = L.run(f"4|{'+'.join(groups)}|{mem}", groups, member=mem, ov=ov if mem == "l1_sr" else None,
                       rounds=SRATIO[mem][2])
        verdict4(f"{mem} vs l1", base, new)


def exp_memdecay(L, groups):
    """Recency weighting (half-life 24) was adopted on l1 only; does it help the other heavy members?"""
    log(f"\n=== lab4: recency on other members, groups {groups} ({time.ctime()}) ===")
    for mem in ("l1_deep", "tweedie", "fair"):
        base, _ = L.run(f"4|{mem}|v5", groups, member=mem)
        new, _ = L.run(f"4|{mem}|v5|decay24", groups, member=mem, ov=dict(decay_hl=24))
        verdict4(f"{mem} decay24", base, new)


STRUCT_VARIANTS = {
    "level24": dict(LEVEL_WIN=24), "level48": dict(LEVEL_WIN=48),
    "sku_terms1": dict(SKU_TERMS=1), "no_oneoff_cap": dict(ONEOFF_CAP=0),
    "fam_macro": dict(SKU_MACRO=False), "season60": dict(SEASON_WIN=60),
}


def exp_structvar(names, groups, ov):
    """Structural-model settings judged by what they do INSIDE LightGBM (l1, 4 TUNE origins): each
    variant rebuilds the feature frames with the changed structural constants."""
    from . import structural as ST
    base_lab = Lab(tunes=TUNES4)
    log(f"\n=== lab4: structural variants judged in LightGBM on {groups} ({time.ctime()}) ===")
    base, _ = base_lab.run("4|sv|base", groups, ov=ov)
    log("  base " + "  ".join(f"{w:.4f}" for w in base))
    del base_lab
    for nm in names:
        old = {k: getattr(ST, k) for k in STRUCT_VARIANTS[nm]}
        for k, v in STRUCT_VARIANTS[nm].items():
            setattr(ST, k, v)
        L2 = Lab(tunes=TUNES4)
        L2.P._struct_cache = {}
        new, _ = L2.run(f"4|sv|{nm}", groups, ov=ov)
        verdict4(nm, base, new)
        for k, v in old.items():
            setattr(ST, k, v)
        del L2


FOUR_TESTS_STRUCT = [
    ("+struct", ["struct"], None),
    ("+struct_core", ["struct_core"], None),
]
FOUR_TESTS = [
    ("+macro_path", ["macro_path"], None),
    ("+macro_lead", ["macro_lead"], None),
    ("+ev_shift", ["ev_shift"], None),
    ("+ev_core", ["ev_core"], None),
    ("+long_lvl", ["long_lvl"], None),
    ("decay_hl24", [], dict(decay_hl=24)),
    ("decay_hl36", [], dict(decay_hl=36)),
]


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "groups"
    if what == "structvar":   # python -m celeris.lab structvar <groups> [names]
        exp_structvar(sys.argv[3].split(",") if len(sys.argv) > 3 else list(STRUCT_VARIANTS),
                      sys.argv[2].split(","), dict(decay_hl=24))
        sys.exit(0)
    L = Lab(tunes=TUNES4 if what in ("four", "forward4", "tune4", "tune4b", "sratio", "memdecay") else None)
    arg = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] else []
    if what == "groups":
        exp_groups(L, arg or None)
    elif what == "forward":
        exp_forward(L, arg)
    elif what == "seeds":   # python -m celeris.lab seeds <groups> hl1,hl2  -> 3-seed means vs no decay
        hls = [int(x) for x in sys.argv[3].split(",")]
        log(f"\n=== lab: recency half-lives, 3 seeds each, groups {arg} ({time.ctime()}) ===")
        res = {}
        for hl in [0, *hls]:
            ws, ps = [], {o: 0.0 for o in TUNES}
            for sd in (SEED, SEED + 7, SEED + 13):
                w, pr = L.run(f"{'+'.join(arg)}|hl{hl}|s{sd}", arg, ov=dict(decay_hl=hl) if hl else None, seed=sd)
                ws.append(w)
                for o in TUNES:
                    ps[o] = ps[o] + pr[o] / 3
            res[hl] = [float(np.mean([w[i] for w in ws])) for i in (0, 1)]
            bag = [wape(L.data[o][1]["d"], ps[o]) for o in TUNES]
            L.res[f"{'+'.join(arg)}|hl{hl}|bag3"] = bag
            log(f"  hl{hl:<3d} mean of 3 seeds 09 {res[hl][0]:.4f} 03 {res[hl][1]:.4f} | 3-seed bag 09 {bag[0]:.4f} 03 {bag[1]:.4f}")
        for hl in hls:
            verdict(f"decay_hl{hl} (3-seed mean)", res[0], res[hl])
            verdict(f"decay_hl{hl} (3-seed bag)", L.res[f"{'+'.join(arg)}|hl0|bag3"], L.res[f"{'+'.join(arg)}|hl{hl}|bag3"])
        L.save()
    elif what == "hband":
        exp_hband(L, arg or ("macro_mom",))
    elif what == "tune4":   # python -m celeris.lab tune4 <groups> [names]
        exp_tune4(L, arg, sys.argv[3].split(",") if len(sys.argv) > 3 and sys.argv[3] else None,
                  dict(decay_hl=24) if len(sys.argv) > 4 and sys.argv[4] == "decay24" else None)
    elif what == "memdecay":
        exp_memdecay(L, arg)
    elif what == "sratio":
        exp_sratio(L, arg, dict(decay_hl=24))
    elif what == "tune4b":
        exp_tune4b(L, arg)
    elif what == "forward4":
        opts = {"long_lvl": (["long_lvl"], None), "ev_core": (["ev_core"], None), "ev_mom": (["ev_mom"], None),
                "decay24": ([], dict(decay_hl=24)), "decay36": ([], dict(decay_hl=36)),
                "cus_cal": (["cus_cal"], None)}
        opts.update({"ev_shift": (["ev_shift"], None), "macro_lead": (["macro_lead"], None),
                     "seas_more": (["seas_more"], None), "intermittent": (["intermittent"], None)})
        start = sys.argv[3].split(",") if len(sys.argv) > 3 else ["macro_mom"]
        exp_forward4(L, {k: v for k, v in opts.items() if not arg or k in arg}, start)
    elif what == "four":   # python -m celeris.lab four [test,...]
        tests = FOUR_TESTS_STRUCT if arg == ["struct"] else [t for t in FOUR_TESTS if not arg or t[0] in arg]
        base_groups = ["macro_mom", "long_lvl"] if arg == ["struct"] else ["macro_mom"]
        exp_four(L, tests, base_groups)
    elif what == "cands":
        exp_cands(L, arg or [*CANDS, "hurdle"])
    elif what == "hurdle":
        exp_hurdle(L, arg)
    elif what == "save":     # python -m celeris.lab save <groups> <tag> [decay_hl]
        ov = dict(decay_hl=int(sys.argv[4])) if len(sys.argv) > 4 else None
        L.run(f"save:{sys.argv[3]}", arg, ov=ov, save=sys.argv[3])
    elif what == "macro":   # fast path: macro_mom (passed), + macro_path, then recency on the best
        log(f"\n=== lab: macro path + recency ({time.ctime()}) ===")
        b0, _ = L.run("base")
        b1, _ = L.run("+macro_mom", ["macro_mom"]); verdict("+macro_mom", b0, b1)
        b2, _ = L.run("+macro_mom+macro_path", ["macro_mom", "macro_path"]); verdict("+macro_path (vs macro_mom)", b1, b2)
        b3, _ = L.run("+macro_path", ["macro_path"]); verdict("+macro_path alone (vs base)", b0, b3)
        cands = {"mom": (["macro_mom"], b1), "mom+path": (["macro_mom", "macro_path"], b2), "path": (["macro_path"], b3)}
        k = min(cands, key=lambda q: sum(cands[q][1])); g, bb = cands[k]
        log(f"  -> best macro set: {k}")
        for hl in (12, 24, 36):
            r, _ = L.run(f"{'+'.join(g)}|decay_hl{hl}", g, ov=dict(decay_hl=hl)); verdict(f"{k} + decay_hl{hl}", bb, r)
    elif what == "params":   # python -m celeris.lab params <groups> [variant,...]
        exp_params(L, arg, sys.argv[3].split(",") if len(sys.argv) > 3 else None, (0.75, 1.0, 1.5))
