"""Blend-member selection by cross-origin validation (TUNE origins only).

Candidates that won at one TUNE origin and lost at the other (recency weighting, EV-shift inputs,
long levels, a hurdle model ...) fail as replacements but may still add to the blend, because
they err differently. Greedy forward selection: starting from the six frozen members, add the
candidate whose inclusion lowers the cross-origin blend WAPE the most - weights fitted on
2023-09 and scored on 2023-03, and the other way round - and only if it gains >= MIN_GAIN in
BOTH directions. Repeat until none passes.

    python -m celeris.blendsel [cand,...]     # reads outputs/cache/cand_<name>_<origin>.parquet
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from .config import OUT
from .lab import MIN_GAIN, TUNES, log
from .models import MEMBERS, apply_blend, blend_weights, selection_rows, wape

EXP = OUT / "experiments"


def load(cands):
    frames = {}
    for o, f in zip(TUNES, ("tune_preds.parquet", "tune2_preds.parquet")):
        t = selection_rows(pd.read_parquet(EXP / f))
        for c in cands:
            p = pd.read_parquet(OUT / "cache" / f"cand_{c}_{o}.parquet")[["row", "tau", "p"]].rename(columns={"p": c})
            t = t.merge(p, on=["row", "tau"], how="left")
            assert t[c].notna().all(), f"{c} misses rows at {o}"
        frames[o] = t
    return frames


def cv(frames, names):
    a, b = frames[TUNES[0]], frames[TUNES[1]]
    out = []
    for src, dst in ((a, b), (b, a)):
        w, _ = blend_weights({k: src[k].values for k in names}, src["d"].values, src["tau"].values)
        out.append(wape(dst["d"], apply_blend(dst, dst["h"].values, {"weights": w})))
    return out   # [score on 2023-03, score on 2023-09]


def run(cands):
    frames = load(cands)
    cur = list(MEMBERS)
    base = cv(frames, cur)
    log(f"\n=== blendsel: members {cur} -> fit 09 score 03 {base[0]:.4f} | fit 03 score 09 {base[1]:.4f} ===")
    for c in cands:
        log(f"  single {c:10s} 09 {wape(frames[TUNES[0]]['d'], frames[TUNES[0]][c]):.4f}  "
            f"03 {wape(frames[TUNES[1]]['d'], frames[TUNES[1]][c]):.4f}")
    left = list(cands)
    while left:
        trial = {c: cv(frames, [*cur, c]) for c in left}
        for c, r in trial.items():
            ok = all(b - x >= MIN_GAIN for b, x in zip(base, r))
            log(f"  + {c:10s} ->03 {r[0]:.4f} ({base[0] - r[0]:+.4f})  ->09 {r[1]:.4f} ({base[1] - r[1]:+.4f})  "
                f"{'PASS' if ok else 'fail'}")
        ok = {c: r for c, r in trial.items() if all(b - x >= MIN_GAIN for b, x in zip(base, r))}
        if not ok:
            break
        c = min(ok, key=lambda k: sum(ok[k]))
        cur.append(c)
        left.remove(c)
        base = ok[c]
        log(f"  -> add {c}: {cur}")
    both = pd.concat([frames[o] for o in TUNES], ignore_index=True)
    w, fw = blend_weights({k: both[k].values for k in cur}, both["d"].values, both["tau"].values)
    log(f"  => members {cur}; weights on both origins {json.dumps({k: round(v, 3) for k, v in w.items()})} "
        f"(in-sample {fw:.4f})")
    json.dump(dict(members=cur, cv=base, weights=w), open(EXP / "blendsel.json", "w"), indent=1)
    return cur


if __name__ == "__main__":
    run(sys.argv[1].split(",") if len(sys.argv) > 1 else
        ["l1_r24", "l1_r12", "l1_ev", "l1_long", "l1_cal", "tw_r24", "deep_r24", "hurdle"])
