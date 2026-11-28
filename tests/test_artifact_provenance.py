"""Artifact provenance: the blend weights shipped in rounds_weights.json must be reproducible
from the two TUNE prediction files restricted to selection rows (target month <= SELECT_LAST).
If weights were ever fitted with holdout rows, by hand-editing or by a stale file, this fails.
Idea: leakage audits should check the artefacts that are shipped, not only the code -
Kapoor & Narayanan 2023, https://arxiv.org/abs/2207.07048 (leakage found in 294 papers, 17 fields)."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
EXP = ROOT / "outputs/experiments"
pytestmark = pytest.mark.skipif(not (EXP / "tune2_preds.parquet").exists(), reason="run experiments first")


def test_shipped_blend_weights_come_from_tune_rows_only():
    from celeris.models import MEMBERS, blend_weights, selection_rows
    rw = json.loads((EXP / "rounds_weights.json").read_text())
    if rw.get("blend_scheme", "global") != "global":
        pytest.skip("per-horizon scheme: weights_h checked by the runtime guard")
    t1, t2 = (selection_rows(pd.read_parquet(EXP / f)) for f in ("tune_preds.parquet", "tune2_preds.parquet"))
    both = pd.concat([t1[["d", "tau", *MEMBERS]], t2[["d", "tau", *MEMBERS]]], ignore_index=True)
    w, _ = blend_weights({k: both[k].values for k in MEMBERS}, both["d"].values, both["tau"].values)
    diff = max(abs(w[k] - rw["weights"][k]) for k in MEMBERS)
    assert diff < 1e-9, f"shipped blend weights differ from TUNE-only refit by {diff:.2e}"
