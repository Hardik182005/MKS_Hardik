"""One-command pipeline.

    python run_pipeline.py            # clean -> demand -> drivers -> forecast -> report
    python run_pipeline.py --select   # also re-run the full model-selection protocol first (hours)

Model selection (src/celeris/experiments.py) writes its frozen choices to
outputs/experiments/*.json; the forecast step reads them, so the default run
reproduces the submission in minutes without repeating the search.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
os.environ.setdefault("PYTHONWARNINGS", "ignore")
import warnings  # noqa: E402

warnings.filterwarnings("ignore")

from celeris import clean, demand, drivers, forecast, report  # noqa: E402


def step(name, fn):
    t = time.time()
    print(f"\n>>> {name}", flush=True)
    out = fn()
    print(f"<<< {name} done in {time.time() - t:.0f}s", flush=True)
    return out


def main():
    step("1 clean raw files", clean.run)
    step("2 reconstruct unconstrained demand + anomaly register", demand.run)
    step("3 drivers: macro lead/lag, EV shift, intermittency", drivers.run)
    if "--select" in sys.argv:
        from celeris import experiments
        from celeris import guardrail
        step("4 model selection (ablation, search, rounds, blend, holdouts)", experiments.main)
        step("4b out-of-distribution guardrails (fit on TUNE, scored on holdout)", guardrail.calibrate)
    step("5 final ensemble forecast + business rules + submission", forecast.run)
    step("6 report tables for the dashboard", report.run)
    print("\nSubmission: outputs/submission.csv   Dashboard: python dashboard/app.py")


if __name__ == "__main__":
    main()
