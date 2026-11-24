"""Paths and constants shared by every pipeline step."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "outputs"
CACHE = OUT / "cache"

REGIONS = [
    "North America", "Europe", "Asia Pacific", "India",
    "Latin America", "Middle East & Africa",
]
CHANNELS = ["Direct OEM", "Tier-1 Distributor", "Aftermarket", "Export"]

HIST_START = "2019-01"
HIST_END = "2026-10"
FC_START = "2026-11"
FC_END = "2028-05"
HORIZON = 19

SEED = 42


def ensure_dirs():
    for p in (CLEAN, OUT, CACHE, OUT / "figures"):
        p.mkdir(parents=True, exist_ok=True)
