"""Central configuration of the experimental pipeline.

Choose a profile with `--profile` on any script (or the EVRP_PROFILE environment
variable). The profile used for the first experiment run is stored in
results/profile.txt and re-used afterwards, so that results are never mixed.

    smoke  : a few minutes, only to check that everything runs
    pilot  : ~1-2 nights on a laptop with 4-8 cores; enough for a first draft
    full   : the protocol reported in the paper (several nights / a small cluster)
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SCHNEIDER_DIR = DATA / "schneider"          # put the original .txt files here
INSTANCE_DIR = DATA / "instances"           # unified JSON instances (all sources)
RESULTS = ROOT / os.environ.get("EVRP_RESULTS", "results")   # override: $env:EVRP_RESULTS="results_hier"
ISA_DIR = RESULTS / "isa"
FIG_DIR = RESULTS / "figures"
RUNS_FILE = RESULTS / "runs.jsonl"
FEATURES_FILE = RESULTS / "features.csv"
PERF_FILE = RESULTS / "performance.csv"
PROFILE_FILE = RESULTS / "profile.txt"
STATE_FILE = RESULTS / "pipeline_state.json"

# Folder of the LaTeX project: numbers and figures are copied there so that the
# article updates itself (red provisional values become black real values).
PAPER_DIR = Path(os.environ.get("EVRP_PAPER_DIR", ROOT.parent / "paper_evrp_isa"))

ALGORITHMS = ["ALNS-FR", "ALNS-PR", "SISR-FR", "SISR-PR", "ILS-PR"]
# controlled pairs (same algorithm, only the charging policy differs)
PR_PAIR = ("SISR-FR", "SISR-PR")          # main measure of the partial-recharging gain (H3)
PR_PAIR_ROBUST = ("ALNS-FR", "ALNS-PR")   # robustness check

PROFILES = {
    # budget: work units per run (the stopping rule, see Evaluator.work); about 120 000 units
    #         per CPU-second on a typical laptop core, i.e. pilot ~ 10 s, full ~ 40 s per run.
    # time_limit: safety cap in CPU seconds (should never be reached)
    "smoke": dict(n_generated=16, n_customers=40, budget=150_000, time_limit=60.0, seeds=[1],
                  max_schneider=6, n_evolved=4),
    "pilot": dict(n_generated=150, n_customers=100, budget=1_200_000, time_limit=300.0, seeds=[1, 2, 3],
                  max_schneider=None, n_evolved=40),
    # full = CONFIRMATORY campaign: new instances (other Latin-hypercube design, lhs_offset=1),
    # stored in data/instances_full/, never seen during the pilot (exploratory) campaign.
    "full": dict(n_generated=300, n_customers=100, budget=2_400_000, time_limit=900.0,
                 seeds=[1, 2, 3, 4, 5], max_schneider=None, n_evolved=60, lhs_offset=1),
    # robustness (critique m3): hierarchical objective of Schneider et al. (vehicles first,
    # then distance) on the 56 benchmark instances, controlled SISR pair only.
    "hier": dict(n_generated=0, n_customers=100, budget=2_400_000, time_limit=900.0,
                 seeds=[1, 2, 3], max_schneider=None, n_evolved=0, F=10_000.0,
                 algos=["SISR-FR", "SISR-PR"]),
}

# Objective: total distance + F * number of vehicles (F = 0 -> distance only)
FIXED_VEHICLE_COST = 0.0
# Decoder used in the campaigns: 1 = greedy station placement. Version 2 (DP placement under
# full recharging) is evaluated separately by scripts/11_decoder_check.py (revision, M2).
DECODER_VERSION = 1

# Instance space analysis
GOOD_THRESHOLD = 1.0        # an algorithm is "good" on an instance if its gap <= 1 %
N_SELECTED_FEATURES = 8     # target number of features kept by SIFTED
MIN_ABS_CORR = 0.3          # SIFTED: minimum |correlation| with at least one performance
PILOT_RESTARTS = 30
CLOISTER_CORR = 0.5         # CLOISTER: correlation threshold for boundary corners
GRID_CELLS = 20             # occupancy grid (coverage measures, H1)
FOOTPRINT_PURITY = 0.55     # TRACE: minimum purity of a footprint polygon
CV_FOLDS = 10
BOOTSTRAP = 2000
ALPHA = 0.05
PR_GAIN_THRESHOLD = 1.0     # H3: "material" PR gain (%)
PR_NULL_THRESHOLD = 0.5     # H3: "quasi-null" PR gain (%)
RANDOM_STATE = 2026

# H3' - refined hypothesis derived from the PILOT (exploratory) campaign and frozen on
# 2026-11-04, BEFORE the full campaign. It is tested only on instances never seen in the
# pilot (generated + evolved instances of the full campaign).
H3_CONFIRM_RULE = {"autonomy_depot": ("<=", 1.02), "time_energy_coupling": (">=", 0.16)}
H3_CONFIRM_MIN_A12 = 0.64            # at least a medium effect
CONFIRM_PROFILES = ("full",)         # profiles in which H3' is confirmatory
SENSITIVITY_THRESHOLDS = (0.5, 1.0, 2.0)   # "good" thresholds for the sensitivity analysis


def instance_dir(name: str) -> Path:
    """One instance folder per profile (the pilot keeps the historical data/instances)."""
    return DATA / ("instances" if name in ("pilot",) else f"instances_{name}")


def get_profile(cli_value: str | None = None) -> tuple[str, dict]:
    if PROFILE_FILE.exists():
        stored = PROFILE_FILE.read_text().strip()
        if cli_value and cli_value != stored:
            raise SystemExit(f"results/ already contains a '{stored}' run. Use another results "
                             f"folder or delete results/ to switch to '{cli_value}'.")
        name = stored
    else:
        name = cli_value or os.environ.get("EVRP_PROFILE", "pilot")
    if name not in PROFILES:
        raise SystemExit(f"Unknown profile {name}; choose among {list(PROFILES)}")
    global INSTANCE_DIR
    INSTANCE_DIR = instance_dir(name)
    return name, PROFILES[name]


def lock_profile(name: str) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    if not PROFILE_FILE.exists():
        PROFILE_FILE.write_text(name)
