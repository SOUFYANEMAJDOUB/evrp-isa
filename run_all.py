"""Run the whole pipeline step by step, with a resumable state.

    python run_all.py --profile pilot        # first launch (the profile is then locked)
    python run_all.py                        # resume where it stopped
    python run_all.py --status               # show what is done
    python run_all.py --redo 05a             # mark a step as not done (it will run again)
    python run_all.py --until 05a            # stop after a given step
    python run_all.py --skip-evolution       # do not run phase 2 (evolved instances)

Every step is itself resumable (step 04 skips finished jobs), so you can stop at any time
(Ctrl+C, laptop shutdown) and relaunch: the completed steps are not repeated.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import config

S = Path(__file__).resolve().parent / "scripts"
STEPS = [
    ("01", "01_prepare_instances.py", "Convert Schneider instances"),
    ("02", "02_generate_instances.py", "Generate instances (Latin hypercube)"),
    ("03a", "03_compute_features.py", "Features"),
    ("04a", "04_run_experiments.py", "Run the portfolio (long)"),
    ("05a", "05_isa.py", "Instance space analysis (first pass)"),
    ("07", "07_evolve_instances.py", "Evolve instances into empty regions"),
    ("03b", "03_compute_features.py", "Features of evolved instances"),
    ("04b", "04_run_experiments.py", "Run the portfolio on evolved instances"),
    ("05b", "05_isa.py", "Instance space analysis (final)"),
    ("06", "06_hypotheses.py", "Test H1-H4, write report + LaTeX macros"),
    ("08", "08_figures.py", "Figures"),
]
PHASE2 = {"07", "03b", "04b", "05b"}


def load_state():
    if config.STATE_FILE.exists():
        return json.loads(config.STATE_FILE.read_text())
    return {"done": []}


def save_state(st):
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    config.STATE_FILE.write_text(json.dumps(st, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--redo", nargs="*", default=[])
    ap.add_argument("--until", default=None)
    ap.add_argument("--skip-evolution", action="store_true")
    ap.add_argument("--workers", default=None, help="passed to step 04")
    args = ap.parse_args()
    name, _ = config.get_profile(args.profile)
    config.lock_profile(name)
    st = load_state()
    for r in args.redo:
        if r in st["done"]:
            st["done"].remove(r)
    save_state(st)
    if args.status:
        print(f"profile: {name}")
        for sid, _, desc in STEPS:
            print(f"  [{'x' if sid in st['done'] else ' '}] {sid:4s} {desc}")
        return
    for sid, script, desc in STEPS:
        if sid in st["done"]:
            continue
        if args.skip_evolution and sid in PHASE2:
            continue
        print(f"\n>>> step {sid}: {desc}", flush=True)
        cmd = [sys.executable, str(S / script), "--profile", name]
        if script.startswith("04") and args.workers:
            cmd += ["--workers", str(args.workers)]
        t0 = time.time()
        try:
            rc = subprocess.call(cmd)
        except KeyboardInterrupt:
            rc = 130
        if rc != 0:
            print(f"\nStep {sid} stopped (code {rc}). Relaunch `python run_all.py` to resume.")
            sys.exit(rc)
        st["done"].append(sid)
        save_state(st)
        print(f"<<< step {sid} finished in {(time.time() - t0) / 60:.1f} min")
        if args.until and sid == args.until:
            print(f"\nStopped after step {sid} as requested (--until).")
            return
    print("\nPipeline finished. Answers to the hypotheses: results/hypotheses.md")


if __name__ == "__main__":
    main()
