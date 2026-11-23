"""STEP 00 - Check the environment and run a 3-second sanity test of the four algorithms."""
import importlib
import os
import sys
import time

from _common import banner

from evrpisa.algorithms import run_algorithm
from evrpisa.features import compute_features
from evrpisa.generator import generate, latin_hypercube


def main():
    banner("STEP 00 - environment check")
    print(f"Python {sys.version.split()[0]}  |  CPU cores: {os.cpu_count()}")
    for mod in ("numpy", "scipy", "pandas", "sklearn", "matplotlib"):
        m = importlib.import_module(mod)
        print(f"  {mod:<11} {m.__version__}")
    theta = latin_hypercube(1, seed=0)[0]
    inst = generate(theta, 50, seed=0, name="check")
    f = compute_features(inst)
    print(f"generated test instance: {len(inst.customers)} customers, {len(inst.stations)} stations, "
          f"{len(f)} features")
    for algo in ("ALNS-FR", "ALNS-PR", "SISR-PR", "ILS-PR"):
        t = time.time()
        r = run_algorithm(inst, algo, seed=1, time_limit=3.0)
        assert r["feasible"], f"{algo} returned an infeasible solution"
        el = time.time() - t
        print(f"  {algo:<8} cost={r['cost']:9.2f} vehicles={r['n_vehicles']:2d} "
              f"stations={r['n_station_visits']:2d} iterations={r['iterations']:5d} "
              f"work units/s={r['work'] / el:8.0f} ({el:.1f}s)")
    print("All good. Reference speed on a typical laptop core: about 100k-130k work units/s for every algorithm.\n"
          "If your values drop strongly from the first to the last line, your CPU is throttling\n"
          "(plug the laptop in, use the 'Best performance' power mode). Results stay valid because\n"
          "the budget is a number of work units, but the campaign will take longer.")


if __name__ == "__main__":
    main()
