"""STEP 09 (optional, any time) - Sanity check of the runs before the analysis.

Checks, from results/runs.jsonl:
  * errors, infeasible runs, missing (instance, algorithm, seed) jobs;
  * stability across seeds (coefficient of variation of the distance);
  * the controlled FR/PR pairs: with our decoder, every route feasible under full
    recharging is feasible under partial recharging with the same distance, so a
    negative PR gain comes from search noise. Small negative gains are expected where the
    true gain is close to zero; only negative gains larger than twice the standard error
    (estimated from the seeds) indicate insufficient convergence.
  * optional: gaps to reference values given in data/reference_schneider.csv
    (columns: instance,vehicles,distance  e.g.  S_c101_21,12,1053.83).
    Use it only as a sanity check: published values may use another objective
    (Schneider et al. minimise vehicles first) or another charging policy.

Usage:  python scripts/09_validate.py            (all instances)
        python scripts/09_validate.py --only S_  (benchmark only)
"""
import json

import numpy as np
import pandas as pd

from _common import parser, banner, config


def main():
    ap = parser(__doc__)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    name, prof = config.get_profile(args.profile)
    banner(f"STEP 09 - validation of runs (profile={name})")
    rows, errors = [], []
    with open(config.RUNS_FILE) as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" in r:
                errors.append(r)
                continue
            r.pop("routes", None); r.pop("trajectory", None)
            rows.append(r)
    df = pd.DataFrame(rows)
    df = df[np.isclose(df.time_limit, prof["time_limit"])]
    if args.only:
        df = df[df.instance.str.startswith(args.only)]
    df = df.drop_duplicates(["instance", "algo", "seed"], keep="last")
    algos = [a for a in config.ALGORITHMS if a in set(df.algo)]
    print(f"runs: {len(df)}   instances: {df.instance.nunique()}   errors: {len(errors)}")
    for e in errors[:5]:
        print(f"   ERROR {e['instance']} {e['algo']} s{e['seed']}: {e['error']}")
    missing = [a for a in config.ALGORITHMS if a not in algos]
    if missing:
        print(f"WARNING - algorithms without any run: {missing}")
    cnt = df.groupby(["instance", "algo"]).seed.nunique().unstack(fill_value=0)
    incomplete = int((cnt.reindex(columns=config.ALGORITHMS, fill_value=0) < len(prof["seeds"])).any(axis=1).sum())
    print(f"instances not yet complete (all algorithms x seeds): {incomplete}")

    print("\n--- per algorithm ---")
    cv = (df.groupby(["instance", "algo"]).distance.std(ddof=0)
          / df.groupby(["instance", "algo"]).distance.mean() * 100).groupby("algo").mean()
    summ = df.groupby("algo").agg(runs=("seed", "size"), feasible=("feasible", "mean"),
                                  vehicles=("n_vehicles", "mean"), stations=("n_station_visits", "mean"),
                                  iterations=("iterations", "median"))
    summ["cv_seeds_%"] = cv
    print(summ.reindex(algos).round(3).to_string())

    feas = df[df.feasible]
    mean = feas.groupby(["instance", "algo"]).distance.mean().unstack()
    sd = feas.groupby(["instance", "algo"]).distance.std(ddof=1).unstack()
    nn = feas.groupby(["instance", "algo"]).distance.size().unstack()
    for label, (fr, pr) in (("MAIN", config.PR_PAIR), ("ROBUSTNESS", config.PR_PAIR_ROBUST)):
        if fr in mean and pr in mean:
            g = (100 * (mean[fr] - mean[pr]) / mean[fr]).dropna()
            # standard error of the gain from the seed-to-seed variability of both algorithms
            se = (100 * np.sqrt(sd[fr] ** 2 / nn[fr] + sd[pr] ** 2 / nn[pr]) / mean[fr]).reindex(g.index)
            sig_neg = (g < -2 * se) & se.notna()
            print(f"\n--- PR gain, {label} pair {fr} -> {pr} ---")
            print(f"median {g.median():.2f} %   mean {g.mean():.2f} %   > 1 %: {(g > 1).mean()*100:.1f} %   "
                  f"negative: {(g < 0).mean()*100:.1f} % ({(g < 0).sum()}/{len(g)}), "
                  f"most negative {g.min():.2f} %")
            print(f"   typical noise (median standard error of the gain): {se.median():.2f} %")
            print(f"   negative gains larger than the noise (gain < -2 SE): {int(sig_neg.sum())}/{len(g)}")
            if sig_neg.mean() > 0.05:
                print("   WARNING - some negative gains exceed the seed noise: the search has not converged "
                      "on these instances (increase the budget).")
                print("   instances:", ", ".join(g[sig_neg].index[:10]))
            else:
                print("   OK - negative gains are within the noise (true gain close to zero on those instances).")

    ref_path = config.DATA / "reference_schneider.csv"
    if ref_path.exists():
        ref = pd.read_csv(ref_path).set_index("instance")
        common = mean.index.intersection(ref.index)
        if len(common):
            print(f"\n--- gap of mean distance to data/reference_schneider.csv ({len(common)} instances) ---")
            veh = df.groupby(["instance", "algo"]).n_vehicles.mean().unstack()
            out = pd.DataFrame({a: 100 * (mean.loc[common, a] - ref.loc[common, "distance"]) / ref.loc[common, "distance"]
                                for a in algos})
            dv = pd.DataFrame({a: veh.loc[common, a] - ref.loc[common, "vehicles"] for a in algos})
            print(pd.DataFrame({"gap_mean_%": out.mean(), "gap_median_%": out.median(),
                                "extra_vehicles": dv.mean()}).round(2).to_string())
            print("   (reference uses vehicles-first objective: with more vehicles our distances can be lower)")


if __name__ == "__main__":
    main()
