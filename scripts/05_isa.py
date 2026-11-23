"""STEP 05 - Instance Space Analysis (PRELIM, SIFTED, PILOT, CLOISTER, TRACE, PYTHIA).

Uses only instances for which every algorithm has been run on every seed, so it can be
executed on a partial campaign (re-run it once more runs are available).
Outputs go to results/isa/ ; results/performance.csv holds the aggregated performance.
"""
import json

import numpy as np
import pandas as pd

from _common import parser, banner, config

from evrpisa import isa
from evrpisa.features import ALL_FEATURES
from evrpisa.perf import load_runs, performance_table, wide


def main():
    ap = parser(__doc__)
    args = ap.parse_args()
    name, prof = config.get_profile(args.profile)
    banner(f"STEP 05 - instance space analysis (profile={name})")
    config.ISA_DIR.mkdir(parents=True, exist_ok=True)
    algos = config.ALGORITHMS
    runs = load_runs(config.RUNS_FILE, prof["time_limit"])
    bks_path = config.DATA / "bks.csv"
    bks = pd.read_csv(bks_path) if bks_path.exists() else None
    perf = performance_table(runs, algos, prof["seeds"], prof["time_limit"], bks)
    perf.to_csv(config.PERF_FILE, index=False)
    gap = wide(perf, "gap")
    feat = pd.read_csv(config.FEATURES_FILE).drop_duplicates("instance", keep="last").set_index("instance")
    # drop constant features (no information)
    usable = [f for f in ALL_FEATURES if feat.loc[gap.index.intersection(feat.index), f].std() > 1e-12]
    dropped = sorted(set(ALL_FEATURES) - set(usable))
    print(f"instances with complete results: {len(gap)}   features: {len(usable)} "
          f"(constant, dropped: {dropped})")
    if len(gap) < 10:
        raise SystemExit("Not enough complete instances yet (need >= 10). Run step 04 longer.")

    # ---------------- PRELIM + SIFTED --------------------------------------
    pre_all = isa.prelim(feat, gap, usable, algos, config.GOOD_THRESHOLD)
    selected, sift_table = isa.sifted(pre_all, config.N_SELECTED_FEATURES, config.MIN_ABS_CORR)
    sift_table.to_csv(config.ISA_DIR / "sifted_correlations.csv")
    print("selected features:", selected)
    pre = isa.prelim(feat, gap, selected, algos, config.GOOD_THRESHOLD)

    # ---------------- PILOT -------------------------------------------------
    pil = isa.pilot(pre.X, pre.Y, config.PILOT_RESTARTS, config.RANDOM_STATE)
    print(f"PILOT: R2(features)={pil.r2_features:.3f}  R2(performance)={pil.r2_perf:.3f}")

    # ---------------- CLOISTER ---------------------------------------------
    boundary = isa.cloister(pre.X, pil.A, config.CLOISTER_CORR)
    b_area = isa.polygon_area(boundary)

    # ---------------- TRACE -------------------------------------------------
    best_idx = np.argmin(pre.gap, axis=1)
    fps = []
    for j, a in enumerate(algos):
        for kind, lab in (("good", pre.good[:, j]), ("best", best_idx == j)):
            fp = isa.trace(pil.Z, lab, b_area, config.FOOTPRINT_PURITY, a, kind)
            fps.append(fp)
    fp_df = pd.DataFrame([{"algo": f.algo, "kind": f.kind, "area": f.area, "density": f.density,
                           "purity": f.purity, "n_polygons": len(f.polygons)} for f in fps])
    fp_df.to_csv(config.ISA_DIR / "footprints.csv", index=False)
    print(fp_df.round(3).to_string(index=False))

    # ---------------- PYTHIA ------------------------------------------------
    py_df, proba, sel = isa.pythia(pil.Z, pre.good, pre.gap, algos, config.CV_FOLDS, config.RANDOM_STATE)
    py_df.to_csv(config.ISA_DIR / "pythia.csv", index=False)
    print(py_df.round(3).to_string(index=False))

    # ---------------- save -------------------------------------------------
    src = perf.drop_duplicates("instance").set_index("instance").source
    coords = pd.DataFrame({"instance": pre.instances, "source": src.reindex(pre.instances).values,
                           "z1": pil.Z[:, 0], "z2": pil.Z[:, 1],
                           "best_algo": [algos[k] for k in best_idx],
                           "svm_selected": [algos[k] for k in sel]})
    for j, a in enumerate(algos):
        coords[f"gap_{a}"] = pre.gap[:, j]
        coords[f"good_{a}"] = pre.good[:, j]
        coords[f"proba_{a}"] = proba[:, j]
    coords = coords.join(feat[usable], on="instance")
    coords.to_csv(config.ISA_DIR / "coordinates.csv", index=False)
    model = {"selected_features": selected, "usable_features": usable, "A": pil.A.tolist(),
             "B": pil.B.tolist(), "C": pil.C.tolist(), "r2_features": pil.r2_features,
             "r2_perf": pil.r2_perf, "boundary": boundary.tolist(), "boundary_area": b_area,
             "footprints": [{"algo": f.algo, "kind": f.kind, "polygons": [p.tolist() for p in f.polygons]}
                            for f in fps],
             "prelim_bounds": [pre.bounds[0].tolist(), pre.bounds[1].tolist()],
             "yeo_johnson_lambdas": pre.transformer.lambdas_.tolist(),
             "yeo_johnson_means": pre.transformer._scaler.mean_.tolist(),
             "yeo_johnson_scales": pre.transformer._scaler.scale_.tolist(),
             "n_instances": len(pre.instances), "good_threshold": config.GOOD_THRESHOLD}
    (config.ISA_DIR / "model.json").write_text(json.dumps(model))
    # MATILDA-compatible metadata (to cross-check with the reference toolkit)
    meta = pd.DataFrame({"Instances": pre.instances, "Source": src.reindex(pre.instances).values})
    for f in usable:
        meta[f"feature_{f}"] = feat.loc[pre.instances, f].values
    for j, a in enumerate(algos):
        meta[f"algo_{a}"] = pre.gap[:, j]
    meta.to_csv(config.ISA_DIR / "metadata_matilda.csv", index=False)
    print(f"saved to {config.ISA_DIR}")


if __name__ == "__main__":
    main()
