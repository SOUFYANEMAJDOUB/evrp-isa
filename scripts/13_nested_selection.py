"""STEP 13 (revision) - algorithm selection with feature selection nested in cross-validation.

Reviewer 2: SIFTED uses algorithm performance to choose the features, so it must be fitted
on the training part of each outer fold only. For each of the 10 outer folds, PRELIM,
SIFTED and PILOT are fitted on the training instances; the held-out instances are then
transformed and projected with the training transforms. Two selectors are evaluated
out of fold: random forests on the selected features, and calibrated SVMs in the 2-D
space (PYTHIA). Writes results/nested_selection.json.
"""
import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.svm import SVC

from _common import parser, banner, config

from evrpisa import isa
from evrpisa.features import ALL_FEATURES
from evrpisa.stats import wilcoxon_paired


def transform(pre, feat_te):
    lo, hi = pre.bounds
    F = np.clip(feat_te[pre.features].astype(float).to_numpy(), lo, hi)
    return pre.transformer.transform(F)


def main():
    ap = parser(__doc__)
    ap.add_argument("--threshold", type=float, default=config.GOOD_THRESHOLD)
    args = ap.parse_args()
    name, prof = config.get_profile(args.profile)
    banner(f"STEP 13 - nested algorithm selection (threshold {args.threshold} %)")
    algos = config.ALGORITHMS
    coords = pd.read_csv(config.ISA_DIR / "coordinates.csv").set_index("instance")
    feat = pd.read_csv(config.FEATURES_FILE).drop_duplicates("instance", keep="last").set_index("instance")
    gap = coords[[f"gap_{a}" for a in algos]].copy()
    gap.columns = algos
    idx = gap.index.intersection(feat.index)
    gap, feat = gap.loc[idx], feat.loc[idx]
    usable = [f for f in ALL_FEATURES if feat[f].std() > 1e-12]
    G = gap.to_numpy(float)
    N, a = G.shape
    g_rf, g_svm, g_sbs = np.zeros(N), np.zeros(N), np.zeros(N)
    chosen = []
    for k, (tr, te) in enumerate(KFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE).split(G)):
        gtr = gap.iloc[tr]
        pre_all = isa.prelim(feat.iloc[tr], gtr, usable, algos, args.threshold)
        sel, _ = isa.sifted(pre_all, config.N_SELECTED_FEATURES, config.MIN_ABS_CORR)
        chosen.append(sel)
        pre = isa.prelim(feat.iloc[tr], gtr, sel, algos, args.threshold)
        pil = isa.pilot(pre.X, pre.Y, config.PILOT_RESTARTS, config.RANDOM_STATE)
        Xte = transform(pre, feat.iloc[te])
        Zte = Xte @ pil.A.T
        Ztr = pil.Z
        sbs = int(np.argmin(G[tr].mean(0)))
        p_rf = np.zeros((len(te), a)); p_svm = np.zeros((len(te), a))
        Rtr, Rte = feat.iloc[tr][sel].to_numpy(float), feat.iloc[te][sel].to_numpy(float)
        for j in range(a):
            y = (G[tr, j] <= args.threshold).astype(int)
            if y.min() == y.max():
                p_rf[:, j] = p_svm[:, j] = y.mean(); continue
            rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                        n_jobs=-1, random_state=config.RANDOM_STATE).fit(Rtr, y)
            p_rf[:, j] = rf.predict_proba(Rte)[:, 1]
            inner = max(2, min(3, int(np.bincount(y).min())))
            gs = GridSearchCV(SVC(kernel="rbf", class_weight="balanced"),
                              {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.1, 1.0]},
                              cv=inner, scoring="balanced_accuracy").fit(Ztr, y)
            cal = CalibratedClassifierCV(clone(gs.best_estimator_), method="sigmoid", cv=inner,
                                         ensemble=False).fit(Ztr, y)
            p_svm[:, j] = cal.predict_proba(Zte)[:, 1]
        bias = 1e-6 * (np.arange(a) == sbs)
        g_rf[te] = G[te, np.argmax(p_rf + bias, 1)]
        g_svm[te] = G[te, np.argmax(p_svm + bias, 1)]
        g_sbs[te] = G[te, sbs]
        print(f"  fold {k+1}: features {sel}", flush=True)
    vbs = G.min(1)
    out = {"threshold": args.threshold, "gap_sbs": g_sbs.mean(), "gap_vbs": vbs.mean(),
           "gap_rf": g_rf.mean(), "gap_svm": g_svm.mean(),
           "wilcoxon_rf": wilcoxon_paired(g_rf, g_sbs, alternative="less"),
           "wilcoxon_svm": wilcoxon_paired(g_svm, g_sbs, alternative="less"),
           "feature_frequency": pd.Series([f for s in chosen for f in s]).value_counts().to_dict()}
    (config.RESULTS / f"nested_selection_{args.threshold:g}.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
