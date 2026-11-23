"""STEP 06 - Test the research hypotheses H1-H4 and write the answers.

Outputs
  results/hypotheses.md     human-readable report (answers to the research questions)
  results/hypotheses.json   all numbers
  results/latex/*.tex       LaTeX tables + paper_macros.tex (values used in the article)
  -> copied to <PAPER_DIR>/generated/ so that the article updates itself.

Hypotheses (pre-registered in the article):
  H1  The Schneider et al. (2014) benchmark covers a restricted region of the instance space.
  H2  Energy features explain performance beyond classic VRPTW features.
  H3  The benefit of partial recharging is concentrated in a region with strong time-energy
      coupling and tight time windows, and is quasi-null elsewhere.
  H4  A feature-based selector outperforms the single best algorithm.
"""
import json
import re
import shutil

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from scipy import stats as sps
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import KFold, StratifiedKFold, RepeatedKFold
from sklearn.tree import DecisionTreeClassifier, export_text

from _common import parser, banner, config

from evrpisa import isa
from evrpisa.features import CLASSIC, ENERGY
from evrpisa.stats import (a12, a12_label, wilcoxon_paired, holm, friedman,
                           corrected_resampled_ttest, energy_distance_test, bootstrap_ci)

ALGO_KEY = {"ALNS-FR": "ALNSFR", "ALNS-PR": "ALNSPR", "SISR-FR": "SISRFR", "SISR-PR": "SISRPR", "ILS-PR": "ILSPR"}
FEATURE_TEX = {f: f.replace("_", r"\_") for f in CLASSIC + ENERGY}


def fmt(x, nd=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:.{nd}f}"


def pm(p):
    """p-value macro for use after `$p` in math mode: '=0.032' or '{<}0.001'."""
    if p is None or not np.isfinite(p):
        return "=\\text{n/a}"
    return "{<}0.001" if p < 0.001 else f"={p:.3f}"


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "n/a"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


class Out:
    def __init__(self):
        self.macros = {}
        self.data = {}
        self.md = []

    def m(self, key, value):
        self.macros[key] = value

    def line(self, s=""):
        self.md.append(s)


# ---------------------------------------------------------------------------
def overall(coords, algos, o):
    G = coords[[f"gap_{a}" for a in algos]].to_numpy()
    fr = friedman(G)
    o.data["overall"] = {"friedman": fr, "mean_gap": dict(zip(algos, G.mean(0).tolist()))}
    o.m("nInstances", str(len(coords)))
    o.m("friedmanChi", fmt(fr["chi2"], 1)); o.m("friedmanP", pm(fr["p"]))
    sbs = algos[int(np.argmin(G.mean(0)))]
    o.m("sbsAlgo", sbs)
    rows = []
    pairs, pv = [], []
    for i in range(len(algos)):
        for j in range(i + 1, len(algos)):
            w = wilcoxon_paired(G[:, i], G[:, j])
            pairs.append((algos[i], algos[j], w, a12(G[:, i], G[:, j]))); pv.append(w["p"])
    adj = holm(pv)
    for k, a in enumerate(algos):
        o.m(f"meanGap{ALGO_KEY[a]}", fmt(G[:, k].mean()))
        o.m(f"shareGood{ALGO_KEY[a]}", fmt(100 * (G[:, k] <= config.GOOD_THRESHOLD).mean(), 1))
        o.m(f"shareBest{ALGO_KEY[a]}", fmt(100 * (np.argmin(G, 1) == k).mean(), 1))
        rows.append(f"{a} & {G[:, k].mean():.2f} & {np.median(G[:, k]):.2f} & "
                    f"{100 * (G[:, k] <= config.GOOD_THRESHOLD).mean():.1f} & "
                    f"{100 * (np.argmin(G, 1) == k).mean():.1f} & {fr['mean_ranks'][k]:.2f} \\\\")
    tab = ["\\begin{tabular}{lrrrrr}", "\\toprule",
           "Algorithm & Mean gap (\\%) & Median gap (\\%) & Good (\\%) & Best (\\%) & Mean rank \\\\",
           "\\midrule", *rows, "\\bottomrule", "\\end{tabular}"]
    ptab = ["\\begin{tabular}{llrrrl}", "\\toprule",
            "A & B & $W$ & $p_{\\text{Holm}}$ & $\\hat{A}_{12}$ & Effect \\\\", "\\midrule"]
    for (a, b, w, e), pa in zip(pairs, adj):
        ptab.append(f"{a} & {b} & {fmt(w['W'],0)} & {fmt_p(pa)} & {e:.2f} & {a12_label(e)} \\\\")
    ptab += ["\\bottomrule", "\\end{tabular}"]
    o.data["tables"] = {"overall": "\n".join(tab), "pairwise": "\n".join(ptab)}
    o.line("## Comparaison globale du portefeuille")
    o.line(f"Friedman chi2 = {fr['chi2']:.2f}, p = {fmt_p(fr['p'])}. Meilleur algorithme unique (SBS) : **{sbs}**.")
    for k, a in enumerate(algos):
        o.line(f"- {a}: écart moyen {G[:, k].mean():.2f} %, bon sur {100*(G[:, k]<=config.GOOD_THRESHOLD).mean():.1f} % des instances, rang moyen {fr['mean_ranks'][k]:.2f}")
    o.line()


# ---------------------------------------------------------------------------
def h1(coords, model, o):
    o.line("## H1 - Représentativité du benchmark de Schneider et al. (2014)")
    S = coords[coords.source == "schneider"]
    Gd = coords[coords.source == "generated"]
    if len(S) < 3 or len(Gd) < len(S):
        o.line("Non testable : il faut les instances de Schneider (étape 01) et au moins autant "
               "d'instances générées.")
        o.m("hOneVerdict", "not testable")
        o.data["H1"] = {"testable": False}
        o.line()
        return
    boundary = np.array(model["boundary"])
    Z = coords[["z1", "z2"]].to_numpy()
    valid, cell = isa.occupancy(Z, boundary, config.GRID_CELLS)
    isS = (coords.source == "schneider").to_numpy()
    isG = (coords.source == "generated").to_numpy()
    covS = isa.coverage(cell[isS], valid)
    covAll = isa.coverage(cell, valid)
    rng = np.random.default_rng(config.RANDOM_STATE)
    gidx = np.where(isG)[0]
    null = np.array([isa.coverage(cell[rng.choice(gidx, isS.sum(), replace=False)], valid)
                     for _ in range(config.BOOTSTRAP)])
    p_cov = (np.sum(null <= covS) + 1) / (len(null) + 1)
    areaS = isa.hull_area(Z[isS]) / model["boundary_area"]
    null_area = np.array([isa.hull_area(Z[rng.choice(gidx, isS.sum(), replace=False)])
                          for _ in range(500)]) / model["boundary_area"]
    p_area = (np.sum(null_area <= areaS) + 1) / (len(null_area) + 1)
    try:
        from scipy.spatial import ConvexHull
        hS = Z[isS][ConvexHull(Z[isS]).vertices]
        inside = MplPath(hS).contains_points(Z[isG]).mean()
    except Exception:
        inside = float("nan")
    # distribution test on the full (selected) feature space
    feats = model["selected_features"]
    XS = coords.loc[isS, feats].to_numpy(float)
    XG = coords.loc[isG, feats].to_numpy(float)
    mu, sd = XG.mean(0), XG.std(0) + 1e-12
    ed = energy_distance_test((XS - mu) / sd, (XG - mu) / sd, n_perm=499, seed=config.RANDOM_STATE)
    # per-feature ranges for energy features
    rng_rows = []
    for f in ENERGY:
        if f in coords:
            s_lo, s_hi = coords.loc[isS, f].quantile([0.05, 0.95])
            g_lo, g_hi = coords.loc[isG, f].quantile([0.05, 0.95])
            ks = sps.ks_2samp(coords.loc[isS, f], coords.loc[isG, f])
            rng_rows.append((f, s_lo, s_hi, g_lo, g_hi, ks.pvalue))
    # pre-registered decision rule: restricted region (hull area) AND different distribution
    verdict = ("supported" if (p_area < config.ALPHA and areaS < null_area.mean() and ed["p"] < config.ALPHA)
               else "partially supported" if (p_area < config.ALPHA or p_cov < config.ALPHA or ed["p"] < config.ALPHA)
               else "not supported")
    o.data["H1"] = {"coverage_schneider": covS, "coverage_all": covAll, "coverage_null_mean": float(null.mean()),
                    "coverage_null_ci": [float(np.quantile(null, .025)), float(np.quantile(null, .975))],
                    "p_coverage": float(p_cov), "hull_area_schneider": areaS,
                    "hull_area_null_mean": float(null_area.mean()), "p_area": float(p_area),
                    "generated_inside_schneider_hull": float(inside), "energy_test": ed,
                    "verdict": verdict}
    o.m("nSchneider", str(int(isS.sum()))); o.m("nGenerated", str(int(isG.sum())))
    o.m("hOneCovS", fmt(100 * covS, 1)); o.m("hOneCovAll", fmt(100 * covAll, 1))
    o.m("hOneCovNull", fmt(100 * null.mean(), 1)); o.m("hOneP", pm(p_cov))
    o.m("hOneAreaS", fmt(100 * areaS, 1)); o.m("hOneAreaNull", fmt(100 * null_area.mean(), 1))
    o.m("hOnePArea", pm(p_area)); o.m("hOneInside", fmt(100 * inside, 1))
    o.m("hOneEnergyP", pm(ed["p"])); o.m("hOneVerdict", verdict)
    tab = ["\\begin{tabular}{lrrrrr}", "\\toprule",
           "Feature & \\multicolumn{2}{c}{Schneider (P5--P95)} & \\multicolumn{2}{c}{Generated (P5--P95)} & KS $p$ \\\\",
           "\\midrule"]
    for f, a, b, c, d, p in rng_rows:
        tab.append(f"\\texttt{{{FEATURE_TEX[f]}}} & {a:.3f} & {b:.3f} & {c:.3f} & {d:.3f} & {fmt_p(p)} \\\\")
    tab += ["\\bottomrule", "\\end{tabular}"]
    o.data["tables"]["h1_ranges"] = "\n".join(tab)
    o.line(f"- Couverture de la grille de l'espace (cellules occupées) : Schneider = {100*covS:.1f} %, "
           f"sous-échantillons aléatoires de même taille = {100*null.mean():.1f} % "
           f"(IC95 {100*np.quantile(null,.025):.1f}-{100*np.quantile(null,.975):.1f} %), p = {fmt_p(p_cov)}.")
    o.line(f"- Aire de l'enveloppe convexe : Schneider = {100*areaS:.1f} % de la frontière, "
           f"aléatoire = {100*null_area.mean():.1f} %, p = {fmt_p(p_area)}.")
    o.line(f"- Part des instances générées situées dans l'enveloppe de Schneider : {100*inside:.1f} %.")
    o.line(f"- Test de l'énergie (distribution multivariée des caractéristiques) : p = {fmt_p(ed['p'])}.")
    o.line(f"**Verdict H1 : {verdict}.**")
    o.line()


# ---------------------------------------------------------------------------
def h2(coords, algos, usable, o):
    o.line("## H2 - Pouvoir explicatif des caractéristiques énergétiques")
    classic = [f for f in CLASSIC if f in usable]
    energy = [f for f in ENERGY if f in usable]
    targets = {f"gap {a}": coords[f"gap_{a}"].to_numpy() for a in algos}
    if "pr_gain" in coords:
        targets["PR gain"] = coords["pr_gain"].to_numpy()
    Xc = coords[classic].to_numpy(float)
    Xa = coords[classic + energy].to_numpy(float)
    n = len(coords)
    rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=config.RANDOM_STATE)
    res, pv = [], []
    for name, y in targets.items():
        yy = np.log1p(np.clip(y, 0, None))
        diffs, r2c, r2a = [], [], []
        for tr, te in rkf.split(Xa):
            sc = []
            for X in (Xc, Xa):
                m = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, n_jobs=-1,
                                          random_state=config.RANDOM_STATE).fit(X[tr], yy[tr])
                pred = m.predict(X[te])
                ss = ((yy[te] - yy[te].mean()) ** 2).sum()
                sc.append(1 - ((yy[te] - pred) ** 2).sum() / ss if ss > 0 else 0.0)
            r2c.append(sc[0]); r2a.append(sc[1]); diffs.append(sc[1] - sc[0])
        t = corrected_resampled_ttest(np.array(diffs), int(n * 0.8), int(n * 0.2))
        res.append((name, float(np.mean(r2c)), float(np.mean(r2a)), t["mean"], t["p"])); pv.append(t["p"])
    adj = holm(pv)
    nsig = sum(1 for (r, pa) in zip(res, adj) if pa < config.ALPHA and r[3] > 0)
    # grouped importance: which energy features matter most (all targets pooled)
    imp = np.zeros(len(classic + energy))
    for name, y in targets.items():
        m = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=-1,
                                  random_state=config.RANDOM_STATE).fit(Xa, np.log1p(np.clip(y, 0, None)))
        imp += m.feature_importances_
    imp /= len(targets)
    order = np.argsort(-imp)
    names = classic + energy
    top = [names[i] for i in order[:8]]
    top_energy = [names[i] for i in order if names[i] in energy][:3]
    share_energy = float(imp[[names.index(f) for f in energy]].sum()) if energy else 0.0
    verdict = "supported" if nsig >= max(1, int(np.ceil(len(targets) / 2))) else "not supported"
    o.data["H2"] = {"targets": [dict(zip(["target", "r2_classic", "r2_all", "delta", "p"], r)) | {"p_holm": pa}
                                for r, pa in zip(res, adj)],
                    "n_significant": nsig, "top_features": top, "energy_importance_share": share_energy,
                    "verdict": verdict}
    o.m("hTwoNsig", str(nsig)); o.m("hTwoNtargets", str(len(targets)))
    o.m("hTwoRtwoClassic", fmt(np.mean([r[1] for r in res])))
    o.m("hTwoRtwoAll", fmt(np.mean([r[2] for r in res])))
    o.m("hTwoDelta", fmt(np.mean([r[3] for r in res])))
    o.m("hTwoImpShare", fmt(100 * share_energy, 1))
    o.m("hTwoTopEnergy", ", ".join(f"\\texttt{{{FEATURE_TEX[f]}}}" for f in top_energy))
    o.m("hTwoVerdict", verdict)
    tab = ["\\begin{tabular}{lrrrr}", "\\toprule",
           "Target & $R^2$ classic & $R^2$ classic+energy & $\\Delta R^2$ & $p_{\\text{Holm}}$ \\\\", "\\midrule"]
    for (name, a, b, d, p), pa in zip(res, adj):
        tab.append(f"{name} & {a:.3f} & {b:.3f} & {d:+.3f} & {fmt_p(pa)} \\\\")
    tab += ["\\bottomrule", "\\end{tabular}"]
    o.data["tables"]["h2"] = "\n".join(tab)
    for (name, a, b, d, p), pa in zip(res, adj):
        o.line(f"- {name}: R2 classiques = {a:.3f}, classiques+énergie = {b:.3f}, gain = {d:+.3f}, p(Holm) = {fmt_p(pa)}")
    o.line(f"- Part de l'importance (forêt aléatoire) portée par les caractéristiques énergétiques : {100*share_energy:.1f} %")
    o.line(f"- Caractéristiques les plus importantes : {', '.join(top)}")
    o.line(f"**Verdict H2 : {verdict}** ({nsig}/{len(targets)} cibles avec un gain significatif).")
    o.line()


# ---------------------------------------------------------------------------
def h3(coords, usable, o):
    o.line("## H3 - Où la recharge partielle apporte-t-elle un gain ?")
    if "pr_gain" not in coords:
        o.m("hThreeVerdict", "not testable"); o.line("Non testable."); return
    gain = coords["pr_gain"].to_numpy()
    w = wilcoxon_paired(gain, np.zeros_like(gain), alternative="greater")   # FR cost > PR cost
    cpl = coords["time_energy_coupling"].to_numpy()
    tw = coords["tw_width_mean"].to_numpy()
    region = (cpl >= np.median(cpl)) & (tw <= np.median(tw))          # pre-registered region R*
    gin, gout = gain[region], gain[~region]
    mw = sps.mannwhitneyu(gin, gout, alternative="greater") if len(gin) and len(gout) else None
    eff = a12(gin, gout)
    rho_c = sps.spearmanr(cpl, gain)
    rho_w = sps.spearmanr(tw, gain)
    material = gain > config.PR_GAIN_THRESHOLD
    null_out = float((gout < config.PR_NULL_THRESHOLD).mean()) if len(gout) else float("nan")
    rule = "n/a"
    if material.any() and (~material).any():
        X = coords[usable].to_numpy(float)
        dt = DecisionTreeClassifier(max_depth=2, min_samples_leaf=max(5, len(coords) // 20),
                                    class_weight="balanced", random_state=config.RANDOM_STATE).fit(X, material)
        rule = export_text(dt, feature_names=usable)
    verdict = "supported" if (mw is not None and mw.pvalue < config.ALPHA and eff >= 0.71
                              and np.median(gout) < config.PR_NULL_THRESHOLD) else (
              "partially supported" if (mw is not None and mw.pvalue < config.ALPHA) else "not supported")
    o.data["H3"] = {"median_gain": float(np.median(gain)), "mean_gain": float(gain.mean()),
                    "wilcoxon_FR_gt_PR": w, "share_material": float(material.mean()),
                    "median_in": float(np.median(gin)) if len(gin) else None,
                    "median_out": float(np.median(gout)) if len(gout) else None,
                    "mannwhitney_p": float(mw.pvalue) if mw is not None else None, "A12": eff,
                    "spearman_coupling": [float(rho_c.statistic), float(rho_c.pvalue)],
                    "spearman_twwidth": [float(rho_w.statistic), float(rho_w.pvalue)],
                    "share_null_outside": null_out, "tree_rule": rule, "verdict": verdict,
                    "n_region": int(region.sum())}
    o.m("hThreeMedianGain", fmt(np.median(gain))); o.m("hThreeMeanGain", fmt(gain.mean()))
    o.m("hThreeWP", pm(w["p"])); o.m("hThreeShareMaterial", fmt(100 * material.mean(), 1))
    o.m("hThreeGainIn", fmt(np.median(gin) if len(gin) else float("nan")))
    o.m("hThreeGainOut", fmt(np.median(gout) if len(gout) else float("nan")))
    o.m("hThreeMWp", pm(mw.pvalue if mw is not None else float("nan")))
    o.m("hThreeAtwelve", fmt(eff)); o.m("hThreeAtwelveLabel", a12_label(eff))
    o.m("hThreeRhoCoupling", fmt(rho_c.statistic)); o.m("hThreeRhoTw", fmt(rho_w.statistic))
    o.m("hThreeShareNullOut", fmt(100 * null_out, 1)); o.m("hThreeVerdict", verdict)
    o.m("hThreeNregion", str(int(region.sum())))
    fr, pr = config.PR_PAIR
    neg = float((gain < 0).mean())
    rob = coords["pr_gain_robust"].to_numpy()
    rho_pairs = sps.spearmanr(gain, rob)
    o.data["H3"].update({"share_negative": neg, "robust_median_gain": float(np.median(rob)),
                         "robust_share_negative": float((rob < 0).mean()),
                         "spearman_main_vs_robust": float(rho_pairs.statistic)})
    o.m("hThreeNegShare", fmt(100 * neg, 1)); o.m("hThreeRobMedian", fmt(np.median(rob)))
    o.m("hThreeRobNeg", fmt(100 * (rob < 0).mean(), 1)); o.m("hThreeRhoPairs", fmt(rho_pairs.statistic))
    o.line(f"- Paire principale {fr} / {pr} ; instances avec gain négatif (bruit de recherche) : {100*neg:.1f} %.")
    o.line(f"- Robustesse (paire {config.PR_PAIR_ROBUST[0]} / {config.PR_PAIR_ROBUST[1]}) : gain médian {np.median(rob):.2f} %, "
           f"gains négatifs {100*(rob<0).mean():.1f} %, Spearman entre les deux mesures = {rho_pairs.statistic:.2f}.")
    o.line(f"- Gain de la recharge partielle ({fr} vs {pr}, même code) : médiane {np.median(gain):.2f} %, "
           f"moyenne {gain.mean():.2f} % ; test de Wilcoxon (coût FR > coût PR) p = {fmt_p(w['p'])}.")
    o.line(f"- Instances avec un gain > {config.PR_GAIN_THRESHOLD} % : {100*material.mean():.1f} %.")
    o.line(f"- Région pré-enregistrée R* (couplage temps-énergie >= médiane ET fenêtres <= médiane, "
           f"{int(region.sum())} instances) : gain médian {np.median(gin) if len(gin) else float('nan'):.2f} % "
           f"contre {np.median(gout) if len(gout) else float('nan'):.2f} % ailleurs ; Mann-Whitney p = "
           f"{fmt_p(mw.pvalue if mw is not None else float('nan'))}, A12 = {eff:.2f} ({a12_label(eff)}).")
    o.line(f"- Hors de R*, {100*null_out:.1f} % des instances ont un gain < {config.PR_NULL_THRESHOLD} %.")
    o.line(f"- Spearman(gain, couplage) = {rho_c.statistic:.2f} ; Spearman(gain, largeur des fenêtres) = {rho_w.statistic:.2f}.")
    o.line("- Règle exploratoire (arbre de profondeur 2) :")
    o.line("```\n" + rule + "\n```")
    o.line(f"**Verdict H3 : {verdict}.**")
    o.line()


# ---------------------------------------------------------------------------
def h4(coords, algos, model, o):
    o.line("## H4 - Sélection d'algorithme")
    G = coords[[f"gap_{a}" for a in algos]].to_numpy()
    good = G <= config.GOOD_THRESHOLD
    sbs = int(np.argmin(G.mean(0)))
    vbs = G.min(1)
    feats = model["selected_features"]
    X = coords[feats].to_numpy(float)
    N, a = G.shape
    # leak-free selector: random forests on raw features, out-of-fold
    proba = np.zeros((N, a))
    for j in range(a):
        y = good[:, j].astype(int)
        if y.min() == y.max():
            proba[:, j] = y.mean(); continue
        k = max(2, int(min(config.CV_FOLDS, np.bincount(y).min())))
        for tr, te in StratifiedKFold(k, shuffle=True, random_state=config.RANDOM_STATE).split(X, y):
            m = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                       n_jobs=-1, random_state=config.RANDOM_STATE).fit(X[tr], y[tr])
            proba[te, j] = m.predict_proba(X[te])[:, 1]
    # regret-aware choice: highest probability of being good, ties -> SBS
    sel = np.argmax(proba + 1e-6 * (np.arange(a) == sbs), axis=1)
    g_sel = G[np.arange(N), sel]
    svm_sel = coords["svm_selected"].map({al: k for k, al in enumerate(algos)}).to_numpy()
    g_svm = G[np.arange(N), svm_sel]
    g_sbs = G[:, sbs]
    w = wilcoxon_paired(g_sel, g_sbs, alternative="less")
    w_svm = wilcoxon_paired(g_svm, g_sbs, alternative="less")
    denom = g_sbs.mean() - vbs.mean()
    closed = 100 * (g_sbs.mean() - g_sel.mean()) / denom if denom > 1e-12 else float("nan")
    closed_svm = 100 * (g_sbs.mean() - g_svm.mean()) / denom if denom > 1e-12 else float("nan")
    verdict = "supported" if (w["p"] < config.ALPHA and g_sel.mean() < g_sbs.mean()) else "not supported"
    pyth = pd.read_csv(config.ISA_DIR / "pythia.csv")
    o.data["H4"] = {"sbs": algos[sbs], "gap_sbs": float(g_sbs.mean()), "gap_vbs": float(vbs.mean()),
                    "gap_selector_rf": float(g_sel.mean()), "gap_selector_svm": float(g_svm.mean()),
                    "wilcoxon_rf": w, "wilcoxon_svm": w_svm, "closed_rf": closed, "closed_svm": closed_svm,
                    "selection_counts": {algos[k]: int((sel == k).sum()) for k in range(a)},
                    "verdict": verdict}
    o.m("hFourSbsGap", fmt(g_sbs.mean())); o.m("hFourVbsGap", fmt(vbs.mean()))
    o.m("hFourSelGap", fmt(g_sel.mean())); o.m("hFourSelGapSvm", fmt(g_svm.mean()))
    o.m("hFourClosed", fmt(closed, 1)); o.m("hFourClosedSvm", fmt(closed_svm, 1))
    o.m("hFourP", pm(w["p"])); o.m("hFourPSvm", pm(w_svm["p"]))
    o.m("hFourSvmAcc", fmt(100 * pyth.accuracy.mean(), 1)); o.m("hFourVerdict", verdict)
    tab = ["\\begin{tabular}{lrrrr}", "\\toprule",
           "Algorithm & Good (\\%) & Accuracy (\\%) & Precision (\\%) & Recall (\\%) \\\\", "\\midrule"]
    for _, r in pyth.iterrows():
        tab.append(f"{r.algo} & {100*r.share_good:.1f} & {100*r.accuracy:.1f} & {100*r.precision:.1f} & {100*r.recall:.1f} \\\\")
    tab += ["\\bottomrule", "\\end{tabular}"]
    o.data["tables"]["pythia"] = "\n".join(tab)
    o.line(f"- SBS = {algos[sbs]} (écart moyen {g_sbs.mean():.2f} %), VBS (oracle) = {vbs.mean():.2f} %.")
    o.line(f"- Sélecteur sans fuite (forêts aléatoires, validation croisée) : {g_sel.mean():.2f} %, "
           f"Wilcoxon (sélecteur < SBS) p = {fmt_p(w['p'])}, écart SBS-VBS comblé : {fmt(closed,1)} %.")
    o.line(f"- Sélecteur ISA (SVM dans l'espace 2D, PYTHIA) : {g_svm.mean():.2f} %, p = {fmt_p(w_svm['p'])}, "
           f"écart comblé : {fmt(closed_svm,1)} %. Précision moyenne des SVM : {100*pyth.accuracy.mean():.1f} %.")
    o.line(f"**Verdict H4 : {verdict}.**")
    o.line()



# ---------------------------------------------------------------------------
def _rule_mask(df, rule):
    m = np.ones(len(df), dtype=bool)
    for f, (op, thr) in rule.items():
        v = df[f].to_numpy(float)
        m &= (v <= thr) if op == "<=" else (v >= thr)
    return m


def h3_confirm(coords, profile, o):
    """H3' - refined hypothesis frozen after the pilot; confirmatory only on new instances."""
    rule = config.H3_CONFIRM_RULE
    txt = " ET ".join(f"{f} {op} {thr}" for f, (op, thr) in rule.items())
    confirm = profile in config.CONFIRM_PROFILES
    scope = coords.source.isin(["generated", "evolved"]) if confirm else np.ones(len(coords), bool)
    d = coords[scope].reset_index(drop=True)
    o.line("## H3' - Hypothèse révisée après le pilote (" + ("CONFIRMATOIRE, instances nouvelles"
           if confirm else "exploratoire, mêmes instances que celles qui l'ont suggérée") + ")")
    if any(f not in d for f in rule) or len(d) < 10:
        o.line("Non testable (caractéristiques absentes ou trop peu d'instances)."); o.m("hThreePVerdict", "not testable")
        o.line(); return
    inR = _rule_mask(d, rule)
    g = d["pr_gain"].to_numpy()
    gin, gout = g[inR], g[~inR]
    if len(gin) < 3 or len(gout) < 3:
        o.line("Non testable : région R** vide ou presque."); o.m("hThreePVerdict", "not testable"); o.line(); return
    mw = sps.mannwhitneyu(gin, gout, alternative="greater")
    eff = a12(gin, gout)
    verdict = ("supported" if (mw.pvalue < config.ALPHA and eff >= config.H3_CONFIRM_MIN_A12
                               and np.median(gin) > np.median(gout)) else
               "partially supported" if mw.pvalue < config.ALPHA else "not supported")
    o.data["H3prime"] = {"rule": {k: list(v) for k, v in rule.items()}, "confirmatory": confirm,
                         "n": int(len(d)), "n_region": int(inR.sum()),
                         "median_in": float(np.median(gin)), "median_out": float(np.median(gout)),
                         "share_material_in": float((gin > config.PR_GAIN_THRESHOLD).mean()),
                         "share_material_out": float((gout > config.PR_GAIN_THRESHOLD).mean()),
                         "mannwhitney_p": float(mw.pvalue), "A12": eff, "verdict": verdict}
    o.m("hThreePN", str(int(len(d)))); o.m("hThreePNregion", str(int(inR.sum())))
    o.m("hThreePGainIn", fmt(np.median(gin))); o.m("hThreePGainOut", fmt(np.median(gout)))
    o.m("hThreePMatIn", fmt(100 * (gin > config.PR_GAIN_THRESHOLD).mean(), 1))
    o.m("hThreePMatOut", fmt(100 * (gout > config.PR_GAIN_THRESHOLD).mean(), 1))
    o.m("hThreePP", pm(mw.pvalue)); o.m("hThreePAtwelve", fmt(eff)); o.m("hThreePAtwelveLabel", a12_label(eff))
    o.m("hThreePVerdict", verdict)
    o.line(f"- Région R** : {txt} ; {int(inR.sum())} instances sur {len(d)}.")
    o.line(f"- Gain médian dans R** : {np.median(gin):.2f} % contre {np.median(gout):.2f} % ailleurs ; "
           f"gain > {config.PR_GAIN_THRESHOLD} % sur {100*(gin > config.PR_GAIN_THRESHOLD).mean():.1f} % "
           f"des instances de R** contre {100*(gout > config.PR_GAIN_THRESHOLD).mean():.1f} % ailleurs.")
    o.line(f"- Mann-Whitney (R** > ailleurs) p = {fmt_p(mw.pvalue)}, A12 = {eff:.2f} ({a12_label(eff)}) ; "
           f"règle : p < {config.ALPHA} et A12 >= {config.H3_CONFIRM_MIN_A12}.")
    o.line(f"**Verdict H3' : {verdict}.**")
    o.line()


def _selector_gap(coords, algos, feats, thr):
    G = coords[[f"gap_{a}" for a in algos]].to_numpy()
    good = G <= thr
    sbs = int(np.argmin(G.mean(0)))
    X = coords[feats].to_numpy(float)
    N, a = G.shape
    proba = np.zeros((N, a))
    for j in range(a):
        y = good[:, j].astype(int)
        if y.min() == y.max():
            proba[:, j] = y.mean(); continue
        k = max(2, int(min(config.CV_FOLDS, np.bincount(y).min())))
        for tr, te in StratifiedKFold(k, shuffle=True, random_state=config.RANDOM_STATE).split(X, y):
            m = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                       n_jobs=-1, random_state=config.RANDOM_STATE).fit(X[tr], y[tr])
            proba[te, j] = m.predict_proba(X[te])[:, 1]
    sel = np.argmax(proba + 1e-6 * (np.arange(a) == sbs), axis=1)
    g_sel, g_sbs = G[np.arange(N), sel], G[:, sbs]
    w = wilcoxon_paired(g_sel, g_sbs, alternative="less")
    return good.mean(0), float(g_sel.mean()), float(g_sbs.mean()), float(G.min(1).mean()), w["p"]


def robustness(coords, algos, usable, model, o):
    o.line("## Analyses de robustesse")
    # (a) infeasibility of full recharging
    rows = []
    for fr in [a for a in algos if a.endswith("-FR")]:
        inf = coords[f"gap_{fr}"] >= 100
        rows.append((fr, float(inf.mean())))
        o.m(f"frInfeasible{ALGO_KEY[fr]}", fmt(100 * inf.mean(), 1))
        o.line(f"- {fr} sans solution faisable (au moins une graine) sur {100*inf.mean():.1f} % des instances "
               f"({int(inf.sum())}/{len(coords)}).")
    fr_any = np.zeros(len(coords), bool)
    for fr in [a for a in algos if a.endswith("-FR")]:
        fr_any |= (coords[f"gap_{fr}"] >= 100).to_numpy()
    o.m("frInfeasibleAny", fmt(100 * fr_any.mean(), 1))
    if fr_any.any() and "autonomy_depot" in coords:
        ad_inf = coords.loc[fr_any, "autonomy_depot"].median()
        ad_ok = coords.loc[~fr_any, "autonomy_depot"].median()
        o.line(f"- autonomy_depot médian : {ad_inf:.2f} quand FR est infaisable, {ad_ok:.2f} sinon.")
    # (b) H2 restricted to instances where full recharging is feasible
    sub = coords[~fr_any].reset_index(drop=True)
    classic = [f for f in CLASSIC if f in usable]
    energy = [f for f in ENERGY if f in usable]
    res = []
    if len(sub) >= 30:
        rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=config.RANDOM_STATE)
        targets = {f"gap {a}": sub[f"gap_{a}"].to_numpy() for a in algos}
        targets["PR gain"] = sub["pr_gain"].to_numpy()
        Xc, Xa = sub[classic].to_numpy(float), sub[classic + energy].to_numpy(float)
        n = len(sub)
        pv = []
        for nm, y in targets.items():
            yy = np.log1p(np.clip(y, 0, None))
            diffs = []
            for tr, te in rkf.split(Xa):
                sc = []
                for X in (Xc, Xa):
                    m = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, n_jobs=-1,
                                              random_state=config.RANDOM_STATE).fit(X[tr], yy[tr])
                    pr_ = m.predict(X[te]); ss = ((yy[te] - yy[te].mean()) ** 2).sum()
                    sc.append(1 - ((yy[te] - pr_) ** 2).sum() / ss if ss > 0 else 0.0)
                diffs.append(sc[1] - sc[0])
            t = corrected_resampled_ttest(np.array(diffs), int(n * 0.8), int(n * 0.2))
            res.append((nm, t["mean"], t["p"])); pv.append(t["p"])
        adj = holm(pv)
        nsig = sum(1 for r, pa in zip(res, adj) if pa < config.ALPHA and r[1] > 0)
        o.m("robHtwoN", str(len(sub))); o.m("robHtwoNsig", str(nsig)); o.m("robHtwoNtargets", str(len(res)))
        o.line(f"- H2 sur les {len(sub)} instances où FR est faisable : gain de R2 significatif pour "
               f"{nsig}/{len(res)} cibles (" + ", ".join(f"{r[0]}: {r[1]:+.3f}, p={fmt_p(pa)}"
                                                       for r, pa in zip(res, adj)) + ").")
    # (c) sensitivity to the 'good' threshold
    tab = ["\\begin{tabular}{l" + "r" * len(algos) + "rrr}", "\\toprule",
           f"& \\multicolumn{{{len(algos)}}}{{c}}{{Instances where the algorithm is good (\\%)}} "
           f"& \\multicolumn{{2}}{{c}}{{Mean gap (\\%)}} & \\\\",
           f"\\cmidrule(lr){{2-{len(algos)+1}}}\\cmidrule(lr){{{len(algos)+2}-{len(algos)+3}}}",
           "Threshold & " + " & ".join(algos) + " & Selector & SBS & $p$ \\\\", "\\midrule"]
    for thr in config.SENSITIVITY_THRESHOLDS:
        sh, gs, gb, gv, p = _selector_gap(coords, algos, model["selected_features"], thr)
        tab.append(f"{thr:.1f}\\,\\% & " + " & ".join(f"{100*x:.1f}" for x in sh)
                   + f" & {gs:.2f} & {gb:.2f} & {fmt_p(p)} \\\\")
        o.line(f"- Seuil « bon » = {thr} % : part bonne " + ", ".join(f"{a} {100*x:.1f} %" for a, x in zip(algos, sh))
               + f" ; sélecteur {gs:.2f} % vs SBS {gb:.2f} % (p = {fmt_p(p)}).")
    tab += ["\\bottomrule", "\\end{tabular}"]
    o.data["tables"]["sensitivity"] = "\n".join(tab)
    o.line()

# ---------------------------------------------------------------------------
def footprints_table(o, algos):
    fp = pd.read_csv(config.ISA_DIR / "footprints.csv")
    tab = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
           " & \\multicolumn{3}{c}{Good footprint} & \\multicolumn{3}{c}{Best footprint} \\\\",
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
           "Algorithm & Area & Density & Purity & Area & Density & Purity \\\\", "\\midrule"]
    for a in algos:
        g = fp[(fp.algo == a) & (fp.kind == "good")].iloc[0]
        b = fp[(fp.algo == a) & (fp.kind == "best")].iloc[0]
        tab.append(f"{a} & {g.area:.3f} & {g.density:.2f} & {g.purity:.2f} & {b.area:.3f} & {b.density:.2f} & {b.purity:.2f} \\\\")
        o.m(f"fpArea{ALGO_KEY[a]}", fmt(100 * g.area, 1))
    tab += ["\\bottomrule", "\\end{tabular}"]
    o.data["tables"]["footprints"] = "\n".join(tab)


def schneider_classes(coords, algos, o):
    S = coords[coords.source == "schneider"].copy()
    if S.empty:
        return
    from evrpisa.instance import Instance
    cls = {}
    for nm in S.instance:
        p = config.INSTANCE_DIR / f"{nm}.json"
        m = re.match(r"S_([a-z]+)(\d)", nm)          # S_c101_21 -> C1
        cls[nm] = (m.group(1).upper() + m.group(2)) if m else (
            Instance.from_json(p).meta.get("class", "?") if p.exists() else "?")
    S["class"] = S.instance.map(cls)
    tab = ["\\begin{tabular}{l" + "r" * len(algos) + "r}", "\\toprule",
           "Class & " + " & ".join(algos) + " & PR gain (\\%) \\\\", "\\midrule"]
    for c, grp in S.groupby("class"):
        tab.append(f"{c} & " + " & ".join(f"{grp[f'gap_{a}'].mean():.2f}" for a in algos)
                   + f" & {grp.pr_gain.mean():.2f} \\\\")
    tab += ["\\bottomrule", "\\end{tabular}"]
    o.data["tables"]["schneider_classes"] = "\n".join(tab)


# ---------------------------------------------------------------------------
def main():
    ap = parser(__doc__)
    args = ap.parse_args()
    name, prof = config.get_profile(args.profile)
    banner(f"STEP 06 - hypotheses H1-H4 (profile={name})")
    algos = config.ALGORITHMS
    model = json.loads((config.ISA_DIR / "model.json").read_text())
    coords = pd.read_csv(config.ISA_DIR / "coordinates.csv")
    perf = pd.read_csv(config.PERF_FILE)
    cm = perf.pivot(index="instance", columns="algo", values="cost_mean")
    for a in algos:
        coords[f"cost_{a}"] = coords.instance.map(cm[a])
    for col, (fr, pr) in (("pr_gain", config.PR_PAIR), ("pr_gain_robust", config.PR_PAIR_ROBUST)):
        coords[col] = 100 * (coords[f"cost_{fr}"] - coords[f"cost_{pr}"]) / coords[f"cost_{fr}"]
        # FR algorithm without any feasible solution: partial recharging is decisive -> gain capped at 100 %
        coords.loc[coords[f"gap_{fr}"] >= 100, col] = 100.0
        coords.loc[coords[f"gap_{pr}"] >= 100, col] = np.nan
    coords = coords.dropna(subset=["pr_gain", "pr_gain_robust"]).reset_index(drop=True)
    for a in algos:                     # infeasible -> gap 100 (already), cost used only in H3
        coords[f"cost_{a}"] = coords[f"cost_{a}"].fillna(np.inf)
    usable = model["usable_features"]
    o = Out()
    o.data["tables"] = {}
    o.line(f"# Réponses aux hypothèses (profil {name}, {len(coords)} instances, "
           f"budget {int(prof['budget']):,} unités de travail par exécution, {len(prof['seeds'])} graines)")
    o.line()
    runs_n = sum(1 for _ in open(config.RUNS_FILE))
    o.m("nRuns", str(runs_n)); o.m("timeLimit", fmt(prof["time_limit"], 0))
    o.m("budget", f"{int(prof['budget']):,}".replace(",", "\\,"))
    o.m("nSeeds", str(len(prof["seeds"])))
    o.m("nEvolved", str(int((coords.source == "evolved").sum())))
    o.m("nSelFeat", str(len(model["selected_features"])))
    o.m("selFeatures", ", ".join(f"\\texttt{{{FEATURE_TEX[f]}}}" for f in model["selected_features"]))
    o.m("nEnergySel", str(sum(f in ENERGY for f in model["selected_features"])))
    o.m("pilotRtwoF", fmt(model["r2_features"])); o.m("pilotRtwoY", fmt(model["r2_perf"]))
    o.m("goodThreshold", fmt(config.GOOD_THRESHOLD, 1))
    overall(coords, algos, o)
    h1(coords, model, o)
    h2(coords, algos, usable, o)
    h3(coords, usable, o)
    h3_confirm(coords, name, o)
    h4(coords, algos, model, o)
    robustness(coords, algos, usable, model, o)
    footprints_table(o, algos)
    schneider_classes(coords, algos, o)
    o.line("## Rappel des seuils")
    o.line(f"Bon = écart <= {config.GOOD_THRESHOLD} % ; alpha = {config.ALPHA} ; gain PR matériel > "
           f"{config.PR_GAIN_THRESHOLD} % ; gain quasi nul < {config.PR_NULL_THRESHOLD} %.")
    # ---------------- write -------------------------------------------------
    (config.RESULTS / "hypotheses.md").write_text("\n".join(o.md), encoding="utf-8")
    (config.RESULTS / "hypotheses.json").write_text(json.dumps(o.data, indent=2, default=float), encoding="utf-8")
    latex = config.RESULTS / "latex"
    latex.mkdir(exist_ok=True)
    macro_lines = ["% generated by scripts/06_hypotheses.py - do not edit"]
    for k, v in o.macros.items():
        macro_lines.append(f"\\resdef{{{k}}}{{{v}}}")
    (latex / "paper_macros.tex").write_text("\n".join(macro_lines) + "\n", encoding="utf-8")
    for k, t in o.data["tables"].items():
        (latex / f"tab_{k}.tex").write_text(t + "\n", encoding="utf-8")
    if config.PAPER_DIR.exists():
        dst = config.PAPER_DIR / "generated"
        dst.mkdir(exist_ok=True)
        for f in latex.glob("*.tex"):
            shutil.copy(f, dst / f.name)
        print(f"macros and tables copied to {dst}")
    print("\n".join(o.md))


if __name__ == "__main__":
    main()
