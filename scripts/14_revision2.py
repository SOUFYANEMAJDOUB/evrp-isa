"""STEP 14 (revision for Results in Engineering) - analyses requested by the reviewers.

Run after scripts 12 (cross decoding) and 13 (nested selection) - both are called here if
their result files are missing:

    python scripts/14_revision2.py

Writes results/revision2.md, results/latex/revision2_macros.tex, results/latex/tab_*.tex,
results/figures/fig_feature_distributions.pdf, and copies them to the paper (generated/,
figures/) when the paper folder is found (EVRP_PAPER_DIR).

  B4  decoder-consistent comparison of the two policies (table crossdec)
  B1  outcomes of the FR/PR comparison kept apart: proven infeasibility of full recharging,
      heuristic failure, distance saving (greedy and decoder-consistent), per instance set
  B2  summary of all pre-registered hypotheses with effect sizes and 95% confidence intervals
  B3  spread of the portfolio: mean gap with 95% CI, and paired comparison with SISR-PR
  C   benchmark coverage in the full feature space (k-NN coverage) and with a projection that
      does not use algorithm performance (PCA), plus feature distributions per instance set
  D   algorithm selection with feature selection nested in cross-validation
"""
import json
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sps
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.preprocessing import PowerTransformer

from _common import parser, banner, config, ROOT

from evrpisa import isa
from evrpisa.exact import fr_unservable_customers
from evrpisa.features import ALL_FEATURES
from evrpisa.instance import Instance
from evrpisa.stats import a12, holm

RNG = np.random.default_rng(config.RANDOM_STATE)
B = 4000


def fmt(x, nd=2):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def fp(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def pm(p):
    return "{<}0.001" if p < 0.001 else f"={p:.3f}"


def ci_median(v):
    v = np.asarray(v, float)
    m = [np.median(RNG.choice(v, len(v))) for _ in range(B)]
    return np.percentile(m, [2.5, 97.5])


def ci_mean(v):
    v = np.asarray(v, float)
    m = [RNG.choice(v, len(v)).mean() for _ in range(B)]
    return np.percentile(m, [2.5, 97.5])


def ci_a12(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = [a12(RNG.choice(x, len(x)), RNG.choice(y, len(y))) for _ in range(1000)]
    return np.percentile(m, [2.5, 97.5])


class Out:
    def __init__(self):
        self.md, self.macros, self.tables = [], {}, {}

    def line(self, s=""):
        self.md.append(s)

    def m(self, k, v):
        self.macros[k] = v


def in_rule(df):
    m = np.ones(len(df), bool)
    for f, (op, thr) in config.H3_CONFIRM_RULE.items():
        m &= (df[f] <= thr).to_numpy() if op == "<=" else (df[f] >= thr).to_numpy()
    return m


# ---------------------------------------------------------------------------
def load_pair_table(perf, coords, feat):
    """One row per instance: greedy and decoder-consistent costs of the SISR pair."""
    x = pd.DataFrame([json.loads(l) for l in open(config.RESULTS / "cross_decoding_sisr.jsonl")])

    def best(*vals):
        v = [z for z in vals if z is not None and z == z]
        return min(v) if v else np.nan

    x["FRs"] = [best(a, b, c) for a, b, c in zip(x.FRdp_FR, x.FRdp_PR, x.greedy_FR)]
    x["PRs"] = [best(a, b, c) for a, b, c in zip(x.PRdp_PR, x.PRdp_FR, x.greedy_PR)]
    g = x.groupby("instance").agg(FRs=("FRs", "mean"), PRs=("PRs", "mean"))
    pc = perf.pivot(index="instance", columns="algo", values="cost_mean")
    pf = perf.pivot(index="instance", columns="algo", values="feasible_rate")
    g = g.join(pc["SISR-FR"].rename("FRg")).join(pc["SISR-PR"].rename("PRg"))
    g["frfail"] = (pf["SISR-FR"] < 1).reindex(g.index)
    g["prfail"] = (pf["SISR-PR"] < 1).reindex(g.index)
    g = g.join(coords[["source"]]).join(feat[["autonomy_depot", "time_energy_coupling", "nonlinearity"]])
    g["gain_g"] = 100 * (g.FRg - g.PRg) / g.FRg
    g["gain_s"] = 100 * (g.FRs - g.PRs) / g.FRs
    g["proven"] = [len(fr_unservable_customers(Instance.from_json(config.INSTANCE_DIR / f"{n}.json"))) > 0
                   for n in g.index]
    return g


def b1_outcomes(g, o):
    o.line("## B1 - Issues de la comparaison FR/PR, séparées")
    rows = []
    for src, lab in (("schneider", "Benchmark"), ("generated", "Generated"), ("evolved", "Evolved")):
        s = g[g.source == src]
        both = s[~s.frfail & ~s.prfail]
        cg, cs = ci_median(both.gain_g), ci_median(both.gain_s)
        rows.append((lab, len(s), int(s.proven.sum()), int((s.frfail & ~s.proven).sum()), int(s.prfail.sum()),
                     len(both), both.gain_g.median(), cg, both.gain_s.median(), cs))
        o.line(f"- {lab}: {len(s)} instances ; FR prouvé infaisable {int(s.proven.sum())} ; échec heuristique FR "
               f"{int((s.frfail & ~s.proven).sum())} ; PR infaisable {int(s.prfail.sum())} ; les deux faisables "
               f"{len(both)} ; gain médian {both.gain_g.median():.2f} % [{cg[0]:.2f}, {cg[1]:.2f}] (glouton), "
               f"{both.gain_s.median():.2f} % [{cs[0]:.2f}, {cs[1]:.2f}] (décodage cohérent).")
    tab = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
           " & & \\multicolumn{3}{c}{Full recharging} & \\multicolumn{2}{c}{Median saving, both feasible (\\%)} \\\\",
           "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}",
           "Instances & $n$ & proven infeasible & heuristic failure & both feasible & greedy decoder & decoder-consistent \\\\",
           "\\midrule"]
    for lab, n, pr, hf, prf, nb, mg, cg, ms, cs in rows:
        tab.append(f"{lab} & {n} & {pr} & {hf} & {nb} & {mg:.2f} [{cg[0]:.2f}, {cg[1]:.2f}] & "
                   f"{ms:.2f} [{cs[0]:.2f}, {cs[1]:.2f}] \\\\")
    tab += ["\\bottomrule", "\\end{tabular}"]
    o.tables["outcomes"] = "\n".join(tab)
    o.m("outProven", str(int(g.proven.sum()))); o.m("outHeurFail", str(int((g.frfail & ~g.proven).sum())))
    o.m("outBoth", str(int((~g.frfail & ~g.prfail).sum()))); o.m("outPrFail", str(int(g.prfail.sum())))
    o.line()


# ---------------------------------------------------------------------------
def b4_crossdec(perf, coords, feat, o):
    """Decoder-consistent comparison of the two policies (Table 'crossdec' of the paper)."""
    o.line("## B4 - Comparaison cohérente du décodeur (Table crossdec)")
    x = pd.DataFrame([json.loads(l) for l in open(config.RESULTS / "cross_decoding_sisr.jsonl")])

    def mn(*vals):
        v = [z for z in vals if z is not None and z == z]
        return min(v) if v else np.nan
    x["FRs"] = [mn(a, b, c) for a, b, c in zip(x.FRdp_FR, x.FRdp_PR, x.greedy_FR)]
    x["PRs"] = [mn(a, b, c) for a, b, c in zip(x.PRdp_PR, x.PRdp_FR, x.greedy_PR)]
    g = x.groupby("instance").agg(FRs=("FRs", "mean"), PRs=("PRs", "mean"),
                                  FRg=("greedy_FR", "mean"), PRg=("greedy_PR", "mean"),
                                  fFRs=("FRs", lambda s: s.notna().all()), fPRs=("PRs", lambda s: s.notna().all()),
                                  fFRg=("greedy_FR", lambda s: s.notna().all()), fPRg=("greedy_PR", lambda s: s.notna().all()))
    g = g.join(coords[["source"]]).join(feat[["autonomy_depot", "time_energy_coupling"]])
    g["gain"] = 100 * (g.FRs - g.PRs) / g.FRs
    conf = g.source.isin(["generated", "evolved"])
    both = g.fFRs & g.fPRs
    rule = in_rule(g)

    def boot(v):
        rng = np.random.default_rng(1); v = np.asarray(v, float)
        return np.percentile([np.median(rng.choice(v, len(v))) for _ in range(4000)], [2.5, 97.5])
    rows = []
    for lab, src in (("Generated and evolved", ["generated", "evolved"]), ("Generated only", ["generated"]), ("Evolved only", ["evolved"])):
        m = g.source.isin(src) & both
        for k, (grp, mm) in enumerate((("inside $R^{**}$", m & rule), ("outside $R^{**}$", m & ~rule))):
            v = g.loc[mm, "gain"]; c = boot(v)
            rows.append(f"{lab if k == 0 else ''} & {grp} & {len(v)} & {v.median():.2f} & [{c[0]:.2f}, {c[1]:.2f}] \\\\")
    a, b = g.loc[conf & both & rule, "gain"], g.loc[conf & both & ~rule, "gain"]
    p = sps.mannwhitneyu(a, b, alternative="greater").pvalue
    o.m("cdN", str(int((conf & both).sum()))); o.m("cdA", fmt(a12(a, b))); o.m("cdP", pm(p))
    lo = g.autonomy_depot <= 1.02; hi = g.time_energy_coupling >= 0.16
    cross = []
    for txt, mm in ((r"\feat{autonomy\_depot} $\le 1.02$ and coupling $\ge 0.16$ ($=R^{**}$)", lo & hi),
                    (r"\feat{autonomy\_depot} $\le 1.02$ and coupling $< 0.16$", lo & ~hi),
                    (r"\feat{autonomy\_depot} $> 1.02$ and coupling $\ge 0.16$", ~lo & hi),
                    (r"\feat{autonomy\_depot} $> 1.02$ and coupling $< 0.16$", ~lo & ~hi)):
        v = g.loc[conf & both & mm, "gain"]; c = boot(v)
        cross.append(f"\\multicolumn{{2}}{{l}}{{{txt}}} & {len(v)} & {v.median():.2f} & [{c[0]:.2f}, {c[1]:.2f}] \\\\")
    # external check: benchmark instances (not produced by the generator)
    bm = (g.source == "schneider") & both & g.fFRg & g.fPRg
    g["gain_g"] = 100 * (g.FRg - g.PRg) / g.FRg
    rb = in_rule(g) & bm
    for key, col in (("G", "gain_g"), ("S", "gain")):
        x, y = g.loc[rb, col], g.loc[bm & ~in_rule(g), col]
        cx, cy = boot(x), boot(y)
        o.m(f"bmIn{key}", fmt(x.median())); o.m(f"bmOut{key}", fmt(y.median()))
        o.m(f"bmInLo{key}", fmt(cx[0])); o.m(f"bmInHi{key}", fmt(cx[1]))
        o.m(f"bmOutLo{key}", fmt(cy[0])); o.m(f"bmOutHi{key}", fmt(cy[1]))
        o.m(f"bmA{key}", fmt(a12(x, y))); o.m(f"bmP{key}", pm(sps.mannwhitneyu(x, y, alternative="greater").pvalue))
        o.line(f"- Benchmark ({col}) : dans R** {len(x)} inst., médiane {x.median():.2f} [{cx[0]:.2f}, {cx[1]:.2f}] ; "
               f"hors R** {len(y)} inst., {y.median():.2f} [{cy[0]:.2f}, {cy[1]:.2f}] ; A12 = {a12(x, y):.2f}.")
    o.m("bmNin", str(int(rb.sum()))); o.m("bmNout", str(int((bm & ~in_rule(g)).sum())))
    d = g.loc[conf & both & g.fFRg & g.fPRg]
    o.m("cdFrImp", fmt(100 * ((d.FRg - d.FRs) / d.FRg).median()))
    o.m("cdPrImp", fmt(100 * ((d.PRg - d.PRs) / d.PRg).median()))
    tab = ["\\begin{tabular}{llrrr}", "\\toprule", "Instances & Group & $n$ & Median saving (\\%) & 95\\% CI \\\\", "\\midrule"] + rows + ["\\midrule"] + cross + ["\\bottomrule", "\\end{tabular}"]
    o.tables["crossdec"] = "\n".join(tab)
    for r in rows + cross:
        o.line("- " + r)
    o.line(f"- Amélioration médiane par le décodage : FR {o.macros['cdFrImp']} %, PR {o.macros['cdPrImp']} % ; A12 = {o.macros['cdA']}.")
    o.line()


# ---------------------------------------------------------------------------
def b2_hypotheses(g, coords, model, hyp, nested, o):
    o.line("## B2 - Résumé des hypothèses pré-enregistrées")
    rows = []
    # H1
    Z = coords[["z1", "z2"]].to_numpy()
    S = (coords.source == "schneider").to_numpy(); G = (coords.source == "generated").to_numpy()
    area = model["boundary_area"]
    gi = np.where(G)[0]
    null = np.array([isa.hull_area(Z[RNG.choice(gi, S.sum(), replace=False)]) / area for _ in range(1000)])
    aS = isa.hull_area(Z[S]) / area
    h1 = hyp["H1"]
    rows.append(("H1", "Hull area of the benchmark vs random sets of 56 generated instances",
                 f"{aS:.3f} vs {null.mean():.3f} [{np.percentile(null, 2.5):.3f}, {np.percentile(null, 97.5):.3f}]",
                 f"$p={fp(h1['p_area'])}$; energy distance $p={fp(h1['energy_test']['p'])}$", h1["verdict"]))
    o.m("hOneNullLo", fmt(100 * np.percentile(null, 2.5), 1)); o.m("hOneNullHi", fmt(100 * np.percentile(null, 97.5), 1))
    # H2
    h2 = hyp["H2"]
    gaps = [t for t in h2["targets"] if t["target"].startswith("gap")]
    nsig5 = sum(t["p_holm"] < config.ALPHA for t in gaps)
    d = ", ".join(f"{t['target'].replace('gap ', '')} {t['delta']:+.2f}" for t in h2["targets"])
    rows.append(("H2", "$\\Delta R^2$ (classic + energy vs classic), six targets, Holm",
                 d.replace("PR gain", "PR saving"),
                 f"{h2['n_significant']} of {len(h2['targets'])} targets with $p_{{\\text{{Holm}}}}<0.05$", h2["verdict"]))
    o.m("hTwoNsigGaps", str(nsig5))
    # H3 (pre-registered R*)
    cpl, tw = coords["time_energy_coupling"], coords["tw_width_mean"]
    reg = (cpl >= cpl.median()) & (tw <= tw.median())
    gain = g["gain_g"].where(~g.frfail, 100.0).reindex(coords.index)
    gi_, go_ = gain[reg], gain[~reg]
    ci = ci_a12(gi_, go_)
    h3 = hyp["H3"]
    rows.append(("H3", "Saving inside vs outside $R^*$ (all instances)",
                 f"{np.median(gi_):.2f}\\% vs {np.median(go_):.2f}\\%",
                 f"$\\hat A_{{12}}={a12(gi_, go_):.2f}$ [{ci[0]:.2f}, {ci[1]:.2f}]", h3["verdict"]))
    # H3' (confirmatory), as pre-registered and on both-feasible instances
    conf = g[g.source.isin(["generated", "evolved"])]
    gp = conf["gain_g"].where(~conf.frfail, 100.0)
    m = in_rule(conf)
    ci = ci_a12(gp[m], gp[~m])
    rows.append(("H3$'$", "Saving inside vs outside $R^{**}$ (confirmatory instances)",
                 f"{gp[m].median():.2f}\\% vs {gp[~m].median():.2f}\\%",
                 f"$\\hat A_{{12}}={a12(gp[m], gp[~m]):.2f}$ [{ci[0]:.2f}, {ci[1]:.2f}]", hyp["H3prime"]["verdict"]))
    bf = conf[~conf.frfail & ~conf.prfail]
    mb = in_rule(bf)
    ci = ci_a12(bf.gain_s[mb], bf.gain_s[~mb])
    rows.append(("H3$'$ (both feasible)", "Decoder-consistent saving, both policies feasible",
                 f"{bf.gain_s[mb].median():.2f}\\% vs {bf.gain_s[~mb].median():.2f}\\%",
                 f"$\\hat A_{{12}}={a12(bf.gain_s[mb], bf.gain_s[~mb]):.2f}$ [{ci[0]:.2f}, {ci[1]:.2f}]", "--"))
    # H4 (nested)
    h4 = hyp["H4"]
    rows.append(("H4", "Mean gap of the feature-based selector vs SBS (nested CV)",
                 f"{nested['gap_rf']:.2f}\\% vs {nested['gap_sbs']:.2f}\\% (oracle {nested['gap_vbs']:.2f}\\%)",
                 f"one-sided Wilcoxon $p={fp(nested['wilcoxon_rf']['p'])}$", h4["verdict"]))
    tab = ["\\begin{tabular}{p{1.5cm}p{4.3cm}p{4.0cm}p{3.6cm}p{1.8cm}}", "\\toprule",
           "Hypothesis & Measure & Estimate & Test and effect size (95\\% CI) & Verdict \\\\", "\\midrule"]
    for r in rows:
        tab.append(" & ".join(r) + " \\\\")
        o.line(f"- {r[0]} : {r[2]} ; {r[3]} ; {r[4]}")
    tab += ["\\bottomrule", "\\end{tabular}"]
    o.tables["hyp_summary"] = "\n".join(tab)
    o.line()


# ---------------------------------------------------------------------------
def b3_spread(perf, o):
    o.line("## B3 - Écart entre les algorithmes")
    gap = perf.pivot(index="instance", columns="algo", values="gap")[config.ALGORITHMS]
    best = gap.idxmin(axis=1)
    ref = gap["SISR-PR"]
    rows, ps = [], []
    for a in config.ALGORITHMS:
        v = gap[a]
        c = ci_mean(v)
        if a != "SISR-PR":
            d = v - ref
            w = sps.wilcoxon(v, ref, alternative="greater")
            ps.append(w.pvalue)
            rows.append([a, v.mean(), c, v.median(), (best == a).mean(), d.median(), ci_median(d), a12(v, ref)])
        else:
            rows.append([a, v.mean(), c, v.median(), (best == a).mean(), np.nan, (np.nan, np.nan), np.nan])
    ph = iter(holm(ps))
    tab = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
           "Algorithm & Mean gap (\\%) [95\\% CI] & Median (\\%) & Best (\\%) & "
           "Difference with SISR-PR [95\\% CI] & $\\hat A_{12}$ & $p_{\\text{Holm}}$ \\\\", "\\midrule"]
    for a, mu, c, med, sb, dm, dc, e in rows:
        if a == "SISR-PR":
            tab.append(f"{a} & {mu:.2f} [{c[0]:.2f}, {c[1]:.2f}] & {med:.2f} & {100*sb:.1f} & -- & -- & -- \\\\")
        else:
            p = next(ph)
            tab.append(f"{a} & {mu:.2f} [{c[0]:.2f}, {c[1]:.2f}] & {med:.2f} & {100*sb:.1f} & "
                       f"{dm:+.2f} [{dc[0]:+.2f}, {dc[1]:+.2f}] & {e:.2f} & {fp(p)} \\\\")
        o.line(f"- {a}: écart moyen {mu:.2f} % [{c[0]:.2f}, {c[1]:.2f}], médian {med:.2f} %, meilleur sur {100*sb:.1f} %.")
    tab += ["\\bottomrule", "\\end{tabular}"]
    o.tables["spread"] = "\n".join(tab)
    o.m("spreadSisrBest", fmt(100 * (best == "SISR-PR").mean(), 1))
    o.line()


# ---------------------------------------------------------------------------
def c_coverage(coords, feat, model, o):
    o.line("## C - Couverture dans l'espace complet et avec une projection sans performance")
    S = (coords.source == "schneider").to_numpy(); G = (coords.source == "generated").to_numpy()
    gi = np.where(G)[0]
    usable = [x for x in ALL_FEATURES if feat[x].std() > 1e-12]

    def stdz(cols):
        X = feat[cols].astype(float).to_numpy()
        med = np.median(X, 0); iqr = np.subtract(*np.percentile(X, [75, 25], 0)); iqr[iqr == 0] = 1
        return PowerTransformer().fit_transform(np.clip(X, med - 5 * iqr, med + 5 * iqr))

    def knn(X, members):
        tg = cKDTree(X[G]); dd, _ = tg.query(X[G], k=2); r = np.median(dd[:, 1])
        d, _ = cKDTree(X[members]).query(X[G]); return (d <= r).mean()

    rows = []
    for lab, key, cols in (("selected features (%d)" % len(model["selected_features"]), "Sel", model["selected_features"]),
                           ("all features (%d)" % len(usable), "All", usable)):
        X = stdz(cols)
        cS = knn(X, S)
        nl = np.array([knn(X, RNG.choice(gi, S.sum(), replace=False)) for _ in range(500)])
        p = (np.sum(nl <= cS) + 1) / 501
        rows.append((f"$k$-NN coverage, {lab}", cS, nl, p))
        Zp = PCA(2, random_state=0).fit(X).transform(X)
        A = isa.hull_area(Zp)
        aS = isa.hull_area(Zp[S]) / A
        na = np.array([isa.hull_area(Zp[RNG.choice(gi, S.sum(), replace=False)]) / A for _ in range(500)])
        pa = (np.sum(na <= aS) + 1) / 501
        rows.append((f"PCA hull area, {lab}", aS, na, pa))
        o.m(f"covKnn{key}", fmt(100 * cS, 1)); o.m(f"covKnnNull{key}", fmt(100 * nl.mean(), 1)); o.m(f"covKnnP{key}", pm(p))
        o.m(f"covPca{key}", fmt(100 * aS, 1)); o.m(f"covPcaNull{key}", fmt(100 * na.mean(), 1)); o.m(f"covPcaP{key}", pm(pa))
    tab = ["\\begin{tabular}{lrrr}", "\\toprule",
           "Measure & Benchmark & Random sets of 56 generated instances [95\\% range] & $p$ \\\\", "\\midrule"]
    for lab, v, nl, p in rows:
        tab.append(f"{lab} & {v:.3f} & {nl.mean():.3f} [{np.percentile(nl, 2.5):.3f}, {np.percentile(nl, 97.5):.3f}] & {fp(p)} \\\\")
        o.line(f"- {lab} : benchmark {v:.3f} contre {nl.mean():.3f}, p = {fp(p)}.")
    tab += ["\\bottomrule", "\\end{tabular}"]
    o.tables["coverage"] = "\n".join(tab)
    # realism of evolved instances
    E = (coords.source == "evolved").to_numpy()
    inside = [((feat.loc[E, x] >= feat.loc[G, x].min()) & (feat.loc[E, x] <= feat.loc[G, x].max())).mean() for x in usable]
    o.m("evoInside", fmt(100 * np.mean(inside), 1))
    o.line(f"- Instances évoluées : {100*np.mean(inside):.1f} % des valeurs de caractéristiques dans l'étendue des instances générées.")
    # figure: distributions of eight key features per set
    show = ["autonomy_depot", "time_energy_coupling", "station_density", "critical_slack_share",
            "tw_width_mean", "service_ratio", "demand_ratio", "nonlinearity"]
    show = [s for s in show if s in feat]
    fig, axes = plt.subplots(2, 4, figsize=(11, 4.6))
    sets = [("Benchmark", S, "#4C72B0"), ("Generated", G, "#DD8452"), ("Evolved", E, "#55A868")]
    for ax, f_ in zip(axes.flat, show):
        data = [feat.loc[m, f_].astype(float).to_numpy() for _, m, _ in sets]
        bp = ax.boxplot(data, widths=0.6, showfliers=False, patch_artist=True)
        for patch, (_, _, col) in zip(bp["boxes"], sets):
            patch.set_facecolor(col); patch.set_alpha(0.55)
        ax.set_xticks([1, 2, 3], ["B", "G", "E"])
        ax.set_title(f_.replace("_", " "), fontsize=9)
        ax.tick_params(labelsize=8)
    fig.suptitle("B = benchmark (56), G = generated (300), E = evolved (60)", fontsize=9)
    fig.tight_layout()
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / "fig_feature_distributions.pdf"); plt.close(fig)
    o.line()


# ---------------------------------------------------------------------------
def d_nested(o, nested):
    o.line("## D - Sélection d'algorithme avec validation croisée imbriquée")
    o.m("nestRf", fmt(nested["gap_rf"])); o.m("nestSvm", fmt(nested["gap_svm"]))
    o.m("nestSbs", fmt(nested["gap_sbs"])); o.m("nestVbs", fmt(nested["gap_vbs"]))
    o.m("nestPRf", pm(nested["wilcoxon_rf"]["p"])); o.m("nestPSvm", pm(nested["wilcoxon_svm"]["p"]))
    stable = [f for f, k in nested["feature_frequency"].items() if k == config.CV_FOLDS]
    o.m("nestStable", str(len(stable)))
    o.line(f"- Sélecteur RF : {nested['gap_rf']:.2f} % ; SVM : {nested['gap_svm']:.2f} % ; SBS : {nested['gap_sbs']:.2f} % ; "
           f"oracle : {nested['gap_vbs']:.2f} % ; p(RF) = {fp(nested['wilcoxon_rf']['p'])}.")
    o.line(f"- Caractéristiques choisies dans les {config.CV_FOLDS} plis : {', '.join(stable)}.")
    o.line()


# ---------------------------------------------------------------------------
def main():
    ap = parser(__doc__)
    args = ap.parse_args()
    name, prof = config.get_profile(args.profile)
    banner(f"STEP 14 - revision 2 analyses (profile={name})")
    py = sys.executable
    if not (config.RESULTS / "cross_decoding_sisr.jsonl").exists():
        subprocess.run([py, str(ROOT / "scripts" / "12_cross_decoding.py")], check=True)
    nf = config.RESULTS / f"nested_selection_{config.GOOD_THRESHOLD:g}.json"
    if not nf.exists():
        subprocess.run([py, str(ROOT / "scripts" / "13_nested_selection.py")], check=True)
    nested = json.loads(nf.read_text())
    perf = pd.read_csv(config.PERF_FILE)
    coords = pd.read_csv(config.ISA_DIR / "coordinates.csv").set_index("instance")
    feat = pd.read_csv(config.FEATURES_FILE).drop_duplicates("instance", keep="last").set_index("instance").loc[coords.index]
    model = json.loads((config.ISA_DIR / "model.json").read_text())
    hyp = json.loads((config.RESULTS / "hypotheses.json").read_text())
    o = Out()
    o.line(f"# Analyses de révision 2 (profil {name})"); o.line()
    g = load_pair_table(perf, coords, feat)
    b1_outcomes(g, o)
    b4_crossdec(perf, coords, feat, o)
    b2_hypotheses(g, coords, model, hyp, nested, o)
    b3_spread(perf, o)
    c_coverage(coords, feat, model, o)
    d_nested(o, nested)
    (config.RESULTS / "revision2.md").write_text("\n".join(o.md), encoding="utf-8")
    latex = config.RESULTS / "latex"; latex.mkdir(exist_ok=True)
    (latex / "revision2_macros.tex").write_text(
        "% generated by scripts/14_revision2.py - do not edit\n" +
        "".join(f"\\resdef{{{k}}}{{{v}}}\n" for k, v in o.macros.items()), encoding="utf-8")
    for k, t in o.tables.items():
        (latex / f"tab_{k}.tex").write_text(t + "\n", encoding="utf-8")
    if config.PAPER_DIR.exists():
        dst = config.PAPER_DIR / "generated"; dst.mkdir(exist_ok=True)
        shutil.copy(latex / "revision2_macros.tex", dst / "revision2_macros.tex")
        for k in o.tables:
            shutil.copy(latex / f"tab_{k}.tex", dst / f"tab_{k}.tex")
        figd = config.PAPER_DIR / "figures"; figd.mkdir(exist_ok=True)
        shutil.copy(config.FIG_DIR / "fig_feature_distributions.pdf", figd / "fig_feature_distributions.pdf")
        print(f"copied to {config.PAPER_DIR}")
    print("\n".join(o.md))


if __name__ == "__main__":
    main()
