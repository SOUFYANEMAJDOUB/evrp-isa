"""STEP 10 - Additional analyses requested by the review (run after the campaign).

    python scripts/10_revision.py                      # profile read from results/profile.txt
    python scripts/10_revision.py --hier results_hier  # + hierarchical-objective robustness

Analyses (one section each in results/revision.md, numbers in results/latex/revision_macros.tex):
  M1  quality of the portfolio against published results on the Schneider instances
      (data/reference_keskin_catay2016.csv, partial-recharge distances derived from
      Keskin & Catay 2016, working-paper version - check against the published table)
  M2  exact check of the feasibility of FULL recharging (src/evrpisa/exact.py) and
      statistics without the instances where full recharging is infeasible
  M3  is H3' trivial? - PR gain controlled for the number of recharges per route
  m1  footprint of the instances where partial recharging brings a material gain
  m2  PR gain with linear vs nonlinear charging
  M4  sensitivity of H1 to the battery and charging ranges of the generator
  m8  primal integral and time to best
  m3  (optional) hierarchical objective: vehicles first, then distance
Fast: no optimisation run (the exact check takes a few minutes on a slow laptop).
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from _common import parser, banner, config

from evrpisa import isa
from evrpisa.exact import fr_unservable_customers
from evrpisa.instance import Instance
from evrpisa.perf import load_runs
from evrpisa.stats import a12, a12_label


def fmt(x, nd=2):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def pm(p):
    return "=\\text{n/a}" if p is None or not np.isfinite(p) else ("{<}0.001" if p < 0.001 else f"={p:.3f}")


def fp(p):
    return "n/a" if p is None or not np.isfinite(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


class Out:
    def __init__(self):
        self.md, self.macros, self.tables, self.data = [], {}, {}, {}

    def line(self, s=""):
        self.md.append(s)

    def m(self, k, v):
        self.macros[k] = v


def sisr_pair_table(perf, coords, fr="SISR-FR", pr="SISR-PR"):
    p = perf.pivot(index="instance", columns="algo",
                   values=["cost_mean", "stations_mean", "vehicles_mean", "feasible_rate"])
    df = pd.DataFrame({"cfr": p["cost_mean"][fr], "cpr": p["cost_mean"][pr],
                       "sfr": p["stations_mean"][fr], "vfr": p["vehicles_mean"][fr],
                       "ffr": p["feasible_rate"][fr], "fpr": p["feasible_rate"][pr]})
    df = df.join(coords.set_index("instance"), how="inner")
    df["gain"] = 100 * (df.cfr - df.cpr) / df.cfr
    df["rpr"] = df.sfr / df.vfr
    return df


# ---------------------------------------------------------------------------
def m1_reference(perf, o):
    o.line("## M1 - Qualité du portefeuille face aux résultats publiés (instances de Schneider)")
    ref_path = config.DATA / "reference_keskin_catay2016.csv"
    if not ref_path.exists():
        o.line("Fichier de référence absent."); o.line(); return
    ref = pd.read_csv(ref_path, comment="#").set_index("instance")
    s = perf[perf.instance.str.startswith("S_")]
    if s.empty:
        o.line("Pas d'instance de Schneider dans les résultats."); o.line(); return
    cm = s.pivot(index="instance", columns="algo", values="cost_mean")
    cb = s.pivot(index="instance", columns="algo", values="cost_best")
    vm = s.pivot(index="instance", columns="algo", values="vehicles_mean")
    rows = []
    for a in [x for x in config.ALGORITHMS if x in cm]:
        col, vcol = ("pr_distance", "pr_vehicles") if a.endswith("-PR") else ("fc_bks_distance", "fc_bks_vehicles")
        r = ref[[col, vcol]].join(cm[a].rename("mean")).join(cb[a].rename("best")).join(vm[a].rename("veh")).dropna()
        g = 100 * (r["mean"] - r[col]) / r[col]
        gb = 100 * (r["best"] - r[col]) / r[col]
        dv = (r["veh"] - r[vcol]).mean()
        rows.append((a, "partial" if a.endswith("-PR") else "full (BKS)", len(r), g.mean(), g.median(), gb.mean(), dv))
        key = a.replace("-", "")
        o.m(f"refGap{key}", fmt(g.mean())); o.m(f"refGapBest{key}", fmt(gb.mean())); o.m(f"refVeh{key}", fmt(dv))
    tab = ["\\begin{tabular}{llrrrrr}", "\\toprule",
           "Algorithm & Reference & $n$ & Mean gap (\\%) & Median gap (\\%) & Best-seed gap (\\%) & Extra vehicles \\\\",
           "\\midrule"]
    for a, k, n, g, gm, gb, dv in rows:
        tab.append(f"{a} & {k} & {n} & {g:+.2f} & {gm:+.2f} & {gb:+.2f} & {dv:+.2f} \\\\")
        o.line(f"- {a} vs {k} : écart moyen {g:+.2f} %, médian {gm:+.2f} %, meilleure graine {gb:+.2f} %, "
               f"{dv:+.2f} véhicule(s) en moyenne ({n} instances).")
    tab += ["\\bottomrule", "\\end{tabular}"]
    o.tables["reference"] = "\n".join(tab)
    o.line("Attention : la référence minimise d'abord le nombre de véhicules ; avec plus de véhicules, nos distances "
           "peuvent être plus courtes, surtout dans les classes à horizon long (R2, RC2).")
    o.line()


# ---------------------------------------------------------------------------
def m2_exact(perf, coords, o):
    o.line("## M2 - La recharge complète est-elle réellement infaisable ?")
    pf = perf.pivot(index="instance", columns="algo", values="feasible_rate")
    fr_algos = [a for a in config.ALGORITHMS if a.endswith("-FR") and a in pf]
    heur_fail = (pf[fr_algos] < 1).any(axis=1)
    rows = []
    for nm in pf.index:
        p = config.INSTANCE_DIR / f"{nm}.json"
        if not p.exists():
            continue
        bad = fr_unservable_customers(Instance.from_json(p))
        rows.append((nm, len(bad)))
    if not rows:
        o.line("Instances introuvables (dossier " + str(config.INSTANCE_DIR) + ")."); o.line(); return
    ex = pd.Series(dict(rows))
    proven = ex > 0
    hf = heur_fail.reindex(ex.index).fillna(False)
    n_h, n_p = int(hf.sum()), int(proven.sum())
    n_both = int((hf & proven).sum())
    n_unproven = int((hf & ~proven).sum())
    n_missed = int((proven & ~hf).sum())       # proven infeasible but an FR run claims feasible: bug
    o.data["M2"] = {"heuristic_fail": n_h, "proven": n_p, "both": n_both, "unproven": n_unproven, "contradictions": n_missed}
    o.m("frProven", str(n_p)); o.m("frHeurFail", str(n_h)); o.m("frUnproven", str(n_unproven))
    o.m("frProvenPct", fmt(100 * n_p / len(ex), 1))
    o.m("frN", str(len(ex)))
    ad = coords.set_index("instance").autonomy_depot.reindex(ex.index)
    o.m("frFailAutonomy", fmt(ad[hf].median())); o.m("frOkAutonomy", fmt(ad[~hf].median()))
    o.line(f"- Instances où un algorithme FR n'a trouvé aucune solution faisable (au moins une graine) : {n_h}/{len(ex)} "
           f"(autonomy_depot médian {ad[hf].median():.2f} contre {ad[~hf].median():.2f}).")
    o.line(f"- Instances PROUVÉES infaisables en recharge complète (un client ne peut être servi par aucune tournée) : "
           f"{n_p}/{len(ex)} ; parmi les échecs des heuristiques : {n_both} prouvés, {n_unproven} non prouvés.")
    if n_missed:
        o.line(f"- ATTENTION : {n_missed} instance(s) prouvée(s) infaisable(s) alors qu'une exécution FR se dit faisable : à examiner.")
    # statistics excluding FR-infeasible instances
    d = sisr_pair_table(perf, coords)
    d = d[(d.ffr == 1) & (d.fpr == 1)]
    o.m("gainFeasMedian", fmt(d.gain.median())); o.m("gainFeasMean", fmt(d.gain.mean()))
    o.m("gainFeasN", str(len(d)))
    o.line(f"- Sans les instances où FR échoue ({len(d)} instances) : gain médian de la recharge partielle "
           f"{d.gain.median():.2f} %, gain moyen {d.gain.mean():.2f} % (la moyenne n'est plus gonflée par les écarts de 100 %).")
    o.line()


# ---------------------------------------------------------------------------
def m2_decoder(perf, coords, o):
    o.line("## M2 (suite) - Placement exact des stations (décodeur version 2, script 11)")
    f = config.RESULTS / "decoder_check.jsonl"
    if not f.exists():
        o.line("Non réalisé (lancer scripts/11_decoder_check.py)."); o.line(); return
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    r = pd.DataFrame([x for x in rows if "error" not in x])
    if r.empty:
        o.line("Aucune exécution."); o.line(); return
    r.loc[~r.feasible.astype(bool), "cost"] = np.nan
    g = r.groupby("instance").agg(dp=("cost", "mean"), dpf=("feasible", "mean"), group=("group", "first"))
    p = perf.pivot(index="instance", columns="algo", values="cost_mean")
    pf = perf.pivot(index="instance", columns="algo", values="feasible_rate")
    g = g.join(p["SISR-FR"].rename("gr")).join(p["SISR-PR"].rename("pr")).join(pf["SISR-FR"].rename("grf"))
    u = g[g.group == "unproven"]
    if len(u):
        ok = u[u.dpf == 1]
        gain = 100 * (ok.dp - ok.pr) / ok.dp
        o.m("decUnN", str(len(u))); o.m("decUnFeas", str(len(ok)))
        o.m("decUnGain", fmt(gain.median()) if len(ok) else "n/a")
        o.line(f"- Échecs FR non prouvés : {len(u)} instances ; avec le placement exact, SISR-FR est faisable "
               f"sur toutes les graines pour {len(ok)} d'entre elles ; gain médian de la recharge partielle "
               f"sur ces instances : {gain.median():.2f} %." if len(ok) else
               f"- Échecs FR non prouvés : {len(u)} instances ; le placement exact ne les rend pas faisables.")
        # H3' again, with the corrected gains of these instances
        d = sisr_pair_table(perf, coords)
        gain = d.gain.where(d.ffr == 1, 100.0)
        for n, x in ok.iterrows():
            if n in gain.index:
                gain[n] = 100 * (x.dp - x.pr) / x.dp
        d = d[d.source.isin(["generated", "evolved"])]
        m = np.ones(len(d), bool)
        for ft, (op, thr) in config.H3_CONFIRM_RULE.items():
            m &= (d[ft] <= thr).to_numpy() if op == "<=" else (d[ft] >= thr).to_numpy()
        gi, go = gain.reindex(d.index)[m], gain.reindex(d.index)[~m]
        e = a12(gi, go)
        o.m("decHThreeIn", fmt(gi.median())); o.m("decHThreeOut", fmt(go.median())); o.m("decHThreeA", fmt(e))
        o.line(f"- H3' avec les gains corrigés de ces instances : gain médian {gi.median():.2f} % dans R** contre "
               f"{go.median():.2f} % ailleurs, A12 = {e:.2f}.")
    sm = g[(g.group == "sample") & (g.dpf == 1) & (g.grf == 1)]
    if len(sm) >= 3:
        ch = 100 * (sm.dp - sm.gr) / sm.gr
        g_old = 100 * (sm.gr - sm.pr) / sm.gr
        g_new = 100 * (sm.dp - sm.pr) / sm.dp
        w = sps.wilcoxon(sm.dp, sm.gr) if (sm.dp != sm.gr).any() else None
        o.m("decSmN", str(len(sm))); o.m("decSmChange", fmt(ch.median())); o.m("decSmChangeMax", fmt(ch.abs().max()))
        o.m("decSmP", pm(w.pvalue if w is not None else 1.0))
        o.m("decSmGainOld", fmt(g_old.median())); o.m("decSmGainNew", fmt(g_new.median()))
        o.line(f"- Échantillon de {len(sm)} autres instances : variation médiane du coût de SISR-FR {ch.median():+.2f} % "
               f"(max. en valeur absolue {ch.abs().max():.2f} %, Wilcoxon p = {fp(w.pvalue) if w is not None else 'n/a'}) ; "
               f"gain médian de la recharge partielle {g_old.median():.2f} % (décodeur glouton) contre "
               f"{g_new.median():.2f} % (placement exact).")
        tab = ["\\begin{tabular}{lrrrr}", "\\toprule",
               "Instance & SISR-FR greedy & SISR-FR DP & SISR-PR & Gain with DP (\\%) \\\\", "\\midrule"]
        g = g.assign(_o=(g.group != "unproven").astype(int)).sort_values(["_o", "dp"])
        for i, (n, x) in enumerate(g.iterrows()):
            if i and x._o != g._o.iloc[i - 1]:
                tab.append("\\midrule")
            gr = "infeasible" if x.grf < 1 else f"{x.gr:.1f}"
            dp = "infeasible" if x.dpf < 1 else f"{x.dp:.1f}"
            gn = "" if x.dpf < 1 else f"{100 * (x.dp - x.pr) / x.dp:.2f}"
            tab.append(f"{n.replace('_', chr(92) + '_')} & {gr} & {dp} & {x.pr:.1f} & {gn} \\\\")
        tab += ["\\bottomrule", "\\end{tabular}"]
        o.tables["decoder"] = "\n".join(tab)
    o.line()


# ---------------------------------------------------------------------------
def m3_trivial(perf, coords, o):
    o.line("## M3 - H3' se réduit-elle au nombre de recharges ?")
    d = sisr_pair_table(perf, coords)
    d = d[(d.ffr == 1) & (d.fpr == 1) & d.source.isin(["generated", "evolved"])].copy()
    rule = config.H3_CONFIRM_RULE
    m = np.ones(len(d), bool)
    for f, (op, thr) in rule.items():
        m &= (d[f] <= thr).to_numpy() if op == "<=" else (d[f] >= thr).to_numpy()
    d["R"] = m
    o.line(f"- Recharges par tournée (solutions FR), médiane : {d[d.R].rpr.median():.2f} dans R**, "
           f"{d[~d.R].rpr.median():.2f} ailleurs.")
    rows = []
    for thr in (0.5, 1.0):
        sub = d[d.rpr >= thr]
        a_, b_ = sub[sub.R].gain, sub[~sub.R].gain
        if len(a_) > 2 and len(b_) > 2:
            mw = sps.mannwhitneyu(a_, b_, alternative="greater")
            e = a12(a_, b_)
            rows.append((thr, len(sub), len(a_), len(b_), a_.median(), b_.median(), mw.pvalue, e))
            o.line(f"- Instances avec au moins {thr} recharge(s) par tournée en FR (n={len(sub)}) : gain médian "
                   f"{a_.median():.2f} % dans R** ({len(a_)}) contre {b_.median():.2f} % ailleurs ({len(b_)}), "
                   f"p = {fp(mw.pvalue)}, A12 = {e:.2f} ({a12_label(e)}).")
    if rows:
        thr, n, na, nb, mi, mo, p, e = rows[-1]
        o.m("trivN", str(n)); o.m("trivIn", fmt(mi)); o.m("trivOut", fmt(mo)); o.m("trivP", pm(p)); o.m("trivA", fmt(e))
        o.m("trivThr", fmt(thr, 1))
    # rank regression: gain ~ recharges/route + coupling + battery tension
    y = sps.rankdata(d.gain)
    X = np.column_stack([np.ones(len(d)), sps.rankdata(d.rpr), sps.rankdata(d.time_energy_coupling),
                         sps.rankdata(-d.autonomy_depot)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    s2 = res @ res / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    t = beta / se
    pv = 2 * (1 - sps.t.cdf(np.abs(t), len(y) - X.shape[1]))
    for k, nm in zip((1, 2, 3), ("Recharges", "Coupling", "Tension")):
        o.m(f"triv{nm}T", fmt(t[k])); o.m(f"triv{nm}P", pm(pv[k]))
    o.line(f"- Régression sur les rangs du gain : recharges par tournée t = {t[1]:.2f} (p = {fp(pv[1])}), "
           f"couplage temps-énergie t = {t[2]:.2f} (p = {fp(pv[2])}), tension batterie t = {t[3]:.2f} (p = {fp(pv[3])}).")
    nz = d[d.rpr > 0]
    gpr = nz.gain / nz.rpr
    rho = sps.spearmanr(gpr, nz.time_energy_coupling)
    o.m("trivRhoPerRecharge", fmt(rho.statistic))
    o.line(f"- Gain par recharge vs couplage temps-énergie : Spearman = {rho.statistic:.2f} (p = {fp(rho.pvalue)}).")
    tab = ["\\begin{tabular}{rrrrrrr}", "\\toprule",
           "Recharges/route & $n$ & $n$ in $R^{**}$ & \\multicolumn{2}{c}{Median gain (\\%)} & $p$ & $\\hat A_{12}$ \\\\",
           " (at least) & & & in $R^{**}$ & outside & & \\\\",
           "\\midrule"]
    for thr, n, na, nb, mi, mo, p, e in rows:
        tab.append(f"{thr:.1f} & {n} & {na} & {mi:.2f} & {mo:.2f} & {fp(p)} & {e:.2f} \\\\")
    tab += ["\\bottomrule", "\\end{tabular}"]
    o.tables["recharges"] = "\n".join(tab)
    o.line()


# ---------------------------------------------------------------------------
def m2_nonlinear(perf, coords, o):
    o.line("## m2 - Recharge linéaire ou non linéaire")
    d = sisr_pair_table(perf, coords)
    d = d[(d.ffr == 1) & (d.fpr == 1) & d.source.isin(["generated", "evolved"])]
    nl = d.nonlinearity > 0
    mw = sps.mannwhitneyu(d[nl].gain, d[~nl].gain)
    o.m("nlGain", fmt(d[nl].gain.median())); o.m("linGain", fmt(d[~nl].gain.median())); o.m("nlP", pm(mw.pvalue))
    o.m("nlN", str(int(nl.sum()))); o.m("linN", str(int((~nl).sum())))
    o.line(f"- Gain médian : {d[nl].gain.median():.2f} % (non linéaire, n={int(nl.sum())}) contre "
           f"{d[~nl].gain.median():.2f} % (linéaire, n={int((~nl).sum())}) ; Mann-Whitney bilatéral p = {fp(mw.pvalue)}.")
    o.line()


# ---------------------------------------------------------------------------
def m4_h1_sensitivity(coords, model, o):
    o.line("## M4 - Sensibilité de H1 aux plages du générateur")
    Z = coords[["z1", "z2"]].to_numpy()
    area = model["boundary_area"]
    isS = (coords.source == "schneider").to_numpy()
    if isS.sum() < 3:
        o.line("Pas d'instances de Schneider."); o.line(); return
    S = coords[isS]
    lo, hi = S.autonomy_depot.quantile([0.05, 0.95])
    gen = (coords.source == "generated").to_numpy()      # same reference as H1 (step 06)
    masks = [("all generated instances (as in H1)", gen),
             ("battery range of the benchmark", gen & coords.autonomy_depot.between(lo, hi).to_numpy()),
             ("linear charging only", gen & (coords.nonlinearity == 0).to_numpy()),
             ("both restrictions", gen & (coords.nonlinearity == 0).to_numpy()
              & coords.autonomy_depot.between(lo, hi).to_numpy())]
    aS = isa.hull_area(Z[isS]) / area
    rng = np.random.default_rng(config.RANDOM_STATE)
    tab = ["\\begin{tabular}{lrrr}", "\\toprule",
           "Generated instances used as reference & $n$ & Mean hull area of random subsets & $p$ \\\\", "\\midrule"]
    for k, (label, mask) in enumerate(masks):
        idx = np.where(mask)[0]
        if len(idx) < 10:
            continue
        null = np.array([isa.hull_area(Z[rng.choice(idx, isS.sum(), replace=len(idx) < isS.sum())]) / area
                         for _ in range(500)])
        p = (np.sum(null <= aS) + 1) / 501
        tab.append(f"{label} & {len(idx)} & {null.mean():.3f} & {fp(p)} \\\\")
        o.line(f"- Référence = {label} (n={len(idx)}) : aire moyenne {null.mean():.3f} contre {aS:.3f} pour "
               f"le benchmark, p = {fp(p)}.")
        if k == 3:
            o.m("hOneRestrN", str(len(idx))); o.m("hOneRestrArea", fmt(100 * null.mean(), 1)); o.m("hOneRestrP", pm(p))
    tab += ["\\bottomrule", "\\end{tabular}"]
    o.tables["h1_sensitivity"] = "\n".join(tab)
    o.line()


# ---------------------------------------------------------------------------
def m1_policy_footprint(perf, coords, model, o):
    o.line("## m1 - Empreinte de la décision « la recharge partielle apporte un gain matériel »")
    d = sisr_pair_table(perf, coords)
    d = d.dropna(subset=["gain"])
    gain = d.gain.where(d.ffr == 1, 100.0)
    lab = (gain > config.PR_GAIN_THRESHOLD).to_numpy()
    c = coords.set_index("instance").loc[d.index]
    Z = c[["z1", "z2"]].to_numpy()
    fpt = isa.trace(Z, lab, model["boundary_area"], config.FOOTPRINT_PURITY, "PR", "material")
    fpn = isa.trace(Z, ~lab, model["boundary_area"], config.FOOTPRINT_PURITY, "PR", "negligible")
    o.m("polArea", fmt(100 * fpt.area, 1)); o.m("polPurity", fmt(fpt.purity)); o.m("polShare", fmt(100 * lab.mean(), 1))
    o.m("polNegArea", fmt(100 * fpn.area, 1)); o.m("polNegPurity", fmt(fpn.purity))
    o.line(f"- Gain matériel (> {config.PR_GAIN_THRESHOLD} %) sur {100*lab.mean():.1f} % des instances ; empreinte : "
           f"aire {100*fpt.area:.1f} % de l'espace, pureté {fpt.purity:.2f}.")
    o.line(f"- Gain négligeable : empreinte d'aire {100*fpn.area:.1f} %, pureté {fpn.purity:.2f}.")
    o.data["policy_footprint"] = {"material": [p.tolist() for p in fpt.polygons],
                                  "negligible": [p.tolist() for p in fpn.polygons]}
    o.line()


# ---------------------------------------------------------------------------
def m6_calibration(o):
    o.line("## m6 - Calibrage de l'unité de travail (temps CPU par million d'unités)")
    prof = config.PROFILES[config.PROFILE_FILE.read_text().strip()] if config.PROFILE_FILE.exists() else None
    tl = prof["time_limit"] if prof else None
    rows = []
    with open(config.RUNS_FILE) as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" in r or (tl is not None and abs(r.get("time_limit", tl) - tl) > 1e-9) or not r.get("work") or "runtime" not in r:
                continue
            rows.append((r["algo"], 1e6 * r["runtime"] / r["work"], bool(r.get("budget_reached", True))))
    if not rows:
        o.line("Aucune exécution."); o.line(); return None
    df = pd.DataFrame(rows, columns=["algo", "spm", "reached"])
    cap = 100 * (1 - df.reached.mean())
    o.m("capHitPct", fmt(cap, 1))
    o.line(f"- Exécutions arrêtées par la limite de temps CPU avant la fin du budget : {cap:.1f} %.")
    d = df.groupby("algo").spm.median().reindex(config.ALGORITHMS).dropna()
    spread = 100 * (d.max() / d.min() - 1)
    o.m("calibSpread", fmt(spread, 0)); o.m("calibMin", fmt(d.min(), 1)); o.m("calibMax", fmt(d.max(), 1))
    for a, v in d.items():
        o.line(f"- {a} : {v:.1f} s par million d'unités (médiane).")
    o.line(f"- Écart entre l'algorithme le plus lent et le plus rapide : {spread:.0f} %.")
    o.line()
    return d


def r1_equal_cpu(perf, coords, speed, o):
    """R1: PR algorithms are slower per work unit than their FR twins, so at equal work they get
    more CPU time. Re-evaluate the PR algorithm at the fraction of its budget that corresponds
    to the CPU time of its FR twin (from the recorded best-cost trajectories)."""
    o.line("## R1 - Gain de la recharge partielle à temps CPU égal")
    if speed is None:
        o.line("Non calculable."); o.line(); return
    name = config.PROFILE_FILE.read_text().strip()
    runs = load_runs(config.RUNS_FILE, config.PROFILES[name]["time_limit"])
    if runs.empty or "trajectory" not in runs:
        o.line("Trajectoires absentes."); o.line(); return
    rule = config.H3_CONFIRM_RULE
    c = coords.set_index("instance")

    def cost_at(traj, f):
        v = np.inf
        for fr_, cst in traj:
            if fr_ <= f + 1e-12:
                v = cst
            else:
                break
        return v if v < 1e5 else np.inf

    for fr, pr in (config.PR_PAIR, config.PR_PAIR_ROBUST):
        if fr not in speed or pr not in speed:
            continue
        f = float(min(1.0, speed[fr] / speed[pr]))
        r = runs[runs.algo == pr].copy()
        r["c_f"] = [cost_at(t, f) for t in r.trajectory]
        pr_f = r.groupby("instance").c_f.apply(lambda x: x.mean() if np.isfinite(x).all() else np.nan)
        pc = perf.pivot(index="instance", columns="algo", values="cost_mean")
        pf = perf.pivot(index="instance", columns="algo", values="feasible_rate")
        idx = pc.index.intersection(pr_f.index)
        cfr, ffr, cpr = pc.loc[idx, fr], pf.loc[idx, fr], pc.loc[idx, pr]
        g_full = (100 * (cfr - cpr) / cfr).where(ffr == 1, 100.0)
        g_eq = (100 * (cfr - pr_f.reindex(idx)) / cfr).where(ffr == 1, 100.0).fillna(-100.0)
        key = "Sisr" if fr.startswith("SISR") else "Alns"
        o.m(f"cpuFrac{key}", fmt(100 * f, 0))
        o.m(f"cpuGainFull{key}", fmt(g_full.median())); o.m(f"cpuGainEq{key}", fmt(g_eq.median()))
        o.line(f"- {pr} évalué à {100*f:.0f} % de son budget (temps CPU de {fr}) : gain médian "
               f"{g_eq.median():.2f} % contre {g_full.median():.2f} % à budget complet.")
        if fr == config.PR_PAIR[0]:
            d = c.reindex(idx)
            conf = d.source.isin(["generated", "evolved"]).to_numpy()
            m = np.ones(len(d), bool)
            for ft, (op, thr) in rule.items():
                m &= (d[ft] <= thr).to_numpy() if op == "<=" else (d[ft] >= thr).to_numpy()
            gi, go = g_eq[conf & m], g_eq[conf & ~m]
            e = a12(gi, go)
            o.m("cpuHThreeIn", fmt(gi.median())); o.m("cpuHThreeOut", fmt(go.median())); o.m("cpuHThreeA", fmt(e))
            o.line(f"- H3' à temps CPU égal : {gi.median():.2f} % dans R** contre {go.median():.2f} % ailleurs, A12 = {e:.2f}.")
    o.line()


def m8_primal(perf, o):
    o.line("## m8 - Intégrale primale et temps jusqu'à la meilleure solution")
    g = perf.groupby("algo")[["primal_integral", "ttb_mean"]].mean().reindex(config.ALGORITHMS)
    tab = ["\\begin{tabular}{lrr}", "\\toprule", "Algorithm & Primal integral & Time to best (s) \\\\", "\\midrule"]
    for a, r in g.iterrows():
        tab.append(f"{a} & {r.primal_integral:.3f} & {r.ttb_mean:.1f} \\\\")
        o.line(f"- {a} : intégrale primale {r.primal_integral:.3f}, temps jusqu'à la meilleure solution {r.ttb_mean:.1f} s.")
    tab += ["\\bottomrule", "\\end{tabular}"]
    o.tables["primal"] = "\n".join(tab)
    o.line()


# ---------------------------------------------------------------------------
def m3_hier(path, o):
    o.line("## m3 - Objectif hiérarchique (véhicules puis distance)")
    runs_file = Path(path) / "runs.jsonl"
    if not runs_file.exists():
        o.line(f"Non réalisé ({runs_file} absent)."); o.line(); return
    prof = config.PROFILES["hier"]
    runs = load_runs(runs_file, prof["time_limit"])
    if runs.empty:
        o.line("Aucune exécution."); o.line(); return
    g = runs[runs.feasible].groupby(["instance", "algo"]).agg(veh=("n_vehicles", "mean"), dist=("distance", "mean")).unstack()
    ref = pd.read_csv(config.DATA / "reference_keskin_catay2016.csv", comment="#").set_index("instance")
    fr, pr = "SISR-FR", "SISR-PR"
    gain = 100 * (g["dist"][fr] - g["dist"][pr]) / g["dist"][fr]
    dveh = g["veh"][fr] - g["veh"][pr]
    j = ref.join(g["veh"][pr].rename("vpr")).join(g["dist"][pr].rename("dpr")).join(g["veh"][fr].rename("vfr")).join(g["dist"][fr].rename("dfr"))
    gap_pr = 100 * (j.dpr - j.pr_distance) / j.pr_distance
    gap_fr = 100 * (j.dfr - j.fc_bks_distance) / j.fc_bks_distance
    o.m("hierVehFR", fmt((j.vfr - j.fc_bks_vehicles).mean())); o.m("hierVehPR", fmt((j.vpr - j.pr_vehicles).mean()))
    o.m("hierGapFR", fmt(gap_fr.mean())); o.m("hierGapPR", fmt(gap_pr.mean()))
    o.m("hierGain", fmt(gain.median())); o.m("hierDVeh", fmt(dveh.mean()))
    o.line(f"- SISR-FR vs BKS (recharge complète) : {(j.vfr - j.fc_bks_vehicles).mean():+.2f} véhicule, distance {gap_fr.mean():+.2f} %.")
    o.line(f"- SISR-PR vs Keskin & Çatay (recharge partielle) : {(j.vpr - j.pr_vehicles).mean():+.2f} véhicule, distance {gap_pr.mean():+.2f} %.")
    o.line(f"- Gain de la recharge partielle sous objectif hiérarchique : médiane {gain.median():.2f} % de distance, "
           f"{dveh.mean():.2f} véhicule économisé en moyenne.")
    o.line()


# ---------------------------------------------------------------------------
def main():
    ap = parser(__doc__)
    ap.add_argument("--hier", default=None, help="results folder of the 'hier' profile (optional)")
    args = ap.parse_args()
    name, prof = config.get_profile(args.profile)
    banner(f"STEP 10 - revision analyses (profile={name})")
    perf = pd.read_csv(config.PERF_FILE)
    coords = pd.read_csv(config.ISA_DIR / "coordinates.csv")
    model = json.loads((config.ISA_DIR / "model.json").read_text())
    o = Out()
    o.line(f"# Analyses de révision (profil {name})")
    o.line()
    m1_reference(perf, o)
    m2_exact(perf, coords, o)
    m2_decoder(perf, coords, o)
    m3_trivial(perf, coords, o)
    m2_nonlinear(perf, coords, o)
    m4_h1_sensitivity(coords, model, o)
    m1_policy_footprint(perf, coords, model, o)
    m8_primal(perf, o)
    speed = m6_calibration(o)
    r1_equal_cpu(perf, coords, speed, o)
    if args.hier:
        m3_hier(args.hier, o)
    (config.RESULTS / "revision.md").write_text("\n".join(o.md), encoding="utf-8")
    (config.ISA_DIR / "policy_footprint.json").write_text(json.dumps(o.data.get("policy_footprint", {})))
    latex = config.RESULTS / "latex"
    latex.mkdir(exist_ok=True)
    lines = ["% generated by scripts/10_revision.py - do not edit"] + [f"\\resdef{{{k}}}{{{v}}}" for k, v in o.macros.items()]
    (latex / "revision_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for k, t in o.tables.items():
        (latex / f"tab_{k}.tex").write_text(t + "\n", encoding="utf-8")
    if config.PAPER_DIR.exists():
        dst = config.PAPER_DIR / "generated"
        dst.mkdir(exist_ok=True)
        shutil.copy(latex / "revision_macros.tex", dst / "revision_macros.tex")
        for k in o.tables:
            shutil.copy(latex / f"tab_{k}.tex", dst / f"tab_{k}.tex")
        print(f"revision macros and tables copied to {dst}")
    print("\n".join(o.md))


if __name__ == "__main__":
    main()
