"""STEP 08 - Figures of the article (PDF), copied into <PAPER_DIR>/figures/.

The article includes a figure automatically when the PDF exists; otherwise it shows a red
placeholder box. Colours: Okabe-Ito colour-blind safe palette, single-hue sequential maps.
"""
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

from _common import parser, banner, config  # noqa: E402

OKABE = {"ALNS-FR": "#E69F00", "ALNS-PR": "#0072B2", "SISR-FR": "#D55E00", "SISR-PR": "#009E73", "ILS-PR": "#CC79A7"}
SRC = {"generated": ("#BBBBBB", "o", 14, "Generated"),
       "evolved": ("#56B4E9", "^", 18, "Evolved (gap filling)"),
       "schneider": ("#000000", "s", 26, "Schneider et al. (2014)")}

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def boundary_patch(ax, model):
    b = np.array(model["boundary"])
    ax.add_patch(Polygon(b, closed=True, fill=False, ls="--", lw=0.8, ec="#555555"))
    ax.set_xlabel("$z_1$"); ax.set_ylabel("$z_2$")
    ax.set_aspect("equal", adjustable="datalim")


def fig_sources(c, model, out):
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    boundary_patch(ax, model)
    for s, (col, mk, sz, lab) in SRC.items():
        d = c[c.source == s]
        if len(d):
            ax.scatter(d.z1, d.z2, s=sz, c=col, marker=mk, label=f"{lab} (n={len(d)})",
                       edgecolors="white" if s != "generated" else "none", linewidths=0.4, zorder=3 if s == "schneider" else 2)
    S = c[c.source == "schneider"][["z1", "z2"]].to_numpy()
    if len(S) >= 3:
        from scipy.spatial import ConvexHull
        h = S[ConvexHull(S).vertices]
        ax.add_patch(Polygon(h, closed=True, fill=True, fc="#000000", alpha=0.07, ec="none", zorder=1))
        ax.add_patch(Polygon(h, closed=True, fill=False, ec="#000000", lw=1.1, zorder=4,
                             label="Convex hull of the benchmark"))
    # legend below the axes, so that it never hides instances
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=7)
    fig.savefig(out / "fig_instance_space.pdf"); plt.close(fig)


def fig_features(c, model, out):
    feats = model["selected_features"][:8]
    ncol = 4
    nrow = int(np.ceil(len(feats) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(7.2, 1.9 * nrow), squeeze=False)
    for ax, f in zip(axs.ravel(), feats):
        v = c[f].to_numpy(float)
        lo, hi = np.nanpercentile(v, [2, 98])
        sc = ax.scatter(c.z1, c.z2, c=np.clip(v, lo, hi), s=6, cmap="viridis", linewidths=0)
        ax.set_title(f.replace("_", " "))
        ax.set_xticks([]); ax.set_yticks([])
        b = np.array(model["boundary"])
        ax.add_patch(Polygon(b, closed=True, fill=False, ls="--", lw=0.6, ec="#555555"))
        fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
    for ax in axs.ravel()[len(feats):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "fig_feature_maps.pdf"); plt.close(fig)


def fig_footprints(c, model, out):
    algos = config.ALGORITHMS
    fig, axs = plt.subplots(1, len(algos), figsize=(1.9 * len(algos), 2.2), sharex=True, sharey=True)
    for ax, a in zip(axs, algos):
        good = c[f"good_{a}"].astype(bool)
        ax.scatter(c.z1[~good], c.z2[~good], s=5, c="#D0D0D0", linewidths=0, label="not good")
        ax.scatter(c.z1[good], c.z2[good], s=5, c=OKABE[a], linewidths=0, label="good")
        for fp in model["footprints"]:
            if fp["algo"] == a and fp["kind"] == "good":
                for p in fp["polygons"]:
                    ax.add_patch(Polygon(np.array(p), closed=True, fill=True, alpha=0.18, fc=OKABE[a], ec=OKABE[a], lw=0.8))
        b = np.array(model["boundary"])
        ax.add_patch(Polygon(b, closed=True, fill=False, ls="--", lw=0.6, ec="#555555"))
        ax.set_title(a); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out / "fig_footprints.pdf"); plt.close(fig)


def fig_pr_gain(c, model, out):
    fr, pr = config.PR_PAIR
    gain = 100 * (c[f"cost_{fr}"] - c[f"cost_{pr}"]) / c[f"cost_{fr}"]
    gain = gain.where(c[f"gap_{fr}"] < 100, 100.0).clip(lower=-5, upper=100)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    finite = gain[gain < 100]
    vmax = max(1.0, float(np.nanpercentile(finite, 95))) if len(finite) else 100.0
    sc = a1.scatter(c.z1, c.z2, c=np.clip(gain, 0, vmax), s=8, cmap="Blues",
                    edgecolors="#777777", linewidths=0.15)
    boundary_patch(a1, model)
    fig.colorbar(sc, ax=a1, label="PR gain over FR (%, capped)", fraction=0.046)
    # right panel: the refined region R** of H3' (battery tension x time-energy coupling)
    rule = config.H3_CONFIRM_RULE
    (fa, (_, ta)), (fb, (_, tb)) = list(rule.items())[:2]
    xa, xb = c[fa].astype(float), c[fb].astype(float)
    inR = ((xa <= ta) & (xb >= tb)).to_numpy()
    g = np.clip(gain, 0, vmax)
    sc2 = a2.scatter(xa, xb, c=g, s=10, cmap="Blues", edgecolors=np.where(inR, "#000000", "#BBBBBB"),
                     linewidths=0.4)
    a2.axvline(ta, ls=":", c="#555555", lw=0.8); a2.axhline(tb, ls=":", c="#555555", lw=0.8)
    a2.set_yscale("log")
    a2.set_xlabel(fa.replace("_", " ")); a2.set_ylabel(fb.replace("_", " ") + " (log)")
    a2.text(0.02, 0.97, "$R^{**}$", transform=a2.transAxes, va="top", fontsize=9)
    fig.colorbar(sc2, ax=a2, label="PR gain (%, capped)", fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / "fig_pr_gain.pdf"); plt.close(fig)


def fig_best(c, model, out):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, col, title in ((axs[0], "best_algo", "Best algorithm (observed)"),
                           (axs[1], "svm_selected", "Selected by PYTHIA (out-of-fold)")):
        for a, colr in OKABE.items():
            d = c[c[col] == a]
            ax.scatter(d.z1, d.z2, s=8, c=colr, linewidths=0, label=a)
        boundary_patch(ax, model)
        ax.set_title(title)
    axs[0].legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(out / "fig_best_algorithm.pdf"); plt.close(fig)


def fig_profiles(c, out):
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for a, col in OKABE.items():
        g = np.sort(c[f"gap_{a}"].to_numpy())
        ax.step(g, np.arange(1, len(g) + 1) / len(g), where="post", c=col, label=a, lw=1.4)
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlabel("gap to reference (%)"); ax.set_ylabel("share of instances")
    ax.axvline(config.GOOD_THRESHOLD, ls=":", c="#555555", lw=0.8)
    ax.legend(frameon=False)
    fig.savefig(out / "fig_performance_profiles.pdf"); plt.close(fig)


def main():
    ap = parser(__doc__)
    args = ap.parse_args()
    name, _ = config.get_profile(args.profile)
    banner(f"STEP 08 - figures (profile={name})")
    out = config.FIG_DIR
    out.mkdir(parents=True, exist_ok=True)
    model = json.loads((config.ISA_DIR / "model.json").read_text())
    c = pd.read_csv(config.ISA_DIR / "coordinates.csv")
    perf = pd.read_csv(config.PERF_FILE)
    cm = perf.pivot(index="instance", columns="algo", values="cost_mean")
    for a in config.ALGORITHMS:
        c[f"cost_{a}"] = c.instance.map(cm[a])
    fig_sources(c, model, out)
    fig_features(c, model, out)
    fig_footprints(c, model, out)
    fig_pr_gain(c, model, out)
    fig_best(c, model, out)
    fig_profiles(c, out)
    if config.PAPER_DIR.exists():
        dst = config.PAPER_DIR / "figures"
        dst.mkdir(exist_ok=True)
        for f in out.glob("*.pdf"):
            shutil.copy(f, dst / f.name)
        print(f"figures copied to {dst}")
    print("figures:", sorted(p.name for p in out.glob("*.pdf")))


if __name__ == "__main__":
    main()
