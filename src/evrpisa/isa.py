"""Instance Space Analysis (ISA) - a self-contained Python implementation.

Follows the stages of Smith-Miles & Munoz (2023) / MATILDA:
    PRELIM   preprocessing of features and performance, binary "good" labels
    SIFTED   feature selection
    PILOT    linear 2-D projection (Munoz et al. 2018)
    CLOISTER estimated boundary of the instance space
    TRACE    algorithm footprints (area, density, purity)
    PYTHIA   algorithm selection by SVM in the instance space

The implementation is deliberately simple and documented; a MATILDA-compatible
metadata.csv is also exported so that results can be cross-checked with the
reference toolkit.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, QhullError
from sklearn.cluster import DBSCAN
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC


# ---------------------------------------------------------------------------
# PRELIM
# ---------------------------------------------------------------------------
@dataclass
class Prelim:
    features: List[str]
    X: np.ndarray                  # transformed + standardised features (N x m)
    Y: np.ndarray                  # standardised performance (N x a), lower = better
    good: np.ndarray               # (N x a) bool
    gap: np.ndarray                # raw gaps (N x a)
    algos: List[str]
    instances: List[str]
    transformer: object = None
    bounds: Tuple[np.ndarray, np.ndarray] | None = None


def prelim(feat: pd.DataFrame, gap: pd.DataFrame, features: List[str], algos: List[str],
           good_threshold: float) -> Prelim:
    idx = gap.index.intersection(feat.index)
    F = feat.loc[idx, features].astype(float).to_numpy()
    # bound outliers (median +- 5 IQR), then Yeo-Johnson + z-score
    med = np.median(F, axis=0)
    iqr = np.subtract(*np.percentile(F, [75, 25], axis=0))
    iqr[iqr == 0] = 1.0
    lo, hi = med - 5 * iqr, med + 5 * iqr
    F = np.clip(F, lo, hi)
    pt = PowerTransformer(method="yeo-johnson", standardize=True)
    X = pt.fit_transform(F)
    G = gap.loc[idx, algos].to_numpy(float)
    Yr = np.log1p(np.clip(G, 0, None))                 # compress heavy tails
    Y = StandardScaler().fit_transform(Yr)
    good = G <= good_threshold
    return Prelim(features, X, Y, good, G, algos, list(idx), pt, (lo, hi))


# ---------------------------------------------------------------------------
# SIFTED
# ---------------------------------------------------------------------------
def sifted(pre: Prelim, n_target: int, min_abs_corr: float) -> Tuple[List[str], pd.DataFrame]:
    """Keep features correlated with performance, then one representative per cluster
    of mutually correlated features."""
    m = len(pre.features)
    C = np.array([[abs(np.corrcoef(pre.X[:, i], pre.Y[:, j])[0, 1]) for j in range(pre.Y.shape[1])]
                  for i in range(m)])
    C = np.nan_to_num(C)
    rel = C.max(axis=1)
    table = pd.DataFrame(C, index=pre.features, columns=pre.algos)
    table["max_abs_corr"] = rel
    cand = [i for i in range(m) if rel[i] >= min_abs_corr]
    if len(cand) < min(n_target, 3):                    # fall back to the most related features
        cand = list(np.argsort(-rel)[: max(n_target, 3)])
    if len(cand) <= n_target:
        sel = cand
    else:
        R = np.abs(np.corrcoef(pre.X[:, cand].T))
        D = 1.0 - np.nan_to_num(R)
        Z = linkage(D[np.triu_indices(len(cand), 1)], method="average")
        lab = fcluster(Z, t=n_target, criterion="maxclust")
        sel = []
        for c in np.unique(lab):
            members = [cand[k] for k in range(len(cand)) if lab[k] == c]
            sel.append(max(members, key=lambda i: rel[i]))
    names = [pre.features[i] for i in sorted(sel, key=lambda i: -rel[i])]
    table["selected"] = [f in names for f in pre.features]
    return names, table


# ---------------------------------------------------------------------------
# PILOT  (Munoz et al. 2018): min ||Xt - W A F||^2 with Xt = [F; Y]
# ---------------------------------------------------------------------------
@dataclass
class Pilot:
    A: np.ndarray                  # 2 x m projection
    B: np.ndarray                  # m x 2
    C: np.ndarray                  # a x 2
    Z: np.ndarray                  # N x 2 coordinates
    error: float
    r2_features: float
    r2_perf: float


def pilot(F: np.ndarray, Y: np.ndarray, restarts: int, seed: int) -> Pilot:
    Ft, Yt = F.T, Y.T                          # m x N, a x N
    m, a = Ft.shape[0], Yt.shape[0]
    Xt = np.vstack([Ft, Yt])
    rng = np.random.default_rng(seed)

    def unpack(th):
        A = th[: 2 * m].reshape(2, m)
        W = th[2 * m:].reshape(m + a, 2)
        return A, W

    def fg(th):
        A, W = unpack(th)
        Z = A @ Ft
        E = Xt - W @ Z
        f = (E ** 2).sum()
        gW = -2 * E @ Z.T
        gA = -2 * W.T @ E @ Ft.T
        return f, np.concatenate([gA.ravel(), gW.ravel()])

    best = None
    for _ in range(restarts):
        th0 = rng.uniform(-1, 1, size=2 * m + 2 * (m + a))
        res = minimize(fg, th0, jac=True, method="L-BFGS-B", options={"maxiter": 3000})
        if best is None or res.fun < best.fun:
            best = res
    A, W = unpack(best.x)
    Z = (A @ Ft).T
    Bm, Cm = W[:m], W[m:]
    ef = ((Ft - Bm @ Z.T) ** 2).sum() / max((Ft ** 2).sum(), 1e-12)
    ey = ((Yt - Cm @ Z.T) ** 2).sum() / max((Yt ** 2).sum(), 1e-12)
    return Pilot(A, Bm, Cm, Z, float(best.fun), 1 - ef, 1 - ey)


# ---------------------------------------------------------------------------
# CLOISTER: boundary from feasible combinations of feature extremes
# ---------------------------------------------------------------------------
def cloister(X: np.ndarray, A: np.ndarray, corr_thr: float) -> np.ndarray:
    m = X.shape[1]
    lo, hi = X.min(axis=0), X.max(axis=0)
    R = np.nan_to_num(np.corrcoef(X.T))
    if m > 14:                                   # 2^m corners would be too many
        raise ValueError("CLOISTER limited to <= 14 features")
    corners = np.array(list(itertools.product([0, 1], repeat=m)), dtype=bool)
    keep = np.ones(len(corners), dtype=bool)
    for i in range(m):
        for j in range(i + 1, m):
            if R[i, j] > corr_thr:
                keep &= corners[:, i] == corners[:, j]
            elif R[i, j] < -corr_thr:
                keep &= corners[:, i] != corners[:, j]
    if keep.sum() < 3:
        keep[:] = True
    P = np.where(corners[keep], hi, lo)
    Zb = P @ A.T
    Zall = np.vstack([Zb, X @ A.T])              # the boundary must contain observed instances
    hull = ConvexHull(Zall)
    return Zall[hull.vertices]


def polygon_area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def hull_area(points: np.ndarray) -> float:
    if len(points) < 3:
        return 0.0
    try:
        return float(ConvexHull(points).volume)
    except QhullError:
        return 0.0


def occupancy(Z: np.ndarray, boundary: np.ndarray, cells: int) -> Tuple[np.ndarray, np.ndarray]:
    """Grid over the boundary box: returns (valid cell mask, cell index of each point)."""
    xmin, ymin = boundary.min(axis=0)
    xmax, ymax = boundary.max(axis=0)
    xs = np.linspace(xmin, xmax, cells + 1)
    ys = np.linspace(ymin, ymax, cells + 1)
    cx, cy = (xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2
    centres = np.array([[a, b] for a in cx for b in cy])
    valid = MplPath(boundary).contains_points(centres).reshape(cells, cells)
    ix = np.clip(np.searchsorted(xs, Z[:, 0], side="right") - 1, 0, cells - 1)
    iy = np.clip(np.searchsorted(ys, Z[:, 1], side="right") - 1, 0, cells - 1)
    return valid, ix * cells + iy


def coverage(cell_idx: np.ndarray, valid: np.ndarray) -> float:
    vflat = valid.ravel()
    occ = np.zeros_like(vflat)
    occ[np.unique(cell_idx)] = True
    return float((occ & vflat).sum() / max(vflat.sum(), 1))


# ---------------------------------------------------------------------------
# TRACE: footprints
# ---------------------------------------------------------------------------
@dataclass
class Footprint:
    algo: str
    kind: str                      # 'good' or 'best'
    polygons: List[np.ndarray] = field(default_factory=list)
    area: float = 0.0              # normalised by the boundary area
    density: float = 0.0           # instances per unit (normalised) area
    purity: float = 0.0


def _eps(Z: np.ndarray, k: int = 5) -> float:
    from sklearn.neighbors import NearestNeighbors
    k = min(k, len(Z) - 1)
    if k < 1:
        return 1.0
    dist, _ = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)
    return float(np.median(dist[:, -1]) * 1.5)


def trace(Z: np.ndarray, label: np.ndarray, boundary_area: float, purity_thr: float,
          algo: str, kind: str) -> Footprint:
    fp = Footprint(algo, kind)
    pts = Z[label]
    if len(pts) < 3:
        return fp
    lab = DBSCAN(eps=_eps(Z), min_samples=3).fit_predict(pts)
    inside_all = np.zeros(len(Z), dtype=bool)
    total_area = 0.0
    for c in set(lab) - {-1}:
        P = pts[lab == c]
        if len(P) < 3:
            continue
        try:
            poly = P[ConvexHull(P).vertices]
        except QhullError:
            continue
        inside = MplPath(poly).contains_points(Z, radius=1e-9)
        inside |= np.isin(np.arange(len(Z)), np.where(label)[0][lab == c])
        pur = label[inside].mean() if inside.any() else 0.0
        if pur < purity_thr:
            continue
        fp.polygons.append(poly)
        total_area += polygon_area(poly)
        inside_all |= inside
    if fp.polygons:
        fp.area = total_area / boundary_area
        fp.density = inside_all.sum() / max(fp.area, 1e-12) / len(Z)
        fp.purity = float(label[inside_all].mean())
    return fp


# ---------------------------------------------------------------------------
# PYTHIA: SVM selector with out-of-fold predictions
# ---------------------------------------------------------------------------
def pythia(Z: np.ndarray, good: np.ndarray, gap: np.ndarray, algos: List[str], folds: int,
           seed: int) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Returns per-algorithm CV metrics, out-of-fold probabilities (N x a) and the
    index of the selected algorithm for each instance."""
    N, a = good.shape
    proba = np.zeros((N, a))
    rows = []
    for j in range(a):
        y = good[:, j].astype(int)
        if y.min() == y.max():                    # constant label
            proba[:, j] = y.mean()
            rows.append({"algo": algos[j], "accuracy": 1.0, "precision": float(y.mean()),
                         "recall": 1.0 if y.mean() > 0 else 0.0, "share_good": float(y.mean())})
            continue
        k = int(min(folds, np.bincount(y).min()))
        k = max(k, 2)
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        pred = np.zeros(N, dtype=int)
        for tr, te in skf.split(Z, y):
            inner = max(2, min(3, int(np.bincount(y[tr]).min())))
            grid = {"C": [0.1, 1, 10, 100], "gamma": ["scale", 0.1, 1.0]}
            gs = GridSearchCV(SVC(kernel="rbf", class_weight="balanced"), grid, cv=inner,
                              scoring="balanced_accuracy").fit(Z[tr], y[tr])
            # Platt scaling (sigmoid calibration) of the tuned SVM
            cal = CalibratedClassifierCV(clone(gs.best_estimator_), method="sigmoid", cv=inner,
                                         ensemble=False).fit(Z[tr], y[tr])
            proba[te, j] = cal.predict_proba(Z[te])[:, 1]
            pred[te] = gs.predict(Z[te])
        tp = int(((pred == 1) & (y == 1)).sum())
        rows.append({"algo": algos[j], "accuracy": float((pred == y).mean()),
                     "precision": tp / max(1, int(pred.sum())), "recall": tp / max(1, int(y.sum())),
                     "share_good": float(y.mean())})
    sbs = int(np.argmin(gap.mean(axis=0)))
    sel = np.argmax(proba + 1e-6 * (np.arange(a) == sbs), axis=1)
    return pd.DataFrame(rows), proba, sel
