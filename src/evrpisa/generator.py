"""Parametric E-VRPTW instance generator.

Every instance is defined by a parameter vector theta (the "genotype"), which
makes it possible (i) to sample the instance space with a Latin hypercube and
(ii) to evolve instances towards empty regions of the instance space (step 07).

Grid [0,100]^2, speed v = 1, consumption r = 1, as in Schneider et al. (2014).
A recharging station is always located at the depot (like station S0).

Parameters in theta (all in [0,1], mapped below):
    pattern      spatial pattern: R (<1/3), C (<2/3), RC
    n_clusters   3..8 clusters (C / RC)
    cluster_sd   cluster spread 3..10
    depot_pos    0 = central depot, 1 = corner-ish depot
    n_stations   number of stations (incl. the depot copy) 3..30
    align        share of stations placed close to customer clusters (vs uniform)
    autonomy     driving range R = Q/r relative to the mean depot-customer distance, 0.8..4.0
    horizon      depot horizon multiplier 1.3..5.0
    tw_width     time-window width as fraction of the horizon, 0.03..0.6
    tw_free      share of customers without time window 0..0.6
    service      service time 0..90
    capacity     customers per vehicle on average (capacity-wise) 5..25
    charge_time  full-charge time as fraction of the horizon 0.03..0.45
    nonlinear    linear (<0.5) or piecewise-linear concave charging (>=0.5)
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

from .decoder import Evaluator
from .instance import Instance

PARAMS = ["pattern", "n_clusters", "cluster_sd", "depot_pos", "n_stations", "align",
          "autonomy", "horizon", "tw_width", "tw_free", "service", "capacity",
          "charge_time", "nonlinear"]


def _lin(u: float, a: float, b: float) -> float:
    return a + (b - a) * float(np.clip(u, 0.0, 1.0))


def decode_theta(theta: np.ndarray) -> Dict[str, float]:
    t = dict(zip(PARAMS, theta))
    pat = "R" if t["pattern"] < 1 / 3 else ("C" if t["pattern"] < 2 / 3 else "RC")
    return {
        "pattern": pat,
        "n_clusters": int(round(_lin(t["n_clusters"], 3, 8))),
        "cluster_sd": _lin(t["cluster_sd"], 3.0, 10.0),
        "depot_pos": "center" if t["depot_pos"] < 0.5 else "offset",
        "n_stations": int(round(_lin(t["n_stations"], 3, 30))),
        "align": _lin(t["align"], 0.0, 1.0),
        "autonomy": _lin(t["autonomy"], 0.8, 4.0),
        "horizon": _lin(t["horizon"], 1.3, 5.0),
        "tw_width": _lin(t["tw_width"], 0.03, 0.6),
        "tw_free": _lin(t["tw_free"], 0.0, 0.6),
        "service": _lin(t["service"], 0.0, 90.0),
        "capacity": _lin(t["capacity"], 5.0, 25.0),
        "charge_time": _lin(t["charge_time"], 0.03, 0.45),
        "nonlinear": "pwl" if t["nonlinear"] >= 0.5 else "linear",
    }


def generate(theta: np.ndarray, n_customers: int, seed: int, name: str,
             source: str = "generated") -> Optional[Instance]:
    """Generate one instance; returns None if it cannot be made feasible."""
    p = decode_theta(np.asarray(theta, dtype=float))
    rng = np.random.default_rng(seed)
    G = 100.0
    # ------------------------------------------------------------ customers
    n = n_customers
    if p["pattern"] == "R":
        pts = rng.uniform(0, G, size=(n, 2))
    else:
        k = p["n_clusters"]
        centers = rng.uniform(15, G - 15, size=(k, 2))
        n_cl = n if p["pattern"] == "C" else n // 2
        lab = rng.integers(0, k, size=n_cl)
        cl = centers[lab] + rng.normal(0, p["cluster_sd"], size=(n_cl, 2))
        if p["pattern"] == "RC":
            cl = np.vstack([cl, rng.uniform(0, G, size=(n - n_cl, 2))])
        pts = np.clip(cl, 0, G)
    depot = np.array([G / 2, G / 2]) if p["depot_pos"] == "center" else rng.uniform([10, 10], [35, 35])
    # ------------------------------------------------------------- stations
    ns = p["n_stations"] - 1                       # + depot copy
    n_al = int(round(p["align"] * ns))
    idx = rng.choice(n, size=min(n_al, n), replace=False) if n_al else []
    st_al = pts[idx] + rng.normal(0, 4.0, size=(len(idx), 2)) if n_al else np.zeros((0, 2))
    st_un = rng.uniform(0, G, size=(ns - len(st_al), 2))
    stations = np.clip(np.vstack([depot[None, :], st_al, st_un]), 0, G)
    # ---------------------------------------------------------- energy (Q)
    dmean_dep = float(np.mean(np.linalg.norm(pts - depot, axis=1)))
    R = p["autonomy"] * dmean_dep
    # every customer must be within R/2 of some station (otherwise trivially infeasible)
    dcs = np.linalg.norm(pts[:, None, :] - stations[None, :, :], axis=2).min(axis=1)
    R = max(R, 2.05 * float(dcs.max()))
    Q, r_cons = R, 1.0
    # ---------------------------------------------------------- time windows
    service = p["service"]
    full_ct_frac = p["charge_time"]
    dmax_dep = float(np.max(np.linalg.norm(pts - depot, axis=1)))
    base_H = 2 * dmax_dep + service
    H = p["horizon"] * base_H
    full_ct = full_ct_frac * H
    H += full_ct                                  # leave room for at least one recharge
    g = full_ct / Q                               # linear part; pwl stretches the tail
    nonlinear = p["nonlinear"]
    mult = [1.0, 2.5, 5.0]
    if nonlinear == "pwl":                        # keep the full-charge time equal to full_ct
        g = full_ct / (Q * (0.8 * mult[0] + 0.1 * mult[1] + 0.1 * mult[2]))
    width = p["tw_width"] * H
    ready, due = [], []
    for i in range(n):
        d0 = float(np.linalg.norm(pts[i] - depot))
        if rng.random() < p["tw_free"]:
            ready.append(0.0); due.append(H)
            continue
        lo, hi = d0, max(d0, H - d0 - service)
        centre = rng.uniform(lo, hi)
        a = max(0.0, centre - width / 2)
        b = min(H - d0 - service, centre + width / 2)
        b = max(b, a + 1.0, d0)
        ready.append(round(a, 2)); due.append(round(b, 2))
    demand = rng.integers(1, 51, size=n).astype(float)
    Ccap = float(round(p["capacity"] * demand.mean()))
    Ccap = max(Ccap, float(demand.max()))
    # ------------------------------------------------------------- assemble
    xs = [float(depot[0])] + [float(s[0]) for s in stations] + [float(c[0]) for c in pts]
    ys = [float(depot[1])] + [float(s[1]) for s in stations] + [float(c[1]) for c in pts]
    m = len(stations)
    kind = ["d"] + ["f"] * m + ["c"] * n
    inst = Instance(
        name=name, x=[round(v, 2) for v in xs], y=[round(v, 2) for v in ys], kind=kind,
        demand=[0.0] * (m + 1) + demand.tolist(),
        ready=[0.0] * (m + 1) + ready, due=[H] * (m + 1) + due,
        service=[0.0] * (m + 1) + [service] * n,
        Q=round(Q, 4), C=Ccap, r=r_cons, g=round(g, 6), v=1.0,
        charging=nonlinear, source=source,
        meta={"theta": [float(x) for x in theta], "params": p, "seed": int(seed)},
    )
    return make_feasible(inst)


def make_feasible(inst: Instance, max_rounds: int = 30) -> Optional[Instance]:
    """Ensure every single-customer route is feasible (PR policy) by widening windows,
    then (if needed) slightly increasing the battery. Records the repairs in meta."""
    widened, q_up = 0, 0
    for _ in range(max_rounds):
        ev = Evaluator(inst, "PR")
        bad = [c for c in inst.customers if not ev.evaluate((c,))[0]]
        if not bad:
            inst.meta["repairs"] = {"widened_windows": widened, "battery_increases": q_up}
            return inst
        # energy problem? (route infeasible even without time windows)
        energy_bad = []
        for c in bad:
            save = (inst.ready[c], inst.due[c])
            inst.ready[c], inst.due[c] = 0.0, inst.due[0]
            if not Evaluator(inst, "PR").evaluate((c,))[0]:
                energy_bad.append(c)
            inst.ready[c], inst.due[c] = save
        if energy_bad:
            inst.Q = round(inst.Q * 1.05, 4)
            q_up += 1
            continue
        for c in bad:
            inst.due[c] = min(inst.due[0], inst.due[c] + 0.1 * inst.due[0])
            inst.ready[c] = max(0.0, inst.ready[c] - 0.1 * inst.due[0])
            widened += 1
    return None


def latin_hypercube(n: int, seed: int) -> np.ndarray:
    from scipy.stats import qmc
    return qmc.LatinHypercube(d=len(PARAMS), seed=seed).random(n)
