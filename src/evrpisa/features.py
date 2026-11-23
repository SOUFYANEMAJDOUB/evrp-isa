"""Instance features for the E-VRPTW instance space.

Two families:
  * CLASSIC  features adapted from the VRP / VRPTW literature
  * ENERGY   new features describing the energy structure of the instance and
             its interaction with time windows (contribution of the paper)

All features are scale-free (ratios or normalised quantities) so that instances
on different grids / horizons are comparable. Notation follows the paper:
R = Q / r (driving range), F = stations (incl. depot copy), H = depot horizon.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree, connected_components
from scipy.spatial.distance import cdist

from .instance import Instance

CLASSIC = [
    "demand_ratio", "demand_cv", "tw_width_mean", "tw_width_cv", "tw_tight_share",
    "tw_free_share", "service_ratio", "temporal_compat", "single_trip_slack",
    "clark_evans", "nn_cv", "depot_eccentricity", "spatial_spread",
]
ENERGY = [
    "autonomy_ratio", "autonomy_depot", "station_density", "station_coverage",
    "energy_isolation_max", "energy_isolation_mean", "energy_linked_pairs",
    "mst_recharge_bound", "recharges_per_route_lb", "station_alignment",
    "station_graph_density", "station_components", "depot_station_share",
    "time_energy_coupling", "critical_slack_share", "charging_burden", "nonlinearity",
]
ALL_FEATURES = CLASSIC + ENERGY


def compute_features(inst: Instance) -> Dict[str, float]:
    P = np.column_stack([inst.x, inst.y]).astype(float)
    cust = np.array(inst.customers)
    stat = np.array(inst.stations)
    n = len(cust)
    Pc, Ps, p0 = P[cust], P[stat], P[0]
    q = np.array(inst.demand)[cust]
    e = np.array(inst.ready)[cust]
    l = np.array(inst.due)[cust]
    s = np.array(inst.service)[cust]
    H = float(inst.due[0])
    v = inst.v
    R = inst.Q / inst.r
    Dcc = cdist(Pc, Pc)
    d0 = np.linalg.norm(Pc - p0, axis=1)
    Dcs = cdist(Pc, Ps)                        # customers x stations (depot copy included)
    dmin_st = Dcs.min(axis=1)
    tri = Dcc[np.triu_indices(n, 1)]
    dbar = float(tri.mean())
    f: Dict[str, float] = {}

    # ------------------------------------------------------------- CLASSIC
    k_cap = max(1.0, np.ceil(q.sum() / inst.C))
    f["demand_ratio"] = float(q.sum() / inst.C / n)          # vehicles per customer (capacity LB)
    f["demand_cv"] = float(q.std() / max(q.mean(), 1e-9))
    w = l - e
    f["tw_width_mean"] = float(w.mean() / H)
    f["tw_width_cv"] = float(w.std() / max(w.mean(), 1e-9))
    f["tw_tight_share"] = float(np.mean(w < 0.1 * H))
    f["tw_free_share"] = float(np.mean(w >= 0.95 * H))
    f["service_ratio"] = float(s.mean() / H)
    # share of ordered pairs (i, j) such that j can be served right after i
    compat = (e[:, None] + s[:, None] + Dcc / v) <= l[None, :]
    np.fill_diagonal(compat, False)
    f["temporal_compat"] = float(compat.sum() / (n * (n - 1)))
    # slack of the direct round trip 0 -> i -> 0, relative to the horizon
    arr = np.maximum(d0 / v, e)
    f["single_trip_slack"] = float(np.mean((H - (arr + s + d0 / v)) / H))
    # spatial structure
    nn = np.sort(Dcc + np.eye(n) * 1e9, axis=1)[:, 0]
    xmin, ymin = Pc.min(axis=0)
    xmax, ymax = Pc.max(axis=0)
    area = max((xmax - xmin) * (ymax - ymin), 1e-9)
    f["clark_evans"] = float(nn.mean() / (0.5 * np.sqrt(area / n)))   # <1 clustered, ~1 random
    f["nn_cv"] = float(nn.std() / max(nn.mean(), 1e-9))
    centroid = Pc.mean(axis=0)
    diam = float(np.sqrt(area * 2))
    f["depot_eccentricity"] = float(np.linalg.norm(p0 - centroid) / diam)
    f["spatial_spread"] = float(dbar / diam)

    # -------------------------------------------------------------- ENERGY
    f["autonomy_ratio"] = float(R / dbar)
    f["autonomy_depot"] = float(R / (2 * d0.max()))           # <1: farthest customer needs a recharge
    f["station_density"] = float(len(stat) / n)
    f["station_coverage"] = float(np.mean(dmin_st <= R / 4))   # customers "safe" w.r.t. energy
    iso = dmin_st / R
    f["energy_isolation_max"] = float(iso.max())
    f["energy_isolation_mean"] = float(iso.mean())
    # pairs that cannot be chained without a recharge even when leaving a station full
    linked = (dmin_st[:, None] + Dcc + dmin_st[None, :]) > R
    np.fill_diagonal(linked, False)
    f["energy_linked_pairs"] = float(linked.sum() / (n * (n - 1)))
    # MST-based lower bound on energy / battery
    Pall = np.vstack([p0[None, :], Pc])
    mst = minimum_spanning_tree(cdist(Pall, Pall)).sum()
    f["mst_recharge_bound"] = float(inst.r * mst / inst.Q)
    f["recharges_per_route_lb"] = float(max(0.0, inst.r * mst / inst.Q - k_cap) / k_cap)
    # alignment of stations with customers (symmetric chamfer distance / range)
    dsc = cdist(Ps, Pc).min(axis=1)
    f["station_alignment"] = float((dmin_st.mean() + dsc.mean()) / 2 / R)
    # station network: edges between recharge points reachable on one battery
    Dss = cdist(Ps, Ps)
    A = (Dss <= R).astype(int)
    np.fill_diagonal(A, 0)
    m = len(stat)
    f["station_graph_density"] = float(A.sum() / max(1, m * (m - 1)))
    f["station_components"] = float(connected_components(A, directed=False)[0])
    near = np.argmin(Dcs, axis=1)
    dep_like = np.linalg.norm(Ps - p0, axis=1) < 1e-6
    f["depot_station_share"] = float(np.mean(dep_like[near]))
    # time-energy interaction
    full_ct = inst.full_charge_time()
    f["time_energy_coupling"] = float(full_ct / max(w.mean(), 1e-9))
    # time of a detour to the nearest station + recharge of the detour energy
    detour_t = 2 * dmin_st / v + np.array([inst.charge_time(0.0, min(inst.Q, 2 * inst.r * d))
                                           for d in dmin_st])
    f["critical_slack_share"] = float(np.mean(detour_t > w))
    # estimated charging time per route relative to the horizon
    extra_energy = max(0.0, inst.r * mst - inst.Q * k_cap)
    f["charging_burden"] = float(inst.charge_time(0.0, min(inst.Q, extra_energy / k_cap)) / H)
    # share of a full-charge time spent above 80% SoC (0 for linear charging)
    t80 = inst.charge_time(0.0, 0.8 * inst.Q)
    lin_share = 0.2
    f["nonlinearity"] = max(0.0, float((full_ct - t80) / max(full_ct, 1e-9) - lin_share)) if full_ct > 0 else 0.0
    return f
