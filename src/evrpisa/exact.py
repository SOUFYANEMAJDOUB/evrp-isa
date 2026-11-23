"""Exact feasibility check of FULL recharging (critique M2).

With an unlimited fleet, an instance is feasible under full recharging (FR) if and
only if every customer can be served by its own route  0 -> (stations)* -> c ->
(stations)* -> 0. Serving other customers first can only delay the vehicle and
consume energy (Euclidean distances, waiting allowed), so a customer that cannot be
served alone cannot be served in any route.

For one customer the check is exact:
  * T[p]  = earliest time at which the vehicle can LEAVE recharge point p with a full
            battery (Dijkstra over depot + stations; every station visit charges to Q);
  * R[s]  = shortest time from leaving station s full to the depot (Dijkstra);
  * the customer is servable if some predecessor p and some successor (depot or a
    station s) give a route that respects energy, the time window and the horizon.
Charging time uses the instance's own charging function (linear or piecewise-linear).
"""
from __future__ import annotations

import heapq
from typing import Dict, List

from .instance import Instance

INF = float("inf")
EPS = 1e-7


def _dijkstra_forward(inst: Instance, d, rp: List[int]) -> Dict[int, float]:
    r, Q, v, H = inst.r, inst.Q, inst.v, inst.due[0]
    T = {p: INF for p in rp}
    T[0] = inst.ready[0]
    heap = [(T[0], 0)]
    while heap:
        t, p = heapq.heappop(heap)
        if t > T[p] + EPS:
            continue
        for s in rp:
            if s == 0 or s == p:
                continue
            e = r * d[p][s]
            if e > Q + EPS:
                continue
            ts = t + d[p][s] / v + inst.charge_time(Q - e, Q)
            if ts <= H + EPS and ts < T[s] - EPS:
                T[s] = ts
                heapq.heappush(heap, (ts, s))
    return T


def _dijkstra_to_depot(inst: Instance, d, stations: List[int]) -> Dict[int, float]:
    """R[s] = minimal time from leaving station s with a full battery to the depot."""
    r, Q, v = inst.r, inst.Q, inst.v
    R = {s: (d[s][0] / v if r * d[s][0] <= Q + EPS else INF) for s in stations}
    heap = [(R[s], s) for s in stations if R[s] < INF]
    heapq.heapify(heap)
    while heap:
        t, s2 = heapq.heappop(heap)
        if t > R[s2] + EPS:
            continue
        for s in stations:                       # edge s -> s2, charging at s2 to full
            if s == s2:
                continue
            e = r * d[s][s2]
            if e > Q + EPS:
                continue
            cand = d[s][s2] / v + inst.charge_time(Q - e, Q) + t
            if cand < R[s] - EPS:
                R[s] = cand
                heapq.heappush(heap, (cand, s))
    return R


def fr_unservable_customers(inst: Instance) -> List[int]:
    """Customers that no route can serve under full recharging (empty list = FR feasible)."""
    d = inst.dist_matrix()
    r, Q, v, H = inst.r, inst.Q, inst.v, inst.due[0]
    stations = [s for s in inst.stations]
    rp = [0] + stations
    T = _dijkstra_forward(inst, d, rp)
    R = _dijkstra_to_depot(inst, d, stations)
    bad = []
    for c in inst.customers:
        if inst.demand[c] > inst.C + EPS:
            bad.append(c)
            continue
        ok = False
        for p in rp:
            if T[p] == INF:
                continue
            e1 = r * d[p][c]
            if e1 > Q + EPS:
                continue
            arr = T[p] + d[p][c] / v
            if arr > inst.due[c] + EPS:
                continue
            dep = max(arr, inst.ready[c]) + inst.service[c]
            left = Q - e1
            if r * d[c][0] <= left + EPS and dep + d[c][0] / v <= H + EPS:
                ok = True
                break
            for s in stations:
                if R[s] == INF:
                    continue
                e2 = r * d[c][s]
                if e2 > left + EPS:
                    continue
                t_end = dep + d[c][s] / v + inst.charge_time(left - e2, Q) + R[s]
                if t_end <= H + EPS:
                    ok = True
                    break
            if ok:
                break
        if not ok:
            bad.append(c)
    return bad
