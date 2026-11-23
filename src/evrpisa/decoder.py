"""Route evaluation with implicit recharging-station insertion.

All algorithms of the portfolio manipulate *customer sequences* only. A route
(tuple of customer indices) is turned into a full path depot -> ... -> depot by
the decoder below, which

  1. places recharging stations greedily (pass 1, energy feasibility, using a
     one-step look-ahead that guarantees that a station can always be reached
     from the current node);
  2. schedules the path (pass 2) under a charging policy:
        * 'FR'  full recharge at every station visit;
        * 'PR'  partial recharge: charge exactly the energy required to reach
                the next recharging point (station or final depot);
     and checks time windows, capacity and the depot horizon.

The decoder is a heuristic: a route rejected by it may be feasible with another
station choice. This limitation is shared by all algorithms of the portfolio
(they use the same decoder), so it does not bias their comparison; it is
discussed in the paper (threats to validity).

Hot loops are pure Python (no numpy) so that the module also runs under PyPy.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from .instance import Instance

INF = float("inf")
EPS = 1e-7
EXACT_FR = False     # DP station placement fallback under full recharging (see _fallback);
                     # off in the main campaign, used by scripts/11_decoder_check.py


class Evaluator:
    def __init__(self, inst: Instance, policy: str = "PR", n_cand: int = 6,
                 cache_size: int = 400_000, exact_fr: bool | None = None):
        assert policy in ("PR", "FR")
        self.inst = inst
        self.policy = policy
        self.d = inst.dist_matrix()
        n = inst.n_nodes
        self.n = n
        self.v = inst.v
        self.Q = inst.Q
        self.r = inst.r
        self.C = inst.C
        self.demand = inst.demand
        self.ready = inst.ready
        self.due = inst.due
        self.service = inst.service
        self.is_station = [k == "f" for k in inst.kind]
        self.stations = inst.stations
        self.customers = inst.customers
        d = self.d
        st = self.stations
        # nearest recharging point (station or depot) from every node
        self.dmin_st = []
        self.nearest_st = []
        for i in range(n):
            best, arg = INF, -1
            for f in st:
                if f != i and d[i][f] < best:
                    best, arg = d[i][f], f
            if d[i][0] < best and i != 0:
                best, arg = d[i][0], 0
            self.dmin_st.append(best if arg >= 0 else 0.0)
            self.nearest_st.append(arg)
        # candidate stations between i and j sorted by detour (computed lazily)
        self.n_cand = n_cand
        self._cand: Dict[Tuple[int, int], List[int]] = {}
        # cheap time-window compatibility (customer/depot level, ignoring stations)
        self.can_follow = [[(inst.ready[i] + inst.service[i] + d[i][j] / inst.v) <= inst.due[j] + EPS
                            for j in range(n)] for i in range(n)]
        self.cache: Dict[Tuple[int, ...], Tuple[bool, float, Tuple[int, ...]]] = {}
        self.cache_size = cache_size
        self.exact_fr = EXACT_FR if exact_fr is None else exact_fr
        self.n_fallback = 0
        self._unservable = None
        self.n_dp_ops = 0     # elementary operations of the FR placement DP (counted as work)
        self.n_evals = 0      # true evaluations (cache misses)
        self.n_calls = 0      # all evaluation requests (cache hits included)

    # ----------------------------------------------------------------------
    DP_LABELS = 10        # non-dominated labels kept per position in the FR placement DP
    DP_OP_WEIGHT = 0.116  # CPU cost of one DP operation relative to a full evaluation (measured)
    CALL_WEIGHT = 0.075   # CPU cost of a cache hit relative to a full evaluation (measured)

    def work(self) -> float:
        """Deterministic, machine-independent measure of search effort ("work units"):
        full route evaluations + 0.075 x evaluation requests answered from the cache.
        Calibrated so that one work unit ~ the same CPU time for every algorithm."""
        return self.n_evals + self.CALL_WEIGHT * self.n_calls + self.DP_OP_WEIGHT * self.n_dp_ops

    def cand(self, i: int, j: int) -> List[int]:
        key = (i, j)
        c = self._cand.get(key)
        if c is None:
            d = self.d
            lst = sorted(self.stations, key=lambda f: d[i][f] + d[f][j])[: self.n_cand]
            ns = self.nearest_st[i]
            if ns > 0 and ns not in lst:
                lst.append(ns)
            c = [f for f in lst if f != i]
            self._cand[key] = c
        return c

    # ----------------------------------------------------------------------
    def evaluate(self, route: Sequence[int]) -> Tuple[bool, float, Tuple[int, ...]]:
        """Return (feasible, distance, full_path) of a customer sequence."""
        self.n_calls += 1
        key = tuple(route)
        res = self.cache.get(key)
        if res is not None:
            return res
        res = self._evaluate(key)
        if len(self.cache) >= self.cache_size:
            self.cache.clear()
        self.cache[key] = res
        return res

    def _evaluate(self, route: Tuple[int, ...]) -> Tuple[bool, float, Tuple[int, ...]]:
        self.n_evals += 1
        if not route:
            return True, 0.0, (0, 0)
        dem = self.demand
        load = 0.0
        for c in route:
            load += dem[c]
        if load > self.C + EPS:
            return False, INF, ()
        d, r, Q = self.d, self.r, self.Q
        dmin = self.dmin_st
        # ---------------- pass 1: station placement (energy) -------------
        path = [0]
        e = Q
        prev = 0
        last = len(route)
        for idx in range(last + 1):
            j = route[idx] if idx < last else 0
            need_after = 0.0 if idx == last else r * dmin[j]
            cost = r * d[prev][j]
            if e - cost >= need_after - EPS:
                e -= cost
                path.append(j)
                prev = j
                continue
            ok = False
            for f in self.cand(prev, j):
                if r * d[prev][f] <= e + EPS and Q - r * d[f][j] >= need_after - EPS:
                    path.append(f)
                    path.append(j)
                    e = Q - r * d[f][j]
                    prev = j
                    ok = True
                    break
            if not ok:
                return self._fallback(route)
        # ---------------- pass 2: schedule under charging policy ---------
        ok, dist = self._schedule(path)
        if not ok:
            return self._fallback(route)
        return True, dist, tuple(path)

    # ----------------------------------------------------------------------
    def _fallback(self, route: Tuple[int, ...]) -> Tuple[bool, float, Tuple[int, ...]]:
        """Under FULL recharging, the greedy placement (stations as late as possible, battery
        nearly empty) makes every recharge long and may violate time windows although
        another placement is feasible. When the greedy decoder fails under FR, an exact
        label-setting placement (at most one station per arc, among the candidate stations
        of the arc) is tried, after cheap necessary conditions.
        PR keeps the greedy placement: the measured PR gain is therefore conservative."""
        if self.policy != "FR" or not self.exact_fr:
            return False, INF, ()
        # cheap necessary conditions (most failures stop here)
        if self._unservable is None:
            from .exact import fr_unservable_customers
            self._unservable = set(fr_unservable_customers(self.inst))
        if self._unservable and any(c in self._unservable for c in route):
            return False, INF, ()
        d, v, ready, due, service = self.d, self.v, self.ready, self.due, self.service
        t, i = ready[0], 0
        for j in route:                       # time windows with direct arcs and no recharge:
            t += d[i][j] / v                  # recharges and detours can only delay arrivals
            if t > due[j] + EPS:
                return False, INF, ()
            t = max(t, ready[j]) + service[j]
            i = j
        if t + d[i][0] / v > due[0] + EPS:
            return False, INF, ()
        self.n_fallback += 1
        return self._dp_fr(route)

    def _dp_fr(self, route: Tuple[int, ...]) -> Tuple[bool, float, Tuple[int, ...]]:
        d, r, Q, v = self.d, self.r, self.Q, self.v
        ready, due, service = self.ready, self.due, self.service
        ct = self.inst.charge_time
        cap = self.DP_LABELS
        seq = list(route) + [0]
        # label = (distance, departure time, energy, last node, parent label, station or -1)
        labels = [(0.0, ready[0], Q, 0, None, -1)]
        ops = 0
        for j in seq:
            lim = due[j] + EPS
            new = []
            for lab in labels:
                dist, t, e, i = lab[0], lab[1], lab[2], lab[3]
                dij = d[i][j]
                ne = e - r * dij
                if ne >= -EPS:
                    arr = t + dij / v
                    if arr <= lim:
                        new.append((dist + dij, arr if j == 0 else max(arr, ready[j]) + service[j],
                                    ne, j, lab, -1))
                for f in self.cand(i, j):
                    ops += 1
                    dif = d[i][f]
                    ef = e - r * dif
                    if ef < -EPS:
                        continue
                    dfj = d[f][j]
                    ne = Q - r * dfj
                    if ne < -EPS:
                        continue
                    ta = t + dif / v
                    if ta > due[f] + EPS:
                        continue
                    arr = ta + ct(max(ef, 0.0), Q) + dfj / v
                    if arr > lim:
                        continue
                    new.append((dist + dif + dfj, arr if j == 0 else max(arr, ready[j]) + service[j],
                                ne, j, lab, f))
            ops += len(labels)
            if not new:
                self.n_dp_ops += ops
                return False, INF, ()
            # Pareto filter on (distance min, time min, energy max)
            new.sort(key=lambda x: (x[0], x[1], -x[2]))
            kept = []
            for lab in new:
                t1, e1 = lab[1] + EPS, lab[2] - EPS
                for k in kept:
                    if k[1] <= t1 and k[2] >= e1:
                        break
                else:
                    kept.append(lab)
                    if len(kept) >= cap:
                        break
            labels = kept
        self.n_dp_ops += ops
        lab = labels[0]
        best = lab[0]
        path = []
        while lab is not None:
            path.append(lab[3])
            if lab[5] >= 0:
                path.append(lab[5])
            lab = lab[4]
        return True, best, tuple(reversed(path))

    def _schedule(self, path: List[int]) -> Tuple[bool, float]:
        d, r, Q, v = self.d, self.r, self.Q, self.v
        inst = self.inst
        is_st = self.is_station
        ready, due, service = self.ready, self.due, self.service
        L = len(path)
        # energy needed from each recharge point to the next one (PR policy)
        seg_need = [0.0] * L
        if self.policy == "PR":
            acc = 0.0
            for k in range(L - 1, 0, -1):
                acc += r * d[path[k - 1]][path[k]]
                if is_st[path[k - 1]] or k - 1 == 0:
                    seg_need[k - 1] = acc
                    acc = 0.0
        t = ready[0]
        e = Q
        dist = 0.0
        for k in range(1, L):
            i, j = path[k - 1], path[k]
            dij = d[i][j]
            dist += dij
            t += dij / v
            e -= r * dij
            if e < -EPS:
                return False, INF
            if is_st[j]:
                if t > due[j] + EPS:
                    return False, INF
                target = Q if self.policy == "FR" else min(Q, max(e, seg_need[k]))
                t += inst.charge_time(e, target)
                e = target
            elif j == 0:
                if t > due[0] + EPS:
                    return False, INF
            else:
                if t > due[j] + EPS:
                    return False, INF
                if t < ready[j]:
                    t = ready[j]
                t += service[j]
        return True, dist

    # ----------------------------------------------------------------------
    def route_cost(self, route: Sequence[int]) -> float:
        ok, dist, _ = self.evaluate(route)
        return dist if ok else INF

    def describe(self, route: Sequence[int]) -> dict:
        ok, dist, path = self.evaluate(route)
        n_st = sum(1 for p in path[1:-1] if self.is_station[p])
        return {"feasible": ok, "distance": dist, "path": list(path), "n_station_visits": n_st}
