"""Construction, insertion (repair) and removal (destroy) operators."""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

from .decoder import Evaluator, INF, EPS
from .solution import Solution


class Context:
    """Instance-derived data shared by operators (neighbour lists, relatedness)."""

    def __init__(self, ev: Evaluator, F: float = 0.0):
        self.ev = ev
        self.F = F
        inst = ev.inst
        self.cust = ev.customers
        d = ev.d
        self.dmax = max(max(row) for row in d) or 1.0
        self.H = max(inst.due[0], 1.0)
        self.qmax = max([inst.demand[c] for c in self.cust] + [1.0])
        # customers sorted by distance (neighbour lists)
        self.neigh = {c: sorted((o for o in self.cust if o != c), key=lambda o: d[c][o]) for c in self.cust}

    def relatedness(self, i: int, j: int, phi=9.0, chi=3.0, psi=2.0) -> float:
        ev = self.ev
        return (phi * ev.d[i][j] / self.dmax
                + chi * abs(ev.ready[i] - ev.ready[j]) / self.H
                + psi * abs(ev.demand[i] - ev.demand[j]) / self.qmax)


# ---------------------------------------------------------------------------
# insertion
# ---------------------------------------------------------------------------
def best_insertion(ev: Evaluator, route: List[int], base: float, c: int,
                   rng: Optional[random.Random] = None, blink: float = 0.0) -> Tuple[float, int]:
    """Cheapest feasible position of customer c in route (delta distance, position)."""
    load = 0.0
    for o in route:
        load += ev.demand[o]
    if load + ev.demand[c] > ev.C + EPS:
        return INF, -1
    cf = ev.can_follow
    best, bp = INF, -1
    L = len(route)
    for p in range(L + 1):
        prev = route[p - 1] if p > 0 else 0
        nxt = route[p] if p < L else 0
        if not (cf[prev][c] and cf[c][nxt]):
            continue
        if blink and rng is not None and rng.random() < blink:
            continue
        # heuristic pruning: customer-level detour usually under-estimates the real increase
        lb = ev.d[prev][c] + ev.d[c][nxt] - ev.d[prev][nxt]
        if lb >= best:
            continue
        cand = route[:p] + [c] + route[p:]
        cost = ev.route_cost(cand)
        if cost < INF:
            delta = cost - base
            if delta < best:
                best, bp = delta, p
    return best, bp


def _new_route_delta(ev: Evaluator, c: int, F: float) -> float:
    cost = ev.route_cost([c])
    return cost + F if cost < INF else INF


def repair_regret(sol: Solution, k_regret: int = 1, rng: Optional[random.Random] = None,
                  noise: float = 0.0) -> Solution:
    """Greedy (k_regret=1) or regret-k insertion of all unassigned customers.

    `noise` > 0 perturbs insertion costs multiplicatively (Ropke & Pisinger 2006)."""
    ev = sol.ev
    U = list(sol.unassigned)
    sol.unassigned = []
    if not U:
        return sol
    nr = len(sol.routes)
    table: Dict[int, List[Tuple[float, int]]] = {}
    newr: Dict[int, float] = {}
    for c in U:
        table[c] = [best_insertion(ev, sol.routes[k], sol.rcost[k], c) for k in range(nr)]
        newr[c] = _new_route_delta(ev, c, sol.F)

    def noisy(x: float) -> float:
        if noise and rng is not None and x < INF:
            return x * (1.0 + noise * (2 * rng.random() - 1))
        return x

    while U:
        best_c, best_score, best_choice = None, -INF, None
        for c in U:
            opts = [(noisy(dl), k, p) for k, (dl, p) in enumerate(table[c]) if dl < INF]
            opts.append((noisy(newr[c]), -1, 0))
            opts.sort()
            if opts[0][0] >= INF:
                continue
            if k_regret <= 1:
                score = -opts[0][0]
            else:
                score = sum((opts[m][0] if m < len(opts) else 1e9) - opts[0][0]
                            for m in range(1, k_regret))
                score = min(score, 1e12)
            if score > best_score or (score == best_score and best_choice and opts[0][0] < best_choice[0]):
                best_c, best_score, best_choice = c, score, opts[0]
        if best_c is None:           # nothing insertable
            sol.unassigned.extend(U)
            break
        _, k, p = best_choice
        U.remove(best_c)
        if k == -1:
            sol.routes.append([best_c])
            sol.rcost.append(ev.route_cost([best_c]))
            k = len(sol.routes) - 1
            for c in U:
                table[c].append((INF, -1))
        else:
            sol.routes[k].insert(p, best_c)
            sol.refresh(k)
        for c in U:
            table[c][k] = best_insertion(ev, sol.routes[k], sol.rcost[k], c)
    sol.drop_empty()
    return sol


def repair_sequential(sol: Solution, order: List[int], rng: random.Random, blink: float = 0.01) -> Solution:
    """SISR-style recreate: insert customers one by one, in a given order, with blinks."""
    ev = sol.ev
    sol.unassigned = []
    for c in order:
        best, bk, bp = _new_route_delta(ev, c, sol.F), -1, 0
        for k in range(len(sol.routes)):
            dl, p = best_insertion(ev, sol.routes[k], sol.rcost[k], c, rng, blink)
            if dl < best:
                best, bk, bp = dl, k, p
        if best >= INF:
            sol.unassigned.append(c)
            continue
        if bk == -1:
            sol.routes.append([c])
            sol.rcost.append(ev.route_cost([c]))
        else:
            sol.routes[bk].insert(bp, c)
            sol.refresh(bk)
    sol.drop_empty()
    return sol


def construct(ev: Evaluator, F: float = 0.0) -> Solution:
    """Deterministic construction: customers by increasing due date, greedy insertion."""
    sol = Solution(ev, [], F)
    order = sorted(ev.customers, key=lambda c: (ev.due[c], ev.ready[c]))
    sol.unassigned = list(order)
    return repair_sequential(sol, order, random.Random(0), blink=0.0)


# ---------------------------------------------------------------------------
# removal operators: each returns the list of removed customers
# ---------------------------------------------------------------------------
def random_removal(sol: Solution, q: int, rng: random.Random, ctx: Context) -> List[int]:
    cs = [c for r in sol.routes for c in r]
    rem = rng.sample(cs, min(q, len(cs)))
    sol.remove_customers(rem)
    return rem


def worst_removal(sol: Solution, q: int, rng: random.Random, ctx: Context, p: float = 3.0) -> List[int]:
    ev = sol.ev
    gains = []
    for k, r in enumerate(sol.routes):
        for idx, c in enumerate(r):
            red = r[:idx] + r[idx + 1:]
            gains.append((sol.rcost[k] - ev.route_cost(red), c))
    gains.sort(reverse=True)
    rem = []
    while gains and len(rem) < q:
        i = int(len(gains) * rng.random() ** p)
        rem.append(gains.pop(i)[1])
    sol.remove_customers(rem)
    return rem


def shaw_removal(sol: Solution, q: int, rng: random.Random, ctx: Context, p: float = 6.0) -> List[int]:
    cs = [c for r in sol.routes for c in r]
    if not cs:
        return []
    rem = [rng.choice(cs)]
    left = [c for c in cs if c != rem[0]]
    while len(rem) < q and left:
        ref = rng.choice(rem)
        left.sort(key=lambda c: ctx.relatedness(ref, c))
        i = int(len(left) * rng.random() ** p)
        rem.append(left.pop(i))
    sol.remove_customers(rem)
    return rem


def route_removal(sol: Solution, q: int, rng: random.Random, ctx: Context) -> List[int]:
    rem: List[int] = []
    idx = list(range(len(sol.routes)))
    # favour short routes (helps removing vehicles)
    idx.sort(key=lambda k: (len(sol.routes[k]), rng.random()))
    for k in idx:
        if len(rem) >= q:
            break
        rem.extend(sol.routes[k])
    sol.remove_customers(rem)
    return rem


def station_neighbour_removal(sol: Solution, q: int, rng: random.Random, ctx: Context) -> List[int]:
    """EVRP-specific: remove customers adjacent to recharging stops (energy-critical arcs)."""
    ev = sol.ev
    pool = []
    for r in sol.routes:
        if not r:
            continue
        path = ev.describe(r)["path"]
        for k, node in enumerate(path):
            if ev.is_station[node]:
                for nb in (path[k - 1], path[k + 1] if k + 1 < len(path) else 0):
                    if nb in ctx.neigh and nb not in pool:
                        pool.append(nb)
    if not pool:
        return random_removal(sol, q, rng, ctx)
    rng.shuffle(pool)
    rem = pool[:q]
    # complete with related customers if needed
    cs = [c for r in sol.routes for c in r if c not in rem]
    while len(rem) < q and cs:
        ref = rng.choice(rem)
        cs.sort(key=lambda c: ctx.ev.d[ref][c])
        rem.append(cs.pop(0))
    sol.remove_customers(rem)
    return rem


def string_removal(sol: Solution, rng: random.Random, ctx: Context,
                   c_bar: float = 10.0, L_max: float = 10.0) -> List[int]:
    """Adjacent string removal of Christiaens & Vanden Berghe (2020)."""
    routes = [r for r in sol.routes if r]
    if not routes:
        return []
    avg_card = sum(len(r) for r in routes) / len(routes)
    ls_max = min(L_max, avg_card)
    ks_max = 4.0 * c_bar / (1.0 + ls_max) - 1.0
    ks = int(rng.uniform(1.0, ks_max + 1.0))
    seed = rng.choice([c for r in routes for c in r])
    pos = sol.position_map()
    ruined_routes = set()
    rem: List[int] = []
    for c in [seed] + ctx.neigh[seed]:
        if len(ruined_routes) >= ks:
            break
        if c in rem or c not in pos:
            continue
        k, _ = pos[c]
        if k in ruined_routes:
            continue
        r = sol.routes[k]
        lmax = min(len(r), ls_max)
        l = max(1, int(rng.uniform(1.0, lmax + 1.0)))
        p = r.index(c)
        start = rng.randint(max(0, p - l + 1), min(p, len(r) - l))
        rem.extend(r[start:start + l])
        ruined_routes.add(k)
    sol.remove_customers(rem)
    return rem
