"""The algorithm portfolio.

    ALNS-FR   Adaptive LNS (Ropke & Pisinger 2006), full-recharge policy
    ALNS-PR   identical ALNS, partial-recharge policy   (FR vs PR = controlled pair, H3)
    SISR-PR   Slack Induction by String Removals (Christiaens & Vanden Berghe 2020), PR
    ILS-PR    Iterated local search (relocate / swap / 2-opt*), PR -- a light method

All algorithms share the same decoder, construction and stopping rule
(wall-clock time limit), so that differences come from the search strategy
(and, for ALNS-FR vs ALNS-PR, only from the charging policy).
"""
from __future__ import annotations

import math
import random
import time
from typing import Callable, Dict, List

from .decoder import Evaluator, INF
from .instance import Instance
from .operators import (Context, construct, repair_regret, repair_sequential, random_removal,
                        worst_removal, shaw_removal, route_removal, station_neighbour_removal,
                        string_removal)
from .solution import Solution


class Tracker:
    """Stopping rule. With `budget`, the search stops after a given number of work units
    (see Evaluator.work): machine-independent and exactly reproducible for a given seed.
    `time_limit` (CPU seconds) is then only a safety cap."""

    def __init__(self, time_limit: float, budget: float | None = None, ev: Evaluator | None = None):
        self.t0 = time.process_time()
        self.limit = time_limit
        self.budget = budget
        self.ev = ev
        self.it = 0
        self.best_cost = INF
        self.t_best = 0.0
        self.e_best = 0
        self.traj: List[List[float]] = []      # [fraction of the budget, best cost]

    def elapsed(self) -> float:
        return time.process_time() - self.t0

    def done(self) -> bool:
        if self.budget is not None and self.ev.work() >= self.budget:
            return True
        return self.elapsed() >= self.limit

    def frac(self) -> float:
        if self.budget is not None:
            return min(1.0, self.ev.work() / self.budget)
        return min(1.0, self.elapsed() / self.limit)

    def record(self, cost: float) -> None:
        if cost < self.best_cost - 1e-9:
            self.best_cost = cost
            self.t_best = self.elapsed()
            self.e_best = int(self.ev.work()) if self.ev is not None else 0
            self.traj.append([round(self.frac(), 5), round(cost, 4)])


def _roulette(w: List[float], rng: random.Random) -> int:
    s = sum(w)
    x = rng.random() * s
    acc = 0.0
    for i, wi in enumerate(w):
        acc += wi
        if x <= acc:
            return i
    return len(w) - 1


# ---------------------------------------------------------------------------
def alns(inst: Instance, seed: int, time_limit: float, policy: str, F: float = 0.0,
         max_iter: int | None = None) -> tuple:
    rng = random.Random(seed)
    ev = Evaluator(inst, policy)
    ctx = Context(ev, F)
    tr = Tracker(time_limit, max_iter, ev)
    cur = construct(ev, F)
    best = cur.copy()
    tr.record(best.cost)
    destroys: List[Callable] = [random_removal, worst_removal, shaw_removal, route_removal,
                                station_neighbour_removal]
    repairs = [lambda s: repair_regret(s, 1, rng),
               lambda s: repair_regret(s, 2, rng),
               lambda s: repair_regret(s, 1, rng, noise=0.1)]
    wd, wr = [1.0] * len(destroys), [1.0] * len(repairs)
    sd, sr = [0.0] * len(destroys), [0.0] * len(repairs)
    nd, nr = [0] * len(destroys), [0] * len(repairs)
    sigma1, sigma2, sigma3, rho, seg = 33.0, 9.0, 13.0, 0.1, 100
    n = len(ev.customers)
    qmin = max(4, int(0.05 * n))
    qmax = max(qmin + 1, min(30, int(0.20 * n)))        # 5-20 % of the customers
    T0 = 0.05 * cur.cost / math.log(2.0)          # 5% worse accepted w.p. 0.5 at start
    Tend = T0 * 1e-3
    visited = {cur.key()}
    while not tr.done():
        tr.it += 1
        T = T0 * (Tend / T0) ** tr.frac()
        i, j = _roulette(wd, rng), _roulette(wr, rng)
        new = cur.copy()
        destroys[i](new, rng.randint(qmin, qmax), rng, ctx)
        repairs[j](new)
        score = 0.0
        k = new.key()
        if new.cost < best.cost - 1e-9:
            _local_search(new, ctx, tr)                    # intensify every new best solution
            best = new.copy()
            tr.record(best.cost)
            cur = new
            score = sigma1
        elif new.cost < cur.cost - 1e-9:
            cur = new
            if k not in visited:
                score = sigma2
        elif rng.random() < math.exp(-(new.cost - cur.cost) / max(T, 1e-12)):
            cur = new
            if k not in visited:
                score = sigma3
        visited.add(k)
        sd[i] += score; nd[i] += 1
        sr[j] += score; nr[j] += 1
        if tr.it % seg == 0:
            for a in range(len(wd)):
                if nd[a]:
                    wd[a] = wd[a] * (1 - rho) + rho * sd[a] / nd[a]
                sd[a], nd[a] = 0.0, 0
                wd[a] = max(wd[a], 0.05)
            for a in range(len(wr)):
                if nr[a]:
                    wr[a] = wr[a] * (1 - rho) + rho * sr[a] / nr[a]
                sr[a], nr[a] = 0.0, 0
                wr[a] = max(wr[a], 0.05)
            if len(visited) > 200_000:
                visited.clear()
    return best, tr, ev, {"destroy_weights": [round(w, 3) for w in wd]}


# ---------------------------------------------------------------------------
def sisr(inst: Instance, seed: int, time_limit: float, policy: str = "PR", F: float = 0.0,
         max_iter: int | None = None) -> tuple:
    rng = random.Random(seed)
    ev = Evaluator(inst, policy)
    ctx = Context(ev, F)
    tr = Tracker(time_limit, max_iter, ev)
    cur = construct(ev, F)
    best = cur.copy()
    tr.record(best.cost)
    T0, Tf = 0.01 * cur.distance, 1e-4 * cur.distance   # temperature from distance, not penalties
    depot = 0
    while not tr.done():
        tr.it += 1
        T = T0 * (Tf / T0) ** tr.frac()
        new = cur.copy()
        pending = list(new.unassigned)            # customers not routed yet must be kept
        rem = string_removal(new, rng, ctx)
        u = rng.random()
        if u < 4 / 11:
            rng.shuffle(rem)
        elif u < 8 / 11:
            rem.sort(key=lambda c: -ev.demand[c])
        elif u < 10 / 11:
            rem.sort(key=lambda c: -ev.d[depot][c])
        else:
            rem.sort(key=lambda c: ev.d[depot][c])
        new.unassigned = []
        repair_sequential(new, pending + rem, rng, blink=0.01)
        if new.cost < cur.cost - T * math.log(max(rng.random(), 1e-300)):
            cur = new
            if cur.cost < best.cost - 1e-9:
                best = cur.copy()
                tr.record(best.cost)
    return best, tr, ev, {}


# ---------------------------------------------------------------------------
def _local_search(sol: Solution, ctx: Context, tr: Tracker, K: int = 10) -> Solution:
    ev = sol.ev
    F = sol.F

    def rc(r):
        return ev.route_cost(r) if r else 0.0

    improved = True
    while improved and not tr.done():
        improved = False
        pos = sol.position_map()
        for c in list(ctx.cust):
            if tr.done():
                break
            if c not in pos:
                continue
            a, i = pos[c]
            ra = sol.routes[a]
            for nb in ctx.neigh[c][:K]:
                if nb not in pos:
                    continue
                b, j = pos[nb]
                rb = sol.routes[b]
                moves = []
                if a != b:
                    ra_wo = ra[:i] + ra[i + 1:]
                    # relocate c before / after nb
                    moves.append((ra_wo, rb[:j] + [c] + rb[j:]))
                    moves.append((ra_wo, rb[:j + 1] + [c] + rb[j + 1:]))
                    # swap c and nb
                    moves.append((ra[:i] + [nb] + ra[i + 1:], rb[:j] + [c] + rb[j + 1:]))
                    # 2-opt*: c followed by nb
                    moves.append((ra[:i + 1] + rb[j:], rb[:j] + ra[i + 1:]))
                    old = sol.rcost[a] + sol.rcost[b] + F * 2
                    for na, nb_r in moves:
                        ca, cb = rc(na), rc(nb_r)
                        if ca >= INF or cb >= INF:
                            continue
                        newc = ca + cb + F * ((1 if na else 0) + (1 if nb_r else 0))
                        if newc < old - 1e-6:
                            sol.routes[a], sol.routes[b] = na, nb_r
                            sol.rcost[a], sol.rcost[b] = ca, cb
                            improved = True
                            break
                else:
                    r = ra[:i] + ra[i + 1:]
                    jj = r.index(nb)
                    for p in (jj, jj + 1):
                        cand = r[:p] + [c] + r[p:]
                        if cand == ra:
                            continue
                        cc = rc(cand)
                        if cc < sol.rcost[a] - 1e-6:
                            sol.routes[a] = cand
                            sol.rcost[a] = cc
                            improved = True
                            break
                if improved:
                    break
            if improved:
                break
        if improved:
            sol.drop_empty()
    return sol


def ils(inst: Instance, seed: int, time_limit: float, policy: str = "PR", F: float = 0.0,
        max_iter: int | None = None) -> tuple:
    rng = random.Random(seed)
    ev = Evaluator(inst, policy)
    ctx = Context(ev, F)
    tr = Tracker(time_limit, max_iter, ev)
    cur = _local_search(construct(ev, F), ctx, tr)
    best = cur.copy()
    tr.record(best.cost)
    n = len(ev.customers)
    q = max(3, int(0.08 * n))
    stall = 0
    while not tr.done():
        tr.it += 1
        new = cur.copy()
        (shaw_removal if rng.random() < 0.5 else random_removal)(new, q, rng, ctx)
        repair_regret(new, 1, rng)
        _local_search(new, ctx, tr)
        if new.cost < cur.cost - 1e-9:
            cur = new
            stall = 0
            if cur.cost < best.cost - 1e-9:
                best = cur.copy()
                tr.record(best.cost)
        else:
            stall += 1
            if stall >= 30:
                cur = best.copy()
                stall = 0
    return best, tr, ev, {}


# ---------------------------------------------------------------------------
PORTFOLIO: Dict[str, Callable] = {
    "ALNS-FR": lambda inst, seed, tl, F, mi: alns(inst, seed, tl, "FR", F, mi),
    "ALNS-PR": lambda inst, seed, tl, F, mi: alns(inst, seed, tl, "PR", F, mi),
    "SISR-FR": lambda inst, seed, tl, F, mi: sisr(inst, seed, tl, "FR", F, mi),
    "SISR-PR": lambda inst, seed, tl, F, mi: sisr(inst, seed, tl, "PR", F, mi),
    "ILS-PR": lambda inst, seed, tl, F, mi: ils(inst, seed, tl, "PR", F, mi),
}


def run_algorithm(inst: Instance, algo: str, seed: int, time_limit: float, F: float = 0.0,
                  budget: float | None = None) -> dict:
    t0 = time.perf_counter()
    best, tr, ev, extra = PORTFOLIO[algo](inst, seed, time_limit, F, budget)
    ok = best.feasible and best.check()
    return {
        "instance": inst.name, "source": inst.source, "algo": algo, "seed": seed,
        "time_limit": time_limit, "F": F,
        "cost": best.cost, "distance": round(best.distance, 4), "n_vehicles": best.n_vehicles,
        "n_station_visits": best.n_station_visits(), "feasible": bool(ok),
        "n_unassigned": len(best.unassigned),
        "budget": budget, "work": int(ev.work()), "work_to_best": tr.e_best,
        "decoder": 2 if (ev.policy == "FR" and ev.exact_fr) else 1, "fr_fallbacks": ev.n_fallback,
        "budget_reached": bool(budget is None or ev.work() >= budget),
        "time_to_best": round(tr.t_best, 3), "iterations": tr.it, "evaluations": ev.n_evals,
        "runtime": round(time.perf_counter() - t0, 3), "trajectory": tr.traj,
        "routes": best.routes, **extra,
    }
