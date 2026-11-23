"""Solution representation shared by all algorithms."""
from __future__ import annotations

from typing import List, Optional

from .decoder import Evaluator, INF

UNASSIGNED_PENALTY = 1e5   # per customer left unrouted (should not happen on valid instances)


class Solution:
    __slots__ = ("ev", "routes", "rcost", "unassigned", "F")

    def __init__(self, ev: Evaluator, routes: Optional[List[List[int]]] = None, F: float = 0.0):
        self.ev = ev
        self.F = F
        self.routes: List[List[int]] = [list(r) for r in (routes or []) if r]
        self.rcost: List[float] = [ev.route_cost(r) for r in self.routes]
        self.unassigned: List[int] = []

    def copy(self) -> "Solution":
        s = Solution.__new__(Solution)
        s.ev = self.ev
        s.F = self.F
        s.routes = [list(r) for r in self.routes]
        s.rcost = list(self.rcost)
        s.unassigned = list(self.unassigned)
        return s

    # -------------------------------------------------------------------
    @property
    def distance(self) -> float:
        return sum(self.rcost)

    @property
    def n_vehicles(self) -> int:
        return sum(1 for r in self.routes if r)

    @property
    def cost(self) -> float:
        return self.distance + self.F * self.n_vehicles + UNASSIGNED_PENALTY * len(self.unassigned)

    @property
    def feasible(self) -> bool:
        return not self.unassigned and all(c < INF for c in self.rcost)

    def refresh(self, k: int) -> None:
        self.rcost[k] = self.ev.route_cost(self.routes[k])

    def drop_empty(self) -> None:
        keep = [k for k, r in enumerate(self.routes) if r]
        self.routes = [self.routes[k] for k in keep]
        self.rcost = [self.rcost[k] for k in keep]

    def key(self) -> int:
        return hash(frozenset(tuple(r) for r in self.routes if r))

    def remove_customers(self, customers) -> None:
        cs = set(customers)
        for k, r in enumerate(self.routes):
            if any(c in cs for c in r):
                self.routes[k] = [c for c in r if c not in cs]
                self.refresh(k)
        self.unassigned.extend(customers)

    def position_map(self):
        pos = {}
        for k, r in enumerate(self.routes):
            for p, c in enumerate(r):
                pos[c] = (k, p)
        return pos

    def n_station_visits(self) -> int:
        tot = 0
        for r in self.routes:
            if r:
                tot += self.ev.describe(r)["n_station_visits"]
        return tot

    def check(self) -> bool:
        """Independent sanity check: each customer exactly once, all routes feasible."""
        seen = [c for r in self.routes for c in r]
        if sorted(seen) != sorted(self.ev.customers):
            return False
        return all(self.ev.evaluate(r)[0] for r in self.routes if r)
