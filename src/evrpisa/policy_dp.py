"""Near-exact station placement for a FIXED customer sequence, under both charging policies
(revision of the Results in Engineering submission, reviewers 1 and 2).

Given a customer sequence, the label-setting dynamic programme below chooses, on every
arc, either the direct move or a detour through one recharging station, and at every
visited station the amount of energy recharged:

    FR   : always up to the full battery Q;
    PR   : any level on a grid between the arrival level and Q (``levels`` equal steps),
           plus the exact minimum needed to reach the next node.

Because the PR grid contains Q, every FR-feasible path is PR-feasible: on the same
customer sequence, the PR distance is never larger than the FR distance. Charging more
than the minimum at an earlier station (for instance during time that would otherwise be
spent waiting for a time window) is therefore allowed, which removes the handicap of the
"minimal charge" rule used by the greedy decoder of the main campaign.

Labels (distance, departure time, energy) are kept if not dominated (distance and time
not larger, energy not smaller); at most ``cap`` labels per position. With ``n_cand=None``
all stations are candidates on every arc. The procedure is exact up to the charge grid,
the label cap and the restriction to at most one station per arc.
"""
from __future__ import annotations

from typing import Sequence, Tuple

EPS = 1e-7
INF = float("inf")


def dp_route(ev, route: Sequence[int], policy: str, n_cand: int | None = None,
             levels: int = 10, cap: int = 60) -> Tuple[bool, float, tuple]:
    inst = ev.inst
    d, r, Q, v = ev.d, ev.r, ev.Q, ev.v
    ready, due, service, dem = ev.ready, ev.due, ev.service, ev.demand
    if not route:
        return True, 0.0, (0, 0)
    if sum(dem[c] for c in route) > ev.C + EPS:
        return False, INF, ()
    ct = inst.charge_time
    stations = ev.stations

    def cands(i, j):
        if n_cand is None:
            return [f for f in stations if f != i and f != j]
        return [f for f in ev.cand(i, j) if f != j]

    seq = list(route) + [0]
    # energy needed to drive directly from seq[p] to seq[q] (q >= p), used as extra charge
    # targets: "charge enough to reach the m-th next node without stopping again"
    ahead = []
    for p in range(len(seq)):
        acc, lst = 0.0, []
        for q in range(p + 1, len(seq)):
            acc += r * d[seq[q - 1]][seq[q]]
            if acc > Q:
                break
            lst.append(acc)
        ahead.append(lst)
    # label: (dist, t_dep, energy, node, parent, station_or_-1)
    labels = [(0.0, ready[0], Q, 0, None, -1)]
    for pos, j in enumerate(seq):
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
            for f in cands(i, j):
                dif = d[i][f]
                ef = e - r * dif
                if ef < -EPS:
                    continue
                ta = t + dif / v
                if ta > due[f] + EPS:
                    continue
                ef = max(ef, 0.0)
                dfj = d[f][j]
                need = r * dfj
                if need > Q + EPS:
                    continue
                if policy == "FR":
                    targets = (Q,)
                else:
                    lo = max(ef, need)
                    targets = {min(Q, lo)}
                    for k in range(1, levels + 1):
                        y = ef + (Q - ef) * k / levels
                        if y >= lo - EPS:
                            targets.add(min(Q, y))
                    for extra in ahead[pos]:
                        y = need + extra
                        if lo - EPS <= y <= Q + EPS:
                            targets.add(min(Q, y))
                for y in targets:
                    arr = ta + ct(ef, y) + dfj / v
                    if arr > lim:
                        continue
                    ne = y - need
                    if ne < -EPS:
                        continue
                    new.append((dist + dif + dfj,
                                arr if j == 0 else max(arr, ready[j]) + service[j],
                                ne, j, lab, f))
        if not new:
            return False, INF, ()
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
    lab = labels[0]
    best = lab[0]
    path = []
    while lab is not None:
        path.append(lab[3])
        if lab[5] >= 0:
            path.append(lab[5])
        lab = lab[4]
    return True, best, tuple(reversed(path))
