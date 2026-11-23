"""E-VRPTW instance model, readers and writers.

Node indexing convention (identical to the Schneider et al. (2014) files):
    0                      depot
    1 .. m                 recharging stations (the first one is usually a copy
                           of the depot, called S0 in the original files)
    m+1 .. m+n             customers

Energy consumed on arc (i, j) is  r * d_ij ; travel time is d_ij / v.
Charging time is given by a (piecewise-)linear charging function, see
`Instance.charge_time`.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Dict, Any


@dataclass
class Instance:
    name: str
    x: List[float]
    y: List[float]
    kind: List[str]            # 'd' depot, 'f' station, 'c' customer
    demand: List[float]
    ready: List[float]
    due: List[float]
    service: List[float]
    Q: float                   # battery capacity (energy units)
    C: float                   # load capacity
    r: float                   # energy consumption per distance unit
    g: float                   # inverse recharging rate (time per energy unit), first segment
    v: float = 1.0             # speed
    charging: str = "linear"   # 'linear' or 'pwl' (piecewise-linear concave)
    pwl_breaks: List[float] = field(default_factory=lambda: [0.0, 0.8, 0.9, 1.0])
    pwl_mult: List[float] = field(default_factory=lambda: [1.0, 2.5, 5.0])
    source: str = "unknown"    # 'schneider', 'generated', 'evolved'
    meta: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ basics
    @property
    def n_nodes(self) -> int:
        return len(self.x)

    @property
    def stations(self) -> List[int]:
        return [i for i, k in enumerate(self.kind) if k == "f"]

    @property
    def customers(self) -> List[int]:
        return [i for i, k in enumerate(self.kind) if k == "c"]

    def dist_matrix(self) -> List[List[float]]:
        n = self.n_nodes
        xs, ys = self.x, self.y
        return [[math.hypot(xs[i] - xs[j], ys[i] - ys[j]) for j in range(n)] for i in range(n)]

    # --------------------------------------------------------------- charging
    def _cum_time(self, level: float) -> float:
        """Time needed to charge an empty battery up to `level` energy units."""
        if self.charging == "linear":
            return self.g * level
        Q = self.Q
        t = 0.0
        for k in range(len(self.pwl_mult)):
            a = self.pwl_breaks[k] * Q
            b = self.pwl_breaks[k + 1] * Q
            if level <= a:
                break
            t += self.g * self.pwl_mult[k] * (min(level, b) - a)
        return t

    def charge_time(self, from_level: float, to_level: float) -> float:
        if to_level <= from_level + 1e-12:
            return 0.0
        if self.charging == "linear":
            return self.g * (to_level - from_level)
        return self._cum_time(to_level) - self._cum_time(from_level)

    def full_charge_time(self) -> float:
        return self.charge_time(0.0, self.Q)

    # --------------------------------------------------------------- io: json
    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self)))

    @staticmethod
    def from_json(path: str | Path) -> "Instance":
        d = json.loads(Path(path).read_text())
        return Instance(**d)


# ---------------------------------------------------------------------------
# Schneider et al. (2014) text format
# ---------------------------------------------------------------------------
_PARAM_RE = re.compile(r"/\s*([-+0-9.eE]+)\s*/")


def read_schneider(path: str | Path) -> Instance:
    """Parse an instance in the format distributed with Schneider et al. (2014).

    Expected layout (whitespace separated)::

        StringID   Type  x     y     demand  ReadyTime  DueDate  ServiceTime
        D0         d     40.0  50.0  0.0     0.0        1236.0   0.0
        S0         f     40.0  50.0  0.0     0.0        1236.0   0.0
        ...
        C20        c     10.0  50.0  10.0    0.0        1236.0   90.0

        Q Vehicle fuel tank capacity /77.75/
        C Vehicle load capacity /200.0/
        r fuel consumption rate /1.0/
        g inverse refueling rate /3.39/
        v average Velocity /1.0/
    """
    path = Path(path)
    xs, ys, kinds, dem, rdy, due, srv = [], [], [], [], [], [], []
    params: Dict[str, float] = {}
    for raw in path.read_text(errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.lower().startswith("stringid"):
            continue
        m = _PARAM_RE.search(line)
        if m and line[0] in "QCrgv":          # parameter lines contain /value/
            params[line[0]] = float(m.group(1))
            continue
        parts = line.split()
        if len(parts) >= 8 and parts[1] in ("d", "f", "c"):
            kinds.append(parts[1])
            xs.append(float(parts[2])); ys.append(float(parts[3]))
            dem.append(float(parts[4])); rdy.append(float(parts[5]))
            due.append(float(parts[6])); srv.append(float(parts[7]))
    missing = [k for k in "QCrgv" if k not in params]
    if missing:
        raise ValueError(f"{path.name}: missing parameters {missing}")
    # Reorder: depot, stations, customers (files are already in this order, but be safe)
    order = [i for i, k in enumerate(kinds) if k == "d"][:1] + \
            [i for i, k in enumerate(kinds) if k == "f"] + \
            [i for i, k in enumerate(kinds) if k == "c"]
    pick = lambda arr: [arr[i] for i in order]
    return Instance(
        name=path.stem, x=pick(xs), y=pick(ys), kind=pick(kinds), demand=pick(dem),
        ready=pick(rdy), due=pick(due), service=pick(srv),
        Q=params["Q"], C=params["C"], r=params["r"], g=params["g"], v=params["v"],
        charging="linear", source="schneider",
        meta={"file": path.name, "class": _schneider_class(path.stem)},
    )


def _schneider_class(stem: str) -> str:
    """c101_21 -> C1, rc205_21 -> RC2."""
    m = re.match(r"([a-zA-Z]+)(\d)", stem)
    return (m.group(1).upper() + m.group(2)) if m else "?"


def write_schneider(inst: Instance, path: str | Path) -> None:
    """Write an instance in the Schneider format (charging function stored as a comment)."""
    lines = ["StringID   Type       x         y         demand    ReadyTime  DueDate   ServiceTime"]
    cnt = {"d": 0, "f": 0, "c": 0}
    for i in range(inst.n_nodes):
        k = inst.kind[i]
        sid = {"d": "D", "f": "S", "c": "C"}[k] + str(cnt[k]); cnt[k] += 1
        lines.append(f"{sid:<10} {k:<10} {inst.x[i]:<9.2f} {inst.y[i]:<9.2f} {inst.demand[i]:<9.1f} "
                     f"{inst.ready[i]:<10.1f} {inst.due[i]:<9.1f} {inst.service[i]:<9.1f}")
    lines += ["",
              f"Q Vehicle fuel tank capacity /{inst.Q:.4f}/",
              f"C Vehicle load capacity /{inst.C:.4f}/",
              f"r fuel consumption rate /{inst.r:.4f}/",
              f"g inverse refueling rate /{inst.g:.4f}/",
              f"v average Velocity /{inst.v:.4f}/"]
    if inst.charging != "linear":
        lines.append(f"# charging=pwl breaks={inst.pwl_breaks} mult={inst.pwl_mult}")
    Path(path).write_text("\n".join(lines) + "\n")


def load_instance_dir(folder: str | Path) -> List[Instance]:
    folder = Path(folder)
    out = []
    for p in sorted(folder.glob("*.json")):
        out.append(Instance.from_json(p))
    return out
