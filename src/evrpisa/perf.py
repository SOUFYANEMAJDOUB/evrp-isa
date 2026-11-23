"""Aggregation of raw runs into the performance table used by the ISA."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd


def load_runs(path: Path, time_limit: float) -> pd.DataFrame:
    rows = []
    with open(path) as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" in r or abs(r["time_limit"] - time_limit) > 1e-9:
                continue
            if r.get("decoder", 1) != 1:
                continue            # runs of the decoder check (scripts/11) are not part of the campaign
            r.pop("routes", None)
            rows.append(r)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(["instance", "algo", "seed"], keep="last")
    return df


def primal_integral(traj: list, time_limit: float, ref: float) -> float:
    """Normalised primal integral (Berthold 2013) of the best-cost trajectory, in [0,1]."""
    if not traj:
        return 1.0
    t_prev, area, gap_prev = 0.0, 0.0, 1.0
    for t, c in traj:
        t = min(t, time_limit)
        area += gap_prev * (t - t_prev)
        gap_prev = min(1.0, abs(c - ref) / max(abs(c), abs(ref), 1e-9))
        t_prev = t
    area += gap_prev * (time_limit - t_prev)
    return area / time_limit


def performance_table(runs: pd.DataFrame, algos: List[str], seeds: List[int], time_limit: float,
                      bks: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """One row per (instance, algorithm): mean/best cost over seeds and gap to the reference.

    Reference = best cost ever found on the instance (any algorithm, any seed),
    or the published best-known solution if provided and lower."""
    need = len(seeds)
    cnt = runs.groupby(["instance", "algo"]).seed.nunique().unstack(fill_value=0)
    complete = cnt[(cnt.reindex(columns=algos, fill_value=0) >= need).all(axis=1)].index
    r = runs[runs.instance.isin(complete) & runs.algo.isin(algos)].copy()
    r.loc[~r.feasible.astype(bool), "cost"] = np.nan
    ref = r.groupby("instance").cost.min().rename("ref")
    if bks is not None and not bks.empty:
        b = bks.set_index("instance")["bks"]
        ref = pd.concat([ref, b.reindex(ref.index)], axis=1).min(axis=1).rename("ref")
    r = r.join(ref, on="instance")
    # trajectories are recorded as (fraction of the budget, cost): integrate over [0, 1]
    r["pi"] = [primal_integral(t, 1.0, rf) for t, rf in zip(r.trajectory, r.ref)]
    g = r.groupby(["instance", "algo"])
    out = pd.DataFrame({
        "source": g.source.first(),
        "cost_mean": g.cost.mean(), "cost_best": g.cost.min(), "cost_std": g.cost.std(ddof=0),
        "vehicles_mean": g.n_vehicles.mean(), "stations_mean": g.n_station_visits.mean(),
        "feasible_rate": g.feasible.mean(), "ttb_mean": g.time_to_best.mean(),
        "primal_integral": g.pi.mean(), "ref": g.ref.first(),
    }).reset_index()
    out["gap"] = 100.0 * (out.cost_mean - out.ref) / out.ref
    out["gap_best"] = 100.0 * (out.cost_best - out.ref) / out.ref
    # an algorithm that fails to find a feasible solution on some seed is "bad" on the instance
    out.loc[(out.feasible_rate < 1) | out.cost_mean.isna(), ["gap", "gap_best"]] = 100.0
    return out


def wide(perf: pd.DataFrame, value: str = "gap") -> pd.DataFrame:
    return perf.pivot(index="instance", columns="algo", values=value)
