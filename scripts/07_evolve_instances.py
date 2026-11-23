"""STEP 07 - Evolve new instances towards empty regions of the instance space.

For each empty cell of the occupancy grid inside the CLOISTER boundary, a (1+lambda)
evolution strategy mutates the generator parameters of the closest generated instance
until the projected instance lands in the cell (Smith-Miles & Bowly 2015 style).
Only features are needed (no optimisation run), so this step is cheap.

After this step, run steps 03 -> 06 again (run_all.py does it automatically): the new
instances (E_*.json) are solved by the portfolio and included in the final analysis.
Idempotent: existing E_* files are kept and counted.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import yeojohnson

from _common import parser, banner, config

from evrpisa import isa
from evrpisa.features import compute_features
from evrpisa.generator import generate
from evrpisa.instance import Instance


class Projector:
    def __init__(self, model):
        self.f = model["selected_features"]
        self.lo, self.hi = map(np.array, model["prelim_bounds"])
        self.lmb = np.array(model["yeo_johnson_lambdas"])
        self.mu = np.array(model["yeo_johnson_means"])
        self.sc = np.array(model["yeo_johnson_scales"])
        self.A = np.array(model["A"])

    def __call__(self, feats: dict) -> np.ndarray:
        x = np.clip(np.array([feats[k] for k in self.f], float), self.lo, self.hi)
        x = np.array([yeojohnson(np.array([xi]), lmbda=l)[0] for xi, l in zip(x, self.lmb)])
        return self.A @ ((x - self.mu) / self.sc)


def main():
    ap = parser(__doc__)
    ap.add_argument("--generations", type=int, default=40)
    ap.add_argument("--lam", type=int, default=8)
    args = ap.parse_args()
    name, prof = config.get_profile(args.profile)
    banner(f"STEP 07 - evolve instances into empty regions (profile={name})")
    existing = sorted(config.INSTANCE_DIR.glob("E_*.json"))
    todo = prof["n_evolved"] - len(existing)
    if todo <= 0:
        print(f"{len(existing)} evolved instances already exist - nothing to do.")
        return
    model = json.loads((config.ISA_DIR / "model.json").read_text())
    coords = pd.read_csv(config.ISA_DIR / "coordinates.csv")
    proj = Projector(model)
    Z = coords[["z1", "z2"]].to_numpy()
    boundary = np.array(model["boundary"])
    valid, cell = isa.occupancy(Z, boundary, config.GRID_CELLS)
    cells = config.GRID_CELLS
    xs = np.linspace(boundary[:, 0].min(), boundary[:, 0].max(), cells + 1)
    ys = np.linspace(boundary[:, 1].min(), boundary[:, 1].max(), cells + 1)
    occupied = set(np.unique(cell))
    empty = [(i, j) for i in range(cells) for j in range(cells)
             if valid[i, j] and i * cells + j not in occupied]
    targets = np.array([[(xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2] for i, j in empty])
    if len(targets) == 0:
        print("No empty cell: the instance space is already well covered.")
        return
    # prioritise the cells farthest from existing instances
    dmin = np.min(np.linalg.norm(targets[:, None, :] - Z[None, :, :], axis=2), axis=1)
    targets = targets[np.argsort(-dmin)][:todo]
    print(f"empty cells: {len(empty)}   evolving {len(targets)} instances")
    gen_rows = coords[coords.source == "generated"].reset_index(drop=True)
    Zg = gen_rows[["z1", "z2"]].to_numpy()
    rng = np.random.default_rng(config.RANDOM_STATE + len(existing))
    cell_w = (xs[1] - xs[0])
    made = 0
    for t_i, tgt in enumerate(targets):
        k = int(np.argmin(np.linalg.norm(Zg - tgt, axis=1)))
        parent = Instance.from_json(config.INSTANCE_DIR / f"{gen_rows.instance[k]}.json")
        theta = np.array(parent.meta["theta"])
        seed = int(parent.meta["seed"])
        best_inst, best_d = parent, float(np.linalg.norm(proj(compute_features(parent)) - tgt))
        sigma = 0.15
        for g in range(args.generations):
            improved = False
            for _ in range(args.lam):
                th = np.clip(theta + rng.normal(0, sigma, size=len(theta)), 0, 1)
                inst = generate(th, prof["n_customers"], seed=seed, name="tmp", source="evolved")
                if inst is None:
                    continue
                dd = float(np.linalg.norm(proj(compute_features(inst)) - tgt))
                if dd < best_d:
                    best_d, best_inst, theta, improved = dd, inst, th, True
            sigma = sigma * (1.2 if improved else 0.85)
            sigma = float(np.clip(sigma, 0.02, 0.4))
            if best_d < cell_w / 2:
                break
        idx = len(existing) + made
        best_inst.name = f"E_{idx:04d}"
        best_inst.source = "evolved"
        best_inst.meta["target"] = tgt.tolist()
        best_inst.meta["distance_to_target"] = best_d
        best_inst.to_json(config.INSTANCE_DIR / f"{best_inst.name}.json")
        made += 1
        print(f"  {best_inst.name}: distance to target {best_d:.3f} (cell width {cell_w:.3f})", flush=True)
    print(f"evolved instances written: {made}")


if __name__ == "__main__":
    main()
