"""STEP 12 (revision) - decoder-consistent comparison of the two charging policies.

For every instance and seed, the customer sequences found by SISR-FR and by SISR-PR (and,
with --pair alns, by ALNS-FR / ALNS-PR) are decoded again, each under both policies, with the
near-exact station placement of src/evrpisa/policy_dp.py (all stations are candidates; PR
may recharge any amount). For each policy the best of the two solutions is kept:

    FR* = min(FR-DP(S_FR), FR-DP(S_PR))      PR* = min(PR-DP(S_PR), PR-DP(S_FR))

so both policies are judged with the same placement procedure on the same sequences.
Results: results/cross_decoding.jsonl (resumable).
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

from _common import parser, banner, config

from evrpisa.decoder import Evaluator
from evrpisa.instance import Instance
from evrpisa.policy_dp import dp_route


def decode(ev, routes, policy):
    tot = 0.0
    for rt in routes:
        ok, dist, _ = dp_route(ev, rt, policy)
        if not ok:
            return None
        tot += dist
    return tot


def job(args):
    path, name, seed, sols = args
    inst = Instance.from_json(path)
    evs = {p: Evaluator(inst, p) for p in ("FR", "PR")}
    out = {"instance": name, "seed": seed}
    for tag, rec in sols.items():
        routes = [tuple(r) for r in rec["routes"]] if rec and rec["feasible"] else None
        for pol in ("FR", "PR"):
            out[f"{pol}dp_{tag}"] = decode(evs[pol], routes, pol) if routes else None
        out[f"greedy_{tag}"] = rec["distance"] if rec and rec["feasible"] else None
    return out


def main():
    ap = parser(__doc__)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--pair", default="sisr", choices=["sisr", "alns"])
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    name, prof = config.get_profile(args.profile)
    fr, pr = ("SISR-FR", "SISR-PR") if args.pair == "sisr" else ("ALNS-FR", "ALNS-PR")
    banner(f"STEP 12 - cross decoding ({fr} / {pr})")
    out_file = config.RESULTS / f"cross_decoding_{args.pair}.jsonl"
    done = set()
    if out_file.exists():
        for l in out_file.read_text().splitlines():
            try:
                r = json.loads(l); done.add((r["instance"], r["seed"]))
            except json.JSONDecodeError:
                pass
    sols = {}
    with open(config.RUNS_FILE) as fh:
        for l in fh:
            r = json.loads(l)
            if r["algo"] in (fr, pr) and r.get("decoder", 1) == 1:
                sols.setdefault((r["instance"], r["seed"]), {})["FR" if r["algo"] == fr else "PR"] = \
                    {"routes": r["routes"], "feasible": bool(r["feasible"]) and r.get("n_unassigned", 0) == 0,
                     "distance": r["distance"]}
    jobs = []
    for (nm, s), v in sorted(sols.items()):
        if (nm, s) in done or (args.only and not nm.startswith(args.only)):
            continue
        p = config.INSTANCE_DIR / f"{nm}.json"
        if p.exists():
            jobs.append((str(p), nm, s, {"FR": v.get("FR"), "PR": v.get("PR")}))
    print(f"jobs: {len(jobs)}", flush=True)
    with open(out_file, "a") as fh, Pool(args.workers) as pool:
        for k, res in enumerate(pool.imap_unordered(job, jobs, chunksize=4), 1):
            fh.write(json.dumps(res) + "\n"); fh.flush()
            if k % 50 == 0:
                print(f"  {k}/{len(jobs)}", flush=True)
    print("done")


if __name__ == "__main__":
    main()
