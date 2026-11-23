"""STEP 11 - Does the greedy station placement handicap full recharging? (revision, M2)

Runs SISR-FR again with the DP station placement (decoder version 2, src/evrpisa/decoder.py)
on (a) every instance where the FR algorithms failed although the exact test of
src/evrpisa/exact.py shows that full recharging is feasible, and (b) a random sample of
the other instances. Same seeds and same work budget as the campaign; the DP operations
are counted in the work units, so the CPU budget stays the same.
Results go to results/decoder_check.jsonl (resumable); they are analysed by 10_revision.py.

    python scripts/11_decoder_check.py --workers 3            # default sample of 15 instances
    python scripts/11_decoder_check.py --sample 0 --only G_   # only failures, generated instances
"""
import json
import os
import random
from multiprocessing import Pool

import pandas as pd

from _common import parser, banner, config

from evrpisa.exact import fr_unservable_customers
from evrpisa.instance import Instance

OUT = config.RESULTS / "decoder_check.jsonl"


def _job(args):
    path, seed, tl, F, budget = args
    import evrpisa.decoder as D
    D.EXACT_FR = True
    from evrpisa.algorithms import run_algorithm
    inst = Instance.from_json(path)
    try:
        r = run_algorithm(inst, "SISR-FR", seed, tl, F, budget)
        r.pop("routes", None)
        r.pop("trajectory", None)
        return r
    except Exception as exc:
        return {"instance": inst.name, "seed": seed, "error": repr(exc)}


def main():
    ap = parser(__doc__)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--sample", type=int, default=15, help="number of other instances")
    ap.add_argument("--only", default=None, help="instance-name prefix filter")
    args = ap.parse_args()
    name, prof = config.get_profile(args.profile)
    banner(f"STEP 11 - decoder check (profile={name})")
    perf = pd.read_csv(config.PERF_FILE)
    pf = perf.pivot(index="instance", columns="algo", values="feasible_rate")
    fr_algos = [a for a in pf.columns if a.endswith("-FR")]
    avail = {p.stem: p for p in config.INSTANCE_DIR.glob("*.json")}
    names = [n for n in pf.index if n in avail and (not args.only or n.startswith(args.only))]
    fail = [n for n in names if (pf.loc[n, fr_algos] < 1).any()]
    unproven = [n for n in fail if not fr_unservable_customers(Instance.from_json(avail[n]))]
    others = sorted(set(names) - set(fail))
    rng = random.Random(config.RANDOM_STATE)
    sample = sorted(rng.sample(others, min(args.sample, len(others))))
    print(f"FR failures without proof of infeasibility: {len(unproven)}   sample of other instances: {len(sample)}")
    sel = {n: "unproven" for n in unproven}
    sel.update({n: "sample" for n in sample})
    done = set()
    if OUT.exists():
        for line in OUT.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" not in r:
                done.add((r["instance"], r["seed"]))
    tl, F = prof["time_limit"], prof.get("F", config.FIXED_VEHICLE_COST)
    jobs = [(str(avail[n]), s, tl, F, prof["budget"]) for n in sel for s in prof["seeds"] if (n, s) not in done]
    print(f"runs to do: {len(jobs)}")
    with open(OUT, "a") as out, Pool(args.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(_job, jobs), 1):
            r["group"] = sel.get(r["instance"], "?")
            out.write(json.dumps(r) + "\n")
            out.flush()
            print(f"  {k}/{len(jobs)} {r['instance']} s{r['seed']} feasible={r.get('feasible')} "
                  f"distance={r.get('distance')}", flush=True)
    print("done; now run scripts/10_revision.py")


if __name__ == "__main__":
    main()
