"""STEP 04 - Run every algorithm of the portfolio on every instance (resumable).

One job = (instance, algorithm, seed). Each finished job is appended immediately to
results/runs.jsonl, so you can stop at any moment (Ctrl+C, shutdown, ...) and simply
relaunch the same command: finished jobs are skipped.

Jobs are ordered instance by instance (all algorithms and seeds of an instance are run
before moving to the next one), so that a partial campaign is still analysable.

Examples
    python scripts/04_run_experiments.py                 # all pending jobs, all cores but one
    python scripts/04_run_experiments.py --workers 1     # strictly one job at a time
    python scripts/04_run_experiments.py --max-jobs 40   # run 40 jobs then stop
    python scripts/04_run_experiments.py --only S_       # only Schneider instances
"""
import json
import os
import sys
import time
from multiprocessing import Pool

from _common import parser, banner, config

from evrpisa.algorithms import run_algorithm
from evrpisa.instance import Instance


def _job(args):
    path, algo, seed, tl, F, me = args
    inst = Instance.from_json(path)
    try:
        return run_algorithm(inst, algo, seed, tl, F, me)
    except Exception as exc:  # never lose the whole campaign because of one job
        return {"instance": inst.name, "source": inst.source, "algo": algo, "seed": seed,
                "time_limit": tl, "F": F, "error": repr(exc)}


def load_done(tl):
    done = set()
    if config.RUNS_FILE.exists():
        with open(config.RUNS_FILE) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue            # a line cut by a hard stop: the job will be re-run
                if "error" in r or abs(r["time_limit"] - tl) > 1e-9:
                    continue
                if r.get("decoder", 1) != config.DECODER_VERSION:
                    continue
                done.add((r["instance"], r["algo"], r["seed"]))
    return done


def order_key(p):
    prefix = p.stem.split("_")[0]
    return ({"S": 0, "G": 1, "E": 2}.get(prefix, 3), p.stem)


def main():
    ap = parser(__doc__)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--max-jobs", type=int, default=None)
    ap.add_argument("--only", default=None, help="instance-name prefix filter, e.g. S_ or G_")
    ap.add_argument("--algos", default=None, help="comma-separated subset (default: the profile's)")
    args = ap.parse_args()
    name, prof = config.get_profile(args.profile)
    config.lock_profile(name)
    tl, seeds, F = prof["time_limit"], prof["seeds"], prof.get("F", config.FIXED_VEHICLE_COST)
    me = prof["budget"]
    algos = ([a.strip() for a in args.algos.split(",") if a.strip()] if args.algos
             else prof.get("algos", config.ALGORITHMS))
    banner(f"STEP 04 - experiments (profile={name}, {me:,} work units/run, seeds={seeds}, workers={args.workers})")
    paths = sorted(config.INSTANCE_DIR.glob("*.json"), key=order_key)
    if args.only:
        paths = [p for p in paths if p.stem.startswith(args.only)]
    done = load_done(tl)
    jobs = [(str(p), a, s, tl, F, me) for p in paths for a in algos for s in seeds
            if (p.stem, a, s) not in done]
    total = len(paths) * len(algos) * len(seeds)
    print(f"instances: {len(paths)}   jobs: {total}   already done: {total - len(jobs)}   to run: {len(jobs)}")
    if args.max_jobs is not None:
        jobs = jobs[: args.max_jobs]
    if not jobs:
        print("Nothing to do.")
        return
    eta_h = len(jobs) * (me / 120_000) / args.workers / 3600    # ~120k work units / CPU-second
    print(f"estimated duration: {eta_h:.1f} h on a typical machine (yours may differ; "
          f"you can stop with Ctrl+C and resume later)", flush=True)
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_ok = 0
    with open(config.RUNS_FILE, "a") as out:
        def save(res):
            out.write(json.dumps(res) + "\n")
            out.flush()
            os.fsync(out.fileno())

        pool = None
        try:
            if args.workers <= 1:
                it = map(_job, jobs)
                pool = None
            else:
                pool = Pool(args.workers, maxtasksperchild=50)
                it = pool.imap_unordered(_job, jobs)
            for k, res in enumerate(it, 1):
                save(res)
                if "error" in res:
                    print(f"  [ERROR] {res['instance']} {res['algo']} s{res['seed']}: {res['error']}")
                else:
                    n_ok += 1
                el = time.time() - t0
                rem = el / k * (len(jobs) - k)
                if k % max(1, args.workers) == 0 or k == len(jobs):
                    print(f"  {k}/{len(jobs)}  last={res['instance']} {res['algo']} "
                          f"cost={res.get('cost', float('nan')):.2f}  remaining~{rem/60:.0f} min", flush=True)
            if pool:
                pool.close(); pool.join()
        except KeyboardInterrupt:
            if pool:
                pool.terminate()
            print("\nInterrupted. Finished jobs are saved; relaunch the same command to resume.")
            raise SystemExit(130)
    print(f"done: {n_ok} successful jobs in {(time.time() - t0)/60:.1f} min")


if __name__ == "__main__":
    main()
