"""STEP 01 - Convert the Schneider et al. (2014) instances to the unified JSON format.

Put the original files (c101_21.txt ... rc208_21.txt) in data/schneider/.
Small instances (5/10/15 customers) are ignored unless --include-small.
The step is idempotent: already converted instances are skipped.
"""
from _common import parser, banner, config

from evrpisa.decoder import Evaluator
from evrpisa.instance import read_schneider


def main():
    ap = parser(__doc__)
    ap.add_argument("--include-small", action="store_true")
    args = ap.parse_args()
    name, prof = config.get_profile(args.profile)
    config.lock_profile(name)
    banner(f"STEP 01 - prepare Schneider instances (profile={name})")
    config.INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(config.SCHNEIDER_DIR.glob("*.txt"))
    if not files:
        print("No file found in data/schneider/.\n"
              "  -> Download the E-VRPTW instances of Schneider, Stenger & Goeke (2014)\n"
              "     and copy the .txt files into data/schneider/ (see data/schneider/README.md).\n"
              "  The pipeline can continue on generated instances only, but H1\n"
              "  (representativeness of the benchmark) will not be testable.")
        return
    kept, skipped, infeasible = 0, 0, []
    not_instances = []
    for f in files:
        try:
            inst = read_schneider(f)
        except Exception:          # readme or other non-instance text file
            not_instances.append(f.name)
            continue
        if len(inst.customers) < 100 and not args.include_small:
            skipped += 1
            continue
        if prof["max_schneider"] is not None and kept >= prof["max_schneider"]:
            break
        out = config.INSTANCE_DIR / f"S_{inst.name}.json"
        inst.name = f"S_{inst.name}"
        if not out.exists():
            ev = Evaluator(inst, "PR")
            bad = [c for c in inst.customers if not ev.evaluate((c,))[0]]
            if bad:
                infeasible.append((inst.name, len(bad)))
            inst.meta["single_customer_infeasible"] = len(bad)
            inst.to_json(out)
        kept += 1
    print(f"files found: {len(files)}   converted/kept (100 customers): {kept}   "
          f"ignored (5/10/15 customers): {skipped}   not an instance: {len(not_instances)}")
    if not_instances:
        print("   skipped files:", ", ".join(not_instances))
    if prof["max_schneider"] is None and kept != 56:
        print(f"WARNING - expected 56 instances with 100 customers, found {kept}.")
    if infeasible:
        print("WARNING - customers not servable by a single route with our decoder:")
        for nm, k in infeasible:
            print(f"   {nm}: {k} customers")


if __name__ == "__main__":
    main()
