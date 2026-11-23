"""STEP 02 - Generate diverse instances with the parametric generator (Latin hypercube).

Idempotent: instance i is generated from point i of a fixed Latin hypercube; files that
already exist are skipped, so the step can be interrupted and restarted.
"""
from _common import parser, banner, config

from evrpisa.generator import generate, latin_hypercube


def main():
    ap = parser(__doc__)
    args = ap.parse_args()
    name, prof = config.get_profile(args.profile)
    config.lock_profile(name)
    banner(f"STEP 02 - generate {prof['n_generated']} instances (profile={name})")
    config.INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
    off = prof.get("lhs_offset", 0)
    X = latin_hypercube(prof["n_generated"], seed=config.RANDOM_STATE + off)
    made, failed = 0, 0
    for i, theta in enumerate(X):
        nm = f"G_{i:04d}"
        out = config.INSTANCE_DIR / f"{nm}.json"
        if out.exists():
            continue
        inst = None
        for attempt in range(5):             # rare: retry with another random seed
            inst = generate(theta, prof["n_customers"], seed=10_000_000 * off + 1000 * i + attempt, name=nm)
            if inst is not None:
                break
        if inst is None:
            failed += 1
            continue
        inst.to_json(out)
        made += 1
        if made % 20 == 0:
            print(f"  {made} generated", flush=True)
    print(f"generated: {made}   failed: {failed}   "
          f"total G_* now: {len(list(config.INSTANCE_DIR.glob('G_*.json')))}")


if __name__ == "__main__":
    main()
