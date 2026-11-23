"""STEP 03 - Compute the instance features (classic + energy) for every instance.

Idempotent: only instances absent from results/features.csv are processed.
"""
import pandas as pd

from _common import parser, banner, config

from evrpisa.features import compute_features, ALL_FEATURES
from evrpisa.instance import Instance


def main():
    ap = parser(__doc__)
    args = ap.parse_args()
    name, _ = config.get_profile(args.profile)
    banner(f"STEP 03 - instance features (profile={name})")
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    done = set()
    if config.FEATURES_FILE.exists():
        done = set(pd.read_csv(config.FEATURES_FILE)["instance"])
    rows = []
    for p in sorted(config.INSTANCE_DIR.glob("*.json")):
        if p.stem in done:
            continue
        inst = Instance.from_json(p)
        f = compute_features(inst)
        rows.append({"instance": inst.name, "source": inst.source,
                     "n_customers": len(inst.customers), "charging": inst.charging, **f})
    if rows:
        df = pd.DataFrame(rows)[["instance", "source", "n_customers", "charging"] + ALL_FEATURES]
        df.to_csv(config.FEATURES_FILE, mode="a", header=not config.FEATURES_FILE.exists(), index=False)
    total = len(pd.read_csv(config.FEATURES_FILE)) if config.FEATURES_FILE.exists() else 0
    print(f"new: {len(rows)}   total in features.csv: {total}")


if __name__ == "__main__":
    main()
