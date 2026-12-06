"""Run an experiment from the command line, without the UI. Also a minimal example of the API.

    python run_config.py BASELINE
    python run_config.py configs/my_config.json --experiment iteration --out results/my_run
    python run_config.py TD8 --set eval.n_mc=500 --set learner.params.lam=0.5

The config is a built-in name, the name of a config saved in configs/, or a path to a .json file.
--set takes dotted paths into the config (values are parsed as json, else kept as text).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))

import api


def parse_overrides(items):
    out = {}
    for item in items or []:
        key, _, value = item.partition("=")
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError:
            out[key] = value
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="built-in name, saved name, or path to a .json config")
    ap.add_argument("--experiment", choices=api.EXPERIMENTS, default="evaluation")
    ap.add_argument("--mode", choices=["target", "behavior"], default="target",
                    help="evaluation only: which policy is evaluated")
    ap.add_argument("--set", action="append", metavar="PATH=VALUE", help="override a config value")
    ap.add_argument("--out", help="folder where config, tables and figures are saved")
    args = ap.parse_args(argv)

    res = api.run(args.config, args.experiment, args.mode, overrides=parse_overrides(args.set))
    print(json.dumps(res.summary(), indent=2))
    if args.out:
        print("saved to", res.save(args.out))


if __name__ == "__main__":
    main()
