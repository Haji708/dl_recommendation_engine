"""One command for the whole data pipeline.

    python -m src.data.build --variant dev     # 5% customer sample, ~1 min
    python -m src.data.build --variant full    # everything
    python -m src.data.build --variant full --steps splits,features
"""
from __future__ import annotations

import argparse
import json
import time

from .config import load_config
from .convert import build_interim
from .features import build_features
from .splits import build_splits

STEPS = ("convert", "splits", "features")


def run(cfg: dict, variant: str, steps=STEPS) -> dict:
    report = {}
    for step in steps:
        t0 = time.time()
        if step == "convert":
            report[step] = build_interim(cfg, variant)
        elif step == "splits":
            report[step] = build_splits(cfg, variant)
        elif step == "features":
            report[step] = build_features(cfg, variant)
        else:
            raise ValueError(f"unknown step {step!r}; choose from {STEPS}")
        print(f"[data:{variant}] {step} done in {time.time() - t0:.1f}s")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=["full", "dev"], default="full")
    ap.add_argument("--config", default=None)
    ap.add_argument("--steps", default=",".join(STEPS))
    args = ap.parse_args()
    report = run(load_config(args.config), args.variant, [s.strip() for s in args.steps.split(",") if s.strip()])
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
