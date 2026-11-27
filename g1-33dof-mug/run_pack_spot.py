#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from pack_spot import load_cfg, open_env, run_episode  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Pack mug onto place_spot")
    parser.add_argument("--n", type=int, default=1, help="number of episodes")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", type=Path, default=HERE / "episodes")
    parser.add_argument("--cfg", type=Path, default=HERE / "pack_spot.yaml")
    args = parser.parse_args()

    cfg = load_cfg(args.cfg)
    seed = int(cfg["seed"] if args.seed is None else args.seed)
    rng = np.random.default_rng(seed)
    env = open_env(cfg, seed=seed, repo_root=REPO)
    out_root = Path(args.out)
    if not out_root.is_absolute():
        out_root = HERE / out_root
    n_ok = 0
    try:
        for i in range(int(args.n)):
            dest = out_root / f"ep_{i:04d}"
            outcome, _info = run_episode(env, cfg, rng, dest)
            print(f"episode {i:04d} {outcome}")
            if outcome == "success":
                n_ok += 1
    finally:
        env.close()
    print(f"saved {n_ok}/{args.n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
