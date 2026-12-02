"""Write a synthetic tracker CSV (same format as real tracker output).

    python scripts/make_sample_track.py configs/noisy_camera.yaml --seed 7
"""

import argparse

import numpy as np

from dragtrack.io import load_config
from dragtrack.sim import true_track, measure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data/sample_track.csv")
    args = ap.parse_args()

    cfg = load_config(args.config)
    truth, x_land = true_track(cfg)
    z = measure(truth, cfg["camera"], np.random.default_rng(args.seed))

    with open(args.out, "w") as f:
        f.write(f"# synthetic: {args.config} seed={args.seed} true_landing_x={x_land:.3f}\n")
        f.write("frame,x,y\n")
        for i, (x, y) in enumerate(z):
            if np.isfinite(x):  # dropped frames are left out, like the tracker does
                f.write(f"{i},{x:.4f},{y:.4f}\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
