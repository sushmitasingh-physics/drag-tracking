"""Fit drag + launch state to one tracker CSV and predict the landing point.

    python scripts/fit_track.py data/sample_track.csv --fps 60 --sigma 0.5 --loss soft_l1
"""

import argparse

import numpy as np

import dragtrack as dtk
from dragtrack.io import load_track


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--fps", type=float, default=60)
    ap.add_argument("--sigma", type=float, required=True, help="measurement noise, m")
    ap.add_argument("--loss", default="linear")
    ap.add_argument("--early", type=float, help="only use the first N seconds")
    args = ap.parse_args()

    t, z = load_track(args.csv, args.fps)
    dt = 1 / args.fps
    if args.early:
        z = z[: round(args.early / dt)]
    n_missing = int((~np.isfinite(z).all(axis=1)).sum())
    print(f"{len(z)} frames ({n_missing} missing), {len(z) * dt:.2f} s")

    fit = dtk.fit_track(z, dt, args.sigma, loss=args.loss)
    x0, y0, vx, vy = fit.state0
    print(f"k        = {fit.k:.5f} +/- {fit.k_se:.5f} 1/m")
    print(f"launch   = ({x0:.2f}, {y0:.2f}) m, v = {np.hypot(vx, vy):.2f} m/s "
          f"at {np.degrees(np.arctan2(vy, vx)):.1f} deg")
    print(f"chi2_red = {fit.chi2_red:.3f}")
    print(f"landing  = {dtk.landing_x(fit, dt):.2f} m")


if __name__ == "__main__":
    main()
