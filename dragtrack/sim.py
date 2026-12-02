"""Synthetic camera tracks: gaussian noise, dropped frames, outliers."""

import numpy as np

from .dynamics import launch_state, simulate_until_ground


def true_track(cfg):
    p, l, cam = cfg["physics"], cfg["launch"], cfg["camera"]
    s0 = launch_state(l["speed"], l["angle_deg"], l["height"])
    return simulate_until_ground(s0, p["k"], 1 / cam["fps"], p["g"])


def measure(states, cam, rng):
    """Positions as a tracker would report them. Missing frames are NaN."""
    n = len(states)
    z = states[:, :2] + rng.normal(0, cam["sigma"], (n, 2))
    if cam.get("outlier_frac", 0) > 0:
        bad = rng.random(n) < cam["outlier_frac"]
        z[bad] += rng.normal(0, cam["outlier_scale"] * cam["sigma"], (bad.sum(), 2))
    if cam.get("dropout", 0) > 0:
        drop = rng.random(n) < cam["dropout"]
        drop[0] = False  # tracker needs a first detection to start
        z[drop] = np.nan
    return z
