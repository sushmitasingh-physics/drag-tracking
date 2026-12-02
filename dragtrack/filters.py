"""Track smoothing: linear KF + RTS, and a sliding polynomial fit.

Both handle missing frames (NaN rows in z).
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import theilslopes

from .dynamics import G

LOG2PI = math.log(2 * math.pi)


@dataclass
class KFResult:
    filtered: np.ndarray   # (n, 4)
    smoothed: np.ndarray   # (n, 4)
    loglik: float
    n_gated: int


def _robust_init(z, dt, g, n=15):
    """Initial (x, y, vx, vy) at t = 0 from Theil-Sen lines on the first n frames.

    A plain 2-point init let a single outlier in frame 1 set the velocity
    and the gate then rejected everything after it. Theil-Sen ignores up
    to ~29% bad points. Gravity is removed from y before the fit.
    """
    idx = np.flatnonzero(np.isfinite(z).all(axis=1))[:n]
    if len(idx) < 3:
        return np.array([z[idx[0], 0], z[idx[0], 1], 0.0, 0.0])
    t = idx * dt
    sx, ix, *_ = theilslopes(z[idx, 0], t)
    sy, iy, *_ = theilslopes(z[idx, 1] + 0.5 * g * t**2, t)
    return np.array([ix, iy, sx, sy])


def kalman_rts(z, dt, sigma, q, g=G, gate=None, max_miss=3):
    """KF with state (x, y, vx, vy), gravity as a known input.

    Drag is NOT in the model -- it goes into the white-noise accel term q
    (m^2/s^3 per axis). gate: chi2 threshold (2 dof) on the innovation;
    measurements above it are skipped. None = no gating.

    max_miss: after this many gated measurements in a row the filter has
    probably lost lock (e.g. an outlier got in during init and wrecked the
    velocity). The prior covariance is then reset and the next measurement
    is taken without gating.
    """
    if sigma <= 0 or q <= 0:
        raise ValueError("sigma and q must be > 0")
    z = np.asarray(z, dtype=float)
    n = len(z)
    valid = np.isfinite(z).all(axis=1)
    if not valid.any():
        raise ValueError("no valid measurements")

    F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    u = np.array([0.0, -0.5 * g * dt**2, 0.0, -g * dt])
    qa = q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    Q = np.zeros((4, 4))
    Q[np.ix_([0, 2], [0, 2])] = qa
    Q[np.ix_([1, 3], [1, 3])] = qa
    H = np.eye(2, 4)
    R = sigma**2 * np.eye(2)
    I4 = np.eye(4)

    x = _robust_init(z, dt, g)
    P = np.diag([1.0, 1.0, 25.0, 25.0])
    P0 = np.diag([1e2, 1e2, 1e4, 1e4])  # used to re-lock

    xf = np.empty((n, 4)); Pf = np.empty((n, 4, 4))
    xp = np.empty((n, 4)); Pp = np.empty((n, 4, 4))
    ll, n_gated, miss_run = 0.0, 0, 0
    for i in range(n):
        if i > 0:
            x = F @ x + u
            P = F @ P @ F.T + Q
        relock = gate is not None and valid[i] and miss_run >= max_miss
        if relock:
            # inflate the prior here (not after) so the RTS pass stays consistent
            P = P + P0
            miss_run = 0
        xp[i], Pp[i] = x, P
        if valid[i]:
            r = z[i] - H @ x
            S = H @ P @ H.T + R
            d2 = r @ np.linalg.solve(S, r)
            # truncated loglik so gated points still count (keeps q selection fair)
            ll -= 0.5 * (min(d2, gate) if gate else d2) + 0.5 * np.linalg.slogdet(S)[1] + LOG2PI
            if gate is not None and d2 > gate and not relock:
                n_gated += 1
                miss_run += 1
            else:
                miss_run = 0
                K = np.linalg.solve(S, H @ P).T
                x = x + K @ r
                IKH = I4 - K @ H
                P = IKH @ P @ IKH.T + K @ R @ K.T  # Joseph form
        xf[i], Pf[i] = x, P

    xs = xf.copy()
    for i in range(n - 2, -1, -1):
        C = np.linalg.solve(Pp[i + 1].T, F @ Pf[i].T).T
        xs[i] = xf[i] + C @ (xs[i + 1] - xp[i + 1])
    return KFResult(xf, xs, float(ll), n_gated)


def select_q(z, dt, sigma, gate=None, grid=None):
    """Max-likelihood q over a log grid."""
    if grid is None:
        grid = np.logspace(-1, 3, 17)
    ll = [kalman_rts(z, dt, sigma, q, gate=gate).loglik for q in grid]
    return float(grid[int(np.argmax(ll))])


def sliding_poly(t, values, window=21, degree=3):
    """Local polynomial fit, value at the window centre.

    Window is shifted inward at the ends. NaN rows are dropped inside each
    window; if fewer than degree + 2 points remain the output is NaN.
    """
    t = np.asarray(t, float)
    values = np.asarray(values, float)
    n = len(t)
    if window % 2 == 0:
        raise ValueError("window must be odd")
    if window < degree + 2:
        raise ValueError("window too small for degree")
    if n < window:
        raise ValueError("track shorter than window")
    half = window // 2
    out = np.full(values.shape, np.nan)
    for i in range(n):
        lo = min(max(i - half, 0), n - window)
        seg = values[lo:lo + window]
        ok = np.isfinite(seg) if seg.ndim == 1 else np.isfinite(seg).all(axis=1)
        if ok.sum() < degree + 2:
            continue
        V = np.vander(t[lo:lo + window][ok] - t[i], degree + 1)
        coef, *_ = np.linalg.lstsq(V, seg[ok], rcond=None)
        out[i] = coef[-1]
    return out


def rmse(est, truth):
    """2D position RMSE over rows where est is finite."""
    ok = np.isfinite(est).all(axis=1)
    d = est[ok] - truth[ok]
    return float(np.sqrt(np.mean(np.sum(d**2, axis=1))))
