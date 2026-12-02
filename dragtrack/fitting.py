"""Fit launch state + drag constant to a measured track."""

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .dynamics import G, simulate, simulate_until_ground


@dataclass
class Fit:
    state0: np.ndarray
    k: float
    k_se: float          # nan if drag not fitted
    chi2_red: float      # on raw residuals, so outliers inflate it
    n_used: int
    success: bool


def _guess(t, z):
    """Quadratic fit on the first ~0.5 s of valid points."""
    ok = np.isfinite(z).all(axis=1)
    tt, zz = t[ok][:30], z[ok][:30]
    cx = np.polyfit(tt, zz[:, 0], 2)
    cy = np.polyfit(tt, zz[:, 1], 2)
    # evaluate at t = 0 even if frame 0 is missing
    return np.array([np.polyval(cx, 0), np.polyval(cy, 0),
                     np.polyval(np.polyder(cx), 0), np.polyval(np.polyder(cy), 0)])


def fit_track(z, dt, sigma, drag=True, loss="linear", g=G):
    """Least squares over (x0, y0, vx0, vy0[, k]).

    loss: anything scipy least_squares takes. "soft_l1" with f_scale = 3
    (residuals are in units of sigma) works well when there are outliers.
    """
    z = np.asarray(z, float)
    n = len(z)
    ok = np.isfinite(z).all(axis=1)
    if ok.sum() < 6:
        raise ValueError("need >= 6 valid points")
    t = np.arange(n) * dt

    def resid(p):
        sim = simulate(p[:4], p[4] if drag else 0.0, dt, n - 1, g)
        return ((sim[ok, :2] - z[ok]) / sigma).ravel()

    p0 = _guess(t, z)
    lo, hi = np.full(4, -np.inf), np.full(4, np.inf)
    if drag:
        p0, lo, hi = np.append(p0, 1e-3), np.append(lo, 0.0), np.append(hi, np.inf)

    res = least_squares(resid, p0, bounds=(lo, hi), x_scale="jac", loss=loss,
                        f_scale=1.0 if loss == "linear" else 3.0)
    dof = res.fun.size - res.x.size
    k, k_se = 0.0, float("nan")
    if drag:
        k = float(res.x[4])
        # for robust losses scipy's jac is already reweighted, so this is approximate
        cov = np.linalg.inv(res.jac.T @ res.jac)
        k_se = math.sqrt(cov[4, 4])
    return Fit(res.x[:4].copy(), k, k_se, float(res.fun @ res.fun / dof),
               int(ok.sum()), bool(res.success))


def landing_x(fit, dt, g=G):
    s0 = fit.state0.copy()
    s0[1] = max(s0[1], 0.0)
    return simulate_until_ground(s0, fit.k, dt, g)[1]
