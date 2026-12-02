"""Point-mass projectile with quadratic drag.

    dvx/dt = -k |v| vx
    dvy/dt = -g - k |v| vy

k = rho * Cd * A / (2 m)   [1/m]
"""

import math

import numpy as np

G = 9.81


def _accel(vx, vy, k, g):
    s = math.hypot(vx, vy)
    return -k * s * vx, -g - k * s * vy


def rk4_step(state, dt, k, g=G):
    # accel depends only on v, so position stages reuse the velocity stages
    x, y, vx, vy = state
    a1x, a1y = _accel(vx, vy, k, g)
    v2x, v2y = vx + 0.5 * dt * a1x, vy + 0.5 * dt * a1y
    a2x, a2y = _accel(v2x, v2y, k, g)
    v3x, v3y = vx + 0.5 * dt * a2x, vy + 0.5 * dt * a2y
    a3x, a3y = _accel(v3x, v3y, k, g)
    v4x, v4y = vx + dt * a3x, vy + dt * a3y
    a4x, a4y = _accel(v4x, v4y, k, g)
    return (
        x + dt / 6 * (vx + 2 * v2x + 2 * v3x + v4x),
        y + dt / 6 * (vy + 2 * v2y + 2 * v3y + v4y),
        vx + dt / 6 * (a1x + 2 * a2x + 2 * a3x + a4x),
        vy + dt / 6 * (a1y + 2 * a2y + 2 * a3y + a4y),
    )


def _check(k, dt):
    if k < 0:
        raise ValueError(f"k must be >= 0 (got {k})")
    if dt <= 0:
        raise ValueError(f"dt must be > 0 (got {dt})")


def simulate(state0, k, dt, n_steps, g=G):
    """Fixed number of steps. Returns (n_steps + 1, 4), row 0 = state0."""
    _check(k, dt)
    if n_steps < 0:
        raise ValueError("n_steps must be >= 0")
    out = np.empty((n_steps + 1, 4))
    s = tuple(float(v) for v in state0)
    out[0] = s
    for i in range(1, n_steps + 1):
        s = rk4_step(s, dt, k, g)
        out[i] = s
    return out


def simulate_until_ground(state0, k, dt, g=G, t_max=120.0):
    """Integrate until y < 0. Returns (states above ground, landing x).

    Landing x is linearly interpolated between the last two steps.
    """
    _check(k, dt)
    s = tuple(float(v) for v in state0)
    if s[1] < 0:
        raise ValueError("start height must be >= 0")
    states = [s]
    for _ in range(int(t_max / dt)):
        nxt = rk4_step(s, dt, k, g)
        if nxt[1] < 0:
            frac = s[1] / (s[1] - nxt[1])
            return np.array(states), s[0] + frac * (nxt[0] - s[0])
        states.append(nxt)
        s = nxt
    raise RuntimeError("did not land within t_max")


def energy(states, g=G):
    """Mechanical energy per unit mass."""
    return 0.5 * (states[:, 2] ** 2 + states[:, 3] ** 2) + g * states[:, 1]


def launch_state(speed, angle_deg, height=0.0):
    a = math.radians(angle_deg)
    return (0.0, height, speed * math.cos(a), speed * math.sin(a))
