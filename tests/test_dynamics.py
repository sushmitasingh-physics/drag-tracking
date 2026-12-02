import math

import numpy as np
import pytest

from dragtrack import G, simulate, simulate_until_ground, energy, launch_state


def fall_y(t, y0, k):
    # exact: dropped from rest with quadratic drag
    vt = math.sqrt(G / k)
    return y0 - vt**2 / G * math.log(math.cosh(G * t / vt))


def test_vacuum_is_parabola():
    s = simulate((0, 0, 10, 20), 0.0, 0.01, 300)
    t = np.arange(301) * 0.01
    np.testing.assert_allclose(s[:, 0], 10 * t, atol=1e-9)
    np.testing.assert_allclose(s[:, 1], 20 * t - 0.5 * G * t**2, atol=1e-9)


def test_vertical_fall_exact():
    s = simulate((0, 100, 0, 0), 0.01, 0.01, 300)
    assert s[-1, 1] == pytest.approx(fall_y(3.0, 100, 0.01), abs=1e-8)


def test_rk4_order():
    exact = fall_y(2.0, 100, 0.01)
    err = [abs(simulate((0, 100, 0, 0), 0.01, h, round(2 / h))[-1, 1] - exact)
           for h in (0.2, 0.1, 0.05)]
    for a, b in zip(err, err[1:]):
        assert 12 < a / b < 20  # ~2^4


def test_energy_decreases(truth):
    states, _ = truth
    assert np.all(np.diff(energy(states)) < 0)


def test_drag_cuts_range(cfg, truth):
    l = cfg["launch"]
    _, x_vac = simulate_until_ground(launch_state(l["speed"], l["angle_deg"], l["height"]), 0.0, 1 / 60)
    assert truth[1] < 0.75 * x_vac


@pytest.mark.parametrize("k,dt", [(-0.1, 0.01), (0.01, 0.0)])
def test_bad_inputs(k, dt):
    with pytest.raises(ValueError):
        simulate((0, 0, 1, 1), k, dt, 10)


def test_below_ground_start():
    with pytest.raises(ValueError):
        simulate_until_ground((0, -1, 1, 1), 0.0, 0.01)
