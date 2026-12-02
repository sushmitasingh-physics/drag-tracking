import numpy as np
import pytest

from dragtrack import kalman_rts, select_q, sliding_poly, rmse
from dragtrack.sim import measure

DT = 1 / 60


def test_poly_exact_on_cubic():
    t = np.linspace(0, 2, 101)
    y = 1 - 2 * t + 0.5 * t**2 + 0.3 * t**3
    np.testing.assert_allclose(sliding_poly(t, y, 11), y, atol=1e-10)


def test_poly_skips_nans():
    t = np.linspace(0, 2, 101)
    y = 1 - 2 * t + 0.3 * t**3
    y_gap = y.copy()
    y_gap[40:45] = np.nan
    out = sliding_poly(t, y_gap, 11)
    np.testing.assert_allclose(out, y, atol=1e-9)  # still exact, gaps get filled


@pytest.mark.parametrize("w", [10, 3])
def test_poly_bad_window(w):
    with pytest.raises(ValueError):
        sliding_poly(np.linspace(0, 1, 50), np.zeros(50), w)


def test_smoothers_beat_raw(cfg, truth):
    states, _ = truth
    sig = cfg["camera"]["sigma"]
    z = measure(states, cfg["camera"], np.random.default_rng(0))
    kf = kalman_rts(z, DT, sig, select_q(z, DT, sig))
    poly = sliding_poly(np.arange(len(z)) * DT, z, 21)
    raw = rmse(z, states[:, :2])
    assert rmse(poly, states[:, :2]) < 0.5 * raw
    assert rmse(kf.filtered[:, :2], states[:, :2]) < 0.5 * raw
    assert rmse(kf.smoothed[:, :2], states[:, :2]) < rmse(kf.filtered[:, :2], states[:, :2])


def test_gate_helps_with_outliers(noisy_cfg, truth):
    states, _ = truth
    cam, sig = noisy_cfg["camera"], noisy_cfg["camera"]["sigma"]
    z = measure(states, cam, np.random.default_rng(2))
    plain = kalman_rts(z, DT, sig, select_q(z, DT, sig))
    gated = kalman_rts(z, DT, sig, select_q(z, DT, sig, gate=13.8), gate=13.8)
    assert gated.n_gated > 0
    assert rmse(gated.smoothed[:, :2], states[:, :2]) < rmse(plain.smoothed[:, :2], states[:, :2])


def test_kf_handles_missing_frames(cfg, truth):
    states, _ = truth
    z = measure(states, cfg["camera"], np.random.default_rng(1))
    z[50:70] = np.nan
    kf = kalman_rts(z, DT, cfg["camera"]["sigma"], 2.0)
    assert np.isfinite(kf.smoothed).all()
    assert rmse(kf.smoothed[50:70, :2], states[50:70, :2]) < 0.5


def test_kf_all_nan():
    with pytest.raises(ValueError):
        kalman_rts(np.full((10, 2), np.nan), DT, 0.3, 1.0)


def test_outlier_in_frame1_does_not_lose_lock(noisy_cfg, truth):
    # seed 37: frame 1 is an outlier. Used to wreck the init velocity and
    # every later measurement got gated.
    states, _ = truth
    cam, sig = noisy_cfg["camera"], noisy_cfg["camera"]["sigma"]
    z = measure(states, cam, np.random.default_rng(37))
    kf = kalman_rts(z, DT, sig, 3.16, gate=13.8)
    assert kf.n_gated < 20
    assert rmse(kf.smoothed[:, :2], states[:, :2]) < 0.3
