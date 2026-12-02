import numpy as np
import pytest

from dragtrack import fit_track, landing_x
from dragtrack.sim import measure

DT = 1 / 60


def test_noise_free(cfg, truth):
    states, _ = truth
    f = fit_track(states[:, :2], DT, 0.01)
    assert f.k == pytest.approx(cfg["physics"]["k"], rel=1e-4)
    np.testing.assert_allclose(f.state0, states[0], atol=1e-4)


def test_noisy_within_error_bar(cfg, truth):
    states, _ = truth
    z = measure(states, cfg["camera"], np.random.default_rng(3))
    f = fit_track(z, DT, cfg["camera"]["sigma"])
    assert abs(f.k - cfg["physics"]["k"]) < 3 * f.k_se
    assert 0.8 < f.chi2_red < 1.2


def test_landing_from_early_data(cfg, truth):
    states, x_land = truth
    z = measure(states, cfg["camera"], np.random.default_rng(5))[:90]
    sig = cfg["camera"]["sigma"]
    assert abs(landing_x(fit_track(z, DT, sig), DT) - x_land) < 3.0
    assert landing_x(fit_track(z, DT, sig, drag=False), DT) - x_land > 10.0


def test_robust_loss_with_outliers(noisy_cfg, truth):
    states, _ = truth
    cam = noisy_cfg["camera"]
    z = measure(states, cam, np.random.default_rng(11))
    f = fit_track(z, DT, cam["sigma"], loss="soft_l1")
    assert f.k == pytest.approx(noisy_cfg["physics"]["k"], rel=0.1)
    assert f.n_used < len(z)  # dropped frames excluded


def test_too_few_points():
    with pytest.raises(ValueError):
        fit_track(np.full((20, 2), np.nan), DT, 0.3)
