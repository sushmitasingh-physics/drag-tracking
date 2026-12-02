import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dragtrack.io import load_config  # noqa: E402
from dragtrack.sim import true_track  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def cfg():
    return load_config(ROOT / "configs" / "baseball.yaml")


@pytest.fixture(scope="session")
def noisy_cfg():
    return load_config(ROOT / "configs" / "noisy_camera.yaml")


@pytest.fixture(scope="session")
def truth(cfg):
    return true_track(cfg)


@pytest.fixture
def rng():
    return np.random.default_rng(0)
