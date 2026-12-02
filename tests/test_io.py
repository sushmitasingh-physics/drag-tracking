import numpy as np
import pytest

from dragtrack.io import load_track


def test_missing_frames_become_nan(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("# comment\nframe,x,y\n10,0.0,1.0\n11,0.5,1.4\n13,1.5,2.0\n14,,\n15,2.5,2.6\n")
    t, z = load_track(p, fps=50)
    assert z.shape == (6, 2)
    assert np.isnan(z[2]).all() and np.isnan(z[4]).all()  # frame 12 absent, 14 empty
    assert z[3, 0] == 1.5
    assert z[5, 0] == 2.5
    np.testing.assert_allclose(t, np.arange(6) / 50)


def test_bad_columns(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("frame,u,v\n0,1,2\n")
    with pytest.raises(ValueError):
        load_track(p, fps=60)
