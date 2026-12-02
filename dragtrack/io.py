import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("name", Path(path).stem)
    return cfg


def load_track(path, fps):
    """Read a tracker CSV with columns frame, x, y (metres).

    Missing frames (absent rows or empty x/y) come back as NaN so the
    time axis stays uniform. Returns (t, z).
    """
    df = pd.read_csv(path, comment="#")
    missing = {"frame", "x", "y"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    df = df.sort_values("frame").drop_duplicates("frame", keep="first")
    f0, f1 = int(df.frame.min()), int(df.frame.max())
    z = np.full((f1 - f0 + 1, 2), np.nan)
    idx = df.frame.to_numpy(int) - f0
    z[idx, 0] = df.x.to_numpy(float)
    z[idx, 1] = df.y.to_numpy(float)
    return np.arange(len(z)) / fps, z


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")
