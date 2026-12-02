# dragtrack

Fitting quadratic air drag to noisy projectile tracks from a 60 fps camera, and comparing ways to smooth the track.

Everything runs on simulated tracks for now, so every estimate can be checked against truth. `scripts/fit_track.py` reads a plain tracker CSV, so it works the same way on real data.

## Setup

```bash
pip install -e .        # or: pip install -r requirements.txt
pytest                  # 24 tests, ~1 s
```

## Usage

```bash
python scripts/run_mc.py configs/baseball.yaml              # ~20 s
python scripts/run_mc.py configs/noisy_camera.yaml --runs 300
python scripts/fit_track.py data/sample_track.csv --sigma 0.5 --loss soft_l1
python scripts/fit_track.py data/sample_track.csv --sigma 0.5 --loss soft_l1 --early 1.5
```

Track CSV format is `frame,x,y` in metres. Missing frames can be left out or left empty. Lines starting with `#` are skipped.

## Methods

- **Model.** Point mass, `dv/dt = -g ŷ - k|v|v`, constant k. RK4 with a fixed step. Checked against the exact solution for a vertical fall with quadratic drag: halving dt cuts the error by 15.6× (expected 16).
- **KF + RTS.** State (x, y, vx, vy), gravity as a known input. Drag is left out on purpose and absorbed by the process noise q, which is picked by max likelihood. Optional χ² innovation gate, Theil–Sen init on the first 15 frames, and a re-lock after 3 gated frames in a row.
- **Sliding cubic fit.** 21-sample window, shifted inward at the ends, NaNs dropped per window.
- **Drag fit.** `scipy.optimize.least_squares` over launch state + k. `soft_l1` loss when there are outliers. Standard error of k from the Jacobian.

## Results

100 runs per config. Full numbers are in `results/<config>/summary.json` and per-run values in `runs.csv`. True k = 0.006 1/m, true landing x = 82.91 m (124.74 m with no drag).

| | baseball | noisy_camera | noisy_camera_naive |
|---|---|---|---|
| noise σ (m) | 0.3 | 0.5 | 0.5 |
| dropped frames / outliers | 0 / 0 | 5% / 2% | 5% / 2% |
| gate, loss | off, linear | 13.8, soft_l1 | off, linear |
| RMSE raw (m) | 0.420 | 1.053 | 1.053 |
| RMSE cubic fit | 0.141 | 0.373 | 0.373 |
| RMSE KF forward | 0.163 | 0.258 | 0.401 |
| RMSE KF + RTS | **0.079** | **0.123** | 0.212 |
| k (×10⁻³ 1/m), mean ± std | 6.00 ± 0.07 | 6.01 ± 0.12 | 6.02 ± 0.16 |
| 95% CI coverage for k | 95% | 96% | 87% |
| landing error, first 1.5 s only (m) | −0.08 ± 1.15 | 0.14 ± 2.20 | 0.34 ± 3.03 |
| same, drag ignored (m) | +17.0 ± 0.3 | +17.1 ± 0.7 | +17.1 ± 1.1 |

![landing prediction, baseball config](results/baseball/landing.png)

Notes:

- On clean data the forward KF loses to the cubic fit (0.163 vs 0.141). The cubic window sees both sides of each point and the forward filter doesn't. RTS fixes that.
- With outliers, the gate and `soft_l1` matter most for the error bars. Without them the 95% interval for k covers the truth only 87% of the time.
- Ignoring drag overshoots the landing by ~17 m in every config. More noise barely moves that number, so it's model error, not noise.
- Reduced χ² is ~2.3 on the noisy configs. That's expected: it's computed on raw residuals and the outliers are still in there.
- The gated KF used to lose lock when frame 1 was an outlier (noisy_camera, seed 37): the bad point set the initial velocity and the gate rejected everything after it. Fixed with the Theil–Sen init and re-lock. There's a regression test in `tests/test_filters.py`.
- q selection, cubic window length and dropped-frame checks are in `notebooks/01_q_window_dropout.ipynb`. Short version: ML q costs ~7% RMSE vs the best q, the 21-sample window is conservative, and RTS handles 40% dropped frames with only ~23% more error.

## TODO

- EKF with k in the state, for an online drag estimate
- Cd(Re) instead of constant k
- spin / Magnus term

## Layout

```
configs/       baseball.yaml, noisy_camera.yaml, noisy_camera_naive.yaml
dragtrack/     dynamics.py  filters.py  fitting.py  sim.py  io.py
scripts/       run_mc.py  fit_track.py  make_sample_track.py
notebooks/     01_q_window_dropout.ipynb
data/          sample_track.csv (synthetic, noisy_camera seed 7, true landing in the header)
results/       one folder per config
tests/
```
