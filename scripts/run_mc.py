"""Monte Carlo over noise realisations for one config.

    python scripts/run_mc.py configs/baseball.yaml
    python scripts/run_mc.py configs/noisy_camera.yaml --runs 300

Writes results/<name>/{runs.csv, summary.json, rmse.png, landing.png}
"""

import argparse
import logging
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import dragtrack as dtk
from dragtrack.io import load_config, save_json
from dragtrack.sim import true_track, measure

log = logging.getLogger("run_mc")

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def one_run(cfg, truth, x_land, seed):
    cam, an = cfg["camera"], cfg["analysis"]
    dt, sig = 1 / cam["fps"], cam["sigma"]
    z = measure(truth, cam, np.random.default_rng(seed))
    t = np.arange(len(z)) * dt
    pos = truth[:, :2]
    m = round(an["early_s"] / dt)

    q = dtk.select_q(z, dt, sig, gate=an["gate"])
    kf = dtk.kalman_rts(z, dt, sig, q, gate=an["gate"])
    poly = dtk.sliding_poly(t, z, an["poly_window"])
    full = dtk.fit_track(z, dt, sig, loss=an["loss"])
    early = dtk.fit_track(z[:m], dt, sig, loss=an["loss"])
    early_vac = dtk.fit_track(z[:m], dt, sig, drag=False, loss=an["loss"])

    return dict(
        seed=seed, q=q, n_gated=kf.n_gated,
        rmse_raw=dtk.rmse(z, pos), rmse_poly=dtk.rmse(poly, pos),
        rmse_kf=dtk.rmse(kf.filtered[:, :2], pos), rmse_rts=dtk.rmse(kf.smoothed[:, :2], pos),
        k=full.k, k_se=full.k_se, chi2=full.chi2_red, fit_ok=full.success,
        k_early=early.k,
        land_err=dtk.landing_x(early, dt) - x_land,
        land_err_vac=dtk.landing_x(early_vac, dt) - x_land,
    )


def summarise(df, cfg, x_land, x_vac):
    k_true = cfg["physics"]["k"]
    ms = lambda c: [round(float(df[c].mean()), 5), round(float(df[c].std()), 5)]
    return {
        "config": cfg["name"],
        "runs": len(df),
        "x_land_true": round(x_land, 3),
        "x_land_no_drag": round(x_vac, 3),
        "rmse_raw": ms("rmse_raw"),
        "rmse_poly": ms("rmse_poly"),
        "rmse_kf": ms("rmse_kf"),
        "rmse_rts": ms("rmse_rts"),
        "k": ms("k"),
        "k_se_mean": round(float(df.k_se.mean()), 6),
        "k_cover95": round(float((abs(df.k - k_true) < 1.96 * df.k_se).mean()), 3),
        "chi2_red_mean": round(float(df.chi2.mean()), 3),
        "k_early": ms("k_early"),
        "land_err": ms("land_err"),
        "land_err_no_drag": ms("land_err_vac"),
        "fits_failed": int((~df.fit_ok).sum()),
        "q_median": float(df.q.median()),
        "gated_per_run": round(float(df.n_gated.mean()), 2),
    }


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plot_rmse(df, cfg, path):
    names = ["Raw", f"Cubic fit\n({cfg['analysis']['poly_window']})", "KF fwd", "KF + RTS"]
    cols = ["rmse_raw", "rmse_poly", "rmse_kf", "rmse_rts"]
    means = [df[c].mean() for c in cols]
    y = np.arange(4)[::-1]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.barh(y, means, height=0.5, color=BLUE, xerr=[df[c].std() for c in cols],
            error_kw=dict(ecolor=MUTED, elinewidth=1, capsize=3))
    for yy, m in zip(y, means):
        ax.text(m + max(means) * 0.06, yy, f"{m:.3f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, names, fontsize=9)
    ax.set_xlim(0, max(means) * 1.3)
    ax.set_xlabel("position RMSE (m)", color=MUTED)
    ax.set_title(f"{cfg['name']}, {len(df)} runs", fontsize=10, loc="left", color=INK)
    _style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_landing(cfg, truth, x_land, path, seed=1):
    cam, an = cfg["camera"], cfg["analysis"]
    dt, sig = 1 / cam["fps"], cam["sigma"]
    m = round(an["early_s"] / dt)
    z = measure(truth, cam, np.random.default_rng(seed))
    fd = dtk.fit_track(z[:m], dt, sig, loss=an["loss"])
    fv = dtk.fit_track(z[:m], dt, sig, drag=False, loss=an["loss"])
    pd_, ld = dtk.simulate_until_ground(fd.state0, fd.k, dt)
    pv, lv = dtk.simulate_until_ground(fv.state0, 0.0, dt)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(z[m:, 0], z[m:, 1], "o", ms=2.5, mfc="none", mec="#b5b5b5", mew=0.6,
            label="later frames (not used)")
    ax.plot(z[:m, 0], z[:m, 1], "o", ms=2.5, color=MUTED, label=f"first {an['early_s']} s")
    ax.plot(truth[:, 0], truth[:, 1], color=INK, lw=1.2, label="truth")
    ax.plot(pd_[:, 0], pd_[:, 1], "--", color=BLUE, lw=2, label="fit, drag")
    ax.plot(pv[:, 0], pv[:, 1], "--", color=ORANGE, lw=2, label="fit, no drag")
    for x, c in ((ld, BLUE), (lv, ORANGE)):
        ax.plot(x, 0, "o", ms=8, color=c, mec="white", mew=2, zorder=5)
        ax.annotate(f"{x:.1f} m", (x, 0), xytext=(7, 7), textcoords="offset points",
                    fontsize=9, color=INK)
    ax.set_ylim(bottom=-1)
    ax.set_xlim(-4, max(lv, ld) * 1.12)
    ax.set_xlabel("x (m)", color=MUTED)
    ax.set_ylabel("y (m)", color=MUTED)
    ax.set_title(f"{cfg['name']}: landing from {an['early_s']} s (true {x_land:.1f} m), seed {seed}",
                 fontsize=10, loc="left", color=INK)
    ax.legend(fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.42, 0.02))
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--runs", type=int)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    cfg = load_config(args.config)
    runs = args.runs or cfg["mc"]["runs"]
    seed0 = cfg["mc"]["seed0"]
    out = Path(args.out) / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)

    truth, x_land = true_track(cfg)
    vac = dict(cfg, physics=dict(cfg["physics"], k=0.0))
    _, x_vac = true_track(vac)
    log.info("%s: %d frames, landing %.2f m (no drag %.2f m)", cfg["name"], len(truth), x_land, x_vac)

    t0, rows = time.time(), []
    for i, seed in enumerate(range(seed0, seed0 + runs)):
        rows.append(one_run(cfg, truth, x_land, seed))
        if (i + 1) % 25 == 0:
            log.info("%d/%d runs (%.0f s)", i + 1, runs, time.time() - t0)

    df = pd.DataFrame(rows)
    df.to_csv(out / "runs.csv", index=False, float_format="%.6g")
    summary = summarise(df, cfg, x_land, x_vac)
    save_json(summary, out / "summary.json")
    plot_rmse(df, cfg, out / "rmse.png")
    plot_landing(cfg, truth, x_land, out / "landing.png")
    for key, val in summary.items():
        print(f"{key:>18}: {val}")


if __name__ == "__main__":
    main()
