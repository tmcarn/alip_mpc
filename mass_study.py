'''
Box mass study: run the pushing sim headless for several box masses (in parallel) and compare how
well the box is brought to its goal, as bar charts.

    python mass_study.py                          # run masses that have no log yet, then plot
    python mass_study.py --masses 2 6 12          # choose the masses (kg)
    python mass_study.py --rerun                  # run every mass again
    python mass_study.py --plot-only              # only plot the existing logs

Each run is
    BOX_MASS=<m> python run.py --headless --no-record --quiet --duration <D> --log logs/mass_study/box_<m>kg.npz
The mass goes through the BOX_MASS environment variable (constants.py), so the sim and the
controllers (object impedance, planned push force) both use it: the controller knows the true mass.
A run that stops before <D> (e.g. the WBC QP became infeasible) is marked as ended early.

Outputs: logs/mass_study/box_<m>kg.npz (+ .txt console output), logs/mass_study/summary.csv,
         logs/plots/mass_study.png (bar charts), logs/plots/mass_study_tracking.png (overlaid errors)
'''
import argparse
import csv
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import matplotlib.pyplot as plt

from plot_log import C_RIGHT, INK   # same style as the run plots (sets rcParams on import)

STUDY_DIR = "logs/mass_study"
PLOT_PATH = "logs/plots/mass_study.png"
OVERLAY_PATH = "logs/plots/mass_study_tracking.png"


def log_path(mass):
    return os.path.join(STUDY_DIR, f"box_{mass:g}kg.npz")


def run_one(mass, duration):
    '''Run one headless sim with this box mass. Returns (mass, exit code).'''
    path = log_path(mass)
    env = dict(os.environ, BOX_MASS=str(mass), OMP_NUM_THREADS="1", MPLBACKEND="Agg")
    cmd = [sys.executable, "run.py", "--headless", "--no-record", "--quiet",
           "--duration", str(duration), "--log", path]
    with open(path[:-4] + ".txt", "w") as out:
        code = subprocess.run(cmd, env=env, stdout=out, stderr=subprocess.STDOUT).returncode
    print(f"  box {mass:g} kg: done (exit {code})")
    return mass, code


def compute_metrics(d, duration):
    '''
    Tracking metrics of one run log (dict of arrays from np.load). The run is scored up to the
    moment the box first passes the goal x (box x >= goal x; what happens later is not tracking),
    or to its end if it never does; then it counts as failed.
    '''
    t = d["t"]
    err = d["box_pos_err_norm"]                       # |goal - box|, m
    passed = np.flatnonzero(d["box_pos_err"][:, 0] <= 0.0)   # goal x - box x <= 0
    t_pass = float(t[passed[0]]) if len(passed) else np.nan
    window = t <= (t_pass if len(passed) else t[-1])
    return {
        "t_end": float(t[-1]),
        "ended_early": bool(t[-1] < duration - 0.05),   # the WBC QP became infeasible
        "failed": not len(passed),                      # the box never passed the goal x
        "time_to_goal_s": t_pass,
        "final_pos_err_cm": 100 * float(err[window][-1]),   # at the pass: the lateral miss
        "rms_lateral_cm": 100 * float(np.sqrt(np.mean(d["box_pos_err"][window, 1] ** 2))),
        "rms_yaw_deg": float(np.degrees(np.sqrt(np.mean(d["box_yaw_err"][window] ** 2)))),
    }


def write_summary(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def plot_study(rows, duration, path):
    '''One bar chart per metric (2 x 2), box mass on the x axis. Lower is better in every panel.'''
    panels = (
        ("time_to_goal_s",   "Time to pass the goal x (s)",               "{:.1f}"),
        ("final_pos_err_cm", "Position error when passing the goal x (cm)", "{:.1f}"),
        ("rms_lateral_cm",   "RMS lateral deviation (cm)", "{:.1f}"),
        ("rms_yaw_deg",      "RMS yaw error (deg)",        "{:.1f}"),
    )
    x = np.arange(len(rows))
    failed = np.array([r["failed"] for r in rows])
    # failed runs carry their status under the mass, so it is read once, not on every bar
    labels = [f"{r['mass_kg']:g}" + (f"\nfailed\n{r['t_end']:.0f} s" if r["failed"] else "") for r in rows]

    fig, axs = plt.subplots(2, 2, figsize=(9, 6.2), sharex=True)
    fig.suptitle(f"Box mass study: tracking to the goal ({duration:g} s runs)")
    for ax, (key, title, fmt) in zip(axs.flat, panels):
        vals = np.array([r[key] for r in rows], dtype=float)
        heights = np.nan_to_num(vals, nan=0.0)
        bars = ax.bar(x, heights, width=0.6, color=C_RIGHT, linewidth=0)
        for b, f in zip(bars, failed):          # failed: hatched gray, so it isn't color-only
            if f:
                b.set_facecolor("#d6d5d1")
                b.set_hatch("///")
                b.set_edgecolor(INK)
                b.set_linewidth(0.6)
        for xi, v in zip(x, vals):
            ax.annotate("–" if np.isnan(v) else fmt.format(v), (xi, 0 if np.isnan(v) else v),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_ylim(0, 1.18 * max(heights.max(), 1e-9))
        ax.set_title(title, fontsize=9, color=INK)
        ax.grid(axis="x", visible=False)
    for ax in axs[1]:
        ax.set_xticks(x, labels)
        ax.set_xlabel("box mass (kg)")
    fig.text(0.5, 0.005, "Each run is scored up to the moment the box first passes the goal x."
                         + (" Hatched: it never did (scored up to the end of the run)." if failed.any() else ""),
             ha="center", va="bottom", fontsize=8, color=INK)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200)
    return fig


def plot_tracking_overlay(logs, path):
    '''
    Box tracking error over time, one line per box mass, all overlaid (goal - box, world frame).
    logs: {mass: dict of arrays from np.load}. Mass is a magnitude, so the lines use one hue,
    light (light box) -> dark (heavy box). Each line ends where its run ended.
    '''
    masses = sorted(logs)
    colors = plt.cm.Blues(np.linspace(0.35, 0.95, len(masses)))
    fig, axs = plt.subplots(3, 1, sharex=True, figsize=(9, 7))
    fig.suptitle("Box tracking error vs box mass (goal − box)")
    for m, c in zip(masses, colors):
        d = logs[m]
        t = d["t"]
        axs[0].plot(t, d["box_pos_err_norm"], color=c, lw=1.4, label=f"{m:g} kg")
        axs[1].plot(t, 100 * d["box_pos_err"][:, 1], color=c, lw=1.4)
        axs[2].plot(t, np.degrees(d["box_yaw_err"]), color=c, lw=1.4)
    axs[0].set_ylabel("distance to goal (m)")
    axs[1].set_ylabel("lateral error (cm)")
    axs[2].set_ylabel("yaw error (deg)")
    for ax in axs[1:]:   # signed errors: symmetric about 0
        lim = 1.1 * max(abs(v) for line in ax.get_lines() for v in line.get_ydata())
        ax.set_ylim(-lim, lim)
        ax.axhline(0, color=INK, lw=0.8)
    axs[2].set_xlabel("time (s)")
    axs[0].legend(loc="upper right", ncol=len(masses), title="box mass", title_fontsize=8)
    fig.text(0.5, 0.005, "Each line ends where its run ended (the WBC QP became infeasible).",
             ha="center", va="bottom", fontsize=8, color=INK)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masses", type=float, nargs="+", default=[2, 4, 6, 8, 10, 12], help="box masses (kg)")
    ap.add_argument("--duration", type=float, default=40.0, help="sim time per run (s)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count(), help="runs in parallel")
    ap.add_argument("--rerun", action="store_true", help="run every mass again, even with a log")
    ap.add_argument("--plot-only", action="store_true", help="don't run, only plot existing logs")
    args = ap.parse_args()

    os.makedirs(STUDY_DIR, exist_ok=True)
    if not args.plot_only:
        todo = [m for m in args.masses if args.rerun or not os.path.exists(log_path(m))]
        if todo:
            print(f"running {len(todo)} sims ({args.duration:g} s each): {', '.join(f'{m:g}' for m in todo)} kg")
            with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
                list(pool.map(lambda m: run_one(m, args.duration), todo))

    rows = []
    for m in args.masses:
        if not os.path.exists(log_path(m)):
            print(f"  no log for {m:g} kg, skipped")
            continue
        rows.append({"mass_kg": m, **compute_metrics(np.load(log_path(m)), args.duration)})
    if not rows:
        sys.exit("no logs to plot")

    write_summary(rows, os.path.join(STUDY_DIR, "summary.csv"))
    print(f"wrote {os.path.join(STUDY_DIR, 'summary.csv')}")
    for r in rows:
        print(f"  {r['mass_kg']:5g} kg  goal {r['time_to_goal_s']:5.1f} s  final {r['final_pos_err_cm']:5.1f} cm"
              f"  lateral {r['rms_lateral_cm']:5.1f} cm  yaw {r['rms_yaw_deg']:5.2f} deg"
              + ("  FAILED (goal x not passed)" if r["failed"] else "")
              + (f"  [WBC infeasible at {r['t_end']:.1f} s]" if r["ended_early"] else ""))

    plot_study(rows, args.duration, PLOT_PATH)
    print(f"wrote {PLOT_PATH}")
    plot_tracking_overlay({r["mass_kg"]: np.load(log_path(r["mass_kg"])) for r in rows}, OVERLAY_PATH)
    print(f"wrote {OVERLAY_PATH}")
    plt.show()


if __name__ == "__main__":
    main()
