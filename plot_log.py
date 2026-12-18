'''
Plot a run log saved by run.py.

    python plot_log.py logs/run.npz              # show, and write PNGs to logs/plots/
    python plot_log.py logs/run.npz --no-save    # show only
    python plot_log.py logs/run.npz --out DIR    # write the PNGs to DIR instead

PNGs are named <log name>_<plot>.png, e.g. logs/plots/run_hand_forces.png.
'''
import argparse
import os

import numpy as np
import matplotlib.pyplot as plt

# fixed categorical order: right = blue, left = orange, planned/reference = dashed
C_RIGHT, C_LEFT, C_3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, GRID = "#52514e", "#e6e5e1"
SERIES = (C_RIGHT, C_LEFT, C_3, "#8a5cd0", "#b8860b")   # per-joint lines within one limb panel

# WBC torque vector order (actuated dofs of humanoid_3D.xml, as in env.robot_qvel_idx[6:])
TAU_NAMES = [
    "right_shoulder_yaw", "right_shoulder_roll", "right_shoulder_pitch", "right_elbow",
    "left_shoulder_yaw", "left_shoulder_roll", "left_shoulder_pitch", "left_elbow",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
]

plt.rcParams.update({
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.5, "legend.frameon": False, "font.size": 9,
})


def stance_shading(ax, t, stance_is_left):
    '''Light gray band while the LEFT foot is stance, so steps are visible on every plot.'''
    on = stance_is_left > 0.5
    edges = np.flatnonzero(np.diff(on.astype(int)))
    starts = [0] + list(edges + 1)
    for s, e in zip(starts, list(edges) + [len(t) - 1]):
        if on[s]:
            ax.axvspan(t[s], t[e], color="#f0efec", lw=0, zorder=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="?", default="logs/run.npz")
    ap.add_argument("--no-save", action="store_true", help="only show the plots")
    ap.add_argument("--out", default=None, help="folder for the PNGs (default: plots/ next to the log)")
    args = ap.parse_args()

    d = np.load(args.log)
    t = d["t"]
    st = d["stance_is_left"]
    figs = {}

    # --- 1. foot forces (vertical + tangential) ---
    fig, axs = plt.subplots(2, 1, sharex=True, figsize=(9, 5))
    fig.suptitle("Foot ground reaction forces (measured, on the robot)")
    for ax in axs:
        stance_shading(ax, t, st)
    axs[0].plot(t, d["foot_force_right"][:, 2], color=C_RIGHT, label="right foot")
    axs[0].plot(t, d["foot_force_left"][:, 2], color=C_LEFT, label="left foot")
    axs[0].plot(t, d["wbc_stance_force"][:, 2], "--", color=INK, lw=1, label="WBC planned (stance)")
    axs[0].set_ylabel("F_z (N)")
    axs[0].legend(loc="upper right", ncol=3)
    for f, c, name in ((d["foot_force_right"], C_RIGHT, "right"), (d["foot_force_left"], C_LEFT, "left")):
        axs[1].plot(t, f[:, 0], color=c, label=f"{name} F_x")
        axs[1].plot(t, f[:, 1], color=c, ls=":", label=f"{name} F_y")
    axs[1].set_ylabel("tangential (N)")
    axs[1].set_xlabel("time (s)")
    axs[1].legend(loc="upper right", ncol=4)
    figs["foot_forces"] = fig

    # --- 2. hand forces: measured normal vs planned, plus full 3D ---
    fig, axs = plt.subplots(2, 1, sharex=True, figsize=(9, 5))
    fig.suptitle("Hand contact forces (shaded = left stance)")
    for ax in axs:
        stance_shading(ax, t, st)
    axs[0].plot(t, d["hand_fn_right"], color=C_RIGHT, label="right measured")
    axs[0].plot(t, d["hand_fn_planned_right"], "--", color=C_RIGHT, lw=1, label="right planned")
    axs[0].plot(t, d["hand_fn_left"], color=C_LEFT, label="left measured")
    axs[0].plot(t, d["hand_fn_planned_left"], "--", color=C_LEFT, lw=1, label="left planned")
    axs[0].set_ylabel("normal force (N)")
    axs[0].legend(loc="upper right", ncol=4)
    for f, c, name in ((d["hand_force_right"], C_RIGHT, "right"), (d["hand_force_left"], C_LEFT, "left")):
        axs[1].plot(t, f[:, 0], color=c, label=f"{name} F_x")
        axs[1].plot(t, f[:, 1], color=c, ls=":", label=f"{name} F_y")
    axs[1].set_ylabel("measured (N)")
    axs[1].set_xlabel("time (s)")
    axs[1].legend(loc="upper right", ncol=4)
    figs["hand_forces"] = fig

    # --- 3. box velocity ---
    fig, axs = plt.subplots(2, 1, sharex=True, figsize=(9, 5))
    fig.suptitle("Box velocity (world frame)")
    v, w = d["box_vel"], d["box_omega"]
    axs[0].plot(t, v[:, 0], color=C_RIGHT, label="v_x")
    axs[0].plot(t, v[:, 1], color=C_LEFT, label="v_y")
    axs[0].set_ylabel("m/s")
    axs[0].legend(loc="upper right", ncol=2)
    axs[1].plot(t, w[:, 2], color=C_RIGHT, label="yaw rate ω_z")
    axs[1].set_ylabel("rad/s")
    axs[1].set_xlabel("time (s)")
    axs[1].legend(loc="upper right")
    figs["box_velocity"] = fig

    # --- 4. box tracking error ---
    fig, axs = plt.subplots(2, 1, sharex=True, figsize=(9, 5))
    fig.suptitle("Box Tracking Error")
    e = d["box_pos_err"]
    axs[0].plot(t, e[:, 0], color=C_RIGHT, label="x")
    axs[0].plot(t, e[:, 1], color=C_LEFT, label="y")
    axs[0].set_ylabel("position (m)")
    axs[0].legend(loc="upper right", ncol=2)
    yaw_err_deg = np.degrees(d["box_yaw_err"])
    axs[1].plot(t, yaw_err_deg, color=C_RIGHT)
    # fixed symmetric range so a sub-degree wobble isn't blown up to fill the axis
    yaw_lim = max(5.0, 1.1 * np.max(np.abs(yaw_err_deg)))
    axs[1].set_ylim(-yaw_lim, yaw_lim)
    axs[1].set_ylabel("yaw (deg)")
    axs[1].set_xlabel("time (s)")
    figs["box_tracking_error"] = fig

    # --- 5. object impedance: desired wrench vs what the hands plan / apply ---
    if "box_w_des" in d:
        rows = (("F_x (N)", 0), ("F_y (N)", 1), ("M_z (N·m)", 2))
        fig, axs = plt.subplots(3, 1, sharex=True, figsize=(9, 6.5))
        fig.suptitle("Box Wrench: Desired vs Measured")
        for ax, (label, k) in zip(axs, rows):
            stance_shading(ax, t, st)
            ax.plot(t, d["box_w_meas"][:, k], color=INK, lw=0.8, alpha=0.6, label="measured at hands")
            ax.plot(t, d["box_w_des"][:, k], color=C_RIGHT, label="desired (from impedance controller)")
            ax.set_ylabel(label)
        axs[0].legend(loc="upper right", ncol=4)
        axs[-1].set_xlabel("time (s)")
        figs["box_wrench"] = fig

        # --- 6. impedance terms: spring + damper + friction = w_des ---
        fig, axs = plt.subplots(2, 1, sharex=True, figsize=(9, 5))
        fig.suptitle("Object impedance terms (w_des = spring + damper + friction)")
        for ax, (label, k) in zip(axs, (("F_x (N)", 0), ("M_z (N·m)", 2))):
            ax.plot(t, d["box_w_spring"][:, k], color=C_RIGHT, lw=1, label="spring −K e")
            ax.plot(t, d["box_w_damper"][:, k], color=C_LEFT, lw=1, label="damper −D ė")
            ax.plot(t, d["box_w_fric"][:, k], color=C_3, lw=1, label="friction ff")
            ax.plot(t, d["box_w_des"][:, k], color=INK, lw=1.6, label="w_des")
            ax.set_ylabel(label)
        axs[0].legend(loc="upper right", ncol=4)
        axs[-1].set_xlabel("time (s)")
        figs["box_impedance_terms"] = fig

    # --- 7. grasp-map hand forces (push-only) vs the open-loop plan ---
    if "hand_f_imp" in d:
        from constants import HAND_F_MIN, HAND_F_MAX
        fig, ax = plt.subplots(1, 1, figsize=(9, 3.8))
        fig.suptitle("Push force per hand: grasp map of w_des (bounded) vs open-loop equal split")
        stance_shading(ax, t, st)
        sat = d["grasp_saturated"] > 0.5
        ax.fill_between(t, 0, 1, where=sat, transform=ax.get_xaxis_transform(),
                        color=C_LEFT, alpha=0.08, lw=0, label="bound active")
        ax.axhline(HAND_F_MIN, color=INK, lw=0.8, ls=":")
        ax.axhline(HAND_F_MAX, color=INK, lw=0.8, ls=":")
        ax.plot(t, d["hand_f_imp"][:, 0], color=C_RIGHT, label="right (grasp map)")
        ax.plot(t, d["hand_f_imp"][:, 1], color=C_LEFT, label="left (grasp map)")
        if "hand_fn_openloop" in d:   # newer logs: open-loop equal split, logged for comparison
            ax.plot(t, d["hand_fn_openloop"], "--", color=INK, lw=1, label="open-loop F_des/2")
        else:                         # older logs: the planned force WAS the open-loop one
            ax.plot(t, d["hand_fn_planned_right"], "--", color=C_RIGHT, lw=1, label="right open-loop")
            ax.plot(t, d["hand_fn_planned_left"], "--", color=C_LEFT, lw=1, label="left open-loop")
        ax.set_ylabel("N")
        ax.set_xlabel("time (s)")
        ax.legend(loc="upper right", ncol=3)
        figs["hand_force_split"] = fig

    # --- 8. WBC joint torques per limb ---
    if "tau" in d and d["tau"].shape[1] == len(TAU_NAMES):
        tau = d["tau"]
        limbs = (("Right leg", "right_", ("hip", "knee", "ankle")),
                 ("Left leg", "left_", ("hip", "knee", "ankle")),
                 ("Right arm", "right_", ("shoulder", "elbow")),
                 ("Left arm", "left_", ("shoulder", "elbow")))
        fig, axs = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(10, 6.5))
        fig.suptitle("WBC Joint Torques")
        for ax, (title, side, parts) in zip(axs.flat, limbs):
            stance_shading(ax, t, st)
            idx = [i for i, n in enumerate(TAU_NAMES) if n.startswith(side) and n[len(side):].startswith(parts)]
            for c, i in zip(SERIES, idx):
                ax.plot(t, tau[:, i], color=c, lw=1.1, label=TAU_NAMES[i][len(side):])
            ax.set_title(title, fontsize=9, color=INK)
            ax.legend(loc="upper right", ncol=len(idx), fontsize=7)
        for ax in axs[:, 0]:
            ax.set_ylabel("torque (N·m)")
        for ax in axs[1]:
            ax.set_xlabel("time (s)")
        figs["joint_torques"] = fig

    for fig in figs.values():
        fig.tight_layout()
    if not args.no_save:
        out_dir = args.out or os.path.join(os.path.dirname(args.log), "plots")
        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(args.log))[0]
        for name, fig in figs.items():
            path = os.path.join(out_dir, f"{stem}_{name}.png")
            fig.savefig(path, dpi=150)
            print(f"wrote {path}")
    plt.show()


if __name__ == "__main__":
    main()
