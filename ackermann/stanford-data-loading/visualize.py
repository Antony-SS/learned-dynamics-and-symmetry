"""Visualize a Stanford DDL trajectory, velocities, controls, and timestep dt."""

import sys
import matplotlib.pyplot as plt
import numpy as np

from load import DEFAULT_ROOT, load_stanford_drive

csvs = sorted((DEFAULT_ROOT / "data").rglob("*.csv"))
if not csvs:
    raise FileNotFoundError(f"No CSVs found under {DEFAULT_ROOT / 'data'}. Run fetch.py first.")

# Pass a filename index as CLI arg (e.g., `python visualize.py 1`), default to first CSV
idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
drive = load_stanford_drive(csvs[idx])

t = np.concatenate([[0.0], np.cumsum(drive.dt)])
speed = np.linalg.norm(drive.velocity_body, axis=1)
heading_x = drive.rotation[:, 0, 0]
heading_y = drive.rotation[:, 1, 0]

fig = plt.figure(figsize=(14, 8))
gs = fig.add_gridspec(3, 2, width_ratios=[1.4, 1])

# 1. Top-down 2D trajectory + heading arrows
ax_traj = fig.add_subplot(gs[:, 0])
sc = ax_traj.scatter(drive.position[:, 0], drive.position[:, 1], c=speed, cmap="viridis", s=3)
plt.colorbar(sc, ax=ax_traj, label="Speed (m/s)")

step = max(1, len(drive.position) // 60)
ax_traj.quiver(
    drive.position[::step, 0],
    drive.position[::step, 1],
    heading_x[::step],
    heading_y[::step],
    color="red",
    scale=18,
    width=0.004,
    label="Heading (SO(2) col 0)",
)
ax_traj.set_aspect("equal")
ax_traj.set_title(f"Stanford DDL Trajectory: {drive.name}")
ax_traj.set_xlabel("x (m)")
ax_traj.set_ylabel("y (m)")
ax_traj.legend()
ax_traj.grid(True, alpha=0.3)

# 2. Body velocities & yaw rate
ax_vel = fig.add_subplot(gs[0, 1])
ax_vel.plot(t, drive.velocity_body[:, 0], label="vx (body)")
ax_vel.plot(t, drive.velocity_body[:, 1], label="vy (body)")
ax_vel.plot(t, drive.omega_z, label="omega_z (rad/s)", alpha=0.7)
ax_vel.set_title("Body-Frame Velocities")
ax_vel.set_ylabel("m/s | rad/s")
ax_vel.legend(loc="upper right", fontsize=8)
ax_vel.grid(True, alpha=0.3)

# 3. Controls
ax_ctrl = fig.add_subplot(gs[1, 1], sharex=ax_vel)
ax_ctrl.plot(t[:-1], drive.controls[:, 0], color="tab:orange", label="Steer")
ax_ctrl.set_ylabel("Steer", color="tab:orange")
ax_ctrl_r = ax_ctrl.twinx()
ax_ctrl_r.plot(t[:-1], drive.controls[:, 1], color="tab:blue", alpha=0.7, label="Accel / Fx")
ax_ctrl_r.plot(t[:-1], drive.controls[:, 2], color="tab:red", alpha=0.6, label="Brake (bar)")
ax_ctrl_r.set_ylabel("Accel / Fx", color="tab:blue")
ax_ctrl.set_title("Control Commands")
ax_ctrl.grid(True, alpha=0.3)

# 4. Timestep dt
ax_dt = fig.add_subplot(gs[2, 1], sharex=ax_vel)
ax_dt.plot(t[:-1], drive.dt * 1000.0, color="tab:red")
ax_dt.set_title(f"dt (median: {np.median(drive.dt)*1000:.2f} ms, max: {np.max(drive.dt)*1000:.2f} ms)")
ax_dt.set_xlabel("Time (s)")
ax_dt.set_ylabel("dt (ms)")
ax_dt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()