"""Visualize all trajectories in the Stanford DDL dataset."""

import argparse
import math
import matplotlib.pyplot as plt
import numpy as np

from load import DEFAULT_ROOT, load_stanford_drive


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--overlay",
        action="store_true",
        help="Plot all paths on a single shared axes instead of a grid.",
    )
    args = parser.parse_args()

    csvs = sorted((DEFAULT_ROOT / "data").rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSVs found under {DEFAULT_ROOT / 'data'}")

    drives = []
    for idx, path in enumerate(csvs):
        try:
            drives.append((idx, load_stanford_drive(path)))
        except Exception as e:
            print(f"[{idx}] Skipped {path.name}: {e}")

    if not drives:
        raise RuntimeError("No valid trajectories could be loaded.")

    if args.overlay:
        fig, ax = plt.subplots(figsize=(10, 10))
        cmap = plt.get_cmap("tab20")
        for i, (idx, drive) in enumerate(drives):
            color = cmap(i % 20)
            ax.plot(
                drive.position[:, 0],
                drive.position[:, 1],
                linewidth=1.2,
                alpha=0.8,
                color=color,
                label=f"[{idx}] {drive.name} ({drive.dt.sum():.0f}s)",
            )
            ax.scatter(
                drive.position[0, 0],
                drive.position[0, 1],
                color=color,
                s=25,
                zorder=5,
            )
        ax.set_aspect("equal")
        ax.set_title(f"All Stanford DDL Trajectories ({len(drives)} runs)")
        ax.set_xlabel("posE (m)")
        ax.set_ylabel("posN (m)")
        ax.legend(fontsize=8, loc="best")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        return

    # Grid view
    n = len(drives)
    cols = min(4, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.2 * rows))
    axes = np.atleast_1d(axes).ravel()

    # Share a consistent speed color scale across all subplots
    vmax = max(np.linalg.norm(d.velocity_body, axis=1).max() for _, d in drives)

    sc = None
    for ax, (idx, drive) in zip(axes, drives):
        stride = 20  # Plot every 20th point for fast rendering
        pos = drive.position[::stride]
        speed = np.linalg.norm(drive.velocity_body[::stride], axis=1)

        sc = ax.scatter(
            pos[:, 0],
            pos[:, 1],
            c=speed,
            cmap="viridis",
            vmin=0.0,
            vmax=vmax,
            s=1.5,
            rasterized=True,
        )
        # Green dot at start
        ax.scatter(drive.position[0, 0], drive.position[0, 1], color="lime", edgecolor="black", s=30, zorder=5)

        # Sparse heading arrows to confirm orientation
        step = max(1, len(drive.position) // 25)
        ax.quiver(
            drive.position[::step, 0],
            drive.position[::step, 1],
            drive.rotation[::step, 0, 0],
            drive.rotation[::step, 1, 0],
            color="red",
            scale=16,
            width=0.005,
        )

        ax.set_aspect("equal")
        ax.set_title(
            f"[{idx}] {drive.name}\n{drive.dt.sum():.0f}s | max {speed.max():.1f} m/s",
            fontsize=9,
        )
        ax.grid(True, alpha=0.3)

    for ax in axes[n:]:
        ax.axis("off")

    fig.subplots_adjust(right=0.92, hspace=0.35, wspace=0.25)
    cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7])
    fig.colorbar(sc, cax=cbar_ax, label="Speed (m/s)")
    out_path = "all_trajectories.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved grid to {out_path}")


if __name__ == "__main__":
    main()