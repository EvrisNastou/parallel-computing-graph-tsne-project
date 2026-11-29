#!/usr/bin/env python3
"""
Generate 2D Heatmaps and 3D Surface plots for (threads x leaf_capacity) grid
benchmarks across all parallel implementations (OpenCilk, openMP, pthreads)
and datasets.

Usage:
    python3 plot_grid_timings.py
    python3 plot_grid_timings.py --timings-dir ./timings_grid --out-dir ./figures_grid
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


IMPLEMENTATIONS = [
    ("OpenCilk", "viridis"),
    ("openMP",   "viridis"),
    ("pthreads", "viridis"),
]


def load_grid_csv(csv_path: Path):
    """Return dict: dataset -> list of dicts."""
    data = defaultdict(list)
    if not csv_path.exists():
        return data

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                entry = {
                    "threads": int(row["threads"]),
                    "leaf": int(row["leaf_capacity"]),
                    "total_s": float(row["total_s"]),
                    "quadtree_build_s": float(row.get("quadtree_build_s", 0.0) or 0.0),
                    "barnes_hut_walk_s": float(row.get("barnes_hut_walk_s", 0.0) or 0.0),
                }
            except (ValueError, KeyError):
                continue
            data[row["dataset"]].append(entry)
    return data


def build_grid(rows, metric_key="total_s"):
    """Build sorted threads, leafs, and 2D numpy array Z[leaf_idx, thread_idx]."""
    threads = sorted({r["threads"] for r in rows})
    leafs = sorted({r["leaf"] for r in rows})
    t_idx = {t: i for i, t in enumerate(threads)}
    l_idx = {l: i for i, l in enumerate(leafs)}

    Z = np.full((len(leafs), len(threads)), np.nan, dtype=float)
    for r in rows:
        Z[l_idx[r["leaf"]], t_idx[r["threads"]]] = r[metric_key]

    return threads, leafs, Z


def plot_heatmaps(impl_name: str, cmap: str, ds_data: dict, out_dir: Path):
    """Create 2D heatmaps (threads x leaf_capacity) for one implementation."""
    datasets = sorted(ds_data.keys())
    if not datasets:
        return

    n_ds = len(datasets)
    fig, axes = plt.subplots(1, n_ds, figsize=(6.5 * n_ds, 5.2), squeeze=False)
    axes = axes[0]

    for ax, ds in zip(axes, datasets):
        threads, leafs, Z = build_grid(ds_data[ds])
        im = ax.imshow(Z, cmap=cmap, aspect="auto", origin="lower")

        min_pos = np.unravel_index(np.nanargmin(Z), Z.shape)
        best_l = leafs[min_pos[0]]
        best_t = threads[min_pos[1]]
        best_val = Z[min_pos]

        z_min, z_max = np.nanmin(Z), np.nanmax(Z)
        mid = (z_min + z_max) / 2.0
        for i in range(len(leafs)):
            for j in range(len(threads)):
                val = Z[i, j]
                if np.isnan(val):
                    continue
                txt_color = "white" if val < mid else "black"
                weight = "bold" if (i, j) == min_pos else "normal"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                        color=txt_color, fontsize=7.5, fontweight=weight)

        rect = plt.Rectangle((min_pos[1] - 0.5, min_pos[0] - 0.5), 1, 1,
                             fill=False, edgecolor="red", linewidth=2.5)
        ax.add_patch(rect)

        ax.set_xticks(range(len(threads)))
        ax.set_xticklabels(threads, fontsize=9)
        ax.set_yticks(range(len(leafs)))
        ax.set_yticklabels(leafs, fontsize=9)
        ax.set_xlabel("Number of Threads", fontsize=10)
        ax.set_ylabel("Leaf Capacity", fontsize=10)
        ax.set_title(f"{ds}\nBest: {best_val:.3f}s @ {best_t}T, leaf={best_l}",
                     fontsize=10.5, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Total Time (s)")

    fig.suptitle(f"{impl_name} — Execution Time Heatmap (Threads vs Leaf Capacity)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    out_path = out_dir / f"{impl_name}_heatmap.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_3d_surfaces(impl_name: str, cmap: str, ds_data: dict, out_dir: Path):
    """Create clean, publication-quality 3D surface plots (threads x leaf_capacity -> total_s)."""
    datasets = sorted(ds_data.keys())
    if not datasets:
        return

    n_ds = len(datasets)
    fig = plt.figure(figsize=(7.2 * n_ds, 5.8), facecolor="white")

    for idx, ds in enumerate(datasets, start=1):
        threads, leafs, Z = build_grid(ds_data[ds])
        if len(threads) < 2 or len(leafs) < 2:
            continue

        ax = fig.add_subplot(1, n_ds, idx, projection="3d", facecolor="white", computed_zorder=False)

        X_idx, Y_idx = np.meshgrid(np.arange(len(threads)), np.arange(len(leafs)))
        z_min = float(np.nanmin(Z))
        z_max = float(np.nanmax(Z))
        z_span = max(z_max - z_min, 1e-6)
        z_floor = max(0.0, z_min - 0.22 * z_span)

        norm = PowerNorm(gamma=0.55, vmin=z_min, vmax=z_max)

        ax.contourf(
            X_idx, Y_idx, Z,
            zdir="z",
            offset=z_floor,
            levels=10,
            cmap="plasma",
            norm=norm,
            alpha=0.45,
            zorder=0,
        )

        surf = ax.plot_surface(
            X_idx, Y_idx, Z,
            cmap="plasma",
            norm=norm,
            edgecolor=(0.15, 0.15, 0.15, 0.30),
            linewidth=0.45,
            antialiased=True,
            alpha=0.90,
            zorder=2,
        )

        min_pos = np.unravel_index(np.nanargmin(Z), Z.shape)
        best_l = leafs[min_pos[0]]
        best_t = threads[min_pos[1]]
        best_val = Z[min_pos]

        ax.plot(
            [min_pos[1], min_pos[1]],
            [min_pos[0], min_pos[0]],
            [z_floor, best_val],
            color="#e60026",
            linestyle="--",
            linewidth=1.8,
            zorder=1,
        )
        ax.scatter(
            [min_pos[1]], [min_pos[0]], [best_val],
            color="#ff1744",
            edgecolor="white",
            linewidth=1.2,
            marker="*",
            s=260,
            depthshade=False,
            zorder=10,
            label=f"Min: {best_val:.3f}s ({best_t}T, L={best_l})",
        )

        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.fill = True
            axis.pane.set_facecolor((0.97, 0.97, 0.99, 0.6))
            axis.pane.set_edgecolor((0.85, 0.85, 0.88, 0.8))
            axis._axinfo["grid"]["color"] = (0.82, 0.82, 0.86, 0.6)
            axis._axinfo["grid"]["linewidth"] = 0.5

        ax.set_xticks(np.arange(len(threads)))
        ax.set_xticklabels(threads, fontsize=8.5)
        ax.set_yticks(np.arange(len(leafs)))
        ax.set_yticklabels(leafs, fontsize=8.5)
        ax.set_zlim(z_floor, z_max + 0.05 * z_span)

        ax.set_xlabel("Threads", fontsize=10, fontweight="bold", labelpad=9)
        ax.set_ylabel("Leaf Capacity", fontsize=10, fontweight="bold", labelpad=9)
        ax.set_zlabel("Total Time (s)", fontsize=10, fontweight="bold", labelpad=10)
        ax.set_title(ds, fontsize=12, fontweight="bold", pad=10)

        ax.view_init(elev=26, azim=-48)
        ax.dist = 10.5
        ax.legend(fontsize=8.5, loc="upper left", frameon=True, facecolor="white", framealpha=0.9)

        cbar = fig.colorbar(surf, ax=ax, shrink=0.52, aspect=14, pad=0.14)
        cbar.ax.tick_params(labelsize=8)

    fig.suptitle(f"{impl_name} — 3D Execution Time (Threads vs Leaf Capacity)",
                 fontsize=14, fontweight="bold", y=0.97)
    fig.subplots_adjust(left=0.02, right=0.95, bottom=0.05, top=0.88, wspace=0.22)

    out_path = out_dir / f"{impl_name}_3d.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved: {out_path}")


def print_grid_summary(all_data: dict):
    print("\n=== Grid Optimization Summary (Best Threads & Leaf Capacity) ===")
    header = f"{'Implementation':<15} {'Dataset':<16} {'Best T':>7} {'Best Leaf':>10} {'Min Time(s)':>12}"
    print(header)
    print("-" * len(header))

    for impl_name, _ in IMPLEMENTATIONS:
        ds_data = all_data.get(impl_name, {})
        for ds in sorted(ds_data.keys()):
            rows = ds_data[ds]
            if not rows:
                continue
            best = min(rows, key=lambda r: r["total_s"])
            print(f"{impl_name:<15} {ds:<16} {best['threads']:>7d} {best['leaf']:>10d} {best['total_s']:>12.6f}")


def main():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Plot 2D heatmaps and 3D surfaces for grid benchmarks.")
    parser.add_argument("--timings-dir", type=Path, default=script_dir / "timings_grid",
                        help="Directory containing <impl>.csv grid files")
    parser.add_argument("--out-dir", type=Path, default=script_dir / "figures_grid",
                        help="Directory where PNG plots will be saved")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_data = {}
    for impl_name, cmap in IMPLEMENTATIONS:
        csv_path = args.timings_dir / f"{impl_name}.csv"
        ds_data = load_grid_csv(csv_path)
        if not ds_data:
            print(f"[SKIP] No grid data found in {csv_path}")
            continue
        all_data[impl_name] = ds_data
        plot_heatmaps(impl_name, cmap, ds_data, args.out_dir)
        plot_3d_surfaces(impl_name, cmap, ds_data, args.out_dir)

    if not all_data:
        print("No grid timing CSV files found. Run ./run_grid_benchmarks.sh first.")
        return

    print_grid_summary(all_data)


if __name__ == "__main__":
    main()
