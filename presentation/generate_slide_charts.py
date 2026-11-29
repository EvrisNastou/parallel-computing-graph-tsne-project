#!/usr/bin/env python3
"""
Generate publication-quality 300-DPI charts for the 5-slide t-SNE Barnes-Hut
presentation directly from the raw benchmark CSV files in src/plots/.
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TIMINGS_DIR = PROJECT_ROOT / "src" / "plots" / "timings"
GRID_DIR = PROJECT_ROOT / "src" / "plots" / "timings_grid"
OUT_DIR = Path(__file__).resolve().parent / "figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Unified visual theme matching the Beamer presentation
NAVY = "#0F2942"
TEAL = "#0D9488"
ORANGE = "#EA580C"
BLUE = "#2563EB"
PURPLE = "#7C3AED"
RED = "#DC2626"
SLATE = "#475569"
LIGHT_GRAY = "#E2E8F0"
BG_SOFT = "#F8FAFC"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Noto Sans", "DejaVu Sans", "Liberation Sans"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.labelcolor": NAVY,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "text.color": NAVY,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def load_timings(name: str):
    path = TIMINGS_DIR / f"{name}.csv"
    data = defaultdict(list)
    if not path.exists():
        return data
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                data[row["dataset"]].append({
                    "threads": int(row["threads"]),
                    "total_s": float(row["total_s"]),
                    "p_total_s": float(row["p_total_s"]),
                    "attraction_s": float(row["attraction_s"]),
                    "quadtree_build_s": float(row["quadtree_build_s"]),
                    "centers_of_mass_s": float(row["centers_of_mass_s"]),
                    "barnes_hut_walk_s": float(row["barnes_hut_walk_s"]),
                    "gradient_s": float(row["gradient_s"]),
                })
            except (ValueError, KeyError):
                continue
    for ds in data:
        data[ds].sort(key=lambda r: r["threads"])
    return data


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.8)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Figure 1: Strong Scaling (coPapersDBLP & com-Amazon, 2..32 threads)
# ---------------------------------------------------------------------------
def make_scaling_plot():
    omp = load_timings("openMP")
    pth = load_timings("pthreads")
    cilk = load_timings("OpenCilk")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.2, 4.7), sharex=True)
    fig.subplots_adjust(hspace=0.22, left=0.13, right=0.97, top=0.88, bottom=0.12)

    panels = [
        (ax1, "coPapersDBLP", "coPapersDBLP (540K nodes, 15.2M edges)"),
        (ax2, "com-Amazon",   "com-Amazon (335K nodes, 926K edges)"),
    ]

    for ax, ds, title in panels:
        style_ax(ax)
        # Hardware region shading
        ax.axvspan(1.5, 8, color="#EFF6FF", alpha=0.55, zorder=0)
        ax.axvspan(8, 16, color="#F0FDFA", alpha=0.55, zorder=0)
        ax.axvspan(16, 33.5, color="#FFF7ED", alpha=0.45, zorder=0)
        ax.axvline(8, color=BLUE, ls=":", lw=1.1, alpha=0.75)
        ax.axvline(16, color=TEAL, ls=":", lw=1.1, alpha=0.75)

        if ds in omp and omp[ds]:
            tx = [r["threads"] for r in omp[ds]]
            ty = [r["total_s"] for r in omp[ds]]
            ax.plot(tx, ty, marker="s", ms=5.5, lw=2.1, color=ORANGE, label="OpenMP", zorder=4)

        if ds in pth and pth[ds]:
            tx = [r["threads"] for r in pth[ds]]
            ty = [r["total_s"] for r in pth[ds]]
            ax.plot(tx, ty, marker="^", ms=6.0, lw=2.1, color=TEAL, label="Pthreads (v2)", zorder=5)
            # Annotate 2T and 16T best
            t2 = next((r["total_s"] for r in pth[ds] if r["threads"] == 2), None)
            t16 = next((r["total_s"] for r in pth[ds] if r["threads"] == 16), None)
            if t2 and t16:
                ax.annotate(
                    f"{t2:.2f}s", xy=(2, t2), xytext=(3.0, t2 * 0.94),
                    fontsize=8.5, fontweight="bold", color=NAVY
                )
                ax.annotate(
                    f"Best 16T: {t16:.3f}s\n({t2/t16:.2f}x vs 2T)",
                    xy=(16, t16), xytext=(17.5, t16 + (t2 - t16) * 0.34),
                    fontsize=8.2, fontweight="bold", color=TEAL,
                    arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1),
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=TEAL, lw=0.8)
                )

        if ds in cilk and cilk[ds]:
            tx = [r["threads"] for r in cilk[ds]]
            ty = [r["total_s"] for r in cilk[ds]]
            ax.plot(tx, ty, marker="o", ms=5.2, lw=2.0, color=BLUE, label="OpenCilk", zorder=4)

        ax.set_title(title, fontsize=9.8, fontweight="bold", loc="left", pad=4)
        ax.set_ylabel("Total Time (s)", fontsize=9, fontweight="bold")
        ax.set_ylim(bottom=0)

    # Region labels on top subplot
    ymax1 = ax1.get_ylim()[1]
    ax1.text(4.8, ymax1 * 0.87, "Physical\n(<=8 cores)", ha="center", va="top", fontsize=7.5, color=BLUE, fontweight="bold")
    ax1.text(12.0, ymax1 * 0.87, "SMT\n(8-16T)", ha="center", va="top", fontsize=7.5, color=TEAL, fontweight="bold")
    ax1.text(24.5, ymax1 * 0.87, "Oversubscribed\n(>16T)", ha="center", va="top", fontsize=7.5, color=ORANGE, fontweight="bold")

    ax2.set_xticks([2, 4, 8, 12, 16, 24, 32])
    ax2.set_xlim(1.3, 33.2)
    ax2.set_xlabel("Number of Threads (p)", fontsize=9.5, fontweight="bold")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.97, 0.99),
               ncol=len(labels), frameon=True, facecolor="white", edgecolor=LIGHT_GRAY, fontsize=8.5)

    fig.savefig(OUT_DIR / "fig_scaling.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Phase Breakdown (% Share & ms at 16 Threads across all 3 datasets)
# ---------------------------------------------------------------------------
def make_phase_breakdown():
    pth = load_timings("pthreads")
    datasets = ["k49_norm_10NN", "com-Amazon", "coPapersDBLP"]
    labels = ["k49_norm_10NN\n(45.9 ms)", "com-Amazon\n(250.8 ms)", "coPapersDBLP\n(553.8 ms)"]

    phases = [
        ("barnes_hut_walk_s", "Barnes-Hut Walk", TEAL),
        ("p_total_s",         "Probabilities P", BLUE),
        ("attraction_s",      "Attraction (SpMM)", ORANGE),
        ("other",             "Build + CoM + Grad", "#94A3B8"),
    ]

    pct_matrix = {k: [] for k, _, _ in phases}
    ms_matrix = {k: [] for k, _, _ in phases}
    totals_ms = []

    for ds in datasets:
        row = next(r for r in pth[ds] if r["threads"] == 16)
        other = row["quadtree_build_s"] + row["centers_of_mass_s"] + row["gradient_s"]
        vals = {
            "barnes_hut_walk_s": row["barnes_hut_walk_s"],
            "p_total_s": row["p_total_s"],
            "attraction_s": row["attraction_s"],
            "other": other,
        }
        tot = sum(vals.values())
        totals_ms.append(row["total_s"] * 1000.0)
        for k, _, _ in phases:
            pct_matrix[k].append(100.0 * vals[k] / tot)
            ms_matrix[k].append(vals[k] * 1000.0)

    labels = [
        f"k49_norm_10NN\n({totals_ms[0]:.1f} ms)",
        f"com-Amazon\n({totals_ms[1]:.1f} ms)",
        f"coPapersDBLP\n({totals_ms[2]:.1f} ms)",
    ]

    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    style_ax(ax)
    ax.grid(axis="x", alpha=0.6)
    ax.grid(axis="y", visible=False)

    y = np.arange(len(datasets))
    left = np.zeros(len(datasets))

    for key, lbl, color in phases:
        vals = np.array(pct_matrix[key])
        bars = ax.barh(y, vals, left=left, height=0.52, color=color, edgecolor="white", lw=1.2, label=lbl)
        for i, (v, l) in enumerate(zip(vals, left)):
            if v >= 12.0:
                ax.text(l + v / 2.0, i, f"{v:.1f}%\n({ms_matrix[key][i]:.0f} ms)",
                        ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        left += vals

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9, fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of Total Runtime at 16 Threads (%)", fontsize=9, fontweight="bold")
    ax.set_title("Phase Runtime Breakdown (Pthreads, 16 Threads)", fontsize=10, fontweight="bold", loc="left", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=8.3)
    ax.invert_yaxis()

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_phases.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Leaf Capacity Tuning U-Curve (com-Amazon, OpenMP)
# ---------------------------------------------------------------------------
def make_leaf_plot():
    path = GRID_DIR / "openMP.csv"
    rows = defaultdict(list)
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["dataset"] == "com-Amazon":
                rows[int(r["threads"])].append((int(r["leaf_capacity"]), float(r["total_s"])))

    fig, ax = plt.subplots(figsize=(4.2, 3.3))
    style_ax(ax)

    for thr, color, marker in [(8, BLUE, "o"), (24, TEAL, "s")]:
        pts = sorted(rows[thr])
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(range(len(xs)), ys, marker=marker, ms=6, lw=2.2, color=color, label=f"OpenMP ({thr}T)")

    pts8 = sorted(rows[8])
    xs = [p[0] for p in pts8]
    ys8 = [p[1] for p in pts8]
    best_i = xs.index(16)
    ax.scatter([best_i], [ys8[best_i]], s=110, facecolors="none", edgecolors=RED, lw=2.2, zorder=6)
    ax.annotate(
        "Optimal m = 16\n(0.372s @ 8T)",
        xy=(best_i, ys8[best_i]), xytext=(best_i - 0.15, ys8[best_i] + 0.18),
        ha="center", fontsize=8.2, fontweight="bold", color=RED,
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec=RED, lw=0.8)
    )

    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels([str(x) for x in xs], fontsize=8.8)
    ax.set_xlabel("Leaf Capacity (m)", fontsize=9, fontweight="bold")
    ax.set_ylabel("Total Time (s)", fontsize=9, fontweight="bold")
    ax.set_title("Leaf Capacity Sweep (com-Amazon)", fontsize=9.8, fontweight="bold", loc="left", pad=6)
    ax.set_ylim(0.2, 0.78)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=LIGHT_GRAY, fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_leaf_capacity.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Direct O(n^2) vs Barnes-Hut Crossover (log-log, OpenMP 8T)
# ---------------------------------------------------------------------------
def make_crossover_plot():
    path = TIMINGS_DIR / "crossover_sweep.csv"
    summary_path = TIMINGS_DIR / "crossover.csv"

    # Discover available impls for k49_norm_10NN
    by_impl = defaultdict(dict)
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["dataset"] == "k49_norm_10NN":
                n_val = int(r["n"])
                by_impl[r["impl"]][n_val] = (
                    float(r["bh_total_s"]) * 1000.0,
                    float(r["direct_s"]) * 1000.0,
                    int(r["threads"]),
                )

    chosen_impl = next((k for k in ["openMP", "pthreads", "OpenCilk", "Sequential"] if k in by_impl), None)
    if chosen_impl is None:
        return
    pts = by_impl[chosen_impl]
    ns = sorted(pts.keys())
    bh_ms = [pts[n][0] for n in ns]
    dir_ms = [pts[n][1] for n in ns]
    thr = pts[ns[0]][2]

    # Look up exact crossover_n from crossover.csv
    cx = 600
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["impl"] == chosen_impl and r["dataset"] == "k49_norm_10NN":
                    try:
                        cx = int(r["crossover_n"])
                    except ValueError:
                        pass

    # Estimate y at crossover via log interpolation
    cx_y = float(np.interp(cx, ns, bh_ms))

    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    style_ax(ax)

    ax.loglog(ns, dir_ms, marker="s", ms=5.2, lw=2.1, color=ORANGE, label=r"Direct $O(n^2)$")
    ax.loglog(ns, bh_ms, marker="o", ms=5.2, lw=2.1, color=TEAL, label="Barnes-Hut (full)")

    # Shade crossover regions
    x_max = max(ns) * 1.25
    ax.axvline(cx, color=RED, ls="--", lw=1.4)
    ax.axvspan(50, cx, color="#FFF7ED", alpha=0.55, zorder=0)
    ax.axvspan(cx, x_max, color="#F0FDFA", alpha=0.55, zorder=0)

    ax.annotate(
        "Crossover\n" + rf"$n \approx {cx}$",
        xy=(cx, cx_y), xytext=(155, cx_y * 3.8),
        fontsize=8.2, fontweight="bold", color=RED,
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec=RED, lw=0.8)
    )
    ax.text(130, cx_y * 0.28, "Direct\nfaster", fontsize=7.6, fontweight="bold", color=ORANGE, ha="center")
    ax.text(1450, 0.085, "Barnes-Hut\nfaster", fontsize=7.6, fontweight="bold", color=TEAL, ha="center")

    ax.set_xlim(55, x_max)
    ax.set_xlabel("Number of Points (n) [log]", fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Repulsion Time (ms) [log]", fontsize=8.8, fontweight="bold")
    impl_lbl = "OpenMP" if chosen_impl == "openMP" else chosen_impl
    ax.set_title(rf"Barnes-Hut vs Direct $O(n^2)$ ({impl_lbl} {thr}T)", fontsize=9.2, fontweight="bold", loc="left", pad=5)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=LIGHT_GRAY, fontsize=7.6)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_crossover.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: Pthreads Optimization (pthreads_old 16-task cap vs pthreads v2)
# ---------------------------------------------------------------------------
def make_pthreads_opt_plot():
    old = load_timings("pthreads_old")
    new = load_timings("pthreads")

    ds = "coPapersDBLP"
    threads = [r["threads"] for r in new[ds]]
    old_ms = [r["quadtree_build_s"] * 1000.0 for r in old[ds]]
    new_ms = [r["quadtree_build_s"] * 1000.0 for r in new[ds]]

    fig, ax = plt.subplots(figsize=(4.2, 3.3))
    style_ax(ax)

    x = np.arange(len(threads))
    w = 0.36
    ax.bar(x - w / 2, old_ms, width=w, color="#CBD5E1", edgecolor=SLATE, lw=0.7, label="Old (16-task cap)")
    ax.bar(x + w / 2, new_ms, width=w, color=TEAL, edgecolor=NAVY, lw=0.7, label="New (Scalable split)")

    # Highlight peak speedup bars (12T and 24T)
    for idx in [3, 4, 5]:  # 12, 16, 24 threads
        sp = old_ms[idx] / new_ms[idx]
        ax.text(x[idx], max(old_ms[idx], new_ms[idx]) + 0.7, f"{sp:.2f}x",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=RED)

    ax.set_xticks(x)
    ax.set_xticklabels([str(t) for t in threads], fontsize=8.5)
    ax.set_xlabel("Threads (p)", fontsize=9, fontweight="bold")
    ax.set_ylabel("Quadtree Build Time (ms)", fontsize=9, fontweight="bold")
    ax.set_title("Pthreads Build Fix (coPapersDBLP)", fontsize=9.6, fontweight="bold", loc="left", pad=6)
    ax.set_ylim(0, max(old_ms) * 1.18)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=LIGHT_GRAY, fontsize=7.8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_pthreads_opt.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_scaling_plot()
    make_phase_breakdown()
    make_leaf_plot()
    make_crossover_plot()
    make_pthreads_opt_plot()
    print(f"Generated 5 slide charts in {OUT_DIR}")
