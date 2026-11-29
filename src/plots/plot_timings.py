#!/usr/bin/env python3
"""
Plot execution times vs number of threads for all parallel implementations
(OpenCilk, openMP, pthreads) and Sequential baseline across all datasets,
plus function-level comparison of pthreads vs pthreads_old and Direct O(n^2)
vs Barnes-Hut crossover curves.

Generates:
  - <impl>_scaling.png                : Per-implementation scaling + overhead region
  - compare_<dataset>.png             : All parallel implementations overlaid per dataset
  - speedup_vs_sequential.png         : Parallel speedup (T_seq / T_par) vs threads
  - phase_breakdown.png               : Phase breakdown (absolute time + % share)
  - compare_quadtree_pthreads.png     : Function-level pthreads vs pthreads_old (Quadtree build)
  - compare_pthreads_functions.png    : Per-function comparison & speedup (pthreads vs pthreads_old)
  - crossover_bh_vs_direct.png        : Barnes-Hut vs Direct O(n^2) time vs n & crossover point

Usage:
    python3 plot_timings.py
    python3 plot_timings.py --timings-dir ./timings --out-dir ./figures
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Main parallel implementations: (name, color, marker)
MAIN_PARALLEL_IMPLS = [
    ("OpenCilk", "#1f77b4", "o"),
    ("openMP",   "#ff7f0e", "s"),
    ("pthreads", "#2ca02c", "^"),
]

IMPL_COLORS = {
    "Sequential": "#9467bd",
    "OpenCilk":   "#1f77b4",
    "openMP":     "#ff7f0e",
    "pthreads":   "#2ca02c",
}

IMPL_MARKERS = {
    "Sequential": "D",
    "OpenCilk":   "o",
    "openMP":     "s",
    "pthreads":   "^",
}


def load_csv(csv_path: Path):
    """Return dict: dataset -> list of dicts sorted by threads."""
    data = defaultdict(list)
    if not csv_path.exists():
        return data

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                entry = {
                    "threads": int(row["threads"]),
                    "total_s": float(row["total_s"]),
                    "p_total_s": float(row.get("p_total_s", 0.0) or 0.0),
                    "attraction_s": float(row.get("attraction_s", 0.0) or 0.0),
                    "quadtree_build_s": float(row.get("quadtree_build_s", 0.0) or 0.0),
                    "centers_of_mass_s": float(row.get("centers_of_mass_s", 0.0) or 0.0),
                    "barnes_hut_walk_s": float(row.get("barnes_hut_walk_s", 0.0) or 0.0),
                    "gradient_s": float(row.get("gradient_s", 0.0) or 0.0),
                }
            except (ValueError, KeyError):
                continue
            data[row["dataset"]].append(entry)

    for ds in data:
        data[ds].sort(key=lambda r: r["threads"])
    return data


def load_crossover_summary(csv_path: Path):
    """Return list of crossover summary rows."""
    rows = []
    if not csv_path.exists():
        return rows
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def load_crossover_sweep(csv_path: Path):
    """Return dict: dataset -> impl -> list of dicts sorted by n (deduplicated by n)."""
    data = defaultdict(lambda: defaultdict(dict))
    if not csv_path.exists():
        return data
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                n_val = int(row["n"])
                entry = {
                    "threads": int(row["threads"]),
                    "n": n_val,
                    "bh_build_s": float(row["bh_build_s"]),
                    "bh_com_s": float(row["bh_com_s"]),
                    "bh_walk_s": float(row["bh_walk_s"]),
                    "bh_total_s": float(row["bh_total_s"]),
                    "direct_s": float(row["direct_s"]),
                    "speedup": float(row["speedup"]),
                    "faster": row.get("faster", ""),
                }
            except (ValueError, KeyError):
                continue
            data[row["dataset"]][row["impl"]][n_val] = entry

    sorted_data = defaultdict(dict)
    for ds, impl_map in data.items():
        for impl, n_map in impl_map.items():
            sorted_data[ds][impl] = [n_map[k] for k in sorted(n_map.keys())]
    return sorted_data


def plot_single_implementation(impl_name: str, color: str, marker: str,
                               ds_data: dict, seq_data: dict, out_dir: Path):
    """Create a multi-subplot figure for one parallel implementation across all datasets."""
    datasets = sorted(ds_data.keys())
    if not datasets:
        return

    n_ds = len(datasets)
    fig, axes = plt.subplots(1, n_ds, figsize=(5.5 * n_ds, 4.5), squeeze=False)
    axes = axes[0]

    for ax, ds in zip(axes, datasets):
        rows = ds_data[ds]
        threads = [r["threads"] for r in rows]
        totals = [r["total_s"] for r in rows]

        min_idx = min(range(len(totals)), key=lambda i: totals[i])
        best_t = threads[min_idx]
        best_time = totals[min_idx]

        speedup_txt = ""
        seq_rows = seq_data.get(ds, []) if seq_data else []
        if seq_rows and best_time > 0:
            sp = seq_rows[0]["total_s"] / best_time
            speedup_txt = f" ({sp:.2f}x vs Seq)"

        ax.plot(threads, totals, color=color, marker=marker, linewidth=2.1,
                markersize=6, label="Total time")
        ax.scatter([best_t], [best_time], color="black", s=95, zorder=5,
                   marker="*", label=f"Min: {best_time:.3f}s @ {best_t}T{speedup_txt}")
        ax.axvline(best_t, color="gray", linestyle="--", linewidth=1.2, alpha=0.8)

        if best_t < max(threads):
            ax.axvspan(best_t, max(threads), color="#d62728", alpha=0.08,
                       label="Overhead region")

        ax.set_title(ds, fontsize=11, fontweight="bold")
        ax.set_xlabel("Number of Threads", fontsize=10)
        ax.set_ylabel("Total Execution Time (s)", fontsize=10)
        ax.set_xticks(threads)
        ax.tick_params(axis="x", labelsize=8.5, rotation=45)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=8, loc="best")

    fig.suptitle(f"{impl_name} — Execution Time vs Threads",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    out_path = out_dir / f"{impl_name}_scaling.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_dataset_comparisons(all_data: dict, out_dir: Path):
    """Create one comparison plot per dataset overlaying OpenCilk, openMP, and pthreads."""
    all_datasets = sorted({
        ds for name, _, _ in MAIN_PARALLEL_IMPLS
        for ds in all_data.get(name, {}).keys()
    })
    seq_data = all_data.get("Sequential", {})

    for ds in all_datasets:
        fig, ax = plt.subplots(figsize=(9.0, 5.2))
        all_threads = set()
        plotted = False

        for impl_name, color, marker in MAIN_PARALLEL_IMPLS:
            rows = all_data.get(impl_name, {}).get(ds, [])
            if not rows:
                continue
            threads = [r["threads"] for r in rows]
            totals = [r["total_s"] for r in rows]
            all_threads.update(threads)

            min_idx = min(range(len(totals)), key=lambda i: totals[i])
            best_t = threads[min_idx]
            best_time = totals[min_idx]

            ax.plot(threads, totals, color=color, marker=marker, linestyle="-",
                    linewidth=2.3, markersize=6,
                    label=f"{impl_name} (min {best_time:.3f}s @ {best_t}T)")
            plotted = True

        if not plotted:
            plt.close(fig)
            continue

        seq_rows = seq_data.get(ds, [])
        if seq_rows:
            seq_t = seq_rows[0]["total_s"]
            ax.set_title(f"Dataset: {ds} — Parallel Execution Time (Sequential: {seq_t:.3f}s)",
                         fontsize=12.5, fontweight="bold")
        else:
            ax.set_title(f"Dataset: {ds} — Parallel Execution Time Comparison",
                         fontsize=12.5, fontweight="bold")

        ax.set_xlabel("Number of Threads", fontsize=11)
        ax.set_ylabel("Total Execution Time (s)", fontsize=11)
        ax.set_xticks(sorted(all_threads))
        ax.tick_params(axis="x", labelsize=9)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=9.5, loc="best")
        fig.tight_layout()

        out_path = out_dir / f"compare_{ds}.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"Saved: {out_path}")


def plot_speedup_vs_sequential(all_data: dict, out_dir: Path):
    """Plot parallel speedup (T_seq / T_parallel) vs threads across all datasets."""
    seq_data = all_data.get("Sequential", {})
    if not seq_data:
        return

    all_datasets = sorted({
        ds for name, _, _ in MAIN_PARALLEL_IMPLS
        for ds in (set(all_data.get(name, {}).keys()) & set(seq_data.keys()))
    })
    if not all_datasets:
        return

    n_ds = len(all_datasets)
    fig, axes = plt.subplots(1, n_ds, figsize=(5.8 * n_ds, 4.6), squeeze=False)
    axes = axes[0]

    for ax, ds in zip(axes, all_datasets):
        seq_t = seq_data[ds][0]["total_s"]
        all_threads = set()

        for impl_name, color, marker in MAIN_PARALLEL_IMPLS:
            rows = all_data.get(impl_name, {}).get(ds, [])
            if not rows:
                continue
            threads = [r["threads"] for r in rows]
            speedups = [(seq_t / r["total_s"]) if r["total_s"] > 0 else 0.0 for r in rows]
            all_threads.update(threads)
            max_idx = max(range(len(speedups)), key=lambda i: speedups[i])
            ax.plot(threads, speedups, color=color, marker=marker, linewidth=2.2, markersize=6,
                    label=f"{impl_name} (max {speedups[max_idx]:.2f}x @ {threads[max_idx]}T)")

        ax.axhline(1.0, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_title(f"{ds} (Seq: {seq_t:.2f}s)", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Number of Threads", fontsize=10)
        ax.set_ylabel("Speedup vs Sequential (x)", fontsize=10)
        if all_threads:
            ax.set_xticks(sorted(all_threads))
        ax.tick_params(axis="x", labelsize=8.5, rotation=45)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=8.5, loc="best")

    fig.suptitle("Parallel Speedup vs Sequential Baseline", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    out_path = out_dir / "speedup_vs_sequential.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_phase_breakdown(all_data: dict, out_dir: Path):
    """Plot phase breakdown (absolute time across parallel impls + % share at optimal threads)."""
    avail_impls = [name for name, _, _ in MAIN_PARALLEL_IMPLS if name in all_data]
    if not avail_impls:
        return

    datasets = sorted({
        ds for name in avail_impls
        for ds in all_data[name].keys()
    })
    if not datasets:
        return

    phases = [
        ("barnes_hut_walk_s", "Barnes-Hut walk", "#d62728"),
        ("p_total_s",         "P (total)",       "#1f77b4"),
        ("quadtree_build_s",  "Quadtree build",  "#2ca02c"),
        ("attraction_s",      "Attraction",      "#ff7f0e"),
        ("centers_of_mass_s", "Centers of mass", "#9467bd"),
        ("gradient_s",        "Gradient",        "#8c564b"),
    ]

    fig, (ax_abs, ax_pct) = plt.subplots(1, 2, figsize=(14.0, 5.2))

    # Left panel: Absolute time by phase across available parallel implementations @ best threads
    x_base = np.arange(len(datasets))
    n_impl = len(avail_impls)
    bar_w = min(0.26, 0.78 / max(n_impl, 1))

    for idx_i, impl_name in enumerate(avail_impls):
        offset = (idx_i - (n_impl - 1) / 2.0) * (bar_w + 0.02)
        best_rows = []
        valid_x = []
        for ds_idx, ds in enumerate(datasets):
            rows = all_data[impl_name].get(ds, [])
            if rows:
                best_rows.append(min(rows, key=lambda r: r["total_s"]))
                valid_x.append(x_base[ds_idx] + offset)
        if not best_rows:
            continue

        valid_x = np.array(valid_x)
        bottoms = np.zeros(len(best_rows))
        for key, label, color in phases:
            vals = np.array([r[key] for r in best_rows])
            ax_abs.bar(valid_x, vals, bottom=bottoms, width=bar_w,
                       color=color, edgecolor="black", linewidth=0.4,
                       label=label if idx_i == 0 else None)
            bottoms += vals

        short = {"OpenCilk": "Cilk", "openMP": "OMP", "pthreads": "Pthr"}.get(impl_name, impl_name)
        for xi, tot, r in zip(valid_x, bottoms, best_rows):
            ax_abs.text(xi, tot + 0.012, f"{short}\n{r['total_s']:.2f}s",
                        ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    ax_abs.set_title("Absolute Time by Phase (@ Optimal Threads)", fontsize=11.5, fontweight="bold")
    ax_abs.set_ylabel("Execution Time (s)", fontsize=10)
    ax_abs.set_xticks(x_base)
    ax_abs.set_xticklabels(datasets, fontsize=9.5, fontweight="bold")
    ax_abs.set_ylim(0, ax_abs.get_ylim()[1] * 1.20)
    ax_abs.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax_abs.legend(fontsize=8.2, loc="upper right")

    # Right panel: Percentage breakdown for reference parallel implementation
    ref_impl = "openMP" if "openMP" in all_data else avail_impls[0]
    ref_ds = [ds for ds in datasets if ds in all_data[ref_impl]]
    x_pos = list(range(len(ref_ds)))
    x_labels = []
    bottoms = [0.0] * len(ref_ds)
    best_rows = []
    for ds in ref_ds:
        best = min(all_data[ref_impl][ds], key=lambda r: r["total_s"])
        best_rows.append(best)
        x_labels.append(f"{ds}\n({best['threads']}T, {best['total_s']:.3f}s)")

    for key, label, color in phases:
        pcts = [
            (r[key] / r["total_s"] * 100.0) if r["total_s"] > 0 else 0.0
            for r in best_rows
        ]
        bars = ax_pct.bar(x_pos, pcts, bottom=bottoms, width=0.52, label=label, color=color)
        for idx, (bar, pct) in enumerate(zip(bars, pcts)):
            if pct >= 5.0:
                ax_pct.text(bar.get_x() + bar.get_width() / 2.0,
                            bottoms[idx] + pct / 2.0,
                            f"{pct:.1f}%", ha="center", va="center",
                            color="white", fontsize=8.5, fontweight="bold")
        bottoms = [b + p for b, p in zip(bottoms, pcts)]

    ax_pct.set_title(f"Phase Share ({ref_impl} @ optimal threads)",
                     fontsize=11.5, fontweight="bold")
    ax_pct.set_ylabel("Share of Total Time (%)", fontsize=10)
    ax_pct.set_xticks(x_pos)
    ax_pct.set_xticklabels(x_labels, fontsize=9)
    ax_pct.set_ylim(0, 105)
    ax_pct.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax_pct.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.30, 1.0))

    fig.tight_layout()
    out_path = out_dir / "phase_breakdown.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_pthreads_quadtree_focus(all_data: dict, out_dir: Path):
    """Focused function-level comparison of pthreads vs pthreads_old on Quadtree build."""
    if "pthreads" not in all_data or "pthreads_old" not in all_data:
        return

    all_datasets = sorted(
        set(all_data["pthreads"].keys()) & set(all_data["pthreads_old"].keys())
    )
    if not all_datasets:
        return

    n_ds = len(all_datasets)
    fig, axes = plt.subplots(1, n_ds, figsize=(5.8 * n_ds, 4.6), squeeze=False)
    axes = axes[0]

    for ax, ds in zip(axes, all_datasets):
        rows_new = all_data["pthreads"][ds]
        rows_old = all_data["pthreads_old"][ds]

        t_old = [r["threads"] for r in rows_old]
        v_old = [r["quadtree_build_s"] * 1000.0 for r in rows_old]
        t_new = [r["threads"] for r in rows_new]
        v_new = [r["quadtree_build_s"] * 1000.0 for r in rows_new]

        min_old = min(v_old)
        min_new = min(v_new)
        sp_min = (min_old / min_new) if min_new > 0 else 1.0

        ax.plot(t_old, v_old, color="#d62728", marker="D", linestyle="--",
                linewidth=2.0, markersize=5.5, markerfacecolor="white",
                label=f"pthreads_old (16 tasks, min {min_old:.2f}ms)")
        ax.plot(t_new, v_new, color="#2ca02c", marker="^", linestyle="-",
                linewidth=2.4, markersize=6.5,
                label=f"pthreads (scalable tasks, min {min_new:.2f}ms, {sp_min:.2f}x)")

        old_map = {r["threads"]: r["quadtree_build_s"] * 1000.0 for r in rows_old}
        common_t = [r["threads"] for r in rows_new if r["threads"] in old_map]
        if common_t:
            y_old_c = [old_map[t] for t in common_t]
            y_new_c = [r["quadtree_build_s"] * 1000.0 for r in rows_new if r["threads"] in old_map]
            ax.fill_between(common_t, y_new_c, y_old_c, color="#2ca02c", alpha=0.10)

        ax.set_title(ds, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Number of Threads", fontsize=10)
        ax.set_ylabel("Quadtree Build Time (ms)", fontsize=10)
        ax.set_xticks(sorted(set(t_old) | set(t_new)))
        ax.tick_params(axis="x", labelsize=8.5, rotation=45)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=8.2, loc="best")

    fig.suptitle("Function-Level Comparison: build_quadtree() — pthreads (Scalable) vs pthreads_old (16-Task Cap)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    out_path = out_dir / "compare_quadtree_pthreads.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_pthreads_function_comparison(all_data: dict, out_dir: Path):
    """Per-function speedup bar chart comparing pthreads vs pthreads_old across all phases."""
    if "pthreads" not in all_data or "pthreads_old" not in all_data:
        return

    all_datasets = sorted(
        set(all_data["pthreads"].keys()) & set(all_data["pthreads_old"].keys())
    )
    if not all_datasets:
        return

    metrics = [
        ("quadtree_build_s",  "Quadtree\nBuild",   "#2ca02c"),
        ("centers_of_mass_s", "Centers\nof Mass",  "#9467bd"),
        ("barnes_hut_walk_s", "Barnes-Hut\nWalk",  "#d62728"),
        ("p_total_s",         "P\n(total)",        "#1f77b4"),
        ("attraction_s",      "Attraction",        "#ff7f0e"),
        ("total_s",           "Total\nTime",       "#4d4d4d"),
    ]

    n_ds = len(all_datasets)
    fig, axes = plt.subplots(1, n_ds, figsize=(5.8 * n_ds, 4.7), squeeze=False)
    axes = axes[0]

    for ax, ds in zip(axes, all_datasets):
        rows_new = all_data["pthreads"][ds]
        rows_old = all_data["pthreads_old"][ds]
        old_map = {r["threads"]: r for r in rows_old}
        common = [(r, old_map[r["threads"]]) for r in rows_new if r["threads"] in old_map]
        if not common:
            continue

        # Pick the best thread count for pthreads on total_s (or quadtree_build_s at >= 8T)
        best_new, best_old = min(common, key=lambda pair: pair[0]["total_s"])
        thr = best_new["threads"]

        labels = [m[1] for m in metrics]
        colors = [m[2] for m in metrics]
        speedups = []
        for key, _, _ in metrics:
            tn = best_new[key]
            to = best_old[key]
            speedups.append((to / tn) if tn > 0 else 1.0)

        x = np.arange(len(metrics))
        bars = ax.bar(x, speedups, width=0.58, color=colors, edgecolor="black", linewidth=0.6)
        for bar, val in zip(bars, speedups):
            ax.text(bar.get_x() + bar.get_width() / 2.0, val + 0.03,
                    f"{val:.2f}x", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

        ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0, alpha=0.75)
        ax.set_title(f"{ds} (@ {thr} threads)", fontsize=11.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5, fontweight="bold")
        ax.set_ylabel("Speedup (pthreads_old / pthreads)", fontsize=10)
        ax.set_ylim(0, max(max(speedups), 1.2) * 1.22)
        ax.grid(True, axis="y", linestyle=":", alpha=0.6)

    fig.suptitle("Function-Level Speedup: pthreads (Scalable Tasks) over pthreads_old (16-Task Cap)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    out_path = out_dir / "compare_pthreads_functions.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_crossover(sweep_data: dict, summary_rows: list, out_dir: Path):
    """Plot Barnes-Hut total time vs Direct O(n^2) time as a function of n."""
    if not sweep_data:
        return

    datasets = sorted(sweep_data.keys())
    if not datasets:
        return

    # Map (impl, dataset) -> crossover_n (int if available)
    cross_map = {}
    for row in summary_rows:
        try:
            cross_map[(row["impl"], row["dataset"])] = int(row["bh_faster_from_n"])
        except (ValueError, KeyError):
            pass

    n_ds = len(datasets)
    fig, axes = plt.subplots(1, n_ds, figsize=(6.2 * n_ds, 4.9), squeeze=False)
    axes = axes[0]

    for ax, ds in zip(axes, datasets):
        impl_map = sweep_data[ds]
        for impl_name in sorted(impl_map.keys()):
            rows = impl_map[impl_name]
            if not rows:
                continue
            ns = [r["n"] for r in rows]
            bh_ms = [r["bh_total_s"] * 1000.0 for r in rows]
            dir_ms = [r["direct_s"] * 1000.0 for r in rows]
            thr = rows[0]["threads"]
            color = IMPL_COLORS.get(impl_name, "#333333")
            marker = IMPL_MARKERS.get(impl_name, "o")

            thr_tag = "1T" if impl_name == "Sequential" else f"{thr}T"
            cx = cross_map.get((impl_name, ds))
            cx_str = f", BH>=Direct @ n>={cx}" if cx is not None else ""

            ax.loglog(ns, dir_ms, color=color, marker=marker, linestyle="--",
                      linewidth=1.5, markersize=4.5, alpha=0.65, markerfacecolor="white",
                      label=f"{impl_name} ({thr_tag}) Direct O(n²)")
            ax.loglog(ns, bh_ms, color=color, marker=marker, linestyle="-",
                      linewidth=2.2, markersize=5.5,
                      label=f"{impl_name} ({thr_tag}) BH{cx_str}")

            if cx is not None:
                ax.axvline(cx, color=color, linestyle=":", linewidth=1.2, alpha=0.75)

        ax.set_title(ds, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Number of Points (n)", fontsize=10)
        ax.set_ylabel("Repulsion Time (ms, log scale)", fontsize=10)
        ax.grid(True, which="both", linestyle=":", alpha=0.55)
        ax.legend(fontsize=7.3, loc="best")

    fig.suptitle("Barnes-Hut vs Direct O(n²) Repulsion Crossover (Pointer-Based Quadtree)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    out_path = out_dir / "crossover_bh_vs_direct.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


def print_summaries(all_data: dict, crossover_rows: list):
    """Print overhead summary, pthreads function-level comparison, and crossover table."""
    seq_data = all_data.get("Sequential", {})

    print("\n=== Scaling & Overhead Summary (Parallel Implementations) ===")
    header = (f"{'Implementation':<15} {'Dataset':<15} {'Best T':>6} "
              f"{'Min Time(s)':>12} {'Speedup':>9} {'Max T':>6} {'Time@MaxT(s)':>13} {'Overhead':>10}")
    print(header)
    print("-" * len(header))

    for impl_name, _, _ in MAIN_PARALLEL_IMPLS:
        ds_data = all_data.get(impl_name, {})
        for ds in sorted(ds_data.keys()):
            rows = ds_data[ds]
            if not rows:
                continue
            best = min(rows, key=lambda r: r["total_s"])
            last = rows[-1]
            overhead_pct = ((last["total_s"] - best["total_s"]) / best["total_s"] * 100.0) if best["total_s"] > 0 else 0.0
            seq_rows = seq_data.get(ds, [])
            if seq_rows and best["total_s"] > 0:
                sp_str = f"{seq_rows[0]['total_s'] / best['total_s']:>8.2f}x"
            else:
                sp_str = f"{'N/A':>9}"
            print(f"{impl_name:<15} {ds:<15} {best['threads']:>6d} {best['total_s']:>12.6f} "
                  f"{sp_str} {last['threads']:>6d} {last['total_s']:>13.6f} {overhead_pct:>+9.1f}%")

    if "pthreads" in all_data and "pthreads_old" in all_data:
        print("\n=== Function-Level Summary: pthreads (Scalable) vs pthreads_old (16-Task Cap) ===")
        h2 = (f"{'Dataset':<15} {'Thr':>4} | {'Build Old->New (Spd)':<26} | "
              f"{'CoM Old->New (Spd)':<24} | {'Total Old->New':<18}")
        print(h2)
        print("-" * len(h2))
        for ds in sorted(set(all_data["pthreads"].keys()) & set(all_data["pthreads_old"].keys())):
            old_map = {r["threads"]: r for r in all_data["pthreads_old"][ds]}
            for rn in all_data["pthreads"][ds]:
                t = rn["threads"]
                if t not in old_map:
                    continue
                ro = old_map[t]
                sp_b = (ro["quadtree_build_s"] / rn["quadtree_build_s"]) if rn["quadtree_build_s"] > 0 else 0.0
                sp_c = (ro["centers_of_mass_s"] / rn["centers_of_mass_s"]) if rn["centers_of_mass_s"] > 0 else 0.0
                b_str = f"{ro['quadtree_build_s']*1e3:5.2f}->{rn['quadtree_build_s']*1e3:5.2f}ms ({sp_b:4.2f}x)"
                c_str = f"{ro['centers_of_mass_s']*1e3:5.2f}->{rn['centers_of_mass_s']*1e3:5.2f}ms ({sp_c:4.2f}x)"
                t_str = f"{ro['total_s']:6.3f}->{rn['total_s']:6.3f}s"
                print(f"{ds:<15} {t:>4d} | {b_str:<26} | {c_str:<24} | {t_str:<18}")

    if crossover_rows:
        print("\n=== Crossover Summary: Minimum n where Barnes-Hut Beats Direct O(n^2) ===")
        h3 = f"{'Impl':<12} {'Dataset':<15} {'Threads':>7} | {'Crossover n':>12} | {'Bracket [lo, hi]':>17} | {'BH faster for'}"
        print(h3)
        print("-" * len(h3))
        for row in crossover_rows:
            print(f"{row['impl']:<12} {row['dataset']:<15} {row['threads']:>7} | "
                  f"{row['crossover_n']:>12} | [{row['bracket_lo']:>6}, {row['bracket_hi']:>6}] | "
                  f"n >= {row['bh_faster_from_n']}")


def main():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Plot t-SNE thread-scaling, function-level pthreads comparison, and crossover benchmarks.")
    parser.add_argument("--timings-dir", type=Path, default=script_dir / "timings",
                        help="Directory containing <impl>.csv files")
    parser.add_argument("--out-dir", type=Path, default=script_dir / "figures",
                        help="Directory where PNG plots will be saved")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_data = {}
    seq_data = load_csv(args.timings_dir / "Sequential.csv")
    if seq_data:
        all_data["Sequential"] = seq_data

    for impl_name, color, marker in MAIN_PARALLEL_IMPLS:
        csv_path = args.timings_dir / f"{impl_name}.csv"
        ds_data = load_csv(csv_path)
        if not ds_data:
            print(f"[SKIP] No data found in {csv_path}")
            continue
        all_data[impl_name] = ds_data
        plot_single_implementation(impl_name, color, marker, ds_data, seq_data, args.out_dir)

    pthreads_old_data = load_csv(args.timings_dir / "pthreads_old.csv")
    if pthreads_old_data:
        all_data["pthreads_old"] = pthreads_old_data

    crossover_summary = load_crossover_summary(args.timings_dir / "crossover.csv")
    crossover_sweep = load_crossover_sweep(args.timings_dir / "crossover_sweep.csv")

    if not all_data and not crossover_sweep:
        print("No timing CSV files found. Run ./run_benchmarks.sh first.")
        return

    if all_data:
        plot_dataset_comparisons(all_data, args.out_dir)
        plot_speedup_vs_sequential(all_data, args.out_dir)
        plot_phase_breakdown(all_data, args.out_dir)
        plot_pthreads_quadtree_focus(all_data, args.out_dir)
        plot_pthreads_function_comparison(all_data, args.out_dir)

    if crossover_sweep:
        plot_crossover(crossover_sweep, crossover_summary, args.out_dir)

    print_summaries(all_data, crossover_summary)


if __name__ == "__main__":
    main()
