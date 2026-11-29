#!/usr/bin/env bash
# Benchmark script: runs all implementations (OpenCilk, openMP, pthreads,
# pthreads_old, Sequential) across thread counts on all datasets in data/,
# saves timings to CSV files in src/plots/timings/, prints a function-level
# pthreads vs pthreads_old comparison, and runs the Barnes-Hut vs Direct O(n^2)
# crossover search to report the n where Barnes-Hut becomes faster.
#
# Usage:
#   ./run_benchmarks.sh
#   RUNS=3 ./run_benchmarks.sh
#   THREADS="2 4 8 12 16 24 32" ./run_benchmarks.sh
#   IMPLS="pthreads pthreads_old" ./run_benchmarks.sh
#   CROSSOVER_THREADS=8 RUN_CROSSOVER=1 ./run_benchmarks.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DATA_DIR="$PROJECT_ROOT/data"
OUT_DIR="$SCRIPT_DIR/timings"

mkdir -p "$OUT_DIR"

THREADS="${THREADS:-2 4 8 12 16 24 32}"
RUNS="${RUNS:-3}"
RUN_CROSSOVER="${RUN_CROSSOVER:-1}"
CROSSOVER_THREADS="${CROSSOVER_THREADS:-8}"
RUN_DIRECT_K49="${RUN_DIRECT_K49:-1}"
DIRECT_THREADS="${DIRECT_THREADS:-16}"

# Discover all base datasets in data/ (exclude *-Y0.mat and *-ref.mat)
DATASETS=()
for f in "$DATA_DIR"/*.mat; do
    base="$(basename "$f" .mat)"
    case "$base" in
        *-Y0|*-ref) continue ;;
        *) DATASETS+=("$base") ;;
    esac
done

if [ "${#DATASETS[@]}" -eq 0 ]; then
    echo "Error: no datasets found in $DATA_DIR" >&2
    exit 1
fi

echo "Project root      : $PROJECT_ROOT"
echo "Datasets          : ${DATASETS[*]}"
echo "Threads           : $THREADS"
echo "Runs / point      : $RUNS"
echo "Crossover check   : $RUN_CROSSOVER (parallel threads = $CROSSOVER_THREADS)"
echo "Output dir        : $OUT_DIR"
echo ""

if [ -n "${IMPLS:-}" ]; then
    read -r -a IMPL_LIST <<< "$IMPLS"
else
    IMPL_LIST=("OpenCilk" "openMP" "pthreads" "pthreads_old" "Sequential")
fi

ensure_built() {
    local dir="$1"
    local bin="$2"
    if [ ! -x "$PROJECT_ROOT/src/$dir/$bin" ]; then
        echo "[build] Compiling $dir..."
        make -C "$PROJECT_ROOT/src/$dir" "$bin"
    fi
}

for impl in "${IMPL_LIST[@]}"; do
    case "$impl" in
        OpenCilk)     ensure_built "OpenCilk"     "tsne_cilk" ;;
        openMP)       ensure_built "openMP"       "tsne_omp" ;;
        pthreads)     ensure_built "pthreads"     "tsne_pthreads" ;;
        pthreads_old) ensure_built "pthreads_old" "tsne_pthreads" ;;
        Sequential)   ensure_built "Sequential"   "tsne_seq" ;;
        *)
            echo "Unknown implementation: $impl" >&2
            exit 1
            ;;
    esac
done

# Extract a timing field (in seconds) from program stdout
extract_field() {
    local output="$1"
    local label="$2"
    printf '%s\n' "$output" | awk -v lbl="$label" '
        index($0, lbl) {
            for (i = 1; i <= NF; i++) {
                if ($i == ":") {
                    print $(i + 1)
                    exit
                }
            }
        }
    '
}

# Compute median of a whitespace-separated list of numbers
median_of() {
    printf '%s\n' "$@" | sort -g | awk '
        { a[NR] = $1 }
        END {
            if (NR == 0) { print "NaN"; exit }
            if (NR % 2 == 1) printf "%.6f\n", a[(NR + 1) / 2]
            else printf "%.6f\n", (a[NR / 2] + a[NR / 2 + 1]) / 2.0
        }
    '
}

# Run a single implementation for a given dataset and thread count
run_once() {
    local impl="$1"
    local dataset_path="$2"
    local t="$3"

    case "$impl" in
        OpenCilk)
            CILK_NWORKERS="$t" "$PROJECT_ROOT/src/OpenCilk/tsne_cilk" "$dataset_path"
            ;;
        openMP)
            OMP_NUM_THREADS="$t" "$PROJECT_ROOT/src/openMP/tsne_omp" "$dataset_path"
            ;;
        pthreads)
            "$PROJECT_ROOT/src/pthreads/tsne_pthreads" "$dataset_path" -t "$t"
            ;;
        pthreads_old)
            "$PROJECT_ROOT/src/pthreads_old/tsne_pthreads" "$dataset_path" -t "$t"
            ;;
        Sequential)
            "$PROJECT_ROOT/src/Sequential/tsne_seq" "$dataset_path"
            ;;
        *)
            echo "Unknown implementation: $impl" >&2
            return 1
            ;;
    esac
}

# Run crossover search (--crossover) for a given implementation and dataset
run_crossover_once() {
    local impl="$1"
    local dataset_path="$2"
    local t="$3"

    case "$impl" in
        OpenCilk)
            CILK_NWORKERS="$t" "$PROJECT_ROOT/src/OpenCilk/tsne_cilk" "$dataset_path" --crossover
            ;;
        openMP)
            OMP_NUM_THREADS="$t" "$PROJECT_ROOT/src/openMP/tsne_omp" "$dataset_path" --crossover
            ;;
        pthreads)
            "$PROJECT_ROOT/src/pthreads/tsne_pthreads" "$dataset_path" -t "$t" --crossover
            ;;
        pthreads_old)
            "$PROJECT_ROOT/src/pthreads_old/tsne_pthreads" "$dataset_path" -t "$t" --crossover
            ;;
        Sequential)
            "$PROJECT_ROOT/src/Sequential/tsne_seq" "$dataset_path" --crossover
            ;;
        *)
            echo "Unknown implementation: $impl" >&2
            return 1
            ;;
    esac
}

for impl in "${IMPL_LIST[@]}"; do
    csv_file="$OUT_DIR/${impl}.csv"
    echo "dataset,threads,total_s,p_total_s,attraction_s,quadtree_build_s,centers_of_mass_s,barnes_hut_walk_s,gradient_s" > "$csv_file"

    echo "============================================================"
    echo "Benchmarking: $impl -> $csv_file"
    echo "============================================================"

    if [ "$impl" = "Sequential" ]; then
        impl_threads="1"
    else
        impl_threads="$THREADS"
    fi

    for ds in "${DATASETS[@]}"; do
        ds_path="$DATA_DIR/$ds"
        echo "--- Dataset: $ds ---"

        for t in $impl_threads; do
            totals=()
            p_totals=()
            attrs=()
            builds=()
            coms=()
            walks=()
            grads=()

            run_failed=0
            for ((r = 1; r <= RUNS; r++)); do
                if ! out="$(run_once "$impl" "$ds_path" "$t" 2>&1)"; then
                    echo "  [WARN] $impl | $ds | threads=$t (run $r) failed:" >&2
                    echo "$out" | sed 's/^/    /' >&2
                    run_failed=1
                    break
                fi

                totals+=("$(extract_field "$out" "Total")")
                p_totals+=("$(extract_field "$out" "P (total)")")
                attrs+=("$(extract_field "$out" "Attraction")")
                builds+=("$(extract_field "$out" "Quadtree build")")
                coms+=("$(extract_field "$out" "Centers of mass")")
                walks+=("$(extract_field "$out" "Barnes-Hut walk")")
                grads+=("$(extract_field "$out" "Gradient")")
            done

            if [ "$run_failed" -eq 1 ]; then
                continue
            fi

            med_total="$(median_of "${totals[@]}")"
            med_p="$(median_of "${p_totals[@]}")"
            med_attr="$(median_of "${attrs[@]}")"
            med_build="$(median_of "${builds[@]}")"
            med_com="$(median_of "${coms[@]}")"
            med_walk="$(median_of "${walks[@]}")"
            med_grad="$(median_of "${grads[@]}")"

            echo "$ds,$t,$med_total,$med_p,$med_attr,$med_build,$med_com,$med_walk,$med_grad" >> "$csv_file"
            printf "  threads=%-2s | total=%ss (walk=%ss, build=%ss, com=%ss, P=%ss)\n" \
                "$t" "$med_total" "$med_walk" "$med_build" "$med_com" "$med_p"
        done
    done
    echo ""
done

# ==================== Function-level comparison: pthreads vs pthreads_old ====================
if [ -f "$OUT_DIR/pthreads.csv" ] && [ -f "$OUT_DIR/pthreads_old.csv" ]; then
    echo "================================================================================"
    echo "Function-Level Comparison: pthreads (scalable tasks) vs pthreads_old (16 tasks)"
    echo "================================================================================"
    awk -F',' '
        NR == FNR {
            if (FNR == 1) next
            k = $1 "|" $2
            old_tot[k]   = $3
            old_build[k] = $6
            old_com[k]   = $7
            old_walk[k]  = $8
            next
        }
        FNR == 1 {
            printf "%-15s %3s | %18s | %18s | %16s\n",
                   "Dataset", "Thr", "Quadtree Build(ms)", "Centers of Mass(ms)", "Total Time (s)"
            printf "--------------------+--------------------+--------------------+------------------\n"
            next
        }
        {
            k = $1 "|" $2
            if (!(k in old_build)) next
            nb = $6 * 1000.0; ob = old_build[k] * 1000.0
            nc = $7 * 1000.0; oc = old_com[k] * 1000.0
            sp_b = (nb > 0) ? (ob / nb) : 0
            sp_c = (nc > 0) ? (oc / nc) : 0
            printf "%-15s %3s | %5.2f->%5.2f (%4.2fx) | %5.2f->%5.2f (%4.2fx) | %6.3f->%6.3f\n",
                   $1, $2, ob, nb, sp_b, oc, nc, sp_c, old_tot[k], $3
        }
    ' "$OUT_DIR/pthreads_old.csv" "$OUT_DIR/pthreads.csv"
    echo ""
fi

# ==================== Crossover Check: Barnes-Hut vs Direct O(n^2) ====================
if [ "$RUN_CROSSOVER" = "1" ]; then
    CROSSOVER_CSV="$OUT_DIR/crossover.csv"
    CROSSOVER_SWEEP_CSV="$OUT_DIR/crossover_sweep.csv"
    echo "impl,dataset,threads,crossover_n,bracket_lo,bracket_hi,bh_faster_from_n" > "$CROSSOVER_CSV"
    echo "impl,dataset,threads,n,bh_build_s,bh_com_s,bh_walk_s,bh_total_s,direct_s,speedup,faster" > "$CROSSOVER_SWEEP_CSV"

    echo "================================================================================"
    echo "Crossover Check: Finding n where Barnes-Hut outperforms Direct O(n^2)"
    echo "================================================================================"

    # Run crossover on main implementations present in IMPL_LIST (skip pthreads_old unless alone)
    CROSSOVER_LIST=()
    for impl in "${IMPL_LIST[@]}"; do
        if [ "$impl" != "pthreads_old" ]; then
            CROSSOVER_LIST+=("$impl")
        fi
    done
    if [ "${#CROSSOVER_LIST[@]}" -eq 0 ]; then
        CROSSOVER_LIST=("${IMPL_LIST[@]}")
    fi

    for impl in "${CROSSOVER_LIST[@]}"; do
        if [ "$impl" = "Sequential" ]; then
            ct="1"
        else
            ct="$CROSSOVER_THREADS"
        fi

        for ds in "${DATASETS[@]}"; do
            ds_path="$DATA_DIR/$ds"
            echo "--- Crossover: $impl (threads=$ct) | Dataset: $ds ---"
            if ! cout="$(run_crossover_once "$impl" "$ds_path" "$ct" 2>&1)"; then
                echo "  [WARN] Crossover failed for $impl on $ds:" >&2
                echo "$cout" | sed 's/^/    /' >&2
                continue
            fi

            # Print full crossover table & result
            echo "$cout"
            echo ""

            # Extract sweep table rows into crossover_sweep.csv
            printf '%s\n' "$cout" | awk -v impl="$impl" -v ds="$ds" -v thr="$ct" '
                /^[[:space:]]*[0-9]+[[:space:]]*\|/ {
                    gsub(/\|/, " ")
                    n = $1; b = $2; c = $3; w = $4; tot = $5; dir = $6; sp = $7; fast = $8
                    sub(/x$/, "", sp)
                    printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n",
                           impl, ds, thr, n, b, c, w, tot, dir, sp, fast
                }
            ' >> "$CROSSOVER_SWEEP_CSV"

            # Extract crossover point and bracket into crossover.csv
            summary_line="$(printf '%s\n' "$cout" | awk -v impl="$impl" -v ds="$ds" -v thr="$ct" '
                /Crossover point/ {
                    cn = ""; lo = ""; hi = ""
                    if (match($0, /n ~= ([0-9]+)/, m)) cn = m[1]
                    if (match($0, /\[([0-9]+), ([0-9]+)\]/, b)) { lo = b[1]; hi = b[2] }
                    printf "%s,%s,%s,%s,%s,%s,%s\n", impl, ds, thr, cn, lo, hi, hi
                    found = 1
                }
                /already faster at the smallest tested n =/ {
                    if (match($0, /n = ([0-9]+)/, m)) {
                        printf "%s,%s,%s,%s,%s,%s,%s\n", impl, ds, thr, m[1], m[1], m[1], m[1]
                        found = 1
                    }
                }
                /remained faster up to n =/ {
                    if (match($0, /n = ([0-9]+)/, m)) {
                        printf "%s,%s,%s,>%s,%s,%s,>%s\n", impl, ds, thr, m[1], m[1], m[1], m[1]
                        found = 1
                    }
                }
            ')"
            if [ -n "$summary_line" ]; then
                echo "$summary_line" >> "$CROSSOVER_CSV"
            fi
        done
    done

    echo "================================================================================"
    echo "Crossover Summary: Minimum n where Barnes-Hut is faster than Direct O(n^2)"
    echo "================================================================================"
    awk -F',' '
        NR == 1 {
            printf "%-12s %-15s %7s | %12s | %16s | %s\n",
                   "Impl", "Dataset", "Threads", "Crossover n", "Bracket [lo,hi]", "Barnes-Hut faster for"
            printf "-------------+-----------------+---------+--------------+------------------+----------------------\n"
            next
        }
        {
            printf "%-12s %-15s %7s | %12s | [%6s, %6s] | n >= %s\n",
                   $1, $2, $3, $4, $5, $6, $7
        }
    ' "$CROSSOVER_CSV"
    echo ""
fi

# ==================== Direct O(n^2) vs Barnes-Hut on full k49_norm_10NN ====================
if [ "$RUN_DIRECT_K49" = "1" ] && [ -f "$DATA_DIR/k49_norm_10NN.mat" ]; then
    DIRECT_CSV="$OUT_DIR/direct_k49.csv"
    echo "impl,dataset,threads,leaf_capacity,bh_build_s,bh_com_s,bh_walk_s,bh_full_s,direct_s,speedup_bh_full,bh_vs_direct_frep_rel_err,bh_vs_direct_z_rel_err" > "$DIRECT_CSV"

    echo "================================================================================"
    echo "Direct O(n^2) vs Barnes-Hut on full k49_norm_10NN (threads = $DIRECT_THREADS)"
    echo "================================================================================"

    for impl in "${IMPL_LIST[@]}"; do
        if [ "$impl" = "pthreads_old" ]; then continue; fi
        dt="$DIRECT_THREADS"
        if [ "$impl" = "Sequential" ]; then dt="1"; fi

        d_builds=(); d_coms=(); d_walks=(); d_bhfull=(); d_dirs=()
        frep_err=""; z_err=""
        for ((r = 1; r <= RUNS; r++)); do
            case "$impl" in
                OpenCilk)   dout="$(CILK_NWORKERS="$dt" "$PROJECT_ROOT/src/OpenCilk/tsne_cilk" "$DATA_DIR/k49_norm_10NN" --direct 2>&1)" ;;
                openMP)     dout="$(OMP_NUM_THREADS="$dt" "$PROJECT_ROOT/src/openMP/tsne_omp" "$DATA_DIR/k49_norm_10NN" --direct 2>&1)" ;;
                pthreads)   dout="$("$PROJECT_ROOT/src/pthreads/tsne_pthreads" "$DATA_DIR/k49_norm_10NN" -t "$dt" --direct 2>&1)" ;;
                Sequential) dout="$("$PROJECT_ROOT/src/Sequential/tsne_seq" "$DATA_DIR/k49_norm_10NN" --direct 2>&1)" ;;
            esac
            b="$(extract_field "$dout" "Quadtree build")"
            c="$(extract_field "$dout" "Centers of mass")"
            w="$(extract_field "$dout" "Barnes-Hut walk")"
            dir="$(extract_field "$dout" "Direct time")"
            bhf="$(awk -v b="$b" -v c="$c" -v w="$w" 'BEGIN { printf "%.6f", b + c + w }')"
            frep_err="$(extract_field "$dout" "BH vs Direct Frep")"
            z_err="$(extract_field "$dout" "BH vs Direct Z")"
            d_builds+=("$b"); d_coms+=("$c"); d_walks+=("$w"); d_bhfull+=("$bhf"); d_dirs+=("$dir")
        done
        mb="$(median_of "${d_builds[@]}")"
        mc="$(median_of "${d_coms[@]}")"
        mw="$(median_of "${d_walks[@]}")"
        mbf="$(median_of "${d_bhfull[@]}")"
        md="$(median_of "${d_dirs[@]}")"
        msp="$(awk -v d="$md" -v b="$mbf" 'BEGIN { if (b > 0) printf "%.2f", d / b; else print "0.00" }')"
        echo "$impl,k49_norm_10NN,$dt,16,$mb,$mc,$mw,$mbf,$md,$msp,$frep_err,$z_err" >> "$DIRECT_CSV"
        printf "  %-10s (%2sT) | Direct=%ss | BH_full=%ss | Speedup=%sx\n" "$impl" "$dt" "$md" "$mbf" "$msp"
    done
    echo ""
fi

echo "All benchmarks finished! Results saved in: $OUT_DIR"
echo "Generate plots with: python3 \"$SCRIPT_DIR/plot_timings.py\""
