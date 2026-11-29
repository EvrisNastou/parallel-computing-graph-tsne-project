#!/usr/bin/env bash
# Grid benchmark script: runs parallel implementations (OpenCilk, openMP,
# pthreads) across combinations of thread counts and leaf_capacity values on
# all datasets in data/, saving timings to CSV files in src/plots/timings_grid/.
#
# Usage:
#   ./run_grid_benchmarks.sh
#   RUNS=3 ./run_grid_benchmarks.sh
#   THREADS="2 4 8 12 16 24 32" LEAFS="1 4 8 16 32 64 128" ./run_grid_benchmarks.sh
#   IMPLS="openMP pthreads" ./run_grid_benchmarks.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DATA_DIR="$PROJECT_ROOT/data"
OUT_DIR="$SCRIPT_DIR/timings_grid"

mkdir -p "$OUT_DIR"

THREADS="${THREADS:-2 4 8 12 16 24 32}"
LEAFS="${LEAFS:-1 4 8 16 32 64 128}"
RUNS="${RUNS:-1}"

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

echo "Project root    : $PROJECT_ROOT"
echo "Datasets        : ${DATASETS[*]}"
echo "Threads         : $THREADS"
echo "Leaf capacities : $LEAFS"
echo "Runs / point    : $RUNS"
echo "Output dir      : $OUT_DIR"
echo ""

if [ -n "${IMPLS:-}" ]; then
    read -r -a IMPL_LIST <<< "$IMPLS"
else
    IMPL_LIST=("OpenCilk" "openMP" "pthreads")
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
        *)
            echo "Unknown implementation: $impl" >&2
            exit 1
            ;;
    esac
done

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

run_once() {
    local impl="$1"
    local dataset_path="$2"
    local t="$3"
    local leaf="$4"

    case "$impl" in
        OpenCilk)
            CILK_NWORKERS="$t" "$PROJECT_ROOT/src/OpenCilk/tsne_cilk" "$dataset_path" "$leaf"
            ;;
        openMP)
            OMP_NUM_THREADS="$t" "$PROJECT_ROOT/src/openMP/tsne_omp" "$dataset_path" "$leaf"
            ;;
        pthreads)
            "$PROJECT_ROOT/src/pthreads/tsne_pthreads" "$dataset_path" "$leaf" -t "$t"
            ;;
        pthreads_old)
            "$PROJECT_ROOT/src/pthreads_old/tsne_pthreads" "$dataset_path" "$leaf" -t "$t"
            ;;
        *)
            echo "Unknown implementation: $impl" >&2
            return 1
            ;;
    esac
}

for impl in "${IMPL_LIST[@]}"; do
    csv_file="$OUT_DIR/${impl}.csv"
    echo "dataset,threads,leaf_capacity,total_s,quadtree_build_s,centers_of_mass_s,barnes_hut_walk_s" > "$csv_file"

    echo "============================================================"
    echo "Grid Benchmarking: $impl -> $csv_file"
    echo "============================================================"

    for ds in "${DATASETS[@]}"; do
        ds_path="$DATA_DIR/$ds"
        echo "--- Dataset: $ds ---"

        for leaf in $LEAFS; do
            for t in $THREADS; do
                totals=()
                builds=()
                coms=()
                walks=()

                run_failed=0
                for ((r = 1; r <= RUNS; r++)); do
                    if ! out="$(run_once "$impl" "$ds_path" "$t" "$leaf" 2>&1)"; then
                        echo "  [WARN] $impl | $ds | leaf=$leaf | threads=$t (run $r) failed:" >&2
                        echo "$out" | sed 's/^/    /' >&2
                        run_failed=1
                        break
                    fi

                    totals+=("$(extract_field "$out" "Total")")
                    builds+=("$(extract_field "$out" "Quadtree build")")
                    coms+=("$(extract_field "$out" "Centers of mass")")
                    walks+=("$(extract_field "$out" "Barnes-Hut walk")")
                done

                if [ "$run_failed" -eq 1 ]; then
                    continue
                fi

                med_total="$(median_of "${totals[@]}")"
                med_build="$(median_of "${builds[@]}")"
                med_com="$(median_of "${coms[@]}")"
                med_walk="$(median_of "${walks[@]}")"

                echo "$ds,$t,$leaf,$med_total,$med_build,$med_com,$med_walk" >> "$csv_file"
                printf "  leaf=%-3s threads=%-2s | total=%ss (build=%ss, walk=%ss)\n" \
                    "$leaf" "$t" "$med_total" "$med_build" "$med_walk"
            done
        done
    done
    echo ""
done

echo "All grid benchmarks finished! Results saved in: $OUT_DIR"
echo "Generate 2D heatmaps & 3D plots with: python3 \"$SCRIPT_DIR/plot_grid_timings.py\""
