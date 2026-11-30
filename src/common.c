#define _POSIX_C_SOURCE 200809L
#include "common.h"
#include <matio.h>
#include <string.h>
#include <time.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <errno.h>

void free_quadtree(Cell *cell) {
    if (cell == NULL) {
        return;
    }
    if (cell->is_leaf) {
        free(cell->point_indices);
    } else {
        for (int c = 0; c < 4; c++) {
            free_quadtree(cell->children[c]);
        }
    }
    free(cell);
}

/* Computes unnormalized repulsive force and Z contribution for a single node i via Barnes-Hut */
void compute_repulsion_for_node(int i, double yi_x, double yi_y, const double *Y,
                                double *F_rep_x, double *F_rep_y, double *Z_i,
                                const Cell *root_cell, double theta) {
    double force_x = 0.0;
    double force_y = 0.0;
    double z_sum = 0.0;

    if (root_cell == NULL) {
        *F_rep_x = 0.0;
        *F_rep_y = 0.0;
        *Z_i = 0.0;
        return;
    }

    // Explicit stack avoids recursion overhead during quadtree traversal
    const Cell *stack[256];
    int stack_ptr = 0;

    stack[stack_ptr++] = root_cell;

    while (stack_ptr > 0) {
        const Cell *cell = stack[--stack_ptr];

        if (cell->N_cell == 0) continue;

        double diff_x = yi_x - cell->center_x;
        double diff_y = yi_y - cell->center_y;
        double dist_sq = diff_x * diff_x + diff_y * diff_y;
        double dist = sqrt(dist_sq);

        // Barnes-Hut opening criterion: approximate distant cell as a single mass N_cell
        if (dist > 0.0 && (cell->r_cell / dist) < theta) {
            double mult_Z = 1.0 / (1.0 + dist_sq);
            double mult_F = mult_Z * mult_Z;

            z_sum += (double)cell->N_cell * mult_Z;
            force_x += (double)cell->N_cell * mult_F * diff_x;
            force_y += (double)cell->N_cell * mult_F * diff_y;
        } else if (cell->is_leaf) {
            for (int p = 0; p < cell->num_points_inside; p++) {
                int j = cell->point_indices[p];
                if (i == j) continue; // Skip self-interaction

                double dx = yi_x - Y[2 * j];
                double dy = yi_y - Y[2 * j + 1];
                double d_sq = dx * dx + dy * dy;

                double mult_Z = 1.0 / (1.0 + d_sq); // (1 + d^2)^-1
                double mult_F = mult_Z * mult_Z;    // (1 + d^2)^-2

                z_sum += mult_Z;
                force_x += mult_F * dx;
                force_y += mult_F * dy;
            }
        } else {
            // Cell too close: descend into non-empty child quadrants
            for (int c = 0; c < 4; c++) {
                if (cell->children[c] != NULL) {
                    stack[stack_ptr++] = cell->children[c];
                }
            }
        }
    }

    *F_rep_x = force_x;
    *F_rep_y = force_y;
    *Z_i = z_sum;
}

/* Monotonic wall-clock time in seconds, unaffected by system clock adjustments */
double get_wtime(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

double max_abs_diff(int64_t len, const double *a, const double *b) {
    double max_err = 0.0;
    for (int64_t i = 0; i < len; i++) {
        double err = fabs(a[i] - b[i]);
        if (err > max_err) max_err = err;
    }
    return max_err;
}

/* L_inf relative error: max|val - ref| / max|ref| (falls back to absolute error if max|ref| == 0) */
double rel_max_error(int64_t len, const double *val, const double *ref) {
    double max_diff = 0.0;
    double max_ref = 0.0;
    for (int64_t i = 0; i < len; i++) {
        double diff = fabs(val[i] - ref[i]);
        double mag = fabs(ref[i]);
        if (diff > max_diff) max_diff = diff;
        if (mag > max_ref) max_ref = mag;
    }
    return (max_ref > 0.0) ? (max_diff / max_ref) : max_diff;
}

int has_ref_file(const char *graph_base) {
    char path[4096];
    snprintf(path, sizeof(path), "%s-ref.mat", graph_base);
    return (access(path, R_OK) == 0) ? 1 : 0;
}

/* Creates all intermediate parent directories for filepath (mkdir -p equivalent) */
static void ensure_parent_dir(const char *filepath) {
    char tmp[4096];
    snprintf(tmp, sizeof(tmp), "%s", filepath);
    char *slash = strrchr(tmp, '/');
    if (!slash || slash == tmp) return;
    *slash = '\0';

    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
                /* Intermediate errors ignored; final file open reports failure if needed */
            }
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
        /* Ignored here */
    }
}

/* Maps an input path (<prefix>/data/<name>) to an output path (<prefix>/results/<subdir>/<name><ext>) */
void build_results_path(const char *graph_base, const char *subdir,
                        const char *ext, char *out_buf, size_t buf_len) {
    const char *slash = strrchr(graph_base, '/');
    const char *gname = slash ? (slash + 1) : graph_base;

    const char *data_seg = strstr(graph_base, "/data/");
    if (data_seg != NULL) {
        size_t prefix_len = (size_t)(data_seg - graph_base);
        snprintf(out_buf, buf_len, "%.*s/results/%s/%s%s",
                 (int)prefix_len, graph_base, subdir, gname, ext);
    } else if (strncmp(graph_base, "data/", 5) == 0) {
        snprintf(out_buf, buf_len, "results/%s/%s%s", subdir, gname, ext);
    } else {
        snprintf(out_buf, buf_len, "results/%s/%s%s", subdir, gname, ext);
    }
}

/* Saves outputs in MATLAB v7.3 (HDF5) format without duplicating large arrays in memory */
int save_results_mat(const char *out_path, int64_t n,
                     const double *beta, const double *Fattr,
                     const double *Frep, double Z) {
    ensure_parent_dir(out_path);
    /* Remove existing file first because Mat_CreateVer with HDF5 fails if the target exists */
    unlink(out_path);

    mat_t *mat = Mat_CreateVer(out_path, NULL, MAT_FT_MAT73);
    if (!mat) {
        fprintf(stderr, "Error: cannot create MAT file '%s'\n", out_path);
        return -1;
    }

    size_t dims_vec[2] = { (size_t)n, 1 };
    size_t dims_2xn[2] = { 2, (size_t)n };
    size_t dims_scl[2] = { 1, 1 };

    int rc = 0;
    matvar_t *v_beta  = Mat_VarCreate("beta",  MAT_C_DOUBLE, MAT_T_DOUBLE, 2, dims_vec, (void *)beta,  MAT_F_DONT_COPY_DATA);
    matvar_t *v_fattr = Mat_VarCreate("Fattr", MAT_C_DOUBLE, MAT_T_DOUBLE, 2, dims_2xn, (void *)Fattr, MAT_F_DONT_COPY_DATA);
    matvar_t *v_frep  = Mat_VarCreate("Frep",  MAT_C_DOUBLE, MAT_T_DOUBLE, 2, dims_2xn, (void *)Frep,  MAT_F_DONT_COPY_DATA);
    matvar_t *v_z     = Mat_VarCreate("Z",     MAT_C_DOUBLE, MAT_T_DOUBLE, 2, dims_scl, &Z,            MAT_F_DONT_COPY_DATA);

    if (!v_beta || !v_fattr || !v_frep || !v_z) {
        fprintf(stderr, "Error: Mat_VarCreate failed when saving '%s'\n", out_path);
        rc = -1;
    } else {
        if (Mat_VarWrite(mat, v_beta,  MAT_COMPRESSION_ZLIB) != 0) rc = -1;
        if (Mat_VarWrite(mat, v_fattr, MAT_COMPRESSION_ZLIB) != 0) rc = -1;
        if (Mat_VarWrite(mat, v_frep,  MAT_COMPRESSION_ZLIB) != 0) rc = -1;
        if (Mat_VarWrite(mat, v_z,     MAT_COMPRESSION_NONE) != 0) rc = -1;
    }

    if (v_beta)  Mat_VarFree(v_beta);
    if (v_fattr) Mat_VarFree(v_fattr);
    if (v_frep)  Mat_VarFree(v_frep);
    if (v_z)     Mat_VarFree(v_z);
    Mat_Close(mat);
    return rc;
}

int write_embedding_csv(const char *path, int64_t n,
                        const double *Y, const int64_t *label) {
    ensure_parent_dir(path);
    FILE *fp = fopen(path, "w");
    if (!fp) {
        fprintf(stderr, "Error: cannot open %s for writing\n", path);
        return -1;
    }
    fprintf(fp, "x,y,label\n");
    for (int64_t i = 0; i < n; i++) {
        fprintf(fp, "%.10g,%.10g,%lld\n", Y[2 * i], Y[2 * i + 1], (long long)label[i]);
    }
    fclose(fp);
    return 0;
}

static double *extract_subset_points(int64_t n_total, const double *Y_full, int64_t subset_n) {
    double *Y_sub = (double *)malloc((size_t)(2 * subset_n) * sizeof(double));
    if (!Y_sub) {
        return NULL;
    }
    if (subset_n == n_total) {
        memcpy(Y_sub, Y_full, (size_t)(2 * subset_n) * sizeof(double));
    } else {
        /* Uniform strided sampling preserves the global spatial distribution of Y0 */
        for (int64_t i = 0; i < subset_n; i++) {
            int64_t src = (i * n_total) / subset_n;
            Y_sub[2 * i]     = Y_full[2 * src];
            Y_sub[2 * i + 1] = Y_full[2 * src + 1];
        }
    }
    return Y_sub;
}

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_double(double *arr, int count) {
    if (count <= 0) return 0.0;
    qsort(arr, (size_t)count, sizeof(double), cmp_double_asc);
    if (count % 2 == 1) {
        return arr[count / 2];
    }
    return 0.5 * (arr[count / 2 - 1] + arr[count / 2]);
}

int benchmark_repulsion_subset(int64_t n_total, const double *Y_full,
                               int64_t subset_n, int leaf_capacity, double theta,
                               const RepulsionOps *ops, RepulsionBenchResult *out) {
    if (!Y_full || !ops || !out || subset_n < 2 || subset_n > n_total) {
        return -1;
    }

    double *Y_sub = extract_subset_points(n_total, Y_full, subset_n);
    double *F_bh  = (double *)malloc((size_t)(2 * subset_n) * sizeof(double));
    double *F_dir = (double *)malloc((size_t)(2 * subset_n) * sizeof(double));
    if (!Y_sub || !F_bh || !F_dir) {
        free(Y_sub);
        free(F_bh);
        free(F_dir);
        return -1;
    }

    /* Probe run (also acts as warmup when subset_n is small) */
    double t0 = get_wtime();
    Cell *root = ops->build_quadtree(subset_n, Y_sub, leaf_capacity);
    double t1 = get_wtime();
    ops->compute_centers_of_mass(root, Y_sub);
    double t2 = get_wtime();
    double Z_bh = ops->compute_F_rep(subset_n, Y_sub, F_bh, root, theta);
    double t3 = get_wtime();
    free_quadtree(root);

    double td0 = get_wtime();
    double Z_dir = ops->compute_F_rep_direct(subset_n, Y_sub, F_dir);
    double td1 = get_wtime();

    double probe_build = t1 - t0;
    double probe_com   = t2 - t1;
    double probe_walk  = t3 - t2;
    double probe_bh    = t3 - t0;
    double probe_dir   = td1 - td0;

    double min_t = (probe_bh < probe_dir) ? probe_bh : probe_dir;
    double max_t = (probe_bh > probe_dir) ? probe_bh : probe_dir;

    /* For fast runs (<50 ms), repeat 3-51 times and report the median to reduce timer noise */
    int reps = 1;
    if (max_t < 0.05) {
        double target = 0.03;
        double est = (min_t > 1e-6) ? (target / min_t) : 51.0;
        reps = (int)est;
        if (reps < 5) reps = 5;
        if (reps > 51) reps = 51;
        /* Cap total per-point benchmark duration around ~0.30 s */
        if (max_t > 0.0 && (double)reps * max_t > 0.30) {
            reps = (int)(0.30 / max_t);
            if (reps < 3) reps = 3;
        }
    }

    if (reps == 1) {
        out->time_build    = probe_build;
        out->time_com      = probe_com;
        out->time_walk     = probe_walk;
        out->time_bh_total = probe_bh;
        out->time_direct   = probe_dir;
    } else {
        double t_build[64], t_com[64], t_walk[64], t_bh[64], t_dir[64];
        for (int r = 0; r < reps; r++) {
            double b0 = get_wtime();
            Cell *r_root = ops->build_quadtree(subset_n, Y_sub, leaf_capacity);
            double b1 = get_wtime();
            ops->compute_centers_of_mass(r_root, Y_sub);
            double b2 = get_wtime();
            Z_bh = ops->compute_F_rep(subset_n, Y_sub, F_bh, r_root, theta);
            double b3 = get_wtime();
            free_quadtree(r_root);

            double d0 = get_wtime();
            Z_dir = ops->compute_F_rep_direct(subset_n, Y_sub, F_dir);
            double d1 = get_wtime();

            t_build[r] = b1 - b0;
            t_com[r]   = b2 - b1;
            t_walk[r]  = b3 - b2;
            t_bh[r]    = b3 - b0;
            t_dir[r]   = d1 - d0;
        }
        out->time_build    = median_double(t_build, reps);
        out->time_com      = median_double(t_com, reps);
        out->time_walk     = median_double(t_walk, reps);
        out->time_bh_total = median_double(t_bh, reps);
        out->time_direct   = median_double(t_dir, reps);
    }

    out->n            = subset_n;
    out->reps         = reps;
    out->frep_rel_err = rel_max_error(2 * subset_n, F_bh, F_dir);
    out->z_rel_err    = (Z_dir != 0.0) ? (fabs(Z_bh - Z_dir) / fabs(Z_dir)) : fabs(Z_bh - Z_dir);

    free(Y_sub);
    free(F_bh);
    free(F_dir);
    return 0;
}

int run_subset_benchmark(const char *graph_base, int64_t n_total, const double *Y_full,
                         int64_t subset_n, int leaf_capacity, double theta,
                         const char *impl_label, const RepulsionOps *ops) {
    if (subset_n < 2 || subset_n > n_total) {
        fprintf(stderr, "Error: --subset n must be between 2 and %lld (got %lld)\n",
                (long long)n_total, (long long)subset_n);
        return -1;
    }

    RepulsionBenchResult res;
    if (benchmark_repulsion_subset(n_total, Y_full, subset_n, leaf_capacity, theta, ops, &res) != 0) {
        fprintf(stderr, "Error: subset benchmark failed for n = %lld\n", (long long)subset_n);
        return -1;
    }

    double speedup_full = (res.time_bh_total > 0.0) ? (res.time_direct / res.time_bh_total) : 0.0;
    double speedup_walk = (res.time_walk > 0.0) ? (res.time_direct / res.time_walk) : 0.0;
    const char *faster  = (res.time_bh_total < res.time_direct) ? "Barnes-Hut" : "Direct O(n^2)";

    printf("Graph: %s (subset n = %lld / %lld, theta = %g, leaf_capacity = %d, %s)\n",
           graph_base, (long long)subset_n, (long long)n_total, theta, leaf_capacity, impl_label);
    printf("\n--- Subset Repulsion Comparison (median of %d run%s) ---\n",
           res.reps, res.reps == 1 ? "" : "s");
    printf("  Quadtree build    : %.6f s\n", res.time_build);
    printf("  Centers of mass   : %.6f s\n", res.time_com);
    printf("  Barnes-Hut walk   : %.6f s\n", res.time_walk);
    printf("  Barnes-Hut total  : %.6f s\n", res.time_bh_total);
    printf("  Direct O(n^2)     : %.6f s\n", res.time_direct);
    printf("  Speedup (BH full) : %.2fx  (Faster: %s)\n", speedup_full, faster);
    printf("  Speedup (BH walk) : %.2fx\n", speedup_walk);
    printf("  BH vs Direct Frep : %.6e\n", res.frep_rel_err);
    printf("  BH vs Direct Z    : %.6e\n", res.z_rel_err);

    return 0;
}

static void print_crossover_row(const RepulsionBenchResult *r) {
    double speedup = (r->time_bh_total > 0.0) ? (r->time_direct / r->time_bh_total) : 0.0;
    const char *faster = (r->time_bh_total < r->time_direct) ? "Barnes-Hut" : "Direct";
    printf("%7lld | %11.6f | %10.6f | %11.6f | %12.6f | %11.6f | %6.2fx | %s\n",
           (long long)r->n, r->time_build, r->time_com, r->time_walk,
           r->time_bh_total, r->time_direct, speedup, faster);
    fflush(stdout);
}

int run_crossover_search(const char *graph_base, int64_t n_total, const double *Y_full,
                         int leaf_capacity, double theta,
                         const char *impl_label, const RepulsionOps *ops) {
    if (n_total < 2) {
        fprintf(stderr, "Error: need at least 2 points for crossover search\n");
        return -1;
    }

    printf("=== Direct O(n^2) vs Barnes-Hut Crossover Search ===\n");
    printf("Graph: %s (max n = %lld, theta = %g, leaf_capacity = %d, %s)\n\n",
           graph_base, (long long)n_total, theta, leaf_capacity, impl_label);
    printf("      n | BH build(s) | BH CoM (s) | BH walk (s) | BH total (s) |  Direct (s) | Speedup | Faster\n");
    printf("--------+-------------+------------+-------------+--------------+-------------+---------+-----------\n");

    int64_t start_n = 64;
    if (start_n < (int64_t)leaf_capacity * 2) start_n = (int64_t)leaf_capacity * 2;
    if (start_n > n_total) start_n = n_total;

    int64_t last_direct_n = -1;
    int64_t first_bh_n    = -1;
    int     bh_wins       = 0;

    /* Exponential doubling until Barnes-Hut beats Direct twice consecutively */
    for (int64_t cur_n = start_n; ; ) {
        RepulsionBenchResult res;
        if (benchmark_repulsion_subset(n_total, Y_full, cur_n, leaf_capacity, theta, ops, &res) != 0) {
            fprintf(stderr, "Error: benchmark failed at n = %lld\n", (long long)cur_n);
            return -1;
        }
        print_crossover_row(&res);

        if (res.time_bh_total < res.time_direct) {
            if (first_bh_n < 0) {
                first_bh_n = cur_n;
            }
            bh_wins++;
            if (bh_wins >= 2) {
                break;
            }
        } else {
            last_direct_n = cur_n;
            first_bh_n    = -1;
            bh_wins       = 0;
        }

        if (cur_n >= n_total) {
            break;
        }
        int64_t next_n = cur_n * 2;
        if (next_n > n_total) next_n = n_total;
        cur_n = next_n;
    }

    if (first_bh_n < 0) {
        printf("\n--- Crossover Result ---\n");
        printf("  Direct O(n^2) remained faster up to n = %lld.\n", (long long)n_total);
        return 0;
    }

    if (last_direct_n < 0) {
        printf("\n--- Crossover Result ---\n");
        printf("  Barnes-Hut was already faster at the smallest tested n = %lld.\n", (long long)first_bh_n);
        return 0;
    }

    /* Binary search refinement in [last_direct_n, first_bh_n] within ~5% tolerance */
    int64_t lo = last_direct_n;
    int64_t hi = first_bh_n;
    int64_t tol = lo / 20;
    if (tol < 16) tol = 16;

    printf("\n--- Binary Search Refinement (%lld .. %lld) ---\n", (long long)lo, (long long)hi);
    printf("      n | BH build(s) | BH CoM (s) | BH walk (s) | BH total (s) |  Direct (s) | Speedup | Faster\n");
    printf("--------+-------------+------------+-------------+--------------+-------------+---------+-----------\n");

    while (hi - lo > tol) {
        int64_t mid = lo + (hi - lo) / 2;
        RepulsionBenchResult res;
        if (benchmark_repulsion_subset(n_total, Y_full, mid, leaf_capacity, theta, ops, &res) != 0) {
            fprintf(stderr, "Error: benchmark failed at n = %lld\n", (long long)mid);
            return -1;
        }
        print_crossover_row(&res);

        if (res.time_bh_total < res.time_direct) {
            hi = mid;
        } else {
            lo = mid;
        }
    }

    int64_t crossover_n = (lo + hi) / 2;
    printf("\n--- Crossover Result ---\n");
    printf("  Crossover point     : n ~= %lld  (bracket: [%lld, %lld])\n",
           (long long)crossover_n, (long long)lo, (long long)hi);
    printf("  For n <  %lld : Direct O(n^2) is faster\n", (long long)hi);
    printf("  For n >= %lld : Barnes-Hut (build + CoM + walk) is faster\n", (long long)hi);

    return 0;
}
