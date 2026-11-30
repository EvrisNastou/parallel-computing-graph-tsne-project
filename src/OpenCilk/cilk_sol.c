#include "cilk_sol.h"

void compute_p_cond(int64_t n, const int64_t *row_ptr, const double *val,
                    double *p_cond, double *beta, double u) {
    double tol = 1e-5;
    int max_iter = 100;

    // OpenCilk dynamically balances iterations across workers via work-stealing
    cilk_for (int64_t i = 0; i < n; i++) {
        int64_t start = row_ptr[i];
        int64_t end = row_ptr[i + 1];
        int64_t d_i = end - start;

        if (d_i == 0) {
            beta[i] = 0.0;
            continue;
        }

        // Target Shannon entropy for perplexity u: H_target = log(min(u, d_i))
        double target_H = log(fmin(u, (double)d_i));

        int is_uniform = 1;
        double max_w = -1.0;

        if (val != NULL) {
            max_w = val[start];
            for (int64_t k = start; k < end; k++) {
                if (val[k] != max_w) is_uniform = 0;
                if (val[k] > max_w) max_w = val[k];
            }
        }

        // Uniform distribution when degree <= u or all edge weights are equal (beta = 0)
        if (d_i <= u || is_uniform) {
            beta[i] = 0.0;
            double p_uni = 1.0 / (double)d_i;
            for (int64_t k = start; k < end; k++) {
                p_cond[k] = p_uni;
            }
            continue;
        }

        // Bisection search for beta_i matching target_H
        double beta_min = 0.0;
        double beta_max = DBL_MAX;
        double beta_cur = 1.0;

        for (int iter = 0; iter < max_iter; iter++) {
            double sum_p = 0.0;

            // Normalize weights by max_w before exponentiation to prevent overflow
            for (int64_t k = start; k < end; k++) {
                p_cond[k] = pow(val[k] / max_w, beta_cur);
                sum_p += p_cond[k];
            }

            double H = 0.0;
            for (int64_t k = start; k < end; k++) {
                p_cond[k] /= sum_p;
                if (p_cond[k] > 1e-12) { // Guard against log(0)
                    H -= p_cond[k] * log(p_cond[k]);
                }
            }

            if (fabs(H - target_H) < tol || iter == max_iter - 1) {
                break;
            }

            if (H > target_H) {
                // Entropy too high (distribution too flat) -> increase beta
                beta_min = beta_cur;
                if (beta_max == DBL_MAX) {
                    beta_cur *= 2.0; // Exponentially expand until an upper bracket is found
                } else {
                    beta_cur = (beta_cur + beta_max) / 2.0;
                }
            } else {
                // Entropy too low (distribution too sharp) -> decrease beta
                beta_max = beta_cur;
                beta_cur = (beta_cur + beta_min) / 2.0;
            }
        }
        beta[i] = beta_cur;
    }
}


/* Symmetrizes conditional probabilities: p_ij = (p_{j|i} + p_{i|j}) / (2n) */
void compute_symmetric_P(int64_t n, const int64_t *row_ptr, const int64_t *col_ind,
                         const double *p_cond, double *p_final) {
    double inv_2n = 1.0 / (2.0 * (double)n);

    cilk_for (int64_t i = 0; i < n; i++) {
        for (int64_t k = row_ptr[i]; k < row_ptr[i + 1]; k++) {
            int64_t j = col_ind[k];

            // Linear search in row j to locate the reverse edge (j, i)
            int64_t reverse_idx = -1;
            int64_t start_j = row_ptr[j];
            int64_t end_j   = row_ptr[j + 1];

            for (int64_t m = start_j; m < end_j; m++) {
                if (col_ind[m] == i) {
                    reverse_idx = m;
                    break;
                }
            }

            if (reverse_idx != -1) {
                p_final[k] = (p_cond[k] + p_cond[reverse_idx]) * inv_2n;
            } else {
                // Fallback for asymmetric input graphs where reverse edge (j, i) is absent
                p_final[k] = p_cond[k] * inv_2n;
            }
        }
    }
}


/* Computes attractive forces: F_attr(i) = sum_j (p_ij / (1 + ||y_i - y_j||^2)) * (y_i - y_j) */
void compute_F_attr(int64_t n, const int64_t *row_ptr, const int64_t *col_ind,
                    const double *p_final, const double *Y, double *F_attr) {
    cilk_for (int64_t i = 0; i < n; i++) {
        double yi_x = Y[2 * i];
        double yi_y = Y[2 * i + 1];

        double force_x = 0.0;
        double force_y = 0.0;

        for (int64_t k = row_ptr[i]; k < row_ptr[i + 1]; k++) {
            int64_t j = col_ind[k];
            double diff_x = yi_x - Y[2 * j];
            double diff_y = yi_y - Y[2 * j + 1];
            double d_ij_sq = diff_x * diff_x + diff_y * diff_y;
            double A_ij = p_final[k] / (1.0 + d_ij_sq);

            force_x += A_ij * diff_x;
            force_y += A_ij * diff_y;
        }

        F_attr[2 * i] = force_x;
        F_attr[2 * i + 1] = force_y;
    }
}


/* Parallel divide-and-conquer bounding box reduction (serial cutoff 8192 to amortize spawn overhead) */
static void find_bbox_cilk(const double *Y, int64_t lo, int64_t hi,
                           double *min_x, double *max_x, double *min_y, double *max_y) {
    if (hi - lo <= 8192) {
        double lx_min = Y[2 * lo], lx_max = Y[2 * lo];
        double ly_min = Y[2 * lo + 1], ly_max = Y[2 * lo + 1];
        for (int64_t i = lo + 1; i < hi; i++) {
            double x = Y[2 * i];
            double y = Y[2 * i + 1];
            if (x < lx_min) lx_min = x;
            if (x > lx_max) lx_max = x;
            if (y < ly_min) ly_min = y;
            if (y > ly_max) ly_max = y;
        }
        *min_x = lx_min;
        *max_x = lx_max;
        *min_y = ly_min;
        *max_y = ly_max;
        return;
    }

    int64_t mid = lo + (hi - lo) / 2;
    double lmin_x, lmax_x, lmin_y, lmax_y;
    double rmin_x, rmax_x, rmin_y, rmax_y;

    cilk_spawn find_bbox_cilk(Y, lo, mid, &lmin_x, &lmax_x, &lmin_y, &lmax_y);
    find_bbox_cilk(Y, mid, hi, &rmin_x, &rmax_x, &rmin_y, &rmax_y);
    cilk_sync;

    *min_x = fmin(lmin_x, rmin_x);
    *max_x = fmax(lmax_x, rmax_x);
    *min_y = fmin(lmin_y, rmin_y);
    *max_y = fmax(lmax_y, rmax_y);
}


/* Recursively builds a quadtree cell by partitioning space into 4 quadrants */
static Cell *build_cell(const int *pts, int count, double x_min, double y_min,
                        double side, const double *Y, int leaf_capacity, int depth) {
    if (count == 0) {
        return NULL;
    }

    Cell *cell = (Cell *)calloc(1, sizeof(Cell));
    if (!cell) {
        fprintf(stderr, "Memory allocation failed for quadtree cell\n");
        exit(1);
    }

    cell->N_cell = count;
    cell->r_cell = side * sqrt(2.0); // Cell diagonal used by the Barnes-Hut criterion

    // Depth cap (depth >= 40) prevents infinite recursion on coincident points
    if (count <= leaf_capacity || depth >= 40) {
        cell->is_leaf = 1;
        cell->num_points_inside = count;
        cell->point_indices = (int *)malloc((size_t)count * sizeof(int));
        if (!cell->point_indices) {
            fprintf(stderr, "Memory allocation failed for leaf point_indices\n");
            exit(1);
        }
        for (int p = 0; p < count; p++) {
            cell->point_indices[p] = pts[p];
        }
        return cell;
    }

    cell->is_leaf = 0;
    double half = 0.5 * side;
    double mid_x = x_min + half;
    double mid_y = y_min + half;

    // Pass 1: count points per quadrant (0: NW, 1: NE, 2: SW, 3: SE)
    int counts[4] = {0, 0, 0, 0};
    for (int p = 0; p < count; p++) {
        int idx = pts[p];
        double x = Y[2 * idx];
        double y = Y[2 * idx + 1];
        int q = (x >= mid_x ? 1 : 0) + (y < mid_y ? 2 : 0);
        counts[q]++;
    }

    int *q_buf = (int *)malloc((size_t)count * sizeof(int));
    if (!q_buf) {
        fprintf(stderr, "Memory allocation failed for quadtree partition buffer\n");
        exit(1);
    }

    // Pass 2: counting-sort partition into contiguous per-quadrant slices in q_buf
    int offsets[4];
    offsets[0] = 0;
    offsets[1] = counts[0];
    offsets[2] = offsets[1] + counts[1];
    offsets[3] = offsets[2] + counts[2];

    int pos[4] = {offsets[0], offsets[1], offsets[2], offsets[3]};
    for (int p = 0; p < count; p++) {
        int idx = pts[p];
        double x = Y[2 * idx];
        double y = Y[2 * idx + 1];
        int q = (x >= mid_x ? 1 : 0) + (y < mid_y ? 2 : 0);
        q_buf[pos[q]++] = idx;
    }

    double child_x[4] = {x_min, mid_x, x_min, mid_x};
    double child_y[4] = {mid_y, mid_y, y_min, y_min};

    // Spawn child subtrees in parallel only above the 4096-point granularity cutoff
    if (count > 4096) {
        for (int q = 0; q < 4; q++) {
            if (counts[q] > 0) {
                cell->children[q] = cilk_spawn build_cell(q_buf + offsets[q], counts[q],
                                                          child_x[q], child_y[q], half,
                                                          Y, leaf_capacity, depth + 1);
            }
        }
        cilk_sync;
    } else {
        for (int q = 0; q < 4; q++) {
            if (counts[q] > 0) {
                cell->children[q] = build_cell(q_buf + offsets[q], counts[q],
                                               child_x[q], child_y[q], half,
                                               Y, leaf_capacity, depth + 1);
            }
        }
    }

    free(q_buf);
    return cell;
}


Cell *build_quadtree(int64_t n, const double *Y, int leaf_capacity) {
    if (n <= 0) {
        return NULL;
    }

    double min_x = Y[0], max_x = Y[0];
    double min_y = Y[1], max_y = Y[1];
    find_bbox_cilk(Y, 0, n, &min_x, &max_x, &min_y, &max_y);

    // Square bounding box with small padding (*1.001 + 1e-9) so all points lie strictly inside
    double cx = 0.5 * (min_x + max_x);
    double cy = 0.5 * (min_y + max_y);
    double side = fmax(max_x - min_x, max_y - min_y) * 1.001 + 1e-9;
    double x_min = cx - 0.5 * side;
    double y_min = cy - 0.5 * side;

    int *pts = (int *)malloc((size_t)n * sizeof(int));
    if (!pts) {
        fprintf(stderr, "Memory allocation failed for root point indices\n");
        exit(1);
    }

    cilk_for (int64_t i = 0; i < n; i++) {
        pts[i] = (int)i;
    }

    Cell *root = build_cell(pts, (int)n, x_min, y_min, side, Y, leaf_capacity, 0);

    free(pts);
    return root;
}


/* Bottom-up center of mass aggregation with parallel cilk_spawn above the 4096-point cutoff */
void compute_centers_of_mass(Cell *cell, const double *Y) {
    if (cell == NULL) {
        return;
    }

    if (cell->is_leaf) {
        double sum_x = 0.0;
        double sum_y = 0.0;
        for (int p = 0; p < cell->num_points_inside; p++) {
            int idx = cell->point_indices[p];
            sum_x += Y[2 * idx];
            sum_y += Y[2 * idx + 1];
        }
        cell->center_x = sum_x / (double)cell->num_points_inside;
        cell->center_y = sum_y / (double)cell->num_points_inside;
        return;
    }

    if (cell->N_cell > 4096) {
        for (int c = 0; c < 4; c++) {
            if (cell->children[c] != NULL) {
                cilk_spawn compute_centers_of_mass(cell->children[c], Y);
            }
        }
        cilk_sync;
    } else {
        for (int c = 0; c < 4; c++) {
            if (cell->children[c] != NULL) {
                compute_centers_of_mass(cell->children[c], Y);
            }
        }
    }

    double sum_x = 0.0;
    double sum_y = 0.0;
    int total_N = 0;
    for (int c = 0; c < 4; c++) {
        Cell *child = cell->children[c];
        if (child != NULL) {
            sum_x += (double)child->N_cell * child->center_x;
            sum_y += (double)child->N_cell * child->center_y;
            total_N += child->N_cell;
        }
    }

    if (total_N > 0) {
        cell->center_x = sum_x / (double)total_N;
        cell->center_y = sum_y / (double)total_N;
    }
}


/* Parallel divide-and-conquer sum reduction to accumulate Z without data races */
static double reduce_sum_cilk(const double *arr, int64_t lo, int64_t hi) {
    if (hi - lo <= 4096) {
        double s = 0.0;
        for (int64_t i = lo; i < hi; i++) {
            s += arr[i];
        }
        return s;
    }

    int64_t mid = lo + (hi - lo) / 2;
    double left = cilk_spawn reduce_sum_cilk(arr, lo, mid);
    double right = reduce_sum_cilk(arr, mid, hi);
    cilk_sync;
    return left + right;
}


/* Approximate Barnes-Hut repulsion using per-node Z_arr for lock-free parallel reduction */
double compute_F_rep(int64_t n, const double *Y, double *F_rep,
                     const Cell *root_cell, double theta) {
    if (n <= 0) {
        return 0.0;
    }

    double *Z_arr = (double *)malloc((size_t)n * sizeof(double));
    if (!Z_arr) {
        fprintf(stderr, "Memory allocation failed for Z_arr\n");
        exit(1);
    }

    cilk_for (int64_t i = 0; i < n; i++) {
        double fx = 0.0, fy = 0.0, z_i = 0.0;
        compute_repulsion_for_node((int)i, Y[2 * i], Y[2 * i + 1], Y,
                                   &fx, &fy, &z_i, root_cell, theta);
        F_rep[2 * i] = fx;
        F_rep[2 * i + 1] = fy;
        Z_arr[i] = z_i;
    }

    double Z_total = reduce_sum_cilk(Z_arr, 0, n);
    free(Z_arr);

    if (Z_total > 0.0) {
        double inv_Z = 1.0 / Z_total;
        cilk_for (int64_t i = 0; i < n; i++) {
            F_rep[2 * i] *= inv_Z;
            F_rep[2 * i + 1] *= inv_Z;
        }
    }

    return Z_total;
}


/* Exact O(n^2) pairwise repulsion (used for accuracy validation and crossover benchmarking) */
double compute_F_rep_direct(int64_t n, const double *Y, double *F_rep) {
    if (n <= 0) {
        return 0.0;
    }

    double *Z_arr = (double *)malloc((size_t)n * sizeof(double));
    if (!Z_arr) {
        fprintf(stderr, "Memory allocation failed for Z_arr\n");
        exit(1);
    }

    cilk_for (int64_t i = 0; i < n; i++) {
        double yi_x = Y[2 * i];
        double yi_y = Y[2 * i + 1];
        double fx = 0.0, fy = 0.0, z_i = 0.0;

        for (int64_t j = 0; j < n; j++) {
            if (i == j) continue;
            double dx = yi_x - Y[2 * j];
            double dy = yi_y - Y[2 * j + 1];
            double d_sq = dx * dx + dy * dy;

            double mult_Z = 1.0 / (1.0 + d_sq);
            double mult_F = mult_Z * mult_Z;

            z_i += mult_Z;
            fx += mult_F * dx;
            fy += mult_F * dy;
        }

        F_rep[2 * i] = fx;
        F_rep[2 * i + 1] = fy;
        Z_arr[i] = z_i;
    }

    double Z_total = reduce_sum_cilk(Z_arr, 0, n);
    free(Z_arr);

    if (Z_total > 0.0) {
        double inv_Z = 1.0 / Z_total;
        cilk_for (int64_t i = 0; i < n; i++) {
            F_rep[2 * i] *= inv_Z;
            F_rep[2 * i + 1] *= inv_Z;
        }
    }

    return Z_total;
}


/* t-SNE cost gradient: grad = 4 * (F_attr - F_rep) */
void compute_gradient(int64_t n, const double *F_attr, const double *F_rep, double *grad) {
    cilk_for (int64_t i = 0; i < 2 * n; i++) {
        grad[i] = 4.0 * (F_attr[i] - F_rep[i]);
    }
}
