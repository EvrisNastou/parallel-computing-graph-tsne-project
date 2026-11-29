#include "open_Mp_sol.h"

void compute_p_cond(int64_t n, const int64_t *row_ptr, const double *val,
                    double *p_cond, double *beta, double u) {
    double tol = 1e-5;
    int max_iter = 100;

    // Εδώ λέμε στο OpenMP να μοιράσει το for-loop στους πυρήνες του CPU!
    #pragma omp parallel for schedule(dynamic, 64)
    for (int64_t i = 0; i < n; i++) {
        int64_t start = row_ptr[i];
        int64_t end = row_ptr[i + 1];
        int64_t d_i = end - start; // Πλήθος γειτόνων

        // Αν δεν έχει γείτονες, προχωράμε
        if (d_i == 0) {
            beta[i] = 0.0;
            continue;
        }

        // Στόχος εντροπίας: log(min(u, d_i))
        double target_H = log(fmin(u, (double)d_i));

        // Ελέγχουμε αν όλα τα βάρη είναι ίσα (ή αν είμαστε μη-σταθμισμένο γράφημα)
        int is_uniform = 1;
        double max_w = -1.0;

        if (val != NULL) {
            max_w = val[start];
            for (int64_t k = start; k < end; k++) {
                if (val[k] != max_w) is_uniform = 0;
                if (val[k] > max_w) max_w = val[k];
            }
        }

        // Συνθήκες για ομοιόμορφη κατανομή (Uniform)
        if (d_i <= u || is_uniform) {
            beta[i] = 0.0;
            double p_uni = 1.0 / (double)d_i;
            for (int64_t k = start; k < end; k++) {
                p_cond[k] = p_uni;
            }
            continue; // Πάμε στον επόμενο κόμβο
        }

        // --- Διαδικασία Bisection (Δυαδική Αναζήτηση) ---
        double beta_min = 0.0;
        double beta_max = DBL_MAX; // Αρχικά άπειρο
        double beta_cur = 1.0;

        for (int iter = 0; iter < max_iter; iter++) {
            double sum_p = 0.0;

            // Υπολογισμός (w_{ij}/max_w)^beta (με προστασία από υπερχείλιση)
            for (int64_t k = start; k < end; k++) {
                p_cond[k] = pow(val[k] / max_w, beta_cur);
                sum_p += p_cond[k];
            }

            // Κανονικοποίηση και υπολογισμός Εντροπίας (H_i)
            double H = 0.0;
            for (int64_t k = start; k < end; k++) {
                p_cond[k] /= sum_p;
                if (p_cond[k] > 1e-12) { // Αποφυγή log(0)
                    H -= p_cond[k] * log(p_cond[k]);
                }
            }

            // Ελέγχουμε αν πιάσαμε τον στόχο ή φτάσαμε στο τελευταίο βήμα
            if (fabs(H - target_H) < tol || iter == max_iter - 1) {
                break;
            }

            // Προσαρμογή του beta
            if (H > target_H) {
                // Η εντροπία είναι πολύ μεγάλη (απλωμένη κατανομή) -> Χρειαζόμαστε μεγαλύτερο beta
                beta_min = beta_cur;
                if (beta_max == DBL_MAX) {
                    beta_cur *= 2.0; // Διπλασιάζουμε μέχρι να βρούμε άνω όριο
                } else {
                    beta_cur = (beta_cur + beta_max) / 2.0;
                }
            } else {
                // Η εντροπία είναι πολύ μικρή (αιχμηρή κατανομή) -> Χρειαζόμαστε μικρότερο beta
                beta_max = beta_cur;
                beta_cur = (beta_cur + beta_min) / 2.0;
            }
        }
        // Αποθηκεύουμε το τελικό beta
        beta[i] = beta_cur;
    }
}


void compute_symmetric_P(int64_t n, const int64_t *row_ptr, const int64_t *col_ind,
                         const double *p_cond, double *p_final) {

    // Το OpenMP μοιράζει τους κόμβους i στους πυρήνες
    #pragma omp parallel for schedule(dynamic, 64)
    for (int64_t i = 0; i < n; i++) {
        double inv_2n = 1.0 / (2.0 * (double)n);

        // Κοιτάμε όλους τους γείτονες του κόμβου i
        for (int64_t k = row_ptr[i]; k < row_ptr[i + 1]; k++) {
            int64_t j = col_ind[k]; // Ο γείτονας j

            // Ψάχνουμε να βρούμε την αντίστροφη ακμή: από τον j προς τον i
            int64_t reverse_idx = -1;

            int64_t start_j = row_ptr[j];
            int64_t end_j   = row_ptr[j + 1];

            // Απλή γραμμική αναζήτηση στη γραμμή του j (Linear Search)
            for (int64_t m = start_j; m < end_j; m++) {
                if (col_ind[m] == i) {
                    reverse_idx = m;
                    break; // Τον βρήκαμε, σταματάμε το ψάξιμο
                }
            }

            // Υπολογίζουμε την τελική συμμετρική πιθανότητα
            if (reverse_idx != -1) {
                p_final[k] = (p_cond[k] + p_cond[reverse_idx]) * inv_2n;
            } else {
                // Σε ένα σωστό, συμμετρικό γράφημα δεν θα μπει ποτέ εδώ.
                // Το βάζουμε απλά ως δίχτυ ασφαλείας.
                p_final[k] = p_cond[k] * inv_2n;
            }
        }
    }
}


void compute_F_attr(int64_t n, const int64_t *row_ptr, const int64_t *col_ind,
                    const double *p_final, const double *Y, double *F_attr) {

    // Μοιράζουμε τους κόμβους στους πυρήνες (dynamic για ανομοιόμορφους βαθμούς κόμβων)
    #pragma omp parallel for schedule(dynamic, 64)
    for (int64_t i = 0; i < n; i++) {

        // Διαβάζουμε τις συντεταγμένες του κόμβου i
        double yi_x = Y[2 * i];
        double yi_y = Y[2 * i + 1];

        double force_x = 0.0;
        double force_y = 0.0;

        // Διατρέχουμε τους γείτονες του i
        for (int64_t k = row_ptr[i]; k < row_ptr[i + 1]; k++) {
            int64_t j = col_ind[k]; // Ο γείτονας j

            // Διαβάζουμε τις συντεταγμένες του κόμβου j
            double yj_x = Y[2 * j];
            double yj_y = Y[2 * j + 1];

            // Υπολογίζουμε τη διαφορά (yi - yj)
            double diff_x = yi_x - yj_x;
            double diff_y = yi_y - yj_y;

            // Τετραγωνισμένη απόσταση: d_ij^2 = (xi-xj)^2 + (yi-yj)^2
            double d_ij_sq = diff_x * diff_x + diff_y * diff_y;

            // Το βάρος A_ij = p_ij / (1 + d_ij^2)
            double A_ij = p_final[k] / (1.0 + d_ij_sq);

            // Προσθέτουμε την έλξη στις συνολικές δυνάμεις
            force_x += A_ij * diff_x;
            force_y += A_ij * diff_y;
        }

        // Αποθηκεύουμε την τελική ελκτική δύναμη για τον κόμβο i
        F_attr[2 * i] = force_x;
        F_attr[2 * i + 1] = force_y;
    }
}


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
    cell->r_cell = side * sqrt(2.0);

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

    // 0: πάνω-αριστερά, 1: πάνω-δεξιά, 2: κάτω-αριστερά, 3: κάτω-δεξιά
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

    if (count > 4096) {
        for (int q = 0; q < 4; q++) {
            if (counts[q] > 0) {
                #pragma omp task shared(cell, q_buf, counts, offsets, child_x, child_y, Y) firstprivate(q, half, leaf_capacity, depth)
                cell->children[q] = build_cell(q_buf + offsets[q], counts[q],
                                               child_x[q], child_y[q], half,
                                               Y, leaf_capacity, depth + 1);
            }
        }
        #pragma omp taskwait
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

    #pragma omp parallel for reduction(min:min_x,min_y) reduction(max:max_x,max_y)
    for (int64_t i = 0; i < n; i++) {
        double x = Y[2 * i];
        double y = Y[2 * i + 1];
        if (x < min_x) min_x = x;
        if (x > max_x) max_x = x;
        if (y < min_y) min_y = y;
        if (y > max_y) max_y = y;
    }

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

    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) {
        pts[i] = (int)i;
    }

    Cell *root = NULL;
    #pragma omp parallel
    {
        #pragma omp single
        root = build_cell(pts, (int)n, x_min, y_min, side, Y, leaf_capacity, 0);
    }

    free(pts);
    return root;
}


static void compute_centers_of_mass_rec(Cell *cell, const double *Y) {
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
                #pragma omp task shared(cell, Y) firstprivate(c)
                compute_centers_of_mass_rec(cell->children[c], Y);
            }
        }
        #pragma omp taskwait
    } else {
        for (int c = 0; c < 4; c++) {
            if (cell->children[c] != NULL) {
                compute_centers_of_mass_rec(cell->children[c], Y);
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


void compute_centers_of_mass(Cell *cell, const double *Y) {
    if (cell == NULL) {
        return;
    }
    #pragma omp parallel
    {
        #pragma omp single
        compute_centers_of_mass_rec(cell, Y);
    }
}


double compute_F_rep(int64_t n, const double *Y, double *F_rep,
                     const Cell *root_cell, double theta) {
    double Z_total = 0.0;

    #pragma omp parallel for reduction(+:Z_total) schedule(dynamic, 64)
    for (int64_t i = 0; i < n; i++) {
        double fx = 0.0, fy = 0.0, z_i = 0.0;
        compute_repulsion_for_node((int)i, Y[2 * i], Y[2 * i + 1], Y,
                                   &fx, &fy, &z_i, root_cell, theta);
        F_rep[2 * i] = fx;
        F_rep[2 * i + 1] = fy;
        Z_total += z_i;
    }

    if (Z_total > 0.0) {
        double inv_Z = 1.0 / Z_total;
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n; i++) {
            F_rep[2 * i] *= inv_Z;
            F_rep[2 * i + 1] *= inv_Z;
        }
    }

    return Z_total;
}


double compute_F_rep_direct(int64_t n, const double *Y, double *F_rep) {
    double Z_total = 0.0;

    #pragma omp parallel for reduction(+:Z_total) schedule(static)
    for (int64_t i = 0; i < n; i++) {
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
        Z_total += z_i;
    }

    if (Z_total > 0.0) {
        double inv_Z = 1.0 / Z_total;
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n; i++) {
            F_rep[2 * i] *= inv_Z;
            F_rep[2 * i + 1] *= inv_Z;
        }
    }

    return Z_total;
}


void compute_gradient(int64_t n, const double *F_attr, const double *F_rep, double *grad) {
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < 2 * n; i++) {
        grad[i] = 4.0 * (F_attr[i] - F_rep[i]);
    }
}