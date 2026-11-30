#include "pthreads_sol.h"

#define CHUNK_SIZE 64          // Dynamic work-chunk size per mutex acquisition
#define QT_MIN_PARALLEL_N 4096 // Minimum cell point count for parallel quadtree splitting
#define QT_MIN_PER_THREAD 8192 // Minimum points per thread for O(n) root scans
#define QT_MAX_SPLIT_ROUNDS 4  // Maximum parallel BFS split rounds to build the task frontier

static int g_num_threads = 0;

void set_num_threads(int p) {
    if (p > 0) {
        g_num_threads = p;
    }
}

/* Resolves thread count in priority order: set_num_threads -> PTHREADS_NUM_THREADS -> NUM_THREADS -> online CPUs */
int get_num_threads(void) {
    if (g_num_threads <= 0) {
        const char *env = getenv("PTHREADS_NUM_THREADS");
        if (!env || !*env) {
            env = getenv("NUM_THREADS");
        }
        if (env && *env) {
            int val = atoi(env);
            if (val > 0) {
                g_num_threads = val;
            }
        }
        if (g_num_threads <= 0) {
            long nproc = sysconf(_SC_NPROCESSORS_ONLN);
            g_num_threads = (nproc > 0) ? (int)nproc : 1;
        }
    }
    return g_num_threads;
}

/* Launches num_threads workers (or runs inline when num_threads == 1) with per-thread args[t] or a shared_arg */
static void run_workers_impl(int num_threads, void *(*fn)(void *), void **args, void *shared_arg) {
    if (num_threads <= 0) {
        return;
    }
    if (num_threads == 1) {
        fn(args != NULL ? args[0] : shared_arg);
        return;
    }

    pthread_t *threads = (pthread_t *)malloc((size_t)num_threads * sizeof(pthread_t));
    if (!threads) {
        fprintf(stderr, "Memory allocation failed for pthread handles\n");
        exit(1);
    }
    for (int t = 0; t < num_threads; t++) {
        void *arg = (args != NULL) ? args[t] : shared_arg;
        if (pthread_create(&threads[t], NULL, fn, arg) != 0) {
            fprintf(stderr, "Error creating pthread %d\n", t);
            exit(1);
        }
    }
    for (int t = 0; t < num_threads; t++) {
        pthread_join(threads[t], NULL);
    }
    free(threads);
}

static void run_workers(int num_threads, void *(*fn)(void *), void **args) {
    run_workers_impl(num_threads, fn, args, NULL);
}

static void run_workers_shared(int num_threads, void *(*fn)(void *), void *shared_arg) {
    run_workers_impl(num_threads, fn, NULL, shared_arg);
}

/* ==================== 1. compute_p_cond ==================== */

typedef struct {
    int64_t n;
    const int64_t *row_ptr;
    const double *val;
    double *p_cond;
    double *beta;
    double u;
    int64_t next_idx;
    pthread_mutex_t lock;
} PCondCtx;

/* Dynamically pulls node chunks under mutex; solves for beta_i via bisection to match target entropy log(min(u, d_i)) */
static void *p_cond_worker(void *arg) {
    PCondCtx *ctx = (PCondCtx *)arg;
    const int64_t n = ctx->n;
    const int64_t *row_ptr = ctx->row_ptr;
    const double *val = ctx->val;
    double *p_cond = ctx->p_cond;
    double *beta = ctx->beta;
    const double u = ctx->u;
    const double tol = 1e-5;
    const int max_iter = 100;

    while (1) {
        pthread_mutex_lock(&ctx->lock);
        int64_t start_i = ctx->next_idx;
        ctx->next_idx += CHUNK_SIZE;
        pthread_mutex_unlock(&ctx->lock);
        if (start_i >= n) break;
        int64_t end_i = start_i + CHUNK_SIZE;
        if (end_i > n) end_i = n;

        for (int64_t i = start_i; i < end_i; i++) {
            int64_t start = row_ptr[i];
            int64_t end = row_ptr[i + 1];
            int64_t d_i = end - start;

            if (d_i == 0) {
                beta[i] = 0.0;
                continue;
            }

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

            // Bisection search for beta_i; divide by max_w before pow() to prevent overflow
            double beta_min = 0.0;
            double beta_max = DBL_MAX;
            double beta_cur = 1.0;

            for (int iter = 0; iter < max_iter; iter++) {
                double sum_p = 0.0;
                for (int64_t k = start; k < end; k++) {
                    p_cond[k] = pow(val[k] / max_w, beta_cur);
                    sum_p += p_cond[k];
                }

                double H = 0.0;
                for (int64_t k = start; k < end; k++) {
                    p_cond[k] /= sum_p;
                    if (p_cond[k] > 1e-12) {
                        H -= p_cond[k] * log(p_cond[k]);
                    }
                }

                if (fabs(H - target_H) < tol || iter == max_iter - 1) {
                    break;
                }

                if (H > target_H) {
                    beta_min = beta_cur;
                    if (beta_max == DBL_MAX) {
                        beta_cur *= 2.0; // Exponentially expand until an upper bracket is found
                    } else {
                        beta_cur = (beta_cur + beta_max) / 2.0;
                    }
                } else {
                    beta_max = beta_cur;
                    beta_cur = (beta_cur + beta_min) / 2.0;
                }
            }
            beta[i] = beta_cur;
        }
    }
    return NULL;
}

void compute_p_cond(int64_t n, const int64_t *row_ptr, const double *val,
                    double *p_cond, double *beta, double u) {
    if (n <= 0) return;
    int p = get_num_threads();
    if (p > n) p = (int)n;

    PCondCtx ctx = { .n = n, .row_ptr = row_ptr, .val = val, .p_cond = p_cond, .beta = beta, .u = u, .next_idx = 0 };
    pthread_mutex_init(&ctx.lock, NULL);
    run_workers_shared(p, p_cond_worker, &ctx);
    pthread_mutex_destroy(&ctx.lock);
}

/* ==================== 2. compute_symmetric_P ==================== */

typedef struct {
    int64_t n;
    const int64_t *row_ptr;
    const int64_t *col_ind;
    const double *p_cond;
    double *p_final;
    int64_t next_idx;
    pthread_mutex_t lock;
} SymPCtx;

/* Symmetrizes p_ij = (p_{j|i} + p_{i|j}) / (2n) via linear search for the reverse edge in row j */
static void *sym_p_worker(void *arg) {
    SymPCtx *ctx = (SymPCtx *)arg;
    const int64_t n = ctx->n;
    const int64_t *row_ptr = ctx->row_ptr;
    const int64_t *col_ind = ctx->col_ind;
    const double *p_cond = ctx->p_cond;
    double *p_final = ctx->p_final;
    const double inv_2n = 1.0 / (2.0 * (double)n);

    while (1) {
        pthread_mutex_lock(&ctx->lock);
        int64_t start_i = ctx->next_idx;
        ctx->next_idx += CHUNK_SIZE;
        pthread_mutex_unlock(&ctx->lock);
        if (start_i >= n) break;
        int64_t end_i = start_i + CHUNK_SIZE;
        if (end_i > n) end_i = n;

        for (int64_t i = start_i; i < end_i; i++) {
            for (int64_t k = row_ptr[i]; k < row_ptr[i + 1]; k++) {
                int64_t j = col_ind[k];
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
                    p_final[k] = p_cond[k] * inv_2n;
                }
            }
        }
    }
    return NULL;
}

void compute_symmetric_P(int64_t n, const int64_t *row_ptr, const int64_t *col_ind,
                         const double *p_cond, double *p_final) {
    if (n <= 0) return;
    int p = get_num_threads();
    if (p > n) p = (int)n;

    SymPCtx ctx = { .n = n, .row_ptr = row_ptr, .col_ind = col_ind, .p_cond = p_cond, .p_final = p_final, .next_idx = 0 };
    pthread_mutex_init(&ctx.lock, NULL);
    run_workers_shared(p, sym_p_worker, &ctx);
    pthread_mutex_destroy(&ctx.lock);
}

/* ==================== 3. compute_F_attr ==================== */

typedef struct {
    int64_t n;
    const int64_t *row_ptr;
    const int64_t *col_ind;
    const double *p_final;
    const double *Y;
    double *F_attr;
    int64_t next_idx;
    pthread_mutex_t lock;
} FAttrCtx;

/* Computes attractive forces F_attr(i) = sum_j (p_ij / (1 + d_ij^2)) * (y_i - y_j) with dynamic chunking */
static void *f_attr_worker(void *arg) {
    FAttrCtx *ctx = (FAttrCtx *)arg;
    const int64_t n = ctx->n;
    const int64_t *row_ptr = ctx->row_ptr;
    const int64_t *col_ind = ctx->col_ind;
    const double *p_final = ctx->p_final;
    const double *Y = ctx->Y;
    double *F_attr = ctx->F_attr;

    while (1) {
        pthread_mutex_lock(&ctx->lock);
        int64_t start_i = ctx->next_idx;
        ctx->next_idx += CHUNK_SIZE;
        pthread_mutex_unlock(&ctx->lock);
        if (start_i >= n) break;
        int64_t end_i = start_i + CHUNK_SIZE;
        if (end_i > n) end_i = n;

        for (int64_t i = start_i; i < end_i; i++) {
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
    return NULL;
}

void compute_F_attr(int64_t n, const int64_t *row_ptr, const int64_t *col_ind,
                    const double *p_final, const double *Y, double *F_attr) {
    if (n <= 0) return;
    int p = get_num_threads();
    if (p > n) p = (int)n;

    FAttrCtx ctx = { .n = n, .row_ptr = row_ptr, .col_ind = col_ind, .p_final = p_final, .Y = Y, .F_attr = F_attr, .next_idx = 0 };
    pthread_mutex_init(&ctx.lock, NULL);
    run_workers_shared(p, f_attr_worker, &ctx);
    pthread_mutex_destroy(&ctx.lock);
}

/* ==================== 4. Pointer-Based Quadtree Build (Scalable Parallel Tasks) ==================== */

typedef struct {
    int64_t start;
    int64_t end;
    const double *Y;
    int *pts;
    double min_x, max_x;
    double min_y, max_y;
} BBoxArg;

/* Computes local bounding box and initializes pts[i] = i in a single pass per thread */
static void *bbox_init_worker(void *arg) {
    BBoxArg *a = (BBoxArg *)arg;
    const double *Y = a->Y;
    int *pts = a->pts;
    int64_t lo = a->start;
    int64_t hi = a->end;

    double lx_min = Y[2 * lo], lx_max = Y[2 * lo];
    double ly_min = Y[2 * lo + 1], ly_max = Y[2 * lo + 1];

    for (int64_t i = lo; i < hi; i++) {
        pts[i] = (int)i;
        double x = Y[2 * i];
        double y = Y[2 * i + 1];
        if (x < lx_min) lx_min = x;
        if (x > lx_max) lx_max = x;
        if (y < ly_min) ly_min = y;
        if (y > ly_max) ly_max = y;
    }

    a->min_x = lx_min;
    a->max_x = lx_max;
    a->min_y = ly_min;
    a->max_y = ly_max;
    return NULL;
}

typedef struct {
    int64_t lo;
    int64_t hi;
    double mid_x;
    double mid_y;
    const double *Y;
    const int *src_pts;
    int *dst_pts;
    int counts[4];
    int pos[4];
} RootPartArg;

/* Pass 1 of parallel root partition: per-thread local 4-quadrant histogram */
static void *root_count_worker(void *arg) {
    RootPartArg *a = (RootPartArg *)arg;
    const double *Y = a->Y;
    const int *src = a->src_pts;
    const double mid_x = a->mid_x;
    const double mid_y = a->mid_y;
    int lc[4] = { 0, 0, 0, 0 };

    for (int64_t p = a->lo; p < a->hi; p++) {
        int idx = src[p];
        double x = Y[2 * idx];
        double y = Y[2 * idx + 1];
        int q = (x >= mid_x ? 1 : 0) + (y < mid_y ? 2 : 0);
        lc[q]++;
    }
    for (int q = 0; q < 4; q++) {
        a->counts[q] = lc[q];
    }
    return NULL;
}

/* Pass 2 of parallel root partition: lock-free scatter into each thread's disjoint pos[q] offsets */
static void *root_scatter_worker(void *arg) {
    RootPartArg *a = (RootPartArg *)arg;
    const double *Y = a->Y;
    const int *src = a->src_pts;
    int *dst = a->dst_pts;
    const double mid_x = a->mid_x;
    const double mid_y = a->mid_y;
    int lp[4] = { a->pos[0], a->pos[1], a->pos[2], a->pos[3] };

    for (int64_t p = a->lo; p < a->hi; p++) {
        int idx = src[p];
        double x = Y[2 * idx];
        double y = Y[2 * idx + 1];
        int q = (x >= mid_x ? 1 : 0) + (y < mid_y ? 2 : 0);
        dst[lp[q]++] = idx;
    }
    return NULL;
}

/* Two-pass counting-sort partition into 4 contiguous quadrant slices (0: NW, 1: NE, 2: SW, 3: SE) */
static int *partition_quadrants(const int *pts, int count, double x_min, double y_min,
                                double side, const double *Y,
                                int counts[4], int offsets[4],
                                double child_x[4], double child_y[4]) {
    double half = 0.5 * side;
    double mid_x = x_min + half;
    double mid_y = y_min + half;

    for (int q = 0; q < 4; q++) counts[q] = 0;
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

    child_x[0] = x_min; child_y[0] = mid_y;
    child_x[1] = mid_x; child_y[1] = mid_y;
    child_x[2] = x_min; child_y[2] = y_min;
    child_x[3] = mid_x; child_y[3] = y_min;

    return q_buf;
}

static Cell *build_cell_seq(const int *pts, int count, double x_min, double y_min,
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

    // Depth cap (depth >= 40) prevents infinite recursion on coincident points
    if (count <= leaf_capacity || depth >= 40) {
        cell->is_leaf = 1;
        cell->num_points_inside = count;
        cell->point_indices = (int *)malloc((size_t)count * sizeof(int));
        if (!cell->point_indices) {
            fprintf(stderr, "Memory allocation failed for leaf point_indices\n");
            exit(1);
        }
        memcpy(cell->point_indices, pts, (size_t)count * sizeof(int));
        return cell;
    }

    cell->is_leaf = 0;
    int counts[4], offsets[4];
    double child_x[4], child_y[4];
    int *q_buf = partition_quadrants(pts, count, x_min, y_min, side, Y,
                                     counts, offsets, child_x, child_y);

    double half = 0.5 * side;
    for (int q = 0; q < 4; q++) {
        if (counts[q] > 0) {
            cell->children[q] = build_cell_seq(q_buf + offsets[q], counts[q],
                                               child_x[q], child_y[q], half,
                                               Y, leaf_capacity, depth + 1);
        }
    }

    free(q_buf);
    return cell;
}

typedef struct {
    int pt_start;
    int count;
    double x_min, y_min, side;
    int leaf_capacity;
    int depth;
    Cell **out_cell;
} BuildTask;

typedef struct {
    const double *Y;
    int *buf_a; /* Active point buffer for even depths (0, 2, 4, ...) */
    int *buf_b; /* Active point buffer for odd  depths (1, 3, 5, ...) */
    const BuildTask *in_tasks;
    const int *split_indices;
    int num_splittable;
    BuildTask *out_tasks; /* 4 output slots per splittable task */
    int *out_counts;
    int next_slot;
    pthread_mutex_t lock;
} ParSplitCtx;

/*
 * Splits cells one level in parallel using ping-pong buffers (buf_a for even, buf_b for odd depths).
 * Each parent writes to its disjoint [pt_start, pt_start + count) slice and emits up to 4 child tasks at 4*slot.
 */
static void *par_split_worker(void *arg) {
    ParSplitCtx *ctx = (ParSplitCtx *)arg;
    const double *Y = ctx->Y;

    while (1) {
        pthread_mutex_lock(&ctx->lock);
        int slot = ctx->next_slot++;
        pthread_mutex_unlock(&ctx->lock);
        if (slot >= ctx->num_splittable) break;

        BuildTask parent = ctx->in_tasks[ctx->split_indices[slot]];
        const int *src = (parent.depth & 1) ? ctx->buf_b : ctx->buf_a;
        int *dst       = (parent.depth & 1) ? ctx->buf_a : ctx->buf_b;

        Cell *cell = (Cell *)calloc(1, sizeof(Cell));
        if (!cell) {
            fprintf(stderr, "Memory allocation failed for quadtree cell\n");
            exit(1);
        }
        cell->N_cell  = parent.count;
        cell->r_cell  = parent.side * sqrt(2.0);
        cell->is_leaf = 0;
        *(parent.out_cell) = cell;

        const double half  = 0.5 * parent.side;
        const double mid_x = parent.x_min + half;
        const double mid_y = parent.y_min + half;

        int counts[4] = { 0, 0, 0, 0 };
        const int pt_end = parent.pt_start + parent.count;
        for (int p = parent.pt_start; p < pt_end; p++) {
            int idx = src[p];
            double x = Y[2 * idx];
            double y = Y[2 * idx + 1];
            int q = (x >= mid_x ? 1 : 0) + (y < mid_y ? 2 : 0);
            counts[q]++;
        }

        int offsets[4];
        offsets[0] = parent.pt_start;
        offsets[1] = offsets[0] + counts[0];
        offsets[2] = offsets[1] + counts[1];
        offsets[3] = offsets[2] + counts[2];

        int pos[4] = { offsets[0], offsets[1], offsets[2], offsets[3] };
        for (int p = parent.pt_start; p < pt_end; p++) {
            int idx = src[p];
            double x = Y[2 * idx];
            double y = Y[2 * idx + 1];
            int q = (x >= mid_x ? 1 : 0) + (y < mid_y ? 2 : 0);
            dst[pos[q]++] = idx;
        }

        const double child_x[4] = { parent.x_min, mid_x, parent.x_min, mid_x };
        const double child_y[4] = { mid_y, mid_y, parent.y_min, parent.y_min };

        int cnt = 0;
        for (int sq = 0; sq < 4; sq++) {
            if (counts[sq] == 0) continue;
            BuildTask *ot = &ctx->out_tasks[4 * slot + cnt];
            ot->pt_start      = offsets[sq];
            ot->count         = counts[sq];
            ot->x_min         = child_x[sq];
            ot->y_min         = child_y[sq];
            ot->side          = half;
            ot->leaf_capacity = parent.leaf_capacity;
            ot->depth         = parent.depth + 1;
            ot->out_cell      = &cell->children[sq];
            cnt++;
        }
        ctx->out_counts[slot] = cnt;
    }
    return NULL;
}

typedef struct {
    BuildTask *tasks;
    int num_tasks;
    const double *Y;
    const int *buf_a;
    const int *buf_b;
    int next_task;
    pthread_mutex_t lock;
} BuildCtx;

static void *build_tree_worker(void *arg) {
    BuildCtx *ctx = (BuildCtx *)arg;
    while (1) {
        pthread_mutex_lock(&ctx->lock);
        int t = ctx->next_task++;
        pthread_mutex_unlock(&ctx->lock);
        if (t >= ctx->num_tasks) break;

        BuildTask *task = &ctx->tasks[t];
        const int *src = (task->depth & 1) ? ctx->buf_b : ctx->buf_a;
        *(task->out_cell) = build_cell_seq(src + task->pt_start, task->count,
                                           task->x_min, task->y_min, task->side,
                                           ctx->Y, task->leaf_capacity, task->depth);
    }
    return NULL;
}

Cell *build_quadtree(int64_t n, const double *Y, int leaf_capacity) {
    if (n <= 0) {
        return NULL;
    }

    int p = get_num_threads();
    if (p > n) p = (int)n;

    int *buf_a = (int *)malloc((size_t)n * sizeof(int));
    if (!buf_a) {
        fprintf(stderr, "Memory allocation failed for root point indices\n");
        exit(1);
    }

    /* Cap threads for O(n) root scans to avoid launch overhead on small datasets */
    int p_scan = p;
    if (p_scan > 1 && n < (int64_t)p_scan * QT_MIN_PER_THREAD) {
        p_scan = (int)(n / QT_MIN_PER_THREAD);
        if (p_scan < 1) p_scan = 1;
    }

    BBoxArg *bargs = (BBoxArg *)malloc((size_t)p_scan * sizeof(BBoxArg));
    void **bptrs = (void **)malloc((size_t)p_scan * sizeof(void *));
    for (int t = 0; t < p_scan; t++) {
        bargs[t].start = (n * t) / p_scan;
        bargs[t].end   = (n * (t + 1)) / p_scan;
        bargs[t].Y     = Y;
        bargs[t].pts   = buf_a;
        bptrs[t] = &bargs[t];
    }
    run_workers(p_scan, bbox_init_worker, bptrs);

    double min_x = bargs[0].min_x, max_x = bargs[0].max_x;
    double min_y = bargs[0].min_y, max_y = bargs[0].max_y;
    for (int t = 1; t < p_scan; t++) {
        if (bargs[t].min_x < min_x) min_x = bargs[t].min_x;
        if (bargs[t].max_x > max_x) max_x = bargs[t].max_x;
        if (bargs[t].min_y < min_y) min_y = bargs[t].min_y;
        if (bargs[t].max_y > max_y) max_y = bargs[t].max_y;
    }
    free(bargs);
    free(bptrs);

    double cx = 0.5 * (min_x + max_x);
    double cy = 0.5 * (min_y + max_y);
    double side = fmax(max_x - min_x, max_y - min_y) * 1.001 + 1e-9;
    double x_min = cx - 0.5 * side;
    double y_min = cy - 0.5 * side;

    if (p == 1 || n <= leaf_capacity || n <= QT_MIN_PARALLEL_N) {
        Cell *root = build_cell_seq(buf_a, (int)n, x_min, y_min, side, Y, leaf_capacity, 0);
        free(buf_a);
        return root;
    }

    int *buf_b = (int *)malloc((size_t)n * sizeof(int));
    if (!buf_b) {
        fprintf(stderr, "Memory allocation failed for quadtree ping-pong buffer\n");
        free(buf_a);
        exit(1);
    }

    /* Level 0: parallel 4-way root partition across p_scan threads (buf_a -> buf_b) */
    const double half  = 0.5 * side;
    const double mid_x = x_min + half;
    const double mid_y = y_min + half;

    RootPartArg *rargs = (RootPartArg *)malloc((size_t)p_scan * sizeof(RootPartArg));
    void **rptrs = (void **)malloc((size_t)p_scan * sizeof(void *));
    for (int t = 0; t < p_scan; t++) {
        rargs[t].lo      = (n * t) / p_scan;
        rargs[t].hi      = (n * (t + 1)) / p_scan;
        rargs[t].mid_x   = mid_x;
        rargs[t].mid_y   = mid_y;
        rargs[t].Y       = Y;
        rargs[t].src_pts = buf_a;
        rargs[t].dst_pts = buf_b;
        rptrs[t] = &rargs[t];
    }
    run_workers(p_scan, root_count_worker, rptrs);

    int counts0[4] = { 0, 0, 0, 0 };
    for (int q = 0; q < 4; q++) {
        int s = 0;
        for (int t = 0; t < p_scan; t++) s += rargs[t].counts[q];
        counts0[q] = s;
    }
    int offsets0[4];
    offsets0[0] = 0;
    offsets0[1] = counts0[0];
    offsets0[2] = offsets0[1] + counts0[1];
    offsets0[3] = offsets0[2] + counts0[2];

    for (int q = 0; q < 4; q++) {
        int cur = offsets0[q];
        for (int t = 0; t < p_scan; t++) {
            rargs[t].pos[q] = cur;
            cur += rargs[t].counts[q];
        }
    }

    run_workers(p_scan, root_scatter_worker, rptrs);
    free(rargs);
    free(rptrs);

    Cell *root = (Cell *)calloc(1, sizeof(Cell));
    if (!root) {
        fprintf(stderr, "Memory allocation failed for root cell\n");
        free(buf_a);
        free(buf_b);
        exit(1);
    }
    root->N_cell  = (int)n;
    root->r_cell  = side * sqrt(2.0);
    root->is_leaf = 0;

    const double child_x0[4] = { x_min, mid_x, x_min, mid_x };
    const double child_y0[4] = { mid_y, mid_y, y_min, y_min };

    int task_cap = 16;
    BuildTask *cur_tasks = (BuildTask *)malloc((size_t)task_cap * sizeof(BuildTask));
    int num_tasks = 0;
    for (int q = 0; q < 4; q++) {
        if (counts0[q] == 0) continue;
        cur_tasks[num_tasks].pt_start      = offsets0[q];
        cur_tasks[num_tasks].count         = counts0[q];
        cur_tasks[num_tasks].x_min         = child_x0[q];
        cur_tasks[num_tasks].y_min         = child_y0[q];
        cur_tasks[num_tasks].side          = half;
        cur_tasks[num_tasks].leaf_capacity = leaf_capacity;
        cur_tasks[num_tasks].depth         = 1;
        cur_tasks[num_tasks].out_cell      = &root->children[q];
        num_tasks++;
    }

    /* Iterative parallel BFS split rounds until at least 2*p independent tasks are produced */
    int target_tasks = p * 2;
    for (int round = 0; round < QT_MAX_SPLIT_ROUNDS && num_tasks < target_tasks; round++) {
        int *split_indices = (int *)malloc((size_t)num_tasks * sizeof(int));
        BuildTask *kept_tasks = (BuildTask *)malloc((size_t)num_tasks * sizeof(BuildTask));
        int num_splittable = 0;
        int num_kept = 0;

        for (int i = 0; i < num_tasks; i++) {
            if (cur_tasks[i].count > leaf_capacity &&
                cur_tasks[i].count > QT_MIN_PARALLEL_N &&
                cur_tasks[i].depth < 40) {
                split_indices[num_splittable++] = i;
            } else {
                kept_tasks[num_kept++] = cur_tasks[i];
            }
        }
        if (num_splittable == 0) {
            free(split_indices);
            free(kept_tasks);
            break;
        }

        BuildTask *split_out = (BuildTask *)malloc((size_t)(4 * num_splittable) * sizeof(BuildTask));
        int *out_counts = (int *)calloc((size_t)num_splittable, sizeof(int));

        ParSplitCtx sctx = {
            .Y = Y,
            .buf_a = buf_a,
            .buf_b = buf_b,
            .in_tasks = cur_tasks,
            .split_indices = split_indices,
            .num_splittable = num_splittable,
            .out_tasks = split_out,
            .out_counts = out_counts,
            .next_slot = 0
        };
        pthread_mutex_init(&sctx.lock, NULL);
        int nw_split = (p < num_splittable) ? p : num_splittable;
        run_workers_shared(nw_split, par_split_worker, &sctx);
        pthread_mutex_destroy(&sctx.lock);

        int new_num = num_kept;
        for (int s = 0; s < num_splittable; s++) {
            new_num += out_counts[s];
        }
        if (new_num > task_cap) {
            task_cap = new_num;
            free(cur_tasks);
            cur_tasks = (BuildTask *)malloc((size_t)task_cap * sizeof(BuildTask));
        }

        int pos = 0;
        for (int k = 0; k < num_kept; k++) {
            cur_tasks[pos++] = kept_tasks[k];
        }
        for (int s = 0; s < num_splittable; s++) {
            for (int k = 0; k < out_counts[s]; k++) {
                cur_tasks[pos++] = split_out[4 * s + k];
            }
        }
        num_tasks = pos;

        free(split_out);
        free(out_counts);
        free(split_indices);
        free(kept_tasks);
    }

    if (num_tasks > 0) {
        int nw = (p < num_tasks) ? p : num_tasks;
        BuildCtx ctx = { .tasks = cur_tasks, .num_tasks = num_tasks, .Y = Y, .buf_a = buf_a, .buf_b = buf_b, .next_task = 0 };
        pthread_mutex_init(&ctx.lock, NULL);
        run_workers_shared(nw, build_tree_worker, &ctx);
        pthread_mutex_destroy(&ctx.lock);
    }

    free(cur_tasks);
    free(buf_b);
    free(buf_a);
    return root;
}

/* ==================== 4b. Scalable Parallel Centers of Mass ==================== */

static void aggregate_children_com(Cell *cell) {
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

static void compute_centers_of_mass_seq(Cell *cell, const double *Y) {
    if (cell == NULL) return;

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

    for (int c = 0; c < 4; c++) {
        if (cell->children[c] != NULL) {
            compute_centers_of_mass_seq(cell->children[c], Y);
        }
    }
    aggregate_children_com(cell);
}

typedef struct {
    Cell **subtrees;
    int num_subtrees;
    const double *Y;
    int next_idx;
    pthread_mutex_t lock;
} ComCtx;

static void *com_worker(void *arg) {
    ComCtx *ctx = (ComCtx *)arg;
    while (1) {
        pthread_mutex_lock(&ctx->lock);
        int idx = ctx->next_idx++;
        pthread_mutex_unlock(&ctx->lock);
        if (idx >= ctx->num_subtrees) break;
        compute_centers_of_mass_seq(ctx->subtrees[idx], ctx->Y);
    }
    return NULL;
}

void compute_centers_of_mass(Cell *cell, const double *Y) {
    if (cell == NULL) return;

    int p = get_num_threads();
    if (p <= 1 || cell->is_leaf || cell->N_cell <= QT_MIN_PARALLEL_N) {
        compute_centers_of_mass_seq(cell, Y);
        return;
    }

    /* BFS expansion of top levels into a frontier of >= 2*p independent subtrees */
    const int max_levels = QT_MAX_SPLIT_ROUNDS + 1;
    const int target_tasks = p * 2;

    Cell **frontier = (Cell **)malloc(sizeof(Cell *));
    frontier[0] = cell;
    int frontier_n = 1;

    Cell **parent_levels[QT_MAX_SPLIT_ROUNDS + 1];
    int parent_counts[QT_MAX_SPLIT_ROUNDS + 1];
    int num_levels = 0;

    for (int lvl = 0; lvl < max_levels && frontier_n < target_tasks; lvl++) {
        Cell **next_frontier = (Cell **)malloc((size_t)(4 * frontier_n) * sizeof(Cell *));
        Cell **parents = (Cell **)malloc((size_t)frontier_n * sizeof(Cell *));
        int next_n = 0;
        int p_cnt = 0;

        for (int i = 0; i < frontier_n; i++) {
            Cell *cur = frontier[i];
            if (!cur->is_leaf && cur->N_cell > QT_MIN_PARALLEL_N) {
                parents[p_cnt++] = cur;
                for (int c = 0; c < 4; c++) {
                    if (cur->children[c] != NULL) {
                        next_frontier[next_n++] = cur->children[c];
                    }
                }
            } else {
                next_frontier[next_n++] = cur;
            }
        }

        if (p_cnt == 0) {
            free(next_frontier);
            free(parents);
            break;
        }

        parent_levels[num_levels] = parents;
        parent_counts[num_levels] = p_cnt;
        num_levels++;

        free(frontier);
        frontier = next_frontier;
        frontier_n = next_n;
    }

    if (frontier_n > 0) {
        int nw = (p < frontier_n) ? p : frontier_n;
        ComCtx ctx = { .subtrees = frontier, .num_subtrees = frontier_n, .Y = Y, .next_idx = 0 };
        pthread_mutex_init(&ctx.lock, NULL);
        run_workers_shared(nw, com_worker, &ctx);
        pthread_mutex_destroy(&ctx.lock);
    }

    /* Bottom-up center of mass aggregation through expanded parent levels back to the root */
    for (int lvl = num_levels - 1; lvl >= 0; lvl--) {
        for (int i = 0; i < parent_counts[lvl]; i++) {
            aggregate_children_com(parent_levels[lvl][i]);
        }
        free(parent_levels[lvl]);
    }
    free(frontier);
}

/* ==================== 5. Barnes-Hut & Direct Repulsion ==================== */

typedef struct {
    int64_t n;
    const double *Y;
    double *F_rep;
    const Cell *root_cell;
    double theta;
    int64_t next_idx;
    pthread_mutex_t lock;
} FRepShared;

typedef struct {
    FRepShared *shared;
    double local_Z;
} FRepArg;

static void *f_rep_worker(void *arg) {
    FRepArg *a = (FRepArg *)arg;
    FRepShared *s = a->shared;
    const int64_t n = s->n;
    const double *Y = s->Y;
    double *F_rep = s->F_rep;
    const Cell *root_cell = s->root_cell;
    const double theta = s->theta;
    double z_acc = 0.0;

    while (1) {
        pthread_mutex_lock(&s->lock);
        int64_t start_i = s->next_idx;
        s->next_idx += CHUNK_SIZE;
        pthread_mutex_unlock(&s->lock);
        if (start_i >= n) break;
        int64_t end_i = start_i + CHUNK_SIZE;
        if (end_i > n) end_i = n;

        for (int64_t i = start_i; i < end_i; i++) {
            double fx = 0.0, fy = 0.0, z_i = 0.0;
            compute_repulsion_for_node((int)i, Y[2 * i], Y[2 * i + 1], Y,
                                       &fx, &fy, &z_i, root_cell, theta);
            F_rep[2 * i] = fx;
            F_rep[2 * i + 1] = fy;
            z_acc += z_i;
        }
    }

    a->local_Z = z_acc;
    return NULL;
}

static void *f_rep_direct_worker(void *arg) {
    FRepArg *a = (FRepArg *)arg;
    FRepShared *s = a->shared;
    const int64_t n = s->n;
    const double *Y = s->Y;
    double *F_rep = s->F_rep;
    double z_acc = 0.0;

    while (1) {
        pthread_mutex_lock(&s->lock);
        int64_t start_i = s->next_idx;
        s->next_idx += CHUNK_SIZE;
        pthread_mutex_unlock(&s->lock);
        if (start_i >= n) break;
        int64_t end_i = start_i + CHUNK_SIZE;
        if (end_i > n) end_i = n;

        for (int64_t i = start_i; i < end_i; i++) {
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
            z_acc += z_i;
        }
    }

    a->local_Z = z_acc;
    return NULL;
}

typedef struct {
    int64_t start;
    int64_t end;
    double *F_rep;
    double inv_Z;
} NormArg;

static void *norm_worker(void *arg) {
    NormArg *a = (NormArg *)arg;
    double *F_rep = a->F_rep;
    const double inv_Z = a->inv_Z;
    for (int64_t i = a->start; i < a->end; i++) {
        F_rep[i] *= inv_Z;
    }
    return NULL;
}

static void normalize_frep(int64_t n, double *F_rep, double Z_total, int p) {
    if (Z_total <= 0.0) return;
    double inv_Z = 1.0 / Z_total;
    int64_t total = 2 * n;

    NormArg *nargs = (NormArg *)malloc((size_t)p * sizeof(NormArg));
    void **nptrs = (void **)malloc((size_t)p * sizeof(void *));
    for (int t = 0; t < p; t++) {
        nargs[t].start = (total * t) / p;
        nargs[t].end   = (total * (t + 1)) / p;
        nargs[t].F_rep = F_rep;
        nargs[t].inv_Z = inv_Z;
        nptrs[t] = &nargs[t];
    }
    run_workers(p, norm_worker, nptrs);
    free(nargs);
    free(nptrs);
}

/* Runs repulsion workers (Barnes-Hut or direct) with per-thread local_Z, reduces Z_total, and normalizes F_rep */
static double run_frep_workers(int64_t n, const double *Y, double *F_rep,
                               const Cell *root_cell, double theta,
                               void *(*worker_fn)(void *)) {
    if (n <= 0) return 0.0;
    int p = get_num_threads();
    if (p < 1) p = 1;
    if (p > n) p = (int)n;

    FRepShared shared = { .n = n, .Y = Y, .F_rep = F_rep, .root_cell = root_cell, .theta = theta, .next_idx = 0 };
    pthread_mutex_init(&shared.lock, NULL);
    FRepArg *fargs = (FRepArg *)malloc((size_t)p * sizeof(FRepArg));
    void **fptrs = (void **)malloc((size_t)p * sizeof(void *));
    for (int t = 0; t < p; t++) {
        fargs[t].shared = &shared;
        fargs[t].local_Z = 0.0;
        fptrs[t] = &fargs[t];
    }
    run_workers(p, worker_fn, fptrs);
    pthread_mutex_destroy(&shared.lock);

    double Z_total = 0.0;
    for (int t = 0; t < p; t++) {
        Z_total += fargs[t].local_Z;
    }
    free(fargs);
    free(fptrs);

    normalize_frep(n, F_rep, Z_total, p);
    return Z_total;
}

double compute_F_rep(int64_t n, const double *Y, double *F_rep,
                     const Cell *root_cell, double theta) {
    return run_frep_workers(n, Y, F_rep, root_cell, theta, f_rep_worker);
}

double compute_F_rep_direct(int64_t n, const double *Y, double *F_rep) {
    return run_frep_workers(n, Y, F_rep, NULL, 0.0, f_rep_direct_worker);
}

/* ==================== 6. compute_gradient ==================== */

typedef struct {
    int64_t start;
    int64_t end;
    const double *F_attr;
    const double *F_rep;
    double *grad;
} GradArg;

static void *grad_worker(void *arg) {
    GradArg *a = (GradArg *)arg;
    const double *F_attr = a->F_attr;
    const double *F_rep = a->F_rep;
    double *grad = a->grad;
    for (int64_t i = a->start; i < a->end; i++) {
        grad[i] = 4.0 * (F_attr[i] - F_rep[i]);
    }
    return NULL;
}

void compute_gradient(int64_t n, const double *F_attr, const double *F_rep, double *grad) {
    if (n <= 0) return;
    int64_t total = 2 * n;
    int p = get_num_threads();
    if (p > total) p = (int)total;

    GradArg *gargs = (GradArg *)malloc((size_t)p * sizeof(GradArg));
    void **gptrs = (void **)malloc((size_t)p * sizeof(void *));
    for (int t = 0; t < p; t++) {
        gargs[t].start  = (total * t) / p;
        gargs[t].end    = (total * (t + 1)) / p;
        gargs[t].F_attr = F_attr;
        gargs[t].F_rep  = F_rep;
        gargs[t].grad   = grad;
        gptrs[t] = &gargs[t];
    }
    run_workers(p, grad_worker, gptrs);
    free(gargs);
    free(gptrs);
}
