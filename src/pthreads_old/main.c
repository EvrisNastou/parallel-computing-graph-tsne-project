#include "pthreads_sol.h"
#include "../../starter/data.h"
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <graph_base_path> [leaf_capacity] [--direct] [--subset <n>] [--crossover] [-t <threads>]\n", argv[0]);
        return 1;
    }

    const char *graph_base = argv[1];
    int leaf_capacity = 16;
    int run_direct = 0;
    int64_t subset_n = 0;
    int run_crossover = 0;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--direct") == 0) {
            run_direct = 1;
        } else if (strcmp(argv[i], "--crossover") == 0) {
            run_crossover = 1;
        } else if (strcmp(argv[i], "--subset") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --subset requires a point count <n>\n");
                return 1;
            }
            subset_n = atoll(argv[++i]);
            if (subset_n < 2) {
                fprintf(stderr, "Invalid --subset value: %lld (must be >= 2)\n", (long long)subset_n);
                return 1;
            }
        } else if (strcmp(argv[i], "-t") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: -t requires a thread count\n");
                return 1;
            }
            int t = atoi(argv[++i]);
            if (t <= 0) {
                fprintf(stderr, "Invalid thread count: %d\n", t);
                return 1;
            }
            set_num_threads(t);
        } else {
            int val = atoi(argv[i]);
            if (val <= 0) {
                fprintf(stderr, "Invalid argument: %s\n", argv[i]);
                return 1;
            }
            leaf_capacity = val;
        }
    }

    /* Repulsion benchmark fast path (loads only coordinates Y0, skipping graph I/O) */
    if (subset_n > 0 || run_crossover) {
        state_t S;
        if (read_state(graph_base, &S)) {
            return 1;
        }
        init_thread_pool(get_num_threads());
        char impl_label[64];
        snprintf(impl_label, sizeof(impl_label), "Pthreads, threads = %d", get_num_threads());
        RepulsionOps ops = {
            build_quadtree,
            compute_centers_of_mass,
            compute_F_rep,
            compute_F_rep_direct
        };
        int rc = 0;
        if (subset_n > 0) {
            rc = run_subset_benchmark(graph_base, S.n, S.Y0, subset_n,
                                      leaf_capacity, S.theta, impl_label, &ops);
        }
        if (rc == 0 && run_crossover) {
            if (subset_n > 0) printf("\n");
            rc = run_crossover_search(graph_base, S.n, S.Y0,
                                      leaf_capacity, S.theta, impl_label, &ops);
        }
        destroy_thread_pool();
        free(S.Y0);
        return (rc == 0) ? 0 : 1;
    }

    graph_t W;
    state_t S;
    ref_t R = {0};
    int have_ref = has_ref_file(graph_base);

    if (read_graph(graph_base, &W) || read_state(graph_base, &S)) {
        return 1;
    }
    if (have_ref && read_ref(graph_base, &R) != 0) {
        free(R.beta);
        free(R.Fattr);
        free(R.Frep);
        R.beta = R.Fattr = R.Frep = NULL;
        have_ref = 0;
    }

    if (S.n != W.n || (have_ref && R.n != W.n)) {
        if (have_ref) {
            fprintf(stderr, "Error: size mismatch (W.n=%lld, S.n=%lld, R.n=%lld)\n",
                    (long long)W.n, (long long)S.n, (long long)R.n);
            free(R.beta);
            free(R.Fattr);
            free(R.Frep);
        } else {
            fprintf(stderr, "Error: size mismatch (W.n=%lld, S.n=%lld)\n",
                    (long long)W.n, (long long)S.n);
        }
        free_graph(&W);
        free(S.Y0);
        return 1;
    }

    int64_t n = W.n;
    int64_t nnz = W.nnz;

    double *p_cond  = (double *)malloc((size_t)nnz * sizeof(double));
    double *p_final = (double *)malloc((size_t)nnz * sizeof(double));
    double *beta    = (double *)malloc((size_t)n * sizeof(double));
    double *F_attr  = (double *)malloc((size_t)(2 * n) * sizeof(double));
    double *F_rep   = (double *)malloc((size_t)(2 * n) * sizeof(double));
    double *grad    = (double *)malloc((size_t)(2 * n) * sizeof(double));

    if (!p_cond || !p_final || !beta || !F_attr || !F_rep || !grad) {
        fprintf(stderr, "Error: memory allocation failed\n");
        return 1;
    }

    printf("Graph: %s (n = %lld, nnz = %lld, u = %g, theta = %g, leaf_capacity = %d, threads = %d)\n",
           graph_base, (long long)n, (long long)nnz, S.u, S.theta, leaf_capacity, get_num_threads());

    init_thread_pool(get_num_threads());

    // 1. Compute P (conditional probabilities + symmetrization; for symmetric graphs CSC == CSR)
    double t0 = get_wtime();
    compute_p_cond(n, W.colptr, W.val, p_cond, beta, S.u);
    double t1 = get_wtime();
    compute_symmetric_P(n, W.colptr, W.row, p_cond, p_final);
    double t2 = get_wtime();

    // 2. Compute Attraction
    compute_F_attr(n, W.colptr, W.row, p_final, S.Y0, F_attr);
    double t3 = get_wtime();

    // 3. Build Quadtree
    Cell *root = build_quadtree(n, S.Y0, leaf_capacity);
    double t4 = get_wtime();

    // 4. Compute Centers of Mass
    compute_centers_of_mass(root, S.Y0);
    double t5 = get_wtime();

    // 5. Barnes-Hut Walk
    double Z_bh = compute_F_rep(n, S.Y0, F_rep, root, S.theta);
    double t6 = get_wtime();

    // 6. Assemble Gradient
    compute_gradient(n, F_attr, F_rep, grad);
    double t7 = get_wtime();

    double time_p_cond = t1 - t0;
    double time_sym_p  = t2 - t1;
    double time_p      = t2 - t0;
    double time_attr   = t3 - t2;
    double time_build  = t4 - t3;
    double time_com    = t5 - t4;
    double time_walk   = t6 - t5;
    double time_grad   = t7 - t6;
    double time_bh_rep = time_build + time_com + time_walk;
    double time_total  = t7 - t0;

    printf("\n--- Timings (seconds) ---\n");
    printf("  P (total)       : %.6f s  (p_cond: %.6f s, sym_P: %.6f s)\n",
           time_p, time_p_cond, time_sym_p);
    printf("  Attraction      : %.6f s\n", time_attr);
    printf("  Quadtree build  : %.6f s\n", time_build);
    printf("  Centers of mass : %.6f s\n", time_com);
    printf("  Barnes-Hut walk : %.6f s\n", time_walk);
    printf("  Gradient        : %.6f s\n", time_grad);
    printf("  Total           : %.6f s\n", time_total);

    if (have_ref) {
        double beta_err  = max_abs_diff(n, beta, R.beta);
        double fattr_err = rel_max_error(2 * n, F_attr, R.Fattr);
        double frep_err  = rel_max_error(2 * n, F_rep, R.Frep);
        double z_err     = (R.Z != 0.0) ? (fabs(Z_bh - R.Z) / fabs(R.Z)) : fabs(Z_bh - R.Z);

        printf("\n--- Accuracy vs Reference ---\n");
        printf("  beta  max abs err : %.6e\n", beta_err);
        printf("  Fattr rel max err : %.6e\n", fattr_err);
        printf("  Frep  rel max err : %.6e\n", frep_err);
        printf("  Z     rel err     : %.6e  (Z = %.10g, Z_ref = %.10g)\n", z_err, Z_bh, R.Z);
    } else {
        printf("\n--- Summary (no -ref.mat present) ---\n");
        printf("  Z_bh = %.10g\n", Z_bh);
    }

    char out_path[4096];
    build_results_path(graph_base, "pthreads", ".mat", out_path, sizeof(out_path));
    if (save_results_mat(out_path, n, beta, F_attr, F_rep, Z_bh) == 0) {
        printf("\nSaved results to: %s\n", out_path);
    }

    if (run_direct) {
        double *F_rep_dir = (double *)malloc((size_t)(2 * n) * sizeof(double));
        if (!F_rep_dir) {
            fprintf(stderr, "Error: memory allocation failed for direct repulsion\n");
            destroy_thread_pool();
            free_quadtree(root);
            return 1;
        }
        double td0 = get_wtime();
        double Z_dir = compute_F_rep_direct(n, S.Y0, F_rep_dir);
        double td1 = get_wtime();
        double time_dir = td1 - td0;

        printf("\n--- Direct O(n^2) Repulsion ---\n");
        printf("  Direct time       : %.6f s\n", time_dir);
        printf("  Speedup (walk)    : %.2fx\n", time_dir / time_walk);
        printf("  Speedup (BH full) : %.2fx\n", time_dir / time_bh_rep);
        printf("  BH vs Direct Frep : %.6e\n", rel_max_error(2 * n, F_rep, F_rep_dir));
        printf("  BH vs Direct Z    : %.6e  (Z_direct = %.10g)\n",
               (Z_dir != 0.0) ? (fabs(Z_bh - Z_dir) / fabs(Z_dir)) : fabs(Z_bh - Z_dir), Z_dir);
        if (have_ref) {
            double dir_frep_err = rel_max_error(2 * n, F_rep_dir, R.Frep);
            double dir_z_err    = (R.Z != 0.0) ? (fabs(Z_dir - R.Z) / fabs(R.Z)) : fabs(Z_dir - R.Z);
            printf("  Direct vs Ref Frep: %.6e\n", dir_frep_err);
            printf("  Direct vs Ref Z   : %.6e\n", dir_z_err);
        }

        free(F_rep_dir);
    }

    destroy_thread_pool();

    free_quadtree(root);
    free(p_cond);
    free(p_final);
    free(beta);
    free(F_attr);
    free(F_rep);
    free(grad);
    free_graph(&W);
    free(S.Y0);
    if (have_ref) {
        free(R.beta);
        free(R.Fattr);
        free(R.Frep);
    }

    return 0;
}
