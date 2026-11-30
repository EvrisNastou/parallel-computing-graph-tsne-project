#include "open_Mp_sol.h"
#include "../../starter/data.h"
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <graph_base_path> [iterations] [leaf_capacity] [-o <output_csv>]\n", argv[0]);
        return 1;
    }

    const char *graph_base = argv[1];
    const char *output_csv = NULL;
    int num_iters = 300;
    int leaf_capacity = 16;
    int pos_arg = 0;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-o") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: -o requires an output path\n");
                return 1;
            }
            output_csv = argv[++i];
        } else {
            int val = atoi(argv[i]);
            if (val <= 0) {
                fprintf(stderr, "Invalid argument: %s\n", argv[i]);
                return 1;
            }
            if (pos_arg == 0) {
                num_iters = val;
            } else if (pos_arg == 1) {
                leaf_capacity = val;
            } else {
                fprintf(stderr, "Unexpected argument: %s\n", argv[i]);
                return 1;
            }
            pos_arg++;
        }
    }

    graph_t W;
    state_t S;

    if (read_graph(graph_base, &W) || read_state(graph_base, &S)) {
        return 1;
    }

    if (S.n != W.n) {
        fprintf(stderr, "Error: size mismatch (W.n=%lld, S.n=%lld)\n",
                (long long)W.n, (long long)S.n);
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
    double *v       = (double *)calloc((size_t)(2 * n), sizeof(double));
    double *gain    = (double *)malloc((size_t)n * sizeof(double));

    if (!p_cond || !p_final || !beta || !F_attr || !F_rep || !grad || !v || !gain) {
        fprintf(stderr, "Error: memory allocation failed\n");
        free(p_cond); free(p_final); free(beta);
        free(F_attr); free(F_rep); free(grad);
        free(v); free(gain);
        free_graph(&W); free(S.Y0);
        return 1;
    }

    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) {
        gain[i] = 1.0;
    }

    double *Y = S.Y0;

    printf("Graph: %s (n = %lld, nnz = %lld, u = %g, theta = %g, iters = %d, leaf_capacity = %d, threads = %d)\n",
           graph_base, (long long)n, (long long)nnz, S.u, S.theta, num_iters, leaf_capacity, omp_get_max_threads());

    // 1. Compute P once
    double t_start = omp_get_wtime();
    compute_p_cond(n, W.colptr, W.val, p_cond, beta, S.u);
    compute_symmetric_P(n, W.colptr, W.row, p_cond, p_final);
    double t_p_done = omp_get_wtime();

    printf("P computed in %.6f s. Starting optimization for %d iterations...\n",
           t_p_done - t_start, num_iters);

    // 2. Iterative gradient descent with momentum and per-point adaptive gain
    double Z = 0.0;
    for (int iter = 0; iter < num_iters; iter++) {
        compute_F_attr(n, W.colptr, W.row, p_final, Y, F_attr);

        Cell *root = build_quadtree(n, Y, leaf_capacity);
        compute_centers_of_mass(root, Y);
        Z = compute_F_rep(n, Y, F_rep, root, S.theta);
        free_quadtree(root);

        compute_gradient(n, F_attr, F_rep, grad);

        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n; i++) {
            double gx = grad[2 * i];
            double gy = grad[2 * i + 1];
            double vx = v[2 * i];
            double vy = v[2 * i + 1];

            /* Adaptive gain (Jacobs delta-bar-delta): increase when gradient aligns with velocity, decay otherwise */
            double dot = gx * vx + gy * vy;
            double g_val = gain[i];
            if (dot < 0.0) {
                g_val += 0.2;
            } else {
                g_val *= 0.8;
            }
            if (g_val < 0.01) {
                g_val = 0.01;
            }
            gain[i] = g_val;

            // Momentum velocity update (momentum = 0.8, learning rate = 200.0) and position step
            vx = 0.8 * vx - 200.0 * g_val * gx;
            vy = 0.8 * vy - 200.0 * g_val * gy;
            v[2 * i]     = vx;
            v[2 * i + 1] = vy;

            Y[2 * i]     += vx;
            Y[2 * i + 1] += vy;
        }

        if (iter == 0 || (iter + 1) % 50 == 0 || iter == num_iters - 1) {
            printf("  iter %4d / %d | Z = %.10g | elapsed = %.3f s\n",
                   iter + 1, num_iters, Z, omp_get_wtime() - t_p_done);
        }
    }

    double t_end = omp_get_wtime();
    double time_opt = t_end - t_p_done;
    printf("\n--- Summary ---\n");
    printf("  P time            : %.6f s\n", t_p_done - t_start);
    printf("  Optimization time : %.6f s (%.6f s/iter)\n", time_opt, time_opt / num_iters);
    printf("  Total time        : %.6f s\n", t_end - t_start);

    char mat_path[4096];
    build_results_path(graph_base, "openMP_optional", ".mat", mat_path, sizeof(mat_path));
    if (save_results_mat(mat_path, n, beta, F_attr, F_rep, Z) == 0) {
        printf("  Saved results     : %s\n", mat_path);
    }

    char default_csv[4096];
    if (!output_csv) {
        build_results_path(graph_base, "openMP_optional", "-embedding.csv", default_csv, sizeof(default_csv));
        output_csv = default_csv;
    }
    if (write_embedding_csv(output_csv, n, Y, W.label) == 0) {
        printf("  Saved embedding   : %s\n", output_csv);
    }

    free(p_cond);
    free(p_final);
    free(beta);
    free(F_attr);
    free(F_rep);
    free(grad);
    free(v);
    free(gain);
    free_graph(&W);
    free(S.Y0);

    return 0;
}
