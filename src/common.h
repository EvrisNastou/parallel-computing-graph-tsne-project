#ifndef COMMON_H
#define COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <float.h>

typedef struct Cell {
    int is_leaf;              // 1 for leaf node, 0 for internal node
    int N_cell;               // Total number of points contained in this cell's subtree

    double center_x;          // Center of mass X coordinate
    double center_y;          // Center of mass Y coordinate
    double r_cell;            // Cell diagonal length (used by the Barnes-Hut criterion)

    struct Cell *children[4]; // Child quadrants: 0=NW, 1=NE, 2=SW, 3=SE

    // Leaf-only fields (valid when is_leaf == 1)
    int num_points_inside;    // Number of points stored directly in this leaf
    int *point_indices;       // Dynamic array of point indices belonging to this leaf
} Cell;

/* Quadtree & Barnes-Hut common helpers */
void free_quadtree(Cell *cell);
void compute_repulsion_for_node(int i, double yi_x, double yi_y, const double *Y,
                                double *F_rep_x, double *F_rep_y, double *Z_i,
                                const Cell *root_cell, double theta);

/* Timing & error metrics */
double get_wtime(void);
double max_abs_diff(int64_t len, const double *a, const double *b);
double rel_max_error(int64_t len, const double *val, const double *ref);

/* Output & results saving helpers */
int has_ref_file(const char *graph_base);
void build_results_path(const char *graph_base, const char *subdir,
                        const char *ext, char *out_buf, size_t buf_len);
int save_results_mat(const char *out_path, int64_t n,
                     const double *beta, const double *Fattr,
                     const double *Frep, double Z);
int write_embedding_csv(const char *path, int64_t n,
                        const double *Y, const int64_t *label);

/* Function pointer table abstracting repulsion backends for unified benchmarking */
typedef struct {
    Cell  *(*build_quadtree)(int64_t n, const double *Y, int leaf_capacity);
    void   (*compute_centers_of_mass)(Cell *cell, const double *Y);
    double (*compute_F_rep)(int64_t n, const double *Y, double *F_rep,
                            const Cell *root_cell, double theta);
    double (*compute_F_rep_direct)(int64_t n, const double *Y, double *F_rep);
} RepulsionOps;

/* Timing breakdown and relative error metrics comparing Barnes-Hut against Direct O(n^2) */
typedef struct {
    int64_t n;
    int     reps;
    double  time_build;
    double  time_com;
    double  time_walk;
    double  time_bh_total;
    double  time_direct;
    double  frep_rel_err;
    double  z_rel_err;
} RepulsionBenchResult;

int benchmark_repulsion_subset(int64_t n_total, const double *Y_full,
                               int64_t subset_n, int leaf_capacity, double theta,
                               const RepulsionOps *ops, RepulsionBenchResult *out);

int run_subset_benchmark(const char *graph_base, int64_t n_total, const double *Y_full,
                         int64_t subset_n, int leaf_capacity, double theta,
                         const char *impl_label, const RepulsionOps *ops);

int run_crossover_search(const char *graph_base, int64_t n_total, const double *Y_full,
                         int leaf_capacity, double theta,
                         const char *impl_label, const RepulsionOps *ops);

#endif
