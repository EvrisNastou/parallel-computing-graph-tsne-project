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
    int is_leaf;              // 1 αν είναι φύλλο (δεν έχει παιδιά), 0 αν είναι εσωτερικός κόμβος
    int N_cell;               // Συνολικό πλήθος σημείων που περιέχονται στο κελί (και στα παιδιά του)

    double center_x;          // Συντεταγμένη X του κέντρου μάζας
    double center_y;          // Συντεταγμένη Y του κέντρου μάζας
    double r_cell;            // Το μήκος της διαγωνίου του κελιού

    struct Cell *children[4]; // Δείκτες στα 4 υπο-κελιά (πάνω-αριστερά, πάνω-δεξιά, κάτω-αριστερά, κάτω-δεξιά)

    // --- Τα παρακάτω έχουν νόημα ΜΟΝΟ αν το κελί είναι φύλλο (is_leaf == 1) ---
    int num_points_inside;    // Πόσα σημεία έχουν πέσει μέσα σε αυτό το συγκεκριμένο φύλλο
    int *point_indices;       // Δυναμικός πίνακας που κρατάει τα IDs (δείκτες i) των σημείων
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

/* Repulsion subset benchmark & crossover search (Direct O(n^2) vs Barnes-Hut) */
typedef struct {
    Cell  *(*build_quadtree)(int64_t n, const double *Y, int leaf_capacity);
    void   (*compute_centers_of_mass)(Cell *cell, const double *Y);
    double (*compute_F_rep)(int64_t n, const double *Y, double *F_rep,
                            const Cell *root_cell, double theta);
    double (*compute_F_rep_direct)(int64_t n, const double *Y, double *F_rep);
} RepulsionOps;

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
