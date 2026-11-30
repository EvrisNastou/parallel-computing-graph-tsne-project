#ifndef CILK_SOL_H
#define CILK_SOL_H

#include "../common.h"

/* Serial fallback definitions when compiling without OpenCilk support */
#if defined(__cilk) || defined(__opencilk)
#include <cilk/cilk.h>
#include <cilk/cilk_api.h>
#else
#define cilk_for for
#define cilk_spawn
#define cilk_sync
static inline unsigned __cilkrts_get_nworkers(void) { return 1; }
#endif

// Parallel t-SNE routines (OpenCilk) for a graph with n nodes and nnz edges (CSR format)

void compute_p_cond(int64_t n, const int64_t *row_ptr, const double *val,
                    double *p_cond, double *beta, double u);
void compute_symmetric_P(int64_t n, const int64_t *row_ptr, const int64_t *col_ind,
                         const double *p_cond, double *p_final);
void compute_F_attr(int64_t n, const int64_t *row_ptr, const int64_t *col_ind,
                    const double *p_final, const double *Y, double *F_attr);

Cell *build_quadtree(int64_t n, const double *Y, int leaf_capacity);
void compute_centers_of_mass(Cell *cell, const double *Y);

double compute_F_rep(int64_t n, const double *Y, double *F_rep,
                     const Cell *root_cell, double theta);
double compute_F_rep_direct(int64_t n, const double *Y, double *F_rep);
void compute_gradient(int64_t n, const double *F_attr, const double *F_rep, double *grad);

#endif
