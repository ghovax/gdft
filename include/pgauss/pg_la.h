#pragma once
/* The small dense linear algebra symmetry and basis analysis need; matrices are row-major. */
void pg_mm(const double *a, const double *b, double *c, int m, int k, int n); /* c = a b, (m x k)(k x n) */
void pg_eigh(int n, const double *a, double *w, double *v);   /* ascending values, eigenvectors in the columns of v */
void pg_svd(int m, int n, const double *a, double *u, double *s, double *vt); /* thin: k = min(m, n), s descending */
void pg_pinv(int m, int n, const double *a, double *out);     /* out is n x m */
int pg_rank(int m, int n, const double *a, double tol);
int pg_cholesky(int n, const double *a, double *l);           /* a = l l^T, l lower; 0 on success */
int pg_solve(int n, int nrhs, const double *a, const double *b, double *x); /* a x = b; 0 on success */
