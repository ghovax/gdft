/**
 * @file gdft_quad.h
 * @brief Shared C11 float64 quadrature rules for numerical integration.
 */
#pragma once
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Default Newton root-finding tolerance for Gauss-Legendre quadrature nodes. */
#define GDFT_QUAD_GL_TOL 1e-14

/** @brief Default maximum Newton iterations for Gauss-Legendre quadrature nodes. */
#define GDFT_QUAD_GL_MAX_ITER 64

/**
 * @brief Compute @p n-point Gauss-Legendre quadrature nodes and weights on [@p a, @p b].
 *
 * Solves P_n(z) = 0 on [-1, 1] via Newton-Raphson iteration using the three-term
 * Legendre recurrence and maps the nodes and weights linearly to [@p a, @p b].
 *
 * @param n        Number of quadrature nodes (@p n >= 1).
 * @param a        Lower integration bound.
 * @param b        Upper integration bound.
 * @param tol      Absolute Newton root convergence tolerance (e.g. GDFT_QUAD_GL_TOL).
 * @param max_iter Maximum Newton iterations per root (e.g. GDFT_QUAD_GL_MAX_ITER).
 * @param x        Output array of length @p n receiving ascending quadrature nodes on [@p a, @p b].
 * @param w        Output array of length @p n receiving positive quadrature weights.
 */
static inline void gdft_quad_gl(int n, double a, double b, double tol, int max_iter,
    double *x, double *w) {
    static const double pi = 3.14159265358979323846264338327950288;
    if (n <= 0 || !x || !w)
        return;
    const int m = (n + 1) / 2;
    const double xm = 0.5 * (b + a);
    const double xl = 0.5 * (b - a);
    for (int i = 0; i < m; i++) {
        double z = cos(pi * ((double)i + 0.75) / ((double)n + 0.5));
        double pp = 0.0;
        for (int it = 0; it < max_iter; it++) {
            double p1 = 1.0;
            double p2 = 0.0;
            for (int j = 1; j <= n; j++) {
                const double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * (double)j - 1.0) * z * p2 - ((double)j - 1.0) * p3) / (double)j;
            }
            pp = (double)n * (z * p1 - p2) / (z * z - 1.0);
            const double dz = p1 / pp;
            z -= dz;
            if (fabs(dz) <= tol)
                break;
        }
        x[i] = xm - xl * z;
        x[n - 1 - i] = xm + xl * z;
        const double wi = 2.0 * xl / ((1.0 - z * z) * pp * pp);
        w[i] = wi;
        w[n - 1 - i] = wi;
    }
}

#ifdef __cplusplus
}
#endif
