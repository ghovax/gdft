#include "gdft.h"
#include "gdft_arena.h"
#include "gdft_linalg.h"
#include "test.h"
#include <pthread.h>
#include <stdint.h>
#include <string.h>

/* row-major reference: c = alpha op(a) op(b) + beta c, accumulated in double */
static void ref_gemm(int ta, int tb, int64_t m, int64_t n, int64_t k, float alpha, const float *a, int64_t lda,
    const float *b, int64_t ldb, float beta, float *c, int64_t ldc) {
    for (int64_t i = 0; i < m; i++)
        for (int64_t j = 0; j < n; j++) {
            double sum = 0.0;
            for (int64_t p = 0; p < k; p++)
                sum += (double)(ta ? a[p * lda + i] : a[i * lda + p]) * (double)(tb ? b[j * ldb + p] : b[p * ldb + j]);
            const float old = beta == 0.0f ? 0.0f : beta * c[i * ldc + j];
            c[i * ldc + j] = (float)(alpha * sum) + old;
        }
}

static void noise(float *x, int64_t n, int seed) {
    for (int64_t i = 0; i < n; i++)
        x[i] = (float)sin(0.7 * (double)i + (double)seed);
}

static void test_sgemm(int64_t m, int64_t n, int64_t k) {
    const int64_t side = (m > k ? m : k) + 3, other = (n > k ? n : k) + 5, ldc = n + 2;
    const int64_t size = (side > other ? side : other) * (side > other ? side : other);
    float *a = malloc((size_t)size * sizeof(float)), *b = malloc((size_t)size * sizeof(float));
    float *got = malloc((size_t)(m * ldc) * sizeof(float)), *ref = malloc((size_t)(m * ldc) * sizeof(float));
    const float alphas[2] = { 1.0f, -0.7f }, betas[3] = { 0.0f, 1.0f, 0.5f };
    noise(a, size, 1), noise(b, size, 2);
    double worst = 0.0;
    for (int ta = 0; ta < 2; ta++)
        for (int tb = 0; tb < 2; tb++)
            for (int x = 0; x < 2; x++)
                for (int y = 0; y < 3; y++) {
                    const int64_t lda = ta ? m + 3 : k + 3, ldb = tb ? k + 5 : n + 5;
                    noise(got, m * ldc, 3), noise(ref, m * ldc, 3);
                    /* beta zero must not read c */
                    if (betas[y] == 0.0f)
                        for (int64_t i = 0; i < m; i++)
                            for (int64_t j = 0; j < n; j++)
                                got[i * ldc + j] = NAN;
                    gdft_sgemm(ta, tb, m, n, k, alphas[x], a, lda, b, ldb, betas[y], got, ldc);
                    ref_gemm(ta, tb, m, n, k, alphas[x], a, lda, b, ldb, betas[y], ref, ldc);
                    for (int64_t e = 0; e < m * ldc; e++) {
                        const double gap = fabs((double)got[e] - (double)ref[e]);
                        if (!(gap <= worst))
                            worst = gap;
                    }
                }
    ASSERT_NEAR(worst, 0.0, 1e-6 * (double)(k > 0 ? k : 1) + 1e-6);
    free(a), free(b), free(got), free(ref);
}

static void test_ssyrk(int64_t n, int64_t k) {
    float *a = malloc((size_t)(n * k + 1) * sizeof(float));
    float *got = malloc((size_t)(n * n) * sizeof(float)), *ref = malloc((size_t)(n * n) * sizeof(float));
    noise(a, n * k, 4);
    for (int upper = 0; upper < 2; upper++)
        for (int trans = 0; trans < 2; trans++) {
            const int64_t lda = trans ? n : k;
            noise(got, n * n, 5), noise(ref, n * n, 5);
            gdft_ssyrk(upper, trans, n, k, 1.0f, a, lda, 0.5f, got, n);
            ref_gemm(trans, !trans, n, n, k, 1.0f, a, lda, a, lda, 0.5f, ref, n);
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = 0; j < n; j++)
                    if (upper ? j >= i : j <= i)
                        ASSERT_NEAR(got[i * n + j], ref[i * n + j], 1e-6 * (double)k + 1e-6);
        }
    free(a), free(got), free(ref);
}

static void test_big(void) {
    const size_t bytes = (size_t)5 << 20;
    char *h0 = gdft_big_alloc(bytes), *h1 = gdft_big_alloc(bytes), *small = gdft_big_alloc(100);
    ASSERT_TRUE(h0 && h1 && small && h0 != h1);
    ASSERT_TRUE((uintptr_t)h0 % ((uintptr_t)1 << 21) == 0);
    memset(h0, 1, bytes), memset(h1, 2, bytes), memset(small, 3, 100);
    gdft_big_free(h0);
    char *again = gdft_big_alloc(bytes - 1000);
    ASSERT_TRUE(again == h0);
    char *held[12];
    for (int i = 0; i < 12; i++) {
        held[i] = gdft_big_alloc(1000);
        ASSERT_TRUE(held[i] != NULL);
        memset(held[i], i, 1000);
    }
    for (int i = 0; i < 12; i++)
        gdft_big_free(held[i]);
    gdft_big_free(again), gdft_big_free(h1), gdft_big_free(small), gdft_big_free(NULL);
}


static void test_zheev_degen(int64_t n) {
    const size_t nn = (size_t)n * (size_t)n;
    double *u0_re = calloc((size_t)n, sizeof(double));
    double *u0_im = calloc((size_t)n, sizeof(double));
    double *u1_re = calloc((size_t)n, sizeof(double));
    double *u1_im = calloc((size_t)n, sizeof(double));
    double *h_re = calloc(nn, sizeof(double));
    double *h_im = calloc(nn, sizeof(double));
    double *v_re = calloc(nn, sizeof(double));
    double *v_im = calloc(nn, sizeof(double));
    double *w = calloc((size_t)n, sizeof(double));
    ASSERT_TRUE(u0_re && u0_im && u1_re && u1_im && h_re && h_im && v_re && v_im && w);
    /* Build two orthonormal complex columns u0, u1 of a unitary U, then H = 1*u0*u0^H + 2*u1*u1^H. */
    double n0 = 0.0;
    for (int64_t i = 0; i < n; i++) {
        u0_re[i] = sin(0.37 * (double)(i + 1) + 0.11);
        u0_im[i] = cos(0.53 * (double)(i + 1) - 0.29);
        n0 += u0_re[i] * u0_re[i] + u0_im[i] * u0_im[i];
    }
    const double inv0 = 1.0 / sqrt(n0);
    for (int64_t i = 0; i < n; i++) {
        u0_re[i] *= inv0;
        u0_im[i] *= inv0;
    }
    double dr = 0.0, di = 0.0;
    for (int64_t i = 0; i < n; i++) {
        u1_re[i] = cos(0.71 * (double)(i + 1) + 0.43);
        u1_im[i] = sin(0.89 * (double)(i + 1) - 0.17);
        dr += u0_re[i] * u1_re[i] + u0_im[i] * u1_im[i];
        di += u0_re[i] * u1_im[i] - u0_im[i] * u1_re[i];
    }
    double n1 = 0.0;
    for (int64_t i = 0; i < n; i++) {
        u1_re[i] -= dr * u0_re[i] - di * u0_im[i];
        u1_im[i] -= dr * u0_im[i] + di * u0_re[i];
        n1 += u1_re[i] * u1_re[i] + u1_im[i] * u1_im[i];
    }
    const double inv1 = 1.0 / sqrt(n1);
    for (int64_t i = 0; i < n; i++) {
        u1_re[i] *= inv1;
        u1_im[i] *= inv1;
    }
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < n; j++) {
            const double p0_re = u0_re[i] * u0_re[j] + u0_im[i] * u0_im[j];
            const double p0_im = u0_im[i] * u0_re[j] - u0_re[i] * u0_im[j];
            const double p1_re = u1_re[i] * u1_re[j] + u1_im[i] * u1_im[j];
            const double p1_im = u1_im[i] * u1_re[j] - u1_re[i] * u1_im[j];
            h_re[i * n + j] = 1.0 * p0_re + 2.0 * p1_re;
            h_im[i * n + j] = 1.0 * p0_im + 2.0 * p1_im;
        }
    }
    const int rc = gdft_zheev(NULL, n, h_re, h_im, w, v_re, v_im);
    ASSERT_EQ(rc, 0);
    for (int64_t k = 0; k < n - 2; k++)
        ASSERT_NEAR(w[k], 0.0, 1e-12);
    ASSERT_NEAR(w[n - 2], 1.0, 1e-12);
    ASSERT_NEAR(w[n - 1], 2.0, 1e-12);
    double max_orth = 0.0, res_sq = 0.0;
    for (int64_t j = 0; j < n; j++) {
        for (int64_t k = 0; k < n; k++) {
            double or_re = 0.0, or_im = 0.0;
            for (int64_t p = 0; p < n; p++) {
                or_re += v_re[p * n + j] * v_re[p * n + k] + v_im[p * n + j] * v_im[p * n + k];
                or_im += v_re[p * n + j] * v_im[p * n + k] - v_im[p * n + j] * v_re[p * n + k];
            }
            const double target = (j == k) ? 1.0 : 0.0;
            const double err = hypot(or_re - target, or_im);
            if (err > max_orth)
                max_orth = err;
        }
        for (int64_t i = 0; i < n; i++) {
            double hv_re = 0.0, hv_im = 0.0;
            for (int64_t p = 0; p < n; p++) {
                hv_re += h_re[i * n + p] * v_re[p * n + j] - h_im[i * n + p] * v_im[p * n + j];
                hv_im += h_re[i * n + p] * v_im[p * n + j] + h_im[i * n + p] * v_re[p * n + j];
            }
            const double dr_e = hv_re - w[j] * v_re[i * n + j];
            const double di_e = hv_im - w[j] * v_im[i * n + j];
            res_sq += dr_e * dr_e + di_e * di_e;
        }
    }
    const double res_frob = sqrt(res_sq);
    ASSERT_TRUE(max_orth < 1e-12);
    ASSERT_TRUE(res_frob < 1e-12);
    free(u0_re), free(u0_im), free(u1_re), free(u1_im);
    free(h_re), free(h_im), free(v_re), free(v_im), free(w);
}

static void *t_arena_thr(void *arg) {
    (void)arg;
    const gdft_mark m = gdft_arena_mark();
    double *p = (double *)gdft_take(64 * sizeof(double));
    if (p)
        p[0] = 1.0;
    gdft_arena_free(m);
    return NULL;
}

int main(void) {
    const int64_t own[5] = { 0, 1, 0, 2, 1 };
    const double rows[5 * 2] = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0 };
    double out[3 * 2] = { 0 };
    gdft_grp_sum(out, 3, own, rows, 5, 2);
    ASSERT_NEAR(out[0], 6.0, 1e-6);
    ASSERT_NEAR(out[1], 8.0, 1e-6);
    ASSERT_NEAR(out[2], 12.0, 1e-6);
    ASSERT_NEAR(out[3], 14.0, 1e-6);
    ASSERT_NEAR(out[4], 7.0, 1e-6);
    ASSERT_NEAR(out[5], 8.0, 1e-6);

    const gdft_mark m = gdft_arena_mark();
    double *buf = (double *)gdft_take(16 * sizeof(double));
    ASSERT_TRUE(buf != NULL);
    buf[0] = 42.0;
    gdft_arena_free(m);

    const int64_t shapes[][3] = { { 1, 1, 1 }, { 4, 24, 8 }, { 3, 23, 7 }, { 5, 25, 9 }, { 97, 50, 31 },
        { 30, 385, 12 }, { 101, 47, 257 }, { 13, 24, 513 }, { 200, 100, 64 }, { 6, 5, 0 },
        { 512, 400, 40 } };
    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++)
        test_sgemm(shapes[s][0], shapes[s][1], shapes[s][2]);
    test_ssyrk(1, 3);
    test_ssyrk(150, 70);
    test_big();
    test_zheev_degen(32);
    test_zheev_degen(64);
    {
        pthread_t th;
        ASSERT_EQ(pthread_create(&th, NULL, t_arena_thr, NULL), 0);
        ASSERT_EQ(pthread_join(th, NULL), 0);
    }
    return _gdft_nfail ? 1 : 0;
}
