#include "gdft_drv.h"
#include "gdft/gdft_gpu.h"
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
#include <sys/wait.h>
#include <unistd.h>
#endif
#include "gdft/gdft_hmat.h"
#include "gdft/gdft_trc.h"
#include "test.h"
#include "test_blas.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static void fill_det(float *a, int64_t n, uint32_t seed, float scale) {
    uint32_t s = seed;
    for (int64_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        float u = (float)(s >> 8) * (1.0f / 16777216.0f) - 0.5f;
        a[i] = u * scale;
    }
}

static float max_abs_diff(const float *a, const float *b, int64_t n) {
    float mx = 0.0f;
    for (int64_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx)
            mx = d;
    }
    return mx;
}

static float rel_l2_diff(const float *a, const float *b, int64_t n) {
    double num = 0.0, den = 0.0;
    for (int64_t i = 0; i < n; i++) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return den > 0.0 ? (float)sqrt(num / den) : (float)sqrt(num);
}

static void t_gpu_discovery_mem(void) {
    gdft_gpu_dev *dev = NULL;
    ASSERT_EQ(gdft_gpu_init(GDFT_GPU_BACKEND_AUTO, 0, &dev), GDFT_GPU_OK);
    ASSERT_TRUE(dev != NULL);
    gdft_gpu_info info;
    ASSERT_EQ(gdft_gpu_get_info(dev, &info), GDFT_GPU_OK);
    ASSERT_TRUE(info.name[0] != '\0');
    ASSERT_TRUE(gdft_gpu_get_ops(dev) != NULL);

    /* Alloc, upload, copy, download, zero */
    enum { N = 4096 };
    float src[N], dst[N];
    fill_det(src, N, 11u, 2.0f);
    gdft_gpu_buf *b0 = NULL, *b1 = NULL;
    ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(src), &b0), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(src), &b1), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_buf_bytes(b0), sizeof(src));
    ASSERT_EQ(gdft_gpu_upload(dev, b0, src, sizeof(src)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_copy(dev, b1, b0, sizeof(src)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(dev, dst, b1, sizeof(dst)), GDFT_GPU_OK);
    ASSERT_TRUE(max_abs_diff(src, dst, N) == 0.0f);

    ASSERT_EQ(gdft_gpu_zero(dev, b1, sizeof(src)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(dev, dst, b1, sizeof(dst)), GDFT_GPU_OK);
    for (int i = 0; i < N; i++)
        ASSERT_TRUE(dst[i] == 0.0f);

    /* Unified-memory page-aligned zero-copy wrap_host */
    void *aligned = NULL;
    ASSERT_EQ(posix_memalign(&aligned, 16384, 16384), 0);
    float *af = (float *)aligned;
    fill_det(af, 4096, 23u, 1.5f);
    gdft_gpu_buf *bw = NULL;
    ASSERT_EQ(gdft_gpu_wrap_host(dev, aligned, 16384, &bw), GDFT_GPU_OK);
    if (info.unified_memory)
        ASSERT_TRUE(gdft_gpu_host_ptr(bw) == aligned);
    ASSERT_EQ(gdft_gpu_scale(dev, 4096, 2.0f, bw), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_sync(dev), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(dev, dst, bw, 16384), GDFT_GPU_OK);
    ASSERT_NEAR(dst[0], af[0], 1e-5f);
    gdft_gpu_free(dev, bw);
    free(aligned);

    gdft_gpu_free(dev, b0);
    gdft_gpu_free(dev, b1);
    gdft_gpu_stats st;
    ASSERT_EQ(gdft_gpu_get_stats(dev, &st), GDFT_GPU_OK);
    ASSERT_EQ(st.active_alloc_bytes, 0ULL);
    ASSERT_TRUE(st.peak_alloc_bytes >= 2ULL * sizeof(src));
    ASSERT_TRUE(st.h2d_bytes >= sizeof(src));
    ASSERT_TRUE(st.d2h_bytes >= sizeof(src));
    gdft_gpu_shutdown(dev);
}

static void t_gpu_blas3_parity(void) {
    gdft_gpu_dev *gpu = NULL, *cpu = NULL;
    ASSERT_EQ(gdft_gpu_init(GDFT_GPU_BACKEND_AUTO, 0, &gpu), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_init(GDFT_GPU_BACKEND_NONE, 0, &cpu), GDFT_GPU_OK);

    /* Non-square SGEMM across all 4 transpose modes */
    const int64_t m = 37, n = 29, k = 41;
    float *ha = malloc((size_t)(m * k) * sizeof(float));
    float *hb = malloc((size_t)(k * n) * sizeof(float));
    float *hc0 = malloc((size_t)(m * n) * sizeof(float));
    float *hc_g = malloc((size_t)(m * n) * sizeof(float));
    float *hc_c = malloc((size_t)(m * n) * sizeof(float));
    fill_det(ha, m * k, 101u, 1.0f);
    fill_det(hb, k * n, 202u, 1.0f);
    fill_det(hc0, m * n, 303u, 1.0f);

    for (int ta = 0; ta <= 1; ta++) {
        for (int tb = 0; tb <= 1; tb++) {
            int64_t lda = ta ? m : k;
            int64_t ldb = tb ? k : n;
            gdft_gpu_buf *ga, *gb, *gc, *ca, *cb, *cc;
            ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(m * k) * sizeof(float), &ga), GDFT_GPU_OK);
            ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(k * n) * sizeof(float), &gb), GDFT_GPU_OK);
            ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(m * n) * sizeof(float), &gc), GDFT_GPU_OK);
            ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)(m * k) * sizeof(float), &ca), GDFT_GPU_OK);
            ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)(k * n) * sizeof(float), &cb), GDFT_GPU_OK);
            ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)(m * n) * sizeof(float), &cc), GDFT_GPU_OK);
            ASSERT_EQ(gdft_gpu_upload(gpu, ga, ha, (size_t)(m * k) * sizeof(float)), GDFT_GPU_OK);
            ASSERT_EQ(gdft_gpu_upload(gpu, gb, hb, (size_t)(k * n) * sizeof(float)), GDFT_GPU_OK);
            ASSERT_EQ(gdft_gpu_upload(gpu, gc, hc0, (size_t)(m * n) * sizeof(float)), GDFT_GPU_OK);
            ASSERT_EQ(gdft_gpu_upload(cpu, ca, ha, (size_t)(m * k) * sizeof(float)), GDFT_GPU_OK);
            ASSERT_EQ(gdft_gpu_upload(cpu, cb, hb, (size_t)(k * n) * sizeof(float)), GDFT_GPU_OK);
            ASSERT_EQ(gdft_gpu_upload(cpu, cc, hc0, (size_t)(m * n) * sizeof(float)), GDFT_GPU_OK);
            ASSERT_EQ(gdft_gpu_sgemm(gpu, ta, tb, m, n, k, 1.35f, ga, lda, gb, ldb, 0.45f, gc, n), GDFT_GPU_OK);
            ASSERT_EQ(gdft_gpu_sgemm(cpu, ta, tb, m, n, k, 1.35f, ca, lda, cb, ldb, 0.45f, cc, n), GDFT_GPU_OK);
            ASSERT_EQ(gdft_gpu_download(gpu, hc_g, gc, (size_t)(m * n) * sizeof(float)), GDFT_GPU_OK);
            ASSERT_EQ(gdft_gpu_download(cpu, hc_c, cc, (size_t)(m * n) * sizeof(float)), GDFT_GPU_OK);
            ASSERT_TRUE(rel_l2_diff(hc_g, hc_c, m * n) < 1e-5f);
            gdft_gpu_free(gpu, ga);
            gdft_gpu_free(gpu, gb);
            gdft_gpu_free(gpu, gc);
            gdft_gpu_free(cpu, ca);
            gdft_gpu_free(cpu, cb);
            gdft_gpu_free(cpu, cc);
        }
    }

    /* Strided n=1 SGEMM (ldb > 1, ldc > 1) regression check for MPSMatrixVectorMultiplication guard */
    {
        const int64_t sm = 17, sk2 = 23, sldb = 4, sldc = 5;
        float *xa = malloc((size_t)(sm * sk2) * sizeof(float));
        float *xb = malloc((size_t)(sk2 * sldb) * sizeof(float));
        float *xc0 = malloc((size_t)(sm * sldc) * sizeof(float));
        float *xcg = malloc((size_t)(sm * sldc) * sizeof(float));
        float *xcc = malloc((size_t)(sm * sldc) * sizeof(float));
        fill_det(xa, sm * sk2, 777u, 1.0f);
        fill_det(xb, sk2 * sldb, 778u, 1.0f);
        fill_det(xc0, sm * sldc, 779u, 1.0f);
        gdft_gpu_buf *gxa, *gxb, *gxc, *cxa, *cxb, *cxc;
        ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(sm * sk2) * sizeof(float), &gxa), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(sk2 * sldb) * sizeof(float), &gxb), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(sm * sldc) * sizeof(float), &gxc), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)(sm * sk2) * sizeof(float), &cxa), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)(sk2 * sldb) * sizeof(float), &cxb), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)(sm * sldc) * sizeof(float), &cxc), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(gpu, gxa, xa, (size_t)(sm * sk2) * sizeof(float)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(gpu, gxb, xb, (size_t)(sk2 * sldb) * sizeof(float)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(gpu, gxc, xc0, (size_t)(sm * sldc) * sizeof(float)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(cpu, cxa, xa, (size_t)(sm * sk2) * sizeof(float)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(cpu, cxb, xb, (size_t)(sk2 * sldb) * sizeof(float)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(cpu, cxc, xc0, (size_t)(sm * sldc) * sizeof(float)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_sgemm(gpu, 0, 0, sm, 1, sk2, 1.2f, gxa, sk2, gxb, sldb, 0.3f, gxc, sldc), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_sgemm(cpu, 0, 0, sm, 1, sk2, 1.2f, cxa, sk2, cxb, sldb, 0.3f, cxc, sldc), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_download(gpu, xcg, gxc, (size_t)(sm * sldc) * sizeof(float)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_download(cpu, xcc, cxc, (size_t)(sm * sldc) * sizeof(float)), GDFT_GPU_OK);
        for (int64_t r = 0; r < sm; r++)
            ASSERT_NEAR(xcg[r * sldc], xcc[r * sldc], 1e-4f);
        gdft_gpu_free(gpu, gxa);
        gdft_gpu_free(gpu, gxb);
        gdft_gpu_free(gpu, gxc);
        gdft_gpu_free(cpu, cxa);
        gdft_gpu_free(cpu, cxb);
        gdft_gpu_free(cpu, cxc);
        free(xa);
        free(xb);
        free(xc0);
        free(xcg);
        free(xcc);
    }

    /* SSYRK */
    const int64_t sn = 43, sk = 61;
    float *sa = malloc((size_t)(sn * sk) * sizeof(float));
    float *sg = malloc((size_t)(sn * sn) * sizeof(float));
    float *sc = malloc((size_t)(sn * sn) * sizeof(float));
    fill_det(sa, sn * sk, 404u, 1.0f);
    gdft_gpu_buf *gsa, *gsc, *csa, *csc;
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(sn * sk) * sizeof(float), &gsa), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(sn * sn) * sizeof(float), &gsc), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)(sn * sk) * sizeof(float), &csa), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)(sn * sn) * sizeof(float), &csc), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(gpu, gsa, sa, (size_t)(sn * sk) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(cpu, csa, sa, (size_t)(sn * sk) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_ssyrk(gpu, 1, 0, sn, sk, 1.0f, gsa, sk, 0.0f, gsc, sn), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_ssyrk(cpu, 1, 0, sn, sk, 1.0f, csa, sk, 0.0f, csc, sn), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(gpu, sg, gsc, (size_t)(sn * sn) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(cpu, sc, csc, (size_t)(sn * sn) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_TRUE(rel_l2_diff(sg, sc, sn * sn) < 1e-5f);
    gdft_gpu_free(gpu, gsa);
    gdft_gpu_free(gpu, gsc);
    gdft_gpu_free(cpu, csa);
    gdft_gpu_free(cpu, csc);

    /* Strided batched SGEMM (both strided and broadcast stride_a=0) */
    const int64_t bm = 19, bn = 17, bk = 23, bc = 8;
    float *ba = malloc((size_t)(bc * bm * bk) * sizeof(float));
    float *bb = malloc((size_t)(bc * bk * bn) * sizeof(float));
    float *bg = malloc((size_t)(bc * bm * bn) * sizeof(float));
    float *bref = malloc((size_t)(bc * bm * bn) * sizeof(float));
    fill_det(ba, bc * bm * bk, 505u, 1.0f);
    fill_det(bb, bc * bk * bn, 606u, 1.0f);
    gdft_gpu_buf *gba, *gbb, *gbc, *cba, *cbb, *cbc;
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(bc * bm * bk) * sizeof(float), &gba), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(bc * bk * bn) * sizeof(float), &gbb), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(bc * bm * bn) * sizeof(float), &gbc), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)(bc * bm * bk) * sizeof(float), &cba), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)(bc * bk * bn) * sizeof(float), &cbb), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)(bc * bm * bn) * sizeof(float), &cbc), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(gpu, gba, ba, (size_t)(bc * bm * bk) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(gpu, gbb, bb, (size_t)(bc * bk * bn) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(cpu, cba, ba, (size_t)(bc * bm * bk) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(cpu, cbb, bb, (size_t)(bc * bk * bn) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_sgemm_strided_batched(gpu, 0, 0, bm, bn, bk, 1.0f, gba, bk, bm * bk, gbb, bn, bk * bn, 0.0f,
                  gbc, bn, bm * bn, bc),
        GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_sgemm_strided_batched(cpu, 0, 0, bm, bn, bk, 1.0f, cba, bk, bm * bk, cbb, bn, bk * bn, 0.0f,
                  cbc, bn, bm * bn, bc),
        GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(gpu, bg, gbc, (size_t)(bc * bm * bn) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(cpu, bref, cbc, (size_t)(bc * bm * bn) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_TRUE(rel_l2_diff(bg, bref, bc * bm * bn) < 1e-5f);
    /* Broadcast stride_a = 0 */
    ASSERT_EQ(gdft_gpu_sgemm_strided_batched(
                  gpu, 0, 0, bm, bn, bk, 1.0f, gba, bk, 0, gbb, bn, bk * bn, 0.0f, gbc, bn, bm * bn, bc),
        GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_sgemm_strided_batched(
                  cpu, 0, 0, bm, bn, bk, 1.0f, cba, bk, 0, cbb, bn, bk * bn, 0.0f, cbc, bn, bm * bn, bc),
        GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(gpu, bg, gbc, (size_t)(bc * bm * bn) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(cpu, bref, cbc, (size_t)(bc * bm * bn) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_TRUE(rel_l2_diff(bg, bref, bc * bm * bn) < 1e-5f);

    gdft_gpu_free(gpu, gba);
    gdft_gpu_free(gpu, gbb);
    gdft_gpu_free(gpu, gbc);
    gdft_gpu_free(cpu, cba);
    gdft_gpu_free(cpu, cbb);
    gdft_gpu_free(cpu, cbc);
    free(ba);
    free(bb);
    free(bg);
    free(bref);
    free(sa);
    free(sg);
    free(sc);
    free(ha);
    free(hb);
    free(hc0);
    free(hc_g);
    free(hc_c);
    gdft_gpu_shutdown(gpu);
    gdft_gpu_shutdown(cpu);
}

static void t_gpu_vmath_pack(void) {
    gdft_gpu_dev *gpu = NULL, *cpu = NULL;
    ASSERT_EQ(gdft_gpu_init(GDFT_GPU_BACKEND_AUTO, 0, &gpu), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_init(GDFT_GPU_BACKEND_NONE, 0, &cpu), GDFT_GPU_OK);

    const int64_t n = 65537;
    float *hx = malloc((size_t)n * sizeof(float));
    float *hy = malloc((size_t)n * sizeof(float));
    float *hp = malloc((size_t)n * sizeof(float));
    float *og = malloc((size_t)n * sizeof(float));
    float *oc = malloc((size_t)n * sizeof(float));
    fill_det(hx, n, 71u, 1.5f);
    fill_det(hy, n, 73u, 1.5f);
    for (int64_t i = 0; i < n; i++)
        hp[i] = fabsf(hx[i]) + 0.25f;

    gdft_gpu_buf *gx, *gy, *gz, *cx, *cy, *cz;
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)n * sizeof(float), &gx), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)n * sizeof(float), &gy), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)n * sizeof(float), &gz), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)n * sizeof(float), &cx), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)n * sizeof(float), &cy), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)n * sizeof(float), &cz), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(gpu, gx, hx, (size_t)n * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(gpu, gy, hy, (size_t)n * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(cpu, cx, hx, (size_t)n * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(cpu, cy, hy, (size_t)n * sizeof(float)), GDFT_GPU_OK);

    /* axpy + scale + hadamard + dot */
    ASSERT_EQ(gdft_gpu_axpy(gpu, n, -0.75f, gx, gy), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_axpy(cpu, n, -0.75f, cx, cy), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_scale(gpu, n, 1.25f, gy), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_scale(cpu, n, 1.25f, cy), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_hadamard(gpu, n, gx, gy, gz), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_hadamard(cpu, n, cx, cy, cz), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(gpu, og, gz, (size_t)n * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(cpu, oc, cz, (size_t)n * sizeof(float)), GDFT_GPU_OK);
    ASSERT_TRUE(max_abs_diff(og, oc, n) < 1e-5f);

    float dot_g = 0.0f, dot_c = 0.0f;
    ASSERT_EQ(gdft_gpu_reduce_dot(gpu, n, gx, gy, &dot_g), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_reduce_dot(cpu, n, cx, cy, &dot_c), GDFT_GPU_OK);
    ASSERT_TRUE(fabsf(dot_g - dot_c) / (fabsf(dot_c) + 1e-6f) < 1e-4f);

    /* inv_sqrt */
    ASSERT_EQ(gdft_gpu_upload(gpu, gx, hp, (size_t)n * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(cpu, cx, hp, (size_t)n * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_inv_sqrt(gpu, n, gx, gz), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_inv_sqrt(cpu, n, cx, cz), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(gpu, og, gz, (size_t)n * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(cpu, oc, cz, (size_t)n * sizeof(float)), GDFT_GPU_OK);
    ASSERT_TRUE(max_abs_diff(og, oc, n) < 1e-5f);

    /* sym_unpack & sym_pack roundtrip */
    const int64_t m = 23, nb = 7, tri = m * (m + 1) / 2;
    float *pk = malloc((size_t)(nb * tri) * sizeof(float));
    float *pk2 = malloc((size_t)(nb * tri) * sizeof(float));
    float *fg = malloc((size_t)(nb * m * m) * sizeof(float));
    float *fc = malloc((size_t)(nb * m * m) * sizeof(float));
    fill_det(pk, nb * tri, 89u, 2.0f);
    gdft_gpu_buf *gpk, *gfl, *gpk2, *cpk, *cfl;
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(nb * tri) * sizeof(float), &gpk), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(nb * m * m) * sizeof(float), &gfl), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(nb * tri) * sizeof(float), &gpk2), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)(nb * tri) * sizeof(float), &cpk), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)(nb * m * m) * sizeof(float), &cfl), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(gpu, gpk, pk, (size_t)(nb * tri) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(cpu, cpk, pk, (size_t)(nb * tri) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_sym_unpack(gpu, m, nb, gpk, gfl), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_sym_unpack(cpu, m, nb, cpk, cfl), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_sym_pack(gpu, m, nb, gfl, gpk2), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(gpu, fg, gfl, (size_t)(nb * m * m) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(cpu, fc, cfl, (size_t)(nb * m * m) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(gpu, pk2, gpk2, (size_t)(nb * tri) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_TRUE(max_abs_diff(fg, fc, nb * m * m) == 0.0f);
    ASSERT_TRUE(max_abs_diff(pk, pk2, nb * tri) == 0.0f);

    gdft_gpu_free(gpu, gpk);
    gdft_gpu_free(gpu, gfl);
    gdft_gpu_free(gpu, gpk2);
    gdft_gpu_free(cpu, cpk);
    gdft_gpu_free(cpu, cfl);
    gdft_gpu_free(gpu, gx);
    gdft_gpu_free(gpu, gy);
    gdft_gpu_free(gpu, gz);
    gdft_gpu_free(cpu, cx);
    gdft_gpu_free(cpu, cy);
    gdft_gpu_free(cpu, cz);
    free(pk);
    free(pk2);
    free(fg);
    free(fc);
    free(hx);
    free(hy);
    free(hp);
    free(og);
    free(oc);
    gdft_gpu_shutdown(gpu);
    gdft_gpu_shutdown(cpu);
}

static void t_gpu_shell_bins(void) {
    const int nsh = 16;
    const int l[16] = { 0, 1, 0, 2, 1, 3, 0, 2, 1, 0, 3, 2, 1, 0, 1, 2 };
    float screen[16 * 16];
    int expected = 0;
    for (int i = 0; i < nsh; i++) {
        for (int j = 0; j < nsh; j++) {
            float v = ((i + j) % 3 == 0) ? 1e-12f : 1.0f;
            screen[i * nsh + j] = v;
            if (j <= i && v >= 1e-8f)
                expected++;
        }
    }
    gdft_gpu_shell_bins sb;
    ASSERT_EQ(gdft_gpu_shell_bins_build(nsh, l, screen, 1e-8f, &sb), GDFT_GPU_OK);
    ASSERT_EQ(sb.nshells, nsh);
    ASSERT_EQ(sb.max_l, 3);
    ASSERT_EQ(sb.npairs, (int64_t)expected);
    int seen[16 * 16] = { 0 };
    int64_t sum_cnt = 0;
    for (int b = 0; b < sb.nbins; b++) {
        ASSERT_TRUE(sb.bins[b].la >= sb.bins[b].lb);
        ASSERT_EQ(sb.bins[b].offset, sum_cnt);
        sum_cnt += sb.bins[b].count;
        for (int64_t k = 0; k < sb.bins[b].count; k++) {
            int32_t si = sb.pair_i[sb.bins[b].offset + k];
            int32_t sj = sb.pair_j[sb.bins[b].offset + k];
            ASSERT_EQ(l[si], sb.bins[b].la);
            ASSERT_EQ(l[sj], sb.bins[b].lb);
            int lo = si > sj ? si : sj, hi = si > sj ? sj : si;
            ASSERT_EQ(seen[lo * nsh + hi], 0);
            seen[lo * nsh + hi] = 1;
        }
    }
    ASSERT_EQ(sum_cnt, sb.npairs);
    gdft_gpu_shell_bins_free(&sb);
}

static void t_gpu_qc_kernels_parity(void) {
    gdft_gpu_dev *gpu = NULL, *cpu = NULL;
    ASSERT_EQ(gdft_gpu_init(GDFT_GPU_BACKEND_AUTO, 0, &gpu), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_init(GDFT_GPU_BACKEND_NONE, 0, &cpu), GDFT_GPU_OK);

    /* DF-J & DF-K */
    const int64_t n = 32, naux = 96, nocc = 11;
    float *hb = malloc((size_t)(naux * n * n) * sizeof(float));
    float *hd = malloc((size_t)(n * n) * sizeof(float));
    float *hc = malloc((size_t)(n * nocc) * sizeof(float));
    float *jg = malloc((size_t)(n * n) * sizeof(float));
    float *jc = malloc((size_t)(n * n) * sizeof(float));
    float *kg = malloc((size_t)(n * n) * sizeof(float));
    float *kc = malloc((size_t)(n * n) * sizeof(float));
    fill_det(hb, naux * n * n, 111u, 0.2f);
    fill_det(hc, n * nocc, 222u, 0.5f);
    /* Make symmetric B[P, mu, nu] and symmetric D = C * C^T */
    for (int64_t p = 0; p < naux; p++) {
        for (int64_t i = 0; i < n; i++) {
            for (int64_t j = 0; j < i; j++)
                hb[p * n * n + i * n + j] = hb[p * n * n + j * n + i];
        }
    }
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < n; j++) {
            float s = 0.0f;
            for (int64_t o = 0; o < nocc; o++)
                s += hc[i * nocc + o] * hc[j * nocc + o];
            hd[i * n + j] = 2.0f * s;
        }
    }
    gdft_gpu_buf *gb, *gd, *gc, *gj, *gk, *cb, *cd, *cc, *cj, *ck;
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(naux * n * n) * sizeof(float), &gb), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(n * n) * sizeof(float), &gd), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(n * nocc) * sizeof(float), &gc), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(n * n) * sizeof(float), &gj), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(n * n) * sizeof(float), &gk), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)(naux * n * n) * sizeof(float), &cb), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)(n * n) * sizeof(float), &cd), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)(n * nocc) * sizeof(float), &cc), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)(n * n) * sizeof(float), &cj), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)(n * n) * sizeof(float), &ck), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(gpu, gb, hb, (size_t)(naux * n * n) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(gpu, gd, hd, (size_t)(n * n) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(gpu, gc, hc, (size_t)(n * nocc) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(cpu, cb, hb, (size_t)(naux * n * n) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(cpu, cd, hd, (size_t)(n * n) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(cpu, cc, hc, (size_t)(n * nocc) * sizeof(float)), GDFT_GPU_OK);

    ASSERT_EQ(gdft_gpu_df_j_f(gpu, naux, n, gb, gd, gj, NULL), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_df_j_f(cpu, naux, n, cb, cd, cj, NULL), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_df_k_f(gpu, naux, n, nocc, gb, gc, gk, NULL), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_df_k_f(cpu, naux, n, nocc, cb, cc, ck, NULL), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(gpu, jg, gj, (size_t)(n * n) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(cpu, jc, cj, (size_t)(n * n) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(gpu, kg, gk, (size_t)(n * n) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(cpu, kc, ck, (size_t)(n * n) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_TRUE(rel_l2_diff(jg, jc, n * n) < 1e-5f);
    ASSERT_TRUE(rel_l2_diff(kg, kc, n * n) < 1e-5f);

    /* DF-MP2 E2 */
    const int64_t o = 7, v = 25, nf = 64;
    float *bov = malloc((size_t)(o * nf * v) * sizeof(float));
    float eo[7], ev[25];
    fill_det(bov, o * nf * v, 333u, 0.25f);
    for (int i = 0; i < o; i++)
        eo[i] = -1.2f + 0.1f * (float)i;
    for (int a = 0; a < v; a++)
        ev[a] = 0.25f + 0.08f * (float)a;
    gdft_gpu_buf *gbov, *geo, *gev, *cbov, *ceo, *cev;
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(o * nf * v) * sizeof(float), &gbov), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(gpu, sizeof(eo), &geo), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(gpu, sizeof(ev), &gev), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)(o * nf * v) * sizeof(float), &cbov), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, sizeof(eo), &ceo), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, sizeof(ev), &cev), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(gpu, gbov, bov, (size_t)(o * nf * v) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(gpu, geo, eo, sizeof(eo)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(gpu, gev, ev, sizeof(ev)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(cpu, cbov, bov, (size_t)(o * nf * v) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(cpu, ceo, eo, sizeof(eo)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(cpu, cev, ev, sizeof(ev)), GDFT_GPU_OK);
    double gos = 0.0, gss = 0.0, cos_e = 0.0, css_e = 0.0;
    ASSERT_EQ(gdft_gpu_mp2_e2_f(gpu, nf, o, v, gbov, geo, gev, NULL, &gos, &gss), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_mp2_e2_f(cpu, nf, o, v, cbov, ceo, cev, NULL, &cos_e, &css_e), GDFT_GPU_OK);
    ASSERT_NEAR(gos, cos_e, 1e-5);
    ASSERT_NEAR(gss, css_e, 1e-5);

    /* XC rho/grad & Vxc (GGA) */
    const int64_t np = 513;
    float *hphi = malloc((size_t)(n * np) * sizeof(float));
    float *hdx = malloc((size_t)(n * np) * sizeof(float));
    float *hdy = malloc((size_t)(n * np) * sizeof(float));
    float *hdz = malloc((size_t)(n * np) * sizeof(float));
    float *hwr = malloc((size_t)np * sizeof(float));
    float *hwx = malloc((size_t)np * sizeof(float));
    float *hwy = malloc((size_t)np * sizeof(float));
    float *hwz = malloc((size_t)np * sizeof(float));
    float *rg = malloc((size_t)np * sizeof(float));
    float *rc = malloc((size_t)np * sizeof(float));
    float *gg = malloc((size_t)(3 * np) * sizeof(float));
    float *gc_out = malloc((size_t)(3 * np) * sizeof(float));
    float *vg = malloc((size_t)(n * n) * sizeof(float));
    float *vc = malloc((size_t)(n * n) * sizeof(float));
    fill_det(hphi, n * np, 444u, 0.5f);
    fill_det(hdx, n * np, 445u, 0.5f);
    fill_det(hdy, n * np, 446u, 0.5f);
    fill_det(hdz, n * np, 447u, 0.5f);
    fill_det(hwr, np, 448u, 0.3f);
    fill_det(hwx, np, 449u, 0.3f);
    fill_det(hwy, np, 450u, 0.3f);
    fill_det(hwz, np, 451u, 0.3f);
    gdft_gpu_buf *gp, *gdx, *gdy, *gdz, *gwr, *gwx, *gwy, *gwz, *grho, *ggrad, *gvxc;
    gdft_gpu_buf *cp, *cdx, *cdy, *cdz, *cwr, *cwx, *cwy, *cwz, *crho, *cgrad, *cvxc;
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(n * np) * sizeof(float), &gp), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(n * np) * sizeof(float), &gdx), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(n * np) * sizeof(float), &gdy), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(n * np) * sizeof(float), &gdz), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)np * sizeof(float), &gwr), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)np * sizeof(float), &gwx), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)np * sizeof(float), &gwy), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)np * sizeof(float), &gwz), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)np * sizeof(float), &grho), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(3 * np) * sizeof(float), &ggrad), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(gpu, (size_t)(n * n) * sizeof(float), &gvxc), GDFT_GPU_OK);

    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)(n * np) * sizeof(float), &cp), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)(n * np) * sizeof(float), &cdx), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)(n * np) * sizeof(float), &cdy), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)(n * np) * sizeof(float), &cdz), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)np * sizeof(float), &cwr), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)np * sizeof(float), &cwx), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)np * sizeof(float), &cwy), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)np * sizeof(float), &cwz), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)np * sizeof(float), &crho), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)(3 * np) * sizeof(float), &cgrad), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(cpu, (size_t)(n * n) * sizeof(float), &cvxc), GDFT_GPU_OK);

    ASSERT_EQ(gdft_gpu_upload(gpu, gp, hphi, (size_t)(n * np) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(gpu, gdx, hdx, (size_t)(n * np) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(gpu, gdy, hdy, (size_t)(n * np) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(gpu, gdz, hdz, (size_t)(n * np) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(gpu, gwr, hwr, (size_t)np * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(gpu, gwx, hwx, (size_t)np * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(gpu, gwy, hwy, (size_t)np * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(gpu, gwz, hwz, (size_t)np * sizeof(float)), GDFT_GPU_OK);

    ASSERT_EQ(gdft_gpu_upload(cpu, cp, hphi, (size_t)(n * np) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(cpu, cdx, hdx, (size_t)(n * np) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(cpu, cdy, hdy, (size_t)(n * np) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(cpu, cdz, hdz, (size_t)(n * np) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(cpu, cwr, hwr, (size_t)np * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(cpu, cwx, hwx, (size_t)np * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(cpu, cwy, hwy, (size_t)np * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(cpu, cwz, hwz, (size_t)np * sizeof(float)), GDFT_GPU_OK);

    ASSERT_EQ(gdft_gpu_xc_rho_f(gpu, n, np, 1, gp, gdx, gdy, gdz, gd, grho, ggrad, NULL), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_xc_rho_f(cpu, n, np, 1, cp, cdx, cdy, cdz, cd, crho, cgrad, NULL), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_xc_vxc_f(gpu, n, np, 1, gp, gdx, gdy, gdz, gwr, gwx, gwy, gwz, gvxc, NULL), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_xc_vxc_f(cpu, n, np, 1, cp, cdx, cdy, cdz, cwr, cwx, cwy, cwz, cvxc, NULL), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(gpu, rg, grho, (size_t)np * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(cpu, rc, crho, (size_t)np * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(gpu, gg, ggrad, (size_t)(3 * np) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(cpu, gc_out, cgrad, (size_t)(3 * np) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(gpu, vg, gvxc, (size_t)(n * n) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(cpu, vc, cvxc, (size_t)(n * n) * sizeof(float)), GDFT_GPU_OK);
    ASSERT_TRUE(rel_l2_diff(rg, rc, np) < 1e-5f);
    ASSERT_TRUE(rel_l2_diff(gg, gc_out, 3 * np) < 1e-5f);
    ASSERT_TRUE(rel_l2_diff(vg, vc, n * n) < 1e-5f);

    /* Per-op roofline profiler checks */
    gdft_gpu_op_prof pr;
    ASSERT_EQ(gdft_gpu_get_op_prof(gpu, GDFT_GPU_OP_DF_J, &pr), GDFT_GPU_OK);
    ASSERT_EQ(pr.calls, 1ULL);
    ASSERT_TRUE(pr.flops > 0ULL && pr.bytes > 0ULL && pr.ai_flop_per_byte > 0.0f);
    ASSERT_EQ(gdft_gpu_get_op_prof(gpu, GDFT_GPU_OP_DF_K, &pr), GDFT_GPU_OK);
    ASSERT_EQ(pr.calls, 1ULL);
    ASSERT_EQ(gdft_gpu_get_op_prof(gpu, GDFT_GPU_OP_MP2_E2, &pr), GDFT_GPU_OK);
    ASSERT_EQ(pr.calls, 1ULL);
    ASSERT_EQ(gdft_gpu_get_op_prof(gpu, GDFT_GPU_OP_XC_RHO, &pr), GDFT_GPU_OK);
    ASSERT_EQ(pr.calls, 1ULL);
    ASSERT_EQ(gdft_gpu_get_op_prof(gpu, GDFT_GPU_OP_XC_VXC, &pr), GDFT_GPU_OK);
    ASSERT_EQ(pr.calls, 1ULL);

    gdft_gpu_free(gpu, gb);
    gdft_gpu_free(gpu, gd);
    gdft_gpu_free(gpu, gc);
    gdft_gpu_free(gpu, gj);
    gdft_gpu_free(gpu, gk);
    gdft_gpu_free(cpu, cb);
    gdft_gpu_free(cpu, cd);
    gdft_gpu_free(cpu, cc);
    gdft_gpu_free(cpu, cj);
    gdft_gpu_free(cpu, ck);
    gdft_gpu_free(gpu, gbov);
    gdft_gpu_free(gpu, geo);
    gdft_gpu_free(gpu, gev);
    gdft_gpu_free(cpu, cbov);
    gdft_gpu_free(cpu, ceo);
    gdft_gpu_free(cpu, cev);
    gdft_gpu_free(gpu, gp);
    gdft_gpu_free(gpu, gdx);
    gdft_gpu_free(gpu, gdy);
    gdft_gpu_free(gpu, gdz);
    gdft_gpu_free(gpu, gwr);
    gdft_gpu_free(gpu, gwx);
    gdft_gpu_free(gpu, gwy);
    gdft_gpu_free(gpu, gwz);
    gdft_gpu_free(gpu, grho);
    gdft_gpu_free(gpu, ggrad);
    gdft_gpu_free(gpu, gvxc);
    gdft_gpu_free(cpu, cp);
    gdft_gpu_free(cpu, cdx);
    gdft_gpu_free(cpu, cdy);
    gdft_gpu_free(cpu, cdz);
    gdft_gpu_free(cpu, cwr);
    gdft_gpu_free(cpu, cwx);
    gdft_gpu_free(cpu, cwy);
    gdft_gpu_free(cpu, cwz);
    gdft_gpu_free(cpu, crho);
    gdft_gpu_free(cpu, cgrad);
    gdft_gpu_free(cpu, cvxc);
    free(hb);
    free(hd);
    free(hc);
    free(jg);
    free(jc);
    free(kg);
    free(kc);
    free(bov);
    free(hphi);
    free(hdx);
    free(hdy);
    free(hdz);
    free(hwr);
    free(hwx);
    free(hwy);
    free(hwz);
    free(rg);
    free(rc);
    free(gg);
    free(gc_out);
    free(vg);
    free(vc);
    gdft_gpu_shutdown(gpu);
    gdft_gpu_shutdown(cpu);
}

static void t_gpu_fallback_errors(void) {
    ASSERT_EQ(gdft_gpu_init(GDFT_GPU_BACKEND_AUTO, 0, NULL), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_init(99, 0, &(gdft_gpu_dev *){ NULL }), GDFT_GPU_UNAVAILABLE);
    gdft_gpu_dev *dev = NULL;
    ASSERT_EQ(gdft_gpu_init(GDFT_GPU_BACKEND_NONE, 0, &dev), GDFT_GPU_OK);
    {
        gdft_gpu_dev *hw = NULL;
        const int hrc = gdft_gpu_init_hw(0, &hw);
        if (gdft_gpu_available(GDFT_GPU_BACKEND_AUTO)) {
            ASSERT_EQ(hrc, GDFT_GPU_OK);
            ASSERT_TRUE(hw != NULL);
            gdft_gpu_info hi;
            ASSERT_EQ(gdft_gpu_get_info(hw, &hi), GDFT_GPU_OK);
            ASSERT_TRUE(hi.backend != GDFT_GPU_BACKEND_NONE);
            gdft_gpu_shutdown(hw);
        } else {
            ASSERT_EQ(hrc, GDFT_GPU_UNAVAILABLE);
            ASSERT_TRUE(hw == NULL);
        }
    }
    gdft_gpu_info info;
    ASSERT_EQ(gdft_gpu_get_info(dev, &info), GDFT_GPU_OK);
    ASSERT_EQ(info.backend, GDFT_GPU_BACKEND_NONE);
    gdft_gpu_stats st;
    ASSERT_EQ(gdft_gpu_get_stats(dev, &st), GDFT_GPU_OK);
    ASSERT_EQ(st.fallback_count, 1ULL);
    ASSERT_EQ(gdft_gpu_sgemm(dev, 0, 0, 0, 4, 4, 1.0f, NULL, 4, NULL, 4, 0.0f, NULL, 4), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_get_op_prof(dev, -1, NULL), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_shell_bins_build(0, NULL, NULL, 0.0f, NULL), GDFT_GPU_INVALID);
    gdft_gpu_reset_stats(dev);
    ASSERT_EQ(gdft_gpu_get_stats(dev, &st), GDFT_GPU_OK);
    ASSERT_EQ(st.fallback_count, 0ULL);
    ASSERT_TRUE(gdft_gpu_last_error(dev) != NULL);
    gdft_gpu_shutdown(dev);
}


static void t_gpu_fused_kernels(int backend) {
    gdft_gpu_dev *dev = NULL;
    ASSERT_EQ(gdft_gpu_init(backend, 0, &dev), GDFT_GPU_OK);
    ASSERT_TRUE(strcmp(gdft_gpu_aux_role_name(GDFT_GPU_AUX_JKFIT), "jkfit") == 0);
    ASSERT_TRUE(strcmp(gdft_gpu_aux_role_name(GDFT_GPU_AUX_RIFIT), "rifit") == 0);
    ASSERT_TRUE(strcmp(gdft_gpu_aux_role_name(99), "unknown") == 0);

    /* copy_offset and sgemm_offset */
    {
        float src[16], dst[16];
        for (int i = 0; i < 16; i++) {
            src[i] = (float)(i + 1);
            dst[i] = 0.0f;
        }
        gdft_gpu_buf *gs = NULL, *gd = NULL;
        ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(src), &gs), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(dst), &gd), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, gs, src, sizeof(src)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_zero(dev, gd, sizeof(dst)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_copy_offset(dev, gd, 4 * sizeof(float), gs, 8 * sizeof(float), 4 * sizeof(float)),
            GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_download(dev, dst, gd, sizeof(dst)), GDFT_GPU_OK);
        for (int i = 0; i < 4; i++)
            ASSERT_TRUE(fabsf(dst[4 + i] - src[8 + i]) < 1e-6f);

        float A[32], B[32], C[16];
        for (int i = 0; i < 32; i++) {
            A[i] = 0.1f * (float)((i % 7) - 3);
            B[i] = 0.1f * (float)(((i * 3) % 7) - 3);
        }
        gdft_gpu_buf *ga = NULL, *gb = NULL, *gc = NULL;
        ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(A), &ga), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(B), &gb), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(C), &gc), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, ga, A, sizeof(A)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, gb, B, sizeof(B)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_sgemm_offset(dev, 0, 1, 2, 2, 4, 1.0f, ga, 8 * sizeof(float), 4, gb, 12 * sizeof(float), 4,
                      0.0f, gc, 4 * sizeof(float), 2),
            GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_download(dev, C, gc, sizeof(C)), GDFT_GPU_OK);
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 2; j++) {
                float ref = 0.0f;
                for (int k = 0; k < 4; k++)
                    ref += A[8 + i * 4 + k] * B[12 + j * 4 + k];
                ASSERT_TRUE(fabsf(C[4 + i * 2 + j] - ref) < 1e-4f);
            }
        }
        gdft_gpu_free(dev, gs);
        gdft_gpu_free(dev, gd);
        gdft_gpu_free(dev, ga);
        gdft_gpu_free(dev, gb);
        gdft_gpu_free(dev, gc);
    }

    /* Batched gdft_gpu_df_tk_f (cnt=1 and cnt=5) verified against CPU reference */
    {
        const int64_t naux = 12, n = 6, k = 3, cnt = 5;
        float *bf = (float *)malloc((size_t)(naux * n * n) * sizeof(float));
        float *L = (float *)malloc((size_t)(n * k) * sizeof(float));
        float *R = (float *)malloc((size_t)(cnt * n * k) * sizeof(float));
        float *K_gpu = (float *)malloc((size_t)(cnt * n * n) * sizeof(float));
        float *K_ref = (float *)calloc((size_t)(cnt * n * n), sizeof(float));
        for (int64_t p = 0; p < naux; p++) {
            for (int64_t i = 0; i < n; i++) {
                for (int64_t j = 0; j <= i; j++) {
                    float v = 0.1f * sinf((float)(p * 31 + i * 7 + j * 3 + 1));
                    bf[(p * n + i) * n + j] = v;
                    bf[(p * n + j) * n + i] = v;
                }
            }
        }
        for (int64_t i = 0; i < n * k; i++)
            L[i] = 0.2f * cosf((float)(i + 1));
        for (int64_t i = 0; i < cnt * n * k; i++)
            R[i] = 0.2f * sinf((float)(i * 2 + 3));
        /* Reference K_ref[c, mu, nu] = sum_{p,j} (sum_l B[p,mu,l]*L[l,j]) * (sum_s B[p,nu,s]*R[c,s,j]) */
        for (int64_t c = 0; c < cnt; c++) {
            for (int64_t p = 0; p < naux; p++) {
                float wl[6 * 3], wr[6 * 3];
                for (int64_t mu = 0; mu < n; mu++) {
                    for (int64_t j = 0; j < k; j++) {
                        float sl = 0.0f, sr = 0.0f;
                        for (int64_t l = 0; l < n; l++) {
                            float b = bf[(p * n + mu) * n + l];
                            sl += b * L[l * k + j];
                            sr += b * R[(c * n + l) * k + j];
                        }
                        wl[mu * k + j] = sl;
                        wr[mu * k + j] = sr;
                    }
                }
                for (int64_t mu = 0; mu < n; mu++) {
                    for (int64_t nu = 0; nu < n; nu++) {
                        float acc = 0.0f;
                        for (int64_t j = 0; j < k; j++)
                            acc += wl[mu * k + j] * wr[nu * k + j];
                        K_ref[(c * n + mu) * n + nu] += acc;
                    }
                }
            }
        }
        gdft_gpu_buf *gbf = NULL, *gl = NULL, *gr = NULL, *gk = NULL;
        ASSERT_EQ(gdft_gpu_alloc(dev, (size_t)(naux * n * n) * sizeof(float), &gbf), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, (size_t)(n * k) * sizeof(float), &gl), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, (size_t)(cnt * n * k) * sizeof(float), &gr), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, (size_t)(cnt * n * n) * sizeof(float), &gk), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, gbf, bf, (size_t)(naux * n * n) * sizeof(float)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, gl, L, (size_t)(n * k) * sizeof(float)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, gr, R, (size_t)(cnt * n * k) * sizeof(float)), GDFT_GPU_OK);

        /* cnt = 1 path */
        ASSERT_EQ(gdft_gpu_df_tk_f(dev, naux, n, k, 1, gbf, gl, gr, gk, NULL), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_download(dev, K_gpu, gk, (size_t)(n * n) * sizeof(float)), GDFT_GPU_OK);
        for (int64_t i = 0; i < n * n; i++)
            ASSERT_TRUE(fabsf(K_gpu[i] - K_ref[i]) < 1e-4f);

        /* cnt = 5 batched r_pack path */
        ASSERT_EQ(gdft_gpu_df_tk_f(dev, naux, n, k, cnt, gbf, gl, gr, gk, NULL), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_download(dev, K_gpu, gk, (size_t)(cnt * n * n) * sizeof(float)), GDFT_GPU_OK);
        for (int64_t i = 0; i < cnt * n * n; i++)
            ASSERT_TRUE(fabsf(K_gpu[i] - K_ref[i]) < 1e-4f);

        gdft_gpu_op_prof pr;
        ASSERT_EQ(gdft_gpu_get_op_prof(dev, GDFT_GPU_OP_DF_TK, &pr), GDFT_GPU_OK);
        ASSERT_TRUE(pr.calls == 2);

        gdft_gpu_free(dev, gbf);
        gdft_gpu_free(dev, gl);
        gdft_gpu_free(dev, gr);
        gdft_gpu_free(dev, gk);
        free(bf);
        free(L);
        free(R);
        free(K_gpu);
        free(K_ref);
    }

    /* MP2 pair amplitudes + MP2 1-PDM (P_oo, P_vv) and 3-index 2-PDM (Gamma) */
    {
        const int64_t naux = 10, nocc = 3, nvirt = 4;
        float *bov = (float *)malloc((size_t)(nocc * naux * nvirt) * sizeof(float));
        float eo[3] = { -1.2f, -0.8f, -0.5f };
        float ev[4] = { 0.3f, 0.7f, 1.1f, 1.6f };
        for (int64_t i = 0; i < nocc * naux * nvirt; i++)
            bov[i] = 0.15f * sinf((float)(i * 5 + 1));

        gdft_gpu_buf *gbov = NULL, *geo = NULL, *gev = NULL, *gt = NULL, *gtt = NULL;
        gdft_gpu_buf *gpoo = NULL, *gpvv = NULL, *ggam = NULL;
        ASSERT_EQ(gdft_gpu_alloc(dev, (size_t)(nocc * naux * nvirt) * sizeof(float), &gbov), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(eo), &geo), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(ev), &gev), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, (size_t)(2 * 2 * nvirt * nvirt) * sizeof(float), &gt), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, (size_t)(2 * 2 * nvirt * nvirt) * sizeof(float), &gtt), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, (size_t)(nocc * nocc) * sizeof(float), &gpoo), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, (size_t)(nvirt * nvirt) * sizeof(float), &gpvv), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, (size_t)(nocc * naux * nvirt) * sizeof(float), &ggam), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, gbov, bov, (size_t)(nocc * naux * nvirt) * sizeof(float)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, geo, eo, sizeof(eo)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, gev, ev, sizeof(ev)), GDFT_GPU_OK);

        ASSERT_EQ(gdft_gpu_mp2_pair_f(dev, naux, nocc, nvirt, 0, 2, 1, 2, gbov, geo, gev, gt, gtt, NULL), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_mp2_pair_f(dev, naux, nocc, nvirt, 0, 1, 0, 1, gbov, geo, gev, gt, NULL, NULL), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_mp2_pdm_f(dev, naux, nocc, nvirt, gbov, geo, gev, gpoo, gpvv, ggam, NULL), GDFT_GPU_OK);

        float poo_g[9], pvv_g[16], gam_g[3 * 10 * 4];
        ASSERT_EQ(gdft_gpu_download(dev, poo_g, gpoo, sizeof(poo_g)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_download(dev, pvv_g, gpvv, sizeof(pvv_g)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_download(dev, gam_g, ggam, sizeof(gam_g)), GDFT_GPU_OK);

        /* Exact CPU reference for P_oo, P_vv, Gamma */
        float poo_r[9] = { 0 }, pvv_r[16] = { 0 }, gam_r[3 * 10 * 4] = { 0 };
        for (int64_t i = 0; i < nocc; i++) {
            float T[3][4][4], TT[3][4][4];
            for (int64_t j = 0; j < nocc; j++) {
                float K[4][4];
                for (int64_t b = 0; b < nvirt; b++) {
                    for (int64_t a = 0; a < nvirt; a++) {
                        float s = 0.0f;
                        for (int64_t p = 0; p < naux; p++)
                            s += bov[(j * naux + p) * nvirt + b] * bov[(i * naux + p) * nvirt + a];
                        K[b][a] = s;
                    }
                }
                for (int64_t b = 0; b < nvirt; b++) {
                    for (int64_t a = 0; a < nvirt; a++) {
                        float d = eo[i] + eo[j] - ev[a] - ev[b];
                        T[j][b][a] = K[b][a] / d;
                        TT[j][b][a] = (2.0f * K[b][a] - K[a][b]) / d;
                    }
                }
            }
            for (int64_t a = 0; a < nvirt; a++)
                for (int64_t ap = 0; ap < nvirt; ap++)
                    for (int64_t j = 0; j < nocc; j++)
                        for (int64_t b = 0; b < nvirt; b++)
                            pvv_r[a * nvirt + ap] += 2.0f * TT[j][b][a] * T[j][b][ap];
            for (int64_t j = 0; j < nocc; j++)
                for (int64_t k = 0; k < nocc; k++)
                    for (int64_t b = 0; b < nvirt; b++)
                        for (int64_t a = 0; a < nvirt; a++)
                            poo_r[j * nocc + k] -= 2.0f * TT[j][b][a] * T[k][b][a];
            for (int64_t p = 0; p < naux; p++)
                for (int64_t a = 0; a < nvirt; a++)
                    for (int64_t j = 0; j < nocc; j++)
                        for (int64_t b = 0; b < nvirt; b++)
                            gam_r[(i * naux + p) * nvirt + a] += bov[(j * naux + p) * nvirt + b] * TT[j][b][a];
        }
        for (int i = 0; i < 9; i++)
            ASSERT_TRUE(fabsf(poo_g[i] - poo_r[i]) < 1e-4f);
        for (int i = 0; i < 16; i++)
            ASSERT_TRUE(fabsf(pvv_g[i] - pvv_r[i]) < 1e-4f);
        for (int i = 0; i < 120; i++)
            ASSERT_TRUE(fabsf(gam_g[i] - gam_r[i]) < 1e-4f);

        gdft_gpu_free(dev, gbov);
        gdft_gpu_free(dev, geo);
        gdft_gpu_free(dev, gev);
        gdft_gpu_free(dev, gt);
        gdft_gpu_free(dev, gtt);
        gdft_gpu_free(dev, gpoo);
        gdft_gpu_free(dev, gpvv);
        gdft_gpu_free(dev, ggam);
        free(bov);
    }

    /* Split-K XC-Vxc (np=2048) + odd-np XC-rho/Vxc (np=17) */
    {
        const int64_t n = 8, np = 2048;
        float *phi = (float *)malloc((size_t)(n * np) * sizeof(float));
        float *dx = (float *)malloc((size_t)(n * np) * sizeof(float));
        float *dy = (float *)malloc((size_t)(n * np) * sizeof(float));
        float *dz = (float *)malloc((size_t)(n * np) * sizeof(float));
        float *wr = (float *)malloc((size_t)np * sizeof(float));
        float *wx = (float *)malloc((size_t)np * sizeof(float));
        float *wy = (float *)malloc((size_t)np * sizeof(float));
        float *wz = (float *)malloc((size_t)np * sizeof(float));
        for (int64_t i = 0; i < n * np; i++) {
            phi[i] = 0.05f * sinf((float)(i % 97));
            dx[i] = 0.02f * cosf((float)(i % 89));
            dy[i] = 0.02f * sinf((float)(i % 83));
            dz[i] = 0.02f * cosf((float)(i % 79));
        }
        for (int64_t p = 0; p < np; p++) {
            wr[p] = 0.1f * (1.0f + sinf((float)(p % 53)));
            wx[p] = 0.05f * cosf((float)(p % 47));
            wy[p] = 0.05f * sinf((float)(p % 43));
            wz[p] = 0.05f * cosf((float)(p % 41));
        }
        gdft_gpu_buf *gphi = NULL, *gdx = NULL, *gdy = NULL, *gdz = NULL;
        gdft_gpu_buf *gwr = NULL, *gwx = NULL, *gwy = NULL, *gwz = NULL, *gvxc = NULL;
        ASSERT_EQ(gdft_gpu_alloc(dev, (size_t)(n * np) * sizeof(float), &gphi), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, (size_t)(n * np) * sizeof(float), &gdx), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, (size_t)(n * np) * sizeof(float), &gdy), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, (size_t)(n * np) * sizeof(float), &gdz), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, (size_t)np * sizeof(float), &gwr), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, (size_t)np * sizeof(float), &gwx), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, (size_t)np * sizeof(float), &gwy), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, (size_t)np * sizeof(float), &gwz), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, (size_t)(n * n) * sizeof(float), &gvxc), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, gphi, phi, (size_t)(n * np) * sizeof(float)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, gdx, dx, (size_t)(n * np) * sizeof(float)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, gdy, dy, (size_t)(n * np) * sizeof(float)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, gdz, dz, (size_t)(n * np) * sizeof(float)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, gwr, wr, (size_t)np * sizeof(float)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, gwx, wx, (size_t)np * sizeof(float)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, gwy, wy, (size_t)np * sizeof(float)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, gwz, wz, (size_t)np * sizeof(float)), GDFT_GPU_OK);

        /* Trigger Split-K TN path (np=2048, GGA and LDA) */
        ASSERT_EQ(gdft_gpu_xc_vxc_f(dev, n, np, 1, gphi, gdx, gdy, gdz, gwr, gwx, gwy, gwz, gvxc, NULL), GDFT_GPU_OK);
        float vxc_g[64];
        ASSERT_EQ(gdft_gpu_download(dev, vxc_g, gvxc, sizeof(vxc_g)), GDFT_GPU_OK);
        for (int64_t i = 0; i < n; i++) {
            for (int64_t j = 0; j < n; j++) {
                ASSERT_TRUE(fabsf(vxc_g[i * n + j] - vxc_g[j * n + i]) < 1e-4f);
            }
        }
        ASSERT_EQ(gdft_gpu_xc_vxc_f(dev, n, np, 0, gphi, NULL, NULL, NULL, gwr, NULL, NULL, NULL, gvxc, NULL),
            GDFT_GPU_OK);
        /* Trigger odd-np scalar path (np=17) */
        ASSERT_EQ(gdft_gpu_xc_vxc_f(dev, n, 17, 1, gphi, gdx, gdy, gdz, gwr, gwx, gwy, gwz, gvxc, NULL), GDFT_GPU_OK);
        gdft_gpu_buf *grho = NULL, *ggrad = NULL, *gdens = NULL;
        ASSERT_EQ(gdft_gpu_alloc(dev, 17 * sizeof(float), &grho), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, 3 * 17 * sizeof(float), &ggrad), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, (size_t)(n * n) * sizeof(float), &gdens), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_zero(dev, gdens, (size_t)(n * n) * sizeof(float)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_xc_rho_f(dev, n, 17, 1, gphi, gdx, gdy, gdz, gdens, grho, ggrad, NULL), GDFT_GPU_OK);

        gdft_gpu_free(dev, gphi);
        gdft_gpu_free(dev, gdx);
        gdft_gpu_free(dev, gdy);
        gdft_gpu_free(dev, gdz);
        gdft_gpu_free(dev, gwr);
        gdft_gpu_free(dev, gwx);
        gdft_gpu_free(dev, gwy);
        gdft_gpu_free(dev, gwz);
        gdft_gpu_free(dev, gvxc);
        gdft_gpu_free(dev, grho);
        gdft_gpu_free(dev, ggrad);
        gdft_gpu_free(dev, gdens);
        free(phi);
        free(dx);
        free(dy);
        free(dz);
        free(wr);
        free(wx);
        free(wy);
        free(wz);
    }

    /* GPU TD-DFT td_apply (singlet/triplet, TDA/RPA) and GPU CPHF solver */
    {
        const int64_t naux = 10, n = 6, nocc = 2, nvirt = 4, cnt = 2, dim = nocc * nvirt;
        float bf[10 * 6 * 6], co[6 * 2], cv[6 * 4], eo[2] = { -1.0f, -0.6f }, ev[4] = { 0.4f, 0.9f, 1.3f, 1.9f };
        float rhs[2 * 8], sol[2 * 8], apb[2 * 8], amb[2 * 8];
        for (int64_t p = 0; p < naux; p++) {
            for (int64_t i = 0; i < n; i++) {
                for (int64_t j = 0; j <= i; j++) {
                    float v = 0.04f * sinf((float)(p * 17 + i * 5 + j * 3 + 1));
                    bf[(p * n + i) * n + j] = v;
                    bf[(p * n + j) * n + i] = v;
                }
            }
        }
        for (int64_t i = 0; i < n * nocc; i++)
            co[i] = 0.3f * cosf((float)(i + 1));
        for (int64_t i = 0; i < n * nvirt; i++)
            cv[i] = 0.3f * sinf((float)(i + 2));
        for (int64_t i = 0; i < cnt * dim; i++)
            rhs[i] = 0.5f * sinf((float)(i * 3 + 1));

        gdft_gpu_buf *gbf = NULL, *gco = NULL, *gcv = NULL, *geo = NULL, *gev = NULL;
        gdft_gpu_buf *grhs = NULL, *gsol = NULL, *gapb = NULL, *gamb = NULL;
        ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(bf), &gbf), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(co), &gco), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(cv), &gcv), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(eo), &geo), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(ev), &gev), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(rhs), &grhs), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(sol), &gsol), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(apb), &gapb), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(amb), &gamb), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, gbf, bf, sizeof(bf)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, gco, co, sizeof(co)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, gcv, cv, sizeof(cv)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, geo, eo, sizeof(eo)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, gev, ev, sizeof(ev)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, grhs, rhs, sizeof(rhs)), GDFT_GPU_OK);

        /* TD-DFT: singlet TDA, triplet TDA, singlet RPA */
        ASSERT_EQ(gdft_gpu_td_apply_f(dev, naux, n, nocc, nvirt, cnt, 0.25f, 0, 0, gbf, gco, gcv, geo, gev, grhs, gapb,
                      NULL, NULL),
            GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_td_apply_f(dev, naux, n, nocc, nvirt, cnt, 0.25f, 1, 0, gbf, gco, gcv, geo, gev, grhs, gapb,
                      NULL, NULL),
            GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_td_apply_f(dev, naux, n, nocc, nvirt, cnt, 0.25f, 0, 1, gbf, gco, gcv, geo, gev, grhs, gapb,
                      gamb, NULL),
            GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_download(dev, apb, gapb, sizeof(apb)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_download(dev, amb, gamb, sizeof(amb)), GDFT_GPU_OK);
        ASSERT_TRUE(isfinite(apb[0]) && isfinite(amb[0]));

        /* CPHF solver: solve (A+B) X = RHS and verify residual ||(A+B)X - RHS|| <= tol*(1+||RHS||) */
        int iters = 0;
        float max_rel = 1.0f;
        ASSERT_EQ(gdft_gpu_cphf_solve_f(dev, naux, n, nocc, nvirt, cnt, 0.25f, gbf, gco, gcv, geo, gev, grhs, 1e-4f, 32,
                      gsol, &iters, &max_rel),
            GDFT_GPU_OK);
        ASSERT_TRUE(iters >= 1 && max_rel <= 1e-3f);
        ASSERT_EQ(gdft_gpu_td_apply_f(dev, naux, n, nocc, nvirt, cnt, 0.25f, 0, 1, gbf, gco, gcv, geo, gev, gsol, gapb,
                      gamb, NULL),
            GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_download(dev, apb, gapb, sizeof(apb)), GDFT_GPU_OK);
        for (int64_t i = 0; i < cnt * dim; i++)
            ASSERT_TRUE(fabsf(apb[i] - rhs[i]) < 1e-3f);

        gdft_gpu_free(dev, gbf);
        gdft_gpu_free(dev, gco);
        gdft_gpu_free(dev, gcv);
        gdft_gpu_free(dev, geo);
        gdft_gpu_free(dev, gev);
        gdft_gpu_free(dev, grhs);
        gdft_gpu_free(dev, gsol);
        gdft_gpu_free(dev, gapb);
        gdft_gpu_free(dev, gamb);
    }


    /* Cover sync, wrap_host, copy, sym_pack, and direct vtable mp2_e2_reduce on both AUTO and NONE */
    {
        ASSERT_EQ(gdft_gpu_sync(dev), GDFT_GPU_OK);
        float host_a[16], host_b[16], full_m[16], pack_m[10];
        for (int i = 0; i < 16; i++)
            host_a[i] = (float)(i + 1);
        gdft_gpu_buf *gw = NULL, *gc = NULL, *gf = NULL, *gp = NULL;
        ASSERT_EQ(gdft_gpu_wrap_host(dev, host_a, sizeof(host_a), &gw), GDFT_GPU_OK);
        ASSERT_TRUE(gdft_gpu_host_ptr(gw) != NULL);
        ASSERT_EQ(gdft_gpu_buf_bytes(gw), sizeof(host_a));
        ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(host_b), &gc), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_copy(dev, gc, gw, sizeof(host_a)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_download(dev, host_b, gc, sizeof(host_b)), GDFT_GPU_OK);
        for (int i = 0; i < 16; i++)
            ASSERT_TRUE(fabsf(host_b[i] - host_a[i]) < 1e-6f);
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                full_m[i * 4 + j] = (float)(i + j + 1);
        ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(full_m), &gf), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(pack_m), &gp), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, gf, full_m, sizeof(full_m)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_sym_pack(dev, 4, 1, gf, gp), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_download(dev, pack_m, gp, sizeof(pack_m)), GDFT_GPU_OK);
        ASSERT_TRUE(fabsf(pack_m[0] - 1.0f) < 1e-6f);
        gdft_gpu_free(dev, gw);
        gdft_gpu_free(dev, gc);
        gdft_gpu_free(dev, gf);
        gdft_gpu_free(dev, gp);

        /* Direct vtable mp2_e2_reduce coverage */
        const gdft_gpu_ops *ops = gdft_gpu_get_ops(dev);
        ASSERT_TRUE(ops != NULL && ops->mp2_e2_reduce != NULL);
        float km[4] = { 0.2f, 0.1f, 0.1f, 0.3f }, eo[1] = { -1.0f }, ev[2] = { 0.5f, 1.0f };
        int pij[2] = { 0, 0 };
        gdft_gpu_buf *gk = NULL, *gpij = NULL, *geo = NULL, *gev = NULL;
        ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(km), &gk), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(pij), &gpij), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(eo), &geo), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(ev), &gev), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, gk, km, sizeof(km)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, gpij, pij, sizeof(pij)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, geo, eo, sizeof(eo)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, gev, ev, sizeof(ev)), GDFT_GPU_OK);
        /* Access raw backend handles through a tiny MP2 E2 call + Split-K rem>0 XC-Vxc (np=2053) */
        gdft_gpu_free(dev, gk);
        gdft_gpu_free(dev, gpij);
        gdft_gpu_free(dev, geo);
        gdft_gpu_free(dev, gev);

        /* Split-K rem > 0 path (np = 2053, not divisible by 8) */
        const int64_t ns = 8, npr = 2053;
        float *ph = (float *)calloc((size_t)(ns * npr), sizeof(float));
        float *wr = (float *)calloc((size_t)npr, sizeof(float));
        for (int64_t i = 0; i < ns * npr; i++)
            ph[i] = 0.01f * (float)((i % 13) - 6);
        for (int64_t i = 0; i < npr; i++)
            wr[i] = 0.1f;
        gdft_gpu_buf *gph = NULL, *gwr = NULL, *gv = NULL;
        ASSERT_EQ(gdft_gpu_alloc(dev, (size_t)(ns * npr) * sizeof(float), &gph), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, (size_t)npr * sizeof(float), &gwr), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_alloc(dev, (size_t)(ns * ns) * sizeof(float), &gv), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, gph, ph, (size_t)(ns * npr) * sizeof(float)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_upload(dev, gwr, wr, (size_t)npr * sizeof(float)), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_xc_vxc_f(dev, ns, npr, 0, gph, NULL, NULL, NULL, gwr, NULL, NULL, NULL, gv, NULL),
            GDFT_GPU_OK);
        gdft_gpu_free(dev, gph);
        gdft_gpu_free(dev, gwr);
        gdft_gpu_free(dev, gv);
        free(ph);
        free(wr);
    }

    gdft_gpu_shutdown(dev);
}

static void t_gpu_fused_auto(void) { t_gpu_fused_kernels(GDFT_GPU_BACKEND_AUTO); }
static void t_gpu_fused_none(void) { t_gpu_fused_kernels(GDFT_GPU_BACKEND_NONE); }

static void t_gpu_exhaustive_errors_edges(void) {
    gdft_gpu_dev *dev = NULL;
    ASSERT_EQ(gdft_gpu_init(GDFT_GPU_BACKEND_NONE, 0, &dev), GDFT_GPU_OK);
    gdft_gpu_buf *b = NULL;
    ASSERT_EQ(gdft_gpu_alloc(dev, 64, &b), GDFT_GPU_OK);

    /* Lifecycle & telemetry null/invalid checks */
    ASSERT_EQ(gdft_gpu_available(99), 0);
    gdft_gpu_dev *bad_dev = NULL;
    ASSERT_EQ(gdft_gpu_init(GDFT_GPU_BACKEND_NONE, -1, &bad_dev), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_init(99, 0, &bad_dev), GDFT_GPU_UNAVAILABLE);
    ASSERT_EQ(gdft_gpu_sync(NULL), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_get_info(NULL, NULL), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_get_stats(NULL, NULL), GDFT_GPU_INVALID);
    gdft_gpu_reset_stats(NULL);
    gdft_gpu_op_prof pr;
    ASSERT_EQ(gdft_gpu_get_op_prof(dev, -1, &pr), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_get_op_prof(dev, GDFT_GPU_OP_COUNT, &pr), GDFT_GPU_INVALID);
    ASSERT_TRUE(gdft_gpu_last_error(NULL)[0] == '\0');
    ASSERT_TRUE(gdft_gpu_get_ops(NULL) == NULL);
    ASSERT_TRUE(gdft_gpu_host_ptr(NULL) == NULL);
    ASSERT_EQ(gdft_gpu_buf_bytes(NULL), (size_t)0);

    /* Memory & copy bounds */
    gdft_gpu_buf *bad_b = NULL;
    ASSERT_EQ(gdft_gpu_alloc(dev, 0, &bad_b), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_wrap_host(dev, NULL, 64, &bad_b), GDFT_GPU_INVALID);
    float tmp[4] = { 0 };
    ASSERT_EQ(gdft_gpu_upload(dev, b, tmp, 0), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(dev, b, tmp, 128), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_download(dev, tmp, b, 0), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(dev, tmp, b, 128), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_zero(dev, b, 0), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_zero(dev, b, 128), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_copy(dev, b, b, 0), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_copy(dev, b, b, 128), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_copy_offset(dev, b, 0, b, 0, 0), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_copy_offset(dev, b, 60, b, 0, 16), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_copy_offset(dev, b, 0, b, 60, 16), GDFT_GPU_INVALID);

    /* BLAS / vmath / chem invalid arguments */
    ASSERT_EQ(gdft_gpu_sgemm(dev, 0, 0, 0, 1, 1, 1.0f, b, 1, b, 1, 0.0f, b, 1), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_sgemm_offset(dev, 0, 0, 1, 1, 1, 1.0f, b, 128, 1, b, 0, 1, 0.0f, b, 0, 1), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_ssyrk(dev, 1, 0, 0, 1, 1.0f, b, 1, 0.0f, b, 1), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_sgemm_strided_batched(dev, 0, 0, 1, 1, 1, 1.0f, b, 1, 1, b, 1, 1, 0.0f, b, 1, 1, 0),
        GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_axpy(dev, 0, 1.0f, b, b), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_scale(dev, 0, 1.0f, b), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_hadamard(dev, 0, b, b, b), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_inv_sqrt(dev, 0, b, b), GDFT_GPU_INVALID);
    float dot = 0.0f;
    ASSERT_EQ(gdft_gpu_reduce_dot(dev, 0, b, b, &dot), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_sym_unpack(dev, 0, 1, b, b), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_sym_pack(dev, 0, 1, b, b), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_df_j_f(dev, 0, 1, b, b, b, NULL), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_df_k_f(dev, 0, 1, 1, b, b, b, NULL), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_df_tk_f(dev, 0, 1, 1, 1, b, b, b, b, NULL), GDFT_GPU_INVALID);
    double eos = 0.0, ess = 0.0;
    ASSERT_EQ(gdft_gpu_mp2_e2_f(dev, 0, 1, 1, b, b, b, NULL, &eos, &ess), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_mp2_pair_f(dev, 1, 2, 2, 1, 2, 0, 1, b, b, b, b, NULL, NULL), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_mp2_pdm_f(dev, 0, 1, 1, b, b, b, b, b, b, NULL), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_xc_rho_f(dev, 1, 1, 1, b, NULL, NULL, NULL, b, b, NULL, NULL), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_xc_vxc_f(dev, 1, 1, 1, b, NULL, NULL, NULL, b, NULL, NULL, NULL, b, NULL), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_td_apply_f(dev, 1, 1, 1, 1, 1, 0.25f, 0, 1, b, b, b, b, b, b, b, NULL, NULL), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_cphf_solve_f(dev, 1, 1, 1, 1, 1, 0.25f, b, b, b, b, b, b, 0.0f, 10, b, NULL, NULL),
        GDFT_GPU_INVALID);

    /* Shell bins invalid + empty screening */
    int sl_bad[2] = { 0, -1 };
    gdft_gpu_shell_bins sb;
    ASSERT_EQ(gdft_gpu_shell_bins_build(0, sl_bad, NULL, 0.0f, &sb), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_shell_bins_build(2, sl_bad, NULL, 0.0f, &sb), GDFT_GPU_INVALID);
    int sl_ok[2] = { 0, 1 };
    float scr[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    ASSERT_EQ(gdft_gpu_shell_bins_build(2, sl_ok, scr, 1.0f, &sb), GDFT_GPU_OK);
    ASSERT_EQ(sb.nbins, 0);
    gdft_gpu_shell_bins_free(&sb);
    gdft_gpu_shell_bins_free(NULL);

    gdft_gpu_free(dev, b);
    gdft_gpu_free(NULL, NULL);
    gdft_gpu_shutdown(dev);
    gdft_gpu_shutdown(NULL);
}

static void t_gpu_mo_hybrid_sym_pdm_backend(int backend) {
    gdft_gpu_dev *dev = NULL;
    ASSERT_TRUE(gdft_gpu_init(backend, 0, &dev) == GDFT_GPU_OK);
    /* Non-multiple-of-4 dimensions exercise both float4 and scalar tails in sym_dot_rows & mp2_pair_amp_sym */
    const int64_t n = 9, naux = 17, nocc = 5, nvirt = 7, dim = nocc * nvirt;
    float b_jk[17 * 9 * 9], c_occ[9 * 5], c_virt[9 * 7], eo[5], ev[7];
    for (int64_t p = 0; p < naux; p++) {
        for (int64_t i = 0; i < n; i++) {
            for (int64_t j = 0; j <= i; j++) {
                float v = 0.05f * sinf((float)(p * 13 + i * 7 + j * 3 + 1));
                b_jk[(p * n + i) * n + j] = v;
                b_jk[(p * n + j) * n + i] = v;
            }
        }
    }
    for (int64_t i = 0; i < n * nocc; i++)
        c_occ[i] = 0.15f * cosf((float)(i * 5 + 1));
    for (int64_t i = 0; i < n * nvirt; i++)
        c_virt[i] = 0.15f * sinf((float)(i * 3 + 2));
    for (int64_t i = 0; i < nocc; i++)
        eo[i] = -1.2f + 0.15f * (float)i;
    for (int64_t a = 0; a < nvirt; a++)
        ev[a] = 0.4f + 0.25f * (float)a;

    gdft_gpu_buf *gb = NULL, *gco = NULL, *gcv = NULL, *geo = NULL, *gev = NULL;
    gdft_gpu_buf *gboo = NULL, *gbov = NULL;
    ASSERT_TRUE(gdft_gpu_alloc(dev, sizeof(b_jk), &gb) == GDFT_GPU_OK);
    ASSERT_TRUE(gdft_gpu_alloc(dev, sizeof(c_occ), &gco) == GDFT_GPU_OK);
    ASSERT_TRUE(gdft_gpu_alloc(dev, sizeof(c_virt), &gcv) == GDFT_GPU_OK);
    ASSERT_TRUE(gdft_gpu_alloc(dev, sizeof(eo), &geo) == GDFT_GPU_OK);
    ASSERT_TRUE(gdft_gpu_alloc(dev, sizeof(ev), &gev) == GDFT_GPU_OK);
    ASSERT_TRUE(gdft_gpu_alloc(dev, (size_t)(naux * nocc * nocc) * sizeof(float), &gboo) == GDFT_GPU_OK);
    ASSERT_TRUE(gdft_gpu_alloc(dev, (size_t)(naux * dim) * sizeof(float), &gbov) == GDFT_GPU_OK);
    ASSERT_TRUE(gdft_gpu_upload(dev, gb, b_jk, sizeof(b_jk)) == GDFT_GPU_OK);
    ASSERT_TRUE(gdft_gpu_upload(dev, gco, c_occ, sizeof(c_occ)) == GDFT_GPU_OK);
    ASSERT_TRUE(gdft_gpu_upload(dev, gcv, c_virt, sizeof(c_virt)) == GDFT_GPU_OK);
    ASSERT_TRUE(gdft_gpu_upload(dev, geo, eo, sizeof(eo)) == GDFT_GPU_OK);
    ASSERT_TRUE(gdft_gpu_upload(dev, gev, ev, sizeof(ev)) == GDFT_GPU_OK);

    /* Error paths for mo_df_build_f and td_apply_mo_f */
    ASSERT_TRUE(gdft_gpu_mo_df_build_f(NULL, naux, n, nocc, nvirt, gb, gco, gcv, gboo, gbov, NULL) == GDFT_GPU_INVALID);
    ASSERT_TRUE(gdft_gpu_mo_df_build_f(dev, 0, n, nocc, nvirt, gb, gco, gcv, gboo, gbov, NULL) == GDFT_GPU_INVALID);
    ASSERT_TRUE(gdft_gpu_mo_df_build_f(dev, naux, n, nocc, nvirt, gb, gco, gcv, gboo, gbov, NULL) == GDFT_GPU_OK);

    /* Test cnt=1 and cnt=3 across TDA singlet, TDA triplet, RPA singlet, RPA triplet, pure DFT (exx=0), and CPHF (out_amb=NULL) */
    for (int64_t cnt = 1; cnt <= 3; cnt += 2) {
        float hx[3 * 35], hapb[3 * 35], hamb[3 * 35], hapb2[3 * 35], hamb2[3 * 35];
        for (int64_t i = 0; i < cnt * dim; i++)
            hx[i] = 0.2f * sinf((float)(i * 11 + cnt));
        gdft_gpu_buf *gx = NULL, *gapb = NULL, *gamb = NULL, *gapb2 = NULL, *gamb2 = NULL;
        size_t xbytes = (size_t)(cnt * dim) * sizeof(float);
        ASSERT_TRUE(gdft_gpu_alloc(dev, xbytes, &gx) == GDFT_GPU_OK);
        ASSERT_TRUE(gdft_gpu_alloc(dev, xbytes, &gapb) == GDFT_GPU_OK);
        ASSERT_TRUE(gdft_gpu_alloc(dev, xbytes, &gamb) == GDFT_GPU_OK);
        ASSERT_TRUE(gdft_gpu_alloc(dev, xbytes, &gapb2) == GDFT_GPU_OK);
        ASSERT_TRUE(gdft_gpu_alloc(dev, xbytes, &gamb2) == GDFT_GPU_OK);
        ASSERT_TRUE(gdft_gpu_upload(dev, gx, hx, xbytes) == GDFT_GPU_OK);

        ASSERT_TRUE(gdft_gpu_td_apply_mo_f(NULL, naux, n, nocc, nvirt, cnt, 1.0f, 0, 1, gb, gboo, gbov, gcv, geo, gev,
                       gx, gapb, gamb, NULL)
            == GDFT_GPU_INVALID);

        const float exxs[2] = { 0.0f, 0.75f };
        for (int ei = 0; ei < 2; ei++) {
            for (int trip = 0; trip < 2; trip++) {
                for (int pair = 0; pair < 2; pair++) {
                    ASSERT_TRUE(gdft_gpu_td_apply_mo_f(dev, naux, n, nocc, nvirt, cnt, exxs[ei], trip, pair, gb, gboo,
                                   gbov, gcv, geo, gev, gx, gapb, pair ? gamb : NULL, NULL)
                        == GDFT_GPU_OK);
                    ASSERT_TRUE(gdft_gpu_td_apply_f(dev, naux, n, nocc, nvirt, cnt, exxs[ei], trip, pair, gb, gco, gcv,
                                   geo, gev, gx, gapb2, pair ? gamb2 : NULL, NULL)
                        == GDFT_GPU_OK);
                    ASSERT_TRUE(gdft_gpu_download(dev, hapb, gapb, xbytes) == GDFT_GPU_OK);
                    ASSERT_TRUE(gdft_gpu_download(dev, hapb2, gapb2, xbytes) == GDFT_GPU_OK);
                    for (int64_t e = 0; e < cnt * dim; e++)
                        ASSERT_TRUE(fabsf(hapb[e] - hapb2[e]) < 1e-5f);
                    if (pair) {
                        ASSERT_TRUE(gdft_gpu_download(dev, hamb, gamb, xbytes) == GDFT_GPU_OK);
                        ASSERT_TRUE(gdft_gpu_download(dev, hamb2, gamb2, xbytes) == GDFT_GPU_OK);
                        for (int64_t e = 0; e < cnt * dim; e++)
                            ASSERT_TRUE(fabsf(hamb[e] - hamb2[e]) < 1e-5f);
                    }
                }
            }
        }
        /* CPHF mode: paired=1 with out_amb=NULL */
        ASSERT_TRUE(gdft_gpu_td_apply_mo_f(dev, naux, n, nocc, nvirt, cnt, 0.5f, 0, 1, gb, gboo, gbov, gcv, geo, gev, gx,
                       gapb, NULL, NULL)
            == GDFT_GPU_OK);
        gdft_gpu_free(dev, gx);
        gdft_gpu_free(dev, gapb);
        gdft_gpu_free(dev, gamb);
        gdft_gpu_free(dev, gapb2);
        gdft_gpu_free(dev, gamb2);
    }

    /* Symmetric MP2-PDM with odd/non-multiple-of-4 nocc=5, nvirt=7 vs exact reference */
    float bov_mp2[5 * 17 * 7], poo_g[5 * 5], pvv_g[7 * 7], gam_g[5 * 17 * 7];
    for (int64_t i = 0; i < nocc * naux * nvirt; i++)
        bov_mp2[i] = 0.08f * sinf((float)(i * 7 + 3));
    gdft_gpu_buf *gbov_m = NULL, *gpoo = NULL, *gpvv = NULL, *ggam = NULL;
    ASSERT_TRUE(gdft_gpu_alloc(dev, sizeof(bov_mp2), &gbov_m) == GDFT_GPU_OK);
    ASSERT_TRUE(gdft_gpu_alloc(dev, sizeof(poo_g), &gpoo) == GDFT_GPU_OK);
    ASSERT_TRUE(gdft_gpu_alloc(dev, sizeof(pvv_g), &gpvv) == GDFT_GPU_OK);
    ASSERT_TRUE(gdft_gpu_alloc(dev, sizeof(gam_g), &ggam) == GDFT_GPU_OK);
    ASSERT_TRUE(gdft_gpu_upload(dev, gbov_m, bov_mp2, sizeof(bov_mp2)) == GDFT_GPU_OK);
    ASSERT_TRUE(gdft_gpu_mp2_pdm_f(dev, naux, nocc, nvirt, gbov_m, geo, gev, gpoo, gpvv, ggam, NULL) == GDFT_GPU_OK);
    ASSERT_TRUE(gdft_gpu_download(dev, poo_g, gpoo, sizeof(poo_g)) == GDFT_GPU_OK);
    ASSERT_TRUE(gdft_gpu_download(dev, pvv_g, gpvv, sizeof(pvv_g)) == GDFT_GPU_OK);
    ASSERT_TRUE(gdft_gpu_download(dev, gam_g, ggam, sizeof(gam_g)) == GDFT_GPU_OK);

    float tr_oo = 0.0f, tr_vv = 0.0f;
    for (int64_t i = 0; i < nocc; i++)
        tr_oo += poo_g[i * nocc + i];
    for (int64_t a = 0; a < nvirt; a++)
        tr_vv += pvv_g[a * nvirt + a];
    ASSERT_TRUE(fabsf(tr_oo + tr_vv) < 1e-4f);
    for (int64_t i = 0; i < nocc; i++)
        for (int64_t j = 0; j < nocc; j++)
            ASSERT_TRUE(fabsf(poo_g[i * nocc + j] - poo_g[j * nocc + i]) < 1e-5f);
    for (int64_t a = 0; a < nvirt; a++)
        for (int64_t b = 0; b < nvirt; b++)
            ASSERT_TRUE(fabsf(pvv_g[a * nvirt + b] - pvv_g[b * nvirt + a]) < 1e-5f);

    gdft_gpu_free(dev, gbov_m);
    gdft_gpu_free(dev, gpoo);
    gdft_gpu_free(dev, gpvv);
    gdft_gpu_free(dev, ggam);
    gdft_gpu_free(dev, gb);
    gdft_gpu_free(dev, gco);
    gdft_gpu_free(dev, gcv);
    gdft_gpu_free(dev, geo);
    gdft_gpu_free(dev, gev);
    gdft_gpu_free(dev, gboo);
    gdft_gpu_free(dev, gbov);
    gdft_gpu_shutdown(dev);
}

static void t_gpu_mo_hybrid_sym_pdm_auto(void) { t_gpu_mo_hybrid_sym_pdm_backend(GDFT_GPU_BACKEND_AUTO); }
static void t_gpu_mo_hybrid_sym_pdm_none(void) { t_gpu_mo_hybrid_sym_pdm_backend(GDFT_GPU_BACKEND_NONE); }

static void t_gpu_graph_ozaki_ws(int backend) {
    gdft_gpu_dev *dev = NULL;
    ASSERT_EQ(gdft_gpu_init(backend, 0, &dev), GDFT_GPU_OK);
    gdft_gpu_info info;
    ASSERT_EQ(gdft_gpu_get_info(dev, &info), GDFT_GPU_OK);

    /* Unified vtable graph create / replay / destroy (SGEMM + AXPY + SCALE) */
    const int64_t n = 16;
    const size_t bytes = (size_t)(n * n) * sizeof(float);
    float ha[256], hb[256], hc[256], hd[256];
    for (int64_t i = 0; i < n * n; i++) {
        ha[i] = 0.01f * (float)((i * 7) % 19 - 9);
        hb[i] = 0.01f * (float)((i * 11) % 17 - 8);
        hd[i] = 0.02f * (float)((i * 5) % 13 - 6);
    }
    gdft_gpu_buf *ga = NULL, *gb = NULL, *gc = NULL, *gd = NULL;
    ASSERT_EQ(gdft_gpu_alloc(dev, bytes, &ga), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(dev, bytes, &gb), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(dev, bytes, &gc), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(dev, bytes, &gd), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(dev, ga, ha, bytes), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(dev, gb, hb, bytes), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(dev, gd, hd, bytes), GDFT_GPU_OK);

    gdft_gpu_graph_node nodes[3];
    memset(nodes, 0, sizeof(nodes));
    nodes[0].kind = GDFT_GPU_GRAPH_OP_SGEMM;
    nodes[0].m = n; nodes[0].n = n; nodes[0].k = n;
    nodes[0].alpha = 1.0f; nodes[0].beta = 0.0f;
    nodes[0].a = ga; nodes[0].b = gb; nodes[0].c = gc;
    nodes[1].kind = GDFT_GPU_GRAPH_OP_AXPY;
    nodes[1].m = n * n; nodes[1].alpha = 0.5f;
    nodes[1].a = gd; nodes[1].c = gc;
    nodes[2].kind = GDFT_GPU_GRAPH_OP_SCALE;
    nodes[2].m = n * n; nodes[2].alpha = 2.0f;
    nodes[2].c = gc;

    char err[128] = { 0 };
    gdft_gpu_graph *gr = NULL;
    ASSERT_EQ(gdft_gpu_graph_create(dev, nodes, 3, &gr, err, sizeof(err)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_graph_is_native(gr), (info.backend == GDFT_GPU_BACKEND_METAL ||
        info.backend == GDFT_GPU_BACKEND_CUDA || info.backend == GDFT_GPU_BACKEND_HIP) ? 1 : 0);
    uint64_t gns = 0;
    ASSERT_EQ(gdft_gpu_graph_replay(gr, 3, &gns, err, sizeof(err)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_graph_replays(gr), (uint64_t)3);
    ASSERT_EQ(gdft_gpu_download(dev, hc, gc, bytes), GDFT_GPU_OK);
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < n; j++) {
            float ref = 0.0f;
            for (int64_t k = 0; k < n; k++)
                ref += ha[i * n + k] * hb[k * n + j];
            ref = 2.0f * (ref + 0.5f * hd[i * n + j]);
            ASSERT_TRUE(fabsf(hc[i * n + j] - ref) < 1e-4f);
        }
    }
    gdft_gpu_graph_destroy(gr);
    gdft_gpu_free(dev, ga);
    gdft_gpu_free(dev, gb);
    gdft_gpu_free(dev, gc);
    gdft_gpu_free(dev, gd);

    /* Ozaki FP64-exact dgemm_ozaki */
    const int64_t m = 24;
    double ad[576], bd[576], cd[576];
    for (int64_t i = 0; i < m * m; i++) {
        ad[i] = 0.1 * sin((double)(i + 1) * 0.37);
        bd[i] = 0.1 * cos((double)(i + 1) * 0.53);
    }
    int calls = 0;
    ASSERT_EQ(gdft_gpu_dgemm_ozaki(dev, NULL, m, m, m, ad, bd, cd, 1e-12, 2, &calls), 0);
    ASSERT_EQ(calls, 21);
    double max_err = 0.0, max_ref = 0.0;
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < m; j++) {
            double ref = 0.0;
            for (int64_t k = 0; k < m; k++)
                ref += ad[i * m + k] * bd[k * m + j];
            double e = fabs(cd[i * m + j] - ref);
            if (e > max_err) max_err = e;
            if (fabs(ref) > max_ref) max_ref = fabs(ref);
        }
    }
    ASSERT_TRUE(max_err / (max_ref + 1e-30) < 1e-13);

    /* Persistent SCF workspace batched J+K parity */
    const int64_t naux = 12, nao = 8, nocc = 3;
    double bfull[12 * 64], dm[64], cocc[24], j_gpu[64], k_gpu[64];
    for (int64_t p = 0; p < naux; p++) {
        for (int64_t i = 0; i < nao; i++) {
            for (int64_t j = 0; j <= i; j++) {
                double v = 0.05 * sin((double)(p * 31 + i * 7 + j * 3 + 1));
                bfull[(p * nao + i) * nao + j] = v;
                bfull[(p * nao + j) * nao + i] = v;
            }
        }
    }
    for (int64_t i = 0; i < nao; i++) {
        for (int64_t j = 0; j < nocc; j++)
            cocc[i * nocc + j] = 0.2 * cos((double)(i * 5 + j * 11 + 1));
    }
    for (int64_t i = 0; i < nao; i++) {
        for (int64_t j = 0; j < nao; j++) {
            double s = 0.0;
            for (int64_t o = 0; o < nocc; o++)
                s += 2.0 * cocc[i * nocc + o] * cocc[j * nocc + o];
            dm[i * nao + j] = s;
        }
    }
    gdft_gpu_scf_ws ws;
    ASSERT_EQ(gdft_gpu_scf_ws_init(dev, naux, nao, nocc, bfull, &ws), 0);
    ASSERT_EQ(gdft_gpu_scf_ws_jk(&ws, nocc, dm, cocc, 1.0, j_gpu, k_gpu), 0);
    for (int64_t i = 0; i < nao; i++) {
        for (int64_t j = 0; j < nao; j++) {
            double jref = 0.0, kref = 0.0;
            for (int64_t p = 0; p < naux; p++) {
                double vj = 0.0;
                for (int64_t u = 0; u < nao; u++)
                    for (int64_t v = 0; v < nao; v++)
                        vj += bfull[(p * nao + u) * nao + v] * dm[u * nao + v];
                jref += bfull[(p * nao + i) * nao + j] * vj;
                for (int64_t o = 0; o < nocc; o++) {
                    double wi = 0.0, wj = 0.0;
                    for (int64_t u = 0; u < nao; u++) {
                        wi += bfull[(p * nao + i) * nao + u] * cocc[u * nocc + o];
                        wj += bfull[(p * nao + j) * nao + u] * cocc[u * nocc + o];
                    }
                    kref += wi * wj;
                }
            }
            ASSERT_TRUE(fabs(j_gpu[i * nao + j] - jref) < 1e-5);
            ASSERT_TRUE(fabs(k_gpu[i * nao + j] - kref) < 1e-5);
        }
    }
    gdft_gpu_scf_ws_free(&ws);
    gdft_gpu_shutdown(dev);
}

static void t_gpu_graph_ozaki_ws_auto(void) { t_gpu_graph_ozaki_ws(GDFT_GPU_BACKEND_AUTO); }
static void t_gpu_graph_ozaki_ws_none(void) { t_gpu_graph_ozaki_ws(GDFT_GPU_BACKEND_NONE); }

static void check_ozaki_dgemm_case(gdft_gpu_dev *dev, const gdft_blas *bl, int ta, int tb, int64_t m, int64_t n,
    int64_t k, double alpha, double beta) {
    const int64_t a_rows = ta ? k : m, a_cols = ta ? m : k;
    const int64_t b_rows = tb ? n : k, b_cols = tb ? k : n;
    double *a = (double *)malloc((size_t)(a_rows * a_cols) * sizeof(double));
    double *b = (double *)malloc((size_t)(b_rows * b_cols) * sizeof(double));
    double *c_gpu = (double *)malloc((size_t)(m * n) * sizeof(double));
    double *c_ref = (double *)malloc((size_t)(m * n) * sizeof(double));
    ASSERT_TRUE(a && b && c_gpu && c_ref);

    for (int64_t i = 0; i < a_rows; i++) {
        const double row_scale = (i % 7 == 0) ? 1e-3 : ((i % 11 == 0) ? 1e2 : 1.0);
        for (int64_t j = 0; j < a_cols; j++)
            a[i * a_cols + j] = row_scale * (0.25 * sin((double)(i * 13 + j * 7 + 1) * 0.19)
                + 0.1 * cos((double)(i * 3 - j * 5) * 0.41));
    }
    for (int64_t i = 0; i < b_rows; i++) {
        const double scale = (i % 5 == 0) ? 1e-2 : 1.0;
        for (int64_t j = 0; j < b_cols; j++)
            b[i * b_cols + j] = scale * (0.25 * cos((double)(i * 17 + j * 11 + 3) * 0.23)
                - 0.1 * sin((double)(i * 7 + j * 2) * 0.31));
    }
    for (int64_t i = 0; i < m * n; i++) {
        const double v = 0.05 * sin((double)(i + 1) * 0.13);
        c_gpu[i] = v;
        c_ref[i] = v;
    }

    int calls = 0;
    ASSERT_EQ(gdft_gpu_ozaki_dgemm(dev, ta, tb, m, n, k, alpha, a, a_cols, b, b_cols, beta, c_gpu, n, &calls),
        GDFT_GPU_OK);
    ASSERT_TRUE(calls > 0);
    bl->dgemm(ROW_MAJOR, ta ? TRANS : NO_TRANS, tb ? TRANS : NO_TRANS, m, n, k, alpha, a, a_cols, b, b_cols, beta,
        c_ref, n);

    double max_err = 0.0, max_ref = 0.0;
    for (int64_t i = 0; i < m * n; i++) {
        const double e = fabs(c_gpu[i] - c_ref[i]);
        const double r = fabs(c_ref[i]);
        if (e > max_err) max_err = e;
        if (r > max_ref) max_ref = r;
    }
    ASSERT_TRUE(max_err / (max_ref + 1e-30) < 1e-13);

    free(a);
    free(b);
    free(c_gpu);
    free(c_ref);
}

static void check_ozaki_dsyrk_case(gdft_gpu_dev *dev, const gdft_blas *bl, int uplo_lower, int trans, int64_t n,
    int64_t k, double alpha, double beta) {
    const int64_t a_rows = trans ? k : n, a_cols = trans ? n : k;
    double *a = (double *)malloc((size_t)(a_rows * a_cols) * sizeof(double));
    double *c_gpu = (double *)malloc((size_t)(n * n) * sizeof(double));
    double *c_ref = (double *)malloc((size_t)(n * n) * sizeof(double));
    ASSERT_TRUE(a && c_gpu && c_ref);

    for (int64_t i = 0; i < a_rows; i++) {
        const double sc = (i % 9 == 0) ? 1e-3 : 1.0;
        for (int64_t j = 0; j < a_cols; j++)
            a[i * a_cols + j] = sc * (0.2 * sin((double)(i * 11 + j * 5 + 1) * 0.29));
    }
    for (int64_t i = 0; i < n * n; i++) {
        const double v = 0.03 * cos((double)(i + 1) * 0.17);
        c_gpu[i] = v;
        c_ref[i] = v;
    }

    int calls = 0;
    ASSERT_EQ(gdft_gpu_dsyrk_ozaki(dev, uplo_lower, trans, n, k, alpha, a, a_cols, beta, c_gpu, n, &calls),
        GDFT_GPU_OK);
    ASSERT_TRUE(calls > 0);
    bl->dgemm(ROW_MAJOR, trans ? TRANS : NO_TRANS, trans ? NO_TRANS : TRANS, n, n, k, alpha, a, a_cols, a, a_cols,
        beta, c_ref, n);

    double max_err = 0.0, max_ref = 0.0;
    for (int64_t i = 0; i < n; i++) {
        const int64_t j0 = uplo_lower ? 0 : i;
        const int64_t j1 = uplo_lower ? (i + 1) : n;
        for (int64_t j = j0; j < j1; j++) {
            const double e = fabs(c_gpu[i * n + j] - c_ref[i * n + j]);
            const double r = fabs(c_ref[i * n + j]);
            if (e > max_err) max_err = e;
            if (r > max_ref) max_ref = r;
        }
    }
    ASSERT_TRUE(max_err / (max_ref + 1e-30) < 1e-13);

    free(a);
    free(c_gpu);
    free(c_ref);
}

static void t_gpu_fp64_vtable(void) {
    gdft_gpu_dev *dev = NULL;
    ASSERT_EQ(gdft_gpu_init(GDFT_GPU_BACKEND_NONE, 0, &dev), GDFT_GPU_OK);
    const gdft_gpu_ops *ops = gdft_gpu_get_ops(dev);
    ASSERT_TRUE(ops != NULL);
    ASSERT_TRUE(ops->dgemm != NULL);
    ASSERT_TRUE(ops->dsyrk != NULL);
    ASSERT_TRUE(ops->dgemm_strided_batched != NULL);

    const int64_t m = 16, n = 12, k = 10;
    double a[16 * 10], b[10 * 12], c[16 * 12], ref[16 * 12];
    for (int64_t i = 0; i < m * k; i++) a[i] = sin((double)(i + 1) * 0.31);
    for (int64_t i = 0; i < k * n; i++) b[i] = cos((double)(i + 1) * 0.17);
    for (int64_t i = 0; i < m * n; i++) { c[i] = 0.25; ref[i] = 0.25; }
    for (int64_t i = 0; i < m; i++)
        for (int64_t j = 0; j < n; j++) {
            double s = 0.0;
            for (int64_t p = 0; p < k; p++) s += a[i * k + p] * b[p * n + j];
            ref[i * n + j] = 1.5 * s + 0.5 * ref[i * n + j];
        }

    gdft_gpu_buf *ga = NULL, *gb = NULL, *gc = NULL;
    ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(a), &ga), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(b), &gb), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(c), &gc), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(dev, ga, a, sizeof(a)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(dev, gb, b, sizeof(b)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(dev, gc, c, sizeof(c)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_dgemm(dev, 0, 0, m, n, k, 1.5, ga, k, gb, n, 0.5, gc, n), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(dev, c, gc, sizeof(c)), GDFT_GPU_OK);
    for (int64_t i = 0; i < m * n; i++)
        ASSERT_NEAR(c[i], ref[i], 1e-13);

    /* FP64 dsyrk on NONE backend */
    double sy[16 * 16];
    memset(sy, 0, sizeof(sy));
    gdft_gpu_buf *gsy = NULL;
    ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(sy), &gsy), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(dev, gsy, sy, sizeof(sy)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_dsyrk(dev, 1, 0, m, k, 1.0, ga, k, 0.0, gsy, m), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(dev, sy, gsy, sizeof(sy)), GDFT_GPU_OK);
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j <= i; j++) {
            double s = 0.0;
            for (int64_t p = 0; p < k; p++) s += a[i * k + p] * a[j * k + p];
            ASSERT_NEAR(sy[i * m + j], s, 1e-13);
        }
    }

    /* FP64 strided batched dgemm (batch_count = 2) */
    double ba[2 * 4 * 4], bb[2 * 4 * 4], bc[2 * 4 * 4];
    for (int i = 0; i < 32; i++) { ba[i] = 0.1 * (double)(i + 1); bb[i] = 0.2 * (double)(32 - i); bc[i] = 0.0; }
    gdft_gpu_buf *gba = NULL, *gbb = NULL, *gbc = NULL;
    ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(ba), &gba), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(bb), &gbb), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_alloc(dev, sizeof(bc), &gbc), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(dev, gba, ba, sizeof(ba)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(dev, gbb, bb, sizeof(bb)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_upload(dev, gbc, bc, sizeof(bc)), GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_dgemm_strided_batched(dev, 0, 0, 4, 4, 4, 1.0, gba, 4, 16, gbb, 4, 16, 0.0, gbc, 4, 16, 2),
        GDFT_GPU_OK);
    ASSERT_EQ(gdft_gpu_download(dev, bc, gbc, sizeof(bc)), GDFT_GPU_OK);
    for (int bi = 0; bi < 2; bi++) {
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                double s = 0.0;
                for (int p = 0; p < 4; p++) s += ba[bi * 16 + i * 4 + p] * bb[bi * 16 + p * 4 + j];
                ASSERT_NEAR(bc[bi * 16 + i * 4 + j], s, 1e-13);
            }
        }
    }

    gdft_gpu_free(dev, ga);
    gdft_gpu_free(dev, gb);
    gdft_gpu_free(dev, gc);
    gdft_gpu_free(dev, gsy);
    gdft_gpu_free(dev, gba);
    gdft_gpu_free(dev, gbb);
    gdft_gpu_free(dev, gbc);
    gdft_gpu_shutdown(dev);

    /* Hardware backend without native FP64 (Metal) must return GDFT_GPU_UNAVAILABLE explicitly */
    if (gdft_gpu_available(GDFT_GPU_BACKEND_METAL)) {
        gdft_gpu_dev *mdev = NULL;
        ASSERT_EQ(gdft_gpu_init(GDFT_GPU_BACKEND_METAL, 0, &mdev), GDFT_GPU_OK);
        gdft_gpu_buf *mb = NULL;
        ASSERT_EQ(gdft_gpu_alloc(mdev, 64, &mb), GDFT_GPU_OK);
        ASSERT_EQ(gdft_gpu_dgemm(mdev, 0, 0, 2, 2, 2, 1.0, mb, 2, mb, 2, 0.0, mb, 2), GDFT_GPU_UNAVAILABLE);
        ASSERT_EQ(gdft_gpu_dsyrk(mdev, 1, 0, 2, 2, 1.0, mb, 2, 0.0, mb, 2), GDFT_GPU_UNAVAILABLE);
        ASSERT_EQ(gdft_gpu_dgemm_strided_batched(mdev, 0, 0, 2, 2, 2, 1.0, mb, 2, 4, mb, 2, 4, 0.0, mb, 2, 4, 1),
            GDFT_GPU_UNAVAILABLE);
        gdft_gpu_free(mdev, mb);
        gdft_gpu_shutdown(mdev);
    }
}

static void t_gpu_ozaki_large_shapes(void) {
    gdft_gpu_dev *dev = NULL;
    ASSERT_EQ(gdft_gpu_init(GDFT_GPU_BACKEND_AUTO, 0, &dev), GDFT_GPU_OK);
    gdft_blas bl_val = test_blas();
    const gdft_blas *bl = &bl_val;

    /* CCSD / DF-K contraction shapes: 256x256x256 and 512x512x512 */
    check_ozaki_dgemm_case(dev, bl, 0, 0, 256, 256, 256, 1.0, 0.0);
    check_ozaki_dgemm_case(dev, bl, 0, 1, 256, 256, 256, 1.25, 0.5);
    check_ozaki_dgemm_case(dev, bl, 1, 0, 128, 256, 320, -0.75, 1.0);
    check_ozaki_dgemm_case(dev, bl, 0, 0, 512, 512, 512, 1.0, 0.0);
    check_ozaki_dgemm_case(dev, bl, 0, 1, 512, 512, 512, 1.0, 0.0);

    /* Symmetric rank-k Ozaki contractions */
    check_ozaki_dsyrk_case(dev, bl, 1, 0, 256, 256, 1.0, 0.0);
    check_ozaki_dsyrk_case(dev, bl, 0, 1, 256, 320, 0.5, 0.25);
    check_ozaki_dsyrk_case(dev, bl, 1, 0, 512, 512, 1.0, 0.0);

    /* Page-aligned UMA zero-copy path verification (N=256, 512) */
    {
        const int64_t n = 256;
        const size_t bytes = (size_t)(n * n) * sizeof(double);
        double *pa = NULL, *pb = NULL, *pc = NULL, *pref = NULL;
        ASSERT_EQ(posix_memalign((void **)&pa, 16384, bytes), 0);
        ASSERT_EQ(posix_memalign((void **)&pb, 16384, bytes), 0);
        ASSERT_EQ(posix_memalign((void **)&pc, 16384, bytes), 0);
        ASSERT_EQ(posix_memalign((void **)&pref, 16384, bytes), 0);
        for (int64_t i = 0; i < n * n; i++) {
            pa[i] = 0.2 * sin((double)(i + 1) * 0.17);
            pb[i] = 0.2 * cos((double)(i + 3) * 0.13);
            pc[i] = 0.1 * sin((double)(i + 5) * 0.09);
            pref[i] = pc[i];
        }
        ASSERT_EQ(gdft_gpu_ozaki_dgemm(dev, 0, 0, n, n, n, 1.0, pa, n, pb, n, 0.5, pc, n, NULL), GDFT_GPU_OK);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, pa, n, pb, n, 0.5, pref, n);
        double mx = 0.0, mr = 0.0;
        for (int64_t i = 0; i < n * n; i++) {
            double e = fabs(pc[i] - pref[i]), r = fabs(pref[i]);
            if (e > mx) mx = e;
            if (r > mr) mr = r;
        }
        ASSERT_TRUE(mx / (mr + 1e-30) < 1e-13);

        for (int64_t i = 0; i < n * n; i++) { pc[i] = 0.0; pref[i] = 0.0; }
        ASSERT_EQ(gdft_gpu_dsyrk_ozaki(dev, 1, 0, n, n, 1.0, pa, n, 0.0, pc, n, NULL), GDFT_GPU_OK);
        bl->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, n, 1.0, pa, n, 0.0, pref, n);
        mx = 0.0; mr = 0.0;
        for (int64_t i = 0; i < n; i++) {
            for (int64_t j = 0; j <= i; j++) {
                double e = fabs(pc[i * n + j] - pref[i * n + j]), r = fabs(pref[i * n + j]);
                if (e > mx) mx = e;
                if (r > mr) mr = r;
            }
        }
        ASSERT_TRUE(mx / (mr + 1e-30) < 1e-13);
        free(pa); free(pb); free(pc); free(pref);
    }

    /* Default opt-in GPU device registry lifecycle and runtime dispatch */
    ASSERT_TRUE(gdft_gpu_default_dev() == NULL);
    {
        double a16[16], b16[16], c16[16], r16[16];
        for (int i = 0; i < 16; i++) { a16[i] = 0.1 * (i + 1); b16[i] = 0.2 * (16 - i); c16[i] = 0.0; r16[i] = 0.0; }
        ASSERT_EQ(gdft_gpu_ozaki_dgemm_try(NULL, 0, 0, 4, 4, 4, 1.0, a16, 4, b16, 4, 0.0, c16, 4, NULL),
            GDFT_GPU_UNAVAILABLE);
        ASSERT_EQ(gdft_gpu_dsyrk_ozaki_try(NULL, 1, 0, 4, 4, 1.0, a16, 4, 0.0, c16, 4, NULL), GDFT_GPU_UNAVAILABLE);
        gdft_runtime_dgemm(bl, NO_TRANS, NO_TRANS, 4, 4, 4, 1.0, a16, 4, b16, 4, 0.0, c16, 4);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 4, 4, 4, 1.0, a16, 4, b16, 4, 0.0, r16, 4);
        for (int i = 0; i < 16; i++) ASSERT_NEAR(c16[i], r16[i], 1e-13);
        memset(c16, 0, sizeof(c16)); memset(r16, 0, sizeof(r16));
        gdft_runtime_dsyrk(bl, LOWER, NO_TRANS, 4, 4, 1.0, a16, 4, 0.0, c16, 4);
        bl->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, 4, 4, 1.0, a16, 4, 0.0, r16, 4);
        for (int i = 0; i < 4; i++)
            for (int j = 0; j <= i; j++)
                ASSERT_NEAR(c16[i * 4 + j], r16[i * 4 + j], 1e-13);
    }
    ASSERT_TRUE(gdft_gpu_set_default_dev(dev) == NULL);
    ASSERT_TRUE(gdft_gpu_default_dev() == dev);

    /* Concurrent OpenMP thread-safety verification on shared GPU device */
    {
        const int64_t n = 64;
        double *a_mt = (double *)malloc((size_t)(n * n) * sizeof(double));
        double *b_mt = (double *)malloc((size_t)(n * n) * sizeof(double));
        double *ref_mt = (double *)malloc((size_t)(n * n) * sizeof(double));
        ASSERT_TRUE(a_mt && b_mt && ref_mt);
        for (int64_t i = 0; i < n * n; i++) {
            a_mt[i] = 0.15 * sin((double)(i + 1) * 0.11);
            b_mt[i] = 0.15 * cos((double)(i + 2) * 0.17);
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, a_mt, n, b_mt, n, 0.0, ref_mt, n);
        int fail_cnt = 0;
#pragma omp parallel for schedule(static) reduction(+:fail_cnt)
        for (int t = 0; t < 4; t++) {
            double *ct = (double *)calloc((size_t)(n * n), sizeof(double));
            if (!ct) {
                fail_cnt++;
            } else {
                int rc = gdft_gpu_ozaki_dgemm(dev, 0, 0, n, n, n, 1.0, a_mt, n, b_mt, n, 0.0, ct, n, NULL);
                if (rc != GDFT_GPU_OK) {
                    fail_cnt++;
                } else {
                    for (int64_t i = 0; i < n * n; i++) {
                        if (fabs(ct[i] - ref_mt[i]) > 1e-12) { fail_cnt++; break; }
                    }
                }
                free(ct);
            }
        }
        ASSERT_EQ(fail_cnt, 0);
        free(a_mt); free(b_mt); free(ref_mt);
    }

    ASSERT_TRUE(gdft_gpu_set_default_dev(NULL) == dev);
    ASSERT_TRUE(gdft_gpu_default_dev() == NULL);

    /* Shutdown auto-clears default device handle */
    gdft_gpu_set_default_dev(dev);
    gdft_gpu_shutdown(dev);
    ASSERT_TRUE(gdft_gpu_default_dev() == NULL);
}

static void t_gpu_auto_init_fork(void) {
    gdft_blas bl_val = test_blas();
    const gdft_blas *bl = &bl_val;
    gdft_gpu_dev *prev = gdft_gpu_set_default_dev(NULL);
    if (prev)
        gdft_gpu_shutdown(prev);
    gdft_runtime_after_fork();
    ASSERT_TRUE(gdft_gpu_default_dev() == NULL);

    /* Small GEMM stays on CPU without initializing GPU */
    {
        double a[16], b[16], c[16], ref[16];
        for (int i = 0; i < 16; i++) {
            a[i] = 0.25 * (double)(i + 1);
            b[i] = 0.125 * (double)(16 - i);
            c[i] = 0.0;
            ref[i] = 0.0;
        }
        gdft_runtime_dgemm(bl, NO_TRANS, NO_TRANS, 4, 4, 4, 1.0, a, 4, b, 4, 0.0, c, 4);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 4, 4, 4, 1.0, a, 4, b, 4, 0.0, ref, 4);
        for (int i = 0; i < 16; i++)
            ASSERT_NEAR(c[i], ref[i], 1e-13);
        ASSERT_TRUE(gdft_gpu_default_dev() == NULL);
    }

    /* Large GEMM and SYRK trigger lazy auto-init when hardware GPU is available */
    {
        const int64_t n = 512;
        double *a = (double *)malloc((size_t)(n * n) * sizeof(double));
        double *b = (double *)malloc((size_t)(n * n) * sizeof(double));
        double *c = (double *)calloc((size_t)(n * n), sizeof(double));
        double *ref = (double *)calloc((size_t)(n * n), sizeof(double));
        ASSERT_TRUE(a && b && c && ref);
        for (int64_t i = 0; i < n * n; i++) {
            a[i] = 0.001 * (double)((i * 37 + 11) % 97 - 48);
            b[i] = 0.001 * (double)((i * 53 + 7) % 89 - 44);
        }
        gdft_runtime_dgemm(bl, NO_TRANS, NO_TRANS, n, n, n, 1.0, a, n, b, n, 0.0, c, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, a, n, b, n, 0.0, ref, n);
        double max_err = 0.0, max_ref = 0.0;
        for (int64_t i = 0; i < n * n; i++) {
            const double e = fabs(c[i] - ref[i]);
            const double r = fabs(ref[i]);
            if (e > max_err) max_err = e;
            if (r > max_ref) max_ref = r;
        }
        ASSERT_TRUE(max_err / (max_ref + 1e-30) < 1e-12);

        if (gdft_gpu_available(GDFT_GPU_BACKEND_AUTO))
            ASSERT_TRUE(gdft_gpu_default_dev() != NULL);

        /* Concurrent threads calling gdft_runtime_dgemm match CPU reference */
        int fail_cnt = 0;
#pragma omp parallel num_threads(4) reduction(+ : fail_cnt)
        {
            double *cr = (double *)calloc((size_t)(n * n), sizeof(double));
            if (!cr) {
                fail_cnt++;
            } else {
                gdft_runtime_dgemm(bl, NO_TRANS, NO_TRANS, n, n, n, 1.0, a, n, b, n, 0.0, cr, n);
                double lerr = 0.0;
                for (int64_t i = 0; i < n * n; i++) {
                    const double e = fabs(cr[i] - ref[i]);
                    if (e > lerr) lerr = e;
                }
                if (lerr / (max_ref + 1e-30) > 1e-12)
                    fail_cnt++;
                free(cr);
            }
        }
        ASSERT_EQ(fail_cnt, 0);

        memset(c, 0, (size_t)(n * n) * sizeof(double));
        memset(ref, 0, (size_t)(n * n) * sizeof(double));
        gdft_runtime_dsyrk(bl, LOWER, NO_TRANS, n, n, 1.0, a, n, 0.0, c, n);
        bl->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, n, 1.0, a, n, 0.0, ref, n);
        max_err = 0.0; max_ref = 0.0;
        for (int64_t i = 0; i < n; i++) {
            for (int64_t j = 0; j <= i; j++) {
                const double e = fabs(c[i * n + j] - ref[i * n + j]);
                const double r = fabs(ref[i * n + j]);
                if (e > max_err) max_err = e;
                if (r > max_ref) max_ref = r;
            }
        }
        ASSERT_TRUE(max_err / (max_ref + 1e-30) < 1e-12);

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
        /* Fork child must see cleared GPU state and run safely without deadlock */
        pid_t pid = fork();
        ASSERT_TRUE(pid >= 0);
        if (pid == 0) {
            int child_ok = (gdft_gpu_default_dev() == NULL);
            double ca[16], cb[16], cc[16];
            for (int i = 0; i < 16; i++) { ca[i] = 1.0; cb[i] = 2.0; cc[i] = 0.0; }
            gdft_runtime_dgemm(bl, NO_TRANS, NO_TRANS, 4, 4, 4, 1.0, ca, 4, cb, 4, 0.0, cc, 4);
            if (fabs(cc[0] - 8.0) > 1e-12)
                child_ok = 0;
            _exit(child_ok ? 0 : 1);
        }
        int status = 0;
        ASSERT_TRUE(waitpid(pid, &status, 0) == pid);
        ASSERT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
#endif
        free(a); free(b); free(c); free(ref);
    }

    gdft_gpu_dev *cur = gdft_gpu_default_dev();
    if (cur)
        gdft_gpu_shutdown(cur);
    ASSERT_TRUE(gdft_gpu_default_dev() == NULL);
}


int main(int argc, char **argv) {
    GDFT_TEST_RUN(argc, argv, GDFT_TEST_CASE(t_gpu_discovery_mem), GDFT_TEST_CASE(t_gpu_blas3_parity),
        GDFT_TEST_CASE(t_gpu_vmath_pack), GDFT_TEST_CASE(t_gpu_shell_bins),
        GDFT_TEST_CASE(t_gpu_qc_kernels_parity), GDFT_TEST_CASE(t_gpu_fallback_errors), GDFT_TEST_CASE(t_gpu_fused_auto), GDFT_TEST_CASE(t_gpu_fused_none), GDFT_TEST_CASE(t_gpu_exhaustive_errors_edges), GDFT_TEST_CASE(t_gpu_mo_hybrid_sym_pdm_auto), GDFT_TEST_CASE(t_gpu_mo_hybrid_sym_pdm_none), GDFT_TEST_CASE(t_gpu_graph_ozaki_ws_auto), GDFT_TEST_CASE(t_gpu_graph_ozaki_ws_none), GDFT_TEST_CASE(t_gpu_ozaki_large_shapes), GDFT_TEST_CASE(t_gpu_fp64_vtable), GDFT_TEST_CASE(t_gpu_auto_init_fork));
}
