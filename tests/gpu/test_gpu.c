#include "gdft/gdft_gpu.h"
#include "gdft/gdft_trc.h"
#include "test.h"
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

static void t_gpu_discovery_and_mem(void) {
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

static void t_gpu_vmath_and_pack(void) {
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

static void t_gpu_fallback_and_errors(void) {
    ASSERT_EQ(gdft_gpu_init(GDFT_GPU_BACKEND_AUTO, 0, NULL), GDFT_GPU_INVALID);
    ASSERT_EQ(gdft_gpu_init(99, 0, &(gdft_gpu_dev *){ NULL }), GDFT_GPU_UNAVAILABLE);
    gdft_gpu_dev *dev = NULL;
    ASSERT_EQ(gdft_gpu_init(GDFT_GPU_BACKEND_NONE, 0, &dev), GDFT_GPU_OK);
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

int main(int argc, char **argv) {
    GDFT_TEST_RUN(argc, argv, GDFT_TEST_CASE(t_gpu_discovery_and_mem), GDFT_TEST_CASE(t_gpu_blas3_parity),
        GDFT_TEST_CASE(t_gpu_vmath_and_pack), GDFT_TEST_CASE(t_gpu_shell_bins),
        GDFT_TEST_CASE(t_gpu_qc_kernels_parity), GDFT_TEST_CASE(t_gpu_fallback_and_errors));
}
