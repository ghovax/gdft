/**
 * @file chem.c
 * @brief Device-resident quantum chemistry GPU drivers (DF-J, DF-K, batched DF-tK,
 *        blocked DF-MP2 energy/amplitudes/PDM, XC rho/Vxc, CPHF, and TD-DFT).
 */
#include "priv.h"
#include "gdft/gdft_trc.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/**
 * Split-K matrix multiplication C = A * B^T (optionally symmetrized as M + M^T)
 * for tall-K / small-square-output shapes (e.g. XC-Vxc, DF-K, DF-tK) to saturate
 * GPU compute units across the reduction dimension K.
 */
static int split_k_sgemm_nt(gdft_gpu_dev *dev, int64_t n, int64_t k, const gdft_gpu_buf *a, const gdft_gpu_buf *b,
    gdft_gpu_buf *out, int add_transpose, int ws_slot) {
    if (n <= 1024 && k >= 4 * n && k >= 2048) {
        int64_t nchunks = (k >= 16384) ? 8 : 4;
        if (k / nchunks < 512)
            nchunks = k / 512;
        if (nchunks >= 2) {
            gdft_gpu_buf *parts = NULL;
            size_t pbytes = (size_t)(nchunks * n * n) * sizeof(float);
            int rc = gdft_gpu_ensure_ws(dev, ws_slot, pbytes, &parts);
            if (rc != GDFT_GPU_OK)
                return rc;
            for (int64_t c = 0; c < nchunks && rc == GDFT_GPU_OK; c++) {
                int64_t k0 = (c == 0) ? 0 : (((c * k) / nchunks) & ~63LL);
                int64_t k1 = (c + 1 == nchunks) ? k : ((((c + 1) * k) / nchunks) & ~63LL);
                int64_t kc = k1 - k0;
                if (kc <= 0)
                    continue;
                size_t ab_off = (size_t)k0 * sizeof(float);
                size_t c_off = (size_t)(c * n * n) * sizeof(float);
                rc = gdft_gpu_sgemm_offset(dev, 0, 1, n, n, kc, 1.0f, a, ab_off, k, b, ab_off, k, 0.0f, parts, c_off,
                    n);
            }
            if (rc == GDFT_GPU_OK) {
                dev->stats.kernel_launches++;
                rc = dev->ops->reduce_sum_sym(dev->ctx, n, nchunks, add_transpose, parts->handle, out->handle, dev->err,
                    sizeof(dev->err));
            }
            return rc;
        }
    }
    if (add_transpose) {
        gdft_gpu_buf *tmp = NULL;
        int rc = gdft_gpu_ensure_ws(dev, ws_slot, (size_t)(n * n) * sizeof(float), &tmp);
        if (rc != GDFT_GPU_OK)
            return rc;
        rc = gdft_gpu_sgemm(dev, 0, 1, n, n, k, 1.0f, a, k, b, k, 0.0f, tmp, n);
        if (rc == GDFT_GPU_OK) {
            dev->stats.kernel_launches++;
            rc = dev->ops->symmetrize_add_t(dev->ctx, n, tmp->handle, out->handle, dev->err, sizeof(dev->err));
        }
        return rc;
    }
    return gdft_gpu_sgemm(dev, 0, 1, n, n, k, 1.0f, a, k, b, k, 0.0f, out, n);
}


/**
 * Batched Split-K TN matrix multiplication C = A^T * B (optionally symmetrized as M + M^T)
 * where A and B are contiguous (k, n) matrices. Uses a single strided-batched GEMM so all
 * K-chunks execute concurrently across GPU cores.
 */
static int split_k_sgemm_tn(gdft_gpu_dev *dev, int64_t n, int64_t k, const gdft_gpu_buf *a_tn, const gdft_gpu_buf *b_tn,
    gdft_gpu_buf *out, int add_transpose, int ws_slot) {
    if (n <= 1024 && k >= 4 * n && k >= 2048) {
        int64_t nchunks = (k >= 32768) ? 20 : ((k >= 8192) ? 16 : 8);
        if (k / nchunks < 256)
            nchunks = k / 256;
        if (nchunks >= 2) {
            int64_t kc = k / nchunks;
            int64_t rem = k - nchunks * kc;
            gdft_gpu_buf *parts = NULL;
            size_t pbytes = (size_t)(nchunks * n * n) * sizeof(float);
            int rc = gdft_gpu_ensure_ws(dev, ws_slot, pbytes, &parts);
            if (rc != GDFT_GPU_OK)
                return rc;
            int64_t stride_ab = kc * n;
            rc = gdft_gpu_sgemm_strided_batched(dev, 1, 0, n, n, kc, 1.0f, a_tn, n, stride_ab, b_tn, n, stride_ab,
                0.0f, parts, n, n * n, nchunks);
            if (rc == GDFT_GPU_OK && rem > 0) {
                size_t rem_off = (size_t)(nchunks * kc * n) * sizeof(float);
                rc = gdft_gpu_sgemm_offset(
                    dev, 1, 0, n, n, rem, 1.0f, a_tn, rem_off, n, b_tn, rem_off, n, 1.0f, parts, 0, n);
            }
            if (rc == GDFT_GPU_OK) {
                dev->stats.kernel_launches++;
                rc = dev->ops->reduce_sum_sym(dev->ctx, n, nchunks, add_transpose, parts->handle, out->handle, dev->err,
                    sizeof(dev->err));
            }
            return rc;
        }
    }
    if (add_transpose) {
        gdft_gpu_buf *tmp = NULL;
        int rc = gdft_gpu_ensure_ws(dev, ws_slot, (size_t)(n * n) * sizeof(float), &tmp);
        if (rc != GDFT_GPU_OK)
            return rc;
        rc = gdft_gpu_sgemm(dev, 1, 0, n, n, k, 1.0f, a_tn, n, b_tn, n, 0.0f, tmp, n);
        if (rc == GDFT_GPU_OK) {
            dev->stats.kernel_launches++;
            rc = dev->ops->symmetrize_add_t(dev->ctx, n, tmp->handle, out->handle, dev->err, sizeof(dev->err));
        }
        return rc;
    }
    return gdft_gpu_sgemm(dev, 1, 0, n, n, k, 1.0f, a_tn, n, b_tn, n, 0.0f, out, n);
}

int gdft_gpu_df_j_f(gdft_gpu_dev *dev, int64_t naux, int64_t n, const gdft_gpu_buf *b_full, const gdft_gpu_buf *dens,
    gdft_gpu_buf *j_out, gdft_gpu_buf *scratch) {
    GDFT_SPAN_STAGE(sp, "gpu", "df_j");
    if (!dev || !b_full || !dens || !j_out || naux <= 0 || n <= 0)
        return GDFT_GPU_INVALID;
    int64_t nn = n * n;
    size_t need = (size_t)naux * sizeof(float);
    gdft_gpu_buf *v_buf = scratch;
    if (!v_buf || v_buf->bytes < need) {
        int rc = gdft_gpu_ensure_ws(dev, 0, need, &v_buf);
        if (rc != GDFT_GPU_OK)
            return rc;
    }
    uint64_t t0 = gdft_gpu_host_ns();
    int rc = gdft_gpu_sgemm(dev, 0, 0, naux, 1, nn, 1.0f, b_full, nn, dens, 1, 0.0f, v_buf, 1);
    if (rc == GDFT_GPU_OK)
        rc = gdft_gpu_sgemm(dev, 0, 0, 1, nn, naux, 1.0f, v_buf, naux, b_full, nn, 0.0f, j_out, nn);
    uint64_t dt = gdft_gpu_host_ns() - t0;
    gdft_gpu_prof_record(dev, GDFT_GPU_OP_DF_J, 4ULL * (uint64_t)naux * (uint64_t)nn,
        8ULL * (uint64_t)naux * (uint64_t)nn + 8ULL * (uint64_t)nn, dt, 0);
    return rc;
}

int gdft_gpu_df_k_f(gdft_gpu_dev *dev, int64_t naux, int64_t n, int64_t nocc, const gdft_gpu_buf *b_full,
    const gdft_gpu_buf *c_occ, gdft_gpu_buf *k_out, gdft_gpu_buf *scratch) {
    GDFT_SPAN_STAGE(sp, "gpu", "df_k");
    if (!dev || !b_full || !c_occ || !k_out || naux <= 0 || n <= 0 || nocc <= 0)
        return GDFT_GPU_INVALID;
    size_t w_bytes = (size_t)(naux * n * nocc) * sizeof(float);
    gdft_gpu_buf *w_buf = NULL, *wt_buf = NULL;
    int rc = GDFT_GPU_OK;
    if (scratch && scratch->bytes >= w_bytes) {
        w_buf = scratch;
    } else {
        rc = gdft_gpu_ensure_ws(dev, 0, w_bytes, &w_buf);
        if (rc != GDFT_GPU_OK)
            return rc;
    }
    rc = gdft_gpu_ensure_ws(dev, 1, w_bytes, &wt_buf);
    if (rc != GDFT_GPU_OK)
        return rc;
    uint64_t t0 = gdft_gpu_host_ns();
    int64_t p_blk = (n > 0) ? (20000 / n) : naux;
    if (p_blk < 1)
        p_blk = 1;
    if (p_blk > naux)
        p_blk = naux;
    for (int64_t p0 = 0; p0 < naux && rc == GDFT_GPU_OK; p0 += p_blk) {
        int64_t pc = naux - p0 < p_blk ? naux - p0 : p_blk;
        rc = gdft_gpu_sgemm_offset(dev, 0, 0, pc * n, nocc, n, 1.0f, b_full, (size_t)(p0 * n * n) * sizeof(float), n,
            c_occ, 0, nocc, 0.0f, w_buf, (size_t)(p0 * n * nocc) * sizeof(float), nocc);
    }
    if (rc == GDFT_GPU_OK) {
        dev->stats.kernel_launches++;
        rc = dev->ops->transpose_pin(
            dev->ctx, naux, n, nocc, w_buf->handle, wt_buf->handle, dev->err, sizeof(dev->err));
    }
    if (rc == GDFT_GPU_OK)
        rc = split_k_sgemm_tn(dev, n, naux * nocc, wt_buf, wt_buf, k_out, 0, 2);
    uint64_t dt = gdft_gpu_host_ns() - t0;
    gdft_gpu_prof_record(dev, GDFT_GPU_OP_DF_K, 4ULL * (uint64_t)naux * (uint64_t)n * (uint64_t)n * (uint64_t)nocc,
        4ULL * (uint64_t)naux * (uint64_t)n * (uint64_t)n + 12ULL * (uint64_t)naux * (uint64_t)n * (uint64_t)nocc, dt,
        0);
    return rc;
}

int gdft_gpu_df_tk_f(gdft_gpu_dev *dev, int64_t naux, int64_t n, int64_t k, int64_t cnt, const gdft_gpu_buf *b_full,
    const gdft_gpu_buf *left, const gdft_gpu_buf *right, gdft_gpu_buf *out_k, gdft_gpu_buf *scratch) {
    GDFT_SPAN_STAGE(sp, "gpu", "df_tk");
    if (!dev || !b_full || !left || !right || !out_k || naux <= 0 || n <= 0 || k <= 0 || cnt <= 0)
        return GDFT_GPU_INVALID;
    int64_t cb = cnt > 8 ? 8 : cnt;
    int64_t p_blk = (int64_t)((64ULL * 1024ULL * 1024ULL) / ((size_t)(n * cb * k) * sizeof(float)));
    if (p_blk < 1)
        p_blk = 1;
    if (p_blk > naux)
        p_blk = naux;
    size_t w_bytes = (size_t)(p_blk * n * k) * sizeof(float);
    size_t flat_bytes = (size_t)(p_blk * n * cb * k) * sizeof(float);
    size_t rpack_bytes = (size_t)(n * cb * k) * sizeof(float);
    size_t nn_bytes = (size_t)(n * n) * sizeof(float);

    gdft_gpu_buf *wl = NULL, *shr = NULL, *half = NULL, *flat = NULL, *rpack = NULL, *tmp_c = NULL, *r_slice = NULL;
    int rc = gdft_gpu_ensure_ws(dev, 0, w_bytes, &wl);
    if (rc == GDFT_GPU_OK)
        rc = gdft_gpu_ensure_ws(dev, 1, w_bytes, &shr);
    if (rc == GDFT_GPU_OK)
        rc = gdft_gpu_ensure_ws(dev, 2, w_bytes, &half);
    if (rc == GDFT_GPU_OK) {
        if (scratch && scratch->bytes >= flat_bytes)
            flat = scratch;
        else
            rc = gdft_gpu_ensure_ws(dev, 3, flat_bytes, &flat);
    }
    if (rc == GDFT_GPU_OK && cnt > 1)
        rc = gdft_gpu_ensure_ws(dev, 4, rpack_bytes, &rpack);
    if (rc == GDFT_GPU_OK && cnt > 1)
        rc = gdft_gpu_ensure_ws(dev, 5, nn_bytes, &tmp_c);
    if (rc == GDFT_GPU_OK && cnt > 1)
        rc = gdft_gpu_ensure_ws(dev, 7, rpack_bytes, &r_slice);
    if (rc != GDFT_GPU_OK)
        return rc;

    uint64_t t0 = gdft_gpu_host_ns();
    for (int64_t p0 = 0; p0 < naux && rc == GDFT_GPU_OK; p0 += p_blk) {
        int64_t pc = naux - p0 < p_blk ? naux - p0 : p_blk;
        int64_t cols = pc * k;
        float beta = (p0 == 0) ? 0.0f : 1.0f;
        size_t boff = (size_t)(p0 * n * n) * sizeof(float);
        rc = gdft_gpu_sgemm_offset(dev, 0, 0, pc * n, k, n, 1.0f, b_full, boff, n, left, 0, k, 0.0f, wl, 0, k);
        if (rc == GDFT_GPU_OK) {
            dev->stats.kernel_launches++;
            rc = dev->ops->transpose_pni(dev->ctx, pc, n, k, wl->handle, shr->handle, dev->err, sizeof(dev->err));
        }
        if (rc == GDFT_GPU_OK && cnt == 1) {
            rc = gdft_gpu_sgemm_offset(dev, 0, 0, pc * n, k, n, 1.0f, b_full, boff, n, right, 0, k, 0.0f, wl, 0, k);
            if (rc == GDFT_GPU_OK) {
                dev->stats.kernel_launches++;
                rc = dev->ops->transpose_pni(dev->ctx, pc, n, k, wl->handle, half->handle, dev->err, sizeof(dev->err));
            }
            if (rc == GDFT_GPU_OK)
                rc = gdft_gpu_sgemm(dev, 0, 1, n, n, cols, 1.0f, shr, cols, half, cols, beta, out_k, n);
        } else if (rc == GDFT_GPU_OK) {
            for (int64_t c0 = 0; c0 < cnt && rc == GDFT_GPU_OK; c0 += cb) {
                int64_t cw = cnt - c0 < cb ? cnt - c0 : cb;
                int64_t cwk = cw * k;
                size_t slice_bytes = (size_t)(cw * n * k) * sizeof(float);
                rc = dev->ops->copy_offset(dev->ctx, r_slice->handle, 0, right->handle,
                    (size_t)(c0 * n * k) * sizeof(float), slice_bytes, dev->err, sizeof(dev->err));
                if (rc == GDFT_GPU_OK) {
                    dev->stats.kernel_launches++;
                    rc = dev->ops->pack_r_batch(
                        dev->ctx, cw, n, k, r_slice->handle, rpack->handle, dev->err, sizeof(dev->err));
                }
                if (rc == GDFT_GPU_OK) {
                    rc = gdft_gpu_sgemm_offset(
                        dev, 0, 0, pc * n, cwk, n, 1.0f, b_full, boff, n, rpack, 0, cwk, 0.0f, flat, 0, cwk);
                }
                for (int64_t cl = 0; cl < cw && rc == GDFT_GPU_OK; cl++) {
                    dev->stats.kernel_launches++;
                    rc = dev->ops->unpack_half_batch(
                        dev->ctx, pc, n, cw, k, cl, flat->handle, half->handle, dev->err, sizeof(dev->err));
                    if (rc == GDFT_GPU_OK) {
                        size_t dst_off = (size_t)((c0 + cl) * n * n) * sizeof(float);
                        if (beta != 0.0f) {
                            rc = dev->ops->copy_offset(
                                dev->ctx, tmp_c->handle, 0, out_k->handle, dst_off, nn_bytes, dev->err,
                                sizeof(dev->err));
                        }
                        if (rc == GDFT_GPU_OK)
                            rc = gdft_gpu_sgemm(dev, 0, 1, n, n, cols, 1.0f, shr, cols, half, cols, beta, tmp_c, n);
                        if (rc == GDFT_GPU_OK) {
                            rc = dev->ops->copy_offset(
                                dev->ctx, out_k->handle, dst_off, tmp_c->handle, 0, nn_bytes, dev->err,
                                sizeof(dev->err));
                        }
                    }
                }
            }
        }
    }
    uint64_t dt = gdft_gpu_host_ns() - t0;
    uint64_t fl = (2ULL + 4ULL * (uint64_t)cnt) * (uint64_t)naux * (uint64_t)n * (uint64_t)n * (uint64_t)k;
    uint64_t by = 4ULL * ((uint64_t)naux * (uint64_t)n * (uint64_t)n * (1ULL + (uint64_t)((cnt + cb - 1) / cb))
        + (uint64_t)cnt * (uint64_t)n * (uint64_t)n);
    gdft_gpu_prof_record(dev, GDFT_GPU_OP_DF_TK, fl, by, dt, 0);
    return rc;
}

int gdft_gpu_mp2_e2_f(gdft_gpu_dev *dev, int64_t naux, int64_t nocc, int64_t nvirt, const gdft_gpu_buf *b_ov,
    const gdft_gpu_buf *eps_occ, const gdft_gpu_buf *eps_virt, gdft_gpu_buf *scratch, double *out_e_os,
    double *out_e_ss) {
    GDFT_SPAN_STAGE(sp, "gpu", "mp2_e2");
    if (!dev || !b_ov || !eps_occ || !eps_virt || !out_e_os || !out_e_ss || naux <= 0 || nocc <= 0 || nvirt <= 0)
        return GDFT_GPU_INVALID;
    int64_t vv = nvirt * nvirt;
    int64_t npairs_tot = nocc * (nocc + 1) / 2;
    size_t bt_bytes = (size_t)(nocc * nvirt * naux) * sizeof(float);

    /* Choose occupied block size targeting ~64-96 MB GEMM tile for peak MPS/cuBLAS throughput */
    int64_t blk = 8;
    if (blk > nocc)
        blk = nocc;
    while (blk > 1 && (size_t)(blk * blk) * (size_t)vv * sizeof(float) > 96ULL * 1024ULL * 1024ULL)
        blk--;

    size_t k_bytes = (size_t)(blk * blk) * (size_t)vv * sizeof(float);
    size_t pair_out_bytes = (size_t)npairs_tot * sizeof(float);
    gdft_gpu_buf *k_buf = NULL, *bt_buf = NULL, *os_buf = NULL, *ss_buf = NULL;
    int rc = GDFT_GPU_OK;
    if (scratch && scratch->bytes >= k_bytes) {
        k_buf = scratch;
    } else {
        rc = gdft_gpu_ensure_ws(dev, 0, k_bytes, &k_buf);
        if (rc != GDFT_GPU_OK)
            return rc;
    }
    rc = gdft_gpu_ensure_ws(dev, 1, bt_bytes, &bt_buf);
    if (rc == GDFT_GPU_OK)
        rc = gdft_gpu_ensure_ws(dev, 2, pair_out_bytes, &os_buf);
    if (rc == GDFT_GPU_OK)
        rc = gdft_gpu_ensure_ws(dev, 3, pair_out_bytes, &ss_buf);
    if (rc != GDFT_GPU_OK)
        return rc;

    uint64_t t0 = gdft_gpu_host_ns();
    dev->stats.kernel_launches++;
    rc = dev->ops->transpose_onv(dev->ctx, nocc, naux, nvirt, b_ov->handle, bt_buf->handle, dev->err, sizeof(dev->err));

    int64_t pair_off = 0;
    for (int64_t i0 = 0; i0 < nocc && rc == GDFT_GPU_OK; i0 += blk) {
        int64_t bi = nocc - i0 < blk ? nocc - i0 : blk;
        size_t a_off = (size_t)(i0 * nvirt * naux) * sizeof(float);
        for (int64_t j0 = i0; j0 < nocc && rc == GDFT_GPU_OK; j0 += blk) {
            int64_t bj = nocc - j0 < blk ? nocc - j0 : blk;
            size_t b_off = (size_t)(j0 * nvirt * naux) * sizeof(float);
            rc = gdft_gpu_sgemm_offset(dev, 0, 1, bi * nvirt, bj * nvirt, naux, 1.0f, bt_buf, a_off, naux, bt_buf,
                b_off, naux, 0.0f, k_buf, 0, bj * nvirt);
            if (rc == GDFT_GPU_OK) {
                dev->stats.kernel_launches++;
                rc = dev->ops->mp2_e2_block(dev->ctx, i0, bi, j0, bj, nvirt, k_buf->handle, eps_occ->handle,
                    eps_virt->handle, os_buf->handle, ss_buf->handle, pair_off, dev->err, sizeof(dev->err));
            }
            pair_off += (i0 == j0) ? (bi * (bi + 1) / 2) : (bi * bj);
        }
    }

    /* Single final sync and tiny host reduction in double precision */
    float *h_os = NULL, *h_ss = NULL;
    if (rc == GDFT_GPU_OK) {
        h_os = (float *)malloc(pair_out_bytes);
        h_ss = (float *)malloc(pair_out_bytes);
        if (!h_os || !h_ss)
            rc = GDFT_GPU_OOM;
    }
    uint64_t gpu_ns = 0;
    if (rc == GDFT_GPU_OK) {
        uint64_t ns1 = 0, ns2 = 0;
        rc = dev->ops->download(dev->ctx, h_os, os_buf->handle, pair_out_bytes, &ns1, dev->err, sizeof(dev->err));
        if (rc == GDFT_GPU_OK)
            rc = dev->ops->download(dev->ctx, h_ss, ss_buf->handle, pair_out_bytes, &ns2, dev->err, sizeof(dev->err));
        gpu_ns = ns1 + ns2;
        dev->stats.gpu_time_ns += gpu_ns;
        dev->stats.d2h_bytes += 2 * pair_out_bytes;
    }
    /* double API energy accumulator matching src/drv/mp2/mp2.c */
    double tot_os = 0.0, tot_ss = 0.0;
    if (rc == GDFT_GPU_OK) {
        for (int64_t p = 0; p < npairs_tot; p++) {
            tot_os += (double)h_os[p];
            tot_ss += (double)h_ss[p];
        }
    }
    free(h_os);
    free(h_ss);

    uint64_t dt = gdft_gpu_host_ns() - t0;
    gdft_gpu_prof_record(dev, GDFT_GPU_OP_MP2_E2,
        (uint64_t)npairs_tot * (2ULL * (uint64_t)vv * (uint64_t)naux + 8ULL * (uint64_t)vv),
        4ULL * (uint64_t)npairs_tot * (uint64_t)vv, dt, gpu_ns);
    *out_e_os = tot_os;
    *out_e_ss = tot_ss;
    return rc;
}

int gdft_gpu_mp2_pair_f(gdft_gpu_dev *dev, int64_t naux, int64_t nocc, int64_t nvirt, int64_t i0, int64_t bi,
    int64_t j0, int64_t bj, const gdft_gpu_buf *b_ov, const gdft_gpu_buf *eps_occ, const gdft_gpu_buf *eps_virt,
    gdft_gpu_buf *t_out, gdft_gpu_buf *ttilde_out, gdft_gpu_buf *scratch) {
    GDFT_SPAN_STAGE(sp, "gpu", "mp2_pair");
    if (!dev || !b_ov || !eps_occ || !eps_virt || !t_out || naux <= 0 || nocc <= 0 || nvirt <= 0 || i0 < 0 || bi <= 0
        || j0 < 0 || bj <= 0 || i0 + bi > nocc || j0 + bj > nocc)
        return GDFT_GPU_INVALID;
    size_t bt_bytes = (size_t)(nocc * nvirt * naux) * sizeof(float);
    size_t k_bytes = (size_t)(bi * nvirt * bj * nvirt) * sizeof(float);
    gdft_gpu_buf *bt_buf = NULL, *k_buf = NULL;
    int rc = gdft_gpu_ensure_ws(dev, 1, bt_bytes, &bt_buf);
    if (rc == GDFT_GPU_OK) {
        if (scratch && scratch->bytes >= k_bytes)
            k_buf = scratch;
        else
            rc = gdft_gpu_ensure_ws(dev, 0, k_bytes, &k_buf);
    }
    if (rc != GDFT_GPU_OK)
        return rc;
    dev->stats.kernel_launches++;
    rc = dev->ops->transpose_onv(dev->ctx, nocc, naux, nvirt, b_ov->handle, bt_buf->handle, dev->err, sizeof(dev->err));
    if (rc == GDFT_GPU_OK) {
        rc = gdft_gpu_sgemm_offset(dev, 0, 1, bi * nvirt, bj * nvirt, naux, 1.0f, bt_buf,
            (size_t)(i0 * nvirt * naux) * sizeof(float), naux, bt_buf, (size_t)(j0 * nvirt * naux) * sizeof(float),
            naux, 0.0f, k_buf, 0, bj * nvirt);
    }
    if (rc == GDFT_GPU_OK) {
        dev->stats.kernel_launches++;
        rc = dev->ops->mp2_pair_amp(dev->ctx, i0, bi, j0, bj, nvirt, k_buf->handle, eps_occ->handle, eps_virt->handle,
            t_out->handle, ttilde_out ? ttilde_out->handle : NULL, dev->err, sizeof(dev->err));
    }
    return rc;
}

int gdft_gpu_mp2_pdm_f(gdft_gpu_dev *dev, int64_t naux, int64_t nocc, int64_t nvirt, const gdft_gpu_buf *b_ov,
    const gdft_gpu_buf *eps_occ, const gdft_gpu_buf *eps_virt, gdft_gpu_buf *p_oo_out, gdft_gpu_buf *p_vv_out,
    gdft_gpu_buf *gamma_out, gdft_gpu_buf *scratch) {
    GDFT_SPAN_STAGE(sp, "gpu", "mp2_pdm");
    if (!dev || !b_ov || !eps_occ || !eps_virt || !p_oo_out || !p_vv_out || !gamma_out || naux <= 0 || nocc <= 0
        || nvirt <= 0)
        return GDFT_GPU_INVALID;
    int64_t vv = nvirt * nvirt;
    int64_t ov = nocc * nvirt;
    size_t bt_bytes = (size_t)(ov * naux) * sizeof(float);
    size_t all_bytes = (size_t)ov * (size_t)ov * sizeof(float);
    size_t cap_bytes = (size_t)512u * 1024u * 1024u;
    if (dev->info.max_buffer_bytes > 0 && dev->info.max_buffer_bytes / 4 < cap_bytes)
        cap_bytes = (size_t)(dev->info.max_buffer_bytes / 4);

    gdft_gpu_buf *bt_buf = NULL;
    int rc = gdft_gpu_ensure_ws(dev, 1, bt_bytes, &bt_buf);
    if (rc != GDFT_GPU_OK)
        return rc;

    uint64_t t0 = gdft_gpu_host_ns();
    dev->stats.kernel_launches++;
    rc = dev->ops->transpose_onv(dev->ctx, nocc, naux, nvirt, b_ov->handle, bt_buf->handle, dev->err, sizeof(dev->err));

    if (rc == GDFT_GPU_OK && all_bytes <= cap_bytes) {
        /* Fast unordered (i <= j) pair-symmetric path: 2x fewer K GEMMs, large blocked tiles,
         * and single batched/split-K GEMMs for P_vv, P_oo, and Gamma. */
        int64_t blk = 8;
        if (blk > nocc)
            blk = nocc;
        while (blk > 1 && (size_t)(blk * blk) * (size_t)vv * sizeof(float) > 96ULL * 1024ULL * 1024ULL)
            blk--;
        size_t k_bytes = (size_t)(blk * blk) * (size_t)vv * sizeof(float);
        size_t gam_bytes = (size_t)(naux * ov) * sizeof(float);
        gdft_gpu_buf *k_buf = NULL, *t_all = NULL, *tt_all = NULL, *gam_raw = NULL;
        if (scratch && scratch->bytes >= k_bytes)
            k_buf = scratch;
        else
            rc = gdft_gpu_ensure_ws(dev, 0, k_bytes, &k_buf);
        if (rc == GDFT_GPU_OK)
            rc = gdft_gpu_ensure_ws(dev, 2, all_bytes, &t_all);
        if (rc == GDFT_GPU_OK)
            rc = gdft_gpu_ensure_ws(dev, 3, all_bytes, &tt_all);
        if (rc == GDFT_GPU_OK)
            rc = gdft_gpu_ensure_ws(dev, 4, gam_bytes, &gam_raw);

        for (int64_t i0 = 0; i0 < nocc && rc == GDFT_GPU_OK; i0 += blk) {
            int64_t bi = nocc - i0 < blk ? nocc - i0 : blk;
            size_t a_off = (size_t)(i0 * nvirt * naux) * sizeof(float);
            for (int64_t j0 = i0; j0 < nocc && rc == GDFT_GPU_OK; j0 += blk) {
                int64_t bj = nocc - j0 < blk ? nocc - j0 : blk;
                size_t b_off = (size_t)(j0 * nvirt * naux) * sizeof(float);
                rc = gdft_gpu_sgemm_offset(dev, 0, 1, bi * nvirt, bj * nvirt, naux, 1.0f, bt_buf, a_off, naux, bt_buf,
                    b_off, naux, 0.0f, k_buf, 0, bj * nvirt);
                if (rc == GDFT_GPU_OK) {
                    dev->stats.kernel_launches++;
                    rc = dev->ops->mp2_pair_amp_sym(dev->ctx, i0, bi, j0, bj, nocc, nvirt, k_buf->handle,
                        eps_occ->handle, eps_virt->handle, t_all->handle, tt_all->handle, dev->err, sizeof(dev->err));
                }
            }
        }
        /* P_vv = 2 * TT_all^T * T_all with layout (nocc*nvirt*nocc, nvirt) */
        if (rc == GDFT_GPU_OK)
            rc = split_k_sgemm_tn(dev, nvirt, nocc * ov, tt_all, t_all, p_vv_out, 0, 5);
        if (rc == GDFT_GPU_OK)
            rc = gdft_gpu_scale(dev, vv, 2.0f, p_vv_out);
        /* P_oo = -2 * TT_all * T_all^T with layout (nocc, nocc*nvirt*nvirt), exact j <= k symmetry */
        if (rc == GDFT_GPU_OK) {
            dev->stats.kernel_launches++;
            rc = dev->ops->sym_dot_rows(dev->ctx, nocc, nocc * vv, -2.0f, tt_all->handle, t_all->handle,
                p_oo_out->handle, dev->err, sizeof(dev->err));
        }
        /* Gamma_raw (naux, nocc*nvirt) = bt_buf^T (naux, ov) * TT_all (ov, ov), then transpose (P, i, b) -> (i, P, b) */
        if (rc == GDFT_GPU_OK)
            rc = gdft_gpu_sgemm(dev, 1, 0, naux, ov, ov, 1.0f, bt_buf, naux, tt_all, ov, 0.0f, gam_raw, ov);
        if (rc == GDFT_GPU_OK) {
            dev->stats.kernel_launches++;
            rc = dev->ops->transpose_pni(
                dev->ctx, naux, nocc, nvirt, gam_raw->handle, gamma_out->handle, dev->err, sizeof(dev->err));
        }
    } else if (rc == GDFT_GPU_OK) {
        /* Streaming fallback for very large (nocc*nvirt)^2 exceeding workspace cap */
        size_t slab_bytes = (size_t)(ov * nvirt) * sizeof(float);
        gdft_gpu_buf *k_buf = NULL, *t_buf = NULL, *tt_buf = NULL, *gam_i = NULL;
        if (scratch && scratch->bytes >= slab_bytes)
            k_buf = scratch;
        else
            rc = gdft_gpu_ensure_ws(dev, 0, slab_bytes, &k_buf);
        if (rc == GDFT_GPU_OK)
            rc = gdft_gpu_ensure_ws(dev, 2, slab_bytes, &t_buf);
        if (rc == GDFT_GPU_OK)
            rc = gdft_gpu_ensure_ws(dev, 3, slab_bytes, &tt_buf);
        if (rc == GDFT_GPU_OK)
            rc = gdft_gpu_ensure_ws(dev, 4, (size_t)(naux * nvirt) * sizeof(float), &gam_i);
        for (int64_t i = 0; i < nocc && rc == GDFT_GPU_OK; i++) {
            float beta = (i == 0) ? 0.0f : 1.0f;
            rc = gdft_gpu_sgemm_offset(dev, 0, 1, ov, nvirt, naux, 1.0f, bt_buf, 0, naux, bt_buf,
                (size_t)(i * nvirt * naux) * sizeof(float), naux, 0.0f, k_buf, 0, nvirt);
            if (rc == GDFT_GPU_OK) {
                dev->stats.kernel_launches++;
                rc = dev->ops->mp2_pair_amp(dev->ctx, 0, nocc, i, 1, nvirt, k_buf->handle, eps_occ->handle,
                    eps_virt->handle, t_buf->handle, tt_buf->handle, dev->err, sizeof(dev->err));
            }
            if (rc == GDFT_GPU_OK)
                rc = gdft_gpu_sgemm(
                    dev, 1, 0, nvirt, nvirt, ov, 2.0f, tt_buf, nvirt, t_buf, nvirt, beta, p_vv_out, nvirt);
            if (rc == GDFT_GPU_OK)
                rc = gdft_gpu_sgemm(dev, 0, 1, nocc, nocc, vv, -2.0f, tt_buf, vv, t_buf, vv, beta, p_oo_out, nocc);
            if (rc == GDFT_GPU_OK)
                rc = gdft_gpu_sgemm(dev, 1, 0, naux, nvirt, ov, 1.0f, bt_buf, naux, tt_buf, nvirt, 0.0f, gam_i, nvirt);
            if (rc == GDFT_GPU_OK) {
                rc = dev->ops->copy_offset(dev->ctx, gamma_out->handle, (size_t)(i * naux * nvirt) * sizeof(float),
                    gam_i->handle, 0, (size_t)(naux * nvirt) * sizeof(float), dev->err, sizeof(dev->err));
            }
        }
    }
    uint64_t dt = gdft_gpu_host_ns() - t0;
    uint64_t fl = (uint64_t)nocc
        * (3ULL * (uint64_t)ov * (uint64_t)nvirt * (uint64_t)naux + 2ULL * (uint64_t)nvirt * (uint64_t)vv * (uint64_t)nocc
            + 2ULL * (uint64_t)nocc * (uint64_t)nocc * (uint64_t)vv);
    gdft_gpu_prof_record(dev, GDFT_GPU_OP_MP2_PDM, fl, 4ULL * (uint64_t)nocc * (uint64_t)ov * (uint64_t)nvirt, dt, 0);
    return rc;
}

int gdft_gpu_xc_rho_f(gdft_gpu_dev *dev, int64_t n, int64_t np, int is_gga, const gdft_gpu_buf *phi,
    const gdft_gpu_buf *dphi_x, const gdft_gpu_buf *dphi_y, const gdft_gpu_buf *dphi_z, const gdft_gpu_buf *dens,
    gdft_gpu_buf *rho_out, gdft_gpu_buf *grad_out, gdft_gpu_buf *scratch) {
    GDFT_SPAN_STAGE(sp, "gpu", "xc_rho");
    if (!dev || !phi || !dens || !rho_out || n <= 0 || np <= 0)
        return GDFT_GPU_INVALID;
    if (is_gga && (!dphi_x || !dphi_y || !dphi_z || !grad_out))
        return GDFT_GPU_INVALID;
    size_t x_bytes = (size_t)(n * np) * sizeof(float);
    gdft_gpu_buf *x_buf = scratch;
    if (!x_buf || x_buf->bytes < x_bytes) {
        int rc = gdft_gpu_ensure_ws(dev, 0, x_bytes, &x_buf);
        if (rc != GDFT_GPU_OK)
            return rc;
    }
    uint64_t t0 = gdft_gpu_host_ns();
    int rc = gdft_gpu_sgemm(dev, 0, 0, n, np, n, 1.0f, dens, n, phi, np, 0.0f, x_buf, np);
    if (rc == GDFT_GPU_OK) {
        dev->stats.kernel_launches++;
        rc = dev->ops->xc_rho_grad(dev->ctx, n, np, is_gga, phi->handle, dphi_x ? dphi_x->handle : NULL,
            dphi_y ? dphi_y->handle : NULL, dphi_z ? dphi_z->handle : NULL, x_buf->handle, rho_out->handle,
            grad_out ? grad_out->handle : NULL, dev->err, sizeof(dev->err));
    }
    uint64_t dt = gdft_gpu_host_ns() - t0;
    gdft_gpu_prof_record(dev, GDFT_GPU_OP_XC_RHO,
        2ULL * (uint64_t)n * (uint64_t)n * (uint64_t)np + (is_gga ? 8ULL : 2ULL) * (uint64_t)n * (uint64_t)np,
        4ULL * ((uint64_t)n * (uint64_t)n + (is_gga ? 6ULL : 3ULL) * (uint64_t)n * (uint64_t)np), dt, 0);
    return rc;
}

int gdft_gpu_xc_vxc_f(gdft_gpu_dev *dev, int64_t n, int64_t np, int is_gga, const gdft_gpu_buf *phi,
    const gdft_gpu_buf *dphi_x, const gdft_gpu_buf *dphi_y, const gdft_gpu_buf *dphi_z, const gdft_gpu_buf *w_rho,
    const gdft_gpu_buf *w_gx, const gdft_gpu_buf *w_gy, const gdft_gpu_buf *w_gz, gdft_gpu_buf *vxc_out,
    gdft_gpu_buf *scratch) {
    GDFT_SPAN_STAGE(sp, "gpu", "xc_vxc");
    if (!dev || !phi || !w_rho || !vxc_out || n <= 0 || np <= 0)
        return GDFT_GPU_INVALID;
    if (is_gga && (!dphi_x || !dphi_y || !dphi_z || !w_gx || !w_gy || !w_gz))
        return GDFT_GPU_INVALID;
    size_t w_bytes = (size_t)(n * np) * sizeof(float);
    gdft_gpu_buf *wphi = scratch;
    if (!wphi || wphi->bytes < w_bytes) {
        int rc = gdft_gpu_ensure_ws(dev, 0, w_bytes, &wphi);
        if (rc != GDFT_GPU_OK)
            return rc;
    }
    uint64_t t0 = gdft_gpu_host_ns();
    int rc = GDFT_GPU_OK;
    if (n <= 1024 && np >= 4 * n && np >= 2048) {
        gdft_gpu_buf *phi_t = NULL;
        rc = gdft_gpu_ensure_ws(dev, 2, w_bytes, &phi_t);
        if (rc == GDFT_GPU_OK) {
            dev->stats.kernel_launches++;
            rc = dev->ops->xc_weight_phi_t(dev->ctx, n, np, is_gga, phi->handle, dphi_x ? dphi_x->handle : NULL,
                dphi_y ? dphi_y->handle : NULL, dphi_z ? dphi_z->handle : NULL, w_rho->handle,
                w_gx ? w_gx->handle : NULL, w_gy ? w_gy->handle : NULL, w_gz ? w_gz->handle : NULL, phi_t->handle,
                wphi->handle, dev->err, sizeof(dev->err));
        }
        if (rc == GDFT_GPU_OK)
            rc = split_k_sgemm_tn(dev, n, np, phi_t, wphi, vxc_out, is_gga ? 1 : 0, 1);
    } else {
        dev->stats.kernel_launches++;
        rc = dev->ops->xc_weight_phi(dev->ctx, n, np, is_gga, phi->handle, dphi_x ? dphi_x->handle : NULL,
            dphi_y ? dphi_y->handle : NULL, dphi_z ? dphi_z->handle : NULL, w_rho->handle, w_gx ? w_gx->handle : NULL,
            w_gy ? w_gy->handle : NULL, w_gz ? w_gz->handle : NULL, wphi->handle, dev->err, sizeof(dev->err));
        if (rc == GDFT_GPU_OK)
            rc = split_k_sgemm_nt(dev, n, np, phi, wphi, vxc_out, is_gga ? 1 : 0, 1);
    }
    uint64_t dt = gdft_gpu_host_ns() - t0;
    gdft_gpu_prof_record(dev, GDFT_GPU_OP_XC_VXC,
        2ULL * (uint64_t)n * (uint64_t)n * (uint64_t)np + (is_gga ? 8ULL : 1ULL) * (uint64_t)n * (uint64_t)np,
        4ULL * ((uint64_t)n * (uint64_t)n + (is_gga ? 6ULL : 3ULL) * (uint64_t)n * (uint64_t)np), dt, 0);
    return rc;
}

/**
 * Solve small dense linear system A * X = B (size m x m, rhs cnt) via Gaussian elimination
 * with partial pivoting in double precision (mirrors src/drv/hess/cphf.c reduced system).
 */
static int solve_small_linear_d(int64_t m, int64_t cnt, double *a, double *b) {
    for (int64_t k = 0; k < m; k++) {
        int64_t piv = k;
        /* double precision for small Krylov reduced system matching cphf.c */
        double best = fabs(a[k * m + k]);
        for (int64_t i = k + 1; i < m; i++) {
            double v = fabs(a[i * m + k]);
            if (v > best) {
                best = v;
                piv = i;
            }
        }
        if (best < 1e-14)
            return -1;
        if (piv != k) {
            for (int64_t j = k; j < m; j++) {
                double t = a[k * m + j];
                a[k * m + j] = a[piv * m + j];
                a[piv * m + j] = t;
            }
            for (int64_t r = 0; r < cnt; r++) {
                double t = b[k * cnt + r];
                b[k * cnt + r] = b[piv * cnt + r];
                b[piv * cnt + r] = t;
            }
        }
        double diag = a[k * m + k];
        for (int64_t i = k + 1; i < m; i++) {
            double f = a[i * m + k] / diag;
            a[i * m + k] = 0.0;
            for (int64_t j = k + 1; j < m; j++)
                a[i * m + j] -= f * a[k * m + j];
            for (int64_t r = 0; r < cnt; r++)
                b[i * cnt + r] -= f * b[k * cnt + r];
        }
    }
    for (int64_t i = m - 1; i >= 0; i--) {
        double diag = a[i * m + i];
        for (int64_t r = 0; r < cnt; r++) {
            double s = b[i * cnt + r];
            for (int64_t j = i + 1; j < m; j++)
                s -= a[i * m + j] * b[j * cnt + r];
            b[i * cnt + r] = s / diag;
        }
    }
    return 0;
}

int gdft_gpu_mo_df_build_f(gdft_gpu_dev *dev, int64_t naux, int64_t n, int64_t nocc, int64_t nvirt,
    const gdft_gpu_buf *b_jkfit, const gdft_gpu_buf *c_occ, const gdft_gpu_buf *c_virt, gdft_gpu_buf *b_oo_out,
    gdft_gpu_buf *b_ov_out, gdft_gpu_buf *scratch) {
    GDFT_SPAN_STAGE(sp, "gpu", "mo_df_build");
    if (!dev || !b_jkfit || !c_occ || !c_virt || !b_oo_out || !b_ov_out || naux <= 0 || n <= 0 || nocc <= 0
        || nvirt <= 0)
        return GDFT_GPU_INVALID;
    int64_t p_blk = (int64_t)((64ULL * 1024ULL * 1024ULL) / ((size_t)(n * nocc) * sizeof(float)));
    if (p_blk < 1)
        p_blk = 1;
    if (p_blk > naux)
        p_blk = naux;
    size_t half_bytes = (size_t)(p_blk * n * nocc) * sizeof(float);
    gdft_gpu_buf *half = NULL, *half_t = NULL;
    int rc = GDFT_GPU_OK;
    if (scratch && scratch->bytes >= half_bytes)
        half = scratch;
    else
        rc = gdft_gpu_ensure_ws(dev, 0, half_bytes, &half);
    if (rc == GDFT_GPU_OK)
        rc = gdft_gpu_ensure_ws(dev, 1, half_bytes, &half_t);
    for (int64_t p0 = 0; p0 < naux && rc == GDFT_GPU_OK; p0 += p_blk) {
        int64_t pc = naux - p0 < p_blk ? naux - p0 : p_blk;
        size_t boff = (size_t)(p0 * n * n) * sizeof(float);
        rc = gdft_gpu_sgemm_offset(dev, 0, 0, pc * n, nocc, n, 1.0f, b_jkfit, boff, n, c_occ, 0, nocc, 0.0f, half, 0,
            nocc);
        if (rc == GDFT_GPU_OK) {
            dev->stats.kernel_launches++;
            rc = dev->ops->transpose_pin(
                dev->ctx, pc, n, nocc, half->handle, half_t->handle, dev->err, sizeof(dev->err));
        }
        if (rc == GDFT_GPU_OK) {
            rc = gdft_gpu_sgemm_offset(dev, 0, 0, pc * nocc, nocc, n, 1.0f, half_t, 0, n, c_occ, 0, nocc, 0.0f,
                b_oo_out, (size_t)(p0 * nocc * nocc) * sizeof(float), nocc);
        }
        if (rc == GDFT_GPU_OK) {
            rc = gdft_gpu_sgemm_offset(dev, 0, 0, pc * nocc, nvirt, n, 1.0f, half_t, 0, n, c_virt, 0, nvirt, 0.0f,
                b_ov_out, (size_t)(p0 * nocc * nvirt) * sizeof(float), nvirt);
        }
    }
    return rc;
}

int gdft_gpu_td_apply_mo_f(gdft_gpu_dev *dev, int64_t naux, int64_t n, int64_t nocc, int64_t nvirt, int64_t cnt,
    float exx, int triplet, int paired, const gdft_gpu_buf *b_jkfit, const gdft_gpu_buf *b_oo, const gdft_gpu_buf *b_ov,
    const gdft_gpu_buf *c_virt, const gdft_gpu_buf *eps_occ, const gdft_gpu_buf *eps_virt, const gdft_gpu_buf *trial_x,
    gdft_gpu_buf *out_apb, gdft_gpu_buf *out_amb, gdft_gpu_buf *scratch) {
    GDFT_SPAN_STAGE(sp, "gpu", "td_apply_mo");
    if (!dev || !b_jkfit || !b_oo || !b_ov || !c_virt || !eps_occ || !eps_virt || !trial_x || !out_apb || naux <= 0
        || n <= 0 || nocc <= 0 || nvirt <= 0 || cnt <= 0)
        return GDFT_GPU_INVALID;
    int64_t dim = nocc * nvirt;
    int64_t lo = cnt * nocc;
    int64_t lon = lo * n;
    int64_t nn = n * n;
    size_t cdim_bytes = (size_t)(cnt * dim) * sizeof(float);
    uint64_t t0 = gdft_gpu_host_ns();

    gdft_gpu_buf *j_mo = NULL, *ka_mo = NULL, *kb_mo = NULL;
    int rc = GDFT_GPU_OK;
    if (!triplet) {
        gdft_gpu_buf *v_aux = NULL;
        rc = gdft_gpu_ensure_ws(dev, 0, cdim_bytes, &j_mo);
        if (rc == GDFT_GPU_OK)
            rc = gdft_gpu_ensure_ws(dev, 3, (size_t)(naux * cnt) * sizeof(float), &v_aux);
        if (rc == GDFT_GPU_OK)
            rc = gdft_gpu_sgemm(dev, 0, 1, naux, cnt, dim, 1.0f, b_ov, dim, trial_x, dim, 0.0f, v_aux, cnt);
        if (rc == GDFT_GPU_OK) {
            float jf = paired ? 4.0f : 2.0f;
            rc = gdft_gpu_sgemm(dev, 1, 0, cnt, dim, naux, jf, v_aux, cnt, b_ov, dim, 0.0f, j_mo, dim);
        }
    }

    if (rc == GDFT_GPU_OK && exx != 0.0f) {
        /* MO-hybrid T1 (A-exchange): W_p = B_oo^p * (X * C_v^T), V = sum_p W_p * B^p, K_A = V * C_v */
        size_t lon_bytes = (size_t)lon * sizeof(float);
        int64_t p_blk = naux;
        if ((size_t)naux * lon_bytes > 128ULL * 1024ULL * 1024ULL) {
            p_blk = (int64_t)((64ULL * 1024ULL * 1024ULL) / lon_bytes);
            if (p_blk < 1)
                p_blk = 1;
        }
        size_t wblk_bytes = (size_t)p_blk * lon_bytes;
        gdft_gpu_buf *left = NULL, *left_t = NULL, *w_blk = NULL, *v_blk = NULL, *v_acc = NULL, *ka_t = NULL;
        gdft_gpu_buf *b_slice = NULL;
        rc = gdft_gpu_ensure_ws(dev, 1, cdim_bytes, &ka_mo);
        if (rc == GDFT_GPU_OK)
            rc = gdft_gpu_ensure_ws(dev, 3, lon_bytes, &left);
        if (rc == GDFT_GPU_OK && cnt > 1)
            rc = gdft_gpu_ensure_ws(dev, 4, lon_bytes, &left_t);
        if (rc == GDFT_GPU_OK) {
            if (scratch && scratch->bytes >= wblk_bytes)
                w_blk = scratch;
            else
                rc = gdft_gpu_ensure_ws(dev, 5, wblk_bytes, &w_blk);
        }
        if (rc == GDFT_GPU_OK)
            rc = gdft_gpu_ensure_ws(dev, 6, wblk_bytes, &v_blk);
        if (rc == GDFT_GPU_OK)
            rc = gdft_gpu_ensure_ws(dev, 7, lon_bytes, &v_acc);
        if (rc == GDFT_GPU_OK && cnt > 1)
            rc = gdft_gpu_ensure_ws(dev, 8, cdim_bytes, &ka_t);
        if (rc == GDFT_GPU_OK && p_blk < naux)
            rc = gdft_gpu_ensure_ws(dev, 9, (size_t)(p_blk * nn) * sizeof(float), &b_slice);

        if (rc == GDFT_GPU_OK)
            rc = gdft_gpu_sgemm(dev, 0, 1, lo, n, nvirt, 1.0f, trial_x, nvirt, c_virt, nvirt, 0.0f, left, n);
        const gdft_gpu_buf *left_use = left;
        if (rc == GDFT_GPU_OK && cnt > 1) {
            dev->stats.kernel_launches++;
            rc = dev->ops->transpose_pni(
                dev->ctx, cnt, nocc, n, left->handle, left_t->handle, dev->err, sizeof(dev->err));
            left_use = left_t;
        }
        for (int64_t p0 = 0; p0 < naux && rc == GDFT_GPU_OK; p0 += p_blk) {
            int64_t pc = naux - p0 < p_blk ? naux - p0 : p_blk;
            rc = gdft_gpu_sgemm_offset(dev, 0, 0, pc * nocc, cnt * n, nocc, 1.0f, b_oo,
                (size_t)(p0 * nocc * nocc) * sizeof(float), nocc, left_use, 0, cnt * n, 0.0f, w_blk, 0, cnt * n);
            const gdft_gpu_buf *b_use = b_jkfit;
            if (rc == GDFT_GPU_OK && !(p0 == 0 && pc == naux)) {
                rc = dev->ops->copy_offset(dev->ctx, b_slice->handle, 0, b_jkfit->handle,
                    (size_t)(p0 * nn) * sizeof(float), (size_t)(pc * nn) * sizeof(float), dev->err, sizeof(dev->err));
                b_use = b_slice;
            }
            if (rc == GDFT_GPU_OK) {
                rc = gdft_gpu_sgemm_strided_batched(dev, 0, 0, lo, n, n, 1.0f, w_blk, n, lon, b_use, n, nn, 0.0f, v_blk,
                    n, lon, pc);
            }
            if (rc == GDFT_GPU_OK) {
                dev->stats.kernel_launches++;
                rc = dev->ops->reduce_sum_axis0(dev->ctx, pc, lon, (p0 == 0) ? 0.0f : 1.0f, v_blk->handle,
                    v_acc->handle, dev->err, sizeof(dev->err));
            }
        }
        if (rc == GDFT_GPU_OK) {
            gdft_gpu_buf *ka_dst = (cnt > 1) ? ka_t : ka_mo;
            rc = gdft_gpu_sgemm(dev, 0, 0, lo, nvirt, n, 1.0f, v_acc, n, c_virt, nvirt, 0.0f, ka_dst, nvirt);
        }
        if (rc == GDFT_GPU_OK && cnt > 1) {
            dev->stats.kernel_launches++;
            rc = dev->ops->transpose_pni(
                dev->ctx, nocc, cnt, nvirt, ka_t->handle, ka_mo->handle, dev->err, sizeof(dev->err));
        }

        /* Pure-MO T2 (B-exchange, paired RPA/CPHF only): M_c^p = B_ov^p * X_c^T, K_B = sum_p M_c^p * B_ov^p */
        if (rc == GDFT_GPU_OK && paired) {
            gdft_gpu_buf *m_c = NULL, *t2_p = NULL, *kb_one = NULL;
            rc = gdft_gpu_ensure_ws(dev, 2, cdim_bytes, &kb_mo);
            if (rc == GDFT_GPU_OK)
                rc = gdft_gpu_ensure_ws(dev, 4, (size_t)(naux * nocc * nocc) * sizeof(float), &m_c);
            if (rc == GDFT_GPU_OK)
                rc = gdft_gpu_ensure_ws(dev, 5, (size_t)(naux * dim) * sizeof(float), &t2_p);
            if (rc == GDFT_GPU_OK && cnt > 1)
                rc = gdft_gpu_ensure_ws(dev, 6, (size_t)dim * sizeof(float), &kb_one);
            for (int64_t c = 0; c < cnt && rc == GDFT_GPU_OK; c++) {
                rc = gdft_gpu_sgemm_offset(dev, 0, 1, naux * nocc, nocc, nvirt, 1.0f, b_ov, 0, nvirt, trial_x,
                    (size_t)(c * dim) * sizeof(float), nvirt, 0.0f, m_c, 0, nocc);
                if (rc == GDFT_GPU_OK) {
                    rc = gdft_gpu_sgemm_strided_batched(dev, 0, 0, nocc, nvirt, nocc, 1.0f, m_c, nocc, nocc * nocc,
                        b_ov, nvirt, dim, 0.0f, t2_p, nvirt, dim, naux);
                }
                if (rc == GDFT_GPU_OK) {
                    gdft_gpu_buf *dst = (cnt == 1) ? kb_mo : kb_one;
                    dev->stats.kernel_launches++;
                    rc = dev->ops->reduce_sum_axis0(
                        dev->ctx, naux, dim, 0.0f, t2_p->handle, dst->handle, dev->err, sizeof(dev->err));
                }
                if (rc == GDFT_GPU_OK && cnt > 1) {
                    rc = dev->ops->copy_offset(dev->ctx, kb_mo->handle, (size_t)(c * dim) * sizeof(float),
                        kb_one->handle, 0, (size_t)dim * sizeof(float), dev->err, sizeof(dev->err));
                }
            }
        }
    }

    if (rc == GDFT_GPU_OK) {
        dev->stats.kernel_launches++;
        rc = dev->ops->td_mo_assemble(dev->ctx, cnt, nocc, nvirt, exx, !triplet, paired, eps_occ->handle,
            eps_virt->handle, trial_x->handle, j_mo ? j_mo->handle : NULL, ka_mo ? ka_mo->handle : NULL,
            kb_mo ? kb_mo->handle : NULL, out_apb->handle, out_amb ? out_amb->handle : NULL, dev->err,
            sizeof(dev->err));
    }

    uint64_t dt = gdft_gpu_host_ns() - t0;
    uint64_t fl = (uint64_t)cnt
        * (2ULL * (uint64_t)naux * (uint64_t)nn * (uint64_t)nocc
            + 4ULL * (uint64_t)naux * (uint64_t)nocc * (uint64_t)nocc * (uint64_t)nvirt
            + 4ULL * (uint64_t)naux * (uint64_t)dim);
    gdft_gpu_prof_record(dev, GDFT_GPU_OP_TD_APPLY, fl, 4ULL * (uint64_t)cnt * (uint64_t)dim, dt, 0);
    return rc;
}

int gdft_gpu_td_apply_f(gdft_gpu_dev *dev, int64_t naux, int64_t n, int64_t nocc, int64_t nvirt, int64_t cnt,
    float exx, int triplet, int paired, const gdft_gpu_buf *b_jkfit, const gdft_gpu_buf *c_occ,
    const gdft_gpu_buf *c_virt, const gdft_gpu_buf *eps_occ, const gdft_gpu_buf *eps_virt, const gdft_gpu_buf *trial_x,
    gdft_gpu_buf *out_apb, gdft_gpu_buf *out_amb, gdft_gpu_buf *scratch) {
    GDFT_SPAN_STAGE(sp, "gpu", "td_apply");
    if (!dev || !b_jkfit || !c_occ || !c_virt || !eps_occ || !eps_virt || !trial_x || !out_apb || naux <= 0 || n <= 0
        || nocc <= 0 || nvirt <= 0 || cnt <= 0)
        return GDFT_GPU_INVALID;
    if (paired && !out_amb)
        return GDFT_GPU_INVALID;
    gdft_gpu_buf *b_oo = NULL, *b_ov = NULL;
    int rc = gdft_gpu_ensure_ws(dev, 10, (size_t)(naux * nocc * nocc) * sizeof(float), &b_oo);
    if (rc == GDFT_GPU_OK)
        rc = gdft_gpu_ensure_ws(dev, 11, (size_t)(naux * nocc * nvirt) * sizeof(float), &b_ov);
    if (rc == GDFT_GPU_OK)
        rc = gdft_gpu_mo_df_build_f(dev, naux, n, nocc, nvirt, b_jkfit, c_occ, c_virt, b_oo, b_ov, scratch);
    if (rc == GDFT_GPU_OK) {
        rc = gdft_gpu_td_apply_mo_f(dev, naux, n, nocc, nvirt, cnt, exx, triplet, paired, b_jkfit, b_oo, b_ov, c_virt,
            eps_occ, eps_virt, trial_x, out_apb, out_amb, scratch);
    }
    return rc;
}

int gdft_gpu_cphf_solve_f(gdft_gpu_dev *dev, int64_t naux, int64_t n, int64_t nocc, int64_t nvirt, int64_t cnt,
    float exx, const gdft_gpu_buf *b_jkfit, const gdft_gpu_buf *c_occ, const gdft_gpu_buf *c_virt,
    const gdft_gpu_buf *eps_occ, const gdft_gpu_buf *eps_virt, const gdft_gpu_buf *rhs, float tol, int maxit,
    gdft_gpu_buf *sol_out, int *out_iters, float *out_max_rel) {
    GDFT_SPAN_STAGE(sp, "gpu", "cphf");
    if (!dev || !b_jkfit || !c_occ || !c_virt || !eps_occ || !eps_virt || !rhs || !sol_out || naux <= 0 || n <= 0
        || nocc <= 0 || nvirt <= 0 || cnt <= 0 || tol <= 0.0f || maxit <= 0)
        return GDFT_GPU_INVALID;
    int64_t dim = nocc * nvirt;
    int64_t cap = maxit * cnt;
    if (cap > dim)
        cap = dim;
    if (cap < cnt)
        cap = cnt;

    uint64_t t0 = gdft_gpu_host_ns();
    float *h_eo = (float *)malloc((size_t)nocc * sizeof(float));
    float *h_ev = (float *)malloc((size_t)nvirt * sizeof(float));
    float *h_rhs = (float *)malloc((size_t)(cnt * dim) * sizeof(float));
    float *h_rhs_cur = (float *)malloc((size_t)(cnt * dim) * sizeof(float));
    float *h_sol = (float *)calloc((size_t)(cnt * dim), sizeof(float));
    float *h_left = (float *)malloc((size_t)(cnt * dim) * sizeof(float));
    float *h_scl = (float *)malloc((size_t)dim * sizeof(float));
    float *h_rhs_scl = (float *)malloc((size_t)cnt * sizeof(float));
    float *h_basis = (float *)malloc((size_t)(cap * dim) * sizeof(float));
    float *h_img = (float *)malloc((size_t)(cap * dim) * sizeof(float));
    float *h_cand = (float *)malloc((size_t)(cnt * dim) * sizeof(float));
    float *h_coeff = (float *)calloc((size_t)(cnt * cap), sizeof(float));
    float *h_red_f = (float *)malloc((size_t)(cap * cap) * sizeof(float));
    float *h_y_f = (float *)malloc((size_t)(cap * cnt) * sizeof(float));
    /* double arrays for reduced Krylov system solve matching src/drv/hess/cphf.c */
    double *h_red_d = (double *)malloc((size_t)(cap * cap) * sizeof(double));
    double *h_y_d = (double *)malloc((size_t)(cap * cnt) * sizeof(double));
    gdft_gpu_buf *g_in = NULL, *g_out = NULL, *g_basis = NULL, *g_img = NULL, *g_rhs = NULL, *g_red = NULL,
                 *g_y = NULL;
    int rc = GDFT_GPU_OK;
    if (!h_eo || !h_ev || !h_rhs || !h_rhs_cur || !h_sol || !h_left || !h_scl || !h_rhs_scl || !h_basis || !h_img || !h_cand
        || !h_coeff || !h_red_f || !h_y_f || !h_red_d || !h_y_d)
        rc = GDFT_GPU_OOM;
    if (rc == GDFT_GPU_OK)
        rc = gdft_gpu_alloc(dev, (size_t)(cnt * dim) * sizeof(float), &g_in);
    if (rc == GDFT_GPU_OK)
        rc = gdft_gpu_alloc(dev, (size_t)(cnt * dim) * sizeof(float), &g_out);
    if (rc == GDFT_GPU_OK)
        rc = gdft_gpu_alloc(dev, (size_t)(cap * dim) * sizeof(float), &g_basis);
    if (rc == GDFT_GPU_OK)
        rc = gdft_gpu_alloc(dev, (size_t)(cap * dim) * sizeof(float), &g_img);
    if (rc == GDFT_GPU_OK)
        rc = gdft_gpu_alloc(dev, (size_t)(cnt * dim) * sizeof(float), &g_rhs);
    if (rc == GDFT_GPU_OK)
        rc = gdft_gpu_alloc(dev, (size_t)(cap * cap) * sizeof(float), &g_red);
    if (rc == GDFT_GPU_OK)
        rc = gdft_gpu_alloc(dev, (size_t)(cap * cnt) * sizeof(float), &g_y);

    gdft_gpu_buf *b_oo = NULL, *b_ov = NULL;
    if (rc == GDFT_GPU_OK)
        rc = gdft_gpu_ensure_ws(dev, 12, (size_t)(naux * nocc * nocc) * sizeof(float), &b_oo);
    if (rc == GDFT_GPU_OK)
        rc = gdft_gpu_ensure_ws(dev, 13, (size_t)(naux * nocc * nvirt) * sizeof(float), &b_ov);
    if (rc == GDFT_GPU_OK)
        rc = gdft_gpu_mo_df_build_f(dev, naux, n, nocc, nvirt, b_jkfit, c_occ, c_virt, b_oo, b_ov, NULL);
    if (rc == GDFT_GPU_OK) {
        rc = gdft_gpu_download(dev, h_eo, eps_occ, (size_t)nocc * sizeof(float));
        if (rc == GDFT_GPU_OK)
            rc = gdft_gpu_download(dev, h_ev, eps_virt, (size_t)nvirt * sizeof(float));
        if (rc == GDFT_GPU_OK)
            rc = gdft_gpu_download(dev, h_rhs, rhs, (size_t)(cnt * dim) * sizeof(float));
    }

    int iters = 0;
    float max_rel = 0.0f;
    if (rc == GDFT_GPU_OK) {
        /* Preconditioner sqrt(eps_a - eps_i) and per-RHS relative residual scale 1 + ||rhs||_2 (dbb8623) */
        for (int64_t i = 0; i < nocc; i++) {
            for (int64_t a = 0; a < nvirt; a++) {
                float gap = h_ev[a] - h_eo[i];
                if (gap < 1e-4f)
                    gap = 1e-4f;
                h_scl[i * nvirt + a] = sqrtf(gap);
            }
        }
        for (int64_t k = 0; k < cnt; k++) {
            /* double accumulator for norm2 matching src/drv/hess/cphf.c */
            double n2 = 0.0;
            for (int64_t e = 0; e < dim; e++) {
                float v = h_rhs[k * dim + e] / h_scl[e];
                h_rhs[k * dim + e] = v;
                h_rhs_cur[k * dim + e] = v;
                h_left[k * dim + e] = v;
                n2 += (double)v * (double)v;
            }
            h_rhs_scl[k] = 1.0f + (float)sqrt(n2);
        }
        rc = gdft_gpu_upload(dev, g_rhs, h_rhs, (size_t)(cnt * dim) * sizeof(float));

        int64_t size = 0;
        int nref = 0;
        float best_res = 1e30f;
        int stag = 0;
        for (int it = 0; it < maxit && rc == GDFT_GPU_OK; it++) {
            iters = it + 1;
            int64_t nact = 0;
            max_rel = 0.0f;
            for (int64_t k = 0; k < cnt; k++) {
                /* double accumulator for residual norm matching src/drv/hess/cphf.c */
                double n2 = 0.0;
                for (int64_t e = 0; e < dim; e++)
                    n2 += (double)h_left[k * dim + e] * (double)h_left[k * dim + e];
                float rk = (float)sqrt(n2);
                float rel = rk / h_rhs_scl[k];
                if (rel > max_rel)
                    max_rel = rel;
                float tol_k = tol * h_rhs_scl[k];
                if (rk <= tol_k)
                    continue;
                for (int64_t e = 0; e < dim; e++)
                    h_cand[nact * dim + e] = h_left[k * dim + e] / tol_k;
                nact++;
            }
            if (nact == 0)
                break;
            if (max_rel < best_res * 0.99f) {
                best_res = max_rel;
                stag = 0;
            } else if (max_rel <= 10.0f * tol && ++stag >= 3) {
                break;
            }

            /* Modified Gram-Schmidt orthogonalization against existing Krylov basis */
            int64_t got = 0;
            for (int64_t c = 0; c < nact && size + got < cap; c++) {
                float *v = h_cand + c * dim;
                for (int pass = 0; pass < 2; pass++) {
                    for (int64_t b = 0; b < size + got; b++) {
                        const float *qb = h_basis + b * dim;
                        /* double dot product for Krylov orthogonalization stability */
                        double dot = 0.0;
                        for (int64_t e = 0; e < dim; e++)
                            dot += (double)qb[e] * (double)v[e];
                        float df = (float)dot;
                        for (int64_t e = 0; e < dim; e++)
                            v[e] -= df * qb[e];
                    }
                }
                double n2 = 0.0;
                for (int64_t e = 0; e < dim; e++)
                    n2 += (double)v[e] * (double)v[e];
                float nrm = (float)sqrt(n2);
                if (nrm > 1e-6f) {
                    float *dst = h_basis + (size + got) * dim;
                    for (int64_t e = 0; e < dim; e++)
                        dst[e] = v[e] / nrm;
                    got++;
                }
            }

            if (got == 0) {
                /* Defect-correction restart (dbb8623): fold sol and recompute true residual */
                if (size > 0 && nref < 2) {
                    for (int64_t k = 0; k < cnt; k++) {
                        for (int64_t b = 0; b < size; b++) {
                            float ck = h_coeff[k * cap + b];
                            for (int64_t e = 0; e < dim; e++)
                                h_sol[k * dim + e] += ck * h_basis[b * dim + e];
                        }
                        for (int64_t e = 0; e < dim; e++)
                            h_cand[k * dim + e] = h_sol[k * dim + e] / h_scl[e];
                    }
                    rc = gdft_gpu_upload(dev, g_in, h_cand, (size_t)(cnt * dim) * sizeof(float));
                    if (rc == GDFT_GPU_OK) {
                        rc = gdft_gpu_td_apply_mo_f(dev, naux, n, nocc, nvirt, cnt, exx, 0, 1, b_jkfit, b_oo, b_ov,
                            c_virt, eps_occ, eps_virt, g_in, g_out, NULL, NULL);
                    }
                    if (rc == GDFT_GPU_OK)
                        rc = gdft_gpu_download(dev, h_left, g_out, (size_t)(cnt * dim) * sizeof(float));
                    if (rc == GDFT_GPU_OK) {
                        for (int64_t k = 0; k < cnt; k++) {
                            for (int64_t e = 0; e < dim; e++) {
                                float v = h_rhs[k * dim + e] - h_left[k * dim + e] / h_scl[e];
                                h_left[k * dim + e] = v;
                                h_rhs_cur[k * dim + e] = v;
                            }
                        }
                        rc = gdft_gpu_upload(dev, g_rhs, h_rhs_cur, (size_t)(cnt * dim) * sizeof(float));
                    }
                    size = 0;
                    memset(h_coeff, 0, (size_t)(cnt * cap) * sizeof(float));
                    nref++;
                    continue;
                }
                break;
            }

            /* Apply preconditioned CPHF operator on GPU for the `got` new basis vectors */
            for (int64_t g = 0; g < got; g++) {
                for (int64_t e = 0; e < dim; e++)
                    h_cand[g * dim + e] = h_basis[(size + g) * dim + e] / h_scl[e];
            }
            rc = gdft_gpu_upload(dev, g_in, h_cand, (size_t)(got * dim) * sizeof(float));
            if (rc == GDFT_GPU_OK) {
                rc = gdft_gpu_td_apply_mo_f(dev, naux, n, nocc, nvirt, got, exx, 0, 1, b_jkfit, b_oo, b_ov, c_virt,
                    eps_occ, eps_virt, g_in, g_out, NULL, NULL);
            }
            if (rc == GDFT_GPU_OK)
                rc = gdft_gpu_download(dev, h_cand, g_out, (size_t)(got * dim) * sizeof(float));
            if (rc != GDFT_GPU_OK)
                break;
            for (int64_t g = 0; g < got; g++) {
                for (int64_t e = 0; e < dim; e++)
                    h_img[(size + g) * dim + e] = h_cand[g * dim + e] / h_scl[e];
            }
            size += got;

            /* Build reduced matrix H = B * (A*B)^T and projected RHS Y = B * rhs^T */
            if (dim <= 4096 && size <= 64) {
                for (int64_t i = 0; i < size; i++) {
                    const float *bi = h_basis + i * dim;
                    for (int64_t j = 0; j < size; j++) {
                        const float *ij = h_img + j * dim;
                        /* double dot product for Krylov reduced matrix matching cphf.c */
                        double acc = 0.0;
                        for (int64_t e = 0; e < dim; e++)
                            acc += (double)bi[e] * (double)ij[e];
                        h_red_d[i * size + j] = acc;
                    }
                    for (int64_t k = 0; k < cnt; k++) {
                        const float *rk = h_rhs_cur + k * dim;
                        /* double dot product for Krylov projected RHS matching cphf.c */
                        double acc = 0.0;
                        for (int64_t e = 0; e < dim; e++)
                            acc += (double)bi[e] * (double)rk[e];
                        h_y_d[i * cnt + k] = acc;
                    }
                }
            } else {
                rc = gdft_gpu_upload(dev, g_basis, h_basis, (size_t)(size * dim) * sizeof(float));
                if (rc == GDFT_GPU_OK)
                    rc = gdft_gpu_upload(dev, g_img, h_img, (size_t)(size * dim) * sizeof(float));
                if (rc == GDFT_GPU_OK)
                    rc = gdft_gpu_sgemm(dev, 0, 1, size, size, dim, 1.0f, g_basis, dim, g_img, dim, 0.0f, g_red, size);
                if (rc == GDFT_GPU_OK)
                    rc = gdft_gpu_sgemm(dev, 0, 1, size, cnt, dim, 1.0f, g_basis, dim, g_rhs, dim, 0.0f, g_y, cnt);
                if (rc == GDFT_GPU_OK)
                    rc = gdft_gpu_download(dev, h_red_f, g_red, (size_t)(size * size) * sizeof(float));
                if (rc == GDFT_GPU_OK)
                    rc = gdft_gpu_download(dev, h_y_f, g_y, (size_t)(size * cnt) * sizeof(float));
                if (rc == GDFT_GPU_OK) {
                    for (int64_t i = 0; i < size * size; i++)
                        h_red_d[i] = (double)h_red_f[i];
                    for (int64_t i = 0; i < size * cnt; i++)
                        h_y_d[i] = (double)h_y_f[i];
                }
            }
            if (rc == GDFT_GPU_OK && solve_small_linear_d(size, cnt, h_red_d, h_y_d) != 0)
                rc = GDFT_GPU_BACKEND_ERR;
            if (rc == GDFT_GPU_OK) {
                for (int64_t k = 0; k < cnt; k++) {
                    for (int64_t b = 0; b < size; b++)
                        h_coeff[k * cap + b] = (float)h_y_d[b * cnt + k];
                }
                /* Update residual left = rhs_cur - coeff * img */
                memcpy(h_left, h_rhs_cur, (size_t)(cnt * dim) * sizeof(float));
                for (int64_t k = 0; k < cnt; k++) {
                    for (int64_t b = 0; b < size; b++) {
                        float ck = h_coeff[k * cap + b];
                        for (int64_t e = 0; e < dim; e++)
                            h_left[k * dim + e] -= ck * h_img[b * dim + e];
                    }
                }
            }

        }

        if (rc == GDFT_GPU_OK) {
            for (int64_t k = 0; k < cnt; k++) {
                for (int64_t b = 0; b < size; b++) {
                    float ck = h_coeff[k * cap + b];
                    for (int64_t e = 0; e < dim; e++)
                        h_sol[k * dim + e] += ck * h_basis[b * dim + e];
                }
                for (int64_t e = 0; e < dim; e++)
                    h_sol[k * dim + e] /= h_scl[e];
            }
            rc = gdft_gpu_upload(dev, sol_out, h_sol, (size_t)(cnt * dim) * sizeof(float));
        }
    }

    if (out_iters)
        *out_iters = iters;
    if (out_max_rel)
        *out_max_rel = max_rel;

    free(h_eo);
    free(h_ev);
    free(h_rhs);
    free(h_rhs_cur);
    free(h_sol);
    free(h_left);
    free(h_scl);
    free(h_rhs_scl);
    free(h_basis);
    free(h_img);
    free(h_cand);
    free(h_coeff);
    free(h_red_f);
    free(h_y_f);
    free(h_red_d);
    free(h_y_d);
    gdft_gpu_free(dev, g_in);
    gdft_gpu_free(dev, g_out);
    gdft_gpu_free(dev, g_basis);
    gdft_gpu_free(dev, g_img);
    gdft_gpu_free(dev, g_rhs);
    gdft_gpu_free(dev, g_red);
    gdft_gpu_free(dev, g_y);

    uint64_t dt = gdft_gpu_host_ns() - t0;
    gdft_gpu_prof_record(dev, GDFT_GPU_OP_CPHF, (uint64_t)iters * (uint64_t)cnt * 4ULL * (uint64_t)naux
            * (uint64_t)n * (uint64_t)n * (uint64_t)nocc,
        4ULL * (uint64_t)cnt * (uint64_t)dim, dt, 0);
    return rc;
}

int gdft_gpu_scf_ws_init(gdft_gpu_dev *dev, int64_t naux, int64_t n, int64_t max_occ,
    const double *b_full_d, gdft_gpu_scf_ws *ws) {
    if (!dev || !b_full_d || !ws || naux <= 0 || n <= 0)
        return -1;
    memset(ws, 0, sizeof(*ws));
    ws->dev = dev;
    ws->naux = naux;
    ws->n = n;
    ws->max_occ = max_occ > 0 ? max_occ : n;
    const int64_t nn = n * n;
    const size_t b_elems = (size_t)naux * (size_t)nn;
    const size_t tmp_elems = (size_t)nn > (size_t)(n * ws->max_occ) ? (size_t)nn : (size_t)(n * ws->max_occ);
    float *b_f = malloc(b_elems * sizeof(float));
    ws->h_tmp = malloc(tmp_elems * sizeof(float));
    if (!b_f || !ws->h_tmp) {
        free(b_f);
        free(ws->h_tmp);
        memset(ws, 0, sizeof(*ws));
        return -1;
    }
    for (size_t i = 0; i < b_elems; i++)
        b_f[i] = (float)b_full_d[i];
    const size_t scr_elems = (size_t)naux * (size_t)n * (size_t)ws->max_occ + (size_t)naux;
    int rc = gdft_gpu_alloc(dev, b_elems * sizeof(float), &ws->b_full);
    if (!rc) rc = gdft_gpu_alloc(dev, (size_t)nn * sizeof(float), &ws->d_dens);
    if (!rc) rc = gdft_gpu_alloc(dev, (size_t)(n * ws->max_occ) * sizeof(float), &ws->d_cocc);
    if (!rc) rc = gdft_gpu_alloc(dev, (size_t)nn * sizeof(float), &ws->d_j);
    if (!rc) rc = gdft_gpu_alloc(dev, (size_t)nn * sizeof(float), &ws->d_k);
    if (!rc) rc = gdft_gpu_alloc(dev, scr_elems * sizeof(float), &ws->d_scratch);
    if (!rc)
        rc = gdft_gpu_upload(dev, ws->b_full, b_f, b_elems * sizeof(float));
    free(b_f);
    if (rc)
        gdft_gpu_scf_ws_free(ws);
    return rc;
}

int gdft_gpu_scf_ws_jk(gdft_gpu_scf_ws *ws, int64_t nocc, const double *D_d, const double *C_occ_d,
    double exx, double *J_out, double *K_out) {
    if (!ws || !ws->dev || !ws->b_full || !D_d || !J_out)
        return -1;
    const int64_t n = ws->n, nn = n * n;
    for (int64_t i = 0; i < nn; i++)
        ws->h_tmp[i] = (float)D_d[i];
    int rc = gdft_gpu_upload(ws->dev, ws->d_dens, ws->h_tmp, (size_t)nn * sizeof(float));
    if (!rc)
        rc = gdft_gpu_df_j_f(ws->dev, ws->naux, n, ws->b_full, ws->d_dens, ws->d_j, ws->d_scratch);
    if (!rc)
        rc = gdft_gpu_download(ws->dev, ws->h_tmp, ws->d_j, (size_t)nn * sizeof(float));
    if (!rc) {
        for (int64_t i = 0; i < nn; i++)
            J_out[i] = (double)ws->h_tmp[i];
    }
    if (!rc && K_out && fabs(exx) > 0.0 && C_occ_d && nocc > 0 && nocc <= ws->max_occ) {
        const int64_t no = n * nocc;
        for (int64_t i = 0; i < no; i++)
            ws->h_tmp[i] = (float)C_occ_d[i];
        rc = gdft_gpu_upload(ws->dev, ws->d_cocc, ws->h_tmp, (size_t)no * sizeof(float));
        if (!rc)
            rc = gdft_gpu_df_k_f(ws->dev, ws->naux, n, nocc, ws->b_full, ws->d_cocc, ws->d_k, ws->d_scratch);
        if (!rc)
            rc = gdft_gpu_download(ws->dev, ws->h_tmp, ws->d_k, (size_t)nn * sizeof(float));
        if (!rc) {
            for (int64_t i = 0; i < nn; i++)
                K_out[i] = (double)ws->h_tmp[i];
        }
    }
    return rc;
}

void gdft_gpu_scf_ws_free(gdft_gpu_scf_ws *ws) {
    if (!ws)
        return;
    if (ws->dev) {
        gdft_gpu_free(ws->dev, ws->b_full);
        gdft_gpu_free(ws->dev, ws->d_dens);
        gdft_gpu_free(ws->dev, ws->d_cocc);
        gdft_gpu_free(ws->dev, ws->d_j);
        gdft_gpu_free(ws->dev, ws->d_k);
        gdft_gpu_free(ws->dev, ws->d_scratch);
    }
    free(ws->h_tmp);
    memset(ws, 0, sizeof(*ws));
}

int gdft_gpu_cphf_refine_d(gdft_gpu_dev *dev, int64_t naux, int64_t n, int64_t nocc, int64_t nvirt, int64_t cnt,
    double exx, const gdft_gpu_buf *b_jkfit, const gdft_gpu_buf *c_occ, const gdft_gpu_buf *c_virt,
    const gdft_gpu_buf *eps_occ, const gdft_gpu_buf *eps_virt, const double *rhs_d, gdft_fp64_apply_fn apply_fp64,
    void *ctx, double tol_fp64, int max_outer, double *sol_d, int *out_outer_iters, double *out_rel_res) {
    if (!dev || !rhs_d || !apply_fp64 || !sol_d || cnt <= 0 || nocc <= 0 || nvirt <= 0)
        return -1;
    const int64_t dim = nocc * nvirt, tot = cnt * dim;
    const double eps = tol_fp64 > 0.0 ? tol_fp64 : 1e-10;
    const int lim = max_outer > 0 ? max_outer : 6;
    double *ax = malloc((size_t)tot * sizeof(double));
    double *res = malloc((size_t)tot * sizeof(double));
    float *res_f = malloc((size_t)tot * sizeof(float));
    float *dx_f = malloc((size_t)tot * sizeof(float));
    gdft_gpu_buf *g_rhs = NULL, *g_dx = NULL;
    int alloc_rc = gdft_gpu_alloc(dev, (size_t)tot * sizeof(float), &g_rhs)
        || gdft_gpu_alloc(dev, (size_t)tot * sizeof(float), &g_dx);
    if (alloc_rc || !ax || !res || !res_f || !dx_f || !g_rhs || !g_dx) {
        free(ax); free(res); free(res_f); free(dx_f);
        gdft_gpu_free(dev, g_rhs); gdft_gpu_free(dev, g_dx);
        return -1;
    }
    memset(sol_d, 0, (size_t)tot * sizeof(double));
    double bnorm2 = 0.0;
    for (int64_t i = 0; i < tot; i++)
        bnorm2 += rhs_d[i] * rhs_d[i];
    const double bnorm = sqrt(bnorm2);
    if (bnorm < 1e-30) {
        if (out_outer_iters) *out_outer_iters = 0;
        if (out_rel_res) *out_rel_res = 0.0;
        free(ax); free(res); free(res_f); free(dx_f);
        gdft_gpu_free(dev, g_rhs); gdft_gpu_free(dev, g_dx);
        return 0;
    }
    int rc = 0, outer = 0;
    double rel = 1.0;
    for (; outer < lim; outer++) {
        if (outer == 0) {
            memcpy(res, rhs_d, (size_t)tot * sizeof(double));
        } else {
            rc = apply_fp64(ctx, cnt, sol_d, ax);
            if (rc)
                break;
            double rnorm2 = 0.0;
            for (int64_t i = 0; i < tot; i++) {
                res[i] = rhs_d[i] - ax[i];
                rnorm2 += res[i] * res[i];
            }
            rel = sqrt(rnorm2) / bnorm;
            if (rel <= eps)
                break;
        }
        double rmax = 0.0;
        for (int64_t i = 0; i < tot; i++)
            if (fabs(res[i]) > rmax)
                rmax = fabs(res[i]);
        if (rmax < 1e-30) {
            rel = 0.0;
            break;
        }
        const double inv_s = 1.0 / rmax;
        for (int64_t i = 0; i < tot; i++)
            res_f[i] = (float)(res[i] * inv_s);
        rc = gdft_gpu_upload(dev, g_rhs, res_f, (size_t)tot * sizeof(float));
        if (rc)
            break;
        int inner_it = 0;
        float inner_rel = 0.0f;
        rc = gdft_gpu_cphf_solve_f(dev, naux, n, nocc, nvirt, cnt, (float)exx, b_jkfit, c_occ, c_virt,
            eps_occ, eps_virt, g_rhs, 1e-4f, 40, g_dx, &inner_it, &inner_rel);
        if (rc)
            break;
        rc = gdft_gpu_download(dev, dx_f, g_dx, (size_t)tot * sizeof(float));
        if (rc)
            break;
        for (int64_t i = 0; i < tot; i++)
            sol_d[i] += rmax * (double)dx_f[i];
    }
    if (!rc && outer == lim) {
        rc = apply_fp64(ctx, cnt, sol_d, ax);
        if (!rc) {
            double rnorm2 = 0.0;
            for (int64_t i = 0; i < tot; i++) {
                const double d = rhs_d[i] - ax[i];
                rnorm2 += d * d;
            }
            rel = sqrt(rnorm2) / bnorm;
        }
    }
    if (out_outer_iters) *out_outer_iters = outer;
    if (out_rel_res) *out_rel_res = rel;
    free(ax); free(res); free(res_f); free(dx_f);
    gdft_gpu_free(dev, g_rhs); gdft_gpu_free(dev, g_dx);
    return rc;
}
