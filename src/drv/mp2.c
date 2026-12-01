/* Density-fitted MP2 (RMP2 and UMP2) correlation energy in float32 using 3-index DF factors. */
#include "gdft_arena.h"
#include "priv.h"

/* Transform DF store (nfit, n, n) into B_ia (nfit, o * v) for one spin set. */
static int build_bov(const gdft_blas *bl, int64_t nfit, int64_t n, int64_t nmo, int64_t core, int64_t o, int64_t v,
    const float *store, const float *C, float *b_ov) {
    if (o <= 0 || v <= 0)
        return 0;
    const gdft_mark amark = gdft_arena_mark();
    float *co = gdft_take((size_t)(n * o) * sizeof(float));
    float *cv = gdft_take((size_t)(n * v) * sizeof(float));
    float *tmp = gdft_take((size_t)(n * v) * sizeof(float));
    for (int64_t mu = 0; mu < n; mu++) {
        for (int64_t i = 0; i < o; i++)
            co[mu * o + i] = C[mu * nmo + core + i];
        for (int64_t a = 0; a < v; a++)
            cv[mu * v + a] = C[mu * nmo + core + o + a];
    }
    for (int64_t p = 0; p < nfit; p++) {
        const float *bp = store + p * n * n;
        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, 1.0f, bp, n, cv, v, 0.0f, tmp, v);
        bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, n, 1.0f, co, o, tmp, v, 0.0f, b_ov + p * o * v, v);
    }
    gdft_arena_free(amark);
    return 0;
}

int gdft_mp2_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, double *e_corr) {
    if (!w->dfb || w->df.pack)
        return -1;
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit;
    /* Gen NZCore stages extra frozen core; 0 keeps the nfrozen default bit-identically */
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int ns = m->nspin;

    if (ns == 1) {
        const int64_t o = m->nel[0] - core, v = nmo - m->nel[0];
        if (o <= 0 || v <= 0)
            return *e_corr = 0.0, 0;
        float *b_ov = malloc((size_t)(nfit * o * v) * sizeof(float));
        float *k_ab = malloc((size_t)(v * v) * sizeof(float));
        float *p_i = malloc((size_t)(nfit * v) * sizeof(float));
        float *p_j = malloc((size_t)(nfit * v) * sizeof(float));
        if (!b_ov || !k_ab || !p_i || !p_j)
            return free(b_ov), free(k_ab), free(p_i), free(p_j), -1;
        build_bov(bl, nfit, n, nmo, core, o, v, w->dfb, w->C_f, b_ov);
        double ec = 0.0;
        for (int64_t i = 0; i < o; i++) {
            for (int64_t p = 0; p < nfit; p++)
                memcpy(p_i + p * v, b_ov + (p * o + i) * v, (size_t)v * sizeof(float));
            const float ei = (float)w->eps[core + i];
            for (int64_t j = i; j < o; j++) {
                for (int64_t p = 0; p < nfit; p++)
                    memcpy(p_j + p * v, b_ov + (p * o + j) * v, (size_t)v * sizeof(float));
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, nfit, 1.0f, p_i, v, p_j, v, 0.0f, k_ab, v);
                const float eij = ei + (float)w->eps[core + j];
                const double sym_wt = i == j ? 1.0 : 2.0;
                double pair_e = 0.0;
                for (int64_t a = 0; a < v; a++) {
                    const float ea = (float)w->eps[core + o + a];
                    for (int64_t b = 0; b < v; b++) {
                        const float denom = eij - ea - (float)w->eps[core + o + b];
                        const float kab = k_ab[a * v + b], kba = k_ab[b * v + a];
                        pair_e += (double)(kab * (2.0f * kab - kba) / denom);
                    }
                }
                ec += sym_wt * pair_e;
            }
        }
        *e_corr = ec;
        free(b_ov), free(k_ab), free(p_i), free(p_j);
        return 0;
    }

    /* Unrestricted UMP2: alpha-alpha, beta-beta, and alpha-beta */
    const int64_t oa = m->nel[0] - core, va = nmo - m->nel[0];
    const int64_t ob = m->nel[1] - core, vb = nmo - m->nel[1];
    const int64_t maxv = va > vb ? va : vb;
    float *ba = oa > 0 && va > 0 ? malloc((size_t)(nfit * oa * va) * sizeof(float)) : NULL;
    float *bb = ob > 0 && vb > 0 ? malloc((size_t)(nfit * ob * vb) * sizeof(float)) : NULL;
    float *k_ab = maxv > 0 ? malloc((size_t)(maxv * maxv) * sizeof(float)) : NULL;
    float *p_i = maxv > 0 ? malloc((size_t)(nfit * maxv) * sizeof(float)) : NULL;
    float *p_j = maxv > 0 ? malloc((size_t)(nfit * maxv) * sizeof(float)) : NULL;
    if ((oa > 0 && va > 0 && !ba) || (ob > 0 && vb > 0 && !bb) || (maxv > 0 && (!k_ab || !p_i || !p_j)))
        return free(ba), free(bb), free(k_ab), free(p_i), free(p_j), -1;
    if (ba)
        build_bov(bl, nfit, n, nmo, core, oa, va, w->dfb, w->C_f, ba);
    if (bb)
        build_bov(bl, nfit, n, nmo, core, ob, vb, w->dfb, w->C_f + n * nmo, bb);

    double ec = 0.0;
    /* Same-spin: aa and bb */
    for (int s = 0; s < 2; s++) {
        const int64_t o = s == 0 ? oa : ob, v = s == 0 ? va : vb;
        const float *bs = s == 0 ? ba : bb;
        const double *es = w->eps + s * n;
        if (!bs)
            continue;
        for (int64_t i = 0; i < o; i++) {
            for (int64_t p = 0; p < nfit; p++)
                memcpy(p_i + p * v, bs + (p * o + i) * v, (size_t)v * sizeof(float));
            const float ei = (float)es[core + i];
            for (int64_t j = i + 1; j < o; j++) {
                for (int64_t p = 0; p < nfit; p++)
                    memcpy(p_j + p * v, bs + (p * o + j) * v, (size_t)v * sizeof(float));
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, nfit, 1.0f, p_i, v, p_j, v, 0.0f, k_ab, v);
                const float eij = ei + (float)es[core + j];
                double pair_e = 0.0;
                for (int64_t a = 0; a < v; a++) {
                    const float ea = (float)es[core + o + a];
                    for (int64_t b = a + 1; b < v; b++) {
                        const float diff = k_ab[a * v + b] - k_ab[b * v + a];
                        const float denom = eij - ea - (float)es[core + o + b];
                        pair_e += (double)(diff * diff / denom);
                    }
                }
                ec += pair_e;
            }
        }
    }
    /* Opposite-spin: ab */
    if (ba && bb) {
        for (int64_t i = 0; i < oa; i++) {
            for (int64_t p = 0; p < nfit; p++)
                memcpy(p_i + p * va, ba + (p * oa + i) * va, (size_t)va * sizeof(float));
            const float ei = (float)w->eps[core + i];
            for (int64_t j = 0; j < ob; j++) {
                for (int64_t p = 0; p < nfit; p++)
                    memcpy(p_j + p * vb, bb + (p * ob + j) * vb, (size_t)vb * sizeof(float));
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, va, vb, nfit, 1.0f, p_i, va, p_j, vb, 0.0f, k_ab, vb);
                const float eij = ei + (float)w->eps[n + core + j];
                double pair_e = 0.0;
                for (int64_t a = 0; a < va; a++) {
                    const float ea = (float)w->eps[core + oa + a];
                    for (int64_t b = 0; b < vb; b++) {
                        const float kab = k_ab[a * vb + b];
                        const float denom = eij - ea - (float)w->eps[n + core + ob + b];
                        pair_e += (double)(kab * kab / denom);
                    }
                }
                ec += pair_e;
            }
        }
    }
    *e_corr = ec;
    free(ba), free(bb), free(k_ab), free(p_i), free(p_j);
    return 0;
}
