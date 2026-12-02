/* Closed-shell spatial CCSD and CCSD(T) from DF 3-index MO integrals in float32.
 * Iteration cap and residual tolerance: job->cc_maxcyc overrides CC_MAXIT and job->cc_tol overrides CC_TOL below
 * (non-positive keeps each default); the fixed-count MP3/MP4SDQ legs (kinds 5-7) stop after their non-iterative
 * update count instead. An iterative kind that leaves the loop above the resolved tolerance returns -1 so the
 * driver fails loudly like Gaussian instead of reporting an unconverged correlation energy. EOM-CCSD and SAC-CI
 * reuse this ground-state solve through their own job->eom_maxcyc/job->eom_conv caps (0 keeps the same defaults);
 * Brueckner (BD) orbitals have no engine and stay rejected upstream. */
#include "gdft_arena.h"
#include "gdft_linalg.h"
#include "priv.h"
#include <stdio.h>

#ifndef __has_feature
#define __has_feature(x) 0
#endif
#if defined(__clang__) && !defined(__SANITIZE_ADDRESS__) && !__has_feature(address_sanitizer)
#define CC_VEC_REDUCE _Pragma("clang loop vectorize(enable)")
#else
#define CC_VEC_REDUCE
#endif

enum { CC_MAXIT = 80,
    CC_DIIS = 8 };
static const float CC_TOL = 1e-6f;

static void cc_diis(int cnt, int64_t n, float *const *restrict xs, float *const *restrict es, float *restrict x_out) {
    if (cnt <= 1) {
        memcpy(x_out, xs[0], (size_t)n * sizeof(float));
        return;
    }
    double b[CC_DIIS + 1][CC_DIIS + 1], rhs[CC_DIIS + 1];
    for (int i = 0; i < cnt; i++) {
        for (int j = 0; j <= i; j++) {
            double d = 0.0;
            const float *restrict ei = es[i], *restrict ej = es[j];
            CC_VEC_REDUCE
            for (int64_t k = 0; k < n; k++)
                d += (double)ei[k] * (double)ej[k];
            b[i][j] = b[j][i] = d;
        }
        b[i][cnt] = b[cnt][i] = -1.0;
        rhs[i] = 0.0;
    }
    b[cnt][cnt] = 0.0;
    rhs[cnt] = -1.0;
    const int dim = cnt + 1;
    for (int k = 0; k < dim; k++) {
        int piv = k;
        for (int r = k + 1; r < dim; r++)
            if (fabs(b[r][k]) > fabs(b[piv][k]))
                piv = r;
        if (fabs(b[piv][k]) < 1e-14) {
            memcpy(x_out, xs[cnt - 1], (size_t)n * sizeof(float));
            return;
        }
        if (piv != k) {
            for (int c = k; c < dim; c++) {
                double t = b[k][c];
                b[k][c] = b[piv][c];
                b[piv][c] = t;
            }
            double t = rhs[k];
            rhs[k] = rhs[piv];
            rhs[piv] = t;
        }
        for (int r = k + 1; r < dim; r++) {
            const double f = b[r][k] / b[k][k];
            for (int c = k + 1; c < dim; c++)
                b[r][c] -= f * b[k][c];
            rhs[r] -= f * rhs[k];
        }
    }
    double c[CC_DIIS + 1];
    for (int k = dim - 1; k >= 0; k--) {
        double s = rhs[k];
        for (int j = k + 1; j < dim; j++)
            s -= b[k][j] * c[j];
        c[k] = s / b[k][k];
    }
    memset(x_out, 0, (size_t)n * sizeof(float));
    for (int i = 0; i < cnt; i++)
        for (int64_t k = 0; k < n; k++)
            x_out[k] += (float)c[i] * xs[i][k];
}

static int posthf_cc_capped(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind, int maxit_cap,
    float tol, double *e_corr, float **out_t1, float **out_t2, float **out_eri) {
    const int triples = (kind == 1 || kind == 3 || kind == 7);
    if (!w->dfb || w->df.pack || mol->nspin != 1)
        return -1;
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit;
    /* Gen NZCore stages extra frozen core; 0 keeps the nfrozen default bit-identically */
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t o = mol->nel[0] - core, v = nmo - mol->nel[0], m = o + v;
    if (o <= 0 || v <= 0)
        return *e_corr = 0.0, 0;
    if (m > 128)
        return -1;

    const int64_t m2 = m * m, m4 = m2 * m2, o2 = o * o, v2 = v * v, namp = o * v + o2 * v2;
    const gdft_mark amark = gdft_arena_mark();
    float *bpq = gdft_take((size_t)(nfit * m2) * sizeof(float));
    float *eri = malloc((size_t)m4 * sizeof(float));
    float *t1 = calloc((size_t)(o * v), sizeof(float));
    float *t2 = calloc((size_t)(o2 * v2), sizeof(float));
    float *r1 = calloc((size_t)(o * v), sizeof(float));
    float *r2 = calloc((size_t)(o2 * v2), sizeof(float));
    float *tau = malloc((size_t)(o2 * v2) * sizeof(float));
    float *tau_t = malloc((size_t)(o2 * v2) * sizeof(float));
    float *foo = malloc((size_t)o2 * sizeof(float)), *fvv = malloc((size_t)v2 * sizeof(float));
    float *loo = malloc((size_t)o2 * sizeof(float)), *lvv = malloc((size_t)v2 * sizeof(float));
    float *fov = malloc((size_t)(o * v) * sizeof(float));
    float *woo = malloc((size_t)(o2 * o2) * sizeof(float)), *wvv = malloc((size_t)(v2 * v2) * sizeof(float));
    float *wvoov = malloc((size_t)(v * o * o * v) * sizeof(float));
    float *wvovo = malloc((size_t)(v * o * v * o) * sizeof(float));
    float *d_x[CC_DIIS] = { 0 }, *d_e[CC_DIIS] = { 0 };
    for (int i = 0; i < CC_DIIS; i++) {
        d_x[i] = malloc((size_t)namp * sizeof(float));
        d_e[i] = malloc((size_t)namp * sizeof(float));
    }
    if (!eri || !t1 || !t2 || !r1 || !r2 || !tau || !tau_t || !foo || !fvv || !loo || !lvv || !fov || !woo || !wvv || !wvoov || !wvovo) {
        gdft_arena_free(amark);
        free(eri), free(t1), free(t2), free(r1), free(r2), free(tau), free(tau_t), free(foo), free(fvv),
            free(loo), free(lvv), free(fov), free(woo), free(wvv), free(wvoov), free(wvovo);
        for (int i = 0; i < CC_DIIS; i++)
            free(d_x[i]), free(d_e[i]);
        return -1;
    }

    gdft_df_bpq(bl, nfit, n, nmo, core, m, w->dfb, w->C_f, bpq);
    bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, m2, m2, nfit, 1.0f, bpq, m2, bpq, m2, 0.0f, eri, m2);
    gdft_arena_free(amark);

#define ERI(p, q, r, s) eri[((int64_t)(p) * m + (q)) * m2 + (int64_t)(r) * m + (s)]
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++) {
                    const float den = (float)(w->eps[core + i] + w->eps[core + j] - w->eps[core + o + a] - w->eps[core + o + b]);
                    t2[((i * o + j) * v + a) * v + b] = ERI(i, o + a, j, o + b) / den;
                }

    int diis_cnt = 0;
    float prev_r = 1e9f;
    double ec = 0.0;
    /* fixed-count MP3/MP4 legs need no residual check; kinds 0-4 must meet tol */
    int conv = (kind == 5 || kind == 6 || kind == 7);
    const int maxit = (kind == 5) ? 2 : (kind == 6 || kind == 7) ? 3 : maxit_cap;
    const int linear = (kind >= 2); /* QCISD, CISD, MP3, MP4 omit quadratic/cubic T1^2 terms */
    const int cisd = (kind == 4);
    if (cisd) {
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        ec += (double)((2.0f * ERI(i, o + a, j, o + b) - ERI(i, o + b, j, o + a))
                            * t2[((i * o + j) * v + a) * v + b]);
    }
    for (int it = 0; it < maxit; it++) {
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++) {
                        const int64_t idx = ((i * o + j) * v + a) * v + b;
                        const float tv = t2[idx] + (cisd ? 0.0f : t1[i * v + a] * t1[j * v + b]);
                        tau[idx] = tv;
                        tau_t[((a * v + b) * o + i) * o + j] = tv;
                    }

        /* F_ov(k,c) = sum_{l,d} (2(kc|ld) - (kd|lc)) t1[l,d] */
        for (int64_t k = 0; k < o; k++)
            for (int64_t c = 0; c < v; c++) {
                float s = 0.0f;
                for (int64_t l = 0; l < o; l++)
                    for (int64_t d = 0; d < v; d++)
                        s += (2.0f * ERI(k, o + c, l, o + d) - ERI(k, o + d, l, o + c)) * t1[l * v + d];
                fov[k * v + c] = s;
            }
        /* F_oo(k,i) (off-diagonal / correlation part; canonical Fock is diagonal eps_i) */
        for (int64_t k = 0; k < o; k++)
            for (int64_t i = 0; i < o; i++) {
                float s = 0.0f;
                for (int64_t l = 0; l < o; l++)
                    for (int64_t d = 0; d < v; d++)
                        for (int64_t c = 0; c < v; c++)
                            s += (2.0f * ERI(k, o + c, l, o + d) - ERI(k, o + d, l, o + c)) * tau[((i * o + l) * v + c) * v + d];
                foo[k * o + i] = s;
                float sl = s;
                for (int64_t l = 0; l < o; l++)
                    for (int64_t c = 0; c < v; c++)
                        sl += (2.0f * ERI(l, o + c, k, i) - ERI(k, o + c, l, i)) * t1[l * v + c];
                loo[k * o + i] = sl;
            }
        /* F_vv(a,c) (correlation part) */
        for (int64_t a = 0; a < v; a++)
            for (int64_t c = 0; c < v; c++) {
                float s = 0.0f;
                for (int64_t k = 0; k < o; k++)
                    for (int64_t l = 0; l < o; l++)
                        for (int64_t d = 0; d < v; d++)
                            s -= (2.0f * ERI(k, o + c, l, o + d) - ERI(k, o + d, l, o + c)) * tau[((k * o + l) * v + a) * v + d];
                fvv[a * v + c] = s;
                float sl = s;
                for (int64_t k = 0; k < o; k++)
                    for (int64_t d = 0; d < v; d++)
                        sl += (2.0f * ERI(k, o + d, o + a, o + c) - ERI(k, o + c, o + a, o + d)) * t1[k * v + d];
                lvv[a * v + c] = sl;
            }

        /* W_oooo[k,l,i,j] */
        for (int64_t k = 0; k < o; k++)
            for (int64_t l = 0; l < o; l++)
                for (int64_t i = 0; i < o; i++)
                    for (int64_t j = 0; j < o; j++) {
                        float s = ERI(k, i, l, j);
                        if (!cisd) {
                            for (int64_t c = 0; c < v; c++)
                                s += ERI(l, o + c, k, i) * t1[j * v + c] + ERI(k, o + c, l, j) * t1[i * v + c];
                            for (int64_t c = 0; c < v; c++)
                                for (int64_t d = 0; d < v; d++)
                                    s += ERI(k, o + c, l, o + d) * tau[((i * o + j) * v + c) * v + d];
                        }
                        woo[((k * o + l) * o + i) * o + j] = s;
                    }
        /* W_vvvv[a,b,c,d] */
        for (int64_t a = 0; a < v; a++)
            for (int64_t b = 0; b < v; b++)
                for (int64_t c = 0; c < v; c++)
                    for (int64_t d = 0; d < v; d++) {
                        float s = ERI(o + a, o + c, o + b, o + d);
                        if (!cisd) {
                            for (int64_t k = 0; k < o; k++)
                                s -= ERI(k, o + d, o + a, o + c) * t1[k * v + b] + ERI(k, o + c, o + b, o + d) * t1[k * v + a];
                        }
                        wvv[((a * v + b) * v + c) * v + d] = s;
                    }
        /* W_voov[a,k,i,c] and W_vovo[a,k,c,i] */
        for (int64_t a = 0; a < v; a++)
            for (int64_t k = 0; k < o; k++)
                for (int64_t i = 0; i < o; i++)
                    for (int64_t c = 0; c < v; c++) {
                        float s1 = ERI(k, o + c, o + a, i);
                        float s2 = ERI(k, i, o + a, o + c);
                        if (!cisd) {
                            for (int64_t d = 0; d < v; d++) {
                                s1 += ERI(k, o + c, o + a, o + d) * t1[i * v + d];
                                s2 += ERI(k, o + d, o + a, o + c) * t1[i * v + d];
                            }
                            for (int64_t l = 0; l < o; l++) {
                                s1 -= ERI(k, o + c, l, i) * t1[l * v + a];
                                s2 -= ERI(l, o + c, k, i) * t1[l * v + a];
                                for (int64_t d = 0; d < v; d++) {
                                    const float e_ldkc = ERI(l, o + d, k, o + c);
                                    const float e_lckd = ERI(l, o + c, k, o + d);
                                    const float t_ilda = t2[((i * o + l) * v + d) * v + a];
                                    const float t_ilad = t2[((i * o + l) * v + a) * v + d];
                                    s1 += e_ldkc * (t_ilad - 0.5f * t_ilda - t1[i * v + d] * t1[l * v + a]) - 0.5f * e_lckd * t_ilad;
                                    s2 -= e_lckd * (0.5f * t_ilda + t1[i * v + d] * t1[l * v + a]);
                                }
                            }
                        }
                        wvoov[((a * o + k) * o + i) * v + c] = s1;
                        wvovo[((a * o + k) * v + c) * o + i] = s2;
                    }

        /* T1 RHS: t1new[i,a] * (eps_i - eps_a) */
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                float r = 0.0f;
                if (!cisd) {
                    for (int64_t c = 0; c < v; c++)
                        r += fvv[a * v + c] * t1[i * v + c];
                    for (int64_t k = 0; k < o; k++)
                        r -= foo[k * o + i] * t1[k * v + a];
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t c = 0; c < v; c++)
                            r += fov[k * v + c] * (2.0f * t2[((k * o + i) * v + c) * v + a] - t2[((i * o + k) * v + c) * v + a] + t1[i * v + c] * t1[k * v + a]);
                }
                for (int64_t k = 0; k < o; k++)
                    for (int64_t c = 0; c < v; c++)
                        r += (2.0f * ERI(k, o + c, o + a, i) - ERI(k, i, o + a, o + c)) * t1[k * v + c];
                for (int64_t k = 0; k < o; k++)
                    for (int64_t c = 0; c < v; c++)
                        for (int64_t d = 0; d < v; d++) {
                            const float e_kdac = ERI(k, o + d, o + a, o + c);
                            const float e_kcad = ERI(k, o + c, o + a, o + d);
                            const float tv = t2[((i * o + k) * v + c) * v + d] + (cisd ? 0.0f : t1[k * v + d] * t1[i * v + c]);
                            r += (2.0f * e_kdac - e_kcad) * tv;
                        }
                for (int64_t k = 0; k < o; k++)
                    for (int64_t l = 0; l < o; l++)
                        for (int64_t c = 0; c < v; c++) {
                            const float e_lcki = ERI(l, o + c, k, i);
                            const float e_kcli = ERI(k, o + c, l, i);
                            const float tv = t2[((k * o + l) * v + a) * v + c] + (cisd ? 0.0f : t1[l * v + c] * t1[k * v + a]);
                            r -= (2.0f * e_lcki - e_kcli) * tv;
                        }
                r1[i * v + a] = r;
            }

        /* T2 RHS: t2new[i,j,a,b] * (eps_i + eps_j - eps_a - eps_b) */
        /* Woooo * tau + Wvvvv * tau via sgemm: tau is [o2 x v2], tau_t is [v2 x o2] */
        bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, v2, o2, 1.0f, woo, o2, tau, v2, 0.0f, r2, v2);
        {
            const gdft_mark tmark = gdft_arena_mark();
            float *vvtau = gdft_take((size_t)(v2 * o2) * sizeof(float));
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2, o2, v2, 1.0f, wvv, v2, tau_t, o2, 0.0f, vvtau, o2);
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++)
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            r2[((i * o + j) * v + a) * v + b] += vvtau[((a * v + b) * o + i) * o + j];
            gdft_arena_free(tmark);
        }
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++) {
                        float r = r2[((i * o + j) * v + a) * v + b] + ERI(i, o + a, j, o + b);
                        /* tmp2(a,b,i,c) * t1(j,c) + symm, and -tmp2(a,k,i,j)*t1(k,b) + symm */
                        for (int64_t c = 0; c < v; c++) {
                            float abic = ERI(o + a, o + c, i, o + b);
                            float bajc = ERI(o + b, o + c, j, o + a);
                            if (!cisd) {
                                for (int64_t k = 0; k < o; k++) {
                                    abic -= ERI(k, i, o + b, o + c) * t1[k * v + a];
                                    bajc -= ERI(k, j, o + a, o + c) * t1[k * v + b];
                                }
                                r += lvv[a * v + c] * t2[((i * o + j) * v + c) * v + b] + lvv[b * v + c] * t2[((j * o + i) * v + c) * v + a];
                            }
                            r += abic * t1[j * v + c] + bajc * t1[i * v + c];
                        }
                        for (int64_t k = 0; k < o; k++) {
                            float akij = ERI(k, i, o + a, j);
                            float bkji = ERI(k, j, o + b, i);
                            if (!cisd) {
                                for (int64_t c = 0; c < v; c++) {
                                    akij += ERI(k, o + c, o + a, i) * t1[j * v + c];
                                    bkji += ERI(k, o + c, o + b, j) * t1[i * v + c];
                                }
                                r -= loo[k * o + i] * t2[((k * o + j) * v + a) * v + b] + loo[k * o + j] * t2[((k * o + i) * v + b) * v + a];
                            }
                            r -= akij * t1[k * v + b] + bkji * t1[k * v + a];
                        }
                        for (int64_t k = 0; k < o; k++)
                            for (int64_t c = 0; c < v; c++) {
                                const float va = wvoov[((a * o + k) * o + i) * v + c];
                                const float vb = wvoov[((b * o + k) * o + j) * v + c];
                                const float wa = wvovo[((a * o + k) * v + c) * o + i];
                                const float wb = wvovo[((b * o + k) * v + c) * o + j];
                                r += (2.0f * va - wa) * t2[((k * o + j) * v + c) * v + b];
                                r += (2.0f * vb - wb) * t2[((k * o + i) * v + c) * v + a];
                                r -= va * t2[((k * o + j) * v + b) * v + c];
                                r -= vb * t2[((k * o + i) * v + a) * v + c];
                                r -= wvovo[((b * o + k) * v + c) * o + i] * t2[((k * o + j) * v + a) * v + c];
                                r -= wvovo[((a * o + k) * v + c) * o + j] * t2[((k * o + i) * v + b) * v + c];
                            }
                        r2[((i * o + j) * v + a) * v + b] = r;
                    }

        float max_r = 0.0f;
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                const float e_shift = cisd ? (float)ec : 0.0f;
                const float d = (float)(w->eps[core + i] - w->eps[core + o + a]) + e_shift;
                const float t1n = r1[i * v + a] / d;
                const float diff = t1n - t1[i * v + a];
                r1[i * v + a] = diff;
                t1[i * v + a] = t1n;
                /* NaN-aware maximum: a NaN residual must poison max_r (fail loudly at the cap) rather than
                 * compare-false through a 0.0 maximum into false convergence below. */
                if (!(fabsf(diff) <= max_r))
                    max_r = fabsf(diff);
            }
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++) {
                        const int64_t idx = ((i * o + j) * v + a) * v + b;
                        const float d = (float)(w->eps[core + i] + w->eps[core + j] - w->eps[core + o + a] - w->eps[core + o + b]) + (cisd ? (float)ec : 0.0f);
                        const float t2n = r2[idx] / d;
                        const float diff = t2n - t2[idx];
                        r2[idx] = diff;
                        t2[idx] = t2n;
                        if (!(fabsf(diff) <= max_r))
                            max_r = fabsf(diff);
                    }

        /* Fail fast on a hopeless iterate: a non-finite update norm means the Jacobi map has overflowed
         * (near-degenerate denominators under the MP2-guess start feed quadratic blow-up, DIIS then
         * extrapolates into inf and NaN poisons every later residual). float32 inf/NaN cannot recover
         * here (inf - inf is NaN, NaN comparisons are false), so the cap below would return the same -1
         * after burning the remaining iterations; exit now with the identical verdict. Healthy solves
         * never trigger this: the H2/HeH+ legs peak at max_r ~ 1e-1 and decrease monotonically. */
        if (!isfinite(max_r)) {
            free(eri), free(t1), free(t2), free(r1), free(r2), free(tau), free(tau_t), free(foo), free(fvv),
                free(loo), free(lvv), free(fov), free(woo), free(wvv), free(wvoov), free(wvovo);
            for (int i = 0; i < CC_DIIS; i++)
                free(d_x[i]), free(d_e[i]);
            return -1;
        }

        if (diis_cnt == CC_DIIS) {
            float *tx = d_x[0], *te = d_e[0];
            for (int s = 0; s < CC_DIIS - 1; s++)
                d_x[s] = d_x[s + 1], d_e[s] = d_e[s + 1];
            d_x[CC_DIIS - 1] = tx, d_e[CC_DIIS - 1] = te;
        } else {
            diis_cnt++;
        }
        const int slot = diis_cnt - 1;
        memcpy(d_x[slot], t1, (size_t)(o * v) * sizeof(float));
        memcpy(d_x[slot] + o * v, t2, (size_t)(o2 * v2) * sizeof(float));
        memcpy(d_e[slot], r1, (size_t)(o * v) * sizeof(float));
        memcpy(d_e[slot] + o * v, r2, (size_t)(o2 * v2) * sizeof(float));
        if (it >= 2 && max_r > 2.5f * prev_r) {
            diis_cnt = 1;
            memcpy(d_x[0], t1, (size_t)(o * v) * sizeof(float));
            memcpy(d_x[0] + o * v, t2, (size_t)(o2 * v2) * sizeof(float));
            memcpy(d_e[0], r1, (size_t)(o * v) * sizeof(float));
            memcpy(d_e[0] + o * v, r2, (size_t)(o2 * v2) * sizeof(float));
            for (int64_t k = 0; k < o * v; k++)
                t1[k] -= 0.5f * r1[k];
            for (int64_t k = 0; k < o2 * v2; k++)
                t2[k] -= 0.5f * r2[k];
        } else if (diis_cnt >= 2) {
            const gdft_mark dmark = gdft_arena_mark();
            float *tmp_x = gdft_take((size_t)namp * sizeof(float));
            cc_diis(diis_cnt, namp, d_x, d_e, tmp_x);
            memcpy(t1, tmp_x, (size_t)(o * v) * sizeof(float));
            memcpy(t2, tmp_x + o * v, (size_t)(o2 * v2) * sizeof(float));
            gdft_arena_free(dmark);
        }
        prev_r = max_r;

        ec = 0.0;
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++) {
                        const float tt = t2[((i * o + j) * v + a) * v + b] + (linear ? 0.0f : t1[i * v + a] * t1[j * v + b]);
                        ec += (double)((2.0f * ERI(i, o + a, j, o + b) - ERI(i, o + b, j, o + a)) * tt);
                    }
        /* Variational CISD solves (H - E0 - Ec)|Psi> = 0 directly; no norm2 renormalization. */
        if (max_r < tol) {
            conv = 1;
            break;
        }
    }
    if (!conv) {
        free(eri), free(t1), free(t2), free(r1), free(r2), free(tau), free(tau_t), free(foo), free(fvv),
            free(loo), free(lvv), free(fov), free(woo), free(wvv), free(wvoov), free(wvovo);
        for (int i = 0; i < CC_DIIS; i++)
            free(d_x[i]), free(d_e[i]);
        return -1;
    }

    if (triples) {
        const int64_t v3 = v2 * v;
        const gdft_mark tmark = gdft_arena_mark();
        float *w3 = gdft_take((size_t)v3 * sizeof(float)), *v3b = gdft_take((size_t)v3 * sizeof(float));
        double et = 0.0;
        for (int64_t i = 0; i < o; i++) {
            for (int64_t j = i; j < o; j++) {
                for (int64_t k = j; k < o; k++) {
                    const float eijk = (float)(w->eps[core + i] + w->eps[core + j] + w->eps[core + k]);
                    const double sym = (i == j && j == k) ? (1.0 / 6.0) : (i == j || j == k) ? 0.5
                                                                                             : 1.0;
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t c = 0; c < v; c++) {
                                float val = 0.0f;
                                for (int64_t d = 0; d < v; d++) {
                                    val += t2[((i * o + j) * v + a) * v + d] * ERI(o + b, o + d, k, o + c);
                                    val += t2[((i * o + k) * v + a) * v + d] * ERI(o + c, o + d, j, o + b);
                                    val += t2[((j * o + i) * v + b) * v + d] * ERI(o + a, o + d, k, o + c);
                                    val += t2[((j * o + k) * v + b) * v + d] * ERI(o + c, o + d, i, o + a);
                                    val += t2[((k * o + i) * v + c) * v + d] * ERI(o + a, o + d, j, o + b);
                                    val += t2[((k * o + j) * v + c) * v + d] * ERI(o + b, o + d, i, o + a);
                                }
                                for (int64_t m1 = 0; m1 < o; m1++) {
                                    val -= t2[((i * o + m1) * v + a) * v + b] * ERI(m1, j, k, o + c);
                                    val -= t2[((i * o + m1) * v + a) * v + c] * ERI(m1, k, j, o + b);
                                    val -= t2[((j * o + m1) * v + b) * v + a] * ERI(m1, i, k, o + c);
                                    val -= t2[((j * o + m1) * v + b) * v + c] * ERI(m1, k, i, o + a);
                                    val -= t2[((k * o + m1) * v + c) * v + a] * ERI(m1, i, j, o + b);
                                    val -= t2[((k * o + m1) * v + c) * v + b] * ERI(m1, j, i, o + a);
                                }
                                w3[(a * v + b) * v + c] = val;
                                v3b[(a * v + b) * v + c] = val + t1[i * v + a] * ERI(j, o + b, k, o + c) + t1[j * v + b] * ERI(i, o + a, k, o + c) + t1[k * v + c] * ERI(i, o + a, j, o + b);
                            }
                    double sum_abc = 0.0;
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t c = 0; c < v; c++) {
                                const float wabc = w3[(a * v + b) * v + c], wbca = w3[(b * v + c) * v + a],
                                            wcab = w3[(c * v + a) * v + b], wacb = w3[(a * v + c) * v + b],
                                            wbac = w3[(b * v + a) * v + c], wcba = w3[(c * v + b) * v + a];
                                const float num = (4.0f * wabc + wbca + wcab - 2.0f * wacb - 2.0f * wbac - 2.0f * wcba) * v3b[(a * v + b) * v + c];
                                const float den = eijk - (float)(w->eps[core + o + a] + w->eps[core + o + b] + w->eps[core + o + c]);
                                sum_abc += (double)(num / den);
                            }
                    et += 2.0 * sym * sum_abc;
                }
            }
        }
        ec += et;
        gdft_arena_free(tmark);
    }

    /* no non-finite correlation energy leaves with st==0, from any leg or the (T) correction above */
    if (!isfinite(ec)) {
        free(eri), free(t1), free(t2), free(r1), free(r2), free(tau), free(tau_t), free(foo), free(fvv),
            free(loo), free(lvv), free(fov), free(woo), free(wvv), free(wvoov), free(wvovo);
        for (int i = 0; i < CC_DIIS; i++)
            free(d_x[i]), free(d_e[i]);
        return -1;
    }

#undef ERI
    *e_corr = ec;
    if (out_t1)
        *out_t1 = t1;
    else
        free(t1);
    if (out_t2)
        *out_t2 = t2;
    else
        free(t2);
    if (out_eri)
        *out_eri = eri;
    else
        free(eri);
    free(r1), free(r2), free(tau), free(tau_t), free(foo), free(fvv),
        free(loo), free(lvv), free(fov), free(woo), free(wvv), free(wvoov), free(wvovo);
    for (int i = 0; i < CC_DIIS; i++)
        free(d_x[i]), free(d_e[i]);
    return 0;
}

int gdft_cc_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int triples, double *e_corr) {
    return gdft_posthf_cc(w, job, mol, triples ? 1 : 0, e_corr);
}

int gdft_posthf_cc(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind, double *e_corr) {
    /* CC/QCI/CI MaxCyc and Convergence override the defaults; non-positive keeps CC_MAXIT/CC_TOL */
    const int maxit = job->cc_maxcyc > 0 ? job->cc_maxcyc : CC_MAXIT;
    const float tol = job->cc_tol > 0.0f ? job->cc_tol : CC_TOL;
    return posthf_cc_capped(w, job, mol, kind, maxit, tol, e_corr, NULL, NULL, NULL);
}

/* Hessenberg reduction + Francis QR (EISPACK elmhes/hqr2) for small real non-symmetric matrices (n <= 32).
 * Returns 0 on convergence, writing eigenvalues (wr, wi) and right eigenvectors in columns of z[n*n]. */
static int eom_hqr2(int n, double *a, double *wr, double *wi, double *z) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            z[i * n + j] = (i == j) ? 1.0 : 0.0;
    /* Reduce a to upper Hessenberg form, accumulating transformations in z */
    for (int m = 1; m < n - 1; m++) {
        double x = 0.0;
        int i_piv = m;
        for (int j = m; j < n; j++) {
            if (fabs(a[j * n + (m - 1)]) > fabs(x)) {
                x = a[j * n + (m - 1)];
                i_piv = j;
            }
        }
        if (i_piv != m) {
            for (int j = m - 1; j < n; j++) {
                double t = a[i_piv * n + j];
                a[i_piv * n + j] = a[m * n + j];
                a[m * n + j] = t;
            }
            for (int j = 0; j < n; j++) {
                double t = a[j * n + i_piv];
                a[j * n + i_piv] = a[j * n + m];
                a[j * n + m] = t;
                t = z[j * n + i_piv];
                z[j * n + i_piv] = z[j * n + m];
                z[j * n + m] = t;
            }
        }
        if (x != 0.0) {
            for (int i = m + 1; i < n; i++) {
                double y = a[i * n + (m - 1)];
                if (y != 0.0) {
                    y /= x;
                    a[i * n + (m - 1)] = y;
                    for (int j = m; j < n; j++)
                        a[i * n + j] -= y * a[m * n + j];
                    for (int j = 0; j < n; j++)
                        a[j * n + m] += y * a[j * n + i];
                    for (int j = 0; j < n; j++)
                        z[j * n + m] += y * z[j * n + i];
                }
            }
        }
    }
    double norm = 0.0;
    for (int i = 0; i < n; i++)
        for (int j = (i > 0 ? i - 1 : 0); j < n; j++)
            norm += fabs(a[i * n + j]);
    int nn = n - 1;
    double t = 0.0;
    while (nn >= 0) {
        int its = 0;
        int l;
        do {
            for (l = nn; l >= 1; l--) {
                double s = fabs(a[(l - 1) * n + (l - 1)]) + fabs(a[l * n + l]);
                if (s == 0.0)
                    s = norm;
                if (fabs(a[l * n + (l - 1)]) <= 1e-13 * s) {
                    a[l * n + (l - 1)] = 0.0;
                    break;
                }
            }
            double x = a[nn * n + nn];
            if (l == nn) {
                wr[nn] = a[nn * n + nn] = x + t;
                wi[nn] = 0.0;
                nn--;
            } else {
                double y = a[(nn - 1) * n + (nn - 1)];
                double w = a[nn * n + (nn - 1)] * a[(nn - 1) * n + nn];
                if (l == nn - 1) {
                    double p = 0.5 * (y - x);
                    double q = p * p + w;
                    double zz = sqrt(fabs(q));
                    x += t;
                    a[nn * n + nn] = x;
                    a[(nn - 1) * n + (nn - 1)] = y + t;
                    if (q >= 0.0) {
                        zz = p + (p >= 0.0 ? zz : -zz);
                        wr[nn - 1] = wr[nn] = x + zz;
                        if (zz != 0.0)
                            wr[nn] = x - w / zz;
                        wi[nn - 1] = wi[nn] = 0.0;
                        x = a[nn * n + (nn - 1)];
                        double s = fabs(x) + fabs(zz);
                        p = x / s;
                        q = zz / s;
                        double r = sqrt(p * p + q * q);
                        p /= r;
                        q /= r;
                        for (int j = nn - 1; j < n; j++) {
                            zz = a[(nn - 1) * n + j];
                            a[(nn - 1) * n + j] = q * zz + p * a[nn * n + j];
                            a[nn * n + j] = q * a[nn * n + j] - p * zz;
                        }
                        for (int i = 0; i <= nn; i++) {
                            zz = a[i * n + (nn - 1)];
                            a[i * n + (nn - 1)] = q * zz + p * a[i * n + nn];
                            a[i * n + nn] = q * a[i * n + nn] - p * zz;
                        }
                        for (int i = 0; i < n; i++) {
                            zz = z[i * n + (nn - 1)];
                            z[i * n + (nn - 1)] = q * zz + p * z[i * n + nn];
                            z[i * n + nn] = q * z[i * n + nn] - p * zz;
                        }
                    } else {
                        wr[nn - 1] = wr[nn] = x + p;
                        wi[nn - 1] = zz;
                        wi[nn] = -zz;
                    }
                    nn -= 2;
                } else {
                    if (its == 60)
                        return -1;
                    if (its == 10 || its == 20) {
                        t += x;
                        for (int i = 0; i <= nn; i++)
                            a[i * n + i] -= x;
                        double s = fabs(a[nn * n + (nn - 1)]) + fabs(a[(nn - 1) * n + (nn - 2)]);
                        y = x = 0.75 * s;
                        w = -0.4375 * s * s;
                    }
                    its++;
                    int m;
                    double p = 0.0, q = 0.0, r = 0.0;
                    for (m = nn - 2; m >= l; m--) {
                        double zz = a[m * n + m];
                        r = x - zz;
                        double s = y - zz;
                        p = (r * s - w) / a[(m + 1) * n + m] + a[m * n + (m + 1)];
                        q = a[(m + 1) * n + (m + 1)] - zz - r - s;
                        r = a[(m + 2) * n + (m + 1)];
                        s = fabs(p) + fabs(q) + fabs(r);
                        p /= s;
                        q /= s;
                        r /= s;
                        if (m == l)
                            break;
                        double u = fabs(a[m * n + (m - 1)]) * (fabs(q) + fabs(r));
                        double v = fabs(p) * (fabs(a[(m - 1) * n + (m - 1)]) + fabs(zz) + fabs(a[(m + 1) * n + (m + 1)]));
                        if (u <= 1e-13 * v)
                            break;
                    }
                    for (int i = m + 2; i <= nn; i++) {
                        a[i * n + (i - 2)] = 0.0;
                        if (i != m + 2)
                            a[i * n + (i - 3)] = 0.0;
                    }
                    for (int k = m; k < nn; k++) {
                        int notlast = (k != nn - 1);
                        if (k != m) {
                            p = a[k * n + (k - 1)];
                            q = a[(k + 1) * n + (k - 1)];
                            r = notlast ? a[(k + 2) * n + (k - 1)] : 0.0;
                            x = fabs(p) + fabs(q) + fabs(r);
                            if (x == 0.0)
                                continue;
                            p /= x;
                            q /= x;
                            r /= x;
                        }
                        double s = sqrt(p * p + q * q + r * r);
                        if (p < 0.0)
                            s = -s;
                        if (k != m)
                            a[k * n + (k - 1)] = -s * x;
                        else if (l != m)
                            a[k * n + (k - 1)] = -a[k * n + (k - 1)];
                        p += s;
                        x = p / s;
                        y = q / s;
                        double zz = r / s;
                        q /= p;
                        r /= p;
                        for (int j = k; j < n; j++) {
                            p = a[k * n + j] + q * a[(k + 1) * n + j];
                            if (notlast) {
                                p += r * a[(k + 2) * n + j];
                                a[(k + 2) * n + j] -= p * zz;
                            }
                            a[(k + 1) * n + j] -= p * y;
                            a[k * n + j] -= p * x;
                        }
                        int mmin = (nn < k + 3) ? nn : (k + 3);
                        for (int i = 0; i <= mmin; i++) {
                            p = x * a[i * n + k] + y * a[i * n + (k + 1)];
                            if (notlast) {
                                p += zz * a[i * n + (k + 2)];
                                a[i * n + (k + 2)] -= p * r;
                            }
                            a[i * n + (k + 1)] -= p * q;
                            a[i * n + k] -= p;
                        }
                        for (int i = 0; i < n; i++) {
                            p = x * z[i * n + k] + y * z[i * n + (k + 1)];
                            if (notlast) {
                                p += zz * z[i * n + (k + 2)];
                                z[i * n + (k + 2)] -= p * r;
                            }
                            z[i * n + (k + 1)] -= p * q;
                            z[i * n + k] -= p;
                        }
                    }
                }
            }
        } while (l + 1 < nn);
    }
    /* Backsubstitute on real Schur form to get right eigenvectors for real eigenvalues */
    if (norm == 0.0)
        return 0;
    for (int en = n - 1; en >= 0; en--) {
        double p = wr[en], q = wi[en];
        if (q == 0.0) {
            int l = en;
            a[en * n + en] = 1.0;
            for (int i = en - 1; i >= 0; i--) {
                double w = a[i * n + i] - p;
                double r = 0.0;
                for (int j = l; j <= en; j++)
                    r += a[i * n + j] * a[j * n + en];
                if (wi[i] < 0.0) {
                    l = i;
                } else {
                    l = i;
                    if (wi[i] == 0.0) {
                        double t2 = (w != 0.0) ? w : (1e-13 * norm);
                        a[i * n + en] = -r / t2;
                    } else {
                        double x = a[i * n + (i + 1)];
                        double y = a[(i + 1) * n + i];
                        double t2 = (x * 0.0 - r * (wr[i] - p)); /* real RHS only */
                        double r2 = 0.0;
                        for (int j = i + 1; j <= en; j++)
                            r2 += a[(i + 1) * n + j] * a[j * n + en];
                        double t3 = (x * r2 - r * (wr[i] - p));
                        (void)t2;
                        double denom = w * (wr[i] - p) - x * y;
                        a[i * n + en] = (fabs(denom) > 1e-14 * norm) ? t3 / denom : 0.0;
                    }
                }
            }
        }
    }
    /* Multiply by Schur vectors z */
    double *tmp = malloc((size_t)n * sizeof(double));
    if (!tmp)
        return -1;
    for (int j = 0; j < n; j++) {
        if (wi[j] != 0.0)
            continue;
        for (int i = 0; i < n; i++) {
            double s = 0.0;
            for (int k = 0; k <= j; k++)
                s += z[i * n + k] * a[k * n + j];
            tmp[i] = s;
        }
        double nrm = 0.0;
        for (int i = 0; i < n; i++)
            nrm += tmp[i] * tmp[i];
        nrm = nrm > 0.0 ? sqrt(nrm) : 1.0;
        for (int i = 0; i < n; i++)
            z[i * n + j] = tmp[i] / nrm;
    }
    free(tmp);
    return 0;
}

/* Exact EOM-CCSD (Hbar - E_CC) * R matrix-vector product (analytic linearization of CCSD residual). */
static void eom_sigma(const gdft_blas *bl, int64_t o, int64_t v, int64_t m, const double *restrict eps, int64_t core,
    const float *restrict eri, const float *restrict t1, const float *restrict t2, const float *restrict tau,
    const float *restrict foo, const float *restrict fvv, const float *restrict fov, const float *restrict loo,
    const float *restrict lvv, const float *restrict woo, const float *restrict wvv, const float *restrict wvoov,
    const float *restrict wvovo, const float *restrict r1, const float *restrict r2, float *restrict s1,
    float *restrict s2, float *restrict dtau, float *restrict dtau_t, float *restrict dfoo, float *restrict dfvv,
    float *restrict dfov, float *restrict dloo, float *restrict dlvv, float *restrict dwoo, float *restrict dwvv,
    float *restrict dwvoov, float *restrict dwvovo) {
#define ERI(p, q, r, s) eri[(((int64_t)(p) * m + (q)) * m + (r)) * m + (s)]
    const int64_t o2 = o * o, v2 = v * v;
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++) {
                    const int64_t idx = ((i * o + j) * v + a) * v + b;
                    const float tv = r2[idx] + r1[i * v + a] * t1[j * v + b] + t1[i * v + a] * r1[j * v + b];
                    dtau[idx] = tv;
                    dtau_t[((a * v + b) * o + i) * o + j] = tv;
                }
    for (int64_t k = 0; k < o; k++)
        for (int64_t c = 0; c < v; c++) {
            float s = 0.0f;
            for (int64_t l = 0; l < o; l++)
                for (int64_t d = 0; d < v; d++)
                    s += (2.0f * ERI(k, o + c, l, o + d) - ERI(k, o + d, l, o + c)) * r1[l * v + d];
            dfov[k * v + c] = s;
        }
    for (int64_t k = 0; k < o; k++)
        for (int64_t i = 0; i < o; i++) {
            float s = 0.0f;
            for (int64_t l = 0; l < o; l++)
                for (int64_t d = 0; d < v; d++)
                    for (int64_t c = 0; c < v; c++)
                        s += (2.0f * ERI(k, o + c, l, o + d) - ERI(k, o + d, l, o + c)) * dtau[((i * o + l) * v + c) * v + d];
            dfoo[k * o + i] = s;
            float sl = s;
            for (int64_t l = 0; l < o; l++)
                for (int64_t c = 0; c < v; c++)
                    sl += (2.0f * ERI(l, o + c, k, i) - ERI(k, o + c, l, i)) * r1[l * v + c];
            dloo[k * o + i] = sl;
        }
    for (int64_t a = 0; a < v; a++)
        for (int64_t c = 0; c < v; c++) {
            float s = 0.0f;
            for (int64_t k = 0; k < o; k++)
                for (int64_t l = 0; l < o; l++)
                    for (int64_t d = 0; d < v; d++)
                        s -= (2.0f * ERI(k, o + c, l, o + d) - ERI(k, o + d, l, o + c)) * dtau[((k * o + l) * v + a) * v + d];
            dfvv[a * v + c] = s;
            float sl = s;
            for (int64_t k = 0; k < o; k++)
                for (int64_t d = 0; d < v; d++)
                    sl += (2.0f * ERI(k, o + d, o + a, o + c) - ERI(k, o + c, o + a, o + d)) * r1[k * v + d];
            dlvv[a * v + c] = sl;
        }
    for (int64_t k = 0; k < o; k++)
        for (int64_t l = 0; l < o; l++)
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++) {
                    float s = 0.0f;
                    for (int64_t c = 0; c < v; c++)
                        s += ERI(l, o + c, k, i) * r1[j * v + c] + ERI(k, o + c, l, j) * r1[i * v + c];
                    for (int64_t c = 0; c < v; c++)
                        for (int64_t d = 0; d < v; d++)
                            s += ERI(k, o + c, l, o + d) * dtau[((i * o + j) * v + c) * v + d];
                    dwoo[((k * o + l) * o + i) * o + j] = s;
                }
    for (int64_t a = 0; a < v; a++)
        for (int64_t b = 0; b < v; b++)
            for (int64_t c = 0; c < v; c++)
                for (int64_t d = 0; d < v; d++) {
                    float s = 0.0f;
                    for (int64_t k = 0; k < o; k++)
                        s -= ERI(k, o + d, o + a, o + c) * r1[k * v + b] + ERI(k, o + c, o + b, o + d) * r1[k * v + a];
                    dwvv[((a * v + b) * v + c) * v + d] = s;
                }
    for (int64_t a = 0; a < v; a++)
        for (int64_t k = 0; k < o; k++)
            for (int64_t i = 0; i < o; i++)
                for (int64_t c = 0; c < v; c++) {
                    float d1 = 0.0f, d2 = 0.0f;
                    for (int64_t d = 0; d < v; d++) {
                        d1 += ERI(k, o + c, o + a, o + d) * r1[i * v + d];
                        d2 += ERI(k, o + d, o + a, o + c) * r1[i * v + d];
                    }
                    for (int64_t l = 0; l < o; l++) {
                        d1 -= ERI(k, o + c, l, i) * r1[l * v + a];
                        d2 -= ERI(l, o + c, k, i) * r1[l * v + a];
                        for (int64_t d = 0; d < v; d++) {
                            const float e_ldkc = ERI(l, o + d, k, o + c);
                            const float e_lckd = ERI(l, o + c, k, o + d);
                            const float r_ilda = r2[((i * o + l) * v + d) * v + a];
                            const float r_ilad = r2[((i * o + l) * v + a) * v + d];
                            const float dr1 = r1[i * v + d] * t1[l * v + a] + t1[i * v + d] * r1[l * v + a];
                            d1 += e_ldkc * (r_ilad - 0.5f * r_ilda - dr1) - 0.5f * e_lckd * r_ilad;
                            d2 -= e_lckd * (0.5f * r_ilda + dr1);
                        }
                    }
                    dwvoov[((a * o + k) * o + i) * v + c] = d1;
                    dwvovo[((a * o + k) * v + c) * o + i] = d2;
                }
    /* s1 */
    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++) {
            float r = (float)(eps[core + o + a] - eps[core + i]) * r1[i * v + a];
            for (int64_t c = 0; c < v; c++)
                r += dfvv[a * v + c] * t1[i * v + c] + fvv[a * v + c] * r1[i * v + c];
            for (int64_t k = 0; k < o; k++)
                r -= dfoo[k * o + i] * t1[k * v + a] + foo[k * o + i] * r1[k * v + a];
            for (int64_t k = 0; k < o; k++)
                for (int64_t c = 0; c < v; c++) {
                    const float tv = 2.0f * t2[((k * o + i) * v + c) * v + a] - t2[((i * o + k) * v + c) * v + a]
                        + t1[i * v + c] * t1[k * v + a];
                    const float rv = 2.0f * r2[((k * o + i) * v + c) * v + a] - r2[((i * o + k) * v + c) * v + a]
                        + r1[i * v + c] * t1[k * v + a] + t1[i * v + c] * r1[k * v + a];
                    r += dfov[k * v + c] * tv + fov[k * v + c] * rv;
                    r += (2.0f * ERI(k, o + c, o + a, i) - ERI(k, i, o + a, o + c)) * r1[k * v + c];
                }
            for (int64_t k = 0; k < o; k++)
                for (int64_t c = 0; c < v; c++)
                    for (int64_t d = 0; d < v; d++) {
                        const float e_kdac = ERI(k, o + d, o + a, o + c);
                        const float e_kcad = ERI(k, o + c, o + a, o + d);
                        const float rv = r2[((i * o + k) * v + c) * v + d]
                            + r1[k * v + d] * t1[i * v + c] + t1[k * v + d] * r1[i * v + c];
                        r += (2.0f * e_kdac - e_kcad) * rv;
                    }
            for (int64_t k = 0; k < o; k++)
                for (int64_t l = 0; l < o; l++)
                    for (int64_t c = 0; c < v; c++) {
                        const float e_lcki = ERI(l, o + c, k, i);
                        const float e_kcli = ERI(k, o + c, l, i);
                        const float rv = r2[((k * o + l) * v + a) * v + c]
                            + r1[l * v + c] * t1[k * v + a] + t1[l * v + c] * r1[k * v + a];
                        r -= (2.0f * e_lcki - e_kcli) * rv;
                    }
            s1[i * v + a] = r;
        }
    /* s2 */
    bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, v2, o2, 1.0f, woo, o2, dtau, v2, 0.0f, s2, v2);
    bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, v2, o2, 1.0f, dwoo, o2, tau, v2, 1.0f, s2, v2);
    {
        const gdft_mark tmark = gdft_arena_mark();
        float *vvtau = gdft_take((size_t)(v2 * o2) * sizeof(float));
        float *tau_t = gdft_take((size_t)(v2 * o2) * sizeof(float));
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        tau_t[((a * v + b) * o + i) * o + j] = tau[((i * o + j) * v + a) * v + b];
        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2, o2, v2, 1.0f, wvv, v2, dtau_t, o2, 0.0f, vvtau, o2);
        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2, o2, v2, 1.0f, dwvv, v2, tau_t, o2, 1.0f, vvtau, o2);
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        s2[((i * o + j) * v + a) * v + b] += vvtau[((a * v + b) * o + i) * o + j];
        gdft_arena_free(tmark);
    }
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++) {
                    const int64_t idx = ((i * o + j) * v + a) * v + b;
                    float r = s2[idx] + (float)(eps[core + o + a] + eps[core + o + b] - eps[core + i] - eps[core + j]) * r2[idx];
                    for (int64_t c = 0; c < v; c++) {
                        float abic = ERI(o + a, o + c, i, o + b);
                        float bajc = ERI(o + b, o + c, j, o + a);
                        float dabic = 0.0f, dbajc = 0.0f;
                        for (int64_t k = 0; k < o; k++) {
                            abic -= ERI(k, i, o + b, o + c) * t1[k * v + a];
                            bajc -= ERI(k, j, o + a, o + c) * t1[k * v + b];
                            dabic -= ERI(k, i, o + b, o + c) * r1[k * v + a];
                            dbajc -= ERI(k, j, o + a, o + c) * r1[k * v + b];
                        }
                        r += abic * r1[j * v + c] + dabic * t1[j * v + c] + bajc * r1[i * v + c] + dbajc * t1[i * v + c];
                        r += dlvv[a * v + c] * t2[((i * o + j) * v + c) * v + b] + lvv[a * v + c] * r2[((i * o + j) * v + c) * v + b];
                        r += dlvv[b * v + c] * t2[((j * o + i) * v + c) * v + a] + lvv[b * v + c] * r2[((j * o + i) * v + c) * v + a];
                    }
                    for (int64_t k = 0; k < o; k++) {
                        float akij = ERI(k, i, o + a, j);
                        float bkji = ERI(k, j, o + b, i);
                        float dakij = 0.0f, dbkji = 0.0f;
                        for (int64_t c = 0; c < v; c++) {
                            akij += ERI(k, o + c, o + a, i) * t1[j * v + c];
                            bkji += ERI(k, o + c, o + b, j) * t1[i * v + c];
                            dakij += ERI(k, o + c, o + a, i) * r1[j * v + c];
                            dbkji += ERI(k, o + c, o + b, j) * r1[i * v + c];
                        }
                        r -= akij * r1[k * v + b] + dakij * t1[k * v + b] + bkji * r1[k * v + a] + dbkji * t1[k * v + a];
                        r -= dloo[k * o + i] * t2[((k * o + j) * v + a) * v + b] + loo[k * o + i] * r2[((k * o + j) * v + a) * v + b];
                        r -= dloo[k * o + j] * t2[((k * o + i) * v + b) * v + a] + loo[k * o + j] * r2[((k * o + i) * v + b) * v + a];
                    }
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t c = 0; c < v; c++) {
                            const float va = wvoov[((a * o + k) * o + i) * v + c];
                            const float vb = wvoov[((b * o + k) * o + j) * v + c];
                            const float wa = wvovo[((a * o + k) * v + c) * o + i];
                            const float wb = wvovo[((b * o + k) * v + c) * o + j];
                            const float dva = dwvoov[((a * o + k) * o + i) * v + c];
                            const float dvb = dwvoov[((b * o + k) * o + j) * v + c];
                            const float dwa = dwvovo[((a * o + k) * v + c) * o + i];
                            const float dwb = dwvovo[((b * o + k) * v + c) * o + j];
                            r += (2.0f * va - wa) * r2[((k * o + j) * v + c) * v + b] + (2.0f * dva - dwa) * t2[((k * o + j) * v + c) * v + b];
                            r += (2.0f * vb - wb) * r2[((k * o + i) * v + c) * v + a] + (2.0f * dvb - dwb) * t2[((k * o + i) * v + c) * v + a];
                            r -= va * r2[((k * o + j) * v + b) * v + c] + dva * t2[((k * o + j) * v + b) * v + c];
                            r -= vb * r2[((k * o + i) * v + a) * v + c] + dvb * t2[((k * o + i) * v + a) * v + c];
                            r -= wvovo[((b * o + k) * v + c) * o + i] * r2[((k * o + j) * v + a) * v + c]
                                + dwvovo[((b * o + k) * v + c) * o + i] * t2[((k * o + j) * v + a) * v + c];
                            r -= wvovo[((a * o + k) * v + c) * o + j] * r2[((k * o + i) * v + b) * v + c]
                                + dwvovo[((a * o + k) * v + c) * o + j] * t2[((k * o + i) * v + b) * v + c];
                        }
                    s2[idx] = r;
                }
#undef ERI
}

static int cc_grad_core(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind, int64_t core,
    int64_t o, int64_t v, const float *t1, const float *t2, const float *eri, double *grad);

int gdft_eomcc_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int is_sacci, gdft_res *res) {
    (void)is_sacci;
    double ec = 0.0;
    /* EOM MaxCyc/Convergence cap the reused ground-state solve; 0 keeps the CC defaults, not the CC job caps */
    const int maxit = job->eom_maxcyc > 0 ? job->eom_maxcyc : CC_MAXIT;
    const float tol = job->eom_conv > 0.0f ? job->eom_conv : CC_TOL;
    float *t1 = NULL, *t2 = NULL, *eri = NULL;
    if (posthf_cc_capped(w, job, mol, 0, maxit, tol, &ec, &t1, &t2, &eri) != 0)
        return -1;
    res->e_corr = ec;
    res->energy += ec;
    /* Gen NZCore stages extra frozen core; 0 keeps the nfrozen default bit-identically */
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t o = mol->nel[0] - core, v = w->nmo - mol->nel[0], m = o + v;
    if (o <= 0 || v <= 0)
        return free(t1), free(t2), free(eri), 0;
    const int64_t nov = o * v, o2 = o * o, v2 = v * v, namp = nov + o2 * v2;
    const int nst = job->nstates > 0 ? (job->nstates < (int)nov ? job->nstates : (int)nov) : (3 < (int)nov ? 3 : (int)nov);

    /* Precompute converged ground-state intermediates for eom_sigma in gdft_arena */
    const gdft_mark emark = gdft_arena_mark();
    float *tau = gdft_take((size_t)(o2 * v2) * sizeof(float));
    float *foo = gdft_take((size_t)o2 * sizeof(float)), *fvv = gdft_take((size_t)v2 * sizeof(float));
    float *loo = gdft_take((size_t)o2 * sizeof(float)), *lvv = gdft_take((size_t)v2 * sizeof(float));
    float *fov = gdft_take((size_t)nov * sizeof(float));
    float *woo = gdft_take((size_t)(o2 * o2) * sizeof(float)), *wvv = gdft_take((size_t)(v2 * v2) * sizeof(float));
    float *wvoov = gdft_take((size_t)(o2 * v2) * sizeof(float)), *wvovo = gdft_take((size_t)(o2 * v2) * sizeof(float));
    float *dtau = gdft_take((size_t)(o2 * v2) * sizeof(float)), *dtau_t = gdft_take((size_t)(o2 * v2) * sizeof(float));
    float *dfoo = gdft_take((size_t)o2 * sizeof(float)), *dfvv = gdft_take((size_t)v2 * sizeof(float));
    float *dloo = gdft_take((size_t)o2 * sizeof(float)), *dlvv = gdft_take((size_t)v2 * sizeof(float));
    float *dfov = gdft_take((size_t)nov * sizeof(float));
    float *dwoo = gdft_take((size_t)(o2 * o2) * sizeof(float)), *dwvv = gdft_take((size_t)(v2 * v2) * sizeof(float));
    float *dwvoov = gdft_take((size_t)(o2 * v2) * sizeof(float)), *dwvovo = gdft_take((size_t)(o2 * v2) * sizeof(float));
    if (!tau || !foo || !fvv || !loo || !lvv || !fov || !woo || !wvv || !wvoov || !wvovo
        || !dtau || !dtau_t || !dfoo || !dfvv || !dloo || !dlvv || !dfov || !dwoo || !dwvv || !dwvoov || !dwvovo) {
        gdft_arena_free(emark);
        free(t1), free(t2), free(eri);
        return -1;
    }
#define ERI(p, q, r, s) eri[(((int64_t)(p) * m + (q)) * m + (r)) * m + (s)]
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++)
                    tau[((i * o + j) * v + a) * v + b] = t2[((i * o + j) * v + a) * v + b] + t1[i * v + a] * t1[j * v + b];
    for (int64_t k = 0; k < o; k++)
        for (int64_t c = 0; c < v; c++) {
            float s = 0.0f;
            for (int64_t l = 0; l < o; l++)
                for (int64_t d = 0; d < v; d++)
                    s += (2.0f * ERI(k, o + c, l, o + d) - ERI(k, o + d, l, o + c)) * t1[l * v + d];
            fov[k * v + c] = s;
        }
    for (int64_t k = 0; k < o; k++)
        for (int64_t i = 0; i < o; i++) {
            float s = 0.0f;
            for (int64_t l = 0; l < o; l++)
                for (int64_t d = 0; d < v; d++)
                    for (int64_t c = 0; c < v; c++)
                        s += (2.0f * ERI(k, o + c, l, o + d) - ERI(k, o + d, l, o + c)) * tau[((i * o + l) * v + c) * v + d];
            foo[k * o + i] = s;
            float sl = s;
            for (int64_t l = 0; l < o; l++)
                for (int64_t c = 0; c < v; c++)
                    sl += (2.0f * ERI(l, o + c, k, i) - ERI(k, o + c, l, i)) * t1[l * v + c];
            loo[k * o + i] = sl;
        }
    for (int64_t a = 0; a < v; a++)
        for (int64_t c = 0; c < v; c++) {
            float s = 0.0f;
            for (int64_t k = 0; k < o; k++)
                for (int64_t l = 0; l < o; l++)
                    for (int64_t d = 0; d < v; d++)
                        s -= (2.0f * ERI(k, o + c, l, o + d) - ERI(k, o + d, l, o + c)) * tau[((k * o + l) * v + a) * v + d];
            fvv[a * v + c] = s;
            float sl = s;
            for (int64_t k = 0; k < o; k++)
                for (int64_t d = 0; d < v; d++)
                    sl += (2.0f * ERI(k, o + d, o + a, o + c) - ERI(k, o + c, o + a, o + d)) * t1[k * v + d];
            lvv[a * v + c] = sl;
        }
    for (int64_t k = 0; k < o; k++)
        for (int64_t l = 0; l < o; l++)
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++) {
                    float s = ERI(k, i, l, j);
                    for (int64_t c = 0; c < v; c++)
                        s += ERI(l, o + c, k, i) * t1[j * v + c] + ERI(k, o + c, l, j) * t1[i * v + c];
                    for (int64_t c = 0; c < v; c++)
                        for (int64_t d = 0; d < v; d++)
                            s += ERI(k, o + c, l, o + d) * tau[((i * o + j) * v + c) * v + d];
                    woo[((k * o + l) * o + i) * o + j] = s;
                }
    for (int64_t a = 0; a < v; a++)
        for (int64_t b = 0; b < v; b++)
            for (int64_t c = 0; c < v; c++)
                for (int64_t d = 0; d < v; d++) {
                    float s = ERI(o + a, o + c, o + b, o + d);
                    for (int64_t k = 0; k < o; k++)
                        s -= ERI(k, o + d, o + a, o + c) * t1[k * v + b] + ERI(k, o + c, o + b, o + d) * t1[k * v + a];
                    wvv[((a * v + b) * v + c) * v + d] = s;
                }
    for (int64_t a = 0; a < v; a++)
        for (int64_t k = 0; k < o; k++)
            for (int64_t i = 0; i < o; i++)
                for (int64_t c = 0; c < v; c++) {
                    float s1 = ERI(k, o + c, o + a, i);
                    float s2 = ERI(k, i, o + a, o + c);
                    for (int64_t d = 0; d < v; d++) {
                        s1 += ERI(k, o + c, o + a, o + d) * t1[i * v + d];
                        s2 += ERI(k, o + d, o + a, o + c) * t1[i * v + d];
                    }
                    for (int64_t l = 0; l < o; l++) {
                        s1 -= ERI(k, o + c, l, i) * t1[l * v + a];
                        s2 -= ERI(l, o + c, k, i) * t1[l * v + a];
                        for (int64_t d = 0; d < v; d++) {
                            const float e_ldkc = ERI(l, o + d, k, o + c);
                            const float e_lckd = ERI(l, o + c, k, o + d);
                            const float t_ilda = t2[((i * o + l) * v + d) * v + a];
                            const float t_ilad = t2[((i * o + l) * v + a) * v + d];
                            s1 += e_ldkc * (t_ilad - 0.5f * t_ilda - t1[i * v + d] * t1[l * v + a]) - 0.5f * e_lckd * t_ilad;
                            s2 -= e_lckd * (0.5f * t_ilda + t1[i * v + d] * t1[l * v + a]);
                        }
                    }
                    wvoov[((a * o + k) * o + i) * v + c] = s1;
                    wvovo[((a * o + k) * v + c) * o + i] = s2;
                }

    /* Seed subspace with CIS eigenvectors */
    enum { EOM_MSUB = 48, EOM_MAXDAV = 60 };
    const int max_sub = (int)namp < EOM_MSUB ? (int)namp : EOM_MSUB;
    int k0 = nst + 4;
    if (k0 > (int)nov)
        k0 = (int)nov;
    if (k0 > max_sub)
        k0 = max_sub;
    float *cis_h = gdft_take((size_t)(nov * nov) * sizeof(float));
    float *cis_e = gdft_take((size_t)nov * sizeof(float));
    float *diag = gdft_take((size_t)namp * sizeof(float));
    float *B = gdft_take((size_t)(EOM_MSUB * namp) * sizeof(float));
    float *S = gdft_take((size_t)(EOM_MSUB * namp) * sizeof(float));
    float *res_v = gdft_take((size_t)namp * sizeof(float));
    float *Bnew = gdft_take((size_t)(EOM_MSUB * namp) * sizeof(float));
    if (!cis_h || !cis_e || !diag || !B || !S || !res_v || !Bnew) {
        gdft_arena_free(emark);
        free(t1), free(t2), free(eri);
        return -1;
    }
    memset(B, 0, (size_t)(EOM_MSUB * namp) * sizeof(float));
    memset(S, 0, (size_t)(EOM_MSUB * namp) * sizeof(float));
    for (int64_t ia = 0; ia < nov; ia++) {
        const int64_t i = ia / v, a = ia % v;
        diag[ia] = (float)(w->eps[core + o + a] - w->eps[core + i]);
        for (int64_t jb = 0; jb < nov; jb++) {
            const int64_t j = jb / v, b = jb % v;
            float val = (ia == jb) ? diag[ia] : 0.0f;
            val += 2.0f * ERI(i, o + a, j, o + b) - ERI(i, j, o + a, o + b);
            cis_h[ia * nov + jb] = val;
        }
    }
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++)
                    diag[nov + ((i * o + j) * v + a) * v + b]
                        = (float)(w->eps[core + o + a] + w->eps[core + o + b] - w->eps[core + i] - w->eps[core + j]);
#undef ERI
    gdft_eigh_f32(job->bl, nov, cis_h, cis_e);
    for (int s = 0; s < k0; s++)
        memcpy(B + (size_t)s * (size_t)namp, cis_h + (size_t)s * (size_t)nov, (size_t)nov * sizeof(float));
    /* cis_h/cis_e stay in arena until emark free */

    int n_cur = k0, n_done = 0, best_take = 0;
    double out_e[EOM_MSUB] = { 0 };
    for (int dav = 0; dav < EOM_MAXDAV; dav++) {
        for (int j = n_done; j < n_cur; j++) {
            const float *bj = B + (size_t)j * (size_t)namp;
            float *sj = S + (size_t)j * (size_t)namp;
            eom_sigma(job->bl, o, v, m, w->eps, core, eri, t1, t2, tau, foo, fvv, fov, loo, lvv, woo, wvv, wvoov, wvovo,
                bj, bj + nov, sj, sj + nov, dtau, dtau_t, dfoo, dfvv, dfov, dloo, dlvv, dwoo, dwvv, dwvoov, dwvovo);
        }
        n_done = n_cur;
        double hsub[EOM_MSUB * EOM_MSUB], wr[EOM_MSUB], wi[EOM_MSUB], vr[EOM_MSUB * EOM_MSUB];
        for (int i = 0; i < n_cur; i++)
            for (int j = 0; j < n_cur; j++) {
                double d = 0.0;
                const float *bi = B + (size_t)i * (size_t)namp;
                const float *sj = S + (size_t)j * (size_t)namp;
                CC_VEC_REDUCE
                for (int64_t k = 0; k < namp; k++)
                    d += (double)bi[k] * (double)sj[k];
                hsub[i * n_cur + j] = d;
            }
        if (eom_hqr2(n_cur, hsub, wr, wi, vr) != 0)
            break;
        int ord[EOM_MSUB], nreal = 0;
        for (int i = 0; i < n_cur; i++) {
            /* Keep real positive roots AND the positive-imaginary half of any transient complex pair
             * so non-Hermitian root coalescence never drops a low-lying state from correction. */
            if (wr[i] > 1e-5 && wi[i] >= -1e-6)
                ord[nreal++] = i;
        }
        for (int i = 0; i < nreal; i++)
            for (int j = i + 1; j < nreal; j++)
                if (wr[ord[j]] < wr[ord[i]]) {
                    int tmp = ord[i];
                    ord[i] = ord[j], ord[j] = tmp;
                }
        const int take = nst < nreal ? nst : nreal;
        if (take >= best_take) {
            best_take = take;
            for (int s = 0; s < take; s++)
                out_e[s] = wr[ord[s]];
        }
        int all_conv = (take == nst);
        int n_add = 0;
        for (int s = 0; s < take; s++) {
            const int idx = ord[s];
            const double ev = wr[idx];
            const double eim = wi[idx];
            const int is_cplx = fabs(eim) >= 1e-6 && (idx + 1 < n_cur);
            if (is_cplx)
                all_conv = 0;
            memset(res_v, 0, (size_t)namp * sizeof(float));
            if (!is_cplx) {
                for (int j = 0; j < n_cur; j++) {
                    const float c = (float)vr[j * n_cur + idx];
                    const float cev = c * (float)ev;
                    const float *restrict bj = B + (size_t)j * (size_t)namp;
                    const float *restrict sj = S + (size_t)j * (size_t)namp;
#pragma omp simd
                    for (int64_t k = 0; k < namp; k++)
                        res_v[k] += c * sj[k] - cev * bj[k];
                }
            } else {
                /* Real part of H*v - (ev + i*eim)*v where v = vr[:,idx] + i*vr[:,idx+1] */
                for (int j = 0; j < n_cur; j++) {
                    const float cr = (float)vr[j * n_cur + idx];
                    const float ci = (float)vr[j * n_cur + idx + 1];
                    const float br_c = cr * (float)ev - ci * (float)eim;
                    const float *restrict bj = B + (size_t)j * (size_t)namp;
                    const float *restrict sj = S + (size_t)j * (size_t)namp;
#pragma omp simd
                    for (int64_t k = 0; k < namp; k++)
                        res_v[k] += cr * sj[k] - br_c * bj[k];
                }
            }
            double rnorm = 0.0;
            CC_VEC_REDUCE
            for (int64_t k = 0; k < namp; k++)
                rnorm += (double)res_v[k] * (double)res_v[k];
            rnorm = sqrt(rnorm);
            if (!is_cplx && rnorm < 1e-4)
                continue;
            all_conv = 0;
            if (n_cur + n_add >= max_sub)
                continue;
            for (int64_t k = 0; k < namp; k++) {
                float d = (float)ev - diag[k];
                if (fabsf(d) < 0.1f)
                    d = d >= 0.0f ? 0.1f : -0.1f;
                res_v[k] /= d;
            }
            for (int pass = 0; pass < 2; pass++) {
                for (int j = 0; j < n_cur + n_add; j++) {
                    const float *bj = B + (size_t)j * (size_t)namp;
                    double dot = 0.0;
                    CC_VEC_REDUCE
                    for (int64_t k = 0; k < namp; k++)
                        dot += (double)bj[k] * (double)res_v[k];
                    const float fdot = (float)dot;
#pragma omp simd
                    for (int64_t k = 0; k < namp; k++)
                        res_v[k] -= fdot * bj[k];
                }
            }
            double nrm = 0.0;
            CC_VEC_REDUCE
            for (int64_t k = 0; k < namp; k++)
                nrm += (double)res_v[k] * (double)res_v[k];
            nrm = sqrt(nrm);
            if (nrm > 1e-5) {
                float *bn = B + (size_t)(n_cur + n_add) * (size_t)namp;
                for (int64_t k = 0; k < namp; k++)
                    bn[k] = res_v[k] / (float)nrm;
                n_add++;
            }
        }
        if (all_conv || n_add == 0) {
            if (all_conv)
                break;
            /* Subspace full without convergence: collapse keeping at least k0 vectors */
            if (n_cur >= max_sub && nreal > 0) {
                int keep = take + 4;
                if (keep > nreal)
                    keep = nreal;
                if (keep > max_sub / 2)
                    keep = max_sub / 2;
                memset(Bnew, 0, (size_t)(keep * namp) * sizeof(float));
                int kept = 0;
                for (int s = 0; s < keep; s++) {
                    const int idx = ord[s];
                    float *dst = Bnew + (size_t)kept * (size_t)namp;
                    memset(dst, 0, (size_t)namp * sizeof(float));
                    for (int j = 0; j < n_cur; j++) {
                        const float c = (float)vr[j * n_cur + idx];
                        const float *bj = B + (size_t)j * (size_t)namp;
                        for (int64_t k = 0; k < namp; k++)
                            dst[k] += c * bj[k];
                    }
                    for (int pass = 0; pass < 2; pass++) {
                        for (int p = 0; p < kept; p++) {
                            const float *bp = Bnew + (size_t)p * (size_t)namp;
                            double dot = 0.0;
                            for (int64_t k = 0; k < namp; k++)
                                dot += (double)bp[k] * (double)dst[k];
                            for (int64_t k = 0; k < namp; k++)
                                dst[k] -= (float)dot * bp[k];
                        }
                    }
                    double nrm = 0.0;
                    for (int64_t k = 0; k < namp; k++)
                        nrm += (double)dst[k] * (double)dst[k];
                    nrm = sqrt(nrm);
                    if (nrm > 1e-5) {
                        for (int64_t k = 0; k < namp; k++)
                            dst[k] /= (float)nrm;
                        kept++;
                    }
                }
                if (kept > 0) {
                    memcpy(B, Bnew, (size_t)(kept * namp) * sizeof(float));
                    n_cur = kept;
                    n_done = 0;
                    continue;
                }
            }
            break;
        }
        n_cur += n_add;
    }

    if (res->states && res->state_cap > 0) {
        const int write_n = nst < res->state_cap ? nst : res->state_cap;
        for (int s = 0; s < write_n; s++) {
            memset(&res->states[s], 0, sizeof(gdft_state));
            res->states[s].ha = out_e[s] > 0.0 ? out_e[s] : 0.01;
            res->states[s].mult = 1;
            snprintf(res->states[s].sym, sizeof(res->states[s].sym), "A");
        }
        res->n_ex = write_n;
        if (job->root > 0 && job->root <= write_n)
            res->energy_root = res->energy + res->states[job->root - 1].ha;
    }
    int eom_st = 0;
    if (res->grad && o > 0 && v > 0) {
        /* Analytic EOM-CCSD gradient: CCSD ground-state + EOM (L, R) transition density */
        eom_st = cc_grad_core(w, job, mol, 0, core, o, v, t1, t2, eri, res->grad);
        if (!eom_st) {
            /* Compute right eigenvector R for target root in subspace B and add excited-state R*L density */
            const int target = (job->root > 0 && job->root <= nst) ? job->root - 1 : 0;
            double hsub[EOM_MSUB * EOM_MSUB], wr[EOM_MSUB], wi[EOM_MSUB], vr[EOM_MSUB * EOM_MSUB];
            for (int i = 0; i < n_cur; i++)
                for (int j = 0; j < n_cur; j++) {
                    double d = 0.0;
                    const float *bi = B + (size_t)i * (size_t)namp, *sj = S + (size_t)j * (size_t)namp;
                    for (int64_t k = 0; k < namp; k++)
                        d += (double)bi[k] * (double)sj[k];
                    hsub[i * n_cur + j] = d;
                }
            if (eom_hqr2(n_cur, hsub, wr, wi, vr) == 0) {
                int ord[EOM_MSUB], nreal = 0;
                for (int i = 0; i < n_cur; i++)
                    if (fabs(wi[i]) < 1e-6 && wr[i] > 1e-5)
                        ord[nreal++] = i;
                for (int i = 0; i < nreal; i++)
                    for (int j = i + 1; j < nreal; j++)
                        if (wr[ord[j]] < wr[ord[i]]) {
                            int tmp = ord[i];
                            ord[i] = ord[j], ord[j] = tmp;
                        }
                if (target < nreal) {
                    const int idx = ord[target];
                    float *rvec = calloc((size_t)namp, sizeof(float));
                    float *poo_e = calloc((size_t)(o * o + 1), sizeof(float));
                    float *pvv_e = calloc((size_t)(v * v + 1), sizeof(float));
                    float *pov_e = calloc((size_t)(nov + 1), sizeof(float));
                    const int64_t m2 = m * m;
                    float *g_e = calloc((size_t)(m2 * m2 + 1), sizeof(float));
                    if (rvec && poo_e && pvv_e && pov_e && g_e) {
                        for (int j = 0; j < n_cur; j++) {
                            const float c = (float)vr[j * n_cur + idx];
                            const float *bj = B + (size_t)j * (size_t)namp;
                            for (int64_t k = 0; k < namp; k++)
                                rvec[k] += c * bj[k];
                        }
                        double nrm = 0.0;
                        for (int64_t k = 0; k < nov; k++)
                            nrm += 2.0 * (double)rvec[k] * (double)rvec[k];
                        for (int64_t i = 0; i < o; i++)
                            for (int64_t j = 0; j < o; j++)
                                for (int64_t a = 0; a < v; a++)
                                    for (int64_t b = 0; b < v; b++)
                                        nrm += (double)rvec[nov + ((i * o + j) * v + a) * v + b]
                                            * (double)(2.0f * rvec[nov + ((i * o + j) * v + a) * v + b]
                                                - rvec[nov + ((i * o + j) * v + b) * v + a]);
                        const float invn = nrm > 1e-12 ? (float)(1.0 / nrm) : 1.0f;
                        const float *r1 = rvec, *r2 = rvec + nov;
                        for (int64_t i = 0; i < o; i++)
                            for (int64_t j = 0; j < o; j++) {
                                float val = 0.0f;
                                for (int64_t a = 0; a < v; a++)
                                    val -= 2.0f * invn * r1[i * v + a] * r1[j * v + a];
                                for (int64_t k = 0; k < o; k++)
                                    for (int64_t a = 0; a < v; a++)
                                        for (int64_t b = 0; b < v; b++)
                                            val -= 2.0f * invn * r2[((i * o + k) * v + a) * v + b]
                                                * (2.0f * r2[((j * o + k) * v + a) * v + b] - r2[((j * o + k) * v + b) * v + a]);
                                poo_e[i * o + j] = val;
                            }
                        for (int64_t a = 0; a < v; a++)
                            for (int64_t b = 0; b < v; b++) {
                                float val = 0.0f;
                                for (int64_t i = 0; i < o; i++)
                                    val += 2.0f * invn * r1[i * v + a] * r1[i * v + b];
                                for (int64_t i = 0; i < o; i++)
                                    for (int64_t j = 0; j < o; j++)
                                        for (int64_t c = 0; c < v; c++)
                                            val += 2.0f * invn * r2[((i * o + j) * v + a) * v + c]
                                                * (2.0f * r2[((i * o + j) * v + b) * v + c] - r2[((i * o + j) * v + c) * v + b]);
                                pvv_e[a * v + b] = val;
                            }
                        for (int64_t i = 0; i < o; i++)
                            for (int64_t a = 0; a < v; a++) {
                                float val = 0.0f;
                                for (int64_t j = 0; j < o; j++)
                                    for (int64_t b = 0; b < v; b++)
                                        val += 2.0f * invn * r1[j * v + b]
                                            * (2.0f * r2[((i * o + j) * v + a) * v + b] - r2[((i * o + j) * v + b) * v + a]);
                                pov_e[i * v + a] = val;
                            }
                        for (int64_t i = 0; i < o; i++)
                            for (int64_t j = 0; j < o; j++)
                                for (int64_t a = 0; a < v; a++)
                                    for (int64_t b = 0; b < v; b++) {
                                        const float val = 2.0f * invn * r1[i * v + a] * r1[j * v + b];
                                        const float val_x = -invn * r1[i * v + b] * r1[j * v + a];
                                        g_e[((i * m + o + a) * m + j) * m + o + b] += val;
                                        g_e[((i * m + j) * m + o + a) * m + o + b] += val_x;
                                        g_e[(((o + a) * m + o + b) * m + i) * m + j] += val_x;
                                    }
                        for (int64_t p = 0; p < m; p++)
                            for (int64_t q = 0; q < m; q++)
                                for (int64_t r = 0; r < m; r++)
                                    for (int64_t s = 0; s < m; s++) {
                                        const int64_t i1 = ((p * m + q) * m + r) * m + s;
                                        const int64_t i2 = ((q * m + p) * m + r) * m + s;
                                        const int64_t i3 = ((r * m + s) * m + p) * m + q;
                                        const int64_t i4 = ((s * m + r) * m + p) * m + q;
                                        if (i1 <= i2 && i1 <= i3 && i1 <= i4) {
                                            const float avg = 0.25f * (g_e[i1] + g_e[i2] + g_e[i3] + g_e[i4]);
                                            g_e[i1] = g_e[i2] = g_e[i3] = g_e[i4] = avg;
                                        }
                                    }
                        eom_st = gdft_posthf_grad_from_rdm(w, job, mol, core, o, v, poo_e, pvv_e, pov_e, g_e, res->grad);
                    } else
                        eom_st = -1;
                    free(rvec), free(poo_e), free(pvv_e), free(pov_e), free(g_e);
                }
            }
        }
    }
    gdft_arena_free(emark);
    free(t1), free(t2), free(eri);
    return eom_st;
}
/* Solve closed-shell CCSD/QCI/MPn Lambda equations, build unrelaxed 1-PDM and 2-PDM, and compute analytic gradient. */
static int cc_grad_core(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind, int64_t core,
    int64_t o, int64_t v, const float *t1, const float *t2, const float *eri, double *grad) {
    const int64_t m = o + v, m2 = m * m, ov = o * v, o2v2 = o * o * v * v;
    const int linear = (kind >= 2);
    const int cisd = (kind == 4);
    const int triples = (kind == 1 || kind == 3 || kind == 7);
    const int is_mp = (kind >= 5);
    const float tol = job->cc_tol > 0.0f ? job->cc_tol : CC_TOL;
    const int maxit = cisd ? 0 : (is_mp ? 2 : (job->cc_maxcyc > 0 ? job->cc_maxcyc : CC_MAXIT));

#define ERI(p, q, r, s) eri[((int64_t)(p) * m + (q)) * m2 + (int64_t)(r) * m + (s)]
    float *l1 = calloc((size_t)(ov + 1), sizeof(float));
    float *l2 = calloc((size_t)(o2v2 + 1), sizeof(float));
    float *rl1 = calloc((size_t)(ov + 1), sizeof(float));
    float *rl2 = calloc((size_t)(o2v2 + 1), sizeof(float));
    float *t_l1 = calloc((size_t)(ov + 1), sizeof(float));
    float *t_l2 = calloc((size_t)(o2v2 + 1), sizeof(float));
    float *goo = calloc((size_t)(o * o + 1), sizeof(float));
    float *gvv = calloc((size_t)(v * v + 1), sizeof(float));
    float *poo = calloc((size_t)(o * o + 1), sizeof(float));
    float *pvv = calloc((size_t)(v * v + 1), sizeof(float));
    float *pov = calloc((size_t)(ov + 1), sizeof(float));
    float *gamma_mo = calloc((size_t)(m2 * m2 + 1), sizeof(float));
    if (!l1 || !l2 || !rl1 || !rl2 || !t_l1 || !t_l2 || !goo || !gvv || !poo || !pvv || !pov || !gamma_mo) {
        free(l1), free(l2), free(rl1), free(rl2), free(t_l1), free(t_l2), free(goo), free(gvv), free(poo), free(pvv),
            free(pov), free(gamma_mo);
        return -1;
    }

    /* Triples (T) contributions to poo, pvv, Lambda RHS (t_l1, t_l2), and gamma_mo */
    if (triples && o > 0 && v > 0) {
        const gdft_mark tmark = gdft_arena_mark();
        float *w3 = gdft_take((size_t)(v * v * v) * sizeof(float));
        float *v3b = gdft_take((size_t)(v * v * v) * sizeof(float));
        float *z3 = gdft_take((size_t)(v * v * v) * sizeof(float));
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = i; j < o; j++)
                for (int64_t k = j; k < o; k++) {
                    const float sym = (i == j && j == k) ? (1.0f / 6.0f) : (i == j || j == k) ? 0.5f : 1.0f;
                    const float eijk = (float)(w->eps[core + i] + w->eps[core + j] + w->eps[core + k]);
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t c = 0; c < v; c++) {
                                float val = 0.0f;
                                for (int64_t d = 0; d < v; d++) {
                                    val += t2[((i * o + j) * v + a) * v + d] * ERI(o + b, o + d, k, o + c);
                                    val += t2[((i * o + k) * v + a) * v + d] * ERI(o + c, o + d, j, o + b);
                                    val += t2[((j * o + i) * v + b) * v + d] * ERI(o + a, o + d, k, o + c);
                                    val += t2[((j * o + k) * v + b) * v + d] * ERI(o + c, o + d, i, o + a);
                                    val += t2[((k * o + i) * v + c) * v + d] * ERI(o + a, o + d, j, o + b);
                                    val += t2[((k * o + j) * v + c) * v + d] * ERI(o + b, o + d, i, o + a);
                                }
                                for (int64_t m1 = 0; m1 < o; m1++) {
                                    val -= t2[((i * o + m1) * v + a) * v + b] * ERI(m1, j, k, o + c);
                                    val -= t2[((i * o + m1) * v + a) * v + c] * ERI(m1, k, j, o + b);
                                    val -= t2[((j * o + m1) * v + b) * v + a] * ERI(m1, i, k, o + c);
                                    val -= t2[((j * o + m1) * v + b) * v + c] * ERI(m1, k, i, o + a);
                                    val -= t2[((k * o + m1) * v + c) * v + a] * ERI(m1, i, j, o + b);
                                    val -= t2[((k * o + m1) * v + c) * v + b] * ERI(m1, j, i, o + a);
                                }
                                w3[(a * v + b) * v + c] = val;
                                v3b[(a * v + b) * v + c] = val + t1[i * v + a] * ERI(j, o + b, k, o + c)
                                    + t1[j * v + b] * ERI(i, o + a, k, o + c) + t1[k * v + c] * ERI(i, o + a, j, o + b);
                            }
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t c = 0; c < v; c++) {
                                const float wabc = w3[(a * v + b) * v + c], wbca = w3[(b * v + c) * v + a],
                                            wcab = w3[(c * v + a) * v + b], wacb = w3[(a * v + c) * v + b],
                                            wbac = w3[(b * v + a) * v + c], wcba = w3[(c * v + b) * v + a];
                                const float vabc = v3b[(a * v + b) * v + c], vbca = v3b[(b * v + c) * v + a],
                                            vcab = v3b[(c * v + a) * v + b], vacb = v3b[(a * v + c) * v + b],
                                            vbac = v3b[(b * v + a) * v + c], vcba = v3b[(c * v + b) * v + a];
                                const float den = eijk - (float)(w->eps[core + o + a] + w->eps[core + o + b] + w->eps[core + o + c]);
                                const float sw = (4.0f * wabc + wbca + wcab - 2.0f * wacb - 2.0f * wbac - 2.0f * wcba) / den;
                                const float sv = (4.0f * vabc + vbca + vcab - 2.0f * vacb - 2.0f * vbac - 2.0f * vcba) / den;
                                const float e_term = 2.0f * sym * sw * v3b[(a * v + b) * v + c];
                                poo[i * o + i] -= e_term / den;
                                poo[j * o + j] -= e_term / den;
                                poo[k * o + k] -= e_term / den;
                                pvv[a * v + a] += e_term / den;
                                pvv[b * v + b] += e_term / den;
                                pvv[c * v + c] += e_term / den;
                                z3[(a * v + b) * v + c] = 2.0f * sym * (sw + sv);
                                /* T1 RHS from disconnected V3b */
                                t_l1[i * v + a] += 2.0f * sym * sw * ERI(j, o + b, k, o + c);
                                t_l1[j * v + b] += 2.0f * sym * sw * ERI(i, o + a, k, o + c);
                                t_l1[k * v + c] += 2.0f * sym * sw * ERI(i, o + a, j, o + b);
                                /* ERI(j, o+b, k, o+c) from disconnected V3b */
                                const float f_t1 = 2.0f * sym * sw * t1[i * v + a];
                                gamma_mo[((j * m + o + b) * m + k) * m + o + c] += f_t1;
                                gamma_mo[((k * m + o + c) * m + j) * m + o + b] += f_t1;
                                const float f_t1j = 2.0f * sym * sw * t1[j * v + b];
                                gamma_mo[((i * m + o + a) * m + k) * m + o + c] += f_t1j;
                                gamma_mo[((k * m + o + c) * m + i) * m + o + a] += f_t1j;
                                const float f_t1k = 2.0f * sym * sw * t1[k * v + c];
                                gamma_mo[((i * m + o + a) * m + j) * m + o + b] += f_t1k;
                                gamma_mo[((j * m + o + b) * m + i) * m + o + a] += f_t1k;
                            }
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t c = 0; c < v; c++) {
                                const float z = z3[(a * v + b) * v + c];
                                for (int64_t d = 0; d < v; d++) {
                                    t_l2[((i * o + j) * v + a) * v + d] += z * ERI(o + b, o + d, k, o + c);
                                    t_l2[((i * o + k) * v + a) * v + d] += z * ERI(o + c, o + d, j, o + b);
                                    t_l2[((j * o + i) * v + b) * v + d] += z * ERI(o + a, o + d, k, o + c);
                                    t_l2[((j * o + k) * v + b) * v + d] += z * ERI(o + c, o + d, i, o + a);
                                    t_l2[((k * o + i) * v + c) * v + d] += z * ERI(o + a, o + d, j, o + b);
                                    t_l2[((k * o + j) * v + c) * v + d] += z * ERI(o + b, o + d, i, o + a);
                                    const float g_bd = z * t2[((i * o + j) * v + a) * v + d];
                                    gamma_mo[(((o + b) * m + o + d) * m + k) * m + o + c] += g_bd;
                                    gamma_mo[((k * m + o + c) * m + o + b) * m + o + d] += g_bd;
                                    const float g_cd = z * t2[((i * o + k) * v + a) * v + d];
                                    gamma_mo[(((o + c) * m + o + d) * m + j) * m + o + b] += g_cd;
                                    gamma_mo[((j * m + o + b) * m + o + c) * m + o + d] += g_cd;
                                    const float g_ad = z * t2[((j * o + i) * v + b) * v + d];
                                    gamma_mo[(((o + a) * m + o + d) * m + k) * m + o + c] += g_ad;
                                    gamma_mo[((k * m + o + c) * m + o + a) * m + o + d] += g_ad;
                                    const float g_cd2 = z * t2[((j * o + k) * v + b) * v + d];
                                    gamma_mo[(((o + c) * m + o + d) * m + i) * m + o + a] += g_cd2;
                                    gamma_mo[((i * m + o + a) * m + o + c) * m + o + d] += g_cd2;
                                    const float g_ad2 = z * t2[((k * o + i) * v + c) * v + d];
                                    gamma_mo[(((o + a) * m + o + d) * m + j) * m + o + b] += g_ad2;
                                    gamma_mo[((j * m + o + b) * m + o + a) * m + o + d] += g_ad2;
                                    const float g_bd2 = z * t2[((k * o + j) * v + c) * v + d];
                                    gamma_mo[(((o + b) * m + o + d) * m + i) * m + o + a] += g_bd2;
                                    gamma_mo[((i * m + o + a) * m + o + b) * m + o + d] += g_bd2;
                                }
                                for (int64_t m1 = 0; m1 < o; m1++) {
                                    t_l2[((i * o + m1) * v + a) * v + b] -= z * ERI(m1, j, k, o + c);
                                    t_l2[((i * o + m1) * v + a) * v + c] -= z * ERI(m1, k, j, o + b);
                                    t_l2[((j * o + m1) * v + b) * v + a] -= z * ERI(m1, i, k, o + c);
                                    t_l2[((j * o + m1) * v + b) * v + c] -= z * ERI(m1, k, i, o + a);
                                    t_l2[((k * o + m1) * v + c) * v + a] -= z * ERI(m1, i, j, o + b);
                                    t_l2[((k * o + m1) * v + c) * v + b] -= z * ERI(m1, j, i, o + a);
                                    const float gm1 = -z * t2[((i * o + m1) * v + a) * v + b];
                                    gamma_mo[((m1 * m + j) * m + k) * m + o + c] += gm1;
                                    gamma_mo[((k * m + o + c) * m + m1) * m + j] += gm1;
                                    const float gm2 = -z * t2[((i * o + m1) * v + a) * v + c];
                                    gamma_mo[((m1 * m + k) * m + j) * m + o + b] += gm2;
                                    gamma_mo[((j * m + o + b) * m + m1) * m + k] += gm2;
                                    const float gm3 = -z * t2[((j * o + m1) * v + b) * v + a];
                                    gamma_mo[((m1 * m + i) * m + k) * m + o + c] += gm3;
                                    gamma_mo[((k * m + o + c) * m + m1) * m + i] += gm3;
                                    const float gm4 = -z * t2[((j * o + m1) * v + b) * v + c];
                                    gamma_mo[((m1 * m + k) * m + i) * m + o + a] += gm4;
                                    gamma_mo[((i * m + o + a) * m + m1) * m + k] += gm4;
                                    const float gm5 = -z * t2[((k * o + m1) * v + c) * v + a];
                                    gamma_mo[((m1 * m + i) * m + j) * m + o + b] += gm5;
                                    gamma_mo[((j * m + o + b) * m + m1) * m + i] += gm5;
                                    const float gm6 = -z * t2[((k * o + m1) * v + c) * v + b];
                                    gamma_mo[((m1 * m + j) * m + i) * m + o + a] += gm6;
                                    gamma_mo[((i * m + o + a) * m + m1) * m + j] += gm6;
                                }
                            }
                }
        gdft_arena_free(tmark);
    }

    /* Initialize L1, L2 */
    if (cisd) {
        double norm2 = 1.0;
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++)
                norm2 += 2.0 * (double)t1[i * v + a] * (double)t1[i * v + a];
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        norm2 += (double)t2[((i * o + j) * v + a) * v + b]
                            * (double)(2.0f * t2[((i * o + j) * v + a) * v + b] - t2[((i * o + j) * v + b) * v + a]);
        const float invn = (float)(1.0 / norm2);
        for (int64_t i = 0; i < ov; i++)
            l1[i] = 2.0f * invn * t1[i];
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        l2[((i * o + j) * v + a) * v + b] = 2.0f * invn
                            * (2.0f * t2[((i * o + j) * v + a) * v + b] - t2[((i * o + j) * v + b) * v + a]);
    } else {
        for (int64_t i = 0; i < ov; i++)
            l1[i] = 2.0f * t1[i];
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        l2[((i * o + j) * v + a) * v + b] = 2.0f
                            * (2.0f * t2[((i * o + j) * v + a) * v + b] - t2[((i * o + j) * v + b) * v + a]);
    }

    /* Solve Lambda equations via DIIS for CCSD / QCISD / MPn */
    if (maxit > 0 && o > 0 && v > 0) {
        float *d_x[CC_DIIS] = { 0 }, *d_e[CC_DIIS] = { 0 };
        const int64_t ntot = ov + o2v2;
        for (int i = 0; i < CC_DIIS; i++) {
            d_x[i] = malloc((size_t)ntot * sizeof(float));
            d_e[i] = malloc((size_t)ntot * sizeof(float));
        }
        int diis_cnt = 0;
        for (int it = 0; it < maxit; it++) {
            memset(goo, 0, (size_t)(o * o) * sizeof(float));
            memset(gvv, 0, (size_t)(v * v) * sizeof(float));
            for (int64_t i = 0; i < o; i++)
                for (int64_t k = 0; k < o; k++)
                    for (int64_t j = 0; j < o; j++)
                        for (int64_t a = 0; a < v; a++)
                            for (int64_t b = 0; b < v; b++)
                                goo[i * o + k] -= l2[((k * o + j) * v + a) * v + b] * t2[((i * o + j) * v + a) * v + b];
            for (int64_t a = 0; a < v; a++)
                for (int64_t c = 0; c < v; c++)
                    for (int64_t i = 0; i < o; i++)
                        for (int64_t j = 0; j < o; j++)
                            for (int64_t b = 0; b < v; b++)
                                gvv[a * v + c] += l2[((i * o + j) * v + c) * v + b] * t2[((i * o + j) * v + a) * v + b];

            float rmax = 0.0f;
            for (int64_t i = 0; i < o; i++)
                for (int64_t a = 0; a < v; a++) {
                    float res = t_l1[i * v + a];
                    for (int64_t j = 0; j < o; j++)
                        for (int64_t b = 0; b < v; b++) {
                            const float v2 = 2.0f * ERI(j, o + b, i, o + a) - ERI(j, o + a, i, o + b);
                            res += l1[j * v + b] * v2;
                        }
                    for (int64_t j = 0; j < o; j++)
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t c = 0; c < v; c++)
                                res += l2[((i * o + j) * v + b) * v + c] * ERI(j, o + b, o + c, o + a);
                    for (int64_t j = 0; j < o; j++)
                        for (int64_t k = 0; k < o; k++)
                            for (int64_t b = 0; b < v; b++)
                                res -= l2[((j * o + k) * v + a) * v + b] * ERI(i, j, k, o + b);
                    if (!linear) {
                        for (int64_t k = 0; k < o; k++)
                            for (int64_t c = 0; c < v; c++)
                                res += (2.0f * ERI(i, o + a, k, o + c) - ERI(i, o + c, k, o + a)) * t1[k * v + c];
                    }
                    const float den = (float)(w->eps[core + i] - w->eps[core + o + a]);
                    const float step = res / den;
                    rl1[i * v + a] = step - l1[i * v + a];
                    rmax = fmaxf(rmax, fabsf(rl1[i * v + a]));
                    l1[i * v + a] = step;
                }
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++)
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++) {
                            const int64_t idx = ((i * o + j) * v + a) * v + b;
                            float res = 2.0f * (2.0f * ERI(i, o + a, j, o + b) - ERI(i, o + b, j, o + a)) + t_l2[idx];
                            for (int64_t c = 0; c < v; c++)
                                for (int64_t d = 0; d < v; d++)
                                    res += l2[((i * o + j) * v + c) * v + d] * ERI(o + c, o + a, o + d, o + b);
                            for (int64_t k = 0; k < o; k++)
                                for (int64_t l = 0; l < o; l++)
                                    res += l2[((k * o + l) * v + a) * v + b] * ERI(i, k, j, l);
                            for (int64_t k = 0; k < o; k++)
                                for (int64_t c = 0; c < v; c++) {
                                    res += (2.0f * l2[((i * o + k) * v + a) * v + c] - l2[((i * o + k) * v + c) * v + a])
                                        * (2.0f * ERI(k, o + c, j, o + b) - ERI(k, o + b, j, o + c));
                                    res -= l2[((i * o + k) * v + c) * v + b] * ERI(k, o + a, j, o + c);
                                    res -= l2[((k * o + j) * v + a) * v + c] * ERI(i, o + c, k, o + b);
                                    res -= l2[((i * o + k) * v + c) * v + a] * ERI(k, o + b, j, o + c);
                                }
                            if (!linear) {
                                /* goo / gvv three-body terms in CCSD Lambda */
                                for (int64_t k = 0; k < o; k++) {
                                    res += goo[i * o + k] * (2.0f * ERI(k, o + a, j, o + b) - ERI(k, o + b, j, o + a));
                                    res += goo[j * o + k] * (2.0f * ERI(i, o + a, k, o + b) - ERI(i, o + b, k, o + a));
                                }
                                for (int64_t c = 0; c < v; c++) {
                                    res -= gvv[c * v + a] * (2.0f * ERI(i, o + c, j, o + b) - ERI(i, o + b, j, o + c));
                                    res -= gvv[c * v + b] * (2.0f * ERI(i, o + a, j, o + c) - ERI(i, o + c, j, o + a));
                                }
                            }
                            const float den = (float)(w->eps[core + i] + w->eps[core + j] - w->eps[core + o + a] - w->eps[core + o + b]);
                            const float step = res / den;
                            rl2[idx] = step - l2[idx];
                            rmax = fmaxf(rmax, fabsf(rl2[idx]));
                            l2[idx] = step;
                        }
            if (rmax < tol)
                break;
            if (d_x[0] && d_e[0]) {
                const int slot = diis_cnt < CC_DIIS ? diis_cnt++ : CC_DIIS - 1;
                if (diis_cnt == CC_DIIS && d_x[0] != d_x[CC_DIIS - 1]) {
                    float *tx = d_x[0], *te = d_e[0];
                    for (int s = 0; s < CC_DIIS - 1; s++)
                        d_x[s] = d_x[s + 1], d_e[s] = d_e[s + 1];
                    d_x[CC_DIIS - 1] = tx, d_e[CC_DIIS - 1] = te;
                }
                memcpy(d_x[slot], l1, (size_t)ov * sizeof(float));
                memcpy(d_x[slot] + ov, l2, (size_t)o2v2 * sizeof(float));
                memcpy(d_e[slot], rl1, (size_t)ov * sizeof(float));
                memcpy(d_e[slot] + ov, rl2, (size_t)o2v2 * sizeof(float));
                float *xout = malloc((size_t)ntot * sizeof(float));
                if (xout) {
                    cc_diis(diis_cnt, ntot, d_x, d_e, xout);
                    memcpy(l1, xout, (size_t)ov * sizeof(float));
                    memcpy(l2, xout + ov, (size_t)o2v2 * sizeof(float));
                    free(xout);
                }
            }
        }
        for (int i = 0; i < CC_DIIS; i++)
            free(d_x[i]), free(d_e[i]);
    }

    /* Assemble unrelaxed 1-PDM (poo, pvv, pov) and 2-PDM (gamma_mo) */
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++) {
            float val = 0.0f;
            for (int64_t a = 0; a < v; a++)
                val -= l1[j * v + a] * t1[i * v + a];
            for (int64_t k = 0; k < o; k++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        val -= l2[((j * o + k) * v + a) * v + b] * t2[((i * o + k) * v + a) * v + b];
            poo[i * o + j] += val;
        }
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = i + 1; j < o; j++) {
            const float avg = 0.5f * (poo[i * o + j] + poo[j * o + i]);
            poo[i * o + j] = avg, poo[j * o + i] = avg;
        }
    for (int64_t a = 0; a < v; a++)
        for (int64_t b = 0; b < v; b++) {
            float val = 0.0f;
            for (int64_t i = 0; i < o; i++)
                val += l1[i * v + a] * t1[i * v + b];
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++)
                    for (int64_t c = 0; c < v; c++)
                        val += l2[((i * o + j) * v + a) * v + c] * t2[((i * o + j) * v + b) * v + c];
            pvv[a * v + b] += val;
        }
    for (int64_t a = 0; a < v; a++)
        for (int64_t b = a + 1; b < v; b++) {
            const float avg = 0.5f * (pvv[a * v + b] + pvv[b * v + a]);
            pvv[a * v + b] = avg, pvv[b * v + a] = avg;
        }
    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++) {
            float val = 0.5f * l1[i * v + a] + t1[i * v + a];
            for (int64_t j = 0; j < o; j++)
                for (int64_t b = 0; b < v; b++)
                    val += 0.5f * l1[j * v + b] * (2.0f * t2[((i * o + j) * v + a) * v + b] - t2[((i * o + j) * v + b) * v + a]);
            pov[i * v + a] = val;
        }

    float cisd_invn = 1.0f;
    if (cisd) {
        double norm2 = 1.0;
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++)
                norm2 += 2.0 * (double)t1[i * v + a] * (double)t1[i * v + a];
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        norm2 += (double)t2[((i * o + j) * v + a) * v + b]
                            * (double)(2.0f * t2[((i * o + j) * v + a) * v + b] - t2[((i * o + j) * v + b) * v + a]);
        cisd_invn = (float)(1.0 / norm2);
    }
    /* 2-PDM: ovov (and sym vovo) from l2 + t2 + tau, oooo, vvvv, oovv */
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++) {
                    const float tv = t2[((i * o + j) * v + a) * v + b] + (cisd ? 0.0f : t1[i * v + a] * t1[j * v + b]);
                    const float g_iajb = l2[((i * o + j) * v + a) * v + b]
                        + 2.0f * cisd_invn * (2.0f * tv - (t2[((i * o + j) * v + b) * v + a] + (cisd ? 0.0f : t1[i * v + b] * t1[j * v + a])));
                    gamma_mo[((i * m + o + a) * m + j) * m + o + b] += g_iajb;
                }
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t k = 0; k < o; k++)
                for (int64_t l = 0; l < o; l++) {
                    float val = 0.0f;
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            val += l2[((i * o + j) * v + a) * v + b]
                                * (t2[((k * o + l) * v + a) * v + b] + (cisd ? 0.0f : t1[k * v + a] * t1[l * v + b]));
                    gamma_mo[((i * m + k) * m + j) * m + l] += val;
                }
    for (int64_t a = 0; a < v; a++)
        for (int64_t b = 0; b < v; b++)
            for (int64_t c = 0; c < v; c++)
                for (int64_t d = 0; d < v; d++) {
                    float val = 0.0f;
                    for (int64_t i = 0; i < o; i++)
                        for (int64_t j = 0; j < o; j++)
                            val += l2[((i * o + j) * v + a) * v + b]
                                * (t2[((i * o + j) * v + c) * v + d] + (cisd ? 0.0f : t1[i * v + c] * t1[j * v + d]));
                    gamma_mo[(((o + a) * m + o + c) * m + o + b) * m + o + d] += val;
                }
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++) {
                    float g_ovvo = 0.0f;
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t c = 0; c < v; c++)
                            g_ovvo += l2[((i * o + k) * v + a) * v + c] * t2[((j * o + k) * v + b) * v + c];
                    gamma_mo[((i * m + o + a) * m + o + b) * m + j] -= g_ovvo;
                    gamma_mo[((j * m + o + b) * m + o + a) * m + i] -= g_ovvo;
                }
    /* Symmetrize gamma_mo over p<->q, r<->s, and (pq)<->(rs) preserving 0.5*sum gamma*(pq|rs) */
    float *gsym = calloc((size_t)(m2 * m2 + 1), sizeof(float));
    if (gsym) {
        for (int64_t p = 0; p < m; p++)
            for (int64_t q = 0; q < m; q++)
                for (int64_t r = 0; r < m; r++)
                    for (int64_t s = 0; s < m; s++) {
                        const float v_pqrs = gamma_mo[((p * m + q) * m + r) * m + s];
                        if (v_pqrs == 0.0f) continue;
                        const float w8 = 0.125f * v_pqrs;
                        gsym[((p * m + q) * m + r) * m + s] += w8;
                        gsym[((q * m + p) * m + r) * m + s] += w8;
                        gsym[((p * m + q) * m + s) * m + r] += w8;
                        gsym[((q * m + p) * m + s) * m + r] += w8;
                        gsym[((r * m + s) * m + p) * m + q] += w8;
                        gsym[((s * m + r) * m + p) * m + q] += w8;
                        gsym[((r * m + s) * m + q) * m + p] += w8;
                        gsym[((s * m + r) * m + q) * m + p] += w8;
                    }
        memcpy(gamma_mo, gsym, (size_t)(m2 * m2) * sizeof(float));
        free(gsym);
    }
#undef ERI

    const int st = gdft_posthf_grad_from_rdm(w, job, mol, core, o, v, poo, pvv, pov, gamma_mo, grad);
    free(l1), free(l2), free(rl1), free(rl2), free(t_l1), free(t_l2), free(goo), free(gvv), free(poo), free(pvv),
        free(pov), free(gamma_mo);
    return st;
}

int gdft_posthf_cc_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind, double *e_corr,
    double *grad) {
    const int maxit = job->cc_maxcyc > 0 ? job->cc_maxcyc : CC_MAXIT;
    const float tol = job->cc_tol > 0.0f ? job->cc_tol : CC_TOL;
    float *t1 = NULL, *t2 = NULL, *eri = NULL;
    int st = posthf_cc_capped(w, job, mol, kind, maxit, tol, e_corr, &t1, &t2, &eri);
    if (!st && grad) {
        int64_t core = job->nfrozen;
        if (job->nzcore > 0 && job->nzcore < mol->nocc)
            core = job->nzcore;
        const int64_t o = mol->nocc - core, v = w->nmo - mol->nocc;
        st = cc_grad_core(w, job, mol, kind, core, o, v, t1, t2, eri, grad);
    }
    free(t1), free(t2), free(eri);
    return st;
}
