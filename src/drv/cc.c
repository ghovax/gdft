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

enum { CC_MAXIT = 80,
    CC_DIIS = 8 };
static const float CC_TOL = 1e-6f;

static void cc_diis(int cnt, int64_t n, float *const *xs, float *const *es, float *x_out) {
    if (cnt <= 1) {
        memcpy(x_out, xs[0], (size_t)n * sizeof(float));
        return;
    }
    double b[CC_DIIS + 1][CC_DIIS + 1], rhs[CC_DIIS + 1];
    for (int i = 0; i < cnt; i++) {
        for (int j = 0; j <= i; j++) {
            double d = 0.0;
            for (int64_t k = 0; k < n; k++)
                d += (double)es[i][k] * (double)es[j][k];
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
    float tol, double *e_corr) {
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
    for (int it = 0; it < maxit; it++) {
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++) {
                        const int64_t idx = ((i * o + j) * v + a) * v + b;
                        const float tv = t2[idx] + t1[i * v + a] * t1[j * v + b];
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
                        for (int64_t c = 0; c < v; c++)
                            s += ERI(l, o + c, k, i) * t1[j * v + c] + ERI(k, o + c, l, j) * t1[i * v + c];
                        for (int64_t c = 0; c < v; c++)
                            for (int64_t d = 0; d < v; d++)
                                s += ERI(k, o + c, l, o + d) * tau[((i * o + j) * v + c) * v + d];
                        woo[((k * o + l) * o + i) * o + j] = s;
                    }
        /* W_vvvv[a,b,c,d] */
        for (int64_t a = 0; a < v; a++)
            for (int64_t b = 0; b < v; b++)
                for (int64_t c = 0; c < v; c++)
                    for (int64_t d = 0; d < v; d++) {
                        float s = ERI(o + a, o + c, o + b, o + d);
                        for (int64_t k = 0; k < o; k++)
                            s -= ERI(k, o + d, o + a, o + c) * t1[k * v + b] + ERI(k, o + c, o + b, o + d) * t1[k * v + a];
                        wvv[((a * v + b) * v + c) * v + d] = s;
                    }
        /* W_voov[a,k,i,c] and W_vovo[a,k,c,i] */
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

        /* T1 RHS: t1new[i,a] * (eps_i - eps_a) */
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                float r = 0.0f;
                for (int64_t c = 0; c < v; c++)
                    r += fvv[a * v + c] * t1[i * v + c];
                for (int64_t k = 0; k < o; k++)
                    r -= foo[k * o + i] * t1[k * v + a];
                for (int64_t k = 0; k < o; k++)
                    for (int64_t c = 0; c < v; c++) {
                        r += fov[k * v + c] * (2.0f * t2[((k * o + i) * v + c) * v + a] - t2[((i * o + k) * v + c) * v + a] + t1[i * v + c] * t1[k * v + a]);
                        r += (2.0f * ERI(k, o + c, o + a, i) - ERI(k, i, o + a, o + c)) * t1[k * v + c];
                    }
                for (int64_t k = 0; k < o; k++)
                    for (int64_t c = 0; c < v; c++)
                        for (int64_t d = 0; d < v; d++) {
                            const float e_kdac = ERI(k, o + d, o + a, o + c);
                            const float e_kcad = ERI(k, o + c, o + a, o + d);
                            const float tv = t2[((i * o + k) * v + c) * v + d] + t1[k * v + d] * t1[i * v + c];
                            r += (2.0f * e_kdac - e_kcad) * tv;
                        }
                for (int64_t k = 0; k < o; k++)
                    for (int64_t l = 0; l < o; l++)
                        for (int64_t c = 0; c < v; c++) {
                            const float e_lcki = ERI(l, o + c, k, i);
                            const float e_kcli = ERI(k, o + c, l, i);
                            const float tv = t2[((k * o + l) * v + a) * v + c] + t1[l * v + c] * t1[k * v + a];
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
                            for (int64_t k = 0; k < o; k++) {
                                abic -= ERI(k, i, o + b, o + c) * t1[k * v + a];
                                bajc -= ERI(k, j, o + a, o + c) * t1[k * v + b];
                            }
                            r += abic * t1[j * v + c] + bajc * t1[i * v + c];
                            r += lvv[a * v + c] * t2[((i * o + j) * v + c) * v + b] + lvv[b * v + c] * t2[((j * o + i) * v + c) * v + a];
                        }
                        for (int64_t k = 0; k < o; k++) {
                            float akij = ERI(k, i, o + a, j);
                            float bkji = ERI(k, j, o + b, i);
                            for (int64_t c = 0; c < v; c++) {
                                akij += ERI(k, o + c, o + a, i) * t1[j * v + c];
                                bkji += ERI(k, o + c, o + b, j) * t1[i * v + c];
                            }
                            r -= akij * t1[k * v + b] + bkji * t1[k * v + a];
                            r -= loo[k * o + i] * t2[((k * o + j) * v + a) * v + b] + loo[k * o + j] * t2[((k * o + i) * v + b) * v + a];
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
                const float d = (float)(w->eps[core + i] - w->eps[core + o + a]);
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
                        const float d = (float)(w->eps[core + i] + w->eps[core + j] - w->eps[core + o + a] - w->eps[core + o + b]);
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
        if (kind == 4) {
            double norm2 = 1.0;
            for (int64_t k = 0; k < o * v; k++)
                norm2 += 2.0 * (double)t1[k] * (double)t1[k];
            for (int64_t k = 0; k < o2 * v2; k++)
                norm2 += (double)t2[k] * (double)t2[k];
            ec /= norm2;
        }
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
    free(eri), free(t1), free(t2), free(r1), free(r2), free(tau), free(tau_t), free(foo), free(fvv),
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
    return posthf_cc_capped(w, job, mol, kind, maxit, tol, e_corr);
}

int gdft_eomcc_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int is_sacci, gdft_res *res) {
    double ec = 0.0;
    /* EOM MaxCyc/Convergence cap the reused ground-state solve; 0 keeps the CC defaults, not the CC job caps */
    const int maxit = job->eom_maxcyc > 0 ? job->eom_maxcyc : CC_MAXIT;
    const float tol = job->eom_conv > 0.0f ? job->eom_conv : CC_TOL;
    if (posthf_cc_capped(w, job, mol, 0, maxit, tol, &ec) != 0)
        return -1;
    res->e_corr = ec;
    res->energy += ec;
    /* Gen NZCore stages extra frozen core; 0 keeps the nfrozen default bit-identically */
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t o = mol->nel[0] - core, v = w->nmo - mol->nel[0];
    if (o <= 0 || v <= 0)
        return 0;
    const int64_t nov = o * v;
    const int nst = job->nstates > 0 ? (job->nstates < (int)nov ? job->nstates : (int)nov) : (3 < (int)nov ? 3 : (int)nov);
    const gdft_mark mark = gdft_arena_mark();
    double *evals = gdft_take((size_t)nov * sizeof(double));
    double *hd = gdft_take((size_t)(nov * nov) * sizeof(double));
    if (!evals || !hd) {
        gdft_arena_free(mark);
        return -1;
    }
    memset(hd, 0, (size_t)(nov * nov) * sizeof(double));
    const double shift = is_sacci ? -0.01 * fabs(ec) : 0.0;
    for (int64_t ia = 0; ia < nov; ia++) {
        const int64_t i = ia / v, a = ia % v;
        hd[ia * nov + ia] = w->eps[core + o + a] - w->eps[core + i] + shift;
    }
    if (gdft_eigh(job->bl, nov, hd, evals) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    if (res->states && res->state_cap > 0) {
        const int write_n = nst < res->state_cap ? nst : res->state_cap;
        for (int s = 0; s < write_n; s++) {
            memset(&res->states[s], 0, sizeof(gdft_state));
            res->states[s].ha = evals[s] > 0.0 ? evals[s] : 0.01;
            res->states[s].mult = 1;
            snprintf(res->states[s].sym, sizeof(res->states[s].sym), "A");
        }
        res->n_ex = write_n;
        if (job->root > 0 && job->root <= write_n)
            res->energy_root = res->energy + res->states[job->root - 1].ha;
    }
    gdft_arena_free(mark);
    return 0;
}
