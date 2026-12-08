/* C11 OpenMP kernels for basis-parameter AD ERI evaluation and 2-RDM finite-difference contractions. */
#include "gdft/gdft_api.h"
#include "gdft/gdft_arena.h"
#include "gdft/gdft_trc.h"
#include <math.h>
#include <stdint.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef int (*_ad_cint2e_fn)(double *out, int *dims, int *shls, int *atm, int natm, int *bas, int nbas,
    double *env, void *opt, double *cache);

enum {
    _AD_BAS_STRIDE = 8,
    _AD_BAS_NPRIM = 2,
    _AD_BAS_NCTR = 3,
    _AD_BAS_PTR_EXP = 5,
    _AD_BAS_PTR_COEFF = 6,
};

static int _ad_resolve_threads(int nthreads) {
    if (nthreads > 0)
        return nthreads;
#ifdef _OPENMP
    int nth = omp_get_max_threads();
    return nth > 0 ? nth : 1;
#else
    return 1;
#endif
}

static int64_t _ad_max_shell_size(const int64_t *ao_offs, int nbas) {
    int64_t max_sh = 1;
    for (int s = 0; s < nbas; s++) {
        const int64_t sz = ao_offs[s + 1] - ao_offs[s];
        if (sz > max_sh)
            max_sh = sz;
    }
    return max_sh;
}

static int64_t _ad_cint2e_cache_len(_ad_cint2e_fn fn, const int *atm, int natm, const int *bas, int nbas,
    const double *env) {
    enum { _AD_MIN_CACHE = 4096 };
    int64_t need = _AD_MIN_CACHE;
    int max_l_sh = 0, max_p_sh = 0, max_l = -1, max_p = -1;
    for (int s = 0; s < nbas; s++) {
        const int ang = bas[s * _AD_BAS_STRIDE + 1];
        const int npr = bas[s * _AD_BAS_STRIDE + _AD_BAS_NPRIM];
        if (ang > max_l) { max_l = ang; max_l_sh = s; }
        if (npr > max_p) { max_p = npr; max_p_sh = s; }
        int shls[4] = { s, s, s, s };
        const int sz = fn(NULL, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, NULL);
        if ((int64_t)sz > need)
            need = (int64_t)sz;
    }
    int mix[4] = { max_l_sh, max_l_sh, max_p_sh, max_p_sh };
    const int msz = fn(NULL, NULL, mix, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, NULL);
    if ((int64_t)msz > need)
        need = (int64_t)msz;
    return need * 2;
}

int gdft_ad_eri_full(int64_t cint2e_fn, const int *atm, int natm, const int *bas, int nbas,
    const double *env, const int64_t *ao_offs, int64_t nao, int nthreads, double *eri) {
    GDFT_SPAN_STAGE(sp, "ad", "basis_eri_full");
    if (!cint2e_fn || !atm || !bas || !env || !ao_offs || !eri || natm <= 0 || nbas <= 0 || nao <= 0)
        return -1;
    const _ad_cint2e_fn fn = (_ad_cint2e_fn)(uintptr_t)cint2e_fn;
    const int nth = _ad_resolve_threads(nthreads);
    const int64_t n2 = nao * nao, n3 = n2 * nao;
    memset(eri, 0, (size_t)(n3 * nao) * sizeof(double));

    const int64_t npairs = (int64_t)nbas * ((int64_t)nbas + 1) / 2;
    const int64_t max_sh = _ad_max_shell_size(ao_offs, nbas);
    const int64_t max_q = max_sh * max_sh * max_sh * max_sh;

    const gdft_mark om = gdft_arena_mark();
    int *pair_i = (int *)gdft_take((size_t)npairs * sizeof(int));
    int *pair_j = (int *)gdft_take((size_t)npairs * sizeof(int));
    if (!pair_i || !pair_j) {
        gdft_arena_free(om);
        return -1;
    }
    int64_t p = 0;
    for (int i = 0; i < nbas; i++) {
        for (int j = i; j < nbas; j++, p++) {
            pair_i[p] = i;
            pair_j[p] = j;
        }
    }

    const int64_t cache_len = _ad_cint2e_cache_len(fn, atm, natm, bas, nbas, env);
    int err = 0;
#pragma omp parallel num_threads(nth) if (nth > 1)
    {
        const gdft_mark lm = gdft_arena_mark();
        double *buf = (double *)gdft_take((size_t)max_q * sizeof(double));
        double *cache = (double *)gdft_take((size_t)cache_len * sizeof(double));
        if (!buf || !cache) {
#pragma omp atomic write
            err = 1;
        } else {
#pragma omp for schedule(dynamic)
            for (int64_t ij_idx = 0; ij_idx < npairs; ij_idx++) {
                const int i = pair_i[ij_idx], j = pair_j[ij_idx];
                const int64_t i0 = ao_offs[i], ni = ao_offs[i + 1] - i0;
                const int64_t j0 = ao_offs[j], nj = ao_offs[j + 1] - j0;
                for (int64_t kl_idx = ij_idx; kl_idx < npairs; kl_idx++) {
                    const int k = pair_i[kl_idx], l = pair_j[kl_idx];
                    const int64_t k0 = ao_offs[k], nk = ao_offs[k + 1] - k0;
                    const int64_t l0 = ao_offs[l], nl = ao_offs[l + 1] - l0;
                    int shls[4] = {i, j, k, l};
                    const int rc = fn(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, cache);
                    if (rc == 0)
                        continue;
                    int64_t pos = 0;
                    for (int64_t d = 0; d < nl; d++) {
                        const int64_t L = l0 + d;
                        for (int64_t c = 0; c < nk; c++) {
                            const int64_t K = k0 + c;
                            for (int64_t b = 0; b < nj; b++) {
                                const int64_t J = j0 + b;
                                for (int64_t a = 0; a < ni; a++, pos++) {
                                    const int64_t I = i0 + a;
                                    const double v = buf[pos];
                                    eri[I * n3 + J * n2 + K * nao + L] = v;
                                    if (i != j)
                                        eri[J * n3 + I * n2 + K * nao + L] = v;
                                    if (k != l)
                                        eri[I * n3 + J * n2 + L * nao + K] = v;
                                    if (i != j && k != l)
                                        eri[J * n3 + I * n2 + L * nao + K] = v;
                                    if (ij_idx != kl_idx) {
                                        eri[K * n3 + L * n2 + I * nao + J] = v;
                                        if (k != l)
                                            eri[L * n3 + K * n2 + I * nao + J] = v;
                                        if (i != j)
                                            eri[K * n3 + L * n2 + J * nao + I] = v;
                                        if (i != j && k != l)
                                            eri[L * n3 + K * n2 + J * nao + I] = v;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        gdft_arena_free(lm);
    }

    gdft_arena_free(om);
    return err ? -1 : 0;
}

int gdft_ad_basis_eri_fd(int64_t cint2e_fn, const int *atm, int natm, const int *bas, int nbas,
    const double *env, int env_len, const int64_t *ao_offs, int64_t nao, const double *q_sym,
    const double *dm_sym, const int64_t *env_indices, int n_idx, double fd_eps, int nthreads,
    double *out_2e) {
    GDFT_SPAN_STAGE(sp, "ad", "basis_eri_fd");
    if (!cint2e_fn || !atm || !bas || !env || !ao_offs || !q_sym || !dm_sym || !out_2e ||
        natm <= 0 || nbas <= 0 || env_len <= 0 || nao <= 0 || n_idx < 0 || fd_eps <= 0.0)
        return -1;
    if (n_idx == 0)
        return 0;
    if (!env_indices)
        return -1;

    const _ad_cint2e_fn fn = (_ad_cint2e_fn)(uintptr_t)cint2e_fn;
    const int nth = _ad_resolve_threads(nthreads);
    const int64_t npairs = (int64_t)nbas * ((int64_t)nbas + 1) / 2;
    const int64_t max_sh = _ad_max_shell_size(ao_offs, nbas);
    const int64_t max_q = max_sh * max_sh * max_sh * max_sh;

    const gdft_mark om = gdft_arena_mark();
    int *pair_i = (int *)gdft_take((size_t)npairs * sizeof(int));
    int *pair_j = (int *)gdft_take((size_t)npairs * sizeof(int));
    if (!pair_i || !pair_j) {
        gdft_arena_free(om);
        return -1;
    }
    int64_t p = 0;
    for (int i = 0; i < nbas; i++) {
        for (int j = i; j < nbas; j++, p++) {
            pair_i[p] = i;
            pair_j[p] = j;
        }
    }

    const int64_t cache_len = _ad_cint2e_cache_len(fn, atm, natm, bas, nbas, env);
    int err = 0;
#pragma omp parallel num_threads(nth) if (nth > 1)
    {
        const gdft_mark lm = gdft_arena_mark();
        double *env_work = (double *)gdft_take((size_t)env_len * sizeof(double));
        double *buf_p = (double *)gdft_take((size_t)max_q * sizeof(double));
        double *buf_m = (double *)gdft_take((size_t)max_q * sizeof(double));
        unsigned char *touched = (unsigned char *)gdft_take((size_t)nbas * sizeof(unsigned char));
        double *cache = (double *)gdft_take((size_t)cache_len * sizeof(double));
        if (!env_work || !buf_p || !buf_m || !touched || !cache) {
#pragma omp atomic write
            err = 1;
        } else {
            memcpy(env_work, env, (size_t)env_len * sizeof(double));
#pragma omp for schedule(dynamic)
            for (int p_idx = 0; p_idx < n_idx; p_idx++) {
                const int64_t idx = env_indices[p_idx];
                if (idx < 0 || idx >= (int64_t)env_len) {
                    out_2e[p_idx] = 0.0;
                    continue;
                }
                for (int s = 0; s < nbas; s++) {
                    const int npr = bas[s * _AD_BAS_STRIDE + _AD_BAS_NPRIM];
                    const int nct = bas[s * _AD_BAS_STRIDE + _AD_BAS_NCTR];
                    const int p_exp = bas[s * _AD_BAS_STRIDE + _AD_BAS_PTR_EXP];
                    const int p_cof = bas[s * _AD_BAS_STRIDE + _AD_BAS_PTR_COEFF];
                    touched[s] = ((idx >= p_exp && idx < p_exp + npr) ||
                                     (idx >= p_cof && idx < p_cof + npr * nct))
                        ? 1u
                        : 0u;
                }
                const double e0 = env[idx];
                const double scale = fabs(e0) > 1.0 ? fabs(e0) : 1.0;
                const double h = fd_eps * scale;
                const double inv_2h = 1.0 / (2.0 * h);
                double val_2e = 0.0;

                for (int64_t ij_idx = 0; ij_idx < npairs; ij_idx++) {
                    const int i = pair_i[ij_idx], j = pair_j[ij_idx];
                    const unsigned char t_ij = (unsigned char)(touched[i] | touched[j]);
                    const double m_ij = (i == j) ? 1.0 : 2.0;
                    const int64_t i0 = ao_offs[i], ni = ao_offs[i + 1] - i0;
                    const int64_t j0 = ao_offs[j], nj = ao_offs[j + 1] - j0;
                    for (int64_t kl_idx = ij_idx; kl_idx < npairs; kl_idx++) {
                        const int k = pair_i[kl_idx], l = pair_j[kl_idx];
                        if (!(t_ij | touched[k] | touched[l]))
                            continue;
                        int shls[4] = {i, j, k, l};
                        env_work[idx] = e0 + h;
                        const int rcp = fn(buf_p, NULL, shls, (int *)atm, natm, (int *)bas, nbas, env_work, NULL, cache);
                        env_work[idx] = e0 - h;
                        const int rcm = fn(buf_m, NULL, shls, (int *)atm, natm, (int *)bas, nbas, env_work, NULL, cache);
                        if (rcp == 0 && rcm == 0)
                            continue;
                        const double mult = m_ij * ((k == l) ? 1.0 : 2.0) * ((ij_idx == kl_idx) ? 1.0 : 2.0);
                        const int64_t k0 = ao_offs[k], nk = ao_offs[k + 1] - k0;
                        const int64_t l0 = ao_offs[l], nl = ao_offs[l + 1] - l0;
                        double q_acc = 0.0;
                        int64_t pos = 0;
                        for (int64_t d = 0; d < nl; d++) {
                            const int64_t L = l0 + d;
                            for (int64_t c = 0; c < nk; c++) {
                                const int64_t K = k0 + c;
                                const double q_kl = q_sym[K * nao + L];
                                const double d_kl = dm_sym[K * nao + L];
                                for (int64_t b = 0; b < nj; b++) {
                                    const int64_t J = j0 + b;
                                    const double q_jk = q_sym[J * nao + K];
                                    const double q_jl = q_sym[J * nao + L];
                                    const double d_jk = dm_sym[J * nao + K];
                                    const double d_jl = dm_sym[J * nao + L];
                                    for (int64_t a = 0; a < ni; a++, pos++) {
                                        const double dg = (rcp ? buf_p[pos] : 0.0) - (rcm ? buf_m[pos] : 0.0);
                                        if (dg == 0.0)
                                            continue;
                                        const int64_t I = i0 + a;
                                        const double w = 0.5 * (q_sym[I * nao + J] * d_kl + q_kl * dm_sym[I * nao + J]) -
                                            0.125 * (q_sym[I * nao + K] * d_jl + q_sym[I * nao + L] * d_jk +
                                                q_jk * dm_sym[I * nao + L] + q_jl * dm_sym[I * nao + K]);
                                        q_acc += dg * w;
                                    }
                                }
                            }
                        }
                        val_2e += mult * q_acc;
                    }
                }
                env_work[idx] = e0;
                out_2e[p_idx] = val_2e * inv_2h;
            }
        }
        gdft_arena_free(lm);
    }

    gdft_arena_free(om);
    return err ? -1 : 0;
}
