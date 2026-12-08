/* C11 OpenMP kernel for 1-electron complex spinor integral assembly via libcint. */
#include "gdft/gdft_x2c.h"
#include "gdft/gdft_arena.h"
#include "gdft/gdft_trc.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef int (*_x2c_cgto_spinor_fn)(int bas_id, const int *bas);
typedef ptrdiff_t (*_x2c_spinor_1e_fn)(double *out, int *dims, int *shls,
    int *atm, int natm, int *bas, int nbas, double *env, void *opt, double *cache);

enum {
    _X2C_BAS_STRIDE = 8,
    _X2C_BAS_ANG = 1,
    _X2C_BAS_NPRIM = 2,
    _X2C_SPINOR_MIN_CACHE = 4096
};

static int _x2c_resolve_threads(int nthreads) {
    if (nthreads > 0)
        return nthreads;
#ifdef _OPENMP
    int nth = omp_get_max_threads();
    return nth > 0 ? nth : 1;
#else
    return 1;
#endif
}

static int64_t _x2c_spinor_cache_len(_x2c_spinor_1e_fn fn, const int *atm, int natm,
    const int *bas, int nbas, const double *env) {
    int64_t need = _X2C_SPINOR_MIN_CACHE;
    int max_l_sh = 0, max_p_sh = 0, max_l = -1, max_p = -1;
    for (int s = 0; s < nbas; s++) {
        const int ang = bas[s * _X2C_BAS_STRIDE + _X2C_BAS_ANG];
        const int npr = bas[s * _X2C_BAS_STRIDE + _X2C_BAS_NPRIM];
        if (ang > max_l) {
            max_l = ang;
            max_l_sh = s;
        }
        if (npr > max_p) {
            max_p = npr;
            max_p_sh = s;
        }
        int shls[2] = { s, s };
        const ptrdiff_t sz = fn(NULL, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, NULL);
        if ((int64_t)sz > need)
            need = (int64_t)sz;
    }
    int mix[2] = { max_l_sh, max_p_sh };
    const ptrdiff_t msz = fn(NULL, NULL, mix, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, NULL);
    if ((int64_t)msz > need)
        need = (int64_t)msz;
    return need * 2;
}

int gdft_x2c_spinor_1e(int64_t cgto_fn, int64_t intor_fn, const int *atm, int natm,
    const int *bas, int nbas, const double *env, int comp, int nthreads,
    double *out_re, double *out_im) {
    GDFT_SPAN_STAGE(sp, "rel", "x2c_spinor_1e");
    if (!cgto_fn || !intor_fn || !atm || !bas || !env || !out_re || !out_im
        || natm <= 0 || nbas <= 0 || comp <= 0)
        return -1;

    const _x2c_cgto_spinor_fn fn_cgto = (_x2c_cgto_spinor_fn)(uintptr_t)cgto_fn;
    const _x2c_spinor_1e_fn fn_intor = (_x2c_spinor_1e_fn)(uintptr_t)intor_fn;

    const gdft_mark om = gdft_arena_mark();
    int *sh_dim = (int *)gdft_take((size_t)nbas * sizeof(int));
    int *sh_off = (int *)gdft_take((size_t)(nbas + 1) * sizeof(int));
    if (!sh_dim || !sh_off) {
        gdft_arena_free(om);
        return -1;
    }

    int n2c = 0, maxd = 1;
    sh_off[0] = 0;
    for (int s = 0; s < nbas; s++) {
        const int d = fn_cgto(s, bas);
        if (d <= 0) {
            gdft_arena_free(om);
            return -1;
        }
        sh_dim[s] = d;
        if (d > maxd)
            maxd = d;
        n2c += d;
        sh_off[s + 1] = n2c;
    }

    const size_t total = (size_t)comp * (size_t)n2c * (size_t)n2c;
    memset(out_re, 0, total * sizeof(double));
    memset(out_im, 0, total * sizeof(double));

    const int64_t cache_len = _x2c_spinor_cache_len(fn_intor, atm, natm, bas, nbas, env);
    const size_t buf_len = (size_t)2 * (size_t)comp * (size_t)maxd * (size_t)maxd;
    const int nth = _x2c_resolve_threads(nthreads);
    const int64_t npairs = (int64_t)nbas * (int64_t)nbas;
    int oom = 0;

#ifdef _OPENMP
#pragma omp parallel num_threads(nth)
#endif
    {
        const gdft_mark lm = gdft_arena_mark();
        double *buf = (double *)gdft_take(buf_len * sizeof(double));
        double *cache = (double *)gdft_take((size_t)cache_len * sizeof(double));
        if (!buf || !cache) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
            oom = 1;
        } else {
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
            for (int64_t ij = 0; ij < npairs; ij++) {
                const int i = (int)(ij / nbas);
                const int j = (int)(ij % nbas);
                const int di = sh_dim[i], dj = sh_dim[j];
                const int oi = sh_off[i], oj = sh_off[j];
                int shls[2] = { i, j };
                if (fn_intor(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, cache)) {
                    for (int c = 0; c < comp; c++) {
                        const size_t c_dst = (size_t)c * (size_t)n2c * (size_t)n2c;
                        const size_t c_src = (size_t)c * (size_t)dj * (size_t)di;
                        for (int p = 0; p < di; p++) {
                            const size_t row = c_dst + (size_t)(oi + p) * (size_t)n2c + (size_t)oj;
                            for (int q = 0; q < dj; q++) {
                                const size_t idx = c_src + (size_t)q * (size_t)di + (size_t)p;
                                out_re[row + (size_t)q] = buf[2 * idx];
                                out_im[row + (size_t)q] = buf[2 * idx + 1];
                            }
                        }
                    }
                }
            }
        }
        gdft_arena_free(lm);
    }

    gdft_arena_free(om);
    return oom ? -1 : 0;
}
