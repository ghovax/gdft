/* Fitting integrals of Cartesian orbital shells with spherical fitting shells, which libcint has no entry for: the
 * Cartesian integral is computed and its fitting indices are transformed with libcint's own transforms. Cartesian
 * fitting functions would be nearly linearly dependent, too ill conditioned for single precision. libcint's calling
 * convention: a null out asks for the scratch size, and the block is column-major with the components last. */
#include "g16.h"
#include "cint.h"
#include "cint_funcs.h"
#include <string.h>

static int ncart_of(const int *bas, int sh) {
    const int l = bas[sh * BAS_SLOTS + ANG_OF];
    return (l + 1) * (l + 2) / 2 * bas[sh * BAS_SLOTS + NCTR_OF];
}

static int nsph_of(const int *bas, int sh) {
    return (2 * bas[sh * BAS_SLOTS + ANG_OF] + 1) * bas[sh * BAS_SLOTS + NCTR_OF];
}

/* (i j | k) with the third index spherical */
static int aux_ket(CINTIntegralFunction *fn, int comp, double *out, int *dims, int *shls, int *atm, int natm, int *bas,
                   int nbas, double *env, void *opt, double *cache) {
    if (!out) {
        const int size = comp * ncart_of(bas, shls[0]) * ncart_of(bas, shls[1]) * ncart_of(bas, shls[2]);
        return fn(NULL, dims, shls, atm, natm, bas, nbas, env, NULL, NULL) + 2 * size;
    }
    const int nij = ncart_of(bas, shls[0]) * ncart_of(bas, shls[1]), nc = ncart_of(bas, shls[2]);
    const int ns = nsph_of(bas, shls[2]), l = bas[shls[2] * BAS_SLOTS + ANG_OF], nctr = bas[shls[2] * BAS_SLOTS + NCTR_OF];
    double *cart = cache, *sph = cart + (size_t)comp * nij * nc, *rest = sph + (size_t)comp * nij * nc;
    if (!fn(cart, dims, shls, atm, natm, bas, nbas, env, (CINTOpt *)opt, rest)) return 0;
    for (int c = 0; c < comp * nctr; c++) {
        const double *res = CINTc2s_ket_sph(sph, nij, cart + (size_t)c * nij * (nc / nctr), l);
        memcpy(out + (size_t)c * nij * (ns / nctr), res, (size_t)nij * (ns / nctr) * sizeof(double));
    }
    return 1;
}

/* (i | j) with both indices spherical */
static int aux_pair(CINTIntegralFunction *fn, int comp, double *out, int *dims, int *shls, int *atm, int natm, int *bas,
                    int nbas, double *env, void *opt, double *cache) {
    if (!out) {
        const int size = comp * ncart_of(bas, shls[0]) * ncart_of(bas, shls[1]);
        return fn(NULL, dims, shls, atm, natm, bas, nbas, env, NULL, NULL) + 3 * size;
    }
    const int ci = ncart_of(bas, shls[0]), cj = ncart_of(bas, shls[1]);
    const int si = nsph_of(bas, shls[0]), sj = nsph_of(bas, shls[1]);
    const int li = bas[shls[0] * BAS_SLOTS + ANG_OF], lj = bas[shls[1] * BAS_SLOTS + ANG_OF];
    double *cart = cache, *half = cart + (size_t)comp * ci * cj, *full = half + (size_t)ci * cj;
    double *rest = full + (size_t)ci * cj;
    if (!fn(cart, dims, shls, atm, natm, bas, nbas, env, (CINTOpt *)opt, rest)) return 0;
    /* fitting shells hold one contraction each */
    for (int c = 0; c < comp; c++) {
        double *bra = CINTc2s_bra_sph(half, cj, cart + (size_t)c * ci * cj, li);
        const double *res = CINTc2s_ket_sph(full, si, bra, lj);
        memcpy(out + (size_t)c * si * sj, res, (size_t)si * sj * sizeof(double));
    }
    return 1;
}

#define MIXED(name, kind, fn, comp)                                                                                    \
    int name(double *out, int *dims, int *shls, int *atm, int natm, int *bas, int nbas, double *env, void *opt,       \
             double *cache) {                                                                                          \
        return kind(fn, comp, out, dims, shls, atm, natm, bas, nbas, env, opt, cache);                                 \
    }

extern CINTIntegralFunction int2c2e_cart, int3c2e_cart, int2c2e_ip1_cart, int3c2e_ip1_cart;
extern CINTIntegralFunction int3c2e_ipip1_cart, int3c2e_ipvip1_cart, int2c2e_ipip1_cart, int2c2e_ip1ip2_cart;

MIXED(g16_eri2c_mixed, aux_pair, int2c2e_cart, 1)
MIXED(g16_eri3c_mixed, aux_ket, int3c2e_cart, 1)
MIXED(g16_iperi2c_mixed, aux_pair, int2c2e_ip1_cart, 3)
MIXED(g16_iperi3c_mixed, aux_ket, int3c2e_ip1_cart, 3)
MIXED(g16_eri3c_ipip_mixed, aux_ket, int3c2e_ipip1_cart, 9)
MIXED(g16_eri3c_ipvip_mixed, aux_ket, int3c2e_ipvip1_cart, 9)
MIXED(g16_eri2c_ipip_mixed, aux_pair, int2c2e_ipip1_cart, 9)
MIXED(g16_eri2c_ipvip_mixed, aux_pair, int2c2e_ip1ip2_cart, 9)
