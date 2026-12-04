/* Active-space FCI, CASSCF(n_elec, n_orb), and MR-CISD over CAS reference in float32.
 * Macro cap and orbital-gradient tolerance: job->cas_maxcyc caps the macro loop (non-positive keeps CAS_MAXIT)
 * and the convergence check is _CAS_GTOL; a macro loop that exhausts the resolved cap with the gradient still above
 * _CAS_GTOL returns -1 so the
 * driver fails loudly like Gaussian. State targeting: job->cas_nroot counts how many lowest CI roots enter
 * each macro (0/1 keeps the legacy lowest-root-specific path bit-identically); k > 1 averages the lowest-k
 * RDMs with equal weights into fgen/gradient and reports the k-th root (roots stay energy-ordered adiabats,
 * no diabatic overlap following). The space is fixed by (nelec, norb) (NPairs has no engine), and the SCF
 * orbitals seed every run (StateGuess has no engine): those legs stay rejected upstream. */
#include "gdft_analysis.h"
#include "gdft_arena.h"
#include "gdft_linalg.h"
#include "priv.h"
#include <float.h>

#ifndef __has_feature
#define __has_feature(x) 0
#endif
#if defined(__clang__) && !defined(__SANITIZE_ADDRESS__) && !__has_feature(address_sanitizer)
#define CAS_VEC_REDUCE _Pragma("clang loop vectorize(enable)")
#else
#define CAS_VEC_REDUCE
#endif

enum { CAS_MAXORB = 12,
    CAS_MAXDET = 4096,
    CAS_MAXIT = 80,
    CAS_LBFGS = 6 };
static const double _CAS_GTOL = 1e-4;
/* denominator floor of the diagonal orbital-rotation preconditioner: the 0.35 step cap plus the halve-on-rise
 * backtracking already contain overshoot, so the floor only needs to regularize genuinely degenerate pairs,
 * not damp flat charge-transfer directions into a crawl. */
static const double _CAS_DFLOOR = 0.05;
/* improvement-test epsilon of the step controller: e_act is float32, so sub-ulp improvements are rounding
 * noise, and treating them as overshoot would halve the step and waste macros on every plateau. */
static const double _CAS_ETOL = 1e-12;

/* Diagonal orbital Hessian of the rotation of orbital p (core or active) into the higher orbital q, with the integral
 * derivatives of the active two-electron part neglected: F = F_core + F_act is the total Fock, n_t the active occupation
 * and G the generalized Fock, all in the current orbitals. Core to virtual is 4 (F_qq - F_pp), active to virtual
 * 2 (n_p F_qq - G_pp), core to active 4 (F_qq - F_pp) + 2 (n_q F_pp - G_qq). */
static double rot_curv(const double *fcore, const double *fact, const double *fgen, const double *rdm1, int64_t nmo, int ncore,
    int ncas, int64_t p, int64_t q) {
    const double fpp = fcore[p * nmo + p] + (ncore ? fact[p * nmo + p] : 0.0);
    const double fqq = fcore[q * nmo + q] + (ncore ? fact[q * nmo + q] : 0.0);
    if (p >= ncore) {
        const int64_t t = p - ncore;
        const double act = ncore ? fqq : fcore[q * nmo + q];
        return 2.0 * (rdm1[t * ncas + t] * act - fgen[p * nmo + p]);
    }
    if (q >= ncore + ncas)
        return 4.0 * (fqq - fpp);
    const int64_t t = q - ncore;
    return 4.0 * (fqq - fpp) + 2.0 * (rdm1[t * ncas + t] * fpp - fgen[q * nmo + q]);
}

static int popcnt32(uint32_t x) { return __builtin_popcount(x); }

/* Generate all bitstrings of nbits with nset bits. */
static int gen_strings(int nbits, int nset, uint32_t *out, int cap) {
    int cnt = 0;
    const uint32_t lim = 1u << nbits;
    for (uint32_t s = 0; s < lim && cnt < cap; s++)
        if (popcnt32(s) == nset)
            out[cnt++] = s;
    return cnt;
}

/* Sign (-1)^k for removing bit pos from bitstring s. */
static double slater_phase(uint32_t s, int pos) {
    const uint32_t mask = (1u << pos) - 1u;
    return (popcnt32(s & mask) & 1) ? -1.0 : 1.0;
}

/* Slater-Condon matrix element <I | H | J> for determinants (ia, ib) and (ja, jb) over n_orb orbitals. */
static double det_h_elem(uint32_t ia, uint32_t ib, uint32_t ja, uint32_t jb, int norb,
    const double *h1, const double *eri) {
#define ERI(p, q, r, s) eri[((int64_t)(p) * norb + (q)) * (norb * norb) + (int64_t)(r) * norb + (s)]
    const uint32_t da = ia ^ ja, db = ib ^ jb;
    const int na_diff = popcnt32(da) / 2, nb_diff = popcnt32(db) / 2;
    const int ndiff = na_diff + nb_diff;
    if (ndiff > 2)
        return 0.0;

    if (ndiff == 0) {
        double val = 0.0;
        for (int p = 0; p < norb; p++) {
            const int oa = (ia >> p) & 1, ob = (ib >> p) & 1;
            if (oa)
                val += h1[p * norb + p];
            if (ob)
                val += h1[p * norb + p];
            if (oa && ob)
                val += ERI(p, p, p, p);
            for (int q = p + 1; q < norb; q++) {
                const int qa = (ia >> q) & 1, qb = (ib >> q) & 1;
                if (oa && qa)
                    val += ERI(p, p, q, q) - ERI(p, q, q, p);
                if (ob && qb)
                    val += ERI(p, p, q, q) - ERI(p, q, q, p);
                if (oa && qb)
                    val += ERI(p, p, q, q);
                if (ob && qa)
                    val += ERI(p, p, q, q);
            }
        }
        return val;
    }

    if (ndiff == 1) {
        const uint32_t src = na_diff ? ia : ib, dst = na_diff ? ja : jb;
        const uint32_t other = na_diff ? ib : ia;
        const int p = __builtin_ctz(src & ~dst), q = __builtin_ctz(dst & ~src);
        const uint32_t common = src & dst;
        double ph = slater_phase(src, p) * slater_phase(dst, q);
        double val = h1[p * norb + q];
        for (int r = 0; r < norb; r++) {
            if ((common >> r) & 1)
                val += ERI(p, q, r, r) - ERI(p, r, r, q);
            if ((other >> r) & 1)
                val += ERI(p, q, r, r);
        }
        return ph * val;
    }

    /* ndiff == 2 */
    if (na_diff == 1 && nb_diff == 1) {
        const int p = __builtin_ctz(ia & ~ja), r = __builtin_ctz(ja & ~ia);
        const int q = __builtin_ctz(ib & ~jb), s = __builtin_ctz(jb & ~ib);
        const double ph = slater_phase(ia, p) * slater_phase(ja, r) * slater_phase(ib, q) * slater_phase(jb, s);
        return ph * ERI(p, r, q, s);
    }
    const uint32_t src = na_diff == 2 ? ia : ib, dst = na_diff == 2 ? ja : jb;
    uint32_t rem_s = src & ~dst, rem_d = dst & ~src;
    const int p = __builtin_ctz(rem_s);
    rem_s &= rem_s - 1;
    const int q = __builtin_ctz(rem_s);
    const int r = __builtin_ctz(rem_d);
    rem_d &= rem_d - 1;
    const int s = __builtin_ctz(rem_d);
    const double ph = slater_phase(src, p) * slater_phase(src ^ (1u << p), q) * slater_phase(dst, r) * slater_phase(dst ^ (1u << r), s);
    return ph * (ERI(p, r, q, s) - ERI(p, s, q, r));
#undef ERI
}

/* Solve lowest root of CI Hamiltonian over dets (da[ndet], db[ndet]) using full eigh or Davidson. */
static int solve_ci(const gdft_blas *bl, int ndet, const uint32_t *da, const uint32_t *db, int norb,
    const double *h1, const double *eri, double *e_out, double *c_out) {
    if (ndet <= 0)
        return -1;
    if (ndet == 1) {
        *e_out = det_h_elem(da[0], db[0], da[0], db[0], norb, h1, eri);
        c_out[0] = 1.0;
        return 0;
    }
    if (ndet <= 512) {
        double *hmat = malloc((size_t)(ndet * ndet) * sizeof(double));
        double *eval = malloc((size_t)ndet * sizeof(double));
        if (!hmat || !eval)
            return free(hmat), free(eval), -1;
#pragma omp parallel for schedule(dynamic, 4) if (ndet > 32)
        for (int i = 0; i < ndet; i++) {
            hmat[i * ndet + i] = det_h_elem(da[i], db[i], da[i], db[i], norb, h1, eri);
            for (int j = i + 1; j < ndet; j++) {
                const double v = det_h_elem(da[i], db[i], da[j], db[j], norb, h1, eri);
                hmat[i * ndet + j] = hmat[j * ndet + i] = v;
            }
        }
        const int bad = gdft_eigh(bl, ndet, hmat, eval);
        if (!bad) {
            *e_out = eval[0];
            memcpy(c_out, hmat, (size_t)ndet * sizeof(double));
        }
        free(hmat), free(eval);
        return bad ? -1 : 0;
    }

    /* Davidson for larger CI spaces */
    const int maxk = ndet < 32 ? ndet : 32;
    double *diag = malloc((size_t)ndet * sizeof(double));
    double *basis = malloc((size_t)(maxk * ndet) * sizeof(double));
    double *prods = malloc((size_t)(maxk * ndet) * sizeof(double));
    double *cand = malloc((size_t)ndet * sizeof(double));
    if (!diag || !basis || !prods || !cand)
        return free(diag), free(basis), free(prods), free(cand), -1;
    int best = 0;
    for (int i = 0; i < ndet; i++) {
        diag[i] = det_h_elem(da[i], db[i], da[i], db[i], norb, h1, eri);
        if (diag[i] < diag[best])
            best = i;
    }
    memset(basis, 0, (size_t)ndet * sizeof(double));
    basis[best] = 1.0;
    int conv = 0;
    double curv = 0.0, cnorm = 0.0;
    for (int k = 1; k <= maxk; k++) {
        const double *b = basis + (k - 1) * ndet;
        double *p = prods + (k - 1) * ndet;
#pragma omp parallel for schedule(dynamic, 4) if (ndet > 64)
        for (int i = 0; i < ndet; i++) {
            double sum = (double)diag[i] * (double)b[i];
            for (int j = 0; j < ndet; j++) {
                if (j == i)
                    continue;
                const double hij = det_h_elem(da[i], db[i], da[j], db[j], norb, h1, eri);
                if (hij != 0.0)
                    sum += (double)hij * (double)b[j];
            }
            p[i] = (double)sum;
        }
        if (gdft_dav_step(bl, k, ndet, basis, prods, diag, 1e-3, 1e-5, &curv, c_out, cand, &cnorm, &conv)) {
            free(diag), free(basis), free(prods), free(cand);
            return -1;
        }
        if (conv || k == maxk || cnorm <= 1e-5)
            break;
        memcpy(basis + k * ndet, cand, (size_t)ndet * sizeof(double));
    }
    *e_out = curv;
    free(diag), free(basis), free(prods), free(cand);
    return 0;
}

/* Block matrix-vector product W[b, i] = sum_j H[i, j] V[b, j] for b = 0..nvec-1, amortizing Slater-Condon
 * element evaluation across the block of trial vectors in chunks of 16. */
static void ci_hmatvec_blk(int ndet, const uint32_t *restrict da, const uint32_t *restrict db, int norb,
    const double *restrict h1, const double *restrict eri, const double *restrict diag,
    int nvec, const double *restrict V, double *restrict W) {
    for (int b0 = 0; b0 < nvec; b0 += 16) {
        const int nb = nvec - b0 < 16 ? nvec - b0 : 16;
#pragma omp parallel for schedule(dynamic, 8) if (ndet > 64)
        for (int i = 0; i < ndet; i++) {
            double acc[16];
            const double di = diag[i];
            for (int b = 0; b < nb; b++)
                acc[b] = di * V[(size_t)(b0 + b) * (size_t)ndet + (size_t)i];
            for (int j = 0; j < ndet; j++) {
                if (j == i)
                    continue;
                const double hij = det_h_elem(da[i], db[i], da[j], db[j], norb, h1, eri);
                if (hij != 0.0) {
                    for (int b = 0; b < nb; b++)
                        acc[b] += hij * V[(size_t)(b0 + b) * (size_t)ndet + (size_t)j];
                }
            }
            for (int b = 0; b < nb; b++)
                W[(size_t)(b0 + b) * (size_t)ndet + (size_t)i] = acc[b];
        }
    }
}

/* Lowest-k roots of the CI Hamiltonian over dets (da[ndet], db[ndet]): e_out[k] ascending,
 * c_out[k * ndet] row-wise (row s holds root s, matching the gdft_eigh_f32 row convention).
 * Uses dense eigh for ndet <= 512 and preconditioned k-root block-Davidson with thick restart above. */
static int solve_ci_roots(const gdft_blas *bl, int ndet, const uint32_t *da, const uint32_t *db, int norb,
    int k, const double *h1, const double *eri, double *e_out, double *c_out) {
    if (k <= 0 || k > ndet)
        return -1; /* NRoot above the computed states has no engine */
    if (ndet == 1) {
        *e_out = det_h_elem(da[0], db[0], da[0], db[0], norb, h1, eri);
        c_out[0] = 1.0;
        return 0;
    }
    const gdft_mark smark = gdft_arena_mark();
    if (ndet <= 512) {
        double *hmat = gdft_take((size_t)(ndet * ndet) * sizeof(double));
        double *eval = gdft_take((size_t)ndet * sizeof(double));
        if (!hmat || !eval)
            return gdft_arena_free(smark), -1;
#pragma omp parallel for schedule(dynamic, 4) if (ndet > 32)
        for (int i = 0; i < ndet; i++) {
            hmat[i * ndet + i] = det_h_elem(da[i], db[i], da[i], db[i], norb, h1, eri);
            for (int j = i + 1; j < ndet; j++) {
                const double v = det_h_elem(da[i], db[i], da[j], db[j], norb, h1, eri);
                hmat[i * ndet + j] = hmat[j * ndet + i] = v;
            }
        }
        const int bad = gdft_eigh(bl, ndet, hmat, eval);
        if (!bad) {
            for (int s = 0; s < k; s++) {
                e_out[s] = eval[s];
                memcpy(c_out + (size_t)s * (size_t)ndet, hmat + (size_t)s * (size_t)ndet,
                    (size_t)ndet * sizeof(double));
            }
        }
        gdft_arena_free(smark);
        return bad ? -1 : 0;
    }

    /* Preconditioned k-root block-Davidson with thick restart for ndet > 512 */
    const int max_sub_raw = 6 * k > 48 ? 6 * k : 48;
    const int max_sub = max_sub_raw < ndet ? max_sub_raw : ndet;
    int keep_sub = 2 * k > k + 4 ? 2 * k : k + 4;
    if (keep_sub > max_sub - k)
        keep_sub = max_sub - k > k ? max_sub - k : k;
    const int m0 = keep_sub < ndet ? keep_sub : ndet;
    const double rtol = 1e-4, precond_flr = 1e-2, orth_tol = 1e-5;
    const int max_iter = 80;

    double *diag = gdft_take((size_t)ndet * sizeof(double));
    double *V = gdft_take((size_t)max_sub * (size_t)ndet * sizeof(double));
    double *W = gdft_take((size_t)max_sub * (size_t)ndet * sizeof(double));
    double *hsub = gdft_take((size_t)max_sub * (size_t)max_sub * sizeof(double));
    double *eval = gdft_take((size_t)max_sub * sizeof(double));
    double *X = gdft_take((size_t)k * (size_t)ndet * sizeof(double));
    double *HX = gdft_take((size_t)k * (size_t)ndet * sizeof(double));
    double *cand = gdft_take((size_t)k * (size_t)ndet * sizeof(double));
    double *tmp = gdft_take((size_t)keep_sub * (size_t)ndet * sizeof(double));
    int *seed = gdft_take((size_t)m0 * sizeof(int));
    if (!diag || !V || !W || !hsub || !eval || !X || !HX || !cand || !tmp || !seed)
        return gdft_arena_free(smark), -1;

#pragma omp parallel for schedule(static) if (ndet > 64)
    for (int i = 0; i < ndet; i++)
        diag[i] = det_h_elem(da[i], db[i], da[i], db[i], norb, h1, eri);

    /* Select lowest-m0 diagonal determinants as initial orthonormal guess */
    for (int s = 0; s < m0; s++) {
        int best = -1;
        for (int i = 0; i < ndet; i++) {
            int used = 0;
            for (int p = 0; p < s; p++)
                if (seed[p] == i) {
                    used = 1;
                    break;
                }
            if (!used && (best < 0 || diag[i] < diag[best]))
                best = i;
        }
        seed[s] = best;
    }
    memset(V, 0, (size_t)m0 * (size_t)ndet * sizeof(double));
    for (int s = 0; s < m0; s++)
        V[(size_t)s * (size_t)ndet + (size_t)seed[s]] = 1.0;

    int m = m0, n_new = m0, ok = 0;
    for (int iter = 0; iter < max_iter; iter++) {
        ci_hmatvec_blk(ndet, da, db, norb, h1, eri, diag, n_new,
            V + (size_t)(m - n_new) * (size_t)ndet,
            W + (size_t)(m - n_new) * (size_t)ndet);

        /* Rayleigh-Ritz projection: hsub = V W^T (symmetrized) */
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, m, m, ndet, 1.0, V, ndet, W, ndet, 0.0, hsub, m);
        for (int a = 0; a < m; a++)
            for (int b = a + 1; b < m; b++) {
                const double avg = 0.5 * (hsub[a * m + b] + hsub[b * m + a]);
                hsub[a * m + b] = hsub[b * m + a] = avg;
            }
        if (gdft_eigh(bl, m, hsub, eval)) {
            gdft_arena_free(smark);
            return -1;
        }

        /* Lowest k Ritz pairs: X = hsub[0..k-1] V, HX = hsub[0..k-1] W */
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, k, ndet, m, 1.0, hsub, m, V, ndet, 0.0, X, ndet);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, k, ndet, m, 1.0, hsub, m, W, ndet, 0.0, HX, ndet);

        /* Residuals and Davidson diagonal preconditioning */
        int n_cand = 0;
        double max_res = 0.0;
        for (int s = 0; s < k; s++) {
            const double es = eval[s];
            const double *restrict xs = X + (size_t)s * (size_t)ndet;
            const double *restrict hxs = HX + (size_t)s * (size_t)ndet;
            double r2 = 0.0;
            for (int i = 0; i < ndet; i++) {
                const double ri = hxs[i] - es * xs[i];
                r2 += ri * ri;
            }
            const double rn = sqrt(r2);
            if (rn > max_res)
                max_res = rn;
            if (rn > rtol) {
                double *restrict tc = cand + (size_t)n_cand * (size_t)ndet;
                for (int i = 0; i < ndet; i++) {
                    const double ri = hxs[i] - es * xs[i];
                    const double d = diag[i] - es;
                    const double den = fabs(d) < precond_flr ? (d >= 0.0 ? precond_flr : -precond_flr) : d;
                    tc[i] = ri / den;
                }
                n_cand++;
            }
        }
        if (max_res <= rtol || n_cand == 0) {
            ok = 1;
            break;
        }

        /* Thick restart if subspace would overflow max_sub */
        if (m + n_cand > max_sub) {
            const int keep = keep_sub < m ? keep_sub : m;
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, keep, ndet, m, 1.0, hsub, m, V, ndet, 0.0, tmp, ndet);
            memcpy(V, tmp, (size_t)keep * (size_t)ndet * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, keep, ndet, m, 1.0, hsub, m, W, ndet, 0.0, tmp, ndet);
            memcpy(W, tmp, (size_t)keep * (size_t)ndet * sizeof(double));
            m = keep;
        }

        /* Two-pass Modified Gram-Schmidt orthogonalization against V[0..m-1] */
        n_new = 0;
        for (int c = 0; c < n_cand && m < max_sub; c++) {
            double *restrict tc = cand + (size_t)c * (size_t)ndet;
            for (int pass = 0; pass < 2; pass++) {
                for (int a = 0; a < m; a++) {
                    const double *restrict va = V + (size_t)a * (size_t)ndet;
                    double dot = 0.0;
                    for (int i = 0; i < ndet; i++)
                        dot += va[i] * tc[i];
                    for (int i = 0; i < ndet; i++)
                        tc[i] -= dot * va[i];
                }
            }
            double n2 = 0.0;
            for (int i = 0; i < ndet; i++)
                n2 += tc[i] * tc[i];
            const double nrm = sqrt(n2);
            if (nrm > orth_tol) {
                const double inv = 1.0 / nrm;
                double *restrict dst = V + (size_t)m * (size_t)ndet;
                for (int i = 0; i < ndet; i++)
                    dst[i] = tc[i] * inv;
                m++;
                n_new++;
            }
        }
        if (n_new == 0) {
            ok = (max_res < 1e-2);
            break;
        }
    }

    for (int s = 0; s < k; s++) {
        e_out[s] = eval[s];
        memcpy(c_out + (size_t)s * (size_t)ndet, X + (size_t)s * (size_t)ndet, (size_t)ndet * sizeof(double));
    }
    gdft_arena_free(smark);
    return ok ? 0 : -1;
}

/* Compute active-space 1-RDM rdm1 (ncas, ncas) and 2-RDM rdm2 (ncas^4) from CI vector c. */
static void compute_rdm(int ndet, const uint32_t *da, const uint32_t *db, int ncas, const double *c,
    double *rdm1, double *rdm2) {
    const int n2 = ncas * ncas;
    memset(rdm1, 0, (size_t)n2 * sizeof(double));
    memset(rdm2, 0, (size_t)(n2 * n2) * sizeof(double));
    for (int i = 0; i < ndet; i++) {
        const double ci = c[i];
        if (fabs(ci) < 1e-9)
            continue;
        for (int j = 0; j < ndet; j++) {
            const double cij = ci * c[j];
            if (fabs(cij) < 1e-10)
                continue;
            const uint32_t d_a = da[i] ^ da[j], d_b = db[i] ^ db[j];
            const int na = popcnt32(d_a) / 2, nb = popcnt32(d_b) / 2;
            if (na + nb == 0) {
                for (int p = 0; p < ncas; p++) {
                    const int oa = (da[i] >> p) & 1, ob = (db[i] >> p) & 1;
                    rdm1[p * ncas + p] += (double)(oa + ob) * cij;
                    if (oa && ob)
                        rdm2[((p * ncas + p) * ncas + p) * ncas + p] += 2.0 * cij;
                    for (int q = p + 1; q < ncas; q++) {
                        const int qa = (da[i] >> q) & 1, qb = (db[i] >> q) & 1;
                        if (oa && qa) {
                            rdm2[((p * ncas + p) * ncas + q) * ncas + q] += cij;
                            rdm2[((q * ncas + q) * ncas + p) * ncas + p] += cij;
                            rdm2[((p * ncas + q) * ncas + q) * ncas + p] -= cij;
                            rdm2[((q * ncas + p) * ncas + p) * ncas + q] -= cij;
                        }
                        if (ob && qb) {
                            rdm2[((p * ncas + p) * ncas + q) * ncas + q] += cij;
                            rdm2[((q * ncas + q) * ncas + p) * ncas + p] += cij;
                            rdm2[((p * ncas + q) * ncas + q) * ncas + p] -= cij;
                            rdm2[((q * ncas + p) * ncas + p) * ncas + q] -= cij;
                        }
                        if (oa && qb) {
                            rdm2[((p * ncas + p) * ncas + q) * ncas + q] += cij;
                            rdm2[((q * ncas + q) * ncas + p) * ncas + p] += cij;
                        }
                        if (ob && qa) {
                            rdm2[((p * ncas + p) * ncas + q) * ncas + q] += cij;
                            rdm2[((q * ncas + q) * ncas + p) * ncas + p] += cij;
                        }
                    }
                }
            } else if (na + nb == 1) {
                const uint32_t src = na ? da[i] : db[i], dst = na ? da[j] : db[j];
                const uint32_t other = na ? db[i] : da[i];
                const int p = __builtin_ctz(src & ~dst), q = __builtin_ctz(dst & ~src);
                const double v = slater_phase(src, p) * slater_phase(dst, q) * cij;
                rdm1[p * ncas + q] += v;
                const uint32_t common = src & dst;
                for (int r = 0; r < ncas; r++) {
                    if ((common >> r) & 1) {
                        rdm2[((p * ncas + q) * ncas + r) * ncas + r] += v;
                        rdm2[((r * ncas + r) * ncas + p) * ncas + q] += v;
                        rdm2[((p * ncas + r) * ncas + r) * ncas + q] -= v;
                        rdm2[((r * ncas + q) * ncas + p) * ncas + r] -= v;
                    }
                    if ((other >> r) & 1) {
                        rdm2[((p * ncas + q) * ncas + r) * ncas + r] += v;
                        rdm2[((r * ncas + r) * ncas + p) * ncas + q] += v;
                    }
                }
            } else if (na == 1 && nb == 1) {
                const int p = __builtin_ctz(da[i] & ~da[j]), r = __builtin_ctz(da[j] & ~da[i]);
                const int q = __builtin_ctz(db[i] & ~db[j]), s = __builtin_ctz(db[j] & ~db[i]);
                const double v = slater_phase(da[i], p) * slater_phase(da[j], r) * slater_phase(db[i], q) * slater_phase(db[j], s) * cij;
                rdm2[((p * ncas + r) * ncas + q) * ncas + s] += v;
                rdm2[((q * ncas + s) * ncas + p) * ncas + r] += v;
            } else if (na + nb == 2) {
                const uint32_t src = na == 2 ? da[i] : db[i], dst = na == 2 ? da[j] : db[j];
                uint32_t rs = src & ~dst, rd = dst & ~src;
                const int p = __builtin_ctz(rs);
                rs &= rs - 1;
                const int q = __builtin_ctz(rs);
                const int r = __builtin_ctz(rd);
                rd &= rd - 1;
                const int s = __builtin_ctz(rd);
                const double v = slater_phase(src, p) * slater_phase(src ^ (1u << p), q) * slater_phase(dst, r) * slater_phase(dst ^ (1u << r), s) * cij;
                rdm2[((p * ncas + r) * ncas + q) * ncas + s] += v;
                rdm2[((q * ncas + s) * ncas + p) * ncas + r] += v;
                rdm2[((p * ncas + s) * ncas + q) * ncas + r] -= v;
                rdm2[((q * ncas + r) * ncas + p) * ncas + s] -= v;
            }
        }
    }
}

/* Equal-weight average of the lowest-k CI states' RDMs into rdm1/rdm2 (r1t/r2t scratch): the SA-RDMs
 * feeding fgen/gradient when job->cas_nroot > 1. */
static void sa_average_rdm(int ndet, const uint32_t *restrict da, const uint32_t *restrict db, int ncas, int k,
    const double *restrict c_all, double *restrict rdm1, double *restrict rdm2, double *restrict r1t, double *restrict r2t) {
    const int n2 = ncas * ncas, n4 = n2 * n2;
    const double w = 1.0 / (double)k;
    memset(rdm1, 0, (size_t)n2 * sizeof(double));
    memset(rdm2, 0, (size_t)n4 * sizeof(double));
    for (int s = 0; s < k; s++) {
        compute_rdm(ndet, da, db, ncas, c_all + (size_t)s * (size_t)ndet, r1t, r2t);
        for (int i = 0; i < n2; i++)
            rdm1[i] += w * r1t[i];
        for (int i = 0; i < n4; i++)
            rdm2[i] += w * r2t[i];
    }
}

int gdft_cas_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int mrci, double *e_tot, double *e_corr) {
    return gdft_cas_run_grad(w, job, m, mrci, e_tot, e_corr, NULL);
}

int gdft_cas_run_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int mrci, double *e_tot, double *e_corr,
    double *grad) {
    if (!w->dfb || w->df.pack || m->nspin != 1)
        return -1;
    const gdft_blas *bl = job->bl;
    const gdft_cint *ci = job->ci;
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit, nn = n * n;
    const int cas_nt = (n * nfit < 4096) ? 1 : (job->nthreads > 0 ? job->nthreads : 1);
    const int saved_bl_thr = (cas_nt == 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (cas_nt == 1 && bl->set_threads)
        bl->set_threads(1);
    const int nelec_cas = job->cas_elec > 0 ? job->cas_elec : (m->nelec >= 2 ? 2 : m->nelec);
    const int ncas = job->cas_orb > 0 ? job->cas_orb : (nmo >= 2 ? 2 : (int)nmo);
    const int ncore = (m->nelec - nelec_cas) / 2;
    const int na_cas = (nelec_cas + (job->smult > 1 ? job->smult - 1 : 0)) / 2;
    const int nb_cas = nelec_cas - na_cas;
    if (ncore < 0 || ncore + ncas > nmo || ncas > CAS_MAXORB || na_cas < 0 || nb_cas < 0 || na_cas > ncas || nb_cas > ncas)
        return -1;

    /* One-electron core Hamiltonian and nuclear repulsion */
    const int64_t sh[2] = { 0, m->nbas };
    double *T_d = calloc((size_t)nn, sizeof(double)), *V_d = calloc((size_t)nn, sizeof(double));
    double *H_ao = malloc((size_t)nn * sizeof(double)), *C = malloc((size_t)(n * nmo) * sizeof(double));
    if (!T_d || !V_d || !H_ao || !C)
        return free(T_d), free(V_d), free(H_ao), free(C), -1;
    gdft_int_mat(ci->kin, 0, gdft_query_work(ci->kin, 2, m->atm, m->natm, m->bas, m->nbas, m->env), T_d,
        m->ao_offs, sh, sh, 1, 1, n, n, m->atm, m->natm, m->bas, m->nbas, m->env, cas_nt);
    gdft_int_mat(ci->nuc, 0, gdft_query_work(ci->nuc, 2, m->atm, m->natm, m->bas, m->nbas, m->env), V_d,
        m->ao_offs, sh, sh, 1, 1, n, n, m->atm, m->natm, m->bas, m->nbas, m->env, cas_nt);
    for (int64_t i = 0; i < nn; i++)
        H_ao[i] = (double)(T_d[i] + V_d[i]);
    free(T_d), free(V_d);
    memcpy(C, w->C_f, (size_t)(n * nmo) * sizeof(double));

    const double enuc = gdft_enuc(m->natm, m->zval, m->xyz_d);

    /* Enumerate active-space determinants */
    uint32_t astr[1 << 12], bstr[1 << 12];
    const int nsa = gen_strings(ncas, na_cas, astr, 1 << 12);
    const int nsb = gen_strings(ncas, nb_cas, bstr, 1 << 12);
    const int ndet = nsa * nsb;
    if (ndet > CAS_MAXDET)
        return free(H_ao), free(C), -1;
    if (ndet <= 0)
        return free(H_ao), free(C), -1;
    uint32_t *da = calloc((size_t)ndet, sizeof(uint32_t)), *db = calloc((size_t)ndet, sizeof(uint32_t));
    double *c_ci = malloc((size_t)ndet * sizeof(double));
    if (!da || !db || !c_ci)
        return free(H_ao), free(C), free(da), free(db), free(c_ci), -1;
    /* CASSCF state targeting: job->cas_nroot counts the lowest CI roots entering each macro; 0/1 keeps the
     * legacy lowest-root-specific path. Negative NRoot, NRoot above the determinant count, and NRoot > 1
     * under MRCI (the MRCI secular stays lowest-root-only) have no engine and fail loud like Gaussian. */
    if (job->cas_nroot < 0)
        return free(H_ao), free(C), free(da), free(db), free(c_ci), -1; /* negative NRoot has no engine */
    const int nroot = job->cas_nroot <= 1 ? 1 : job->cas_nroot;
    if (nroot > ndet)
        return free(H_ao), free(C), free(da), free(db), free(c_ci), -1; /* NRoot above computed states: no engine */
    if (nroot > 1 && mrci)
        return free(H_ao), free(C), free(da), free(db), free(c_ci), -1; /* SA reference under MRCI: no engine */
    for (int ia = 0; ia < nsa; ia++)
        for (int ib = 0; ib < nsb; ib++)
            da[ia * nsb + ib] = astr[ia], db[ia * nsb + ib] = bstr[ib];

    const int64_t mm = nmo * nmo, nc2 = (int64_t)ncas * ncas;
    double *bpq = malloc((size_t)(nfit * mm) * sizeof(double));
    double *eri_cas = malloc((size_t)(nc2 * nc2) * sizeof(double));
    double *fcore = malloc((size_t)mm * sizeof(double)), *h_cas = malloc((size_t)nc2 * sizeof(double));
    double *rdm1 = malloc((size_t)nc2 * sizeof(double)), *rdm2 = malloc((size_t)(nc2 * nc2) * sizeof(double));
    double *D_ao = calloc((size_t)nn, sizeof(double)), *F_ao = malloc((size_t)nn * sizeof(double));
    double *D_d = calloc((size_t)nn, sizeof(double)), *jk_d = calloc((size_t)(2 * nn), sizeof(double));
    double *occ_c = malloc((size_t)(n * (ncore > 0 ? ncore : 1)) * sizeof(double));
    double *tmp_mo = malloc((size_t)(n * nmo) * sizeof(double));
    double *fgen = malloc((size_t)mm * sizeof(double)), *kmat = malloc((size_t)mm * sizeof(double));
    double *rot = malloc((size_t)mm * sizeof(double)), *cnew = malloc((size_t)(n * nmo) * sizeof(double));
    double *gvec = calloc((size_t)mm, sizeof(double)), *gprev = calloc((size_t)mm, sizeof(double));
    double *kprev = calloc((size_t)mm, sizeof(double)), *hdiag = calloc((size_t)mm, sizeof(double));
    double *qvec = calloc((size_t)mm, sizeof(double));
    double *l_s = calloc((size_t)(CAS_LBFGS * mm), sizeof(double));
    double *l_y = calloc((size_t)(CAS_LBFGS * mm), sizeof(double));
    double *b_cas_m = malloc((size_t)(nfit * nc2) * sizeof(double));
    double *g_cas_m = malloc((size_t)(nfit * nc2) * sizeof(double));
    double *b_q_act = malloc((size_t)(nmo * nfit * ncas) * sizeof(double));
    double *d_cas_ao_m = malloc((size_t)nn * sizeof(double));
    double *ca_m = malloc((size_t)(n * ncas) * sizeof(double));
    double *ct_m = malloc((size_t)(n * ncas) * sizeof(double));
    double *no_vec_m = malloc((size_t)nc2 * sizeof(double));
    double *no_occ_m = malloc((size_t)ncas * sizeof(double));
    double *occ_a_m = malloc((size_t)(n * ncas) * sizeof(double));
    double *fact_m = malloc((size_t)mm * sizeof(double));
    double l_rho[CAS_LBFGS] = { 0 };
    int l_cnt = 0, l_have_prev = 0, just_backtracked = 0, flat_cnt = 0;
    if (!bpq || !eri_cas || !fcore || !h_cas || !rdm1 || !rdm2 || !D_ao || !F_ao || !D_d || !jk_d || !occ_c
        || !tmp_mo || !fgen || !kmat || !rot || !cnew || !gvec || !gprev || !kprev || !hdiag || !qvec || !l_s || !l_y
        || !b_cas_m || !g_cas_m || !b_q_act || !d_cas_ao_m || !ca_m || !ct_m || !no_vec_m || !no_occ_m
        || !occ_a_m || !fact_m) {
        free(H_ao), free(C), free(da), free(db), free(c_ci), free(bpq), free(eri_cas), free(fcore), free(h_cas),
            free(rdm1), free(rdm2), free(D_ao), free(F_ao), free(D_d), free(jk_d), free(occ_c), free(tmp_mo),
            free(fgen), free(kmat), free(rot), free(cnew), free(gvec), free(gprev), free(kprev), free(hdiag),
            free(qvec), free(l_s), free(l_y), free(b_cas_m), free(g_cas_m), free(b_q_act), free(d_cas_ao_m),
            free(ca_m), free(ct_m), free(no_vec_m), free(no_occ_m), free(occ_a_m), free(fact_m);
        return -1;
    }

    double e_cas = 0.0, e_best = 1e30, e_obj = 0.0, e_obj_best = 1e30;
    double step_scale = 1.0;
    double *C_best = malloc((size_t)(n * nmo) * sizeof(double));
    if (!C_best) {
        free(b_cas_m), free(g_cas_m), free(b_q_act), free(d_cas_ao_m), free(ca_m), free(ct_m), free(no_vec_m), free(no_occ_m), free(occ_a_m), free(fact_m),
            free(H_ao), free(C), free(da), free(db), free(c_ci), free(bpq), free(eri_cas), free(fcore), free(h_cas),
            free(rdm1), free(rdm2), free(D_ao), free(F_ao), free(D_d), free(jk_d), free(occ_c), free(tmp_mo),
            free(fgen), free(kmat), free(rot), free(cnew), free(gvec), free(gprev), free(kprev), free(hdiag),
            free(qvec), free(l_s), free(l_y);
        return -1;
    }
    memcpy(C_best, C, (size_t)(n * nmo) * sizeof(double));
    /* SA scratch for nroot > 1 only: k root energies, k CI vectors, and one RDM pair (nroot == 1 allocates
     * nothing, keeping the legacy path bit-identical down to allocation). */
    double *e_roots = NULL, *c_roots = NULL, *r1t = NULL, *r2t = NULL;
    if (nroot > 1) {
        e_roots = malloc((size_t)nroot * sizeof(double));
        c_roots = malloc((size_t)nroot * (size_t)ndet * sizeof(double));
        r1t = malloc((size_t)nc2 * sizeof(double));
        r2t = malloc((size_t)(nc2 * nc2) * sizeof(double));
        if (!e_roots || !c_roots || !r1t || !r2t) {
            free(b_cas_m), free(g_cas_m), free(b_q_act), free(d_cas_ao_m), free(ca_m), free(ct_m), free(no_vec_m), free(no_occ_m), free(occ_a_m), free(fact_m),
                free(gvec), free(gprev), free(kprev), free(hdiag), free(qvec), free(l_s), free(l_y),
                free(C_best), free(H_ao), free(C), free(da), free(db), free(c_ci), free(bpq), free(eri_cas),
                free(fcore), free(h_cas), free(rdm1), free(rdm2), free(D_ao), free(F_ao), free(D_d), free(jk_d),
                free(occ_c), free(tmp_mo), free(fgen), free(kmat), free(rot), free(cnew), free(e_roots),
                free(c_roots), free(r1t), free(r2t);
            return -1;
        }
    }
    /* CASSCF MaxCyc caps the macro loop; non-positive keeps CAS_MAXIT */
    const int max_macro = mrci ? 1 : (job->cas_maxcyc > 0 ? job->cas_maxcyc : CAS_MAXIT);
    int conv = 0;
    for (int it = 0; it < max_macro; it++) {
        /* 1. Core Fock operator and core energy */
        double e_core = enuc;
        if (ncore > 0) {
            for (int64_t mu = 0; mu < n; mu++)
                for (int64_t i = 0; i < ncore; i++)
                    occ_c[mu * ncore + i] = C[mu * nmo + i];
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, ncore, 2.0, occ_c, ncore, occ_c, ncore, 0.0, D_ao, n);
            for (int64_t i = 0; i < nn; i++)
                D_d[i] = (double)D_ao[i];
            gdft_df_coul(bl, w->dfb, &w->df.mf, n, w->df.pack, D_d, 1, NULL, jk_d, cas_nt);
            gdft_df_ex_f(bl, nfit, n, ncore, w->dfb, occ_c, 32, cas_nt, jk_d + nn);
            for (int64_t i = 0; i < nn; i++) {
                const double fval = H_ao[i] + (double)(jk_d[i] - jk_d[nn + i]);
                F_ao[i] = fval;
                e_core += 0.5 * (double)D_ao[i] * (double)(H_ao[i] + fval);
            }
        } else {
            memcpy(F_ao, H_ao, (size_t)nn * sizeof(double));
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, F_ao, n, C, nmo, 0.0, tmp_mo, nmo);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, C, nmo, tmp_mo, nmo, 0.0, fcore, nmo);

        /* 2. Active-space integrals */
        gdft_df_bpq(bl, nfit, n, nmo, 0, nmo, w->dfb, C, bpq);
        for (int64_t P = 0; P < nfit; P++)
            for (int t = 0; t < ncas; t++)
                for (int u = 0; u < ncas; u++)
                    b_cas_m[(P * ncas + t) * ncas + u] = bpq[(P * nmo + ncore + t) * nmo + ncore + u];
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nc2, nc2, nfit, 1.0, b_cas_m, nc2, b_cas_m, nc2, 0.0, eri_cas, nc2);
        for (int t = 0; t < ncas; t++)
            for (int u = 0; u < ncas; u++)
                h_cas[t * ncas + u] = fcore[(ncore + t) * nmo + ncore + u];

        /* 3. Solve CASCI: nroot == 1 runs the legacy lowest-root solve verbatim; nroot > 1 solves
         * the lowest k roots and reports the selected (k-th) root at the SA orbitals. */
        double e_act = 0.0, e_sa_act = 0.0;
        if (nroot == 1) {
            if (solve_ci(bl, ndet, da, db, ncas, h_cas, eri_cas, &e_act, c_ci))
                break;
            e_sa_act = e_act;
        } else {
            if (solve_ci_roots(bl, ndet, da, db, ncas, nroot, h_cas, eri_cas, e_roots, c_roots))
                break;
            e_act = e_roots[nroot - 1];
            double sa_sum = 0.0;
            for (int s = 0; s < nroot; s++)
                sa_sum += (double)e_roots[s];
            e_sa_act = (double)(sa_sum / (double)nroot);
        }
        e_cas = e_core + (double)e_act;
        e_obj = e_core + (double)e_sa_act;
        const int flat_e = (fabs(e_obj - e_obj_best) < 2e-6);
        /* a rise within the rounding of the float32 active energy is not an overshoot */
        const double noise = fmax((double)_CAS_ETOL, 4.0 * DBL_EPSILON * fabs((double)e_sa_act));
        if (e_obj <= e_obj_best + noise) {
            const int improved = (e_obj < e_obj_best - 1e-6);
            if (e_obj < e_obj_best) {
                e_obj_best = e_obj;
                e_best = e_cas;
                memcpy(C_best, C, (size_t)(n * nmo) * sizeof(double));
            }
            if (it > 0 && !just_backtracked && (improved || step_scale < 1.0) && step_scale < 2.0)
                step_scale *= 1.15;
            just_backtracked = 0;
        } else {
            step_scale *= 0.5;
            l_cnt = 0;
            l_have_prev = 0;
            just_backtracked = 1;
            memcpy(C, C_best, (size_t)(n * nmo) * sizeof(double));
            if (step_scale < 1e-3) {
                /* energy-stationary at the best orbitals: no smaller step improves */
                e_cas = e_best;
                conv = 1;
                break;
            }
            continue;
        }
        if (mrci || max_macro == 1)
            break;

        /* 4. 1-RDM, 2-RDM, and orbital gradient via generalized Fock matrix: single-state RDMs for
         * nroot == 1 (legacy), equal-weight SA-RDMs over the lowest k roots otherwise. */
        if (nroot == 1)
            compute_rdm(ndet, da, db, ncas, c_ci, rdm1, rdm2);
        else
            sa_average_rdm(ndet, da, db, ncas, nroot, c_roots, rdm1, rdm2, r1t, r2t);
        /* Build active density D_act in AO basis and J[D_act], K[D_act] */
        memset(D_d, 0, (size_t)nn * sizeof(double));
        memset(fgen, 0, (size_t)mm * sizeof(double));
        if (ncore > 0) {
            for (int64_t mu = 0; mu < n; mu++)
                for (int t = 0; t < ncas; t++)
                    ca_m[mu * ncas + t] = C[mu * nmo + ncore + t];
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, ncas, ncas, 1.0, ca_m, ncas, rdm1, ncas, 0.0, ct_m, ncas);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, ncas, 1.0, ct_m, ncas, ca_m, ncas, 0.0, d_cas_ao_m, n);
            for (int64_t i = 0; i < nn; i++)
                D_d[i] = (double)d_cas_ao_m[i];
            gdft_df_coul(bl, w->dfb, &w->df.mf, n, w->df.pack, D_d, 1, NULL, jk_d, cas_nt);
            memcpy(no_vec_m, rdm1, (size_t)nc2 * sizeof(double));
            gdft_eigh(bl, ncas, no_vec_m, no_occ_m);
            for (int t = 0; t < ncas; t++) {
                const double wt = no_occ_m[t] > 0.0 ? sqrt(no_occ_m[t]) : 0.0;
                for (int64_t mu = 0; mu < n; mu++) {
                    double s = 0.0;
                    for (int u = 0; u < ncas; u++)
                        s += ca_m[mu * ncas + u] * no_vec_m[t * ncas + u];
                    occ_a_m[mu * ncas + t] = wt * s;
                }
            }
            gdft_df_ex_f(bl, nfit, n, ncas, w->dfb, occ_a_m, 32, cas_nt, jk_d + nn);
            for (int64_t i = 0; i < nn; i++)
                D_ao[i] = (double)(jk_d[i] - 0.5 * jk_d[nn + i]);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, D_ao, n, C, nmo, 0.0, tmp_mo, nmo);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, C, nmo, tmp_mo, nmo, 0.0, fact_m, nmo);
            /* Core rows: 2 * (fcore + fact_m) */
            for (int i = 0; i < ncore; i++)
                for (int64_t q = 0; q < nmo; q++)
                    fgen[i * nmo + q] = 2.0 * (fcore[i * nmo + q] + fact_m[i * nmo + q]);
        }
        /* Active rows: precompute G^P_{tu} = sum_{vw} rdm2_{tuvw} * B^P_{vw} */
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nc2, nc2, 1.0, b_cas_m, nc2, rdm2, nc2, 0.0, g_cas_m, nc2);
        for (int64_t q = 0; q < nmo; q++)
            for (int64_t P = 0; P < nfit; P++)
                for (int u = 0; u < ncas; u++)
                    b_q_act[(q * nfit + P) * ncas + u] = bpq[(P * nmo + q) * nmo + ncore + u];
        for (int t = 0; t < ncas; t++) {
            for (int64_t q = 0; q < nmo; q++) {
                double s = 0.0;
                for (int u = 0; u < ncas; u++)
                    s += rdm1[t * ncas + u] * fcore[(ncore + u) * nmo + q];
                const double *bq = b_q_act + q * nfit * ncas;
                for (int64_t P = 0; P < nfit; P++) {
                    const double *gp = g_cas_m + P * nc2 + t * ncas;
                    const double *bqp = bq + P * ncas;
                    for (int u = 0; u < ncas; u++)
                        s += gp[u] * bqp[u];
                }
                fgen[(ncore + t) * nmo + q] = s;
            }
        }

        /* Orbital gradient g_pq = 2 * (fgen[p,q] - fgen[q,p]) */
        memset(kmat, 0, (size_t)mm * sizeof(double));
        memset(gvec, 0, (size_t)mm * sizeof(double));
        memset(hdiag, 0, (size_t)mm * sizeof(double));
        /* CASSCF Convergence override; non-positive keeps _CAS_GTOL */
        const double gtol = job->cas_conv > 0 ? job->cas_conv : _CAS_GTOL;
        double gmax = 0.0;
        for (int64_t p = 0; p < ncore + ncas; p++) {
            const int64_t q0 = p < ncore ? ncore : ncore + ncas;
            for (int64_t q = q0; q < nmo; q++) {
                const double g = 2.0 * (fgen[p * nmo + q] - fgen[q * nmo + p]);
                const double ag = fabs(g);
                /* NaN-aware maximum like the CC residual: a NaN gradient must poison gmax, not compare-false
                 * through a 0.0 maximum into false convergence below. */
                if (!(ag <= gmax))
                    gmax = ag;
                /* diagonal-Hessian preconditioner of this macro iteration; the magnitude with a floor keeps it positive
                 * definite across the negative curvature of a saddle */
                const double denom = fmax(fabs(rot_curv(fcore, fact_m, fgen, rdm1, nmo, ncore, ncas, p, q)), _CAS_DFLOOR);
                gvec[p * nmo + q] = g;
                hdiag[p * nmo + q] = 1.0 / denom;
            }
        }
        if (flat_e && gmax < 5.0 * gtol)
            flat_cnt++;
        else
            flat_cnt = 0;
        if (gmax < gtol || flat_cnt >= 8) {
            if (e_obj_best < e_obj)
                e_cas = e_best;
            conv = 1;
            break;
        }
        if (l_have_prev) {
            double sy = 0.0, ss = 0.0, yy = 0.0;
            for (int64_t idx = 0; idx < mm; idx++) {
                if (hdiag[idx] > 0.0) {
                    const double s = (double)kprev[idx], y = (double)(gvec[idx] - gprev[idx]);
                    sy += s * y;
                    ss += s * s;
                    yy += y * y;
                }
            }
            if (sy > 1e-6 && sy * sy > 1e-4 * ss * yy) {
                if (l_cnt == CAS_LBFGS) {
                    for (int s = 0; s < CAS_LBFGS - 1; s++) {
                        memcpy(l_s + (size_t)s * (size_t)mm, l_s + (size_t)(s + 1) * (size_t)mm, (size_t)mm * sizeof(double));
                        memcpy(l_y + (size_t)s * (size_t)mm, l_y + (size_t)(s + 1) * (size_t)mm, (size_t)mm * sizeof(double));
                        l_rho[s] = l_rho[s + 1];
                    }
                    l_cnt--;
                }
                double *sn = l_s + (size_t)l_cnt * (size_t)mm;
                double *yn = l_y + (size_t)l_cnt * (size_t)mm;
                for (int64_t idx = 0; idx < mm; idx++) {
                    sn[idx] = kprev[idx];
                    yn[idx] = gvec[idx] - gprev[idx];
                }
                l_rho[l_cnt] = (double)(1.0 / sy);
                l_cnt++;
            }
        }
        memcpy(qvec, gvec, (size_t)mm * sizeof(double));
        double l_alpha[CAS_LBFGS] = { 0 };
        for (int s = l_cnt - 1; s >= 0; s--) {
            double dot = 0.0;
            const double *sk = l_s + (size_t)s * (size_t)mm;
            const double *yk = l_y + (size_t)s * (size_t)mm;
            CAS_VEC_REDUCE
            for (int64_t idx = 0; idx < mm; idx++)
                dot += (double)sk[idx] * (double)qvec[idx];
            l_alpha[s] = l_rho[s] * (double)dot;
            for (int64_t idx = 0; idx < mm; idx++)
                qvec[idx] -= l_alpha[s] * yk[idx];
        }
        for (int64_t idx = 0; idx < mm; idx++)
            qvec[idx] *= hdiag[idx];
        for (int s = 0; s < l_cnt; s++) {
            double dot = 0.0;
            const double *sk = l_s + (size_t)s * (size_t)mm;
            const double *yk = l_y + (size_t)s * (size_t)mm;
            CAS_VEC_REDUCE
            for (int64_t idx = 0; idx < mm; idx++)
                dot += (double)yk[idx] * (double)qvec[idx];
            const double beta = l_rho[s] * (double)dot;
            for (int64_t idx = 0; idx < mm; idx++)
                qvec[idx] += (l_alpha[s] - beta) * sk[idx];
        }
        double dir_g = 0.0, qn2 = 0.0, gn2 = 0.0;
        CAS_VEC_REDUCE
        for (int64_t idx = 0; idx < mm; idx++) {
            dir_g += (double)qvec[idx] * (double)gvec[idx];
            qn2 += (double)qvec[idx] * (double)qvec[idx];
            const double hg = (double)gvec[idx] * (double)hdiag[idx];
            gn2 += hg * hg;
        }
        if (!(dir_g > 0.0) || qn2 > 16.0 * gn2) {
            l_cnt = 0;
            for (int64_t idx = 0; idx < mm; idx++)
                qvec[idx] = gvec[idx] * hdiag[idx];
        }
        for (int64_t p = 0; p < ncore + ncas; p++) {
            const int64_t q0 = p < ncore ? ncore : ncore + ncas;
            for (int64_t q = q0; q < nmo; q++) {
                const double step = fmax(fmin(-step_scale * qvec[p * nmo + q], 0.35), -0.35);
                kprev[p * nmo + q] = step;
                kmat[p * nmo + q] = -step;
                kmat[q * nmo + p] = step;
            }
        }
        memcpy(gprev, gvec, (size_t)mm * sizeof(double));
        l_have_prev = 1;
        if (gdft_skew_exp(bl, nmo, kmat, rot))
            break;
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, nmo, 1.0, C, nmo, rot, nmo, 0.0, cnew, nmo);
        memcpy(C, cnew, (size_t)(n * nmo) * sizeof(double));
    }
    if (!mrci && !conv) {
        free(b_cas_m), free(g_cas_m), free(b_q_act), free(d_cas_ao_m), free(ca_m), free(ct_m),
            free(no_vec_m), free(no_occ_m), free(occ_a_m), free(fact_m);
        free(gvec), free(gprev), free(kprev), free(hdiag), free(qvec), free(l_s), free(l_y);
        free(e_roots), free(c_roots), free(r1t), free(r2t);
        free(C_best), free(H_ao), free(C), free(da), free(db), free(c_ci), free(bpq), free(eri_cas), free(fcore),
            free(h_cas), free(rdm1), free(rdm2), free(D_ao), free(F_ao), free(D_d), free(jk_d), free(occ_c),
            free(tmp_mo), free(fgen), free(kmat), free(rot), free(cnew);
        if (bl->set_threads && saved_bl_thr > 0)
            bl->set_threads(saved_bl_thr);
        return -1;
    }

    /* MRCI: CISD over the CASCI space (for small active+external spaces) */
    if (mrci && nmo > 0 && nmo <= CAS_MAXORB) {
        const int n_occ = m->nel[0];
        const size_t nmask = (size_t)1u << (unsigned)nmo;
        uint32_t *all_a = malloc(nmask * sizeof(uint32_t));
        uint32_t *all_b = malloc(nmask * sizeof(uint32_t));
        int na_all = gen_strings((int)nmo, n_occ, all_a, (int)nmask);
        int nb_all = gen_strings((int)nmo, n_occ, all_b, (int)nmask);
        const uint32_t core_mask = ncore > 0 ? ((1u << ncore) - 1u) : 0u;
        const uint32_t virt_mask = (~0u << (ncore + ncas)) & ((1u << nmo) - 1u);
        uint32_t *mr_a = malloc((size_t)CAS_MAXDET * sizeof(uint32_t));
        uint32_t *mr_b = malloc((size_t)CAS_MAXDET * sizeof(uint32_t));
        int nmr = 0;
        if (all_a && all_b && mr_a && mr_b) {
            for (int ia = 0; ia < na_all && nmr < CAS_MAXDET; ia++) {
                const int ha = popcnt32(core_mask & ~all_a[ia]), pa = popcnt32(virt_mask & all_a[ia]);
                if (ha > 2 || pa > 2)
                    continue;
                for (int ib = 0; ib < nb_all && nmr < CAS_MAXDET; ib++) {
                    const int hb = popcnt32(core_mask & ~all_b[ib]), pb = popcnt32(virt_mask & all_b[ib]);
                    if (ha + hb <= 2 && pa + pb <= 2)
                        mr_a[nmr] = all_a[ia], mr_b[nmr] = all_b[ib], nmr++;
                }
            }
            double *h_full = malloc((size_t)mm * sizeof(double)), *eri_full = malloc((size_t)(mm * mm) * sizeof(double));
            double *c_mr = malloc((size_t)nmr * sizeof(double));
            if (h_full && eri_full && c_mr) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, H_ao, n, C, nmo, 0.0, tmp_mo, nmo);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, C, nmo, tmp_mo, nmo, 0.0, h_full, nmo);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mm, mm, nfit, 1.0, bpq, mm, bpq, mm, 0.0, eri_full, mm);
                double e_el = 0.0;
                if (!solve_ci(bl, nmr, mr_a, mr_b, (int)nmo, h_full, eri_full, &e_el, c_mr)) {
                    e_cas = enuc + (double)e_el;
                    if (grad) {
                        const int64_t oo = m->nel[0], vv = nmo - oo;
                        double *r1f = malloc((size_t)mm * sizeof(double)), *r2f = malloc((size_t)(mm * mm) * sizeof(double));
                        double *poo = calloc((size_t)(oo * oo + 1), sizeof(double)), *pvv = calloc((size_t)(vv * vv + 1), sizeof(double));
                        double *pov = calloc((size_t)(oo * vv + 1), sizeof(double));
                        if (r1f && r2f && poo && pvv && pov) {
                            compute_rdm(nmr, mr_a, mr_b, (int)nmo, c_mr, r1f, r2f);
                            for (int64_t i = 0; i < oo; i++)
                                for (int64_t j = 0; j < oo; j++)
                                    poo[i * oo + j] = r1f[i * nmo + j] - (i == j ? 2.0 : 0.0);
                            for (int64_t a = 0; a < vv; a++)
                                for (int64_t b = 0; b < vv; b++)
                                    pvv[a * vv + b] = r1f[(oo + a) * nmo + oo + b];
                            for (int64_t i = 0; i < oo; i++)
                                for (int64_t a = 0; a < vv; a++)
                                    pov[i * vv + a] = r1f[i * nmo + oo + a];
                            for (int64_t p = 0; p < oo; p++)
                                for (int64_t q = 0; q < oo; q++)
                                    for (int64_t r = 0; r < nmo; r++)
                                        for (int64_t s = 0; s < nmo; s++) {
                                            if (r < oo && s < oo)
                                                r2f[((p * nmo + q) * nmo + r) * nmo + s] -= 4.0 * (p == q && r == s ? 1.0 : 0.0) - 2.0 * (p == s && q == r ? 1.0 : 0.0);
                                        }
                            gdft_posthf_grad_from_rdm(w, job, m, 0, oo, vv, poo, pvv, pov, r2f, grad);
                        }
                        free(r1f), free(r2f), free(poo), free(pvv), free(pov);
                    }
                }
            }
            free(h_full), free(eri_full), free(c_mr);
        }
        free(all_a), free(all_b), free(mr_a), free(mr_b);
    }

    if (grad && !mrci) {
        /* Evaluate RDMs and generalized Fock at converged C_best and compute analytic CASSCF gradient */
        memcpy(C, C_best, (size_t)(n * nmo) * sizeof(double));
        double *jk_g = calloc((size_t)(2 * nn), sizeof(double));
        double *D_core = calloc((size_t)nn, sizeof(double)), *D_act = calloc((size_t)nn, sizeof(double));
        double *P_ao = calloc((size_t)nn, sizeof(double)), *W_mo = calloc((size_t)mm, sizeof(double));
        double *W_ao = calloc((size_t)nn, sizeof(double)), *part = calloc((size_t)(3 * m->natm), sizeof(double));
        double *wts_fit = gdft_big_alloc((size_t)(nfit * nn) * sizeof(double));
        double *m_fit = calloc((size_t)(nfit * nfit), sizeof(double));
        int gbad = !jk_g || !D_core || !D_act || !P_ao || !W_mo || !W_ao || !part || !wts_fit || !m_fit;
        if (!gbad) {
            if (ncore > 0) {
                for (int64_t mu = 0; mu < n; mu++)
                    for (int64_t i = 0; i < ncore; i++)
                        occ_c[mu * ncore + i] = C[mu * nmo + i];
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, ncore, 2.0, occ_c, ncore, occ_c, ncore, 0.0, D_core, n);
                for (int64_t i = 0; i < nn; i++)
                    D_d[i] = (double)D_core[i];
                gdft_df_coul(bl, w->dfb, &w->df.mf, n, w->df.pack, D_d, 1, NULL, jk_g, cas_nt);
                gdft_df_ex_f(bl, nfit, n, ncore, w->dfb, occ_c, 32, cas_nt, jk_g + nn);
                for (int64_t i = 0; i < nn; i++)
                    F_ao[i] = H_ao[i] + (double)(jk_g[i] - jk_g[nn + i]);
            } else {
                memcpy(F_ao, H_ao, (size_t)nn * sizeof(double));
            }
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, F_ao, n, C, nmo, 0.0, tmp_mo, nmo);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, C, nmo, tmp_mo, nmo, 0.0, fcore, nmo);
            gdft_df_bpq(bl, nfit, n, nmo, 0, nmo, w->dfb, C, bpq);
            double *b_cas = malloc((size_t)(nfit * nc2) * sizeof(double));
            if (!b_cas)
                gbad = 1;
            else {
                for (int64_t P = 0; P < nfit; P++)
                    for (int t = 0; t < ncas; t++)
                        for (int u = 0; u < ncas; u++)
                            b_cas[(P * ncas + t) * ncas + u] = bpq[(P * nmo + ncore + t) * nmo + ncore + u];
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nc2, nc2, nfit, 1.0, b_cas, nc2, b_cas, nc2, 0.0, eri_cas, nc2);
                for (int t = 0; t < ncas; t++)
                    for (int u = 0; u < ncas; u++)
                        h_cas[t * ncas + u] = fcore[(ncore + t) * nmo + ncore + u];
                double e_act = 0.0;
                if (nroot == 1) {
                    gbad |= solve_ci(bl, ndet, da, db, ncas, h_cas, eri_cas, &e_act, c_ci);
                    if (!gbad)
                        compute_rdm(ndet, da, db, ncas, c_ci, rdm1, rdm2);
                } else {
                    gbad |= solve_ci_roots(bl, ndet, da, db, ncas, nroot, h_cas, eri_cas, e_roots, c_roots);
                    if (!gbad)
                        sa_average_rdm(ndet, da, db, ncas, nroot, c_roots, rdm1, rdm2, r1t, r2t);
                }
                if (!gbad) {
                    double *ca = malloc((size_t)(n * ncas) * sizeof(double)), *ct = malloc((size_t)(n * ncas) * sizeof(double));
                    double *no_vec = malloc((size_t)nc2 * sizeof(double)), *no_occ = malloc((size_t)ncas * sizeof(double));
                    double *occ_a = calloc((size_t)(n * ncas), sizeof(double)), *fact = malloc((size_t)mm * sizeof(double));
                    if (!ca || !ct || !no_vec || !no_occ || !occ_a || !fact)
                        gbad = 1;
                    else {
                        for (int64_t mu = 0; mu < n; mu++)
                            for (int t = 0; t < ncas; t++)
                                ca[mu * ncas + t] = C[mu * nmo + ncore + t];
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, ncas, ncas, 1.0, ca, ncas, rdm1, ncas, 0.0, ct, ncas);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, ncas, 1.0, ct, ncas, ca, ncas, 0.0, D_act, n);
                        for (int64_t i = 0; i < nn; i++) {
                            P_ao[i] = D_core[i] + D_act[i];
                            D_d[i] = (double)D_act[i];
                        }
                        gdft_df_coul(bl, w->dfb, &w->df.mf, n, w->df.pack, D_d, 1, NULL, jk_g, cas_nt);
                        memcpy(no_vec, rdm1, (size_t)nc2 * sizeof(double));
                        gdft_eigh(bl, ncas, no_vec, no_occ);
                        for (int t = 0; t < ncas; t++) {
                            const double wt = no_occ[t] > 0.0 ? sqrt(no_occ[t]) : 0.0;
                            for (int64_t mu = 0; mu < n; mu++) {
                                double s = 0.0;
                                for (int u = 0; u < ncas; u++)
                                    s += ca[mu * ncas + u] * no_vec[t * ncas + u];
                                occ_a[mu * ncas + t] = wt * s;
                            }
                        }
                        gdft_df_ex_f(bl, nfit, n, ncas, w->dfb, occ_a, 32, cas_nt, jk_g + nn);
                        for (int64_t i = 0; i < nn; i++)
                            D_ao[i] = (double)(jk_g[i] - 0.5 * jk_g[nn + i]);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, D_ao, n, C, nmo, 0.0, tmp_mo, nmo);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, C, nmo, tmp_mo, nmo, 0.0, fact, nmo);
                        memset(fgen, 0, (size_t)mm * sizeof(double));
                        for (int i = 0; i < ncore; i++)
                            for (int64_t q = 0; q < nmo; q++)
                                fgen[i * nmo + q] = 2.0 * (fcore[i * nmo + q] + fact[i * nmo + q]);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nc2, nc2, 1.0, b_cas, nc2, rdm2, nc2, 0.0, g_cas_m, nc2);
                        for (int64_t q = 0; q < nmo; q++)
                            for (int64_t P = 0; P < nfit; P++)
                                for (int u = 0; u < ncas; u++)
                                    b_q_act[(q * nfit + P) * ncas + u] = bpq[(P * nmo + q) * nmo + ncore + u];
                        for (int t = 0; t < ncas; t++)
                            for (int64_t q = 0; q < nmo; q++) {
                                double s = 0.0;
                                for (int u = 0; u < ncas; u++)
                                    s += rdm1[t * ncas + u] * fcore[(ncore + u) * nmo + q];
                                const double *bq = b_q_act + q * nfit * ncas;
                                for (int64_t P = 0; P < nfit; P++) {
                                    const double *gp = g_cas_m + P * nc2 + t * ncas;
                                    const double *bqp = bq + P * ncas;
                                    for (int u = 0; u < ncas; u++)
                                        s += gp[u] * bqp[u];
                                }
                                fgen[(ncore + t) * nmo + q] = s;
                            }
                        for (int64_t p = 0; p < nmo; p++)
                            for (int64_t q = 0; q < nmo; q++)
                                W_mo[p * nmo + q] = 0.5 * (fgen[p * nmo + q] + fgen[q * nmo + p]);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, nmo, 1.0, C, nmo, W_mo, nmo, 0.0, tmp_mo, nmo);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nmo, 1.0, tmp_mo, nmo, C, nmo, 0.0, W_ao, n);

                        memset(grad, 0, (size_t)(3 * m->natm) * sizeof(double));
                        for (int A = 0; A < m->natm; A++)
                            for (int B = A + 1; B < m->natm; B++) {
                                const double dx = m->xyz_d[3 * A + 0] - m->xyz_d[3 * B + 0];
                                const double dy = m->xyz_d[3 * A + 1] - m->xyz_d[3 * B + 1];
                                const double dz = m->xyz_d[3 * A + 2] - m->xyz_d[3 * B + 2];
                                const double r2 = dx * dx + dy * dy + dz * dz;
                                const double inv_r3 = m->zval[A] * m->zval[B] / (r2 * sqrt(r2));
                                grad[3 * A + 0] -= inv_r3 * dx, grad[3 * A + 1] -= inv_r3 * dy, grad[3 * A + 2] -= inv_r3 * dz;
                                grad[3 * B + 0] += inv_r3 * dx, grad[3 * B + 1] += inv_r3 * dy, grad[3 * B + 2] += inv_r3 * dz;
                            }
                        gbad |= gdft_grad_1e(job, m, P_ao, W_ao, cas_nt, part);
                        for (int i = 0; i < 3 * m->natm; i++)
                            grad[i] += (double)part[i];

                        /* 2e weights and metric */
                        double *g_cas = gdft_big_alloc((size_t)(nfit * nc2) * sizeof(double));
                        double *c_core = calloc((size_t)nfit, sizeof(double));
                        double *c_act = calloc((size_t)nfit, sizeof(double));
                        if (!g_cas || !c_core || !c_act)
                            gbad = 1;
                        else {
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, nc2, nc2, 1.0, b_cas, nc2, rdm2, nc2, 0.0, g_cas, nc2);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, nc2, 1.0, g_cas, nc2, b_cas, nc2, 0.0, m_fit, nfit);
                            if (ncore > 0) {
                                for (int64_t P = 0; P < nfit; P++) {
                                    double sc = 0.0, sa = 0.0;
                                    for (int64_t e = 0; e < nn; e++) {
                                        sc += w->dfb[P * nn + e] * D_core[e];
                                        sa += w->dfb[P * nn + e] * D_act[e];
                                    }
                                    c_core[P] = sc, c_act[P] = sa;
                                }
                                for (int64_t P = 0; P < nfit; P++)
                                    for (int64_t Q = 0; Q < nfit; Q++)
                                        m_fit[P * nfit + Q] += c_core[P] * (c_core[Q] + c_act[Q]) + c_act[P] * c_core[Q];
                            }
                            double *gn = malloc((size_t)(ncas * n) * sizeof(double)), *ao = malloc((size_t)nn * sizeof(double));
                            double *p_sum = malloc((size_t)nn * sizeof(double));
                            double *x_c = ncore > 0 ? malloc((size_t)(n * ncore) * sizeof(double)) : NULL;
                            double *y_c = ncore > 0 ? malloc((size_t)(n * ncore) * sizeof(double)) : NULL;
                            double *xk = ncore > 0 ? gdft_big_alloc((size_t)(nfit * n * ncore) * sizeof(double)) : NULL;
                            double *yk = ncore > 0 ? gdft_big_alloc((size_t)(nfit * n * ncore) * sizeof(double)) : NULL;
                            if (!gn || !ao || !p_sum || (ncore > 0 && (!x_c || !y_c || !xk || !yk)))
                                gbad = 1;
                            else {
                                for (int64_t e = 0; e < nn; e++)
                                    p_sum[e] = 0.5 * D_core[e] + D_act[e];
                                for (int64_t P = 0; P < nfit; P++) {
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ncas, n, ncas, 1.0, g_cas + P * nc2, ncas, ca, ncas, 0.0, gn, n);
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, ncas, 1.0, ca, ncas, gn, n, 0.0, ao, n);
                                    double *dst = wts_fit + P * nn;
                                    for (int64_t e = 0; e < nn; e++)
                                        dst[e] = ao[e] + c_core[P] * (D_core[e] + D_act[e]) + c_act[P] * D_core[e];
                                    if (ncore > 0) {
                                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, ncore, n, 1.0, w->dfb + P * nn, n, occ_c, ncore, 0.0, x_c, ncore);
                                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, ncore, n, 1.0, p_sum, n, x_c, ncore, 0.0, y_c, ncore);
                                        memcpy(xk + P * n * ncore, x_c, (size_t)(n * ncore) * sizeof(double));
                                        memcpy(yk + P * n * ncore, y_c, (size_t)(n * ncore) * sizeof(double));
                                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, ncore, 1.0, y_c, ncore, occ_c, ncore, 0.0, ao, n);
                                        for (int64_t a = 0; a < n; a++)
                                            for (int64_t b = 0; b < n; b++)
                                                dst[a * n + b] -= ao[a * n + b] + ao[b * n + a];
                                    }
                                }
                                if (ncore > 0)
                                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, n * ncore, -1.0, xk, n * ncore, yk, n * ncore, 1.0, m_fit, nfit);
                                gbad |= gdft_df_grad_2e_raw(w, job, m, wts_fit, m_fit, 1.0, grad);
                            }
                            free(gn), free(ao), free(p_sum), free(x_c), free(y_c), gdft_big_free(xk), gdft_big_free(yk);
                        }
                        gdft_big_free(g_cas), free(c_core), free(c_act);
                    }
                    free(ca), free(ct), free(no_vec), free(no_occ), free(occ_a), free(fact);
                }
            }
            free(b_cas);
        }
        free(jk_g), free(D_core), free(D_act), free(P_ao), free(W_mo), free(W_ao), free(part), gdft_big_free(wts_fit), free(m_fit);
        if (gbad) {
            free(b_cas_m), free(g_cas_m), free(b_q_act), free(d_cas_ao_m), free(ca_m), free(ct_m),
                free(no_vec_m), free(no_occ_m), free(occ_a_m), free(fact_m);
            free(gvec), free(gprev), free(kprev), free(hdiag), free(qvec), free(l_s), free(l_y);
            free(e_roots), free(c_roots), free(r1t), free(r2t);
            free(C_best), free(H_ao), free(C), free(da), free(db), free(c_ci), free(bpq), free(eri_cas), free(fcore),
                free(h_cas), free(rdm1), free(rdm2), free(D_ao), free(F_ao), free(D_d), free(jk_d), free(occ_c),
                free(tmp_mo), free(fgen), free(kmat), free(rot), free(cnew);
            if (bl->set_threads && saved_bl_thr > 0)
                bl->set_threads(saved_bl_thr);
            return -1;
        }
    }
    if (bl->set_threads && saved_bl_thr > 0)
        bl->set_threads(saved_bl_thr);
    *e_tot = e_cas;
    *e_corr = e_cas - w->eps[0] * 0.0; /* caller sets e_corr = e_cas - e_hf */
    free(b_cas_m), free(g_cas_m), free(b_q_act), free(d_cas_ao_m), free(ca_m), free(ct_m),
        free(no_vec_m), free(no_occ_m), free(occ_a_m), free(fact_m);
    free(gvec), free(gprev), free(kprev), free(hdiag), free(qvec), free(l_s), free(l_y);
    free(e_roots), free(c_roots), free(r1t), free(r2t);
    free(C_best), free(H_ao), free(C), free(da), free(db), free(c_ci), free(bpq), free(eri_cas), free(fcore), free(h_cas),
        free(rdm1), free(rdm2), free(D_ao), free(F_ao), free(D_d), free(jk_d), free(occ_c), free(tmp_mo),
        free(fgen), free(kmat), free(rot), free(cnew);
    return 0;
}
