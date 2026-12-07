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
#include "../priv.h"
#include <gdft/gdft_posthf.h>
#include "gdft/gdft_posthf.h"
#include <float.h>

#ifndef __has_feature
#define __has_feature(x) 0
#endif
#if defined(__clang__) && !defined(__SANITIZE_ADDRESS__) && !__has_feature(address_sanitizer)
#define CAS_VEC_REDUCE _Pragma("clang loop vectorize(enable)")
#else
#define CAS_VEC_REDUCE
#endif

enum { CAS_MAXORB = 14,
    CAS_MAXDET = 65536,
    CAS_MAXIT = 80,
    CAS_AH_MAXSUB = 24,
    CAS_AH_MAXIT = 20 };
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

/* Knowles-Handy single-excitation lookup entry: <dst | E_pq | src> = sign. */
typedef struct {
    int src;
    int dst;
    int8_t sign;
} kh_exc;

typedef struct {
    int norb;
    int nsa;
    int nsb;
    int ndet;
    int *la_off;
    int *lb_off;
    kh_exc *la;
    kh_exc *lb;
} kh_table;

static void kh_table_free(kh_table *t) {
    free(t->la_off), free(t->lb_off), free(t->la), free(t->lb);
    memset(t, 0, sizeof(*t));
}

static int kh_build_spin_links(int norb, int nstr, const uint32_t *strs, int **off_out, kh_exc **exc_out) {
    const int n2 = norb * norb;
    const int lim = 1 << norb;
    int *lut = malloc((size_t)lim * sizeof(int));
    int *off = calloc((size_t)(n2 + 1), sizeof(int));
    if (!lut || !off)
        return free(lut), free(off), -1;
    for (int i = 0; i < lim; i++)
        lut[i] = -1;
    for (int i = 0; i < nstr; i++)
        lut[strs[i]] = i;

    for (int i = 0; i < nstr; i++) {
        const uint32_t s = strs[i];
        for (int q = 0; q < norb; q++) {
            if (!((s >> q) & 1u))
                continue;
            const uint32_t s1 = s ^ (1u << q);
            for (int p = 0; p < norb; p++) {
                if ((s1 >> p) & 1u)
                    continue;
                off[p * norb + q + 1]++;
            }
        }
    }
    for (int pq = 0; pq < n2; pq++)
        off[pq + 1] += off[pq];
    kh_exc *exc = malloc((size_t)(off[n2] > 0 ? off[n2] : 1) * sizeof(kh_exc));
    int *cur = malloc((size_t)n2 * sizeof(int));
    if (!exc || !cur)
        return free(lut), free(off), free(exc), free(cur), -1;
    memcpy(cur, off, (size_t)n2 * sizeof(int));
    for (int i = 0; i < nstr; i++) {
        const uint32_t s = strs[i];
        for (int q = 0; q < norb; q++) {
            if (!((s >> q) & 1u))
                continue;
            const double ph_q = slater_phase(s, q);
            const uint32_t s1 = s ^ (1u << q);
            for (int p = 0; p < norb; p++) {
                if ((s1 >> p) & 1u)
                    continue;
                const uint32_t dst_bits = s1 | (1u << p);
                const int dst = lut[dst_bits];
                const double ph = ph_q * slater_phase(s1, p);
                const int pq = p * norb + q;
                const int pos = cur[pq]++;
                exc[pos].src = i;
                exc[pos].dst = dst;
                exc[pos].sign = ph > 0.0 ? 1 : -1;
            }
        }
    }
    free(lut), free(cur);
    *off_out = off;
    *exc_out = exc;
    return 0;
}

static int kh_table_init(kh_table *t, int norb, int nsa, const uint32_t *astr, int nsb, const uint32_t *bstr) {
    memset(t, 0, sizeof(*t));
    t->norb = norb;
    t->nsa = nsa;
    t->nsb = nsb;
    t->ndet = nsa * nsb;
    if (kh_build_spin_links(norb, nsa, astr, &t->la_off, &t->la)
        || kh_build_spin_links(norb, nsb, bstr, &t->lb_off, &t->lb)) {
        kh_table_free(t);
        return -1;
    }
    return 0;
}

/* Build Knowles-Handy resolution-of-identity buffer D(pq, J) = <J | E_pq | C>, shape (n2, ndet). */
static void kh_build_D(const kh_table *restrict t, const double *restrict c, double *restrict D) {
    const int n2 = t->norb * t->norb;
    const int nsa = t->nsa, nsb = t->nsb, ndet = t->ndet;
#pragma omp parallel for schedule(static) if (ndet > 256)
    for (int pq = 0; pq < n2; pq++) {
        double *restrict dpq = D + (size_t)pq * (size_t)ndet;
        memset(dpq, 0, (size_t)ndet * sizeof(double));
        const int a0 = t->la_off[pq], a1 = t->la_off[pq + 1];
        for (int e = a0; e < a1; e++) {
            const double s = (double)t->la[e].sign;
            const double *restrict src = c + (size_t)t->la[e].src * (size_t)nsb;
            double *restrict dst = dpq + (size_t)t->la[e].dst * (size_t)nsb;
            for (int jb = 0; jb < nsb; jb++)
                dst[jb] += s * src[jb];
        }
        const int b0 = t->lb_off[pq], b1 = t->lb_off[pq + 1];
        for (int e = b0; e < b1; e++) {
            const double s = (double)t->lb[e].sign;
            const int src_b = t->lb[e].src, dst_b = t->lb[e].dst;
            for (int ja = 0; ja < nsa; ja++)
                dpq[(size_t)ja * (size_t)nsb + (size_t)dst_b] += s * c[(size_t)ja * (size_t)nsb + (size_t)src_b];
        }
    }
}

/* Knowles-Handy string-driven sigma vector: sigma = H * c via BLAS-3 dgemm.
 * k1[n2] = h1[p,q] - 0.5 * sum_r (pr|rq), g2[n2*n2] = 0.5 * (pq|rs).
 * Caller supplies scratch D[n2*ndet] and F[n2*ndet]. */
static void kh_sigma(const gdft_blas *bl, const kh_table *restrict t, const double *restrict k1,
    const double *restrict g2, const double *restrict c, double *restrict sigma, double *restrict D,
    double *restrict F) {
    const int norb = t->norb, n2 = norb * norb;
    const int nsa = t->nsa, nsb = t->nsb, ndet = t->ndet;
    kh_build_D(t, c, D);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n2, ndet, n2, 1.0, g2, n2, D, ndet, 0.0, F, ndet);
    /* One-electron contribution: sigma[J] = sum_{pq} k1[pq] * D(pq, J) */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 1, ndet, n2, 1.0, k1, n2, D, ndet, 0.0, sigma, ndet);
    /* Two-electron scatter: sigma[I] += sum_{pq} <I | E_pq | J> F(pq, J) using <I | E_pq | J> = <J | E_qp | I>. */
    for (int p = 0; p < norb; p++) {
        for (int q = 0; q < norb; q++) {
            const int pq = p * norb + q, qp = q * norb + p;
            const double *restrict fpq = F + (size_t)pq * (size_t)ndet;
            const int a0 = t->la_off[qp], a1 = t->la_off[qp + 1];
            for (int e = a0; e < a1; e++) {
                const double s = (double)t->la[e].sign;
                double *restrict dst = sigma + (size_t)t->la[e].src * (size_t)nsb;
                const double *restrict src = fpq + (size_t)t->la[e].dst * (size_t)nsb;
                for (int jb = 0; jb < nsb; jb++)
                    dst[jb] += s * src[jb];
            }
            const int b0 = t->lb_off[qp], b1 = t->lb_off[qp + 1];
            for (int e = b0; e < b1; e++) {
                const double s = (double)t->lb[e].sign;
                const int dst_b = t->lb[e].src, src_b = t->lb[e].dst;
                for (int ja = 0; ja < nsa; ja++)
                    sigma[(size_t)ja * (size_t)nsb + (size_t)dst_b] += s * fpq[(size_t)ja * (size_t)nsb + (size_t)src_b];
            }
        }
    }
}

/* Knowles-Handy BLAS-3 active-space 1-RDM and 2-RDM from CI vector c. */
static void kh_compute_rdm(const gdft_blas *bl, const kh_table *restrict t, const double *restrict c,
    double *restrict rdm1, double *restrict rdm2) {
    const int norb = t->norb, n2 = norb * norb, ndet = t->ndet;
    const gdft_mark mark = gdft_arena_mark();
    double *D = gdft_take((size_t)n2 * (size_t)ndet * sizeof(double));
    double *raw2 = gdft_take((size_t)n2 * (size_t)n2 * sizeof(double));
    if (!D || !raw2) {
        gdft_arena_free(mark);
        return;
    }
    kh_build_D(t, c, D);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n2, 1, ndet, 1.0, D, ndet, c, 1, 0.0, rdm1, 1);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n2, n2, ndet, 1.0, D, ndet, D, ndet, 0.0, raw2, n2);
    for (int p = 0; p < norb; p++)
        for (int q = 0; q < norb; q++) {
            const int pq = p * norb + q, qp = q * norb + p;
            for (int r = 0; r < norb; r++)
                for (int s = 0; s < norb; s++) {
                    const int rs = r * norb + s;
                    double v = raw2[(size_t)qp * (size_t)n2 + (size_t)rs];
                    if (q == r)
                        v -= rdm1[p * norb + s];
                    rdm2[(size_t)pq * (size_t)n2 + (size_t)rs] = v;
                }
        }
    gdft_arena_free(mark);
}

/* String-driven Knowles-Handy Davidson solver for lowest-k roots of the CASCI Hamiltonian. */
static int kh_solve_ci_roots(const gdft_blas *bl, const kh_table *t, const uint32_t *da, const uint32_t *db,
    int k, const double *h1, const double *eri, double *e_out, double *c_out) {
    const int norb = t->norb, n2 = norb * norb, ndet = t->ndet;
    if (k <= 0 || k > ndet)
        return -1;
    if (ndet == 1) {
        e_out[0] = det_h_elem(da[0], db[0], da[0], db[0], norb, h1, eri);
        c_out[0] = 1.0;
        return 0;
    }
    const gdft_mark smark = gdft_arena_mark();
    double *k1 = gdft_take((size_t)n2 * sizeof(double));
    double *g2 = gdft_take((size_t)n2 * (size_t)n2 * sizeof(double));
    double *D = gdft_take((size_t)n2 * (size_t)ndet * sizeof(double));
    double *F = gdft_take((size_t)n2 * (size_t)ndet * sizeof(double));
    double *diag = gdft_take((size_t)ndet * sizeof(double));
    if (!k1 || !g2 || !D || !F || !diag)
        return gdft_arena_free(smark), -1;

    for (int p = 0; p < norb; p++)
        for (int q = 0; q < norb; q++) {
            double s = h1[p * norb + q];
            for (int r = 0; r < norb; r++)
                s -= 0.5 * eri[((size_t)p * (size_t)norb + (size_t)r) * (size_t)n2 + (size_t)r * (size_t)norb + (size_t)q];
            k1[p * norb + q] = s;
        }
    for (int i = 0; i < n2 * n2; i++)
        g2[i] = 0.5 * eri[i];

    for (int i = 0; i < ndet; i++)
        diag[i] = det_h_elem(da[i], db[i], da[i], db[i], norb, h1, eri);

    /* Exact dense diagonalization for tiny active spaces (ndet <= 64) where O(ndet^3) is negligible. */
    if (ndet <= 64) {
        double *hmat = gdft_take((size_t)ndet * (size_t)ndet * sizeof(double));
        double *eval = gdft_take((size_t)ndet * sizeof(double));
        double *evec = gdft_take((size_t)ndet * sizeof(double));
        if (!hmat || !eval || !evec)
            return gdft_arena_free(smark), -1;
        for (int i = 0; i < ndet; i++) {
            memset(evec, 0, (size_t)ndet * sizeof(double));
            evec[i] = 1.0;
            kh_sigma(bl, t, k1, g2, evec, hmat + (size_t)i * (size_t)ndet, D, F);
        }
        for (int i = 0; i < ndet; i++)
            for (int j = i + 1; j < ndet; j++) {
                const double avg = 0.5 * (hmat[i * ndet + j] + hmat[j * ndet + i]);
                hmat[i * ndet + j] = hmat[j * ndet + i] = avg;
            }
        const int bad = gdft_eigh(bl, ndet, hmat, eval);
        if (!bad) {
            for (int s = 0; s < k; s++) {
                e_out[s] = eval[s];
                memcpy(c_out + (size_t)s * (size_t)ndet, hmat + (size_t)s * (size_t)ndet, (size_t)ndet * sizeof(double));
            }
        }
        gdft_arena_free(smark);
        return bad ? -1 : 0;
    }

    int init_sub = k < 4 ? 4 : k + 2;
    if (init_sub > ndet)
        init_sub = ndet;
    int max_sub = 4 * k + 24;
    if (max_sub < 32)
        max_sub = 32;
    if (max_sub > ndet)
        max_sub = ndet;
    int keep_sub = 2 * k + 4;
    if (keep_sub >= max_sub)
        keep_sub = k;

    double *V = gdft_take((size_t)max_sub * (size_t)ndet * sizeof(double));
    double *W = gdft_take((size_t)max_sub * (size_t)ndet * sizeof(double));
    double *X = gdft_take((size_t)k * (size_t)ndet * sizeof(double));
    double *HX = gdft_take((size_t)k * (size_t)ndet * sizeof(double));
    double *cand = gdft_take((size_t)k * (size_t)ndet * sizeof(double));
    double *tmp = gdft_take((size_t)keep_sub * (size_t)ndet * sizeof(double));
    double *hsub = gdft_take((size_t)max_sub * (size_t)max_sub * sizeof(double));
    double *eval = gdft_take((size_t)max_sub * sizeof(double));
    int *pick = gdft_take((size_t)init_sub * sizeof(int));
    if (!V || !W || !X || !HX || !cand || !tmp || !hsub || !eval || !pick)
        return gdft_arena_free(smark), -1;

    for (int s = 0; s < init_sub; s++) {
        int best = -1;
        for (int i = 0; i < ndet; i++) {
            int used = 0;
            for (int u = 0; u < s; u++)
                if (pick[u] == i) {
                    used = 1;
                    break;
                }
            if (!used && (best < 0 || diag[i] < diag[best]))
                best = i;
        }
        pick[s] = best;
        double *vs = V + (size_t)s * (size_t)ndet;
        memset(vs, 0, (size_t)ndet * sizeof(double));
        vs[best] = 1.0;
    }

    int m = init_sub, n_new = init_sub, ok = 0;
    const double rtol = 1e-8, precond_flr = 1e-2, orth_tol = 1e-10;
    const int max_iter = 100;
    for (int it = 0; it < max_iter; it++) {
        const int b0 = m - n_new;
        for (int b = b0; b < m; b++)
            kh_sigma(bl, t, k1, g2, V + (size_t)b * (size_t)ndet, W + (size_t)b * (size_t)ndet, D, F);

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
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, k, ndet, m, 1.0, hsub, m, V, ndet, 0.0, X, ndet);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, k, ndet, m, 1.0, hsub, m, W, ndet, 0.0, HX, ndet);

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
        if (m + n_cand > max_sub) {
            const int keep = keep_sub < m ? keep_sub : m;
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, keep, ndet, m, 1.0, hsub, m, V, ndet, 0.0, tmp, ndet);
            memcpy(V, tmp, (size_t)keep * (size_t)ndet * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, keep, ndet, m, 1.0, hsub, m, W, ndet, 0.0, tmp, ndet);
            memcpy(W, tmp, (size_t)keep * (size_t)ndet * sizeof(double));
            m = keep;
        }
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
            ok = (max_res < 1e-3);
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

static void kh_sa_average_rdm(const gdft_blas *bl, const kh_table *t, int k, const double *restrict c_all,
    double *restrict rdm1, double *restrict rdm2, double *restrict r1t, double *restrict r2t) {
    const int n2 = t->norb * t->norb, n4 = n2 * n2, ndet = t->ndet;
    memset(rdm1, 0, (size_t)n2 * sizeof(double));
    memset(rdm2, 0, (size_t)n4 * sizeof(double));
    const double inv_k = 1.0 / (double)k;
    for (int s = 0; s < k; s++) {
        kh_compute_rdm(bl, t, c_all + (size_t)s * (size_t)ndet, r1t, r2t);
        for (int i = 0; i < n2; i++)
            rdm1[i] += inv_k * r1t[i];
        for (int i = 0; i < n4; i++)
            rdm2[i] += inv_k * r2t[i];
    }
}

/* Exact MO-basis orbital Hessian-vector product H_orb * kappa using 3-index DF integrals bpq.
 * kappa_full is skew-symmetric (nmo, nmo) with non-redundant rotations (core-act, core-virt, act-virt).
 * Outputs H_orb * kappa in the packed non-redundant vector hv[nrot]. */
static int cas_orb_hvec(const gdft_blas *bl, int64_t nmo, int ncore, int ncas, int64_t nfit,
    const double *restrict bpq, const double *restrict fcore, const double *restrict fact,
    const double *restrict fgen, const double *restrict rdm1, const double *restrict rdm2,
    const double *restrict g_cas, int nrot, const int *restrict rot_p, const int *restrict rot_q,
    const double *restrict x, double *restrict hv) {
    const gdft_mark mark = gdft_arena_mark();
    const int64_t mm = nmo * nmo, nc2 = (int64_t)ncas * ncas;
    double *K = gdft_take((size_t)mm * sizeof(double));
    double *dfcore = gdft_take((size_t)mm * sizeof(double));
    double *dfact = gdft_take((size_t)mm * sizeof(double));
    double *dfgen = gdft_take((size_t)mm * sizeof(double));
    double *db_act = gdft_take((size_t)(nfit * ncas * nmo) * sizeof(double));
    double *db_cas = gdft_take((size_t)(nfit * nc2) * sizeof(double));
    double *dg_cas = gdft_take((size_t)(nfit * nc2) * sizeof(double));
    double *t1 = gdft_take((size_t)mm * sizeof(double));
    double *wcore = gdft_take((size_t)(nmo * (ncore > 0 ? ncore : 1)) * sizeof(double));
    double *wact = gdft_take((size_t)(nmo * ncas) * sizeof(double));
    double *vact = gdft_take((size_t)(nmo * ncas) * sizeof(double));
    if (!K || !dfcore || !dfact || !dfgen || !db_act || !db_cas || !dg_cas || !t1 || !wcore || !wact || !vact) {
        gdft_arena_free(mark);
        return -1;
    }

    memset(K, 0, (size_t)mm * sizeof(double));
    for (int r = 0; r < nrot; r++) {
        const int p = rot_p[r], q = rot_q[r];
        K[(int64_t)p * nmo + q] = x[r];
        K[(int64_t)q * nmo + p] = -x[r];
    }

    /* 1. [fcore, K] = fcore * K - K * fcore = fcore * K + (fcore * K)^T (since fcore sym, K skew) */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nmo, nmo, 1.0, fcore, nmo, K, nmo, 0.0, t1, nmo);
    for (int64_t p = 0; p < nmo; p++)
        for (int64_t q = 0; q < nmo; q++)
            dfcore[p * nmo + q] = t1[p * nmo + q] + t1[q * nmo + p];

    if (ncore > 0) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nmo, nmo, 1.0, fact, nmo, K, nmo, 0.0, t1, nmo);
        for (int64_t p = 0; p < nmo; p++)
            for (int64_t q = 0; q < nmo; q++)
                dfact[p * nmo + q] = t1[p * nmo + q] + t1[q * nmo + p];
    } else {
        memset(dfact, 0, (size_t)mm * sizeof(double));
    }

    /* 2. Two-electron response of fcore (core-density response) and fact (active-density response),
     * plus dB^P_{uq} for u in active, q in all MOs, and dB^P_{vw} for v, w in active. */
    for (int64_t P = 0; P < nfit; P++) {
        const double *BP = bpq + P * mm;
        if (ncore > 0) {
            /* wcore(p, i) = sum_r B^P(p, r) * K(r, i) for i < ncore */
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, ncore, nmo, 1.0, BP, nmo, K, nmo, 0.0, wcore, ncore);
            double jc = 0.0;
            for (int i = 0; i < ncore; i++)
                jc += wcore[(int64_t)i * ncore + i];
            const double j4 = 4.0 * jc;
            for (int64_t idx = 0; idx < mm; idx++)
                dfcore[idx] += j4 * BP[idx];
            /* Exchange: -sum_i (BP(p, i) * wcore(q, i) + BP(q, i) * wcore(p, i)) */
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nmo, nmo, ncore, -1.0, BP, nmo, wcore, ncore, 1.0, dfcore, nmo);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nmo, nmo, ncore, -1.0, wcore, ncore, BP, nmo, 1.0, dfcore, nmo);
        }

        /* wact(p, t) = sum_r B^P(p, r) * K(r, ncore + t) for t < ncas */
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, ncas, nmo, 1.0, BP, nmo, K + ncore, nmo, 0.0, wact, ncas);
        if (ncore > 0) {
            /* vact(p, u) = sum_t wact(p, t) * rdm1(t, u) */
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, ncas, ncas, 1.0, wact, ncas, rdm1, ncas, 0.0, vact, ncas);
            double ja = 0.0;
            for (int u = 0; u < ncas; u++)
                ja += vact[(int64_t)(ncore + u) * ncas + u];
            const double j2 = 2.0 * ja;
            for (int64_t idx = 0; idx < mm; idx++)
                dfact[idx] += j2 * BP[idx];
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nmo, nmo, ncas, -0.5, BP + ncore, nmo, vact, ncas, 1.0, dfact, nmo);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nmo, nmo, ncas, -0.5, vact, ncas, BP + ncore, nmo, 1.0, dfact, nmo);
        }

        /* dB^P(ncore + u, q) = sum_r (BP(ncore + u, r) K(r, q) - K(ncore + u, r) BP(r, q))
         * = sum_r BP(ncore + u, r) K(r, q) + wact(q, u) */
        double *dbp = db_act + P * (int64_t)ncas * nmo;
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ncas, nmo, nmo, 1.0, BP + (int64_t)ncore * nmo, nmo, K, nmo, 0.0, dbp, nmo);
        for (int u = 0; u < ncas; u++)
            for (int64_t q = 0; q < nmo; q++)
                dbp[(int64_t)u * nmo + q] += wact[q * ncas + u];

        double *dbc = db_cas + P * nc2;
        for (int v = 0; v < ncas; v++)
            for (int w = 0; w < ncas; w++)
                dbc[(int64_t)v * ncas + w] = dbp[(int64_t)v * nmo + ncore + w];
    }

    /* 3. Assemble dfgen */
    memset(dfgen, 0, (size_t)mm * sizeof(double));
    for (int i = 0; i < ncore; i++)
        for (int64_t q = 0; q < nmo; q++)
            dfgen[(int64_t)i * nmo + q] = 2.0 * (dfcore[(int64_t)i * nmo + q] + dfact[(int64_t)i * nmo + q]);

    /* dG^P(t, u) = sum_{v, w} rdm2(t, u, v, w) * dB^P(v, w) */
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nc2, nc2, 1.0, db_cas, nc2, rdm2, nc2, 0.0, dg_cas, nc2);

    /* Active rows of dfgen */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ncas, nmo, ncas, 1.0, rdm1, ncas, dfcore + (int64_t)ncore * nmo, nmo,
        0.0, dfgen + (int64_t)ncore * nmo, nmo);
    for (int64_t P = 0; P < nfit; P++) {
        const double *gp = g_cas + P * nc2;
        const double *dgp = dg_cas + P * nc2;
        const double *dbp = db_act + P * (int64_t)ncas * nmo;
        const double *bpa = bpq + P * mm + (int64_t)ncore * nmo;
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ncas, nmo, ncas, 1.0, gp, ncas, dbp, nmo, 1.0,
            dfgen + (int64_t)ncore * nmo, nmo);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ncas, nmo, ncas, 1.0, dgp, ncas, bpa, nmo, 1.0,
            dfgen + (int64_t)ncore * nmo, nmo);
    }

    /* 4. Symmetric Hessian action: H_orb * kappa = -2*(dfgen - dfgen^T) - 0.5*[g_skew, K]
     * (Wait: for E(C*exp(K)) = E0 - g^T K + 0.5 K^T H K, g_skew[p,q] = 2*(fgen[p,q] - fgen[q,p])). */
    for (int r = 0; r < nrot; r++) {
        const int p = rot_p[r], q = rot_q[r];
        double val = -2.0 * (dfgen[(int64_t)p * nmo + q] - dfgen[(int64_t)q * nmo + p]);
        /* Symmetrizing BCH term: +0.5 * sum_s ((fgen[p,s]-fgen[s,p])*K[s,q] - K[p,s]*(fgen[s,q]-fgen[q,s])) * 2 */
        double bch = 0.0;
        for (int64_t s = 0; s < nmo; s++) {
            const double gps = fgen[(int64_t)p * nmo + s] - fgen[s * nmo + p];
            const double gsq = fgen[s * nmo + q] - fgen[(int64_t)q * nmo + s];
            bch += gps * K[s * nmo + q] - K[(int64_t)p * nmo + s] * gsq;
        }
        hv[r] = val + bch;
    }

    gdft_arena_free(mark);
    return 0;
}

/* Second-order Augmented Hessian orbital step via matrix-free preconditioned Davidson microiterations.
 * Solves [0, alpha*g^T; alpha*g, H_orb] [1; kappa] = mu [1; kappa] with trust-radius scaling so
 * ||kappa||_2 <= h_trust. Returns 0 on success, writing packed step kappa_out[nrot] and predicted dE. */
static int cas_ah_step(const gdft_blas *bl, int64_t nmo, int ncore, int ncas, int64_t nfit,
    const double *restrict bpq, const double *restrict fcore, const double *restrict fact,
    const double *restrict fgen, const double *restrict rdm1, const double *restrict rdm2,
    const double *restrict g_cas, int nrot, const int *restrict rot_p, const int *restrict rot_q,
    const double *restrict g_pack, const double *restrict hdiag_pack, double h_trust,
    double *restrict kappa_out, double *de_pred_out) {
    if (nrot <= 0) {
        *de_pred_out = 0.0;
        return 0;
    }
    const gdft_mark mark = gdft_arena_mark();
    const int max_sub = nrot + 1 < CAS_AH_MAXSUB ? nrot + 1 : CAS_AH_MAXSUB;
    double *V = gdft_take((size_t)max_sub * (size_t)nrot * sizeof(double));
    double *HV = gdft_take((size_t)max_sub * (size_t)nrot * sizeof(double));
    double *hsub = gdft_take((size_t)(max_sub + 1) * (size_t)(max_sub + 1) * sizeof(double));
    double *eval = gdft_take((size_t)(max_sub + 1) * sizeof(double));
    double *v_g = gdft_take((size_t)max_sub * sizeof(double));
    double *kvec = gdft_take((size_t)nrot * sizeof(double));
    double *hkvec = gdft_take((size_t)nrot * sizeof(double));
    double *res = gdft_take((size_t)nrot * sizeof(double));
    if (!V || !HV || !hsub || !eval || !v_g || !kvec || !hkvec || !res)
        return gdft_arena_free(mark), -1;

    /* Initial Krylov vector: diagonally preconditioned gradient */
    double nrm = 0.0;
    for (int r = 0; r < nrot; r++) {
        V[r] = g_pack[r] / hdiag_pack[r];
        nrm += V[r] * V[r];
    }
    nrm = sqrt(nrm);
    if (nrm < 1e-15) {
        memset(kappa_out, 0, (size_t)nrot * sizeof(double));
        *de_pred_out = 0.0;
        gdft_arena_free(mark);
        return 0;
    }
    for (int r = 0; r < nrot; r++)
        V[r] /= nrm;

    double gnorm = 0.0;
    for (int r = 0; r < nrot; r++)
        gnorm += g_pack[r] * g_pack[r];
    gnorm = sqrt(gnorm);
    const double rtol = fmax(1e-7, 1e-3 * gnorm);

    int m = 1;
    double mu_best = 0.0;
    double alpha = 1.0;

    for (int it = 0; it < CAS_AH_MAXIT; it++) {
        /* Compute H_orb * V[m-1] */
        if (cas_orb_hvec(bl, nmo, ncore, ncas, nfit, bpq, fcore, fact, fgen, rdm1, rdm2, g_cas, nrot,
                rot_p, rot_q, V + (size_t)(m - 1) * (size_t)nrot, HV + (size_t)(m - 1) * (size_t)nrot)) {
            gdft_arena_free(mark);
            return -1;
        }
        double vg = 0.0;
        for (int r = 0; r < nrot; r++)
            vg += V[(size_t)(m - 1) * (size_t)nrot + r] * g_pack[r];
        v_g[m - 1] = vg;

        /* Solve reduced (m+1) x (m+1) Augmented Hessian with trust-radius scaling alpha */
        const int dim = m + 1;
        alpha = 1.0;
        double knorm = 0.0;
        for (int tr = 0; tr < 12; tr++) {
            memset(hsub, 0, (size_t)dim * (size_t)dim * sizeof(double));
            /* Note: E(K) = E0 - g^T K + 0.5 K^T H K, so gradient w.r.t. K is -g. */
            for (int a = 0; a < m; a++) {
                hsub[0 * dim + (a + 1)] = -alpha * v_g[a];
                hsub[(a + 1) * dim + 0] = -alpha * v_g[a];
            }
            for (int a = 0; a < m; a++) {
                for (int b = a; b < m; b++) {
                    double dot = 0.0;
                    const double *va = V + (size_t)a * (size_t)nrot;
                    const double *hvb = HV + (size_t)b * (size_t)nrot;
                    for (int r = 0; r < nrot; r++)
                        dot += va[r] * hvb[r];
                    hsub[(a + 1) * dim + (b + 1)] = dot;
                    hsub[(b + 1) * dim + (a + 1)] = dot;
                }
            }
            if (gdft_eigh(bl, dim, hsub, eval)) {
                gdft_arena_free(mark);
                return -1;
            }
            /* Lowest eigenpair: row 0 of hsub */
            const double c0 = hsub[0];
            mu_best = eval[0];
            if (fabs(c0) < 1e-6) {
                alpha *= 0.25;
                continue;
            }
            double s2 = 0.0;
            for (int a = 0; a < m; a++) {
                const double ca = hsub[a + 1] / (c0 * alpha);
                s2 += ca * ca;
            }
            knorm = sqrt(s2);
            if (knorm <= h_trust * 1.02 || alpha < 1e-4)
                break;
            alpha *= fmin(0.8, h_trust / knorm);
        }

        /* Reconstruct kappa and H * kappa */
        const double c0 = fabs(hsub[0]) > 1e-10 ? hsub[0] : (hsub[0] >= 0.0 ? 1e-10 : -1e-10);
        memset(kvec, 0, (size_t)nrot * sizeof(double));
        memset(hkvec, 0, (size_t)nrot * sizeof(double));
        for (int a = 0; a < m; a++) {
            const double ca = hsub[a + 1] / (c0 * alpha);
            const double *va = V + (size_t)a * (size_t)nrot;
            const double *hva = HV + (size_t)a * (size_t)nrot;
            for (int r = 0; r < nrot; r++) {
                kvec[r] += ca * va[r];
                hkvec[r] += ca * hva[r];
            }
        }

        /* Residual of (H_orb - mu * I) kappa - g = 0 (since mu*kappa = -alpha*g + H*kappa / alpha -> H*kappa - mu*kappa = g) */
        double r2 = 0.0;
        for (int r = 0; r < nrot; r++) {
            const double ri = hkvec[r] - mu_best * kvec[r] - g_pack[r];
            res[r] = ri;
            r2 += ri * ri;
        }
        const double rn = sqrt(r2);
        if (rn <= rtol || m >= max_sub || it == CAS_AH_MAXIT - 1)
            break;

        /* Precondition residual and orthogonalize against V[0..m-1] */
        for (int r = 0; r < nrot; r++) {
            const double d = hdiag_pack[r] - mu_best;
            const double den = fabs(d) < _CAS_DFLOOR ? _CAS_DFLOOR : d;
            res[r] /= den;
        }
        for (int pass = 0; pass < 2; pass++) {
            for (int a = 0; a < m; a++) {
                const double *va = V + (size_t)a * (size_t)nrot;
                double dot = 0.0;
                for (int r = 0; r < nrot; r++)
                    dot += va[r] * res[r];
                for (int r = 0; r < nrot; r++)
                    res[r] -= dot * va[r];
            }
        }
        double rnrm = 0.0;
        for (int r = 0; r < nrot; r++)
            rnrm += res[r] * res[r];
        rnrm = sqrt(rnrm);
        if (rnrm < 1e-11)
            break;
        double *vm = V + (size_t)m * (size_t)nrot;
        for (int r = 0; r < nrot; r++)
            vm[r] = res[r] / rnrm;
        m++;
    }

    /* Cap norm strictly to h_trust and compute predicted quadratic energy change */
    double kn2 = 0.0, g_dot_k = 0.0, k_hk = 0.0;
    for (int r = 0; r < nrot; r++)
        kn2 += kvec[r] * kvec[r];
    const double kn = sqrt(kn2);
    const double sc = (kn > h_trust && kn > 0.0) ? (h_trust / kn) : 1.0;
    for (int r = 0; r < nrot; r++) {
        kappa_out[r] = sc * kvec[r];
        g_dot_k += g_pack[r] * kappa_out[r];
        k_hk += kappa_out[r] * (sc * hkvec[r]);
    }
    /* Ensure descent direction: if -g^T k >= 0, fall back to preconditioned steepest descent. */
    if (g_dot_k <= 0.0) {
        double sn2 = 0.0;
        for (int r = 0; r < nrot; r++) {
            kappa_out[r] = g_pack[r] / hdiag_pack[r];
            sn2 += kappa_out[r] * kappa_out[r];
        }
        const double sn = sqrt(sn2);
        const double s2 = (sn > h_trust && sn > 0.0) ? (h_trust / sn) : 1.0;
        g_dot_k = 0.0;
        for (int r = 0; r < nrot; r++) {
            kappa_out[r] *= s2;
            g_dot_k += g_pack[r] * kappa_out[r];
        }
        *de_pred_out = -0.5 * g_dot_k;
    } else {
        *de_pred_out = -g_dot_k + 0.5 * k_hk;
    }
    gdft_arena_free(mark);
    return 0;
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
    if (ncore < 0 || ncore + ncas > nmo || (mrci && ncas > CAS_MAXORB) || ncas > 60 || na_cas < 0 || nb_cas < 0 || na_cas > ncas || nb_cas > ncas)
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

    /* Auto-dispatch active spaces exceeding exact FCI limits (> 12 orbitals or > 50000 dets) to DMRG / SHCI */
    int64_t nsa_est = 1, nsb_est = 1;
    {
        const int ka = na_cas < ncas - na_cas ? na_cas : ncas - na_cas;
        const int kb = nb_cas < ncas - nb_cas ? nb_cas : ncas - nb_cas;
        for (int i = 1; i <= ka && nsa_est <= 1000000; i++)
            nsa_est = nsa_est * (ncas - ka + i) / i;
        for (int i = 1; i <= kb && nsb_est <= 1000000; i++)
            nsb_est = nsb_est * (ncas - kb + i) / i;
    }
    const int64_t ndet_est = nsa_est * nsb_est;
    if (!mrci && (ncas > 12 || ndet_est > 50000)) {
        free(H_ao), free(C);
        if (cas_nt == 1 && bl->set_threads && saved_bl_thr > 0)
            bl->set_threads(saved_bl_thr);
        if (ncas <= 16) {
            const gdft_dmrg_opts dopts = {
                .n_act_e = nelec_cas, .n_act_o = ncas, .max_bond = 64, .max_sweeps = 12,
                .tol = 1e-7, .svd_cut = 1e-10
            };
            gdft_dmrg_res dres = { 0 };
            const int st = grad
                ? gdft_dmrg_grad(w, job, m, &dopts, &dres, grad)
                : gdft_dmrg_run(w, job, m, &dopts, &dres, NULL, NULL);
            if (st != 0)
                return -1;
            if (e_tot) *e_tot = dres.e_tot;
            if (e_corr) *e_corr = dres.e_tot;
            return 0;
        }
        if (ncas <= 60 && !grad) {
            const gdft_shci_opts sopts = {
                .n_act_e = nelec_cas, .n_act_o = ncas, .eps1 = 1e-5, .eps2 = 1e-8,
                .max_dets = 65536, .max_iter = 12, .n_roots = 1
            };
            gdft_shci_res sres = { 0 };
            if (gdft_shci_run(w, job, m, &sopts, &sres, NULL, NULL) != 0)
                return -1;
            if (e_tot) *e_tot = sres.e_tot;
            if (e_corr) *e_corr = sres.e_tot;
            return 0;
        }
        return -1;
    }

    /* Enumerate active-space determinants and Knowles-Handy excitation lookup tables */
    uint32_t astr[1 << 14], bstr[1 << 14];
    const int nsa = gen_strings(ncas, na_cas, astr, 1 << 14);
    const int nsb = gen_strings(ncas, nb_cas, bstr, 1 << 14);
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
    kh_table kh;
    if (kh_table_init(&kh, ncas, nsa, astr, nsb, bstr))
        return free(H_ao), free(C), free(da), free(db), free(c_ci), -1;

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
    int nrot = 0;
    for (int64_t p = 0; p < ncore + ncas; p++) {
        const int64_t q0 = p < ncore ? ncore : ncore + ncas;
        for (int64_t q = q0; q < nmo; q++)
            nrot++;
    }
    const int nrot_sz = nrot > 0 ? nrot : 1;
    int *rot_p = malloc((size_t)nrot_sz * sizeof(int));
    int *rot_q = malloc((size_t)nrot_sz * sizeof(int));
    double *g_pack = calloc((size_t)nrot_sz, sizeof(double));
    double *hdiag_pack = calloc((size_t)nrot_sz, sizeof(double));
    double *kappa_pack = calloc((size_t)nrot_sz, sizeof(double));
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
    int flat_cnt = 0;
    if (!bpq || !eri_cas || !fcore || !h_cas || !rdm1 || !rdm2 || !D_ao || !F_ao || !D_d || !jk_d || !occ_c
        || !tmp_mo || !fgen || !kmat || !rot || !cnew || !rot_p || !rot_q || !g_pack || !hdiag_pack || !kappa_pack
        || !b_cas_m || !g_cas_m || !b_q_act || !d_cas_ao_m || !ca_m || !ct_m || !no_vec_m || !no_occ_m
        || !occ_a_m || !fact_m) {
        kh_table_free(&kh);
        free(H_ao), free(C), free(da), free(db), free(c_ci), free(bpq), free(eri_cas), free(fcore), free(h_cas),
            free(rdm1), free(rdm2), free(D_ao), free(F_ao), free(D_d), free(jk_d), free(occ_c), free(tmp_mo),
            free(fgen), free(kmat), free(rot), free(cnew), free(rot_p), free(rot_q), free(g_pack), free(hdiag_pack),
            free(kappa_pack), free(b_cas_m), free(g_cas_m), free(b_q_act), free(d_cas_ao_m),
            free(ca_m), free(ct_m), free(no_vec_m), free(no_occ_m), free(occ_a_m), free(fact_m);
        return -1;
    }
    {
        int r = 0;
        for (int64_t p = 0; p < ncore + ncas; p++) {
            const int64_t q0 = p < ncore ? ncore : ncore + ncas;
            for (int64_t q = q0; q < nmo; q++) {
                rot_p[r] = (int)p;
                rot_q[r] = (int)q;
                r++;
            }
        }
    }

    double e_cas = 0.0, e_best = 1e30, e_obj = 0.0, e_obj_best = 1e30;
    double h_trust = 0.4, de_pred = 0.0;
    double *C_best = malloc((size_t)(n * nmo) * sizeof(double));
    if (!C_best) {
        kh_table_free(&kh);
        free(b_cas_m), free(g_cas_m), free(b_q_act), free(d_cas_ao_m), free(ca_m), free(ct_m), free(no_vec_m), free(no_occ_m), free(occ_a_m), free(fact_m),
            free(H_ao), free(C), free(da), free(db), free(c_ci), free(bpq), free(eri_cas), free(fcore), free(h_cas),
            free(rdm1), free(rdm2), free(D_ao), free(F_ao), free(D_d), free(jk_d), free(occ_c), free(tmp_mo),
            free(fgen), free(kmat), free(rot), free(cnew), free(rot_p), free(rot_q), free(g_pack), free(hdiag_pack),
            free(kappa_pack);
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
            kh_table_free(&kh);
            free(b_cas_m), free(g_cas_m), free(b_q_act), free(d_cas_ao_m), free(ca_m), free(ct_m), free(no_vec_m), free(no_occ_m), free(occ_a_m), free(fact_m),
                free(rot_p), free(rot_q), free(g_pack), free(hdiag_pack), free(kappa_pack),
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

        /* 3. Solve CASCI via Knowles-Handy string-driven Davidson */
        double e_act = 0.0, e_sa_act = 0.0;
        if (nroot == 1) {
            if (kh_solve_ci_roots(bl, &kh, da, db, 1, h_cas, eri_cas, &e_act, c_ci))
                break;
            e_sa_act = e_act;
        } else {
            if (kh_solve_ci_roots(bl, &kh, da, db, nroot, h_cas, eri_cas, e_roots, c_roots))
                break;
            e_act = e_roots[nroot - 1];
            double sa_sum = 0.0;
            for (int s = 0; s < nroot; s++)
                sa_sum += e_roots[s];
            e_sa_act = sa_sum / (double)nroot;
        }
        e_cas = e_core + e_act;
        e_obj = e_core + e_sa_act;
        const int flat_e = (fabs(e_obj - e_obj_best) < 2e-6);
        const double noise = fmax(_CAS_ETOL, 8.0 * DBL_EPSILON * fabs(e_sa_act));
        if (e_obj <= e_obj_best + noise) {
            const double de_act = e_obj - e_obj_best;
            if (it > 0 && de_pred < -1e-12) {
                const double rho = de_act / de_pred;
                if (rho > 0.75)
                    h_trust = fmin(0.8, h_trust * 1.4);
                else if (rho < 0.25)
                    h_trust = fmax(0.02, h_trust * 0.5);
            }
            if (e_obj < e_obj_best) {
                e_obj_best = e_obj;
                e_best = e_cas;
                memcpy(C_best, C, (size_t)(n * nmo) * sizeof(double));
            }
        } else {
            h_trust *= 0.4;
            memcpy(C, C_best, (size_t)(n * nmo) * sizeof(double));
            if (h_trust < 1e-4) {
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
            kh_compute_rdm(bl, &kh, c_ci, rdm1, rdm2);
        else
            kh_sa_average_rdm(bl, &kh, nroot, c_roots, rdm1, rdm2, r1t, r2t);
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
        const double gtol = job->cas_conv > 0 ? job->cas_conv : _CAS_GTOL;
        double gmax = 0.0;
        for (int r = 0; r < nrot; r++) {
            const int64_t p = rot_p[r], q = rot_q[r];
            const double g = 2.0 * (fgen[p * nmo + q] - fgen[q * nmo + p]);
            const double ag = fabs(g);
            if (!(ag <= gmax))
                gmax = ag;
            g_pack[r] = g;
            hdiag_pack[r] = fmax(fabs(rot_curv(fcore, fact_m, fgen, rdm1, nmo, ncore, ncas, p, q)), _CAS_DFLOOR);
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
        if (cas_ah_step(bl, nmo, ncore, ncas, nfit, bpq, fcore, fact_m, fgen, rdm1, rdm2, g_cas_m, nrot,
                rot_p, rot_q, g_pack, hdiag_pack, h_trust, kappa_pack, &de_pred))
            break;
        for (int r = 0; r < nrot; r++) {
            const int64_t p = rot_p[r], q = rot_q[r];
            const double step = fmax(fmin(kappa_pack[r], 0.4), -0.4);
            kmat[p * nmo + q] = step;
            kmat[q * nmo + p] = -step;
        }
        if (gdft_skew_exp(bl, nmo, kmat, rot))
            break;
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, nmo, 1.0, C, nmo, rot, nmo, 0.0, cnew, nmo);
        memcpy(C, cnew, (size_t)(n * nmo) * sizeof(double));
    }
    if (!mrci && !conv) {
        kh_table_free(&kh);
        free(b_cas_m), free(g_cas_m), free(b_q_act), free(d_cas_ao_m), free(ca_m), free(ct_m),
            free(no_vec_m), free(no_occ_m), free(occ_a_m), free(fact_m);
        free(rot_p), free(rot_q), free(g_pack), free(hdiag_pack), free(kappa_pack);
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
                    gbad |= kh_solve_ci_roots(bl, &kh, da, db, nroot, h_cas, eri_cas, e_roots, c_roots);
                    if (!gbad)
                        kh_sa_average_rdm(bl, &kh, nroot, c_roots, rdm1, rdm2, r1t, r2t);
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
            kh_table_free(&kh);
    free(rot_p), free(rot_q), free(g_pack), free(hdiag_pack), free(kappa_pack);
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
    kh_table_free(&kh);
    free(rot_p), free(rot_q), free(g_pack), free(hdiag_pack), free(kappa_pack);
    free(e_roots), free(c_roots), free(r1t), free(r2t);
    free(C_best), free(H_ao), free(C), free(da), free(db), free(c_ci), free(bpq), free(eri_cas), free(fcore), free(h_cas),
        free(rdm1), free(rdm2), free(D_ao), free(F_ao), free(D_d), free(jk_d), free(occ_c), free(tmp_mo),
        free(fgen), free(kmat), free(rot), free(cnew);
    return 0;
}

/* Compute exact symmetric transition 1-RDM and 2-RDM between CI vectors c_i and c_j:
 *   trdm1[p, q] = 0.5 * (<I| E_{pq} |J> + <J| E_{pq} |I>)
 *   trdm2[p, q, r, s] = 0.5 * (<I| e_{pqrs} |J> + <J| e_{pqrs} |I>) */
static void cas_compute_trdm(const gdft_blas *bl, const kh_table *t, const double *ci, const double *cj,
    double *trdm1, double *trdm2) {
    const int norb = t->norb, n2 = norb * norb, nd = t->ndet;
    const gdft_mark mark = gdft_arena_mark();
    double *Di = gdft_take((size_t)((int64_t)n2 * nd) * sizeof(double));
    double *Dj = gdft_take((size_t)((int64_t)n2 * nd) * sizeof(double));
    kh_build_D(t, ci, Di);
    kh_build_D(t, cj, Dj);
    for (int pq = 0; pq < n2; pq++) {
        double s = 0.0;
        const double *di = Di + (size_t)pq * nd;
        const double *dj = Dj + (size_t)pq * nd;
        for (int k = 0; k < nd; k++)
            s += 0.5 * (ci[k] * dj[k] + cj[k] * di[k]);
        trdm1[pq] = s;
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n2, n2, nd, 0.5, Di, nd, Dj, nd, 0.0, trdm2, n2);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n2, n2, nd, 0.5, Dj, nd, Di, nd, 1.0, trdm2, n2);
    for (int p = 0; p < norb; p++)
        for (int q = 0; q < norb; q++)
            for (int r = 0; r < norb; r++)
                trdm2[((p * norb + r) * norb + r) * norb + q] -= trdm1[p * norb + q];
    gdft_arena_free(mark);
}

/* Solve CP-MCSCF orbital Z-vector equation H_SA_orb * z = -rhs via preconditioned CG calling cas_orb_hvec. */
static int cas_solve_zvec(const gdft_blas *bl, int64_t nmo, int ncore, int ncas, int64_t nfit,
    const double *fcore, const double *fact_sa, const double *fgen_sa, const double *rdm1_sa, const double *rdm2_sa,
    const double *g_cas_m, const double *bpq, int nrot, const int *rot_p, const int *rot_q, const double *hdiag, const double *rhs,
    double *z_out, int nth) {
    (void)nth;
    const gdft_mark mark = gdft_arena_mark();
    double *r = gdft_take((size_t)nrot * sizeof(double));
    double *p = gdft_take((size_t)nrot * sizeof(double));
    double *w = gdft_take((size_t)nrot * sizeof(double));
    double *ap = gdft_take((size_t)nrot * sizeof(double));
    memset(z_out, 0, (size_t)nrot * sizeof(double));
    double rz = 0.0;
    for (int k = 0; k < nrot; k++) {
        r[k] = -rhs[k];
        const double d = (fabs(hdiag[k]) > 1e-2) ? hdiag[k] : ((hdiag[k] >= 0.0) ? 1e-2 : -1e-2);
        w[k] = r[k] / d;
        p[k] = w[k];
        rz += r[k] * w[k];
    }
    for (int it = 0; it < 60; it++) {
        double rnorm = 0.0;
        for (int k = 0; k < nrot; k++)
            rnorm += r[k] * r[k];
        if (sqrt(rnorm) < 1e-9)
            break;
        if (cas_orb_hvec(bl, nmo, ncore, ncas, nfit, bpq, fcore, fact_sa, fgen_sa, rdm1_sa, rdm2_sa, g_cas_m,
                nrot, rot_p, rot_q, p, ap) != 0)
            break;
        double pap = 0.0;
        for (int k = 0; k < nrot; k++)
            pap += p[k] * ap[k];
        if (fabs(pap) < 1e-18)
            break;
        const double alpha = rz / pap;
        double rz_new = 0.0;
        for (int k = 0; k < nrot; k++) {
            z_out[k] += alpha * p[k];
            r[k] -= alpha * ap[k];
            const double d = (fabs(hdiag[k]) > 1e-2) ? hdiag[k] : ((hdiag[k] >= 0.0) ? 1e-2 : -1e-2);
            w[k] = r[k] / d;
            rz_new += r[k] * w[k];
        }
        const double beta = (fabs(rz) > 1e-30) ? (rz_new / rz) : 0.0;
        for (int k = 0; k < nrot; k++)
            p[k] = w[k] + beta * p[k];
        rz = rz_new;
    }
    gdft_arena_free(mark);
    return 0;
}

/* Contract a state-specific (or transition) 1-RDM, 2-RDM, and CP-MCSCF orbital Z-vector into an analytic nuclear gradient
 * (or interstate coupling vector h_IJ when include_nuc == 0). */
static int cas_contract_sa_vec(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    int ncore, int ncas, const double *C, const double *bpq, const double *fcore,
    const double *rdm1_sa, const double *rdm1_t, const double *rdm2_t, const double *z_orb,
    int nrot, const int *rot_p, const int *rot_q, int include_nuc, int nth, double *grad_out) {
    const int64_t n = m->nao, nmo = w->nmo, nfit = w->df.nfit, nn = n * n, mm = nmo * nmo;
    const int nc2 = ncas * ncas;
    const gdft_blas *bl = job->bl;
    const gdft_mark mark = gdft_arena_mark();

    double *D_core = gdft_take_zeros((size_t)nn * sizeof(double));
    double *D_act = gdft_take_zeros((size_t)nn * sizeof(double));
    double *D_z = gdft_take_zeros((size_t)nn * sizeof(double));
    double *P_ao = gdft_take_zeros((size_t)nn * sizeof(double));
    double *W_mo = gdft_take_zeros((size_t)mm * sizeof(double));
    double *W_ao = gdft_take_zeros((size_t)nn * sizeof(double));
    double *fgen = gdft_take_zeros((size_t)mm * sizeof(double));
    double *fact = gdft_take_zeros((size_t)mm * sizeof(double));
    double *ca = gdft_take((size_t)(n * ncas) * sizeof(double));
    double *ct = gdft_take((size_t)(n * ncas) * sizeof(double));
    double *tmp_mo = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *occ_c = (ncore > 0) ? gdft_take((size_t)(n * ncore) * sizeof(double)) : NULL;

    for (int64_t mu = 0; mu < n; mu++) {
        for (int i = 0; i < ncore; i++)
            occ_c[mu * ncore + i] = C[mu * nmo + i];
        for (int t = 0; t < ncas; t++)
            ca[mu * ncas + t] = C[mu * nmo + ncore + t];
    }
    if (include_nuc && ncore > 0)
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, ncore, 2.0, occ_c, ncore, occ_c, ncore, 0.0, D_core, n);

    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, ncas, ncas, 1.0, ca, ncas, rdm1_t, ncas, 0.0, ct, ncas);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, ncas, 1.0, ct, ncas, ca, ncas, 0.0, D_act, n);

    /* Add orbital Z-vector response density D_z = C * (Z * D_sa - D_sa * Z) * C^T */
    double *d_sa_mo = gdft_take_zeros((size_t)mm * sizeof(double));
    for (int i = 0; i < ncore; i++)
        d_sa_mo[i * nmo + i] = 2.0;
    for (int t = 0; t < ncas; t++)
        for (int u = 0; u < ncas; u++)
            d_sa_mo[(ncore + t) * nmo + (ncore + u)] = rdm1_sa[t * ncas + u];
    double *z_mat = gdft_take_zeros((size_t)mm * sizeof(double));
    for (int k = 0; k < nrot; k++) {
        z_mat[rot_p[k] * nmo + rot_q[k]] = z_orb[k];
        z_mat[rot_q[k] * nmo + rot_p[k]] = -z_orb[k];
    }
    double *dz_mo = gdft_take_zeros((size_t)mm * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nmo, nmo, 1.0, z_mat, nmo, d_sa_mo, nmo, 0.0, dz_mo, nmo);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nmo, nmo, -1.0, d_sa_mo, nmo, z_mat, nmo, 1.0, dz_mo, nmo);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, nmo, 1.0, C, nmo, dz_mo, nmo, 0.0, tmp_mo, nmo);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nmo, 1.0, tmp_mo, nmo, C, nmo, 0.0, D_z, n);

    for (int64_t e = 0; e < nn; e++)
        P_ao[e] = D_core[e] + D_act[e] + D_z[e];

    /* Build generalized Fock fgen for Lagrangian W_ao */
    double *b_cas = gdft_take((size_t)(nfit * nc2) * sizeof(double));
    double *g_cas = gdft_take((size_t)(nfit * nc2) * sizeof(double));
    for (int64_t P = 0; P < nfit; P++) {
        const double *bp = bpq + P * mm;
        for (int t = 0; t < ncas; t++)
            for (int u = 0; u < ncas; u++)
                b_cas[P * nc2 + t * ncas + u] = bp[(ncore + t) * nmo + (ncore + u)];
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, nc2, nc2, 1.0, b_cas, nc2, rdm2_t, nc2, 0.0, g_cas, nc2);

    /* Active + Z-response Coulomb/Exchange in MO basis for core block of fgen */
    double *j_aux = gdft_take_zeros((size_t)nfit * sizeof(double));
    for (int64_t P = 0; P < nfit; P++) {
        double s = 0.0;
        const double *bp = bpq + P * mm;
        for (int t = 0; t < ncas; t++)
            for (int u = 0; u < ncas; u++)
                s += rdm1_t[t * ncas + u] * bp[(ncore + t) * nmo + (ncore + u)];
        for (int64_t p = 0; p < nmo; p++)
            for (int64_t q = 0; q < nmo; q++)
                s += dz_mo[p * nmo + q] * bp[p * nmo + q];
        j_aux[P] = s;
    }
    for (int64_t p = 0; p < nmo; p++)
        for (int64_t q = 0; q < nmo; q++) {
            double v = 0.0;
            for (int64_t P = 0; P < nfit; P++) {
                const double *bp = bpq + P * mm;
                v += bp[p * nmo + q] * j_aux[P];
                for (int t = 0; t < ncas; t++)
                    for (int u = 0; u < ncas; u++)
                        v -= 0.5 * rdm1_t[t * ncas + u] * bp[p * nmo + (ncore + t)] * bp[(ncore + u) * nmo + q];
            }
            fact[p * nmo + q] = v;
        }
    for (int i = 0; i < ncore; i++)
        for (int64_t q = 0; q < nmo; q++)
            fgen[i * nmo + q] = 2.0 * ((include_nuc ? fcore[i * nmo + q] : 0.0) + fact[i * nmo + q]);
    for (int t = 0; t < ncas; t++)
        for (int64_t q = 0; q < nmo; q++) {
            double s = 0.0;
            for (int u = 0; u < ncas; u++)
                s += rdm1_t[t * ncas + u] * fcore[(ncore + u) * nmo + q];
            for (int64_t P = 0; P < nfit; P++) {
                const double *gp = g_cas + P * nc2 + t * ncas;
                const double *bp = bpq + P * mm + q * nmo + ncore;
                for (int u = 0; u < ncas; u++)
                    s += gp[u] * bp[u];
            }
            fgen[(ncore + t) * nmo + q] = s;
        }
    /* Add Z-vector contribution to energy-weighted density W_mo and symmetrize */
    for (int64_t p = 0; p < nmo; p++)
        for (int64_t q = 0; q < nmo; q++) {
            double wz = 0.0;
            for (int64_t r = 0; r < nmo; r++)
                wz += dz_mo[p * nmo + r] * fcore[r * nmo + q];
            W_mo[p * nmo + q] = 0.5 * (fgen[p * nmo + q] + fgen[q * nmo + p]) + wz;
        }
    for (int64_t p = 0; p < nmo; p++)
        for (int64_t q = p + 1; q < nmo; q++)
            W_mo[p * nmo + q] = W_mo[q * nmo + p] = 0.5 * (W_mo[p * nmo + q] + W_mo[q * nmo + p]);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, nmo, 1.0, C, nmo, W_mo, nmo, 0.0, tmp_mo, nmo);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nmo, 1.0, tmp_mo, nmo, C, nmo, 0.0, W_ao, n);

    memset(grad_out, 0, (size_t)(3 * m->natm) * sizeof(double));
    if (include_nuc) {
        for (int A = 0; A < m->natm; A++)
            for (int B = A + 1; B < m->natm; B++) {
                const double dx = m->xyz_d[3 * A + 0] - m->xyz_d[3 * B + 0];
                const double dy = m->xyz_d[3 * A + 1] - m->xyz_d[3 * B + 1];
                const double dz = m->xyz_d[3 * A + 2] - m->xyz_d[3 * B + 2];
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double inv_r3 = m->zval[A] * m->zval[B] / (r2 * sqrt(r2));
                grad_out[3 * A + 0] -= inv_r3 * dx;
                grad_out[3 * A + 1] -= inv_r3 * dy;
                grad_out[3 * A + 2] -= inv_r3 * dz;
                grad_out[3 * B + 0] += inv_r3 * dx;
                grad_out[3 * B + 1] += inv_r3 * dy;
                grad_out[3 * B + 2] += inv_r3 * dz;
            }
    }
    double *part = gdft_take_zeros((size_t)(3 * m->natm) * sizeof(double));
    if (gdft_grad_1e(job, m, P_ao, W_ao, nth, part) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int i = 0; i < 3 * m->natm; i++)
        grad_out[i] += part[i];

    /* 2e DF gradient contraction */
    double *wts_fit = gdft_big_alloc((size_t)(nfit * nn) * sizeof(double));
    double *m_fit = gdft_take_zeros((size_t)(nfit * nfit) * sizeof(double));
    double *c_core = gdft_take_zeros((size_t)nfit * sizeof(double));
    double *c_act = gdft_take_zeros((size_t)nfit * sizeof(double));
    double *gn = gdft_take((size_t)(ncas * n) * sizeof(double));
    double *ao = gdft_take((size_t)nn * sizeof(double));
    double *p_sum = gdft_take((size_t)nn * sizeof(double));
    if (!wts_fit) {
        gdft_arena_free(mark);
        return -1;
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, nc2, 1.0, g_cas, nc2, b_cas, nc2, 0.0, m_fit, nfit);
    for (int64_t P = 0; P < nfit; P++) {
        double sc = 0.0, sa = 0.0;
        for (int64_t e = 0; e < nn; e++) {
            sc += w->dfb[P * nn + e] * D_core[e];
            sa += w->dfb[P * nn + e] * (D_act[e] + D_z[e]);
        }
        c_core[P] = sc;
        c_act[P] = sa;
    }
    if (include_nuc && ncore > 0) {
        for (int64_t P = 0; P < nfit; P++)
            for (int64_t Q = 0; Q < nfit; Q++)
                m_fit[P * nfit + Q] += c_core[P] * (c_core[Q] + c_act[Q]) + c_act[P] * c_core[Q];
    }
    for (int64_t e = 0; e < nn; e++)
        p_sum[e] = 0.5 * D_core[e] + D_act[e] + D_z[e];
    double *x_c = (include_nuc && ncore > 0) ? gdft_take((size_t)(n * ncore) * sizeof(double)) : NULL;
    double *y_c = (include_nuc && ncore > 0) ? gdft_take((size_t)(n * ncore) * sizeof(double)) : NULL;
    double *xk = (include_nuc && ncore > 0) ? gdft_big_alloc((size_t)(nfit * n * ncore) * sizeof(double)) : NULL;
    double *yk = (include_nuc && ncore > 0) ? gdft_big_alloc((size_t)(nfit * n * ncore) * sizeof(double)) : NULL;
    for (int64_t P = 0; P < nfit; P++) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ncas, n, ncas, 1.0, g_cas + P * nc2, ncas, ca, ncas, 0.0, gn, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, ncas, 1.0, ca, ncas, gn, n, 0.0, ao, n);
        double *dst = wts_fit + P * nn;
        for (int64_t e = 0; e < nn; e++)
            dst[e] = ao[e] + c_core[P] * (D_core[e] + D_act[e] + D_z[e]) + c_act[P] * D_core[e];
        if (include_nuc && ncore > 0) {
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
    if (include_nuc && ncore > 0)
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, n * ncore, -1.0, xk, n * ncore, yk, n * ncore, 1.0, m_fit, nfit);
    const int rc = gdft_df_grad_2e_raw(w, job, m, wts_fit, m_fit, 1.0, grad_out);
    gdft_big_free(wts_fit), gdft_big_free(xk), gdft_big_free(yk);
    gdft_arena_free(mark);
    return rc;
}

int gdft_cas_sa_grad_nac(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    int n_states, int state_i, int state_j, double *e_states_out,
    double *grad_i_out, double *grad_j_out, double *nac_ij_out) {
    if (!w || !job || !m || n_states < 2 || state_i < 0 || state_j < 0 || state_i >= n_states || state_j >= n_states)
        return -1;
    const int ncas = (job->cas_orb > 0) ? job->cas_orb : 2;
    const int nele = (job->cas_elec > 0) ? job->cas_elec : 2;
    const int mult = ((job->smult > 0 ? job->smult : 1) > 0) ? (job->smult > 0 ? job->smult : 1) : 1;
    const int na = (nele + (mult - 1)) / 2, nb = nele - na;
    const int ncore = (m->nelec - nele) / 2;
    const int64_t n = m->nao, nmo = w->nmo, nfit = w->df.nfit, nn = n * n, mm = nmo * nmo;
    if (ncore < 0 || ncas > CAS_MAXORB || na < 0 || nb < 0 || na > ncas || nb > ncas || ncore + ncas > nmo)
        return -1;

    const gdft_blas *bl = job->bl;
    const int nth = (job->nthreads > 0) ? job->nthreads : 1;
    const gdft_mark mark = gdft_arena_mark();

    /* 1. Build AO core Hamiltonian and run SA-CASSCF orbital optimization */
    double *H_ao = gdft_take_zeros((size_t)nn * sizeof(double));
    double *h_nuc = gdft_take_zeros((size_t)nn * sizeof(double));
    if (gdft_1e_mat(job, m, job->ci->kin, H_ao) != 0 || gdft_1e_mat(job, m, job->ci->nuc, h_nuc) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t i = 0; i < nn; i++)
        H_ao[i] += h_nuc[i];

    uint32_t *astr = gdft_take((size_t)(1 << 14) * sizeof(uint32_t));
    uint32_t *bstr = gdft_take((size_t)(1 << 14) * sizeof(uint32_t));
    const int nsa = gen_strings(ncas, na, astr, 1 << 14);
    const int nsb = gen_strings(ncas, nb, bstr, 1 << 14);
    const int ndet = nsa * nsb;
    if (ndet < n_states || ndet > CAS_MAXDET) {
        gdft_arena_free(mark);
        return -1;
    }
    uint32_t *da = gdft_take((size_t)ndet * sizeof(uint32_t));
    uint32_t *db = gdft_take((size_t)ndet * sizeof(uint32_t));
    for (int ia = 0; ia < nsa; ia++)
        for (int ib = 0; ib < nsb; ib++) {
            da[ia * nsb + ib] = astr[ia];
            db[ia * nsb + ib] = bstr[ib];
        }
    kh_table kh;
    if (kh_table_init(&kh, ncas, nsa, astr, nsb, bstr) != 0) {
        gdft_arena_free(mark);
        return -1;
    }

    const int nc2 = ncas * ncas, nc4 = nc2 * nc2;
    double *C = gdft_take((size_t)(n * nmo) * sizeof(double));
    memcpy(C, w->C, (size_t)(n * nmo) * sizeof(double));
    double *bpq = gdft_big_alloc((size_t)(nfit * mm) * sizeof(double));
    double *fcore = gdft_take((size_t)mm * sizeof(double));
    double *fact_sa = gdft_take_zeros((size_t)mm * sizeof(double));
    double *fgen_sa = gdft_take_zeros((size_t)mm * sizeof(double));
    double *h_cas = gdft_take((size_t)nc2 * sizeof(double));
    double *eri_cas = gdft_take((size_t)nc4 * sizeof(double));
    double *e_roots = gdft_take((size_t)n_states * sizeof(double));
    double *c_roots = gdft_take_zeros((size_t)(n_states * ndet) * sizeof(double));
    double *rdm1_sa = gdft_take_zeros((size_t)nc2 * sizeof(double));
    double *rdm2_sa = gdft_take_zeros((size_t)nc4 * sizeof(double));
    double *r1t = gdft_take((size_t)nc2 * sizeof(double));
    double *r2t = gdft_take((size_t)nc4 * sizeof(double));
    double *tmp_mo = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *b_cas = gdft_take((size_t)(nfit * nc2) * sizeof(double));
    double *g_cas_m = gdft_take((size_t)(nfit * nc2) * sizeof(double));

    /* Build non-redundant orbital rotation pairs (core-act, core-virt, act-virt) */
    int nrot = 0;
    for (int64_t p = 0; p < nmo; p++) {
        const int sp = (p < ncore) ? 0 : (p < ncore + ncas) ? 1 : 2;
        for (int64_t q = p + 1; q < nmo; q++) {
            const int sq = (q < ncore) ? 0 : (q < ncore + ncas) ? 1 : 2;
            if (sp != sq)
                nrot++;
        }
    }
    int *rot_p = gdft_take((size_t)(nrot > 0 ? nrot : 1) * sizeof(int));
    int *rot_q = gdft_take((size_t)(nrot > 0 ? nrot : 1) * sizeof(int));
    int ridx = 0;
    for (int64_t p = 0; p < nmo; p++) {
        const int sp = (p < ncore) ? 0 : (p < ncore + ncas) ? 1 : 2;
        for (int64_t q = p + 1; q < nmo; q++) {
            const int sq = (q < ncore) ? 0 : (q < ncore + ncas) ? 1 : 2;
            if (sp != sq) {
                rot_p[ridx] = (int)p;
                rot_q[ridx] = (int)q;
                ridx++;
            }
        }
    }
    double *g_pack = gdft_take((size_t)(nrot > 0 ? nrot : 1) * sizeof(double));
    double *hdiag = gdft_take((size_t)(nrot > 0 ? nrot : 1) * sizeof(double));
    double *kappa = gdft_take((size_t)(nrot > 0 ? nrot : 1) * sizeof(double));
    double *kmat = gdft_take((size_t)mm * sizeof(double));
    double *rot = gdft_take((size_t)mm * sizeof(double));
    double *cnew = gdft_take((size_t)(n * nmo) * sizeof(double));
    double e_core = gdft_enuc(m->natm, m->zval, m->xyz_d);

    const int maxit = (job->cas_maxcyc > 0) ? job->cas_maxcyc : 40;
    for (int iter = 0; iter < maxit; iter++) {
        if (gdft_df_3idx(w, job, m, C, nmo, C, nmo, bpq) != 0)
            break;
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, H_ao, n, C, nmo, 0.0, tmp_mo, nmo);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, C, nmo, tmp_mo, nmo, 0.0, fcore, nmo);
        double *h_mo_diag = gdft_take((size_t)(ncore > 0 ? ncore : 1) * sizeof(double));
        for (int i = 0; i < ncore; i++)
            h_mo_diag[i] = fcore[i * nmo + i];
        for (int64_t P = 0; P < nfit; P++) {
            const double *bp = bpq + P * mm;
            double jc = 0.0;
            for (int i = 0; i < ncore; i++)
                jc += bp[i * nmo + i];
            for (int64_t p = 0; p < nmo; p++)
                for (int64_t q = 0; q < nmo; q++) {
                    double v = 2.0 * bp[p * nmo + q] * jc;
                    for (int i = 0; i < ncore; i++)
                        v -= bp[p * nmo + i] * bp[i * nmo + q];
                    fcore[p * nmo + q] += v;
                }
        }
        e_core = gdft_enuc(m->natm, m->zval, m->xyz_d);
        for (int i = 0; i < ncore; i++)
            e_core += h_mo_diag[i] + fcore[i * nmo + i];

        for (int t = 0; t < ncas; t++)
            for (int u = 0; u < ncas; u++)
                h_cas[t * ncas + u] = fcore[(ncore + t) * nmo + (ncore + u)];
        for (int64_t P = 0; P < nfit; P++) {
            const double *bp = bpq + P * mm;
            for (int t = 0; t < ncas; t++)
                for (int u = 0; u < ncas; u++)
                    b_cas[P * nc2 + t * ncas + u] = bp[(ncore + t) * nmo + (ncore + u)];
        }
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nc2, nc2, nfit, 1.0, b_cas, nc2, b_cas, nc2, 0.0, eri_cas, nc2);
        if (kh_solve_ci_roots(bl, &kh, da, db, n_states, h_cas, eri_cas, e_roots, c_roots) != 0)
            break;
        kh_sa_average_rdm(bl, &kh, n_states, c_roots, rdm1_sa, rdm2_sa, r1t, r2t);

        /* Build SA active Fock fact_sa and generalized Fock fgen_sa */
        memset(fact_sa, 0, (size_t)mm * sizeof(double));
        for (int64_t P = 0; P < nfit; P++) {
            const double *bp = bpq + P * mm;
            double ja = 0.0;
            for (int t = 0; t < ncas; t++)
                for (int u = 0; u < ncas; u++)
                    ja += rdm1_sa[t * ncas + u] * bp[(ncore + t) * nmo + (ncore + u)];
            for (int64_t p = 0; p < nmo; p++)
                for (int64_t q = 0; q < nmo; q++) {
                    double v = bp[p * nmo + q] * ja;
                    for (int t = 0; t < ncas; t++)
                        for (int u = 0; u < ncas; u++)
                            v -= 0.5 * rdm1_sa[t * ncas + u] * bp[p * nmo + (ncore + t)] * bp[(ncore + u) * nmo + q];
                    fact_sa[p * nmo + q] += v;
                }
        }
        memset(fgen_sa, 0, (size_t)mm * sizeof(double));
        for (int i = 0; i < ncore; i++)
            for (int64_t q = 0; q < nmo; q++)
                fgen_sa[i * nmo + q] = 2.0 * (fcore[i * nmo + q] + fact_sa[i * nmo + q]);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nc2, nc2, 1.0, b_cas, nc2, rdm2_sa, nc2, 0.0, g_cas_m, nc2);
        for (int t = 0; t < ncas; t++)
            for (int64_t q = 0; q < nmo; q++) {
                double s = 0.0;
                for (int u = 0; u < ncas; u++)
                    s += rdm1_sa[t * ncas + u] * fcore[(ncore + u) * nmo + q];
                for (int64_t P = 0; P < nfit; P++) {
                    const double *gp = g_cas_m + P * nc2 + t * ncas;
                    const double *bp = bpq + P * mm + q * nmo + ncore;
                    for (int u = 0; u < ncas; u++)
                        s += gp[u] * bp[u];
                }
                fgen_sa[(ncore + t) * nmo + q] = s;
            }

        double gmax = 0.0;
        for (int k = 0; k < nrot; k++) {
            const int p = rot_p[k], q = rot_q[k];
            const double g = 2.0 * (fgen_sa[p * nmo + q] - fgen_sa[q * nmo + p]);
            g_pack[k] = g;
            if (fabs(g) > gmax)
                gmax = fabs(g);
            hdiag[k] = rot_curv(fcore, fact_sa, fgen_sa, rdm1_sa, nmo, ncore, ncas, p, q);
        }
        if (gmax < 1e-6 || nrot == 0)
            break;

        double de_pred = 0.0;
        if (cas_ah_step(bl, nmo, ncore, ncas, nfit, bpq, fcore, fact_sa, fgen_sa, rdm1_sa, rdm2_sa, g_cas_m,
                nrot, rot_p, rot_q, g_pack, hdiag, 0.25, kappa, &de_pred) != 0)
            break;
        memset(kmat, 0, (size_t)mm * sizeof(double));
        for (int k = 0; k < nrot; k++) {
            kmat[rot_p[k] * nmo + rot_q[k]] = kappa[k];
            kmat[rot_q[k] * nmo + rot_p[k]] = -kappa[k];
        }
        /* Cayley/matrix exponential update rot = exp(kmat) via (I + k/2)(I - k/2)^-1 or Taylor order 6 */
        memset(rot, 0, (size_t)mm * sizeof(double));
        for (int64_t p = 0; p < nmo; p++)
            rot[p * nmo + p] = 1.0;
        double *kpow = gdft_take((size_t)mm * sizeof(double));
        double *ktmp = gdft_take((size_t)mm * sizeof(double));
        memcpy(kpow, kmat, (size_t)mm * sizeof(double));
        double invf = 1.0;
        for (int ord = 1; ord <= 6; ord++) {
            invf /= (double)ord;
            for (int64_t e = 0; e < mm; e++)
                rot[e] += invf * kpow[e];
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nmo, nmo, 1.0, kpow, nmo, kmat, nmo, 0.0, ktmp, nmo);
            memcpy(kpow, ktmp, (size_t)mm * sizeof(double));
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, nmo, 1.0, C, nmo, rot, nmo, 0.0, cnew, nmo);
        memcpy(C, cnew, (size_t)(n * nmo) * sizeof(double));
    }

    if (e_states_out) {
        for (int s = 0; s < n_states; s++)
            e_states_out[s] = e_core + e_roots[s];
    }

    /* 2. State-specific analytic gradients with CP-MCSCF Z-vector */
    double *z_orb = gdft_take_zeros((size_t)(nrot > 0 ? nrot : 1) * sizeof(double));
    double *rhs = gdft_take_zeros((size_t)(nrot > 0 ? nrot : 1) * sizeof(double));
    double *fgen_t = gdft_take_zeros((size_t)mm * sizeof(double));
    const int targets[2] = { state_i, state_j };
    double *g_outs[2] = { grad_i_out, grad_j_out };
    for (int st = 0; st < 2; st++) {
        if (!g_outs[st])
            continue;
        kh_compute_rdm(bl, &kh, c_roots + (size_t)targets[st] * ndet, r1t, r2t);
        /* Build state-specific orbital gradient rhs[k] = 2 * (fgen_t[p, q] - fgen_t[q, p]) */
        memset(fgen_t, 0, (size_t)mm * sizeof(double));
        for (int64_t P = 0; P < nfit; P++) {
            const double *bp = bpq + P * mm;
            double ja = 0.0;
            for (int t = 0; t < ncas; t++)
                for (int u = 0; u < ncas; u++)
                    ja += r1t[t * ncas + u] * bp[(ncore + t) * nmo + (ncore + u)];
            for (int i = 0; i < ncore; i++)
                for (int64_t q = 0; q < nmo; q++) {
                    double v = bp[i * nmo + q] * ja;
                    for (int t = 0; t < ncas; t++)
                        for (int u = 0; u < ncas; u++)
                            v -= 0.5 * r1t[t * ncas + u] * bp[i * nmo + (ncore + t)] * bp[(ncore + u) * nmo + q];
                    fgen_t[i * nmo + q] += 2.0 * v;
                }
        }
        for (int i = 0; i < ncore; i++)
            for (int64_t q = 0; q < nmo; q++)
                fgen_t[i * nmo + q] += 2.0 * fcore[i * nmo + q];
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nc2, nc2, 1.0, b_cas, nc2, r2t, nc2, 0.0, g_cas_m, nc2);
        for (int t = 0; t < ncas; t++)
            for (int64_t q = 0; q < nmo; q++) {
                double s = 0.0;
                for (int u = 0; u < ncas; u++)
                    s += r1t[t * ncas + u] * fcore[(ncore + u) * nmo + q];
                for (int64_t P = 0; P < nfit; P++) {
                    const double *gp = g_cas_m + P * nc2 + t * ncas;
                    const double *bp = bpq + P * mm + q * nmo + ncore;
                    for (int u = 0; u < ncas; u++)
                        s += gp[u] * bp[u];
                }
                fgen_t[(ncore + t) * nmo + q] = s;
            }
        for (int k = 0; k < nrot; k++)
            rhs[k] = 2.0 * (fgen_t[rot_p[k] * nmo + rot_q[k]] - fgen_t[rot_q[k] * nmo + rot_p[k]]);
        if (nrot > 0)
            cas_solve_zvec(bl, nmo, ncore, ncas, nfit, fcore, fact_sa, fgen_sa, rdm1_sa, rdm2_sa, g_cas_m, bpq,
                nrot, rot_p, rot_q, hdiag, rhs, z_orb, nth);
        cas_contract_sa_vec(w, job, m, ncore, ncas, C, bpq, fcore, rdm1_sa, r1t, r2t, z_orb,
            nrot, rot_p, rot_q, 1, nth, g_outs[st]);
    }

    /* 3. Non-adiabatic derivative coupling vector NAC d_IJ = h_IJ / (E_J - E_I) */
    if (nac_ij_out && state_i != state_j) {
        cas_compute_trdm(bl, &kh, c_roots + (size_t)state_i * ndet, c_roots + (size_t)state_j * ndet, r1t, r2t);
        memset(fgen_t, 0, (size_t)mm * sizeof(double));
        for (int64_t P = 0; P < nfit; P++) {
            const double *bp = bpq + P * mm;
            double ja = 0.0;
            for (int t = 0; t < ncas; t++)
                for (int u = 0; u < ncas; u++)
                    ja += r1t[t * ncas + u] * bp[(ncore + t) * nmo + (ncore + u)];
            for (int i = 0; i < ncore; i++)
                for (int64_t q = 0; q < nmo; q++) {
                    double v = bp[i * nmo + q] * ja;
                    for (int t = 0; t < ncas; t++)
                        for (int u = 0; u < ncas; u++)
                            v -= 0.5 * r1t[t * ncas + u] * bp[i * nmo + (ncore + t)] * bp[(ncore + u) * nmo + q];
                    fgen_t[i * nmo + q] += 2.0 * v;
                }
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nc2, nc2, 1.0, b_cas, nc2, r2t, nc2, 0.0, g_cas_m, nc2);
        for (int t = 0; t < ncas; t++)
            for (int64_t q = 0; q < nmo; q++) {
                double s = 0.0;
                for (int u = 0; u < ncas; u++)
                    s += r1t[t * ncas + u] * fcore[(ncore + u) * nmo + q];
                for (int64_t P = 0; P < nfit; P++) {
                    const double *gp = g_cas_m + P * nc2 + t * ncas;
                    const double *bp = bpq + P * mm + q * nmo + ncore;
                    for (int u = 0; u < ncas; u++)
                        s += gp[u] * bp[u];
                }
                fgen_t[(ncore + t) * nmo + q] = s;
            }
        for (int k = 0; k < nrot; k++)
            rhs[k] = 2.0 * (fgen_t[rot_p[k] * nmo + rot_q[k]] - fgen_t[rot_q[k] * nmo + rot_p[k]]);
        if (nrot > 0)
            cas_solve_zvec(bl, nmo, ncore, ncas, nfit, fcore, fact_sa, fgen_sa, rdm1_sa, rdm2_sa, g_cas_m, bpq,
                nrot, rot_p, rot_q, hdiag, rhs, z_orb, nth);
        cas_contract_sa_vec(w, job, m, ncore, ncas, C, bpq, fcore, rdm1_sa, r1t, r2t, z_orb,
            nrot, rot_p, rot_q, 0, nth, nac_ij_out);
        const double dE = e_roots[state_j] - e_roots[state_i];
        if (fabs(dE) > 1e-10) {
            const double inv_dE = 1.0 / dE;
            for (int k = 0; k < 3 * m->natm; k++)
                nac_ij_out[k] *= inv_dE;
        }
    }

    kh_table_free(&kh);
    gdft_big_free(bpq);
    gdft_arena_free(mark);
    return 0;
}
