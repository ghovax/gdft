/* Active-space FCI, CASSCF(n_elec, n_orb), and MR-CISD over a CAS reference. */
#include "gdft_analysis.h"
#include "gdft_arena.h"
#include "gdft_linalg.h"
#include "gdft/gdft_trc.h"
#include "../priv.h"
#include "gdft/gdft_posthf.h"
#include <float.h>
#include <math.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

enum {
    CAS_MAXORB = 14,
    CAS_MAXDET = 65536,
    CAS_MAXIT = 80,
    CAS_AH_MAXSUB = 24,
    CAS_AH_MAXIT = 20,
    CAS_CI_MAXIT = 100
};

static const double _CAS_GTOL = 1e-4;
static const double _CAS_DFLOOR = 0.05;
static const double _CAS_ETOL = 1e-12;
static const double _CAS_CI_RTOL = 1e-8;

static double rot_curv(const double *fcore, const double *fact, const double *fgen, const double *rdm1,
    int64_t nmo, int ncore, int ncas, int64_t p, int64_t q) {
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
static int ctz32(uint32_t x) { return __builtin_ctz(x); }

static double parity_sign(uint32_t str, int p, int q) {
    const int lo = p < q ? p : q, hi = p < q ? q : p;
    const uint32_t mask = ((1u << hi) - 1u) & ~((1u << (lo + 1)) - 1u);
    return (popcnt32(str & mask) & 1) ? -1.0 : 1.0;
}

static int gen_strings(int n, int k, uint32_t *out, int cap) {
    if (k == 0) {
        if (cap > 0)
            out[0] = 0u;
        return 1;
    }
    if (k > n)
        return 0;
    int cnt = 0;
    uint32_t v = (1u << k) - 1u, lim = 1u << n;
    while (v < lim && cnt < cap) {
        out[cnt++] = v;
        uint32_t c = v & (~v + 1u);
        uint32_t r = v + c;
        v = (((r ^ v) >> 2) / c) | r;
    }
    return cnt;
}

static double det_h_elem(uint32_t ai, uint32_t bi, uint32_t aj, uint32_t bj, int norb,
    const double *h1, const double *eri) {
    const uint32_t da = ai ^ aj, db = bi ^ bj;
    const int na = popcnt32(da) / 2, nb = popcnt32(db) / 2, nex = na + nb;
    if (nex > 2)
        return 0.0;
    const int n2 = norb * norb;
    if (nex == 0) {
        double e = 0.0;
        for (uint32_t s = ai; s; s &= s - 1u) {
            const int p = ctz32(s);
            e += h1[p * norb + p];
            for (uint32_t t = ai; t; t &= t - 1u) {
                const int q = ctz32(t);
                if (q > p)
                    e += eri[(p * norb + p) * n2 + q * norb + q] - eri[(p * norb + q) * n2 + q * norb + p];
            }
            for (uint32_t t = bi; t; t &= t - 1u) {
                const int q = ctz32(t);
                e += eri[(p * norb + p) * n2 + q * norb + q];
            }
        }
        for (uint32_t s = bi; s; s &= s - 1u) {
            const int p = ctz32(s);
            e += h1[p * norb + p];
            for (uint32_t t = bi; t; t &= t - 1u) {
                const int q = ctz32(t);
                if (q > p)
                    e += eri[(p * norb + p) * n2 + q * norb + q] - eri[(p * norb + q) * n2 + q * norb + p];
            }
        }
        return e;
    }
    if (nex == 1) {
        const uint32_t same = na ? ai : bi, diff = na ? da : db, opp = na ? bi : ai;
        const int p = ctz32(same & diff), q = ctz32((~same) & diff);
        double val = h1[p * norb + q];
        for (uint32_t s = same & ~(1u << p); s; s &= s - 1u) {
            const int r = ctz32(s);
            val += eri[(p * norb + q) * n2 + r * norb + r] - eri[(p * norb + r) * n2 + r * norb + q];
        }
        for (uint32_t s = opp; s; s &= s - 1u) {
            const int r = ctz32(s);
            val += eri[(p * norb + q) * n2 + r * norb + r];
        }
        return parity_sign(same, p, q) * val;
    }
    if (na == 1 && nb == 1) {
        const int pa = ctz32(ai & da), qa = ctz32(aj & da);
        const int pb = ctz32(bi & db), qb = ctz32(bj & db);
        return parity_sign(ai, pa, qa) * parity_sign(bi, pb, qb) * eri[(pa * norb + qa) * n2 + pb * norb + qb];
    }
    const uint32_t same = na == 2 ? ai : bi, oth = na == 2 ? aj : bj, diff = na == 2 ? da : db;
    uint32_t rm = same & diff, ad = oth & diff;
    const int p1 = ctz32(rm);
    rm &= rm - 1u;
    const int p2 = ctz32(rm);
    const int q1 = ctz32(ad);
    ad &= ad - 1u;
    const int q2 = ctz32(ad);
    double sgn = parity_sign(same, p1, q1);
    const uint32_t mid = (same ^ (1u << p1)) | (1u << q1);
    sgn *= parity_sign(mid, p2, q2);
    return sgn * (eri[(p1 * norb + q1) * n2 + p2 * norb + q2] - eri[(p1 * norb + q2) * n2 + p2 * norb + q1]);
}

/* Unified Davidson solver for determinant-list CI (used by MRCI). */
static int solve_ci(const gdft_blas *bl, int ndet, const uint32_t *da, const uint32_t *db, int norb,
    const double *h1, const double *eri, double *e_out, double *c_out) {
    if (ndet <= 0)
        return -1;
    if (ndet == 1) {
        *e_out = det_h_elem(da[0], db[0], da[0], db[0], norb, h1, eri);
        c_out[0] = 1.0;
        return 0;
    }
    const gdft_mark mk = gdft_arena_mark();
    const int maxk = ndet < 32 ? ndet : 32;
    double *basis = gdft_take((size_t)maxk * (size_t)ndet * sizeof(double));
    double *prods = gdft_take((size_t)maxk * (size_t)ndet * sizeof(double));
    double *diag = gdft_take((size_t)ndet * sizeof(double));
    double *cand = gdft_take((size_t)ndet * sizeof(double));
    if (!basis || !prods || !diag || !cand)
        return gdft_arena_free(mk), -1;

    int best = 0;
    for (int i = 0; i < ndet; i++) {
        diag[i] = det_h_elem(da[i], db[i], da[i], db[i], norb, h1, eri);
        if (diag[i] < diag[best])
            best = i;
    }
    memset(basis, 0, (size_t)ndet * sizeof(double));
    basis[best] = 1.0;
    double curv = diag[best];
    for (int k = 1; k <= maxk; k++) {
        const double *v = basis + (size_t)(k - 1) * (size_t)ndet;
        double *w = prods + (size_t)(k - 1) * (size_t)ndet;
#pragma omp parallel for schedule(dynamic, 4)
        for (int i = 0; i < ndet; i++) {
            double s = diag[i] * v[i];
            for (int j = 0; j < ndet; j++)
                if (j != i && fabs(v[j]) > 1e-12)
                    s += det_h_elem(da[i], db[i], da[j], db[j], norb, h1, eri) * v[j];
            w[i] = s;
        }
        double cnorm = 0.0;
        int conv = 0;
        if (gdft_dav_step(bl, k, ndet, basis, prods, diag, 1e-3, 1e-5, &curv, c_out, cand, &cnorm, &conv)) {
            gdft_arena_free(mk);
            return -1;
        }
        if (conv || k == maxk || cnorm <= 1e-5)
            break;
        memcpy(basis + (size_t)k * (size_t)ndet, cand, (size_t)ndet * sizeof(double));
    }
    *e_out = curv;
    gdft_arena_free(mk);
    return 0;
}

static void compute_rdm(int ndet, const uint32_t *da, const uint32_t *db, int norb,
    const double *c, double *rdm1, double *rdm2) {
    const int n2 = norb * norb;
    memset(rdm1, 0, (size_t)n2 * sizeof(double));
    memset(rdm2, 0, (size_t)n2 * (size_t)n2 * sizeof(double));
    for (int i = 0; i < ndet; i++) {
        const double ci = c[i];
        if (fabs(ci) < 1e-12)
            continue;
        for (int j = 0; j < ndet; j++) {
            const double cij = ci * c[j];
            if (fabs(cij) < 1e-14)
                continue;
            const uint32_t xa = da[i] ^ da[j], xb = db[i] ^ db[j];
            const int na = popcnt32(xa) / 2, nb = popcnt32(xb) / 2, nex = na + nb;
            if (nex > 2)
                continue;
            if (nex == 0) {
                for (uint32_t s = da[i]; s; s &= s - 1u) {
                    const int p = ctz32(s);
                    rdm1[p * norb + p] += cij;
                    for (uint32_t t = da[i]; t; t &= t - 1u) {
                        const int q = ctz32(t);
                        if (q != p) {
                            rdm2[(p * norb + p) * n2 + q * norb + q] += cij;
                            rdm2[(p * norb + q) * n2 + q * norb + p] -= cij;
                        }
                    }
                    for (uint32_t t = db[i]; t; t &= t - 1u) {
                        const int q = ctz32(t);
                        rdm2[(p * norb + p) * n2 + q * norb + q] += cij;
                        rdm2[(q * norb + q) * n2 + p * norb + p] += cij;
                    }
                }
                for (uint32_t s = db[i]; s; s &= s - 1u) {
                    const int p = ctz32(s);
                    rdm1[p * norb + p] += cij;
                    for (uint32_t t = db[i]; t; t &= t - 1u) {
                        const int q = ctz32(t);
                        if (q != p) {
                            rdm2[(p * norb + p) * n2 + q * norb + q] += cij;
                            rdm2[(p * norb + q) * n2 + q * norb + p] -= cij;
                        }
                    }
                }
            } else if (nex == 1) {
                const uint32_t same = na ? da[i] : db[i], diff = na ? xa : xb, opp = na ? db[i] : da[i];
                const int p = ctz32(same & diff), q = ctz32((~same) & diff);
                const double w = cij * parity_sign(same, p, q);
                rdm1[p * norb + q] += w;
                for (uint32_t s = same & ~(1u << p); s; s &= s - 1u) {
                    const int r = ctz32(s);
                    rdm2[(p * norb + q) * n2 + r * norb + r] += w;
                    rdm2[(r * norb + r) * n2 + p * norb + q] += w;
                    rdm2[(p * norb + r) * n2 + r * norb + q] -= w;
                    rdm2[(r * norb + q) * n2 + p * norb + r] -= w;
                }
                for (uint32_t s = opp; s; s &= s - 1u) {
                    const int r = ctz32(s);
                    rdm2[(p * norb + q) * n2 + r * norb + r] += w;
                    rdm2[(r * norb + r) * n2 + p * norb + q] += w;
                }
            } else if (na == 1 && nb == 1) {
                const int pa = ctz32(da[i] & xa), qa = ctz32(da[j] & xa);
                const int pb = ctz32(db[i] & xb), qb = ctz32(db[j] & xb);
                const double w = cij * parity_sign(da[i], pa, qa) * parity_sign(db[i], pb, qb);
                rdm2[(pa * norb + qa) * n2 + pb * norb + qb] += w;
                rdm2[(pb * norb + qb) * n2 + pa * norb + qa] += w;
            } else {
                const uint32_t same = na == 2 ? da[i] : db[i], oth = na == 2 ? da[j] : db[j], diff = na == 2 ? xa : xb;
                uint32_t rm = same & diff, ad = oth & diff;
                const int p1 = ctz32(rm);
                rm &= rm - 1u;
                const int p2 = ctz32(rm);
                const int q1 = ctz32(ad);
                ad &= ad - 1u;
                const int q2 = ctz32(ad);
                double sgn = parity_sign(same, p1, q1);
                const uint32_t mid = (same ^ (1u << p1)) | (1u << q1);
                sgn *= parity_sign(mid, p2, q2);
                const double w = cij * sgn;
                rdm2[(p1 * norb + q1) * n2 + p2 * norb + q2] += w;
                rdm2[(p2 * norb + q2) * n2 + p1 * norb + q1] += w;
                rdm2[(p1 * norb + q2) * n2 + p2 * norb + q1] -= w;
                rdm2[(p2 * norb + q1) * n2 + p1 * norb + q2] -= w;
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

static int kh_build_spin_links(int norb, int nstr, const uint32_t *strs, int **off_out, kh_exc **exc_out) {
    const int n2 = norb * norb;
    const int lim = 1 << norb;
    int lut[1 << CAS_MAXORB];
    int *off = gdft_take((size_t)(n2 + 1) * sizeof(int));
    if (!off)
        return -1;
    memset(off, 0, (size_t)(n2 + 1) * sizeof(int));
    for (int i = 0; i < lim; i++)
        lut[i] = -1;
    for (int i = 0; i < nstr; i++)
        lut[strs[i]] = i;

    for (int i = 0; i < nstr; i++) {
        const uint32_t s = strs[i];
        for (int q = 0; q < norb; q++) {
            if (!((s >> q) & 1u))
                continue;
            const uint32_t sq = s ^ (1u << q);
            for (int p = 0; p < norb; p++) {
                if ((sq >> p) & 1u)
                    continue;
                if (lut[sq | (1u << p)] >= 0)
                    off[p * norb + q + 1]++;
            }
        }
    }
    for (int kl = 0; kl < n2; kl++)
        off[kl + 1] += off[kl];
    const int tot = off[n2];
    kh_exc *exc = gdft_take((size_t)(tot > 0 ? tot : 1) * sizeof(kh_exc));
    int cur_buf[CAS_MAXORB * CAS_MAXORB];
    if (!exc)
        return -1;
    memcpy(cur_buf, off, (size_t)n2 * sizeof(int));
    for (int i = 0; i < nstr; i++) {
        const uint32_t s = strs[i];
        for (int q = 0; q < norb; q++) {
            if (!((s >> q) & 1u))
                continue;
            const uint32_t sq = s ^ (1u << q);
            const int par_q = popcnt32(s & ((1u << q) - 1u)) & 1;
            for (int p = 0; p < norb; p++) {
                if ((sq >> p) & 1u)
                    continue;
                const int dst = lut[sq | (1u << p)];
                if (dst < 0)
                    continue;
                const int par_p = popcnt32(sq & ((1u << p) - 1u)) & 1;
                const int idx = cur_buf[p * norb + q]++;
                exc[idx].src = i;
                exc[idx].dst = dst;
                exc[idx].sign = (int8_t)(((par_p ^ par_q) & 1) ? -1 : 1);
            }
        }
    }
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
    if (kh_build_spin_links(norb, nsa, astr, &t->la_off, &t->la))
        return -1;
    if (kh_build_spin_links(norb, nsb, bstr, &t->lb_off, &t->lb))
        return -1;
    return 0;
}

/* Compute D[kl, v, K] = <K | E_kl | C_v> for nvec trial vectors in parallel. */
static void kh_build_d(const kh_table *t, int nvec, const double *restrict c, double *restrict D) {
    const int n2 = t->norb * t->norb, nsa = t->nsa, nsb = t->nsb, ndet = t->ndet;
    const int ntot = n2 * nvec;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int klv = 0; klv < ntot; klv++) {
        const int kl = klv / nvec;
        const int v = klv % nvec;
        const double *restrict cv = c + (size_t)v * (size_t)ndet;
        double *restrict row = D + (size_t)klv * (size_t)ndet;
        memset(row, 0, (size_t)ndet * sizeof(double));
        const int a0 = t->la_off[kl], a1 = t->la_off[kl + 1];
        for (int e = a0; e < a1; e++) {
            const int src = t->la[e].src, dst = t->la[e].dst;
            const double sgn = (double)t->la[e].sign;
            const double *restrict c_src = cv + (size_t)src * (size_t)nsb;
            double *restrict d_dst = row + (size_t)dst * (size_t)nsb;
            for (int ib = 0; ib < nsb; ib++)
                d_dst[ib] += sgn * c_src[ib];
        }
        const int b0 = t->lb_off[kl], b1 = t->lb_off[kl + 1];
        for (int ia = 0; ia < nsa; ia++) {
            const double *restrict c_a = cv + (size_t)ia * (size_t)nsb;
            double *restrict d_a = row + (size_t)ia * (size_t)nsb;
            for (int e = b0; e < b1; e++)
                d_a[t->lb[e].dst] += (double)t->lb[e].sign * c_a[t->lb[e].src];
        }
    }
}

/* Batched Knowles-Handy sigma: sigma_v = (sum_pq k1_pq E_pq + 0.5 sum_pqrs eri_pqrs E_pq E_rs) C_v. */
static void kh_sigma(const gdft_blas *bl, const kh_table *t, const double *restrict k1, const double *restrict g2,
    int nvec, const double *restrict c, double *restrict sig, double *restrict D, double *restrict F) {
    const int norb = t->norb, n2 = norb * norb, nsa = t->nsa, nsb = t->nsb, ndet = t->ndet;
    const int64_t ncols = (int64_t)nvec * (int64_t)ndet;
    kh_build_d(t, nvec, c, D);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n2, ncols, n2, 1.0, g2, n2, D, ncols, 0.0, F, ncols);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 1, ncols, n2, 1.0, k1, n2, D, ncols, 0.0, sig, ncols);
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num(), nt = omp_get_num_threads();
#else
        const int tid = 0, nt = 1;
#endif
        const int jb0 = (nsb * tid) / nt, jb1 = (nsb * (tid + 1)) / nt;
        const int ja0 = (nsa * tid) / nt, ja1 = (nsa * (tid + 1)) / nt;
        for (int v = 0; v < nvec; v++) {
            double *restrict sv = sig + (size_t)v * (size_t)ndet;
            for (int p = 0; p < norb; p++) {
                for (int q = 0; q < norb; q++) {
                    const int pq = p * norb + q, qp = q * norb + p;
                    const double *restrict fpq = F + ((size_t)pq * (size_t)nvec + (size_t)v) * (size_t)ndet;
                    const int a0 = t->la_off[qp], a1 = t->la_off[qp + 1];
                    for (int e = a0; e < a1; e++) {
                        const double sgn = (double)t->la[e].sign;
                        double *restrict dst = sv + (size_t)t->la[e].src * (size_t)nsb;
                        const double *restrict src = fpq + (size_t)t->la[e].dst * (size_t)nsb;
                        for (int jb = jb0; jb < jb1; jb++)
                            dst[jb] += sgn * src[jb];
                    }
                }
            }
        }
#ifdef _OPENMP
#pragma omp barrier
#endif
        for (int v = 0; v < nvec; v++) {
            double *restrict sv = sig + (size_t)v * (size_t)ndet;
            for (int ja = ja0; ja < ja1; ja++) {
                double *restrict sja = sv + (size_t)ja * (size_t)nsb;
                for (int p = 0; p < norb; p++) {
                    for (int q = 0; q < norb; q++) {
                        const int pq = p * norb + q, qp = q * norb + p;
                        const double *restrict fpq = F + ((size_t)pq * (size_t)nvec + (size_t)v) * (size_t)ndet
                            + (size_t)ja * (size_t)nsb;
                        const int b0 = t->lb_off[qp], b1 = t->lb_off[qp + 1];
                        for (int e = b0; e < b1; e++)
                            sja[t->lb[e].src] += (double)t->lb[e].sign * fpq[t->lb[e].dst];
                    }
                }
            }
        }
    }
}

/* Knowles-Handy exact 1-RDM and 2-RDM via D[pq, K] = <K | E_pq | C>. */
static int kh_compute_rdm(const gdft_blas *bl, const kh_table *t, const double *restrict c,
    double *restrict rdm1, double *restrict rdm2) {
    const int norb = t->norb, n2 = norb * norb, ndet = t->ndet;
    const gdft_mark smark = gdft_arena_mark();
    double *D = gdft_take((size_t)n2 * (size_t)ndet * sizeof(double));
    double *raw2 = gdft_take((size_t)n2 * (size_t)n2 * sizeof(double));
    if (!D || !raw2)
        return gdft_arena_free(smark), -1;
    kh_build_d(t, 1, c, D);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n2, 1, ndet, 1.0, D, ndet, c, 1, 0.0, rdm1, 1);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n2, n2, ndet, 1.0, D, ndet, D, ndet, 0.0, raw2, n2);
    for (int p = 0; p < norb; p++)
        for (int q = 0; q < norb; q++) {
            const int pq = p * norb + q, qp = q * norb + p;
            for (int r = 0; r < norb; r++)
                for (int u = 0; u < norb; u++) {
                    const int ru = r * norb + u;
                    double v = raw2[(size_t)qp * (size_t)n2 + (size_t)ru];
                    if (q == r)
                        v -= rdm1[p * norb + u];
                    rdm2[(size_t)pq * (size_t)n2 + (size_t)ru] = v;
                }
        }
    gdft_arena_free(smark);
    return 0;
}

/* Unified Knowles-Handy block Davidson eigensolver for the lowest k CI roots. */
static int kh_solve_ci_roots(const gdft_blas *bl, const kh_table *t, const uint32_t *da, const uint32_t *db,
    int k, const double *h1, const double *eri, double *e_out, double *c_out) {
    const int norb = t->norb, n2 = norb * norb, ndet = t->ndet;
    if (ndet <= 0 || k <= 0 || k > ndet)
        return -1;
    if (ndet == 1) {
        e_out[0] = det_h_elem(da[0], db[0], da[0], db[0], norb, h1, eri);
        c_out[0] = 1.0;
        return 0;
    }
    int init_sub = k < 4 ? 4 : k + 2;
    if (init_sub > ndet)
        init_sub = ndet;
    const int max_batch = (init_sub > k) ? init_sub : k;
    const gdft_mark smark = gdft_arena_mark();
    double *k1 = gdft_take((size_t)n2 * sizeof(double));
    double *g2 = gdft_take((size_t)n2 * (size_t)n2 * sizeof(double));
    double *D = gdft_take((size_t)n2 * (size_t)max_batch * (size_t)ndet * sizeof(double));
    double *F = gdft_take((size_t)n2 * (size_t)max_batch * (size_t)ndet * sizeof(double));
    double *diag = gdft_take((size_t)ndet * sizeof(double));
    if (!k1 || !g2 || !D || !F || !diag)
        return gdft_arena_free(smark), -1;

    for (int i = 0; i < norb; i++)
        for (int j = 0; j < norb; j++) {
            double v = h1[i * norb + j];
            for (int r = 0; r < norb; r++)
                v -= 0.5 * eri[(i * norb + r) * n2 + r * norb + j];
            k1[i * norb + j] = v;
        }
    for (int i = 0; i < n2 * n2; i++)
        g2[i] = 0.5 * eri[i];
    for (int i = 0; i < ndet; i++)
        diag[i] = det_h_elem(da[i], db[i], da[i], db[i], norb, h1, eri);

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
    const double precond_flr = 1e-2, orth_tol = 1e-10;
    for (int it = 0; it < CAS_CI_MAXIT; it++) {
        const int b0 = m - n_new;
        if (n_new > 0)
            kh_sigma(bl, t, k1, g2, n_new, V + (size_t)b0 * (size_t)ndet, W + (size_t)b0 * (size_t)ndet, D, F);

        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, m, m, ndet, 1.0, V, ndet, W, ndet, 0.0, hsub, m);
        for (int a = 0; a < m; a++)
            for (int b = a + 1; b < m; b++) {
                const double avg = 0.5 * (hsub[a * m + b] + hsub[b * m + a]);
                hsub[a * m + b] = hsub[b * m + a] = avg;
            }
        if (gdft_eigh(bl, m, hsub, eval))
            return gdft_arena_free(smark), -1;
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
            if (rn > _CAS_CI_RTOL) {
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
        if (max_res <= _CAS_CI_RTOL || n_cand == 0) {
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
    if (ok) {
        for (int s = 0; s < k; s++) {
            e_out[s] = eval[s];
            memcpy(c_out + (size_t)s * (size_t)ndet, X + (size_t)s * (size_t)ndet, (size_t)ndet * sizeof(double));
        }
    }
    gdft_arena_free(smark);
    return ok ? 0 : -1;
}

static int kh_sa_average_rdm(const gdft_blas *bl, const kh_table *t, int nroot, const double *c_roots,
    double *rdm1, double *rdm2, double *r1t, double *r2t) {
    const int n2 = t->norb * t->norb, n4 = n2 * n2;
    const double inv = 1.0 / (double)nroot;
    memset(rdm1, 0, (size_t)n2 * sizeof(double));
    memset(rdm2, 0, (size_t)n4 * sizeof(double));
    for (int s = 0; s < nroot; s++) {
        if (kh_compute_rdm(bl, t, c_roots + (size_t)s * (size_t)t->ndet, r1t, r2t))
            return -1;
        for (int i = 0; i < n2; i++)
            rdm1[i] += inv * r1t[i];
        for (int i = 0; i < n4; i++)
            rdm2[i] += inv * r2t[i];
    }
    return 0;
}

/* Batched BLAS-3 orbital Hessian-vector product H_orb * kappa for DF-CASSCF. */
static int cas_orb_hvec(const gdft_blas *bl, int64_t nmo, int ncore, int ncas, int64_t nfit,
    const double *restrict bpq, const double *restrict b_act_rows, const double *restrict fcore,
    const double *restrict fact, const double *restrict fgen, const double *restrict rdm1,
    const double *restrict rdm2, const double *restrict g_cas_t, int nrot,
    const int *restrict rot_p, const int *restrict rot_q, const double *restrict x, double *restrict hv) {
    const gdft_mark mark = gdft_arena_mark();
    const int64_t mm = nmo * nmo, nc2 = (int64_t)ncas * ncas, nocc = (int64_t)ncore + ncas;
    const int64_t f_act = nfit * ncas;
    double *K = gdft_take((size_t)mm * sizeof(double));
    double *dfcore = gdft_take((size_t)mm * sizeof(double));
    double *dfact = gdft_take((size_t)mm * sizeof(double));
    double *dfgen = gdft_take((size_t)mm * sizeof(double));
    double *t1 = gdft_take((size_t)mm * sizeof(double));
    double *w_occ = gdft_take((size_t)(nfit * nmo * nocc) * sizeof(double));
    double *w_act = (ncore > 0) ? gdft_take((size_t)(nfit * nmo * ncas) * sizeof(double)) : w_occ;
    double *db_act = gdft_take((size_t)(f_act * nmo) * sizeof(double));
    double *db_cas = gdft_take((size_t)(nfit * nc2) * sizeof(double));
    double *dg_cas = gdft_take((size_t)(nfit * nc2) * sizeof(double));
    double *dg_cas_t = gdft_take((size_t)(ncas * f_act) * sizeof(double));
    if (!K || !dfcore || !dfact || !dfgen || !t1 || !w_occ || !w_act || !db_act || !db_cas || !dg_cas || !dg_cas_t)
        return gdft_arena_free(mark), -1;

    memset(K, 0, (size_t)mm * sizeof(double));
    for (int r = 0; r < nrot; r++) {
        const int p = rot_p[r], q = rot_q[r];
        K[(int64_t)p * nmo + q] = x[r];
        K[(int64_t)q * nmo + p] = -x[r];
    }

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

    /* W_occ(P, p, o) = sum_r B^P(p, r) K(r, o) for o in core + active in one BLAS-3 call. */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit * nmo, nocc, nmo, 1.0, bpq, nmo, K, nmo, 0.0, w_occ, nocc);

    if (ncore > 0) {
        const int64_t f_core = nfit * ncore;
        double *jc = gdft_take((size_t)nfit * sizeof(double));
        double *bc_t = gdft_take((size_t)(f_core * nmo) * sizeof(double));
        double *wc_t = gdft_take((size_t)(f_core * nmo) * sizeof(double));
        double *v_act = gdft_take((size_t)(nfit * nmo * ncas) * sizeof(double));
        double *va_t = gdft_take((size_t)(f_act * nmo) * sizeof(double));
        if (!jc || !bc_t || !wc_t || !v_act || !va_t)
            return gdft_arena_free(mark), -1;

        for (int64_t P = 0; P < nfit; P++) {
            const double *wp = w_occ + P * nmo * nocc;
            double s = 0.0;
            for (int i = 0; i < ncore; i++)
                s += wp[(int64_t)i * nocc + i];
            jc[P] = 4.0 * s;
            memcpy(bc_t + P * ncore * nmo, bpq + P * mm, (size_t)(ncore * nmo) * sizeof(double));
            for (int i = 0; i < ncore; i++) {
                double *dst = wc_t + (P * ncore + i) * nmo;
                for (int64_t q = 0; q < nmo; q++)
                    dst[q] = wp[q * nocc + i];
            }
            double *wap = w_act + P * nmo * ncas;
            for (int64_t p = 0; p < nmo; p++)
                memcpy(wap + p * ncas, wp + p * nocc + ncore, (size_t)ncas * sizeof(double));
        }
        for (int64_t P = 0; P < nfit; P++) {
            const double jcp = jc[P];
            const double *bp = bpq + P * mm;
            for (int64_t idx = 0; idx < nocc * nmo; idx++)
                dfcore[idx] += jcp * bp[idx];
        }
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nocc, nmo, f_core, -1.0, bc_t, nmo, wc_t, nmo, 1.0, dfcore, nmo);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nocc, nmo, f_core, -1.0, wc_t, nmo, bc_t, nmo, 1.0, dfcore, nmo);

        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit * nmo, ncas, ncas, 1.0, w_act, ncas, rdm1, ncas, 0.0, v_act, ncas);
        for (int64_t P = 0; P < nfit; P++) {
            const double *vp = v_act + P * nmo * ncas;
            double s = 0.0;
            for (int u = 0; u < ncas; u++)
                s += vp[(int64_t)(ncore + u) * ncas + u];
            const double jap = 2.0 * s;
            const double *bp = bpq + P * mm;
            for (int64_t idx = 0; idx < (int64_t)ncore * nmo; idx++)
                dfact[idx] += jap * bp[idx];
            for (int u = 0; u < ncas; u++) {
                double *dst = va_t + (P * ncas + u) * nmo;
                for (int64_t q = 0; q < nmo; q++)
                    dst[q] = vp[q * ncas + u];
            }
        }
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ncore, nmo, f_act, -0.5, b_act_rows, nmo, va_t, nmo, 1.0, dfact, nmo);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ncore, nmo, f_act, -0.5, va_t, nmo, b_act_rows, nmo, 1.0, dfact, nmo);
    }

    /* dB^P(ncore+u, q) = sum_r B^P(ncore+u, r) K(r, q) + w_act(P, q, u). */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, f_act, nmo, nmo, 1.0, b_act_rows, nmo, K, nmo, 0.0, db_act, nmo);
    for (int64_t P = 0; P < nfit; P++) {
        double *dbp = db_act + P * ncas * nmo;
        const double *wap = w_act + P * nmo * ncas;
        for (int u = 0; u < ncas; u++) {
            double *row = dbp + (int64_t)u * nmo;
            for (int64_t q = 0; q < nmo; q++)
                row[q] += wap[q * ncas + u];
        }
        double *dbc = db_cas + P * nc2;
        for (int v = 0; v < ncas; v++)
            memcpy(dbc + (int64_t)v * ncas, dbp + (int64_t)v * nmo + ncore, (size_t)ncas * sizeof(double));
    }

    memset(dfgen, 0, (size_t)mm * sizeof(double));
    for (int i = 0; i < ncore; i++)
        for (int64_t q = 0; q < nmo; q++)
            dfgen[(int64_t)i * nmo + q] = 2.0 * (dfcore[(int64_t)i * nmo + q] + dfact[(int64_t)i * nmo + q]);

    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nc2, nc2, 1.0, db_cas, nc2, rdm2, nc2, 0.0, dg_cas, nc2);
    for (int t = 0; t < ncas; t++) {
        double *dst = dg_cas_t + (int64_t)t * f_act;
        for (int64_t P = 0; P < nfit; P++)
            memcpy(dst + P * ncas, dg_cas + P * nc2 + (int64_t)t * ncas, (size_t)ncas * sizeof(double));
    }

    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ncas, nmo, ncas, 1.0, rdm1, ncas, dfcore + (int64_t)ncore * nmo, nmo,
        0.0, dfgen + (int64_t)ncore * nmo, nmo);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ncas, nmo, f_act, 1.0, g_cas_t, f_act, db_act, nmo,
        1.0, dfgen + (int64_t)ncore * nmo, nmo);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ncas, nmo, f_act, 1.0, dg_cas_t, f_act, b_act_rows, nmo,
        1.0, dfgen + (int64_t)ncore * nmo, nmo);

    for (int r = 0; r < nrot; r++) {
        const int p = rot_p[r], q = rot_q[r];
        double val = -2.0 * (dfgen[(int64_t)p * nmo + q] - dfgen[(int64_t)q * nmo + p]);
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

/* Second-order Augmented Hessian orbital step via matrix-free preconditioned Davidson microiterations. */
/* Solve the subspace augmented-Hessian secular equation with exact trust-region root finding. */
static int cas_ah_subspace_solve(const gdft_blas *bl, int m, int max_sub, const double *Hproj,
    const double *v_g, double h_trust, double *hsub, double *eval, double *c_out, double *mu_out) {
    for (int a = 0; a < m; a++)
        for (int b = 0; b < m; b++)
            hsub[a * m + b] = Hproj[a * max_sub + b];
    if (gdft_eigh(bl, m, hsub, eval))
        return -1;
    double gt[CAS_AH_MAXSUB];
    double g2 = 0.0;
    for (int k = 0; k < m; k++) {
        double dot = 0.0;
        const double *qk = hsub + (size_t)k * (size_t)m;
        for (int a = 0; a < m; a++)
            dot += qk[a] * v_g[a];
        gt[k] = dot;
        g2 += dot * dot;
    }
    if (g2 <= 0.0) {
        memset(c_out, 0, (size_t)m * sizeof(double));
        *mu_out = 0.0;
        return 0;
    }
    const double gnorm = sqrt(g2);
    const double mu_cap = eval[0] < 0.0 ? eval[0] : 0.0;
    double hi = mu_cap;
    double lo = mu_cap - gnorm - 1.0;
    for (int k = 0; k < 64; k++) {
        double f = lo;
        for (int j = 0; j < m; j++)
            f += (gt[j] * gt[j]) / (eval[j] - lo);
        if (f <= 0.0)
            break;
        lo = mu_cap - 2.0 * (mu_cap - lo);
    }
    double mu = 0.5 * (lo + hi);
    for (int it = 0; it < 64; it++) {
        double f = mu, df = 1.0;
        for (int j = 0; j < m; j++) {
            const double d = eval[j] - mu;
            const double g2j = gt[j] * gt[j];
            f += g2j / d;
            df += g2j / (d * d);
        }
        if (fabs(f) <= 1e-13 * (1.0 + fabs(mu)) || (hi - lo) <= 1e-13 * (1.0 + fabs(mu)))
            break;
        if (f < 0.0) lo = mu;
        else hi = mu;
        const double cand = mu - f / df;
        mu = (cand > lo && cand < hi) ? cand : 0.5 * (lo + hi);
    }
    double nrm2 = 0.0;
    for (int j = 0; j < m; j++) {
        const double d = eval[j] - mu;
        if (fabs(d) > 1e-15) {
            const double t = gt[j] / d;
            nrm2 += t * t;
        }
    }
    if (sqrt(nrm2) > h_trust) {
        hi = mu;
        lo = mu_cap - gnorm / h_trust;
        if (lo > hi) lo = hi - gnorm / h_trust;
        const double inv_tr = 1.0 / h_trust;
        mu = 0.5 * (lo + hi);
        for (int it = 0; it < 64; it++) {
            double s2 = 0.0, s3 = 0.0;
            for (int j = 0; j < m; j++) {
                const double d = eval[j] - mu;
                const double g2j = gt[j] * gt[j];
                s2 += g2j / (d * d);
                s3 += g2j / (d * d * d);
            }
            const double kn = sqrt(s2);
            const double phi = (kn > 0.0 ? (1.0 / kn) : 1e30) - inv_tr;
            if (fabs(phi) <= 1e-12 * inv_tr || (hi - lo) <= 1e-13 * (1.0 + fabs(mu)))
                break;
            if (phi > 0.0) lo = mu;
            else hi = mu;
            const double dphi = (s2 > 0.0) ? (-s3 / (kn * s2)) : 0.0;
            const double cand = (dphi < 0.0) ? (mu - phi / dphi) : 0.5 * (lo + hi);
            mu = (cand > lo && cand < hi) ? cand : 0.5 * (lo + hi);
        }
    }
    memset(c_out, 0, (size_t)m * sizeof(double));
    for (int k = 0; k < m; k++) {
        const double d = eval[k] - mu;
        if (fabs(d) <= 1e-15) continue;
        const double ck = gt[k] / d;
        const double *qk = hsub + (size_t)k * (size_t)m;
        for (int a = 0; a < m; a++)
            c_out[a] += ck * qk[a];
    }
    *mu_out = mu;
    return 0;
}

static int cas_ah_step(const gdft_blas *bl, int64_t nmo, int ncore, int ncas, int64_t nfit,
    const double *restrict bpq, const double *restrict b_act_rows, const double *restrict fcore,
    const double *restrict fact, const double *restrict fgen, const double *restrict rdm1,
    const double *restrict rdm2, const double *restrict g_cas_t, int nrot,
    const int *restrict rot_p, const int *restrict rot_q, const double *restrict g_pack,
    const double *restrict hdiag_pack, double h_trust, double *restrict kappa_out, double *de_pred_out) {
    if (nrot <= 0) {
        if (de_pred_out)
            *de_pred_out = 0.0;
        return 0;
    }
    const gdft_mark mark = gdft_arena_mark();
    const int max_sub = nrot < CAS_AH_MAXSUB ? nrot : CAS_AH_MAXSUB;
    double *V = gdft_take((size_t)max_sub * (size_t)nrot * sizeof(double));
    double *HV = gdft_take((size_t)max_sub * (size_t)nrot * sizeof(double));
    double *v_g = gdft_take((size_t)max_sub * sizeof(double));
    double *hsub = gdft_take((size_t)(max_sub + 1) * (size_t)(max_sub + 1) * sizeof(double));
    double *Hproj = gdft_take((size_t)max_sub * (size_t)max_sub * sizeof(double));
    double *eval = gdft_take((size_t)(max_sub + 1) * sizeof(double));
    double *kvec = gdft_take((size_t)nrot * sizeof(double));
    double *hkvec = gdft_take((size_t)nrot * sizeof(double));
    double *res = gdft_take((size_t)nrot * sizeof(double));
    if (!V || !HV || !v_g || !hsub || !Hproj || !eval || !kvec || !hkvec || !res)
        return gdft_arena_free(mark), -1;

    double gnorm = 0.0;
    for (int r = 0; r < nrot; r++) {
        gnorm += g_pack[r] * g_pack[r];
        V[r] = g_pack[r] / hdiag_pack[r];
    }
    gnorm = sqrt(gnorm);
    double nrm = 0.0;
    for (int r = 0; r < nrot; r++)
        nrm += V[r] * V[r];
    nrm = sqrt(nrm);
    if (nrm < 1e-15) {
        memset(kappa_out, 0, (size_t)nrot * sizeof(double));
        if (de_pred_out)
            *de_pred_out = 0.0;
        gdft_arena_free(mark);
        return 0;
    }
    for (int r = 0; r < nrot; r++)
        V[r] /= nrm;

    int m = 1;
    double mu_best = 0.0;
    double csub[CAS_AH_MAXSUB];
    const double rtol = fmax(1e-7, 1e-3 * gnorm);

    for (int it = 0; it < CAS_AH_MAXIT; it++) {
        const double *vm = V + (size_t)(m - 1) * (size_t)nrot;
        double *hvm = HV + (size_t)(m - 1) * (size_t)nrot;
        if (cas_orb_hvec(bl, nmo, ncore, ncas, nfit, bpq, b_act_rows, fcore, fact, fgen, rdm1, rdm2, g_cas_t,
                nrot, rot_p, rot_q, vm, hvm))
            return gdft_arena_free(mark), -1;

        double vg = 0.0;
        for (int r = 0; r < nrot; r++)
            vg += vm[r] * g_pack[r];
        v_g[m - 1] = vg;
        for (int a = 0; a < m; a++) {
            const double *va = V + (size_t)a * (size_t)nrot;
            double dot = 0.0;
            for (int r = 0; r < nrot; r++)
                dot += va[r] * hvm[r];
            Hproj[a * max_sub + (m - 1)] = dot;
            Hproj[(m - 1) * max_sub + a] = dot;
        }

        if (cas_ah_subspace_solve(bl, m, max_sub, Hproj, v_g, h_trust, hsub, eval, csub, &mu_best))
            return gdft_arena_free(mark), -1;

        memset(kvec, 0, (size_t)nrot * sizeof(double));
        memset(hkvec, 0, (size_t)nrot * sizeof(double));
        for (int a = 0; a < m; a++) {
            const double ca = csub[a];
            const double *va = V + (size_t)a * (size_t)nrot;
            const double *hva = HV + (size_t)a * (size_t)nrot;
            for (int r = 0; r < nrot; r++) {
                kvec[r] += ca * va[r];
                hkvec[r] += ca * hva[r];
            }
        }

        double r2 = 0.0;
        for (int r = 0; r < nrot; r++) {
            const double ri = hkvec[r] - mu_best * kvec[r] - g_pack[r];
            res[r] = ri;
            r2 += ri * ri;
        }
        if (sqrt(r2) <= rtol || m >= max_sub || it == CAS_AH_MAXIT - 1)
            break;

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
        double *vnext = V + (size_t)m * (size_t)nrot;
        for (int r = 0; r < nrot; r++)
            vnext[r] = res[r] / rnrm;
        m++;
    }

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
        if (de_pred_out)
            *de_pred_out = -0.5 * g_dot_k;
    } else if (de_pred_out) {
        *de_pred_out = -g_dot_k + 0.5 * k_hk;
    }
    gdft_arena_free(mark);
    return 0;
}

/* Build core density, AO core Fock, MO fcore, and core energy (including nuclear repulsion). */
static double cas_build_core_fock(const gdft_wfn *w, const gdft_blas *bl, int64_t n, int64_t nmo,
    int64_t nfit, int ncore, int nth, double enuc, const double *H_ao, const double *C,
    double *D_core_ao, double *F_ao, double *fcore) {
    const gdft_mark mk = gdft_arena_mark();
    const int64_t nn = n * n;
    double *jk = gdft_take_zeros((size_t)(2 * nn) * sizeof(double));
    double *occ_c = gdft_take((size_t)(n * (ncore > 0 ? ncore : 1)) * sizeof(double));
    double *tmp = gdft_take((size_t)(n * nmo) * sizeof(double));
    double e_core = enuc;
    if (ncore > 0) {
        for (int64_t mu = 0; mu < n; mu++)
            for (int i = 0; i < ncore; i++)
                occ_c[mu * ncore + i] = C[mu * nmo + i];
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, ncore, 2.0, occ_c, ncore, occ_c, ncore, 0.0, D_core_ao, n);
        gdft_df_coul_store(bl, w->dfb, &w->df.mf, n, w->df.pack, D_core_ao, 1, NULL, jk, nth);
        gdft_df_ex_f_store(bl, nfit, n, ncore, w->dfb, occ_c, 32, nth, jk + nn);
        for (int64_t i = 0; i < nn; i++) {
            const double fval = H_ao[i] + jk[i] - jk[nn + i];
            F_ao[i] = fval;
            e_core += 0.5 * D_core_ao[i] * (H_ao[i] + fval);
        }
    } else {
        memset(D_core_ao, 0, (size_t)nn * sizeof(double));
        memcpy(F_ao, H_ao, (size_t)nn * sizeof(double));
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, F_ao, n, C, nmo, 0.0, tmp, nmo);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, C, nmo, tmp, nmo, 0.0, fcore, nmo);
    gdft_arena_free(mk);
    return e_core;
}

/* Build active AO density, active Fock fact, generalized Fock fgen, and g_cas_t[ncas, nfit*ncas]. */
static int cas_build_fgen(const gdft_wfn *w, const gdft_blas *bl, int64_t n, int64_t nmo,
    int64_t nfit, int ncore, int ncas, int nth, const double *C, const double *fcore,
    const double *b_cas, const double *b_act_rows, const double *rdm1, const double *rdm2,
    double *D_act_ao, double *fact, double *fgen, double *g_cas, double *g_cas_t) {
    const gdft_mark mk = gdft_arena_mark();
    const int64_t nn = n * n, mm = nmo * nmo, nc2 = (int64_t)ncas * ncas, f_act = nfit * ncas;
    double *ca = gdft_take((size_t)(n * ncas) * sizeof(double));
    double *ct = gdft_take((size_t)(n * ncas) * sizeof(double));
    double *no_vec = gdft_take((size_t)nc2 * sizeof(double));
    double *no_occ = gdft_take((size_t)ncas * sizeof(double));
    double *occ_a = gdft_take((size_t)(n * ncas) * sizeof(double));
    double *jk = gdft_take_zeros((size_t)(2 * nn) * sizeof(double));
    double *fa_ao = gdft_take((size_t)nn * sizeof(double));
    double *tmp = gdft_take((size_t)(n * nmo) * sizeof(double));
    if (!ca || !ct || !no_vec || !no_occ || !occ_a || !jk || !fa_ao || !tmp)
        return gdft_arena_free(mk), -1;

    memset(fgen, 0, (size_t)mm * sizeof(double));
    memset(fact, 0, (size_t)mm * sizeof(double));
    for (int64_t mu = 0; mu < n; mu++)
        for (int t = 0; t < ncas; t++)
            ca[mu * ncas + t] = C[mu * nmo + ncore + t];
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, ncas, ncas, 1.0, ca, ncas, rdm1, ncas, 0.0, ct, ncas);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, ncas, 1.0, ct, ncas, ca, ncas, 0.0, D_act_ao, n);

    if (ncore > 0) {
        gdft_df_coul_store(bl, w->dfb, &w->df.mf, n, w->df.pack, D_act_ao, 1, NULL, jk, nth);
        memcpy(no_vec, rdm1, (size_t)nc2 * sizeof(double));
        if (gdft_eigh(bl, ncas, no_vec, no_occ))
            return gdft_arena_free(mk), -1;
        for (int t = 0; t < ncas; t++) {
            const double wt = no_occ[t] > 0.0 ? sqrt(no_occ[t]) : 0.0;
            for (int64_t mu = 0; mu < n; mu++) {
                double s = 0.0;
                for (int u = 0; u < ncas; u++)
                    s += ca[mu * ncas + u] * no_vec[t * ncas + u];
                occ_a[mu * ncas + t] = wt * s;
            }
        }
        gdft_df_ex_f_store(bl, nfit, n, ncas, w->dfb, occ_a, 32, nth, jk + nn);
        for (int64_t i = 0; i < nn; i++)
            fa_ao[i] = jk[i] - 0.5 * jk[nn + i];
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, fa_ao, n, C, nmo, 0.0, tmp, nmo);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, C, nmo, tmp, nmo, 0.0, fact, nmo);
        for (int i = 0; i < ncore; i++)
            for (int64_t q = 0; q < nmo; q++)
                fgen[(int64_t)i * nmo + q] = 2.0 * (fcore[(int64_t)i * nmo + q] + fact[(int64_t)i * nmo + q]);
    }

    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nc2, nc2, 1.0, b_cas, nc2, rdm2, nc2, 0.0, g_cas, nc2);
    for (int t = 0; t < ncas; t++) {
        double *dst = g_cas_t + (int64_t)t * f_act;
        for (int64_t P = 0; P < nfit; P++)
            memcpy(dst + P * ncas, g_cas + P * nc2 + (int64_t)t * ncas, (size_t)ncas * sizeof(double));
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ncas, nmo, ncas, 1.0, rdm1, ncas,
        fcore + (int64_t)ncore * nmo, nmo, 0.0, fgen + (int64_t)ncore * nmo, nmo);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ncas, nmo, f_act, 1.0, g_cas_t, f_act,
        b_act_rows, nmo, 1.0, fgen + (int64_t)ncore * nmo, nmo);

    gdft_arena_free(mk);
    return 0;
}

/* CISD over the CASCI reference space. */
static void cas_run_mrci(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int ncore, int ncas,
    double enuc, const double *H_ao, const double *C, const double *bpq, double *e_cas, double *grad) {
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit, mm = nmo * nmo;
    if (nmo <= 0 || nmo > CAS_MAXORB)
        return;
    const gdft_mark mk = gdft_arena_mark();
    const int n_occ = m->nel[0];
    const size_t nmask = (size_t)1u << (unsigned)nmo;
    uint32_t *all_a = gdft_take(nmask * sizeof(uint32_t));
    uint32_t *all_b = gdft_take(nmask * sizeof(uint32_t));
    uint32_t *mr_a = gdft_take((size_t)CAS_MAXDET * sizeof(uint32_t));
    uint32_t *mr_b = gdft_take((size_t)CAS_MAXDET * sizeof(uint32_t));
    double *h_full = gdft_take((size_t)mm * sizeof(double));
    double *eri_full = gdft_take((size_t)(mm * mm) * sizeof(double));
    double *c_mr = gdft_take((size_t)CAS_MAXDET * sizeof(double));
    double *tmp = gdft_take((size_t)(n * nmo) * sizeof(double));
    if (!all_a || !all_b || !mr_a || !mr_b || !h_full || !eri_full || !c_mr || !tmp) {
        gdft_arena_free(mk);
        return;
    }

    const int na_all = gen_strings((int)nmo, n_occ, all_a, (int)nmask);
    const int nb_all = gen_strings((int)nmo, n_occ, all_b, (int)nmask);
    const uint32_t core_mask = ncore > 0 ? ((1u << ncore) - 1u) : 0u;
    const uint32_t virt_mask = (~0u << (ncore + ncas)) & ((1u << nmo) - 1u);
    int nmr = 0;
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
    if (nmr > 0) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, H_ao, n, C, nmo, 0.0, tmp, nmo);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, C, nmo, tmp, nmo, 0.0, h_full, nmo);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mm, mm, nfit, 1.0, bpq, mm, bpq, mm, 0.0, eri_full, mm);
        double e_mr = 0.0;
        if (!solve_ci(bl, nmr, mr_a, mr_b, (int)nmo, h_full, eri_full, &e_mr, c_mr)) {
            *e_cas = enuc + e_mr;
            if (grad) {
                const int64_t oo = m->nel[0], vv = nmo - oo;
                double *r1f = gdft_take((size_t)mm * sizeof(double));
                double *r2f = gdft_take((size_t)(mm * mm) * sizeof(double));
                double *poo = gdft_take((size_t)(oo * oo + 1) * sizeof(double));
                double *pvv = gdft_take((size_t)(vv * vv + 1) * sizeof(double));
                double *pov = gdft_take((size_t)(oo * vv + 1) * sizeof(double));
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
                            for (int64_t r = 0; r < oo; r++)
                                for (int64_t s = 0; s < oo; s++)
                                    r2f[((p * nmo + q) * nmo + r) * nmo + s] -=
                                        4.0 * (p == q && r == s ? 1.0 : 0.0) - 2.0 * (p == s && q == r ? 1.0 : 0.0);
                    gdft_posthf_grad_rdm(w, job, m, 0, oo, vv, poo, pvv, pov, r2f, grad);
                }
            }
        }
    }
    gdft_arena_free(mk);
}

/* Analytic DF-CASSCF nuclear gradient at converged orbitals C. */
static int cas_run_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const kh_table *kh,
    const uint32_t *da, const uint32_t *db, int ncore, int ncas, int nroot, int nth, double enuc,
    const double *H_ao, const double *C, double *grad) {
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit, nn = n * n, mm = nmo * nmo;
    const int64_t nc2 = (int64_t)ncas * ncas, f_act = nfit * ncas;
    const gdft_mark mk = gdft_arena_mark();
    GDFT_SPAN_STAGE(sp_grad, "mc", "grad");

    double *D_core = gdft_take((size_t)nn * sizeof(double));
    double *D_act = gdft_take((size_t)nn * sizeof(double));
    double *F_ao = gdft_take((size_t)nn * sizeof(double));
    double *fcore = gdft_take((size_t)mm * sizeof(double));
    double *fact = gdft_take((size_t)mm * sizeof(double));
    double *fgen = gdft_take((size_t)mm * sizeof(double));
    double *bpq = gdft_take((size_t)(nfit * mm) * sizeof(double));
    double *b_cas = gdft_take((size_t)(nfit * nc2) * sizeof(double));
    double *b_act_rows = gdft_take((size_t)(f_act * nmo) * sizeof(double));
    double *eri_cas = gdft_take((size_t)(nc2 * nc2) * sizeof(double));
    double *h_cas = gdft_take((size_t)nc2 * sizeof(double));
    double *rdm1 = gdft_take((size_t)nc2 * sizeof(double));
    double *rdm2 = gdft_take((size_t)(nc2 * nc2) * sizeof(double));
    double *g_cas = gdft_take((size_t)(nfit * nc2) * sizeof(double));
    double *g_cas_t = gdft_take((size_t)(ncas * f_act) * sizeof(double));
    double *P_ao = gdft_take((size_t)nn * sizeof(double));
    double *W_mo = gdft_take((size_t)mm * sizeof(double));
    double *W_ao = gdft_take((size_t)nn * sizeof(double));
    double *tmp = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *part = gdft_take_zeros((size_t)(3 * m->natm) * sizeof(double));
    double *wts_fit = gdft_take((size_t)(nfit * nn) * sizeof(double));
    double *m_fit = gdft_take_zeros((size_t)(nfit * nfit) * sizeof(double));
    double *c_core = gdft_take((size_t)nfit * sizeof(double));
    double *c_act = gdft_take((size_t)nfit * sizeof(double));
    double *ca = gdft_take((size_t)(n * ncas) * sizeof(double));
    double *gn = gdft_take((size_t)(ncas * n) * sizeof(double));
    double *ao = gdft_take((size_t)nn * sizeof(double));
    double *e_roots = gdft_take((size_t)nroot * sizeof(double));
    double *c_roots = gdft_take((size_t)nroot * (size_t)kh->ndet * sizeof(double));
    if (!D_core || !D_act || !F_ao || !fcore || !fact || !fgen || !bpq || !b_cas || !b_act_rows || !eri_cas
        || !h_cas || !rdm1 || !rdm2 || !g_cas || !g_cas_t || !P_ao || !W_mo || !W_ao || !tmp || !part
        || !wts_fit || !m_fit || !c_core || !c_act || !ca || !gn || !ao || !e_roots || !c_roots) {
        return gdft_arena_free(mk), -1;
    }

    (void)cas_build_core_fock(w, bl, n, nmo, nfit, ncore, nth, enuc, H_ao, C, D_core, F_ao, fcore);
    if (gdft_df_bpq(bl, job, nfit, n, nmo, 0, nmo, w->dfb, C, bpq) != 0)
        return gdft_arena_free(mk), -1;
    for (int64_t P = 0; P < nfit; P++) {
        memcpy(b_act_rows + P * ncas * nmo, bpq + P * mm + (int64_t)ncore * nmo, (size_t)(ncas * nmo) * sizeof(double));
        for (int t = 0; t < ncas; t++)
            memcpy(b_cas + P * nc2 + (int64_t)t * ncas, bpq + (P * nmo + ncore + t) * nmo + ncore,
                (size_t)ncas * sizeof(double));
    }
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nc2, nc2, nfit, 1.0, b_cas, nc2, b_cas, nc2, 0.0, eri_cas, nc2);
    for (int t = 0; t < ncas; t++)
        memcpy(h_cas + (int64_t)t * ncas, fcore + (int64_t)(ncore + t) * nmo + ncore, (size_t)ncas * sizeof(double));

    int gbad = kh_solve_ci_roots(bl, kh, da, db, nroot, h_cas, eri_cas, e_roots, c_roots);
    if (!gbad) {
        if (nroot == 1) {
            gbad = kh_compute_rdm(bl, kh, c_roots, rdm1, rdm2);
        } else {
            double *r1t = gdft_take((size_t)nc2 * sizeof(double));
            double *r2t = gdft_take((size_t)(nc2 * nc2) * sizeof(double));
            gbad = (!r1t || !r2t) ? -1 : kh_sa_average_rdm(bl, kh, nroot, c_roots, rdm1, rdm2, r1t, r2t);
        }
    }
    if (!gbad)
        gbad = cas_build_fgen(w, bl, n, nmo, nfit, ncore, ncas, nth, C, fcore, b_cas, b_act_rows, rdm1, rdm2,
            D_act, fact, fgen, g_cas, g_cas_t);
    if (!gbad) {
        for (int64_t i = 0; i < nn; i++)
            P_ao[i] = D_core[i] + D_act[i];
        for (int64_t p = 0; p < nmo; p++)
            for (int64_t q = 0; q < nmo; q++)
                W_mo[p * nmo + q] = 0.5 * (fgen[p * nmo + q] + fgen[q * nmo + p]);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, nmo, 1.0, C, nmo, W_mo, nmo, 0.0, tmp, nmo);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nmo, 1.0, tmp, nmo, C, nmo, 0.0, W_ao, n);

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
        gbad |= gdft_grad_1e(job, m, P_ao, W_ao, nth, part);
        for (int i = 0; i < 3 * m->natm; i++)
            grad[i] += part[i];

        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, nc2, nc2, 1.0, b_cas, nc2, rdm2, nc2, 0.0, g_cas, nc2);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, nc2, 1.0, g_cas, nc2, b_cas, nc2, 0.0, m_fit, nfit);
        memset(c_core, 0, (size_t)nfit * sizeof(double));
        memset(c_act, 0, (size_t)nfit * sizeof(double));
        if (ncore > 0) {
            gdft_df_proj_mat(bl, w->dfb, nfit, n, D_core, c_core, nth);
            gdft_df_proj_mat(bl, w->dfb, nfit, n, D_act, c_act, nth);
            for (int64_t P = 0; P < nfit; P++)
                for (int64_t Q = 0; Q < nfit; Q++)
                    m_fit[P * nfit + Q] += c_core[P] * (c_core[Q] + c_act[Q]) + c_act[P] * c_core[Q];
        }
        for (int64_t mu = 0; mu < n; mu++)
            for (int t = 0; t < ncas; t++)
                ca[mu * ncas + t] = C[mu * nmo + ncore + t];

        double *occ_c = ncore > 0 ? gdft_take((size_t)(n * ncore) * sizeof(double)) : NULL;
        double *p_sum = ncore > 0 ? gdft_take((size_t)nn * sizeof(double)) : NULL;
        double *xk = ncore > 0 ? gdft_take((size_t)(nfit * n * ncore) * sizeof(double)) : NULL;
        double *yk = ncore > 0 ? gdft_take((size_t)(nfit * n * ncore) * sizeof(double)) : NULL;
        if (ncore > 0 && (!occ_c || !p_sum || !xk || !yk)) {
            gbad = 1;
        } else {
            if (ncore > 0) {
                for (int64_t mu = 0; mu < n; mu++)
                    for (int i = 0; i < ncore; i++)
                        occ_c[mu * ncore + i] = C[mu * nmo + i];
                for (int64_t e = 0; e < nn; e++)
                    p_sum[e] = 0.5 * D_core[e] + D_act[e];
                gdft_df_half_mat(bl, w->dfb, nfit, n, ncore, occ_c, xk, nth);
            }
            for (int64_t P = 0; P < nfit; P++) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ncas, n, ncas, 1.0, g_cas + P * nc2, ncas, ca, ncas, 0.0, gn, n);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, ncas, 1.0, ca, ncas, gn, n, 0.0, ao, n);
                double *dst = wts_fit + P * nn;
                for (int64_t e = 0; e < nn; e++)
                    dst[e] = ao[e] + c_core[P] * (D_core[e] + D_act[e]) + c_act[P] * D_core[e];
                if (ncore > 0) {
                    const double *xp = xk + P * n * ncore;
                    double *yp = yk + P * n * ncore;
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, ncore, n, 1.0, p_sum, n, xp, ncore, 0.0, yp, ncore);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, ncore, 1.0, yp, ncore, occ_c, ncore, 0.0, ao, n);
                    for (int64_t a = 0; a < n; a++)
                        for (int64_t b = 0; b < n; b++)
                            dst[a * n + b] -= ao[a * n + b] + ao[b * n + a];
                }
            }
            if (ncore > 0)
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, n * ncore, -1.0, xk, n * ncore, yk, n * ncore, 1.0, m_fit, nfit);
            gbad |= gdft_df_grad_2e_raw(w, job, m, wts_fit, m_fit, 1.0, grad);
        }
    }
    gdft_arena_free(mk);
    return gbad ? -1 : 0;
}

static int cas_dispatch_solver(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int nelec_cas, int ncas,
    int na_cas, int nb_cas, double *e_tot, double *e_corr, double *grad) {
    int64_t nsa_est = 1, nsb_est = 1;
    const int ka = na_cas < ncas - na_cas ? na_cas : ncas - na_cas;
    const int kb = nb_cas < ncas - nb_cas ? nb_cas : ncas - nb_cas;
    for (int i = 1; i <= ka && nsa_est <= 1000000; i++)
        nsa_est = nsa_est * (ncas - ka + i) / i;
    for (int i = 1; i <= kb && nsb_est <= 1000000; i++)
        nsb_est = nsb_est * (ncas - kb + i) / i;
    if (job->cas_solver != 1 && job->cas_solver != 2 && ncas <= 12 && nsa_est * nsb_est <= 50000)
        return 1;
    if (job->cas_solver == 1 || (job->cas_solver == 0 && ncas <= 16)) {
        const gdft_dmrg_opts dopts = {
            .n_act_e = nelec_cas, .n_act_o = ncas, .max_bond = 64, .max_sweeps = 12,
            .tol = 1e-7, .svd_cut = 1e-10
        };
        gdft_dmrg_res dres = { 0 };
        const int st = grad ? gdft_dmrg_grad(w, job, m, &dopts, &dres, grad)
                            : gdft_dmrg_run(w, job, m, &dopts, &dres, NULL, NULL);
        if (st != 0)
            return -1;
        if (e_tot)
            *e_tot = dres.e_tot;
        if (e_corr)
            *e_corr = dres.e_tot;
        return 0;
    }
    if ((job->cas_solver == 2 || (job->cas_solver == 0 && ncas <= 60)) && !grad) {
        const gdft_shci_opts sopts = {
            .n_act_e = nelec_cas, .n_act_o = ncas, .eps1 = 1e-5, .eps2 = 1e-8,
            .max_dets = 65536, .max_iter = 12, .n_roots = 1
        };
        gdft_shci_res sres = { 0 };
        if (gdft_shci_run(w, job, m, &sopts, &sres, NULL, NULL) != 0)
            return -1;
        if (e_tot)
            *e_tot = sres.e_tot;
        if (e_corr)
            *e_corr = sres.e_tot;
        return 0;
    }
    return -1;
}

static void cas_build_hcore(const gdft_cint *ci, const gdft_mol *m, int64_t n, int nth,
    double *T_d, double *V_d, double *H_ao) {
    const int64_t nn = n * n, sh[2] = { 0, m->nbas };
    memset(T_d, 0, (size_t)nn * sizeof(double));
    memset(V_d, 0, (size_t)nn * sizeof(double));
    gdft_int_mat(ci->kin, 0, gdft_query_work(ci->kin, 2, m->atm, m->natm, m->bas, m->nbas, m->env), T_d,
        m->ao_offs, sh, sh, 1, 1, n, n, m->atm, m->natm, m->bas, m->nbas, m->env, nth);
    gdft_int_mat(ci->nuc, 0, gdft_query_work(ci->nuc, 2, m->atm, m->natm, m->bas, m->nbas, m->env), V_d,
        m->ao_offs, sh, sh, 1, 1, n, n, m->atm, m->natm, m->bas, m->nbas, m->env, nth);
    for (int64_t i = 0; i < nn; i++)
        H_ao[i] = T_d[i] + V_d[i];
}

int gdft_cas_run_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int mrci, double *e_tot, double *e_corr,
    double *grad) {
    if (!w->dfb || w->df.pack || m->nspin != 1)
        return -1;
    const gdft_blas *bl = job->bl;
    const gdft_cint *ci = job->ci;
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit, nn = n * n;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;
    const int nelec_cas = job->cas_elec > 0 ? job->cas_elec : (m->nelec >= 2 ? 2 : m->nelec);
    const int ncas = job->cas_orb > 0 ? job->cas_orb : (nmo >= 2 ? 2 : (int)nmo);
    const int ncore = (m->nelec - nelec_cas) / 2;
    const int na_cas = (nelec_cas + (job->smult > 1 ? job->smult - 1 : 0)) / 2;
    const int nb_cas = nelec_cas - na_cas;
    if (ncore < 0 || ncore + ncas > nmo || (mrci && ncas > CAS_MAXORB) || ncas > 60
        || na_cas < 0 || nb_cas < 0 || na_cas > ncas || nb_cas > ncas)
        return -1;

    if (!mrci) {
        const int disp = cas_dispatch_solver(w, job, m, nelec_cas, ncas, na_cas, nb_cas, e_tot, e_corr, grad);
        if (disp <= 0)
            return disp;
    }

    if (job->cas_nroot < 0)
        return -1;
    const int nroot = job->cas_nroot <= 1 ? 1 : job->cas_nroot;
    if (nroot > 1 && mrci)
        return -1;

    uint32_t astr[1 << CAS_MAXORB], bstr[1 << CAS_MAXORB];
    const int nsa = gen_strings(ncas, na_cas, astr, 1 << CAS_MAXORB);
    const int nsb = gen_strings(ncas, nb_cas, bstr, 1 << CAS_MAXORB);
    const int ndet = nsa * nsb;
    if (ndet <= 0 || ndet > CAS_MAXDET || nroot > ndet)
        return -1;

    GDFT_SPAN_STAGE(sp_run, "mc", "cas_run");
    const gdft_mark mk = gdft_arena_mark();
    const int64_t mm = nmo * nmo, nc2 = (int64_t)ncas * ncas, f_act = nfit * ncas;

    double *T_d = gdft_take((size_t)nn * sizeof(double));
    double *V_d = gdft_take((size_t)nn * sizeof(double));
    double *H_ao = gdft_take((size_t)nn * sizeof(double));
    double *C = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *C_best = gdft_take((size_t)(n * nmo) * sizeof(double));
    uint32_t *da = gdft_take((size_t)ndet * sizeof(uint32_t));
    uint32_t *db = gdft_take((size_t)ndet * sizeof(uint32_t));
    double *e_roots = gdft_take((size_t)nroot * sizeof(double));
    double *c_roots = gdft_take((size_t)nroot * (size_t)ndet * sizeof(double));
    double *bpq = gdft_take((size_t)(nfit * mm) * sizeof(double));
    double *b_cas = gdft_take((size_t)(nfit * nc2) * sizeof(double));
    double *b_act_rows = gdft_take((size_t)(f_act * nmo) * sizeof(double));
    double *g_cas = gdft_take((size_t)(nfit * nc2) * sizeof(double));
    double *g_cas_t = gdft_take((size_t)(ncas * f_act) * sizeof(double));
    double *eri_cas = gdft_take((size_t)(nc2 * nc2) * sizeof(double));
    double *fcore = gdft_take((size_t)mm * sizeof(double));
    double *fact = gdft_take((size_t)mm * sizeof(double));
    double *h_cas = gdft_take((size_t)nc2 * sizeof(double));
    double *rdm1 = gdft_take((size_t)nc2 * sizeof(double));
    double *rdm2 = gdft_take((size_t)(nc2 * nc2) * sizeof(double));
    double *D_core = gdft_take((size_t)nn * sizeof(double));
    double *D_act = gdft_take((size_t)nn * sizeof(double));
    double *F_ao = gdft_take((size_t)nn * sizeof(double));
    double *fgen = gdft_take((size_t)mm * sizeof(double));
    double *kmat = gdft_take((size_t)mm * sizeof(double));
    double *rot = gdft_take((size_t)mm * sizeof(double));
    double *cnew = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *r1t = nroot > 1 ? gdft_take((size_t)nc2 * sizeof(double)) : NULL;
    double *r2t = nroot > 1 ? gdft_take((size_t)(nc2 * nc2) * sizeof(double)) : NULL;
    if (!T_d || !V_d || !H_ao || !C || !C_best || !da || !db || !e_roots || !c_roots || !bpq || !b_cas
        || !b_act_rows || !g_cas || !g_cas_t || !eri_cas || !fcore || !fact || !h_cas || !rdm1 || !rdm2
        || !D_core || !D_act || !F_ao || !fgen || !kmat || !rot || !cnew || (nroot > 1 && (!r1t || !r2t))) {
        return gdft_arena_free(mk), -1;
    }

    cas_build_hcore(ci, m, n, nth, T_d, V_d, H_ao);
    memcpy(C, w->C_f, (size_t)(n * nmo) * sizeof(double));
    memcpy(C_best, C, (size_t)(n * nmo) * sizeof(double));
    const double enuc = gdft_enuc(m->natm, m->zval, m->xyz_d);

    for (int ia = 0; ia < nsa; ia++)
        for (int ib = 0; ib < nsb; ib++)
            da[ia * nsb + ib] = astr[ia], db[ia * nsb + ib] = bstr[ib];

    kh_table kh;
    if (kh_table_init(&kh, ncas, nsa, astr, nsb, bstr)) {
        return gdft_arena_free(mk), -1;
    }

    int nrot = 0;
    for (int64_t p = 0; p < ncore + ncas; p++) {
        const int64_t q0 = p < ncore ? ncore : ncore + ncas;
        nrot += (int)(nmo - q0);
    }
    const int nrot_sz = nrot > 0 ? nrot : 1;
    int *rot_p = gdft_take((size_t)nrot_sz * sizeof(int));
    int *rot_q = gdft_take((size_t)nrot_sz * sizeof(int));
    double *g_pack = gdft_take((size_t)nrot_sz * sizeof(double));
    double *hdiag_pack = gdft_take((size_t)nrot_sz * sizeof(double));
    double *kappa_pack = gdft_take((size_t)nrot_sz * sizeof(double));
    if (!rot_p || !rot_q || !g_pack || !hdiag_pack || !kappa_pack) {
        return gdft_arena_free(mk), -1;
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
    const int max_macro = mrci ? 1 : (job->cas_maxcyc > 0 ? job->cas_maxcyc : (job->cas_maxit > 0 ? job->cas_maxit : CAS_MAXIT));
    const double gtol = job->cas_conv > 0.0 ? job->cas_conv : _CAS_GTOL;
    int conv = 0;

    for (int it = 0; it < max_macro; it++) {
        const double t0_cas_core_fock = gdft_trc_on() ? gdft_trc_now() : 0.0;
        const double e_core = cas_build_core_fock(w, bl, n, nmo, nfit, ncore, nth, enuc, H_ao, C, D_core, F_ao, fcore);
        GDFT_INTERVAL("mc", "mc.cas_core_fock", t0_cas_core_fock, gdft_trc_now());

        const double t0_cas_df_bpq = gdft_trc_on() ? gdft_trc_now() : 0.0;
        if (gdft_df_bpq(bl, job, nfit, n, nmo, 0, nmo, w->dfb, C, bpq) != 0)
            return gdft_arena_free(mk), -1;
        for (int64_t P = 0; P < nfit; P++) {
            memcpy(b_act_rows + P * ncas * nmo, bpq + P * mm + (int64_t)ncore * nmo, (size_t)(ncas * nmo) * sizeof(double));
            for (int t = 0; t < ncas; t++)
                memcpy(b_cas + P * nc2 + (int64_t)t * ncas, bpq + (P * nmo + ncore + t) * nmo + ncore,
                    (size_t)ncas * sizeof(double));
        }
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nc2, nc2, nfit, 1.0, b_cas, nc2, b_cas, nc2, 0.0, eri_cas, nc2);
        for (int t = 0; t < ncas; t++)
            memcpy(h_cas + (int64_t)t * ncas, fcore + (int64_t)(ncore + t) * nmo + ncore, (size_t)ncas * sizeof(double));
        GDFT_INTERVAL("mc", "mc.cas_df_bpq", t0_cas_df_bpq, gdft_trc_now());

        const double t0_cas_ci_solve = gdft_trc_on() ? gdft_trc_now() : 0.0;
        const int ci_rc = kh_solve_ci_roots(bl, &kh, da, db, nroot, h_cas, eri_cas, e_roots, c_roots);
        GDFT_INTERVAL("mc", "mc.cas_ci_solve", t0_cas_ci_solve, gdft_trc_now());
        if (ci_rc)
            break;

        const double e_act = e_roots[nroot - 1];
        double sa_sum = 0.0;
        for (int s = 0; s < nroot; s++)
            sa_sum += e_roots[s];
        const double e_sa_act = sa_sum / (double)nroot;
        e_cas = e_core + e_act;
        e_obj = e_core + e_sa_act;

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
                break;
            }
            continue;
        }
        if (mrci || max_macro == 1)
            break;

        const double t0_cas_fgen = gdft_trc_on() ? gdft_trc_now() : 0.0;
        const int rdm_rc = (nroot == 1) ? kh_compute_rdm(bl, &kh, c_roots, rdm1, rdm2)
                                        : kh_sa_average_rdm(bl, &kh, nroot, c_roots, rdm1, rdm2, r1t, r2t);
        if (rdm_rc || cas_build_fgen(w, bl, n, nmo, nfit, ncore, ncas, nth, C, fcore, b_cas, b_act_rows,
                          rdm1, rdm2, D_act, fact, fgen, g_cas, g_cas_t)) {
            GDFT_INTERVAL("mc", "mc.cas_fgen", t0_cas_fgen, gdft_trc_now());
            break;
        }
        double gmax = 0.0;
        for (int r = 0; r < nrot; r++) {
            const int64_t p = rot_p[r], q = rot_q[r];
            const double g = 2.0 * (fgen[p * nmo + q] - fgen[q * nmo + p]);
            const double ag = fabs(g);
            if (!(ag <= gmax))
                gmax = ag;
            g_pack[r] = g;
            hdiag_pack[r] = fmax(fabs(rot_curv(fcore, fact, fgen, rdm1, nmo, ncore, ncas, p, q)), _CAS_DFLOOR);
        }
        GDFT_INTERVAL("mc", "mc.cas_fgen", t0_cas_fgen, gdft_trc_now());

        if (gmax < gtol) {
            if (e_obj_best < e_obj)
                e_cas = e_best;
            conv = 1;
            break;
        }

        const double t0_cas_ah_step = gdft_trc_on() ? gdft_trc_now() : 0.0;
        const int ah_rc = cas_ah_step(bl, nmo, ncore, ncas, nfit, bpq, b_act_rows, fcore, fact, fgen, rdm1, rdm2,
            g_cas_t, nrot, rot_p, rot_q, g_pack, hdiag_pack, h_trust, kappa_pack, &de_pred);
        GDFT_INTERVAL("mc", "mc.cas_ah_step", t0_cas_ah_step, gdft_trc_now());
        if (ah_rc)
            break;

        memset(kmat, 0, (size_t)mm * sizeof(double));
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
        return gdft_arena_free(mk), -1;
    }

    if (mrci)
        cas_run_mrci(w, job, m, ncore, ncas, enuc, H_ao, C, bpq, &e_cas, grad);
    else if (grad && cas_run_grad(w, job, m, &kh, da, db, ncore, ncas, nroot, nth, enuc, H_ao, C_best, grad)) {
        return gdft_arena_free(mk), -1;
    }

    *e_tot = e_cas;
    *e_corr = e_cas;
    gdft_arena_free(mk);
    return 0;
}
