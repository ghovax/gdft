/* Semistochastic / Heat-Bath Configuration Interaction (SHCI) active-space solver with Epstein-Nesbet PT2. */
#include "../priv.h"
#include "gdft/gdft_posthf.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_linalg.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    uint64_t a;
    uint64_t b;
} shci_det;

typedef struct {
    int r;
    int s;
    double val;
} shci_hb_entry;

static inline int popcnt64(uint64_t x) { return __builtin_popcountll(x); }
static inline int ctz64(uint64_t x) { return __builtin_ctzll(x); }

static inline uint64_t det_hash(uint64_t a, uint64_t b) {
    uint64_t h = a * 0x9e3779b97f4a7c15ULL ^ (b * 0xbf58476d1ce4e5b9ULL);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}

static inline double slater_phase64(uint64_t s, int pos) {
    const uint64_t mask = (pos > 0) ? ((1ULL << pos) - 1ULL) : 0ULL;
    return (popcnt64(s & mask) & 1) ? -1.0 : 1.0;
}

static double shci_h_elem(uint64_t ia, uint64_t ib, uint64_t ja, uint64_t jb, int norb,
    const double *h1, const double *g2) {
    const uint64_t xa = ia ^ ja, xb = ib ^ jb;
    const int da = popcnt64(xa) / 2, db = popcnt64(xb) / 2;
    const int diff = da + db;
    if (diff > 2)
        return 0.0;
    const int n2 = norb * norb;
    const int n3 = n2 * norb;
    if (diff == 0) {
        double e = 0.0;
        for (uint64_t t = ia; t; t &= t - 1) {
            const int p = ctz64(t);
            e += h1[p * norb + p];
            for (uint64_t u = t & (t - 1); u; u &= u - 1) {
                const int q = ctz64(u);
                e += g2[p * n3 + p * n2 + q * norb + q] - g2[p * n3 + q * n2 + q * norb + p];
            }
            for (uint64_t u = ib; u; u &= u - 1) {
                const int q = ctz64(u);
                e += g2[p * n3 + p * n2 + q * norb + q];
            }
        }
        for (uint64_t t = ib; t; t &= t - 1) {
            const int p = ctz64(t);
            e += h1[p * norb + p];
            for (uint64_t u = t & (t - 1); u; u &= u - 1) {
                const int q = ctz64(u);
                e += g2[p * n3 + p * n2 + q * norb + q] - g2[p * n3 + q * n2 + q * norb + p];
            }
        }
        return e;
    }
    if (diff == 1) {
        const uint64_t same = (da == 1) ? ia : ib;
        const uint64_t opp = (da == 1) ? ib : ia;
        const uint64_t x = (da == 1) ? xa : xb;
        const int p = ctz64(same & x);
        const int q = ctz64((~same) & x);
        const uint64_t tmp = same & ~(1ULL << p);
        const double ph = slater_phase64(same, p) * slater_phase64(tmp, q);
        double val = h1[p * norb + q];
        for (uint64_t t = tmp; t; t &= t - 1) {
            const int r = ctz64(t);
            val += g2[p * n3 + q * n2 + r * norb + r] - g2[p * n3 + r * n2 + r * norb + q];
        }
        for (uint64_t t = opp; t; t &= t - 1) {
            const int r = ctz64(t);
            val += g2[p * n3 + q * n2 + r * norb + r];
        }
        return ph * val;
    }
    if (da == 2) {
        const uint64_t rem = ia & xa, add = ja & xa;
        const int p = ctz64(rem);
        const int q = ctz64(rem & ~(1ULL << p));
        const int r = ctz64(add);
        const int s = ctz64(add & ~(1ULL << r));
        uint64_t t = ia;
        double ph = slater_phase64(t, p);
        t &= ~(1ULL << p);
        ph *= slater_phase64(t, q);
        t &= ~(1ULL << q);
        ph *= slater_phase64(t, r);
        t |= (1ULL << r);
        ph *= slater_phase64(t, s);
        return -ph * (g2[p * n3 + r * n2 + q * norb + s] - g2[p * n3 + s * n2 + q * norb + r]);
    }
    if (db == 2) {
        const uint64_t rem = ib & xb, add = jb & xb;
        const int p = ctz64(rem);
        const int q = ctz64(rem & ~(1ULL << p));
        const int r = ctz64(add);
        const int s = ctz64(add & ~(1ULL << r));
        uint64_t t = ib;
        double ph = slater_phase64(t, p);
        t &= ~(1ULL << p);
        ph *= slater_phase64(t, q);
        t &= ~(1ULL << q);
        ph *= slater_phase64(t, r);
        t |= (1ULL << r);
        ph *= slater_phase64(t, s);
        return -ph * (g2[p * n3 + r * n2 + q * norb + s] - g2[p * n3 + s * n2 + q * norb + r]);
    }
    /* da == 1 && db == 1 */
    const int p = ctz64(ia & xa);
    const int r = ctz64(ja & xa);
    const int q = ctz64(ib & xb);
    const int s = ctz64(jb & xb);
    const double pha = slater_phase64(ia, p) * slater_phase64(ia & ~(1ULL << p), r);
    const double phb = slater_phase64(ib, q) * slater_phase64(ib & ~(1ULL << q), s);
    return pha * phb * g2[p * n3 + r * n2 + q * norb + s];
}

static int shci_hb_cmp(const void *pa, const void *pb) {
    const double va = fabs(((const shci_hb_entry *)pa)->val);
    const double vb = fabs(((const shci_hb_entry *)pb)->val);
    return (vb > va) - (vb < va);
}

typedef struct {
    shci_det *keys;
    int64_t *vals;
    uint64_t mask;
    int64_t cap;
} shci_htab;

static void shci_htab_init(shci_htab *t, int64_t min_cap) {
    int64_t cap = 64;
    while (cap < min_cap * 2)
        cap <<= 1;
    t->cap = cap;
    t->mask = (uint64_t)(cap - 1);
    t->keys = gdft_take_zeros((size_t)cap * sizeof(shci_det));
    t->vals = gdft_take((size_t)cap * sizeof(int64_t));
    for (int64_t i = 0; i < cap; i++)
        t->vals[i] = -1;
}

static inline int64_t shci_htab_find(const shci_htab *t, uint64_t a, uint64_t b) {
    uint64_t idx = det_hash(a, b) & t->mask;
    while (t->vals[idx] >= 0) {
        if (t->keys[idx].a == a && t->keys[idx].b == b)
            return t->vals[idx];
        idx = (idx + 1) & t->mask;
    }
    return -1;
}

static inline int64_t shci_htab_insert(shci_htab *t, uint64_t a, uint64_t b, int64_t val) {
    uint64_t idx = det_hash(a, b) & t->mask;
    while (t->vals[idx] >= 0) {
        if (t->keys[idx].a == a && t->keys[idx].b == b)
            return t->vals[idx];
        idx = (idx + 1) & t->mask;
    }
    t->keys[idx].a = a;
    t->keys[idx].b = b;
    t->vals[idx] = val;
    return val;
}

static int shci_extract_active_ints(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    int ncore, int ncas, double *e_core_out, double *h1_out, double *g2_out) {
    const int64_t n = m->nao, nmo = w->nmo, nfit = w->df.nfit;
    const gdft_blas *bl = job->bl;
    const double *C = w->C;
    const gdft_mark mark = gdft_arena_mark();

    double *h_ao = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *h_kin = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *h_nuc = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    if (gdft_1e_mat(job, m, job->ci->kin, h_kin) != 0 || gdft_1e_mat(job, m, job->ci->nuc, h_nuc) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t i = 0; i < n * n; i++)
        h_ao[i] = h_kin[i] + h_nuc[i];

    /* Build core density D_core = 2 * C_core * C_core^T */
    double *d_core = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    if (ncore > 0) {
        double *c_core = gdft_take((size_t)(n * ncore) * sizeof(double));
        for (int64_t mu = 0; mu < n; mu++)
            for (int i = 0; i < ncore; i++)
                c_core[mu * ncore + i] = C[mu * nmo + i];
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, ncore, 2.0, c_core, ncore, c_core, ncore, 0.0, d_core, n);
    }

    /* Compute DF 3-index integrals B(nfit, n_sub, n_sub) for core + active MOs */
    const int64_t nsub = (int64_t)(ncore + ncas);
    double *c_sub = gdft_take((size_t)(n * nsub) * sizeof(double));
    for (int64_t mu = 0; mu < n; mu++)
        for (int64_t p = 0; p < nsub; p++)
            c_sub[mu * nsub + p] = C[mu * nmo + p];
    double *b_sub = gdft_take((size_t)(nfit * nsub * nsub) * sizeof(double));
    if (gdft_df_3idx(w, job, m, c_sub, nsub, c_sub, nsub, b_sub) != 0) {
        gdft_arena_free(mark);
        return -1;
    }

    /* Core Fock in MO basis: h1_mo[p, q] = (C_sub^T h_ao C_sub)[p, q] + sum_{c<ncore} (2(pq|cc) - (pc|cq)) */
    double *tmp = gdft_take((size_t)(n * nsub) * sizeof(double));
    double *h_sub = gdft_take((size_t)(nsub * nsub) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nsub, n, 1.0, h_ao, n, c_sub, nsub, 0.0, tmp, nsub);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nsub, nsub, n, 1.0, c_sub, nsub, tmp, nsub, 0.0, h_sub, nsub);

    double *j_aux = gdft_take_zeros((size_t)nfit * sizeof(double));
    for (int64_t P = 0; P < nfit; P++) {
        double s = 0.0;
        for (int c = 0; c < ncore; c++)
            s += b_sub[P * nsub * nsub + c * nsub + c];
        j_aux[P] = s;
    }

    double e_core = gdft_enuc(m->natm, m->zval, m->xyz_d);
    for (int c = 0; c < ncore; c++) {
        double fcc = h_sub[c * nsub + c];
        for (int64_t P = 0; P < nfit; P++) {
            fcc += 2.0 * b_sub[P * nsub * nsub + c * nsub + c] * j_aux[P];
            for (int d = 0; d < ncore; d++) {
                const double bcd = b_sub[P * nsub * nsub + c * nsub + d];
                fcc -= bcd * bcd;
            }
        }
        e_core += h_sub[c * nsub + c] + fcc;
    }
    *e_core_out = e_core;

    const int nth = (job->nthreads > 0) ? job->nthreads : 1;
    /* Active 1e integrals h1_eff(p, q) */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (ncas >= 4 && nth > 1)
#endif
    for (int p = 0; p < ncas; p++) {
        const int64_t pp = ncore + p;
        for (int q = 0; q < ncas; q++) {
            const int64_t qq = ncore + q;
            double v = h_sub[pp * nsub + qq];
            for (int64_t P = 0; P < nfit; P++) {
                const double *bp = b_sub + P * nsub * nsub;
                v += 2.0 * bp[pp * nsub + qq] * j_aux[P];
                for (int c = 0; c < ncore; c++)
                    v -= bp[pp * nsub + c] * bp[c * nsub + qq];
            }
            h1_out[p * ncas + q] = v;
        }
    }

    /* Active 2e integrals g2(p, q, r, s) = (pq|rs) = sum_P B^P_{pq} B^P_{rs} */
    const int64_t ncas2 = (int64_t)ncas * (int64_t)ncas;
    double *b_act = gdft_take((size_t)(nfit * ncas2) * sizeof(double));
    for (int64_t P = 0; P < nfit; P++) {
        const double *bp = b_sub + P * nsub * nsub;
        double *ba = b_act + P * ncas2;
        for (int p = 0; p < ncas; p++)
            for (int q = 0; q < ncas; q++)
                ba[p * ncas + q] = bp[(ncore + p) * nsub + (ncore + q)];
    }
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ncas2, ncas2, nfit, 1.0, b_act, ncas2, b_act, ncas2, 0.0, g2_out, ncas2);

    gdft_arena_free(mark);
    return 0;
}

static int shci_davidson(const gdft_blas *bl, int64_t ndet, const shci_det *dets, int norb,
    const double *h1, const double *g2, int nth, double *eval_out, double *evec_out) {
    if (nth < 1) nth = 1;
    if (ndet <= 0)
        return -1;
    if (ndet == 1) {
        *eval_out = shci_h_elem(dets[0].a, dets[0].b, dets[0].a, dets[0].b, norb, h1, g2);
        evec_out[0] = 1.0;
        return 0;
    }
    const gdft_mark mark = gdft_arena_mark();
    if (ndet <= 256) {
        double *hmat = gdft_take((size_t)(ndet * ndet) * sizeof(double));
        double *w = gdft_take((size_t)ndet * sizeof(double));
        for (int64_t i = 0; i < ndet; i++) {
            hmat[i * ndet + i] = shci_h_elem(dets[i].a, dets[i].b, dets[i].a, dets[i].b, norb, h1, g2);
            for (int64_t j = i + 1; j < ndet; j++) {
                const double v = shci_h_elem(dets[i].a, dets[i].b, dets[j].a, dets[j].b, norb, h1, g2);
                hmat[i * ndet + j] = v;
                hmat[j * ndet + i] = v;
            }
        }
        if (gdft_eigh(bl, ndet, hmat, w) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        *eval_out = w[0];
        memcpy(evec_out, hmat, (size_t)ndet * sizeof(double));
        gdft_arena_free(mark);
        return 0;
    }

    const int max_sub = 32;
    const int max_it = 60;
    double *diag = gdft_take((size_t)ndet * sizeof(double));
    int64_t best = 0;
    for (int64_t i = 0; i < ndet; i++) {
        diag[i] = shci_h_elem(dets[i].a, dets[i].b, dets[i].a, dets[i].b, norb, h1, g2);
        if (diag[i] < diag[best])
            best = i;
    }
    double *B = gdft_take_zeros((size_t)(max_sub * ndet) * sizeof(double));
    double *S = gdft_take_zeros((size_t)(max_sub * ndet) * sizeof(double));
    double *rvec = gdft_take((size_t)ndet * sizeof(double));
    double *cvec = gdft_take((size_t)ndet * sizeof(double));
    double hsub[32 * 32], wsub[32];

    /* Seed initial vector from existing evec_out if non-zero, else lowest diagonal determinant */
    double nrm0 = 0.0;
    for (int64_t i = 0; i < ndet; i++)
        nrm0 += evec_out[i] * evec_out[i];
    if (nrm0 > 1e-12) {
        const double inv = 1.0 / sqrt(nrm0);
        for (int64_t i = 0; i < ndet; i++)
            B[i] = evec_out[i] * inv;
    } else {
        B[best] = 1.0;
    }

    int ncur = 1, ndone = 0;
    double eval = diag[best];
    for (int it = 0; it < max_it; it++) {
        for (int k = ndone; k < ncur; k++) {
            const double *bk = B + (size_t)k * (size_t)ndet;
            double *sk = S + (size_t)k * (size_t)ndet;
            memset(sk, 0, (size_t)ndet * sizeof(double));
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) num_threads(nth) if (ndet >= 32 && nth > 1)
#endif
            for (int64_t i = 0; i < ndet; i++) {
                double acc = diag[i] * bk[i];
                const uint64_t ia = dets[i].a, ib = dets[i].b;
                for (int64_t j = 0; j < ndet; j++) {
                    if (i == j || fabs(bk[j]) < 1e-14)
                        continue;
                    if (popcnt64(ia ^ dets[j].a) + popcnt64(ib ^ dets[j].b) > 4)
                        continue;
                    acc += shci_h_elem(ia, ib, dets[j].a, dets[j].b, norb, h1, g2) * bk[j];
                }
                sk[i] = acc;
            }
        }
        ndone = ncur;
        for (int i = 0; i < ncur; i++)
            for (int j = i; j < ncur; j++) {
                double d = 0.0;
                const double *bi = B + (size_t)i * (size_t)ndet;
                const double *sj = S + (size_t)j * (size_t)ndet;
                for (int64_t q = 0; q < ndet; q++)
                    d += bi[q] * sj[q];
                hsub[i * ncur + j] = d;
                hsub[j * ncur + i] = d;
            }
        if (gdft_eigh(bl, ncur, hsub, wsub) != 0)
            break;
        eval = wsub[0];
        memset(cvec, 0, (size_t)ndet * sizeof(double));
        memset(rvec, 0, (size_t)ndet * sizeof(double));
        for (int k = 0; k < ncur; k++) {
            const double ck = hsub[k];
            const double *bk = B + (size_t)k * (size_t)ndet;
            const double *sk = S + (size_t)k * (size_t)ndet;
            for (int64_t q = 0; q < ndet; q++) {
                cvec[q] += ck * bk[q];
                rvec[q] += ck * sk[q];
            }
        }
        double rnorm2 = 0.0;
        for (int64_t q = 0; q < ndet; q++) {
            rvec[q] -= eval * cvec[q];
            rnorm2 += rvec[q] * rvec[q];
        }
        if (sqrt(rnorm2) < 1e-9)
            break;
        if (ncur >= max_sub) {
            memcpy(B, cvec, (size_t)ndet * sizeof(double));
            ncur = 1;
            ndone = 0;
            continue;
        }
        double *bnew = B + (size_t)ncur * (size_t)ndet;
        for (int64_t q = 0; q < ndet; q++) {
            double den = diag[q] - eval;
            if (fabs(den) < 1e-4)
                den = (den >= 0.0) ? 1e-4 : -1e-4;
            bnew[q] = -rvec[q] / den;
        }
        for (int k = 0; k < ncur; k++) {
            const double *bk = B + (size_t)k * (size_t)ndet;
            double d = 0.0;
            for (int64_t q = 0; q < ndet; q++)
                d += bk[q] * bnew[q];
            for (int64_t q = 0; q < ndet; q++)
                bnew[q] -= d * bk[q];
        }
        double nrm = 0.0;
        for (int64_t q = 0; q < ndet; q++)
            nrm += bnew[q] * bnew[q];
        if (nrm < 1e-18)
            break;
        const double inv = 1.0 / sqrt(nrm);
        for (int64_t q = 0; q < ndet; q++)
            bnew[q] *= inv;
        ncur++;
    }
    *eval_out = eval;
    memcpy(evec_out, cvec, (size_t)ndet * sizeof(double));
    gdft_arena_free(mark);
    return 0;
}

static void shci_compute_rdms(int64_t ndet, const shci_det *dets, int norb, const double *c,
    double *rdm1, double *rdm2) {
    const int n2 = norb * norb, n3 = n2 * norb;
    if (rdm1)
        memset(rdm1, 0, (size_t)n2 * sizeof(double));
    if (rdm2)
        memset(rdm2, 0, (size_t)(n2 * n2) * sizeof(double));
    for (int64_t i = 0; i < ndet; i++) {
        const double ci = c[i];
        if (fabs(ci) < 1e-14)
            continue;
        const uint64_t ia = dets[i].a, ib = dets[i].b;
        const double w = ci * ci;
        if (rdm1) {
            for (uint64_t t = ia; t; t &= t - 1) {
                const int p = ctz64(t);
                rdm1[p * norb + p] += w;
            }
            for (uint64_t t = ib; t; t &= t - 1) {
                const int p = ctz64(t);
                rdm1[p * norb + p] += w;
            }
        }
        if (rdm2) {
            for (uint64_t t = ia; t; t &= t - 1) {
                const int p = ctz64(t);
                for (uint64_t u = ia; u; u &= u - 1) {
                    const int q = ctz64(u);
                    if (p != q) {
                        rdm2[p * n3 + p * n2 + q * norb + q] += w;
                        rdm2[p * n3 + q * n2 + q * norb + p] -= w;
                    }
                }
                for (uint64_t u = ib; u; u &= u - 1) {
                    const int q = ctz64(u);
                    rdm2[p * n3 + p * n2 + q * norb + q] += w;
                    rdm2[q * n3 + q * n2 + p * norb + p] += w;
                }
            }
            for (uint64_t t = ib; t; t &= t - 1) {
                const int p = ctz64(t);
                for (uint64_t u = ib; u; u &= u - 1) {
                    const int q = ctz64(u);
                    if (p != q) {
                        rdm2[p * n3 + p * n2 + q * norb + q] += w;
                        rdm2[p * n3 + q * n2 + q * norb + p] -= w;
                    }
                }
            }
        }
        for (int64_t j = i + 1; j < ndet; j++) {
            const double cj = c[j];
            if (fabs(cj) < 1e-14)
                continue;
            const uint64_t ja = dets[j].a, jb = dets[j].b;
            const uint64_t xa = ia ^ ja, xb = ib ^ jb;
            const int da = popcnt64(xa) / 2, db = popcnt64(xb) / 2;
            const int diff = da + db;
            if (diff > 2)
                continue;
            const double cij = ci * cj;
            if (diff == 1) {
                const uint64_t same = (da == 1) ? ia : ib;
                const uint64_t opp = (da == 1) ? ib : ia;
                const uint64_t x = (da == 1) ? xa : xb;
                const int p = ctz64(same & x);
                const int q = ctz64((~same) & x);
                const uint64_t tmp = same & ~(1ULL << p);
                const double ph = slater_phase64(same, p) * slater_phase64(tmp, q) * cij;
                if (rdm1) {
                    rdm1[p * norb + q] += ph;
                    rdm1[q * norb + p] += ph;
                }
                if (rdm2) {
                    for (uint64_t t = tmp; t; t &= t - 1) {
                        const int r = ctz64(t);
                        rdm2[p * n3 + q * n2 + r * norb + r] += ph;
                        rdm2[q * n3 + p * n2 + r * norb + r] += ph;
                        rdm2[r * n3 + r * n2 + p * norb + q] += ph;
                        rdm2[r * n3 + r * n2 + q * norb + p] += ph;
                        rdm2[p * n3 + r * n2 + r * norb + q] -= ph;
                        rdm2[q * n3 + r * n2 + r * norb + p] -= ph;
                        rdm2[r * n3 + q * n2 + p * norb + r] -= ph;
                        rdm2[r * n3 + p * n2 + q * norb + r] -= ph;
                    }
                    for (uint64_t t = opp; t; t &= t - 1) {
                        const int r = ctz64(t);
                        rdm2[p * n3 + q * n2 + r * norb + r] += ph;
                        rdm2[q * n3 + p * n2 + r * norb + r] += ph;
                        rdm2[r * n3 + r * n2 + p * norb + q] += ph;
                        rdm2[r * n3 + r * n2 + q * norb + p] += ph;
                    }
                }
            } else if (rdm2) {
                if (da == 2 || db == 2) {
                    const uint64_t s0 = (da == 2) ? ia : ib;
                    const uint64_t s1 = (da == 2) ? ja : jb;
                    const uint64_t x = (da == 2) ? xa : xb;
                    const uint64_t rem = s0 & x, add = s1 & x;
                    const int p = ctz64(rem);
                    const int q = ctz64(rem & ~(1ULL << p));
                    const int r = ctz64(add);
                    const int s = ctz64(add & ~(1ULL << r));
                    uint64_t t = s0;
                    double ph = slater_phase64(t, p);
                    t &= ~(1ULL << p);
                    ph *= slater_phase64(t, q);
                    t &= ~(1ULL << q);
                    ph *= slater_phase64(t, r);
                    t |= (1ULL << r);
                    ph *= slater_phase64(t, s) * cij;
                    rdm2[p * n3 + r * n2 + q * norb + s] += ph;
                    rdm2[q * n3 + s * n2 + p * norb + r] += ph;
                    rdm2[r * n3 + p * n2 + s * norb + q] += ph;
                    rdm2[s * n3 + q * n2 + r * norb + p] += ph;
                    rdm2[p * n3 + s * n2 + q * norb + r] -= ph;
                    rdm2[q * n3 + r * n2 + p * norb + s] -= ph;
                    rdm2[s * n3 + p * n2 + r * norb + q] -= ph;
                    rdm2[r * n3 + q * n2 + s * norb + p] -= ph;
                } else {
                    const int p = ctz64(ia & xa), r = ctz64(ja & xa);
                    const int q = ctz64(ib & xb), s = ctz64(jb & xb);
                    const double ph = slater_phase64(ia, p) * slater_phase64(ia & ~(1ULL << p), r)
                        * slater_phase64(ib, q) * slater_phase64(ib & ~(1ULL << q), s) * cij;
                    rdm2[p * n3 + r * n2 + q * norb + s] += ph;
                    rdm2[q * n3 + s * n2 + p * norb + r] += ph;
                    rdm2[r * n3 + p * n2 + s * norb + q] += ph;
                    rdm2[s * n3 + q * n2 + r * norb + p] += ph;
                }
            }
        }
    }
}

int gdft_shci_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_shci_opts *opts, gdft_shci_res *res, double *rdm1_out, double *rdm2_out) {
    if (!w || !job || !m || !opts || !res || opts->n_act_o <= 0 || opts->n_act_o > 60)
        return -1;
    const int ncas = opts->n_act_o;
    const int nele = opts->n_act_e;
    const int mult = ((job->smult > 0 ? job->smult : 1) > 0) ? (job->smult > 0 ? job->smult : 1) : 1;
    const int n_a = (nele + (mult - 1)) / 2;
    const int n_b = nele - n_a;
    const int ncore = (m->nelec - nele) / 2;
    if (ncore < 0 || n_a < 0 || n_b < 0 || n_a > ncas || n_b > ncas || ncore + ncas > w->nmo)
        return -1;

    const int nth = (job->nthreads > 0) ? job->nthreads : 1;
    const double eps1 = (opts->eps1 > 0.0) ? opts->eps1 : 1e-5;
    const double eps2 = (opts->eps2 > 0.0) ? opts->eps2 : 1e-8;
    const int max_dets = (opts->max_dets > 0) ? opts->max_dets : 65536;
    const int max_iter = (opts->max_iter > 0) ? opts->max_iter : 12;

    const gdft_mark mark = gdft_arena_mark();
    const int n2 = ncas * ncas, n4 = n2 * n2;
    double *h1 = gdft_take((size_t)n2 * sizeof(double));
    double *g2 = gdft_take((size_t)n4 * sizeof(double));
    double e_core = 0.0;
    if (shci_extract_active_ints(w, job, m, ncore, ncas, &e_core, h1, g2) != 0) {
        gdft_arena_free(mark);
        return -1;
    }

    /* Pre-sort opposite-spin and same-spin double excitation heat-bath tables */
    const int n_pairs = ncas * ncas;
    shci_hb_entry *hb_os = gdft_take((size_t)(n_pairs * n_pairs) * sizeof(shci_hb_entry));
    shci_hb_entry *hb_ss = gdft_take((size_t)(n_pairs * n_pairs) * sizeof(shci_hb_entry));
    int *hb_os_cnt = gdft_take_zeros((size_t)n_pairs * sizeof(int));
    int *hb_ss_cnt = gdft_take_zeros((size_t)n_pairs * sizeof(int));
    const int n3 = n2 * ncas;
    for (int p = 0; p < ncas; p++) {
        for (int q = 0; q < ncas; q++) {
            const int pq = p * ncas + q;
            shci_hb_entry *os_row = hb_os + (size_t)pq * (size_t)n_pairs;
            shci_hb_entry *ss_row = hb_ss + (size_t)pq * (size_t)n_pairs;
            int nos = 0, nss = 0;
            for (int r = 0; r < ncas; r++) {
                for (int s = 0; s < ncas; s++) {
                    const double vos = g2[p * n3 + r * n2 + q * ncas + s];
                    if (fabs(vos) > 1e-14) {
                        os_row[nos].r = r;
                        os_row[nos].s = s;
                        os_row[nos].val = vos;
                        nos++;
                    }
                    if (p < q && r < s) {
                        const double vss = vos - g2[p * n3 + s * n2 + q * ncas + r];
                        if (fabs(vss) > 1e-14) {
                            ss_row[nss].r = r;
                            ss_row[nss].s = s;
                            ss_row[nss].val = vss;
                            nss++;
                        }
                    }
                }
            }
            qsort(os_row, (size_t)nos, sizeof(shci_hb_entry), shci_hb_cmp);
            qsort(ss_row, (size_t)nss, sizeof(shci_hb_entry), shci_hb_cmp);
            hb_os_cnt[pq] = nos;
            hb_ss_cnt[pq] = nss;
        }
    }

    shci_det *dets = gdft_take((size_t)max_dets * sizeof(shci_det));
    double *cvec = gdft_take_zeros((size_t)max_dets * sizeof(double));
    shci_htab vtab;
    shci_htab_init(&vtab, max_dets);

    const uint64_t hf_a = (n_a > 0) ? ((1ULL << n_a) - 1ULL) : 0ULL;
    const uint64_t hf_b = (n_b > 0) ? ((1ULL << n_b) - 1ULL) : 0ULL;
    dets[0].a = hf_a;
    dets[0].b = hf_b;
    shci_htab_insert(&vtab, hf_a, hf_b, 0);
    cvec[0] = 1.0;
    int64_t ndet = 1;
    double e_var_act = 0.0;

    for (int iter = 0; iter < max_iter; iter++) {
        if (shci_davidson(job->bl, ndet, dets, ncas, h1, g2, nth, &e_var_act, cvec) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        const int64_t prev_ndet = ndet;
        for (int64_t idx = 0; idx < prev_ndet && ndet < max_dets; idx++) {
            const double ci = fabs(cvec[idx]);
            if (ci < 1e-12)
                continue;
            const uint64_t da = dets[idx].a, db = dets[idx].b;
            const uint64_t mask_all = (1ULL << ncas) - 1ULL;
            const uint64_t va = (~da) & mask_all, vb = (~db) & mask_all;

            /* Singles alpha & beta */
            for (uint64_t t = da; t && ndet < max_dets; t &= t - 1) {
                const int p = ctz64(t);
                for (uint64_t u = va; u && ndet < max_dets; u &= u - 1) {
                    const int r = ctz64(u);
                    const uint64_t na = (da & ~(1ULL << p)) | (1ULL << r);
                    if (shci_htab_find(&vtab, na, db) < 0) {
                        if (fabs(shci_h_elem(da, db, na, db, ncas, h1, g2)) * ci >= eps1) {
                            dets[ndet].a = na;
                            dets[ndet].b = db;
                            shci_htab_insert(&vtab, na, db, ndet);
                            cvec[ndet++] = 0.0;
                        }
                    }
                }
            }
            for (uint64_t t = db; t && ndet < max_dets; t &= t - 1) {
                const int p = ctz64(t);
                for (uint64_t u = vb; u && ndet < max_dets; u &= u - 1) {
                    const int r = ctz64(u);
                    const uint64_t nb = (db & ~(1ULL << p)) | (1ULL << r);
                    if (shci_htab_find(&vtab, da, nb) < 0) {
                        if (fabs(shci_h_elem(da, db, da, nb, ncas, h1, g2)) * ci >= eps1) {
                            dets[ndet].a = da;
                            dets[ndet].b = nb;
                            shci_htab_insert(&vtab, da, nb, ndet);
                            cvec[ndet++] = 0.0;
                        }
                    }
                }
            }
            /* Heat-bath opposite-spin doubles */
            for (uint64_t ta = da; ta && ndet < max_dets; ta &= ta - 1) {
                const int p = ctz64(ta);
                for (uint64_t tb = db; tb && ndet < max_dets; tb &= tb - 1) {
                    const int q = ctz64(tb);
                    const int pq = p * ncas + q;
                    const shci_hb_entry *row = hb_os + (size_t)pq * (size_t)n_pairs;
                    const int cnt = hb_os_cnt[pq];
                    for (int e = 0; e < cnt && ndet < max_dets; e++) {
                        if (fabs(row[e].val) * ci < eps1)
                            break;
                        const int r = row[e].r, s = row[e].s;
                        if ((da & (1ULL << r)) || (db & (1ULL << s)))
                            continue;
                        const uint64_t na = (da & ~(1ULL << p)) | (1ULL << r);
                        const uint64_t nb = (db & ~(1ULL << q)) | (1ULL << s);
                        if (shci_htab_find(&vtab, na, nb) < 0) {
                            dets[ndet].a = na;
                            dets[ndet].b = nb;
                            shci_htab_insert(&vtab, na, nb, ndet);
                            cvec[ndet++] = 0.0;
                        }
                    }
                }
            }
            /* Heat-bath same-spin alpha-alpha & beta-beta doubles */
            for (int spin = 0; spin < 2 && ndet < max_dets; spin++) {
                const uint64_t sdet = (spin == 0) ? da : db;
                for (uint64_t t1 = sdet; t1 && ndet < max_dets; t1 &= t1 - 1) {
                    const int p = ctz64(t1);
                    for (uint64_t t2 = t1 & (t1 - 1); t2 && ndet < max_dets; t2 &= t2 - 1) {
                        const int q = ctz64(t2);
                        const int pq = p * ncas + q;
                        const shci_hb_entry *row = hb_ss + (size_t)pq * (size_t)n_pairs;
                        const int cnt = hb_ss_cnt[pq];
                        for (int e = 0; e < cnt && ndet < max_dets; e++) {
                            if (fabs(row[e].val) * ci < eps1)
                                break;
                            const int r = row[e].r, s = row[e].s;
                            if ((sdet & (1ULL << r)) || (sdet & (1ULL << s)))
                                continue;
                            const uint64_t nsd = (sdet & ~(1ULL << p) & ~(1ULL << q)) | (1ULL << r) | (1ULL << s);
                            const uint64_t na = (spin == 0) ? nsd : da;
                            const uint64_t nb = (spin == 0) ? db : nsd;
                            if (shci_htab_find(&vtab, na, nb) < 0) {
                                dets[ndet].a = na;
                                dets[ndet].b = nb;
                                shci_htab_insert(&vtab, na, nb, ndet);
                                cvec[ndet++] = 0.0;
                            }
                        }
                    }
                }
            }
        }
        if (ndet == prev_ndet)
            break;
    }
    if (shci_davidson(job->bl, ndet, dets, ncas, h1, g2, nth, &e_var_act, cvec) != 0) {
        gdft_arena_free(mark);
        return -1;
    }

    /* Deterministic Heat-Bath Epstein-Nesbet PT2 correction */
    const int64_t pt2_cap = (max_dets < 131072) ? 131072 : max_dets;
    shci_htab ptab;
    shci_htab_init(&ptab, pt2_cap);
    shci_det *pt_dets = gdft_take((size_t)pt2_cap * sizeof(shci_det));
    double *pt_num = gdft_take_zeros((size_t)pt2_cap * sizeof(double));
    int64_t n_pt2 = 0;

    for (int64_t idx = 0; idx < ndet; idx++) {
        const double ci = cvec[idx];
        const double aci = fabs(ci);
        if (aci < 1e-12)
            continue;
        const uint64_t da = dets[idx].a, db = dets[idx].b;
        const uint64_t mask_all = (1ULL << ncas) - 1ULL;
        const uint64_t va = (~da) & mask_all, vb = (~db) & mask_all;

        for (uint64_t t = da; t; t &= t - 1) {
            const int p = ctz64(t);
            for (uint64_t u = va; u; u &= u - 1) {
                const int r = ctz64(u);
                const uint64_t na = (da & ~(1ULL << p)) | (1ULL << r);
                if (shci_htab_find(&vtab, na, db) >= 0)
                    continue;
                const double hval = shci_h_elem(da, db, na, db, ncas, h1, g2);
                if (fabs(hval) * aci < eps2)
                    continue;
                int64_t pid = shci_htab_find(&ptab, na, db);
                if (pid < 0 && n_pt2 < pt2_cap) {
                    pid = n_pt2++;
                    pt_dets[pid].a = na;
                    pt_dets[pid].b = db;
                    shci_htab_insert(&ptab, na, db, pid);
                }
                if (pid >= 0)
                    pt_num[pid] += hval * ci;
            }
        }
        for (uint64_t t = db; t; t &= t - 1) {
            const int p = ctz64(t);
            for (uint64_t u = vb; u; u &= u - 1) {
                const int r = ctz64(u);
                const uint64_t nb = (db & ~(1ULL << p)) | (1ULL << r);
                if (shci_htab_find(&vtab, da, nb) >= 0)
                    continue;
                const double hval = shci_h_elem(da, db, da, nb, ncas, h1, g2);
                if (fabs(hval) * aci < eps2)
                    continue;
                int64_t pid = shci_htab_find(&ptab, da, nb);
                if (pid < 0 && n_pt2 < pt2_cap) {
                    pid = n_pt2++;
                    pt_dets[pid].a = da;
                    pt_dets[pid].b = nb;
                    shci_htab_insert(&ptab, da, nb, pid);
                }
                if (pid >= 0)
                    pt_num[pid] += hval * ci;
            }
        }
        for (uint64_t ta = da; ta; ta &= ta - 1) {
            const int p = ctz64(ta);
            for (uint64_t tb = db; tb; tb &= tb - 1) {
                const int q = ctz64(tb);
                const int pq = p * ncas + q;
                const shci_hb_entry *row = hb_os + (size_t)pq * (size_t)n_pairs;
                const int cnt = hb_os_cnt[pq];
                for (int e = 0; e < cnt; e++) {
                    if (fabs(row[e].val) * aci < eps2)
                        break;
                    const int r = row[e].r, s = row[e].s;
                    if ((da & (1ULL << r)) || (db & (1ULL << s)))
                        continue;
                    const uint64_t na = (da & ~(1ULL << p)) | (1ULL << r);
                    const uint64_t nb = (db & ~(1ULL << q)) | (1ULL << s);
                    if (shci_htab_find(&vtab, na, nb) >= 0)
                        continue;
                    const double hval = shci_h_elem(da, db, na, nb, ncas, h1, g2);
                    int64_t pid = shci_htab_find(&ptab, na, nb);
                    if (pid < 0 && n_pt2 < pt2_cap) {
                        pid = n_pt2++;
                        pt_dets[pid].a = na;
                        pt_dets[pid].b = nb;
                        shci_htab_insert(&ptab, na, nb, pid);
                    }
                    if (pid >= 0)
                        pt_num[pid] += hval * ci;
                }
            }
        }
        for (int spin = 0; spin < 2; spin++) {
            const uint64_t sdet = (spin == 0) ? da : db;
            for (uint64_t t1 = sdet; t1; t1 &= t1 - 1) {
                const int p = ctz64(t1);
                for (uint64_t t2 = t1 & (t1 - 1); t2; t2 &= t2 - 1) {
                    const int q = ctz64(t2);
                    const int pq = p * ncas + q;
                    const shci_hb_entry *row = hb_ss + (size_t)pq * (size_t)n_pairs;
                    const int cnt = hb_ss_cnt[pq];
                    for (int e = 0; e < cnt; e++) {
                        if (fabs(row[e].val) * aci < eps2)
                            break;
                        const int r = row[e].r, s = row[e].s;
                        if ((sdet & (1ULL << r)) || (sdet & (1ULL << s)))
                            continue;
                        const uint64_t nsd = (sdet & ~(1ULL << p) & ~(1ULL << q)) | (1ULL << r) | (1ULL << s);
                        const uint64_t na = (spin == 0) ? nsd : da;
                        const uint64_t nb = (spin == 0) ? db : nsd;
                        if (shci_htab_find(&vtab, na, nb) >= 0)
                            continue;
                        const double hval = shci_h_elem(da, db, na, nb, ncas, h1, g2);
                        int64_t pid = shci_htab_find(&ptab, na, nb);
                        if (pid < 0 && n_pt2 < pt2_cap) {
                            pid = n_pt2++;
                            pt_dets[pid].a = na;
                            pt_dets[pid].b = nb;
                            shci_htab_insert(&ptab, na, nb, pid);
                        }
                        if (pid >= 0)
                            pt_num[pid] += hval * ci;
                    }
                }
            }
        }
    }

    double e_pt2 = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : e_pt2) num_threads(nth) if (n_pt2 >= 64 && nth > 1)
#endif
    for (int64_t k = 0; k < n_pt2; k++) {
        const double haa = shci_h_elem(pt_dets[k].a, pt_dets[k].b, pt_dets[k].a, pt_dets[k].b, ncas, h1, g2);
        const double den = e_var_act - haa;
        if (fabs(den) > 1e-12)
            e_pt2 += (pt_num[k] * pt_num[k]) / den;
    }

    if (rdm1_out || rdm2_out)
        shci_compute_rdms(ndet, dets, ncas, cvec, rdm1_out, rdm2_out);

    res->e_var = e_core + e_var_act;
    res->e_pt2 = e_pt2;
    res->e_tot = res->e_var + e_pt2;
    res->n_dets = ndet;
    res->n_pt2_dets = n_pt2;
    gdft_arena_free(mark);
    return 0;
}
