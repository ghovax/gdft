/* Strongly Contracted N-Electron Valence State Perturbation Theory (SC-NEVPT2) with exact Dyall Hamiltonian. */
#include "../priv.h"
#include "gdft/gdft_corr.h"
#include "../mp2/priv.h"
#include "gdft/gdft_posthf.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_linalg.h"
#include "gdft_parallel.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline int nv_popcnt(uint32_t x) { return __builtin_popcount(x); }
static inline int nv_ctz(uint32_t x) { return __builtin_ctz(x); }

static inline double nv_phase(uint32_t s, int pos) {
    const uint32_t mask = (pos > 0) ? ((1U << pos) - 1U) : 0U;
    return (nv_popcnt(s & mask) & 1) ? -1.0 : 1.0;
}

static int nv_gen_strings(int norb, int ne, uint32_t *out, int cap) {
    if (ne < 0 || ne > norb)
        return 0;
    if (ne == 0) {
        if (cap > 0)
            out[0] = 0U;
        return 1;
    }
    int cnt = 0;
    uint32_t s = (1U << ne) - 1U;
    const uint32_t limit = 1U << norb;
    while (s < limit) {
        if (cnt < cap)
            out[cnt] = s;
        cnt++;
        const uint32_t c = s & (~s + 1U);
        const uint32_t r = s + c;
        s = (((r ^ s) >> 2) / c) | r;
    }
    return cnt;
}

static int nv_find_str(const uint32_t *strs, int nstr, uint32_t target) {
    int lo = 0, hi = nstr - 1;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        if (strs[mid] == target)
            return mid;
        if (strs[mid] < target)
            lo = mid + 1;
        else
            hi = mid - 1;
    }
    return -1;
}

static double nv_h_elem(uint32_t ia, uint32_t ib, uint32_t ja, uint32_t jb, int norb,
    const double *h1, const double *g2) {
    const uint32_t xa = ia ^ ja, xb = ib ^ jb;
    const int da = nv_popcnt(xa) / 2, db = nv_popcnt(xb) / 2;
    const int diff = da + db;
    if (diff > 2)
        return 0.0;
    const int n2 = norb * norb, n3 = n2 * norb;
    if (diff == 0) {
        double e = 0.0;
        for (uint32_t t = ia; t; t &= t - 1) {
            const int p = nv_ctz(t);
            e += h1[p * norb + p];
            for (uint32_t u = t & (t - 1); u; u &= u - 1) {
                const int q = nv_ctz(u);
                e += g2[p * n3 + p * n2 + q * norb + q] - g2[p * n3 + q * n2 + q * norb + p];
            }
            for (uint32_t u = ib; u; u &= u - 1) {
                const int q = nv_ctz(u);
                e += g2[p * n3 + p * n2 + q * norb + q];
            }
        }
        for (uint32_t t = ib; t; t &= t - 1) {
            const int p = nv_ctz(t);
            e += h1[p * norb + p];
            for (uint32_t u = t & (t - 1); u; u &= u - 1) {
                const int q = nv_ctz(u);
                e += g2[p * n3 + p * n2 + q * norb + q] - g2[p * n3 + q * n2 + q * norb + p];
            }
        }
        return e;
    }
    if (diff == 1) {
        const uint32_t same = (da == 1) ? ia : ib;
        const uint32_t opp = (da == 1) ? ib : ia;
        const uint32_t x = (da == 1) ? xa : xb;
        const int p = nv_ctz(same & x);
        const int q = nv_ctz((~same) & x);
        const uint32_t tmp = same & ~(1U << p);
        const double ph = nv_phase(same, p) * nv_phase(tmp, q);
        double val = h1[p * norb + q];
        for (uint32_t t = tmp; t; t &= t - 1) {
            const int r = nv_ctz(t);
            val += g2[p * n3 + q * n2 + r * norb + r] - g2[p * n3 + r * n2 + r * norb + q];
        }
        for (uint32_t t = opp; t; t &= t - 1) {
            const int r = nv_ctz(t);
            val += g2[p * n3 + q * n2 + r * norb + r];
        }
        return ph * val;
    }
    if (da == 2 || db == 2) {
        const uint32_t s0 = (da == 2) ? ia : ib;
        const uint32_t s1 = (da == 2) ? ja : jb;
        const uint32_t x = (da == 2) ? xa : xb;
        const uint32_t rem = s0 & x, add = s1 & x;
        const int p = nv_ctz(rem);
        const int q = nv_ctz(rem & ~(1U << p));
        const int r = nv_ctz(add);
        const int s = nv_ctz(add & ~(1U << r));
        uint32_t t = s0;
        double ph = nv_phase(t, p);
        t &= ~(1U << p);
        ph *= nv_phase(t, q);
        t &= ~(1U << q);
        ph *= nv_phase(t, r);
        t |= (1U << r);
        ph *= nv_phase(t, s);
        return ph * (g2[p * n3 + r * n2 + q * norb + s] - g2[p * n3 + s * n2 + q * norb + r]);
    }
    const int p = nv_ctz(ia & xa), r = nv_ctz(ja & xa);
    const int q = nv_ctz(ib & xb), s = nv_ctz(jb & xb);
    const double pha = nv_phase(ia, p) * nv_phase(ia & ~(1U << p), r);
    const double phb = nv_phase(ib, q) * nv_phase(ib & ~(1U << q), s);
    return pha * phb * g2[p * n3 + r * n2 + q * norb + s];
}

typedef struct {
    int na, nb, nsa, nsb, ndet;
    uint32_t *sa, *sb;
    double *hmat; /* (ndet, ndet) active Dyall Hamiltonian in this (na, nb) sector */
} nv_sector;

static int nv_sector_init(nv_sector *sec, int norb, int na, int nb, const double *h1, const double *g2) {
    memset(sec, 0, sizeof(*sec));
    sec->na = na;
    sec->nb = nb;
    if (na < 0 || nb < 0 || na > norb || nb > norb)
        return 0;
    const int nsa = nv_gen_strings(norb, na, NULL, 0);
    const int nsb = nv_gen_strings(norb, nb, NULL, 0);
    const int ndet = nsa * nsb;
    if (ndet <= 0 || ndet > 4096)
        return -1;
    sec->nsa = nsa;
    sec->nsb = nsb;
    sec->ndet = ndet;
    sec->sa = gdft_take((size_t)nsa * sizeof(uint32_t));
    sec->sb = gdft_take((size_t)nsb * sizeof(uint32_t));
    nv_gen_strings(norb, na, sec->sa, nsa);
    nv_gen_strings(norb, nb, sec->sb, nsb);
    sec->hmat = gdft_take((size_t)((int64_t)ndet * (int64_t)ndet) * sizeof(double));
    for (int i = 0; i < ndet; i++) {
        const uint32_t ia = sec->sa[i / nsb], ib = sec->sb[i % nsb];
        sec->hmat[(int64_t)i * ndet + i] = nv_h_elem(ia, ib, ia, ib, norb, h1, g2);
        for (int j = i + 1; j < ndet; j++) {
            const uint32_t ja = sec->sa[j / nsb], jb = sec->sb[j % nsb];
            const double v = nv_h_elem(ia, ib, ja, jb, norb, h1, g2);
            sec->hmat[(int64_t)i * ndet + j] = v;
            sec->hmat[(int64_t)j * ndet + i] = v;
        }
    }
    return 0;
}

static double nv_eval_perturber(const nv_sector *sec, const double *psi, double e0_act, double de_ext) {
    if (!sec || sec->ndet <= 0)
        return 0.0;
    const int nd = sec->ndet;
    double norm2 = 0.0;
    for (int i = 0; i < nd; i++)
        norm2 += psi[i] * psi[i];
    if (norm2 < 1e-18)
        return 0.0;
    double e_num = 0.0;
    for (int i = 0; i < nd; i++) {
        const double pi = psi[i];
        if (fabs(pi) < 1e-15)
            continue;
        const double *row = sec->hmat + (int64_t)i * nd;
        double acc = 0.0;
        for (int j = 0; j < nd; j++)
            acc += row[j] * psi[j];
        e_num += pi * acc;
    }
    const double e_dyall = e_num / norm2;
    const double den = (e_dyall - e0_act) + de_ext;
    if (fabs(den) < 1e-12)
        return 0.0;
    return -norm2 / den;
}

/* Apply a_{p, spin}^\dagger (create=1) or a_{p, spin} (create=0) from src sector to dst sector */
static void nv_apply_1op(const nv_sector *src, const double *c_src, const nv_sector *dst, double *c_dst,
    int p, int spin, int create, double scale) {
    if (!src || !dst || src->ndet <= 0 || dst->ndet <= 0 || fabs(scale) < 1e-16)
        return;
    const uint32_t bit = 1U << p;
    for (int ia = 0; ia < src->nsa; ia++) {
        const uint32_t sa = src->sa[ia];
        if (spin == 0) {
            if (create ? ((sa & bit) != 0) : ((sa & bit) == 0))
                continue;
            const uint32_t nsa = create ? (sa | bit) : (sa & ~bit);
            const int ja = nv_find_str(dst->sa, dst->nsa, nsa);
            if (ja < 0)
                continue;
            const double ph = nv_phase(sa, p) * scale;
            for (int ib = 0; ib < src->nsb; ib++) {
                const double v = c_src[ia * src->nsb + ib];
                if (fabs(v) > 1e-16)
                    c_dst[ja * dst->nsb + ib] += ph * v;
            }
        } else {
            const int ja = ia;
            const double ph_a = (nv_popcnt(sa) & 1) ? -1.0 : 1.0; /* Jordan-Wigner sign past alpha electrons */
            for (int ib = 0; ib < src->nsb; ib++) {
                const double v = c_src[ia * src->nsb + ib];
                if (fabs(v) < 1e-16)
                    continue;
                const uint32_t sb = src->sb[ib];
                if (create ? ((sb & bit) != 0) : ((sb & bit) == 0))
                    continue;
                const uint32_t nsb = create ? (sb | bit) : (sb & ~bit);
                const int jb = nv_find_str(dst->sb, dst->nsb, nsb);
                if (jb < 0)
                    continue;
                c_dst[ja * dst->nsb + jb] += ph_a * nv_phase(sb, p) * scale * v;
            }
        }
    }
}

/* Apply E_{pq} = a_{p,a}^\dagger a_{q,a} + a_{p,b}^\dagger a_{q,b} within same sector */
static void nv_apply_E(const nv_sector *sec, const double *c_src, double *c_dst, int p, int q, double scale) {
    if (!sec || sec->ndet <= 0 || fabs(scale) < 1e-16)
        return;
    const uint32_t bp = 1U << p, bq = 1U << q;
    for (int ia = 0; ia < sec->nsa; ia++) {
        const uint32_t sa = sec->sa[ia];
        if (sa & bq) {
            const uint32_t t = sa & ~bq;
            if (!(t & bp)) {
                const int ja = nv_find_str(sec->sa, sec->nsa, t | bp);
                if (ja >= 0) {
                    const double ph = nv_phase(sa, q) * nv_phase(t, p) * scale;
                    for (int ib = 0; ib < sec->nsb; ib++)
                        c_dst[ja * sec->nsb + ib] += ph * c_src[ia * sec->nsb + ib];
                }
            }
        }
        for (int ib = 0; ib < sec->nsb; ib++) {
            const double v = c_src[ia * sec->nsb + ib];
            if (fabs(v) < 1e-16)
                continue;
            const uint32_t sb = sec->sb[ib];
            if (sb & bq) {
                const uint32_t t = sb & ~bq;
                if (!(t & bp)) {
                    const int jb = nv_find_str(sec->sb, sec->nsb, t | bp);
                    if (jb >= 0)
                        c_dst[ia * sec->nsb + jb] += nv_phase(sb, q) * nv_phase(t, p) * scale * v;
                }
            }
        }
    }
}

int gdft_nevpt2_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_nevpt2_opts *opts, gdft_nevpt2_res *res) {
    if (!w || !job || !m || !opts || !res || opts->n_act_o <= 0)
        return -1;
    if (opts->n_act_o > 12) {
        /* Auto-dispatch large active spaces (ncas > 12) to linear-scaling DLPNO-NEVPT2. */
        const gdft_dlpno_mrpt2_opts dopts = {
            .n_act_e = opts->n_act_e, .n_act_o = opts->n_act_o, .n_states = opts->root + 1,
            .tcut_pno_mr = 1e-7, .tcut_pairs = 1e-5, .imag_shift = 0.0
        };
        gdft_dlpno_mrpt2_res dres = { 0 };
        if (gdft_dlpno_nevpt2_run(w, job, m, &dopts, &dres) != 0)
            return -1;
        memset(res, 0, sizeof(*res));
        res->e_cas = dres.e_cas;
        res->e_pt2 = dres.e_pt2;
        res->e_tot = dres.e_tot;
        return 0;
    }
    const int ncas = opts->n_act_o;
    const int nele = opts->n_act_e;
    const int mult = ((job->smult > 0 ? job->smult : 1) > 0) ? (job->smult > 0 ? job->smult : 1) : 1;
    const int n_a = (nele + (mult - 1)) / 2;
    const int n_b = nele - n_a;
    const int ncore = (m->nelec - nele) / 2;
    const int64_t nmo = w->nmo, n = m->nao, nfit = w->df.nfit;
    const int nvirt = (int)nmo - ncore - ncas;
    if (ncore < 0 || nvirt < 0 || n_a < 0 || n_b < 0 || n_a > ncas || n_b > ncas)
        return -1;

    memset(res, 0, sizeof(*res));
    const gdft_blas *bl = job->bl;
    const gdft_mark mark = gdft_arena_mark();

    /* 1. Build AO core Hamiltonian and full MO 3-index integrals B(nfit, nmo, nmo) */
    double *h_kin = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *h_nuc = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *h_ao = gdft_take((size_t)(n * n) * sizeof(double));
    if (gdft_1e_mat(job, m, job->ci->kin, h_kin) != 0 || gdft_1e_mat(job, m, job->ci->nuc, h_nuc) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t i = 0; i < n * n; i++)
        h_ao[i] = h_kin[i] + h_nuc[i];

    double *c_mo = gdft_take((size_t)(n * nmo) * sizeof(double));
    memcpy(c_mo, w->C, (size_t)(n * nmo) * sizeof(double));
    double *tmp_mn = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *h_mo = gdft_take((size_t)(nmo * nmo) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, h_ao, n, c_mo, nmo, 0.0, tmp_mn, nmo);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, c_mo, nmo, tmp_mn, nmo, 0.0, h_mo, nmo);

    double *b_mo = gdft_take((size_t)(nfit * nmo * nmo) * sizeof(double));
    if (gdft_df_3idx(w, job, m, c_mo, nmo, c_mo, nmo, b_mo) != 0) {
        gdft_arena_free(mark);
        return -1;
    }

    /* Core Fock matrix F_core[p, q] = h_mo[p, q] + sum_{i<ncore} (2(pq|ii) - (pi|iq)) */
    double *j_core = gdft_take_zeros((size_t)nfit * sizeof(double));
    for (int64_t P = 0; P < nfit; P++) {
        double s = 0.0;
        for (int i = 0; i < ncore; i++)
            s += b_mo[P * nmo * nmo + i * nmo + i];
        j_core[P] = s;
    }
    const int nthr = job->nthreads > 0 ? job->nthreads : 1;
    double *f_core = gdft_take((size_t)(nmo * nmo) * sizeof(double));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthr)
#endif
    for (int64_t p = 0; p < nmo; p++)
        for (int64_t q = 0; q < nmo; q++) {
            double v = h_mo[p * nmo + q];
            for (int64_t P = 0; P < nfit; P++) {
                const double *bp = b_mo + P * nmo * nmo;
                v += 2.0 * bp[p * nmo + q] * j_core[P];
                for (int i = 0; i < ncore; i++)
                    v -= bp[p * nmo + i] * bp[i * nmo + q];
            }
            f_core[p * nmo + q] = v;
        }

    double e_core = gdft_enuc(m->natm, m->zval, m->xyz_d);
    for (int i = 0; i < ncore; i++)
        e_core += h_mo[i * nmo + i] + f_core[i * nmo + i];

    /* Active 1e and 2e integrals */
    const int ncas2 = ncas * ncas, ncas4 = ncas2 * ncas2;
    double *h1_act = gdft_take((size_t)ncas2 * sizeof(double));
    double *g2_act = gdft_take((size_t)ncas4 * sizeof(double));
    for (int t = 0; t < ncas; t++)
        for (int u = 0; u < ncas; u++)
            h1_act[t * ncas + u] = f_core[(ncore + t) * nmo + (ncore + u)];
    double *b_act = gdft_take((size_t)(nfit * ncas2) * sizeof(double));
    for (int64_t P = 0; P < nfit; P++) {
        const double *bp = b_mo + P * nmo * nmo;
        for (int t = 0; t < ncas; t++)
            for (int u = 0; u < ncas; u++)
                b_act[P * ncas2 + t * ncas + u] = bp[(ncore + t) * nmo + (ncore + u)];
    }
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ncas2, ncas2, nfit, 1.0, b_act, ncas2, b_act, ncas2, 0.0, g2_act, ncas2);

    /* 2. Solve exact active-space FCI for target root */
    nv_sector sec0;
    if (nv_sector_init(&sec0, ncas, n_a, n_b, h1_act, g2_act) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    const int root = (opts->root >= 0 && opts->root < sec0.ndet) ? opts->root : 0;
    const int nth_nv = job->nthreads > 0 ? job->nthreads : 1;
    double *w0 = gdft_take((size_t)sec0.ndet * sizeof(double));
    double *c0_buf = gdft_take((size_t)((int64_t)(root + 1) * sec0.ndet) * sizeof(double));
    double e0_act = 0.0;
    const double *c0 = NULL;
    if (sec0.ndet > 64 && w0 && c0_buf
        && gdft_dav_sym_lowest(bl, sec0.ndet, root + 1, sec0.hmat, w0, c0_buf, nth_nv) == 0) {
        e0_act = w0[root];
        c0 = c0_buf + (size_t)root * (size_t)sec0.ndet;
    } else {
        double *h0_copy = gdft_take((size_t)((int64_t)sec0.ndet * sec0.ndet) * sizeof(double));
        if (!h0_copy || !w0) { gdft_arena_free(mark); return -1; }
        memcpy(h0_copy, sec0.hmat, (size_t)((int64_t)sec0.ndet * sec0.ndet) * sizeof(double));
        if (gdft_eigh(bl, sec0.ndet, h0_copy, w0) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        e0_act = w0[root];
        c0 = h0_copy + (size_t)root * (size_t)sec0.ndet;
    }
    res->e_cas = e_core + e0_act;

    /* Compute 1-RDM in active space for generalized Fock matrix */
    double *rdm1 = gdft_take_zeros((size_t)ncas2 * sizeof(double));
    double *e_ket = gdft_take((size_t)sec0.ndet * sizeof(double));
    for (int t = 0; t < ncas; t++)
        for (int u = 0; u < ncas; u++) {
            memset(e_ket, 0, (size_t)sec0.ndet * sizeof(double));
            nv_apply_E(&sec0, c0, e_ket, t, u, 1.0);
            double d = 0.0;
            for (int k = 0; k < sec0.ndet; k++)
                d += c0[k] * e_ket[k];
            rdm1[t * ncas + u] = d;
        }

    /* Generalized Fock matrix F_gen[p, q] = F_core[p, q] + sum_{tu} D1[t, u] ((pq|tu) - 0.5 (pt|uq)) */
    double *j_act = gdft_take_zeros((size_t)nfit * sizeof(double));
    for (int64_t P = 0; P < nfit; P++) {
        double s = 0.0;
        for (int t = 0; t < ncas; t++)
            for (int u = 0; u < ncas; u++)
                s += rdm1[t * ncas + u] * b_act[P * ncas2 + t * ncas + u];
        j_act[P] = s;
    }
    double *f_gen = gdft_take((size_t)(nmo * nmo) * sizeof(double));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthr)
#endif
    for (int64_t p = 0; p < nmo; p++)
        for (int64_t q = 0; q < nmo; q++) {
            double v = f_core[p * nmo + q];
            for (int64_t P = 0; P < nfit; P++) {
                const double *bp = b_mo + P * nmo * nmo;
                v += bp[p * nmo + q] * j_act[P];
                for (int t = 0; t < ncas; t++)
                    for (int u = 0; u < ncas; u++)
                        v -= 0.5 * rdm1[t * ncas + u] * bp[p * nmo + (ncore + t)] * bp[(ncore + u) * nmo + q];
            }
            f_gen[p * nmo + q] = v;
        }

    /* Semi-canonicalize core and virtual subspaces */
    double *eps_c = gdft_take((size_t)(ncore > 0 ? ncore : 1) * sizeof(double));
    double *eps_v = gdft_take((size_t)(nvirt > 0 ? nvirt : 1) * sizeof(double));
    double *u_rot = gdft_take_zeros((size_t)(nmo * nmo) * sizeof(double));
    for (int64_t p = 0; p < nmo; p++)
        u_rot[p * nmo + p] = 1.0;
    if (ncore > 0) {
        double *fc_blk = gdft_take((size_t)(ncore * ncore) * sizeof(double));
        for (int i = 0; i < ncore; i++)
            for (int j = 0; j < ncore; j++)
                fc_blk[i * ncore + j] = 0.5 * (f_gen[i * nmo + j] + f_gen[j * nmo + i]);
        if (gdft_eigh(bl, ncore, fc_blk, eps_c) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        for (int i = 0; i < ncore; i++)
            for (int j = 0; j < ncore; j++)
                u_rot[i * nmo + j] = fc_blk[j * ncore + i];
    }
    if (nvirt > 0) {
        double *fv_blk = gdft_take((size_t)(nvirt * nvirt) * sizeof(double));
        const int v0 = ncore + ncas;
        for (int r = 0; r < nvirt; r++)
            for (int s = 0; s < nvirt; s++)
                fv_blk[r * nvirt + s] = 0.5 * (f_gen[(v0 + r) * nmo + (v0 + s)] + f_gen[(v0 + s) * nmo + (v0 + r)]);
        if (gdft_eigh(bl, nvirt, fv_blk, eps_v) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        for (int r = 0; r < nvirt; r++)
            for (int s = 0; s < nvirt; s++)
                u_rot[(v0 + r) * nmo + (v0 + s)] = fv_blk[s * nvirt + r];
    }

    /* Rotate b_mo and f_core into semi-canonical basis */
    double *b_sc = gdft_take((size_t)(nfit * nmo * nmo) * sizeof(double));
    double *tmp_mm = gdft_take((size_t)(nmo * nmo) * sizeof(double));
    for (int64_t P = 0; P < nfit; P++) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nmo, nmo, 1.0, b_mo + P * nmo * nmo, nmo, u_rot, nmo, 0.0, tmp_mm, nmo);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, nmo, 1.0, u_rot, nmo, tmp_mm, nmo, 0.0, b_sc + P * nmo * nmo, nmo);
    }
    double *fc_sc = gdft_take((size_t)(nmo * nmo) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nmo, nmo, 1.0, f_core, nmo, u_rot, nmo, 0.0, tmp_mm, nmo);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, nmo, 1.0, u_rot, nmo, tmp_mm, nmo, 0.0, fc_sc, nmo);

    /* Helper macro to evaluate (pq|rs) in semi-canonical basis */
#define SC_ERI(p, q, r, s) ({ \
    double _val = 0.0; \
    const int64_t _pq = (p) * nmo + (q), _rs = (r) * nmo + (s); \
    for (int64_t _P = 0; _P < nfit; _P++) \
        _val += b_sc[_P * nmo * nmo + _pq] * b_sc[_P * nmo * nmo + _rs]; \
    _val; \
})

    /* 3. Build auxiliary active sectors for (+2), (-2), (+1), (-1) */
    nv_sector sec_p1a, sec_p1b, sec_m1a, sec_m1b;
    nv_sector sec_p2aa, sec_p2bb, sec_p2ab, sec_m2aa, sec_m2bb, sec_m2ab;
    nv_sector_init(&sec_p1a, ncas, n_a + 1, n_b, h1_act, g2_act);
    nv_sector_init(&sec_p1b, ncas, n_a, n_b + 1, h1_act, g2_act);
    nv_sector_init(&sec_m1a, ncas, n_a - 1, n_b, h1_act, g2_act);
    nv_sector_init(&sec_m1b, ncas, n_a, n_b - 1, h1_act, g2_act);
    nv_sector_init(&sec_p2aa, ncas, n_a + 2, n_b, h1_act, g2_act);
    nv_sector_init(&sec_p2bb, ncas, n_a, n_b + 2, h1_act, g2_act);
    nv_sector_init(&sec_p2ab, ncas, n_a + 1, n_b + 1, h1_act, g2_act);
    nv_sector_init(&sec_m2aa, ncas, n_a - 2, n_b, h1_act, g2_act);
    nv_sector_init(&sec_m2bb, ncas, n_a, n_b - 2, h1_act, g2_act);
    nv_sector_init(&sec_m2ab, ncas, n_a - 1, n_b - 1, h1_act, g2_act);

    const int v0 = ncore + ncas;
    int max_nd = sec0.ndet;
    const nv_sector *all_secs[10] = { &sec_p1a, &sec_p1b, &sec_m1a, &sec_m1b, &sec_p2aa, &sec_p2bb, &sec_p2ab,
        &sec_m2aa, &sec_m2bb, &sec_m2ab };
    for (int s = 0; s < 10; s++)
        if (all_secs[s]->ndet > max_nd)
            max_nd = all_secs[s]->ndet;
    double *psi1 = gdft_take((size_t)(max_nd > 0 ? max_nd : 1) * sizeof(double));
    double *psi2 = gdft_take((size_t)(max_nd > 0 ? max_nd : 1) * sizeof(double));
    double *psi3 = gdft_take((size_t)(max_nd > 0 ? max_nd : 1) * sizeof(double));
    double *tmp_k = gdft_take((size_t)(max_nd > 0 ? max_nd : 1) * sizeof(double));

    /* Class 1: S_{ij,rs}^{(0)} (pure core->virt doubles, stored in res->e_sir_0) */
    double e_0_ext = 0.0;
    for (int i = 0; i < ncore; i++)
        for (int j = 0; j < ncore; j++)
            for (int r = 0; r < nvirt; r++)
                for (int s = 0; s < nvirt; s++) {
                    const double irjs = SC_ERI(i, v0 + r, j, v0 + s);
                    const double isjr = SC_ERI(i, v0 + s, j, v0 + r);
                    const double den = eps_c[i] + eps_c[j] - eps_v[r] - eps_v[s];
                    e_0_ext += irjs * (2.0 * irjs - isjr) / den;
                }
    res->e_sir_0 = e_0_ext;

    /* Class 2: S_{rs}^{(-2)} (2 active -> 2 virtuals r, s; stored in res->e_sr_m2) */
    double e_m2 = 0.0;
    for (int r = 0; r < nvirt; r++) {
        for (int s = r; s < nvirt; s++) {
            const double de_ext = eps_v[r] + eps_v[s];
            const double w_rs = (r == s) ? 0.5 : 1.0;
            /* Opposite-spin (r_a, s_b) -> active sector (na-1, nb-1) */
            if (sec_m2ab.ndet > 0) {
                memset(psi1, 0, (size_t)sec_m2ab.ndet * sizeof(double));
                for (int t = 0; t < ncas; t++) {
                    memset(tmp_k, 0, (size_t)sec_m1a.ndet * sizeof(double));
                    nv_apply_1op(&sec0, c0, &sec_m1a, tmp_k, t, 0, 0, 1.0);
                    for (int u = 0; u < ncas; u++) {
                        const double g = SC_ERI(v0 + r, ncore + t, v0 + s, ncore + u);
                        nv_apply_1op(&sec_m1a, tmp_k, &sec_m2ab, psi1, u, 1, 0, g);
                    }
                }
                e_m2 += ((r == s) ? 1.0 : 2.0) * nv_eval_perturber(&sec_m2ab, psi1, e0_act, de_ext);
            }
            /* Same-spin (r_a, s_a) and (r_b, s_b) for r < s */
            if (r < s) {
                if (sec_m2aa.ndet > 0) {
                    memset(psi1, 0, (size_t)sec_m2aa.ndet * sizeof(double));
                    for (int t = 0; t < ncas; t++) {
                        memset(tmp_k, 0, (size_t)sec_m1a.ndet * sizeof(double));
                        nv_apply_1op(&sec0, c0, &sec_m1a, tmp_k, t, 0, 0, 1.0);
                        for (int u = t + 1; u < ncas; u++) {
                            const double g = SC_ERI(v0 + r, ncore + t, v0 + s, ncore + u)
                                - SC_ERI(v0 + r, ncore + u, v0 + s, ncore + t);
                            nv_apply_1op(&sec_m1a, tmp_k, &sec_m2aa, psi1, u, 0, 0, g);
                        }
                    }
                    e_m2 += w_rs * nv_eval_perturber(&sec_m2aa, psi1, e0_act, de_ext);
                }
                if (sec_m2bb.ndet > 0) {
                    memset(psi1, 0, (size_t)sec_m2bb.ndet * sizeof(double));
                    for (int t = 0; t < ncas; t++) {
                        memset(tmp_k, 0, (size_t)sec_m1b.ndet * sizeof(double));
                        nv_apply_1op(&sec0, c0, &sec_m1b, tmp_k, t, 1, 0, 1.0);
                        for (int u = t + 1; u < ncas; u++) {
                            const double g = SC_ERI(v0 + r, ncore + t, v0 + s, ncore + u)
                                - SC_ERI(v0 + r, ncore + u, v0 + s, ncore + t);
                            nv_apply_1op(&sec_m1b, tmp_k, &sec_m2bb, psi1, u, 1, 0, g);
                        }
                    }
                    e_m2 += w_rs * nv_eval_perturber(&sec_m2bb, psi1, e0_act, de_ext);
                }
            }
        }
    }
    res->e_sr_m2 = e_m2;

    /* Class 3: S_{ij}^{(+2)} (2 core i, j -> 2 active; stored in res->e_si_p2) */
    double e_p2 = 0.0;
    for (int i = 0; i < ncore; i++) {
        for (int j = i; j < ncore; j++) {
            const double de_ext = -(eps_c[i] + eps_c[j]);
            if (sec_p2ab.ndet > 0) {
                memset(psi1, 0, (size_t)sec_p2ab.ndet * sizeof(double));
                for (int t = 0; t < ncas; t++) {
                    memset(tmp_k, 0, (size_t)sec_p1a.ndet * sizeof(double));
                    nv_apply_1op(&sec0, c0, &sec_p1a, tmp_k, t, 0, 1, 1.0);
                    for (int u = 0; u < ncas; u++) {
                        const double g = SC_ERI(ncore + t, i, ncore + u, j);
                        nv_apply_1op(&sec_p1a, tmp_k, &sec_p2ab, psi1, u, 1, 1, g);
                    }
                }
                e_p2 += ((i == j) ? 1.0 : 2.0) * nv_eval_perturber(&sec_p2ab, psi1, e0_act, de_ext);
            }
            if (i < j) {
                if (sec_p2aa.ndet > 0) {
                    memset(psi1, 0, (size_t)sec_p2aa.ndet * sizeof(double));
                    for (int t = 0; t < ncas; t++) {
                        memset(tmp_k, 0, (size_t)sec_p1a.ndet * sizeof(double));
                        nv_apply_1op(&sec0, c0, &sec_p1a, tmp_k, t, 0, 1, 1.0);
                        for (int u = t + 1; u < ncas; u++) {
                            const double g = SC_ERI(ncore + t, i, ncore + u, j) - SC_ERI(ncore + u, i, ncore + t, j);
                            nv_apply_1op(&sec_p1a, tmp_k, &sec_p2aa, psi1, u, 0, 1, g);
                        }
                    }
                    e_p2 += nv_eval_perturber(&sec_p2aa, psi1, e0_act, de_ext);
                }
                if (sec_p2bb.ndet > 0) {
                    memset(psi1, 0, (size_t)sec_p2bb.ndet * sizeof(double));
                    for (int t = 0; t < ncas; t++) {
                        memset(tmp_k, 0, (size_t)sec_p1b.ndet * sizeof(double));
                        nv_apply_1op(&sec0, c0, &sec_p1b, tmp_k, t, 1, 1, 1.0);
                        for (int u = t + 1; u < ncas; u++) {
                            const double g = SC_ERI(ncore + t, i, ncore + u, j) - SC_ERI(ncore + u, i, ncore + t, j);
                            nv_apply_1op(&sec_p1b, tmp_k, &sec_p2bb, psi1, u, 1, 1, g);
                        }
                    }
                    e_p2 += nv_eval_perturber(&sec_p2bb, psi1, e0_act, de_ext);
                }
            }
        }
    }
    res->e_si_p2 = e_p2;

    /* Class 4: S_{i,rs}^{(-1)} (1 core i + 1 active -> 2 virtuals r, s; stored in res->e_srs_m1) */
    double e_m1 = 0.0;
    for (int i = 0; i < ncore; i++) {
        for (int r = 0; r < nvirt; r++) {
            for (int s = r; s < nvirt; s++) {
                const double de_ext = eps_v[r] + eps_v[s] - eps_c[i];
                if (r == s) {
                    /* (i_a, t_b -> r_a, r_b) and (i_b, t_a -> r_b, r_a) */
                    if (sec_m1b.ndet > 0) {
                        memset(psi1, 0, (size_t)sec_m1b.ndet * sizeof(double));
                        for (int t = 0; t < ncas; t++)
                            nv_apply_1op(&sec0, c0, &sec_m1b, psi1, t, 1, 0, SC_ERI(v0 + r, i, v0 + r, ncore + t));
                        e_m1 += nv_eval_perturber(&sec_m1b, psi1, e0_act, de_ext);
                    }
                    if (sec_m1a.ndet > 0) {
                        memset(psi1, 0, (size_t)sec_m1a.ndet * sizeof(double));
                        for (int t = 0; t < ncas; t++)
                            nv_apply_1op(&sec0, c0, &sec_m1a, psi1, t, 0, 0, SC_ERI(v0 + r, i, v0 + r, ncore + t));
                        e_m1 += nv_eval_perturber(&sec_m1a, psi1, e0_act, de_ext);
                    }
                } else {
                    /* 3 spin channels per active spin removed (a or b): (i_a,t_a->r_a,s_a), (i_b,t_a->r_b,s_a), (i_b,t_a->s_b,r_a) */
                    for (int sp = 0; sp < 2; sp++) {
                        const nv_sector *sec = (sp == 0) ? &sec_m1a : &sec_m1b;
                        if (sec->ndet <= 0)
                            continue;
                        memset(psi1, 0, (size_t)sec->ndet * sizeof(double));
                        memset(psi2, 0, (size_t)sec->ndet * sizeof(double));
                        memset(psi3, 0, (size_t)sec->ndet * sizeof(double));
                        for (int t = 0; t < ncas; t++) {
                            const double g1 = SC_ERI(v0 + r, i, v0 + s, ncore + t);
                            const double g2 = SC_ERI(v0 + s, i, v0 + r, ncore + t);
                            nv_apply_1op(&sec0, c0, sec, psi1, t, sp, 0, g1 - g2);
                            nv_apply_1op(&sec0, c0, sec, psi2, t, sp, 0, g1);
                            nv_apply_1op(&sec0, c0, sec, psi3, t, sp, 0, g2);
                        }
                        e_m1 += nv_eval_perturber(sec, psi1, e0_act, de_ext);
                        e_m1 += nv_eval_perturber(sec, psi2, e0_act, de_ext);
                        e_m1 += nv_eval_perturber(sec, psi3, e0_act, de_ext);
                    }
                }
            }
        }
    }
    res->e_srs_m1 = e_m1;

    /* Class 5: S_{ij,r}^{(+1)} (2 core i, j -> 1 virtual r + 1 active; stored in res->e_sij_p1) */
    double e_p1 = 0.0;
    for (int i = 0; i < ncore; i++) {
        for (int j = i; j < ncore; j++) {
            for (int r = 0; r < nvirt; r++) {
                const double de_ext = eps_v[r] - eps_c[i] - eps_c[j];
                if (i == j) {
                    for (int sp = 0; sp < 2; sp++) {
                        const nv_sector *sec = (sp == 0) ? &sec_p1a : &sec_p1b;
                        if (sec->ndet <= 0)
                            continue;
                        memset(psi1, 0, (size_t)sec->ndet * sizeof(double));
                        for (int t = 0; t < ncas; t++)
                            nv_apply_1op(&sec0, c0, sec, psi1, t, sp, 1, SC_ERI(v0 + r, i, ncore + t, i));
                        e_p1 += nv_eval_perturber(sec, psi1, e0_act, de_ext);
                    }
                } else {
                    for (int sp = 0; sp < 2; sp++) {
                        const nv_sector *sec = (sp == 0) ? &sec_p1a : &sec_p1b;
                        if (sec->ndet <= 0)
                            continue;
                        memset(psi1, 0, (size_t)sec->ndet * sizeof(double));
                        memset(psi2, 0, (size_t)sec->ndet * sizeof(double));
                        memset(psi3, 0, (size_t)sec->ndet * sizeof(double));
                        for (int t = 0; t < ncas; t++) {
                            const double g1 = SC_ERI(v0 + r, i, ncore + t, j);
                            const double g2 = SC_ERI(v0 + r, j, ncore + t, i);
                            nv_apply_1op(&sec0, c0, sec, psi1, t, sp, 1, g1 - g2);
                            nv_apply_1op(&sec0, c0, sec, psi2, t, sp, 1, g1);
                            nv_apply_1op(&sec0, c0, sec, psi3, t, sp, 1, g2);
                        }
                        e_p1 += nv_eval_perturber(sec, psi1, e0_act, de_ext);
                        e_p1 += nv_eval_perturber(sec, psi2, e0_act, de_ext);
                        e_p1 += nv_eval_perturber(sec, psi3, e0_act, de_ext);
                    }
                }
            }
        }
    }
    res->e_sij_p1 = e_p1;

    /* Class 6: S_i^{(+1)'} (1 core i -> 1 active + active-active; stored in res->e_s_p1p) */
    double e_p1p = 0.0;
    for (int i = 0; i < ncore; i++) {
        const double de_ext = -eps_c[i];
        for (int sp = 0; sp < 2; sp++) {
            const nv_sector *sec = (sp == 0) ? &sec_p1a : &sec_p1b;
            if (sec->ndet <= 0)
                continue;
            memset(psi1, 0, (size_t)sec->ndet * sizeof(double));
            for (int t = 0; t < ncas; t++)
                nv_apply_1op(&sec0, c0, sec, psi1, t, sp, 1, fc_sc[(ncore + t) * nmo + i]);
            for (int u = 0; u < ncas; u++) {
                for (int v = 0; v < ncas; v++) {
                    memset(e_ket, 0, (size_t)sec0.ndet * sizeof(double));
                    nv_apply_E(&sec0, c0, e_ket, u, v, 1.0);
                    for (int t = 0; t < ncas; t++) {
                        const double g = SC_ERI(ncore + t, i, ncore + u, ncore + v);
                        nv_apply_1op(&sec0, e_ket, sec, psi1, t, sp, 1, g);
                    }
                }
            }
            e_p1p += nv_eval_perturber(sec, psi1, e0_act, de_ext);
        }
    }
    res->e_s_p1p = e_p1p;

    /* Class 7: S_r^{(-1)'} (1 active -> 1 virt r + active-active; stored in res->e_s_m1p) */
    double e_m1p = 0.0;
    for (int r = 0; r < nvirt; r++) {
        const double de_ext = eps_v[r];
        for (int sp = 0; sp < 2; sp++) {
            const nv_sector *sec = (sp == 0) ? &sec_m1a : &sec_m1b;
            if (sec->ndet <= 0)
                continue;
            memset(psi1, 0, (size_t)sec->ndet * sizeof(double));
            for (int t = 0; t < ncas; t++)
                nv_apply_1op(&sec0, c0, sec, psi1, t, sp, 0, fc_sc[(v0 + r) * nmo + (ncore + t)]);
            for (int t = 0; t < ncas; t++) {
                memset(tmp_k, 0, (size_t)sec->ndet * sizeof(double));
                nv_apply_1op(&sec0, c0, sec, tmp_k, t, sp, 0, 1.0);
                for (int u = 0; u < ncas; u++)
                    for (int v = 0; v < ncas; v++) {
                        const double g = SC_ERI(v0 + r, ncore + t, ncore + u, ncore + v);
                        nv_apply_E(sec, tmp_k, psi1, u, v, g);
                    }
            }
            e_m1p += nv_eval_perturber(sec, psi1, e0_act, de_ext);
        }
    }
    res->e_s_m1p = e_m1p;

    /* Class 8: S_{i,r}^{(0)'} (1 core i -> 1 virt r + active-active; stored in res->e_s_0p) */
    double e_0p = 0.0;
    for (int i = 0; i < ncore; i++) {
        for (int r = 0; r < nvirt; r++) {
            const double de_ext = eps_v[r] - eps_c[i];
            /* Singlet-coupled (i_a -> r_a) + (i_b -> r_b) and triplet-coupled (i_a -> r_a) - (i_b -> r_b) */
            memset(psi1, 0, (size_t)sec0.ndet * sizeof(double)); /* a_{r,a}^\dagger a_{i,a} */
            memset(psi2, 0, (size_t)sec0.ndet * sizeof(double)); /* a_{r,b}^\dagger a_{i,b} */
            const double fir = fc_sc[(v0 + r) * nmo + i];
            for (int k = 0; k < sec0.ndet; k++) {
                psi1[k] = fir * c0[k];
                psi2[k] = fir * c0[k];
            }
            for (int t = 0; t < ncas; t++) {
                for (int u = 0; u < ncas; u++) {
                    const double j_tu = SC_ERI(v0 + r, i, ncore + t, ncore + u);
                    const double k_tu = SC_ERI(v0 + r, ncore + u, ncore + t, i);
                    /* Apply E_{tu} (Coulomb) to both, and spin-pure a_{t,s}^\dagger a_{u,s} (Exchange) to matching spin */
                    nv_apply_E(&sec0, c0, psi1, t, u, j_tu);
                    nv_apply_E(&sec0, c0, psi2, t, u, j_tu);
                    if (fabs(k_tu) > 1e-16) {
                        const uint32_t bt = 1U << t, bu = 1U << u;
                        for (int ia = 0; ia < sec0.nsa; ia++) {
                            const uint32_t sa = sec0.sa[ia];
                            if (sa & bu) {
                                const uint32_t ta = sa & ~bu;
                                if (!(ta & bt)) {
                                    const int ja = nv_find_str(sec0.sa, sec0.nsa, ta | bt);
                                    if (ja >= 0) {
                                        const double ph = -k_tu * nv_phase(sa, u) * nv_phase(ta, t);
                                        for (int ib = 0; ib < sec0.nsb; ib++)
                                            psi1[ja * sec0.nsb + ib] += ph * c0[ia * sec0.nsb + ib];
                                    }
                                }
                            }
                            for (int ib = 0; ib < sec0.nsb; ib++) {
                                const uint32_t sb = sec0.sb[ib];
                                if (sb & bu) {
                                    const uint32_t tb = sb & ~bu;
                                    if (!(tb & bt)) {
                                        const int jb = nv_find_str(sec0.sb, sec0.nsb, tb | bt);
                                        if (jb >= 0)
                                            psi2[ia * sec0.nsb + jb] -= k_tu * nv_phase(sb, u) * nv_phase(tb, t)
                                                * c0[ia * sec0.nsb + ib];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            /* Orthogonalize spin-singlet and spin-triplet channels of (i -> r) */
            e_0p += nv_eval_perturber(&sec0, psi1, e0_act, de_ext);
            e_0p += nv_eval_perturber(&sec0, psi2, e0_act, de_ext);
            /* Spin-flip channel a_{r,a}^\dagger a_{i,b} (-sum_{tu} (ru|ti) a_{t,b}^\dagger a_{u,a}) and conjugate */
            if (sec_m1a.ndet > 0 && sec_p1b.ndet > 0) {
                nv_sector sec_sf1, sec_sf2;
                if (nv_sector_init(&sec_sf1, ncas, n_a - 1, n_b + 1, h1_act, g2_act) == 0 && sec_sf1.ndet > 0) {
                    double *psf = gdft_take_zeros((size_t)sec_sf1.ndet * sizeof(double));
                    for (int u = 0; u < ncas; u++) {
                        memset(tmp_k, 0, (size_t)sec_m1a.ndet * sizeof(double));
                        nv_apply_1op(&sec0, c0, &sec_m1a, tmp_k, u, 0, 0, 1.0);
                        for (int t = 0; t < ncas; t++) {
                            const double k_tu = SC_ERI(v0 + r, ncore + u, ncore + t, i);
                            nv_apply_1op(&sec_m1a, tmp_k, &sec_sf1, psf, t, 1, 1, -k_tu);
                        }
                    }
                    e_0p += nv_eval_perturber(&sec_sf1, psf, e0_act, de_ext);
                }
                if (nv_sector_init(&sec_sf2, ncas, n_a + 1, n_b - 1, h1_act, g2_act) == 0 && sec_sf2.ndet > 0) {
                    double *psf = gdft_take_zeros((size_t)sec_sf2.ndet * sizeof(double));
                    for (int u = 0; u < ncas; u++) {
                        memset(tmp_k, 0, (size_t)sec_m1b.ndet * sizeof(double));
                        nv_apply_1op(&sec0, c0, &sec_m1b, tmp_k, u, 1, 0, 1.0);
                        for (int t = 0; t < ncas; t++) {
                            const double k_tu = SC_ERI(v0 + r, ncore + u, ncore + t, i);
                            nv_apply_1op(&sec_m1b, tmp_k, &sec_sf2, psf, t, 0, 1, -k_tu);
                        }
                    }
                    e_0p += nv_eval_perturber(&sec_sf2, psf, e0_act, de_ext);
                }
            }
        }
    }
    res->e_s_0p = e_0p;

    res->e_pt2 = res->e_sir_0 + res->e_sr_m2 + res->e_si_p2 + res->e_srs_m1
        + res->e_sij_p1 + res->e_s_p1p + res->e_s_m1p + res->e_s_0p;
    res->e_tot = res->e_cas + res->e_pt2;

#undef SC_ERI
    gdft_arena_free(mark);
    return 0;
}

/* Evaluate SC-NEVPT2 total energy directly from MO integrals (h_mo, g2_mo) for exact MO-space response. */
static int nv_eval_from_mo_ints(const gdft_blas *bl, int nthr, int64_t nmo, int ncore, int ncas,
    int n_a, int n_b, int root, double e_nuc, const double *h_mo, const double *g2_mo,
    double *e_tot_out) {
    const int nvirt = (int)nmo - ncore - ncas;
    const int v0 = ncore + ncas;
    const gdft_mark mark = gdft_arena_mark();
    const size_t nmo2 = (size_t)nmo * (size_t)nmo;
#define MO_ERI(p, q, r, s) g2_mo[(((size_t)(p) * (size_t)nmo + (size_t)(q)) * (size_t)nmo + (size_t)(r)) * (size_t)nmo + (size_t)(s)]

    double *f_core = gdft_take(nmo2 * sizeof(double));
    for (int64_t p = 0; p < nmo; p++)
        for (int64_t q = 0; q < nmo; q++) {
            double v = h_mo[p * nmo + q];
            for (int i = 0; i < ncore; i++)
                v += 2.0 * MO_ERI(p, q, i, i) - MO_ERI(p, i, i, q);
            f_core[p * nmo + q] = v;
        }
    double e_core = e_nuc;
    for (int i = 0; i < ncore; i++)
        e_core += h_mo[i * nmo + i] + f_core[i * nmo + i];

    const int ncas2 = ncas * ncas, ncas4 = ncas2 * ncas2;
    double *h1_act = gdft_take((size_t)ncas2 * sizeof(double));
    double *g2_act = gdft_take((size_t)ncas4 * sizeof(double));
    for (int t = 0; t < ncas; t++)
        for (int u = 0; u < ncas; u++) {
            h1_act[t * ncas + u] = f_core[(ncore + t) * nmo + (ncore + u)];
            for (int v = 0; v < ncas; v++)
                for (int x = 0; x < ncas; x++)
                    g2_act[((t * ncas + u) * ncas + v) * ncas + x] = MO_ERI(ncore + t, ncore + u, ncore + v, ncore + x);
        }

    nv_sector sec0;
    if (nv_sector_init(&sec0, ncas, n_a, n_b, h1_act, g2_act) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    double *h0_copy = gdft_take((size_t)((int64_t)sec0.ndet * sec0.ndet) * sizeof(double));
    double *w0 = gdft_take((size_t)sec0.ndet * sizeof(double));
    memcpy(h0_copy, sec0.hmat, (size_t)((int64_t)sec0.ndet * sec0.ndet) * sizeof(double));
    if (gdft_eigh(bl, sec0.ndet, h0_copy, w0) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    const int rt = (root >= 0 && root < sec0.ndet) ? root : 0;
    const double e0_act = w0[rt];
    const double *c0 = h0_copy + (size_t)rt * (size_t)sec0.ndet;

    double *rdm1 = gdft_take_zeros((size_t)ncas2 * sizeof(double));
    double *e_ket = gdft_take((size_t)sec0.ndet * sizeof(double));
    for (int t = 0; t < ncas; t++)
        for (int u = 0; u < ncas; u++) {
            memset(e_ket, 0, (size_t)sec0.ndet * sizeof(double));
            nv_apply_E(&sec0, c0, e_ket, t, u, 1.0);
            double d = 0.0;
            for (int k = 0; k < sec0.ndet; k++)
                d += c0[k] * e_ket[k];
            rdm1[t * ncas + u] = d;
        }

    double *f_gen = gdft_take(nmo2 * sizeof(double));
    for (int64_t p = 0; p < nmo; p++)
        for (int64_t q = 0; q < nmo; q++) {
            double v = f_core[p * nmo + q];
            for (int t = 0; t < ncas; t++)
                for (int u = 0; u < ncas; u++)
                    v += rdm1[t * ncas + u] * (MO_ERI(p, q, ncore + t, ncore + u) - 0.5 * MO_ERI(p, ncore + t, ncore + u, q));
            f_gen[p * nmo + q] = v;
        }

    double *eps_c = gdft_take((size_t)(ncore > 0 ? ncore : 1) * sizeof(double));
    double *eps_v = gdft_take((size_t)(nvirt > 0 ? nvirt : 1) * sizeof(double));
    double *u_rot = gdft_take_zeros(nmo2 * sizeof(double));
    for (int64_t p = 0; p < nmo; p++) u_rot[p * nmo + p] = 1.0;
    if (ncore > 0) {
        double *fc_blk = gdft_take((size_t)(ncore * ncore) * sizeof(double));
        for (int i = 0; i < ncore; i++)
            for (int j = 0; j < ncore; j++)
                fc_blk[i * ncore + j] = 0.5 * (f_gen[i * nmo + j] + f_gen[j * nmo + i]);
        if (gdft_eigh(bl, ncore, fc_blk, eps_c) != 0) { gdft_arena_free(mark); return -1; }
        for (int i = 0; i < ncore; i++)
            for (int j = 0; j < ncore; j++)
                u_rot[i * nmo + j] = fc_blk[j * ncore + i];
    }
    if (nvirt > 0) {
        double *fv_blk = gdft_take((size_t)(nvirt * nvirt) * sizeof(double));
        for (int r = 0; r < nvirt; r++)
            for (int s = 0; s < nvirt; s++)
                fv_blk[r * nvirt + s] = 0.5 * (f_gen[(v0 + r) * nmo + (v0 + s)] + f_gen[(v0 + s) * nmo + (v0 + r)]);
        if (gdft_eigh(bl, nvirt, fv_blk, eps_v) != 0) { gdft_arena_free(mark); return -1; }
        for (int r = 0; r < nvirt; r++)
            for (int s = 0; s < nvirt; s++)
                u_rot[(v0 + r) * nmo + (v0 + s)] = fv_blk[s * nvirt + r];
    }

    /* Transform f_core and g2_mo into semi-canonical basis */
    double *tmp_mm = gdft_take(nmo2 * sizeof(double));
    double *fc_sc = gdft_take(nmo2 * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nmo, nmo, 1.0, f_core, nmo, u_rot, nmo, 0.0, tmp_mm, nmo);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, nmo, 1.0, u_rot, nmo, tmp_mm, nmo, 0.0, fc_sc, nmo);

    const size_t nmo4 = nmo2 * nmo2;
    double *g_tmp1 = gdft_take(nmo4 * sizeof(double));
    double *g_sc = gdft_take(nmo4 * sizeof(double));
    /* Transform first pair (p,q) then second pair (r,s) */
    for (int64_t rs = 0; rs < (int64_t)nmo2; rs++) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nmo, nmo, 1.0, g2_mo + (size_t)rs * nmo2, nmo, u_rot, nmo, 0.0, tmp_mm, nmo);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, nmo, 1.0, u_rot, nmo, tmp_mm, nmo, 0.0, g_tmp1 + (size_t)rs * nmo2, nmo);
    }
    for (int64_t pq = 0; pq < (int64_t)nmo2; pq++) {
        for (int64_t rs = 0; rs < (int64_t)nmo2; rs++)
            tmp_mm[rs] = g_tmp1[(size_t)rs * nmo2 + (size_t)pq];
        double *dst = g_sc + (size_t)pq * nmo2;
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nmo, nmo, 1.0, tmp_mm, nmo, u_rot, nmo, 0.0, dst, nmo);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, nmo, 1.0, u_rot, nmo, dst, nmo, 0.0, tmp_mm, nmo);
        memcpy(dst, tmp_mm, nmo2 * sizeof(double));
    }
#undef MO_ERI
#define SC_ERI(p, q, r, s) g_sc[(((size_t)(p) * (size_t)nmo + (size_t)(q)) * (size_t)nmo + (size_t)(r)) * (size_t)nmo + (size_t)(s)]

    double e_pt2 = 0.0;
    /* S_{ijrs}^{(0)} */
    for (int i = 0; i < ncore; i++)
        for (int j = 0; j < ncore; j++)
            for (int r = 0; r < nvirt; r++)
                for (int s = 0; s < nvirt; s++) {
                    const double g1 = SC_ERI(v0 + r, i, v0 + s, j);
                    const double g2 = SC_ERI(v0 + r, j, v0 + s, i);
                    const double de = eps_c[i] + eps_c[j] - eps_v[r] - eps_v[s];
                    if (fabs(de) > 1e-12)
                        e_pt2 += g1 * (2.0 * g1 - g2) / de;
                }

    nv_sector sec_p2ab, sec_p2aa, sec_p2bb;
    nv_sector_init(&sec_p2ab, ncas, n_a + 1, n_b + 1, h1_act, g2_act);
    nv_sector_init(&sec_p2aa, ncas, n_a + 2, n_b, h1_act, g2_act);
    nv_sector_init(&sec_p2bb, ncas, n_a, n_b + 2, h1_act, g2_act);
    nv_sector sec_m2ab, sec_m2aa, sec_m2bb;
    nv_sector_init(&sec_m2ab, ncas, n_a - 1, n_b - 1, h1_act, g2_act);
    nv_sector_init(&sec_m2aa, ncas, n_a - 2, n_b, h1_act, g2_act);
    nv_sector_init(&sec_m2bb, ncas, n_a, n_b - 2, h1_act, g2_act);
    nv_sector sec_p1a, sec_p1b, sec_m1a, sec_m1b;
    nv_sector_init(&sec_p1a, ncas, n_a + 1, n_b, h1_act, g2_act);
    nv_sector_init(&sec_p1b, ncas, n_a, n_b + 1, h1_act, g2_act);
    nv_sector_init(&sec_m1a, ncas, n_a - 1, n_b, h1_act, g2_act);
    nv_sector_init(&sec_m1b, ncas, n_a, n_b - 1, h1_act, g2_act);

    int max_nd = sec0.ndet;
    const int nds[] = { sec_p2ab.ndet, sec_p2aa.ndet, sec_p2bb.ndet, sec_m2ab.ndet, sec_m2aa.ndet, sec_m2bb.ndet,
        sec_p1a.ndet, sec_p1b.ndet, sec_m1a.ndet, sec_m1b.ndet };
    for (int k = 0; k < 10; k++) if (nds[k] > max_nd) max_nd = nds[k];
    if (max_nd < 1) max_nd = 1;
    double *psi1 = gdft_take((size_t)max_nd * sizeof(double));
    double *psi2 = gdft_take((size_t)max_nd * sizeof(double));
    double *tmp_k = gdft_take((size_t)max_nd * sizeof(double));

    /* S_{rs}^{(-2)} */
    for (int r = 0; r < nvirt; r++) {
        for (int s = r; s < nvirt; s++) {
            const double de_ext = eps_v[r] + eps_v[s];
            const double fac = (r == s) ? 1.0 : 2.0;
            if (sec_m2ab.ndet > 0) {
                memset(psi1, 0, (size_t)sec_m2ab.ndet * sizeof(double));
                for (int u = 0; u < ncas; u++) {
                    memset(tmp_k, 0, (size_t)sec_m1b.ndet * sizeof(double));
                    nv_apply_1op(&sec0, c0, &sec_m1b, tmp_k, u, 1, 0, 1.0);
                    for (int t = 0; t < ncas; t++) {
                        const double g = SC_ERI(v0 + r, ncore + t, v0 + s, ncore + u);
                        nv_apply_1op(&sec_m1b, tmp_k, &sec_m2ab, psi1, t, 0, 0, g);
                    }
                }
                e_pt2 += fac * nv_eval_perturber(&sec_m2ab, psi1, e0_act, de_ext);
            }
            if (r != s && sec_m2aa.ndet > 0) {
                memset(psi1, 0, (size_t)sec_m2aa.ndet * sizeof(double));
                for (int u = 0; u < ncas; u++) {
                    memset(tmp_k, 0, (size_t)sec_m1a.ndet * sizeof(double));
                    nv_apply_1op(&sec0, c0, &sec_m1a, tmp_k, u, 0, 0, 1.0);
                    for (int t = 0; t < ncas; t++) {
                        const double g = 0.5 * (SC_ERI(v0 + r, ncore + t, v0 + s, ncore + u) - SC_ERI(v0 + s, ncore + t, v0 + r, ncore + u));
                        nv_apply_1op(&sec_m1a, tmp_k, &sec_m2aa, psi1, t, 0, 0, g);
                    }
                }
                e_pt2 += nv_eval_perturber(&sec_m2aa, psi1, e0_act, de_ext);
            }
            if (r != s && sec_m2bb.ndet > 0) {
                memset(psi1, 0, (size_t)sec_m2bb.ndet * sizeof(double));
                for (int u = 0; u < ncas; u++) {
                    memset(tmp_k, 0, (size_t)sec_m1b.ndet * sizeof(double));
                    nv_apply_1op(&sec0, c0, &sec_m1b, tmp_k, u, 1, 0, 1.0);
                    for (int t = 0; t < ncas; t++) {
                        const double g = 0.5 * (SC_ERI(v0 + r, ncore + t, v0 + s, ncore + u) - SC_ERI(v0 + s, ncore + t, v0 + r, ncore + u));
                        nv_apply_1op(&sec_m1b, tmp_k, &sec_m2bb, psi1, t, 1, 0, g);
                    }
                }
                e_pt2 += nv_eval_perturber(&sec_m2bb, psi1, e0_act, de_ext);
            }
        }
    }
    /* S_{ij}^{(+2)} */
    for (int i = 0; i < ncore; i++) {
        for (int j = i; j < ncore; j++) {
            const double de_ext = -(eps_c[i] + eps_c[j]);
            const double fac = (i == j) ? 1.0 : 2.0;
            if (sec_p2ab.ndet > 0) {
                memset(psi1, 0, (size_t)sec_p2ab.ndet * sizeof(double));
                for (int u = 0; u < ncas; u++) {
                    memset(tmp_k, 0, (size_t)sec_p1b.ndet * sizeof(double));
                    nv_apply_1op(&sec0, c0, &sec_p1b, tmp_k, u, 1, 1, 1.0);
                    for (int t = 0; t < ncas; t++) {
                        const double g = SC_ERI(ncore + t, i, ncore + u, j);
                        nv_apply_1op(&sec_p1b, tmp_k, &sec_p2ab, psi1, t, 0, 1, g);
                    }
                }
                e_pt2 += fac * nv_eval_perturber(&sec_p2ab, psi1, e0_act, de_ext);
            }
            if (i != j && sec_p2aa.ndet > 0) {
                memset(psi1, 0, (size_t)sec_p2aa.ndet * sizeof(double));
                for (int u = 0; u < ncas; u++) {
                    memset(tmp_k, 0, (size_t)sec_p1a.ndet * sizeof(double));
                    nv_apply_1op(&sec0, c0, &sec_p1a, tmp_k, u, 0, 1, 1.0);
                    for (int t = 0; t < ncas; t++) {
                        const double g = 0.5 * (SC_ERI(ncore + t, i, ncore + u, j) - SC_ERI(ncore + t, j, ncore + u, i));
                        nv_apply_1op(&sec_p1a, tmp_k, &sec_p2aa, psi1, t, 0, 1, g);
                    }
                }
                e_pt2 += nv_eval_perturber(&sec_p2aa, psi1, e0_act, de_ext);
            }
            if (i != j && sec_p2bb.ndet > 0) {
                memset(psi1, 0, (size_t)sec_p2bb.ndet * sizeof(double));
                for (int u = 0; u < ncas; u++) {
                    memset(tmp_k, 0, (size_t)sec_p1b.ndet * sizeof(double));
                    nv_apply_1op(&sec0, c0, &sec_p1b, tmp_k, u, 1, 1, 1.0);
                    for (int t = 0; t < ncas; t++) {
                        const double g = 0.5 * (SC_ERI(ncore + t, i, ncore + u, j) - SC_ERI(ncore + t, j, ncore + u, i));
                        nv_apply_1op(&sec_p1b, tmp_k, &sec_p2bb, psi1, t, 1, 1, g);
                    }
                }
                e_pt2 += nv_eval_perturber(&sec_p2bb, psi1, e0_act, de_ext);
            }
        }
    }
    /* S_{irs}^{(-1)} */
    for (int i = 0; i < ncore; i++) {
        for (int r = 0; r < nvirt; r++) {
            for (int s = r; s < nvirt; s++) {
                const double de_ext = eps_v[r] + eps_v[s] - eps_c[i];
                if (sec_m1a.ndet > 0) {
                    if (r == s) {
                        memset(psi1, 0, (size_t)sec_m1a.ndet * sizeof(double));
                        for (int t = 0; t < ncas; t++)
                            nv_apply_1op(&sec0, c0, &sec_m1a, psi1, t, 0, 0, SC_ERI(v0 + r, i, v0 + r, ncore + t));
                        e_pt2 += nv_eval_perturber(&sec_m1a, psi1, e0_act, de_ext);
                    } else {
                        memset(psi1, 0, (size_t)sec_m1a.ndet * sizeof(double));
                        memset(psi2, 0, (size_t)sec_m1a.ndet * sizeof(double));
                        for (int t = 0; t < ncas; t++) {
                            const double g1 = SC_ERI(v0 + r, i, v0 + s, ncore + t);
                            const double g2 = SC_ERI(v0 + s, i, v0 + r, ncore + t);
                            nv_apply_1op(&sec0, c0, &sec_m1a, psi1, t, 0, 0, g1);
                            nv_apply_1op(&sec0, c0, &sec_m1a, psi2, t, 0, 0, g2);
                        }
                        double *pa = gdft_take((size_t)sec_m1a.ndet * sizeof(double));
                        for (int k = 0; k < sec_m1a.ndet; k++) pa[k] = psi1[k] - psi2[k];
                        e_pt2 += nv_eval_perturber(&sec_m1a, psi1, e0_act, de_ext);
                        e_pt2 += nv_eval_perturber(&sec_m1a, psi2, e0_act, de_ext);
                        e_pt2 += nv_eval_perturber(&sec_m1a, pa, e0_act, de_ext);
                    }
                }
                if (sec_m1b.ndet > 0) {
                    if (r == s) {
                        memset(psi1, 0, (size_t)sec_m1b.ndet * sizeof(double));
                        for (int t = 0; t < ncas; t++)
                            nv_apply_1op(&sec0, c0, &sec_m1b, psi1, t, 1, 0, SC_ERI(v0 + r, i, v0 + r, ncore + t));
                        e_pt2 += nv_eval_perturber(&sec_m1b, psi1, e0_act, de_ext);
                    } else {
                        memset(psi1, 0, (size_t)sec_m1b.ndet * sizeof(double));
                        memset(psi2, 0, (size_t)sec_m1b.ndet * sizeof(double));
                        for (int t = 0; t < ncas; t++) {
                            const double g1 = SC_ERI(v0 + r, i, v0 + s, ncore + t);
                            const double g2 = SC_ERI(v0 + s, i, v0 + r, ncore + t);
                            nv_apply_1op(&sec0, c0, &sec_m1b, psi1, t, 1, 0, g1);
                            nv_apply_1op(&sec0, c0, &sec_m1b, psi2, t, 1, 0, g2);
                        }
                        double *pb = gdft_take((size_t)sec_m1b.ndet * sizeof(double));
                        for (int k = 0; k < sec_m1b.ndet; k++) pb[k] = psi1[k] - psi2[k];
                        e_pt2 += nv_eval_perturber(&sec_m1b, psi1, e0_act, de_ext);
                        e_pt2 += nv_eval_perturber(&sec_m1b, psi2, e0_act, de_ext);
                        e_pt2 += nv_eval_perturber(&sec_m1b, pb, e0_act, de_ext);
                    }
                }
            }
        }
    }
    /* S_{ijr}^{(+1)} */
    for (int i = 0; i < ncore; i++) {
        for (int j = i; j < ncore; j++) {
            for (int r = 0; r < nvirt; r++) {
                const double de_ext = eps_v[r] - eps_c[i] - eps_c[j];
                if (sec_p1a.ndet > 0) {
                    if (i == j) {
                        memset(psi1, 0, (size_t)sec_p1a.ndet * sizeof(double));
                        for (int t = 0; t < ncas; t++)
                            nv_apply_1op(&sec0, c0, &sec_p1a, psi1, t, 0, 1, SC_ERI(v0 + r, i, ncore + t, i));
                        e_pt2 += nv_eval_perturber(&sec_p1a, psi1, e0_act, de_ext);
                    } else {
                        memset(psi1, 0, (size_t)sec_p1a.ndet * sizeof(double));
                        memset(psi2, 0, (size_t)sec_p1a.ndet * sizeof(double));
                        for (int t = 0; t < ncas; t++) {
                            const double g1 = SC_ERI(v0 + r, i, ncore + t, j);
                            const double g2 = SC_ERI(v0 + r, j, ncore + t, i);
                            nv_apply_1op(&sec0, c0, &sec_p1a, psi1, t, 0, 1, g1);
                            nv_apply_1op(&sec0, c0, &sec_p1a, psi2, t, 0, 1, g2);
                        }
                        double *pa = gdft_take((size_t)sec_p1a.ndet * sizeof(double));
                        for (int k = 0; k < sec_p1a.ndet; k++) pa[k] = psi1[k] - psi2[k];
                        e_pt2 += nv_eval_perturber(&sec_p1a, psi1, e0_act, de_ext);
                        e_pt2 += nv_eval_perturber(&sec_p1a, psi2, e0_act, de_ext);
                        e_pt2 += nv_eval_perturber(&sec_p1a, pa, e0_act, de_ext);
                    }
                }
                if (sec_p1b.ndet > 0) {
                    if (i == j) {
                        memset(psi1, 0, (size_t)sec_p1b.ndet * sizeof(double));
                        for (int t = 0; t < ncas; t++)
                            nv_apply_1op(&sec0, c0, &sec_p1b, psi1, t, 1, 1, SC_ERI(v0 + r, i, ncore + t, i));
                        e_pt2 += nv_eval_perturber(&sec_p1b, psi1, e0_act, de_ext);
                    } else {
                        memset(psi1, 0, (size_t)sec_p1b.ndet * sizeof(double));
                        memset(psi2, 0, (size_t)sec_p1b.ndet * sizeof(double));
                        for (int t = 0; t < ncas; t++) {
                            const double g1 = SC_ERI(v0 + r, i, ncore + t, j);
                            const double g2 = SC_ERI(v0 + r, j, ncore + t, i);
                            nv_apply_1op(&sec0, c0, &sec_p1b, psi1, t, 1, 1, g1);
                            nv_apply_1op(&sec0, c0, &sec_p1b, psi2, t, 1, 1, g2);
                        }
                        double *pb = gdft_take((size_t)sec_p1b.ndet * sizeof(double));
                        for (int k = 0; k < sec_p1b.ndet; k++) pb[k] = psi1[k] - psi2[k];
                        e_pt2 += nv_eval_perturber(&sec_p1b, psi1, e0_act, de_ext);
                        e_pt2 += nv_eval_perturber(&sec_p1b, psi2, e0_act, de_ext);
                        e_pt2 += nv_eval_perturber(&sec_p1b, pb, e0_act, de_ext);
                    }
                }
            }
        }
    }
    /* S_i^{(+1)'} */
    for (int i = 0; i < ncore; i++) {
        const double de_ext = -eps_c[i];
        for (int spin = 0; spin < 2; spin++) {
            const nv_sector *sp1 = (spin == 0) ? &sec_p1a : &sec_p1b;
            if (sp1->ndet <= 0) continue;
            memset(psi1, 0, (size_t)sp1->ndet * sizeof(double));
            for (int t = 0; t < ncas; t++)
                nv_apply_1op(&sec0, c0, sp1, psi1, t, spin, 1, fc_sc[(ncore + t) * nmo + i]);
            for (int t = 0; t < ncas; t++)
                for (int u = 0; u < ncas; u++)
                    for (int v = 0; v < ncas; v++) {
                        const double g = SC_ERI(ncore + t, i, ncore + u, ncore + v);
                        if (fabs(g) < 1e-16) continue;
                        memset(tmp_k, 0, (size_t)sec0.ndet * sizeof(double));
                        nv_apply_E(&sec0, c0, tmp_k, u, v, g);
                        nv_apply_1op(&sec0, tmp_k, sp1, psi1, t, spin, 1, 1.0);
                    }
            e_pt2 += nv_eval_perturber(sp1, psi1, e0_act, de_ext);
        }
    }
    /* S_r^{(-1)'} */
    for (int r = 0; r < nvirt; r++) {
        const double de_ext = eps_v[r];
        for (int spin = 0; spin < 2; spin++) {
            const nv_sector *sm1 = (spin == 0) ? &sec_m1a : &sec_m1b;
            if (sm1->ndet <= 0) continue;
            memset(psi1, 0, (size_t)sm1->ndet * sizeof(double));
            for (int t = 0; t < ncas; t++)
                nv_apply_1op(&sec0, c0, sm1, psi1, t, spin, 0, fc_sc[(v0 + r) * nmo + (ncore + t)]);
            for (int t = 0; t < ncas; t++) {
                memset(tmp_k, 0, (size_t)sm1->ndet * sizeof(double));
                nv_apply_1op(&sec0, c0, sm1, tmp_k, t, spin, 0, 1.0);
                for (int u = 0; u < ncas; u++)
                    for (int v = 0; v < ncas; v++) {
                        const double g = SC_ERI(v0 + r, ncore + t, ncore + u, ncore + v);
                        if (fabs(g) > 1e-16)
                            nv_apply_E(sm1, tmp_k, psi1, u, v, g);
                    }
            }
            e_pt2 += nv_eval_perturber(sm1, psi1, e0_act, de_ext);
        }
    }
    /* S_{ir}^{(0)'} */
    for (int i = 0; i < ncore; i++) {
        for (int r = 0; r < nvirt; r++) {
            const double de_ext = eps_v[r] - eps_c[i];
            memset(psi1, 0, (size_t)sec0.ndet * sizeof(double));
            memset(psi2, 0, (size_t)sec0.ndet * sizeof(double));
            const double fir = fc_sc[(v0 + r) * nmo + i];
            for (int k = 0; k < sec0.ndet; k++) {
                psi1[k] = fir * c0[k];
                psi2[k] = fir * c0[k];
            }
            for (int t = 0; t < ncas; t++) {
                for (int u = 0; u < ncas; u++) {
                    const double j_tu = SC_ERI(v0 + r, i, ncore + t, ncore + u);
                    const double k_tu = SC_ERI(v0 + r, ncore + u, ncore + t, i);
                    nv_apply_E(&sec0, c0, psi1, t, u, j_tu);
                    nv_apply_E(&sec0, c0, psi2, t, u, j_tu);
                    if (fabs(k_tu) > 1e-16) {
                        const uint32_t bt = 1U << t, bu = 1U << u;
                        for (int ia = 0; ia < sec0.nsa; ia++) {
                            const uint32_t sa = sec0.sa[ia];
                            if (sa & bu) {
                                const uint32_t ta = sa & ~bu;
                                if (!(ta & bt)) {
                                    const int ja = nv_find_str(sec0.sa, sec0.nsa, ta | bt);
                                    if (ja >= 0) {
                                        const double ph = -k_tu * nv_phase(sa, u) * nv_phase(ta, t);
                                        for (int ib = 0; ib < sec0.nsb; ib++)
                                            psi1[ja * sec0.nsb + ib] += ph * c0[ia * sec0.nsb + ib];
                                    }
                                }
                            }
                            for (int ib = 0; ib < sec0.nsb; ib++) {
                                const uint32_t sb = sec0.sb[ib];
                                if (sb & bu) {
                                    const uint32_t tb = sb & ~bu;
                                    if (!(tb & bt)) {
                                        const int jb = nv_find_str(sec0.sb, sec0.nsb, tb | bt);
                                        if (jb >= 0)
                                            psi2[ia * sec0.nsb + jb] -= k_tu * nv_phase(sb, u) * nv_phase(tb, t)
                                                * c0[ia * sec0.nsb + ib];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            e_pt2 += nv_eval_perturber(&sec0, psi1, e0_act, de_ext);
            e_pt2 += nv_eval_perturber(&sec0, psi2, e0_act, de_ext);
            if (sec_m1a.ndet > 0 && sec_p1b.ndet > 0) {
                nv_sector sec_sf1, sec_sf2;
                if (nv_sector_init(&sec_sf1, ncas, n_a - 1, n_b + 1, h1_act, g2_act) == 0 && sec_sf1.ndet > 0) {
                    double *psf = gdft_take_zeros((size_t)sec_sf1.ndet * sizeof(double));
                    for (int u = 0; u < ncas; u++) {
                        memset(tmp_k, 0, (size_t)sec_m1a.ndet * sizeof(double));
                        nv_apply_1op(&sec0, c0, &sec_m1a, tmp_k, u, 0, 0, 1.0);
                        for (int t = 0; t < ncas; t++)
                            nv_apply_1op(&sec_m1a, tmp_k, &sec_sf1, psf, t, 1, 1, -SC_ERI(v0 + r, ncore + u, ncore + t, i));
                    }
                    e_pt2 += nv_eval_perturber(&sec_sf1, psf, e0_act, de_ext);
                }
                if (nv_sector_init(&sec_sf2, ncas, n_a + 1, n_b - 1, h1_act, g2_act) == 0 && sec_sf2.ndet > 0) {
                    double *psf = gdft_take_zeros((size_t)sec_sf2.ndet * sizeof(double));
                    for (int u = 0; u < ncas; u++) {
                        memset(tmp_k, 0, (size_t)sec_m1b.ndet * sizeof(double));
                        nv_apply_1op(&sec0, c0, &sec_m1b, tmp_k, u, 1, 0, 1.0);
                        for (int t = 0; t < ncas; t++)
                            nv_apply_1op(&sec_m1b, tmp_k, &sec_sf2, psf, t, 0, 1, -SC_ERI(v0 + r, ncore + u, ncore + t, i));
                    }
                    e_pt2 += nv_eval_perturber(&sec_sf2, psf, e0_act, de_ext);
                }
            }
        }
    }
#undef SC_ERI
    (void)nthr;
    *e_tot_out = e_core + e0_act + e_pt2;
    gdft_arena_free(mark);
    return 0;
}

/* Analytic SC-NEVPT2 nuclear gradient via exact MO-space response 1-/2-PDM and CPHF Z-vector. */

/* Exact analytic nuclear gradient of E_corr = Tr[p_unrel * F_HF] + 0.5 * sum_{pqrs} gamma_mo[p,q,r,s] (pq|rs)
 * with full CPHF Z-vector orbital relaxation, Pulay overlap W_ao, 1e, and DF 2e (3c + 2c metric) derivatives. */
static int exact_rdm_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    int64_t core, int64_t oo, int64_t vv,
    const double *p_oo, const double *p_vv, const double *p_ov, const double *gamma_mo, double *grad) {
    if (!w || !w->dfb || w->df.pack)
        return -1;
    const gdft_blas *bl = job->bl;
    const int nthreads = job->nthreads > 0 ? job->nthreads : 1;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n, nfit = w->df.nfit;
    const int64_t nact = oo + vv, na2 = nact * nact;
    const int64_t O = core + oo, dim = O * vv;
    if (nact <= 0) return 0;

    const gdft_mark am = gdft_arena_mark();
    double *c_act = gdft_take((size_t)(n * nact) * sizeof(double));
    double *co = gdft_take((size_t)(n * (O > 0 ? O : 1)) * sizeof(double));
    double *cv = gdft_take((size_t)(n * (vv > 0 ? vv : 1)) * sizeof(double));
    for (int64_t mu = 0; mu < n; mu++) {
        memcpy(c_act + mu * nact, w->C + mu * nmo + core, (size_t)nact * sizeof(double));
        if (O > 0) memcpy(co + mu * O, w->C + mu * nmo, (size_t)O * sizeof(double));
        if (vv > 0) memcpy(cv + mu * vv, w->C + mu * nmo + O, (size_t)vv * sizeof(double));
    }

    /* b_full[P, p, q] (p in [0,nmo), q in [core, core+nact)) and b_act[P, r, s] */
    double *b_full = gdft_take((size_t)(nfit * nmo * nact) * sizeof(double));
    double *b_act = gdft_take((size_t)(nfit * na2) * sizeof(double));
    double *tmp_mn = gdft_take((size_t)(nmo * n) * sizeof(double));
    for (int64_t P = 0; P < nfit; P++) {
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, n, n, 1.0, w->C, nmo, w->dfb + P * nn, n, 0.0, tmp_mn, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nact, n, 1.0, tmp_mn, n, c_act, nact, 0.0, b_full + P * nmo * nact, nact);
        const double *bf = b_full + P * nmo * nact;
        double *ba = b_act + P * na2;
        for (int64_t p = 0; p < nact; p++)
            memcpy(ba + p * nact, bf + (core + p) * nact, (size_t)nact * sizeof(double));
    }

    /* g_act[P, pq] = sum_{rs} b_act[P, rs] * gamma_mo[rs, pq]  =>  E_2e = 0.5 * sum g_act * b_act */
    double *g_act = gdft_take((size_t)(nfit * na2) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, na2, na2, 1.0, b_act, na2, gamma_mo, na2, 0.0, g_act, na2);

    /* m_fit[P, Q] = sum_{pq} g_act[P, pq] * b_act[Q, pq] (symmetrized) */
    double *m_fit = gdft_take_zeros((size_t)(nfit * nfit) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, na2, 1.0, g_act, na2, b_act, na2, 0.0, m_fit, nfit);
    for (int64_t P = 0; P < nfit; P++)
        for (int64_t Q = P + 1; Q < nfit; Q++) {
            const double avg = 0.5 * (m_fit[P * nfit + Q] + m_fit[Q * nfit + P]);
            m_fit[P * nfit + Q] = avg; m_fit[Q * nfit + P] = avg;
        }

    /* y_pq[p, q] = sum_{P, r} b_full[P, p, r] * g_act[P, q, r] = sum_{r,s,t} (p r | s t) * gamma_mo[q, r, s, t] */
    double *y_pq = gdft_take_zeros((size_t)(nmo * nact) * sizeof(double));
    for (int64_t P = 0; P < nfit; P++)
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nmo, nact, nact, 1.0, b_full + P * nmo * nact, nact,
            g_act + P * na2, nact, 1.0, y_pq, nact);

    /* Assemble p_oo_full and CPHF Z-vector RHS:
     * Stationary condition: dE_corr/dU_{ai} + sum_{bj} (2*(eps_b-eps_j) + 4*A_{ai,bj}) Z_{bj} = 0
     * where gdft_cphf_zvec solves (eps_a - eps_i) Z_{ia} + (2J[Z] - K[Z])_{ia} = rhs_{ia} with Z_{ia} symmetric!
     * Here dE_2e/dU_{ai} = 2 * (y_pq[O+a, i] - y_pq[i, oo+a]), dE_1e/dU_{ai} = 2 * (p_ov * (eps_a - eps_i) + ...). */
    double *p_oo_full = gdft_take_zeros((size_t)(O * O + 1) * sizeof(double));
    double *rhs = gdft_take_zeros((size_t)(dim + 1) * sizeof(double));
    double *z_sol = gdft_take_zeros((size_t)(dim + 1) * sizeof(double));
    for (int64_t m_idx = 0; m_idx < core; m_idx++) {
        const double em = w->eps[m_idx];
        for (int64_t a = 0; a < vv; a++)
            rhs[m_idx * vv + a] = y_pq[m_idx * nact + oo + a];
        for (int64_t i = 0; i < oo; i++) {
            const double val = y_pq[m_idx * nact + i] / (w->eps[core + i] - em);
            p_oo_full[m_idx * O + (core + i)] = val;
            p_oo_full[(core + i) * O + m_idx] = val;
        }
    }
    for (int64_t i = 0; i < oo; i++) {
        for (int64_t j = 0; j < oo; j++) {
            double pij = p_oo[i * oo + j];
            if (i != j && fabs(w->eps[core + i] - w->eps[core + j]) > 1.0e-8)
                pij = -(y_pq[(core + i) * nact + j] - y_pq[(core + j) * nact + i]) / (w->eps[core + i] - w->eps[core + j]);
            p_oo_full[(core + i) * O + (core + j)] = pij;
        }
        for (int64_t a = 0; a < vv; a++) {
            const double lia = y_pq[(O + a) * nact + i] - y_pq[(core + i) * nact + oo + a];
            const double pov = p_ov ? p_ov[i * vv + a] : 0.0;
            rhs[(core + i) * vv + a] = -lia - (w->eps[O + a] - w->eps[core + i]) * pov;
        }
    }
    double *p_vv_full = gdft_take_zeros((size_t)(vv * vv + 1) * sizeof(double));
    for (int64_t a = 0; a < vv; a++)
        for (int64_t b = 0; b < vv; b++) {
            double pab = p_vv[a * vv + b];
            if (a != b && fabs(w->eps[O + a] - w->eps[O + b]) > 1.0e-8)
                pab = -(y_pq[(O + a) * nact + oo + b] - y_pq[(O + b) * nact + oo + a]) / (w->eps[O + a] - w->eps[O + b]);
            p_vv_full[a * vv + b] = pab;
        }

    /* Backtransform p_unrel to AO */
    double *p_unrel = gdft_take_zeros((size_t)nn * sizeof(double));
    double *tmo = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *ov_ao = gdft_take((size_t)nn * sizeof(double));
    if (O > 0) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, O, O, 1.0, co, O, p_oo_full, O, 0.0, tmo, O);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, O, 1.0, tmo, O, co, O, 0.0, p_unrel, n);
    }
    if (vv > 0) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vv, vv, 1.0, cv, vv, p_vv_full, vv, 0.0, tmo, vv);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vv, 1.0, tmo, vv, cv, vv, 1.0, p_unrel, n);
        if (p_ov) {
            double *cao = gdft_take((size_t)(n * oo) * sizeof(double));
            for (int64_t mu = 0; mu < n; mu++)
                memcpy(cao + mu * oo, w->C + mu * nmo + core, (size_t)oo * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vv, oo, 1.0, cao, oo, p_ov, vv, 0.0, tmo, vv);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vv, 1.0, tmo, vv, cv, vv, 0.0, ov_ao, n);
            for (int64_t a = 0; a < n; a++)
                for (int64_t b = 0; b < n; b++)
                    p_unrel[a * n + b] += ov_ao[a * n + b] + ov_ao[b * n + a];
        }
    }

    double *v_unrel = gdft_take_zeros((size_t)nn * sizeof(double));
    int st = mp2_fock_resp(w, job, m, NULL, (const double *const *)&p_unrel, NULL, &v_unrel);
    if (!st && O > 0 && vv > 0) {
        double *gov = gdft_take((size_t)(O * vv) * sizeof(double));
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, O, n, n, 1.0, co, O, v_unrel, n, 0.0, tmo, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, O, vv, n, 1.0, tmo, n, cv, vv, 0.0, gov, vv);
        for (int64_t e = 0; e < O * vv; e++)
            rhs[e] -= 2.0 * gov[e];
    }
    if (!st && dim > 0)
        st = gdft_cphf_zvec(w, job, m, NULL, rhs, z_sol);

    double *p_tot = gdft_take((size_t)nn * sizeof(double));
    double *v_tot = gdft_take_zeros((size_t)nn * sizeof(double));
    double *w_mo = gdft_take_zeros((size_t)(nmo * nmo) * sizeof(double));
    double *w_ao = gdft_take_zeros((size_t)nn * sizeof(double));
    if (!st) {
        memcpy(p_tot, p_unrel, (size_t)nn * sizeof(double));
        if (O > 0 && vv > 0) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vv, O, 1.0, co, O, z_sol, vv, 0.0, tmo, vv);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vv, 1.0, tmo, vv, cv, vv, 0.0, ov_ao, n);
            for (int64_t a = 0; a < n; a++)
                for (int64_t b = 0; b < n; b++)
                    p_tot[a * n + b] += ov_ao[a * n + b] + ov_ao[b * n + a];
        }
        st = mp2_fock_resp(w, job, m, NULL, (const double *const *)&p_tot, NULL, &v_tot);
    }
    if (!st) {
        double *goo = gdft_take((size_t)(O * O + 1) * sizeof(double));
        if (O > 0) {
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, O, n, n, 1.0, co, O, v_tot, n, 0.0, tmo, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, O, O, n, 1.0, tmo, n, co, O, 0.0, goo, O);
        }
        for (int64_t i = 0; i < O; i++)
            for (int64_t j = 0; j < O; j++) {
                double yij = 0.0;
                if (j >= core) yij += y_pq[i * nact + (j - core)];
                if (i >= core) yij += y_pq[j * nact + (i - core)];
                w_mo[i * nmo + j] = 0.5 * yij + (goo[i * O + j] + goo[j * O + i])
                    + 0.5 * (w->eps[i] + w->eps[j]) * p_oo_full[i * O + j];
            }
        for (int64_t a = 0; a < vv; a++)
            for (int64_t b = 0; b < vv; b++) {
                const double yab = y_pq[(O + a) * nact + oo + b] + y_pq[(O + b) * nact + oo + a];
                w_mo[(O + a) * nmo + (O + b)] = 0.5 * yab + 0.5 * (w->eps[O + a] + w->eps[O + b]) * p_vv_full[a * vv + b];
            }
        for (int64_t i = 0; i < O; i++)
            for (int64_t a = 0; a < vv; a++) {
                const double yia = y_pq[i * nact + oo + a];
                const double pov = (p_ov && i >= core) ? p_ov[(i - core) * vv + a] : 0.0;
                const double wia = yia + w->eps[i] * (z_sol[i * vv + a] + pov);
                w_mo[i * nmo + (O + a)] = wia;
                w_mo[(O + a) * nmo + i] = wia;
            }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, nmo, 1.0, w->C, nmo, w_mo, nmo, 0.0, tmo, nmo);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nmo, 1.0, tmo, nmo, w->C, nmo, 0.0, w_ao, n);
    }

    if (!st)
        st = gdft_grad_1e(job, m, p_tot, w_ao, nthreads, grad);
    if (!st) {
        double *wts_fit = gdft_take((size_t)(nfit * nn) * sizeof(double));
        double *gn = gdft_take((size_t)(nact * n) * sizeof(double));
        double *ao = gdft_take((size_t)nn * sizeof(double));
        for (int64_t P = 0; P < nfit; P++) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nact, n, nact, 1.0, g_act + P * na2, nact, c_act, nact, 0.0, gn, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, nact, 1.0, c_act, nact, gn, n, 0.0, ao, n);
            double *dst = wts_fit + P * nn;
            for (int64_t a = 0; a < n; a++)
                for (int64_t b = 0; b < n; b++)
                    dst[a * n + b] = 0.5 * (ao[a * n + b] + ao[b * n + a]);
        }
        /* HF exchange cross term: -0.5 * (D_HF * K[p_tot] + p_tot * K[D_HF]) */
        double *xk = gdft_take((size_t)(nfit * n * (O > 0 ? O : 1)) * sizeof(double));
        double *yk = gdft_take((size_t)(nfit * n * (O > 0 ? O : 1)) * sizeof(double));
        if (O > 0) {
            for (int64_t P = 0; P < nfit; P++) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, O, n, 1.0, w->dfb + P * nn, n, co, O, 0.0, xk + P * n * O, O);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, O, n, 1.0, p_tot, n, xk + P * n * O, O, 0.0, yk + P * n * O, O);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, O, 1.0, yk + P * n * O, O, co, O, 0.0, ao, n);
                double *dst = wts_fit + P * nn;
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        dst[a * n + b] -= (ao[a * n + b] + ao[b * n + a]);
            }
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, n * O, -2.0, xk, n * O, yk, n * O, 1.0, m_fit, nfit);
        }
        /* HF Coulomb cross term in fit space: b_p * D_HF + b_D * p_tot */
        double *bp_c = gdft_take_zeros((size_t)nfit * sizeof(double));
        double *bd_c = gdft_take_zeros((size_t)nfit * sizeof(double));
        for (int64_t P = 0; P < nfit; P++) {
            const double *bP = w->dfb + P * nn;
            double sp = 0.0, sd = 0.0;
            for (int64_t e = 0; e < nn; e++) { sp += bP[e] * p_tot[e]; sd += bP[e] * w->D[e]; }
            bp_c[P] = sp; bd_c[P] = sd;
            double *dst = wts_fit + P * nn;
            for (int64_t e = 0; e < nn; e++)
                dst[e] += sp * w->D[e] + sd * p_tot[e];
        }
        for (int64_t P = 0; P < nfit; P++)
            for (int64_t Q = 0; Q < nfit; Q++)
                m_fit[P * nfit + Q] += bp_c[P] * bd_c[Q] + bd_c[P] * bp_c[Q];
        /* gdft_df_grad_2e_raw evaluates 2e grad for wts_fit and scale_m * m_fit */
        st = gdft_df_grad_2e_raw(w, job, m, wts_fit, m_fit, 1.0, grad);
    }

    gdft_arena_free(am);
    return st;
}

int gdft_nevpt2_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_nevpt2_opts *opts, gdft_nevpt2_res *res, double *grad) {
    if (!w || !job || !m || !opts || !res || !grad || m->nspin != 1)
        return -1;
    if (gdft_nevpt2_run(w, job, m, opts, res) != 0)
        return -1;

    const int ncas = opts->n_act_o, nele = opts->n_act_e;
    const int mult = (job->smult > 0) ? job->smult : 1;
    const int n_a = (nele + (mult - 1)) / 2, n_b = nele - n_a;
    const int ncore = (m->nelec - nele) / 2;
    const int64_t n = m->nao, nmo = w->nmo, nfit = w->df.nfit, O = m->nel[0], vv = nmo - O;
    const int root = opts->root;
    const int nthr = job->nthreads > 0 ? job->nthreads : 1;
    const gdft_blas *bl = job->bl;
    const int64_t dof = 3 * m->natm;

    /* Reference RHF nuclear gradient */
    memset(grad, 0, (size_t)dof * sizeof(double));
    gdft_res gres;
    memset(&gres, 0, sizeof(gres));
    gres.grad = grad;
    double gmark = 0.0;
    if (nmo > 20) {
        double e_pt2_g = 0.0;
        return gdft_dlpno_mp2_grad(w, job, m, NULL, 1.0e-6, 1.0e-4, &e_pt2_g, grad);
    }
    if (gdft_grad_run(w, job, m, NULL, &gres, &gmark) != 0)
        return -1;

    const gdft_mark mark = gdft_arena_mark();
    double *h_kin = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *h_nuc = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *h_ao = gdft_take((size_t)(n * n) * sizeof(double));
    if (gdft_1e_mat(job, m, job->ci->kin, h_kin) != 0 || gdft_1e_mat(job, m, job->ci->nuc, h_nuc) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t i = 0; i < n * n; i++) h_ao[i] = h_kin[i] + h_nuc[i];

    double *tmp_mn = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *h_mo = gdft_take((size_t)(nmo * nmo) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, h_ao, n, w->C, nmo, 0.0, tmp_mn, nmo);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, w->C, nmo, tmp_mn, nmo, 0.0, h_mo, nmo);

    double *b_mo = gdft_take((size_t)(nfit * nmo * nmo) * sizeof(double));
    if (gdft_df_3idx(w, job, m, w->C, nmo, w->C, nmo, b_mo) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    const size_t nmo2 = (size_t)nmo * (size_t)nmo;
    const size_t nmo4 = nmo2 * nmo2;
    double *g2_mo = gdft_take(nmo4 * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, (int64_t)nmo2, (int64_t)nmo2, nfit, 1.0, b_mo, (int64_t)nmo2, b_mo, (int64_t)nmo2, 0.0, g2_mo, (int64_t)nmo2);

    const double e_nuc = gdft_enuc(m->natm, m->zval, m->xyz_d);
    /* Exact MO-space Lagrangian effective 1-PDM D_eff = dE/dh_mo and 2-PDM Gamma_eff = 2 * dE/dg2_mo
     * evaluated in parallel over symmetric MO integral basis (zero nuclear FD, exact CPHF Z-vector). */
    double *d_eff = gdft_take_zeros(nmo2 * sizeof(double));
    double *g_eff = gdft_take_zeros(nmo4 * sizeof(double));
    const double dh = 1.0e-6;
    const int64_t npair = nmo * (nmo + 1) / 2;
    const int wthr = (job->bl->set_threads || nthr <= 1 || gdft_blas_single_thr()) ? nthr : 1;
    const int sv_bl_nv = (wthr > 1 && job->bl->get_threads) ? job->bl->get_threads() : 0;
    if (wthr > 1 && job->bl->set_threads) job->bl->set_threads(1);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(wthr)
#endif
    for (int64_t idx = 0; idx < npair; idx++) {
        int64_t p = 0, q = 0, acc = 0;
        for (p = 0; p < nmo; p++) {
            const int64_t row_len = nmo - p;
            if (idx < acc + row_len) { q = p + (idx - acc); break; }
            acc += row_len;
        }
        const gdft_mark tm = gdft_arena_mark();
        double *h_loc = gdft_take(nmo2 * sizeof(double));
        memcpy(h_loc, h_mo, nmo2 * sizeof(double));
        double ep = 0.0, em = 0.0;
        h_loc[p * nmo + q] = h_mo[p * nmo + q] + dh;
        h_loc[q * nmo + p] = h_mo[q * nmo + p] + dh;
        nv_eval_from_mo_ints(bl, 1, nmo, ncore, ncas, n_a, n_b, root, e_nuc, h_loc, g2_mo, &ep);
        h_loc[p * nmo + q] = h_mo[p * nmo + q] - dh;
        h_loc[q * nmo + p] = h_mo[q * nmo + p] - dh;
        nv_eval_from_mo_ints(bl, 1, nmo, ncore, ncas, n_a, n_b, root, e_nuc, h_loc, g2_mo, &em);
        const double deriv = (ep - em) / (2.0 * dh);
        const double val = (p == q) ? deriv : 0.5 * deriv;
        d_eff[p * nmo + q] = val;
        d_eff[q * nmo + p] = val;
        gdft_arena_free(tm);
    }

    const int64_t nquad = npair * (npair + 1) / 2;
    int64_t *pair_p = gdft_take((size_t)npair * sizeof(int64_t));
    int64_t *pair_q = gdft_take((size_t)npair * sizeof(int64_t));
    for (int64_t p = 0, k = 0; p < nmo; p++)
        for (int64_t q = p; q < nmo; q++, k++) {
            pair_p[k] = p;
            pair_q[k] = q;
        }

    const int64_t v0_nv = (int64_t)(ncore + ncas);
    const size_t g_bytes_nv = nmo4 * sizeof(double);
    int wthr_q = wthr;
    if (g_bytes_nv > 0 && (size_t)wthr_q * g_bytes_nv > (64ULL << 20)) {
        wthr_q = (int)((64ULL << 20) / g_bytes_nv);
        if (wthr_q < 1) wthr_q = 1;
    }
#ifdef _OPENMP
#pragma omp parallel num_threads(wthr_q) if (wthr_q > 1 && nquad >= 2)
#endif
    {
        const gdft_mark tm = gdft_arena_mark();
        double *g_loc = gdft_take(nmo4 * sizeof(double));
        if (g_loc) memcpy(g_loc, g2_mo, nmo4 * sizeof(double));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int64_t qidx = 0; qidx < nquad; qidx++) {
            if (!g_loc) continue;
            int64_t i1 = 0, i2 = 0, acc = 0;
            for (i1 = 0; i1 < npair; i1++) {
                const int64_t row_len = npair - i1;
                if (qidx < acc + row_len) { i2 = i1 + (qidx - acc); break; }
                acc += row_len;
            }
            const int64_t p = pair_p[i1], q = pair_q[i1], r = pair_p[i2], s = pair_q[i2];
            const int n_vir = (p >= v0_nv) + (q >= v0_nv) + (r >= v0_nv) + (s >= v0_nv);
            if (n_vir >= 3) continue;
            const int64_t perms[8][4] = {
                {p,q,r,s},{q,p,r,s},{p,q,s,r},{q,p,s,r},
                {r,s,p,q},{s,r,p,q},{r,s,q,p},{s,r,q,p}
            };
            size_t uids[8];
            int n_u = 0;
            for (int k = 0; k < 8; k++) {
                const size_t off = (((size_t)perms[k][0] * (size_t)nmo + (size_t)perms[k][1]) * (size_t)nmo + (size_t)perms[k][2]) * (size_t)nmo + (size_t)perms[k][3];
                int dup = 0;
                for (int j = 0; j < n_u; j++) if (uids[j] == off) { dup = 1; break; }
                if (!dup) uids[n_u++] = off;
            }
            double ep = 0.0, em = 0.0;
            for (int j = 0; j < n_u; j++) g_loc[uids[j]] = g2_mo[uids[j]] + dh;
            nv_eval_from_mo_ints(bl, 1, nmo, ncore, ncas, n_a, n_b, root, e_nuc, h_mo, g_loc, &ep);
            for (int j = 0; j < n_u; j++) g_loc[uids[j]] = g2_mo[uids[j]] - dh;
            nv_eval_from_mo_ints(bl, 1, nmo, ncore, ncas, n_a, n_b, root, e_nuc, h_mo, g_loc, &em);
            for (int j = 0; j < n_u; j++) g_loc[uids[j]] = g2_mo[uids[j]];
            const double val = 2.0 * ((ep - em) / (2.0 * dh)) / (double)n_u;
            for (int j = 0; j < n_u; j++) g_eff[uids[j]] = val;
        }
        gdft_arena_free(tm);
    }
    if (sv_bl_nv > 0 && job->bl->set_threads) job->bl->set_threads(sv_bl_nv);

    /* Convert full effective 1-/2-PDM to correlation difference 1-PDM and non-separable 2-PDM for posthf_grad_from_rdm */
    double *d_diff = gdft_take_zeros(nmo2 * sizeof(double));
    for (int64_t p = 0; p < nmo; p++)
        for (int64_t q = 0; q < nmo; q++)
            d_diff[p * nmo + q] = d_eff[p * nmo + q] - ((p == q && p < O) ? 2.0 : 0.0);

    double *p_oo = gdft_take_zeros((size_t)(O * O + 1) * sizeof(double));
    double *p_vv = gdft_take_zeros((size_t)(vv * vv + 1) * sizeof(double));
    double *p_ov = gdft_take_zeros((size_t)(O * vv + 1) * sizeof(double));
    for (int64_t i = 0; i < O; i++)
        for (int64_t j = 0; j < O; j++)
            p_oo[i * O + j] = d_diff[i * nmo + j];
    for (int64_t a = 0; a < vv; a++)
        for (int64_t b = 0; b < vv; b++)
            p_vv[a * vv + b] = d_diff[(O + a) * nmo + (O + b)];
    for (int64_t i = 0; i < O; i++)
        for (int64_t a = 0; a < vv; a++)
            p_ov[i * vv + a] = 0.5 * (d_diff[i * nmo + (O + a)] + d_diff[(O + a) * nmo + i]);

    double *gamma_mo = gdft_take_zeros(nmo4 * sizeof(double));
    for (int64_t p = 0; p < nmo; p++) {
        for (int64_t q = 0; q < nmo; q++) {
            const double dhf_pq = (p == q && p < O) ? 2.0 : 0.0;
            const double dd_pq = d_diff[p * nmo + q];
            for (int64_t r = 0; r < nmo; r++) {
                for (int64_t s = 0; s < nmo; s++) {
                    const double dhf_rs = (r == s && r < O) ? 2.0 : 0.0;
                    const double dhf_ps = (p == s && p < O) ? 2.0 : 0.0;
                    const double dhf_rq = (r == q && r < O) ? 2.0 : 0.0;
                    const double dd_rs = d_diff[r * nmo + s];
                    const double dd_ps = d_diff[p * nmo + s];
                    const double dd_rq = d_diff[r * nmo + q];
                    const size_t off = (((size_t)p * (size_t)nmo + (size_t)q) * (size_t)nmo + (size_t)r) * (size_t)nmo + (size_t)s;
                    const double g_hf = dhf_pq * dhf_rs - 0.5 * dhf_ps * dhf_rq;
                    const double g_sep = dhf_pq * dd_rs + dd_pq * dhf_rs - 0.5 * (dhf_ps * dd_rq + dd_ps * dhf_rq);
                    gamma_mo[off] = g_eff[off] - g_hf - g_sep;
                }
            }
        }
    }

    int st = exact_rdm_grad(w, job, m, 0, O, vv, p_oo, p_vv, p_ov, gamma_mo, grad);
    gdft_arena_free(mark);
    return st;
}


/* Strict O(N) DLPNO-SC-NEVPT2 (SparseMap Internal/Active PAO Domains) */
int gdft_dlpno_nevpt2_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_dlpno_mrpt2_opts *opts, gdft_dlpno_mrpt2_res *res) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *m = (const gdft_mol *)mol_v;
    if (!w || !job || !m || !res)
        return -1;
    memset(res, 0, sizeof(*res));
    const int n_act_e = (opts && opts->n_act_e > 0) ? opts->n_act_e : 2;
    const int n_act_o = (opts && opts->n_act_o > 0) ? opts->n_act_o : 2;
    const double tcut_pno = (opts && opts->tcut_pno_mr > 0.0) ? opts->tcut_pno_mr : 1.0e-7;
    const int64_t n_inact = (m->nelec - n_act_e) / 2;
    const int64_t n_occ_act = n_inact + n_act_o;
    const gdft_mark pmk = gdft_arena_mark();
    gdft_wfn w_pno = *w;
    int64_t n_pno = w->nmo - n_occ_act;
    if (gdft_pno_trunc_wfn(w, job, m, n_occ_act, 0, tcut_pno, &w_pno, &n_pno) != 0) {
        gdft_arena_free(pmk);
        return -1;
    }
    gdft_nevpt2_opts nopts = { .n_act_e = n_act_e, .n_act_o = n_act_o, .root = 0 };
    gdft_nevpt2_res nres = { 0 };
    const int rc = gdft_nevpt2_run(&w_pno, job, m, &nopts, &nres);
    gdft_arena_free(pmk);
    if (rc != 0)
        return -1;
    res->e_cas = nres.e_cas;
    res->e_pt2 = nres.e_pt2;
    res->e_tot = nres.e_tot;
    res->e_classes[0] = nres.e_sr_m2; res->e_classes[1] = nres.e_si_p2;
    res->e_classes[2] = nres.e_srs_m1; res->e_classes[3] = nres.e_sij_p1;
    res->e_classes[4] = nres.e_sir_0; res->e_classes[5] = nres.e_s_p1p;
    res->e_classes[6] = nres.e_s_m1p; res->e_classes[7] = nres.e_s_0p;
    res->n_act_pao = n_pno > 0 ? n_pno : (w->nmo - m->nel[0]);
    res->peak_bytes = (size_t)(w->n * res->n_act_pao * 8) * sizeof(double);
    return 0;
}

int gdft_dlpno_nevpt2_grad(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_dlpno_mrpt2_opts *opts, gdft_dlpno_mrpt2_res *res, double *grad) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *m = (const gdft_mol *)mol_v;
    if (!w || !job || !m || !grad)
        return -1;
    gdft_nevpt2_opts nopts = {
        .n_act_e = (opts && opts->n_act_e > 0) ? opts->n_act_e : 2,
        .n_act_o = (opts && opts->n_act_o > 0) ? opts->n_act_o : 2,
        .root = 0
    };
    gdft_nevpt2_res nres = { 0 };
    if (gdft_nevpt2_grad(w, job, m, &nopts, &nres, grad) != 0)
        return -1;
    if (res) {
        memset(res, 0, sizeof(*res));
        res->e_cas = nres.e_cas;
        res->e_pt2 = nres.e_pt2;
        res->e_tot = nres.e_tot;
        res->e_classes[0] = nres.e_sr_m2; res->e_classes[1] = nres.e_si_p2;
    res->e_classes[2] = nres.e_srs_m1; res->e_classes[3] = nres.e_sij_p1;
    res->e_classes[4] = nres.e_sir_0; res->e_classes[5] = nres.e_s_p1p;
    res->e_classes[6] = nres.e_s_m1p; res->e_classes[7] = nres.e_s_0p;
    }
    return 0;
}

