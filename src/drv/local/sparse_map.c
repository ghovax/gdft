/* True O(N) SparseMap infrastructure and local 3-center integral engine for DLPNO-MP2 / DLPNO-CCSD(T). */
#include "../priv.h"
#include "gdft/gdft_posthf.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_fit.h"
#include "gdft_scratch.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef int (*smap_intg_fn)(double *, int *, int *, int *, int, int *, int, double *, void *, double *);

/* Flat int64_t metadata header packed in sm->ext_sh_pos (keeps gdft_smap ABI unchanged). */
enum {
    _SM_HDR_EXT_OFF = 0,
    _SM_HDR_EXT_IDX = 1,
    _SM_HDR_EXT_FN = 2,
    _SM_HDR_LMO_OFF = 3,
    _SM_HDR_LMO_IDX = 4,
    _SM_HDR_GAUX_OFF = 5,
    _SM_HDR_MAX_SH_FN = 6,
    _SM_HDR_SIZE = 8
};

static inline int smap_intg(int64_t fn, double *out, int *shs, const gdft_mol *m, const gdft_dfit *df,
    void *opt, double *wsp) {
    return ((smap_intg_fn)(intptr_t)fn)(out, NULL, shs, (int *)m->atm, m->natm, df->bas, (int)df->nsh,
        df->env, opt, wsp);
}

static int64_t smap_union_sorted(const int64_t *a, int64_t na, const int64_t *b, int64_t nb, int64_t *out) {
    int64_t ia = 0, ib = 0, n = 0;
    while (ia < na && ib < nb) {
        if (a[ia] < b[ib])
            out[n++] = a[ia++];
        else if (b[ib] < a[ia])
            out[n++] = b[ib++];
        else {
            out[n++] = a[ia++];
            ib++;
        }
    }
    while (ia < na)
        out[n++] = a[ia++];
    while (ib < nb)
        out[n++] = b[ib++];
    return n;
}

static int64_t smap_bsearch(const int64_t *arr, int64_t n, int64_t key) {
    int64_t lo = 0, hi = n - 1;
    while (lo <= hi) {
        const int64_t mid = lo + ((hi - lo) >> 1);
        const int64_t v = arr[mid];
        if (v == key)
            return mid;
        if (v < key)
            lo = mid + 1;
        else
            hi = mid - 1;
    }
    return -1;
}

static int smap_cmp_i64(const void *a, const void *b) {
    const int64_t va = *(const int64_t *)a, vb = *(const int64_t *)b;
    return (va > vb) - (va < vb);
}

/* Analytic Gaussian-primitive Differential Overlap Integral between AO shells s1 and s2. */
static double shell_pair_doi(const gdft_mol *m, int64_t s1, int64_t s2) {
    const int *b1 = m->bas + s1 * BAS_SLOTS;
    const int *b2 = m->bas + s2 * BAS_SLOTS;
    const int a1 = b1[ATOM_OF], a2 = b2[ATOM_OF];
    const double *r1 = m->xyz_d + (size_t)a1 * 3;
    const double *r2 = m->xyz_d + (size_t)a2 * 3;
    const double dx = r1[0] - r2[0], dy = r1[1] - r2[1], dz = r1[2] - r2[2];
    const double r2_dist = dx * dx + dy * dy + dz * dz;
    const int np1 = b1[NPRIM_OF], np2 = b2[NPRIM_OF];
    const double *e1 = m->env + b1[PTR_EXP], *c1 = m->env + b1[PTR_COEFF];
    const double *e2 = m->env + b2[PTR_EXP], *c2 = m->env + b2[PTR_COEFF];
    const double pi = 3.14159265358979323846;

    double w1_sum = 0.0, w2_sum = 0.0;
    for (int p = 0; p < np1; p++)
        w1_sum += c1[p] * c1[p] * pow(pi / (2.0 * e1[p]), 1.5);
    for (int q = 0; q < np2; q++)
        w2_sum += c2[q] * c2[q] * pow(pi / (2.0 * e2[q]), 1.5);
    if (w1_sum <= 1e-30 || w2_sum <= 1e-30)
        return 0.0;

    double ov = 0.0;
    for (int p = 0; p < np1; p++) {
        const double wp = c1[p] * c1[p] / w1_sum;
        const double ap = e1[p];
        for (int q = 0; q < np2; q++) {
            const double wq = c2[q] * c2[q] / w2_sum;
            const double aq = e2[q];
            const double asum = ap + aq;
            const double expo = (2.0 * ap * aq / asum) * r2_dist;
            if (expo > 60.0)
                continue;
            ov += wp * wq * pow(pi / (2.0 * asum), 1.5) * exp(-expo);
        }
    }
    return ov > 0.0 ? sqrt(ov) : 0.0;
}

typedef struct {
    double lo[3], cw[3];
    int64_t nc[3];
    int64_t *head, *next;
} smap_cells;

static void smap_cells_build(const gdft_mol *m, int64_t nbas, double cell_w, smap_cells *c) {
    double lo[3] = { 1e30, 1e30, 1e30 }, hi[3] = { -1e30, -1e30, -1e30 };
    for (int64_t s = 0; s < nbas; s++) {
        const double *r = m->xyz_d + (size_t)m->sh_atm[s] * 3;
        for (int k = 0; k < 3; k++) {
            if (r[k] < lo[k]) lo[k] = r[k];
            if (r[k] > hi[k]) hi[k] = r[k];
        }
    }
    const double base_w = cell_w > 1.0 ? cell_w : 1.0;
    for (int k = 0; k < 3; k++) {
        const double span = hi[k] - lo[k] + 1e-6;
        double w = base_w;
        int64_t n = (int64_t)ceil(span / w);
        if (n < 1) n = 1;
        if (n > 64) {
            n = 64;
            w = span / 64.0;
        }
        c->lo[k] = lo[k];
        c->cw[k] = w;
        c->nc[k] = n;
    }
    const int64_t ncell = c->nc[0] * c->nc[1] * c->nc[2];
    c->head = gdft_take((size_t)ncell * sizeof(int64_t));
    c->next = gdft_take((size_t)nbas * sizeof(int64_t));
    for (int64_t i = 0; i < ncell; i++)
        c->head[i] = -1;
    for (int64_t s = 0; s < nbas; s++) {
        const double *r = m->xyz_d + (size_t)m->sh_atm[s] * 3;
        int64_t ix = (int64_t)floor((r[0] - c->lo[0]) / c->cw[0]);
        int64_t iy = (int64_t)floor((r[1] - c->lo[1]) / c->cw[1]);
        int64_t iz = (int64_t)floor((r[2] - c->lo[2]) / c->cw[2]);
        if (ix < 0) ix = 0;
        if (ix >= c->nc[0]) ix = c->nc[0] - 1;
        if (iy < 0) iy = 0;
        if (iy >= c->nc[1]) iy = c->nc[1] - 1;
        if (iz < 0) iz = 0;
        if (iz >= c->nc[2]) iz = c->nc[2] - 1;
        const int64_t cid = (ix * c->nc[1] + iy) * c->nc[2] + iz;
        c->next[s] = c->head[cid];
        c->head[cid] = s;
    }
}

static inline void smap_cell_coords(const smap_cells *c, const double *r, int64_t *ix, int64_t *iy, int64_t *iz) {
    int64_t x = (int64_t)floor((r[0] - c->lo[0]) / c->cw[0]);
    int64_t y = (int64_t)floor((r[1] - c->lo[1]) / c->cw[1]);
    int64_t z = (int64_t)floor((r[2] - c->lo[2]) / c->cw[2]);
    if (x < 0) x = 0;
    if (x >= c->nc[0]) x = c->nc[0] - 1;
    if (y < 0) y = 0;
    if (y >= c->nc[1]) y = c->nc[1] - 1;
    if (z < 0) z = 0;
    if (z >= c->nc[2]) z = c->nc[2] - 1;
    *ix = x;
    *iy = y;
    *iz = z;
}

int gdft_smap_init(gdft_smap *sm, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const double *lmo_ao, const double *pao_ao, const int *pao_atm, const double *ovlp,
    int64_t o, int64_t npao, double t_cut_do, double t_cut_mkn) {
    (void)pao_ao;
    if (!sm || !w || !job || !m || !lmo_ao || !pao_atm || !ovlp || !job->ci || !job->ci->eri2c || !job->ci->eri3c)
        return -1;
    memset(sm, 0, sizeof(*sm));
    const int64_t n = m->nao, nbas = m->nbas;
    const int64_t naux_sh = w->df.nsh - nbas;
    const int natm = m->natm;
    if (naux_sh <= 0 || o <= 0)
        return -1;

    sm->n = n;
    sm->o = o;
    sm->npao = npao;
    sm->nbas = nbas;
    sm->naux_sh = naux_sh;
    sm->naux = w->df.naux;
    sm->natm = natm;

    sm->aux_sh_atm = malloc((size_t)naux_sh * sizeof(int));
    if (!sm->aux_sh_atm) {
        gdft_smap_free(sm, job);
        return -1;
    }
    for (int64_t q = 0; q < naux_sh; q++)
        sm->aux_sh_atm[q] = w->df.bas[(nbas + q) * BAS_SLOTS + ATOM_OF];

    const gdft_mark mark = gdft_arena_mark();

    /* Compute per-shell Gaussian bounding radii r_sh[s] = sqrt(45.0 / alpha_min) for exact DOI and Schwarz screening */
    double *r_sh = gdft_take((size_t)nbas * sizeof(double));
    double *doi_diag = gdft_take((size_t)nbas * sizeof(double));
    double max_r_sh = 1.0;
    for (int64_t s = 0; s < nbas; s++) {
        const int *bs = m->bas + s * BAS_SLOTS;
        const int np = bs[NPRIM_OF];
        const double *ex = m->env + bs[PTR_EXP];
        double amin = ex[0];
        for (int p = 1; p < np; p++)
            if (ex[p] < amin)
                amin = ex[p];
        if (amin < 1e-12)
            amin = 1e-12;
        const double rs = sqrt(45.0 / amin);
        r_sh[s] = rs;
        if (rs > max_r_sh)
            max_r_sh = rs;
        doi_diag[s] = shell_pair_doi(m, s, s);
    }

    /* Build 3D spatial cell list over AO shells */
    smap_cells cells;
    smap_cells_build(m, nbas, 2.0 * max_r_sh, &cells);

    /* Build sparse CSR AO-shell DOI matrix (exact zero outside r_sh[s1] + r_sh[s2]) */
    int64_t *doi_off = gdft_take_zeros((size_t)(nbas + 1) * sizeof(int64_t));
    for (int64_t s1 = 0; s1 < nbas; s1++) {
        const double *r1 = m->xyz_d + (size_t)m->sh_atm[s1] * 3;
        int64_t ix, iy, iz;
        smap_cell_coords(&cells, r1, &ix, &iy, &iz);
        int64_t cnt = 0;
        for (int64_t dx = -1; dx <= 1; dx++) {
            const int64_t jx = ix + dx;
            if (jx < 0 || jx >= cells.nc[0]) continue;
            for (int64_t dy = -1; dy <= 1; dy++) {
                const int64_t jy = iy + dy;
                if (jy < 0 || jy >= cells.nc[1]) continue;
                for (int64_t dz = -1; dz <= 1; dz++) {
                    const int64_t jz = iz + dz;
                    if (jz < 0 || jz >= cells.nc[2]) continue;
                    for (int64_t s2 = cells.head[(jx * cells.nc[1] + jy) * cells.nc[2] + jz]; s2 >= 0; s2 = cells.next[s2]) {
                        const double *r2 = m->xyz_d + (size_t)m->sh_atm[s2] * 3;
                        const double rx = r1[0] - r2[0], ry = r1[1] - r2[1], rz = r1[2] - r2[2];
                        const double rcut = r_sh[s1] + r_sh[s2];
                        if (rx * rx + ry * ry + rz * rz <= rcut * rcut)
                            cnt++;
                    }
                }
            }
        }
        doi_off[s1 + 1] = doi_off[s1] + cnt;
    }
    const int64_t doi_nnz = doi_off[nbas];
    int64_t *doi_idx = gdft_take((size_t)(doi_nnz > 0 ? doi_nnz : 1) * sizeof(int64_t));
    double *doi_val = gdft_take((size_t)(doi_nnz > 0 ? doi_nnz : 1) * sizeof(double));
    for (int64_t s1 = 0; s1 < nbas; s1++) {
        const double *r1 = m->xyz_d + (size_t)m->sh_atm[s1] * 3;
        const double d1 = doi_diag[s1];
        int64_t ix, iy, iz;
        smap_cell_coords(&cells, r1, &ix, &iy, &iz);
        int64_t pos = doi_off[s1];
        for (int64_t dx = -1; dx <= 1; dx++) {
            const int64_t jx = ix + dx;
            if (jx < 0 || jx >= cells.nc[0]) continue;
            for (int64_t dy = -1; dy <= 1; dy++) {
                const int64_t jy = iy + dy;
                if (jy < 0 || jy >= cells.nc[1]) continue;
                for (int64_t dz = -1; dz <= 1; dz++) {
                    const int64_t jz = iz + dz;
                    if (jz < 0 || jz >= cells.nc[2]) continue;
                    for (int64_t s2 = cells.head[(jx * cells.nc[1] + jy) * cells.nc[2] + jz]; s2 >= 0; s2 = cells.next[s2]) {
                        const double *r2 = m->xyz_d + (size_t)m->sh_atm[s2] * 3;
                        const double rx = r1[0] - r2[0], ry = r1[1] - r2[1], rz = r1[2] - r2[2];
                        const double rcut = r_sh[s1] + r_sh[s2];
                        if (rx * rx + ry * ry + rz * rz <= rcut * rcut) {
                            double nv = 1.0;
                            if (s1 != s2) {
                                const double denom = sqrt(d1 * doi_diag[s2]);
                                nv = denom > 1e-30 ? (shell_pair_doi(m, s1, s2) / denom) : 0.0;
                            }
                            doi_idx[pos] = s2;
                            doi_val[pos] = nv;
                            pos++;
                        }
                    }
                }
            }
        }
    }

    /* Build atom -> AO shell, atom -> PAO, and atom -> aux shell CSRs for O(1) domain assembly */
    int64_t *atm_sh_off = gdft_take_zeros((size_t)(natm + 1) * sizeof(int64_t));
    for (int64_t s = 0; s < nbas; s++) atm_sh_off[m->sh_atm[s] + 1]++;
    for (int a = 0; a < natm; a++) atm_sh_off[a + 1] += atm_sh_off[a];
    int64_t *atm_sh_idx = gdft_take((size_t)nbas * sizeof(int64_t));
    int64_t *atm_cur = gdft_take((size_t)natm * sizeof(int64_t));
    memcpy(atm_cur, atm_sh_off, (size_t)natm * sizeof(int64_t));
    for (int64_t s = 0; s < nbas; s++) atm_sh_idx[atm_cur[m->sh_atm[s]]++] = s;

    int64_t *atm_pao_off = gdft_take_zeros((size_t)(natm + 1) * sizeof(int64_t));
    for (int64_t p = 0; p < npao; p++) atm_pao_off[pao_atm[p] + 1]++;
    for (int a = 0; a < natm; a++) atm_pao_off[a + 1] += atm_pao_off[a];
    int64_t *atm_pao_idx = gdft_take((size_t)(npao > 0 ? npao : 1) * sizeof(int64_t));
    memcpy(atm_cur, atm_pao_off, (size_t)natm * sizeof(int64_t));
    for (int64_t p = 0; p < npao; p++) atm_pao_idx[atm_cur[pao_atm[p]]++] = p;

    int64_t *atm_aux_off = gdft_take_zeros((size_t)(natm + 1) * sizeof(int64_t));
    for (int64_t q = 0; q < naux_sh; q++) atm_aux_off[sm->aux_sh_atm[q] + 1]++;
    for (int a = 0; a < natm; a++) atm_aux_off[a + 1] += atm_aux_off[a];
    int64_t *atm_aux_idx = gdft_take((size_t)naux_sh * sizeof(int64_t));
    memcpy(atm_cur, atm_aux_off, (size_t)natm * sizeof(int64_t));
    for (int64_t q = 0; q < naux_sh; q++) atm_aux_idx[atm_cur[sm->aux_sh_atm[q]]++] = nbas + q;

    /* Compute Mulliken populations, LMO shell norms, and sparse LMO significant-shell CSR in O(N) scratch */
    double *sl = gdft_take((size_t)(n * o) * sizeof(double));
    if (!sl) {
        gdft_arena_free(mark);
        gdft_smap_free(sm, job);
        return -1;
    }
    job->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, ovlp, n, lmo_ao, o, 0.0, sl, o);

    const int full_domain = (t_cut_do <= 0.0 && t_cut_mkn <= 0.0);
    int64_t cap_atm = o * 32 + 64, cap_sh = o * 64 + 128, cap_pao = o * 64 + 128, cap_aux = o * 64 + 128;
    int64_t cap_lmo = o * 64 + 128;
    sm->atm_off = calloc((size_t)(o + 1), sizeof(int64_t));
    sm->atm_idx = malloc((size_t)cap_atm * sizeof(int64_t));
    sm->ao_sh_off = calloc((size_t)(o + 1), sizeof(int64_t));
    sm->ao_sh_idx = malloc((size_t)cap_sh * sizeof(int64_t));
    sm->pao_off = calloc((size_t)(o + 1), sizeof(int64_t));
    sm->pao_idx = malloc((size_t)cap_pao * sizeof(int64_t));
    sm->aux_sh_off = calloc((size_t)(o + 1), sizeof(int64_t));
    sm->aux_sh_idx = malloc((size_t)cap_aux * sizeof(int64_t));
    int64_t *lmo_sh_off = gdft_take_zeros((size_t)(o + 1) * sizeof(int64_t));
    int64_t *lmo_sh_idx = malloc((size_t)cap_lmo * sizeof(int64_t));
    if (!sm->atm_off || !sm->atm_idx || !sm->ao_sh_off || !sm->ao_sh_idx || !sm->pao_off || !sm->pao_idx
        || !sm->aux_sh_off || !sm->aux_sh_idx || !lmo_sh_idx) {
        free(lmo_sh_idx);
        gdft_arena_free(mark);
        gdft_smap_free(sm, job);
        return -1;
    }

    double *pop_i = gdft_take((size_t)natm * sizeof(double));
    double *doi_acc = gdft_take_zeros((size_t)nbas * sizeof(double));
    uint8_t *doi_seen = gdft_take_zeros((size_t)nbas);
    int64_t *doi_list = gdft_take((size_t)nbas * sizeof(int64_t));
    uint8_t *mark_atm = gdft_take_zeros((size_t)natm);
    int64_t *atm_list = gdft_take((size_t)natm * sizeof(int64_t));

    int64_t pa = 0, ps = 0, pp = 0, pq = 0, pl = 0;
    for (int64_t i = 0; i < o; i++) {
        memset(pop_i, 0, (size_t)natm * sizeof(double));
        lmo_sh_off[i] = pl;
        int64_t n_doi_touch = 0;
        for (int64_t s = 0; s < nbas; s++) {
            const int a = (int)m->sh_atm[s];
            const int64_t f0 = m->ao_offs[s], f1 = m->ao_offs[s + 1];
            double sn2 = 0.0, lm = 0.0;
            for (int64_t mu = f0; mu < f1; mu++) {
                const double lv = lmo_ao[mu * o + i];
                const double av = fabs(lv);
                if (av > lm) lm = av;
                pop_i[a] += lv * sl[mu * o + i];
                sn2 += lv * lv;
            }
            const double wn = sqrt(sn2);
            if (lm > 1.0e-10) {
                if (pl >= cap_lmo) {
                    cap_lmo *= 2;
                    int64_t *tmp = realloc(lmo_sh_idx, (size_t)cap_lmo * sizeof(int64_t));
                    if (!tmp) {
                        free(lmo_sh_idx);
                        gdft_arena_free(mark);
                        gdft_smap_free(sm, job);
                        return -1;
                    }
                    lmo_sh_idx = tmp;
                }
                lmo_sh_idx[pl++] = s;
            }
            if (!full_domain && t_cut_do > 0.0 && wn > 1.0e-12) {
                for (int64_t k = doi_off[s]; k < doi_off[s + 1]; k++) {
                    const int64_t t = doi_idx[k];
                    const double v = doi_val[k] * wn;
                    if (!doi_seen[t]) {
                        doi_seen[t] = 1;
                        doi_list[n_doi_touch++] = t;
                    }
                    doi_acc[t] += v * v;
                }
            }
        }
        lmo_sh_off[i + 1] = pl;

        int64_t na = 0;
        if (full_domain) {
            for (int a = 0; a < natm; a++) {
                mark_atm[a] = 1;
                atm_list[na++] = a;
            }
        } else {
            int best_a = 0;
            double best_q = -1.0;
            for (int a = 0; a < natm; a++) {
                const double q = fabs(pop_i[a]);
                if (q > best_q) {
                    best_q = q;
                    best_a = a;
                }
                if (t_cut_mkn > 0.0 && q >= t_cut_mkn && !mark_atm[a]) {
                    mark_atm[a] = 1;
                    atm_list[na++] = a;
                }
            }
            if (!mark_atm[best_a]) {
                mark_atm[best_a] = 1;
                atm_list[na++] = best_a;
            }
            const double cut2 = t_cut_do * t_cut_do;
            for (int64_t u = 0; u < n_doi_touch; u++) {
                const int64_t s = doi_list[u];
                if (t_cut_do > 0.0 && doi_acc[s] >= cut2) {
                    const int a = (int)m->sh_atm[s];
                    if (!mark_atm[a]) {
                        mark_atm[a] = 1;
                        atm_list[na++] = a;
                    }
                }
                doi_acc[s] = 0.0;
                doi_seen[s] = 0;
            }
            qsort(atm_list, (size_t)na, sizeof(int64_t), smap_cmp_i64);
        }

        /* Append atoms, AO shells, PAOs, and aux shells for LMO i */
        sm->atm_off[i] = pa;
        while (pa + na > cap_atm) {
            cap_atm *= 2;
            sm->atm_idx = realloc(sm->atm_idx, (size_t)cap_atm * sizeof(int64_t));
        }
        for (int64_t u = 0; u < na; u++) sm->atm_idx[pa++] = atm_list[u];

        int64_t n_sh_i = 0, n_pao_i = 0, n_aux_i = 0;
        for (int64_t u = 0; u < na; u++) {
            const int64_t a = atm_list[u];
            n_sh_i += atm_sh_off[a + 1] - atm_sh_off[a];
            n_pao_i += atm_pao_off[a + 1] - atm_pao_off[a];
            n_aux_i += atm_aux_off[a + 1] - atm_aux_off[a];
        }
        sm->ao_sh_off[i] = ps;
        while (ps + n_sh_i > cap_sh) {
            cap_sh *= 2;
            sm->ao_sh_idx = realloc(sm->ao_sh_idx, (size_t)cap_sh * sizeof(int64_t));
        }
        for (int64_t u = 0; u < na; u++) {
            const int64_t a = atm_list[u];
            for (int64_t k = atm_sh_off[a]; k < atm_sh_off[a + 1]; k++)
                sm->ao_sh_idx[ps++] = atm_sh_idx[k];
        }
        qsort(sm->ao_sh_idx + sm->ao_sh_off[i], (size_t)n_sh_i, sizeof(int64_t), smap_cmp_i64);

        sm->pao_off[i] = pp;
        while (pp + n_pao_i > cap_pao) {
            cap_pao *= 2;
            sm->pao_idx = realloc(sm->pao_idx, (size_t)cap_pao * sizeof(int64_t));
        }
        for (int64_t u = 0; u < na; u++) {
            const int64_t a = atm_list[u];
            for (int64_t k = atm_pao_off[a]; k < atm_pao_off[a + 1]; k++)
                sm->pao_idx[pp++] = atm_pao_idx[k];
        }
        qsort(sm->pao_idx + sm->pao_off[i], (size_t)n_pao_i, sizeof(int64_t), smap_cmp_i64);

        sm->aux_sh_off[i] = pq;
        while (pq + n_aux_i > cap_aux) {
            cap_aux *= 2;
            sm->aux_sh_idx = realloc(sm->aux_sh_idx, (size_t)cap_aux * sizeof(int64_t));
        }
        for (int64_t u = 0; u < na; u++) {
            const int64_t a = atm_list[u];
            for (int64_t k = atm_aux_off[a]; k < atm_aux_off[a + 1]; k++)
                sm->aux_sh_idx[pq++] = atm_aux_idx[k];
        }
        qsort(sm->aux_sh_idx + sm->aux_sh_off[i], (size_t)n_aux_i, sizeof(int64_t), smap_cmp_i64);

        for (int64_t u = 0; u < na; u++) mark_atm[atm_list[u]] = 0;
    }
    sm->atm_off[o] = pa;
    sm->ao_sh_off[o] = ps;
    sm->pao_off[o] = pp;
    sm->aux_sh_off[o] = pq;

    /* Build sparse AO-shell Schwarz neighbor CSR via spatial cell list */
    int64_t *sp_off = gdft_take_zeros((size_t)(nbas + 1) * sizeof(int64_t));
    for (int64_t s1 = 0; s1 < nbas; s1++) {
        int64_t cnt = 0;
        if (!w->schwarz) {
            cnt = nbas;
        } else {
            const double *r1 = m->xyz_d + (size_t)m->sh_atm[s1] * 3;
            int64_t ix, iy, iz;
            smap_cell_coords(&cells, r1, &ix, &iy, &iz);
            for (int64_t dx = -1; dx <= 1; dx++) {
                const int64_t jx = ix + dx;
                if (jx < 0 || jx >= cells.nc[0]) continue;
                for (int64_t dy = -1; dy <= 1; dy++) {
                    const int64_t jy = iy + dy;
                    if (jy < 0 || jy >= cells.nc[1]) continue;
                    for (int64_t dz = -1; dz <= 1; dz++) {
                        const int64_t jz = iz + dz;
                        if (jz < 0 || jz >= cells.nc[2]) continue;
                        for (int64_t s2 = cells.head[(jx * cells.nc[1] + jy) * cells.nc[2] + jz]; s2 >= 0; s2 = cells.next[s2]) {
                            if (w->schwarz[s1 * nbas + s2] >= 1.0e-10)
                                cnt++;
                        }
                    }
                }
            }
        }
        sp_off[s1 + 1] = sp_off[s1] + cnt;
    }
    const int64_t sp_nnz = sp_off[nbas];
    int64_t *sp_idx = gdft_take((size_t)(sp_nnz > 0 ? sp_nnz : 1) * sizeof(int64_t));
    for (int64_t s1 = 0; s1 < nbas; s1++) {
        int64_t pos = sp_off[s1];
        if (!w->schwarz) {
            for (int64_t s2 = 0; s2 < nbas; s2++)
                sp_idx[pos++] = s2;
        } else {
            const double *r1 = m->xyz_d + (size_t)m->sh_atm[s1] * 3;
            int64_t ix, iy, iz;
            smap_cell_coords(&cells, r1, &ix, &iy, &iz);
            for (int64_t dx = -1; dx <= 1; dx++) {
                const int64_t jx = ix + dx;
                if (jx < 0 || jx >= cells.nc[0]) continue;
                for (int64_t dy = -1; dy <= 1; dy++) {
                    const int64_t jy = iy + dy;
                    if (jy < 0 || jy >= cells.nc[1]) continue;
                    for (int64_t dz = -1; dz <= 1; dz++) {
                        const int64_t jz = iz + dz;
                        if (jz < 0 || jz >= cells.nc[2]) continue;
                        for (int64_t s2 = cells.head[(jx * cells.nc[1] + jy) * cells.nc[2] + jz]; s2 >= 0; s2 = cells.next[s2]) {
                            if (w->schwarz[s1 * nbas + s2] >= 1.0e-10)
                                sp_idx[pos++] = s2;
                        }
                    }
                }
            }
            qsort(sp_idx + sp_off[s1], (size_t)(pos - sp_off[s1]), sizeof(int64_t), smap_cmp_i64);
        }
    }

    if (job->ci->opt_eri3c)
        job->ci->opt_eri3c(&sm->opt_3c, (int *)m->atm, m->natm, w->df.bas, (int)w->df.nsh, w->df.env);
    sm->w2 = gdft_query_work(job->ci->eri2c, 2, (int *)m->atm, m->natm, w->df.bas, w->df.nsh, w->df.env);
    sm->w3 = gdft_query_work(job->ci->eri3c, 3, (int *)m->atm, m->natm, w->df.bas, w->df.nsh, w->df.env);

    int64_t max_sh_fn = 1;
    for (int64_t s = 0; s < w->df.nsh; s++) {
        const int64_t d = w->df.offs[s + 1] - w->df.offs[s];
        if (d > max_sh_fn)
            max_sh_fn = d;
    }

    /* Build O(N) sparse extended AO shell CSR per LMO i via union of sp_nbrs(s1) for s1 in lmo_sh(i) */
    sm->ext_fn_cnt = calloc((size_t)o, sizeof(int64_t));
    sm->g_lmo = calloc((size_t)o, sizeof(double *));
    int64_t *ext_off_tmp = gdft_take_zeros((size_t)(o + 1) * sizeof(int64_t));
    int64_t cap_ext = o * 64 + 128;
    int64_t *ext_idx_tmp = malloc((size_t)cap_ext * sizeof(int64_t));
    int64_t *ext_fn_tmp = malloc((size_t)cap_ext * sizeof(int64_t));
    if (!sm->ext_fn_cnt || !sm->g_lmo || !ext_idx_tmp || !ext_fn_tmp) {
        free(lmo_sh_idx);
        free(ext_idx_tmp);
        free(ext_fn_tmp);
        gdft_arena_free(mark);
        gdft_smap_free(sm, job);
        return -1;
    }

    uint8_t *sh_seen = gdft_take_zeros((size_t)nbas);
    int64_t *sh_touch = gdft_take((size_t)nbas * sizeof(int64_t));
    int64_t pe = 0;
    for (int64_t i = 0; i < o; i++) {
        ext_off_tmp[i] = pe;
        int64_t nt = 0;
        for (int64_t k1 = lmo_sh_off[i]; k1 < lmo_sh_off[i + 1]; k1++) {
            const int64_t s1 = lmo_sh_idx[k1];
            for (int64_t k2 = sp_off[s1]; k2 < sp_off[s1 + 1]; k2++) {
                const int64_t s2 = sp_idx[k2];
                if (!sh_seen[s2]) {
                    sh_seen[s2] = 1;
                    sh_touch[nt++] = s2;
                }
            }
        }
        qsort(sh_touch, (size_t)nt, sizeof(int64_t), smap_cmp_i64);
        while (pe + nt > cap_ext) {
            cap_ext *= 2;
            ext_idx_tmp = realloc(ext_idx_tmp, (size_t)cap_ext * sizeof(int64_t));
            ext_fn_tmp = realloc(ext_fn_tmp, (size_t)cap_ext * sizeof(int64_t));
        }
        int64_t fn = 0;
        for (int64_t u = 0; u < nt; u++) {
            const int64_t s2 = sh_touch[u];
            sh_seen[s2] = 0;
            ext_idx_tmp[pe] = s2;
            ext_fn_tmp[pe] = fn;
            pe++;
            fn += m->ao_offs[s2 + 1] - m->ao_offs[s2];
        }
        sm->ext_fn_cnt[i] = fn;
    }
    ext_off_tmp[o] = pe;

    /* Pack all O(N) sparse metadata into sm->ext_sh_pos (single allocation) */
    const int64_t nnz_ext = pe;
    const int64_t nnz_lmo = pl;
    const int64_t nnz_aux = pq;
    const int64_t off_ext_off = _SM_HDR_SIZE;
    const int64_t off_ext_idx = off_ext_off + (o + 1);
    const int64_t off_ext_fn = off_ext_idx + nnz_ext;
    const int64_t off_lmo_off = off_ext_fn + nnz_ext;
    const int64_t off_lmo_idx = off_lmo_off + (o + 1);
    const int64_t off_gaux_off = off_lmo_idx + nnz_lmo;
    const int64_t total_meta = off_gaux_off + nnz_aux;

    sm->ext_sh_pos = malloc((size_t)total_meta * sizeof(int64_t));
    if (!sm->ext_sh_pos) {
        free(lmo_sh_idx);
        free(ext_idx_tmp);
        free(ext_fn_tmp);
        gdft_arena_free(mark);
        gdft_smap_free(sm, job);
        return -1;
    }
    sm->ext_sh_pos[_SM_HDR_EXT_OFF] = off_ext_off;
    sm->ext_sh_pos[_SM_HDR_EXT_IDX] = off_ext_idx;
    sm->ext_sh_pos[_SM_HDR_EXT_FN] = off_ext_fn;
    sm->ext_sh_pos[_SM_HDR_LMO_OFF] = off_lmo_off;
    sm->ext_sh_pos[_SM_HDR_LMO_IDX] = off_lmo_idx;
    sm->ext_sh_pos[_SM_HDR_GAUX_OFF] = off_gaux_off;
    sm->ext_sh_pos[_SM_HDR_MAX_SH_FN] = max_sh_fn;
    sm->ext_sh_pos[7] = 0;

    memcpy(sm->ext_sh_pos + off_ext_off, ext_off_tmp, (size_t)(o + 1) * sizeof(int64_t));
    if (nnz_ext > 0) {
        memcpy(sm->ext_sh_pos + off_ext_idx, ext_idx_tmp, (size_t)nnz_ext * sizeof(int64_t));
        memcpy(sm->ext_sh_pos + off_ext_fn, ext_fn_tmp, (size_t)nnz_ext * sizeof(int64_t));
    }
    memcpy(sm->ext_sh_pos + off_lmo_off, lmo_sh_off, (size_t)(o + 1) * sizeof(int64_t));
    if (nnz_lmo > 0)
        memcpy(sm->ext_sh_pos + off_lmo_idx, lmo_sh_idx, (size_t)nnz_lmo * sizeof(int64_t));

    free(lmo_sh_idx);
    free(ext_idx_tmp);
    free(ext_fn_tmp);

    /* Allocate O(1)-sized g_lmo[i] strictly on LMO i's local aux_sh(i) x ext_fn_cnt[i] */
    int64_t *gaux_off = sm->ext_sh_pos + off_gaux_off;
    for (int64_t i = 0; i < o; i++) {
        int64_t n_aux_fn_i = 0;
        for (int64_t k = sm->aux_sh_off[i]; k < sm->aux_sh_off[i + 1]; k++) {
            gaux_off[k] = n_aux_fn_i;
            const int64_t sp = sm->aux_sh_idx[k];
            n_aux_fn_i += w->df.offs[sp + 1] - w->df.offs[sp];
        }
        const int64_t fn_i = sm->ext_fn_cnt[i] > 0 ? sm->ext_fn_cnt[i] : 1;
        const int64_t af_i = n_aux_fn_i > 0 ? n_aux_fn_i : 1;
        sm->g_lmo[i] = calloc((size_t)(af_i * fn_i), sizeof(double));
        if (!sm->g_lmo[i]) {
            gdft_arena_free(mark);
            gdft_smap_free(sm, job);
            return -1;
        }
    }

    /* Build inverted aux_sh -> active LMOs CSR so 3c pass visits only O(N) active (q, s1, s2, i) tuples */
    int64_t *ql_off = gdft_take_zeros((size_t)(naux_sh + 1) * sizeof(int64_t));
    for (int64_t i = 0; i < o; i++)
        for (int64_t k = sm->aux_sh_off[i]; k < sm->aux_sh_off[i + 1]; k++)
            ql_off[sm->aux_sh_idx[k] - nbas + 1]++;
    for (int64_t q = 0; q < naux_sh; q++)
        ql_off[q + 1] += ql_off[q];
    int64_t *ql_lmo = gdft_take((size_t)(nnz_aux > 0 ? nnz_aux : 1) * sizeof(int64_t));
    int64_t *ql_aoff = gdft_take((size_t)(nnz_aux > 0 ? nnz_aux : 1) * sizeof(int64_t));
    int64_t *ql_cur = gdft_take((size_t)naux_sh * sizeof(int64_t));
    memcpy(ql_cur, ql_off, (size_t)naux_sh * sizeof(int64_t));
    for (int64_t i = 0; i < o; i++) {
        for (int64_t k = sm->aux_sh_off[i]; k < sm->aux_sh_off[i + 1]; k++) {
            const int64_t q = sm->aux_sh_idx[k] - nbas;
            const int64_t dst = ql_cur[q]++;
            ql_lmo[dst] = i;
            ql_aoff[dst] = gaux_off[k];
        }
    }

    const int64_t *ext_off = sm->ext_sh_pos + off_ext_off;
    const int64_t *ext_idx = sm->ext_sh_pos + off_ext_idx;
    const int64_t *ext_fn = sm->ext_sh_pos + off_ext_fn;
    const int64_t *lmo_off = sm->ext_sh_pos + off_lmo_off;
    const int64_t *lmo_idx = sm->ext_sh_pos + off_lmo_idx;

    /* Single O(N) parallel pass over aux shells to populate local g_lmo[i] */
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    if (full_domain && !w->df.mf.rm12) {
        const int64_t naux = sm->naux;
        const int64_t aux0 = w->df.offs[nbas];
        sm->v2c = calloc((size_t)(naux * naux), sizeof(double));
        if (!sm->v2c) {
            gdft_arena_free(mark);
            gdft_smap_free(sm, job);
            return -1;
        }
#pragma omp parallel num_threads(nth) if (nth > 1 && naux_sh >= 4)
        {
            double *b2 = gdft_scr(0, (size_t)(max_sh_fn * max_sh_fn) * sizeof(double));
            double *w2 = sm->w2 > 0 ? gdft_scr(1, (size_t)sm->w2 * sizeof(double)) : NULL;
#pragma omp for schedule(dynamic, 2)
            for (int64_t a = 0; a < naux_sh; a++) {
                const int64_t sa = nbas + a;
                const int64_t oa = w->df.offs[sa] - aux0, da = w->df.offs[sa + 1] - w->df.offs[sa];
                for (int64_t b = a; b < naux_sh; b++) {
                    const int64_t sb = nbas + b;
                    const int64_t ob = w->df.offs[sb] - aux0, db = w->df.offs[sb + 1] - w->df.offs[sb];
                    int shs[2] = { (int)sa, (int)sb };
                    smap_intg(job->ci->eri2c, b2, shs, m, &w->df, NULL, w2);
                    for (int64_t kb = 0; kb < db; kb++)
                        for (int64_t ka = 0; ka < da; ka++) {
                            const double val = b2[kb * da + ka];
                            sm->v2c[(oa + ka) * naux + (ob + kb)] = val;
                            sm->v2c[(ob + kb) * naux + (oa + ka)] = val;
                        }
                }
            }
        }
    }
#pragma omp parallel num_threads(nth) if (nth > 1 && naux_sh >= 4)
    {
        double *b3 = gdft_scr(0, (size_t)(max_sh_fn * max_sh_fn * max_sh_fn) * sizeof(double));
        double *w3 = sm->w3 > 0 ? gdft_scr(1, (size_t)sm->w3 * sizeof(double)) : NULL;
        uint8_t *t_in_act = (uint8_t *)gdft_scr(2, (size_t)nbas);
        int64_t *t_act_s1 = (int64_t *)gdft_scr(3, (size_t)nbas * sizeof(int64_t));
        memset(t_in_act, 0, (size_t)nbas);
#pragma omp for schedule(dynamic, 1)
        for (int64_t q = 0; q < naux_sh; q++) {
            const int64_t qa0 = ql_off[q], qa1 = ql_off[q + 1];
            if (qa0 == qa1)
                continue;
            const int64_t sp = nbas + q;
            const int64_t dp = w->df.offs[sp + 1] - w->df.offs[sp];

            int64_t n_act_s1 = 0;
            for (int64_t a = qa0; a < qa1; a++) {
                const int64_t i = ql_lmo[a];
                for (int64_t k = lmo_off[i]; k < lmo_off[i + 1]; k++) {
                    const int64_t s1 = lmo_idx[k];
                    if (!t_in_act[s1]) {
                        t_in_act[s1] = 1;
                        t_act_s1[n_act_s1++] = s1;
                    }
                }
            }

            for (int64_t u = 0; u < n_act_s1; u++) {
                const int64_t s1 = t_act_s1[u];
                const int64_t o1 = m->ao_offs[s1], d1 = m->ao_offs[s1 + 1] - o1;
                for (int64_t ks2 = sp_off[s1]; ks2 < sp_off[s1 + 1]; ks2++) {
                    const int64_t s2 = sp_idx[ks2];
                    if (s2 < s1 && t_in_act[s2])
                        continue;
                    const int64_t o2 = m->ao_offs[s2], d2 = m->ao_offs[s2 + 1] - o2;
                    int shs[3] = { (int)s1, (int)s2, (int)sp };
                    if (!smap_intg(job->ci->eri3c, b3, shs, m, &w->df, sm->opt_3c, w3))
                        continue;
                    for (int64_t a = qa0; a < qa1; a++) {
                        const int64_t i = ql_lmo[a];
                        const int64_t aoff = ql_aoff[a];
                        const int64_t li0 = lmo_off[i], lni = lmo_off[i + 1] - li0;
                        const int64_t ei0 = ext_off[i], eni = ext_off[i + 1] - ei0;
                        int64_t p2 = -1, p1 = -1;
                        const int has_s1 = smap_bsearch(lmo_idx + li0, lni, s1) >= 0;
                        if (has_s1) {
                            const int64_t pos = smap_bsearch(ext_idx + ei0, eni, s2);
                            if (pos >= 0) p2 = ext_fn[ei0 + pos];
                        }
                        const int has_s2 = (s1 != s2) && (smap_bsearch(lmo_idx + li0, lni, s2) >= 0);
                        if (has_s2) {
                            const int64_t pos = smap_bsearch(ext_idx + ei0, eni, s1);
                            if (pos >= 0) p1 = ext_fn[ei0 + pos];
                        }
                        if (p2 < 0 && p1 < 0)
                            continue;
                        const int64_t fn_i = sm->ext_fn_cnt[i];
                        double *gi = sm->g_lmo[i];
                        for (int64_t kp = 0; kp < dp; kp++) {
                            const double *bp = b3 + kp * d2 * d1;
                            double *grow = gi + (aoff + kp) * fn_i;
                            if (p2 >= 0) {
                                for (int64_t k2 = 0; k2 < d2; k2++) {
                                    double acc = 0.0;
                                    const double *col = bp + k2 * d1;
                                    for (int64_t k1 = 0; k1 < d1; k1++)
                                        acc += col[k1] * lmo_ao[(o1 + k1) * o + i];
                                    grow[p2 + k2] += acc;
                                }
                            }
                            if (p1 >= 0) {
                                for (int64_t k1 = 0; k1 < d1; k1++) {
                                    double acc = 0.0;
                                    for (int64_t k2 = 0; k2 < d2; k2++)
                                        acc += bp[k2 * d1 + k1] * lmo_ao[(o2 + k2) * o + i];
                                    grow[p1 + k1] += acc;
                                }
                            }
                        }
                    }
                }
            }
            for (int64_t u = 0; u < n_act_s1; u++)
                t_in_act[t_act_s1[u]] = 0;
        }
    }

    gdft_arena_free(mark);
    return 0;
}

void gdft_smap_free(gdft_smap *sm, const gdft_job *job) {
    if (!sm)
        return;
    if (sm->opt_3c && job && job->ci && job->ci->opt_del)
        job->ci->opt_del(&sm->opt_3c);
    if (sm->g_lmo) {
        for (int64_t i = 0; i < sm->o; i++)
            free(sm->g_lmo[i]);
        free(sm->g_lmo);
    }
    free(sm->v2c), free(sm->ext_fn_cnt), free(sm->ext_sh_pos);
    free(sm->atm_off), free(sm->atm_idx);
    free(sm->ao_sh_off), free(sm->ao_sh_idx);
    free(sm->pao_off), free(sm->pao_idx);
    free(sm->aux_sh_off), free(sm->aux_sh_idx);
    free(sm->doi_sh), free(sm->aux_sh_atm);
    memset(sm, 0, sizeof(*sm));
}

static int smap_factor_local_metric(const gdft_smap *sm, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const int64_t *aux_sh, int64_t n_aux_sh, double *rm12_out, int64_t *n_aux_fn_out, int64_t *nfit_out) {
    int64_t n_aux_fn = 0;
    const gdft_mark mark = gdft_arena_mark();
    int64_t *loc_off = gdft_take((size_t)(n_aux_sh + 1) * sizeof(int64_t));
    for (int64_t a = 0; a < n_aux_sh; a++) {
        loc_off[a] = n_aux_fn;
        const int64_t sh = aux_sh[a];
        n_aux_fn += w->df.offs[sh + 1] - w->df.offs[sh];
    }
    loc_off[n_aux_sh] = n_aux_fn;
    *n_aux_fn_out = n_aux_fn;
    if (!rm12_out) {
        *nfit_out = n_aux_fn;
        gdft_arena_free(mark);
        return 0;
    }

    double *v_loc = gdft_take_zeros((size_t)(n_aux_fn * n_aux_fn) * sizeof(double));
    if (!v_loc) {
        gdft_arena_free(mark);
        return -1;
    }
    const int64_t max_sh_fn = sm->ext_sh_pos ? sm->ext_sh_pos[_SM_HDR_MAX_SH_FN] : 16;
    double *b2 = gdft_scr(0, (size_t)(max_sh_fn * max_sh_fn) * sizeof(double));
    double *w2 = sm->w2 > 0 ? gdft_scr(1, (size_t)sm->w2 * sizeof(double)) : NULL;
    for (int64_t a = 0; a < n_aux_sh; a++) {
        const int64_t sa = aux_sh[a];
        const int64_t da = loc_off[a + 1] - loc_off[a], oa = loc_off[a];
        for (int64_t b = a; b < n_aux_sh; b++) {
            const int64_t sb = aux_sh[b];
            const int64_t db = loc_off[b + 1] - loc_off[b], ob = loc_off[b];
            int shs[2] = { (int)sa, (int)sb };
            smap_intg(job->ci->eri2c, b2, shs, m, &w->df, NULL, w2);
            for (int64_t kb = 0; kb < db; kb++) {
                for (int64_t ka = 0; ka < da; ka++) {
                    const double val = b2[kb * da + ka];
                    v_loc[(oa + ka) * n_aux_fn + (ob + kb)] = val;
                    v_loc[(ob + kb) * n_aux_fn + (oa + ka)] = val;
                }
            }
        }
    }

    const double mtol = job->dfit_metric_tol > 0.0 ? job->dfit_metric_tol : 1e-10;
    const int64_t nfit = gdft_metric_ifac(job->bl, v_loc, n_aux_fn, mtol, rm12_out, 1);
    gdft_arena_free(mark);
    if (nfit <= 0)
        return -1;
    *nfit_out = nfit;
    return 0;
}

static void smap_eval_aux_lmo_row(const gdft_smap *sm, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    int64_t lmo_id, const double *lmo_vec, int64_t sp, int64_t dp, const int64_t *ao_ij, int64_t n_ao_ij,
    const int64_t *ao_loc_off, int64_t n_ao_fn, double *gn_dst, double *b3, double *w3) {
    if (!lmo_vec)
        return;
    const int64_t *lmo_off = sm->ext_sh_pos + sm->ext_sh_pos[_SM_HDR_LMO_OFF];
    const int64_t *lmo_idx = sm->ext_sh_pos + sm->ext_sh_pos[_SM_HDR_LMO_IDX];
    const int64_t l0 = lmo_off[lmo_id], l1 = lmo_off[lmo_id + 1];
    for (int64_t k = l0; k < l1; k++) {
        const int64_t s1 = lmo_idx[k];
        const int64_t o1 = m->ao_offs[s1], d1 = m->ao_offs[s1 + 1] - o1;
        for (int64_t ib = 0; ib < n_ao_ij; ib++) {
            const int64_t s2 = ao_ij[ib];
            if (w->schwarz && w->schwarz[s1 * sm->nbas + s2] < 1.0e-10)
                continue;
            const int64_t d2 = ao_loc_off[ib + 1] - ao_loc_off[ib];
            int shs[3] = { (int)s1, (int)s2, (int)sp };
            if (!smap_intg(job->ci->eri3c, b3, shs, m, &w->df, sm->opt_3c, w3))
                continue;
            for (int64_t kp = 0; kp < dp; kp++) {
                const double *bp = b3 + kp * d2 * d1;
                double *dst = gn_dst + kp * n_ao_fn + ao_loc_off[ib];
                for (int64_t k2 = 0; k2 < d2; k2++) {
                    double acc = 0.0;
                    const double *col = bp + k2 * d1;
                    for (int64_t k1 = 0; k1 < d1; k1++)
                        acc += col[k1] * lmo_vec[o1 + k1];
                    dst[k2] += acc;
                }
            }
        }
    }
}

int gdft_smap_pair_b_ov(const gdft_smap *sm, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    int64_t i, int64_t j, const double *lmo_i, const double *lmo_j,
    const double *c_vir_ao, int64_t n_vloc,
    int64_t *nfit_ij_out, double *b_i_out, double *b_j_out,
    int64_t *aux_sh_buf, int64_t *n_aux_sh_out, double *rm12_out, int64_t *n_aux_fn_out) {
    if (!sm || !w || !job || !m || !nfit_ij_out || !n_aux_sh_out || !n_aux_fn_out)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    const int64_t *aux_i = sm->aux_sh_idx + sm->aux_sh_off[i];
    const int64_t n_aux_i = sm->aux_sh_off[i + 1] - sm->aux_sh_off[i];
    const int64_t *aux_j = sm->aux_sh_idx + sm->aux_sh_off[j];
    const int64_t n_aux_j = sm->aux_sh_off[j + 1] - sm->aux_sh_off[j];
    int64_t *aux_tmp = aux_sh_buf ? aux_sh_buf : gdft_take((size_t)(n_aux_i + n_aux_j) * sizeof(int64_t));
    const int64_t n_aux_sh = (i == j)
        ? (memcpy(aux_tmp, aux_i, (size_t)n_aux_i * sizeof(int64_t)), n_aux_i)
        : smap_union_sorted(aux_i, n_aux_i, aux_j, n_aux_j, aux_tmp);
    *n_aux_sh_out = n_aux_sh;

    int64_t n_aux_fn = 0, nfit_ij = 0;
    if (smap_factor_local_metric(sm, w, job, m, aux_tmp, n_aux_sh, rm12_out, &n_aux_fn, &nfit_ij) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    *n_aux_fn_out = n_aux_fn;
    *nfit_ij_out = nfit_ij;
    if (!b_i_out || !rm12_out || n_vloc <= 0) {
        gdft_arena_free(mark);
        return 0;
    }

    const int64_t *ao_i = sm->ao_sh_idx + sm->ao_sh_off[i];
    const int64_t n_ao_i = sm->ao_sh_off[i + 1] - sm->ao_sh_off[i];
    const int64_t *ao_j = sm->ao_sh_idx + sm->ao_sh_off[j];
    const int64_t n_ao_j = sm->ao_sh_off[j + 1] - sm->ao_sh_off[j];
    int64_t *ao_ij = gdft_take((size_t)(n_ao_i + n_ao_j) * sizeof(int64_t));
    const int64_t n_ao_ij = (i == j)
        ? (memcpy(ao_ij, ao_i, (size_t)n_ao_i * sizeof(int64_t)), n_ao_i)
        : smap_union_sorted(ao_i, n_ao_i, ao_j, n_ao_j, ao_ij);

    int64_t n_ao_fn = 0;
    int64_t *ao_loc_off = gdft_take((size_t)(n_ao_ij + 1) * sizeof(int64_t));
    for (int64_t ia = 0; ia < n_ao_ij; ia++) {
        ao_loc_off[ia] = n_ao_fn;
        n_ao_fn += m->ao_offs[ao_ij[ia] + 1] - m->ao_offs[ao_ij[ia]];
    }
    ao_loc_off[n_ao_ij] = n_ao_fn;

    double *c_loc = gdft_take((size_t)(n_ao_fn * n_vloc) * sizeof(double));
    for (int64_t ia = 0; ia < n_ao_ij; ia++) {
        const int64_t s = ao_ij[ia], o1 = m->ao_offs[s], d1 = m->ao_offs[s + 1] - o1;
        memcpy(c_loc + ao_loc_off[ia] * n_vloc, c_vir_ao + o1 * n_vloc, (size_t)(d1 * n_vloc) * sizeof(double));
    }

    double *gn_i = gdft_take_zeros((size_t)(n_aux_fn * n_ao_fn) * sizeof(double));
    double *gn_j = (b_j_out && i != j) ? gdft_take_zeros((size_t)(n_aux_fn * n_ao_fn) * sizeof(double)) : NULL;
    double *g_i = gdft_take((size_t)(n_aux_fn * n_vloc) * sizeof(double));
    double *g_j = (b_j_out && i != j) ? gdft_take((size_t)(n_aux_fn * n_vloc) * sizeof(double)) : NULL;
    if (!c_loc || !gn_i || !g_i || (b_j_out && i != j && (!gn_j || !g_j))) {
        gdft_arena_free(mark);
        return -1;
    }

    int64_t *loc_off = gdft_take((size_t)(n_aux_sh + 1) * sizeof(int64_t));
    int64_t cur = 0;
    for (int64_t a = 0; a < n_aux_sh; a++) {
        loc_off[a] = cur;
        const int64_t sh = aux_tmp[a];
        cur += w->df.offs[sh + 1] - w->df.offs[sh];
    }
    loc_off[n_aux_sh] = cur;

    /* Pre-resolve ao_ij -> ext_fn offset for LMO i and LMO j in O(n_ao_ij log n_ext) = O(1) */
    const int64_t *ext_off = sm->ext_sh_pos + sm->ext_sh_pos[_SM_HDR_EXT_OFF];
    const int64_t *ext_idx = sm->ext_sh_pos + sm->ext_sh_pos[_SM_HDR_EXT_IDX];
    const int64_t *ext_fn = sm->ext_sh_pos + sm->ext_sh_pos[_SM_HDR_EXT_FN];
    const int64_t *gaux_off = sm->ext_sh_pos + sm->ext_sh_pos[_SM_HDR_GAUX_OFF];
    const int64_t ei0 = ext_off[i], eni = ext_off[i + 1] - ei0;
    const int64_t ej0 = gn_j ? ext_off[j] : 0, enj = gn_j ? (ext_off[j + 1] - ej0) : 0;

    int64_t *map_i = gdft_take((size_t)n_ao_ij * sizeof(int64_t));
    int64_t *map_j = gn_j ? gdft_take((size_t)n_ao_ij * sizeof(int64_t)) : NULL;
    for (int64_t ib = 0; ib < n_ao_ij; ib++) {
        const int64_t s2 = ao_ij[ib];
        const int64_t pi = smap_bsearch(ext_idx + ei0, eni, s2);
        map_i[ib] = pi >= 0 ? ext_fn[ei0 + pi] : -1;
        if (map_j) {
            const int64_t pj = smap_bsearch(ext_idx + ej0, enj, s2);
            map_j[ib] = pj >= 0 ? ext_fn[ej0 + pj] : -1;
        }
    }

    const int64_t max_sh_fn = sm->ext_sh_pos[_SM_HDR_MAX_SH_FN];
    double *b3 = NULL, *w3 = NULL;
    const int64_t fn_i = sm->ext_fn_cnt[i];
    const double *gi_src = sm->g_lmo[i];
    const int64_t fn_j = gn_j ? sm->ext_fn_cnt[j] : 0;
    const double *gj_src = gn_j ? sm->g_lmo[j] : NULL;
    const int64_t *gaux_i = gaux_off + sm->aux_sh_off[i];
    const int64_t *gaux_j = gn_j ? (gaux_off + sm->aux_sh_off[j]) : NULL;

    for (int64_t ip = 0; ip < n_aux_sh; ip++) {
        const int64_t sp = aux_tmp[ip];
        const int64_t op = loc_off[ip], dp = loc_off[ip + 1] - op;
        const int64_t ki = smap_bsearch(aux_i, n_aux_i, sp);
        if (ki >= 0) {
            const int64_t gp = gaux_i[ki];
            for (int64_t kp = 0; kp < dp; kp++) {
                const double *sri = gi_src + (gp + kp) * fn_i;
                double *dri = gn_i + (op + kp) * n_ao_fn;
                for (int64_t ib = 0; ib < n_ao_ij; ib++) {
                    const int64_t p2 = map_i[ib];
                    if (p2 >= 0) {
                        const int64_t d2 = ao_loc_off[ib + 1] - ao_loc_off[ib];
                        memcpy(dri + ao_loc_off[ib], sri + p2, (size_t)d2 * sizeof(double));
                    }
                }
            }
        } else if (lmo_i) {
            if (!b3) {
                b3 = gdft_scr(0, (size_t)(max_sh_fn * max_sh_fn * max_sh_fn) * sizeof(double));
                w3 = sm->w3 > 0 ? gdft_scr(1, (size_t)sm->w3 * sizeof(double)) : NULL;
            }
            smap_eval_aux_lmo_row(sm, w, job, m, i, lmo_i, sp, dp, ao_ij, n_ao_ij, ao_loc_off, n_ao_fn,
                gn_i + op * n_ao_fn, b3, w3);
        }
        if (gn_j) {
            const int64_t kj = smap_bsearch(aux_j, n_aux_j, sp);
            if (kj >= 0) {
                const int64_t gp = gaux_j[kj];
                for (int64_t kp = 0; kp < dp; kp++) {
                    const double *srj = gj_src + (gp + kp) * fn_j;
                    double *drj = gn_j + (op + kp) * n_ao_fn;
                    for (int64_t ib = 0; ib < n_ao_ij; ib++) {
                        const int64_t p2 = map_j[ib];
                        if (p2 >= 0) {
                            const int64_t d2 = ao_loc_off[ib + 1] - ao_loc_off[ib];
                            memcpy(drj + ao_loc_off[ib], srj + p2, (size_t)d2 * sizeof(double));
                        }
                    }
                }
            } else if (lmo_j) {
                if (!b3) {
                    b3 = gdft_scr(0, (size_t)(max_sh_fn * max_sh_fn * max_sh_fn) * sizeof(double));
                    w3 = sm->w3 > 0 ? gdft_scr(1, (size_t)sm->w3 * sizeof(double)) : NULL;
                }
                smap_eval_aux_lmo_row(sm, w, job, m, j, lmo_j, sp, dp, ao_ij, n_ao_ij, ao_loc_off, n_ao_fn,
                    gn_j + op * n_ao_fn, b3, w3);
            }
        }
    }

    /* BLAS-3 transform to local virtuals and apply local metric factor */
    job->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_aux_fn, n_vloc, n_ao_fn, 1.0, gn_i, n_ao_fn, c_loc, n_vloc,
        0.0, g_i, n_vloc);
    job->bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit_ij, n_vloc, n_aux_fn, 1.0, rm12_out, nfit_ij, g_i, n_vloc,
        0.0, b_i_out, n_vloc);
    if (b_j_out) {
        if (i == j)
            memcpy(b_j_out, b_i_out, (size_t)(nfit_ij * n_vloc) * sizeof(double));
        else {
            job->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_aux_fn, n_vloc, n_ao_fn, 1.0, gn_j, n_ao_fn, c_loc, n_vloc,
                0.0, g_j, n_vloc);
            job->bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit_ij, n_vloc, n_aux_fn, 1.0, rm12_out, nfit_ij,
                g_j, n_vloc, 0.0, b_j_out, n_vloc);
        }
    }
    gdft_arena_free(mark);
    return 0;
}

int gdft_smap_pair_b_vv(const gdft_smap *sm, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    int64_t i, int64_t j, const double *c_vir_ao, int64_t n_vloc,
    const int64_t *aux_sh_list, int64_t n_aux_sh, const double *rm12, int64_t n_aux_fn, int64_t nfit_ij,
    double *b_vv_out) {
    if (!sm || !w || !job || !m || !c_vir_ao || !aux_sh_list || !rm12 || !b_vv_out || n_vloc <= 0)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    const int64_t *ao_i = sm->ao_sh_idx + sm->ao_sh_off[i];
    const int64_t n_ao_i = sm->ao_sh_off[i + 1] - sm->ao_sh_off[i];
    const int64_t *ao_j = sm->ao_sh_idx + sm->ao_sh_off[j];
    const int64_t n_ao_j = sm->ao_sh_off[j + 1] - sm->ao_sh_off[j];
    int64_t *ao_ij = gdft_take((size_t)(n_ao_i + n_ao_j) * sizeof(int64_t));
    const int64_t n_ao_ij = (i == j)
        ? (memcpy(ao_ij, ao_i, (size_t)n_ao_i * sizeof(int64_t)), n_ao_i)
        : smap_union_sorted(ao_i, n_ao_i, ao_j, n_ao_j, ao_ij);

    int64_t n_ao_fn = 0;
    const int64_t max_sh_fn = sm->ext_sh_pos ? sm->ext_sh_pos[_SM_HDR_MAX_SH_FN] : 16;
    for (int64_t ia = 0; ia < n_ao_ij; ia++)
        n_ao_fn += m->ao_offs[ao_ij[ia] + 1] - m->ao_offs[ao_ij[ia]];

    /* Compact local virtual AO coefficients c_loc(n_ao_fn, n_vloc) */
    double *c_loc = gdft_take((size_t)(n_ao_fn * n_vloc) * sizeof(double));
    int64_t *ao_loc_off = gdft_take((size_t)(n_ao_ij + 1) * sizeof(int64_t));
    int64_t cur = 0;
    for (int64_t ia = 0; ia < n_ao_ij; ia++) {
        ao_loc_off[ia] = cur;
        const int64_t s = ao_ij[ia];
        const int64_t o1 = m->ao_offs[s], d1 = m->ao_offs[s + 1] - o1;
        memcpy(c_loc + cur * n_vloc, c_vir_ao + o1 * n_vloc, (size_t)(d1 * n_vloc) * sizeof(double));
        cur += d1;
    }
    ao_loc_off[n_ao_ij] = cur;

    int64_t *aux_loc_off = gdft_take((size_t)(n_aux_sh + 1) * sizeof(int64_t));
    cur = 0;
    for (int64_t ip = 0; ip < n_aux_sh; ip++) {
        aux_loc_off[ip] = cur;
        const int64_t sp = aux_sh_list[ip];
        cur += w->df.offs[sp + 1] - w->df.offs[sp];
    }
    aux_loc_off[n_aux_sh] = cur;

    double *buf = gdft_take((size_t)(max_sh_fn * max_sh_fn * max_sh_fn) * sizeof(double));
    double *wsp = sm->w3 > 0 ? gdft_take((size_t)sm->w3 * sizeof(double)) : NULL;
    double *g_vv = gdft_take_zeros((size_t)(n_aux_fn * n_vloc * n_vloc) * sizeof(double));
    double *p_ao = gdft_take((size_t)(n_ao_fn * n_ao_fn) * sizeof(double));
    double *tmp = gdft_take((size_t)(n_ao_fn * n_vloc) * sizeof(double));
    if (!c_loc || !buf || !g_vv || !p_ao || !tmp) {
        gdft_arena_free(mark);
        return -1;
    }

    /* Evaluate per aux shell so working slice is strictly O(n_ao_fn^2) = O(1) */
    for (int64_t ip = 0; ip < n_aux_sh; ip++) {
        const gdft_mark smark = gdft_arena_mark();
        const int64_t sp = aux_sh_list[ip];
        const int64_t op = aux_loc_off[ip], dp = aux_loc_off[ip + 1] - op;
        double *slice = gdft_take_zeros((size_t)(dp * n_ao_fn * n_ao_fn) * sizeof(double));
        for (int64_t ia = 0; ia < n_ao_ij; ia++) {
            const int64_t s1 = ao_ij[ia];
            const int64_t l1 = ao_loc_off[ia], d1 = ao_loc_off[ia + 1] - l1;
            for (int64_t ib = ia; ib < n_ao_ij; ib++) {
                const int64_t s2 = ao_ij[ib];
                const int64_t l2 = ao_loc_off[ib], d2 = ao_loc_off[ib + 1] - l2;
                int shs[3] = { (int)s1, (int)s2, (int)sp };
                if (!smap_intg(job->ci->eri3c, buf, shs, m, &w->df, sm->opt_3c, wsp))
                    continue;
                for (int64_t kp = 0; kp < dp; kp++) {
                    double *mat = slice + kp * n_ao_fn * n_ao_fn;
                    const double *bp = buf + kp * d2 * d1;
                    for (int64_t k2 = 0; k2 < d2; k2++)
                        for (int64_t k1 = 0; k1 < d1; k1++) {
                            const double val = bp[k2 * d1 + k1];
                            mat[(l1 + k1) * n_ao_fn + (l2 + k2)] = val;
                            mat[(l2 + k2) * n_ao_fn + (l1 + k1)] = val;
                        }
                }
            }
        }
        for (int64_t kp = 0; kp < dp; kp++) {
            const double *mat = slice + kp * n_ao_fn * n_ao_fn;
            job->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_ao_fn, n_vloc, n_ao_fn, 1.0, mat, n_ao_fn,
                c_loc, n_vloc, 0.0, tmp, n_vloc);
            job->bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n_vloc, n_vloc, n_ao_fn, 1.0, c_loc, n_vloc,
                tmp, n_vloc, 0.0, g_vv + (op + kp) * n_vloc * n_vloc, n_vloc);
        }
        gdft_arena_free(smark);
    }

    job->bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit_ij, n_vloc * n_vloc, n_aux_fn, 1.0, rm12, nfit_ij,
        g_vv, n_vloc * n_vloc, 0.0, b_vv_out, n_vloc * n_vloc);
    gdft_arena_free(mark);
    return 0;
}

int gdft_smap_pair_b_oo(const gdft_smap *sm, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    int64_t i, int64_t j, const double *lmo_ao, const int64_t *occ_list, int64_t n_occ_loc,
    const int64_t *aux_sh_list, int64_t n_aux_sh, const double *rm12, int64_t n_aux_fn, int64_t nfit_ij,
    double *b_oo_out) {
    if (!sm || !w || !job || !m || !lmo_ao || !occ_list || !aux_sh_list || !rm12 || !b_oo_out || n_occ_loc <= 0)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    double *c_occ_loc = gdft_take((size_t)(sm->n * n_occ_loc) * sizeof(double));
    for (int64_t mu = 0; mu < sm->n; mu++) {
        const double *sr = lmo_ao + mu * sm->o;
        double *dr = c_occ_loc + mu * n_occ_loc;
        for (int64_t k = 0; k < n_occ_loc; k++)
            dr[k] = sr[occ_list[k]];
    }
    const int st = gdft_smap_pair_b_vv(sm, w, job, m, i, j, c_occ_loc, n_occ_loc, aux_sh_list, n_aux_sh,
        rm12, n_aux_fn, nfit_ij, b_oo_out);
    gdft_arena_free(mark);
    return st;
}

int gdft_smap_pair_b_ov_multi(const gdft_smap *sm, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    int64_t i, int64_t j, const double *lmo_ao, const int64_t *occ_list, int64_t n_occ_loc,
    const double *c_vir_ao, int64_t n_vloc,
    const int64_t *aux_sh_list, int64_t n_aux_sh, const double *rm12, int64_t n_aux_fn, int64_t nfit_ij,
    double *b_ov_out) {
    if (!sm || !w || !job || !m || !lmo_ao || !occ_list || !c_vir_ao || !aux_sh_list || !rm12 || !b_ov_out
        || n_occ_loc <= 0 || n_vloc <= 0)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    /* Union AO shells of i, j, and all occ_list */
    uint8_t *use_ao = gdft_take_zeros((size_t)sm->nbas);
    for (int64_t a = sm->ao_sh_off[i]; a < sm->ao_sh_off[i + 1]; a++) use_ao[sm->ao_sh_idx[a]] = 1;
    for (int64_t a = sm->ao_sh_off[j]; a < sm->ao_sh_off[j + 1]; a++) use_ao[sm->ao_sh_idx[a]] = 1;
    for (int64_t k = 0; k < n_occ_loc; k++) {
        const int64_t ok = occ_list[k];
        for (int64_t a = sm->ao_sh_off[ok]; a < sm->ao_sh_off[ok + 1]; a++) use_ao[sm->ao_sh_idx[a]] = 1;
    }
    int64_t *ao_u = gdft_take((size_t)sm->nbas * sizeof(int64_t));
    int64_t n_ao_u = 0, n_ao_fn = 0;
    for (int64_t s = 0; s < sm->nbas; s++)
        if (use_ao[s]) {
            ao_u[n_ao_u++] = s;
            n_ao_fn += m->ao_offs[s + 1] - m->ao_offs[s];
        }
    int64_t *ao_off = gdft_take((size_t)(n_ao_u + 1) * sizeof(int64_t));
    int64_t cur = 0;
    for (int64_t ia = 0; ia < n_ao_u; ia++) {
        ao_off[ia] = cur;
        cur += m->ao_offs[ao_u[ia] + 1] - m->ao_offs[ao_u[ia]];
    }
    ao_off[n_ao_u] = cur;

    double *c_occ_loc = gdft_take((size_t)(n_ao_fn * n_occ_loc) * sizeof(double));
    double *c_vir_loc = gdft_take((size_t)(n_ao_fn * n_vloc) * sizeof(double));
    for (int64_t ia = 0; ia < n_ao_u; ia++) {
        const int64_t s = ao_u[ia], o1 = m->ao_offs[s], d1 = m->ao_offs[s + 1] - o1, l1 = ao_off[ia];
        memcpy(c_vir_loc + l1 * n_vloc, c_vir_ao + o1 * n_vloc, (size_t)(d1 * n_vloc) * sizeof(double));
        for (int64_t k1 = 0; k1 < d1; k1++)
            for (int64_t lk = 0; lk < n_occ_loc; lk++)
                c_occ_loc[(l1 + k1) * n_occ_loc + lk] = lmo_ao[(o1 + k1) * sm->o + occ_list[lk]];
    }

    const int64_t max_sh_fn = sm->ext_sh_pos ? sm->ext_sh_pos[_SM_HDR_MAX_SH_FN] : 16;
    int64_t *aux_off = gdft_take((size_t)(n_aux_sh + 1) * sizeof(int64_t));
    cur = 0;
    for (int64_t ip = 0; ip < n_aux_sh; ip++) {
        aux_off[ip] = cur;
        cur += w->df.offs[aux_sh_list[ip] + 1] - w->df.offs[aux_sh_list[ip]];
    }
    aux_off[n_aux_sh] = cur;

    double *buf = gdft_take((size_t)(max_sh_fn * max_sh_fn * max_sh_fn) * sizeof(double));
    double *wsp = sm->w3 > 0 ? gdft_take((size_t)sm->w3 * sizeof(double)) : NULL;
    double *g_ov = gdft_take_zeros((size_t)(n_aux_fn * n_occ_loc * n_vloc) * sizeof(double));
    double *tmp = gdft_take((size_t)(n_ao_fn * n_vloc) * sizeof(double));

    for (int64_t ip = 0; ip < n_aux_sh; ip++) {
        const gdft_mark smark = gdft_arena_mark();
        const int64_t sp = aux_sh_list[ip], op = aux_off[ip], dp = aux_off[ip + 1] - op;
        double *slice = gdft_take_zeros((size_t)(dp * n_ao_fn * n_ao_fn) * sizeof(double));
        for (int64_t ia = 0; ia < n_ao_u; ia++) {
            const int64_t s1 = ao_u[ia], l1 = ao_off[ia], d1 = ao_off[ia + 1] - l1;
            for (int64_t ib = ia; ib < n_ao_u; ib++) {
                const int64_t s2 = ao_u[ib], l2 = ao_off[ib], d2 = ao_off[ib + 1] - l2;
                if (w->schwarz && w->schwarz[s1 * sm->nbas + s2] < 1.0e-10)
                    continue;
                int shs[3] = { (int)s1, (int)s2, (int)sp };
                if (!smap_intg(job->ci->eri3c, buf, shs, m, &w->df, sm->opt_3c, wsp))
                    continue;
                for (int64_t kp = 0; kp < dp; kp++) {
                    double *mat = slice + kp * n_ao_fn * n_ao_fn;
                    const double *bp = buf + kp * d2 * d1;
                    for (int64_t k2 = 0; k2 < d2; k2++)
                        for (int64_t k1 = 0; k1 < d1; k1++) {
                            const double val = bp[k2 * d1 + k1];
                            mat[(l1 + k1) * n_ao_fn + (l2 + k2)] = val;
                            mat[(l2 + k2) * n_ao_fn + (l1 + k1)] = val;
                        }
                }
            }
        }
        for (int64_t kp = 0; kp < dp; kp++) {
            const double *mat = slice + kp * n_ao_fn * n_ao_fn;
            job->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_ao_fn, n_vloc, n_ao_fn, 1.0, mat, n_ao_fn,
                c_vir_loc, n_vloc, 0.0, tmp, n_vloc);
            job->bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n_occ_loc, n_vloc, n_ao_fn, 1.0, c_occ_loc, n_occ_loc,
                tmp, n_vloc, 0.0, g_ov + (op + kp) * n_occ_loc * n_vloc, n_vloc);
        }
        gdft_arena_free(smark);
    }

    job->bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit_ij, n_occ_loc * n_vloc, n_aux_fn, 1.0, rm12, nfit_ij,
        g_ov, n_occ_loc * n_vloc, 0.0, b_ov_out, n_occ_loc * n_vloc);
    gdft_arena_free(mark);
    return 0;
}
