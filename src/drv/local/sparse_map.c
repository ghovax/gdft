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

    sm->doi_sh = calloc((size_t)(nbas * nbas), sizeof(double));
    sm->aux_sh_atm = malloc((size_t)naux_sh * sizeof(int));
    if (!sm->doi_sh || !sm->aux_sh_atm) {
        gdft_smap_free(sm, job);
        return -1;
    }

    for (int64_t s1 = 0; s1 < nbas; s1++) {
        sm->doi_sh[s1 * nbas + s1] = shell_pair_doi(m, s1, s1);
        for (int64_t s2 = s1 + 1; s2 < nbas; s2++) {
            const double v = shell_pair_doi(m, s1, s2);
            sm->doi_sh[s1 * nbas + s2] = v;
            sm->doi_sh[s2 * nbas + s1] = v;
        }
    }
    /* Normalize shell DOI so diagonal is 1.0 */
    for (int64_t s1 = 0; s1 < nbas; s1++) {
        const double d1 = sm->doi_sh[s1 * nbas + s1];
        for (int64_t s2 = s1 + 1; s2 < nbas; s2++) {
            const double d2 = sm->doi_sh[s2 * nbas + s2];
            const double denom = sqrt(d1 * d2);
            const double norm_v = denom > 1e-30 ? (sm->doi_sh[s1 * nbas + s2] / denom) : 0.0;
            sm->doi_sh[s1 * nbas + s2] = norm_v;
            sm->doi_sh[s2 * nbas + s1] = norm_v;
        }
        sm->doi_sh[s1 * nbas + s1] = 1.0;
    }

    for (int64_t q = 0; q < naux_sh; q++)
        sm->aux_sh_atm[q] = w->df.bas[(nbas + q) * BAS_SLOTS + ATOM_OF];

    /* Compute Mulliken populations pop(i, a) and LMO shell norms w_sh(i, s) */
    const gdft_mark mark = gdft_arena_mark();
    double *sl = gdft_take((size_t)(n * o) * sizeof(double));
    double *pop = gdft_take_zeros((size_t)(o * natm) * sizeof(double));
    double *sh_norm = gdft_take_zeros((size_t)(o * nbas) * sizeof(double));
    uint8_t *dom_atm = gdft_take_zeros((size_t)(o * natm));
    uint8_t *dom_sh = gdft_take_zeros((size_t)(o * nbas));
    if (!sl || !pop || !sh_norm || !dom_atm || !dom_sh) {
        gdft_arena_free(mark);
        gdft_smap_free(sm, job);
        return -1;
    }

    job->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, ovlp, n, lmo_ao, o, 0.0, sl, o);
    for (int64_t s = 0; s < nbas; s++) {
        const int a = (int)m->sh_atm[s];
        const int64_t f0 = m->ao_offs[s], f1 = m->ao_offs[s + 1];
        for (int64_t mu = f0; mu < f1; mu++) {
            const double *lr = lmo_ao + mu * o;
            const double *sr = sl + mu * o;
            for (int64_t i = 0; i < o; i++) {
                pop[i * natm + a] += lr[i] * sr[i];
                sh_norm[i * nbas + s] += lr[i] * lr[i];
            }
        }
    }
    for (int64_t e = 0; e < o * nbas; e++)
        sh_norm[e] = sqrt(sh_norm[e]);

    const int full_domain = (t_cut_do <= 0.0 && t_cut_mkn <= 0.0);
    int64_t tot_atm = 0, tot_ao_sh = 0, tot_pao = 0, tot_aux_sh = 0;
    for (int64_t i = 0; i < o; i++) {
        int best_a = 0;
        double best_q = -1.0;
        for (int a = 0; a < natm; a++) {
            const double q = fabs(pop[i * natm + a]);
            if (q > best_q) {
                best_q = q;
                best_a = a;
            }
        }
        for (int64_t s = 0; s < nbas; s++) {
            double doi_is = 0.0;
            const double *drow = sm->doi_sh + s * nbas;
            const double *wn = sh_norm + i * nbas;
            for (int64_t t = 0; t < nbas; t++) {
                const double v = drow[t] * wn[t];
                doi_is += v * v;
            }
            doi_is = sqrt(doi_is);
            const int a = (int)m->sh_atm[s];
            const double q = fabs(pop[i * natm + a]);
            if (full_domain || a == best_a || (t_cut_mkn > 0.0 && q >= t_cut_mkn)
                || (t_cut_do > 0.0 && doi_is >= t_cut_do)) {
                dom_atm[i * natm + a] = 1;
                dom_sh[i * nbas + s] = 1;
            }
        }
        dom_atm[i * natm + best_a] = 1;
        for (int64_t s = 0; s < nbas; s++) {
            if (dom_atm[i * natm + m->sh_atm[s]])
                dom_sh[i * nbas + s] = 1;
        }
        for (int a = 0; a < natm; a++)
            if (dom_atm[i * natm + a])
                tot_atm++;
        for (int64_t s = 0; s < nbas; s++)
            if (dom_sh[i * nbas + s])
                tot_ao_sh++;
        for (int64_t p = 0; p < npao; p++)
            if (dom_atm[i * natm + pao_atm[p]])
                tot_pao++;
        for (int64_t q = 0; q < naux_sh; q++)
            if (dom_atm[i * natm + sm->aux_sh_atm[q]])
                tot_aux_sh++;
    }

    sm->atm_off = calloc((size_t)(o + 1), sizeof(int64_t));
    sm->atm_idx = malloc((size_t)(tot_atm > 0 ? tot_atm : 1) * sizeof(int64_t));
    sm->ao_sh_off = calloc((size_t)(o + 1), sizeof(int64_t));
    sm->ao_sh_idx = malloc((size_t)(tot_ao_sh > 0 ? tot_ao_sh : 1) * sizeof(int64_t));
    sm->pao_off = calloc((size_t)(o + 1), sizeof(int64_t));
    sm->pao_idx = malloc((size_t)(tot_pao > 0 ? tot_pao : 1) * sizeof(int64_t));
    sm->aux_sh_off = calloc((size_t)(o + 1), sizeof(int64_t));
    sm->aux_sh_idx = malloc((size_t)(tot_aux_sh > 0 ? tot_aux_sh : 1) * sizeof(int64_t));
    if (!sm->atm_off || !sm->atm_idx || !sm->ao_sh_off || !sm->ao_sh_idx || !sm->pao_off || !sm->pao_idx
        || !sm->aux_sh_off || !sm->aux_sh_idx) {
        gdft_arena_free(mark);
        gdft_smap_free(sm, job);
        return -1;
    }

    int64_t pa = 0, ps = 0, pp = 0, pq = 0;
    for (int64_t i = 0; i < o; i++) {
        sm->atm_off[i] = pa;
        for (int a = 0; a < natm; a++)
            if (dom_atm[i * natm + a])
                sm->atm_idx[pa++] = a;
        sm->ao_sh_off[i] = ps;
        for (int64_t s = 0; s < nbas; s++)
            if (dom_sh[i * nbas + s])
                sm->ao_sh_idx[ps++] = s;
        sm->pao_off[i] = pp;
        for (int64_t p = 0; p < npao; p++)
            if (dom_atm[i * natm + pao_atm[p]])
                sm->pao_idx[pp++] = p;
        sm->aux_sh_off[i] = pq;
        for (int64_t q = 0; q < naux_sh; q++)
            if (dom_atm[i * natm + sm->aux_sh_atm[q]])
                sm->aux_sh_idx[pq++] = nbas + q;
    }
    sm->atm_off[o] = pa;
    sm->ao_sh_off[o] = ps;
    sm->pao_off[o] = pp;
    sm->aux_sh_off[o] = pq;
    gdft_arena_free(mark);

    if (job->ci->opt_eri3c)
        job->ci->opt_eri3c(&sm->opt_3c, (int *)m->atm, m->natm, w->df.bas, (int)w->df.nsh, w->df.env);
    sm->w2 = gdft_query_work(job->ci->eri2c, 2, (int *)m->atm, m->natm, w->df.bas, w->df.nsh, w->df.env);
    sm->w3 = gdft_query_work(job->ci->eri3c, 3, (int *)m->atm, m->natm, w->df.bas, w->df.nsh, w->df.env);

    /* Precompute 2-center aux metric V_2c (O(N^2)) and sparse per-LMO half-transformed 3c cache g_lmo[i] */
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int64_t naux = sm->naux;
    const int64_t aux0 = w->df.offs[nbas];
    sm->v2c = calloc((size_t)(naux * naux), sizeof(double));
    sm->ext_fn_cnt = calloc((size_t)o, sizeof(int64_t));
    sm->ext_sh_pos = malloc((size_t)(o * nbas) * sizeof(int64_t));
    sm->g_lmo = calloc((size_t)o, sizeof(double *));
    if (!sm->v2c || !sm->ext_fn_cnt || !sm->ext_sh_pos || !sm->g_lmo) {
        gdft_smap_free(sm, job);
        return -1;
    }
    for (int64_t e = 0; e < o * nbas; e++)
        sm->ext_sh_pos[e] = -1;

    /* Determine O(1) extended AO shell set per LMO i (all s2 overlapping with any s1 in ao_sh(i)) */
    const gdft_mark cmark = gdft_arena_mark();
    double *lmax = gdft_take_zeros((size_t)(o * nbas) * sizeof(double));
    for (int64_t s = 0; s < nbas; s++) {
        const int64_t o1 = m->ao_offs[s], o2 = m->ao_offs[s + 1];
        for (int64_t mu = o1; mu < o2; mu++) {
            const double *lr = lmo_ao + mu * o;
            for (int64_t i = 0; i < o; i++) {
                const double v = fabs(lr[i]);
                if (v > lmax[i * nbas + s])
                    lmax[i * nbas + s] = v;
            }
        }
    }
    for (int64_t i = 0; i < o; i++) {
        int64_t fn = 0;
        for (int64_t s2 = 0; s2 < nbas; s2++) {
            int keep = 0;
            if (!w->schwarz) {
                keep = 1;
            } else {
                for (int64_t s1 = 0; s1 < nbas; s1++) {
                    if (lmax[i * nbas + s1] > 1.0e-10 && w->schwarz[s1 * nbas + s2] >= 1.0e-10) {
                        keep = 1;
                        break;
                    }
                }
            }
            if (keep) {
                sm->ext_sh_pos[i * nbas + s2] = fn;
                fn += m->ao_offs[s2 + 1] - m->ao_offs[s2];
            }
        }
        sm->ext_fn_cnt[i] = fn;
        sm->g_lmo[i] = calloc((size_t)(naux * (fn > 0 ? fn : 1)), sizeof(double));
        if (!sm->g_lmo[i]) {
            gdft_arena_free(cmark);
            gdft_smap_free(sm, job);
            return -1;
        }
    }

    int64_t max_sh_fn = 1;
    for (int64_t s = 0; s < w->df.nsh; s++) {
        const int64_t d = w->df.offs[s + 1] - w->df.offs[s];
        if (d > max_sh_fn)
            max_sh_fn = d;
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

    /* Single O(N) parallel pass over 3-center integrals to populate g_lmo[i] for all LMOs i */
#pragma omp parallel num_threads(nth) if (nth > 1 && naux_sh >= 4)
    {
        double *b3 = gdft_scr(0, (size_t)(max_sh_fn * max_sh_fn * max_sh_fn) * sizeof(double));
        double *w3 = sm->w3 > 0 ? gdft_scr(1, (size_t)sm->w3 * sizeof(double)) : NULL;
#pragma omp for schedule(dynamic, 1)
        for (int64_t q = 0; q < naux_sh; q++) {
            const int64_t sp = nbas + q;
            const int64_t op = w->df.offs[sp] - aux0, dp = w->df.offs[sp + 1] - w->df.offs[sp];
            for (int64_t s1 = 0; s1 < nbas; s1++) {
                const int64_t o1 = m->ao_offs[s1], d1 = m->ao_offs[s1 + 1] - o1;
                for (int64_t s2 = s1; s2 < nbas; s2++) {
                    if (w->schwarz && w->schwarz[s1 * nbas + s2] < 1.0e-10)
                        continue;
                    int any = 0;
                    for (int64_t i = 0; i < o; i++) {
                        if ((lmax[i * nbas + s1] > 1.0e-10 && sm->ext_sh_pos[i * nbas + s2] >= 0)
                            || (s1 != s2 && lmax[i * nbas + s2] > 1.0e-10 && sm->ext_sh_pos[i * nbas + s1] >= 0)) {
                            any = 1;
                            break;
                        }
                    }
                    if (!any)
                        continue;
                    const int64_t o2 = m->ao_offs[s2], d2 = m->ao_offs[s2 + 1] - o2;
                    int shs[3] = { (int)s1, (int)s2, (int)sp };
                    if (!smap_intg(job->ci->eri3c, b3, shs, m, &w->df, sm->opt_3c, w3))
                        continue;
                    for (int64_t i = 0; i < o; i++) {
                        const int64_t p2 = sm->ext_sh_pos[i * nbas + s2];
                        const int64_t p1 = sm->ext_sh_pos[i * nbas + s1];
                        const int do12 = (lmax[i * nbas + s1] > 1.0e-10 && p2 >= 0);
                        const int do21 = (s1 != s2 && lmax[i * nbas + s2] > 1.0e-10 && p1 >= 0);
                        if (!do12 && !do21)
                            continue;
                        const int64_t fn_i = sm->ext_fn_cnt[i];
                        double *gi = sm->g_lmo[i];
                        for (int64_t kp = 0; kp < dp; kp++) {
                            const double *bp = b3 + kp * d2 * d1;
                            double *grow = gi + (op + kp) * fn_i;
                            if (do12) {
                                for (int64_t k2 = 0; k2 < d2; k2++) {
                                    double acc = 0.0;
                                    const double *col = bp + k2 * d1;
                                    for (int64_t k1 = 0; k1 < d1; k1++)
                                        acc += col[k1] * lmo_ao[(o1 + k1) * o + i];
                                    grow[p2 + k2] += acc;
                                }
                            }
                            if (do21) {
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
        }
    }
    gdft_arena_free(cmark);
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
    const int64_t aux0 = w->df.offs[sm->nbas];
    const int64_t naux = sm->naux;
    for (int64_t a = 0; a < n_aux_sh; a++) {
        const int64_t sa = aux_sh[a];
        const int64_t ga = w->df.offs[sa] - aux0;
        const int64_t da = loc_off[a + 1] - loc_off[a], oa = loc_off[a];
        for (int64_t b = a; b < n_aux_sh; b++) {
            const int64_t sb = aux_sh[b];
            const int64_t gb = w->df.offs[sb] - aux0;
            const int64_t db = loc_off[b + 1] - loc_off[b], ob = loc_off[b];
            for (int64_t ka = 0; ka < da; ka++) {
                const double *vrow = sm->v2c + (ga + ka) * naux + gb;
                for (int64_t kb = 0; kb < db; kb++) {
                    const double val = vrow[kb];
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

    (void)lmo_i;
    (void)lmo_j;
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

    /* Gather precomputed O(1) sparse per-LMO half-transformed integrals (ZERO cint3c2e calls per pair!) */
    const int64_t aux0 = w->df.offs[sm->nbas];
    const int64_t fn_i = sm->ext_fn_cnt[i];
    const double *gi_src = sm->g_lmo[i];
    const int64_t *pos_i = sm->ext_sh_pos + i * sm->nbas;
    const int64_t fn_j = gn_j ? sm->ext_fn_cnt[j] : 0;
    const double *gj_src = gn_j ? sm->g_lmo[j] : NULL;
    const int64_t *pos_j = gn_j ? (sm->ext_sh_pos + j * sm->nbas) : NULL;
    for (int64_t ip = 0; ip < n_aux_sh; ip++) {
        const int64_t sp = aux_tmp[ip];
        const int64_t gp = w->df.offs[sp] - aux0;
        const int64_t op = loc_off[ip], dp = loc_off[ip + 1] - op;
        for (int64_t kp = 0; kp < dp; kp++) {
            const double *sri = gi_src + (gp + kp) * fn_i;
            double *dri = gn_i + (op + kp) * n_ao_fn;
            for (int64_t ib = 0; ib < n_ao_ij; ib++) {
                const int64_t s2 = ao_ij[ib];
                const int64_t p2 = pos_i[s2];
                if (p2 >= 0) {
                    const int64_t d2 = m->ao_offs[s2 + 1] - m->ao_offs[s2];
                    memcpy(dri + ao_loc_off[ib], sri + p2, (size_t)d2 * sizeof(double));
                }
            }
            if (gn_j) {
                const double *srj = gj_src + (gp + kp) * fn_j;
                double *drj = gn_j + (op + kp) * n_ao_fn;
                for (int64_t ib = 0; ib < n_ao_ij; ib++) {
                    const int64_t s2 = ao_ij[ib];
                    const int64_t p2 = pos_j[s2];
                    if (p2 >= 0) {
                        const int64_t d2 = m->ao_offs[s2 + 1] - m->ao_offs[s2];
                        memcpy(drj + ao_loc_off[ib], srj + p2, (size_t)d2 * sizeof(double));
                    }
                }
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

    int64_t n_ao_fn = 0, max_sh_fn = 1;
    for (int64_t ia = 0; ia < n_ao_ij; ia++)
        n_ao_fn += m->ao_offs[ao_ij[ia] + 1] - m->ao_offs[ao_ij[ia]];
    for (int64_t s = 0; s < w->df.nsh; s++) {
        const int64_t d = w->df.offs[s + 1] - w->df.offs[s];
        if (d > max_sh_fn)
            max_sh_fn = d;
    }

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

    int64_t max_sh_fn = 1;
    for (int64_t s = 0; s < w->df.nsh; s++) {
        const int64_t d = w->df.offs[s + 1] - w->df.offs[s];
        if (d > max_sh_fn) max_sh_fn = d;
    }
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
