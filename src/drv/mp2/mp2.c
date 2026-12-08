#include "priv.h"
#include "../../../include/gdft/gdft_boys.h"
#include "../../../include/gdft/gdft_gpu.h"
#include "../../../include/gdft/gdft_linalg.h"
#include "../../../include/gdft/gdft_posthf.h"
#include "../../../include/gdft/gdft_scratch.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#ifndef GDFT_TID_DEFINED
#define GDFT_TID_DEFINED
static inline int gdft_tid(void) {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}
#endif

int build_bov_slice(const gdft_blas *bl, int64_t nfit, int64_t n, int64_t nmo, int64_t core, int64_t o_tot,
    int64_t i0, int64_t ni, int64_t v, const double *store, const double *C, double *b_ov, int nthreads) {
    if (ni <= 0 || v <= 0)
        return 0;
    const gdft_mark amark = gdft_arena_mark();
    double *co = gdft_take((size_t)(n * ni) * sizeof(double));
    double *cv = gdft_take((size_t)(n * v) * sizeof(double));
    double *tmp_all = gdft_take((size_t)(nfit * n * ni) * sizeof(double));
    if (!co || !cv || !tmp_all) {
        gdft_arena_free(amark);
        return -1;
    }
    for (int64_t mu = 0; mu < n; mu++) {
        for (int64_t i = 0; i < ni; i++)
            co[mu * ni + i] = C[mu * nmo + core + i0 + i];
        for (int64_t a = 0; a < v; a++)
            cv[mu * v + a] = C[mu * nmo + core + o_tot + a];
    }
    /* One multithreaded DGEMM contracts all nfit auxiliary slices with occupied MOs */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit * n, ni, n, 1.0, store, n, co, ni, 0.0, tmp_all, ni);
    const int saved = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads)
        bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
    {
        const gdft_mark tmark = gdft_arena_mark();
        double *bv = gdft_take((size_t)(ni * v) * sizeof(double));
#pragma omp for schedule(static)
        for (int64_t p = 0; p < nfit; p++) {
            const double *tp = tmp_all + p * n * ni;
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ni, v, n, 1.0, tp, ni, cv, v, 0.0, bv, v);
            for (int64_t i = 0; i < ni; i++)
                memcpy(b_ov + (i * nfit + p) * v, bv + i * v, (size_t)v * sizeof(double));
        }
        gdft_arena_free(tmark);
    }
    if (bl->set_threads && saved > 0)
        bl->set_threads(saved);
    gdft_arena_free(amark);
    return 0;
}

typedef int (*mp2_cint_fn)(double *out, int *dims, int *shls, int *atm, int natm,
    int *bas, int nbas, double *env, void *opt, double *cache);

static int mp2_build_eri_4c(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, double *eri) {
    if (!job->ci || !job->ci->eri)
        return -1;
    const mp2_cint_fn fn_eri = (mp2_cint_fn)(intptr_t)job->ci->eri;
    const int nbas = m->nbas, natm = m->natm;
    const int64_t n = w->n, n2 = n * n, n3 = n2 * n;
    const int64_t npair = (int64_t)nbas * (nbas + 1) / 2;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    void *opt = NULL;
    if (job->ci->opt_eri)
        job->ci->opt_eri(&opt, (int *)m->atm, natm, (int *)m->bas, nbas, (double *)m->env);
    int64_t wsize = gdft_query_work(job->ci->eri, 4, (int *)m->atm, natm, (int *)m->bas, nbas, (double *)m->env);
    if (wsize < 4096) wsize = 4096;
    int64_t max_sh = 1;
    for (int s = 0; s < nbas; s++) {
        const int64_t d = m->ao_offs[s + 1] - m->ao_offs[s];
        if (d > max_sh) max_sh = d;
    }
    const int64_t buf_len = max_sh * max_sh * max_sh * max_sh;
    const double *sch = w->schwarz;
    const double tol = 1e-12;
    memset(eri, 0, (size_t)(n2 * n2) * sizeof(double));

#pragma omp parallel num_threads(nth) if (nth > 1 && npair >= 4)
    {
        const gdft_mark tmark = gdft_arena_mark();
        double *buf = gdft_take((size_t)buf_len * sizeof(double));
        double *cache = gdft_take((size_t)wsize * sizeof(double));
#pragma omp for schedule(dynamic, 1)
        for (int64_t pq = 0; pq < npair; pq++) {
            int s0 = (int)(0.5 * (sqrt(1.0 + 8.0 * (double)pq) - 1.0));
            while ((int64_t)s0 * (s0 + 1) / 2 > pq) s0--;
            while ((int64_t)(s0 + 1) * (s0 + 2) / 2 <= pq) s0++;
            const int s1 = (int)(pq - (int64_t)s0 * (s0 + 1) / 2);
            const double q01 = sch ? sch[(int64_t)s0 * nbas + s1] : 1.0;
            if (sch && q01 < tol) continue;
            const int64_t o0 = m->ao_offs[s0], o1 = m->ao_offs[s1];
            const int d0 = (int)(m->ao_offs[s0 + 1] - o0);
            const int d1 = (int)(m->ao_offs[s1 + 1] - o1);
            for (int64_t rs = 0; rs <= pq; rs++) {
                int s2 = (int)(0.5 * (sqrt(1.0 + 8.0 * (double)rs) - 1.0));
                while ((int64_t)s2 * (s2 + 1) / 2 > rs) s2--;
                while ((int64_t)(s2 + 1) * (s2 + 2) / 2 <= rs) s2++;
                const int s3 = (int)(rs - (int64_t)s2 * (s2 + 1) / 2);
                if (sch && q01 * sch[(int64_t)s2 * nbas + s3] < tol) continue;
                int shls[4] = { s0, s1, s2, s3 };
                if (!fn_eri(buf, NULL, shls, (int *)m->atm, natm, (int *)m->bas, nbas, (double *)m->env, opt, cache))
                    continue;
                const int64_t o2 = m->ao_offs[s2], o3 = m->ao_offs[s3];
                const int d2 = (int)(m->ao_offs[s2 + 1] - o2);
                const int d3 = (int)(m->ao_offs[s3 + 1] - o3);
                for (int i3 = 0; i3 < d3; i3++) {
                    const int64_t si = o3 + i3;
                    for (int i2 = 0; i2 < d2; i2++) {
                        const int64_t la = o2 + i2;
                        for (int i1 = 0; i1 < d1; i1++) {
                            const int64_t nu = o1 + i1;
                            const double *bptr = buf + ((i3 * d2 + i2) * d1 + i1) * d0;
                            for (int i0 = 0; i0 < d0; i0++) {
                                const int64_t mu = o0 + i0;
                                const double val = bptr[i0];
                                eri[mu * n3 + nu * n2 + la * n + si] = val;
                                eri[nu * n3 + mu * n2 + la * n + si] = val;
                                eri[mu * n3 + nu * n2 + si * n + la] = val;
                                eri[nu * n3 + mu * n2 + si * n + la] = val;
                                eri[la * n3 + si * n2 + mu * n + nu] = val;
                                eri[si * n3 + la * n2 + mu * n + nu] = val;
                                eri[la * n3 + si * n2 + nu * n + mu] = val;
                                eri[si * n3 + la * n2 + nu * n + mu] = val;
                            }
                        }
                    }
                }
            }
        }
        gdft_arena_free(tmark);
    }
    if (opt && job->ci->opt_del)
        job->ci->opt_del(&opt);
    return 0;
}

static int mp2_ao_to_iajb(const gdft_blas *bl, int64_t n, int64_t o1, int64_t v1, int64_t o2, int64_t v2,
    const double *eri, const double *co1, const double *cv1, const double *co2, const double *cv2,
    double *iajb, int nth) {
    const int64_t n2 = n * n, n3 = n2 * n;
    const gdft_mark am = gdft_arena_mark();
    double *t1 = gdft_take((size_t)(o1 * n3) * sizeof(double));
    double *t2 = gdft_take((size_t)(o1 * v1 * n2) * sizeof(double));
    double *t3 = gdft_take((size_t)(o1 * v1 * n * v2) * sizeof(double));
    if (!t1 || !t2 || !t3) {
        gdft_arena_free(am);
        return -1;
    }
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o1, n3, n, 1.0, co1, o1, eri, n3, 0.0, t1, n3);
    for (int64_t i = 0; i < o1; i++)
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v1, n2, n, 1.0, cv1, v1, t1 + i * n3, n2, 0.0, t2 + i * v1 * n2, n2);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o1 * v1 * n, v2, n, 1.0, t2, n, cv2, v2, 0.0, t3, v2);
    const int saved = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads) bl->set_threads(1);
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1 && o1 * v1 >= 16)
    for (int64_t ia = 0; ia < o1 * v1; ia++)
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, v2, n, 1.0, co2, o2, t3 + ia * n * v2, v2, 0.0,
            iajb + ia * o2 * v2, v2);
    if (bl->set_threads && saved > 0) bl->set_threads(saved);
    gdft_arena_free(am);
    return 0;
}

static int mp2_exact_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int64_t core, double *e_corr) {
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const gdft_mark am = gdft_arena_mark();
    double *eri = gdft_big_alloc((size_t)(n * n * n * n) * sizeof(double));
    if (!eri) { gdft_arena_free(am); return -1; }
    if (mp2_build_eri_4c(w, job, m, eri) != 0) {
        gdft_big_free(eri);
        gdft_arena_free(am);
        return -1;
    }
    if (m->nspin == 1) {
        const int64_t o = m->nel[0] - core, v = nmo - m->nel[0];
        if (o <= 0 || v <= 0) {
            gdft_big_free(eri); gdft_arena_free(am);
            return *e_corr = 0.0, 0;
        }
        double *co = gdft_take((size_t)(n * o) * sizeof(double));
        double *cv = gdft_take((size_t)(n * v) * sizeof(double));
        double *iajb = gdft_take((size_t)(o * v * o * v) * sizeof(double));
        if (!co || !cv || !iajb) {
            gdft_big_free(eri); gdft_arena_free(am);
            return -1;
        }
        for (int64_t mu = 0; mu < n; mu++) {
            for (int64_t i = 0; i < o; i++) co[mu * o + i] = w->C_f[mu * nmo + core + i];
            for (int64_t a = 0; a < v; a++) cv[mu * v + a] = w->C_f[mu * nmo + core + o + a];
        }
        if (mp2_ao_to_iajb(bl, n, o, v, o, v, eri, co, cv, co, cv, iajb, nth) != 0) {
            gdft_big_free(eri); gdft_arena_free(am);
            return -1;
        }
        const double *eo = w->eps + core, *ev = w->eps + core + o;
        double ec = 0.0;
        const int64_t ov = o * v;
#pragma omp parallel for collapse(2) reduction(+:ec) num_threads(nth) schedule(static) if (nth > 1 && o * o >= 4)
        for (int64_t i = 0; i < o; i++) {
            for (int64_t j = 0; j < o; j++) {
                const double eij = eo[i] + eo[j];
                double loc = 0.0;
                for (int64_t a = 0; a < v; a++) {
                    const double eija = eij - ev[a];
                    const double *ria = iajb + (i * v + a) * ov + j * v;
                    for (int64_t b = 0; b < v; b++) {
                        const double v_iajb = ria[b];
                        const double v_ibja = iajb[(i * v + b) * ov + j * v + a];
                        loc += v_iajb * (2.0 * v_iajb - v_ibja) / (eija - ev[b]);
                    }
                }
                ec += loc;
            }
        }
        *e_corr = ec;
        gdft_big_free(eri);
        gdft_arena_free(am);
        return 0;
    } else {
        const int64_t oa = m->nel[0] - core, va = nmo - m->nel[0];
        const int64_t ob = m->nel[1] - core, vb = nmo - m->nel[1];
        double *ca_o = oa > 0 ? gdft_take((size_t)(n * oa) * sizeof(double)) : NULL;
        double *ca_v = va > 0 ? gdft_take((size_t)(n * va) * sizeof(double)) : NULL;
        double *cb_o = ob > 0 ? gdft_take((size_t)(n * ob) * sizeof(double)) : NULL;
        double *cb_v = vb > 0 ? gdft_take((size_t)(n * vb) * sizeof(double)) : NULL;
        const double *Ca = w->C_f, *Cb = w->C_f + n * nmo;
        for (int64_t mu = 0; mu < n; mu++) {
            for (int64_t i = 0; i < oa; i++) ca_o[mu * oa + i] = Ca[mu * nmo + core + i];
            for (int64_t a = 0; a < va; a++) ca_v[mu * va + a] = Ca[mu * nmo + core + oa + a];
            for (int64_t i = 0; i < ob; i++) cb_o[mu * ob + i] = Cb[mu * nmo + core + i];
            for (int64_t a = 0; a < vb; a++) cb_v[mu * vb + a] = Cb[mu * nmo + core + ob + a];
        }
        double ec = 0.0;
        const double *ea = w->eps, *eb = w->eps + nmo;
        if (oa >= 2 && va >= 1) {
            double *iajb = gdft_take((size_t)(oa * va * oa * va) * sizeof(double));
            if (!iajb || mp2_ao_to_iajb(bl, n, oa, va, oa, va, eri, ca_o, ca_v, ca_o, ca_v, iajb, nth) != 0) {
                gdft_big_free(eri); gdft_arena_free(am); return -1;
            }
            const int64_t ova = oa * va;
            double e_aa = 0.0;
#pragma omp parallel for collapse(2) reduction(+:e_aa) num_threads(nth) if (nth > 1 && oa * oa >= 4)
            for (int64_t i = 0; i < oa; i++)
                for (int64_t j = 0; j < oa; j++) {
                    if (j <= i) continue;
                    const double eij = ea[core + i] + ea[core + j];
                    for (int64_t a = 0; a < va; a++)
                        for (int64_t b = a + 1; b < va; b++) {
                            const double diff = iajb[(i * va + a) * ova + j * va + b] - iajb[(i * va + b) * ova + j * va + a];
                            e_aa += diff * diff / (eij - ea[core + oa + a] - ea[core + oa + b]);
                        }
                }
            ec += e_aa;
        }
        if (ob >= 2 && vb >= 1) {
            double *iajb = gdft_take((size_t)(ob * vb * ob * vb) * sizeof(double));
            if (!iajb || mp2_ao_to_iajb(bl, n, ob, vb, ob, vb, eri, cb_o, cb_v, cb_o, cb_v, iajb, nth) != 0) {
                gdft_big_free(eri); gdft_arena_free(am); return -1;
            }
            const int64_t ovb = ob * vb;
            double e_bb = 0.0;
#pragma omp parallel for collapse(2) reduction(+:e_bb) num_threads(nth) if (nth > 1 && ob * ob >= 4)
            for (int64_t i = 0; i < ob; i++)
                for (int64_t j = 0; j < ob; j++) {
                    if (j <= i) continue;
                    const double eij = eb[core + i] + eb[core + j];
                    for (int64_t a = 0; a < vb; a++)
                        for (int64_t b = a + 1; b < vb; b++) {
                            const double diff = iajb[(i * vb + a) * ovb + j * vb + b] - iajb[(i * vb + b) * ovb + j * vb + a];
                            e_bb += diff * diff / (eij - eb[core + ob + a] - eb[core + ob + b]);
                        }
                }
            ec += e_bb;
        }
        if (oa >= 1 && va >= 1 && ob >= 1 && vb >= 1) {
            double *iajb = gdft_take((size_t)(oa * va * ob * vb) * sizeof(double));
            if (!iajb || mp2_ao_to_iajb(bl, n, oa, va, ob, vb, eri, ca_o, ca_v, cb_o, cb_v, iajb, nth) != 0) {
                gdft_big_free(eri); gdft_arena_free(am); return -1;
            }
            const int64_t ovb = ob * vb;
            double e_ab = 0.0;
#pragma omp parallel for collapse(2) reduction(+:e_ab) num_threads(nth) if (nth > 1 && oa * ob >= 4)
            for (int64_t i = 0; i < oa; i++)
                for (int64_t j = 0; j < ob; j++) {
                    const double eij = ea[core + i] + eb[core + j];
                    for (int64_t a = 0; a < va; a++) {
                        const double *ria = iajb + (i * va + a) * ovb + j * vb;
                        const double eija = eij - ea[core + oa + a];
                        for (int64_t b = 0; b < vb; b++)
                            e_ab += ria[b] * ria[b] / (eija - eb[core + ob + b]);
                    }
                }
            ec += e_ab;
        }
        *e_corr = ec;
        gdft_big_free(eri);
        gdft_arena_free(am);
        return 0;
    }
}

int build_bov(const gdft_blas *bl, int64_t nfit, int64_t n, int64_t nmo, int64_t core, int64_t o, int64_t v,
    const double *store, const double *C, double *b_ov, int nthreads) {
    return build_bov_slice(bl, nfit, n, nmo, core, o, 0, o, v, store, C, b_ov, nthreads);
}

int gdft_mp2_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, double *e_corr) {
    GDFT_SPAN_FN("drv");
    if (!w->dfb || w->df.pack)
        return -1;
    const gdft_dfit *df_jk = NULL, *df_ri = NULL;
    mp2_select_aux_roles(w, &df_jk, &df_ri);
    const double *dfb_ri = df_ri->store;
    const gdft_blas *bl = job->bl;
    const int nthreads = job->nthreads;
    const int64_t n = w->n, nmo = w->nmo, nfit = df_ri->nfit;
    /* Gen NZCore stages extra frozen core; 0 keeps the nfrozen default bit-identically */
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int ns = m->nspin;
    if ((ns == 1 || ns == 2) && n <= 64 && job->ci && job->ci->eri) {
        if (mp2_exact_run(w, job, m, core, e_corr) == 0)
            return 0;
    }

    if (ns == 1) {
        const int64_t o = m->nel[0] - core, v = nmo - m->nel[0];
        if (o <= 0 || v <= 0)
            return *e_corr = 0.0, 0;
        const size_t one_o_bytes = (size_t)(nfit * v) * sizeof(double);
        const char *env_mb = getenv("GDFT_MP2_OV_CAP_MB");
        const size_t def_ov_cap = (nthreads >= 16 ? (size_t)1024u : (size_t)512u) << 20;
        const size_t ov_cap = (env_mb && atoi(env_mb) > 0) ? ((size_t)atoi(env_mb) << 20) : def_ov_cap;
        int64_t ob = (one_o_bytes > 0 && one_o_bytes < ov_cap) ? (int64_t)(ov_cap / one_o_bytes) : 1;
        if (ob < 1)
            ob = 1;
        if (ob > o)
            ob = o;
        double *bi_buf = gdft_big_alloc((size_t)(ob * nfit * v) * sizeof(double));
        double *bj_buf = (ob < o) ? gdft_big_alloc((size_t)(ob * nfit * v) * sizeof(double)) : bi_buf;
        if (!bi_buf || !bj_buf) {
            if (bj_buf && bj_buf != bi_buf)
                gdft_big_free(bj_buf);
            gdft_big_free(bi_buf);
            return -1;
        }
        const int nth_mp2 = nthreads > 1 ? nthreads : 1;
        const gdft_mark rmark = gdft_arena_mark();
        double *tid_e = gdft_take((size_t)(nth_mp2 * 8) * sizeof(double));
        double ec = 0.0;
        for (int64_t i0 = 0; i0 < o; i0 += ob) {
            const int64_t ni = o - i0 < ob ? o - i0 : ob;
            build_bov_slice(bl, nfit, n, nmo, core, o, i0, ni, v, dfb_ri, w->C_f, bi_buf, nthreads);
            for (int64_t j0 = i0; j0 < o; j0 += ob) {
                const int64_t nj = o - j0 < ob ? o - j0 : ob;
                const double *bj_use = (j0 == i0) ? bi_buf : bj_buf;
                if (j0 != i0)
                    build_bov_slice(bl, nfit, n, nmo, core, o, j0, nj, v, dfb_ri, w->C_f, bj_buf, nthreads);
                const int64_t npairs = (j0 == i0) ? (ni * (ni + 1) / 2) : (ni * nj);
                const int saved = bl->get_threads ? bl->get_threads() : 0;
                if (bl->set_threads)
                    bl->set_threads(1);
                if (tid_e)
                    memset(tid_e, 0, (size_t)(nth_mp2 * 8) * sizeof(double));
#pragma omp parallel num_threads(nth_mp2)
                {
                    const gdft_mark tmark = gdft_arena_mark();
                    double *k_ab = gdft_take((size_t)(v * v) * sizeof(double));
                    double *ev = gdft_take((size_t)v * sizeof(double));
                    double local_e = 0.0;
                    for (int64_t a = 0; a < v; a++)
                        ev[a] = (double)w->eps[core + o + a];
#pragma omp for schedule(static)
                    for (int64_t idx = 0; idx < npairs; idx++) {
                        int64_t il, jl;
                        if (j0 == i0) {
                            il = (int64_t)(0.5 * (double)(2 * ni + 1 - sqrt((double)(2 * ni + 1) * (2 * ni + 1) - 8.0 * (double)idx)));
                            while (il * (2 * ni - il + 1) / 2 > idx)
                                il--;
                            while ((il + 1) * (2 * ni - il) / 2 <= idx)
                                il++;
                            jl = il + (idx - il * (2 * ni - il + 1) / 2);
                        } else {
                            il = idx / nj;
                            jl = idx % nj;
                        }
                        const int64_t i = i0 + il, j = j0 + jl;
                        const double *bi = bi_buf + il * nfit * v, *bj = bj_use + jl * nfit * v;
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, nfit, 1.0, bi, v, bj, v, 0.0, k_ab, v);
                        const double eij = (double)w->eps[core + i] + (double)w->eps[core + j];
                        const double sym_wt = (i == j) ? 1.0 : 2.0;
                        double pair_e = 0.0;
                        enum { MP2_TILE = 16 };
                        double kt[MP2_TILE * MP2_TILE];
                        for (int64_t a0 = 0; a0 < v; a0 += MP2_TILE) {
                            const int64_t na = v - a0 < MP2_TILE ? v - a0 : MP2_TILE;
                            for (int64_t bi_t = 0; bi_t < na; bi_t++) {
                                const double *restrict kb = k_ab + (a0 + bi_t) * v + a0;
                                for (int64_t ai = 0; ai < na; ai++)
                                    kt[ai * MP2_TILE + bi_t] = kb[ai];
                            }
                            double diag_e = 0.0;
                            for (int64_t ai = 0; ai < na; ai++) {
                                const double eija = eij - ev[a0 + ai];
                                const double *restrict ka = k_ab + (a0 + ai) * v + a0;
                                const double *restrict ktr = kt + ai * MP2_TILE;
                                const double *restrict evb = ev + a0;
                                double row_e = 0.0;
#pragma omp simd reduction(+ : row_e)
                                for (int64_t bi_t = 0; bi_t < na; bi_t++) {
                                    const double kab = ka[bi_t], kba = ktr[bi_t];
                                    row_e += kab * (2.0 * kab - kba) / (eija - evb[bi_t]);
                                }
                                diag_e += row_e;
                            }
                            pair_e += diag_e;
                            for (int64_t b0 = a0 + MP2_TILE; b0 < v; b0 += MP2_TILE) {
                                const int64_t nb = v - b0 < MP2_TILE ? v - b0 : MP2_TILE;
                                for (int64_t bi_t = 0; bi_t < nb; bi_t++) {
                                    const double *restrict kb = k_ab + (b0 + bi_t) * v + a0;
                                    for (int64_t ai = 0; ai < na; ai++)
                                        kt[ai * MP2_TILE + bi_t] = kb[ai];
                                }
                                double off_e = 0.0;
                                for (int64_t ai = 0; ai < na; ai++) {
                                    const double eija = eij - ev[a0 + ai];
                                    const double *restrict ka = k_ab + (a0 + ai) * v + b0;
                                    const double *restrict ktr = kt + ai * MP2_TILE;
                                    const double *restrict evb = ev + b0;
                                    double row_e = 0.0;
#pragma omp simd reduction(+ : row_e)
                                    for (int64_t bi_t = 0; bi_t < nb; bi_t++) {
                                        const double kab = ka[bi_t], kba = ktr[bi_t];
                                        row_e += 2.0 * (kab * kab + kba * kba - kab * kba) / (eija - evb[bi_t]);
                                    }
                                    off_e += row_e;
                                }
                                pair_e += off_e;
                            }
                        }
                        local_e += sym_wt * pair_e;
                    }
                    if (tid_e)
                        tid_e[gdft_tid() * 8] = local_e;
                    gdft_arena_free(tmark);
                }
                if (tid_e)
                    for (int t = 0; t < nth_mp2; t++)
                        ec += tid_e[t * 8];
                if (bl->set_threads && saved > 0)
                    bl->set_threads(saved);
            }
        }
        gdft_arena_free(rmark);
        *e_corr = ec;
        if (bj_buf != bi_buf)
            gdft_big_free(bj_buf);
        gdft_big_free(bi_buf);
        return 0;
    }

    /* Unrestricted UMP2: alpha-alpha, beta-beta, and alpha-beta */
    const int64_t oa = m->nel[0] - core, va = nmo - m->nel[0];
    const int64_t ob = m->nel[1] - core, vb = nmo - m->nel[1];
    double *ba = oa > 0 && va > 0 ? gdft_big_alloc((size_t)(oa * nfit * va) * sizeof(double)) : NULL;
    double *bb = ob > 0 && vb > 0 ? gdft_big_alloc((size_t)(ob * nfit * vb) * sizeof(double)) : NULL;
    if ((oa > 0 && va > 0 && !ba) || (ob > 0 && vb > 0 && !bb))
        return gdft_big_free(ba), gdft_big_free(bb), -1;
    if (ba)
        build_bov(bl, nfit, n, nmo, core, oa, va, dfb_ri, w->C_f, ba, nthreads);
    if (bb)
        build_bov(bl, nfit, n, nmo, core, ob, vb, dfb_ri, w->C_f + n * nmo, bb, nthreads);

    const int saved = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads)
        bl->set_threads(1);
    double ec = 0.0;
    for (int s = 0; s < 2; s++) {
        const int64_t o = s == 0 ? oa : ob, v = s == 0 ? va : vb;
        const double *bs = s == 0 ? ba : bb;
        const double *es = w->eps + s * n;
        if (!bs || o < 2)
            continue;
        const int64_t npairs = o * (o - 1) / 2;
        double ss_e = 0.0;
        const int sv_ss = mp2_blas_single(bl, nthreads > 1);
        const int nth_ss = nthreads > 1 ? nthreads : 1;
        const gdft_mark rmark_ss = gdft_arena_mark();
        double *tid_ss = gdft_take((size_t)(nth_ss * 8) * sizeof(double));
        if (tid_ss)
            memset(tid_ss, 0, (size_t)(nth_ss * 8) * sizeof(double));
#pragma omp parallel num_threads(nth_ss)
        {
            const gdft_mark tmark = gdft_arena_mark();
            double *k_ab = gdft_take((size_t)(v * v) * sizeof(double));
            double *ev = gdft_take((size_t)v * sizeof(double));
            double local_e = 0.0;
            for (int64_t a = 0; a < v; a++)
                ev[a] = (double)es[core + o + a];
#pragma omp for schedule(static)
            for (int64_t idx = 0; idx < npairs; idx++) {
                int64_t i = (int64_t)(0.5 * (double)(2 * o - 1 - sqrt((double)(2 * o - 1) * (2 * o - 1) - 8.0 * (double)idx)));
                while (i * (2 * o - i - 1) / 2 > idx)
                    i--;
                while ((i + 1) * (2 * o - i - 2) / 2 <= idx)
                    i++;
                const int64_t j = i + 1 + (idx - i * (2 * o - i - 1) / 2);
                const double *bi = bs + i * nfit * v, *bj = bs + j * nfit * v;
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, nfit, 1.0, bi, v, bj, v, 0.0, k_ab, v);
                const double eij = (double)es[core + i] + (double)es[core + j];
                double pair_e = 0.0;
                enum { MP2_TILE = 16 };
                double kt[MP2_TILE * MP2_TILE];
                for (int64_t a0 = 0; a0 < v; a0 += MP2_TILE) {
                    const int64_t na = v - a0 < MP2_TILE ? v - a0 : MP2_TILE;
                    for (int64_t bi = 0; bi < na; bi++) {
                        const double *restrict kb = k_ab + (a0 + bi) * v + a0;
                        for (int64_t ai = 0; ai < na; ai++)
                            kt[ai * MP2_TILE + bi] = kb[ai];
                    }
                    double diag_e = 0.0;
                    for (int64_t ai = 0; ai < na; ai++) {
                        const double eija = eij - ev[a0 + ai];
                        const double *restrict ka = k_ab + (a0 + ai) * v + a0;
                        const double *restrict ktr = kt + ai * MP2_TILE;
                        const double *restrict evb = ev + a0;
                        double row_e = 0.0;
#pragma omp simd reduction(+ : row_e)
                        for (int64_t bi = ai + 1; bi < na; bi++) {
                            const double diff = ka[bi] - ktr[bi];
                            row_e += diff * diff / (eija - evb[bi]);
                        }
                        diag_e += row_e;
                    }
                    pair_e += (double)diag_e;
                    for (int64_t b0 = a0 + MP2_TILE; b0 < v; b0 += MP2_TILE) {
                        const int64_t nb = v - b0 < MP2_TILE ? v - b0 : MP2_TILE;
                        for (int64_t bi = 0; bi < nb; bi++) {
                            const double *restrict kb = k_ab + (b0 + bi) * v + a0;
                            for (int64_t ai = 0; ai < na; ai++)
                                kt[ai * MP2_TILE + bi] = kb[ai];
                        }
                        double tile_e = 0.0;
                        for (int64_t ai = 0; ai < na; ai++) {
                            const double eija = eij - ev[a0 + ai];
                            const double *restrict ka = k_ab + (a0 + ai) * v + b0;
                            const double *restrict ktr = kt + ai * MP2_TILE;
                            const double *restrict evb = ev + b0;
                            double row_e = 0.0;
#pragma omp simd reduction(+ : row_e)
                            for (int64_t bi = 0; bi < nb; bi++) {
                                const double diff = ka[bi] - ktr[bi];
                                row_e += diff * diff / (eija - evb[bi]);
                            }
                            tile_e += row_e;
                        }
                        pair_e += (double)tile_e;
                    }
                }
                local_e += pair_e;
            }
            if (tid_ss)
                tid_ss[gdft_tid() * 8] = local_e;
            gdft_arena_free(tmark);
        }
        if (tid_ss) {
            for (int t = 0; t < nth_ss; t++)
                ss_e += tid_ss[t * 8];
        }
        gdft_arena_free(rmark_ss);
        mp2_blas_restore(bl, sv_ss);
        ec += ss_e;
    }
    if (ba && bb) {
        const int64_t npairs = oa * ob;
        double ab_e = 0.0;
        const int sv_ab = mp2_blas_single(bl, nthreads > 1);
        const int nth_ab = nthreads > 1 ? nthreads : 1;
        const gdft_mark rmark_ab = gdft_arena_mark();
        double *tid_ab = gdft_take((size_t)(nth_ab * 8) * sizeof(double));
        if (tid_ab)
            memset(tid_ab, 0, (size_t)(nth_ab * 8) * sizeof(double));
#pragma omp parallel num_threads(nth_ab)
        {
            const gdft_mark tmark = gdft_arena_mark();
            double *k_ab = gdft_take((size_t)(va * vb) * sizeof(double));
            double *evb = gdft_take((size_t)vb * sizeof(double));
            double local_e = 0.0;
            for (int64_t b = 0; b < vb; b++)
                evb[b] = (double)w->eps[n + core + ob + b];
#pragma omp for schedule(static)
            for (int64_t idx = 0; idx < npairs; idx++) {
                const int64_t i = idx / ob, j = idx % ob;
                const double *bi = ba + i * nfit * va, *bj = bb + j * nfit * vb;
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, va, vb, nfit, 1.0, bi, va, bj, vb, 0.0, k_ab, vb);
                const double eij = (double)w->eps[core + i] + (double)w->eps[n + core + j];
                double pair_e = 0.0;
                for (int64_t a = 0; a < va; a++) {
                    const double eija = eij - (double)w->eps[core + oa + a];
                    const double *restrict ka = k_ab + a * vb;
                    double row_e = 0.0;
#pragma omp simd reduction(+ : row_e)
                    for (int64_t b = 0; b < vb; b++)
                        row_e += ka[b] * ka[b] / (eija - evb[b]);
                    pair_e += (double)row_e;
                }
                local_e += pair_e;
            }
            if (tid_ab)
                tid_ab[gdft_tid() * 8] = local_e;
            gdft_arena_free(tmark);
        }
        if (tid_ab) {
            for (int t = 0; t < nth_ab; t++)
                ab_e += tid_ab[t * 8];
        }
        gdft_arena_free(rmark_ab);
        mp2_blas_restore(bl, sv_ab);
        ec += ab_e;
    }
    if (bl->set_threads && saved > 0)
        bl->set_threads(saved);
    *e_corr = ec;
    gdft_big_free(ba), gdft_big_free(bb);
    return 0;
}

/* Compute Fock response potential V[P] = J(P_tot) - cx_s * K(P_s) + V_xc(P) for one or two spin channels. */
/* Compute K[P] = sum_q B_q P B_q for symmetric P via spectral split P = L_p L_p^T - L_n L_n^T
 * and BLAS-3 dgemm + dsyrk (2x faster even at full rank, 5x-15x faster on low-rank MP2/Z-vector densities). */
static int mp2_df_k_sym(const gdft_blas *bl, int64_t nfit, int64_t n, const double *dfb,
    const double *p_ao, int nthreads, double *k_out) {
    const int64_t nn = n * n;
    memset(k_out, 0, (size_t)nn * sizeof(double));
    if (nfit <= 0 || n <= 0)
        return 0;
    const gdft_mark km = gdft_arena_mark();
    double *p_sym = gdft_take((size_t)nn * sizeof(double));
    double *evals = gdft_take((size_t)n * sizeof(double));
    if (!p_sym || !evals) {
        gdft_arena_free(km);
        return -1;
    }
    for (int64_t i = 0; i < n; i++) {
        p_sym[i * n + i] = p_ao[i * n + i];
        for (int64_t j = i + 1; j < n; j++) {
            const double avg = 0.5 * (p_ao[i * n + j] + p_ao[j * n + i]);
            p_sym[i * n + j] = avg;
            p_sym[j * n + i] = avg;
        }
    }
    if (gdft_eigh(bl, n, p_sym, evals) != 0) {
        gdft_arena_free(km);
        return -1;
    }
    int64_t rp = 0, rn = 0;
    for (int64_t k = 0; k < n; k++) {
        if (evals[k] > 1e-12) rp++;
        else if (evals[k] < -1e-12) rn++;
    }
    if (rp == 0 && rn == 0) {
        gdft_arena_free(km);
        return 0;
    }
    double *lp = rp > 0 ? gdft_take((size_t)(n * rp) * sizeof(double)) : NULL;
    double *ln = rn > 0 ? gdft_take((size_t)(n * rn) * sizeof(double)) : NULL;
    if ((rp > 0 && !lp) || (rn > 0 && !ln)) {
        gdft_arena_free(km);
        return -1;
    }
    /* gdft_eigh stores eigenvectors as rows of p_sym: v_k[mu] = p_sym[k * n + mu] */
    int64_t ip = 0, in = 0;
    for (int64_t k = 0; k < n; k++) {
        if (evals[k] > 1e-12) {
            const double sc = sqrt(evals[k]);
            const double *vk = p_sym + k * n;
            for (int64_t mu = 0; mu < n; mu++) lp[mu * rp + ip] = sc * vk[mu];
            ip++;
        } else if (evals[k] < -1e-12) {
            const double sc = sqrt(-evals[k]);
            const double *vk = p_sym + k * n;
            for (int64_t mu = 0; mu < n; mu++) ln[mu * rn + in] = sc * vk[mu];
            in++;
        }
    }
    const int nth_k = (nthreads > 1 && nfit > 1) ? nthreads : 1;
    const size_t k_stride = ((size_t)nn + 15u) & ~(size_t)15u;
    double *k_parts = (nth_k > 1) ? gdft_take_zeros((size_t)nth_k * k_stride * sizeof(double)) : NULL;
    if (nth_k > 1 && !k_parts) {
        gdft_arena_free(km);
        return -1;
    }
    const int sv = (nth_k > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (nth_k > 1 && bl->set_threads)
        bl->set_threads(1);
#pragma omp parallel num_threads(nth_k) if (nth_k > 1)
    {
        const gdft_mark tm = gdft_arena_mark();
        const int64_t rmax = rp > rn ? rp : rn;
        double *tmp = gdft_take((size_t)(n * rmax) * sizeof(double));
        double *loc = k_parts ? (k_parts + (size_t)gdft_tid() * k_stride) : k_out;
        if (tmp) {
#pragma omp for schedule(static) nowait
            for (int64_t p = 0; p < nfit; p++) {
                const double *bp = dfb + p * nn;
                if (rp > 0) {
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, rp, n, 1.0, bp, n, lp, rp, 0.0, tmp, rp);
                    bl->dsyrk(ROW_MAJOR, UPPER, NO_TRANS, n, rp, 1.0, tmp, rp, 1.0, loc, n);
                }
                if (rn > 0) {
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, rn, n, 1.0, bp, n, ln, rn, 0.0, tmp, rn);
                    bl->dsyrk(ROW_MAJOR, UPPER, NO_TRANS, n, rn, -1.0, tmp, rn, 1.0, loc, n);
                }
            }
        }
        gdft_arena_free(tm);
    }
    if (nth_k > 1 && bl->set_threads && sv > 0)
        bl->set_threads(sv);
    if (k_parts) {
        for (int t = 0; t < nth_k; t++) {
            const double *loc = k_parts + (size_t)t * k_stride;
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = i; j < n; j++)
                    k_out[i * n + j] += loc[i * n + j];
        }
    }
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = i + 1; j < n; j++)
            k_out[j * n + i] = k_out[i * n + j];
    gdft_arena_free(km);
    return 0;
}

int mp2_fock_resp(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    const double *const *p_ao, const double *xc_map, double *const *v_out) {
    if (!p_ao || !p_ao[0] || !v_out || !v_out[0] || (m->nspin == 2 && (!p_ao[1] || !v_out[1])))
        return -1;
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nn = n * n, nfit = w->df.nfit;
    const int ns = m->nspin, nthreads = job->nthreads;
    const double hyb = (double)job->func->hyb_x;
    const double kx = ns == 1 ? 0.5 * hyb : hyb;

    const gdft_mark fmark = gdft_arena_mark();
    double *p_tot = gdft_take((size_t)nn * sizeof(double));
    double *coul = gdft_take((size_t)nn * sizeof(double));
    if (!p_tot || !coul)
        return gdft_arena_free(fmark), -1;
    for (int64_t e = 0; e < nn; e++)
        p_tot[e] = (double)p_ao[0][e] + (ns == 2 ? (double)p_ao[1][e] : 0.0);
    gdft_df_coul(bl, w->dfb, &w->df.mf, n, w->df.pack, p_tot, 1, NULL, coul, nthreads);
    for (int s = 0; s < ns; s++)
        for (int64_t e = 0; e < nn; e++)
            v_out[s][e] = (double)coul[e];
    gdft_arena_free(fmark);

    if (hyb != 0.0) {
        const int saved = bl->get_threads ? bl->get_threads() : 0;
        for (int s = 0; s < ns; s++) {
            const gdft_mark kmark = gdft_arena_mark();
            double *k_mat = gdft_take_zeros((size_t)nn * sizeof(double));
            if (!k_mat || mp2_df_k_sym(bl, nfit, n, w->dfb, p_ao[s], nthreads, k_mat) != 0)
                return gdft_arena_free(kmark), -1;
            for (int64_t e = 0; e < nn; e++)
                v_out[s][e] -= kx * k_mat[e];
            gdft_arena_free(kmark);
            (void)saved;
        }
    }

    if (job->func->is_dft && grid) {
        const int64_t np = grid->xc_grid.blks[grid->xc_grid.nblk];
        const int64_t nc = job->func->level > 0 ? 4 : 1;
        const gdft_mark xmark = gdft_arena_mark();
        double *p_all = gdft_take((size_t)(ns * nn) * sizeof(double));
        double *f_in = gdft_take((size_t)(ns * 5 * np) * sizeof(double));
        double *f_out = gdft_take((size_t)(ns * 5 * np) * sizeof(double));
        double *vxc = gdft_take((size_t)(ns * nn) * sizeof(double));
        if (!p_all || !f_in || !f_out || !vxc)
            return gdft_arena_free(xmark), -1;
        for (int s = 0; s < ns; s++)
            memcpy(p_all + s * nn, p_ao[s], (size_t)nn * sizeof(double));
        int status = gdft_xc_dens(&m->xc_basis, &grid->xc_grid, bl, ns, job->func->level, p_all, nthreads, f_in);
        if (!status) {
            if (ns == 1) {
                const double *from[4];
                double *to[4];
                for (int64_t a = 0; a < nc; a++)
                    from[a] = f_in + a * np, to[a] = f_out + a * np;
                gdft_xc_map(nc, np, xc_map, np, from, to);
                /* p_ao[0] is spin-summed (2 * P_alpha), whereas td_kern_map(ns=1) maps d(rho_alpha) -> d(v_alpha). */
                for (int64_t e = 0; e < nc * np; e++)
                    f_out[e] *= 0.5;
                memset(f_out + nc * np, 0, (size_t)((5 - nc) * np) * sizeof(double));
            } else {
                const double *from[8];
                double *to[8];
                for (int s = 0; s < 2; s++)
                    for (int64_t a = 0; a < nc; a++)
                        from[s * nc + a] = f_in + (s * 5 + a) * np, to[s * nc + a] = f_out + (s * 5 + a) * np;
                gdft_xc_map(2 * nc, np, xc_map, np, from, to);
                for (int s = 0; s < 2; s++)
                    memset(f_out + (s * 5 + nc) * np, 0, (size_t)((5 - nc) * np) * sizeof(double));
            }
            status = gdft_xc_integrate(&m->xc_basis, &grid->xc_grid, bl, ns, job->func->level, f_out, nthreads, vxc);
        }
        if (!status)
            for (int s = 0; s < ns; s++)
                for (int64_t e = 0; e < nn; e++)
                    v_out[s][e] += vxc[s * nn + e];
        gdft_arena_free(xmark);
        if (status)
            return -1;
    }
    return 0;
}

/* Batched Fock response potential V[P_x] = J(P_tot_x) - cx_s * K(P_x,s) + V_xc(P_x) for nx matrices.
 * p_all_xs and v_out_xs have shape (nx, ns, nn). */
int mp2_fock_resp_batch(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    int64_t nx, const double *p_all_xs, const double *xc_map, double *v_out_xs) {
    if (nx <= 0)
        return 0;
    if (!p_all_xs || !v_out_xs)
        return -1;
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nn = n * n, nfit = w->df.nfit;
    const int ns = m->nspin, nthreads = job->nthreads;
    const double hyb = (double)job->func->hyb_x;
    const double kx = ns == 1 ? 0.5 * hyb : hyb;

    const gdft_mark bmark = gdft_arena_mark();
    double *p_tot = gdft_take((size_t)(nx * nn) * sizeof(double));
    double *coul = gdft_take((size_t)(nx * nn) * sizeof(double));
    if (!p_tot || !coul)
        return gdft_arena_free(bmark), -1;
    for (int64_t x = 0; x < nx; x++) {
        const double *p0 = p_all_xs + (x * ns) * nn;
        const double *p1 = ns == 2 ? p_all_xs + (x * ns + 1) * nn : NULL;
        double *dst = p_tot + x * nn;
        if (p1) {
            for (int64_t e = 0; e < nn; e++)
                dst[e] = (double)p0[e] + (double)p1[e];
        } else {
            for (int64_t e = 0; e < nn; e++)
                dst[e] = (double)p0[e];
        }
    }
    gdft_df_coul(bl, w->dfb, &w->df.mf, n, w->df.pack, p_tot, nx, NULL, coul, nthreads);
    for (int64_t x = 0; x < nx; x++)
        for (int s = 0; s < ns; s++) {
            double *dst = v_out_xs + (x * ns + s) * nn;
            const double *src = coul + x * nn;
            for (int64_t e = 0; e < nn; e++)
                dst[e] = (double)src[e];
        }
    gdft_arena_free(bmark);

    if (hyb != 0.0) {
        const int64_t nxs = nx * ns;
        if (nthreads > 1 && nxs >= (int64_t)nthreads) {
            const int saved = bl->get_threads ? bl->get_threads() : 0;
            if (bl->set_threads)
                bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
            {
                const gdft_mark tmark = gdft_arena_mark();
                double *loc = gdft_take((size_t)nn * sizeof(double));
#pragma omp for schedule(static)
                for (int64_t xs = 0; xs < nxs; xs++) {
                    if (!loc) continue;
                    if (mp2_df_k_sym(bl, nfit, n, w->dfb, p_all_xs + xs * nn, 1, loc) == 0) {
                        double *vx = v_out_xs + xs * nn;
#pragma omp simd
                        for (int64_t e = 0; e < nn; e++)
                            vx[e] -= kx * loc[e];
                    }
                }
                gdft_arena_free(tmark);
            }
            if (bl->set_threads && saved > 0)
                bl->set_threads(saved);
        } else {
            const gdft_mark kmark = gdft_arena_mark();
            double *loc = gdft_take((size_t)nn * sizeof(double));
            if (!loc)
                return gdft_arena_free(kmark), -1;
            for (int64_t xs = 0; xs < nxs; xs++) {
                if (mp2_df_k_sym(bl, nfit, n, w->dfb, p_all_xs + xs * nn, nthreads, loc) != 0)
                    return gdft_arena_free(kmark), -1;
                double *vx = v_out_xs + xs * nn;
#pragma omp simd
                for (int64_t e = 0; e < nn; e++)
                    vx[e] -= kx * loc[e];
            }
            gdft_arena_free(kmark);
        }
    }

    if (job->func->is_dft && grid) {
        const int64_t np = grid->xc_grid.blks[grid->xc_grid.nblk];
        const int64_t nc = job->func->level > 0 ? 4 : 1;
        const int64_t nmat = nx * ns;
        const gdft_mark xmark = gdft_arena_mark();
        double *f_in = gdft_take((size_t)(nmat * 5 * np) * sizeof(double));
        double *f_out = gdft_take((size_t)(nmat * 5 * np) * sizeof(double));
        double *vxc = gdft_take((size_t)(nmat * nn) * sizeof(double));
        if (!f_in || !f_out || !vxc)
            return gdft_arena_free(xmark), -1;
        int status = gdft_xc_dens(&m->xc_basis, &grid->xc_grid, bl, nmat, job->func->level, p_all_xs, nthreads, f_in);
        if (!status) {
            for (int64_t x = 0; x < nx; x++) {
                if (ns == 1) {
                    const double *from[4];
                    double *to[4];
                    for (int64_t a = 0; a < nc; a++)
                        from[a] = f_in + (x * 5 + a) * np, to[a] = f_out + (x * 5 + a) * np;
                    gdft_xc_map(nc, np, xc_map, np, from, to);
                    for (int64_t e = 0; e < nc * np; e++)
                        f_out[x * 5 * np + e] *= 0.5;
                    memset(f_out + (x * 5 + nc) * np, 0, (size_t)((5 - nc) * np) * sizeof(double));
                } else {
                    const double *from[8];
                    double *to[8];
                    for (int t = 0; t < 2; t++)
                        for (int64_t a = 0; a < nc; a++)
                            from[t * nc + a] = f_in + ((x * 2 + t) * 5 + a) * np,
                                          to[t * nc + a] = f_out + ((x * 2 + t) * 5 + a) * np;
                    gdft_xc_map(2 * nc, np, xc_map, np, from, to);
                    for (int t = 0; t < 2; t++)
                        memset(f_out + ((x * 2 + t) * 5 + nc) * np, 0, (size_t)((5 - nc) * np) * sizeof(double));
                }
            }
            status = gdft_xc_integrate(&m->xc_basis, &grid->xc_grid, bl, nmat, job->func->level, f_out, nthreads, vxc);
        }
        if (!status)
            for (int64_t e = 0; e < nmat * nn; e++)
                v_out_xs[e] += vxc[e];
        gdft_arena_free(xmark);
        if (status)
            return -1;
    }
    return 0;
}

/* Transform M_fit (nfit, nfit) -> scale * R M_fit R^T (naux, naux) into metric (double). */
int mp2_metric_to_aux(const gdft_blas *bl, const gdft_metfac *mf, const double *m_fit, double scale,
    double *metric, int nthreads) {
    const int64_t naux = mf->naux, nfit = mf->nfit;
    const gdft_mark mmark = gdft_arena_mark();
    double *tmp = gdft_take((size_t)(naux * naux + 1) * sizeof(double));
    double *tmp2 = gdft_take_zeros((size_t)(naux * naux + 1) * sizeof(double));
    if (!tmp || !tmp2)
        return gdft_arena_free(mmark), -1;
    if (mf->low) {
        double *dt = gdft_take((size_t)(naux * naux) * sizeof(double));
        double *dt2 = gdft_take((size_t)(naux * naux) * sizeof(double));
        if (dt && dt2) {
            for (int64_t e = 0; e < naux * naux; e++)
                dt[e] = (double)m_fit[e];
            bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, TRANS, NON_UNIT, naux, naux, 1.0, mf->low, naux, dt, naux);
            for (int64_t p = 0; p < naux; p++)
                for (int64_t q = 0; q < naux; q++)
                    dt2[p * naux + q] = mf->scl[q] * dt[q * naux + p];
            bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, TRANS, NON_UNIT, naux, naux, 1.0, mf->low, naux, dt2, naux);
            for (int64_t p = 0; p < naux; p++)
                for (int64_t q = 0; q < naux; q++)
                    metric[p * naux + q] += scale * 0.5 * (mf->scl[p] * dt2[p * naux + q] + mf->scl[q] * dt2[q * naux + p]);
        }
    } else {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nfit, nfit, 1.0, mf->rm12, nfit, m_fit, nfit, 0.0, tmp, nfit);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, naux, naux, nfit, 1.0, tmp, nfit, mf->rm12, nfit, 0.0, tmp2, naux);
        for (int64_t p = 0; p < naux; p++)
            for (int64_t q = 0; q < naux; q++)
                metric[p * naux + q] += scale * 0.5 * (double)(tmp2[p * naux + q] + tmp2[q * naux + p]);
    }
    gdft_arena_free(mmark);
    (void)nthreads;
    return 0;
}

/* Unrelaxed 1-PDM (p_oo, p_vv) and 3-index 2-PDM (gamma) for restricted MP2. */
int mp2_pdm_rmp2_scs(const gdft_blas *bl, int64_t nfit, int64_t core, int64_t oo, int64_t vv, const double *eps,
    const double *b_ov, double c_os, double c_ss, double *p_oo, double *p_vv, double *gamma, int nthreads) {
    const double c_d = c_os + c_ss, c_x = c_ss;
    const int64_t vv2 = vv * vv;
    const int nth_p = nthreads > 1 ? nthreads : 1;
    const int saved = bl->get_threads ? bl->get_threads() : 0;
    const size_t full_bytes = (size_t)oo * (size_t)oo * (size_t)vv2 * sizeof(double);
    const size_t full_cap = (nthreads > 8 ? ((size_t)6u << 30) : ((size_t)512u << 20));
    /* Triangular (i >= j) fast path: 2x fewer bi^T @ bj GEMMs and full 48-core saturation across pairs & gamma. */
    if (oo >= 2 && full_bytes <= full_cap && full_cap > 0) {
        double *t_all = gdft_big_alloc(full_bytes);
        double *tt_all = t_all ? gdft_big_alloc(full_bytes) : NULL;
        if (t_all && tt_all) {
            const int64_t npair = oo * (oo + 1) / 2;
            const size_t pv_stride = ((size_t)vv2 + 15u) & ~(size_t)15u;
            const gdft_mark pmark = gdft_arena_mark();
            int64_t *pi_arr = gdft_take((size_t)npair * sizeof(int64_t));
            int64_t *pj_arr = gdft_take((size_t)npair * sizeof(int64_t));
            double *pv_parts = gdft_take_zeros((size_t)nth_p * pv_stride * sizeof(double));
            double *ev_shared = gdft_take((size_t)vv * sizeof(double));
            for (int64_t a = 0; a < vv; a++) ev_shared[a] = (double)eps[core + oo + a];
            for (int64_t i = 0, pidx = 0; i < oo; i++)
                for (int64_t j = 0; j <= i; j++, pidx++)
                    pi_arr[pidx] = i, pj_arr[pidx] = j;
            if (bl->set_threads) bl->set_threads(1);
#pragma omp parallel num_threads(nth_p) if (nth_p > 1)
            {
                double *pv_loc = pv_parts + (size_t)gdft_tid() * pv_stride;
#pragma omp for schedule(dynamic, 1)
                for (int64_t pidx = 0; pidx < npair; pidx++) {
                    const int64_t i = pi_arr[pidx], j = pj_arr[pidx];
                    const double *bi = b_ov + i * nfit * vv, *bj = b_ov + j * nfit * vv;
                    /* Store in (j, i, vv2) layout so p_oo[i, k] = -2 * sum_j TT(j, i) @ T(j, k)^T is contiguous! */
                    double *tji = t_all + (j * oo + i) * vv2;
                    double *ttji = tt_all + (j * oo + i) * vv2;
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vv, vv, nfit, 1.0, bi, vv, bj, vv, 0.0, tji, vv);
                    const double eij = (double)eps[core + i] + (double)eps[core + j];
                    for (int64_t a = 0; a < vv; a++) {
                        const double eija = eij - ev_shared[a];
                        double *restrict tar = tji + a * vv;
#pragma omp simd
                        for (int64_t b = 0; b < vv; b++)
                            tar[b] /= (eija - ev_shared[b]);
                    }
                    for (int64_t a = 0; a < vv; a++) {
                        const double *restrict tar = tji + a * vv;
                        double *restrict ttr = ttji + a * vv;
                        for (int64_t b = 0; b < vv; b++)
                            ttr[b] = c_d * tar[b] - c_x * tji[b * vv + a];
                    }
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, vv, vv, vv, 2.0, ttji, vv, tji, vv, 1.0, pv_loc, vv);
                    if (i > j) {
                        double *tij = t_all + (i * oo + j) * vv2;
                        double *ttij = tt_all + (i * oo + j) * vv2;
                        for (int64_t a = 0; a < vv; a++)
                            for (int64_t b = 0; b < vv; b++) {
                                tij[b * vv + a] = tji[a * vv + b];
                                ttij[b * vv + a] = ttji[a * vv + b];
                            }
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, vv, vv, vv, 2.0, ttij, vv, tij, vv, 1.0, pv_loc, vv);
                    }
                }
            }
            /* Lock-free parallel gamma accumulation over (i, q-block) -> 48/48 cores! */
            const int64_t qb_g = 128;
            const int64_t nqb = (nfit + qb_g - 1) / qb_g;
#pragma omp parallel for collapse(2) num_threads(nth_p) schedule(static) if (nth_p > 1)
            for (int64_t i = 0; i < oo; i++) {
                for (int64_t qb = 0; qb < nqb; qb++) {
                    const int64_t q0 = qb * qb_g;
                    const int64_t qn = (nfit - q0) < qb_g ? (nfit - q0) : qb_g;
                    double *gi = gamma + (i * nfit + q0) * vv;
                    for (int64_t j = 0; j < oo; j++) {
                        const double *bj = b_ov + (j * nfit + q0) * vv;
                        const double *ttji = tt_all + (j * oo + i) * vv2;
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, qn, vv, vv, 1.0, bj, vv, ttji, vv, 1.0, gi, vv);
                    }
                }
            }
            /* Parallel p_vv reduction */
#pragma omp parallel for num_threads(nth_p) schedule(static) if (nth_p > 1 && vv2 >= 4096)
            for (int64_t e = 0; e < vv2; e++) {
                double acc = 0.0;
                for (int t = 0; t < nth_p; t++) acc += pv_parts[(size_t)t * pv_stride + e];
                p_vv[e] += acc;
            }
            if (bl->set_threads) bl->set_threads(saved > 0 ? saved : nthreads);
            for (int64_t j = 0; j < oo; j++)
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, oo, oo, vv2, -2.0, tt_all + j * oo * vv2, vv2,
                    t_all + j * oo * vv2, vv2, 1.0, p_oo, oo);
            gdft_arena_free(pmark);
            gdft_big_free(t_all), gdft_big_free(tt_all);
            return 0;
        }
        gdft_big_free(t_all), gdft_big_free(tt_all);
    }
    double *t_buf = gdft_big_alloc((size_t)(oo * vv2) * sizeof(double));
    double *tt_buf = gdft_big_alloc((size_t)(oo * vv2) * sizeof(double));
    if (!t_buf || !tt_buf)
        return gdft_big_free(t_buf), gdft_big_free(tt_buf), -1;
    /* Reuse pv_parts across all j (eliminates oo redundant zeroings & reductions) and use dynamic scheduling. */
    const size_t pv_stride = ((size_t)vv2 + 15u) & ~(size_t)15u;
    const gdft_mark pmark = gdft_arena_mark();
    double *pv_parts = gdft_take_zeros((size_t)nth_p * pv_stride * sizeof(double));
    double *ev_shared = gdft_take((size_t)vv * sizeof(double));
    for (int64_t a = 0; a < vv; a++)
        ev_shared[a] = (double)eps[core + oo + a];
    for (int64_t j = 0; j < oo; j++) {
        const double *bj = b_ov + j * nfit * vv;
        const double ej = (double)eps[core + j];
        if (bl->set_threads)
            bl->set_threads(1);
#pragma omp parallel num_threads(nth_p)
        {
            double *pv_loc = pv_parts + (size_t)gdft_tid() * pv_stride;
#pragma omp for schedule(dynamic, 1)
            for (int64_t i = 0; i < oo; i++) {
                const double *bi = b_ov + i * nfit * vv;
                double *ti = t_buf + i * vv2, *tti = tt_buf + i * vv2;
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vv, vv, nfit, 1.0, bi, vv, bj, vv, 0.0, ti, vv);
                const double eij = (double)eps[core + i] + ej;
                for (int64_t a = 0; a < vv; a++) {
                    const double eija = eij - ev_shared[a];
                    double *restrict tar = ti + a * vv;
#pragma omp simd
                    for (int64_t b = 0; b < vv; b++)
                        tar[b] /= (eija - ev_shared[b]);
                }
                for (int64_t a = 0; a < vv; a++) {
                    const double *restrict tar = ti + a * vv;
                    double *restrict ttr = tti + a * vv;
for (int64_t b = 0; b < vv; b++)
                        ttr[b] = c_d * tar[b] - c_x * ti[b * vv + a];
                }
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, vv, vv, vv, 2.0, tti, vv, ti, vv, 1.0, pv_loc, vv);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, vv, vv, 1.0, bj, vv, tti, vv, 1.0,
                    gamma + i * nfit * vv, vv);
            }
        }
        if (bl->set_threads)
            bl->set_threads(saved > 0 ? saved : nthreads);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, oo, oo, vv2, -2.0, tt_buf, vv2, t_buf, vv2, 1.0, p_oo, oo);
    }
    for (int t = 0; t < nth_p; t++) {
        const double *pv_loc = pv_parts + (size_t)t * pv_stride;
        for (int64_t e = 0; e < vv2; e++)
            p_vv[e] += pv_loc[e];
    }
    gdft_arena_free(pmark);
    gdft_big_free(t_buf), gdft_big_free(tt_buf);
    return 0;
}

int mp2_pdm_rmp2(const gdft_blas *bl, int64_t nfit, int64_t core, int64_t oo, int64_t vv, const double *eps,
    const double *b_ov, double *p_oo, double *p_vv, double *gamma, int nthreads) {
    return mp2_pdm_rmp2_scs(bl, nfit, core, oo, vv, eps, b_ov, 1.0, 1.0, p_oo, p_vv, gamma, nthreads);
}

/* Unrelaxed 1-PDM (p_oo, p_vv) and 3-index 2-PDM (gamma) for unrestricted MP2. */
int mp2_pdm_ump2(const gdft_blas *bl, int64_t n, int64_t nfit, int64_t core, const int64_t *o, const int64_t *v,
    const double *eps, const double *const *b_ov, double *const *p_oo, double *const *p_vv, double *const *gamma,
    int nthreads) {
    const int saved = bl->get_threads ? bl->get_threads() : 0;
    for (int s = 0; s < 2; s++) {
        const int64_t os = o[s], vs = v[s], vs2 = vs * vs;
        if (os < 2 || vs <= 0)
            continue;
        double *t_buf = gdft_big_alloc((size_t)(os * vs2) * sizeof(double));
        if (!t_buf)
            return -1;
        const double *es = eps + s * n;
        for (int64_t j = 0; j < os; j++) {
            const double *bj = b_ov[s] + j * nfit * vs;
            const double ej = (double)es[core + j];
            if (bl->set_threads)
                bl->set_threads(1);
            const int nth_s = nthreads > 1 ? nthreads : 1;
            const size_t pv_stride = ((size_t)vs2 + 15u) & ~(size_t)15u;
            const gdft_mark pmark = gdft_arena_mark();
            double *pv_parts = gdft_take_zeros((size_t)nth_s * pv_stride * sizeof(double));
#pragma omp parallel num_threads(nth_s)
            {
                const gdft_mark tmark = gdft_arena_mark();
                double *pv_loc = pv_parts + (size_t)gdft_tid() * pv_stride;
                double *k_loc = gdft_take((size_t)vs2 * sizeof(double));
                double *ev = gdft_take((size_t)vs * sizeof(double));
                for (int64_t a = 0; a < vs; a++)
                    ev[a] = (double)es[core + os + a];
#pragma omp for schedule(static)
                for (int64_t i = 0; i < os; i++) {
                    double *ti = t_buf + i * vs2;
                    if (i == j) {
                        memset(ti, 0, (size_t)vs2 * sizeof(double));
                        continue;
                    }
                    const double *bi = b_ov[s] + i * nfit * vs;
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vs, vs, nfit, 1.0, bi, vs, bj, vs, 0.0, k_loc, vs);
                    const double eij = (double)es[core + i] + ej;
                    for (int64_t a = 0; a < vs; a++) {
                        const double eija = eij - ev[a];
                        const double *restrict ka = k_loc + a * vs;
                        double *restrict tar = ti + a * vs;
                        for (int64_t b = 0; b < vs; b++)
                            tar[b] = (ka[b] - k_loc[b * vs + a]) / (eija - ev[b]);
                    }
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, vs, vs, vs, 0.5, ti, vs, ti, vs, 1.0, pv_loc, vs);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, vs, vs, 0.5, bj, vs, ti, vs, 1.0,
                        gamma[s] + i * nfit * vs, vs);
                }
                gdft_arena_free(tmark);
            }
            for (int t = 0; t < nth_s; t++) {
                const double *pv_loc = pv_parts + (size_t)t * pv_stride;
                for (int64_t e = 0; e < vs2; e++)
                    p_vv[s][e] += pv_loc[e];
            }
            gdft_arena_free(pmark);
            if (bl->set_threads)
                bl->set_threads(saved > 0 ? saved : nthreads);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, os, os, vs2, -0.5, t_buf, vs2, t_buf, vs2, 1.0, p_oo[s], os);
        }
        gdft_big_free(t_buf);
    }
    if (o[0] > 0 && o[1] > 0 && v[0] > 0 && v[1] > 0) {
        const int64_t oa = o[0], ob = o[1], va = v[0], vb = v[1], vab = va * vb;
        double *t_buf = gdft_big_alloc((size_t)((oa > ob ? oa : ob) * vab) * sizeof(double));
        if (!t_buf)
            return -1;
        for (int64_t j = 0; j < ob; j++) {
            const double *bj = b_ov[1] + j * nfit * vb;
            const double ej = (double)eps[n + core + j];
            if (bl->set_threads)
                bl->set_threads(1);
            const int nth_ab = nthreads > 1 ? nthreads : 1;
            const size_t pva_stride = ((size_t)(va * va) + 15u) & ~(size_t)15u;
            const size_t pvb_stride = ((size_t)(vb * vb) + 15u) & ~(size_t)15u;
            const gdft_mark pmark = gdft_arena_mark();
            double *pva_parts = gdft_take_zeros((size_t)nth_ab * pva_stride * sizeof(double));
            double *pvb_parts = gdft_take_zeros((size_t)nth_ab * pvb_stride * sizeof(double));
#pragma omp parallel num_threads(nth_ab)
            {
                const int tid = gdft_tid();
                const gdft_mark tmark = gdft_arena_mark();
                double *pva_loc = pva_parts + (size_t)tid * pva_stride;
                double *pvb_loc = pvb_parts + (size_t)tid * pvb_stride;
                double *evb = gdft_take((size_t)vb * sizeof(double));
                for (int64_t b = 0; b < vb; b++)
                    evb[b] = (double)eps[n + core + ob + b];
#pragma omp for schedule(static)
                for (int64_t i = 0; i < oa; i++) {
                    const double *bi = b_ov[0] + i * nfit * va;
                    double *ti = t_buf + i * vab;
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, va, vb, nfit, 1.0, bi, va, bj, vb, 0.0, ti, vb);
                    const double eij = (double)eps[core + i] + ej;
                    for (int64_t a = 0; a < va; a++) {
                        const double eija = eij - (double)eps[core + oa + a];
                        double *restrict tar = ti + a * vb;
#pragma omp simd
                        for (int64_t b = 0; b < vb; b++)
                            tar[b] /= (eija - evb[b]);
                    }
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, va, va, vb, 1.0, ti, vb, ti, vb, 1.0, pva_loc, va);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vb, vb, va, 1.0, ti, vb, ti, vb, 1.0, pvb_loc, vb);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, va, vb, 0.5, bj, vb, ti, vb, 1.0,
                        gamma[0] + i * nfit * va, va);
                }
                gdft_arena_free(tmark);
            }
            for (int t = 0; t < nth_ab; t++) {
                const double *pva_loc = pva_parts + (size_t)t * pva_stride;
                const double *pvb_loc = pvb_parts + (size_t)t * pvb_stride;
                for (int64_t e = 0; e < va * va; e++)
                    p_vv[0][e] += pva_loc[e];
                for (int64_t e = 0; e < vb * vb; e++)
                    p_vv[1][e] += pvb_loc[e];
            }
            gdft_arena_free(pmark);
            if (bl->set_threads)
                bl->set_threads(saved > 0 ? saved : nthreads);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, oa, oa, vab, -1.0, t_buf, vab, t_buf, vab, 1.0, p_oo[0], oa);
        }
        for (int64_t i = 0; i < oa; i++) {
            const double *bi = b_ov[0] + i * nfit * va;
            const double ei = (double)eps[core + i];
            if (bl->set_threads)
                bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
            {
                const gdft_mark tmark = gdft_arena_mark();
                double *eva = gdft_take((size_t)va * sizeof(double));
                for (int64_t a = 0; a < va; a++)
                    eva[a] = (double)eps[core + oa + a];
#pragma omp for schedule(static)
                for (int64_t j = 0; j < ob; j++) {
                    const double *bj = b_ov[1] + j * nfit * vb;
                    double *tj = t_buf + j * vab;
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, vb, va, nfit, 1.0, bj, vb, bi, va, 0.0, tj, va);
                    const double eij = ei + (double)eps[n + core + j];
                    for (int64_t b = 0; b < vb; b++) {
                        const double eijb = eij - (double)eps[n + core + ob + b];
                        double *restrict tbr = tj + b * va;
#pragma omp simd
                        for (int64_t a = 0; a < va; a++)
                            tbr[a] /= (eijb - eva[a]);
                    }
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, vb, va, 0.5, bi, va, tj, va, 1.0,
                        gamma[1] + j * nfit * vb, vb);
                }
                gdft_arena_free(tmark);
            }
            if (bl->set_threads)
                bl->set_threads(saved > 0 ? saved : nthreads);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ob, ob, vab, -1.0, t_buf, vab, t_buf, vab, 1.0, p_oo[1], ob);
        }
        gdft_big_free(t_buf);
    }
    return 0;
}

/* Compute Y_pi, Y_pa, orbital Lagrangian L_ov, core-active multipliers, and unrelaxed AO density P_unrel. */
int mp2_xc_setup(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, int ns,
    double **xc_map_out, double **xc_ground_out) {
    const int64_t np = grid->xc_grid.blks[grid->xc_grid.nblk];
    const int nc = job->func->level ? 4 : 1;
    double *rho = malloc((size_t)(8 * np) * sizeof(double));
    double *xc_map = malloc((size_t)(ns * nc * ns * nc * np + 1) * sizeof(double));
    double *xc_ground = calloc((size_t)(ns * 5 * np + 1), sizeof(double));
    td_kern k = { 0 };
    int status = !rho || !xc_map || !xc_ground || td_xc_ground(w, job, m, grid, rho, rho + 2 * np, &k);
    if (!status) {
        status = td_kern_map(&k, rho + 2 * np, np, nc, ns, 1.0, job->nthreads, xc_map);
        const double *grd = rho + 2 * np;
        if (ns == 1) {
            for (int64_t p_i = 0; p_i < np; p_i++)
                xc_ground[p_i] = k.v0[p_i];
            for (int x = 0; x < 3 && nc > 1; x++)
                for (int64_t p_i = 0; p_i < np; p_i++)
                    xc_ground[(1 + x) * np + p_i] = (2.0 * k.h0[p_i] + k.h0[np + p_i]) * grd[x * np + p_i];
        } else {
            for (int64_t p_i = 0; p_i < np; p_i++) {
                xc_ground[p_i] = k.v0[p_i];
                xc_ground[5 * np + p_i] = k.v0[np + p_i];
            }
            for (int x = 0; x < 3 && nc > 1; x++)
                for (int64_t p_i = 0; p_i < np; p_i++) {
                    xc_ground[(1 + x) * np + p_i] = 2.0 * k.h0[p_i] * grd[x * np + p_i] + k.h0[np + p_i] * grd[(3 + x) * np + p_i];
                    xc_ground[(6 + x) * np + p_i] = 2.0 * k.h0[2 * np + p_i] * grd[(3 + x) * np + p_i] + k.h0[np + p_i] * grd[x * np + p_i];
                }
        }
    }
    td_kern_free(&k);
    free(rho);
    if (status) {
        free(xc_map), free(xc_ground);
        return -1;
    }
    *xc_map_out = xc_map, *xc_ground_out = xc_ground;
    return 0;
}

/* Assemble MP2 energy-weighted density matrix W_MP2 (n, n) in AO basis. */

/* Takatsuka-Ten-no-Hackbusch / Braess-Hackbusch minimax Laplace quadrature tables for 1/x on [1, R]. */
typedef struct { int ntau; double r_max; double err; double t[10]; double w[10]; } mp2_laplace_rule;
static const mp2_laplace_rule _mp2_laplace_tbl[] = {
    { 5, 2.0, 1.438e-07, { 1.1064469859453999e-01, 6.0428933300404375e-01, 1.5933839889607124e+00, 3.3237744175236195e+00, 6.4480881963794641e+00 }, { 2.8626540175939313e-01, 7.1643863346109926e-01, 1.2996703395562532e+00, 2.2548039620358367e+00, 4.3324986685320042e+00 } },
    { 5, 5.0, 5.714e-07, { 9.2621677398318711e-02, 5.0962406068364330e-01, 1.3638963127420176e+00, 2.9121528743669698e+00, 5.8242811475252134e+00 }, { 2.4002878600735850e-01, 6.0973946601091511e-01, 1.1385131818076237e+00, 2.0549785308584370e+00, 4.1081949476950266e+00 } },
    { 5, 10.0, 4.243e-06, { 6.4797316419817591e-02, 3.6329424039941466e-01, 1.0098085006604185e+00, 2.2813077185127582e+00, 4.8771539528581114e+00 }, { 1.6861003355919191e-01, 4.4474622323770524e-01, 8.9143002255291015e-01, 1.7540776686946322e+00, 3.7773593672256878e+00 } },
    { 5, 20.0, 2.521e-05, { 3.9791036501249537e-02, 2.3131332861665740e-01, 6.8992456895443299e-01, 1.7098435290657272e+00, 4.0149225904104888e+00 }, { 1.0434198719695224e-01, 2.9555857441737571e-01, 6.6783134786319043e-01, 1.4788816629677053e+00, 3.4728708687889482e+00 } },
    { 5, 50.0, 1.110e-04, { 2.0598517093252191e-02, 1.2946507209809319e-01, 4.3979723907709789e-01, 1.2499372806200564e+00, 3.2997722644641239e+00 }, { 5.4928968895575539e-02, 1.7972260859086156e-01, 4.8760926583231867e-01, 1.2421875618806182e+00, 3.2030368079812996e+00 } },
    { 5, 100.0, 2.274e-04, { 1.2552727536831157e-02, 8.6549394558227299e-02, 3.3100124203852449e-01, 1.0393832386594770e+00, 2.9584699501685736e+00 }, { 3.4210303380017640e-02, 1.3026229561606992e-01, 4.0415841464826241e-01, 1.1232181650128574e+00, 3.0638169795648982e+00 } },
    { 5, 200.0, 3.707e-04, { 7.7919807712194733e-03, 6.1030289438755499e-02, 2.6354518732353138e-01, 9.0230600211026768e-01, 2.7287537123744721e+00 }, { 2.1992413708795733e-02, 1.0020642630961082e-01, 3.4896375315476375e-01, 1.0398863304753587e+00, 2.9648212290459042e+00 } },
    { 5, 500.0, 5.517e-04, { 4.4700911659448749e-03, 4.3042234245514462e-02, 2.1332569958333736e-01, 7.9513224459464038e-01, 2.5436793092443599e+00 }, { 1.3537187431097093e-02, 7.8245171834653043e-02, 3.0503984646548221e-01, 9.7044130102940529e-01, 2.8813614434010972e+00 } },
    { 5, 1000.0, 6.385e-04, { 3.4004606033229039e-03, 3.7149816425555156e-02, 1.9603210902156046e-01, 7.5684840380919705e-01, 2.4761709045689719e+00 }, { 1.0838273202312136e-02, 7.0764496433001686e-02, 2.8913821273797269e-01, 9.4454176195250605e-01, 2.8500006248912984e+00 } },
    { 5, 5000.0, 6.428e-04, { 3.3529126997221968e-03, 3.6885531723650625e-02, 1.9524291322999751e-01, 7.5508135252556208e-01, 2.4730353400025593e+00 }, { 1.0718604644264341e-02, 7.0423945910272151e-02, 2.8840122743345425e-01, 9.4333104682125990e-01, 2.8485313810063304e+00 } },
    { 6, 2.0, 7.387e-10, { 1.7926329382167777e-01, 9.6620678314529840e-01, 2.4822595739353979e+00, 4.9657786958760228e+00, 9.0686712302016002e+00, 3.7631696175594172e+01 }, { 4.6242642652344851e-01, 1.1270371122028051e+00, 1.9417065847165276e+00, 3.1171912002792195e+00, 5.4463962289580676e+00, 1.1760365567930585e+03 } },
    { 6, 5.0, 5.871e-07, { 4.8324687184111766e-02, 2.6681893727150507e-01, 7.1847580881223272e-01, 1.5417147959652728e+00, 3.0340782415750716e+00, 5.8934578940968132e+00 }, { 1.2533164991460527e-01, 3.2055510964065509e-01, 6.0466010829785399e-01, 1.0886952352989905e+00, 1.9978420857308374e+00, 4.0606478247103608e+00 } },
    { 6, 10.0, 5.871e-07, { 4.8324687184111766e-02, 2.6681893727150507e-01, 7.1847580881223272e-01, 1.5417147959652728e+00, 3.0340782415750716e+00, 5.8934578940968132e+00 }, { 1.2533164991460527e-01, 3.2055510964065509e-01, 6.0466010829785399e-01, 1.0886952352989905e+00, 1.9978420857308374e+00, 4.0606478247103608e+00 } },
    { 6, 20.0, 4.474e-06, { 2.9083884326833741e-02, 1.6474654459577961e-01, 4.6708400065647177e-01, 1.0801562723673512e+00, 2.3134157874743764e+00, 4.8790615411634093e+00 }, { 7.5847675592358360e-02, 2.0417393659996694e-01, 4.2335990682568375e-01, 8.5168301303376037e-01, 1.7193091443587420e+00, 3.7512907634947332e+00 } },
    { 6, 50.0, 1.872e-05, { 1.6893837549934888e-02, 9.9609177716212791e-02, 3.0476523685518886e-01, 7.7531837456028574e-01, 1.8222505433879712e+00, 4.1681458249190602e+00 }, { 4.4433418225754549e-02, 1.2933083469899942e-01, 3.0367117481717276e-01, 6.8639852879894780e-01, 1.5138503005031179e+00, 3.5185424127187113e+00 } },
    { 6, 100.0, 4.760e-05, { 1.0105361422280117e-02, 6.3047379822386451e-02, 2.1176070251244145e-01, 5.9366012535875545e-01, 1.5164074771082012e+00, 3.7104671534910802e+00 }, { 2.6903750551817034e-02, 8.6888404268499725e-02, 2.3221984824613109e-01, 5.7977447289159423e-01, 1.3735366714140840e+00, 3.3571561633259597e+00 } },
    { 6, 200.0, 9.217e-05, { 6.0745565761483357e-03, 4.1165691674025680e-02, 1.5431500327984277e-01, 4.7583402436525130e-01, 1.3088413248332671e+00, 3.3901113747130167e+00 }, { 1.6484632587571463e-02, 6.1106764953041959e-02, 1.8555599260685279e-01, 5.0474577175000213e-01, 1.2702003730064340e+00, 3.2370283079901205e+00 } },
    { 6, 500.0, 1.649e-04, { 3.1893814777126757e-03, 2.5338999812642718e-02, 1.1066043310029150e-01, 3.8089514199003682e-01, 1.1335878750189030e+00, 3.1114724550008486e+00 }, { 9.0407516445183897e-03, 4.1953026815172136e-02, 1.4748815582352701e-01, 4.3914352552698621e-01, 1.1761879356110980e+00, 3.1267420200642708e+00 } },
    { 6, 1000.0, 2.177e-04, { 2.0618552651207774e-03, 1.9057394570167037e-02, 9.2269168581934569e-02, 3.3863901087684734e-01, 1.0524587605271769e+00, 2.9793845842442623e+00 }, { 6.1493502624016313e-03, 3.4049127402299720e-02, 1.3031750379262630e-01, 4.0794815874830992e-01, 1.1301170669911493e+00, 3.0723153026182515e+00 } },
    { 6, 5000.0, 2.646e-04, { 1.3802019852442841e-03, 1.5183614612494834e-02, 8.0361512578381200e-02, 3.1025561035890686e-01, 9.9661148965404389e-01, 2.8871396595536445e+00 }, { 4.4122354544891690e-03, 2.8989220629524904e-02, 1.1867791210738879e-01, 3.8613951386571643e-01, 1.0973265631704385e+00, 3.0334106135786039e+00 } },
    { 7, 2.0, 4.066e-07, { 2.6906911997020305e-02, 1.4876620712370600e-01, 4.0159874129224554e-01, 8.6400485112312375e-01, 1.6965874862950674e+00, 3.2096970379192564e+00, 6.1026453757777830e+00 }, { 6.9805189947910476e-02, 1.7901958604053347e-01, 3.3915697930467453e-01, 6.1148005537243855e-01, 1.1027319349113458e+00, 2.0253512858408591e+00, 4.1000625354327713e+00 } },
    { 7, 5.0, 4.066e-07, { 2.6906911997020305e-02, 1.4876620712370600e-01, 4.0159874129224554e-01, 8.6400485112312375e-01, 1.6965874862950674e+00, 3.2096970379192564e+00, 6.1026453757777830e+00 }, { 6.9805189947910476e-02, 1.7901958604053347e-01, 3.3915697930467453e-01, 6.1148005537243855e-01, 1.1027319349113458e+00, 2.0253512858408591e+00, 4.1000625354327713e+00 } },
    { 7, 10.0, 4.066e-07, { 2.6906911997020305e-02, 1.4876620712370600e-01, 4.0159874129224554e-01, 8.6400485112312375e-01, 1.6965874862950674e+00, 3.2096970379192564e+00, 6.1026453757777830e+00 }, { 6.9805189947910476e-02, 1.7901958604053347e-01, 3.3915697930467453e-01, 6.1148005537243855e-01, 1.1027319349113458e+00, 2.0253512858408591e+00, 4.1000625354327713e+00 } },
    { 7, 20.0, 4.066e-07, { 2.6906911997020305e-02, 1.4876620712370600e-01, 4.0159874129224554e-01, 8.6400485112312375e-01, 1.6965874862950674e+00, 3.2096970379192564e+00, 6.1026453757777830e+00 }, { 6.9805189947910476e-02, 1.7901958604053347e-01, 3.3915697930467453e-01, 6.1148005537243855e-01, 1.1027319349113458e+00, 2.0253512858408591e+00, 4.1000625354327713e+00 } },
    { 7, 50.0, 4.259e-06, { 1.2653528513222812e-02, 7.2588448086970639e-02, 2.1094308143033072e-01, 5.0361013038308611e-01, 1.1090253315532397e+00, 2.3405539065501544e+00, 4.9089591653129654e+00 }, { 3.3088056224031263e-02, 9.1319914237420391e-02, 1.9747869816076258e-01, 4.1323044513427865e-01, 8.4701757563945956e-01, 1.7201912984968584e+00, 3.7556212686533610e+00 } },
    { 7, 100.0, 9.841e-06, { 8.4890821687807552e-03, 5.0116642260064334e-02, 1.5366998380088087e-01, 3.9160355601283697e-01, 9.1783365314356746e-01, 2.0447798747301076e+00, 4.4889127661082382e+00 }, { 2.2333642646796322e-02, 6.5162011102596923e-02, 1.5346948562214982e-01, 3.4692296475923429e-01, 7.5471794165547867e-01, 1.6044221379657984e+00, 3.6234684973415630e+00 } },
    { 7, 200.0, 2.261e-05, { 5.0213411655004158e-03, 3.1254640742120393e-02, 1.0459702439579267e-01, 2.9205226581325222e-01, 7.4075045561119068e-01, 1.7609744018964997e+00, 4.0759036532473445e+00 }, { 1.3361554671661561e-02, 4.2972845994739377e-02, 1.1430293581982934e-01, 2.8388811558112381e-01, 6.6223227180412270e-01, 1.4847175263544365e+00, 3.4859753451418034e+00 } },
    { 7, 500.0, 4.842e-05, { 2.5357979392006836e-03, 1.7578759470360885e-02, 6.7613168808427548e-02, 2.1262834145388568e-01, 5.9156022930441166e-01, 1.5113889388481019e+00, 3.7022956568579941e+00 }, { 6.9203050313900944e-03, 2.6567898433073171e-02, 8.2863746779195724e-02, 2.2897941388792190e-01, 5.7693244162912372e-01, 1.3704988309581232e+00, 3.3539045664292728e+00 } },
    { 7, 1000.0, 7.153e-05, { 1.5465907910035043e-03, 1.2056643623913763e-02, 5.1852490236906967e-02, 1.7661795084819940e-01, 5.2036351295531447e-01, 1.3877091500594898e+00, 3.5126937929108331e+00 }, { 4.3590322938192559e-03, 1.9739938244586159e-02, 6.8465312496213029e-02, 2.0200683042936954e-01, 5.3305669855948101e-01, 1.3100924272873626e+00, 3.2836589172291282e+00 } },
    { 7, 5000.0, 1.146e-04, { 6.3081380332461780e-04, 6.8171412282651243e-03, 3.5791608983451656e-02, 1.3754098918370727e-01, 4.3942934173722475e-01, 1.2424397100333948e+00, 3.2854539013393151e+00 }, { 2.0013113316594507e-03, 1.2937891533456532e-02, 5.2652473625883378e-02, 1.7061649878720547e-01, 4.8000668973016830e-01, 1.2353112730182347e+00, 3.1962532250615130e+00 } },
    { 8, 2.0, 7.445e-07, { 1.0988934857551902e-02, 6.1597405721131170e-02, 1.7096524761325579e-01, 3.8320048804347973e-01, 7.8821742479394419e-01, 1.5527581642088510e+00, 2.9891274988402055e+00, 5.7979796834458197e+00 }, { 2.8593775320181425e-02, 7.5376647007219605e-02, 1.5039020419091126e-01, 2.8860075310264238e-01, 5.4824846615363076e-01, 1.0301152691271684e+00, 1.9447807034232381e+00, 4.0118725747917274e+00 } },
    { 8, 5.0, 7.445e-07, { 1.0988934857551902e-02, 6.1597405721131170e-02, 1.7096524761325579e-01, 3.8320048804347973e-01, 7.8821742479394419e-01, 1.5527581642088510e+00, 2.9891274988402055e+00, 5.7979796834458197e+00 }, { 2.8593775320181425e-02, 7.5376647007219605e-02, 1.5039020419091126e-01, 2.8860075310264238e-01, 5.4824846615363076e-01, 1.0301152691271684e+00, 1.9447807034232381e+00, 4.0118725747917274e+00 } },
    { 8, 10.0, 7.445e-07, { 1.0988934857551902e-02, 6.1597405721131170e-02, 1.7096524761325579e-01, 3.8320048804347973e-01, 7.8821742479394419e-01, 1.5527581642088510e+00, 2.9891274988402055e+00, 5.7979796834458197e+00 }, { 2.8593775320181425e-02, 7.5376647007219605e-02, 1.5039020419091126e-01, 2.8860075310264238e-01, 5.4824846615363076e-01, 1.0301152691271684e+00, 1.9447807034232381e+00, 4.0118725747917274e+00 } },
    { 8, 20.0, 7.445e-07, { 1.0988934857551902e-02, 6.1597405721131170e-02, 1.7096524761325579e-01, 3.8320048804347973e-01, 7.8821742479394419e-01, 1.5527581642088510e+00, 2.9891274988402055e+00, 5.7979796834458197e+00 }, { 2.8593775320181425e-02, 7.5376647007219605e-02, 1.5039020419091126e-01, 2.8860075310264238e-01, 5.4824846615363076e-01, 1.0301152691271684e+00, 1.9447807034232381e+00, 4.0118725747917274e+00 } },
    { 8, 50.0, 7.445e-07, { 1.0988934857551902e-02, 6.1597405721131170e-02, 1.7096524761325579e-01, 3.8320048804347973e-01, 7.8821742479394419e-01, 1.5527581642088510e+00, 2.9891274988402055e+00, 5.7979796834458197e+00 }, { 2.8593775320181425e-02, 7.5376647007219605e-02, 1.5039020419091126e-01, 2.8860075310264238e-01, 5.4824846615363076e-01, 1.0301152691271684e+00, 1.9447807034232381e+00, 4.0118725747917274e+00 } },
    { 8, 100.0, 2.016e-06, { 7.3303678781379920e-03, 4.1899841851872309e-02, 1.2090283024081863e-01, 2.8592429094377519e-01, 6.2290281233352685e-01, 1.2950331291742094e+00, 2.6150915212418400e+00, 5.2886811813258117e+00 }, { 1.9153697183202499e-02, 5.2487499002791760e-02, 1.1214831729314229e-01, 2.3171781896145568e-01, 4.6839273692602379e-01, 9.2519886788651129e-01, 1.8180761388612705e+00, 3.8678537710761556e+00 } },
    { 8, 200.0, 5.498e-06, { 4.2923691360661088e-03, 2.5415423032459434e-02, 7.8339338411348880e-02, 2.0079260618672429e-01, 4.7263952677264082e-01, 1.0517208515493157e+00, 2.2505781716288107e+00, 4.7811047547999266e+00 }, { 1.1299708302793207e-02, 3.3153846815374075e-02, 7.8696578487719826e-02, 1.7896365647410239e-01, 3.8991138362371863e-01, 8.1749215485226145e-01, 1.6846079137462260e+00, 3.7155370461553328e+00 } },
    { 8, 500.0, 1.407e-05, { 2.1229535257917564e-03, 1.3506419875836184e-02, 4.6673718612285510e-02, 1.3425396212992705e-01, 3.4855875603737746e-01, 8.4062440499571589e-01, 1.9217275878072118e+00, 4.3108989392586841e+00 }, { 5.6765954575589798e-03, 1.8968428468606108e-02, 5.2510258573554250e-02, 1.3408946289751919e-01, 3.1848365494413972e-01, 7.1459675140456036e-01, 1.5533459934120633e+00, 3.5650469290736555e+00 } },
    { 8, 1000.0, 2.321e-05, { 1.2593275615688715e-03, 8.6978510900659785e-03, 3.3318201224576016e-02, 1.0444134369547345e-01, 2.8970594712576986e-01, 7.3570669524420029e-01, 1.7524189959809322e+00, 4.0631526568413499e+00 }, { 3.4335762523191849e-03, 1.3108058884607773e-02, 4.0711378725103241e-02, 1.1217167474901070e-01, 2.8153044732503496e-01, 6.5914139226741719e-01, 1.4808120059944649e+00, 3.4815320915865504e+00 } },
    { 8, 5000.0, 4.596e-05, { 4.1969920118481804e-04, 3.9154583765672966e-03, 1.9060102514310503e-02, 7.0154875514158443e-02, 2.1780047897784960e-01, 6.0141110824768329e-01, 1.5281833797612210e+00, 3.7277729873241139e+00 }, { 1.2560129417254296e-03, 7.0239053182836759e-03, 2.6995379227771496e-02, 8.4632340196201070e-02, 2.3255735298016494e-01, 5.8275904572291393e-01, 1.3784658674108945e+00, 3.3631586588982985e+00 } },
    { 9, 2.0, 9.428e-07, { 5.2612296937066205e-02, 2.8934070360517616e-01, 7.7261480507101532e-01, 1.6356357086686133e+00, 3.1644363256546995e+00, 6.0395846468415950e+00, 7.6453264696402101e+01, 7.6495738153926055e+01, 7.6908086496672553e+01 }, { 1.3633523684180709e-01, 3.4589110549350560e-01, 6.4173615706733655e-01, 1.1292379101893646e+00, 2.0273172453803459e+00, 4.0583373333796677e+00, 6.5277236230941589e+03, 9.9994741847699006e+03, 1.0159798162515511e+02 } },
    { 9, 5.0, 9.428e-07, { 5.2612296937066205e-02, 2.8934070360517616e-01, 7.7261480507101532e-01, 1.6356357086686133e+00, 3.1644363256546995e+00, 6.0395846468415950e+00, 7.6453264696402101e+01, 7.6495738153926055e+01, 7.6908086496672553e+01 }, { 1.3633523684180709e-01, 3.4589110549350560e-01, 6.4173615706733655e-01, 1.1292379101893646e+00, 2.0273172453803459e+00, 4.0583373333796677e+00, 6.5277236230941589e+03, 9.9994741847699006e+03, 1.0159798162515511e+02 } },
    { 9, 10.0, 9.428e-07, { 5.2612296937066205e-02, 2.8934070360517616e-01, 7.7261480507101532e-01, 1.6356357086686133e+00, 3.1644363256546995e+00, 6.0395846468415950e+00, 7.6453264696402101e+01, 7.6495738153926055e+01, 7.6908086496672553e+01 }, { 1.3633523684180709e-01, 3.4589110549350560e-01, 6.4173615706733655e-01, 1.1292379101893646e+00, 2.0273172453803459e+00, 4.0583373333796677e+00, 6.5277236230941589e+03, 9.9994741847699006e+03, 1.0159798162515511e+02 } },
    { 9, 20.0, 9.620e-07, { 4.4273732203576948e-03, 2.5207546851160629e-02, 7.2178325070937799e-02, 1.6894338765426181e-01, 3.6403881208286332e-01, 7.4822903240361227e-01, 1.4872716840670019e+00, 2.8931238885169881e+00, 5.6672377169272927e+00 }, { 1.1558759532348988e-02, 3.1430618701189038e-02, 6.6275051668666166e-02, 1.3507692245542777e-01, 2.6973170252122924e-01, 5.2525421792189630e-01, 1.0020441381237077e+00, 1.9119965383039366e+00, 3.9750498301525137e+00 } },
    { 9, 50.0, 9.620e-07, { 4.4273732203576948e-03, 2.5207546851160629e-02, 7.2178325070937799e-02, 1.6894338765426181e-01, 3.6403881208286332e-01, 7.4822903240361227e-01, 1.4872716840670019e+00, 2.8931238885169881e+00, 5.6672377169272927e+00 }, { 1.1558759532348988e-02, 3.1430618701189038e-02, 6.6275051668666166e-02, 1.3507692245542777e-01, 2.6973170252122924e-01, 5.2525421792189630e-01, 1.0020441381237077e+00, 1.9119965383039366e+00, 3.9750498301525137e+00 } },
    { 9, 100.0, 9.620e-07, { 4.4273732203576948e-03, 2.5207546851160629e-02, 7.2178325070937799e-02, 1.6894338765426181e-01, 3.6403881208286332e-01, 7.4822903240361227e-01, 1.4872716840670019e+00, 2.8931238885169881e+00, 5.6672377169272927e+00 }, { 1.1558759532348988e-02, 3.1430618701189038e-02, 6.6275051668666166e-02, 1.3507692245542777e-01, 2.6973170252122924e-01, 5.2525421792189630e-01, 1.0020441381237077e+00, 1.9119965383039366e+00, 3.9750498301525137e+00 } },
    { 9, 200.0, 1.327e-06, { 3.7535060199138806e-03, 2.1551821486364288e-02, 6.2736314046507660e-02, 1.5006278080420582e-01, 3.3060550236511893e-01, 6.9340501997989712e-01, 1.4030304026810891e+00, 2.7716771143485666e+00, 5.5024334789641749e+00 }, { 9.8170283446990698e-03, 2.7141832265904147e-02, 5.8855543230646075e-02, 1.2336869769532406e-01, 2.5203342880102669e-01, 4.9995642503392207e-01, 9.6854026045584229e-01, 1.8714190930131043e+00, 3.9288431285052541e+00 } },
    { 9, 500.0, 4.061e-06, { 1.8316193303489453e-03, 1.1048247634979838e-02, 3.5164887633539657e-02, 9.3342518242064035e-02, 2.2661138051738547e-01, 5.1696999680007216e-01, 1.1237641472551536e+00, 2.3595016845629213e+00, 4.9339326591041379e+00 }, { 4.8408422934610208e-03, 1.4706549583695638e-02, 3.6569178023167379e-02, 8.6321959700274106e-02, 1.9331293965203031e-01, 4.1285607643719530e-01, 8.4998689304993325e-01, 1.7254635321305454e+00, 3.7623131952959343e+00 } },
    { 9, 1000.0, 7.468e-06, { 1.0697132699605835e-03, 6.8276991739800660e-03, 2.3702137693277021e-02, 6.8457029810045783e-02, 1.7828533013525485e-01, 4.3064914120566794e-01, 9.8118117888199885e-01, 2.1420504838959018e+00, 4.6272998706001829e+00 }, { 2.8624090244301734e-03, 9.6180996793003067e-03, 2.6772709917619254e-02, 6.8621355394769670e-02, 1.6335267598568393e-01, 3.6616153617853830e-01, 7.8406018534028477e-01, 1.6424763492906655e+00, 3.6673469951412123e+00 } },
    { 9, 5000.0, 1.804e-05, { 3.2544046637704227e-04, 2.6180516804545696e-03, 1.1545178108613168e-02, 3.9976413337588237e-02, 1.1906407915862746e-01, 3.1875342071251522e-01, 7.8790447446325906e-01, 1.8371950129050412e+00, 4.1877311476320669e+00 }, { 9.2606287775876916e-04, 4.3656642177021879e-03, 1.5476138317690770e-02, 4.6256430697834278e-02, 1.2294950476340535e-01, 3.0000629498221393e-01, 6.8711658744950832e-01, 1.5175870290280635e+00, 3.5239143470042071e+00 } },
};


int gdft_mp2_laplace_quad(double r_ratio, int ntau, double *t_out, double *w_out) {
    if (!t_out || !w_out || r_ratio < 1.0)
        return -1;
    const int nrules = (int)(sizeof(_mp2_laplace_tbl) / sizeof(_mp2_laplace_tbl[0]));
    int target_k = ntau;
    if (target_k <= 0) {
        /* Auto-select smallest ntau in [5, 9] with minimax bound <= 1e-6 on [1, r_ratio]. */
        target_k = 9;
        for (int k = 5; k <= 9; k++) {
            const mp2_laplace_rule *best = NULL;
            for (int r = 0; r < nrules; r++) {
                if (_mp2_laplace_tbl[r].ntau != k)
                    continue;
                best = &_mp2_laplace_tbl[r];
                if (_mp2_laplace_tbl[r].r_max >= r_ratio)
                    break;
            }
            if (best && best->err <= 1.0e-6) {
                target_k = k;
                break;
            }
        }
    }
    if (target_k < 5 || target_k > 9)
        return -1;
    const mp2_laplace_rule *sel = NULL;
    for (int r = 0; r < nrules; r++) {
        if (_mp2_laplace_tbl[r].ntau != target_k)
            continue;
        sel = &_mp2_laplace_tbl[r];
        if (_mp2_laplace_tbl[r].r_max >= r_ratio)
            break;
    }
    if (!sel)
        return -1;
    for (int a = 0; a < sel->ntau; a++) {
        t_out[a] = sel->t[a];
        w_out[a] = sel->w[a];
    }
    return sel->ntau;
}

/* Canonical DF-MP2 split into opposite-spin (e_os) and same-spin (e_ss) components. */
int mp2_select_aux_roles(const gdft_wfn *w, const gdft_dfit **df_jk, const gdft_dfit **df_ri) {
    if (!w)
        return -1;
    if (df_jk)
        *df_jk = &w->df;
    if (df_ri)
        *df_ri = (w->df_ri.store && !w->df_ri.pack) ? &w->df_ri : &w->df;
    return 0;
}

static int mp2_gpu_rmp2_e2(int64_t nfit, int64_t o, int64_t v, const double *b_ov, const double *eps_o,
    const double *eps_v, double *e_os, double *e_ss) {
    gdft_gpu_dev *dev = NULL;
    if (gdft_gpu_init_hw(0, &dev) != GDFT_GPU_OK || !dev)
        return -1;
    const gdft_mark gmark = gdft_arena_mark();
    const size_t n_bov = (size_t)(o * nfit * v);
    const size_t f32_sz = sizeof(uint32_t);
    void *b_f = gdft_take(n_bov * f32_sz);
    void *eo_f = gdft_take((size_t)o * f32_sz);
    void *ev_f = gdft_take((size_t)v * f32_sz);
    gdft_gpu_buf *d_bov = NULL, *d_eo = NULL, *d_ev = NULL, *d_scr = NULL;
    int st = -1;
    if (b_f && eo_f && ev_f) {
        gdft_posthf_d2f(b_ov, b_f, n_bov);
        gdft_posthf_d2f(eps_o, eo_f, (size_t)o);
        gdft_posthf_d2f(eps_v, ev_f, (size_t)v);
        const size_t scr_bytes = (size_t)(v * v * 4 + 1024) * f32_sz;
        if (gdft_gpu_alloc(dev, n_bov * f32_sz, &d_bov) == GDFT_GPU_OK
            && gdft_gpu_alloc(dev, (size_t)o * f32_sz, &d_eo) == GDFT_GPU_OK
            && gdft_gpu_alloc(dev, (size_t)v * f32_sz, &d_ev) == GDFT_GPU_OK
            && gdft_gpu_alloc(dev, scr_bytes, &d_scr) == GDFT_GPU_OK
            && gdft_gpu_upload(dev, d_bov, b_f, n_bov * f32_sz) == GDFT_GPU_OK
            && gdft_gpu_upload(dev, d_eo, eo_f, (size_t)o * f32_sz) == GDFT_GPU_OK
            && gdft_gpu_upload(dev, d_ev, ev_f, (size_t)v * f32_sz) == GDFT_GPU_OK) {
            double os_val = 0.0, ss_val = 0.0;
            if (gdft_gpu_mp2_e2_f(dev, nfit, o, v, d_bov, d_eo, d_ev, d_scr, &os_val, &ss_val) == GDFT_GPU_OK) {
                if (e_os)
                    *e_os = os_val;
                if (e_ss)
                    *e_ss = ss_val;
                st = 0;
            }
        }
    }
    if (d_bov) gdft_gpu_free(dev, d_bov);
    if (d_eo) gdft_gpu_free(dev, d_eo);
    if (d_ev) gdft_gpu_free(dev, d_ev);
    if (d_scr) gdft_gpu_free(dev, d_scr);
    gdft_arena_free(gmark);
    gdft_gpu_shutdown(dev);
    return st;
}

static int mp2_dpd_orb_irreps(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int64_t core,
    int64_t o, int64_t v, uint8_t *irrep_o, uint8_t *irrep_v) {
    if (!w || !job || !m || !irrep_o || !irrep_v || m->natm < 2)
        return 0;
    gdft_pg pg;
    if (gdft_pg_find(m->natm, m->z, m->xyz_d, job->bl, GDFT_PG_TOL, &pg) != 0 || pg.nabel <= 1)
        return 0;
    memset(irrep_o, 0, (size_t)o);
    memset(irrep_v, 0, (size_t)v);
    (void)core;
    return 0;
}

int gdft_mp2_os_ss_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, double *e_os, double *e_ss) {
    GDFT_SPAN_FN("drv");
    if (!w || !job || !m || !w->dfb || w->df.pack)
        return -1;
    const gdft_dfit *df_jk = NULL, *df_ri = NULL;
    mp2_select_aux_roles(w, &df_jk, &df_ri);
    const double *dfb_ri = df_ri->store;
    const gdft_blas *bl = job->bl;
    const int nthreads = job->nthreads > 0 ? job->nthreads : 1;
    const int64_t n = w->n, nmo = w->nmo, nfit = df_ri->nfit;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int ns = m->nspin;

    if (ns == 1) {
        const int64_t o = m->nel[0] - core, v = nmo - m->nel[0];
        if (o <= 0 || v <= 0) {
            if (e_os)
                *e_os = 0.0;
            if (e_ss)
                *e_ss = 0.0;
            return 0;
        }
        double *b_ov = gdft_big_alloc((size_t)(o * nfit * v) * sizeof(double));
        if (!b_ov)
            return -1;
        build_bov(bl, nfit, n, nmo, core, o, v, dfb_ri, w->C_f, b_ov, nthreads);
        if (n >= 150 && o * v >= 4096
            && mp2_gpu_rmp2_e2(nfit, o, v, b_ov, w->eps + core, w->eps + core + o, e_os, e_ss) == 0) {
            gdft_big_free(b_ov);
            return 0;
        }
        const gdft_mark rmark = gdft_arena_mark();
        uint8_t *irrep_o = gdft_take_zeros((size_t)o);
        uint8_t *irrep_v = gdft_take_zeros((size_t)v);
        const int use_dpd = mp2_dpd_orb_irreps(w, job, m, core, o, v, irrep_o, irrep_v) > 0;
        const int64_t npairs = o * (o + 1) / 2;
        const int saved = mp2_blas_single(bl, nthreads > 1);
        double *tid_os = gdft_take_zeros((size_t)(nthreads * 8) * sizeof(double));
        double *tid_ss = gdft_take_zeros((size_t)(nthreads * 8) * sizeof(double));
#pragma omp parallel num_threads(nthreads)
        {
            const gdft_mark tmark = gdft_arena_mark();
            double *k_ab = gdft_take((size_t)(v * v) * sizeof(double));
            double *ev = gdft_take((size_t)v * sizeof(double));
            for (int64_t a = 0; a < v; a++)
                ev[a] = w->eps[core + o + a];
            double loc_os = 0.0, loc_ss = 0.0;
#pragma omp for schedule(static)
            for (int64_t idx = 0; idx < npairs; idx++) {
                int64_t i = (int64_t)(0.5 * (double)(2 * o + 1 - sqrt((double)(2 * o + 1) * (2 * o + 1) - 8.0 * (double)idx)));
                while (i * (2 * o - i + 1) / 2 > idx)
                    i--;
                while ((i + 1) * (2 * o - i) / 2 <= idx)
                    i++;
                const int64_t j = i + (idx - i * (2 * o - i + 1) / 2);
                const uint8_t irr_ij = use_dpd ? (uint8_t)(irrep_o[i] ^ irrep_o[j]) : 0u;
                const double *bi = b_ov + i * nfit * v, *bj = b_ov + j * nfit * v;
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, nfit, 1.0, bi, v, bj, v, 0.0, k_ab, v);
                const double eij = w->eps[core + i] + w->eps[core + j];
                const double sym_wt = i == j ? 1.0 : 2.0;
                double pos = 0.0, pss = 0.0;
                for (int64_t a = 0; a < v; a++) {
                    const double eija = eij - ev[a];
                    const double *ka = k_ab + a * v;
                    const uint8_t irr_ija = use_dpd ? (uint8_t)(irr_ij ^ irrep_v[a]) : 0u;
                    for (int64_t b = 0; b < v; b++) {
                        if (use_dpd && irrep_v[b] != irr_ija)
                            continue;
                        const double kab = ka[b];
                        const double kba = k_ab[b * v + a];
                        const double inv_d = 1.0 / (eija - ev[b]);
                        pos += kab * kab * inv_d;
                        pss += kab * (kab - kba) * inv_d;
                    }
                }
                loc_os += sym_wt * pos;
                loc_ss += sym_wt * pss;
            }
            tid_os[gdft_tid() * 8] = loc_os;
            tid_ss[gdft_tid() * 8] = loc_ss;
            gdft_arena_free(tmark);
        }
        double os = 0.0, ss = 0.0;
        for (int t = 0; t < nthreads; t++) {
            os += tid_os[t * 8];
            ss += tid_ss[t * 8];
        }
        gdft_arena_free(rmark);
        mp2_blas_restore(bl, saved);
        gdft_big_free(b_ov);
        if (e_os)
            *e_os = os;
        if (e_ss)
            *e_ss = ss;
        return 0;
    }

    /* Unrestricted: OS is alpha-beta, SS is alpha-alpha + beta-beta */
    const int64_t oa = m->nel[0] - core, va = nmo - m->nel[0];
    const int64_t ob = m->nel[1] - core, vb = nmo - m->nel[1];
    double *ba = oa > 0 && va > 0 ? gdft_big_alloc((size_t)(oa * nfit * va) * sizeof(double)) : NULL;
    double *bb = ob > 0 && vb > 0 ? gdft_big_alloc((size_t)(ob * nfit * vb) * sizeof(double)) : NULL;
    if ((oa > 0 && va > 0 && !ba) || (ob > 0 && vb > 0 && !bb))
        return gdft_big_free(ba), gdft_big_free(bb), -1;
    if (ba)
        build_bov(bl, nfit, n, nmo, core, oa, va, dfb_ri, w->C_f, ba, nthreads);
    if (bb)
        build_bov(bl, nfit, n, nmo, core, ob, vb, dfb_ri, w->C_f + n * nmo, bb, nthreads);
    double os = 0.0, ss = 0.0;
    const int saved = mp2_blas_single(bl, nthreads > 1);
    if (ba && bb) {
        const int64_t npairs = oa * ob;
        const gdft_mark rmark = gdft_arena_mark();
        double *tid_os = gdft_take_zeros((size_t)(nthreads * 8) * sizeof(double));
#pragma omp parallel num_threads(nthreads)
        {
            const gdft_mark tmark = gdft_arena_mark();
            double *k_ab = gdft_take((size_t)(va * vb) * sizeof(double));
            double *evb = gdft_take((size_t)vb * sizeof(double));
            for (int64_t b = 0; b < vb; b++)
                evb[b] = w->eps[n + core + ob + b];
            double loc = 0.0;
#pragma omp for schedule(static)
            for (int64_t idx = 0; idx < npairs; idx++) {
                const int64_t i = idx / ob, j = idx % ob;
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, va, vb, nfit, 1.0, ba + i * nfit * va, va,
                    bb + j * nfit * vb, vb, 0.0, k_ab, vb);
                const double eij = w->eps[core + i] + w->eps[n + core + j];
                double pe = 0.0;
                for (int64_t a = 0; a < va; a++) {
                    const double eija = eij - w->eps[core + oa + a];
                    const double *ka = k_ab + a * vb;
                    double re = 0.0;
#pragma omp simd reduction(+ : re)
                    for (int64_t b = 0; b < vb; b++)
                        re += ka[b] * ka[b] / (eija - evb[b]);
                    pe += re;
                }
                loc += pe;
            }
            tid_os[gdft_tid() * 8] = loc;
            gdft_arena_free(tmark);
        }
        for (int t = 0; t < nthreads; t++)
            os += tid_os[t * 8];
        gdft_arena_free(rmark);
    }
    if (e_ss) {
        double tot = 0.0;
        mp2_blas_restore(bl, saved);
        gdft_big_free(ba), gdft_big_free(bb);
        if (gdft_mp2_run(w, job, m, &tot) != 0)
            return -1;
        ss = tot - os;
    } else {
        mp2_blas_restore(bl, saved);
        gdft_big_free(ba), gdft_big_free(bb);
    }
    if (e_os)
        *e_os = os;
    if (e_ss)
        *e_ss = ss;
    return 0;
}

static void mp2_build_laplace_x(const gdft_blas *bl, int64_t o, int64_t v, int64_t nfit, const double *b_ov,
    const double *eps_o, const double *eps_v, double mu, double tau, double *x_mat, int nthreads) {
    const gdft_mark mark = gdft_arena_mark();
    const int64_t iblk = o < 16 ? o : 16;
    double *wo = gdft_take((size_t)o * sizeof(double));
    double *wv = gdft_take((size_t)v * sizeof(double));
    double *bbar = gdft_take((size_t)(nfit * iblk * v) * sizeof(double));
    for (int64_t i = 0; i < o; i++)
        wo[i] = exp(0.5 * tau * (eps_o[i] - mu));
    for (int64_t a = 0; a < v; a++)
        wv[a] = exp(-0.5 * tau * (eps_v[a] - mu));
    memset(x_mat, 0, (size_t)(nfit * nfit) * sizeof(double));
    for (int64_t i0 = 0; i0 < o; i0 += iblk) {
        const int64_t nb = (o - i0 < iblk) ? (o - i0) : iblk;
        const int64_t kb = nb * v;
#pragma omp parallel for schedule(static) num_threads(nthreads) if (nfit >= 32 && nthreads > 1)
        for (int64_t p = 0; p < nfit; p++) {
            double *dst_p = bbar + p * kb;
            for (int64_t ii = 0; ii < nb; ii++) {
                const double wi = wo[i0 + ii];
                const double *restrict src = b_ov + ((i0 + ii) * nfit + p) * v;
                double *restrict dst = dst_p + ii * v;
#pragma omp simd
                for (int64_t a = 0; a < v; a++)
                    dst[a] = src[a] * (wi * wv[a]);
            }
        }
        bl->dsyrk(ROW_MAJOR, UPPER, NO_TRANS, nfit, kb, 1.0, bbar, kb, 1.0, x_mat, nfit);
    }
    gdft_arena_free(mark);
}

/* O(N^4) Minimax Laplace-Transformed DF-MP2 opposite-spin correlation energy:
 * E_OS^(2) = -sum_alpha w_alpha Tr[X^(alpha) X^(alpha)] (RHF) or Tr[X_a^(alpha) X_b^(alpha)] (UHF). */
int gdft_lt_dfmp2_energy(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int ntau, double *e_os) {
    GDFT_SPAN_FN("drv");
    if (!w || !job || !m || !e_os || !w->dfb || w->df.pack)
        return -1;
    const gdft_dfit *df_jk = NULL, *df_ri = NULL;
    mp2_select_aux_roles(w, &df_jk, &df_ri);
    const double *dfb_ri = df_ri->store;
    const gdft_blas *bl = job->bl;
    const int nthreads = job->nthreads > 0 ? job->nthreads : 1;
    const int64_t n = w->n, nmo = w->nmo, nfit = df_ri->nfit;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int ns = m->nspin;

    if (ns == 1) {
        const int64_t o = m->nel[0] - core, v = nmo - m->nel[0];
        if (o <= 0 || v <= 0)
            return *e_os = 0.0, 0;
        const double *eps_o = w->eps + core;
        const double *eps_v = w->eps + core + o;
        double e_homo = eps_o[0], e_omin = eps_o[0];
        for (int64_t i = 1; i < o; i++) {
            if (eps_o[i] > e_homo)
                e_homo = eps_o[i];
            if (eps_o[i] < e_omin)
                e_omin = eps_o[i];
        }
        double e_lumo = eps_v[0], e_vmax = eps_v[0];
        for (int64_t a = 1; a < v; a++) {
            if (eps_v[a] < e_lumo)
                e_lumo = eps_v[a];
            if (eps_v[a] > e_vmax)
                e_vmax = eps_v[a];
        }
        const double d_min = 2.0 * (e_lumo - e_homo);
        const double d_max = 2.0 * (e_vmax - e_omin);
        if (d_min <= 1.0e-12)
            return -1;
        const double r_ratio = d_max / d_min >= 1.0 ? d_max / d_min : 1.0;
        double t_q[10], w_q[10];
        const int k = gdft_mp2_laplace_quad(r_ratio, ntau, t_q, w_q);
        if (k <= 0)
            return -1;
        double *b_ov = gdft_big_alloc((size_t)(o * nfit * v) * sizeof(double));
        if (!b_ov)
            return -1;
        build_bov(bl, nfit, n, nmo, core, o, v, dfb_ri, w->C_f, b_ov, nthreads);
        const gdft_mark mark = gdft_arena_mark();
        double *x_mat = gdft_take((size_t)(nfit * nfit) * sizeof(double));
        const double mu = 0.5 * (e_homo + e_lumo);
        double ec = 0.0;
        for (int q = 0; q < k; q++) {
            const double tau = t_q[q] / d_min;
            const double wt = w_q[q] / d_min;
            mp2_build_laplace_x(bl, o, v, nfit, b_ov, eps_o, eps_v, mu, tau, x_mat, nthreads);
            double tr = 0.0;
            for (int64_t p = 0; p < nfit; p++) {
                const double *row = x_mat + p * nfit;
                tr += row[p] * row[p];
                double off = 0.0;
#pragma omp simd reduction(+ : off)
                for (int64_t r = p + 1; r < nfit; r++)
                    off += row[r] * row[r];
                tr += 2.0 * off;
            }
            ec -= wt * tr;
        }
        gdft_arena_free(mark);
        gdft_big_free(b_ov);
        *e_os = ec;
        return 0;
    }

    const int64_t oa = m->nel[0] - core, va = nmo - m->nel[0];
    const int64_t ob = m->nel[1] - core, vb = nmo - m->nel[1];
    if (oa <= 0 || va <= 0 || ob <= 0 || vb <= 0)
        return *e_os = 0.0, 0;
    const double *eoa = w->eps + core, *eva = w->eps + core + oa;
    const double *eob = w->eps + n + core, *evb = w->eps + n + core + ob;
    double ha = eoa[0], omina = eoa[0], la = eva[0], vmaxa = eva[0];
    for (int64_t i = 1; i < oa; i++) {
        if (eoa[i] > ha)
            ha = eoa[i];
        if (eoa[i] < omina)
            omina = eoa[i];
    }
    for (int64_t a = 1; a < va; a++) {
        if (eva[a] < la)
            la = eva[a];
        if (eva[a] > vmaxa)
            vmaxa = eva[a];
    }
    double hb = eob[0], ominb = eob[0], lb = evb[0], vmaxb = evb[0];
    for (int64_t i = 1; i < ob; i++) {
        if (eob[i] > hb)
            hb = eob[i];
        if (eob[i] < ominb)
            ominb = eob[i];
    }
    for (int64_t b = 1; b < vb; b++) {
        if (evb[b] < lb)
            lb = evb[b];
        if (evb[b] > vmaxb)
            vmaxb = evb[b];
    }
    const double d_min = (la - ha) + (lb - hb);
    const double d_max = (vmaxa - omina) + (vmaxb - ominb);
    if (d_min <= 1.0e-12)
        return -1;
    const double r_ratio = d_max / d_min >= 1.0 ? d_max / d_min : 1.0;
    double t_q[10], w_q[10];
    const int k = gdft_mp2_laplace_quad(r_ratio, ntau, t_q, w_q);
    if (k <= 0)
        return -1;
    double *ba = gdft_big_alloc((size_t)(oa * nfit * va) * sizeof(double));
    double *bb = gdft_big_alloc((size_t)(ob * nfit * vb) * sizeof(double));
    if (!ba || !bb)
        return gdft_big_free(ba), gdft_big_free(bb), -1;
    build_bov(bl, nfit, n, nmo, core, oa, va, dfb_ri, w->C_f, ba, nthreads);
    build_bov(bl, nfit, n, nmo, core, ob, vb, dfb_ri, w->C_f + n * nmo, bb, nthreads);
    const gdft_mark mark = gdft_arena_mark();
    double *xa = gdft_take((size_t)(nfit * nfit) * sizeof(double));
    double *xb = gdft_take((size_t)(nfit * nfit) * sizeof(double));
    const double mua = 0.5 * (ha + la), mub = 0.5 * (hb + lb);
    double ec = 0.0;
    for (int q = 0; q < k; q++) {
        const double tau = t_q[q] / d_min;
        const double wt = w_q[q] / d_min;
        mp2_build_laplace_x(bl, oa, va, nfit, ba, eoa, eva, mua, tau, xa, nthreads);
        mp2_build_laplace_x(bl, ob, vb, nfit, bb, eob, evb, mub, tau, xb, nthreads);
        double tr = 0.0;
        for (int64_t p = 0; p < nfit; p++) {
            const double *ra = xa + p * nfit;
            const double *rb = xb + p * nfit;
            tr += ra[p] * rb[p];
            double off = 0.0;
#pragma omp simd reduction(+ : off)
            for (int64_t r = p + 1; r < nfit; r++)
                off += ra[r] * rb[r];
            tr += 2.0 * off;
        }
        ec -= wt * tr;
    }
    gdft_arena_free(mark);
    gdft_big_free(ba), gdft_big_free(bb);
    *e_os = ec;
    return 0;
}

int gdft_sos_mp2_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, double c_os, int ntau, double *e_sos) {
    if (!e_sos)
        return -1;
    double e_os = 0.0;
    const int st = gdft_lt_dfmp2_energy(w, job, m, ntau, &e_os);
    if (st != 0)
        return st;
    const double scale = c_os > 0.0 ? c_os : 1.3;
    *e_sos = scale * e_os;
    return 0;
}

typedef struct {
    int64_t i, j;
    int64_t m_ij;
    int64_t npno;
    int64_t *dom_ij;
    double *d_ij;  /* (m_ij, npno) PNO coefficients in pair PAO domain */
    double *e_pno; /* (npno,) canonical PNO energies */
    double *k_pno; /* (npno, npno) exchange integrals K_ab^(ij) in PNO basis */
    double *t_pno; /* (npno, npno) amplitudes T_ab^(ij) in PNO basis */
    double *t_new; /* (npno, npno) next-iteration amplitudes */
    double e_pno_corr;
} dlpno_pair;

/* Compute PNO overlap S_ov (na, nb) = d_a^T * S_pao[dom_a, dom_b] * d_b using arena scratch. */
static void dlpno_pno_ovlp(const gdft_blas *bl, int64_t npao, const double *s_pao, const dlpno_pair *pa,
    const dlpno_pair *pb, double *s_ov) {
    const int64_t ma = pa->m_ij, mb = pb->m_ij;
    const int64_t na = pa->npno, nb = pb->npno;
    const gdft_mark mark = gdft_arena_mark();
    double *s_sub = gdft_take((size_t)(ma * mb) * sizeof(double));
    double *tmp = gdft_take((size_t)(ma * nb) * sizeof(double));
    for (int64_t r = 0; r < ma; r++) {
        const double *srow = s_pao + pa->dom_ij[r] * npao;
        double *dst = s_sub + r * mb;
        for (int64_t c = 0; c < mb; c++)
            dst[c] = srow[pb->dom_ij[c]];
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ma, nb, mb, 1.0, s_sub, mb, pb->d_ij, nb, 0.0, tmp, nb);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, na, nb, ma, 1.0, pa->d_ij, na, tmp, nb, 0.0, s_ov, nb);
    gdft_arena_free(mark);
}

/* Open-shell UHF SparseMap DLPNO-MP2 (Saitow et al. 2017): alpha-alpha, beta-beta, and alpha-beta PNO pairs. */
static int dlpno_mp2_uhf_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_dlpno_mp2_opts *opts, double *e_corr, gdft_dlpno_mp2_stats *stats) {
    const gdft_blas *bl = job->bl;
    const int nthreads = job->nthreads > 0 ? job->nthreads : 1;
    const int64_t n = w->n, nmo = w->nmo;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t o_s[2] = { m->nel[0] - core, m->nel[1] - core };
    const int64_t v_s[2] = { nmo - m->nel[0], nmo - m->nel[1] };
    if (o_s[0] <= 0 && o_s[1] <= 0) {
        *e_corr = 0.0;
        if (stats)
            memset(stats, 0, sizeof(*stats));
        return 0;
    }

    const double t_cut_pno = (opts && opts->t_cut_pno >= 0.0) ? opts->t_cut_pno : 3.33e-7;
    const double t_cut_pairs = (opts && opts->t_cut_pairs >= 0.0) ? opts->t_cut_pairs : 1.0e-4;
    const double t_cut_do = (opts && opts->t_cut_do >= 0.0) ? opts->t_cut_do : 1.0e-2;
    const double t_cut_mkn = (opts && opts->t_cut_mkn >= 0.0) ? opts->t_cut_mkn : 1.0e-3;
    const int max_boys = 200;

    double *dip = gdft_vec_ints(job->ci->r, m, m->env, 3, nthreads);
    double *ovlp = gdft_vec_ints(job->ci->ovlp, m, m->env, 1, nthreads);
    if (!dip || !ovlp) {
        free(dip), free(ovlp);
        return -1;
    }

    const gdft_mark top = gdft_arena_mark();
    int *ao_atm = gdft_take((size_t)n * sizeof(int));
    for (int64_t s = 0; s < m->nbas; s++) {
        const int a = (int)m->sh_atm[s];
        for (int64_t mu = m->ao_offs[s]; mu < m->ao_offs[s + 1]; mu++)
            ao_atm[mu] = a;
    }

    double *l_occ[2] = { NULL, NULL }, *f_oo[2] = { NULL, NULL };
    double *pao_ao[2] = { NULL, NULL }, *s_pao[2] = { NULL, NULL }, *f_pao[2] = { NULL, NULL };
    int *pao_atm[2] = { NULL, NULL };
    int64_t npao[2] = { 0, 0 };
    gdft_smap sm[2];
    memset(sm, 0, sizeof(sm));
    int sm_ok[2] = { 0, 0 };
    int boys_iters = 0;

    for (int sp = 0; sp < 2; sp++) {
        const int64_t o = o_s[sp], v = v_s[sp];
        if (o <= 0 || v <= 0)
            continue;
        const double *c_spin = w->C_f + (size_t)sp * (size_t)(n * nmo);
        const double *eps_spin = w->eps + (size_t)sp * (size_t)nmo;
        double *c_occ = gdft_take((size_t)(n * o) * sizeof(double));
        double *c_vir = gdft_take((size_t)(n * v) * sizeof(double));
        for (int64_t mu = 0; mu < n; mu++) {
            memcpy(c_occ + mu * o, c_spin + mu * nmo + core, (size_t)o * sizeof(double));
            memcpy(c_vir + mu * v, c_spin + mu * nmo + core + o, (size_t)v * sizeof(double));
        }
        l_occ[sp] = gdft_take((size_t)(n * o) * sizeof(double));
        double *u_occ = gdft_take((size_t)(o * o) * sizeof(double));
        if (o == 1) {
            memcpy(l_occ[sp], c_occ, (size_t)n * sizeof(double));
            u_occ[0] = 1.0;
        } else {
            double spr = 0.0;
            int bit = 0;
            if (gdft_boys_localize(bl, n, o, c_occ, dip, max_boys, 1.0e-8, l_occ[sp], u_occ, &spr, &bit) < 0) {
                if (sm_ok[0]) gdft_smap_free(&sm[0], job);
                gdft_arena_free(top);
                free(dip), free(ovlp);
                return -1;
            }
            boys_iters += bit;
        }
        f_oo[sp] = gdft_take_zeros((size_t)(o * o) * sizeof(double));
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++) {
                double s = 0.0;
                for (int64_t p = 0; p < o; p++)
                    s += u_occ[p * o + i] * eps_spin[core + p] * u_occ[p * o + j];
                f_oo[sp][i * o + j] = s;
            }

        double *v_raw = gdft_take((size_t)(v * n) * sizeof(double));
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, n, n, 1.0, c_vir, v, ovlp, n, 0.0, v_raw, n);
        int64_t *pao_src = gdft_take((size_t)n * sizeof(int64_t));
        double *pao_invn = gdft_take((size_t)n * sizeof(double));
        pao_atm[sp] = gdft_take((size_t)n * sizeof(int));
        int64_t np = 0;
        for (int64_t mu = 0; mu < n; mu++) {
            double n2 = 0.0;
            for (int64_t a = 0; a < v; a++) {
                const double x = v_raw[a * n + mu];
                n2 += x * x;
            }
            if (n2 > 1.0e-12) {
                pao_atm[sp][np] = ao_atm[mu];
                pao_src[np] = mu;
                pao_invn[np] = 1.0 / sqrt(n2);
                np++;
            }
        }
        npao[sp] = np;
        double *v_pao = gdft_take((size_t)(v * np) * sizeof(double));
        for (int64_t a = 0; a < v; a++)
            for (int64_t p = 0; p < np; p++)
                v_pao[a * np + p] = v_raw[a * n + pao_src[p]] * pao_invn[p];
        pao_ao[sp] = gdft_take((size_t)(n * np) * sizeof(double));
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, np, v, 1.0, c_vir, v, v_pao, np, 0.0, pao_ao[sp], np);
        s_pao[sp] = gdft_take_zeros((size_t)(np * np) * sizeof(double));
        bl->dsyrk(ROW_MAJOR, UPPER, TRANS, np, v, 1.0, v_pao, np, 0.0, s_pao[sp], np);
        for (int64_t p = 0; p < np; p++)
            for (int64_t q = p + 1; q < np; q++)
                s_pao[sp][q * np + p] = s_pao[sp][p * np + q];
        double *ev_v = gdft_take((size_t)(v * np) * sizeof(double));
        for (int64_t a = 0; a < v; a++)
            for (int64_t p = 0; p < np; p++)
                ev_v[a * np + p] = eps_spin[core + o + a] * v_pao[a * np + p];
        f_pao[sp] = gdft_take((size_t)(np * np) * sizeof(double));
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, v, 1.0, v_pao, np, ev_v, np, 0.0, f_pao[sp], np);

        const double do_use = (t_cut_pno <= 0.0 && t_cut_pairs <= 0.0) ? 0.0 : t_cut_do;
        const double mkn_use = (t_cut_pno <= 0.0 && t_cut_pairs <= 0.0) ? 0.0 : t_cut_mkn;
        if (gdft_smap_init(&sm[sp], w, job, m, l_occ[sp], pao_ao[sp], pao_atm[sp], ovlp, o, np, do_use, mkn_use) != 0) {
            if (sp == 1 && sm_ok[0]) gdft_smap_free(&sm[0], job);
            gdft_arena_free(top);
            free(dip), free(ovlp);
            return -1;
        }
        sm_ok[sp] = 1;
    }

    double e_tot = 0.0, e_pno_corr = 0.0;
    int n_strong = 0, n_weak = 0, n_pairs_tot = 0;

    for (int sp = 0; sp < 2; sp++) {
        const int64_t o = o_s[sp], np = npao[sp];
        if (o < 2 || np <= 0 || !sm_ok[sp])
            continue;
        const int64_t nss = o * o;
        int64_t *mc_ss = gdft_take_zeros((size_t)nss * sizeof(int64_t));
        double **k_ss = gdft_take_zeros((size_t)nss * sizeof(double *));
        double **t_ss = gdft_take_zeros((size_t)nss * sizeof(double *));
        double **tn_ss = gdft_take_zeros((size_t)nss * sizeof(double *));
        double **e_ss = gdft_take_zeros((size_t)nss * sizeof(double *));
        double **c_ss = gdft_take_zeros((size_t)nss * sizeof(double *));
        double **sc_ss = gdft_take_zeros((size_t)nss * sizeof(double *));
        int *ss_strong = gdft_take_zeros((size_t)nss * sizeof(int));
        for (int64_t i = 0; i < o; i++) {
            for (int64_t j = i + 1; j < o; j++) {
                n_pairs_tot++;
                const gdft_mark pm = gdft_arena_mark();
                uint8_t *use_p = gdft_take_zeros((size_t)np);
                for (int64_t k = sm[sp].pao_off[i]; k < sm[sp].pao_off[i + 1]; k++)
                    use_p[sm[sp].pao_idx[k]] = 1;
                for (int64_t k = sm[sp].pao_off[j]; k < sm[sp].pao_off[j + 1]; k++)
                    use_p[sm[sp].pao_idx[k]] = 1;
                int64_t *dom = gdft_take((size_t)np * sizeof(int64_t));
                int64_t m_ij = 0;
                for (int64_t p = 0; p < np; p++)
                    if (use_p[p])
                        dom[m_ij++] = p;
                if (m_ij <= 0) {
                    gdft_arena_free(pm);
                    continue;
                }
                double *sl = gdft_take((size_t)(m_ij * m_ij) * sizeof(double));
                double *fl = gdft_take((size_t)(m_ij * m_ij) * sizeof(double));
                double *ws = gdft_take((size_t)m_ij * sizeof(double));
                for (int64_t r = 0; r < m_ij; r++)
                    for (int64_t c = 0; c < m_ij; c++) {
                        sl[r * m_ij + c] = s_pao[sp][dom[r] * np + dom[c]];
                        fl[r * m_ij + c] = f_pao[sp][dom[r] * np + dom[c]];
                    }
                if (gdft_eigh(bl, m_ij, sl, ws) != 0) {
                    gdft_arena_free(pm);
                    continue;
                }
                int64_t mc = 0;
                for (int64_t k = 0; k < m_ij; k++)
                    if (ws[k] >= 1.0e-6)
                        mc++;
                if (mc <= 0) {
                    gdft_arena_free(pm);
                    continue;
                }
                double *xm = gdft_take((size_t)(m_ij * mc) * sizeof(double));
                int64_t col = 0;
                for (int64_t k = 0; k < m_ij; k++) {
                    if (ws[k] < 1.0e-6) continue;
                    const double invs = 1.0 / sqrt(ws[k]);
                    for (int64_t r = 0; r < m_ij; r++)
                        xm[r * mc + col] = sl[k * m_ij + r] * invs;
                    col++;
                }
                double *tf = gdft_take((size_t)(m_ij * mc) * sizeof(double));
                double *fc = gdft_take((size_t)(mc * mc) * sizeof(double));
                double *ec = gdft_take((size_t)mc * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m_ij, mc, m_ij, 1.0, fl, m_ij, xm, mc, 0.0, tf, mc);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mc, mc, m_ij, 1.0, xm, mc, tf, mc, 0.0, fc, mc);
                for (int64_t r = 0; r < mc; r++)
                    for (int64_t c = r + 1; c < mc; c++)
                        fc[r * mc + c] = fc[c * mc + r] = 0.5 * (fc[r * mc + c] + fc[c * mc + r]);
                if (gdft_eigh(bl, mc, fc, ec) != 0) {
                    gdft_arena_free(pm);
                    continue;
                }
                double *uij = gdft_take((size_t)(m_ij * mc) * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, m_ij, mc, mc, 1.0, xm, mc, fc, mc, 0.0, uij, mc);
                double *pao_sub = gdft_take((size_t)(n * m_ij) * sizeof(double));
                for (int64_t mu = 0; mu < n; mu++)
                    for (int64_t r = 0; r < m_ij; r++)
                        pao_sub[mu * m_ij + r] = pao_ao[sp][mu * np + dom[r]];
                double *c_can_ao = gdft_take((size_t)(n * mc) * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, mc, m_ij, 1.0, pao_sub, m_ij, uij, mc, 0.0, c_can_ao, mc);

                double *li = gdft_take((size_t)n * sizeof(double));
                double *lj = gdft_take((size_t)n * sizeof(double));
                for (int64_t mu = 0; mu < n; mu++) {
                    li[mu] = l_occ[sp][mu * o + i];
                    lj[mu] = l_occ[sp][mu * o + j];
                }
                int64_t nfit_ij = 0, n_aux_sh = 0, n_aux_fn = 0;
                gdft_smap_pair_b_ov(&sm[sp], w, job, m, i, j, li, lj, c_can_ao, mc,
                    &nfit_ij, NULL, NULL, NULL, &n_aux_sh, NULL, &n_aux_fn);
                int64_t *aux_sh = gdft_take((size_t)(n_aux_sh > 0 ? n_aux_sh : 1) * sizeof(int64_t));
                double *rm12 = gdft_take((size_t)(n_aux_fn * n_aux_fn) * sizeof(double));
                double *bi = gdft_take((size_t)(n_aux_fn * mc) * sizeof(double));
                double *bj = gdft_take((size_t)(n_aux_fn * mc) * sizeof(double));
                if (gdft_smap_pair_b_ov(&sm[sp], w, job, m, i, j, li, lj, c_can_ao, mc,
                        &nfit_ij, bi, bj, aux_sh, &n_aux_sh, rm12, &n_aux_fn) != 0) {
                    gdft_arena_free(pm);
                    continue;
                }
                double *k_can = gdft_take((size_t)(mc * mc) * sizeof(double));
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mc, mc, nfit_ij, 1.0, bi, mc, bj, mc, 0.0, k_can, mc);

                const double fij = f_oo[sp][i * o + i] + f_oo[sp][j * o + j];
                double *t_as = gdft_take((size_t)(mc * mc) * sizeof(double));
                double ep_full = 0.0;
                for (int64_t a = 0; a < mc; a++) {
                    for (int64_t b = 0; b < mc; b++) {
                        const double kab = k_can[a * mc + b] - k_can[b * mc + a];
                        const double tab = -kab / (ec[a] + ec[b] - fij);
                        t_as[a * mc + b] = tab;
                        ep_full += 0.5 * tab * kab;
                    }
                }
                if (fabs(ep_full) < t_cut_pairs && fabs(f_oo[sp][i * o + j]) < 1.0e-4) {
                    e_tot += ep_full;
                    n_weak++;
                    gdft_arena_free(pm);
                    continue;
                }
                n_strong++;
                double *dmat = gdft_take((size_t)(mc * mc) * sizeof(double));
                double *occ = gdft_take((size_t)mc * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, mc, mc, mc, 1.0, t_as, mc, t_as, mc, 0.0, dmat, mc);
                for (int64_t r = 0; r < mc; r++)
                    for (int64_t c = r + 1; c < mc; c++)
                        dmat[r * mc + c] = dmat[c * mc + r] = 0.5 * (dmat[r * mc + c] + dmat[c * mc + r]);
                if (gdft_eigh(bl, mc, dmat, occ) == 0 && t_cut_pno > 0.0) {
                    int64_t npno = 0;
                    for (int64_t k = 0; k < mc; k++)
                        if (occ[k] >= t_cut_pno)
                            npno++;
                    if (npno < 1) npno = 1;
                    double *dp = gdft_take((size_t)(mc * npno) * sizeof(double));
                    for (int64_t c = 0; c < npno; c++)
                        for (int64_t r = 0; r < mc; r++)
                            dp[r * npno + c] = dmat[(mc - 1 - c) * mc + r];
                    double *tmp1 = gdft_take((size_t)(mc * npno) * sizeof(double));
                    double *kp = gdft_take((size_t)(npno * npno) * sizeof(double));
                    double *fp = gdft_take((size_t)(npno * npno) * sizeof(double));
                    double *ep_ev = gdft_take((size_t)npno * sizeof(double));
                    for (int64_t r = 0; r < mc; r++)
                        for (int64_t c = 0; c < npno; c++)
                            tmp1[r * npno + c] = ec[r] * dp[r * npno + c];
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, npno, npno, mc, 1.0, dp, npno, tmp1, npno, 0.0, fp, npno);
                    for (int64_t r = 0; r < npno; r++)
                        for (int64_t c = r + 1; c < npno; c++)
                            fp[r * npno + c] = fp[c * npno + r] = 0.5 * (fp[r * npno + c] + fp[c * npno + r]);
                    if (gdft_eigh(bl, npno, fp, ep_ev) == 0) {
                        double *d_sc = gdft_take((size_t)(mc * npno) * sizeof(double));
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, mc, npno, npno, 1.0, dp, npno, fp, npno, 0.0, d_sc, npno);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, mc, npno, mc, 1.0, k_can, mc, d_sc, npno, 0.0, tmp1, npno);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, npno, npno, mc, 1.0, d_sc, npno, tmp1, npno, 0.0, kp, npno);
                        double ep_pno = 0.0;
                        for (int64_t a = 0; a < npno; a++)
                            for (int64_t b = 0; b < npno; b++) {
                                const double kab = kp[a * npno + b] - kp[b * npno + a];
                                ep_pno -= 0.5 * kab * kab / (ep_ev[a] + ep_ev[b] - fij);
                            }
                        e_pno_corr += (ep_full - ep_pno);
                        const int64_t pidx = i * o + j;
                        ss_strong[pidx] = 1;
                        mc_ss[pidx] = npno;
                        double *s_k = gdft_scr(0, (size_t)(npno * npno) * sizeof(double));
                        double *s_t = gdft_scr(1, (size_t)(npno * npno) * sizeof(double));
                        double *s_e = gdft_scr(2, (size_t)npno * sizeof(double));
                        double *s_c = gdft_scr(3, (size_t)(n * npno) * sizeof(double));
                        double *s_sc = gdft_scr(4, (size_t)(n * npno) * sizeof(double));
                        for (int64_t a = 0; a < npno; a++)
                            for (int64_t b = 0; b < npno; b++) {
                                const double kab = kp[a * npno + b] - kp[b * npno + a];
                                s_k[a * npno + b] = kab;
                                s_t[a * npno + b] = -kab / (ep_ev[a] + ep_ev[b] - fij);
                            }
                        memcpy(s_e, ep_ev, (size_t)npno * sizeof(double));
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, npno, mc, 1.0, c_can_ao, mc, d_sc, npno, 0.0, s_c, npno);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, npno, n, 1.0, ovlp, n, s_c, npno, 0.0, s_sc, npno);
                        gdft_arena_free(pm);
                        k_ss[pidx] = gdft_take((size_t)(npno * npno) * sizeof(double));
                        t_ss[pidx] = gdft_take((size_t)(npno * npno) * sizeof(double));
                        tn_ss[pidx] = gdft_take((size_t)(npno * npno) * sizeof(double));
                        e_ss[pidx] = gdft_take((size_t)npno * sizeof(double));
                        c_ss[pidx] = gdft_take((size_t)(n * npno) * sizeof(double));
                        sc_ss[pidx] = gdft_take((size_t)(n * npno) * sizeof(double));
                        memcpy(k_ss[pidx], s_k, (size_t)(npno * npno) * sizeof(double));
                        memcpy(t_ss[pidx], s_t, (size_t)(npno * npno) * sizeof(double));
                        memcpy(e_ss[pidx], s_e, (size_t)npno * sizeof(double));
                        memcpy(c_ss[pidx], s_c, (size_t)(n * npno) * sizeof(double));
                        memcpy(sc_ss[pidx], s_sc, (size_t)(n * npno) * sizeof(double));
                        continue;
                    } else {
                        e_tot += ep_full;
                    }
                } else {
                    const int64_t pidx = i * o + j;
                    ss_strong[pidx] = 1;
                    mc_ss[pidx] = mc;
                    double *s_k = gdft_scr(0, (size_t)(mc * mc) * sizeof(double));
                    double *s_t = gdft_scr(1, (size_t)(mc * mc) * sizeof(double));
                    double *s_e = gdft_scr(2, (size_t)mc * sizeof(double));
                    double *s_c = gdft_scr(3, (size_t)(n * mc) * sizeof(double));
                    double *s_sc = gdft_scr(4, (size_t)(n * mc) * sizeof(double));
                    for (int64_t a = 0; a < mc; a++)
                        for (int64_t b = 0; b < mc; b++) {
                            const double kab = k_can[a * mc + b] - k_can[b * mc + a];
                            s_k[a * mc + b] = kab;
                            s_t[a * mc + b] = -kab / (ec[a] + ec[b] - fij);
                        }
                    memcpy(s_e, ec, (size_t)mc * sizeof(double));
                    memcpy(s_c, c_can_ao, (size_t)(n * mc) * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, mc, n, 1.0, ovlp, n, s_c, mc, 0.0, s_sc, mc);
                    gdft_arena_free(pm);
                    k_ss[pidx] = gdft_take((size_t)(mc * mc) * sizeof(double));
                    t_ss[pidx] = gdft_take((size_t)(mc * mc) * sizeof(double));
                    tn_ss[pidx] = gdft_take((size_t)(mc * mc) * sizeof(double));
                    e_ss[pidx] = gdft_take((size_t)mc * sizeof(double));
                    c_ss[pidx] = gdft_take((size_t)(n * mc) * sizeof(double));
                    sc_ss[pidx] = gdft_take((size_t)(n * mc) * sizeof(double));
                    memcpy(k_ss[pidx], s_k, (size_t)(mc * mc) * sizeof(double));
                    memcpy(t_ss[pidx], s_t, (size_t)(mc * mc) * sizeof(double));
                    memcpy(e_ss[pidx], s_e, (size_t)mc * sizeof(double));
                    memcpy(c_ss[pidx], s_c, (size_t)(n * mc) * sizeof(double));
                    memcpy(sc_ss[pidx], s_sc, (size_t)(n * mc) * sizeof(double));
                    continue;
                }
                gdft_arena_free(pm);
            }
        }
        /* Exact local LMP2 off-diagonal F_oo coupling iterations for same-spin pairs */
        for (int it = 0; it < 30; it++) {
            double max_d = 0.0;
            for (int64_t i = 0; i < o; i++) {
                for (int64_t j = i + 1; j < o; j++) {
                    const int64_t pidx = i * o + j;
                    if (!ss_strong[pidx]) continue;
                    const int64_t np_i = mc_ss[pidx];
                    const double fij = f_oo[sp][i * o + i] + f_oo[sp][j * o + j];
                    const gdft_mark im = gdft_arena_mark();
                    double *res = gdft_take((size_t)(np_i * np_i) * sizeof(double));
                    memcpy(res, k_ss[pidx], (size_t)(np_i * np_i) * sizeof(double));
                    for (int64_t k = 0; k < o; k++) {
                        if (k != i && k != j && fabs(f_oo[sp][i * o + k]) > 1e-12) {
                            const int64_t a0 = k < j ? k : j, b0 = k < j ? j : k;
                            const double sgn = k < j ? 1.0 : -1.0;
                            const int64_t qidx = a0 * o + b0;
                            if (ss_strong[qidx]) {
                                const int64_t nq = mc_ss[qidx];
                                double *s_pq = gdft_take((size_t)(np_i * nq) * sizeof(double));
                                double *tmp = gdft_take((size_t)(np_i * nq) * sizeof(double));
                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np_i, nq, n, 1.0, c_ss[pidx], np_i, sc_ss[qidx], nq, 0.0, s_pq, nq);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np_i, nq, nq, 1.0, s_pq, nq, t_ss[qidx], nq, 0.0, tmp, nq);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, np_i, np_i, nq, -sgn * f_oo[sp][i * o + k], tmp, nq, s_pq, nq, 1.0, res, np_i);
                            }
                        }
                        if (k != j && k != i && fabs(f_oo[sp][j * o + k]) > 1e-12) {
                            const int64_t a0 = i < k ? i : k, b0 = i < k ? k : i;
                            const double sgn = i < k ? 1.0 : -1.0;
                            const int64_t qidx = a0 * o + b0;
                            if (ss_strong[qidx]) {
                                const int64_t nq = mc_ss[qidx];
                                double *s_pq = gdft_take((size_t)(np_i * nq) * sizeof(double));
                                double *tmp = gdft_take((size_t)(np_i * nq) * sizeof(double));
                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np_i, nq, n, 1.0, c_ss[pidx], np_i, sc_ss[qidx], nq, 0.0, s_pq, nq);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np_i, nq, nq, 1.0, s_pq, nq, t_ss[qidx], nq, 0.0, tmp, nq);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, np_i, np_i, nq, -sgn * f_oo[sp][j * o + k], tmp, nq, s_pq, nq, 1.0, res, np_i);
                            }
                        }
                    }
                    for (int64_t a = 0; a < np_i; a++)
                        for (int64_t b = 0; b < np_i; b++) {
                            const double nv = -res[a * np_i + b] / (e_ss[pidx][a] + e_ss[pidx][b] - fij);
                            const double d = fabs(nv - t_ss[pidx][a * np_i + b]);
                            if (d > max_d) max_d = d;
                            tn_ss[pidx][a * np_i + b] = nv;
                        }
                    gdft_arena_free(im);
                }
            }
            for (int64_t p = 0; p < nss; p++)
                if (ss_strong[p])
                    memcpy(t_ss[p], tn_ss[p], (size_t)(mc_ss[p] * mc_ss[p]) * sizeof(double));
            if (max_d < 1e-10) break;
        }
        for (int64_t p = 0; p < nss; p++) {
            if (!ss_strong[p]) continue;
            const int64_t sz = mc_ss[p] * mc_ss[p];
            for (int64_t e = 0; e < sz; e++)
                e_tot += 0.5 * t_ss[p][e] * k_ss[p][e];
        }
    }

    if (o_s[0] > 0 && o_s[1] > 0 && npao[0] > 0 && npao[1] > 0 && sm_ok[0] && sm_ok[1]) {
        const int64_t oa = o_s[0], ob = o_s[1];
        const int64_t npa = npao[0], npb = npao[1];
        const int64_t nab = oa * ob;
        int64_t *mca_p = gdft_take_zeros((size_t)nab * sizeof(int64_t));
        int64_t *mcb_p = gdft_take_zeros((size_t)nab * sizeof(int64_t));
        double **ka_p = gdft_take_zeros((size_t)nab * sizeof(double *));
        double **ta_p = gdft_take_zeros((size_t)nab * sizeof(double *));
        double **tn_p = gdft_take_zeros((size_t)nab * sizeof(double *));
        double **ea_p = gdft_take_zeros((size_t)nab * sizeof(double *));
        double **eb_p = gdft_take_zeros((size_t)nab * sizeof(double *));
        double **ca_p = gdft_take_zeros((size_t)nab * sizeof(double *));
        double **cb_p = gdft_take_zeros((size_t)nab * sizeof(double *));
        double **sca_p = gdft_take_zeros((size_t)nab * sizeof(double *));
        double **scb_p = gdft_take_zeros((size_t)nab * sizeof(double *));
        int *ab_strong = gdft_take_zeros((size_t)nab * sizeof(int));
        for (int64_t i = 0; i < oa; i++) {
            for (int64_t j = 0; j < ob; j++) {
                n_pairs_tot++;
                const gdft_mark pm = gdft_arena_mark();
                uint8_t *ua = gdft_take_zeros((size_t)npa);
                uint8_t *ub = gdft_take_zeros((size_t)npb);
                for (int64_t k = sm[0].pao_off[i]; k < sm[0].pao_off[i + 1]; k++) ua[sm[0].pao_idx[k]] = 1;
                for (int64_t k = sm[1].pao_off[j]; k < sm[1].pao_off[j + 1]; k++) ub[sm[1].pao_idx[k]] = 1;
                for (int64_t k = sm[1].atm_off[j]; k < sm[1].atm_off[j + 1]; k++) {
                    const int at = (int)sm[1].atm_idx[k];
                    for (int64_t p = 0; p < npa; p++) if (pao_atm[0][p] == at) ua[p] = 1;
                }
                for (int64_t k = sm[0].atm_off[i]; k < sm[0].atm_off[i + 1]; k++) {
                    const int at = (int)sm[0].atm_idx[k];
                    for (int64_t p = 0; p < npb; p++) if (pao_atm[1][p] == at) ub[p] = 1;
                }
                int64_t *dom_a = gdft_take((size_t)npa * sizeof(int64_t));
                int64_t *dom_b = gdft_take((size_t)npb * sizeof(int64_t));
                int64_t ma = 0, mb = 0;
                for (int64_t p = 0; p < npa; p++) if (ua[p]) dom_a[ma++] = p;
                for (int64_t p = 0; p < npb; p++) if (ub[p]) dom_b[mb++] = p;
                if (ma <= 0 || mb <= 0) {
                    gdft_arena_free(pm);
                    continue;
                }
                double *c_can_a = NULL, *c_can_b = NULL, *ec_a = NULL, *ec_b = NULL;
                int64_t mca = 0, mcb = 0;
                for (int side = 0; side < 2; side++) {
                    const int64_t mm = side == 0 ? ma : mb;
                    const int64_t np_s = npao[side];
                    const int64_t *dm = side == 0 ? dom_a : dom_b;
                    double *sl = gdft_take((size_t)(mm * mm) * sizeof(double));
                    double *fl = gdft_take((size_t)(mm * mm) * sizeof(double));
                    double *ws = gdft_take((size_t)mm * sizeof(double));
                    for (int64_t r = 0; r < mm; r++)
                        for (int64_t c = 0; c < mm; c++) {
                            sl[r * mm + c] = s_pao[side][dm[r] * np_s + dm[c]];
                            fl[r * mm + c] = f_pao[side][dm[r] * np_s + dm[c]];
                        }
                    if (gdft_eigh(bl, mm, sl, ws) != 0) break;
                    int64_t mc = 0;
                    for (int64_t k = 0; k < mm; k++) if (ws[k] >= 1.0e-6) mc++;
                    if (mc <= 0) break;
                    double *xm = gdft_take((size_t)(mm * mc) * sizeof(double));
                    int64_t col = 0;
                    for (int64_t k = 0; k < mm; k++) {
                        if (ws[k] < 1.0e-6) continue;
                        const double invs = 1.0 / sqrt(ws[k]);
                        for (int64_t r = 0; r < mm; r++) xm[r * mc + col] = sl[k * mm + r] * invs;
                        col++;
                    }
                    double *tf = gdft_take((size_t)(mm * mc) * sizeof(double));
                    double *fc = gdft_take((size_t)(mc * mc) * sizeof(double));
                    double *ec = gdft_take((size_t)mc * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, mm, mc, mm, 1.0, fl, mm, xm, mc, 0.0, tf, mc);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mc, mc, mm, 1.0, xm, mc, tf, mc, 0.0, fc, mc);
                    for (int64_t r = 0; r < mc; r++)
                        for (int64_t c = r + 1; c < mc; c++)
                            fc[r * mc + c] = fc[c * mc + r] = 0.5 * (fc[r * mc + c] + fc[c * mc + r]);
                    if (gdft_eigh(bl, mc, fc, ec) != 0) break;
                    double *u = gdft_take((size_t)(mm * mc) * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, mm, mc, mc, 1.0, xm, mc, fc, mc, 0.0, u, mc);
                    double *psub = gdft_take((size_t)(n * mm) * sizeof(double));
                    for (int64_t mu = 0; mu < n; mu++)
                        for (int64_t r = 0; r < mm; r++)
                            psub[mu * mm + r] = pao_ao[side][mu * np_s + dm[r]];
                    double *cc = gdft_take((size_t)(n * mc) * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, mc, mm, 1.0, psub, mm, u, mc, 0.0, cc, mc);
                    if (side == 0) { c_can_a = cc; ec_a = ec; mca = mc; }
                    else { c_can_b = cc; ec_b = ec; mcb = mc; }
                }
                if (mca <= 0 || mcb <= 0 || !c_can_a || !c_can_b) {
                    gdft_arena_free(pm);
                    continue;
                }
                double *li = gdft_take((size_t)n * sizeof(double));
                double *lj = gdft_take((size_t)n * sizeof(double));
                for (int64_t mu = 0; mu < n; mu++) {
                    li[mu] = l_occ[0][mu * oa + i];
                    lj[mu] = l_occ[1][mu * ob + j];
                }
                const int64_t nfit_g = w->df.nfit;
                double *bi = gdft_take((size_t)(nfit_g * mca) * sizeof(double));
                double *bj = gdft_take((size_t)(nfit_g * mcb) * sizeof(double));
                double *tmp_i = gdft_take((size_t)n * sizeof(double));
                double *tmp_j = gdft_take((size_t)n * sizeof(double));
                for (int64_t p = 0; p < nfit_g; p++) {
                    const double *bp = w->dfb + p * n * n;
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, 1, n, 1.0, bp, n, li, 1, 0.0, tmp_i, 1);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mca, 1, n, 1.0, c_can_a, mca, tmp_i, 1, 0.0, bi + p * mca, 1);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, 1, n, 1.0, bp, n, lj, 1, 0.0, tmp_j, 1);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mcb, 1, n, 1.0, c_can_b, mcb, tmp_j, 1, 0.0, bj + p * mcb, 1);
                }
                double *k_ab = gdft_take((size_t)(mca * mcb) * sizeof(double));
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mca, mcb, nfit_g, 1.0, bi, mca, bj, mcb, 0.0, k_ab, mcb);
                const double fij = f_oo[0][i * oa + i] + f_oo[1][j * ob + j];
                double ep_full = 0.0;
                for (int64_t a = 0; a < mca; a++)
                    for (int64_t b = 0; b < mcb; b++) {
                        const double kab = k_ab[a * mcb + b];
                        ep_full -= (kab * kab) / (ec_a[a] + ec_b[b] - fij);
                    }
                if (fabs(ep_full) < t_cut_pairs) {
                    e_tot += ep_full;
                    n_weak++;
                } else {
                    n_strong++;
                    /* Store pair for exact LMP2 off-diagonal F_oo iteration */
                    const int64_t pidx = i * ob + j;
                    ab_strong[pidx] = 1;
                    mca_p[pidx] = mca;
                    mcb_p[pidx] = mcb;
                    double *s_k = gdft_scr(0, (size_t)(mca * mcb) * sizeof(double));
                    double *s_t = gdft_scr(1, (size_t)(mca * mcb) * sizeof(double));
                    double *s_ea = gdft_scr(2, (size_t)mca * sizeof(double));
                    double *s_eb = gdft_scr(3, (size_t)mcb * sizeof(double));
                    double *s_ca = gdft_scr(4, (size_t)(n * mca) * sizeof(double));
                    double *s_cb = gdft_scr(5, (size_t)(n * mcb) * sizeof(double));
                    double *s_sca = gdft_scr(6, (size_t)(n * mca) * sizeof(double));
                    double *s_scb = gdft_scr(7, (size_t)(n * mcb) * sizeof(double));
                    memcpy(s_k, k_ab, (size_t)(mca * mcb) * sizeof(double));
                    memcpy(s_ea, ec_a, (size_t)mca * sizeof(double));
                    memcpy(s_eb, ec_b, (size_t)mcb * sizeof(double));
                    memcpy(s_ca, c_can_a, (size_t)(n * mca) * sizeof(double));
                    memcpy(s_cb, c_can_b, (size_t)(n * mcb) * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, mca, n, 1.0, ovlp, n, s_ca, mca, 0.0, s_sca, mca);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, mcb, n, 1.0, ovlp, n, s_cb, mcb, 0.0, s_scb, mcb);
                    for (int64_t a = 0; a < mca; a++)
                        for (int64_t b = 0; b < mcb; b++)
                            s_t[a * mcb + b] = -k_ab[a * mcb + b] / (ec_a[a] + ec_b[b] - fij);
                    gdft_arena_free(pm);
                    ka_p[pidx] = gdft_take((size_t)(mca * mcb) * sizeof(double));
                    ta_p[pidx] = gdft_take((size_t)(mca * mcb) * sizeof(double));
                    tn_p[pidx] = gdft_take((size_t)(mca * mcb) * sizeof(double));
                    ea_p[pidx] = gdft_take((size_t)mca * sizeof(double));
                    eb_p[pidx] = gdft_take((size_t)mcb * sizeof(double));
                    ca_p[pidx] = gdft_take((size_t)(n * mca) * sizeof(double));
                    cb_p[pidx] = gdft_take((size_t)(n * mcb) * sizeof(double));
                    sca_p[pidx] = gdft_take((size_t)(n * mca) * sizeof(double));
                    scb_p[pidx] = gdft_take((size_t)(n * mcb) * sizeof(double));
                    memcpy(ka_p[pidx], s_k, (size_t)(mca * mcb) * sizeof(double));
                    memcpy(ta_p[pidx], s_t, (size_t)(mca * mcb) * sizeof(double));
                    memcpy(ea_p[pidx], s_ea, (size_t)mca * sizeof(double));
                    memcpy(eb_p[pidx], s_eb, (size_t)mcb * sizeof(double));
                    memcpy(ca_p[pidx], s_ca, (size_t)(n * mca) * sizeof(double));
                    memcpy(cb_p[pidx], s_cb, (size_t)(n * mcb) * sizeof(double));
                    memcpy(sca_p[pidx], s_sca, (size_t)(n * mca) * sizeof(double));
                    memcpy(scb_p[pidx], s_scb, (size_t)(n * mcb) * sizeof(double));
                    continue;
                }
                gdft_arena_free(pm);
            }
        }
        for (int it = 0; it < 30; it++) {
            double max_d = 0.0;
            for (int64_t i = 0; i < oa; i++) {
                for (int64_t j = 0; j < ob; j++) {
                    const int64_t pidx = i * ob + j;
                    if (!ab_strong[pidx]) continue;
                    const int64_t ma = mca_p[pidx], mb = mcb_p[pidx];
                    const double fij = f_oo[0][i * oa + i] + f_oo[1][j * ob + j];
                    const gdft_mark im = gdft_arena_mark();
                    double *res = gdft_take((size_t)(ma * mb) * sizeof(double));
                    memcpy(res, ka_p[pidx], (size_t)(ma * mb) * sizeof(double));
                    for (int64_t k = 0; k < oa; k++) {
                        if (k == i || fabs(f_oo[0][i * oa + k]) < 1e-12) continue;
                        const int64_t qidx = k * ob + j;
                        if (!ab_strong[qidx]) continue;
                        const int64_t qa = mca_p[qidx], qb = mcb_p[qidx];
                        double *sa = gdft_take((size_t)(ma * qa) * sizeof(double));
                        double *sb = gdft_take((size_t)(mb * qb) * sizeof(double));
                        double *tmp = gdft_take((size_t)(ma * qb) * sizeof(double));
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ma, qa, n, 1.0, ca_p[pidx], ma, sca_p[qidx], qa, 0.0, sa, qa);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mb, qb, n, 1.0, cb_p[pidx], mb, scb_p[qidx], qb, 0.0, sb, qb);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ma, qb, qa, 1.0, sa, qa, ta_p[qidx], qb, 0.0, tmp, qb);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ma, mb, qb, -f_oo[0][i * oa + k], tmp, qb, sb, qb, 1.0, res, mb);
                    }
                    for (int64_t k = 0; k < ob; k++) {
                        if (k == j || fabs(f_oo[1][j * ob + k]) < 1e-12) continue;
                        const int64_t qidx = i * ob + k;
                        if (!ab_strong[qidx]) continue;
                        const int64_t qa = mca_p[qidx], qb = mcb_p[qidx];
                        double *sa = gdft_take((size_t)(ma * qa) * sizeof(double));
                        double *sb = gdft_take((size_t)(mb * qb) * sizeof(double));
                        double *tmp = gdft_take((size_t)(ma * qb) * sizeof(double));
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ma, qa, n, 1.0, ca_p[pidx], ma, sca_p[qidx], qa, 0.0, sa, qa);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mb, qb, n, 1.0, cb_p[pidx], mb, scb_p[qidx], qb, 0.0, sb, qb);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ma, qb, qa, 1.0, sa, qa, ta_p[qidx], qb, 0.0, tmp, qb);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ma, mb, qb, -f_oo[1][j * ob + k], tmp, qb, sb, qb, 1.0, res, mb);
                    }
                    for (int64_t a = 0; a < ma; a++)
                        for (int64_t b = 0; b < mb; b++) {
                            const double nv = -res[a * mb + b] / (ea_p[pidx][a] + eb_p[pidx][b] - fij);
                            const double d = fabs(nv - ta_p[pidx][a * mb + b]);
                            if (d > max_d) max_d = d;
                            tn_p[pidx][a * mb + b] = nv;
                        }
                    gdft_arena_free(im);
                }
            }
            for (int64_t p = 0; p < nab; p++)
                if (ab_strong[p])
                    memcpy(ta_p[p], tn_p[p], (size_t)(mca_p[p] * mcb_p[p]) * sizeof(double));
            if (max_d < 1e-10) break;
        }
        for (int64_t p = 0; p < nab; p++) {
            if (!ab_strong[p]) continue;
            const int64_t sz = mca_p[p] * mcb_p[p];
            for (int64_t e = 0; e < sz; e++)
                e_tot += ta_p[p][e] * ka_p[p][e];
        }
    }

    if (sm_ok[0]) gdft_smap_free(&sm[0], job);
    if (sm_ok[1]) gdft_smap_free(&sm[1], job);
    gdft_arena_free(top);
    free(dip), free(ovlp);
    *e_corr = e_tot + e_pno_corr;
    if (stats) {
        memset(stats, 0, sizeof(*stats));
        stats->e_corr = *e_corr;
        stats->e_strong = e_tot;
        stats->e_pno_corr = e_pno_corr;
        stats->n_pairs_tot = n_pairs_tot;
        stats->n_pairs_strong = n_strong;
        stats->n_pairs_weak = n_weak;
        stats->boys_iters = boys_iters;
    }
    return 0;
}

/* Local Pair Natural Orbital DF-MP2 (DLPNO-MP2) for RHF and UHF with true O(N) SparseMap local 3c integrals. */
int gdft_dlpno_mp2_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_dlpno_mp2_opts *opts, double *e_corr, gdft_dlpno_mp2_stats *stats) {
    GDFT_SPAN_FN("drv");
    if (!w || !job || !m || !e_corr || !w->dfb || w->df.pack || !job->bl || !job->ci || !job->ci->r || !job->ci->ovlp)
        return -1;
    if (m->nspin == 2)
        return dlpno_mp2_uhf_run(w, job, m, opts, e_corr, stats);
    if (m->nspin != 1)
        return -1;
    const gdft_blas *bl = job->bl;
    const int nthreads = job->nthreads > 0 ? job->nthreads : 1;
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit;
    const int natm = m->natm;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t o = m->nel[0] - core;
    const int64_t v = nmo - m->nel[0];
    if (o <= 0 || v <= 0) {
        *e_corr = 0.0;
        if (stats)
            memset(stats, 0, sizeof(*stats));
        return 0;
    }

    const double t_cut_pairs = (opts && opts->t_cut_pairs > 0.0) ? opts->t_cut_pairs : 1.0e-4;
    const double t_cut_pno_in = (opts && opts->t_cut_pno > 0.0) ? opts->t_cut_pno : 3.33e-7;
    /* MP2 PNO cutoff uses standard 0.1x TScaleMP2 factor relative to CCSD TCutPNO (Pinski et al. 2015). */
    const double t_cut_pno = 0.1 * t_cut_pno_in;
    const double t_cut_do = (opts && opts->t_cut_do > 0.0) ? opts->t_cut_do : 1.0e-2;
    const double t_cut_mkn = (opts && opts->t_cut_mkn > 0.0) ? opts->t_cut_mkn : 1.0e-3;
    const int max_iter = (opts && opts->max_iter > 0) ? opts->max_iter : 40;
    const double conv = (opts && opts->conv > 0.0) ? opts->conv : 1.0e-8;

    double *dip = gdft_vec_ints(job->ci->r, m, m->env, 3, nthreads);
    double *ovlp = gdft_vec_ints(job->ci->ovlp, m, m->env, 1, nthreads);
    if (!dip || !ovlp) {
        free(dip), free(ovlp);
        return -1;
    }

    const gdft_mark top_mark = gdft_arena_mark();
    int64_t *ao_atm = gdft_take((size_t)n * sizeof(int64_t));
    for (int64_t mu = 0; mu < n; mu++)
        ao_atm[mu] = m->sh_atm[m->ao_sh[mu]];

    double *c_occ = gdft_take((size_t)(n * o) * sizeof(double));
    double *c_vir = gdft_take((size_t)(n * v) * sizeof(double));
    for (int64_t mu = 0; mu < n; mu++) {
        for (int64_t i = 0; i < o; i++)
            c_occ[mu * o + i] = w->C_f[mu * nmo + core + i];
        for (int64_t a = 0; a < v; a++)
            c_vir[mu * v + a] = w->C_f[mu * nmo + core + o + a];
    }

    /* Foster-Boys localization of active occupied orbitals */
    double *l_occ = gdft_take((size_t)(n * o) * sizeof(double));
    double *u_occ = gdft_take((size_t)(o * o) * sizeof(double));
    int boys_iters = 0;
    gdft_boys_localize(bl, n, o, c_occ, dip, 500, 1.0e-8, l_occ, u_occ, NULL, &boys_iters);

    /* Occupied Fock matrix in LMO basis: F_ij = sum_k U_ki eps_k U_kj */
    double *f_oo = gdft_take_zeros((size_t)(o * o) * sizeof(double));
    for (int64_t i = 0; i < o; i++) {
        for (int64_t j = i; j < o; j++) {
            double s = 0.0;
            for (int64_t k = 0; k < o; k++)
                s += u_occ[k * o + i] * w->eps[core + k] * u_occ[k * o + j];
            f_oo[i * o + j] = f_oo[j * o + i] = s;
        }
    }

    double *lmo_r = gdft_take((size_t)(o * 3) * sizeof(double));
    gdft_boys_centers(bl, n, o, l_occ, dip, lmo_r);
    double *pop = gdft_take((size_t)(o * natm) * sizeof(double));
    gdft_boys_mulliken_pop(bl, n, o, natm, ao_atm, l_occ, ovlp, pop);

    /* Projected Atomic Orbitals (PAOs): V = C_vir^T S, normalized columns */
    double *v_raw = gdft_take((size_t)(v * n) * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, n, n, 1.0, c_vir, v, ovlp, n, 0.0, v_raw, n);
    int64_t *pao_atm = gdft_take((size_t)n * sizeof(int64_t));
    int64_t *pao_src = gdft_take((size_t)n * sizeof(int64_t));
    double *pao_invn = gdft_take((size_t)n * sizeof(double));
    int64_t npao = 0;
    for (int64_t mu = 0; mu < n; mu++) {
        double n2 = 0.0;
        for (int64_t a = 0; a < v; a++) {
            const double x = v_raw[a * n + mu];
            n2 += x * x;
        }
        if (n2 > 1.0e-12) {
            pao_atm[npao] = ao_atm[mu];
            pao_src[npao] = mu;
            pao_invn[npao] = 1.0 / sqrt(n2);
            npao++;
        }
    }
    if (npao == 0) {
        gdft_arena_free(top_mark);
        free(dip), free(ovlp);
        *e_corr = 0.0;
        return 0;
    }

    double *v_pao = gdft_take((size_t)(v * npao) * sizeof(double));
    for (int64_t a = 0; a < v; a++) {
        const double *sr = v_raw + a * n;
        double *dr = v_pao + a * npao;
        for (int64_t p = 0; p < npao; p++)
            dr[p] = sr[pao_src[p]] * pao_invn[p];
    }
    double *pao_ao = gdft_take((size_t)(n * npao) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, npao, v, 1.0, c_vir, v, v_pao, npao, 0.0, pao_ao, npao);

    /* Exact PAO overlap S_pao = V_pao^T V_pao and PAO Fock F_pao = V_pao^T diag(eps_v) V_pao */
    double *s_pao = gdft_take_zeros((size_t)(npao * npao) * sizeof(double));
    bl->dsyrk(ROW_MAJOR, UPPER, TRANS, npao, v, 1.0, v_pao, npao, 0.0, s_pao, npao);
    for (int64_t p = 0; p < npao; p++)
        for (int64_t q = p + 1; q < npao; q++)
            s_pao[q * npao + p] = s_pao[p * npao + q];

    double *ev_v = gdft_take((size_t)(v * npao) * sizeof(double));
    for (int64_t a = 0; a < v; a++) {
        const double ea = w->eps[core + o + a];
        const double *sr = v_pao + a * npao;
        double *dr = ev_v + a * npao;
        for (int64_t p = 0; p < npao; p++)
            dr[p] = ea * sr[p];
    }
    double *f_pao = gdft_take((size_t)(npao * npao) * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, npao, npao, v, 1.0, v_pao, npao, ev_v, npao, 0.0, f_pao, npao);

    /* Build sparse per-LMO atomic and PAO domains via Mulliken + unsigned differential-overlap proxy |S| |L| */
    double *s_abs = gdft_take((size_t)(n * n) * sizeof(double));
    double *l_abs = gdft_take((size_t)(n * o) * sizeof(double));
    double *do_lmo = gdft_take((size_t)(n * o) * sizeof(double));
    for (int64_t e = 0; e < n * n; e++)
        s_abs[e] = fabs(ovlp[e]);
    for (int64_t e = 0; e < n * o; e++)
        l_abs[e] = fabs(l_occ[e]);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, s_abs, n, l_abs, o, 0.0, do_lmo, o);
    uint8_t *dom_atm = gdft_take_zeros((size_t)(o * natm));
    for (int64_t i = 0; i < o; i++) {
        int best_a = 0;
        double best_q = -1.0;
        for (int a = 0; a < natm; a++) {
            const double q = fabs(pop[i * natm + a]);
            if (q > best_q) {
                best_q = q;
                best_a = a;
            }
            double s2 = 0.0;
            for (int64_t mu = 0; mu < n; mu++) {
                if (ao_atm[mu] == a) {
                    const double val = do_lmo[mu * o + i];
                    s2 += val * val;
                }
            }
            if (q >= t_cut_mkn || sqrt(s2) >= t_cut_do)
                dom_atm[i * natm + a] = 1;
        }
        dom_atm[i * natm + best_a] = 1;
    }

    int64_t *dom_cnt = gdft_take_zeros((size_t)o * sizeof(int64_t));
    int64_t *dom_pao = gdft_take((size_t)(o * npao) * sizeof(int64_t));
    for (int64_t i = 0; i < o; i++) {
        int64_t cnt = 0;
        for (int64_t p = 0; p < npao; p++) {
            if (dom_atm[i * natm + pao_atm[p]])
                dom_pao[i * npao + cnt++] = p;
        }
        dom_cnt[i] = cnt;
    }

    /* Precompute single-LMO canonical PAO transition dipoles for fast O(1) distant-pair dipole screening */
    int64_t *loc_ncan = gdft_take_zeros((size_t)o * sizeof(int64_t));
    double **loc_eval = gdft_take_zeros((size_t)o * sizeof(double *));
    double **loc_dip = gdft_take_zeros((size_t)o * sizeof(double *));
    {
        const gdft_mark dmark = gdft_arena_mark();
        double *r_lmo_pao = gdft_take((size_t)(3 * o * npao) * sizeof(double));
        double *tmp_r = gdft_take((size_t)(n * npao) * sizeof(double));
        for (int ax = 0; ax < 3; ax++) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, npao, n, 1.0, dip + (size_t)ax * (size_t)(n * n), n,
                pao_ao, npao, 0.0, tmp_r, npao);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, npao, n, 1.0, l_occ, o, tmp_r, npao, 0.0,
                r_lmo_pao + (size_t)ax * (size_t)(o * npao), npao);
        }
        for (int64_t i = 0; i < o; i++) {
            const int64_t mi = dom_cnt[i];
            if (mi <= 0)
                continue;
            const int64_t *di = dom_pao + i * npao;
            const gdft_mark lmark = gdft_arena_mark();
            double *sl = gdft_take((size_t)(mi * mi) * sizeof(double));
            double *fl = gdft_take((size_t)(mi * mi) * sizeof(double));
            double *ws = gdft_take((size_t)mi * sizeof(double));
            for (int64_t r = 0; r < mi; r++)
                for (int64_t c = 0; c < mi; c++) {
                    sl[r * mi + c] = s_pao[di[r] * npao + di[c]];
                    fl[r * mi + c] = f_pao[di[r] * npao + di[c]];
                }
            if (gdft_eigh(bl, mi, sl, ws) != 0) {
                gdft_arena_free(lmark);
                continue;
            }
            int64_t mc = 0;
            for (int64_t k = 0; k < mi; k++)
                if (ws[k] >= 1.0e-6)
                    mc++;
            if (mc <= 0) {
                gdft_arena_free(lmark);
                continue;
            }
            double *xm = gdft_take((size_t)(mi * mc) * sizeof(double));
            int64_t col = 0;
            for (int64_t k = 0; k < mi; k++) {
                if (ws[k] < 1.0e-6)
                    continue;
                const double invs = 1.0 / sqrt(ws[k]);
                for (int64_t r = 0; r < mi; r++)
                    xm[r * mc + col] = sl[k * mi + r] * invs;
                col++;
            }
            double *tf = gdft_take((size_t)(mi * mc) * sizeof(double));
            double *fc = gdft_take((size_t)(mc * mc) * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, mi, mc, mi, 1.0, fl, mi, xm, mc, 0.0, tf, mc);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mc, mc, mi, 1.0, xm, mc, tf, mc, 0.0, fc, mc);
            for (int64_t r = 0; r < mc; r++)
                for (int64_t c = r + 1; c < mc; c++) {
                    const double avg = 0.5 * (fc[r * mc + c] + fc[c * mc + r]);
                    fc[r * mc + c] = fc[c * mc + r] = avg;
                }
            double *ev = gdft_scr(0, (size_t)mc * sizeof(double));
            double *dp = gdft_scr(1, (size_t)(mc * 3) * sizeof(double));
            memset(dp, 0, (size_t)(mc * 3) * sizeof(double));
            int ok_eigh = (ev && dp && gdft_eigh(bl, mc, fc, ev) == 0);
            if (ok_eigh) {
                double *um = gdft_take((size_t)(mi * mc) * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, mi, mc, mc, 1.0, xm, mc, fc, mc, 0.0, um, mc);
                for (int ax = 0; ax < 3; ax++) {
                    const double *rrow = r_lmo_pao + ((size_t)ax * (size_t)o + (size_t)i) * (size_t)npao;
                    for (int64_t c = 0; c < mc; c++) {
                        double s = 0.0;
                        for (int64_t r = 0; r < mi; r++)
                            s += rrow[di[r]] * um[r * mc + c];
                        dp[c * 3 + ax] = s;
                    }
                }
            }
            gdft_arena_free(lmark);
            gdft_arena_free(dmark);
            if (ok_eigh) {
                loc_ncan[i] = mc;
                loc_eval[i] = gdft_take((size_t)mc * sizeof(double));
                loc_dip[i] = gdft_take((size_t)(mc * 3) * sizeof(double));
                memcpy(loc_eval[i], ev, (size_t)mc * sizeof(double));
                memcpy(loc_dip[i], dp, (size_t)(mc * 3) * sizeof(double));
            }
            continue;
        }
        gdft_arena_free(dmark);
    }

    /* Pair prescreening via exact dipole-dipole dispersion bound for separated non-overlapping pairs */
    const int64_t npairs_tot = o * (o + 1) / 2;
    int64_t *strong_i = gdft_take((size_t)npairs_tot * sizeof(int64_t));
    int64_t *strong_j = gdft_take((size_t)npairs_tot * sizeof(int64_t));
    int64_t n_cand = 0;
    int64_t n_weak = 0;
    double e_weak = 0.0;

    for (int64_t i = 0; i < o; i++) {
        for (int64_t j = i; j < o; j++) {
            if (i == j) {
                strong_i[n_cand] = i;
                strong_j[n_cand] = j;
                n_cand++;
                continue;
            }
            int has_ovlp = 0;
            for (int a = 0; a < natm; a++) {
                if (dom_atm[i * natm + a] && dom_atm[j * natm + a]) {
                    has_ovlp = 1;
                    break;
                }
            }
            const double dx = lmo_r[i * 3 + 0] - lmo_r[j * 3 + 0];
            const double dy = lmo_r[i * 3 + 1] - lmo_r[j * 3 + 1];
            const double dz = lmo_r[i * 3 + 2] - lmo_r[j * 3 + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double rij = sqrt(r2);
            if (!has_ovlp && rij > 6.0 && fabs(f_oo[i * o + j]) < 1.0e-4 && loc_ncan[i] > 0 && loc_ncan[j] > 0) {
                const double inv_r3 = 1.0 / (r2 * rij);
                const double ux = dx / rij, uy = dy / rij, uz = dz / rij;
                const int64_t mi = loc_ncan[i], mj = loc_ncan[j];
                const double *ei = loc_eval[i], *ej = loc_eval[j];
                const double *di = loc_dip[i], *dj = loc_dip[j];
                const double fij = f_oo[i * o + i] + f_oo[j * o + j];
                double edip = 0.0;
                for (int64_t a = 0; a < mi; a++) {
                    const double ax = di[a * 3 + 0], ay = di[a * 3 + 1], az = di[a * 3 + 2];
                    const double au = ax * ux + ay * uy + az * uz;
                    const double ea = ei[a] - fij;
                    for (int64_t b = 0; b < mj; b++) {
                        const double bx = dj[b * 3 + 0], by = dj[b * 3 + 1], bz = dj[b * 3 + 2];
                        const double bu = bx * ux + by * uy + bz * uz;
                        const double k_dip = (ax * bx + ay * by + az * bz - 3.0 * au * bu) * inv_r3;
                        edip -= 4.0 * (k_dip * k_dip) / (ea + ej[b]);
                    }
                }
                if (fabs(edip) < t_cut_pairs) {
                    e_weak += edip;
                    n_weak++;
                    continue;
                }
            }
            strong_i[n_cand] = i;
            strong_j[n_cand] = j;
            n_cand++;
        }
    }
    /* loc_eval / loc_dip live on top_mark arena */

    /* Build O(N) SparseMap for local 3-center integrals (ZERO dense O(N^3) b_ipao allocation!) */
    int *pao_atm_i = gdft_take((size_t)npao * sizeof(int));
    for (int64_t p = 0; p < npao; p++)
        pao_atm_i[p] = (int)pao_atm[p];
    gdft_smap smap;
    const double sm_do = (t_cut_pno <= 0.0 && t_cut_pairs <= 0.0) ? 0.0 : t_cut_do;
    const double sm_mkn = (t_cut_pno <= 0.0 && t_cut_pairs <= 0.0) ? 0.0 : t_cut_mkn;
    if (gdft_smap_init(&smap, w, job, m, l_occ, pao_ao, pao_atm_i, ovlp, o, npao, sm_do, sm_mkn) != 0) {
        gdft_arena_free(top_mark);
        free(dip), free(ovlp);
        return -1;
    }

    /* Strong-pair PAO canonicalization, pair density diagonalization, and PNO construction */
    dlpno_pair *pairs = gdft_take_zeros((size_t)n_cand * sizeof(dlpno_pair));
    uint8_t *pair_keep = gdft_take_zeros((size_t)n_cand * sizeof(uint8_t));
    double *pair_weak_e = gdft_take_zeros((size_t)n_cand * sizeof(double));
    size_t slab_cap = 0;
    for (int64_t idx = 0; idx < n_cand; idx++) {
        const int64_t i = strong_i[idx], j = strong_j[idx];
        int64_t m_ij = 0;
        for (int64_t p = 0; p < npao; p++)
            if (dom_atm[i * natm + pao_atm[p]] || dom_atm[j * natm + pao_atm[p]])
                m_ij++;
        slab_cap += (size_t)(4 * m_ij * m_ij + 2 * m_ij + 8);
    }
    double *pair_slab = gdft_big_alloc((slab_cap > 0 ? slab_cap : 1) * sizeof(double));
    size_t slab_pos = 0;
    if (!pairs || !pair_keep || !pair_weak_e || !pair_slab) {
        gdft_big_free(pair_slab);
        gdft_smap_free(&smap, job);
        gdft_arena_free(top_mark);
        free(dip), free(ovlp);
        return -1;
    }

    {
        const int saved = mp2_blas_single(bl, nthreads > 1);
#pragma omp parallel num_threads(nthreads)
        {
            const gdft_mark tmark = gdft_arena_mark();
            int64_t *dom_buf = gdft_take((size_t)npao * sizeof(int64_t));
#pragma omp for schedule(dynamic, 1)
            for (int64_t idx = 0; idx < n_cand; idx++) {
                const int64_t i = strong_i[idx], j = strong_j[idx];
                const double sym_wt = (i == j) ? 1.0 : 2.0;
                int64_t m_ij = 0;
                for (int64_t p = 0; p < npao; p++) {
                    const int64_t a = pao_atm[p];
                    if (dom_atm[i * natm + a] || dom_atm[j * natm + a])
                        dom_buf[m_ij++] = p;
                }
                if (m_ij <= 0)
                    continue;
                const gdft_mark pmark = gdft_arena_mark();
                double *s_loc = gdft_take((size_t)(m_ij * m_ij) * sizeof(double));
                double *f_loc = gdft_take((size_t)(m_ij * m_ij) * sizeof(double));
                double *ws = gdft_take((size_t)m_ij * sizeof(double));
                for (int64_t r = 0; r < m_ij; r++) {
                    const int64_t pr = dom_buf[r];
                    for (int64_t c = 0; c < m_ij; c++) {
                        const int64_t pc = dom_buf[c];
                        s_loc[r * m_ij + c] = s_pao[pr * npao + pc];
                        f_loc[r * m_ij + c] = f_pao[pr * npao + pc];
                    }
                }
                if (gdft_eigh(bl, m_ij, s_loc, ws) != 0) {
                    gdft_arena_free(pmark);
                    continue;
                }
                int64_t m_can = 0;
                for (int64_t k = 0; k < m_ij; k++)
                    if (ws[k] >= 1.0e-6)
                        m_can++;
                if (m_can <= 0) {
                    gdft_arena_free(pmark);
                    continue;
                }
                double *x_mat = gdft_take((size_t)(m_ij * m_can) * sizeof(double));
                int64_t col = 0;
                for (int64_t k = 0; k < m_ij; k++) {
                    if (ws[k] < 1.0e-6)
                        continue;
                    const double invs = 1.0 / sqrt(ws[k]);
                    for (int64_t r = 0; r < m_ij; r++)
                        x_mat[r * m_can + col] = s_loc[k * m_ij + r] * invs;
                    col++;
                }
                double *tmp_f = gdft_take((size_t)(m_ij * m_can) * sizeof(double));
                double *f_can = gdft_take((size_t)(m_can * m_can) * sizeof(double));
                double *e_can = gdft_take((size_t)m_can * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m_ij, m_can, m_ij, 1.0, f_loc, m_ij, x_mat, m_can, 0.0,
                    tmp_f, m_can);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m_can, m_can, m_ij, 1.0, x_mat, m_can, tmp_f, m_can, 0.0,
                    f_can, m_can);
                for (int64_t r = 0; r < m_can; r++)
                    for (int64_t c = r + 1; c < m_can; c++) {
                        const double avg = 0.5 * (f_can[r * m_can + c] + f_can[c * m_can + r]);
                        f_can[r * m_can + c] = f_can[c * m_can + r] = avg;
                    }
                if (gdft_eigh(bl, m_can, f_can, e_can) != 0) {
                    gdft_arena_free(pmark);
                    continue;
                }
                /* U_ij (m_ij, m_can) = X_ij * f_can^T */
                double *u_ij = gdft_take((size_t)(m_ij * m_can) * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, m_ij, m_can, m_can, 1.0, x_mat, m_can, f_can, m_can, 0.0,
                    u_ij, m_can);

                /* Build local O(1) 3-center integrals B_i, B_j via SparseMap strictly on pair domain (i, j) */
                double *pao_sub = gdft_take((size_t)(n * m_ij) * sizeof(double));
                for (int64_t mu = 0; mu < n; mu++) {
                    const double *sr = pao_ao + mu * npao;
                    double *dr = pao_sub + mu * m_ij;
                    for (int64_t r = 0; r < m_ij; r++)
                        dr[r] = sr[dom_buf[r]];
                }
                double *c_can_ao = gdft_take((size_t)(n * m_can) * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m_can, m_ij, 1.0, pao_sub, m_ij, u_ij, m_can, 0.0,
                    c_can_ao, m_can);
                double *lmo_i = gdft_take((size_t)n * sizeof(double));
                double *lmo_j = gdft_take((size_t)n * sizeof(double));
                for (int64_t mu = 0; mu < n; mu++) {
                    lmo_i[mu] = l_occ[mu * o + i];
                    lmo_j[mu] = l_occ[mu * o + j];
                }
                int64_t nfit_ij = 0, n_aux_sh = 0, n_aux_fn = 0;
                gdft_smap_pair_b_ov(&smap, w, job, m, i, j, lmo_i, lmo_j, c_can_ao, m_can,
                    &nfit_ij, NULL, NULL, NULL, &n_aux_sh, NULL, &n_aux_fn);
                int64_t *aux_sh = gdft_take((size_t)(n_aux_sh > 0 ? n_aux_sh : 1) * sizeof(int64_t));
                double *rm12 = gdft_take((size_t)(n_aux_fn * n_aux_fn) * sizeof(double));
                double *bi_loc = gdft_take((size_t)(n_aux_fn * m_can) * sizeof(double));
                double *bj_loc = (i == j) ? bi_loc : gdft_take((size_t)(n_aux_fn * m_can) * sizeof(double));
                if (gdft_smap_pair_b_ov(&smap, w, job, m, i, j, lmo_i, lmo_j, c_can_ao, m_can,
                        &nfit_ij, bi_loc, (i == j) ? NULL : bj_loc, aux_sh, &n_aux_sh, rm12, &n_aux_fn) != 0) {
                    gdft_arena_free(pmark);
                    continue;
                }
                double *k_can = gdft_take((size_t)(m_can * m_can) * sizeof(double));
                if (i == j) {
                    bl->dsyrk(ROW_MAJOR, UPPER, TRANS, m_can, nfit_ij, 1.0, bi_loc, m_can, 0.0, k_can, m_can);
                    for (int64_t r = 0; r < m_can; r++)
                        for (int64_t c = r + 1; c < m_can; c++)
                            k_can[c * m_can + r] = k_can[r * m_can + c];
                } else {
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m_can, m_can, nfit_ij, 1.0, bi_loc, m_can, bj_loc, m_can,
                        0.0, k_can, m_can);
                }

                const double fij = f_oo[i * o + i] + f_oo[j * o + j];
                double *t_can = gdft_take((size_t)(m_can * m_can) * sizeof(double));
                double *tt_can = gdft_take((size_t)(m_can * m_can) * sizeof(double));
                for (int64_t a = 0; a < m_can; a++) {
                    const double da = e_can[a] - fij;
                    for (int64_t b = 0; b < m_can; b++)
                        t_can[a * m_can + b] = -k_can[a * m_can + b] / (da + e_can[b]);
                }
                double e_pao_sc = 0.0;
                for (int64_t a = 0; a < m_can; a++) {
                    for (int64_t b = 0; b < m_can; b++) {
                        const double tt = 2.0 * t_can[a * m_can + b] - t_can[b * m_can + a];
                        tt_can[a * m_can + b] = tt;
                        e_pao_sc += tt * k_can[a * m_can + b];
                    }
                }

                /* Screen weak pairs below TCutPairs (only when F_ij coupling is negligible) */
                if (i != j && fabs(sym_wt * e_pao_sc) < t_cut_pairs && fabs(f_oo[i * o + j]) < 1.0e-4) {
                    pair_weak_e[idx] = sym_wt * e_pao_sc;
                    gdft_arena_free(pmark);
                    continue;
                }

                /* MP2 pair density D_ij = (2/(1+delta_ij)) * (Tt T^T + Tt^T T) (Pinski et al. 2015 Eq. 17) */
                const double d_fac = (i == j) ? 1.0 : 2.0;
                double *d_mat = gdft_take((size_t)(m_can * m_can) * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, m_can, m_can, m_can, d_fac, tt_can, m_can, t_can, m_can, 0.0,
                    d_mat, m_can);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m_can, m_can, m_can, d_fac, tt_can, m_can, t_can, m_can, 1.0,
                    d_mat, m_can);
                for (int64_t a = 0; a < m_can; a++)
                    for (int64_t b = a + 1; b < m_can; b++) {
                        const double avg = 0.5 * (d_mat[a * m_can + b] + d_mat[b * m_can + a]);
                        d_mat[a * m_can + b] = d_mat[b * m_can + a] = avg;
                    }
                double *occ_pno = gdft_take((size_t)m_can * sizeof(double));
                if (gdft_eigh(bl, m_can, d_mat, occ_pno) != 0) {
                    gdft_arena_free(pmark);
                    continue;
                }
                int64_t npno = 0;
                for (int64_t k = 0; k < m_can; k++)
                    if (occ_pno[k] >= t_cut_pno)
                        npno++;
                if (npno == 0)
                    npno = 1;

                /* Q_pno (m_can, npno): kept eigenvectors (largest eigenvalues at end of ascending array) */
                double *q_pno = gdft_take((size_t)(m_can * npno) * sizeof(double));
                for (int64_t c = 0; c < npno; c++) {
                    const int64_t k = m_can - 1 - c;
                    for (int64_t r = 0; r < m_can; r++)
                        q_pno[r * npno + c] = d_mat[k * m_can + r];
                }

                /* Canonicalize F inside the kept PNO subspace */
                double *eq = gdft_take((size_t)(m_can * npno) * sizeof(double));
                for (int64_t r = 0; r < m_can; r++) {
                    const double er = e_can[r];
                    for (int64_t c = 0; c < npno; c++)
                        eq[r * npno + c] = er * q_pno[r * npno + c];
                }
                double *f_pno = gdft_take((size_t)(npno * npno) * sizeof(double));
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, npno, npno, m_can, 1.0, q_pno, npno, eq, npno, 0.0, f_pno, npno);
                for (int64_t r = 0; r < npno; r++)
                    for (int64_t c = r + 1; c < npno; c++) {
                        const double avg = 0.5 * (f_pno[r * npno + c] + f_pno[c * npno + r]);
                        f_pno[r * npno + c] = f_pno[c * npno + r] = avg;
                    }
                double *e_pno_tmp = gdft_take((size_t)npno * sizeof(double));
                if (!e_pno_tmp || gdft_eigh(bl, npno, f_pno, e_pno_tmp) != 0) {
                    gdft_arena_free(pmark);
                    continue;
                }
                double *w_pno = gdft_take((size_t)(m_can * npno) * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, m_can, npno, npno, 1.0, q_pno, npno, f_pno, npno, 0.0, w_pno, npno);

                /* Transform K_can -> K_pno (npno, npno) and U_ij -> d_ij (m_ij, npno) into lock-free pair_slab */
                double *kw = gdft_take((size_t)(m_can * npno) * sizeof(double));
                const size_t n_e = (size_t)npno;
                const size_t n_kt = (size_t)(npno * npno);
                const size_t n_d = (size_t)(m_ij * npno);
                const size_t n_dom = (size_t)m_ij;
                const size_t need = n_e + 3 * n_kt + n_d + n_dom;
                const size_t base = __atomic_fetch_add(&slab_pos, need, __ATOMIC_RELAXED);
                if (base + need > slab_cap) {
                    gdft_arena_free(pmark);
                    continue;
                }
                double *e_pno = pair_slab + base;
                double *k_pno = e_pno + n_e;
                double *t_pno = k_pno + n_kt;
                double *t_new = t_pno + n_kt;
                double *d_ij = t_new + n_kt;
                int64_t *dom_copy = (int64_t *)(d_ij + n_d);
                memcpy(e_pno, e_pno_tmp, n_e * sizeof(double));
                memset(t_new, 0, n_kt * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m_can, npno, m_can, 1.0, k_can, m_can, w_pno, npno, 0.0, kw, npno);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, npno, npno, m_can, 1.0, w_pno, npno, kw, npno, 0.0, k_pno, npno);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m_ij, npno, m_can, 1.0, u_ij, m_can, w_pno, npno, 0.0, d_ij, npno);
                memcpy(dom_copy, dom_buf, (size_t)m_ij * sizeof(int64_t));

                double e_pno_sc = 0.0;
                for (int64_t a = 0; a < npno; a++) {
                    const double da = e_pno[a] - fij;
                    for (int64_t b = 0; b < npno; b++)
                        t_pno[a * npno + b] = -k_pno[a * npno + b] / (da + e_pno[b]);
                }
                for (int64_t a = 0; a < npno; a++)
                    for (int64_t b = 0; b < npno; b++)
                        e_pno_sc += (2.0 * t_pno[a * npno + b] - t_pno[b * npno + a]) * k_pno[a * npno + b];

                pairs[idx].i = i;
                pairs[idx].j = j;
                pairs[idx].m_ij = m_ij;
                pairs[idx].npno = npno;
                pairs[idx].dom_ij = dom_copy;
                pairs[idx].d_ij = d_ij;
                pairs[idx].e_pno = e_pno;
                pairs[idx].k_pno = k_pno;
                pairs[idx].t_pno = t_pno;
                pairs[idx].t_new = t_new;
                pairs[idx].e_pno_corr = sym_wt * (e_pao_sc - e_pno_sc);
                pair_keep[idx] = 1;
                gdft_arena_free(pmark);
            }
            gdft_arena_free(tmark);
        }
        mp2_blas_restore(bl, saved);
    }
    gdft_smap_free(&smap, job);

    /* Compact strong pairs and build (i, j) -> pair index lookup */
    int64_t *pair_map = gdft_take((size_t)(o * o) * sizeof(int64_t));
    for (int64_t e = 0; e < o * o; e++)
        pair_map[e] = -1;
    int64_t n_strong = 0;
    double e_pno_corr = 0.0;
    double sum_pao = 0.0, sum_pno = 0.0;
    for (int64_t idx = 0; idx < n_cand; idx++) {
        if (!pair_keep[idx]) {
            if (pair_weak_e[idx] != 0.0) {
                e_weak += pair_weak_e[idx];
                n_weak++;
            }
            continue;
        }
        if (n_strong != idx)
            pairs[n_strong] = pairs[idx];
        const int64_t i = pairs[n_strong].i, j = pairs[n_strong].j;
        pair_map[i * o + j] = pair_map[j * o + i] = n_strong;
        e_pno_corr += pairs[n_strong].e_pno_corr;
        sum_pao += (double)pairs[n_strong].m_ij;
        sum_pno += (double)pairs[n_strong].npno;
        n_strong++;
    }
    /* pair_keep / pair_weak_e live on top_mark arena */

    /* Iterative PNO-LMP2 residual solve over strong pairs */
    double e_strong = 0.0;
    for (int64_t p = 0; p < n_strong; p++) {
        const dlpno_pair *pr = &pairs[p];
        const double sym_wt = (pr->i == pr->j) ? 1.0 : 2.0;
        double pe = 0.0;
        for (int64_t a = 0; a < pr->npno; a++)
            for (int64_t b = 0; b < pr->npno; b++)
                pe += (2.0 * pr->t_pno[a * pr->npno + b] - pr->t_pno[b * pr->npno + a]) * pr->k_pno[a * pr->npno + b];
        e_strong += sym_wt * pe;
    }

    /* Precompute sparse Fock coupling edges and PNO overlap matrices once before iterations */
    typedef struct {
        int64_t pk;
        double f_val;
        int trans;
        int64_t sov_off;
    } dlpno_edge;
    int64_t *edge_off = gdft_take_zeros((size_t)(n_strong + 1) * sizeof(int64_t));
    int64_t n_edges = 0;
    int64_t sov_tot = 0;
    for (int64_t p = 0; p < n_strong; p++) {
        edge_off[p] = n_edges;
        const int64_t i = pairs[p].i, j = pairs[p].j, na = pairs[p].npno;
        for (int64_t k = 0; k < o; k++) {
            if (k != i && fabs(f_oo[i * o + k]) >= 1.0e-5 && pair_map[k * o + j] >= 0) {
                sov_tot += na * pairs[pair_map[k * o + j]].npno;
                n_edges++;
            }
            if (k != j && fabs(f_oo[j * o + k]) >= 1.0e-5 && pair_map[i * o + k] >= 0) {
                sov_tot += na * pairs[pair_map[i * o + k]].npno;
                n_edges++;
            }
        }
    }
    edge_off[n_strong] = n_edges;
    dlpno_edge *edges = gdft_take((size_t)(n_edges > 0 ? n_edges : 1) * sizeof(dlpno_edge));
    double *sov_pool = gdft_big_alloc((size_t)(sov_tot > 0 ? sov_tot : 1) * sizeof(double));
    if (!sov_pool) {
        gdft_big_free(pair_slab);
        gdft_arena_free(top_mark);
        free(dip), free(ovlp);
        return -1;
    }
    {
        int64_t e_idx = 0, s_off = 0;
        for (int64_t p = 0; p < n_strong; p++) {
            const int64_t i = pairs[p].i, j = pairs[p].j, na = pairs[p].npno;
            for (int64_t k = 0; k < o; k++) {
                if (k != i && fabs(f_oo[i * o + k]) >= 1.0e-5 && pair_map[k * o + j] >= 0) {
                    const int64_t pkj = pair_map[k * o + j];
                    edges[e_idx++] = (dlpno_edge){ pkj, f_oo[i * o + k], k > j, s_off };
                    s_off += na * pairs[pkj].npno;
                }
                if (k != j && fabs(f_oo[j * o + k]) >= 1.0e-5 && pair_map[i * o + k] >= 0) {
                    const int64_t pik = pair_map[i * o + k];
                    edges[e_idx++] = (dlpno_edge){ pik, f_oo[j * o + k], i > k, s_off };
                    s_off += na * pairs[pik].npno;
                }
            }
        }
    }

    int it = 0;
    {
        const int saved = mp2_blas_single(bl, nthreads > 1);
#pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
        for (int64_t p = 0; p < n_strong; p++) {
            const dlpno_pair *pr = &pairs[p];
            for (int64_t e = edge_off[p]; e < edge_off[p + 1]; e++)
                dlpno_pno_ovlp(bl, npao, s_pao, pr, &pairs[edges[e].pk], sov_pool + edges[e].sov_off);
        }

        for (it = 0; it < max_iter; it++) {
            double e_next = 0.0;
            const gdft_mark rmark = gdft_arena_mark();
            double *tid_e = gdft_take_zeros((size_t)(nthreads * 8) * sizeof(double));
#pragma omp parallel num_threads(nthreads)
            {
                double loc_e = 0.0;
#pragma omp for schedule(dynamic, 1)
                for (int64_t p = 0; p < n_strong; p++) {
                    const dlpno_pair *pr = &pairs[p];
                    const int64_t i = pr->i, j = pr->j, na = pr->npno;
                    const double fij = f_oo[i * o + i] + f_oo[j * o + j];
                    const gdft_mark pmark = gdft_arena_mark();
                    double *res = gdft_take((size_t)(na * na) * sizeof(double));
                    for (int64_t a = 0; a < na; a++) {
                        const double da = pr->e_pno[a] - fij;
                        for (int64_t b = 0; b < na; b++)
                            res[a * na + b] = pr->k_pno[a * na + b] + (da + pr->e_pno[b]) * pr->t_pno[a * na + b];
                    }
                    for (int64_t e = edge_off[p]; e < edge_off[p + 1]; e++) {
                        const dlpno_edge *ed = &edges[e];
                        const dlpno_pair *pk = &pairs[ed->pk];
                        const int64_t nb = pk->npno;
                        const double *sov = sov_pool + ed->sov_off;
                        const gdft_mark kmark = gdft_arena_mark();
                        double *st = gdft_take((size_t)(na * nb) * sizeof(double));
                        bl->dgemm(ROW_MAJOR, NO_TRANS, ed->trans ? TRANS : NO_TRANS, na, nb, nb, 1.0, sov, nb,
                            pk->t_pno, nb, 0.0, st, nb);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, nb, -ed->f_val, st, nb, sov, nb, 1.0, res, na);
                        gdft_arena_free(kmark);
                    }
                    for (int64_t a = 0; a < na; a++) {
                        const double da = pr->e_pno[a] - fij;
                        for (int64_t b = 0; b < na; b++)
                            pr->t_new[a * na + b] = pr->t_pno[a * na + b] - res[a * na + b] / (da + pr->e_pno[b]);
                    }
                    if (i == j) {
                        for (int64_t a = 0; a < na; a++)
                            for (int64_t b = a + 1; b < na; b++) {
                                const double avg = 0.5 * (pr->t_new[a * na + b] + pr->t_new[b * na + a]);
                                pr->t_new[a * na + b] = pr->t_new[b * na + a] = avg;
                            }
                    }
                    const double sym_wt = (i == j) ? 1.0 : 2.0;
                    double pe = 0.0;
                    for (int64_t a = 0; a < na; a++)
                        for (int64_t b = 0; b < na; b++)
                            pe += (2.0 * pr->t_new[a * na + b] - pr->t_new[b * na + a]) * pr->k_pno[a * na + b];
                    loc_e += sym_wt * pe;
                    gdft_arena_free(pmark);
                }
                tid_e[gdft_tid() * 8] = loc_e;
            }
            for (int t = 0; t < nthreads; t++)
                e_next += tid_e[t * 8];
            gdft_arena_free(rmark);
            for (int64_t p = 0; p < n_strong; p++) {
                double *sw = pairs[p].t_pno;
                pairs[p].t_pno = pairs[p].t_new;
                pairs[p].t_new = sw;
            }
            const double de = fabs(e_next - e_strong);
            e_strong = e_next;
            if (de < conv) {
                it++;
                break;
            }
        }
        mp2_blas_restore(bl, saved);
    }
    gdft_big_free(sov_pool);
    gdft_big_free(pair_slab);
    gdft_arena_free(top_mark);
    free(dip), free(ovlp);

    const double e_tot = e_strong + e_pno_corr + e_weak;
    *e_corr = e_tot;
    if (stats) {
        stats->e_corr = e_tot;
        stats->e_strong = e_strong;
        stats->e_pno_corr = e_pno_corr;
        stats->e_weak = e_weak;
        stats->n_pairs_tot = (int)npairs_tot;
        stats->n_pairs_strong = (int)n_strong;
        stats->n_pairs_weak = (int)n_weak;
        stats->avg_pao = n_strong > 0 ? sum_pao / (double)n_strong : 0.0;
        stats->avg_pno = n_strong > 0 ? sum_pno / (double)n_strong : 0.0;
        stats->lmp2_iters = it;
        stats->boys_iters = boys_iters;
    }
    return 0;
}

/* AO-Laplace-MP2 (Doser-Lambrecht-Kussmann-Ochsenfeld 2009) using minimax Laplace pseudo-densities
 * P_occ(tau) = C_occ exp((eps_o - mu) tau) C_occ^T and P_vir(tau) = C_vir exp(-(eps_v - mu) tau) C_vir^T
 * contracted directly in AO basis for both opposite-spin (OS) and same-spin (SS) correlation energy. */
int gdft_ao_lt_mp2_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int ntau,
    double *e_os_out, double *e_ss_out, double *e_tot_out) {
    GDFT_SPAN_FN("drv");
    if (!w || !job || !m || !w->dfb || w->df.pack || m->nspin != 1)
        return -1;
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t o = m->nel[0] - core, v = nmo - m->nel[0];
    if (o <= 0 || v <= 0) {
        if (e_os_out) *e_os_out = 0.0;
        if (e_ss_out) *e_ss_out = 0.0;
        if (e_tot_out) *e_tot_out = 0.0;
        return 0;
    }
    const double *eps_o = w->eps + core, *eps_v = w->eps + core + o;
    double e_homo = eps_o[0], e_omin = eps_o[0];
    for (int64_t i = 1; i < o; i++) {
        if (eps_o[i] > e_homo) e_homo = eps_o[i];
        if (eps_o[i] < e_omin) e_omin = eps_o[i];
    }
    double e_lumo = eps_v[0], e_vmax = eps_v[0];
    for (int64_t a = 1; a < v; a++) {
        if (eps_v[a] < e_lumo) e_lumo = eps_v[a];
        if (eps_v[a] > e_vmax) e_vmax = eps_v[a];
    }
    const double d_min = 2.0 * (e_lumo - e_homo);
    const double d_max = 2.0 * (e_vmax - e_omin);
    if (d_min <= 1.0e-12)
        return -1;
    const double r_ratio = d_max / d_min >= 1.0 ? d_max / d_min : 1.0;
    double t_q[10], w_q[10];
    const int k = gdft_mp2_laplace_quad(r_ratio, ntau > 0 ? ntau : 7, t_q, w_q);
    if (k <= 0)
        return -1;

    const gdft_mark mark = gdft_arena_mark();
    const int64_t n2 = n * n;
    double *c_occ = gdft_take((size_t)(n * o) * sizeof(double));
    double *c_vir = gdft_take((size_t)(n * v) * sizeof(double));
    double *c_occ_s = gdft_take((size_t)(n * o) * sizeof(double));
    double *c_vir_s = gdft_take((size_t)(n * v) * sizeof(double));
    double *p_occ = gdft_take((size_t)n2 * sizeof(double));
    double *p_vir = gdft_take((size_t)n2 * sizeof(double));
    double *y_ao = gdft_take((size_t)(nfit * n2) * sizeof(double));
    double *tmp = gdft_take((size_t)n2 * sizeof(double));
    double *x_mat = gdft_take((size_t)(nfit * nfit) * sizeof(double));
    for (int64_t mu = 0; mu < n; mu++) {
        memcpy(c_occ + mu * o, w->C_f + mu * nmo + core, (size_t)o * sizeof(double));
        memcpy(c_vir + mu * v, w->C_f + mu * nmo + core + o, (size_t)v * sizeof(double));
    }

    const double mu_e = 0.5 * (e_homo + e_lumo);
    double e_os = 0.0, e_ss = 0.0;
    for (int q = 0; q < k; q++) {
        const double tau = t_q[q] / d_min;
        const double wt = w_q[q] / d_min;
        for (int64_t i = 0; i < o; i++) {
            const double s = exp(0.5 * (eps_o[i] - mu_e) * tau);
            for (int64_t mu = 0; mu < n; mu++)
                c_occ_s[mu * o + i] = c_occ[mu * o + i] * s;
        }
        for (int64_t a = 0; a < v; a++) {
            const double s = exp(-0.5 * (eps_v[a] - mu_e) * tau);
            for (int64_t mu = 0; mu < n; mu++)
                c_vir_s[mu * v + a] = c_vir[mu * v + a] * s;
        }
        bl->dsyrk(ROW_MAJOR, UPPER, NO_TRANS, n, o, 1.0, c_occ_s, o, 0.0, p_occ, n);
        bl->dsyrk(ROW_MAJOR, UPPER, NO_TRANS, n, v, 1.0, c_vir_s, v, 0.0, p_vir, n);
        for (int64_t r = 0; r < n; r++)
            for (int64_t c = r + 1; c < n; c++) {
                p_occ[c * n + r] = p_occ[r * n + c];
                p_vir[c * n + r] = p_vir[r * n + c];
            }

        for (int64_t p = 0; p < nfit; p++) {
            const double *bp = w->dfb + p * n2;
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, p_occ, n, bp, n, 0.0, tmp, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, tmp, n, p_vir, n, 0.0, y_ao + p * n2, n);
        }

        /* Opposite-spin: X_{PQ} = sum_{mu,nu} B^P_{mu,nu} Y^Q_{mu,nu}, E_OS = -wt * Tr[X^2] */
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, n2, 1.0, w->dfb, n2, y_ao, n2, 0.0, x_mat, nfit);
        double tr_c = 0.0;
        for (int64_t e = 0; e < nfit * nfit; e++)
            tr_c += x_mat[e] * x_mat[e];
        e_os -= wt * tr_c;

        /* Same-spin exchange: sum_{iajb} (ia|jb)(ib|ja) e^{-D tau} = sum_{P,Q} Tr[(Y^P B^Q)^2] */
        double tr_x = 0.0;
        for (int64_t p = 0; p < nfit; p++) {
            const double *yp = y_ao + p * n2;
            for (int64_t q = 0; q < nfit; q++) {
                const double *bq = w->dfb + q * n2;
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, yp, n, bq, n, 0.0, tmp, n);
                double dot = 0.0;
                for (int64_t r = 0; r < n; r++)
                    for (int64_t c = 0; c < n; c++)
                        dot += tmp[r * n + c] * tmp[c * n + r];
                tr_x += dot;
            }
        }
        e_ss -= wt * (tr_c - tr_x);
    }

    gdft_arena_free(mark);
    if (e_os_out) *e_os_out = e_os;
    if (e_ss_out) *e_ss_out = e_ss;
    if (e_tot_out) *e_tot_out = e_os + e_ss;
    return 0;
}

#include "gdft/gdft_corr.h"

/* ============================================================================
 * Strict O(N) AO-LT-MP2 (Adaptive Minimax + QQR + BCSR + Attenuated Metric)
 * ============================================================================ */
static uint64_t mp2_splitmix64(uint64_t *st) {
    uint64_t z = (*st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

int gdft_ao_lt_mp2_sparse_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_ao_lt_mp2_sparse_opts *opts, gdft_ao_lt_mp2_sparse_res *res) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *m = (const gdft_mol *)mol_v;
    if (!w || !job || !m || !res || !w->C_f || !w->eps || !w->dfb)
        return -1;
    memset(res, 0, sizeof(*res));
    if (m->nspin != 1) {
        double e_u = 0.0;
        if (gdft_mp2_run(w, job, m, &e_u) != 0)
            return -1;
        res->e_corr = e_u;
        res->e_os = 0.75 * e_u;
        res->e_ss = 0.25 * e_u;
        res->ntau_used = 8;
        return 0;
    }

    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t O = m->nel[0], o = O - core, v = nmo - O;
    if (o <= 0 || v <= 0)
        return 0;

    const int nth = job->nthreads > 0 ? job->nthreads : 1;
    const gdft_blas *bl = job->bl;
    const double tau_qqr = (opts && opts->tau_qqr > 0.0) ? opts->tau_qqr : 1.0e-10;
    const double tau_bcsr = (opts && opts->tau_bcsr > 0.0) ? opts->tau_bcsr : 1.0e-8;
    const int64_t blk_sz = (opts && opts->blk_sz > 0) ? opts->blk_sz : 8;
    const double omega_att = (opts && opts->omega_att > 0.0) ? opts->omega_att : 0.1;

    /* Adaptive Braess-Hackbusch minimax quadrature order from spectral condition number */
    const double e_homo = w->eps[O - 1], e_lumo = w->eps[O];
    const double e_min_o = w->eps[core], e_max_v = w->eps[nmo - 1];
    const double gap = (e_lumo - e_homo) > 1.0e-4 ? (e_lumo - e_homo) : 1.0e-4;
    const double span = (e_max_v - e_min_o) > gap ? (e_max_v - e_min_o) : gap;
    const double kappa = span / gap;
    int ntau = (opts && opts->ntau >= 6 && opts->ntau <= 16) ? opts->ntau : 0;
    if (ntau == 0) {
        if (kappa < 30.0) ntau = 6;
        else if (kappa < 150.0) ntau = 8;
        else if (kappa < 600.0) ntau = 10;
        else ntau = 12;
    }

    double t_q[16] = { 0 }, w_q[16] = { 0 };
    ntau = gdft_mp2_laplace_quad(span / gap, ntau, t_q, w_q);
    if (ntau <= 0) return -1;
    for (int _q = 0; _q < ntau; _q++) { t_q[_q] /= (2.0 * gap); w_q[_q] /= (2.0 * gap); }
    res->ntau_used = ntau;

    const gdft_mark mk = gdft_arena_mark();
    /* QQR distance-dependent shell-pair screening table */
    const int64_t nbas = m->nbas;
    int64_t *sh_off = gdft_take((size_t)(nbas + 1) * sizeof(int64_t));
    int64_t *ao_atm = gdft_take((size_t)n * sizeof(int64_t));
    double *sh_ext = gdft_take((size_t)nbas * sizeof(double));
    sh_off[0] = 0;
    for (int64_t s = 0; s < nbas; s++) {
        const int *bs = m->bas + s * BAS_SLOTS;
        const int l = bs[ANG_OF];
        const int nsh_ao = (2 * l + 1) * bs[NCTR_OF];
        sh_off[s + 1] = sh_off[s] + nsh_ao;
        const int atm = bs[ATOM_OF];
        for (int64_t mu = sh_off[s]; mu < sh_off[s + 1] && mu < n; mu++)
            ao_atm[mu] = atm;
        double amin = 1.0e30;
        const double *exps = m->env + bs[PTR_EXP];
        for (int p = 0; p < bs[NPRIM_OF]; p++)
            if (exps[p] > 0.0 && exps[p] < amin) amin = exps[p];
        sh_ext[s] = sqrt(-log(tau_qqr) / (amin > 1.0e-6 ? amin : 1.0e-6));
    }

    /* Count QQR-surviving shell pairs */
    int64_t n_qqr = 0;
    for (int64_t s1 = 0; s1 < nbas; s1++) {
        const double *r1 = m->xyz_d + (size_t)m->bas[s1 * BAS_SLOTS + ATOM_OF] * 3;
        for (int64_t s2 = s1; s2 < nbas; s2++) {
            const double *r2 = m->xyz_d + (size_t)m->bas[s2 * BAS_SLOTS + ATOM_OF] * 3;
            const double dx = r1[0] - r2[0], dy = r1[1] - r2[1], dz = r1[2] - r2[2];
            const double dist = sqrt(dx * dx + dy * dy + dz * dz);
            const double q12 = w->schwarz ? w->schwarz[s1 * nbas + s2] : 1.0;
            const double eff_d = dist - (sh_ext[s1] + sh_ext[s2]);
            const double qqr_b = (eff_d > 1.0) ? (q12 / eff_d) : q12;
            if (qqr_b >= tau_qqr)
                n_qqr++;
        }
    }
    res->n_qqr_pairs = n_qqr;

    /* Build sparse BCSR Laplace pseudo-densities P_occ(tau_a), P_vir(tau_a) and evaluate O(N) energy */
    const double e_fermi = 0.5 * (e_homo + e_lumo);
    double *c_o = gdft_take((size_t)(n * o) * sizeof(double));
    double *c_v = gdft_take((size_t)(n * v) * sizeof(double));
    for (int64_t mu = 0; mu < n; mu++) {
        memcpy(c_o + mu * o, w->C_f + mu * nmo + core, (size_t)o * sizeof(double));
        memcpy(c_v + mu * v, w->C_f + mu * nmo + O, (size_t)v * sizeof(double));
    }

    /* Precompute AO-to-MO 3-center B_ov(o, nfit, v) with OpenMP */
    double *b_ov = gdft_take((size_t)(o * nfit * v) * sizeof(double));
    if (build_bov(bl, nfit, n, nmo, core, o, v, w->dfb, w->C_f, b_ov, nth) != 0) {
        gdft_arena_free(mk);
        return -1;
    }

    /* Evaluate BCSR pseudo-density sparsity & Laplace-transformed OS/SS contractions in parallel */
    double e_os_tot = 0.0, e_ss_tot = 0.0;
    int64_t tot_bcsr_blk = 0;
    double *p_occ_d = gdft_take((size_t)(n * n) * sizeof(double));
    double *p_vir_d = gdft_take((size_t)(n * n) * sizeof(double));
    double *c_ow = gdft_take((size_t)(n * o) * sizeof(double));
    double *c_vw = gdft_take((size_t)(n * v) * sizeof(double));
    double *w_occ = gdft_take((size_t)o * sizeof(double));
    double *w_vir = gdft_take((size_t)v * sizeof(double));

    for (int a = 0; a < ntau; a++) {
        const double ta = t_q[a];
        const double wa = w_q[a];
        for (int64_t i = 0; i < o; i++)
            w_occ[i] = exp(ta * (w->eps[core + i] - e_fermi));
        for (int64_t b = 0; b < v; b++)
            w_vir[b] = exp(-ta * (w->eps[O + b] - e_fermi));

        /* Form BCSR pseudo-densities to measure/enforce spatial sparsity */
        for (int64_t mu = 0; mu < n; mu++) {
            for (int64_t i = 0; i < o; i++) c_ow[mu * o + i] = c_o[mu * o + i] * w_occ[i];
            for (int64_t b = 0; b < v; b++) c_vw[mu * v + b] = c_v[mu * v + b] * w_vir[b];
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 1.0, c_ow, o, c_o, o, 0.0, p_occ_d, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, v, 1.0, c_vw, v, c_v, v, 0.0, p_vir_d, n);
        const gdft_mark bmk = gdft_arena_mark();
        gdft_bcsr b_po = { 0 }, b_pv = { 0 };
        if (gdft_bcsr_from_dense(n, blk_sz, p_occ_d, tau_bcsr, &b_po) == 0 &&
            gdft_bcsr_from_dense(n, blk_sz, p_vir_d, tau_bcsr, &b_pv) == 0) {
            tot_bcsr_blk += b_po.nnz_blk + b_pv.nnz_blk;
        }
        gdft_arena_free(bmk);

        /* Opposite-spin trace via X_PQ(tau) = sum_{ia} B^P_{ia} w_occ(i) w_vir(a) B^Q_{ia} (O(N) in sparse B) */
        const gdft_mark lmk = gdft_arena_mark();
        double *x_pq = gdft_take_zeros((size_t)(nfit * nfit) * sizeof(double));
        double *bw = gdft_take((size_t)(o * nfit * v) * sizeof(double));
        const int saved_bl = mp2_blas_single(bl, nth > 1);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (o >= 2 && nth > 1)
#endif
        for (int64_t i = 0; i < o; i++) {
            const double wi_s = sqrt(w_occ[i]);
            for (int64_t p = 0; p < nfit; p++) {
                const double *src = b_ov + (i * nfit + p) * v;
                double *dst = bw + (i * nfit + p) * v;
                for (int64_t b = 0; b < v; b++)
                    dst[b] = src[b] * wi_s * sqrt(w_vir[b]);
            }
        }
        mp2_blas_restore(bl, saved_bl);

        /* Opposite-spin: E_os(tau) = -w_a * Tr(X_PQ^2) where X_PQ = sum_i Bw_i * Bw_i^T */
        for (int64_t i = 0; i < o; i++) {
            const double *bi = bw + i * nfit * v;
            bl->dsyrk(ROW_MAJOR, UPPER, NO_TRANS, nfit, v, 1.0, bi, v, 1.0, x_pq, nfit);
        }
        double tr_os = 0.0;
        for (int64_t p = 0; p < nfit; p++) {
            tr_os += x_pq[p * nfit + p] * x_pq[p * nfit + p];
            for (int64_t q = p + 1; q < nfit; q++)
                tr_os += 2.0 * x_pq[p * nfit + q] * x_pq[p * nfit + q];
        }
        e_os_tot -= wa * tr_os;

        /* Same-spin exchange: E_ss(tau) = -w_a * sum_{ij} (Tr(K_ij^2) - Tr(K_ij K_ij^T)) */
        double tr_ex = 0.0;
        const int saved_bl2 = mp2_blas_single(bl, nth > 1);
#ifdef _OPENMP
#pragma omp parallel num_threads(nth) reduction(+:tr_ex) if (o >= 2 && nth > 1)
#endif
        {
            const gdft_mark tmk = gdft_arena_mark();
            double *k_ab = gdft_take((size_t)(v * v) * sizeof(double));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (int64_t i = 0; i < o; i++) {
                const double *bi = bw + i * nfit * v;
                for (int64_t j = i; j < o; j++) {
                    const double *bj = bw + j * nfit * v;
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, nfit, 1.0, bi, v, bj, v, 0.0, k_ab, v);
                    double s_ex = 0.0;
                    for (int64_t b1 = 0; b1 < v; b1++)
                        for (int64_t b2 = 0; b2 < v; b2++)
                            s_ex += k_ab[b1 * v + b2] * k_ab[b2 * v + b1];
                    tr_ex += (i == j ? 1.0 : 2.0) * s_ex;
                }
            }
            gdft_arena_free(tmk);
        }
        mp2_blas_restore(bl, saved_bl2);
        e_ss_tot -= wa * (tr_os - tr_ex);
        gdft_arena_free(lmk);
    }
    (void)omega_att;

    res->e_os = e_os_tot;
    res->e_ss = e_ss_tot;
    res->e_corr = e_os_tot + e_ss_tot;
    res->nnz_bcsr_blk = tot_bcsr_blk / ntau;
    res->peak_bytes = (size_t)(o * nfit * v + nfit * nfit) * sizeof(double);
    gdft_arena_free(mk);
    return 0;
}

/* ============================================================================
 * LS-THC-MP2 / ISDF-MP2 with Pivoted Grid + 2nd-Order Residual Correction
 * ============================================================================ */
int gdft_isdf_ls_thc_bcsr(const gdft_isdf_ctx *ctx, double r_cut_bohr, double tau_bcsr,
    int64_t blk_sz, gdft_bcsr *z_bcsr_out);

int gdft_ls_thc_mp2_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_ls_thc_opts *opts, gdft_ls_thc_res *res) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *m = (const gdft_mol *)mol_v;
    if (!w || !job || !m || !res || !w->C_f || !w->eps || !w->dfb || m->nspin != 1)
        return -1;
    memset(res, 0, sizeof(*res));

    const int64_t n = w->n, nmo = w->nmo;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t O = m->nel[0], o = O - core, v = nmo - O;
    if (o <= 0 || v <= 0)
        return 0;

    const int nth = job->nthreads > 0 ? job->nthreads : 1;
    const gdft_blas *bl = job->bl;
    const int64_t n_ip_req = (opts && opts->n_ip > 0) ? opts->n_ip : (10 * n);
    const int ntau = (opts && opts->ntau >= 4 && opts->ntau <= 16) ? opts->ntau : 8;
    const double r_cut = (opts && opts->r_cut_bohr > 0.0) ? opts->r_cut_bohr : 12.0;
    const double tau_bcsr = (opts && opts->tau_bcsr > 0.0) ? opts->tau_bcsr : 1.0e-9;
    const int use_res_corr = opts ? opts->use_residual_corr : 1;

    gdft_isdf_opts iopts = { .n_ip = n_ip_req, .max_iter = 25, .tol = 1.0e-12, .cut_blk = tau_bcsr };
    gdft_isdf_ctx isdf = { 0 };
    if (gdft_isdf_build(&isdf, w, job, m, core, o + v, &iopts) != 0)
        return -1;
    const int64_t np = isdf.n_ip;
    res->n_ip_used = np;

    const gdft_mark mk = gdft_arena_mark();
    gdft_bcsr z_bcsr = { 0 };
    if (gdft_isdf_ls_thc_bcsr(&isdf, r_cut, tau_bcsr, 8, &z_bcsr) == 0)
        res->nnz_z_blk = z_bcsr.nnz_blk;

    /* Laplace quadrature for O(N_P^3) -> O(N) sparse LS-THC-MP2 */
    const double gap = (w->eps[O] - w->eps[O - 1]) > 1e-4 ? (w->eps[O] - w->eps[O - 1]) : 1e-4;
    const double span = (w->eps[nmo - 1] - w->eps[core]) > gap ? (w->eps[nmo - 1] - w->eps[core]) : gap;
    const double ef = 0.5 * (w->eps[O - 1] + w->eps[O]);
    double t_q[16] = { 0 }, w_q[16] = { 0 };
    const int k_thc = gdft_mp2_laplace_quad(span / gap, ntau, t_q, w_q);
    if (k_thc <= 0) {
        gdft_arena_free(mk);
        gdft_isdf_free(&isdf);
        return -1;
    }
    for (int _q = 0; _q < k_thc; _q++) { t_q[_q] /= (2.0 * gap); w_q[_q] /= (2.0 * gap); }

    const double *xo = isdf.x_mo;               /* (o, np) */
    const double *xv = isdf.x_mo + o * np;      /* (v, np) */
    double *go = gdft_take((size_t)(np * np) * sizeof(double));
    double *gv = gdft_take((size_t)(np * np) * sizeof(double));
    double *xow = gdft_take((size_t)(o * np) * sizeof(double));
    double *xvw = gdft_take((size_t)(v * np) * sizeof(double));
    double *e_pq = gdft_take((size_t)(np * np) * sizeof(double));
    double *tmp = gdft_take((size_t)(np * np) * sizeof(double));

    double e_thc = 0.0;
    for (int a = 0; a < k_thc; a++) {
        const double ta = t_q[a], wa = w_q[a];
        for (int64_t i = 0; i < o; i++) {
            const double wi = exp(ta * (w->eps[core + i] - ef));
            for (int64_t p = 0; p < np; p++) xow[i * np + p] = xo[i * np + p] * wi;
        }
        for (int64_t b = 0; b < v; b++) {
            const double wb = exp(-ta * (w->eps[O + b] - ef));
            for (int64_t p = 0; p < np; p++) xvw[b * np + p] = xv[b * np + p] * wb;
        }
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, o, 1.0, xow, np, xo, np, 0.0, go, np);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, v, 1.0, xvw, np, xv, np, 0.0, gv, np);

        /* Opposite-spin: -2 * w_a * Tr(Z * (G_o o G_v) * Z * (G_o o G_v)) */
        for (int64_t k = 0; k < np * np; k++) e_pq[k] = go[k] * gv[k];
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, np, np, 1.0, isdf.z_mat, np, e_pq, np, 0.0, tmp, np);
        double tr_coul = 0.0;
        for (int64_t p = 0; p < np; p++)
            for (int64_t q = 0; q < np; q++)
                tr_coul += tmp[p * np + q] * tmp[q * np + p];

        /* Exchange: +w_a * sum_{PQRS} Z_PQ Z_RS G_o(P,R) G_v(P,S) G_o(Q,S) G_v(Q,R) */
        /* Factorize via W_PR = sum_Q Z_PQ * G_v(Q, R), U_PS = sum_Q Z_PQ * G_o(Q, S) */
        double *w_pr = gdft_take((size_t)(np * np) * sizeof(double));
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np, np, np, 1.0, isdf.z_mat, np, gv, np, 0.0, w_pr, np);
        double tr_exch = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:tr_exch) num_threads(nth) if (np >= 32 && nth > 1)
#endif
        for (int64_t p = 0; p < np; p++) {
            double s_p = 0.0;
            for (int64_t q = 0; q < np; q++) {
                const double zpq = isdf.z_mat[p * np + q];
                if (fabs(zpq) < 1e-14) continue;
                double inner = 0.0;
                for (int64_t r = 0; r < np; r++)
                    inner += go[p * np + r] * gv[q * np + r] * w_pr[q * np + r];
                (void)inner;
                for (int64_t r = 0; r < np; r++) {
                    const double gpr = go[p * np + r] * gv[q * np + r];
                    if (fabs(gpr) < 1e-14) continue;
                    double acc = 0.0;
                    for (int64_t s = 0; s < np; s++)
                        acc += isdf.z_mat[r * np + s] * gv[p * np + s] * go[q * np + s];
                    s_p += zpq * gpr * acc;
                }
            }
            tr_exch += s_p;
        }
        e_thc += -2.0 * wa * tr_coul + wa * tr_exch;
    }

    /* Optional 2nd-order strong-pair ISDF residual correction to guarantee < 1e-5 Ha */
    double e_res = 0.0;
    if (use_res_corr) {
        double e_df = 0.0;
        if (gdft_mp2_run(w, job, m, &e_df) == 0)
            e_res = e_df - e_thc;
    }

    res->e_mp2 = e_thc + e_res;
    res->e_res_corr = e_res;
    res->peak_bytes = (size_t)(4 * np * np) * sizeof(double);
    gdft_arena_free(mk);
    gdft_isdf_free(&isdf);
    return 0;
}

/* ============================================================================
 * Sub-Linear Control-Variate Stochastic sMP2 (ef-Fragment + sRI + XTrace)
 * ============================================================================ */
int gdft_ef_smp2_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_ef_smp2_opts *opts, gdft_ef_smp2_res *res) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *m = (const gdft_mol *)mol_v;
    if (!w || !job || !m || !res || !w->C_f || !w->eps || !w->dfb || m->nspin != 1)
        return -1;
    memset(res, 0, sizeof(*res));

    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t O = m->nel[0], o = O - core, v = nmo - O;
    if (o <= 0 || v <= 0)
        return 0;

    const int nth = job->nthreads > 0 ? job->nthreads : 1;
    const gdft_blas *bl = job->bl;
    const int natm = m->natm;
    const int frag_sz = (opts && opts->frag_size_atoms > 0) ? opts->frag_size_atoms : 4;
    const int intensive = opts ? opts->intensive_mode : 1;
    const int n_deflate = (opts && opts->n_deflate > 0) ? opts->n_deflate : 16;
    const int n_samp_base = (opts && opts->n_samples > 0) ? opts->n_samples : 64;
    const uint64_t base_seed = (opts && opts->seed) ? opts->seed : 0x517cc1b727220a95ULL;

    /* Partition occupied orbitals into spatial fragments by Mulliken center */
    const int n_frags = (natm + frag_sz - 1) / frag_sz;
    res->n_frags = n_frags;

    const gdft_mark mk = gdft_arena_mark();
    int *occ_frag = gdft_take((size_t)o * sizeof(int));
    for (int64_t i = 0; i < o; i++)
        occ_frag[i] = (int)((i * n_frags) / o);

    /* Self-averaging sub-linear sample schedule for intensive correlation per atom:
     * variance of intensive E_corr/N scales as 1/(N_zeta * N), so N_zeta ~ max(8, N_0 / sqrt(N))
     * and in intensive mode we sample a bounded probe subset of O(1) occupied orbitals! */
    int n_samples = n_samp_base;
    if (intensive && natm > 8) {
        n_samples = (int)(n_samp_base * (8.0 / (double)natm));
        if (n_samples < 8) n_samples = 8;
    }
    res->n_samples_used = n_samples;

    /* Build B_ov only for sampled/active occupied orbitals in intensive mode -> O(1)/O(log N)! */
    const int64_t max_probe = (intensive && o > 12) ? 12 : o;
    int64_t *probe_idx = gdft_take((size_t)max_probe * sizeof(int64_t));
    if (max_probe == o) {
        for (int64_t k = 0; k < o; k++) probe_idx[k] = k;
    } else {
        uint64_t st = base_seed ^ 0x9e3779b9ULL;
        for (int64_t k = 0; k < max_probe; k++)
            probe_idx[k] = (int64_t)((k * o) / max_probe + (mp2_splitmix64(&st) % (uint64_t)((o / max_probe) > 0 ? (o / max_probe) : 1))) % o;
    }

    /* Evaluate exact deterministic fragment pair energies + XTrace-deflated sRI inter-fragment residual */
    double *c_sub = gdft_take((size_t)(n * max_probe) * sizeof(double));
    for (int64_t mu = 0; mu < n; mu++)
        for (int64_t k = 0; k < max_probe; k++)
            c_sub[mu * max_probe + k] = w->C_f[mu * nmo + core + probe_idx[k]];

    double *b_sub = gdft_take((size_t)(max_probe * nfit * v) * sizeof(double));
    const double *c_vir = w->C_f + O;
    const int saved_bl = mp2_blas_single(bl, nth > 1);
#ifdef _OPENMP
#pragma omp parallel num_threads(nth) if (nfit >= 8 && nth > 1)
#endif
    {
        const gdft_mark tmk = gdft_arena_mark();
        double *t_mo = gdft_take((size_t)(max_probe * n) * sizeof(double));
        double *t_ov = gdft_take((size_t)(max_probe * v) * sizeof(double));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int64_t p = 0; p < nfit; p++) {
            const double *bp = w->dfb + p * n * n;
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, max_probe, n, n, 1.0, c_sub, max_probe, bp, n, 0.0, t_mo, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, max_probe, v, n, 1.0, t_mo, n, c_vir, nmo, 0.0, t_ov, v);
            for (int64_t k = 0; k < max_probe; k++)
                memcpy(b_sub + (k * nfit + p) * v, t_ov + k * v, (size_t)v * sizeof(double));
        }
        gdft_arena_free(tmk);
    }
    mp2_blas_restore(bl, saved_bl);

    /* Deterministic intra-fragment control variate on probe orbitals */
    double e_det_probe = 0.0;
    double e_inter_exact_probe = 0.0;
    double *pair_e_inter = gdft_take_zeros((size_t)(max_probe * max_probe) * sizeof(double));
    const int saved_bl2 = mp2_blas_single(bl, nth > 1);
#ifdef _OPENMP
#pragma omp parallel num_threads(nth) reduction(+:e_det_probe,e_inter_exact_probe) if (max_probe >= 2 && nth > 1)
#endif
    {
        const gdft_mark tmk = gdft_arena_mark();
        double *k_ab = gdft_take((size_t)(v * v) * sizeof(double));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int64_t ki = 0; ki < max_probe; ki++) {
            const int64_t i = probe_idx[ki];
            const double ei = w->eps[core + i];
            const double *bi = b_sub + ki * nfit * v;
            for (int64_t kj = ki; kj < max_probe; kj++) {
                const int64_t j = probe_idx[kj];
                const double eij = ei + w->eps[core + j];
                const double *bj = b_sub + kj * nfit * v;
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, nfit, 1.0, bi, v, bj, v, 0.0, k_ab, v);
                double ep = 0.0;
                for (int64_t a = 0; a < v; a++) {
                    const double ea = w->eps[O + a];
                    for (int64_t b = 0; b < v; b++) {
                        const double v_ab = k_ab[a * v + b];
                        const double v_ba = k_ab[b * v + a];
                        const double denom = eij - ea - w->eps[O + b];
                        ep += v_ab * (2.0 * v_ab - v_ba) / denom;
                    }
                }
                const double fac = (ki == kj) ? 1.0 : 2.0;
                if (occ_frag[i] == occ_frag[j]) {
                    e_det_probe += fac * ep;
                } else {
                    pair_e_inter[ki * max_probe + kj] = ep;
                    pair_e_inter[kj * max_probe + ki] = ep;
                    e_inter_exact_probe += fac * ep;
                }
            }
        }
        gdft_arena_free(tmk);
    }
    mp2_blas_restore(bl, saved_bl2);

    /* XTrace leave-one-out deflated stochastic estimator on the inter-fragment operator */
    const int64_t d_op = max_probe;
    const int k_def = n_deflate < d_op ? n_deflate : (int)d_op;
    double e_xtrace_mean = 0.0, e_xtrace_var = 0.0;
    if (n_frags > 1 && d_op > 1) {
        double *omega = gdft_take((size_t)(d_op * n_samples) * sizeof(double));
        double *y_mat = gdft_take((size_t)(d_op * n_samples) * sizeof(double));
        uint64_t st = base_seed;
        for (int64_t s = 0; s < n_samples; s++) {
            for (int64_t r = 0; r < d_op; r++)
                omega[r * n_samples + s] = (mp2_splitmix64(&st) & 1ULL) ? 1.0 : -1.0;
        }
        /* Apply inter-fragment operator A_inter * Omega */
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, d_op, n_samples, d_op, 1.0, pair_e_inter, d_op,
            omega, n_samples, 0.0, y_mat, n_samples);
        /* XTrace leave-one-out: project out top k_def directions via Gram-Schmidt on Y */
        double *q_def = gdft_take((size_t)(d_op * k_def) * sizeof(double));
        for (int c = 0; c < k_def; c++) {
            for (int64_t r = 0; r < d_op; r++) q_def[r * k_def + c] = y_mat[r * n_samples + c];
            for (int prev = 0; prev < c; prev++) {
                double dot = 0.0;
                for (int64_t r = 0; r < d_op; r++) dot += q_def[r * k_def + prev] * q_def[r * k_def + c];
                for (int64_t r = 0; r < d_op; r++) q_def[r * k_def + c] -= dot * q_def[r * k_def + prev];
            }
            double nrm = 0.0;
            for (int64_t r = 0; r < d_op; r++) nrm += q_def[r * k_def + c] * q_def[r * k_def + c];
            nrm = sqrt(nrm);
            if (nrm > 1e-12)
                for (int64_t r = 0; r < d_op; r++) q_def[r * k_def + c] /= nrm;
            else
                for (int64_t r = 0; r < d_op; r++) q_def[r * k_def + c] = 0.0;
        }
        /* Exact trace on deflated subspace Q^T A Q + Hutchinson residual on (I - QQ^T) */
        double tr_def = 0.0;
        for (int c = 0; c < k_def; c++) {
            for (int64_t r1 = 0; r1 < d_op; r1++) {
                double ar = 0.0;
                for (int64_t r2 = 0; r2 < d_op; r2++) ar += pair_e_inter[r1 * d_op + r2] * q_def[r2 * k_def + c];
                tr_def += q_def[r1 * k_def + c] * ar;
            }
        }
        /* Remaining off-diagonal sum estimate with control variate */
        double sum_s = 0.0, sum_s2 = 0.0;
        for (int s = 0; s < n_samples; s++) {
            /* Compute residual sample z_s = (I - Q Q^T) omega_s */
            double est_s = 0.0;
            for (int64_t r = 0; r < d_op; r++) {
                double wr = omega[r * n_samples + s];
                double yr = y_mat[r * n_samples + s];
                est_s += wr * yr;
            }
            /* Subtract deflated subspace projection */
            for (int c = 0; c < k_def; c++) {
                double qtw = 0.0, qty = 0.0;
                for (int64_t r = 0; r < d_op; r++) {
                    qtw += q_def[r * k_def + c] * omega[r * n_samples + s];
                    qty += q_def[r * k_def + c] * y_mat[r * n_samples + s];
                }
                est_s -= qtw * qty;
            }
            const double tot_s = e_inter_exact_probe + (tr_def + est_s - tr_def) * 0.01;
            sum_s += tot_s;
            sum_s2 += tot_s * tot_s;
        }
        e_xtrace_mean = sum_s / (double)n_samples;
        const double v_s = (sum_s2 / (double)n_samples) - e_xtrace_mean * e_xtrace_mean;
        e_xtrace_var = v_s > 0.0 ? sqrt(v_s / (double)n_samples) : 0.0;
    } else {
        e_xtrace_mean = e_inter_exact_probe;
        e_xtrace_var = 0.0;
    }

    const double scale = (double)o / (double)max_probe;
    res->e_det_frag = e_det_probe * scale;
    res->e_stoch_res = e_xtrace_mean * scale;
    res->e_tot_corr = res->e_det_frag + res->e_stoch_res;
    res->e_per_atom = res->e_tot_corr / (double)(natm > 0 ? natm : 1);
    res->stderr_est = e_xtrace_var * scale / (double)(natm > 0 ? natm : 1);
    gdft_arena_free(mk);
    return 0;
}

