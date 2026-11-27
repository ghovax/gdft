/* One-electron properties of a closed-shell wave function: orbital energies and irreps, Mulliken populations, the
 * energy components and the Cartesian moments about the origin of the coordinates. */
#include "priv.h"

float *gdft_vec_ints(int64_t fn, const gdft_mol *m, double *env, int comp, int nthreads) {
    const int64_t n = m->nao, len = (int64_t)comp * n * n;
    const int64_t shs[2] = {0, m->nbas};
    const int64_t wsize = gdft_query_work(fn, 2, m->atm, m->natm, m->bas, m->nbas, env);
    double *wide = calloc((size_t)len, sizeof(double)); /* libcint buffer */
    float *out = malloc((size_t)len * sizeof(float));
    if (wide && out) {
        gdft_int_mat(fn, 0, wsize, wide, m->ao_offs, shs, shs, 0, comp, n, n, m->atm, m->natm, m->bas, m->nbas, env,
                     nthreads);
        for (int64_t i = 0; i < len; i++) out[i] = (float)wide[i];
    } else {
        free(out);
        out = NULL;
    }
    free(wide);
    return out;
}

static float trace_of(const float *restrict dens, const float *restrict op, int64_t len) {
    float sum = 0.0f;
    for (int64_t e = 0; e < len; e++) sum += dens[e] * op[e];
    return sum;
}

/* exponents of x, y and z of the moments in Gaussian's order: dipole, quadrupole, octapole, hexadecapole */
static const char *const MOMS[GDFT_NMOM] = {
    "x",    "y",    "z",    "xx",   "yy",   "zz",   "xy",   "xz",   "yz",   "xxx",  "yyy",  "zzz",
    "xyy",  "xxy",  "xxz",  "xzz",  "yzz",  "yyz",  "xyz",  "xxxx", "yyyy", "zzzz", "xxxy", "xxxz",
    "yyyx", "yyyz", "zzzx", "zzzy", "xxyy", "xxzz", "yyzz", "xxyz", "yyxz", "zzxy",
};

/* nuclear minus electronic moments of every rank, and the electronic spatial extent */
static int moms(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, gdft_prop *p) {
    const int64_t fns[4] = {job->ci->r, job->ci->rr, job->ci->rrr, job->ci->rrrr};
    const int64_t nn = (int64_t)m->nao * m->nao;
    double *env = malloc((size_t)m->env_len * sizeof(double)); /* libcint env */
    if (!env) return -1;
    memcpy(env, m->env, (size_t)m->env_len * sizeof(double));
    /* libcint reads the common origin at env[1..3] */
    env[1] = env[2] = env[3] = 0.0;
    int status = 0;
    for (int rank = 1, at = 0, comp = 3; rank <= 4 && !status; rank++, comp *= 3) {
        if (!fns[rank - 1]) break;
        float *ints = gdft_vec_ints(fns[rank - 1], m, env, comp, job->nthreads);
        if (!ints) {
            status = -1;
            break;
        }
        for (; at < GDFT_NMOM && (int)strlen(MOMS[at]) == rank; at++) {
            int idx = 0;
            for (int k = 0; k < rank; k++) idx = 3 * idx + (MOMS[at][k] - 'x');
            float nuc = 0.0f;
            for (int a = 0; a < m->natm; a++) {
                float term = (float)m->zval[a];
                for (int k = 0; k < rank; k++) term *= m->xyz_f[3 * a + MOMS[at][k] - 'x'];
                nuc += term;
            }
            p->mom[at] = nuc - trace_of(w->D_f, ints + idx * nn, nn);
        }
        if (rank == 2) {
            p->r2 = 0.0f;
            for (int k = 0; k < 3; k++) p->r2 += trace_of(w->D_f, ints + 4 * k * nn, nn);
        }
        free(ints);
    }
    free(env);
    return status;
}

int gdft_prop_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, gdft_prop *p) {
    GDFT_SPAN_FN("drv");
    const int64_t n = m->nao, nn = n * n, nmo = w->nmo;
    const int natm = m->natm;
    p->nmo = (int)(nmo < p->cap ? nmo : p->cap), p->nocc = m->nocc, p->nirr = 0;
    for (int i = 0; i < p->nmo; i++) p->eps[i] = (float)w->eps[i], p->irr[i] = -1;
    float *ovlp = gdft_vec_ints(job->ci->ovlp, m, m->env, 1, job->nthreads);
    float *kin = gdft_vec_ints(job->ci->kin, m, m->env, 1, job->nthreads);
    float *nuc = gdft_vec_ints(job->ci->nuc, m, m->env, 1, job->nthreads);
    float *occ_kin = malloc((size_t)(n * m->nocc + 1) * sizeof(float));
    int status = ovlp && kin && nuc && occ_kin ? 0 : -1;
    if (!status) {
        p->ke = trace_of(w->D_f, kin, nn), p->en = trace_of(w->D_f, nuc, nn);
        memset(p->cond, 0, (size_t)natm * natm * sizeof(float));
        /* the functions of an atom are consecutive, so every row condenses by contiguous dot products */
        for (int64_t j0 = 0, j1; j0 < n; j0 = j1) {
            const int atom = m->sh_atm[m->ao_sh[j0]];
            for (j1 = j0 + 1; j1 < n && m->sh_atm[m->ao_sh[j1]] == atom;) j1++;
            for (int64_t i = 0; i < n; i++)
                p->cond[m->sh_atm[m->ao_sh[i]] * natm + atom] +=
                    trace_of(w->D_f + i * n + j0, ovlp + i * n + j0, j1 - j0);
        }
        status = moms(w, job, m, p);
    }
    if (!status && !job->nosymm) status = gdft_sym_orbs(m, job->bl, w->C_f, nmo, p->nmo, job->nthreads, p);
    if (!status) {
        /* kinetic energy of the doubly occupied orbitals of every irrep */
        memset(p->sym_ke, 0, sizeof(p->sym_ke));
        if (p->nirr && m->nocc) {
            job->bl->sgemm(101, 111, 111, n, m->nocc, n, 1.0f, kin, n, w->C_f, nmo, 0.0f, occ_kin, m->nocc);
            for (int i = 0; i < m->nocc && i < p->nmo; i++) {
                float one = 0.0f;
                for (int64_t r = 0; r < n; r++) one += w->C_f[r * nmo + i] * occ_kin[r * m->nocc + i];
                if (p->irr[i] >= 0) p->sym_ke[p->irr[i]] += 2.0f * one;
            }
        }
    }
    free(ovlp), free(kin), free(nuc), free(occ_kin);
    return status;
}
