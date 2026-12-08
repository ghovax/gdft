/* One-electron properties of a wave function: orbital energies and irreps, Mulliken charge and spin populations, the
 * energy components and the Cartesian moments about the origin of the coordinates. */
#include "../priv.h"
#include "gdft_arena.h"

double *gdft_vec_ints(int64_t fn, const gdft_mol *m, double *env, int comp, int nthreads) {
    const int64_t n = m->nao, len = (int64_t)comp * n * n;
    const int64_t shs[2] = { 0, m->nbas };
    const int64_t wsize = gdft_query_work(fn, 2, m->atm, m->natm, m->bas, m->nbas, env);
    double *out = calloc((size_t)len, sizeof(double));
    if (out)
        gdft_int_mat(fn, 0, wsize, out, m->ao_offs, shs, shs, 0, comp, n, n, m->atm, m->natm, m->bas, m->nbas, env,
            nthreads);
    return out;
}

static double trace_of(const double *restrict dens, const double *restrict op, int64_t len) {
    double sum = 0.0;
    for (int64_t e = 0; e < len; e++)
        sum += dens[e] * op[e];
    return sum;
}

/* exponents of x, y and z of the moments in Gaussian's order: dipole, quadrupole, octapole, hexadecapole */
static const char *const MOMS[GDFT_NMOM] = {
    "x",
    "y",
    "z",
    "xx",
    "yy",
    "zz",
    "xy",
    "xz",
    "yz",
    "xxx",
    "yyy",
    "zzz",
    "xyy",
    "xxy",
    "xxz",
    "xzz",
    "yzz",
    "yyz",
    "xyz",
    "xxxx",
    "yyyy",
    "zzzz",
    "xxxy",
    "xxxz",
    "yyyx",
    "yyyz",
    "zzzx",
    "zzzy",
    "xxyy",
    "xxzz",
    "yyzz",
    "xxyz",
    "yyxz",
    "zzxy",
};

/* nuclear minus electronic moments of every rank, and the electronic spatial extent */
static int moms(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, gdft_prop *p) {
    const int64_t fns[4] = { job->ci->r, job->ci->rr, job->ci->rrr, job->ci->rrrr };
    const int64_t nn = (int64_t)m->nao * m->nao;
    const gdft_mark pmk = gdft_arena_mark();
    double *env = gdft_take((size_t)m->env_len * sizeof(double));
    if (!env) {
        gdft_arena_free(pmk);
        return -1;
    }
    memcpy(env, m->env, (size_t)m->env_len * sizeof(double));
    /* libcint reads the common origin at env[1..3] */
    env[1] = env[2] = env[3] = 0.0;
    int status = 0;
    for (int rank = 1, at = 0, comp = 3; rank <= 4 && !status; rank++, comp *= 3) {
        if (!fns[rank - 1])
            break;
        double *ints = gdft_vec_ints(fns[rank - 1], m, env, comp, job->nthreads);
        if (!ints) {
            status = -1;
            break;
        }
        for (; at < GDFT_NMOM && (int)strlen(MOMS[at]) == rank; at++) {
            int idx = 0;
            for (int k = 0; k < rank; k++)
                idx = 3 * idx + (MOMS[at][k] - 'x');
            double nuc = 0.0;
            for (int a = 0; a < m->natm; a++) {
                double term = (double)m->zval[a];
                for (int k = 0; k < rank; k++)
                    term *= m->xyz_f[3 * a + MOMS[at][k] - 'x'];
                nuc += term;
            }
            p->mom[at] = nuc - trace_of(w->D_f, ints + idx * nn, nn);
        }
        if (rank == 2) {
            p->r2 = 0.0;
            for (int k = 0; k < 3; k++)
                p->r2 += trace_of(w->D_f, ints + 4 * k * nn, nn);
        }
        free(ints);
    }
    gdft_arena_free(pmk);
    return status;
}

/* fractional Mulliken atom weights of one orbital set: f[k*na+A] sums C[mu,k]*SC[mu,k]/norm_k over the functions
 * of atom A with SC = S*C and norm_k the same sum over all atoms (1 for S-orthonormal orbitals); the helper zeroes
 * its output buffer on entry like condense, zero rows stay zero */
void gdft_mo_weights(const double *C, const double *SC, int64_t n, int64_t nmo, const int64_t *ao_sh,
    const int64_t *sh_atm, int natm, double *f) {
    memset(f, 0, (size_t)nmo * (size_t)natm * sizeof(double));
    for (int64_t k = 0; k < nmo; k++) {
        double norm = 0.0;
        for (int64_t mu = 0; mu < n; mu++)
            norm += C[mu * nmo + k] * SC[mu * nmo + k];
        if (!(norm > 0.0))
            continue;
        for (int64_t mu = 0; mu < n; mu++) {
            const int a = (int)sh_atm[ao_sh[mu]];
            if (a >= 0 && a < natm)
                f[k * natm + a] += C[mu * nmo + k] * SC[mu * nmo + k] / norm;
        }
    }
}

/* overlap populations of the density dens condensed to atoms */
static void condense(const gdft_mol *m, const double *dens, const double *ovlp, double *cond) {
    const int64_t n = m->nao;
    const int natm = m->natm;
    memset(cond, 0, (size_t)natm * natm * sizeof(double));
    /* the functions of an atom are consecutive, so every row condenses by contiguous dot products */
    for (int64_t j0 = 0, j1; j0 < n; j0 = j1) {
        const int atom = m->sh_atm[m->ao_sh[j0]];
        for (j1 = j0 + 1; j1 < n && m->sh_atm[m->ao_sh[j1]] == atom;)
            j1++;
        for (int64_t i = 0; i < n; i++)
            cond[m->sh_atm[m->ao_sh[i]] * natm + atom] += trace_of(dens + i * n + j0, ovlp + i * n + j0, j1 - j0);
    }
}

/* orbital energies and irreps of both spins, and the spin populations */
static int spin_props(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const double *ovlp, gdft_prop *p) {
    const int64_t n = m->nao, nn = n * n, nmo = w->nmo;
    const gdft_mark dmk = gdft_arena_mark();
    double *diff = gdft_take((size_t)nn * sizeof(double));
    if (!p->eps_b || !p->irr_b || !p->spin || !diff) {
        gdft_arena_free(dmk);
        return -1;
    }
    for (int64_t i = 0; i < nn; i++)
        diff[i] = w->Ds_f[i] - w->Ds_f[nn + i];
    condense(m, diff, ovlp, p->spin);
    gdft_arena_free(dmk);
    for (int i = 0; i < p->nmo; i++)
        p->eps_b[i] = (double)w->eps[n + i], p->irr_b[i] = -1;
    if (job->nosymm)
        return 0;
    gdft_prop beta = *p;
    beta.irr = p->irr_b, beta.nirr = 0;
    return gdft_sym_orbs(m, job->bl, w->C_f + n * nmo, nmo, p->nmo, job->nthreads, &beta);
}

int gdft_prop_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, gdft_prop *p) {
    GDFT_SPAN_FN("drv");
    const int64_t n = m->nao, nn = n * n, nmo = w->nmo;
    const int natm = m->natm, ns = m->nspin;
    p->nmo = (int)(nmo < p->cap ? nmo : p->cap), p->nirr = 0;
    p->nocc = m->nel[0], p->nbeta = m->nel[1], p->nspin = ns;
    for (int i = 0; i < p->nmo; i++)
        p->eps[i] = (double)w->eps[i], p->irr[i] = -1;
    double *ovlp = gdft_vec_ints(job->ci->ovlp, m, m->env, 1, job->nthreads);
    double *kin = gdft_vec_ints(job->ci->kin, m, m->env, 1, job->nthreads);
    double *nuc = gdft_vec_ints(job->ci->nuc, m, m->env, 1, job->nthreads);
    const gdft_mark rmk = gdft_arena_mark();
    double *occ_kin = gdft_take((size_t)(n * m->nocc + 1) * sizeof(double));
    int status = ovlp && kin && nuc && occ_kin ? 0 : -1;
    if (!status) {
        p->ke = trace_of(w->D_f, kin, nn), p->en = trace_of(w->D_f, nuc, nn);
        if (p->cond)
            condense(m, w->D_f, ovlp, p->cond);
        status = moms(w, job, m, p);
    }
    if (!status && !job->nosymm)
        status = gdft_sym_orbs(m, job->bl, w->C_f, nmo, p->nmo, job->nthreads, p);
    if (!status && ns == 2)
        status = spin_props(w, job, m, ovlp, p);
    if (!status) {
        /* kinetic energy of the occupied orbitals of every irrep, doubly occupied ones counting twice */
        memset(p->sym_ke, 0, sizeof(p->sym_ke));
        for (int s = 0; s < ns && p->nirr; s++) {
            const int64_t no = m->nel[s];
            const int *irr = s ? p->irr_b : p->irr;
            const double *c = w->C_f + s * n * nmo;
            if (!no)
                continue;
            job->bl->dgemm(101, 111, 111, n, no, n, 1.0, kin, n, c, nmo, 0.0, occ_kin, no);
            for (int i = 0; i < no && i < p->nmo; i++) {
                double one = 0.0;
                for (int64_t r = 0; r < n; r++)
                    one += c[r * nmo + i] * occ_kin[r * no + i];
                if (irr[i] >= 0)
                    p->sym_ke[irr[i]] += (ns == 1 ? 2.0 : 1.0) * one;
            }
        }
    }
    if (!status && job->pop_mo && p->mopop) {
        /* fractional per-MO Mulliken atom weights, spin sets stacked; Pop=Orbitals stays loud until A wires it */
        double *sct = gdft_take((size_t)n * (size_t)p->nmo * sizeof(double));
        if (!sct)
            status = -1;
        else {
            for (int s = 0; s < ns && !status; s++) {
                const double *c = w->C_f + (int64_t)s * n * nmo;
                job->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, p->nmo, n, 1.0, ovlp, n, c, nmo, 0.0,
                    sct, p->nmo);
                gdft_mo_weights(c, sct, n, p->nmo, m->ao_sh, m->sh_atm, natm,
                    p->mopop + (int64_t)s * p->nmo * natm);
            }
        }
    }
    free(ovlp), free(kin), free(nuc);
    gdft_arena_free(rmk);
    return status;
}
