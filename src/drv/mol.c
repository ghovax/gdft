/* Molecule setup: libcint tables and the XC basis view of a geometry in a given basis. */
#include "priv.h"
#include "tbls.h"

static const gdft_elem *find_elem(const gdft_job *job, int z) {
    for (int i = 0; i < job->nelem; i++)
        if (job->elems[i].z == z && strcmp(job->elems[i].basis, job->basis) == 0)
            return &job->elems[i];
    return NULL;
}

void gdft_mol_free(gdft_mol *m) {
    free(m->atm);
    free(m->bas);
    free(m->z);
    free(m->env);
    free(m->zval);
    free(m->sym_z);
    free(m->ecp);
    free(m->xyz_d);
    free(m->xyz_f);
    free(m->ao_offs);
    free(m->ao_sh);
    free(m->sh_atm);
    free(m->ctrs);
    free(m->expn);
    free(m->coeffs);
    free(m->min_exp);
    free(m->atoms);
    free(m->lmom);
    free(m->prim0);
    free(m->nprim);
    free(m->c0);
    free(m->nctr);
    free(m->fn0);
    free(m->nfn);
}

int gdft_mol_init(gdft_mol *m, const gdft_job *job) {
    memset(m, 0, sizeof(*m));
    const int natm = job->natm;
    if (natm <= 0)
        return -1;
    m->natm = natm;
    m->z = calloc((size_t)natm, sizeof(int));
    m->xyz_d = calloc((size_t)(3 * natm), sizeof(double));
    m->xyz_f = calloc((size_t)(3 * natm), sizeof(double));
    m->atm = calloc((size_t)(natm * ATM_SLOTS), sizeof(int));
    m->zval = calloc((size_t)natm, sizeof(int));
    m->sym_z = calloc((size_t)natm, sizeof(int));
    m->ecp = calloc((size_t)natm, sizeof(*m->ecp));
    if (!m->z || !m->xyz_d || !m->xyz_f || !m->atm || !m->zval || !m->sym_z || !m->ecp)
        return -1;

    int total_z = 0;
    for (int a = 0; a < natm; a++) {
        if (job->z[a] <= 0)
            return -1;
        m->z[a] = job->z[a];
        const gdft_elem *eb = find_elem(job, m->z[a]);
        if (!eb)
            return -1;
        m->ecp[a] = eb->ecp;
        m->necp += eb->ecp != NULL;
        const int is_ghost = (job->ghost && job->ghost[a]) ? 1 : 0;
        m->zval[a] = is_ghost ? 0 : (m->z[a] - (eb->ecp ? eb->ecp->ncore : 0));
        m->sym_z[a] = is_ghost ? (m->z[a] > 0 ? -m->z[a] : -1) : m->z[a];
        if (m->zval[a] < 0)
            return -1;
        total_z += m->zval[a];
    }
    for (int i = 0; i < 3 * natm; i++) {
        m->xyz_d[i] = job->xyz[i];
        m->xyz_f[i] = (double)job->xyz[i];
    }
    m->nelec = total_z - job->charge;
    const int unpaired = (job->smult > 1 ? job->smult : 1) - 1;
    m->nspin = (job->unres || job->rohf) ? 2 : 1;
    if (m->nelec < unpaired || (m->nelec - unpaired) % 2 || (unpaired && !job->unres && !job->rohf))
        return -1;
    m->nel[0] = (m->nelec + unpaired) / 2, m->nel[1] = m->nelec - m->nel[0];
    m->nocc = m->nel[0];

    int nbas = 0, nprim_tot = 0, ncoeff_tot = 0, nao = 0;
    for (int a = 0; a < natm; a++) {
        const gdft_elem *eb = find_elem(job, m->z[a]);
        for (int s = 0; s < eb->nshell; s++)
            if (eb->shs[s].l > (job->cartd ? XC_CART_LMAX : XC_LMAX))
                return -1;
        nbas += eb->nshell;
        for (int s = 0; s < eb->nshell; s++) {
            const gdft_sh *sh = &eb->shs[s];
            nprim_tot += sh->nprim;
            ncoeff_tot += sh->nprim * sh->nctr;
            nao += sh->nctr * gdft_nfn(sh->l, job->cartd);
        }
    }
    m->nbas = nbas;
    m->nao = nao;
    m->bas = calloc((size_t)(nbas * BAS_SLOTS), sizeof(int));
    int env_cap = PTR_ENV_START + 3 * natm + nprim_tot + ncoeff_tot + 64;
    m->env = calloc((size_t)env_cap, sizeof(double));
    int off = PTR_ENV_START;
    for (int a = 0; a < natm; a++) {
        m->atm[a * ATM_SLOTS + CHARGE_OF] = m->zval[a];
        m->atm[a * ATM_SLOTS + PTR_COORD] = off;
        m->env[off++] = m->xyz_d[3 * a + 0];
        m->env[off++] = m->xyz_d[3 * a + 1];
        m->env[off++] = m->xyz_d[3 * a + 2];
    }

    m->ao_offs = calloc((size_t)(nbas + 1), sizeof(int64_t));
    m->ao_sh = calloc((size_t)nao, sizeof(int64_t));
    m->sh_atm = calloc((size_t)nbas, sizeof(int64_t));
    m->ctrs = calloc((size_t)(3 * nbas), sizeof(double));
    m->atoms = calloc((size_t)nbas, sizeof(int64_t));
    m->lmom = calloc((size_t)nbas, sizeof(int64_t));
    m->prim0 = calloc((size_t)nbas, sizeof(int64_t));
    m->nprim = calloc((size_t)nbas, sizeof(int64_t));
    m->c0 = calloc((size_t)nbas, sizeof(int64_t));
    m->nctr = calloc((size_t)nbas, sizeof(int64_t));
    m->expn = calloc((size_t)nprim_tot, sizeof(double));
    m->coeffs = calloc((size_t)ncoeff_tot, sizeof(double));
    m->min_exp = calloc((size_t)nbas, sizeof(double));
    m->fn0 = calloc((size_t)nbas, sizeof(int64_t));
    m->nfn = calloc((size_t)nbas, sizeof(int64_t));

    int sh_idx = 0, p_off = 0, c_off = 0, ao_cur = 0;
    for (int a = 0; a < natm; a++) {
        const gdft_elem *eb = find_elem(job, m->z[a]);
        for (int s = 0; s < eb->nshell; s++) {
            const gdft_sh *sh = &eb->shs[s];
            m->bas[sh_idx * BAS_SLOTS + ATOM_OF] = a;
            m->bas[sh_idx * BAS_SLOTS + ANG_OF] = sh->l;
            m->bas[sh_idx * BAS_SLOTS + NPRIM_OF] = sh->nprim;
            m->bas[sh_idx * BAS_SLOTS + NCTR_OF] = sh->nctr;
            m->bas[sh_idx * BAS_SLOTS + PTR_EXP] = off;
            double min_e = 1e30;
            for (int i = 0; i < sh->nprim; i++) {
                m->env[off++] = sh->expn[i];
                m->expn[p_off + i] = (double)sh->expn[i];
                if ((double)sh->expn[i] < min_e)
                    min_e = (double)sh->expn[i];
            }
            m->bas[sh_idx * BAS_SLOTS + PTR_COEFF] = off;
            for (int i = 0; i < sh->nprim * sh->nctr; i++) {
                m->env[off++] = sh->coeffs[i];
                m->coeffs[c_off + i] = (double)sh->coeffs[i];
            }
            int nf = sh->nctr * gdft_nfn(sh->l, job->cartd);
            m->ao_offs[sh_idx] = ao_cur;
            for (int f = 0; f < nf; f++)
                m->ao_sh[ao_cur + f] = sh_idx;
            m->sh_atm[sh_idx] = a;
            m->ctrs[3 * sh_idx + 0] = m->xyz_f[3 * a + 0];
            m->ctrs[3 * sh_idx + 1] = m->xyz_f[3 * a + 1];
            m->ctrs[3 * sh_idx + 2] = m->xyz_f[3 * a + 2];
            m->atoms[sh_idx] = a;
            m->lmom[sh_idx] = sh->l;
            m->prim0[sh_idx] = p_off;
            m->nprim[sh_idx] = sh->nprim;
            m->c0[sh_idx] = c_off;
            m->nctr[sh_idx] = sh->nctr;
            m->min_exp[sh_idx] = min_e;
            m->fn0[sh_idx] = ao_cur;
            m->nfn[sh_idx] = nf;

            p_off += sh->nprim;
            c_off += sh->nprim * sh->nctr;
            ao_cur += nf;
            sh_idx++;
        }
    }
    m->ao_offs[nbas] = ao_cur;
    m->env_len = off;
    m->xc_basis = (gdft_xcbas) {
        m->ctrs, m->atoms, m->lmom, m->prim0, m->nprim, m->c0, m->nctr,
        m->expn, m->coeffs, m->min_exp, m->fn0, m->nfn,
        XC_NMONO, XC_MPOW, XC_ROW_OFFS, XC_TERM0, XC_TERM_C, XC_TERM_MONO, XC_TERM_NR,
        nbas, nao, XC_NMONOMIAL, 30.0, job->cartd ? XC_CARTD : 0
    };
    return 0;
}
