/* What a molecular calculation leaves in its checkpoint. */
#include "priv.h"
#include <stdio.h>

/* resizes *ptr; the checkpoint owns the buffer */
static int resize_buf(void *ptr, size_t bytes) {
    void *grown = realloc(*(void **)ptr, bytes ? bytes : 1);
    if (!grown)
        return -1;
    *(void **)ptr = grown;
    return 0;
}

#define FIT(field, count) resize_buf(&(field), (size_t)(count) * sizeof(*(field)))

int gdft_ck_fill(gdft_ckpt *ck, const gdft_job *job, const gdft_mol *m, const gdft_wfn *w, double energy) {
    const int natm = m->natm;
    const int64_t n = w->n, nmo = w->nmo;
    int nshell = 0, nprim = 0;
    for (int s = 0; s < m->nbas; s++) {
        const int *b = m->bas + s * BAS_SLOTS;
        nshell += b[NCTR_OF], nprim += b[NCTR_OF] * b[NPRIM_OF];
    }
    if (FIT(ck->z, natm) || FIT(ck->ncore, natm) || FIT(ck->xyz, 3 * natm) || FIT(ck->mo, n * nmo) || FIT(ck->eps, nmo) || FIT(ck->dens, n * n) || FIT(ck->sh_atom, nshell) || FIT(ck->sh_l, nshell) || FIT(ck->sh_nprim, nshell) || FIT(ck->expn, nprim) || FIT(ck->coeffs, nprim))
        return -1;
    free(ck->grad);
    ck->grad = NULL;
    /* the record is present only for Cartesian d shells */
    free(ck->cartd);
    ck->cartd = job->cartd ? malloc(sizeof(*ck->cartd)) : NULL;
    if (job->cartd && !ck->cartd)
        return -1;
    if (ck->cartd)
        *ck->cartd = 1;
    ck->natm = natm, ck->charge = job->charge, ck->mult = job->smult > 1 ? job->smult : 1, ck->energy = energy;
    /* the beta records are present only for an unrestricted wave function */
    free(ck->mo_b), free(ck->eps_b), free(ck->spin_dens);
    ck->mo_b = ck->eps_b = ck->spin_dens = NULL;
    if (m->nspin == 2) {
        if (FIT(ck->mo_b, n * nmo) || FIT(ck->eps_b, nmo) || FIT(ck->spin_dens, n * n))
            return -1;
        memcpy(ck->mo_b, w->C_f + n * nmo, (size_t)(n * nmo) * sizeof(double));
        for (int64_t k = 0; k < nmo; k++)
            ck->eps_b[k] = (double)w->eps[n + k];
        for (int64_t i = 0; i < n * n; i++)
            ck->spin_dens[i] = w->Ds_f[i] - w->Ds_f[n * n + i];
    }
    ck->nao = (int32_t)n, ck->nmo = (int32_t)nmo, ck->nshell = nshell, ck->nprim = nprim;
    snprintf(ck->basis, sizeof(ck->basis), "%s", job->basis);
    for (int a = 0; a < natm; a++)
        ck->z[a] = job->z[a], ck->ncore[a] = job->z[a] - m->zval[a];
    memcpy(ck->xyz, job->xyz, (size_t)(3 * natm) * sizeof(double));
    memcpy(ck->mo, w->C_f, (size_t)(n * nmo) * sizeof(double));
    for (int64_t k = 0; k < nmo; k++)
        ck->eps[k] = (double)w->eps[k];
    memcpy(ck->dens, w->D_f, (size_t)(n * n) * sizeof(double));
    for (int s = 0, out = 0, p = 0; s < m->nbas; s++) {
        const int *b = m->bas + s * BAS_SLOTS;
        for (int c = 0; c < b[NCTR_OF]; c++, out++) {
            ck->sh_atom[out] = b[ATOM_OF], ck->sh_l[out] = b[ANG_OF], ck->sh_nprim[out] = b[NPRIM_OF];
            for (int k = 0; k < b[NPRIM_OF]; k++, p++) {
                ck->expn[p] = m->env[b[PTR_EXP] + k];
                ck->coeffs[p] = m->env[b[PTR_COEFF] + c * b[NPRIM_OF] + k];
            }
        }
    }
    return 0;
}

int gdft_ck_grad(gdft_ckpt *ck, const double *grad) {
    if (FIT(ck->grad, 3 * ck->natm))
        return -1;
    memcpy(ck->grad, grad, (size_t)(3 * ck->natm) * sizeof(double));
    return 0;
}

void gdft_ck_write(const gdft_job *job, gdft_res *res) {
    if (job->ck && job->ck_path && gdft_ckpt_save(job->ck, job->ck_path) != GDFT_CK_OK)
        res->ck_fail++;
}
