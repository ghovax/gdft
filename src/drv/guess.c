#include "priv.h"

/* Superposition of Atomic Densities (SAD) initial guess via 1-atom RHF per unique element. */
void gdft_sad_guess(const gdft_mol *m, const gdft_cint *ci, const gdft_blas *bl, double *D_d) {
    int64_t n = m->nao;
    memset(D_d, 0, (size_t)(n * n) * sizeof(double));
    int done_z[128] = {0};
    double *atom_d[128] = {0};
    int64_t atom_n[128] = {0};
    for (int a = 0; a < m->natm; a++) {
        int z = m->z[a];
        if (z <= 0 || z >= 128) continue;
        if (!done_z[z]) {
            done_z[z] = 1;
            int sh0 = -1, sh1 = -1;
            for (int s = 0; s < m->nbas; s++) {
                if (m->bas[s * BAS_SLOTS + ATOM_OF] == a) {
                    if (sh0 < 0) sh0 = s;
                    sh1 = s + 1;
                }
            }
            if (sh0 < 0) continue;
            int64_t na = m->ao_offs[sh1] - m->ao_offs[sh0], na2 = na * na;
            int64_t ao0 = m->ao_offs[sh0];
            int atm_1[6];
            memcpy(atm_1, m->atm + a * ATM_SLOTS, ATM_SLOTS * sizeof(int));
            int nsh_a = sh1 - sh0;
            int *bas_1 = malloc((size_t)(nsh_a * BAS_SLOTS) * sizeof(int));
            for (int s = 0; s < nsh_a; s++) {
                memcpy(bas_1 + s * BAS_SLOTS, m->bas + (sh0 + s) * BAS_SLOTS, BAS_SLOTS * sizeof(int));
                bas_1[s * BAS_SLOTS + ATOM_OF] = 0;
            }
            int64_t *offs_1 = malloc((size_t)(nsh_a + 1) * sizeof(int64_t));
            for (int s = 0; s <= nsh_a; s++) offs_1[s] = m->ao_offs[sh0 + s] - ao0;
            int64_t w_ov = gdft_query_work(ci->ovlp, 2, atm_1, 1, bas_1, nsh_a, m->env);
            int64_t w_kn = gdft_query_work(ci->kin,  2, atm_1, 1, bas_1, nsh_a, m->env);
            int64_t w_nc = gdft_query_work(ci->nuc,  2, atm_1, 1, bas_1, nsh_a, m->env);
            int64_t w_2e = gdft_query_work(ci->eri,      4, atm_1, 1, bas_1, nsh_a, m->env);
            const int64_t sh_rng[2] = {0, nsh_a};
            double *Sa = calloc((size_t)na2, sizeof(double));
            double *Ta = calloc((size_t)na2, sizeof(double));
            double *Va = calloc((size_t)na2, sizeof(double));
            double *Ha = calloc((size_t)na2, sizeof(double));
            gdft_int_mat(ci->ovlp, 0, w_ov, Sa, offs_1, sh_rng, sh_rng, 1, 1, na, na, atm_1, 1, bas_1, nsh_a, m->env, 1);
            gdft_int_mat(ci->kin,  0, w_kn, Ta, offs_1, sh_rng, sh_rng, 1, 1, na, na, atm_1, 1, bas_1, nsh_a, m->env, 1);
            gdft_int_mat(ci->nuc,  0, w_nc, Va, offs_1, sh_rng, sh_rng, 1, 1, na, na, atm_1, 1, bas_1, nsh_a, m->env, 1);
            for (int64_t i = 0; i < na2; i++) Ha[i] = Ta[i] + Va[i];
            int64_t np_a = (int64_t)nsh_a * (nsh_a + 1) / 2;
            int64_t *s0 = malloc((size_t)np_a * sizeof(int64_t)), *s1 = malloc((size_t)np_a * sizeof(int64_t));
            gdft_shell_pairs(0, nsh_a, s0, s1);
            double *sch_a = calloc((size_t)(nsh_a * nsh_a), sizeof(double));
            gdft_schwarz(ci->eri, 0, w_2e, sch_a, offs_1, s0, s1, np_a, nsh_a, atm_1, 1, bas_1, nsh_a, m->env, 1);
            double *Xa = calloc((size_t)na2, sizeof(double));
            double *Ca = calloc((size_t)na2, sizeof(double));
            double *Fa = calloc((size_t)na2, sizeof(double));
            double *Da = calloc((size_t)na2, sizeof(double));
            double *Dnew = calloc((size_t)na2, sizeof(double));
            double *half_a = calloc((size_t)(2 * na2), sizeof(double));
            double *jk_a = calloc((size_t)(2 * na2), sizeof(double));
            double *eps_a = calloc((size_t)na, sizeof(double));
            int64_t nmo_a = gdft_scf_orth_d(bl, na, Sa, 1e-7, Xa);
            /* Fractional spherical atomic occupations */
            double occ[128] = {0};
            if (z == 1) { occ[0] = 1.0; }
            else if (z == 2) { occ[0] = 2.0; }
            else if (z <= 10) {
                occ[0] = 2.0;
                if (z <= 4) { occ[1] = (double)(z - 2); }
                else { occ[1] = 2.0; double rem = (double)(z - 4) / 3.0; occ[2] = occ[3] = occ[4] = rem; }
            } else {
                int rem = z;
                for (int64_t k = 0; k < nmo_a && rem > 0; k++) {
                    double take = rem >= 2 ? 2.0 : (double)rem;
                    occ[k] = take; rem -= (int)take;
                }
            }
            gdft_scf_diag_d(bl, 1, na, nmo_a, Ha, Xa, Ca, eps_a);
            for (int it = 0; it < 8; it++) {
                memset(Dnew, 0, (size_t)na2 * sizeof(double));
                for (int64_t k = 0; k < nmo_a; k++) {
                    if (occ[k] <= 0.0) continue;
                    for (int64_t u = 0; u < na; u++)
                        for (int64_t v = 0; v < na; v++)
                            Dnew[u * na + v] += occ[k] * Ca[u * nmo_a + k] * Ca[v * nmo_a + k];
                }
                if (it == 0) memcpy(Da, Dnew, (size_t)na2 * sizeof(double));
                else for (int64_t i = 0; i < na2; i++) Da[i] = 0.5 * Dnew[i] + 0.5 * Da[i];
                memset(half_a, 0, (size_t)(2 * na2) * sizeof(double));
                gdft_direct_jk(ci->eri, 0, w_2e, Da, 1, Da, Da, 1, 0, na, offs_1, sch_a, nsh_a, 1e-8, atm_1, 1, bas_1, nsh_a, m->env, half_a, 1);
                gdft_sym_halves(half_a, 2, na, jk_a, 1);
                for (int64_t i = 0; i < na2; i++) Fa[i] = Ha[i] + jk_a[i] - 0.5 * jk_a[na2 + i];
                gdft_scf_diag_d(bl, 1, na, nmo_a, Fa, Xa, Ca, eps_a);
            }
            atom_d[z] = Da;
            atom_n[z] = na;
            free(bas_1); free(offs_1); free(Sa); free(Ta); free(Va); free(Ha);
            free(s0); free(s1); free(sch_a); free(Xa); free(Ca); free(Fa);
            free(Dnew); free(half_a); free(jk_a); free(eps_a);
        }
        /* Copy atomic block onto atom a's diagonal */
        int sh0 = -1, sh1 = -1;
        for (int s = 0; s < m->nbas; s++) {
            if (m->bas[s * BAS_SLOTS + ATOM_OF] == a) {
                if (sh0 < 0) sh0 = s;
                sh1 = s + 1;
            }
        }
        if (sh0 >= 0 && atom_d[z]) {
            int64_t ao0 = m->ao_offs[sh0], na = atom_n[z];
            for (int64_t u = 0; u < na; u++)
                for (int64_t v = 0; v < na; v++)
                    D_d[(ao0 + u) * n + (ao0 + v)] = atom_d[z][u * na + v];
        }
    }
    for (int z = 0; z < 128; z++) free(atom_d[z]);
}
