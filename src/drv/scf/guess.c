#include "priv.h"

/* Superposition of Atomic Densities (SAD) initial guess via 1-atom spherical RHF per unique element. */
int gdft_sad_guess(const gdft_mol *m, const gdft_job *job, double *D_d) {
    GDFT_SPAN_FN("drv");
    const gdft_cint *ci = job->ci;
    const gdft_blas *bl = job->bl;
    gdft_func hf = *job->func;
    hf.hyb_x = 1.0;
    gdft_job atom_job = *job;
    atom_job.func = &hf;
    atom_job.nthreads = 1;
    int status = 0;
    const int64_t n = m->nao;
    memset(D_d, 0, (size_t)(n * n) * sizeof(double));
    const gdft_mark gmark = gdft_arena_mark();
    int done_z[128] = { 0 };
    double *atom_d[128] = { 0 };
    int64_t atom_n[128] = { 0 };

    for (int a = 0; a < m->natm && !status; a++) {
        const int z = m->z[a];
        if (z <= 0 || z >= 128 || m->zval[a] <= 0)
            continue;
        int sh0 = -1, sh1 = -1;
        for (int s = 0; s < m->nbas; s++) {
            if (m->bas[s * BAS_SLOTS + ATOM_OF] == a) {
                if (sh0 < 0)
                    sh0 = s;
                sh1 = s + 1;
            }
        }
        if (sh0 < 0)
            continue;
        if (!done_z[z]) {
            done_z[z] = 1;
            const int64_t na = m->ao_offs[sh1] - m->ao_offs[sh0], na2 = na * na;
            const int64_t ao0 = m->ao_offs[sh0];
            const int nsh_a = sh1 - sh0;
            atom_d[z] = gdft_take_zeros((size_t)na2 * sizeof(double));
            atom_n[z] = na;
            if (!atom_d[z]) {
                status = -1;
                break;
            }
            const gdft_mark amark = gdft_arena_mark();
            int atm_1[6];
            memcpy(atm_1, m->atm + a * ATM_SLOTS, ATM_SLOTS * sizeof(int));
            int *bas_1 = gdft_take((size_t)(nsh_a * BAS_SLOTS) * sizeof(int));
            int64_t *offs_1 = gdft_take((size_t)(nsh_a + 1) * sizeof(int64_t));
            double *Sa = gdft_take_zeros((size_t)na2 * sizeof(double));
            double *Ta = gdft_take_zeros((size_t)na2 * sizeof(double));
            double *Va = gdft_take_zeros((size_t)na2 * sizeof(double));
            double *Ha = gdft_take_zeros((size_t)na2 * sizeof(double));
            const int64_t np_a = (int64_t)nsh_a * (nsh_a + 1) / 2;
            int64_t *s0 = gdft_take((size_t)np_a * sizeof(int64_t));
            int64_t *s1 = gdft_take((size_t)np_a * sizeof(int64_t));
            double *sch_a = gdft_take_zeros((size_t)(nsh_a * nsh_a) * sizeof(double));
            double *Xa = gdft_take_zeros((size_t)na2 * sizeof(double));
            double *Ca = gdft_take_zeros((size_t)na2 * sizeof(double));
            double *Fa = gdft_take_zeros((size_t)na2 * sizeof(double));
            double *Dnew = gdft_take_zeros((size_t)na2 * sizeof(double));
            double *occ_f = gdft_take((size_t)na2 * sizeof(double));
            double *k_new = gdft_take_zeros((size_t)na2 * sizeof(double));
            double *jk_a = gdft_take_zeros((size_t)(2 * na2) * sizeof(double));
            double *eps_a = gdft_take_zeros((size_t)na * sizeof(double));
            if (!bas_1 || !offs_1 || !Sa || !Ta || !Va || !Ha || !s0 || !s1 || !sch_a
                || !Xa || !Ca || !Fa || !Dnew || !occ_f || !k_new || !jk_a || !eps_a) {
                gdft_arena_free(amark);
                status = -1;
                break;
            }
            for (int s = 0; s < nsh_a; s++) {
                memcpy(bas_1 + s * BAS_SLOTS, m->bas + (sh0 + s) * BAS_SLOTS, BAS_SLOTS * sizeof(int));
                bas_1[s * BAS_SLOTS + ATOM_OF] = 0;
            }
            for (int s = 0; s <= nsh_a; s++)
                offs_1[s] = m->ao_offs[sh0 + s] - ao0;
            const int64_t w_ov = gdft_query_work(ci->ovlp, 2, atm_1, 1, bas_1, nsh_a, m->env);
            const int64_t w_kn = gdft_query_work(ci->kin, 2, atm_1, 1, bas_1, nsh_a, m->env);
            const int64_t w_nc = gdft_query_work(ci->nuc, 2, atm_1, 1, bas_1, nsh_a, m->env);
            const int64_t sh_rng[2] = { 0, nsh_a };
            gdft_int_mat(ci->ovlp, 0, w_ov, Sa, offs_1, sh_rng, sh_rng, 1, 1, na, na, atm_1, 1, bas_1, nsh_a, m->env, 1);
            gdft_int_mat(ci->kin, 0, w_kn, Ta, offs_1, sh_rng, sh_rng, 1, 1, na, na, atm_1, 1, bas_1, nsh_a, m->env, 1);
            gdft_int_mat(ci->nuc, 0, w_nc, Va, offs_1, sh_rng, sh_rng, 1, 1, na, na, atm_1, 1, bas_1, nsh_a, m->env, 1);
#pragma omp simd
            for (int64_t i = 0; i < na2; i++)
                Ha[i] = Ta[i] + Va[i];
            if (m->ecp[a]) {
                gdft_job one = atom_job;
                int zloc = z;
                one.natm = 1, one.z = &zloc, one.xyz = m->xyz_d + 3 * a, one.charge = m->zval[a] % 2;
                one.smult = 0, one.unres = 0;
                gdft_mol core = { 0 };
                double *pot = gdft_take_zeros((size_t)na2 * sizeof(double));
                if (!pot || gdft_mol_init(&core, &one) || gdft_ecp_add(&core, bl, 1, pot, atom_job.int_ecpacc))
                    status = -1;
                for (int64_t i = 0; !status && i < na2; i++)
                    Ha[i] += pot[i];
                gdft_mol_free(&core);
            }
            const double orth_tol_a = atom_job.int_basistransform > 0.0 ? atom_job.int_basistransform : 1e-7;
            const int64_t nmo_a = !status ? gdft_scf_orth_d(bl, na, Sa, orth_tol_a, Xa, NULL) : 0;
            if (!status)
                gdft_scf_diag_d(bl, 1, na, nmo_a, Ha, Xa, Ca, eps_a);
            double *Da = atom_d[z];
            const int nel = m->zval[a];
            if (!status && nel == 1 && nmo_a > 0) {
                for (int64_t u = 0; u < na; u++)
                    for (int64_t v = 0; v < na; v++)
                        Da[u * na + v] = Ca[u * nmo_a] * Ca[v * nmo_a];
                gdft_arena_free(amark);
                goto copy_atom;
            }
            gdft_sh_pairs(0, nsh_a, s0, s1);
            const int64_t w_2e = gdft_query_work(ci->eri, 4, atm_1, 1, bas_1, nsh_a, m->env);
            gdft_schwarz(ci->eri, 0, w_2e, sch_a, offs_1, s0, s1, np_a, nsh_a, atm_1, 1, bas_1, nsh_a, m->env, 1);
            int zloc = z;
            const gdft_mol am = { .natm = 1, .nbas = nsh_a, .nao = (int)na, .atm = atm_1, .bas = bas_1,
                .z = &zloc, .env = m->env, .env_len = m->env_len, .ao_offs = offs_1 };
            gdft_dfit fit = { 0 };
            if (!status && !gdft_dfit_init(&fit, &atom_job, &am, sch_a, NULL))
                status = -1;
            double occ[128] = { 0 };
            for (int it = 0; !status && it < 8; it++) {
                memset(occ, 0, sizeof(occ));
                double rem = (double)nel;
                for (int64_t k = 0; k < nmo_a && rem > 1e-12;) {
                    int64_t k1 = k + 1;
                    while (k1 < nmo_a && fabs(eps_a[k1] - eps_a[k]) < 1e-3)
                        k1++;
                    const int64_t deg = k1 - k;
                    const double cap = 2.0 * (double)deg;
                    const double take = rem >= cap ? cap : rem;
                    for (int64_t j = k; j < k1; j++)
                        occ[j] = take / (double)deg;
                    rem -= take;
                    k = k1;
                }
                int64_t no = 0;
                for (int64_t k = 0; k < nmo_a; k++)
                    no += occ[k] > 0.0;
                for (int64_t k = 0, c = 0; k < nmo_a; k++) {
                    if (occ[k] <= 0.0)
                        continue;
                    const double w = sqrt(occ[k]);
                    for (int64_t u = 0; u < na; u++)
                        occ_f[u * no + c] = w * Ca[u * nmo_a + k];
                    c++;
                }
                if (no > 0) {
                    bl->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, na, no, 1.0, occ_f, no, 0.0, Dnew, na);
                    for (int64_t u = 0; u < na; u++)
                        for (int64_t v = 0; v < u; v++)
                            Dnew[v * na + u] = Dnew[u * na + v];
                } else {
                    memset(Dnew, 0, (size_t)na2 * sizeof(double));
                }
                double dd_max = 0.0;
                if (it == 0) {
                    memcpy(Da, Dnew, (size_t)na2 * sizeof(double));
                    dd_max = 1.0;
                } else {
                    for (int64_t i = 0; i < na2; i++) {
                        const double d = fabs(Dnew[i] - Da[i]);
                        if (d > dd_max)
                            dd_max = d;
                        Da[i] = 0.5 * Dnew[i] + 0.5 * Da[i];
                    }
                    if (dd_max < 1e-3)
                        break;
                }
                gdft_df_coul_store(bl, fit.store, &fit.mf, na, fit.pack, Da, 1, NULL, jk_a, 1);
                if (no > 0)
                    gdft_df_ex_f_store(bl, fit.nfit, na, no, fit.store, occ_f, 32, 1, k_new);
                else
                    memset(k_new, 0, (size_t)na2 * sizeof(double));
#pragma omp simd
                for (int64_t i = 0; i < na2; i++) {
                    jk_a[na2 + i] = it ? 0.5 * k_new[i] + 0.5 * jk_a[na2 + i] : k_new[i];
                    Fa[i] = Ha[i] + jk_a[i] - 0.5 * jk_a[na2 + i];
                }
                gdft_scf_diag_d(bl, 1, na, nmo_a, Fa, Xa, Ca, eps_a);
            }
            gdft_dfit_free(&fit);
            gdft_arena_free(amark);
        }
    copy_atom:
        if (!status && atom_d[z]) {
            const int64_t ao0 = m->ao_offs[sh0], na = atom_n[z];
            for (int64_t u = 0; u < na; u++)
                memcpy(D_d + (ao0 + u) * n + ao0, atom_d[z] + u * na, (size_t)na * sizeof(double));
        }
    }
    gdft_arena_free(gmark);
    return status;
}
