/* Electrostatically Embedded Many-Body Expansion (EE-MBE(2/3)) and Fragment Molecular Orbital (FMO2) driver. */
#include "priv.h"
#include "gdft/gdft_posthf.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* Build and execute a genuine subsystem SCF (+ optional MP2) job for a subset of fragments,
 * with electrostatic embedding point charges from all spectator fragments. */
static int fmo_run_subsystem(const gdft_job *parent_job, const gdft_mol *parent_mol,
    const int *atom_frag, const int *in_sub, int n_frag_sub,
    const double *emb_q, int corr_method,
    double *e_scf_out, double *e_corr_out, double *mulliken_q_out) {
    (void)n_frag_sub;
    const gdft_mark mark = gdft_arena_mark();
    const int natm = parent_mol->natm;

    /* Count atoms and shells in subsystem, and spectator atoms for electrostatic embedding */
    int n_sub_atm = 0, n_spec_atm = 0;
    int *old_to_new = gdft_take((size_t)natm * sizeof(int));
    int *new_to_old = gdft_take((size_t)natm * sizeof(int));
    for (int a = 0; a < natm; a++) {
        if (in_sub[atom_frag[a]]) {
            old_to_new[a] = n_sub_atm;
            new_to_old[n_sub_atm++] = a;
        } else {
            old_to_new[a] = -1;
            n_spec_atm++;
        }
    }
    if (n_sub_atm <= 0) {
        gdft_arena_free(mark);
        return -1;
    }

    int *sub_z = gdft_take((size_t)n_sub_atm * sizeof(int));
    double *sub_xyz = gdft_take((size_t)(3 * n_sub_atm) * sizeof(double));
    for (int i = 0; i < n_sub_atm; i++) {
        const int a = new_to_old[i];
        sub_z[i] = parent_job->z[a];
        sub_xyz[3 * i + 0] = parent_mol->xyz_d[3 * a + 0];
        sub_xyz[3 * i + 1] = parent_mol->xyz_d[3 * a + 1];
        sub_xyz[3 * i + 2] = parent_mol->xyz_d[3 * a + 2];
    }

    /* Spectator point charges for electrostatic embedding */
    double *chg_xyz = (n_spec_atm > 0 && emb_q) ? gdft_take((size_t)(3 * n_spec_atm) * sizeof(double)) : NULL;
    double *chg_q = (n_spec_atm > 0 && emb_q) ? gdft_take((size_t)n_spec_atm * sizeof(double)) : NULL;
    int sc = 0;
    if (chg_xyz && chg_q) {
        for (int a = 0; a < natm; a++) {
            if (old_to_new[a] < 0) {
                chg_xyz[3 * sc + 0] = parent_mol->xyz_d[3 * a + 0];
                chg_xyz[3 * sc + 1] = parent_mol->xyz_d[3 * a + 1];
                chg_xyz[3 * sc + 2] = parent_mol->xyz_d[3 * a + 2];
                chg_q[sc] = emb_q[a];
                sc++;
            }
        }
    }

    gdft_job sub_job = *parent_job;
    sub_job.natm = n_sub_atm;
    sub_job.z = sub_z;
    sub_job.xyz = sub_xyz;
    sub_job.charge = 0;
    sub_job.smult = 1;
    sub_job.unres = 0;
    sub_job.rohf = 0;
    sub_job.nchg = sc;
    sub_job.chg_xyz = chg_xyz;
    sub_job.chg_q = chg_q;
    sub_job.guess = NULL;
    sub_job.ck = NULL;
    sub_job.ck_path = NULL;

    gdft_mol sub_mol;
    if (gdft_mol_init(&sub_mol, &sub_job) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    gdft_grid sub_grid;
    memset(&sub_grid, 0, sizeof(sub_grid));
    const int need_grid = (sub_job.func != NULL);
    if (need_grid)
        gdft_grid_init_job(&sub_grid, &sub_mol, &sub_job, 0, sub_job.nthreads > 0 ? sub_job.nthreads : 1);

    gdft_wfn sub_wfn;
    memset(&sub_wfn, 0, sizeof(sub_wfn));
    gdft_res sub_res;
    memset(&sub_res, 0, sizeof(sub_res));
    double tmark = 0.0;
    int rc = gdft_scf_run(&sub_wfn, &sub_job, &sub_mol, need_grid ? &sub_grid : NULL, NULL, 0, &sub_res, &tmark);
    if (rc != 0) {
        gdft_wfn_free(&sub_wfn, &sub_job);
        if (need_grid)
            gdft_grid_free(&sub_grid);
        gdft_mol_free(&sub_mol);
        gdft_arena_free(mark);
        return -1;
    }

    /* Subtract pure spectator-nucleus electrostatic energy so E' = E_QM + E_elec-ext + E_nuc-ext is consistent;
     * gdft_scf_run already includes E_nuc-ext in sub_res.energy (when nchg > 0). */
    *e_scf_out = sub_res.energy;

    double e_corr = 0.0;
    if (corr_method == 1) {
        rc = gdft_mp2_run(&sub_wfn, &sub_job, &sub_mol, &e_corr);
        if (rc != 0) {
            gdft_wfn_free(&sub_wfn, &sub_job);
            if (need_grid)
                gdft_grid_free(&sub_grid);
            gdft_mol_free(&sub_mol);
            gdft_arena_free(mark);
            return -1;
        }
    }
    *e_corr_out = e_corr;

    /* Extract Mulliken atomic charges for electrostatic embedding of spectator fragments */
    if (mulliken_q_out) {
        const int64_t ns = sub_mol.nao, nmo_s = sub_wfn.nmo, os = sub_mol.nelec / 2;
        double *ovlp = gdft_take_zeros((size_t)(ns * ns) * sizeof(double));
        double *c_occ = gdft_take((size_t)(ns * os) * sizeof(double));
        double *P = gdft_take_zeros((size_t)(ns * ns) * sizeof(double));
        for (int64_t mu = 0; mu < ns; mu++)
            for (int64_t i = 0; i < os; i++)
                c_occ[mu * os + i] = sub_wfn.C[mu * nmo_s + i];
        sub_job.bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ns, ns, os, 2.0, c_occ, os, c_occ, os, 0.0, P, ns);
        if (gdft_1e_mat(&sub_job, &sub_mol, sub_job.ci->ovlp, ovlp) == 0) {
            for (int i = 0; i < n_sub_atm; i++)
                mulliken_q_out[new_to_old[i]] = sub_mol.zval[i];
            for (int64_t s = 0; s < sub_mol.nbas; s++) {
                const int a_old = new_to_old[sub_mol.sh_atm[s]];
                for (int64_t mu = sub_mol.ao_offs[s]; mu < sub_mol.ao_offs[s + 1]; mu++) {
                    double ps = 0.0;
                    for (int64_t nu = 0; nu < ns; nu++)
                        ps += P[mu * ns + nu] * ovlp[nu * ns + mu];
                    mulliken_q_out[a_old] -= ps;
                }
            }
        }
    }

    gdft_wfn_free(&sub_wfn, &sub_job);
    if (need_grid)
        gdft_grid_free(&sub_grid);
    gdft_mol_free(&sub_mol);
    gdft_arena_free(mark);
    return 0;
}

static double fmo_min_frag_dist(const gdft_mol *m, const int *atom_frag, int f1, int f2) {
    double dmin = 1e30;
    for (int a = 0; a < m->natm; a++) {
        if (atom_frag[a] != f1)
            continue;
        for (int b = 0; b < m->natm; b++) {
            if (atom_frag[b] != f2)
                continue;
            const double dx = m->xyz_d[3 * a + 0] - m->xyz_d[3 * b + 0];
            const double dy = m->xyz_d[3 * a + 1] - m->xyz_d[3 * b + 1];
            const double dz = m->xyz_d[3 * a + 2] - m->xyz_d[3 * b + 2];
            const double d = sqrt(dx * dx + dy * dy + dz * dz);
            if (d < dmin)
                dmin = d;
        }
    }
    return dmin;
}

/* Compute classical Coulomb interaction between two fragments' embedding charges */
static double fmo_pair_es(const gdft_mol *m, const int *atom_frag, const double *q, int f1, int f2) {
    double e = 0.0;
    for (int a = 0; a < m->natm; a++) {
        if (atom_frag[a] != f1)
            continue;
        for (int b = 0; b < m->natm; b++) {
            if (atom_frag[b] != f2)
                continue;
            const double dx = m->xyz_d[3 * a + 0] - m->xyz_d[3 * b + 0];
            const double dy = m->xyz_d[3 * a + 1] - m->xyz_d[3 * b + 1];
            const double dz = m->xyz_d[3 * a + 2] - m->xyz_d[3 * b + 2];
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            if (r > 1e-12)
                e += q[a] * q[b] / r;
        }
    }
    return e;
}

int gdft_fmo_run(const gdft_job *job, const gdft_mol *m, const gdft_fmo_opts *opts,
    double *e_tot_out, double *e_corr_out) {
    if (!job || !m || !opts || !e_tot_out || opts->n_frag <= 0 || !opts->atom_frag)
        return -1;
    const int nf = opts->n_frag;
    const int order = (opts->order >= 3) ? 3 : 2;
    const gdft_mark mark = gdft_arena_mark();

    const int nth = (job->nthreads > 0) ? job->nthreads : 1;
    double *emb_q = gdft_take_zeros((size_t)m->natm * sizeof(double));
    double *e1_scf = gdft_take_zeros((size_t)nf * sizeof(double));
    double *e1_cor = gdft_take_zeros((size_t)nf * sizeof(double));
    double *e2_scf = gdft_take_zeros((size_t)(nf * nf) * sizeof(double));
    double *e2_cor = gdft_take_zeros((size_t)(nf * nf) * sizeof(double));
    gdft_job thr_job = *job;
    if (nth > 1 && nf > 1)
        thr_job.nthreads = 1;

    /* Step 1: Gas-phase monomer SCF + 2 self-consistent EE-monomer passes for converged embedding charges */
    for (int pass = 0; pass < 3; pass++) {
        double *q_next = gdft_take_zeros((size_t)m->natm * sizeof(double));
        int err_flag = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth) reduction(| : err_flag) if (nf > 1 && nth > 1)
#endif
        for (int I = 0; I < nf; I++) {
            if (err_flag) continue;
            const gdft_mark tmark = gdft_arena_mark();
            int *in_loc = gdft_take_zeros((size_t)nf * sizeof(int));
            in_loc[I] = 1;
            const double *q_use = (pass == 0) ? NULL : emb_q;
            const int do_corr = (pass == 2) ? opts->corr_method : 0;
            if (fmo_run_subsystem(&thr_job, m, opts->atom_frag, in_loc, 1, q_use, do_corr,
                    &e1_scf[I], &e1_cor[I], q_next) != 0)
                err_flag = 1;
            gdft_arena_free(tmark);
        }
        if (err_flag) {
            gdft_arena_free(mark);
            return -1;
        }
        if (pass < 2)
            memcpy(emb_q, q_next, (size_t)m->natm * sizeof(double));
    }

    /* Step 2: Electrostatically embedded dimers (I < J) in parallel */
    double e_scf_tot = 0.0, e_cor_tot = 0.0;
    for (int I = 0; I < nf; I++) {
        e_scf_tot += e1_scf[I];
        e_cor_tot += e1_cor[I];
    }

    const int npairs = (nf * (nf - 1)) / 2;
    int *pair_i = gdft_take((size_t)(npairs > 0 ? npairs : 1) * sizeof(int));
    int *pair_j = gdft_take((size_t)(npairs > 0 ? npairs : 1) * sizeof(int));
    double *d2_scf = gdft_take_zeros((size_t)(npairs > 0 ? npairs : 1) * sizeof(double));
    double *d2_cor = gdft_take_zeros((size_t)(npairs > 0 ? npairs : 1) * sizeof(double));
    int pidx = 0;
    for (int I = 0; I < nf; I++)
        for (int J = I + 1; J < nf; J++) {
            pair_i[pidx] = I;
            pair_j[pidx] = J;
            pidx++;
        }
    int err_dim = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth) reduction(| : err_dim) if (npairs > 1 && nth > 1)
#endif
    for (int p = 0; p < npairs; p++) {
        if (err_dim) continue;
        const int I = pair_i[p], J = pair_j[p];
        const double dist = fmo_min_frag_dist(m, opts->atom_frag, I, J);
        if (opts->r_cut_dimer > 0.0 && dist > opts->r_cut_dimer) {
            const double e_es_ij = fmo_pair_es(m, opts->atom_frag, emb_q, I, J);
            e2_scf[I * nf + J] = e1_scf[I] + e1_scf[J] - e_es_ij;
            e2_cor[I * nf + J] = e1_cor[I] + e1_cor[J];
            d2_scf[p] = -e_es_ij;
            d2_cor[p] = 0.0;
            continue;
        }
        const gdft_mark tmark = gdft_arena_mark();
        int *in_loc = gdft_take_zeros((size_t)nf * sizeof(int));
        in_loc[I] = 1;
        in_loc[J] = 1;
        double es = 0.0, ec = 0.0;
        if (fmo_run_subsystem(&thr_job, m, opts->atom_frag, in_loc, 2, emb_q, opts->corr_method, &es, &ec, NULL) != 0) {
            err_dim = 1;
            gdft_arena_free(tmark);
            continue;
        }
        e2_scf[I * nf + J] = es;
        e2_cor[I * nf + J] = ec;
        d2_scf[p] = es - e1_scf[I] - e1_scf[J];
        d2_cor[p] = ec - e1_cor[I] - e1_cor[J];
        gdft_arena_free(tmark);
    }
    if (err_dim) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int p = 0; p < npairs; p++) {
        e_scf_tot += d2_scf[p];
        e_cor_tot += d2_cor[p];
    }

    /* Step 3: Electrostatically embedded trimers (I < J < K) for EE-MBE(3) in parallel */
    if (order >= 3 && nf >= 3) {
        const int ntris = (nf * (nf - 1) * (nf - 2)) / 6;
        int *tri_i = gdft_take((size_t)ntris * sizeof(int));
        int *tri_j = gdft_take((size_t)ntris * sizeof(int));
        int *tri_k = gdft_take((size_t)ntris * sizeof(int));
        double *d3_scf_arr = gdft_take_zeros((size_t)ntris * sizeof(double));
        double *d3_cor_arr = gdft_take_zeros((size_t)ntris * sizeof(double));
        int tidx = 0;
        for (int I = 0; I < nf; I++)
            for (int J = I + 1; J < nf; J++)
                for (int K = J + 1; K < nf; K++) {
                    tri_i[tidx] = I;
                    tri_j[tidx] = J;
                    tri_k[tidx] = K;
                    tidx++;
                }
        int err_tri = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth) reduction(| : err_tri) if (ntris > 1 && nth > 1)
#endif
        for (int t = 0; t < ntris; t++) {
            if (err_tri) continue;
            const int I = tri_i[t], J = tri_j[t], K = tri_k[t];
            if (opts->r_cut_trimer > 0.0) {
                const double d1 = fmo_min_frag_dist(m, opts->atom_frag, I, J);
                const double d2 = fmo_min_frag_dist(m, opts->atom_frag, I, K);
                const double d3 = fmo_min_frag_dist(m, opts->atom_frag, J, K);
                if (d1 > opts->r_cut_trimer && d2 > opts->r_cut_trimer && d3 > opts->r_cut_trimer)
                    continue;
            }
            const gdft_mark tmark = gdft_arena_mark();
            int *in_loc = gdft_take_zeros((size_t)nf * sizeof(int));
            in_loc[I] = 1;
            in_loc[J] = 1;
            in_loc[K] = 1;
            double es3 = 0.0, ec3 = 0.0;
            if (fmo_run_subsystem(&thr_job, m, opts->atom_frag, in_loc, 3, emb_q, opts->corr_method, &es3, &ec3, NULL) != 0) {
                err_tri = 1;
                gdft_arena_free(tmark);
                continue;
            }
            d3_scf_arr[t] = es3 - e2_scf[I * nf + J] - e2_scf[I * nf + K] - e2_scf[J * nf + K]
                + e1_scf[I] + e1_scf[J] + e1_scf[K];
            d3_cor_arr[t] = ec3 - e2_cor[I * nf + J] - e2_cor[I * nf + K] - e2_cor[J * nf + K]
                + e1_cor[I] + e1_cor[J] + e1_cor[K];
            gdft_arena_free(tmark);
        }
        if (err_tri) {
            gdft_arena_free(mark);
            return -1;
        }
        for (int t = 0; t < ntris; t++) {
            e_scf_tot += d3_scf_arr[t];
            e_cor_tot += d3_cor_arr[t];
        }
    }

    *e_tot_out = e_scf_tot + e_cor_tot;
    if (e_corr_out)
        *e_corr_out = e_cor_tot;
    gdft_arena_free(mark);
    return 0;
}
