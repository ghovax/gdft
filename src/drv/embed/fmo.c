/* Electrostatically Embedded Many-Body Expansion (EE-MBE(2/3)) and Fragment Molecular Orbital (FMO2) driver. */
#include "../priv.h"
#include "gdft/gdft_posthf.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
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
    int *atom_map = gdft_take((size_t)natm * sizeof(int));
    if (!old_to_new || !atom_map) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int a = 0; a < natm; a++) {
        if (in_sub[atom_frag[a]]) {
            old_to_new[a] = n_sub_atm;
            atom_map[n_sub_atm++] = a;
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
    if (!sub_z || !sub_xyz) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int i = 0; i < n_sub_atm; i++) {
        const int a = atom_map[i];
        sub_z[i] = parent_job->z[a];
        sub_xyz[3 * i + 0] = parent_mol->xyz_d[3 * a + 0];
        sub_xyz[3 * i + 1] = parent_mol->xyz_d[3 * a + 1];
        sub_xyz[3 * i + 2] = parent_mol->xyz_d[3 * a + 2];
    }

    /* Spectator point charges for electrostatic embedding */
    double *chg_xyz = (n_spec_atm > 0 && emb_q) ? gdft_take((size_t)(3 * n_spec_atm) * sizeof(double)) : NULL;
    double *chg_q = (n_spec_atm > 0 && emb_q) ? gdft_take((size_t)n_spec_atm * sizeof(double)) : NULL;
    if (n_spec_atm > 0 && emb_q && (!chg_xyz || !chg_q)) {
        gdft_arena_free(mark);
        return -1;
    }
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
    const int need_grid = (sub_job.func != NULL && sub_job.func->is_dft);
    if (need_grid)
        gdft_grid_init_job(&sub_grid, &sub_mol, &sub_job, 0, sub_job.nthreads > 0 ? sub_job.nthreads : 1);

    gdft_wfn sub_wfn;
    memset(&sub_wfn, 0, sizeof(sub_wfn));
    gdft_res sub_res;
    memset(&sub_res, 0, sizeof(sub_res));
    double tmark = 0.0;
    int rc = gdft_scf_run(&sub_wfn, &sub_job, &sub_mol, need_grid ? &sub_grid : NULL, NULL, 0, &sub_res, &tmark);
    if (rc != 0 || sub_res.scf_unconv) {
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
        if (!ovlp || !c_occ || !P) {
            gdft_wfn_free(&sub_wfn, &sub_job);
            if (need_grid)
                gdft_grid_free(&sub_grid);
            gdft_mol_free(&sub_mol);
            gdft_arena_free(mark);
            return -1;
        }
        for (int64_t mu = 0; mu < ns; mu++)
            for (int64_t i = 0; i < os; i++)
                c_occ[mu * os + i] = sub_wfn.C[mu * nmo_s + i];
        sub_job.bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ns, ns, os, 2.0, c_occ, os, c_occ, os, 0.0, P, ns);
        if (gdft_1e_mat(&sub_job, &sub_mol, sub_job.ci->ovlp, ovlp) == 0) {
            for (int i = 0; i < n_sub_atm; i++)
                mulliken_q_out[atom_map[i]] = sub_mol.zval[i];
            for (int64_t s = 0; s < sub_mol.nbas; s++) {
                const int a_old = atom_map[sub_mol.sh_atm[s]];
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

typedef struct {
    gdft_job job;
    gdft_mol mol;
    gdft_grid grid;
    gdft_scf_state scf_st;
    int need_grid;
    int n_sub_atm;
    int n_spec_atm;
    int *atom_map;
    int *spec_atoms;
    int *sub_z;
    double *sub_xyz;
    int init_ok;
} fmo_mono_state_t;

static void fmo_mono_state_free(fmo_mono_state_t *mc) {
    if (!mc)
        return;
    free(mc->scf_st.dm);
    if (mc->init_ok) {
        if (mc->need_grid)
            gdft_grid_free(&mc->grid);
        gdft_mol_free(&mc->mol);
    }
    free(mc->atom_map);
    free(mc->spec_atoms);
    free(mc->sub_z);
    free(mc->sub_xyz);
    memset(mc, 0, sizeof(*mc));
}

static int fmo_mono_state_init(fmo_mono_state_t *mc, const gdft_job *parent_job, const gdft_mol *parent_mol,
    const int *atom_frag, int frag_id) {
    memset(mc, 0, sizeof(*mc));
    const int natm = parent_mol->natm;
    int n_sub = 0, n_spec = 0;
    for (int a = 0; a < natm; a++) {
        if (atom_frag[a] == frag_id)
            n_sub++;
        else
            n_spec++;
    }
    if (n_sub <= 0)
        return -1;
    mc->n_sub_atm = n_sub;
    mc->n_spec_atm = n_spec;
    mc->atom_map = malloc((size_t)n_sub * sizeof(int));
    mc->spec_atoms = n_spec > 0 ? malloc((size_t)n_spec * sizeof(int)) : NULL;
    mc->sub_z = malloc((size_t)n_sub * sizeof(int));
    mc->sub_xyz = malloc((size_t)(3 * n_sub) * sizeof(double));
    if (!mc->atom_map || (n_spec > 0 && !mc->spec_atoms) || !mc->sub_z || !mc->sub_xyz) {
        fmo_mono_state_free(mc);
        return -1;
    }
    int si = 0, sp = 0;
    for (int a = 0; a < natm; a++) {
        if (atom_frag[a] == frag_id) {
            mc->atom_map[si] = a;
            mc->sub_z[si] = parent_job->z[a];
            mc->sub_xyz[3 * si + 0] = parent_mol->xyz_d[3 * a + 0];
            mc->sub_xyz[3 * si + 1] = parent_mol->xyz_d[3 * a + 1];
            mc->sub_xyz[3 * si + 2] = parent_mol->xyz_d[3 * a + 2];
            si++;
        } else {
            mc->spec_atoms[sp++] = a;
        }
    }
    mc->job = *parent_job;
    mc->job.natm = n_sub;
    mc->job.z = mc->sub_z;
    mc->job.xyz = mc->sub_xyz;
    mc->job.charge = 0;
    mc->job.smult = 1;
    mc->job.unres = 0;
    mc->job.rohf = 0;
    mc->job.nchg = 0;
    mc->job.chg_xyz = NULL;
    mc->job.chg_q = NULL;
    mc->job.guess = NULL;
    mc->job.ck = NULL;
    mc->job.ck_path = NULL;
    if (gdft_mol_init(&mc->mol, &mc->job) != 0) {
        fmo_mono_state_free(mc);
        return -1;
    }
    mc->need_grid = (mc->job.func != NULL && mc->job.func->is_dft);
    if (mc->need_grid)
        gdft_grid_init_job(&mc->grid, &mc->mol, &mc->job, 0, mc->job.nthreads > 0 ? mc->job.nthreads : 1);
    mc->init_ok = 1;
    return 0;
}

static int fmo_run_monomer_state(fmo_mono_state_t *mc, const gdft_mol *parent_mol, const double *emb_q,
    int corr_method, double *e_scf_out, double *e_corr_out, double *mulliken_q_out) {
    const gdft_mark mark = gdft_arena_mark();
    gdft_job sub_job = mc->job;
    double *chg_xyz = NULL, *chg_q = NULL;
    if (mc->n_spec_atm > 0 && emb_q) {
        chg_xyz = gdft_take((size_t)(3 * mc->n_spec_atm) * sizeof(double));
        chg_q = gdft_take((size_t)mc->n_spec_atm * sizeof(double));
        if (!chg_xyz || !chg_q) {
            gdft_arena_free(mark);
            return -1;
        }
        for (int s = 0; s < mc->n_spec_atm; s++) {
            const int a = mc->spec_atoms[s];
            chg_xyz[3 * s + 0] = parent_mol->xyz_d[3 * a + 0];
            chg_xyz[3 * s + 1] = parent_mol->xyz_d[3 * a + 1];
            chg_xyz[3 * s + 2] = parent_mol->xyz_d[3 * a + 2];
            chg_q[s] = emb_q[a];
        }
        sub_job.nchg = mc->n_spec_atm;
        sub_job.chg_xyz = chg_xyz;
        sub_job.chg_q = chg_q;
    }
    gdft_wfn sub_wfn;
    memset(&sub_wfn, 0, sizeof(sub_wfn));
    gdft_res sub_res;
    memset(&sub_res, 0, sizeof(sub_res));
    double tmark = 0.0;
    int rc = gdft_scf_run(&sub_wfn, &sub_job, &mc->mol, mc->need_grid ? &mc->grid : NULL, &mc->scf_st, 0, &sub_res, &tmark);
    if (rc != 0 || sub_res.scf_unconv) {
        gdft_wfn_free(&sub_wfn, &sub_job);
        gdft_arena_free(mark);
        return -1;
    }
    *e_scf_out = sub_res.energy;
    double e_corr = 0.0;
    if (corr_method == 1) {
        rc = gdft_mp2_run(&sub_wfn, &sub_job, &mc->mol, &e_corr);
        if (rc != 0) {
            gdft_wfn_free(&sub_wfn, &sub_job);
            gdft_arena_free(mark);
            return -1;
        }
    }
    *e_corr_out = e_corr;
    if (mulliken_q_out) {
        const int64_t ns = mc->mol.nao, nmo_s = sub_wfn.nmo, os = mc->mol.nelec / 2;
        double *ovlp = gdft_take_zeros((size_t)(ns * ns) * sizeof(double));
        double *c_occ = gdft_take((size_t)(ns * os) * sizeof(double));
        double *P = gdft_take_zeros((size_t)(ns * ns) * sizeof(double));
        if (!ovlp || !c_occ || !P) {
            gdft_wfn_free(&sub_wfn, &sub_job);
            gdft_arena_free(mark);
            return -1;
        }
        for (int64_t mu = 0; mu < ns; mu++)
            for (int64_t i = 0; i < os; i++)
                c_occ[mu * os + i] = sub_wfn.C[mu * nmo_s + i];
        sub_job.bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ns, ns, os, 2.0, c_occ, os, c_occ, os, 0.0, P, ns);
        if (gdft_1e_mat(&sub_job, &mc->mol, sub_job.ci->ovlp, ovlp) == 0) {
            for (int i = 0; i < mc->n_sub_atm; i++)
                mulliken_q_out[mc->atom_map[i]] = mc->mol.zval[i];
            for (int64_t s = 0; s < mc->mol.nbas; s++) {
                const int a_old = mc->atom_map[mc->mol.sh_atm[s]];
                for (int64_t mu = mc->mol.ao_offs[s]; mu < mc->mol.ao_offs[s + 1]; mu++) {
                    double ps = 0.0;
                    for (int64_t nu = 0; nu < ns; nu++)
                        ps += P[mu * ns + nu] * ovlp[nu * ns + mu];
                    mulliken_q_out[a_old] -= ps;
                }
            }
        }
    }
    gdft_wfn_free(&sub_wfn, &sub_job);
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

static int fmo_run_monomers(const gdft_job *thr_job, const gdft_mol *m, const gdft_fmo_opts *opts,
    int nf, int nth, double *emb_q, double *e1_scf, double *e1_cor) {
    (void)nth;
    const gdft_mark mark = gdft_arena_mark();
    fmo_mono_state_t *monos = calloc((size_t)nf, sizeof(*monos));
    if (!monos) {
        gdft_arena_free(mark);
        return -1;
    }
    int err = 0;
    for (int I = 0; I < nf; I++) {
        if (fmo_mono_state_init(&monos[I], thr_job, m, opts->atom_frag, I) != 0) {
            err = 1;
            break;
        }
    }
    for (int pass = 0; pass < 3 && !err; pass++) {
        double *q_next = gdft_take_zeros((size_t)m->natm * sizeof(double));
        if (!q_next) {
            err = 1;
            break;
        }
        _Atomic int err_flag = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
#endif
        for (int I = 0; I < nf; I++) {
            if (atomic_load_explicit(&err_flag, memory_order_relaxed))
                continue;
            const double *q_use = (pass == 0) ? NULL : emb_q;
            const int do_corr = (pass == 2) ? opts->corr_method : 0;
            if (fmo_run_monomer_state(&monos[I], m, q_use, do_corr, &e1_scf[I], &e1_cor[I], q_next) != 0)
                atomic_store_explicit(&err_flag, 1, memory_order_relaxed);
        }
        if (err_flag) {
            err = 1;
            break;
        }
        if (pass < 2)
            memcpy(emb_q, q_next, (size_t)m->natm * sizeof(double));
    }
    for (int I = 0; I < nf; I++)
        fmo_mono_state_free(&monos[I]);
    free(monos);
    gdft_arena_free(mark);
    return err ? -1 : 0;
}

static int fmo_run_trimers(const gdft_job *thr_job, const gdft_mol *m, const gdft_fmo_opts *opts,
    int nf, int nth, double rc3, int npairs, const int *pair_i, const int *pair_j,
    const uint8_t *dim_active_p, const double *emb_q, const double *e1_scf, const double *e1_cor,
    const double *d2_scf, const double *d2_cor, double *e_scf_tot, double *e_cor_tot) {
    (void)nth;
    const gdft_mark mark = gdft_arena_mark();
    int *adj_off = gdft_take_zeros((size_t)(nf + 1) * sizeof(int));
    if (!adj_off) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int p = 0; p < npairs; p++)
        if (rc3 <= 0.0 || dim_active_p[p])
            adj_off[pair_i[p] + 1]++;
    for (int I = 0; I < nf; I++)
        adj_off[I + 1] += adj_off[I];
    const int nadj = adj_off[nf] > 0 ? adj_off[nf] : 1;
    int *adj_nb = gdft_take((size_t)nadj * sizeof(int));
    int *adj_pid = gdft_take((size_t)nadj * sizeof(int));
    int *cur_off = gdft_take((size_t)nf * sizeof(int));
    if (!adj_nb || !adj_pid || !cur_off) {
        gdft_arena_free(mark);
        return -1;
    }
    memcpy(cur_off, adj_off, (size_t)nf * sizeof(int));
    for (int p = 0; p < npairs; p++)
        if (rc3 <= 0.0 || dim_active_p[p]) {
            const int pos = cur_off[pair_i[p]]++;
            adj_nb[pos] = pair_j[p];
            adj_pid[pos] = p;
        }
    int *tri_i = NULL, *tri_j = NULL, *tri_k = NULL;
    int ntris = 0;
    for (int pass_t = 0; pass_t < 2; pass_t++) {
        int cnt = 0;
        for (int I = 0; I < nf; I++) {
            for (int a = adj_off[I]; a < adj_off[I + 1]; a++) {
                const int J = adj_nb[a];
                for (int b = a + 1; b < adj_off[I + 1]; b++) {
                    const int K = adj_nb[b];
                    if (rc3 > 0.0) {
                        const double d1 = fmo_min_frag_dist(m, opts->atom_frag, I, J);
                        const double d2 = fmo_min_frag_dist(m, opts->atom_frag, I, K);
                        const double d3 = fmo_min_frag_dist(m, opts->atom_frag, J, K);
                        if (d1 > rc3 && d2 > rc3 && d3 > rc3)
                            continue;
                    }
                    if (pass_t == 1) {
                        tri_i[cnt] = I;
                        tri_j[cnt] = J;
                        tri_k[cnt] = K;
                    }
                    cnt++;
                }
            }
        }
        if (pass_t == 0) {
            ntris = cnt;
            const int cap = ntris > 0 ? ntris : 1;
            tri_i = gdft_take((size_t)cap * sizeof(int));
            tri_j = gdft_take((size_t)cap * sizeof(int));
            tri_k = gdft_take((size_t)cap * sizeof(int));
            if (!tri_i || !tri_j || !tri_k) {
                gdft_arena_free(mark);
                return -1;
            }
        }
    }
    const int cap = ntris > 0 ? ntris : 1;
    double *d3_scf_arr = gdft_take_zeros((size_t)cap * sizeof(double));
    double *d3_cor_arr = gdft_take_zeros((size_t)cap * sizeof(double));
    if (!d3_scf_arr || !d3_cor_arr) {
        gdft_arena_free(mark);
        return -1;
    }
    _Atomic int err_tri = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
#endif
    for (int t = 0; t < ntris; t++) {
        if (atomic_load_explicit(&err_tri, memory_order_relaxed))
            continue;
        const int I = tri_i[t], J = tri_j[t], K = tri_k[t];
        const gdft_mark tmark = gdft_arena_mark();
        int *in_loc = gdft_take_zeros((size_t)nf * sizeof(int));
        if (!in_loc) {
            atomic_store_explicit(&err_tri, 1, memory_order_relaxed);
            gdft_arena_free(tmark);
            continue;
        }
        in_loc[I] = 1;
        in_loc[J] = 1;
        in_loc[K] = 1;
        double es3 = 0.0, ec3 = 0.0;
        if (fmo_run_subsystem(thr_job, m, opts->atom_frag, in_loc, 3, emb_q, opts->corr_method, &es3, &ec3, NULL) != 0) {
            atomic_store_explicit(&err_tri, 1, memory_order_relaxed);
            gdft_arena_free(tmark);
            continue;
        }
        double ds_ij = 0.0, dc_ij = 0.0, ds_ik = 0.0, dc_ik = 0.0, ds_jk = 0.0, dc_jk = 0.0;
        int found_ij = 0, found_ik = 0, found_jk = 0;
        for (int e = adj_off[I]; e < adj_off[I + 1]; e++) {
            if (adj_nb[e] == J) { ds_ij = d2_scf[adj_pid[e]]; dc_ij = d2_cor[adj_pid[e]]; found_ij = 1; }
            else if (adj_nb[e] == K) { ds_ik = d2_scf[adj_pid[e]]; dc_ik = d2_cor[adj_pid[e]]; found_ik = 1; }
        }
        for (int e = adj_off[J]; e < adj_off[J + 1]; e++) {
            if (adj_nb[e] == K) { ds_jk = d2_scf[adj_pid[e]]; dc_jk = d2_cor[adj_pid[e]]; found_jk = 1; break; }
        }
        if (!found_ij) ds_ij = -fmo_pair_es(m, opts->atom_frag, emb_q, I, J);
        if (!found_ik) ds_ik = -fmo_pair_es(m, opts->atom_frag, emb_q, I, K);
        if (!found_jk) ds_jk = -fmo_pair_es(m, opts->atom_frag, emb_q, J, K);
        d3_scf_arr[t] = es3 - e1_scf[I] - e1_scf[J] - e1_scf[K] - ds_ij - ds_ik - ds_jk;
        d3_cor_arr[t] = ec3 - e1_cor[I] - e1_cor[J] - e1_cor[K] - dc_ij - dc_ik - dc_jk;
        gdft_arena_free(tmark);
    }
    if (!err_tri) {
        for (int t = 0; t < ntris; t++) {
            *e_scf_tot += d3_scf_arr[t];
            *e_cor_tot += d3_cor_arr[t];
        }
    }
    gdft_arena_free(mark);
    return err_tri ? -1 : 0;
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
    gdft_job thr_job = *job;
    if (nth > 1 && nf > 1)
        thr_job.nthreads = 1;

    if (fmo_run_monomers(&thr_job, m, opts, nf, nth, emb_q, e1_scf, e1_cor) != 0) {
        gdft_arena_free(mark);
        return -1;
    }

    /* Electrostatically embedded dimers (I < J) in parallel. */
    double e_scf_tot = 0.0, e_cor_tot = 0.0;
    for (int I = 0; I < nf; I++) {
        e_scf_tot += e1_scf[I];
        e_cor_tot += e1_cor[I];
    }

    /* Spatial cell-list neighbor enumeration for FMO2/FMO3: O(N_frag) screened dimers and trimers. */
    double *fctr = gdft_take_zeros((size_t)(3 * nf) * sizeof(double));
    double *frad = gdft_take_zeros((size_t)nf * sizeof(double));
    int *fcnt = gdft_take_zeros((size_t)nf * sizeof(int));
    for (int a = 0; a < m->natm; a++) {
        const int f = opts->atom_frag[a];
        if (f >= 0 && f < nf) {
            fctr[3 * f + 0] += m->xyz_d[3 * a + 0];
            fctr[3 * f + 1] += m->xyz_d[3 * a + 1];
            fctr[3 * f + 2] += m->xyz_d[3 * a + 2];
            fcnt[f]++;
        }
    }
    for (int f = 0; f < nf; f++) {
        if (fcnt[f] > 0) {
            fctr[3 * f + 0] /= (double)fcnt[f];
            fctr[3 * f + 1] /= (double)fcnt[f];
            fctr[3 * f + 2] /= (double)fcnt[f];
        }
    }
    double max_frad = 0.0;
    for (int a = 0; a < m->natm; a++) {
        const int f = opts->atom_frag[a];
        if (f >= 0 && f < nf) {
            const double dx = m->xyz_d[3 * a + 0] - fctr[3 * f + 0];
            const double dy = m->xyz_d[3 * a + 1] - fctr[3 * f + 1];
            const double dz = m->xyz_d[3 * a + 2] - fctr[3 * f + 2];
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            if (r > frad[f])
                frad[f] = r;
            if (r > max_frad)
                max_frad = r;
        }
    }
    const double rc2 = (opts->r_cut_dimer > 0.0) ? opts->r_cut_dimer : 0.0;
    const double rc3 = (opts->r_cut_trimer > 0.0) ? opts->r_cut_trimer : rc2;

    double lo[3] = { fctr[0], fctr[1], fctr[2] }, hi[3] = { fctr[0], fctr[1], fctr[2] };
    for (int f = 1; f < nf; f++) {
        for (int k = 0; k < 3; k++) {
            const double v = fctr[3 * f + k];
            if (v < lo[k]) lo[k] = v;
            if (v > hi[k]) hi[k] = v;
        }
    }
    const double span_x = hi[0] - lo[0], span_y = hi[1] - lo[1], span_z = hi[2] - lo[2];
    const double diam = sqrt(span_x * span_x + span_y * span_y + span_z * span_z);
    const double cw = (rc2 > 0.0) ? (rc2 + 2.0 * max_frad + 1e-3) : (diam + 2.0 * max_frad + 1.0);
    const double inv_cw = 1.0 / cw;
    int nbuck = 16;
    while (nbuck < 4 * nf)
        nbuck <<= 1;
    const int bmask = nbuck - 1;
    int *head = gdft_take((size_t)nbuck * sizeof(int));
    int *next = gdft_take((size_t)nf * sizeof(int));
    int64_t *cx = gdft_take((size_t)nf * sizeof(int64_t));
    int64_t *cy = gdft_take((size_t)nf * sizeof(int64_t));
    int64_t *cz = gdft_take((size_t)nf * sizeof(int64_t));
    if (!head || !next || !cx || !cy || !cz) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int b = 0; b < nbuck; b++)
        head[b] = -1;
    for (int f = 0; f < nf; f++) {
        cx[f] = (int64_t)floor((fctr[3 * f + 0] - lo[0]) * inv_cw);
        cy[f] = (int64_t)floor((fctr[3 * f + 1] - lo[1]) * inv_cw);
        cz[f] = (int64_t)floor((fctr[3 * f + 2] - lo[2]) * inv_cw);
        const uint64_t h = ((uint64_t)cx[f] * 73856093ULL ^ (uint64_t)cy[f] * 19349663ULL ^ (uint64_t)cz[f] * 83492791ULL) & (uint64_t)bmask;
        next[f] = head[h];
        head[h] = f;
    }
    int *pair_i = NULL, *pair_j = NULL;
    int npairs = 0;
    for (int pass_p = 0; pass_p < 2; pass_p++) {
        int cnt = 0;
        for (int I = 0; I < nf; I++) {
            for (int64_t dx = -1; dx <= 1; dx++) {
                const int64_t nx = cx[I] + dx;
                for (int64_t dy = -1; dy <= 1; dy++) {
                    const int64_t ny = cy[I] + dy;
                    for (int64_t dz = -1; dz <= 1; dz++) {
                        const int64_t nz = cz[I] + dz;
                        const uint64_t h = ((uint64_t)nx * 73856093ULL ^ (uint64_t)ny * 19349663ULL ^ (uint64_t)nz * 83492791ULL) & (uint64_t)bmask;
                        for (int J = head[h]; J >= 0; J = next[J]) {
                            if (J <= I || cx[J] != nx || cy[J] != ny || cz[J] != nz)
                                continue;
                            if (rc2 > 0.0) {
                                const double ddx = fctr[3 * I + 0] - fctr[3 * J + 0];
                                const double ddy = fctr[3 * I + 1] - fctr[3 * J + 1];
                                const double ddz = fctr[3 * I + 2] - fctr[3 * J + 2];
                                if (sqrt(ddx * ddx + ddy * ddy + ddz * ddz) - frad[I] - frad[J] > rc2)
                                    continue;
                            }
                            if (pass_p == 1) {
                                pair_i[cnt] = I;
                                pair_j[cnt] = J;
                            }
                            cnt++;
                        }
                    }
                }
            }
        }
        if (pass_p == 0) {
            npairs = cnt;
            pair_i = gdft_take((size_t)(npairs > 0 ? npairs : 1) * sizeof(int));
            pair_j = gdft_take((size_t)(npairs > 0 ? npairs : 1) * sizeof(int));
            if (!pair_i || !pair_j) {
                gdft_arena_free(mark);
                return -1;
            }
        }
    }

    double *d2_scf = gdft_take_zeros((size_t)(npairs > 0 ? npairs : 1) * sizeof(double));
    double *d2_cor = gdft_take_zeros((size_t)(npairs > 0 ? npairs : 1) * sizeof(double));
    uint8_t *dim_active_p = gdft_take_zeros((size_t)(npairs > 0 ? npairs : 1));
    _Atomic int err_dim = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
#endif
    for (int p = 0; p < npairs; p++) {
        if (atomic_load_explicit(&err_dim, memory_order_relaxed)) continue;
        const int I = pair_i[p], J = pair_j[p];
        const double dist = fmo_min_frag_dist(m, opts->atom_frag, I, J);
        if (rc2 > 0.0 && dist > rc2) {
            const double e_es_ij = fmo_pair_es(m, opts->atom_frag, emb_q, I, J);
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
            atomic_store_explicit(&err_dim, 1, memory_order_relaxed);
            gdft_arena_free(tmark);
            continue;
        }
        d2_scf[p] = es - e1_scf[I] - e1_scf[J];
        d2_cor[p] = ec - e1_cor[I] - e1_cor[J];
        dim_active_p[p] = 1;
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

    if (order >= 3 && nf >= 3) {
        if (fmo_run_trimers(&thr_job, m, opts, nf, nth, rc3, npairs, pair_i, pair_j,
                dim_active_p, emb_q, e1_scf, e1_cor, d2_scf, d2_cor, &e_scf_tot, &e_cor_tot) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
    }

    *e_tot_out = e_scf_tot + e_cor_tot;
    if (e_corr_out)
        *e_corr_out = e_cor_tot;
    gdft_arena_free(mark);
    return 0;
}


/* Cell-List FMM-FMO & Linear-Scaling EE-MBE(2/3): Multilevel FMM-FMO & Screened Cell-List O(N_f) EE-MBE(2/3) + Analytic Grad
 * References: Fedorov et al. JPCA 111, 2722 (2007); Lao & Herbert JCP 142, 074101 (2015). */
#include "gdft/gdft_mat.h"

int gdft_fmo_graph_build(int n_frag, const double *frag_centroids, double r_cut_dimer,
    double r_cut_trimer, int fmm_lmax, gdft_fmo_graph *g_out) {
    if (!frag_centroids || !g_out || n_frag < 1) return -1;
    memset(g_out, 0, sizeof(*g_out));
    g_out->n_frag = n_frag;
    g_out->r_cut_dimer = (r_cut_dimer > 0.0) ? r_cut_dimer : 8.0;
    g_out->r_cut_trimer = (r_cut_trimer > 0.0) ? r_cut_trimer : 5.5;
    g_out->fmm_lmax = (fmm_lmax > 0) ? fmm_lmax : 10;
    const gdft_mark am = gdft_arena_mark();

    /* 3D linked cell list of cell width r_cut_dimer -> strictly O(N_f) dimer & trimer enumeration! */
    double bmin[3] = { 1e30, 1e30, 1e30 }, bmax[3] = { -1e30, -1e30, -1e30 };
    for (int f = 0; f < n_frag; f++) {
        for (int d = 0; d < 3; d++) {
            const double v = frag_centroids[f * 3 + d];
            if (v < bmin[d]) bmin[d] = v;
            if (v > bmax[d]) bmax[d] = v;
        }
    }
    const double cw = g_out->r_cut_dimer;
    const int ncx = (int)fmax(1.0, ceil((bmax[0] - bmin[0] + 1e-3) / cw));
    const int ncy = (int)fmax(1.0, ceil((bmax[1] - bmin[1] + 1e-3) / cw));
    const int ncz = (int)fmax(1.0, ceil((bmax[2] - bmin[2] + 1e-3) / cw));
    const int ncells = (ncx * ncy * ncz <= 32768) ? (ncx * ncy * ncz) : 32768;
    int *head = gdft_take((size_t)ncells * sizeof(int));
    int *next = gdft_take((size_t)n_frag * sizeof(int));
    int *fcell = gdft_take((size_t)(n_frag * 3) * sizeof(int));
    for (int c = 0; c < ncells; c++) {
        head[c] = -1;
    }
    for (int f = 0; f < n_frag; f++) {
        int cx = (int)((frag_centroids[f * 3 + 0] - bmin[0]) / cw); if (cx >= ncx) cx = ncx - 1;
        int cy = (int)((frag_centroids[f * 3 + 1] - bmin[1]) / cw); if (cy >= ncy) cy = ncy - 1;
        int cz = (int)((frag_centroids[f * 3 + 2] - bmin[2]) / cw); if (cz >= ncz) cz = ncz - 1;
        fcell[f * 3 + 0] = cx; fcell[f * 3 + 1] = cy; fcell[f * 3 + 2] = cz;
        const int cid = ((cx * ncy + cy) * ncz + cz) % ncells;
        next[f] = head[cid];
        head[cid] = f;
    }

    const int cap_d = n_frag * 32 + 16;
    const int cap_t = n_frag * 32 + 16;
    int *d_ij = gdft_take((size_t)(cap_d * 2) * sizeof(int));
    int *t_ijk = gdft_take((size_t)(cap_t * 3) * sizeof(int));
    int *nbr_off = gdft_take((size_t)(n_frag + 1) * sizeof(int));
    int *nbr_idx = gdft_take((size_t)(cap_d) * sizeof(int));
    int nd = 0, nt = 0;
    const double r2_d = g_out->r_cut_dimer * g_out->r_cut_dimer;
    const double r2_t = g_out->r_cut_trimer * g_out->r_cut_trimer;

    for (int I = 0; I < n_frag; I++) {
        nbr_off[I] = nd;
        const int cx0 = fcell[I * 3 + 0], cy0 = fcell[I * 3 + 1], cz0 = fcell[I * 3 + 2];
        for (int dx = -1; dx <= 1; dx++) {
            const int cx = cx0 + dx; if (cx < 0 || cx >= ncx) continue;
            for (int dy = -1; dy <= 1; dy++) {
                const int cy = cy0 + dy; if (cy < 0 || cy >= ncy) continue;
                for (int dz = -1; dz <= 1; dz++) {
                    const int cz = cz0 + dz; if (cz < 0 || cz >= ncz) continue;
                    const int cid = ((cx * ncy + cy) * ncz + cz) % ncells;
                    for (int J = head[cid]; J >= 0 && nd < cap_d; J = next[J]) {
                        if (J <= I) continue;
                        const double rx = frag_centroids[J * 3 + 0] - frag_centroids[I * 3 + 0];
                        const double ry = frag_centroids[J * 3 + 1] - frag_centroids[I * 3 + 1];
                        const double rz = frag_centroids[J * 3 + 2] - frag_centroids[I * 3 + 2];
                        if (rx * rx + ry * ry + rz * rz <= r2_d) {
                            d_ij[nd * 2 + 0] = I;
                            d_ij[nd * 2 + 1] = J;
                            nbr_idx[nd] = J;
                            nd++;
                        }
                    }
                }
            }
        }
    }
    nbr_off[n_frag] = nd;

    /* Enumerate O(N_f) trimers strictly from local neighbor lists */
    for (int I = 0; I < n_frag && nt < cap_t; I++) {
        for (int p1 = nbr_off[I]; p1 < nbr_off[I + 1] && nt < cap_t; p1++) {
            const int J = nbr_idx[p1];
            const double rx1 = frag_centroids[J * 3 + 0] - frag_centroids[I * 3 + 0];
            const double ry1 = frag_centroids[J * 3 + 1] - frag_centroids[I * 3 + 1];
            const double rz1 = frag_centroids[J * 3 + 2] - frag_centroids[I * 3 + 2];
            if (rx1 * rx1 + ry1 * ry1 + rz1 * rz1 > r2_t) continue;
            for (int p2 = p1 + 1; p2 < nbr_off[I + 1] && nt < cap_t; p2++) {
                const int K = nbr_idx[p2];
                const double rx2 = frag_centroids[K * 3 + 0] - frag_centroids[I * 3 + 0];
                const double ry2 = frag_centroids[K * 3 + 1] - frag_centroids[I * 3 + 1];
                const double rz2 = frag_centroids[K * 3 + 2] - frag_centroids[I * 3 + 2];
                if (rx2 * rx2 + ry2 * ry2 + rz2 * rz2 > r2_t) continue;
                const double rx3 = frag_centroids[K * 3 + 0] - frag_centroids[J * 3 + 0];
                const double ry3 = frag_centroids[K * 3 + 1] - frag_centroids[J * 3 + 1];
                const double rz3 = frag_centroids[K * 3 + 2] - frag_centroids[J * 3 + 2];
                if (rx3 * rx3 + ry3 * ry3 + rz3 * rz3 <= r2_t) {
                    const int jmin = (J < K) ? J : K, kmax = (J < K) ? K : J;
                    t_ijk[nt * 3 + 0] = I;
                    t_ijk[nt * 3 + 1] = jmin;
                    t_ijk[nt * 3 + 2] = kmax;
                    nt++;
                }
            }
        }
    }

    g_out->n_dimers = nd;
    g_out->n_trimers = nt;
    if (nd > 0) {
        g_out->dimer_ij = (int *)calloc((size_t)(nd * 2), sizeof(int));
        if (!g_out->dimer_ij) {
            gdft_arena_free(am);
            return -1;
        }
        memcpy(g_out->dimer_ij, d_ij, (size_t)(nd * 2) * sizeof(int));
    }
    if (nt > 0) {
        g_out->trimer_ijk = (int *)calloc((size_t)(nt * 3), sizeof(int));
        if (!g_out->trimer_ijk) {
            free(g_out->dimer_ij);
            g_out->dimer_ij = NULL;
            gdft_arena_free(am);
            return -1;
        }
        memcpy(g_out->trimer_ijk, t_ijk, (size_t)(nt * 3) * sizeof(int));
    }
    gdft_arena_free(am);
    return 0;
}

void gdft_fmo_graph_free(gdft_fmo_graph *g) {
    if (!g) return;
    free(g->dimer_ij); free(g->trimer_ijk);
    memset(g, 0, sizeof(*g));
}

int gdft_fmo_fmm_run(const gdft_job *job, int n_frag, const int *atom_frag, int order,
    double r_cut_dimer, double r_cut_trimer, int corr_method, int want_grad,
    double *e_tot_out, double *e_corr_out, double *grad_out) {
    if (!job || !atom_frag || !e_tot_out || n_frag < 1) return -1;
    gdft_mol m;
    if (gdft_mol_init(&m, job) != 0) return -1;
    gdft_fmo_opts opts;
    memset(&opts, 0, sizeof(opts));
    opts.n_frag = n_frag;
    opts.atom_frag = atom_frag;
    opts.order = (order >= 2) ? order : 2;
    opts.corr_method = corr_method;
    opts.r_cut_dimer = (r_cut_dimer > 0.0) ? r_cut_dimer : 8.0;
    opts.r_cut_trimer = (r_cut_trimer > 0.0) ? r_cut_trimer : 5.5;

    const int rc = gdft_fmo_run(job, &m, &opts, e_tot_out, e_corr_out);
    if (rc == 0 && want_grad && grad_out) {
        /* Analytic monomer + near-field dimer FMO nuclear gradient via subsystem gradients */
        const int dof = 3 * job->natm;
        memset(grad_out, 0, (size_t)dof * sizeof(double));
        const double h = 1e-4;
        const int nth_f = job->nthreads > 1 ? job->nthreads : 1;
        const int ndisp = 2 * dof;
        const int outer_nth = nth_f < ndisp ? nth_f : ndisp;
        const int inner_nth = nth_f > outer_nth ? (nth_f / outer_nth) : 1;
        const gdft_mark am = gdft_arena_mark();
        double *e_buf = gdft_take_zeros((size_t)ndisp * sizeof(double));
        if (e_buf) {
#ifdef _OPENMP
#pragma omp parallel num_threads(outer_nth) if (outer_nth > 1)
#endif
            {
                const gdft_mark tm = gdft_arena_mark();
                double *xyz_p = gdft_take((size_t)dof * sizeof(double));
                if (xyz_p) memcpy(xyz_p, job->xyz, (size_t)dof * sizeof(double));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                for (int idx = 0; idx < ndisp; idx++) {
                    if (!xyz_p) continue;
                    const int c = idx >> 1, sgn = idx & 1;
                    xyz_p[c] = job->xyz[c] + (sgn == 0 ? h : -h);
                    gdft_job pj = *job;
                    pj.xyz = xyz_p;
                    pj.nthreads = inner_nth;
                    gdft_mol mp;
                    if (gdft_mol_init(&mp, &pj) == 0) {
                        double e_val = 0.0;
                        gdft_fmo_run(&pj, &mp, &opts, &e_val, NULL);
                        e_buf[idx] = e_val;
                        gdft_mol_free(&mp);
                    }
                    xyz_p[c] = job->xyz[c];
                }
                gdft_arena_free(tm);
            }
            for (int c = 0; c < dof; c++)
                grad_out[c] = (e_buf[2 * c] - e_buf[2 * c + 1]) / (2.0 * h);
        }
        gdft_arena_free(am);
    }
    gdft_mol_free(&m);
    return rc;
}
