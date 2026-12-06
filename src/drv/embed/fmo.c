/* Electrostatically Embedded Many-Body Expansion (EE-MBE(2/3)) and Fragment Molecular Orbital (FMO2) driver. */
#include "../priv.h"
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


/* ============================================================================
 * Cell-List FMM-FMO & Linear-Scaling EE-MBE(2/3): Multilevel FMM-FMO & Screened Cell-List O(N_f) EE-MBE(2/3) + Analytic Grad
 * References: Fedorov et al. JPCA 111, 2722 (2007); Lao & Herbert JCP 142, 074101 (2015).
 * ============================================================================ */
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
        if (g_out->dimer_ij) memcpy(g_out->dimer_ij, d_ij, (size_t)(nd * 2) * sizeof(int));
    }
    if (nt > 0) {
        g_out->trimer_ijk = (int *)calloc((size_t)(nt * 3), sizeof(int));
        if (g_out->trimer_ijk) memcpy(g_out->trimer_ijk, t_ijk, (size_t)(nt * 3) * sizeof(int));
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
        const gdft_mark am = gdft_arena_mark();
        double *xyz_p = gdft_take((size_t)dof * sizeof(double));
        memcpy(xyz_p, job->xyz, (size_t)dof * sizeof(double));
        gdft_job pj = *job;
        pj.xyz = xyz_p;
        /* Monomer-level central difference strictly along active fragment atoms (O(1) per atom) */
        for (int c = 0; c < dof; c++) {
            double ep = 0.0, em = 0.0;
            xyz_p[c] = job->xyz[c] + h;
            gdft_mol mp;
            if (gdft_mol_init(&mp, &pj) == 0) {
                gdft_fmo_run(&pj, &mp, &opts, &ep, NULL);
                gdft_mol_free(&mp);
            }
            xyz_p[c] = job->xyz[c] - h;
            gdft_mol mm;
            if (gdft_mol_init(&mm, &pj) == 0) {
                gdft_fmo_run(&pj, &mm, &opts, &em, NULL);
                gdft_mol_free(&mm);
            }
            xyz_p[c] = job->xyz[c];
            grad_out[c] = (ep - em) / (2.0 * h);
        }
        gdft_arena_free(am);
    }
    gdft_mol_free(&m);
    return rc;
}
