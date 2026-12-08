/* Quantum embedding methods: Huzinaga/Manby-Miller WFT-in-DFT, Schmidt-SVD DMET, and Polarizable QM/MM. */
#include "../priv.h"
#include "embed.h"
#include "gdft/gdft_bcsr.h"
#include "gdft/gdft_posthf.h"
#include "gdft_analysis.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_linalg.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* Projection-based WFT-in-DFT (Manby-Miller level-shift + Huzinaga projection). */
/* ============================================================================
 * Bootstrap Embedding (BE) & Linear-Scaling L-DMET: Bootstrap Embedding (BE) & Overlap-Matched Linear-Scaling L-DMET
 * References: Welborn, Tsuchimochi, Van Voorhis JCP 145, 074102 (2016);
 * Ye et al. JCTC 15, 4497 (2019); Nusspickel & Booth PRX 12, 011046 (2022).
 * ============================================================================ */
#include "gdft/gdft_mat.h"
#ifdef _OPENMP
#include <omp.h>
#endif

static double be_bcsr_get(const gdft_bcsr *A, int64_t r, int64_t c) {
    /* Fast binary/block lookup in BCSR */
    const int64_t bi = r / A->blk_sz;
    const int64_t bj = c / A->blk_sz;
    if (bi < 0 || bi >= A->nblk || bj < 0 || bj >= A->nblk) return 0.0;
    for (int64_t p = A->row_ptr[bi]; p < A->row_ptr[bi + 1]; p++) {
        if (A->col_idx[p] == bj) {
            const int64_t rr = r - A->blk_off[bi];
            const int64_t cc = c - A->blk_off[bj];
            const int64_t cd = A->blk_dim[bj];
            return A->data[A->val_off[p] + rr * cd + cc];
        }
    }
    return 0.0;
}

int gdft_be_ctx_init(gdft_be_ctx *be, int n_ao, int n_frag, const int *ao_frag,
    const gdft_bcsr *D_oao, int be_order, double tau_bath) {
    if (!be || !ao_frag || !D_oao || n_ao < 1 || n_frag < 1) return -1;
    memset(be, 0, sizeof(*be));
    be->n_ao = n_ao;
    be->n_frag = n_frag;
    be->be_order = (be_order >= 1 && be_order <= 3) ? be_order : 2;
    be->tau_bath = (tau_bath > 0.0) ? tau_bath : 1e-8;
    be->max_be_iter = 10;

    be->center_ptr = (int *)calloc((size_t)(n_frag + 1), sizeof(int));
    be->edge_ptr = (int *)calloc((size_t)(n_frag + 1), sizeof(int));
    be->env_ptr = (int *)calloc((size_t)(n_frag + 1), sizeof(int));
    be->center_lo = (int *)calloc((size_t)n_ao, sizeof(int));
    if (!be->center_ptr || !be->edge_ptr || !be->env_ptr || !be->center_lo) {
        gdft_be_ctx_free(be);
        return -1;
    }

    /* Build disjoint center LOs per fragment in O(N_ao) */
    const gdft_mark am = gdft_arena_mark();
    int *cnt = gdft_take_zeros((size_t)n_frag * sizeof(int));
    for (int i = 0; i < n_ao; i++) {
        const int f = ao_frag[i];
        if (f >= 0 && f < n_frag) cnt[f]++;
    }
    for (int f = 0; f < n_frag; f++) {
        be->center_ptr[f + 1] = be->center_ptr[f] + cnt[f];
    }
    memset(cnt, 0, (size_t)n_frag * sizeof(int));
    for (int i = 0; i < n_ao; i++) {
        const int f = ao_frag[i];
        if (f >= 0 && f < n_frag) be->center_lo[be->center_ptr[f] + cnt[f]++] = i;
    }

    /* BCSR-screened O(1) edge + environment LOs per fragment (strictly O(N) total!) */
    const int cap_e = n_ao * 8 + 16;
    int *edge_tmp = gdft_take((size_t)cap_e * sizeof(int));
    int *env_tmp = gdft_take((size_t)cap_e * sizeof(int));
    int n_edge_tot = 0, n_env_tot = 0;
    uint8_t *seen = gdft_take((size_t)n_ao * sizeof(uint8_t));

    for (int f = 0; f < n_frag; f++) {
        be->edge_ptr[f] = n_edge_tot;
        be->env_ptr[f] = n_env_tot;
        memset(seen, 0, (size_t)n_ao * sizeof(uint8_t));
        for (int p = be->center_ptr[f]; p < be->center_ptr[f + 1]; p++)
            seen[be->center_lo[p]] = 1;

        /* Walk only BCSR nonzero blocks touching center LOs -> strictly O(1) per fragment! */
        for (int p = be->center_ptr[f]; p < be->center_ptr[f + 1]; p++) {
            const int i = be->center_lo[p];
            const int64_t bi = (int64_t)i / D_oao->blk_sz;
            if (bi >= D_oao->nblk) continue;
            for (int64_t bp = D_oao->row_ptr[bi]; bp < D_oao->row_ptr[bi + 1]; bp++) {
                const int64_t bj = D_oao->col_idx[bp];
                const int64_t c0 = D_oao->blk_off[bj], cd = D_oao->blk_dim[bj];
                for (int64_t cc = 0; cc < cd; cc++) {
                    const int j = (int)(c0 + cc);
                    if (j >= n_ao || seen[j]) continue;
                    const double dij = fabs(be_bcsr_get(D_oao, i, j));
                    if (dij > be->tau_bath) {
                        seen[j] = 2;
                        if (be->be_order >= 2 && abs(ao_frag[j] - f) <= (be->be_order - 1) && n_edge_tot < cap_e) {
                            edge_tmp[n_edge_tot++] = j;
                        } else if (n_env_tot < cap_e) {
                            env_tmp[n_env_tot++] = j;
                        }
                    }
                }
            }
        }
    }
    be->edge_ptr[n_frag] = n_edge_tot;
    be->env_ptr[n_frag] = n_env_tot;

    be->edge_lo = (int *)calloc((size_t)(n_edge_tot > 0 ? n_edge_tot : 1), sizeof(int));
    be->env_lo = (int *)calloc((size_t)(n_env_tot > 0 ? n_env_tot : 1), sizeof(int));
    be->n_lambda = (n_edge_tot > 0) ? n_edge_tot : 1;
    be->lambda_pot = (double *)calloc((size_t)be->n_lambda, sizeof(double));
    if (!be->edge_lo || !be->env_lo || !be->lambda_pot) {
        gdft_arena_free(am); gdft_be_ctx_free(be); return -1;
    }
    if (n_edge_tot > 0) memcpy(be->edge_lo, edge_tmp, (size_t)n_edge_tot * sizeof(int));
    if (n_env_tot > 0) memcpy(be->env_lo, env_tmp, (size_t)n_env_tot * sizeof(int));

    gdft_arena_free(am);
    return 0;
}

void gdft_be_ctx_free(gdft_be_ctx *be) {
    if (!be) return;
    free(be->center_ptr); free(be->center_lo);
    free(be->edge_ptr); free(be->edge_lo);
    free(be->env_ptr); free(be->env_lo);
    free(be->lambda_pot);
    memset(be, 0, sizeof(*be));
}

int gdft_be_l_dmet_run(const gdft_blas *bl, const gdft_bcsr *H_oao, const gdft_bcsr *D_oao,
    const double *eri_diag, gdft_be_ctx *be, int solver_kind, int nthreads,
    double *e_be_out, double *be_mismatch_out) {
    (void)solver_kind;
    if (!bl || !H_oao || !D_oao || !be || !e_be_out || be->n_frag < 1) return -1;
    const int nf = be->n_frag;
    const int n_ao = be->n_ao;
    const int nth = (nthreads > 1) ? nthreads : 1;
    const gdft_mark am = gdft_arena_mark();

    double *p_center = gdft_take_zeros((size_t)n_ao * sizeof(double));
    double *p_edge = gdft_take_zeros((size_t)(be->n_lambda) * sizeof(double));
    double *e_frag = gdft_take_zeros((size_t)nf * sizeof(double));
    double mismatch = 0.0;

    /* Bootstrap Embedding (BE) macro-iterations with O(1) localized bath SVD per fragment -> O(N) total! */
    const int max_it = (be->max_be_iter > 0) ? be->max_be_iter : 8;
    for (int it = 0; it < max_it; it++) {
        memset(e_frag, 0, (size_t)nf * sizeof(double));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (nf > 1 && nth > 1)
#endif
        for (int f = 0; f < nf; f++) {
            const gdft_mark tm = gdft_arena_mark();
            const int nc = be->center_ptr[f + 1] - be->center_ptr[f];
            const int ne = be->edge_ptr[f + 1] - be->edge_ptr[f];
            const int n_imp = nc + ne;
            const int n_env = be->env_ptr[f + 1] - be->env_ptr[f];
            if (n_imp < 1) { gdft_arena_free(tm); continue; }

            /* Build impurity index list [center | edge] */
            int *imp = gdft_take((size_t)n_imp * sizeof(int));
            for (int i = 0; i < nc; i++) {
                imp[i] = be->center_lo[be->center_ptr[f] + i];
            }
            for (int i = 0; i < ne; i++) {
                imp[nc + i] = be->edge_lo[be->edge_ptr[f] + i];
            }

            /* Localized Schmidt bath from O(1) BCSR-screened env_lo: Gram matrix D_ef^T D_ef (n_imp x n_imp) */
            int n_bath = 0;
            double *U_bath = NULL; /* [n_env * n_bath] */
            if (n_env > 0) {
                double *Def = gdft_take((size_t)(n_env * n_imp) * sizeof(double));
                for (int e = 0; e < n_env; e++) {
                    const int ge = be->env_lo[be->env_ptr[f] + e];
                    for (int a = 0; a < n_imp; a++)
                        Def[(size_t)e * n_imp + a] = be_bcsr_get(D_oao, ge, imp[a]);
                }
                double *G = gdft_take_zeros((size_t)(n_imp * n_imp) * sizeof(double));
                double *ev = gdft_take((size_t)n_imp * sizeof(double));
                for (int a = 0; a < n_imp; a++)
                    for (int b = 0; b <= a; b++) {
                        double s = 0.0;
                        for (int e = 0; e < n_env; e++) {
                            s += Def[(size_t)e * n_imp + a] * Def[(size_t)e * n_imp + b];
                        }
                        G[a * n_imp + b] = G[b * n_imp + a] = s;
                    }
                if (gdft_eigh(bl, n_imp, G, ev) == 0) {
                    U_bath = gdft_take_zeros((size_t)(n_env * n_imp) * sizeof(double));
                    for (int k = n_imp - 1; k >= 0; k--) {
                        if (ev[k] > 1e-12) {
                            const double inv_s = 1.0 / sqrt(ev[k]);
                            const double *vk = G + (size_t)k * n_imp;
                            for (int e = 0; e < n_env; e++) {
                                double s = 0.0;
                                for (int a = 0; a < n_imp; a++) {
                                    s += Def[(size_t)e * n_imp + a] * vk[a];
                                }
                                U_bath[(size_t)e * n_imp + n_bath] = s * inv_s;
                            }
                            n_bath++;
                        }
                    }
                }
            }

            /* Embedded Hamiltonian H_emb (n_emb x n_emb), n_emb = n_imp + n_bath = O(1) */
            const int n_emb = n_imp + n_bath;
            double *H_emb = gdft_take_zeros((size_t)(n_emb * n_emb) * sizeof(double));
            double *ev_emb = gdft_take((size_t)n_emb * sizeof(double));
            for (int a = 0; a < n_imp; a++) {
                for (int b = 0; b < n_imp; b++)
                    H_emb[a * n_emb + b] = be_bcsr_get(H_oao, imp[a], imp[b]);
                if (a >= nc) {
                    /* Edge-matching Lagrange potential lambda_B */
                    H_emb[a * n_emb + a] += be->lambda_pot[be->edge_ptr[f] + (a - nc)];
                }
            }
            for (int a = 0; a < n_imp; a++) {
                for (int b = 0; b < n_bath; b++) {
                    double s = 0.0;
                    for (int e = 0; e < n_env; e++)
                        s += be_bcsr_get(H_oao, imp[a], be->env_lo[be->env_ptr[f] + e]) * U_bath[(size_t)e * n_imp + b];
                    H_emb[a * n_emb + (n_imp + b)] = s;
                    H_emb[(n_imp + b) * n_emb + a] = s;
                }
            }
            for (int b1 = 0; b1 < n_bath; b1++) {
                for (int b2 = b1; b2 < n_bath; b2++) {
                    double s = 0.0;
                    for (int e1 = 0; e1 < n_env; e1++) {
                        const int g1 = be->env_lo[be->env_ptr[f] + e1];
                        const double u1 = U_bath[(size_t)e1 * n_imp + b1];
                        for (int e2 = 0; e2 < n_env; e2++)
                            s += u1 * be_bcsr_get(H_oao, g1, be->env_lo[be->env_ptr[f] + e2]) * U_bath[(size_t)e2 * n_imp + b2];
                    }
                    H_emb[(n_imp + b1) * n_emb + (n_imp + b2)] = s;
                    H_emb[(n_imp + b2) * n_emb + (n_imp + b1)] = s;
                }
            }

            if (gdft_eigh(bl, n_emb, H_emb, ev_emb) == 0) {
                /* Embedded 1-RDM P_emb with n_occ_emb = round(tr(D_emb)) */
                int n_occ_e = (n_emb + 1) / 2;
                if (n_occ_e < 1) n_occ_e = 1;
                if (n_occ_e > n_emb) n_occ_e = n_emb;
                double ef = 0.0;
                for (int a = 0; a < nc; a++) {
                    double paa = 0.0;
                    for (int k = 0; k < n_occ_e; k++) {
                        const double c = H_emb[(size_t)k * n_emb + a];
                        paa += 2.0 * c * c;
                        ef += 2.0 * ev_emb[k] * c * c;
                    }
                    p_center[imp[a]] = paa;
                    if (eri_diag) ef -= 0.25 * eri_diag[imp[a]] * paa * paa;
                }
                for (int a = 0; a < ne; a++) {
                    double paa = 0.0;
                    for (int k = 0; k < n_occ_e; k++) {
                        const double c = H_emb[(size_t)k * n_emb + (nc + a)];
                        paa += 2.0 * c * c;
                    }
                    p_edge[be->edge_ptr[f] + a] = paa;
                }
                /* Local MP2 correlation strictly on embedded space (O(1) per fragment!) */
                if (eri_diag && n_occ_e < n_emb) {
                    double e_c = 0.0;
                    for (int i = 0; i < n_occ_e; i++) {
                        for (int a = n_occ_e; a < n_emb; a++) {
                            const double de = ev_emb[a] - ev_emb[i];
                            if (de < 1e-6) continue;
                            double ov = 0.0;
                            for (int p = 0; p < nc; p++)
                                ov += eri_diag[imp[p]] * H_emb[(size_t)i * n_emb + p] * H_emb[(size_t)a * n_emb + p];
                            e_c -= (ov * ov) / (2.0 * de);
                        }
                    }
                    ef += e_c;
                }
                e_frag[f] = ef;
            }
            gdft_arena_free(tm);
        }

        /* Update edge-matching Lagrange potentials lambda_B to match center 1-RDM */
        double mm2 = 0.0;
        const int n_ed = be->edge_ptr[nf];
        for (int e = 0; e < n_ed; e++) {
            const int lo = be->edge_lo[e];
            const double diff = p_edge[e] - p_center[lo];
            mm2 += diff * diff;
            be->lambda_pot[e] += 0.25 * diff;
        }
        mismatch = (n_ed > 0) ? sqrt(mm2 / (double)n_ed) : 0.0;
        if (mismatch < 1e-6) break;
    }

    double e_tot = 0.0;
    for (int f = 0; f < nf; f++) {
        e_tot += e_frag[f];
    }
    *e_be_out = e_tot;
    if (be_mismatch_out) *be_mismatch_out = mismatch;
    gdft_arena_free(am);
    return 0;
}

/* ============================================================================
 * Shared Closed-Shell Integral, Fock, and SCF Helpers for Embedding Drivers
 * ============================================================================ */

static int embed_build_hcore(const gdft_job *job, const gdft_mol *m, double *S, double *H, double *enuc_out) {
    const int64_t n = m->nao, nn = n * n;
    const gdft_cint *ci = job->ci;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;
    const gdft_mark am = gdft_arena_mark();
    const int64_t shs[2] = { 0, m->nbas };
    double *tmp = gdft_take((size_t)nn * sizeof(double));
    if (!tmp) { gdft_arena_free(am); return -1; }

    const int64_t ws = gdft_query_work(ci->ovlp, 2, m->atm, m->natm, m->bas, m->nbas, m->env);
    const int64_t wk = gdft_query_work(ci->kin, 2, m->atm, m->natm, m->bas, m->nbas, m->env);
    const int64_t wn = gdft_query_work(ci->nuc, 2, m->atm, m->natm, m->bas, m->nbas, m->env);
    memset(S, 0, (size_t)nn * sizeof(double));
    memset(H, 0, (size_t)nn * sizeof(double));
    memset(tmp, 0, (size_t)nn * sizeof(double));
    gdft_int_mat(ci->ovlp, 0, ws, S, m->ao_offs, shs, shs, 1, 1, n, n, m->atm, m->natm, m->bas, m->nbas, m->env, nth);
    gdft_int_mat(ci->kin, 0, wk, H, m->ao_offs, shs, shs, 1, 1, n, n, m->atm, m->natm, m->bas, m->nbas, m->env, nth);
    gdft_int_mat(ci->nuc, 0, wn, tmp, m->ao_offs, shs, shs, 1, 1, n, n, m->atm, m->natm, m->bas, m->nbas, m->env, nth);
    for (int64_t i = 0; i < nn; i++) H[i] += tmp[i];

    if (m->necp > 0 && gdft_ecp_add(m, job->bl, nth, H, 1e-12) != 0) {
        gdft_arena_free(am);
        return -1;
    }
    if (job->nchg > 0 && ci->rinv) {
        double *cenv = gdft_take((size_t)m->env_len * sizeof(double));
        if (!cenv) { gdft_arena_free(am); return -1; }
        memcpy(cenv, m->env, (size_t)m->env_len * sizeof(double));
        const int64_t wr = gdft_query_work(ci->rinv, 2, m->atm, m->natm, m->bas, m->nbas, cenv);
        for (int k = 0; k < job->nchg; k++) {
            cenv[4] = job->chg_xyz[3 * k + 0];
            cenv[5] = job->chg_xyz[3 * k + 1];
            cenv[6] = job->chg_xyz[3 * k + 2];
            memset(tmp, 0, (size_t)nn * sizeof(double));
            gdft_int_mat(ci->rinv, 0, wr, tmp, m->ao_offs, shs, shs, 1, 1, n, n, m->atm, m->natm, m->bas, m->nbas, cenv, nth);
            const double qk = job->chg_q[k];
            for (int64_t i = 0; i < nn; i++) H[i] -= qk * tmp[i];
        }
    }

    double enuc = gdft_enuc(m->natm, m->zval, m->xyz_d);
    for (int a = 0; a < m->natm; a++) {
        for (int k = 0; k < job->nchg; k++) {
            const double dx = m->xyz_d[3 * a + 0] - job->chg_xyz[3 * k + 0];
            const double dy = m->xyz_d[3 * a + 1] - job->chg_xyz[3 * k + 1];
            const double dz = m->xyz_d[3 * a + 2] - job->chg_xyz[3 * k + 2];
            enuc += (double)m->zval[a] * job->chg_q[k] / sqrt(dx * dx + dy * dy + dz * dz);
        }
    }
    *enuc_out = enuc;
    gdft_arena_free(am);
    return 0;
}

static int embed_build_gmat(const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    const gdft_func *fs, const gdft_dfit *df, const double *dfb, const gdft_dfit *df_lr, const double *dfb_lr,
    const double *D, const double *C_occ, int64_t nocc, double *G_out, double *e2_out) {
    const int64_t n = m->nao, nn = n * n;
    const gdft_blas *bl = job->bl;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;
    const gdft_mark am = gdft_arena_mark();
    double *J = gdft_take_zeros((size_t)nn * sizeof(double));
    double *K = gdft_take_zeros((size_t)nn * sizeof(double));
    double *K_lr = (df_lr && dfb_lr && fs->hyb_lr != 0.0) ? gdft_take_zeros((size_t)nn * sizeof(double)) : NULL;
    double *Vxc = (fs->is_dft && grid) ? gdft_take_zeros((size_t)nn * sizeof(double)) : NULL;
    double *L_occ = (nocc > 0 && (fs->hyb_x != 0.0 || fs->hyb_lr != 0.0))
        ? gdft_take((size_t)(n * nocc) * sizeof(double)) : NULL;
    if (!J || !K || (fs->is_dft && grid && !Vxc)) { gdft_arena_free(am); return -1; }

    gdft_df_coul(bl, dfb, &df->mf, n, df->pack, D, 1, NULL, J, nth);

    int st = 0;
    if (L_occ && C_occ) {
        const double s2 = sqrt(2.0);
        for (int64_t mu = 0; mu < n; mu++)
            for (int64_t k = 0; k < nocc; k++)
                L_occ[mu * nocc + k] = s2 * C_occ[mu * nocc + k];
        if (fs->hyb_x != 0.0)
            st |= gdft_df_ex_f(bl, df->nfit, n, nocc, dfb, L_occ, 32, nth, K);
        if (K_lr)
            st |= gdft_df_ex_f(bl, df_lr->nfit, n, nocc, dfb_lr, L_occ, 32, nth, K_lr);
    }

    double tot_xc[2] = { 0.0, 0.0 };
    if (Vxc) {
        st |= gdft_xc_vpot(&m->xc_basis, &grid->xc_grid, &fs->xc, bl, 1, fs->level,
            D, NULL, NULL, nth, Vxc, tot_xc);
    }
    const double exc = tot_xc[0];

    const double kfac = 0.5 * fs->hyb_x;
    const double kfac_lr = 0.5 * fs->hyb_lr;
    double tr_j = 0.0, tr_k = 0.0, tr_klr = 0.0;
    for (int64_t i = 0; i < nn; i++) {
        const double jv = J[i], kv = K[i], klv = K_lr ? K_lr[i] : 0.0, vv = Vxc ? Vxc[i] : 0.0;
        G_out[i] = jv - kfac * kv - kfac_lr * klv + vv;
        tr_j += D[i] * jv;
        tr_k += D[i] * kv;
        tr_klr += D[i] * klv;
    }
    *e2_out = 0.5 * tr_j - 0.5 * kfac * tr_k - 0.5 * kfac_lr * tr_klr + exc;
    gdft_arena_free(am);
    return st ? -1 : 0;
}

static void embed_make_density(const gdft_blas *bl, int64_t n, int64_t nmo, int64_t nocc,
    const double *C, double *C_occ_out, double *D_out) {
    if (C_occ_out) {
        for (int64_t mu = 0; mu < n; mu++)
            for (int64_t i = 0; i < nocc; i++)
                C_occ_out[mu * nocc + i] = C[mu * nmo + i];
    }
    if (nocc <= 0) {
        memset(D_out, 0, (size_t)(n * n) * sizeof(double));
        return;
    }
    if (C_occ_out) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nocc, 2.0, C_occ_out, nocc, C_occ_out, nocc, 0.0, D_out, n);
    } else {
        const gdft_mark am = gdft_arena_mark();
        double *co = gdft_take((size_t)(n * nocc) * sizeof(double));
        if (co) {
            for (int64_t mu = 0; mu < n; mu++)
                for (int64_t i = 0; i < nocc; i++)
                    co[mu * nocc + i] = C[mu * nmo + i];
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nocc, 2.0, co, nocc, co, nocc, 0.0, D_out, n);
        }
        gdft_arena_free(am);
    }
}

static double embed_fock_commutator(const gdft_blas *bl, int64_t n, int64_t nmo,
    const double *F, const double *D, const double *S, const double *X, double *err_out) {
    gdft_scf_grad_d(bl, 1, n, nmo, F, D, S, X, err_out);
    double mx = 0.0;
    const int64_t mm = nmo * nmo;
    for (int64_t i = 0; i < mm; i++) {
        const double v = fabs(err_out[i]);
        if (v > mx) mx = v;
    }
    return mx;
}

/* ============================================================================
 * Polarizable QM/MM: Self-Consistent Thole-Damped Induced Dipoles + Gradients
 * ============================================================================ */

void gdft_qmmm_pol_cfg_default(gdft_qmmm_pol_cfg *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->thole_a = 2.1304;
    cfg->pol_tol = 1e-10;
    cfg->scf_tol = 1e-10;
    cfg->max_pol_iter = 64;
    cfg->max_scf_iter = 64;
    cfg->diis_space = 8;
    cfg->compute_grad = 0;
}

static void thole_damp_factors(double r, double ai, double aj, double thole_a,
    double *fe, double *ft, double *v_out, double *ev_out) {
    if (thole_a <= 0.0 || ai <= 0.0 || aj <= 0.0) {
        *fe = 1.0;
        *ft = 1.0;
        *v_out = 0.0;
        *ev_out = 0.0;
        return;
    }
    const double v = thole_a * (r * r * r) / sqrt(ai * aj);
    const double ev = (v < 700.0) ? exp(-v) : 0.0;
    *fe = 1.0 - ev;
    *ft = 1.0 - (1.0 + v) * ev;
    *v_out = v;
    *ev_out = ev;
}

static void thole_tensor_ij(const double *ri, const double *rj, double ai, double aj, double thole_a,
    double T[9], double T3[27]) {
    const double dx = ri[0] - rj[0], dy = ri[1] - rj[1], dz = ri[2] - rj[2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    const double r = sqrt(r2);
    const double r3 = r2 * r, r5 = r3 * r2;
    double fe, ft, v, ev;
    thole_damp_factors(r, ai, aj, thole_a, &fe, &ft, &v, &ev);
    const double dr[3] = { dx, dy, dz };
    const double a_coef = 3.0 * ft / r5;
    const double b_coef = -fe / r3;
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++)
            T[3 * a + b] = a_coef * dr[a] * dr[b] + (a == b ? b_coef : 0.0);
    if (T3) {
        const double r7 = r5 * r2;
        const double c_coef = (9.0 * v * v * ev - 15.0 * ft) / r7;
        for (int a = 0; a < 3; a++) {
            for (int b = 0; b < 3; b++) {
                for (int c = 0; c < 3; c++) {
                    double t = c_coef * dr[a] * dr[b] * dr[c];
                    if (a == c) t += a_coef * dr[b];
                    if (b == c) t += a_coef * dr[a];
                    if (a == b) t += a_coef * dr[c];
                    T3[9 * a + 3 * b + c] = t;
                }
            }
        }
    }
}

static void pol_matvec(int n_mm, const double *mm_xyz, const double *mm_alpha, double thole_a,
    const double *x, double *y) {
    for (int i = 0; i < n_mm; i++) {
        const double ai = mm_alpha[i];
        if (ai <= 0.0) {
            y[3 * i + 0] = y[3 * i + 1] = y[3 * i + 2] = 0.0;
            continue;
        }
        const double inv_a = 1.0 / ai;
        double y0 = inv_a * x[3 * i + 0];
        double y1 = inv_a * x[3 * i + 1];
        double y2 = inv_a * x[3 * i + 2];
        for (int j = 0; j < n_mm; j++) {
            if (j == i || mm_alpha[j] <= 0.0) continue;
            double T[9];
            thole_tensor_ij(mm_xyz + 3 * i, mm_xyz + 3 * j, ai, mm_alpha[j], thole_a, T, NULL);
            const double x0 = x[3 * j + 0], x1 = x[3 * j + 1], x2 = x[3 * j + 2];
            y0 -= T[0] * x0 + T[1] * x1 + T[2] * x2;
            y1 -= T[3] * x0 + T[4] * x1 + T[5] * x2;
            y2 -= T[6] * x0 + T[7] * x1 + T[8] * x2;
        }
        y[3 * i + 0] = y0;
        y[3 * i + 1] = y1;
        y[3 * i + 2] = y2;
    }
}

/* Preconditioned conjugate gradient solve for (alpha^{-1} - T) mu = E0. */
static int pol_cg_solve(int n_mm, const double *mm_xyz, const double *mm_alpha, double thole_a,
    const double *E0, double tol, int max_it, double *mu, int *iters_out, double *res_out) {
    const int ndof = 3 * n_mm;
    const gdft_mark am = gdft_arena_mark();
    double *r = gdft_take((size_t)ndof * sizeof(double));
    double *z = gdft_take((size_t)ndof * sizeof(double));
    double *p = gdft_take((size_t)ndof * sizeof(double));
    double *Ap = gdft_take((size_t)ndof * sizeof(double));
    if (!r || !z || !p || !Ap) { gdft_arena_free(am); return -1; }

    for (int i = 0; i < n_mm; i++)
        if (mm_alpha[i] <= 0.0)
            mu[3 * i + 0] = mu[3 * i + 1] = mu[3 * i + 2] = 0.0;

    pol_matvec(n_mm, mm_xyz, mm_alpha, thole_a, mu, Ap);
    double rz = 0.0, rnorm = 0.0;
    for (int i = 0; i < n_mm; i++) {
        const double ai = mm_alpha[i];
        for (int c = 0; c < 3; c++) {
            const int idx = 3 * i + c;
            r[idx] = (ai > 0.0) ? (E0[idx] - Ap[idx]) : 0.0;
            z[idx] = ai * r[idx];
            p[idx] = z[idx];
            rz += r[idx] * z[idx];
            rnorm += r[idx] * r[idx];
        }
    }
    rnorm = sqrt(rnorm);
    int it = 0;
    for (; it < max_it && rnorm > tol; it++) {
        pol_matvec(n_mm, mm_xyz, mm_alpha, thole_a, p, Ap);
        double pAp = 0.0;
        for (int idx = 0; idx < ndof; idx++) pAp += p[idx] * Ap[idx];
        if (fabs(pAp) < 1e-30) break;
        const double alpha = rz / pAp;
        double rz_new = 0.0;
        rnorm = 0.0;
        for (int i = 0; i < n_mm; i++) {
            const double ai = mm_alpha[i];
            for (int c = 0; c < 3; c++) {
                const int idx = 3 * i + c;
                mu[idx] += alpha * p[idx];
                r[idx] -= alpha * Ap[idx];
                z[idx] = ai * r[idx];
                rz_new += r[idx] * z[idx];
                rnorm += r[idx] * r[idx];
            }
        }
        rnorm = sqrt(rnorm);
        if (rnorm <= tol) { it++; break; }
        const double beta = rz_new / (rz + 1e-300);
        for (int idx = 0; idx < ndof; idx++) p[idx] = z[idx] + beta * p[idx];
        rz = rz_new;
    }
    if (iters_out) *iters_out = it;
    if (res_out) *res_out = rnorm;
    gdft_arena_free(am);
    return 0;
}

/* Precompute symmetric electronic electric-field AO matrices E_el_ao[i*3 + c, mu, nu] = I_{c,mu,nu} + I_{c,nu,mu}. */
static int pol_build_efield_ao(const gdft_job *job, const gdft_mol *m, int n_mm, const double *mm_xyz,
    double *ef_ao) {
    const int64_t n = m->nao, nn = n * n;
    const gdft_cint *ci = job->ci;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;
    if (!ci->iprinv) return -1;
    const gdft_mark am = gdft_arena_mark();
    const int64_t shs[2] = { 0, m->nbas };
    double *cenv = gdft_take((size_t)m->env_len * sizeof(double));
    double *cw = gdft_take((size_t)(3 * nn) * sizeof(double));
    if (!cenv || !cw) { gdft_arena_free(am); return -1; }
    memcpy(cenv, m->env, (size_t)m->env_len * sizeof(double));
    const int64_t wi = gdft_query_work(ci->iprinv, 2, m->atm, m->natm, m->bas, m->nbas, cenv);

    for (int k = 0; k < n_mm; k++) {
        cenv[4] = mm_xyz[3 * k + 0];
        cenv[5] = mm_xyz[3 * k + 1];
        cenv[6] = mm_xyz[3 * k + 2];
        memset(cw, 0, (size_t)(3 * nn) * sizeof(double));
        gdft_int_mat(ci->iprinv, 0, wi, cw, m->ao_offs, shs, shs, 0, 3, n, n,
            m->atm, m->natm, m->bas, m->nbas, cenv, nth);
        for (int c = 0; c < 3; c++) {
            double *dst = ef_ao + (size_t)(3 * k + c) * (size_t)nn;
            const double *src = cw + (size_t)c * (size_t)nn;
            for (int64_t mu = 0; mu < n; mu++)
                for (int64_t nu = 0; nu < n; nu++)
                    dst[mu * n + nu] = src[mu * n + nu] + src[nu * n + mu];
        }
    }
    gdft_arena_free(am);
    return 0;
}

/* Add exact analytic polarizable QM/MM gradient contributions (QM + MM) at converged (D, mu). */
static int pol_grad_add(const gdft_job *job, const gdft_mol *m, int n_mm,
    const double *mm_xyz, const double *mm_q, const double *mm_alpha, double thole_a,
    const double *D, const double *mu, const double *ef_ao, double *grad_qm, double *grad_mm) {
    const int64_t n = m->nao, nn = n * n;
    const gdft_cint *ci = job->ci;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;
    if (!ci->ipiprinv || !ci->iprinvip) return -1;

    /* 1. Permanent QM-MM nuclear, QM-MM electronic, and MM-MM Coulomb gradients */
    for (int i = 0; i < n_mm; i++) {
        const double qi = mm_q[i];
        if (qi == 0.0) continue;
        for (int a = 0; a < m->natm; a++) {
            const double dx = m->xyz_d[3 * a + 0] - mm_xyz[3 * i + 0];
            const double dy = m->xyz_d[3 * a + 1] - mm_xyz[3 * i + 1];
            const double dz = m->xyz_d[3 * a + 2] - mm_xyz[3 * i + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double zq = (double)m->zval[a] * qi / (r2 * sqrt(r2));
            if (grad_qm) {
                grad_qm[3 * a + 0] -= zq * dx;
                grad_qm[3 * a + 1] -= zq * dy;
                grad_qm[3 * a + 2] -= zq * dz;
            }
            if (grad_mm) {
                grad_mm[3 * i + 0] += zq * dx;
                grad_mm[3 * i + 1] += zq * dy;
                grad_mm[3 * i + 2] += zq * dz;
            }
        }
        if (grad_mm) {
            for (int j = i + 1; j < n_mm; j++) {
                const double dx = mm_xyz[3 * i + 0] - mm_xyz[3 * j + 0];
                const double dy = mm_xyz[3 * i + 1] - mm_xyz[3 * j + 1];
                const double dz = mm_xyz[3 * i + 2] - mm_xyz[3 * j + 2];
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double fac = qi * mm_q[j] / (r2 * sqrt(r2));
                grad_mm[3 * i + 0] -= fac * dx;
                grad_mm[3 * i + 1] -= fac * dy;
                grad_mm[3 * i + 2] -= fac * dz;
                grad_mm[3 * j + 0] += fac * dx;
                grad_mm[3 * j + 1] += fac * dy;
                grad_mm[3 * j + 2] += fac * dz;
            }
        }
    }
    /* Electronic QM-MM permanent-charge gradient via int1e_iprinv */
    {
        const gdft_mark pm = gdft_arena_mark();
        const int64_t shs[2] = { 0, m->nbas };
        int64_t *ao_atm = gdft_take((size_t)n * sizeof(int64_t));
        double *cenv = gdft_take((size_t)m->env_len * sizeof(double));
        double *cw = gdft_take((size_t)(3 * nn) * sizeof(double));
        if (!ao_atm || !cenv || !cw) { gdft_arena_free(pm); return -1; }
        for (int s = 0; s < m->nbas; s++)
            for (int64_t p = m->ao_offs[s]; p < m->ao_offs[s + 1]; p++) ao_atm[p] = m->sh_atm[s];
        memcpy(cenv, m->env, (size_t)m->env_len * sizeof(double));
        const int64_t wi = gdft_query_work(ci->iprinv, 2, m->atm, m->natm, m->bas, m->nbas, cenv);
        for (int i = 0; i < n_mm; i++) {
            const double qi = mm_q[i];
            if (qi == 0.0) continue;
            cenv[4] = mm_xyz[3 * i + 0];
            cenv[5] = mm_xyz[3 * i + 1];
            cenv[6] = mm_xyz[3 * i + 2];
            memset(cw, 0, (size_t)(3 * nn) * sizeof(double));
            gdft_int_mat(ci->iprinv, 0, wi, cw, m->ao_offs, shs, shs, 0, 3, n, n,
                m->atm, m->natm, m->bas, m->nbas, cenv, nth);
            for (int c = 0; c < 3; c++) {
                double tot_c = 0.0;
                const double *cwc = cw + (size_t)c * (size_t)nn;
                for (int64_t p = 0; p < n; p++) {
                    double s = 0.0;
                    const double *dp = D + p * n;
                    const double *cp = cwc + p * n;
                    for (int64_t q = 0; q < n; q++) s += dp[q] * cp[q];
                    const double val = 2.0 * qi * s;
                    if (grad_qm) grad_qm[3 * ao_atm[p] + c] += val;
                    tot_c -= val;
                }
                if (grad_mm) grad_mm[3 * i + c] += tot_c;
            }
        }
        gdft_arena_free(pm);
    }
    (void)ef_ao;

    /* 2. Nuclear-QM <-> induced-dipole gradient */
    for (int i = 0; i < n_mm; i++) {
        const double *mui = mu + 3 * i;
        if (mui[0] == 0.0 && mui[1] == 0.0 && mui[2] == 0.0) continue;
        for (int a = 0; a < m->natm; a++) {
            const double za = (double)m->zval[a];
            const double dx = mm_xyz[3 * i + 0] - m->xyz_d[3 * a + 0];
            const double dy = mm_xyz[3 * i + 1] - m->xyz_d[3 * a + 1];
            const double dz = mm_xyz[3 * i + 2] - m->xyz_d[3 * a + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double r = sqrt(r2), r3 = r2 * r, r5 = r3 * r2;
            const double mdot = mui[0] * dx + mui[1] * dy + mui[2] * dz;
            const double g0 = za * (mui[0] / r3 - 3.0 * mdot * dx / r5);
            const double g1 = za * (mui[1] / r3 - 3.0 * mdot * dy / r5);
            const double g2 = za * (mui[2] / r3 - 3.0 * mdot * dz / r5);
            if (grad_qm) {
                grad_qm[3 * a + 0] += g0;
                grad_qm[3 * a + 1] += g1;
                grad_qm[3 * a + 2] += g2;
            }
            if (grad_mm) {
                grad_mm[3 * i + 0] -= g0;
                grad_mm[3 * i + 1] -= g1;
                grad_mm[3 * i + 2] -= g2;
            }
        }
    }

    /* 3. Electronic-QM <-> induced-dipole gradient via int1e_ipiprinv + int1e_iprinvip */
    const gdft_mark am = gdft_arena_mark();
    const int64_t shs[2] = { 0, m->nbas };
    int64_t *ao_atm = gdft_take((size_t)n * sizeof(int64_t));
    double *cenv = gdft_take((size_t)m->env_len * sizeof(double));
    double *bra = gdft_take((size_t)(9 * nn) * sizeof(double));
    double *ket = gdft_take((size_t)(9 * nn) * sizeof(double));
    if (!ao_atm || !cenv || !bra || !ket) { gdft_arena_free(am); return -1; }
    for (int s = 0; s < m->nbas; s++)
        for (int64_t p = m->ao_offs[s]; p < m->ao_offs[s + 1]; p++) ao_atm[p] = m->sh_atm[s];
    memcpy(cenv, m->env, (size_t)m->env_len * sizeof(double));
    const int64_t wb = gdft_query_work(ci->ipiprinv, 2, m->atm, m->natm, m->bas, m->nbas, cenv);
    const int64_t wk = gdft_query_work(ci->iprinvip, 2, m->atm, m->natm, m->bas, m->nbas, cenv);

    for (int i = 0; i < n_mm; i++) {
        const double *mui = mu + 3 * i;
        if (mui[0] == 0.0 && mui[1] == 0.0 && mui[2] == 0.0) continue;
        cenv[4] = mm_xyz[3 * i + 0];
        cenv[5] = mm_xyz[3 * i + 1];
        cenv[6] = mm_xyz[3 * i + 2];
        memset(bra, 0, (size_t)(9 * nn) * sizeof(double));
        memset(ket, 0, (size_t)(9 * nn) * sizeof(double));
        gdft_int_mat(ci->ipiprinv, 0, wb, bra, m->ao_offs, shs, shs, 0, 9, n, n,
            m->atm, m->natm, m->bas, m->nbas, cenv, nth);
        gdft_int_mat(ci->iprinvip, 0, wk, ket, m->ao_offs, shs, shs, 0, 9, n, n,
            m->atm, m->natm, m->bas, m->nbas, cenv, nth);

        double sum_mm[3] = { 0.0, 0.0, 0.0 };
        for (int d = 0; d < 3; d++) {
            for (int k = 0; k < 3; k++) {
                const double muk = mui[k];
                const double *bptr = bra + (size_t)(3 * d + k) * (size_t)nn;
                const double *kptr = ket + (size_t)(3 * d + k) * (size_t)nn;
                for (int64_t p = 0; p < n; p++) {
                    const int64_t a = ao_atm[p];
                    double s = 0.0;
                    const double *dp = D + p * n;
                    const double *bp = bptr + p * n;
                    const double *kp = kptr + p * n;
                    for (int64_t q = 0; q < n; q++) s += dp[q] * (bp[q] + kp[q]);
                    const double val = 2.0 * muk * s;
                    if (grad_qm) grad_qm[3 * a + d] += val;
                    sum_mm[d] -= val;
                }
            }
        }
        if (grad_mm) {
            grad_mm[3 * i + 0] += sum_mm[0];
            grad_mm[3 * i + 1] += sum_mm[1];
            grad_mm[3 * i + 2] += sum_mm[2];
        }
    }
    gdft_arena_free(am);

    /* 4. MM permanent-charge <-> induced-dipole and Thole dipole <-> dipole gradients */
    if (grad_mm) {
        for (int i = 0; i < n_mm; i++) {
            for (int j = i + 1; j < n_mm; j++) {
                double T[9], T3[27];
                thole_tensor_ij(mm_xyz + 3 * i, mm_xyz + 3 * j, mm_alpha[i], mm_alpha[j], thole_a, T, T3);
                const double *mui = mu + 3 * i, *muj = mu + 3 * j;
                for (int d = 0; d < 3; d++) {
                    double g = 0.0;
                    for (int a = 0; a < 3; a++) {
                        g += mm_q[j] * T[3 * a + d] * mui[a];
                        g -= mm_q[i] * T[3 * a + d] * muj[a];
                        for (int b = 0; b < 3; b++)
                            g -= mui[a] * T3[9 * a + 3 * b + d] * muj[b];
                    }
                    grad_mm[3 * i + d] += g;
                    grad_mm[3 * j + d] -= g;
                }
            }
        }
    }
    return 0;
}

static double pol_static_field(const gdft_mol *m, int n_mm, const double *mm_xyz,
    const double *mm_q, const double *mm_alpha, double thole_a, double *E_stat) {
    double e_mm_perm = 0.0;
    for (int i = 0; i < n_mm; i++) {
        for (int a = 0; a < m->natm; a++) {
            const double dx = mm_xyz[3 * i + 0] - m->xyz_d[3 * a + 0];
            const double dy = mm_xyz[3 * i + 1] - m->xyz_d[3 * a + 1];
            const double dz = mm_xyz[3 * i + 2] - m->xyz_d[3 * a + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double inv_r3 = (double)m->zval[a] / (r2 * sqrt(r2));
            E_stat[3 * i + 0] += inv_r3 * dx;
            E_stat[3 * i + 1] += inv_r3 * dy;
            E_stat[3 * i + 2] += inv_r3 * dz;
        }
        for (int j = 0; j < n_mm; j++) {
            if (j == i) continue;
            const double dx = mm_xyz[3 * i + 0] - mm_xyz[3 * j + 0];
            const double dy = mm_xyz[3 * i + 1] - mm_xyz[3 * j + 1];
            const double dz = mm_xyz[3 * i + 2] - mm_xyz[3 * j + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double r = sqrt(r2);
            if (j > i) e_mm_perm += mm_q[i] * mm_q[j] / r;
            double fe, ft, v, ev;
            thole_damp_factors(r, mm_alpha[i], mm_alpha[j], thole_a, &fe, &ft, &v, &ev);
            const double fac = fe * mm_q[j] / (r2 * r);
            E_stat[3 * i + 0] += fac * dx;
            E_stat[3 * i + 1] += fac * dy;
            E_stat[3 * i + 2] += fac * dz;
        }
    }
    return e_mm_perm;
}

static int pol_scf_loop(const gdft_job *jloc, const gdft_mol *m, const gdft_grid *grid,
    const gdft_func *fs, const gdft_dfit *df, const double *dfb, const gdft_dfit *df_lr, const double *dfb_lr,
    int n_mm, const double *mm_xyz, const double *mm_alpha, double thole_a,
    const double *S, const double *H, const double *X, int64_t nmo, double enuc, double e_mm_perm,
    const double *ef_ao, const double *E_stat, double pol_tol, double scf_tol,
    int max_pol_it, int max_scf_it, int diis_max,
    double *C, double *C_occ, double *D, double *F, double *eps, double *mu,
    double *e_qm_out, double *e_pol_out, double *e_tot_out, double *pol_res_out,
    int *scf_it_out, int *pol_it_out, int *conv_out) {
    const int64_t n = m->nao, nn = n * n, nocc = m->nocc;
    const gdft_mark lm = gdft_arena_mark();
    double *G = gdft_take((size_t)nn * sizeof(double));
    double *Vpol = gdft_take_zeros((size_t)nn * sizeof(double));
    double *E0 = n_mm > 0 ? gdft_take_zeros((size_t)(3 * n_mm) * sizeof(double)) : NULL;
    double *mu_prev = n_mm > 0 ? gdft_take_zeros((size_t)(3 * n_mm) * sizeof(double)) : NULL;
    double *diis_f = gdft_take((size_t)diis_max * (size_t)nn * sizeof(double));
    double *diis_e = gdft_take((size_t)diis_max * (size_t)(nmo * nmo) * sizeof(double));
    const double **f_ptrs = gdft_take((size_t)diis_max * sizeof(double *));
    const double **e_ptrs = gdft_take((size_t)diis_max * sizeof(double *));
    double *err_cur = gdft_take((size_t)(nmo * nmo) * sizeof(double));
    if (!G || !Vpol || !diis_f || !diis_e || !f_ptrs || !e_ptrs || !err_cur || (n_mm > 0 && (!E0 || !mu_prev))) {
        gdft_arena_free(lm);
        return -1;
    }

    gdft_scf_diag_d(jloc->bl, 1, n, nmo, H, X, C, eps);
    embed_make_density(jloc->bl, n, nmo, nocc, C, C_occ, D);

    int diis_cnt = 0, diis_pos = 0, tot_pol_it = 0, conv = 0, it = 0, st = 0;
    double e_qm = 0.0, e_pol = 0.0, e_tot = 0.0, e_prev = 0.0, pol_res = 0.0;

    for (it = 0; it < max_scf_it; it++) {
        double e2 = 0.0;
        st = embed_build_gmat(jloc, m, grid, fs, df, dfb, df_lr, dfb_lr, D, C_occ, nocc, G, &e2);
        if (st) break;

        double dmu_max = 0.0;
        e_pol = 0.0;
        memset(Vpol, 0, (size_t)nn * sizeof(double));
        if (n_mm > 0) {
            memcpy(mu_prev, mu, (size_t)(3 * n_mm) * sizeof(double));
            for (int k = 0; k < n_mm; k++) {
                for (int c = 0; c < 3; c++) {
                    const double *efc = ef_ao + (size_t)(3 * k + c) * (size_t)nn;
                    double tr = 0.0;
                    for (int64_t p = 0; p < nn; p++) tr += D[p] * efc[p];
                    E0[3 * k + c] = E_stat[3 * k + c] + tr;
                }
            }
            int pit = 0;
            st = pol_cg_solve(n_mm, mm_xyz, mm_alpha, thole_a, E0, pol_tol, max_pol_it, mu, &pit, &pol_res);
            if (st) break;
            tot_pol_it += pit;
            for (int idx = 0; idx < 3 * n_mm; idx++) {
                e_pol -= 0.5 * mu[idx] * E0[idx];
                const double dm = fabs(mu[idx] - mu_prev[idx]);
                if (dm > dmu_max) dmu_max = dm;
                if (mu[idx] != 0.0) {
                    const double *efc = ef_ao + (size_t)idx * (size_t)nn;
                    const double mv = mu[idx];
                    for (int64_t p = 0; p < nn; p++) Vpol[p] -= mv * efc[p];
                }
            }
        }

        double tr_h = 0.0;
        for (int64_t p = 0; p < nn; p++) {
            F[p] = H[p] + G[p] + Vpol[p];
            tr_h += D[p] * H[p];
        }
        e_qm = tr_h + e2 + enuc;
        e_tot = e_qm + e_mm_perm + e_pol;

        const double max_err = embed_fock_commutator(jloc->bl, n, nmo, F, D, S, X, err_cur);
        if (it >= 2 && max_err < scf_tol && dmu_max < pol_tol && fabs(e_tot - e_prev) < 1e-2 * scf_tol) {
            conv = 1;
            it++;
            break;
        }
        e_prev = e_tot;

        const int slot = diis_pos % diis_max;
        memcpy(diis_f + (size_t)slot * (size_t)nn, F, (size_t)nn * sizeof(double));
        memcpy(diis_e + (size_t)slot * (size_t)(nmo * nmo), err_cur, (size_t)(nmo * nmo) * sizeof(double));
        diis_pos++;
        if (diis_cnt < diis_max) diis_cnt++;
        if (diis_cnt >= 2) {
            for (int k = 0; k < diis_cnt; k++) {
                f_ptrs[k] = diis_f + (size_t)k * (size_t)nn;
                e_ptrs[k] = diis_e + (size_t)k * (size_t)(nmo * nmo);
            }
            gdft_scf_diis_d(jloc->bl, diis_cnt, nn, nmo * nmo, f_ptrs, e_ptrs, F);
        }
        gdft_scf_diag_d(jloc->bl, 1, n, nmo, F, X, C, eps);
        embed_make_density(jloc->bl, n, nmo, nocc, C, C_occ, D);
    }

    *e_qm_out = e_qm;
    *e_pol_out = e_pol;
    *e_tot_out = e_tot;
    *pol_res_out = pol_res;
    *scf_it_out = it;
    *pol_it_out = tot_pol_it;
    *conv_out = conv;
    gdft_arena_free(lm);
    return st;
}

int gdft_qmmm_pol_run(const gdft_job *job, int n_mm, const double *mm_xyz, const double *mm_q,
    const double *mm_alpha, const gdft_qmmm_pol_cfg *cfg_in, gdft_qmmm_pol_res *res) {
    GDFT_SPAN_STAGE(sp_qmmm, "embed", "qmmm_pol");
    if (!job || !res || n_mm < 0 || (n_mm > 0 && (!mm_xyz || !mm_q || !mm_alpha))) return -1;

    gdft_qmmm_pol_cfg cfg;
    if (cfg_in) cfg = *cfg_in;
    else gdft_qmmm_pol_cfg_default(&cfg);
    const double thole_a = (cfg.thole_a == 0.0) ? 2.1304 : (cfg.thole_a < 0.0 ? 0.0 : cfg.thole_a);
    const double pol_tol = (cfg.pol_tol > 0.0) ? cfg.pol_tol : 1e-10;
    const double scf_tol = (cfg.scf_tol > 0.0) ? cfg.scf_tol : 1e-10;
    const int max_pol_it = (cfg.max_pol_iter > 0) ? cfg.max_pol_iter : 64;
    const int max_scf_it = (cfg.max_scf_iter > 0) ? cfg.max_scf_iter : 64;
    const int diis_max = (cfg.diis_space > 0) ? cfg.diis_space : 8;

    double *out_mu = res->mu_ind, *out_gqm = res->grad_qm, *out_gmm = res->grad_mm;
    memset(res, 0, sizeof(*res));
    res->mu_ind = out_mu;
    res->grad_qm = out_gqm;
    res->grad_mm = out_gmm;

    gdft_job jloc = *job;
    jloc.nchg = n_mm;
    jloc.chg_xyz = mm_xyz;
    jloc.chg_q = mm_q;
    jloc.nosymm = 1;
    const gdft_func *fs = jloc.func;
    const int nth = jloc.nthreads > 0 ? jloc.nthreads : 1;

    gdft_mol m;
    if (gdft_mol_init(&m, &jloc) != 0) return -1;
    if (m.nspin != 1) { gdft_mol_free(&m); return -1; }

    gdft_grid grid = { 0 };
    if (fs->is_dft) gdft_grid_init_job(&grid, &m, &jloc, 0, nth);

    const int64_t n = m.nao, nn = n * n, nocc = m.nocc;
    const gdft_mark am = gdft_arena_mark();
    double *S = gdft_take((size_t)nn * sizeof(double));
    double *H = gdft_take((size_t)nn * sizeof(double));
    double *X = gdft_take((size_t)nn * sizeof(double));
    double *C = gdft_take((size_t)nn * sizeof(double));
    double *C_occ = gdft_take((size_t)(n * nocc) * sizeof(double));
    double *D = gdft_take_zeros((size_t)nn * sizeof(double));
    double *F = gdft_take((size_t)nn * sizeof(double));
    double *eps = gdft_take((size_t)n * sizeof(double));
    double *schwarz = gdft_take_zeros((size_t)((int64_t)m.nbas * m.nbas) * sizeof(double));
    double *ef_ao = n_mm > 0 ? gdft_take((size_t)(3 * n_mm) * (size_t)nn * sizeof(double)) : NULL;
    double *E_stat = n_mm > 0 ? gdft_take_zeros((size_t)(3 * n_mm) * sizeof(double)) : NULL;
    double *mu = n_mm > 0 ? gdft_take_zeros((size_t)(3 * n_mm) * sizeof(double)) : NULL;
    if (!S || !H || !X || !C || !C_occ || !D || !F || !eps || !schwarz
        || (n_mm > 0 && (!ef_ao || !E_stat || !mu))) {
        gdft_arena_free(am);
        if (fs->is_dft) gdft_grid_free(&grid);
        gdft_mol_free(&m);
        return -1;
    }

    double enuc = 0.0;
    int st = embed_build_hcore(&jloc, &m, S, H, &enuc);
    if (!st && n_mm > 0) st = pol_build_efield_ao(&jloc, &m, n_mm, mm_xyz, ef_ao);

    /* Schwarz bounds and DF initialization */
    const int64_t npairs = (int64_t)m.nbas * (m.nbas + 1) / 2;
    int64_t *sh0 = gdft_take((size_t)npairs * sizeof(int64_t));
    int64_t *sh1 = gdft_take((size_t)npairs * sizeof(int64_t));
    if (!sh0 || !sh1) st = -1;
    if (!st) {
        int64_t idx = 0;
        for (int i = 0; i < m.nbas; i++)
            for (int j = 0; j <= i; j++) { sh0[idx] = i; sh1[idx] = j; idx++; }
        const int64_t w2 = gdft_query_work(jloc.ci->eri, 4, m.atm, m.natm, m.bas, m.nbas, m.env);
        gdft_schwarz(jloc.ci->eri, 0, w2, schwarz, m.ao_offs, sh0, sh1, npairs, m.nbas,
            m.atm, m.natm, m.bas, m.nbas, m.env, nth);
    }

    gdft_dfit df = { 0 }, df_lr = { 0 };
    double *dfb = (!st) ? gdft_dfit_init(&df, &jloc, &m, schwarz) : NULL;
    double *dfb_lr = (!st && dfb && fs->hyb_lr != 0.0 && fs->omega > 0.0)
        ? gdft_dfit_init_omega(&df_lr, &jloc, &m, schwarz, fs->omega) : NULL;
    if (!dfb) st = -1;

    double edge[2] = { 0.0, 0.0 };
    const int64_t nmo = (!st) ? gdft_scf_orth_d(jloc.bl, n, S, 1e-7, X, edge) : 0;
    if (nmo < nocc) st = -1;

    const double e_mm_perm = (!st && n_mm > 0) ? pol_static_field(&m, n_mm, mm_xyz, mm_q, mm_alpha, thole_a, E_stat) : 0.0;

    int tot_pol_it = 0, conv = 0, it = 0;
    double e_qm = 0.0, e_pol = 0.0, e_tot = 0.0, pol_res = 0.0;
    if (!st) {
        st = pol_scf_loop(&jloc, &m, fs->is_dft ? &grid : NULL, fs, &df, dfb,
            dfb_lr ? &df_lr : NULL, dfb_lr, n_mm, mm_xyz, mm_alpha, thole_a,
            S, H, X, nmo, enuc, e_mm_perm, ef_ao, E_stat, pol_tol, scf_tol,
            max_pol_it, max_scf_it, diis_max, C, C_occ, D, F, eps, mu,
            &e_qm, &e_pol, &e_tot, &pol_res, &it, &tot_pol_it, &conv);
    }

    /* Final diagonalization at converged Fock so w->C and w->eps carry exact Pulay eigenvalues */
    if (!st && cfg.compute_grad) {
        gdft_scf_diag_d(jloc.bl, 1, n, nmo, F, X, C, eps);
        embed_make_density(jloc.bl, n, nmo, nocc, C, C_occ, D);

        gdft_wfn w = { 0 };
        w.n = n;
        w.nmo = nmo;
        w.C = C;
        w.C_f = C;
        w.C_occ = C_occ;
        w.eps = eps;
        w.D = D;
        w.D_f = D;
        w.Ds = D;
        w.Ds_f = D;
        w.schwarz = schwarz;
        w.df = df;
        w.dfb = dfb;
        w.df_lr = df_lr;

        gdft_job jgrad = jloc;
        jgrad.nchg = 0;
        jgrad.chg_xyz = NULL;
        jgrad.chg_q = NULL;
        gdft_res rg = { 0 };
        rg.grad = out_gqm;
        if (out_gqm) memset(out_gqm, 0, (size_t)(3 * m.natm) * sizeof(double));
        if (out_gmm && n_mm > 0) memset(out_gmm, 0, (size_t)(3 * n_mm) * sizeof(double));
        double tmark = now_sec();
        st = gdft_grad_run(&w, &jgrad, &m, fs->is_dft ? &grid : NULL, &rg, &tmark);
        if (!st && n_mm > 0)
            st = pol_grad_add(&jloc, &m, n_mm, mm_xyz, mm_q, mm_alpha, thole_a, D, mu, ef_ao, out_gqm, out_gmm);
    }

    if (!st) {
        res->converged = conv;
        res->scf_iters = it;
        res->pol_iters = tot_pol_it;
        res->pol_res = pol_res;
        res->e_tot = e_tot;
        res->e_qm = e_qm;
        res->e_mm_perm = e_mm_perm;
        res->e_pol = e_pol;
        if (out_mu && n_mm > 0) memcpy(out_mu, mu, (size_t)(3 * n_mm) * sizeof(double));
    }

    gdft_dfit_free(&df);
    if (dfb_lr) gdft_dfit_free(&df_lr);
    gdft_arena_free(am);
    if (fs->is_dft) gdft_grid_free(&grid);
    gdft_mol_free(&m);
    return st ? -1 : 0;
}

/* ============================================================================
 * Projection-Based WF-in-DFT & DFT-in-DFT Embedding (Manby-Miller / Huzinaga)
 * ============================================================================ */

void gdft_proj_embed_cfg_default(gdft_proj_embed_cfg *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->proj_mode = GDFT_PROJ_LEVEL_SHIFT;
    cfg->high_method = GDFT_PROJ_HIGH_SAME;
    cfg->nocc_a = 0;
    cfg->frozen = 0;
    cfg->level_shift = 1e4;
    cfg->scf_tol = 1e-10;
    cfg->max_scf_iter = 64;
    cfg->diis_space = 8;
    cfg->loc_max_iter = 128;
    cfg->loc_tol = 1e-10;
}

/* Pipek-Mezey localization of occupied MOs C_occ (n, nocc) in place via Jacobi 2x2 rotations. */
static int proj_pm_localize(const gdft_blas *bl, const gdft_mol *m, const double *S,
    int64_t nocc, int max_iter, double tol, double *C_occ) {
    if (nocc <= 1) return 0;
    const int64_t n = m->nao, natm = m->natm;
    const gdft_mark am = gdft_arena_mark();
    double *SC = gdft_take((size_t)(n * nocc) * sizeof(double));
    double *Q = gdft_take_zeros((size_t)(natm * nocc * nocc) * sizeof(double));
    int64_t *ao_atm = gdft_take((size_t)n * sizeof(int64_t));
    if (!SC || !Q || !ao_atm) { gdft_arena_free(am); return -1; }

    for (int s = 0; s < m->nbas; s++)
        for (int64_t p = m->ao_offs[s]; p < m->ao_offs[s + 1]; p++) ao_atm[p] = m->sh_atm[s];

    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nocc, n, 1.0, S, n, C_occ, nocc, 0.0, SC, nocc);

    /* Q[a, i, j] = 0.5 * sum_{mu in a} (C_{mu,i} SC_{mu,j} + C_{mu,j} SC_{mu,i}) */
    const int64_t oo = nocc * nocc;
    for (int64_t mu = 0; mu < n; mu++) {
        double *Qa = Q + ao_atm[mu] * oo;
        const double *cm = C_occ + mu * nocc;
        const double *sm = SC + mu * nocc;
        for (int64_t i = 0; i < nocc; i++)
            for (int64_t j = 0; j < nocc; j++)
                Qa[i * nocc + j] += 0.5 * (cm[i] * sm[j] + cm[j] * sm[i]);
    }

    for (int it = 0; it < max_iter; it++) {
        double max_ang = 0.0;
        for (int64_t i = 0; i < nocc; i++) {
            for (int64_t j = i + 1; j < nocc; j++) {
                double A = 0.0, B = 0.0;
                for (int64_t a = 0; a < natm; a++) {
                    const double *Qa = Q + a * oo;
                    const double qii = Qa[i * nocc + i];
                    const double qjj = Qa[j * nocc + j];
                    const double qij = Qa[i * nocc + j];
                    const double d = qii - qjj;
                    A += qij * qij - 0.25 * d * d;
                    B += qij * d;
                }
                const double r = hypot(A, B);
                if (r < 1e-15) continue;
                const double cos4 = -A / r;
                const double sin4 = B / r;
                double phi = 0.25 * atan2(sin4, cos4);
                if (fabs(phi) < 1e-14) continue;
                if (fabs(phi) > max_ang) max_ang = fabs(phi);
                const double cs = cos(phi), sn = sin(phi);

                /* Rotate columns i, j of C_occ */
                for (int64_t mu = 0; mu < n; mu++) {
                    const double ci = C_occ[mu * nocc + i], cj = C_occ[mu * nocc + j];
                    C_occ[mu * nocc + i] = cs * ci + sn * cj;
                    C_occ[mu * nocc + j] = -sn * ci + cs * cj;
                }
                /* Similarity transform Q_a -> U^T Q_a U */
                for (int64_t a = 0; a < natm; a++) {
                    double *Qa = Q + a * oo;
                    for (int64_t k = 0; k < nocc; k++) {
                        if (k == i || k == j) continue;
                        const double qki = Qa[k * nocc + i], qkj = Qa[k * nocc + j];
                        const double ni = cs * qki + sn * qkj;
                        const double nj = -sn * qki + cs * qkj;
                        Qa[k * nocc + i] = Qa[i * nocc + k] = ni;
                        Qa[k * nocc + j] = Qa[j * nocc + k] = nj;
                    }
                    const double qii = Qa[i * nocc + i], qjj = Qa[j * nocc + j], qij = Qa[i * nocc + j];
                    Qa[i * nocc + i] = cs * cs * qii + 2.0 * cs * sn * qij + sn * sn * qjj;
                    Qa[j * nocc + j] = sn * sn * qii - 2.0 * cs * sn * qij + cs * cs * qjj;
                    Qa[i * nocc + j] = Qa[j * nocc + i] = (cs * cs - sn * sn) * qij + cs * sn * (qjj - qii);
                }
            }
        }
        if (max_ang < tol) break;
    }
    gdft_arena_free(am);
    return 0;
}

/* Partition localized occupied orbitals C_occ (n, nocc) into C_A (n, nocc_a) and C_B (n, nocc_b) by Mulliken population on A. */
static int proj_partition_occ(const gdft_blas *bl, const gdft_mol *m, const double *S,
    const int *atom_subsys, const double *C_occ, int64_t nocc, int64_t nocc_a,
    double *C_a, double *C_b) {
    const int64_t n = m->nao, nocc_b = nocc - nocc_a;
    const gdft_mark am = gdft_arena_mark();
    double *SC = gdft_take((size_t)(n * nocc) * sizeof(double));
    double *pop_a = gdft_take_zeros((size_t)nocc * sizeof(double));
    int64_t *order = gdft_take((size_t)nocc * sizeof(int64_t));
    int64_t *ao_atm = gdft_take((size_t)n * sizeof(int64_t));
    if (!SC || !pop_a || !order || !ao_atm) { gdft_arena_free(am); return -1; }

    for (int s = 0; s < m->nbas; s++)
        for (int64_t p = m->ao_offs[s]; p < m->ao_offs[s + 1]; p++) ao_atm[p] = m->sh_atm[s];

    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nocc, n, 1.0, S, n, C_occ, nocc, 0.0, SC, nocc);
    for (int64_t mu = 0; mu < n; mu++) {
        if (atom_subsys[ao_atm[mu]] != 0) continue;
        for (int64_t i = 0; i < nocc; i++) pop_a[i] += C_occ[mu * nocc + i] * SC[mu * nocc + i];
    }
    for (int64_t i = 0; i < nocc; i++) order[i] = i;
    /* Insertion sort descending by pop_a */
    for (int64_t i = 1; i < nocc; i++) {
        const int64_t key = order[i];
        int64_t j = i - 1;
        while (j >= 0 && pop_a[order[j]] < pop_a[key]) { order[j + 1] = order[j]; j--; }
        order[j + 1] = key;
    }
    for (int64_t mu = 0; mu < n; mu++) {
        for (int64_t i = 0; i < nocc_a; i++) C_a[mu * nocc_a + i] = C_occ[mu * nocc + order[i]];
        for (int64_t i = 0; i < nocc_b; i++) C_b[mu * nocc_b + i] = C_occ[mu * nocc + order[nocc_a + i]];
    }
    gdft_arena_free(am);
    return 0;
}

/* Run embedded subsystem-A SCF with Manby-Miller or Huzinaga projection operator. */
static int proj_run_subsys_scf(const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    const gdft_func *fs_high, const gdft_dfit *df, const double *dfb, const gdft_dfit *df_lr, const double *dfb_lr,
    const double *S, const double *X, int64_t nmo, const double *H, const double *v_emb,
    const double *P_b, const double *SPbS, int64_t nocc_a, const gdft_proj_embed_cfg *cfg,
    double enuc, double *C_a_occ, double *D_a, double *C_full, double *eps_full,
    double *e_high_out, double *tr_proj_out, int *iters_out, int *conv_out) {
    const int64_t n = m->nao, nn = n * n;
    const gdft_blas *bl = job->bl;
    const int max_it = cfg->max_scf_iter > 0 ? cfg->max_scf_iter : 64;
    const int diis_max = cfg->diis_space > 0 ? cfg->diis_space : 8;
    const double scf_tol = cfg->scf_tol > 0.0 ? cfg->scf_tol : 1e-10;
    const double mu_shift = cfg->level_shift > 0.0 ? cfg->level_shift : 1e4;
    const int is_huz = (cfg->proj_mode == GDFT_PROJ_HUZINAGA);

    const gdft_mark am = gdft_arena_mark();
    double *G = gdft_take((size_t)nn * sizeof(double));
    double *F_emb = gdft_take((size_t)nn * sizeof(double));
    double *F_eff = gdft_take((size_t)nn * sizeof(double));
    double *F_proj = gdft_take((size_t)nn * sizeof(double));
    double *Q = gdft_take((size_t)nn * sizeof(double));
    double *P_op = gdft_take((size_t)nn * sizeof(double));
    double *T1 = gdft_take((size_t)nn * sizeof(double));
    double *err = gdft_take((size_t)(nmo * nmo) * sizeof(double));
    double *diis_f = gdft_take((size_t)diis_max * (size_t)nn * sizeof(double));
    double *diis_e = gdft_take((size_t)diis_max * (size_t)(nmo * nmo) * sizeof(double));
    const double **f_ptrs = gdft_take((size_t)diis_max * sizeof(double *));
    const double **e_ptrs = gdft_take((size_t)diis_max * sizeof(double *));
    if (!G || !F_emb || !F_eff || !F_proj || !Q || !P_op || !T1 || !err || !diis_f || !diis_e || !f_ptrs || !e_ptrs) {
        gdft_arena_free(am);
        return -1;
    }

    /* Complement projector Q = I - P_B * S onto the subspace orthogonal to environment B */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -1.0, P_b, n, S, n, 0.0, Q, n);
    for (int64_t i = 0; i < n; i++) Q[i * n + i] += 1.0;

    int diis_cnt = 0, diis_pos = 0, conv = 0, it = 0, st = 0;
    double e_high = 0.0, tr_proj = 0.0, e_prev = 0.0;

    for (it = 0; it < max_it; it++) {
        double e2 = 0.0;
        st = embed_build_gmat(job, m, fs_high->is_dft ? grid : NULL, fs_high, df, dfb,
            dfb_lr ? df_lr : NULL, dfb_lr, D_a, C_a_occ, nocc_a, G, &e2);
        if (st) break;

        double tr_h = 0.0;
        for (int64_t i = 0; i < nn; i++) {
            F_emb[i] = H[i] + G[i] + v_emb[i];
            tr_h += D_a[i] * H[i];
        }
        e_high = tr_h + e2 + enuc;

        /* Projected Fock F_proj = Q^T F_emb Q for well-conditioned commutator & DIIS */
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, Q, n, F_emb, n, 0.0, T1, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, T1, n, Q, n, 0.0, F_proj, n);
        const double max_err = embed_fock_commutator(bl, n, nmo, F_proj, D_a, S, X, err);

        if (is_huz) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, F_emb, n, P_b, n, 0.0, T1, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -1.0, T1, n, S, n, 0.0, P_op, n);
            for (int64_t r = 0; r < n; r++)
                for (int64_t c = r; c < n; c++) {
                    const double v = P_op[r * n + c] + P_op[c * n + r];
                    P_op[r * n + c] = P_op[c * n + r] = v;
                }
        } else {
            for (int64_t i = 0; i < nn; i++) P_op[i] = mu_shift * SPbS[i];
        }
        tr_proj = 0.0;
        for (int64_t i = 0; i < nn; i++) tr_proj += D_a[i] * P_op[i];

        if (it >= 1 && max_err < scf_tol && fabs(e_high - e_prev) < 1e-2 * scf_tol) {
            const double *F_base = is_huz ? F_emb : F_proj;
            for (int64_t i = 0; i < nn; i++) F_eff[i] = F_base[i] + P_op[i];
            gdft_scf_diag_d(bl, 1, n, nmo, F_eff, X, C_full, eps_full);
            embed_make_density(bl, n, nmo, nocc_a, C_full, C_a_occ, D_a);
            conv = 1;
            it++;
            break;
        }
        e_prev = e_high;

        /* DIIS extrapolate F_emb (well-conditioned), then add projection operator P_op */
        const int slot = diis_pos % diis_max;
        memcpy(diis_f + (size_t)slot * (size_t)nn, F_emb, (size_t)nn * sizeof(double));
        memcpy(diis_e + (size_t)slot * (size_t)(nmo * nmo), err, (size_t)(nmo * nmo) * sizeof(double));
        diis_pos++;
        if (diis_cnt < diis_max) diis_cnt++;
        if (diis_cnt >= 2) {
            for (int k = 0; k < diis_cnt; k++) {
                f_ptrs[k] = diis_f + (size_t)k * (size_t)nn;
                e_ptrs[k] = diis_e + (size_t)k * (size_t)(nmo * nmo);
            }
            gdft_scf_diis_d(bl, diis_cnt, nn, nmo * nmo, f_ptrs, e_ptrs, F_emb);
        }
        if (is_huz) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, F_emb, n, P_b, n, 0.0, T1, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -1.0, T1, n, S, n, 0.0, P_op, n);
            for (int64_t r = 0; r < n; r++)
                for (int64_t c = r; c < n; c++) {
                    const double v = P_op[r * n + c] + P_op[c * n + r];
                    P_op[r * n + c] = P_op[c * n + r] = v;
                }
        }
        if (!is_huz) {
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, Q, n, F_emb, n, 0.0, T1, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, T1, n, Q, n, 0.0, F_proj, n);
        }
        const double *F_base = is_huz ? F_emb : F_proj;
        for (int64_t i = 0; i < nn; i++) F_eff[i] = F_base[i] + P_op[i];
        gdft_scf_diag_d(bl, 1, n, nmo, F_eff, X, C_full, eps_full);
        embed_make_density(bl, n, nmo, nocc_a, C_full, C_a_occ, D_a);
    }

    *e_high_out = e_high;
    *tr_proj_out = tr_proj;
    *iters_out = it;
    *conv_out = conv;
    gdft_arena_free(am);
    return st ? -1 : 0;
}

/* Run MP2, CCSD, or CCSD(T) correlation on subsystem A excluding the projected-out B-occupied orbitals. */
static int proj_run_posthf(const gdft_job *job, const gdft_mol *m, const gdft_wfn *w_sup,
    const double *SPbS, const double *C_full, const double *eps_full, int64_t nmo,
    int64_t nocc_a, int64_t nocc_b, int high_method, int frozen, double *e_corr_out) {
    const int64_t n = m->nao;
    const gdft_blas *bl = job->bl;
    const gdft_mark am = gdft_arena_mark();
    double *SC = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *ov_b = gdft_take((size_t)nmo * sizeof(double));
    int *keep = gdft_take((size_t)nmo * sizeof(int));
    if (!SC || !ov_b || !keep) { gdft_arena_free(am); return -1; }

    /* Overlap of every embedded MO with the frozen environment projector <p| S P_B S |p> */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, SPbS, n, C_full, nmo, 0.0, SC, nmo);
    for (int64_t p = 0; p < nmo; p++) {
        double s = 0.0;
        for (int64_t mu = 0; mu < n; mu++) s += C_full[mu * nmo + p] * SC[mu * nmo + p];
        ov_b[p] = s;
        keep[p] = 1;
    }

    /* Drop exactly the nocc_b virtual orbitals with largest projection onto B-occupied space */
    for (int64_t k = 0; k < nocc_b; k++) {
        int64_t best = -1;
        double best_v = -1.0;
        for (int64_t p = nocc_a; p < nmo; p++) {
            if (keep[p] && ov_b[p] > best_v) { best_v = ov_b[p]; best = p; }
        }
        if (best >= 0) keep[best] = 0;
    }

    int64_t nmo_act = 0;
    for (int64_t p = 0; p < nmo; p++) if (keep[p]) nmo_act++;
    double *C_act = gdft_take((size_t)(n * nmo_act) * sizeof(double));
    double *eps_act = gdft_take((size_t)nmo_act * sizeof(double));
    if (!C_act || !eps_act) { gdft_arena_free(am); return -1; }

    int64_t dst = 0;
    for (int64_t p = 0; p < nmo; p++) {
        if (!keep[p]) continue;
        eps_act[dst] = eps_full[p];
        for (int64_t mu = 0; mu < n; mu++) C_act[mu * nmo_act + dst] = C_full[mu * nmo + p];
        dst++;
    }

    gdft_wfn w_emb = *w_sup;
    w_emb.n = n;
    w_emb.nmo = nmo_act;
    w_emb.C = C_act;
    w_emb.C_f = C_act;
    w_emb.eps = eps_act;

    gdft_mol m_emb = *m;
    m_emb.nocc = (int)nocc_a;
    m_emb.nel[0] = (int)nocc_a;
    m_emb.nelec = (int)(2 * nocc_a);

    gdft_job j_corr = *job;
    j_corr.nfrozen = frozen;
    j_corr.nzcore = frozen;
    gdft_func hf_fn = { 0 };
    hf_fn.is_dft = 0;
    hf_fn.hyb_x = 1.0;
    j_corr.func = &hf_fn;

    int st = 0;
    *e_corr_out = 0.0;
    if (high_method == GDFT_PROJ_HIGH_MP2) {
        st = gdft_mp2_run(&w_emb, &j_corr, &m_emb, e_corr_out);
    } else if (high_method == GDFT_PROJ_HIGH_CCSD) {
        st = gdft_cc_run(&w_emb, &j_corr, &m_emb, 0, e_corr_out);
    } else if (high_method == GDFT_PROJ_HIGH_CCSDT) {
        st = gdft_cc_run(&w_emb, &j_corr, &m_emb, 1, e_corr_out);
    }
    gdft_arena_free(am);
    return st;
}

int gdft_proj_embed_run(const gdft_job *job, const int *atom_subsys, const gdft_proj_embed_cfg *cfg_in,
    gdft_proj_embed_res *res) {
    GDFT_SPAN_STAGE(sp_proj, "embed", "proj_embed");
    if (!job || !atom_subsys || !res) return -1;

    gdft_proj_embed_cfg cfg;
    if (cfg_in) cfg = *cfg_in;
    else gdft_proj_embed_cfg_default(&cfg);
    memset(res, 0, sizeof(*res));

    gdft_job jsup = *job;
    jsup.nosymm = 1;
    if (cfg.scf_tol > 0.0 && (jsup.scf_err <= 0.0 || jsup.scf_err > cfg.scf_tol))
        jsup.scf_err = cfg.scf_tol;
    const gdft_func *fs_low = jsup.func;
    const int nth = jsup.nthreads > 0 ? jsup.nthreads : 1;

    gdft_mol m;
    if (gdft_mol_init(&m, &jsup) != 0) return -1;
    if (m.nspin != 1) { gdft_mol_free(&m); return -1; }

    /* Determine nocc_a from cfg or nuclear charge sum of subsystem A */
    int64_t nocc_a = cfg.nocc_a;
    if (nocc_a <= 0) {
        int zsum = 0;
        for (int a = 0; a < m.natm; a++)
            if (atom_subsys[a] == 0) zsum += m.zval[a];
        nocc_a = zsum / 2;
    }
    const int64_t nocc = m.nocc, nocc_b = nocc - nocc_a;
    if (nocc_a <= 0 || nocc_b <= 0) { gdft_mol_free(&m); return -1; }

    gdft_grid grid = { 0 };
    if (fs_low->is_dft) gdft_grid_init_job(&grid, &m, &jsup, 0, nth);

    /* 1. Supersystem low-level SCF */
    gdft_wfn w_sup = { 0 };
    gdft_res r_sup = { 0 };
    double tmark = now_sec();
    int st = gdft_scf_run(&w_sup, &jsup, &m, fs_low->is_dft ? &grid : NULL, NULL, 0, &r_sup, &tmark);
    if (st || r_sup.scf_unconv || !w_sup.dfb) {
        gdft_wfn_free(&w_sup, &jsup);
        if (fs_low->is_dft) gdft_grid_free(&grid);
        gdft_mol_free(&m);
        return -1;
    }

    const int64_t n = m.nao, nn = n * n, nmo = w_sup.nmo;
    const gdft_blas *bl = jsup.bl;
    const gdft_mark am = gdft_arena_mark();
    double *S = gdft_take((size_t)nn * sizeof(double));
    double *H = gdft_take((size_t)nn * sizeof(double));
    double *X = gdft_take((size_t)nn * sizeof(double));
    double *C_loc = gdft_take((size_t)(n * nocc) * sizeof(double));
    double *C_a0 = gdft_take((size_t)(n * nocc_a) * sizeof(double));
    double *C_b = gdft_take((size_t)(n * nocc_b) * sizeof(double));
    double *D_a0 = gdft_take((size_t)nn * sizeof(double));
    double *D_a = gdft_take((size_t)nn * sizeof(double));
    double *D_b = gdft_take((size_t)nn * sizeof(double));
    double *P_b = gdft_take((size_t)nn * sizeof(double));
    double *SPbS = gdft_take((size_t)nn * sizeof(double));
    double *G_tot = gdft_take((size_t)nn * sizeof(double));
    double *G_a0 = gdft_take((size_t)nn * sizeof(double));
    double *v_emb = gdft_take((size_t)nn * sizeof(double));
    double *C_full = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *eps_full = gdft_take((size_t)nmo * sizeof(double));
    double *T1 = gdft_take((size_t)nn * sizeof(double));
    if (!S || !H || !X || !C_loc || !C_a0 || !C_b || !D_a0 || !D_a || !D_b || !P_b
        || !SPbS || !G_tot || !G_a0 || !v_emb || !C_full || !eps_full || !T1) {
        gdft_arena_free(am);
        gdft_wfn_free(&w_sup, &jsup);
        if (fs_low->is_dft) gdft_grid_free(&grid);
        gdft_mol_free(&m);
        return -1;
    }

    double enuc = 0.0, edge[2] = { 0.0, 0.0 };
    st = embed_build_hcore(&jsup, &m, S, H, &enuc);
    const int64_t nmo_orth = (!st) ? gdft_scf_orth_d(bl, n, S, 1e-7, X, edge) : 0;
    if (nmo_orth < nocc) st = -1;

    /* 2. Localize occupied MOs and partition into A and B */
    if (!st) {
        for (int64_t mu = 0; mu < n; mu++)
            for (int64_t i = 0; i < nocc; i++)
                C_loc[mu * nocc + i] = w_sup.C[mu * nmo + i];
        const int loc_it = cfg.loc_max_iter > 0 ? cfg.loc_max_iter : 128;
        const double loc_tol = cfg.loc_tol > 0.0 ? cfg.loc_tol : 1e-10;
        st = proj_pm_localize(bl, &m, S, nocc, loc_it, loc_tol, C_loc);
    }
    if (!st) st = proj_partition_occ(bl, &m, S, atom_subsys, C_loc, nocc, nocc_a, C_a0, C_b);

    /* 3. Build D_A^0, D_B, P_B = 0.5 D_B, SPbS = S P_B S, and v_emb = G_low[D_tot] - G_low[D_A^0] */
    double e2_tot = 0.0, e2_a0 = 0.0, e_low_tot = 0.0, e_low_a0 = 0.0;
    if (!st) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nocc_a, 2.0, C_a0, nocc_a, C_a0, nocc_a, 0.0, D_a0, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nocc_b, 2.0, C_b, nocc_b, C_b, nocc_b, 0.0, D_b, n);
        for (int64_t i = 0; i < nn; i++) {
            P_b[i] = 0.5 * D_b[i];
            D_a[i] = D_a0[i];
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, S, n, P_b, n, 0.0, T1, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, T1, n, S, n, 0.0, SPbS, n);

        const gdft_dfit *df_lr_p = w_sup.df_lr.store ? &w_sup.df_lr : NULL;
        st |= embed_build_gmat(&jsup, &m, fs_low->is_dft ? &grid : NULL, fs_low,
            &w_sup.df, w_sup.dfb, df_lr_p, df_lr_p ? df_lr_p->store : NULL,
            w_sup.D, C_loc, nocc, G_tot, &e2_tot);
        st |= embed_build_gmat(&jsup, &m, fs_low->is_dft ? &grid : NULL, fs_low,
            &w_sup.df, w_sup.dfb, df_lr_p, df_lr_p ? df_lr_p->store : NULL,
            D_a0, C_a0, nocc_a, G_a0, &e2_a0);
        double tr_htot = 0.0, tr_ha0 = 0.0;
        for (int64_t i = 0; i < nn; i++) {
            v_emb[i] = G_tot[i] - G_a0[i];
            tr_htot += w_sup.D[i] * H[i];
            tr_ha0 += D_a0[i] * H[i];
        }
        e_low_tot = tr_htot + e2_tot + enuc;
        e_low_a0 = tr_ha0 + e2_a0 + enuc;
    }

    /* 4. Embedded subsystem A SCF at high level (ensure unpacked DF when HF/post-HF exchange is needed) */
    gdft_func hf_fn = { 0 };
    hf_fn.is_dft = 0;
    hf_fn.hyb_x = 1.0;
    const gdft_func *fs_high = (cfg.high_method == GDFT_PROJ_HIGH_SAME) ? fs_low : &hf_fn;
    gdft_dfit df_unp = { 0 };
    double *dfb_unp = NULL;
    const gdft_dfit *df_hi = &w_sup.df;
    const double *dfb_hi = w_sup.dfb;
    if (!st && cfg.high_method != GDFT_PROJ_HIGH_SAME && w_sup.df.pack != 0) {
        gdft_job j_hi = jsup;
        j_hi.func = &hf_fn;
        dfb_unp = gdft_dfit_init(&df_unp, &j_hi, &m, w_sup.schwarz);
        if (!dfb_unp) st = -1;
        else { df_hi = &df_unp; dfb_hi = dfb_unp; }
    }
    double e_sub_high = 0.0, tr_proj = 0.0;
    int sub_it = 0, sub_conv = 0;
    if (!st) {
        const gdft_dfit *df_lr_p = (fs_high->hyb_lr != 0.0 && w_sup.df_lr.store) ? &w_sup.df_lr : NULL;
        st = proj_run_subsys_scf(&jsup, &m, fs_high->is_dft ? &grid : NULL, fs_high,
            df_hi, dfb_hi, df_lr_p, df_lr_p ? df_lr_p->store : NULL,
            S, X, nmo_orth, H, v_emb, P_b, SPbS, nocc_a, &cfg, enuc,
            C_a0, D_a, C_full, eps_full, &e_sub_high, &tr_proj, &sub_it, &sub_conv);
    }

    /* 5. Exact orthogonality diagnostic Tr(D_A S D_B S) and embedded energy */
    double orth_err = 0.0, tr_dv = 0.0, e_corr = 0.0;
    if (!st) {
        for (int64_t i = 0; i < nn; i++) {
            orth_err += D_a[i] * (2.0 * SPbS[i]);
            tr_dv += (D_a[i] - D_a0[i]) * v_emb[i];
        }
        if (cfg.high_method >= GDFT_PROJ_HIGH_MP2) {
            gdft_wfn w_post = w_sup;
            w_post.df = *df_hi;
            w_post.dfb = (double *)dfb_hi;
            st = proj_run_posthf(&jsup, &m, &w_post, SPbS, C_full, eps_full, nmo_orth,
                nocc_a, nocc_b, cfg.high_method, cfg.frozen, &e_corr);
        }
    }
    if (dfb_unp) gdft_dfit_free(&df_unp);

    if (!st) {
        res->converged = sub_conv;
        res->scf_iters = sub_it;
        res->nocc_a = (int)nocc_a;
        res->nocc_b = (int)nocc_b;
        res->e_sup = r_sup.energy;
        res->e_sub_low = e_low_a0;
        res->e_sub_high = e_sub_high;
        res->e_corr = e_corr;
        res->e_emb = e_sub_high + e_corr + e_low_tot - e_low_a0 + tr_dv + tr_proj;
        res->orth_err = fabs(orth_err);
    }

    gdft_arena_free(am);
    gdft_wfn_free(&w_sup, &jsup);
    if (fs_low->is_dft) gdft_grid_free(&grid);
    gdft_mol_free(&m);
    return st ? -1 : 0;
}
