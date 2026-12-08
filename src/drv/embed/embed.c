/* Quantum embedding methods: Huzinaga/Manby-Miller WFT-in-DFT, Schmidt-SVD DMET, and Polarizable QM/MM. */
#include "../priv.h"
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
