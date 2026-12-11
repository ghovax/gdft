/* Native C11 real-space topology analysis: QTAIM (Bader), ELF, and NCI. */
#include "gdft/gdft_topo.h"
#include "../drv/priv.h"
#include "gdft/gdft_arena.h"
#include "gdft/gdft_blas.h"
#include "gdft/gdft_common.h"
#include "gdft/gdft_linalg.h"
#include "gdft/gdft_trc.h"
#include "gdft/gdft_xc.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <stdatomic.h>

#define _TOPO_CF_R 2.8712340001881911
#define _TOPO_CF_U 4.5577998723455971
#define _TOPO_RDG_DENOM 6.1873354525602719

void gdft_topo_cfg_init(gdft_topo_cfg *cfg) {
    if (!cfg)
        return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->cp_grad_tol = GDFT_TOPO_CP_GRAD_TOL;
    cfg->cp_max_iter = GDFT_TOPO_CP_MAX_ITER;
    cfg->cp_step_max = GDFT_TOPO_CP_STEP_MAX;
    cfg->cp_dedup_bohr = GDFT_TOPO_CP_DEDUP_BOHR;
    cfg->ascent_step = GDFT_TOPO_ASCENT_STEP;
    cfg->ascent_step_min = GDFT_TOPO_ASCENT_STEP_MIN;
    cfg->ascent_max_steps = GDFT_TOPO_ASCENT_MAX_STEPS;
    cfg->elf_rho_cut = GDFT_TOPO_ELF_RHO_CUT;
    cfg->nci_rho_cut = GDFT_TOPO_NCI_RHO_CUT;
    cfg->seed_bond_max = GDFT_TOPO_SEED_BOND_MAX;
    cfg->basin_capture_bohr = GDFT_TOPO_BASIN_CAPTURE_BOHR;
    cfg->grid_lvl = GDFT_TOPO_GRID_LVL;
    cfg->batch_size = GDFT_TOPO_BATCH_SIZE;
    cfg->rank_tol = GDFT_TOPO_RANK_TOL;
    cfg->vac_rho_cut = GDFT_TOPO_VAC_RHO_CUT;
    cfg->wt_rho_skip = GDFT_TOPO_WT_RHO_SKIP;
    cfg->jacobi_max_iter = GDFT_TOPO_JACOBI_MAX_ITER;
    cfg->max_nbr_quad = GDFT_TOPO_MAX_NBR_QUAD;
    cfg->bond_disp_bohr = GDFT_TOPO_BOND_DISP_BOHR;
    cfg->exp_cut = GDFT_TOPO_EXP_CUT;
    cfg->cp_rho_cut = GDFT_TOPO_CP_RHO_CUT;
    cfg->hess_eig_flr = GDFT_TOPO_HESS_EIG_FLR;
}

static gdft_topo_cfg resolve_cfg(const gdft_topo_cfg *cfg) {
    gdft_topo_cfg def;
    gdft_topo_cfg_init(&def);
    if (!cfg)
        return def;
    gdft_topo_cfg out = *cfg;
    if (out.cp_grad_tol <= 0.0) out.cp_grad_tol = def.cp_grad_tol;
    if (out.cp_max_iter <= 0) out.cp_max_iter = def.cp_max_iter;
    if (out.cp_step_max <= 0.0) out.cp_step_max = def.cp_step_max;
    if (out.cp_dedup_bohr <= 0.0) out.cp_dedup_bohr = def.cp_dedup_bohr;
    if (out.ascent_step <= 0.0) out.ascent_step = def.ascent_step;
    if (out.ascent_step_min <= 0.0) out.ascent_step_min = def.ascent_step_min;
    if (out.ascent_max_steps <= 0) out.ascent_max_steps = def.ascent_max_steps;
    if (out.elf_rho_cut <= 0.0) out.elf_rho_cut = def.elf_rho_cut;
    if (out.nci_rho_cut <= 0.0) out.nci_rho_cut = def.nci_rho_cut;
    if (out.seed_bond_max <= 0.0) out.seed_bond_max = def.seed_bond_max;
    if (out.basin_capture_bohr <= 0.0) out.basin_capture_bohr = def.basin_capture_bohr;
    if (out.batch_size <= 0) out.batch_size = def.batch_size;
    if (out.rank_tol <= 0.0) out.rank_tol = def.rank_tol;
    if (out.vac_rho_cut <= 0.0) out.vac_rho_cut = def.vac_rho_cut;
    if (out.wt_rho_skip <= 0.0) out.wt_rho_skip = def.wt_rho_skip;
    if (out.jacobi_max_iter <= 0) out.jacobi_max_iter = def.jacobi_max_iter;
    if (out.max_nbr_quad <= 0) out.max_nbr_quad = def.max_nbr_quad;
    if (out.bond_disp_bohr <= 0.0) out.bond_disp_bohr = def.bond_disp_bohr;
    if (out.exp_cut <= 0.0) out.exp_cut = def.exp_cut;
    if (out.cp_rho_cut <= 0.0) out.cp_rho_cut = def.cp_rho_cut;
    if (out.hess_eig_flr <= 0.0) out.hess_eig_flr = def.hess_eig_flr;
    return out;
}

/* Cyclic Jacobi eigensolver for a 3x3 symmetric matrix stored as (xx, xy, xz, yy, yz, zz).
 * Eigenvalues are returned ascending (eig[0] <= eig[1] <= eig[2]); vec columns hold eigenvectors. */
static void sym3_eigh(const double h[6], int jacobi_max, double eig[3], double vec[9]) {
    double a[3][3] = {
        { h[0], h[1], h[2] },
        { h[1], h[3], h[4] },
        { h[2], h[4], h[5] }
    };
    double v[3][3] = {
        { 1.0, 0.0, 0.0 },
        { 0.0, 1.0, 0.0 },
        { 0.0, 0.0, 1.0 }
    };
    static const int pairs[3][2] = { { 0, 1 }, { 0, 2 }, { 1, 2 } };
    for (int sweep = 0; sweep < jacobi_max; sweep++) {
        double off = fabs(a[0][1]) + fabs(a[0][2]) + fabs(a[1][2]);
        double diag = fabs(a[0][0]) + fabs(a[1][1]) + fabs(a[2][2]);
        if (off <= 1e-15 * (diag + 1e-30))
            break;
        for (int k = 0; k < 3; k++) {
            int p = pairs[k][0], q = pairs[k][1];
            double apq = a[p][q];
            if (fabs(apq) <= 1e-16 * (fabs(a[p][p]) + fabs(a[q][q]) + 1e-30))
                continue;
            double tau = (a[q][q] - a[p][p]) / (2.0 * apq);
            double t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
            double c = 1.0 / sqrt(1.0 + t * t);
            double s = t * c;
            double app = a[p][p], aqq = a[q][q];
            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = a[q][p] = 0.0;
            int r = 3 - p - q;
            double arp = a[r][p], arq = a[r][q];
            a[r][p] = a[p][r] = c * arp - s * arq;
            a[r][q] = a[q][r] = s * arp + c * arq;
            for (int i = 0; i < 3; i++) {
                double vip = v[i][p], viq = v[i][q];
                v[i][p] = c * vip - s * viq;
                v[i][q] = s * vip + c * viq;
            }
        }
    }
    int ord[3] = { 0, 1, 2 };
    double d[3] = { a[0][0], a[1][1], a[2][2] };
    if (d[ord[0]] > d[ord[1]]) {
        int tmp = ord[0];
        ord[0] = ord[1];
        ord[1] = tmp;
    }
    if (d[ord[1]] > d[ord[2]]) {
        int tmp = ord[1];
        ord[1] = ord[2];
        ord[2] = tmp;
    }
    if (d[ord[0]] > d[ord[1]]) {
        int tmp = ord[0];
        ord[0] = ord[1];
        ord[1] = tmp;
    }
    for (int j = 0; j < 3; j++) {
        eig[j] = d[ord[j]];
        if (vec) {
            for (int i = 0; i < 3; i++)
                vec[i * 3 + j] = v[i][ord[j]];
        }
    }
}

/* Build symmetrized total AO density matrix (or single spin channel when spin_idx >= 0). */
static void sym_dm(int nspin, int spin_idx, int64_t nao, const double *dm, double *out) {
    const int64_t n2 = nao * nao;
    if (spin_idx >= 0) {
        const double *src = dm + (int64_t)spin_idx * n2;
        for (int64_t i = 0; i < nao; i++) {
            for (int64_t j = 0; j < nao; j++)
                out[i * nao + j] = 0.5 * (src[i * nao + j] + src[j * nao + i]);
        }
    } else if (nspin == 1) {
        for (int64_t i = 0; i < nao; i++) {
            for (int64_t j = 0; j < nao; j++)
                out[i * nao + j] = 0.5 * (dm[i * nao + j] + dm[j * nao + i]);
        }
    } else {
        const double *da = dm;
        const double *db = dm + n2;
        for (int64_t i = 0; i < nao; i++) {
            for (int64_t j = 0; j < nao; j++) {
                double s = da[i * nao + j] + db[i * nao + j] + da[j * nao + i] + db[j * nao + i];
                out[i * nao + j] = 0.5 * s;
            }
        }
    }
}

static int64_t comp_count(int order) {
    return (int64_t)(order + 1) * (order + 2) * (order + 3) / 6;
}

static void topo_sh_radii2(const gdft_xcbas *bas, double *rad2) {
    const double ecut = bas->exp_cut > 0.0 ? bas->exp_cut : 36.0;
    for (int64_t s = 0; s < bas->nshell; s++) {
        const double me = bas->min_exp ? bas->min_exp[s] : 0.0;
        rad2[s] = (me > 1e-12) ? (ecut / me) : 1e30;
    }
}

static int64_t topo_screen_shells(const gdft_xcbas *bas, const double *rad2, const double *pts_3xn,
    int64_t np, int64_t *sh_act, int64_t *nao_act_out) {
    double xmin = pts_3xn[0], xmax = xmin;
    double ymin = pts_3xn[np], ymax = ymin;
    double zmin = pts_3xn[2 * np], zmax = zmin;
    for (int64_t p = 1; p < np; p++) {
        const double x = pts_3xn[p], y = pts_3xn[np + p], z = pts_3xn[2 * np + p];
        if (x < xmin) xmin = x;
        if (x > xmax) xmax = x;
        if (y < ymin) ymin = y;
        if (y > ymax) ymax = y;
        if (z < zmin) zmin = z;
        if (z > zmax) zmax = z;
    }
    int64_t nsh = 0, nao_act = 0;
    for (int64_t s = 0; s < bas->nshell; s++) {
        const double cx = bas->ctrs[3 * s], cy = bas->ctrs[3 * s + 1], cz = bas->ctrs[3 * s + 2];
        const double dx = (cx < xmin) ? (xmin - cx) : ((cx > xmax) ? (cx - xmax) : 0.0);
        const double dy = (cy < ymin) ? (ymin - cy) : ((cy > ymax) ? (cy - ymax) : 0.0);
        const double dz = (cz < zmin) ? (zmin - cz) : ((cz > zmax) ? (cz - zmax) : 0.0);
        if (dx * dx + dy * dy + dz * dz <= rad2[s]) {
            sh_act[nsh++] = s;
            nao_act += bas->nfn[s];
        }
    }
    *nao_act_out = nao_act;
    return nsh;
}

/* Evaluate density quantities on a batch of np <= batch_size points given as (3, np)
 * using active-AO spatial shell screening. Scratch slots 0 (phi), 1 (w), 2 (dm_sub) are thread-local. */
static int eval_batch(const gdft_xcbas *bas, const gdft_blas *blas, const double *rad2,
    const double *dm_sym, const double *pts_3xn, int64_t np, int order, int need_w1,
    int64_t *sh_act, int64_t *ao_act,
    double *rho, double *grad_3xn, double *hess_6xn, double *tau) {
    int64_t nao_act = 0;
    const int64_t nsh_act = topo_screen_shells(bas, rad2, pts_3xn, np, sh_act, &nao_act);
    if (nsh_act == 0 || nao_act == 0) {
        if (rho)
            memset(rho, 0, (size_t)np * sizeof(double));
        if (grad_3xn && order >= 1)
            memset(grad_3xn, 0, (size_t)(3 * np) * sizeof(double));
        if (tau && order >= 1 && need_w1)
            memset(tau, 0, (size_t)np * sizeof(double));
        if (hess_6xn && order >= 2 && need_w1)
            memset(hess_6xn, 0, (size_t)(6 * np) * sizeof(double));
        return 0;
    }
    const int64_t nao = bas->nao;
    const int64_t ncomp = comp_count(order);
    double *phi = scr(0, ncomp * nao_act * np);
    double *w = scr(1, (need_w1 ? 4 : 1) * nao_act * np);
    if (!phi || !w)
        return -1;
    if (gdft_xc_bas_eval(bas, pts_3xn, np, np, order, sh_act, nsh_act, nao_act, 1, phi) != 0)
        return -1;

    const double *dm_use = dm_sym;
    if (nsh_act < bas->nshell) {
        int64_t off = 0;
        for (int64_t k = 0; k < nsh_act; k++) {
            const int64_t s = sh_act[k];
            const int64_t a0 = bas->fn0[s];
            const int64_t nf = bas->nfn[s];
            for (int64_t f = 0; f < nf; f++)
                ao_act[off++] = a0 + f;
        }
        double *dm_sub = scr(2, nao_act * nao_act);
        if (!dm_sub)
            return -1;
        for (int64_t i = 0; i < nao_act; i++) {
            const double *src = dm_sym + ao_act[i] * nao;
            double *dst = dm_sub + i * nao_act;
            for (int64_t j = 0; j < nao_act; j++)
                dst[j] = src[ao_act[j]];
        }
        dm_use = dm_sub;
    }

    const int64_t stride = nao_act * np;
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao_act, np, nao_act, 1.0, dm_use, nao_act, phi, np, 0.0, w, np);
    if (need_w1 && order >= 1) {
        for (int c = 1; c <= 3; c++) {
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao_act, np, nao_act, 1.0, dm_use, nao_act,
                phi + c * stride, np, 0.0, w + c * stride, np);
        }
    }
    if (rho) {
        memset(rho, 0, (size_t)np * sizeof(double));
        for (int64_t i = 0; i < nao_act; i++) {
            const double *p0 = phi + i * np;
            const double *w0 = w + i * np;
            for (int64_t p = 0; p < np; p++)
                rho[p] += p0[p] * w0[p];
        }
    }
    if (grad_3xn && order >= 1) {
        memset(grad_3xn, 0, (size_t)(3 * np) * sizeof(double));
        for (int c = 0; c < 3; c++) {
            double *gout = grad_3xn + c * np;
            const double *pc_base = phi + (c + 1) * stride;
            for (int64_t i = 0; i < nao_act; i++) {
                const double *pc = pc_base + i * np;
                const double *w0 = w + i * np;
                for (int64_t p = 0; p < np; p++)
                    gout[p] += 2.0 * pc[p] * w0[p];
            }
        }
    }
    if (tau && order >= 1 && need_w1) {
        memset(tau, 0, (size_t)np * sizeof(double));
        for (int c = 1; c <= 3; c++) {
            const double *pc_base = phi + c * stride;
            const double *wc_base = w + c * stride;
            for (int64_t i = 0; i < nao_act; i++) {
                const double *pc = pc_base + i * np;
                const double *wc = wc_base + i * np;
                for (int64_t p = 0; p < np; p++)
                    tau[p] += 0.5 * pc[p] * wc[p];
            }
        }
    }
    if (hess_6xn && order >= 2 && need_w1) {
        /* Second-derivative components in phi are 4:xx, 5:xy, 6:xz, 7:yy, 8:yz, 9:zz. */
        static const int h_a[6] = { 1, 1, 1, 2, 2, 3 };
        static const int h_b[6] = { 1, 2, 3, 2, 3, 3 };
        memset(hess_6xn, 0, (size_t)(6 * np) * sizeof(double));
        for (int k = 0; k < 6; k++) {
            double *hout = hess_6xn + k * np;
            const double *p2_base = phi + (4 + k) * stride;
            const double *pa_base = phi + h_a[k] * stride;
            const double *wb_base = w + h_b[k] * stride;
            for (int64_t i = 0; i < nao_act; i++) {
                const double *p2 = p2_base + i * np;
                const double *w0 = w + i * np;
                const double *pa = pa_base + i * np;
                const double *wb = wb_base + i * np;
                for (int64_t p = 0; p < np; p++)
                    hout[p] += 2.0 * (p2[p] * w0[p] + pa[p] * wb[p]);
            }
        }
    }
    return 0;
}

static int topo_nthreads(const gdft_job *job) {
    if (job && job->nthreads > 0)
        return job->nthreads;
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

static int nearest_atom(const gdft_mol *m, const double r[3], double *dist_out) {
    int best = 0;
    double best_d2 = 1e300;
    for (int a = 0; a < m->natm; a++) {
        double dx = r[0] - m->xyz_d[3 * a];
        double dy = r[1] - m->xyz_d[3 * a + 1];
        double dz = r[2] - m->xyz_d[3 * a + 2];
        double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best_d2) {
            best_d2 = d2;
            best = a;
        }
    }
    if (dist_out)
        *dist_out = sqrt(best_d2);
    return best;
}

int gdft_topo_eval(const gdft_job *job, const gdft_topo_cfg *cfg, int nspin, const double *dm,
    int64_t npt, const double *pts, double *rho, double *grad, double *hess, double *lap,
    double *tau, double *g_kin, double *v_pot, double *h_tot) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("npt", npt);
    (void)cfg;
    if (!job || !job->bl || !dm || !pts || (nspin != 1 && nspin != 2) || npt < 0)
        return -1;
    if (npt == 0)
        return 0;

    const gdft_topo_cfg rcfg = resolve_cfg(cfg);
    gdft_mol m;
    if (gdft_mol_init(&m, job) != 0)
        return -1;
    m.xc_basis.exp_cut = rcfg.exp_cut;

    const int need_h = (hess || lap || v_pot || h_tot) ? 1 : 0;
    const int need_t = (tau || g_kin || v_pot || h_tot) ? 1 : 0;
    const int need_g = (grad != NULL) ? 1 : 0;
    const int order = need_h ? 2 : ((need_g || need_t) ? 1 : 0);
    const int need_w1 = (need_h || need_t) ? 1 : 0;

    const gdft_mark mark = gdft_arena_mark();
    const int64_t nao = m.xc_basis.nao;
    double *dm_tot = gdft_take((size_t)(nao * nao) * sizeof(double));
    sym_dm(nspin, -1, nao, dm, dm_tot);
    const int64_t nsh = m.xc_basis.nshell;
    double *rad2 = gdft_take((size_t)nsh * sizeof(double));
    const int nthr = topo_nthreads(job);
    const int64_t bs = rcfg.batch_size;
    const int64_t nblk = (npt + bs - 1) / bs;
    const size_t thr_stride = (size_t)(14 * bs);
    double *thr_buf = gdft_take((size_t)nthr * thr_stride * sizeof(double));
    int64_t *thr_sh = gdft_take((size_t)nthr * (size_t)nsh * sizeof(int64_t));
    int64_t *thr_ao = gdft_take((size_t)nthr * (size_t)nao * sizeof(int64_t));
    if (!rad2 || !thr_buf || !thr_sh || !thr_ao) {
        gdft_arena_free(mark);
        gdft_mol_free(&m);
        return -1;
    }
    topo_sh_radii2(&m.xc_basis, rad2);

    const gdft_blas *blas = job->bl;
    const int prev_bt = blas->get_threads ? blas->get_threads() : 1;
    if (blas->set_threads)
        blas->set_threads(1);
    _Atomic int err = 0;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nthr)
#endif
    for (int64_t blk = 0; blk < nblk; blk++) {
        const int tid = THREAD_ID();
        double *tb = thr_buf + (size_t)tid * thr_stride;
        double *pts_3xn = tb;
        double *b_rho = pts_3xn + 3 * bs;
        double *b_grad = b_rho + bs;
        double *b_hess = b_grad + 3 * bs;
        double *b_tau = b_hess + 6 * bs;
        const int64_t p0 = blk * bs;
        const int64_t np = (p0 + bs <= npt) ? bs : (npt - p0);
        for (int64_t p = 0; p < np; p++) {
            pts_3xn[p] = pts[3 * (p0 + p)];
            pts_3xn[np + p] = pts[3 * (p0 + p) + 1];
            pts_3xn[2 * np + p] = pts[3 * (p0 + p) + 2];
        }
        if (eval_batch(&m.xc_basis, blas, rad2, dm_tot, pts_3xn, np, order, need_w1,
                thr_sh + (size_t)tid * (size_t)nsh, thr_ao + (size_t)tid * (size_t)nao,
                rho ? b_rho : NULL, need_g ? b_grad : NULL, need_h ? b_hess : NULL,
                need_t ? b_tau : NULL) != 0) {
            atomic_store_explicit(&err, 1, memory_order_relaxed);
            continue;
        }
        if (rho)
            memcpy(rho + p0, b_rho, (size_t)np * sizeof(double));
        if (grad) {
            for (int64_t p = 0; p < np; p++) {
                grad[3 * (p0 + p)] = b_grad[p];
                grad[3 * (p0 + p) + 1] = b_grad[np + p];
                grad[3 * (p0 + p) + 2] = b_grad[2 * np + p];
            }
        }
        if (hess) {
            for (int64_t p = 0; p < np; p++) {
                double *dst = hess + 9 * (p0 + p);
                double xx = b_hess[p], xy = b_hess[np + p], xz = b_hess[2 * np + p];
                double yy = b_hess[3 * np + p], yz = b_hess[4 * np + p], zz = b_hess[5 * np + p];
                dst[0] = xx;
                dst[1] = xy;
                dst[2] = xz;
                dst[3] = xy;
                dst[4] = yy;
                dst[5] = yz;
                dst[6] = xz;
                dst[7] = yz;
                dst[8] = zz;
            }
        }
        if (lap || v_pot || h_tot) {
            for (int64_t p = 0; p < np; p++) {
                double lp = b_hess[p] + b_hess[3 * np + p] + b_hess[5 * np + p];
                if (lap)
                    lap[p0 + p] = lp;
                if (v_pot)
                    v_pot[p0 + p] = 0.25 * lp - 2.0 * b_tau[p];
                if (h_tot)
                    h_tot[p0 + p] = 0.25 * lp - b_tau[p];
            }
        }
        if (tau)
            memcpy(tau + p0, b_tau, (size_t)np * sizeof(double));
        if (g_kin)
            memcpy(g_kin + p0, b_tau, (size_t)np * sizeof(double));
    }

    if (blas->set_threads)
        blas->set_threads(prev_bt);
    gdft_arena_free(mark);
    gdft_mol_free(&m);
    return err ? -1 : 0;
}

int gdft_topo_elf(const gdft_job *job, const gdft_topo_cfg *cfg_in, int nspin, const double *dm,
    int64_t npt, const double *pts, double *elf) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("npt", npt);
    if (!job || !job->bl || !dm || !pts || !elf || (nspin != 1 && nspin != 2) || npt < 0)
        return -1;
    if (npt == 0)
        return 0;

    const gdft_topo_cfg cfg = resolve_cfg(cfg_in);
    gdft_mol m;
    if (gdft_mol_init(&m, job) != 0)
        return -1;
    m.xc_basis.exp_cut = cfg.exp_cut;

    const gdft_mark mark = gdft_arena_mark();
    const int64_t nao = m.xc_basis.nao;
    const int64_t n2 = nao * nao;
    double *dm_s = gdft_take((size_t)(nspin * n2) * sizeof(double));
    if (nspin == 1) {
        sym_dm(1, 0, nao, dm, dm_s);
    } else {
        sym_dm(2, 0, nao, dm, dm_s);
        sym_dm(2, 1, nao, dm, dm_s + n2);
    }
    const int64_t nsh = m.xc_basis.nshell;
    double *rad2 = gdft_take((size_t)nsh * sizeof(double));
    const int nthr = topo_nthreads(job);
    const int64_t bs = cfg.batch_size;
    const int64_t nblk = (npt + bs - 1) / bs;
    const size_t thr_stride = (size_t)((nspin == 1 ? 8 : 13) * bs);
    double *thr_buf = gdft_take((size_t)nthr * thr_stride * sizeof(double));
    int64_t *thr_sh = gdft_take((size_t)nthr * (size_t)nsh * sizeof(int64_t));
    int64_t *thr_ao = gdft_take((size_t)nthr * (size_t)nao * sizeof(int64_t));
    if (!rad2 || !thr_buf || !thr_sh || !thr_ao) {
        gdft_arena_free(mark);
        gdft_mol_free(&m);
        return -1;
    }
    topo_sh_radii2(&m.xc_basis, rad2);

    const gdft_blas *blas = job->bl;
    const int prev_bt = blas->get_threads ? blas->get_threads() : 1;
    if (blas->set_threads)
        blas->set_threads(1);
    _Atomic int err = 0;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nthr)
#endif
    for (int64_t blk = 0; blk < nblk; blk++) {
        const int tid = THREAD_ID();
        double *tb = thr_buf + (size_t)tid * thr_stride;
        double *pts_3xn = tb;
        const int64_t p0 = blk * bs;
        const int64_t np = (p0 + bs <= npt) ? bs : (npt - p0);
        for (int64_t p = 0; p < np; p++) {
            pts_3xn[p] = pts[3 * (p0 + p)];
            pts_3xn[np + p] = pts[3 * (p0 + p) + 1];
            pts_3xn[2 * np + p] = pts[3 * (p0 + p) + 2];
        }
        if (nspin == 1) {
            double *b_rho = pts_3xn + 3 * bs;
            double *b_grad = b_rho + bs;
            double *b_tau = b_grad + 3 * bs;
            if (eval_batch(&m.xc_basis, blas, rad2, dm_s, pts_3xn, np, 1, 1,
                    thr_sh + (size_t)tid * (size_t)nsh, thr_ao + (size_t)tid * (size_t)nao,
                    b_rho, b_grad, NULL, b_tau) != 0) {
                atomic_store_explicit(&err, 1, memory_order_relaxed);
                continue;
            }
            for (int64_t p = 0; p < np; p++) {
                double r = b_rho[p];
                if (r < cfg.elf_rho_cut) {
                    elf[p0 + p] = 0.0;
                    continue;
                }
                double gx = b_grad[p], gy = b_grad[np + p], gz = b_grad[2 * np + p];
                double g2 = gx * gx + gy * gy + gz * gz;
                double d_pauli = b_tau[p] - 0.125 * g2 / r;
                if (d_pauli < 0.0)
                    d_pauli = 0.0;
                double d0 = _TOPO_CF_R * pow(r, 5.0 / 3.0);
                double chi = d_pauli / d0;
                elf[p0 + p] = 1.0 / (1.0 + chi * chi);
            }
        } else {
            double *ra = pts_3xn + 3 * bs;
            double *ga = ra + bs;
            double *ta = ga + 3 * bs;
            double *rb = ta + bs;
            double *gb = rb + bs;
            double *tb_spin = gb + 3 * bs;
            int64_t *sh_t = thr_sh + (size_t)tid * (size_t)nsh;
            int64_t *ao_t = thr_ao + (size_t)tid * (size_t)nao;
            if (eval_batch(&m.xc_basis, blas, rad2, dm_s, pts_3xn, np, 1, 1, sh_t, ao_t, ra, ga, NULL, ta) != 0 ||
                eval_batch(&m.xc_basis, blas, rad2, dm_s + n2, pts_3xn, np, 1, 1, sh_t, ao_t, rb, gb, NULL, tb_spin) != 0) {
                atomic_store_explicit(&err, 1, memory_order_relaxed);
                continue;
            }
            for (int64_t p = 0; p < np; p++) {
                double r_tot = ra[p] + rb[p];
                if (r_tot < cfg.elf_rho_cut) {
                    elf[p0 + p] = 0.0;
                    continue;
                }
                double d_sum = 0.0, d0_sum = 0.0;
                if (ra[p] >= cfg.elf_rho_cut) {
                    double g2 = ga[p] * ga[p] + ga[np + p] * ga[np + p] + ga[2 * np + p] * ga[2 * np + p];
                    double dp = ta[p] - 0.125 * g2 / ra[p];
                    if (dp > 0.0)
                        d_sum += dp;
                    d0_sum += _TOPO_CF_U * pow(ra[p], 5.0 / 3.0);
                }
                if (rb[p] >= cfg.elf_rho_cut) {
                    double g2 = gb[p] * gb[p] + gb[np + p] * gb[np + p] + gb[2 * np + p] * gb[2 * np + p];
                    double dp = tb_spin[p] - 0.125 * g2 / rb[p];
                    if (dp > 0.0)
                        d_sum += dp;
                    d0_sum += _TOPO_CF_U * pow(rb[p], 5.0 / 3.0);
                }
                if (d0_sum <= 0.0) {
                    elf[p0 + p] = 0.0;
                } else {
                    double chi = d_sum / d0_sum;
                    elf[p0 + p] = 1.0 / (1.0 + chi * chi);
                }
            }
        }
    }

    if (blas->set_threads)
        blas->set_threads(prev_bt);
    gdft_arena_free(mark);
    gdft_mol_free(&m);
    return err ? -1 : 0;
}

int gdft_topo_nci(const gdft_job *job, const gdft_topo_cfg *cfg_in, int nspin, const double *dm,
    int64_t npt, const double *pts, double *rdg, double *sign_l2_rho) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("npt", npt);
    if (!job || !job->bl || !dm || !pts || (nspin != 1 && nspin != 2) || npt < 0)
        return -1;
    if (npt == 0 || (!rdg && !sign_l2_rho))
        return 0;

    const gdft_topo_cfg cfg = resolve_cfg(cfg_in);
    gdft_mol m;
    if (gdft_mol_init(&m, job) != 0)
        return -1;
    m.xc_basis.exp_cut = cfg.exp_cut;

    const gdft_mark mark = gdft_arena_mark();
    const int64_t nao = m.xc_basis.nao;
    double *dm_tot = gdft_take((size_t)(nao * nao) * sizeof(double));
    sym_dm(nspin, -1, nao, dm, dm_tot);
    const int64_t nsh = m.xc_basis.nshell;
    double *rad2 = gdft_take((size_t)nsh * sizeof(double));
    const int nthr = topo_nthreads(job);
    const int64_t bs = cfg.batch_size;
    const int64_t nblk = (npt + bs - 1) / bs;
    const size_t thr_stride = (size_t)(13 * bs);
    double *thr_buf = gdft_take((size_t)nthr * thr_stride * sizeof(double));
    int64_t *thr_sh = gdft_take((size_t)nthr * (size_t)nsh * sizeof(int64_t));
    int64_t *thr_ao = gdft_take((size_t)nthr * (size_t)nao * sizeof(int64_t));
    if (!rad2 || !thr_buf || !thr_sh || !thr_ao) {
        gdft_arena_free(mark);
        gdft_mol_free(&m);
        return -1;
    }
    topo_sh_radii2(&m.xc_basis, rad2);

    const gdft_blas *blas = job->bl;
    const int prev_bt = blas->get_threads ? blas->get_threads() : 1;
    if (blas->set_threads)
        blas->set_threads(1);
    const int need_h = (sign_l2_rho != NULL) ? 1 : 0;
    const int order = need_h ? 2 : 1;
    _Atomic int err = 0;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nthr)
#endif
    for (int64_t blk = 0; blk < nblk; blk++) {
        const int tid = THREAD_ID();
        double *tb = thr_buf + (size_t)tid * thr_stride;
        double *pts_3xn = tb;
        double *b_rho = pts_3xn + 3 * bs;
        double *b_grad = b_rho + bs;
        double *b_hess = b_grad + 3 * bs;
        const int64_t p0 = blk * bs;
        const int64_t np = (p0 + bs <= npt) ? bs : (npt - p0);
        for (int64_t p = 0; p < np; p++) {
            pts_3xn[p] = pts[3 * (p0 + p)];
            pts_3xn[np + p] = pts[3 * (p0 + p) + 1];
            pts_3xn[2 * np + p] = pts[3 * (p0 + p) + 2];
        }
        if (eval_batch(&m.xc_basis, blas, rad2, dm_tot, pts_3xn, np, order, need_h,
                thr_sh + (size_t)tid * (size_t)nsh, thr_ao + (size_t)tid * (size_t)nao,
                b_rho, rdg ? b_grad : NULL, need_h ? b_hess : NULL, NULL) != 0) {
            atomic_store_explicit(&err, 1, memory_order_relaxed);
            continue;
        }
        for (int64_t p = 0; p < np; p++) {
            double r = b_rho[p];
            if (r < cfg.nci_rho_cut) {
                if (rdg)
                    rdg[p0 + p] = 0.0;
                if (sign_l2_rho)
                    sign_l2_rho[p0 + p] = 0.0;
                continue;
            }
            if (rdg) {
                double gx = b_grad[p], gy = b_grad[np + p], gz = b_grad[2 * np + p];
                double gnorm = sqrt(gx * gx + gy * gy + gz * gz);
                rdg[p0 + p] = gnorm / (_TOPO_RDG_DENOM * pow(r, 4.0 / 3.0));
            }
            if (sign_l2_rho) {
                double h6[6] = {
                    b_hess[p], b_hess[np + p], b_hess[2 * np + p],
                    b_hess[3 * np + p], b_hess[4 * np + p], b_hess[5 * np + p]
                };
                double eig[3];
                sym3_eigh(h6, cfg.jacobi_max_iter, eig, NULL);
                double sgn = (eig[1] > 0.0) ? 1.0 : ((eig[1] < 0.0) ? -1.0 : 0.0);
                sign_l2_rho[p0 + p] = sgn * r;
            }
        }
    }

    if (blas->set_threads)
        blas->set_threads(prev_bt);
    gdft_arena_free(mark);
    gdft_mol_free(&m);
    return err ? -1 : 0;
}

/* Evaluate density, gradient, Hessian, and tau at a single 3D point. */
static int eval_single(const gdft_xcbas *bas, const gdft_blas *blas, const double *rad2,
    const double *dm_tot, int64_t *sh_act, int64_t *ao_act, const double r[3], int order, int need_w1,
    double *rho, double g[3], double h6[6], double *tau) {
    double pt[3] = { r[0], r[1], r[2] };
    return eval_batch(bas, blas, rad2, dm_tot, pt, 1, order, need_w1, sh_act, ao_act, rho, g, h6, tau);
}

/* Compute unit gradient vector at a single point; returns 0 if gradient norm is negligible. */
static int unit_grad_single(const gdft_xcbas *bas, const gdft_blas *blas, const double *rad2,
    const double *dm_tot, int64_t *sh_act, int64_t *ao_act, const double r[3], double u[3]) {
    double g[3];
    if (eval_single(bas, blas, rad2, dm_tot, sh_act, ao_act, r, 1, 0, NULL, g, NULL, NULL) != 0)
        return 0;
    double nrm = sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
    if (nrm <= 1e-18)
        return 0;
    double inv = 1.0 / nrm;
    u[0] = g[0] * inv;
    u[1] = g[1] * inv;
    u[2] = g[2] * inv;
    return 1;
}

/* Trace a single RK4 steepest-ascent trajectory to its nuclear attractor. */
static int trace_ascent_single(const gdft_mol *m, const gdft_blas *blas, const double *rad2,
    const double *dm_tot, int64_t *sh_act, int64_t *ao_act, const gdft_topo_cfg *cfg,
    const double *cap_r, const double r0[3]) {
    double r[3] = { r0[0], r0[1], r0[2] };
    for (int step = 0; step < cfg->ascent_max_steps; step++) {
        double dmin = 0.0;
        int na = nearest_atom(m, r, &dmin);
        if (dmin <= cap_r[na])
            return na;
        double h = cfg->ascent_step;
        if (h > 0.5 * dmin)
            h = 0.5 * dmin;
        if (h < cfg->ascent_step_min)
            h = cfg->ascent_step_min;
        double k1[3], k2[3], k3[3], k4[3], tmp[3];
        if (!unit_grad_single(&m->xc_basis, blas, rad2, dm_tot, sh_act, ao_act, r, k1))
            return na;
        for (int c = 0; c < 3; c++)
            tmp[c] = r[c] + 0.5 * h * k1[c];
        if (!unit_grad_single(&m->xc_basis, blas, rad2, dm_tot, sh_act, ao_act, tmp, k2))
            return nearest_atom(m, tmp, NULL);
        for (int c = 0; c < 3; c++)
            tmp[c] = r[c] + 0.5 * h * k2[c];
        if (!unit_grad_single(&m->xc_basis, blas, rad2, dm_tot, sh_act, ao_act, tmp, k3))
            return nearest_atom(m, tmp, NULL);
        for (int c = 0; c < 3; c++)
            tmp[c] = r[c] + h * k3[c];
        if (!unit_grad_single(&m->xc_basis, blas, rad2, dm_tot, sh_act, ao_act, tmp, k4))
            return nearest_atom(m, tmp, NULL);
        for (int c = 0; c < 3; c++)
            r[c] += (h / 6.0) * (k1[c] + 2.0 * k2[c] + 2.0 * k3[c] + k4[c]);
    }
    return nearest_atom(m, r, NULL);
}

static void compute_capture_radii(const gdft_mol *m, double base_r, double *cap_r) {
    for (int a = 0; a < m->natm; a++) {
        double min_d = 1e300;
        for (int b = 0; b < m->natm; b++) {
            if (a == b)
                continue;
            double dx = m->xyz_d[3 * a] - m->xyz_d[3 * b];
            double dy = m->xyz_d[3 * a + 1] - m->xyz_d[3 * b + 1];
            double dz = m->xyz_d[3 * a + 2] - m->xyz_d[3 * b + 2];
            double d = sqrt(dx * dx + dy * dy + dz * dz);
            if (d < min_d)
                min_d = d;
        }
        double lim = (m->natm > 1) ? 0.35 * min_d : base_r;
        cap_r[a] = (base_r < lim) ? base_r : lim;
    }
}

/* Run trust-region Newton-Raphson search from one seed; returns 1 if converged to a valid CP. */
static int newton_cp(const gdft_xcbas *bas, const gdft_blas *blas, const double *rad2,
    const double *dm_tot, int64_t *sh_act, int64_t *ao_act, const gdft_topo_cfg *cfg,
    const double seed[3], double out_r[3]) {
    double r[3] = { seed[0], seed[1], seed[2] };
    for (int it = 0; it < cfg->cp_max_iter; it++) {
        double rho = 0.0, g[3], h6[6];
        if (eval_single(bas, blas, rad2, dm_tot, sh_act, ao_act, r, 2, 1, &rho, g, h6, NULL) != 0)
            return 0;
        double gnorm = sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
        double gtol = cfg->cp_grad_tol * (rho > 1.0 ? rho : 1.0);
        if (gnorm < gtol) {
            if (rho < cfg->vac_rho_cut)
                return 0;
            out_r[0] = r[0];
            out_r[1] = r[1];
            out_r[2] = r[2];
            return 1;
        }
        if (rho < cfg->cp_rho_cut)
            return 0;
        double eig[3], vec[9];
        sym3_eigh(h6, cfg->jacobi_max_iter, eig, vec);
        double step[3] = { 0.0, 0.0, 0.0 };
        for (int j = 0; j < 3; j++) {
            double proj = vec[j] * g[0] + vec[3 + j] * g[1] + vec[6 + j] * g[2];
            double ev = eig[j];
            if (fabs(ev) < cfg->hess_eig_flr)
                ev = (ev >= 0.0) ? cfg->hess_eig_flr : -cfg->hess_eig_flr;
            double coeff = -proj / ev;
            step[0] += coeff * vec[j];
            step[1] += coeff * vec[3 + j];
            step[2] += coeff * vec[6 + j];
        }
        double snorm = sqrt(step[0] * step[0] + step[1] * step[1] + step[2] * step[2]);
        if (snorm > cfg->cp_step_max) {
            double sc = cfg->cp_step_max / snorm;
            step[0] *= sc;
            step[1] *= sc;
            step[2] *= sc;
        }
        /* Backtracking safeguard against gradient overshoot on saddle points. */
        double scale = 1.0;
        double r_try[3];
        for (int bt = 0; bt < 4; bt++) {
            r_try[0] = r[0] + scale * step[0];
            r_try[1] = r[1] + scale * step[1];
            r_try[2] = r[2] + scale * step[2];
            double g_try[3];
            if (eval_single(bas, blas, rad2, dm_tot, sh_act, ao_act, r_try, 1, 0, NULL, g_try, NULL, NULL) != 0)
                return 0;
            double gn_try = sqrt(g_try[0] * g_try[0] + g_try[1] * g_try[1] + g_try[2] * g_try[2]);
            if (gn_try <= 2.0 * gnorm || bt == 3)
                break;
            scale *= 0.5;
        }
        r[0] = r_try[0];
        r[1] = r_try[1];
        r[2] = r_try[2];
    }
    double rho = 0.0, g[3];
    if (eval_single(bas, blas, rad2, dm_tot, sh_act, ao_act, r, 1, 0, &rho, g, NULL, NULL) != 0)
        return 0;
    double gnorm = sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
    double gtol = cfg->cp_grad_tol * (rho > 1.0 ? rho : 1.0);
    if (gnorm < gtol && rho >= cfg->vac_rho_cut) {
        out_r[0] = r[0];
        out_r[1] = r[1];
        out_r[2] = r[2];
        return 1;
    }
    return 0;
}

static int cmp_cp(const void *pa, const void *pb) {
    const gdft_topo_cp *a = pa, *b = pb;
    if (a->kind != b->kind)
        return (a->kind < b->kind) ? -1 : 1;
    if (a->rho != b->rho)
        return (a->rho > b->rho) ? -1 : 1;
    for (int c = 0; c < 3; c++) {
        if (a->xyz[c] != b->xyz[c])
            return (a->xyz[c] < b->xyz[c]) ? -1 : 1;
    }
    return 0;
}

/* Count and optionally populate geometric seeds (nuclei, bond segments, triangles, tetrahedra). */
static int64_t gen_seeds(const gdft_mol *m, double rmax, int max_nbr, double *out_xyz) {
    const int natm = m->natm;
    const double rmax2 = rmax * rmax;
    int64_t cnt = 0;
    /* Nuclear positions */
    for (int a = 0; a < natm; a++) {
        if (out_xyz) {
            out_xyz[3 * cnt] = m->xyz_d[3 * a];
            out_xyz[3 * cnt + 1] = m->xyz_d[3 * a + 1];
            out_xyz[3 * cnt + 2] = m->xyz_d[3 * a + 2];
        }
        cnt++;
    }
    /* Interatomic bond segments (t = 0.25, 0.5, 0.75) */
    static const double frac[3] = { 0.25, 0.5, 0.75 };
    for (int a = 0; a < natm; a++) {
        for (int b = a + 1; b < natm; b++) {
            double dx = m->xyz_d[3 * b] - m->xyz_d[3 * a];
            double dy = m->xyz_d[3 * b + 1] - m->xyz_d[3 * a + 1];
            double dz = m->xyz_d[3 * b + 2] - m->xyz_d[3 * a + 2];
            if (dx * dx + dy * dy + dz * dz > rmax2)
                continue;
            for (int f = 0; f < 3; f++) {
                if (out_xyz) {
                    out_xyz[3 * cnt] = m->xyz_d[3 * a] + frac[f] * dx;
                    out_xyz[3 * cnt + 1] = m->xyz_d[3 * a + 1] + frac[f] * dy;
                    out_xyz[3 * cnt + 2] = m->xyz_d[3 * a + 2] + frac[f] * dz;
                }
                cnt++;
            }
        }
    }
    /* Triangle and tetrahedron centroids among bounded neighbor sets */
    const gdft_mark smark = gdft_arena_mark();
    int *nbr = gdft_take((size_t)max_nbr * sizeof(int));
    double *nbr_d2 = gdft_take((size_t)max_nbr * sizeof(double));
    for (int a = 0; a < natm; a++) {
        int nn = 0;
        for (int b = a + 1; b < natm; b++) {
            double dx = m->xyz_d[3 * b] - m->xyz_d[3 * a];
            double dy = m->xyz_d[3 * b + 1] - m->xyz_d[3 * a + 1];
            double dz = m->xyz_d[3 * b + 2] - m->xyz_d[3 * a + 2];
            double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 > rmax2)
                continue;
            if (nn < max_nbr) {
                nbr[nn] = b;
                nbr_d2[nn] = d2;
                nn++;
            } else {
                int worst = 0;
                for (int w = 1; w < nn; w++) {
                    if (nbr_d2[w] > nbr_d2[worst])
                        worst = w;
                }
                if (d2 < nbr_d2[worst]) {
                    nbr[worst] = b;
                    nbr_d2[worst] = d2;
                }
            }
        }
        for (int ib = 0; ib < nn; ib++) {
            int b = nbr[ib];
            for (int ic = ib + 1; ic < nn; ic++) {
                int c = nbr[ic];
                double dx = m->xyz_d[3 * c] - m->xyz_d[3 * b];
                double dy = m->xyz_d[3 * c + 1] - m->xyz_d[3 * b + 1];
                double dz = m->xyz_d[3 * c + 2] - m->xyz_d[3 * b + 2];
                if (dx * dx + dy * dy + dz * dz > rmax2)
                    continue;
                if (out_xyz) {
                    for (int q = 0; q < 3; q++)
                        out_xyz[3 * cnt + q] = (m->xyz_d[3 * a + q] + m->xyz_d[3 * b + q] + m->xyz_d[3 * c + q]) / 3.0;
                }
                cnt++;
                for (int id = ic + 1; id < nn; id++) {
                    int d = nbr[id];
                    double dbx = m->xyz_d[3 * d] - m->xyz_d[3 * b];
                    double dby = m->xyz_d[3 * d + 1] - m->xyz_d[3 * b + 1];
                    double dbz = m->xyz_d[3 * d + 2] - m->xyz_d[3 * b + 2];
                    double dcx = m->xyz_d[3 * d] - m->xyz_d[3 * c];
                    double dcy = m->xyz_d[3 * d + 1] - m->xyz_d[3 * c + 1];
                    double dcz = m->xyz_d[3 * d + 2] - m->xyz_d[3 * c + 2];
                    if (dbx * dbx + dby * dby + dbz * dbz > rmax2 ||
                        dcx * dcx + dcy * dcy + dcz * dcz > rmax2)
                        continue;
                    if (out_xyz) {
                        for (int q = 0; q < 3; q++) {
                            out_xyz[3 * cnt + q] = 0.25 * (m->xyz_d[3 * a + q] + m->xyz_d[3 * b + q] +
                                m->xyz_d[3 * c + q] + m->xyz_d[3 * d + q]);
                        }
                    }
                    cnt++;
                }
            }
        }
    }
    gdft_arena_free(smark);
    return cnt;
}

int gdft_topo_cp_find(const gdft_job *job, const gdft_topo_cfg *cfg_in, int nspin, const double *dm,
    int max_cp, gdft_topo_cp *cps, int *ncp_out) {
    GDFT_SPAN_FN("analysis");
    if (!job || !job->bl || !dm || !cps || !ncp_out || (nspin != 1 && nspin != 2) || max_cp <= 0)
        return -1;
    *ncp_out = 0;

    const gdft_topo_cfg cfg = resolve_cfg(cfg_in);
    gdft_mol m;
    if (gdft_mol_init(&m, job) != 0)
        return -1;
    m.xc_basis.exp_cut = cfg.exp_cut;

    const gdft_mark mark = gdft_arena_mark();
    const int64_t nao = m.xc_basis.nao;
    double *dm_tot = gdft_take((size_t)(nao * nao) * sizeof(double));
    sym_dm(nspin, -1, nao, dm, dm_tot);
    const int64_t nsh = m.xc_basis.nshell;
    const int nthr_cp = topo_nthreads(job);
    double *rad2 = gdft_take((size_t)nsh * sizeof(double));
    int64_t *thr_sh = gdft_take((size_t)nthr_cp * (size_t)nsh * sizeof(int64_t));
    int64_t *thr_ao = gdft_take((size_t)nthr_cp * (size_t)nao * sizeof(int64_t));
    double *cap_r = gdft_take((size_t)m.natm * sizeof(double));
    if (!rad2 || !thr_sh || !thr_ao || !cap_r) {
        gdft_arena_free(mark);
        gdft_mol_free(&m);
        return -1;
    }
    topo_sh_radii2(&m.xc_basis, rad2);
    compute_capture_radii(&m, cfg.basin_capture_bohr, cap_r);

    const int64_t nseed = gen_seeds(&m, cfg.seed_bond_max, cfg.max_nbr_quad, NULL);
    double *seeds = gdft_take((size_t)(3 * nseed) * sizeof(double));
    gen_seeds(&m, cfg.seed_bond_max, cfg.max_nbr_quad, seeds);

    double *cand_xyz = gdft_take((size_t)(3 * nseed) * sizeof(double));
    int *cand_ok = gdft_take_zeros((size_t)nseed * sizeof(int));

    const gdft_blas *blas = job->bl;
    const int prev_bt = blas->get_threads ? blas->get_threads() : 1;
    if (blas->set_threads)
        blas->set_threads(1);

    const int nthr = topo_nthreads(job);
    (void)nthr;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) num_threads(nthr)
#endif
    for (int64_t s = 0; s < nseed; s++) {
        const int tid = THREAD_ID();
        cand_ok[s] = newton_cp(&m.xc_basis, blas, rad2, dm_tot, thr_sh + (size_t)tid * (size_t)nsh, thr_ao + (size_t)tid * (size_t)nao, &cfg, seeds + 3 * s, cand_xyz + 3 * s);
    }

    const double dedup2 = cfg.cp_dedup_bohr * cfg.cp_dedup_bohr;
    int ncp = 0;
    for (int64_t s = 0; s < nseed; s++) {
        if (!cand_ok[s])
            continue;
        const double *r = cand_xyz + 3 * s;
        int dup = 0;
        for (int k = 0; k < ncp; k++) {
            double dx = r[0] - cps[k].xyz[0];
            double dy = r[1] - cps[k].xyz[1];
            double dz = r[2] - cps[k].xyz[2];
            if (dx * dx + dy * dy + dz * dz <= dedup2) {
                dup = 1;
                break;
            }
        }
        if (dup)
            continue;
        double rho = 0.0, g[3], h6[6], tau = 0.0;
        if (eval_single(&m.xc_basis, blas, rad2, dm_tot, thr_sh, thr_ao, r, 2, 1, &rho, g, h6, &tau) != 0)
            continue;
        double eig[3], vec[9];
        sym3_eigh(h6, cfg.jacobi_max_iter, eig, vec);
        int rank = 0, sig = 0;
        for (int j = 0; j < 3; j++) {
            if (fabs(eig[j]) > cfg.rank_tol) {
                rank++;
                sig += (eig[j] > 0.0) ? 1 : -1;
            }
        }
        if (rank != 3)
            continue;
        int kind = -1;
        if (sig == -3)
            kind = GDFT_CP_NCP;
        else if (sig == -1)
            kind = GDFT_CP_BCP;
        else if (sig == 1)
            kind = GDFT_CP_RCP;
        else if (sig == 3)
            kind = GDFT_CP_CCP;
        else
            continue;
        if (ncp >= max_cp)
            break;
        gdft_topo_cp *cp = &cps[ncp++];
        cp->xyz[0] = r[0];
        cp->xyz[1] = r[1];
        cp->xyz[2] = r[2];
        cp->rho = rho;
        cp->lap = h6[0] + h6[3] + h6[5];
        cp->eig[0] = eig[0];
        cp->eig[1] = eig[1];
        cp->eig[2] = eig[2];
        cp->ellipticity = (kind == GDFT_CP_BCP && fabs(eig[1]) > cfg.hess_eig_flr) ? (eig[0] / eig[1] - 1.0) : 0.0;
        cp->g_kin = tau;
        cp->v_pot = 0.25 * cp->lap - 2.0 * tau;
        cp->h_tot = 0.25 * cp->lap - tau;
        cp->rank = rank;
        cp->sig = sig;
        cp->kind = kind;
        if (kind == GDFT_CP_BCP) {
            double rp[3], rm[3];
            for (int c = 0; c < 3; c++) {
                rp[c] = r[c] + cfg.bond_disp_bohr * vec[c * 3 + 2];
                rm[c] = r[c] - cfg.bond_disp_bohr * vec[c * 3 + 2];
            }
            int aa = trace_ascent_single(&m, blas, rad2, dm_tot, thr_sh, thr_ao, &cfg, cap_r, rp);
            int ab = trace_ascent_single(&m, blas, rad2, dm_tot, thr_sh, thr_ao, &cfg, cap_r, rm);
            if (aa > ab) {
                int tmp = aa;
                aa = ab;
                ab = tmp;
            }
            cp->atom_a = aa;
            cp->atom_b = ab;
        } else {
            cp->atom_a = nearest_atom(&m, r, NULL);
            cp->atom_b = -1;
        }
    }

    if (ncp > 1)
        qsort(cps, (size_t)ncp, sizeof(gdft_topo_cp), cmp_cp);
    *ncp_out = ncp;

    if (blas->set_threads)
        blas->set_threads(prev_bt);
    gdft_arena_free(mark);
    gdft_mol_free(&m);
    return 0;
}

/* Batched unit-gradient helper for RK4 steepest-ascent Bader tracing. */
typedef struct {
    int64_t nao;
    int64_t nfac;
    double *l_mat;
    double *sgn;
} topo_dm_fac;

static int topo_dm_factorize(const gdft_blas *blas, int64_t nao, const double *dm_sym, topo_dm_fac *fac) {
    const gdft_mark mk = gdft_arena_mark();
    double *ev = gdft_take((size_t)nao * sizeof(double));
    double *ec = gdft_take((size_t)(nao * nao) * sizeof(double));
    if (!ev || !ec) {
        gdft_arena_free(mk);
        return -1;
    }
    if (gdft_eigh_cols(blas, nao, dm_sym, ev, ec) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    int64_t nfac = 0;
    for (int64_t k = 0; k < nao; k++) {
        if (fabs(ev[k]) > 1e-14)
            nfac++;
    }
    if (nfac == 0)
        nfac = 1;
    double *l_mat = gdft_take((size_t)(nao * nfac) * sizeof(double));
    double *sgn = gdft_take((size_t)nfac * sizeof(double));
    if (!l_mat || !sgn) {
        gdft_arena_free(mk);
        return -1;
    }
    int64_t col = 0;
    for (int64_t k = 0; k < nao; k++) {
        if (fabs(ev[k]) <= 1e-14)
            continue;
        const double sc = sqrt(fabs(ev[k]));
        sgn[col] = (ev[k] >= 0.0) ? 1.0 : -1.0;
        for (int64_t i = 0; i < nao; i++)
            l_mat[i * nfac + col] = ec[i * nao + k] * sc;
        col++;
    }
    if (col == 0) {
        memset(l_mat, 0, (size_t)nao * sizeof(double));
        sgn[0] = 1.0;
    }
    fac->nao = nao;
    fac->nfac = nfac;
    fac->l_mat = l_mat;
    fac->sgn = sgn;
    return 0;
}

static int eval_batch_fac(const gdft_xcbas *bas, const gdft_blas *blas, const double *rad2,
    const topo_dm_fac *fac, const double *pts_3xn, int64_t np, int order,
    int64_t *sh_act, double *l_sub, double *t_buf, double *rho, double *grad_3xn) {
    int64_t nao_act = 0;
    const int64_t nsh_act = topo_screen_shells(bas, rad2, pts_3xn, np, sh_act, &nao_act);
    if (nsh_act == 0 || nao_act == 0) {
        if (rho)
            memset(rho, 0, (size_t)np * sizeof(double));
        if (grad_3xn && order >= 1)
            memset(grad_3xn, 0, (size_t)(3 * np) * sizeof(double));
        return 0;
    }
    const int64_t ncomp = comp_count(order);
    const int64_t nfac = fac->nfac;
    double *phi = scr(0, ncomp * nao_act * np);
    if (gdft_xc_bas_eval(bas, pts_3xn, np, np, order, sh_act, nsh_act, nao_act, 1, phi) != 0)
        return -1;
    const double *l_use = fac->l_mat;
    if (nsh_act < bas->nshell) {
        int64_t row = 0;
        for (int64_t k = 0; k < nsh_act; k++) {
            const int64_t s = sh_act[k];
            const int64_t a0 = bas->fn0[s], nf = bas->nfn[s];
            memcpy(l_sub + row * nfac, fac->l_mat + a0 * nfac, (size_t)(nf * nfac) * sizeof(double));
            row += nf;
        }
        l_use = l_sub;
    }
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nfac, np, nao_act, 1.0, l_use, nfac, phi, np, 0.0, t_buf, np);
    if (rho) {
        memset(rho, 0, (size_t)np * sizeof(double));
        for (int64_t k = 0; k < nfac; k++) {
            const double sk = fac->sgn[k];
            const double *tk = t_buf + k * np;
            for (int64_t p = 0; p < np; p++)
                rho[p] += sk * tk[p] * tk[p];
        }
    }
    if (grad_3xn && order >= 1) {
        for (int64_t k = 0; k < nfac; k++) {
            const double sk = fac->sgn[k];
            if (sk < 0.0) {
                double *tk = t_buf + k * np;
                for (int64_t p = 0; p < np; p++)
                    tk[p] = -tk[p];
            }
        }
        double *w = scr(1, nao_act * np);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao_act, np, nfac, 1.0, l_use, nfac, t_buf, np, 0.0, w, np);
        const int64_t stride = nao_act * np;
        memset(grad_3xn, 0, (size_t)(3 * np) * sizeof(double));
        for (int c = 0; c < 3; c++) {
            double *gout = grad_3xn + c * np;
            const double *pc_base = phi + (c + 1) * stride;
            for (int64_t i = 0; i < nao_act; i++) {
                const double *pc = pc_base + i * np;
                const double *w0 = w + i * np;
                for (int64_t p = 0; p < np; p++)
                    gout[p] += 2.0 * pc[p] * w0[p];
            }
        }
    }
    return 0;
}

static int eval_unit_grad_fac(const gdft_xcbas *bas, const gdft_blas *blas, const double *rad2,
    const topo_dm_fac *fac, const double *pts_3xn, int64_t nact, int64_t *sh_act,
    double *l_sub, double *t_buf, double *u_3xn, int *valid) {
    if (eval_batch_fac(bas, blas, rad2, fac, pts_3xn, nact, 1, sh_act, l_sub, t_buf, NULL, u_3xn) != 0)
        return -1;
    for (int64_t i = 0; i < nact; i++) {
        const double gx = u_3xn[i], gy = u_3xn[nact + i], gz = u_3xn[2 * nact + i];
        const double nrm = sqrt(gx * gx + gy * gy + gz * gz);
        if (nrm > 1e-18) {
            const double inv = 1.0 / nrm;
            u_3xn[i] = gx * inv;
            u_3xn[nact + i] = gy * inv;
            u_3xn[2 * nact + i] = gz * inv;
            valid[i] = 1;
        } else {
            u_3xn[i] = u_3xn[nact + i] = u_3xn[2 * nact + i] = 0.0;
            valid[i] = 0;
        }
    }
    return 0;
}

static int bader_rk4_chunk(const gdft_mol *m, const gdft_blas *blas, const gdft_topo_cfg *cfg,
    const double *rad2, const topo_dm_fac *fac, const double *cap_r, int64_t np,
    double *rx, double *ry, double *rz, double *h_cur, int *owner_out, double *db, int *ib,
    int64_t *sh_act, double *l_sub, double *t_buf) {
    double *cur_3xn = db;
    double *tmp_3xn = cur_3xn + 3 * np;
    double *k1 = tmp_3xn + 3 * np;
    double *k2 = k1 + 3 * np;
    double *k3 = k2 + 3 * np;
    double *k4 = k3 + 3 * np;
    double *h_arr = k4 + 3 * np;
    int *v1 = ib;
    int *v2 = v1 + np;
    int *v3 = v2 + np;
    int *v4 = v3 + np;

    for (int64_t i = 0; i < np; i++) {
        cur_3xn[i] = rx[i];
        cur_3xn[np + i] = ry[i];
        cur_3xn[2 * np + i] = rz[i];
        double r_cur[3] = { rx[i], ry[i], rz[i] };
        double dmin = 0.0;
        nearest_atom(m, r_cur, &dmin);
        double h = h_cur[i];
        if (dmin * 0.25 < h)
            h = dmin * 0.25;
        if (h < cfg->ascent_step_min)
            h = cfg->ascent_step_min;
        h_arr[i] = h;
    }
    if (eval_unit_grad_fac(&m->xc_basis, blas, rad2, fac, cur_3xn, np, sh_act, l_sub, t_buf, k1, v1) != 0)
        return -1;
    for (int64_t i = 0; i < np; i++) {
        const double hh = 0.5 * h_arr[i];
        tmp_3xn[i] = rx[i] + hh * k1[i];
        tmp_3xn[np + i] = ry[i] + hh * k1[np + i];
        tmp_3xn[2 * np + i] = rz[i] + hh * k1[2 * np + i];
    }
    if (eval_unit_grad_fac(&m->xc_basis, blas, rad2, fac, tmp_3xn, np, sh_act, l_sub, t_buf, k2, v2) != 0)
        return -1;
    for (int64_t i = 0; i < np; i++) {
        const double hh = 0.5 * h_arr[i];
        tmp_3xn[i] = rx[i] + hh * k2[i];
        tmp_3xn[np + i] = ry[i] + hh * k2[np + i];
        tmp_3xn[2 * np + i] = rz[i] + hh * k2[2 * np + i];
    }
    if (eval_unit_grad_fac(&m->xc_basis, blas, rad2, fac, tmp_3xn, np, sh_act, l_sub, t_buf, k3, v3) != 0)
        return -1;
    for (int64_t i = 0; i < np; i++) {
        const double h = h_arr[i];
        tmp_3xn[i] = rx[i] + h * k3[i];
        tmp_3xn[np + i] = ry[i] + h * k3[np + i];
        tmp_3xn[2 * np + i] = rz[i] + h * k3[2 * np + i];
    }
    if (eval_unit_grad_fac(&m->xc_basis, blas, rad2, fac, tmp_3xn, np, sh_act, l_sub, t_buf, k4, v4) != 0)
        return -1;

    for (int64_t i = 0; i < np; i++) {
        const int ok = v1[i] && v2[i] && v3[i] && v4[i];
        double r_new[3];
        if (ok) {
            const double h6 = h_arr[i] / 6.0;
            r_new[0] = rx[i] + h6 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            r_new[1] = ry[i] + h6 * (k1[np + i] + 2.0 * k2[np + i] + 2.0 * k3[np + i] + k4[np + i]);
            r_new[2] = rz[i] + h6 * (k1[2 * np + i] + 2.0 * k2[2 * np + i] + 2.0 * k3[2 * np + i] + k4[2 * np + i]);
        } else {
            r_new[0] = rx[i];
            r_new[1] = ry[i];
            r_new[2] = rz[i];
        }
        double dmin = 0.0;
        const int na = nearest_atom(m, r_new, &dmin);
        if (!ok || dmin <= cap_r[na]) {
            owner_out[i] = na;
        } else {
            owner_out[i] = -1;
            rx[i] = r_new[0];
            ry[i] = r_new[1];
            rz[i] = r_new[2];
            const double align = k1[i] * k4[i] + k1[np + i] * k4[np + i] + k1[2 * np + i] * k4[2 * np + i];
            if (align > 0.995) {
                double hn = h_arr[i] * 2.0;
                const double hmax = fmin(1.5, 0.35 * dmin);
                if (hn > hmax)
                    hn = hmax;
                if (hn < cfg->ascent_step)
                    hn = cfg->ascent_step;
                h_cur[i] = hn;
            } else if (align < 0.99) {
                h_cur[i] = cfg->ascent_step;
            }
        }
    }
    return 0;
}

int gdft_topo_bader(const gdft_job *job, const gdft_topo_cfg *cfg_in, int nspin, const double *dm,
    double *pop, double *charges, double *dipoles) {
    GDFT_SPAN_FN("analysis");
    if (!job || !job->bl || !dm || (nspin != 1 && nspin != 2))
        return -1;
    if (!pop && !charges && !dipoles)
        return 0;

    const gdft_topo_cfg cfg = resolve_cfg(cfg_in);
    gdft_mol m;
    if (gdft_mol_init(&m, job) != 0)
        return -1;
    m.xc_basis.exp_cut = cfg.exp_cut;

    const int nthr = topo_nthreads(job);
    (void)nthr;
    const int glvl = (cfg.grid_lvl > 0) ? cfg.grid_lvl : job->grid_lvl;
    gdft_grid g;
    gdft_grid_init_lvl(&g, &m, glvl, 0, nthr);
    GDFT_SPAN_N("npt", g.npt);

    const gdft_mark mark = gdft_arena_mark();
    const int natm = m.natm;
    const int64_t nao = m.xc_basis.nao, nsh = m.xc_basis.nshell, npt = g.npt;
    const gdft_blas *blas = job->bl;
    double *dm_tot = gdft_take((size_t)(nao * nao) * sizeof(double));
    double *sh_rad2 = gdft_take((size_t)nsh * sizeof(double));
    double *cap_r = gdft_take((size_t)natm * sizeof(double));
    topo_dm_fac fac;
    if (!dm_tot || !sh_rad2 || !cap_r) {
        gdft_arena_free(mark);
        gdft_grid_free(&g);
        gdft_mol_free(&m);
        return -1;
    }
    sym_dm(nspin, -1, nao, dm, dm_tot);
    if (topo_dm_factorize(blas, nao, dm_tot, &fac) != 0) {
        gdft_arena_free(mark);
        gdft_grid_free(&g);
        gdft_mol_free(&m);
        return -1;
    }
    topo_sh_radii2(&m.xc_basis, sh_rad2);
    compute_capture_radii(&m, cfg.basin_capture_bohr, cap_r);

    const int64_t bs = (cfg.batch_size >= 512) ? cfg.batch_size : 512;
    const int64_t nblk = (npt + bs - 1) / bs;
    double *rho_all = gdft_take((size_t)npt * sizeof(double));
    int *owner = gdft_take((size_t)npt * sizeof(int));
    int64_t *act_idx = gdft_take((size_t)npt * sizeof(int64_t));
    double *act_rx = gdft_take((size_t)npt * sizeof(double));
    double *act_ry = gdft_take((size_t)npt * sizeof(double));
    double *act_rz = gdft_take((size_t)npt * sizeof(double));
    double *act_h = gdft_take((size_t)npt * sizeof(double));
    int *step_own = gdft_take((size_t)npt * sizeof(int));
    const size_t thr_d_stride = (size_t)(19 * bs);
    const size_t thr_i_stride = (size_t)(4 * bs);
    const size_t thr_l_stride = (size_t)(nao * fac.nfac);
    const size_t thr_t_stride = (size_t)(fac.nfac * bs);
    double *thr_dbuf = gdft_take((size_t)nthr * thr_d_stride * sizeof(double));
    int *thr_ibuf = gdft_take((size_t)nthr * thr_i_stride * sizeof(int));
    int64_t *thr_sh = gdft_take((size_t)(nthr * nsh) * sizeof(int64_t));
    double *thr_lsub = gdft_take((size_t)nthr * thr_l_stride * sizeof(double));
    double *thr_tbuf = gdft_take((size_t)nthr * thr_t_stride * sizeof(double));
    double *thr_pop = gdft_take_zeros((size_t)(nthr * natm) * sizeof(double));
    double *thr_dip = gdft_take_zeros((size_t)(nthr * 3 * natm) * sizeof(double));
    if (!rho_all || !owner || !act_idx || !act_rx || !act_ry || !act_rz || !act_h || !step_own
        || !thr_dbuf || !thr_ibuf || !thr_sh || !thr_lsub || !thr_tbuf || !thr_pop || !thr_dip) {
        gdft_arena_free(mark);
        gdft_grid_free(&g);
        gdft_mol_free(&m);
        return -1;
    }

    const int prev_bt = blas->get_threads ? blas->get_threads() : 1;
    if (blas->set_threads)
        blas->set_threads(1);
    _Atomic int err = 0;

    #pragma omp parallel for schedule(dynamic, 1) num_threads(nthr)
    for (int64_t blk = 0; blk < nblk; blk++) {
        const int tid = THREAD_ID();
        const int64_t p0 = blk * bs;
        const int64_t np = (p0 + bs <= npt) ? bs : (npt - p0);
        double *pts_3xn = thr_dbuf + (size_t)tid * thr_d_stride;
        int64_t *sh_act = thr_sh + (size_t)tid * (size_t)nsh;
        double *l_sub = thr_lsub + (size_t)tid * thr_l_stride;
        double *t_buf = thr_tbuf + (size_t)tid * thr_t_stride;
        for (int64_t p = 0; p < np; p++) {
            pts_3xn[p] = g.pts[3 * (p0 + p)];
            pts_3xn[np + p] = g.pts[3 * (p0 + p) + 1];
            pts_3xn[2 * np + p] = g.pts[3 * (p0 + p) + 2];
        }
        if (eval_batch_fac(&m.xc_basis, blas, sh_rad2, &fac, pts_3xn, np, 0,
                sh_act, l_sub, t_buf, rho_all + p0, NULL) != 0) {
            atomic_store_explicit(&err, 1, memory_order_relaxed);
            continue;
        }
        for (int64_t p = 0; p < np; p++) {
            const int64_t gp = p0 + p;
            if (natm == 1) {
                owner[gp] = 0;
                continue;
            }
            const double r0[3] = { g.pts[3 * gp], g.pts[3 * gp + 1], g.pts[3 * gp + 2] };
            const double wr = g.wts[gp] * rho_all[gp];
            double dmin = 0.0;
            const int na = nearest_atom(&m, r0, &dmin);
            owner[gp] = (fabs(wr) < cfg.wt_rho_skip || dmin <= cap_r[na]) ? na : -1;
        }
    }

    int64_t nact = 0;
    if (!err) {
        for (int64_t gp = 0; gp < npt; gp++) {
            if (owner[gp] < 0) {
                act_idx[nact] = gp;
                act_rx[nact] = g.pts[3 * gp];
                act_ry[nact] = g.pts[3 * gp + 1];
                act_rz[nact] = g.pts[3 * gp + 2];
                act_h[nact] = cfg.ascent_step;
                nact++;
            }
        }
    }

    for (int step = 0; step < cfg.ascent_max_steps && nact > 0 && !err; step++) {
        const int64_t nchk = (nact + bs - 1) / bs;
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nthr)
        for (int64_t c = 0; c < nchk; c++) {
            const int tid = THREAD_ID();
            const int64_t i0 = c * bs;
            const int64_t np = (i0 + bs <= nact) ? bs : (nact - i0);
            if (bader_rk4_chunk(&m, blas, &cfg, sh_rad2, &fac, cap_r, np,
                    act_rx + i0, act_ry + i0, act_rz + i0, act_h + i0, step_own + i0,
                    thr_dbuf + (size_t)tid * thr_d_stride, thr_ibuf + (size_t)tid * thr_i_stride,
                    thr_sh + (size_t)tid * (size_t)nsh, thr_lsub + (size_t)tid * thr_l_stride,
                    thr_tbuf + (size_t)tid * thr_t_stride) != 0)
                atomic_store_explicit(&err, 1, memory_order_relaxed);
        }
        int64_t keep = 0;
        for (int64_t i = 0; i < nact; i++) {
            if (step_own[i] >= 0) {
                owner[act_idx[i]] = step_own[i];
            } else {
                act_idx[keep] = act_idx[i];
                act_rx[keep] = act_rx[i];
                act_ry[keep] = act_ry[i];
                act_rz[keep] = act_rz[i];
                act_h[keep] = act_h[i];
                keep++;
            }
        }
        nact = keep;
    }

    if (!err) {
        for (int64_t i = 0; i < nact; i++) {
            const double r_fin[3] = { act_rx[i], act_ry[i], act_rz[i] };
            owner[act_idx[i]] = nearest_atom(&m, r_fin, NULL);
        }
        #pragma omp parallel for schedule(static) num_threads(nthr)
        for (int64_t blk = 0; blk < nblk; blk++) {
            const int tid = THREAD_ID();
            double *my_pop = thr_pop + (size_t)tid * (size_t)natm;
            double *my_dip = thr_dip + (size_t)tid * (size_t)(3 * natm);
            const int64_t p0 = blk * bs;
            const int64_t np = (p0 + bs <= npt) ? bs : (npt - p0);
            for (int64_t p = 0; p < np; p++) {
                const int64_t gp = p0 + p;
                const int a = owner[gp];
                const double wr = g.wts[gp] * rho_all[gp];
                my_pop[a] += wr;
                my_dip[3 * a] -= wr * (g.pts[3 * gp] - m.xyz_d[3 * a]);
                my_dip[3 * a + 1] -= wr * (g.pts[3 * gp + 1] - m.xyz_d[3 * a + 1]);
                my_dip[3 * a + 2] -= wr * (g.pts[3 * gp + 2] - m.xyz_d[3 * a + 2]);
            }
        }
        for (int a = 0; a < natm; a++) {
            double psum = 0.0, dx = 0.0, dy = 0.0, dz = 0.0;
            for (int t = 0; t < nthr; t++) {
                psum += thr_pop[(size_t)t * (size_t)natm + (size_t)a];
                dx += thr_dip[(size_t)t * (size_t)(3 * natm) + (size_t)(3 * a)];
                dy += thr_dip[(size_t)t * (size_t)(3 * natm) + (size_t)(3 * a + 1)];
                dz += thr_dip[(size_t)t * (size_t)(3 * natm) + (size_t)(3 * a + 2)];
            }
            if (pop)
                pop[a] = psum;
            if (charges)
                charges[a] = (double)m.zval[a] - psum;
            if (dipoles) {
                dipoles[3 * a] = dx;
                dipoles[3 * a + 1] = dy;
                dipoles[3 * a + 2] = dz;
            }
        }
    }

    if (blas->set_threads)
        blas->set_threads(prev_bt);
    gdft_arena_free(mark);
    gdft_grid_free(&g);
    gdft_mol_free(&m);
    return err ? -1 : 0;
}
