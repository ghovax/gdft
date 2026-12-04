#include "../../include/gdft/gdft_trc.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_linalg.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

void gdft_ana_mov3(const gdft_blas *blas, int64_t nao, int64_t nocc, int64_t nvirt, const double *occ,
    const double *virt, const double *op_ao, double *out_ov) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("nao", nao);
    GDFT_SPAN_N("nocc", nocc);
    GDFT_SPAN_N("nvirt", nvirt);
    if (nao <= 0 || nocc <= 0 || nvirt <= 0)
        return;
    const gdft_mark mark = gdft_arena_mark();
    double *half = gdft_take((size_t)(nocc * nao) * sizeof(double));
    const size_t stride_ao = (size_t)(nao * nao);
    const size_t stride_ov = (size_t)(nocc * nvirt);
    for (int axis = 0; axis < 3; axis++) {
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nocc, nao, nao, 1.0, occ, nocc, op_ao + axis * stride_ao, nao, 0.0,
            half, nao);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nocc, nvirt, nao, 1.0, half, nao, virt, nvirt, 0.0,
            out_ov + axis * stride_ov, nvirt);
    }
    gdft_arena_free(mark);
}

int gdft_tensor_inv(const gdft_blas *blas, double *tensor, double *out_iso, double *out_aniso,
    int is_shielding) {
    GDFT_SPAN_FN("analysis");
    double sym[9];
    double evals[3];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            sym[i * 3 + j] = 0.5 * ((double)tensor[i * 3 + j] + (double)tensor[j * 3 + i]);
        }
    }
    if (!is_shielding) {
        for (int i = 0; i < 9; i++)
            tensor[i] = (double)sym[i];
    }
    *out_iso = (double)((sym[0] + sym[4] + sym[8]) / 3.0);
    if (gdft_eigh(blas, 3, sym, evals))
        return 1;
    if (is_shielding) {
        *out_aniso = (double)(evals[2] - 0.5 * (evals[0] + evals[1]));
    } else {
        const double d01 = evals[0] - evals[1];
        const double d12 = evals[1] - evals[2];
        const double d20 = evals[2] - evals[0];
        *out_aniso = (double)sqrt(0.5 * (d01 * d01 + d12 * d12 + d20 * d20));
    }
    return 0;
}

void gdft_bpcg_step(int64_t dim, const double *precond, const double *mat_dir, double denom_flr,
    double *solution, double *resid, double *dirn, double *gamma) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("dim", dim);
    for (int axis = 0; axis < 3; axis++) {
        const double *dir = dirn + axis * dim;
        const double *mdir = mat_dir + axis * dim;
        double *sol = solution + axis * dim;
        double *res = resid + axis * dim;
        double denom = 0.0;
        for (int64_t i = 0; i < dim; i++)
            denom += (double)dir[i] * (double)mdir[i];
        const double safe_denom = fabs((double)denom) > denom_flr ? (double)denom : denom_flr;
        const double alpha = gamma[axis] / safe_denom;
        double gamma_next = 0.0;
        for (int64_t i = 0; i < dim; i++) {
            sol[i] += alpha * dir[i];
            const double r = res[i] - alpha * mdir[i];
            res[i] = r;
            gamma_next += (double)r * (double)(r * precond[i]);
        }
        const double safe_gamma = fabs(gamma[axis]) > denom_flr ? gamma[axis] : denom_flr;
        const double beta = (double)gamma_next / safe_gamma;
        double *dir_mut = dirn + axis * dim;
        for (int64_t i = 0; i < dim; i++) {
            dir_mut[i] = res[i] * precond[i] + beta * dir_mut[i];
        }
        gamma[axis] = (double)gamma_next;
    }
}

void gdft_nmr_dens(const gdft_blas *blas, int64_t nao, int64_t nocc, int64_t nvirt, double fac,
    const double *occ, const double *virt, const double *ovlp_mag, const double *amp,
    double *out_dens_mag) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("nao", nao);
    GDFT_SPAN_N("nocc", nocc);
    GDFT_SPAN_N("nvirt", nvirt);
    if (nao <= 0 || nocc <= 0 || nvirt <= 0)
        return;
    const gdft_mark mark = gdft_arena_mark();
    double *half = gdft_take((size_t)(nao * (nocc > nvirt ? nocc : nvirt)) * sizeof(double));
    double *occ_ovlp = gdft_take((size_t)(nocc * nocc) * sizeof(double));
    double *orb_resp = gdft_take((size_t)(nao * nao) * sizeof(double));
    double *oo_proj = gdft_take((size_t)(nao * nao) * sizeof(double));

    const size_t stride_ao = (size_t)(nao * nao);
    const size_t stride_ov = (size_t)(nocc * nvirt);
    for (int axis = 0; axis < 3; axis++) {
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nocc, nao, nao, 1.0, occ, nocc, ovlp_mag + axis * stride_ao, nao, 0.0,
            half, nao);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nocc, nocc, nao, 1.0, half, nao, occ, nocc, 0.0, occ_ovlp, nocc);

        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nvirt, nocc, 1.0, occ, nocc, amp + axis * stride_ov, nvirt,
            0.0, half, nvirt);
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nao, nao, nvirt, 1.0, half, nvirt, virt, nvirt, 0.0, orb_resp, nao);

        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nocc, nocc, 1.0, occ, nocc, occ_ovlp, nocc, 0.0, half, nocc);
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nao, nao, nocc, 1.0, half, nocc, occ, nocc, 0.0, oo_proj, nao);

        double *dst = out_dens_mag + axis * stride_ao;
        for (int64_t i = 0; i < nao; i++) {
            for (int64_t j = 0; j < nao; j++) {
                const double term = orb_resp[i * nao + j] - orb_resp[j * nao + i] - 0.5 * oo_proj[i * nao + j];
                dst[i * nao + j] += fac * term;
            }
        }
    }
    gdft_arena_free(mark);
}

void gdft_nmr_contract(int64_t nao, double ppm, const double *dia_int, const double *tot_dens,
    const double *para_int, const double *dens_mag, double *out_tensor) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("nao", nao);
    const size_t nn = (size_t)(nao * nao);
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) {
            const double *d_ab = dia_int + ((size_t)(a * 3 + b)) * nn;
            const double *p_a = para_int + (size_t)a * nn;
            const double *dens_b = dens_mag + (size_t)b * nn;
            double dia = 0.0;
            double para = 0.0;
            for (int64_t i = 0; i < nao; i++) {
                for (int64_t j = 0; j < nao; j++) {
                    dia += (double)d_ab[i * nao + j] * (double)tot_dens[i * nao + j];
                    para += (double)p_a[i * nao + j] * (double)dens_b[j * nao + i];
                }
            }
            out_tensor[a * 3 + b] = (double)((double)ppm * (dia - 0.5 * para));
        }
    }
}
