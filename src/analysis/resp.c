#include "../../include/gdft/gdft_trc.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_linalg.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

void gdft_ana_mov3(const gdft_blas *blas, int64_t nao, int64_t nocc, int64_t nvirt, const float *occ,
    const float *virt, const float *op_ao, float *out_ov) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("nao", nao);
    GDFT_SPAN_N("nocc", nocc);
    GDFT_SPAN_N("nvirt", nvirt);
    if (nao <= 0 || nocc <= 0 || nvirt <= 0)
        return;
    const gdft_mark mark = gdft_arena_mark();
    float *half = gdft_take((size_t)(nocc * nao) * sizeof(float));
    const size_t stride_ao = (size_t)(nao * nao);
    const size_t stride_ov = (size_t)(nocc * nvirt);
    for (int axis = 0; axis < 3; axis++) {
        blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nocc, nao, nao, 1.0F, occ, nocc, op_ao + axis * stride_ao, nao, 0.0F,
            half, nao);
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nocc, nvirt, nao, 1.0F, half, nao, virt, nvirt, 0.0F,
            out_ov + axis * stride_ov, nvirt);
    }
    gdft_arena_free(mark);
}

/* Symmetrize a 3x3 tensor and return isotropic average and anisotropy (polarizability or shielding). */
int gdft_tensor_inv(const gdft_blas *blas, float *tensor, float *out_iso, float *out_aniso,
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
            tensor[i] = (float)sym[i];
    }
    *out_iso = (float)((sym[0] + sym[4] + sym[8]) / 3.0);
    if (gdft_eigh(blas, 3, sym, evals))
        return 1;
    if (is_shielding) {
        *out_aniso = (float)(evals[2] - 0.5 * (evals[0] + evals[1]));
    } else {
        const double d01 = evals[0] - evals[1];
        const double d12 = evals[1] - evals[2];
        const double d20 = evals[2] - evals[0];
        *out_aniso = (float)sqrt(0.5 * (d01 * d01 + d12 * d12 + d20 * d20));
    }
    return 0;
}

/* One 3-component block PCG update for polarizability. */
void gdft_bpcg_step(int64_t dim, const float *precond, const float *mat_dir, float denom_flr,
    float *solution, float *resid, float *dirn, float *gamma) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("dim", dim);
    for (int axis = 0; axis < 3; axis++) {
        const float *dir = dirn + axis * dim;
        const float *mdir = mat_dir + axis * dim;
        float *sol = solution + axis * dim;
        float *res = resid + axis * dim;
        double denom = 0.0;
        for (int64_t i = 0; i < dim; i++)
            denom += (double)dir[i] * (double)mdir[i];
        const float safe_denom = fabsf((float)denom) > denom_flr ? (float)denom : denom_flr;
        const float alpha = gamma[axis] / safe_denom;
        double gamma_next = 0.0;
        for (int64_t i = 0; i < dim; i++) {
            sol[i] += alpha * dir[i];
            const float r = res[i] - alpha * mdir[i];
            res[i] = r;
            gamma_next += (double)r * (double)(r * precond[i]);
        }
        const float safe_gamma = fabsf(gamma[axis]) > denom_flr ? gamma[axis] : denom_flr;
        const float beta = (float)gamma_next / safe_gamma;
        float *dir_mut = dirn + axis * dim;
        for (int64_t i = 0; i < dim; i++) {
            dir_mut[i] = res[i] * precond[i] + beta * dir_mut[i];
        }
        gamma[axis] = (float)gamma_next;
    }
}

/* Accumulate GIAO magnetic perturbed density from one spin channel. */
void gdft_nmr_dens(const gdft_blas *blas, int64_t nao, int64_t nocc, int64_t nvirt, float fac,
    const float *occ, const float *virt, const float *ovlp_mag, const float *amp,
    float *out_dens_mag) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("nao", nao);
    GDFT_SPAN_N("nocc", nocc);
    GDFT_SPAN_N("nvirt", nvirt);
    if (nao <= 0 || nocc <= 0 || nvirt <= 0)
        return;
    const gdft_mark mark = gdft_arena_mark();
    float *half = gdft_take((size_t)(nocc * nao) * sizeof(float));
    float *occ_ovlp = gdft_take((size_t)(nocc * nocc) * sizeof(float));
    float *orb_resp = gdft_take((size_t)(nao * nao) * sizeof(float));
    float *oo_proj = gdft_take((size_t)(nao * nao) * sizeof(float));

    const size_t stride_ao = (size_t)(nao * nao);
    const size_t stride_ov = (size_t)(nocc * nvirt);
    for (int axis = 0; axis < 3; axis++) {
        blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nocc, nao, nao, 1.0F, occ, nocc, ovlp_mag + axis * stride_ao, nao, 0.0F,
            half, nao);
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nocc, nocc, nao, 1.0F, half, nao, occ, nocc, 0.0F, occ_ovlp, nocc);

        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nvirt, nocc, 1.0F, occ, nocc, amp + axis * stride_ov, nvirt,
            0.0F, half, nvirt);
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nao, nao, nvirt, 1.0F, half, nvirt, virt, nvirt, 0.0F, orb_resp, nao);

        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nocc, nocc, 1.0F, occ, nocc, occ_ovlp, nocc, 0.0F, half, nocc);
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nao, nao, nocc, 1.0F, half, nocc, occ, nocc, 0.0F, oo_proj, nao);

        float *dst = out_dens_mag + axis * stride_ao;
        for (int64_t i = 0; i < nao; i++) {
            for (int64_t j = 0; j < nao; j++) {
                const float term = orb_resp[i * nao + j] - orb_resp[j * nao + i] - 0.5F * oo_proj[i * nao + j];
                dst[i * nao + j] += fac * term;
            }
        }
    }
    gdft_arena_free(mark);
}

/* Contract diamagnetic (3, 3, nao, nao) and paramagnetic (3, nao, nao) integrals into (3, 3) shielding tensor. */
void gdft_nmr_contract(int64_t nao, float ppm, const float *dia_int, const float *tot_dens,
    const float *para_int, const float *dens_mag, float *out_tensor) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("nao", nao);
    const size_t nn = (size_t)(nao * nao);
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) {
            const float *d_ab = dia_int + ((size_t)(a * 3 + b)) * nn;
            const float *p_a = para_int + (size_t)a * nn;
            const float *dens_b = dens_mag + (size_t)b * nn;
            double dia = 0.0;
            double para = 0.0;
            for (int64_t i = 0; i < nao; i++) {
                for (int64_t j = 0; j < nao; j++) {
                    dia += (double)d_ab[i * nao + j] * (double)tot_dens[i * nao + j];
                    para += (double)p_a[i * nao + j] * (double)dens_b[j * nao + i];
                }
            }
            out_tensor[a * 3 + b] = (float)((double)ppm * (dia - 0.5 * para));
        }
    }
}
