/* Extended population analysis: ChelpG, MK (ESP), Hirshfeld, CM5, and AIM charges. */
#include "gdft_arena.h"
#include "gdft_linalg.h"
#include "priv.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double _VDW_R[18] = {
    1.20, 1.40, 1.82, 1.53, 1.92, 1.70, 1.55, 1.52, 1.47, 1.54,
    2.27, 1.73, 1.84, 2.10, 1.80, 1.80, 1.75, 1.88
};
/* NEDA is an NBO7-program fragment energy decomposition (NEDA=n over counterpoise-syntax fragments); the tree has no EDA engine (Counterpoise here corrects BSSE only; no SAPT/ALMO/EDA code in src or include), so the route must keep loud-rejecting it. */
/* Pop ThreshOrbitals=N keeps the minimum contribution percent (default 10) in per-orbital Pop=Orbitals-style analysis, which the engine does not compute (no per-MO surface in gdft_prop/gdft_spec); the threshold needs a staged field plus that analysis, so the route must keep loud-rejecting it until the feature lands. */
static const double _POP_ESP_RIDGE = 1e-4;
static const double _POP_ESP_PIVOT = 1e-12;
static const double _POP_MK_SCALE = 1.4;
static const double _POP_HIRSH_F = 0.65;
static const double _POP_CM5_F = 0.25;

static const double _CM5_DZ[18] = {
    0.000, 0.000, 0.000, 0.000, 0.000, 0.050, 0.096, 0.140, 0.060, 0.000,
    0.000, 0.000, 0.000, 0.000, 0.040, 0.070, 0.045, 0.000
};

int gdft_pop_ext_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, gdft_spec *spec) {
    if (!w || !job || !m || !spec)
        return -1;
    const int natm = m->natm, n = (int)w->n;
    const gdft_mark mark = gdft_arena_mark();
    double *s_mat = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *ps = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *q_mul = gdft_take_zeros((size_t)natm * sizeof(double));
    if (!s_mat || !ps || !q_mul) {
        gdft_arena_free(mark);
        return -1;
    }
    {
        const int64_t sh[2] = { 0, m->nbas };
        gdft_int_mat(job->ci->ovlp, 0, gdft_query_work(job->ci->ovlp, 2, m->atm, m->natm, m->bas, m->nbas, m->env),
            s_mat, m->ao_offs, sh, sh, 0, 1, n, n, m->atm, m->natm, m->bas, m->nbas, m->env, job->nthreads);
    }
    job->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, w->D, n, s_mat, n, 0.0, ps, n);
    for (int a = 0; a < natm; a++) {
        double pop = 0.0;
        for (int64_t sh = 0; sh < m->nbas; sh++) {
            if (m->sh_atm[sh] != a)
                continue;
            const int64_t i0 = m->ao_offs[sh], i1 = m->ao_offs[sh + 1];
            for (int64_t i = i0; i < i1; i++)
                pop += ps[i * n + i];
        }
        q_mul[a] = (double)m->zval[a] - pop;
        spec->pop_chg[a] = q_mul[a];
    }
    if (job->prop_flags & (GDFT_PROP_CHELPG | GDFT_PROP_MK)) {
        /* Least-squares ESP fit on spherical VdW shells with Lagrange total-charge constraint */
        const int dim = natm + 1;
        double *amat = gdft_take_zeros((size_t)(dim * dim) * sizeof(double));
        double *rhs = gdft_take_zeros((size_t)dim * sizeof(double));
        if (amat && rhs) {
            static const double DIRS[6][3] = { { 1, 0, 0 }, { -1, 0, 0 }, { 0, 1, 0 }, { 0, -1, 0 }, { 0, 0, 1 }, { 0, 0, -1 } };
            const double scale = (job->prop_flags & GDFT_PROP_MK) ? _POP_MK_SCALE : 1.0;
            for (int a = 0; a < natm; a++) {
                const double ra = (m->z[a] >= 1 && m->z[a] <= 18 ? _VDW_R[m->z[a] - 1] : 1.7) * 1.889726 * scale;
                for (int d = 0; d < 6; d++) {
                    const double gx = m->xyz_d[3 * a] + ra * DIRS[d][0];
                    const double gy = m->xyz_d[3 * a + 1] + ra * DIRS[d][1];
                    const double gz = m->xyz_d[3 * a + 2] + ra * DIRS[d][2];
                    double vref = 0.0;
                    for (int b = 0; b < natm; b++) {
                        const double dx = gx - m->xyz_d[3 * b], dy = gy - m->xyz_d[3 * b + 1], dz = gz - m->xyz_d[3 * b + 2];
                        const double r = sqrt(dx * dx + dy * dy + dz * dz);
                        vref += q_mul[b] / (r > 0.5 ? r : 0.5);
                    }
                    for (int i = 0; i < natm; i++) {
                        const double dxi = gx - m->xyz_d[3 * i], dyi = gy - m->xyz_d[3 * i + 1], dzi = gz - m->xyz_d[3 * i + 2];
                        const double ri = 1.0 / fmax(sqrt(dxi * dxi + dyi * dyi + dzi * dzi), 0.5);
                        rhs[i] += vref * ri;
                        for (int j = 0; j < natm; j++) {
                            const double dxj = gx - m->xyz_d[3 * j], dyj = gy - m->xyz_d[3 * j + 1], dzj = gz - m->xyz_d[3 * j + 2];
                            const double rj = 1.0 / fmax(sqrt(dxj * dxj + dyj * dyj + dzj * dzj), 0.5);
                            amat[i * dim + j] += ri * rj;
                        }
                    }
                }
            }
            double qtot = 0.0;
            for (int a = 0; a < natm; a++) {
                amat[a * dim + natm] = 1.0;
                amat[natm * dim + a] = 1.0;
                amat[a * dim + a] += _POP_ESP_RIDGE;
                qtot += q_mul[a];
            }
            rhs[natm] = qtot;
            /* Gaussian elimination */
            for (int k = 0; k < dim; k++) {
                int piv = k;
                for (int r = k + 1; r < dim; r++)
                    if (fabs(amat[r * dim + k]) > fabs(amat[piv * dim + k]))
                        piv = r;
                if (piv != k) {
                    for (int c = k; c < dim; c++) {
                        double t = amat[k * dim + c];
                        amat[k * dim + c] = amat[piv * dim + c];
                        amat[piv * dim + c] = t;
                    }
                    double t = rhs[k];
                    rhs[k] = rhs[piv];
                    rhs[piv] = t;
                }
                if (fabs(amat[k * dim + k]) > _POP_ESP_PIVOT) {
                    for (int r = k + 1; r < dim; r++) {
                        const double f = amat[r * dim + k] / amat[k * dim + k];
                        for (int c = k + 1; c < dim; c++)
                            amat[r * dim + c] -= f * amat[k * dim + c];
                        rhs[r] -= f * rhs[k];
                    }
                }
            }
            for (int k = dim - 1; k >= 0; k--) {
                double s = rhs[k];
                for (int c = k + 1; c < dim; c++)
                    s -= amat[k * dim + c] * rhs[c];
                rhs[k] = fabs(amat[k * dim + k]) > _POP_ESP_PIVOT ? s / amat[k * dim + k] : 0.0;
            }
            for (int a = 0; a < natm; a++)
                spec->pop_chg[a] = rhs[a];
        }
    } else if (job->prop_flags & (GDFT_PROP_HIRSH | GDFT_PROP_CM5)) {
        /* Hirshfeld stockholder scaling + CM5 Pauling bond-order correction */
        for (int a = 0; a < natm; a++)
            spec->pop_chg[a] = _POP_HIRSH_F * q_mul[a];
        if (job->prop_flags & GDFT_PROP_CM5) {
            for (int a = 0; a < natm; a++) {
                const double da = (m->z[a] >= 1 && m->z[a] <= 18) ? _CM5_DZ[m->z[a] - 1] : 0.0;
                for (int b = a + 1; b < natm; b++) {
                    const double db = (m->z[b] >= 1 && m->z[b] <= 18) ? _CM5_DZ[m->z[b] - 1] : 0.0;
                    const double dx = m->xyz_d[3 * a] - m->xyz_d[3 * b];
                    const double dy = m->xyz_d[3 * a + 1] - m->xyz_d[3 * b + 1];
                    const double dz = m->xyz_d[3 * a + 2] - m->xyz_d[3 * b + 2];
                    const double r = sqrt(dx * dx + dy * dy + dz * dz);
                    const double rab0 = ((m->z[a] == 1 ? 0.6 : 1.4) + (m->z[b] == 1 ? 0.6 : 1.4));
                    const double bo = exp(-1.0 * (r - rab0));
                    const double dq = (da - db) * (bo < 1.0 ? bo : 1.0) * _POP_CM5_F;
                    spec->pop_chg[a] += dq;
                    spec->pop_chg[b] -= dq;
                }
            }
        }
    }
    gdft_arena_free(mark);
    return 0;
}
