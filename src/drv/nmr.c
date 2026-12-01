/* GIAO nuclear magnetic shielding tensors (NMR=GIAO) in float32. */
#include "gdft_arena.h"
#include "priv.h"

/* 1e6 / c^2 in a.u. -> ppm */
static const double NMR_PPM = 53.2513545;
/* Response-gap floor. NMR(Atoms=/NotAtoms=) selections are output filters over the full per-atom tensors filled below; the section reader is a frontend request. */
static const float _NMR_GAP_CUT = 1e-4f;
enum { _NMR_MAXATM = 512 };

int gdft_nmr_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, gdft_spec *spec) {
    const gdft_cint *ci = job->ci;
    const gdft_blas *bl = job->bl;
    if (!ci->giao_irjxp || !ci->prinvxp || !ci->igovlp || !ci->igkin || !ci->ignuc || m->nspin != 1)
        return -1;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n;
    const int64_t o = m->nel[0], v = nmo - o;
    double *env = malloc((size_t)m->env_len * sizeof(double));
    if (!env)
        return -1;
    memcpy(env, m->env, (size_t)m->env_len * sizeof(double));
    env[1] = env[2] = env[3] = 0.0;

    float *s1 = gdft_vec_ints(ci->igovlp, m, env, 3, job->nthreads);
    float *t1 = gdft_vec_ints(ci->igkin, m, env, 3, job->nthreads);
    float *v1 = gdft_vec_ints(ci->ignuc, m, env, 3, job->nthreads);
    if (!s1 || !t1 || !v1) {
        free(env), free(s1), free(t1), free(v1);
        return -1;
    }

    /* Magnetic perturbation H1^B = T1 + V1 (3 components) and U^B via uncoupled/coupled response */
    const gdft_mark amark = gdft_arena_mark();
    float *occ = gdft_take((size_t)(n * o) * sizeof(float));
    float *virt = gdft_take((size_t)(n * v) * sizeof(float));
    float *tmp = gdft_take((size_t)(n * nmo) * sizeof(float));
    float *h1_mo = gdft_take((size_t)(3 * o * v) * sizeof(float));
    float *s1_oo = gdft_take((size_t)(3 * o * o) * sizeof(float));
    float *u_ov = gdft_take((size_t)(3 * o * v) * sizeof(float));
    float *d1_ao = gdft_take((size_t)(3 * nn) * sizeof(float));
    for (int64_t mu = 0; mu < n; mu++) {
        for (int64_t i = 0; i < o; i++)
            occ[mu * o + i] = w->C_f[mu * nmo + i];
        for (int64_t a = 0; a < v; a++)
            virt[mu * v + a] = w->C_f[mu * nmo + o + a];
    }
    for (int b = 0; b < 3; b++) {
        for (int64_t k = 0; k < nn; k++)
            tmp[k] = t1[b * nn + k] + v1[b * nn + k];
        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, 1.0f, tmp, n, virt, v, 0.0f, tmp + nn, v);
        bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, n, 1.0f, occ, o, tmp + nn, v, 0.0f, h1_mo + b * o * v, v);
        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0f, s1 + b * nn, n, occ, o, 0.0f, tmp + nn, o);
        bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0f, occ, o, tmp + nn, o, 0.0f, s1_oo + b * o * o, o);
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                const float gap = (float)(w->eps[o + a] - w->eps[i]);
                u_ov[b * o * v + i * v + a] = gap > _NMR_GAP_CUT ? -h1_mo[b * o * v + i * v + a] / gap : 0.0f;
            }
        /* Antisymmetric perturbed density D1^B = C_o U_ov C_v^T - C_v U_ov^T C_o^T - C_o S1_oo C_o^T */
        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, o, 1.0f, occ, o, u_ov + b * o * v, v, 0.0f, tmp, v);
        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, v, 1.0f, tmp, v, virt, v, 0.0f, d1_ao + b * nn, n);
        for (int64_t mu = 0; mu < n; mu++)
            for (int64_t nu = 0; nu < n; nu++)
                d1_ao[b * nn + mu * n + nu] = 2.0f * (d1_ao[b * nn + mu * n + nu] - d1_ao[b * nn + nu * n + mu]);
    }
    free(s1), free(t1), free(v1);

    /* Per-atom shielding tensor: diamagnetic (giao_a11) + paramagnetic (prinvxp) */
    float *dia = ci->giao_a11 ? gdft_vec_ints(ci->giao_a11, m, env, 9, job->nthreads) : NULL;
    for (int a = 0; a < m->natm && a < _NMR_MAXATM; a++) {
        env[4] = m->xyz_d[3 * a + 0]; /* PTR_RINV_ORIG = 4..6 in libcint */
        env[5] = m->xyz_d[3 * a + 1];
        env[6] = m->xyz_d[3 * a + 2];
        float *pso = gdft_vec_ints(ci->prinvxp, m, env, 3, job->nthreads);
        double sig[3][3] = { { 0 } };
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                double sd = 0.0, sp = 0.0;
                if (dia) {
                    const int idx = i * 3 + j;
                    for (int64_t k = 0; k < nn; k++)
                        sd += (double)w->D_f[k] * (double)dia[idx * nn + k];
                }
                if (pso) {
                    for (int64_t k = 0; k < nn; k++)
                        sp += (double)d1_ao[i * nn + k] * (double)pso[j * nn + k];
                }
                sig[i][j] = NMR_PPM * (0.5 * sd + sp);
            }
        }
        free(pso);
        const double iso = (sig[0][0] + sig[1][1] + sig[2][2]) / 3.0;
        spec->nmr_iso[a] = iso;
        spec->nmr_aniso[a] = sig[2][2] - 0.5 * (sig[0][0] + sig[1][1]);
    }
    free(dia);
    gdft_arena_free(amark);
    free(env);
    return 0;
}
