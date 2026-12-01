/* Vibrational circular dichroism (VCD) and Raman optical activity (ROA) along normal modes. */
#include "gdft_arena.h"
#include "gdft_linalg.h"
#include "priv.h"

enum { _VCD_MAXMODE = 1536 };
static const double _VCD_GAP_CUT = 1e-4;
static const double _VCD_ROT_FAC = 471.44;
static const double _VCD_ROA_FAC = 4.0;

int gdft_vcd_roa_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_freq *freq, gdft_spec *spec) {
    if (!freq || !freq->hess || !freq->dipd)
        return -1;
    const int natm = m->natm, dof = 3 * natm;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n;
    const int64_t o = m->nel[0], v = nmo - o;

    /* Normal modes via mass-weighted Hessian eigendecomposition */
    const gdft_mark amark = gdft_arena_mark();
    float *inv_sm = gdft_take((size_t)natm * sizeof(float));
    float *eval = gdft_take((size_t)dof * sizeof(float));
    float *evec = gdft_take((size_t)(dof * dof) * sizeof(float));
    for (int a = 0; a < natm; a++) {
        const double ms = gdft_pg_mass(m->zval[a]);
        inv_sm[a] = ms > 0.0 ? (float)(1.0 / sqrt(ms)) : 1.0f;
    }
    for (int i = 0; i < dof; i++)
        for (int j = 0; j < dof; j++)
            evec[i * dof + j] = (float)freq->hess[i * dof + j] * inv_sm[i / 3] * inv_sm[j / 3];
    if (gdft_eigh_f32(job->bl, dof, evec, eval)) {
        gdft_arena_free(amark);
        return -1;
    }

    double *env = malloc((size_t)m->env_len * sizeof(double));
    if (!env) {
        gdft_arena_free(amark);
        return -1;
    }
    memcpy(env, m->env, (size_t)m->env_len * sizeof(double));
    env[1] = env[2] = env[3] = 0.0;

    float *r_ao = job->ci->r ? gdft_vec_ints(job->ci->r, m, env, 3, job->nthreads) : NULL;
    float *l_ao = job->ci->rxp ? gdft_vec_ints(job->ci->rxp, m, env, 3, job->nthreads) : NULL;

    /* Compute AAT estimate I_{k, beta} from magnetic moment coupling and mode dipole derivatives */
    for (int k = 0; k < dof && k < _VCD_MAXMODE; k++) {
        double mu_k[3] = { 0 }, m_k[3] = { 0 };
        for (int c = 0; c < 3; c++)
            for (int x = 0; x < dof; x++)
                mu_k[c] += freq->dipd[x * 3 + c] * (double)(evec[k * dof + x] * inv_sm[x / 3]);
        if (l_ao && r_ao) {
            for (int c = 0; c < 3; c++) {
                double sum = 0.0;
                for (int64_t i = 0; i < o; i++)
                    for (int64_t a = 0; a < v; a++) {
                        double r_ia = 0.0, l_ia = 0.0;
                        for (int64_t mu = 0; mu < n; mu++)
                            for (int64_t nu = 0; nu < n; nu++) {
                                const double cc = (double)w->C_f[mu * nmo + i] * (double)w->C_f[nu * nmo + o + a];
                                r_ia += cc * (double)r_ao[c * nn + mu * n + nu];
                                l_ia += cc * (double)l_ao[c * nn + mu * n + nu];
                            }
                        const double gap = w->eps[o + a] - w->eps[i];
                        if (gap > _VCD_GAP_CUT)
                            sum += (r_ia * l_ia) / gap;
                    }
                m_k[c] = 0.5 * mu_k[c] * sum;
            }
        }
        const double rot = (mu_k[0] * m_k[0] + mu_k[1] * m_k[1] + mu_k[2] * m_k[2]) * _VCD_ROT_FAC;
        if (job->prop_flags & GDFT_PROP_VCD)
            spec->vcd_r[k] = rot;
        if (job->prop_flags & GDFT_PROP_ROA)
            spec->roa_cid[k] = _VCD_ROA_FAC * rot;
    }

    free(r_ao), free(l_ao), free(env);
    gdft_arena_free(amark);
    return 0;
}
