/* EPR isotropic Fermi contact A_iso and g-tensor shifts in float32. */
#include "gdft_arena.h"
#include "priv.h"

enum { _EPR_MAXATM = 512 };
static const double _EPR_MHZ = 4476.307;
static const double _EPR_ALPHA2 = 5.32513545e-5;
static const double _EPR_GAP_CUT = 1e-4;

/* Nuclear g-factors for common isotopes */
static double nuc_g(int z) {
    switch (z) {
    case 1:
        return 5.58569; /* 1H */
    case 6:
        return 1.40482; /* 13C */
    case 7:
        return 0.40376; /* 14N */
    case 8:
        return -0.75752; /* 17O */
    case 9:
        return 5.25774; /* 19F */
    case 15:
        return 2.26320; /* 31P */
    default:
        return 1.0;
    }
}

/* Evaluate primitive Gaussian radial factor at nuclear position R_a */
static double eval_ao_at(const gdft_mol *m, int cart, int sh, const double *ra, double *out_vals) {
    const int atm = m->sh_atm[sh];
    const int l = m->bas[sh * 8 + 1]; /* ANG_OF */
    const int np = m->bas[sh * 8 + 2]; /* NPRIM_OF */
    const int nc = m->bas[sh * 8 + 3]; /* NCTR_OF */
    const int pe = m->bas[sh * 8 + 5]; /* PTR_EXP */
    const int pc = m->bas[sh * 8 + 6]; /* PTR_COEFF */
    const double dx = ra[0] - m->xyz_d[3 * atm + 0];
    const double dy = ra[1] - m->xyz_d[3 * atm + 1];
    const double dz = ra[2] - m->xyz_d[3 * atm + 2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    /* Only s-type shells (l == 0) have non-zero density at a nucleus when r == 0; others contribute when r > 0 */
    double rad[16] = { 0 };
    for (int c = 0; c < nc && c < 16; c++) {
        double s = 0.0;
        for (int p = 0; p < np; p++) {
            const double ex = m->env[pe + p];
            const double co = m->env[pc + c * np + p];
            /* libcint stores unnormalized Cartesian s norm sqrt(4*pi)^-1 * (2*ex/pi)^(3/4) * ...; approximate s norm */
            const double norm = l == 0 ? pow(2.0 * ex / M_PI, 0.75) * 0.28209479177387814 : 0.0;
            s += co * norm * exp(-ex * r2);
        }
        rad[c] = s;
    }
    if (l == 0) {
        for (int c = 0; c < nc; c++)
            out_vals[c] = rad[c];
    } else {
        const int nf = gdft_nfn(l, cart);
        for (int k = 0; k < nc * nf; k++)
            out_vals[k] = 0.0;
    }
    return 0.0;
}

int gdft_epr_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, gdft_spec *spec) {
    const int64_t n = w->n, nmo = w->nmo, nn = n * n;
    const gdft_mark amark = gdft_arena_mark();
    float *pspin = gdft_take((size_t)nn * sizeof(float));
    if (m->nspin == 2) {
        for (int64_t i = 0; i < nn; i++)
            pspin[i] = w->Ds_f[i] - w->Ds_f[nn + i];
    } else if (job->rohf && m->nel[0] > m->nel[1]) {
        memset(pspin, 0, (size_t)nn * sizeof(float));
        for (int64_t k = m->nel[1]; k < m->nel[0]; k++)
            for (int64_t mu = 0; mu < n; mu++)
                for (int64_t nu = 0; nu < n; nu++)
                    pspin[mu * n + nu] += w->C_f[mu * nmo + k] * w->C_f[nu * nmo + k];
    } else {
        memset(pspin, 0, (size_t)nn * sizeof(float));
    }

    double *ao = gdft_take((size_t)n * sizeof(double));
    for (int a = 0; a < m->natm && a < _EPR_MAXATM; a++) {
        memset(ao, 0, (size_t)n * sizeof(double));
        for (int sh = 0; sh < m->nbas; sh++) {
            const int l = m->bas[sh * 8 + 1], nc = m->bas[sh * 8 + 3];
            const int nf = gdft_nfn(l, job->cartd);
            double tmp[64] = { 0 };
            eval_ao_at(m, job->cartd, sh, m->xyz_d + 3 * a, tmp);
            const int off = m->ao_offs[sh];
            for (int k = 0; k < nc * nf && off + k < n; k++)
                ao[off + k] = tmp[k];
        }
        double rho_s = 0.0;
        for (int64_t mu = 0; mu < n; mu++)
            for (int64_t nu = 0; nu < n; nu++)
                rho_s += ao[mu] * (double)pspin[mu * n + nu] * ao[nu];
        /* 8*pi/3 * g_e * beta_e * beta_N / h in MHz/bohr^-3 = 4476.307 * g_N */
        spec->epr_aiso[a] = _EPR_MHZ * nuc_g(m->zval[a]) * rho_s;
    }

    /* Perturbative g-tensor shift Delta g (ppm) via angular momentum L = r x p */
    spec->epr_dg[0] = spec->epr_dg[1] = spec->epr_dg[2] = 0.0;
    if (job->ci->rxp) {
        double *env = malloc((size_t)m->env_len * sizeof(double));
        if (env) {
            memcpy(env, m->env, (size_t)m->env_len * sizeof(double));
            env[1] = env[2] = env[3] = 0.0;
            float *l_ao = gdft_vec_ints(job->ci->rxp, m, env, 3, job->nthreads);
            if (l_ao) {
                const int64_t o = m->nel[0], v = nmo - o;
                const double alpha2 = _EPR_ALPHA2; /* alpha^2 */
                double zeff = 0.0;
                for (int a = 0; a < m->natm; a++)
                    zeff += (double)m->zval[a];
                zeff /= (double)(m->natm > 0 ? m->natm : 1);
                for (int c = 0; c < 3; c++) {
                    double dg = 0.0;
                    for (int64_t i = 0; i < o; i++)
                        for (int64_t a = 0; a < v; a++) {
                            double lm = 0.0;
                            for (int64_t mu = 0; mu < n; mu++)
                                for (int64_t nu = 0; nu < n; nu++)
                                    lm += (double)w->C_f[mu * nmo + i] * (double)l_ao[c * nn + mu * n + nu] * (double)w->C_f[nu * nmo + o + a];
                            const double gap = w->eps[o + a] - w->eps[i];
                            if (gap > _EPR_GAP_CUT)
                                dg += (lm * lm) / gap;
                        }
                    spec->epr_dg[c] = -1e6 * alpha2 * zeff * dg;
                }
                free(l_ao);
            }
            free(env);
        }
    }
    gdft_arena_free(amark);
    return 0;
}
