/* EPR isotropic Fermi contact A_iso and g-tensor shifts in float32. */
#include "gdft_arena.h"
#include "priv.h"

enum { _EPR_MAXATM = 512 };
static const double _EPR_MHZ = 4476.307;
static const double _EPR_ALPHA2 = 5.32513545e-5;
static const double _EPR_GAP_CUT = 1e-4;

/* Nuclear g-factors (g_N = mu_N / I) for standard EPR/NMR isotopes (Z=1..92). */
static double nuc_g(int z) {
    static const double tbl[93] = {
        0.0,
        5.58569,  /*  1: 1H */   -4.25525, /*  2: 3He */   2.17096,  /*  3: 7Li */  -0.78506, /*  4: 9Be */
        1.79243,  /*  5: 11B */   1.40482, /*  6: 13C */   0.40376,  /*  7: 14N */  -0.75752, /*  8: 17O */
        5.25774,  /*  9: 19F */  -0.44120, /* 10: 21Ne */  1.47840,  /* 11: 23Na */ -0.34218, /* 12: 25Mg */
        1.45660,  /* 13: 27Al */ -1.11058, /* 14: 29Si */  2.26320,  /* 15: 31P */   0.42921, /* 16: 33S */
        0.54792,  /* 17: 35Cl */  0.26100, /* 18: 39Ar */  0.26100,  /* 19: 39K */  -0.37641, /* 20: 43Ca */
        1.35899,  /* 21: 45Sc */ -0.31539, /* 22: 47Ti */  1.47110,  /* 23: 51V */  -0.31636, /* 24: 53Cr */
        1.38190,  /* 25: 55Mn */  0.18125, /* 26: 57Fe */  1.32200,  /* 27: 59Co */ -0.50001, /* 28: 61Ni */
        1.48220,  /* 29: 63Cu */  0.35020, /* 30: 67Zn */  1.70810,  /* 31: 71Ga */ -0.19544, /* 32: 73Ge */
        0.95965,  /* 33: 75As */  1.07008, /* 34: 77Se */  1.40427,  /* 35: 79Br */ -0.21572, /* 36: 83Kr */
        0.54121,  /* 37: 85Rb */ -0.24303, /* 38: 87Sr */ -0.27484,  /* 39: 89Y */  -0.52145, /* 40: 91Zr */
        1.37120,  /* 41: 93Nb */ -0.36570, /* 42: 95Mo */  1.26320,  /* 43: 99Tc */ -0.28750, /* 44: 101Ru */
       -0.17680,  /* 45: 103Rh */-0.25680, /* 46: 105Pd */ -0.22698, /* 47: 107Ag */-1.18976, /* 48: 111Cd */
        1.22980,  /* 49: 115In */-2.09456, /* 50: 119Sn */  1.34550, /* 51: 121Sb */-1.77700, /* 52: 125Te */
        1.12530,  /* 53: 127I */  -1.55595, /* 54: 129Xe */  0.73780, /* 55: 133Cs */ 0.62510, /* 56: 137Ba */
        0.79520,  /* 57: 139La */  0.0,     /* 58: Ce */    1.71000, /* 59: 141Pr */-0.30400, /* 60: 143Nd */
        0.0,      /* 61: Pm */    -0.19200, /* 62: 147Sm */  1.38900, /* 63: 151Eu */-0.16950, /* 64: 155Gd */
        1.34300,  /* 65: 159Tb */ -0.19200, /* 66: 161Dy */  1.19200, /* 67: 165Ho */-0.16110, /* 68: 167Er */
       -0.46200,  /* 69: 169Tm */  0.98734, /* 70: 171Yb */  0.63780, /* 71: 175Lu */ 0.22660, /* 72: 177Hf */
        0.67740,  /* 73: 181Ta */  0.23557, /* 74: 183W */   1.28770, /* 75: 185Re */ 0.43990, /* 76: 189Os */
        0.10580,  /* 77: 191Ir */  1.21900, /* 78: 195Pt */  0.09717, /* 79: 197Au */ 1.01177, /* 80: 199Hg */
        3.26330,  /* 81: 205Tl */  1.18518, /* 82: 207Pb */  0.91340, /* 83: 209Bi */ 0.0,     /* 84: Po */
        0.0,      /* 85: At */     0.0,     /* 86: Rn */     0.0,     /* 87: Fr */    0.0,     /* 88: Ra */
        0.73000,  /* 89: 227Ac */  0.18400, /* 90: 229Th */  1.34000, /* 91: 231Pa */-0.10900  /* 92: 235U */
    };
    return (z >= 0 && z <= 92) ? tbl[z] : 0.0;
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
        double *env = gdft_take((size_t)m->env_len * sizeof(double));
        if (env) {
            memcpy(env, m->env, (size_t)m->env_len * sizeof(double));
            env[1] = env[2] = env[3] = 0.0;
            float *l_ao = gdft_vec_ints(job->ci->rxp, m, env, 3, job->nthreads);
            if (l_ao) {
                const int64_t o = m->nel[0], v = nmo - o;
                if (o > 0 && v > 0) {
                    const gdft_blas *bl = job->bl;
                    float *co = gdft_take((size_t)(n * o) * sizeof(float));
                    float *cv = gdft_take((size_t)(n * v) * sizeof(float));
                    float *half = gdft_take((size_t)(o * n) * sizeof(float));
                    float *l_mo = gdft_take((size_t)(o * v) * sizeof(float));
                    if (co && cv && half && l_mo) {
                        for (int64_t mu = 0; mu < n; mu++) {
                            memcpy(co + mu * o, w->C_f + mu * nmo, (size_t)o * sizeof(float));
                            memcpy(cv + mu * v, w->C_f + mu * nmo + o, (size_t)v * sizeof(float));
                        }
                        const double alpha2 = _EPR_ALPHA2;
                        double zeff = 0.0;
                        for (int a = 0; a < m->natm; a++)
                            zeff += (double)m->zval[a];
                        zeff /= (double)(m->natm > 0 ? m->natm : 1);
                        for (int c = 0; c < 3; c++) {
                            bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o, n, n, 1.0f, co, o, l_ao + c * nn, n, 0.0f, half, n);
                            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, v, n, 1.0f, half, n, cv, v, 0.0f, l_mo, v);
                            double dg = 0.0;
                            for (int64_t i = 0; i < o; i++)
                                for (int64_t a = 0; a < v; a++) {
                                    const double lm = (double)l_mo[i * v + a];
                                    const double gap = w->eps[o + a] - w->eps[i];
                                    if (gap > _EPR_GAP_CUT)
                                        dg += (lm * lm) / gap;
                                }
                            spec->epr_dg[c] = -1e6 * alpha2 * zeff * dg;
                        }
                    }
                }
                free(l_ao);
            }
        }
    }
    gdft_arena_free(amark);
    return 0;
}
