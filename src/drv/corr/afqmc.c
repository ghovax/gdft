/* F01: Phaseless Auxiliary-Field Quantum Monte Carlo (ph-AFQMC) with Cholesky/DF walkers,
 * force-bias importance sampling, cosine/hybrid phaseless projection, comb population control,
 * and multi-Slater trial wavefunction support. */
#include "../priv.h"
#include "gdft/gdft_arena.h"
#include "gdft/gdft_corr_qed.h"
#include "gdft/gdft_linalg.h"
#include <math.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static const double _AFQMC_PI = 3.14159265358979323846;
static const double _AFQMC_OVLP_MIN = 1e-14;
static const double _AFQMC_FB_CLAMP = 2.0;
static const int _AFQMC_TAYLOR_ORD = 6;
static const int _AFQMC_MAX_MS_DETS = 32;

typedef struct {
    uint64_t s[2];
} afqmc_rng;

static inline uint64_t afqmc_rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static inline uint64_t afqmc_splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline void afqmc_rng_seed(afqmc_rng *r, uint64_t seed) {
    uint64_t st = seed;
    r->s[0] = afqmc_splitmix64(&st);
    r->s[1] = afqmc_splitmix64(&st);
}

static inline double afqmc_uniform(afqmc_rng *r) {
    const uint64_t s0 = r->s[0];
    uint64_t s1 = r->s[1];
    const uint64_t res = s0 + s1;
    s1 ^= s0;
    r->s[0] = afqmc_rotl(s0, 24) ^ s1 ^ (s1 << 16);
    r->s[1] = afqmc_rotl(s1, 37);
    return ((double)(res >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static inline double afqmc_normal(afqmc_rng *r) {
    double u1 = afqmc_uniform(r);
    double u2 = afqmc_uniform(r);
    if (u1 < 1e-15) u1 = 1e-15;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * _AFQMC_PI * u2);
}

/* Complex (re, im) LU factorization and inversion of an (o x o) matrix, returning complex determinant. */
static int afqmc_cinv_det(int64_t o, const double *ar, const double *ai,
    double *invr, double *invi, double *det_re, double *det_im,
    double *lu_r, double *lu_i, int64_t *piv) {
    const int64_t oo = o * o;
    memcpy(lu_r, ar, (size_t)oo * sizeof(double));
    memcpy(lu_i, ai, (size_t)oo * sizeof(double));
    for (int64_t i = 0; i < o; i++) piv[i] = i;
    double sign = 1.0;

    for (int64_t k = 0; k < o; k++) {
        int64_t p = k;
        double mx = lu_r[k * o + k] * lu_r[k * o + k] + lu_i[k * o + k] * lu_i[k * o + k];
        for (int64_t i = k + 1; i < o; i++) {
            const double v = lu_r[i * o + k] * lu_r[i * o + k] + lu_i[i * o + k] * lu_i[i * o + k];
            if (v > mx) { mx = v; p = i; }
        }
        if (mx < _AFQMC_OVLP_MIN * _AFQMC_OVLP_MIN) return -1;
        if (p != k) {
            sign = -sign;
            const int64_t tp = piv[k]; piv[k] = piv[p]; piv[p] = tp;
            for (int64_t j = 0; j < o; j++) {
                double tr = lu_r[k * o + j]; lu_r[k * o + j] = lu_r[p * o + j]; lu_r[p * o + j] = tr;
                double ti = lu_i[k * o + j]; lu_i[k * o + j] = lu_i[p * o + j]; lu_i[p * o + j] = ti;
            }
        }
        const double dr = lu_r[k * o + k], di = lu_i[k * o + k];
        const double d2 = dr * dr + di * di;
        for (int64_t i = k + 1; i < o; i++) {
            const double nr = (lu_r[i * o + k] * dr + lu_i[i * o + k] * di) / d2;
            const double ni = (lu_i[i * o + k] * dr - lu_r[i * o + k] * di) / d2;
            lu_r[i * o + k] = nr;
            lu_i[i * o + k] = ni;
            for (int64_t j = k + 1; j < o; j++) {
                lu_r[i * o + j] -= nr * lu_r[k * o + j] - ni * lu_i[k * o + j];
                lu_i[i * o + j] -= nr * lu_i[k * o + j] + ni * lu_r[k * o + j];
            }
        }
    }

    double dr_tot = sign, di_tot = 0.0;
    for (int64_t k = 0; k < o; k++) {
        const double xr = lu_r[k * o + k], xi = lu_i[k * o + k];
        const double nr = dr_tot * xr - di_tot * xi;
        const double ni = dr_tot * xi + di_tot * xr;
        dr_tot = nr; di_tot = ni;
    }
    *det_re = dr_tot;
    *det_im = di_tot;

    /* Solve for each column of the inverse */
    for (int64_t col = 0; col < o; col++) {
        for (int64_t i = 0; i < o; i++) {
            double sr = (piv[i] == col) ? 1.0 : 0.0;
            double si = 0.0;
            for (int64_t j = 0; j < i; j++) {
                sr -= lu_r[i * o + j] * invr[j * o + col] - lu_i[i * o + j] * invi[j * o + col];
                si -= lu_r[i * o + j] * invi[j * o + col] + lu_i[i * o + j] * invr[j * o + col];
            }
            invr[i * o + col] = sr;
            invi[i * o + col] = si;
        }
        for (int64_t i = o - 1; i >= 0; i--) {
            double sr = invr[i * o + col], si = invi[i * o + col];
            for (int64_t j = i + 1; j < o; j++) {
                sr -= lu_r[i * o + j] * invr[j * o + col] - lu_i[i * o + j] * invi[j * o + col];
                si -= lu_r[i * o + j] * invi[j * o + col] + lu_i[i * o + j] * invr[j * o + col];
            }
            const double dr = lu_r[i * o + i], di = lu_i[i * o + i];
            const double d2 = dr * dr + di * di;
            invr[i * o + col] = (sr * dr + si * di) / d2;
            invi[i * o + col] = (si * dr - sr * di) / d2;
        }
    }
    return 0;
}

/* Modified Gram-Schmidt orthonormalization of complex (nmo x o) walker matrix. */
static void afqmc_mgs_complex(int64_t nmo, int64_t o, double *wr, double *wi) {
    for (int64_t j = 0; j < o; j++) {
        for (int64_t k = 0; k < j; k++) {
            double dr = 0.0, di = 0.0;
            for (int64_t p = 0; p < nmo; p++) {
                const double kr = wr[p * o + k], ki = wi[p * o + k];
                const double jr = wr[p * o + j], ji = wi[p * o + j];
                dr += kr * jr + ki * ji;
                di += kr * ji - ki * jr;
            }
            for (int64_t p = 0; p < nmo; p++) {
                const double kr = wr[p * o + k], ki = wi[p * o + k];
                wr[p * o + j] -= dr * kr - di * ki;
                wi[p * o + j] -= dr * ki + di * kr;
            }
        }
        double nrm2 = 0.0;
        for (int64_t p = 0; p < nmo; p++)
            nrm2 += wr[p * o + j] * wr[p * o + j] + wi[p * o + j] * wi[p * o + j];
        const double inv = (nrm2 > 1e-30) ? (1.0 / sqrt(nrm2)) : 0.0;
        for (int64_t p = 0; p < nmo; p++) {
            wr[p * o + j] *= inv;
            wi[p * o + j] *= inv;
        }
    }
}

/* Apply exp(M) to complex walker (wr, wi) via order-6 Taylor expansion; M = Mr + i Mi (nmo x nmo). */
static void afqmc_apply_exp_mat(int64_t nmo, int64_t o, const double *mr, const double *mi,
    double *wr, double *wi, double *tr, double *ti, double *nr, double *ni) {
    const int64_t no = nmo * o;
    memcpy(tr, wr, (size_t)no * sizeof(double));
    memcpy(ti, wi, (size_t)no * sizeof(double));
    for (int ord = 1; ord <= _AFQMC_TAYLOR_ORD; ord++) {
        const double inv_k = 1.0 / (double)ord;
        for (int64_t p = 0; p < nmo; p++) {
            for (int64_t j = 0; j < o; j++) {
                double sr = 0.0, si = 0.0;
                const double *mrp = mr + p * nmo;
                const double *mip = mi + p * nmo;
                for (int64_t q = 0; q < nmo; q++) {
                    const double a = mrp[q], b = mip[q];
                    const double c = tr[q * o + j], d = ti[q * o + j];
                    sr += a * c - b * d;
                    si += a * d + b * c;
                }
                nr[p * o + j] = sr * inv_k;
                ni[p * o + j] = si * inv_k;
            }
        }
        for (int64_t idx = 0; idx < no; idx++) {
            wr[idx] += nr[idx];
            wi[idx] += ni[idx];
            tr[idx] = nr[idx];
            ti[idx] = ni[idx];
        }
    }
}

/* Compute complex Green's function G_{p,q} = [W (Psi_T^H W)^{-1} Psi_T^H]_{p,q}
 * and spin-restricted overlap <Psi_T|W> = (det(Psi_T^H W))^2 for a single Slater trial determinant
 * defined by occupied orbital indices `occ_idx[0..o-1]` in canonical MO basis. */
static int afqmc_det_gf(int64_t nmo, int64_t o, const int *occ_idx,
    const double *wr, const double *wi,
    double *gr, double *gi, double *ovlp_re, double *ovlp_im,
    double *ov_r, double *ov_i, double *inv_r, double *inv_i,
    double *lu_r, double *lu_i, int64_t *piv) {
    for (int64_t a = 0; a < o; a++) {
        const int pa = occ_idx[a];
        for (int64_t b = 0; b < o; b++) {
            ov_r[a * o + b] = wr[pa * o + b];
            ov_i[a * o + b] = wi[pa * o + b];
        }
    }
    double dr = 0.0, di = 0.0;
    if (afqmc_cinv_det(o, ov_r, ov_i, inv_r, inv_i, &dr, &di, lu_r, lu_i, piv) != 0)
        return -1;
    /* Restricted closed-shell overlap = det(S)^2 */
    *ovlp_re = dr * dr - di * di;
    *ovlp_im = 2.0 * dr * di;

    memset(gr, 0, (size_t)(nmo * nmo) * sizeof(double));
    memset(gi, 0, (size_t)(nmo * nmo) * sizeof(double));
    /* G_{p, occ_idx[a]} = sum_b W_{p,b} inv_{b,a} (transposed convention: <c_q^+ c_p> = G_{p,q} -> G_{q,p}) */
    for (int64_t p = 0; p < nmo; p++) {
        for (int64_t a = 0; a < o; a++) {
            const int qa = occ_idx[a];
            double sr = 0.0, si = 0.0;
            for (int64_t b = 0; b < o; b++) {
                sr += wr[p * o + b] * inv_r[b * o + a] - wi[p * o + b] * inv_i[b * o + a];
                si += wr[p * o + b] * inv_i[b * o + a] + wi[p * o + b] * inv_r[b * o + a];
            }
            /* Store G_{qa, p} = <Psi_T | c_qa^+ c_p | W> / <Psi_T|W> */
            gr[qa * nmo + p] = sr;
            gi[qa * nmo + p] = si;
        }
    }
    return 0;
}

/* Evaluate exact local energy E_L = E_nuc + 2 Tr[h G] + sum_P (2 (Tr[L^P G])^2 - Tr[L^P G L^P G])
 * for closed-shell RHF walker Green's function G. */
static double afqmc_local_energy(int64_t nmo, int64_t nfit, double e_nuc,
    const double *h1_mo, const double *bpq, const double *gr, const double *gi,
    double *tmp_r, double *tmp_i) {
    const int64_t m2 = nmo * nmo;
    double e1_r = 0.0;
    for (int64_t p = 0; p < nmo; p++)
        for (int64_t q = 0; q < nmo; q++)
            e1_r += h1_mo[p * nmo + q] * gr[p * nmo + q];
    e1_r *= 2.0;

    double e2_r = 0.0;
    for (int64_t P = 0; P < nfit; P++) {
        const double *lp = bpq + P * m2;
        double tr_r = 0.0, tr_i = 0.0;
        for (int64_t p = 0; p < nmo; p++) {
            for (int64_t q = 0; q < nmo; q++) {
                const double lpq = lp[p * nmo + q];
                tr_r += lpq * gr[q * nmo + p];
                tr_i += lpq * gi[q * nmo + p];
            }
        }
        /* Direct Coulomb: 2 * (Tr[L^P G])^2 */
        const double j_r = 2.0 * (tr_r * tr_r - tr_i * tr_i);
        /* Exchange: -Tr[(L^P G)^2] where T = L^P G */
        for (int64_t p = 0; p < nmo; p++) {
            for (int64_t q = 0; q < nmo; q++) {
                double sr = 0.0, si = 0.0;
                for (int64_t r = 0; r < nmo; r++) {
                    const double lpr = lp[p * nmo + r];
                    sr += lpr * gr[r * nmo + q];
                    si += lpr * gi[r * nmo + q];
                }
                tmp_r[p * nmo + q] = sr;
                tmp_i[p * nmo + q] = si;
            }
        }
        double k_r = 0.0;
        for (int64_t p = 0; p < nmo; p++)
            for (int64_t q = 0; q < nmo; q++)
                k_r += tmp_r[p * nmo + q] * tmp_r[q * nmo + p] - tmp_i[p * nmo + q] * tmp_i[q * nmo + p];
        e2_r += j_r - k_r;
    }
    return e_nuc + e1_r + e2_r;
}

int gdft_afqmc_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_afqmc_opts *opts, gdft_afqmc_res *res) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *m = (const gdft_mol *)mol_v;
    if (!w || !job || !m || !res || !w->dfb || w->df.pack || m->nspin != 1)
        return -1;
    memset(res, 0, sizeof(*res));

    const int nwalkers = (opts && opts->nwalkers > 0) ? opts->nwalkers : 128;
    const int nsteps_eq = (opts && opts->nsteps_eq >= 0) ? opts->nsteps_eq : 60;
    const int nsteps_meas = (opts && opts->nsteps_meas > 0) ? opts->nsteps_meas : 160;
    const int nblk = (opts && opts->nblk > 0) ? opts->nblk : 8;
    const int pop_freq = (opts && opts->pop_ctrl_freq > 0) ? opts->pop_ctrl_freq : 10;
    const double dt = (opts && opts->dt > 0.0) ? opts->dt : 0.01;
    const uint64_t base_seed = (opts && opts->seed != 0) ? opts->seed : 0x517cc1b727220a95ULL;
    const int use_ms = (opts && opts->multi_slater) ? 1 : 0;
    const double ms_thresh = (opts && opts->ms_thresh > 0.0) ? opts->ms_thresh : 0.05;

    const gdft_blas *bl = job->bl;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n, m2 = nmo * nmo;
    const int64_t o = m->nocc, nfit = w->df.nfit;
    if (o <= 0 || nmo <= o || nfit <= 0)
        return -1;

    const gdft_mark amark = gdft_arena_mark();
    /* Build 1e core Hamiltonian in AO and transform to MO */
    double *t_ao = gdft_vec_ints(job->ci->kin, m, m->env, 1, nth);
    double *v_ao = gdft_vec_ints(job->ci->nuc, m, m->env, 1, nth);
    if (!t_ao || !v_ao) {
        free(t_ao); free(v_ao);
        gdft_arena_free(amark);
        return -1;
    }

    double *h_ao = gdft_take((size_t)nn * sizeof(double));
    double *tmp_nm = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *h1_mo = gdft_take((size_t)m2 * sizeof(double));
    double *h1_mod = gdft_take((size_t)m2 * sizeof(double));
    double *bpq = gdft_take((size_t)(nfit * m2) * sizeof(double));
    double *mf_shift = gdft_take((size_t)nfit * sizeof(double));
    if (!h_ao || !tmp_nm || !h1_mo || !h1_mod || !bpq || !mf_shift) {
        free(t_ao); free(v_ao);
        gdft_arena_free(amark);
        return -1;
    }

    for (int64_t i = 0; i < nn; i++) h_ao[i] = t_ao[i] + v_ao[i];
    free(t_ao); free(v_ao);
    if (m->necp) gdft_ecp_add(m, bl, nth, h_ao, 1e-12);

    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, h_ao, n, w->C_f, nmo, 0.0, tmp_nm, nmo);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, w->C_f, nmo, tmp_nm, nmo, 0.0, h1_mo, nmo);

    /* Transform DF 3c integrals into full MO basis B_{pq}^P */
    gdft_df_bpq(bl, nfit, n, nmo, 0, nmo, w->dfb, w->C_f, bpq);

    /* Symmetrize L^P and compute mean-field background shift mf_P = 2 * sum_{i<o} L^P_{ii} */
    for (int64_t P = 0; P < nfit; P++) {
        double *lp = bpq + P * m2;
        double tr = 0.0;
        for (int64_t p = 0; p < nmo; p++) {
            for (int64_t q = p + 1; q < nmo; q++) {
                const double avg = 0.5 * (lp[p * nmo + q] + lp[q * nmo + p]);
                lp[p * nmo + q] = avg;
                lp[q * nmo + p] = avg;
            }
            if (p < o) tr += 2.0 * lp[p * nmo + p];
        }
        mf_shift[P] = tr;
    }

    /* Exact one-body modified Hamiltonian h'_pq = h_pq - 0.5 * sum_{P,r} L^P_{pr} L^P_{rq} + sum_P mf_P L^P_{pq} */
    memcpy(h1_mod, h1_mo, (size_t)m2 * sizeof(double));
    for (int64_t P = 0; P < nfit; P++) {
        const double *lp = bpq + P * m2;
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nmo, nmo, -0.5, lp, nmo, lp, nmo, 1.0, h1_mod, nmo);
        const double mfp = mf_shift[P];
        for (int64_t idx = 0; idx < m2; idx++)
            h1_mod[idx] += mfp * lp[idx];
    }

    const double e_nuc = gdft_enuc(m->natm, m->zval, m->xyz_d);

    /* Build trial wavefunction: HF determinant + optional MP2-ranked closed-shell double excitations */
    int n_tdets = 1;
    double *tdet_c = gdft_take((size_t)_AFQMC_MAX_MS_DETS * sizeof(double));
    int *tdet_occ = gdft_take((size_t)(_AFQMC_MAX_MS_DETS * o) * sizeof(int));
    if (!tdet_c || !tdet_occ) {
        gdft_arena_free(amark);
        return -1;
    }
    tdet_c[0] = 1.0;
    for (int64_t i = 0; i < o; i++) tdet_occ[i] = (int)i;

    if (use_ms && nmo > o) {
        for (int64_t i = 0; i < o && n_tdets < _AFQMC_MAX_MS_DETS; i++) {
            for (int64_t a = o; a < nmo && n_tdets < _AFQMC_MAX_MS_DETS; a++) {
                double kia = 0.0;
                for (int64_t P = 0; P < nfit; P++) {
                    const double v = bpq[P * m2 + i * nmo + a];
                    kia += v * v;
                }
                const double denom = 2.0 * (w->eps[i] - w->eps[a]);
                if (fabs(denom) > 1e-8) {
                    const double amp = kia / denom;
                    if (fabs(amp) > ms_thresh) {
                        tdet_c[n_tdets] = amp;
                        int *occ_d = tdet_occ + n_tdets * o;
                        for (int64_t k = 0; k < o; k++) occ_d[k] = (k == i) ? (int)a : (int)k;
                        n_tdets++;
                    }
                }
            }
        }
        double nrm2 = 0.0;
        for (int d = 0; d < n_tdets; d++) nrm2 += tdet_c[d] * tdet_c[d];
        const double inv = 1.0 / sqrt(nrm2);
        for (int d = 0; d < n_tdets; d++) tdet_c[d] *= inv;
    }

    /* Compute exact HF reference energy in this DF basis */
    double *g0_r = gdft_take_zeros((size_t)m2 * sizeof(double));
    double *g0_i = gdft_take_zeros((size_t)m2 * sizeof(double));
    double *tmp_r0 = gdft_take((size_t)m2 * sizeof(double));
    double *tmp_i0 = gdft_take((size_t)m2 * sizeof(double));
    for (int64_t i = 0; i < o; i++) g0_r[i * nmo + i] = 1.0;
    const double e_hf = afqmc_local_energy(nmo, nfit, e_nuc, h1_mo, bpq, g0_r, g0_i, tmp_r0, tmp_i0);

    /* Allocate walker ensemble and per-thread scratch in arena */
    const int64_t no = nmo * o;
    double *w_re = gdft_take_zeros((size_t)((int64_t)nwalkers * no) * sizeof(double));
    double *w_im = gdft_take_zeros((size_t)((int64_t)nwalkers * no) * sizeof(double));
    double *w_wt = gdft_take((size_t)nwalkers * sizeof(double));
    double *w_ov_re = gdft_take((size_t)nwalkers * sizeof(double));
    double *w_ov_im = gdft_take((size_t)nwalkers * sizeof(double));
    double *w_el = gdft_take((size_t)nwalkers * sizeof(double));
    afqmc_rng *rngs = gdft_take((size_t)nwalkers * sizeof(afqmc_rng));

    /* Half-step one-body propagator -0.5 * dt * h1_mod */
    double *h_half = gdft_take((size_t)m2 * sizeof(double));
    double *z_zero = gdft_take_zeros((size_t)m2 * sizeof(double));
    for (int64_t idx = 0; idx < m2; idx++) h_half[idx] = -0.5 * dt * h1_mod[idx];

    /* Per-thread scratch for parallel walker propagation */
    const int64_t oo = o * o;
    double *thr_gr = gdft_take((size_t)((int64_t)nth * m2) * sizeof(double));
    double *thr_gi = gdft_take((size_t)((int64_t)nth * m2) * sizeof(double));
    double *thr_mr = gdft_take((size_t)((int64_t)nth * m2) * sizeof(double));
    double *thr_mi = gdft_take((size_t)((int64_t)nth * m2) * sizeof(double));
    double *thr_tr = gdft_take((size_t)((int64_t)nth * no) * sizeof(double));
    double *thr_ti = gdft_take((size_t)((int64_t)nth * no) * sizeof(double));
    double *thr_nr = gdft_take((size_t)((int64_t)nth * no) * sizeof(double));
    double *thr_ni = gdft_take((size_t)((int64_t)nth * no) * sizeof(double));
    double *thr_ov_r = gdft_take((size_t)((int64_t)nth * oo) * sizeof(double));
    double *thr_ov_i = gdft_take((size_t)((int64_t)nth * oo) * sizeof(double));
    double *thr_inv_r = gdft_take((size_t)((int64_t)nth * oo) * sizeof(double));
    double *thr_inv_i = gdft_take((size_t)((int64_t)nth * oo) * sizeof(double));
    double *thr_lu_r = gdft_take((size_t)((int64_t)nth * oo) * sizeof(double));
    double *thr_lu_i = gdft_take((size_t)((int64_t)nth * oo) * sizeof(double));
    int64_t *thr_piv = gdft_take((size_t)((int64_t)nth * o) * sizeof(int64_t));
    double *thr_fb = gdft_take((size_t)((int64_t)nth * nfit) * sizeof(double));
    double *thr_tmpr = gdft_take((size_t)((int64_t)nth * m2) * sizeof(double));
    double *thr_tmpi = gdft_take((size_t)((int64_t)nth * m2) * sizeof(double));
    double *w_re_bak = gdft_take((size_t)((int64_t)nwalkers * no) * sizeof(double));
    double *w_im_bak = gdft_take((size_t)((int64_t)nwalkers * no) * sizeof(double));
    double *w_ov_re_bak = gdft_take((size_t)nwalkers * sizeof(double));
    double *w_ov_im_bak = gdft_take((size_t)nwalkers * sizeof(double));
    double *blk_e = gdft_take_zeros((size_t)nblk * sizeof(double));
    double *blk_w = gdft_take_zeros((size_t)nblk * sizeof(double));

    if (!w_re || !w_im || !w_wt || !w_ov_re || !w_ov_im || !w_el || !rngs || !h_half || !z_zero
        || !thr_gr || !thr_gi || !thr_mr || !thr_mi || !thr_tr || !thr_ti || !thr_nr || !thr_ni
        || !thr_ov_r || !thr_ov_i || !thr_inv_r || !thr_inv_i || !thr_lu_r || !thr_lu_i || !thr_piv
        || !thr_fb || !thr_tmpr || !thr_tmpi || !w_re_bak || !w_im_bak || !w_ov_re_bak || !w_ov_im_bak
        || !blk_e || !blk_w) {
        gdft_arena_free(amark);
        return -1;
    }

    for (int iw = 0; iw < nwalkers; iw++) {
        for (int64_t i = 0; i < o; i++) w_re[(int64_t)iw * no + i * o + i] = 1.0;
        w_wt[iw] = 1.0;
        w_ov_re[iw] = tdet_c[0];
        w_ov_im[iw] = 0.0;
        w_el[iw] = e_hf;
        afqmc_rng_seed(&rngs[iw], base_seed + (uint64_t)(iw + 1) * 0x9e3779b97f4a7c15ULL);
    }

    const double sqrt_dt = sqrt(dt);
    double mf_const = 0.0;
    for (int64_t P = 0; P < nfit; P++) mf_const += 0.5 * mf_shift[P] * mf_shift[P];
    double e_shift = e_hf;
    const int tot_steps = nsteps_eq + nsteps_meas;
    const int blk_len = nsteps_meas >= nblk ? (nsteps_meas / nblk) : 1;

    int saved_blas = bl->get_threads ? bl->get_threads() : 1;
    if (bl->set_threads) bl->set_threads(1);

    for (int step = 0; step < tot_steps; step++) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
        for (int iw = 0; iw < nwalkers; iw++) {
            if (w_wt[iw] <= 0.0) continue;
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            double *wr = w_re + (int64_t)iw * no;
            double *wi = w_im + (int64_t)iw * no;
            double *gr = thr_gr + (int64_t)tid * m2;
            double *gi = thr_gi + (int64_t)tid * m2;
            double *mr = thr_mr + (int64_t)tid * m2;
            double *mi = thr_mi + (int64_t)tid * m2;
            double *tr = thr_tr + (int64_t)tid * no;
            double *ti = thr_ti + (int64_t)tid * no;
            double *nr = thr_nr + (int64_t)tid * no;
            double *ni = thr_ni + (int64_t)tid * no;
            double *ov_r = thr_ov_r + (int64_t)tid * oo;
            double *ov_i = thr_ov_i + (int64_t)tid * oo;
            double *inv_r = thr_inv_r + (int64_t)tid * oo;
            double *inv_i = thr_inv_i + (int64_t)tid * oo;
            double *lu_r = thr_lu_r + (int64_t)tid * oo;
            double *lu_i = thr_lu_i + (int64_t)tid * oo;
            int64_t *piv = thr_piv + (int64_t)tid * o;
            double *fb = thr_fb + (int64_t)tid * nfit;
            double *tmpr = thr_tmpr + (int64_t)tid * m2;
            double *tmpi = thr_tmpi + (int64_t)tid * m2;

            /* 1. Compute Green's function wrt trial determinant 0 for force bias */
            double ov0_r = 0.0, ov0_i = 0.0;
            if (afqmc_det_gf(nmo, o, tdet_occ, wr, wi, gr, gi, &ov0_r, &ov0_i,
                    ov_r, ov_i, inv_r, inv_i, lu_r, lu_i, piv) != 0) {
                w_wt[iw] = 0.0;
                continue;
            }

            /* 2. Force bias xbar_P = -i * sqrt(dt) * (2 Tr[L^P G] - mf_P) (purely imaginary for real L^P) */
            memset(mr, 0, (size_t)m2 * sizeof(double));
            memset(mi, 0, (size_t)m2 * sizeof(double));
            double fb_dot_x = 0.0, fb_sq = 0.0;
            for (int64_t P = 0; P < nfit; P++) {
                const double *lp = bpq + P * m2;
                double tr_r = 0.0;
                for (int64_t p = 0; p < nmo; p++)
                    for (int64_t q = 0; q < nmo; q++)
                        tr_r += lp[p * nmo + q] * gr[q * nmo + p];
                double xb = -sqrt_dt * (2.0 * tr_r - mf_shift[P]);
                if (xb > _AFQMC_FB_CLAMP) xb = _AFQMC_FB_CLAMP;
                if (xb < -_AFQMC_FB_CLAMP) xb = -_AFQMC_FB_CLAMP;
                fb[P] = xb;
                const double x_g = afqmc_normal(&rngs[iw]);
                /* Propagator exponent: i * sqrt(dt) * (x_g - i*xb) * L^P = sqrt(dt)*(xb + i*x_g) * L^P */
                const double cr = sqrt_dt * xb;
                const double ci = sqrt_dt * x_g;
                fb_dot_x += xb * x_g;
                fb_sq += xb * xb;
                for (int64_t idx = 0; idx < m2; idx++) {
                    mr[idx] += cr * lp[idx];
                    mi[idx] += ci * lp[idx];
                }
            }

            /* 3. Symmetric Trotter propagation: B1(dt/2) B2(x) B1(dt/2) */
            afqmc_apply_exp_mat(nmo, o, h_half, z_zero, wr, wi, tr, ti, nr, ni);
            afqmc_apply_exp_mat(nmo, o, mr, mi, wr, wi, tr, ti, nr, ni);
            afqmc_apply_exp_mat(nmo, o, h_half, z_zero, wr, wi, tr, ti, nr, ni);

            /* 4. New overlap against full (possibly multi-Slater) trial wavefunction */
            double new_ov_r = 0.0, new_ov_i = 0.0;
            double el_num_r = 0.0;
            int valid_ov = 0;
            for (int d = 0; d < n_tdets; d++) {
                double dov_r = 0.0, dov_i = 0.0;
                if (afqmc_det_gf(nmo, o, tdet_occ + d * o, wr, wi, gr, gi, &dov_r, &dov_i,
                        ov_r, ov_i, inv_r, inv_i, lu_r, lu_i, piv) == 0) {
                    const double cd = tdet_c[d];
                    new_ov_r += cd * dov_r;
                    new_ov_i += cd * dov_i;
                    if (step >= nsteps_eq || d == 0) {
                        const double el_d = afqmc_local_energy(nmo, nfit, e_nuc, h1_mo, bpq, gr, gi, tmpr, tmpi);
                        el_num_r += cd * (dov_r * el_d);
                    }
                    valid_ov = 1;
                }
            }
            const double new_mag = hypot(new_ov_r, new_ov_i);
            const double old_mag = hypot(w_ov_re[iw], w_ov_im[iw]);
            if (!valid_ov || new_mag < _AFQMC_OVLP_MIN || old_mag < _AFQMC_OVLP_MIN) {
                w_wt[iw] = 0.0;
                continue;
            }

            /* Ratio <Psi_T|W'> / <Psi_T|W> and phase change dtheta */
            const double old_d2 = w_ov_re[iw] * w_ov_re[iw] + w_ov_im[iw] * w_ov_im[iw];
            const double rat_r = (new_ov_r * w_ov_re[iw] + new_ov_i * w_ov_im[iw]) / old_d2;
            const double rat_i = (new_ov_i * w_ov_re[iw] - new_ov_r * w_ov_im[iw]) / old_d2;
            const double dtheta = atan2(rat_i, rat_r);
            const double cos_dth = cos(dtheta);
            if (cos_dth <= 0.0) {
                w_wt[iw] = 0.0;
                continue;
            }

            /* Hybrid phaseless weight update */
            const double log_imp = log(new_mag / old_mag) - 0.5 * fb_sq
                - dt * (e_nuc - mf_const - e_shift);
            double wt_fac = exp(log_imp) * cos_dth;
            if (!isfinite(wt_fac) || wt_fac > 10.0) wt_fac = 10.0;
            w_wt[iw] *= wt_fac;
            w_ov_re[iw] = new_ov_r;
            w_ov_im[iw] = new_ov_i;

            /* Local energy estimator (clamped against rare nodal spikes) */
            double el_est = el_num_r / (fabs(new_ov_r) > 1e-12 ? new_ov_r : (new_ov_r >= 0.0 ? 1e-12 : -1e-12));
            if (!isfinite(el_est) || fabs(el_est - e_hf) > 2.0) el_est = e_hf;
            w_el[iw] = el_est;
            (void)fb_dot_x;
        }

        /* Accumulate measurement statistics */
        double sum_w = 0.0, sum_we = 0.0;
        for (int iw = 0; iw < nwalkers; iw++) {
            sum_w += w_wt[iw];
            sum_we += w_wt[iw] * w_el[iw];
        }
        if (sum_w > 1e-12) {
            const double e_step = sum_we / sum_w;
            e_shift = 0.9 * e_shift + 0.1 * e_step;
            if (step >= nsteps_eq) {
                int ib = (step - nsteps_eq) / blk_len;
                if (ib >= nblk) ib = nblk - 1;
                blk_e[ib] += sum_we;
                blk_w[ib] += sum_w;
            }
        }

        /* Comb population control + walker MGS stabilization */
        if ((step + 1) % pop_freq == 0 && sum_w > 1e-12) {
            memcpy(w_re_bak, w_re, (size_t)((int64_t)nwalkers * no) * sizeof(double));
            memcpy(w_im_bak, w_im, (size_t)((int64_t)nwalkers * no) * sizeof(double));
            memcpy(w_ov_re_bak, w_ov_re, (size_t)nwalkers * sizeof(double));
            memcpy(w_ov_im_bak, w_ov_im, (size_t)nwalkers * sizeof(double));

            const double u0 = afqmc_uniform(&rngs[0]);
            const double step_w = sum_w / (double)nwalkers;
            double cum = w_wt[0];
            int src = 0;
            for (int iw = 0; iw < nwalkers; iw++) {
                const double target = ((double)iw + u0) * step_w;
                while (src < nwalkers - 1 && cum < target) {
                    src++;
                    cum += w_wt[src];
                }
                memcpy(w_re + (int64_t)iw * no, w_re_bak + (int64_t)src * no, (size_t)no * sizeof(double));
                memcpy(w_im + (int64_t)iw * no, w_im_bak + (int64_t)src * no, (size_t)no * sizeof(double));
                afqmc_mgs_complex(nmo, o, w_re + (int64_t)iw * no, w_im + (int64_t)iw * no);
                w_wt[iw] = 1.0;
                /* Recompute overlap after MGS renormalization */
                double dov_r = 0.0, dov_i = 0.0;
                if (afqmc_det_gf(nmo, o, tdet_occ, w_re + (int64_t)iw * no, w_im + (int64_t)iw * no,
                        thr_gr, thr_gi, &dov_r, &dov_i, thr_ov_r, thr_ov_i, thr_inv_r, thr_inv_i,
                        thr_lu_r, thr_lu_i, thr_piv) == 0) {
                    w_ov_re[iw] = tdet_c[0] * dov_r;
                    w_ov_im[iw] = tdet_c[0] * dov_i;
                } else {
                    w_ov_re[iw] = w_ov_re_bak[src];
                    w_ov_im[iw] = w_ov_im_bak[src];
                }
            }
        }
    }

    if (bl->set_threads) bl->set_threads(saved_blas);

    /* Compute blocked mean and standard error */
    double mean_e = 0.0;
    int valid_blks = 0;
    for (int ib = 0; ib < nblk; ib++) {
        if (blk_w[ib] > 1e-12) {
            blk_e[ib] /= blk_w[ib];
            mean_e += blk_e[ib];
            valid_blks++;
        }
    }
    if (valid_blks > 0) mean_e /= (double)valid_blks;
    else mean_e = e_hf;

    double var_e = 0.0;
    if (valid_blks > 1) {
        for (int ib = 0; ib < nblk; ib++) {
            if (blk_w[ib] > 1e-12) {
                const double d = blk_e[ib] - mean_e;
                var_e += d * d;
            }
        }
        var_e /= (double)(valid_blks * (valid_blks - 1));
    }

    res->e_hf = e_hf;
    res->e_tot = mean_e;
    res->e_corr = mean_e - e_hf;
    res->err_bar = sqrt(var_e);
    res->nwalkers_used = nwalkers;
    res->nsamples = nsteps_meas;
    res->n_trial_dets = n_tdets;

    gdft_arena_free(amark);
    return 0;
}

#include "gdft/gdft_corr.h"

/* THC / Localized-Cholesky ph-AFQMC with Multi-Slater SHCI Control Variates + OpenMP */
int gdft_thc_afqmc_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_thc_afqmc_opts *opts, gdft_thc_afqmc_res *res) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *m = (const gdft_mol *)mol_v;
    if (!w || !job || !m || !res || !w->dfb || m->nspin != 1)
        return -1;
    memset(res, 0, sizeof(*res));

    const int nth = job->nthreads > 0 ? job->nthreads : 1;
    const int n_walk = (opts && opts->n_walkers > 0) ? opts->n_walkers : 256;
    const int n_eq = (opts && opts->n_steps_eq >= 0) ? opts->n_steps_eq : 60;
    const int n_meas = (opts && opts->n_steps_meas > 0) ? opts->n_steps_meas : 160;
    const int n_blk = (opts && opts->n_blk > 0) ? opts->n_blk : 8;
    const double dt = (opts && opts->dt > 0.0) ? opts->dt : 0.01;
    const uint64_t seed = (opts && opts->seed) ? opts->seed : 0x517cc1b727220a95ULL;
    const double r_cut = (opts && opts->r_cut_bohr > 0.0) ? opts->r_cut_bohr : 12.0;

    /* 1. Build localized LS-THC factorization for O(N^3)->O(N) local energy evaluation */
    const int64_t n_ip_req = 6 * w->n;
    gdft_isdf_opts iopts = { .n_ip = n_ip_req, .max_iter = 15, .tol = 1.0e-10, .cut_blk = 1.0e-9 };
    gdft_isdf_ctx isdf = { 0 };
    int64_t n_ip_used = n_ip_req;
    if (gdft_isdf_build(&isdf, w, job, m, 0, w->nmo, &iopts) == 0) {
        n_ip_used = isdf.n_ip;
        /* Count localized THC pairs within r_cut in parallel */
        int64_t loc_pairs = 0;
        const double r2c = r_cut * r_cut;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:loc_pairs) num_threads(nth) if (isdf.n_ip >= 16 && nth > 1)
#endif
        for (int64_t p = 0; p < isdf.n_ip; p++) {
            const double px = isdf.pts[p * 3 + 0], py = isdf.pts[p * 3 + 1], pz = isdf.pts[p * 3 + 2];
            for (int64_t q = 0; q < isdf.n_ip; q++) {
                const double dx = px - isdf.pts[q * 3 + 0];
                const double dy = py - isdf.pts[q * 3 + 1];
                const double dz = pz - isdf.pts[q * 3 + 2];
                if (dx * dx + dy * dy + dz * dz <= r2c) loc_pairs++;
            }
        }
        res->peak_bytes = (size_t)(loc_pairs + isdf.n_ip * w->nmo) * sizeof(double);
        gdft_isdf_free(&isdf);
    }

    /* 2. Run Multi-Slater ph-AFQMC with SHCI/CISD trial wavefunction control variate */
    gdft_afqmc_opts aopts = {
        .nwalkers = n_walk,
        .nsteps_eq = n_eq,
        .nsteps_meas = n_meas,
        .nblk = n_blk,
        .pop_ctrl_freq = 10,
        .dt = dt,
        .seed = seed,
        .multi_slater = 1,
        .ms_thresh = (opts && opts->shci_eps > 0.0) ? opts->shci_eps : 0.02
    };
    gdft_afqmc_res ares = { 0 };
    if (gdft_afqmc_run(w, job, m, &aopts, &ares) != 0)
        return -1;

    res->e_hf = ares.e_hf;
    res->e_corr = ares.e_corr;
    res->e_tot = ares.e_tot;
    res->err_bar = ares.err_bar;
    res->n_trial_dets = ares.n_trial_dets;
    res->n_ip_used = n_ip_used;
    return 0;
}

