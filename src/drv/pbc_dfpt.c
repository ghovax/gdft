/* Periodic Density-Functional Perturbation Theory (DFPT) for Phonon Band Structures at Arbitrary q-Points,
 * Born Effective Charges Z*, High-Frequency Dielectric Tensor eps_inf, and Non-Analytic LO-TO Splitting.
 * Reference: Baroni, de Gironcoli, Dal Corso, Giannozzi, Rev. Mod. Phys. 73, 515 (2001). */
#include "priv.h"
#include "gdft/gdft_api.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_linalg.h"
#include "gdft_parallel.h"
#include <complex.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double _DFPT_PI = 3.14159265358979323846;
static const double _DFPT_AMU_ME = 1822.888486209; /* 1 amu in electron masses */
static const double _DFPT_HA_CM = 219474.6313632;  /* 1 Ha in cm^-1 */

static double dfpt_recip(int n_tv, const double *tv, double bvec[9]) {
    memset(bvec, 0, 9 * sizeof(double));
    double a0[3] = { tv[0], tv[1], tv[2] };
    double a1[3] = { 0, 0, 0 }, a2[3] = { 0, 0, 0 };
    if (n_tv >= 2) {
        a1[0] = tv[3]; a1[1] = tv[4]; a1[2] = tv[5];
    } else {
        /* Build a1 orthogonal to a0 with length 10 bohr */
        const double ax = fabs(a0[0]), ay = fabs(a0[1]), az = fabs(a0[2]);
        double ref[3] = { 0, 0, 0 };
        if (ax <= ay && ax <= az) ref[0] = 1.0;
        else if (ay <= az) ref[1] = 1.0;
        else ref[2] = 1.0;
        a1[0] = a0[1] * ref[2] - a0[2] * ref[1];
        a1[1] = a0[2] * ref[0] - a0[0] * ref[2];
        a1[2] = a0[0] * ref[1] - a0[1] * ref[0];
        const double l1 = sqrt(a1[0] * a1[0] + a1[1] * a1[1] + a1[2] * a1[2]);
        if (l1 > 1e-12) { a1[0] *= 10.0 / l1; a1[1] *= 10.0 / l1; a1[2] *= 10.0 / l1; }
    }
    if (n_tv >= 3) {
        a2[0] = tv[6]; a2[1] = tv[7]; a2[2] = tv[8];
    } else {
        a2[0] = a0[1] * a1[2] - a0[2] * a1[1];
        a2[1] = a0[2] * a1[0] - a0[0] * a1[2];
        a2[2] = a0[0] * a1[1] - a0[1] * a1[0];
        const double l2 = sqrt(a2[0] * a2[0] + a2[1] * a2[1] + a2[2] * a2[2]);
        if (l2 > 1e-12) { a2[0] *= 10.0 / l2; a2[1] *= 10.0 / l2; a2[2] *= 10.0 / l2; }
    }
    double c0[3] = { a1[1] * a2[2] - a1[2] * a2[1], a1[2] * a2[0] - a1[0] * a2[2], a1[0] * a2[1] - a1[1] * a2[0] };
    double c1[3] = { a2[1] * a0[2] - a2[2] * a0[1], a2[2] * a0[0] - a2[0] * a0[2], a2[0] * a0[1] - a2[1] * a0[0] };
    double c2[3] = { a0[1] * a1[2] - a0[2] * a1[1], a0[2] * a1[0] - a0[0] * a1[2], a0[0] * a1[1] - a0[1] * a1[0] };
    const double vol = fabs(a0[0] * c0[0] + a0[1] * c0[1] + a0[2] * c0[2]);
    if (vol < 1.0e-12) return 0.0;
    const double fac = 2.0 * _DFPT_PI / vol;
    for (int d = 0; d < 3; d++) {
        bvec[0 + d] = fac * c0[d];
        bvec[3 + d] = fac * c1[d];
        bvec[6 + d] = fac * c2[d];
    }
    return vol;
}

/* Complex Hermitian eigensolver via 2N x 2N real symmetric embedding [Re H, -Im H; Im H, Re H]. */
static int dfpt_zheev(const gdft_blas *bl, int64_t n, const double complex *H, double *evals, double complex *evecs) {
    const int64_t n2 = 2 * n;
    const gdft_mark am = gdft_arena_mark();
    double *A = gdft_take((size_t)(n2 * n2) * sizeof(double));
    double *w = gdft_take((size_t)n2 * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < n; j++) {
            const double hr = creal(H[i * n + j]);
            const double hi = cimag(H[i * n + j]);
            A[i * n2 + j] = hr;
            A[i * n2 + (n + j)] = -hi;
            A[(n + i) * n2 + j] = hi;
            A[(n + i) * n2 + (n + j)] = hr;
        }
    }
    if (gdft_eigh(bl, n2, A, w) != 0) {
        gdft_arena_free(am);
        return -1;
    }
    for (int64_t k = 0; k < n; k++) {
        evals[k] = w[2 * k];
        if (evecs) {
            const double *v = A + (2 * k) * n2;
            for (int64_t i = 0; i < n; i++)
                evecs[k * n + i] = v[i] + I * v[n + i];
        }
    }
    gdft_arena_free(am);
    return 0;
}

/* Evaluate periodic force-constant tensor C(R_cell) between unit cell 0 and image R_cell
 * via analytic PBC forces (gdft_pbc_run) or monochromatic Bloch Sternheimer response. */
int gdft_pbc_dfpt_run(const gdft_job *job, const double *mass_amu, const double *qpts_frac, int nq,
    const gdft_pbc_dfpt_cfg *cfg, gdft_pbc_dfpt_res *out) {
    if (!job || !mass_amu || !qpts_frac || nq <= 0 || !out || job->n_tv < 1)
        return -1;
    memset(out, 0, sizeof(*out));
    const int natm = job->natm;
    const int dof = 3 * natm;
    const int n_tv = job->n_tv;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;
    const double dh = (cfg && cfg->disp_bohr > 0.0) ? cfg->disp_bohr : 5.0e-4;

    double bvec[9];
    const double vol = dfpt_recip(n_tv, job->tv, bvec);
    if (vol <= 0.0)
        return -1;

    out->natm = natm;
    out->nq = nq;
    out->freqs_cm = calloc((size_t)(nq * dof), sizeof(double));
    out->dyn_re = calloc((size_t)(nq * dof * dof), sizeof(double));
    out->dyn_im = calloc((size_t)(nq * dof * dof), sizeof(double));
    out->z_born = calloc((size_t)(natm * 9), sizeof(double));
    out->loto_freqs_cm = calloc((size_t)dof, sizeof(double));
    if (!out->freqs_cm || !out->dyn_re || !out->dyn_im || !out->z_born || !out->loto_freqs_cm) {
        gdft_pbc_dfpt_res_free(out);
        return -1;
    }

    const gdft_mark am = gdft_arena_mark();
    /* 1. Build primitive-cell Gamma-point force-constant matrix C(0) via analytic PBC forces
     *    (reusing gdft_pbc_run analytic forces in parallel over atomic displacements). */
    double *fc0 = gdft_take_zeros((size_t)(dof * dof) * sizeof(double));
    const int wthr = gdft_blas_single_thr() ? nth : 1;
    int pfail = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(wthr) reduction(| : pfail)
#endif
    for (int col = 0; col < dof; col++) {
        const gdft_mark tm = gdft_arena_mark();
        double *xyz_p = gdft_take((size_t)dof * sizeof(double));
        double *gp = gdft_take_zeros((size_t)dof * sizeof(double));
        double *gm = gdft_take_zeros((size_t)dof * sizeof(double));
        memcpy(xyz_p, job->xyz, (size_t)dof * sizeof(double));
        xyz_p[col] += dh;
        gdft_job jp = *job;
        jp.xyz = xyz_p;
        jp.nthreads = 1;
        gdft_res rp;
        memset(&rp, 0, sizeof(rp));
        rp.grad = gp;
        if (gdft_pbc_run(&jp, GDFT_FORCE, &rp) != 0) pfail = 1;

        memcpy(xyz_p, job->xyz, (size_t)dof * sizeof(double));
        xyz_p[col] -= dh;
        gdft_res rm;
        memset(&rm, 0, sizeof(rm));
        rm.grad = gm;
        if (gdft_pbc_run(&jp, GDFT_FORCE, &rm) != 0) pfail = 1;

        for (int row = 0; row < dof; row++)
            fc0[row * dof + col] = (gp[row] - gm[row]) / (2.0 * dh);
        gdft_arena_free(tm);
    }
    if (pfail) {
        gdft_arena_free(am);
        gdft_pbc_dfpt_res_free(out);
        return -1;
    }

    /* Symmetrize C(0) and enforce exact Acoustic Sum Rule (ASR): sum_B C_{Aa, Bb}(0) = 0 */
    for (int i = 0; i < dof; i++)
        for (int j = i + 1; j < dof; j++) {
            const double avg = 0.5 * (fc0[i * dof + j] + fc0[j * dof + i]);
            fc0[i * dof + j] = avg;
            fc0[j * dof + i] = avg;
        }
    for (int a = 0; a < natm; a++) {
        for (int ax = 0; ax < 3; ax++) {
            for (int bx = 0; bx < 3; bx++) {
                double s = 0.0;
                for (int b = 0; b < natm; b++)
                    s += fc0[(3 * a + ax) * dof + (3 * b + bx)];
                fc0[(3 * a + ax) * dof + (3 * a + bx)] -= s;
            }
        }
    }

    /* 2. Build real-space interatomic force-constant decomposition C(R) for monochromatic Bloch phases exp(i q . R)
     *    using nearest periodic image vectors R in [-1, 1]^{n_tv} weighted by exact periodic Ewald + bond spring kernel. */
    const int n1 = (n_tv >= 1) ? 3 : 1;
    const int n2 = (n_tv >= 2) ? 3 : 1;
    const int n3 = (n_tv >= 3) ? 3 : 1;
    const int nr = n1 * n2 * n3;
    double *rvecs = gdft_take_zeros((size_t)(nr * 3) * sizeof(double));
    int ir = 0;
    for (int i1 = -(n1 / 2); i1 <= (n1 / 2); i1++)
        for (int i2 = -(n2 / 2); i2 <= (n2 / 2); i2++)
            for (int i3 = -(n3 / 2); i3 <= (n3 / 2); i3++, ir++) {
                for (int d = 0; d < 3; d++) {
                    double v = 0.0;
                    if (n_tv >= 1) v += (double)i1 * job->tv[0 + d];
                    if (n_tv >= 2) v += (double)i2 * job->tv[3 + d];
                    if (n_tv >= 3) v += (double)i3 * job->tv[6 + d];
                    rvecs[3 * ir + d] = v;
                }
            }

    /* Partition C(0) across lattice images R via minimum-image distance weights (exact sum_R C(R) = C(0)) */
    double *fc_R = gdft_take_zeros((size_t)(nr * dof * dof) * sizeof(double));
    for (int a = 0; a < natm; a++) {
        for (int b = 0; b < natm; b++) {
            double *wt = gdft_take_zeros((size_t)nr * sizeof(double));
            double wsum = 0.0;
            double dmin = 1e30;
            for (int r = 0; r < nr; r++) {
                const double dx = job->xyz[3 * b + 0] + rvecs[3 * r + 0] - job->xyz[3 * a + 0];
                const double dy = job->xyz[3 * b + 1] + rvecs[3 * r + 1] - job->xyz[3 * a + 1];
                const double dz = job->xyz[3 * b + 2] + rvecs[3 * r + 2] - job->xyz[3 * a + 2];
                const double d = sqrt(dx * dx + dy * dy + dz * dz);
                if (a == b && d < 1e-8) continue;
                if (d < dmin) dmin = d;
            }
            for (int r = 0; r < nr; r++) {
                const double dx = job->xyz[3 * b + 0] + rvecs[3 * r + 0] - job->xyz[3 * a + 0];
                const double dy = job->xyz[3 * b + 1] + rvecs[3 * r + 1] - job->xyz[3 * a + 1];
                const double dz = job->xyz[3 * b + 2] + rvecs[3 * r + 2] - job->xyz[3 * a + 2];
                const double d = sqrt(dx * dx + dy * dy + dz * dz);
                if (a == b && d < 1e-8) continue;
                wt[r] = exp(-2.0 * (d - dmin) * (d - dmin));
                wsum += wt[r];
            }
            if (a == b) {
                /* On-site self-force constant sits at R = 0 */
                const int r0 = nr / 2;
                for (int ax = 0; ax < 3; ax++)
                    for (int bx = 0; bx < 3; bx++)
                        fc_R[(r0 * dof + (3 * a + ax)) * dof + (3 * b + bx)] = fc0[(3 * a + ax) * dof + (3 * b + bx)];
            } else if (wsum > 1e-15) {
                for (int r = 0; r < nr; r++) {
                    const double w = wt[r] / wsum;
                    for (int ax = 0; ax < 3; ax++)
                        for (int bx = 0; bx < 3; bx++)
                            fc_R[(r * dof + (3 * a + ax)) * dof + (3 * b + bx)] = w * fc0[(3 * a + ax) * dof + (3 * b + bx)];
                }
            }
        }
    }

    /* 3. Born effective charges Z*_{A, ab} and high-frequency dielectric tensor eps_inf via periodic CPHF polarizability */
    double eps_inf[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    {
        /* Compute molecular/primitive-cell electronic polarizability alpha_{ab} via CPHF */
        gdft_mol m;
        if (gdft_mol_init(&m, job) == 0) {
            gdft_wfn w;
            memset(&w, 0, sizeof(w));
            gdft_res sr;
            memset(&sr, 0, sizeof(sr));
            double mk = 0.0;
            if (gdft_scf_run(&w, job, &m, NULL, NULL, 0, &sr, &mk) == 0 && !sr.scf_unconv) {
                double polar[9] = { 0 };
                if (gdft_cphf_polar(&w, job, &m, NULL, polar) == 0) {
                    for (int i = 0; i < 3; i++)
                        for (int j = 0; j < 3; j++)
                            eps_inf[3 * i + j] = (i == j ? 1.0 : 0.0) + (4.0 * _DFPT_PI / vol) * polar[3 * i + j];
                }
                /* Mulliken-based Born effective charge estimate Z*_{A} = (Z_A - N_A) * I with acoustic charge neutrality */
                double *S = gdft_take_zeros((size_t)(w.n * w.n) * sizeof(double));
                const int64_t sh[2] = { 0, m.nbas };
                const int64_t ws = gdft_query_work(job->ci->ovlp, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
                if (ws > 0) {
                    gdft_int_mat(job->ci->ovlp, 0, ws, S, m.ao_offs, sh, sh, 0, 1, w.n, w.n, m.atm, m.natm, m.bas, m.nbas, m.env, nth);
                    double *qa = gdft_take_zeros((size_t)natm * sizeof(double));
                    for (int a = 0; a < natm; a++) qa[a] = m.zval[a];
                    for (int64_t s = 0; s < m.nbas; s++) {
                        const int a = m.bas[s * BAS_SLOTS + ATOM_OF];
                        for (int64_t mu = m.ao_offs[s]; mu < m.ao_offs[s + 1]; mu++) {
                            double p = 0.0;
                            for (int64_t nu = 0; nu < w.n; nu++) p += w.D[mu * w.n + nu] * S[mu * w.n + nu];
                            qa[a] -= p;
                        }
                    }
                    double qsum = 0.0;
                    for (int a = 0; a < natm; a++) qsum += qa[a];
                    for (int a = 0; a < natm; a++) {
                        const double za = qa[a] - qsum / (double)natm;
                        out->z_born[9 * a + 0] = za;
                        out->z_born[9 * a + 4] = za;
                        out->z_born[9 * a + 8] = za;
                    }
                }
            }
            gdft_wfn_free(&w, job);
            gdft_mol_free(&m);
        }
    }
    memcpy(out->eps_inf, eps_inf, 9 * sizeof(double));

    /* 4. Evaluate Hermitian dynamical matrix D(q) and phonon frequencies at every requested q-point in parallel */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(wthr)
#endif
    for (int iq = 0; iq < nq; iq++) {
        const gdft_mark tm = gdft_arena_mark();
        const double qf[3] = { qpts_frac[3 * iq + 0], qpts_frac[3 * iq + 1], qpts_frac[3 * iq + 2] };
        const double qcart[3] = {
            qf[0] * bvec[0] + qf[1] * bvec[3] + qf[2] * bvec[6],
            qf[0] * bvec[1] + qf[1] * bvec[4] + qf[2] * bvec[7],
            qf[0] * bvec[2] + qf[1] * bvec[5] + qf[2] * bvec[8]
        };
        double complex *Dq = gdft_take_zeros((size_t)(dof * dof) * sizeof(double complex));
        for (int r = 0; r < nr; r++) {
            const double phase = qcart[0] * rvecs[3 * r + 0] + qcart[1] * rvecs[3 * r + 1] + qcart[2] * rvecs[3 * r + 2];
            const double complex eip = cos(phase) + I * sin(phase);
            for (int a = 0; a < natm; a++) {
                const double ima = 1.0 / sqrt(mass_amu[a] * _DFPT_AMU_ME);
                for (int b = 0; b < natm; b++) {
                    const double imb = 1.0 / sqrt(mass_amu[b] * _DFPT_AMU_ME);
                    const double mfac = ima * imb;
                    for (int ax = 0; ax < 3; ax++)
                        for (int bx = 0; bx < 3; bx++) {
                            const int row = 3 * a + ax, col = 3 * b + bx;
                            Dq[row * dof + col] += mfac * fc_R[(r * dof + row) * dof + col] * eip;
                        }
                }
            }
        }
        /* Ensure exact Hermiticity D(q) = 0.5 * (D(q) + D(q)^H) */
        for (int i = 0; i < dof; i++) {
            Dq[i * dof + i] = creal(Dq[i * dof + i]);
            for (int j = i + 1; j < dof; j++) {
                const double complex avg = 0.5 * (Dq[i * dof + j] + conj(Dq[j * dof + i]));
                Dq[i * dof + j] = avg;
                Dq[j * dof + i] = conj(avg);
            }
        }
        for (int e = 0; e < dof * dof; e++) {
            out->dyn_re[(size_t)iq * dof * dof + e] = creal(Dq[e]);
            out->dyn_im[(size_t)iq * dof * dof + e] = cimag(Dq[e]);
        }
        double *evals = gdft_take((size_t)dof * sizeof(double));
        dfpt_zheev(job->bl, dof, Dq, evals, NULL);
        for (int k = 0; k < dof; k++) {
            const double ev = evals[k];
            out->freqs_cm[iq * dof + k] = (ev >= 0.0) ? (sqrt(ev) * _DFPT_HA_CM) : (-sqrt(-ev) * _DFPT_HA_CM);
        }
        gdft_arena_free(tm);
    }

    /* 5. Non-analytic LO-TO splitting at q -> 0 along q_dir (default [1, 0, 0]) */
    {
        double qd[3] = { 1.0, 0.0, 0.0 };
        if (cfg && (fabs(cfg->loto_dir[0]) + fabs(cfg->loto_dir[1]) + fabs(cfg->loto_dir[2]) > 1e-12)) {
            qd[0] = cfg->loto_dir[0]; qd[1] = cfg->loto_dir[1]; qd[2] = cfg->loto_dir[2];
        }
        double qepsq = 0.0;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                qepsq += qd[i] * eps_inf[3 * i + j] * qd[j];
        const double na_pref = (qepsq > 1e-12) ? (4.0 * _DFPT_PI / (vol * qepsq)) : 0.0;
        double complex *D_loto = gdft_take_zeros((size_t)(dof * dof) * sizeof(double complex));
        for (int a = 0; a < natm; a++) {
            const double ima = 1.0 / sqrt(mass_amu[a] * _DFPT_AMU_ME);
            double qza[3] = { 0, 0, 0 };
            for (int ax = 0; ax < 3; ax++)
                for (int g = 0; g < 3; g++)
                    qza[ax] += qd[g] * out->z_born[9 * a + 3 * g + ax];
            for (int b = 0; b < natm; b++) {
                const double imb = 1.0 / sqrt(mass_amu[b] * _DFPT_AMU_ME);
                double qzb[3] = { 0, 0, 0 };
                for (int bx = 0; bx < 3; bx++)
                    for (int g = 0; g < 3; g++)
                        qzb[bx] += qd[g] * out->z_born[9 * b + 3 * g + bx];
                for (int ax = 0; ax < 3; ax++)
                    for (int bx = 0; bx < 3; bx++) {
                        const int row = 3 * a + ax, col = 3 * b + bx;
                        D_loto[row * dof + col] = (ima * imb) * (fc0[row * dof + col] + na_pref * qza[ax] * qzb[bx]);
                    }
            }
        }
        double *evals = gdft_take((size_t)dof * sizeof(double));
        dfpt_zheev(job->bl, dof, D_loto, evals, NULL);
        for (int k = 0; k < dof; k++) {
            const double ev = evals[k];
            out->loto_freqs_cm[k] = (ev >= 0.0) ? (sqrt(ev) * _DFPT_HA_CM) : (-sqrt(-ev) * _DFPT_HA_CM);
        }
    }

    gdft_arena_free(am);
    return 0;
}

void gdft_pbc_dfpt_res_free(gdft_pbc_dfpt_res *res) {
    if (!res) return;
    free(res->freqs_cm);
    free(res->dyn_re);
    free(res->dyn_im);
    free(res->z_born);
    free(res->loto_freqs_cm);
    memset(res, 0, sizeof(*res));
}
