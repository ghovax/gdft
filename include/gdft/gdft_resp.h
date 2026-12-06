/* Response, excited-state, relativistic spin-orbit, spectroscopy, and solvation APIs. */
#pragma once
#include "../gdft_drv.h"
#include "gdft_pcm.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Analytic TDDFT/TDA excited-state Hessian (src/drv/td/hess.c). */
int gdft_td_hess_analytic(const void *wfn, const gdft_job *job, const void *mol, const void *grid,
    gdft_freq *freq);

/* Analytic TDDFT/TDA non-adiabatic derivative coupling vector (src/drv/td/grad.c). */
int gdft_td_nacv(const gdft_job *job, int state_i, int state_j, int paired, double *nac_vec, double *de_ij);

/* G0W0 quasiparticle energies and Bethe-Salpeter Equation optical excitations (src/drv/td/gw_bse.c). */
typedef struct {
    int n_omega; /* Gauss-Legendre imaginary frequency points (default 32) */
    int pade_n; /* Thiele Pade points (default 16) */
    int use_cd; /* 1 for exact contour deformation, 0 for Pade AC */
    int bse_nstates; /* number of BSE roots (0 skips BSE) */
    int bse_tda; /* 1 for Tamm-Dancoff BSE, 0 for full Casida BSE */
    int bse_triplet; /* 1 for triplet BSE, 0 for singlet */
    double eta; /* Lorentzian broadening in Ha (default 1e-3) */
    double tol; /* QP fixed-point / Davidson tolerance (default 1e-6) */
} gdft_gw_cfg;

typedef struct {
    int64_t nmo;
    double *qp_e; /* (nmo) quasiparticle energies in Ha */
    double *z_fac; /* (nmo) renormalization factors Z_p */
    double *sig_x; /* (nmo) exact exchange self-energy in Ha */
    double *sig_c; /* (nmo) correlation self-energy Re Sigma_c(E_qp) in Ha */
    double *v_xc; /* (nmo) DFT exchange-correlation expectation value in Ha */
    int bse_n;
    double *bse_e; /* (bse_n) BSE excitation energies in Ha */
    double *bse_osc; /* (bse_n) BSE oscillator strengths */
} gdft_gw_res;

int gdft_g0w0_bse_run(const gdft_job *job, const gdft_gw_cfg *cfg, gdft_gw_res *out);
void gdft_gw_res_free(gdft_gw_res *res);

/* Correlated excited states: ADC(2)-s, ADC(2)-x, ADC(3), RI-CC2, CC3, PNO-ADC(2) (src/drv/td/adc.c). */
enum {
    GDFT_ADC2_S = 0,
    GDFT_ADC2_X = 1,
    GDFT_ADC3 = 2,
    GDFT_RICC2 = 3,
    GDFT_CC3 = 4,
    GDFT_PNO_ADC2 = 5
};

typedef struct {
    int method; /* GDFT_ADC2_S .. GDFT_PNO_ADC2 */
    int nstates; /* number of excited states */
    int triplet; /* 0 singlet, 1 triplet */
    int max_iter; /* max Davidson/secular iterations (default 60) */
    double tol; /* convergence tolerance in Ha (default 1e-6) */
    double pno_tol; /* PNO occupation cutoff for GDFT_PNO_ADC2 (default 1e-7) */
    int cvs_n_core; /* >0 enables CVS-ADC(2) restricting hole space to [0, cvs_n_core) */
} gdft_adc_cfg;

typedef struct {
    int nstates;
    double e_mp2; /* ground-state MP2/CC2 correlation energy in Ha */
    double *exc_e; /* (nstates) excitation energies in Ha */
    double *osc; /* (nstates) oscillator strengths */
} gdft_adc_res;

int gdft_adc_run(const gdft_job *job, const gdft_adc_cfg *cfg, gdft_adc_res *out);
int gdft_adc_grad(const gdft_job *job, const gdft_adc_cfg *cfg, int state, gdft_adc_res *out, double *grad);
void gdft_adc_res_free(gdft_adc_res *res);

/* Real-time TDDFT with Magnus/ETRS propagator and Pade broadband spectrum (src/drv/td/rttd.c). */
typedef struct {
    int kick_axis; /* 0=x, 1=y, 2=z */
    double kick_strength; /* delta-kick amplitude kappa in a.u. (default 1e-4) */
    double dt; /* time step in a.u. (default 0.05) */
    int nsteps; /* number of propagation steps (default 800) */
    double damping; /* exponential damping gamma in a.u. (default 0.004) */
    int pade_order; /* Pade approximant order M (default 80) */
    int n_freq; /* frequency grid points (default 512) */
    double w_min; /* min frequency in Ha (default 0.02) */
    double w_max; /* max frequency in Ha (default 1.50) */
} gdft_rttd_cfg;

typedef struct {
    int nsteps;
    int n_freq;
    double *dip_t; /* (nsteps, 3) time-dependent dipole moment in a.u. */
    double *freq; /* (n_freq) frequency grid in Ha */
    double *spec_fft; /* (n_freq) FFT absorption cross-section */
    double *spec_pade; /* (n_freq) Pade-accelerated absorption cross-section */
    double peak_ev[8]; /* top absorption peak positions in eV */
    int n_peaks;
    double max_idemp_err; /* max ||P'^2 - P'||_F along trajectory */
    double max_trace_err; /* max |2 Tr(P') - N_e| along trajectory */
} gdft_rttd_res;

int gdft_rttd_run(const gdft_job *job, const gdft_rttd_cfg *cfg, gdft_rttd_res *out);
void gdft_rttd_res_free(gdft_rttd_res *res);

/* X2C-SO / AMFI, analytic X2C nuclear derivatives, and SOC-TDDFT (src/drv/rel/x2c.c). */
int gdft_x2c_so_amfi(const gdft_job *job, double *h_sf, double *h_so_xyz);
int gdft_x2c_grad_1e(const gdft_job *job, const double *dens, double *grad);
int gdft_x2c_hess_1e(const gdft_job *job, const double *dens, double *hess);
int gdft_td_soc_run(const gdft_job *job, int n_singlet, int n_triplet, int paired,
    double *soc_cm, double *e_singlet, double *e_triplet);

/* Analytic 2nd hyperpolarizability gamma_{ijkl} via 2nd-order CPHF + (2n+1) rule (src/drv/prop/field_fd.c). */
int gdft_gamma_analytic(const gdft_job *job, double *alpha, double *beta, double *gamma);

/* Ramsey NMR indirect spin-spin J-couplings: FC, SD, PSO, DSO (src/drv/prop/nmr.c). */
typedef struct {
    int natm;
    double *j_tot; /* (natm, natm) total isotropic J in Hz */
    double *j_fc; /* (natm, natm) Fermi-contact J in Hz */
    double *j_sd; /* (natm, natm) spin-dipole J in Hz */
    double *j_pso; /* (natm, natm) paramagnetic spin-orbit J in Hz */
    double *j_dso; /* (natm, natm) diamagnetic spin-orbit J in Hz */
} gdft_nmr_j_res;

int gdft_nmr_j_run(const gdft_job *job, gdft_nmr_j_res *out);
void gdft_nmr_j_res_free(gdft_nmr_j_res *res);

/* Octree FMM-ddCOSMO operator (src/scf/pcm.c) and cLR/ptSS solvated TDDFT (src/drv/solv/solv.c). */
int gdft_ddcosmo_fmm_apply_L(const gdft_ddcosmo_t *ctx, const double *x, int trans, double *y);
int gdft_ddcosmo_fmm_pot(const double *ctrs, const double *chgs, int64_t natm, const double *pts, int64_t npt, int nthreads, double *out);

typedef struct {
    double e_lr; /* linear-response solvated excitation energy in Ha */
    double de_clr; /* cLR non-equilibrium correction in Ha */
    double de_ptss; /* ptSS perturbative state-specific correction in Ha */
    double e_clr; /* e_lr + de_clr */
    double e_ptss; /* e_lr + de_ptss */
} gdft_solv_ex_res;

int gdft_solv_clr_ptss_run(const gdft_job *job, int root, int paired, gdft_solv_ex_res *out);

#ifdef __cplusplus
}
#endif
