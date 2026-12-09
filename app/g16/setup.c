/* libcint, libxc, BLAS and basis tables of a molecular job. */
#include "cint.h"
#include "cint_funcs.h"
#include "g16.h"
#include "gdft/gdft_gbs.h"
#include "test_blas.h"
#include "xc.h"
#include "xc_funcs.h"
#include <stddef.h>
#include <stdlib.h>
#include <ctype.h>
#include <math.h>
#include <string.h>

extern CINTIntegralFunction int2e_ip1_sph, int2c2e_sph, int3c2e_sph, int2c2e_ip1_sph, int1e_pnucp_sph, int1e_pnucp_cart;
extern CINTIntegralFunction int2e_ip1_cart, int2c2e_cart, int3c2e_cart, int2c2e_ip1_cart;
extern void int2e_ip1_optimizer(CINTOpt **opt, int *atm, int natm, int *bas, int nbas, double *env);
extern void int3c2e_ip1_optimizer(CINTOpt **opt, int *atm, int natm, int *bas, int nbas, double *env);
extern void int3c2e_optimizer(CINTOpt **opt, int *atm, int natm, int *bas, int nbas, double *env);

_Static_assert(ATM_SLOTS == 6 && BAS_SLOTS == 8 && PTR_ENV_START == 20 && PTR_EXP == 5 && PTR_COEFF == 6,
    "libcint layout differs from src/drv/priv.h");
_Static_assert(sizeof(gjf_mod) == sizeof(gdft_mod) && offsetof(gjf_mod, x) == offsetof(gdft_mod, x),
    "gjf_mod must mirror gdft_mod: setup.c casts one to the other");

static const double SCF_TIGHT_ERR = 1e-7;
/* correlated energies and their derivatives are not variational in the orbitals: first order in the SCF error */
static const double SCF_CORR_ERR = 1e-8;
/* the all-electron range of the fitting sets, and the smallest core of a potential beyond it */
enum { FIT_ZMAX = 36,
    FIT_NCORE = 28 };

typedef void cint_opt_fn(CINTOpt **, int *, int, int *, int, double *);

enum { G16_MAX_XC = 4 };

struct g16_func {
    int nxc;
    xc_func_type xc[G16_MAX_XC];
    int64_t kinds[G16_MAX_XC];
    double wts[G16_MAX_XC];
    void *handles[G16_MAX_XC], *fns[G16_MAX_XC];
    /* spin-polarized objects for the second derivatives of excited states */
    int npol;
    xc_func_type pol[G16_MAX_XC];
    double pol_wts[G16_MAX_XC];
    void *pol_handles[G16_MAX_XC], *vxc[G16_MAX_XC], *fxc[G16_MAX_XC], *kxc[G16_MAX_XC];
    int fxc_kind[G16_MAX_XC];
    gdft_func func;
    /* the same functional over spin densities: spin-polarized libxc objects where libxc evaluates it */
    int nup;
    xc_func_type up[G16_MAX_XC];
    void *up_handles[G16_MAX_XC];
    gdft_func ufunc;
};

typedef struct {
    const char *name;
    int level, cnt, builtin;
    int xc_id[G16_MAX_XC], kind[G16_MAX_XC];
    double wt[G16_MAX_XC];
    double hyb_x;
} func_spec_t;

static const func_spec_t FUNC_SPECS[GJF_FUNC_COUNT] = {
    [GJF_HF] = { "HF", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GJF_SVWN5] = { "SVWN5", 0, 2, 0, { XC_LDA_X, XC_LDA_C_VWN }, { GDFT_XC_LDA, GDFT_XC_LDA }, { 1.0, 1.0 }, 0.0 },
    [GJF_PBE] = { "PBEPBE", 1, 2, 1, { 0, 0 }, { GDFT_XC_PBE_X, GDFT_XC_PBE_C }, { 1.0, 1.0 }, 0.0 },
    [GJF_BLYP] = { "BLYP", 1, 2, 0, { XC_GGA_X_B88, XC_GGA_C_LYP }, { GDFT_XC_GGA, GDFT_XC_GGA }, { 1.0, 1.0 }, 0.0 },
    [GJF_BP86] = { "BP86", 1, 2, 0, { XC_GGA_X_B88, XC_GGA_C_P86 }, { GDFT_XC_GGA, GDFT_XC_GGA }, { 1.0, 1.0 }, 0.0 },
    [GJF_OLYP] = { "OLYP", 1, 2, 0, { XC_GGA_X_OPTX, XC_GGA_C_LYP }, { GDFT_XC_GGA, GDFT_XC_GGA }, { 1.0, 1.0 }, 0.0 },
    [GJF_PW91] = { "PW91PW91", 1, 2, 0, { XC_GGA_X_PW91, XC_GGA_C_PW91 }, { GDFT_XC_GGA, GDFT_XC_GGA }, { 1.0, 1.0 }, 0.0 },
    [GJF_B3LYP] = { "B3LYP", 1, 1, 0, { XC_HYB_GGA_XC_B3LYP, 0 }, { GDFT_XC_B3LYP, 0 }, { 1.0, 0.0 }, 0.0 },
    [GJF_PBE0] = { "PBE1PBE", 1, 2, 1, { 0, 0 }, { GDFT_XC_PBE_X, GDFT_XC_PBE_C }, { 0.75, 1.0 }, 0.25 },
    [GJF_B3PW91] = { "B3PW91", 1, 1, 0, { XC_HYB_GGA_XC_B3PW91, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GJF_B3P86] = { "B3P86", 1, 1, 0, { XC_HYB_GGA_XC_B3P86, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GJF_O3LYP] = { "O3LYP", 1, 1, 0, { XC_HYB_GGA_XC_O3LYP, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GJF_BHANDHLYP] = { "BHandHLYP", 1, 1, 0, { XC_HYB_GGA_XC_BHANDHLYP, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GJF_CAM_B3LYP] = { "CAM-B3LYP", 1, 1, 0, { XC_HYB_GGA_XC_CAM_B3LYP, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GJF_WB97XD] = { "wB97XD", 1, 1, 0, { XC_HYB_GGA_XC_WB97X_D, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GJF_B2PLYP] = { "B2PLYP", 1, 2, 0, { XC_GGA_X_B88, XC_GGA_C_LYP }, { GDFT_XC_GGA, GDFT_XC_GGA }, { 0.47, 0.73 }, 0.53 },
    [GJF_B2PLYPD3] = { "B2PLYPD3", 1, 2, 0, { XC_GGA_X_B88, XC_GGA_C_LYP }, { GDFT_XC_GGA, GDFT_XC_GGA }, { 0.47, 0.73 }, 0.53 },
    [GJF_MP2] = { "MP2", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GJF_CCSD] = { "CCSD", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GJF_CCSDT] = { "CCSD(T)", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GJF_CASSCF] = { "CASSCF", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GJF_MRCI] = { "MRCI", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GJF_MP3] = { "MP3", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GJF_MP4] = { "MP4", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GJF_MP4SDQ] = { "MP4(SDQ)", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GJF_CISD] = { "CISD", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GJF_QCISD] = { "QCISD", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GJF_QCISDT] = { "QCISD(T)", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GJF_EOMCCSD] = { "EOMCCSD", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GJF_SACCI] = { "SAC-CI", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GJF_G3] = { "G3", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GJF_G4] = { "G4", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GJF_CBSQB3] = { "CBS-QB3", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GJF_W1U] = { "W1U", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GJF_TPSS] = { "TPSS", 2, 2, 0, { XC_MGGA_X_TPSS, XC_MGGA_C_TPSS }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GJF_SCAN] = { "SCAN", 2, 2, 0, { XC_MGGA_X_SCAN, XC_MGGA_C_SCAN }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GJF_M06L] = { "M06L", 2, 2, 0, { XC_MGGA_X_M06_L, XC_MGGA_C_M06_L }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GJF_TPSSH] = { "TPSSh", 2, 1, 0, { XC_HYB_MGGA_XC_TPSSH, 0 }, { GDFT_XC_MGGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GJF_M06] = { "M06", 2, 2, 0, { XC_HYB_MGGA_X_M06, XC_MGGA_C_M06 }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GJF_M062X] = { "M062X", 2, 2, 0, { XC_HYB_MGGA_X_M06_2X, XC_MGGA_C_M06_2X }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GJF_LC_WPBE] = { "LC-wPBE", 1, 1, 0, { XC_HYB_GGA_XC_LC_WPBE, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GJF_LC_WHPBE] = { "LC-wHPBE", 1, 1, 0, { XC_HYB_GGA_XC_LRC_WPBEH, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GJF_LC_BLYP] = { "LC-BLYP", 1, 1, 0, { XC_HYB_GGA_XC_LC_BLYP, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GJF_HSE06] = { "HSEH1PBE", 1, 1, 0, { XC_HYB_GGA_XC_HSE06, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GJF_B97D] = { "B97D", 1, 1, 0, { XC_GGA_XC_B97_D, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GJF_B97D3] = { "B97D3", 1, 1, 0, { XC_GGA_XC_B97_D, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GJF_MPW1PW91] = { "mPW1PW91", 1, 1, 0, { XC_HYB_GGA_XC_MPW1PW, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GJF_MPW1PBE] = { "mPW1PBE", 1, 1, 0, { XC_HYB_GGA_XC_MPW1PBE, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GJF_MPW1LYP] = { "mPW1LYP", 1, 1, 0, { XC_HYB_GGA_XC_MPW1LYP, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GJF_MPW1K] = { "mPW1K", 1, 1, 0, { XC_HYB_GGA_XC_MPW1K, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GJF_R2SCAN] = { "r2SCAN", 2, 2, 0, { XC_MGGA_X_R2SCAN, XC_MGGA_C_R2SCAN }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GJF_BMK] = { "BMK", 2, 2, 0, { XC_HYB_MGGA_X_BMK, XC_GGA_C_BMK }, { GDFT_XC_MGGA, GDFT_XC_GGA }, { 1.0, 1.0 }, 0.0 },
    [GJF_MN15] = { "MN15", 2, 2, 0, { XC_HYB_MGGA_X_MN15, XC_MGGA_C_MN15 }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GJF_MN15L] = { "MN15L", 2, 2, 0, { XC_MGGA_X_MN15_L, XC_MGGA_C_MN15_L }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GJF_M11] = { "M11", 2, 2, 0, { XC_HYB_MGGA_X_M11, XC_MGGA_C_M11 }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GJF_M11L] = { "M11L", 2, 2, 0, { XC_MGGA_X_M11_L, XC_MGGA_C_M11_L }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GJF_M06HF] = { "M06HF", 2, 2, 0, { XC_HYB_MGGA_X_M06_HF, XC_MGGA_C_M06_HF }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GJF_M05] = { "M05", 2, 2, 0, { XC_HYB_MGGA_X_M05, XC_MGGA_C_M05 }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GJF_M052X] = { "M052X", 2, 2, 0, { XC_HYB_MGGA_X_M05_2X, XC_MGGA_C_M05_2X }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GJF_WB97X] = { "wB97X", 1, 1, 0, { XC_HYB_GGA_XC_WB97X, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GJF_WB97] = { "wB97", 1, 1, 0, { XC_HYB_GGA_XC_WB97, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GJF_X3LYP] = { "X3LYP", 1, 1, 0, { XC_HYB_GGA_XC_X3LYP, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GJF_SOGGA11] = { "SOGGA11", 1, 2, 0, { XC_GGA_X_SOGGA11, XC_GGA_C_SOGGA11 }, { GDFT_XC_GGA, GDFT_XC_GGA }, { 1.0, 1.0 }, 0.0 },
    [GJF_SOGGA11X] = { "SOGGA11X", 1, 2, 0, { XC_HYB_GGA_X_SOGGA11_X, XC_GGA_C_SOGGA11_X }, { GDFT_XC_GGA, GDFT_XC_GGA }, { 1.0, 1.0 }, 0.0 },
    [GJF_PBE0DH] = { "PBE0-DH", 1, 2, 0, { XC_GGA_X_PBE, XC_GGA_C_PBE }, { GDFT_XC_GGA, GDFT_XC_GGA }, { 0.50, 0.875 }, 0.50 },
    [GJF_MPW2PLYP] = { "mPW2PLYP", 1, 2, 0, { XC_GGA_X_MPW91, XC_GGA_C_LYP }, { GDFT_XC_GGA, GDFT_XC_GGA }, { 0.45, 0.75 }, 0.55 },
    [GJF_PM7] = { "PM7", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 0.0 },
    [GJF_PM6] = { "PM6", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 0.0 },
    [GJF_AM1] = { "AM1", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 0.0 },
    [GJF_MNDO] = { "MNDO", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 0.0 },
    [GJF_PM3] = { "PM3", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 0.0 },
    [GJF_ZINDO] = { "ZINDO", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 0.0 },
    [GJF_INDO] = { "INDO", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 0.0 },
    [GJF_CNDO] = { "CNDO", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 0.0 },
    [GJF_DFTB] = { "DFTB", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 0.0 },
    [GJF_DD_SVWN] = { "DD-SVWN", 0, 2, 0, { XC_LDA_X, XC_LDA_C_VWN }, { GDFT_XC_LDA, GDFT_XC_LDA }, { 0.5, 0.7071 }, 0.5 },
    [GJF_DD_BLYP] = { "DD-BLYP", 1, 2, 0, { XC_GGA_X_B88, XC_GGA_C_LYP }, { GDFT_XC_GGA, GDFT_XC_GGA }, { 0.5, 0.7071 }, 0.5 },
    [GJF_DS_SVWN] = { "DS-SVWN", 0, 2, 0, { XC_LDA_X, XC_LDA_C_VWN }, { GDFT_XC_LDA, GDFT_XC_LDA }, { 0.5, 0.7071 }, 0.5 },
    [GJF_DS_EX_VWN] = { "DS-EX-VWN", 0, 1, 0, { XC_LDA_C_VWN, 0 }, { GDFT_XC_LDA, 0 }, { 0.7071, 0.0 }, 1.0 },
    [GJF_DS_EX_LYP] = { "DS-EX-LYP", 1, 1, 0, { XC_GGA_C_LYP, 0 }, { GDFT_XC_GGA, 0 }, { 0.7071, 0.0 }, 1.0 },
    [GJF_DDFT_VWN] = { "DDFT-VWN", 0, 2, 0, { XC_LDA_X, XC_LDA_C_VWN }, { GDFT_XC_LDA, GDFT_XC_LDA }, { 0.1, 0.7071 }, 0.9 },
};

static int xc_kind_lvl(int kind, int fallback) {
    return kind == GDFT_XC_LDA ? 0 : (kind == GDFT_XC_GGA || kind == GDFT_XC_B3LYP) ? 1
                                                                                    : fallback;
}

static void *xc_eval_fn(int level) {
    return level == 0 ? (void *)xc_lda_exc_vxc : level == 1 ? (void *)xc_gga_exc_vxc
                                                            : (void *)xc_mgga_exc_vxc;
}

/* second derivatives follow the first: built-in kernels where gdft has the functional, libxc otherwise */
static int open_unres(g16_func *f, const func_spec_t *sp) {
    if (!sp->builtin) {
        for (int i = 0; i < sp->cnt; i++) {
            if (xc_func_init(&f->up[i], sp->xc_id[i], XC_POLARIZED))
                return -1;
            f->nup = i + 1;
            f->up_handles[i] = &f->up[i];
        }
    }
    f->ufunc = f->func;
    if (f->nup)
        f->ufunc.xc.handle = f->up_handles;
    return 0;
}

static int open_resp(g16_func *f, gjf_func id, const func_spec_t *sp) {
    int cnt = sp->cnt;
    for (int i = 0; i < cnt; i++)
        f->pol_wts[i] = sp->wt[i];
    if (id == GJF_B3LYP && sp->kind[0] == GDFT_XC_B3LYP) {
        cnt = 1, f->fxc_kind[0] = GDFT_XC_B3LYP;
    } else if (sp->builtin) {
        f->fxc_kind[0] = GDFT_XC_PBE_X, f->fxc_kind[1] = GDFT_XC_PBE_C;
    } else {
        for (int i = 0; i < cnt; i++) {
            const int lvl = xc_kind_lvl(sp->kind[i], sp->level);
            if (xc_func_init(&f->pol[i], sp->xc_id[i], XC_POLARIZED))
                return -1;
            f->npol = i + 1;
            f->fxc_kind[i] = lvl == 0 ? GDFT_XC_LDA : (lvl == 1 ? GDFT_XC_GGA : GDFT_XC_MGGA);
            f->pol_handles[i] = &f->pol[i];
            f->vxc[i] = lvl == 0 ? (void *)xc_lda_vxc : (lvl == 1 ? (void *)xc_gga_vxc : (void *)xc_mgga_vxc);
            f->fxc[i] = lvl == 0 ? (void *)xc_lda_fxc : (lvl == 1 ? (void *)xc_gga_fxc : (void *)xc_mgga_fxc);
            if (lvl < 2 && (f->pol[i].info->flags & XC_FLAGS_HAVE_KXC))
                f->kxc[i] = lvl == 0 ? (void *)xc_lda_kxc : (void *)xc_gga_kxc;
        }
    }
    /* the built-in kernels stop at second derivatives: third derivatives come from the libxc twin of each component */
    for (int i = 0; (sp->builtin || (id == GJF_B3LYP && sp->kind[0] == GDFT_XC_B3LYP)) && i < cnt; i++) {
        const int xc_id = id == GJF_B3LYP ? XC_HYB_GGA_XC_B3LYP : (i ? XC_GGA_C_PBE : XC_GGA_X_PBE);
        if (xc_func_init(&f->pol[i], xc_id, XC_POLARIZED))
            return -1;
        f->npol = i + 1;
        f->pol_handles[i] = &f->pol[i];
        if (f->pol[i].info->flags & XC_FLAGS_HAVE_KXC)
            f->kxc[i] = (void *)xc_gga_kxc;
    }
    f->func.fxc = (gdft_xcfxc) { cnt, f->pol_wts, f->fxc_kind, f->pol_handles, f->vxc, f->fxc, f->kxc };
    return 0;
}

/* the same functional definitions the molecular benchmark validates */
static g16_func *func_open_sp(gjf_func id, const func_spec_t *sp) {
    g16_func *f = calloc(1, sizeof(*f));
    if (!f)
        return NULL;
    f->func.is_dft = 1;
    f->func.level = sp->level;
    f->func.hyb_x = sp->hyb_x;
    if (id == GJF_B2PLYP || id == GJF_B2PLYPD3)
        f->func.mp2_wt = 0.27;
    else if (id == GJF_PBE0DH)
        f->func.mp2_wt = 0.125;
    else if (id == GJF_MPW2PLYP)
        f->func.mp2_wt = 0.25;
    for (int i = 0; i < sp->cnt; i++) {
        f->kinds[i] = sp->kind[i];
        f->wts[i] = sp->wt[i];
        if (!sp->builtin) {
            if (xc_func_init(&f->xc[i], sp->xc_id[i], XC_UNPOLARIZED))
                return g16_func_close(f), NULL;
            f->nxc = i + 1;
            f->handles[i] = &f->xc[i];
            f->fns[i] = xc_eval_fn(xc_kind_lvl(sp->kind[i], sp->level));
            if (f->xc[i].info->family & (XC_FAMILY_HYB_GGA | XC_FAMILY_HYB_MGGA)) {
                double om = 0.0, al = 0.0, be = 0.0;
                xc_hyb_cam_coef(&f->xc[i], &om, &al, &be);
                if (om > 0.0)
                    f->func.omega = om, f->func.hyb_x += (double)sp->wt[i] * (al + be), f->func.hyb_lr += (double)sp->wt[i] * (-be);
                else
                    f->func.hyb_x += (double)sp->wt[i] * xc_hyb_exx_coef(&f->xc[i]);
            }
        }
    }
    f->func.xc = (gdft_xcfun) { sp->cnt, f->kinds, f->wts, f->handles, f->fns };
    if (open_resp(f, id, sp) || open_unres(f, sp))
        return g16_func_close(f), NULL;
    return f;
}

g16_func *g16_func_open(gjf_func id) {
    if (id == GJF_HF || (id >= GJF_MP2 && id <= GJF_W1U) || (id >= GJF_PM7 && id <= GJF_DFTB)) {
        g16_func *f = calloc(1, sizeof(*f));
        if (!f)
            return NULL;
        f->func.hyb_x = ((id >= GJF_PM7 && id <= GJF_DFTB)) ? 0.0 : 1.0, f->ufunc = f->func;
        return f;
    }
    return func_open_sp(id, &FUNC_SPECS[id]);
}

/* Overlay 3 custom DFT remix over LDA/GGA/hybrid/double-hybrid bases via IOp(3/76..3/131). */
g16_func *g16_func_open_iop(const gjf_job *in, char *err, size_t cap) {
    if (!in->iop_custom) {
        if (err && cap)
            snprintf(err, cap, "IOp custom functional not set");
        return NULL;
    }
    func_spec_t sp = { 0 };
    if (in->func == GJF_SVWN5) {
        sp.name = "S+HF-VWN";
        sp.level = 0;
        sp.hyb_x = in->iop_hfx + in->iop_sr_hfx;
        if (fabs(in->iop_dfx[0]) > 1e-12)
            sp.xc_id[sp.cnt] = XC_LDA_X, sp.kind[sp.cnt] = GDFT_XC_LDA, sp.wt[sp.cnt] = (double)in->iop_dfx[0], sp.cnt++;
        if (fabs(in->iop_dfx[2]) > 1e-12)
            sp.xc_id[sp.cnt] = XC_LDA_C_VWN, sp.kind[sp.cnt] = GDFT_XC_LDA, sp.wt[sp.cnt] = (double)in->iop_dfx[2], sp.cnt++;
    } else {
        int gx = XC_GGA_X_B88, gc = XC_GGA_C_LYP, lc = XC_LDA_C_VWN_RPA;
        if (in->func == GJF_PBE || in->func == GJF_PBE0 || in->func == GJF_PBE0DH)
            gx = XC_GGA_X_PBE, gc = XC_GGA_C_PBE, lc = XC_LDA_C_PW;
        else if (in->func == GJF_BP86 || in->func == GJF_B3P86)
            gx = XC_GGA_X_B88, gc = XC_GGA_C_P86, lc = XC_LDA_C_VWN;
        else if (in->func == GJF_OLYP || in->func == GJF_O3LYP)
            gx = XC_GGA_X_OPTX, gc = XC_GGA_C_LYP, lc = XC_LDA_C_VWN_RPA;
        else if (in->func == GJF_PW91 || in->func == GJF_B3PW91)
            gx = XC_GGA_X_PW91, gc = XC_GGA_C_PW91, lc = XC_LDA_C_PW;
        else if (in->func == GJF_MPW2PLYP)
            gx = XC_GGA_X_MPW91, gc = XC_GGA_C_LYP, lc = XC_LDA_C_VWN_RPA;
        sp.name = "B+HF-LYP";
        sp.level = 1;
        sp.hyb_x = in->iop_hfx + in->iop_sr_hfx;
        /* LibXC GGA exchange includes Slater; split (P1*P4 - P1*P3)*Slater + (P1*P3)*GGA_X. */
        const double w_lx = in->iop_dfx[0] - in->iop_dfx[1], w_gx = in->iop_dfx[1];
        const double w_lc = in->iop_dfx[2] - in->iop_dfx[3], w_gc = in->iop_dfx[3];
        if (fabs(w_lx) > 1e-12)
            sp.xc_id[sp.cnt] = XC_LDA_X, sp.kind[sp.cnt] = GDFT_XC_LDA, sp.wt[sp.cnt] = (double)w_lx, sp.cnt++;
        if (fabs(w_gx) > 1e-12)
            sp.xc_id[sp.cnt] = gx, sp.kind[sp.cnt] = GDFT_XC_GGA, sp.wt[sp.cnt] = (double)w_gx, sp.cnt++;
        if (fabs(w_lc) > 1e-12)
            sp.xc_id[sp.cnt] = lc, sp.kind[sp.cnt] = GDFT_XC_LDA, sp.wt[sp.cnt] = (double)w_lc, sp.cnt++;
        if (fabs(w_gc) > 1e-12)
            sp.xc_id[sp.cnt] = gc, sp.kind[sp.cnt] = GDFT_XC_GGA, sp.wt[sp.cnt] = (double)w_gc, sp.cnt++;
    }
    if (sp.cnt == 0) {
        /* Pure HF via IOp(3/76=0000010000,3/78=0000000000) */
        g16_func *f = calloc(1, sizeof(*f));
        if (!f)
            return NULL;
        f->func.hyb_x = sp.hyb_x;
        f->func.mp2_wt = in->iop_pt2;
        f->ufunc = f->func;
        return f;
    }
    g16_func *f = func_open_sp(in->func, &sp);
    if (!f) {
        if (err && cap)
            snprintf(err, cap, "cannot initialize custom IOp functional");
        return NULL;
    }
    if (in->iop_omega > 0.0 && (in->iop_sr_hfx > 0.0 || in->iop_lr_hfx > 0.0)) {
        f->func.hyb_lr = in->iop_lr_hfx - in->iop_sr_hfx;
        f->func.omega = in->iop_omega;
        f->ufunc.hyb_lr = f->func.hyb_lr;
        f->ufunc.omega = f->func.omega;
    }
    if (in->iop_pt2 > 0.0) {
        f->func.mp2_wt = in->iop_pt2;
        f->ufunc.mp2_wt = in->iop_pt2;
    }
    return f;
}

void g16_func_close(g16_func *f) {
    if (!f)
        return;
    for (int i = 0; i < f->nxc; i++)
        xc_func_end(&f->xc[i]);
    for (int i = 0; i < f->npol; i++)
        xc_func_end(&f->pol[i]);
    for (int i = 0; i < f->nup; i++)
        xc_func_end(&f->up[i]);
    free(f);
}

const char *g16_func_name(gjf_func id) {
    return (unsigned)id < GJF_FUNC_COUNT ? FUNC_SPECS[id].name : "HF";
}

const gdft_func *g16_func_get(const g16_func *f, int unres) {
    return unres ? &f->ufunc : &f->func;
}

const char *g16_method(gjf_func id, int unres) {
    static char buf[3][GJF_FUNC_COUNT][24];
    const int u = unres == 2 ? 2 : unres != 0;
    static const char *const PFX[3] = { "R", "U", "RO" };
    if ((unsigned)id >= GJF_FUNC_COUNT)
        return u == 2 ? "ROHF" : u ? "UHF"
                                   : "RHF";
    if (!buf[u][id][0])
        snprintf(buf[u][id], sizeof(buf[u][id]), "%s%s", PFX[u], FUNC_SPECS[id].name);
    return buf[u][id];
}

/* method with its spin prefix, naming a custom IOp functional B+HF-LYP as Gaussian does */
const char *g16_method_job(const gjf_job *in, int unres) {
    static char custom[3][16], plain[3][16];
    const int u = unres == 2 ? 2 : unres != 0;
    if (!in->iop_custom)
        return g16_method(in->func, unres);
    static const char *const PFX[3] = { "R", "U", "RO" };
    /* without HF exchange Gaussian names the functional B-LYP rather than B+HF-LYP */
    char *dst = in->iop_hfx > 0.0 ? custom[u] : plain[u];
    if (!dst[0])
        snprintf(dst, sizeof(custom[u]), "%sB%s-LYP", PFX[u], in->iop_hfx > 0.0 ? "+HF" : "");
    return dst;
}

/* a shipped basis set, every element of its file read once per process */
enum { SET_MAXZ = 118 };
typedef struct {
    const char *key, *file, *ecp_file;
    int nelem;
    gdft_elem elems[SET_MAXZ];
    gdft_gbs_eblock eblks[SET_MAXZ];
} libset;

static libset SETS[] = {
    { "sto2g", "sto-2g.gbs", NULL }, { "sto3g", "sto-3g.gbs", NULL }, { "sto3gs", "sto-3gs.gbs", NULL },
    { "sto4g", "sto-4g.gbs", NULL }, { "sto6g", "sto-6g.gbs", NULL },
    { "321g", "3-21g.gbs", NULL }, { "431g", "4-31g.gbs", NULL }, { "621g", "6-21g.gbs", NULL },
    { "631g", "6-31g.gbs", NULL }, { "631pg", "6-31pg.gbs", NULL }, { "631ppg", "6-31ppg.gbs", NULL },
    { "631gs", "6-31gss.gbs", NULL }, { "631gss", "6-31gss.gbs", NULL },
    { "631pgs", "6-31pgs.gbs", NULL }, { "631pgss", "6-31pgss.gbs", NULL },
    { "631ppgs", "6-31ppgs.gbs", NULL }, { "631ppgss", "6-31ppgss.gbs", NULL },
    { "631gdp", "6-31gdp.gbs", NULL }, { "631gdpp", "6-31gdpp.gbs", NULL },
    { "631g2dfp", "6-31g2dfp.gbs", NULL }, { "631g3df3pd", "6-31g3df3pd.gbs", NULL },
    { "6311g", "6-311g.gbs", NULL }, { "6311pg", "6-311pg.gbs", NULL }, { "6311ppg", "6-311ppg.gbs", NULL },
    { "6311gs", "6-311gs.gbs", NULL }, { "6311gss", "6-311gss.gbs", NULL },
    { "6311pgs", "6-311pgs.gbs", NULL }, { "6311pgss", "6-311pgss.gbs", NULL },
    { "6311ppgs", "6-311ppgs.gbs", NULL }, { "6311ppgss", "6-311ppgss.gbs", NULL },
    { "6311pg2dp", "6-311pg2dp.gbs", NULL }, { "6311g2df2pd", "6-311g2df2pd.gbs", NULL },
    { "6311ppg2d2p", "6-311ppg2d2p.gbs", NULL }, { "6311ppg3df3pd", "6-311ppg3df3pd.gbs", NULL },
    { "cbsb7", "cbsb7.gbs", NULL },
    { "sv", "sv.gbs", NULL }, { "svp", "svp.gbs", NULL }, { "tzv", "tzv.gbs", NULL }, { "tzvp", "tzvp.gbs", NULL },
    { "def2sv", "def2sv.gbs", "def2.ecp" }, { "def2svp", "def2svp.gbs", "def2.ecp" }, { "def2svpp", "def2svpp.gbs", "def2.ecp" }, { "def2svpd", "def2svpd.gbs", "def2.ecp" },
    { "def2tzv", "def2tzv.gbs", "def2.ecp" }, { "def2tzvp", "def2tzvp.gbs", "def2.ecp" }, { "def2tzvpd", "def2tzvpd.gbs", "def2.ecp" },
    { "def2tzvpp", "def2tzvpp.gbs", "def2.ecp" }, { "def2tzvppd", "def2tzvppd.gbs", "def2.ecp" },
    { "def2qzv", "def2qzv.gbs", "def2.ecp" }, { "def2qzvp", "def2qzvp.gbs", "def2.ecp" }, { "def2qzvpp", "def2qzvpp.gbs", "def2.ecp" },
    { "def2qzvpd", "def2qzvpd.gbs", "def2.ecp" }, { "def2qzvppd", "def2qzvppd.gbs", "def2.ecp" },
    { "ccpvdz", "cc-pvdz.gbs", NULL }, { "ccpvtz", "cc-pvtz.gbs", NULL }, { "ccpvqz", "cc-pvqz.gbs", NULL },
    { "ccpv5z", "cc-pv5z.gbs", NULL }, { "ccpv6z", "cc-pv6z.gbs", NULL },
    { "augccpvdz", "aug-cc-pvdz.gbs", NULL }, { "augccpvtz", "aug-cc-pvtz.gbs", NULL }, { "augccpvqz", "aug-cc-pvqz.gbs", NULL },
    { "augccpv5z", "aug-cc-pv5z.gbs", NULL }, { "augccpv6z", "aug-cc-pv6z.gbs", NULL },
    { "spaugccpvdz", "spaug-cc-pvdz.gbs", NULL }, { "spaugccpvtz", "spaug-cc-pvtz.gbs", NULL }, { "spaugccpvqz", "spaug-cc-pvqz.gbs", NULL },
    { "daugccpvdz", "daug-cc-pvdz.gbs", NULL }, { "daugccpvtz", "daug-cc-pvtz.gbs", NULL }, { "daugccpvqz", "daug-cc-pvqz.gbs", NULL },
    { "julccpvdz", "jul-cc-pvdz.gbs", NULL }, { "julccpvtz", "jul-cc-pvtz.gbs", NULL }, { "julccpvqz", "jul-cc-pvqz.gbs", NULL },
    { "junccpvdz", "jun-cc-pvdz.gbs", NULL }, { "junccpvtz", "jun-cc-pvtz.gbs", NULL }, { "junccpvqz", "jun-cc-pvqz.gbs", NULL },
    { "mayccpvdz", "may-cc-pvdz.gbs", NULL }, { "mayccpvtz", "may-cc-pvtz.gbs", NULL }, { "mayccpvqz", "may-cc-pvqz.gbs", NULL },
    { "aprccpvdz", "apr-cc-pvdz.gbs", NULL }, { "aprccpvtz", "apr-cc-pvtz.gbs", NULL }, { "aprccpvqz", "apr-cc-pvqz.gbs", NULL },
    { "tjulccpvdz", "tjul-cc-pvdz.gbs", NULL }, { "tjulccpvtz", "tjul-cc-pvtz.gbs", NULL }, { "tjulccpvqz", "tjul-cc-pvqz.gbs", NULL },
    { "tjunccpvdz", "tjun-cc-pvdz.gbs", NULL }, { "tjunccpvtz", "tjun-cc-pvtz.gbs", NULL }, { "tjunccpvqz", "tjun-cc-pvqz.gbs", NULL },
    { "tmayccpvdz", "tmay-cc-pvdz.gbs", NULL }, { "tmayccpvtz", "tmay-cc-pvtz.gbs", NULL }, { "tmayccpvqz", "tmay-cc-pvqz.gbs", NULL },
    { "taprccpvdz", "tapr-cc-pvdz.gbs", NULL }, { "taprccpvtz", "tapr-cc-pvtz.gbs", NULL }, { "taprccpvqz", "tapr-cc-pvqz.gbs", NULL },
    { "d95", "d95.gbs", NULL }, { "d95v", "d95v.gbs", NULL },
    { "shc", "shc.gbs", "shc.ecp" },
    { "cep4g", "cep-4g.gbs", "cep-31g.ecp" }, { "cep31g", "cep-31g.gbs", "cep-31g.ecp" }, { "cep121g", "cep-121g.gbs", "cep-31g.ecp" },
    { "sdd", "sdd.gbs", "sdd.ecp" }, { "sddall", "sddall.gbs", "sddall.ecp" },
    { "lanl2dz", "lanl2dz.gbs", "lanl2dz.ecp" }, { "lanl2mb", "lanl2mb.gbs", "lanl2dz.ecp" },
    { "midix", "midix.gbs", NULL },
    { "eprii", "epr-ii.gbs", NULL }, { "epriii", "epr-iii.gbs", NULL },
    { "ugbs", "ugbs.gbs", NULL },
    { "mtsmall", "mtsmall.gbs", NULL },
    { "dgdzvp", "dgdzvp.gbs", NULL }, { "dgdzvp2", "dgdzvp2.gbs", NULL }, { "dgtzvp", "dgtzvp.gbs", NULL },
    { "jkfit", "def2-universal-jkfit.gbs", NULL },
    { "jfit", "def2-universal-jfit.gbs", NULL },
    { "ccpvdzjkfit", "cc-pvdz-jkfit.gbs", NULL },
    { "ccpvtzjkfit", "cc-pvtz-jkfit.gbs", NULL },
    { "ccpvqzjkfit", "cc-pvqz-jkfit.gbs", NULL },
    { "augccpvdzjkfit", "aug-cc-pvdz-jkfit.gbs", NULL },
    { "augccpvtzjkfit", "aug-cc-pvtz-jkfit.gbs", NULL },
    { "augccpvqzjkfit", "aug-cc-pvqz-jkfit.gbs", NULL },
    { "ccpvdzri", "cc-pvdz-ri.gbs", NULL },
    { "ccpvtzri", "cc-pvtz-ri.gbs", NULL },
    { "ccpvqzri", "cc-pvqz-ri.gbs", NULL },
    { "ccpv5zri", "cc-pv5z-ri.gbs", NULL },
    { "augccpvdzri", "aug-cc-pvdz-ri.gbs", NULL },
    { "augccpvtzri", "aug-cc-pvtz-ri.gbs", NULL },
    { "def2svpri", "def2-svp-ri.gbs", NULL },
    { "def2tzvpri", "def2-tzvp-ri.gbs", NULL },
    { "def2qzvpri", "def2-qzvp-ri.gbs", NULL }
};

/* Select a matched correlation-consistent JKFIT auxiliary basis for Dunning orbital sets
 * (one cardinal step up for cc-pVDZ/TZ so both SCF and MP2 DF errors stay sub-mHa), falling
 * back to def2-universal-jkfit for def2/Pople/ECP sets or elements outside the set's coverage. */
static const char *fit_key_basis(const char *basis) {
    if (!basis)
        return "jkfit";
    if (!strcmp(basis, "ccpvdz"))
        return "ccpvtzjkfit";
    if (!strcmp(basis, "ccpvtz"))
        return "ccpvtzjkfit";
    if (!strcmp(basis, "ccpvqz") || !strcmp(basis, "ccpv5z") || !strcmp(basis, "ccpv6z"))
        return "augccpvqzjkfit";
    if (strstr(basis, "ccpvdz"))
        return "augccpvtzjkfit";
    if (strstr(basis, "ccpvtz"))
        return "augccpvtzjkfit";
    if (strstr(basis, "ccpvqz") || strstr(basis, "ccpv5z") || strstr(basis, "ccpv6z"))
        return "augccpvqzjkfit";
    return "jkfit";
}

/* Select a dedicated RI-MP2 auxiliary basis for post-HF correlation; NULL reuses the JKFIT set. */
static const char *ri_key_basis(const char *basis) {
    if (!basis)
        return NULL;
    if (!strcmp(basis, "ccpvdz"))
        return "ccpvqzri";
    if (!strcmp(basis, "ccpvtz"))
        return "ccpvqzri";
    if (!strcmp(basis, "ccpvqz") || !strcmp(basis, "ccpv5z") || !strcmp(basis, "ccpv6z"))
        return "ccpv5zri";
    if (strstr(basis, "ccpvdz"))
        return "augccpvtzri";
    if (strstr(basis, "ccpvtz"))
        return "ccpvqzri";
    if (strstr(basis, "ccpvqz") || strstr(basis, "ccpv5z") || strstr(basis, "ccpv6z"))
        return "ccpv5zri";
    if (!strncmp(basis, "def2sv", 6))
        return "def2tzvpri";
    if (!strncmp(basis, "def2tzv", 7) || !strncmp(basis, "def2qzv", 7))
        return "def2qzvpri";
    return NULL;
}

static char *file_text(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp)
        return NULL;
    const long size = fseek(fp, 0, SEEK_END) ? -1 : ftell(fp);
    char *text = size >= 0 && !fseek(fp, 0, SEEK_SET) ? calloc((size_t)size + 1, 1) : NULL;
    if (text && fread(text, 1, (size_t)size, fp) != (size_t)size)
        free(text), text = NULL;
    fclose(fp);
    return text;
}

/* Dynamically composed Pople/UGBS sets cached for the life of the process. */
enum { DYN_MAXSET = 128 };
static libset DYN_SETS[DYN_MAXSET];
static char DYN_KEYS[DYN_MAXSET][64];
static int DYN_NSET;

static const libset *load_set(const char *key, char *err, size_t cap);

static const gdft_elem *find_set_elem(const libset *s, int z) {
    for (int e = 0; e < s->nelem; e++)
        if (s->elems[e].z == z)
            return &s->elems[e];
    return NULL;
}

static int append_sh(gdft_sh **shs, int *nsh, const gdft_sh *src) {
    gdft_sh *g = realloc(*shs, (size_t)(*nsh + 1) * sizeof(*g));
    if (!g)
        return -1;
    *shs = g;
    (*shs)[(*nsh)++] = *src;
    return 0;
}

static int append_prim_sh(gdft_sh **shs, int *nsh, int l, double alpha) {
    gdft_sh *g = realloc(*shs, (size_t)(*nsh + 1) * sizeof(*g));
    if (!g)
        return -1;
    *shs = g;
    double *data = malloc(2 * sizeof(double));
    if (!data)
        return -1;
    data[0] = alpha;
    data[1] = gdft_prim_norm(l, alpha);
    (*shs)[(*nsh)++] = (gdft_sh) { l, 1, 1, data, data + 1 };
    return 0;
}

static const libset *compose_dynamic_set(const char *key, char *err, size_t cap) {
    for (int i = 0; i < DYN_NSET; i++)
        if (!strcmp(DYN_KEYS[i], key))
            return &DYN_SETS[i];
    if (DYN_NSET >= DYN_MAXSET)
        return snprintf(err, cap, "too many composed basis sets for %s", key), NULL;

    /* 3-21G* / 3-21+G / 3-21+G* / 3-21++G / 3-21++G* */
    if (!strncmp(key, "321", 3) && strcmp(key, "321g")) {
        const libset *base = load_set("321g", err, cap);
        const libset *diff = load_set("631ppg", err, cap);
        const libset *pol = load_set("631gs", err, cap);
        if (!base || !diff || !pol)
            return NULL;
        const int add_dh = strstr(key, "pg") != NULL;
        const int add_dl = strstr(key, "ppg") != NULL;
        const int add_d = key[strlen(key) - 1] == 's';
        const int idx = DYN_NSET++;
        snprintf(DYN_KEYS[idx], sizeof(DYN_KEYS[idx]), "%s", key);
        libset *out = &DYN_SETS[idx];
        out->key = DYN_KEYS[idx];
        for (int e = 0; e < base->nelem && out->nelem < SET_MAXZ; e++) {
            const gdft_elem *be = &base->elems[e];
            gdft_sh *shs = NULL;
            int nsh = 0;
            for (int s = 0; s < be->nshell; s++)
                if (append_sh(&shs, &nsh, &be->shs[s]))
                    return snprintf(err, cap, "out of memory composing %s", key), NULL;
            if ((be->z >= 3 && add_dh) || (be->z <= 2 && add_dl)) {
                const gdft_elem *de = find_set_elem(diff, be->z);
                if (de && de->nshell > 0) {
                    /* Diffuse shells are the outermost S/P single-primitive shells in 6-31++G */
                    for (int s = de->nshell - 1; s >= 0; s--)
                        if (de->shs[s].nprim == 1 && de->shs[s].expn[0] < 0.12)
                            if (append_sh(&shs, &nsh, &de->shs[s]))
                                return snprintf(err, cap, "out of memory composing %s", key), NULL;
                }
            }
            if (add_d && be->z >= 11 && be->z <= 18) {
                const gdft_elem *pe = find_set_elem(pol, be->z);
                if (pe)
                    for (int s = 0; s < pe->nshell; s++)
                        if (pe->shs[s].l == 2)
                            if (append_sh(&shs, &nsh, &pe->shs[s]))
                                return snprintf(err, cap, "out of memory composing %s", key), NULL;
            }
            out->elems[out->nelem++] = (gdft_elem) { be->z, out->key, nsh, shs, NULL };
        }
        return out;
    }

    /* Composed Pople sets: "pople:<631|6311>:<0|1|2>:<heavy_pol>:<light_pol>" */
    if (!strncmp(key, "pople:", 6)) {
        int fam = 0, diff_lvl = 0;
        char hpol[16] = "", lpol[16] = "";
        if (sscanf(key + 6, "%d:%d:%15[^:]:%15s", &fam, &diff_lvl, hpol, lpol) != 4)
            return snprintf(err, cap, "malformed Pople key %s", key), NULL;
        const char *base_k = fam == 631 ? (diff_lvl == 0 ? "631g" : diff_lvl == 1 ? "631pg" : "631ppg")
                                        : (diff_lvl == 0 ? "6311g" : diff_lvl == 1 ? "6311pg" : "6311ppg");
        const char *d2_k = fam == 631 ? "631g2dfp" : "6311pg2dp";
        const char *d3_k = fam == 631 ? "631g3df3pd" : "6311ppg3df3pd";
        const char *p1_k = fam == 631 ? "631gss" : "6311gss";
        const char *p2_k = fam == 631 ? "631g3df3pd" : "6311ppg2d2p";
        const libset *base = load_set(base_k, err, cap);
        const libset *d2s = load_set(d2_k, err, cap);
        const libset *d3s = load_set(d3_k, err, cap);
        const libset *p1s = load_set(p1_k, err, cap);
        const libset *p2s = load_set(p2_k, err, cap);
        if (!base || !d2s || !d3s || !p1s || !p2s)
            return NULL;
        const int nd = hpol[0] >= '1' && hpol[0] <= '3' ? hpol[0] - '0' : (hpol[0] == 'd' ? 1 : 0);
        const int nf = strchr(hpol, 'f') != NULL ? 1 : 0;
        const int np = lpol[0] >= '1' && lpol[0] <= '3' ? lpol[0] - '0' : (lpol[0] == 'p' ? 1 : 0);
        const int nd_h = strchr(lpol, 'd') != NULL ? 1 : 0;
        const int idx = DYN_NSET++;
        snprintf(DYN_KEYS[idx], sizeof(DYN_KEYS[idx]), "%s", key);
        libset *out = &DYN_SETS[idx];
        out->key = DYN_KEYS[idx];
        for (int e = 0; e < base->nelem && out->nelem < SET_MAXZ; e++) {
            const gdft_elem *be = &base->elems[e];
            gdft_sh *shs = NULL;
            int nsh = 0;
            for (int s = 0; s < be->nshell; s++)
                if (append_sh(&shs, &nsh, &be->shs[s]))
                    return snprintf(err, cap, "out of memory composing %s", key), NULL;
            if (be->z >= 3) {
                const libset *dsrc = nd == 1 ? p1s : nd == 2 ? d2s : d3s;
                const gdft_elem *de = find_set_elem(dsrc, be->z);
                if (!de)
                    de = find_set_elem(p1s, be->z);
                if (de && nd > 0) {
                    int added = 0;
                    for (int s = 0; s < de->nshell && added < nd; s++)
                        if (de->shs[s].l == 2) {
                            if (append_sh(&shs, &nsh, &de->shs[s]))
                                return snprintf(err, cap, "out of memory composing %s", key), NULL;
                            added++;
                        }
                }
                if (nf > 0) {
                    const gdft_elem *fe = find_set_elem(d3s, be->z);
                    if (fe)
                        for (int s = 0; s < fe->nshell; s++)
                            if (fe->shs[s].l == 3) {
                                if (append_sh(&shs, &nsh, &fe->shs[s]))
                                    return snprintf(err, cap, "out of memory composing %s", key), NULL;
                                break;
                            }
                }
            } else {
                const libset *psrc = np == 1 ? p1s : np == 2 ? p2s : d3s;
                const gdft_elem *pe = find_set_elem(psrc, be->z);
                if (!pe)
                    pe = find_set_elem(p1s, be->z);
                if (pe && np > 0) {
                    int added = 0;
                    for (int s = 0; s < pe->nshell && added < np; s++)
                        if (pe->shs[s].l == 1) {
                            if (append_sh(&shs, &nsh, &pe->shs[s]))
                                return snprintf(err, cap, "out of memory composing %s", key), NULL;
                            added++;
                        }
                }
                if (nd_h > 0) {
                    const gdft_elem *de = find_set_elem(d3s, be->z);
                    if (de)
                        for (int s = 0; s < de->nshell; s++)
                            if (de->shs[s].l == 2) {
                                if (append_sh(&shs, &nsh, &de->shs[s]))
                                    return snprintf(err, cap, "out of memory composing %s", key), NULL;
                                break;
                            }
                }
            }
            out->elems[out->nelem++] = (gdft_elem) { be->z, out->key, nsh, shs, NULL };
        }
        return out;
    }

    /* Composed UGBS sets: "ugbs:<npol 0..3>:<0|P|V|O>:<diff 0..4>" */
    if (!strncmp(key, "ugbs:", 5)) {
        int npol = 0, dcode = 0;
        char kind = '0';
        if (sscanf(key + 5, "%d:%c:%d", &npol, &kind, &dcode) != 3)
            return snprintf(err, cap, "malformed UGBS key %s", key), NULL;
        const libset *base = load_set("ugbs", err, cap);
        if (!base)
            return NULL;
        const int idx = DYN_NSET++;
        snprintf(DYN_KEYS[idx], sizeof(DYN_KEYS[idx]), "%s", key);
        libset *out = &DYN_SETS[idx];
        out->key = DYN_KEYS[idx];
        /* UGBS geometric progression ratio for diffuse and polarization augmentation */
        const double ratio = (kind == 'V') ? 2.5 : (kind == 'O') ? 3.0 : 2.0;
        for (int e = 0; e < base->nelem && out->nelem < SET_MAXZ; e++) {
            const gdft_elem *be = &base->elems[e];
            gdft_sh *shs = NULL;
            int nsh = 0;
            double min_e[7] = { 1e30, 1e30, 1e30, 1e30, 1e30, 1e30, 1e30 };
            int max_l = 0;
            for (int s = 0; s < be->nshell; s++) {
                if (append_sh(&shs, &nsh, &be->shs[s]))
                    return snprintf(err, cap, "out of memory composing %s", key), NULL;
                const int l = be->shs[s].l;
                if (l >= 0 && l < 7) {
                    if (l > max_l)
                        max_l = l;
                    if (be->shs[s].expn[0] < min_e[l])
                        min_e[l] = be->shs[s].expn[0];
                }
            }
            /* Polarization shells of l = max_l + 1 (up to G) */
            if (npol > 0 && max_l + 1 <= 4) {
                const int pl = max_l + 1;
                double a0 = min_e[max_l] < 1e20 ? min_e[max_l] * 4.0 : 0.8;
                for (int k = 0; k < npol; k++) {
                    if (append_prim_sh(&shs, &nsh, pl, a0))
                        return snprintf(err, cap, "out of memory composing %s", key), NULL;
                    a0 *= ratio;
                }
            }
            /* Diffuse shells: dcode 1="+", 2="++", 3="2+", 4="2++" */
            const int ndiff = (dcode == 1 || dcode == 2) ? 1 : (dcode == 3 || dcode == 4) ? 2 : 0;
            const int on_light = (dcode == 2 || dcode == 4);
            if (ndiff > 0 && (be->z >= 3 || on_light)) {
                for (int l = 0; l <= max_l && l < 7; l++) {
                    if (min_e[l] >= 1e20)
                        continue;
                    double a = min_e[l];
                    for (int k = 0; k < ndiff; k++) {
                        a /= 2.0;
                        if (append_prim_sh(&shs, &nsh, l, a))
                            return snprintf(err, cap, "out of memory composing %s", key), NULL;
                    }
                }
            }
            out->elems[out->nelem++] = (gdft_elem) { be->z, out->key, nsh, shs, NULL };
        }
        return out;
    }

    return snprintf(err, cap, "unknown basis set %s", key), NULL;
}

/* the set named key, or null with its path in err when the file cannot be read */
static const libset *load_set(const char *key, char *err, size_t cap) {
    libset *set = SETS;
    while (set < SETS + sizeof(SETS) / sizeof(SETS[0]) && strcmp(set->key, key))
        set++;
    if (set == SETS + sizeof(SETS) / sizeof(SETS[0]))
        return compose_dynamic_set(key, err, cap);
    if (set->nelem)
        return set;
    const char *bdir = getenv("GDFT_BASIS_DIR");
    if (!bdir || !bdir[0])
        bdir = G16_BASIS_DIR;
    char path[G16_PATH];
    snprintf(path, sizeof(path), "%s/%s", bdir, set->file);
    char *text = file_text(path);
    if (!text)
        return snprintf(err, cap, "cannot read the basis set file %s", path), NULL;
    const char *cur = text;
    gdft_gbs_block blk;
    int got;
    /* the shells stay allocated for the life of the process */
    while ((got = gdft_gbs_next(&cur, &blk, err, cap)) == 1 && set->nelem < SET_MAXZ) {
        if (!strcmp(set->key, "631gs") && blk.ctr[0] <= 2)
            while (blk.nshell > 0 && blk.shs[blk.nshell - 1].l == 1)
                blk.nshell--;
        set->elems[set->nelem++] = (gdft_elem) { blk.ctr[0], set->key, blk.nshell, blk.shs };
    }
    free(text);
    if (got)
        return set->nelem = 0, NULL;
    if (set->ecp_file) {
        snprintf(path, sizeof(path), "%s/%s", bdir, set->ecp_file);
        char *etext = file_text(path);
        if (!etext)
            return snprintf(err, cap, "cannot read the ECP file %s", path), set->nelem = 0, NULL;
        const char *ecur = etext;
        int neb = 0;
        while ((got = gdft_gbs_enext(&ecur, &set->eblks[neb], err, cap)) == 1 && neb < SET_MAXZ) {
            const gdft_gbs_eblock *eb = &set->eblks[neb++];
            for (int e = 0; e < set->nelem; e++)
                if (set->elems[e].z == eb->ctr[0])
                    set->elems[e].ecp = &eb->ecp;
        }
        free(etext);
        if (got)
            return set->nelem = 0, NULL;
    }
    return set;
}

static const gdft_elem *set_elem(const gdft_elem *elems, int nelem, int z) {
    for (int e = 0; e < nelem; e++)
        if (elems[e].z == z)
            return &elems[e];
    return NULL;
}

/* the elements of one Gen section; blocks own the shells and potentials it lists itself */
enum { GEN_MAXBLK = 256 };
static struct {
    int nblk, nelem, neblk;
    gdft_gbs_block blks[GEN_MAXBLK];
    gdft_gbs_eblock eblks[GEN_MAXBLK];
    gdft_elem elems[SET_MAXZ];
} GEN;

static void gen_free(void) {
    for (int b = 0; b < GEN.nblk; b++)
        gdft_gbs_free(&GEN.blks[b]);
    for (int b = 0; b < GEN.neblk; b++)
        gdft_gbs_efree(&GEN.eblks[b]);
    GEN.nblk = GEN.nelem = GEN.neblk = 0;
}

/* Marks with block b the atoms its centers name; owner holds one block per atom, -1 for none. */
static int claim_atoms(const gjf_job *in, int b, int nctr, const int *ctrs, int *owner, char *err, size_t cap) {
    for (int c = 0; c < nctr; c++) {
        const int ctr = ctrs[c];
        if (ctr < 0 && -ctr > in->natm)
            return snprintf(err, cap, "Gen names atom %d of %d", -ctr, in->natm), -1;
        for (int a = 0; a < in->natm; a++) {
            if (ctr > 0 ? in->z[a] != ctr : a != -ctr - 1)
                continue;
            if (owner[a] >= 0)
                return snprintf(err, cap, "Gen names atom %d twice", a + 1), -1;
            owner[a] = b;
        }
    }
    return 0;
}

static int ecp_read_line(const char **cur, char *out, size_t cap) {
    while (*cur && **cur) {
        const char *nl = strchr(*cur, '\n');
        const char *end = nl ? nl : *cur + strlen(*cur);
        const char *s = *cur;
        while (s < end && (*s == ' ' || *s == '\t' || *s == '\r'))
            s++;
        const char *e = end;
        while (e > s && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r'))
            e--;
        *cur = nl ? nl + 1 : end;
        if (s == e) {
            out[0] = 0;
            return 0;
        }
        if (*s == '!' || (e - s >= 4 && !strncmp(s, "****", 4)))
            continue;
        size_t len = (size_t)(e - s);
        if (len >= cap)
            len = cap - 1;
        memcpy(out, s, len);
        out[len] = 0;
        return 1;
    }
    out[0] = 0;
    return 0;
}

static int ecp_split_tok(const char *line, char tok[][64], int maxtok) {
    int n = 0;
    for (const char *p = line; *p && n < maxtok;) {
        p += strspn(p, " \t,");
        const size_t len = strcspn(p, " \t,");
        if (!len)
            break;
        snprintf(tok[n++], 64, "%.*s", (int)len, p);
        p += len;
    }
    return n;
}

static int ecp_strieq(const char *a, const char *b) {
    while (*a && *b) {
        if (tolower((unsigned char)*a++) != tolower((unsigned char)*b++))
            return 0;
    }
    return *a == 0 && *b == 0;
}

static int ecp_parse_center(const char *s) {
    if (*s == '-')
        s++;
    if (isdigit((unsigned char)*s)) {
        char *end = NULL;
        const long n = strtol(s, &end, 10);
        return !*end && n > 0 ? -(int)n : 0;
    }
    for (int z = 1; z <= SET_MAXZ; z++) {
        const char *sym = g16_symbol(z);
        if (sym && *sym && ecp_strieq(s, sym))
            return z;
    }
    return 0;
}

/* Peek at the next GenECP block: returns 1 for a named ECP block (e.g. "Pd 0\nSDD"),
 * 2 for an inline numerical ECP block (handled by gdft_gbs_enext), 0 at end of section, -1 on error. */
static int ecp_peek_named(const char **cur, int *nctr, int *ctrs, char *setname, size_t scap, char *err, size_t cap) {
    const char *p = *cur;
    char l1[256], l2[256], tok1[GDFT_GBS_MAXCTR + 2][64], tok2[8][64];
    if (!ecp_read_line(&p, l1, sizeof(l1)))
        return 0;
    const char *after_l1 = p;
    if (!ecp_read_line(&p, l2, sizeof(l2)))
        return 2;
    const int n2 = ecp_split_tok(l2, tok2, 8);
    if (n2 != 1)
        return 2;
    const int n1 = ecp_split_tok(l1, tok1, GDFT_GBS_MAXCTR + 2);
    if (n1 < 1)
        return 2;
    int nc = 0;
    for (int i = 0; i < n1; i++) {
        if (!strcmp(tok1[i], "0"))
            break;
        const int c = ecp_parse_center(tok1[i]);
        if (!c)
            return snprintf(err, cap, "unknown center in GenECP: %s", tok1[i]), -1;
        if (nc >= GDFT_GBS_MAXCTR)
            return snprintf(err, cap, "too many centers in GenECP block"), -1;
        ctrs[nc++] = c;
    }
    if (nc == 0)
        return (void)after_l1, snprintf(err, cap, "GenECP block has no centers"), -1;
    *nctr = nc;
    snprintf(setname, scap, "%s", tok2[0]);
    /* consume optional **** terminator immediately following the named ECP set */
    const char *q = p;
    while (*q == ' ' || *q == '\t' || *q == '\r')
        q++;
    if (!strncmp(q, "****", 4)) {
        const char *nl = strchr(q, '\n');
        p = nl ? nl + 1 : q + strlen(q);
    }
    *cur = p;
    return 1;
}

/* The potential blocks after Gen; ecps receives the resolved ECP pointer per atom (NULL for none). */
static int ecp_load(const gjf_job *in, const gdft_ecp **ecps, char *err, size_t cap) {
    const char *cur = in->ecp;
    int owner[GJF_MAXATM];
    for (int a = 0; a < in->natm; a++) {
        owner[a] = -1;
        ecps[a] = NULL;
    }
    int blk_id = 0;
    while (cur && *cur) {
        int nctr = 0, ctrs[GDFT_GBS_MAXCTR];
        char setname[64];
        const int kind = ecp_peek_named(&cur, &nctr, ctrs, setname, sizeof(setname), err, cap);
        if (kind < 0)
            return -1;
        if (kind == 0)
            break;
        if (kind == 1) {
            const char *key = gjf_basis_key(setname);
            if (!key || !strcmp(key, "gen"))
                return snprintf(err, cap, "unknown ECP set in GenECP: %s", setname), -1;
            const libset *set = load_set(key, err, cap);
            if (!set)
                return -1;
            const int id = blk_id++;
            if (claim_atoms(in, id, nctr, ctrs, owner, err, cap))
                return -1;
            for (int a = 0; a < in->natm; a++) {
                if (owner[a] != id)
                    continue;
                const gdft_elem *found = set_elem(set->elems, set->nelem, in->z[a]);
                if (!found)
                    return snprintf(err, cap, "Atomic number out of range for %s ECP.", setname), -1;
                ecps[a] = found->ecp;
            }
        } else {
            if (GEN.neblk >= GEN_MAXBLK)
                return snprintf(err, cap, "GenECP has more than %d potentials", GEN_MAXBLK), -1;
            const int got = gdft_gbs_enext(&cur, &GEN.eblks[GEN.neblk], err, cap);
            if (got < 0)
                return -1;
            if (got == 0)
                break;
            const gdft_gbs_eblock *blk = &GEN.eblks[GEN.neblk];
            const int id = blk_id++;
            if (claim_atoms(in, id, blk->nctr, blk->ctr, owner, err, cap))
                return -1;
            for (int a = 0; a < in->natm; a++)
                if (owner[a] == id)
                    ecps[a] = &GEN.eblks[GEN.neblk].ecp;
            GEN.neblk++;
        }
    }
    for (int a = 0; a < in->natm; a++) {
        int first = 0;
        while (in->z[first] != in->z[a])
            first++;
        if (owner[first] != owner[a])
            return snprintf(err, cap, "different potentials for atoms of one element are not supported"), -1;
        if (ecps[a]) {
            const int ncore = ecps[a]->ncore;
            if (ncore > in->z[a] || ncore % 2)
                return snprintf(err, cap, "a potential cannot replace %d electrons of atom %d", ncore, a + 1), -1;
        }
    }
    return 0;
}

/* The elements of the Gen section of in, named "gen"; 0 or -1 with a message. */
static int gen_load(const gjf_job *in, char *err, size_t cap) {
    gen_free();
    int owner[GJF_MAXATM];
    const gdft_ecp *ecps[GJF_MAXATM];
    for (int a = 0; a < in->natm; a++) {
        owner[a] = -1;
        ecps[a] = NULL;
    }
    if (ecp_load(in, ecps, err, cap))
        return -1;
    const char *cur = in->gen;
    int got = 0;
    while (cur && GEN.nblk < GEN_MAXBLK && (got = gdft_gbs_next(&cur, &GEN.blks[GEN.nblk], err, cap)) == 1) {
        const gdft_gbs_block *blk = &GEN.blks[GEN.nblk];
        if (claim_atoms(in, GEN.nblk++, blk->nctr, blk->ctr, owner, err, cap))
            return -1;
    }
    if (got)
        return got < 0 ? -1 : (snprintf(err, cap, "Gen has more than %d blocks", GEN_MAXBLK), -1);
    for (int a = 0; a < in->natm; a++) {
        const int z = in->z[a], b = owner[a];
        if (b < 0)
            return snprintf(err, cap, "Gen gives atom %d no basis set", a + 1), -1;
        int first = 0;
        while (in->z[first] != z)
            first++;
        if (owner[first] != b)
            return snprintf(err, cap, "different basis sets for atoms of one element are not supported"), -1;
        if (first != a)
            continue;
        const gdft_gbs_block *blk = &GEN.blks[b];
        gdft_elem elem = { z, "gen", blk->nshell, blk->shs, ecps[a] };
        if (blk->set[0]) {
            const char *key = gjf_basis_key(blk->set);
            if (!key || !strcmp(key, "gen"))
                return snprintf(err, cap, "unknown basis set in Gen: %s", blk->set), -1;
            const libset *set = load_set(key, err, cap);
            if (!set)
                return -1;
            const gdft_elem *found = set_elem(set->elems, set->nelem, z);
            if (!found)
                return snprintf(err, cap, "Atomic number out of range for %s basis set.", blk->set), -1;
            elem.nshell = found->nshell, elem.shs = found->shs;
            if (!in->pseudo && !elem.ecp && found->ecp)
                elem.ecp = found->ecp;
        }
        if (GEN.nelem == SET_MAXZ)
            return snprintf(err, cap, "Gen covers too many elements"), -1;
        GEN.elems[GEN.nelem++] = elem;
    }
    return 0;
}

/* libcint's integrals over spherical or Cartesian functions; the optimizers serve both */
#define CINT_TBL(kind)                                                   \
    {                                                                    \
        .ovlp = (int64_t)int1e_ovlp_##kind,                              \
        .kin = (int64_t)int1e_kin_##kind,                                \
        .nuc = (int64_t)int1e_nuc_##kind,                                \
        .rinv = (int64_t)int1e_rinv_##kind,                              \
        .pnucp = (int64_t)int1e_pnucp_##kind,                            \
        .ipovlp = (int64_t)int1e_ipovlp_##kind,                          \
        .ipkin = (int64_t)int1e_ipkin_##kind,                            \
        .ipnuc = (int64_t)int1e_ipnuc_##kind,                            \
        .iprinv = (int64_t)int1e_iprinv_##kind,                          \
        .eri = (int64_t)int2e_##kind,                                    \
        .iperi = (int64_t)int2e_ip1_##kind,                              \
        .eri2c = (int64_t)int2c2e_##kind,                                \
        .eri3c = (int64_t)int3c2e_##kind,                                \
        .iperi2c = (int64_t)int2c2e_ip1_##kind,                          \
        .iperi3c = (int64_t)int3c2e_ip1_##kind,                          \
        .r = (int64_t)int1e_r_##kind,                                    \
        .irp = (int64_t)int1e_irp_##kind,                                \
        .rr = (int64_t)int1e_rr_##kind,                                  \
        .rrr = (int64_t)int1e_rrr_##kind,                                \
        .rrrr = (int64_t)int1e_rrrr_##kind,                              \
        .rxp = (int64_t)int1e_cg_irxp_##kind,                            \
        .giao_irjxp = (int64_t)int1e_giao_irjxp_##kind,                  \
        .giao_a11 = (int64_t)int1e_giao_a11part_##kind,                  \
        .prinvxp = (int64_t)int1e_prinvxp_##kind,                        \
        .igovlp = (int64_t)int1e_igovlp_##kind,                          \
        .igkin = (int64_t)int1e_igkin_##kind,                            \
        .ignuc = (int64_t)int1e_ignuc_##kind,                            \
        .ipkinip = (int64_t)int1e_ipkinip_##kind,                        \
        .ipnucip = (int64_t)int1e_ipnucip_##kind,                        \
        .ipovlpip = (int64_t)int1e_ipovlpip_##kind,                      \
        .ipiprinv = (int64_t)int1e_ipiprinv_##kind,                      \
        .iprinvip = (int64_t)int1e_iprinvip_##kind,                      \
        .eri3c_ipip = (int64_t)int3c2e_ipip1_##kind,                     \
        .eri3c_ipvip = (int64_t)int3c2e_ipvip1_##kind,                   \
        .eri2c_ipip = (int64_t)int2c2e_ipip1_##kind,                     \
        .eri2c_ipvip = (int64_t)int2c2e_ip1ip2_##kind,                   \
        .opt_eri = (gdft_optfn)(cint_opt_fn *)int2e_optimizer,           \
        .opt_iperi = (gdft_optfn)(cint_opt_fn *)int2e_ip1_optimizer,     \
        .opt_eri3c = (gdft_optfn)(cint_opt_fn *)int3c2e_optimizer,       \
        .opt_iperi3c = (gdft_optfn)(cint_opt_fn *)int3c2e_ip1_optimizer, \
        .opt_del = (void (*)(void **))CINTdel_optimizer,                 \
    }

/* orbitals of the noble-gas core that Gaussian's frozen-core default leaves out for element z */
int g16_core_orbs(int z) {
    static const int last[] = { 2, 10, 18, 36, 54, 86 }, orbs[] = { 0, 1, 5, 9, 18, 27 };
    size_t row = 0;
    while (row + 1 < sizeof(last) / sizeof(last[0]) && z > last[row])
        row++;
    return orbs[row];
}

static void d3_params(gjf_func f, int disp, double *s6, double *s8, double *a1, double *a2) {
    /* Official Grimme D3(0) (disp==1) and D3(BJ) (disp==2) damping parameters per functional */
    *s6 = 1.0;
    if (disp == 2) {
        switch (f) {
        case GJF_PBE:
            *s8 = 0.7875;
            *a1 = 0.4289;
            *a2 = 4.4407;
            return;
        case GJF_PBE0:
            *s8 = 1.2177;
            *a1 = 0.4145;
            *a2 = 4.8593;
            return;
        case GJF_BLYP:
            *s8 = 2.6996;
            *a1 = 0.4298;
            *a2 = 4.2359;
            return;
        case GJF_BP86:
            *s8 = 3.2822;
            *a1 = 0.3946;
            *a2 = 4.8516;
            return;
        case GJF_TPSS:
            *s8 = 1.9435;
            *a1 = 0.4535;
            *a2 = 4.4752;
            return;
        case GJF_TPSSH:
            *s8 = 2.2382;
            *a1 = 0.4529;
            *a2 = 4.6550;
            return;
        case GJF_B3PW91:
            *s8 = 2.8524;
            *a1 = 0.4312;
            *a2 = 4.4693;
            return;
        case GJF_OLYP:
            *s8 = 2.6205;
            *a1 = 0.5299;
            *a2 = 2.8065;
            return;
        case GJF_O3LYP:
            *s8 = 1.0000;
            *a1 = 0.4500;
            *a2 = 4.0000;
            return;
        case GJF_BHANDHLYP:
            *s8 = 1.0354;
            *a1 = 0.2793;
            *a2 = 4.9615;
            return;
        case GJF_CAM_B3LYP:
            *s8 = 2.0674;
            *a1 = 0.3708;
            *a2 = 5.4743;
            return;
        case GJF_B2PLYP:
        case GJF_B2PLYPD3:
            *s6 = 0.64;
            *s8 = 0.9147;
            *a1 = 0.3065;
            *a2 = 5.0570;
            return;
        case GJF_MPW2PLYP:
            *s6 = 0.75;
            *s8 = 0.7200;
            *a1 = 0.3500;
            *a2 = 4.8000;
            return;
        case GJF_PBE0DH:
            *s6 = 0.875;
            *s8 = 0.8500;
            *a1 = 0.4100;
            *a2 = 4.8500;
            return;
        case GJF_HF:
            *s8 = 0.9171;
            *a1 = 0.3385;
            *a2 = 2.8830;
            return;
        case GJF_SCAN:
            *s8 = 0.0000;
            *a1 = 0.5380;
            *a2 = 5.4200;
            return;
        case GJF_R2SCAN:
            *s8 = 0.6019;
            *a1 = 0.4948;
            *a2 = 5.7308;
            return;
        case GJF_B97D:
        case GJF_B97D3:
            *s8 = 2.2609;
            *a1 = 0.5545;
            *a2 = 3.2297;
            return;
        case GJF_LC_WPBE:
        case GJF_LC_WHPBE:
            *s8 = 1.8541;
            *a1 = 0.3919;
            *a2 = 5.0897;
            return;
        case GJF_HSE06:
            *s8 = 2.3100;
            *a1 = 0.3830;
            *a2 = 5.6850;
            return;
        case GJF_MPW1PW91:
        case GJF_MPW1PBE:
            *s8 = 1.2177;
            *a1 = 0.4145;
            *a2 = 4.8593;
            return;
        case GJF_BMK:
            *s8 = 2.0860;
            *a1 = 0.1940;
            *a2 = 5.9197;
            return;
        case GJF_X3LYP:
            *s8 = 1.9889;
            *a1 = 0.3981;
            *a2 = 4.4211;
            return;
        case GJF_PW91:
            *s8 = 0.7875;
            *a1 = 0.4289;
            *a2 = 4.4407;
            return;
        case GJF_M06:
            *s8 = 0.0000;
            *a1 = 0.3908;
            *a2 = 4.9090;
            return;
        case GJF_M062X:
            *s8 = 0.0000;
            *a1 = 0.3720;
            *a2 = 5.2000;
            return;
        case GJF_M06L:
            *s8 = 0.0000;
            *a1 = 0.4500;
            *a2 = 5.0000;
            return;
        default:
            *s8 = 1.9889;
            *a1 = 0.3981;
            *a2 = 4.4211;
            return; /* B3LYP */
        }
    } else {
        *a2 = 0.0;
        switch (f) {
        case GJF_PBE:
            *s8 = 0.722;
            *a1 = 1.217;
            return;
        case GJF_PBE0:
            *s8 = 0.928;
            *a1 = 1.287;
            return;
        case GJF_BLYP:
            *s8 = 1.682;
            *a1 = 1.094;
            return;
        case GJF_BP86:
            *s8 = 1.683;
            *a1 = 1.139;
            return;
        case GJF_TPSS:
            *s8 = 1.105;
            *a1 = 1.166;
            return;
        case GJF_TPSSH:
            *s8 = 1.252;
            *a1 = 1.223;
            return;
        case GJF_B3PW91:
            *s8 = 1.775;
            *a1 = 1.176;
            return;
        case GJF_OLYP:
            *s8 = 1.764;
            *a1 = 0.806;
            return;
        case GJF_BHANDHLYP:
            *s8 = 1.461;
            *a1 = 1.261;
            return;
        case GJF_CAM_B3LYP:
            *s8 = 1.217;
            *a1 = 1.378;
            return;
        case GJF_B2PLYP:
        case GJF_B2PLYPD3:
            *s6 = 0.64;
            *s8 = 1.022;
            *a1 = 1.427;
            return;
        case GJF_HF:
            *s8 = 1.746;
            *a1 = 1.158;
            return;
        case GJF_SCAN:
            *s8 = 0.000;
            *a1 = 1.324;
            return;
        case GJF_M06:
            *s8 = 0.000;
            *a1 = 1.325;
            return;
        case GJF_M062X:
            *s8 = 0.000;
            *a1 = 1.619;
            return;
        case GJF_M06L:
            *s8 = 0.000;
            *a1 = 1.581;
            return;
        case GJF_M05:
            *s8 = 0.000;
            *a1 = 1.373;
            return;
        case GJF_M052X:
            *s8 = 0.000;
            *a1 = 1.417;
            return;
        case GJF_M06HF:
            *s8 = 0.000;
            *a1 = 1.446;
            return;
        case GJF_B97D:
        case GJF_B97D3:
            *s8 = 0.909;
            *a1 = 0.892;
            return;
        case GJF_LC_WPBE:
        case GJF_LC_WHPBE:
            *s8 = 1.279;
            *a1 = 1.355;
            return;
        case GJF_HSE06:
            *s8 = 0.722;
            *a1 = 1.229;
            return;
        case GJF_WB97XD:
            *s8 = 0.000;
            *a1 = 1.281;
            return;
        case GJF_BMK:
            *s8 = 2.168;
            *a1 = 1.325;
            return;
        default:
            *s8 = 1.703;
            *a1 = 1.261;
            return; /* B3LYP */
        }
    }
}

int g16_aux_load(const char *name, const gdft_elem **elems, int *nelem, char *err, size_t cap) {
    if (!name || !name[0] || !elems || !nelem)
        return -1;
    char norm[64];
    size_t n = 0;
    for (const char *p = name; *p && n + 1 < sizeof(norm); p++) {
        char ch = *p;
        if (ch >= 'A' && ch <= 'Z')
            ch = (char)(ch - 'A' + 'a');
        if ((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9'))
            norm[n++] = ch;
    }
    norm[n] = '\0';
    const char *key = norm;
    if (!strcmp(norm, "def2universaljfit") || !strcmp(norm, "def2j") || !strcmp(norm, "weigend"))
        key = "jfit";
    else if (!strcmp(norm, "def2universaljkfit") || !strcmp(norm, "def2jk"))
        key = "jkfit";
    const libset *s = load_set(key, err, cap);
    if (!s)
        return -1;
    *elems = s->elems;
    *nelem = s->nelem;
    return 0;
}

int g16_job_init(gdft_job *job, gjf_job *in, const g16_func *f, int nthreads, char *err, size_t cap) {
    static gdft_blas bl;
    static gdft_cint ci;
    /* Backstop: the route parser rejects every NDDO method past PM7 (single PM7 table in
     * nddo_tbl.h); a direct API caller reaching here with one would silently run PM7 numbers. */
    if (in->func >= GJF_PM6 && in->func <= GJF_DFTB) {
        static const char *const NDDONAME[] = { "PM6", "AM1", "MNDO", "PM3", "ZINDO", "INDO", "CNDO",
            "DFTB" };
        const char *nm = NDDONAME[in->func - GJF_PM6];
        if (in->func == GJF_ZINDO)
            return snprintf(err, cap, "unsupported NDDO method ZINDO (only PM7 is parameterized; ZINDO/S excited states are not run here)"), -1;
        return snprintf(err, cap, "unsupported NDDO method %s (only PM7 is parameterized)", nm), -1;
    }
    bl = test_blas();
    ci = in->cartd ? (gdft_cint)CINT_TBL(cart) : (gdft_cint)CINT_TBL(sph);
    if (in->cartd) {
        ci.eri2c = (int64_t)g16_eri2c_mixed, ci.eri3c = (int64_t)g16_eri3c_mixed;
        ci.iperi2c = (int64_t)g16_iperi2c_mixed, ci.iperi3c = (int64_t)g16_iperi3c_mixed;
        ci.eri3c_ipip = (int64_t)g16_eri3c_ipip_mixed, ci.eri3c_ipvip = (int64_t)g16_eri3c_ipvip_mixed;
        ci.eri2c_ipip = (int64_t)g16_eri2c_ipip_mixed, ci.eri2c_ipvip = (int64_t)g16_eri2c_ipvip_mixed;
    }
    if (in->exc && f->func.is_dft && !f->func.fxc.cnt)
        return snprintf(err, cap, "excited states are not supported for meta-GGA functionals"), -1;
    const int need_ri = (in->func == GJF_MP2 || (in->func >= GJF_B2PLYP && in->func <= GJF_W1U) || in->iop_pt2 > 0.0);
    const char *fit_key = fit_key_basis(in->basis);
    const libset *fit = load_set(fit_key, err, cap), *orb = NULL;
    if (fit && strcmp(fit_key, "jkfit") != 0) {
        for (int a = 0; a < in->natm; a++) {
            if (!set_elem(fit->elems, fit->nelem, in->z[a])) {
                fit = load_set("jkfit", err, cap);
                break;
            }
        }
    }
    if (!fit && strcmp(fit_key, "jkfit") != 0)
        fit = load_set("jkfit", err, cap);
    const libset *fit_ri = NULL;
    if (need_ri) {
        const char *ri_key = ri_key_basis(in->basis);
        if (ri_key) {
            const libset *cand = load_set(ri_key, err, cap);
            if (cand) {
                int ok_ri = 1;
                for (int a = 0; a < in->natm; a++)
                    if (!set_elem(cand->elems, cand->nelem, in->z[a])) {
                        ok_ri = 0;
                        break;
                    }
                if (ok_ri)
                    fit_ri = cand;
            }
            if (!fit_ri && !strcmp(ri_key, "ccpv5zri")) {
                const libset *fb = load_set("ccpvqzri", err, cap);
                if (fb) {
                    int ok_ri = 1;
                    for (int a = 0; a < in->natm; a++)
                        if (!set_elem(fb->elems, fb->nelem, in->z[a])) {
                            ok_ri = 0;
                            break;
                        }
                    if (ok_ri)
                        fit_ri = fb;
                }
            }
            err[0] = 0;
        }
    }
    const gdft_elem *elems = GEN.elems;
    int nelem = 0;
    if (!fit)
        return -1;
    if (!strcmp(in->basis, "gen")) {
        if (gen_load(in, err, cap))
            return -1;
        nelem = GEN.nelem;
    } else {
        if (!(orb = load_set(in->basis, err, cap)))
            return -1;
        elems = orb->elems, nelem = orb->nelem;
    }
    int nelec = -in->charge;
    for (int a = 0; a < in->natm; a++) {
        const gdft_elem *el = set_elem(elems, nelem, in->z[a]);
        in->ncore[a] = (!in->ghost[a] && el && el->ecp) ? el->ecp->ncore : 0;
        /* beyond krypton the fitting sets cover the valence left by a potential of at least FIT_NCORE electrons */
        if (!el || !set_elem(fit->elems, fit->nelem, in->z[a]) || (!in->ghost[a] && in->z[a] > FIT_ZMAX && in->ncore[a] < FIT_NCORE))
            return snprintf(err, cap, "Atomic number out of range for %s basis set.", in->label), -1;
        for (int s = 0; in->cartd && s < el->nshell; s++)
            if (el->shs[s].l > 2)
                return snprintf(err, cap, "Cartesian d functions with f functions are not available: add 5D"), -1;
        if (!in->ghost[a])
            nelec += in->z[a] - in->ncore[a];
    }

    in->nfrozen = 0;
    /* Gaussian freezes the noble-gas core of every atom by default in the single-reference
     * correlated methods; Full correlates every electron. */
    const int fc_post = !in->full
        && ((in->func >= GJF_MP2 && in->func <= GJF_SACCI) || (in->func >= GJF_CCSD && in->func <= GJF_CCSDT));
    for (int a = 0; (in->exc || fc_post) && !in->full && a < in->natm; a++) {
        if (in->ghost[a])
            continue;
        /* a potential has already taken part of the core, or more */
        const int left = g16_core_orbs(in->z[a]) - in->ncore[a] / 2;
        in->nfrozen += left > 0 ? left : 0;
    }
    {
        const int n_occ_a = (nelec + (in->mult - 1)) / 2;
        const int n_occ_b = (nelec - (in->mult - 1)) / 2;
        const int bad_fc = (in->unres || in->rohf)
            ? (in->nfrozen >= n_occ_a || in->nfrozen > n_occ_b)
            : (in->nfrozen >= n_occ_b);
        if ((in->exc || fc_post) && bad_fc)
            return snprintf(err, cap, "The frozen core leaves no occupied orbital: use Full."), -1;
    }
    /* the potentials may leave a different parity than the nuclei did */
    const int unpaired = in->mult - 1;
    if (nelec < 1 || unpaired > nelec || (nelec - unpaired) % 2)
        return snprintf(err, cap, "The combination of multiplicity %d and %5d electrons is impossible.", in->mult,
                   nelec),
               -1;
    /* the UFF cavity radii end at krypton */
    for (int a = 0; in->solvent && !in->smd && a < in->natm; a++)
        if (in->z[a] > 36)
            return snprintf(err, cap, "Atomic number out of range for UFF radii."), -1;
    /* Inline NMR(Atoms=/NotAtoms=) lists are staged by the route parser against GJF_MAXATM, before the
     * molecule is read; ModRedundant section lines are already range-checked in gjf.c, so this call
     * is redundant-safe for them and the only natm guard for the inline path. Valid lists pass
     * through untouched: the engine stays all-atom and the selection remains an output filter. */
    if (gjf_nmr_check(in, err, cap))
        return -1;
    gdft_job dflt;
    gdft_job_init(&dflt);
    /* copy tv after designated initializer */
    *job = (gdft_job) {
        .bl = &bl,
        .ci = &ci,
        .func = (in->unres || in->rohf) ? &f->ufunc : &f->func,
        .smult = in->mult,
        .unres = in->unres,
        .rohf = in->rohf,
        .natm = in->natm,
        .z = in->z,
        .xyz = in->xyz,
        .charge = in->charge,
        .cartd = in->cartd,
        .basis = in->basis,
        .elems = elems,
        .nelem = nelem,
        .aux = fit->elems,
        .naux = fit->nelem,
        .aux_ri = fit_ri ? fit_ri->elems : NULL,
        .naux_ri = fit_ri ? fit_ri->nelem : 0,
        /* a gradient or second derivative needs a tighter density than an energy */
        .scf_err = in->scf_conv > 0.0                                   ? in->scf_conv
            : (in->func >= GJF_B2PLYP && in->func <= GJF_W1U) || in->iop_pt2 > 0.0 ? SCF_CORR_ERR
            : in->tight || in->work == GJF_FORCE || in->freq || in->exc ? SCF_TIGHT_ERR
                                                                        : 0.0,
        .nthreads = nthreads,
        .scf_maxit = in->scf_maxit,
        .scf_qc = in->scf_qc,
        .scf_fermi = in->scf_fermi,
        .grid_lvl = in->grid_lvl,
        .opt_maxit = in->opt_maxit,
        .opt_conv = in->opt_conv > 0.0 ? (double)(in->opt_conv / 3e-4) : (in->freq ? (1.0 / 30.0) : 1.0),
        .opt_maxstep = (double)in->opt_maxstep,
        .opt_ts = in->opt_ts,
        .opt_conical = in->opt_conical,
        .nac = in->nac,
        .opt_calcfc = in->opt_calcfc,
        .qst_xyz2 = in->opt_ts >= 2 ? in->xyz2 : NULL,
        .qst_xyz3 = in->opt_ts == 3 ? in->xyz3 : NULL,
        .mods = in->nmods > 0 ? (const gdft_mod *)in->mods : NULL,
        .nmods = in->nmods,
        .scan_mode = in->scan_mode,
        .prop_flags = in->prop_flags,
        .nchg = in->nchg,
        .chg_xyz = in->nchg ? in->chg_xyz : NULL,
        .chg_q = in->nchg ? in->chg_q : NULL,
        .n_tv = in->n_tv,
        .pbc_nk = in->pbc_nk > 0 ? in->pbc_nk : 1,
        .guess_mix = in->guess_mix,
        .guess_alter = in->n_alter ? &in->alter[0][0] : NULL,
        .n_alter = in->n_alter,
        .nstates = in->nstates,
        .mult = (gdft_mult)in->spin,
        .nfrozen = in->nfrozen,
        .root = (in->work == GJF_FORCE || in->work == GJF_OPT || in->freq) && in->exc ? in->root : 0,
        .root_tda = in->exc == 2,
        .td_noneq = !in->td_eq,
        .nosymm = in->nosymm,
        .rel = in->rel,
        .nddo = (in->func >= GJF_PM7 && in->func <= GJF_DFTB) ? (int)(in->func - GJF_PM7 + 1) : 0,
        .comp = (in->func >= GJF_G3 && in->func <= GJF_W1U) ? (int)(in->func - GJF_G3 + 1) : 0,
        .post_hf = (in->func >= GJF_MP2 && in->func <= GJF_MRCI) ? (int)(in->func - GJF_MP2 + 1) : (in->func >= GJF_MP3 && in->func <= GJF_SACCI) ? (int)(in->func - GJF_MP3 + 6)
                                                                                                                                                  : 0,
        .cas_elec = in->cas_elec,
        .cas_orb = in->cas_orb,
        .cc_maxcyc = in->cc_maxcyc,
        .nzcore = in->nzcore,
        .eom_maxcyc = in->eom_maxcyc,
        .cas_maxcyc = in->cas_maxcyc,
        .cas_nroot = in->cas_nroot,
        .cas_conv = (double)in->cas_conv,
        .cc_tol = (double)in->cc_tol,
        .eom_conv = (double)in->eom_conv,
        .cphf_maxit = in->cphf_maxit > 0 ? in->cphf_maxit : dflt.cphf_maxit,
        .dfit_tol = in->dfit_tol,
        .dfit_metric_tol = in->dfit_metric_tol,
        .admp_mass = in->admp_mass,
        .md_dke = in->md_dke,
        .md_ntraj = in->md_ntraj,
        .md_rtemp = in->md_rtemp,
        .int_acc2e = in->int_acc2e,
        .int_ecpacc = in->int_ecpacc,
        .int_basistransform = in->int_basistransform,
        .vpt2_k11min = in->vpt2_k11min,
        .vpt2_k11mini = in->vpt2_k11mini,
        .vpt2_k12min = in->vpt2_k12min,
        .vpt2_k13min = in->vpt2_k13min,
        .vpt2_k13mini = in->vpt2_k13mini,
        .scf_vshift = in->scf_vshift,
        .scf_diis_max = in->scf_diis_max,
        .scf_diis_mode = in->scf_diis_mode,
        .td_print_cut = (double)in->td_print_cut,
        .td_conv = (double)in->td_conv,
        .td_maxit = in->td_maxit,
        .opt_hess_upd = in->opt_hess_upd,
        .opt_cart = in->opt_cart,
        .vpt2_k22min = in->vpt2_k22min,
        .vpt2_reddim_n = in->vpt2_reddim_n,
        .vpt2_reddim_idx = in->vpt2_reddim_n > 0 ? in->vpt2_reddim_idx : NULL,
        .polar_step = in->polar_step,
        .pop_mo = in->pop_mo,
        .solv_surface = in->solv_surface,
        .solv_radii_model = in->solv_radii_model,
        .solv_radii_scale = in->solv_radii_scale,
        .solv_maxextit = in->solv_maxextit,
        .solv_qconv = in->solv_qconv,
        .solv_pdens = in->solv_pdens,
        .solv_a0 = in->solv_a0,
        .solv_rsolv = in->solv_rsolv,
        .solv_rmin = in->solv_rmin,
        .solv_nsph = in->solv_nsph,
        .solv_sphere_on_h = in->solv_sphere_on_h,
        .solv_nextra = in->scrf_extra ? in->solv_nextra : 0,
        .solv_extra_xyz = in->scrf_extra && in->solv_nextra > 0 ? in->solv_extra_xyz : NULL,
        .solv_extra_rad = in->scrf_extra && in->solv_nextra > 0 ? in->solv_extra_rad : NULL,
        .cphf_conv = (double)in->cphf_conv,
        .pbc_ncell_dft = in->pbc_ncell_dft,
        .pbc_ncell_max = in->pbc_ncell_max,
        .pbc_ncell_min = in->pbc_ncell_min,
        .pbc_cell_range = in->pbc_cell_range,
        .disp = in->disp ? in->disp : (in->func == GJF_WB97XD || in->func == GJF_B97D ? 1 : (in->func == GJF_B2PLYPD3 || in->func == GJF_B97D3) ? 2
                                                                                                                                                : 0),
        .disp_s6 = 1.0,
        .disp_s8 = 0.0,
        .disp_a1 = 0.0,
        .disp_a2 = 0.0,
        .eps = in->eps_ovr > 0.0 ? in->eps_ovr : (in->solvent ? in->solvent->eps : 0.0),
        .eps_inf = in->eps_inf_ovr > 0.0 ? in->eps_inf_ovr : (in->solvent ? in->solvent->index * in->solvent->index : 0.0),
        .cpcm = in->cpcm,
        .scrf_mode = in->scrf_mode,
        .out_wfn = in->out_wfn,
        .cube_kind = in->cube_kind,
        .smd = in->smd,
        .smd_aq = in->solvent && !strcmp(in->solvent->name, "water"),
        .smd_a = (in->smd_ovr_mask & 1) ? in->smd_a_ovr : (in->solvent ? in->solvent->alpha : 0.0),
        .smd_b = (in->smd_ovr_mask & 2) ? in->smd_b_ovr : (in->solvent ? in->solvent->beta : 0.0),
        .smd_g = (in->smd_ovr_mask & 4) ? in->smd_g_ovr : (in->solvent ? in->solvent->gamma : 0.0),
        .smd_phi = (in->smd_ovr_mask & 8) ? in->smd_phi_ovr : (in->solvent ? in->solvent->phi : 0.0),
        .smd_psi = (in->smd_ovr_mask & 16) ? in->smd_psi_ovr : (in->solvent ? in->solvent->psi : 0.0),
        .oniom_scale = in->oniom_scale,
        .grid_prune_tol = dflt.grid_prune_tol,
        .xc_ao_cut = dflt.xc_ao_cut,
        .xc_dens_cut = dflt.xc_dens_cut,
        .xc_fxc_cut = dflt.xc_fxc_cut,
        .scf_e_tol = dflt.scf_e_tol,
        .scf_diis_cmax = dflt.scf_diis_cmax,
        .scf_inc_max = dflt.scf_inc_max,
        .dfit_grad_tol = dflt.dfit_grad_tol,
        .cosx_screen_tol = dflt.cosx_screen_tol,
        .becke_cut = dflt.becke_cut,
        .cc_diis_max = dflt.cc_diis_max,
        .cc_schwarz_tol = dflt.cc_schwarz_tol,
        .cphf_tol = in->cphf_conv > 0.0 ? (double)in->cphf_conv : dflt.cphf_tol,
        .td_tol = in->td_conv > 0.0 ? in->td_conv : dflt.td_tol,
        .nmr_tol = dflt.nmr_tol,
        .cas_maxit = in->cas_maxcyc > 0 ? in->cas_maxcyc : dflt.cas_maxit,
        .scan_maxit = dflt.scan_maxit,
        .scan_gtol = dflt.scan_gtol,
    };
    if (in->disp_ovr_mask & 16)
        job->disp = in->disp;
    if (job->disp)
        d3_params(in->func, job->disp, &job->disp_s6, &job->disp_s8, &job->disp_a1, &job->disp_a2);
    if (in->disp_ovr_mask & 1)
        job->disp_s6 = in->disp_s6;
    if (in->disp_ovr_mask & 2)
        job->disp_s8 = in->disp_s8;
    if (in->disp_ovr_mask & 4)
        job->disp_a1 = in->disp_a1;
    if (in->disp_ovr_mask & 8)
        job->disp_a2 = in->disp_a2;

    memcpy(job->tv, in->tv, sizeof(in->tv));
    memcpy(job->efield, in->efield, sizeof(in->efield));
    return 0;
}

int g16_oniom_run(const gjf_job *in, const gdft_job *job, gdft_work work, int opt, double *fin, gdft_res *res, char *err, size_t cap) {
    gdft_oniom_spec sp = { .nlayers = in->oniom_layers, .embed = in->oniom_embed, .layer = in->oniom_layer, .link_host = in->oniom_link_host, .link_z = in->oniom_link_z, .link_scale = in->oniom_link_scale };
    g16_func *fs[3] = { 0 };
    for (int l = 0; l < in->oniom_layers; l++) {
        if (in->oniom_func[l] >= GJF_PM6 && in->oniom_func[l] <= GJF_DFTB) {
            for (int k = 0; k < l; k++)
                g16_func_close(fs[k]);
            return snprintf(err, cap, "unsupported NDDO layer method (only PM7 is parameterized)"), -1;
        }
        fs[l] = g16_func_open(in->oniom_func[l]);
        if (!fs[l]) {
            for (int k = 0; k < l; k++)
                g16_func_close(fs[k]);
            return -1;
        }
        sp.funcs[l] = (in->unres || in->rohf) ? &fs[l]->ufunc : &fs[l]->func;
        sp.bases[l] = in->oniom_basis[l];
        sp.nddo[l] = (in->oniom_func[l] >= GJF_PM7 && in->oniom_func[l] <= GJF_MNDO) ? (int)(in->oniom_func[l] - GJF_PM7 + 1) : 0;
        const libset *orb = load_set(sp.bases[l], err, cap);
        if (!orb) {
            for (int k = 0; k <= l; k++)
                g16_func_close(fs[k]);
            return -1;
        }
        sp.elems[l] = orb->elems;
        sp.nelems[l] = orb->nelem;
    }
    const int st = gdft_oniom_run(job, &sp, work, opt, fin, res);
    for (int l = 0; l < in->oniom_layers; l++)
        g16_func_close(fs[l]);
    return st;
}
