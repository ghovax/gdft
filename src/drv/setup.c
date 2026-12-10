/* libcint, libxc, BLAS and basis tables of a molecular job. */
#include "cint.h"
#include "cint_funcs.h"
#include "gdft/gdft_api.h"
#include "priv.h"
#include <stdio.h>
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

/* the all-electron range of the fitting sets, and the smallest core of a potential beyond it */
enum { FIT_ZMAX = 36,
    FIT_NCORE = 28 };

typedef void cint_opt_fn(CINTOpt **, int *, int, int *, int, double *);

enum { GDFT_MAX_XC = 4 };

struct gdft_func_handle {
    int nxc;
    xc_func_type xc[GDFT_MAX_XC];
    int64_t kinds[GDFT_MAX_XC];
    double wts[GDFT_MAX_XC];
    void *handles[GDFT_MAX_XC], *fns[GDFT_MAX_XC];
    /* spin-polarized objects for the second derivatives of excited states */
    int npol;
    xc_func_type pol[GDFT_MAX_XC];
    double pol_wts[GDFT_MAX_XC];
    void *pol_handles[GDFT_MAX_XC], *vxc[GDFT_MAX_XC], *fxc[GDFT_MAX_XC], *kxc[GDFT_MAX_XC];
    int fxc_kind[GDFT_MAX_XC];
    gdft_func func;
    /* the same functional over spin densities: spin-polarized libxc objects where libxc evaluates it */
    int nup;
    xc_func_type up[GDFT_MAX_XC];
    void *up_handles[GDFT_MAX_XC];
    gdft_func ufunc;
};

typedef struct {
    const char *name;
    int level, cnt, builtin;
    int xc_id[GDFT_MAX_XC], kind[GDFT_MAX_XC];
    double wt[GDFT_MAX_XC];
    double hyb_x;
} func_spec_t;

static const func_spec_t FUNC_SPECS[GDFT_FUNC_FUNC_COUNT] = {
    [GDFT_FUNC_HF] = { "HF", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GDFT_FUNC_SVWN5] = { "SVWN5", 0, 2, 0, { XC_LDA_X, XC_LDA_C_VWN }, { GDFT_XC_LDA, GDFT_XC_LDA }, { 1.0, 1.0 }, 0.0 },
    [GDFT_FUNC_PBE] = { "PBEPBE", 1, 2, 1, { 0, 0 }, { GDFT_XC_PBE_X, GDFT_XC_PBE_C }, { 1.0, 1.0 }, 0.0 },
    [GDFT_FUNC_BLYP] = { "BLYP", 1, 2, 0, { XC_GGA_X_B88, XC_GGA_C_LYP }, { GDFT_XC_GGA, GDFT_XC_GGA }, { 1.0, 1.0 }, 0.0 },
    [GDFT_FUNC_BP86] = { "BP86", 1, 2, 0, { XC_GGA_X_B88, XC_GGA_C_P86 }, { GDFT_XC_GGA, GDFT_XC_GGA }, { 1.0, 1.0 }, 0.0 },
    [GDFT_FUNC_OLYP] = { "OLYP", 1, 2, 0, { XC_GGA_X_OPTX, XC_GGA_C_LYP }, { GDFT_XC_GGA, GDFT_XC_GGA }, { 1.0, 1.0 }, 0.0 },
    [GDFT_FUNC_PW91] = { "PW91PW91", 1, 2, 0, { XC_GGA_X_PW91, XC_GGA_C_PW91 }, { GDFT_XC_GGA, GDFT_XC_GGA }, { 1.0, 1.0 }, 0.0 },
    [GDFT_FUNC_B3LYP] = { "B3LYP", 1, 1, 0, { XC_HYB_GGA_XC_B3LYP, 0 }, { GDFT_XC_B3LYP, 0 }, { 1.0, 0.0 }, 0.0 },
    [GDFT_FUNC_PBE0] = { "PBE1PBE", 1, 2, 1, { 0, 0 }, { GDFT_XC_PBE_X, GDFT_XC_PBE_C }, { 0.75, 1.0 }, 0.25 },
    [GDFT_FUNC_B3PW91] = { "B3PW91", 1, 1, 0, { XC_HYB_GGA_XC_B3PW91, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GDFT_FUNC_B3P86] = { "B3P86", 1, 1, 0, { XC_HYB_GGA_XC_B3P86, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GDFT_FUNC_O3LYP] = { "O3LYP", 1, 1, 0, { XC_HYB_GGA_XC_O3LYP, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GDFT_FUNC_BHANDHLYP] = { "BHandHLYP", 1, 1, 0, { XC_HYB_GGA_XC_BHANDHLYP, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GDFT_FUNC_CAM_B3LYP] = { "CAM-B3LYP", 1, 1, 0, { XC_HYB_GGA_XC_CAM_B3LYP, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GDFT_FUNC_WB97XD] = { "wB97XD", 1, 1, 0, { XC_HYB_GGA_XC_WB97X_D, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GDFT_FUNC_B2PLYP] = { "B2PLYP", 1, 2, 0, { XC_GGA_X_B88, XC_GGA_C_LYP }, { GDFT_XC_GGA, GDFT_XC_GGA }, { 0.47, 0.73 }, 0.53 },
    [GDFT_FUNC_B2PLYPD3] = { "B2PLYPD3", 1, 2, 0, { XC_GGA_X_B88, XC_GGA_C_LYP }, { GDFT_XC_GGA, GDFT_XC_GGA }, { 0.47, 0.73 }, 0.53 },
    [GDFT_FUNC_MP2] = { "MP2", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GDFT_FUNC_CCSD] = { "CCSD", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GDFT_FUNC_CCSDT] = { "CCSD(T)", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GDFT_FUNC_CASSCF] = { "CASSCF", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GDFT_FUNC_MRCI] = { "MRCI", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GDFT_FUNC_MP3] = { "MP3", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GDFT_FUNC_MP4] = { "MP4", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GDFT_FUNC_MP4SDQ] = { "MP4(SDQ)", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GDFT_FUNC_CISD] = { "CISD", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GDFT_FUNC_QCISD] = { "QCISD", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GDFT_FUNC_QCISDT] = { "QCISD(T)", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GDFT_FUNC_EOMCCSD] = { "EOMCCSD", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GDFT_FUNC_SACCI] = { "SAC-CI", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GDFT_FUNC_G3] = { "G3", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GDFT_FUNC_G4] = { "G4", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GDFT_FUNC_CBSQB3] = { "CBS-QB3", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GDFT_FUNC_W1U] = { "W1U", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 1.0 },
    [GDFT_FUNC_TPSS] = { "TPSS", 2, 2, 0, { XC_MGGA_X_TPSS, XC_MGGA_C_TPSS }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GDFT_FUNC_SCAN] = { "SCAN", 2, 2, 0, { XC_MGGA_X_SCAN, XC_MGGA_C_SCAN }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GDFT_FUNC_M06L] = { "M06L", 2, 2, 0, { XC_MGGA_X_M06_L, XC_MGGA_C_M06_L }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GDFT_FUNC_TPSSH] = { "TPSSh", 2, 1, 0, { XC_HYB_MGGA_XC_TPSSH, 0 }, { GDFT_XC_MGGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GDFT_FUNC_M06] = { "M06", 2, 2, 0, { XC_HYB_MGGA_X_M06, XC_MGGA_C_M06 }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GDFT_FUNC_M062X] = { "M062X", 2, 2, 0, { XC_HYB_MGGA_X_M06_2X, XC_MGGA_C_M06_2X }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GDFT_FUNC_LC_WPBE] = { "LC-wPBE", 1, 1, 0, { XC_HYB_GGA_XC_LC_WPBE, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GDFT_FUNC_LC_WHPBE] = { "LC-wHPBE", 1, 1, 0, { XC_HYB_GGA_XC_LRC_WPBEH, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GDFT_FUNC_LC_BLYP] = { "LC-BLYP", 1, 1, 0, { XC_HYB_GGA_XC_LC_BLYP, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GDFT_FUNC_HSE06] = { "HSEH1PBE", 1, 1, 0, { XC_HYB_GGA_XC_HSE06, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GDFT_FUNC_B97D] = { "B97D", 1, 1, 0, { XC_GGA_XC_B97_D, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GDFT_FUNC_B97D3] = { "B97D3", 1, 1, 0, { XC_GGA_XC_B97_D, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GDFT_FUNC_MPW1PW91] = { "mPW1PW91", 1, 1, 0, { XC_HYB_GGA_XC_MPW1PW, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GDFT_FUNC_MPW1PBE] = { "mPW1PBE", 1, 1, 0, { XC_HYB_GGA_XC_MPW1PBE, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GDFT_FUNC_MPW1LYP] = { "mPW1LYP", 1, 1, 0, { XC_HYB_GGA_XC_MPW1LYP, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GDFT_FUNC_MPW1K] = { "mPW1K", 1, 1, 0, { XC_HYB_GGA_XC_MPW1K, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GDFT_FUNC_R2SCAN] = { "r2SCAN", 2, 2, 0, { XC_MGGA_X_R2SCAN, XC_MGGA_C_R2SCAN }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GDFT_FUNC_BMK] = { "BMK", 2, 2, 0, { XC_HYB_MGGA_X_BMK, XC_GGA_C_BMK }, { GDFT_XC_MGGA, GDFT_XC_GGA }, { 1.0, 1.0 }, 0.0 },
    [GDFT_FUNC_MN15] = { "MN15", 2, 2, 0, { XC_HYB_MGGA_X_MN15, XC_MGGA_C_MN15 }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GDFT_FUNC_MN15L] = { "MN15L", 2, 2, 0, { XC_MGGA_X_MN15_L, XC_MGGA_C_MN15_L }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GDFT_FUNC_M11] = { "M11", 2, 2, 0, { XC_HYB_MGGA_X_M11, XC_MGGA_C_M11 }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GDFT_FUNC_M11L] = { "M11L", 2, 2, 0, { XC_MGGA_X_M11_L, XC_MGGA_C_M11_L }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GDFT_FUNC_M06HF] = { "M06HF", 2, 2, 0, { XC_HYB_MGGA_X_M06_HF, XC_MGGA_C_M06_HF }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GDFT_FUNC_M05] = { "M05", 2, 2, 0, { XC_HYB_MGGA_X_M05, XC_MGGA_C_M05 }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GDFT_FUNC_M052X] = { "M052X", 2, 2, 0, { XC_HYB_MGGA_X_M05_2X, XC_MGGA_C_M05_2X }, { GDFT_XC_MGGA, GDFT_XC_MGGA }, { 1.0, 1.0 }, 0.0 },
    [GDFT_FUNC_WB97X] = { "wB97X", 1, 1, 0, { XC_HYB_GGA_XC_WB97X, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GDFT_FUNC_WB97] = { "wB97", 1, 1, 0, { XC_HYB_GGA_XC_WB97, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GDFT_FUNC_X3LYP] = { "X3LYP", 1, 1, 0, { XC_HYB_GGA_XC_X3LYP, 0 }, { GDFT_XC_GGA, 0 }, { 1.0, 0.0 }, 0.0 },
    [GDFT_FUNC_SOGGA11] = { "SOGGA11", 1, 2, 0, { XC_GGA_X_SOGGA11, XC_GGA_C_SOGGA11 }, { GDFT_XC_GGA, GDFT_XC_GGA }, { 1.0, 1.0 }, 0.0 },
    [GDFT_FUNC_SOGGA11X] = { "SOGGA11X", 1, 2, 0, { XC_HYB_GGA_X_SOGGA11_X, XC_GGA_C_SOGGA11_X }, { GDFT_XC_GGA, GDFT_XC_GGA }, { 1.0, 1.0 }, 0.0 },
    [GDFT_FUNC_PBE0DH] = { "PBE0-DH", 1, 2, 0, { XC_GGA_X_PBE, XC_GGA_C_PBE }, { GDFT_XC_GGA, GDFT_XC_GGA }, { 0.50, 0.875 }, 0.50 },
    [GDFT_FUNC_MPW2PLYP] = { "mPW2PLYP", 1, 2, 0, { XC_GGA_X_MPW91, XC_GGA_C_LYP }, { GDFT_XC_GGA, GDFT_XC_GGA }, { 0.45, 0.75 }, 0.55 },
    [GDFT_FUNC_PM7] = { "PM7", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 0.0 },
    [GDFT_FUNC_PM6] = { "PM6", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 0.0 },
    [GDFT_FUNC_AM1] = { "AM1", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 0.0 },
    [GDFT_FUNC_MNDO] = { "MNDO", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 0.0 },
    [GDFT_FUNC_PM3] = { "PM3", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 0.0 },
    [GDFT_FUNC_ZINDO] = { "ZINDO", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 0.0 },
    [GDFT_FUNC_INDO] = { "INDO", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 0.0 },
    [GDFT_FUNC_CNDO] = { "CNDO", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 0.0 },
    [GDFT_FUNC_DFTB] = { "DFTB", 0, 0, 1, { 0, 0 }, { 0, 0 }, { 0.0, 0.0 }, 0.0 },
    [GDFT_FUNC_DD_SVWN] = { "DD-SVWN", 0, 2, 0, { XC_LDA_X, XC_LDA_C_VWN }, { GDFT_XC_LDA, GDFT_XC_LDA }, { 0.5, 0.7071 }, 0.5 },
    [GDFT_FUNC_DD_BLYP] = { "DD-BLYP", 1, 2, 0, { XC_GGA_X_B88, XC_GGA_C_LYP }, { GDFT_XC_GGA, GDFT_XC_GGA }, { 0.5, 0.7071 }, 0.5 },
    [GDFT_FUNC_DS_SVWN] = { "DS-SVWN", 0, 2, 0, { XC_LDA_X, XC_LDA_C_VWN }, { GDFT_XC_LDA, GDFT_XC_LDA }, { 0.5, 0.7071 }, 0.5 },
    [GDFT_FUNC_DS_EX_VWN] = { "DS-EX-VWN", 0, 1, 0, { XC_LDA_C_VWN, 0 }, { GDFT_XC_LDA, 0 }, { 0.7071, 0.0 }, 1.0 },
    [GDFT_FUNC_DS_EX_LYP] = { "DS-EX-LYP", 1, 1, 0, { XC_GGA_C_LYP, 0 }, { GDFT_XC_GGA, 0 }, { 0.7071, 0.0 }, 1.0 },
    [GDFT_FUNC_DDFT_VWN] = { "DDFT-VWN", 0, 2, 0, { XC_LDA_X, XC_LDA_C_VWN }, { GDFT_XC_LDA, GDFT_XC_LDA }, { 0.1, 0.7071 }, 0.9 },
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
static int open_unres(gdft_func_handle *f, const func_spec_t *sp) {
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

static int open_resp(gdft_func_handle *f, gdft_func_id id, const func_spec_t *sp) {
    int cnt = sp->cnt;
    for (int i = 0; i < cnt; i++)
        f->pol_wts[i] = sp->wt[i];
    if (id == GDFT_FUNC_B3LYP && sp->kind[0] == GDFT_XC_B3LYP) {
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
    for (int i = 0; (sp->builtin || (id == GDFT_FUNC_B3LYP && sp->kind[0] == GDFT_XC_B3LYP)) && i < cnt; i++) {
        const int xc_id = id == GDFT_FUNC_B3LYP ? XC_HYB_GGA_XC_B3LYP : (i ? XC_GGA_C_PBE : XC_GGA_X_PBE);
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
static gdft_func_handle *func_open_sp(gdft_func_id id, const func_spec_t *sp) {
    gdft_func_handle *f = calloc(1, sizeof(*f));
    if (!f)
        return NULL;
    f->func.is_dft = 1;
    f->func.level = sp->level;
    f->func.hyb_x = sp->hyb_x;
    if (id == GDFT_FUNC_B2PLYP || id == GDFT_FUNC_B2PLYPD3)
        f->func.mp2_wt = 0.27;
    else if (id == GDFT_FUNC_PBE0DH)
        f->func.mp2_wt = 0.125;
    else if (id == GDFT_FUNC_MPW2PLYP)
        f->func.mp2_wt = 0.25;
    for (int i = 0; i < sp->cnt; i++) {
        f->kinds[i] = sp->kind[i];
        f->wts[i] = sp->wt[i];
        if (!sp->builtin) {
            if (xc_func_init(&f->xc[i], sp->xc_id[i], XC_UNPOLARIZED))
                return gdft_func_close(f), NULL;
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
        return gdft_func_close(f), NULL;
    return f;
}

gdft_func_handle *gdft_func_open(gdft_func_id id) {
    if (id == GDFT_FUNC_HF || (id >= GDFT_FUNC_MP2 && id <= GDFT_FUNC_W1U) || (id >= GDFT_FUNC_PM7 && id <= GDFT_FUNC_DFTB)) {
        gdft_func_handle *f = calloc(1, sizeof(*f));
        if (!f)
            return NULL;
        f->func.hyb_x = ((id >= GDFT_FUNC_PM7 && id <= GDFT_FUNC_DFTB)) ? 0.0 : 1.0, f->ufunc = f->func;
        return f;
    }
    return func_open_sp(id, &FUNC_SPECS[id]);
}

void gdft_func_close(gdft_func_handle *f) {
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

const gdft_func *gdft_func_get(const gdft_func_handle *f, int unres) {
    return unres ? &f->ufunc : &f->func;
}

enum { GDFT_PATH = 4096 };
static char GDFT_CUSTOM_BASIS_DIR[GDFT_PATH];

void gdft_basis_set_dir(const char *dir) {
    if (!dir || !dir[0]) {
        GDFT_CUSTOM_BASIS_DIR[0] = '\0';
        return;
    }
    snprintf(GDFT_CUSTOM_BASIS_DIR, sizeof(GDFT_CUSTOM_BASIS_DIR), "%s", dir);
}

static const char *gdft_basis_dir(void) {
    if (GDFT_CUSTOM_BASIS_DIR[0])
        return GDFT_CUSTOM_BASIS_DIR;
#ifdef GDFT_BASIS_DIR
    return GDFT_BASIS_DIR;
#else
    return "basis";
#endif
}

static const struct {
    const char *name, *basis, *label;
} BASES[] = {
    { "sto-3g", "sto3g", "STO-3G" },
    { "sto3g", "sto3g", "STO-3G" },
    { "sto-3g*", "sto3gs", "STO-3G*" },
    { "sto3g*", "sto3gs", "STO-3G*" },
    { "def2svp", "def2svp", "def2SVP" },
    { "def2-svp", "def2svp", "Def2SVP" },
    { "6-31g*", "631gs", "6-31G(d)" },
    { "6-31g(d)", "631gs", "6-31G(d)" },
    { "6-31g**", "631gss", "6-31G(d,p)" },
    { "6-31g(d,p)", "631gss", "6-31G(d,p)" },
    { "sto-2g", "sto2g", "STO-2G" },
    { "sto2g", "sto2g", "STO-2G" },
    { "sto-4g", "sto4g", "STO-4G" },
    { "sto4g", "sto4g", "STO-4G" },
    { "sto-6g", "sto6g", "STO-6G" },
    { "sto6g", "sto6g", "STO-6G" },
    { "3-21g", "321g", "3-21G" },
    { "321g", "321g", "3-21G" },
    { "3-21g*", "321gs", "3-21G*" },
    { "3-21+g", "321pg", "3-21+G" },
    { "3-21+g*", "321pgs", "3-21+G*" },
    { "3-21++g", "321ppg", "3-21++G" },
    { "3-21++g*", "321ppgs", "3-21++G*" },
    { "4-31g", "431g", "4-31G" },
    { "431g", "431g", "4-31G" },
    { "6-21g", "621g", "6-21G" },
    { "621g", "621g", "6-21G" },
    { "6-31g", "631g", "6-31G" },
    { "631g", "631g", "6-31G" },
    { "6-31+g", "631pg", "6-31+G" },
    { "6-31++g", "631ppg", "6-31++G" },
    { "6-31+g*", "631pgs", "6-31+G(d)" },
    { "6-31+g(d)", "631pgs", "6-31+G(d)" },
    { "6-31++g*", "631ppgs", "6-31++G(d)" },
    { "6-31++g(d)", "631ppgs", "6-31++G(d)" },
    { "6-31+g**", "631pgss", "6-31+G(d,p)" },
    { "6-31+g(d,p)", "631pgss", "6-31+G(d,p)" },
    { "6-31++g**", "631ppgss", "6-31++G(d,p)" },
    { "6-31++g(d,p)", "631ppgss", "6-31++G(d,p)" },
    { "6-31g(d')", "631gdp", "6-31G(d')" },
    { "6-31g\xe2\x80\xa0", "631gdp", "6-31G(d')" },
    { "6-31g(d',p')", "631gdpp", "6-31G(d',p')" },
    { "6-31g\xe2\x80\xa1", "631gdpp", "6-31G(d',p')" },
    { "6-31g(2df,p)", "631g2dfp", "6-31G(2df,p)" },
    { "6-31g(3df,3pd)", "631g3df3pd", "6-31G(3df,3pd)" },
    { "6-31g(2d)", "pople:631:0:2d:0", "6-31G(2d)" },
    { "6-31g(2d,p)", "pople:631:0:2d:1p", "6-31G(2d,p)" },
    { "6-31g(2d,2p)", "pople:631:0:2d:2p", "6-31G(2d,2p)" },
    { "6-31g(2df,2p)", "pople:631:0:2df:2p", "6-31G(2df,2p)" },
    { "6-31g(2df,2pd)", "pople:631:0:2df:2pd", "6-31G(2df,2pd)" },
    { "6-31g(3df,2p)", "pople:631:0:3df:2p", "6-31G(3df,2p)" },
    { "6-31+g(2d)", "pople:631:1:2d:0", "6-31+G(2d)" },
    { "6-31+g(2d,p)", "pople:631:1:2d:1p", "6-31+G(2d,p)" },
    { "6-31+g(2d,2p)", "pople:631:1:2d:2p", "6-31+G(2d,2p)" },
    { "6-31+g(2df,p)", "pople:631:1:2df:1p", "6-31+G(2df,p)" },
    { "6-31+g(2df,2p)", "pople:631:1:2df:2p", "6-31+G(2df,2p)" },
    { "6-31+g(2df,2pd)", "pople:631:1:2df:2pd", "6-31+G(2df,2pd)" },
    { "6-31+g(3df,2p)", "pople:631:1:3df:2p", "6-31+G(3df,2p)" },
    { "6-31+g(3df,3pd)", "pople:631:1:3df:3pd", "6-31+G(3df,3pd)" },
    { "6-31++g(2d,p)", "pople:631:2:2d:1p", "6-31++G(2d,p)" },
    { "6-31++g(2d,2p)", "pople:631:2:2d:2p", "6-31++G(2d,2p)" },
    { "6-31++g(2df,p)", "pople:631:2:2df:1p", "6-31++G(2df,p)" },
    { "6-31++g(2df,2pd)", "pople:631:2:2df:2pd", "6-31++G(2df,2pd)" },
    { "6-31++g(3df,2p)", "pople:631:2:3df:2p", "6-31++G(3df,2p)" },
    { "6-31++g(3df,3pd)", "pople:631:2:3df:3pd", "6-31++G(3df,3pd)" },
    { "6-311g", "6311g", "6-311G" },
    { "mc-311g", "6311g", "MC-311G" },
    { "mc-311g*", "6311gs", "MC-311G(d)" },
    { "mc-311g**", "6311gss", "MC-311G(d,p)" },
    { "mc-311+g*", "6311pgs", "MC-311+G(d)" },
    { "mc-311+g**", "6311pgss", "MC-311+G(d,p)" },
    { "mc-311++g**", "6311ppgss", "MC-311++G(d,p)" },
    { "cbsb7", "cbsb7", "CBSB7" },
    { "6-311g(2d,d,p)", "cbsb7", "CBSB7" },
    { "6-311+g", "6311pg", "6-311+G" },
    { "6-311++g", "6311ppg", "6-311++G" },
    { "6-311g*", "6311gs", "6-311G(d)" },
    { "6-311g(d)", "6311gs", "6-311G(d)" },
    { "6-311g**", "6311gss", "6-311G(d,p)" },
    { "6-311g(d,p)", "6311gss", "6-311G(d,p)" },
    { "6-311+g*", "6311pgs", "6-311+G(d)" },
    { "6-311+g(d)", "6311pgs", "6-311+G(d)" },
    { "6-311++g*", "6311ppgs", "6-311++G(d)" },
    { "6-311++g(d)", "6311ppgs", "6-311++G(d)" },
    { "6-311+g**", "6311pgss", "6-311+G(d,p)" },
    { "6-311+g(d,p)", "6311pgss", "6-311+G(d,p)" },
    { "6-311++g**", "6311ppgss", "6-311++G(d,p)" },
    { "6-311++g(d,p)", "6311ppgss", "6-311++G(d,p)" },
    { "6-311+g(2d,p)", "6311pg2dp", "6-311+G(2d,p)" },
    { "6-311g(2df,2pd)", "6311g2df2pd", "6-311G(2df,2pd)" },
    { "6-311++g(2d,2p)", "6311ppg2d2p", "6-311++G(2d,2p)" },
    { "6-311++g(3df,3pd)", "6311ppg3df3pd", "6-311++G(3df,3pd)" },
    { "6-311g(2d)", "pople:6311:0:2d:0", "6-311G(2d)" },
    { "6-311g(2d,p)", "pople:6311:0:2d:1p", "6-311G(2d,p)" },
    { "6-311g(2d,2p)", "pople:6311:0:2d:2p", "6-311G(2d,2p)" },
    { "6-311g(2df,p)", "pople:6311:0:2df:1p", "6-311G(2df,p)" },
    { "6-311g(2df,2p)", "pople:6311:0:2df:2p", "6-311G(2df,2p)" },
    { "6-311g(3df,2p)", "pople:6311:0:3df:2p", "6-311G(3df,2p)" },
    { "6-311g(3df,3pd)", "pople:6311:0:3df:3pd", "6-311G(3df,3pd)" },
    { "6-311+g(2d)", "pople:6311:1:2d:0", "6-311+G(2d)" },
    { "6-311+g(2d,2p)", "pople:6311:1:2d:2p", "6-311+G(2d,2p)" },
    { "6-311+g(2df,p)", "pople:6311:1:2df:1p", "6-311+G(2df,p)" },
    { "6-311+g(2df,2p)", "pople:6311:1:2df:2p", "6-311+G(2df,2p)" },
    { "6-311+g(2df,2pd)", "pople:6311:1:2df:2pd", "6-311+G(2df,2pd)" },
    { "6-311+g(3df,2p)", "pople:6311:1:3df:2p", "6-311+G(3df,2p)" },
    { "6-311+g(3df,3pd)", "pople:6311:1:3df:3pd", "6-311+G(3df,3pd)" },
    { "6-311++g(2d,p)", "pople:6311:2:2d:1p", "6-311++G(2d,p)" },
    { "6-311++g(2df,p)", "pople:6311:2:2df:1p", "6-311++G(2df,p)" },
    { "6-311++g(2df,2p)", "pople:6311:2:2df:2p", "6-311++G(2df,2p)" },
    { "6-311++g(2df,2pd)", "pople:6311:2:2df:2pd", "6-311++G(2df,2pd)" },
    { "6-311++g(3df,2p)", "pople:6311:2:3df:2p", "6-311++G(3df,2p)" },
    { "sv", "sv", "SV" },
    { "svp", "svp", "SVP" },
    { "tzv", "tzv", "TZV" },
    { "tzvp", "tzvp", "TZVP" },
    { "qzvp", "def2qzvp", "QZVP" },
    { "def2-sv", "def2sv", "Def2SV" },
    { "def2sv", "def2sv", "Def2SV" },
    { "def2-sv(p)", "def2svpp", "Def2SVPP" },
    { "def2sv(p)", "def2svpp", "Def2SVPP" },
    { "def2-svpp", "def2svpp", "Def2SVPP" },
    { "def2svpp", "def2svpp", "Def2SVPP" },
    { "def2-svpd", "def2svpd", "Def2SVPD" },
    { "def2svpd", "def2svpd", "Def2SVPD" },
    { "def2-tzv", "def2tzv", "Def2TZV" },
    { "def2tzv", "def2tzv", "Def2TZV" },
    { "def2-tzvp", "def2tzvp", "Def2TZVP" },
    { "def2tzvp", "def2tzvp", "Def2TZVP" },
    { "def2-tzvpd", "def2tzvpd", "Def2TZVPD" },
    { "def2tzvpd", "def2tzvpd", "Def2TZVPD" },
    { "def2-tzvpp", "def2tzvpp", "Def2TZVPP" },
    { "def2tzvpp", "def2tzvpp", "Def2TZVPP" },
    { "def2-tzvppd", "def2tzvppd", "Def2TZVPPD" },
    { "def2tzvppd", "def2tzvppd", "Def2TZVPPD" },
    { "def2-qzv", "def2qzv", "Def2QZV" },
    { "def2qzv", "def2qzv", "Def2QZV" },
    { "def2-qzvp", "def2qzvp", "Def2QZVP" },
    { "def2qzvp", "def2qzvp", "Def2QZVP" },
    { "def2-qzvpp", "def2qzvpp", "Def2QZVPP" },
    { "def2qzvpp", "def2qzvpp", "Def2QZVPP" },
    { "def2-qzvpd", "def2qzvpd", "Def2QZVPD" },
    { "def2qzvpd", "def2qzvpd", "Def2QZVPD" },
    { "def2-qzvppd", "def2qzvppd", "Def2QZVPPD" },
    { "def2qzvppd", "def2qzvppd", "Def2QZVPPD" },
    { "cc-pvdz", "ccpvdz", "cc-pVDZ" },
    { "ccpvdz", "ccpvdz", "cc-pVDZ" },
    { "cc-pvtz", "ccpvtz", "cc-pVTZ" },
    { "ccpvtz", "ccpvtz", "cc-pVTZ" },
    { "cc-pvqz", "ccpvqz", "cc-pVQZ" },
    { "ccpvqz", "ccpvqz", "cc-pVQZ" },
    { "cc-pv5z", "ccpv5z", "cc-pV5Z" },
    { "ccpv5z", "ccpv5z", "cc-pV5Z" },
    { "cc-pv6z", "ccpv6z", "cc-pV6Z" },
    { "ccpv6z", "ccpv6z", "cc-pV6Z" },
    { "aug-cc-pvdz", "augccpvdz", "aug-cc-pVDZ" },
    { "augccpvdz", "augccpvdz", "aug-cc-pVDZ" },
    { "aug-cc-pvtz", "augccpvtz", "aug-cc-pVTZ" },
    { "augccpvtz", "augccpvtz", "aug-cc-pVTZ" },
    { "aug-cc-pvqz", "augccpvqz", "aug-cc-pVQZ" },
    { "augccpvqz", "augccpvqz", "aug-cc-pVQZ" },
    { "aug-cc-pv5z", "augccpv5z", "aug-cc-pV5Z" },
    { "augccpv5z", "augccpv5z", "aug-cc-pV5Z" },
    { "aug-cc-pv6z", "augccpv6z", "aug-cc-pV6Z" },
    { "augccpv6z", "augccpv6z", "aug-cc-pV6Z" },
    { "spaug-cc-pvdz", "spaugccpvdz", "spAug-cc-pVDZ" },
    { "spaug-cc-pvtz", "spaugccpvtz", "spAug-cc-pVTZ" },
    { "spaug-cc-pvqz", "spaugccpvqz", "spAug-cc-pVQZ" },
    { "daug-cc-pvdz", "daugccpvdz", "dAug-cc-pVDZ" },
    { "d-aug-cc-pvdz", "daugccpvdz", "dAug-cc-pVDZ" },
    { "daug-cc-pvtz", "daugccpvtz", "dAug-cc-pVTZ" },
    { "d-aug-cc-pvtz", "daugccpvtz", "dAug-cc-pVTZ" },
    { "daug-cc-pvqz", "daugccpvqz", "dAug-cc-pVQZ" },
    { "d-aug-cc-pvqz", "daugccpvqz", "dAug-cc-pVQZ" },
    { "jul-cc-pvdz", "julccpvdz", "Jul-cc-pVDZ" },
    { "jul-cc-pvtz", "julccpvtz", "Jul-cc-pVTZ" },
    { "jul-cc-pvqz", "julccpvqz", "Jul-cc-pVQZ" },
    { "jun-cc-pvdz", "junccpvdz", "Jun-cc-pVDZ" },
    { "jun-cc-pvtz", "junccpvtz", "Jun-cc-pVTZ" },
    { "jun-cc-pvqz", "junccpvqz", "Jun-cc-pVQZ" },
    { "may-cc-pvdz", "mayccpvdz", "May-cc-pVDZ" },
    { "may-cc-pvtz", "mayccpvtz", "May-cc-pVTZ" },
    { "may-cc-pvqz", "mayccpvqz", "May-cc-pVQZ" },
    { "apr-cc-pvdz", "aprccpvdz", "Apr-cc-pVDZ" },
    { "apr-cc-pvtz", "aprccpvtz", "Apr-cc-pVTZ" },
    { "apr-cc-pvqz", "aprccpvqz", "Apr-cc-pVQZ" },
    { "tjul-cc-pvdz", "tjulccpvdz", "TJul-cc-pVDZ" },
    { "tjul-cc-pvtz", "tjulccpvtz", "TJul-cc-pVTZ" },
    { "tjul-cc-pvqz", "tjulccpvqz", "TJul-cc-pVQZ" },
    { "tjun-cc-pvdz", "tjunccpvdz", "TJun-cc-pVDZ" },
    { "tjun-cc-pvtz", "tjunccpvtz", "TJun-cc-pVTZ" },
    { "tjun-cc-pvqz", "tjunccpvqz", "TJun-cc-pVQZ" },
    { "tmay-cc-pvdz", "tmayccpvdz", "TMay-cc-pVDZ" },
    { "tmay-cc-pvtz", "tmayccpvtz", "TMay-cc-pVTZ" },
    { "tmay-cc-pvqz", "tmayccpvqz", "TMay-cc-pVQZ" },
    { "tapr-cc-pvdz", "taprccpvdz", "TApr-cc-pVDZ" },
    { "tapr-cc-pvtz", "taprccpvtz", "TApr-cc-pVTZ" },
    { "tapr-cc-pvqz", "taprccpvqz", "TApr-cc-pVQZ" },
    { "d95", "d95", "D95" },
    { "d95v", "d95v", "D95V" },
    { "shc", "shc", "SHC" },
    { "sec", "shc", "SEC" },
    { "cep-4g", "cep4g", "CEP-4G" },
    { "cep4g", "cep4g", "CEP-4G" },
    { "cep-31g", "cep31g", "CEP-31G" },
    { "cep31g", "cep31g", "CEP-31G" },
    { "cep-121g", "cep121g", "CEP-121G" },
    { "cep121g", "cep121g", "CEP-121G" },
    { "lanl2dz", "lanl2dz", "LANL2DZ" },
    { "lanl2mb", "lanl2mb", "LANL2MB" },
    { "sdd", "sdd", "SDD" },
    { "oldsdd", "sdd", "OldSDD" },
    { "sddall", "sddall", "SDDAll" },
    { "midix", "midix", "MidiX" },
    { "midi!", "midix", "MIDI!" },
    { "midi", "midix", "MIDI!" },
    { "epr-ii", "eprii", "EPR-II" },
    { "eprii", "eprii", "EPR-II" },
    { "epr-iii", "epriii", "EPR-III" },
    { "epriii", "epriii", "EPR-III" },
    { "mtsmall", "mtsmall", "MTSmall" },
    { "dgdzvp", "dgdzvp", "DGDZVP" },
    { "dgdzvp2", "dgdzvp2", "DGDZVP2" },
    { "dgtzvp", "dgtzvp", "DGTZVP" },
    { "ugbs", "ugbs", "UGBS" },
    { "ugbs+", "ugbs:0:0:1", "UGBS+" },
    { "ugbs++", "ugbs:0:0:2", "UGBS++" },
    { "ugbs2+", "ugbs:0:0:3", "UGBS2+" },
    { "ugbs2++", "ugbs:0:0:4", "UGBS2++" },
    { "ugbs1p", "ugbs:1:P:0", "UGBS1P" },
    { "ugbs1p+", "ugbs:1:P:1", "UGBS1P+" },
    { "ugbs1p++", "ugbs:1:P:2", "UGBS1P++" },
    { "ugbs1p2+", "ugbs:1:P:3", "UGBS1P2+" },
    { "ugbs1p2++", "ugbs:1:P:4", "UGBS1P2++" },
    { "ugbs1v", "ugbs:1:V:0", "UGBS1V" },
    { "ugbs1v+", "ugbs:1:V:1", "UGBS1V+" },
    { "ugbs1v++", "ugbs:1:V:2", "UGBS1V++" },
    { "ugbs1v2+", "ugbs:1:V:3", "UGBS1V2+" },
    { "ugbs1v2++", "ugbs:1:V:4", "UGBS1V2++" },
    { "ugbs1o", "ugbs:1:O:0", "UGBS1O" },
    { "ugbs1o+", "ugbs:1:O:1", "UGBS1O+" },
    { "ugbs1o++", "ugbs:1:O:2", "UGBS1O++" },
    { "ugbs1o2+", "ugbs:1:O:3", "UGBS1O2+" },
    { "ugbs1o2++", "ugbs:1:O:4", "UGBS1O2++" },
    { "ugbs2p", "ugbs:2:P:0", "UGBS2P" },
    { "ugbs2p+", "ugbs:2:P:1", "UGBS2P+" },
    { "ugbs2p++", "ugbs:2:P:2", "UGBS2P++" },
    { "ugbs2p2+", "ugbs:2:P:3", "UGBS2P2+" },
    { "ugbs2p2++", "ugbs:2:P:4", "UGBS2P2++" },
    { "ugbs2v", "ugbs:2:V:0", "UGBS2V" },
    { "ugbs2v+", "ugbs:2:V:1", "UGBS2V+" },
    { "ugbs2v++", "ugbs:2:V:2", "UGBS2V++" },
    { "ugbs2v2+", "ugbs:2:V:3", "UGBS2V2+" },
    { "ugbs2v2++", "ugbs:2:V:4", "UGBS2V2++" },
    { "ugbs2o", "ugbs:2:O:0", "UGBS2O" },
    { "ugbs2o+", "ugbs:2:O:1", "UGBS2O+" },
    { "ugbs2o++", "ugbs:2:O:2", "UGBS2O++" },
    { "ugbs2o2+", "ugbs:2:O:3", "UGBS2O2+" },
    { "ugbs2o2++", "ugbs:2:O:4", "UGBS2O2++" },
    { "ugbs3p", "ugbs:3:P:0", "UGBS3P" },
    { "ugbs3p+", "ugbs:3:P:1", "UGBS3P+" },
    { "ugbs3p++", "ugbs:3:P:2", "UGBS3P++" },
    { "ugbs3p2+", "ugbs:3:P:3", "UGBS3P2+" },
    { "ugbs3p2++", "ugbs:3:P:4", "UGBS3P2++" },
    { "ugbs3v", "ugbs:3:V:0", "UGBS3V" },
    { "ugbs3v+", "ugbs:3:V:1", "UGBS3V+" },
    { "ugbs3v++", "ugbs:3:V:2", "UGBS3V++" },
    { "ugbs3v2+", "ugbs:3:V:3", "UGBS3V2+" },
    { "ugbs3v2++", "ugbs:3:V:4", "UGBS3V2++" },
    { "ugbs3o", "ugbs:3:O:0", "UGBS3O" },
    { "ugbs3o+", "ugbs:3:O:1", "UGBS3O+" },
    { "ugbs3o++", "ugbs:3:O:2", "UGBS3O++" },
    { "ugbs3o2+", "ugbs:3:O:3", "UGBS3O2+" },
    { "ugbs3o2++", "ugbs:3:O:4", "UGBS3O2++" },
    { "gen", "gen", "Gen" },
    { "genecp", "gen", "GenECP" },
};

const char *gdft_basis_key(const char *name) {
    if (!name || !name[0])
        return NULL;
    for (size_t i = 0; i < sizeof(BASES) / sizeof(BASES[0]); i++)
        if (!strcasecmp(name, BASES[i].name))
            return BASES[i].basis;
    return NULL;
}

int gdft_basis_exists(const char *name) {
    return gdft_basis_key(name) != NULL ? 1 : 0;
}

static int norm_eq(const char *a, const char *b) {
    if (!a || !b)
        return 0;
    while (*a || *b) {
        while (*a == '-' || *a == '_' || *a == ' ')
            a++;
        while (*b == '-' || *b == '_' || *b == ' ')
            b++;
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b))
            return 0;
        if (*a)
            a++;
        if (*b)
            b++;
    }
    return 1;
}

int gdft_func_resolve(const char *name, gdft_func_id *out) {
    static const struct {
        const char *alias;
        gdft_func_id id;
    } TBL[] = {
        { "hf", GDFT_FUNC_HF },
        { "lda", GDFT_FUNC_SVWN5 },
        { "lsda", GDFT_FUNC_SVWN5 },
        { "svwn", GDFT_FUNC_SVWN5 },
        { "svwn5", GDFT_FUNC_SVWN5 },
        { "svwn3", GDFT_FUNC_SVWN5 },
        { "lda,vwn", GDFT_FUNC_SVWN5 },
        { "slater,vwn", GDFT_FUNC_SVWN5 },
        { "pbe", GDFT_FUNC_PBE },
        { "pbepbe", GDFT_FUNC_PBE },
        { "pbe,pbe", GDFT_FUNC_PBE },
        { "blyp", GDFT_FUNC_BLYP },
        { "b88,lyp", GDFT_FUNC_BLYP },
        { "bp86", GDFT_FUNC_BP86 },
        { "b88,p86", GDFT_FUNC_BP86 },
        { "olyp", GDFT_FUNC_OLYP },
        { "pw91", GDFT_FUNC_PW91 },
        { "pw91pw91", GDFT_FUNC_PW91 },
        { "b3lyp", GDFT_FUNC_B3LYP },
        { "b3lypg", GDFT_FUNC_B3LYP },
        { "pbe0", GDFT_FUNC_PBE0 },
        { "pbe1pbe", GDFT_FUNC_PBE0 },
        { "pbeh1pbe", GDFT_FUNC_PBE0 },
        { "b3pw91", GDFT_FUNC_B3PW91 },
        { "b3p86", GDFT_FUNC_B3P86 },
        { "o3lyp", GDFT_FUNC_O3LYP },
        { "bhandhlyp", GDFT_FUNC_BHANDHLYP },
        { "bhahlyp", GDFT_FUNC_BHANDHLYP },
        { "camb3lyp", GDFT_FUNC_CAM_B3LYP },
        { "wb97xd", GDFT_FUNC_WB97XD },
        { "b2plyp", GDFT_FUNC_B2PLYP },
        { "b2plypd3", GDFT_FUNC_B2PLYPD3 },
        { "tpss", GDFT_FUNC_TPSS },
        { "tpsstpss", GDFT_FUNC_TPSS },
        { "scan", GDFT_FUNC_SCAN },
        { "r2scan", GDFT_FUNC_R2SCAN },
        { "m06l", GDFT_FUNC_M06L },
        { "tpssh", GDFT_FUNC_TPSSH },
        { "m06", GDFT_FUNC_M06 },
        { "m062x", GDFT_FUNC_M062X },
        { "lcwpbe", GDFT_FUNC_LC_WPBE },
        { "lcwhpbe", GDFT_FUNC_LC_WHPBE },
        { "lcblyp", GDFT_FUNC_LC_BLYP },
        { "hse06", GDFT_FUNC_HSE06 },
        { "hseh1pbe", GDFT_FUNC_HSE06 },
        { "b97d", GDFT_FUNC_B97D },
        { "b97d3", GDFT_FUNC_B97D3 },
        { "mpw1pw91", GDFT_FUNC_MPW1PW91 },
        { "mpw1pbe", GDFT_FUNC_MPW1PBE },
        { "mpw1lyp", GDFT_FUNC_MPW1LYP },
        { "mpw1k", GDFT_FUNC_MPW1K },
        { "bmk", GDFT_FUNC_BMK },
        { "mn15", GDFT_FUNC_MN15 },
        { "mn15l", GDFT_FUNC_MN15L },
        { "m11", GDFT_FUNC_M11 },
        { "m11l", GDFT_FUNC_M11L },
        { "m06hf", GDFT_FUNC_M06HF },
        { "m05", GDFT_FUNC_M05 },
        { "m052x", GDFT_FUNC_M052X },
        { "wb97x", GDFT_FUNC_WB97X },
        { "wb97", GDFT_FUNC_WB97 },
        { "x3lyp", GDFT_FUNC_X3LYP },
        { "sogga11", GDFT_FUNC_SOGGA11 },
        { "sogga11x", GDFT_FUNC_SOGGA11X },
        { "pbe0dh", GDFT_FUNC_PBE0DH },
        { "mpw2plyp", GDFT_FUNC_MPW2PLYP },
    };
    if (!name || !name[0])
        return 0;
    for (size_t i = 0; i < sizeof(TBL) / sizeof(TBL[0]); i++) {
        if (norm_eq(name, TBL[i].alias)) {
            if (out)
                *out = TBL[i].id;
            return 1;
        }
    }
    return 0;
}

int gdft_func_exists(const char *name) {
    return gdft_func_resolve(name, NULL);
}

gdft_func_handle *gdft_func_open_name(const char *name) {
    gdft_func_id id = GDFT_FUNC_HF;
    if (!gdft_func_resolve(name, &id))
        return NULL;
    return gdft_func_open(id);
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
    { .key = "sto2g", .file = "sto-2g.gbs", .ecp_file = NULL }, { .key = "sto3g", .file = "sto-3g.gbs", .ecp_file = NULL }, { .key = "sto3gs", .file = "sto-3gs.gbs", .ecp_file = NULL },
    { .key = "sto4g", .file = "sto-4g.gbs", .ecp_file = NULL }, { .key = "sto6g", .file = "sto-6g.gbs", .ecp_file = NULL },
    { .key = "321g", .file = "3-21g.gbs", .ecp_file = NULL }, { .key = "431g", .file = "4-31g.gbs", .ecp_file = NULL }, { .key = "621g", .file = "6-21g.gbs", .ecp_file = NULL },
    { .key = "631g", .file = "6-31g.gbs", .ecp_file = NULL }, { .key = "631pg", .file = "6-31pg.gbs", .ecp_file = NULL }, { .key = "631ppg", .file = "6-31ppg.gbs", .ecp_file = NULL },
    { .key = "631gs", .file = "6-31gss.gbs", .ecp_file = NULL }, { .key = "631gss", .file = "6-31gss.gbs", .ecp_file = NULL },
    { .key = "631pgs", .file = "6-31pgs.gbs", .ecp_file = NULL }, { .key = "631pgss", .file = "6-31pgss.gbs", .ecp_file = NULL },
    { .key = "631ppgs", .file = "6-31ppgs.gbs", .ecp_file = NULL }, { .key = "631ppgss", .file = "6-31ppgss.gbs", .ecp_file = NULL },
    { .key = "631gdp", .file = "6-31gdp.gbs", .ecp_file = NULL }, { .key = "631gdpp", .file = "6-31gdpp.gbs", .ecp_file = NULL },
    { .key = "631g2dfp", .file = "6-31g2dfp.gbs", .ecp_file = NULL }, { .key = "631g3df3pd", .file = "6-31g3df3pd.gbs", .ecp_file = NULL },
    { .key = "6311g", .file = "6-311g.gbs", .ecp_file = NULL }, { .key = "6311pg", .file = "6-311pg.gbs", .ecp_file = NULL }, { .key = "6311ppg", .file = "6-311ppg.gbs", .ecp_file = NULL },
    { .key = "6311gs", .file = "6-311gs.gbs", .ecp_file = NULL }, { .key = "6311gss", .file = "6-311gss.gbs", .ecp_file = NULL },
    { .key = "6311pgs", .file = "6-311pgs.gbs", .ecp_file = NULL }, { .key = "6311pgss", .file = "6-311pgss.gbs", .ecp_file = NULL },
    { .key = "6311ppgs", .file = "6-311ppgs.gbs", .ecp_file = NULL }, { .key = "6311ppgss", .file = "6-311ppgss.gbs", .ecp_file = NULL },
    { .key = "6311pg2dp", .file = "6-311pg2dp.gbs", .ecp_file = NULL }, { .key = "6311g2df2pd", .file = "6-311g2df2pd.gbs", .ecp_file = NULL },
    { .key = "6311ppg2d2p", .file = "6-311ppg2d2p.gbs", .ecp_file = NULL }, { .key = "6311ppg3df3pd", .file = "6-311ppg3df3pd.gbs", .ecp_file = NULL },
    { .key = "cbsb7", .file = "cbsb7.gbs", .ecp_file = NULL },
    { .key = "sv", .file = "sv.gbs", .ecp_file = NULL }, { .key = "svp", .file = "svp.gbs", .ecp_file = NULL }, { .key = "tzv", .file = "tzv.gbs", .ecp_file = NULL }, { .key = "tzvp", .file = "tzvp.gbs", .ecp_file = NULL },
    { .key = "def2sv", .file = "def2sv.gbs", .ecp_file = "def2.ecp" }, { .key = "def2svp", .file = "def2svp.gbs", .ecp_file = "def2.ecp" }, { .key = "def2svpp", .file = "def2svpp.gbs", .ecp_file = "def2.ecp" }, { .key = "def2svpd", .file = "def2svpd.gbs", .ecp_file = "def2.ecp" },
    { .key = "def2tzv", .file = "def2tzv.gbs", .ecp_file = "def2.ecp" }, { .key = "def2tzvp", .file = "def2tzvp.gbs", .ecp_file = "def2.ecp" }, { .key = "def2tzvpd", .file = "def2tzvpd.gbs", .ecp_file = "def2.ecp" },
    { .key = "def2tzvpp", .file = "def2tzvpp.gbs", .ecp_file = "def2.ecp" }, { .key = "def2tzvppd", .file = "def2tzvppd.gbs", .ecp_file = "def2.ecp" },
    { .key = "def2qzv", .file = "def2qzv.gbs", .ecp_file = "def2.ecp" }, { .key = "def2qzvp", .file = "def2qzvp.gbs", .ecp_file = "def2.ecp" }, { .key = "def2qzvpp", .file = "def2qzvpp.gbs", .ecp_file = "def2.ecp" },
    { .key = "def2qzvpd", .file = "def2qzvpd.gbs", .ecp_file = "def2.ecp" }, { .key = "def2qzvppd", .file = "def2qzvppd.gbs", .ecp_file = "def2.ecp" },
    { .key = "ccpvdz", .file = "cc-pvdz.gbs", .ecp_file = NULL }, { .key = "ccpvtz", .file = "cc-pvtz.gbs", .ecp_file = NULL }, { .key = "ccpvqz", .file = "cc-pvqz.gbs", .ecp_file = NULL },
    { .key = "ccpv5z", .file = "cc-pv5z.gbs", .ecp_file = NULL }, { .key = "ccpv6z", .file = "cc-pv6z.gbs", .ecp_file = NULL },
    { .key = "augccpvdz", .file = "aug-cc-pvdz.gbs", .ecp_file = NULL }, { .key = "augccpvtz", .file = "aug-cc-pvtz.gbs", .ecp_file = NULL }, { .key = "augccpvqz", .file = "aug-cc-pvqz.gbs", .ecp_file = NULL },
    { .key = "augccpv5z", .file = "aug-cc-pv5z.gbs", .ecp_file = NULL }, { .key = "augccpv6z", .file = "aug-cc-pv6z.gbs", .ecp_file = NULL },
    { .key = "spaugccpvdz", .file = "spaug-cc-pvdz.gbs", .ecp_file = NULL }, { .key = "spaugccpvtz", .file = "spaug-cc-pvtz.gbs", .ecp_file = NULL }, { .key = "spaugccpvqz", .file = "spaug-cc-pvqz.gbs", .ecp_file = NULL },
    { .key = "daugccpvdz", .file = "daug-cc-pvdz.gbs", .ecp_file = NULL }, { .key = "daugccpvtz", .file = "daug-cc-pvtz.gbs", .ecp_file = NULL }, { .key = "daugccpvqz", .file = "daug-cc-pvqz.gbs", .ecp_file = NULL },
    { .key = "julccpvdz", .file = "jul-cc-pvdz.gbs", .ecp_file = NULL }, { .key = "julccpvtz", .file = "jul-cc-pvtz.gbs", .ecp_file = NULL }, { .key = "julccpvqz", .file = "jul-cc-pvqz.gbs", .ecp_file = NULL },
    { .key = "junccpvdz", .file = "jun-cc-pvdz.gbs", .ecp_file = NULL }, { .key = "junccpvtz", .file = "jun-cc-pvtz.gbs", .ecp_file = NULL }, { .key = "junccpvqz", .file = "jun-cc-pvqz.gbs", .ecp_file = NULL },
    { .key = "mayccpvdz", .file = "may-cc-pvdz.gbs", .ecp_file = NULL }, { .key = "mayccpvtz", .file = "may-cc-pvtz.gbs", .ecp_file = NULL }, { .key = "mayccpvqz", .file = "may-cc-pvqz.gbs", .ecp_file = NULL },
    { .key = "aprccpvdz", .file = "apr-cc-pvdz.gbs", .ecp_file = NULL }, { .key = "aprccpvtz", .file = "apr-cc-pvtz.gbs", .ecp_file = NULL }, { .key = "aprccpvqz", .file = "apr-cc-pvqz.gbs", .ecp_file = NULL },
    { .key = "tjulccpvdz", .file = "tjul-cc-pvdz.gbs", .ecp_file = NULL }, { .key = "tjulccpvtz", .file = "tjul-cc-pvtz.gbs", .ecp_file = NULL }, { .key = "tjulccpvqz", .file = "tjul-cc-pvqz.gbs", .ecp_file = NULL },
    { .key = "tjunccpvdz", .file = "tjun-cc-pvdz.gbs", .ecp_file = NULL }, { .key = "tjunccpvtz", .file = "tjun-cc-pvtz.gbs", .ecp_file = NULL }, { .key = "tjunccpvqz", .file = "tjun-cc-pvqz.gbs", .ecp_file = NULL },
    { .key = "tmayccpvdz", .file = "tmay-cc-pvdz.gbs", .ecp_file = NULL }, { .key = "tmayccpvtz", .file = "tmay-cc-pvtz.gbs", .ecp_file = NULL }, { .key = "tmayccpvqz", .file = "tmay-cc-pvqz.gbs", .ecp_file = NULL },
    { .key = "taprccpvdz", .file = "tapr-cc-pvdz.gbs", .ecp_file = NULL }, { .key = "taprccpvtz", .file = "tapr-cc-pvtz.gbs", .ecp_file = NULL }, { .key = "taprccpvqz", .file = "tapr-cc-pvqz.gbs", .ecp_file = NULL },
    { .key = "d95", .file = "d95.gbs", .ecp_file = NULL }, { .key = "d95v", .file = "d95v.gbs", .ecp_file = NULL },
    { .key = "shc", .file = "shc.gbs", .ecp_file = "shc.ecp" },
    { .key = "cep4g", .file = "cep-4g.gbs", .ecp_file = "cep-31g.ecp" }, { .key = "cep31g", .file = "cep-31g.gbs", .ecp_file = "cep-31g.ecp" }, { .key = "cep121g", .file = "cep-121g.gbs", .ecp_file = "cep-31g.ecp" },
    { .key = "sdd", .file = "sdd.gbs", .ecp_file = "sdd.ecp" }, { .key = "sddall", .file = "sddall.gbs", .ecp_file = "sddall.ecp" },
    { .key = "lanl2dz", .file = "lanl2dz.gbs", .ecp_file = "lanl2dz.ecp" }, { .key = "lanl2mb", .file = "lanl2mb.gbs", .ecp_file = "lanl2dz.ecp" },
    { .key = "midix", .file = "midix.gbs", .ecp_file = NULL },
    { .key = "eprii", .file = "epr-ii.gbs", .ecp_file = NULL }, { .key = "epriii", .file = "epr-iii.gbs", .ecp_file = NULL },
    { .key = "ugbs", .file = "ugbs.gbs", .ecp_file = NULL },
    { .key = "mtsmall", .file = "mtsmall.gbs", .ecp_file = NULL },
    { .key = "dgdzvp", .file = "dgdzvp.gbs", .ecp_file = NULL }, { .key = "dgdzvp2", .file = "dgdzvp2.gbs", .ecp_file = NULL }, { .key = "dgtzvp", .file = "dgtzvp.gbs", .ecp_file = NULL },
    { .key = "jkfit", .file = "def2-universal-jkfit.gbs", .ecp_file = NULL },
    { .key = "jfit", .file = "def2-universal-jfit.gbs", .ecp_file = NULL },
    { .key = "ccpvdzjkfit", .file = "cc-pvdz-jkfit.gbs", .ecp_file = NULL },
    { .key = "ccpvtzjkfit", .file = "cc-pvtz-jkfit.gbs", .ecp_file = NULL },
    { .key = "ccpvqzjkfit", .file = "cc-pvqz-jkfit.gbs", .ecp_file = NULL },
    { .key = "augccpvdzjkfit", .file = "aug-cc-pvdz-jkfit.gbs", .ecp_file = NULL },
    { .key = "augccpvtzjkfit", .file = "aug-cc-pvtz-jkfit.gbs", .ecp_file = NULL },
    { .key = "augccpvqzjkfit", .file = "aug-cc-pvqz-jkfit.gbs", .ecp_file = NULL },
    { .key = "ccpvdzri", .file = "cc-pvdz-ri.gbs", .ecp_file = NULL },
    { .key = "ccpvtzri", .file = "cc-pvtz-ri.gbs", .ecp_file = NULL },
    { .key = "ccpvqzri", .file = "cc-pvqz-ri.gbs", .ecp_file = NULL },
    { .key = "ccpv5zri", .file = "cc-pv5z-ri.gbs", .ecp_file = NULL },
    { .key = "augccpvdzri", .file = "aug-cc-pvdz-ri.gbs", .ecp_file = NULL },
    { .key = "augccpvtzri", .file = "aug-cc-pvtz-ri.gbs", .ecp_file = NULL },
    { .key = "def2svpri", .file = "def2-svp-ri.gbs", .ecp_file = NULL },
    { .key = "def2tzvpri", .file = "def2-tzvp-ri.gbs", .ecp_file = NULL },
    { .key = "def2qzvpri", .file = "def2-qzvp-ri.gbs", .ecp_file = NULL }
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
    const char *bdir = gdft_basis_dir();
    char path[GDFT_PATH];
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
        set->elems[set->nelem++] = (gdft_elem) { blk.ctr[0], set->key, blk.nshell, blk.shs, NULL };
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
static int claim_atoms(const gdft_mol_spec *mol, int b, int nctr, const int *ctrs, int *owner, char *err, size_t cap) {
    for (int c = 0; c < nctr; c++) {
        const int ctr = ctrs[c];
        if (ctr < 0 && -ctr > mol->natm)
            return snprintf(err, cap, "Gen names atom %d of %d", -ctr, mol->natm), -1;
        for (int a = 0; a < mol->natm; a++) {
            if (ctr > 0 ? mol->z[a] != ctr : a != -ctr - 1)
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
        const char *sym = gdft_pg_symbol(z);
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
static int ecp_load(const gdft_mol_spec *mol, const gdft_ecp **ecps, char *err, size_t cap) {
    int rc = -1;
    const char *cur = mol->ecp;
    int *owner = malloc((size_t)(mol->natm > 0 ? mol->natm : 1) * sizeof(int));
    if (!owner) return snprintf(err, cap, "out of memory"), -1;
    for (int a = 0; a < mol->natm; a++) {
        owner[a] = -1;
        ecps[a] = NULL;
    }
    int blk_id = 0;
    while (cur && *cur) {
        int nctr = 0, ctrs[GDFT_GBS_MAXCTR];
        char setname[64];
        const int kind = ecp_peek_named(&cur, &nctr, ctrs, setname, sizeof(setname), err, cap);
        if (kind < 0)
        { rc = -1; goto done; }
        if (kind == 0)
            break;
        if (kind == 1) {
            const char *key = gdft_basis_key(setname);
            if (!key || !strcmp(key, "gen"))
        { snprintf(err, cap, "unknown ECP set in GenECP: %s", setname); rc = -1; goto done; }
            const libset *set = load_set(key, err, cap);
            if (!set)
        { rc = -1; goto done; }
            const int id = blk_id++;
            if (claim_atoms(mol, id, nctr, ctrs, owner, err, cap))
        { rc = -1; goto done; }
            for (int a = 0; a < mol->natm; a++) {
                if (owner[a] != id)
                    continue;
                const gdft_elem *found = set_elem(set->elems, set->nelem, mol->z[a]);
                if (!found)
        { snprintf(err, cap, "Atomic number out of range for %s ECP.", setname); rc = -1; goto done; }
                ecps[a] = found->ecp;
            }
        } else {
            if (GEN.neblk >= GEN_MAXBLK)
        { snprintf(err, cap, "GenECP has more than %d potentials", GEN_MAXBLK); rc = -1; goto done; }
            const int got = gdft_gbs_enext(&cur, &GEN.eblks[GEN.neblk], err, cap);
            if (got < 0)
        { rc = -1; goto done; }
            if (got == 0)
                break;
            const gdft_gbs_eblock *blk = &GEN.eblks[GEN.neblk];
            const int id = blk_id++;
            if (claim_atoms(mol, id, blk->nctr, blk->ctr, owner, err, cap))
        { rc = -1; goto done; }
            for (int a = 0; a < mol->natm; a++)
                if (owner[a] == id)
                    ecps[a] = &GEN.eblks[GEN.neblk].ecp;
            GEN.neblk++;
        }
    }
    for (int a = 0; a < mol->natm; a++) {
        int first = 0;
        while (mol->z[first] != mol->z[a])
            first++;
        if (owner[first] != owner[a])
        { snprintf(err, cap, "different potentials for atoms of one element are not supported"); rc = -1; goto done; }
        if (ecps[a]) {
            const int ncore = ecps[a]->ncore;
            if (ncore > mol->z[a] || ncore % 2)
        { snprintf(err, cap, "a potential cannot replace %d electrons of atom %d", ncore, a + 1); rc = -1; goto done; }
        }
    }
    rc = 0; goto done;
done:
    free(owner);
    return rc;
}

/* The elements of the Gen section of in, named "gen"; 0 or -1 with a message. */
static int gen_load(const gdft_mol_spec *mol, char *err, size_t cap) {
    int rc = -1;
    const char *gen_txt = (mol->basis && !strncmp(mol->basis, "gen\n", 4)) ? mol->basis + 4 : NULL;
    gen_free();
    int *owner = malloc((size_t)(mol->natm > 0 ? mol->natm : 1) * sizeof(int));
    const gdft_ecp **ecps = calloc((size_t)(mol->natm > 0 ? mol->natm : 1), sizeof(*ecps));
    if (!owner || !ecps) { free(owner); free(ecps); return snprintf(err, cap, "out of memory"), -1; }
    for (int a = 0; a < mol->natm; a++) {
        owner[a] = -1;
        ecps[a] = NULL;
    }
    if (ecp_load(mol, ecps, err, cap))
        { rc = -1; goto done; }
    const char *cur = gen_txt;
    int got = 0;
    while (cur && GEN.nblk < GEN_MAXBLK && (got = gdft_gbs_next(&cur, &GEN.blks[GEN.nblk], err, cap)) == 1) {
        const gdft_gbs_block *blk = &GEN.blks[GEN.nblk];
        if (claim_atoms(mol, GEN.nblk++, blk->nctr, blk->ctr, owner, err, cap))
        { rc = -1; goto done; }
    }
    if (got)
        return got < 0 ? -1 : (snprintf(err, cap, "Gen has more than %d blocks", GEN_MAXBLK), -1);
    for (int a = 0; a < mol->natm; a++) {
        const int z = mol->z[a], b = owner[a];
        if (b < 0)
        { snprintf(err, cap, "Gen gives atom %d no basis set", a + 1); rc = -1; goto done; }
        int first = 0;
        while (mol->z[first] != z)
            first++;
        if (owner[first] != b)
        { snprintf(err, cap, "different basis sets for atoms of one element are not supported"); rc = -1; goto done; }
        if (first != a)
            continue;
        const gdft_gbs_block *blk = &GEN.blks[b];
        gdft_elem elem = { z, "gen", blk->nshell, blk->shs, ecps[a] };
        if (blk->set[0]) {
            const char *key = gdft_basis_key(blk->set);
            if (!key || !strcmp(key, "gen"))
        { snprintf(err, cap, "unknown basis set in Gen: %s", blk->set); rc = -1; goto done; }
            const libset *set = load_set(key, err, cap);
            if (!set)
        { rc = -1; goto done; }
            const gdft_elem *found = set_elem(set->elems, set->nelem, z);
            if (!found)
        { snprintf(err, cap, "Atomic number out of range for %s basis set.", blk->set); rc = -1; goto done; }
            elem.nshell = found->nshell, elem.shs = found->shs;
            if (!(mol->ecp && mol->ecp[0]) && !elem.ecp && found->ecp)
                elem.ecp = found->ecp;
        }
        if (GEN.nelem == SET_MAXZ)
        { snprintf(err, cap, "Gen covers too many elements"); rc = -1; goto done; }
        GEN.elems[GEN.nelem++] = elem;
    }
    rc = 0; goto done;
done:
    free(owner); free(ecps);
    return rc;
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
int gdft_core_orbs(int z) {
    static const int last[] = { 2, 10, 18, 36, 54, 86 }, orbs[] = { 0, 1, 5, 9, 18, 27 };
    size_t row = 0;
    while (row + 1 < sizeof(last) / sizeof(last[0]) && z > last[row])
        row++;
    return orbs[row];
}

static void d3_bj_params(gdft_func_id f, double *s6, double *s8, double *a1, double *a2) {
    switch (f) {
    case GDFT_FUNC_PBE:
        *s8 = 0.7875;
        *a1 = 0.4289;
        *a2 = 4.4407;
        return;
    case GDFT_FUNC_PBE0:
        *s8 = 1.2177;
        *a1 = 0.4145;
        *a2 = 4.8593;
        return;
    case GDFT_FUNC_BLYP:
        *s8 = 2.6996;
        *a1 = 0.4298;
        *a2 = 4.2359;
        return;
    case GDFT_FUNC_BP86:
        *s8 = 3.2822;
        *a1 = 0.3946;
        *a2 = 4.8516;
        return;
    case GDFT_FUNC_TPSS:
        *s8 = 1.9435;
        *a1 = 0.4535;
        *a2 = 4.4752;
        return;
    case GDFT_FUNC_TPSSH:
        *s8 = 2.2382;
        *a1 = 0.4529;
        *a2 = 4.6550;
        return;
    case GDFT_FUNC_B3PW91:
        *s8 = 2.8524;
        *a1 = 0.4312;
        *a2 = 4.4693;
        return;
    case GDFT_FUNC_OLYP:
        *s8 = 2.6205;
        *a1 = 0.5299;
        *a2 = 2.8065;
        return;
    case GDFT_FUNC_O3LYP:
        *s8 = 1.0000;
        *a1 = 0.4500;
        *a2 = 4.0000;
        return;
    case GDFT_FUNC_BHANDHLYP:
        *s8 = 1.0354;
        *a1 = 0.2793;
        *a2 = 4.9615;
        return;
    case GDFT_FUNC_CAM_B3LYP:
        *s8 = 2.0674;
        *a1 = 0.3708;
        *a2 = 5.4743;
        return;
    case GDFT_FUNC_B2PLYP:
    case GDFT_FUNC_B2PLYPD3:
        *s6 = 0.64;
        *s8 = 0.9147;
        *a1 = 0.3065;
        *a2 = 5.0570;
        return;
    case GDFT_FUNC_MPW2PLYP:
        *s6 = 0.75;
        *s8 = 0.7200;
        *a1 = 0.3500;
        *a2 = 4.8000;
        return;
    case GDFT_FUNC_PBE0DH:
        *s6 = 0.875;
        *s8 = 0.8500;
        *a1 = 0.4100;
        *a2 = 4.8500;
        return;
    case GDFT_FUNC_HF:
        *s8 = 0.9171;
        *a1 = 0.3385;
        *a2 = 2.8830;
        return;
    case GDFT_FUNC_SCAN:
        *s8 = 0.0000;
        *a1 = 0.5380;
        *a2 = 5.4200;
        return;
    case GDFT_FUNC_R2SCAN:
        *s8 = 0.6019;
        *a1 = 0.4948;
        *a2 = 5.7308;
        return;
    case GDFT_FUNC_B97D:
    case GDFT_FUNC_B97D3:
        *s8 = 2.2609;
        *a1 = 0.5545;
        *a2 = 3.2297;
        return;
    case GDFT_FUNC_LC_WPBE:
    case GDFT_FUNC_LC_WHPBE:
        *s8 = 1.8541;
        *a1 = 0.3919;
        *a2 = 5.0897;
        return;
    case GDFT_FUNC_HSE06:
        *s8 = 2.3100;
        *a1 = 0.3830;
        *a2 = 5.6850;
        return;
    case GDFT_FUNC_MPW1PW91:
    case GDFT_FUNC_MPW1PBE:
        *s8 = 1.2177;
        *a1 = 0.4145;
        *a2 = 4.8593;
        return;
    case GDFT_FUNC_BMK:
        *s8 = 2.0860;
        *a1 = 0.1940;
        *a2 = 5.9197;
        return;
    case GDFT_FUNC_X3LYP:
        *s8 = 1.9889;
        *a1 = 0.3981;
        *a2 = 4.4211;
        return;
    case GDFT_FUNC_PW91:
        *s8 = 0.7875;
        *a1 = 0.4289;
        *a2 = 4.4407;
        return;
    case GDFT_FUNC_M06:
        *s8 = 0.0000;
        *a1 = 0.3908;
        *a2 = 4.9090;
        return;
    case GDFT_FUNC_M062X:
        *s8 = 0.0000;
        *a1 = 0.3720;
        *a2 = 5.2000;
        return;
    case GDFT_FUNC_M06L:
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
}

static void d3_zero_params(gdft_func_id f, double *s6, double *s8, double *a1, double *a2) {
    *a2 = 0.0;
    switch (f) {
    case GDFT_FUNC_PBE:
        *s8 = 0.722;
        *a1 = 1.217;
        return;
    case GDFT_FUNC_PBE0:
        *s8 = 0.928;
        *a1 = 1.287;
        return;
    case GDFT_FUNC_BLYP:
        *s8 = 1.682;
        *a1 = 1.094;
        return;
    case GDFT_FUNC_BP86:
        *s8 = 1.683;
        *a1 = 1.139;
        return;
    case GDFT_FUNC_TPSS:
        *s8 = 1.105;
        *a1 = 1.166;
        return;
    case GDFT_FUNC_TPSSH:
        *s8 = 1.252;
        *a1 = 1.223;
        return;
    case GDFT_FUNC_B3PW91:
        *s8 = 1.775;
        *a1 = 1.176;
        return;
    case GDFT_FUNC_OLYP:
        *s8 = 1.764;
        *a1 = 0.806;
        return;
    case GDFT_FUNC_BHANDHLYP:
        *s8 = 1.461;
        *a1 = 1.261;
        return;
    case GDFT_FUNC_CAM_B3LYP:
        *s8 = 1.217;
        *a1 = 1.378;
        return;
    case GDFT_FUNC_B2PLYP:
    case GDFT_FUNC_B2PLYPD3:
        *s6 = 0.64;
        *s8 = 1.022;
        *a1 = 1.427;
        return;
    case GDFT_FUNC_HF:
        *s8 = 1.746;
        *a1 = 1.158;
        return;
    case GDFT_FUNC_SCAN:
        *s8 = 0.000;
        *a1 = 1.324;
        return;
    case GDFT_FUNC_M06:
        *s8 = 0.000;
        *a1 = 1.325;
        return;
    case GDFT_FUNC_M062X:
        *s8 = 0.000;
        *a1 = 1.619;
        return;
    case GDFT_FUNC_M06L:
        *s8 = 0.000;
        *a1 = 1.581;
        return;
    case GDFT_FUNC_M05:
        *s8 = 0.000;
        *a1 = 1.373;
        return;
    case GDFT_FUNC_M052X:
        *s8 = 0.000;
        *a1 = 1.417;
        return;
    case GDFT_FUNC_M06HF:
        *s8 = 0.000;
        *a1 = 1.446;
        return;
    case GDFT_FUNC_B97D:
    case GDFT_FUNC_B97D3:
        *s8 = 0.909;
        *a1 = 0.892;
        return;
    case GDFT_FUNC_LC_WPBE:
    case GDFT_FUNC_LC_WHPBE:
        *s8 = 1.279;
        *a1 = 1.355;
        return;
    case GDFT_FUNC_HSE06:
        *s8 = 0.722;
        *a1 = 1.229;
        return;
    case GDFT_FUNC_WB97XD:
        *s8 = 0.000;
        *a1 = 1.281;
        return;
    case GDFT_FUNC_BMK:
        *s8 = 2.168;
        *a1 = 1.325;
        return;
    default:
        *s8 = 1.703;
        *a1 = 1.261;
        return; /* B3LYP */
    }
}

static void d3_params(gdft_func_id f, int disp, double *s6, double *s8, double *a1, double *a2) {
    /* Official Grimme D3(0) (disp==1) and D3(BJ) (disp==2) damping parameters per functional */
    *s6 = 1.0;
    if (disp == 2)
        d3_bj_params(f, s6, s8, a1, a2);
    else
        d3_zero_params(f, s6, s8, a1, a2);
}

int gdft_aux_load(const char *name, const gdft_elem **elems, int *nelem, char *err, size_t cap) {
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


static int job_load_sets(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, gdft_func_id fid, const char *bkey,
    const gdft_elem **out_elems, int *out_nelem, const libset **out_fit, const libset **out_fit_ri, int *ncore_out,
    int *nfrozen_out, char *err, size_t cap) {
    const int need_ri = (fid == GDFT_FUNC_MP2 || (fid >= GDFT_FUNC_B2PLYP && fid <= GDFT_FUNC_W1U));
    const char *fit_key = fit_key_basis(bkey);
    const libset *fit = load_set(fit_key, err, cap), *orb = NULL;
    if (fit && strcmp(fit_key, "jkfit") != 0) {
        for (int a = 0; a < mol->natm; a++) {
            if (!set_elem(fit->elems, fit->nelem, mol->z[a])) {
                fit = load_set("jkfit", err, cap);
                break;
            }
        }
    }
    if (!fit && strcmp(fit_key, "jkfit") != 0)
        fit = load_set("jkfit", err, cap);
    const libset *fit_ri = NULL;
    if (need_ri) {
        const char *ri_key = ri_key_basis(bkey);
        if (ri_key) {
            const libset *cand = load_set(ri_key, err, cap);
            if (cand) {
                int ok_ri = 1;
                for (int a = 0; a < mol->natm; a++)
                    if (!set_elem(cand->elems, cand->nelem, mol->z[a])) {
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
                    for (int a = 0; a < mol->natm; a++)
                        if (!set_elem(fb->elems, fb->nelem, mol->z[a])) {
                            ok_ri = 0;
                            break;
                        }
                    if (ok_ri)
                        fit_ri = fb;
                }
            }
            if (cap > 0)
                err[0] = 0;
        }
    }
    const gdft_elem *elems = GEN.elems;
    int nelem = 0;
    if (!fit)
        return -1;
    if (!strcmp(bkey, "gen")) {
        if (gen_load(mol, err, cap))
            return -1;
        nelem = GEN.nelem;
    } else {
        if (!(orb = load_set(bkey, err, cap)))
            return -1;
        elems = orb->elems, nelem = orb->nelem;
    }
    int nelec = -mol->charge;
    for (int a = 0; a < mol->natm; a++) {
        const int is_ghost = (mol->ghost && mol->ghost[a]) ? 1 : 0;
        const gdft_elem *el = set_elem(elems, nelem, mol->z[a]);
        const int nc = (!is_ghost && el && el->ecp) ? el->ecp->ncore : 0;
        if (ncore_out)
            ncore_out[a] = nc;
        if (!el || !set_elem(fit->elems, fit->nelem, mol->z[a]) || (!is_ghost && mol->z[a] > FIT_ZMAX && nc < FIT_NCORE))
            return snprintf(err, cap, "Atomic number out of range for %s basis set.", mol->basis ? mol->basis : bkey), -1;
        for (int s = 0; mol->cart && s < el->nshell; s++)
            if (el->shs[s].l > 3)
                return snprintf(err, cap, "Cartesian basis functions above f are not available: use spherical (cart=0)"), -1;
        if (!is_ghost)
            nelec += mol->z[a] - nc;
    }
    int nfrozen = 0;
    const int fc_post = (fid >= GDFT_FUNC_MP2 && fid <= GDFT_FUNC_SACCI) || (fid >= GDFT_FUNC_CCSD && fid <= GDFT_FUNC_CCSDT);
    for (int a = 0; fc_post && a < mol->natm; a++) {
        if (mol->ghost && mol->ghost[a])
            continue;
        const int nc = ncore_out ? ncore_out[a] : 0;
        const int left = gdft_core_orbs(mol->z[a]) - nc / 2;
        nfrozen += left > 0 ? left : 0;
    }
    const int unres = scf && (scf->method == GDFT_METHOD_UHF || scf->method == GDFT_METHOD_UKS);
    const int rohf = scf && (scf->method == GDFT_METHOD_ROHF || scf->method == GDFT_METHOD_ROKS);
    const int mult = mol->spin + 1;
    const int n_occ_a = (nelec + (mult - 1)) / 2;
    const int n_occ_b = (nelec - (mult - 1)) / 2;
    const int bad_fc = (unres || rohf) ? (nfrozen >= n_occ_a || nfrozen > n_occ_b) : (2 * nfrozen >= nelec);
    if (bad_fc)
        nfrozen = 0;
    if (nfrozen_out)
        *nfrozen_out = nfrozen;
    *out_elems = elems;
    *out_nelem = nelem;
    *out_fit = fit;
    *out_fit_ri = fit_ri;
    return 0;
}

static gdft_blas GDFT_DFLT_BLAS;
static int GDFT_DFLT_BLAS_INIT;

const gdft_blas *gdft_default_blas(void) {
    if (!GDFT_DFLT_BLAS_INIT) {
        GDFT_DFLT_BLAS = test_blas();
        GDFT_DFLT_BLAS_INIT = 1;
    }
    return &GDFT_DFLT_BLAS;
}

static void init_cint_tables(gdft_cint *sph, gdft_cint *cart) {
    static int inited;
    static gdft_cint s_sph, s_cart;
    if (!inited) {
        s_sph = (gdft_cint)CINT_TBL(sph);
        s_cart = (gdft_cint)CINT_TBL(cart);
        s_cart.eri2c = (int64_t)gdft_eri2c_mixed;
        s_cart.eri3c = (int64_t)gdft_eri3c_mixed;
        s_cart.iperi2c = (int64_t)gdft_iperi2c_mixed;
        s_cart.iperi3c = (int64_t)gdft_iperi3c_mixed;
        s_cart.eri3c_ipip = (int64_t)gdft_eri3c_ipip_mixed;
        s_cart.eri3c_ipvip = (int64_t)gdft_eri3c_ipvip_mixed;
        s_cart.eri2c_ipip = (int64_t)gdft_eri2c_ipip_mixed;
        s_cart.eri2c_ipvip = (int64_t)gdft_eri2c_ipvip_mixed;
        inited = 1;
    }
    *sph = s_sph;
    *cart = s_cart;
}

int gdft_job_setup(gdft_job *job, const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_func_handle *f,
    int nthreads, int *ncore_out, char *err, size_t cap) {
    static gdft_cint sph, cart;
    init_cint_tables(&sph, &cart);
    const gdft_blas *bl = gdft_default_blas();
    if (!job || !mol || !f)
        return snprintf(err, cap, "null job, mol, or functional handle"), -1;

    const int is_gen = (mol->basis && !strncmp(mol->basis, "gen\n", 4)) ? 1 : 0;
    const char *bkey = is_gen ? "gen" : gdft_basis_key(mol->basis);
    if (!bkey)
        return snprintf(err, cap, "unknown basis set '%s'", mol->basis ? mol->basis : ""), -1;

    gdft_func_id fid = GDFT_FUNC_HF;
    if (scf && (scf->method == GDFT_METHOD_RKS || scf->method == GDFT_METHOD_UKS || scf->method == GDFT_METHOD_ROKS))
        gdft_func_resolve(scf->xc, &fid);

    const gdft_elem *elems = NULL;
    const libset *fit = NULL, *fit_ri = NULL;
    int nelem = 0, nfrozen = 0;
    if (job_load_sets(mol, scf, fid, bkey, &elems, &nelem, &fit, &fit_ri, ncore_out, &nfrozen, err, cap))
        return -1;

    gdft_job_init(job);
    const int unres = scf && (scf->method == GDFT_METHOD_UHF || scf->method == GDFT_METHOD_UKS);
    const int rohf = scf && (scf->method == GDFT_METHOD_ROHF || scf->method == GDFT_METHOD_ROKS);
    job->natm = mol->natm;
    job->z = mol->z;
    job->xyz = mol->xyz;
    job->ghost = mol->ghost;
    job->nchg = mol->nchg;
    job->chg_xyz = mol->chg_xyz;
    job->chg_q = mol->chg_q;
    job->n_tv = mol->n_tv;
    job->pbc_nk = mol->pbc_nk;
    memcpy(job->tv, mol->tv, sizeof(job->tv));
    job->charge = mol->charge;
    job->smult = mol->spin + 1;
    job->unres = unres;
    job->rohf = rohf;
    job->cartd = mol->cart ? 1 : 0;
    job->basis = bkey;
    job->elems = elems;
    job->nelem = nelem;
    job->aux = fit->elems;
    job->naux = fit->nelem;
    job->aux_ri = fit_ri ? fit_ri->elems : NULL;
    job->naux_ri = fit_ri ? fit_ri->nelem : 0;
    job->bl = bl;
    job->ci = mol->cart ? &cart : &sph;
    job->func = gdft_func_get(f, unres || rohf);
    job->nfrozen = nfrozen;
    job->nthreads = nthreads > 0 ? nthreads : 1;

    if (scf) {
        job->grid_lvl = scf->grid_level;
        job->scf_qc = scf->qc ? 2 : 0;
        job->scf_fermi = scf->fermi;
        if (scf->max_cycle > 0)
            job->scf_maxit = scf->max_cycle;
        job->scf_vshift = scf->level_shift;
        if (scf->conv_tol > 0.0)
            job->scf_err = scf->conv_tol;
        job->guess_mix = scf->guess_mix;
        job->nosymm = scf->nosymm;
        job->rel = (scf->rel == GDFT_REL_X2C) ? 1 : (scf->rel == GDFT_REL_DKH2) ? 2 : 0;
        job->disp = scf->disp ? scf->disp
                              : (fid == GDFT_FUNC_WB97XD || fid == GDFT_FUNC_B97D) ? 1
                              : (fid == GDFT_FUNC_B2PLYPD3 || fid == GDFT_FUNC_B97D3) ? 2 : 0;
        if (job->disp)
            d3_params(fid, job->disp, &job->disp_s6, &job->disp_s8, &job->disp_a1, &job->disp_a2);
        if (scf->disp_s6 > 0.0)
            job->disp_s6 = scf->disp_s6;
        if (scf->disp_s8 > 0.0)
            job->disp_s8 = scf->disp_s8;
        if (scf->disp_a1 > 0.0)
            job->disp_a1 = scf->disp_a1;
        if (scf->disp_a2 > 0.0)
            job->disp_a2 = scf->disp_a2;
        if (scf->solv_model != GDFT_SOLV_NONE) {
            job->eps = scf->solv_eps;
            job->eps_inf = scf->solv_eps_inf > 0.0 ? scf->solv_eps_inf : scf->solv_eps;
            job->cpcm = (scf->solv_model == GDFT_SOLV_CPCM || scf->solv_model == GDFT_SOLV_DDCOSMO) ? 1 : 0;
            job->smd = (scf->solv_model == GDFT_SOLV_SMD) ? 1 : 0;
            job->smd_aq = scf->smd_aq;
            job->smd_a = scf->smd_a;
            job->smd_b = scf->smd_b;
            job->smd_g = scf->smd_g;
            job->smd_phi = scf->smd_phi;
            job->smd_psi = scf->smd_psi;
        }
        memcpy(job->efield, scf->efield, sizeof(job->efield));
        if (scf->grid_prune_tol > 0.0)
            job->grid_prune_tol = scf->grid_prune_tol;
        if (scf->xc_ao_cut > 0.0)
            job->xc_ao_cut = scf->xc_ao_cut;
        if (scf->xc_dens_cut > 0.0)
            job->xc_dens_cut = scf->xc_dens_cut;
        if (scf->xc_fxc_cut > 0.0)
            job->xc_fxc_cut = scf->xc_fxc_cut;
        if (scf->scf_e_tol > 0.0)
            job->scf_e_tol = scf->scf_e_tol;
        if (scf->diis_space > 0)
            job->scf_diis_max = scf->diis_space;
        if (scf->diis_cmax > 0.0)
            job->scf_diis_cmax = scf->diis_cmax;
        if (scf->scf_inc_max > 0)
            job->scf_inc_max = scf->scf_inc_max;
        if (scf->cosx != 0)
            job->cosx = scf->cosx;
        if (scf->dfit_tol > 0.0)
            job->dfit_tol = scf->dfit_tol;
        if (scf->dfit_metric_tol > 0.0)
            job->dfit_metric_tol = scf->dfit_metric_tol;
        if (scf->dfit_grad_tol > 0.0)
            job->dfit_grad_tol = scf->dfit_grad_tol;
        if (scf->cosx_screen_tol > 0.0)
            job->cosx_screen_tol = scf->cosx_screen_tol;
        if (scf->becke_cut > 0.0)
            job->becke_cut = scf->becke_cut;
        if (scf->density_fit == 0) {
            job->aux = NULL;
            job->naux = 0;
        } else if (scf->aux_basis && scf->aux_basis[0]) {
            const gdft_elem *ae = NULL;
            int an = 0;
            if (gdft_aux_load(scf->aux_basis, &ae, &an, err, cap) != 0)
                return -1;
            job->aux = ae;
            job->naux = an;
        }
    }
    return 0;
}
