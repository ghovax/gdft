#include "gdft.h"
#include "test_blas.h"
#include "basis_data.h"
#include "aux_data.h"
#include "cint.h"
#include "cint_funcs.h"
#include "xc.h"
#include "exact.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

extern CINTIntegralFunction int2e_ip1_sph;
extern CINTIntegralFunction int2c2e_sph, int3c2e_sph, int2c2e_ip1_sph;
extern CINTIntegralFunction int1e_irp_sph, int1e_ipkinip_sph, int1e_ipnucip_sph, int1e_ipovlpip_sph;
extern CINTIntegralFunction int1e_rinv_sph, int1e_pnucp_sph, int1e_ipiprinv_sph, int1e_iprinvip_sph;
extern CINTIntegralFunction int3c2e_ipip1_sph, int3c2e_ipvip1_sph, int2c2e_ipip1_sph, int2c2e_ip1ip2_sph;
extern void int2e_ip1_optimizer(CINTOpt **opt, int *atm, int natm, int *bas, int nbas, double *env);
extern void int3c2e_ip1_optimizer(CINTOpt **opt, int *atm, int natm, int *bas, int nbas, double *env);
extern void int3c2e_optimizer(CINTOpt **opt, int *atm, int natm, int *bas, int nbas, double *env);

_Static_assert(ATM_SLOTS == 6 && BAS_SLOTS == 8 && PTR_ENV_START == 20 && PTR_EXP == 5 && PTR_COEFF == 6,
               "libcint layout differs from src/drv/priv.h");

/* optional methods, toggled by --feat a,b or swept on and off by --matrix a,b */
enum { FT_EXACT = 1u << 0 };
static const struct { const char *name; unsigned bit; const char *what; } FEATS[] = {
    {"exact", FT_EXACT, "four-center J and K instead of density fitting"},
};
enum { NFEAT = sizeof(FEATS) / sizeof(FEATS[0]) };
static unsigned feats = 0;

static int feat_mask(const char *list, unsigned *mask) {
    for (const char *s = list; *s;) {
        const size_t len = strcspn(s, ",");
        int k = 0;
        while (k < NFEAT && !(strlen(FEATS[k].name) == len && !strncmp(s, FEATS[k].name, len))) k++;
        if (k == NFEAT) {
            fprintf(stderr, "unknown feature in '%s'; known:\n", list);
            for (k = 0; k < NFEAT; k++) fprintf(stderr, "  %-6s %s\n", FEATS[k].name, FEATS[k].what);
            return -1;
        }
        *mask |= FEATS[k].bit;
        s += len + (s[len] == ',');
    }
    return 0;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

typedef enum { WK_SP = 0, WK_FORCE, WK_TD_TDA, WK_TD_RPA, WK_OPT, WK_FREQ, WK_STAB, WK_BOMD, WK_ADMP, WK_PBC } work_t;
typedef enum {
    FUNC_HF = 0, FUNC_SVWN, FUNC_PBE, FUNC_B3LYP, FUNC_PBE0,
    FUNC_BLYP, FUNC_BP86, FUNC_TPSS, FUNC_M062X, FUNC_CAM_B3LYP, FUNC_WB97XD, FUNC_B2PLYP,
    FUNC_MP2, FUNC_CCSD, FUNC_CASSCF, FUNC_PM7, FUNC_PM6
} func_id_t;

typedef struct {
    const char *name;
    const char *mol_name;
    const char *xyz_inline; /* NULL -> load benchmarks/molecules/<mol_name>.xyz */
    int charge;
    int mult;
    const char *basis; /* "sto3g", "def2svp", "631gss" */
    func_id_t func;
    work_t work;
    int quick;
    double ref_energy;
    double ref_grad_max;
    double ref_ex_ev;
    double eps, eps_inf;
    int nfrozen, root;
    int disp, rohf, rel, post_hf, cas_elec, cas_orb, nddo, prop_flags, comp, scrf_mode;
} bench_case_t;

#include "mol_xyz.h"

static const bench_case_t CASES[] = {
    {"water_sp_hf",          "water",      NULL, 0, 1, "def2svp", FUNC_HF,    WK_SP,     1, -75.960983276, 0.0, 0.0},
    {"water_sp_svwn",        "water",      NULL, 0, 1, "def2svp", FUNC_SVWN,  WK_SP,     1, -75.795181274, 0.0, 0.0},
    {"water_sp_pbe",         "water",      NULL, 0, 1, "def2svp", FUNC_PBE,   WK_SP,     1, -76.271980286, 0.0, 0.0},
    {"water_sp_b3lyp",       "water",      NULL, 0, 1, "def2svp", FUNC_B3LYP, WK_SP,     1, -76.358139038, 0.0, 0.0},
    {"water_sp_pbe0",        "water",      NULL, 0, 1, "def2svp", FUNC_PBE0,  WK_SP,     1, -76.276252747, 0.0, 0.0},
    {"water_sp_pbe_631gss",  "water",      NULL, 0, 1, "631gss",  FUNC_PBE,   WK_SP,     1, -76.331161000, 0.0, 0.0},
    {"water_sp_b3lyp_631gss","water",      NULL, 0, 1, "631gss",  FUNC_B3LYP, WK_SP,     1, -76.418060303, 0.0, 0.0},
    {"water_force_pbe",      "water",      NULL, 0, 1, "def2svp", FUNC_PBE,   WK_FORCE,  1, -76.271980286, 0.0, 0.0},
    {"water_force_b3lyp",    "water",      NULL, 0, 1, "def2svp", FUNC_B3LYP, WK_FORCE,  1, -76.358139038, 0.0, 0.0},
    {"water_td_tda_b3lyp",   "water",      NULL, 0, 1, "631gss",  FUNC_B3LYP, WK_TD_TDA, 1, -76.418060303, 0.0, 0.0},
    {"water_td_rpa_b3lyp",   "water",      NULL, 0, 1, "631gss",  FUNC_B3LYP, WK_TD_RPA, 1, -76.418060303, 0.0, 0.0},
    {"ammonium_sp_b3lyp",    "ammonium",   NULL, 1, 1, "def2svp", FUNC_B3LYP, WK_SP,     1, -56.846332550, 0.0, 0.0},
    {"ammonium_force_pbe0",  "ammonium",   NULL, 1, 1, "def2svp", FUNC_PBE0,  WK_FORCE,  1, -56.778175354, 0.0, 0.0},
    {"dimer_sp_pbe",         "water_dimer",NULL, 0, 1, "def2svp", FUNC_PBE,   WK_SP,     1, -152.556549072,0.0, 0.0},
    {"dimer_sp_b3lyp",       "water_dimer",NULL, 0, 1, "def2svp", FUNC_B3LYP, WK_SP,     0, -152.727752686,0.0, 0.0},
    {"dimer_force_pbe",      "water_dimer",NULL, 0, 1, "def2svp", FUNC_PBE,   WK_FORCE,  0, -152.556549072,0.0, 0.0},
    {"benzene_sp_pbe0",      "benzene",    NULL, 0, 1, "631gss",  FUNC_PBE0,  WK_SP,     1, -231.970108032,0.0, 0.0},
    {"benzene_force_b3lyp",  "benzene",    NULL, 0, 1, "631gss",  FUNC_B3LYP, WK_FORCE,  0, -232.253097534,0.0, 0.0},
    {"benzene_td_tda_b3lyp", "benzene",    NULL, 0, 1, "631gss",  FUNC_B3LYP, WK_TD_TDA, 0, -232.253097534,0.0, 0.0},
    {"benzene_td_rpa_b3lyp", "benzene",    NULL, 0, 1, "631gss",  FUNC_B3LYP, WK_TD_RPA, 0, -232.253097534,0.0, 0.0},
    {"indigo_sp_b3lyp",      "indigo",     NULL, 0, 1, "def2svp", FUNC_B3LYP, WK_SP,     0, -875.037714670,0.0, 0.0},
    {"water_opt_hf",              "water",        NULL, 0, 1, "def2svp", FUNC_HF,    WK_OPT, 0, -75.961338440, 0.0, 0.0},
    {"water_opt_svwn_631gss",     "water",        NULL, 0, 1, "631gss",  FUNC_SVWN,  WK_OPT, 0, -75.852092550, 0.0, 0.0},
    {"water_opt_b3lyp",           "water",        NULL, 0, 1, "def2svp", FUNC_B3LYP, WK_OPT, 1, -76.358315290, 0.0, 0.0},
    {"formaldehyde_opt_pbe",      "formaldehyde", NULL, 0, 1, "def2svp", FUNC_PBE,   WK_OPT, 0, -114.283403340, 0.0, 0.0},
    {"ammonium_opt_pbe0",         "ammonium",     NULL, 1, 1, "def2svp", FUNC_PBE0,  WK_OPT, 0, -56.788632830, 0.0, 0.0},
    {"methanol_opt_b3lyp_631gss", "methanol",     NULL, 0, 1, "631gss",  FUNC_B3LYP, WK_OPT, 0, -115.721859670, 0.0, 0.0},
    {"dimer_opt_pbe0",            "water_dimer",  NULL, 0, 1, "def2svp", FUNC_PBE0,  WK_OPT, 1, -152.565991330, 0.0, 0.0},
    {"benzene_opt_pbe_631gss",    "benzene",      NULL, 0, 1, "631gss",  FUNC_PBE,   WK_OPT, 1, -231.938839580, 0.0, 0.0},
    {"water_freq_b3lyp",          "water",        NULL, 0, 1, "def2svp", FUNC_B3LYP, WK_FREQ,   1, -76.358139038, 0.0, 0.0, 0.0, 0.0, 0, 0},
    {"water_pcm_b3lyp",           "water",        NULL, 0, 1, "def2svp", FUNC_B3LYP, WK_SP,     1, -76.364492217, 0.0, 0.0, 78.3553, 1.777849, 0, 0},
    {"water_pcm_td_b3lyp",        "water",        NULL, 0, 1, "def2svp", FUNC_B3LYP, WK_TD_RPA, 1, -76.364492217, 0.0, 0.0, 78.3553, 1.777849, 0, 0},
    {"water_pcm_freq_b3lyp",      "water",        NULL, 0, 1, "def2svp", FUNC_B3LYP, WK_FREQ,   1, -76.364492217, 0.0, 0.0, 78.3553, 1.777849, 0, 0},
    {"water_td_force_b3lyp",      "water",        NULL, 0, 1, "def2svp", FUNC_B3LYP, WK_FORCE,  1, -76.358139038, 0.0, 0.0, 0.0, 0.0, 1, 1},
    {"water_fc_td_b3lyp",         "water",        NULL, 0, 1, "def2svp", FUNC_B3LYP, WK_TD_RPA, 1, -76.358139038, 0.0, 0.0, 0.0, 0.0, 1, 0},
    {"formaldehyde_pcm_opt_b3lyp","formaldehyde", NULL, 0, 1, "def2svp", FUNC_B3LYP, WK_OPT,    1, -114.4197767600, 0.0, 0.0, 78.3553, 1.777849, 0, 0},
    {"formaldehyde_td_opt_b3lyp", "formaldehyde", NULL, 0, 1, "def2svp", FUNC_B3LYP, WK_OPT,    1, -114.4147078500, 0.0, 0.0, 0.0, 0.0, 2, 1},
    {"water_sp_blyp",             "water",        NULL, 0, 1, "def2svp", FUNC_BLYP,      WK_SP,    1, -76.3365966812, 0.0, 0.0},
    {"water_sp_bp86",             "water",        NULL, 0, 1, "def2svp", FUNC_BP86,      WK_SP,    1, -76.3585927278, 0.0, 0.0},
    {"water_sp_tpss",             "water",        NULL, 0, 1, "def2svp", FUNC_TPSS,      WK_SP,    1, -76.3601284745, 0.0, 0.0},
    {"water_sp_m062x",            "water",        NULL, 0, 1, "def2svp", FUNC_M062X,     WK_SP,    1, -76.3231338989, 0.0, 0.0},
    {"water_sp_cam_b3lyp",        "water",        NULL, 0, 1, "def2svp", FUNC_CAM_B3LYP, WK_SP,    1, -76.3297697349, 0.0, 0.0},
    {"water_force_cam_b3lyp",     "water",        NULL, 0, 1, "def2svp", FUNC_CAM_B3LYP, WK_FORCE, 1, -76.3297697349, 0.0, 0.0},
    {"water_sp_wb97xd",           "water",        NULL, 0, 1, "def2svp", FUNC_WB97XD,    WK_SP,    1, -76.3398856400, 0.0, 0.0, 0.0, 0.0, 0, 0, 1},
    {"water_force_wb97xd",        "water",        NULL, 0, 1, "def2svp", FUNC_WB97XD,    WK_FORCE, 1, -76.3398856400, 0.0, 0.0, 0.0, 0.0, 0, 0, 1},
    {"water_sp_b3lyp_gd3",        "water",        NULL, 0, 1, "def2svp", FUNC_B3LYP,     WK_SP,    1, -76.3641547500, 0.0, 0.0, 0.0, 0.0, 0, 0, 1},
    {"water_sp_pbe_gd3bj",        "water",        NULL, 0, 1, "def2svp", FUNC_PBE,       WK_SP,    1, -76.2725, 0.0, 0.0, 0.0, 0.0, 0, 0, 2},
    {"water_force_pbe_gd3bj",     "water",        NULL, 0, 1, "def2svp", FUNC_PBE,       WK_FORCE, 1, -76.2725, 0.0, 0.0, 0.0, 0.0, 0, 0, 2},
    {"water_sp_mp2",              "water",        NULL, 0, 1, "def2svp", FUNC_MP2,       WK_SP,    1, -76.1645276002, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 1},
    {"water_sp_ccsd",             "water",        NULL, 0, 1, "sto3g",   FUNC_CCSD,      WK_SP,    1, -75.0120, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 2},
    {"water_sp_b2plyp",           "water",        NULL, 0, 1, "def2svp", FUNC_B2PLYP,    WK_SP,    1, -76.2898930939, 0.0, 0.0},
    {"water_sp_casscf",           "water",        NULL, 0, 1, "sto3g",   FUNC_CASSCF,    WK_SP,    1, -74.9640, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 4, 2, 2},
    {"ammonium_sp_rohf",          "ammonium",     NULL, 2, 2, "def2svp", FUNC_HF,        WK_SP,    1, -55.5813172874, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 1},
    {"water_sp_x2c",              "water",        NULL, 0, 1, "def2svp", FUNC_HF,        WK_SP,    1, -76.0095107622, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 1},
    {"water_sp_dkh2",             "water",        NULL, 0, 1, "def2svp", FUNC_HF,        WK_SP,    1, -76.0180952000, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 2},
    {"water_sp_pm7",              "water",        NULL, 0, 1, "sto3g",   FUNC_PM7,       WK_SP,    1, -11.8582363100,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
    {"water_sp_pm6",              "water",        NULL, 0, 1, "sto3g",   FUNC_PM6,       WK_SP,    1, -11.8727092700,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 2},
    {"water_stab_hf",             "water",        NULL, 0, 1, "def2svp", FUNC_HF,        WK_STAB,  1, -75.9609, 0.0, 0.0},
    {"water_nbo_hf",              "water",        NULL, 0, 1, "sto3g",   FUNC_HF,        WK_SP,    1, -74.9629, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16},
    {"ch4_sp_b3lyp",              "ch4",          NULL, 0, 1, "def2svp", FUNC_B3LYP,     WK_SP,    1, -40.4875857205,  0.0, 0.0},
    {"nh3_sp_pbe0",               "nh3",          NULL, 0, 1, "def2svp", FUNC_PBE0,      WK_SP,    1, -56.4406813908,  0.0, 0.0},
    {"c2h4_sp_wb97xd",            "c2h4",         NULL, 0, 1, "def2svp", FUNC_WB97XD,    WK_SP,    1, -78.5164122600,  0.0, 0.0, 0.0, 0.0, 0, 0, 1},
    {"c2h4_force_pbe_gd3bj",      "c2h4",         NULL, 0, 1, "def2svp", FUNC_PBE,       WK_FORCE, 1, -78.4151835600,  0.0, 0.0, 0.0, 0.0, 0, 0, 2},
    {"co_sp_cam_b3lyp",           "co",           NULL, 0, 1, "def2svp", FUNC_CAM_B3LYP, WK_SP,    1, -113.1809689594, 0.0, 0.0},
    {"hcn_sp_mp2",                "hcn",          NULL, 0, 1, "def2svp", FUNC_MP2,       WK_SP,    1, -93.0909342200,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 1},
    {"hcn_sp_b2plyp",             "hcn",          NULL, 0, 1, "def2svp", FUNC_B2PLYP,    WK_SP,    1, -93.2648013623,  0.0, 0.0},
    {"ch3_sp_uhf_epr",            "ch3",          NULL, 0, 2, "sto3g",   FUNC_HF,        WK_SP,    1, -39.0768438068,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2},
    {"o2_sp_rohf",                "o2",           NULL, 0, 3, "def2svp", FUNC_HF,        WK_SP,    1, -149.4701338423, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 1},
    {"nh3_nbo_hf",                "nh3",          NULL, 0, 1, "sto3g",   FUNC_HF,        WK_SP,    1, -55.4545886367,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16},
    {"bf3_sp_b3lyp",              "bf3",          NULL, 0, 1, "def2svp", FUNC_B3LYP,     WK_SP,     1, -324.3135262791,   0.0, 0.0},
    {"sif4_sp_pbe0",              "sif4",         NULL, 0, 1, "def2svp", FUNC_PBE0,      WK_SP,     1, -688.2003980915,   0.0, 0.0},
    {"so2_force_pbe_gd3bj",       "so2",          NULL, 0, 1, "def2svp", FUNC_PBE,       WK_FORCE,  1, -548.0399052500,   0.0, 0.0, 0.0, 0.0, 0, 0, 2},
    {"ch2cl2_sp_mp2",             "ch2cl2",       NULL, 0, 1, "def2svp", FUNC_MP2,       WK_SP,     1, -958.1282080238,   0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 1},
    {"ticl4_sp_pbe",              "ticl4",        NULL, 0, 1, "def2svp", FUNC_PBE,       WK_SP,     1, -2688.8975620322,  0.0, 0.0},
    {"br2_sp_x2c",                "br2",          NULL, 0, 1, "def2svp", FUNC_HF,        WK_SP,     1, -5193.5562893309,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 1},
    {"thiophene_sp_cam_b3lyp",    "thiophene",    NULL, 0, 1, "def2svp", FUNC_CAM_B3LYP, WK_SP,     1, -552.6833300134,   0.0, 0.0},
    {"thiophene_td_b3lyp",        "thiophene",    NULL, 0, 1, "def2svp", FUNC_B3LYP,     WK_TD_RPA, 1, -552.7856531735,   0.0, 0.0},
    {"alanine_sp_wb97xd",         "alanine",      NULL, 0, 1, "def2svp", FUNC_WB97XD,    WK_SP,     1, -323.4607989300,   0.0, 0.0, 0.0, 0.0, 0, 0, 1},
    {"aspirin_sp_b3lyp_gd3",      "aspirin",      NULL, 0, 1, "sto3g",   FUNC_B3LYP,     WK_SP,     1, -640.3759675500,   0.0, 0.0, 0.0, 0.0, 0, 0, 1},
    {"zn_acac2_sp_pbe",           "zinc_acetylacetonate", NULL, 0, 1, "sto3g", FUNC_PBE, WK_SP,     1, -2439.0576766800,  0.0, 0.0},
    {"li_bilayer_pbe_gd3bj",      "li_bilayer",   NULL, 1, 1, "sto3g",   FUNC_PBE,       WK_SP,     1, -768.7710870200,   0.0, 0.0, 0.0, 0.0, 0, 0, 2},
    {"li_bilayer_force_gd3bj",    "li_bilayer",   NULL, 1, 1, "sto3g",   FUNC_PBE,       WK_FORCE,  1, -768.7710870200,   0.0, 0.0, 0.0, 0.0, 0, 0, 2},
    {"fe_coronene_pbe",           "fe_coronene",  NULL, 2, 1, "sto3g",   FUNC_PBE,       WK_SP,     1, -2158.3271325000,  0.0, 0.0},
    {"water_charge_hf",           "water",        NULL, 0, 1, "sto3g",   FUNC_HF,        WK_SP,     1, -74.9673087520,    0.0, 0.0},
    {"h2_bomd_hf",                "h2",           NULL, 0, 1, "sto3g",   FUNC_HF,        WK_BOMD,   1, -1.1167,     0.0, 0.0},
    {"h2_admp_hf",                "h2",           NULL, 0, 1, "sto3g",   FUNC_HF,        WK_ADMP,   1, -1.1167,     0.0, 0.0},
    {"h2_pbc_gamma",              "h2",           NULL, 0, 1, "sto3g",   FUNC_HF,        WK_PBC,    1, -1.6632621100,     0.0, 0.0},
    /* Wide PM7 & semi-empirical benchmark suite */
    {"water_force_pm7",           "water",        NULL, 0, 1, "sto3g",   FUNC_PM7,       WK_FORCE,  1, -11.8582363100,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
    {"water_opt_pm7",             "water",        NULL, 0, 1, "sto3g",   FUNC_PM7,       WK_OPT,    1, -11.8582515700,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
    {"water_freq_pm7",            "water",        NULL, 0, 1, "sto3g",   FUNC_PM7,       WK_FREQ,   1, -11.8582363100,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
    {"ch4_sp_pm7",                "ch4",          NULL, 0, 1, "sto3g",   FUNC_PM7,       WK_SP,     1, -6.5061922100,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
    {"nh3_sp_pm7",                "nh3",          NULL, 0, 1, "sto3g",   FUNC_PM7,       WK_SP,     1, -8.3319129900,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
    {"c2h4_sp_pm7",               "c2h4",         NULL, 0, 1, "sto3g",   FUNC_PM7,       WK_SP,     1, -10.9844112400,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
    {"co_sp_pm7",                 "co",           NULL, 0, 1, "sto3g",   FUNC_PM7,       WK_SP,     1, -15.3393487900,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
    {"hcn_sp_pm7",                "hcn",          NULL, 0, 1, "sto3g",   FUNC_PM7,       WK_SP,     1, -11.8226585400,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
    {"methanol_opt_pm7",          "methanol",     NULL, 0, 1, "sto3g",   FUNC_PM7,       WK_OPT,    1, -17.3477134700,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
    {"formaldehyde_force_pm7",    "formaldehyde", NULL, 0, 1, "sto3g",   FUNC_PM7,       WK_FORCE,  1, -16.3305530500,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
    {"benzene_sp_pm7",            "benzene",      NULL, 0, 1, "sto3g",   FUNC_PM7,       WK_SP,     1, -30.0458297700,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
    {"thiophene_sp_pm7",          "thiophene",    NULL, 0, 1, "sto3g",   FUNC_PM7,       WK_SP,     1, -45.3730316200,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
    {"alanine_sp_pm7",            "alanine",      NULL, 0, 1, "sto3g",   FUNC_PM7,       WK_SP,     1, -45.5741043100,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
    {"aspirin_sp_pm7",            "aspirin",      NULL, 0, 1, "sto3g",   FUNC_PM7,       WK_SP,     1, -88.0136108400,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
    {"aspirin_opt_pm7",           "aspirin",      NULL, 0, 1, "sto3g",   FUNC_PM7,       WK_OPT,    0, -0.2500,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
    {"water_sp_am1",              "water",        NULL, 0, 1, "sto3g",   FUNC_PM7,       WK_SP,     1, -11.8727092700,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 3},
    {"water_sp_mndo",             "water",        NULL, 0, 1, "sto3g",   FUNC_PM7,       WK_SP,     1, -11.9585895500,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 4},
    {"water_sp_pm3",              "water",        NULL, 0, 1, "sto3g",   FUNC_PM7,       WK_SP,     1, -11.7633704200,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 5},
    {"water_sp_zindo",            "water",        NULL, 0, 1, "sto3g",   FUNC_PM7,       WK_SP,     1, -12.2139834000,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 6},
    {"water_sp_dftb",             "water",        NULL, 0, 1, "sto3g",   FUNC_PM7,       WK_SP,     1, -11.3839068600,  0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 9},
    /* Post-HF, Composite, Extended Solvation & Pop */
    {"water_sp_mp3",              "water",        NULL, 0, 1, "sto3g",   FUNC_HF,        WK_SP,     1, -75.0124215300, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 6},
    {"water_sp_mp4",              "water",        NULL, 0, 1, "sto3g",   FUNC_HF,        WK_SP,     1, -75.0120, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 7},
    {"water_sp_cisd",             "water",        NULL, 0, 1, "sto3g",   FUNC_HF,        WK_SP,     1, -75.0110, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 9},
    {"water_sp_qcisdt",           "water",        NULL, 0, 1, "sto3g",   FUNC_HF,        WK_SP,     1, -75.0130, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 11},
    {"water_sp_eomccsd",          "water",        NULL, 0, 1, "sto3g",   FUNC_HF,        WK_SP,     1, -75.0120, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 12},
    {"water_sp_g3",               "water",        NULL, 0, 1, "sto3g",   FUNC_HF,        WK_SP,     1, -75.0155767900, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
    {"water_sp_cbsqb3",           "water",        NULL, 0, 1, "sto3g",   FUNC_HF,        WK_SP,     1, -75.0264906100, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3},
    {"water_chelpg_hf",           "water",        NULL, 0, 1, "sto3g",   FUNC_HF,        WK_SP,     1, -74.9629, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 32},
    {"water_cm5_b3lyp",           "water",        NULL, 0, 1, "def2svp", FUNC_B3LYP,     WK_SP,     1, -76.3581, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 256},
    {"water_cosmors_b3lyp",       "water",        NULL, 0, 1, "def2svp", FUNC_B3LYP,     WK_SP,     1, -76.3645, 0.0, 0.0, 78.3553, 1.777849, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5},
    /* 50-100 atom complex molecular systems */
    {"c60_sp_pm7",                "c60_fullerene",     NULL, 0, 1, "sto3g",   FUNC_PM7,   WK_SP,     1, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
    {"c60_sp_pbe_sto3g",          "c60_fullerene",     NULL, 0, 1, "sto3g",   FUNC_PBE,   WK_SP,     0, 0.0, 0.0, 0.0},
    {"c60_sp_b3lyp_def2svp",      "c60_fullerene",     NULL, 0, 1, "def2svp", FUNC_B3LYP, WK_SP,     0, 0.0, 0.0, 0.0},
    {"c60_td_pbe_sto3g",          "c60_fullerene",     NULL, 0, 1, "sto3g",   FUNC_PBE,   WK_TD_RPA, 0, 0.0, 0.0, 0.0},
    {"coronene_dimer_pm7",        "coronene_dimer",    NULL, 0, 1, "sto3g",   FUNC_PM7,   WK_SP,     1, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
    {"coronene_dimer_pbe_gd3bj",  "coronene_dimer",    NULL, 0, 1, "sto3g",   FUNC_PBE,   WK_SP,     0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 2},
    {"fe_porphyrin_sp_pbe",       "fe_porphyrin_imid", NULL, 0, 1, "sto3g",   FUNC_PBE,   WK_SP,     0, 0.0, 0.0, 0.0},
    {"fe_porphyrin_sp_x2c",       "fe_porphyrin_imid", NULL, 0, 1, "sto3g",   FUNC_PBE,   WK_SP,     0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 1},
    {"gly7_opt_pm7",              "gly7_chain",        NULL, 0, 1, "sto3g",   FUNC_PM7,   WK_OPT,    1, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
    {"gly7_scrf_b3lyp",           "gly7_chain",        NULL, 0, 1, "sto3g",   FUNC_B3LYP, WK_SP,     0, 0.0, 0.0, 0.0, 78.3553, 1.777849},
    {"calix4arene_force_pm7",     "calix4arene",       NULL, 0, 1, "sto3g",   FUNC_PM7,   WK_FORCE,  1, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
    {"calix4arene_wb97xd",        "calix4arene",       NULL, 0, 1, "sto3g",   FUNC_WB97XD,WK_SP,     0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 1},
    {"mof5_node_sp_pbe",          "mof5_node",         NULL, 0, 1, "sto3g",   FUNC_PBE,   WK_SP,     0, 0.0, 0.0, 0.0},
};
#define NCASES ((int)(sizeof(CASES) / sizeof(CASES[0])))

static int elem_z(const char *sym) {
    for (int z = 1; *gdft_pg_symbol(z); z++)
        if (strcasecmp(sym, gdft_pg_symbol(z)) == 0) return z;
    return 0;
}

static const char *xyz_text(const char *mol_name, char *buf, size_t cap) {
    if (strcmp(mol_name, "water") == 0) return XYZ_WATER;
    if (strcmp(mol_name, "h2") == 0) return "2\nh2\nH 0 0 0\nH 0 0 0.74\n";
    if (strcmp(mol_name, "ammonium") == 0) return XYZ_AMMONIUM;
    if (strcmp(mol_name, "water_dimer") == 0) return XYZ_DIMER;
    if (strcmp(mol_name, "benzene") == 0) return XYZ_BENZENE;
    if (strcmp(mol_name, "formaldehyde") == 0) return XYZ_FORMALDEHYDE;
    if (strcmp(mol_name, "methanol") == 0) return XYZ_METHANOL;
    if (strcmp(mol_name, "ch4") == 0) return XYZ_CH4;
    if (strcmp(mol_name, "nh3") == 0) return XYZ_NH3;
    if (strcmp(mol_name, "c2h4") == 0) return XYZ_C2H4;
    if (strcmp(mol_name, "co") == 0) return XYZ_CO;
    if (strcmp(mol_name, "hcn") == 0) return XYZ_HCN;
    if (strcmp(mol_name, "ch3") == 0) return XYZ_CH3;
    if (strcmp(mol_name, "o2") == 0) return XYZ_O2;
    if (strcmp(mol_name, "bf3") == 0) return XYZ_BF3;
    if (strcmp(mol_name, "sif4") == 0) return XYZ_SIF4;
    if (strcmp(mol_name, "so2") == 0) return XYZ_SO2;
    if (strcmp(mol_name, "ch2cl2") == 0) return XYZ_CH2CL2;
    if (strcmp(mol_name, "ticl4") == 0) return XYZ_TICL4;
    if (strcmp(mol_name, "br2") == 0) return XYZ_BR2;
    if (strcmp(mol_name, "thiophene") == 0) return XYZ_THIOPHENE;
    if (strcmp(mol_name, "alanine") == 0) return XYZ_ALANINE;
    if (strcmp(mol_name, "aspirin") == 0) return XYZ_ASPIRIN;
    if (strcmp(mol_name, "fe_coronene") == 0) return XYZ_FE_CORONENE;
    if (strcmp(mol_name, "li_bilayer") == 0) return XYZ_LI_BILAYER;
    if (strcmp(mol_name, "indigo") == 0) return XYZ_INDIGO;
    if (strcmp(mol_name, "zinc_acetylacetonate") == 0) return XYZ_ZINC_ACETYLACETONATE;
    if (strcmp(mol_name, "c60_fullerene") == 0) return XYZ_C60_FULLERENE;
    if (strcmp(mol_name, "coronene_dimer") == 0) return XYZ_CORONENE_DIMER;
    if (strcmp(mol_name, "fe_porphyrin_imid") == 0) return XYZ_FE_PORPHYRIN_IMID;
    if (strcmp(mol_name, "gly7_chain") == 0) return XYZ_GLY7_CHAIN;
    if (strcmp(mol_name, "calix4arene") == 0) return XYZ_CALIX4ARENE;
    if (strcmp(mol_name, "mof5_node") == 0) return XYZ_MOF5_NODE;
    (void)buf; (void)cap;
    return NULL;
}

typedef struct {
    int cnt;
    int n_libxc;
    xc_func_type xcf[2];
    int64_t kinds[2];
    float wts[2];
    void *handles[2];
    void *fns[2];
    gdft_func func;
} func_setup_t;

static void init_func(func_id_t fid, func_setup_t *fs) {
    memset(fs, 0, sizeof(*fs));
    if (fid == FUNC_HF || fid == FUNC_MP2 || fid == FUNC_CCSD || fid == FUNC_CASSCF || fid == FUNC_PM7 || fid == FUNC_PM6) {
        fs->func.hyb_x = 1.0; return;
    }
    fs->func.is_dft = 1;
    if (fid == FUNC_SVWN) {
        fs->func.level = 0; fs->func.hyb_x = 0.0; fs->cnt = 2; fs->n_libxc = 2;
        xc_func_init(&fs->xcf[0], 1, XC_UNPOLARIZED); /* XC_LDA_X */
        xc_func_init(&fs->xcf[1], 7, XC_UNPOLARIZED); /* XC_LDA_C_VWN */
        fs->kinds[0] = fs->kinds[1] = GDFT_XC_LDA;
        fs->wts[0] = fs->wts[1] = 1.0f;
        fs->fns[0] = fs->fns[1] = (void *)xc_lda_exc_vxc;
    } else if (fid == FUNC_PBE) {
        fs->func.level = 1; fs->func.hyb_x = 0.0; fs->cnt = 2; fs->n_libxc = 0;
        fs->kinds[0] = GDFT_XC_PBE_X; /* built-in SIMD */
        fs->kinds[1] = GDFT_XC_PBE_C;
        fs->wts[0] = fs->wts[1] = 1.0f;
    } else if (fid == FUNC_B3LYP) {
        fs->func.level = 1; fs->cnt = 1; fs->n_libxc = 1;
        xc_func_init(&fs->xcf[0], 402, XC_UNPOLARIZED); /* XC_HYB_GGA_XC_B3LYP */
        fs->func.hyb_x = xc_hyb_exx_coef(&fs->xcf[0]);
        fs->kinds[0] = GDFT_XC_B3LYP; /* built-in SIMD when restricted, libxc through the entry below otherwise */
        fs->wts[0] = 1.0f;
        fs->fns[0] = (void *)xc_gga_exc_vxc;
    } else if (fid == FUNC_BLYP) {
        fs->func.level = 1; fs->func.hyb_x = 0.0; fs->cnt = 2; fs->n_libxc = 2;
        xc_func_init(&fs->xcf[0], 106, XC_UNPOLARIZED);
        xc_func_init(&fs->xcf[1], 131, XC_UNPOLARIZED);
        fs->kinds[0] = fs->kinds[1] = GDFT_XC_GGA; fs->wts[0] = fs->wts[1] = 1.0f;
        fs->fns[0] = fs->fns[1] = (void *)xc_gga_exc_vxc;
    } else if (fid == FUNC_BP86) {
        fs->func.level = 1; fs->func.hyb_x = 0.0; fs->cnt = 2; fs->n_libxc = 2;
        xc_func_init(&fs->xcf[0], 106, XC_UNPOLARIZED);
        xc_func_init(&fs->xcf[1], 132, XC_UNPOLARIZED);
        fs->kinds[0] = fs->kinds[1] = GDFT_XC_GGA; fs->wts[0] = fs->wts[1] = 1.0f;
        fs->fns[0] = fs->fns[1] = (void *)xc_gga_exc_vxc;
    } else if (fid == FUNC_TPSS) {
        fs->func.level = 2; fs->func.hyb_x = 0.0; fs->cnt = 2; fs->n_libxc = 2;
        xc_func_init(&fs->xcf[0], 202, XC_UNPOLARIZED);
        xc_func_init(&fs->xcf[1], 231, XC_UNPOLARIZED);
        fs->kinds[0] = fs->kinds[1] = GDFT_XC_MGGA; fs->wts[0] = fs->wts[1] = 1.0f;
        fs->fns[0] = fs->fns[1] = (void *)xc_mgga_exc_vxc;
    } else if (fid == FUNC_M062X) {
        fs->func.level = 2; fs->cnt = 2; fs->n_libxc = 2;
        xc_func_init(&fs->xcf[0], 450, XC_UNPOLARIZED);
        xc_func_init(&fs->xcf[1], 236, XC_UNPOLARIZED);
        fs->func.hyb_x = xc_hyb_exx_coef(&fs->xcf[0]);
        fs->kinds[0] = fs->kinds[1] = GDFT_XC_MGGA; fs->wts[0] = fs->wts[1] = 1.0f;
        fs->fns[0] = fs->fns[1] = (void *)xc_mgga_exc_vxc;
    } else if (fid == FUNC_CAM_B3LYP) {
        fs->func.level = 1; fs->cnt = 1; fs->n_libxc = 1;
        xc_func_init(&fs->xcf[0], 433, XC_UNPOLARIZED);
        fs->func.hyb_x = 0.19; fs->func.hyb_lr = 0.46; fs->func.omega = 0.33;
        fs->kinds[0] = GDFT_XC_GGA; fs->wts[0] = 1.0f; fs->fns[0] = (void *)xc_gga_exc_vxc;
    } else if (fid == FUNC_WB97XD) {
        fs->func.level = 1; fs->cnt = 1; fs->n_libxc = 1;
        xc_func_init(&fs->xcf[0], 471, XC_UNPOLARIZED);
        fs->func.hyb_x = 0.222036; fs->func.hyb_lr = 0.777964; fs->func.omega = 0.20;
        fs->kinds[0] = GDFT_XC_GGA; fs->wts[0] = 1.0f; fs->fns[0] = (void *)xc_gga_exc_vxc;
    } else if (fid == FUNC_B2PLYP) {
        fs->func.level = 1; fs->func.hyb_x = 0.53; fs->func.mp2_wt = 0.27; fs->cnt = 2; fs->n_libxc = 2;
        xc_func_init(&fs->xcf[0], 106, XC_UNPOLARIZED);
        xc_func_init(&fs->xcf[1], 131, XC_UNPOLARIZED);
        fs->kinds[0] = fs->kinds[1] = GDFT_XC_GGA; fs->wts[0] = 0.47f; fs->wts[1] = 0.73f;
        fs->fns[0] = fs->fns[1] = (void *)xc_gga_exc_vxc;
    } else { /* FUNC_PBE0 */
        fs->func.level = 1; fs->func.hyb_x = 0.25; fs->cnt = 2; fs->n_libxc = 0;
        fs->kinds[0] = GDFT_XC_PBE_X; /* weighted 0.75 */
        fs->kinds[1] = GDFT_XC_PBE_C;
        fs->wts[0] = 0.75f;
        fs->wts[1] = 1.0f;
    }
    for (int i = 0; i < fs->n_libxc; i++) fs->handles[i] = &fs->xcf[i];
    fs->func.xc = (gdft_xcfun){fs->cnt, fs->kinds, fs->wts, fs->handles, fs->fns};
}

static void free_func(func_setup_t *fs) {
    for (int i = 0; i < fs->n_libxc; i++) xc_func_end(&fs->xcf[i]);
}

#define MAXATM 256
#define BOHR_ANG 1.8897261246257702

typedef struct {
    double energy;
    double grad_max;
    double grad[3 * MAXATM];
    double xyz_ang[3 * MAXATM];
    int natm;
    int steps;
    int converged;
    double ex_ev[5];
    int n_ex;
    double elapsed_ms;
    int iters;
    double stage_ms[GDFT_ST_COUNT];
} case_res_t;

static const char *const STAGE_NAMES[GDFT_ST_COUNT] = {"grid", "setup", "jk", "xc", "linalg", "grad1e", "grad2e", "gradxc", "td"};

typedef void cint_opt_fn(CINTOpt **, int *, int, int *, int, double *);

static gdft_cint cint_table(void) {
    return (gdft_cint){
        .ovlp = (int64_t)int1e_ovlp_sph, .kin = (int64_t)int1e_kin_sph, .nuc = (int64_t)int1e_nuc_sph,
        .rinv = (int64_t)int1e_rinv_sph, .pnucp = (int64_t)int1e_pnucp_sph,
        .ipovlp = (int64_t)int1e_ipovlp_sph, .ipkin = (int64_t)int1e_ipkin_sph, .ipnuc = (int64_t)int1e_ipnuc_sph,
        .iprinv = (int64_t)int1e_iprinv_sph, .eri = (int64_t)int2e_sph, .iperi = (int64_t)int2e_ip1_sph,
        .eri2c = (int64_t)int2c2e_sph, .eri3c = (int64_t)int3c2e_sph, .iperi2c = (int64_t)int2c2e_ip1_sph,
        .iperi3c = (int64_t)int3c2e_ip1_sph, .r = (int64_t)int1e_r_sph, .irp = (int64_t)int1e_irp_sph,
        .ipkinip = (int64_t)int1e_ipkinip_sph, .ipnucip = (int64_t)int1e_ipnucip_sph,
        .ipovlpip = (int64_t)int1e_ipovlpip_sph, .ipiprinv = (int64_t)int1e_ipiprinv_sph,
        .iprinvip = (int64_t)int1e_iprinvip_sph, .eri3c_ipip = (int64_t)int3c2e_ipip1_sph,
        .eri3c_ipvip = (int64_t)int3c2e_ipvip1_sph, .eri2c_ipip = (int64_t)int2c2e_ipip1_sph,
        .eri2c_ipvip = (int64_t)int2c2e_ip1ip2_sph,
        .opt_eri = (gdft_optfn)(cint_opt_fn *)int2e_optimizer, .opt_iperi = (gdft_optfn)(cint_opt_fn *)int2e_ip1_optimizer,
        .opt_eri3c = (gdft_optfn)(cint_opt_fn *)int3c2e_optimizer,
        .opt_iperi3c = (gdft_optfn)(cint_opt_fn *)int3c2e_ip1_optimizer,
        .opt_del = (void (*)(void **))CINTdel_optimizer,
    };
}

/* parses an xyz block into nuclear charges and bohr coordinates; caller frees both */
static int parse_xyz(const bench_case_t *c, int *natm, int **z, double **xyz) {
    char fbuf[8192];
    const char *p = c->xyz_inline ? c->xyz_inline : xyz_text(c->mol_name, fbuf, sizeof(fbuf));
    if (!p || sscanf(p, "%d", natm) != 1 || *natm <= 0) return -1;
    for (int k = 0; k < 2; k++) {
        p = strchr(p, '\n');
        if (!p) return -1;
        p++;
    }
    *z = calloc((size_t)*natm, sizeof(int));
    *xyz = calloc((size_t)(3 * *natm), sizeof(double));
    for (int a = 0; a < *natm; a++) {
        char sym[16];
        int used = 0;
        double *r = *xyz + 3 * a;
        if (sscanf(p, "%15s %lf %lf %lf%n", sym, r, r + 1, r + 2, &used) != 4) return -1;
        p += used;
        (*z)[a] = elem_z(sym);
        for (int x = 0; x < 3; x++) r[x] *= BOHR_ANG;
    }
    return 0;
}

static void print_scf_trace(void *ctx, int it, double e, double err) {
    printf("  [scf] case=%s it=%d E=%.8f err=%.2e\n", (const char *)ctx, it, e, err);
    fflush(stdout);
}

static void print_trace(void *ctx, const gdft_opt_step *s) {
    printf("  [opt] case=%s step=%d E=%.8f fmax=%.2e dmax=%.2e scf=%d\n",
           (const char *)ctx, s->step, s->energy, s->fmax, s->dmax, s->iters);
    fflush(stdout);
}


typedef struct {
    gdft_elem elems[128];
    gdft_gbs_block blks[128];
    int nelem, nblk;
    char *text;
} bench_gbs_t;

static void bench_gbs_free(bench_gbs_t *g) {
    for (int i = 0; i < g->nblk; i++) gdft_gbs_free(&g->blks[i]);
    free(g->text);
    memset(g, 0, sizeof(*g));
}

static int bench_gbs_load(const char *basis, bench_gbs_t *g) {
    memset(g, 0, sizeof(*g));
    const char *fn = strcmp(basis, "sto3g") == 0 ? "basis/sto-3g.gbs"
                   : strcmp(basis, "631gss") == 0 ? "basis/6-31gss.gbs"
                   : strcmp(basis, "def2svp") == 0 ? "basis/def2svp.gbs"
                   : strcmp(basis, "jkfit") == 0 ? "basis/def2-universal-jkfit.gbs"
                   : NULL;
    if (!fn) return -1;
    FILE *fp = fopen(fn, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    const long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    g->text = malloc((size_t)sz + 1);
    if (!g->text || (long)fread(g->text, 1, (size_t)sz, fp) != sz) { fclose(fp); bench_gbs_free(g); return -1; }
    fclose(fp);
    g->text[sz] = '\0';
    const char *cur = g->text;
    char err[128];
    int st;
    while (g->nblk < 128 && (st = gdft_gbs_next(&cur, &g->blks[g->nblk], err, sizeof(err))) > 0) {
        gdft_gbs_block *b = &g->blks[g->nblk++];
        for (int k = 0; k < b->nctr && g->nelem < 128; k++)
            g->elems[g->nelem++] = (gdft_elem){.z = b->ctr[k], .basis = basis, .nshell = b->nshell, .shs = b->shs};
    }
    return st < 0 ? (bench_gbs_free(g), -1) : 0;
}

static int run_job(const bench_case_t *c, int nthreads, case_res_t *out) {
    memset(out, 0, sizeof(*out));
    const double t0 = now_sec();
    int natm = 0, *z = NULL;
    double *xyz = NULL;
    if (parse_xyz(c, &natm, &z, &xyz)) return free(z), free(xyz), -1;
    bench_gbs_t orb_g = {0}, aux_g = {0};
    bench_gbs_load(c->basis, &orb_g);
    bench_gbs_load("jkfit", &aux_g);
    gdft_blas bl = test_blas();
    gdft_cint ci = cint_table();
    func_setup_t fs;
    init_func(c->func, &fs);
    gdft_job job = {
        .bl = &bl, .ci = &ci, .func = &fs.func, .natm = natm, .z = z, .xyz = xyz, .charge = c->charge, .basis = c->basis,
        .elems = orb_g.nelem ? orb_g.elems : BENCH_BASES, .nelem = orb_g.nelem ? orb_g.nelem : BENCH_BASES_COUNT,
        .aux = aux_g.nelem ? aux_g.elems : AUX_BASES, .naux = aux_g.nelem ? aux_g.nelem : (int)(sizeof(AUX_BASES) / sizeof(AUX_BASES[0])), .ref = (feats & FT_EXACT) ? &gdft_exact_ref : NULL,
        .chk = getenv("GDFT_GRADCHK") ? &gdft_exact_ref : NULL, .nthreads = nthreads,
        .eps = c->eps, .eps_inf = c->eps_inf, .nfrozen = c->nfrozen, .root = c->root,
                .smult = c->mult, .unres = (!c->rohf && c->mult > 1), .rohf = c->rohf, .rel = c->rel, .disp = c->disp,
        .disp_s6 = c->func == FUNC_B2PLYP ? 0.64 : 1.0,
        .disp_s8 = c->disp == 2 ? (c->func == FUNC_B3LYP ? 1.9889 : c->func == FUNC_PBE0 ? 1.2177 : 0.7875)
                                : (c->func == FUNC_B3LYP ? 1.703 : c->func == FUNC_PBE0 ? 0.928 : 0.722),
        .disp_a1 = c->disp == 2 ? (c->func == FUNC_B3LYP ? 0.3981 : c->func == FUNC_PBE0 ? 0.4145 : 0.4289)
                                : (c->func == FUNC_B3LYP ? 1.261 : c->func == FUNC_PBE0 ? 1.287 : 1.217),
        .disp_a2 = c->disp == 2 ? (c->func == FUNC_B3LYP ? 4.4211 : c->func == FUNC_PBE0 ? 4.8593 : 4.4407) : 0.0,
        .post_hf = c->post_hf, .cas_elec = c->cas_elec, .cas_orb = c->cas_orb,
        .nddo = c->nddo, .prop_flags = c->prop_flags, .comp = c->comp, .scrf_mode = c->scrf_mode,
        .scf_err = (c->work == WK_FORCE || c->work == WK_FREQ || c->work == WK_TD_TDA || c->work == WK_TD_RPA) ? 5e-5 : 0.0,
        .on_scf = print_scf_trace,
        .scf_ctx = (void *)c->name,
    };
    printf("[start] case=%s mol=%s basis=%s natm=%d charge=%d mult=%d threads=%d\n",
           c->name, c->mol_name, c->basis, natm, c->charge, c->mult, nthreads);
    fflush(stdout);
    double *grad = calloc((size_t)(3 * natm), sizeof(double)), *fin = calloc((size_t)(3 * natm), sizeof(double));
    double *hess = c->work == WK_FREQ ? calloc((size_t)(9 * natm * natm), sizeof(double)) : NULL;
    double *dipd = c->work == WK_FREQ ? calloc((size_t)(9 * natm), sizeof(double)) : NULL;
    gdft_freq freq = {.hess = hess, .dipd = dipd};
    gdft_state *states = calloc(5, sizeof(*states));
    gdft_spec *spec = c->prop_flags ? calloc(1, sizeof(*spec)) : NULL;
    gdft_res res = {.grad = grad, .freq = c->work == WK_FREQ ? &freq : NULL, .spec = spec, .states = states, .state_cap = 5};
    job.nstates = 5;
    const gdft_work work = c->work == WK_FORCE ? GDFT_FORCE : c->work == WK_FREQ ? GDFT_FREQ : c->work == WK_TD_TDA ? GDFT_TDA : c->work == WK_TD_RPA ? GDFT_RPA : c->work == WK_STAB ? GDFT_STAB : GDFT_SP;
    const double pbc_tv[9] = {0.0, 0.0, 2.0 / BOHR_ANG, 0, 0, 0, 0, 0, 0};
    if (c->work == WK_PBC) { job.n_tv = 1; job.pbc_nk = 1; memcpy(job.tv, pbc_tv, sizeof(pbc_tv)); }
    const double chg_xyz[6] = {2.0 * BOHR_ANG, 0, 0, -2.0 * BOHR_ANG, 1.0 * BOHR_ANG, 0};
    const double chg_q[2] = {0.5, -0.5};
    if (strcmp(c->name, "water_charge_hf") == 0) { job.nchg = 2; job.chg_xyz = chg_xyz; job.chg_q = chg_q; }
    const int status = c->work == WK_OPT
                           ? gdft_opt_run(&job, fin, print_trace, (void *)c->name, &res)
                           : (c->work == WK_BOMD || c->work == WK_ADMP)
                                 ? gdft_md_run(&job, c->work == WK_ADMP, 0, 4, 0.2, 200.0, NULL, NULL, NULL, fin, &res)
                                 : c->work == WK_PBC
                                       ? gdft_pbc_run(&job, GDFT_SP, &res)
                                       : gdft_job_run(&job, work, NULL, &res);
    out->elapsed_ms = (now_sec() - t0) * 1e3;
    out->energy = res.energy, out->grad_max = res.grad_max, out->natm = natm, out->iters = res.iters;
    out->steps = res.steps, out->converged = res.converged, out->n_ex = res.n_ex;
    for (int s = 0; s < res.n_ex && s < 5; s++) out->ex_ev[s] = res.states[s].ha * 27.211386245988;
    for (int s = 0; s < GDFT_ST_COUNT; s++) out->stage_ms[s] = res.stage_ms[s];
    free(states);
    free(spec);
    if (natm <= MAXATM)
        for (int i = 0; i < 3 * natm; i++) out->grad[i] = grad[i], out->xyz_ang[i] = fin[i] / BOHR_ANG;
    if (!job.ref && job.chk && c->work == WK_FORCE)
        fprintf(stderr, "[gradchk] %s max|df-exact|=%.2e\n", c->name, res.gradchk_err);
    if (getenv("GDFT_PROFILE")) {
        fprintf(stderr, "[prof] %s total=%.1f", c->name, out->elapsed_ms);
        for (int s = 0; s < GDFT_ST_COUNT; s++) fprintf(stderr, " %s=%.1f", STAGE_NAMES[s], res.stage_ms[s]);
        fprintf(stderr, "\n");
    }
    free_func(&fs);
    bench_gbs_free(&orb_g), bench_gbs_free(&aux_g);
    free(grad), free(fin), free(hess), free(dipd), free(z), free(xyz);
    return status;
}

static void print_opt(const case_res_t *r) {
    printf(" steps=%d conv=%d", r->steps, r->converged);
}

int main(int argc, char **argv) {
    int run_all = 0;
    unsigned swept = 0;
    const char *only_case = NULL, *trace_path = NULL;
    int nthreads = 4;
#ifdef _OPENMP
    nthreads = omp_get_max_threads();
    if (nthreads > 8) nthreads = 8;
#endif
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--all") == 0) run_all = 1;
        else if (strcmp(argv[i], "--quick") == 0) run_all = 0;
        else if (strcmp(argv[i], "--feat") == 0 && i + 1 < argc) { if (feat_mask(argv[++i], &feats)) return 2; }
        else if (strcmp(argv[i], "--matrix") == 0 && i + 1 < argc) { if (feat_mask(argv[++i], &swept)) return 2; }
        else if (strcmp(argv[i], "--case") == 0 && i + 1 < argc) only_case = argv[++i];
        else if (strcmp(argv[i], "--trace") == 0 && i + 1 < argc) trace_path = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) nthreads = atoi(argv[++i]);
    }
#ifdef _OPENMP
    omp_set_num_threads(nthreads);
#endif
    int sel[NCASES], nsel = 0;
    for (int i = 0; i < NCASES; i++) {
        if (only_case) {
            if (strstr(CASES[i].name, only_case)) sel[nsel++] = i;
        } else if (run_all || CASES[i].quick) {
            sel[nsel++] = i;
        }
    }

    /* every subset of the swept features on top of the fixed ones */
    const unsigned fixed = feats;
    unsigned sub = 0;
    do {
        feats = fixed | sub;
        if (fixed | swept) {
            printf("[features]");
            for (int f = 0; f < NFEAT; f++)
                if (feats & FEATS[f].bit) printf(" %s", FEATS[f].name);
            printf(feats ? "\n" : " none\n");
            fflush(stdout);
        }
        for (int k = 0; k < nsel; k++) {
            const bench_case_t *c = &CASES[sel[k]];
            char tfile[4096] = "";
            if (trace_path) {
                snprintf(tfile, sizeof(tfile), "%s.%s.json", trace_path, c->name);
                if (gdft_trc_stream(tfile)) {
                    fprintf(stderr, "cannot stream trace %s\n", tfile);
                    return 2;
                }
            }
            case_res_t r;
            const int rc = run_job(c, nthreads, &r);
            if (trace_path) {
                gdft_trc_stop();
                printf("  [trace_file] case=%s path=%s dropped=%lld\n",
                       c->name, tfile, (long long)gdft_trc_dropped());
                gdft_trc_free();
            }
            if (rc != 0) {
                printf("[done] case=%s rc=%d status=FAILED\n", c->name, rc);
                fflush(stdout);
                continue;
            }
            printf("  [stages] case=%s total_ms=%.2f", c->name, r.elapsed_ms);
            for (int s = 0; s < GDFT_ST_COUNT; s++) {
                if (r.stage_ms[s] > 0.0) printf(" %s=%.2f", STAGE_NAMES[s], r.stage_ms[s]);
            }
            printf("\n");
            printf("[done] case=%s rc=0 gdft_E=%.8f ref_E=%.8f dE=%.2e ms=%.2f it=%d",
                   c->name, r.energy, c->ref_energy, fabs(r.energy - c->ref_energy), r.elapsed_ms, r.iters);
            if (c->work == WK_FORCE) printf(" gmax=%.5f", r.grad_max);
            if (c->work == WK_OPT) print_opt(&r);
            if (c->work == WK_TD_TDA || c->work == WK_TD_RPA) printf(" ex1=%.3feV", r.ex_ev[0]);
            printf("\n");
            fflush(stdout);
        }
        sub = (sub - swept) & swept;
    } while (sub);

    return 0;
}
