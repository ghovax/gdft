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
#include <sys/wait.h>
#include <time.h>
#include <signal.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif

extern CINTIntegralFunction int2e_ip1_sph;
extern CINTIntegralFunction int2c2e_sph, int3c2e_sph, int2c2e_ip1_sph;
extern CINTIntegralFunction int1e_irp_sph, int1e_ipkinip_sph, int1e_ipnucip_sph, int1e_ipovlpip_sph;
extern CINTIntegralFunction int1e_ipiprinv_sph, int1e_iprinvip_sph;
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

typedef enum { WK_SP = 0, WK_FORCE, WK_TD_TDA, WK_TD_RPA, WK_OPT, WK_FREQ } work_t;
typedef enum { FUNC_HF = 0, FUNC_SVWN, FUNC_PBE, FUNC_B3LYP, FUNC_PBE0 } func_id_t;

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
} bench_case_t;

static const char *XYZ_WATER =
    "3\nwater\n"
    "O 0.0 0.0 0.1173\n"
    "H 0.0 0.7572 -0.4692\n"
    "H 0.0 -0.7572 -0.4692\n";

static const char *XYZ_AMMONIUM =
    "5\nammonium\n"
    "N 0.000000 0.000000 0.000000\n"
    "H 0.630000 0.630000 0.630000\n"
    "H -0.630000 -0.630000 0.630000\n"
    "H -0.630000 0.630000 -0.630000\n"
    "H 0.630000 -0.630000 -0.630000\n";

static const char *XYZ_DIMER =
    "6\nwater dimer\n"
    "O 0.000000 0.000000 0.117300\n"
    "H 0.000000 0.757200 -0.469200\n"
    "H 0.000000 -0.757200 -0.469200\n"
    "O 2.900000 0.000000 -0.117300\n"
    "H 2.140000 0.000000 0.469200\n"
    "H 3.657000 0.000000 0.469200\n";

static const char *XYZ_FORMALDEHYDE =
    "4\nformaldehyde\n"
    "C 0.000000  0.000000 -0.529000\n"
    "O 0.000000  0.000000  0.676000\n"
    "H 0.000000  0.935000 -1.115000\n"
    "H 0.000000 -0.935000 -1.115000\n";

static const char *XYZ_METHANOL =
    "6\nmethanol\n"
    "C -0.046000  0.663000  0.000000\n"
    "O -0.046000 -0.758000  0.000000\n"
    "H -1.087000  0.976000  0.000000\n"
    "H  0.440000  1.072000  0.890000\n"
    "H  0.440000  1.072000 -0.890000\n"
    "H  0.860000 -1.058000  0.000000\n";

static const char *XYZ_BENZENE =
    "12\nbenzene\n"
    "C  1.39500000  0.00000000 0.0\n"
    "H  2.48000000  0.00000000 0.0\n"
    "C  0.69750000  1.20810544 0.0\n"
    "H  1.24000000  2.14774300 0.0\n"
    "C -0.69750000  1.20810544 0.0\n"
    "H -1.24000000  2.14774300 0.0\n"
    "C -1.39500000  0.00000000 0.0\n"
    "H -2.48000000  0.00000000 0.0\n"
    "C -0.69750000 -1.20810544 0.0\n"
    "H -1.24000000 -2.14774300 0.0\n"
    "C  0.69750000 -1.20810544 0.0\n"
    "H  1.24000000 -2.14774300 0.0\n";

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
    {"formaldehyde_pcm_opt_b3lyp","formaldehyde", NULL, 0, 1, "def2svp", FUNC_B3LYP, WK_OPT,    1, -114.42100000, 0.0, 0.0, 78.3553, 1.777849, 0, 0},
    {"formaldehyde_td_opt_b3lyp", "formaldehyde", NULL, 0, 1, "def2svp", FUNC_B3LYP, WK_OPT,    1, -114.27000000, 0.0, 0.0, 0.0, 0.0, 2, 1},
};
#define NCASES ((int)(sizeof(CASES) / sizeof(CASES[0])))

static int elem_z(const char *sym) {
    if (strcmp(sym, "H") == 0) return 1;
    if (strcmp(sym, "C") == 0) return 6;
    if (strcmp(sym, "N") == 0) return 7;
    if (strcmp(sym, "O") == 0) return 8;
    return 0;
}

static const char *xyz_text(const char *mol_name, char *buf, size_t cap) {
    if (strcmp(mol_name, "water") == 0) return XYZ_WATER;
    if (strcmp(mol_name, "ammonium") == 0) return XYZ_AMMONIUM;
    if (strcmp(mol_name, "water_dimer") == 0) return XYZ_DIMER;
    if (strcmp(mol_name, "benzene") == 0) return XYZ_BENZENE;
    if (strcmp(mol_name, "formaldehyde") == 0) return XYZ_FORMALDEHYDE;
    if (strcmp(mol_name, "methanol") == 0) return XYZ_METHANOL;
    char path[512];
    snprintf(path, sizeof(path), "benchmarks/molecules/%s.xyz", mol_name);
    FILE *fp = fopen(path, "r");
    if (!fp) return NULL;
    size_t n = fread(buf, 1, cap - 1, fp);
    fclose(fp);
    buf[n] = '\0';
    return buf;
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
    if (fid == FUNC_HF) { fs->func.hyb_x = 1.0; return; }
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

#define MAXATM 64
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
} case_res_t;

static const char *const STAGE_NAMES[GDFT_ST_COUNT] = {"grid", "setup", "jk", "xc", "linalg", "grad1e", "grad2e", "gradxc", "td"};

typedef void cint_opt_fn(CINTOpt **, int *, int, int *, int, double *);

static gdft_cint cint_table(void) {
    return (gdft_cint){
        .ovlp = (int64_t)int1e_ovlp_sph, .kin = (int64_t)int1e_kin_sph, .nuc = (int64_t)int1e_nuc_sph,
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

static void print_trace(void *ctx, const gdft_opt_step *s) {
    const int step = s->step;
    const double energy = s->energy;
    const double fmax = s->fmax;
    const double dmax = s->dmax;
    const int iters = s->iters;
    fprintf(stderr, "[opt] %s step %d E=%.8f fmax=%.2e dmax=%.2e scf=%d\n", (const char *)ctx, step, energy, fmax, dmax,
            iters);
}

static int run_job(const bench_case_t *c, int nthreads, case_res_t *out) {
    memset(out, 0, sizeof(*out));
    const double t0 = now_sec();
    int natm = 0, *z = NULL;
    double *xyz = NULL;
    if (parse_xyz(c, &natm, &z, &xyz)) return free(z), free(xyz), -1;
    gdft_blas bl = test_blas();
    gdft_cint ci = cint_table();
    func_setup_t fs;
    init_func(c->func, &fs);
    gdft_job job = {
        .bl = &bl, .ci = &ci, .func = &fs.func, .natm = natm, .z = z, .xyz = xyz, .charge = c->charge, .basis = c->basis,
        .elems = BENCH_BASES, .nelem = BENCH_BASES_COUNT, .aux = AUX_BASES,
        .naux = (int)(sizeof(AUX_BASES) / sizeof(AUX_BASES[0])), .ref = (feats & FT_EXACT) ? &gdft_exact_ref : NULL,
        .chk = getenv("GDFT_GRADCHK") ? &gdft_exact_ref : NULL, .nthreads = nthreads,
        .eps = c->eps, .eps_inf = c->eps_inf, .nfrozen = c->nfrozen, .root = c->root,
        .scf_err = (c->work == WK_FORCE || c->work == WK_FREQ || c->work == WK_TD_TDA || c->work == WK_TD_RPA) ? 5e-5 : 0.0,
    };
    double *grad = calloc((size_t)(3 * natm), sizeof(double)), *fin = calloc((size_t)(3 * natm), sizeof(double));
    double *hess = c->work == WK_FREQ ? calloc((size_t)(9 * natm * natm), sizeof(double)) : NULL;
    double *dipd = c->work == WK_FREQ ? calloc((size_t)(9 * natm), sizeof(double)) : NULL;
    gdft_freq freq = {.hess = hess, .dipd = dipd};
    gdft_state *states = calloc(5, sizeof(*states));
    gdft_res res = {.grad = grad, .freq = c->work == WK_FREQ ? &freq : NULL, .states = states, .state_cap = 5};
    job.nstates = 5;
    const gdft_work work = c->work == WK_FORCE ? GDFT_FORCE : c->work == WK_FREQ ? GDFT_FREQ : c->work == WK_TD_TDA ? GDFT_TDA : c->work == WK_TD_RPA ? GDFT_RPA : GDFT_SP;
    const int status = c->work == WK_OPT
                           ? gdft_opt_run(&job, fin, getenv("GDFT_OPT_TRACE") ? print_trace : NULL, (void *)c->name, &res)
                           : gdft_job_run(&job, work, NULL, &res);
    out->elapsed_ms = (now_sec() - t0) * 1e3;
    out->energy = res.energy, out->grad_max = res.grad_max, out->natm = natm, out->iters = res.iters;
    out->steps = res.steps, out->converged = res.converged, out->n_ex = res.n_ex;
    for (int s = 0; s < res.n_ex && s < 5; s++) out->ex_ev[s] = res.states[s].ha * 27.211386245988;
    free(states);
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
    free(grad), free(fin), free(hess), free(dipd), free(z), free(xyz);
    return status;
}

/* Steps, convergence and final structure of a Gaussian optimization. */
typedef struct {
    int natm, steps, converged;
    double xyz_ang[3 * MAXATM];
} g16_opt_t;

/* Largest difference between the interatomic distances of two structures, independent of orientation. */
static double dist_gap(int natm, const double *a, const double *b) {
    double worst = 0.0;
    for (int i = 0; i < natm; i++)
        for (int j = 0; j < i; j++) {
            double ra = 0.0, rb = 0.0;
            for (int x = 0; x < 3; x++) {
                ra += (a[3 * i + x] - a[3 * j + x]) * (a[3 * i + x] - a[3 * j + x]);
                rb += (b[3 * i + x] - b[3 * j + x]) * (b[3 * i + x] - b[3 * j + x]);
            }
            double gap = fabs(sqrt(ra) - sqrt(rb));
            worst = gap > worst ? gap : worst;
        }
    return worst;
}

static void print_opt(const case_res_t *r, const g16_opt_t *g) {
    printf(", %d opt steps (%s)", r->steps, r->converged ? "converged" : "unconverged");
    if (g->natm == r->natm)
        printf("; G16: %d steps (%s), $\\Delta r_{\\max} = %.4f$ Å",
               g->steps, g->converged ? "converged" : "unconverged",
               dist_gap(r->natm, r->xyz_ang, g->xyz_ang));
}

static const char *g16_method(func_id_t f) {
    switch (f) {
        case FUNC_HF: return "HF";
        case FUNC_SVWN: return "SVWN5";
        case FUNC_PBE: return "PBEPBE";
        case FUNC_B3LYP: return "B3LYP";
        case FUNC_PBE0: return "PBE1PBE";
    }
    return "B3LYP";
}

static const char *g16_bas(const char *b) {
    if (strcmp(b, "def2svp") == 0) return "def2SVP";
    if (strcmp(b, "631gss") == 0) return "6-31G**";
    return "STO-3G";
}

static const char *work_name(const bench_case_t *c) {
    if (c->root > 0 && c->work == WK_OPT) return "TD+Opt";
    if (c->root > 0 && c->work == WK_FORCE) return "TD Force";
    if (c->eps > 1.0 && c->work == WK_OPT) return "SCRF+Opt";
    if (c->eps > 1.0 && c->work == WK_FREQ) return "SCRF+Freq";
    if (c->eps > 1.0 && (c->work == WK_TD_TDA || c->work == WK_TD_RPA)) return "SCRF+TD";
    if (c->eps > 1.0) return "SCRF";
    if (c->nfrozen > 0 && (c->work == WK_TD_TDA || c->work == WK_TD_RPA)) return "TD (FC)";
    switch (c->work) {
        case WK_FORCE: return "Force";
        case WK_OPT: return "Opt";
        case WK_FREQ: return "Freq";
        case WK_TD_TDA: return "TDA";
        case WK_TD_RPA: return "TD";
        default: return "SP";
    }
}

static void fmt_sci_tex(double v, char *buf, size_t n) {
    if (v == 0.0) {
        snprintf(buf, n, "$0$");
        return;
    }
    char raw[32];
    snprintf(raw, sizeof(raw), "%.2e", v);
    char *ep = strchr(raw, 'e');
    if (!ep) {
        snprintf(buf, n, "$%s$", raw);
        return;
    }
    *ep = '\0';
    const int exp = atoi(ep + 1);
    snprintf(buf, n, "$%s \\times 10^{%d}$", raw, exp);
}

typedef struct {
    pid_t pid;
    double t0;
    char gjf[256];
    char logf[256];
} g16_proc_t;

static int start_g16_bin(const char *program, const char *tag, const bench_case_t *c, int nthreads, g16_proc_t *proc) {
    memset(proc, 0, sizeof(*proc));
    proc->pid = -1;
    if (!program || access(program, X_OK) != 0) return -1;
    char fbuf[8192];
    const char *txt = c->xyz_inline ? c->xyz_inline : xyz_text(c->mol_name, fbuf, sizeof(fbuf));
    if (!txt) return -1;
    const char *p = strchr(txt, '\n'); if (!p) return -1; p++;
    p = strchr(p, '\n'); if (!p) return -1; p++;

    snprintf(proc->gjf, sizeof(proc->gjf), "/tmp/gdft_%s_%s.gjf", tag, c->name);
    snprintf(proc->logf, sizeof(proc->logf), "/tmp/gdft_%s_%s.log", tag, c->name);
    FILE *fp = fopen(proc->gjf, "w");
    if (!fp) return -1;
    char wk[192] = "";
    if (c->work == WK_FORCE) snprintf(wk, sizeof(wk), "Force");
    else if (c->work == WK_OPT) snprintf(wk, sizeof(wk), "Opt");
    else if (c->work == WK_FREQ) snprintf(wk, sizeof(wk), "Freq");
    else if (c->work == WK_TD_TDA) snprintf(wk, sizeof(wk), "TD=(NStates=5) TDA");
    else if (c->work == WK_TD_RPA) snprintf(wk, sizeof(wk), "TD=(NStates=5)");
    if (c->root > 0) snprintf(wk + strlen(wk), sizeof(wk) - strlen(wk), " TD=(NStates=3,Root=%d)", c->root);
    if (c->eps > 1.0) snprintf(wk + strlen(wk), sizeof(wk) - strlen(wk), " SCRF=(Solvent=Water)");
    const char *route = getenv("GDFT_G16_ROUTE") ? getenv("GDFT_G16_ROUTE") : ""; /* Gaussian defaults */
    fprintf(fp, "%%nprocshared=%d\n%%mem=4GB\n#p %s/%s 5D 7F %s %s\n\n%s\n\n%d %d\n%s\n",
            nthreads, g16_method(c->func), g16_bas(c->basis), wk, route, c->name, c->charge, c->mult, p);
    fclose(fp);

    proc->t0 = now_sec();
    pid_t pid = fork();
    if (pid == 0) {
        setpgid(0, 0);
        char cmd[1024];
        snprintf(cmd, sizeof(cmd),
                 "env -i PATH=/usr/bin:/bin HOME=\"$HOME\" g16root=/opt "
                 "/bin/bash -c 'export GAUSS_SCRDIR=/tmp/gdft_g16_scr_$$; mkdir -p \"$GAUSS_SCRDIR\"; "
                 "source /opt/g16/bsd/g16.profile && %s %s %s; rm -rf \"$GAUSS_SCRDIR\"'",
                 program, proc->gjf, proc->logf);
        execl("/bin/sh", "sh", "-c", cmd, (char *)NULL);
        _exit(127);
    }
    if (pid < 0) return -1;
    proc->pid = pid;
    return 0;
}

static int parse_g16_log(const char *logf, double *g16_e, g16_opt_t *opt) {
    *g16_e = 0.0;
    FILE *lp = fopen(logf, "r");
    if (!lp) return -1;
    char line[512];
    int found = 0;
    while (fgets(line, sizeof(line), lp)) {
        if (opt && strstr(line, "Step number")) opt->steps++;
        if (opt && strstr(line, "Stationary point found")) opt->converged = 1;
        if (opt && (strstr(line, "Input orientation:") || strstr(line, "Standard orientation:"))) {
            for (int k = 0; k < 4; k++)
                if (!fgets(line, sizeof(line), lp)) break;
            int natm = 0, ctr, number, type;
            double x, y, w;
            while (natm < MAXATM && fgets(line, sizeof(line), lp) &&
                   sscanf(line, "%d %d %d %lf %lf %lf", &ctr, &number, &type, &x, &y, &w) == 6) {
                opt->xyz_ang[3 * natm] = x;
                opt->xyz_ang[3 * natm + 1] = y;
                opt->xyz_ang[3 * natm + 2] = w;
                natm++;
            }
            opt->natm = natm;
            continue;
        }
        char *sd = strstr(line, "SCF Done:");
        if (sd) {
            char *eq = strchr(sd, '=');
            if (eq) { *g16_e = strtod(eq + 1, NULL); found = 1; }
        }
    }
    fclose(lp);
    return found ? 0 : -1;
}

int main(int argc, char **argv) {
    int run_all = 0, use_g16 = 0;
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
        else if (strcmp(argv[i], "--g16") == 0) use_g16 = 1;
        else if (strcmp(argv[i], "--feat") == 0 && i + 1 < argc) { if (feat_mask(argv[++i], &feats)) return 2; }
        else if (strcmp(argv[i], "--matrix") == 0 && i + 1 < argc) { if (feat_mask(argv[++i], &swept)) return 2; }
        else if (strcmp(argv[i], "--case") == 0 && i + 1 < argc) only_case = argv[++i];
        else if (strcmp(argv[i], "--trace") == 0 && i + 1 < argc) trace_path = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) nthreads = atoi(argv[++i]);
    }
    const char *reb_bin = "/nas3/home/giovanni/library/g16/bin/g16";
    const char *opt_bin = getenv("GDFT_G16_CMD");
    if (!opt_bin) opt_bin = (access(reb_bin, X_OK) == 0) ? reb_bin : "/opt/g16/g16";
    const char *stk_bin = getenv("GDFT_G16_STOCK");
    if (!stk_bin && strcmp(opt_bin, "/opt/g16/g16") != 0 && access("/opt/g16/g16", X_OK) == 0)
        stk_bin = "/opt/g16/g16";
    if (use_g16 && access(opt_bin, X_OK) != 0) {
        fprintf(stderr, "[g16] %s not found; falling back to embedded reference energies.\n", opt_bin);
        use_g16 = 0;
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

    const int has_stk = use_g16 && stk_bin && access(stk_bin, X_OK) == 0;
    const char *to_env = getenv("GDFT_G16_TIMEOUT_MS");
    const double cap_ms = to_env ? strtod(to_env, NULL) : 30000.0;
    char opt_hdr[256], stk_hdr[256];
    snprintf(opt_hdr, sizeof(opt_hdr), "%s (s, (speedup))", opt_bin);
    if (has_stk) snprintf(stk_hdr, sizeof(stk_hdr), "%s (s, (speedup))", stk_bin);
    int opt_w = (int)strlen(opt_hdr);
    if (opt_w < 20) opt_w = 20;
    int stk_w = has_stk ? (int)strlen(stk_hdr) : 0;
    if (has_stk && stk_w < 20) stk_w = 20;

    printf("| %-28s | %-22s | %10s | %*s |", "Case", "Workflow", "gdft (s)", opt_w, opt_hdr);
    if (has_stk) printf(" %*s |", stk_w, stk_hdr);
    printf(" %22s | %-s |\n", "$\\lvert \\Delta E \\rvert$ (Ha)", "Notes");

    printf("| %-28s | %-22s | %10s | %*s |", ":---", ":---", "---:", opt_w, "---:");
    if (has_stk) printf(" %*s |", stk_w, "---:");
    printf(" %22s | %-s |\n", "---:", ":---");
    fflush(stdout);

    /* every subset of the swept features on top of the fixed ones */
    const unsigned fixed = feats;
    unsigned sub = 0;
    do {
        feats = fixed | sub;
        if (fixed | swept) {
            printf("-- features:");
            for (int f = 0; f < NFEAT; f++)
                if (feats & FEATS[f].bit) printf(" %s", FEATS[f].name);
            printf(feats ? "\n" : " none\n");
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
                fprintf(stderr, "trace: %s, %lld events dropped\n", tfile, (long long)gdft_trc_dropped());
                gdft_trc_free();
            }
            if (rc != 0) {
                char case_col[64];
                snprintf(case_col, sizeof(case_col), "`%s`", c->name);
                printf("| %-28s | FAILED | | |", case_col);
                if (has_stk) printf(" |");
                printf(" | |\n");
                continue;
            }
            char wf[64];
            snprintf(wf, sizeof(wf), "%s/%s %s", g16_method(c->func), g16_bas(c->basis), work_name(c));
            double ref_e = c->ref_energy, g_ms = 0.0, s_ms = 0.0;
            int g_ok = 0, s_ok = 0, s_running = 0;
            g16_opt_t go = {0};
            if (use_g16) {
                g16_proc_t op = {0}, sp = {0};
                const int op_started = (start_g16_bin(opt_bin, "opt", c, nthreads, &op) == 0);
                const int sp_started = has_stk && (start_g16_bin(stk_bin, "stk", c, nthreads, &sp) == 0);
                int op_done = !op_started, sp_done = !sp_started, st = 0;
                while (!op_done) {
                    if (waitpid(op.pid, &st, WNOHANG) != 0) {
                        g_ms = (now_sec() - op.t0) * 1e3;
                        op_done = 1;
                    } else if ((now_sec() - op.t0) * 1e3 > cap_ms) {
                        kill(-op.pid, SIGKILL);
                        waitpid(op.pid, &st, 0);
                        g_ms = (now_sec() - op.t0) * 1e3;
                        op_done = 2;
                    }
                    if (!sp_done && waitpid(sp.pid, &st, WNOHANG) != 0) {
                        s_ms = (now_sec() - sp.t0) * 1e3;
                        sp_done = 1;
                    }
                    if (!op_done) {
                        struct timespec slp = {0, 5000000L};
                        nanosleep(&slp, NULL);
                    }
                }
                if (op_done == 1) {
                    double ge = 0.0;
                    if (parse_g16_log(op.logf, &ge, &go) == 0) ref_e = ge, g_ok = 1;
                }
                if (sp_started && !sp_done) {
                    if (waitpid(sp.pid, &st, WNOHANG) != 0) {
                        s_ms = (now_sec() - sp.t0) * 1e3;
                        sp_done = 1;
                    } else {
                        kill(-sp.pid, SIGKILL);
                        waitpid(sp.pid, &st, 0);
                        s_running = 1;
                    }
                }
                if (sp_done == 1) {
                    double se = 0.0;
                    s_ok = (parse_g16_log(sp.logf, &se, NULL) == 0);
                }
            }
            char case_col[64], g_col[64] = "—", s_col[64] = "—", de_col[48];
            snprintf(case_col, sizeof(case_col), "`%s`", c->name);
            fmt_sci_tex(fabs(r.energy - ref_e), de_col, sizeof(de_col));
            if (g_ok) snprintf(g_col, sizeof(g_col), "%.3f (**%.2f**)", g_ms / 1e3, g_ms / r.elapsed_ms);
            if (s_ok) snprintf(s_col, sizeof(s_col), "%.3f (**%.2f**)", s_ms / 1e3, s_ms / r.elapsed_ms);
            else if (s_running) snprintf(s_col, sizeof(s_col), "—");
            else if (has_stk) snprintf(s_col, sizeof(s_col), "timeout");
            printf("| %-28s | %-22s | %10.4f | %*s |",
                   case_col, wf, r.elapsed_ms / 1e3, opt_w, g_col);
            if (has_stk) printf(" %*s |", stk_w, s_col);
            printf(" %22s | %d SCF iters", de_col, r.iters);
            if (c->work == WK_FORCE) printf(", $g_{\\max} = %.5f$ Ha/$a_0$", r.grad_max);
            if (c->work == WK_OPT) print_opt(&r, &go);
            if (c->work == WK_TD_TDA || c->work == WK_TD_RPA) printf(", $S_1 = %.3f$ eV", r.ex_ev[0]);
            printf(" |\n");
            fflush(stdout);
        }
        sub = (sub - swept) & swept;
    } while (sub);

    return 0;
}
