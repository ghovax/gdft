#include "gdft.h"
#include "test_blas.h"
#include "basis_data.h"
#include "aux_data.h"
#include "cint.h"
#include "cint_funcs.h"
#include "xc.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif

extern CINTIntegralFunction int2e_ip1_sph;
extern CINTIntegralFunction int2c2e_sph, int3c2e_sph;
extern void int3c2e_ip1_optimizer(CINTOpt **opt, int *atm, int natm, int *bas, int nbas, double *env);
extern CINTIntegralFunction int2c2e_ip1_sph;
extern void int3c2e_optimizer(CINTOpt **opt, int *atm, int natm, int *bas, int nbas, double *env);

/* optional methods, toggled by --feat a,b or swept on and off by --matrix a,b */
enum { FT_DF = 1u << 0 };
static const struct { const char *name; unsigned bit; const char *what; } FEATS[] = {
    {"df", FT_DF, "density-fitted J and K"},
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

typedef struct {
    int64_t cnt;
    const int64_t *kind;
    const float *wt;
    void *const *handle;
    void *const *fn;
} XcFuncs;

typedef struct {
    const float *ctrs;
    const int64_t *atoms, *momenta;
    const int64_t *prim0, *nprim, *c0, *nctr;
    const float *exps, *coeffs, *min_exp;
    const int64_t *fn0, *nfn;
    const int64_t *nmono, *mpow, *row_offs, *term0;
    const float *term_c;
    const int64_t *term_mono, *term_nr;
    int64_t nshell, nfunction, nmonomial;
    float exp_cut;
} XcBasis;

typedef struct {
    int64_t nblocks;
    const int64_t *blks;
    const float *points;
    const float *wts;
    const int64_t *act;
    const int64_t *fns;
    const int64_t *starts;
    const int64_t *offs;
    float *cache;
    int64_t cache_ord;
} XcGrid;

typedef enum { WK_SP = 0, WK_FORCE, WK_TD_TDA, WK_TD_RPA, WK_OPT } Workload;
typedef enum { FUNC_HF = 0, FUNC_SVWN, FUNC_PBE, FUNC_B3LYP, FUNC_PBE0 } FuncId;

typedef struct {
    const char *name;
    const char *mol_name;
    const char *xyz_inline; /* NULL -> load benchmarks/molecules/<mol_name>.xyz */
    int charge;
    int mult;
    const char *basis; /* "sto3g", "def2svp", "631gss" */
    FuncId func;
    Workload work;
    int quick;
    double ref_energy;
    double ref_grad_max;
    double ref_ex_ev;
} BenchCase;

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

static const BenchCase CASES[] = {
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
    {"water_opt_b3lyp",           "water",        NULL, 0, 1, "def2svp", FUNC_B3LYP, WK_OPT, 0, -76.358315290, 0.0, 0.0},
    {"formaldehyde_opt_pbe",      "formaldehyde", NULL, 0, 1, "def2svp", FUNC_PBE,   WK_OPT, 0, -114.283403340, 0.0, 0.0},
    {"ammonium_opt_pbe0",         "ammonium",     NULL, 1, 1, "def2svp", FUNC_PBE0,  WK_OPT, 0, -56.788632830, 0.0, 0.0},
    {"methanol_opt_b3lyp_631gss", "methanol",     NULL, 0, 1, "631gss",  FUNC_B3LYP, WK_OPT, 0, -115.721859670, 0.0, 0.0},
    {"dimer_opt_pbe0",            "water_dimer",  NULL, 0, 1, "def2svp", FUNC_PBE0,  WK_OPT, 0, -152.565991330, 0.0, 0.0},
    {"benzene_opt_pbe_631gss",    "benzene",      NULL, 0, 1, "631gss",  FUNC_PBE,   WK_OPT, 0, -231.938839580, 0.0, 0.0},
};
#define NCASES ((int)(sizeof(CASES) / sizeof(CASES[0])))

static int elem_z(const char *sym) {
    if (strcmp(sym, "H") == 0) return 1;
    if (strcmp(sym, "C") == 0) return 6;
    if (strcmp(sym, "N") == 0) return 7;
    if (strcmp(sym, "O") == 0) return 8;
    return 0;
}

static const BenchElemBasis *find_elem_basis(int z, const char *bname) {
    for (int i = 0; i < BENCH_BASES_COUNT; i++) {
        if (BENCH_BASES[i].z == z && strcmp(BENCH_BASES[i].basis, bname) == 0) return &BENCH_BASES[i];
    }
    return NULL;
}

static const char *mol_xyz_text(const char *mol_name, char *buf, size_t cap) {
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
    int natm, nbas, nao, nelec, nocc;
    int *atm, *bas, *z;
    double *env, *coords_d;
    float *coords_f;
    int env_len;
    int64_t *ao_offs, *ao_sh, *sh_atm;
    /* XcBasis storage */
    float *ctrs, *exps, *coeffs, *min_exp;
    int64_t *atoms, *momenta, *prim0, *nprim, *c0, *nctr, *fn0, *nfn;
    XcBasis xc_basis;
} MolSystem;

static void free_mol(MolSystem *m) {
    free(m->atm); free(m->bas); free(m->z); free(m->env);
    free(m->coords_d); free(m->coords_f);
    free(m->ao_offs); free(m->ao_sh); free(m->sh_atm);
    free(m->ctrs); free(m->exps); free(m->coeffs); free(m->min_exp);
    free(m->atoms); free(m->momenta); free(m->prim0); free(m->nprim);
    free(m->c0); free(m->nctr); free(m->fn0); free(m->nfn);
}

static int build_mol(const BenchCase *c, MolSystem *m) {
    memset(m, 0, sizeof(*m));
    char fbuf[8192];
    const char *txt = c->xyz_inline ? c->xyz_inline : mol_xyz_text(c->mol_name, fbuf, sizeof(fbuf));
    if (!txt) return -1;
    const char *p = txt;
    int natm = 0;
    if (sscanf(p, "%d", &natm) != 1 || natm <= 0) return -1;
    p = strchr(p, '\n'); if (!p) return -1; p++;
    p = strchr(p, '\n'); if (!p) return -1; p++;

    m->natm = natm;
    m->z = calloc((size_t)natm, sizeof(int));
    m->coords_d = calloc((size_t)(3 * natm), sizeof(double));
    m->coords_f = calloc((size_t)(3 * natm), sizeof(float));
    m->atm = calloc((size_t)(natm * ATM_SLOTS), sizeof(int));

    int total_z = 0;
    const double bohr = 1.8897261246257702;
    for (int a = 0; a < natm; a++) {
        char sym[16];
        double x = 0, y = 0, z = 0;
        if (sscanf(p, "%15s %lf %lf %lf", sym, &x, &y, &z) != 4) return -1;
        const char *nl = strchr(p, '\n');
        p = nl ? nl + 1 : p + strlen(p);
        int za = elem_z(sym);
        if (za <= 0) return -1;
        m->z[a] = za;
        total_z += za;
        m->coords_d[3 * a + 0] = x * bohr;
        m->coords_d[3 * a + 1] = y * bohr;
        m->coords_d[3 * a + 2] = z * bohr;
        m->coords_f[3 * a + 0] = (float)m->coords_d[3 * a + 0];
        m->coords_f[3 * a + 1] = (float)m->coords_d[3 * a + 1];
        m->coords_f[3 * a + 2] = (float)m->coords_d[3 * a + 2];
    }
    m->nelec = total_z - c->charge;
    m->nocc = m->nelec / 2;

    int nbas = 0, nprim_tot = 0, ncoeff_tot = 0, nao = 0;
    for (int a = 0; a < natm; a++) {
        const BenchElemBasis *eb = find_elem_basis(m->z[a], c->basis);
        if (!eb) return -1;
        nbas += eb->nshell;
        for (int s = 0; s < eb->nshell; s++) {
            const BenchShell *sh = &eb->shells[s];
            nprim_tot += sh->nprim;
            ncoeff_tot += sh->nprim * sh->nctr;
            nao += sh->nctr * (2 * sh->l + 1);
        }
    }
    m->nbas = nbas;
    m->nao = nao;
    m->bas = calloc((size_t)(nbas * BAS_SLOTS), sizeof(int));
    int env_cap = PTR_ENV_START + 3 * natm + nprim_tot + ncoeff_tot + 64;
    m->env = calloc((size_t)env_cap, sizeof(double));
    int off = PTR_ENV_START;
    for (int a = 0; a < natm; a++) {
        m->atm[a * ATM_SLOTS + CHARGE_OF] = m->z[a];
        m->atm[a * ATM_SLOTS + PTR_COORD] = off;
        m->env[off++] = m->coords_d[3 * a + 0];
        m->env[off++] = m->coords_d[3 * a + 1];
        m->env[off++] = m->coords_d[3 * a + 2];
    }

    m->ao_offs = calloc((size_t)(nbas + 1), sizeof(int64_t));
    m->ao_sh = calloc((size_t)nao, sizeof(int64_t));
    m->sh_atm = calloc((size_t)nbas, sizeof(int64_t));
    m->ctrs = calloc((size_t)(3 * nbas), sizeof(float));
    m->atoms = calloc((size_t)nbas, sizeof(int64_t));
    m->momenta = calloc((size_t)nbas, sizeof(int64_t));
    m->prim0 = calloc((size_t)nbas, sizeof(int64_t));
    m->nprim = calloc((size_t)nbas, sizeof(int64_t));
    m->c0 = calloc((size_t)nbas, sizeof(int64_t));
    m->nctr = calloc((size_t)nbas, sizeof(int64_t));
    m->exps = calloc((size_t)nprim_tot, sizeof(float));
    m->coeffs = calloc((size_t)ncoeff_tot, sizeof(float));
    m->min_exp = calloc((size_t)nbas, sizeof(float));
    m->fn0 = calloc((size_t)nbas, sizeof(int64_t));
    m->nfn = calloc((size_t)nbas, sizeof(int64_t));

    int sh_idx = 0, p_off = 0, c_off = 0, ao_cur = 0;
    for (int a = 0; a < natm; a++) {
        const BenchElemBasis *eb = find_elem_basis(m->z[a], c->basis);
        for (int s = 0; s < eb->nshell; s++) {
            const BenchShell *sh = &eb->shells[s];
            m->bas[sh_idx * BAS_SLOTS + ATOM_OF] = a;
            m->bas[sh_idx * BAS_SLOTS + ANG_OF] = sh->l;
            m->bas[sh_idx * BAS_SLOTS + NPRIM_OF] = sh->nprim;
            m->bas[sh_idx * BAS_SLOTS + NCTR_OF] = sh->nctr;
            m->bas[sh_idx * BAS_SLOTS + PTR_EXP] = off;
            float min_e = 1e30f;
            for (int i = 0; i < sh->nprim; i++) {
                m->env[off++] = sh->exps[i];
                m->exps[p_off + i] = (float)sh->exps[i];
                if ((float)sh->exps[i] < min_e) min_e = (float)sh->exps[i];
            }
            m->bas[sh_idx * BAS_SLOTS + PTR_COEFF] = off;
            for (int i = 0; i < sh->nprim * sh->nctr; i++) {
                m->env[off++] = sh->coeffs[i];
                m->coeffs[c_off + i] = (float)sh->coeffs[i];
            }
            int nf = sh->nctr * (2 * sh->l + 1);
            m->ao_offs[sh_idx] = ao_cur;
            for (int f = 0; f < nf; f++) m->ao_sh[ao_cur + f] = sh_idx;
            m->sh_atm[sh_idx] = a;
            m->ctrs[3 * sh_idx + 0] = m->coords_f[3 * a + 0];
            m->ctrs[3 * sh_idx + 1] = m->coords_f[3 * a + 1];
            m->ctrs[3 * sh_idx + 2] = m->coords_f[3 * a + 2];
            m->atoms[sh_idx] = a;
            m->momenta[sh_idx] = sh->l;
            m->prim0[sh_idx] = p_off;
            m->nprim[sh_idx] = sh->nprim;
            m->c0[sh_idx] = c_off;
            m->nctr[sh_idx] = sh->nctr;
            m->min_exp[sh_idx] = min_e;
            m->fn0[sh_idx] = ao_cur;
            m->nfn[sh_idx] = nf;

            p_off += sh->nprim;
            c_off += sh->nprim * sh->nctr;
            ao_cur += nf;
            sh_idx++;
        }
    }
    m->ao_offs[nbas] = ao_cur;
    m->env_len = off;
    m->xc_basis = (XcBasis){
        m->ctrs, m->atoms, m->momenta, m->prim0, m->nprim, m->c0, m->nctr,
        m->exps, m->coeffs, m->min_exp, m->fn0, m->nfn,
        XC_NMONO, XC_MPOW, XC_ROW_OFFS, XC_TERM0, XC_TERM_C, XC_TERM_MONO, XC_TERM_NR,
        nbas, nao, XC_NMONOMIAL, 30.0f
    };
    return 0;
}

typedef struct {
    uint64_t code;
    int64_t idx;
} MortonItem;

static uint64_t split_by_3(uint32_t a) {
    uint64_t x = a & 0x1fffffULL;
    x = (x | (x << 32)) & 0x1f00000000ffffULL;
    x = (x | (x << 16)) & 0x1f0000ff0000ffULL;
    x = (x | (x << 8)) & 0x100f00f00f00f00fULL;
    x = (x | (x << 4)) & 0x10c30c30c30c30c3ULL;
    x = (x | (x << 2)) & 0x1249249249249249ULL;
    return x;
}

static int cmp_morton(const void *a, const void *b) {
    uint64_t ca = ((const MortonItem *)a)->code, cb = ((const MortonItem *)b)->code;
    return (ca > cb) - (ca < cb);
}

typedef struct {
    int64_t npoints, nblocks;
    float *points, *wts, *cache;
    int64_t *blks, *act, *fns, *starts, *offs;
    XcGrid xc_grid;
} MolGrid;

static void free_grid(MolGrid *g) {
    free(g->points); free(g->wts); free(g->cache);
    free(g->blks); free(g->act); free(g->fns); free(g->starts); free(g->offs);
}

static void build_grid(const MolSystem *m, int cache_ord, int nthreads, MolGrid *g) {
    memset(g, 0, sizeof(*g));
    int64_t max_pts = 0;
    for (int a = 0; a < m->natm; a++) max_pts += (m->z[a] == 1 ? 50 : 75) * LEB_N;

    float *raw_pts = malloc((size_t)(3 * max_pts) * sizeof(float));
    float *raw_wts = malloc((size_t)max_pts * sizeof(float));
    int64_t *raw_own = malloc((size_t)max_pts * sizeof(int64_t));
    int64_t np_raw = 0;
    const double ln2 = log(2.0);
    /* Exact 26-point Lebedev (L=7) weights for core/far-tail radial pruning (reuses LEB_PTS[0..25]). */
    static const float LEB26_W[3] = {
        (float)(4.0 * M_PI / 21.0),
        (float)(4.0 * M_PI * 4.0 / 105.0),
        (float)(4.0 * M_PI * 9.0 / 280.0)
    };
    static const float LEB6_W = (float)(4.0 * M_PI / 6.0);
    for (int a = 0; a < m->natm; a++) {
        int nrad = (m->z[a] == 1) ? 50 : 75;
        double ra = (double)bragg_slater_bohr(m->z[a]);
        double step = M_PI / (double)(nrad + 1);
        for (int ir = 1; ir <= nrad; ir++) {
            double ang = step * (double)ir;
            double node = cos(ang);
            double logt = log((1.0 - node) / 2.0);
            double r = -pow(1.0 + node, 0.6) * logt / ln2;
            double dr = step * sin(ang) * pow(1.0 + node, 0.6) / ln2 *
                        (-0.6 / (1.0 + node) * logt + 1.0 / (1.0 - node));
            double wr = r * r * dr;
            int use_tiny = (r < 0.12 * ra || r > 8.0 * ra);
            int use_small = !use_tiny && (r < 0.30 * ra || r > 5.0 * ra);
            int nang = use_tiny ? 6 : (use_small ? 26 : LEB_N);
            for (int il = 0; il < nang; il++) {
                float x = m->coords_f[3 * a + 0] + (float)r * LEB_PTS[il][0];
                float y = m->coords_f[3 * a + 1] + (float)r * LEB_PTS[il][1];
                float z = m->coords_f[3 * a + 2] + (float)r * LEB_PTS[il][2];
                float aw = use_tiny ? LEB6_W
                                    : (use_small ? (il < 6 ? LEB26_W[0] : (il < 18 ? LEB26_W[1] : LEB26_W[2]))
                                                 : LEB_PTS[il][3]);
                raw_pts[3 * np_raw + 0] = x;
                raw_pts[3 * np_raw + 1] = y;
                raw_pts[3 * np_raw + 2] = z;
                raw_wts[np_raw] = (float)(wr * (double)aw);
                raw_own[np_raw] = a;
                np_raw++;
            }
        }
    }

    float *inv_dist = calloc((size_t)(m->natm * m->natm), sizeof(float));
    float *adjust = calloc((size_t)(m->natm * m->natm), sizeof(float));
    for (int a = 0; a < m->natm; a++) {
        float ra = bragg_slater_bohr(m->z[a]);
        for (int b = 0; b < m->natm; b++) {
            if (a == b) continue;
            float dx = m->coords_f[3 * a + 0] - m->coords_f[3 * b + 0];
            float dy = m->coords_f[3 * a + 1] - m->coords_f[3 * b + 1];
            float dz = m->coords_f[3 * a + 2] - m->coords_f[3 * b + 2];
            float d = sqrtf(dx * dx + dy * dy + dz * dz);
            inv_dist[a * m->natm + b] = d > 1e-12f ? 1.0f / d : 0.0f;
            float rb = bragg_slater_bohr(m->z[b]);
            float chi = ra / rb;
            float u = (chi - 1.0f) / (chi + 1.0f);
            float aab = u / (u * u - 1.0f);
            if (aab > 0.5f) aab = 0.5f;
            if (aab < -0.5f) aab = -0.5f;
            adjust[a * m->natm + b] = aab;
        }
    }
    float *becke_w = malloc((size_t)np_raw * sizeof(float));
    gdft_becke(raw_pts, raw_own, np_raw, m->coords_f, m->natm, inv_dist, adjust, 3, becke_w, nthreads);
    free(inv_dist); free(adjust);

    int64_t nkeep = 0;
    float pmin[3] = {1e30f, 1e30f, 1e30f}, pmax[3] = {-1e30f, -1e30f, -1e30f};
    for (int64_t i = 0; i < np_raw; i++) {
        float w = raw_wts[i] * becke_w[i];
        if (w > 1e-12f) {
            raw_wts[nkeep] = w;
            raw_pts[3 * nkeep + 0] = raw_pts[3 * i + 0];
            raw_pts[3 * nkeep + 1] = raw_pts[3 * i + 1];
            raw_pts[3 * nkeep + 2] = raw_pts[3 * i + 2];
            for (int k = 0; k < 3; k++) {
                if (raw_pts[3 * nkeep + k] < pmin[k]) pmin[k] = raw_pts[3 * nkeep + k];
                if (raw_pts[3 * nkeep + k] > pmax[k]) pmax[k] = raw_pts[3 * nkeep + k];
            }
            nkeep++;
        }
    }
    free(becke_w); free(raw_own);

    MortonItem *items = malloc((size_t)nkeep * sizeof(MortonItem));
    float scale[3];
    for (int k = 0; k < 3; k++) {
        float span = pmax[k] - pmin[k];
        scale[k] = span > 1e-6f ? ((float)((1 << 21) - 1) / span) : 0.0f;
    }
    for (int64_t i = 0; i < nkeep; i++) {
        uint32_t ix = (uint32_t)((raw_pts[3 * i + 0] - pmin[0]) * scale[0]);
        uint32_t iy = (uint32_t)((raw_pts[3 * i + 1] - pmin[1]) * scale[1]);
        uint32_t iz = (uint32_t)((raw_pts[3 * i + 2] - pmin[2]) * scale[2]);
        items[i].code = (split_by_3(ix) << 2) | (split_by_3(iy) << 1) | split_by_3(iz);
        items[i].idx = i;
    }
    qsort(items, (size_t)nkeep, sizeof(MortonItem), cmp_morton);

    g->npoints = nkeep;
    g->points = malloc((size_t)(3 * nkeep) * sizeof(float));
    g->wts = malloc((size_t)nkeep * sizeof(float));
    for (int64_t i = 0; i < nkeep; i++) {
        int64_t src = items[i].idx;
        g->points[3 * i + 0] = raw_pts[3 * src + 0];
        g->points[3 * i + 1] = raw_pts[3 * src + 1];
        g->points[3 * i + 2] = raw_pts[3 * src + 2];
        g->wts[i] = raw_wts[src];
    }
    free(items); free(raw_pts); free(raw_wts);

    const int64_t CHUNK = 256;
    g->nblocks = (nkeep + CHUNK - 1) / CHUNK;
    g->blks = malloc((size_t)(g->nblocks + 1) * sizeof(int64_t));
    for (int64_t b = 0; b < g->nblocks; b++) g->blks[b] = b * CHUNK;
    g->blks[g->nblocks] = nkeep;

    g->act = calloc((size_t)g->nblocks, sizeof(int64_t));
    g->starts = calloc((size_t)g->nblocks, sizeof(int64_t));
    g->offs = malloc((size_t)g->nblocks * sizeof(int64_t));
    for (int64_t b = 0; b < g->nblocks; b++) g->starts[b] = b * m->nao;
    int64_t *tmp_fns = malloc((size_t)(g->nblocks * m->nao) * sizeof(int64_t));
    g->xc_grid = (XcGrid){g->nblocks, g->blks, g->points, g->wts, g->act, tmp_fns, g->starts, g->offs, NULL, cache_ord};
    gdft_xc_select(&m->xc_basis, &g->xc_grid, nthreads, 1e-10f, tmp_fns, g->act);

    int64_t tot_fns = 0;
    for (int64_t b = 0; b < g->nblocks; b++) tot_fns += g->act[b];
    g->fns = malloc((size_t)(tot_fns > 0 ? tot_fns : 1) * sizeof(int64_t));
    int64_t cur = 0, cache_elems = 0;
    for (int64_t b = 0; b < g->nblocks; b++) {
        g->starts[b] = cur;
        if (g->act[b] > 0) memcpy(g->fns + cur, tmp_fns + b * m->nao, (size_t)g->act[b] * sizeof(int64_t));
        cur += g->act[b];
        int64_t np_b = g->blks[b + 1] - g->blks[b];
        g->offs[b] = cache_elems;
        cache_elems += (cache_ord ? 4 : 1) * g->act[b] * np_b;
    }
    free(tmp_fns);
    g->xc_grid.fns = g->fns;
    g->cache = malloc((size_t)(cache_elems > 0 ? cache_elems : 1) * sizeof(float));
    g->xc_grid.cache = g->cache;
    gdft_xc_cache(&m->xc_basis, &g->xc_grid, nthreads);
}

typedef struct {
    int is_dft;
    int level; /* 0=LDA, 1=GGA */
    double hyb_x;
    int cnt;
    int n_libxc;
    xc_func_type funcs[2];
    int64_t kinds[2];
    float wts[2];
    void *handles[2];
    void *fns[2];
    XcFuncs xc_funcs;
} FuncSetup;

static void init_func(FuncId fid, FuncSetup *fs) {
    memset(fs, 0, sizeof(*fs));
    if (fid == FUNC_HF) { fs->is_dft = 0; fs->hyb_x = 1.0; return; }
    fs->is_dft = 1;
    if (fid == FUNC_SVWN) {
        fs->level = 0; fs->hyb_x = 0.0; fs->cnt = 2; fs->n_libxc = 2;
        xc_func_init(&fs->funcs[0], 1, XC_UNPOLARIZED); /* XC_LDA_X */
        xc_func_init(&fs->funcs[1], 7, XC_UNPOLARIZED); /* XC_LDA_C_VWN */
        fs->kinds[0] = fs->kinds[1] = 1; /* XC_LDA */
        fs->wts[0] = fs->wts[1] = 1.0f;
        fs->fns[0] = fs->fns[1] = (void *)xc_lda_exc_vxc;
    } else if (fid == FUNC_PBE) {
        fs->level = 1; fs->hyb_x = 0.0; fs->cnt = 2; fs->n_libxc = 0;
        fs->kinds[0] = 6; /* XC_PBE_X (built-in SIMD) */
        fs->kinds[1] = 7; /* XC_PBE_C (built-in SIMD) */
        fs->wts[0] = fs->wts[1] = 1.0f;
    } else if (fid == FUNC_B3LYP) {
        fs->level = 1; fs->cnt = 1; fs->n_libxc = 1;
        xc_func_init(&fs->funcs[0], 402, XC_UNPOLARIZED); /* XC_HYB_GGA_XC_B3LYP */
        fs->hyb_x = xc_hyb_exx_coef(&fs->funcs[0]);
        fs->kinds[0] = 2;
        fs->wts[0] = 1.0f;
        fs->fns[0] = (void *)xc_gga_exc_vxc;
    } else { /* FUNC_PBE0 */
        fs->level = 1; fs->hyb_x = 0.25; fs->cnt = 2; fs->n_libxc = 0;
        fs->kinds[0] = 6; /* 0.75 * XC_PBE_X */
        fs->kinds[1] = 7; /* 1.00 * XC_PBE_C */
        fs->wts[0] = 0.75f;
        fs->wts[1] = 1.0f;
    }
    for (int i = 0; i < fs->n_libxc; i++) fs->handles[i] = &fs->funcs[i];
    fs->xc_funcs = (XcFuncs){fs->cnt, fs->kinds, fs->wts, fs->handles, fs->fns};
}

static void free_func(FuncSetup *fs) {
    for (int i = 0; i < fs->n_libxc; i++) xc_func_end(&fs->funcs[i]);
}

#define BENCH_MAX_ATOMS 64

/* Density carried from one geometry to the next as the SCF starting guess. */
typedef struct {
    double *dens;
    int64_t size;
} WarmStart;

typedef struct {
    double energy;
    double grad_max;
    double grad[3 * BENCH_MAX_ATOMS];
    double coords_ang[3 * BENCH_MAX_ATOMS];
    int natm;
    int steps;
    int converged;
    double ex_ev[5];
    int n_ex;
    double elapsed_ms;
    int iters;
} CaseResult;

/* Superposition of Atomic Densities (SAD) initial guess via 1-atom RHF per unique element. */
static void sad_guess(const MolSystem *m, const Blas *bl, double *D_d) {
    int64_t n = m->nao;
    memset(D_d, 0, (size_t)(n * n) * sizeof(double));
    int done_z[128] = {0};
    double *atom_d[128] = {0};
    int64_t atom_n[128] = {0};
    for (int a = 0; a < m->natm; a++) {
        int z = m->z[a];
        if (z <= 0 || z >= 128) continue;
        if (!done_z[z]) {
            done_z[z] = 1;
            int sh0 = -1, sh1 = -1;
            for (int s = 0; s < m->nbas; s++) {
                if (m->bas[s * BAS_SLOTS + ATOM_OF] == a) {
                    if (sh0 < 0) sh0 = s;
                    sh1 = s + 1;
                }
            }
            if (sh0 < 0) continue;
            int64_t na = m->ao_offs[sh1] - m->ao_offs[sh0], na2 = na * na;
            int64_t ao0 = m->ao_offs[sh0];
            int atm_1[6];
            memcpy(atm_1, m->atm + a * ATM_SLOTS, ATM_SLOTS * sizeof(int));
            int nsh_a = sh1 - sh0;
            int *bas_1 = malloc((size_t)(nsh_a * BAS_SLOTS) * sizeof(int));
            for (int s = 0; s < nsh_a; s++) {
                memcpy(bas_1 + s * BAS_SLOTS, m->bas + (sh0 + s) * BAS_SLOTS, BAS_SLOTS * sizeof(int));
                bas_1[s * BAS_SLOTS + ATOM_OF] = 0;
            }
            int64_t *offs_1 = malloc((size_t)(nsh_a + 1) * sizeof(int64_t));
            for (int s = 0; s <= nsh_a; s++) offs_1[s] = m->ao_offs[sh0 + s] - ao0;
            int64_t w_ov = gdft_query_work((int64_t)int1e_ovlp_sph, 2, atm_1, 1, bas_1, nsh_a, m->env);
            int64_t w_kn = gdft_query_work((int64_t)int1e_kin_sph,  2, atm_1, 1, bas_1, nsh_a, m->env);
            int64_t w_nc = gdft_query_work((int64_t)int1e_nuc_sph,  2, atm_1, 1, bas_1, nsh_a, m->env);
            int64_t w_2e = gdft_query_work((int64_t)int2e_sph,      4, atm_1, 1, bas_1, nsh_a, m->env);
            const int64_t sh_rng[2] = {0, nsh_a};
            double *Sa = calloc((size_t)na2, sizeof(double));
            double *Ta = calloc((size_t)na2, sizeof(double));
            double *Va = calloc((size_t)na2, sizeof(double));
            double *Ha = calloc((size_t)na2, sizeof(double));
            gdft_int_mat((int64_t)int1e_ovlp_sph, 0, w_ov, Sa, offs_1, sh_rng, sh_rng, 1, 1, na, na, atm_1, 1, bas_1, nsh_a, m->env, 1);
            gdft_int_mat((int64_t)int1e_kin_sph,  0, w_kn, Ta, offs_1, sh_rng, sh_rng, 1, 1, na, na, atm_1, 1, bas_1, nsh_a, m->env, 1);
            gdft_int_mat((int64_t)int1e_nuc_sph,  0, w_nc, Va, offs_1, sh_rng, sh_rng, 1, 1, na, na, atm_1, 1, bas_1, nsh_a, m->env, 1);
            for (int64_t i = 0; i < na2; i++) Ha[i] = Ta[i] + Va[i];
            int64_t np_a = (int64_t)nsh_a * (nsh_a + 1) / 2;
            int64_t *s0 = malloc((size_t)np_a * sizeof(int64_t)), *s1 = malloc((size_t)np_a * sizeof(int64_t));
            gdft_shell_pairs(0, nsh_a, s0, s1);
            double *sch_a = calloc((size_t)(nsh_a * nsh_a), sizeof(double));
            gdft_schwarz((int64_t)int2e_sph, 0, w_2e, sch_a, offs_1, s0, s1, np_a, nsh_a, atm_1, 1, bas_1, nsh_a, m->env, 1);
            double *Xa = calloc((size_t)na2, sizeof(double));
            double *Ca = calloc((size_t)na2, sizeof(double));
            double *Fa = calloc((size_t)na2, sizeof(double));
            double *Da = calloc((size_t)na2, sizeof(double));
            double *Dnew = calloc((size_t)na2, sizeof(double));
            double *half_a = calloc((size_t)(2 * na2), sizeof(double));
            double *jk_a = calloc((size_t)(2 * na2), sizeof(double));
            double *eps_a = calloc((size_t)na, sizeof(double));
            int64_t nmo_a = gdft_scf_orth_d(bl, na, Sa, 1e-7, Xa);
            /* Fractional spherical atomic occupations */
            double occ[128] = {0};
            if (z == 1) { occ[0] = 1.0; }
            else if (z == 2) { occ[0] = 2.0; }
            else if (z <= 10) {
                occ[0] = 2.0;
                if (z <= 4) { occ[1] = (double)(z - 2); }
                else { occ[1] = 2.0; double rem = (double)(z - 4) / 3.0; occ[2] = occ[3] = occ[4] = rem; }
            } else {
                int rem = z;
                for (int64_t k = 0; k < nmo_a && rem > 0; k++) {
                    double take = rem >= 2 ? 2.0 : (double)rem;
                    occ[k] = take; rem -= (int)take;
                }
            }
            gdft_scf_diag_d(bl, 1, na, nmo_a, Ha, Xa, Ca, eps_a);
            for (int it = 0; it < 8; it++) {
                memset(Dnew, 0, (size_t)na2 * sizeof(double));
                for (int64_t k = 0; k < nmo_a; k++) {
                    if (occ[k] <= 0.0) continue;
                    for (int64_t u = 0; u < na; u++)
                        for (int64_t v = 0; v < na; v++)
                            Dnew[u * na + v] += occ[k] * Ca[u * nmo_a + k] * Ca[v * nmo_a + k];
                }
                if (it == 0) memcpy(Da, Dnew, (size_t)na2 * sizeof(double));
                else for (int64_t i = 0; i < na2; i++) Da[i] = 0.5 * Dnew[i] + 0.5 * Da[i];
                memset(half_a, 0, (size_t)(2 * na2) * sizeof(double));
                gdft_direct_jk((int64_t)int2e_sph, 0, w_2e, Da, 1, Da, Da, 1, 0, na, offs_1, sch_a, nsh_a, 1e-8, atm_1, 1, bas_1, nsh_a, m->env, half_a, 1);
                gdft_sym_halves(half_a, 2, na, jk_a, 1);
                for (int64_t i = 0; i < na2; i++) Fa[i] = Ha[i] + jk_a[i] - 0.5 * jk_a[na2 + i];
                gdft_scf_diag_d(bl, 1, na, nmo_a, Fa, Xa, Ca, eps_a);
            }
            atom_d[z] = Da;
            atom_n[z] = na;
            free(bas_1); free(offs_1); free(Sa); free(Ta); free(Va); free(Ha);
            free(s0); free(s1); free(sch_a); free(Xa); free(Ca); free(Fa);
            free(Dnew); free(half_a); free(jk_a); free(eps_a);
        }
        /* Copy atomic block onto atom a's diagonal */
        int sh0 = -1, sh1 = -1;
        for (int s = 0; s < m->nbas; s++) {
            if (m->bas[s * BAS_SLOTS + ATOM_OF] == a) {
                if (sh0 < 0) sh0 = s;
                sh1 = s + 1;
            }
        }
        if (sh0 >= 0 && atom_d[z]) {
            int64_t ao0 = m->ao_offs[sh0], na = atom_n[z];
            for (int64_t u = 0; u < na; u++)
                for (int64_t v = 0; v < na; v++)
                    D_d[(ao0 + u) * n + (ao0 + v)] = atom_d[z][u * na + v];
        }
    }
    for (int z = 0; z < 128; z++) free(atom_d[z]);
}

/* Wall time per stage of one process, printed per case when GDFT_PROFILE is set. */
enum { ST_GRID, ST_SETUP, ST_JK, ST_XC, ST_LINALG, ST_GRAD1, ST_GRAD2, ST_GRADXC, ST_TD, ST_COUNT };
static const char *const STAGE_NAMES[ST_COUNT] = {"grid", "setup", "jk", "xc", "linalg", "grad1e", "grad2e", "gradxc", "td"};
static double stage_ms[ST_COUNT];

static void lap_stage(int stage, double *mark) {
    double now = now_sec();
    stage_ms[stage] += (now - *mark) * 1e3;
    *mark = now;
}

/* density-fitting factors B (nfit, n, n) over the jkfit auxiliary basis */
/* fitting data the gradient needs after the SCF */
typedef struct {
    float *facs, *rm12;
    double *env;
    int *bas;
    int64_t *offs, naux, nfit, nsh;
} DfCtx;

static void df_free(DfCtx *d) {
    free(d->facs), free(d->rm12), free(d->env), free(d->bas), free(d->offs);
    memset(d, 0, sizeof(*d));
}

static float *df_build(const MolSystem *m, const Blas *bl, const double *schwarz, int nthreads, DfCtx *ctx) {
    const BenchElemBasis *eb[128] = {0};
    int64_t nsh = m->nbas, nprim = 0, env_len = PTR_ENV_START;
    for (size_t k = 0; k < sizeof(AUX_BASES) / sizeof(AUX_BASES[0]); k++) eb[AUX_BASES[k].z] = &AUX_BASES[k];
    for (int a = 0; a < m->natm; a++) {
        if (!eb[m->z[a]]) return NULL;
        nsh += eb[m->z[a]]->nshell;
        for (int s = 0; s < eb[m->z[a]]->nshell; s++) nprim += eb[m->z[a]]->shells[s].nprim;
    }
    for (int s = 0; s < m->nbas; s++) {
        const int *b = m->bas + s * BAS_SLOTS;
        const int64_t end = b[PTR_COEFF] + b[NPRIM_OF] * b[NCTR_OF];
        if (end > env_len) env_len = end;
    }
    double *env = calloc((size_t)(env_len + 2 * nprim), sizeof(double));
    int *bas = calloc((size_t)(nsh * BAS_SLOTS), sizeof(int));
    int64_t *offs = calloc((size_t)(nsh + 1), sizeof(int64_t));
    memcpy(env, m->env, (size_t)env_len * sizeof(double));
    memcpy(bas, m->bas, (size_t)(m->nbas * BAS_SLOTS) * sizeof(int));
    memcpy(offs, m->ao_offs, (size_t)m->nbas * sizeof(int64_t));
    offs[m->nbas] = m->nao;
    int64_t sh = m->nbas;
    for (int a = 0; a < m->natm; a++)
        for (int s = 0; s < eb[m->z[a]]->nshell; s++, sh++) {
            const BenchShell *x = &eb[m->z[a]]->shells[s];
            int *b = bas + sh * BAS_SLOTS;
            b[ATOM_OF] = a, b[ANG_OF] = x->l, b[NPRIM_OF] = x->nprim, b[NCTR_OF] = 1;
            b[PTR_EXP] = (int)env_len;
            for (int i = 0; i < x->nprim; i++) env[env_len++] = x->exps[i];
            b[PTR_COEFF] = (int)env_len;
            for (int i = 0; i < x->nprim; i++) env[env_len++] = x->coeffs[i];
            offs[sh + 1] = offs[sh] + 2 * x->l + 1;
        }
    const int64_t n = m->nao, naux = offs[nsh] - n;
    float *rm12 = calloc((size_t)(naux * naux), sizeof(float));
    float *facs = gdft_big_alloc((size_t)(naux * n * n) * sizeof(float));
    CINTOpt *opt = NULL;
    int3c2e_optimizer(&opt, (int *)m->atm, m->natm, bas, nsh, env);
    const int64_t w2 = gdft_query_work((int64_t)int2c2e_sph, 2, (int *)m->atm, m->natm, bas, nsh, env);
    const int64_t w3 = gdft_query_work((int64_t)int3c2e_sph, 3, (int *)m->atm, m->natm, bas, nsh, env);
    const int64_t kept = gdft_df_make(bl, (int64_t)int2c2e_sph, w2, (int64_t)int3c2e_sph, (int64_t)opt, w3, offs, m->nbas,
                                      schwarz, 1e-10, 1e-10, (int *)m->atm, m->natm, bas, nsh, env, rm12, facs, nthreads);
    CINTdel_optimizer(&opt);
    if (kept <= 0) free(facs), facs = NULL;
    *ctx = (DfCtx){facs, rm12, env, bas, offs, naux, kept, nsh};
    return facs;
}

/* adds the fitted two-electron gradient; occ holds L with D = L L^T */
static int df_grad(const MolSystem *m, const Blas *bl, const DfCtx *d, const double *schwarz, const double *dens,
                   const float *occ, int64_t no, double hyb_x, int nthreads, double *grad) {
    CINTOpt *opt = NULL;
    int3c2e_ip1_optimizer(&opt, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
    const int64_t w3 = gdft_query_work((int64_t)int3c2e_ip1_sph, 3, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
    const int64_t w2 = gdft_query_work((int64_t)int2c2e_ip1_sph, 2, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
    const int bad = gdft_df_grad(bl, (int64_t)int3c2e_ip1_sph, (int64_t)opt, w3, (int64_t)int2c2e_ip1_sph, w2, d->facs,
                                 d->rm12, d->nfit, d->offs, m->nbas, schwarz, dens, occ, no, hyb_x, 1e-10, (int *)m->atm,
                                 m->natm, d->bas, d->nsh, d->env, grad, nthreads);
    CINTdel_optimizer(&opt);
    return bad;
}

static int run_case(const BenchCase *c, int nthreads, CaseResult *res, WarmStart *warm) {
    memset(res, 0, sizeof(*res));
    double t0 = now_sec(), mark = t0;
    Blas bl = test_blas();
    MolSystem m;
    if (build_mol(c, &m) != 0) return -1;

    FuncSetup fs;
    init_func(c->func, &fs);

    MolGrid grid;
    if (fs.is_dft) {
        int cache_ord = (fs.level > 0 || c->work == WK_FORCE) ? 1 : 0;
        build_grid(&m, cache_ord, nthreads, &grid);
    }
    lap_stage(ST_GRID, &mark);

    int64_t n = m.nao, nn = n * n;
    int64_t w1 = gdft_query_work((int64_t)int1e_ovlp_sph, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
    int64_t wkin = gdft_query_work((int64_t)int1e_kin_sph,  2, m.atm, m.natm, m.bas, m.nbas, m.env);
    int64_t wnuc = gdft_query_work((int64_t)int1e_nuc_sph,  2, m.atm, m.natm, m.bas, m.nbas, m.env);
    int64_t w2 = gdft_query_work((int64_t)int2e_sph, 4, m.atm, m.natm, m.bas, m.nbas, m.env);
    CINTOpt *opt2e = NULL;
    int2e_optimizer(&opt2e, m.atm, m.natm, m.bas, m.nbas, m.env);
    const int64_t bra_sh[2] = {0, m.nbas};

    double *S_d = calloc((size_t)nn, sizeof(double));
    double *T_d = calloc((size_t)nn, sizeof(double));
    double *V_d = calloc((size_t)nn, sizeof(double));
    double *H_d = calloc((size_t)nn, sizeof(double));
    gdft_int_mat((int64_t)int1e_ovlp_sph, 0, w1, S_d, m.ao_offs, bra_sh, bra_sh, 1, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
    gdft_int_mat((int64_t)int1e_kin_sph,  0, wkin, T_d, m.ao_offs, bra_sh, bra_sh, 1, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
    gdft_int_mat((int64_t)int1e_nuc_sph,  0, wnuc, V_d, m.ao_offs, bra_sh, bra_sh, 1, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
    for (int64_t i = 0; i < nn; i++) H_d[i] = T_d[i] + V_d[i];

    double enuc = 0.0;
    for (int a = 0; a < m.natm; a++) {
        for (int b = a + 1; b < m.natm; b++) {
            double dx = m.coords_d[3 * a + 0] - m.coords_d[3 * b + 0];
            double dy = m.coords_d[3 * a + 1] - m.coords_d[3 * b + 1];
            double dz = m.coords_d[3 * a + 2] - m.coords_d[3 * b + 2];
            enuc += (double)(m.z[a] * m.z[b]) / sqrt(dx * dx + dy * dy + dz * dz);
        }
    }

    int64_t npairs = (int64_t)m.nbas * (m.nbas + 1) / 2;
    int64_t *sh0 = malloc((size_t)npairs * sizeof(int64_t));
    int64_t *sh1 = malloc((size_t)npairs * sizeof(int64_t));
    gdft_shell_pairs(0, m.nbas, sh0, sh1);
    double *schwarz = calloc((size_t)m.nbas * m.nbas, sizeof(double));
    gdft_schwarz((int64_t)int2e_sph, 0, w2, schwarz, m.ao_offs, sh0, sh1, npairs, m.nbas, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
    free(sh0); free(sh1);

    double *X_d = calloc((size_t)nn, sizeof(double));
    double *C_d = calloc((size_t)nn, sizeof(double));
    double *eps_d = calloc((size_t)n, sizeof(double));
    double *F_d = calloc((size_t)nn, sizeof(double));
    int64_t nmo = gdft_scf_orth_d(&bl, n, S_d, 1e-7, X_d);

    float *S_f = malloc((size_t)nn * sizeof(float));
    float *X_f = malloc((size_t)(n * nmo) * sizeof(float));
    float *H_f = malloc((size_t)nn * sizeof(float));
    float *C_f = calloc((size_t)(n * nmo), sizeof(float));
    float *D_f = calloc((size_t)nn, sizeof(float));
    float *vxc_f = calloc((size_t)nn, sizeof(float));
    for (int64_t i = 0; i < nn; i++) { S_f[i] = (float)S_d[i]; H_f[i] = (float)H_d[i]; }
    for (int64_t i = 0; i < n * nmo; i++) X_f[i] = (float)X_d[i];

    int64_t *occ_idx = malloc((size_t)m.nocc * sizeof(int64_t));
    double *occ_wt_d = malloc((size_t)m.nocc * sizeof(double));
    double *fac_d = malloc((size_t)(n * m.nocc) * sizeof(double));
    float *C_occ = malloc((size_t)(n * m.nocc) * sizeof(float));
    for (int64_t i = 0; i < m.nocc; i++) { occ_idx[i] = i; occ_wt_d[i] = sqrt(2.0); }

    double *D_d = calloc((size_t)nn, sizeof(double));
    double *D_prev_d = calloc((size_t)nn, sizeof(double));
    double *dD_d = calloc((size_t)nn, sizeof(double));
    double *half_jk = calloc((size_t)(2 * nn), sizeof(double));
    double *jk_d = calloc((size_t)(2 * nn), sizeof(double));
    double *jk_prev_d = calloc((size_t)(2 * nn), sizeof(double));

    /* SAD initial guess, or the converged density of the previous geometry */
    if (warm && warm->dens && warm->size == nn)
        memcpy(D_d, warm->dens, (size_t)nn * sizeof(double));
    else
        sad_guess(&m, &bl, D_d);

    enum { DIIS_MAX = 8 };
    double *diis_f[DIIS_MAX], *diis_e[DIIS_MAX];
    for (int i = 0; i < DIIS_MAX; i++) {
        diis_f[i] = malloc((size_t)nn * sizeof(double));
        diis_e[i] = malloc((size_t)nn * sizeof(double));
    }
    double *err_d = calloc((size_t)nn, sizeof(double));
    int diis_cnt = 0;

    double e_prev = 0.0, e_tot = 0.0;
    int max_it = 60, it = 0;
    DfCtx dctx = {0};
    float *dfb = (feats & FT_DF) ? df_build(&m, &bl, schwarz, nthreads, &dctx) : NULL;
    const int64_t nfit = dctx.nfit;
    float *df_occ = NULL;
    int64_t df_no = m.nocc;
    if (dfb) {
        /* occupied factor of the guess density: D = L L^T */
        double *vec = malloc((size_t)nn * sizeof(double)), *val = malloc((size_t)n * sizeof(double));
        double *eye = calloc((size_t)nn, sizeof(double));
        for (int64_t i = 0; i < n; i++) eye[i * n + i] = 1.0;
        gdft_scf_diag_d(&bl, 1, n, n, D_d, eye, vec, val);
        df_no = 0;
        for (int64_t k = 0; k < n; k++)
            if (val[k] > 1e-8) df_no++;
        df_occ = malloc((size_t)(n * (df_no > m.nocc ? df_no : m.nocc)) * sizeof(float));
        for (int64_t k = 0, c1 = 0; k < n; k++) {
            if (!(val[k] > 1e-8)) continue;
            for (int64_t r = 0; r < n; r++) df_occ[r * df_no + c1] = (float)(vec[r * n + k] * sqrt(val[k]));
            c1++;
        }
        free(vec); free(val); free(eye);
    }
    lap_stage(ST_SETUP, &mark);
    for (it = 0; it < max_it; it++) {
        int64_t nk_need = fs.hyb_x != 0.0 ? 1 : 0;
        if (dfb) {
            if (it > 0) {
                df_no = m.nocc;
                for (int64_t r = 0; r < n; r++)
                    for (int64_t k = 0; k < df_no; k++) df_occ[r * df_no + k] = (float)(sqrt(2.0) * C_d[r * nmo + k]);
            }
            gdft_df_coul(&bl, dfb, nfit, n, 0, NULL, 0, nfit, D_d, 1, NULL, jk_d, nthreads);
            if (nk_need) gdft_df_ex_f(&bl, nfit, n, df_no, dfb, df_occ, 32, nthreads, jk_d + nn);
        } else {
            int use_inc = (it > 0 && (it % 25) != 0);
            if (use_inc) {
                for (int64_t i = 0; i < nn; i++) dD_d[i] = D_d[i] - D_prev_d[i];
            } else {
                memcpy(dD_d, D_d, (size_t)nn * sizeof(double));
            }
            double jk_tol = fs.is_dft ? 1e-8 : 1e-9;
            memset(half_jk, 0, (size_t)((nk_need ? 2 : 1) * nn) * sizeof(double));
            gdft_direct_jk((int64_t)int2e_sph, (int64_t)opt2e, w2, dD_d, 1, nk_need ? dD_d : NULL, nk_need ? dD_d : NULL, nk_need, 0, n, m.ao_offs, schwarz, m.nbas, jk_tol, m.atm, m.natm, m.bas, m.nbas, m.env, half_jk, nthreads);
            gdft_sym_halves(half_jk, nk_need ? 2 : 1, n, jk_d, nthreads);
            if (use_inc) {
                for (int64_t i = 0; i < (nk_need ? 2 * nn : nn); i++) jk_d[i] += jk_prev_d[i];
            }
            memcpy(D_prev_d, D_d, (size_t)nn * sizeof(double));
            memcpy(jk_prev_d, jk_d, (size_t)(nk_need ? 2 * nn : nn) * sizeof(double));

        }
        lap_stage(ST_JK, &mark);
        double exc_val = 0.0;
        if (fs.is_dft) {
            for (int64_t i = 0; i < nn; i++) D_f[i] = (float)D_d[i];
            for (int64_t r = 0; r < n; r++)
                for (int64_t col = 0; col < m.nocc; col++)
                    C_occ[r * m.nocc + col] = (float)(sqrt(2.0) * C_d[r * nmo + col]);
            const float *occ_ptrs[1] = {C_occ};
            int64_t nocc64[1] = {m.nocc};
            float tot[2] = {0, 0};
            memset(vxc_f, 0, (size_t)nn * sizeof(float));
            gdft_xc_vpot(&m.xc_basis, &grid.xc_grid, &fs.xc_funcs, &bl, 1, fs.level, D_f, it > 0 ? occ_ptrs : NULL, nocc64, nthreads, vxc_f, tot);
            exc_val = (double)tot[0];
        } else {
            memset(vxc_f, 0, (size_t)nn * sizeof(float));
        }

        lap_stage(ST_XC, &mark);
        double tr_h = 0.0, tr_j = 0.0, tr_k = 0.0;
        for (int64_t i = 0; i < nn; i++) {
            double jv = jk_d[i], kv = jk_d[nn + i];
            F_d[i] = H_d[i] + jv - 0.5 * fs.hyb_x * kv + (double)vxc_f[i];
            tr_h += D_d[i] * H_d[i];
            tr_j += D_d[i] * jv;
            tr_k += D_d[i] * kv;
        }
        e_tot = tr_h + 0.5 * tr_j - 0.25 * fs.hyb_x * tr_k + exc_val + enuc;

        gdft_scf_grad_d(&bl, 1, n, nmo, F_d, D_d, S_d, X_d, err_d);
        double max_err = 0.0;
        for (int64_t i = 0; i < nmo * nmo; i++) {
            double v = fabs(err_d[i]);
            if (v > max_err) max_err = v;
        }
        double e_tol = 1e-6 * (fabs(e_tot) > 100.0 ? fabs(e_tot) / 100.0 : 1.0);
        if (it >= 2 && fabs(e_tot - e_prev) < e_tol && max_err < 2e-4) { it++; break; }
        e_prev = e_tot;

        int slot = diis_cnt < DIIS_MAX ? diis_cnt++ : DIIS_MAX - 1;
        if (diis_cnt == DIIS_MAX && slot == DIIS_MAX - 1 && it >= DIIS_MAX) {
            double *tf = diis_f[0], *te = diis_e[0];
            for (int s = 0; s < DIIS_MAX - 1; s++) { diis_f[s] = diis_f[s + 1]; diis_e[s] = diis_e[s + 1]; }
            diis_f[DIIS_MAX - 1] = tf; diis_e[DIIS_MAX - 1] = te;
        }
        memcpy(diis_f[slot], F_d, (size_t)nn * sizeof(double));
        memcpy(diis_e[slot], err_d, (size_t)(nmo * nmo) * sizeof(double));
        gdft_scf_diis_d(&bl, diis_cnt, nn, nmo * nmo, (const double *const *)diis_f, (const double *const *)diis_e, F_d);

        gdft_scf_diag_d(&bl, 1, n, nmo, F_d, X_d, C_d, eps_d);
        gdft_scf_dens_d(&bl, n, nmo, m.nocc, C_d, occ_idx, occ_wt_d, fac_d, D_d);
        lap_stage(ST_LINALG, &mark);
    }
    lap_stage(ST_LINALG, &mark);
    for (int64_t i = 0; i < nn; i++) D_f[i] = (float)D_d[i];
    for (int64_t i = 0; i < n * nmo; i++) C_f[i] = (float)C_d[i];
    res->energy = e_tot;
    res->iters = it;
    res->natm = m.natm;
    if (warm) {
        if (warm->size != nn) {
            free(warm->dens);
            warm->dens = malloc((size_t)nn * sizeof(double));
            warm->size = nn;
        }
        memcpy(warm->dens, D_d, (size_t)nn * sizeof(double));
    }
    free(D_prev_d); free(dD_d); free(jk_prev_d);

    /* Analytic Force */
    if (c->work == WK_FORCE) {
        double *W_d = calloc((size_t)nn, sizeof(double));
        for (int64_t mu = 0; mu < n; mu++) {
            for (int64_t nu = 0; nu < n; nu++) {
                double s = 0.0;
                for (int64_t k = 0; k < m.nocc; k++) s += 2.0 * eps_d[k] * C_d[mu * nmo + k] * C_d[nu * nmo + k];
                W_d[mu * n + nu] = s;
            }
        }
        double *grad = calloc((size_t)(3 * m.natm), sizeof(double));

        /* Nuclear repulsion gradient */
        for (int a = 0; a < m.natm; a++) {
            for (int b = a + 1; b < m.natm; b++) {
                double dx = m.coords_d[3 * a + 0] - m.coords_d[3 * b + 0];
                double dy = m.coords_d[3 * a + 1] - m.coords_d[3 * b + 1];
                double dz = m.coords_d[3 * a + 2] - m.coords_d[3 * b + 2];
                double r2 = dx * dx + dy * dy + dz * dz;
                double r3 = r2 * sqrt(r2);
                double zza = (double)(m.z[a] * m.z[b]) / r3;
                grad[3 * a + 0] -= zza * dx; grad[3 * a + 1] -= zza * dy; grad[3 * a + 2] -= zza * dz;
                grad[3 * b + 0] += zza * dx; grad[3 * b + 1] += zza * dy; grad[3 * b + 2] += zza * dz;
            }
        }

        /* 1e Pulay + Kinetic + Nuclear attraction */
        double *ipS = calloc((size_t)(3 * nn), sizeof(double));
        double *ipT = calloc((size_t)(3 * nn), sizeof(double));
        double *ipV = calloc((size_t)(3 * nn), sizeof(double));
        int64_t wip1 = gdft_query_work((int64_t)int1e_ipovlp_sph, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
        int64_t wip2 = gdft_query_work((int64_t)int1e_ipkin_sph,  2, m.atm, m.natm, m.bas, m.nbas, m.env);
        int64_t wip3 = gdft_query_work((int64_t)int1e_ipnuc_sph,  2, m.atm, m.natm, m.bas, m.nbas, m.env);
        gdft_int_mat((int64_t)int1e_ipovlp_sph, 0, wip1, ipS, m.ao_offs, bra_sh, bra_sh, 0, 3, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
        gdft_int_mat((int64_t)int1e_ipkin_sph,  0, wip2, ipT, m.ao_offs, bra_sh, bra_sh, 0, 3, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
        gdft_int_mat((int64_t)int1e_ipnuc_sph,  0, wip3, ipV, m.ao_offs, bra_sh, bra_sh, 0, 3, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
        for (int64_t mu = 0; mu < n; mu++) {
            int64_t a = m.sh_atm[m.ao_sh[mu]];
            for (int ax = 0; ax < 3; ax++) {
                double s_pulay = 0.0, s_core = 0.0;
                for (int64_t nu = 0; nu < n; nu++) {
                    int64_t idx = (ax * n + mu) * n + nu;
                    s_pulay += ipS[idx] * W_d[mu * n + nu];
                    s_core  += (ipT[idx] + ipV[idx]) * D_d[mu * n + nu];
                }
                grad[3 * a + ax] += 2.0 * s_pulay - 2.0 * s_core;
            }
        }
        free(ipS); free(ipT); free(ipV);

        float *ngrad = calloc((size_t)(3 * m.natm), sizeof(float));
        int64_t wip_rinv = gdft_query_work((int64_t)int1e_iprinv_sph, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
       
        gdft_nuc_grad((int64_t)int1e_iprinv_sph, 0, wip_rinv, ngrad, m.ao_offs, D_f, bra_sh, n, m.env_len, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
        for (int a = 0; a < m.natm; a++)
            for (int ax = 0; ax < 3; ax++)
                grad[3 * a + ax] += (double)ngrad[3 * a + ax];
        free(ngrad);

        lap_stage(ST_GRAD1, &mark);
        if (dfb) {
            float *occ_l = malloc((size_t)(n * m.nocc) * sizeof(float));
            for (int64_t r = 0; r < n; r++)
                for (int64_t k = 0; k < m.nocc; k++) occ_l[r * m.nocc + k] = (float)(sqrt(2.0) * C_d[r * nmo + k]);
            double *two = calloc((size_t)(3 * m.natm), sizeof(double));
            if (df_grad(&m, &bl, &dctx, schwarz, D_d, occ_l, m.nocc, fs.hyb_x, nthreads, two)) fprintf(stderr, "df_grad failed\n");
            if (getenv("GDFT_GRADCHK")) {
                double *ref = calloc((size_t)(3 * m.natm), sizeof(double)), worst = 0.0;
                gdft_2e_grad((int64_t)int2e_ip1_sph, 0, gdft_query_work((int64_t)int2e_ip1_sph, 4, m.atm, m.natm, m.bas, m.nbas, m.env), D_d, fs.hyb_x, n, m.ao_offs, m.sh_atm, schwarz, m.nbas, 1e-11, m.atm, m.natm, m.bas, m.nbas, m.env, ref, nthreads);
                for (int i = 0; i < 3 * m.natm; i++) worst = fmax(worst, fabs(ref[i] - two[i]));
                fprintf(stderr, "[gradchk] %s max|df-exact|=%.2e\n", c->name, worst);
                free(ref);
            }
            for (int i = 0; i < 3 * m.natm; i++) grad[i] += two[i];
            free(two); free(occ_l);
        } else {
        /* 2e gradient via libgdft core kernel gdft_2e_grad */
        int64_t wip2e = gdft_query_work((int64_t)int2e_ip1_sph, 4, m.atm, m.natm, m.bas, m.nbas, m.env);
        CINTOpt *opt_ip1 = NULL;
        extern void int2e_ip1_optimizer(CINTOpt **opt, int *atm, int natm, int *bas, int nbas, double *env);
        int2e_ip1_optimizer(&opt_ip1, m.atm, m.natm, m.bas, m.nbas, m.env);
        gdft_2e_grad((int64_t)int2e_ip1_sph, (int64_t)opt_ip1, wip2e, D_d, fs.hyb_x, n, m.ao_offs, m.sh_atm, schwarz, m.nbas, 1e-9, m.atm, m.natm, m.bas, m.nbas, m.env, grad, nthreads);
        if (opt_ip1) CINTdel_optimizer(&opt_ip1);

        }
        lap_stage(ST_GRAD2, &mark);
        /* XC gradient */
        if (fs.is_dft) {
            for (int64_t r = 0; r < n; r++)
                for (int64_t col = 0; col < m.nocc; col++)
                    C_occ[r * m.nocc + col] = sqrtf(2.0f) * C_f[r * nmo + col];
            const float *occ_ptrs[1] = {C_occ};
            int64_t nocc64[1] = {m.nocc};
            float *xgrad = calloc((size_t)(3 * n), sizeof(float));
            gdft_xc_grad(&m.xc_basis, &grid.xc_grid, &fs.xc_funcs, &bl, 1, fs.level, D_f, occ_ptrs, nocc64, nthreads, xgrad);
            for (int64_t mu = 0; mu < n; mu++) {
                int64_t a = m.sh_atm[m.ao_sh[mu]];
                for (int ax = 0; ax < 3; ax++) grad[3 * a + ax] -= 2.0 * (double)xgrad[3 * mu + ax];
            }
            free(xgrad);
        }

        lap_stage(ST_GRADXC, &mark);
        double gmax = 0.0;
        for (int i = 0; i < 3 * m.natm; i++) {
            double ag = fabs(grad[i]);
            if (ag > gmax) gmax = ag;
        }
        res->grad_max = gmax;
        if (m.natm <= BENCH_MAX_ATOMS) memcpy(res->grad, grad, (size_t)(3 * m.natm) * sizeof(double));
        free(grad); free(W_d);
    }

    /* TD-DFT (TDA / RPA, 5 states) using gdft_dav_* + gdft_mo_comb + gdft_direct_jk */
    if (c->work == WK_TD_TDA || c->work == WK_TD_RPA) {
        int64_t nvirt = nmo - m.nocc;
        int64_t dim = m.nocc * nvirt;
        int64_t nstates = dim < 5 ? dim : 5;
        int64_t max_sub = nstates * 6;
        if (max_sub > dim) max_sub = dim;
        int is_rpa = (c->work == WK_TD_RPA);

        float *gaps = malloc((size_t)dim * sizeof(float));
        for (int64_t i = 0; i < m.nocc; i++)
            for (int64_t a = 0; a < nvirt; a++)
                gaps[i * nvirt + a] = (float)(eps_d[m.nocc + a] - eps_d[i]);

        /* Build initial guess from smallest orbital energy gaps */
        float *basis = calloc((size_t)((max_sub + 2 * nstates) * dim), sizeof(float));
        float *img_p = calloc((size_t)((max_sub + 2 * nstates) * dim), sizeof(float));
        float *img_m = calloc((size_t)((max_sub + 2 * nstates) * dim), sizeof(float));
        int64_t *used = calloc((size_t)dim, sizeof(int64_t));
        for (int64_t s = 0; s < nstates; s++) {
            int64_t best = -1;
            float best_g = 1e30f;
            for (int64_t k = 0; k < dim; k++) {
                if (!used[k] && gaps[k] < best_g) { best_g = gaps[k]; best = k; }
            }
            if (best >= 0) { used[best] = 1; basis[s * dim + best] = 1.0f; }
        }
        free(used);

        float *C_virt = malloc((size_t)(n * nvirt) * sizeof(float));
        for (int64_t r = 0; r < n; r++) {
            for (int64_t col = 0; col < m.nocc; col++) C_occ[r * m.nocc + col] = C_f[r * nmo + col];
            for (int64_t col = 0; col < nvirt; col++) C_virt[r * nvirt + col] = C_f[r * nmo + m.nocc + col];
        }


        int64_t max_batch = 2 * nstates;
        float *df_right = dfb ? malloc((size_t)(max_batch * n * m.nocc) * sizeof(float)) : NULL;
        double *tr_d = calloc((size_t)(max_batch * nn), sizeof(double));
        double *tr_dt = calloc((size_t)(max_batch * nn), sizeof(double));
        double *tr_sym = calloc((size_t)(max_batch * nn), sizeof(double));
        double *tr_half = calloc((size_t)(3 * max_batch * nn), sizeof(double));
        double *tr_jk = calloc((size_t)(3 * max_batch * nn), sizeof(double));
        float *ao_tmp = malloc((size_t)nn * sizeof(float));
        float *tr_f = calloc((size_t)nn, sizeof(float));
        float *tmp_nv = calloc((size_t)(n * nvirt), sizeof(float));
        float *tmp_on = calloc((size_t)(m.nocc * n), sizeof(float));
        float *mo_coul = calloc((size_t)dim, sizeof(float));
        float *mo_dir = calloc((size_t)dim, sizeof(float));
        float *mo_tr = calloc((size_t)dim, sizeof(float));
        float *mo_xc = calloc((size_t)dim, sizeof(float));
        float *energies = calloc((size_t)nstates, sizeof(float));
        float *coeff_s = calloc((size_t)(max_sub * nstates), sizeof(float));
        float *coeff_m = calloc((size_t)(max_sub * nstates), sizeof(float));
        float *vecs_s = calloc((size_t)(nstates * dim), sizeof(float));
        float *vecs_m = calloc((size_t)(nstates * dim), sizeof(float));
        float *res0 = calloc((size_t)(nstates * dim), sizeof(float));
        float *res1 = calloc((size_t)(nstates * dim), sizeof(float));
        float *corr = calloc((size_t)(2 * nstates * dim), sizeof(float));
        int8_t *pending = malloc((size_t)nstates);

        int64_t cur_sub = nstates, done_eval = 0;
        for (int dav_it = 0; dav_it < 25; dav_it++) {
            int64_t nv = cur_sub - done_eval;
            if (nv > 0) {
                for (int64_t b = 0; b < nv; b++) {
                    const float *vec = basis + (done_eval + b) * dim;
                    bl.sgemm(101, 111, 112, m.nocc, n, nvirt, 1.0f, vec, nvirt, C_virt, nvirt, 0.0f, tmp_on, n);
                    bl.sgemm(101, 111, 111, n, n, m.nocc, 1.0f, C_occ, m.nocc, tmp_on, n, 0.0f, tr_f, n);
                    double *td = tr_d + b * nn, *tdt = tr_dt + b * nn, *ts = tr_sym + b * nn;
                    for (int64_t mu = 0; mu < n; mu++)
                        for (int64_t nu = 0; nu < n; nu++) {
                            double val = (double)tr_f[mu * n + nu];
                            td[mu * n + nu] = val;
                            tdt[nu * n + mu] = val;
                        }
                    for (int64_t ii = 0; ii < nn; ii++) ts[ii] = 0.5 * (td[ii] + tdt[ii]);
                }
                int64_t td_nk = fs.hyb_x != 0.0 ? nv : 0;
                if (dfb) {
                    gdft_df_coul(&bl, dfb, nfit, n, 0, NULL, 0, nfit, tr_sym, nv, NULL, tr_jk, nthreads);
                    memset(tr_jk + nv * nn, 0, (size_t)(2 * nv * nn) * sizeof(double));
                    if (td_nk) {
                        /* T_b = C_occ (X_b C_virt^T), so the right factor is (n, nocc) */
                        for (int64_t b = 0; b < nv; b++)
                            bl.sgemm(101, 111, 112, n, m.nocc, nvirt, 1.0f, C_virt, nvirt, basis + (done_eval + b) * dim, nvirt, 0.0f, df_right + b * n * m.nocc, m.nocc);
                        gdft_df_tk(&bl, dfb, nfit, n, C_occ, m.nocc, df_right, nv, 32, tr_jk + nv * nn, nthreads);
                    }
                } else {
                    double td_tol = fs.is_dft ? 1e-8 : 1e-9;
                    memset(tr_half, 0, (size_t)((nv + 2 * td_nk) * nn) * sizeof(double));
                    gdft_direct_jk((int64_t)int2e_sph, (int64_t)opt2e, w2, tr_sym, nv, td_nk ? tr_d : NULL, td_nk ? tr_dt : NULL, td_nk, 1, n, m.ao_offs, schwarz, m.nbas, td_tol, m.atm, m.natm, m.bas, m.nbas, m.env, tr_half, nthreads);
                    gdft_sym_halves(tr_half, nv, n, tr_jk, nthreads);
                    if (td_nk) gdft_trans_comb(tr_half + nv * nn, nv, n, tr_jk + nv * nn, nthreads);
                    else memset(tr_jk + nv * nn, 0, (size_t)(2 * nv * nn) * sizeof(double));
                }
                for (int64_t b = 0; b < nv; b++) {
                    int64_t v = done_eval + b;
                    const float *vec = basis + v * dim;
                    /* J(T_b) at tr_jk + b * nn */
                    for (int64_t ii = 0; ii < nn; ii++) tr_f[ii] = (float)tr_jk[b * nn + ii];
                    bl.sgemm(101, 111, 111, n, nvirt, n, 1.0f, tr_f, n, C_virt, nvirt, 0.0f, tmp_nv, nvirt);
                    bl.sgemm(101, 112, 111, m.nocc, nvirt, n, 1.0f, C_occ, m.nocc, tmp_nv, nvirt, 0.0f, mo_coul, nvirt);
                    /* K(T_b) at tr_jk + (nv + b) * nn; K(T_b^T) = K(T_b)^T */
                    for (int64_t ii = 0; ii < nn; ii++) tr_f[ii] = (float)tr_jk[(nv + b) * nn + ii];
                    bl.sgemm(101, 111, 111, n, nvirt, n, 1.0f, tr_f, n, C_virt, nvirt, 0.0f, tmp_nv, nvirt);
                    bl.sgemm(101, 112, 111, m.nocc, nvirt, n, 1.0f, C_occ, m.nocc, tmp_nv, nvirt, 0.0f, mo_dir, nvirt);
                    float cx = (float)fs.hyb_x;
                    if (!is_rpa) {
                        gdft_mo_comb(1, dim, nthreads, gaps, vec, 2.0f, mo_coul, -cx, mo_dir, 0.0f, NULL, 0.0f, NULL, img_p + v * dim);
                    } else {
                        bl.sgemm(101, 112, 111, n, nvirt, n, 1.0f, tr_f, n, C_virt, nvirt, 0.0f, tmp_nv, nvirt);
                        bl.sgemm(101, 112, 111, m.nocc, nvirt, n, 1.0f, C_occ, m.nocc, tmp_nv, nvirt, 0.0f, mo_tr, nvirt);
                        gdft_mo_comb(1, dim, nthreads, gaps, vec, 4.0f, mo_coul, -cx, mo_dir, -cx, mo_tr, 0.0f, NULL, img_p + v * dim);
                        gdft_mo_comb(1, dim, nthreads, gaps, vec, 0.0f, mo_coul, -cx, mo_dir, +cx, mo_tr, 0.0f, NULL, img_m + v * dim);
                    }
                }
            }
            done_eval = cur_sub;

            if (!is_rpa) {
                gdft_dav_tda(&bl, cur_sub, dim, nstates, nthreads, basis, img_p, energies, coeff_s, vecs_s, res0);
            } else {
                gdft_dav_rpa(&bl, cur_sub, dim, nstates, nthreads, basis, img_p, img_m, energies, coeff_s, coeff_m, vecs_s, vecs_m, res0, res1);
            }
            int all_conv = 1;
            for (int64_t s = 0; s < nstates; s++) {
                float rn = gdft_scf_max_f(dim, res0 + s * dim);
                pending[s] = rn > 1e-4f ? 1 : 0;
                if (pending[s]) all_conv = 0;
            }
            if (all_conv || cur_sub >= max_sub) break;
            int64_t corr_cnt = 0;
            gdft_dav_corr(nstates, dim, is_rpa, nthreads, 0.1f, energies, pending, gaps, res0, is_rpa ? res1 : NULL, corr, &corr_cnt);
            if (corr_cnt == 0) break;
            int64_t add_cnt = 0;
            gdft_dav_orth(&bl, corr_cnt, cur_sub, dim, nthreads, 1e-5f, corr, basis, basis + cur_sub * dim, &add_cnt);
            if (add_cnt == 0) break;
            if (cur_sub + add_cnt > max_sub) add_cnt = max_sub - cur_sub;
            cur_sub += add_cnt;
        }
        res->n_ex = (int)nstates;
        for (int s = 0; s < res->n_ex; s++) res->ex_ev[s] = (double)energies[s] * 27.211386245988;

        free(gaps); free(basis); free(img_p); free(img_m); free(C_virt);
        free(tr_d); free(tr_dt); free(tr_sym); free(tr_half); free(tr_jk); free(tr_f); free(tmp_nv); free(tmp_on); free(ao_tmp);
        free(mo_coul); free(mo_dir); free(mo_tr); free(mo_xc); free(df_right);
        free(energies); free(coeff_s); free(coeff_m); free(vecs_s); free(vecs_m);
        free(res0); free(res1); free(corr); free(pending);
    }

    if (c->work == WK_TD_TDA || c->work == WK_TD_RPA) lap_stage(ST_TD, &mark);
    for (int i = 0; i < DIIS_MAX; i++) { free(diis_f[i]); free(diis_e[i]); }
    free(err_d);
    free(S_d); free(T_d); free(V_d); free(H_d); free(schwarz);
    free(X_d); free(C_d); free(eps_d); free(F_d);
    free(S_f); free(X_f); free(H_f); free(C_f); free(D_f); free(vxc_f);
    free(occ_idx); free(occ_wt_d); free(fac_d); free(C_occ);
    free(D_d); free(half_jk); free(jk_d);
    free(df_occ); df_free(&dctx);
    if (fs.is_dft) free_grid(&grid);
    free_func(&fs);
    if (opt2e) CINTdel_optimizer(&opt2e);
    free_mol(&m);
    res->elapsed_ms = (now_sec() - t0) * 1e3;
    return 0;
}

#define BOHR_PER_ANG 1.8897261246257702

/* Projector onto internal motions, P = I - R^T R over the orthonormal rigid-body modes R. */
static void rigid_proj(const Blas *bl, int natm, const float *xyz, float *proj) {
    int dof = 3 * natm;
    float mass[BENCH_MAX_ATOMS], modes[6 * 3 * BENCH_MAX_ATOMS];
    for (int a = 0; a < natm; a++) mass[a] = 1.0f;
    int64_t rank = 0;
    gdft_rigid_modes(bl, natm, mass, xyz, 1e-4f, modes, &rank);
    memset(proj, 0, (size_t)(dof * dof) * sizeof(float));
    bl->sgemm(101, 112, 111, dof, dof, rank, -1.0f, modes, dof, modes, dof, 0.0f, proj, dof);
    for (int i = 0; i < dof; i++) proj[i * dof + i] += 1.0f;
}

/* BFGS minimisation on analytic gradients, stopping at Gaussian's default force and displacement thresholds. */
static int run_opt(const BenchCase *c, int nthreads, CaseResult *res) {
    double t0 = now_sec();
    char fbuf[8192], sym[BENCH_MAX_ATOMS][4];
    const char *p = c->xyz_inline ? c->xyz_inline : mol_xyz_text(c->mol_name, fbuf, sizeof(fbuf));
    int natm = 0, z[BENCH_MAX_ATOMS];
    if (!p || sscanf(p, "%d", &natm) != 1 || natm <= 0 || natm > BENCH_MAX_ATOMS) return -1;
    p = strchr(strchr(p, '\n') + 1, '\n') + 1;
    double xyz[3 * BENCH_MAX_ATOMS];
    for (int a = 0; a < natm; a++) {
        int used = 0;
        if (sscanf(p, "%3s %lf %lf %lf%n", sym[a], &xyz[3 * a], &xyz[3 * a + 1], &xyz[3 * a + 2], &used) != 4) return -1;
        p += used;
        z[a] = elem_z(sym[a]);
        for (int x = 0; x < 3; x++) xyz[3 * a + x] *= BOHR_PER_ANG;
    }
    int dof = 3 * natm;
    Blas bl = test_blas();
    float pos[3 * BENCH_MAX_ATOMS], prev_pos[3 * BENCH_MAX_ATOMS], grad[3 * BENCH_MAX_ATOMS];
    float prev_grad[3 * BENCH_MAX_ATOMS], step[3 * BENCH_MAX_ATOMS];
    float *inv = malloc((size_t)(dof * dof) * sizeof(float));
    float *proj = malloc((size_t)(dof * dof) * sizeof(float));
    for (int i = 0; i < dof; i++) pos[i] = (float)xyz[i];
    float rad[BENCH_MAX_ATOMS];
    for (int a = 0; a < natm; a++)
        rad[a] = (float)(BOHR_PER_ANG * (z[a] == 1 ? 0.31 : z[a] == 6 ? 0.76 : z[a] == 7 ? 0.71 : 0.66));
    gdft_geom_hinv(natm, pos, rad, 1.3f, 0.45f, 0.15f, 0.03f, 1e-6f, inv);
    WarmStart warm = {NULL, 0};
    float trust = 0.3f;
    double e_last = 0.0;
    int total_scf = 0, converged = 0, nstep = 0, status = 0;
    for (nstep = 1; nstep <= 100; nstep++) {
        char geom[8192];
        int len = snprintf(geom, sizeof(geom), "%d\nstep\n", natm);
        for (int a = 0; a < natm; a++)
            len += snprintf(geom + len, sizeof(geom) - (size_t)len, "%s %.12f %.12f %.12f\n", sym[a],
                            xyz[3 * a] / BOHR_PER_ANG, xyz[3 * a + 1] / BOHR_PER_ANG, xyz[3 * a + 2] / BOHR_PER_ANG);
        BenchCase point = *c;
        point.xyz_inline = geom;
        point.work = WK_FORCE;
        if (run_case(&point, nthreads, res, &warm) != 0) { status = -1; break; }
        total_scf += res->iters;
        for (int i = 0; i < dof; i++) pos[i] = (float)xyz[i];
        rigid_proj(&bl, natm, pos, proj);
        double fmax = 0.0, frms = 0.0, dmax = 0.0, drms = 0.0;
        for (int i = 0; i < dof; i++) {
            double g = 0.0;
            for (int j = 0; j < dof; j++) g += proj[i * dof + j] * res->grad[j];
            grad[i] = (float)g;
            fmax = fabs(g) > fmax ? fabs(g) : fmax;
            frms += g * g / dof;
        }
        if (nstep > 1) trust = res->energy > e_last + 5e-5 ? 0.5f * trust : fminf(0.3f, 1.5f * trust);
        e_last = res->energy;
        gdft_geom_pbfgs(&bl, dof, inv, proj, pos, grad, prev_pos, prev_grad, nstep > 1, trust, step);
        for (int i = 0; i < dof; i++) {
            dmax = fabs(step[i]) > dmax ? fabs(step[i]) : dmax;
            drms += (double)step[i] * step[i] / dof;
        }
        if (getenv("GDFT_OPT_TRACE"))
            fprintf(stderr, "[opt] %s step %d E=%.8f fmax=%.2e dmax=%.2e scf=%d\n", c->name, nstep, res->energy, fmax,
                    dmax, res->iters);
        if (fmax < 4.5e-4 && sqrt(frms) < 3.0e-4 && dmax < 1.8e-3 && sqrt(drms) < 1.2e-3) { converged = 1; break; }
        memcpy(prev_pos, pos, (size_t)dof * sizeof(float));
        memcpy(prev_grad, grad, (size_t)dof * sizeof(float));
        for (int i = 0; i < dof; i++) xyz[i] += step[i];
    }
    for (int i = 0; i < dof; i++) res->coords_ang[i] = (double)pos[i] / BOHR_PER_ANG;
    res->steps = nstep > 100 ? 100 : nstep;
    res->converged = converged;
    res->iters = total_scf;
    res->elapsed_ms = (now_sec() - t0) * 1e3;
    free(inv); free(proj); free(warm.dens);
    return status;
}

static int run_job(const BenchCase *c, int nthreads, CaseResult *res) {
    memset(stage_ms, 0, sizeof(stage_ms));
    int status = c->work == WK_OPT ? run_opt(c, nthreads, res) : run_case(c, nthreads, res, NULL);
    if (getenv("GDFT_PROFILE")) {
        fprintf(stderr, "[prof] %s total=%.1f", c->name, res->elapsed_ms);
        for (int s = 0; s < ST_COUNT; s++) fprintf(stderr, " %s=%.1f", STAGE_NAMES[s], stage_ms[s]);
        fprintf(stderr, "\n");
    }
    return status;
}

/* Steps, convergence and final structure of a Gaussian optimization. */
typedef struct {
    int natm, steps, converged;
    double coords_ang[3 * BENCH_MAX_ATOMS];
} G16Opt;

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

static void print_opt(const CaseResult *r, const G16Opt *g) {
    printf(" steps=%d conv=%d", r->steps, r->converged);
    if (g->natm == r->natm)
        printf(" g16_steps=%d g16_conv=%d max_dr=%.4fA", g->steps, g->converged,
               dist_gap(r->natm, r->coords_ang, g->coords_ang));
}

static const char *g16_method(FuncId f) {
    switch (f) {
        case FUNC_HF: return "HF";
        case FUNC_SVWN: return "SVWN5";
        case FUNC_PBE: return "PBEPBE";
        case FUNC_B3LYP: return "B3LYP";
        case FUNC_PBE0: return "PBE1PBE";
    }
    return "B3LYP";
}

static const char *g16_basis(const char *b) {
    if (strcmp(b, "def2svp") == 0) return "def2SVP";
    if (strcmp(b, "631gss") == 0) return "6-31G**";
    return "STO-3G";
}

static int run_g16_case(const BenchCase *c, int nthreads, double *g16_e, double *g16_ms, G16Opt *opt) {
    *g16_e = 0.0; *g16_ms = 0.0;
    if (access("/opt/g16/g16", X_OK) != 0) return -1;
    char fbuf[8192];
    const char *txt = c->xyz_inline ? c->xyz_inline : mol_xyz_text(c->mol_name, fbuf, sizeof(fbuf));
    if (!txt) return -1;
    const char *p = strchr(txt, '\n'); if (!p) return -1; p++;
    p = strchr(p, '\n'); if (!p) return -1; p++;

    char gjf[256], logf[256];
    snprintf(gjf, sizeof(gjf), "/tmp/gdft_g16_%s.gjf", c->name);
    snprintf(logf, sizeof(logf), "/tmp/gdft_g16_%s.log", c->name);
    FILE *fp = fopen(gjf, "w");
    if (!fp) return -1;
    const char *wk = "";
    if (c->work == WK_FORCE) wk = "Force";
    else if (c->work == WK_OPT) wk = "Opt";
    else if (c->work == WK_TD_TDA) wk = "TD=(NStates=5) TDA";
    else if (c->work == WK_TD_RPA) wk = "TD=(NStates=5)";
    const char *route = getenv("GDFT_G16_ROUTE") ? getenv("GDFT_G16_ROUTE") : "Int=(FineGrid,Acc2E=12)";
    const char *program = getenv("GDFT_G16_CMD") ? getenv("GDFT_G16_CMD") : "/opt/g16/g16";
    fprintf(fp, "%%nprocshared=%d\n%%mem=4GB\n#p %s/%s 5D 7F %s %s\n\n%s\n\n%d %d\n%s\n",
            nthreads, g16_method(c->func), g16_basis(c->basis), wk, route, c->name, c->charge, c->mult, p);
    fclose(fp);

    double t0 = now_sec();
    pid_t pid = fork();
    if (pid == 0) {
        char cmd[1024];
        snprintf(cmd, sizeof(cmd),
                 "env -i PATH=/usr/bin:/bin HOME=\"$HOME\" g16root=/opt "
                 "/bin/bash -c 'export GAUSS_SCRDIR=/tmp/gdft_g16_scr_$$; mkdir -p \"$GAUSS_SCRDIR\"; "
                 "source /opt/g16/bsd/g16.profile && %s %s %s; rm -rf \"$GAUSS_SCRDIR\"'",
                 program, gjf, logf);
        execl("/bin/sh", "sh", "-c", cmd, (char *)NULL);
        _exit(127);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    *g16_ms = (now_sec() - t0) * 1e3;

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
            int natm = 0, center, number, type;
            double x, y, w;
            while (natm < BENCH_MAX_ATOMS && fgets(line, sizeof(line), lp) &&
                   sscanf(line, "%d %d %d %lf %lf %lf", &center, &number, &type, &x, &y, &w) == 6) {
                opt->coords_ang[3 * natm] = x;
                opt->coords_ang[3 * natm + 1] = y;
                opt->coords_ang[3 * natm + 2] = w;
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
    const char *only_case = NULL;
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
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) nthreads = atoi(argv[++i]);
    }
    if (use_g16 && access("/opt/g16/g16", X_OK) != 0) {
        fprintf(stderr, "[g16] /opt/g16/g16 not found; falling back to embedded reference energies.\n");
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

    printf("%-22s | %14s | %14s | %9s | %8s | %8s | %7s | extra\n",
           "case", "gdft_E", use_g16 ? "g16_E" : "ref_E", "|dE|", "gdft_ms", "g16_ms", "speedup");
    printf("-----------------------+----------------+----------------+-----------+----------+----------+---------+------\n");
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
            const BenchCase *c = &CASES[sel[k]];
            CaseResult r;
            if (run_job(c, nthreads, &r) != 0) {
                printf("%-22s | FAILED\n", c->name);
                continue;
            }
            double ref_e = c->ref_energy, g_ms = 0.0;
            G16Opt go = {0};
            if (use_g16) {
                double ge = 0.0;
                if (run_g16_case(c, nthreads, &ge, &g_ms, &go) == 0) ref_e = ge;
            }
            printf("%-22s | %14.8f | %14.8f | %9.2e | %8.2f | %8.2f | %6.2fx | it=%d", c->name, r.energy, ref_e,
                   fabs(r.energy - ref_e), r.elapsed_ms, g_ms, g_ms > 0.0 ? g_ms / r.elapsed_ms : 0.0, r.iters);
            if (c->work == WK_FORCE) printf(" gmax=%.5f", r.grad_max);
            if (c->work == WK_OPT) print_opt(&r, &go);
            if (c->work == WK_TD_TDA || c->work == WK_TD_RPA) printf(" ex1=%.3feV", r.ex_ev[0]);
            printf("\n");
            fflush(stdout);
        }
        sub = (sub - swept) & swept;
    } while (sub);
    return 0;
}
