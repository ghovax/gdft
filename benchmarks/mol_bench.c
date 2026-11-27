#include "gdft.h"
#include "test_blas.h"
#include "basis_data.h"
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

typedef enum { WK_SP = 0, WK_FORCE, WK_TD_TDA, WK_TD_RPA } Workload;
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
    {"indigo_sp_b3lyp",      "indigo",     NULL, 0, 1, "def2svp", FUNC_B3LYP, WK_SP,     0, -875.664916992,0.0, 0.0},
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

static void build_grid(const MolSystem *m, int nthreads, MolGrid *g) {
    memset(g, 0, sizeof(*g));
    int64_t max_pts = 0;
    for (int a = 0; a < m->natm; a++) max_pts += (m->z[a] == 1 ? 50 : 75) * LEB_N;

    float *raw_pts = malloc((size_t)(3 * max_pts) * sizeof(float));
    float *raw_wts = malloc((size_t)max_pts * sizeof(float));
    int64_t *raw_own = malloc((size_t)max_pts * sizeof(int64_t));
    int64_t np_raw = 0;
    const double ln2 = log(2.0);
    for (int a = 0; a < m->natm; a++) {
        int nrad = (m->z[a] == 1) ? 50 : 75;
        double step = M_PI / (double)(nrad + 1);
        for (int ir = 1; ir <= nrad; ir++) {
            double ang = step * (double)ir;
            double node = cos(ang);
            double logt = log((1.0 - node) / 2.0);
            double r = -pow(1.0 + node, 0.6) * logt / ln2;
            double dr = step * sin(ang) * pow(1.0 + node, 0.6) / ln2 *
                        (-0.6 / (1.0 + node) * logt + 1.0 / (1.0 - node));
            double wr = r * r * dr;
            for (int il = 0; il < LEB_N; il++) {
                float x = m->coords_f[3 * a + 0] + (float)r * LEB_PTS[il][0];
                float y = m->coords_f[3 * a + 1] + (float)r * LEB_PTS[il][1];
                float z = m->coords_f[3 * a + 2] + (float)r * LEB_PTS[il][2];
                raw_pts[3 * np_raw + 0] = x;
                raw_pts[3 * np_raw + 1] = y;
                raw_pts[3 * np_raw + 2] = z;
                raw_wts[np_raw] = (float)(wr * (double)LEB_PTS[il][3]);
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
    g->xc_grid = (XcGrid){g->nblocks, g->blks, g->points, g->wts, g->act, tmp_fns, g->starts, g->offs, NULL, 1};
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
        cache_elems += 4 * g->act[b] * np_b;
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
        fs->level = 0; fs->hyb_x = 0.0; fs->cnt = 2;
        xc_func_init(&fs->funcs[0], 1, XC_UNPOLARIZED); /* XC_LDA_X */
        xc_func_init(&fs->funcs[1], 7, XC_UNPOLARIZED); /* XC_LDA_C_VWN */
        fs->kinds[0] = fs->kinds[1] = 1; /* XC_LDA */
        fs->fns[0] = fs->fns[1] = (void *)xc_lda_exc_vxc;
    } else if (fid == FUNC_PBE) {
        fs->level = 1; fs->hyb_x = 0.0; fs->cnt = 2;
        xc_func_init(&fs->funcs[0], 101, XC_UNPOLARIZED); /* XC_GGA_X_PBE */
        xc_func_init(&fs->funcs[1], 130, XC_UNPOLARIZED); /* XC_GGA_C_PBE */
        fs->kinds[0] = fs->kinds[1] = 2; /* XC_GGA */
        fs->fns[0] = fs->fns[1] = (void *)xc_gga_exc_vxc;
    } else if (fid == FUNC_B3LYP) {
        fs->level = 1; fs->cnt = 1;
        xc_func_init(&fs->funcs[0], 402, XC_UNPOLARIZED); /* XC_HYB_GGA_XC_B3LYP */
        fs->hyb_x = xc_hyb_exx_coef(&fs->funcs[0]);
        fs->kinds[0] = 2;
        fs->fns[0] = (void *)xc_gga_exc_vxc;
    } else { /* FUNC_PBE0 */
        fs->level = 1; fs->cnt = 1;
        xc_func_init(&fs->funcs[0], 406, XC_UNPOLARIZED); /* XC_HYB_GGA_XC_PBEH */
        fs->hyb_x = xc_hyb_exx_coef(&fs->funcs[0]);
        fs->kinds[0] = 2;
        fs->fns[0] = (void *)xc_gga_exc_vxc;
    }
    for (int i = 0; i < fs->cnt; i++) { fs->wts[i] = 1.0f; fs->handles[i] = &fs->funcs[i]; }
    fs->xc_funcs = (XcFuncs){fs->cnt, fs->kinds, fs->wts, fs->handles, fs->fns};
}

static void free_func(FuncSetup *fs) {
    for (int i = 0; i < fs->cnt; i++) xc_func_end(&fs->funcs[i]);
}

typedef struct {
    double energy;
    double grad_max;
    double ex_ev[5];
    int n_ex;
    double elapsed_ms;
    int iters;
} CaseResult;

/* Superposition of Atomic Densities (SAD) initial guess via 1-atom RHF per unique element. */
static void sad_guess(const MolSystem *m, const Blas *bl, float *D_f) {
    int64_t n = m->nao;
    memset(D_f, 0, (size_t)(n * n) * sizeof(float));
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
                    D_f[(ao0 + u) * n + (ao0 + v)] = (float)atom_d[z][u * na + v];
        }
    }
    for (int z = 0; z < 128; z++) free(atom_d[z]);
}

static int run_case(const BenchCase *c, int nthreads, CaseResult *res) {
    memset(res, 0, sizeof(*res));
    double t0 = now_sec();
    Blas bl = test_blas();
    MolSystem m;
    if (build_mol(c, &m) != 0) return -1;

    FuncSetup fs;
    init_func(c->func, &fs);

    MolGrid grid;
    if (fs.is_dft) build_grid(&m, nthreads, &grid);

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
    float *F_f = calloc((size_t)nn, sizeof(float));
    float *vxc_f = calloc((size_t)nn, sizeof(float));
    for (int64_t i = 0; i < nn; i++) { S_f[i] = (float)S_d[i]; H_f[i] = (float)H_d[i]; }
    for (int64_t i = 0; i < n * nmo; i++) X_f[i] = (float)X_d[i];

    int64_t *occ_idx = malloc((size_t)m.nocc * sizeof(int64_t));
    float *occ_wt = malloc((size_t)m.nocc * sizeof(float));
    float *fac_f = malloc((size_t)(n * m.nocc) * sizeof(float));
    float *C_occ = malloc((size_t)(n * m.nocc) * sizeof(float));
    for (int64_t i = 0; i < m.nocc; i++) { occ_idx[i] = i; occ_wt[i] = sqrtf(2.0f); }

    /* SAD initial guess */
    sad_guess(&m, &bl, D_f);

    double *D_d = calloc((size_t)nn, sizeof(double));
    double *D_prev_d = calloc((size_t)nn, sizeof(double));
    double *dD_d = calloc((size_t)nn, sizeof(double));
    double *half_jk = calloc((size_t)(2 * nn), sizeof(double));
    double *jk_d = calloc((size_t)(2 * nn), sizeof(double));
    double *jk_prev_d = calloc((size_t)(2 * nn), sizeof(double));

    enum { DIIS_MAX = 8 };
    float *diis_f[DIIS_MAX], *diis_e[DIIS_MAX];
    for (int i = 0; i < DIIS_MAX; i++) {
        diis_f[i] = malloc((size_t)nn * sizeof(float));
        diis_e[i] = malloc((size_t)nn * sizeof(float));
    }
    float *err_f = calloc((size_t)nn, sizeof(float));
    int diis_cnt = 0;

    double e_prev = 0.0, e_tot = 0.0;
    int max_it = 60, it = 0;
    for (it = 0; it < max_it; it++) {
        for (int64_t i = 0; i < nn; i++) D_d[i] = (double)D_f[i];
        int use_inc = (it > 0 && (it % 25) != 0);
        if (use_inc) {
            for (int64_t i = 0; i < nn; i++) dD_d[i] = D_d[i] - D_prev_d[i];
        } else {
            memcpy(dD_d, D_d, (size_t)nn * sizeof(double));
        }
        int64_t nk_need = fs.hyb_x != 0.0 ? 1 : 0;
        memset(half_jk, 0, (size_t)((nk_need ? 2 : 1) * nn) * sizeof(double));
        gdft_direct_jk((int64_t)int2e_sph, (int64_t)opt2e, w2, dD_d, 1, nk_need ? dD_d : NULL, nk_need ? dD_d : NULL, nk_need, 0, n, m.ao_offs, schwarz, m.nbas, 1e-9, m.atm, m.natm, m.bas, m.nbas, m.env, half_jk, nthreads);
        gdft_sym_halves(half_jk, nk_need ? 2 : 1, n, jk_d, nthreads);
        if (use_inc) {
            for (int64_t i = 0; i < (nk_need ? 2 * nn : nn); i++) jk_d[i] += jk_prev_d[i];
        }
        memcpy(D_prev_d, D_d, (size_t)nn * sizeof(double));
        memcpy(jk_prev_d, jk_d, (size_t)(nk_need ? 2 * nn : nn) * sizeof(double));

        double exc_val = 0.0;
        if (fs.is_dft) {
            for (int64_t r = 0; r < n; r++)
                for (int64_t col = 0; col < m.nocc; col++)
                    C_occ[r * m.nocc + col] = sqrtf(2.0f) * C_f[r * nmo + col];
            const float *occ_ptrs[1] = {C_occ};
            int64_t nocc64[1] = {m.nocc};
            float tot[2] = {0, 0};
            memset(vxc_f, 0, (size_t)nn * sizeof(float));
            gdft_xc_vpot(&m.xc_basis, &grid.xc_grid, &fs.xc_funcs, &bl, 1, fs.level, D_f, it > 0 ? occ_ptrs : NULL, nocc64, nthreads, vxc_f, tot);
            exc_val = (double)tot[0];
        } else {
            memset(vxc_f, 0, (size_t)nn * sizeof(float));
        }

        double tr_h = 0.0, tr_j = 0.0, tr_k = 0.0;
        for (int64_t i = 0; i < nn; i++) {
            double jv = jk_d[i], kv = jk_d[nn + i];
            F_f[i] = H_f[i] + (float)(jv - 0.5 * fs.hyb_x * kv) + vxc_f[i];
            tr_h += D_d[i] * H_d[i];
            tr_j += D_d[i] * jv;
            tr_k += D_d[i] * kv;
        }
        e_tot = tr_h + 0.5 * tr_j - 0.25 * fs.hyb_x * tr_k + exc_val + enuc;

        gdft_scf_grad_f(&bl, 1, n, nmo, F_f, D_f, S_f, X_f, err_f);
        float max_err = gdft_scf_max_f(nn, err_f);
        double e_tol = 1e-5 * (fabs(e_tot) > 250.0 ? fabs(e_tot) / 250.0 : 1.0);
        if (it >= 2 && fabs(e_tot - e_prev) < e_tol && max_err < 4e-4f) { it++; break; }
        e_prev = e_tot;

        int slot = diis_cnt < DIIS_MAX ? diis_cnt++ : DIIS_MAX - 1;
        if (diis_cnt == DIIS_MAX && slot == DIIS_MAX - 1 && it >= DIIS_MAX) {
            float *tf = diis_f[0], *te = diis_e[0];
            for (int s = 0; s < DIIS_MAX - 1; s++) { diis_f[s] = diis_f[s + 1]; diis_e[s] = diis_e[s + 1]; }
            diis_f[DIIS_MAX - 1] = tf; diis_e[DIIS_MAX - 1] = te;
        }
        memcpy(diis_f[slot], F_f, (size_t)nn * sizeof(float));
        memcpy(diis_e[slot], err_f, (size_t)nn * sizeof(float));
        gdft_scf_diis_f(&bl, diis_cnt, nn, nn, (const float *const *)diis_f, (const float *const *)diis_e, F_f);

        for (int64_t i = 0; i < nn; i++) F_d[i] = (double)F_f[i];
        gdft_scf_diag_d(&bl, 1, n, nmo, F_d, X_d, C_d, eps_d);
        for (int64_t i = 0; i < n * nmo; i++) C_f[i] = (float)C_d[i];
        gdft_scf_dens_f(&bl, n, nmo, m.nocc, C_f, occ_idx, occ_wt, fac_f, D_f);
    }
    res->energy = e_tot;
    res->iters = it;
    free(D_prev_d); free(dD_d); free(jk_prev_d);

    /* Analytic Force */
    if (c->work == WK_FORCE) {
        for (int64_t i = 0; i < nn; i++) D_d[i] = (double)D_f[i];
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

        /* 2e gradient via int2e_ip1_sph (OpenMP + optimizer + density screening) */
        int64_t wip2e = gdft_query_work((int64_t)int2e_ip1_sph, 4, m.atm, m.natm, m.bas, m.nbas, m.env);
        CINTOpt *opt_ip1 = NULL;
        extern void int2e_ip1_optimizer(CINTOpt **opt, int *atm, int natm, int *bas, int nbas, double *env);
        int2e_ip1_optimizer(&opt_ip1, m.atm, m.natm, m.bas, m.nbas, m.env);
        int max_sh = 1;
        for (int s = 0; s < m.nbas; s++) {
            int ns = (int)(m.ao_offs[s + 1] - m.ao_offs[s]);
            if (ns > max_sh) max_sh = ns;
        }
        double *dsh_max = calloc((size_t)(m.nbas * m.nbas), sizeof(double));
        for (int i = 0; i < m.nbas; i++) {
            for (int j = 0; j < m.nbas; j++) {
                double pk = 0.0;
                for (int64_t a = m.ao_offs[i]; a < m.ao_offs[i + 1]; a++)
                    for (int64_t b = m.ao_offs[j]; b < m.ao_offs[j + 1]; b++) {
                        double av = fabs(D_d[a * n + b]);
                        if (av > pk) pk = av;
                    }
                dsh_max[i * m.nbas + j] = pk;
            }
        }
        double *g_parts = calloc((size_t)(nthreads * 3 * m.natm), sizeof(double));
        #pragma omp parallel num_threads(nthreads)
        {
            int tid = 0;
            #ifdef _OPENMP
            tid = omp_get_thread_num();
            #endif
            double *g_loc = g_parts + (size_t)tid * (size_t)(3 * m.natm);
            double *blk2e = malloc((size_t)(3 * max_sh * max_sh * max_sh * max_sh) * sizeof(double));
            double *wrk2e = malloc((size_t)(wip2e > 0 ? wip2e : 1) * sizeof(double));
            #pragma omp for schedule(dynamic, 1) collapse(2)
            for (int i = 0; i < m.nbas; i++) {
                for (int j = 0; j < m.nbas; j++) {
                    double bij = schwarz[i * m.nbas + j];
                    if (bij < 1e-11) continue;
                    int64_t a_atom = m.sh_atm[i];
                    int64_t i0 = m.ao_offs[i], ni = m.ao_offs[i + 1] - i0;
                    int64_t j0 = m.ao_offs[j], nj = m.ao_offs[j + 1] - j0;
                    double dij = dsh_max[i * m.nbas + j];
                    for (int k = 0; k < m.nbas; k++) {
                        int64_t k0 = m.ao_offs[k], nk = m.ao_offs[k + 1] - k0;
                        double dik = dsh_max[i * m.nbas + k], djk = dsh_max[j * m.nbas + k];
                        for (int l = 0; l <= k; l++) {
                            double q = bij * schwarz[k * m.nbas + l];
                            if (q < 1e-10) continue;
                            double pk = dij > dsh_max[k * m.nbas + l] ? dij : dsh_max[k * m.nbas + l];
                            if (fs.hyb_x != 0.0) {
                                if (dik > pk) pk = dik;
                                if (djk > pk) pk = djk;
                                if (dsh_max[i * m.nbas + l] > pk) pk = dsh_max[i * m.nbas + l];
                                if (dsh_max[j * m.nbas + l] > pk) pk = dsh_max[j * m.nbas + l];
                            }
                            if (q * pk < 1e-9) continue;
                            int64_t l0 = m.ao_offs[l], nl = m.ao_offs[l + 1] - l0;
                            int shls[4] = {i, j, k, l};
                            if (!int2e_ip1_sph(blk2e, NULL, shls, m.atm, m.natm, m.bas, m.nbas, m.env, opt_ip1, wrk2e)) continue;
                            double mir = (k != l) ? 2.0 : 1.0;
                            int64_t sz = ni * nj * nk * nl;
                            for (int ax = 0; ax < 3; ax++) {
                                double tot = 0.0;
                                const double *v = blk2e + ax * sz;
                                for (int64_t d = 0; d < nl; d++)
                                    for (int64_t c = 0; c < nk; c++)
                                        for (int64_t b = 0; b < nj; b++)
                                            for (int64_t a = 0; a < ni; a++) {
                                                double val = v[((d * nk + c) * nj + b) * ni + a];
                                                double wt = mir * D_d[(i0 + a) * n + (j0 + b)] * D_d[(k0 + c) * n + (l0 + d)];
                                                if (fs.hyb_x != 0.0) {
                                                    double xwt = D_d[(i0 + a) * n + (k0 + c)] * D_d[(j0 + b) * n + (l0 + d)];
                                                    if (k != l) xwt += D_d[(i0 + a) * n + (l0 + d)] * D_d[(j0 + b) * n + (k0 + c)];
                                                    wt -= 0.5 * fs.hyb_x * xwt;
                                                }
                                                tot += val * wt;
                                            }
                                g_loc[3 * a_atom + ax] -= 2.0 * tot;
                            }
                        }
                    }
                }
            }
            free(blk2e); free(wrk2e);
        }
        for (int t = 0; t < nthreads; t++)
            for (int i = 0; i < 3 * m.natm; i++)
                grad[i] += g_parts[t * 3 * m.natm + i];
        free(g_parts); free(dsh_max);
        if (opt_ip1) CINTdel_optimizer(&opt_ip1);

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

        double gmax = 0.0;
        for (int i = 0; i < 3 * m.natm; i++) {
            double ag = fabs(grad[i]);
            if (ag > gmax) gmax = ag;
        }
        res->grad_max = gmax;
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

        /* Precompute ground density + XC kernel on grid if DFT */
        float *ground = NULL, *kern = NULL;
        if (fs.is_dft) {
            int64_t np = grid.npoints;
            ground = calloc((size_t)(5 * np), sizeof(float));
            gdft_xc_dens(&m.xc_basis, &grid.xc_grid, &bl, 1, fs.level, D_f, nthreads, ground);
            int64_t kcomp = fs.level ? 6 : 1; /* simplified: LDA=1, GGA=6 */
            kern = calloc((size_t)(kcomp * np), sizeof(float));
            double *rho_d = malloc((size_t)np * sizeof(double));
            double *sig_d = fs.level ? malloc((size_t)np * sizeof(double)) : NULL;
            double *v2r = calloc((size_t)np, sizeof(double));
            double *v2rs = fs.level ? calloc((size_t)np, sizeof(double)) : NULL;
            double *v2s = fs.level ? calloc((size_t)np, sizeof(double)) : NULL;
            for (int64_t p = 0; p < np; p++) {
                float rv = ground[p];
                rho_d[p] = rv > 1e-12f ? (double)rv : 1e-12;
                if (fs.level) {
                    double gx = ground[np + p], gy = ground[2 * np + p], gz = ground[3 * np + p];
                    sig_d[p] = gx * gx + gy * gy + gz * gz;
                }
            }
            for (int fc = 0; fc < fs.cnt; fc++) {
                if (fs.level == 0) {
                    xc_lda_fxc(&fs.funcs[fc], (size_t)np, rho_d, v2r);
                    for (int64_t p = 0; p < np; p++) kern[p] += (float)v2r[p];
                } else {
                    xc_gga_fxc(&fs.funcs[fc], (size_t)np, rho_d, sig_d, v2r, v2rs, v2s);
                    for (int64_t p = 0; p < np; p++) {
                        kern[0 * np + p] += (float)v2r[p];
                        kern[1 * np + p] += (float)v2rs[p];
                        kern[2 * np + p] += (float)v2s[p];
                    }
                }
            }
            free(rho_d); free(sig_d); free(v2r); free(v2rs); free(v2s);
        }

        int64_t max_batch = 2 * nstates;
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
                memset(tr_half, 0, (size_t)(3 * nv * nn) * sizeof(double));
                gdft_direct_jk((int64_t)int2e_sph, (int64_t)opt2e, w2, tr_sym, nv, tr_d, tr_dt, nv, 1, n, m.ao_offs, schwarz, m.nbas, 1e-9, m.atm, m.natm, m.bas, m.nbas, m.env, tr_half, nthreads);
                gdft_sym_halves(tr_half, nv, n, tr_jk, nthreads);
                gdft_trans_comb(tr_half + nv * nn, nv, n, tr_jk + nv * nn, nthreads);
                for (int64_t b = 0; b < nv; b++) {
                    int64_t v = done_eval + b;
                    const float *vec = basis + v * dim;
                    float *dsts[3] = {mo_coul, mo_dir, mo_tr};
                    const double *srcs[3] = {tr_jk + b * nn, tr_jk + (nv + 2 * b) * nn, tr_jk + (nv + 2 * b + 1) * nn};
                    for (int k = 0; k < 3; k++) {
                        for (int64_t ii = 0; ii < nn; ii++) tr_f[ii] = (float)srcs[k][ii];
                        bl.sgemm(101, 111, 111, n, nvirt, n, 1.0f, tr_f, n, C_virt, nvirt, 0.0f, tmp_nv, nvirt);
                        bl.sgemm(101, 112, 111, m.nocc, nvirt, n, 1.0f, C_occ, m.nocc, tmp_nv, nvirt, 0.0f, dsts[k], nvirt);
                    }
                    float cx = (float)fs.hyb_x;
                    if (!is_rpa) {
                        gdft_mo_comb(1, dim, nthreads, gaps, vec, 2.0f, mo_coul, -cx, mo_dir, 0.0f, mo_tr, 0.0f, mo_xc, img_p + v * dim);
                    } else {
                        gdft_mo_comb(1, dim, nthreads, gaps, vec, 4.0f, mo_coul, -cx, mo_dir, -cx, mo_tr, 0.0f, mo_xc, img_p + v * dim);
                        gdft_mo_comb(1, dim, nthreads, gaps, vec, 0.0f, mo_coul, -cx, mo_dir, +cx, mo_tr, 0.0f, mo_xc, img_m + v * dim);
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
        free(ground); free(kern);
        free(tr_d); free(tr_dt); free(tr_sym); free(tr_half); free(tr_jk); free(tr_f); free(tmp_nv); free(tmp_on); free(ao_tmp);
        free(mo_coul); free(mo_dir); free(mo_tr); free(mo_xc);
        free(energies); free(coeff_s); free(coeff_m); free(vecs_s); free(vecs_m);
        free(res0); free(res1); free(corr); free(pending);
    }

    for (int i = 0; i < DIIS_MAX; i++) { free(diis_f[i]); free(diis_e[i]); }
    free(err_f);
    free(S_d); free(T_d); free(V_d); free(H_d); free(schwarz);
    free(X_d); free(C_d); free(eps_d); free(F_d);
    free(S_f); free(X_f); free(H_f); free(C_f); free(D_f); free(F_f); free(vxc_f);
    free(occ_idx); free(occ_wt); free(fac_f); free(C_occ);
    free(D_d); free(half_jk); free(jk_d);
    if (fs.is_dft) free_grid(&grid);
    free_func(&fs);
    if (opt2e) CINTdel_optimizer(&opt2e);
    free_mol(&m);
    res->elapsed_ms = (now_sec() - t0) * 1e3;
    return 0;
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

static int run_g16_case(const BenchCase *c, int nthreads, double *g16_e, double *g16_ms) {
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
    else if (c->work == WK_TD_TDA) wk = "TD=(NStates=5) TDA";
    else if (c->work == WK_TD_RPA) wk = "TD=(NStates=5)";
    fprintf(fp, "%%nprocshared=%d\n%%mem=4GB\n#p %s/%s 5D 7F %s Int=(FineGrid,Acc2E=12)\n\n%s\n\n%d %d\n%s\n",
            nthreads, g16_method(c->func), g16_basis(c->basis), wk, c->name, c->charge, c->mult, p);
    fclose(fp);

    double t0 = now_sec();
    pid_t pid = fork();
    if (pid == 0) {
        char cmd[1024];
        snprintf(cmd, sizeof(cmd),
                 "env -i PATH=/usr/bin:/bin HOME=\"$HOME\" g16root=/opt "
                 "/bin/bash -c 'export GAUSS_SCRDIR=/tmp/gdft_g16_scr_$$; mkdir -p \"$GAUSS_SCRDIR\"; "
                 "source /opt/g16/bsd/g16.profile && /opt/g16/g16 %s %s; rm -rf \"$GAUSS_SCRDIR\"'",
                 gjf, logf);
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
    int run_all = 0, use_g16 = 0, parallel = 0;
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
        else if (strcmp(argv[i], "--parallel") == 0) parallel = 1;
        else if (strcmp(argv[i], "--case") == 0 && i + 1 < argc) only_case = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) nthreads = atoi(argv[++i]);
    }
    if (use_g16 && access("/opt/g16/g16", X_OK) != 0) {
        fprintf(stderr, "[g16] /opt/g16/g16 not found; falling back to embedded reference energies.\n");
        use_g16 = 0;
    }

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

    if (parallel && nsel > 1) {
        int pipes[NCASES][2];
        pid_t pids[NCASES];
        for (int k = 0; k < nsel; k++) {
            if (pipe(pipes[k]) != 0) { perror("pipe"); return 1; }
            pids[k] = fork();
            if (pids[k] == 0) {
                close(pipes[k][0]);
                CaseResult r;
                run_case(&CASES[sel[k]], 1, &r);
                ssize_t nw = write(pipes[k][1], &r, sizeof(r));
                (void)nw;
                close(pipes[k][1]);
                _exit(0);
            }
            close(pipes[k][1]);
        }
        for (int k = 0; k < nsel; k++) {
            CaseResult r;
            ssize_t nr = read(pipes[k][0], &r, sizeof(r));
            (void)nr;
            close(pipes[k][0]);
            waitpid(pids[k], NULL, 0);
            const BenchCase *c = &CASES[sel[k]];
            double ref_e = c->ref_energy, g_ms = 0.0;
            if (use_g16) { double ge = 0.0; if (run_g16_case(c, nthreads, &ge, &g_ms) == 0) ref_e = ge; }
            double de = fabs(r.energy - ref_e);
            double sp = g_ms > 0.0 ? g_ms / r.elapsed_ms : 0.0;
            printf("%-22s | %14.8f | %14.8f | %9.2e | %8.2f | %8.2f | %6.2fx | it=%d",
                   c->name, r.energy, ref_e, de, r.elapsed_ms, g_ms, sp, r.iters);
            if (c->work == WK_FORCE) printf(" gmax=%.5f", r.grad_max);
            if (c->work == WK_TD_TDA || c->work == WK_TD_RPA) printf(" ex1=%.3feV", r.ex_ev[0]);
            printf("\n");
        }
    } else {
        for (int k = 0; k < nsel; k++) {
            const BenchCase *c = &CASES[sel[k]];
            CaseResult r;
            if (run_case(c, nthreads, &r) != 0) {
                printf("%-22s | FAILED\n", c->name);
                continue;
            }
            double ref_e = c->ref_energy, g_ms = 0.0;
            if (use_g16) { double ge = 0.0; if (run_g16_case(c, nthreads, &ge, &g_ms) == 0) ref_e = ge; }
            double de = fabs(r.energy - ref_e);
            double sp = g_ms > 0.0 ? g_ms / r.elapsed_ms : 0.0;
            printf("%-22s | %14.8f | %14.8f | %9.2e | %8.2f | %8.2f | %6.2fx | it=%d",
                   c->name, r.energy, ref_e, de, r.elapsed_ms, g_ms, sp, r.iters);
            if (c->work == WK_FORCE) printf(" gmax=%.5f", r.grad_max);
            if (c->work == WK_TD_TDA || c->work == WK_TD_RPA) printf(" ex1=%.3feV", r.ex_ev[0]);
            printf("\n");
            fflush(stdout);
        }
    }
    return 0;
}
