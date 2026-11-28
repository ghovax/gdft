/* libcint, libxc, BLAS and basis tables of a molecular job. */
#include "g16.h"
#include "test_blas.h"
#include "gdft/gdft_gbs.h"
#include "cint.h"
#include "cint_funcs.h"
#include "xc.h"
#include "xc_funcs.h"
#include <stdlib.h>
#include <string.h>

extern CINTIntegralFunction int2e_ip1_sph, int2c2e_sph, int3c2e_sph, int2c2e_ip1_sph;
extern CINTIntegralFunction int2e_ip1_cart, int2c2e_cart, int3c2e_cart, int2c2e_ip1_cart;
extern void int2e_ip1_optimizer(CINTOpt **opt, int *atm, int natm, int *bas, int nbas, double *env);
extern void int3c2e_ip1_optimizer(CINTOpt **opt, int *atm, int natm, int *bas, int nbas, double *env);
extern void int3c2e_optimizer(CINTOpt **opt, int *atm, int natm, int *bas, int nbas, double *env);

_Static_assert(ATM_SLOTS == 6 && BAS_SLOTS == 8 && PTR_ENV_START == 20 && PTR_EXP == 5 && PTR_COEFF == 6,
               "libcint layout differs from src/drv/priv.h");

static const double SCF_TIGHT_ERR = 5e-5;
/* the all-electron range of the fitting sets, and the smallest core of a potential beyond it */
enum { FIT_ZMAX = 36, FIT_NCORE = 28 };

typedef void cint_opt_fn(CINTOpt **, int *, int, int *, int, double *);

struct g16_func {
    int nxc;
    xc_func_type xc[2];
    int64_t kinds[2];
    float wts[2];
    void *handles[2], *fns[2];
    /* spin-polarized objects for the second derivatives of excited states */
    int npol;
    xc_func_type pol[2];
    float pol_wts[2];
    void *pol_handles[2], *vxc[2], *fxc[2];
    int fxc_kind[2];
    gdft_func func;
    /* the same functional over spin densities: spin-polarized libxc objects where libxc evaluates it */
    int nup;
    xc_func_type up[2];
    void *up_handles[2];
    gdft_func ufunc;
};

/* second derivatives follow the first: built-in kernels where gdft has the functional, libxc otherwise */
static int open_unres(g16_func *f, gjf_func id) {
    const int ids[2] = {id == GJF_SVWN5 ? XC_LDA_X : XC_HYB_GGA_XC_B3LYP, XC_LDA_C_VWN};
    const int cnt = id == GJF_SVWN5 ? 2 : id == GJF_B3LYP ? 1 : 0;
    for (int i = 0; i < cnt; i++) {
        if (xc_func_init(&f->up[i], ids[i], XC_POLARIZED)) return -1;
        f->nup = i + 1;
        f->up_handles[i] = &f->up[i];
    }
    f->ufunc = f->func;
    if (cnt) f->ufunc.xc.handle = f->up_handles;
    return 0;
}

static int open_resp(g16_func *f, gjf_func id) {
    int cnt = 2;
    f->pol_wts[0] = f->pol_wts[1] = 1.0f;
    if (id == GJF_B3LYP) {
        cnt = 1, f->fxc_kind[0] = GDFT_XC_B3LYP;
    } else if (id != GJF_SVWN5) {
        f->fxc_kind[0] = GDFT_XC_PBE_X, f->fxc_kind[1] = GDFT_XC_PBE_C;
        f->pol_wts[0] = id == GJF_PBE0 ? 0.75f : 1.0f;
    } else {
        const int ids[2] = {XC_LDA_X, XC_LDA_C_VWN};
        for (int i = 0; i < cnt; i++) {
            if (xc_func_init(&f->pol[i], ids[i], XC_POLARIZED)) return -1;
            f->npol = i + 1;
            f->fxc_kind[i] = GDFT_XC_LDA;
            f->pol_handles[i] = &f->pol[i];
            f->vxc[i] = (void *)xc_lda_vxc;
            f->fxc[i] = (void *)xc_lda_fxc;
        }
    }
    f->func.fxc = (gdft_xcfxc){cnt, f->pol_wts, f->fxc_kind, f->pol_handles, f->vxc, f->fxc};
    return 0;
}

/* the same functional definitions the molecular benchmark validates */
g16_func *g16_func_open(gjf_func id) {
    g16_func *f = calloc(1, sizeof(*f));
    if (!f) return NULL;
    if (id == GJF_HF) return f->func.hyb_x = 1.0, f->ufunc = f->func, f;
    int cnt = 1;
    f->func.is_dft = 1;
    f->func.level = id == GJF_SVWN5 ? 0 : 1;
    if (id == GJF_SVWN5) {
        if (xc_func_init(&f->xc[0], XC_LDA_X, XC_UNPOLARIZED)) return g16_func_close(f), NULL;
        f->nxc = 1;
        if (xc_func_init(&f->xc[1], XC_LDA_C_VWN, XC_UNPOLARIZED)) return g16_func_close(f), NULL;
        f->nxc = cnt = 2;
        f->kinds[0] = f->kinds[1] = GDFT_XC_LDA;
        f->wts[0] = f->wts[1] = 1.0f;
        f->fns[0] = f->fns[1] = (void *)xc_lda_exc_vxc;
    } else if (id == GJF_B3LYP) {
        if (xc_func_init(&f->xc[0], XC_HYB_GGA_XC_B3LYP, XC_UNPOLARIZED)) return g16_func_close(f), NULL;
        f->nxc = 1;
        f->func.hyb_x = xc_hyb_exx_coef(&f->xc[0]);
        f->kinds[0] = GDFT_XC_B3LYP;
        f->wts[0] = 1.0f;
        f->fns[0] = (void *)xc_gga_exc_vxc;
    } else { /* built-in PBE exchange and correlation */
        cnt = 2;
        f->func.hyb_x = id == GJF_PBE0 ? 0.25 : 0.0;
        f->kinds[0] = GDFT_XC_PBE_X, f->kinds[1] = GDFT_XC_PBE_C;
        f->wts[0] = id == GJF_PBE0 ? 0.75f : 1.0f;
        f->wts[1] = 1.0f;
    }
    for (int i = 0; i < f->nxc; i++) f->handles[i] = &f->xc[i];
    f->func.xc = (gdft_xcfun){cnt, f->kinds, f->wts, f->handles, f->fns};
    if (open_resp(f, id) || open_unres(f, id)) return g16_func_close(f), NULL;
    return f;
}

void g16_func_close(g16_func *f) {
    if (!f) return;
    for (int i = 0; i < f->nxc; i++) xc_func_end(&f->xc[i]);
    for (int i = 0; i < f->npol; i++) xc_func_end(&f->pol[i]);
    for (int i = 0; i < f->nup; i++) xc_func_end(&f->up[i]);
    free(f);
}

const char *g16_method(gjf_func id, int unres) {
    static const char *const NAMES[2][5] = {{"RHF", "RSVWN5", "RPBEPBE", "RB3LYP", "RPBE1PBE"},
                                            {"UHF", "USVWN5", "UPBEPBE", "UB3LYP", "UPBE1PBE"}};
    return NAMES[unres != 0][id];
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
    {"sto3g", "sto-3g.gbs", NULL}, {"sto6g", "sto-6g.gbs", NULL}, {"321g", "3-21g.gbs", NULL},
    {"631g", "6-31g.gbs", NULL}, {"631pg", "6-31pg.gbs", NULL}, {"631pgs", "6-31pgs.gbs", NULL},
    {"631pgss", "6-31pgss.gbs", NULL}, {"631ppgss", "6-31ppgss.gbs", NULL},
    {"6311g", "6-311g.gbs", NULL}, {"6311gs", "6-311gs.gbs", NULL}, {"6311gss", "6-311gss.gbs", NULL},
    {"6311pgs", "6-311pgs.gbs", NULL}, {"6311pgss", "6-311pgss.gbs", NULL}, {"6311ppgss", "6-311ppgss.gbs", NULL},
    {"def2svpd", "def2svpd.gbs", NULL}, {"def2tzvp", "def2tzvp.gbs", NULL}, {"def2tzvpd", "def2tzvpd.gbs", NULL},
    {"def2tzvpp", "def2tzvpp.gbs", NULL}, {"def2tzvppd", "def2tzvppd.gbs", NULL},
    {"def2qzvp", "def2qzvp.gbs", NULL}, {"def2qzvpp", "def2qzvpp.gbs", NULL},
    {"ccpvdz", "cc-pvdz.gbs", NULL}, {"ccpvtz", "cc-pvtz.gbs", NULL},
    {"augccpvdz", "aug-cc-pvdz.gbs", NULL}, {"augccpvtz", "aug-cc-pvtz.gbs", NULL}, {"def2svp", "def2svp.gbs", NULL},
    {"631gs", "6-31gss.gbs", NULL}, {"631gss", "6-31gss.gbs", NULL},
    {"sdd", "sdd.gbs", "sdd.ecp"}, {"lanl2dz", "lanl2dz.gbs", "lanl2dz.ecp"},
    {"jkfit", "def2-universal-jkfit.gbs", NULL}};

static char *file_text(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    const long size = fseek(fp, 0, SEEK_END) ? -1 : ftell(fp);
    char *text = size >= 0 && !fseek(fp, 0, SEEK_SET) ? calloc((size_t)size + 1, 1) : NULL;
    if (text && fread(text, 1, (size_t)size, fp) != (size_t)size) free(text), text = NULL;
    fclose(fp);
    return text;
}

/* the set named key, or null with its path in err when the file cannot be read */
static const libset *load_set(const char *key, char *err, size_t cap) {
    libset *set = SETS;
    while (set < SETS + sizeof(SETS) / sizeof(SETS[0]) && strcmp(set->key, key)) set++;
    if (set == SETS + sizeof(SETS) / sizeof(SETS[0])) return snprintf(err, cap, "unknown basis set %s", key), NULL;
    if (set->nelem) return set;
    char path[G16_PATH];
    snprintf(path, sizeof(path), "%s/%s", G16_BASIS_DIR, set->file);
    char *text = file_text(path);
    if (!text) return snprintf(err, cap, "cannot read the basis set file %s", path), NULL;
    const char *cur = text;
    gdft_gbs_block blk;
    int got;
    /* the shells stay allocated for the life of the process */
    while ((got = gdft_gbs_next(&cur, &blk, err, cap)) == 1 && set->nelem < SET_MAXZ) {
        if (!strcmp(set->key, "631gs") && blk.ctr[0] <= 2)
            while (blk.nshell > 0 && blk.shs[blk.nshell - 1].l == 1) blk.nshell--;
        set->elems[set->nelem++] = (gdft_elem){blk.ctr[0], set->key, blk.nshell, blk.shs};
    }
    free(text);
    if (got) return set->nelem = 0, NULL;
    if (set->ecp_file) {
        snprintf(path, sizeof(path), "%s/%s", G16_BASIS_DIR, set->ecp_file);
        char *etext = file_text(path);
        if (!etext) return snprintf(err, cap, "cannot read the ECP file %s", path), set->nelem = 0, NULL;
        const char *ecur = etext;
        int neb = 0;
        while ((got = gdft_gbs_enext(&ecur, &set->eblks[neb], err, cap)) == 1 && neb < SET_MAXZ) {
            const gdft_gbs_eblock *eb = &set->eblks[neb++];
            for (int e = 0; e < set->nelem; e++)
                if (set->elems[e].z == eb->ctr[0]) set->elems[e].ecp = &eb->ecp;
        }
        free(etext);
        if (got) return set->nelem = 0, NULL;
    }
    return set;
}

static const gdft_elem *set_elem(const gdft_elem *elems, int nelem, int z) {
    for (int e = 0; e < nelem; e++)
        if (elems[e].z == z) return &elems[e];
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
    for (int b = 0; b < GEN.nblk; b++) gdft_gbs_free(&GEN.blks[b]);
    for (int b = 0; b < GEN.neblk; b++) gdft_gbs_efree(&GEN.eblks[b]);
    GEN.nblk = GEN.nelem = GEN.neblk = 0;
}

/* Marks with block b the atoms its centers name; owner holds one block per atom, -1 for none. */
static int claim_atoms(const gjf_job *in, int b, int nctr, const int *ctrs, int *owner, char *err, size_t cap) {
    for (int c = 0; c < nctr; c++) {
        const int ctr = ctrs[c];
        if (ctr < 0 && -ctr > in->natm) return snprintf(err, cap, "Gen names atom %d of %d", -ctr, in->natm), -1;
        for (int a = 0; a < in->natm; a++) {
            if (ctr > 0 ? in->z[a] != ctr : a != -ctr - 1) continue;
            if (owner[a] >= 0)
                return snprintf(err, cap, "Gen names atom %d twice", a + 1), -1;
            owner[a] = b;
        }
    }
    return 0;
}

/* The potential blocks after Gen; owner takes the block of every atom that has one. */
static int ecp_load(const gjf_job *in, int *owner, char *err, size_t cap) {
    const char *cur = in->ecp;
    int got = 0;
    while (cur && GEN.neblk < GEN_MAXBLK && (got = gdft_gbs_enext(&cur, &GEN.eblks[GEN.neblk], err, cap)) == 1) {
        const gdft_gbs_eblock *blk = &GEN.eblks[GEN.neblk];
        if (claim_atoms(in, GEN.neblk++, blk->nctr, blk->ctr, owner, err, cap)) return -1;
    }
    if (got) return got < 0 ? -1 : (snprintf(err, cap, "GenECP has more than %d potentials", GEN_MAXBLK), -1);
    for (int a = 0; a < in->natm; a++) {
        int first = 0;
        while (in->z[first] != in->z[a]) first++;
        if (owner[first] != owner[a])
            return snprintf(err, cap, "different potentials for atoms of one element are not supported"), -1;
        if (owner[a] >= 0) {
            const int ncore = GEN.eblks[owner[a]].ecp.ncore;
            if (ncore > in->z[a] || ncore % 2)
                return snprintf(err, cap, "a potential cannot replace %d electrons of atom %d", ncore, a + 1), -1;
        }
    }
    return 0;
}

/* The elements of the Gen section of in, named "gen"; 0 or -1 with a message. */
static int gen_load(const gjf_job *in, char *err, size_t cap) {
    gen_free();
    int owner[GJF_MAXATM], core[GJF_MAXATM];
    for (int a = 0; a < in->natm; a++) owner[a] = core[a] = -1;
    if (ecp_load(in, core, err, cap)) return -1;
    const char *cur = in->gen;
    int got = 0;
    while (cur && GEN.nblk < GEN_MAXBLK && (got = gdft_gbs_next(&cur, &GEN.blks[GEN.nblk], err, cap)) == 1) {
        const gdft_gbs_block *blk = &GEN.blks[GEN.nblk];
        if (claim_atoms(in, GEN.nblk++, blk->nctr, blk->ctr, owner, err, cap)) return -1;
    }
    if (got) return got < 0 ? -1 : (snprintf(err, cap, "Gen has more than %d blocks", GEN_MAXBLK), -1);
    for (int a = 0; a < in->natm; a++) {
        const int z = in->z[a], b = owner[a];
        if (b < 0) return snprintf(err, cap, "Gen gives atom %d no basis set", a + 1), -1;
        int first = 0;
        while (in->z[first] != z) first++;
        if (owner[first] != b)
            return snprintf(err, cap, "different basis sets for atoms of one element are not supported"), -1;
        if (first != a) continue;
        const gdft_gbs_block *blk = &GEN.blks[b];
        gdft_elem elem = {z, "gen", blk->nshell, blk->shs, core[a] >= 0 ? &GEN.eblks[core[a]].ecp : NULL};
        if (blk->set[0]) {
            const char *key = gjf_basis_key(blk->set);
            if (!key || !strcmp(key, "gen")) return snprintf(err, cap, "unknown basis set in Gen: %s", blk->set), -1;
            const libset *set = load_set(key, err, cap);
            if (!set) return -1;
            const gdft_elem *found = set_elem(set->elems, set->nelem, z);
            if (!found) return snprintf(err, cap, "Atomic number out of range for %s basis set.", blk->set), -1;
            elem.nshell = found->nshell, elem.shs = found->shs;
        }
        if (GEN.nelem == SET_MAXZ) return snprintf(err, cap, "Gen covers too many elements"), -1;
        GEN.elems[GEN.nelem++] = elem;
    }
    return 0;
}

/* libcint's integrals over spherical or Cartesian functions; the optimizers serve both */
#define CINT_TBL(kind)                                                                                                 \
    {                                                                                                                  \
        .ovlp = (int64_t)int1e_ovlp_##kind, .kin = (int64_t)int1e_kin_##kind, .nuc = (int64_t)int1e_nuc_##kind,        \
        .ipovlp = (int64_t)int1e_ipovlp_##kind, .ipkin = (int64_t)int1e_ipkin_##kind,                                  \
        .ipnuc = (int64_t)int1e_ipnuc_##kind, .iprinv = (int64_t)int1e_iprinv_##kind,                                  \
        .eri = (int64_t)int2e_##kind, .iperi = (int64_t)int2e_ip1_##kind, .eri2c = (int64_t)int2c2e_##kind,            \
        .eri3c = (int64_t)int3c2e_##kind, .iperi2c = (int64_t)int2c2e_ip1_##kind,                                      \
        .iperi3c = (int64_t)int3c2e_ip1_##kind, .r = (int64_t)int1e_r_##kind, .irp = (int64_t)int1e_irp_##kind,        \
        .rr = (int64_t)int1e_rr_##kind, .rrr = (int64_t)int1e_rrr_##kind, .rrrr = (int64_t)int1e_rrrr_##kind,          \
        .rxp = (int64_t)int1e_cg_irxp_##kind,                                                                          \
        .ipkinip = (int64_t)int1e_ipkinip_##kind, .ipnucip = (int64_t)int1e_ipnucip_##kind,                            \
        .ipovlpip = (int64_t)int1e_ipovlpip_##kind, .ipiprinv = (int64_t)int1e_ipiprinv_##kind,                        \
        .iprinvip = (int64_t)int1e_iprinvip_##kind, .eri3c_ipip = (int64_t)int3c2e_ipip1_##kind,                       \
        .eri3c_ipvip = (int64_t)int3c2e_ipvip1_##kind, .eri2c_ipip = (int64_t)int2c2e_ipip1_##kind,                    \
        .eri2c_ipvip = (int64_t)int2c2e_ip1ip2_##kind,                                                                 \
        .opt_eri = (gdft_optfn)(cint_opt_fn *)int2e_optimizer,                                                         \
        .opt_iperi = (gdft_optfn)(cint_opt_fn *)int2e_ip1_optimizer,                                                   \
        .opt_eri3c = (gdft_optfn)(cint_opt_fn *)int3c2e_optimizer,                                                     \
        .opt_iperi3c = (gdft_optfn)(cint_opt_fn *)int3c2e_ip1_optimizer,                                               \
        .opt_del = (void (*)(void **))CINTdel_optimizer,                                                               \
    }

/* orbitals of the noble-gas core that Gaussian's frozen-core default leaves out for element z */
static int core_orbs(int z) {
    static const int last[] = {2, 10, 18, 36, 54, 86}, orbs[] = {0, 1, 5, 9, 18, 27};
    size_t row = 0;
    while (row + 1 < sizeof(last) / sizeof(last[0]) && z > last[row]) row++;
    return orbs[row];
}

int g16_job_init(gdft_job *job, gjf_job *in, const g16_func *f, int nthreads, char *err, size_t cap) {
    static gdft_blas bl;
    static gdft_cint ci;
    bl = test_blas();
    ci = in->cartd ? (gdft_cint)CINT_TBL(cart) : (gdft_cint)CINT_TBL(sph);
    if (in->cartd) {
        ci.eri2c = (int64_t)g16_eri2c_mixed, ci.eri3c = (int64_t)g16_eri3c_mixed;
        ci.iperi2c = (int64_t)g16_iperi2c_mixed, ci.iperi3c = (int64_t)g16_iperi3c_mixed;
        ci.eri3c_ipip = (int64_t)g16_eri3c_ipip_mixed, ci.eri3c_ipvip = (int64_t)g16_eri3c_ipvip_mixed;
        ci.eri2c_ipip = (int64_t)g16_eri2c_ipip_mixed, ci.eri2c_ipvip = (int64_t)g16_eri2c_ipvip_mixed;
    }
    const libset *fit = load_set("jkfit", err, cap), *orb = NULL;
    const gdft_elem *elems = GEN.elems;
    int nelem = 0;
    if (!fit) return -1;
    if (!strcmp(in->basis, "gen")) {
        if (gen_load(in, err, cap)) return -1;
        nelem = GEN.nelem;
    } else {
        if (!(orb = load_set(in->basis, err, cap))) return -1;
        elems = orb->elems, nelem = orb->nelem;
    }
    int nelec = -in->charge;
    for (int a = 0; a < in->natm; a++) {
        const gdft_elem *el = set_elem(elems, nelem, in->z[a]);
        in->ncore[a] = el && el->ecp ? el->ecp->ncore : 0;
        /* beyond krypton the fitting sets cover the valence left by a potential of at least FIT_NCORE electrons */
        if (!el || !set_elem(fit->elems, fit->nelem, in->z[a]) || (in->z[a] > FIT_ZMAX && in->ncore[a] < FIT_NCORE))
            return snprintf(err, cap, "Atomic number out of range for %s basis set.", in->label), -1;
        for (int s = 0; in->cartd && s < el->nshell; s++)
            if (el->shs[s].l > 2)
                return snprintf(err, cap, "Cartesian d functions with f functions are not available: add 5D"), -1;
        nelec += in->z[a] - in->ncore[a];
    }

    in->nfrozen = 0;
    for (int a = 0; in->exc && !in->full && a < in->natm; a++) {
        /* a potential has already taken part of the core, or more */
        const int left = core_orbs(in->z[a]) - in->ncore[a] / 2;
        in->nfrozen += left > 0 ? left : 0;
    }
    if (in->exc && in->nfrozen >= (nelec - (in->mult - 1)) / 2)
        return snprintf(err, cap, "The frozen core leaves no occupied orbital: use Full."), -1;
    /* the potentials may leave a different parity than the nuclei did */
    const int unpaired = in->mult - 1;
    if (nelec < 1 || unpaired > nelec || (nelec - unpaired) % 2)
        return snprintf(err, cap, "The combination of multiplicity %d and %d electrons is impossible.", in->mult,
                        nelec),
               -1;
    /* the UFF cavity radii end at krypton */
    for (int a = 0; in->solvent && !in->smd && a < in->natm; a++)
        if (in->z[a] > 36) return snprintf(err, cap, "Atomic number out of range for UFF radii."), -1;
    *job = (gdft_job){
        .bl = &bl, .ci = &ci, .func = in->unres ? &f->ufunc : &f->func, 
        .smult = in->mult, .unres = in->unres, .natm = in->natm, .z = in->z, .xyz = in->xyz, .charge = in->charge,
        .cartd = in->cartd, .basis = in->basis, .elems = elems, .nelem = nelem, .aux = fit->elems, .naux = fit->nelem,
        /* a gradient or second derivative needs a tighter density than an energy */
        .scf_err = in->tight || in->work == GJF_FORCE || in->freq || in->exc ? SCF_TIGHT_ERR : 0.0,
        .nthreads = nthreads, .scf_maxit = in->scf_maxit, .opt_maxit = in->opt_maxit,
        .guess_mix = in->guess_mix, .guess_alter = in->n_alter ? &in->alter[0][0] : NULL, .n_alter = in->n_alter,
        .nstates = in->nstates, .mult = (gdft_mult)in->spin, .nfrozen = in->nfrozen,
        .root = (in->work == GJF_FORCE || in->work == GJF_OPT || in->freq) && in->exc ? in->root : 0, .root_tda = in->exc == 2,
        .nosymm = in->nosymm,
        .eps = in->solvent ? in->solvent->eps : 0.0, .eps_inf = in->solvent ? in->solvent->index * in->solvent->index : 0.0, .cpcm = in->cpcm,
        .smd = in->smd, .smd_aq = in->solvent && !strcmp(in->solvent->name, "water"),
        .smd_a = in->solvent ? in->solvent->alpha : 0.0, .smd_b = in->solvent ? in->solvent->beta : 0.0,
        .smd_g = in->solvent ? in->solvent->gamma : 0.0, .smd_phi = in->solvent ? in->solvent->phi : 0.0,
        .smd_psi = in->solvent ? in->solvent->psi : 0.0,
    };
    return 0;
}
