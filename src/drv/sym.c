/* Symmetry labels of excited states: the abelian point group of the nuclei, found with the library's axis candidates
 * and operation test, and the character of each transition density under its operations. Groups whose irrep names
 * depend on an orientation convention or that are not abelian give "?Sym". */
#include "priv.h"
#include <stdio.h>

enum { SYM_AXES = 256, SYM_OPS = 7, SYM_PTS = 24 };
/* largest atom displacement accepted as a symmetry (bohr), and how far a character may stray from +-1 */
static const float SYM_TOL = 0.01f;
static const float SYM_CHAR = 0.9f;

typedef struct {
    int n2, nm, inv, higher, plane; /* C2 axes, mirrors, inversion, higher rotations; mirror holding all atoms */
    float op[SYM_OPS][9];           /* C2 first, then mirrors, then inversion */
    float ctr[3];
} grp_t;

static void turn(const float *u, float angle, int improper, float *rot) {
    const float c = cosf(angle), s = sinf(angle);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            const int k = 3 - i - j;
            const float cross = i == j ? 0.0f : ((j - i + 3) % 3 == 1 ? -u[k] : u[k]);
            rot[3 * i + j] = c * (i == j) + s * cross + (1.0f - c) * u[i] * u[j];
        }
    if (!improper) return;
    float ref[9];
    memcpy(ref, rot, sizeof(ref));
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            float dot = 0.0f;
            for (int k = 0; k < 3; k++) dot += u[k] * ref[3 * k + j];
            rot[3 * i + j] = ref[3 * i + j] - 2.0f * u[i] * dot;
        }
}

static int find_grp(const gdft_mol *m, const gdft_blas *bl, grp_t *g) {
    const int natm = m->natm;
    memset(g, 0, sizeof(*g));
    float *xyz = malloc((size_t)(3 * natm) * sizeof(float)), *axes = malloc((size_t)(3 * SYM_AXES) * sizeof(float));
    int64_t *nums = malloc((size_t)(2 * natm) * sizeof(int64_t)), naxes = 0;
    if (!xyz || !axes || !nums) return free(xyz), free(axes), free(nums), -1;
    float total = 0.0f, ctr[3] = {0.0f, 0.0f, 0.0f};
    for (int a = 0; a < natm; a++) {
        total += m->z[a];
        for (int k = 0; k < 3; k++) ctr[k] += (float)m->z[a] * m->xyz_f[3 * a + k];
    }
    for (int k = 0; k < 3; k++) g->ctr[k] = ctr[k] / total;
    for (int a = 0; a < natm; a++) {
        nums[a] = m->z[a];
        for (int k = 0; k < 3; k++) xyz[3 * a + k] = m->xyz_f[3 * a + k] - g->ctr[k];
    }
    gdft_chem_caxes(natm, xyz, bl, SYM_TOL, SYM_AXES, axes, &naxes);
    float c2[3][9], mirror[3][9], rot[9];
    int64_t *perm = nums + natm;
    for (int64_t k = 0; k < naxes; k++) {
        const float *u = axes + 3 * k;
        turn(u, (float)M_PI, 0, rot);
        if (gdft_chem_mop(natm, xyz, nums, rot, SYM_TOL, perm, NULL) == 1) {
            if (g->n2 < 3) memcpy(c2[g->n2], rot, sizeof(rot));
            g->n2++;
        }
        turn(u, 0.0f, 1, rot);
        if (gdft_chem_mop(natm, xyz, nums, rot, SYM_TOL, perm, NULL) == 1) {
            int holds = 1;
            for (int a = 0; a < natm; a++)
                holds &= fabsf(xyz[3 * a] * u[0] + xyz[3 * a + 1] * u[1] + xyz[3 * a + 2] * u[2]) < SYM_TOL;
            if (holds && g->nm < 3) g->plane = g->nm + 1;
            if (g->nm < 3) memcpy(mirror[g->nm], rot, sizeof(rot));
            g->nm++;
        }
        for (int order = 3; order <= 8; order++)
            for (int improper = 0; improper < 2; improper++) {
                if (improper && (order & 1)) continue;
                turn(u, (float)(2.0 * M_PI) / (float)order, improper, rot);
                g->higher |= gdft_chem_mop(natm, xyz, nums, rot, SYM_TOL, perm, NULL) == 1;
            }
    }
    const float flip[9] = {-1, 0, 0, 0, -1, 0, 0, 0, -1};
    g->inv = gdft_chem_mop(natm, xyz, nums, flip, SYM_TOL, perm, NULL) == 1;
    g->higher |= g->n2 > 3 || g->nm > 3 || natm == 1;
    if (!g->higher) {
        int at = 0;
        for (int k = 0; k < g->n2; k++) memcpy(g->op[at++], c2[k], sizeof(rot));
        for (int k = 0; k < g->nm; k++) memcpy(g->op[at++], mirror[k], sizeof(rot));
        if (g->inv) memcpy(g->op[at], flip, sizeof(flip));
    }
    free(xyz), free(axes), free(nums);
    return 0;
}

/* name from the characters chi (C2 axes, mirrors, inversion) */
static const char *irrep(const grp_t *g, const int *chi) {
    const int *c2 = chi, *mir = chi + g->n2, inv = g->inv ? chi[g->n2 + g->nm] : 0;
    if (g->higher) return "?Sym";
    if (!g->n2 && !g->nm) return !g->inv ? "A" : inv > 0 ? "AG" : "AU";
    if (!g->n2 && g->nm == 1 && !g->inv) return mir[0] > 0 ? "A'" : "A\"";
    if (g->n2 == 1 && !g->nm && !g->inv) return c2[0] > 0 ? "A" : "B";
    if (g->n2 == 1 && g->nm == 1 && g->inv) return inv > 0 ? (c2[0] > 0 ? "AG" : "BG") : (c2[0] > 0 ? "AU" : "BU");
    if (g->n2 == 1 && g->nm == 2 && !g->inv && g->plane) {
        /* planar C2v: B1 is odd through the molecular plane */
        const int through = mir[g->plane - 1];
        return c2[0] > 0 ? (through > 0 ? "A1" : "A2") : (through > 0 ? "B2" : "B1");
    }
    if (g->n2 == 3 && c2[0] > 0 && c2[1] > 0 && c2[2] > 0) {
        if (!g->nm && !g->inv) return "A";
        if (g->nm == 3 && g->inv) return inv > 0 ? "AG" : "AU";
    }
    return "?Sym";
}

/* labels (cnt, 8) of the transition densities sum_ia amps[i a] psi_i psi_a, amps (cnt, o v) */
int gdft_sym_lbls(const gdft_mol *m, const gdft_blas *bl, const float *occ, const float *virt, int64_t o, int64_t v,
                    int64_t cnt, const float *amps, int nthreads, char (*labels)[8]) {
    GDFT_SPAN_FN("excited");
    grp_t g;
    if (find_grp(m, bl, &g)) return -1;
    const int nops = g.higher ? 0 : g.n2 + g.nm + g.inv;
    const int64_t n = m->nao, base = (int64_t)m->natm * SYM_PTS, np = base * (nops + 1), nsh = m->xc_basis.nshell;
    float *pts = malloc((size_t)(3 * np) * sizeof(float)), *phi = malloc((size_t)(n * np) * sizeof(float));
    float *po = malloc((size_t)((o + v) * np) * sizeof(float)), *half = malloc((size_t)(o * np) * sizeof(float));
    float *rho = malloc((size_t)np * sizeof(float));
    int64_t *shells = malloc((size_t)nsh * sizeof(int64_t));
    int status = !pts || !phi || !po || !half || !rho || !shells;
    if (!status) {
        /* sample points on three shells around every atom, and their images */
        for (int a = 0; a < m->natm; a++)
            for (int k = 0; k < SYM_PTS; k++) {
                const float z = 1.0f - 2.0f * ((float)k + 0.5f) / SYM_PTS, ring = sqrtf(1.0f - z * z);
                const float angle = 2.39996323f * (float)k, radius = 0.4f + 0.5f * (float)(k % 3);
                const float dir[3] = {ring * cosf(angle), ring * sinf(angle), z};
                for (int x = 0; x < 3; x++)
                    pts[x * np + a * SYM_PTS + k] = m->xyz_f[3 * a + x] + radius * dir[x];
            }
        for (int op = 0; op < nops; op++)
            for (int64_t p = 0; p < base; p++)
                for (int x = 0; x < 3; x++) {
                    float val = g.ctr[x];
                    for (int y = 0; y < 3; y++) val += g.op[op][3 * x + y] * (pts[y * np + p] - g.ctr[y]);
                    pts[x * np + (op + 1) * base + p] = val;
                }
        for (int64_t s = 0; s < nsh; s++) shells[s] = s;
        status = gdft_xc_bas_eval(&m->xc_basis, pts, np, np, 0, shells, nsh, n, nthreads, phi);
    }
    if (!status) {
        /* orbital values (o + v, np) */
        bl->sgemm(101, 112, 111, o, np, n, 1.0f, occ, o, phi, np, 0.0f, po, np);
        bl->sgemm(101, 112, 111, v, np, n, 1.0f, virt, v, phi, np, 0.0f, po + o * np, np);
        for (int64_t s = 0; s < cnt; s++) {
            bl->sgemm(101, 111, 111, o, np, v, 1.0f, amps + s * o * v, v, po + o * np, np, 0.0f, half, np);
            for (int64_t p = 0; p < np; p++) rho[p] = 0.0f;
            for (int64_t i = 0; i < o; i++)
                for (int64_t p = 0; p < np; p++) rho[p] += po[i * np + p] * half[i * np + p];
            float norm = 0.0f;
            for (int64_t p = 0; p < base; p++) norm += rho[p] * rho[p];
            int chi[SYM_OPS] = {0}, clear = norm > 0.0f;
            for (int op = 0; op < nops && clear; op++) {
                float dot = 0.0f;
                for (int64_t p = 0; p < base; p++) dot += rho[p] * rho[(op + 1) * base + p];
                chi[op] = dot > 0.0f ? 1 : -1;
                clear = fabsf(dot / norm) > SYM_CHAR && fabsf(dot / norm) < 1.0f / SYM_CHAR;
            }
            snprintf(labels[s], 8, "%s", clear ? irrep(&g, chi) : "?Sym");
        }
    }
    free(pts), free(phi), free(po), free(half), free(rho), free(shells);
    return status ? -1 : 0;
}
