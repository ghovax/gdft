/* Symmetry labels of excited states: the character of each transition density under the operations of the abelian
 * subgroup. Non-abelian groups, whose labels need their full character tables, give "?Sym". */
#include "../../include/gdft/gdft_pg.h"
#include "priv.h"
#include <stdio.h>

enum { SYM_PTS = 24 };
/* how far a character may stray from +-1 */
static const float SYM_CHAR = 0.9f;

/* labels (cnt, 8) of the transition densities sum_ia amps[i a] psi_i psi_a, amps (cnt, o v) */
int gdft_sym_lbls(const gdft_mol *m, const gdft_blas *bl, const float *occ, const float *virt, int64_t o, int64_t v,
                    int64_t cnt, const float *amps, int nthreads, char (*labels)[8]) {
    GDFT_SPAN_FN("excited");
    gdft_pg pg;
    if (gdft_pg_find(m->natm, m->z, m->xyz_f, bl, GDFT_PG_TOL, &pg)) return -1;
    char names[GDFT_PG_ABEL][4];
    int table[GDFT_PG_ABEL][GDFT_PG_ABEL];
    /* the identity is aop[0]; the images are those of the other operations */
    const int nirr = pg.nop == pg.nabel ? gdft_pg_irreps(&pg, names, table) : 0, nops = nirr ? nirr - 1 : 0;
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
                    /* rot^T diag(signs) rot about the center */
                    float val = pg.ctr[x];
                    for (int y = 0; y < 3; y++) {
                        float mat = 0.0f;
                        for (int k = 0; k < 3; k++)
                            mat += (float)pg.aop[op + 1][k] * pg.rot[3 * k + x] * pg.rot[3 * k + y];
                        val += mat * (pts[y * np + p] - pg.ctr[y]);
                    }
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
            int chi[GDFT_PG_ABEL] = {1}, clear = norm > 0.0f && nirr;
            for (int op = 0; op < nops && clear; op++) {
                float dot = 0.0f;
                for (int64_t p = 0; p < base; p++) dot += rho[p] * rho[(op + 1) * base + p];
                chi[op + 1] = dot > 0.0f ? 1 : -1;
                clear = fabsf(dot / norm) > SYM_CHAR && fabsf(dot / norm) < 1.0f / SYM_CHAR;
            }
            const char *found = "?Sym";
            for (int r = 0; r < nirr && clear; r++)
                if (!memcmp(chi, table[r], (size_t)nirr * sizeof(int))) found = names[r];
            snprintf(labels[s], 8, "%s", found);
        }
    }
    free(pts), free(phi), free(po), free(half), free(rho), free(shells);
    return status ? -1 : 0;
}
