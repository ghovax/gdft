/* Symmetry labels of excited states: the character of each transition density under the operations of the abelian
 * subgroup. Non-abelian groups, whose labels need their full character tables, give "?Sym". */
#include "../../include/gdft/gdft_pg.h"
#include "priv.h"
#include "gdft_arena.h"
#include <stdio.h>

enum { SYM_PTS = 24 };
/* how far a character may stray from +-1 */
static const double SYM_CHAR = 0.9;

/* sample points on shells around every atom with their images under the operations, and the basis on them */
typedef struct {
    gdft_pg pg;
    char names[GDFT_PG_ABEL][4];
    int chi[GDFT_PG_ABEL][GDFT_PG_ABEL], nirr;
    int64_t base, np;
    double *phi; /* (nao, np) */
} samp_t;

static int sample(const gdft_mol *m, const gdft_blas *bl, int nthreads, samp_t *s) {
    memset(s, 0, sizeof(*s));
    if (gdft_pg_find(m->natm, m->sym_z ? m->sym_z : m->z, m->xyz_f, bl, GDFT_PG_TOL, &s->pg))
        return -1;
    /* non-abelian groups need their full character tables, which are not available */
    s->nirr = s->pg.nop == s->pg.nabel ? gdft_pg_irreps(&s->pg, s->names, s->chi) : 0;
    if (!s->nirr)
        return 0;
    const gdft_pg *pg = &s->pg;
    const int64_t n = m->nao, base = (int64_t)m->natm * SYM_PTS, np = base * s->nirr, nsh = m->xc_basis.nshell;
    s->base = base, s->np = np;
    const gdft_mark pmk = gdft_arena_mark();
    double *pts = gdft_take((size_t)(3 * np) * sizeof(double));
    int64_t *shells = gdft_take((size_t)nsh * sizeof(int64_t));
    s->phi = malloc((size_t)(n * np) * sizeof(double));
    int status = !pts || !shells || !s->phi;
    if (!status) {
        for (int a = 0; a < m->natm; a++)
            for (int k = 0; k < SYM_PTS; k++) {
                const double z = 1.0 - 2.0 * ((double)k + 0.5) / SYM_PTS, ring = sqrt(1.0 - z * z);
                const double angle = 2.39996323 * (double)k, radius = 0.4 + 0.5 * (double)(k % 3);
                const double dir[3] = { ring * cos(angle), ring * sin(angle), z };
                for (int x = 0; x < 3; x++)
                    pts[x * np + a * SYM_PTS + k] = m->xyz_f[3 * a + x] + radius * dir[x];
            }
        /* the identity is aop[0]; the images are those of the other operations */
        for (int op = 1; op < s->nirr; op++)
            for (int x = 0; x < 3; x++) {
                /* row x of rot^T diag(signs) rot */
                double mat[3] = { 0.0, 0.0, 0.0 };
                for (int y = 0; y < 3; y++)
                    for (int k = 0; k < 3; k++)
                        mat[y] += (double)pg->aop[op][k] * pg->rot[3 * k + x] * pg->rot[3 * k + y];
                double *restrict out = pts + x * np + op * base;
                for (int64_t p = 0; p < base; p++)
                    out[p] = pg->ctr[x] + mat[0] * (pts[p] - pg->ctr[0]) + mat[1] * (pts[np + p] - pg->ctr[1]) + mat[2] * (pts[2 * np + p] - pg->ctr[2]);
            }
        for (int64_t k = 0; k < nsh; k++)
            shells[k] = k;
        status = gdft_xc_bas_eval(&m->xc_basis, pts, np, np, 0, shells, nsh, n, nthreads, s->phi);
    }
    gdft_arena_free(pmk);
    return status ? -1 : 0;
}

/* irrep of the function with these values on the sample points, or -1 when it has no clear character */
static int irrep_of(const samp_t *s, const double *val) {
    double norm = 0.0;
    for (int64_t p = 0; p < s->base; p++)
        norm += val[p] * val[p];
    if (!(norm > 0.0))
        return -1;
    int chi[GDFT_PG_ABEL] = { 1 };
    for (int op = 1; op < s->nirr; op++) {
        double dot = 0.0;
        for (int64_t p = 0; p < s->base; p++)
            dot += val[p] * val[op * s->base + p];
        const double ratio = dot / norm;
        if (!(fabs(ratio) > SYM_CHAR && fabs(ratio) < 1.0 / SYM_CHAR))
            return -1;
        chi[op] = ratio > 0.0 ? 1 : -1;
    }
    for (int r = 0; r < s->nirr; r++)
        if (!memcmp(chi, s->chi[r], (size_t)s->nirr * sizeof(int)))
            return r;
    return -1;
}

int gdft_sym_orbs(const gdft_mol *m, const gdft_blas *bl, const double *c, int64_t nmo, int64_t cnt, int nthreads,
    gdft_prop *prop) {
    GDFT_SPAN_FN("drv");
    samp_t s;
    int status = sample(m, bl, nthreads, &s);
    const gdft_mark vmk = gdft_arena_mark();
    double *val = !status && s.nirr ? gdft_take_zeros((size_t)(nmo * s.np) * sizeof(double)) : NULL;
    if (!status && s.nirr && !val)
        status = -1;
    if (val) {
        bl->dgemm(101, 112, 111, nmo, s.np, m->nao, 1.0, c, nmo, s.phi, s.np, 0.0, val, s.np);
        prop->nirr = s.nirr;
        for (int r = 0; r < s.nirr; r++)
            memcpy(prop->irr_name[r], s.names[r], sizeof(prop->irr_name[r]));
        /* characters multiply under every operation */
        for (int a = 0; a < s.nirr; a++)
            for (int b = 0; b < s.nirr; b++)
                for (int r = 0; r < s.nirr; r++) {
                    int same = 1;
                    for (int op = 0; op < s.nirr; op++)
                        same &= s.chi[r][op] == s.chi[a][op] * s.chi[b][op];
                    if (same)
                        prop->prod[a][b] = (unsigned char)r;
                }
        for (int64_t i = 0; i < cnt; i++)
            prop->irr[i] = irrep_of(&s, val + i * s.np);
    }
    gdft_arena_free(vmk);
    free(s.phi);
    return status;
}

/* labels (cnt, 8) of the transition densities sum_ia amps[i a] psi_i psi_a, amps (cnt, o v) */
int gdft_sym_lbls(const gdft_mol *m, const gdft_blas *bl, const double *occ, const double *virt, int64_t o, int64_t v,
    int64_t cnt, const double *amps, int nthreads, char (*labels)[8]) {
    GDFT_SPAN_FN("excited");
    samp_t s;
    int status = sample(m, bl, nthreads, &s);
    for (int64_t k = 0; k < cnt && !status; k++)
        snprintf(labels[k], 8, "?Sym");
    const gdft_mark rmk = gdft_arena_mark();
    double *po = NULL, *half = NULL, *rho = NULL;
    if (!status && s.nirr) {
        po = gdft_take((size_t)((o + v) * s.np) * sizeof(double));
        half = gdft_take((size_t)(o * s.np) * sizeof(double));
        rho = gdft_take_zeros((size_t)s.np * sizeof(double));
        if (!po || !half || !rho)
            status = -1;
    }
    if (po && half && rho) {
        const int64_t n = m->nao, np = s.np;
        /* orbital values (o + v, np) */
        bl->dgemm(101, 112, 111, o, np, n, 1.0, occ, o, s.phi, np, 0.0, po, np);
        bl->dgemm(101, 112, 111, v, np, n, 1.0, virt, v, s.phi, np, 0.0, po + o * np, np);
        for (int64_t k = 0; k < cnt; k++) {
            bl->dgemm(101, 111, 111, o, np, v, 1.0, amps + k * o * v, v, po + o * np, np, 0.0, half, np);
            for (int64_t p = 0; p < np; p++)
                rho[p] = 0.0;
            for (int64_t i = 0; i < o; i++)
                for (int64_t p = 0; p < np; p++)
                    rho[p] += po[i * np + p] * half[i * np + p];
            const int r = irrep_of(&s, rho);
            if (r >= 0)
                snprintf(labels[k], 8, "%s", s.names[r]);
        }
    }
    gdft_arena_free(rmk);
    free(s.phi);
    return status;
}
