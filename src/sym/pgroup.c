/* Point group detection and the standard orientation: the operations found among the candidate axes of chem, closed
 * under multiplication, classified, and used to place the principal axis along z. */
#include "../../include/gdft/gdft_chem.h"
#include "../../include/gdft/gdft_pg.h"
#include "../../include/gdft/gdft_trc.h"
#include "gdft/gdft_arena.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { PG_MAXOP = 120,
    PG_MAXAX = 512,
    PG_ORDER = 8 };
/* two operations or two directions are the same below this difference */
static const float PG_SAME = 1e-2f;

static const float PG_MASS[] = {
    0.0f,
    1.0078250f,
    4.0026033f,
    7.0160034f,
    9.0121831f,
    11.0093054f,
    12.0f,
    14.0030740f,
    15.9949146f,
    18.9984032f,
    19.9924402f,
    22.9897693f,
    23.9850417f,
    26.9815385f,
    27.9769265f,
    30.9737620f,
    31.9720712f,
    34.9688527f,
    39.9623831f,
    38.9637065f,
    39.9625909f,
    44.9559083f,
    47.9479420f,
    50.9439570f,
    51.9405062f,
    54.9380439f,
    55.9349363f,
    58.9331943f,
    57.9353424f,
    62.9295977f,
    63.9291420f,
    68.9255735f,
    73.9211778f,
    74.9215946f,
    79.9165218f,
    78.9183376f,
    83.9114977f,
    84.9117897f,
    87.9056125f,
    88.9058403f,
    89.9046977f,
    92.9063730f,
    97.9054048f,
    97.9072124f,
    101.9043441f,
    102.9054980f,
    105.9034804f,
    106.9050916f,
    113.9033651f,
    114.9038788f,
    119.9022016f,
    120.9038120f,
    129.9062227f,
    126.9044719f,
    131.9041551f,
};
enum { PG_NMASS = sizeof(PG_MASS) / sizeof(PG_MASS[0]) };

static const char *const ELEMENT[] = {
    "X",
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
    "Fr",
    "Ra",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
    "Am",
    "Cm",
    "Bk",
    "Cf",
    "Es",
    "Fm",
    "Md",
    "No",
    "Lr",
    "Rf",
    "Db",
    "Sg",
    "Bh",
    "Hs",
    "Mt",
    "Ds",
    "Rg",
    "Cn",
    "Nh",
    "Fl",
    "Mc",
    "Lv",
    "Ts",
    "Og",
};

const char *gdft_pg_symbol(int z) { return z > 0 && z < (int)(sizeof(ELEMENT) / sizeof(ELEMENT[0])) ? ELEMENT[z] : ""; }

float gdft_pg_mass(int z) { return z > 0 && z < PG_NMASS ? PG_MASS[z] : 0.0f; }

int gdft_pg_rotc(int natm, const int *z, const float *xyz, const gdft_blas *bl, float *ghz) {
    const gdft_mark mark = gdft_arena_mark();
    float *mass = gdft_take((size_t)natm * sizeof(float));
    if (!mass) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int a = 0; a < natm; a++)
        mass[a] = gdft_pg_mass(z[a]);
    float ctr[3], mom[3], axes[9];
    const int status = gdft_chem_iaxes(natm, xyz, mass, bl, ctr, mom, axes);
    gdft_arena_free(mark);
    if (status)
        return -1;
    /* h / (8 pi^2 u a0^2) in GHz */
    const float unit = 505379.008f / 0.28002852f * 1e-3f;
    for (int k = 0; k < 3; k++)
        ghz[k] = mom[k] > 1e-3f ? unit / mom[k] : 0.0f;
    return 0;
}

/* the molecule centered on its charge, and the operations found so far */
typedef struct {
    int natm, nops;
    const int *z;
    float tol, *xyz; /* (natm, 3) */
    int64_t *nums, *perm;
    float op[PG_MAXOP][9];
} mol_t;

static float dot3(const float *a, const float *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

static void cross3(const float *a, const float *b, float *c) {
    for (int k = 0; k < 3; k++)
        c[k] = a[(k + 1) % 3] * b[(k + 2) % 3] - a[(k + 2) % 3] * b[(k + 1) % 3];
}

/* distance of p from the line along the unit vector dir; the cross product keeps it accurate near the line */
static float off_dist(const float *p, const float *dir) {
    float c[3];
    cross3(p, dir, c);
    return sqrtf(dot3(c, c));
}

static int unit3(float *v) {
    const float len = sqrtf(dot3(v, v));
    if (len < 1e-4f)
        return 0;
    for (int k = 0; k < 3; k++)
        v[k] /= len;
    return 1;
}

/* rotation by angle about u, followed by the reflection through the plane normal to u when improper */
static void turn(const float *u, float angle, int improper, float *rot) {
    const float c = cosf(angle), s = sinf(angle);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            const int k = 3 - i - j;
            const float cross = i == j ? 0.0f : ((j - i + 3) % 3 == 1 ? -u[k] : u[k]);
            rot[3 * i + j] = c * (i == j) + s * cross + (1.0f - c) * u[i] * u[j];
        }
    if (!improper)
        return;
    float ref[9];
    memcpy(ref, rot, sizeof(ref));
    for (int j = 0; j < 3; j++) {
        float dot = 0.0f;
        for (int k = 0; k < 3; k++)
            dot += u[k] * ref[3 * k + j];
        for (int i = 0; i < 3; i++)
            rot[3 * i + j] = ref[3 * i + j] - 2.0f * u[i] * dot;
    }
}

static int has_op(const mol_t *m, const float *rot) {
    for (int o = 0; o < m->nops; o++) {
        float diff = 0.0f;
        for (int e = 0; e < 9; e++)
            diff = fmaxf(diff, fabsf(m->op[o][e] - rot[e]));
        if (diff < 10.0f * PG_SAME)
            return 1;
    }
    return 0;
}

static int maps(const mol_t *m, const float *rot) {
    return gdft_chem_mop(m->natm, m->xyz, m->nums, rot, m->tol, m->perm, NULL) == 1;
}

static void keep_op(mol_t *m, const float *rot) {
    if (m->nops < PG_MAXOP && !has_op(m, rot) && maps(m, rot))
        memcpy(m->op[m->nops++], rot, 9 * sizeof(float));
}

static void add_dir(float *dirs, int *ndir, float x, float y, float z) {
    float v[3] = { x, y, z };
    if (*ndir >= PG_MAXAX || !unit3(v))
        return;
    for (int k = 0; k < *ndir; k++)
        if (fabsf(dot3(v, dirs + 3 * k)) > 1.0f - PG_SAME * PG_SAME)
            return;
    memcpy(dirs + 3 * (*ndir)++, v, sizeof(v));
}

/* candidate axes of chem, plus the midpoints and differences of equivalent atom pairs */
static int find_ops(mol_t *m, const gdft_blas *bl) {
    const gdft_mark mark = gdft_arena_mark();
    float *dirs = gdft_take((size_t)(6 * PG_MAXAX) * sizeof(float));
    if (!dirs) {
        gdft_arena_free(mark);
        return -1;
    }
    int64_t nax = 0;
    gdft_chem_caxes(m->natm, m->xyz, bl, m->tol, PG_MAXAX, dirs, &nax);
    int ndir = (int)nax;
    for (int a = 0; a < m->natm; a++)
        for (int b = 0; b < a; b++) {
            const float *p = m->xyz + 3 * a, *q = m->xyz + 3 * b;
            if (m->z[a] != m->z[b] || fabsf(sqrtf(dot3(p, p)) - sqrtf(dot3(q, q))) > m->tol)
                continue;
            add_dir(dirs, &ndir, p[0] + q[0], p[1] + q[1], p[2] + q[2]);
            add_dir(dirs, &ndir, p[0] - q[0], p[1] - q[1], p[2] - q[2]);
        }
    const float eye[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 }, flip[9] = { -1, 0, 0, 0, -1, 0, 0, 0, -1 };
    float rot[9];
    m->nops = 0;
    keep_op(m, eye);
    keep_op(m, flip);
    for (int k = 0; k < ndir; k++) {
        const float *u = dirs + 3 * k;
        turn(u, 0.0f, 1, rot);
        keep_op(m, rot);
        for (int n = 2; n <= PG_ORDER; n++)
            for (int improper = 0; improper < 2; improper++) {
                turn(u, (float)(2.0 * M_PI) / (float)n, improper, rot);
                keep_op(m, rot);
            }
    }
    gdft_arena_free(mark);
    /* close under multiplication */
    for (int a = 0; a < m->nops; a++)
        for (int b = 0; b < m->nops; b++) {
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    rot[3 * i + j] = m->op[a][3 * i] * m->op[b][j] + m->op[a][3 * i + 1] * m->op[b][3 + j] + m->op[a][3 * i + 2] * m->op[b][6 + j];
            if (m->nops < PG_MAXOP && !has_op(m, rot))
                memcpy(m->op[m->nops++], rot, sizeof(rot));
        }
    return 0;
}

static float det3(const float *m) {
    return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
}

/* the symmetry elements: proper axes with their orders, mirror normals, and the largest improper order */
typedef struct {
    int nax, nmir, inv, sn;
    int order[64];
    float ax[64][3], mir[64][3];
} elems_t;

/* eigenvector of eigenvalue +-1 (sign) of an orthogonal matrix: the longest cross product of rows of m - sign */
static int fixed_dir(const float *m, float sign, float *v) {
    float rows[9], c[3], best = 0.0f;
    for (int e = 0; e < 9; e++)
        rows[e] = m[e] - (e % 4 == 0 ? sign : 0.0f);
    for (int a = 0; a < 3; a++) {
        cross3(rows + 3 * a, rows + 3 * ((a + 1) % 3), c);
        if (dot3(c, c) > best)
            best = dot3(c, c), memcpy(v, c, sizeof(c));
    }
    return best > 1e-6f && unit3(v);
}

static int same_dir(const float *a, const float *b) { return fabsf(dot3(a, b)) > 1.0f - PG_SAME; }

static void classify(const mol_t *m, elems_t *e) {
    memset(e, 0, sizeof(*e));
    for (int o = 0; o < m->nops; o++) {
        const float *r = m->op[o], det = det3(r), trace = r[0] + r[4] + r[8];
        float v[3] = { 0.0f };
        if (det < 0.0f && trace < -2.5f) {
            e->inv = 1;
        } else if (det < 0.0f && trace > 0.5f && fabsf(trace - 1.0f) < PG_SAME * 10.0f) {
            /* a mirror: its normal is the eigenvector of -1; take the longest column of 1 - r */
            float best = 0.0f;
            for (int j = 0; j < 3; j++) {
                const float c[3] = { (j == 0) - r[j], (j == 1) - r[3 + j], (j == 2) - r[6 + j] };
                if (dot3(c, c) > best)
                    best = dot3(c, c), memcpy(v, c, sizeof(c));
            }
            if (unit3(v) && e->nmir < 64)
                memcpy(e->mir[e->nmir++], v, sizeof(v));
        } else if (det < 0.0f) {
            const float angle = acosf(fmaxf(-1.0f, fminf(1.0f, 0.5f * (trace + 1.0f))));
            const int n = (int)lroundf((float)(2.0 * M_PI) / angle);
            if (n > e->sn)
                e->sn = n;
        } else if (trace < 2.9f) {
            const float angle = acosf(fmaxf(-1.0f, fminf(1.0f, 0.5f * (trace - 1.0f))));
            const int n = (int)lroundf((float)(2.0 * M_PI) / angle);
            if (angle > 3.0f) {
                /* a half turn is 2 n n^T - 1 */
                float best = 0.0f;
                for (int j = 0; j < 3; j++) {
                    const float c[3] = { (j == 0) + r[j], (j == 1) + r[3 + j], (j == 2) + r[6 + j] };
                    if (dot3(c, c) > best)
                        best = dot3(c, c), memcpy(v, c, sizeof(c));
                }
                if (!unit3(v))
                    continue;
            } else if (!fixed_dir(r, 1.0f, v)) {
                continue;
            }
            int k = 0;
            while (k < e->nax && !same_dir(v, e->ax[k]))
                k++;
            if (k == e->nax && e->nax < 64)
                memcpy(e->ax[e->nax++], v, sizeof(v)), e->order[k] = 1;
            if (k < e->nax && fabsf(angle * (float)n - (float)(2.0 * M_PI)) < 0.1f && n > e->order[k])
                e->order[k] = n;
        }
    }
}

/* number of atoms an element leaves in place */
static int count_on(const mol_t *m, const float *dir, int plane) {
    int cnt = 0;
    for (int a = 0; a < m->natm; a++) {
        const float *p = m->xyz + 3 * a, along = dot3(p, dir);
        cnt += plane ? fabsf(along) < m->tol : off_dist(p, dir) < m->tol;
    }
    return cnt;
}

/* name and principal direction of the group; returns the index of the principal axis or -1 */
static int name_grp(const mol_t *m, const elems_t *e, char *name) {
    int n = 1, nhigh = 0, principal = -1, most = -1;
    for (int k = 0; k < e->nax; k++) {
        if (e->order[k] > n)
            n = e->order[k];
        nhigh += e->order[k] >= 3;
    }
    if (nhigh >= 2) {
        snprintf(name, 8, "%s",
            n == 5        ? (e->inv ? "IH" : "I")
                : n == 4  ? (e->inv ? "OH" : "O")
                : e->inv  ? "TH"
                : e->nmir ? "TD"
                          : "T");
        return -1;
    }
    if (n == 1) {
        snprintf(name, 8, "%s", e->nmir ? "CS" : e->inv ? "CI"
                                                        : "C1");
        return -1;
    }
    /* among equal axes: the one with the largest improper rotation, then the one through most atoms */
    for (int k = 0; k < e->nax; k++) {
        if (e->order[k] != n)
            continue;
        float rot[9];
        turn(e->ax[k], (float)M_PI / (float)n, 1, rot);
        const int score = (has_op(m, rot) ? 100000 : 0) + count_on(m, e->ax[k], 0);
        if (score > most)
            most = score, principal = k;
    }
    const float *z = e->ax[principal];
    int nperp = 0, horiz = 0, vert = 0;
    for (int k = 0; k < e->nax; k++)
        nperp += k != principal && fabsf(dot3(e->ax[k], z)) < PG_SAME;
    for (int k = 0; k < e->nmir; k++) {
        horiz |= same_dir(e->mir[k], z);
        vert += fabsf(dot3(e->mir[k], z)) < PG_SAME;
    }
    const int tag = n % 100; /* the label holds two digits; no finite group here comes near */
    if (nperp >= n)
        snprintf(name, 8, "D%d%s", tag, horiz ? "H" : vert ? "D"
                                                           : "");
    else if (horiz)
        snprintf(name, 8, "C%dH", tag);
    else if (vert)
        snprintf(name, 8, "C%dV", tag);
    else if (e->sn == 2 * n)
        snprintf(name, 8, "S%d", (2 * n) % 100);
    else
        snprintf(name, 8, "C%d", tag);
    return principal;
}

/* first atom further than tol from the axis dir */
static int off_axis(const mol_t *m, const float *dir) {
    for (int a = 0; a < m->natm; a++) {
        const float *p = m->xyz + 3 * a;
        if (off_dist(p, dir) > m->tol)
            return a;
    }
    return -1;
}

/* rows of rot are the standard x, y and z */
static void frame_rows(float *rot, const float *z, const float *y) {
    float *rx = rot, *ry = rot + 3, *rz = rot + 6;
    memcpy(rz, z, 3 * sizeof(float));
    const float along = dot3(y, z);
    for (int k = 0; k < 3; k++)
        ry[k] = y[k] - along * z[k];
    if (!unit3(ry)) {
        const float other[3] = { fabsf(z[0]) < 0.8f ? 1.0f : 0.0f, fabsf(z[0]) < 0.8f ? 0.0f : 1.0f, 0.0f };
        const float proj = dot3(other, z);
        for (int k = 0; k < 3; k++)
            ry[k] = other[k] - proj * z[k];
        unit3(ry);
    }
    cross3(ry, rz, rx);
}

/* C1 and Ci: axes of the charge-weighted inertia by ascending moment, signs giving y and z positive third moments */
static int inertial_frame(const mol_t *m, const gdft_blas *bl, float *rot) {
    const gdft_mark mark = gdft_arena_mark();
    float *w = gdft_take((size_t)m->natm * sizeof(float));
    if (!w) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int a = 0; a < m->natm; a++)
        w[a] = (float)m->z[a];
    float ctr[3], mom[3], axes[9];
    const int status = gdft_chem_iaxes(m->natm, m->xyz, w, bl, ctr, mom, axes);
    gdft_arena_free(mark);
    if (status)
        return -1;
    float y[3], z[3];
    memcpy(y, axes + 3, sizeof(y)), memcpy(z, axes + 6, sizeof(z));
    float *dirs[2] = { y, z };
    for (int d = 0; d < 2; d++) {
        float third = 0.0f;
        int first = 0;
        for (int a = 0; a < m->natm; a++) {
            const float along = dot3(m->xyz + 3 * a, dirs[d]);
            third += (float)m->z[a] * along * along * along;
            if (!first && fabsf(along) > m->tol)
                first = along > 0.0f ? 1 : -1;
        }
        if (fabsf(third) > 1e-3f ? third < 0.0f : first < 0)
            for (int k = 0; k < 3; k++)
                dirs[d][k] = -dirs[d][k];
    }
    cross3(y, z, rot);
    memcpy(rot + 3, y, sizeof(y)), memcpy(rot + 6, z, sizeof(z));
    return 0;
}

static int orient(const mol_t *m, const gdft_blas *bl, const elems_t *e, int principal, gdft_pg *pg) {
    float z[3] = { 0.0f, 0.0f, 1.0f }, y[3] = { 0.0f, 1.0f, 0.0f };
    int first_x = 0; /* the first off-axis atom goes to +x rather than +y */
    if (!strcmp(pg->name, "C1") || !strcmp(pg->name, "CI"))
        return inertial_frame(m, bl, pg->rot);
    if (pg->linear) {
        for (int a = 0; a < m->natm; a++)
            if (dot3(m->xyz + 3 * a, m->xyz + 3 * a) > m->tol * m->tol) {
                memcpy(z, m->xyz + 3 * a, sizeof(z));
                break;
            }
        unit3(z);
        frame_rows(pg->rot, z, y);
        return 0;
    }
    if (principal < 0 && strcmp(pg->name, "CS")) {
        /* cubic groups: three perpendicular axes of the highest even order become x, y and z */
        int pick = -1, other = -1;
        for (int k = 0; k < e->nax; k++)
            if ((e->order[k] == 4 || e->order[k] == 2) && (pick < 0 || e->order[k] > e->order[pick]))
                pick = k;
        for (int k = 0; k < e->nax && pick >= 0; k++)
            if (e->order[k] == e->order[pick] && fabsf(dot3(e->ax[k], e->ax[pick])) < PG_SAME)
                other = k;
        if (pick >= 0 && other >= 0)
            frame_rows(pg->rot, e->ax[pick], e->ax[other]);
        else
            frame_rows(pg->rot, z, y);
        return 0;
    }
    memcpy(z, principal < 0 ? e->mir[0] : e->ax[principal], sizeof(z));
    const int lead = off_axis(m, z);
    if (lead >= 0) {
        /* a mirror or a perpendicular axis through an atom sets y; without one the first off-axis atom does */
        int found = 0;
        for (int a = lead; a < m->natm && !found; a++) {
            const float *p = m->xyz + 3 * a;
            float rad[3];
            const float along = dot3(p, z);
            for (int k = 0; k < 3; k++)
                rad[k] = p[k] - along * z[k];
            if (!unit3(rad))
                continue;
            for (int k = 0; k < e->nmir && !found && principal >= 0; k++)
                found = fabsf(dot3(e->mir[k], z)) < PG_SAME && fabsf(dot3(e->mir[k], rad)) < PG_SAME;
            for (int k = 0; k < e->nax && !found && principal >= 0; k++)
                found = k != principal && same_dir(e->ax[k], rad);
            if (found)
                memcpy(y, rad, sizeof(y));
        }
        if (!found) {
            const float *p = m->xyz + 3 * lead;
            const float along = dot3(p, z);
            for (int k = 0; k < 3; k++)
                y[k] = p[k] - along * z[k];
            first_x = principal >= 0;
        }
        unit3(y);
    }
    /* the first atom out of the xy plane has positive z */
    for (int a = 0; a < m->natm; a++) {
        const float along = dot3(m->xyz + 3 * a, z);
        if (fabsf(along) <= m->tol)
            continue;
        if (along < 0.0f)
            for (int k = 0; k < 3; k++)
                z[k] = -z[k];
        break;
    }
    if (first_x) {
        float x[3];
        memcpy(x, y, sizeof(x));
        cross3(z, x, y);
    }
    frame_rows(pg->rot, z, y);
    /* a planar molecule leaves the sign of z free: the first atom off the yz plane has positive x */
    for (int a = 0; a < m->natm; a++)
        if (fabsf(dot3(m->xyz + 3 * a, pg->rot + 6)) > m->tol)
            return 0;
    for (int a = 0; a < m->natm; a++) {
        const float along = dot3(m->xyz + 3 * a, pg->rot);
        if (fabsf(along) <= m->tol)
            continue;
        if (along < 0.0f)
            for (int k = 0; k < 3; k++)
                pg->rot[k] = -pg->rot[k], pg->rot[6 + k] = -pg->rot[6 + k];
        break;
    }
    return 0;
}

/* name of an abelian group from its operations given as axis signs */
static const char *abel_name(const int (*op)[3], int nop) {
    int rot = 0, mir = 0, inv = 0;
    for (int o = 0; o < nop; o++) {
        const int minus = (op[o][0] < 0) + (op[o][1] < 0) + (op[o][2] < 0);
        mir += minus == 1, rot += minus == 2, inv += minus == 3;
    }
    if (nop == 8)
        return "D2H";
    if (nop == 4)
        return rot == 3 ? "D2" : inv ? "C2H"
                                     : "C2V";
    if (nop == 2)
        return rot ? "C2" : mir ? "CS"
                                : "CI";
    return "C1";
}

/* orbits of the atoms under the operations in a bit set of the abelian group */
static int count_orbits(const mol_t *m, const gdft_pg *pg, const float (*std)[9], int set, int *label) {
    for (int a = 0; a < m->natm; a++)
        label[a] = a;
    for (int pass = 0; pass < 3; pass++)
        for (int o = 0; o < pg->nabel; o++) {
            if (!(set >> o & 1) || !maps(m, std[o]))
                continue;
            for (int a = 0; a < m->natm; a++) {
                const int b = (int)m->perm[a], low = label[a] < label[b] ? label[a] : label[b];
                label[a] = label[b] = low;
            }
        }
    int cnt = 0;
    for (int a = 0; a < m->natm; a++)
        cnt += label[a] == a;
    return cnt;
}

/* the abelian subgroup diagonal in the standard frame, and its smallest subgroup with the same atom orbits */
static int subgroups(const mol_t *m, gdft_pg *pg) {
    float std[GDFT_PG_ABEL][9];
    pg->nabel = 0;
    for (int s = 0; s < 8; s++) {
        const int sign[3] = { s & 1 ? -1 : 1, s & 2 ? -1 : 1, s & 4 ? -1 : 1 };
        float rot[9];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                float val = 0.0f;
                for (int k = 0; k < 3; k++)
                    val += (float)sign[k] * pg->rot[3 * k + i] * pg->rot[3 * k + j];
                rot[3 * i + j] = val;
            }
        if (!maps(m, rot))
            continue;
        memcpy(std[pg->nabel], rot, sizeof(rot));
        memcpy(pg->aop[pg->nabel++], sign, sizeof(sign));
    }
    snprintf(pg->abel, sizeof(pg->abel), "%s", abel_name((const int (*)[3])pg->aop, pg->nabel));
    const gdft_mark mark = gdft_arena_mark();
    int *label = gdft_take((size_t)m->natm * sizeof(int));
    if (!label) {
        gdft_arena_free(mark);
        return -1;
    }
    const int all = (1 << pg->nabel) - 1, want = count_orbits(m, pg, (const float (*)[9])std, all, label);
    int best = all, size = pg->nabel, turns = 0;
    for (int set = 1; set <= all; set += 2) {
        int closed = 1, cnt = 0, rots = 0, ops[GDFT_PG_ABEL][3];
        for (int a = 0; a < pg->nabel && closed; a++) {
            if (!(set >> a & 1))
                continue;
            memcpy(ops[cnt++], pg->aop[a], sizeof(ops[0]));
            rots += (pg->aop[a][0] < 0) + (pg->aop[a][1] < 0) + (pg->aop[a][2] < 0) == 2;
            for (int b = 0; b < pg->nabel && closed; b++) {
                if (!(set >> b & 1))
                    continue;
                int c = 0;
                while (c < pg->nabel && !(pg->aop[c][0] == pg->aop[a][0] * pg->aop[b][0] && pg->aop[c][1] == pg->aop[a][1] * pg->aop[b][1] && pg->aop[c][2] == pg->aop[a][2] * pg->aop[b][2]))
                    c++;
                closed = c < pg->nabel && (set >> c & 1);
            }
        }
        /* among equally small subgroups the one with more rotations */
        if (!closed || cnt > size || (cnt == size && rots <= turns))
            continue;
        if (count_orbits(m, pg, (const float (*)[9])std, set, label) != want)
            continue;
        best = set, size = cnt, turns = rots;
    }
    int ops[GDFT_PG_ABEL][3], cnt = 0;
    for (int a = 0; a < pg->nabel; a++)
        if (best >> a & 1)
            memcpy(ops[cnt++], pg->aop[a], sizeof(ops[0]));
    pg->nconc = cnt;
    snprintf(pg->conc, sizeof(pg->conc), "%s", abel_name((const int (*)[3])ops, cnt));
    gdft_arena_free(mark);
    return 0;
}

/* totally symmetric part of the 3N displacements without translations and rotations */
static int sym_dof(const mol_t *m) {
    float sum = 0.0f;
    for (int o = 0; o < m->nops; o++) {
        const float *r = m->op[o], trace = r[0] + r[4] + r[8];
        if (!maps(m, r))
            continue;
        int fixed = 0;
        for (int a = 0; a < m->natm; a++)
            fixed += m->perm[a] == a;
        sum += trace * ((float)fixed - 1.0f - det3(r));
    }
    return (int)lroundf(sum / (float)m->nops);
}

/* "C2H6" of the atoms marked in take */
static void formula(const mol_t *m, const char *take, char *out, size_t cap) {
    int cnt[PG_NMASS] = { 0 }, has_c = 0;
    for (int a = 0; a < m->natm; a++)
        if (take[a] && m->z[a] < PG_NMASS)
            cnt[m->z[a]]++, has_c |= m->z[a] == 6;
    size_t at = 0;
    out[0] = '\0';
    int order[PG_NMASS], n = 0;
    if (has_c)
        order[n++] = 6, order[n++] = 1;
    /* the other elements alphabetically */
    for (int used = n;; used++) {
        int best = 0;
        for (int z = 1; z < PG_NMASS; z++) {
            if (has_c && (z == 6 || z == 1))
                continue;
            if (n > (has_c ? 2 : 0) && strcmp(ELEMENT[z], ELEMENT[order[n - 1]]) <= 0)
                continue;
            if (!best || strcmp(ELEMENT[z], ELEMENT[best]) < 0)
                best = z;
        }
        if (!best)
            break;
        order[n++] = best;
    }
    for (int k = 0; k < n && at < cap; k++) {
        const int z = order[k];
        if (!cnt[z])
            continue;
        at += (size_t)snprintf(out + at, cap - at, "%s", ELEMENT[z]);
        if (cnt[z] > 1 && at < cap)
            at += (size_t)snprintf(out + at, cap - at, "%d", cnt[z]);
    }
}

/* the atoms of one axis: "C.C" for a pair exchanged by inversion */
static void axis_text(const mol_t *m, const char *take, char *out, size_t cap) {
    int a = -1, b = -1, cnt = 0;
    for (int i = 0; i < m->natm; i++)
        if (take[i])
            b = a, a = i, cnt++;
    int pair = cnt == 2 && m->z[a] == m->z[b];
    for (int k = 0; k < 3 && pair; k++)
        pair = fabsf(m->xyz[3 * a + k] + m->xyz[3 * b + k]) < m->tol;
    if (pair)
        snprintf(out, cap, "%s.%s", ELEMENT[m->z[a]], ELEMENT[m->z[a]]);
    else
        formula(m, take, out, cap);
}

/* appends "label(formula)" for the not yet assigned atoms an element holds */
static void frame_part(const mol_t *m, char *done, const float *dir, int kind, const char *label, char *out,
    size_t cap, char *take) {
    int cnt = 0;
    for (int a = 0; a < m->natm; a++) {
        const float *p = m->xyz + 3 * a, along = dir ? dot3(p, dir) : 0.0f;
        const int on = kind == 0 ? sqrtf(dot3(p, p)) < m->tol
            : kind == 1          ? off_dist(p, dir) < m->tol
            : kind == 2          ? fabsf(along) < m->tol
                                 : 1;
        take[a] = on && !done[a];
        done[a] |= take[a];
        cnt += take[a];
    }
    if (!cnt)
        return;
    char text[64];
    if (kind == 1)
        axis_text(m, take, text, sizeof(text));
    else
        formula(m, take, text, sizeof(text));
    const size_t at = strlen(out);
    snprintf(out + at, cap - at, "%s%s(%s)", at && out[at - 1] != '[' ? "," : "", label, text);
}

static void frame_grp(const mol_t *m, const elems_t *e, int principal, gdft_pg *pg) {
    const gdft_mark mark = gdft_arena_mark();
    char *done = gdft_take_zeros((size_t)m->natm), *take = gdft_take_zeros((size_t)m->natm), label[32];
    if (!done || !take) {
        gdft_arena_free(mark);
        return;
    }
    char *out = pg->frame;
    const size_t cap = sizeof(pg->frame);
    snprintf(out, cap, "%s[", pg->name);
    const float *z = pg->rot + 6;
    if (pg->linear) {
        frame_part(m, done, NULL, 0, "O", out, cap, take);
        frame_part(m, done, z, 1, "C*", out, cap, take);
    } else {
        if (pg->nop > 1 && strcmp(pg->name, "CS") && strcmp(pg->name, "CI"))
            frame_part(m, done, NULL, 0, "O", out, cap, take);
        if (principal >= 0) {
            snprintf(label, sizeof(label), "C%d", e->order[principal]);
            frame_part(m, done, e->ax[principal], 1, label, out, cap, take);
            /* perpendicular axes of order two through unassigned atoms, written as count and atoms of one */
            int naxis = 0;
            char text[64] = "";
            for (int k = 0; k < e->nax; k++) {
                if (k == principal || fabsf(dot3(e->ax[k], z)) > PG_SAME)
                    continue;
                int cnt = 0;
                for (int a = 0; a < m->natm; a++) {
                    const float *p = m->xyz + 3 * a;
                    take[a] = !done[a] && off_dist(p, e->ax[k]) < m->tol;
                    cnt += take[a];
                }
                if (!cnt)
                    continue;
                if (!naxis)
                    axis_text(m, take, text, sizeof(text));
                for (int a = 0; a < m->natm; a++)
                    done[a] |= take[a];
                naxis++;
            }
            if (naxis) {
                const size_t at = strlen(out);
                snprintf(out + at, cap - at, "%s%dC2%s(%s)", out[at - 1] != '[' ? "," : "", naxis,
                    e->order[principal] % 2 ? "" : "'", text);
            }
        }
        for (int k = 0; k < e->nmir; k++) {
            const int vert = principal >= 0 && fabsf(dot3(e->mir[k], z)) < PG_SAME;
            frame_part(m, done, e->mir[k], 2, principal < 0 ? "SG" : vert ? "SGV"
                                                                          : "SGH",
                out, cap, take);
        }
        frame_part(m, done, NULL, 3, "X", out, cap, take);
    }
    const size_t at = strlen(out);
    snprintf(out + at, cap - at, "]");
    gdft_arena_free(mark);
}

int gdft_pg_find(int natm, const int *z, const float *xyz, const gdft_blas *bl, float tol, gdft_pg *pg) {
    GDFT_SPAN_FN("chem");
    memset(pg, 0, sizeof(*pg));
    if (natm <= 0)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    mol_t *m = gdft_take_zeros(sizeof(*m));
    elems_t *e = gdft_take_zeros(sizeof(*e));
    float *own = gdft_take((size_t)(3 * natm) * sizeof(float));
    int64_t *nums = gdft_take((size_t)(2 * natm) * sizeof(int64_t));
    int status = !m || !e || !own || !nums ? -1 : 0;
    if (!status) {
        m->natm = natm, m->z = z, m->tol = tol, m->xyz = own, m->nums = nums, m->perm = nums + natm;
        float total = 0.0f;
        for (int a = 0; a < natm; a++) {
            total += (float)z[a];
            for (int k = 0; k < 3; k++)
                pg->ctr[k] += (float)z[a] * xyz[3 * a + k];
        }
        for (int k = 0; k < 3; k++)
            pg->ctr[k] /= total;
        float far[3] = { 0.0f, 0.0f, 0.0f };
        for (int a = 0; a < natm; a++) {
            nums[a] = z[a];
            for (int k = 0; k < 3; k++)
                own[3 * a + k] = xyz[3 * a + k] - pg->ctr[k];
            if (dot3(own + 3 * a, own + 3 * a) > dot3(far, far))
                memcpy(far, own + 3 * a, sizeof(far));
        }
        pg->linear = natm > 1 && unit3(far);
        for (int a = 0; a < natm && pg->linear; a++) {
            pg->linear = off_dist(own + 3 * a, far) < tol;
        }
        int principal = -1;
        if (natm == 1) {
            snprintf(pg->name, sizeof(pg->name), "OH");
            pg->nop = 48;
        } else if (pg->linear) {
            const float flip[9] = { -1, 0, 0, 0, -1, 0, 0, 0, -1 };
            const int both = maps(m, flip);
            snprintf(pg->name, sizeof(pg->name), "%s", both ? "D*H" : "C*V");
            pg->nop = both ? 8 : 4;
        } else {
            status = find_ops(m, bl);
            if (!status) {
                classify(m, e);
                principal = name_grp(m, e, pg->name);
                pg->nop = m->nops;
            }
        }
        if (!status)
            status = orient(m, bl, e, principal, pg);
        if (!status)
            status = subgroups(m, pg);
        if (!status) {
            if (pg->linear || natm == 1) {
                /* the finite subgroup counts the same invariant displacements */
                m->nops = 0;
                for (int o = 0; o < pg->nabel; o++) {
                    float *r = m->op[m->nops++];
                    for (int i = 0; i < 3; i++)
                        for (int j = 0; j < 3; j++) {
                            float val = 0.0f;
                            for (int k = 0; k < 3; k++)
                                val += (float)pg->aop[o][k] * pg->rot[3 * k + i] * pg->rot[3 * k + j];
                            r[3 * i + j] = val;
                        }
                }
            }
            pg->dof = natm == 1 ? 0 : sym_dof(m);
            frame_grp(m, e, principal, pg);
        }
    }
    gdft_arena_free(mark);
    return status;
}

int gdft_pg_irreps(const gdft_pg *pg, char name[GDFT_PG_ABEL][4], int chi[GDFT_PG_ABEL][GDFT_PG_ABEL]) {
    /* every irrep is the restriction of a monomial, given as the powers of x, y and z in its bits */
    const int n = pg->nabel;
    /* the axis a single rotation or mirror singles out */
    int axis = 2;
    for (int o = 0; o < n; o++) {
        const int *s = pg->aop[o], minus = (s[0] < 0) + (s[1] < 0) + (s[2] < 0);
        if ((minus == 2 && strcmp(pg->abel, "D2") && strcmp(pg->abel, "D2H")) || (minus == 1 && !strcmp(pg->abel, "CS")))
            for (int k = 0; k < 3; k++)
                if (minus == 2 ? s[k] > 0 : s[k] < 0)
                    axis = k;
    }
    const int a = 1 << axis, b = 1 << (axis + 1) % 3, c = 1 << (axis + 2) % 3;
    static const char *const D2H[8] = { "AG", "B1G", "B2G", "B3G", "AU", "B1U", "B2U", "B3U" };
    static const int D2H_MON[8] = { 0, 3, 5, 6, 7, 4, 2, 1 };
    static const char *const D2[4] = { "A", "B1", "B2", "B3" };
    static const int D2_MON[4] = { 0, 4, 2, 1 };
    static const char *const C2V[4] = { "A1", "A2", "B1", "B2" };
    static const char *const C2H[4] = { "AG", "BG", "AU", "BU" };
    const char *names[8] = { "A" };
    int mon[8] = { 0 };
    if (!strcmp(pg->abel, "D2H")) {
        for (int k = 0; k < 8; k++)
            names[k] = D2H[k], mon[k] = D2H_MON[k];
    } else if (!strcmp(pg->abel, "D2")) {
        for (int k = 0; k < 4; k++)
            names[k] = D2[k], mon[k] = D2_MON[k];
    } else if (!strcmp(pg->abel, "C2V")) {
        const int pick[4] = { 0, b | c, b, c };
        for (int k = 0; k < 4; k++)
            names[k] = C2V[k], mon[k] = pick[k];
    } else if (!strcmp(pg->abel, "C2H")) {
        const int pick[4] = { 0, a | b, a, b };
        for (int k = 0; k < 4; k++)
            names[k] = C2H[k], mon[k] = pick[k];
    } else if (!strcmp(pg->abel, "CS")) {
        names[0] = "A'", names[1] = "A\"", mon[1] = a;
    } else if (!strcmp(pg->abel, "CI")) {
        names[0] = "AG", names[1] = "AU", mon[1] = 7;
    } else if (!strcmp(pg->abel, "C2")) {
        names[1] = "B", mon[1] = b;
    }
    for (int r = 0; r < n; r++) {
        snprintf(name[r], 4, "%s", names[r]);
        for (int o = 0; o < n; o++) {
            int sign = 1;
            for (int k = 0; k < 3; k++)
                if (mon[r] >> k & 1)
                    sign *= pg->aop[o][k];
            chi[r][o] = sign;
        }
    }
    return n;
}

/* trace of a sign operation over the monomials of degree l */
static int cart_trace(int l, const int *sign) {
    int sum = 0;
    for (int i = 0; i <= l; i++)
        for (int j = 0; i + j <= l; j++)
            sum += (i & 1 ? sign[0] : 1) * (j & 1 ? sign[1] : 1) * ((l - i - j) & 1 ? sign[2] : 1);
    return sum;
}

int gdft_pg_adapt(const gdft_pg *pg, int natm, const int *z, const float *std, float tol, int nsh, const int *sh_atom,
    const int *sh_l, const int *sh_nctr, int cart, int cnt[GDFT_PG_ABEL]) {
    char name[GDFT_PG_ABEL][4];
    int chi[GDFT_PG_ABEL][GDFT_PG_ABEL], trace[GDFT_PG_ABEL] = { 0 };
    const int n = gdft_pg_irreps(pg, name, chi);
    const gdft_mark mark = gdft_arena_mark();
    char *fixed = gdft_take((size_t)natm);
    if (!fixed) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int o = 0; o < n; o++) {
        /* atoms the operation leaves in place */
        for (int a = 0; a < natm; a++) {
            float diff = 0.0f;
            for (int k = 0; k < 3; k++)
                diff += fabsf((float)(pg->aop[o][k] - 1) * std[3 * a + k]);
            fixed[a] = diff < 4.0f * tol && z[a] > 0;
        }
        for (int s = 0; s < nsh; s++) {
            if (!fixed[sh_atom[s]])
                continue;
            const int l = sh_l[s];
            trace[o] += sh_nctr[s] * (cart_trace(l, pg->aop[o]) - (!cart && l > 1 ? cart_trace(l - 2, pg->aop[o]) : 0));
        }
    }
    for (int r = 0; r < GDFT_PG_ABEL; r++) {
        int sum = 0;
        for (int o = 0; r < n && o < n; o++)
            sum += chi[r][o] * trace[o];
        cnt[r] = n ? sum / n : 0;
    }
    gdft_arena_free(mark);
    return 0;
}

static void *pg_alloc64(size_t bytes) {
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes ? bytes : 64))
        return NULL;
    return p;
}

void gdft_pg_orbits_free(gdft_pg_orb *o) {
    if (!o)
        return;
    free(o->u_map), free(o->rep_atm), free(o->atm_orbit), free(o->atm_g), free(o->perm), free(o->r_mat);
    memset(o, 0, sizeof(*o));
}

int gdft_pg_orbits(int natm, const int *z, const float *xyz, const gdft_blas *bl, float tol, gdft_pg_orb *o) {
    memset(o, 0, sizeof(*o));
    gdft_pg pg;
    int ok = gdft_pg_find(natm, z, xyz, bl, tol, &pg) == 0 && pg.nabel > 1;
    int nabel = ok ? pg.nabel : 1;
    int *perm = pg_alloc64((size_t)(nabel * natm) * sizeof(int));
    float *r_mat = pg_alloc64((size_t)(nabel * 9) * sizeof(float));
    int *orb = pg_alloc64((size_t)natm * sizeof(int));
    int *atm_g = pg_alloc64((size_t)natm * sizeof(int));
    int *rep_atm = pg_alloc64((size_t)natm * sizeof(int));
    if (!perm || !r_mat || !orb || !atm_g || !rep_atm) {
        free(perm), free(r_mat), free(orb), free(atm_g), free(rep_atm);
        return -1;
    }
    if (ok) {
        const gdft_mark smark = gdft_arena_mark();
        float *std = gdft_take((size_t)(3 * natm) * sizeof(float));
        if (!std)
            ok = 0;
        else {
            for (int A = 0; A < natm; A++) {
                float dx[3] = { xyz[3 * A] - pg.ctr[0], xyz[3 * A + 1] - pg.ctr[1], xyz[3 * A + 2] - pg.ctr[2] };
                for (int i = 0; i < 3; i++)
                    std[3 * A + i] = pg.rot[3 * i] * dx[0] + pg.rot[3 * i + 1] * dx[1] + pg.rot[3 * i + 2] * dx[2];
            }
            for (int g = 0; g < nabel && ok; g++) {
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) {
                        float s = 0.0f;
                        for (int k = 0; k < 3; k++)
                            s += pg.rot[3 * k + i] * (float)pg.aop[g][k] * pg.rot[3 * k + j];
                        r_mat[g * 9 + 3 * i + j] = s;
                    }
                for (int A = 0; A < natm && ok; A++) {
                    int hit = -1;
                    float best = 4.0f * tol;
                    for (int B = 0; B < natm; B++) {
                        if (z[B] != z[A])
                            continue;
                        float d2 = 0.0f;
                        for (int k = 0; k < 3; k++) {
                            float df = std[3 * B + k] - (float)pg.aop[g][k] * std[3 * A + k];
                            d2 += df * df;
                        }
                        if (d2 < best * best) {
                            best = sqrtf(d2);
                            hit = B;
                        }
                    }
                    if (hit < 0)
                        ok = 0;
                    perm[g * natm + A] = hit;
                }
            }
        }
        gdft_arena_free(smark);
    }
    if (!ok) {
        nabel = 1;
        for (int A = 0; A < natm; A++)
            perm[A] = A;
        memset(r_mat, 0, 9 * sizeof(float));
        r_mat[0] = r_mat[4] = r_mat[8] = 1.0f;
    }
    for (int A = 0; A < natm; A++)
        orb[A] = -1;
    int64_t nu = 0;
    for (int A = 0; A < natm; A++) {
        if (orb[A] >= 0)
            continue;
        rep_atm[nu] = A;
        for (int g = 0; g < nabel; g++) {
            int B = perm[g * natm + A];
            if (orb[B] < 0) {
                orb[B] = (int)nu;
                atm_g[B] = g;
            }
        }
        nu++;
    }
    int *u_map = pg_alloc64((size_t)(3 * nu) * sizeof(int));
    if (!u_map) {
        free(perm), free(r_mat), free(orb), free(atm_g), free(rep_atm);
        return -1;
    }
    for (int64_t u = 0; u < nu; u++)
        for (int k = 0; k < 3; k++)
            u_map[3 * u + k] = 3 * rep_atm[u] + k;
    o->natm = natm, o->nabel = nabel, o->nu = nu, o->nx_u = 3 * nu;
    o->u_map = u_map, o->rep_atm = rep_atm, o->atm_orbit = orb, o->atm_g = atm_g, o->perm = perm, o->r_mat = r_mat;
    return 0;
}
