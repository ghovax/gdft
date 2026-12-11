/* Point group detection and the standard orientation: the operations found among the candidate axes of chem, closed
 * under multiplication, classified, and used to place the principal axis along z. */
#include "../../include/gdft/gdft_chem.h"
#include "../../include/gdft/gdft_pg.h"
#include "../../include/gdft/gdft_linalg.h"
#include "../../include/gdft/gdft_runtime.h"
#include "../../include/gdft/gdft_trc.h"
#include "gdft/gdft_arena.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { PG_MAXOP = 120,
    PG_MAXAX = 2048,
    PG_ORDER = 8 };
/* two operations or two directions are the same below this difference */
static const double PG_SAME = 1e-2;

static const double PG_MASS[] = {
    0.0,
    1.0078250,
    4.0026033,
    7.0160034,
    9.0121831,
    11.0093054,
    12.0,
    14.0030740,
    15.9949146,
    18.9984032,
    19.9924402,
    22.9897693,
    23.9850417,
    26.9815385,
    27.9769265,
    30.9737620,
    31.9720712,
    34.9688527,
    39.9623831,
    38.9637065,
    39.9625909,
    44.9559083,
    47.9479420,
    50.9439570,
    51.9405062,
    54.9380439,
    55.9349363,
    58.9331943,
    57.9353424,
    62.9295977,
    63.9291420,
    68.9255735,
    73.9211778,
    74.9215946,
    79.9165218,
    78.9183376,
    83.9114977,
    84.9117897,
    87.9056125,
    88.9058403,
    89.9046977,
    92.9063730,
    97.9054048,
    97.9072124,
    101.9043441,
    102.9054980,
    105.9034804,
    106.9050916,
    113.9033651,
    114.9038788,
    119.9022016,
    120.9038120,
    129.9062227,
    126.9044719,
    131.9041551,
    132.9054520,
    137.9052470,
    138.9063563,
    139.9054431,
    140.9076576,
    141.9077290,
    144.9127559,
    151.9197397,
    152.9212380,
    157.9241123,
    158.9253547,
    163.9291819,
    164.9303288,
    165.9302995,
    168.9342179,
    173.9388664,
    174.9407752,
    179.9465570,
    180.9479958,
    183.9509309,
    186.9557501,
    191.9614807,
    192.9629216,
    194.9647917,
    196.9665687,
    201.9706430,
    204.9744275,
    207.9766521,
    208.9803987,
    208.9824304,
    209.9871480,
    222.0175777,
    223.0197359,
    226.0254098,
    227.0277521,
    232.0380553,
    231.0358840,
    238.0507882,
    237.0481734,
    244.0642040,
    243.0613811,
    247.0703540,
    247.0703070,
    251.0795870,
    252.0829800,
    257.0951050,
    258.0984310,
    259.1010300,
    262.1096100,
    267.1217900,
    268.1256700,
    269.1286300,
    270.1333600,
    277.1519000,
    278.1563100,
    281.1645100,
    282.1691200,
    285.1771200,
    286.1822100,
    289.1904200,
    290.1959800,
    293.2044900,
    294.2104600,
    294.2139200,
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

static double pg_species_weight(int z) { return z > 0 ? (double)z : (z < 0 ? (double)(-z) : 1.0); }
double gdft_pg_mass(int z) { return z > 0 && z < PG_NMASS ? PG_MASS[z] : 0.0; }

int gdft_pg_rotc(int natm, const int *z, const double *xyz, const gdft_blas *bl, double *ghz) {
    const gdft_mark mark = gdft_arena_mark();
    double *mass = gdft_take((size_t)natm * sizeof(double));
    if (!mass) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int a = 0; a < natm; a++)
        mass[a] = gdft_pg_mass(z[a]);
    double ctr[3], mom[3], axes[9];
    const int status = gdft_chem_iaxes(natm, xyz, mass, bl, ctr, mom, axes);
    gdft_arena_free(mark);
    if (status)
        return -1;
    /* h / (8 pi^2 u a0^2) in GHz */
    const double unit = 505379.008 / 0.28002852 * 1e-3;
    for (int k = 0; k < 3; k++)
        ghz[k] = mom[k] > 1e-3 ? unit / mom[k] : 0.0;
    return 0;
}

/* the molecule centered on its charge, and the operations found so far */
typedef struct {
    int natm, nops, nbuck;
    const int *z;
    double tol, inv_cw, *xyz; /* (natm, 3) */
    int64_t *nums, *perm;
    int *head, *next;
    int64_t *cx, *cy, *cz;
    double op[PG_MAXOP][9];
} mol_t;

static double dot3(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

static void cross3(const double *a, const double *b, double *c) {
    for (int k = 0; k < 3; k++)
        c[k] = a[(k + 1) % 3] * b[(k + 2) % 3] - a[(k + 2) % 3] * b[(k + 1) % 3];
}

/* distance of p from the line along the unit vector dir; the cross product keeps it accurate near the line */
static double off_dist(const double *p, const double *dir) {
    double c[3];
    cross3(p, dir, c);
    return sqrt(dot3(c, c));
}

static int unit3(double *v) {
    const double len = sqrt(dot3(v, v));
    if (len < 1e-4)
        return 0;
    for (int k = 0; k < 3; k++)
        v[k] /= len;
    return 1;
}

/* rotation by angle about u, followed by the reflection through the plane normal to u when improper */
static void turn(const double *u, double angle, int improper, double *rot) {
    const double c = cos(angle), s = sin(angle);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            const int k = 3 - i - j;
            const double cross = i == j ? 0.0 : ((j - i + 3) % 3 == 1 ? -u[k] : u[k]);
            rot[3 * i + j] = c * (i == j) + s * cross + (1.0 - c) * u[i] * u[j];
        }
    if (!improper)
        return;
    double ref[9];
    memcpy(ref, rot, sizeof(ref));
    for (int j = 0; j < 3; j++) {
        double dot = 0.0;
        for (int k = 0; k < 3; k++)
            dot += u[k] * ref[3 * k + j];
        for (int i = 0; i < 3; i++)
            rot[3 * i + j] = ref[3 * i + j] - 2.0 * u[i] * dot;
    }
}

static int has_op(const mol_t *m, const double *rot) {
    for (int o = 0; o < m->nops; o++) {
        double diff = 0.0;
        for (int e = 0; e < 9; e++)
            diff = fmax(diff, fabs(m->op[o][e] - rot[e]));
        if (diff < 10.0 * PG_SAME)
            return 1;
    }
    return 0;
}

static inline uint64_t pg_cell_hash(int64_t ix, int64_t iy, int64_t iz, int mask) {
    return ((uint64_t)ix * 73856093ULL ^ (uint64_t)iy * 19349663ULL ^ (uint64_t)iz * 83492791ULL) & (uint64_t)mask;
}

static int maps(const mol_t *m, const double *rot) {
    const int n = m->natm;
    const double tol2 = m->tol * m->tol;
    const double inv_cw = m->inv_cw;
    const int mask = m->nbuck - 1;
    const gdft_mark mark = gdft_arena_mark();
    uint8_t *used = gdft_take_zeros((size_t)n);
    if (!used) {
        gdft_arena_free(mark);
        return 0;
    }
    for (int i = 0; i < n; i++) {
        const double x = m->xyz[3 * i + 0], y = m->xyz[3 * i + 1], z = m->xyz[3 * i + 2];
        const double mx = rot[0] * x + rot[1] * y + rot[2] * z;
        const double my = rot[3] * x + rot[4] * y + rot[5] * z;
        const double mz = rot[6] * x + rot[7] * y + rot[8] * z;
        const int64_t zi = m->nums[i];
        const int64_t gx = (int64_t)floor(mx * inv_cw);
        const int64_t gy = (int64_t)floor(my * inv_cw);
        const int64_t gz = (int64_t)floor(mz * inv_cw);
        int best = -1;
        double best_d2 = 1e300;
        for (int64_t dx = -1; dx <= 1; dx++) {
            const int64_t nx = gx + dx;
            for (int64_t dy = -1; dy <= 1; dy++) {
                const int64_t ny = gy + dy;
                for (int64_t dz = -1; dz <= 1; dz++) {
                    const int64_t nz = gz + dz;
                    const uint64_t h = pg_cell_hash(nx, ny, nz, mask);
                    for (int j = m->head[h]; j >= 0; j = m->next[j]) {
                        if (m->nums[j] != zi || m->cx[j] != nx || m->cy[j] != ny || m->cz[j] != nz)
                            continue;
                        const double rx = m->xyz[3 * j + 0] - mx;
                        const double ry = m->xyz[3 * j + 1] - my;
                        const double rz = m->xyz[3 * j + 2] - mz;
                        const double d2 = rx * rx + ry * ry + rz * rz;
                        if (d2 < best_d2) {
                            best_d2 = d2;
                            best = j;
                        }
                    }
                }
            }
        }
        if (best < 0 || best_d2 > tol2 || used[best]) {
            gdft_arena_free(mark);
            return 0;
        }
        used[best] = 1;
        m->perm[i] = best;
    }
    gdft_arena_free(mark);
    return 1;
}

static void keep_op(mol_t *m, const double *rot) {
    if (m->nops < PG_MAXOP && !has_op(m, rot) && maps(m, rot))
        memcpy(m->op[m->nops++], rot, 9 * sizeof(double));
}

static void add_dir(double *dirs, int *ndir, double x, double y, double z) {
    double v[3] = { x, y, z };
    if (*ndir >= PG_MAXAX || !unit3(v))
        return;
    for (int k = 0; k < *ndir; k++)
        if (fabs(dot3(v, dirs + 3 * k)) > 1.0 - 1e-12)
            return;
    memcpy(dirs + 3 * (*ndir)++, v, sizeof(v));
}

static void close_ops(mol_t *m) {
    double rot[9];
    for (int a = 0; a < m->nops; a++)
        for (int b = 0; b < m->nops; b++) {
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    rot[3 * i + j] = m->op[a][3 * i] * m->op[b][j] + m->op[a][3 * i + 1] * m->op[b][3 + j] + m->op[a][3 * i + 2] * m->op[b][6 + j];
            if (m->nops < PG_MAXOP && !has_op(m, rot))
                memcpy(m->op[m->nops++], rot, sizeof(rot));
        }
}

/* Add triangle normals and centroids from small equidistant radial shells to expose off-axis C3/Cn axes */
static void add_shell_triples(const mol_t *m, double *dirs, int *ndir) {
    const int n = m->natm;
    const gdft_mark mark = gdft_arena_mark();
    uint8_t *done = gdft_take_zeros((size_t)n);
    int *shell = gdft_take((size_t)n * sizeof(int));
    if (!done || !shell) {
        gdft_arena_free(mark);
        return;
    }
    for (int a = 0; a < n && *ndir < PG_MAXAX; a++) {
        if (done[a])
            continue;
        const double ra = sqrt(dot3(m->xyz + 3 * a, m->xyz + 3 * a));
        if (ra < m->tol) {
            done[a] = 1;
            continue;
        }
        int ns = 0;
        for (int b = a; b < n; b++) {
            if (done[b] || m->z[b] != m->z[a])
                continue;
            const double rb = sqrt(dot3(m->xyz + 3 * b, m->xyz + 3 * b));
            if (fabs(rb - ra) <= m->tol) {
                done[b] = 1;
                shell[ns++] = b;
            }
        }
        if (ns < 3 || ns > 24)
            continue;
        const double *p0 = m->xyz + 3 * shell[0];
        for (int i = 1; i < ns && *ndir < PG_MAXAX; i++) {
            const double *p1 = m->xyz + 3 * shell[i];
            const double d1[3] = { p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2] };
            for (int j = i + 1; j < ns && *ndir < PG_MAXAX; j++) {
                const double *p2 = m->xyz + 3 * shell[j];
                const double d2[3] = { p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2] };
                double c[3];
                cross3(d1, d2, c);
                add_dir(dirs, ndir, c[0], c[1], c[2]);
                add_dir(dirs, ndir, p0[0] + p1[0] + p2[0], p0[1] + p1[1] + p2[1], p0[2] + p1[2] + p2[2]);
            }
        }
    }
    gdft_arena_free(mark);
}

/* When 3 mutually orthogonal C2 axes exist (D2/D2h), probe the 4 body diagonals for C3/S6 (T/Th/Td/O/Oh) */
static void probe_cubic_diagonals(mol_t *m) {
    double c2[64][3];
    int nc2 = 0;
    for (int o = 0; o < m->nops && nc2 < 64; o++) {
        const double *r = m->op[o];
        const double det = r[0] * (r[4] * r[8] - r[5] * r[7]) - r[1] * (r[3] * r[8] - r[5] * r[6]) + r[2] * (r[3] * r[7] - r[4] * r[6]);
        const double tr = r[0] + r[4] + r[8];
        if (det <= 0.0 || fabs(tr + 1.0) > 10.0 * PG_SAME)
            continue;
        double v[3] = { 0.0 }, best = 0.0;
        for (int j = 0; j < 3; j++) {
            const double col[3] = { (j == 0) + r[j], (j == 1) + r[3 + j], (j == 2) + r[6 + j] };
            if (dot3(col, col) > best)
                best = dot3(col, col), memcpy(v, col, sizeof(col));
        }
        if (!unit3(v))
            continue;
        int dup = 0;
        for (int k = 0; k < nc2; k++)
            if (fabs(dot3(v, c2[k])) > 1.0 - PG_SAME)
                dup = 1;
        if (!dup)
            memcpy(c2[nc2++], v, sizeof(v));
    }
    if (nc2 < 3)
        return;
    const int before = m->nops;
    double rot[9];
    for (int i = 0; i < nc2; i++)
        for (int j = i + 1; j < nc2; j++) {
            if (fabs(dot3(c2[i], c2[j])) > PG_SAME)
                continue;
            double e2[3];
            cross3(c2[i], c2[j], e2);
            if (!unit3(e2))
                continue;
            int has_e2 = 0;
            for (int k = 0; k < nc2; k++)
                if (fabs(dot3(c2[k], e2)) > 1.0 - PG_SAME)
                    has_e2 = 1;
            if (!has_e2)
                continue;
            static const double sgn[4][3] = { { 1, 1, 1 }, { 1, 1, -1 }, { 1, -1, 1 }, { 1, -1, -1 } };
            for (int d = 0; d < 4; d++) {
                double u[3];
                for (int q = 0; q < 3; q++)
                    u[q] = sgn[d][0] * c2[i][q] + sgn[d][1] * c2[j][q] + sgn[d][2] * e2[q];
                if (!unit3(u))
                    continue;
                turn(u, (2.0 * M_PI) / 3.0, 0, rot);
                keep_op(m, rot);
                turn(u, (2.0 * M_PI) / 6.0, 1, rot);
                keep_op(m, rot);
            }
            if (m->nops > before) {
                close_ops(m);
                return;
            }
        }
}

/* candidate axes of chem, plus the midpoints and differences of equivalent atom pairs */
static int find_ops(mol_t *m, const gdft_blas *bl) {
    const gdft_mark mark = gdft_arena_mark();
    double *dirs = gdft_take((size_t)(6 * PG_MAXAX) * sizeof(double));
    if (!dirs) {
        gdft_arena_free(mark);
        return -1;
    }
    int64_t nax = 0;
    gdft_chem_caxes(m->natm, m->xyz, bl, m->tol, PG_MAXAX, dirs, &nax);
    int ndir = (int)nax;
    add_dir(dirs, &ndir, 1.0, 0.0, 0.0);
    add_dir(dirs, &ndir, 0.0, 1.0, 0.0);
    add_dir(dirs, &ndir, 0.0, 0.0, 1.0);
    for (int a = 0; a < m->natm; a++)
        for (int b = 0; b < a; b++) {
            const double *p = m->xyz + 3 * a, *q = m->xyz + 3 * b;
            if (m->z[a] != m->z[b] || fabs(sqrt(dot3(p, p)) - sqrt(dot3(q, q))) > m->tol)
                continue;
            add_dir(dirs, &ndir, p[0] + q[0], p[1] + q[1], p[2] + q[2]);
            add_dir(dirs, &ndir, p[0] - q[0], p[1] - q[1], p[2] - q[2]);
        }
    add_shell_triples(m, dirs, &ndir);
    const double eye[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 }, flip[9] = { -1, 0, 0, 0, -1, 0, 0, 0, -1 };
    double rot[9];
    m->nops = 0;
    keep_op(m, eye);
    keep_op(m, flip);
    for (int k = 0; k < ndir; k++) {
        const double *u = dirs + 3 * k;
        turn(u, 0.0, 1, rot);
        keep_op(m, rot);
        for (int n = 2; n <= PG_ORDER; n++)
            for (int improper = 0; improper < 2; improper++) {
                turn(u, (2.0 * M_PI) / (double)n, improper, rot);
                keep_op(m, rot);
            }
    }
    gdft_arena_free(mark);
    close_ops(m);
    probe_cubic_diagonals(m);
    return 0;
}

static double det3(const double *m) {
    return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
}

/* the symmetry elements: proper axes with their orders, mirror normals, and the largest improper order */
typedef struct {
    int nax, nmir, inv, sn;
    int order[64];
    double ax[64][3], mir[64][3];
} elems_t;

/* eigenvector of eigenvalue +-1 (sign) of an orthogonal matrix: the longest cross product of rows of m - sign */
static int fixed_dir(const double *m, double sign, double *v) {
    double rows[9], c[3], best = 0.0;
    for (int e = 0; e < 9; e++)
        rows[e] = m[e] - (e % 4 == 0 ? sign : 0.0);
    for (int a = 0; a < 3; a++) {
        cross3(rows + 3 * a, rows + 3 * ((a + 1) % 3), c);
        if (dot3(c, c) > best)
            best = dot3(c, c), memcpy(v, c, sizeof(c));
    }
    return best > 1e-6 && unit3(v);
}

static int same_dir(const double *a, const double *b) { return fabs(dot3(a, b)) > 1.0 - PG_SAME; }

static void classify(const mol_t *m, elems_t *e) {
    memset(e, 0, sizeof(*e));
    for (int o = 0; o < m->nops; o++) {
        const double *r = m->op[o], det = det3(r), trace = r[0] + r[4] + r[8];
        double v[3] = { 0.0 };
        if (det < 0.0 && trace < -2.5) {
            e->inv = 1;
        } else if (det < 0.0 && trace > 0.5 && fabs(trace - 1.0) < PG_SAME * 10.0) {
            /* a mirror: its normal is the eigenvector of -1; take the longest column of 1 - r */
            double best = 0.0;
            for (int j = 0; j < 3; j++) {
                const double c[3] = { (j == 0) - r[j], (j == 1) - r[3 + j], (j == 2) - r[6 + j] };
                if (dot3(c, c) > best)
                    best = dot3(c, c), memcpy(v, c, sizeof(c));
            }
            if (unit3(v) && e->nmir < 64)
                memcpy(e->mir[e->nmir++], v, sizeof(v));
        } else if (det < 0.0) {
            const double angle = acos(fmax(-1.0, fmin(1.0, 0.5 * (trace + 1.0))));
            const int n = angle > 1e-6 ? (int)lround((2.0 * M_PI) / angle) : 0;
            if (n > 0 && fabs(angle * (double)n - 2.0 * M_PI) < 0.1 && n > e->sn)
                e->sn = n;
        } else if (trace < 2.9) {
            const double angle = acos(fmax(-1.0, fmin(1.0, 0.5 * (trace - 1.0))));
            const int n = angle > 1e-6 ? (int)lround((2.0 * M_PI) / angle) : 0;
            if (angle > 3.0) {
                /* a half turn is 2 n n^T - 1 */
                double best = 0.0;
                for (int j = 0; j < 3; j++) {
                    const double c[3] = { (j == 0) + r[j], (j == 1) + r[3 + j], (j == 2) + r[6 + j] };
                    if (dot3(c, c) > best)
                        best = dot3(c, c), memcpy(v, c, sizeof(c));
                }
                if (!unit3(v))
                    continue;
            } else if (!fixed_dir(r, 1.0, v)) {
                continue;
            }
            int k = 0;
            while (k < e->nax && !same_dir(v, e->ax[k]))
                k++;
            if (k == e->nax && e->nax < 64)
                memcpy(e->ax[e->nax++], v, sizeof(v)), e->order[k] = 1;
            if (k < e->nax && fabs(angle * (double)n - (double)(2.0 * M_PI)) < 0.1 && n > e->order[k])
                e->order[k] = n;
        }
    }
}

/* number of atoms an element leaves in place */
static int count_on(const mol_t *m, const double *dir, int plane) {
    int cnt = 0;
    for (int a = 0; a < m->natm; a++) {
        const double *p = m->xyz + 3 * a, along = dot3(p, dir);
        cnt += plane ? fabs(along) < m->tol : off_dist(p, dir) < m->tol;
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
            n == 5        ? (e->inv ? "Ih" : "I")
                : n == 4  ? (e->inv ? "Oh" : "O")
                : e->inv  ? "Th"
                : e->nmir ? "Td"
                          : "T");
        return -1;
    }
    if (n == 1) {
        snprintf(name, 8, "%s", e->nmir ? "Cs" : e->inv ? "Ci"
                                                        : "C1");
        return -1;
    }
    /* among equal axes: the one with the largest improper rotation, then the one through most atoms */
    for (int k = 0; k < e->nax; k++) {
        if (e->order[k] != n)
            continue;
        double rot[9];
        turn(e->ax[k], (double)M_PI / (double)n, 1, rot);
        const int score = (has_op(m, rot) ? 100000 : 0) + count_on(m, e->ax[k], 0);
        if (score > most)
            most = score, principal = k;
    }
    const double *z = e->ax[principal];
    int nperp = 0, horiz = 0, vert = 0;
    for (int k = 0; k < e->nax; k++)
        nperp += k != principal && fabs(dot3(e->ax[k], z)) < PG_SAME;
    for (int k = 0; k < e->nmir; k++) {
        horiz |= same_dir(e->mir[k], z);
        vert += fabs(dot3(e->mir[k], z)) < PG_SAME;
    }
    const int tag = n % 100; /* the label holds two digits; no finite group here comes near */
    if (nperp >= n)
        snprintf(name, 8, "D%d%s", tag, horiz ? "h" : vert ? "d"
                                                           : "");
    else if (horiz)
        snprintf(name, 8, "C%dh", tag);
    else if (vert)
        snprintf(name, 8, "C%dv", tag);
    else if (e->sn == 2 * n)
        snprintf(name, 8, "S%d", (2 * n) % 100);
    else
        snprintf(name, 8, "C%d", tag);
    return principal;
}

/* first atom further than tol from the axis dir */
static int off_axis(const mol_t *m, const double *dir) {
    for (int a = 0; a < m->natm; a++) {
        const double *p = m->xyz + 3 * a;
        if (off_dist(p, dir) > m->tol)
            return a;
    }
    return -1;
}

/* rows of rot are the standard x, y and z */
static void frame_rows(double *rot, const double *z, const double *y) {
    double *rx = rot, *ry = rot + 3, *rz = rot + 6;
    memcpy(rz, z, 3 * sizeof(double));
    const double along = dot3(y, z);
    for (int k = 0; k < 3; k++)
        ry[k] = y[k] - along * z[k];
    if (!unit3(ry)) {
        const double other[3] = { fabs(z[0]) < 0.8 ? 1.0 : 0.0, fabs(z[0]) < 0.8 ? 0.0 : 1.0, 0.0 };
        const double proj = dot3(other, z);
        for (int k = 0; k < 3; k++)
            ry[k] = other[k] - proj * z[k];
        unit3(ry);
    }
    cross3(ry, rz, rx);
}

/* C1 and Ci: axes of the charge-weighted inertia by ascending moment, signs giving y and z positive third moments */
static int inertial_frame(const mol_t *m, const gdft_blas *bl, double *rot) {
    const gdft_mark mark = gdft_arena_mark();
    double *w = gdft_take((size_t)m->natm * sizeof(double));
    if (!w) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int a = 0; a < m->natm; a++)
        w[a] = pg_species_weight(m->z[a]);
    double ctr[3], mom[3], axes[9];
    const int status = gdft_chem_iaxes(m->natm, m->xyz, w, bl, ctr, mom, axes);
    gdft_arena_free(mark);
    if (status)
        return -1;
    double y[3], z[3];
    memcpy(y, axes + 3, sizeof(y)), memcpy(z, axes + 6, sizeof(z));
    double *dirs[2] = { y, z };
    for (int d = 0; d < 2; d++) {
        double third = 0.0;
        int first = 0;
        for (int a = 0; a < m->natm; a++) {
            const double along = dot3(m->xyz + 3 * a, dirs[d]);
            third += pg_species_weight(m->z[a]) * along * along * along;
            if (!first && fabs(along) > m->tol)
                first = along > 0.0 ? 1 : -1;
        }
        if (fabs(third) > 1e-3 ? third < 0.0 : first < 0)
            for (int k = 0; k < 3; k++)
                dirs[d][k] = -dirs[d][k];
    }
    cross3(y, z, rot);
    memcpy(rot + 3, y, sizeof(y)), memcpy(rot + 6, z, sizeof(z));
    return 0;
}

static int orient(const mol_t *m, const gdft_blas *bl, const elems_t *e, int principal, gdft_pg *pg) {
    double z[3] = { 0.0, 0.0, 1.0 }, y[3] = { 0.0, 1.0, 0.0 };
    int first_x = 0; /* the first off-axis atom goes to +x rather than +y */
    if (!strcmp(pg->name, "C1") || !strcmp(pg->name, "Ci"))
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
    if (principal < 0 && strcmp(pg->name, "Cs")) {
        /* cubic groups: three perpendicular axes of the highest even order become x, y and z */
        int pick = -1, other = -1;
        for (int k = 0; k < e->nax; k++)
            if ((e->order[k] == 4 || e->order[k] == 2) && (pick < 0 || e->order[k] > e->order[pick]))
                pick = k;
        for (int k = 0; k < e->nax && pick >= 0; k++)
            if (e->order[k] == e->order[pick] && fabs(dot3(e->ax[k], e->ax[pick])) < PG_SAME)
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
            const double *p = m->xyz + 3 * a;
            double rad[3];
            const double along = dot3(p, z);
            for (int k = 0; k < 3; k++)
                rad[k] = p[k] - along * z[k];
            if (!unit3(rad))
                continue;
            for (int k = 0; k < e->nmir && !found && principal >= 0; k++)
                found = fabs(dot3(e->mir[k], z)) < PG_SAME && fabs(dot3(e->mir[k], rad)) < PG_SAME;
            for (int k = 0; k < e->nax && !found && principal >= 0; k++)
                found = k != principal && same_dir(e->ax[k], rad);
            if (found)
                memcpy(y, rad, sizeof(y));
        }
        if (!found) {
            const double *p = m->xyz + 3 * lead;
            const double along = dot3(p, z);
            for (int k = 0; k < 3; k++)
                y[k] = p[k] - along * z[k];
            first_x = principal >= 0;
        }
        unit3(y);
    }
    /* the first atom out of the xy plane has positive z */
    for (int a = 0; a < m->natm; a++) {
        const double along = dot3(m->xyz + 3 * a, z);
        if (fabs(along) <= m->tol)
            continue;
        if (along < 0.0)
            for (int k = 0; k < 3; k++)
                z[k] = -z[k];
        break;
    }
    if (first_x) {
        double x[3];
        memcpy(x, y, sizeof(x));
        cross3(z, x, y);
    }
    frame_rows(pg->rot, z, y);
    /* a planar molecule leaves the sign of z free: the first atom off the yz plane has positive x */
    for (int a = 0; a < m->natm; a++)
        if (fabs(dot3(m->xyz + 3 * a, pg->rot + 6)) > m->tol)
            return 0;
    for (int a = 0; a < m->natm; a++) {
        const double along = dot3(m->xyz + 3 * a, pg->rot);
        if (fabs(along) <= m->tol)
            continue;
        if (along < 0.0)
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
        return "D2h";
    if (nop == 4)
        return rot == 3 ? "D2" : inv ? "C2h"
                                     : "C2v";
    if (nop == 2)
        return rot ? "C2" : mir ? "Cs"
                                : "Ci";
    return "C1";
}

/* orbits of the atoms under the operations in a bit set of the abelian group */
static int count_orbits(const mol_t *m, const gdft_pg *pg, const double (*std)[9], int set, int *label) {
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
    double std[GDFT_PG_ABEL][9];
    pg->nabel = 0;
    for (int s = 0; s < 8; s++) {
        const int sign[3] = { s & 1 ? -1 : 1, s & 2 ? -1 : 1, s & 4 ? -1 : 1 };
        double rot[9];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                double val = 0.0;
                for (int k = 0; k < 3; k++)
                    val += (double)sign[k] * pg->rot[3 * k + i] * pg->rot[3 * k + j];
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
    const int all = (1 << pg->nabel) - 1, want = count_orbits(m, pg, (const double (*)[9])std, all, label);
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
        if (count_orbits(m, pg, (const double (*)[9])std, set, label) != want)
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
    double sum = 0.0;
    for (int o = 0; o < m->nops; o++) {
        const double *r = m->op[o], trace = r[0] + r[4] + r[8];
        if (!maps(m, r))
            continue;
        int fixed = 0;
        for (int a = 0; a < m->natm; a++)
            fixed += m->perm[a] == a;
        sum += trace * ((double)fixed - 1.0 - det3(r));
    }
    return (int)lround(sum / (double)m->nops);
}

/* "C2H6" of the atoms marked in take */
static void formula(const mol_t *m, const char *take, char *out, size_t cap) {
    int cnt[PG_NMASS] = { 0 }, has_c = 0;
    for (int a = 0; a < m->natm; a++) {
        const int az = m->z[a] < 0 ? -m->z[a] : m->z[a];
        if (take[a] && az > 0 && az < PG_NMASS)
            cnt[az]++, has_c |= az == 6;
    }
    size_t at = 0;
    out[0] = '\0';
    int order[PG_NMASS], n = 0;
    if (has_c)
        order[n++] = 6, order[n++] = 1;
    /* the other elements alphabetically */
    for (;;) {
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
        pair = fabs(m->xyz[3 * a + k] + m->xyz[3 * b + k]) < m->tol;
    const int az = pair ? (m->z[a] < 0 ? -m->z[a] : m->z[a]) : 0;
    if (pair && az > 0 && az < PG_NMASS)
        snprintf(out, cap, "%s.%s", ELEMENT[az], ELEMENT[az]);
    else
        formula(m, take, out, cap);
}

/* appends "label(formula)" for the not yet assigned atoms an element holds */
static void frame_part(const mol_t *m, char *done, const double *dir, int kind, const char *label, char *out,
    size_t cap, char *take) {
    int cnt = 0;
    for (int a = 0; a < m->natm; a++) {
        const double *p = m->xyz + 3 * a, along = dir ? dot3(p, dir) : 0.0;
        const int on = kind == 0 ? sqrt(dot3(p, p)) < m->tol
            : kind == 1          ? off_dist(p, dir) < m->tol
            : kind == 2          ? fabs(along) < m->tol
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
    const double *z = pg->rot + 6;
    if (pg->linear) {
        frame_part(m, done, NULL, 0, "O", out, cap, take);
        frame_part(m, done, z, 1, "C*", out, cap, take);
    } else {
        if (pg->nop > 1 && strcmp(pg->name, "Cs") && strcmp(pg->name, "Ci"))
            frame_part(m, done, NULL, 0, "O", out, cap, take);
        if (principal >= 0) {
            snprintf(label, sizeof(label), "C%d", e->order[principal]);
            frame_part(m, done, e->ax[principal], 1, label, out, cap, take);
            /* perpendicular axes of order two through unassigned atoms, written as count and atoms of one */
            int naxis = 0;
            char text[64] = "";
            for (int k = 0; k < e->nax; k++) {
                if (k == principal || fabs(dot3(e->ax[k], z)) > PG_SAME)
                    continue;
                int cnt = 0;
                for (int a = 0; a < m->natm; a++) {
                    const double *p = m->xyz + 3 * a;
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
            const int vert = principal >= 0 && fabs(dot3(e->mir[k], z)) < PG_SAME;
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

int gdft_pg_find(int natm, const int *z, const double *xyz, const gdft_blas *bl, double tol, gdft_pg *pg) {
    GDFT_SPAN_FN("chem");
    memset(pg, 0, sizeof(*pg));
    if (natm <= 0)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    mol_t *m = gdft_take_zeros(sizeof(*m));
    elems_t *e = gdft_take_zeros(sizeof(*e));
    double *own = gdft_take((size_t)(3 * natm) * sizeof(double));
    int64_t *nums = gdft_take((size_t)(2 * natm) * sizeof(int64_t));
    int status = !m || !e || !own || !nums ? -1 : 0;
    if (!status) {
        m->natm = natm, m->z = z, m->tol = tol, m->xyz = own, m->nums = nums, m->perm = nums + natm;
        double total = 0.0;
        for (int a = 0; a < natm; a++) {
            const double wa = pg_species_weight(z[a]);
            total += wa;
            for (int k = 0; k < 3; k++)
                pg->ctr[k] += wa * xyz[3 * a + k];
        }
        for (int k = 0; k < 3; k++)
            pg->ctr[k] /= total;
        double far[3] = { 0.0, 0.0, 0.0 };
        for (int a = 0; a < natm; a++) {
            nums[a] = z[a];
            for (int k = 0; k < 3; k++)
                own[3 * a + k] = xyz[3 * a + k] - pg->ctr[k];
            if (dot3(own + 3 * a, own + 3 * a) > dot3(far, far))
                memcpy(far, own + 3 * a, sizeof(far));
        }
        int nbuck = 16;
        while (nbuck < 4 * natm)
            nbuck <<= 1;
        const double cw = fmax(2.0 * tol, 1e-3);
        m->nbuck = nbuck;
        m->inv_cw = 1.0 / cw;
        m->head = gdft_take((size_t)nbuck * sizeof(int));
        m->next = gdft_take((size_t)natm * sizeof(int));
        m->cx = gdft_take((size_t)natm * sizeof(int64_t));
        m->cy = gdft_take((size_t)natm * sizeof(int64_t));
        m->cz = gdft_take((size_t)natm * sizeof(int64_t));
        if (!m->head || !m->next || !m->cx || !m->cy || !m->cz) {
            gdft_arena_free(mark);
            return -1;
        }
        for (int b = 0; b < nbuck; b++)
            m->head[b] = -1;
        for (int a = 0; a < natm; a++) {
            const int64_t ix = (int64_t)floor(own[3 * a + 0] * m->inv_cw);
            const int64_t iy = (int64_t)floor(own[3 * a + 1] * m->inv_cw);
            const int64_t iz = (int64_t)floor(own[3 * a + 2] * m->inv_cw);
            m->cx[a] = ix;
            m->cy[a] = iy;
            m->cz[a] = iz;
            const uint64_t h = pg_cell_hash(ix, iy, iz, nbuck - 1);
            m->next[a] = m->head[h];
            m->head[h] = a;
        }
        pg->linear = natm > 1 && unit3(far);
        for (int a = 0; a < natm && pg->linear; a++) {
            pg->linear = off_dist(own + 3 * a, far) < tol;
        }
        int principal = -1;
        if (natm == 1) {
            snprintf(pg->name, sizeof(pg->name), "SO3");
            pg->nop = 48;
        } else if (pg->linear) {
            const double flip[9] = { -1, 0, 0, 0, -1, 0, 0, 0, -1 };
            const int both = maps(m, flip);
            snprintf(pg->name, sizeof(pg->name), "%s", both ? "Dooh" : "Coov");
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
                    double *r = m->op[m->nops++];
                    for (int i = 0; i < 3; i++)
                        for (int j = 0; j < 3; j++) {
                            double val = 0.0;
                            for (int k = 0; k < 3; k++)
                                val += (double)pg->aop[o][k] * pg->rot[3 * k + i] * pg->rot[3 * k + j];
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
        if ((minus == 2 && strcmp(pg->abel, "D2") && strcmp(pg->abel, "D2h")) || (minus == 1 && !strcmp(pg->abel, "Cs")))
            for (int k = 0; k < 3; k++)
                if (minus == 2 ? s[k] > 0 : s[k] < 0)
                    axis = k;
    }
    const int a = 1 << axis, b = 1 << (axis + 1) % 3, c = 1 << (axis + 2) % 3;
    static const char *const D2H[8] = { "Ag", "B1g", "B2g", "B3g", "Au", "B1u", "B2u", "B3u" };
    static const int D2H_MON[8] = { 0, 3, 5, 6, 7, 4, 2, 1 };
    static const char *const D2[4] = { "A", "B1", "B2", "B3" };
    static const int D2_MON[4] = { 0, 4, 2, 1 };
    static const char *const C2V[4] = { "A1", "A2", "B1", "B2" };
    static const char *const C2H[4] = { "Ag", "Bg", "Au", "Bu" };
    const char *names[8] = { "A" };
    int mon[8] = { 0 };
    if (!strcmp(pg->abel, "D2h")) {
        for (int k = 0; k < 8; k++)
            names[k] = D2H[k], mon[k] = D2H_MON[k];
    } else if (!strcmp(pg->abel, "D2")) {
        for (int k = 0; k < 4; k++)
            names[k] = D2[k], mon[k] = D2_MON[k];
    } else if (!strcmp(pg->abel, "C2v")) {
        const int pick[4] = { 0, b | c, b, c };
        for (int k = 0; k < 4; k++)
            names[k] = C2V[k], mon[k] = pick[k];
    } else if (!strcmp(pg->abel, "C2h")) {
        const int pick[4] = { 0, a | b, a, b };
        for (int k = 0; k < 4; k++)
            names[k] = C2H[k], mon[k] = pick[k];
    } else if (!strcmp(pg->abel, "Cs")) {
        names[0] = "A'", names[1] = "A\"", mon[1] = a;
    } else if (!strcmp(pg->abel, "Ci")) {
        names[0] = "Ag", names[1] = "Au", mon[1] = 7;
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

int gdft_pg_adapt(const gdft_pg *pg, int natm, const int *z, const double *std, double tol, int nsh, const int *sh_atom,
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
            double diff = 0.0;
            for (int k = 0; k < 3; k++)
                diff += fabs((double)(pg->aop[o][k] - 1) * std[3 * a + k]);
            fixed[a] = diff < 4.0 * tol && z[a] != 0;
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

int gdft_pg_orbits(int natm, const int *z, const double *xyz, const gdft_blas *bl, double tol, gdft_pg_orb *o) {
    memset(o, 0, sizeof(*o));
    gdft_pg pg;
    int ok = gdft_pg_find(natm, z, xyz, bl, tol, &pg) == 0 && pg.nabel > 1;
    int nabel = ok ? pg.nabel : 1;
    int *perm = pg_alloc64((size_t)(nabel * natm) * sizeof(int));
    double *r_mat = pg_alloc64((size_t)(nabel * 9) * sizeof(double));
    int *orb = pg_alloc64((size_t)natm * sizeof(int));
    int *atm_g = pg_alloc64((size_t)natm * sizeof(int));
    int *rep_atm = pg_alloc64((size_t)natm * sizeof(int));
    if (!perm || !r_mat || !orb || !atm_g || !rep_atm) {
        free(perm), free(r_mat), free(orb), free(atm_g), free(rep_atm);
        return -1;
    }
    if (ok) {
        const gdft_mark smark = gdft_arena_mark();
        double *std = gdft_take((size_t)(3 * natm) * sizeof(double));
        if (!std)
            ok = 0;
        else {
            for (int A = 0; A < natm; A++) {
                double dx[3] = { xyz[3 * A] - pg.ctr[0], xyz[3 * A + 1] - pg.ctr[1], xyz[3 * A + 2] - pg.ctr[2] };
                for (int i = 0; i < 3; i++)
                    std[3 * A + i] = pg.rot[3 * i] * dx[0] + pg.rot[3 * i + 1] * dx[1] + pg.rot[3 * i + 2] * dx[2];
            }
            for (int g = 0; g < nabel && ok; g++) {
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) {
                        double s = 0.0;
                        for (int k = 0; k < 3; k++)
                            s += pg.rot[3 * k + i] * (double)pg.aop[g][k] * pg.rot[3 * k + j];
                        r_mat[g * 9 + 3 * i + j] = s;
                    }
                for (int A = 0; A < natm && ok; A++) {
                    int hit = -1;
                    double best = 4.0 * tol;
                    for (int B = 0; B < natm; B++) {
                        if (z[B] != z[A])
                            continue;
                        double d2 = 0.0;
                        for (int k = 0; k < 3; k++) {
                            double df = std[3 * B + k] - (double)pg.aop[g][k] * std[3 * A + k];
                            d2 += df * df;
                        }
                        if (d2 < best * best) {
                            best = sqrt(d2);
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
        memset(r_mat, 0, 9 * sizeof(double));
        r_mat[0] = r_mat[4] = r_mat[8] = 1.0;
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

static int ao_sph_parity(int l, int m_idx, int sx, int sy, int sz) {
    /* libcint real spherical harmonic parity under axis reflections (sx, sy, sz) in {-1, +1}^3 */
    switch (l) {
    case 0: return 1;
    case 1: return m_idx == 0 ? sx : (m_idx == 1 ? sy : sz);
    case 2: {
        /* d-2(xy), d-1(yz), d0(3z^2-r^2), d+1(xz), d+2(x^2-y^2) */
        const int p[5] = { sx * sy, sy * sz, 1, sx * sz, 1 };
        return (m_idx >= 0 && m_idx < 5) ? p[m_idx] : 0;
    }
    case 3: {
        /* f-3..f+3 */
        const int p[7] = { sy, sx * sy * sz, sy, sz, sx, sz, sx };
        return (m_idx >= 0 && m_idx < 7) ? p[m_idx] : 0;
    }
    case 4: {
        /* g-4..g+4 */
        const int p[9] = { sx * sy, sy * sz, sx * sy, sy * sz, 1, sx * sz, 1, sx * sz, 1 };
        return (m_idx >= 0 && m_idx < 9) ? p[m_idx] : 0;
    }
    default: return 0;
    }
}

static int ao_cart_parity(int l, int idx, int sx, int sy, int sz) {
    int k = 0;
    for (int lx = l; lx >= 0; lx--)
        for (int ly = l - lx; ly >= 0; ly--) {
            const int lz = l - lx - ly;
            if (k == idx) {
                int p = 1;
                if (lx & 1) p *= sx;
                if (ly & 1) p *= sy;
                if (lz & 1) p *= sz;
                return p;
            }
            k++;
        }
    return 0;
}

void gdft_pg_soao_free(gdft_soao *so) {
    if (!so)
        return;
    free(so->U_so);
    free(so->ao_perm);
    free(so->ao_sign);
    free(so->atm_orbit);
    free(so->rep_atm);
    free(so->orb_mult);
    memset(so, 0, sizeof(*so));
}

static void *pg_zalloc64(size_t bytes) {
    void *p = pg_alloc64(bytes);
    if (p && bytes)
        memset(p, 0, bytes);
    return p;
}

static double ir_p(int i, int l, int a, int b, const double *R1, const double *Rl1) {
    const int stride = 2 * l - 1;
    const int ia = a + (l - 1), ib = b + (l - 1), ii = i + 1;
    if (b == l)
        return R1[ii * 3 + 2] * Rl1[ia * stride + (stride - 1)] - R1[ii * 3 + 0] * Rl1[ia * stride + 0];
    if (b == -l)
        return R1[ii * 3 + 2] * Rl1[ia * stride + 0] + R1[ii * 3 + 0] * Rl1[ia * stride + (stride - 1)];
    return R1[ii * 3 + 1] * Rl1[ia * stride + ib];
}

/* Ivanic-Ruedenberg real spherical harmonic rotation matrices D^{(l)}(R) for l = 0..4 in libcint order. */
static void wigner_d_all(const double R[9], double D[5][81]) {
    D[0][0] = 1.0;
    const int idx[3] = { 1, 2, 0 }; /* (y, z, x) = (m=-1, 0, +1) */
    double R1[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            R1[3 * i + j] = R[3 * idx[i] + idx[j]];
    memcpy(D[1], R1, 9 * sizeof(double));
    for (int l = 2; l <= 4; l++) {
        const int nf = 2 * l + 1;
        const double *Rl1 = D[l - 1];
        double *Rl = D[l];
        for (int m = -l; m <= l; m++) {
            const double d = m == 0 ? 1.0 : 0.0;
            const int am = m < 0 ? -m : m;
            for (int n = -l; n <= l; n++) {
                const int an = n < 0 ? -n : n;
                const double denom = an == l ? (double)((2 * l) * (2 * l - 1)) : (double)((l + n) * (l - n));
                const double u = sqrt((double)((l + m) * (l - m)) / denom);
                const double v = 0.5 * sqrt((1.0 + d) * (double)((l + am - 1) * (l + am)) / denom) * (1.0 - 2.0 * d);
                const double w = -0.5 * sqrt((double)((l - am - 1) * (l - am)) / denom) * (1.0 - d);
                double val = 0.0;
                if (u != 0.0)
                    val += u * ir_p(0, l, m, n, R1, Rl1);
                if (v != 0.0) {
                    double V = 0.0;
                    if (m == 0)
                        V = ir_p(1, l, 1, n, R1, Rl1) + ir_p(-1, l, -1, n, R1, Rl1);
                    else if (m > 0) {
                        const double d1 = m == 1 ? 1.0 : 0.0;
                        V = ir_p(1, l, m - 1, n, R1, Rl1) * sqrt(1.0 + d1) - ir_p(-1, l, -(m - 1), n, R1, Rl1) * (1.0 - d1);
                    } else {
                        const double d1 = m == -1 ? 1.0 : 0.0;
                        V = ir_p(1, l, m + 1, n, R1, Rl1) * (1.0 - d1) + ir_p(-1, l, -(m + 1), n, R1, Rl1) * sqrt(1.0 + d1);
                    }
                    val += v * V;
                }
                if (w != 0.0) {
                    const double W = m > 0 ? (ir_p(1, l, m + 1, n, R1, Rl1) + ir_p(-1, l, -(m + 1), n, R1, Rl1))
                                           : (ir_p(1, l, m - 1, n, R1, Rl1) - ir_p(-1, l, -(m - 1), n, R1, Rl1));
                    val += w * W;
                }
                Rl[(m + l) * nf + (n + l)] = val;
            }
        }
    }
    /* libcint orders l=1 as (x, y, z) rather than (y, z, x) */
    memcpy(D[1], R, 9 * sizeof(double));
}

/* Exact libcint Cartesian GTO shell rotation matrix C^{(l)}(R) for l = 0..4 (up to 15x15). */
static void cart_rot_shell(int l, const double R[9], double *M) {
    const int nf = (l + 1) * (l + 2) / 2;
    int px[15], py[15], pz[15], idx[5][5][5];
    memset(idx, 0, sizeof(idx));
    int k = 0;
    for (int lx = l; lx >= 0; lx--)
        for (int ly = l - lx; ly >= 0; ly--) {
            const int lz = l - lx - ly;
            px[k] = lx, py[k] = ly, pz[k] = lz, idx[lx][ly][lz] = k;
            k++;
        }
    memset(M, 0, (size_t)(nf * nf) * sizeof(double));
    for (int ip = 0; ip < nf; ip++) {
        double poly[5][5][5], nxt[5][5][5];
        memset(poly, 0, sizeof(poly));
        poly[0][0][0] = 1.0;
        const int deg[3] = { px[ip], py[ip], pz[ip] };
        int cur_d = 0;
        for (int r = 0; r < 3; r++) {
            for (int step = 0; step < deg[r]; step++) {
                memset(nxt, 0, sizeof(nxt));
                for (int a = 0; a <= cur_d; a++)
                    for (int b = 0; b <= cur_d - a; b++) {
                        const int c = cur_d - a - b;
                        const double v = poly[a][b][c];
                        if (v == 0.0)
                            continue;
                        nxt[a + 1][b][c] += v * R[3 * r + 0];
                        nxt[a][b + 1][c] += v * R[3 * r + 1];
                        nxt[a][b][c + 1] += v * R[3 * r + 2];
                    }
                memcpy(poly, nxt, sizeof(poly));
                cur_d++;
            }
        }
        for (int iq = 0; iq < nf; iq++)
            M[ip * nf + iq] = poly[px[iq]][py[iq]][pz[iq]];
    }
}

/* Build signed AO permutation table (ao_perm, ao_sign) in the frame where ops have signs sg[g][3]. */
static int soao_build_perm(int natm, int nsh, const int *bas, const int64_t *ao_offs, int64_t nao, int cart,
    const gdft_pg_orb *orb, const int sg[GDFT_PG_ABEL][3], int64_t *ao_perm, signed char *ao_sign) {
    const int nabel = orb->nabel;
    int *atm_sh0 = pg_alloc64((size_t)natm * sizeof(int));
    int *atm_nsh = pg_zalloc64((size_t)natm * sizeof(int));
    if (!atm_sh0 || !atm_nsh) {
        free(atm_sh0);
        free(atm_nsh);
        return 0;
    }
    for (int a = 0; a < natm; a++)
        atm_sh0[a] = -1;
    int ok = 1;
    for (int s = 0; s < nsh; s++) {
        const int a = bas[s * 8 + 0];
        if (a < 0 || a >= natm) {
            ok = 0;
            break;
        }
        if (atm_sh0[a] < 0)
            atm_sh0[a] = s;
        atm_nsh[a]++;
    }
    for (int g = 0; g < nabel && ok; g++) {
        for (int s = 0; s < nsh && ok; s++) {
            const int a = bas[s * 8 + 0], l = bas[s * 8 + 1], nctr = bas[s * 8 + 3];
            const int b = orb->perm[g * natm + a];
            const int local_s = s - atm_sh0[a];
            if (b < 0 || b >= natm || local_s < 0 || local_s >= atm_nsh[b]) {
                ok = 0;
                break;
            }
            const int sb = atm_sh0[b] + local_s;
            if (bas[sb * 8 + 1] != l || bas[sb * 8 + 3] != nctr) {
                ok = 0;
                break;
            }
            const int64_t off_a = ao_offs[s], off_b = ao_offs[sb];
            const int64_t nf = (ao_offs[s + 1] - off_a) / (nctr > 0 ? nctr : 1);
            if (ao_offs[sb + 1] - off_b != nctr * nf || l > 4) {
                ok = 0;
                break;
            }
            const int sh_cart = cart || (l >= 2 && nf == (int64_t)((l + 1) * (l + 2) / 2));
            for (int c = 0; c < nctr && ok; c++)
                for (int64_t m = 0; m < nf; m++) {
                    const int par = sh_cart ? ao_cart_parity(l, (int)m, sg[g][0], sg[g][1], sg[g][2])
                                            : ao_sph_parity(l, (int)m, sg[g][0], sg[g][1], sg[g][2]);
                    if (par == 0) {
                        ok = 0;
                        break;
                    }
                    ao_perm[g * nao + off_a + c * nf + m] = off_b + c * nf + m;
                    ao_sign[g * nao + off_a + c * nf + m] = (signed char)par;
                }
        }
    }
    free(atm_sh0);
    free(atm_nsh);
    return ok;
}

/* Project signed AO permutations onto orthonormal irrep blocks in U_so (nao, nao). */
static int soao_project_u(int nabel, int64_t nao, const int chi[GDFT_PG_ABEL][GDFT_PG_ABEL],
    const int64_t *ao_perm, const signed char *ao_sign, gdft_soao *so, double *U_so) {
    unsigned char *seen = pg_zalloc64((size_t)nao);
    double *vec = pg_alloc64((size_t)nao * sizeof(double));
    if (!seen || !vec) {
        free(seen);
        free(vec);
        return 0;
    }
    int64_t col = 0;
    for (int r = 0; r < nabel; r++) {
        so->blk_off[r] = col;
        memset(seen, 0, (size_t)nao);
        for (int64_t mu = 0; mu < nao; mu++) {
            if (seen[mu])
                continue;
            int64_t orb_ao[GDFT_PG_ABEL];
            int norb = 0;
            for (int g = 0; g < nabel; g++) {
                const int64_t nu = ao_perm[g * nao + mu];
                if (!seen[nu]) {
                    seen[nu] = 1;
                    orb_ao[norb++] = nu;
                }
            }
            for (int k = 0; k < norb; k++)
                vec[orb_ao[k]] = 0.0;
            for (int g = 0; g < nabel; g++) {
                const int64_t nu = ao_perm[g * nao + mu];
                vec[nu] += (double)(chi[r][g] * (int)ao_sign[g * nao + mu]);
            }
            double n2 = 0.0;
            for (int k = 0; k < norb; k++)
                n2 += vec[orb_ao[k]] * vec[orb_ao[k]];
            if (n2 > 1e-8 && col < nao) {
                const double inv = 1.0 / sqrt(n2);
                for (int k = 0; k < norb; k++)
                    U_so[orb_ao[k] * nao + col] = vec[orb_ao[k]] * inv;
                col++;
            }
        }
        so->blk_n[r] = col - so->blk_off[r];
    }
    so->blk_off[nabel] = col;
    free(seen);
    free(vec);
    return col == nao;
}

/* Rotate U_so from standard frame back to lab frame via U_lab = W^T U_std and verify block-diagonality of U^T S U. */
static int soao_rotate_and_verify(int nsh, const int *bas, const int64_t *ao_offs, int64_t nao, int cart,
    const double Q[9], const double *S_d, const gdft_blas *bl, int nabel, const gdft_soao *so, double *U_so) {
    double Dsph[5][81], Ccart[5][225];
    wigner_d_all(Q, Dsph);
    for (int l = 0; l <= 4; l++)
        cart_rot_shell(l, Q, Ccart[l]);
    const gdft_mark mark = gdft_arena_mark();
    double *tmp = gdft_take((size_t)(15 * nao) * sizeof(double));
    double *su = gdft_take((size_t)(nao * nao) * sizeof(double));
    double *usu = gdft_take((size_t)(nao * nao) * sizeof(double));
    if (!tmp || !su || !usu) {
        gdft_arena_free(mark);
        return 0;
    }
    for (int s = 0; s < nsh; s++) {
        const int l = bas[s * 8 + 1], nctr = bas[s * 8 + 3];
        const int64_t off = ao_offs[s];
        const int64_t nf = (ao_offs[s + 1] - off) / (nctr > 0 ? nctr : 1);
        const int sh_cart = cart || (l >= 2 && nf == (int64_t)((l + 1) * (l + 2) / 2));
        const double *W = sh_cart ? Ccart[l] : Dsph[l];
        for (int c = 0; c < nctr; c++) {
            double *blk = U_so + (off + c * nf) * nao;
            for (int64_t p = 0; p < nf; p++)
                for (int64_t col = 0; col < nao; col++) {
                    double acc = 0.0;
                    for (int64_t q = 0; q < nf; q++)
                        acc += W[q * nf + p] * blk[q * nao + col];
                    tmp[p * nao + col] = acc;
                }
            memcpy(blk, tmp, (size_t)(nf * nao) * sizeof(double));
        }
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nao, nao, 1.0, S_d, nao, U_so, nao, 0.0, su, nao);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nao, nao, nao, 1.0, U_so, nao, su, nao, 0.0, usu, nao);
    double max_off = 0.0;
    for (int r1 = 0; r1 < nabel; r1++)
        for (int r2 = r1 + 1; r2 < nabel; r2++)
            for (int64_t i = so->blk_off[r1]; i < so->blk_off[r1 + 1]; i++)
                for (int64_t j = so->blk_off[r2]; j < so->blk_off[r2 + 1]; j++) {
                    const double d = fabs(usu[i * nao + j]);
                    if (d > max_off)
                        max_off = d;
                }
    gdft_arena_free(mark);
    return max_off < 1e-8;
}

int gdft_pg_soao_build(int natm, const int *z, const double *xyz, int nsh, const int *bas,
    const int64_t *ao_offs, int64_t nao, int cart, const double *S_d, const gdft_blas *bl,
    double tol, gdft_soao *so) {
    memset(so, 0, sizeof(*so));
    so->nirr = 1;
    so->nao = nao;
    so->blk_off[0] = 0;
    so->blk_off[1] = nao;
    so->blk_n[0] = nao;
    if (natm <= 0 || nao <= 1 || !z || !xyz || !bas || !ao_offs || !S_d || !bl)
        return 0;

    gdft_pg pg;
    if (gdft_pg_find(natm, z, xyz, bl, tol, &pg) != 0 || pg.nabel <= 1)
        return 0;
    gdft_pg_orb orb;
    if (gdft_pg_orbits(natm, z, xyz, bl, tol, &orb) != 0 || orb.nabel <= 1) {
        gdft_pg_orbits_free(&orb);
        return 0;
    }
    const int nabel = orb.nabel;
    char names[GDFT_PG_ABEL][4];
    int chi[GDFT_PG_ABEL][GDFT_PG_ABEL];
    if (gdft_pg_irreps(&pg, names, chi) != nabel) {
        gdft_pg_orbits_free(&orb);
        return 0;
    }

    int aligned = 1;
    int sg[GDFT_PG_ABEL][3];
    for (int g = 0; g < nabel && aligned; g++) {
        const double *R = orb.r_mat + g * 9;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                if (i == j) {
                    if (fabs(fabs(R[3 * i + j]) - 1.0) > 1e-7)
                        aligned = 0;
                    else
                        sg[g][i] = R[3 * i + j] > 0.0 ? 1 : -1;
                } else if (fabs(R[3 * i + j]) > 1e-7)
                    aligned = 0;
            }
    }
    if (!aligned) {
        for (int g = 0; g < nabel; g++)
            memcpy(sg[g], pg.aop[g], 3 * sizeof(int));
    }

    int64_t *ao_perm = pg_alloc64((size_t)(nabel * nao) * sizeof(int64_t));
    signed char *ao_sign = pg_alloc64((size_t)(nabel * nao) * sizeof(signed char));
    double *U_so = pg_zalloc64((size_t)(nao * nao) * sizeof(double));
    if (!ao_perm || !ao_sign || !U_so) {
        free(ao_perm);
        free(ao_sign);
        free(U_so);
        gdft_pg_orbits_free(&orb);
        return 0;
    }

    int ok = soao_build_perm(natm, nsh, bas, ao_offs, nao, cart, &orb, sg, ao_perm, ao_sign);
    if (ok && aligned) {
        double max_s_err = 0.0;
        for (int g = 1; g < nabel; g++) {
            const int64_t *pg_ao = ao_perm + g * nao;
            const signed char *sg_ao = ao_sign + g * nao;
            for (int64_t i = 0; i < nao; i++) {
                const int64_t pi = pg_ao[i];
                const double si = (double)sg_ao[i];
                for (int64_t j = 0; j <= i; j++) {
                    const double d = fabs(S_d[pi * nao + pg_ao[j]] * si * (double)sg_ao[j] - S_d[i * nao + j]);
                    if (d > max_s_err)
                        max_s_err = d;
                }
            }
        }
        if (max_s_err > 1e-9)
            ok = 0;
    }
    if (ok)
        ok = soao_project_u(nabel, nao, chi, ao_perm, ao_sign, so, U_so);
    if (ok && !aligned)
        ok = soao_rotate_and_verify(nsh, bas, ao_offs, nao, cart, pg.rot, S_d, bl, nabel, so, U_so);

    if (!ok) {
        free(U_so);
        free(ao_perm);
        free(ao_sign);
        gdft_pg_orbits_free(&orb);
        so->nirr = 1;
        so->blk_off[0] = 0;
        so->blk_off[1] = nao;
        so->blk_n[0] = nao;
        return 0;
    }

    so->nirr = nabel;
    memcpy(so->chi, chi, sizeof(chi));
    so->U_so = U_so;
    if (aligned) {
        so->ao_perm = ao_perm;
        so->ao_sign = ao_sign;
    } else {
        free(ao_perm);
        free(ao_sign);
    }
    so->natm = natm;
    so->nu = (int)orb.nu;
    so->atm_orbit = pg_alloc64((size_t)natm * sizeof(int));
    so->rep_atm = pg_alloc64((size_t)orb.nu * sizeof(int));
    so->orb_mult = pg_zalloc64((size_t)orb.nu * sizeof(int));
    if (so->atm_orbit && so->rep_atm && so->orb_mult) {
        memcpy(so->atm_orbit, orb.atm_orbit, (size_t)natm * sizeof(int));
        memcpy(so->rep_atm, orb.rep_atm, (size_t)orb.nu * sizeof(int));
        for (int a = 0; a < natm; a++)
            so->orb_mult[orb.atm_orbit[a]]++;
    } else {
        free(so->atm_orbit);
        free(so->rep_atm);
        free(so->orb_mult);
        so->atm_orbit = NULL;
        so->rep_atm = NULL;
        so->orb_mult = NULL;
    }
    gdft_pg_orbits_free(&orb);
    return 0;
}

void gdft_pg_sym_mat(const gdft_soao *so, const double *in, double *out) {
    if (!so || !in || !out || so->nirr <= 1 || !so->ao_perm || !so->ao_sign) {
        if (in && out && in != out && so)
            memcpy(out, in, (size_t)(so->nao * so->nao) * sizeof(double));
        return;
    }
    const int64_t n = so->nao;
    const int ng = so->nirr;
    const double inv_g = 1.0 / (double)ng;
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < n; j++) {
            double s = 0.0;
            for (int g = 0; g < ng; g++) {
                const int64_t pi = so->ao_perm[g * n + i];
                const int64_t pj = so->ao_perm[g * n + j];
                const int sgn = (int)so->ao_sign[g * n + i] * (int)so->ao_sign[g * n + j];
                s += (double)sgn * in[pi * n + pj];
            }
            out[i * n + j] = s * inv_g;
        }
    }
}

/* Direct-Product Decomposition (DPD) Abelian XOR block engine. */
int gdft_dpd_init(gdft_dpd_table *dpd, int nirr, int64_t nmo, int64_t nocc, const int *mo_irrep) {
    if (!dpd || !mo_irrep || nmo <= 0 || nocc < 0 || nocc > nmo)
        return -1;
    if (nirr != 1 && nirr != 2 && nirr != 4 && nirr != 8)
        return -1;
    memset(dpd, 0, sizeof(*dpd));
    dpd->nirr = nirr;
    dpd->nmo = nmo;
    dpd->nocc = nocc;
    dpd->nvirt = nmo - nocc;
    dpd->mo_irrep = gdft_take((size_t)nmo * sizeof(int));
    dpd->mo_loc = gdft_take((size_t)nmo * sizeof(int64_t));
    for (int64_t p = 0; p < nmo; p++) {
        const int g = mo_irrep[p];
        if (g < 0 || g >= nirr) {
            gdft_dpd_free(dpd);
            return -1;
        }
        dpd->mo_irrep[p] = g;
        if (p < nocc)
            dpd->mo_loc[p] = dpd->occ_n[g]++;
        else
            dpd->mo_loc[p] = dpd->vir_n[g]++;
    }
    dpd->occ_off[0] = 0;
    dpd->vir_off[0] = 0;
    for (int g = 0; g < nirr; g++) {
        dpd->occ_off[g + 1] = dpd->occ_off[g] + dpd->occ_n[g];
        dpd->vir_off[g + 1] = dpd->vir_off[g] + dpd->vir_n[g];
    }
    for (int g1 = 0; g1 < nirr; g1++) {
        for (int g2 = 0; g2 < nirr; g2++) {
            const int G = g1 ^ g2;
            dpd->ov_cnt[G] += dpd->occ_n[g1] * dpd->vir_n[g2];
            dpd->oo_cnt[G] += dpd->occ_n[g1] * dpd->occ_n[g2];
            dpd->vv_cnt[G] += dpd->vir_n[g1] * dpd->vir_n[g2];
        }
    }
    return 0;
}

void gdft_dpd_free(gdft_dpd_table *dpd) {
    if (!dpd)
        return;
    memset(dpd, 0, sizeof(*dpd));
}

int gdft_dpd_irrep_from_soao(int nirr, const int64_t *mo_off, const int64_t *mo_n, int64_t nmo, int *mo_irrep_out) {
    if (!mo_off || !mo_n || !mo_irrep_out || nirr < 1 || nirr > 8 || nmo <= 0)
        return -1;
    for (int64_t p = 0; p < nmo; p++)
        mo_irrep_out[p] = 0;
    for (int g = 0; g < nirr; g++) {
        for (int64_t k = 0; k < mo_n[g]; k++) {
            const int64_t idx = mo_off[g] + k;
            if (idx >= 0 && idx < nmo)
                mo_irrep_out[idx] = g;
        }
    }
    return 0;
}

/* Pack 3-center MO tensor B_full[naux, nocc, nvirt] into symmetry-allowed block for compound irrep target_g
 * where Gamma_P == target_g and Gamma_i ^ Gamma_a == target_g (exact 1/|G| compression). */
int gdft_dpd_block_3c(const gdft_dpd_table *dpd, int64_t naux, const int *aux_irrep, const double *B_full,
    int target_g, double *B_blk_out, int64_t *nrows_out, int64_t *ncols_out) {
    if (!dpd || !aux_irrep || !B_full || target_g < 0 || target_g >= dpd->nirr)
        return -1;
    const int64_t nocc = dpd->nocc, nvirt = dpd->nvirt;
    int64_t nP_g = 0;
    for (int64_t P = 0; P < naux; P++)
        if (aux_irrep[P] == target_g)
            nP_g++;
    const int64_t nov_g = dpd->ov_cnt[target_g];
    if (nrows_out)
        *nrows_out = nP_g;
    if (ncols_out)
        *ncols_out = nov_g;
    if (!B_blk_out || nP_g == 0 || nov_g == 0)
        return 0;
    int64_t row = 0;
    for (int64_t P = 0; P < naux; P++) {
        if (aux_irrep[P] != target_g)
            continue;
        int64_t col = 0;
        for (int64_t i = 0; i < nocc; i++) {
            const int gi = dpd->mo_irrep[i];
            const int ga_need = gi ^ target_g;
            for (int64_t a = 0; a < nvirt; a++) {
                if (dpd->mo_irrep[nocc + a] != ga_need)
                    continue;
                B_blk_out[row * nov_g + col] = B_full[(P * nocc + i) * nvirt + a];
                col++;
            }
        }
        row++;
    }
    return 0;
}

/* Symmetry-blocked DPD contraction C[G] = A_ov^T * B_ov across Abelian compound irreps G=0..nirr-1. */
int gdft_dpd_contract_ov(const gdft_dpd_table *dpd, const void *blas, const double *A_ov, const double *B_ov,
    double *C_out) {
    (void)blas;
    if (!dpd || !A_ov || !B_ov || !C_out)
        return -1;
    const int64_t nocc = dpd->nocc, nvirt = dpd->nvirt;
    for (int G = 0; G < dpd->nirr; G++) {
        double gsum = 0.0;
        for (int64_t i = 0; i < nocc; i++) {
            const int ga_need = dpd->mo_irrep[i] ^ G;
            for (int64_t a = 0; a < nvirt; a++) {
                if (dpd->mo_irrep[nocc + a] == ga_need)
                    gsum += A_ov[i * nvirt + a] * B_ov[i * nvirt + a];
            }
        }
        C_out[G] = gsum;
    }
    return 0;
}


static const double _PG_ORTH_CUT = 1e-15;
static const double _PG_SPACE_TR_CUT = 1e-8;
static const double _PG_SPACE_EV_TOL = 1e-6;
static const double _PG_NORM_FLOOR = 1e-30;

static void pg_slice_cols(int64_t nrows, int64_t ncols_src, int64_t col0, int64_t nsub,
    const double *src, double *dst) {
    for (int64_t i = 0; i < nrows; i++) {
        memcpy(dst + i * nsub, src + i * ncols_src + col0, (size_t)nsub * sizeof(double));
    }
}

static int pg_lowdin_inv_sqrt(const gdft_blas *bl, int64_t n, const double *s_in, double *x_out) {
    const gdft_mark mark = gdft_arena_mark();
    const size_t nn = (size_t)n * (size_t)n;
    double *mat = gdft_take(nn * sizeof(double));
    double *evals = gdft_take((size_t)n * sizeof(double));
    double *vscl = gdft_take(nn * sizeof(double));
    if (!mat || !evals || !vscl) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < n; j++) {
            mat[i * n + j] = 0.5 * (s_in[i * n + j] + s_in[j * n + i]);
        }
    }
    if (gdft_eigh(bl, n, mat, evals) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t k = 0; k < n; k++) {
        const double inv = evals[k] > _PG_ORTH_CUT ? 1.0 / sqrt(evals[k]) : 0.0;
        const double *row = mat + k * n;
        double *dst = vscl + k * n;
        for (int64_t i = 0; i < n; i++) {
            dst[i] = row[i] * inv;
        }
    }
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, vscl, n, mat, n, 0.0, x_out, n);
    gdft_arena_free(mark);
    return 0;
}

static double pg_orth_err(int64_t n, const double *ov) {
    double err = 0.0;
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < n; j++) {
            const double d = fabs(ov[i * n + j] - (i == j ? 1.0 : 0.0));
            if (d > err)
                err = d;
        }
    }
    return err;
}

int gdft_pg_label_mo(const gdft_blas *bl, int64_t nao, int64_t nmo, int nirr,
    const int64_t *blk_off, const double *soao_blk, const double *ovlp,
    const double *mo, int *best_out, double *frac_out) {
    GDFT_SPAN_FN("sym");
    if (nao <= 0 || nmo <= 0 || nirr <= 0 || !blk_off || !soao_blk || !ovlp || !mo || !best_out)
        return -1;
    const gdft_blas *b = bl ? bl : gdft_default_blas();
    if (!b || !b->dgemm || !b->dgesv)
        return -1;
    const int64_t ncol_tot = blk_off[nirr];
    if (ncol_tot <= 0)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    double *s_mo = gdft_take((size_t)(nao * nmo) * sizeof(double));
    double *weights = gdft_take_zeros((size_t)(nirr * nmo) * sizeof(double));
    if (!s_mo || !weights) {
        gdft_arena_free(mark);
        return -1;
    }
    b->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nmo, nao, 1.0, ovlp, nao, mo, nmo, 0.0, s_mo, nmo);
    for (int r = 0; r < nirr; r++) {
        const int64_t col0 = blk_off[r];
        const int64_t nr = blk_off[r + 1] - col0;
        if (nr <= 0)
            continue;
        const gdft_mark bmark = gdft_arena_mark();
        double *blk = gdft_take((size_t)(nao * nr) * sizeof(double));
        double *s_b = gdft_take((size_t)(nao * nr) * sizeof(double));
        double *s_blk = gdft_take((size_t)(nr * nr) * sizeof(double));
        double *rhs = gdft_take((size_t)(nr * nmo) * sizeof(double));
        double *sol = gdft_take((size_t)(nmo * nr) * sizeof(double));
        if (!blk || !s_b || !s_blk || !rhs || !sol) {
            gdft_arena_free(mark);
            return -1;
        }
        pg_slice_cols(nao, ncol_tot, col0, nr, soao_blk, blk);
        b->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nr, nmo, nao, 1.0, blk, nr, s_mo, nmo, 0.0, rhs, nmo);
        b->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nr, nao, 1.0, ovlp, nao, blk, nr, 0.0, s_b, nr);
        b->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nr, nr, nao, 1.0, blk, nr, s_b, nr, 0.0, s_blk, nr);
        for (int64_t j = 0; j < nmo; j++) {
            for (int64_t p = 0; p < nr; p++) {
                sol[j * nr + p] = rhs[p * nmo + j];
            }
        }
        if (gdft_solve(b, nr, nmo, s_blk, sol) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        for (int64_t j = 0; j < nmo; j++) {
            double acc = 0.0;
            const double *sj = sol + j * nr;
            for (int64_t p = 0; p < nr; p++) {
                acc += rhs[p * nmo + j] * sj[p];
            }
            weights[(int64_t)r * nmo + j] = acc > 0.0 ? acc : 0.0;
        }
        gdft_arena_free(bmark);
    }
    for (int64_t j = 0; j < nmo; j++) {
        int best = 0;
        double bval = weights[j];
        double tot = bval;
        for (int r = 1; r < nirr; r++) {
            const double v = weights[(int64_t)r * nmo + j];
            tot += v;
            if (v > bval) {
                bval = v;
                best = r;
            }
        }
        best_out[j] = best;
        if (frac_out)
            frac_out[j] = tot > 0.0 ? bval / tot : 0.0;
    }
    gdft_arena_free(mark);
    return 0;
}

int gdft_pg_symmetrize_mo(const gdft_blas *bl, int64_t nao, int64_t nmo, int nirr,
    const int64_t *blk_off, const double *soao_blk, const double *ovlp,
    const double *mo, const int *irrep_idx, double *mo_out) {
    GDFT_SPAN_FN("sym");
    if (nao <= 0 || nmo <= 0 || nirr <= 0 || !blk_off || !soao_blk || !ovlp || !mo || !irrep_idx || !mo_out)
        return -1;
    const gdft_blas *b = bl ? bl : gdft_default_blas();
    if (!b || !b->dgemm || !b->dgesv)
        return -1;
    const int64_t ncol_tot = blk_off[nirr];
    if (ncol_tot <= 0)
        return -1;
    memcpy(mo_out, mo, (size_t)(nao * nmo) * sizeof(double));
    const gdft_mark mark = gdft_arena_mark();
    double *s_mo = gdft_take((size_t)(nao * nmo) * sizeof(double));
    int64_t *cols = gdft_take((size_t)nmo * sizeof(int64_t));
    if (!s_mo || !cols) {
        gdft_arena_free(mark);
        return -1;
    }
    b->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nmo, nao, 1.0, ovlp, nao, mo, nmo, 0.0, s_mo, nmo);
    for (int r = 0; r < nirr; r++) {
        const int64_t col0 = blk_off[r];
        const int64_t nr = blk_off[r + 1] - col0;
        if (nr <= 0)
            continue;
        int64_t cnt = 0;
        for (int64_t j = 0; j < nmo; j++) {
            if (irrep_idx[j] == r)
                cols[cnt++] = j;
        }
        if (cnt == 0)
            continue;
        const gdft_mark bmark = gdft_arena_mark();
        double *blk = gdft_take((size_t)(nao * nr) * sizeof(double));
        double *s_b = gdft_take((size_t)(nao * nr) * sizeof(double));
        double *s_blk = gdft_take((size_t)(nr * nr) * sizeof(double));
        double *s_sub = gdft_take((size_t)(nao * cnt) * sizeof(double));
        double *rhs = gdft_take((size_t)(nr * cnt) * sizeof(double));
        double *sol = gdft_take((size_t)(cnt * nr) * sizeof(double));
        double *coeff = gdft_take((size_t)(nr * cnt) * sizeof(double));
        double *v = gdft_take((size_t)(nao * cnt) * sizeof(double));
        double *sv = gdft_take((size_t)(nao * cnt) * sizeof(double));
        if (!blk || !s_b || !s_blk || !s_sub || !rhs || !sol || !coeff || !v || !sv) {
            gdft_arena_free(mark);
            return -1;
        }
        pg_slice_cols(nao, ncol_tot, col0, nr, soao_blk, blk);
        for (int64_t i = 0; i < nao; i++) {
            for (int64_t k = 0; k < cnt; k++) {
                s_sub[i * cnt + k] = s_mo[i * nmo + cols[k]];
            }
        }
        b->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nr, nao, 1.0, ovlp, nao, blk, nr, 0.0, s_b, nr);
        b->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nr, nr, nao, 1.0, blk, nr, s_b, nr, 0.0, s_blk, nr);
        b->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nr, cnt, nao, 1.0, blk, nr, s_sub, cnt, 0.0, rhs, cnt);
        for (int64_t k = 0; k < cnt; k++) {
            for (int64_t p = 0; p < nr; p++) {
                sol[k * nr + p] = rhs[p * cnt + k];
            }
        }
        if (gdft_solve(b, nr, cnt, s_blk, sol) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        for (int64_t p = 0; p < nr; p++) {
            for (int64_t k = 0; k < cnt; k++) {
                coeff[p * cnt + k] = sol[k * nr + p];
            }
        }
        b->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, cnt, nr, 1.0, blk, nr, coeff, cnt, 0.0, v, cnt);
        b->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, cnt, nao, 1.0, ovlp, nao, v, cnt, 0.0, sv, cnt);
        for (int64_t k = 0; k < cnt; k++) {
            double nrm2 = 0.0;
            for (int64_t i = 0; i < nao; i++) {
                nrm2 += v[i * cnt + k] * sv[i * cnt + k];
            }
            const double inv_nrm = 1.0 / sqrt(nrm2 > _PG_NORM_FLOOR ? nrm2 : _PG_NORM_FLOOR);
            const int64_t j = cols[k];
            for (int64_t i = 0; i < nao; i++) {
                mo_out[i * nmo + j] = v[i * cnt + k] * inv_nrm;
            }
        }
        gdft_arena_free(bmark);
    }
    gdft_arena_free(mark);
    return 0;
}

int gdft_pg_symmetrize_space(const gdft_blas *bl, int64_t nao, int64_t nmo, int nirr,
    const int64_t *blk_off, const double *soao_blk, const double *ovlp,
    const double *mo, int check_orth, double tol, int proj_soao,
    double *mo_out, int64_t *nmo_out) {
    GDFT_SPAN_FN("sym");
    if (nao <= 0 || nmo <= 0 || nirr <= 0 || !blk_off || !soao_blk || !ovlp || !mo || !mo_out)
        return -1;
    const gdft_blas *b = bl ? bl : gdft_default_blas();
    if (!b || !b->dgemm || !b->dsyevd)
        return -1;
    const int64_t ncol_tot = blk_off[nirr];
    if (ncol_tot <= 0)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    double *mo_w = gdft_take((size_t)(nao * nmo) * sizeof(double));
    double *s_mo = gdft_take((size_t)(nao * nmo) * sizeof(double));
    double *mo1 = gdft_take((size_t)(nao * nmo) * sizeof(double));
    if (!mo_w || !s_mo || !mo1) {
        gdft_arena_free(mark);
        return -1;
    }
    memcpy(mo_w, mo, (size_t)(nao * nmo) * sizeof(double));
    b->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nmo, nao, 1.0, ovlp, nao, mo_w, nmo, 0.0, s_mo, nmo);
    if (check_orth) {
        const gdft_mark omark = gdft_arena_mark();
        double *moso = gdft_take((size_t)(nmo * nmo) * sizeof(double));
        double *x_mo = gdft_take((size_t)(nmo * nmo) * sizeof(double));
        double *mo_tmp = gdft_take((size_t)(nao * nmo) * sizeof(double));
        if (!moso || !x_mo || !mo_tmp) {
            gdft_arena_free(mark);
            return -1;
        }
        b->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, nao, 1.0, mo_w, nmo, s_mo, nmo, 0.0, moso, nmo);
        if (pg_orth_err(nmo, moso) > tol) {
            if (pg_lowdin_inv_sqrt(b, nmo, moso, x_mo) != 0) {
                gdft_arena_free(mark);
                return -1;
            }
            b->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nmo, nmo, 1.0, mo_w, nmo, x_mo, nmo, 0.0, mo_tmp, nmo);
            memcpy(mo_w, mo_tmp, (size_t)(nao * nmo) * sizeof(double));
            b->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nmo, nao, 1.0, ovlp, nao, mo_w, nmo, 0.0, s_mo, nmo);
        }
        gdft_arena_free(omark);
    }
    int64_t kept = 0;
    for (int r = 0; r < nirr; r++) {
        const int64_t col0 = blk_off[r];
        const int64_t nr = blk_off[r + 1] - col0;
        if (nr <= 0)
            continue;
        const gdft_mark bmark = gdft_arena_mark();
        double *csym = gdft_take((size_t)(nao * nr) * sizeof(double));
        double *s_csym = gdft_take((size_t)(nao * nr) * sizeof(double));
        double *ov_so = gdft_take((size_t)(nr * nr) * sizeof(double));
        double *moso_r = gdft_take((size_t)(nr * nmo) * sizeof(double));
        double *dm = gdft_take((size_t)(nr * nr) * sizeof(double));
        double *x_so = gdft_take((size_t)(nr * nr) * sizeof(double));
        double *tmp_r = gdft_take((size_t)(nr * nr) * sizeof(double));
        double *h_so = gdft_take((size_t)(nr * nr) * sizeof(double));
        double *evals = gdft_take((size_t)nr * sizeof(double));
        double *evecs = gdft_take((size_t)(nr * nr) * sizeof(double));
        if (!csym || !s_csym || !ov_so || !moso_r || !dm || !x_so || !tmp_r || !h_so || !evals || !evecs) {
            gdft_arena_free(mark);
            return -1;
        }
        pg_slice_cols(nao, ncol_tot, col0, nr, soao_blk, csym);
        b->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nr, nao, 1.0, ovlp, nao, csym, nr, 0.0, s_csym, nr);
        b->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nr, nr, nao, 1.0, csym, nr, s_csym, nr, 0.0, ov_so, nr);
        b->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nr, nmo, nao, 1.0, csym, nr, s_mo, nmo, 0.0, moso_r, nmo);
        b->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nr, nr, nmo, 1.0, moso_r, nmo, moso_r, nmo, 0.0, dm, nr);
        double tr = 0.0;
        for (int64_t i = 0; i < nr; i++)
            tr += dm[i * nr + i];
        if (tr <= _PG_SPACE_TR_CUT) {
            gdft_arena_free(bmark);
            continue;
        }
        if (pg_lowdin_inv_sqrt(b, nr, ov_so, x_so) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        b->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nr, nr, nr, 1.0, dm, nr, x_so, nr, 0.0, tmp_r, nr);
        b->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nr, nr, nr, 1.0, x_so, nr, tmp_r, nr, 0.0, h_so, nr);
        if (gdft_eigh_cols(b, nr, h_so, evals, evecs) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        int64_t nk = 0;
        for (int64_t k = 0; k < nr; k++) {
            if (fabs(1.0 - evals[k]) < _PG_SPACE_EV_TOL)
                nk++;
        }
        if (nk == 0) {
            gdft_arena_free(bmark);
            continue;
        }
        double *ev_k = gdft_take((size_t)(nr * nk) * sizeof(double));
        double *u_k = gdft_take((size_t)(nr * nk) * sizeof(double));
        double *orb = gdft_take((size_t)(nao * nk) * sizeof(double));
        double *s_orb = gdft_take((size_t)(nao * nk) * sizeof(double));
        double *ov_ir = gdft_take((size_t)(nk * nk) * sizeof(double));
        if (!ev_k || !u_k || !orb || !s_orb || !ov_ir) {
            gdft_arena_free(mark);
            return -1;
        }
        int64_t dst_c = 0;
        for (int64_t k = 0; k < nr; k++) {
            if (fabs(1.0 - evals[k]) < _PG_SPACE_EV_TOL) {
                for (int64_t i = 0; i < nr; i++)
                    ev_k[i * nk + dst_c] = evecs[i * nr + k];
                dst_c++;
            }
        }
        b->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nr, nk, nr, 1.0, x_so, nr, ev_k, nk, 0.0, u_k, nk);
        b->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nk, nr, 1.0, csym, nr, u_k, nk, 0.0, orb, nk);
        if (proj_soao) {
            double *proj = gdft_take((size_t)(nr * nk) * sizeof(double));
            double *orb_p = gdft_take((size_t)(nao * nk) * sizeof(double));
            if (!proj || !orb_p) {
                gdft_arena_free(mark);
                return -1;
            }
            b->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nr, nk, nao, 1.0, csym, nr, orb, nk, 0.0, proj, nk);
            b->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nk, nr, 1.0, csym, nr, proj, nk, 0.0, orb_p, nk);
            memcpy(orb, orb_p, (size_t)(nao * nk) * sizeof(double));
        }
        b->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nk, nao, 1.0, ovlp, nao, orb, nk, 0.0, s_orb, nk);
        b->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nk, nk, nao, 1.0, orb, nk, s_orb, nk, 0.0, ov_ir, nk);
        if (pg_orth_err(nk, ov_ir) > tol) {
            double *x_ir = gdft_take((size_t)(nk * nk) * sizeof(double));
            double *orb_o = gdft_take((size_t)(nao * nk) * sizeof(double));
            if (!x_ir || !orb_o || pg_lowdin_inv_sqrt(b, nk, ov_ir, x_ir) != 0) {
                gdft_arena_free(mark);
                return -1;
            }
            b->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nk, nk, 1.0, orb, nk, x_ir, nk, 0.0, orb_o, nk);
            memcpy(orb, orb_o, (size_t)(nao * nk) * sizeof(double));
        }
        if (kept + nk <= nmo) {
            for (int64_t i = 0; i < nao; i++) {
                memcpy(mo1 + i * nmo + kept, orb + i * nk, (size_t)nk * sizeof(double));
            }
        }
        kept += nk;
        gdft_arena_free(bmark);
    }
    if (kept == 0) {
        memcpy(mo_out, mo_w, (size_t)(nao * nmo) * sizeof(double));
        if (nmo_out)
            *nmo_out = nmo;
        gdft_arena_free(mark);
        return 0;
    }
    if (kept != nmo) {
        if (nmo_out)
            *nmo_out = kept;
        gdft_arena_free(mark);
        return -2;
    }
    double *ov_orig = gdft_take((size_t)(nmo * nmo) * sizeof(double));
    unsigned char *used = gdft_take_zeros((size_t)nmo);
    if (!ov_orig || !used) {
        gdft_arena_free(mark);
        return -1;
    }
    b->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, nao, 1.0, s_mo, nmo, mo1, nmo, 0.0, ov_orig, nmo);
    for (int64_t i = 0; i < nmo; i++) {
        int64_t best_j = 0;
        double best_v = -1.0;
        for (int64_t j = 0; j < nmo; j++) {
            if (!used[j]) {
                const double av = fabs(ov_orig[i * nmo + j]);
                if (av > best_v) {
                    best_v = av;
                    best_j = j;
                }
            }
        }
        used[best_j] = 1;
        for (int64_t a = 0; a < nao; a++) {
            mo_out[a * nmo + i] = mo1[a * nmo + best_j];
        }
    }
    if (nmo_out)
        *nmo_out = nmo;
    gdft_arena_free(mark);
    return 0;
}
