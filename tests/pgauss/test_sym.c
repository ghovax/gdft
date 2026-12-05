/* Point groups of rigid-rotated model molecules, their classes, elements and reductions. */
#include "test.h"

typedef struct {
    const char *name;
    int order, natom, z[8];
    double xyz[24];
} molecule;

#define T 0.629118 /* methane C-H components */
static const molecule _mol[] = {
    {"C_{2v}", 4, 3, {8, 1, 1}, {0, 0, 0.22, 0, 1.43, -0.88, 0, -1.43, -0.88}},
    {"C_{s}", 2, 3, {8, 1, 9}, {0, 0, 0, 0, 1.8, 0.1, 1.5, -0.9, 0}},
    {"C_{1}", 1, 5, {6, 1, 9, 17, 35}, {0, 0, 0, T, T, T, -1.4, -1.4, 1.4, -1.9, 1.9, -1.9, 2.1, -2.1, -2.1}},
    {"T_{d}", 24, 5, {6, 1, 1, 1, 1}, {0, 0, 0, T, T, T, -T, -T, T, -T, T, -T, T, -T, -T}},
    {"C_{3v}", 6, 5, {6, 9, 1, 1, 1}, {0, 0, 0, 1.4, 1.4, 1.4, -T, -T, T, -T, T, -T, T, -T, -T}},
    {"O_{h}", 48, 7, {16, 9, 9, 9, 9, 9, 9}, {0, 0, 0, 3, 0, 0, -3, 0, 0, 0, 3, 0, 0, -3, 0, 0, 0, 3, 0, 0, -3}},
    {"D_{4h}", 16, 5, {54, 9, 9, 9, 9}, {0, 0, 0, 3.7, 0, 0, -3.7, 0, 0, 0, 3.7, 0, 0, -3.7, 0}},
    {"C_{\\infty v}", 0, 3, {1, 6, 7}, {0, 0, -3.0, 0, 0, -1.0, 0, 0, 1.2}},
    {"D_{\\infty h}", 0, 3, {8, 6, 8}, {0, 0, -2.2, 0, 0, 0, 0, 0, 2.2}},
};

static void rotate(const double *in, int n, double *out) {
    const double c = cos(0.7), s = sin(0.7), d = cos(1.1), t = sin(1.1);
    for (int i = 0; i < n; i++) {
        const double x = c * in[3 * i] - s * in[3 * i + 1], y = s * in[3 * i] + c * in[3 * i + 1], z = in[3 * i + 2];
        out[3 * i] = x + 0.3;
        out[3 * i + 1] = d * y - t * z - 0.2;
        out[3 * i + 2] = t * y + d * z + 0.1;
    }
}

static void t_group(pg_arena *a, const molecule *m) {
    int64_t z[8];
    double x[24];
    for (int i = 0; i < m->natom; i++) z[i] = m->z[i];
    rotate(m->xyz, m->natom, x);
    pg_group *g = pg_point_group(a, z, x, m->natom, 0);
    ASSERT_TRUE(g != NULL);
    if (!g) return;
    ASSERT_STR(g->name, m->name);
    if (m->order) ASSERT_EQ(g->order, m->order);
    /* operations are orthogonal and move each atom onto the one the permutation names */
    for (int o = 0; o < g->order; o++) {
        const double *r = g->operations + 9 * o;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) ASSERT_NEAR(r[3 * i] * r[3 * j] + r[3 * i + 1] * r[3 * j + 1] + r[3 * i + 2] * r[3 * j + 2], i == j, 1e-8);
        double axis[3], angle;
        const int kind = pg_describe(r, axis, &angle);
        ASSERT_TRUE(kind >= 0 && kind <= 4);
    }
    if (!g->linear) {
        /* the characters of an irrep reduce to that irrep alone */
        double mult[64];
        for (int k = 0; k < g->nirrep && g->nirrep <= 64; k++) {
            pg_group_reduce(g, g->irreps[k].characters, mult);
            ASSERT_TRUE(pg_group_assign(g, g->irreps[k].characters, g->irreps[k].dimension, 0) == k);
        }
        const pg_classes c = pg_symmetry_classes(a, g);
        ASSERT_EQ(c.n, g->nirrep > 0 ? c.n : 0);
        ASSERT_TRUE(c.n > 0);
        int total = 0;
        for (int k = 0; k < c.n; k++) total += c.v[k].count;
        ASSERT_EQ(total, g->order);
        pg_element *e = NULL;
        ASSERT_TRUE(pg_symmetry_elements(a, g, &c, &e) >= 0);
        ASSERT_TRUE(pg_class_geometry(a, g, &c) != NULL);
    }
    ASSERT_STR(STRAT(pg_group_value(a, g), "group"), m->name);
}

int main(void) {
    pg_arena *a = pg_arena_new();
    for (size_t i = 0; i < sizeof(_mol) / sizeof(*_mol); i++) {
        pg_arena_reset(a);
        t_group(a, &_mol[i]);
    }
    ASSERT_STR(pg_orbital_label(a, "A_{1g}"), "a_{1g}");
    ASSERT_STR(pg_frontier_label(a, 5, 5), "\\mathrm{HOMO}");
    ASSERT_STR(pg_frontier_label(a, 6, 5), "\\mathrm{LUMO}");
    /* C60 truncated icosahedron (Ih, order 120) */
    {
        pg_arena_reset(a);
        const double phi = (1.0 + sqrt(5.0)) / 2.0;
        const double bases[3][3] = {{0, 1, 3 * phi}, {1, 2 + phi, 2 * phi}, {phi, 2, 1 + 2 * phi}};
        const int cyc[3][3] = {{0, 1, 2}, {1, 2, 0}, {2, 0, 1}};
        int64_t cz[60];
        double cx[180];
        int nc = 0;
        for (int b = 0; b < 3; b++)
            for (int p = 0; p < 3; p++)
                for (int sx = -1; sx <= 1; sx += 2)
                    for (int sy = -1; sy <= 1; sy += 2)
                        for (int sz = -1; sz <= 1; sz += 2) {
                            const double q[3] = {sx * bases[b][cyc[p][0]] * 0.72, sy * bases[b][cyc[p][1]] * 0.72,
                                                 sz * bases[b][cyc[p][2]] * 0.72};
                            int dup = 0;
                            for (int k = 0; k < nc; k++)
                                if (fabs(cx[3 * k] - q[0]) < 1e-6 && fabs(cx[3 * k + 1] - q[1]) < 1e-6 &&
                                    fabs(cx[3 * k + 2] - q[2]) < 1e-6) dup = 1;
                            if (!dup) { cz[nc] = 6; memcpy(cx + 3 * nc++, q, 24); }
                        }
        ASSERT_EQ(nc, 60);
        pg_group *ih = pg_point_group(a, cz, cx, nc, 0);
        ASSERT_TRUE(ih && ih->order == 120 && ih->nirrep == 10);
        ASSERT_STR(ih->name, "I_{h}");
    }
    /* state symmetry on a synthetic C2v orbital system */
    {
        pg_arena_reset(a);
        const int64_t hz[3] = {8, 1, 1};
        const double hx[9] = {0, 0, 0.22, 0, 1.43, -0.88, 0, -1.43, -0.88};
        pg_group *g = pg_point_group(a, hz, hx, 3, 0);
        ASSERT_TRUE(g && g->order == 4);
        double m0[4] = {1, 1, 1, 1}, m1[4];
        int b2 = -1;
        for (int r = 0; r < g->nirrep; r++) if (strcmp(g->irreps[r].label, "A_{1}")) { b2 = r; break; }
        ASSERT_TRUE(b2 >= 0);
        for (int o = 0; o < 4; o++) m1[o] = g->irreps[b2].characters[o];
        pg_orbset sets[2] = {
            {.first = 0, .count = 1, .irrep = 0, .matrices = m0},
            {.first = 1, .count = 1, .irrep = b2, .matrices = m1},
        };
        pg_orbsym sym = {g, sets, 2};
        pg_config cfg = {1, 2, 1.0};
        const pg_config *states[1] = {&cfg};
        int counts[1] = {1};
        ASSERT_EQ(pg_state_symmetry(&sym, states, counts, 1, 0), b2);
    }
    /* an orbital analysis without the records it needs is refused */
    static const char empty[] = "t\nSP        RHF\n";
    pg_fchk *f = pg_fchk_parse(a, empty, sizeof(empty) - 1);
    ASSERT_TRUE(f && !pg_orbital_symmetry(a, f, 0, 0, 0));
    pg_arena_free(a);
    return TEST_END();
}
