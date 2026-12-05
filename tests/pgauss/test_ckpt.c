/* Formatted checkpoints, cubes, inflate and npz archives. */
#include "test.h"
#include "npz_data.h"
#include <stdlib.h>

static const char _fchk[] =
    "water frequencies\n"
    "Freq      RB3LYP                                                      STO-3G\n"
    "Number of atoms                            I                3\n"
    "Number of alpha electrons                  I                5\n"
    "Total Energy                               R     -7.500000000000000E+01\n"
    "Atomic numbers                             I   N=           3\n"
    "           8           1           1\n"
    "Current cartesian coordinates              R   N=           9\n"
    "  0.00000000E+00  0.00000000E+00  2.20000000E-01  0.00000000E+00  1.43000000E+00\n"
    " -8.80000000E-01  0.00000000E+00 -1.43000000E+00 -8.80000000E-01\n"
    "Route                                      C   N=           2\n"
    "#p b3lyp/sto-3g freq\n"
    "Vib-E2                                     R   N=          12\n"
    "  1.60000000E+03  3.70000000E+03  3.80000000E+03  1.00000000E+00  1.10000000E+00\n"
    "  1.20000000E+00  2.00000000E+00  3.00000000E+00  4.00000000E+00  5.00000000E+00\n"
    "  6.00000000E+00  7.00000000E+00\n"
    "Vib-Modes                                  R   N=          27\n"
    "  1.0E-01  0.0E+00  0.0E+00  0.0E+00  0.0E+00  0.0E+00  0.0E+00  0.0E+00  0.0E+00\n"
    "  0.0E+00  2.0E-01  0.0E+00  0.0E+00  0.0E+00  0.0E+00  0.0E+00  0.0E+00  0.0E+00\n"
    "  0.0E+00  0.0E+00  3.0E-01  0.0E+00  0.0E+00  0.0E+00  0.0E+00  0.0E+00  0.0E+00\n";

static void t_fchk(pg_arena *a) {
    pg_fchk *f = pg_fchk_parse(a, _fchk, sizeof(_fchk) - 1);
    ASSERT_TRUE(f != NULL);
    if (!f) return;
    ASSERT_STR(f->title, "water frequencies");
    ASSERT_STR(f->type, "Freq");
    ASSERT_STR(f->method, "RB3LYP");
    ASSERT_STR(f->basis, "STO-3G");
    ASSERT_EQ(pg_fchk_int(f, "Number of atoms", -1), 3);
    ASSERT_NEAR(pg_fchk_real(f, "Total Energy", 0), -75, 0);
    ASSERT_NEAR(pg_fchk_real(f, "Absent", 4), 4, 0);
    ASSERT_TRUE(!pg_fchk_find(f, "Route")); /* character records are skipped */
    size_t n;
    ASSERT_TRUE(pg_fchk_ints(f, "Total Energy", &n) == NULL && n == 0);
    const double *x = pg_fchk_reals(f, "Current cartesian coordinates", &n);
    ASSERT_EQ(n, 9);
    ASSERT_NEAR(x[8], -0.88, 0);
    pg_geom g;
    ASSERT_EQ(pg_fchk_geometry(f, &g), 0);
    ASSERT_EQ(g.natom, 3);
    pg_vib v;
    ASSERT_EQ(pg_fchk_vibrations(f, &v), 1);
    ASSERT_EQ(v.nmode, 3);
    ASSERT_NEAR(v.frequency[1], 3700, 0);
    ASSERT_NEAR(v.intensity[2], 7, 0);
    const char *frames = pg_vib_trajectory(a, &v, 1, 0.3, 8);
    ASSERT_TRUE(frames != NULL);
    int *z;
    double *xyz;
    if (frames) ASSERT_EQ(pg_parse_xyz(a, frames, strlen(frames), &z, &xyz), 3);
    ASSERT_TRUE(!pg_vib_trajectory(a, &v, 4, 0.3, 8));
    ASSERT_TRUE(!pg_vib_trajectory(a, &v, 1, 0.3, 2));
    pg_irc irc;
    ASSERT_EQ(pg_fchk_irc(a, f, &irc), 0);
    ASSERT_EQ(pg_fchk_nspin(f), 1);
    ASSERT_TRUE(!pg_fchk_is_nto(f));
    ASSERT_EQ(NUMAT(pg_fchk_value(a, f), "Number of alpha electrons"), 5);
    static const char *const bad[] = {
        "t\nl\nAtomic numbers                             I   N=           3\n           8           1\n",
        "t\nl\nAtomic numbers                             I   N=           1\n           8           1\n",
        "t\nl\nNumber of atoms                            I   N=999999999999\n           8\n",
        "t\nl\nTotal Energy                               R     abc\n"};
    for (size_t i = 0; i < sizeof(bad) / sizeof(*bad); i++) ASSERT_TRUE(!pg_fchk_parse(a, bad[i], strlen(bad[i])));
    static const char special[] = "t\nl\nSpecial                                    R   N=           3\n  NaN  -Infinity  Inf\n";
    pg_fchk *s = pg_fchk_parse(a, special, sizeof(special) - 1);
    ASSERT_TRUE(s != NULL);
    const double *y = s ? pg_fchk_reals(s, "Special", &n) : NULL;
    ASSERT_TRUE(y && isnan(y[0]) && y[1] == -INFINITY && y[2] == INFINITY);
    ASSERT_TRUE(pg_fchk_parse(a, "", 0) != NULL);
    /* every truncation either parses or is refused */
    for (size_t cut = 0; cut < sizeof(_fchk) - 1; cut += 11) pg_fchk_parse(a, _fchk, cut);
    ASSERT_TRUE(!pg_fchk_read(a, "/nonexistent.fchk"));
}

static const char _cube[] =
    "title\ndensity\n"
    "    1    0.000000    0.000000    0.000000\n"
    "    2    0.500000    0.000000    0.000000\n"
    "    2    0.000000    0.500000    0.000000\n"
    "    3    0.000000    0.000000    0.500000\n"
    "    1    1.000000    0.000000    0.000000    0.100000\n"
    "  1.0E+00  2.0E+00  3.0E+00  4.0E+00  5.0E+00  6.0E+00\n"
    "  7.0E+00  8.0E+00  9.0E+00  1.0E+01  1.1E+01 -1.2E+01\n";

static void t_cube(pg_arena *a) {
    pg_cube *c = pg_cube_parse(a, _cube, sizeof(_cube) - 1);
    ASSERT_TRUE(c != NULL);
    if (!c) return;
    ASSERT_EQ(c->natom, 1);
    ASSERT_EQ(c->ndata, 12);
    ASSERT_EQ(c->nval, 1);
    pg_cube_stats s;
    pg_cube_measure(c, &s);
    ASSERT_NEAR(s.minimum, -12, 0);
    ASSERT_NEAR(s.maximum, 11, 0);
    ASSERT_NEAR(s.sum, 54, 1e-12);
    ASSERT_NEAR(s.integral, 54 * 0.125, 1e-12);
    ASSERT_TRUE(s.finite);
    const double at[3] = {0, 0, 0.1 * PG_BOHR_ANGSTROM};
    ASSERT_NEAR(pg_cube_registration(c, at, 1), 0, 1e-12);
    ASSERT_TRUE(isinf(pg_cube_registration(c, at, 2)));
    pg_cube *d = pg_cube_parse(a, _cube, sizeof(_cube) - 1);
    ASSERT_TRUE(d != NULL);
    if (d) {
        ASSERT_TRUE(pg_cube_same_grid(c, d));
        for (size_t i = 0; i < c->ndata; i++) ASSERT_NEAR(d->data[i], c->data[i], 0);
    }
    /* orbital cube with nid (signed_atoms < 0), including nid == 9 boundary, parsed in memory */
    {
        char buf9[4096];
        int pos = snprintf(buf9, sizeof(buf9),
            "orb cube\nmo\n"
            "   -1  0.000000  0.000000  0.000000\n"
            "    2  0.500000  0.000000  0.000000\n"
            "    2  0.000000  0.500000  0.000000\n"
            "    3  0.000000  0.000000  0.500000\n"
            "    1  1.000000  0.000000  0.000000  0.100000\n"
            "    9    1    2    3    4    5    6    7    8    9\n");
        for (int i = 0; i < 12 * 9; i++) {
            pos += snprintf(buf9 + pos, sizeof(buf9) - (size_t)pos, " %d.0%s", i + 1, ((i + 1) % 6 == 0) ? "\n" : "");
        }
        pg_cube *r9 = pg_cube_parse(a, buf9, (size_t)pos);
        ASSERT_TRUE(r9 && r9->nid == 9 && r9->nval == 9 && r9->ndata == 108);
        if (r9) for (int i = 0; i < 9; i++) ASSERT_EQ(r9->ids[i], i + 1);
    }
    ASSERT_TRUE(!pg_cube_parse(a, _cube, sizeof(_cube) - 20)); /* incomplete */
    const char *extra = pg_fmt(a, "%s 1.0\n", _cube);
    ASSERT_TRUE(!pg_cube_parse(a, extra, strlen(extra)));
}

static void t_inflate(void) {
    static const char text[] = "hello hello hello hello pgauss pgauss";
    unsigned char out[64];
    ASSERT_EQ(pg_inflate(deflated, sizeof(deflated), out, sizeof(text) - 1), 0);
    ASSERT_TRUE(!memcmp(out, text, sizeof(text) - 1));
    ASSERT_TRUE(pg_inflate(deflated, sizeof(deflated), out, sizeof(text)) != 0);
    ASSERT_TRUE(pg_inflate(deflated, sizeof(deflated), out, 5) != 0);
    ASSERT_TRUE(pg_inflate(deflated, sizeof(deflated) / 2, out, sizeof(text) - 1) != 0);
}

static void t_npz(pg_arena *a, const unsigned char *data, size_t n, int whole) {
    pg_npz *z = pg_npz_parse(a, data, n);
    if (!whole) {
        ASSERT_TRUE(!z);
        return;
    }
    ASSERT_TRUE(z && z->n == 2);
    if (!z) return;
    const pg_npy *x = pg_npz_find(z, "x"), *k = pg_npz_find(z, "k");
    ASSERT_TRUE(x && k && !pg_npz_find(z, "y"));
    if (!x || !k) return;
    ASSERT_EQ(x->ndim, 2);
    ASSERT_EQ(x->shape[1], 3);
    for (int i = 0; i < 6; i++) {
        ASSERT_NEAR(x->data[i], i, 0);
        ASSERT_NEAR(k->data[i], i, 0); /* column-major input comes out row-major */
    }
}

int main(void) {
    pg_arena *a = pg_arena_new();
    t_fchk(a);
    t_cube(a);
    t_inflate();
    t_npz(a, npz_stored, sizeof(npz_stored), 1);
    t_npz(a, npz_deflated, sizeof(npz_deflated), 1);
    t_npz(a, npz_stored, sizeof(npz_stored) / 2, 0);
    pg_arena_free(a);
    return TEST_END();
}
