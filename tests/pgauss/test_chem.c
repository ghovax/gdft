/* Elements, internal coordinates, XYZ and SDF. */
#include "test.h"

static void t_geom(pg_arena *a) {
    ASSERT_STR(pg_symbol(1), "H");
    ASSERT_STR(pg_symbol(PG_NELEM), "Og");
    ASSERT_TRUE(pg_symbol(0) == NULL && pg_symbol(PG_NELEM + 1) == NULL);
    ASSERT_EQ(pg_atomic_number("cL", 2), 17);
    ASSERT_EQ(pg_atomic_number("Xx", 2), 0);
    const double x[12] = {1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1};
    const int at[4] = {1, 2, 3, 4}, bad[2] = {1, 5};
    ASSERT_NEAR(pg_measure("R", at, 2, x, 4), 1, 1e-14);
    ASSERT_NEAR(pg_measure("A", at, 3, x, 4), M_PI / 2, 1e-14);
    ASSERT_NEAR(fabs(pg_dihedral(x, 4, at)), 90, 1e-12);
    ASSERT_NEAR(pg_measure("XCntr", at, 0, x, 4), 0.25, 1e-14);
    ASSERT_TRUE(isnan(pg_measure("R", bad, 2, x, 4)));
    const int twice[4] = {1, 2, 2, 3};
    ASSERT_TRUE(isnan(pg_dihedral(x, 4, twice)));
    const int first[3] = {1, 2, 3}, second[3] = {2, 3, 4};
    ASSERT_NEAR(pg_plane_angle(x, first, 3, second, 3), 90, 1e-10);
    const int z[2] = {8, 1}, charge = -1, mult = 1;
    const double g[6] = {0, 0, 0, 0, 0, 0.97};
    const char *xyz = pg_xyz_frames(a, z, 2, g, 1, &charge, &mult);
    ASSERT_TRUE(xyz != NULL);
    int *numbers;
    double *back;
    ASSERT_EQ(pg_parse_xyz(a, xyz, strlen(xyz), &numbers, &back), 2);
    ASSERT_EQ(numbers[0], 8);
    ASSERT_NEAR(back[5], 0.97, 1e-9);
    ASSERT_EQ(pg_parse_xyz(a, "junk", 4, &numbers, &back), -1);
    const int none[1] = {0};
    ASSERT_TRUE(pg_xyz_frames(a, none, 1, g, 1, NULL, NULL) == NULL);
}

static void t_sdf(pg_arena *a) {
    static const char v2[] =
        "water\n  prog    1129262300\n\n  3  2  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.1173 O   0  0  0  0  0  0\n"
        "    0.0000    0.7572   -0.4692 H   0  0  0  0  0  0\n"
        "    0.0000   -0.7572   -0.4692 H   0  0  0  0  0  0\n"
        "  1  2  1  0\n  1  3  1  0\nM  END\n> <name>\nwater\n\n$$$$\n";
    pg_val *r = pg_parse_sdf(a, v2, sizeof(v2) - 1);
    ASSERT_EQ(pg_len(r), 1);
    ASSERT_STR(STRAT(r, "0.title"), "water");
    ASSERT_STR(STRAT(r, "0.written"), "2026-11-29T23:00:00");
    ASSERT_EQ(NUMAT(r, "0.bonds"), 2);
    ASSERT_EQ(pg_fi(pg_path(r, "0.numbers"), 0), 8);
    ASSERT_NEAR(pg_fi(pg_path(r, "0.coordinates"), 7), -0.7572, 1e-12);
    ASSERT_STR(STRAT(r, "0.properties.name"), "water");
    static const char v3[] =
        "t\n\n\n  0  0  0     0  0            999 V3000\nM  V30 BEGIN CTAB\nM  V30 COUNTS 1 0 0 0 0\n"
        "M  V30 BEGIN ATOM\nM  V30 1 C 1.0 2.0 3.0 0\nM  V30 END ATOM\nM  V30 END CTAB\nM  END\n";
    r = pg_parse_sdf(a, v3, sizeof(v3) - 1);
    ASSERT_EQ(pg_len(r), 1);
    ASSERT_EQ(pg_fi(pg_path(r, "0.numbers"), 0), 6);
    ASSERT_NEAR(pg_fi(pg_path(r, "0.coordinates"), 2), 3, 0);
    static const char unknown[] = "t\n\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 Qq  0\n";
    ASSERT_TRUE(pg_parse_sdf(a, unknown, sizeof(unknown) - 1) == NULL);
    ASSERT_TRUE(pg_read_sdf(a, "/nonexistent.sdf") == NULL);
    double values[3] = {0};
    ASSERT_TRUE(!pg_atom_values("x", values, 3));
}

int main(void) {
    pg_arena *a = pg_arena_new();
    t_geom(a);
    t_sdf(a);
    pg_arena_free(a);
    return TEST_END();
}
