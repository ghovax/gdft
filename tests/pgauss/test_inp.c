/* Inputs, ModRedundant, connectivity, atom selections and generalized internal coordinates. */
#include "test.h"
#include <stdlib.h>

#define LINE(s) pg_modredundant_line(a, (s), strlen(s), 1)
#define GIC(s) pg_gic_line(a, (s), strlen(s), 1)

static pg_span span(const char *s) { return (pg_span){s, strlen(s)}; }

static void t_modredundant(pg_arena *a) {
    pg_val *e = LINE("D 13 4 3 14 S 9 -10.0");
    ASSERT_STR(STRAT(e, "type"), "D");
    ASSERT_STR(STRAT(e, "action"), "scan");
    ASSERT_STR(STRAT(e, "measure"), "dihedral");
    ASSERT_STR(STRAT(e, "unit"), "degree");
    ASSERT_EQ(NUMAT(e, "steps"), 9);
    ASSERT_NEAR(NUMAT(e, "step"), -10, 0);
    ASSERT_EQ(pg_fi(pg_get(e, "atoms"), 3), 14);
    static const char *const implied[][2] = {{"3", "X"}, {"1 2 F", "B"}, {"1 2 3", "A"}, {"1 2 3 4 K", "D"}};
    for (int i = 0; i < 4; i++) ASSERT_STR(STRAT(LINE(implied[i][0]), "type"), implied[i][1]);
    ASSERT_STR(STRAT(LINE("1 2 F"), "action"), "freeze");
    ASSERT_STR(STRAT(LINE("B 1 2"), "action"), "add");
    const pg_span lines[] = {span("B 1 2 F"), span("A 2 1 3")};
    pg_val *section = pg_modredundant_section(a, lines, 2);
    ASSERT_TRUE(section != NULL);
    const double water[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    ASSERT_EQ(pg_len(section), 2);
    pg_val *values = pg_modredundant_values(a, section, water, 3);
    ASSERT_NEAR(NUMAT(values, "0"), 1, 1e-12);
    ASSERT_EQ(pg_len(pg_modredundant_problems(a, section, 3)), 0);
    ASSERT_TRUE(pg_len(pg_modredundant_problems(a, section, 2)) > 0); /* atom 3 of a two-atom molecule */
    ASSERT_EQ(pg_len(pg_modredundant_problems(a, section, -1)), 0);
}

static void t_gic(pg_arena *a) {
    pg_val *e = GIC("Bond2=R[1,3]");
    ASSERT_STR(STRAT(e, "label"), "Bond2");
    const pg_span lines[] = {span("OHSym1=(R(1,2)+R(1,3))/sqrt(2)"), span("OHSym2=(R(1,2)-R(1,3))/sqrt(2)"), span("HOH=A(2,1,3)")};
    pg_val *entries = pg_gic_section(a, lines, 3);
    ASSERT_EQ(pg_len(entries), 3);
    ASSERT_EQ(pg_len(pg_gic_problems(a, entries, 3)), 0);
    ASSERT_TRUE(pg_len(pg_gic_problems(a, entries, 2)) > 0);
    const double water[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    pg_val *v = pg_gic_values(a, entries, water, 3);
    ASSERT_NEAR(pg_f(pg_get(v, "ohsym1")), sqrt(2.0) / PG_BOHR_ANGSTROM, 1e-10);
    ASSERT_NEAR(pg_f(pg_get(v, "ohsym2")), 0, 1e-10);
    ASSERT_NEAR(pg_f(pg_get(v, "hoh")), M_PI / 2, 1e-10);
    ASSERT_TRUE(pg_gic_latex(a, "(R(1,2)+R(1,3))/sqrt(2)") != NULL);
    ASSERT_TRUE(pg_gic_latex(a, "(((") == NULL);
}

static void t_connectivity(pg_arena *a) {
    const pg_span lines[] = {span("1 2 1.0 3 1.5"), span("2"), span("3")};
    pg_val *c = pg_connectivity(a, lines, 3);
    ASSERT_EQ(pg_len(c), 3);
    ASSERT_NEAR(NUMAT(c, "0.bonds.1.order"), 1.5, 0);
    const pg_span rules[] = {span("noatoms atoms=H")};
    pg_val *sel = pg_atom_selection(a, rules, 1);
    const int water[3] = {8, 1, 1};
    ASSERT_EQ(pg_len(sel), 2);
    ASSERT_STR(pg_json(a, pg_resolve_selection(a, sel, water, 3), NULL), "[2,3]");
}

static const char _input[] =
    "%chk=w.chk\n#p b3lyp/6-31g(d) opt=modredundant geom=connectivity freq\n\nwater\n\n0 1\n"
    "O 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n\n1 2 1.0 3 1.0\n2\n3\n\nB 1 2 F\n\n"
    "--Link1--\n#p hf/sto-3g geom=check guess=read\n\nsecond\n\n-1 2\n\n";

static void t_gjf(pg_arena *a) {
    pg_val *jobs = pg_parse_gjf(a, _input, sizeof(_input) - 1);
    ASSERT_EQ(pg_len(jobs), 2);
    ASSERT_STR(STRAT(jobs, "0.links.0.commands.%chk"), "w.chk");
    ASSERT_STR(STRAT(jobs, "0.archive.title"), "water");
    ASSERT_EQ(NUMAT(jobs, "0.charge"), 0);
    ASSERT_EQ(NUMAT(jobs, "1.charge"), -1);
    ASSERT_EQ(NUMAT(jobs, "1.multiplicity"), 2);
    ASSERT_EQ(LENAT(jobs, "0.geometries.0.atomic_numbers"), 3);
    ASSERT_NEAR(pg_fi(pg_path(jobs, "0.geometries.0.vectors.1"), 1), 0.7572, 0);
    ASSERT_EQ(LENAT(jobs, "0.connectivity"), 3);
    ASSERT_STR(STRAT(jobs, "0.modredundant.entries.0.action"), "freeze");
    ASSERT_EQ(LENAT(jobs, "1.geometries"), 0);

    /* the same jobs with CRLF line ends in memory */
    char crlf[sizeof(_input) * 2];
    size_t clen = 0;
    for (size_t i = 0; i < sizeof(_input) - 1; i++) {
        if (_input[i] == '\n') crlf[clen++] = '\r';
        crlf[clen++] = _input[i];
    }
    crlf[clen] = '\0';
    pg_val *again = pg_parse_gjf(a, crlf, clen);
    ASSERT_STR(pg_json(a, again, NULL), pg_json(a, jobs, NULL));
    ASSERT_TRUE(pg_read_gjf(a, "/nonexistent.gjf") == NULL);
}

int main(void) {
    pg_arena *a = pg_arena_new();
    t_modredundant(a);
    t_gic(a);
    t_connectivity(a);
    t_gjf(a);
    pg_arena_free(a);
    return TEST_END();
}
