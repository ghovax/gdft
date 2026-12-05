/* Route sections and the requests read from them. */
#include "test.h"

#define J(v) pg_json(a, (v), NULL)

int main(void) {
    pg_arena *a = pg_arena_new();
    ASSERT_STR(J(pg_route_keywords(a, "#p b3lyp/6-31G(d,p) Opt = (TS, CalcFC) Freq SCRF(IEFPCM,Solvent=Water) Stable")),
               "[[\"b3lyp/6-31G(d,p)\",\"\"],[\"Opt\",\"(TS, CalcFC)\"],[\"Freq\",\"\"],[\"SCRF\",\"(IEFPCM,Solvent=Water)\"],[\"Stable\",\"\"]]");
    ASSERT_STR(J(pg_route_keywords(a, "#p CIS(NStates=4)/6-31G(d) CASSCF(4,4)/6-31+G(d,p) ONIOM(B3LYP/6-31G(d):UFF)")),
               "[[\"CIS\",\"(NStates=4)\"],[\"CIS/6-31G(d)\",\"\"],[\"CASSCF\",\"(4,4)\"],[\"CASSCF/6-31+G(d,p)\",\"\"],[\"ONIOM\",\"(B3LYP/6-31G(d):UFF)\"]]");
    pg_val *r = pg_request(a, "#p TD(NStates=6,Root=2)/def2SVP Opt");
    ASSERT_EQ(NUMAT(r, "excited.states"), 6);
    ASSERT_EQ(NUMAT(r, "excited.root"), 2);
    ASSERT_EQ(NUMAT(pg_request(a, "#p cam-b3lyp/def2svp TD"), "excited.states"), 3);
    ASSERT_STR(J(pg_get(pg_request(a, "#p b3lyp/6-31G(d,p) SCF=Tight"), "jobs") ), "[\"sp\"]");
    r = pg_request(a, "#p PM6D3 Opt=(TS,CalcFC,NoEigenTest) Freq=NoRaman");
    ASSERT_STR(J(pg_get(r, "jobs")), "[\"opt\",\"freq\"]");
    ASSERT_TRUE(pg_path(r, "options.opt.ts") != NULL);
    r = pg_request(a, "#p HF/STO-3G Opt=UpdateMethod=BFGS");
    ASSERT_STR(J(pg_get(r, "jobs")), "[\"opt\"]");
    ASSERT_STR(J(pg_path(r, "options.opt.updatemethod")), "\"BFGS\"");
    r = pg_request(a, "#p HF/STO-3G Opt=(TS,UpdateMethod=Bofill)");
    ASSERT_TRUE(pg_path(r, "options.opt.ts") != NULL);
    ASSERT_STR(J(pg_path(r, "options.opt.updatemethod")), "\"Bofill\"");
    ASSERT_STR(J(pg_request(a, "#P Fast B3LYP/6-31+G(d) Opt=ModRedundant")),
               "{\"jobs\":[\"opt\"],\"options\":{\"opt\":{\"modredundant\":\"\"}},\"excited\":null,\"speed\":\"fast\"}");
    ASSERT_STR(pg_speed_level(a, "#p B3LYP/6-31G(d) TD=(NStates=6,Root=1) Opt exact"), "exact");
    ASSERT_TRUE(!pg_speed_level(a, "#p B3LYP/6-31G(d) Opt"));
    ASSERT_TRUE(!pg_speed_level(a, "#p B3LYP/6-31G(d) Exact Fast"));
    ASSERT_TRUE(!pg_speed_level(a, "#p B3LYP/6-31G(d) Fast=Bogus"));
    ASSERT_STR(J(pg_input_routes(a, "%Chk=a.chk\n#p b3lyp/6-31G(d,p)\n Stable\n\nTitle\n\n0 1\n\n--Link1--\n%Chk=a.chk\n#p b3lyp/6-31G(d,p) Freq\n\nTitle\n")),
               "[\"#p b3lyp/6-31G(d,p) Stable\",\"#p b3lyp/6-31G(d,p) Freq\"]");
    static const char *const modes[][2] = {
        {"#p PM6 Opt=(ReadAllGIC,CalcFC)", "read-all"}, {"#p PM6 Opt=(AddGIC,CalcFC) NoSymm", "add"},
        {"#p PM6 Opt=(ModRedundant,GIC)", "add"},       {"#p PM6 Geom=(Check,AddGIC) Opt", "add"},
        {"#p PM6 Opt=GIC", "automatic"},                {"#p PM6 Opt=GICOld", "old"},
        {"#p PM6 Opt=(ReadAllGIC) Geom=AddGIC", "read-all"}};
    for (size_t i = 0; i < sizeof(modes) / sizeof(*modes); i++) ASSERT_STR(pg_gic_mode(a, modes[i][0]), modes[i][1]);
    ASSERT_TRUE(!pg_gic_mode(a, "#p PM6 Opt=ModRedundant"));
    ASSERT_TRUE(!pg_gic_mode(a, "#p b3lyp/6-31G(d) SCF=Tight"));
    r = pg_route_sections(a, "#p opt=(modredundant,qst2) geom=connectivity");
    ASSERT_TRUE(pg_b(pg_get(r, "connectivity")) && pg_b(pg_get(r, "modredundant")) && !pg_b(pg_get(r, "read_optimize")));
    ASSERT_EQ(NUMAT(r, "structures"), 2);
    pg_arena_free(a);
    return TEST_END();
}
