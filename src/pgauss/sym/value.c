/* Point groups and checkpoint symmetry as value trees. */
#include "sym.h"

pg_val *pg_group_value(pg_arena *a, const pg_group *g) {
    const pg_classes c = pg_symmetry_classes(a, g);
    pg_val *o = pg_obj(a), *irreps = pg_arr(a), *classes = pg_arr(a), *elements = pg_arr(a);
    for (int r = 0; r < g->nirrep; r++) {
        pg_val *i = pg_obj(a), *by = pg_arr(a);
        pg_add(a, i, "label", pg_str(a, g->irreps[r].label));
        pg_add(a, i, "dimension", pg_int(a, g->irreps[r].dimension));
        for (int k = 0; k < c.n; k++) pg_push(a, by, pg_num(a, g->irreps[r].characters[c.v[k].operations[0]]));
        pg_add(a, i, "characters", by);
        pg_add(a, i, "dipole", pg_str(a, g->irreps[r].dipole));
        const char **names;
        double *mats;
        if (g->irreps[r].dimension > 1 && pg_partners(a, g, r, &names, &mats)) {
            pg_val *p = pg_arr(a);
            for (int q = 0; q < g->irreps[r].dimension; q++) pg_push(a, p, pg_str(a, names[q]));
            pg_add(a, i, "partners", p);
        }
        pg_push(a, irreps, i);
    }
    const pg_class_geom *cg = c.n ? pg_class_geometry(a, g, &c) : NULL;
    for (int k = 0; k < c.n; k++) {
        pg_val *i = pg_obj(a);
        pg_add(a, i, "label", pg_str(a, c.v[k].label));
        pg_add(a, i, "symbol", pg_str(a, c.v[k].symbol));
        pg_add(a, i, "count", pg_int(a, c.v[k].count));
        if (cg) {
            pg_add(a, i, "kind", pg_str(a, cg[k].kind));
            pg_add(a, i, "lines", pg_int(a, cg[k].lines));
            pg_add(a, i, "angle", pg_num(a, cg[k].angle));
            pg_add(a, i, "both", pg_bool(a, cg[k].both));
            pg_add(a, i, "relation", pg_str(a, cg[k].relation));
            pg_add(a, i, "coordinate", pg_str(a, cg[k].coordinate));
            pg_add(a, i, "order", pg_int(a, cg[k].order));
            pg_val *within = pg_arr(a), *containing = pg_arr(a);
            for (int q = 0; q < cg[k].nwithin; q++) pg_push(a, within, pg_int(a, cg[k].within[q]));
            for (int q = 0; q < cg[k].ncontaining; q++) {
                pg_val *p = pg_arr(a);
                pg_push(a, p, pg_int(a, cg[k].containing[2 * q]));
                pg_push(a, p, pg_int(a, cg[k].containing[2 * q + 1]));
                pg_push(a, containing, p);
            }
            pg_add(a, i, "within", within);
            pg_add(a, i, "containing", containing);
        }
        pg_push(a, classes, i);
    }
    pg_element *e;
    const int ne = c.n ? pg_symmetry_elements(a, g, &c, &e) : 0;
    static const char *const kinds[] = {"axis", "plane", "centre"};
    for (int k = 0; k < ne; k++) {
        pg_val *i = pg_obj(a);
        pg_add(a, i, "kind", pg_str(a, kinds[e[k].kind]));
        pg_add(a, i, "order", pg_int(a, e[k].order));
        pg_add(a, i, "class", pg_int(a, e[k].symmetry_class));
        pg_push(a, elements, i);
    }
    pg_add(a, o, "group", pg_str(a, g->name));
    pg_add(a, o, "order", pg_int(a, g->order));
    pg_add(a, o, "linear", pg_bool(a, g->linear));
    pg_add(a, o, "planar", pg_bool(a, g->planar));
    pg_add(a, o, "irreps", irreps);
    pg_add(a, o, "classes", classes);
    pg_add(a, o, "elements", elements);
    return o;
}
pg_val *pg_symmetry_value(pg_arena *a, const pg_fchk *f, double tolerance) {
    pg_orbsym *s = pg_orbital_symmetry(a, f, tolerance, 0, 0);
    pg_geom geom;
    pg_group *g = s ? s->group : NULL;
    if (!g && !pg_fchk_geometry(f, &geom)) g = pg_point_group(a, geom.numbers, geom.xyz, geom.natom, tolerance);
    if (!g) return NULL;
    pg_val *o = pg_group_value(a, g), *sets = pg_arr(a);
    for (int k = 0; s && k < s->nset; k++) {
        const pg_orbset *x = &s->sets[k];
        pg_val *i = pg_obj(a), *idx = pg_arr(a), *comp = NULL;
        for (int q = 0; q < x->count; q++) pg_push(a, idx, pg_int(a, x->first + q));
        if (x->components) {
            comp = pg_arr(a);
            for (int q = 0; q < x->count; q++) pg_push(a, comp, pg_str(a, x->components[q]));
        }
        pg_add(a, i, "indices", idx);
        pg_add(a, i, "energy", pg_num(a, x->energy));
        pg_add(a, i, "occupied", pg_bool(a, x->occupied));
        pg_add(a, i, "label", pg_str(a, pg_orbset_label(a, s, k)));
        pg_add(a, i, "character", pg_str(a, pg_orbset_character(a, x)));
        pg_add(a, i, "components", comp);
        pg_push(a, sets, i);
    }
    pg_add(a, o, "orbitals", sets);
    return o;
}
