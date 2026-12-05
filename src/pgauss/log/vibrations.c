#include "log.h"
#include <stdio.h>

enum { MODES = 16, NPROP = 6 };
static const char *const prop_keys[NPROP] = {"reduced_mass", "force_constant", "ir_intensity", "raman_activity",
                                             "depolarization_plane", "depolarization_unpolarized"};
typedef struct {
    long mode; /* 0 when the header is absent */
    pg_span symmetry;
    double frequency, prop[NPROP];
    int has[NPROP];
    int64_t *centers, *atoms;
    size_t ncenter;
    double *disp; /* 3 per center, or NULL */
    int high;     /* displacement format */
} mode_rec;
typedef struct { int high; mode_rec *v; size_t n, cap; } group;

static int digit_words(const pg_span *w, int n) {
    for (int i = 0; i < n; i++) if (!pg_isdigits(w[i].s, w[i].n)) return 0;
    return n > 0;
}
/* offset just past the first line at or after `from` whose leading words match a header */
static int find_header(J *j, size_t from, size_t end, const char *const *words, int nwords, size_t *line) {
    for (size_t i = line_after(j, from); i < j->t.nl && j->t.off[i] < end; i++) {
        pg_span l = pg_line(&j->t, i), w[8];
        int nw = pg_words(l.s, l.n, w, 8);
        if (nw < nwords) continue;
        int ok = 1;
        for (int k = 0; k < nwords && ok; k++) ok = pg_starts(w[k], words[k]);
        if (ok) { *line = i + 1; return 1; }
    }
    return 0;
}
static void parse_marker(J *j, const pg_match *mk, size_t stop, mode_rec *rec, int *nfreq, int *first_index) {
    const int high = mk->e[1] - mk->b[1] == 3;
    const size_t mline = lineno(j, mk->b[0]) - 1;
    pg_span prev[3];
    int np = 0;
    for (size_t i = mline >= 3 ? mline - 3 : 0; i < mline; i++) prev[np++] = pg_line(&j->t, i);
    long index[MODES];
    int nindex = 0;
    for (int i = 0; i < np; i++) {
        pg_span w[MODES];
        int nw = pg_words(prev[i].s, prev[i].n, w, MODES);
        if (nw && nw <= MODES && digit_words(w, nw)) {
            for (int k = 0; k < nw; k++) index[k] = strtol(w[k].s, NULL, 10);
            nindex = nw;
            break;
        }
    }
    pg_span sym[MODES];
    int nsym = np ? pg_words(prev[np - 1].s, prev[np - 1].n, sym, MODES) : 0;
    double freq[MODES];
    int nf = pg_nums(j->s + mk->b[2], mk->e[2] - mk->b[2], freq, MODES);
    size_t b = mk->e[0], end = stop;
    pg_match m;
    if (first_in(RXM("^[ \\t]*(?:Thermochemistry|Harmonic frequencies|Zero-point correction|-----)"), j, b, stop, &m)) end = m.b[0];
    static const char *const labels[NPROP] = {
        "(?:Red\\. masses|Reduced masses)[ \\t]+-{2,3}([^\\n]+)", "(?:Frc consts|Force constants)[ \\t]+-{2,3}([^\\n]+)",
        "(?:IR Inten|IR Intensities)[ \\t]+-{2,3}([^\\n]+)", "(?:Raman Activ|Raman Activities)[ \\t]+-{2,3}([^\\n]+)",
        "(?:Depolar \\(P\\)|Depol\\. \\(Plane\\))[ \\t]+-{2,3}([^\\n]+)",
        "(?:Depolar \\(U\\)|Depol\\. \\(Unpol\\))[ \\t]+-{2,3}([^\\n]+)"};
    static _Thread_local const pg_re *lr[NPROP];
    double props[NPROP][MODES];
    int npv[NPROP];
    for (int k = 0; k < NPROP; k++) {
        if (!lr[k]) lr[k] = pg_rx(labels[k], 0);
        npv[k] = first_in(lr[k], j, b, end, &m) ? pg_nums(j->s + m.b[1], m.e[1] - m.b[1], props[k], MODES) : 0;
    }
    int64_t *centers = NULL, *atoms = NULL;
    double *vec[MODES] = {0};
    size_t nc = 0, ac = 0;
    size_t head;
    if (high) {
        static const char *const words[] = {"Coord", "Atom", "Element:"};
        double *comp = NULL; /* nc x 3 x nf, with a seen flag per component */
        char *seen = NULL;
        if (find_header(j, b, end, words, 3, &head)) {
            for (size_t i = head; i < j->t.nl && j->t.off[i] < end; i++) {
                pg_span l = pg_line(&j->t, i), w[MODES + 4];
                int nw = pg_words(l.s, l.n, w, MODES + 4);
                if (nw != 3 + nf || !digit_words(w, 3)) break;
                long c = (strtol(w[0].s, NULL, 10) - 1) % 3, center = strtol(w[1].s, NULL, 10);
                size_t at = nc;
                while (at && centers[at - 1] != center) at--;
                if (!at) {
                    if (nc == ac) {
                        size_t na = ac * 2 + 64;
                        centers = pg_trealloc(centers, na * sizeof(*centers));
                        atoms = pg_trealloc(atoms, na * sizeof(*atoms));
                        comp = pg_trealloc(comp, na * 3 * MODES * sizeof(*comp));
                        seen = pg_trealloc(seen, na * 3);
                        ac = na;
                    }
                    centers[nc] = center;
                    atoms[nc] = strtol(w[2].s, NULL, 10);
                    memset(seen + 3 * nc, 0, 3);
                    at = ++nc;
                }
                at--;
                for (int q = 0; q < nf; q++) comp[(at * 3 + (size_t)c) * MODES + q] = pg_pf(w[3 + q].s, w[3 + q].n);
                seen[at * 3 + (size_t)c] = 1;
            }
        }
        int all = 1;
        for (size_t i = 0; i < 3 * nc; i++) all &= seen[i];
        if (all && nc)
            for (int q = 0; q < nf; q++) {
                vec[q] = pg_alloc_raw(j->a, nc * 3 * sizeof(double));
                for (size_t i = 0; i < 3 * nc; i++) vec[q][i] = comp[i * MODES + (size_t)q];
            }
    } else {
        static const char *const words[] = {"Atom", "AN", "X", "Y", "Z"};
        if (find_header(j, b, end, words, 5, &head)) {
            double *buf = NULL; /* rows x 3 nf */
            for (size_t i = head; i < j->t.nl && j->t.off[i] < end; i++) {
                pg_span l = pg_line(&j->t, i), w[3 * MODES + 4];
                int nw = pg_words(l.s, l.n, w, 3 * MODES + 4);
                if (nw != 2 + 3 * nf || !digit_words(w, 2)) break;
                if (nc == ac) {
                    size_t na = ac * 2 + 64;
                    centers = pg_trealloc(centers, na * sizeof(*centers));
                    atoms = pg_trealloc(atoms, na * sizeof(*atoms));
                    buf = pg_trealloc(buf, na * 3 * MODES * sizeof(*buf));
                    ac = na;
                }
                centers[nc] = strtol(w[0].s, NULL, 10);
                atoms[nc] = strtol(w[1].s, NULL, 10);
                for (int q = 0; q < 3 * nf; q++) buf[nc * 3 * MODES + q] = pg_pf(w[2 + q].s, w[2 + q].n);
                nc++;
            }
            if (nc)
                for (int q = 0; q < nf; q++) {
                    vec[q] = pg_alloc_raw(j->a, nc * 3 * sizeof(double));
                    for (size_t i = 0; i < nc; i++) memcpy(vec[q] + 3 * i, buf + i * 3 * MODES + 3 * q, 3 * sizeof(double));
                }
        }
    }
    int64_t *c2 = pg_alloc_raw(j->a, (nc + 1) * sizeof(*c2)), *a2 = pg_alloc_raw(j->a, (nc + 1) * sizeof(*a2));
    if (nc) { memcpy(c2, centers, nc * sizeof(*c2)); memcpy(a2, atoms, nc * sizeof(*a2)); }
    for (int q = 0; q < nf; q++) {
        mode_rec *r = &rec[q];
        memset(r, 0, sizeof(*r));
        r->mode = q < nindex ? index[q] : -1;
        r->symmetry = q < nsym && q < MODES ? sym[q] : (pg_span){NULL, 0};
        r->frequency = freq[q];
        for (int k = 0; k < NPROP; k++) { r->has[k] = q < npv[k]; if (r->has[k]) r->prop[k] = props[k][q]; }
        r->centers = c2; r->atoms = a2; r->ncenter = nc; r->disp = vec[q]; r->high = high;
    }
    *nfreq = nf;
    *first_index = nindex ? (int)index[0] : -1;
}
static pg_val *mode_value(J *j, const mode_rec *r) {
    pg_val *o = OBJ();
    ADD(o, "mode", r->mode >= 0 ? INTV(r->mode) : NUL());
    ADD(o, "symmetry", r->symmetry.s ? pg_strn(j->a, r->symmetry.s, r->symmetry.n) : NUL());
    ADD(o, "frequency", NUMV(r->frequency));
    ADD(o, "centers", pg_ivec(j->a, r->centers, r->ncenter, 0));
    ADD(o, "atomic_numbers", pg_ivec(j->a, r->atoms, r->ncenter, 0));
    ADD(o, "displacements", r->disp ? pg_vec(j->a, r->disp, 3 * r->ncenter, 3) : ARR());
    ADD(o, "vector_precision", r->disp ? STRV(r->high ? "high" : "standard") : NUL());
    for (int k = 0; k < NPROP; k++) ADD(o, prop_keys[k], r->has[k] ? NUMV(r->prop[k]) : NUL());
    return o;
}
pg_val *pg_read_frequency_sets(J *j) {
    if (!pg_contains(j->s, j->n, "Frequencies")) return ARR();
    pg_match *mk = NULL, m;
    size_t n = 0, cap = 0;
    if (pg_has(j, PG_F_FREQ) && pg_contains(j->s, j->n, "Frequencies"))
    for (const char *fp = j->s, *fe = j->s + j->n; (fp = pg_memfind(fp, (size_t)(fe - fp), "Frequencies")); fp += 11) {
        size_t li = lineno(j, (size_t)(fp - j->s)) - 1;
        pg_span l = pg_line(&j->t, li);
        if (pg_re_search(RXM("^[ \\t]*Frequencies[ \\t]+(-{2,3})[ \\t]+([^\\n]+)"), j->s, j->t.off[li] + l.n, j->t.off[li], &m))
            PG_VPUSH(mk, n, cap, m);
    }
    group *groups = NULL, cur = {0};
    size_t ng = 0, gc = 0;
    for (size_t i = 0; i < n; i++) {
        size_t stop = i + 1 < n ? mk[i + 1].b[0] : j->n;
        mode_rec rec[MODES];
        int nf = 0, first = -1;
        parse_marker(j, &mk[i], stop, rec, &nf, &first);
        int high = mk[i].e[1] - mk[i].b[1] == 3;
        if (cur.n && (cur.high != high || first == 1)) {
            PG_VPUSH(groups, ng, gc, cur);
            memset(&cur, 0, sizeof(cur));
        }
        cur.high = high;
        for (int q = 0; q < nf; q++) PG_VPUSH(cur.v, cur.n, cur.cap, rec[q]);
    }
    if (cur.n) PG_VPUSH(groups, ng, gc, cur);
    group **analyses = pg_tmalloc((ng + 1) * sizeof(*analyses));
    size_t na = 0;
    int previous_high = 0;
    for (size_t g = 0; g < ng; g++) {
        group *gr = &groups[g];
        if (!gr->high && previous_high && na && analyses[na - 1]->n == gr->n) {
            group *hi = analyses[na - 1];
            int same = 1;
            for (size_t i = 0; i < gr->n && same; i++)
                same = hi->v[i].mode == gr->v[i].mode && fabs(hi->v[i].frequency - gr->v[i].frequency) < 0.001;
            if (same) {
                for (size_t i = 0; i < gr->n; i++) {
                    mode_rec *s = &gr->v[i], *p = &hi->v[i];
                    if (p->disp && p->ncenter == s->ncenter && !memcmp(p->centers, s->centers, s->ncenter * sizeof(int64_t))) {
                        s->disp = p->disp;
                        s->high = 1;
                    }
                }
                analyses[na - 1] = gr;
                previous_high = 0;
                continue;
            }
        }
        analyses[na++] = gr;
        previous_high = gr->high;
    }
    pg_val *out = ARR();
    for (size_t g = 0; g < na; g++) {
        pg_val *list = ARR();
        for (size_t i = 0; i < analyses[g]->n; i++) PUSH(list, mode_value(j, &analyses[g]->v[i]));
        PUSH(out, list);
    }
    return out;
}
void pg_read_thermo(J *j, pg_val *job) {
    static const struct { const char *lit, *pattern, *key; } labels[] = {
        {"Zero-point correction=", "Zero-point correction=\\s*(" NUM ")", "zero_point"},
        {"Thermal correction to Energy=", "Thermal correction to Energy=\\s*(" NUM ")", "thermal_energy"},
        {"Thermal correction to Enthalpy=", "Thermal correction to Enthalpy=\\s*(" NUM ")", "thermal_enthalpy"},
        {"Thermal correction to Gibbs Free Energy=", "Thermal correction to Gibbs Free Energy=\\s*(" NUM ")", "thermal_gibbs"},
        {"Sum of electronic and zero-point Energies=", "Sum of electronic and zero-point Energies=\\s*(" NUM ")", "energy_zero_point"},
        {"Sum of electronic and thermal Energies=", "Sum of electronic and thermal Energies=\\s*(" NUM ")", "energy_thermal"},
        {"Sum of electronic and thermal Enthalpies=", "Sum of electronic and thermal Enthalpies=\\s*(" NUM ")", "enthalpy"},
        {"Sum of electronic and thermal Free Energies=", "Sum of electronic and thermal Free Energies=\\s*(" NUM ")", "gibbs"}};
    pg_val *thermo = OBJ(), *components = ARR();
    if (!pg_has(j, PG_F_THERMO)) {
        ADD(job, "thermochemistry", thermo);
        ADD(job, "thermal_components", components);
        return;
    }
    pg_match m;
    if (pg_contains(j->s, j->n, "Zero-point") || pg_contains(j->s, j->n, "Thermal correction") || pg_contains(j->s, j->n, "Sum of electronic"))
        for (int k = 0; k < 8; k++)
            if (last_lit(labels[k].lit, pg_rx(labels[k].pattern, 0), j, &m)) SET(thermo, labels[k].key, NUMV(capf(j, &m, 1)));
    if (pg_contains(j->s, j->n, "Kelvin.") && first_in(RX("Temperature\\s+(" NUM ") Kelvin\\.\\s+Pressure\\s+(" NUM ") Atm"), j, 0, j->n, &m)) {
        SET(thermo, "temperature", NUMV(capf(j, &m, 1)));
        SET(thermo, "pressure", NUMV(capf(j, &m, 2)));
    }
    if (last_lit("Rotational symmetry number", RX("Rotational symmetry number\\s+(\\d+)"), j, &m)) SET(thermo, "symmetry_number", INTV(capi(j, &m, 1)));
    if (pg_contains(j->s, j->n, "E (Thermal)") && first_in(RXS("E \\(Thermal\\)\\s+CV\\s+S\\n[^\\n]+\\n(.*?)\\n\\s+Q\\s+Log10"), j, 0, j->n, &m)) {
        pg_match row;
        for (size_t pos = m.b[1]; nxt(RXM("^\\s*([A-Za-z]+(?:\\s+\\d+)?)\\s+(" NUM ")\\s+(" NUM ")\\s+(" NUM ")\\s*$"), j->s, m.e[1], &pos, &row);) {
            char *name = pg_collapse(j->a, j->s + row.b[1], row.e[1] - row.b[1]);
            pg_lower(name);
            pg_val *o = OBJ();
            ADD(o, "component", STRV(name));
            ADD(o, "energy", NUMV(capf(j, &row, 2)));
            ADD(o, "heat_capacity", NUMV(capf(j, &row, 3)));
            ADD(o, "entropy", NUMV(capf(j, &row, 4)));
            PUSH(components, o);
        }
    }
    ADD(job, "thermochemistry", thermo);
    ADD(job, "thermal_components", components);
}
