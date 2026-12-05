#include "log.h"

/* rows of a printed Cartesian table: centers, atomic numbers and the last three columns */
static int table_rows(J *j, size_t b, size_t e, int need5, pg_val **centers, pg_val **numbers, pg_val **vectors) {
    size_t nl = 0, cap = 1;
    for (size_t i = b; i < e; i++) cap += j->s[i] == '\n';
    int64_t *c = pg_tmalloc(2 * cap * sizeof(*c)), *z = c + cap;
    double *x = pg_tmalloc(3 * cap * sizeof(double));
    int ok = 1;
    for (const char *p = j->s + b, *end = j->s + e; p < end;) {
        const char *q = memchr(p, '\n', (size_t)(end - p));
        size_t len = (size_t)((q ? q : end) - p);
        pg_span w[12];
        int nw = pg_words(p, len, w, 12);
        if (nw < (need5 ? 5 : 3) || nw > 12) { ok = 0; break; }
        c[nl] = strtol(w[0].s, NULL, 10);
        z[nl] = strtol(w[1].s, NULL, 10);
        for (int k = 0; k < 3; k++) x[3 * nl + k] = pg_pf(w[nw - 3 + k].s, w[nw - 3 + k].n);
        nl++;
        p = q ? q + 1 : end;
    }
    if (ok && nl) {
        *centers = pg_ivec(j->a, c, nl, 0);
        *numbers = pg_ivec(j->a, z, nl, 0);
        *vectors = pg_vec(j->a, x, 3 * nl, 3);
    }
    pg_tfree(c); pg_tfree(x);
    return ok && nl;
}
static pg_val *table(J *j, const pg_match *m, pg_val *frame, size_t b, size_t e, int need5, offs *off) {
    pg_val *centers, *numbers, *vectors;
    if (!table_rows(j, b, e, need5, &centers, &numbers, &vectors)) return NULL;
    pg_val *o = OBJ();
    ADD(o, "offset", INTV(m->b[0]));
    ADD(o, "line", INTV(lineno(j, m->b[0])));
    ADD(o, "frame", frame);
    ADD(o, "centers", centers);
    ADD(o, "atomic_numbers", numbers);
    ADD(o, "vectors", vectors);
    offs_push(off, m->b[0]);
    return o;
}
static int is_dash_line(pg_span s) {
    pg_span t = pg_strip(s.s, s.n);
    if (!t.n) return 0;
    for (size_t i = 0; i < t.n; i++) if (t.s[i] != '-') return 0;
    return 1;
}
void pg_read_cartesian(J *j, pg_val *job, offs *geo_off, offs *force_off, pg_val **geoms, pg_val **forces) {
    *geoms = ARR();
    *forces = ARR();
    for (const char *p = j->s, *e = j->s + j->n; (p = pg_memfind(p, (size_t)(e - p), " orientation:")); p += 13) {
        const char *frame = NULL;
        size_t flen = 0;
        if (p - j->s >= 8 && !memcmp(p - 8, "Standard", 8)) frame = "standard", flen = 8;
        else if (p - j->s >= 5 && !memcmp(p - 5, "Input", 5)) frame = "input", flen = 5;
        else if (p - j->s >= 8 && !memcmp(p - 8, "Z-Matrix", 8)) frame = "z-matrix", flen = 8;
        else continue;
        size_t li = lineno(j, (size_t)(p - flen - j->s)) - 1;
        if (li + 5 >= j->t.nl || !is_dash_line(pg_line(&j->t, li + 1)) || !is_dash_line(pg_line(&j->t, li + 4))) continue;
        size_t body_li = li + 5, end_li = body_li;
        while (end_li < j->t.nl && !is_dash_line(pg_line(&j->t, end_li))) end_li++;
        if (end_li >= j->t.nl || end_li <= body_li) continue;
        pg_match m = {0};
        m.b[0] = (size_t)(p - flen - j->s);
        size_t b = j->t.off[body_li], eb = j->t.off[end_li] - 1;
        pg_val *o = table(j, &m, STRV(frame), b, eb, 1, geo_off);
        if (o) PUSH(*geoms, o);
    }
    for (const char *p = j->s, *e = j->s + j->n; (p = pg_memfind(p, (size_t)(e - p), "Forces (Hartrees/Bohr)")); p += 22) {
        size_t li = lineno(j, (size_t)(p - j->s)) - 1;
        pg_span l = pg_line(&j->t, li);
        const char *cp = pg_memfind(l.s, (size_t)(p - l.s), "Center");
        if (!cp || li + 3 >= j->t.nl || !is_dash_line(pg_line(&j->t, li + 2))) continue;
        size_t body_li = li + 3, end_li = body_li;
        while (end_li < j->t.nl && !is_dash_line(pg_line(&j->t, end_li))) end_li++;
        if (end_li >= j->t.nl || end_li <= body_li) continue;
        pg_match m = {0};
        m.b[0] = (size_t)(cp - j->s);
        size_t b = j->t.off[body_li], eb = j->t.off[end_li] - 1;
        pg_val *o = table(j, &m, STRV("input"), b, eb, 0, force_off);
        if (o) PUSH(*forces, o);
    }
    (void)job;
}
pg_val *pg_read_evaluations(J *j, const offs *geo_off, const offs *force_off, offs *ev_off, long **ev_geom) {
    pg_val *out = ARR();
    pg_match *mk = NULL, m;
    size_t n = 0, cap = 0;
    for (const char *sp = j->s, *se = j->s + j->n; (sp = pg_memfind(sp, (size_t)(se - sp), "SCF Done:")); sp += 9) {
        const char *nl = memchr(sp, '\n', (size_t)(se - sp));
        size_t lend = nl ? (size_t)(nl - j->s) : j->n;
        if (pg_re_search(RX("SCF Done:\\s+E\\(([^)]+)\\)\\s*=\\s*(" NUM ")"), j->s, lend, (size_t)(sp - j->s), &m)) {
            if (n == cap) { cap = cap * 2 + 32; mk = pg_trealloc(mk, cap * sizeof(*mk)); }
            mk[n++] = m;
        }
    }
    *ev_geom = pg_tmalloc((n + 1) * sizeof(long));
    for (size_t i = 0; i < n; i++) {
        size_t stop = i + 1 < n ? mk[i + 1].b[0] : j->n;
        size_t before = offs_lt(geo_off, mk[i].b[0]);
        long geometry = before ? (long)before - 1 : -1;
        size_t f = offs_lt(force_off, mk[i].e[0] + 1);
        long force = f < force_off->n && force_off->v[f] < stop ? (long)f : -1;
        offs_push(ev_off, mk[i].b[0]);
        (*ev_geom)[i] = geometry;
        pg_match summary, state;
        int hs = first_in(RX("Cartesian Forces:\\s+Max\\s+(" NUM ")\\s+RMS\\s+(" NUM ")"), j, mk[i].e[0], stop, &summary);
        int ht = first_in(RX("Total Energy, E\\(TD-HF/TD-DFT\\)\\s*=\\s*(" NUM ")"), j, mk[i].e[0], stop, &state);
        pg_val *o = OBJ();
        ADD(o, "offset", INTV(mk[i].b[0]));
        ADD(o, "line", INTV(lineno(j, mk[i].b[0])));
        ADD(o, "energy", NUMV(capf(j, &mk[i], 2)));
        ADD(o, "excited_energy", ht ? NUMV(capf(j, &state, 1)) : NUL());
        ADD(o, "geometry", geometry >= 0 ? INTV(geometry) : NUL());
        ADD(o, "forces", force >= 0 ? INTV(force) : NUL());
        ADD(o, "force_maximum", hs ? NUMV(capf(j, &summary, 1)) : NUL());
        ADD(o, "force_rms", hs ? NUMV(capf(j, &summary, 2)) : NUL());
        PUSH(out, o);
    }
    pg_tfree(mk);
    return out;
}
pg_val *pg_read_checks(J *j, size_t from, size_t end) {
    pg_val *out = ARR();
    if (!pg_contains(j->s + from, end - from, "Maximum Force") && !pg_contains(j->s + from, end - from, "Displacement")) return out;
    size_t i0 = from ? lineno(j, from) - 1 : 0;
    size_t i1 = end < j->n ? lineno(j, end) : j->t.nl;
    for (size_t i = i0; i < i1; i++) {
        pg_span l = pg_strip(pg_line(&j->t, i).s, pg_line(&j->t, i).n);
        if (l.n < 16) continue;
        if (l.s[0] != 'M' && l.s[0] != 'R') continue;
        const char *crit = NULL;
        const char *rest = NULL;
        if (pg_starts(l, "Maximum Force")) crit = "maximum-force", rest = l.s + 13;
        else if (pg_starts(l, "Maximum Displacement")) crit = "maximum-displacement", rest = l.s + 20;
        else if (pg_starts(l, "RMS")) {
            const char *q = l.s + 3, *le = l.s + l.n;
            while (q < le && (*q == ' ' || *q == '\t')) q++;
            if ((size_t)(le - q) >= 5 && !memcmp(q, "Force", 5)) crit = "rms-force", rest = q + 5;
            else if ((size_t)(le - q) >= 12 && !memcmp(q, "Displacement", 12)) crit = "rms-displacement", rest = q + 12;
        }
        if (!crit) continue;
        pg_span w[4];
        if (pg_words(rest, (size_t)(l.s + l.n - rest), w, 4) < 3) continue;
        if (!pg_isnum(w[0].s, w[0].n) || !pg_isnum(w[1].s, w[1].n)) continue;
        int yes = pg_eq(w[2], "YES"), no = pg_eq(w[2], "NO");
        if (!yes && !no) continue;
        pg_val *o = OBJ();
        ADD(o, "criterion", STRV(crit));
        ADD(o, "value", NUMV(pg_pf(w[0].s, w[0].n)));
        ADD(o, "threshold", NUMV(pg_pf(w[1].s, w[1].n)));
        ADD(o, "passed", BOOLV(yes));
        PUSH(out, o);
    }
    return out;
}
pg_val *pg_read_optimization(J *j, const offs *ev_off, long **opt_eval, long **opt_point, offs *opt_off, int *nopt) {
    pg_val *out = ARR();
    pg_match *mk = NULL, m;
    size_t n = 0, cap = 0;
    for (const char *sp = j->s, *se = j->s + j->n; (sp = pg_memfind(sp, (size_t)(se - sp), "Step number")); sp += 11) {
        size_t li = lineno(j, (size_t)(sp - j->s)) - 1;
        pg_span l = pg_line(&j->t, li);
        if (pg_re_search(RXM("^\\s*Step number\\s+(\\d+) out of a maximum of\\s+(\\d+)(?: on scan point\\s+(\\d+) out of\\s+(\\d+))?"), j->s, j->t.off[li] + l.n, j->t.off[li], &m)) {
            if (n == cap) { cap = cap * 2 + 32; mk = pg_trealloc(mk, cap * sizeof(*mk)); }
            mk[n++] = m;
        }
    }
    *opt_eval = pg_tmalloc((n + 1) * sizeof(long));
    *opt_point = pg_tmalloc((n + 1) * sizeof(long));
    *nopt = (int)n;
    for (size_t i = 0; i < n; i++) {
        size_t b = mk[i].e[0], stop = i + 1 < n ? mk[i + 1].b[0] : j->n;
        pg_val *checks = pg_read_checks(j, b, stop);
        size_t before = offs_lt(ev_off, mk[i].b[0]);
        long evaluation = before ? (long)before - 1 : -1;
        (*opt_eval)[i] = evaluation;
        (*opt_point)[i] = mk[i].b[3] != SIZE_MAX ? capi(j, &mk[i], 3) : -1;
        offs_push(opt_off, mk[i].b[0]);
        double local[256];
        double *x = NULL;
        size_t nx = 0, xc = 0;
        for (const char *ep = j->s + b, *ee = j->s + stop; (ep = pg_memfind(ep, (size_t)(ee - ep), "Eigenvalues ---")); ep += 15) {
            const char *nl = memchr(ep + 15, '\n', (size_t)(ee - (ep + 15)));
            size_t len = nl ? (size_t)(nl - (ep + 15)) : (size_t)(ee - (ep + 15));
            int k = pg_nums(ep + 15, len, local, 256);
            if (nx + (size_t)k > xc) { xc = (nx + (size_t)k) * 2; x = pg_trealloc(x, xc * sizeof(double)); }
            memcpy(x + nx, local, (size_t)k * sizeof(double));
            nx += (size_t)k;
        }
        pg_val *o = OBJ();
        ADD(o, "iteration", INTV(capi(j, &mk[i], 1)));
        ADD(o, "limit", INTV(capi(j, &mk[i], 2)));
        ADD(o, "scan_point", mk[i].b[3] != SIZE_MAX ? INTV(capi(j, &mk[i], 3)) : NUL());
        ADD(o, "scan_count", mk[i].b[4] != SIZE_MAX ? INTV(capi(j, &mk[i], 4)) : NUL());
        ADD(o, "evaluation", evaluation >= 0 ? INTV(evaluation) : NUL());
        ADD(o, "checks", checks);
        ADD(o, "eigenvalues", pg_vec(j->a, x, nx, 0));
        ADD(o, "completed", BOOLV(pg_contains(j->s + b, stop - b, "Optimization completed")));
        ADD(o, "stopped", BOOLV(pg_contains(j->s + b, stop - b, "Optimization stopped")));
        PUSH(out, o);
        pg_tfree(x);
    }
    pg_tfree(mk);
    return out;
}
pg_val *pg_read_scan_points(J *j, const offs *ev_off, int nopt, const long *opt_eval, const long *opt_point) {
    pg_val *out = ARR();
    pg_match m, end;
    int prior = -1, next = 0;
    if (pg_has(j, PG_F_OPT) && pg_contains(j->s, j->n, "Optimization "))
    for (const char *op = j->s, *oe = j->s + j->n; (op = pg_memfind(op, (size_t)(oe - op), "Optimization ")); op += 13) {
        const char *nl = memchr(op, '\n', (size_t)(oe - op));
        size_t lend = nl ? (size_t)(nl - j->s) : j->n;
        if (!pg_re_search(RX("Optimization (completed|stopped)"), j->s, lend, (size_t)(op - j->s), &m)) continue;
        /* the last step whose evaluation starts before this marker; evaluations only advance */
        while (next < nopt && (opt_eval[next] < 0 || ev_off->v[opt_eval[next]] < m.b[0])) {
            if (opt_eval[next] >= 0) prior = next;
            next++;
        }
        if (prior < 0 || opt_point[prior] < 0) continue;
        size_t from = m.e[0], stop = j->n;
        if (first_in(RX("(?:Leave Link|GradGradGrad|SCF Done:)"), j, from, j->n, &end)) stop = end.b[0];
        pg_val *params = ARR();
        pg_match p;
        for (size_t pos = from; nxt(RXM("^[ \\t]*![ \\t]+([A-Za-z][\\w-]*)[ \\t]+(.+?)[ \\t]+(" NUM ")[ \\t]+(?:-DE/DX|Frozen|Scan)"), j->s, stop, &pos, &p);) {
            pg_val *o = OBJ();
            ADD(o, "name", caps(j, &p, 1));
            ADD(o, "definition", capstrip(j, &p, 2));
            ADD(o, "value", NUMV(capf(j, &p, 3)));
            PUSH(params, o);
        }
        pg_val *o = OBJ();
        ADD(o, "point", INTV(opt_point[prior]));
        ADD(o, "evaluation", INTV(opt_eval[prior]));
        ADD(o, "converged", BOOLV(j->s[m.b[1]] == 'c'));
        ADD(o, "parameters", params);
        PUSH(out, o);
    }
    return out;
}
pg_val *pg_read_internal(J *j) {
    pg_val *out = ARR();
    pg_match m, row;
    if (!pg_has(j, PG_F_INTERNAL) || !pg_contains(j->s, j->n, "Initial Parameters") || !first_in(RXS("Initial Parameters\\s*!?\\s*\\n.*?!\\s*Name\\s+Definition\\s+Value\\s+Derivative Info\\.\\s*!\\s*\\n\\s*-+\\s*\\n(.*?)\\n\\s*-{20,}"), j, 0, j->n, &m))
        return out;
    const pg_re *r = RX("^\\s*!\\s+(\\S+)\\s+(.+?)\\s+(" NUM ")\\s+(.*?)\\s*!?\\s*$");
    for (size_t i = lineno(j, m.b[1]) - 1; i < j->t.nl && j->t.off[i] < m.e[1]; i++) {
        pg_span l = pg_line(&j->t, i);
        if (!pg_re_at(r, l.s, l.n, 0, &row)) continue;
        J lj = *j;
        lj.s = l.s;
        pg_span d = pg_strip(l.s + row.b[4], row.e[4] - row.b[4]);
        char *low = pg_dup(j->a, d.s, d.n);
        pg_lower(low);
        pg_val *o = OBJ();
        ADD(o, "name", caps(&lj, &row, 1));
        ADD(o, "definition", capstrip(&lj, &row, 2));
        ADD(o, "value", NUMV(capf(&lj, &row, 3)));
        ADD(o, "frozen", BOOLV(strstr(low, "frozen") != NULL));
        ADD(o, "scan", BOOLV(!strncmp(low, "scan", 4)));
        ADD(o, "derivative", pg_strn(j->a, d.s, d.n));
        PUSH(out, o);
    }
    return out;
}
pg_val *pg_read_gic_counts(J *j) {
    pg_match block, m;
    if (!pg_has(j, PG_F_GIC) || !pg_contains(j->s, j->n, "Initializing the GIC") || !first_in(RXS("Initializing the GIC definitions file\\.(.*?)ITRead="), j, 0, j->n, &block)) return NUL();
    static const char *const keys[] = {"initial", "entries", "added", "removed", "frozen", "final"};
    static const char *const pats[] = {
        "Number of initial coordinates\\s*=\\s*(\\d+)", "Number of input entries/lines\\s*=\\s*(\\d+)",
        "Number of additional coordinates\\s*=\\s*(\\d+)", "Number of removed coordinates\\s*=\\s*(\\d+)",
        "Number of frozen coordinates\\s*=\\s*(\\d+)", "Number of final active and frozen coordinates\\s*=\\s*(\\d+)"};
    pg_val *o = OBJ();
    for (int k = 0; k < 6; k++)
        ADD(o, keys[k], first_in(pg_rx(pats[k], 0), j, block.b[1], block.e[1], &m) ? INTV(capi(j, &m, 1)) : NUL());
    ADD(o, "arbitrary_units", BOOLV(pg_contains(j->s, j->n, "GIC-type coordinates are in arbitrary units")));
    return o;
}
void pg_read_irc(J *j, pg_val *job, const offs *ev_off) {
    if (!pg_has(j, PG_F_IRC) || (!pg_contains(j->s, j->n, "Point Number:") && !pg_contains(j->s, j->n, "Reaction path") && !pg_contains(j->s, j->n, "FORWARD path"))) {
        ADD(job, "irc_points", ARR());
        ADD(job, "irc_summary", ARR());
        ADD(job, "irc_reference", NUL());
        ADD(job, "irc_complete", BOOLV(0));
        pg_val *d = OBJ();
        ADD(d, "forward", BOOLV(0));
        ADD(d, "reverse", BOOLV(0));
        ADD(job, "irc_directions", d);
        return;
    }
    pg_val *points = ARR(), *summary = ARR(), *reference = NUL();
    pg_match *mk = NULL, m, cur, co;
    size_t n = 0, cap = 0;
    if (pg_contains(j->s, j->n, "Point Number:"))
    EACH(RX("Point Number:\\s*(\\d+)\\s+Path Number:\\s*(\\d+)"), 0, j->n) {
        if (n == cap) { cap = cap * 2 + 32; mk = pg_trealloc(mk, cap * sizeof(*mk)); }
        mk[n++] = m;
    }
    offs dir_at = {0};
    char *dirs = NULL;
    size_t dc = 0;
    if (n) EACH(RX("Point Number\\s+\\d+ in (FORWARD|REVERSE) path direction"), 0, j->n) {
        if (dir_at.n >= dc) { dc = dc * 2 + 32; dirs = pg_trealloc(dirs, dc); }
        dirs[dir_at.n] = j->s[m.b[1]];
        offs_push(&dir_at, m.e[0]);
    }
    for (size_t i = 0; i < n; i++) {
        size_t b = mk[i].e[0], stop = i + 1 < n ? mk[i + 1].b[0] : j->n;
        if (!first_in(RXS("CURRENT STRUCTURE\\s+Cartesian Coordinates \\(Ang\\):.*?\\n\\s*-+\\n.*?\\n.*?\\n\\s*-+\\n(.*?)\\n\\s*-+"), j, b, stop, &cur)) continue;
        pg_val *centers, *numbers, *vectors;
        if (!table_rows(j, cur.b[1], cur.e[1], 0, &centers, &numbers, &vectors)) continue;
        int hc = first_in(RX("NET REACTION COORDINATE UP TO THIS POINT\\s*=\\s*(" NUM ")"), j, b, stop, &co);
        size_t d = offs_lt(&dir_at, mk[i].b[0] + 1);
        size_t before = offs_lt(ev_off, mk[i].b[0]);
        pg_val *o = OBJ();
        ADD(o, "point", INTV(capi(j, &mk[i], 1)));
        ADD(o, "path", INTV(capi(j, &mk[i], 2)));
        ADD(o, "direction", d ? STRV(dirs[d - 1] == 'F' ? "forward" : "reverse") : NUL());
        ADD(o, "coordinate", hc ? NUMV(capf(j, &co, 1)) : NUL());
        ADD(o, "evaluation", before ? INTV(before - 1) : NUL());
        ADD(o, "centers", centers);
        ADD(o, "atomic_numbers", numbers);
        ADD(o, "coordinates", vectors);
        PUSH(points, o);
    }
    pg_tfree(mk); pg_tfree(dir_at.v); pg_tfree(dirs);
    const char *start = pg_rfind(j->s, j->n, "Summary of reaction path following");
    if (start && first_in(RX("Energy\\s+Rx\\s*Coord[^\\n]*\\n((?:[ \\t]*\\d+[ \\t]+" NUM "[ \\t]+" NUM "[^\\n]*\\n)+)"), j, (size_t)(start - j->s), j->n, &cur)) {
        EACH(RX("(\\d+)\\s+(" NUM ")\\s+(" NUM ")"), cur.b[1], cur.e[1]) {
            pg_val *o = OBJ();
            ADD(o, "point", INTV(capi(j, &m, 1)));
            ADD(o, "relative_energy", NUMV(capf(j, &m, 2)));
            ADD(o, "coordinate", NUMV(capf(j, &m, 3)));
            PUSH(summary, o);
        }
    }
    if (pg_contains(j->s, j->n, "Energies reported relative to") && last_in(RX("Energies reported relative to the TS energy of\\s+(" NUM ")"), j, &m)) reference = NUMV(capf(j, &m, 1));
    ADD(job, "irc_points", points);
    ADD(job, "irc_summary", summary);
    ADD(job, "irc_reference", reference);
    ADD(job, "irc_complete", BOOLV(pg_contains(j->s, j->n, "Reaction path calculation complete.")));
    pg_val *d = OBJ();
    ADD(d, "forward", BOOLV(pg_contains(j->s, j->n, "Calculation of FORWARD path complete.")));
    ADD(d, "reverse", BOOLV(pg_contains(j->s, j->n, "Calculation of REVERSE path complete.")));
    ADD(job, "irc_directions", d);
}
