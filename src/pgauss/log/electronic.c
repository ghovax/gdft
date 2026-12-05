#include "log.h"

static int last_between(const pg_re *r, const J *j, size_t b, size_t e, pg_match *out) {
    pg_match m;
    int found = 0;
    EACH(r, b, e) { *out = m; found = 1; }
    return found;
}
pg_val *pg_read_scf(J *j) {
    pg_val *out = ARR();
    pg_match *mk = NULL, m, x;
    size_t n = 0, cap = 0, previous = 0;
    for (const char *sp = j->s, *se = j->s + j->n; (sp = pg_memfind(sp, (size_t)(se - sp), "SCF Done:")); sp += 9) {
        const char *nl = memchr(sp, '\n', (size_t)(se - sp));
        size_t lend = nl ? (size_t)(nl - j->s) : j->n;
        if (pg_re_search(RX("SCF Done:\\s+E\\(([^)]+)\\)\\s*=\\s*(" NUM ").*?after\\s+(\\d+) cycles"), j->s, lend, (size_t)(sp - j->s), &m)) {
            if (n == cap) { cap = cap * 2 + 32; mk = pg_trealloc(mk, cap * sizeof(*mk)); }
            mk[n++] = m;
        }
    }
    offs failed = {0};
    if (n && pg_has(j, PG_F_SCF_FAIL)) {
        pg_isearch_all(&failed, j, "Convergence criterion not met|Convergence failure|SCF has not converged|SCF not converged");
    }
    double repulsion = NAN;
    size_t fk = 0;
    for (size_t i = 0; i < n; i++) {
        const pg_match *k = &mk[i];
        size_t hb = previous, he = k->b[0];
        size_t stop = i + 1 < n ? mk[i + 1].b[0] : j->n;
        if (pg_contains(j->s + hb, he - hb, "nuclear repulsion energy") && last_between(RX("nuclear repulsion energy\\s+(" NUM ")"), j, hb, he, &x)) repulsion = capf(j, &x, 1);
        pg_match comp, virial, rl, ml, el;
        int hc = pg_contains(j->s + k->e[0], stop - k->e[0], "KE=") && first_in(RXM("^[ \\t]*KE=\\s*(" NUM ")\\s+PE=\\s*(" NUM ")\\s+EE=\\s*(" NUM ")"), j, k->e[0], stop, &comp);
        int hv = pg_contains(j->s + k->e[0], stop - k->e[0], "-V/T") && first_in(RX("-V/T\\s*=\\s*(" NUM ")"), j, k->e[0], stop, &virial);
        pg_val *samples = ARR();
        double rms = NAN, mxd = NAN;
        int have = 0;
        size_t cpos = hb;
        long cycle = -1;
        pg_match cm = {0};
        int has_rmsdp = pg_contains(j->s + hb, he - hb, "RMSDP=");
        int pending = has_rmsdp && pg_contains(j->s + hb, he - hb, "Pass") && nxt(RX("Cycle\\s+(\\d+)\\s+Pass"), j->s, he, &cpos, &cm);
        if (has_rmsdp)
        for (const char *rp = j->s + hb, *re = j->s + he; (rp = pg_memfind(rp, (size_t)(re - rp), "RMSDP=")); rp += 6) {
            const char *nl = memchr(rp, '\n', (size_t)(re - rp));
            size_t rlend = nl ? (size_t)(nl - j->s) : he;
            if (!pg_re_search(RX("RMSDP=\\s*(" NUM ")\\s+MaxDP=\\s*(" NUM ")([^\\n]*)"), j->s, rlend, (size_t)(rp - j->s), &m)) continue;
            while (pending && cm.e[0] <= m.b[0]) {
                cycle = capi(j, &cm, 1);
                pending = nxt(RX("Cycle\\s+(\\d+)\\s+Pass"), j->s, he, &cpos, &cm);
            }
            pg_match de;
            int hd = first_in(RX("\\bDE=\\s*(" NUM ")"), j, m.b[3], m.e[3], &de);
            rms = capf(j, &m, 1); mxd = capf(j, &m, 2); have = 1;
            pg_val *o = OBJ();
            ADD(o, "iteration", cycle >= 0 ? INTV(cycle) : NUL());
            ADD(o, "line", INTV(lineno(j, m.b[0])));
            ADD(o, "density_rms", NUMV(rms));
            ADD(o, "density_maximum", NUMV(mxd));
            ADD(o, "energy_change", hd ? NUMV(capf(j, &de, 1)) : NUL());
            PUSH(samples, o);
        }
        int hr = last_between(RX("Requested convergence on RMS density matrix\\s*=\\s*(" NUM ")"), j, hb, he, &rl);
        int hm = last_between(RX("Requested convergence on MAX density matrix\\s*=\\s*(" NUM ")"), j, hb, he, &ml);
        int hen = last_between(RX("Requested convergence on\\s+energy\\s*=\\s*(" NUM ")"), j, hb, he, &el);
        pg_val *passed = NUL();
        int failed_density = 0;
        if (have && hr && hm) {
            int ok = rms <= capf(j, &rl, 1) && mxd <= capf(j, &ml, 1);
            passed = BOOLV(ok);
            failed_density = !ok;
        }
        pg_val *failures = ARR();
        size_t last_line = (size_t)-1;
        while (fk < failed.n && failed.v[fk] < hb) fk++;
        for (size_t q = fk; q < failed.n && failed.v[q] < he; q++) {
            size_t li = lineno(j, failed.v[q]) - 1;
            if (li == last_line) continue;
            last_line = li;
            pg_span s = pg_strip(pg_line(&j->t, li).s, pg_line(&j->t, li).n);
            PUSH(failures, pg_strn(j->a, s.s, s.n));
        }
        pg_val *o = OBJ();
        ADD(o, "method", caps(j, k, 1));
        ADD(o, "energy", NUMV(capf(j, k, 2)));
        ADD(o, "kinetic_energy", hc ? NUMV(capf(j, &comp, 1)) : NUL());
        ADD(o, "nuclear_attraction", hc ? NUMV(capf(j, &comp, 2)) : NUL());
        ADD(o, "electron_interaction", hc ? NUMV(capf(j, &comp, 3)) : NUL());
        ADD(o, "nuclear_repulsion", NUMV(repulsion));
        ADD(o, "virial_ratio", hv ? NUMV(capf(j, &virial, 1)) : NUL());
        ADD(o, "cycles", INTV(capi(j, k, 3)));
        ADD(o, "density_rms", have ? NUMV(rms) : NUL());
        ADD(o, "density_maximum", have ? NUMV(mxd) : NUL());
        ADD(o, "rms_threshold", hr ? NUMV(capf(j, &rl, 1)) : NUL());
        ADD(o, "maximum_threshold", hm ? NUMV(capf(j, &ml, 1)) : NUL());
        ADD(o, "energy_threshold", hen ? NUMV(capf(j, &el, 1)) : NUL());
        ADD(o, "density_passed", passed);
        ADD(o, "converged", BOOLV(!failures->n && !failed_density));
        ADD(o, "failures", failures);
        ADD(o, "cycle_history", samples);
        PUSH(out, o);
        previous = k->e[0];
    }
    pg_tfree(mk); pg_tfree(failed.v);
    return out;
}
typedef struct { size_t line, group, off; pg_val *o; } erec;
static int cmp_erec(const void *a, const void *b) {
    const erec *x = a, *y = b;
    if (x->line != y->line) return x->line < y->line ? -1 : 1;
    if (x->group != y->group) return x->group < y->group ? -1 : 1;
    return (x->off > y->off) - (x->off < y->off);
}
pg_val *pg_read_energies(J *j) {
    static const struct { const char *p, *kind; int group; } pats[] = {
        {"scf done:\\s+e\\(([^)]+)\\)\\s*=\\s*(" NUM ")", "total", 0},
        {"\\b(eump[2345])\\s*=\\s*(" NUM ")", "total", 1},
        {"\\b(ump4\\((?:dq|sdq|sdtq)\\))\\s*=\\s*(" NUM ")", "total", 1},
        {"\\b(mp5)\\s*=\\s*(" NUM ")", "total", 1},
        {"\\b(ccsd\\(t\\))\\s*=\\s*(" NUM ")", "total", 1},
        {"\\be\\(([ru]?ccsd)\\)\\s*=\\s*(" NUM ")", "total", 1},
        {"wavefunction amplitudes converged\\.\\s+(e\\(corr\\))\\s*=\\s*(" NUM ")", "total", 2},
        {"\\b(e2)\\s*=\\s*(" NUM ")", "correction", 3},
        {"\\b(e3)\\s*=\\s*(" NUM ")", "correction", 3},
        {"\\b(e4\\((?:dq|sdq|sdtq)\\))\\s*=\\s*(" NUM ")", "correction", 3},
        {"\\b(demp5)\\s*=\\s*(" NUM ")", "correction", 3},
        {"\\b(e2\\(b2plyp\\))\\s*=\\s*(" NUM ")", "correction", 3},
        {"\\b(de\\(corr\\))\\s*=\\s*(" NUM ")", "correction", 3},
        {"(grimme-\\S+)\\s+dispersion energy\\s*=\\s*(" NUM ")", "dispersion", 4},
        {"(oniom):\\s+extrapolated energy\\s*=\\s*(" NUM ")", "extrapolated", 5},
        {"(counterpoise corrected energy)\\s*=\\s*(" NUM ")", "total", 6},
        {"(bsse energy)\\s*=\\s*(" NUM ")", "correction", 6},
    };
    size_t as = 0, ae = 0;
    pg_match m;
    {
        const char *a1 = pg_memfind(j->s, j->n, "\n 1\\1\\");
        const char *a2 = pg_memfind(j->s, j->n, "\n 1|1|");
        if (!a1 && j->n >= 5 && !memcmp(j->s, " 1\\1\\", 5)) a1 = j->s - 1;
        if (!a2 && j->n >= 5 && !memcmp(j->s, " 1|1|", 5)) a2 = j->s - 1;
        const char *ab = (a1 && a2) ? (a1 < a2 ? a1 : a2) : (a1 ? a1 : a2);
        if (ab) {
            size_t off = (size_t)(ab + 1 - j->s);
            char tail[3] = {j->s[off + 2], '@', 0};
            const char *end = pg_memfind(j->s + off + 5, j->n - (off + 5), tail);
            as = off;
            ae = end ? (size_t)(end - j->s) + 2 : j->n;
        }
    }
    /* Single-pass filter: only lines containing '=' outside the archive can match any energy pattern. */
    size_t ecap = j->n / 8 + 4096, elen = 0, neq = 0, lcap = j->t.nl / 8 + 64;
    char *ebuf = pg_tmalloc(ecap);
    size_t *elmap = pg_tmalloc(lcap * sizeof(size_t));
    for (size_t i = 0; i < j->t.nl; i++) {
        size_t off = j->t.off[i];
        if (off >= as && off < ae) continue;
        pg_span l = pg_line(&j->t, i);
        if (!memchr(l.s, '=', l.n)) continue;
        if (elen + l.n + 2 > ecap) { ecap = (elen + l.n + 2) * 2; ebuf = pg_trealloc(ebuf, ecap); }
        if (neq + 1 >= lcap) { lcap *= 2; elmap = pg_trealloc(elmap, lcap * sizeof(size_t)); }
        memcpy(ebuf + elen, l.s, l.n);
        ebuf[elen + l.n] = '\n';
        elen += l.n + 1;
        elmap[neq++] = i;
    }
    ebuf[elen] = 0;
    erec *v = NULL;
    size_t n = 0, cap = 0;
    if (neq) {
        pg_text et = pg_index(pg_tmp(), ebuf, elen);
        for (size_t k = 0; k < sizeof(pats) / sizeof(*pats); k++) {
            const pg_re *r = pg_rx(pats[k].p, PG_RE_I);
            for (size_t pos = 0; nxt(r, ebuf, elen, &pos, &m);) {
                size_t ei = pg_lineno(&et, m.b[0]) - 1;
                size_t orig_li = elmap[ei];
                size_t col = m.b[0] - et.off[ei];
                size_t orig_off = j->t.off[orig_li] + col;
                pg_val *o = OBJ();
                ADD(o, "line", INTV(orig_li + 1));
                ADD(o, "label", pg_strn(j->a, ebuf + m.b[1], m.e[1] - m.b[1]));
                ADD(o, "kind", STRV(pats[k].kind));
                ADD(o, "energy", NUMV(pg_pf(ebuf + m.b[2], m.e[2] - m.b[2])));
                if (n == cap) { cap = cap * 2 + 64; v = pg_trealloc(v, cap * sizeof(*v)); }
                v[n++] = (erec){orig_li + 1, (size_t)pats[k].group, orig_off, o};
            }
        }
    }
    pg_tfree(ebuf); pg_tfree(elmap);
    if (n) pg_sort(v, n, sizeof(*v), cmp_erec);
    pg_val *out = ARR();
    for (size_t i = 0; i < n; i++) PUSH(out, v[i].o);
    pg_tfree(v);
    return out;
}
void pg_read_stability(J *j, pg_val *job) {
    pg_val *spins = ARR(), *stability = ARR();
    pg_match m;
    if (pg_contains(j->s, j->n, "S**2 before annihilation"))
    if (pg_has(j, PG_F_S2) && pg_contains(j->s, j->n, "S**2 before annihilation"))
    EACH(RX("S\\*\\*2 before annihilation\\s+(" NUM "),\\s+after\\s+(" NUM ")"), 0, j->n) {
        pg_val *o = OBJ();
        ADD(o, "line", INTV(lineno(j, m.b[0])));
        ADD(o, "before", NUMV(capf(j, &m, 1)));
        ADD(o, "after", NUMV(capf(j, &m, 2)));
        PUSH(spins, o);
    }
    offs at = {0};
    if (pg_has(j, PG_F_STAB)) {
        pg_ifind_all(&at, j->s, j->n, "stable");
        pg_ifind_all(&at, j->s, j->n, "instabilit");
    }
    size_t *lines = pg_tmalloc((at.n + 1) * sizeof(size_t)), nl = at.n;
    for (size_t i = 0; i < nl; i++) lines[i] = lineno(j, at.v[i]) - 1;
    for (size_t i = 1; i < nl; i++) {
        size_t x = lines[i], k = i;
        while (k && lines[k - 1] > x) lines[k] = lines[k - 1], k--;
        lines[k] = x;
    }
    const pg_re *test = RXF("wavefunction is .*stable|wavefunction has .*instabilit|^\\s*(?:stable under the perturbations considered|not stable)\\.", PG_RE_I);
    for (size_t i = 0; i < nl; i++) {
        if (i && lines[i] == lines[i - 1]) continue;
        size_t li = lines[i];
        pg_span l = pg_line(&j->t, li);
        if (!pg_re_search(test, l.s, l.n, 0, &m)) continue;
        pg_span s = pg_strip(l.s, l.n);
        pg_val *o = OBJ();
        ADD(o, "line", INTV(li + 1));
        ADD(o, "message", pg_strn(j->a, s.s, s.n));
        int bad = pg_ifind(l.s, l.n, "not stable") || pg_ifind(l.s, l.n, "unstable") || pg_ifind(l.s, l.n, "instabilit");
        ADD(o, "stable", bad ? BOOLV(0) : pg_ifind(l.s, l.n, "stable") ? BOOLV(1) : NUL());
        PUSH(stability, o);
    }
    pg_tfree(at.v); pg_tfree(lines);
    ADD(job, "spin_squared", spins);
    ADD(job, "stability", stability);
}

/* NTO eigenvalues are occupations of a transition density, never canonical energies */
static int is_nto(J *j, const offs *pop, const offs *nto, size_t position, size_t end) {
    size_t a = offs_lt(pop, position), b = offs_lt(nto, position);
    long heading = a ? (long)pop->v[a - 1] : -1;
    if (heading >= 0) {
        const char *p = j->s + heading, *nl = memchr(p, '\n', position - (size_t)heading);
        if (pg_contains(p, nl ? (size_t)(nl - p) : position - (size_t)heading, "trans dens")) return 1;
    }
    if (b && (long)nto->v[b - 1] > heading) return 1;
    if (!nto->n) return 0;
    size_t i = lineno(j, end) - 1;
    for (; i < j->t.nl; i++) {
        pg_span l = pg_line(&j->t, i);
        if (l.s < j->s + end) { size_t cut = (size_t)(j->s + end - l.s); l.s += cut; l.n = cut > l.n ? 0 : l.n - cut; }
        pg_span s = pg_strip(l.s, l.n);
        if (!s.n || pg_contains(s.s, s.n, "eigenvalues --")) continue;
        return pg_starts(s, "Natural Transition Orbital Coefficients:");
    }
    return 0;
}
static pg_val *spin_channels(J *j, const offs *pop, const offs *nto) {
    pg_val *records = ARR();
    struct chan { pg_val *rec; double *x[2]; size_t n[2], cap[2]; } ch[2] = {{0}, {0}};
#define FLUSH(c) if ((c)->rec) { for (int q = 0; q < 2; q++) { SET((c)->rec, q ? "virtual" : "occupied", pg_vec(j->a, (c)->x[q], (c)->n[q], 0)); } }
    for (const char *ep = j->s, *ee = j->s + j->n; (ep = pg_memfind(ep, (size_t)(ee - ep), "eigenvalues --")); ep += 14) {
        size_t li = lineno(j, (size_t)(ep - j->s)) - 1;
        pg_span l = pg_line(&j->t, li);
        const char *p = l.s, *le = l.s + l.n;
        while (p < le && (*p == ' ' || *p == '\t')) p++;
        int spin = -1, virt = -1;
        if ((size_t)(le - p) >= 6 && !memcmp(p, "Alpha", 5) && (p[5] == ' ' || p[5] == '\t')) { spin = 0; p += 5; }
        else if ((size_t)(le - p) >= 5 && !memcmp(p, "Beta", 4) && (p[4] == ' ' || p[4] == '\t')) { spin = 1; p += 4; }
        else continue;
        while (p < le && (*p == ' ' || *p == '\t')) p++;
        if ((size_t)(le - p) >= 5 && !memcmp(p, "occ.", 4) && (p[4] == ' ' || p[4] == '\t')) { virt = 0; p += 4; }
        else if ((size_t)(le - p) >= 6 && !memcmp(p, "virt.", 5) && (p[5] == ' ' || p[5] == '\t')) { virt = 1; p += 5; }
        else continue;
        while (p < le && (*p == ' ' || *p == '\t')) p++;
        if ((size_t)(le - p) < 15 || memcmp(p, "eigenvalues --", 14) != 0) continue;
        const char *vals = p + 14;
        if (vals >= le) continue;
        size_t lb = j->t.off[li], lend = lb + l.n;
        if (is_nto(j, pop, nto, lb, lend)) continue;
        struct chan *c = &ch[spin];
        if (!c->rec || (!virt && c->n[1])) {
            FLUSH(c);
            c->n[0] = c->n[1] = 0;
            c->rec = OBJ();
            ADD(c->rec, "line", INTV(li + 1));
            ADD(c->rec, "spin", STRV(spin ? "beta" : "alpha"));
            ADD(c->rec, "occupied", NUL());
            ADD(c->rec, "virtual", NUL());
            PUSH(records, c->rec);
        }
        double local[64];
        int k = pg_nums(vals, (size_t)(le - vals), local, 64);
        if (c->n[virt] + (size_t)k > c->cap[virt]) {
            c->cap[virt] = (c->n[virt] + (size_t)k) * 2;
            c->x[virt] = pg_trealloc(c->x[virt], c->cap[virt] * sizeof(double));
        }
        memcpy(c->x[virt] + c->n[virt], local, (size_t)k * sizeof(double));
        c->n[virt] += (size_t)k;
    }
    for (int s = 0; s < 2; s++) { FLUSH(&ch[s]); pg_tfree(ch[s].x[0]); pg_tfree(ch[s].x[1]); }
#undef FLUSH
    return records;
}
static pg_val *matrix_value(J *j, const pg_matrix *mx, int *complete) {
    size_t n = (size_t)mx->rows * (size_t)mx->cols;
    *complete = 1;
    for (size_t i = 0; i < n; i++) if (isnan(mx->m[i])) { *complete = 0; break; }
    return pg_vec(j->a, mx->m, n, mx->cols);
}
pg_val *pg_read_orbitals(J *j) {
    pg_match m, nb, no;
    int hb = last_lit("NBasis=", RX("NBasis=\\s*(\\d+)"), j, &nb), ho = last_lit("NBsUse=", RX("NBsUse=\\s*(\\d+)"), j, &no);
    int rows = hb ? (int)capi(j, &nb, 1) : 0, cols = ho ? (int)capi(j, &no, 1) : rows;
    pg_val *coefficients = ARR();
    if (pg_has(j, PG_F_MO_COEF) && pg_contains(j->s, j->n, "Molecular Orbital Coefficients:"))
    EACH(RXM("^[ \\t]*(?:(Alpha|Beta)[ \\t]+)?Molecular Orbital Coefficients:[^\\n]*\\n"), 0, j->n) {
        size_t start = line_after(j, m.e[0]);
        pg_matrix mx = pg_blocked_matrix(j->a, &j->t, start, rows, cols, 0);
        if (!mx.m) continue;
        double local[64], *x = NULL;
        size_t nx = 0, cap = 0;
        for (size_t i = start; i < mx.end; i++) {
            pg_span l = pg_line(&j->t, i);
            if (!pg_contains(l.s, l.n, "Eigenvalues --")) continue;
            const char *d = pg_memfind(l.s, l.n, "--") + 2;
            int k = pg_nums(d, (size_t)(l.s + l.n - d), local, 64);
            if (nx + (size_t)k > cap) { cap = (nx + (size_t)k) * 2; x = pg_trealloc(x, cap * sizeof(double)); }
            memcpy(x + nx, local, (size_t)k * sizeof(double));
            nx += (size_t)k;
        }
        char *spin = m.b[1] == SIZE_MAX ? "restricted" : pg_dup(j->a, j->s + m.b[1], m.e[1] - m.b[1]);
        if (m.b[1] != SIZE_MAX) pg_lower(spin);
        pg_val *labels = ARR();
        for (int i = 0; i < mx.rows; i++) PUSH(labels, STRV(mx.labels[i]));
        int complete;
        pg_val *mv = matrix_value(j, &mx, &complete), *o = OBJ();
        ADD(o, "line", INTV(lineno(j, m.b[0])));
        ADD(o, "spin", STRV(spin));
        ADD(o, "ao_labels", labels);
        ADD(o, "eigenvalues", pg_vec(j->a, x, nx, 0));
        ADD(o, "coefficients", mv);
        ADD(o, "complete", BOOLV(complete));
        PUSH(coefficients, o);
        pg_tfree(x);
    }
    offs pop = {0}, nto = {0};
    pg_find_all(&pop, j->s, j->n, "Population analysis using");
    if (pg_has(j, PG_F_EXCITED)) pg_find_all(&nto, j->s, j->n, "Natural Transition Orbital Coefficients:");
    pg_val *out = OBJ();
    ADD(out, "orbitals", spin_channels(j, &pop, &nto));
    ADD(out, "coefficients", coefficients);
    pg_tfree(pop.v); pg_tfree(nto.v);
    return out;
}
pg_val *pg_read_basis(J *j) {
    pg_val *shells = ARR();
    pg_match m, label;
    int hl = last_lit("Standard basis:", RX("Standard basis:\\s*([^\\n]+)"), j, &label);
    if (pg_has(j, PG_F_AO_BASIS) && pg_contains(j->s, j->n, "AO basis set in the form"))
    EACH(RX("AO basis set in the form of general basis input[^\\n]*\\n"), 0, j->n) {
        long atom = -1;
        size_t i = line_after(j, m.e[0]);
        while (i < j->t.nl) {
            pg_span l = pg_line(&j->t, i), w[8];
            int nw = pg_words(l.s, l.n, w, 8);
            if (!nw || (nw == 1 && pg_eq(w[0], "****"))) { i++; continue; }
            if (nw == 2 && pg_isdigits(w[0].s, w[0].n) && pg_eq(w[1], "0")) { atom = atol(w[0].s); i++; continue; }
            static const char *const kinds[] = {"S", "P", "SP", "L", "D", "F", "G", "H", "I"};
            int known = 0;
            for (int k = 0; k < 9 && nw >= 1; k++) known |= pg_eq(w[0], kinds[k]);
            if (atom < 0 || nw < 3 || !known || !pg_isdigits(w[1].s, w[1].n)) break;
            long count = atol(w[1].s);
            pg_val *exps = ARR(), *coefs = ARR();
            long got = 0;
            for (long q = 0; q < count && i + 1 + (size_t)q < j->t.nl; q++) {
                pg_span row = pg_line(&j->t, i + 1 + (size_t)q), d[8];
                int nd = pg_words(row.s, row.n, d, 8);
                if (nd < 2 || nd > 8) break;
                int ok = 1;
                for (int k = 0; k < nd; k++) ok &= pg_isnum(d[k].s, d[k].n);
                if (!ok) break;
                PUSH(exps, NUMV(pg_pf(d[0].s, d[0].n)));
                pg_val *c = ARR();
                for (int k = 1; k < nd; k++) PUSH(c, NUMV(pg_pf(d[k].s, d[k].n)));
                PUSH(coefs, c);
                got++;
            }
            pg_val *o = OBJ();
            ADD(o, "atom", INTV(atom));
            ADD(o, "shell", pg_strn(j->a, w[0].s, w[0].n));
            ADD(o, "scale", NUMV(pg_pf(w[2].s, w[2].n)));
            ADD(o, "exponents", exps);
            ADD(o, "coefficients", coefs);
            ADD(o, "complete", BOOLV(got == count));
            PUSH(shells, o);
            i += (size_t)count + 1;
        }
    }
    pg_val *out = OBJ();
    ADD(out, "label", hl ? capstrip(j, &label, 1) : NUL());
    ADD(out, "shells", shells);
    return out;
}
