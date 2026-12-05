#include "log.h"
#include <strings.h>

static void state_label(J *j, const char *label, size_t n, pg_val *o) {
    static const char *const names[] = {"Singlet", "Doublet", "Triplet", "Quartet", "Quintet", "Sextet", "Septet"};
    const char *dash = memchr(label, '-', n);
    size_t ns = dash ? (size_t)(dash - label) : n;
    long mult = 0;
    int have = 0;
    for (int k = 0; k < 7; k++)
        if (strlen(names[k]) == ns && !strncasecmp(names[k], label, ns)) { mult = k + 1; have = 1; }
    if (!have && ns && ns < 32) {
        char buf[32], *end;
        memcpy(buf, label, ns); buf[ns] = 0;
        double v = strtod(buf, &end);
        if (end != buf && !*end && isfinite(v)) { mult = lrint(v); have = 1; }
    }
    ADD(o, "multiplicity", have ? INTV(mult) : NUL());
    const char *sym = dash ? dash + 1 : label + n;
    size_t m = (size_t)(label + n - sym);
    ADD(o, "symmetry", !m || memchr(sym, '?', m) ? NUL() : pg_strn(j->a, sym, m));
}
/* rows of one transition-moment table starting at an offset; returns their number */
typedef struct { long state; int nv; double v[5]; } mrow;
static size_t moment_rows(J *j, size_t from, mrow **out) {
    mrow *r = NULL;
    size_t n = 0, cap = 0;
    for (size_t i = line_after(j, from); i < j->t.nl; i++) {
        pg_span l = pg_line(&j->t, i), w[8];
        int nw = pg_words(l.s, l.n, w, 8);
        if (nw < 4 || !pg_isdigits(w[0].s, w[0].n)) break;
        if (n == cap) { cap = cap * 2 + 16; r = pg_trealloc(r, cap * sizeof(*r)); }
        r[n].state = atol(w[0].s);
        r[n].nv = nw - 1 > 5 ? 5 : nw - 1;
        for (int k = 0; k < r[n].nv; k++) r[n].v[k] = pg_pf(w[k + 1].s, w[k + 1].n);
        n++;
    }
    *out = r;
    return n;
}
static const char *const mkeys[] = {"x", "y", "z", "strength", "oscillator"};
static pg_val *moment_obj(J *j, const mrow *r, int with_state) {
    pg_val *o = OBJ();
    if (with_state) ADD(o, "state", INTV(r->state));
    for (int k = 0; k < r->nv; k++) ADD(o, mkeys[k], NUMV(r->v[k]));
    return o;
}
typedef struct { size_t off, n; mrow *rows; } mtable;
typedef struct { mtable *t; size_t n; } mtables;
static mtables moment_tables(J *j, const char *title) {
    mtables out = {0};
    size_t cap = 0, len = strlen(title);
    offs at = {0};
    pg_ifind_all(&at, j->s, j->n, title);
    size_t done = 0;
    for (size_t i = 0; i < at.n; i++) {
        if (at.v[i] < done) continue;
        const char *p = memchr(j->s + at.v[i] + len, '\n', j->n - at.v[i] - len);
        if (!p) continue;
        p = memchr(p + 1, '\n', (size_t)(j->s + j->n - p - 1));
        if (!p) continue;
        done = (size_t)(p - j->s) + 1;
        if (out.n == cap) { cap = cap * 2 + 8; out.t = pg_trealloc(out.t, cap * sizeof(mtable)); }
        mtable *t = &out.t[out.n++];
        t->off = at.v[i];
        t->n = moment_rows(j, done, &t->rows);
    }
    pg_tfree(at.v);
    return out;
}
static pg_val *nto_values(J *j, int virt, const offs *pop, const offs *nto) {
    double local[64], *x = NULL;
    size_t n = 0, cap = 0, end = 0;
    int have = 0;
    pg_match m;
    const pg_re *r = virt ? RXM("^[ \\t]*Alpha[ \\t]+virt\\. eigenvalues --([^\\n]+)")
                          : RXM("^[ \\t]*Alpha[ \\t]+occ\\. eigenvalues --([^\\n]+)");
    EACH(r, 0, j->n) {
        /* same test as the orbital reader: transition-density analyses only */
        size_t a = offs_lt(pop, m.b[0]), b = offs_lt(nto, m.b[0]);
        long heading = a ? (long)pop->v[a - 1] : -1;
        int is = 0;
        if (heading >= 0) {
            const char *p = j->s + heading, *nl = memchr(p, '\n', m.b[0] - (size_t)heading);
            is = pg_contains(p, nl ? (size_t)(nl - p) : m.b[0] - (size_t)heading, "trans dens");
        }
        if (!is && b && (long)nto->v[b - 1] > heading) is = 1;
        if (!is) {
            for (size_t i = lineno(j, m.e[0]); i < j->t.nl; i++) {
                pg_span s = pg_strip(pg_line(&j->t, i).s, pg_line(&j->t, i).n);
                pg_match q;
                if (!s.n || pg_re_at(RX("(?:Alpha|Beta)\\s+(?:occ|virt)\\. eigenvalues --"), s.s, s.n, 0, &q)) continue;
                is = pg_starts(s, "Natural Transition Orbital Coefficients:");
                break;
            }
        }
        if (!is) continue;
        if (!have || pg_strip(j->s + end, m.b[0] - end).n) n = 0;
        int k = pg_nums(j->s + m.b[1], m.e[1] - m.b[1], local, 64);
        if (n + (size_t)k > cap) { cap = (n + (size_t)k) * 2; x = pg_trealloc(x, cap * sizeof(double)); }
        memcpy(x + n, local, (size_t)k * sizeof(double));
        n += (size_t)k;
        end = m.e[0];
        have = 1;
    }
    pg_val *v = pg_vec(j->a, x, n, 0);
    pg_tfree(x);
    return v;
}
void pg_read_excited(J *j, pg_val *job) {
    if (!pg_has(j, PG_F_EXCITED)) {
        ADD(job, "excitations", ARR());
        ADD(job, "excited_energies", ARR());
        ADD(job, "length_moments", ARR());
        ADD(job, "velocity_moments", ARR());
        ADD(job, "magnetic_moments", ARR());
        ADD(job, "nto_states", ARR());
        ADD(job, "nto_holes", ARR());
        ADD(job, "nto_particles", ARR());
        return;
    }
    pg_match m;
    pg_val *roots = OBJ(), *excitations = ARR();
    if (pg_contains(j->s, j->n, "Root"))
    if (pg_contains(j->s, j->n, "Root "))
    EACH(RX("Root\\s+(\\d+) (has converged|not converged)"), 0, j->n)
        SET(roots, pg_fmt(j->a, "%ld", capi(j, &m, 1)), BOOLV(j->s[m.b[2]] == 'h'));
    pg_match *mk = NULL;
    size_t n = 0, cap = 0;
    if (pg_contains(j->s, j->n, "Excited State"))
    EACH(RX("Excited State\\s+(\\d+):\\s+(\\S+)\\s+(" NUM ") eV\\s+(" NUM ") nm\\s+f=(" NUM ")\\s+<S\\*\\*2>=(" NUM ")"), 0, j->n) {
        if (n == cap) { cap = cap * 2 + 32; mk = pg_trealloc(mk, cap * sizeof(*mk)); }
        mk[n++] = m;
    }
    mtables tables[3];
    static const char *const titles[] = {"Ground to excited state transition electric dipole moments",
                                         "Ground to excited state transition velocity dipole moments",
                                         "Ground to excited state transition magnetic dipole moments"};
    int has_mom = pg_contains(j->s, j->n, "Ground to excited");
    for (int k = 0; k < 3; k++) tables[k] = has_mom ? moment_tables(j, titles[k]) : (mtables){0};
    for (size_t i = 0; i < n; i++) {
        long state = capi(j, &mk[i], 1);
        pg_val *own[3];
        for (int k = 0; k < 3; k++) {
            own[k] = NUL();
            size_t lo = 0, hi = tables[k].n;
            while (lo < hi) { size_t mid = (lo + hi) / 2; if (tables[k].t[mid].off < mk[i].b[0]) lo = mid + 1; else hi = mid; }
            if (!lo) continue;
            const mtable *t = &tables[k].t[lo - 1];
            for (size_t q = t->n; q-- > 0;) if (t->rows[q].state == state) { own[k] = moment_obj(j, &t->rows[q], 0); break; }
        }
        size_t b = mk[i].e[0], stop;
        if (i + 1 < n) stop = mk[i + 1].b[0];
        else {
            const char *p = pg_memfind(j->s + b, j->n - b, "SavETr:");
            stop = p ? (size_t)(p - j->s) : j->n;
        }
        pg_val *configs = ARR();
        EACH(RXM("^\\s*(\\d+)([AB]?)\\s*(->|<-)\\s*(\\d+)([AB]?)\\s+(" NUM ")\\s*$"), b, stop) {
            pg_val *o = OBJ();
            ADD(o, "occupied", INTV(capi(j, &m, 1)));
            ADD(o, "virtual", INTV(capi(j, &m, 4)));
            ADD(o, "direction", caps(j, &m, 3));
            ADD(o, "amplitude", NUMV(capf(j, &m, 6)));
            char s = m.e[2] > m.b[2] ? j->s[m.b[2]] : 0;
            ADD(o, "spin", s ? STRV(s == 'A' ? "alpha" : "beta") : NUL());
            PUSH(configs, o);
        }
        pg_val *o = OBJ();
        ADD(o, "state", INTV(state));
        ADD(o, "line", INTV(lineno(j, mk[i].b[0])));
        ADD(o, "label", caps(j, &mk[i], 2));
        state_label(j, j->s + mk[i].b[2], mk[i].e[2] - mk[i].b[2], o);
        ADD(o, "energy", NUMV(capf(j, &mk[i], 3)));
        ADD(o, "wavelength", NUMV(capf(j, &mk[i], 4)));
        ADD(o, "oscillator", NUMV(capf(j, &mk[i], 5)));
        ADD(o, "spin_squared", NUMV(capf(j, &mk[i], 6)));
        ADD(o, "configurations", configs);
        ADD(o, "length", own[0]);
        ADD(o, "velocity", own[1]);
        ADD(o, "magnetic", own[2]);
        PUSH(excitations, o);
    }
    pg_tfree(mk);
    ADD(job, "root_convergence", roots);
    ADD(job, "td_converged", BOOLV(pg_contains(j->s, j->n, "Convergence achieved on expansion vectors.")));
    ADD(job, "excitations", excitations);
    pg_val *energies = ARR();
    if (pg_contains(j->s, j->n, "E(TD-HF/TD-DFT)"))
    EACH(RX("Total Energy, E\\(TD-HF/TD-DFT\\)\\s*=\\s*(" NUM ")"), 0, j->n) {
        pg_val *o = OBJ();
        ADD(o, "line", INTV(lineno(j, m.b[0])));
        ADD(o, "energy", NUMV(capf(j, &m, 1)));
        PUSH(energies, o);
    }
    ADD(job, "excited_energies", energies);
    static const char *const names[] = {"length_moments", "velocity_moments", "magnetic_moments"};
    for (int k = 0; k < 3; k++) {
        pg_val *list = ARR();
        if (tables[k].n) {
            const mtable *t = &tables[k].t[tables[k].n - 1];
            for (size_t q = 0; q < t->n; q++) PUSH(list, moment_obj(j, &t->rows[q], 1));
        }
        ADD(job, names[k], list);
        for (size_t q = 0; q < tables[k].n; q++) pg_tfree(tables[k].t[q].rows);
        pg_tfree(tables[k].t);
    }
    pg_val *states = ARR();
    if (pg_contains(j->s, j->n, "Saving Alpha spin NTOs"))
    EACH(RX("Saving Alpha spin NTOs for state\\s+(\\d+)"), 0, j->n) PUSH(states, INTV(capi(j, &m, 1)));
    ADD(job, "nto_states", states);
    offs pop = {0}, nto = {0};
    pg_find_all(&pop, j->s, j->n, "Population analysis using");
    pg_find_all(&nto, j->s, j->n, "Natural Transition Orbital Coefficients:");
    int has_eig = nto.n > 0 && pg_contains(j->s, j->n, "eigenvalues --");
    ADD(job, "nto_holes", has_eig ? nto_values(j, 0, &pop, &nto) : ARR());
    ADD(job, "nto_particles", has_eig ? nto_values(j, 1, &pop, &nto) : ARR());
    pg_tfree(pop.v); pg_tfree(nto.v);
}
