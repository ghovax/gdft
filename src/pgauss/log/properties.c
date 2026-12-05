#include "log.h"

/* values of a wrapped packed tensor starting at an offset; 0 when fewer than count are printed */
static int tensor(J *j, size_t from, int count, double *out) {
    int n = 0;
    size_t p = from;
    while (p <= j->n) {
        const char *q = memchr(j->s + p, '\n', j->n - p);
        size_t le = q ? (size_t)(q - j->s) : j->n;
        double local[16];
        int k = pg_nums(j->s + p, le - p, local, 16);
        if (!k) break;
        for (int i = 0; i < k && n < count; i++) out[n++] = local[i];
        if (n >= count) return 1;
        if (!q) break;
        p = le + 1;
    }
    return 0;
}
static int complete(const pg_matrix *m) {
    size_t n = (size_t)m->rows * (size_t)m->cols;
    for (size_t i = 0; i < n; i++) if (isnan(m->m[i])) return 0;
    return 1;
}
pg_val *pg_read_hessians(J *j) {
    pg_val *out = ARR();
    if (!pg_has(j, PG_F_HESSIAN) || !pg_contains(j->s, j->n, "Force constants in Cartesian")) return out;
    int dim = 3 * (int)pg_natoms_last(j);
    pg_match m;
    EACH(RX("Force constants in Cartesian coordinates:[^\\n]*\\n"), 0, j->n) {
        pg_matrix mx = pg_blocked_matrix(j->a, &j->t, line_after(j, m.e[0]), dim, dim, 1);
        if (!mx.m) continue;
        pg_val *o = OBJ();
        ADD(o, "line", INTV(lineno(j, m.b[0])));
        ADD(o, "frame", STRV("input"));
        ADD(o, "matrix", pg_vec(j->a, mx.m, (size_t)mx.rows * (size_t)mx.cols, mx.cols));
        ADD(o, "complete", BOOLV(complete(&mx)));
        PUSH(out, o);
    }
    return out;
}
typedef struct { size_t line, order; pg_val *o; } rec;
typedef struct { rec *v; size_t n, cap; } recs;
static void push_rec(recs *r, size_t line, pg_val *o) {
    rec x = {line, r->n, o};
    PG_VPUSH(r->v, r->n, r->cap, x);
}
static int cmp_rec(const void *a, const void *b) {
    const rec *x = a, *y = b;
    if (x->line != y->line) return x->line < y->line ? -1 : 1;
    return (x->order > y->order) - (x->order < y->order);
}
static pg_val *sorted(J *j, recs *r) {
    pg_val *out = ARR();
    if (r->n) pg_sort(r->v, r->n, sizeof(rec), cmp_rec);
    for (size_t i = 0; i < r->n; i++) PUSH(out, r->v[i].o);
    return out;
}
static pg_val *polar_record(J *j, size_t off, double freq, pg_val *matrix, int full) {
    pg_val *o = OBJ();
    ADD(o, "line", INTV(lineno(j, off)));
    ADD(o, "frequency", NUMV(freq));
    ADD(o, "frame", STRV("standard"));
    ADD(o, "tensor", matrix);
    ADD(o, "complete", BOOLV(full));
    return o;
}
static pg_val *unpack(J *j, const double *p) {
    const double t[9] = {p[0], p[1], p[3], p[1], p[2], p[4], p[3], p[4], p[5]};
    return pg_vec(j->a, t, 9, 3);
}
void pg_read_response(J *j, pg_val *job) {
    if (!pg_has(j, PG_F_RESPONSE)) {
        ADD(job, "polarizability", ARR());
        ADD(job, "hyperpolarizability", ARR());
        return;
    }
    recs polar = {0}, hyper = {0};
    pg_match m, start;
    double v[16];
    if (pg_contains(j->s, j->n, "SCF Polarizability"))
    EACH(RX("SCF Polarizability for W=\\s*(" NUM "):[^\\n]*\\n"), 0, j->n) {
        pg_matrix mx = pg_blocked_matrix(j->a, &j->t, line_after(j, m.e[0]), 3, 3, 1);
        if (!mx.m) continue;
        push_rec(&polar, lineno(j, m.b[0]),
                 polar_record(j, m.b[0], capf(j, &m, 1), pg_vec(j->a, mx.m, 9, 3), complete(&mx)));
    }
    if (pg_contains(j->s, j->n, "Polarizability="))
    EACH(RXM("^[ \\t]*Polarizability=([^\\n]*)"), 0, j->n) {
        if (!tensor(j, m.b[1], 6, v)) continue;
        push_rec(&polar, lineno(j, m.b[0]), polar_record(j, m.b[0], 0.0, unpack(j, v), 1));
    }
    if (!polar.n && pg_contains(j->s, j->n, "Exact polarizability:")) EACH(RX("Exact polarizability:([^\\n]+)"), 0, j->n) {
        if (pg_nums(j->s + m.b[1], m.e[1] - m.b[1], v, 16) != 6) continue;
        push_rec(&polar, lineno(j, m.b[0]), polar_record(j, m.b[0], 0.0, unpack(j, v), 1));
    }
    if (pg_contains(j->s, j->n, "HyperPolar"))
    EACH(RXM("^[ \\t]*HyperPolar[ \\t]*=([^\\n]*)"), 0, j->n) {
        if (!tensor(j, m.b[1], 10, v)) continue;
        static const char *const keys[] = {"xxx", "xxy", "xyy", "yyy", "xxz", "xyz", "yyz", "xzz", "yzz", "zzz"};
        pg_val *o = OBJ(), *c = OBJ();
        for (int k = 0; k < 10; k++) ADD(c, keys[k], NUMV(v[k]));
        ADD(o, "line", INTV(lineno(j, m.b[0])));
        ADD(o, "frame", STRV("standard"));
        ADD(o, "components", c);
        push_rec(&hyper, lineno(j, m.b[0]), o);
    }
    if (pg_contains(j->s, j->n, "Dipole polarizability, Alpha") || pg_contains(j->s, j->n, "First dipole hyperpolarizability, Beta"))
    EACH(RX("(Dipole polarizability, Alpha|First dipole hyperpolarizability, Beta) \\(([^)]+)\\)\\.[^\\n]*\\n"), 0, j->n) {
        if (!first_in(RX("(?:Alpha|Beta)\\([^\\n]+\\):\\s*\\n[^\\n]*\\n"), j, m.e[0], j->n, &start)) continue;
        pg_val *comp = OBJ();
        for (size_t i = line_after(j, start.e[0]); i < j->t.nl; i++) {
            pg_span l = pg_line(&j->t, i), w[8];
            int nw = pg_words(l.s, l.n, w, 8);
            int ok = nw == 4;
            if (ok) {
                ok = pg_eq(w[0], "iso") || pg_eq(w[0], "aniso");
                if (!ok && (w[0].n == 2 || w[0].n == 3)) {
                    ok = 1;
                    for (size_t k = 0; k < w[0].n; k++) ok &= w[0].s[k] >= 'x' && w[0].s[k] <= 'z';
                }
            }
            if (!ok) { if (comp->n) break; continue; }
            SET(comp, pg_dup(j->a, w[0].s, w[0].n), NUMV(pg_pf(w[1].s, w[1].n)));
        }
        if (!comp->n) continue;
        pg_val *o = OBJ();
        ADD(o, "line", INTV(lineno(j, m.b[0])));
        ADD(o, "frame", caps(j, &m, 2));
        ADD(o, "components", comp);
        push_rec(j->s[m.b[1]] == 'D' ? &polar : &hyper, lineno(j, m.b[0]), o);
    }
    ADD(job, "polarizability", sorted(j, &polar));
    ADD(job, "hyperpolarizability", sorted(j, &hyper));
}
pg_val *pg_read_nmr(J *j) {
    pg_val *out = ARR();
    if (!pg_has(j, PG_F_NMR) || !pg_contains(j->s, j->n, "Isotropic")) return out;
    pg_match m, x;
    EACH(RXM("^[ \\t]*(\\d+)[ \\t]+([A-Z][a-z]?)[ \\t]+Isotropic\\s*=\\s*(" NUM ")\\s+Anisotropy\\s*=\\s*(" NUM ")"), 0, j->n) {
        size_t p = m.e[0];
        for (int k = 0; k < 4 && p < j->n; k++) {
            const char *q = memchr(j->s + p, '\n', j->n - p);
            p = q ? (size_t)(q - j->s) + 1 : j->n;
        }
        double t[9];
        for (int i = 0; i < 9; i++) t[i] = NAN;
        for (size_t pos = m.e[0]; nxt(RX("([XYZ]{2})=\\s*(" NUM ")"), j->s, p, &pos, &x);)
            t[3 * (j->s[x.b[1]] - 'X') + (j->s[x.b[1] + 1] - 'X')] = capf(j, &x, 2);
        int full = 1;
        for (int i = 0; i < 9; i++) full &= !isnan(t[i]);
        pg_val *o = OBJ();
        ADD(o, "line", INTV(lineno(j, m.b[0])));
        ADD(o, "atom", INTV(capi(j, &m, 1)));
        ADD(o, "element", caps(j, &m, 2));
        ADD(o, "isotropic", NUMV(capf(j, &m, 3)));
        ADD(o, "anisotropy", NUMV(capf(j, &m, 4)));
        ADD(o, "tensor", pg_vec(j->a, t, 9, 3));
        ADD(o, "complete", BOOLV(full));
        PUSH(out, o);
    }
    return out;
}
pg_val *pg_read_solvent(J *j) {
    pg_val *records = ARR(), *contributions = ARR();
    if (!pg_has(j, PG_F_SOLVENT)) {
        pg_val *out = OBJ();
        ADD(out, "parameters", records);
        ADD(out, "contributions", contributions);
        return out;
    }
    pg_match m;
    if (pg_contains(j->s, j->n, "Solvent"))
    EACH(RX("Solvent\\s*:\\s*([^,\\n]+),\\s*Eps=\\s*(" NUM ")\\s+Eps\\(inf\\)=\\s*(" NUM ")"), 0, j->n) {
        pg_val *o = OBJ();
        ADD(o, "line", INTV(lineno(j, m.b[0])));
        ADD(o, "solvent", capstrip(j, &m, 1));
        ADD(o, "epsilon", NUMV(capf(j, &m, 2)));
        ADD(o, "epsilon_infinity", NUMV(capf(j, &m, 3)));
        PUSH(records, o);
    }
    if (pg_ifind(j->s, j->n, "dispersion energy") || pg_ifind(j->s, j->n, "cavitation energy") || pg_ifind(j->s, j->n, "repulsion energy"))
    for (size_t pos = 0; nxt(RXF("(dispersion|cavitation|repulsion) energy\\s+([^=\\n]+)=\\s*(" NUM ")", PG_RE_I), j->s, j->n, &pos, &m);) {
        pg_span u = pg_strip(j->s + m.b[2], m.e[2] - m.b[2]);
        char *lbl = pg_dup(j->a, j->s + m.b[1], m.e[1] - m.b[1]);
        pg_lower(lbl);
        pg_val *o = OBJ();
        ADD(o, "label", STRV(lbl));
        ADD(o, "units", pg_strn(j->a, u.s, u.n));
        ADD(o, "value", NUMV(capf(j, &m, 3)));
        PUSH(contributions, o);
    }
    pg_val *out = OBJ();
    ADD(out, "pcm", BOOLV(pg_contains(j->s, j->n, "Polarizable Continuum Model")));
    ADD(out, "parameters", records);
    ADD(out, "contributions", contributions);
    return out;
}

pg_val *pg_read_dielectric(J *j) {
    if (!pg_has(j, PG_F_DIEL)) return NUL();
    int has_ddh = pg_contains(j->s, j->n, "Dielectric-Dependent Hybrid (");
    int has_diel = pg_contains(j->s, j->n, "Static Dielectric Function (RPA");
    if (!has_ddh && !has_diel) return NUL();
    pg_val *ddh = NUL();
    double volume = NAN, eps_inf = NAN, eps_sos = NAN;
    pg_match m;
    if (has_ddh && last_in(RX("Dielectric-Dependent Hybrid \\(([^)]+)\\) Summary:"), j, &m)) {
        size_t s0 = m.b[0], s1 = s0 + 1024 < j->n ? s0 + 1024 : j->n;
        pg_val *meth = capstrip(j, &m, 1);
        pg_match mo, mv, mr, ms, mw, mx, ml;
        int ok = first_in(RX("Outer iterations\\s*=\\s*(\\d+)\\s*\\(Converged:\\s*(Yes|No)\\)"), j, s0, s1, &mo)
              && first_in(RX("Molecular volume\\s*=\\s*(" NUM ")"), j, s0, s1, &mv)
              && first_in(RX("Dielectric constant \\(RPA\\)\\s*=\\s*(" NUM ")"), j, s0, s1, &mr)
              && first_in(RX("Dielectric constant \\(SOS, q=0\\)\\s*=\\s*(" NUM ")"), j, s0, s1, &ms)
              && first_in(RX("Range-separation omega\\s*=\\s*(" NUM ")"), j, s0, s1, &mw)
              && first_in(RX("Short-range HF exchange\\s*=\\s*(" NUM ")"), j, s0, s1, &mx)
              && first_in(RX("Long-range HF exchange\\s*=\\s*(" NUM ")"), j, s0, s1, &ml);
        if (ok) {
            volume = capf(j, &mv, 1);
            eps_inf = capf(j, &mr, 1);
            eps_sos = capf(j, &ms, 1);
            ddh = OBJ();
            ADD(ddh, "method", meth);
            ADD(ddh, "outer_iters", INTV(capi(j, &mo, 1)));
            ADD(ddh, "converged", BOOLV(j->s[mo.b[2]] == 'Y'));
            ADD(ddh, "volume", NUMV(volume));
            ADD(ddh, "eps_inf", NUMV(eps_inf));
            ADD(ddh, "eps_sos", NUMV(eps_sos));
            ADD(ddh, "omega", NUMV(capf(j, &mw, 1)));
            ADD(ddh, "hyb_x", NUMV(capf(j, &mx, 1)));
            ADD(ddh, "hyb_lr", NUMV(capf(j, &ml, 1)));
        }
    }
    pg_val *atoms = ARR();
    if (has_diel && last_in(RX("Static Dielectric Function \\(RPA"), j, &m)) {
        size_t s0 = m.b[0], s1 = s0 + 8192 < j->n ? s0 + 8192 : j->n;
        pg_match mv, mr, ms, ma;
        if (first_in(RX("Molecular volume\\s*=\\s*(" NUM ")"), j, s0, s1, &mv)) volume = capf(j, &mv, 1);
        if (first_in(RX("Dielectric constant \\(RPA\\)\\s*=\\s*(" NUM ")"), j, s0, s1, &mr)) eps_inf = capf(j, &mr, 1);
        if (first_in(RX("Dielectric constant \\(SOS, q=0\\)\\s*=\\s*(" NUM ")"), j, s0, s1, &ms)) eps_sos = capf(j, &ms, 1);
        if (first_in(RX("Atomic Dielectric Contributions:"), j, s0, s1, &ma)) {
            for (size_t i = line_after(j, ma.e[0]); i < j->t.nl; i++) {
                pg_span l = pg_line(&j->t, i), w[4];
                if (pg_words(l.s, l.n, w, 4) != 3) break;
                if (!w[0].n || w[0].s[0] < '0' || w[0].s[0] > '9') break;
                pg_val *ao = OBJ();
                ADD(ao, "atom", INTV(strtol(w[0].s, NULL, 10)));
                ADD(ao, "element", pg_strn(j->a, w[1].s, w[1].n));
                ADD(ao, "eps", NUMV(pg_pf(w[2].s, w[2].n)));
                PUSH(atoms, ao);
            }
        }
    }
    if (ddh->t == PG_NULL && isnan(volume) && isnan(eps_inf) && !atoms->n) return NUL();
    pg_val *out = OBJ();
    ADD(out, "volume", NUMV(volume));
    ADD(out, "eps_inf", NUMV(eps_inf));
    ADD(out, "eps_sos", NUMV(eps_sos));
    ADD(out, "atoms", atoms);
    ADD(out, "ddh", ddh);
    return out;
}

pg_val *pg_read_boys(J *j) {
    if (!pg_has(j, PG_F_BOYS) || !pg_contains(j->s, j->n, "Foster-Boys Orbital Localization:")) return NUL();
    pg_match m;
    if (!last_in(RX("Foster-Boys Orbital Localization:"), j, &m)) return NUL();
    size_t s0 = m.b[0], s1 = s0 + 16384 < j->n ? s0 + 16384 : j->n;
    pg_match mn, ms, ml;
    if (!first_in(RX("Occupied orbitals\\s*=\\s*(\\d+)"), j, s0, s1, &mn)
        || !first_in(RX("Jacobi sweeps\\s*=\\s*(\\d+)"), j, s0, s1, &ms)
        || !first_in(RX("Localization spread\\s*=\\s*(" NUM ")"), j, s0, s1, &ml))
        return NUL();
    pg_val *orbs = ARR();
    pg_match mo;
    for (size_t pos = s0; nxt(RX("LMO\\s+(\\d+):\\s+(BD|LP/CR)\\s+\\(([^)]+)\\)"), j->s, s1, &pos, &mo);) {
        pg_val *o = OBJ();
        ADD(o, "index", INTV(capi(j, &mo, 1)));
        ADD(o, "kind", STRV(j->s[mo.b[2]] == 'B' ? "Bond" : "Core / Lone pair"));
        ADD(o, "centers", capstrip(j, &mo, 3));
        PUSH(orbs, o);
    }
    pg_val *out = OBJ();
    ADD(out, "nocc", INTV(capi(j, &mn, 1)));
    ADD(out, "sweeps", INTV(capi(j, &ms, 1)));
    ADD(out, "spread", NUMV(capf(j, &ml, 1)));
    ADD(out, "orbitals", orbs);
    return out;
}
