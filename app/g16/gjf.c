/* One step of the input: Link 0, route, title, charge and multiplicity, then the molecule. */
#include "parse.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

/* the title section, then the charge and multiplicity line */
static int read_header(gjf_rd *rd, gjf_job *job) {
    char line[LINE_CAP], tok[MAXTOK][TOK_CAP];
    size_t len = 0;
    int have;
    while ((have = gjf_raw(rd, line)) && gjf_blank(line)) {
    }
    while (have && !gjf_blank(line)) {
        const int put = snprintf(job->title + len, sizeof(job->title) - len, "%s%s", len ? " " : "", gjf_trim(line));
        if (put > 0 && (size_t)put < sizeof(job->title) - len)
            len += (size_t)put;
        have = gjf_raw(rd, line);
    }
    if (!len)
        return gjf_fail(rd, "missing title section");
    if (!gjf_line(rd, line))
        return gjf_fail(rd, "expected the charge and multiplicity line after the title");
    const int ncm = gjf_split(line, " \t,", tok);
    if (ncm < 2 || (ncm % 2) || !gjf_int(tok[0], &job->charge) || !gjf_int(tok[1], &job->mult))
        return gjf_fail(rd, "expected the charge and multiplicity line after the title");
    if (ncm > 2) {
        const int nf = (ncm - 2) / 2;
        if (job->frag_count < nf)
            job->frag_count = nf;
        for (int f = 0; f < nf && f < 16; f++)
            if (!gjf_int(tok[2 + 2 * f], &job->frag_chg[f]) || !gjf_int(tok[3 + 2 * f], &job->frag_mult[f]))
                return gjf_fail(rd, "bad fragment charge/multiplicity");
    }
    return 0;
}

static int read_mol(gjf_rd *rd, gjf_job *job) {
    char line[LINE_CAP];
    job->mol = rd->p;
    if (!gjf_line(rd, line) || gjf_blank(line))
        return gjf_fail(rd, "missing molecule specification");
    if (gjf_mol(rd, job, line))
        return -1;
    job->mol_len = (size_t)(rd->p - job->mol);
    return gjf_check(job, rd->err, rd->cap);
}

/* the general basis section, after the connectivity table when the route asks for one */
static int read_alter(gjf_rd *rd, gjf_job *job, int skip_conn) {
    char line[LINE_CAP], tok[MAXTOK][TOK_CAP];
    if (skip_conn)
        while (job->connectivity && job->geom == GJF_GEOM_INPUT && gjf_line(rd, line) && !gjf_blank(line)) {
        }
    const int nsec = job->unres ? 2 : 1;
    for (int s = 0; s < nsec; s++) {
        while (gjf_line(rd, line) && !gjf_blank(line)) {
            const int nt = gjf_split(line, " \t,", tok);
            if (nt < 0 || (nt % 2))
                return gjf_fail(rd, "Guess=Alter expects pairs of orbital indices");
            for (int i = 0; i < nt; i += 2) {
                int a, b;
                if (!gjf_int(tok[i], &a) || !gjf_int(tok[i + 1], &b) || a < 1 || b < 1)
                    return gjf_fail(rd, "Guess=Alter orbital indices must be positive integers");
                if (job->n_alter >= 64)
                    return gjf_fail(rd, "too many Guess=Alter pairs");
                job->alter[job->n_alter][0] = s;
                job->alter[job->n_alter][1] = a - 1;
                job->alter[job->n_alter][2] = b - 1;
                job->n_alter++;
            }
        }
    }
    return 0;
}

static int read_extra_mol(gjf_rd *rd, gjf_job *job, double *xyz_out) {
    gjf_job tmp = { 0 };
    if (read_header(rd, &tmp) || read_mol(rd, &tmp))
        return -1;
    if (tmp.natm != job->natm)
        return gjf_fail(rd, "QST molecule atom count mismatch");
    for (int i = 0; i < job->natm; i++)
        if (tmp.z[i] != job->z[i])
            return gjf_fail(rd, "QST molecule element mismatch");
    memcpy(xyz_out, tmp.xyz, (size_t)(3 * job->natm) * sizeof(double));
    return 0;
}

static int read_modred(gjf_rd *rd, gjf_job *job) {
    char line[LINE_CAP], tok[MAXTOK][TOK_CAP];
    while (gjf_line(rd, line) && !gjf_blank(line)) {
        const int n = gjf_split(line, " \t", tok);
        if (!strncasecmp(tok[0], "atoms=", 6) || !strcasecmp(tok[0], "atoms") || !strncasecmp(tok[0], "notatoms=", 9) || !strcasecmp(tok[0], "notatoms")) {
            /* NMR Atoms=/NotAtoms= section lines stage the output-filter selection (engine stays all-atom);
             * anything else keeps the loud reject below. Route inline lists land in the same fields. */
            if (!(job->prop_flags & 1))
                return gjf_fail(rd, "atom selections are not supported: %s", tok[0]);
            const int excl = !strncasecmp(tok[0], "notatoms", 8);
            if (job->nmr_sel && job->nmr_sel != (excl ? 2 : 1))
                return gjf_fail(rd, "NMR takes one Atoms or NotAtoms selection: %s", tok[0]);
            char *eq = strchr(line, '=');
            char vb[LINE_CAP];
            if (eq)
                snprintf(vb, sizeof(vb), "%s", eq + 1);
            else {
                const char *sp = strchr(line, ' ');
                const char *tb = strchr(line, '\t');
                const char *st = sp && tb ? (sp < tb ? sp : tb) : (sp ? sp : tb);
                if (!st)
                    return gjf_fail(rd, "NMR Atoms needs a 1-based atom list: %s", tok[0]);
                snprintf(vb, sizeof(vb), "%s", st);
            }
            char *vs = gjf_trim(vb);
            if (*vs == '(') {
                const size_t vl = strlen(vs);
                if (vl < 2 || vs[vl - 1] != ')')
                    return gjf_fail(rd, "NMR Atoms needs a 1-based atom list: %s", tok[0]);
                vs[vl - 1] = 0, vs++;
            }
            const char *p = vs;
            int added = 0;
            while (*p) {
                while (*p == ' ' || *p == '\t' || *p == ',')
                    p++;
                if (!*p)
                    break;
                char *e = NULL;
                const long a = strtol(p, &e, 10);
                if (e == p)
                    return gjf_fail(rd, "NMR Atoms needs a 1-based atom list: %s", tok[0]);
                p = e;
                long b = a;
                if (*p == '-') {
                    p++;
                    const long c = strtol(p, &e, 10);
                    if (e == p)
                        return gjf_fail(rd, "NMR Atoms needs a 1-based atom list: %s", tok[0]);
                    b = c, p = e;
                }
                if (a < 1 || b < 1 || a > job->natm || b > job->natm || b < a)
                    return gjf_fail(rd, "NMR Atoms needs indices 1..%d: %s", job->natm, tok[0]);
                for (long k = a; k <= b; k++) {
                    int dup = 0;
                    for (int q = 0; q < job->nmr_nsel; q++)
                        if (job->nmr_sel_idx[q] == (int)k - 1) {
                            dup = 1;
                            break;
                        }
                    if (!dup) {
                        if (job->nmr_nsel >= GJF_MAXATM)
                            return gjf_fail(rd, "NMR Atoms needs indices 1..%d: %s", job->natm, tok[0]);
                        job->nmr_sel_idx[job->nmr_nsel++] = (int)k - 1, added++;
                    }
                }
                while (*p == ' ' || *p == '\t')
                    p++;
                if (*p == ',')
                    p++;
                else if (*p)
                    return gjf_fail(rd, "NMR Atoms needs a 1-based atom list: %s", tok[0]);
            }
            if (!added && !job->nmr_nsel)
                return gjf_fail(rd, "NMR Atoms needs a 1-based atom list: %s", tok[0]);
            job->nmr_sel = excl ? 2 : 1;
            continue;
        }
        if (n < 3)
            continue;
        const char k = (char)toupper((unsigned char)tok[0][0]);
        if (k != 'B' && k != 'A' && k != 'D')
            continue;
        const int nat = k == 'B' ? 2 : k == 'A' ? 3
                                                : 4;
        if (n < 1 + nat || job->nmods >= GJF_MAXMOD)
            continue;
        gjf_mod m = { .kind = k };
        int ok = 1;
        for (int i = 0; i < nat; i++) {
            int idx = 0;
            if (!gjf_int(tok[1 + i], &idx) || idx < 1 || idx > job->natm)
                ok = 0;
            m.atm[i] = idx - 1;
        }
        if (!ok)
            return gjf_fail(rd, "ModRedundant atom index out of range");
        int pos = 1 + nat;
        if (pos < n && toupper((unsigned char)tok[pos][0]) == 'S') {
            int ns = 0;
            double st = 0.0;
            if (pos + 2 >= n || !gjf_int(tok[pos + 1], &ns) || ns < 1 || !gjf_num(tok[pos + 2], &st))
                return gjf_fail(rd, "ModRedundant S requires nsteps and stepsize");
            m.nsteps = ns;
            m.step = (k == 'B') ? st * BOHR_ANG : st * (3.14159265358979323846 / 180.0);
        }
        job->mods[job->nmods++] = m;
    }
    return 0;
}

/* Consumer-side range check for staged NMR atom selections: route inline lists are capped at
 * GJF_MAXATM (the molecule is not read yet at route time), while section lines are already
 * range-checked against natm above. Valid lists pass through untouched. */
int gjf_nmr_check(const gjf_job *in, char *err, size_t cap) {
    for (int q = 0; q < in->nmr_nsel; q++)
        if (in->nmr_sel_idx[q] < 0 || in->nmr_sel_idx[q] >= in->natm)
            return snprintf(err, cap, "NMR Atoms needs indices 1..%d", in->natm), -1;
    return 0;
}

static int read_charges(gjf_rd *rd, gjf_job *job) {
    char line[LINE_CAP], tok[MAXTOK][TOK_CAP];
    while (gjf_line(rd, line) && !gjf_blank(line)) {
        const int n = gjf_split(line, " \t,", tok);
        if (n != 4)
            return gjf_fail(rd, "Charge expects x y z q per line");
        if (job->nchg >= GJF_MAXCHG)
            return gjf_fail(rd, "too many external point charges");
        double x = 0, y = 0, z = 0, q = 0;
        if (!gjf_num(tok[0], &x) || !gjf_num(tok[1], &y) || !gjf_num(tok[2], &z) || !gjf_num(tok[3], &q))
            return gjf_fail(rd, "malformed point charge");
        const int k = job->nchg++;
        job->chg_xyz[3 * k + 0] = x * BOHR_ANG;
        job->chg_xyz[3 * k + 1] = y * BOHR_ANG;
        job->chg_xyz[3 * k + 2] = z * BOHR_ANG;
        job->chg_q[k] = q;
    }
    return 0;
}

/* extra SCRF cavity spheres after the molecule: x y z radius lines in angstrom, blank-terminated */
static int read_extra_sph(gjf_rd *rd, gjf_job *job) {
    char line[LINE_CAP], tok[MAXTOK][TOK_CAP];
    while (gjf_line(rd, line) && !gjf_blank(line)) {
        const int n = gjf_split(line, " \t,", tok);
        if (n != 4)
            return gjf_fail(rd, "ExtraSph expects x y z radius per line");
        if (job->solv_nextra >= GJF_MAXCHG)
            return gjf_fail(rd, "too many extra cavity spheres");
        double x = 0.0, y = 0.0, z = 0.0, rr = 0.0;
        if (!gjf_num(tok[0], &x) || !gjf_num(tok[1], &y) || !gjf_num(tok[2], &z) || !gjf_num(tok[3], &rr))
            return gjf_fail(rd, "malformed extra cavity sphere");
        if (!(rr > 0.0))
            return gjf_fail(rd, "ExtraSph radius needs a positive number");
        const int k = job->solv_nextra++;
        job->solv_extra_xyz[3 * k] = x;
        job->solv_extra_xyz[3 * k + 1] = y;
        job->solv_extra_xyz[3 * k + 2] = z;
        job->solv_extra_rad[k] = rr;
    }
    if (!job->solv_nextra)
        return gjf_fail(rd, "SCRF ExtraSph needs x y z radius lines");
    return 0;
}

static int read_vel(gjf_rd *rd, gjf_job *job) {
    char line[LINE_CAP], tok[MAXTOK][TOK_CAP];
    for (int a = 0; a < job->natm; a++) {
        if (!gjf_line(rd, line) || gjf_split(line, " \t,", tok) != 3)
            return gjf_fail(rd, "ReadVelocity expects vx vy vz for every atom");
        for (int c = 0; c < 3; c++)
            if (!gjf_num(tok[c], &job->md_vel[3 * a + c]))
                return gjf_fail(rd, "bad velocity");
    }
    return 0;
}

static int read_gen(gjf_rd *rd, gjf_job *job) {
    char line[LINE_CAP];
    while (job->connectivity && job->geom == GJF_GEOM_INPUT && gjf_line(rd, line) && !gjf_blank(line)) {
    }
    job->gen = rd->p;
    int ended = 0;
    while (gjf_line(rd, line) && !gjf_blank(line))
        ended = !strncmp(gjf_trim(line), "****", 4);
    if (!ended)
        return gjf_fail(rd, "Gen needs a basis set section ending in **** after the molecule");
    if (!job->pseudo)
        return 0;
    job->ecp = rd->p;
    int lines = 0;
    while (gjf_line(rd, line) && !gjf_blank(line))
        lines++;
    if (!lines)
        return gjf_fail(rd, "GenECP needs the potentials after the general basis section");
    return 0;
}

/* structural primaries; shared by the section reader and the expression compiler */
static int mex_primkind(const char *name, int *kind, int *nat) {
    if (!strcasecmp(name, "r") || !strcasecmp(name, "b") || !strcasecmp(name, "bond") || !strcasecmp(name, "stretch"))
        *kind = 'B', *nat = 2;
    else if (!strcasecmp(name, "a") || !strcasecmp(name, "angle") || !strcasecmp(name, "bend"))
        *kind = 'A', *nat = 3;
    else if (!strcasecmp(name, "l") || !strcasecmp(name, "linear") || !strcasecmp(name, "lin"))
        *kind = 'L', *nat = 3;
    else if (!strcasecmp(name, "d") || !strcasecmp(name, "dihedral") || !strcasecmp(name, "torsion"))
        *kind = 'D', *nat = 4;
    else
        return -1;
    return 0;
}

/* RPN expression compiler for generalized coordinates: numbers, R/A/D/L primaries, earlier labels,
 * + - * / ^, unary minus, parentheses and sqrt/sin/cos/exp/log/abs. Labels resolve to earlier
 * coordinates only,
 * so the runtime reference graph stays acyclic. */
typedef struct {
    const char *p;
    gjf_rd *rd;
    const gjf_job *job;
    char (*lab)[64];
    int nlab;
    gdft_mexop *x;
    int nx;
} mex_rd;

static int mex_expr(mex_rd *e);
static int mex_term(mex_rd *e);
static int mex_un(mex_rd *e);
static int mex_pow2(mex_rd *e);
static int mex_atom(mex_rd *e);

static int mex_emit(mex_rd *e, gdft_mexop o) {
    if (e->nx >= GDFT_MEXPR_OPS)
        return gjf_fail(e->rd, "GIC expression is too long");
    e->x[e->nx++] = o;
    return 0;
}

static void mex_sp(mex_rd *e) {
    while (*e->p == ' ' || *e->p == '\t')
        e->p++;
}

static int mex_num(mex_rd *e) {
    char *end = NULL;
    const double v = strtod(e->p, &end);
    if (end == e->p)
        return gjf_fail(e->rd, "bad GIC expression near: %s", e->p);
    e->p = end;
    return mex_emit(e, (gdft_mexop) { .op = MEX_CONST, .v = v });
}

static int mex_atom(mex_rd *e) {
    mex_sp(e);
    if (*e->p == '(') {
        e->p++;
        if (mex_expr(e))
            return -1;
        mex_sp(e);
        if (*e->p != ')')
            return gjf_fail(e->rd, "bad GIC expression: missing )");
        e->p++;
        return 0;
    }
    if (isdigit((unsigned char)*e->p) || *e->p == '.')
        return mex_num(e);
    if (!isalpha((unsigned char)*e->p) && *e->p != '_')
        return gjf_fail(e->rd, "bad GIC expression near: %s", e->p);
    const char *s = e->p;
    while (isalnum((unsigned char)*e->p) || *e->p == '_')
        e->p++;
    const size_t n = (size_t)(e->p - s);
    char id[32];
    if (n >= sizeof(id))
        return gjf_fail(e->rd, "bad GIC name");
    memcpy(id, s, n);
    id[n] = 0;
    const char *q = e->p;
    while (*q == ' ' || *q == '\t')
        q++;
    if (*q == '(') {
        e->p = q + 1;
        int kind = 0, nat = 0;
        if (!mex_primkind(id, &kind, &nat)) {
            int at[4] = { 0, 0, 0, 0 };
            for (int i = 0; i < nat; i++) {
                mex_sp(e);
                if (*e->p == '*')
                    return gjf_fail(e->rd, "GIC wildcards are not supported");
                char *end = NULL;
                const long v = strtol(e->p, &end, 10);
                if (end == e->p)
                    return gjf_fail(e->rd, "GIC atom index is not an integer");
                e->p = end;
                if (v < 1 || v > e->job->natm)
                    return gjf_fail(e->rd, "GIC atom index out of range");
                at[i] = (int)v - 1;
                mex_sp(e);
                if (i + 1 < nat) {
                    if (*e->p != ',')
                        return gjf_fail(e->rd, "GIC coordinate needs %d atoms", nat);
                    e->p++;
                }
            }
            mex_sp(e);
            if (*e->p != ')')
                return gjf_fail(e->rd, "GIC coordinate needs %d atoms", nat);
            e->p++;
            gdft_mexop o = { .op = MEX_PRIM, .kind = kind };
            memcpy(o.atm, at, sizeof(at));
            return mex_emit(e, o);
        }
        int op = 0;
        if (!strcasecmp(id, "sqrt"))
            op = MEX_SQRT;
        else if (!strcasecmp(id, "sin"))
            op = MEX_SIN;
        else if (!strcasecmp(id, "cos"))
            op = MEX_COS;
        else if (!strcasecmp(id, "exp"))
            op = MEX_EXP;
        else if (!strcasecmp(id, "log"))
            op = MEX_LOG;
        else if (!strcasecmp(id, "abs"))
            op = MEX_ABS;
        else
            return gjf_fail(e->rd, "unsupported GIC function or coordinate: %s", id);
        if (mex_expr(e))
            return -1;
        mex_sp(e);
        if (*e->p != ')')
            return gjf_fail(e->rd, "bad GIC expression: missing )");
        e->p++;
        return mex_emit(e, (gdft_mexop) { .op = op });
    }
    for (int i = 0; i < e->nlab; i++)
        if (!strcasecmp(e->lab[i], id))
            return mex_emit(e, (gdft_mexop) { .op = MEX_REF, .atm = { i, 0, 0, 0 } });
    return gjf_fail(e->rd, "unknown GIC label: %s", id);
}

static int mex_pow2(mex_rd *e) {
    if (mex_atom(e))
        return -1;
    mex_sp(e);
    if (*e->p == '^') {
        e->p++;
        if (mex_un(e))
            return -1;
        return mex_emit(e, (gdft_mexop) { .op = MEX_POW });
    }
    return 0;
}

static int mex_un(mex_rd *e) {
    mex_sp(e);
    if (*e->p == '-') {
        e->p++;
        if (mex_un(e))
            return -1;
        return mex_emit(e, (gdft_mexop) { .op = MEX_NEG });
    }
    if (*e->p == '+') {
        e->p++;
        return mex_un(e);
    }
    return mex_pow2(e);
}

static int mex_term(mex_rd *e) {
    if (mex_un(e))
        return -1;
    for (;;) {
        mex_sp(e);
        if (*e->p == '*') {
            e->p++;
            if (mex_un(e))
                return -1;
            if (mex_emit(e, (gdft_mexop) { .op = MEX_MUL }))
                return -1;
        } else if (*e->p == '/') {
            e->p++;
            if (mex_un(e))
                return -1;
            if (mex_emit(e, (gdft_mexop) { .op = MEX_DIV }))
                return -1;
        } else
            return 0;
    }
}

static int mex_expr(mex_rd *e) {
    if (mex_term(e))
        return -1;
    for (;;) {
        mex_sp(e);
        if (*e->p == '+') {
            e->p++;
            if (mex_term(e))
                return -1;
            if (mex_emit(e, (gdft_mexop) { .op = MEX_ADD }))
                return -1;
        } else if (*e->p == '-') {
            e->p++;
            if (mex_term(e))
                return -1;
            if (mex_emit(e, (gdft_mexop) { .op = MEX_SUB }))
                return -1;
        } else
            return 0;
    }
}

static int mex_compile(gjf_rd *rd, const gjf_job *job, char lab[][64], int nlab, const char *s, gdft_mexop *x,
    int *nxp, const char **endp) {
    gdft_mexop tmp[GDFT_MEXPR_OPS];
    mex_rd e = { .p = s, .rd = rd, .job = job, .lab = lab, .nlab = nlab, .x = tmp, .nx = 0 };
    if (mex_expr(&e))
        return -1;
    mex_sp(&e);
    if (endp)
        *endp = e.p;
    else if (*e.p)
        return gjf_fail(rd, "bad GIC expression near: %s", e.p);
    if (e.nx < 1)
        return gjf_fail(rd, "empty GIC expression");
    memcpy(x, tmp, (size_t)e.nx * sizeof(*x));
    *nxp = e.nx;
    return 0;
}

static int gic_atom(gjf_rd *rd, const char *w, const gjf_job *job, int *idx) {
    if (!strcmp(w, "*"))
        return gjf_fail(rd, "GIC wildcards are not supported");
    if (!gjf_int(w, idx) || *idx < 1 || *idx > job->natm)
        return gjf_fail(rd, "GIC atom index out of range");
    return 0;
}

static int read_gic(gjf_rd *rd, gjf_job *job) {
    char line[LINE_CAP], tok[MAXTOK][TOK_CAP], words[MAXTOK][TOK_CAP];
    char labs[GJF_MAXMOD][64];
    int nlab = 0;
    memset(labs, 0, sizeof(labs));
    while (gjf_line(rd, line) && !gjf_blank(line)) {
        for (char *c = line; *c; c++) {
            if (*c == '!') {
                *c = 0;
                break;
            }
            if (*c == '[' || *c == '{')
                *c = '(';
            if (*c == ']' || *c == '}')
                *c = ')';
        }
        char *eq = strchr(line, '=');
        if (eq) { /* LABEL[(opts)] = expression */
            *eq = 0;
            char *lhs = gjf_trim(line), *rhs = gjf_trim(eq + 1);
            if (!*lhs)
                return gjf_fail(rd, "bad GIC entry: missing label");
            if (!*rhs)
                return gjf_fail(rd, "bad GIC entry: missing expression");
            char *lp = strchr(lhs, '(');
            int skip = 0;
            if (lp) {
                char *rp = strrchr(lp, ')');
                if (!rp || rp[1])
                    return gjf_fail(rd, "bad GIC label options");
                *rp = 0;
                *lp = 0;
                lhs = gjf_trim(lhs);
                const int nw = gjf_split(lp + 1, " \t,", words);
                if (nw < 0)
                    return gjf_fail(rd, "bad GIC label options");
                for (int i = 0; i < nw; i++) {
                    if (!strcasecmp(words[i], "freeze") || !strcasecmp(words[i], "frozen"))
                        continue;
                    else if (!strcasecmp(words[i], "unfreeze"))
                        skip = 1;
                    else
                        return gjf_fail(rd, "unsupported GIC option: %s", words[i]);
                }
            }
            if (!*lhs || strchr(lhs, ' ') || strchr(lhs, '\t') || strlen(lhs) >= sizeof(labs[0]))
                return gjf_fail(rd, "bad GIC label: %s", lhs);
            if (skip)
                continue;
            if (job->nmods >= GJF_MAXMOD)
                return gjf_fail(rd, "too many GIC coordinates");
            for (int i = 0; i < nlab; i++)
                if (!strcasecmp(labs[i], lhs))
                    return gjf_fail(rd, "duplicate GIC label: %s", lhs);
            gdft_mexop x[GDFT_MEXPR_OPS];
            int nx = 0;
            const char *end = NULL;
            if (mex_compile(rd, job, labs, nlab, rhs, x, &nx, &end))
                return -1;
            gjf_mod m = { .kind = 'X' };
            if (nx == 1 && x[0].op == MEX_PRIM) {
                m.kind = x[0].kind;
                memcpy(m.atm, x[0].atm, sizeof(m.atm));
            } else {
                memcpy(m.x, x, (size_t)nx * sizeof(*x));
                m.nx = nx;
            }
            const int nw = gjf_split(end, " \t,", words);
            if (nw < 0)
                return gjf_fail(rd, "bad GIC trailing options");
            for (int i = 0; i < nw; i++) {
                if (!strcasecmp(words[i], "freeze") || !strcasecmp(words[i], "frozen"))
                    continue;
                else if (!strcasecmp(words[i], "unfreeze"))
                    skip = 1;
                else if (!strcasecmp(words[i], "s") || !strcasecmp(words[i], "scan")) {
                    int ns = 0;
                    double st = 0.0;
                    if (i + 2 >= nw || !gjf_int(words[i + 1], &ns) || ns < 1 || !gjf_num(words[i + 2], &st))
                        return gjf_fail(rd, "GIC scan needs nsteps and stepsize");
                    m.nsteps = ns;
                    m.step = st;
                    if (m.kind == 'B')
                        m.step = st * BOHR_ANG;
                    else if (m.kind != 'X')
                        m.step = st * (3.14159265358979323846 / 180.0);
                    i += 2;
                } else if (!strcasecmp(words[i], "value") || !strncasecmp(words[i], "deriv", 5))
                    return gjf_fail(rd, "GIC Value/Derivative targets are not supported");
                else
                    return gjf_fail(rd, "unsupported GIC option: %s", words[i]);
            }
            if (skip)
                continue;
            snprintf(labs[nlab], sizeof(labs[0]), "%s", lhs);
            nlab++;
            job->mods[job->nmods++] = m;
            continue;
        }
        char *t = gjf_trim(line);
        if (!*t)
            continue;
        const int nw0 = gjf_split(t, " \t,", words);
        if (nw0 < 0)
            return gjf_fail(rd, "bad GIC entry");
        if (nw0 >= 1 && !strchr(t, '(')) {
            /* a lone instruction, or a bare LABEL with trailing options */
            if (!strcasecmp(words[0], "unfreezeall")) {
                int kept = 0, map[GJF_MAXMOD];
                for (int m = 0; m < job->nmods; m++) {
                    map[m] = job->mods[m].nsteps > 0 ? kept : -1;
                    if (job->mods[m].nsteps > 0)
                        kept++;
                }
                for (int m = 0; m < job->nmods; m++) {
                    if (map[m] < 0)
                        continue;
                    if (job->mods[m].kind == 'X') {
                        for (int i = 0; i < job->mods[m].nx; i++)
                            if (job->mods[m].x[i].op == MEX_REF) {
                                const int r = map[job->mods[m].x[i].atm[0]];
                                if (r < 0)
                                    return gjf_fail(rd, "UnFreezeAll drops a coordinate a scan expression needs");
                                job->mods[m].x[i].atm[0] = r;
                            }
                    }
                    if (map[m] != m) {
                        job->mods[map[m]] = job->mods[m];
                        snprintf(labs[map[m]], sizeof(labs[0]), "%s", labs[m]);
                    }
                }
                job->nmods = kept;
                nlab = kept;
                continue;
            }
            if (!strcasecmp(words[0], "freezeall") || !strcasecmp(words[0], "removeall") || !strcasecmp(words[0], "value") || !strcasecmp(words[0], "derivative") || !strcasecmp(words[0], "atoms") || !strcasecmp(words[0], "rotors") || !strcasecmp(words[0], "rotor") || !strcasecmp(words[0], "fragments"))
                return gjf_fail(rd, "unsupported GIC entry: %s", words[0]);
            int li = -1;
            for (int i = 0; i < nlab; i++)
                if (!strcasecmp(labs[i], words[0]))
                    li = i;
            if (li < 0)
                return gjf_fail(rd, "unsupported GIC entry: %s", t);
            if (nw0 == 1)
                continue;
            for (int i = 1; i < nw0; i++) {
                if (!strcasecmp(words[i], "freeze") || !strcasecmp(words[i], "frozen"))
                    continue;
                else if (!strcasecmp(words[i], "unfreeze")) {
                    for (int m = 0; m < job->nmods; m++) {
                        if (job->mods[m].kind != 'X')
                            continue;
                        for (int k = 0; k < job->mods[m].nx; k++)
                            if (job->mods[m].x[k].op == MEX_REF) {
                                if (job->mods[m].x[k].atm[0] == li)
                                    return gjf_fail(rd, "UnFreeze drops a coordinate an expression needs");
                                if (job->mods[m].x[k].atm[0] > li)
                                    job->mods[m].x[k].atm[0]--;
                            }
                    }
                    for (int m = li; m + 1 < job->nmods; m++) {
                        job->mods[m] = job->mods[m + 1];
                        snprintf(labs[m], sizeof(labs[0]), "%s", labs[m + 1]);
                    }
                    job->nmods--;
                    nlab--;
                    break;
                } else if (!strcasecmp(words[i], "s") || !strcasecmp(words[i], "scan")) {
                    int ns = 0;
                    double st = 0.0;
                    if (i + 2 >= nw0 || !gjf_int(words[i + 1], &ns) || ns < 1 || !gjf_num(words[i + 2], &st))
                        return gjf_fail(rd, "GIC scan needs nsteps and stepsize");
                    job->mods[li].nsteps = ns;
                    job->mods[li].step = st;
                    if (job->mods[li].kind == 'B')
                        job->mods[li].step = st * BOHR_ANG;
                    else if (job->mods[li].kind != 'X')
                        job->mods[li].step = st * (3.14159265358979323846 / 180.0);
                    i += 2;
                } else if (!strcasecmp(words[i], "value") || !strncasecmp(words[i], "deriv", 5))
                    return gjf_fail(rd, "GIC Value/Derivative targets are not supported");
                else
                    return gjf_fail(rd, "unsupported GIC option: %s", words[i]);
            }
            continue;
        }
        /* NAME(...) with a structural NAME keeps the old primitive path */
        char *lp = strchr(t, '(');
        char *np = t;
        while (*np == ' ' || *np == '\t')
            np++;
        char *ne = np;
        while (isalnum((unsigned char)*ne) || *ne == '_')
            ne++;
        char name[TOK_CAP];
        const size_t nn = (size_t)(ne - np);
        if (nn >= sizeof(name))
            return gjf_fail(rd, "bad GIC coordinate: %s", t);
        memcpy(name, np, nn);
        name[nn] = 0;
        int kind = 0, nat = 0;
        if (!mex_primkind(name, &kind, &nat) && ne == lp) {
            *lp = 0;
            char *rp = strrchr(lp + 1, ')');
            if (!rp)
                return gjf_fail(rd, "bad GIC coordinate: %s", t);
            *rp = 0;
            const int na = gjf_split(lp + 1, " \t,", tok);
            if (na != nat)
                return gjf_fail(rd, "GIC coordinate needs %d atoms: %s", nat, name);
            if (job->nmods >= GJF_MAXMOD)
                return gjf_fail(rd, "too many GIC coordinates");
            gjf_mod m = { .kind = kind };
            for (int i = 0; i < nat; i++) {
                int idx = 0;
                if (gic_atom(rd, tok[i], job, &idx))
                    return -1;
                m.atm[i] = idx - 1;
            }
            const int nw = gjf_split(rp + 1, " \t,", words);
            if (nw < 0)
                return gjf_fail(rd, "bad GIC trailing options");
            int skip = 0;
            for (int i = 0; i < nw; i++) {
                if (!strcasecmp(words[i], "freeze") || !strcasecmp(words[i], "frozen"))
                    continue;
                else if (!strcasecmp(words[i], "unfreeze"))
                    skip = 1;
                else if (!strcasecmp(words[i], "s") || !strcasecmp(words[i], "scan")) {
                    int ns = 0;
                    double st = 0.0;
                    if (i + 2 >= nw || !gjf_int(words[i + 1], &ns) || ns < 1 || !gjf_num(words[i + 2], &st))
                        return gjf_fail(rd, "GIC scan needs nsteps and stepsize");
                    m.nsteps = ns;
                    m.step = (kind == 'B') ? st * BOHR_ANG : st * (3.14159265358979323846 / 180.0);
                    i += 2;
                } else if (!strcasecmp(words[i], "value") || !strncasecmp(words[i], "deriv", 5))
                    return gjf_fail(rd, "GIC Value/Derivative targets are not supported");
                else
                    return gjf_fail(rd, "unsupported GIC option: %s", words[i]);
            }
            if (!skip) {
                memset(labs[nlab], 0, sizeof(labs[0]));
                nlab++;
                job->mods[job->nmods++] = m;
            }
            continue;
        }
        /* otherwise the whole line must be a bare expression */
        if (job->nmods >= GJF_MAXMOD)
            return gjf_fail(rd, "too many GIC coordinates");
        gdft_mexop bx[GDFT_MEXPR_OPS];
        int bnx = 0;
        if (mex_compile(rd, job, labs, nlab, t, bx, &bnx, NULL))
            return -1;
        gjf_mod bm = { .kind = 'X' };
        if (bnx == 1 && bx[0].op == MEX_PRIM) {
            bm.kind = bx[0].kind;
            memcpy(bm.atm, bx[0].atm, sizeof(bm.atm));
        } else {
            memcpy(bm.x, bx, (size_t)bnx * sizeof(*bx));
            bm.nx = bnx;
        }
        memset(labs[nlab], 0, sizeof(labs[0]));
        nlab++;
        job->mods[job->nmods++] = bm;
    }
    return 0;
}

static int read_step(gjf_rd *rd, gjf_job *job) {
    char line[LINE_CAP];
    int have = gjf_line(rd, line);
    while (have && (gjf_blank(line) || *gjf_trim(line) == '%')) {
        if (!gjf_blank(line) && gjf_link0(rd, job, line))
            return -1;
        have = gjf_line(rd, line);
    }
    if (!have || *gjf_trim(line) != '#')
        return gjf_fail(rd, "missing route section (a line starting with #)");
    size_t len = 0;
    while (have && !gjf_blank(line)) {
        const char *text = gjf_trim(line);
        if (len && *text == '#')
            text++; /* continuation lines may repeat the marker */
        const int put = snprintf(job->route + len, sizeof(job->route) - len, "%s%s", len ? " " : "", text);
        if (put < 0 || (size_t)put >= sizeof(job->route) - len)
            return gjf_fail(rd, "route section is too long");
        len += (size_t)put;
        have = gjf_line(rd, line);
    }
    if (gjf_route(rd, job))
        return -1;

    if (job->geom != GJF_GEOM_ALL && read_header(rd, job))
        return -1;
    if (job->geom == GJF_GEOM_INPUT && read_mol(rd, job))
        return -1;
    if (job->opt_ts >= 2 && read_extra_mol(rd, job, job->xyz2))
        return -1;
    if (job->opt_ts == 3 && read_extra_mol(rd, job, job->xyz3))
        return -1;
    if (job->opt_ts >= 2 && job->gic == 2)
        return gjf_fail(rd, "GIC sections with QST2/QST3 are not supported");
    if (job->gic == 2 && read_gic(rd, job))
        return -1;
    if (job->scan_mode > 0 && job->gic != 2 && read_modred(rd, job))
        return -1;
    if (job->charge_flag == 1 && read_charges(rd, job))
        return -1;
    if (job->md_readv && read_vel(rd, job))
        return -1;

    const int is_gen = !strcmp(job->basis, "gen");
    if (is_gen && read_gen(rd, job))
        return -1;
    if (job->freq_isotopes) {
        if (gjf_line(rd, line) && !gjf_blank(line)) {
            char itok[MAXTOK][TOK_CAP];
            const int nt = gjf_split(line, " \t,", itok);
            double tv = 0.0, pv = 0.0;
            if (nt >= 1 && gjf_num(itok[0], &tv) && tv > 0.0)
                job->temp = tv;
            if (nt >= 2 && gjf_num(itok[1], &pv) && pv > 0.0)
                job->press = pv;
            for (int a = 0; a < job->natm; a++) {
                if (!gjf_line(rd, line) || gjf_blank(line))
                    break;
                double mv = 0.0;
                if (gjf_num(gjf_trim(line), &mv) && mv > 0.0)
                    job->iso_mass[a] = mv;
            }
        }
    }
    if (job->guess_alter && read_alter(rd, job, !is_gen))
        return -1;
    if (job->scrf_extra && read_extra_sph(rd, job))
        return -1;
    if (job->scrf_read) {
        while (gjf_line(rd, line) && !gjf_blank(line)) {
            char *p = gjf_trim(line);
            char *eq = strchr(p, '=');
            if (!eq)
                continue;
            *eq = '\0';
            char *k = gjf_trim(p), *v = gjf_trim(eq + 1);
            double dv = 0.0;
            if (!gjf_num(v, &dv))
                continue;
            if (!strcasecmp(k, "eps") || !strcasecmp(k, "dielectric")) {
                if (dv < 1.0)
                    return gjf_fail(rd, "SCRF Read Eps must be >= 1.0");
                job->eps_ovr = dv;
            } else if (!strcasecmp(k, "epsinf")) {
                if (dv < 1.0)
                    return gjf_fail(rd, "SCRF Read EpsInf must be >= 1.0");
                job->eps_inf_ovr = dv;
            } else if (!strcasecmp(k, "hbondacidity")) {
                job->smd_a_ovr = dv, job->smd_ovr_mask |= 1;
            } else if (!strcasecmp(k, "hbondbasicity")) {
                job->smd_b_ovr = dv, job->smd_ovr_mask |= 2;
            } else if (!strcasecmp(k, "surfacetensionatinterface")) {
                job->smd_g_ovr = dv, job->smd_ovr_mask |= 4;
            } else if (!strcasecmp(k, "carbonaromaticity")) {
                job->smd_phi_ovr = dv, job->smd_ovr_mask |= 8;
            } else if (!strcasecmp(k, "electronegativehalogenicity")) {
                job->smd_psi_ovr = dv, job->smd_ovr_mask |= 16;
            }
        }
    }

    /* what remains, such as a connectivity table or a molecule the checkpoint replaces, is not used */
    while (gjf_line(rd, line)) {
    }
    return 1;
}

int gjf_next(const char **cur, gjf_job *job, char *err, size_t cap) {
    gjf_rd rd = { *cur, err, cap };
    char line[LINE_CAP];
    if (cap)
        err[0] = '\0';
    if (!strncmp(rd.p, "\xEF\xBB\xBF", 3))
        rd.p += 3; /* byte order mark from Windows editors */
    if (gjf_is_link(rd.p))
        rd.p += strcspn(rd.p, "\n");
    if (*rd.p == '\n')
        rd.p++;
    const char *at = rd.p;
    int empty = 1;
    while (gjf_line(&rd, line))
        empty &= gjf_blank(line);
    if (empty && !*rd.p)
        return *cur = rd.p, 0;
    rd.p = at;
    memset(job, 0, sizeof(*job));
    const int status = read_step(&rd, job);
    *cur = rd.p;
    return status;
}
