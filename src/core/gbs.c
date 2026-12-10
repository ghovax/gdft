/* Reader of Gaussian general basis input. */
#include "../../include/gdft/gdft_ckpt.h"
#include "../../include/gdft/gdft_gbs.h"
#include "../../include/gdft/gdft_pg.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

enum { LINE = 256,
    MAXTOK = GDFT_GBS_MAXCTR + 2,
    TOK = 32 };

static int fail(char *err, size_t cap, const char *what, const char *line) {
    snprintf(err, cap, "%s in the basis set input: %.80s", what, line);
    return -1;
}

/* next line without its comment and surrounding blanks; 0 at the end of the text */
static int read_line(const char **cur, char *line) {
    const char *p = *cur;
    while (*p) {
        const size_t len = strcspn(p, "\n");
        const char *s = p;
        p += len + (p[len] == '\n');
        while (isspace((unsigned char)*s) && s < p)
            s++;
        if (*s == '!')
            continue;
        size_t n = 0;
        while (s + n < p && s[n] != '!' && s[n] != '\n' && s[n] != '\r' && n < LINE - 1)
            n++;
        while (n && isspace((unsigned char)s[n - 1]))
            n--;
        memcpy(line, s, n), line[n] = '\0';
        *cur = p;
        return 1;
    }
    *cur = p;
    return 0;
}

static int split(const char *line, char tok[][TOK]) {
    int n = 0;
    for (const char *p = line; *p && n < MAXTOK;) {
        p += strspn(p, " \t,");
        const size_t len = strcspn(p, " \t,");
        if (!len)
            break;
        snprintf(tok[n++], TOK, "%.*s", (int)len, p);
        p += len;
    }
    return n;
}

/* a number, with a Fortran D exponent or a plain one */
static int number(const char *s, double *out) {
    char buf[TOK], *end;
    if (strlen(s) >= sizeof(buf))
        return 0;
    memcpy(buf, s, strlen(s) + 1);
    for (char *c = buf; *c; c++)
        if (*c == 'D' || *c == 'd')
            *c = 'E';
    *out = strtod(buf, &end);
    return end != buf && !*end && isfinite(*out);
}

/* element symbol, or an atom number negated; 0 when it is neither */
static int center(const char *s) {
    if (*s == '-')
        s++; /* the mark of a center that may be absent */
    if (isdigit((unsigned char)*s)) {
        char *end;
        const long n = strtol(s, &end, 10);
        return !*end && n > 0 ? -(int)n : 0;
    }
    for (int z = 1; *gdft_pg_symbol(z); z++)
        if (!strcasecmp(s, gdft_pg_symbol(z)))
            return z;
    return 0;
}

/* angular momentum of a shell type, -2 for SP, -1 for none */
static int shell_type(const char *s) {
    static const char *const TYPES[] = { "S", "P", "D", "F", "G", "H", "I" };
    if (!strcasecmp(s, "SP") || !strcasecmp(s, "L"))
        return -2;
    for (int l = 0; l < 7; l++)
        if (!strcasecmp(s, TYPES[l]))
            return l;
    return -1;
}

/* the stored form of a contraction c of unit-normalized primitives; 0 or -1 for a vanishing norm */
static int normalize(int l, int n, const double *expn, double *c) {
    double norm = 0.0;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            norm += c[i] * c[j] * pow(2.0 * sqrt(expn[i] * expn[j]) / (expn[i] + expn[j]), l + 1.5);
    if (!(norm > 0.0))
        return -1;
    for (int i = 0; i < n; i++)
        c[i] *= gdft_prim_norm(l, expn[i]) / sqrt(norm);
    return 0;
}

/* Stable insertion sort of shells by angular momentum l, preserving contraction order within each l. */
static void sort_shells(gdft_sh *shs, int n) {
    for (int i = 1; i < n; i++) {
        const gdft_sh key = shs[i];
        int j = i - 1;
        while (j >= 0 && shs[j].l > key.l) {
            shs[j + 1] = shs[j];
            j--;
        }
        shs[j + 1] = key;
    }
}

static int add_shell(gdft_gbs_block *blk, int l, int n, const double *expn, const double *coeffs) {
    gdft_sh *grown = realloc(blk->shs, (size_t)(blk->nshell + 1) * sizeof(*grown));
    if (!grown)
        return -1;
    blk->shs = grown;
    double *data = malloc(2 * (size_t)n * sizeof(double));
    if (!data)
        return -1;
    memcpy(data, expn, (size_t)n * sizeof(double));
    memcpy(data + n, coeffs, (size_t)n * sizeof(double));
    blk->shs[blk->nshell++] = (gdft_sh) { l, n, 1, data, data + n };
    return normalize(l, n, data, data + n);
}

/* the primitives of one shell whose header is in tok */
static int read_shell(const char **cur, gdft_gbs_block *blk, char tok[][TOK], int ntok, char *err, size_t cap) {
    const int type = shell_type(tok[0]);
    double count = 0.0, scale = 1.0;
    char line[LINE] = "";
    if (type == -1 || ntok < 2 || !number(tok[1], &count) || count < 1 || count > GDFT_GBS_MAXPRIM || count != floor(count) || (ntok > 2 && !number(tok[2], &scale)) || !(scale > 0.0))
        return fail(err, cap, "unsupported shell", tok[0]);
    double expn[GDFT_GBS_MAXPRIM], c[2][GDFT_GBS_MAXPRIM];
    const int n = (int)count, ncol = type == -2 ? 2 : 1;
    for (int k = 0; k < n; k++) {
        if (!read_line(cur, line) || split(line, tok) != ncol + 1 || !number(tok[0], &expn[k]) || !(expn[k] > 0.0))
            return fail(err, cap, "malformed primitive", line);
        expn[k] *= scale * scale;
        for (int s = 0; s < ncol; s++)
            if (!number(tok[s + 1], &c[s][k]))
                return fail(err, cap, "malformed primitive", line);
    }
    for (int s = 0; s < ncol; s++)
        if (add_shell(blk, type == -2 ? s : type, n, expn, c[s]))
            return fail(err, cap, "unusable shell", line);
    return 0;
}

/* the center line of a block, symbols or atom numbers closed by 0 */
static int read_centers(const char *line, char tok[][TOK], int *nctr, int *ctr, char *err, size_t cap) {
    const int ncen = split(line, tok);
    if (ncen < 2 || ncen > GDFT_GBS_MAXCTR + 1 || strcmp(tok[ncen - 1], "0"))
        return fail(err, cap, "expected centers ending in 0", line);
    for (int i = 0; i < ncen - 1; i++)
        if (!(ctr[(*nctr)++] = center(tok[i])))
            return fail(err, cap, "unknown center", line);
    return 0;
}

int gdft_gbs_next(const char **cur, gdft_gbs_block *blk, char *err, size_t cap) {
    char line[LINE], tok[MAXTOK][TOK];
    memset(blk, 0, sizeof(*blk));
    int have = read_line(cur, line);
    while (have && !strcmp(line, "****"))
        have = read_line(cur, line);
    if (!have || !*line)
        return 0;
    if (read_centers(line, tok, &blk->nctr, blk->ctr, err, cap))
        return -1;
    while (read_line(cur, line) && strcmp(line, "****")) {
        const int ntok = split(line, tok);
        if (!ntok)
            return gdft_gbs_free(blk), fail(err, cap, "block without ****", line);
        if (!blk->nshell && !blk->set[0] && (ntok == 1 || shell_type(tok[0]) == -1)) {
            snprintf(blk->set, sizeof(blk->set), "%.*s", (int)sizeof(blk->set) - 1, line);
        } else if (blk->set[0] || read_shell(cur, blk, tok, ntok, err, cap)) {
            if (blk->set[0])
                fail(err, cap, "a basis set name takes no shells", line);
            return gdft_gbs_free(blk), -1;
        }
    }
    if (!blk->nshell && !blk->set[0])
        return fail(err, cap, "empty block", line);
    sort_shells(blk->shs, blk->nshell);
    return 1;
}

void gdft_gbs_free(gdft_gbs_block *blk) {
    for (int s = 0; s < blk->nshell; s++)
        free((void *)blk->shs[s].expn);
    free(blk->shs);
    blk->shs = NULL, blk->nshell = 0;
}

/* a line holding one integer of at least least */
static int read_count(const char **cur, char tok[][TOK], char *line, int least, int *out) {
    double val;
    if (!read_line(cur, line) || split(line, tok) != 1 || !number(tok[0], &val) || val < least || val != floor(val) || val > GDFT_GBS_MAXTERM)
        return -1;
    *out = (int)val;
    return 0;
}

/* the potential of one channel: a title line, the number of terms and lines of power, exponent and coefficient */
static int read_channel(const char **cur, int ang, gdft_ecp *ecp, char *err, size_t cap) {
    char line[LINE] = "", tok[MAXTOK][TOK];
    int count = 0;
    if (!read_line(cur, line) || read_count(cur, tok, line, 1, &count) || ecp->nterm + count > GDFT_GBS_MAXTERM)
        return fail(err, cap, "malformed potential", line);
    int64_t *l = (int64_t *)ecp->ang, *power = (int64_t *)ecp->power;
    double *expn = (double *)ecp->expn, *coeff = (double *)ecp->coeff;
    for (int k = 0; k < count; k++) {
        double val[3];
        if (!read_line(cur, line) || split(line, tok) != 3 || !number(tok[0], &val[0]) || !number(tok[1], &val[1]) || !number(tok[2], &val[2]) || val[0] < 0 || val[0] > 6 || val[0] != floor(val[0]) || !(val[1] > 0.0))
            return fail(err, cap, "malformed potential term", line);
        const int t = ecp->nterm++;
        l[t] = ang, power[t] = (int64_t)val[0], expn[t] = (double)val[1], coeff[t] = (double)val[2];
    }
    return 0;
}

int gdft_gbs_enext(const char **cur, gdft_gbs_eblock *blk, char *err, size_t cap) {
    char line[LINE], tok[MAXTOK][TOK];
    memset(blk, 0, sizeof(*blk));
    if (!read_line(cur, line) || !*line)
        return 0;
    if (read_centers(line, tok, &blk->nctr, blk->ctr, err, cap))
        return -1;
    double lmax = 0.0, ncore = 0.0;
    if (!read_line(cur, line) || split(line, tok) != 3 || !number(tok[1], &lmax) || !number(tok[2], &ncore) || lmax < 0 || lmax > GDFT_GBS_MAXECPL || lmax != floor(lmax) || ncore < 0 || ncore != floor(ncore))
        return fail(err, cap, "expected a potential name, its largest angular momentum and core electrons", line);
    gdft_ecp *ecp = &blk->ecp;
    ecp->lmax = (int)lmax, ecp->ncore = (int)ncore;
    ecp->ang = malloc(GDFT_GBS_MAXTERM * sizeof(*ecp->ang));
    ecp->power = malloc(GDFT_GBS_MAXTERM * sizeof(*ecp->power));
    ecp->expn = malloc(GDFT_GBS_MAXTERM * sizeof(*ecp->expn));
    ecp->coeff = malloc(GDFT_GBS_MAXTERM * sizeof(*ecp->coeff));
    int bad = !ecp->ang || !ecp->power || !ecp->expn || !ecp->coeff;
    /* the local potential comes first, then the projected ones from s up */
    for (int k = 0; !bad && k <= ecp->lmax; k++)
        bad = read_channel(cur, k ? k - 1 : ecp->lmax, ecp, err, cap);
    if (bad)
        return gdft_gbs_efree(blk), -1;
    return 1;
}

void gdft_gbs_efree(gdft_gbs_eblock *blk) {
    free((void *)blk->ecp.ang), free((void *)blk->ecp.power);
    free((void *)blk->ecp.expn), free((void *)blk->ecp.coeff);
    memset(&blk->ecp, 0, sizeof(blk->ecp));
}

/* Stoychev-Auer-Neese (JCTC 13, 554, 2017) even-tempered AutoAux generator for arbitrary orbital bases. */
int gdft_autoaux_build(const gdft_elem *orb, gdft_elem *aux) {
    static const double beta_l[6] = { 1.8, 1.8, 2.0, 2.2, 2.3, 2.3 };
    if (!orb || !aux || orb->nshell <= 0)
        return -1;
    memset(aux, 0, sizeof(*aux));
    aux->z = orb->z;
    double lmin[8], lmax[8];
    int lhas[8] = { 0 };
    int orb_lmax = 0;
    for (int l = 0; l < 8; l++) {
        lmin[l] = 1e30;
        lmax[l] = 0.0;
    }
    for (int s = 0; s < orb->nshell; s++) {
        const gdft_sh *sh = &orb->shs[s];
        const int l = sh->l;
        if (l < 0 || l >= 8)
            continue;
        if (l > orb_lmax)
            orb_lmax = l;
        for (int p = 0; p < sh->nprim; p++) {
            const double a = sh->expn[p];
            if (a <= 0.0)
                continue;
            lhas[l] = 1;
            if (a < lmin[l])
                lmin[l] = a;
            if (a > lmax[l])
                lmax[l] = a;
        }
    }
    int aux_lmax = 2 * orb_lmax;
    if (aux_lmax > 5)
        aux_lmax = 5;
    if (aux_lmax < 1)
        aux_lmax = 1;
    int cap = 0;
    double amin[6], amax[6];
    int ngen[6] = { 0 };
    for (int la = 0; la <= aux_lmax; la++) {
        double emin = 1e30, emax = 0.0;
        for (int l1 = 0; l1 <= orb_lmax; l1++) {
            if (!lhas[l1])
                continue;
            for (int l2 = l1; l2 <= orb_lmax; l2++) {
                if (!lhas[l2])
                    continue;
                if (la < l2 - l1 || la > l1 + l2)
                    continue;
                const double lo = lmin[l1] + lmin[l2];
                const double hi = lmax[l1] + lmax[l2];
                if (lo < emin)
                    emin = lo;
                if (hi > emax)
                    emax = hi;
            }
        }
        if (emin >= 1e29 || emax <= 0.0)
            continue;
        /* cap very tight core exponents for higher angular momenta (Stoychev et al. 2017) */
        const double max_cap = (la == 0) ? emax * 1.5 : (la == 1 ? emax : emax * 0.5);
        const double hi = emax < max_cap ? emax : max_cap;
        const double lo = emin * 0.85;
        const double beta = beta_l[la];
        int n = 1;
        if (hi > lo)
            n = (int)ceil(log(hi / lo) / log(beta)) + 1;
        if (n < 1)
            n = 1;
        if (n > 32)
            n = 32;
        amin[la] = lo;
        amax[la] = hi;
        ngen[la] = n;
        cap += n;
    }
    if (cap <= 0)
        return -1;
    gdft_sh *shs = calloc((size_t)cap, sizeof(*shs));
    double *buf = malloc((size_t)(2 * cap) * sizeof(double));
    if (!shs || !buf) {
        free(shs), free(buf);
        return -1;
    }
    int idx = 0;
    for (int la = 0; la <= aux_lmax; la++) {
        const int n = ngen[la];
        if (n <= 0)
            continue;
        const double beta = (n > 1 && amax[la] > amin[la]) ? pow(amax[la] / amin[la], 1.0 / (double)(n - 1)) : 1.0;
        double e = amin[la];
        for (int k = 0; k < n; k++) {
            double *ep = buf + 2 * idx;
            double *cp = ep + 1;
            *ep = e;
            *cp = gdft_prim_norm(la, e);
            shs[idx++] = (gdft_sh) { la, 1, 1, ep, cp };
            e *= beta;
        }
    }
    aux->nshell = idx;
    aux->shs = shs;
    return 0;
}

void gdft_autoaux_free(gdft_elem *aux) {
    if (!aux)
        return;
    if (aux->shs && aux->nshell > 0)
        free((void *)aux->shs[0].expn);
    free((void *)aux->shs);
    memset(aux, 0, sizeof(*aux));
}
