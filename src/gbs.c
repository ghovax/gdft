/* Reader of Gaussian general basis input. */
#include "../include/gdft/gdft_ckpt.h"
#include "../include/gdft/gdft_gbs.h"
#include "../include/gdft/gdft_pg.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

enum { LINE = 256, MAXTOK = GDFT_GBS_MAXCTR + 2, TOK = 32 };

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
        while (isspace((unsigned char)*s) && s < p) s++;
        if (*s == '!') continue;
        size_t n = 0;
        while (s + n < p && s[n] != '!' && s[n] != '\n' && s[n] != '\r' && n < LINE - 1) n++;
        while (n && isspace((unsigned char)s[n - 1])) n--;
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
        if (!len) break;
        snprintf(tok[n++], TOK, "%.*s", (int)len, p);
        p += len;
    }
    return n;
}

/* a number, with a Fortran D exponent or a plain one */
static int number(const char *s, double *out) {
    char buf[TOK], *end;
    snprintf(buf, sizeof(buf), "%s", s);
    for (char *c = buf; *c; c++)
        if (*c == 'D' || *c == 'd') *c = 'E';
    *out = strtod(buf, &end);
    return end != buf && !*end && isfinite(*out);
}

/* element symbol, or an atom number negated; 0 when it is neither */
static int center(const char *s) {
    if (*s == '-') s++; /* the mark of a center that may be absent */
    if (isdigit((unsigned char)*s)) {
        char *end;
        const long n = strtol(s, &end, 10);
        return !*end && n > 0 ? -(int)n : 0;
    }
    for (int z = 1; *gdft_pg_symbol(z); z++)
        if (!strcasecmp(s, gdft_pg_symbol(z))) return z;
    return 0;
}

/* angular momentum of a shell type, -2 for SP, -1 for none */
static int shell_type(const char *s) {
    static const char *const TYPES[] = {"S", "P", "D", "F", "G", "H", "I"};
    if (!strcasecmp(s, "SP") || !strcasecmp(s, "L")) return -2;
    for (int l = 0; l < 7; l++)
        if (!strcasecmp(s, TYPES[l])) return l;
    return -1;
}

/* the stored form of a contraction c of unit-normalized primitives; 0 or -1 for a vanishing norm */
static int normalize(int l, int n, const double *expn, double *c) {
    double norm = 0.0;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            norm += c[i] * c[j] * pow(2.0 * sqrt(expn[i] * expn[j]) / (expn[i] + expn[j]), l + 1.5);
    if (!(norm > 0.0)) return -1;
    for (int i = 0; i < n; i++) c[i] *= gdft_prim_norm(l, expn[i]) / sqrt(norm);
    return 0;
}

static int add_shell(gdft_gbs_block *blk, int l, int n, const double *expn, const double *coeffs) {
    gdft_sh *grown = realloc(blk->shs, (size_t)(blk->nshell + 1) * sizeof(*grown));
    if (!grown) return -1;
    blk->shs = grown;
    double *data = malloc(2 * (size_t)n * sizeof(double));
    if (!data) return -1;
    memcpy(data, expn, (size_t)n * sizeof(double));
    memcpy(data + n, coeffs, (size_t)n * sizeof(double));
    blk->shs[blk->nshell++] = (gdft_sh){l, n, 1, data, data + n};
    return normalize(l, n, data, data + n);
}

/* the primitives of one shell whose header is in tok */
static int read_shell(const char **cur, gdft_gbs_block *blk, char tok[][TOK], int ntok, char *err, size_t cap) {
    const int type = shell_type(tok[0]);
    double count = 0.0, scale = 1.0;
    char line[LINE] = "";
    if (type == -1 || ntok < 2 || !number(tok[1], &count) || count < 1 || count > GDFT_GBS_MAXPRIM ||
        count != floor(count) || (ntok > 2 && !number(tok[2], &scale)) || !(scale > 0.0))
        return fail(err, cap, "unsupported shell", tok[0]);
    double expn[GDFT_GBS_MAXPRIM], c[2][GDFT_GBS_MAXPRIM];
    const int n = (int)count, ncol = type == -2 ? 2 : 1;
    for (int k = 0; k < n; k++) {
        if (!read_line(cur, line) || split(line, tok) != ncol + 1 || !number(tok[0], &expn[k]) || !(expn[k] > 0.0))
            return fail(err, cap, "malformed primitive", line);
        expn[k] *= scale * scale;
        for (int s = 0; s < ncol; s++)
            if (!number(tok[s + 1], &c[s][k])) return fail(err, cap, "malformed primitive", line);
    }
    for (int s = 0; s < ncol; s++)
        if (add_shell(blk, type == -2 ? s : type, n, expn, c[s])) return fail(err, cap, "unusable shell", line);
    return 0;
}

int gdft_gbs_next(const char **cur, gdft_gbs_block *blk, char *err, size_t cap) {
    char line[LINE], tok[MAXTOK][TOK];
    memset(blk, 0, sizeof(*blk));
    int have = read_line(cur, line);
    while (have && !strcmp(line, "****")) have = read_line(cur, line);
    if (!have || !*line) return 0;
    const int ncen = split(line, tok);
    if (ncen < 2 || ncen > GDFT_GBS_MAXCTR + 1 || strcmp(tok[ncen - 1], "0"))
        return fail(err, cap, "expected centers ending in 0", line);
    for (int i = 0; i < ncen - 1; i++)
        if (!(blk->ctr[blk->nctr++] = center(tok[i]))) return fail(err, cap, "unknown center", line);
    while (read_line(cur, line) && strcmp(line, "****")) {
        const int ntok = split(line, tok);
        if (!ntok) return gdft_gbs_free(blk), fail(err, cap, "block without ****", line);
        if (!blk->nshell && !blk->set[0] && (ntok == 1 || shell_type(tok[0]) == -1)) {
            snprintf(blk->set, sizeof(blk->set), "%s", line);
        } else if (blk->set[0] || read_shell(cur, blk, tok, ntok, err, cap)) {
            if (blk->set[0]) fail(err, cap, "a basis set name takes no shells", line);
            return gdft_gbs_free(blk), -1;
        }
    }
    if (!blk->nshell && !blk->set[0]) return fail(err, cap, "empty block", line);
    return 1;
}

void gdft_gbs_free(gdft_gbs_block *blk) {
    for (int s = 0; s < blk->nshell; s++) free((void *)blk->shs[s].expn);
    free(blk->shs);
    blk->shs = NULL, blk->nshell = 0;
}
