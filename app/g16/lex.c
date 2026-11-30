/* Lines, tokens, numbers and messages of the input reader. */
#include "parse.h"
#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

int gjf_fail(gjf_rd *rd, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(rd->err, rd->cap, fmt, ap);
    va_end(ap);
    return -1;
}

int gjf_is_link(const char *s) {
    while (*s == ' ' || *s == '\t')
        s++;
    return strncasecmp(s, "--link1--", 9) == 0;
}

/* Next line without its end-of-line; 0 at the end of the step (end of text or a --Link1-- separator). */
int gjf_raw(gjf_rd *rd, char *line) {
    if (!*rd->p || gjf_is_link(rd->p))
        return 0;
    const size_t len = strcspn(rd->p, "\n");
    const size_t kept = len < LINE_CAP - 1 ? len : LINE_CAP - 1;
    memcpy(line, rd->p, kept);
    line[kept] = '\0';
    if (kept && line[kept - 1] == '\r')
        line[kept - 1] = '\0';
    rd->p += len + (rd->p[len] == '\n');
    return 1;
}

int gjf_blank(const char *s) {
    while (isspace((unsigned char)*s))
        s++;
    return !*s;
}

/* Next line with "!" comments removed; lines that held only a comment are skipped. */
int gjf_line(gjf_rd *rd, char *line) {
    while (gjf_raw(rd, line)) {
        char *bang = strchr(line, '!');
        if (!bang)
            return 1;
        *bang = '\0';
        if (!gjf_blank(line))
            return 1;
    }
    return 0;
}

char *gjf_trim(char *s) {
    while (isspace((unsigned char)*s))
        s++;
    size_t len = strlen(s);
    while (len && isspace((unsigned char)s[len - 1]))
        s[--len] = '\0';
    return s;
}

/* Splits at any of seps outside parentheses; returns the token count, -1 on overflow or unbalanced parentheses. */
/* rows of cols bytes; the fixed gjf_split is rows of TOK_CAP */
int gjf_split_cap(const char *s, const char *seps, char *tok, size_t cols, int maxrows) {
    int n = 0, depth = 0, len = 0;
    for (;; s++) {
        const int end = !*s || (depth == 0 && strchr(seps, *s));
        if (!end) {
            depth += *s == '(';
            depth -= *s == ')';
            if (len >= (int)cols - 1 || depth < 0)
                return -1;
            tok[(size_t)n * cols + (size_t)len++] = *s;
            continue;
        }
        if (len) {
            tok[(size_t)n * cols + (size_t)len] = '\0';
            len = 0;
            if (++n == maxrows)
                return -1;
        }
        if (!*s)
            return depth ? -1 : n;
    }
}

int gjf_split(const char *s, const char *seps, char tok[][TOK_CAP]) {
    return gjf_split_cap(s, seps, (char *)tok, TOK_CAP, MAXTOK);
}

int gjf_num(const char *s, double *out) {
    char buf[TOK_CAP];
    snprintf(buf, sizeof(buf), "%s", s);
    for (char *c = buf; *c; c++)
        if (*c == 'D' || *c == 'd')
            *c = 'E';
    char *end;
    *out = strtod(buf, &end);
    return end != buf && !*end && isfinite(*out);
}

int gjf_int(const char *s, int *out) {
    char *end;
    const long v = strtol(s, &end, 10);
    if (end == s || *end || labs(v) > 1000000)
        return 0;
    *out = (int)v;
    return 1;
}

int gjf_listed(const char *word, const char *const *list) {
    for (; *list; list++)
        if (!strcasecmp(word, *list))
            return 1;
    return 0;
}

/* the part of "key=value" before "=" */
const char *gjf_key(const char *opt, char *buf, size_t cap) {
    snprintf(buf, cap, "%.*s", (int)strcspn(opt, "="), opt);
    return buf;
}
