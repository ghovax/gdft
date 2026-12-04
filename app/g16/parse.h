/* Lexing and section parsers shared by the reader's sources. */
#pragma once
#include "gjf.h"

enum { LINE_CAP = 1024,
    MAXTOK = 64,
    TOK_CAP = 128 };

#define BOHR_ANG 1.8897261246257702

typedef struct {
    const char *p; /* next line */
    char *err;
    size_t cap;
} gjf_rd;

int gjf_fail(gjf_rd *rd, const char *fmt, ...);
int gjf_is_link(const char *s);
/* next line of the step, as written; 0 at its end */
int gjf_raw(gjf_rd *rd, char *line);
/* next line with "!" comments removed */
int gjf_line(gjf_rd *rd, char *line);
int gjf_blank(const char *s);
char *gjf_trim(char *s);
/* Splits at any of seps outside parentheses; returns the token count, -1 on overflow or unbalanced parentheses. */
int gjf_split(const char *s, const char *seps, char tok[][TOK_CAP]);
/* split into rows of cols bytes, at most maxrows rows */
int gjf_split_cap(const char *s, const char *seps, char *tok, size_t cols, int maxrows);
int gjf_num(const char *s, double *out);
int gjf_int(const char *s, int *out);
int gjf_listed(const char *word, const char *const *list);
/* the part of "key=value" before "=" */
const char *gjf_key(const char *opt, char *buf, size_t cap);

int gjf_link0(gjf_rd *rd, gjf_job *job, char *line);
/* interprets job->route */
int gjf_route(gjf_rd *rd, gjf_job *job);
typedef struct {
    int frag_idx;
    double iso_mass;
    int frozen;
} gjf_ameta;

/* element of an atom label; 0 is a dummy atom, -1 an error */
int gjf_elem_meta(gjf_rd *rd, gjf_job *job, const char *tok, gjf_ameta *meta);
int gjf_elem(gjf_rd *rd, gjf_job *job, const char *tok);
int gjf_addat(gjf_rd *rd, gjf_job *job, int z, const double *r_ang);
/* unified Cartesian / Z-matrix / mixed geometry block; line holds its first row */
int gjf_mol(gjf_rd *rd, gjf_job *job, char *line);
int gjf_cart(gjf_rd *rd, gjf_job *job, char *line);
int gjf_zmat(gjf_rd *rd, gjf_job *job, char *line);
