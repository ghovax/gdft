/* One step of the input: Link 0, route, title, charge and multiplicity, then the molecule. */
#include "parse.h"
#include <stdio.h>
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
        if (put > 0 && (size_t)put < sizeof(job->title) - len) len += (size_t)put;
        have = gjf_raw(rd, line);
    }
    if (!len) return gjf_fail(rd, "missing title section");
    if (!gjf_line(rd, line) || gjf_split(line, " \t,", tok) != 2 || !gjf_int(tok[0], &job->charge) ||
        !gjf_int(tok[1], &job->mult))
        return gjf_fail(rd, "expected the charge and multiplicity line after the title");
    return 0;
}

static int read_mol(gjf_rd *rd, gjf_job *job) {
    char line[LINE_CAP], tok[MAXTOK][TOK_CAP];
    job->mol = rd->p;
    if (!gjf_line(rd, line) || gjf_blank(line)) return gjf_fail(rd, "missing molecule specification");
    job->zmatrix = gjf_split(line, " \t,", tok) == 1;
    if (job->zmatrix ? gjf_zmat(rd, job, line) : gjf_cart(rd, job, line)) return -1;
    job->mol_len = (size_t)(rd->p - job->mol);
    return gjf_check(job, rd->err, rd->cap);
}

/* the general basis section, after the connectivity table when the route asks for one */
static int read_gen(gjf_rd *rd, gjf_job *job) {
    char line[LINE_CAP];
    while (job->connectivity && job->geom == GJF_GEOM_INPUT && gjf_line(rd, line) && !gjf_blank(line)) {
    }
    job->gen = rd->p;
    int ended = 0;
    while (gjf_line(rd, line) && !gjf_blank(line)) ended = !strncmp(gjf_trim(line), "****", 4);
    if (!ended) return gjf_fail(rd, "Gen needs a basis set section ending in **** after the molecule");
    if (!job->pseudo) return 0;
    job->ecp = rd->p;
    int lines = 0;
    while (gjf_line(rd, line) && !gjf_blank(line)) lines++;
    if (!lines) return gjf_fail(rd, "GenECP needs the potentials after the general basis section");
    return 0;
}

static int read_step(gjf_rd *rd, gjf_job *job) {
    char line[LINE_CAP];
    int have = gjf_line(rd, line);
    while (have && (gjf_blank(line) || *gjf_trim(line) == '%')) {
        if (!gjf_blank(line) && gjf_link0(rd, job, line)) return -1;
        have = gjf_line(rd, line);
    }
    if (!have || *gjf_trim(line) != '#') return gjf_fail(rd, "missing route section (a line starting with #)");
    size_t len = 0;
    while (have && !gjf_blank(line)) {
        const char *text = gjf_trim(line);
        if (len && *text == '#') text++; /* continuation lines may repeat the marker */
        const int put = snprintf(job->route + len, sizeof(job->route) - len, "%s%s", len ? " " : "", text);
        if (put < 0 || (size_t)put >= sizeof(job->route) - len) return gjf_fail(rd, "route section is too long");
        len += (size_t)put;
        have = gjf_line(rd, line);
    }
    if (gjf_route(rd, job)) return -1;

    if (job->geom != GJF_GEOM_ALL && read_header(rd, job)) return -1;
    if (job->geom == GJF_GEOM_INPUT && read_mol(rd, job)) return -1;

    if (!strcmp(job->basis, "gen") && read_gen(rd, job)) return -1;

    /* what remains, such as a connectivity table or a molecule the checkpoint replaces, is not used */
    while (gjf_line(rd, line)) {
    }
    return 1;
}

int gjf_next(const char **cur, gjf_job *job, char *err, size_t cap) {
    gjf_rd rd = {*cur, err, cap};
    char line[LINE_CAP];
    if (cap) err[0] = '\0';
    if (!strncmp(rd.p, "\xEF\xBB\xBF", 3)) rd.p += 3; /* byte order mark from Windows editors */
    if (gjf_is_link(rd.p)) rd.p += strcspn(rd.p, "\n");
    if (*rd.p == '\n') rd.p++;
    const char *at = rd.p;
    int empty = 1;
    while (gjf_line(&rd, line)) empty &= gjf_blank(line);
    if (empty && !*rd.p) return *cur = rd.p, 0;
    rd.p = at;
    memset(job, 0, sizeof(*job));
    const int status = read_step(&rd, job);
    *cur = rd.p;
    return status;
}
