#include "log.h"
#include "pgauss/pg_route.h"
#include "pgauss/pg_tbl.h"
#include <signal.h>
#include <stdio.h>
#include <sys/stat.h>
#include <sys/types.h>
#ifndef __wasm__
#include <sys/wait.h>
#endif
#include <unistd.h>

/* runs a command without a shell and captures its standard output; returns the exit status or -1 */
static int capture(char *const argv[], char *out, size_t cap) {
#ifdef __wasm__
    (void)argv; (void)out; (void)cap;
    return -1;
#else
    int fd[2];
    if (pipe(fd)) return -1;
    pid_t pid = fork();
    if (pid < 0) { close(fd[0]); close(fd[1]); return -1; }
    if (!pid) {
        dup2(fd[1], 1);
        close(fd[0]); close(fd[1]);
        alarm(10);
        execvp(argv[0], argv);
        _exit(127);
    }
    close(fd[1]);
    size_t n = 0;
    ssize_t r;
    while (n + 1 < cap && (r = read(fd[0], out + n, cap - 1 - n)) > 0) n += (size_t)r;
    out[n] = 0;
    close(fd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}
static void activity(const char *path, const pg_logopt *opt, const char **state, const char **source) {
    char out[4096];
    *state = *source = NULL;
    if (opt->job_id) {
        char *argv[] = {"squeue", "--noheader", "--jobs", (char *)opt->job_id, "--format=%T", NULL};
        if (!capture(argv, out, sizeof(out))) {
            int n = 0, pending = 1, running = 0;
            for (char *s = strtok(out, " \n\t"); s; s = strtok(NULL, " \n\t")) {
                n++;
                pending &= !strcmp(s, "PENDING");
                running |= !strcmp(s, "RUNNING") || !strcmp(s, "COMPLETING") || !strcmp(s, "CONFIGURING");
            }
            if (n && pending) { *state = "pending"; *source = "squeue"; return; }
            if (running) { *state = "running"; *source = "squeue"; return; }
        }
    }
    if (opt->process_id > 0 && path && !kill((pid_t)opt->process_id, 0)) {
        char pid[32], full[4096];
        snprintf(pid, sizeof(pid), "%ld", opt->process_id);
        if (path[0] == '/') snprintf(full, sizeof(full), "%s", path);
        else if (getcwd(full, sizeof(full))) { size_t k = strlen(full); snprintf(full + k, sizeof(full) - k, "/%s", path); }
        char *argv[] = {"lsof", "-a", "-p", pid, "-Ffa", "--", full, NULL};
        if (capture(argv, out, sizeof(out)) >= 0)
            for (char *s = strtok(out, "\n"); s; s = strtok(NULL, "\n"))
                if (!strcmp(s, "aw") || !strcmp(s, "au")) { *state = "running"; *source = "open writer"; return; }
    }
}
pg_val *pg_log_status(pg_arena *a, const char *path, pg_val *const *jobs, int njobs, const pg_logopt *opt) {
    const char *act, *source;
    activity(path, opt, &act, &source);
    struct stat st;
    int exists = !path || (!stat(path, &st) && S_ISREG(st.st_mode)); /* no path: the text is in memory */
    pg_val *records = pg_arr(a);
    int complete = njobs > 0, failed = 0;
    for (int i = 0; i < njobs; i++) {
        pg_val *errors = pg_get(jobs[i], "errors"), *hist = pg_get(jobs[i], "scf_history");
        int failure = pg_len(errors) > 0;
        for (size_t k = 0; k < pg_len(hist); k++) failure |= !pg_b(pg_get(pg_at(hist, k), "converged"));
        const char *state = failure ? "failed" : pg_b(pg_get(jobs[i], "normal_termination")) ? "complete" : "unfinished";
        complete &= !strcmp(state, "complete");
        failed |= failure;
        pg_val *o = pg_obj(a);
        pg_add(a, o, "job", pg_int(a, i + 1));
        pg_add(a, o, "state", pg_str(a, state));
        pg_add(a, o, "errors", errors ? errors : pg_arr(a));
        pg_push(a, records, o);
    }
    if (opt->expected_jobs) complete = complete && njobs == opt->expected_jobs;
    const char *state = failed ? "failed" : act ? act : complete ? "complete" : exists ? "unfinished" : "missing";
    pg_val *out = pg_obj(a);
    pg_add(a, out, "state", pg_str(a, state));
    pg_add(a, out, "activity", pg_str(a, act));
    pg_add(a, out, "source", pg_str(a, source));
    pg_add(a, out, "jobs", records);
    pg_add(a, out, "expected_jobs", opt->expected_jobs ? pg_int(a, opt->expected_jobs) : pg_null(a));
    return out;
}
void pg_log_sections(const J *j, pg_val *sections, int job) {
    offs at = {0};
    for (int k = 0; pg_tbl_sections[k]; k++) pg_isearch_all(&at, j, pg_tbl_sections[k]);
    if (!at.n) return;
    for (size_t i = 0; i < at.n; i++) at.v[i] = pg_lineno(&j->t, at.v[i]);
    /* sorted offsets give sorted line numbers within one pattern; merge them all */
    size_t nl = j->t.nl;
    char *hit = pg_tzalloc(nl + 2, 1);
    for (size_t i = 0; i < at.n; i++) hit[at.v[i]] = 1;
    for (size_t line = 1; line <= nl; line++) {
        if (!hit[line]) continue;
        pg_span s = pg_strip(pg_line(&j->t, line - 1).s, pg_line(&j->t, line - 1).n);
        pg_val *o = pg_obj(j->a);
        pg_add(j->a, o, "job", pg_int(j->a, job));
        pg_add(j->a, o, "line", pg_int(j->a, (long long)line));
        pg_add(j->a, o, "heading", pg_strn(j->a, s.s, s.n));
        pg_push(j->a, sections, o);
    }
}
static int requested(J *j, pg_val *job, pg_val *keywords, const char *rule) {
    const char *colon = strchr(rule, ':');
    char kind[32];
    size_t nk = colon ? (size_t)(colon - rule) : strlen(rule);
    if (nk >= sizeof(kind)) return 0;
    memcpy(kind, rule, nk);
    kind[nk] = 0;
    const char *name = colon ? colon + 1 : "";
    if (!strcmp(kind, "job")) {
        pg_val *jobs = pg_path(job, "request.jobs");
        for (size_t i = 0; i < pg_len(jobs); i++) if (!strcmp(pg_s(pg_at(jobs, i)), name)) return 1;
        return 0;
    }
    if (!strcmp(kind, "keyword")) return pg_get(keywords, name) != NULL;
    if (!strcmp(kind, "option")) {
        const char *dot = strchr(name, '.');
        if (!dot) return 0;
        pg_val *opts = pg_get(keywords, pg_dup(j->a, name, (size_t)(dot - name)));
        return pg_get(opts, dot + 1) != NULL;
    }
    return pg_path(job, "request.excited") != NULL;
}
pg_val *pg_log_coverage(J *j, pg_val *job, int index, int category) {
    const pg_cover *c = &pg_tbl_coverage[category];
    const char *route = pg_s(pg_get(job, "route"));
    pg_val *kw = pg_route_keywords(j->a, route), *keywords = pg_obj(j->a);
    for (size_t i = 0; i < pg_len(kw); i++) {
        const char *name = pg_s(pg_at(pg_at(kw, i), 0)), *opts = pg_s(pg_at(pg_at(kw, i), 1));
        if (!strchr(name, '/') || *opts) {
            char *low = pg_dup(j->a, name, strlen(name));
            pg_lower(low);
            pg_set(j->a, keywords, low, pg_keyword_options(j->a, opts));
        }
    }
    pg_val *v = pg_get(job, c->key);
    if (c->sub) v = pg_get(v, c->sub);
    size_t count = pg_len(v);
    int asked = 0;
    for (int k = 0; c->requested[k]; k++) {
        const char *r = c->requested[k];
        int neg = !strncmp(r, "not ", 4);
        int hold = requested(j, job, keywords, neg ? r + 4 : r);
        asked |= neg ? !hold : hold;
    }
    int printed = pg_isearch(j, c->heading);
    int unfinished = !pg_b(pg_get(job, "normal_termination")) || pg_len(pg_get(job, "errors")) > 0;
    const char *state = count ? (unfinished ? "partial" : "available")
                        : printed ? "unparsed"
                        : asked && unfinished ? "partial"
                        : asked ? "not_printed"
                        : *route ? "not_requested" : "unknown";
    pg_val *o = OBJ();
    ADD(o, "job", INTV(index));
    ADD(o, "category", STRV(c->category));
    ADD(o, "state", STRV(state));
    ADD(o, "count", INTV(count));
    ADD(o, "requested", BOOLV(asked));
    ADD(o, "printed", BOOLV(printed));
    return o;
}
void pg_log_coverage_and_sections(J *j, pg_val *job, int index, pg_val *coverage, pg_val *sections) {
    int nsec = 0, ncov = 0;
    while (pg_tbl_sections[nsec]) nsec++;
    while (pg_tbl_coverage[ncov].category) ncov++;
    if (!j->has_ready) pg_doc_scan(j);

    /* Parse route keywords once for all coverage categories */
    const char *route = pg_s(pg_get(job, "route"));
    pg_val *kw = pg_route_keywords(j->a, route), *keywords = pg_obj(j->a);
    for (size_t i = 0; i < pg_len(kw); i++) {
        const char *name = pg_s(pg_at(pg_at(kw, i), 0)), *opts = pg_s(pg_at(pg_at(kw, i), 1));
        if (!strchr(name, '/') || *opts) {
            char *low = pg_dup(j->a, name, strlen(name));
            pg_lower(low);
            pg_set(j->a, keywords, low, pg_keyword_options(j->a, opts));
        }
    }
    int unfinished = !pg_b(pg_get(job, "normal_termination")) || pg_len(pg_get(job, "errors")) > 0;
    for (int ci = 0; ci < ncov; ci++) {
        const pg_cover *c = &pg_tbl_coverage[ci];
        pg_val *v = pg_get(job, c->key);
        if (c->sub) v = pg_get(v, c->sub);
        size_t count = pg_len(v);
        int asked = 0;
        for (int k = 0; c->requested[k]; k++) {
            const char *r = c->requested[k];
            int neg = !strncmp(r, "not ", 4);
            int hold = requested(j, job, keywords, neg ? r + 4 : r);
            asked |= neg ? !hold : hold;
        }
        int printed = 0;
        if (pg_has(j, 82 + ci)) {
            /* If heading is a plain literal <= 28 bytes (no regex metachars), pg_doc_scan already verified it exactly */
            const char *hd = c->heading;
            size_t hlen = strlen(hd);
            int plain = (hlen >= 6 && hlen <= 28);
            for (size_t q = 0; plain && q < hlen; q++) {
                char ch = hd[q];
                if (ch == '|' || ch == '\\' || ch == '(' || ch == ')' || ch == '[' || ch == ']' ||
                    ch == '.' || ch == '*' || ch == '+' || ch == '?' || ch == '^' || ch == '$' || ch == '{')
                    plain = 0;
            }
            printed = plain ? 1 : pg_isearch(j, hd);
        }
        const char *state = count ? (unfinished ? "partial" : "available")
                            : printed ? "unparsed"
                            : asked && unfinished ? "partial"
                            : asked ? "not_printed"
                            : *route ? "not_requested" : "unknown";
        pg_val *o = OBJ();
        ADD(o, "job", INTV(index));
        ADD(o, "category", STRV(c->category));
        ADD(o, "state", STRV(state));
        ADD(o, "count", INTV(count));
        ADD(o, "requested", BOOLV(asked));
        ADD(o, "printed", BOOLV(printed));
        pg_add(j->a, coverage, c->category, o);
    }

    /* Sections: offsets were already collected during pg_doc_scan in a single pass */
    if (!j->sec_n) return;
    size_t nl = j->t.nl;
    char *hit = pg_tzalloc(nl + 2, 1);
    for (size_t i = 0; i < j->sec_n; i++) hit[pg_lineno(&j->t, j->sec_v[i])] = 1;
    for (size_t line = 1; line <= nl; line++) {
        if (!hit[line]) continue;
        pg_span s = pg_strip(pg_line(&j->t, line - 1).s, pg_line(&j->t, line - 1).n);
        pg_val *o = pg_obj(j->a);
        pg_add(j->a, o, "job", pg_int(j->a, index));
        pg_add(j->a, o, "line", pg_int(j->a, (long long)line));
        pg_add(j->a, o, "heading", pg_strn(j->a, s.s, s.n));
        pg_push(j->a, sections, o);
    }
    pg_tfree(hit);
}
