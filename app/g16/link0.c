/* Link 0 commands. */
#include "parse.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

/* a checkpoint name without an extension gets ".chk" */
static int ckpt_path(gjf_rd *rd, const char *key, const char *val, char *out, size_t cap) {
    const char *slash = strrchr(val, '/'), *base = slash ? slash + 1 : val;
    if (!*base)
        return gjf_fail(rd, "%%%s needs a file name", key);
    const int put = snprintf(out, cap, "%s%s", val, strchr(base, '.') ? "" : ".chk");
    return put < 0 || (size_t)put >= cap ? gjf_fail(rd, "%%%s name is too long", key) : 0;
}

int gjf_link0(gjf_rd *rd, gjf_job *job, char *line) {
    const size_t len = strlen(job->link0);
    snprintf(job->link0 + len, sizeof(job->link0) - len, "%s\n", gjf_trim(line));
    char *s = gjf_trim(line) + 1, *eq = strchr(s, '=');
    if (eq)
        *eq = '\0';
    const char *key = gjf_trim(s), *val = eq ? gjf_trim(eq + 1) : "";
    if (!strcasecmp(key, "nprocshared") || !strcasecmp(key, "nproc")) {
        if (!gjf_int(val, &job->nproc) || job->nproc < 1)
            return gjf_fail(rd, "bad %%%s value", key);
        return 0;
    }
    if (!strcasecmp(key, "chk"))
        return ckpt_path(rd, key, val, job->chk, sizeof(job->chk));
    if (!strcasecmp(key, "oldchk"))
        return ckpt_path(rd, key, val, job->oldchk, sizeof(job->oldchk));
    if (!strcasecmp(key, "cpu")) {
        /* a processor list such as "0-3,8" or "0-15/2": only its length is used, threads are not pinned */
        int count = 0, lo, hi, stride, used;
        for (const char *s = val; *s; s += *s == ',') {
            if (sscanf(s, "%d%n", &lo, &used) != 1)
                return gjf_fail(rd, "bad %%cpu list");
            s += used, hi = lo, stride = 1;
            if (*s == '-' && sscanf(s + 1, "%d%n", &hi, &used) == 1)
                s += 1 + used;
            if (*s == '/' && sscanf(s + 1, "%d%n", &stride, &used) == 1)
                s += 1 + used;
            if (lo < 0 || hi < lo || hi - lo > 4096 || stride < 1 || (*s && *s != ','))
                return gjf_fail(rd, "bad %%cpu list");
            count += (hi - lo) / stride + 1;
        }
        if (!count)
            return gjf_fail(rd, "bad %%cpu list");
        job->nproc = count;
        return 0;
    }
    if (strcmp(key, "mem") == 0) {
        if (!val || !*val)
            return gjf_fail(rd, "empty %%mem value");
        char *end = NULL;
        double amt = strtod(val, &end);
        if (end == val || !(amt > 0.0) || !isfinite(amt))
            return gjf_fail(rd, "bad %%mem value: %s", val);
        char unit[8];
        size_t ulen = strlen(end);
        if (ulen >= sizeof(unit))
            return gjf_fail(rd, "bad %%mem unit: %s", val);
        for (size_t i = 0; i <= ulen; i++)
            unit[i] = (char)tolower((unsigned char)end[i]);
        static const char *const MEM_UNITS[] = { "", "b", "w", "kb", "kw", "mb", "mw", "gb", "gw", "tb", "tw", NULL };
        if (!gjf_listed(unit, MEM_UNITS))
            return gjf_fail(rd, "bad %%mem unit: %s", val);
        return 0;
    }
    static const char *const SCRATCH[] = { "rwf", "int", "d2e", "nosave", "save", "errorsave", NULL };
    if (gjf_listed(key, SCRATCH))
        return 0; /* resource and file commands that do not change the result */
    return gjf_fail(rd, "unsupported Link 0 command: %%%s", key);
}
