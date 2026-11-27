#pragma once
/* libcint shell-loop declarations shared by the library drivers and the four-center reference. */
/* Shared declarations of the libcint shell loops: integral functions arrive as addresses, work is scheduled
 * dynamically, and every thread owns its scratch and, where needed, its accumulators. */



typedef int (*integral_fn)(double *, int *, int *, int *, int, int *, int, double *, void *, double *);

/* libcint atom table, shell table, and parameter buffer, passed last by every driver. */
#define TABLES int *atm, int64_t natm, int *bas, int64_t nbas, double *env
#define INTEGRAL(fn, out, shells, par, opt, wsp)                                                          \
    ((integral_fn)(intptr_t)(fn))((out), NULL, (shells), atm, (int)natm, bas, (int)nbas, (par),                 \
                                  (void *)(intptr_t)(opt), (wsp))

static inline int64_t max_shell(const int64_t *offs, int64_t nshell) {
    int64_t max = 1;
    for (int64_t s = 0; s < nshell; s++)
        if (offs[s + 1] - offs[s] > max) max = offs[s + 1] - offs[s];
    return max;
}
