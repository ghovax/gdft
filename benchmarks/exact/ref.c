/* The reference as a driver backend: integral-direct J and K, and the four-center gradient. */
#include <stdlib.h>
#include <string.h>
#include "exact.h"

typedef struct {
    gdft_tabs t;
    const gdft_cint *ci;
    const double *schwarz;
    void *opt;
    int64_t wsize;
    int is_dft, nthreads, general;
    double *prev_d, *delta, *prev_jk, *half; /* incremental ground-state build; digestion output */
    int64_t half_len;
} ref_t;

static void *ref_open(const gdft_tabs *t, const gdft_cint *ci, const double *schwarz, int is_dft, int nthreads) {
    ref_t *r = calloc(1, sizeof(*r));
    if (!r) return NULL;
    const int64_t nn = t->n * t->n;
    *r = (ref_t){.t = *t, .ci = ci, .schwarz = schwarz, .is_dft = is_dft, .nthreads = nthreads};
    r->wsize = gdft_query_work(ci->eri, 4, t->atm, t->natm, t->bas, t->nbas, t->env);
    ci->opt_eri(&r->opt, t->atm, t->natm, t->bas, t->nbas, t->env);
    r->prev_d = calloc((size_t)nn, sizeof(double));
    r->delta = calloc((size_t)nn, sizeof(double));
    r->prev_jk = calloc((size_t)(2 * nn), sizeof(double));
    return r;
}

static double *half_buf(ref_t *r, int64_t len) {
    if (len > r->half_len) {
        free(r->half);
        r->half = malloc((size_t)len * sizeof(double));
        r->half_len = len;
    }
    memset(r->half, 0, (size_t)len * sizeof(double));
    return r->half;
}

static void direct_jk(const ref_t *r, const double *dj, int64_t nj, const double *dk, const double *dkt, int64_t nk,
                      int general, double *half) {
    const gdft_tabs *t = &r->t;
    gdft_direct_jk(r->ci->eri, (int64_t)r->opt, r->wsize, dj, nj, dk, dkt, nk, general, t->n, t->ao_offs, r->schwarz,
                   t->nbas, r->is_dft ? 1e-8 : 1e-9, t->atm, t->natm, t->bas, t->nbas, t->env, half, r->nthreads);
}

/* jk = J(D), then K(D) when with_k; builds the increment over the previous density, afresh every 25 iterations */
static void ref_fock(void *state, int it, int with_k, const double *dens, double *jk) {
    ref_t *r = state;
    const int64_t nn = r->t.n * r->t.n, mats = with_k ? 2 : 1;
    const int inc = it > 0 && it % 25 != 0;
    for (int64_t i = 0; i < nn; i++) r->delta[i] = inc ? dens[i] - r->prev_d[i] : dens[i];
    double *half = half_buf(r, mats * nn);
    direct_jk(r, r->delta, 1, with_k ? r->delta : NULL, with_k ? r->delta : NULL, with_k, 0, half);
    gdft_sym_halves(half, mats, r->t.n, jk, r->nthreads);
    if (inc)
        for (int64_t i = 0; i < mats * nn; i++) jk[i] += r->prev_jk[i];
    memcpy(r->prev_d, dens, (size_t)nn * sizeof(double));
    memcpy(r->prev_jk, jk, (size_t)(mats * nn) * sizeof(double));
}

/* jk (3 nv, n, n) = J(sym), K(tr), K(trT) */
static void ref_resp(void *state, const double *sym, const double *tr, const double *trt, int64_t nv, int with_k,
                     double *jk) {
    ref_t *r = state;
    const int64_t nn = r->t.n * r->t.n, nk = with_k ? nv : 0;
    double *half = half_buf(r, (nv + 2 * nk) * nn);
    direct_jk(r, sym, nv, nk ? tr : NULL, nk ? trt : NULL, nk, 1, half);
    gdft_sym_halves(half, nv, r->t.n, jk, r->nthreads);
    if (nk) gdft_trans_comb(half + nv * nn, nv, r->t.n, jk + nv * nn, r->nthreads);
    else memset(jk + nv * nn, 0, (size_t)(2 * nv * nn) * sizeof(double));
}

/* adds the two-electron gradient; tight drops the libcint optimizer and screens harder, for use as a check */
static void ref_grad(void *state, const double *dens, double hyb_x, int tight, double *grad) {
    ref_t *r = state;
    const gdft_tabs *t = &r->t;
    const gdft_cint *ci = r->ci;
    const int64_t wsize = gdft_query_work(ci->iperi, 4, t->atm, t->natm, t->bas, t->nbas, t->env);
    void *opt = NULL;
    if (!tight) ci->opt_iperi(&opt, t->atm, t->natm, t->bas, t->nbas, t->env);
    gdft_2e_grad(ci->iperi, (int64_t)opt, wsize, dens, hyb_x, t->n, t->ao_offs, t->sh_atm, r->schwarz, t->nbas,
                 tight ? 1e-11 : 1e-9, t->atm, t->natm, t->bas, t->nbas, t->env, grad, r->nthreads);
    if (opt) ci->opt_del(&opt);
}

static void ref_close(void *state) {
    ref_t *r = state;
    if (r->opt) r->ci->opt_del(&r->opt);
    free(r->prev_d), free(r->delta), free(r->prev_jk), free(r->half), free(r);
}

const gdft_ref gdft_exact_ref = {ref_open, ref_fock, ref_resp, ref_grad, ref_close};
