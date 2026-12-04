/* Stage-by-stage checks of the analytic DF-MP2 Hessian, twin of tests/mp2_parts.py. The file is built against the
 * library and front end with mp2.c replaced by the copy included here, whose stage hook records every intermediate
 * array of the last calculation. As libmp2_probe it serves those arrays to the PySCF oracle in memory; as
 * test_mp2_parts it checks the norm of each part against the values that oracle tabulated (mp2_parts_ref.h). */
#include <stdint.h>
static void probe(const char *tag, const void *ctx);
#define GDFT_MP2_PROBE(tag, ctx) probe(tag, ctx)
static void put_at(const char *name, int64_t at, char type, const void *p, int64_t cnt);
#define GDFT_MP2_PROBE_AT(name, at, type, data, cnt) put_at(name, at, type, data, cnt)
#include "../../../app/g16/g16.h"
#include "../../../src/drv/mp2/hess.c"
#include "../../../src/drv/mp2/hess_df.c"
#include <math.h>

enum { PROBE_MAX = 256,
    PROBE_NAME = 24 };

typedef struct {
    char name[PROBE_NAME], type;
    int64_t cnt;
    void *data;
} t_arr;

static t_arr _arr[PROBE_MAX];
static int _narr, _lost;

/* keeps a copy of one array of type 'd' double, 'q' int64 or 'f' float */
static void put(const char *name, char type, const void *p, int64_t cnt) {
    if (!p || cnt <= 0)
        return;
    const size_t len = (size_t)cnt * (type == 'f' ? 4 : 8);
    void *copy = _narr < PROBE_MAX ? malloc(len) : NULL;
    if (!copy) {
        _lost++;
        return;
    }
    memcpy(copy, p, len);
    t_arr *a = &_arr[_narr++];
    snprintf(a->name, sizeof(a->name), "%s", name);
    a->type = type, a->cnt = cnt, a->data = copy;
}

static void put_at(const char *name, int64_t at, char type, const void *p, int64_t cnt) {
    char label[PROBE_NAME];
    snprintf(label, sizeof(label), "%s%d", name, (int)at);
    put(label, type, p, cnt);
}

static void probe(const char *tag, const void *opaque) {
    const mp2_hess_ctx *c = opaque;
    const gdft_wfn *w = c->w;
    const int64_t n = c->n, nn = c->nn, nx = c->nx, nxu = c->nx_u, o = c->o[0], v = c->v[0];
    if (c->ns != 1)
        return;
    if (!strcmp(tag, "unrel")) {
        const int64_t dims[10] = { n, c->nmo, c->nfit, c->naux, c->core, o, v, c->m->natm, nxu, w->tbls.natm };
        put("dims", 'q', dims, 10);
        int64_t umap[3 * 256];
        for (int64_t x = 0; x < nxu; x++)
            umap[x] = c->u_map[x];
        put("u_map", 'q', umap, nxu);
        for (int a = 0; a < c->m->natm; a++) {
            char label[16];
            const double z = (double)w->tbls.atm[6 * a];
            snprintf(label, sizeof(label), "z%d", a);
            put(label, 'd', &z, 1);
            snprintf(label, sizeof(label), "xyz%d", a);
            put(label, 'd', w->tbls.env + w->tbls.atm[6 * a + 1], 3);
        }
        put("C", 'd', w->C, n * c->nmo);
        put("eps", 'd', w->eps, c->nmo);
        put("dfb", 'd', w->dfb, c->nfit * nn);
        put("ovlp_d", 'd', c->nuc->ovlp_d, nx * nn);
        put("fock_d", 'd', c->nuc->fock_d, nx * nn);
        put("eps_d", 'd', c->nuc->eps_d, nx * c->nmo);
        put("p_oo", 'd', c->p_oo[0], o * o);
        put("p_vv", 'd', c->p_vv[0], v * v);
        put("p_unrel", 'd', c->p_unrel[0], nn);
        put("p_tot", 'd', c->p_tot[0], nn);
        put("v_unrel", 'd', c->v_unrel[0], nn);
        put("rhs", 'd', c->rhs, c->dim);
        put("z", 'd', c->z_sol, c->dim);
        put("l_ov", 'd', c->l_ov, c->dim);
        put("w_mp2", 'd', c->w_mp2, nn);
        put("wts", 'd', c->wts, c->naux * nn);
        put("metric", 'd', c->metric_f, c->naux * c->naux);
    } else if (!strcmp(tag, "explicit")) {
        put("h_d", 'd', c->h_d, nx * nn);
        put("h_expl", 'd', c->h_mp2, nx * nx);
        put("h_expl_u", 'd', c->h_u, c->h_u ? nxu * nx : 0);
    } else if (!strcmp(tag, "weights")) {
        put("dp_tot", 'd', c->p_tot_x_s, nxu * nn);
        put("dw_mp2", 'd', c->w_mp2_x, nxu * nn);
    } else if (!strcmp(tag, "final")) {
        put("h_final", 'd', c->h_mp2, nx * nx);
    }
}

static void probe_clear(void) {
    for (int i = 0; i < _narr; i++)
        free(_arr[i].data);
    _narr = _lost = 0;
}

/* one thread unless GDFT_PROBE_THREADS asks for more, which is how run-to-run scatter is hunted */
static int probe_threads(void) {
    const char *set = getenv("GDFT_PROBE_THREADS");
    const int n = set ? atoi(set) : 1;
    return n > 0 ? n : 1;
}

/* runs the input text without any file; 0 when the Hessian stages all reported */
int mp2_probe_run(const char *text, char *err, size_t cap) {
    probe_clear();
    gjf_job *in = calloc(1, sizeof(*in));
    gdft_res res = { 0 };
    const int status = !in || g16_gjf_parse_str(text, in, err, cap) || g16_step_raw(in, probe_threads(), &res, NULL, err, cap);
    g16_res_free(&res);
    free(in);
    return status || _lost || !_narr ? -1 : 0;
}

int mp2_probe_count(void) { return _narr; }

const void *mp2_probe_get(int i, char *name, char *type, int64_t *cnt) {
    if (i < 0 || i >= _narr)
        return NULL;
    memcpy(name, _arr[i].name, PROBE_NAME);
    *type = _arr[i].type, *cnt = _arr[i].cnt;
    return _arr[i].data;
}

#ifndef GDFT_PROBE_LIB
typedef struct {
    const char *name, *input;
} t_case;

typedef struct {
    const char *test, *part;
    double value, tol;
} t_ref;

#include "mp2_parts_ref.h"

static double norm_of(const t_arr *a) {
    double sum = 0.0;
    for (int64_t e = 0; e < a->cnt; e++) {
        const double v = a->type == 'd' ? ((const double *)a->data)[e] : (double)((const double *)a->data)[e];
        sum += v * v;
    }
    return sqrt(sum);
}

static int run_case(const t_case *t) {
    char err[512] = "";
    if (mp2_probe_run(t->input, err, sizeof(err)))
        return printf("FAIL %-14s did not run: %s\n", t->name, err), 1;
    int seen = 0, fail = 0;
    for (size_t r = 0; r < sizeof(_refs) / sizeof(_refs[0]); r++) {
        if (strcmp(_refs[r].test, t->name))
            continue;
        for (int i = 0; i < _narr; i++) {
            if (strcmp(_refs[r].part, _arr[i].name))
                continue;
            const double got = norm_of(&_arr[i]), diff = fabs(got - _refs[r].value) / fmax(1.0, _refs[r].value);
            const int bad = !(diff <= _refs[r].tol);
            printf("%-4s %-14s %-9s norm %.7f oracle %.7f err %.2e tol %.1e\n", bad ? "FAIL" : "ok", t->name,
                _arr[i].name, got, _refs[r].value, diff, _refs[r].tol);
            seen++, fail += bad;
        }
    }
    return fail || !seen;
}

int main(void) {
    const int n = (int)(sizeof(_cases) / sizeof(_cases[0]));
    int failed = 0;
    for (int k = 0; k < n; k++)
        failed += run_case(&_cases[k]);
    probe_clear();
    printf("mp2 parts: %d of %d cases failed\n", failed, n);
    return failed != 0;
}
#endif
