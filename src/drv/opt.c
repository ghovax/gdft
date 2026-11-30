/* Quasi-Newton minimization on analytic gradients in redundant internal coordinates, with state and algebra in
 * single precision. Rational-function steps under a trust
 * radius, iterative back-transformation, and Gaussian's default force and displacement thresholds on the Cartesians.
 * Cartesians with the rigid motions projected out replace the internals when those do not span every vibration. */
#include "../../include/gdft/gdft_contract.h"
#include "../../include/gdft/gdft_linalg.h"
#include "../../include/gdft/gdft_trc.h"
#include "gdft_arena.h"
#include "ic.h"
#include "priv.h"

enum { BXF_ITERS = 30 };

static const float TRUST0 = 0.3f, TRUST_MIN = 0.01f, TRUST_MAX = 0.8f;
static const float TIGHT_FMAX = 2e-3f, TIGHT_ERR = 5e-5f; /* near the minimum the SCF noise limits the steps */
static const float RANK_CUT = 1e-5f; /* relative eigenvalue cut of the pseudo-inverses */
/* a stiffer fill swamps the lowest root of the augmented matrix in single precision (dimer: 47 steps against 18) */
static const float FILL_CURV = 10.0f; /* curvature of the redundant directions */
static const float CART_CURV = 0.4f;

/* Pseudo-inverse of the symmetric (n, n) matrix a, which is destroyed; returns its rank, negative on failure. */
static int pinv_sym(const gdft_blas *bl, int n, float *a, float *w, float *out) {
    if (gdft_eigh_f32(bl, n, a, w))
        return -1;
    float peak = 0.0f;
    for (int k = 0; k < n; k++)
        peak = fabsf(w[k]) > peak ? fabsf(w[k]) : peak;
    memset(out, 0, (size_t)n * (size_t)n * sizeof(float));
    int rank = 0;
    for (int k = 0; k < n; k++) {
        if (!(fabsf(w[k]) > RANK_CUT * peak))
            continue;
        rank++;
        const float *v = a + (size_t)k * (size_t)n;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                out[i * n + j] += v[i] * v[j] / w[k];
    }
    return rank;
}

/* c (m, p) = a (m, k) b (k, p) */
static void matmul(int m, int k, int p, const float *a, const float *b, float *c) {
    for (int i = 0; i < m; i++) {
        float *row = c + (size_t)i * (size_t)p;
        memset(row, 0, (size_t)p * sizeof(float));
        for (int l = 0; l < k; l++) {
            const float v = a[(size_t)i * (size_t)k + l];
            if (v == 0.0f)
                continue;
            for (int j = 0; j < p; j++)
                row[j] += v * b[(size_t)l * (size_t)p + j];
        }
    }
}

/* Projector (3 natm, 3 natm) onto the motions that are neither translations nor rotations; returns their number. */
static int rigid_proj(int natm, const float *x, float *proj) {
    const int dof = 3 * natm;
    float *modes = calloc((size_t)(6 * dof), sizeof(float));
    float ctr[3] = { 0.0f, 0.0f, 0.0f };
    for (int a = 0; a < natm; a++)
        for (int k = 0; k < 3; k++)
            ctr[k] += x[3 * a + k] / natm;
    int rank = 0;
    for (int m = 0; m < 6; m++) {
        float *v = modes + rank * dof;
        memset(v, 0, (size_t)dof * sizeof(float));
        for (int a = 0; a < natm; a++) {
            if (m < 3) {
                v[3 * a + m] = 1.0f;
                continue;
            }
            const int i = (m - 2) % 3, j = (m - 1) % 3;
            v[3 * a + i] = -(x[3 * a + j] - ctr[j]);
            v[3 * a + j] = x[3 * a + i] - ctr[i];
        }
        for (int p = 0; p < rank; p++) {
            float over = 0.0f;
            for (int i = 0; i < dof; i++)
                over += v[i] * modes[p * dof + i];
            for (int i = 0; i < dof; i++)
                v[i] -= over * modes[p * dof + i];
        }
        float len = 0.0f;
        for (int i = 0; i < dof; i++)
            len += v[i] * v[i];
        if (len < 1e-8f)
            continue;
        for (int i = 0; i < dof; i++)
            v[i] /= sqrtf(len);
        rank++;
    }
    for (int i = 0; i < dof; i++)
        for (int j = 0; j < dof; j++) {
            float tot = i == j ? 1.0f : 0.0f;
            for (int p = 0; p < rank; p++)
                tot -= modes[p * dof + i] * modes[p * dof + j];
            proj[i * dof + j] = tot;
        }
    free(modes);
    return dof - rank;
}

typedef struct {
    const gdft_blas *bl;
    int natm, dof, nq; /* nq counts the coordinates of the model: internals, or 3 natm Cartesians */
    gdft_ic *ic; /* null in Cartesian mode */
    float *hess; /* (nq, nq) */
    float *q, *q_prev, *g, *g_prev, *pg;
    /* what the last step was taken from, kept for the caller */
    gdft_coord *crd;
    float *dq, *eig;
    float bx_cart[BXF_ITERS], bx_int[BXF_ITERS];
    int neig, nbx;
    float lambda, scale, pred;
} mdl_t;

static void mdl_free(mdl_t *m) {
    free(m->ic), free(m->hess), free(m->q), free(m->q_prev), free(m->g), free(m->g_prev), free(m->pg);
    free(m->crd), free(m->dq), free(m->eig);
    m->ic = NULL, m->hess = m->q = m->q_prev = m->g = m->g_prev = NULL;
    m->crd = NULL, m->dq = m->eig = NULL;
}

static void mdl_coords(const mdl_t *m, gdft_coord *crd) {
    for (int i = 0; i < m->nq; i++) {
        crd[i] = (gdft_coord) { .kind = GDFT_IC_CART, .at = { i / 3, i % 3 } };
        if (!m->ic)
            continue;
        crd[i].kind = m->ic[i].kind;
        memcpy(crd[i].at, m->ic[i].at, sizeof(crd[i].at));
    }
}

/* storage of the record of a step, once the coordinates are known */
static int mdl_record(mdl_t *m) {
    const size_t nq = (size_t)m->nq;
    m->crd = malloc(nq * sizeof(*m->crd)), m->dq = calloc(nq, sizeof(float)), m->eig = calloc(nq, sizeof(float));
    if (!m->crd || !m->dq || !m->eig)
        return -1;
    mdl_coords(m, m->crd);
    return 0;
}

/* b (nq, dof), gi = (b^T b)^+ (dof, dof); returns the rank. */
static int bmat_pinv(const mdl_t *m, const float *x, float *q, float *b, float *gi) {
    const int dof = m->dof, nq = m->nq;
    if (!m->ic) {
        memcpy(q, x, (size_t)dof * sizeof(float));
        const int rank = rigid_proj(m->natm, x, b);
        memcpy(gi, b, (size_t)(dof * dof) * sizeof(float));
        return rank;
    }
    gdft_ic_bmat(m->ic, nq, m->natm, x, q, b);
    float *gram = calloc((size_t)(dof * dof), sizeof(float)), *w = malloc((size_t)dof * sizeof(float));
    for (int p = 0; p < nq; p++)
        for (int i = 0; i < dof; i++) {
            const float v = b[p * dof + i];
            if (v == 0.0f)
                continue;
            for (int j = 0; j < dof; j++)
                gram[i * dof + j] += v * b[p * dof + j];
        }
    const int rank = pinv_sym(m->bl, dof, gram, w, gi);
    free(gram), free(w);
    return rank;
}

static void mdl_init(mdl_t *m, const gdft_job *job, const float *x, int internals) {
    GDFT_SPAN_FN("drv");
    mdl_free(m);
    const int natm = m->natm, dof = m->dof;
    float *proj = malloc((size_t)(dof * dof) * sizeof(float));
    const int nvib = rigid_proj(natm, x, proj);
    free(proj);
    m->nq = internals && natm > 1 ? gdft_ic_init(natm, job->z, x, &m->ic) : 0;
    if (m->nq) {
        float *q = malloc((size_t)m->nq * sizeof(float)), *b = malloc((size_t)m->nq * (size_t)dof * sizeof(float));
        float *gi = malloc((size_t)(dof * dof) * sizeof(float));
        if (bmat_pinv(m, x, q, b, gi) < nvib)
            m->nq = 0;
        free(q), free(b), free(gi);
    }
    if (!m->nq) {
        free(m->ic);
        m->ic = NULL;
        m->nq = dof;
    }
    const size_t nq = (size_t)m->nq;
    m->hess = calloc(nq * nq, sizeof(float));
    m->q = calloc(nq, sizeof(float)), m->q_prev = calloc(nq, sizeof(float));
    m->g = calloc(nq, sizeof(float)), m->g_prev = calloc(nq, sizeof(float)), m->pg = calloc(nq, sizeof(float));
    for (int i = 0; i < m->nq; i++)
        m->hess[i * nq + i] = m->ic ? gdft_ic_fc(&m->ic[i]) : CART_CURV;
    mdl_record(m);
}

/* model of a stored state; the coordinates are restored, not rebuilt from the current geometry */
static int mdl_load(mdl_t *m, const gdft_ckopt *o) {
    mdl_free(m);
    const size_t nq = (size_t)o->nq;
    if (o->nq <= 0 || (o->internals ? o->icsize != (int)sizeof(gdft_ic) || !o->ic : o->nq != m->dof))
        return -1;
    m->nq = o->nq;
    m->hess = malloc(nq * nq * sizeof(float));
    m->q = calloc(nq, sizeof(float)), m->q_prev = malloc(nq * sizeof(float));
    m->g = calloc(nq, sizeof(float)), m->g_prev = malloc(nq * sizeof(float)), m->pg = calloc(nq, sizeof(float));
    if (o->internals)
        m->ic = malloc(nq * sizeof(gdft_ic));
    if (!m->hess || !m->q || !m->q_prev || !m->g || !m->g_prev || (o->internals && !m->ic))
        return -1;
    memcpy(m->hess, o->hess, nq * nq * sizeof(float));
    memcpy(m->q_prev, o->q_prev, nq * sizeof(float));
    memcpy(m->g_prev, o->g_prev, nq * sizeof(float));
    if (o->internals)
        memcpy(m->ic, o->ic, nq * sizeof(gdft_ic));
    return mdl_record(m);
}

/* copy of the model and geometry; the scalar members are set by the caller */
static int mdl_store(const mdl_t *m, const double *at, gdft_ckopt *o) {
    gdft_ckopt_free(o);
    const size_t nq = (size_t)m->nq;
    o->nq = m->nq, o->internals = m->ic != NULL, o->icsize = (int)sizeof(gdft_ic);
    o->hess = malloc(nq * nq * sizeof(float));
    o->q_prev = malloc(nq * sizeof(float)), o->g_prev = malloc(nq * sizeof(float));
    o->at = malloc((size_t)m->dof * sizeof(double));
    if (m->ic)
        o->ic = malloc(nq * sizeof(gdft_ic));
    if (!o->hess || !o->q_prev || !o->g_prev || !o->at || (m->ic && !o->ic))
        return gdft_ckopt_free(o), -1;
    memcpy(o->hess, m->hess, nq * nq * sizeof(float));
    memcpy(o->q_prev, m->q_prev, nq * sizeof(float));
    memcpy(o->g_prev, m->g_prev, nq * sizeof(float));
    memcpy(o->at, at, (size_t)m->dof * sizeof(double));
    if (m->ic)
        memcpy(o->ic, m->ic, nq * sizeof(gdft_ic));
    return 0;
}

static void q_diff(const mdl_t *m, const float *a, const float *b, float *d) {
    if (m->ic) {
        gdft_ic_dq(m->ic, m->nq, a, b, d);
        return;
    }
    for (int i = 0; i < m->nq; i++)
        d[i] = a[i] - b[i];
}

static void bfgs(mdl_t *m) {
    const int nq = m->nq;
    float *s = calloc((size_t)(3 * nq), sizeof(float)), *y = s + nq, *hs = y + nq;
    q_diff(m, m->q, m->q_prev, s);
    float ys = 0.0f, shs = 0.0f;
    for (int i = 0; i < nq; i++)
        y[i] = m->g[i] - m->g_prev[i];
    matmul(nq, nq, 1, m->hess, s, hs);
    for (int i = 0; i < nq; i++)
        ys += y[i] * s[i], shs += s[i] * hs[i];
    if (ys > 1e-12f && shs > 1e-12f)
        for (int i = 0; i < nq; i++)
            for (int j = 0; j < nq; j++)
                m->hess[i * nq + j] += y[i] * y[j] / ys - hs[i] * hs[j] / shs;
    free(s);
}

static void bofill(mdl_t *m) {
    const int nq = m->nq;
    const gdft_mark amark = gdft_arena_mark();
    float *s = gdft_take((size_t)(4 * nq) * sizeof(float)), *y = s + nq, *hs = y + nq, *j = hs + nq;
    q_diff(m, m->q, m->q_prev, s);
    float ss = 0.0f, jj = 0.0f, js = 0.0f;
    for (int i = 0; i < nq; i++)
        y[i] = m->g[i] - m->g_prev[i];
    matmul(nq, nq, 1, m->hess, s, hs);
    for (int i = 0; i < nq; i++) {
        j[i] = y[i] - hs[i];
        ss += s[i] * s[i];
        jj += j[i] * j[i];
        js += j[i] * s[i];
    }
    if (ss > 1e-12f && jj > 1e-12f) {
        const float phi = 1.0f - (js * js) / (jj * ss);
        const float inv_js = fabsf(js) > 1e-12f ? phi / js : 0.0f;
        const float c_psb = (1.0f - phi) / ss, c_ss = (1.0f - phi) * js / (ss * ss);
        float *restrict h = m->hess;
        const float *restrict jp = j, *restrict sp = s;
        for (int r = 0; r < nq; r++) {
            const float jr = jp[r], sr = sp[r];
            for (int c = 0; c < nq; c++)
                h[r * nq + c] += inv_js * jr * jp[c] + c_psb * (jr * sp[c] + sr * jp[c]) - c_ss * sr * sp[c];
        }
    }
    gdft_arena_free(amark);
}

static void mdl_set_cart_hess(mdl_t *m, const float *x, const double *h_cart) {
    const int dof = m->dof, nq = m->nq;
    const gdft_mark amark = gdft_arena_mark();
    float *b = gdft_take((size_t)nq * (size_t)dof * sizeof(float)), *gi = gdft_take((size_t)(dof * dof) * sizeof(float));
    float *bgi = gdft_take((size_t)nq * (size_t)dof * sizeof(float)), *hc = gdft_take((size_t)(dof * dof) * sizeof(float));
    float *tmp = gdft_take((size_t)nq * (size_t)dof * sizeof(float)), *q = gdft_take((size_t)nq * sizeof(float));
    {
        bmat_pinv(m, x, q, b, gi);
        matmul(nq, dof, dof, b, gi, bgi);
        for (int i = 0; i < dof * dof; i++)
            hc[i] = (float)h_cart[i];
        m->bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nq, dof, dof, 1.0f, bgi, dof, hc, dof, 0.0f, tmp, dof);
        m->bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nq, nq, dof, 1.0f, tmp, dof, bgi, dof, 0.0f, m->hess, nq);
        gdft_symz(nq, m->hess, 0.5f, 1.0f, 0, m->hess, 1);
    }
    gdft_arena_free(amark);
}

static float rms_of(const float *v, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++)
        sum += v[i] * v[i];
    return sqrtf(sum / (float)n);
}

/* Eigenvalues of the projected Hessian (nq, nq), which is destroyed; the nq - rank closest to zero belong to the
 * redundant directions and are dropped. */
static void mdl_spectrum(mdl_t *m, float *php, float *w, int rank) {
    const int nq = m->nq;
    gdft_symz(nq, php, 0.5f, 1.0f, 0, php, 1);
    m->neig = 0;
    if (gdft_eigh_f32(m->bl, nq, php, w))
        return;
    int lo = 0;
    while (lo < nq && w[lo] < 0.0f)
        lo++;
    int hi = lo;
    /* [lo, hi) grows over the values of least magnitude */
    for (int drop = nq - rank; drop > 0; drop--) {
        if (hi < nq && (lo == 0 || w[hi] <= -w[lo - 1]))
            hi++;
        else
            lo--;
    }
    for (int i = 0; i < nq; i++)
        if (i < lo || i >= hi)
            m->eig[m->neig++] = w[i];
}

/* Cartesians whose coordinates are those of x plus dq, by iterating dx = G^+ B^T (target - q). */
static void bxf(mdl_t *m, const float *x, const float *dq, float *out) {
    GDFT_SPAN_FN("drv");
    const int dof = m->dof, nq = m->nq;
    m->nbx = 0;
    if (!m->ic) {
        for (int i = 0; i < dof; i++)
            out[i] = x[i] + dq[i];
        return;
    }
    float *q = malloc((size_t)(3 * nq) * sizeof(float)), *tgt = q + nq, *res = tgt + nq;
    float *b = malloc((size_t)nq * (size_t)dof * sizeof(float)), *gi = malloc((size_t)(dof * dof) * sizeof(float));
    float *work = malloc((size_t)(3 * dof) * sizeof(float)), *bt = work, *dx = work + dof, *h0 = work + 2 * dof;
    memcpy(out, x, (size_t)dof * sizeof(float));
    gdft_ic_bmat(m->ic, nq, m->natm, x, q, NULL);
    for (int i = 0; i < nq; i++)
        tgt[i] = q[i] + dq[i];
    float last = 1e30f;
    int done = 0;
    for (int it = 0; it < BXF_ITERS && !done; it++) {
        bmat_pinv(m, out, q, b, gi);
        q_diff(m, tgt, q, res);
        if (it)
            m->bx_int[it - 1] = rms_of(res, nq);
        for (int i = 0; i < dof; i++) {
            float tot = 0.0f;
            for (int p = 0; p < nq; p++)
                tot += b[p * dof + i] * res[p];
            bt[i] = tot;
        }
        matmul(dof, dof, 1, gi, bt, dx);
        for (int i = 0; i < dof; i++)
            out[i] += dx[i];
        const float rms = rms_of(dx, dof);
        m->bx_cart[it] = rms, m->nbx = it + 1;
        if (it == 0)
            memcpy(h0, out, (size_t)dof * sizeof(float));
        done = rms < 1e-6f;
        if (it > 0 && rms > 2.0f * last)
            break;
        last = rms;
    }
    if (m->nbx) {
        gdft_ic_bmat(m->ic, nq, m->natm, out, q, NULL);
        q_diff(m, tgt, q, res);
        m->bx_int[m->nbx - 1] = rms_of(res, nq);
    }
    /* a diverged iteration keeps the linear step */
    if (!done && !(last < 1e-4f))
        memcpy(out, h0, (size_t)dof * sizeof(float));
    free(q), free(b), free(gi), free(work);
}

/* One rational-function step from x with Cartesian gradient gx: writes the new Cartesians and returns the energy
 * change the quadratic model predicts. */
static float mdl_step(mdl_t *m, const float *x, const float *gx, int update, int ts, float trust, float *next,
    int *clamped) {
    GDFT_SPAN_FN("drv");
    const int dof = m->dof, nq = m->nq, na = nq + 1;
    float *b = malloc((size_t)nq * (size_t)dof * sizeof(float)), *gi = malloc((size_t)(dof * dof) * sizeof(float));
    float *bgi = malloc((size_t)nq * (size_t)dof * sizeof(float));
    float *proj = malloc((size_t)nq * (size_t)nq * sizeof(float)), *tmp = malloc((size_t)nq * (size_t)nq * sizeof(float));
    float *curv = malloc((size_t)nq * (size_t)nq * sizeof(float)), *aug = malloc((size_t)na * (size_t)na * sizeof(float));
    float *vec = malloc((size_t)(4 * na) * sizeof(float)), *w = vec, *pg = vec + na, *s = vec + 2 * na, *hs = vec + 3 * na;
    bmat_pinv(m, x, m->q, b, gi);
    matmul(nq, dof, dof, b, gi, bgi);
    matmul(nq, dof, 1, bgi, gx, m->g);
    for (int i = 0; i < nq; i++)
        for (int j = 0; j < nq; j++) {
            float tot = 0.0f;
            for (int k = 0; k < dof; k++)
                tot += bgi[i * dof + k] * b[j * dof + k];
            proj[i * nq + j] = tot;
        }
    if (update) {
        if (ts)
            bofill(m);
        else
            bfgs(m);
    }
    matmul(nq, nq, nq, proj, m->hess, tmp);
    matmul(nq, nq, nq, tmp, proj, curv);
    float rank = 0.0f;
    for (int i = 0; i < nq; i++)
        rank += proj[i * nq + i];
    memcpy(tmp, curv, (size_t)nq * (size_t)nq * sizeof(float));
    mdl_spectrum(m, tmp, w, (int)lroundf(rank));
    for (int i = 0; i < nq; i++)
        for (int j = 0; j < nq; j++)
            curv[i * nq + j] += FILL_CURV * ((i == j ? 1.0f : 0.0f) - proj[i * nq + j]);
    matmul(nq, nq, 1, proj, m->g, pg);
    memcpy(m->pg, pg, (size_t)nq * sizeof(float));
    if (ts && nq > 1) {
        gdft_symz(nq, curv, 0.5f, 1.0f, 0, curv, 1);
        float *eval = malloc((size_t)nq * sizeof(float)), *gv = malloc((size_t)nq * sizeof(float));
        float *sk = calloc((size_t)nq, sizeof(float)), *aug_m = calloc((size_t)(nq * nq), sizeof(float));
        if (eval && gv && sk && aug_m && !gdft_eigh_f32(m->bl, nq, curv, eval)) {
            for (int k = 0; k < nq; k++) {
                float dot = 0.0f;
                for (int i = 0; i < nq; i++)
                    dot += curv[k * nq + i] * pg[i];
                gv[k] = dot;
            }
            /* mode 0: maximize */
            const float mu_p = 0.5f * (eval[0] + sqrtf(eval[0] * eval[0] + 4.0f * gv[0] * gv[0]));
            const float denom_p = mu_p - eval[0];
            sk[0] = denom_p > 1e-3f ? gv[0] / denom_p : (eval[0] < 0.0f ? -gv[0] / eval[0] : gv[0] / 0.1f);
            if (fabsf(sk[0]) > trust)
                sk[0] = copysignf(trust, sk[0]);
            m->lambda = mu_p;
            /* modes 1..nq-1: minimize */
            const int nm = nq - 1;
            for (int i = 0; i < nm; i++) {
                aug_m[i * nq + i] = eval[i + 1];
                aug_m[i * nq + nm] = aug_m[nm * nq + i] = gv[i + 1];
            }
            if (!gdft_eigh_f32(m->bl, nq, aug_m, w) && fabsf(aug_m[nm]) > 1e-4f) {
                for (int i = 0; i < nm; i++)
                    sk[i + 1] = aug_m[i] / aug_m[nm];
            } else {
                for (int i = 1; i < nq; i++)
                    sk[i] = eval[i] > 1e-3f ? -gv[i] / eval[i] : -gv[i];
            }
            for (int i = 0; i < nq; i++) {
                float sum = 0.0f;
                for (int k = 0; k < nq; k++)
                    sum += curv[k * nq + i] * sk[k];
                hs[i] = sum;
            }
        } else {
            for (int i = 0; i < nq; i++)
                hs[i] = -pg[i];
        }
        free(eval), free(gv), free(sk), free(aug_m);
    } else {
        for (int i = 0; i < nq; i++) {
            for (int j = 0; j < nq; j++)
                aug[i * na + j] = 0.5f * (curv[i * nq + j] + curv[j * nq + i]);
            aug[i * na + nq] = aug[nq * na + i] = pg[i];
        }
        aug[nq * na + nq] = 0.0f;
        const int info = gdft_eigh_f32(m->bl, na, aug, w);
        const int rfo = !info && fabsf(aug[nq]) > 1e-8f;
        m->lambda = rfo ? w[0] : 0.0f;
        for (int i = 0; i < nq; i++)
            hs[i] = rfo ? aug[i] / aug[nq] : -pg[i];
    }
    matmul(nq, nq, 1, proj, hs, s);
    float len = 0.0f, down = 0.0f;
    for (int i = 0; i < nq; i++)
        len += s[i] * s[i], down += s[i] * pg[i];
    len = sqrtf(len);
    if (!ts && down > 0.0f)
        for (int i = 0; i < nq; i++)
            s[i] = -s[i];
    *clamped = len > trust;
    m->scale = len > trust ? trust / len : 1.0f;
    if (len > trust)
        for (int i = 0; i < nq; i++)
            s[i] *= trust / len;
    matmul(nq, nq, 1, curv, s, hs);
    float pred = 0.0f;
    for (int i = 0; i < nq; i++)
        pred += s[i] * (pg[i] + 0.5f * hs[i]);
    memcpy(m->dq, s, (size_t)nq * sizeof(float));
    m->pred = pred;
    bxf(m, x, s, next);
    memcpy(m->q_prev, m->q, (size_t)nq * sizeof(float));
    memcpy(m->g_prev, m->g, (size_t)nq * sizeof(float));
    free(b), free(gi), free(bgi), free(proj), free(tmp), free(curv), free(aug), free(vec);
    return pred;
}

int gdft_opt_coords(const gdft_job *job, int cap, gdft_coord *crd, float *q) {
    GDFT_SPAN_FN("drv");
    const int natm = job->natm, dof = 3 * natm;
    float *x = malloc((size_t)dof * sizeof(float));
    if (!x || natm <= 0)
        return free(x), -1;
    mdl_t m = { .bl = job->bl, .natm = natm, .dof = dof };
    const gdft_ckopt *keep = job->opt_restart && job->ck ? &job->ck->opt : NULL;
    for (int i = 0; i < dof; i++)
        x[i] = (float)(keep && keep->at ? keep->at[i] : job->xyz[i]);
    int nq = -1;
    if (job->opt_restart ? keep && keep->at && !mdl_load(&m, keep) : (mdl_init(&m, job, x, 1), m.crd != NULL)) {
        nq = m.nq;
        if (nq <= cap) {
            mdl_coords(&m, crd);
            if (m.ic)
                gdft_ic_bmat(m.ic, nq, natm, x, q, NULL);
            else
                memcpy(q, x, (size_t)dof * sizeof(float));
        }
    }
    mdl_free(&m);
    free(x);
    return nq;
}

int gdft_opt_run(const gdft_job *job, double *xyz_out, gdft_opt_trace trace, void *ctx, gdft_res *res) {
    GDFT_SPAN_FN("drv");
    const int natm = job->natm, dof = 3 * natm;
    if (natm <= 0)
        return -1;
    double *g_user = res->grad;
    gdft_prop *prop = res->prop;
    gdft_state *states = res->states;
    const int state_cap = res->state_cap;
    memset(res, 0, sizeof(*res));
    res->grad = g_user, res->prop = prop;
    res->states = states, res->state_cap = state_cap;
    float *vec = calloc((size_t)(4 * dof), sizeof(float));
    float *xyz = vec, *next = vec + dof, *g_proj = vec + 2 * dof, *g_cart = vec + 3 * dof;
    /* the job interface takes the geometry and returns the gradient and energy in double */
    double *wide = calloc((size_t)(3 * dof), sizeof(double));
    double *at = wide, *got = wide + dof, *last = wide + 2 * dof;
    float *proj = malloc((size_t)(dof * dof) * sizeof(float));
    for (int i = 0; i < dof; i++)
        at[i] = job->xyz[i], xyz[i] = (float)job->xyz[i];
    if (!job->opt_restart && job->opt_ts == 2 && job->qst_xyz2) {
        /* LST/QST2 synchronous transit: scan t in (0,1) along reactant->product to locate TS guess */
        static const double TS_T[5] = { 0.2, 0.35, 0.5, 0.65, 0.8 };
        double e_best = -1e30, t_best = 0.5;
        double *qpt = malloc((size_t)dof * sizeof(double));
        if (qpt) {
            for (int k = 0; k < 5; k++) {
                const double t = TS_T[k];
                for (int i = 0; i < dof; i++)
                    qpt[i] = (1.0 - t) * job->xyz[i] + t * job->qst_xyz2[i];
                gdft_job qp = *job;
                qp.xyz = qpt;
                gdft_res qr = { 0 };
                if (gdft_job_run(&qp, GDFT_SP, NULL, &qr) == 0 && !qr.scf_unconv && qr.energy > e_best)
                    e_best = qr.energy, t_best = t;
            }
            for (int i = 0; i < dof; i++)
                at[i] = (1.0 - t_best) * job->xyz[i] + t_best * job->qst_xyz2[i], xyz[i] = (float)at[i];
            free(qpt);
        }
    } else if (!job->opt_restart && job->opt_ts == 3 && job->qst_xyz3) {
        for (int i = 0; i < dof; i++)
            at[i] = job->qst_xyz3[i], xyz[i] = (float)at[i];
    }
    mdl_t m = { .bl = job->bl, .natm = natm, .dof = dof };
    gdft_warm warm = { NULL, 0 };
    const float trmax = job->opt_maxstep > 0.0f ? job->opt_maxstep : TRUST_MAX;
    float trust = TRUST0 < trmax ? TRUST0 : trmax, pred = 0.0f, fmax = 1.0f;
    double e_last = 0.0, e_best = 1e30;
    double *at_best = malloc((size_t)dof * sizeof(double));
    int total_scf = 0, converged = 0, nstep = 0, status = 0, update = 0, clamped = 0, done = 0, n_reject = 0;
    const int maxit = job->opt_maxit > 0 ? job->opt_maxit : GDFT_OPT_MAXIT;
    gdft_ckopt *keep = job->ck ? &job->ck->opt : NULL;
    if (job->opt_restart) {
        if (!keep || !keep->at || mdl_load(&m, keep)) {
            status = -1;
        } else {
            for (int i = 0; i < dof; i++)
                at[i] = keep->at[i], xyz[i] = (float)at[i];
            done = keep->nstep, update = keep->update, clamped = keep->clamped;
            trust = keep->trust, pred = keep->pred, fmax = keep->fmax, e_last = keep->e_last;
        }
    } else {
        if (keep)
            gdft_ckopt_free(keep);
        mdl_init(&m, job, xyz, 1);
    }
    if (trust > trmax)
        trust = trmax;
    memcpy(last, at, (size_t)dof * sizeof(double));
    if (at_best)
        memcpy(at_best, at, (size_t)dof * sizeof(double));
    for (nstep = done + 1; !status && nstep <= done + maxit; nstep++) {
        GDFT_SPAN(sp, "drv", "opt_step");
        GDFT_SPAN_ARG(sp, "step", nstep);
        gdft_job pt = *job;
        pt.xyz = at;
        if (nstep > 1 && fmax < TIGHT_FMAX)
            pt.scf_err = TIGHT_ERR;
        const int want_fc = job->opt_calcfc == 2 || (job->opt_calcfc == 1 && nstep == 1);
        double *h_cart = want_fc ? calloc((size_t)(dof * dof), sizeof(double)) : NULL;
        double *dipd = want_fc ? calloc((size_t)(3 * dof), sizeof(double)) : NULL;
        gdft_freq freq_buf = { .hess = h_cart, .dipd = dipd };
        gdft_res one = { .grad = got, .freq = want_fc ? &freq_buf : NULL, .states = states, .state_cap = state_cap, .prop = res->prop };
        if ((want_fc && (!h_cart || !dipd)) || gdft_job_run(&pt, want_fc ? GDFT_FREQ : GDFT_FORCE, &warm, &one) != 0) {
            free(h_cart), free(dipd);
            status = -1;
            break;
        }
        if (one.scf_unconv) { /* no gradient, so the optimization ends at this geometry */
            memcpy(last, at, (size_t)dof * sizeof(double));
            res->energy = one.energy, res->scf_unconv += 1, total_scf += one.iters;
            res->s2 = one.s2, res->s2a = one.s2a;
            if (trace) {
                const gdft_opt_step info = { .step = nstep, .maxstep = job->opt_maxtot > 0 ? job->opt_maxtot : done + maxit, .iters = one.iters, .scf_unconv = 1, .res = &one, .opt_conv = job->opt_conv > 0.0f ? job->opt_conv : 1.0f, .energy = one.energy, .xyz = last };
                trace(ctx, &info);
            }
            break;
        }
        memcpy(last, at, (size_t)dof * sizeof(double));
        for (int i = 0; i < dof; i++)
            g_cart[i] = (float)got[i];
        total_scf += one.iters;
        res->ck_fail += one.ck_fail;
        res->scf_unconv += one.scf_unconv;
        for (int s = 0; s < GDFT_ST_COUNT; s++)
            res->stage_ms[s] += one.stage_ms[s];
        res->energy = one.energy;
        res->s2 = one.s2, res->s2a = one.s2a;
        res->energy_root = one.energy_root;
        res->nmo = one.nmo, res->s_kept = one.s_kept, res->s_dropped = one.s_dropped;
        res->scf_rmsd = one.scf_rmsd, res->scf_etol = one.scf_etol;
        res->n_ex = one.n_ex, res->has_osc = one.has_osc, res->td_unconv = one.td_unconv;
        res->grad_max = one.grad_max;
        /* there is no gradient of a root that did not converge */
        if (one.td_unconv)
            break;
        double value = job->root > 0 ? one.energy_root : one.energy;
        if (job->opt_conical) {
            const int hi = job->root > 1 ? job->root : 1, lo = hi - 1;
            double *glo = calloc((size_t)dof, sizeof(double));
            if (glo) {
                gdft_job jlo = pt;
                jlo.root = lo;
                gdft_res rlo = { .grad = glo, .states = states, .state_cap = state_cap };
                if (gdft_job_run(&jlo, GDFT_FORCE, &warm, &rlo) == 0) {
                    const double elo = lo > 0 ? rlo.energy_root : rlo.energy;
                    const double de_ci = value - elo, ad = fabs(de_ci), sig = 3.5, alp = 0.02;
                    value = 0.5 * (value + elo) + sig * (de_ci * de_ci) / (ad + alp);
                    const double sgn = de_ci >= 0.0 ? 1.0 : -1.0;
                    const double df = sig * sgn * (ad * (ad + 2.0 * alp)) / ((ad + alp) * (ad + alp));
                    for (int i = 0; i < dof; i++) {
                        got[i] = 0.5 * (got[i] + glo[i]) + df * (got[i] - glo[i]);
                        g_cart[i] = (float)got[i];
                    }
                }
                free(glo);
            }
        }
        rigid_proj(natm, xyz, proj);
        matmul(dof, dof, 1, proj, g_cart, g_proj);
        float frms = 0.0f;
        const float de = nstep > 1 ? (float)(value - e_last) : 0.0f, depred = nstep > 1 ? pred : 0.0f;
        if (job->opt_ts) {
            if (nstep > 1 && fabsf(pred) > 1e-5f) {
                const float ratio = (float)(value - e_last) / pred;
                if (ratio < -0.5f || ratio > 2.5f)
                    trust = 0.7f * trust > TRUST_MIN ? 0.7f * trust : TRUST_MIN;
                else if (ratio > 0.5f && ratio < 1.5f && clamped)
                    trust = 1.3f * trust < trmax ? 1.3f * trust : trmax;
            }
        } else if (nstep > 1 && pred < (job->nddo ? -5e-4f : -1e-5f)) {
            const float ratio = (float)(value - e_last) / pred;
            if (ratio < 0.25f)
                trust = 0.5f * trust > TRUST_MIN ? 0.5f * trust : TRUST_MIN;
            else if (ratio > 0.75f && clamped)
                trust = 1.5f * trust < trmax ? 1.5f * trust : trmax;
        }
        const int reject = (!job->opt_ts && nstep > 1 && n_reject < 2 && value > e_best + 5e-3 && at_best != NULL);
        if (reject)
            n_reject++;
        else
            n_reject = 0;
        if (!job->opt_ts && value < e_best) {
            e_best = value;
            if (at_best)
                memcpy(at_best, at, (size_t)dof * sizeof(double));
        }
        if (reject) {
            trust = 0.35f * trust > TRUST_MIN ? 0.35f * trust : TRUST_MIN;
            update = 0;
        }
        e_last = value;
        if (m.ic && gdft_ic_stale(m.ic, m.nq, xyz)) {
            mdl_init(&m, job, xyz, 1);
            update = 0;
        }
        if (want_fc && h_cart) {
            mdl_set_cart_hess(&m, xyz, h_cart);
            update = 0;
        }
        free(h_cart), free(dipd);
        if (reject) {
            for (int i = 0; i < dof; i++)
                next[i] = 0.5f * (xyz[i] + (float)at_best[i]);
            pred = 0.0f;
            clamped = 1;
        } else {
            pred = mdl_step(&m, xyz, g_proj, update, job->opt_ts, trust, next, &clamped);
        }
        update = 1;
        const int nf = m.ic ? m.nq : dof;
        const float *fv = m.ic ? m.pg : g_proj;
        fmax = 0.0f, frms = 0.0f;
        for (int i = 0; i < nf; i++) {
            fmax = fabsf(fv[i]) > fmax ? fabsf(fv[i]) : fmax;
            frms += fv[i] * fv[i] / nf;
        }
        float dmax = 0.0f, drms = 0.0f;
        if (m.ic) {
            for (int i = 0; i < m.nq; i++) {
                dmax = fabsf(m.dq[i]) > dmax ? fabsf(m.dq[i]) : dmax;
                drms += m.dq[i] * m.dq[i] / m.nq;
            }
        } else {
            for (int i = 0; i < dof; i++) {
                const float d = next[i] - xyz[i];
                dmax = fabsf(d) > dmax ? fabsf(d) : dmax;
                drms += d * d / dof;
            }
        }
        const float oc = job->opt_conv > 0.0f ? job->opt_conv : 1.0f;
        converged = fmax < oc * GDFT_OPT_FMAX && sqrtf(frms) < oc * GDFT_OPT_FRMS && dmax < oc * GDFT_OPT_DMAX && sqrtf(drms) < oc * GDFT_OPT_DRMS;
        GDFT_COUNTER("opt_e", value);
        GDFT_COUNTER("opt_fm", (double)fmax);
        GDFT_COUNTER("opt_fr", (double)sqrtf(frms));
        GDFT_COUNTER("opt_dm", (double)dmax);
        GDFT_COUNTER("opt_dr", (double)sqrtf(drms));
        GDFT_COUNTER("opt_tr", (double)trust);
        if (nstep > 1)
            GDFT_COUNTER("opt_de", (double)de);
        GDFT_COUNTER("opt_lam", (double)m.lambda);
        gdft_trc_flush();
        if (trace) {
            const gdft_opt_model model = { .nq = m.nq, .neig = m.neig, .nbx = m.nbx, .crd = m.crd, .q = m.q, .grad = m.g, .dq = m.dq, .hess = m.hess, .eig = m.eig, .bx_cart = m.bx_cart, .bx_int = m.bx_int, .lambda = m.lambda, .trust = trust, .scale = m.scale, .pred = m.pred, .de = de, .depred = depred };
            const gdft_opt_step info = { .step = nstep, .maxstep = job->opt_maxtot > 0 ? job->opt_maxtot : done + maxit, .converged = converged, .model = &model, .res = &one, .iters = one.iters, .scf_unconv = one.scf_unconv, .energy = res->energy, .energy_root = res->energy_root, .n_ex = one.n_ex, .has_osc = one.has_osc, .states = states, .fmax = fmax, .frms = sqrtf(frms), .dmax = dmax, .drms = sqrtf(drms), .xyz = last, .grad = got, .opt_conv = oc };
            trace(ctx, &info);
        }
        /* the double geometry accumulates the steps, so rounding does not build up over an optimization */
        if (!converged)
            for (int i = 0; i < dof; i++)
                at[i] += (double)(next[i] - xyz[i]), xyz[i] = (float)at[i];
        if (keep) {
            if (mdl_store(&m, at, keep)) {
                res->ck_fail++;
            } else {
                keep->nstep = nstep, keep->converged = converged, keep->update = update, keep->clamped = clamped;
                keep->trust = trust, keep->pred = pred, keep->fmax = fmax, keep->e_last = e_last;
            }
            gdft_ck_write(job, res);
        }
        if (converged)
            break;
    }
    free(at_best);
    memcpy(xyz_out, last, (size_t)dof * sizeof(double));
    if (g_user)
        memcpy(g_user, got, (size_t)dof * sizeof(double));
    res->steps = nstep > done + maxit ? done + maxit : nstep;
    res->converged = converged;
    res->iters = total_scf;
    mdl_free(&m);
    free(vec), free(wide), free(proj), free(warm.dens);
    return status;
}
