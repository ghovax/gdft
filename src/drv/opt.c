/* Quasi-Newton minimization on analytic gradients in redundant internal coordinates, with state and algebra in
 * single precision. Rational-function steps under a trust radius, congruence H0 preconditioning, Powell-damped BFGS /
 * Bofill updates, Farkas-Schlegel GDIIS, 1D cubic Hermite overshoot recovery, and iterative back-transformation.
 * Cartesians with the rigid motions projected out replace the internals when those do not span every vibration. */
#include "../../include/gdft/gdft_contract.h"
#include "gdft_hint.h"
#include "../../include/gdft/gdft_linalg.h"
#include "../../include/gdft/gdft_trc.h"
#include "gdft_arena.h"
#include "ic.h"
#include "priv.h"

enum { BXF_ITERS = 30, OPT_DIIS_MAX = 6 };

static const float RANK_CUT = 1e-5f; /* relative eigenvalue cut of the pseudo-inverses */
static const float POWELL_C = 0.2f; /* Powell BFGS curvature damping factor */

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
        const float *restrict v = a + (size_t)k * (size_t)n;
        const float invw = 1.0f / w[k];
        for (int i = 0; i < n; i++) {
            const float vi = v[i] * invw;
            float *restrict row = out + (size_t)i * (size_t)n;
GDFT_SIMD_GCC(omp simd)
            for (int j = 0; j < n; j++)
                row[j] += vi * v[j];
        }
    }
    return rank;
}

/* c (m, p) = a (m, k) b (k, p) */
static void matmul(int m, int k, int p, const float *restrict a, const float *restrict b, float *restrict c) {
    for (int i = 0; i < m; i++) {
        float *restrict row = c + (size_t)i * (size_t)p;
        memset(row, 0, (size_t)p * sizeof(float));
        for (int l = 0; l < k; l++) {
            const float v = a[(size_t)i * (size_t)k + l];
            const float *restrict br = b + (size_t)l * (size_t)p;
GDFT_SIMD_GCC(omp simd)
            for (int j = 0; j < p; j++)
                row[j] += v * br[j];
        }
    }
}

/* Projector (3 natm, 3 natm) onto the motions that are neither translations nor rotations; returns their number. */
static int rigid_proj(int natm, const float *x, float *proj) {
    const int dof = 3 * natm;
    const gdft_mark amark = gdft_arena_mark();
    float *modes = gdft_take_zeros((size_t)(6 * dof) * sizeof(float));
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
    gdft_arena_free(amark);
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
    float *diis_q, *diis_g;
    int diis_n, n_bfgs;
} mdl_t;

static void mdl_free(mdl_t *m) {
    free(m->ic), free(m->hess), free(m->q), free(m->q_prev), free(m->g), free(m->g_prev), free(m->pg);
    free(m->crd), free(m->dq), free(m->eig), free(m->diis_q), free(m->diis_g);
    m->ic = NULL, m->hess = m->q = m->q_prev = m->g = m->g_prev = m->pg = NULL;
    m->crd = NULL, m->dq = m->eig = m->diis_q = m->diis_g = NULL;
    m->diis_n = 0, m->n_bfgs = 0;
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
    m->diis_q = calloc((size_t)OPT_DIIS_MAX * nq, sizeof(float));
    m->diis_g = calloc((size_t)OPT_DIIS_MAX * nq, sizeof(float));
    m->diis_n = 0, m->n_bfgs = 0;
    if (!m->crd || !m->dq || !m->eig || !m->diis_q || !m->diis_g)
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
    const gdft_mark amark = gdft_arena_mark();
    float *gram = gdft_take_zeros((size_t)(dof * dof) * sizeof(float)), *w = gdft_take((size_t)dof * sizeof(float));
    for (int p = 0; p < nq; p++)
        for (int i = 0; i < dof; i++) {
            const float v = b[p * dof + i];
            if (v == 0.0f)
                continue;
            for (int j = 0; j < dof; j++)
                gram[i * dof + j] += v * b[p * dof + j];
        }
    const int rank = pinv_sym(m->bl, dof, gram, w, gi);
    gdft_arena_free(amark);
    return rank;
}

static void mdl_init(mdl_t *m, const gdft_job *job, const float *x, int internals) {
    GDFT_SPAN_FN("drv");
    mdl_free(m);
    const int natm = m->natm, dof = m->dof;
    const gdft_mark amark = gdft_arena_mark();
    float *proj = gdft_take((size_t)(dof * dof) * sizeof(float));
    const int nvib = rigid_proj(natm, x, proj);
    gdft_arena_free(amark);
    m->nq = internals && natm > 1 ? gdft_ic_init(natm, job->z, x, &m->ic) : 0;
    if (m->nq) {
        const gdft_mark bmark = gdft_arena_mark();
        float *q = gdft_take((size_t)m->nq * sizeof(float)), *b = gdft_take((size_t)m->nq * (size_t)dof * sizeof(float));
        float *gi = gdft_take((size_t)(dof * dof) * sizeof(float));
        if (bmat_pinv(m, x, q, b, gi) < nvib)
            m->nq = 0;
        gdft_arena_free(bmark);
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
        m->hess[i * nq + i] = m->ic ? gdft_ic_fc(&m->ic[i]) : 1.0f;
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

/* Congruence per-mode H0 secant preconditioning (D^{1/2} H0 D^{1/2}) with Oren-Luenberger fallback and Powell-damped BFGS. */
static void bfgs(mdl_t *m, float w_upd, int scale_h0) {
    if (w_upd <= 0.0f)
        return;
    const int nq = m->nq;
    const gdft_mark amark = gdft_arena_mark();
    float *s = gdft_take_zeros((size_t)(3 * nq) * sizeof(float)), *y = s + nq, *hs = y + nq;
    q_diff(m, m->q, m->q_prev, s);
    float ys = 0.0f, shs = 0.0f;
    for (int i = 0; i < nq; i++)
        y[i] = m->g[i] - m->g_prev[i];
    matmul(nq, nq, 1, m->hess, s, hs);
    for (int i = 0; i < nq; i++)
        ys += y[i] * s[i], shs += s[i] * hs[i];
    if (shs > 1e-12f) {
        if (scale_h0 && ys > 1e-10f) {
            float yy = 0.0f, ss = 0.0f;
            for (int i = 0; i < nq; i++)
                yy += y[i] * y[i], ss += s[i] * s[i];
            const float lo = m->ic ? 0.5f : 0.1f, hi = m->ic ? 2.0f : 10.0f;
            float gam = yy / ys;
            gam = gam < lo ? lo : (gam > hi ? hi : gam);
            const float raw_iso = gam * ys / shs;
            const float iso = raw_iso < lo ? lo : (raw_iso > hi ? hi : raw_iso);
            float *d = gdft_take((size_t)nq * sizeof(float));
            const float s_cut = 1e-3f * sqrtf(ss + 1e-20f);
            for (int i = 0; i < nq; i++) {
                float di = iso;
                const float hii = m->hess[i * nq + i];
                if (fabsf(s[i]) > s_cut && s[i] * y[i] > 1e-8f && hii > 1e-6f) {
                    float ri = y[i] / (s[i] * hii);
                    ri = ri < lo ? lo : (ri > hi ? hi : ri);
                    di = ri;
                }
                d[i] = sqrtf(di > 0.1f ? di : 0.1f);
            }
            for (int i = 0; i < nq; i++)
                for (int j = 0; j < nq; j++)
                    m->hess[i * nq + j] *= d[i] * d[j];
            matmul(nq, nq, 1, m->hess, s, hs);
            shs = 0.0f;
            for (int i = 0; i < nq; i++)
                shs += s[i] * hs[i];
        }
        /* Powell damping preserves positive definiteness under anharmonicity or SCF gradient noise */
        if (ys < POWELL_C * shs) {
            const float th = (1.0f - POWELL_C) * shs / (shs - ys);
            ys = 0.0f;
            for (int i = 0; i < nq; i++) {
                y[i] = th * y[i] + (1.0f - th) * hs[i];
                ys += y[i] * s[i];
            }
        }
        if (ys > 1e-12f) {
            for (int i = 0; i < nq; i++)
                for (int j = 0; j < nq; j++)
                    m->hess[i * nq + j] += w_upd * (y[i] * y[j] / ys - hs[i] * hs[j] / shs);
            m->n_bfgs++;
        }
    }
    gdft_arena_free(amark);
}

/* Damped Bofill (MS + PSB blend) Hessian update for saddle-point optimization. */
static void bofill(mdl_t *m, float w_upd) {
    if (w_upd <= 0.0f)
        return;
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
                h[r * nq + c] += w_upd * (inv_js * jr * jp[c] + c_psb * (jr * sp[c] + sr * jp[c]) - c_ss * sr * sp[c]);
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
    const gdft_mark amark = gdft_arena_mark();
    float *q = gdft_take((size_t)(3 * nq) * sizeof(float)), *tgt = q + nq, *res = tgt + nq;
    float *b = gdft_take((size_t)nq * (size_t)dof * sizeof(float)), *gi = gdft_take((size_t)(dof * dof) * sizeof(float));
    float *work = gdft_take((size_t)(3 * dof) * sizeof(float)), *bt = work, *dx = work + dof, *h0 = work + 2 * dof;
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
    gdft_arena_free(amark);
}

/* Farkas-Schlegel GDIIS step in internal coordinates; returns 0 on valid downhill step. */
static int gdiis_step(const mdl_t *m, const float *pg, const float *curv, float *s_out) {
    const int nd = m->diis_n, nq = m->nq, sz = nd + 1;
    if (nd < 2 || nd > OPT_DIIS_MAX || !m->diis_q || !m->diis_g)
        return -1;
    float a[(OPT_DIIS_MAX + 1) * (OPT_DIIS_MAX + 1)], rhs[OPT_DIIS_MAX + 1];
    memset(a, 0, sizeof(a));
    memset(rhs, 0, sizeof(rhs));
    for (int i = 0; i < nd; i++) {
        const float *gi = m->diis_g + (size_t)i * (size_t)nq;
        for (int j = i; j < nd; j++) {
            const float *gj = m->diis_g + (size_t)j * (size_t)nq;
            float dot = 0.0f;
            for (int k = 0; k < nq; k++)
                dot += gi[k] * gj[k];
            a[i * sz + j] = a[j * sz + i] = dot;
        }
        a[i * sz + i] += 1e-10f + 1e-8f * fabsf(a[i * sz + i]);
        a[i * sz + nd] = a[nd * sz + i] = -1.0f;
    }
    rhs[nd] = -1.0f;
    for (int col = 0; col < sz; col++) {
        int piv = col;
        float best = fabsf(a[col * sz + col]);
        for (int r = col + 1; r < sz; r++)
            if (fabsf(a[r * sz + col]) > best)
                best = fabsf(a[r * sz + col]), piv = r;
        if (best < 1e-10f)
            return -1;
        if (piv != col) {
            for (int k = col; k < sz; k++) {
                const float t = a[col * sz + k];
                a[col * sz + k] = a[piv * sz + k], a[piv * sz + k] = t;
            }
            const float tr = rhs[col];
            rhs[col] = rhs[piv], rhs[piv] = tr;
        }
        const float inv = 1.0f / a[col * sz + col];
        for (int r = col + 1; r < sz; r++) {
            const float f = a[r * sz + col] * inv;
            for (int k = col; k < sz; k++)
                a[r * sz + k] -= f * a[col * sz + k];
            rhs[r] -= f * rhs[col];
        }
    }
    for (int r = sz - 1; r >= 0; r--) {
        float sum = rhs[r];
        for (int k = r + 1; k < sz; k++)
            sum -= a[r * sz + k] * rhs[k];
        rhs[r] = sum / a[r * sz + r];
    }
    for (int i = 0; i < nd; i++)
        if (!isfinite(rhs[i]) || fabsf(rhs[i]) > 10.0f)
            return -1;
    const gdft_mark amark = gdft_arena_mark();
    float *dq = gdft_take((size_t)nq * sizeof(float));
    float *qi = gdft_take_zeros((size_t)nq * sizeof(float)), *gi = gdft_take_zeros((size_t)nq * sizeof(float));
    for (int i = 0; i < nd; i++) {
        q_diff(m, m->diis_q + (size_t)i * (size_t)nq, m->q, dq);
        const float *gptr = m->diis_g + (size_t)i * (size_t)nq;
        for (int k = 0; k < nq; k++)
            qi[k] += rhs[i] * dq[k], gi[k] += rhs[i] * gptr[k];
    }
    float *ht = gdft_take((size_t)nq * (size_t)nq * sizeof(float)), *ew = gdft_take((size_t)nq * sizeof(float));
    memcpy(ht, curv, (size_t)nq * (size_t)nq * sizeof(float));
    gdft_symz(nq, ht, 0.5f, 1.0f, 0, ht, 1);
    float down = 0.0f;
    if (!gdft_eigh_f32(m->bl, nq, ht, ew)) {
        memset(s_out, 0, (size_t)nq * sizeof(float));
        for (int k = 0; k < nq; k++) {
            if (ew[k] <= 1e-3f)
                continue;
            const float *vk = ht + (size_t)k * (size_t)nq;
            float dot = 0.0f;
            for (int i = 0; i < nq; i++)
                dot += vk[i] * gi[i];
            const float c = dot / ew[k];
            for (int i = 0; i < nq; i++)
                s_out[i] -= c * vk[i];
        }
        for (int k = 0; k < nq; k++)
            s_out[k] += qi[k], down += s_out[k] * pg[k];
    } else {
        down = 1.0f;
    }
    gdft_arena_free(amark);
    return down < 0.0f ? 0 : -1;
}

/* One rational-function step from x with Cartesian gradient gx: writes the new Cartesians and returns the energy
 * change the quadratic model predicts. */
static float mdl_step(mdl_t *m, const float *x, const float *gx, int update, float w_upd, int ts, float trust,
    float gdiis_gmax, float *next, int *clamped) {
    GDFT_SPAN_FN("drv");
    const int dof = m->dof, nq = m->nq, na = nq + 1;
    const gdft_mark amark = gdft_arena_mark();
    float *b = gdft_take((size_t)nq * (size_t)dof * sizeof(float)), *gi = gdft_take((size_t)(dof * dof) * sizeof(float));
    float *bgi = gdft_take((size_t)nq * (size_t)dof * sizeof(float));
    float *proj = gdft_take((size_t)nq * (size_t)nq * sizeof(float)), *tmp = gdft_take((size_t)nq * (size_t)nq * sizeof(float));
    float *curv = gdft_take((size_t)nq * (size_t)nq * sizeof(float)), *aug = gdft_take((size_t)na * (size_t)na * sizeof(float));
    float *vec = gdft_take((size_t)(5 * na) * sizeof(float));
    float *w = vec, *pg = vec + na, *s = vec + 2 * na, *hs = vec + 3 * na, *s_diis = vec + 4 * na;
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
            bofill(m, w_upd);
        else
            bfgs(m, w_upd, m->n_bfgs == 0);
    }
    matmul(nq, nq, nq, proj, m->hess, tmp);
    matmul(nq, nq, nq, tmp, proj, curv);
    float rank = 0.0f;
    for (int i = 0; i < nq; i++)
        rank += proj[i * nq + i];
    memcpy(tmp, curv, (size_t)nq * (size_t)nq * sizeof(float));
    mdl_spectrum(m, tmp, w, (int)lroundf(rank));
    float eig_peak = 0.0f;
    for (int i = 0; i < m->neig; i++)
        eig_peak = fabsf(m->eig[i]) > eig_peak ? fabsf(m->eig[i]) : eig_peak;
    const float fill_curv = eig_peak > 0.25f ? 2.0f * eig_peak : 0.5f;
    for (int i = 0; i < nq; i++)
        for (int j = 0; j < nq; j++)
            curv[i * nq + j] += fill_curv * ((i == j ? 1.0f : 0.0f) - proj[i * nq + j]);
    matmul(nq, nq, 1, proj, m->g, pg);
    memcpy(m->pg, pg, (size_t)nq * sizeof(float));
    if (ts && nq > 1) {
        gdft_symz(nq, curv, 0.5f, 1.0f, 0, curv, 1);
        float *eval = gdft_take((size_t)nq * sizeof(float)), *gv = gdft_take((size_t)nq * sizeof(float));
        float *sk = gdft_take_zeros((size_t)nq * sizeof(float)), *aug_m = gdft_take_zeros((size_t)(nq * nq) * sizeof(float));
        if (!gdft_eigh_f32(m->bl, nq, curv, eval)) {
            for (int k = 0; k < nq; k++) {
                float dot = 0.0f;
                for (int i = 0; i < nq; i++)
                    dot += curv[k * nq + i] * pg[i];
                gv[k] = dot;
            }
            /* mode 0: maximize */
            const float mu_p = 0.5f * (eval[0] + sqrtf(eval[0] * eval[0] + 4.0f * gv[0] * gv[0]));
            const float denom_p = mu_p - eval[0];
            sk[0] = denom_p > 1e-6f * (1.0f + fabsf(eval[0])) ? gv[0] / denom_p : (eval[0] < 0.0f ? -gv[0] / eval[0] : gv[0] / 0.1f);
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
    if (!ts && down > 0.0f)
        for (int i = 0; i < nq; i++)
            s[i] = -s[i];
    float pg_max = 0.0f;
    for (int i = 0; i < nq; i++)
        pg_max = fabsf(pg[i]) > pg_max ? fabsf(pg[i]) : pg_max;
    /* Blend Farkas-Schlegel GDIIS when in the quadratic basin */
    if (!ts && m->diis_n >= 3 && pg_max < gdiis_gmax && gdiis_step(m, pg, curv, hs) == 0) {
        matmul(nq, nq, 1, proj, hs, s_diis);
        float d_down = 0.0f, sd2 = 0.0f, sr2 = 0.0f;
        for (int i = 0; i < nq; i++)
            d_down += s_diis[i] * pg[i], sd2 += s_diis[i] * s_diis[i], sr2 += s[i] * s[i];
        if (d_down < 0.0f && sd2 <= 2.0f * sr2 + 1e-8f) {
            const float wd = 0.5f + 0.5f * (1.0f - pg_max / gdiis_gmax);
            for (int i = 0; i < nq; i++)
                s[i] = (1.0f - wd) * s[i] + wd * s_diis[i];
        }
    }
    if (!ts && m->diis_q && m->diis_g && pg_max < gdiis_gmax) {
        if (m->diis_n == OPT_DIIS_MAX) {
            memmove(m->diis_q, m->diis_q + nq, (size_t)(OPT_DIIS_MAX - 1) * (size_t)nq * sizeof(float));
            memmove(m->diis_g, m->diis_g + nq, (size_t)(OPT_DIIS_MAX - 1) * (size_t)nq * sizeof(float));
            m->diis_n--;
        }
        memcpy(m->diis_q + (size_t)m->diis_n * (size_t)nq, m->q, (size_t)nq * sizeof(float));
        memcpy(m->diis_g + (size_t)m->diis_n * (size_t)nq, pg, (size_t)nq * sizeof(float));
        m->diis_n++;
    }
    len = 0.0f;
    for (int i = 0; i < nq; i++)
        len += s[i] * s[i];
    len = sqrtf(len);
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
    gdft_arena_free(amark);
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
    const float oc = job->opt_conv > 0.0f ? job->opt_conv : 1.0f;
    const float trmin = oc * GDFT_OPT_DMAX;
    const float tight_fmax = 4.0f * oc * GDFT_OPT_FMAX;
    const float tight_err = 0.1f * oc * GDFT_OPT_FMAX;
    const float gdiis_gmax = 10.0f * oc * GDFT_OPT_FMAX;
    const float trmax_auto = 0.35f * sqrtf((float)dof / 3.0f);
    const float trmax = job->opt_maxstep > 0.0f ? job->opt_maxstep : (trmax_auto < 0.8f ? 0.8f : (trmax_auto > 1.2f ? 1.2f : trmax_auto));
    const float tr0 = 0.3f * sqrtf((float)dof / 9.0f);
    float trust = (tr0 < 0.3f ? 0.3f : (tr0 > 0.5f ? 0.5f : tr0));
    if (trust > trmax)
        trust = trmax;
    float pred = 0.0f, fmax = 1.0f;
    double e_last = 0.0, e_best = 1e30;
    double *at_best = malloc((size_t)dof * sizeof(double));
    float *g_best = calloc((size_t)dof, sizeof(float));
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
        if (nstep > 1 && fmax < tight_fmax && (pt.scf_err == 0.0 || pt.scf_err > (double)tight_err))
            pt.scf_err = (double)tight_err;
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
        float frms = 0.0f, w_upd = 1.0f;
        const float de = nstep > 1 ? (float)(value - e_last) : 0.0f, depred = nstep > 1 ? pred : 0.0f;
        const float pred_floor = 0.05f * fmax * trmin;
        if (job->opt_ts) {
            if (nstep > 1 && fabsf(pred) > pred_floor) {
                const float ratio = (float)(value - e_last) / pred;
                if (ratio < -0.5f || ratio > 2.5f) {
                    trust = 0.7f * trust > trmin ? 0.7f * trust : trmin;
                    w_upd = 0.5f;
                } else if (ratio > 0.5f && ratio < 1.5f && clamped) {
                    trust = 1.3f * trust < trmax ? 1.3f * trust : trmax;
                }
            }
        } else if (nstep > 1 && pred < -pred_floor) {
            const float ratio = (float)(value - e_last) / pred;
            if (ratio < 0.0f) {
                trust = 0.35f * trust > trmin ? 0.35f * trust : trmin;
            } else if (ratio < 0.25f) {
                trust = 0.5f * trust > trmin ? 0.5f * trust : trmin;
            } else if (ratio > 0.75f && clamped) {
                trust = 1.5f * trust < trmax ? 1.5f * trust : trmax;
            }
        }
        const double reject_tol = (double)fmaxf(1e-3f, 0.25f * fabsf(pred));
        const int reject = (!job->opt_ts && nstep > 1 && n_reject < 2 && value > e_best + reject_tol && at_best != NULL);
        if (reject)
            n_reject++;
        else
            n_reject = 0;
        if (!job->opt_ts && value < e_best) {
            e_best = value;
            if (at_best)
                memcpy(at_best, at, (size_t)dof * sizeof(double));
            if (g_best)
                memcpy(g_best, g_proj, (size_t)dof * sizeof(float));
        }
        if (reject) {
            trust = 0.35f * trust > trmin ? 0.35f * trust : trmin;
            update = 0;
            m.diis_n = 0;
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
            /* 1D cubic Hermite overshoot interpolation between best and current geometry */
            float alpha = 0.5f;
            if (g_best) {
                float g0 = 0.0f, g1 = 0.0f;
                for (int i = 0; i < dof; i++) {
                    const float dx = xyz[i] - (float)at_best[i];
                    g0 += g_best[i] * dx, g1 += g_proj[i] * dx;
                }
                const float df = (float)(value - e_best);
                const float d1 = g0 + g1 - 3.0f * df;
                const float disc = d1 * d1 - g0 * g1;
                const float d2 = sqrtf(disc > 0.0f ? disc : 0.0f);
                const float den = g1 - g0 + 2.0f * d2;
                if (fabsf(den) > 1e-10f) {
                    const float a_cub = 1.0f - (g1 + d2 - d1) / den;
                    if (isfinite(a_cub))
                        alpha = a_cub < 0.1f ? 0.1f : (a_cub > 0.75f ? 0.75f : a_cub);
                }
            }
            for (int i = 0; i < dof; i++)
                next[i] = (float)at_best[i] + alpha * (xyz[i] - (float)at_best[i]);
            pred = 0.0f;
            clamped = 1;
        } else {
            pred = mdl_step(&m, xyz, g_proj, update, w_upd, job->opt_ts, trust, gdiis_gmax, next, &clamped);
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
    free(at_best), free(g_best);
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
