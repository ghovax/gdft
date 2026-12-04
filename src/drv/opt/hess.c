#include "priv.h"

static const float RANK_CUT = 1e-5f; /* relative eigenvalue cut of the pseudo-inverses */
static const float POWELL_C = 0.2f; /* Powell BFGS curvature damping factor */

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
void opt_matmul(int m, int k, int p, const float *restrict a, const float *restrict b, float *restrict c) {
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
int opt_rigid_proj(int natm, const float *x, float *proj) {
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

int bmat_pinv(const mdl_t *m, const float *x, float *q, float *b, float *gi) {
    const int dof = m->dof, nq = m->nq;
    if (!m->ic) {
        memcpy(q, x, (size_t)dof * sizeof(float));
        const int rank = opt_rigid_proj(m->natm, x, b);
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
    opt_matmul(nq, nq, 1, m->hess, s, hs);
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
            opt_matmul(nq, nq, 1, m->hess, s, hs);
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
    opt_matmul(nq, nq, 1, m->hess, s, hs);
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

void mdl_set_cart_hess(mdl_t *m, const float *x, const double *h_cart) {
    const int dof = m->dof, nq = m->nq;
    const gdft_mark amark = gdft_arena_mark();
    float *b = gdft_take((size_t)nq * (size_t)dof * sizeof(float)), *gi = gdft_take((size_t)(dof * dof) * sizeof(float));
    float *bgi = gdft_take((size_t)nq * (size_t)dof * sizeof(float)), *hc = gdft_take((size_t)(dof * dof) * sizeof(float));
    float *tmp = gdft_take((size_t)nq * (size_t)dof * sizeof(float)), *q = gdft_take((size_t)nq * sizeof(float));
    {
        bmat_pinv(m, x, q, b, gi);
        opt_matmul(nq, dof, dof, b, gi, bgi);
        for (int i = 0; i < dof * dof; i++)
            hc[i] = (float)h_cart[i];
        m->bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nq, dof, dof, 1.0f, bgi, dof, hc, dof, 0.0f, tmp, dof);
        m->bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nq, nq, dof, 1.0f, tmp, dof, bgi, dof, 0.0f, m->hess, nq);
        gdft_symz(nq, m->hess, 0.5f, 1.0f, 0, m->hess, 1);
    }
    gdft_arena_free(amark);
}

float rms_of(const float *v, int n) {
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
        opt_matmul(dof, dof, 1, gi, bt, dx);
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
float mdl_step(mdl_t *m, const float *x, const float *gx, int update, float w_upd, int ts, float trust,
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
    opt_matmul(nq, dof, dof, b, gi, bgi);
    opt_matmul(nq, dof, 1, bgi, gx, m->g);
    for (int i = 0; i < nq; i++)
        for (int j = 0; j < nq; j++) {
            float tot = 0.0f;
            for (int k = 0; k < dof; k++)
                tot += bgi[i * dof + k] * b[j * dof + k];
            proj[i * nq + j] = tot;
        }
    if (update) {
        const int use_bofill = m->hess_upd == 2 ? 1 : (m->hess_upd == 1 ? 0 : ts);
        if (use_bofill)
            bofill(m, w_upd);
        else
            bfgs(m, w_upd, m->n_bfgs == 0);
    }
    opt_matmul(nq, nq, nq, proj, m->hess, tmp);
    opt_matmul(nq, nq, nq, tmp, proj, curv);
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
    opt_matmul(nq, nq, 1, proj, m->g, pg);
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
    opt_matmul(nq, nq, 1, proj, hs, s);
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
        opt_matmul(nq, nq, 1, proj, hs, s_diis);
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
    opt_matmul(nq, nq, 1, curv, s, hs);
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
