#include "priv.h"

static const double RANK_CUT = 1e-5; /* relative eigenvalue cut of the pseudo-inverses */
static const double POWELL_C = 0.2; /* Powell BFGS curvature damping factor */

static int pinv_sym(const gdft_blas *bl, int n, double *a, double *w, double *out) {
    if (gdft_eigh(bl, n, a, w))
        return -1;
    double peak = 0.0;
    for (int k = 0; k < n; k++)
        peak = fabs(w[k]) > peak ? fabs(w[k]) : peak;
    memset(out, 0, (size_t)n * (size_t)n * sizeof(double));
    int rank = 0;
    for (int k = 0; k < n; k++) {
        if (!(fabs(w[k]) > RANK_CUT * peak))
            continue;
        rank++;
        const double *restrict v = a + (size_t)k * (size_t)n;
        const double invw = 1.0 / w[k];
        for (int i = 0; i < n; i++) {
            const double vi = v[i] * invw;
            double *restrict row = out + (size_t)i * (size_t)n;
            GDFT_SIMD_GCC(omp simd)
            for (int j = 0; j < n; j++)
                row[j] += vi * v[j];
        }
    }
    return rank;
}

/* c (m, p) = a (m, k) b (k, p) */
void opt_matmul(int m, int k, int p, const double *restrict a, const double *restrict b, double *restrict c) {
    for (int i = 0; i < m; i++) {
        double *restrict row = c + (size_t)i * (size_t)p;
        memset(row, 0, (size_t)p * sizeof(double));
        for (int l = 0; l < k; l++) {
            const double v = a[(size_t)i * (size_t)k + l];
            const double *restrict br = b + (size_t)l * (size_t)p;
            GDFT_SIMD_GCC(omp simd)
            for (int j = 0; j < p; j++)
                row[j] += v * br[j];
        }
    }
}

/* Projector (3 natm, 3 natm) onto the motions that are neither translations nor rotations; returns their number. */
int opt_rigid_proj(int natm, const double *x, double *proj) {
    const int dof = 3 * natm;
    const gdft_mark amark = gdft_arena_mark();
    double *modes = gdft_take_zeros((size_t)(6 * dof) * sizeof(double));
    double ctr[3] = { 0.0, 0.0, 0.0 };
    for (int a = 0; a < natm; a++)
        for (int k = 0; k < 3; k++)
            ctr[k] += x[3 * a + k] / natm;
    int rank = 0;
    for (int m = 0; m < 6; m++) {
        double *v = modes + rank * dof;
        memset(v, 0, (size_t)dof * sizeof(double));
        for (int a = 0; a < natm; a++) {
            if (m < 3) {
                v[3 * a + m] = 1.0;
                continue;
            }
            const int i = (m - 2) % 3, j = (m - 1) % 3;
            v[3 * a + i] = -(x[3 * a + j] - ctr[j]);
            v[3 * a + j] = x[3 * a + i] - ctr[i];
        }
        for (int p = 0; p < rank; p++) {
            double over = 0.0;
            for (int i = 0; i < dof; i++)
                over += v[i] * modes[p * dof + i];
            for (int i = 0; i < dof; i++)
                v[i] -= over * modes[p * dof + i];
        }
        double len = 0.0;
        for (int i = 0; i < dof; i++)
            len += v[i] * v[i];
        if (len < 1e-8)
            continue;
        for (int i = 0; i < dof; i++)
            v[i] /= sqrt(len);
        rank++;
    }
    for (int i = 0; i < dof; i++)
        for (int j = 0; j < dof; j++) {
            double tot = i == j ? 1.0 : 0.0;
            for (int p = 0; p < rank; p++)
                tot -= modes[p * dof + i] * modes[p * dof + j];
            proj[i * dof + j] = tot;
        }
    gdft_arena_free(amark);
    return dof - rank;
}

int bmat_pinv(const mdl_t *m, const double *x, double *q, double *b, double *gi) {
    const int dof = m->dof, nq = m->nq;
    if (!m->ic) {
        memcpy(q, x, (size_t)dof * sizeof(double));
        const int rank = opt_rigid_proj(m->natm, x, b);
        memcpy(gi, b, (size_t)(dof * dof) * sizeof(double));
        return rank;
    }
    gdft_ic_bmat_tric(m->ic, &m->tric, nq, m->natm, x, q, b);
    const gdft_mark amark = gdft_arena_mark();
    double *gram = gdft_take_zeros((size_t)(dof * dof) * sizeof(double)), *w = gdft_take((size_t)dof * sizeof(double));
    for (int p = 0; p < nq; p++)
        for (int i = 0; i < dof; i++) {
            const double v = b[p * dof + i];
            if (v == 0.0)
                continue;
            for (int j = 0; j < dof; j++)
                gram[i * dof + j] += v * b[p * dof + j];
        }
    const int rank = pinv_sym(m->bl, dof, gram, w, gi);
    gdft_arena_free(amark);
    return rank;
}

static void q_diff(const mdl_t *m, const double *a, const double *b, double *d) {
    if (m->ic) {
        gdft_ic_dq(m->ic, m->nq, a, b, d);
        return;
    }
    for (int i = 0; i < m->nq; i++)
        d[i] = a[i] - b[i];
}

/* Congruence per-mode H0 secant preconditioning (D^{1/2} H0 D^{1/2}) with Oren-Luenberger fallback and Powell-damped BFGS. */
static void bfgs(mdl_t *m, double w_upd, int scale_h0) {
    if (w_upd <= 0.0)
        return;
    const int nq = m->nq;
    const gdft_mark amark = gdft_arena_mark();
    double *s = gdft_take_zeros((size_t)(3 * nq) * sizeof(double)), *y = s + nq, *hs = y + nq;
    q_diff(m, m->q, m->q_prev, s);
    double ys = 0.0, shs = 0.0;
    for (int i = 0; i < nq; i++)
        y[i] = m->g[i] - m->g_prev[i];
    opt_matmul(nq, nq, 1, m->hess, s, hs);
    for (int i = 0; i < nq; i++)
        ys += y[i] * s[i], shs += s[i] * hs[i];
    if (shs > 1e-12) {
        if (scale_h0 && ys > 1e-10) {
            double yy = 0.0, ss = 0.0;
            for (int i = 0; i < nq; i++)
                yy += y[i] * y[i], ss += s[i] * s[i];
            const double lo = m->ic ? 0.5 : 0.1, hi = m->ic ? 2.0 : 10.0;
            double gam = yy / ys;
            gam = gam < lo ? lo : (gam > hi ? hi : gam);
            const double raw_iso = gam * ys / shs;
            const double iso = raw_iso < lo ? lo : (raw_iso > hi ? hi : raw_iso);
            double *d = gdft_take((size_t)nq * sizeof(double));
            const double s_cut = 1e-3 * sqrt(ss + 1e-20);
            for (int i = 0; i < nq; i++) {
                double di = iso;
                const double hii = m->hess[i * nq + i];
                if (fabs(s[i]) > s_cut && s[i] * y[i] > 1e-8 && hii > 1e-6) {
                    double ri = y[i] / (s[i] * hii);
                    ri = ri < lo ? lo : (ri > hi ? hi : ri);
                    di = ri;
                }
                d[i] = sqrt(di > 0.1 ? di : 0.1);
            }
            for (int i = 0; i < nq; i++)
                for (int j = 0; j < nq; j++)
                    m->hess[i * nq + j] *= d[i] * d[j];
            opt_matmul(nq, nq, 1, m->hess, s, hs);
            shs = 0.0;
            for (int i = 0; i < nq; i++)
                shs += s[i] * hs[i];
        }
        /* Powell damping preserves positive definiteness under anharmonicity or SCF gradient noise */
        if (ys < POWELL_C * shs) {
            const double th = (1.0 - POWELL_C) * shs / (shs - ys);
            ys = 0.0;
            for (int i = 0; i < nq; i++) {
                y[i] = th * y[i] + (1.0 - th) * hs[i];
                ys += y[i] * s[i];
            }
        }
        if (ys > 1e-12) {
            for (int i = 0; i < nq; i++)
                for (int j = 0; j < nq; j++)
                    m->hess[i * nq + j] += w_upd * (y[i] * y[j] / ys - hs[i] * hs[j] / shs);
            m->n_bfgs++;
        }
    }
    gdft_arena_free(amark);
}

/* Damped Bofill (MS + PSB blend) Hessian update for saddle-point optimization. */
static void bofill(mdl_t *m, double w_upd) {
    if (w_upd <= 0.0)
        return;
    const int nq = m->nq;
    const gdft_mark amark = gdft_arena_mark();
    double *s = gdft_take((size_t)(4 * nq) * sizeof(double)), *y = s + nq, *hs = y + nq, *j = hs + nq;
    q_diff(m, m->q, m->q_prev, s);
    double ss = 0.0, jj = 0.0, js = 0.0;
    for (int i = 0; i < nq; i++)
        y[i] = m->g[i] - m->g_prev[i];
    opt_matmul(nq, nq, 1, m->hess, s, hs);
    for (int i = 0; i < nq; i++) {
        j[i] = y[i] - hs[i];
        ss += s[i] * s[i];
        jj += j[i] * j[i];
        js += j[i] * s[i];
    }
    if (ss > 1e-12 && jj > 1e-12) {
        /* Bofill (1994): dH = phi_sr1 * dH_MS + (1 - phi_sr1) * dH_PSB, phi_sr1 = (j.s)^2 / (||j||^2 ||s||^2). */
        double phi_sr1 = (js * js) / (jj * ss);
        if (phi_sr1 > 1.0)
            phi_sr1 = 1.0;
        const double phi_psb = 1.0 - phi_sr1;
        const double inv_js = fabs(js) > 1e-12 ? phi_sr1 / js : 0.0;
        const double c_psb = phi_psb / ss, c_ss = phi_psb * js / (ss * ss);
        double *restrict h = m->hess;
        const double *restrict jp = j, *restrict sp = s;
        for (int r = 0; r < nq; r++) {
            const double jr = jp[r], sr = sp[r];
            for (int c = 0; c < nq; c++)
                h[r * nq + c] += w_upd * (inv_js * jr * jp[c] + c_psb * (jr * sp[c] + sr * jp[c]) - c_ss * sr * sp[c]);
        }
    }
    gdft_arena_free(amark);
}

void mdl_set_cart_hess(mdl_t *m, const double *x, const double *h_cart) {
    const int dof = m->dof, nq = m->nq;
    const gdft_mark amark = gdft_arena_mark();
    double *b = gdft_take((size_t)nq * (size_t)dof * sizeof(double)), *gi = gdft_take((size_t)(dof * dof) * sizeof(double));
    double *bgi = gdft_take((size_t)nq * (size_t)dof * sizeof(double)), *hc = gdft_take((size_t)(dof * dof) * sizeof(double));
    double *tmp = gdft_take((size_t)nq * (size_t)dof * sizeof(double)), *q = gdft_take((size_t)nq * sizeof(double));
    {
        bmat_pinv(m, x, q, b, gi);
        opt_matmul(nq, dof, dof, b, gi, bgi);
        for (int i = 0; i < dof * dof; i++)
            hc[i] = (double)h_cart[i];
        m->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nq, dof, dof, 1.0, bgi, dof, hc, dof, 0.0, tmp, dof);
        m->bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nq, nq, dof, 1.0, tmp, dof, bgi, dof, 0.0, m->hess, nq);
        gdft_symz(nq, m->hess, 0.5, 1.0, 0, m->hess, 1);
    }
    gdft_arena_free(amark);
}

void mdl_seed_ts_tangent(mdl_t *m, const double *x, const double *tang_cart) {
    if (!m || !m->ts_mode || !tang_cart)
        return;
    const int dof = m->dof, nq = m->nq;
    const gdft_mark amark = gdft_arena_mark();
    double *q = gdft_take((size_t)nq * sizeof(double));
    double *b = gdft_take((size_t)nq * (size_t)dof * sizeof(double));
    double *gi = gdft_take((size_t)(dof * dof) * sizeof(double));
    bmat_pinv(m, x, q, b, gi);
    opt_matmul(nq, dof, 1, b, tang_cart, m->ts_mode);
    double nrm = 0.0;
    for (int i = 0; i < nq; i++)
        nrm += m->ts_mode[i] * m->ts_mode[i];
    nrm = sqrt(nrm);
    if (nrm > 1e-10) {
        for (int i = 0; i < nq; i++)
            m->ts_mode[i] /= nrm;
        m->has_ts_mode = 1;
    } else {
        m->has_ts_mode = 0;
    }
    gdft_arena_free(amark);
}

double rms_of(const double *v, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++)
        sum += v[i] * v[i];
    return sqrt(sum / (double)n);
}

/* Eigenvalues of the projected Hessian (nq, nq), which is destroyed; the nq - rank closest to zero belong to the
 * redundant directions and are dropped. */
static void mdl_spectrum(mdl_t *m, double *php, double *w, int rank) {
    const int nq = m->nq;
    gdft_symz(nq, php, 0.5, 1.0, 0, php, 1);
    m->neig = 0;
    if (gdft_eigh(m->bl, nq, php, w))
        return;
    int lo = 0;
    while (lo < nq && w[lo] < 0.0)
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
static void bxf(mdl_t *m, const double *x, const double *dq, double *out) {
    GDFT_SPAN_FN("drv");
    const int dof = m->dof, nq = m->nq;
    m->nbx = 0;
    if (!m->ic) {
        for (int i = 0; i < dof; i++)
            out[i] = x[i] + dq[i];
        return;
    }
    const gdft_mark amark = gdft_arena_mark();
    double *q = gdft_take((size_t)(3 * nq) * sizeof(double)), *tgt = q + nq, *res = tgt + nq;
    if (m->natm >= GDFT_TRIC_SPARSE_NATM) {
        double *dx = gdft_take((size_t)dof * sizeof(double));
        double *h0 = gdft_take((size_t)dof * sizeof(double));
        memcpy(out, x, (size_t)dof * sizeof(double));
        gdft_ic_bmat_tric(m->ic, &m->tric, nq, m->natm, x, q, NULL);
        for (int i = 0; i < nq; i++)
            tgt[i] = q[i] + dq[i];
        double last = 1e30;
        int done = 0;
        for (int it = 0; it < BXF_ITERS && !done; it++) {
            gdft_csr B_csr;
            if (gdft_ic_bmat_tric_csr(m->ic, &m->tric, nq, m->natm, out, q, &B_csr) != 0)
                break;
            q_diff(m, tgt, q, res);
            if (it)
                m->bx_int[it - 1] = rms_of(res, nq);
            gdft_tric_solve_step(&B_csr, out, res, GDFT_TRIC_PCG_TOL, GDFT_TRIC_PCG_MAXIT, dx);
            gdft_csr_free(&B_csr);
            for (int i = 0; i < dof; i++)
                out[i] += dx[i];
            const double rms = rms_of(dx, dof);
            m->bx_cart[it] = rms, m->nbx = it + 1;
            if (it == 0)
                memcpy(h0, out, (size_t)dof * sizeof(double));
            done = rms < 1e-6;
            if (it > 0 && rms > 2.0 * last)
                break;
            last = rms;
        }
        if (m->nbx) {
            gdft_ic_bmat_tric(m->ic, &m->tric, nq, m->natm, out, q, NULL);
            q_diff(m, tgt, q, res);
            m->bx_int[m->nbx - 1] = rms_of(res, nq);
        }
        if (!done && !(last < 1e-4))
            memcpy(out, h0, (size_t)dof * sizeof(double));
        gdft_arena_free(amark);
        return;
    }
    double *b = gdft_take((size_t)nq * (size_t)dof * sizeof(double)), *gi = gdft_take((size_t)(dof * dof) * sizeof(double));
    double *work = gdft_take((size_t)(3 * dof) * sizeof(double)), *bt = work, *dx = work + dof, *h0 = work + 2 * dof;
    memcpy(out, x, (size_t)dof * sizeof(double));
    gdft_ic_bmat_tric(m->ic, &m->tric, nq, m->natm, x, q, NULL);
    for (int i = 0; i < nq; i++)
        tgt[i] = q[i] + dq[i];
    double last = 1e30;
    int done = 0;
    for (int it = 0; it < BXF_ITERS && !done; it++) {
        bmat_pinv(m, out, q, b, gi);
        q_diff(m, tgt, q, res);
        if (it)
            m->bx_int[it - 1] = rms_of(res, nq);
        for (int i = 0; i < dof; i++) {
            double tot = 0.0;
            for (int p = 0; p < nq; p++)
                tot += b[p * dof + i] * res[p];
            bt[i] = tot;
        }
        opt_matmul(dof, dof, 1, gi, bt, dx);
        for (int i = 0; i < dof; i++)
            out[i] += dx[i];
        const double rms = rms_of(dx, dof);
        m->bx_cart[it] = rms, m->nbx = it + 1;
        if (it == 0)
            memcpy(h0, out, (size_t)dof * sizeof(double));
        done = rms < 1e-6;
        if (it > 0 && rms > 2.0 * last)
            break;
        last = rms;
    }
    if (m->nbx) {
        gdft_ic_bmat_tric(m->ic, &m->tric, nq, m->natm, out, q, NULL);
        q_diff(m, tgt, q, res);
        m->bx_int[m->nbx - 1] = rms_of(res, nq);
    }
    /* a diverged iteration keeps the linear step */
    if (!done && !(last < 1e-4))
        memcpy(out, h0, (size_t)dof * sizeof(double));
    gdft_arena_free(amark);
}

/* Farkas-Schlegel GDIIS step in internal coordinates; returns 0 on valid downhill step. */
static int gdiis_step(const mdl_t *m, const double *pg, const double *curv, double *s_out) {
    const int nd = m->diis_n, nq = m->nq, sz = nd + 1;
    if (nd < 2 || nd > OPT_DIIS_MAX || !m->diis_q || !m->diis_g)
        return -1;
    double a[(OPT_DIIS_MAX + 1) * (OPT_DIIS_MAX + 1)], rhs[OPT_DIIS_MAX + 1];
    memset(a, 0, sizeof(a));
    memset(rhs, 0, sizeof(rhs));
    for (int i = 0; i < nd; i++) {
        const double *gi = m->diis_g + (size_t)i * (size_t)nq;
        for (int j = i; j < nd; j++) {
            const double *gj = m->diis_g + (size_t)j * (size_t)nq;
            double dot = 0.0;
            for (int k = 0; k < nq; k++)
                dot += gi[k] * gj[k];
            a[i * sz + j] = a[j * sz + i] = dot;
        }
        a[i * sz + i] += 1e-10 + 1e-8 * fabs(a[i * sz + i]);
        a[i * sz + nd] = a[nd * sz + i] = -1.0;
    }
    rhs[nd] = -1.0;
    for (int col = 0; col < sz; col++) {
        int piv = col;
        double best = fabs(a[col * sz + col]);
        for (int r = col + 1; r < sz; r++)
            if (fabs(a[r * sz + col]) > best)
                best = fabs(a[r * sz + col]), piv = r;
        if (best < 1e-10)
            return -1;
        if (piv != col) {
            for (int k = col; k < sz; k++) {
                const double t = a[col * sz + k];
                a[col * sz + k] = a[piv * sz + k], a[piv * sz + k] = t;
            }
            const double tr = rhs[col];
            rhs[col] = rhs[piv], rhs[piv] = tr;
        }
        const double inv = 1.0 / a[col * sz + col];
        for (int r = col + 1; r < sz; r++) {
            const double f = a[r * sz + col] * inv;
            for (int k = col; k < sz; k++)
                a[r * sz + k] -= f * a[col * sz + k];
            rhs[r] -= f * rhs[col];
        }
    }
    for (int r = sz - 1; r >= 0; r--) {
        double sum = rhs[r];
        for (int k = r + 1; k < sz; k++)
            sum -= a[r * sz + k] * rhs[k];
        rhs[r] = sum / a[r * sz + r];
    }
    for (int i = 0; i < nd; i++)
        if (!isfinite(rhs[i]) || fabs(rhs[i]) > 10.0)
            return -1;
    const gdft_mark amark = gdft_arena_mark();
    double *dq = gdft_take((size_t)nq * sizeof(double));
    double *qi = gdft_take_zeros((size_t)nq * sizeof(double)), *gi = gdft_take_zeros((size_t)nq * sizeof(double));
    for (int i = 0; i < nd; i++) {
        q_diff(m, m->diis_q + (size_t)i * (size_t)nq, m->q, dq);
        const double *gptr = m->diis_g + (size_t)i * (size_t)nq;
        for (int k = 0; k < nq; k++)
            qi[k] += rhs[i] * dq[k], gi[k] += rhs[i] * gptr[k];
    }
    double *ht = gdft_take((size_t)nq * (size_t)nq * sizeof(double)), *ew = gdft_take((size_t)nq * sizeof(double));
    memcpy(ht, curv, (size_t)nq * (size_t)nq * sizeof(double));
    gdft_symz(nq, ht, 0.5, 1.0, 0, ht, 1);
    double down = 0.0;
    if (!gdft_eigh(m->bl, nq, ht, ew)) {
        memset(s_out, 0, (size_t)nq * sizeof(double));
        for (int k = 0; k < nq; k++) {
            if (ew[k] <= 1e-3)
                continue;
            const double *vk = ht + (size_t)k * (size_t)nq;
            double dot = 0.0;
            for (int i = 0; i < nq; i++)
                dot += vk[i] * gi[i];
            const double c = dot / ew[k];
            for (int i = 0; i < nq; i++)
                s_out[i] -= c * vk[i];
        }
        for (int k = 0; k < nq; k++)
            s_out[k] += qi[k], down += s_out[k] * pg[k];
    } else {
        down = 1.0;
    }
    gdft_arena_free(amark);
    return down < 0.0 ? 0 : -1;
}

/* Solve dense (sz x sz) linear system with partial pivoting; returns 0 on success. */
static int solve_small_lin(int sz, double *a, double *rhs) {
    for (int col = 0; col < sz; col++) {
        int piv = col;
        double best = fabs(a[col * sz + col]);
        for (int r = col + 1; r < sz; r++)
            if (fabs(a[r * sz + col]) > best)
                best = fabs(a[r * sz + col]), piv = r;
        if (best < 1e-12)
            return -1;
        if (piv != col) {
            for (int k = col; k < sz; k++) {
                const double t = a[col * sz + k];
                a[col * sz + k] = a[piv * sz + k], a[piv * sz + k] = t;
            }
            const double tr = rhs[col];
            rhs[col] = rhs[piv], rhs[piv] = tr;
        }
        const double inv = 1.0 / a[col * sz + col];
        for (int r = col + 1; r < sz; r++) {
            const double f = a[r * sz + col] * inv;
            for (int k = col; k < sz; k++)
                a[r * sz + k] -= f * a[col * sz + k];
            rhs[r] -= f * rhs[col];
        }
    }
    for (int r = sz - 1; r >= 0; r--) {
        double sum = rhs[r];
        for (int k = r + 1; k < sz; k++)
            sum -= a[r * sz + k] * rhs[k];
        rhs[r] = sum / a[r * sz + r];
    }
    return 0;
}

/* Li & Frisch (2006) GEDIIS: minimize E(c) = sum c_i E_i - 1/2 sum c_i c_j (g_i - g_j).(q_i - q_j)
 * subject to sum c_i = 1, c_i >= 0 (active-set convex hull), then take quasi-Newton step from interpolated state. */
static int gediis_step(const mdl_t *m, double e_cur, const double *pg, const double *curv, double *s_out) {
    const int nd = m->diis_n, nq = m->nq;
    if (nd < 2 || nd > OPT_DIIS_MAX || !m->diis_q || !m->diis_g || !m->diis_e)
        return -1;
    const gdft_mark amark = gdft_arena_mark();
    double *dq_ij = gdft_take((size_t)nq * sizeof(double));
    double M[OPT_DIIS_MAX * OPT_DIIS_MAX];
    memset(M, 0, sizeof(M));
    for (int i = 0; i < nd; i++) {
        for (int j = i + 1; j < nd; j++) {
            q_diff(m, m->diis_q + (size_t)i * (size_t)nq, m->diis_q + (size_t)j * (size_t)nq, dq_ij);
            const double *gi = m->diis_g + (size_t)i * (size_t)nq;
            const double *gj = m->diis_g + (size_t)j * (size_t)nq;
            double dot = 0.0;
            for (int k = 0; k < nq; k++)
                dot += (gi[k] - gj[k]) * dq_ij[k];
            M[i * nd + j] = M[j * nd + i] = -dot;
        }
    }
    /* Active-set convex solve: enforce c_i >= 0, sum c_i = 1. */
    int active[OPT_DIIS_MAX];
    for (int i = 0; i < nd; i++)
        active[i] = 1;
    double c[OPT_DIIS_MAX] = { 0 };
    int ok = 0;
    for (int iter = 0; iter < nd; iter++) {
        int idx[OPT_DIIS_MAX], na = 0;
        for (int i = 0; i < nd; i++)
            if (active[i])
                idx[na++] = i;
        if (na < 2)
            break;
        const int sz = na + 1;
        double a[(OPT_DIIS_MAX + 1) * (OPT_DIIS_MAX + 1)];
        double rhs[OPT_DIIS_MAX + 1];
        memset(a, 0, sizeof(a));
        memset(rhs, 0, sizeof(rhs));
        for (int r = 0; r < na; r++) {
            for (int k = 0; k < na; k++)
                a[r * sz + k] = M[idx[r] * nd + idx[k]];
            a[r * sz + r] -= 1e-10;
            a[r * sz + na] = a[na * sz + r] = 1.0;
            rhs[r] = -(m->diis_e[idx[r]] - e_cur);
        }
        rhs[na] = 1.0;
        if (solve_small_lin(sz, a, rhs) != 0)
            break;
        int worst = -1;
        double min_c = 0.0;
        for (int r = 0; r < na; r++) {
            if (!isfinite(rhs[r])) {
                worst = -2;
                break;
            }
            if (rhs[r] < min_c)
                min_c = rhs[r], worst = idx[r];
        }
        if (worst == -2)
            break;
        if (worst < 0) {
            memset(c, 0, sizeof(c));
            for (int r = 0; r < na; r++)
                c[idx[r]] = rhs[r];
            ok = 1;
            break;
        }
        active[worst] = 0;
    }
    if (!ok) {
        gdft_arena_free(amark);
        return -1;
    }
    double *qi = gdft_take_zeros((size_t)nq * sizeof(double));
    double *gi = gdft_take_zeros((size_t)nq * sizeof(double));
    for (int i = 0; i < nd; i++) {
        if (c[i] <= 0.0)
            continue;
        q_diff(m, m->diis_q + (size_t)i * (size_t)nq, m->q, dq_ij);
        const double *gptr = m->diis_g + (size_t)i * (size_t)nq;
        for (int k = 0; k < nq; k++)
            qi[k] += c[i] * dq_ij[k], gi[k] += c[i] * gptr[k];
    }
    double *ht = gdft_take((size_t)nq * (size_t)nq * sizeof(double)), *ew = gdft_take((size_t)nq * sizeof(double));
    memcpy(ht, curv, (size_t)nq * (size_t)nq * sizeof(double));
    gdft_symz(nq, ht, 0.5, 1.0, 0, ht, 1);
    double down = 0.0;
    if (!gdft_eigh(m->bl, nq, ht, ew)) {
        memset(s_out, 0, (size_t)nq * sizeof(double));
        for (int k = 0; k < nq; k++) {
            const double ev = ew[k] > 1e-3 ? ew[k] : 1e-3;
            const double *vk = ht + (size_t)k * (size_t)nq;
            double dot = 0.0;
            for (int i = 0; i < nq; i++)
                dot += vk[i] * gi[i];
            const double sc = dot / ev;
            for (int i = 0; i < nq; i++)
                s_out[i] -= sc * vk[i];
        }
        for (int k = 0; k < nq; k++)
            s_out[k] += qi[k], down += s_out[k] * pg[k];
    } else {
        down = 1.0;
    }
    gdft_arena_free(amark);
    return down < 0.0 ? 0 : -1;
}

/* One rational-function step from x with Cartesian gradient gx: writes the new Cartesians and returns the energy
 * change the quadratic model predicts. */
double mdl_step(mdl_t *m, const double *x, const double *gx, double e_cur, int update, double w_upd, int ts, double trust,
    double gdiis_gmax, double *next, int *clamped) {
    GDFT_SPAN_FN("drv");
    const int dof = m->dof, nq = m->nq, na = nq + 1;
    const gdft_mark amark = gdft_arena_mark();
    /* Genuine O(N) sparse TRIC L-BFGS path: zero dense bmat_pinv, zero O(nq^2) hess/proj/curv/aug, zero gdft_eigh. */
    if (m->ic && !ts && m->natm >= GDFT_TRIC_SPARSE_NATM) {
        gdft_csr B_csr = { 0 };
        if (gdft_ic_bmat_tric_csr(m->ic, &m->tric, nq, m->natm, x, m->q, &B_csr) == 0
            && gdft_tric_project(&B_csr, x, gx, GDFT_TRIC_PCG_TOL, GDFT_TRIC_PCG_MAXIT, m->g) == 0) {
            /* Update O(m * nq) L-BFGS two-loop history when a previous step is available */
            if (update && w_upd > 0.0 && m->lbfgs_s && m->lbfgs_y && m->lbfgs_rho) {
                double *sk = gdft_take((size_t)nq * sizeof(double));
                double *yk = gdft_take((size_t)nq * sizeof(double));
                q_diff(m, m->q, m->q_prev, sk);
                double ys = 0.0;
                for (int i = 0; i < nq; i++) {
                    yk[i] = m->g[i] - m->g_prev[i];
                    ys += sk[i] * yk[i];
                }
                if (ys > 1e-12) {
                    const int slot = m->lbfgs_head % OPT_LBFGS_M;
                    memcpy(m->lbfgs_s + (size_t)slot * (size_t)nq, sk, (size_t)nq * sizeof(double));
                    memcpy(m->lbfgs_y + (size_t)slot * (size_t)nq, yk, (size_t)nq * sizeof(double));
                    m->lbfgs_rho[slot] = 1.0 / ys;
                    m->lbfgs_head++;
                    if (m->lbfgs_n < OPT_LBFGS_M)
                        m->lbfgs_n++;
                    m->n_bfgs++;
                }
            }
            /* Compute preconditioned L-BFGS step dq = -H_k^{-1} g_q in O(m * nq) */
            double *dq = gdft_take((size_t)nq * sizeof(double));
            double *dx = gdft_take_zeros((size_t)dof * sizeof(double));
            memcpy(dq, m->g, (size_t)nq * sizeof(double));
            double alpha_lb[OPT_LBFGS_M];
            const int n_hist = (m->lbfgs_s && m->lbfgs_y && m->lbfgs_rho) ? m->lbfgs_n : 0;
            for (int k = 0; k < n_hist; k++) {
                const int slot = (m->lbfgs_head - 1 - k + OPT_LBFGS_M) % OPT_LBFGS_M;
                const double *sk = m->lbfgs_s + (size_t)slot * (size_t)nq;
                const double *yk = m->lbfgs_y + (size_t)slot * (size_t)nq;
                double dot = 0.0;
                for (int i = 0; i < nq; i++)
                    dot += sk[i] * dq[i];
                alpha_lb[k] = m->lbfgs_rho[slot] * dot;
                for (int i = 0; i < nq; i++)
                    dq[i] -= alpha_lb[k] * yk[i];
            }
            double gamma = 1.0;
            if (n_hist > 0) {
                const int last = (m->lbfgs_head - 1 + OPT_LBFGS_M) % OPT_LBFGS_M;
                const double *yk = m->lbfgs_y + (size_t)last * (size_t)nq;
                double yy = 0.0;
                for (int i = 0; i < nq; i++)
                    yy += yk[i] * yk[i];
                if (yy > 1e-12 && m->lbfgs_rho[last] > 0.0) {
                    gamma = (1.0 / m->lbfgs_rho[last]) / yy;
                    if (gamma < 0.05) gamma = 0.05;
                    if (gamma > 20.0) gamma = 20.0;
                }
            }
            for (int i = 0; i < nq; i++) {
                const double hd0 = m->h_diag ? m->h_diag[i] : (m->hess ? m->hess[i * nq + i] : 0.25);
                const double hdiag = hd0 > 0.05 ? hd0 : 0.25;
                dq[i] = (n_hist > 0 ? gamma : 1.0) * dq[i] / hdiag;
            }
            for (int k = n_hist - 1; k >= 0; k--) {
                const int slot = (m->lbfgs_head - 1 - k + OPT_LBFGS_M) % OPT_LBFGS_M;
                const double *sk = m->lbfgs_s + (size_t)slot * (size_t)nq;
                const double *yk = m->lbfgs_y + (size_t)slot * (size_t)nq;
                double dot = 0.0;
                for (int i = 0; i < nq; i++)
                    dot += yk[i] * dq[i];
                const double beta = m->lbfgs_rho[slot] * dot;
                for (int i = 0; i < nq; i++)
                    dq[i] += sk[i] * (alpha_lb[k] - beta);
            }
            double gdot = 0.0, norm2 = 0.0;
            for (int i = 0; i < nq; i++) {
                dq[i] = -dq[i];
                gdot += m->g[i] * dq[i];
            }
            /* Safeguard descent direction */
            if (gdot >= 0.0) {
                for (int i = 0; i < nq; i++) {
                    const double hd0 = m->h_diag ? m->h_diag[i] : (m->hess ? m->hess[i * nq + i] : 0.25);
                    const double hdiag = hd0 > 0.05 ? hd0 : 0.25;
                    dq[i] = -m->g[i] / hdiag;
                }
            }
            for (int i = 0; i < nq; i++)
                norm2 += dq[i] * dq[i];
            const double snrm = sqrt(norm2);
            if (clamped) *clamped = (snrm > trust);
            const double sc = (snrm > trust && snrm > 1e-15) ? (trust / snrm) : 1.0;
            for (int i = 0; i < nq; i++) dq[i] *= sc;
            /* Sparse transpose back-projection dx = B_csr^T dq (O(nnz)) */
            for (int i = 0; i < nq; i++) {
                for (int64_t p = B_csr.row_ptr[i]; p < B_csr.row_ptr[i + 1]; p++) {
                    const int64_t j = B_csr.col_idx[p];
                    if (j >= 0 && j < dof) dx[j] += B_csr.val[p] * dq[i];
                }
            }
            double xnorm = 0.0;
            for (int j = 0; j < dof; j++) xnorm += dx[j] * dx[j];
            xnorm = sqrt(xnorm);
            const double xsc = (xnorm > trust && xnorm > 1e-15) ? (trust / xnorm) : 1.0;
            for (int j = 0; j < dof; j++) next[j] = x[j] + xsc * dx[j];
            double de = 0.0;
            for (int i = 0; i < nq; i++) {
                const double hd0 = m->h_diag ? m->h_diag[i] : (m->hess ? m->hess[i * nq + i] : 0.25);
                const double hdiag = hd0 > 0.05 ? hd0 : 0.25;
                const double dqi = xsc * dq[i];
                de += m->g[i] * dqi + 0.5 * hdiag * dqi * dqi;
            }
            memcpy(m->q_prev, m->q, (size_t)nq * sizeof(double));
            memcpy(m->g_prev, m->g, (size_t)nq * sizeof(double));
            gdft_csr_free(&B_csr);
            gdft_arena_free(amark);
            return de;
        }
        gdft_csr_free(&B_csr);
    }
    double *b = gdft_take((size_t)nq * (size_t)dof * sizeof(double)), *gi = gdft_take((size_t)(dof * dof) * sizeof(double));
    double *bgi = gdft_take((size_t)nq * (size_t)dof * sizeof(double));
    double *proj = gdft_take((size_t)nq * (size_t)nq * sizeof(double)), *tmp = gdft_take((size_t)nq * (size_t)nq * sizeof(double));
    double *curv = gdft_take((size_t)nq * (size_t)nq * sizeof(double)), *aug = gdft_take((size_t)na * (size_t)na * sizeof(double));
    double *vec = gdft_take((size_t)(5 * na) * sizeof(double));
    double *w = vec, *pg = vec + na, *s = vec + 2 * na, *hs = vec + 3 * na, *s_diis = vec + 4 * na;
    bmat_pinv(m, x, m->q, b, gi);
    opt_matmul(nq, dof, dof, b, gi, bgi);
    opt_matmul(nq, dof, 1, bgi, gx, m->g);
    for (int i = 0; i < nq; i++)
        for (int j = 0; j < nq; j++) {
            double tot = 0.0;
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
    double rank = 0.0;
    for (int i = 0; i < nq; i++)
        rank += proj[i * nq + i];
    memcpy(tmp, curv, (size_t)nq * (size_t)nq * sizeof(double));
    mdl_spectrum(m, tmp, w, (int)lroundf(rank));
    double eig_peak = 0.0;
    for (int i = 0; i < m->neig; i++)
        eig_peak = fabs(m->eig[i]) > eig_peak ? fabs(m->eig[i]) : eig_peak;
    const double fill_curv = eig_peak > 0.25 ? 2.0 * eig_peak : 0.5;
    for (int i = 0; i < nq; i++)
        for (int j = 0; j < nq; j++)
            curv[i * nq + j] += fill_curv * ((i == j ? 1.0 : 0.0) - proj[i * nq + j]);
    opt_matmul(nq, nq, 1, proj, m->g, pg);
    memcpy(m->pg, pg, (size_t)nq * sizeof(double));
    if (ts && nq > 1) {
        gdft_symz(nq, curv, 0.5, 1.0, 0, curv, 1);
        double *eval = gdft_take((size_t)nq * sizeof(double)), *gv = gdft_take((size_t)nq * sizeof(double));
        double *sk = gdft_take_zeros((size_t)nq * sizeof(double));
        if (!gdft_eigh(m->bl, nq, curv, eval)) {
            for (int k = 0; k < nq; k++) {
                double dot = 0.0;
                for (int i = 0; i < nq; i++)
                    dot += curv[k * nq + i] * pg[i];
                gv[k] = dot;
            }
            /* Mode following: follow prior TS mode among negative/soft modes (never abandon a clear sole negative mode). */
            int k_max = 0;
            if (m->has_ts_mode && m->ts_mode) {
                double best_ov = 0.6;
                int lim = nq < 4 ? nq : 4;
                for (int k = 0; k < lim; k++) {
                    if (k > 0 && eval[k] > 0.01 && eval[0] < -1e-4)
                        break;
                    double ov = 0.0;
                    for (int i = 0; i < nq; i++)
                        ov += curv[k * nq + i] * m->ts_mode[i];
                    if (fabs(ov) > best_ov)
                        best_ov = fabs(ov), k_max = k;
                }
            }
            if (m->ts_mode) {
                memcpy(m->ts_mode, curv + (size_t)k_max * (size_t)nq, (size_t)nq * sizeof(double));
                m->has_ts_mode = 1;
            }
            /* Mode k_max: maximize via exact 1D RFO */
            const double ek = eval[k_max], gk = gv[k_max];
            const double mu_p = 0.5 * (ek + sqrt(ek * ek + 4.0 * gk * gk));
            const double dp = mu_p - ek;
            sk[k_max] = dp > 1e-6 * (1.0 + fabs(ek)) ? (gk / dp) : (ek < 0.0 ? -gk / ek : gk / 0.1);
            if (fabs(sk[k_max]) > trust)
                sk[k_max] = copysign(trust, sk[k_max]);
            m->lambda = mu_p;
            /* Modes k != k_max: minimize via exact (nq-1) augmented RFO eigensolve */
            const int nm = nq - 1;
            double *aug_m = gdft_take_zeros((size_t)(nq * nq) * sizeof(double));
            int pos = 0;
            for (int k = 0; k < nq; k++) {
                if (k == k_max)
                    continue;
                aug_m[pos * nq + pos] = eval[k];
                aug_m[pos * nq + nm] = aug_m[nm * nq + pos] = gv[k];
                pos++;
            }
            if (!gdft_eigh(m->bl, nq, aug_m, w) && fabs(aug_m[nm]) > 1e-4) {
                pos = 0;
                for (int k = 0; k < nq; k++) {
                    if (k == k_max)
                        continue;
                    sk[k] = aug_m[pos] / aug_m[nm];
                    pos++;
                }
            } else {
                for (int k = 0; k < nq; k++) {
                    if (k == k_max)
                        continue;
                    sk[k] = eval[k] > 1e-3 ? -gv[k] / eval[k] : -gv[k];
                }
            }
            for (int i = 0; i < nq; i++) {
                double sum = 0.0;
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
                aug[i * na + j] = 0.5 * (curv[i * nq + j] + curv[j * nq + i]);
            aug[i * na + nq] = aug[nq * na + i] = pg[i];
        }
        aug[nq * na + nq] = 0.0;
        const int info = gdft_eigh(m->bl, na, aug, w);
        const int rfo = !info && fabs(aug[nq]) > 1e-8;
        m->lambda = rfo ? w[0] : 0.0;
        for (int i = 0; i < nq; i++)
            hs[i] = rfo ? aug[i] / aug[nq] : -pg[i];
    }
    opt_matmul(nq, nq, 1, proj, hs, s);
    double len = 0.0, down = 0.0;
    for (int i = 0; i < nq; i++)
        len += s[i] * s[i], down += s[i] * pg[i];
    if (!ts && down > 0.0)
        for (int i = 0; i < nq; i++)
            s[i] = -s[i];
    double pg_max = 0.0;
    for (int i = 0; i < nq; i++)
        pg_max = fabs(pg[i]) > pg_max ? fabs(pg[i]) : pg_max;
    /* Hybrid GEDIIS (Li-Frisch 2006) / GDIIS (Farkas-Schlegel) acceleration for minima.
     * Single-fragment molecules activate downhill GEDIIS once pg_max < 6 * gdiis_gmax (60 * oc * FMAX)
     * and GDIIS in the quadratic basin (pg_max < gdiis_gmax); multi-fragment TRIC activates early. */
    const double gediis_lim = 6.0 * gdiis_gmax;
    const int allow_diis = (m->tric.nfrag > 1) ? 1 : (pg_max < gediis_lim);
    if (!ts && allow_diis && m->diis_n >= (m->tric.nfrag > 1 ? 2 : 3)) {
        int diis_ok = -1;
        if (m->diis_e)
            diis_ok = gediis_step(m, e_cur, pg, curv, hs);
        if (diis_ok != 0 && pg_max < gdiis_gmax && m->diis_n >= 3)
            diis_ok = gdiis_step(m, pg, curv, hs);
        if (diis_ok == 0) {
            opt_matmul(nq, nq, 1, proj, hs, s_diis);
            double d_down = 0.0, sd2 = 0.0, sr2 = 0.0;
            for (int i = 0; i < nq; i++)
                d_down += s_diis[i] * pg[i], sd2 += s_diis[i] * s_diis[i], sr2 += s[i] * s[i];
            if (d_down < 0.0 && sd2 <= 2.25 * sr2 + 1e-8) {
                const double wd = pg_max < gdiis_gmax ? (0.5 + 0.5 * (1.0 - pg_max / gdiis_gmax)) : 0.5;
                for (int i = 0; i < nq; i++)
                    s[i] = (1.0 - wd) * s[i] + wd * s_diis[i];
            }
        }
    }
    if (!ts && allow_diis && m->diis_q && m->diis_g && m->diis_e) {
        if (m->diis_n == OPT_DIIS_MAX) {
            memmove(m->diis_q, m->diis_q + nq, (size_t)(OPT_DIIS_MAX - 1) * (size_t)nq * sizeof(double));
            memmove(m->diis_g, m->diis_g + nq, (size_t)(OPT_DIIS_MAX - 1) * (size_t)nq * sizeof(double));
            memmove(m->diis_e, m->diis_e + 1, (size_t)(OPT_DIIS_MAX - 1) * sizeof(double));
            m->diis_n--;
        }
        memcpy(m->diis_q + (size_t)m->diis_n * (size_t)nq, m->q, (size_t)nq * sizeof(double));
        memcpy(m->diis_g + (size_t)m->diis_n * (size_t)nq, pg, (size_t)nq * sizeof(double));
        m->diis_e[m->diis_n] = e_cur;
        m->diis_n++;
    }
    len = 0.0;
    for (int i = 0; i < nq; i++)
        len += s[i] * s[i];
    len = sqrt(len);
    *clamped = len > trust;
    const double scale = *clamped ? trust / len : 1.0;
    m->scale = scale;
    for (int i = 0; i < nq; i++)
        s[i] *= scale;
    memcpy(m->dq, s, (size_t)nq * sizeof(double));
    opt_matmul(nq, nq, 1, curv, s, hs);
    double pred = 0.0;
    for (int i = 0; i < nq; i++)
        pred += s[i] * pg[i] + 0.5 * s[i] * hs[i];
    m->pred = pred;
    bxf(m, x, s, next);
    memcpy(m->q_prev, m->q, (size_t)nq * sizeof(double));
    memcpy(m->g_prev, m->g, (size_t)nq * sizeof(double));
    gdft_arena_free(amark);
    return pred;
}
