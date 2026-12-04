#include "../../include/gdft/gdft_trc.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_linalg.h"
#include "gdft_parallel.h"
#include "gdft_vmath.h"
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/* Chemistry operations: molecular symmetry (inertia tensor, candidate axes, operation matching, coordinate
 * transforms, displacement/pair orbit maps) and Lindh model Hessian assembly. */

static inline float vec_dot3(const float *a, const float *b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static inline void vec_cross3(const float *a, const float *b, float *out) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

static inline void acc_rank1(int64_t dim, float *hess, int m, const int64_t *atoms, const float *bvecs,
    float coeff) {
    for (int a = 0; a < m; a++) {
        const int64_t ia = 3 * atoms[a];
        const float *ba = bvecs + a * 3;
        for (int b = a; b < m; b++) {
            const int64_t ib = 3 * atoms[b];
            const float *bb = bvecs + b * 3;
            for (int p = 0; p < 3; p++) {
                const float cba = coeff * ba[p];
                for (int q = 0; q < 3; q++) {
                    const float val = cba * bb[q];
                    hess[(ia + p) * dim + (ib + q)] += val;
                    if (a != b)
                        hess[(ib + q) * dim + (ia + p)] += val;
                }
            }
        }
    }
}

static inline float ang_vecs(const float *pi, const float *pj, const float *pk, float *bvecs) {
    const float fx = pi[0] - pj[0], fy = pi[1] - pj[1], fz = pi[2] - pj[2];
    const float lx = pk[0] - pj[0], ly = pk[1] - pj[1], lz = pk[2] - pj[2];
    const float flen = sqrtf(fx * fx + fy * fy + fz * fz);
    const float llen = sqrtf(lx * lx + ly * ly + lz * lz);
    const float fux = fx / flen, fuy = fy / flen, fuz = fz / flen;
    const float lux = lx / llen, luy = ly / llen, luz = lz / llen;
    float cosine = fux * lux + fuy * luy + fuz * luz;
    if (cosine > 1.0f)
        cosine = 1.0f;
    if (cosine < -1.0f)
        cosine = -1.0f;
    const float sine = sqrtf(1.0f - cosine * cosine);
    if (bvecs) {
        const float safe = sine > FLT_MIN ? sine : FLT_MIN;
        const float inv_f = 1.0f / (flen * safe);
        const float inv_l = 1.0f / (llen * safe);
        bvecs[0] = (cosine * fux - lux) * inv_f;
        bvecs[1] = (cosine * fuy - luy) * inv_f;
        bvecs[2] = (cosine * fuz - luz) * inv_f;
        bvecs[6] = (cosine * lux - fux) * inv_l;
        bvecs[7] = (cosine * luy - fuy) * inv_l;
        bvecs[8] = (cosine * luz - fuz) * inv_l;
        bvecs[3] = -(bvecs[0] + bvecs[6]);
        bvecs[4] = -(bvecs[1] + bvecs[7]);
        bvecs[5] = -(bvecs[2] + bvecs[8]);
    }
    return sine;
}

static inline void tor_vecs(const float *pi, const float *pj, const float *pk, const float *pl, float *bvecs) {
    const float outer[3] = { pi[0] - pj[0], pi[1] - pj[1], pi[2] - pj[2] };
    const float central[3] = { pj[0] - pk[0], pj[1] - pk[1], pj[2] - pk[2] };
    const float last[3] = { pl[0] - pk[0], pl[1] - pk[1], pl[2] - pk[2] };
    float n1[3], n2[3];
    vec_cross3(outer, central, n1);
    vec_cross3(last, central, n2);
    const float len = sqrtf(vec_dot3(central, central));
    const float n1_sq = vec_dot3(n1, n1);
    const float n2_sq = vec_dot3(n2, n2);
    const float p1 = vec_dot3(outer, central) / (n1_sq * len);
    const float p2 = vec_dot3(last, central) / (n2_sq * len);
    const float s1 = -len / n1_sq;
    const float s2 = len / n2_sq;
    for (int d = 0; d < 3; d++) {
        const float v0 = s1 * n1[d];
        const float v3 = s2 * n2[d];
        const float sh = p1 * n1[d] - p2 * n2[d];
        bvecs[0 + d] = v0;
        bvecs[3 + d] = -v0 + sh;
        bvecs[6 + d] = -v3 - sh;
        bvecs[9 + d] = v3;
    }
}

int gdft_chem_mhess(int64_t natom, const int64_t *nums, const float *xyz, float k_str,
    float bend_cst, float tor_cst, const float *expn,
    const float *ref_dists, float term_tol, float bend_min_sine,
    float tor_min_sine, float *hess_out) {
    GDFT_SPAN_FN("chem");
    GDFT_SPAN_N("natom", natom);
    if (natom <= 0 || !nums || !xyz || !expn || !ref_dists || !hess_out)
        return -1;
    const int64_t dim = 3 * natom;
    memset(hess_out, 0, (size_t)(dim * dim) * sizeof(float));
    if (natom < 2)
        return 0;

    const gdft_mark mark = gdft_arena_mark();
    int *rows = gdft_take((size_t)natom * sizeof(int));
    float *damp = gdft_take((size_t)(natom * natom) * sizeof(float));
    int64_t *deg = gdft_take_zeros((size_t)natom * sizeof(int64_t));
    int64_t *nbrs = gdft_take((size_t)(natom * natom) * sizeof(int64_t));

    for (int64_t i = 0; i < natom; i++) {
        const int64_t z = nums[i];
        rows[i] = z <= 2 ? 0 : (z <= 10 ? 1 : 2);
    }

    float max_damp = 0.0f;
    for (int64_t i = 0; i < natom; i++) {
        damp[i * natom + i] = 0.0f;
        const int ri = rows[i];
        for (int64_t j = i + 1; j < natom; j++) {
            const float dx = xyz[i * 3 + 0] - xyz[j * 3 + 0];
            const float dy = xyz[i * 3 + 1] - xyz[j * 3 + 1];
            const float dz = xyz[i * 3 + 2] - xyz[j * 3 + 2];
            const float r2 = dx * dx + dy * dy + dz * dz;
            const int rj = rows[j];
            const float alpha = expn[ri * 3 + rj];
            const float r_ref = ref_dists[ri * 3 + rj];
            const float val = expf(alpha * (r_ref * r_ref - r2));
            damp[i * natom + j] = val;
            damp[j * natom + i] = val;
            if (val > max_damp)
                max_damp = val;
        }
    }

    const float norm_max = max_damp > 1.0f ? max_damp : 1.0f;
    const float nbr_tol = term_tol / norm_max;
    for (int64_t i = 0; i < natom; i++) {
        for (int64_t j = 0; j < natom; j++) {
            if (damp[i * natom + j] > nbr_tol) {
                nbrs[i * natom + deg[i]++] = j;
            }
        }
    }

    /* Stretches */
    for (int64_t i = 0; i < natom; i++) {
        for (int64_t j = i + 1; j < natom; j++) {
            const float w = damp[i * natom + j];
            if (w <= term_tol)
                continue;
            const float dx = xyz[i * 3 + 0] - xyz[j * 3 + 0];
            const float dy = xyz[i * 3 + 1] - xyz[j * 3 + 1];
            const float dz = xyz[i * 3 + 2] - xyz[j * 3 + 2];
            const float inv_r = 1.0f / sqrtf(dx * dx + dy * dy + dz * dz);
            const float ux = dx * inv_r, uy = dy * inv_r, uz = dz * inv_r;
            const int64_t atoms[2] = { i, j };
            const float bvecs[6] = { ux, uy, uz, -ux, -uy, -uz };
            acc_rank1(dim, hess_out, 2, atoms, bvecs, k_str * w);
        }
    }

    /* Bends */
    for (int64_t ctr = 0; ctr < natom; ctr++) {
        const int64_t d = deg[ctr];
        const int64_t *cnbrs = nbrs + ctr * natom;
        for (int64_t ai = 0; ai < d; ai++) {
            const int64_t h0 = cnbrs[ai];
            const float w1 = damp[h0 * natom + ctr];
            for (int64_t bi = ai + 1; bi < d; bi++) {
                const int64_t last = cnbrs[bi];
                const float w = w1 * damp[ctr * natom + last];
                if (w <= term_tol)
                    continue;
                float bvecs[9];
                const float sine = ang_vecs(xyz + h0 * 3, xyz + ctr * 3, xyz + last * 3, bvecs);
                if (sine <= bend_min_sine)
                    continue;
                const int64_t atoms[3] = { h0, ctr, last };
                acc_rank1(dim, hess_out, 3, atoms, bvecs, bend_cst * w);
            }
        }
    }

    /* Torsions */
    for (int64_t ctr = 0; ctr < natom; ctr++) {
        const int64_t dc = deg[ctr];
        const int64_t *cnbrs = nbrs + ctr * natom;
        for (int64_t bi = 0; bi < dc; bi++) {
            const int64_t other = cnbrs[bi];
            if (other <= ctr)
                continue;
            const float w_mid = damp[ctr * natom + other];
            const int64_t do_ = deg[other];
            const int64_t *onbrs = nbrs + other * natom;
            for (int64_t ai = 0; ai < dc; ai++) {
                const int64_t h0 = cnbrs[ai];
                if (h0 == other)
                    continue;
                const float w12 = damp[h0 * natom + ctr] * w_mid;
                for (int64_t ci = 0; ci < do_; ci++) {
                    const int64_t last = onbrs[ci];
                    if (last == ctr || last == h0)
                        continue;
                    const float w = w12 * damp[other * natom + last];
                    if (w <= term_tol)
                        continue;
                    const float s1 = ang_vecs(xyz + h0 * 3, xyz + ctr * 3, xyz + other * 3, NULL);
                    if (s1 <= tor_min_sine)
                        continue;
                    const float s2 = ang_vecs(xyz + ctr * 3, xyz + other * 3, xyz + last * 3, NULL);
                    if (s2 <= tor_min_sine)
                        continue;
                    float bvecs[12];
                    tor_vecs(xyz + h0 * 3, xyz + ctr * 3, xyz + other * 3, xyz + last * 3,
                        bvecs);
                    const int64_t atoms[4] = { h0, ctr, other, last };
                    acc_rank1(dim, hess_out, 4, atoms, bvecs, tor_cst * w);
                }
            }
        }
    }

    gdft_arena_free(mark);
    return 0;
}

/* Elementwise Gauss error function for the dispersion damping of gdft.chemistry.dispersion.
 *
 * np.vectorize(math.erf) is a Python-level loop over elements and costs about a microsecond each; this is one C loop
 * over contiguous floats, so the pair matrices of the EEQ charges and the damping factors are filled at memory speed.
 */

void gdft_erf(const float *vals, int64_t cnt, float *out) {
    for (int64_t i = 0; i < cnt; i++)
        out[i] = erff(vals[i]);
}

/* Geometric counterpoise (gCP) and short-range basis-set (SRB) pair-loop kernels.
 * The unequal-exponent 1s-1s Slater overlap cancels badly in float32, so scalar pair intermediates stay double while
 * inputs and the nuclear gradient array are single precision. */

static void slater_ovlp(double a, double b, double r, double tol, double *ovlp, double *deriv) {
    const double avg = 0.5 * (a + b);
    if (fabs(a - b) <= tol * avg) {
        const double sc = avg * r, dec = exp(-sc);
        *ovlp = dec * (1.0 + sc + (sc * sc) / 3.0);
        *deriv = -avg * dec * (sc + sc * sc) / 3.0;
        return;
    }
    const double delta = a * a - b * b, norm = 4.0 * pow(a * b, 1.5) / (delta * delta * delta);
    const double inv_r = 1.0 / r, ta = exp(-a * r), tb = exp(-b * r);
    const double cp = 4.0 * a * b * inv_r + b * delta, rp = 4.0 * a * b * inv_r - a * delta;
    const double d_inv = -4.0 * a * b * inv_r * inv_r;
    *ovlp = norm * (tb * cp - ta * rp);
    *deriv = norm * (tb * (d_inv - b * cp) - ta * (d_inv - a * rp));
}

int gdft_gcp_e_grad(int64_t natom, const int64_t *nums, const float *xyz, const float *slater,
    const float *incomp, const float *virt_cnts, float sigma, float alpha,
    float beta, float eta, float cut, float tol, double *e_out,
    float *grad) {
    GDFT_SPAN_FN("chem");
    GDFT_SPAN_N("natom", natom);
    double e = 0.0;
    memset(grad, 0, (size_t)(natom * 3) * sizeof(float));
    for (int64_t i = 0; i < natom; i++) {
        const int64_t zi = nums[i] - 1;
        const double em = (double)incomp[zi];
        if (em == 0.0)
            continue;
        const double ei = (double)eta * (double)slater[zi];
        for (int64_t j = 0; j < natom; j++) {
            if (j == i)
                continue;
            const double dx = (double)xyz[i * 3 + 0] - (double)xyz[j * 3 + 0];
            const double dy = (double)xyz[i * 3 + 1] - (double)xyz[j * 3 + 1];
            const double dz = (double)xyz[i * 3 + 2] - (double)xyz[j * 3 + 2];
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            if (r <= 0.0 || r > (double)cut)
                continue;
            const int64_t zj = nums[j] - 1;
            const double ej = (double)eta * (double)slater[zj];
            double ov = 0.0, dov = 0.0;
            slater_ovlp(ei, ej, r, (double)tol, &ov, &dov);
            if (ov <= 0.0)
                continue;
            const double nv = (double)virt_cnts[zj];
            const double dec = exp(-(double)alpha * pow(r, (double)beta));
            const double pair_e = (double)sigma * em * dec / sqrt(ov * nv);
            e += pair_e;
            const double d_dec = -(double)alpha * (double)beta * pow(r, (double)beta - 1.0);
            const double rad_d = pair_e * (d_dec - 0.5 * dov / ov) / r;
            const float fx = (float)(rad_d * dx), fy = (float)(rad_d * dy), fz = (float)(rad_d * dz);
            grad[i * 3 + 0] += fx;
            grad[i * 3 + 1] += fy;
            grad[i * 3 + 2] += fz;
            grad[j * 3 + 0] -= fx;
            grad[j * 3 + 1] -= fy;
            grad[j * 3 + 2] -= fz;
        }
    }
    *e_out = e;
    return 0;
}

int gdft_srb_e_grad(int64_t natom, const int64_t *nums, const float *xyz, const float *radii,
    float scl, float gamma, float cut, double *e_out, float *grad) {
    GDFT_SPAN_FN("chem");
    GDFT_SPAN_N("natom", natom);
    double e = 0.0;
    memset(grad, 0, (size_t)(natom * 3) * sizeof(float));
    for (int64_t i = 0; i < natom; i++) {
        for (int64_t j = i + 1; j < natom; j++) {
            const double dx = (double)xyz[i * 3 + 0] - (double)xyz[j * 3 + 0];
            const double dy = (double)xyz[i * 3 + 1] - (double)xyz[j * 3 + 1];
            const double dz = (double)xyz[i * 3 + 2] - (double)xyz[j * 3 + 2];
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            if (r <= 0.0 || r > (double)cut)
                continue;
            const double sum_r = (double)radii[nums[i] - 1] + (double)radii[nums[j] - 1];
            const double rate = (double)gamma * pow(sum_r, 0.75);
            const double zprod = pow((double)nums[i] * (double)nums[j], 1.5);
            const double pair_e = -(double)scl * zprod * exp(-rate * r);
            e += pair_e;
            const double rad_d = -rate * pair_e / r;
            const float fx = (float)(rad_d * dx), fy = (float)(rad_d * dy), fz = (float)(rad_d * dz);
            grad[i * 3 + 0] += fx;
            grad[i * 3 + 1] += fy;
            grad[i * 3 + 2] += fz;
            grad[j * 3 + 0] -= fx;
            grad[j * 3 + 1] -= fy;
            grad[j * 3 + 2] -= fz;
        }
    }
    *e_out = e;
    return 0;
}

/* Three-body Axilrod-Teller-Muto dispersion energy, explicit gradient, and dE/dCN over all atom triples. The loop over
 * the third atom is vectorized: positions and gradients are stored by axis and the unsymmetric slopes also
 * transposed, so every access along it is contiguous. */

typedef struct {
    int64_t n;
    const float *x; /* (3, n) */
    const float *slp_t; /* (n, n) transpose of slope */
    const float *dists, *c6, *slp, *rad;
    float scl, rad_scl, alpha;
    float *parts; /* (nthreads, stride): energy sum, (3, n) gradient, (n,) dE/dCN */
    int64_t stride, next;
} job_t;

/* All triples (i, j, k > j). */
static void pair_row(const job_t *job, int64_t i, int64_t j, float *e, float *restrict grad,
    float *restrict dcn) {
    const int64_t n = job->n;
    const float *x = job->x, *ri = job->dists + i * n, *rj = job->dists + j * n;
    const float *ci = job->c6 + i * n, *cj = job->c6 + j * n;
    const float *si = job->slp + i * n, *sj = job->slp + j * n;
    const float *ti = job->slp_t + i * n, *tj = job->slp_t + j * n;
    const float *qi = job->rad + i * n, *qj = job->rad + j * n;
    const float r1 = ri[j], cij = ci[j], rad_ij = qi[j], q1 = r1 * r1, alpha = job->alpha;
    const float inv_cij = 1.0f / cij, inv_q1 = 1.0f / q1, log_scl = gdft_log_f(job->rad_scl);
    const float sij = si[j], sji = sj[i];
    const float xi[3] = { x[i], x[n + i], x[2 * n + i] }, xj[3] = { x[j], x[n + j], x[2 * n + j] };
    float tot = 0.0f, to_i = 0.0f, to_j = 0.0f, gi[3] = { 0.0f, 0.0f, 0.0f }, gj[3] = { 0.0f, 0.0f, 0.0f };
#pragma omp simd reduction(+ : tot, to_i, to_j, gi[ : 3], gj[ : 3])
    for (int64_t k = j + 1; k < n; k++) {
        const float cjk = cj[k], cki = ci[k], product_c = cij * cjk * cki;
        const int on = product_c > 0.0f;
        const float r2 = rj[k], r3 = ri[k], q2 = r2 * r2, q3 = r3 * r3;
        const float rad = gdft_cbrt_f(rad_ij * qj[k] * qi[k]);
        const float pref = on ? job->scl * sqrtf(on ? product_c : 1.0f) : 0.0f;
        const float rat = gdft_exp_f(alpha * (log_scl + gdft_log_f(rad) - (1.0f / 3.0f) * gdft_log_f(r1 * r2 * r3)));
        const float damp = 1.0f / (1.0f + 6.0f * rat), steep = damp * damp * alpha * rat;
        const float c1 = q1 + q2 - q3, c2 = q2 + q3 - q1, c3 = q3 + q1 - q2;
        const float squares = q1 * q2 * q3, inv3 = 1.0f / (r1 * r2 * r3 * squares), inv5 = inv3 / squares;
        const float prod = c1 * c2 * c3, ang = 0.375f * prod * inv5 + inv3;
        const float term = pref * damp * ang;
        const float d1 = c2 * c3 - c1 * c3 + c1 * c2, d2 = c2 * c3 + c1 * c3 - c1 * c2;
        const float d3 = -c2 * c3 + c1 * c3 + c1 * c2;
        const float inv_q2 = 1.0f / q2, inv_q3 = 1.0f / q3;
#define EDGE_FORCE(d, inv) \
    (2.0f * pref * (damp * (0.375f * ((d) * inv5 - 2.5f * prod * inv5 * (inv)) - 1.5f * inv3 * (inv)) + steep * (inv) * ang))
        const float f1 = EDGE_FORCE(d1, inv_q1), f2 = EDGE_FORCE(d2, inv_q2),
                    f3 = EDGE_FORCE(d3, inv_q3);
#undef EDGE_FORCE
        const float inv_cjk = on ? 1.0f / (on ? cjk : 1.0f) : 0.0f, inv_cki = on ? 1.0f / (on ? cki : 1.0f) : 0.0f;
        tot += term;
        to_i += 0.5f * term * (sij * inv_cij + si[k] * inv_cki);
        to_j += 0.5f * term * (sji * inv_cij + sj[k] * inv_cjk);
        dcn[k] += 0.5f * term * (tj[k] * inv_cjk + ti[k] * inv_cki);
        for (int a = 0; a < 3; a++) {
            const float xk = x[a * n + k];
            const float e1 = xi[a] - xj[a], e2 = xj[a] - xk, e3 = xk - xi[a];
            gi[a] += f1 * e1 - f3 * e3;
            gj[a] += -f1 * e1 + f2 * e2;
            grad[a * n + k] += -f2 * e2 + f3 * e3;
        }
    }
    *e += tot;
    dcn[i] += to_i;
    dcn[j] += to_j;
    for (int a = 0; a < 3; a++) {
        grad[a * n + i] += gi[a];
        grad[a * n + j] += gj[a];
    }
}

static void wrk(void *ctx, int thr) {
    job_t *job = ctx;
    const int64_t n = job->n;
    float *e = job->parts + (size_t)thr * job->stride;
    FOR_EACH(i, job->next, n - 2) {
        for (int64_t j = i + 1; j < n - 1; j++)
            pair_row(job, i, j, e, e + 1, e + 1 + 3 * n);
    }
}

/* x: (n, 3); distances, c6, slope, radii: (n, n), all but slope symmetric. gradient: (n, 3); dcn: (n,). */
int gdft_3body(int64_t n, const float *x, const float *dists, const float *c6, const float *slp,
    const float *radii, float scl, float rad_scl, float alpha, int nthreads, float *e,
    float *grad, float *dcn) {
    GDFT_SPAN_FN("chem");
    GDFT_SPAN_N("n", n);
    const int64_t stride = (1 + 4 * n + 7) / 8 * 8;
    float *shr = scr(0, n * n + 3 * n);
    float *slp_t = shr + 3 * n;
    for (int64_t i = 0; i < n; i++) {
        for (int a = 0; a < 3; a++)
            shr[a * n + i] = x[3 * i + a];
        for (int64_t k = 0; k < n; k++)
            slp_t[i * n + k] = slp[k * n + i];
    }
    job_t job = { n, shr, slp_t, dists, c6, slp, radii, scl, rad_scl,
        alpha, dscr_zero(1, nthreads * stride), stride, 0 };
    parallel_run(nthreads, wrk, &job);
    *e = 0.0f;
    memset(grad, 0, (size_t)(3 * n) * sizeof(float));
    memset(dcn, 0, (size_t)n * sizeof(float));
    for (int t = 0; t < nthreads; t++) {
        const float *part = job.parts + (size_t)t * stride;
        *e += part[0];
        for (int64_t i = 0; i < n; i++) {
            for (int a = 0; a < 3; a++)
                grad[3 * i + a] += part[1 + a * n + i];
            dcn[i] += part[1 + 3 * n + i];
        }
    }
    return 0;
}
