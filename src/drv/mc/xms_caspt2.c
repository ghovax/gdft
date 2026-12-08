/* Native C11 Extended Multi-State CASPT2 (XMS-CASPT2) in the semi-canonical MO basis. */
#include "gdft/gdft_arena.h"
#include "gdft/gdft_corr.h"
#include "gdft/gdft_trc.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    _XMS_MAXORB = 14,
    _XMS_MAXSTR = 1 << _XMS_MAXORB,
    _XMS_MAXDET = 16384,
    _XMS_CI_MAXIT = 128,
    _XMS_EIGH_MAXIT = 64
};

static const double _XMS_CI_TOL_DEF = 1e-12;
static const double _XMS_ZERO_TOL = 1e-14;

static inline int xms_popcnt(uint32_t x) { return __builtin_popcount(x); }
static inline int xms_ctz(uint32_t x) { return __builtin_ctz(x); }

static inline double xms_parity_single(uint32_t str, int p) {
    const uint32_t mask = (1u << p) - 1u;
    return (xms_popcnt(str & mask) & 1) ? -1.0 : 1.0;
}

static inline double xms_parity_between(uint32_t str, int p, int q) {
    const int lo = p < q ? p : q;
    const int hi = p < q ? q : p;
    const uint32_t mask = ((1u << hi) - 1u) & ~((1u << (lo + 1)) - 1u);
    return (xms_popcnt(str & mask) & 1) ? -1.0 : 1.0;
}

static inline double xms_inv_denom(double d, double shift_r, double shift_i) {
    if (shift_i > 0.0)
        return d / (d * d + shift_i * shift_i);
    if (shift_r > 0.0) {
        const double ds = d + shift_r;
        return d / (ds * ds);
    }
    return (fabs(d) > _XMS_ZERO_TOL) ? (1.0 / d) : 0.0;
}

static int xms_gen_strings(int n, int k, uint32_t *out, int cap) {
    if (k < 0 || k > n)
        return 0;
    if (k == 0) {
        if (cap > 0)
            out[0] = 0u;
        return 1;
    }
    int cnt = 0;
    uint32_t v = (1u << k) - 1u;
    const uint32_t lim = 1u << n;
    while (v < lim && cnt < cap) {
        out[cnt++] = v;
        const uint32_t c = v & (~v + 1u);
        const uint32_t r = v + c;
        v = (((r ^ v) >> 2) / c) | r;
    }
    return cnt;
}

static int xms_str_index(const uint32_t *strs, int nstr, uint32_t val) {
    int lo = 0, hi = nstr - 1;
    while (lo <= hi) {
        const int mid = lo + ((hi - lo) >> 1);
        if (strs[mid] == val)
            return mid;
        if (strs[mid] < val)
            lo = mid + 1;
        else
            hi = mid - 1;
    }
    return -1;
}

/* Symmetric eigensolver (Householder tridiagonalization + implicit QL shift).
 * Overwrites `a` (n x n, row-major) with eigenvectors stored as columns (`a[i*n + k]` is component i of mode k),
 * and writes ascending eigenvalues to `w`. */
static int xms_sym_eigh(int n, double *a, double *w) {
    if (n <= 0)
        return 0;
    if (n == 1) {
        w[0] = a[0];
        a[0] = 1.0;
        return 0;
    }
    const gdft_mark mk = gdft_arena_mark();
    double *e = gdft_take_zeros((size_t)n * sizeof(double));
    if (!e) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int i = n - 1; i > 0; i--) {
        const int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++)
                scale += fabs(a[i * n + k]);
            if (scale == 0.0) {
                e[i] = a[i * n + l];
            } else {
                for (int k = 0; k <= l; k++) {
                    a[i * n + k] /= scale;
                    h += a[i * n + k] * a[i * n + k];
                }
                double f = a[i * n + l];
                double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                a[i * n + l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; j++) {
                    a[j * n + i] = a[i * n + j] / h;
                    g = 0.0;
                    for (int k = 0; k <= j; k++)
                        g += a[j * n + k] * a[i * n + k];
                    for (int k = j + 1; k <= l; k++)
                        g += a[k * n + j] * a[i * n + k];
                    e[j] = g / h;
                    f += e[j] * a[i * n + j];
                }
                const double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    f = a[i * n + j];
                    g = e[j] - hh * f;
                    e[j] = g;
                    for (int k = 0; k <= j; k++)
                        a[j * n + k] -= (f * e[k] + g * a[i * n + k]);
                }
            }
        } else {
            e[i] = a[i * n + l];
        }
        w[i] = h;
    }
    w[0] = 0.0;
    e[0] = 0.0;
    for (int i = 0; i < n; i++) {
        const int l = i - 1;
        if (w[i] != 0.0) {
            for (int j = 0; j <= l; j++) {
                double g = 0.0;
                for (int k = 0; k <= l; k++)
                    g += a[i * n + k] * a[k * n + j];
                for (int k = 0; k <= l; k++)
                    a[k * n + j] -= g * a[k * n + i];
            }
        }
        w[i] = a[i * n + i];
        a[i * n + i] = 1.0;
        for (int j = 0; j <= l; j++)
            a[j * n + i] = a[i * n + j] = 0.0;
    }
    for (int i = 1; i < n; i++)
        e[i - 1] = e[i];
    e[n - 1] = 0.0;
    for (int l = 0; l < n; l++) {
        int iter = 0;
        for (;;) {
            int m = l;
            for (; m < n - 1; m++) {
                const double dd = fabs(w[m]) + fabs(w[m + 1]);
                if (fabs(e[m]) <= 1e-15 * dd)
                    break;
            }
            if (m == l)
                break;
            if (++iter > _XMS_EIGH_MAXIT) {
                gdft_arena_free(mk);
                return -1;
            }
            double g = (w[l + 1] - w[l]) / (2.0 * e[l]);
            double r = hypot(g, 1.0);
            g = w[m] - w[l] + e[l] / (g + (g >= 0.0 ? fabs(r) : -fabs(r)));
            double s = 1.0, c = 1.0, p = 0.0;
            int i;
            for (i = m - 1; i >= l; i--) {
                double f = s * e[i];
                const double b = c * e[i];
                r = hypot(f, g);
                e[i + 1] = r;
                if (r == 0.0) {
                    w[i + 1] -= p;
                    e[m] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = w[i + 1] - p;
                r = (w[i] - g) * s + 2.0 * c * b;
                p = s * r;
                w[i + 1] = g + p;
                g = c * r - b;
                for (int k = 0; k < n; k++) {
                    f = a[k * n + (i + 1)];
                    a[k * n + (i + 1)] = s * a[k * n + i] + c * f;
                    a[k * n + i] = c * a[k * n + i] - s * f;
                }
            }
            if (r == 0.0 && i >= l)
                continue;
            w[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    for (int i = 0; i < n - 1; i++) {
        int k = i;
        double p = w[i];
        for (int j = i + 1; j < n; j++) {
            if (w[j] < p) {
                k = j;
                p = w[j];
            }
        }
        if (k != i) {
            w[k] = w[i];
            w[i] = p;
            for (int j = 0; j < n; j++) {
                const double tmp = a[j * n + i];
                a[j * n + i] = a[j * n + k];
                a[j * n + k] = tmp;
            }
        }
    }
    gdft_arena_free(mk);
    return 0;
}

static inline double xms_eri_df(const double *b_mo, int nfit, int nmo, int p, int q, int r, int s) {
    const int64_t pq = (int64_t)p * nmo + q;
    const int64_t rs = (int64_t)r * nmo + s;
    const int64_t stride = (int64_t)nmo * nmo;
    double sum = 0.0;
    for (int P = 0; P < nfit; P++)
        sum += b_mo[P * stride + pq] * b_mo[P * stride + rs];
    return sum;
}

static double xms_det_h(uint32_t ai, uint32_t bi, uint32_t aj, uint32_t bj, int norb,
    const double *h1, const double *eri) {
    const uint32_t da = ai ^ aj, db = bi ^ bj;
    const int na = xms_popcnt(da) / 2, nb = xms_popcnt(db) / 2, nex = na + nb;
    if (nex > 2)
        return 0.0;
    const int n2 = norb * norb;
    if (nex == 0) {
        double e = 0.0;
        for (uint32_t s = ai; s; s &= s - 1u) {
            const int p = xms_ctz(s);
            e += h1[p * norb + p];
            for (uint32_t t = ai; t; t &= t - 1u) {
                const int q = xms_ctz(t);
                if (q > p)
                    e += eri[(p * norb + p) * n2 + q * norb + q] - eri[(p * norb + q) * n2 + q * norb + p];
            }
            for (uint32_t t = bi; t; t &= t - 1u) {
                const int q = xms_ctz(t);
                e += eri[(p * norb + p) * n2 + q * norb + q];
            }
        }
        for (uint32_t s = bi; s; s &= s - 1u) {
            const int p = xms_ctz(s);
            e += h1[p * norb + p];
            for (uint32_t t = bi; t; t &= t - 1u) {
                const int q = xms_ctz(t);
                if (q > p)
                    e += eri[(p * norb + p) * n2 + q * norb + q] - eri[(p * norb + q) * n2 + q * norb + p];
            }
        }
        return e;
    }
    if (nex == 1) {
        const uint32_t same = na ? ai : bi, diff = na ? da : db, opp = na ? bi : ai;
        const int p = xms_ctz(same & diff), q = xms_ctz((~same) & diff);
        double val = h1[p * norb + q];
        for (uint32_t s = same & ~(1u << p); s; s &= s - 1u) {
            const int r = xms_ctz(s);
            val += eri[(p * norb + q) * n2 + r * norb + r] - eri[(p * norb + r) * n2 + r * norb + q];
        }
        for (uint32_t s = opp; s; s &= s - 1u) {
            const int r = xms_ctz(s);
            val += eri[(p * norb + q) * n2 + r * norb + r];
        }
        return xms_parity_between(same, p, q) * val;
    }
    if (na == 1 && nb == 1) {
        const int pa = xms_ctz(ai & da), qa = xms_ctz(aj & da);
        const int pb = xms_ctz(bi & db), qb = xms_ctz(bj & db);
        return xms_parity_between(ai, pa, qa) * xms_parity_between(bi, pb, qb)
            * eri[(pa * norb + qa) * n2 + pb * norb + qb];
    }
    const uint32_t si = na == 2 ? ai : bi, sj = na == 2 ? aj : bj, diff = na == 2 ? da : db;
    uint32_t rm = si & diff, ad = sj & diff;
    const int p = xms_ctz(rm);
    rm &= rm - 1u;
    const int q = xms_ctz(rm);
    const int r = xms_ctz(ad);
    ad &= ad - 1u;
    const int s = xms_ctz(ad);
    const double sgn = xms_parity_between(si, p, r) * xms_parity_between((si ^ (1u << p)) | (1u << r), q, s);
    return sgn * (eri[(p * norb + r) * n2 + q * norb + s] - eri[(p * norb + s) * n2 + q * norb + r]);
}

/* Solve active-space CASCI for lowest `nstates` roots. Writes `e_cas` (nstates) and `ci_vecs` (ndet x nstates,
 * column-major by state: ci_vecs[det * nstates + M]). */
static int xms_solve_casci(int ncas, int nsa, int nsb, const uint32_t *astr, const uint32_t *bstr,
    const double *h1_act, const double *eri_act, double e_core, int nstates, double *e_cas, double *ci_vecs) {
    GDFT_SPAN_STAGE(sp, "mc", "xms_casci");
    const int ndet = nsa * nsb;
    const gdft_mark mk = gdft_arena_mark();
    double *H = gdft_take((size_t)ndet * ndet * sizeof(double));
    double *evals = gdft_take((size_t)ndet * sizeof(double));
    if (!H || !evals) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int I = 0; I < ndet; I++) {
        const uint32_t ai = astr[I / nsb], bi = bstr[I % nsb];
        for (int J = I; J < ndet; J++) {
            const uint32_t aj = astr[J / nsb], bj = bstr[J % nsb];
            const double v = xms_det_h(ai, bi, aj, bj, ncas, h1_act, eri_act);
            H[I * ndet + J] = v;
            H[J * ndet + I] = v;
        }
    }
    if (xms_sym_eigh(ndet, H, evals) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int M = 0; M < nstates; M++) {
        e_cas[M] = e_core + evals[M];
        for (int I = 0; I < ndet; I++)
            ci_vecs[I * nstates + M] = H[I * ndet + M];
    }
    gdft_arena_free(mk);
    return 0;
}

/* Build core inactive Fock F_core (nmo x nmo) and core energy E_core. */
static void xms_build_fcore(int nmo, int ncore, int nfit, double e_nuc,
    const double *h1_mo, const double *b_mo, double *f_core, double *e_core_out) {
    const int64_t mm = (int64_t)nmo * nmo;
    memcpy(f_core, h1_mo, (size_t)mm * sizeof(double));
    const gdft_mark mk = gdft_arena_mark();
    double *tr_c = gdft_take_zeros((size_t)nfit * sizeof(double));
    for (int P = 0; P < nfit; P++) {
        const double *bp = b_mo + P * mm;
        double s = 0.0;
        for (int i = 0; i < ncore; i++)
            s += bp[i * nmo + i];
        tr_c[P] = 2.0 * s;
    }
    for (int P = 0; P < nfit; P++) {
        const double *bp = b_mo + P * mm;
        const double w = tr_c[P];
        for (int64_t pq = 0; pq < mm; pq++)
            f_core[pq] += w * bp[pq];
        for (int p = 0; p < nmo; p++) {
            for (int q = 0; q <= p; q++) {
                double ex = 0.0;
                for (int i = 0; i < ncore; i++)
                    ex += bp[p * nmo + i] * bp[q * nmo + i];
                f_core[p * nmo + q] -= ex;
                if (p != q)
                    f_core[q * nmo + p] -= ex;
            }
        }
    }
    double ec = e_nuc;
    for (int i = 0; i < ncore; i++)
        ec += h1_mo[i * nmo + i] + f_core[i * nmo + i];
    *e_core_out = ec;
    gdft_arena_free(mk);
}

/* Compute transition 1-RDMs gamma[M, N, t, u] = <Psi_M | E_{tu} | Psi_N> and state-averaged 1-RDM D_SA[t, u]. */
static void xms_compute_trdm1(int ncas, int nsa, int nsb, const uint32_t *astr, const uint32_t *bstr,
    int nstates, const double *ci_vecs, double *trdm1, double *d_sa) {
    const int nc2 = ncas * ncas;
    const int ndet = nsa * nsb;
    memset(trdm1, 0, (size_t)nstates * nstates * nc2 * sizeof(double));
    memset(d_sa, 0, (size_t)nc2 * sizeof(double));
    for (int ia = 0; ia < nsa; ia++) {
        const uint32_t sa = astr[ia];
        for (int ib = 0; ib < nsb; ib++) {
            const uint32_t sb = bstr[ib];
            const int I = ia * nsb + ib;
            const double *ci = ci_vecs + I * nstates;
            /* Diagonal t == u */
            for (uint32_t s = sa; s; s &= s - 1u) {
                const int t = xms_ctz(s);
                for (int M = 0; M < nstates; M++)
                    for (int N = 0; N < nstates; N++)
                        trdm1[(M * nstates + N) * nc2 + t * ncas + t] += ci[M] * ci[N];
            }
            for (uint32_t s = sb; s; s &= s - 1u) {
                const int t = xms_ctz(s);
                for (int M = 0; M < nstates; M++)
                    for (int N = 0; N < nstates; N++)
                        trdm1[(M * nstates + N) * nc2 + t * ncas + t] += ci[M] * ci[N];
            }
            /* Alpha single excitations u -> t */
            for (uint32_t s = sa; s; s &= s - 1u) {
                const int u = xms_ctz(s);
                const uint32_t rem = sa ^ (1u << u);
                for (int t = 0; t < ncas; t++) {
                    if (t == u || (rem & (1u << t)))
                        continue;
                    const uint32_t sa2 = rem | (1u << t);
                    const int ia2 = xms_str_index(astr, nsa, sa2);
                    if (ia2 < 0)
                        continue;
                    const double sgn = xms_parity_between(sa, u, t);
                    const double *cj = ci_vecs + (ia2 * nsb + ib) * nstates;
                    for (int M = 0; M < nstates; M++)
                        for (int N = 0; N < nstates; N++)
                            trdm1[(M * nstates + N) * nc2 + t * ncas + u] += sgn * cj[M] * ci[N];
                }
            }
            /* Beta single excitations u -> t */
            for (uint32_t s = sb; s; s &= s - 1u) {
                const int u = xms_ctz(s);
                const uint32_t rem = sb ^ (1u << u);
                for (int t = 0; t < ncas; t++) {
                    if (t == u || (rem & (1u << t)))
                        continue;
                    const uint32_t sb2 = rem | (1u << t);
                    const int ib2 = xms_str_index(bstr, nsb, sb2);
                    if (ib2 < 0)
                        continue;
                    const double sgn = xms_parity_between(sb, u, t);
                    const double *cj = ci_vecs + (ia * nsb + ib2) * nstates;
                    for (int M = 0; M < nstates; M++)
                        for (int N = 0; N < nstates; N++)
                            trdm1[(M * nstates + N) * nc2 + t * ncas + u] += sgn * cj[M] * ci[N];
                }
            }
        }
    }
    const double inv_ns = 1.0 / (double)nstates;
    for (int M = 0; M < nstates; M++)
        for (int tu = 0; tu < nc2; tu++)
            d_sa[tu] += inv_ns * trdm1[(M * nstates + M) * nc2 + tu];
    (void)ndet;
}

/* Build state-averaged generalized Fock F_SA = F_core + F_act(D_SA). */
static void xms_build_fsa(int nmo, int ncore, int ncas, int nfit,
    const double *f_core, const double *b_mo, const double *d_sa, double *f_sa) {
    const int64_t mm = (int64_t)nmo * nmo;
    memcpy(f_sa, f_core, (size_t)mm * sizeof(double));
    if (ncas <= 0)
        return;
    const gdft_mark mk = gdft_arena_mark();
    double *wd = gdft_take((size_t)nmo * ncas * sizeof(double));
    for (int P = 0; P < nfit; P++) {
        const double *bp = b_mo + P * mm;
        double tr = 0.0;
        for (int t = 0; t < ncas; t++)
            for (int u = 0; u < ncas; u++)
                tr += d_sa[t * ncas + u] * bp[(ncore + t) * nmo + (ncore + u)];
        for (int64_t pq = 0; pq < mm; pq++)
            f_sa[pq] += tr * bp[pq];
        for (int p = 0; p < nmo; p++) {
            for (int t = 0; t < ncas; t++) {
                double s = 0.0;
                for (int u = 0; u < ncas; u++)
                    s += bp[p * nmo + (ncore + u)] * d_sa[u * ncas + t];
                wd[p * ncas + t] = s;
            }
        }
        for (int p = 0; p < nmo; p++) {
            for (int q = 0; q <= p; q++) {
                double ex = 0.0;
                for (int t = 0; t < ncas; t++)
                    ex += wd[p * ncas + t] * bp[q * nmo + (ncore + t)];
                f_sa[p * nmo + q] -= 0.5 * ex;
                if (p != q)
                    f_sa[q * nmo + p] -= 0.5 * ex;
            }
        }
    }
    gdft_arena_free(mk);
}

/* Rotate an nmo x nmo matrix M -> U^T M U where U is block-diagonal (core, active, virt). */
static void xms_rot_mat(int nmo, const double *U, double *M) {
    const gdft_mark mk = gdft_arena_mark();
    const int64_t mm = (int64_t)nmo * nmo;
    double *tmp = gdft_take((size_t)mm * sizeof(double));
    for (int i = 0; i < nmo; i++) {
        for (int j = 0; j < nmo; j++) {
            double s = 0.0;
            for (int k = 0; k < nmo; k++)
                s += M[i * nmo + k] * U[k * nmo + j];
            tmp[i * nmo + j] = s;
        }
    }
    for (int i = 0; i < nmo; i++) {
        for (int j = 0; j < nmo; j++) {
            double s = 0.0;
            for (int k = 0; k < nmo; k++)
                s += U[k * nmo + i] * tmp[k * nmo + j];
            M[i * nmo + j] = s;
        }
    }
    gdft_arena_free(mk);
}

/* Build 1-electron annihilation tensor A[M, det_m, t] = <det_m | c_{t,spin} | Psi_M>
 * where spin == 0 removes alpha and spin == 1 removes beta. */
static void xms_build_ann1(int ncas, int nsa, int nsb, const uint32_t *astr, const uint32_t *bstr,
    int nsa_m, int nsb_m, const uint32_t *astr_m, const uint32_t *bstr_m, int spin,
    int nstates, const double *ci_rot, double *ann1) {
    const int ndet_m = nsa_m * nsb_m;
    memset(ann1, 0, (size_t)nstates * ndet_m * ncas * sizeof(double));
    for (int ia = 0; ia < nsa; ia++) {
        for (int ib = 0; ib < nsb; ib++) {
            const double *c = ci_rot + (ia * nsb + ib) * nstates;
            const uint32_t str = (spin == 0) ? astr[ia] : bstr[ib];
            for (uint32_t s = str; s; s &= s - 1u) {
                const int t = xms_ctz(s);
                const uint32_t rem = str ^ (1u << t);
                const double sgn = xms_parity_single(str, t);
                int idx_m;
                if (spin == 0) {
                    const int ia_m = xms_str_index(astr_m, nsa_m, rem);
                    idx_m = ia_m * nsb_m + ib;
                } else {
                    const int ib_m = xms_str_index(bstr_m, nsb_m, rem);
                    idx_m = ia * nsb_m + ib_m;
                }
                for (int M = 0; M < nstates; M++)
                    ann1[(M * ndet_m + idx_m) * ncas + t] += sgn * c[M];
            }
        }
    }
}

/* Build 1-electron creation tensor C[M, det_p, t] = <det_p | c^+_{t,spin} | Psi_M>. */
static void xms_build_cre1(int ncas, int nsa, int nsb, const uint32_t *astr, const uint32_t *bstr,
    int nsa_p, int nsb_p, const uint32_t *astr_p, const uint32_t *bstr_p, int spin,
    int nstates, const double *ci_rot, double *cre1) {
    const int ndet_p = nsa_p * nsb_p;
    memset(cre1, 0, (size_t)nstates * ndet_p * ncas * sizeof(double));
    for (int ia = 0; ia < nsa; ia++) {
        for (int ib = 0; ib < nsb; ib++) {
            const double *c = ci_rot + (ia * nsb + ib) * nstates;
            const uint32_t str = (spin == 0) ? astr[ia] : bstr[ib];
            for (int t = 0; t < ncas; t++) {
                if (str & (1u << t))
                    continue;
                const uint32_t add = str | (1u << t);
                const double sgn = xms_parity_single(str, t);
                int idx_p;
                if (spin == 0) {
                    const int ia_p = xms_str_index(astr_p, nsa_p, add);
                    idx_p = ia_p * nsb_p + ib;
                } else {
                    const int ib_p = xms_str_index(bstr_p, nsb_p, add);
                    idx_p = ia * nsb_p + ib_p;
                }
                for (int M = 0; M < nstates; M++)
                    cre1[(M * ndet_p + idx_p) * ncas + t] += sgn * c[M];
            }
        }
    }
}

static inline double xms_det_fock(uint32_t sa, uint32_t sb, const double *eps_act) {
    double f = 0.0;
    for (uint32_t s = sa; s; s &= s - 1u)
        f += eps_act[xms_ctz(s)];
    for (uint32_t s = sb; s; s &= s - 1u)
        f += eps_act[xms_ctz(s)];
    return f;
}

static inline void xms_accum_heff(int nstates, const double *v_m, const double *d_n,
    double shift_r, double shift_i, double *h2) {
    for (int N = 0; N < nstates; N++) {
        const double w = xms_inv_denom(d_n[N], shift_r, shift_i);
        const double vn_w = v_m[N] * w;
        for (int M = 0; M < nstates; M++)
            h2[M * nstates + N] -= v_m[M] * vn_w;
    }
}

/* Class H: core-core -> virt-virt (exact closed-shell MP2 pair algebra). */
static void xms_class_h(int nmo, int ncore, int ncas, int nvirt, int nfit, int nstates,
    const double *b_mo, const double *eps, double shift_r, double shift_i, double *h2) {
    if (ncore <= 0 || nvirt <= 0)
        return;
    const int voff = ncore + ncas;
    double e_h = 0.0;
    for (int i = 0; i < ncore; i++) {
        for (int j = 0; j < ncore; j++) {
            for (int a = 0; a < nvirt; a++) {
                for (int b = 0; b < nvirt; b++) {
                    const double iajb = xms_eri_df(b_mo, nfit, nmo, i, voff + a, j, voff + b);
                    const double ibja = xms_eri_df(b_mo, nfit, nmo, i, voff + b, j, voff + a);
                    const double d = eps[voff + a] + eps[voff + b] - eps[i] - eps[j];
                    e_h -= iajb * (2.0 * iajb - ibja) * xms_inv_denom(d, shift_r, shift_i);
                }
            }
        }
    }
    for (int M = 0; M < nstates; M++)
        h2[M * nstates + M] += e_h;
}

/* Class G: core-act -> virt-virt. */
static void xms_class_g(int nmo, int ncore, int ncas, int nvirt, int nfit, int nstates,
    int na, int nb, int nsa, int nsb, const uint32_t *astr, const uint32_t *bstr,
    const double *b_mo, const double *eps, const double *e0_act, const double *ci_rot,
    double shift_r, double shift_i, double *h2) {
    if (ncore <= 0 || ncas <= 0 || nvirt <= 0)
        return;
    const int voff = ncore + ncas;
    const gdft_mark mk = gdft_arena_mark();
    uint32_t *s_m = gdft_take((size_t)_XMS_MAXSTR * sizeof(uint32_t));
    double *vm = gdft_take((size_t)nstates * sizeof(double));
    double *dn = gdft_take((size_t)nstates * sizeof(double));
    for (int spin = 0; spin < 2; spin++) {
        const int nk = (spin == 0) ? (na - 1) : (nb - 1);
        if (nk < 0)
            continue;
        const int ns_m = xms_gen_strings(ncas, nk, s_m, _XMS_MAXSTR);
        const int nsa_m = (spin == 0) ? ns_m : nsa;
        const int nsb_m = (spin == 0) ? nsb : ns_m;
        const uint32_t *am = (spin == 0) ? s_m : astr;
        const uint32_t *bm = (spin == 0) ? bstr : s_m;
        const int ndet_m = nsa_m * nsb_m;
        const gdft_mark mk2 = gdft_arena_mark();
        double *ann1 = gdft_take((size_t)nstates * ndet_m * ncas * sizeof(double));
        double *fdet = gdft_take((size_t)ndet_m * sizeof(double));
        xms_build_ann1(ncas, nsa, nsb, astr, bstr, nsa_m, nsb_m, am, bm, spin, nstates, ci_rot, ann1);
        for (int ia = 0; ia < nsa_m; ia++)
            for (int ib = 0; ib < nsb_m; ib++)
                fdet[ia * nsb_m + ib] = xms_det_fock(am[ia], bm[ib], eps + ncore);
        for (int i = 0; i < ncore; i++) {
            for (int a = 0; a < nvirt; a++) {
                for (int b = 0; b < nvirt; b++) {
                    double k_opp[14], k_same[14];
                    for (int t = 0; t < ncas; t++) {
                        const double aibt = xms_eri_df(b_mo, nfit, nmo, voff + a, i, voff + b, ncore + t);
                        k_opp[t] = aibt;
                        if (a < b) {
                            const double biat = xms_eri_df(b_mo, nfit, nmo, voff + b, i, voff + a, ncore + t);
                            k_same[t] = aibt - biat;
                        }
                    }
                    const double de_ext = eps[voff + a] + eps[voff + b] - eps[i];
                    for (int mu = 0; mu < ndet_m; mu++) {
                        for (int N = 0; N < nstates; N++)
                            dn[N] = de_ext + fdet[mu] - e0_act[N];
                        /* Opposite spin (all a, b) */
                        for (int M = 0; M < nstates; M++) {
                            const double *am_row = ann1 + (M * ndet_m + mu) * ncas;
                            double s = 0.0;
                            for (int t = 0; t < ncas; t++)
                                s += am_row[t] * k_opp[t];
                            vm[M] = s;
                        }
                        xms_accum_heff(nstates, vm, dn, shift_r, shift_i, h2);
                        /* Same spin (a < b) */
                        if (a < b) {
                            for (int M = 0; M < nstates; M++) {
                                const double *am_row = ann1 + (M * ndet_m + mu) * ncas;
                                double s = 0.0;
                                for (int t = 0; t < ncas; t++)
                                    s += am_row[t] * k_same[t];
                                vm[M] = s;
                            }
                            xms_accum_heff(nstates, vm, dn, shift_r, shift_i, h2);
                        }
                    }
                }
            }
        }
        gdft_arena_free(mk2);
    }
    gdft_arena_free(mk);
}

/* Class F: core-core -> act-virt. */
static void xms_class_f(int nmo, int ncore, int ncas, int nvirt, int nfit, int nstates,
    int na, int nb, int nsa, int nsb, const uint32_t *astr, const uint32_t *bstr,
    const double *b_mo, const double *eps, const double *e0_act, const double *ci_rot,
    double shift_r, double shift_i, double *h2) {
    if (ncore <= 0 || ncas <= 0 || nvirt <= 0)
        return;
    const int voff = ncore + ncas;
    const gdft_mark mk = gdft_arena_mark();
    uint32_t *s_p = gdft_take((size_t)_XMS_MAXSTR * sizeof(uint32_t));
    double *vm = gdft_take((size_t)nstates * sizeof(double));
    double *dn = gdft_take((size_t)nstates * sizeof(double));
    for (int spin = 0; spin < 2; spin++) {
        const int nk = (spin == 0) ? (na + 1) : (nb + 1);
        if (nk > ncas)
            continue;
        const int ns_p = xms_gen_strings(ncas, nk, s_p, _XMS_MAXSTR);
        const int nsa_p = (spin == 0) ? ns_p : nsa;
        const int nsb_p = (spin == 0) ? nsb : ns_p;
        const uint32_t *ap = (spin == 0) ? s_p : astr;
        const uint32_t *bp = (spin == 0) ? bstr : s_p;
        const int ndet_p = nsa_p * nsb_p;
        const gdft_mark mk2 = gdft_arena_mark();
        double *cre1 = gdft_take((size_t)nstates * ndet_p * ncas * sizeof(double));
        double *fdet = gdft_take((size_t)ndet_p * sizeof(double));
        xms_build_cre1(ncas, nsa, nsb, astr, bstr, nsa_p, nsb_p, ap, bp, spin, nstates, ci_rot, cre1);
        for (int ia = 0; ia < nsa_p; ia++)
            for (int ib = 0; ib < nsb_p; ib++)
                fdet[ia * nsb_p + ib] = xms_det_fock(ap[ia], bp[ib], eps + ncore);
        for (int i = 0; i < ncore; i++) {
            for (int j = 0; j < ncore; j++) {
                for (int a = 0; a < nvirt; a++) {
                    double k_opp[14], k_same[14];
                    for (int t = 0; t < ncas; t++) {
                        const double aitj = xms_eri_df(b_mo, nfit, nmo, voff + a, i, ncore + t, j);
                        k_opp[t] = aitj;
                        if (i < j) {
                            const double ajti = xms_eri_df(b_mo, nfit, nmo, voff + a, j, ncore + t, i);
                            k_same[t] = aitj - ajti;
                        }
                    }
                    const double de_ext = eps[voff + a] - eps[i] - eps[j];
                    for (int nu = 0; nu < ndet_p; nu++) {
                        for (int N = 0; N < nstates; N++)
                            dn[N] = de_ext + fdet[nu] - e0_act[N];
                        for (int M = 0; M < nstates; M++) {
                            const double *cm = cre1 + (M * ndet_p + nu) * ncas;
                            double s = 0.0;
                            for (int t = 0; t < ncas; t++)
                                s += cm[t] * k_opp[t];
                            vm[M] = s;
                        }
                        xms_accum_heff(nstates, vm, dn, shift_r, shift_i, h2);
                        if (i < j) {
                            for (int M = 0; M < nstates; M++) {
                                const double *cm = cre1 + (M * ndet_p + nu) * ncas;
                                double s = 0.0;
                                for (int t = 0; t < ncas; t++)
                                    s += cm[t] * k_same[t];
                                vm[M] = s;
                            }
                            xms_accum_heff(nstates, vm, dn, shift_r, shift_i, h2);
                        }
                    }
                }
            }
        }
        gdft_arena_free(mk2);
    }
    gdft_arena_free(mk);
}

/* Class E: act-act -> virt-virt (aa, bb, ab spin sectors). */
static void xms_class_e(int nmo, int ncore, int ncas, int nvirt, int nfit, int nstates,
    int na, int nb, int nsa, int nsb, const uint32_t *astr, const uint32_t *bstr,
    const double *b_mo, const double *eps, const double *e0_act, const double *ci_rot,
    double shift_r, double shift_i, double *h2) {
    if (ncas <= 0 || nvirt <= 0)
        return;
    const int voff = ncore + ncas;
    const int nc2 = ncas * ncas;
    const gdft_mark mk = gdft_arena_mark();
    uint32_t *s1 = gdft_take((size_t)_XMS_MAXSTR * sizeof(uint32_t));
    uint32_t *s2 = gdft_take((size_t)_XMS_MAXSTR * sizeof(uint32_t));
    double *vm = gdft_take((size_t)nstates * sizeof(double));
    double *dn = gdft_take((size_t)nstates * sizeof(double));
    /* Opposite-spin alpha-beta sector */
    if (na >= 1 && nb >= 1) {
        const int nsa_m = xms_gen_strings(ncas, na - 1, s1, _XMS_MAXSTR);
        const int nsb_m = xms_gen_strings(ncas, nb - 1, s2, _XMS_MAXSTR);
        const int ndet_m = nsa_m * nsb_m;
        const gdft_mark mk2 = gdft_arena_mark();
        double *ann2 = gdft_take_zeros((size_t)nstates * ndet_m * nc2 * sizeof(double));
        double *fdet = gdft_take((size_t)ndet_m * sizeof(double));
        for (int ia = 0; ia < nsa_m; ia++)
            for (int ib = 0; ib < nsb_m; ib++)
                fdet[ia * nsb_m + ib] = xms_det_fock(s1[ia], s2[ib], eps + ncore);
        for (int ia = 0; ia < nsa; ia++) {
            const uint32_t sa = astr[ia];
            for (uint32_t xa = sa; xa; xa &= xa - 1u) {
                const int t = xms_ctz(xa);
                const int ia_m = xms_str_index(s1, nsa_m, sa ^ (1u << t));
                const double sgna = xms_parity_single(sa, t);
                for (int ib = 0; ib < nsb; ib++) {
                    const uint32_t sb = bstr[ib];
                    const double *c = ci_rot + (ia * nsb + ib) * nstates;
                    for (uint32_t xb = sb; xb; xb &= xb - 1u) {
                        const int u = xms_ctz(xb);
                        const int ib_m = xms_str_index(s2, nsb_m, sb ^ (1u << u));
                        const double sgn = sgna * xms_parity_single(sb, u);
                        const int kap = ia_m * nsb_m + ib_m;
                        for (int M = 0; M < nstates; M++)
                            ann2[(M * ndet_m + kap) * nc2 + t * ncas + u] += sgn * c[M];
                    }
                }
            }
        }
        double *g_ab = gdft_take((size_t)nc2 * sizeof(double));
        for (int a = 0; a < nvirt; a++) {
            for (int b = 0; b < nvirt; b++) {
                for (int t = 0; t < ncas; t++)
                    for (int u = 0; u < ncas; u++)
                        g_ab[t * ncas + u] = xms_eri_df(b_mo, nfit, nmo, voff + a, ncore + t, voff + b, ncore + u);
                const double de_ext = eps[voff + a] + eps[voff + b];
                for (int kap = 0; kap < ndet_m; kap++) {
                    for (int N = 0; N < nstates; N++)
                        dn[N] = de_ext + fdet[kap] - e0_act[N];
                    for (int M = 0; M < nstates; M++) {
                        const double *row = ann2 + (M * ndet_m + kap) * nc2;
                        double s = 0.0;
                        for (int tu = 0; tu < nc2; tu++)
                            s += row[tu] * g_ab[tu];
                        vm[M] = s;
                    }
                    xms_accum_heff(nstates, vm, dn, shift_r, shift_i, h2);
                }
            }
        }
        gdft_arena_free(mk2);
    }
    /* Same-spin alpha-alpha and beta-beta sectors */
    for (int spin = 0; spin < 2; spin++) {
        const int nk = (spin == 0) ? (na - 2) : (nb - 2);
        if (nk < 0 || nvirt < 2)
            continue;
        const int ns_m = xms_gen_strings(ncas, nk, s1, _XMS_MAXSTR);
        const int nsa_m = (spin == 0) ? ns_m : nsa;
        const int nsb_m = (spin == 0) ? nsb : ns_m;
        const uint32_t *am = (spin == 0) ? s1 : astr;
        const uint32_t *bm = (spin == 0) ? bstr : s1;
        const int ndet_m = nsa_m * nsb_m;
        const gdft_mark mk2 = gdft_arena_mark();
        double *ann2 = gdft_take_zeros((size_t)nstates * ndet_m * nc2 * sizeof(double));
        double *fdet = gdft_take((size_t)ndet_m * sizeof(double));
        for (int ia = 0; ia < nsa_m; ia++)
            for (int ib = 0; ib < nsb_m; ib++)
                fdet[ia * nsb_m + ib] = xms_det_fock(am[ia], bm[ib], eps + ncore);
        for (int ia = 0; ia < nsa; ia++) {
            for (int ib = 0; ib < nsb; ib++) {
                const uint32_t str = (spin == 0) ? astr[ia] : bstr[ib];
                const double *c = ci_rot + (ia * nsb + ib) * nstates;
                for (uint32_t x1 = str; x1; x1 &= x1 - 1u) {
                    const int t = xms_ctz(x1);
                    const uint32_t r1 = str ^ (1u << t);
                    const double s1g = xms_parity_single(str, t);
                    for (uint32_t x2 = x1 & (x1 - 1u); x2; x2 &= x2 - 1u) {
                        const int u = xms_ctz(x2);
                        const uint32_t r2 = r1 ^ (1u << u);
                        const double sgn = s1g * xms_parity_single(r1, u);
                        const int idx = (spin == 0) ? (xms_str_index(s1, ns_m, r2) * nsb_m + ib)
                                                    : (ia * nsb_m + xms_str_index(s1, ns_m, r2));
                        for (int M = 0; M < nstates; M++)
                            ann2[(M * ndet_m + idx) * nc2 + t * ncas + u] += sgn * c[M];
                    }
                }
            }
        }
        double *g_ab = gdft_take((size_t)nc2 * sizeof(double));
        for (int a = 0; a < nvirt; a++) {
            for (int b = a + 1; b < nvirt; b++) {
                memset(g_ab, 0, (size_t)nc2 * sizeof(double));
                for (int t = 0; t < ncas; t++)
                    for (int u = t + 1; u < ncas; u++)
                        g_ab[t * ncas + u] = xms_eri_df(b_mo, nfit, nmo, voff + a, ncore + t, voff + b, ncore + u)
                            - xms_eri_df(b_mo, nfit, nmo, voff + a, ncore + u, voff + b, ncore + t);
                const double de_ext = eps[voff + a] + eps[voff + b];
                for (int kap = 0; kap < ndet_m; kap++) {
                    for (int N = 0; N < nstates; N++)
                        dn[N] = de_ext + fdet[kap] - e0_act[N];
                    for (int M = 0; M < nstates; M++) {
                        const double *row = ann2 + (M * ndet_m + kap) * nc2;
                        double s = 0.0;
                        for (int t = 0; t < ncas; t++)
                            for (int u = t + 1; u < ncas; u++)
                                s += row[t * ncas + u] * g_ab[t * ncas + u];
                        vm[M] = s;
                    }
                    xms_accum_heff(nstates, vm, dn, shift_r, shift_i, h2);
                }
            }
        }
        gdft_arena_free(mk2);
    }
    gdft_arena_free(mk);
}

/* Class A: core-core -> act-act (particle-hole dual of Class E). */
static void xms_class_a(int nmo, int ncore, int ncas, int nfit, int nstates,
    int na, int nb, int nsa, int nsb, const uint32_t *astr, const uint32_t *bstr,
    const double *b_mo, const double *eps, const double *e0_act, const double *ci_rot,
    double shift_r, double shift_i, double *h2) {
    if (ncore <= 0 || ncas <= 0)
        return;
    const int nc2 = ncas * ncas;
    const gdft_mark mk = gdft_arena_mark();
    uint32_t *s1 = gdft_take((size_t)_XMS_MAXSTR * sizeof(uint32_t));
    uint32_t *s2 = gdft_take((size_t)_XMS_MAXSTR * sizeof(uint32_t));
    double *vm = gdft_take((size_t)nstates * sizeof(double));
    double *dn = gdft_take((size_t)nstates * sizeof(double));
    if (na + 1 <= ncas && nb + 1 <= ncas) {
        const int nsa_p = xms_gen_strings(ncas, na + 1, s1, _XMS_MAXSTR);
        const int nsb_p = xms_gen_strings(ncas, nb + 1, s2, _XMS_MAXSTR);
        const int ndet_p = nsa_p * nsb_p;
        const gdft_mark mk2 = gdft_arena_mark();
        double *cre2 = gdft_take_zeros((size_t)nstates * ndet_p * nc2 * sizeof(double));
        double *fdet = gdft_take((size_t)ndet_p * sizeof(double));
        for (int ia = 0; ia < nsa_p; ia++)
            for (int ib = 0; ib < nsb_p; ib++)
                fdet[ia * nsb_p + ib] = xms_det_fock(s1[ia], s2[ib], eps + ncore);
        for (int ia = 0; ia < nsa; ia++) {
            const uint32_t sa = astr[ia];
            for (int t = 0; t < ncas; t++) {
                if (sa & (1u << t))
                    continue;
                const int ia_p = xms_str_index(s1, nsa_p, sa | (1u << t));
                const double sgna = xms_parity_single(sa, t);
                for (int ib = 0; ib < nsb; ib++) {
                    const uint32_t sb = bstr[ib];
                    const double *c = ci_rot + (ia * nsb + ib) * nstates;
                    for (int u = 0; u < ncas; u++) {
                        if (sb & (1u << u))
                            continue;
                        const int ib_p = xms_str_index(s2, nsb_p, sb | (1u << u));
                        const double sgn = sgna * xms_parity_single(sb, u);
                        const int lam = ia_p * nsb_p + ib_p;
                        for (int M = 0; M < nstates; M++)
                            cre2[(M * ndet_p + lam) * nc2 + t * ncas + u] += sgn * c[M];
                    }
                }
            }
        }
        double *g_ij = gdft_take((size_t)nc2 * sizeof(double));
        for (int i = 0; i < ncore; i++) {
            for (int j = 0; j < ncore; j++) {
                for (int t = 0; t < ncas; t++)
                    for (int u = 0; u < ncas; u++)
                        g_ij[t * ncas + u] = xms_eri_df(b_mo, nfit, nmo, ncore + t, i, ncore + u, j);
                const double de_ext = -eps[i] - eps[j];
                for (int lam = 0; lam < ndet_p; lam++) {
                    for (int N = 0; N < nstates; N++)
                        dn[N] = de_ext + fdet[lam] - e0_act[N];
                    for (int M = 0; M < nstates; M++) {
                        const double *row = cre2 + (M * ndet_p + lam) * nc2;
                        double s = 0.0;
                        for (int tu = 0; tu < nc2; tu++)
                            s += row[tu] * g_ij[tu];
                        vm[M] = s;
                    }
                    xms_accum_heff(nstates, vm, dn, shift_r, shift_i, h2);
                }
            }
        }
        gdft_arena_free(mk2);
    }
    for (int spin = 0; spin < 2; spin++) {
        const int nk = (spin == 0) ? (na + 2) : (nb + 2);
        if (nk > ncas || ncore < 2)
            continue;
        const int ns_p = xms_gen_strings(ncas, nk, s1, _XMS_MAXSTR);
        const int nsa_p = (spin == 0) ? ns_p : nsa;
        const int nsb_p = (spin == 0) ? nsb : ns_p;
        const uint32_t *ap = (spin == 0) ? s1 : astr;
        const uint32_t *bp = (spin == 0) ? bstr : s1;
        const int ndet_p = nsa_p * nsb_p;
        const gdft_mark mk2 = gdft_arena_mark();
        double *cre2 = gdft_take_zeros((size_t)nstates * ndet_p * nc2 * sizeof(double));
        double *fdet = gdft_take((size_t)ndet_p * sizeof(double));
        for (int ia = 0; ia < nsa_p; ia++)
            for (int ib = 0; ib < nsb_p; ib++)
                fdet[ia * nsb_p + ib] = xms_det_fock(ap[ia], bp[ib], eps + ncore);
        for (int ia = 0; ia < nsa; ia++) {
            for (int ib = 0; ib < nsb; ib++) {
                const uint32_t str = (spin == 0) ? astr[ia] : bstr[ib];
                const double *c = ci_rot + (ia * nsb + ib) * nstates;
                for (int t = 0; t < ncas; t++) {
                    if (str & (1u << t))
                        continue;
                    const uint32_t r1 = str | (1u << t);
                    const double s1g = xms_parity_single(str, t);
                    for (int u = t + 1; u < ncas; u++) {
                        if (r1 & (1u << u))
                            continue;
                        const uint32_t r2 = r1 | (1u << u);
                        const double sgn = s1g * xms_parity_single(r1, u);
                        const int idx = (spin == 0) ? (xms_str_index(s1, ns_p, r2) * nsb_p + ib)
                                                    : (ia * nsb_p + xms_str_index(s1, ns_p, r2));
                        for (int M = 0; M < nstates; M++)
                            cre2[(M * ndet_p + idx) * nc2 + t * ncas + u] += sgn * c[M];
                    }
                }
            }
        }
        double *g_ij = gdft_take((size_t)nc2 * sizeof(double));
        for (int i = 0; i < ncore; i++) {
            for (int j = i + 1; j < ncore; j++) {
                memset(g_ij, 0, (size_t)nc2 * sizeof(double));
                for (int t = 0; t < ncas; t++)
                    for (int u = t + 1; u < ncas; u++)
                        g_ij[t * ncas + u] = xms_eri_df(b_mo, nfit, nmo, ncore + t, i, ncore + u, j)
                            - xms_eri_df(b_mo, nfit, nmo, ncore + t, j, ncore + u, i);
                const double de_ext = -eps[i] - eps[j];
                for (int lam = 0; lam < ndet_p; lam++) {
                    for (int N = 0; N < nstates; N++)
                        dn[N] = de_ext + fdet[lam] - e0_act[N];
                    for (int M = 0; M < nstates; M++) {
                        const double *row = cre2 + (M * ndet_p + lam) * nc2;
                        double s = 0.0;
                        for (int t = 0; t < ncas; t++)
                            for (int u = t + 1; u < ncas; u++)
                                s += row[t * ncas + u] * g_ij[t * ncas + u];
                        vm[M] = s;
                    }
                    xms_accum_heff(nstates, vm, dn, shift_r, shift_i, h2);
                }
            }
        }
        gdft_arena_free(mk2);
    }
    gdft_arena_free(mk);
}

/* Class C: active -> virtual (singles and semi-internal doubles, 0h 1p). */
static void xms_class_c(int nmo, int ncore, int ncas, int nvirt, int nfit, int nstates,
    int na, int nb, int nsa, int nsb, const uint32_t *astr, const uint32_t *bstr,
    const double *f_core, const double *b_mo, const double *eps, const double *e0_act,
    const double *ci_rot, double shift_r, double shift_i, double *h2) {
    if (ncas <= 0 || nvirt <= 0)
        return;
    const int voff = ncore + ncas;
    const int nc2 = ncas * ncas, nc3 = nc2 * ncas;
    const gdft_mark mk = gdft_arena_mark();
    uint32_t *s_m = gdft_take((size_t)_XMS_MAXSTR * sizeof(uint32_t));
    double *vm = gdft_take((size_t)nstates * sizeof(double));
    double *dn = gdft_take((size_t)nstates * sizeof(double));
    double *g_atuv = gdft_take((size_t)nc3 * sizeof(double));
    for (int spin = 0; spin < 2; spin++) {
        const int nk = (spin == 0) ? (na - 1) : (nb - 1);
        if (nk < 0)
            continue;
        const int ns_m = xms_gen_strings(ncas, nk, s_m, _XMS_MAXSTR);
        const int nsa_m = (spin == 0) ? ns_m : nsa;
        const int nsb_m = (spin == 0) ? nsb : ns_m;
        const uint32_t *am = (spin == 0) ? s_m : astr;
        const uint32_t *bm = (spin == 0) ? bstr : s_m;
        const int ndet_m = nsa_m * nsb_m;
        const gdft_mark mk2 = gdft_arena_mark();
        double *fdet = gdft_take((size_t)ndet_m * sizeof(double));
        for (int ia = 0; ia < nsa_m; ia++)
            for (int ib = 0; ib < nsb_m; ib++)
                fdet[ia * nsb_m + ib] = xms_det_fock(am[ia], bm[ib], eps + ncore);
        for (int a = 0; a < nvirt; a++) {
            for (int t = 0; t < ncas; t++)
                for (int u = 0; u < ncas; u++)
                    for (int v = 0; v < ncas; v++)
                        g_atuv[(t * ncas + u) * ncas + v] =
                            xms_eri_df(b_mo, nfit, nmo, voff + a, ncore + t, ncore + u, ncore + v);
            for (int ia_m = 0; ia_m < nsa_m; ia_m++) {
                for (int ib_m = 0; ib_m < nsb_m; ib_m++) {
                    const uint32_t ma = am[ia_m], mb = bm[ib_m];
                    const uint32_t msame = (spin == 0) ? ma : mb;
                    const uint32_t mopp = (spin == 0) ? mb : ma;
                    memset(vm, 0, (size_t)nstates * sizeof(double));
                    for (int ia = 0; ia < nsa; ia++) {
                        for (int ib = 0; ib < nsb; ib++) {
                            const uint32_t jsame = (spin == 0) ? astr[ia] : bstr[ib];
                            const uint32_t jopp = (spin == 0) ? bstr[ib] : astr[ia];
                            const uint32_t d_opp = jopp ^ mopp;
                            const int n_opp = xms_popcnt(d_opp) / 2;
                            if (n_opp > 1)
                                continue;
                            const uint32_t rm_same = jsame & ~msame;
                            const uint32_t ad_same = msame & ~jsame;
                            const int n_rm = xms_popcnt(rm_same);
                            const int n_ad = xms_popcnt(ad_same);
                            double elem = 0.0;
                            if (n_opp == 0 && n_rm == 1 && n_ad == 0) {
                                const int t = xms_ctz(rm_same);
                                double v = f_core[(voff + a) * nmo + (ncore + t)];
                                for (uint32_t s = msame; s; s &= s - 1u) {
                                    const int u = xms_ctz(s);
                                    v += g_atuv[(t * ncas + u) * ncas + u] - g_atuv[(u * ncas + u) * ncas + t];
                                }
                                for (uint32_t s = mopp; s; s &= s - 1u) {
                                    const int u = xms_ctz(s);
                                    v += g_atuv[(t * ncas + u) * ncas + u];
                                }
                                elem = xms_parity_single(jsame, t) * v;
                            } else if (n_opp == 0 && n_rm == 2 && n_ad == 1) {
                                uint32_t r = rm_same;
                                const int t = xms_ctz(r);
                                r &= r - 1u;
                                const int u = xms_ctz(r);
                                const int v = xms_ctz(ad_same);
                                const uint32_t j1 = jsame ^ (1u << t);
                                const double sgn = xms_parity_single(jsame, t) * xms_parity_between(j1, u, v);
                                elem = sgn * (g_atuv[(t * ncas + v) * ncas + u] - g_atuv[(u * ncas + v) * ncas + t]);
                            } else if (n_opp == 1 && n_rm == 1 && n_ad == 0) {
                                const int t = xms_ctz(rm_same);
                                const int u = xms_ctz(jopp & d_opp);
                                const int v = xms_ctz(mopp & d_opp);
                                const double sgn = xms_parity_single(jsame, t) * xms_parity_between(jopp, u, v);
                                elem = sgn * g_atuv[(t * ncas + v) * ncas + u];
                            } else {
                                continue;
                            }
                            const double *c = ci_rot + (ia * nsb + ib) * nstates;
                            for (int M = 0; M < nstates; M++)
                                vm[M] += elem * c[M];
                        }
                    }
                    const int mu = ia_m * nsb_m + ib_m;
                    for (int N = 0; N < nstates; N++)
                        dn[N] = eps[voff + a] + fdet[mu] - e0_act[N];
                    xms_accum_heff(nstates, vm, dn, shift_r, shift_i, h2);
                }
            }
        }
        gdft_arena_free(mk2);
    }
    gdft_arena_free(mk);
}

/* Class B: core -> active (singles and semi-internal doubles, 1h 0p). */
static void xms_class_b(int nmo, int ncore, int ncas, int nfit, int nstates,
    int na, int nb, int nsa, int nsb, const uint32_t *astr, const uint32_t *bstr,
    const double *f_core, const double *b_mo, const double *eps, const double *e0_act,
    const double *ci_rot, double shift_r, double shift_i, double *h2) {
    if (ncore <= 0 || ncas <= 0)
        return;
    const int nc2 = ncas * ncas, nc3 = nc2 * ncas;
    const gdft_mark mk = gdft_arena_mark();
    uint32_t *s_p = gdft_take((size_t)_XMS_MAXSTR * sizeof(uint32_t));
    double *vm = gdft_take((size_t)nstates * sizeof(double));
    double *dn = gdft_take((size_t)nstates * sizeof(double));
    double *g_tiuv = gdft_take((size_t)nc3 * sizeof(double));
    for (int spin = 0; spin < 2; spin++) {
        const int nk = (spin == 0) ? (na + 1) : (nb + 1);
        if (nk > ncas)
            continue;
        const int ns_p = xms_gen_strings(ncas, nk, s_p, _XMS_MAXSTR);
        const int nsa_p = (spin == 0) ? ns_p : nsa;
        const int nsb_p = (spin == 0) ? nsb : ns_p;
        const uint32_t *ap = (spin == 0) ? s_p : astr;
        const uint32_t *bp = (spin == 0) ? bstr : s_p;
        const int ndet_p = nsa_p * nsb_p;
        const gdft_mark mk2 = gdft_arena_mark();
        double *fdet = gdft_take((size_t)ndet_p * sizeof(double));
        for (int ia = 0; ia < nsa_p; ia++)
            for (int ib = 0; ib < nsb_p; ib++)
                fdet[ia * nsb_p + ib] = xms_det_fock(ap[ia], bp[ib], eps + ncore);
        for (int i = 0; i < ncore; i++) {
            for (int t = 0; t < ncas; t++)
                for (int u = 0; u < ncas; u++)
                    for (int v = 0; v < ncas; v++)
                        g_tiuv[(t * ncas + u) * ncas + v] =
                            xms_eri_df(b_mo, nfit, nmo, ncore + t, i, ncore + u, ncore + v);
            for (int ia_p = 0; ia_p < nsa_p; ia_p++) {
                for (int ib_p = 0; ib_p < nsb_p; ib_p++) {
                    const uint32_t na_s = ap[ia_p], nb_s = bp[ib_p];
                    const uint32_t nsame = (spin == 0) ? na_s : nb_s;
                    const uint32_t nopp = (spin == 0) ? nb_s : na_s;
                    memset(vm, 0, (size_t)nstates * sizeof(double));
                    for (int ia = 0; ia < nsa; ia++) {
                        for (int ib = 0; ib < nsb; ib++) {
                            const uint32_t jsame = (spin == 0) ? astr[ia] : bstr[ib];
                            const uint32_t jopp = (spin == 0) ? bstr[ib] : astr[ia];
                            const uint32_t d_opp = jopp ^ nopp;
                            const int n_opp = xms_popcnt(d_opp) / 2;
                            if (n_opp > 1)
                                continue;
                            const uint32_t ad_same = nsame & ~jsame;
                            const uint32_t rm_same = jsame & ~nsame;
                            const int n_ad = xms_popcnt(ad_same);
                            const int n_rm = xms_popcnt(rm_same);
                            double elem = 0.0;
                            if (n_opp == 0 && n_ad == 1 && n_rm == 0) {
                                const int t = xms_ctz(ad_same);
                                double v = f_core[(ncore + t) * nmo + i];
                                for (uint32_t s = jsame; s; s &= s - 1u) {
                                    const int u = xms_ctz(s);
                                    v += g_tiuv[(t * ncas + u) * ncas + u] - g_tiuv[(u * ncas + t) * ncas + u];
                                }
                                for (uint32_t s = jopp; s; s &= s - 1u) {
                                    const int u = xms_ctz(s);
                                    v += g_tiuv[(t * ncas + u) * ncas + u];
                                }
                                elem = xms_parity_single(nsame, t) * v;
                            } else if (n_opp == 0 && n_ad == 2 && n_rm == 1) {
                                uint32_t a2 = ad_same;
                                const int t = xms_ctz(a2);
                                a2 &= a2 - 1u;
                                const int u = xms_ctz(a2);
                                const int v = xms_ctz(rm_same);
                                const uint32_t n1 = nsame ^ (1u << t);
                                const double sgn = xms_parity_single(nsame, t) * xms_parity_between(n1, u, v);
                                elem = sgn * (g_tiuv[(t * ncas + u) * ncas + v] - g_tiuv[(u * ncas + t) * ncas + v]);
                            } else if (n_opp == 1 && n_ad == 1 && n_rm == 0) {
                                const int t = xms_ctz(ad_same);
                                const int v = xms_ctz(jopp & d_opp);
                                const int u = xms_ctz(nopp & d_opp);
                                const double sgn = xms_parity_single(nsame, t) * xms_parity_between(jopp, v, u);
                                elem = sgn * g_tiuv[(t * ncas + u) * ncas + v];
                            } else {
                                continue;
                            }
                            const double *c = ci_rot + (ia * nsb + ib) * nstates;
                            for (int M = 0; M < nstates; M++)
                                vm[M] += elem * c[M];
                        }
                    }
                    const int nu = ia_p * nsb_p + ib_p;
                    for (int N = 0; N < nstates; N++)
                        dn[N] = -eps[i] + fdet[nu] - e0_act[N];
                    xms_accum_heff(nstates, vm, dn, shift_r, shift_i, h2);
                }
            }
        }
        gdft_arena_free(mk2);
    }
    gdft_arena_free(mk);
}

/* Class D: core -> virtual with active rearrangement (same-spin and spin-flip, 1h 1p). */
static void xms_class_d(int nmo, int ncore, int ncas, int nvirt, int nfit, int nstates,
    int na, int nb, int nsa, int nsb, const uint32_t *astr, const uint32_t *bstr,
    const double *f_core, const double *b_mo, const double *eps, const double *e0_act,
    const double *ci_rot, double shift_r, double shift_i, double *h2) {
    if (ncore <= 0 || nvirt <= 0)
        return;
    const int voff = ncore + ncas;
    const int ndet = nsa * nsb;
    const int nc2 = ncas * ncas;
    const gdft_mark mk = gdft_arena_mark();
    double *vm = gdft_take((size_t)nstates * sizeof(double));
    double *dn = gdft_take((size_t)nstates * sizeof(double));
    double *fdet = gdft_take((size_t)ndet * sizeof(double));
    double *j_tu = gdft_take((size_t)(nc2 > 0 ? nc2 : 1) * sizeof(double));
    double *k_tu = gdft_take((size_t)(nc2 > 0 ? nc2 : 1) * sizeof(double));
    for (int ia = 0; ia < nsa; ia++)
        for (int ib = 0; ib < nsb; ib++)
            fdet[ia * nsb + ib] = xms_det_fock(astr[ia], bstr[ib], eps + ncore);
    /* Same-spin core i -> virt a */
    for (int i = 0; i < ncore; i++) {
        for (int a = 0; a < nvirt; a++) {
            const double fai = f_core[(voff + a) * nmo + i];
            for (int t = 0; t < ncas; t++) {
                for (int u = 0; u < ncas; u++) {
                    j_tu[t * ncas + u] = xms_eri_df(b_mo, nfit, nmo, voff + a, i, ncore + t, ncore + u);
                    k_tu[t * ncas + u] = xms_eri_df(b_mo, nfit, nmo, voff + a, ncore + u, ncore + t, i);
                }
            }
            const double de_ext = eps[voff + a] - eps[i];
            for (int spin = 0; spin < 2; spin++) {
                for (int ia = 0; ia < nsa; ia++) {
                    for (int ib = 0; ib < nsb; ib++) {
                        const uint32_t ls = (spin == 0) ? astr[ia] : bstr[ib];
                        const uint32_t lo = (spin == 0) ? bstr[ib] : astr[ia];
                        const int lam = ia * nsb + ib;
                        double f_diag = fai;
                        for (uint32_t s = ls; s; s &= s - 1u) {
                            const int t = xms_ctz(s);
                            f_diag += j_tu[t * ncas + t] - k_tu[t * ncas + t];
                        }
                        for (uint32_t s = lo; s; s &= s - 1u) {
                            const int t = xms_ctz(s);
                            f_diag += j_tu[t * ncas + t];
                        }
                        const double *cl = ci_rot + lam * nstates;
                        for (int M = 0; M < nstates; M++)
                            vm[M] = f_diag * cl[M];
                        /* Single excitation in same spin: t -> u (u in ls, t not in ls) */
                        for (uint32_t s = ls; s; s &= s - 1u) {
                            const int u = xms_ctz(s);
                            const uint32_t rem = ls ^ (1u << u);
                            for (int t = 0; t < ncas; t++) {
                                if (t == u || (rem & (1u << t)))
                                    continue;
                                const uint32_t js = rem | (1u << t);
                                const int idx = (spin == 0) ? (xms_str_index(astr, nsa, js) * nsb + ib)
                                                            : (ia * nsb + xms_str_index(bstr, nsb, js));
                                const double sgn = xms_parity_between(js, t, u);
                                const double elem = sgn * (j_tu[u * ncas + t] - k_tu[u * ncas + t]);
                                const double *cj = ci_rot + idx * nstates;
                                for (int M = 0; M < nstates; M++)
                                    vm[M] += elem * cj[M];
                            }
                        }
                        /* Single excitation in opposite spin: t -> u */
                        for (uint32_t s = lo; s; s &= s - 1u) {
                            const int u = xms_ctz(s);
                            const uint32_t rem = lo ^ (1u << u);
                            for (int t = 0; t < ncas; t++) {
                                if (t == u || (rem & (1u << t)))
                                    continue;
                                const uint32_t jo = rem | (1u << t);
                                const int idx = (spin == 0) ? (ia * nsb + xms_str_index(bstr, nsb, jo))
                                                            : (xms_str_index(astr, nsa, jo) * nsb + ib);
                                const double sgn = xms_parity_between(jo, t, u);
                                const double elem = sgn * j_tu[u * ncas + t];
                                const double *cj = ci_rot + idx * nstates;
                                for (int M = 0; M < nstates; M++)
                                    vm[M] += elem * cj[M];
                            }
                        }
                        for (int N = 0; N < nstates; N++)
                            dn[N] = de_ext + fdet[lam] - e0_act[N];
                        xms_accum_heff(nstates, vm, dn, shift_r, shift_i, h2);
                    }
                }
            }
        }
    }
    /* Spin-flip core i_beta -> virt a_alpha (active: na-1, nb+1) and i_alpha -> a_beta (active: na+1, nb-1) */
    uint32_t *sa_sf = gdft_take((size_t)_XMS_MAXSTR * sizeof(uint32_t));
    uint32_t *sb_sf = gdft_take((size_t)_XMS_MAXSTR * sizeof(uint32_t));
    for (int sf = 0; sf < 2; sf++) {
        const int na_new = (sf == 0) ? (na - 1) : (na + 1);
        const int nb_new = (sf == 0) ? (nb + 1) : (nb - 1);
        if (na_new < 0 || na_new > ncas || nb_new < 0 || nb_new > ncas)
            continue;
        const int nsa_s = xms_gen_strings(ncas, na_new, sa_sf, _XMS_MAXSTR);
        const int nsb_s = xms_gen_strings(ncas, nb_new, sb_sf, _XMS_MAXSTR);
        const int ndet_s = nsa_s * nsb_s;
        const gdft_mark mk2 = gdft_arena_mark();
        double *sf_tens = gdft_take_zeros((size_t)nstates * ndet_s * nc2 * sizeof(double));
        double *fdet_s = gdft_take((size_t)ndet_s * sizeof(double));
        for (int ia = 0; ia < nsa_s; ia++)
            for (int ib = 0; ib < nsb_s; ib++)
                fdet_s[ia * nsb_s + ib] = xms_det_fock(sa_sf[ia], sb_sf[ib], eps + ncore);
        for (int ia = 0; ia < nsa; ia++) {
            for (int ib = 0; ib < nsb; ib++) {
                const uint32_t sa = astr[ia], sb = bstr[ib];
                const double *c = ci_rot + (ia * nsb + ib) * nstates;
                if (sf == 0) {
                    /* Remove t_alpha, add u_beta */
                    for (uint32_t s = sa; s; s &= s - 1u) {
                        const int t = xms_ctz(s);
                        const int ia2 = xms_str_index(sa_sf, nsa_s, sa ^ (1u << t));
                        const double sgna = xms_parity_single(sa, t);
                        for (int u = 0; u < ncas; u++) {
                            if (sb & (1u << u))
                                continue;
                            const int ib2 = xms_str_index(sb_sf, nsb_s, sb | (1u << u));
                            const double sgn = sgna * xms_parity_single(sb, u);
                            const int idx = ia2 * nsb_s + ib2;
                            for (int M = 0; M < nstates; M++)
                                sf_tens[(M * ndet_s + idx) * nc2 + t * ncas + u] += sgn * c[M];
                        }
                    }
                } else {
                    /* Remove t_beta, add u_alpha */
                    for (uint32_t s = sb; s; s &= s - 1u) {
                        const int t = xms_ctz(s);
                        const int ib2 = xms_str_index(sb_sf, nsb_s, sb ^ (1u << t));
                        const double sgnb = xms_parity_single(sb, t);
                        for (int u = 0; u < ncas; u++) {
                            if (sa & (1u << u))
                                continue;
                            const int ia2 = xms_str_index(sa_sf, nsa_s, sa | (1u << u));
                            const double sgn = sgnb * xms_parity_single(sa, u);
                            const int idx = ia2 * nsb_s + ib2;
                            for (int M = 0; M < nstates; M++)
                                sf_tens[(M * ndet_s + idx) * nc2 + t * ncas + u] += sgn * c[M];
                        }
                    }
                }
            }
        }
        for (int i = 0; i < ncore; i++) {
            for (int a = 0; a < nvirt; a++) {
                for (int t = 0; t < ncas; t++)
                    for (int u = 0; u < ncas; u++)
                        k_tu[t * ncas + u] = xms_eri_df(b_mo, nfit, nmo, voff + a, ncore + t, ncore + u, i);
                const double de_ext = eps[voff + a] - eps[i];
                for (int idx = 0; idx < ndet_s; idx++) {
                    for (int N = 0; N < nstates; N++)
                        dn[N] = de_ext + fdet_s[idx] - e0_act[N];
                    for (int M = 0; M < nstates; M++) {
                        const double *row = sf_tens + (M * ndet_s + idx) * nc2;
                        double s = 0.0;
                        for (int tu = 0; tu < nc2; tu++)
                            s += row[tu] * k_tu[tu];
                        vm[M] = s;
                    }
                    xms_accum_heff(nstates, vm, dn, shift_r, shift_i, h2);
                }
            }
        }
        gdft_arena_free(mk2);
    }
    gdft_arena_free(mk);
}

void gdft_xms_caspt2_cfg_init(gdft_xms_caspt2_cfg *cfg) {
    if (!cfg)
        return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->nstates = 1;
    cfg->ci_tol = _XMS_CI_TOL_DEF;
}

void gdft_xms_caspt2_res_free(gdft_xms_caspt2_res *res) {
    if (!res)
        return;
    free(res->e_cas);
    free(res->e_pt2);
    free(res->e_tot);
    free(res->h_eff);
    free(res->xms_rot);
    free(res->f_sa);
    memset(res, 0, sizeof(*res));
}

static int xms_canonicalize_blocks(int nmo, int ncore, int ncas, int nvirt, int nfit,
    double *f_sa, double *h1_work, double *b_work, double *eps) {
    const gdft_mark mk = gdft_arena_mark();
    const int64_t mm = (int64_t)nmo * nmo;
    double *U = gdft_take_zeros((size_t)mm * sizeof(double));
    for (int p = 0; p < nmo; p++)
        U[p * nmo + p] = 1.0;
    const int offs[3] = { 0, ncore, ncore + ncas };
    const int lens[3] = { ncore, ncas, nvirt };
    for (int b = 0; b < 3; b++) {
        const int off = offs[b], len = lens[b];
        if (len <= 0)
            continue;
        double *blk = gdft_take((size_t)len * len * sizeof(double));
        for (int i = 0; i < len; i++)
            for (int j = 0; j < len; j++)
                blk[i * len + j] = f_sa[(off + i) * nmo + (off + j)];
        if (xms_sym_eigh(len, blk, eps + off) != 0) {
            gdft_arena_free(mk);
            return -1;
        }
        for (int i = 0; i < len; i++)
            for (int j = 0; j < len; j++)
                U[(off + i) * nmo + (off + j)] = blk[i * len + j];
    }
    xms_rot_mat(nmo, U, h1_work);
    xms_rot_mat(nmo, U, f_sa);
    for (int P = 0; P < nfit; P++)
        xms_rot_mat(nmo, U, b_work + P * mm);
    gdft_arena_free(mk);
    return 0;
}

static void xms_extract_act(int nmo, int ncore, int ncas, int nfit,
    const double *f_core, const double *b_mo, double *h1_act, double *eri_act) {
    const int nc2 = ncas * ncas;
    for (int t = 0; t < ncas; t++)
        for (int u = 0; u < ncas; u++)
            h1_act[t * ncas + u] = f_core[(ncore + t) * nmo + (ncore + u)];
    for (int t = 0; t < ncas; t++)
        for (int u = 0; u < ncas; u++)
            for (int v = 0; v < ncas; v++)
                for (int w = 0; w < ncas; w++)
                    eri_act[(t * ncas + u) * nc2 + v * ncas + w] =
                        xms_eri_df(b_mo, nfit, nmo, ncore + t, ncore + u, ncore + v, ncore + w);
}

static int xms_build_rotated_ref(int nmo, int ncore, int ncas, int nfit, int nstates,
    int nsa, int nsb, const uint32_t *astr, const uint32_t *bstr,
    const double *f_core, const double *b_w, const double *e_cas, const double *ref_rot,
    double *ci_vecs, double *trdm1, double *d_sa, double *f_sa,
    double *f_tilde, double *e0_act, double *ci_rot, double *h01) {
    const int ndet = nsa * nsb;
    const int nc2 = ncas * ncas;
    const gdft_mark mk = gdft_arena_mark();
    double *h_cas = gdft_take_zeros((size_t)nstates * nstates * sizeof(double));
    if (!h_cas) {
        gdft_arena_free(mk);
        return -1;
    }
    if (ref_rot && nstates > 1) {
        for (int I = 0; I < ndet; I++) {
            for (int M = 0; M < nstates; M++) {
                double s = 0.0;
                for (int K = 0; K < nstates; K++)
                    s += ci_vecs[I * nstates + K] * ref_rot[K * nstates + M];
                ci_rot[I * nstates + M] = s;
            }
        }
        memcpy(ci_vecs, ci_rot, (size_t)ndet * nstates * sizeof(double));
        for (int M = 0; M < nstates; M++)
            for (int N = 0; N < nstates; N++) {
                double s = 0.0;
                for (int K = 0; K < nstates; K++)
                    s += ref_rot[K * nstates + M] * e_cas[K] * ref_rot[K * nstates + N];
                h_cas[M * nstates + N] = s;
            }
    } else {
        for (int M = 0; M < nstates; M++)
            h_cas[M * nstates + M] = e_cas[M];
    }
    if (ncas > 0) {
        xms_compute_trdm1(ncas, nsa, nsb, astr, bstr, nstates, ci_vecs, trdm1, d_sa);
        xms_build_fsa(nmo, ncore, ncas, nfit, f_core, b_w, d_sa, f_sa);
        for (int M = 0; M < nstates; M++) {
            for (int N = 0; N < nstates; N++) {
                double s = 0.0;
                const double *gmn = trdm1 + (M * nstates + N) * nc2;
                for (int t = 0; t < ncas; t++)
                    for (int u = 0; u < ncas; u++)
                        s += f_sa[(ncore + t) * nmo + (ncore + u)] * gmn[t * ncas + u];
                f_tilde[M * nstates + N] = s;
            }
        }
        for (int M = 0; M < nstates; M++)
            for (int N = M + 1; N < nstates; N++) {
                const double avg = 0.5 * (f_tilde[M * nstates + N] + f_tilde[N * nstates + M]);
                f_tilde[M * nstates + N] = f_tilde[N * nstates + M] = avg;
            }
        if (xms_sym_eigh(nstates, f_tilde, e0_act) != 0) {
            gdft_arena_free(mk);
            return -1;
        }
        for (int I = 0; I < ndet; I++) {
            for (int M = 0; M < nstates; M++) {
                double s = 0.0;
                for (int K = 0; K < nstates; K++)
                    s += ci_vecs[I * nstates + K] * f_tilde[K * nstates + M];
                ci_rot[I * nstates + M] = s;
            }
        }
    } else {
        f_tilde[0] = 1.0;
        e0_act[0] = 0.0;
        ci_rot[0] = 1.0;
    }
    for (int M = 0; M < nstates; M++) {
        for (int N = 0; N < nstates; N++) {
            double s = 0.0;
            for (int K = 0; K < nstates; K++)
                for (int L = 0; L < nstates; L++)
                    s += f_tilde[K * nstates + M] * h_cas[K * nstates + L] * f_tilde[L * nstates + N];
            h01[M * nstates + N] = s;
        }
    }
    gdft_arena_free(mk);
    return 0;
}

int gdft_xms_caspt2_run(const gdft_xms_caspt2_cfg *cfg, gdft_xms_caspt2_res *out) {
    if (!cfg || !out || !cfg->h1_mo || !cfg->b_mo)
        return -1;
    const int nmo = cfg->nmo, ncore = cfg->ncore, ncas = cfg->ncas;
    const int nvirt = nmo - ncore - ncas;
    const int nelecas = cfg->nelecas, nstates = cfg->nstates, nfit = cfg->nfit;
    if (nmo <= 0 || ncore < 0 || ncas < 0 || nvirt < 0 || ncas > _XMS_MAXORB || nstates <= 0 || nfit <= 0)
        return -1;
    if (nelecas < 0 || nelecas > 2 * ncas || ((nelecas + cfg->spin) & 1))
        return -1;
    const int na = (nelecas + cfg->spin) / 2;
    const int nb = nelecas - na;
    if (na < 0 || nb < 0 || na > ncas || nb > ncas)
        return -1;

    GDFT_SPAN_STAGE(sp_run, "mc", "xms_caspt2");
    memset(out, 0, sizeof(*out));
    const gdft_mark mk = gdft_arena_mark();
    const int64_t mm = (int64_t)nmo * nmo;
    const int nc2 = ncas * ncas;

    uint32_t *astr = gdft_take((size_t)_XMS_MAXSTR * sizeof(uint32_t));
    uint32_t *bstr = gdft_take((size_t)_XMS_MAXSTR * sizeof(uint32_t));
    const int nsa = xms_gen_strings(ncas, na, astr, _XMS_MAXSTR);
    const int nsb = xms_gen_strings(ncas, nb, bstr, _XMS_MAXSTR);
    const int ndet = nsa * nsb;
    if (ndet <= 0 || ndet > _XMS_MAXDET || nstates > ndet) {
        gdft_arena_free(mk);
        return -1;
    }

    double *h1_w = gdft_take((size_t)mm * sizeof(double));
    double *b_w = gdft_take((size_t)nfit * mm * sizeof(double));
    double *f_core = gdft_take((size_t)mm * sizeof(double));
    double *f_sa = gdft_take((size_t)mm * sizeof(double));
    double *eps = gdft_take_zeros((size_t)nmo * sizeof(double));
    double *ci_vecs = gdft_take((size_t)ndet * nstates * sizeof(double));
    double *ci_rot = gdft_take((size_t)ndet * nstates * sizeof(double));
    double *e_cas = gdft_take((size_t)nstates * sizeof(double));
    double *trdm1 = gdft_take((size_t)nstates * nstates * (nc2 > 0 ? nc2 : 1) * sizeof(double));
    double *d_sa = gdft_take((size_t)(nc2 > 0 ? nc2 : 1) * sizeof(double));
    double *h1_act = gdft_take((size_t)(nc2 > 0 ? nc2 : 1) * sizeof(double));
    double *eri_act = gdft_take((size_t)(nc2 > 0 ? nc2 * nc2 : 1) * sizeof(double));
    if (!h1_w || !b_w || !f_core || !f_sa || !eps || !ci_vecs || !ci_rot || !e_cas || !trdm1 || !d_sa || !h1_act || !eri_act) {
        gdft_arena_free(mk);
        return -1;
    }
    memcpy(h1_w, cfg->h1_mo, (size_t)mm * sizeof(double));
    memcpy(b_w, cfg->b_mo, (size_t)nfit * mm * sizeof(double));

    double e_core = 0.0;
    xms_build_fcore(nmo, ncore, nfit, cfg->e_nuc, h1_w, b_w, f_core, &e_core);

    if (ncas > 0) {
        xms_extract_act(nmo, ncore, ncas, nfit, f_core, b_w, h1_act, eri_act);
        if (xms_solve_casci(ncas, nsa, nsb, astr, bstr, h1_act, eri_act, e_core, nstates, e_cas, ci_vecs) != 0) {
            gdft_arena_free(mk);
            return -1;
        }
        xms_compute_trdm1(ncas, nsa, nsb, astr, bstr, nstates, ci_vecs, trdm1, d_sa);
    } else {
        e_cas[0] = e_core;
        ci_vecs[0] = 1.0;
    }
    xms_build_fsa(nmo, ncore, ncas, nfit, f_core, b_w, d_sa, f_sa);
    if (xms_canonicalize_blocks(nmo, ncore, ncas, nvirt, nfit, f_sa, h1_w, b_w, eps) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    xms_build_fcore(nmo, ncore, nfit, cfg->e_nuc, h1_w, b_w, f_core, &e_core);
    if (ncas > 0) {
        xms_extract_act(nmo, ncore, ncas, nfit, f_core, b_w, h1_act, eri_act);
        if (xms_solve_casci(ncas, nsa, nsb, astr, bstr, h1_act, eri_act, e_core, nstates, e_cas, ci_vecs) != 0) {
            gdft_arena_free(mk);
            return -1;
        }
    }
    double *f_tilde = gdft_take_zeros((size_t)nstates * nstates * sizeof(double));
    double *e0_act = gdft_take_zeros((size_t)nstates * sizeof(double));
    double *h01 = gdft_take_zeros((size_t)nstates * nstates * sizeof(double));
    if (!f_tilde || !e0_act || !h01
        || xms_build_rotated_ref(nmo, ncore, ncas, nfit, nstates, nsa, nsb, astr, bstr,
               f_core, b_w, e_cas, cfg->ref_rot, ci_vecs, trdm1, d_sa, f_sa, f_tilde, e0_act, ci_rot, h01) != 0) {
        gdft_arena_free(mk);
        return -1;
    }

    /* Accumulate all 8 FOIS second-order classes into H^(2). */
    double *h2 = gdft_take_zeros((size_t)nstates * nstates * sizeof(double));
    {
        GDFT_SPAN_STAGE(sp_pt2, "mc", "xms_pt2_classes");
        xms_class_h(nmo, ncore, ncas, nvirt, nfit, nstates, b_w, eps, cfg->shift_real, cfg->shift_imag, h2);
        xms_class_g(nmo, ncore, ncas, nvirt, nfit, nstates, na, nb, nsa, nsb, astr, bstr,
            b_w, eps, e0_act, ci_rot, cfg->shift_real, cfg->shift_imag, h2);
        xms_class_f(nmo, ncore, ncas, nvirt, nfit, nstates, na, nb, nsa, nsb, astr, bstr,
            b_w, eps, e0_act, ci_rot, cfg->shift_real, cfg->shift_imag, h2);
        xms_class_e(nmo, ncore, ncas, nvirt, nfit, nstates, na, nb, nsa, nsb, astr, bstr,
            b_w, eps, e0_act, ci_rot, cfg->shift_real, cfg->shift_imag, h2);
        xms_class_a(nmo, ncore, ncas, nfit, nstates, na, nb, nsa, nsb, astr, bstr,
            b_w, eps, e0_act, ci_rot, cfg->shift_real, cfg->shift_imag, h2);
        xms_class_c(nmo, ncore, ncas, nvirt, nfit, nstates, na, nb, nsa, nsb, astr, bstr,
            f_core, b_w, eps, e0_act, ci_rot, cfg->shift_real, cfg->shift_imag, h2);
        xms_class_b(nmo, ncore, ncas, nfit, nstates, na, nb, nsa, nsb, astr, bstr,
            f_core, b_w, eps, e0_act, ci_rot, cfg->shift_real, cfg->shift_imag, h2);
        xms_class_d(nmo, ncore, ncas, nvirt, nfit, nstates, na, nb, nsa, nsb, astr, bstr,
            f_core, b_w, eps, e0_act, ci_rot, cfg->shift_real, cfg->shift_imag, h2);
    }

    /* Symmetrize H_eff = H^(0+1) + 0.5 * (H^(2) + H^(2)^T) and diagonalize. */
    double *heff = gdft_take((size_t)nstates * nstates * sizeof(double));
    double *heff_diag = gdft_take((size_t)nstates * nstates * sizeof(double));
    double *e_tot = gdft_take((size_t)nstates * sizeof(double));
    for (int M = 0; M < nstates; M++) {
        for (int N = 0; N < nstates; N++) {
            const double val = h01[M * nstates + N] + 0.5 * (h2[M * nstates + N] + h2[N * nstates + M]);
            heff[M * nstates + N] = val;
            heff_diag[M * nstates + N] = val;
        }
    }
    if (xms_sym_eigh(nstates, heff_diag, e_tot) != 0) {
        gdft_arena_free(mk);
        return -1;
    }

    out->nstates = nstates;
    out->ndet = ndet;
    out->e_cas = malloc((size_t)nstates * sizeof(double));
    out->e_pt2 = malloc((size_t)nstates * sizeof(double));
    out->e_tot = malloc((size_t)nstates * sizeof(double));
    out->h_eff = malloc((size_t)nstates * nstates * sizeof(double));
    out->xms_rot = malloc((size_t)nstates * nstates * sizeof(double));
    out->f_sa = malloc((size_t)mm * sizeof(double));
    if (!out->e_cas || !out->e_pt2 || !out->e_tot || !out->h_eff || !out->xms_rot || !out->f_sa) {
        gdft_xms_caspt2_res_free(out);
        gdft_arena_free(mk);
        return -1;
    }
    memcpy(out->e_cas, e_cas, (size_t)nstates * sizeof(double));
    for (int M = 0; M < nstates; M++)
        out->e_pt2[M] = h2[M * nstates + M];
    memcpy(out->e_tot, e_tot, (size_t)nstates * sizeof(double));
    memcpy(out->h_eff, heff, (size_t)nstates * nstates * sizeof(double));
    memcpy(out->xms_rot, f_tilde, (size_t)nstates * nstates * sizeof(double));
    memcpy(out->f_sa, f_sa, (size_t)mm * sizeof(double));

    gdft_arena_free(mk);
    return 0;
}
