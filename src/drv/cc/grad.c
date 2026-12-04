#include "priv.h"

/* Solve closed-shell CCSD/QCI/MPn Lambda equations, build unrelaxed 1-PDM and 2-PDM, and compute analytic gradient. */
int cc_grad_core(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind, int64_t core,
    int64_t o, int64_t v, const double *t1, const double *t2, const double *eri, double *grad) {
    const int64_t m = o + v, m2 = m * m, ov = o * v, o2v2 = o * o * v * v;
    const int linear = (kind >= 2);
    const int cisd = (kind == 4);
    const int triples = (kind == 1 || kind == 3 || kind == 7);
    const int is_mp = (kind >= 5);
    const double tol = job->cc_tol > 0.0 ? job->cc_tol : CC_TOL;
    const int maxit = cisd ? 0 : (is_mp ? 2 : (job->cc_maxcyc > 0 ? job->cc_maxcyc : CC_MAXIT));

#define ERI(p, q, r, s) eri[((int64_t)(p) * m + (q)) * m2 + (int64_t)(r) * m + (s)]
    double *l1 = calloc((size_t)(ov + 1), sizeof(double));
    double *l2 = calloc((size_t)(o2v2 + 1), sizeof(double));
    double *rl1 = calloc((size_t)(ov + 1), sizeof(double));
    double *rl2 = calloc((size_t)(o2v2 + 1), sizeof(double));
    double *t_l1 = calloc((size_t)(ov + 1), sizeof(double));
    double *t_l2 = calloc((size_t)(o2v2 + 1), sizeof(double));
    double *goo = calloc((size_t)(o * o + 1), sizeof(double));
    double *gvv = calloc((size_t)(v * v + 1), sizeof(double));
    double *poo = calloc((size_t)(o * o + 1), sizeof(double));
    double *pvv = calloc((size_t)(v * v + 1), sizeof(double));
    double *pov = calloc((size_t)(ov + 1), sizeof(double));
    double *gamma_mo = calloc((size_t)(m2 * m2 + 1), sizeof(double));
    if (!l1 || !l2 || !rl1 || !rl2 || !t_l1 || !t_l2 || !goo || !gvv || !poo || !pvv || !pov || !gamma_mo) {
        free(l1), free(l2), free(rl1), free(rl2), free(t_l1), free(t_l2), free(goo), free(gvv), free(poo), free(pvv),
            free(pov), free(gamma_mo);
        return -1;
    }

    /* Triples (T) contributions to poo, pvv, Lambda RHS (t_l1, t_l2), and gamma_mo */
    if (triples && o > 0 && v > 0) {
        const gdft_mark tmark = gdft_arena_mark();
        double *w3 = gdft_take((size_t)(v * v * v) * sizeof(double));
        double *v3b = gdft_take((size_t)(v * v * v) * sizeof(double));
        double *z3 = gdft_take((size_t)(v * v * v) * sizeof(double));
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = i; j < o; j++)
                for (int64_t k = j; k < o; k++) {
                    const double sym = (i == j && j == k) ? (1.0 / 6.0) : (i == j || j == k) ? 0.5
                                                                                              : 1.0;
                    const double eijk = (double)(w->eps[core + i] + w->eps[core + j] + w->eps[core + k]);
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t c = 0; c < v; c++) {
                                double val = 0.0;
                                for (int64_t d = 0; d < v; d++) {
                                    val += t2[((i * o + j) * v + a) * v + d] * ERI(o + b, o + d, k, o + c);
                                    val += t2[((i * o + k) * v + a) * v + d] * ERI(o + c, o + d, j, o + b);
                                    val += t2[((j * o + i) * v + b) * v + d] * ERI(o + a, o + d, k, o + c);
                                    val += t2[((j * o + k) * v + b) * v + d] * ERI(o + c, o + d, i, o + a);
                                    val += t2[((k * o + i) * v + c) * v + d] * ERI(o + a, o + d, j, o + b);
                                    val += t2[((k * o + j) * v + c) * v + d] * ERI(o + b, o + d, i, o + a);
                                }
                                for (int64_t m1 = 0; m1 < o; m1++) {
                                    val -= t2[((i * o + m1) * v + a) * v + b] * ERI(m1, j, k, o + c);
                                    val -= t2[((i * o + m1) * v + a) * v + c] * ERI(m1, k, j, o + b);
                                    val -= t2[((j * o + m1) * v + b) * v + a] * ERI(m1, i, k, o + c);
                                    val -= t2[((j * o + m1) * v + b) * v + c] * ERI(m1, k, i, o + a);
                                    val -= t2[((k * o + m1) * v + c) * v + a] * ERI(m1, i, j, o + b);
                                    val -= t2[((k * o + m1) * v + c) * v + b] * ERI(m1, j, i, o + a);
                                }
                                w3[(a * v + b) * v + c] = val;
                                v3b[(a * v + b) * v + c] = val + t1[i * v + a] * ERI(j, o + b, k, o + c)
                                    + t1[j * v + b] * ERI(i, o + a, k, o + c) + t1[k * v + c] * ERI(i, o + a, j, o + b);
                            }
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t c = 0; c < v; c++) {
                                const double wabc = w3[(a * v + b) * v + c], wbca = w3[(b * v + c) * v + a],
                                            wcab = w3[(c * v + a) * v + b], wacb = w3[(a * v + c) * v + b],
                                            wbac = w3[(b * v + a) * v + c], wcba = w3[(c * v + b) * v + a];
                                const double vabc = v3b[(a * v + b) * v + c], vbca = v3b[(b * v + c) * v + a],
                                            vcab = v3b[(c * v + a) * v + b], vacb = v3b[(a * v + c) * v + b],
                                            vbac = v3b[(b * v + a) * v + c], vcba = v3b[(c * v + b) * v + a];
                                const double den = eijk - (double)(w->eps[core + o + a] + w->eps[core + o + b] + w->eps[core + o + c]);
                                const double sw = (4.0 * wabc + wbca + wcab - 2.0 * wacb - 2.0 * wbac - 2.0 * wcba) / den;
                                const double sv = (4.0 * vabc + vbca + vcab - 2.0 * vacb - 2.0 * vbac - 2.0 * vcba) / den;
                                const double e_term = 2.0 * sym * sw * v3b[(a * v + b) * v + c];
                                poo[i * o + i] -= e_term / den;
                                poo[j * o + j] -= e_term / den;
                                poo[k * o + k] -= e_term / den;
                                pvv[a * v + a] += e_term / den;
                                pvv[b * v + b] += e_term / den;
                                pvv[c * v + c] += e_term / den;
                                z3[(a * v + b) * v + c] = 2.0 * sym * (sw + sv);
                                /* T1 RHS from disconnected V3b */
                                t_l1[i * v + a] += 2.0 * sym * sw * ERI(j, o + b, k, o + c);
                                t_l1[j * v + b] += 2.0 * sym * sw * ERI(i, o + a, k, o + c);
                                t_l1[k * v + c] += 2.0 * sym * sw * ERI(i, o + a, j, o + b);
                                /* ERI(j, o+b, k, o+c) from disconnected V3b */
                                const double f_t1 = 2.0 * sym * sw * t1[i * v + a];
                                gamma_mo[((j * m + o + b) * m + k) * m + o + c] += f_t1;
                                gamma_mo[((k * m + o + c) * m + j) * m + o + b] += f_t1;
                                const double f_t1j = 2.0 * sym * sw * t1[j * v + b];
                                gamma_mo[((i * m + o + a) * m + k) * m + o + c] += f_t1j;
                                gamma_mo[((k * m + o + c) * m + i) * m + o + a] += f_t1j;
                                const double f_t1k = 2.0 * sym * sw * t1[k * v + c];
                                gamma_mo[((i * m + o + a) * m + j) * m + o + b] += f_t1k;
                                gamma_mo[((j * m + o + b) * m + i) * m + o + a] += f_t1k;
                            }
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t c = 0; c < v; c++) {
                                const double z = z3[(a * v + b) * v + c];
                                for (int64_t d = 0; d < v; d++) {
                                    t_l2[((i * o + j) * v + a) * v + d] += z * ERI(o + b, o + d, k, o + c);
                                    t_l2[((i * o + k) * v + a) * v + d] += z * ERI(o + c, o + d, j, o + b);
                                    t_l2[((j * o + i) * v + b) * v + d] += z * ERI(o + a, o + d, k, o + c);
                                    t_l2[((j * o + k) * v + b) * v + d] += z * ERI(o + c, o + d, i, o + a);
                                    t_l2[((k * o + i) * v + c) * v + d] += z * ERI(o + a, o + d, j, o + b);
                                    t_l2[((k * o + j) * v + c) * v + d] += z * ERI(o + b, o + d, i, o + a);
                                    const double g_bd = z * t2[((i * o + j) * v + a) * v + d];
                                    gamma_mo[(((o + b) * m + o + d) * m + k) * m + o + c] += g_bd;
                                    gamma_mo[((k * m + o + c) * m + o + b) * m + o + d] += g_bd;
                                    const double g_cd = z * t2[((i * o + k) * v + a) * v + d];
                                    gamma_mo[(((o + c) * m + o + d) * m + j) * m + o + b] += g_cd;
                                    gamma_mo[((j * m + o + b) * m + o + c) * m + o + d] += g_cd;
                                    const double g_ad = z * t2[((j * o + i) * v + b) * v + d];
                                    gamma_mo[(((o + a) * m + o + d) * m + k) * m + o + c] += g_ad;
                                    gamma_mo[((k * m + o + c) * m + o + a) * m + o + d] += g_ad;
                                    const double g_cd2 = z * t2[((j * o + k) * v + b) * v + d];
                                    gamma_mo[(((o + c) * m + o + d) * m + i) * m + o + a] += g_cd2;
                                    gamma_mo[((i * m + o + a) * m + o + c) * m + o + d] += g_cd2;
                                    const double g_ad2 = z * t2[((k * o + i) * v + c) * v + d];
                                    gamma_mo[(((o + a) * m + o + d) * m + j) * m + o + b] += g_ad2;
                                    gamma_mo[((j * m + o + b) * m + o + a) * m + o + d] += g_ad2;
                                    const double g_bd2 = z * t2[((k * o + j) * v + c) * v + d];
                                    gamma_mo[(((o + b) * m + o + d) * m + i) * m + o + a] += g_bd2;
                                    gamma_mo[((i * m + o + a) * m + o + b) * m + o + d] += g_bd2;
                                }
                                for (int64_t m1 = 0; m1 < o; m1++) {
                                    t_l2[((i * o + m1) * v + a) * v + b] -= z * ERI(m1, j, k, o + c);
                                    t_l2[((i * o + m1) * v + a) * v + c] -= z * ERI(m1, k, j, o + b);
                                    t_l2[((j * o + m1) * v + b) * v + a] -= z * ERI(m1, i, k, o + c);
                                    t_l2[((j * o + m1) * v + b) * v + c] -= z * ERI(m1, k, i, o + a);
                                    t_l2[((k * o + m1) * v + c) * v + a] -= z * ERI(m1, i, j, o + b);
                                    t_l2[((k * o + m1) * v + c) * v + b] -= z * ERI(m1, j, i, o + a);
                                    const double gm1 = -z * t2[((i * o + m1) * v + a) * v + b];
                                    gamma_mo[((m1 * m + j) * m + k) * m + o + c] += gm1;
                                    gamma_mo[((k * m + o + c) * m + m1) * m + j] += gm1;
                                    const double gm2 = -z * t2[((i * o + m1) * v + a) * v + c];
                                    gamma_mo[((m1 * m + k) * m + j) * m + o + b] += gm2;
                                    gamma_mo[((j * m + o + b) * m + m1) * m + k] += gm2;
                                    const double gm3 = -z * t2[((j * o + m1) * v + b) * v + a];
                                    gamma_mo[((m1 * m + i) * m + k) * m + o + c] += gm3;
                                    gamma_mo[((k * m + o + c) * m + m1) * m + i] += gm3;
                                    const double gm4 = -z * t2[((j * o + m1) * v + b) * v + c];
                                    gamma_mo[((m1 * m + k) * m + i) * m + o + a] += gm4;
                                    gamma_mo[((i * m + o + a) * m + m1) * m + k] += gm4;
                                    const double gm5 = -z * t2[((k * o + m1) * v + c) * v + a];
                                    gamma_mo[((m1 * m + i) * m + j) * m + o + b] += gm5;
                                    gamma_mo[((j * m + o + b) * m + m1) * m + i] += gm5;
                                    const double gm6 = -z * t2[((k * o + m1) * v + c) * v + b];
                                    gamma_mo[((m1 * m + j) * m + i) * m + o + a] += gm6;
                                    gamma_mo[((i * m + o + a) * m + m1) * m + j] += gm6;
                                }
                            }
                }
        gdft_arena_free(tmark);
    }

    /* Initialize L1, L2 */
    if (cisd) {
        double norm2 = 1.0;
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++)
                norm2 += 2.0 * (double)t1[i * v + a] * (double)t1[i * v + a];
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        norm2 += (double)t2[((i * o + j) * v + a) * v + b]
                            * (double)(2.0 * t2[((i * o + j) * v + a) * v + b] - t2[((i * o + j) * v + b) * v + a]);
        const double invn = (double)(1.0 / norm2);
        for (int64_t i = 0; i < ov; i++)
            l1[i] = 2.0 * invn * t1[i];
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        l2[((i * o + j) * v + a) * v + b] = 2.0 * invn
                            * (2.0 * t2[((i * o + j) * v + a) * v + b] - t2[((i * o + j) * v + b) * v + a]);
    } else {
        for (int64_t i = 0; i < ov; i++)
            l1[i] = 2.0 * t1[i];
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        l2[((i * o + j) * v + a) * v + b] = 2.0
                            * (2.0 * t2[((i * o + j) * v + a) * v + b] - t2[((i * o + j) * v + b) * v + a]);
    }

    /* Solve Lambda equations via DIIS for CCSD / QCISD / MPn */
    if (maxit > 0 && o > 0 && v > 0) {
        double *d_x[CC_DIIS] = { 0 }, *d_e[CC_DIIS] = { 0 };
        const int64_t ntot = ov + o2v2;
        for (int i = 0; i < CC_DIIS; i++) {
            d_x[i] = malloc((size_t)ntot * sizeof(double));
            d_e[i] = malloc((size_t)ntot * sizeof(double));
        }
        int diis_cnt = 0;
        for (int it = 0; it < maxit; it++) {
            memset(goo, 0, (size_t)(o * o) * sizeof(double));
            memset(gvv, 0, (size_t)(v * v) * sizeof(double));
            for (int64_t i = 0; i < o; i++)
                for (int64_t k = 0; k < o; k++)
                    for (int64_t j = 0; j < o; j++)
                        for (int64_t a = 0; a < v; a++)
                            for (int64_t b = 0; b < v; b++)
                                goo[i * o + k] -= l2[((k * o + j) * v + a) * v + b] * t2[((i * o + j) * v + a) * v + b];
            for (int64_t a = 0; a < v; a++)
                for (int64_t c = 0; c < v; c++)
                    for (int64_t i = 0; i < o; i++)
                        for (int64_t j = 0; j < o; j++)
                            for (int64_t b = 0; b < v; b++)
                                gvv[a * v + c] += l2[((i * o + j) * v + c) * v + b] * t2[((i * o + j) * v + a) * v + b];

            double rmax = 0.0;
            for (int64_t i = 0; i < o; i++)
                for (int64_t a = 0; a < v; a++) {
                    double res = t_l1[i * v + a];
                    for (int64_t j = 0; j < o; j++)
                        for (int64_t b = 0; b < v; b++) {
                            const double v2 = 2.0 * ERI(j, o + b, i, o + a) - ERI(j, o + a, i, o + b);
                            res += l1[j * v + b] * v2;
                        }
                    for (int64_t j = 0; j < o; j++)
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t c = 0; c < v; c++)
                                res += l2[((i * o + j) * v + b) * v + c] * ERI(j, o + b, o + c, o + a);
                    for (int64_t j = 0; j < o; j++)
                        for (int64_t k = 0; k < o; k++)
                            for (int64_t b = 0; b < v; b++)
                                res -= l2[((j * o + k) * v + a) * v + b] * ERI(i, j, k, o + b);
                    if (!linear) {
                        for (int64_t k = 0; k < o; k++)
                            for (int64_t c = 0; c < v; c++)
                                res += (2.0 * ERI(i, o + a, k, o + c) - ERI(i, o + c, k, o + a)) * t1[k * v + c];
                    }
                    const double den = (double)(w->eps[core + i] - w->eps[core + o + a]);
                    const double step = res / den;
                    rl1[i * v + a] = step - l1[i * v + a];
                    rmax = fmax(rmax, fabs(rl1[i * v + a]));
                    l1[i * v + a] = step;
                }
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++)
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++) {
                            const int64_t idx = ((i * o + j) * v + a) * v + b;
                            double res = 2.0 * (2.0 * ERI(i, o + a, j, o + b) - ERI(i, o + b, j, o + a)) + t_l2[idx];
                            for (int64_t c = 0; c < v; c++)
                                for (int64_t d = 0; d < v; d++)
                                    res += l2[((i * o + j) * v + c) * v + d] * ERI(o + c, o + a, o + d, o + b);
                            for (int64_t k = 0; k < o; k++)
                                for (int64_t l = 0; l < o; l++)
                                    res += l2[((k * o + l) * v + a) * v + b] * ERI(i, k, j, l);
                            for (int64_t k = 0; k < o; k++)
                                for (int64_t c = 0; c < v; c++) {
                                    res += (2.0 * l2[((i * o + k) * v + a) * v + c] - l2[((i * o + k) * v + c) * v + a])
                                        * (2.0 * ERI(k, o + c, j, o + b) - ERI(k, o + b, j, o + c));
                                    res -= l2[((i * o + k) * v + c) * v + b] * ERI(k, o + a, j, o + c);
                                    res -= l2[((k * o + j) * v + a) * v + c] * ERI(i, o + c, k, o + b);
                                    res -= l2[((i * o + k) * v + c) * v + a] * ERI(k, o + b, j, o + c);
                                }
                            if (!linear) {
                                /* goo / gvv three-body terms in CCSD Lambda */
                                for (int64_t k = 0; k < o; k++) {
                                    res += goo[i * o + k] * (2.0 * ERI(k, o + a, j, o + b) - ERI(k, o + b, j, o + a));
                                    res += goo[j * o + k] * (2.0 * ERI(i, o + a, k, o + b) - ERI(i, o + b, k, o + a));
                                }
                                for (int64_t c = 0; c < v; c++) {
                                    res -= gvv[c * v + a] * (2.0 * ERI(i, o + c, j, o + b) - ERI(i, o + b, j, o + c));
                                    res -= gvv[c * v + b] * (2.0 * ERI(i, o + a, j, o + c) - ERI(i, o + c, j, o + a));
                                }
                            }
                            const double den = (double)(w->eps[core + i] + w->eps[core + j] - w->eps[core + o + a] - w->eps[core + o + b]);
                            const double step = res / den;
                            rl2[idx] = step - l2[idx];
                            rmax = fmax(rmax, fabs(rl2[idx]));
                            l2[idx] = step;
                        }
            if (rmax < tol)
                break;
            if (d_x[0] && d_e[0]) {
                const int slot = diis_cnt < CC_DIIS ? diis_cnt++ : CC_DIIS - 1;
                if (diis_cnt == CC_DIIS && d_x[0] != d_x[CC_DIIS - 1]) {
                    double *tx = d_x[0], *te = d_e[0];
                    for (int s = 0; s < CC_DIIS - 1; s++)
                        d_x[s] = d_x[s + 1], d_e[s] = d_e[s + 1];
                    d_x[CC_DIIS - 1] = tx, d_e[CC_DIIS - 1] = te;
                }
                memcpy(d_x[slot], l1, (size_t)ov * sizeof(double));
                memcpy(d_x[slot] + ov, l2, (size_t)o2v2 * sizeof(double));
                memcpy(d_e[slot], rl1, (size_t)ov * sizeof(double));
                memcpy(d_e[slot] + ov, rl2, (size_t)o2v2 * sizeof(double));
                double *xout = malloc((size_t)ntot * sizeof(double));
                if (xout) {
                    cc_diis(diis_cnt, ntot, d_x, d_e, xout);
                    memcpy(l1, xout, (size_t)ov * sizeof(double));
                    memcpy(l2, xout + ov, (size_t)o2v2 * sizeof(double));
                    free(xout);
                }
            }
        }
        for (int i = 0; i < CC_DIIS; i++)
            free(d_x[i]), free(d_e[i]);
    }

    /* Assemble unrelaxed 1-PDM (poo, pvv, pov) and 2-PDM (gamma_mo) */
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++) {
            double val = 0.0;
            for (int64_t a = 0; a < v; a++)
                val -= l1[j * v + a] * t1[i * v + a];
            for (int64_t k = 0; k < o; k++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        val -= l2[((j * o + k) * v + a) * v + b] * t2[((i * o + k) * v + a) * v + b];
            poo[i * o + j] += val;
        }
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = i + 1; j < o; j++) {
            const double avg = 0.5 * (poo[i * o + j] + poo[j * o + i]);
            poo[i * o + j] = avg, poo[j * o + i] = avg;
        }
    for (int64_t a = 0; a < v; a++)
        for (int64_t b = 0; b < v; b++) {
            double val = 0.0;
            for (int64_t i = 0; i < o; i++)
                val += l1[i * v + a] * t1[i * v + b];
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++)
                    for (int64_t c = 0; c < v; c++)
                        val += l2[((i * o + j) * v + a) * v + c] * t2[((i * o + j) * v + b) * v + c];
            pvv[a * v + b] += val;
        }
    for (int64_t a = 0; a < v; a++)
        for (int64_t b = a + 1; b < v; b++) {
            const double avg = 0.5 * (pvv[a * v + b] + pvv[b * v + a]);
            pvv[a * v + b] = avg, pvv[b * v + a] = avg;
        }
    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++) {
            double val = 0.5 * l1[i * v + a] + t1[i * v + a];
            for (int64_t j = 0; j < o; j++)
                for (int64_t b = 0; b < v; b++)
                    val += 0.5 * l1[j * v + b] * (2.0 * t2[((i * o + j) * v + a) * v + b] - t2[((i * o + j) * v + b) * v + a]);
            pov[i * v + a] = val;
        }

    double cisd_invn = 1.0;
    if (cisd) {
        double norm2 = 1.0;
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++)
                norm2 += 2.0 * (double)t1[i * v + a] * (double)t1[i * v + a];
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        norm2 += (double)t2[((i * o + j) * v + a) * v + b]
                            * (double)(2.0 * t2[((i * o + j) * v + a) * v + b] - t2[((i * o + j) * v + b) * v + a]);
        cisd_invn = (double)(1.0 / norm2);
    }
    /* 2-PDM: ovov (and sym vovo) from l2 + t2 + tau, oooo, vvvv, oovv */
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++) {
                    const double tv = t2[((i * o + j) * v + a) * v + b] + (cisd ? 0.0 : t1[i * v + a] * t1[j * v + b]);
                    const double g_iajb = l2[((i * o + j) * v + a) * v + b]
                        + 2.0 * cisd_invn * (2.0 * tv - (t2[((i * o + j) * v + b) * v + a] + (cisd ? 0.0 : t1[i * v + b] * t1[j * v + a])));
                    gamma_mo[((i * m + o + a) * m + j) * m + o + b] += g_iajb;
                }
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t k = 0; k < o; k++)
                for (int64_t l = 0; l < o; l++) {
                    double val = 0.0;
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            val += l2[((i * o + j) * v + a) * v + b]
                                * (t2[((k * o + l) * v + a) * v + b] + (cisd ? 0.0 : t1[k * v + a] * t1[l * v + b]));
                    gamma_mo[((i * m + k) * m + j) * m + l] += val;
                }
    for (int64_t a = 0; a < v; a++)
        for (int64_t b = 0; b < v; b++)
            for (int64_t c = 0; c < v; c++)
                for (int64_t d = 0; d < v; d++) {
                    double val = 0.0;
                    for (int64_t i = 0; i < o; i++)
                        for (int64_t j = 0; j < o; j++)
                            val += l2[((i * o + j) * v + a) * v + b]
                                * (t2[((i * o + j) * v + c) * v + d] + (cisd ? 0.0 : t1[i * v + c] * t1[j * v + d]));
                    gamma_mo[(((o + a) * m + o + c) * m + o + b) * m + o + d] += val;
                }
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++) {
                    double g_ovvo = 0.0;
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t c = 0; c < v; c++)
                            g_ovvo += l2[((i * o + k) * v + a) * v + c] * t2[((j * o + k) * v + b) * v + c];
                    gamma_mo[((i * m + o + a) * m + o + b) * m + j] -= g_ovvo;
                    gamma_mo[((j * m + o + b) * m + o + a) * m + i] -= g_ovvo;
                }
    /* Symmetrize gamma_mo over p<->q, r<->s, and (pq)<->(rs) preserving 0.5*sum gamma*(pq|rs) */
    double *gsym = calloc((size_t)(m2 * m2 + 1), sizeof(double));
    if (gsym) {
        for (int64_t p = 0; p < m; p++)
            for (int64_t q = 0; q < m; q++)
                for (int64_t r = 0; r < m; r++)
                    for (int64_t s = 0; s < m; s++) {
                        const double v_pqrs = gamma_mo[((p * m + q) * m + r) * m + s];
                        if (v_pqrs == 0.0)
                            continue;
                        const double w8 = 0.125 * v_pqrs;
                        gsym[((p * m + q) * m + r) * m + s] += w8;
                        gsym[((q * m + p) * m + r) * m + s] += w8;
                        gsym[((p * m + q) * m + s) * m + r] += w8;
                        gsym[((q * m + p) * m + s) * m + r] += w8;
                        gsym[((r * m + s) * m + p) * m + q] += w8;
                        gsym[((s * m + r) * m + p) * m + q] += w8;
                        gsym[((r * m + s) * m + q) * m + p] += w8;
                        gsym[((s * m + r) * m + q) * m + p] += w8;
                    }
        memcpy(gamma_mo, gsym, (size_t)(m2 * m2) * sizeof(double));
        free(gsym);
    }
#undef ERI

    const int st = gdft_posthf_grad_from_rdm(w, job, mol, core, o, v, poo, pvv, pov, gamma_mo, grad);
    free(l1), free(l2), free(rl1), free(rl2), free(t_l1), free(t_l2), free(goo), free(gvv), free(poo), free(pvv),
        free(pov), free(gamma_mo);
    return st;
}

int gdft_posthf_cc_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind, double *e_corr,
    double *grad) {
    const int maxit = job->cc_maxcyc > 0 ? job->cc_maxcyc : CC_MAXIT;
    const double tol = job->cc_tol > 0.0 ? job->cc_tol : CC_TOL;
    double *t1 = NULL, *t2 = NULL, *eri = NULL;
    int st = posthf_cc_capped(w, job, mol, kind, maxit, tol, e_corr, &t1, &t2, &eri);
    if (!st && grad) {
        int64_t core = job->nfrozen;
        if (job->nzcore > 0 && job->nzcore < mol->nocc)
            core = job->nzcore;
        const int64_t o = mol->nocc - core, v = w->nmo - mol->nocc;
        st = cc_grad_core(w, job, mol, kind, core, o, v, t1, t2, eri, grad);
    }
    free(t1), free(t2), free(eri);
    return st;
}
