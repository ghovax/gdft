/* Effective core potentials of a molecule: radial and angular quadrature about every atom that carries one. */
#include "../../../include/gdft/gdft_ecp.h"
#include "../../../include/gdft/gdft_trc.h"
#include "../priv.h"
#include "../tbls.h"

enum { ECP_NRAD = 60,
    ECP_BATCH = 128,
    ECP_MAXL = 6 };

/* radial shells whose potential stays below this are skipped */
static const double ECP_SCREEN = 1e-12;

/* the quadrature of one center: its active shells, projectors and the basis values on its points */
typedef struct {
    int64_t nsh, nch, harm_ld, harm_off[ECP_MAXL + 1];
    double radii[ECP_NRAD], wts[ECP_NRAD], loc[ECP_NRAD], *str, *ylm, *vals;
    int8_t act[ECP_NRAD];
    double ang_wt[LEB_N];
} ecpq_t;

static void ecpq_free(ecpq_t *q) {
    free(q->str), free(q->ylm), free(q->vals);
    q->str = q->ylm = q->vals = NULL;
}

/* Treutler-Ahlrichs M4 radii with weights of r^2 dr */
static void radial_rule(double *r, double *wt) {
    const double ln2 = log(2.0), step = M_PI / (ECP_NRAD + 1);
    for (int i = 0; i < ECP_NRAD; i++) {
        const double ang = step * (i + 1), node = cos(ang), logt = log((1.0 - node) / 2.0);
        const double rad = -pow(1.0 + node, 0.6) * logt / ln2;
        const double dr = step * sin(ang) * pow(1.0 + node, 0.6) / ln2 * (-0.6 / (1.0 + node) * logt + 1.0 / (1.0 - node));
        r[i] = (double)rad, wt[i] = (double)(rad * rad * dr);
    }
}

/* shells, harmonics and basis values, with derivatives up to order, of the potential of atom ctr */
static int ecpq_init(ecpq_t *q, const gdft_mol *m, int ctr, int order, double scr, int nthreads) {
    const gdft_ecp *ecp = m->ecp[ctr];
    memset(q, 0, sizeof(*q));
    if (ecp->lmax > ECP_MAXL)
        return -1;
    q->nch = ecp->lmax;
    int64_t chans[ECP_MAXL];
    for (int64_t l = 0; l < q->nch; l++)
        chans[l] = l, q->harm_off[l + 1] = q->harm_off[l] + 2 * l + 1;
    q->harm_ld = q->harm_off[q->nch];

    double radii[ECP_NRAD], wts[ECP_NRAD], local[ECP_NRAD], dirs[3 * LEB_N];
    radial_rule(radii, wts);
    for (int g = 0; g < LEB_N; g++) {
        for (int k = 0; k < 3; k++)
            dirs[3 * g + k] = LEB_PTS[g][k];
        q->ang_wt[g] = LEB_PTS[g][3];
    }
    double *proj = malloc((size_t)(q->nch * ECP_NRAD + 1) * sizeof(double));
    double *harm = malloc((size_t)(LEB_N * (2 * ECP_MAXL + 1)) * sizeof(double));
    q->str = malloc((size_t)(q->nch * ECP_NRAD + 1) * sizeof(double));
    q->ylm = malloc((size_t)(LEB_N * q->harm_ld + 1) * sizeof(double));
    int status = !proj || !harm || !q->str || !q->ylm ? -1 : 0;
    if (!status) {
        gdft_ecp_radial(ecp->ang, ecp->power, ecp->expn, ecp->coeff, ecp->nterm, radii, ECP_NRAD, ecp->lmax, chans,
            q->nch, local, proj, 1);
        q->nsh = gdft_ecp_act(radii, wts, ECP_NRAD, local, proj, q->nch, scr, q->radii, q->wts, q->loc, q->act,
            q->str, 1);
        for (int64_t l = 0; l < q->nch; l++) {
            gdft_ecp_harm(l, dirs, LEB_N, q->ang_wt, harm, 1);
            for (int g = 0; g < LEB_N; g++)
                memcpy(q->ylm + g * q->harm_ld + q->harm_off[l], harm + g * (2 * l + 1), (size_t)(2 * l + 1) * sizeof(double));
        }
    }
    const int64_t npt = q->nsh * LEB_N, ncomp = order == 2 ? 10 : (order ? 4 : 1);
    double center[3], *pts = NULL;
    int64_t *shs = NULL;
    if (!status && npt) {
        pts = malloc((size_t)(3 * npt) * sizeof(double));
        shs = malloc((size_t)m->nbas * sizeof(int64_t));
        q->vals = malloc((size_t)(ncomp * m->nao * npt) * sizeof(double));
        status = !pts || !shs || !q->vals ? -1 : 0;
    }
    if (!status && npt) {
        for (int k = 0; k < 3; k++)
            center[k] = m->xyz_f[3 * ctr + k];
        for (int64_t s = 0; s < m->nbas; s++)
            shs[s] = s;
        gdft_ecp_pts(center, q->radii, dirs, q->nsh, LEB_N, pts, nthreads);
        status = gdft_xc_bas_eval(&m->xc_basis, pts, npt, ECP_BATCH, order, shs, m->nbas, m->nao, nthreads, q->vals);
    }
    free(proj), free(harm), free(pts), free(shs);
    if (status)
        ecpq_free(q);
    return status ? -1 : 0;
}

int gdft_ecp_add(const gdft_mol *m, const gdft_blas *bl, int nthreads, double *mat, double screen) {
    if (!m->necp)
        return 0;
    GDFT_SPAN_FN("drv");
    const double scr = screen > 0.0 ? (double)screen : ECP_SCREEN;
    const int64_t n = m->nao;
    double *pot = calloc((size_t)(n * n), sizeof(double));
    int status = pot ? 0 : -1;
    for (int a = 0; !status && a < m->natm; a++) {
        ecpq_t q;
        if (!m->ecp[a])
            continue;
        status = ecpq_init(&q, m, a, 0, scr, nthreads);
        if (!status && q.nsh)
            gdft_ecp_cmat(bl, q.vals, q.ang_wt, q.loc, q.act, q.wts, q.str, q.ylm, q.harm_off, q.harm_ld, q.nsh, LEB_N,
                q.nch, n, pot, nthreads);
        if (!status)
            ecpq_free(&q);
    }
    if (!status) {
        gdft_ecp_sym(pot, n, nthreads);
        for (int64_t e = 0; e < n * n; e++)
            mat[e] += pot[e];
    }
    free(pot);
    return status;
}

int gdft_ecp_force(const gdft_mol *m, const gdft_blas *bl, const double *dens, int nthreads, double *grad) {
    if (!m->necp)
        return 0;
    GDFT_SPAN_FN("drv");
    const int64_t n = m->nao;
    double *rows = malloc((size_t)(3 * n) * sizeof(double));
    int64_t *atom = malloc((size_t)n * sizeof(int64_t));
    int status = rows && atom ? 0 : -1;
    for (int64_t mu = 0; !status && mu < n; mu++)
        atom[mu] = m->sh_atm[m->ao_sh[mu]];
    for (int a = 0; !status && a < m->natm; a++) {
        ecpq_t q;
        if (!m->ecp[a])
            continue;
        status = ecpq_init(&q, m, a, 1, ECP_SCREEN, nthreads);
        if (!status && q.nsh) {
            memset(rows, 0, (size_t)(3 * n) * sizeof(double));
            gdft_ecp_cgrad(bl, q.vals, q.ang_wt, q.loc, q.act, q.wts, q.str, q.ylm, q.harm_off, q.harm_ld, dens, q.nsh,
                LEB_N, q.nch, n, rows, nthreads);
            gdft_ecp_agrad(rows, atom, n, m->natm, a, grad, nthreads);
        }
        if (!status)
            ecpq_free(&q);
    }
    free(rows), free(atom);
    return status;
}

int gdft_ecp_hess(const gdft_mol *m, const gdft_blas *bl, const double *dens, int nthreads, double *hess,
    double *core_derivs) {
    if (!m->necp)
        return 0;
    GDFT_SPAN_FN("drv");
    const int64_t n = m->nao, nn = n * n;
    const int natm = m->natm, nx = 3 * natm;
    double *bra_i0 = malloc((size_t)(3 * nn) * sizeof(double));
    double *bra_ket = malloc((size_t)(9 * nn) * sizeof(double));
    double *bra_bra = malloc((size_t)(9 * n) * sizeof(double));
    double *hess_f = calloc((size_t)(nx * nx), sizeof(double));
    double *derivs = calloc((size_t)(nx * nn), sizeof(double));
    int64_t *atom = malloc((size_t)n * sizeof(int64_t));
    int status = !bra_i0 || !bra_ket || !bra_bra || !hess_f || !derivs || !atom ? -1 : 0;
    for (int64_t mu = 0; !status && mu < n; mu++)
        atom[mu] = m->sh_atm[m->ao_sh[mu]];
    for (int a = 0; !status && a < natm; a++) {
        ecpq_t q;
        if (!m->ecp[a])
            continue;
        status = ecpq_init(&q, m, a, 2, ECP_SCREEN, nthreads);
        if (!status && q.nsh) {
            memset(bra_i0, 0, (size_t)(3 * nn) * sizeof(double));
            memset(bra_ket, 0, (size_t)(9 * nn) * sizeof(double));
            memset(bra_bra, 0, (size_t)(9 * n) * sizeof(double));
            gdft_ecp_chess(bl, q.vals, q.ang_wt, q.loc, q.act, q.wts, q.str, q.ylm, q.harm_off, q.harm_ld, dens,
                q.nsh, LEB_N, q.nch, n, bra_i0, bra_ket, bra_bra, nthreads);
            gdft_ecp_hprep(bl, bra_i0, bra_ket, bra_bra, dens, atom, n, natm, a, hess_f, derivs, nthreads);
        }
        if (!status)
            ecpq_free(&q);
    }
    if (!status) {
        if (hess)
            for (int A = 0; A < natm; A++)
                for (int B = 0; B < natm; B++)
                    for (int i = 0; i < 3; i++)
                        for (int j = 0; j < 3; j++)
                            hess[((A * natm + B) * 3 + i) * 3 + j] += (double)hess_f[((A * natm + B) * 3 + i) * 3 + j];
        if (core_derivs)
            for (int64_t e = 0; e < nx * nn; e++)
                core_derivs[e] += derivs[e];
    }
    free(bra_i0), free(bra_ket), free(bra_bra), free(hess_f), free(derivs), free(atom);
    return status;
}
