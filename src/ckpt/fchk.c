/* Gaussian formatted checkpoint. Spherical functions are reordered from libcint's m = -l..l to Gaussian's
 * 0, +1, -1, +2, -2 order; p functions are x, y, z in both. */
#include "../../include/gdft/gdft_ckpt.h"
#include "../../include/gdft/gdft_pg.h"
#include "../../include/gdft/gdft_trc.h"
#include "../../include/gdft_drv.h"
#include "mkdirp.h"
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

static const double PI_D = 3.14159265358979323846;
/* shell type of the format: l, negated for spherical d and above */
static int sh_type(int l, int cart) { return l < 2 || cart ? l : -l; }

static void put_fmt(FILE *fp, const char *fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n > 0)
        fwrite(buf, 1, (size_t)n < sizeof(buf) ? (size_t)n : sizeof(buf) - 1, fp);
}

static void put_int(FILE *fp, const char *name, long v) { put_fmt(fp, "%-40s   I     %12ld\n", name, v); }

static void put_real(FILE *fp, const char *name, double v) { put_fmt(fp, "%-40s   R     %22.15E\n", name, v); }

static void put_ints(FILE *fp, const char *name, const long *v, long n) {
    put_fmt(fp, "%-40s   I   N=%12ld\n", name, n);
    for (long i = 0; i < n; i++)
        put_fmt(fp, "%12ld%s", v[i], i % 6 == 5 || i == n - 1 ? "\n" : "");
}

static void put_reals(FILE *fp, const char *name, const double *v, long n) {
    put_fmt(fp, "%-40s   R   N=%12ld\n", name, n);
    for (long i = 0; i < n; i++)
        put_fmt(fp, "%16.8E%s", v[i], i % 5 == 4 || i == n - 1 ? "\n" : "");
}

double gdft_prim_norm(int l, double a) {
    return sqrt(pow(2.0, 2 * l + 3) * tgamma(l + 2.0) * pow(2.0 * a, l + 1.5) / (tgamma(2.0 * l + 3.0) * sqrt(PI_D)));
}

/* order[i] is the library function that the format lists i-th, and scale[f] turns a coefficient of library function f
 * into one of a normalized function: Cartesian d functions of libcint carry no angular normalization */
static void fn_order(const gdft_ckpt *c, long *order, double *scale) {
    /* XX, YY, ZZ, XY, XZ, YZ of the format in libcint's xx, xy, xz, yy, yz, zz, and their squared norms over pi */
    static const int CART[6] = { 0, 3, 5, 1, 2, 4 };
    static const double NORM[6] = { 4.0 / 5.0, 4.0 / 5.0, 4.0 / 5.0, 4.0 / 15.0, 4.0 / 15.0, 4.0 / 15.0 };
    long first = 0;
    for (int s = 0; s < c->nshell; s++) {
        const int l = c->sh_l[s], cart = l == 2 && c->cartd, nf = gdft_nfn(l, cart);
        for (int i = 0; i < nf; i++) {
            const int m = (i + 1) / 2 * (i % 2 ? 1 : -1);
            order[first + i] = first + (cart ? CART[i] : l < 2 ? i
                                                               : l + m);
            scale[order[first + i]] = cart ? sqrt(NORM[i] * PI_D) : 1.0;
        }
        first += nf;
    }
}

int gdft_fchk_save(const gdft_ckpt *c, const char *path) {
    GDFT_SPAN_FN("ckpt");
    if (!c->mo || !c->eps || !c->dens || !c->nshell || !c->z || !c->xyz)
        return GDFT_CK_ECORRUPT;
    const long natm = c->natm, nao = c->nao, nmo = c->nmo, nsh = c->nshell, npr = c->nprim;
    const long ntri = nao * (nao + 1) / 2;
    long nfn = 0, nelec = -c->charge, lmax = 0, kmax = 0;
    for (int s = 0; s < nsh; s++) {
        nfn += gdft_nfn(c->sh_l[s], c->sh_l[s] == 2 && c->cartd);
        lmax = c->sh_l[s] > lmax ? c->sh_l[s] : lmax;
        kmax = c->sh_nprim[s] > kmax ? c->sh_nprim[s] : kmax;
    }
    if (nfn != nao)
        return GDFT_CK_ECORRUPT;
    for (int a = 0; a < natm; a++)
        nelec += c->z[a] - (c->ncore ? c->ncore[a] : 0);
    const long nlong = natm > 3 * nsh ? natm : 3 * nsh;
    long nreal = nao * nmo;
    if (ntri > nreal)
        nreal = ntri;
    if (3 * nsh > nreal)
        nreal = 3 * nsh;
    if (3 * natm > nreal)
        nreal = 3 * natm;
    if (npr > nreal)
        nreal = npr;
    long *li = malloc((size_t)nlong * sizeof(long)), *order = malloc((size_t)nao * sizeof(long));
    double *re = calloc((size_t)nreal + 1, sizeof(double)), *scale = malloc((size_t)nao * sizeof(double));
    ckpt_mkdirp(path);
    FILE *fp = li && order && re && scale ? fopen(path, "w") : NULL;
    if (!fp)
        return free(li), free(order), free(re), free(scale), GDFT_CK_EWRITE;
    fn_order(c, order, scale);

    put_fmt(fp, "%.72s\n%-10.10s%-30.30s%30.30s\n", c->title, c->jobtype, c->method, c->label);
    put_int(fp, "Number of atoms", natm);
    put_int(fp, "Charge", c->charge);
    put_int(fp, "Multiplicity", c->mult);
    put_int(fp, "Number of electrons", nelec);
    const long unpaired = c->mult > 1 ? c->mult - 1 : 0;
    put_int(fp, "Number of alpha electrons", (nelec + unpaired) / 2);
    put_int(fp, "Number of beta electrons", (nelec - unpaired) / 2);
    put_int(fp, "Number of basis functions", nao);
    put_int(fp, "Number of independent functions", nmo);
    for (int a = 0; a < natm; a++)
        li[a] = c->z[a];
    put_ints(fp, "Atomic numbers", li, natm);
    for (int a = 0; a < natm; a++)
        re[a] = c->z[a] - (c->ncore ? c->ncore[a] : 0);
    put_reals(fp, "Nuclear charges", re, natm);
    put_reals(fp, "Current cartesian coordinates", c->xyz, 3 * natm);
    /* the most abundant isotopes */
    for (int a = 0; a < natm; a++) {
        re[a] = gdft_pg_mass(c->z[a]);
        li[a] = lround(re[a]);
    }
    put_ints(fp, "Integer atomic weights", li, natm);
    put_reals(fp, "Real atomic weights", re, natm);
    put_int(fp, "Number of contracted shells", nsh);
    put_int(fp, "Number of primitive shells", npr);
    put_int(fp, "Pure/Cartesian d shells", c->cartd ? 1 : 0);
    put_int(fp, "Pure/Cartesian f shells", 0);
    put_int(fp, "Highest angular momentum", lmax);
    put_int(fp, "Largest degree of contraction", kmax);
    for (int s = 0; s < nsh; s++)
        li[s] = sh_type(c->sh_l[s], c->sh_l[s] == 2 && c->cartd);
    put_ints(fp, "Shell types", li, nsh);
    for (int s = 0; s < nsh; s++)
        li[s] = c->sh_nprim[s];
    put_ints(fp, "Number of primitives per shell", li, nsh);
    for (int s = 0; s < nsh; s++)
        li[s] = c->sh_atom[s] + 1;
    put_ints(fp, "Shell to atom map", li, nsh);
    put_reals(fp, "Primitive exponents", c->expn, npr);
    for (long s = 0, p = 0; s < nsh; s++)
        for (int k = 0; k < c->sh_nprim[s]; k++, p++)
            re[p] = c->coeffs[p] / gdft_prim_norm(c->sh_l[s], c->expn[p]);
    put_reals(fp, "Contraction coefficients", re, npr);
    for (int s = 0; s < nsh; s++)
        for (int k = 0; k < 3; k++)
            re[3 * s + k] = c->xyz[3 * c->sh_atom[s] + k];
    put_reals(fp, "Coordinates of each shell", re, 3 * nsh);
    put_real(fp, "SCF Energy", c->energy);
    put_real(fp, "Total Energy", c->energy);
    const double *const eps[2] = { c->eps, c->eps_b }, *const mo[2] = { c->mo, c->mo_b };
    const double *const dens[2] = { c->dens, c->spin_dens };
    static const char *const SPIN[2] = { "Alpha", "Beta" };
    static const char *const DENS[2] = { "Total SCF Density", "Spin SCF Density" };
    const int nspin = c->mo_b && c->eps_b && c->spin_dens ? 2 : 1;
    char name[48];
    for (int s = 0; s < nspin; s++) {
        for (long k = 0; k < nmo; k++)
            re[k] = eps[s][k];
        snprintf(name, sizeof(name), "%s Orbital Energies", SPIN[s]);
        put_reals(fp, name, re, nmo);
    }
    for (int s = 0; s < nspin; s++) {
        for (long k = 0; k < nmo; k++)
            for (long i = 0; i < nao; i++)
                re[k * nao + i] = scale[order[i]] * mo[s][order[i] * nmo + k];
        snprintf(name, sizeof(name), "%s MO coefficients", SPIN[s]);
        put_reals(fp, name, re, nao * nmo);
    }
    for (int s = 0; s < nspin; s++) {
        for (long i = 0, t = 0; i < nao; i++)
            for (long j = 0; j <= i; j++, t++)
                re[t] = scale[order[i]] * scale[order[j]] * dens[s][order[i] * nao + order[j]];
        put_reals(fp, DENS[s], re, ntri);
    }
    if (c->grad)
        put_reals(fp, "Cartesian Gradient", c->grad, 3 * natm);
    const int bad = ferror(fp) | fclose(fp);
    free(li), free(order), free(re), free(scale);
    return bad ? GDFT_CK_EWRITE : GDFT_CK_OK;
}
