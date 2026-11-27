/* Gaussian formatted checkpoint. Spherical functions are reordered from libcint's m = -l..l to Gaussian's
 * 0, +1, -1, +2, -2 order; p functions are x, y, z in both. */
#include "../../include/gdft/gdft_ckpt.h"
#include "../../include/gdft/gdft_trc.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static const double PI_D = 3.14159265358979323846;
/* shell type of the format: l, negated for spherical d and above */
static int sh_type(int l) { return l < 2 ? l : -l; }

static void put_int(FILE *fp, const char *name, long v) { fprintf(fp, "%-40s   I     %12ld\n", name, v); }

static void put_real(FILE *fp, const char *name, double v) { fprintf(fp, "%-40s   R     %22.15E\n", name, v); }

static void put_ints(FILE *fp, const char *name, const long *v, long n) {
    fprintf(fp, "%-40s   I   N=%12ld\n", name, n);
    for (long i = 0; i < n; i++) fprintf(fp, "%12ld%s", v[i], i % 6 == 5 || i == n - 1 ? "\n" : "");
}

static void put_reals(FILE *fp, const char *name, const double *v, long n) {
    fprintf(fp, "%-40s   R   N=%12ld\n", name, n);
    for (long i = 0; i < n; i++) fprintf(fp, "%16.8E%s", v[i], i % 5 == 4 || i == n - 1 ? "\n" : "");
}

/* radial normalization of one primitive, the factor the stored coefficients carry */
static double prim_norm(int l, double a) {
    return sqrt(pow(2.0, 2 * l + 3) * tgamma(l + 2.0) * pow(2.0 * a, l + 1.5) / (tgamma(2.0 * l + 3.0) * sqrt(PI_D)));
}

/* order[i] is the library function that the format lists i-th */
static void fn_order(const gdft_ckpt *c, long *order) {
    long first = 0;
    for (int s = 0; s < c->nshell; s++) {
        const int l = c->sh_l[s], nf = 2 * l + 1;
        for (int i = 0; i < nf; i++) {
            const int m = (i + 1) / 2 * (i % 2 ? 1 : -1);
            order[first + i] = first + (l < 2 ? i : l + m);
        }
        first += nf;
    }
}

int gdft_fchk_save(const gdft_ckpt *c, const char *path) {
    GDFT_SPAN_FN("ckpt");
    if (!c->mo || !c->eps || !c->dens || !c->nshell || !c->z || !c->xyz) return GDFT_CK_ECORRUPT;
    const long natm = c->natm, nao = c->nao, nmo = c->nmo, nsh = c->nshell, npr = c->nprim;
    const long ntri = nao * (nao + 1) / 2;
    long nfn = 0, nelec = -c->charge, lmax = 0, kmax = 0;
    for (int s = 0; s < nsh; s++) {
        nfn += 2 * c->sh_l[s] + 1;
        lmax = c->sh_l[s] > lmax ? c->sh_l[s] : lmax;
        kmax = c->sh_nprim[s] > kmax ? c->sh_nprim[s] : kmax;
    }
    if (nfn != nao) return GDFT_CK_ECORRUPT;
    for (int a = 0; a < natm; a++) nelec += c->z[a];
    const long nlong = natm > 3 * nsh ? natm : 3 * nsh;
    long nreal = nao * nmo;
    if (ntri > nreal) nreal = ntri;
    if (3 * nsh > nreal) nreal = 3 * nsh;
    if (3 * natm > nreal) nreal = 3 * natm;
    if (npr > nreal) nreal = npr;
    long *li = malloc((size_t)nlong * sizeof(long)), *order = malloc((size_t)nao * sizeof(long));
    double *re = malloc((size_t)nreal * sizeof(double));
    FILE *fp = li && order && re ? fopen(path, "w") : NULL;
    if (!fp) return free(li), free(order), free(re), GDFT_CK_EWRITE;
    fn_order(c, order);

    fprintf(fp, "%.72s\n%-10.10s%-30.30s%30.30s\n", c->title, c->jobtype, c->method, c->label);
    put_int(fp, "Number of atoms", natm);
    put_int(fp, "Charge", c->charge);
    put_int(fp, "Multiplicity", c->mult);
    put_int(fp, "Number of electrons", nelec);
    put_int(fp, "Number of alpha electrons", nelec / 2);
    put_int(fp, "Number of beta electrons", nelec / 2);
    put_int(fp, "Number of basis functions", nao);
    put_int(fp, "Number of independent functions", nmo);
    for (int a = 0; a < natm; a++) li[a] = c->z[a];
    put_ints(fp, "Atomic numbers", li, natm);
    for (int a = 0; a < natm; a++) re[a] = c->z[a];
    put_reals(fp, "Nuclear charges", re, natm);
    put_reals(fp, "Current cartesian coordinates", c->xyz, 3 * natm);
    /* the most abundant isotopes of the elements the library has bases for */
    for (int a = 0; a < natm; a++) {
        const int z = c->z[a];
        li[a] = z == 1 ? 1 : 2 * z;
        re[a] = z == 1 ? 1.00782504 : z == 6 ? 12.0 : z == 7 ? 14.003074 : z == 8 ? 15.99491464 : 2.0 * z;
    }
    put_ints(fp, "Integer atomic weights", li, natm);
    put_reals(fp, "Real atomic weights", re, natm);
    put_int(fp, "Number of contracted shells", nsh);
    put_int(fp, "Number of primitive shells", npr);
    put_int(fp, "Pure/Cartesian d shells", 0);
    put_int(fp, "Pure/Cartesian f shells", 0);
    put_int(fp, "Highest angular momentum", lmax);
    put_int(fp, "Largest degree of contraction", kmax);
    for (int s = 0; s < nsh; s++) li[s] = sh_type(c->sh_l[s]);
    put_ints(fp, "Shell types", li, nsh);
    for (int s = 0; s < nsh; s++) li[s] = c->sh_nprim[s];
    put_ints(fp, "Number of primitives per shell", li, nsh);
    for (int s = 0; s < nsh; s++) li[s] = c->sh_atom[s] + 1;
    put_ints(fp, "Shell to atom map", li, nsh);
    put_reals(fp, "Primitive exponents", c->expn, npr);
    for (long s = 0, p = 0; s < nsh; s++)
        for (int k = 0; k < c->sh_nprim[s]; k++, p++) re[p] = c->coeffs[p] / prim_norm(c->sh_l[s], c->expn[p]);
    put_reals(fp, "Contraction coefficients", re, npr);
    for (int s = 0; s < nsh; s++)
        for (int k = 0; k < 3; k++) re[3 * s + k] = c->xyz[3 * c->sh_atom[s] + k];
    put_reals(fp, "Coordinates of each shell", re, 3 * nsh);
    put_real(fp, "SCF Energy", c->energy);
    put_real(fp, "Total Energy", c->energy);
    for (long k = 0; k < nmo; k++) re[k] = c->eps[k];
    put_reals(fp, "Alpha Orbital Energies", re, nmo);
    for (long k = 0; k < nmo; k++)
        for (long i = 0; i < nao; i++) re[k * nao + i] = c->mo[order[i] * nmo + k];
    put_reals(fp, "Alpha MO coefficients", re, nao * nmo);
    for (long i = 0, t = 0; i < nao; i++)
        for (long j = 0; j <= i; j++, t++) re[t] = c->dens[order[i] * nao + order[j]];
    put_reals(fp, "Total SCF Density", re, ntri);
    if (c->grad) put_reals(fp, "Cartesian Gradient", c->grad, 3 * natm);
    const int bad = ferror(fp) | fclose(fp);
    free(li), free(order), free(re);
    return bad ? GDFT_CK_EWRITE : GDFT_CK_OK;
}
