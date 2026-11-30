/* The basis set in the layouts of GFInput and GFPrint, shells in Gaussian's order with S and P of equal exponents
 * joined into SP. */
#include "g16.h"
#include <math.h>
#include <string.h>

enum { MAXPRIM = 64,
    MAXSH = 128 };

const gdft_elem *g16_elem(const gdft_job *job, int z) {
    for (int e = 0; e < job->nelem; e++)
        if (job->elems[e].z == z && !strcmp(job->elems[e].basis, job->basis))
            return &job->elems[e];
    return NULL;
}

/* one printed shell: contraction ctr of sh, with the P shell sharing its exponents when it is an SP shell */
typedef struct {
    const gdft_sh *sh, *p;
    int ctr;
} shell;

static int same_expn(const gdft_sh *a, const gdft_sh *b) {
    if (a->nprim != b->nprim)
        return 0;
    for (int k = 0; k < a->nprim; k++)
        if (a->expn[k] != b->expn[k])
            return 0;
    return 1;
}

static int list_shells(const gdft_elem *el, shell *out) {
    int n = 0, used[MAXSH] = { 0 };
    const int nsh = el->nshell < MAXSH ? el->nshell : MAXSH;
    for (int s = 0; s < nsh; s++) {
        const gdft_sh *sh = &el->shs[s], *p = NULL;
        if (used[s])
            continue;
        for (int t = s + 1; !p && !sh->l && sh->nctr == 1 && t < nsh; t++)
            if (!used[t] && el->shs[t].l == 1 && el->shs[t].nctr == 1 && same_expn(sh, &el->shs[t]))
                p = &el->shs[t], used[t] = 1;
        for (int c = 0; c < sh->nctr && n < MAXSH; c++)
            out[n++] = (shell) { sh, p, c };
    }
    return n;
}

/* coefficients of unit-normalized primitives, scaled so that the contraction has unit norm */
static void overlap_coeffs(const gdft_sh *sh, int ctr, double *c) {
    const int n = sh->nprim < MAXPRIM ? sh->nprim : MAXPRIM;
    for (int k = 0; k < n; k++)
        c[k] = sh->coeffs[(size_t)ctr * sh->nprim + k] / gdft_prim_norm(sh->l, sh->expn[k]);
    double norm = 0.0;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            norm += c[i] * c[j] * pow(2.0 * sqrt(sh->expn[i] * sh->expn[j]) / (sh->expn[i] + sh->expn[j]), sh->l + 1.5);
    for (int k = 0; k < n; k++)
        c[k] /= sqrt(norm);
}

static const char *shell_name(const shell *s) {
    static const char *const NAMES[] = { "S", "P", "D", "F", "G", "H", "I" };
    return s->p ? "SP" : s->sh->l < 7 ? NAMES[s->sh->l]
                                      : "?";
}

static void print_prims(FILE *out, const shell *s) {
    double c[MAXPRIM], cp[MAXPRIM];
    char buf[3][32];
    overlap_coeffs(s->sh, s->ctr, c);
    if (s->p)
        overlap_coeffs(s->p, 0, cp);
    for (int k = 0; k < s->sh->nprim && k < MAXPRIM; k++) {
        fprintf(out, "%22s%18s", g16_frac(s->sh->expn[k], 10, buf[0], sizeof(buf[0])),
            g16_frac(c[k], 10, buf[1], sizeof(buf[1])));
        if (s->p)
            fprintf(out, "%18s", g16_frac(cp[k], 10, buf[2], sizeof(buf[2])));
        fputc('\n', out);
    }
}

static void print_input(FILE *out, const gjf_job *in, const gdft_job *job) {
    shell list[MAXSH];
    fprintf(out, " AO basis set in the form of general basis input (Overlap normalization):\n");
    for (int a = 0; a < in->natm; a++) {
        const gdft_elem *el = g16_elem(job, in->z[a]);
        const int n = el ? list_shells(el, list) : 0;
        fprintf(out, "%7d 0\n", a + 1);
        for (int s = 0; s < n; s++) {
            fprintf(out, " %-2s%3d 1.00%21.12f\n", shell_name(&list[s]), list[s].sh->nprim, 0.0);
            print_prims(out, &list[s]);
        }
        fprintf(out, " ****\n");
    }
    fprintf(out, " \n");
}

static void print_shells(FILE *out, const gjf_job *in, const gdft_job *job) {
    shell list[MAXSH];
    int num = 0, first = 1;
    fprintf(out, " AO basis set (Overlap normalization):\n");
    for (int a = 0; a < in->natm; a++) {
        const gdft_elem *el = g16_elem(job, in->z[a]);
        const int n = el ? list_shells(el, list) : 0;
        char atom[16];
        snprintf(atom, sizeof(atom), "%s%d", g16_symbol(in->z[a]), a + 1);
        for (int s = 0; s < n; s++) {
            const int nfn = list[s].p ? 4 : gdft_nfn(list[s].sh->l, list[s].sh->l == 2 && in->cartd);
            fprintf(out, " Atom %-9sShell%6d %-2s%3d     bf%5d -%6d", atom, ++num, shell_name(&list[s]),
                list[s].sh->nprim, first, first + nfn - 1);
            for (int i = 0; i < 3; i++)
                fprintf(out, "%20.12f", in->xyz[3 * a + i]);
            fputc('\n', out);
            print_prims(out, &list[s]);
            first += nfn;
        }
    }
}

void g16_print_basis(FILE *out, const gjf_job *in, const gdft_job *job) {
    if (in->gfinput)
        print_input(out, in, job);
    if (in->gfprint)
        print_shells(out, in, job);
}
