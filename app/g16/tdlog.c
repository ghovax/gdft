/* The preamble and the solver iterations of excited states. */
#include "g16.h"
#include <stdlib.h>

static const double HARTREE_EV = 27.211386245988;

void g16_on_td(void *ctx, const gdft_td_iter *it) {
    g16_trace *t = ctx;
    FILE *out = t->tdlog;
    if (!out)
        return;
    double *ha = realloc(t->tdha, (size_t)it->nroot * sizeof(double));
    if (!ha)
        return;
    t->tdha = ha;
    if (it->iter == 1) {
        fprintf(out, "%6d initial guesses have been made.\n", (int)it->nnew);
        fprintf(out, " Convergence on wavefunction:    %18.15f\n", it->tol);
        fprintf(out, " Max sub-space:%6d roots to seek:%6d dimension of matrix:%11lld\n", (int)it->cap, it->nroot,
            (long long)it->npair);
    }
    fprintf(out, " Iteration %5d Dimension %5d NMult %5d NNew %6d\n", it->iter, (int)it->dim, (int)(it->dim - it->nnew),
        (int)it->nnew);
    for (int s = 0; it->iter > 1 && s < it->nroot; s++) {
        if (it->delta[s] > it->tol)
            fprintf(out, " Root %6d not converged, maximum delta is %20.15f\n", s + 1, it->delta[s]);
        else
            fprintf(out, " Root %6d has converged.\n", s + 1);
    }
    fprintf(out, " Excitation Energies [eV] at current iteration:\n");
    for (int s = 0; s < it->nroot; s++) {
        fprintf(out, " Root %6d : %20.15f", s + 1, it->ha[s] * HARTREE_EV);
        if (it->iter > 1)
            fprintf(out, "   Change is %20.15f", (it->ha[s] - ha[s]) * HARTREE_EV);
        fputc('\n', out);
        ha[s] = it->ha[s];
    }
    if (it->done)
        fprintf(out, " Convergence achieved on expansion vectors.\n");
    fflush(out);
#ifdef __EMSCRIPTEN__
    double maxd = 0.0;
    for (int s = 0; it->iter > 1 && s < it->nroot; s++)
        if (it->delta[s] > maxd)
            maxd = it->delta[s];
    g16_on_td_js(t->nstep + 1, it->iter, it->nroot, it->nroot > 0 ? it->ha[0] * HARTREE_EV : 0.0, maxd);
#endif
}

void g16_print_td_iters(g16_trace *t, const gdft_res *res) {
    FILE *out = t->out, *held = t->tdlog;
    const int nmo = (int)res->nmo, nocc = t->prop ? t->prop->nocc : 0;
    if (t->in->level == GJF_TERSE || !held)
        return;
    const int core = t->in->nfrozen;
    fprintf(out, " Range of M.O.s used for correlation:%6d%6d\n", core + 1, nmo);
    fprintf(out, " NBasis=%6d NAE=%6d NBE=%6d NFC=%6d NFV=%6d\n", g16_nbas(t->in, t->job), nocc, nocc, core, 0);
    fprintf(out, " NROrb=%7d NOA=%6d NOB=%6d NVA=%6d NVB=%6d\n", nmo - core, nocc - core, nocc - core, nmo - nocc, nmo - nocc);
    const long end = ftell(held);
    char line[256];
    if (end >= 0 && !fseek(held, 0, SEEK_SET))
        for (long at = 0; at >= 0 && at < end && fgets(line, sizeof(line), held); at = ftell(held))
            fputs(line, out);
    fflush(out);
    rewind(held); /* the next geometry writes over what was copied */
}
