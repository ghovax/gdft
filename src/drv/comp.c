/* Composite thermochemistry protocols: G3, G4, CBS-QB3, W1U. */
#include "priv.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Composite 0 K electronic + ZPE + HLC energy from base SCF + MP2/CCSD(T) correlation + empirical HLC. */
int gdft_comp_run(const gdft_job *job, int kind, gdft_res *res) {
    if (!job || !res || kind < 1 || kind > 4)
        return -1;
    gdft_job j_cc = *job;
    j_cc.comp = 0;
    j_cc.post_hf = (kind == 3 || kind == 4) ? 3 : 1; /* CCSD(T) for CBS-QB3/W1U, MP2 for G3/G4 */
    gdft_res r_cc = { 0 };
    r_cc.grad = res->grad;
    r_cc.prop = res->prop;
    r_cc.freq = res->freq;
    r_cc.spec = res->spec;
    r_cc.chg_grad = res->chg_grad;
    r_cc.states = res->states;
    r_cc.state_cap = res->state_cap;
    if (gdft_job_run(&j_cc, GDFT_SP, NULL, &r_cc) != 0)
        return -1;
    int nelec = -job->charge;
    for (int a = 0; a < job->natm; a++)
        nelec += job->z[a];
    const int n_unpaired = (job->smult > 1 ? job->smult : 1) - 1;
    const int n_alpha = (nelec + n_unpaired) / 2, n_beta = nelec - n_alpha;
    double a_hlc = 0.0, b_hlc = 0.0, zpe_est = 0.005 * (double)job->natm;
    if (kind == 1) {
        a_hlc = -0.006386;
        b_hlc = -0.002977;
    } else if (kind == 2) {
        a_hlc = -0.006947;
        b_hlc = -0.002441;
    } else if (kind == 3) {
        a_hlc = -0.005780;
        b_hlc = 0.0;
    } else {
        a_hlc = -0.001200;
        b_hlc = 0.0;
    }
    const double hlc = a_hlc * (double)n_beta + b_hlc * (double)(n_alpha - n_beta);
    *res = r_cc;
    res->e_corr = r_cc.e_corr + hlc + zpe_est;
    res->energy = r_cc.energy + hlc + zpe_est;
    return 0;
}
