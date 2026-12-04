/* Composite thermochemistry protocols (G3, G4, CBS-QB3, W1U): unimplemented, fail loud. */
#include "priv.h"

int gdft_comp_run(const gdft_job *job, int kind, gdft_res *res) {
    (void)job;
    (void)kind;
    (void)res;
    return -1;
}
