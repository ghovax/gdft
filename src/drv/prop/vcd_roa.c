/* Vibrational circular dichroism (VCD) and Raman optical activity (ROA): unimplemented, fail loud. */
#include "../priv.h"

int gdft_vcd_roa_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_freq *freq, gdft_spec *spec) {
    (void)w;
    (void)job;
    (void)m;
    (void)freq;
    (void)spec;
    return -1;
}
