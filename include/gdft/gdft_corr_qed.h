#pragma once
/* EOM-IP/EA/SF-CCSD entry points. */
#include "../gdft_drv.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    GDFT_EOM_IP = 1,
    GDFT_EOM_EA = 2,
    GDFT_EOM_SF = 3
};

int gdft_eom_ipeasf_run(const void *wfn, const gdft_job *job, const void *mol,
    int mode, int nroots, double *evals_ha, double *r1_out);

#ifdef __cplusplus
}
#endif
