/* Minimal WebAssembly entry point over the libgdft in-memory execution API. */
#include "g16.h"
#include <stdlib.h>

int rw_g16_eval(const char *gjf_text, char **out_log, size_t *out_len) {
    gdft_diag diag = { 0 };
    return g16_run_gjf_mem(gjf_text, out_log, out_len, &diag);
}

void rw_g16_free(void *ptr) { free(ptr); }
