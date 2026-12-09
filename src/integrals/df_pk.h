#ifndef GDFT_INTEGRALS_DF_PK_H
#define GDFT_INTEGRALS_DF_PK_H

#include <stddef.h>
#include <stdint.h>

#define GDFT_DF_PK_MAGIC 0x7FF8474446545033ULL

typedef struct gdft_df_pk {
    uint64_t magic;
    int64_t nfit;
    int64_t n;
    int64_t nsig;
    int32_t *pair_i;
    int32_t *pair_j;
    double *data;
} gdft_df_pk;

int gdft_df_is_pk(const double *store);
void gdft_df_pk_free(void *store);
size_t gdft_df_pk_bytes(const double *store);
void gdft_df_pk_unpack_one(const double *store, int64_t p, double *restrict full);

#endif
