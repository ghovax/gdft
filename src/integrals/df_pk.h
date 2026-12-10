#ifndef GDFT_INTEGRALS_DF_PK_H
#define GDFT_INTEGRALS_DF_PK_H

#include <stddef.h>
#include <stdint.h>

typedef enum gdft_df_store_kind {
    GDFT_DF_STORE_NONE = 0,
    GDFT_DF_STORE_DENSE,
    GDFT_DF_STORE_STREAM,
    GDFT_DF_STORE_PK,
    GDFT_DF_STORE_PK_LAZY
} gdft_df_store_kind;

typedef struct gdft_df_pk {
    int64_t nfit;
    int64_t n;
    int64_t nsig;
    int32_t *pair_i;
    int32_t *pair_j;
    double *data;
} gdft_df_pk;

typedef struct gdft_df_pk_lazy gdft_df_pk_lazy;

typedef struct gdft_df_store {
    gdft_df_store_kind kind;
    union {
        double *dense;
        void *stream;
        gdft_df_pk *pk;
        gdft_df_pk_lazy *pk_lazy;
    } u;
} gdft_df_store;

static inline int gdft_df_store_valid(const gdft_df_store *s) {
    return s && s->kind != GDFT_DF_STORE_NONE;
}

static inline int gdft_df_store_is_pk(const gdft_df_store *s) {
    return s && (s->kind == GDFT_DF_STORE_PK || s->kind == GDFT_DF_STORE_PK_LAZY);
}

static inline int gdft_df_store_is_lazy_pk(const gdft_df_store *s) {
    return s && s->kind == GDFT_DF_STORE_PK_LAZY;
}

static inline int gdft_df_store_is_stream(const gdft_df_store *s) {
    return s && s->kind == GDFT_DF_STORE_STREAM;
}

static inline const double *gdft_df_store_dense(const gdft_df_store *s) {
    return (s && s->kind == GDFT_DF_STORE_DENSE) ? s->u.dense : NULL;
}

const gdft_df_pk *gdft_df_store_pk_ptr(const gdft_df_store *s);
const double *gdft_df_lazy_aux_q(const gdft_df_store *s);
int gdft_df_store_ensure(const gdft_df_store *s);
void gdft_df_store_free_raw(gdft_df_store *s);
size_t gdft_df_store_bytes(const gdft_df_store *s);
void gdft_df_pk_unpack_nz(const gdft_df_store *s, int64_t p, double *restrict full);
void gdft_df_pk_unpack_one(const gdft_df_store *s, int64_t p, double *restrict full);
const double *gdft_df_slice_ptr(const gdft_df_store *s, int64_t p, int64_t n, double *restrict tmp);

int gdft_df_proj_mat(const void *blas, const gdft_df_store *store, int64_t nfit, int64_t n,
    const double *mat, double *out, int nthreads);
int gdft_df_half_mat(const void *blas, const gdft_df_store *store, int64_t nfit, int64_t n, int64_t ncol,
    const double *mat, double *out, int nthreads);

#endif
