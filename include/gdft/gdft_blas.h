/* CBLAS ILP64 entry points handed over by gdft.kernels.blas.Blas. */
#pragma once
#include <stddef.h>
#include <stdint.h>

enum { ROW_MAJOR = 101, NO_TRANS = 111, TRANS = 112, UPPER = 121, LOWER = 122 };

typedef struct {
    void (*dgemm)(int, int, int, int64_t, int64_t, int64_t, double, const double *, int64_t, const double *, int64_t,
                  double, double *, int64_t);
    void (*sgemm)(int, int, int, int64_t, int64_t, int64_t, float, const float *, int64_t, const float *, int64_t,
                  float, float *, int64_t);
    void (*set_threads)(int);
    int (*get_threads)(void);
    void (*dsyrk)(int, int, int, int64_t, int64_t, double, const double *, int64_t, double, double *, int64_t);
    void (*ssyrk)(int, int, int, int64_t, int64_t, float, const float *, int64_t, float, float *, int64_t);
    /* Fortran LAPACK, ILP64; use through gdft_linalg.h. */
    void (*dsyevd)(const char *, const char *, const int64_t *, double *, const int64_t *, double *, double *,
                   const int64_t *, int64_t *, const int64_t *, int64_t *, size_t, size_t);
    void (*dpotrf)(const char *, const int64_t *, double *, const int64_t *, int64_t *, size_t);
    void (*dtrtri)(const char *, const char *, const int64_t *, double *, const int64_t *, int64_t *, size_t, size_t);
    void (*dgesv)(const int64_t *, const int64_t *, double *, const int64_t *, int64_t *, double *, const int64_t *,
                  int64_t *);
    void (*sgetrf)(const int64_t *, const int64_t *, float *, const int64_t *, int64_t *, int64_t *);
    void (*sgetrs)(const char *, const int64_t *, const int64_t *, const float *, const int64_t *, const int64_t *,
                   float *, const int64_t *, int64_t *, size_t);
    void (*ssyevd)(const char *, const char *, const int64_t *, float *, const int64_t *, float *, float *,
                   const int64_t *, int64_t *, const int64_t *, int64_t *, size_t, size_t);
    void (*ssyr2k)(int, int, int, int64_t, int64_t, float, const float *, int64_t, const float *, int64_t, float, float *,
                   int64_t);
} Blas;
