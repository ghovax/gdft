#pragma once
#include <stdint.h>

/* Precomputed (i, j) primitive-pair data for 3-center 2-electron integrals (eliminates redundant Kab/P across k). */
typedef struct {
    double p, inv_p, Px, Py, Pz, PAx, PAy, PAz, base_fac, two_a;
} gdft_3c_prim_t;

typedef struct {
    int nprim;
    int li, lj;
    double ABx, ABy, ABz;
    gdft_3c_prim_t *prims; /* points into caller-provided buffer */
} gdft_3c_pair_t;

int gdft_3c_pair_init(gdft_3c_pair_t *pair, int si, int sj, const int *atm, const int *bas, const double *env,
                      gdft_3c_prim_t *buf);

int gdft_int3c2e_pair_sph(double *out, const gdft_3c_pair_t *pair, int sk, const int *atm, const int *bas,
                          const double *env);
int gdft_int3c2e_pair_ip1_sph(double *out, const gdft_3c_pair_t *pair, int sk, const int *atm, const int *bas,
                              const double *env);
int gdft_int3c2e_pair_ip2_sph(double *out, const gdft_3c_pair_t *pair, int sk, const int *atm, const int *bas,
                              const double *env);

/* Batch-evaluate 4 lk==0, npk==1, nck==1 auxiliary s-shells at once (PCM surface charges). */
void gdft_int3c2e_pcm4(double *out0, double *out1, double *out2, double *out3, const gdft_3c_pair_t *pair,
                       const int *sk4, int ip1, const int *atm, const int *bas, const double *env);
