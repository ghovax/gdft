#include <math.h>
#include "gdft_common.h"


/* Becke partition weight of every point (3 point components, atoms (natom, 3)). */
void gdft_becke(const float *points, const int64_t *owners, int64_t npoint, const float *atoms, int64_t natom,
                const float *inv_dist, const float *adjustment, int64_t niter, float *out,
                int64_t nthreads) {
    enum { WIDTH = 64 };
#pragma omp parallel num_threads(nthreads)
    {
        float *dist = float_scr(0, natom * WIDTH);
        float *cell = float_scr(1, natom * WIDTH);
#pragma omp for schedule(dynamic, 4)
        for (int64_t bat = 0; bat < (npoint + WIDTH - 1) / WIDTH; bat++) {
            const int64_t start = bat * WIDTH, np = npoint - start < WIDTH ? npoint - start : WIDTH;
            for (int64_t a = 0; a < natom; a++) {
                float *restrict r = dist + a * WIDTH, *restrict c = cell + a * WIDTH;
                for (int64_t p = 0; p < WIDTH; p++) {
                    const int64_t q = start + (p < np ? p : 0);
                    float squared = 0.0f;
                    for (int axis = 0; axis < 3; axis++) {
                        const float d = points[3 * q + axis] - atoms[3 * a + axis];
                        squared += d * d;
                    }
                    r[p] = sqrtf(squared);
                    c[p] = 1.0f;
                }
            }
            for (int64_t a = 0; a < natom; a++)
                for (int64_t b = 0; b < a; b++) {
                    const float inv = inv_dist[a * natom + b], adjust = adjustment[a * natom + b];
                    const float *restrict ra = dist + a * WIDTH, *restrict rb = dist + b * WIDTH;
                    float *restrict ca = cell + a * WIDTH, *restrict cb = cell + b * WIDTH;
                    float mu[WIDTH] __attribute__((aligned(64)));
#pragma omp simd
                    for (int p = 0; p < WIDTH; p++) {
                        const float confocal = (ra[p] - rb[p]) * inv;
                        mu[p] = confocal + adjust * (1.0f - confocal * confocal);
                    }
                    for (int64_t it = 0; it < niter; it++)
#pragma omp simd
                        for (int p = 0; p < WIDTH; p++) mu[p] = 1.5f * mu[p] - 0.5f * mu[p] * mu[p] * mu[p];
#pragma omp simd
                    for (int p = 0; p < WIDTH; p++) {
                        ca[p] *= 0.5f * (1.0f - mu[p]);
                        cb[p] *= 0.5f * (1.0f + mu[p]);
                    }
                }
            for (int64_t p = 0; p < np; p++) {
                double tot = 0.0;  /* the partition denominator sums natom cell weights; a wider scalar is free here */
                for (int64_t a = 0; a < natom; a++) tot += cell[a * WIDTH + p];
                out[start + p] = tot > 0.0 ? (float)(cell[owners[start + p] * WIDTH + p] / tot) : 0.0f;
            }
        }
    }
}
