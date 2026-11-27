#include <math.h>
#include "gdft_common.h"


enum { WIDTH = 64 }; /* points per batch */

/* Multiply the two cell products of one atom pair over a batch and return their largest values. The call with a
 * literal niter lets the step-function iteration unroll, without which the point loop stays scalar. */
__attribute__((always_inline)) static inline void bpair(const float *restrict ra, const float *restrict rb,
                                                             float *restrict ca, float *restrict cb, float inv,
                                                             float adjust, const int64_t niter, float *ta,
                                                             float *tb) {
    float ma = 0.0f, mb = 0.0f;
#pragma omp simd reduction(max : ma, mb)
    for (int p = 0; p < WIDTH; p++) {
        const float confocal = (ra[p] - rb[p]) * inv;
        float m = confocal + adjust * (1.0f - confocal * confocal);
#pragma GCC unroll 3
        for (int64_t it = 0; it < niter; it++) m = m * (1.5f - 0.5f * m * m);
        ca[p] *= 0.5f - 0.5f * m;
        cb[p] *= 0.5f + 0.5f * m;
        ma = ca[p] > ma ? ca[p] : ma;
        mb = cb[p] > mb ? cb[p] : mb;
    }
    *ta = ma, *tb = mb;
}

/* Becke partition weight of every point (3 point components, atoms (natom, 3)). */
void gdft_becke(const float *points, const int64_t *owners, int64_t npoint, const float *atoms, int64_t natom,
                const float *inv_dist, const float *adjustment, int64_t niter, float *out,
                int64_t nthreads) {
#pragma omp parallel num_threads(nthreads)
    {
        float *dist = fscr(0, natom * WIDTH);
        float *cell = fscr(1, natom * WIDTH);
        float *top = fscr(2, natom); /* largest cell product of each atom over the batch */
#pragma omp for schedule(dynamic, 4)
        for (int64_t bat = 0; bat < (npoint + WIDTH - 1) / WIDTH; bat++) {
            const int64_t start = bat * WIDTH, np = npoint - start < WIDTH ? npoint - start : WIDTH;
            float px[WIDTH], py[WIDTH], pz[WIDTH];
            for (int64_t p = 0; p < WIDTH; p++) {
                const int64_t q = start + (p < np ? p : 0);
                px[p] = points[3 * q], py[p] = points[3 * q + 1], pz[p] = points[3 * q + 2];
            }
            for (int64_t a = 0; a < natom; a++) {
                float *restrict r = dist + a * WIDTH, *restrict c = cell + a * WIDTH;
                const float ax = atoms[3 * a], ay = atoms[3 * a + 1], az = atoms[3 * a + 2];
#pragma omp simd
                for (int p = 0; p < WIDTH; p++) {
                    const float dx = px[p] - ax, dy = py[p] - ay, dz = pz[p] - az;
                    r[p] = sqrtf(dx * dx + dy * dy + dz * dz);
                    c[p] = 1.0f;
                }
                top[a] = 1.0f;
            }
            for (int64_t a = 0; a < natom; a++)
                for (int64_t b = 0; b < a; b++) {
                    /* cell products only shrink: once both are zero on every point, the pair changes nothing */
                    if (top[a] == 0.0f && top[b] == 0.0f) continue;
                    const float inv = inv_dist[a * natom + b], adjust = adjustment[a * natom + b];
                    const float *restrict ra = dist + a * WIDTH, *restrict rb = dist + b * WIDTH;
                    float *restrict ca = cell + a * WIDTH, *restrict cb = cell + b * WIDTH;
                    if (niter == 3)
                        bpair(ra, rb, ca, cb, inv, adjust, 3, &top[a], &top[b]);
                    else
                        bpair(ra, rb, ca, cb, inv, adjust, niter, &top[a], &top[b]);
                }
            for (int64_t p = 0; p < np; p++) {
                float tot = 0.0f;
                for (int64_t a = 0; a < natom; a++) tot += cell[a * WIDTH + p];
                out[start + p] = tot > 0.0f ? cell[owners[start + p] * WIDTH + p] / tot : 0.0f;
            }
        }
    }
}
