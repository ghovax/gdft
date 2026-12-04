#include "../../include/gdft/gdft_trc.h"
#include "gdft_hint.h"
#include "gdft_common.h"
#include <math.h>

enum { WIDTH = 64 }; /* points per batch */

/* Multiply the two cell products of one atom pair over a batch and return their largest values. The call with a
 * literal niter lets the step-function iteration unroll, without which the point loop stays scalar. */
__attribute__((always_inline)) static inline void bpair(const float *restrict ra, const float *restrict rb,
    float *restrict ca, float *restrict cb, float inv,
    float adjust, const int64_t niter, float *ta,
    float *tb) {
    float ma = 0.0f, mb = 0.0f;
GDFT_SIMD_GCC(omp simd reduction(max : ma, mb))
    for (int p = 0; p < WIDTH; p++) {
        const float confocal = (ra[p] - rb[p]) * inv;
        float m = confocal + adjust * (1.0f - confocal * confocal);
#pragma GCC unroll 3
        for (int64_t it = 0; it < niter; it++)
            m = m * (1.5f - 0.5f * m * m);
        ca[p] *= 0.5f - 0.5f * m;
        cb[p] *= 0.5f + 0.5f * m;
        ma = ca[p] > ma ? ca[p] : ma;
        mb = cb[p] > mb ? cb[p] : mb;
    }
    *ta = ma, *tb = mb;
}

/* Becke partition weight of every point (3 point components, atoms (natom, 3)). */
void gdft_becke(const float *pts, const int64_t *own, int64_t npt, const float *atoms, int64_t natom,
    const float *inv_dist, const float *adj, int64_t niter, float *out,
    int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("npt", npt);
    GDFT_SPAN_N("natom", natom);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
        float *dist = fscr(0, natom * WIDTH);
        float *cell = fscr(1, natom * WIDTH);
        float *top = fscr(2, natom); /* largest cell product of each atom over the batch */
#pragma omp for schedule(dynamic, 4)
        for (int64_t bat = 0; bat < (npt + WIDTH - 1) / WIDTH; bat++) {
            const int64_t start = bat * WIDTH, np = npt - start < WIDTH ? npt - start : WIDTH;
            float px[WIDTH], py[WIDTH], pz[WIDTH];
            const int64_t own0 = own[start];
            int same_own = 1;
            for (int64_t p = 1; p < np; p++)
                if (own[start + p] != own0) {
                    same_own = 0;
                    break;
                }
            for (int64_t p = 0; p < WIDTH; p++) {
                const int64_t q = start + (p < np ? p : 0);
                px[p] = pts[3 * q], py[p] = pts[3 * q + 1], pz[p] = pts[3 * q + 2];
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
            /* Pair the nearest atom against all others first so distant atoms collapse immediately. */
            int64_t seed = 0;
            float best_r = dist[0];
            for (int64_t a = 1; a < natom; a++)
                if (dist[a * WIDTH] < best_r) {
                    best_r = dist[a * WIDTH];
                    seed = a;
                }
            for (int64_t b = 0; b < natom; b++) {
                if (b == seed)
                    continue;
                const float inv = inv_dist[seed * natom + b], adjust = adj[seed * natom + b];
                const float *restrict ra = dist + seed * WIDTH, *restrict rb = dist + b * WIDTH;
                float *restrict ca = cell + seed * WIDTH, *restrict cb = cell + b * WIDTH;
                if (niter == 3)
                    bpair(ra, rb, ca, cb, inv, adjust, 3, &top[seed], &top[b]);
                else
                    bpair(ra, rb, ca, cb, inv, adjust, niter, &top[seed], &top[b]);
            }
            for (int64_t a = 0; a < natom; a++) {
                if (a == seed)
                    continue;
                for (int64_t b = 0; b < a; b++) {
                    if (b == seed)
                        continue;
                    /* non-owner cells below 1e-10 cannot affect float32 tot = O(1) */
                    const float cut = (same_own && a != own0 && b != own0) ? 1e-10f : 0.0f;
                    if (top[a] <= cut && top[b] <= cut)
                        continue;
                    const float inv = inv_dist[a * natom + b], adjust = adj[a * natom + b];
                    const float *restrict ra = dist + a * WIDTH, *restrict rb = dist + b * WIDTH;
                    float *restrict ca = cell + a * WIDTH, *restrict cb = cell + b * WIDTH;
                    if (niter == 3)
                        bpair(ra, rb, ca, cb, inv, adjust, 3, &top[a], &top[b]);
                    else
                        bpair(ra, rb, ca, cb, inv, adjust, niter, &top[a], &top[b]);
                }
            }
            for (int64_t p = 0; p < np; p++) {
                float tot = 0.0f;
                for (int64_t a = 0; a < natom; a++)
                    tot += cell[a * WIDTH + p];
                out[start + p] = tot > 0.0f ? cell[own[start + p] * WIDTH + p] / tot : 0.0f;
            }
        }
    }
}
