#ifdef __linux__
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include "../../include/gdft/gdft_trc.h"
#include <sys/mman.h>
#endif
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "gdft_align.h"
#include "gdft_arena.h"
#include <pthread.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#ifdef __wasm_relaxed_simd__
#define WASM_FMA(a, b, c) wasm_f32x4_relaxed_madd(a, b, c)
#else
#define WASM_FMA(a, b, c) wasm_f32x4_add(wasm_f32x4_mul(a, b), c)
#endif
#endif

/* The arena is one weak instance shared by every translation unit, so one key owns its per-thread
 * destructor: whichever unit armed the thread, the single destructor frees its chunks exactly once. */
static struct {
    pthread_key_t key;
    pthread_once_t once;
} gdft_arena_sync = { .once = PTHREAD_ONCE_INIT };
static _Thread_local int gdft_arena_armed;

static inline void gdft_arena_done(void *p) {
    (void)p;
    gdft_arena_release();
    gdft_arena_armed = 0;
    pthread_setspecific(gdft_arena_sync.key, NULL);
}

static inline void gdft_arena_key_init(void) { pthread_key_create(&gdft_arena_sync.key, gdft_arena_done); }

void gdft_arena_arm(void) {
    pthread_once(&gdft_arena_sync.once, gdft_arena_key_init);
    if (!gdft_arena_armed) {
        pthread_setspecific(gdft_arena_sync.key, (void *)(uintptr_t)1);
        gdft_arena_armed = 1;
    }
}

/* Reductions that turn per-item rows into per-group rows, such as per-function gradient rows into per-atom rows. */

/* Accumulate rows (items, width) into output (groups, width) by the owner of each row, zeroing the output first. */
void gdft_grp_sum(float *out, int64_t grps, const int64_t *own, const float *rows, int64_t items,
    int64_t wid) {
    GDFT_SPAN_FN("runtime");
    memset(out, 0, (size_t)(grps * wid) * sizeof(float));
    for (int64_t item = 0; item < items; item++) {
        const int64_t grp = own[item];
        const float *restrict src = rows + item * wid;
        float *restrict tgt = out + grp * wid;
#pragma omp simd
        for (int64_t col = 0; col < wid; col++)
            tgt[col] += src[col];
    }
}

/* Cache-tiled, register-blocked SGEMM (4x24) and SYRK kernels */

/* MR x NR register tile; KC x NC floats of packed B (384 KiB) stay inside a 512 KiB private L2. */
enum { MR = 4,
    NR = 24,
    MC = 96,
    KC = 256,
    NC = 384,
    PREF = 8 };

#if defined(__AVX2__) && defined(__FMA__)
/* four rows of eight into eight columns of four */
static inline void trans_4x8(const float *r0, const float *r1, const float *r2, const float *r3, float *to) {
    const __m256 v0 = _mm256_loadu_ps(r0), v1 = _mm256_loadu_ps(r1), v2 = _mm256_loadu_ps(r2), v3 = _mm256_loadu_ps(r3);
    const __m256 t0 = _mm256_unpacklo_ps(v0, v1), t1 = _mm256_unpackhi_ps(v0, v1);
    const __m256 t2 = _mm256_unpacklo_ps(v2, v3), t3 = _mm256_unpackhi_ps(v2, v3);
    const __m256 u0 = _mm256_shuffle_ps(t0, t2, 0x44), u1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    const __m256 u2 = _mm256_shuffle_ps(t1, t3, 0x44), u3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    _mm256_storeu_ps(to + 0, _mm256_permute2f128_ps(u0, u1, 0x20));
    _mm256_storeu_ps(to + 8, _mm256_permute2f128_ps(u2, u3, 0x20));
    _mm256_storeu_ps(to + 16, _mm256_permute2f128_ps(u0, u1, 0x31));
    _mm256_storeu_ps(to + 24, _mm256_permute2f128_ps(u2, u3, 0x31));
}

/* eight rows of eight, transposed, into output rows spaced step apart */
static inline void trans_8x8(const float *from, int64_t ld, float *to, int64_t step) {
    __m256 v[8], t[8], u[8];
    for (int i = 0; i < 8; i++)
        v[i] = _mm256_loadu_ps(from + i * ld);
    for (int i = 0; i < 4; i++) {
        t[2 * i] = _mm256_unpacklo_ps(v[2 * i], v[2 * i + 1]);
        t[2 * i + 1] = _mm256_unpackhi_ps(v[2 * i], v[2 * i + 1]);
    }
    for (int i = 0; i < 2; i++) {
        u[4 * i] = _mm256_shuffle_ps(t[4 * i], t[4 * i + 2], 0x44);
        u[4 * i + 1] = _mm256_shuffle_ps(t[4 * i], t[4 * i + 2], 0xEE);
        u[4 * i + 2] = _mm256_shuffle_ps(t[4 * i + 1], t[4 * i + 3], 0x44);
        u[4 * i + 3] = _mm256_shuffle_ps(t[4 * i + 1], t[4 * i + 3], 0xEE);
    }
    for (int i = 0; i < 4; i++) {
        _mm256_storeu_ps(to + i * step, _mm256_permute2f128_ps(u[i], u[i + 4], 0x20));
        _mm256_storeu_ps(to + (i + 4) * step, _mm256_permute2f128_ps(u[i], u[i + 4], 0x31));
    }
}
#elif defined(__wasm_simd128__)
static inline void trans_4x4_wasm(const float *r0, const float *r1, const float *r2, const float *r3, float *to) {
    const v128_t v0 = wasm_v128_load(r0), v1 = wasm_v128_load(r1), v2 = wasm_v128_load(r2), v3 = wasm_v128_load(r3);
    const v128_t t0 = wasm_i32x4_shuffle(v0, v1, 0, 4, 1, 5);
    const v128_t t1 = wasm_i32x4_shuffle(v0, v1, 2, 6, 3, 7);
    const v128_t t2 = wasm_i32x4_shuffle(v2, v3, 0, 4, 1, 5);
    const v128_t t3 = wasm_i32x4_shuffle(v2, v3, 2, 6, 3, 7);
    wasm_v128_store(to + 0, wasm_i32x4_shuffle(t0, t2, 0, 1, 4, 5));
    wasm_v128_store(to + 4, wasm_i32x4_shuffle(t0, t2, 2, 3, 6, 7));
    wasm_v128_store(to + 8, wasm_i32x4_shuffle(t1, t3, 0, 1, 4, 5));
    wasm_v128_store(to + 12, wasm_i32x4_shuffle(t1, t3, 2, 3, 6, 7));
}

static inline void trans_4x4_wasm_stride(const float *from, int64_t ld, float *to, int64_t step) {
    const v128_t v0 = wasm_v128_load(from), v1 = wasm_v128_load(from + ld);
    const v128_t v2 = wasm_v128_load(from + 2 * ld), v3 = wasm_v128_load(from + 3 * ld);
    const v128_t t0 = wasm_i32x4_shuffle(v0, v1, 0, 4, 1, 5);
    const v128_t t1 = wasm_i32x4_shuffle(v0, v1, 2, 6, 3, 7);
    const v128_t t2 = wasm_i32x4_shuffle(v2, v3, 0, 4, 1, 5);
    const v128_t t3 = wasm_i32x4_shuffle(v2, v3, 2, 6, 3, 7);
    wasm_v128_store(to + 0 * step, wasm_i32x4_shuffle(t0, t2, 0, 1, 4, 5));
    wasm_v128_store(to + 1 * step, wasm_i32x4_shuffle(t0, t2, 2, 3, 6, 7));
    wasm_v128_store(to + 2 * step, wasm_i32x4_shuffle(t1, t3, 0, 1, 4, 5));
    wasm_v128_store(to + 3 * step, wasm_i32x4_shuffle(t1, t3, 2, 3, 6, 7));
}
#endif

static void pack_a_f32(int ta, int64_t mc, int64_t kc, const float *restrict a, int64_t lda, float *restrict dst) {
    for (int64_t i = 0; i < mc; i += MR) {
        const int64_t mr = mc - i < MR ? mc - i : MR;
        float *restrict out = dst + i * kc;
        if (mr == MR && ta) {
            for (int64_t p = 0; p < kc; p++)
                memcpy(out + p * MR, a + p * lda + i, MR * sizeof(float));
        } else if (mr == MR) {
            const float *r0 = a + i * lda, *r1 = r0 + lda, *r2 = r1 + lda, *r3 = r2 + lda;
            int64_t p = 0;
#if defined(__AVX2__) && defined(__FMA__)
            for (; p + 8 <= kc; p += 8)
                trans_4x8(r0 + p, r1 + p, r2 + p, r3 + p, out + p * MR);
#elif defined(__wasm_simd128__)
            for (; p + 4 <= kc; p += 4)
                trans_4x4_wasm(r0 + p, r1 + p, r2 + p, r3 + p, out + p * MR);
#endif
            for (; p < kc; p++)
                out[p * MR] = r0[p], out[p * MR + 1] = r1[p], out[p * MR + 2] = r2[p], out[p * MR + 3] = r3[p];
        } else {
            for (int64_t p = 0; p < kc; p++) {
                int64_t r = 0;
                for (; r < mr; r++)
                    out[p * MR + r] = ta ? a[p * lda + i + r] : a[(i + r) * lda + p];
                for (; r < MR; r++)
                    out[p * MR + r] = 0.0f;
            }
        }
    }
}

static void pack_b_f32(int tb, int64_t kc, int64_t nc, const float *restrict b, int64_t ldb, float *restrict dst) {
    for (int64_t j = 0; j < nc; j += NR) {
        const int64_t nr = nc - j < NR ? nc - j : NR;
        float *restrict out = dst + j * kc;
        int64_t p = 0;
#if defined(__AVX2__) && defined(__FMA__)
        if (nr == NR && !tb) {
            for (; p < kc; p++) {
                const float *from = b + p * ldb + j;
                _mm_prefetch((const char *)(from + PREF * ldb), _MM_HINT_T0);
                const __m256 v0 = _mm256_loadu_ps(from), v1 = _mm256_loadu_ps(from + 8), v2 = _mm256_loadu_ps(from + 16);
                _mm256_store_ps(out + p * NR, v0);
                _mm256_store_ps(out + p * NR + 8, v1);
                _mm256_store_ps(out + p * NR + 16, v2);
            }
        } else if (nr == NR) {
            for (; p + 8 <= kc; p += 8)
                for (int64_t c = 0; c < NR; c += 8)
                    trans_8x8(b + (j + c) * ldb + p, ldb, out + p * NR + c, NR);
        }
#elif defined(__wasm_simd128__)
        if (nr == NR && !tb) {
            for (; p < kc; p++) {
                const float *from = b + p * ldb + j;
                float *dstp = out + p * NR;
                wasm_v128_store(dstp + 0, wasm_v128_load(from + 0));
                wasm_v128_store(dstp + 4, wasm_v128_load(from + 4));
                wasm_v128_store(dstp + 8, wasm_v128_load(from + 8));
                wasm_v128_store(dstp + 12, wasm_v128_load(from + 12));
                wasm_v128_store(dstp + 16, wasm_v128_load(from + 16));
                wasm_v128_store(dstp + 20, wasm_v128_load(from + 20));
            }
        } else if (nr == NR) {
            for (; p + 4 <= kc; p += 4)
                for (int64_t c = 0; c < NR; c += 4)
                    trans_4x4_wasm_stride(b + (j + c) * ldb + p, ldb, out + p * NR + c, NR);
        }
#endif
        for (; p < kc; p++) {
            int64_t c = 0;
            for (; c < nr; c++)
                out[p * NR + c] = tb ? b[(j + c) * ldb + p] : b[p * ldb + j + c];
            for (; c < NR; c++)
                out[p * NR + c] = 0.0f;
        }
    }
}

/* c = alpha pa pb (store) or c += alpha pa pb over one register tile, mr x nr of it written. */
static inline void micro_4x24_f32(int64_t kc, float alpha, int store, const float *restrict pa,
    const float *restrict pb, float *restrict c, int64_t ldc, int64_t mr, int64_t nr) {
#if defined(__AVX2__) && defined(__FMA__)
#define EACH_ROW(X) X(0) X(1) X(2) X(3)
#define ZERO(r) __m256 c##r##0 = _mm256_setzero_ps(), c##r##1 = c##r##0, c##r##2 = c##r##0;
#define ROW_FMA(r)                             \
    a = _mm256_broadcast_ss(ap + r);           \
    c##r##0 = _mm256_fmadd_ps(a, b0, c##r##0); \
    c##r##1 = _mm256_fmadd_ps(a, b1, c##r##1); \
    c##r##2 = _mm256_fmadd_ps(a, b2, c##r##2);
#define STEP(q)                                                                                  \
    {                                                                                            \
        const __m256 b0 = _mm256_load_ps(bp + (q) * NR), b1 = _mm256_load_ps(bp + (q) * NR + 8), \
                     b2 = _mm256_load_ps(bp + (q) * NR + 16);                                    \
        const float *ap = pa + (p + (q)) * MR;                                                   \
        __m256 a;                                                                                \
        EACH_ROW(ROW_FMA)                                                                        \
    }
    EACH_ROW(ZERO)
    int64_t p = 0;
    for (; p + 4 <= kc; p += 4) {
        const float *bp = pb + p * NR;
        _mm_prefetch((const char *)(bp + PREF * NR), _MM_HINT_T0);
        _mm_prefetch((const char *)(bp + PREF * NR + 2 * NR), _MM_HINT_T0);
        _mm_prefetch((const char *)(pa + (p + 4 * PREF) * MR), _MM_HINT_T0);
        STEP(0)
        STEP(1)
        STEP(2)
        STEP(3)
    }
    for (; p < kc; p++) {
        const float *bp = pb + p * NR;
        STEP(0)
    }
    if (alpha != 1.0f) {
        const __m256 va = _mm256_set1_ps(alpha);
#define SCL(r) c##r##0 = _mm256_mul_ps(c##r##0, va), c##r##1 = _mm256_mul_ps(c##r##1, va), c##r##2 = _mm256_mul_ps(c##r##2, va);
        EACH_ROW(SCL)
    }
    float tile[MR][NR] __attribute__((aligned(32)));
    if (mr == MR && nr == NR) {
#define PUT(r)                                                               \
    if (!store) {                                                            \
        c##r##0 = _mm256_add_ps(c##r##0, _mm256_loadu_ps(c + r * ldc));      \
        c##r##1 = _mm256_add_ps(c##r##1, _mm256_loadu_ps(c + r * ldc + 8));  \
        c##r##2 = _mm256_add_ps(c##r##2, _mm256_loadu_ps(c + r * ldc + 16)); \
    }                                                                        \
    _mm256_storeu_ps(c + r * ldc, c##r##0);                                  \
    _mm256_storeu_ps(c + r * ldc + 8, c##r##1);                              \
    _mm256_storeu_ps(c + r * ldc + 16, c##r##2);
        EACH_ROW(PUT)
        return;
    }
#define SPILL(r) _mm256_store_ps(tile[r], c##r##0), _mm256_store_ps(tile[r] + 8, c##r##1), _mm256_store_ps(tile[r] + 16, c##r##2);
    EACH_ROW(SPILL)
#undef EACH_ROW
#undef ZERO
#undef ROW_FMA
#undef STEP
#undef SCL
#undef PUT
#undef SPILL
#elif defined(__wasm_simd128__)
/* same 4x24 tile one step down: each eight-wide AVX operation becomes two four-wide WASM ones */
#define EACH_ROW(X) X(0) X(1) X(2) X(3)
#define ZERO(r) v128_t c##r##0 = wasm_f32x4_splat(0.0f), c##r##1 = c##r##0, c##r##2 = c##r##0, \
                       c##r##3 = c##r##0, c##r##4 = c##r##0, c##r##5 = c##r##0;
#define ROW_FMA(r)                      \
    a = wasm_f32x4_splat(ap[r]);        \
    c##r##0 = WASM_FMA(a, b0, c##r##0); \
    c##r##1 = WASM_FMA(a, b1, c##r##1); \
    c##r##2 = WASM_FMA(a, b2, c##r##2); \
    c##r##3 = WASM_FMA(a, b3, c##r##3); \
    c##r##4 = WASM_FMA(a, b4, c##r##4); \
    c##r##5 = WASM_FMA(a, b5, c##r##5);
#define STEP(q)                                                                                        \
    {                                                                                                  \
        const v128_t b0 = wasm_v128_load(bp + (q) * NR), b1 = wasm_v128_load(bp + (q) * NR + 4),       \
                     b2 = wasm_v128_load(bp + (q) * NR + 8), b3 = wasm_v128_load(bp + (q) * NR + 12),  \
                     b4 = wasm_v128_load(bp + (q) * NR + 16), b5 = wasm_v128_load(bp + (q) * NR + 20); \
        const float *ap = pa + (p + (q)) * MR;                                                         \
        v128_t a;                                                                                      \
        EACH_ROW(ROW_FMA)                                                                              \
    }
    EACH_ROW(ZERO)
    int64_t p = 0;
    for (; p + 4 <= kc; p += 4) {
        const float *bp = pb + p * NR;
        STEP(0)
        STEP(1)
        STEP(2)
        STEP(3)
    }
    for (; p < kc; p++) {
        const float *bp = pb + p * NR;
        STEP(0)
    }
    if (alpha != 1.0f) {
        const v128_t va = wasm_f32x4_splat(alpha);
#define SCL(r)                                                                    \
    c##r##0 = wasm_f32x4_mul(c##r##0, va), c##r##1 = wasm_f32x4_mul(c##r##1, va), \
    c##r##2 = wasm_f32x4_mul(c##r##2, va), c##r##3 = wasm_f32x4_mul(c##r##3, va), \
    c##r##4 = wasm_f32x4_mul(c##r##4, va), c##r##5 = wasm_f32x4_mul(c##r##5, va);
        EACH_ROW(SCL)
    }
    float tile[MR][NR] __attribute__((aligned(16)));
    if (mr == MR && nr == NR) {
#define PUT(r)                                                               \
    if (!store) {                                                            \
        c##r##0 = wasm_f32x4_add(c##r##0, wasm_v128_load(c + r * ldc));      \
        c##r##1 = wasm_f32x4_add(c##r##1, wasm_v128_load(c + r * ldc + 4));  \
        c##r##2 = wasm_f32x4_add(c##r##2, wasm_v128_load(c + r * ldc + 8));  \
        c##r##3 = wasm_f32x4_add(c##r##3, wasm_v128_load(c + r * ldc + 12)); \
        c##r##4 = wasm_f32x4_add(c##r##4, wasm_v128_load(c + r * ldc + 16)); \
        c##r##5 = wasm_f32x4_add(c##r##5, wasm_v128_load(c + r * ldc + 20)); \
    }                                                                        \
    wasm_v128_store(c + r * ldc, c##r##0);                                   \
    wasm_v128_store(c + r * ldc + 4, c##r##1);                               \
    wasm_v128_store(c + r * ldc + 8, c##r##2);                               \
    wasm_v128_store(c + r * ldc + 12, c##r##3);                              \
    wasm_v128_store(c + r * ldc + 16, c##r##4);                              \
    wasm_v128_store(c + r * ldc + 20, c##r##5);
        EACH_ROW(PUT)
        return;
    }
#undef PUT
#define SPILL(r)                            \
    wasm_v128_store(tile[r], c##r##0);      \
    wasm_v128_store(tile[r] + 4, c##r##1);  \
    wasm_v128_store(tile[r] + 8, c##r##2);  \
    wasm_v128_store(tile[r] + 12, c##r##3); \
    wasm_v128_store(tile[r] + 16, c##r##4); \
    wasm_v128_store(tile[r] + 20, c##r##5);
    EACH_ROW(SPILL)
#undef EACH_ROW
#undef ZERO
#undef ROW_FMA
#undef STEP
#undef SCL
#undef SPILL
#else
    float tile[MR][NR] __attribute__((aligned(64)));
    memset(tile, 0, sizeof(tile));
    for (int64_t p = 0; p < kc; p++) {
        const float *restrict bp = pb + p * NR;
        const float *restrict ap = pa + p * MR;
        for (int r = 0; r < MR; r++) {
            const float av = ap[r];
#pragma omp simd
            for (int j = 0; j < NR; j++)
                tile[r][j] += av * bp[j];
        }
    }
    if (alpha != 1.0f)
        for (int r = 0; r < MR; r++)
            for (int j = 0; j < NR; j++)
                tile[r][j] *= alpha;
#endif
    for (int64_t r = 0; r < mr; r++) {
        float *restrict row = c + r * ldc;
        if (store)
            for (int64_t j = 0; j < nr; j++)
                row[j] = tile[r][j];
        else
            for (int64_t j = 0; j < nr; j++)
                row[j] += tile[r][j];
    }
}

static void sgemm_slice(int ta, int tb, int64_t m, int64_t n, int64_t k, float alpha, const float *restrict a,
    int64_t lda, const float *restrict b, int64_t ldb, float beta, float *restrict c, int64_t ldc) {
    const int empty = k <= 0 || alpha == 0.0f;
    /* with beta zero the first K block writes c, so it is never cleared or read */
    if (beta == 0.0f && empty) {
        for (int64_t i = 0; i < m; i++)
            memset(c + i * ldc, 0, (size_t)n * sizeof(float));
    } else if (beta != 0.0f && beta != 1.0f) {
        for (int64_t i = 0; i < m; i++)
            for (int64_t j = 0; j < n; j++)
                c[i * ldc + j] *= beta;
    }
    if (empty)
        return;
    const gdft_mark mark = gdft_arena_mark();
    float *pa = gdft_take((size_t)((MC + MR) * KC) * sizeof(float));
    float *pb = gdft_take((size_t)(KC * (NC + NR)) * sizeof(float));
    for (int64_t j0 = 0; j0 < n; j0 += NC) {
        const int64_t nc = n - j0 < NC ? n - j0 : NC;
        for (int64_t p0 = 0; p0 < k; p0 += KC) {
            const int64_t kc = k - p0 < KC ? k - p0 : KC;
            const int store = beta == 0.0f && p0 == 0;
            pack_b_f32(tb, kc, nc, tb ? b + j0 * ldb + p0 : b + p0 * ldb + j0, ldb, pb);
            for (int64_t i0 = 0; i0 < m; i0 += MC) {
                const int64_t mc = m - i0 < MC ? m - i0 : MC;
                pack_a_f32(ta, mc, kc, ta ? a + p0 * lda + i0 : a + i0 * lda + p0, lda, pa);
                for (int64_t j = 0; j < nc; j += NR) {
                    const int64_t nr = nc - j < NR ? nc - j : NR;
                    for (int64_t i = 0; i < mc; i += MR) {
                        const int64_t mr = mc - i < MR ? mc - i : MR;
                        micro_4x24_f32(kc, alpha, store, pa + i * kc, pb + j * kc, c + (i0 + i) * ldc + (j0 + j), ldc,
                            mr, nr);
                    }
                }
            }
        }
    }
    gdft_arena_free(mark);
}

/* a team pays off only above this many multiply-adds per thread */
enum { THREAD_FLOPS = 1 << 19 };

void gdft_sgemm(int ta, int tb, int64_t m, int64_t n, int64_t k, float alpha,
    const float *a, int64_t lda, const float *b, int64_t ldb, float beta, float *c, int64_t ldc) {
    if (m <= 0 || n <= 0)
        return;
    GDFT_COUNTER("flops", 2.0 * (double)m * (double)n * (double)(k > 0 ? k : 0));
    int team = 1;
#ifdef _OPENMP
    if (!omp_in_parallel()) {
        const double share = (double)m * (double)n * (double)(k > 0 ? k : 0) / THREAD_FLOPS;
        const int most = omp_get_max_threads();
        team = share < most ? (int)share : most;
    }
#endif
    if (team < 2) {
        sgemm_slice(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        return;
    }
    /* each thread owns whole register tiles of the longer output side */
    const int rows = m >= n;
    const int64_t len = rows ? m : n, tile = rows ? MR : NR, tiles = (len + tile - 1) / tile;
#pragma omp parallel num_threads(team)
    {
        GDFT_SPAN_WORK("runtime");
#ifdef _OPENMP
        const int64_t id = omp_get_thread_num(), cnt = omp_get_num_threads();
#else
        const int64_t id = 0, cnt = 1;
#endif
        const int64_t lo = tiles * id / cnt * tile;
        int64_t hi = tiles * (id + 1) / cnt * tile;
        if (hi > len)
            hi = len;
        if (hi > lo) {
            if (rows)
                sgemm_slice(ta, tb, hi - lo, n, k, alpha, ta ? a + lo : a + lo * lda, lda, b, ldb, beta,
                    c + lo * ldc, ldc);
            else
                sgemm_slice(ta, tb, m, hi - lo, k, alpha, a, lda, tb ? b + lo * ldb : b + lo, ldb, beta, c + lo, ldc);
        }
    }
}

void gdft_ssyrk(int upper, int trans, int64_t n, int64_t k, float alpha, const float *a, int64_t lda, float beta, float *c,
    int64_t ldc) {
    if (n <= 0)
        return;
    enum { BLK = 64 };
#pragma omp parallel if (!omp_in_parallel() && (double)n * (double)n * (double)k > 2.0 * THREAD_FLOPS)
    {
        GDFT_SPAN_WORK("runtime");
#pragma omp for schedule(guided) nowait
        for (int64_t i0 = 0; i0 < n; i0 += BLK) {
            float tmp[BLK * BLK];
            const int64_t bi = n - i0 < BLK ? n - i0 : BLK;
            const float *ai = trans ? (a + i0) : (a + i0 * lda);
            /* Diagonal block: compute into tmp and merge only the requested triangle. */
            gdft_sgemm(trans, !trans, bi, bi, k, alpha, ai, lda, ai, lda, 0.0f, tmp, bi);
            for (int64_t i = 0; i < bi; i++) {
                const int64_t j_lo = upper ? i : 0;
                const int64_t j_hi = upper ? bi : (i + 1);
                float *ci = c + (i0 + i) * ldc + i0;
                const float *ti = tmp + i * bi;
                if (beta == 0.0f) {
                    for (int64_t j = j_lo; j < j_hi; j++)
                        ci[j] = ti[j];
                } else if (beta == 1.0f) {
                    for (int64_t j = j_lo; j < j_hi; j++)
                        ci[j] += ti[j];
                } else {
                    for (int64_t j = j_lo; j < j_hi; j++)
                        ci[j] = beta * ci[j] + ti[j];
                }
            }
            /* Off-diagonal blocks in the requested triangle. */
            if (upper) {
                for (int64_t j0 = i0 + BLK; j0 < n; j0 += BLK) {
                    const int64_t bj = n - j0 < BLK ? n - j0 : BLK;
                    const float *aj = trans ? (a + j0) : (a + j0 * lda);
                    gdft_sgemm(trans, !trans, bi, bj, k, alpha, ai, lda, aj, lda, beta, c + i0 * ldc + j0, ldc);
                }
            } else {
                for (int64_t j0 = 0; j0 < i0; j0 += BLK) {
                    const int64_t bj = n - j0 < BLK ? n - j0 : BLK;
                    const float *aj = trans ? (a + j0) : (a + j0 * lda);
                    gdft_sgemm(trans, !trans, bi, bj, k, alpha, ai, lda, aj, lda, beta, c + i0 * ldc + j0, ldc);
                }
            }
        }
    }
}

/* Freed big buffers are kept per calling thread, as gdft_scr keeps scratch, so repeated jobs and optimization steps
 * reuse mapped pages instead of faulting them in again. */
enum { NSLOT = 8 };

typedef struct {
    void *mem;
    size_t size;
    int busy;
} slot_t;

static _Thread_local slot_t slots[NSLOT];

void *gdft_big_alloc(size_t bytes) {
    GDFT_MEM(GDFT_MEM_BIG, bytes);
    const size_t page = (size_t)1 << 21, align = bytes >= page ? page : 64;
    const size_t size = ((bytes ? bytes : 1) + align - 1) & ~(align - 1);
    slot_t *best = NULL, *spare = NULL;
    for (int s = 0; s < NSLOT; s++) {
        slot_t *slot = &slots[s];
        if (slot->busy)
            continue;
        if (slot->mem && slot->size >= size && slot->size / 2 <= size && (!best || slot->size < best->size))
            best = slot;
        if (!spare || (spare->mem && !slot->mem))
            spare = slot;
    }
    if (best) {
        best->busy = 1;
        return best->mem;
    }
    void *mem = NULL;
    if (posix_memalign(&mem, align, size)) {
        for (int s = 0; s < NSLOT; s++) {
            if (!slots[s].busy && slots[s].mem) {
                free(slots[s].mem);
                slots[s] = (slot_t) { 0 };
            }
        }
        spare = &slots[0];
        for (int s = 0; s < NSLOT; s++)
            if (!slots[s].busy) {
                spare = &slots[s];
                break;
            }
        if (spare->busy)
            spare = NULL;
        if (posix_memalign(&mem, align, size))
            return NULL;
    }
#ifdef __linux__
    if (size >= page)
        madvise(mem, size, MADV_HUGEPAGE);
#endif
    if (spare) {
        free(spare->mem);
        *spare = (slot_t) { mem, size, 1 };
    }
    return mem;
}

void gdft_big_free(void *mem) {
    if (!mem)
        return;
    for (int s = 0; s < NSLOT; s++)
        if (slots[s].mem == mem) {
            slots[s].busy = 0;
            return;
        }
    free(mem);
}
