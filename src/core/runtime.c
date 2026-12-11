#ifdef __linux__
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include "../../include/gdft/gdft_trc.h"
#include <fcntl.h>
#include <sched.h>
#include <unistd.h>
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif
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
#include "gdft_drv.h"
#include "gdft_gpu.h"
#include <pthread.h>
#ifdef __APPLE__
#include <dlfcn.h>
#endif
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

static void gdft_big_release(void);

void *gdft_arena_alloc_big(size_t size) {
#if defined(__unix__) || defined(__APPLE__)
    void *p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? NULL : p;
#else
    return gdft_aligned_alloc(64, size);
#endif
}

void gdft_arena_free_big(void *ptr, size_t size) {
    if (!ptr)
        return;
#if defined(__unix__) || defined(__APPLE__)
    munmap(ptr, size);
#else
    (void)size;
    gdft_aligned_free(ptr);
#endif
}

void gdft_arena_trim(gdft_mark mark) {
    gdft_arena_state *arena = &gdft_arena;
    const int first = mark.used == 0 ? mark.chunk : mark.chunk + 1;
    uint64_t m = first < GDFT_NCHUNK ? (arena->big_mask & (~(uint64_t)0 << first)) : 0;
    while (m) {
#if defined(__GNUC__) || defined(__clang__)
        const int i = __builtin_ctzll(m);
        m &= m - 1;
#else
        int i = 0;
        while (!(m & ((uint64_t)1 << i)))
            i++;
        m &= ~((uint64_t)1 << i);
#endif
        gdft_arena_free_big(arena->chunks[i], arena->sizes[i]);
        arena->chunks[i] = NULL;
        arena->sizes[i] = 0;
        arena->big_mask &= ~((uint64_t)1 << i);
    }
}

static inline void gdft_arena_done(void *p) {
    (void)p;
    gdft_arena_release();
    gdft_big_release();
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
void gdft_grp_sum(double *out, int64_t grps, const int64_t *own, const double *rows, int64_t items,
    int64_t wid) {
    GDFT_SPAN_FN("runtime");
    memset(out, 0, (size_t)(grps * wid) * sizeof(double));
    for (int64_t item = 0; item < items; item++) {
        const int64_t grp = own[item];
        const double *restrict src = rows + item * wid;
        double *restrict tgt = out + grp * wid;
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
#pragma omp parallel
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

/* Small/medium big-alloc buffers are cached per thread up to _BIG_CACHE_MAX / _BIG_IDLE_BUDGET so repeated
 * medium allocations stay zero-malloc, while large phase slabs are returned immediately to the OS. */
enum { NSLOT = 8 };
static const size_t _BIG_CACHE_MAX = (size_t)16 << 20;
static const size_t _BIG_IDLE_BUDGET = (size_t)32 << 20;

typedef struct {
    void *mem;
    size_t size;
    int busy;
} slot_t;

static _Thread_local slot_t slots[NSLOT];

enum {
    _BIG_PAGE = 1 << 21,
    _BIG_ALIGN = 64
};

typedef struct {
    void *base;
    size_t len;
    int is_mmap;
} big_hdr_t;

static void *big_raw_alloc(size_t align, size_t size, int allow_mmap) {
    const size_t hdr_sz = (size_t)_BIG_ALIGN;
    if (size > SIZE_MAX - align - hdr_sz)
        return NULL;
#if defined(__unix__) || defined(__APPLE__)
    if (allow_mmap || align >= (size_t)_BIG_PAGE) {
        const size_t map_len = size + align + hdr_sz;
        void *base = mmap(NULL, map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED) {
            gdft_big_release();
            base = mmap(NULL, map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        }
        if (base != MAP_FAILED) {
            const uintptr_t addr = ((uintptr_t)base + hdr_sz + align - 1) & ~(uintptr_t)(align - 1);
            void *ptr = (void *)addr;
            big_hdr_t *hdr = (big_hdr_t *)((char *)ptr - hdr_sz);
            *hdr = (big_hdr_t) { base, map_len, 1 };
#ifdef __linux__
            if (size >= (size_t)_BIG_PAGE)
                madvise(ptr, size, MADV_HUGEPAGE);
#endif
            return ptr;
        }
    }
#else
    (void)allow_mmap;
#endif
    const size_t heap_align = align;
    const size_t total = size + heap_align + hdr_sz;
    void *base = gdft_aligned_alloc(hdr_sz, total);
    if (!base) {
        gdft_big_release();
        base = gdft_aligned_alloc(hdr_sz, total);
        if (!base)
            return NULL;
    }
    const uintptr_t addr = ((uintptr_t)base + hdr_sz + heap_align - 1) & ~(uintptr_t)(heap_align - 1);
    void *ptr = (void *)addr;
    big_hdr_t *hdr = (big_hdr_t *)((char *)ptr - hdr_sz);
    *hdr = (big_hdr_t) { base, total, 0 };
#ifdef __linux__
    if (size >= (size_t)_BIG_PAGE)
        madvise(ptr, size, MADV_HUGEPAGE);
#endif
    return ptr;
}


static void big_raw_free(void *ptr) {
    if (!ptr)
        return;
    const big_hdr_t hdr = *(const big_hdr_t *)((const char *)ptr - _BIG_ALIGN);
#if defined(__unix__) || defined(__APPLE__)
    if (hdr.is_mmap) {
        munmap(hdr.base, hdr.len);
        return;
    }
#endif
    gdft_aligned_free(hdr.base);
}

static void gdft_big_release(void) {
    for (int s = 0; s < NSLOT; s++) {
        if (!slots[s].busy && slots[s].mem) {
            big_raw_free(slots[s].mem);
            slots[s] = (slot_t) { 0 };
        }
    }
}

#ifndef _WIN32
static _Thread_local int _big_slot_armed;
static pthread_key_t _big_slot_key;
static pthread_once_t _big_slot_once = PTHREAD_ONCE_INIT;

static void _big_slot_done(void *p) {
    (void)p;
    gdft_big_release();
    _big_slot_armed = 0;
    pthread_setspecific(_big_slot_key, NULL);
}

static void _big_slot_key_init(void) {
    pthread_key_create(&_big_slot_key, _big_slot_done);
}

static void _big_slot_arm(void) {
    if (!_big_slot_armed) {
        pthread_once(&_big_slot_once, _big_slot_key_init);
        pthread_setspecific(_big_slot_key, (void *)(uintptr_t)1);
        _big_slot_armed = 1;
    }
}
#else
static void _big_slot_arm(void) { }
#endif

void *gdft_big_alloc(size_t bytes) {
    GDFT_MEM(GDFT_MEM_BIG, bytes);
    const size_t page = (size_t)_BIG_PAGE, align = bytes >= page ? page : (size_t)_BIG_ALIGN;
    if (bytes > SIZE_MAX - align - (size_t)_BIG_ALIGN)
        return NULL;
    const size_t size = ((bytes ? bytes : 1) + align - 1) & ~(align - 1);
    if (size > _BIG_CACHE_MAX)
        return big_raw_alloc(align, size, 1);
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
    void *mem = big_raw_alloc(align, size, 0);
    if (!mem)
        return NULL;
    if (spare && spare->busy) {
        spare = NULL;
        for (int s = 0; s < NSLOT; s++)
            if (!slots[s].busy) {
                spare = &slots[s];
                break;
            }
    }
    if (spare) {
        big_raw_free(spare->mem);
        *spare = (slot_t) { mem, size, 1 };
        gdft_arena_arm();
        _big_slot_arm();
    }
    return mem;
}

void gdft_big_free(void *mem) {
    if (!mem)
        return;
    for (int s = 0; s < NSLOT; s++)
        if (slots[s].mem == mem) {
            slots[s].busy = 0;
            size_t idle = 0;
            for (int k = 0; k < NSLOT; k++)
                if (!slots[k].busy && slots[k].mem)
                    idle += slots[k].size;
            if (idle > _BIG_IDLE_BUDGET) {
                big_raw_free(slots[s].mem);
                slots[s] = (slot_t) { 0 };
            }
            return;
        }
    big_raw_free(mem);
}

static pthread_mutex_t _gdft_pin_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t _gdft_blas_mtx = PTHREAD_MUTEX_INITIALIZER;
static int _gdft_pinned_nt = 0;
static int _gdft_blas_refcnt = 0;
static int _gdft_blas_saved_thr = 0;
static pthread_once_t _gdft_atfork_once = PTHREAD_ONCE_INIT;

extern void gdft_gpu_after_fork(void);
#if !defined(_WIN32)
extern void gdft_gpu_atfork_prepare(void);
extern void gdft_gpu_atfork_parent(void);
extern void gdft_gpu_atfork_child(void);
#endif

void gdft_runtime_after_fork(void) {
    _gdft_pinned_nt = 0;
    _gdft_blas_refcnt = 0;
    _gdft_blas_saved_thr = 0;
    gdft_gpu_after_fork();
}

#if !defined(_WIN32)
static void _gdft_atfork_prepare(void) {
    pthread_mutex_lock(&_gdft_pin_mtx);
    pthread_mutex_lock(&_gdft_blas_mtx);
    gdft_gpu_atfork_prepare();
}

static void _gdft_atfork_parent(void) {
    gdft_gpu_atfork_parent();
    pthread_mutex_unlock(&_gdft_blas_mtx);
    pthread_mutex_unlock(&_gdft_pin_mtx);
}

static void _gdft_atfork_child(void) {
    gdft_gpu_atfork_child();
    pthread_mutex_unlock(&_gdft_blas_mtx);
    pthread_mutex_unlock(&_gdft_pin_mtx);
    gdft_runtime_after_fork();
}

static void _gdft_atfork_register(void) {
    pthread_atfork(_gdft_atfork_prepare, _gdft_atfork_parent, _gdft_atfork_child);
}
#else
static void _gdft_atfork_register(void) {}
#endif

static void _gdft_ensure_atfork(void) {
    pthread_once(&_gdft_atfork_once, _gdft_atfork_register);
}

void gdft_blas_clamp_enter(const gdft_blas *bl) {
    if (!bl || !bl->set_threads)
        return;
    _gdft_ensure_atfork();
    pthread_mutex_lock(&_gdft_blas_mtx);
    if (_gdft_blas_refcnt == 0) {
        _gdft_blas_saved_thr = bl->get_threads ? bl->get_threads() : 0;
        bl->set_threads(1);
    }
    _gdft_blas_refcnt++;
    pthread_mutex_unlock(&_gdft_blas_mtx);
}

void gdft_blas_clamp_leave(const gdft_blas *bl) {
    if (!bl || !bl->set_threads)
        return;
    pthread_mutex_lock(&_gdft_blas_mtx);
    if (_gdft_blas_refcnt > 0) {
        _gdft_blas_refcnt--;
        if (_gdft_blas_refcnt == 0 && _gdft_blas_saved_thr > 0) {
            bl->set_threads(_gdft_blas_saved_thr);
            _gdft_blas_saved_thr = 0;
        }
    }
    pthread_mutex_unlock(&_gdft_blas_mtx);
}

#if defined(__linux__) && defined(_OPENMP)

typedef struct {
    int id;
    int pkg;
    int core;
    int smt;
} cpu_topo_t;

static int read_sysfs_int(int cpu, const char *leaf, int fallback) {
    char path[128];
    const char *pfx = "/sys/devices/system/cpu/cpu";
    size_t pos = 0;
    while (pfx[pos])
        path[pos] = pfx[pos], pos++;
    char num[16];
    int n = 0, v = cpu;
    do {
        num[n++] = (char)('0' + (v % 10));
        v /= 10;
    } while (v > 0 && n < 15);
    while (n > 0)
        path[pos++] = num[--n];
    const char *mid = "/topology/";
    for (size_t i = 0; mid[i]; i++)
        path[pos++] = mid[i];
    for (size_t i = 0; leaf[i] && pos < sizeof(path) - 1; i++)
        path[pos++] = leaf[i];
    path[pos] = '\0';
    const int fd = open(path, O_RDONLY);
    if (fd < 0)
        return fallback;
    char buf[32];
    const ssize_t got = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (got <= 0)
        return fallback;
    buf[got] = '\0';
    char *end = NULL;
    const long val = strtol(buf, &end, 10);
    return (end && end != buf) ? (int)val : fallback;
}

static int cpu_topo_less(cpu_topo_t a, cpu_topo_t b) {
    if (a.smt != b.smt)
        return a.smt < b.smt;
    if (a.pkg != b.pkg)
        return a.pkg < b.pkg;
    if (a.core != b.core)
        return a.core < b.core;
    return a.id < b.id;
}

/* Cpuset-aware OpenMP thread pinning on Linux HPC nodes: respects Slurm cgroup/cpuset masks,
 * fills distinct physical cores (socket 0 first) before SMT siblings, and never overrides
 * explicit OMP_PROC_BIND. */
void gdft_pin_threads(int nthreads) {
    if (nthreads <= 1)
        return;
    if (getenv("OMP_PROC_BIND") != NULL)
        return;
    _gdft_ensure_atfork();
    pthread_mutex_lock(&_gdft_pin_mtx);
    if (_gdft_pinned_nt == nthreads) {
        pthread_mutex_unlock(&_gdft_pin_mtx);
        return;
    }
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        pthread_mutex_unlock(&_gdft_pin_mtx);
        return;
    }
    cpu_topo_t cpus[CPU_SETSIZE];
    int ncpu = 0;
    for (int c = 0; c < CPU_SETSIZE; c++) {
        if (!CPU_ISSET(c, &allowed))
            continue;
        const int pkg = read_sysfs_int(c, "physical_package_id", 0);
        const int core = read_sysfs_int(c, "core_id", c);
        int smt = 0;
        for (int j = 0; j < ncpu; j++) {
            if (cpus[j].pkg == pkg && cpus[j].core == core) {
                smt = 1;
                break;
            }
        }
        cpus[ncpu++] = (cpu_topo_t) { c, pkg, core, smt };
    }
    if (ncpu <= 0) {
        pthread_mutex_unlock(&_gdft_pin_mtx);
        return;
    }
    for (int i = 1; i < ncpu; i++) {
        const cpu_topo_t key = cpus[i];
        int j = i - 1;
        while (j >= 0 && cpu_topo_less(key, cpus[j])) {
            cpus[j + 1] = cpus[j];
            j--;
        }
        cpus[j + 1] = key;
    }
    /* Pin worker threads tid=1..nthreads-1 to distinct physical cores; keep master thread tid=0
     * with the full allowed cpuset so lazily-spawned BLAS worker pools (e.g. OpenBLAS) inherit
     * all allowed cores instead of being trapped on CPU 0. */
    #pragma omp parallel num_threads(nthreads)
    {
        const int tid = omp_get_thread_num();
        if (tid > 0) {
            cpu_set_t mask;
            CPU_ZERO(&mask);
            CPU_SET(cpus[tid % ncpu].id, &mask);
            (void)sched_setaffinity(0, sizeof(mask), &mask);
        }
    }
    _gdft_pinned_nt = nthreads;
    pthread_mutex_unlock(&_gdft_pin_mtx);
}
#else
void gdft_pin_threads(int nthreads) { (void)nthreads; }
#endif

#ifdef __APPLE__
/* Keep Apple Accelerate single-threaded unless the user explicitly requested multi-threaded vecLib.
 * Resolves macOS 15+ BLASSetThreading/BLASGetThreading dynamically so libgdft needs no extra link flags
 * and degrades cleanly to VECLIB_MAXIMUM_THREADS=1 on older macOS releases. */
enum { _GDFT_BLAS_SINGLE_THREADED = 1 };
typedef int (*_gdft_blas_set_thr_fn)(int);
typedef int (*_gdft_blas_get_thr_fn)(void);
static _gdft_blas_get_thr_fn _gdft_apple_get_thr;
static int _gdft_apple_forced_single;

__attribute__((constructor)) static void gdft_apple_blas_init(void) {
    const char *v = getenv("VECLIB_MAXIMUM_THREADS");
    if (v && strcmp(v, "1") != 0)
        return;
    if (!v)
        setenv("VECLIB_MAXIMUM_THREADS", "1", 0);
    void *h = dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate", RTLD_LAZY | RTLD_LOCAL);
    _gdft_blas_set_thr_fn set_fn = (_gdft_blas_set_thr_fn)dlsym(h ? h : RTLD_DEFAULT, "BLASSetThreading");
    _gdft_apple_get_thr = (_gdft_blas_get_thr_fn)dlsym(h ? h : RTLD_DEFAULT, "BLASGetThreading");
    if (set_fn && set_fn(_GDFT_BLAS_SINGLE_THREADED) == 0)
        _gdft_apple_forced_single = 1;
}

int gdft_apple_blas_single_thr(void) {
    if (_gdft_apple_get_thr)
        return _gdft_apple_get_thr() == _GDFT_BLAS_SINGLE_THREADED;
    return _gdft_apple_forced_single;
}
#endif

static int _gdft_blas_env_single = -1;

#if defined(__GNUC__) || defined(__clang__)
__attribute__((constructor))
#endif
static void gdft_blas_env_init(void) {
    const char *v = getenv("VECLIB_MAXIMUM_THREADS");
    const char *o = getenv("OPENBLAS_NUM_THREADS");
    const char *m = getenv("MKL_NUM_THREADS");
    _gdft_blas_env_single = ((v && strcmp(v, "1") == 0) || (o && strcmp(o, "1") == 0) || (m && strcmp(m, "1") == 0)) ? 1 : 0;
}

int gdft_blas_single_thr_cached(void) {
#ifdef __APPLE__
    if (gdft_apple_blas_single_thr())
        return 1;
#endif
    if (_gdft_blas_env_single < 0)
        gdft_blas_env_init();
    return _gdft_blas_env_single;
}

void gdft_numa_zero(double *buf, int64_t n, int nthreads) {
    if (!buf || n <= 0)
        return;
    if (nthreads <= 1) {
        memset(buf, 0, (size_t)n * sizeof(double));
        return;
    }
#pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int64_t i = 0; i < n; i++)
        buf[i] = 0.0;
}

void gdft_numa_fill(double *buf, int64_t n, double val, int nthreads) {
    if (!buf || n <= 0)
        return;
    if (nthreads <= 1) {
        for (int64_t i = 0; i < n; i++)
            buf[i] = val;
        return;
    }
#pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int64_t i = 0; i < n; i++)
        buf[i] = val;
}

void *gdft_numa_alloc_touch(size_t bytes, int nthreads) {
    if (bytes == 0)
        bytes = 64;
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64, (bytes + 63) & ~(size_t)63) != 0 || !ptr)
        return NULL;
    const int64_t nd = (int64_t)(bytes / sizeof(double));
    if (nd > 0)
        gdft_numa_zero((double *)ptr, nd, nthreads > 0 ? nthreads : 1);
    else
        memset(ptr, 0, bytes);
    return ptr;
}

void gdft_runtime_dgemm(const gdft_blas *blas, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
    double alpha, const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c, int64_t ldc) {
    if (m <= 0 || n <= 0 || k <= 0)
        return;
#if (defined(__APPLE__) && (defined(GDFT_GPU_METAL) || defined(GDFT_USE_METAL))) || defined(GDFT_GPU_CUDA) || defined(GDFT_GPU_HIP)
    _gdft_ensure_atfork();
    if (gdft_gpu_ozaki_dgemm_try(NULL, trans_a == TRANS, trans_b == TRANS, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
            NULL) == GDFT_GPU_OK)
        return;
#endif
    blas->dgemm(ROW_MAJOR, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

void gdft_runtime_dsyrk(const gdft_blas *blas, int uplo, int trans, int64_t n, int64_t k, double alpha,
    const double *a, int64_t lda, double beta, double *c, int64_t ldc) {
    if (n <= 0 || k <= 0)
        return;
#if (defined(__APPLE__) && (defined(GDFT_GPU_METAL) || defined(GDFT_USE_METAL))) || defined(GDFT_GPU_CUDA) || defined(GDFT_GPU_HIP)
    _gdft_ensure_atfork();
    if (gdft_gpu_dsyrk_ozaki_try(NULL, uplo == LOWER, trans == TRANS, n, k, alpha, a, lda, beta, c, ldc, NULL) ==
        GDFT_GPU_OK)
        return;
#endif
    blas->dsyrk(ROW_MAJOR, uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
}
