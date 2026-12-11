/* Portable double-precision 1D and 3D complex FFT (radix-2 Cooley-Tukey + Bluestein). */
#include "gdft_fft.h"
#include "gdft_arena.h"
#include <math.h>
#include <string.h>
#include <stdatomic.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static const double _FFT_PI = 3.14159265358979323846;
static const double _FFT_2PI = 6.28318530717958647692;

static int64_t fft_next_pow2(int64_t n) {
    int64_t m = 1;
    while (m < n)
        m <<= 1;
    return m;
}

static void fft1d_pow2_split(int64_t n, double *re, double *im, int sign, int normalize) {
    for (int64_t i = 1, j = 0; i < n; i++) {
        int64_t bit = n >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j) {
            const double tr = re[i], ti = im[i];
            re[i] = re[j];
            im[i] = im[j];
            re[j] = tr;
            im[j] = ti;
        }
    }
    const double sgn = (sign >= 0) ? 1.0 : -1.0;
    for (int64_t len = 2; len <= n; len <<= 1) {
        const double ang = sgn * _FFT_2PI / (double)len;
        const double wlr = cos(ang), wli = sin(ang);
        const int64_t half = len >> 1;
        for (int64_t i = 0; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (int64_t j = 0; j < half; j++) {
                const int64_t u = i + j, v = i + j + half;
                const double vr = re[v] * wr - im[v] * wi;
                const double vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
                const double nwr = wr * wlr - wi * wli;
                wi = wr * wli + wi * wlr;
                wr = nwr;
            }
        }
    }
    if (normalize) {
        const double inv = 1.0 / (double)n;
        for (int64_t i = 0; i < n; i++) {
            re[i] *= inv;
            im[i] *= inv;
        }
    }
}

static void fft1d_pow2_z(int64_t n, double *z, int sign, int normalize) {
    for (int64_t i = 1, j = 0; i < n; i++) {
        int64_t bit = n >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j) {
            const double tr = z[2 * i], ti = z[2 * i + 1];
            z[2 * i] = z[2 * j];
            z[2 * i + 1] = z[2 * j + 1];
            z[2 * j] = tr;
            z[2 * j + 1] = ti;
        }
    }
    const double sgn = (sign >= 0) ? 1.0 : -1.0;
    for (int64_t len = 2; len <= n; len <<= 1) {
        const double ang = sgn * _FFT_2PI / (double)len;
        const double wlr = cos(ang), wli = sin(ang);
        const int64_t half = len >> 1;
        for (int64_t i = 0; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (int64_t j = 0; j < half; j++) {
                const int64_t u = 2 * (i + j), v = 2 * (i + j + half);
                const double vr = z[v] * wr - z[v + 1] * wi;
                const double vi = z[v] * wi + z[v + 1] * wr;
                z[v] = z[u] - vr;
                z[v + 1] = z[u + 1] - vi;
                z[u] += vr;
                z[u + 1] += vi;
                const double nwr = wr * wlr - wi * wli;
                wi = wr * wli + wi * wlr;
                wr = nwr;
            }
        }
    }
    if (normalize) {
        const double inv = 1.0 / (double)n;
        for (int64_t i = 0; i < 2 * n; i++)
            z[i] *= inv;
    }
}

int gdft_fft1d(int64_t n, double *re, double *im, int sign, int normalize) {
    if (n <= 0 || !re || !im)
        return -1;
    if (n == 1)
        return 0;
    if ((n & (n - 1)) == 0) {
        fft1d_pow2_split(n, re, im, sign, normalize);
        return 0;
    }
    const int64_t m = fft_next_pow2(2 * n - 1);
    const gdft_mark mk = gdft_arena_mark();
    double *ar = gdft_take_zeros((size_t)m * sizeof(double));
    double *ai = gdft_take_zeros((size_t)m * sizeof(double));
    double *br = gdft_take_zeros((size_t)m * sizeof(double));
    double *bi = gdft_take_zeros((size_t)m * sizeof(double));
    double *cr = gdft_take((size_t)n * sizeof(double));
    double *ci = gdft_take((size_t)n * sizeof(double));
    if (!ar || !ai || !br || !bi || !cr || !ci) {
        gdft_arena_free(mk);
        return -1;
    }
    const double sgn = (sign >= 0) ? 1.0 : -1.0;
    for (int64_t k = 0; k < n; k++) {
        const double ang = sgn * _FFT_PI * (double)((k * k) % (2 * n)) / (double)n;
        cr[k] = cos(ang);
        ci[k] = sin(ang);
        ar[k] = re[k] * cr[k] - im[k] * ci[k];
        ai[k] = re[k] * ci[k] + im[k] * cr[k];
    }
    br[0] = cr[0];
    bi[0] = -ci[0];
    for (int64_t k = 1; k < n; k++) {
        br[k] = cr[k];
        bi[k] = -ci[k];
        br[m - k] = cr[k];
        bi[m - k] = -ci[k];
    }
    fft1d_pow2_split(m, ar, ai, -1, 0);
    fft1d_pow2_split(m, br, bi, -1, 0);
    for (int64_t k = 0; k < m; k++) {
        const double nr = ar[k] * br[k] - ai[k] * bi[k];
        const double ni = ar[k] * bi[k] + ai[k] * br[k];
        ar[k] = nr;
        ai[k] = ni;
    }
    fft1d_pow2_split(m, ar, ai, +1, 1);
    const double scale = normalize ? (1.0 / (double)n) : 1.0;
    for (int64_t k = 0; k < n; k++) {
        re[k] = (ar[k] * cr[k] - ai[k] * ci[k]) * scale;
        im[k] = (ar[k] * ci[k] + ai[k] * cr[k]) * scale;
    }
    gdft_arena_free(mk);
    return 0;
}

int gdft_fft1d_z(int64_t n, double *z, int sign, int normalize) {
    if (n <= 0 || !z)
        return -1;
    if (n == 1)
        return 0;
    if ((n & (n - 1)) == 0) {
        fft1d_pow2_z(n, z, sign, normalize);
        return 0;
    }
    const int64_t m = fft_next_pow2(2 * n - 1);
    const gdft_mark mk = gdft_arena_mark();
    double *a = gdft_take_zeros((size_t)(2 * m) * sizeof(double));
    double *b = gdft_take_zeros((size_t)(2 * m) * sizeof(double));
    double *ch = gdft_take((size_t)(2 * n) * sizeof(double));
    if (!a || !b || !ch) {
        gdft_arena_free(mk);
        return -1;
    }
    const double sgn = (sign >= 0) ? 1.0 : -1.0;
    for (int64_t k = 0; k < n; k++) {
        const double ang = sgn * _FFT_PI * (double)((k * k) % (2 * n)) / (double)n;
        const double cr = cos(ang), ci = sin(ang);
        ch[2 * k] = cr;
        ch[2 * k + 1] = ci;
        a[2 * k] = z[2 * k] * cr - z[2 * k + 1] * ci;
        a[2 * k + 1] = z[2 * k] * ci + z[2 * k + 1] * cr;
    }
    b[0] = ch[0];
    b[1] = -ch[1];
    for (int64_t k = 1; k < n; k++) {
        const double cr = ch[2 * k], ci = -ch[2 * k + 1];
        b[2 * k] = cr;
        b[2 * k + 1] = ci;
        b[2 * (m - k)] = cr;
        b[2 * (m - k) + 1] = ci;
    }
    fft1d_pow2_z(m, a, -1, 0);
    fft1d_pow2_z(m, b, -1, 0);
    for (int64_t k = 0; k < m; k++) {
        const double ar = a[2 * k], ai = a[2 * k + 1];
        const double br = b[2 * k], bi = b[2 * k + 1];
        a[2 * k] = ar * br - ai * bi;
        a[2 * k + 1] = ar * bi + ai * br;
    }
    fft1d_pow2_z(m, a, +1, 1);
    const double scale = normalize ? (1.0 / (double)n) : 1.0;
    for (int64_t k = 0; k < n; k++) {
        const double ar = a[2 * k], ai = a[2 * k + 1];
        const double cr = ch[2 * k], ci = ch[2 * k + 1];
        z[2 * k] = (ar * cr - ai * ci) * scale;
        z[2 * k + 1] = (ar * ci + ai * cr) * scale;
    }
    gdft_arena_free(mk);
    return 0;
}

int gdft_fft3d(int64_t nx, int64_t ny, int64_t nz, double *re, double *im, int sign, int normalize, int nthreads) {
    if (nx <= 0 || ny <= 0 || nz <= 0 || !re || !im)
        return -1;
    const int nt = nthreads > 1 ? nthreads : 1;
    (void)nt;
    _Atomic int err = 0;
    if (nz > 1) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
        for (int64_t xy = 0; xy < nx * ny; xy++) {
            const int64_t off = xy * nz;
            if (gdft_fft1d(nz, re + off, im + off, sign, normalize) != 0)
                atomic_store_explicit(&err, 1, memory_order_relaxed);
        }
    }
    if (!err && ny > 1) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
        for (int64_t x = 0; x < nx; x++) {
            const gdft_mark mk = gdft_arena_mark();
            double *br = gdft_take((size_t)ny * sizeof(double));
            double *bi = gdft_take((size_t)ny * sizeof(double));
            if (!br || !bi) {
                gdft_arena_free(mk);
                atomic_store_explicit(&err, 1, memory_order_relaxed);
                continue;
            }
            for (int64_t z = 0; z < nz; z++) {
                for (int64_t y = 0; y < ny; y++) {
                    const int64_t idx = (x * ny + y) * nz + z;
                    br[y] = re[idx];
                    bi[y] = im[idx];
                }
                if (gdft_fft1d(ny, br, bi, sign, normalize) != 0)
                    atomic_store_explicit(&err, 1, memory_order_relaxed);
                for (int64_t y = 0; y < ny; y++) {
                    const int64_t idx = (x * ny + y) * nz + z;
                    re[idx] = br[y];
                    im[idx] = bi[y];
                }
            }
            gdft_arena_free(mk);
        }
    }
    if (!err && nx > 1) {
        const int64_t yz = ny * nz;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
        for (int64_t y = 0; y < ny; y++) {
            const gdft_mark mk = gdft_arena_mark();
            double *br = gdft_take((size_t)nx * sizeof(double));
            double *bi = gdft_take((size_t)nx * sizeof(double));
            if (!br || !bi) {
                gdft_arena_free(mk);
                atomic_store_explicit(&err, 1, memory_order_relaxed);
                continue;
            }
            for (int64_t z = 0; z < nz; z++) {
                const int64_t base = y * nz + z;
                for (int64_t x = 0; x < nx; x++) {
                    br[x] = re[x * yz + base];
                    bi[x] = im[x * yz + base];
                }
                if (gdft_fft1d(nx, br, bi, sign, normalize) != 0)
                    atomic_store_explicit(&err, 1, memory_order_relaxed);
                for (int64_t x = 0; x < nx; x++) {
                    re[x * yz + base] = br[x];
                    im[x * yz + base] = bi[x];
                }
            }
            gdft_arena_free(mk);
        }
    }
    return err ? -1 : 0;
}

int gdft_fft3d_z(int64_t nx, int64_t ny, int64_t nz, double *z, int sign, int normalize, int nthreads) {
    if (nx <= 0 || ny <= 0 || nz <= 0 || !z)
        return -1;
    const int nt = nthreads > 1 ? nthreads : 1;
    (void)nt;
    _Atomic int err = 0;
    if (nz > 1) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
        for (int64_t xy = 0; xy < nx * ny; xy++) {
            if (gdft_fft1d_z(nz, z + 2 * xy * nz, sign, normalize) != 0)
                atomic_store_explicit(&err, 1, memory_order_relaxed);
        }
    }
    if (!err && ny > 1) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
        for (int64_t x = 0; x < nx; x++) {
            const gdft_mark mk = gdft_arena_mark();
            double *buf = gdft_take((size_t)(2 * ny) * sizeof(double));
            if (!buf) {
                gdft_arena_free(mk);
                atomic_store_explicit(&err, 1, memory_order_relaxed);
                continue;
            }
            for (int64_t iz = 0; iz < nz; iz++) {
                for (int64_t y = 0; y < ny; y++) {
                    const int64_t idx = 2 * ((x * ny + y) * nz + iz);
                    buf[2 * y] = z[idx];
                    buf[2 * y + 1] = z[idx + 1];
                }
                if (gdft_fft1d_z(ny, buf, sign, normalize) != 0)
                    atomic_store_explicit(&err, 1, memory_order_relaxed);
                for (int64_t y = 0; y < ny; y++) {
                    const int64_t idx = 2 * ((x * ny + y) * nz + iz);
                    z[idx] = buf[2 * y];
                    z[idx + 1] = buf[2 * y + 1];
                }
            }
            gdft_arena_free(mk);
        }
    }
    if (!err && nx > 1) {
        const int64_t yz = ny * nz;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
        for (int64_t y = 0; y < ny; y++) {
            const gdft_mark mk = gdft_arena_mark();
            double *buf = gdft_take((size_t)(2 * nx) * sizeof(double));
            if (!buf) {
                gdft_arena_free(mk);
                atomic_store_explicit(&err, 1, memory_order_relaxed);
                continue;
            }
            for (int64_t iz = 0; iz < nz; iz++) {
                const int64_t base = y * nz + iz;
                for (int64_t x = 0; x < nx; x++) {
                    const int64_t idx = 2 * (x * yz + base);
                    buf[2 * x] = z[idx];
                    buf[2 * x + 1] = z[idx + 1];
                }
                if (gdft_fft1d_z(nx, buf, sign, normalize) != 0)
                    atomic_store_explicit(&err, 1, memory_order_relaxed);
                for (int64_t x = 0; x < nx; x++) {
                    const int64_t idx = 2 * (x * yz + base);
                    z[idx] = buf[2 * x];
                    z[idx + 1] = buf[2 * x + 1];
                }
            }
            gdft_arena_free(mk);
        }
    }
    return err ? -1 : 0;
}
