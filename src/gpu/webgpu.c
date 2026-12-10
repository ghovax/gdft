/**
 * @file webgpu.c
 * @brief WebGPU compute backend for libgdft in Emscripten/WebAssembly.
 *
 * Runs GPUDevice and all async WebGPU operations inside a dedicated Web Worker
 * bridged via SharedArrayBuffer + Atomics.wait so synchronous C calls never
 * deadlock the caller thread and multiple compute dispatches batch into a
 * single GPUCommandEncoder submission.
 */
#ifdef __EMSCRIPTEN__

#include "priv.h"
#include "gdft/gdft_trc.h"
#include "gdft_wgsl_src.h"
#include <emscripten.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    _WGPU_OP_ALLOC = 1,
    _WGPU_OP_FREE = 2,
    _WGPU_OP_ZERO = 3,
    _WGPU_OP_COPY = 4,
    _WGPU_OP_SGEMM = 5,
    _WGPU_OP_VMATH = 6,
    _WGPU_OP_SHAPE = 7,
    _WGPU_OP_MP2 = 8,
    _WGPU_OP_XC_RHO = 9,
    _WGPU_OP_XC_WPHI = 10,
    _WGPU_OP_TD_MO = 11,
    _WGPU_OP_SYM_DOT = 12,
    _WGPU_OP_DGEMM_DF64 = 13
};

typedef enum {
    _WGPU_VMATH_AXPY = 0,
    _WGPU_VMATH_SCALE = 1,
    _WGPU_VMATH_HADAMARD = 2,
    _WGPU_VMATH_INV_SQRT = 3,
    _WGPU_VMATH_DOT = 4
} wgpu_vmath_op;

typedef enum {
    _WGPU_SHAPE_SYM_UNPACK = 0,
    _WGPU_SHAPE_SYM_PACK = 1,
    _WGPU_SHAPE_TRANSPOSE_PNI = 2,
    _WGPU_SHAPE_TRANSPOSE_ONV = 3,
    _WGPU_SHAPE_TRANSPOSE_PIN = 4,
    _WGPU_SHAPE_PACK_R_BATCH = 5,
    _WGPU_SHAPE_UNPACK_HALF_BATCH = 6,
    _WGPU_SHAPE_SYMMETRIZE_ADD_T = 7,
    _WGPU_SHAPE_REDUCE_SUM_SYM = 8,
    _WGPU_SHAPE_REDUCE_SUM_AXIS0 = 9
} wgpu_shape_op;

typedef enum {
    _WGPU_MP2_E2_REDUCE = 0,
    _WGPU_MP2_E2_BLOCK = 1,
    _WGPU_MP2_PAIR_AMP = 2,
    _WGPU_MP2_PAIR_AMP_SYM = 3
} wgpu_mp2_op;

typedef enum {
    _WGPU_XC_WPHI_DIRECT = 0,
    _WGPU_XC_WPHI_TRANSPOSED = 1
} wgpu_xc_wphi_op;

enum {
    _WGPU_SYNC_NONE = 0,
    _WGPU_SYNC_FENCE = 1,
    _WGPU_SYNC_DOWNLOAD = 2,
    _WGPU_SYNC_DOT = 3,
    _WGPU_SYNC_MP2 = 4
};

enum {
    _WGPU_CMD_CAP = 65536
};

typedef struct {
    int js_id;
    uint32_t next_buf_id;
    uint32_t *cmd_buf;
    uint32_t cmd_len;
    gdft_gpu_info info;
} webgpu_ctx;

static inline uint32_t f32_bits(float v) {
    uint32_t u = 0;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static inline uint32_t handle_id(const void *h) {
    return h ? (uint32_t)(uintptr_t)h : 0u;
}

/* Check WebGPU + Worker + SharedArrayBuffer availability without blocking. */
EM_JS(int, wgpu_js_available, (void), {
    return (typeof navigator !== 'undefined' && !!navigator.gpu &&
            typeof Worker !== 'undefined' &&
            typeof SharedArrayBuffer !== 'undefined' &&
            typeof Atomics !== 'undefined') ? 1 : 0;
});

/* Spawn dedicated WebGPU worker, compile WGSL shaders & pipelines, return ctx id (>0) or -1. */
EM_JS(int, wgpu_js_init, (uintptr_t wgsl_ptr, int wgsl_len, uintptr_t info_out_ptr, uintptr_t err_ptr, int err_cap), {
    const pre = globalThis.__gdftWgpuPrewarmed;
    if (!pre || !pre.worker) {
        const msg = "WebGPU unavailable or worker not prewarmed";
        const ep = Number(err_ptr);
        const enc = new TextEncoder().encode(msg);
        const n = Math.min(enc.length, Math.max(0, err_cap - 1));
        HEAPU8.set(enc.subarray(0, n), ep);
        if (err_cap > 0) HEAPU8[ep + n] = 0;
        return -1;
    }
    const wp = Number(wgsl_ptr);
    pre.dataU8.set(HEAPU8.subarray(wp, wp + wgsl_len), 0);
    Atomics.store(pre.ctrlI32, 0, 0);
    pre.ctrlI32[2] = wgsl_len;
    Atomics.store(pre.ctrlI32, 1, 1);
    Atomics.notify(pre.ctrlI32, 1);
    const wres = Atomics.wait(pre.ctrlI32, 0, 0, 15000);
    const st = Atomics.load(pre.ctrlI32, 0);
    if (wres === "timed-out" || st !== 1) {
        let msg = wres === "timed-out" ? "WebGPU init timed out" : "";
        if (!msg) {
            let end = 512;
            while (end < 768 && pre.ctrlU8[end] !== 0) end++;
            msg = new TextDecoder().decode(pre.ctrlU8.slice(512, end)) || "WebGPU init failed";
        }
        const ep = Number(err_ptr);
        const enc = new TextEncoder().encode(msg);
        const n = Math.min(enc.length, Math.max(0, err_cap - 1));
        HEAPU8.set(enc.subarray(0, n), ep);
        if (err_cap > 0) HEAPU8[ep + n] = 0;
        return -1;
    }
    const ip = Number(info_out_ptr);
    HEAPU32[ip >> 2] = pre.ctrlI32[4];
    HEAPU32[(ip + 4) >> 2] = pre.ctrlI32[5];
    HEAPF64[(ip + 8) >> 3] = pre.ctrlF64[4];
    HEAPF64[(ip + 16) >> 3] = pre.ctrlF64[5];
    HEAPU8.set(pre.ctrlU8.subarray(256, 256 + 128), ip + 24);
    return 1;
});

EM_JS(void, wgpu_js_shutdown, (int id), {
    const pre = globalThis.__gdftWgpuPrewarmed;
    if (!pre || !id) return;
    Atomics.store(pre.ctrlI32, 0, 0);
    Atomics.store(pre.ctrlI32, 1, 4);
    Atomics.notify(pre.ctrlI32, 1);
    Atomics.wait(pre.ctrlI32, 0, 0, 2000);
});

EM_JS(int, wgpu_js_exec, (int id, uintptr_t cmd_ptr, int word_count, int sync_kind, int buf_id,
    double offset, int bytes, int npairs, uintptr_t out_scalars_ptr, uintptr_t err_ptr, int err_cap), {
    const pre = globalThis.__gdftWgpuPrewarmed;
    if (!pre || !id) return 4;
    if (word_count > 0) {
        const cp = Number(cmd_ptr) >> 2;
        pre.cmdU32.set(HEAPU32.subarray(cp, cp + word_count), 0);
    }
    Atomics.store(pre.ctrlI32, 0, 0);
    pre.ctrlI32[2] = word_count;
    pre.ctrlI32[3] = sync_kind;
    pre.ctrlI32[4] = buf_id;
    pre.ctrlI32[5] = bytes;
    pre.ctrlI32[6] = npairs;
    pre.ctrlF64[4] = offset;
    Atomics.store(pre.ctrlI32, 1, 2);
    Atomics.notify(pre.ctrlI32, 1);
    Atomics.wait(pre.ctrlI32, 0, 0);
    if (Atomics.load(pre.ctrlI32, 0) !== 1) {
        let end = 512;
        while (end < 768 && pre.ctrlU8[end] !== 0) end++;
        const msg = new TextDecoder().decode(pre.ctrlU8.slice(512, end)) || "WebGPU execution error";
        const ep = Number(err_ptr);
        const enc = new TextEncoder().encode(msg);
        const n = Math.min(enc.length, Math.max(0, err_cap - 1));
        HEAPU8.set(enc.subarray(0, n), ep);
        if (err_cap > 0) HEAPU8[ep + n] = 0;
        return 4;
    }
    if (out_scalars_ptr) {
        const sp = Number(out_scalars_ptr) >> 3;
        HEAPF64[sp] = pre.ctrlF64[1];
        HEAPF64[sp + 1] = pre.ctrlF64[2];
        HEAPF64[sp + 2] = pre.ctrlF64[3];
    }
    return 0;
});

EM_JS(int, wgpu_js_upload, (int id, int buf_id, double offset, uintptr_t src_ptr, int bytes, uintptr_t err_ptr, int err_cap), {
    const pre = globalThis.__gdftWgpuPrewarmed;
    if (!pre || !id) return 4;
    const sp = Number(src_ptr);
    pre.dataU8.set(HEAPU8.subarray(sp, sp + bytes), 0);
    Atomics.store(pre.ctrlI32, 0, 0);
    pre.ctrlI32[2] = buf_id;
    pre.ctrlI32[5] = bytes;
    pre.ctrlF64[4] = offset;
    Atomics.store(pre.ctrlI32, 1, 3);
    Atomics.notify(pre.ctrlI32, 1);
    Atomics.wait(pre.ctrlI32, 0, 0);
    if (Atomics.load(pre.ctrlI32, 0) !== 1) {
        let end = 512;
        while (end < 768 && pre.ctrlU8[end] !== 0) end++;
        const msg = new TextDecoder().decode(pre.ctrlU8.slice(512, end)) || "WebGPU upload error";
        const ep = Number(err_ptr);
        const enc = new TextEncoder().encode(msg);
        const n = Math.min(enc.length, Math.max(0, err_cap - 1));
        HEAPU8.set(enc.subarray(0, n), ep);
        if (err_cap > 0) HEAPU8[ep + n] = 0;
        return 4;
    }
    return 0;
});

EM_JS(void, wgpu_js_read_data, (int id, uintptr_t dst_ptr, int bytes), {
    const pre = globalThis.__gdftWgpuPrewarmed;
    if (!pre || !id) return;
    const dp = Number(dst_ptr);
    HEAPU8.set(pre.dataU8.subarray(0, bytes), dp);
});

static int wgpu_flush_ex(webgpu_ctx *w, int sync_kind, uint32_t buf_id, size_t offset, size_t bytes,
    int npairs, double scalars[3], char *err, size_t cap) {
    int rc = wgpu_js_exec(w->js_id, (uintptr_t)w->cmd_buf, (int)w->cmd_len, sync_kind, (int)buf_id,
        (double)offset, (int)bytes, npairs, (uintptr_t)scalars, (uintptr_t)err, (int)cap);
    w->cmd_len = 0;
    return rc == 0 ? GDFT_GPU_OK : GDFT_GPU_BACKEND_ERR;
}

static int wgpu_reserve(webgpu_ctx *w, uint32_t need, char *err, size_t cap) {
    if (w->cmd_len + need <= _WGPU_CMD_CAP)
        return GDFT_GPU_OK;
    double sc[3] = { 0, 0, 0 };
    return wgpu_flush_ex(w, _WGPU_SYNC_NONE, 0, 0, 0, 0, sc, err, cap);
}

static inline void wgpu_emit_hdr(webgpu_ctx *w, uint32_t op, uint32_t nw) {
    w->cmd_buf[w->cmd_len++] = (op & 0xffffu) | (nw << 16);
}

int gdft_gpu_webgpu_available(void) { return wgpu_js_available(); }

static int webgpu_init(int device_index, void **out_ctx, gdft_gpu_info *out_info, char *err, size_t cap) {
    (void)device_index;
    if (!wgpu_js_available()) {
        gdft_gpu_set_err(err, cap, "WebGPU unavailable");
        return GDFT_GPU_UNAVAILABLE;
    }
    struct {
        uint32_t max_threads;
        uint32_t fp16;
        double max_buf;
        double max_bind;
        char name[128];
    } js_info;
    memset(&js_info, 0, sizeof(js_info));
    int wgsl_len = (int)strlen(GDFT_WGSL_KERNEL_SRC);
    int js_id = wgpu_js_init((uintptr_t)GDFT_WGSL_KERNEL_SRC, wgsl_len, (uintptr_t)&js_info, (uintptr_t)err, (int)cap);
    if (js_id <= 0)
        return GDFT_GPU_UNAVAILABLE;

    webgpu_ctx *w = (webgpu_ctx *)calloc(1, sizeof(webgpu_ctx));
    if (!w) {
        wgpu_js_shutdown(js_id);
        return GDFT_GPU_OOM;
    }
    w->cmd_buf = (uint32_t *)malloc((size_t)_WGPU_CMD_CAP * sizeof(uint32_t));
    if (!w->cmd_buf) {
        wgpu_js_shutdown(js_id);
        free(w);
        return GDFT_GPU_OOM;
    }
    w->js_id = js_id;
    w->next_buf_id = 0;
    w->cmd_len = 0;

    memset(&w->info, 0, sizeof(w->info));
    w->info.backend = GDFT_GPU_BACKEND_WEBGPU;
    w->info.device_index = 0;
    w->info.unified_memory = 0;
    w->info.compute_units = 0;
    w->info.max_threads_per_group = (int)(js_info.max_threads ? js_info.max_threads : 256u);
    w->info.fp16_supported = (int)js_info.fp16;
    w->info.vram_bytes = (uint64_t)js_info.max_buf;
    w->info.max_buffer_bytes = (uint64_t)(js_info.max_bind < js_info.max_buf ? js_info.max_bind : js_info.max_buf);
    snprintf(w->info.name, sizeof(w->info.name), "%s", js_info.name[0] ? js_info.name : "WebGPU Device");

    *out_ctx = w;
    if (out_info)
        *out_info = w->info;
    return GDFT_GPU_OK;
}

static void webgpu_shutdown(void *ctx) {
    webgpu_ctx *w = (webgpu_ctx *)ctx;
    if (!w)
        return;
    wgpu_js_shutdown(w->js_id);
    free(w->cmd_buf);
    free(w);
}

static int webgpu_sync(void *ctx, uint64_t *out_gpu_ns, char *err, size_t cap) {
    webgpu_ctx *w = (webgpu_ctx *)ctx;
    double sc[3] = { 0, 0, 0 };
    int rc = wgpu_flush_ex(w, _WGPU_SYNC_FENCE, 0, 0, 0, 0, sc, err, cap);
    if (out_gpu_ns)
        *out_gpu_ns = (uint64_t)(sc[0] > 0.0 ? sc[0] : 0.0);
    return rc;
}

static int webgpu_alloc(void *ctx, size_t bytes, void **out_handle, void **out_host_ptr, char *err, size_t cap) {
    webgpu_ctx *w = (webgpu_ctx *)ctx;
    if (wgpu_reserve(w, 4, err, cap) != GDFT_GPU_OK)
        return GDFT_GPU_BACKEND_ERR;
    uint32_t id = ++w->next_buf_id;
    uint64_t b64 = (uint64_t)bytes;
    wgpu_emit_hdr(w, _WGPU_OP_ALLOC, 3);
    w->cmd_buf[w->cmd_len++] = id;
    w->cmd_buf[w->cmd_len++] = (uint32_t)(b64 & 0xffffffffu);
    w->cmd_buf[w->cmd_len++] = (uint32_t)(b64 >> 32);
    *out_handle = (void *)(uintptr_t)id;
    if (out_host_ptr)
        *out_host_ptr = NULL;
    return GDFT_GPU_OK;
}

static int webgpu_upload(void *ctx, void *dst_handle, const void *src, size_t bytes, char *err, size_t cap) {
    webgpu_ctx *w = (webgpu_ctx *)ctx;
    if (bytes == 0)
        return GDFT_GPU_OK;
    if (w->cmd_len > 0) {
        double sc[3] = { 0, 0, 0 };
        int rc = wgpu_flush_ex(w, _WGPU_SYNC_NONE, 0, 0, 0, 0, sc, err, cap);
        if (rc != GDFT_GPU_OK)
            return rc;
    }
    const size_t chunk_max = 16u * 1024u * 1024u;
    const uint8_t *p = (const uint8_t *)src;
    uint32_t id = handle_id(dst_handle);
    for (size_t off = 0; off < bytes; off += chunk_max) {
        size_t n = bytes - off < chunk_max ? bytes - off : chunk_max;
        int rc = wgpu_js_upload(w->js_id, (int)id, (double)off, (uintptr_t)(p + off), (int)n, (uintptr_t)err, (int)cap);
        if (rc != 0)
            return GDFT_GPU_BACKEND_ERR;
    }
    return GDFT_GPU_OK;
}

static int webgpu_wrap_host(
    void *ctx, void *host_ptr, size_t bytes, void **out_handle, void **out_mapped_ptr, char *err, size_t cap) {
    int rc = webgpu_alloc(ctx, bytes, out_handle, out_mapped_ptr, err, cap);
    if (rc != GDFT_GPU_OK)
        return rc;
    if (host_ptr && bytes > 0)
        rc = webgpu_upload(ctx, *out_handle, host_ptr, bytes, err, cap);
    return rc;
}

static void webgpu_free_buf(void *ctx, void *handle) {
    webgpu_ctx *w = (webgpu_ctx *)ctx;
    if (!w || !handle)
        return;
    char err[64];
    if (wgpu_reserve(w, 2, err, sizeof(err)) != GDFT_GPU_OK)
        return;
    wgpu_emit_hdr(w, _WGPU_OP_FREE, 1);
    w->cmd_buf[w->cmd_len++] = handle_id(handle);
}

static int webgpu_download(
    void *ctx, void *dst, void *src_handle, size_t bytes, uint64_t *out_gpu_ns, char *err, size_t cap) {
    webgpu_ctx *w = (webgpu_ctx *)ctx;
    if (bytes == 0) {
        if (out_gpu_ns)
            *out_gpu_ns = 0;
        return GDFT_GPU_OK;
    }
    const size_t chunk_max = 16u * 1024u * 1024u;
    uint8_t *p = (uint8_t *)dst;
    uint32_t id = handle_id(src_handle);
    double total_ns = 0.0;
    for (size_t off = 0; off < bytes; off += chunk_max) {
        size_t n = bytes - off < chunk_max ? bytes - off : chunk_max;
        double sc[3] = { 0, 0, 0 };
        int rc = wgpu_flush_ex(w, _WGPU_SYNC_DOWNLOAD, id, off, n, 0, sc, err, cap);
        if (rc != GDFT_GPU_OK)
            return rc;
        wgpu_js_read_data(w->js_id, (uintptr_t)(p + off), (int)n);
        total_ns += sc[0];
    }
    if (out_gpu_ns)
        *out_gpu_ns = (uint64_t)(total_ns > 0.0 ? total_ns : 0.0);
    return GDFT_GPU_OK;
}

static int webgpu_zero(void *ctx, void *handle, size_t bytes, char *err, size_t cap) {
    webgpu_ctx *w = (webgpu_ctx *)ctx;
    if (bytes == 0)
        return GDFT_GPU_OK;
    if (wgpu_reserve(w, 4, err, cap) != GDFT_GPU_OK)
        return GDFT_GPU_BACKEND_ERR;
    uint64_t b64 = (uint64_t)bytes;
    wgpu_emit_hdr(w, _WGPU_OP_ZERO, 3);
    w->cmd_buf[w->cmd_len++] = handle_id(handle);
    w->cmd_buf[w->cmd_len++] = (uint32_t)(b64 & 0xffffffffu);
    w->cmd_buf[w->cmd_len++] = (uint32_t)(b64 >> 32);
    return GDFT_GPU_OK;
}

static int webgpu_copy_offset(
    void *ctx, void *dst_handle, size_t dst_off, void *src_handle, size_t src_off, size_t bytes, char *err, size_t cap) {
    webgpu_ctx *w = (webgpu_ctx *)ctx;
    if (bytes == 0)
        return GDFT_GPU_OK;
    if (wgpu_reserve(w, 9, err, cap) != GDFT_GPU_OK)
        return GDFT_GPU_BACKEND_ERR;
    uint64_t d64 = (uint64_t)dst_off, s64 = (uint64_t)src_off, b64 = (uint64_t)bytes;
    wgpu_emit_hdr(w, _WGPU_OP_COPY, 8);
    w->cmd_buf[w->cmd_len++] = handle_id(dst_handle);
    w->cmd_buf[w->cmd_len++] = (uint32_t)(d64 & 0xffffffffu);
    w->cmd_buf[w->cmd_len++] = (uint32_t)(d64 >> 32);
    w->cmd_buf[w->cmd_len++] = handle_id(src_handle);
    w->cmd_buf[w->cmd_len++] = (uint32_t)(s64 & 0xffffffffu);
    w->cmd_buf[w->cmd_len++] = (uint32_t)(s64 >> 32);
    w->cmd_buf[w->cmd_len++] = (uint32_t)(b64 & 0xffffffffu);
    w->cmd_buf[w->cmd_len++] = (uint32_t)(b64 >> 32);
    return GDFT_GPU_OK;
}

static int webgpu_copy(void *ctx, void *dst_handle, void *src_handle, size_t bytes, char *err, size_t cap) {
    return webgpu_copy_offset(ctx, dst_handle, 0, src_handle, 0, bytes, err, cap);
}

static int webgpu_sgemm_common(void *ctx, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha,
    void *a, uint32_t a_off_elem, int64_t lda, int64_t stride_a, void *b, uint32_t b_off_elem, int64_t ldb,
    int64_t stride_b, float beta, void *c, uint32_t c_off_elem, int64_t ldc, int64_t stride_c, int64_t batch_count,
    char *err, size_t cap) {
    webgpu_ctx *w = (webgpu_ctx *)ctx;
    if (m <= 0 || n <= 0 || k <= 0 || batch_count <= 0)
        return GDFT_GPU_OK;
    if (wgpu_reserve(w, 21, err, cap) != GDFT_GPU_OK)
        return GDFT_GPU_BACKEND_ERR;
    wgpu_emit_hdr(w, _WGPU_OP_SGEMM, 20);
    w->cmd_buf[w->cmd_len++] = handle_id(a);
    w->cmd_buf[w->cmd_len++] = handle_id(b);
    w->cmd_buf[w->cmd_len++] = handle_id(c);
    w->cmd_buf[w->cmd_len++] = (uint32_t)m;
    w->cmd_buf[w->cmd_len++] = (uint32_t)n;
    w->cmd_buf[w->cmd_len++] = (uint32_t)k;
    w->cmd_buf[w->cmd_len++] = (uint32_t)lda;
    w->cmd_buf[w->cmd_len++] = (uint32_t)ldb;
    w->cmd_buf[w->cmd_len++] = (uint32_t)ldc;
    w->cmd_buf[w->cmd_len++] = a_off_elem;
    w->cmd_buf[w->cmd_len++] = b_off_elem;
    w->cmd_buf[w->cmd_len++] = c_off_elem;
    w->cmd_buf[w->cmd_len++] = (uint32_t)stride_a;
    w->cmd_buf[w->cmd_len++] = (uint32_t)stride_b;
    w->cmd_buf[w->cmd_len++] = (uint32_t)stride_c;
    w->cmd_buf[w->cmd_len++] = (uint32_t)batch_count;
    w->cmd_buf[w->cmd_len++] = trans_a ? 1u : 0u;
    w->cmd_buf[w->cmd_len++] = trans_b ? 1u : 0u;
    w->cmd_buf[w->cmd_len++] = f32_bits(alpha);
    w->cmd_buf[w->cmd_len++] = f32_bits(beta);
    return GDFT_GPU_OK;
}

static int webgpu_sgemm(void *ctx, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha, void *a,
    int64_t lda, void *b, int64_t ldb, float beta, void *c, int64_t ldc, char *err, size_t cap) {
    return webgpu_sgemm_common(ctx, trans_a, trans_b, m, n, k, alpha, a, 0, lda, 0, b, 0, ldb, 0, beta, c, 0, ldc, 0, 1,
        err, cap);
}

static int webgpu_sgemm_offset(void *ctx, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha,
    void *a, size_t a_off_bytes, int64_t lda, void *b, size_t b_off_bytes, int64_t ldb, float beta, void *c,
    size_t c_off_bytes, int64_t ldc, char *err, size_t cap) {
    return webgpu_sgemm_common(ctx, trans_a, trans_b, m, n, k, alpha, a, (uint32_t)(a_off_bytes / sizeof(float)), lda, 0,
        b, (uint32_t)(b_off_bytes / sizeof(float)), ldb, 0, beta, c, (uint32_t)(c_off_bytes / sizeof(float)), ldc, 0, 1,
        err, cap);
}

static int webgpu_ssyrk(void *ctx, int uplo_lower, int trans, int64_t n, int64_t k, float alpha, void *a, int64_t lda,
    float beta, void *c, int64_t ldc, char *err, size_t cap) {
    (void)uplo_lower;
    return webgpu_sgemm(ctx, trans ? 1 : 0, trans ? 0 : 1, n, n, k, alpha, a, lda, a, lda, beta, c, ldc, err, cap);
}

static int webgpu_sgemm_strided_batched(void *ctx, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
    float alpha, void *a, int64_t lda, int64_t stride_a, void *b, int64_t ldb, int64_t stride_b, float beta, void *c,
    int64_t ldc, int64_t stride_c, int64_t batch_count, char *err, size_t cap) {
    return webgpu_sgemm_common(ctx, trans_a, trans_b, m, n, k, alpha, a, 0, lda, stride_a, b, 0, ldb, stride_b, beta, c,
        0, ldc, stride_c, batch_count, err, cap);
}

static int webgpu_vmath(
    void *ctx, wgpu_vmath_op kind, int64_t n, float alpha, void *a, void *b, void *c, char *err, size_t cap) {
    webgpu_ctx *w = (webgpu_ctx *)ctx;
    if (n <= 0)
        return GDFT_GPU_OK;
    if (wgpu_reserve(w, 7, err, cap) != GDFT_GPU_OK)
        return GDFT_GPU_BACKEND_ERR;
    wgpu_emit_hdr(w, _WGPU_OP_VMATH, 6);
    w->cmd_buf[w->cmd_len++] = (uint32_t)kind;
    w->cmd_buf[w->cmd_len++] = handle_id(a);
    w->cmd_buf[w->cmd_len++] = handle_id(b);
    w->cmd_buf[w->cmd_len++] = handle_id(c);
    w->cmd_buf[w->cmd_len++] = (uint32_t)n;
    w->cmd_buf[w->cmd_len++] = f32_bits(alpha);
    return GDFT_GPU_OK;
}

static int webgpu_axpy(void *ctx, int64_t n, float alpha, void *x, void *y, char *err, size_t cap) {
    return webgpu_vmath(ctx, _WGPU_VMATH_AXPY, n, alpha, x, y, NULL, err, cap);
}
static int webgpu_scale(void *ctx, int64_t n, float alpha, void *x, char *err, size_t cap) {
    return webgpu_vmath(ctx, _WGPU_VMATH_SCALE, n, alpha, x, NULL, NULL, err, cap);
}
static int webgpu_hadamard(void *ctx, int64_t n, void *a, void *b, void *c, char *err, size_t cap) {
    return webgpu_vmath(ctx, _WGPU_VMATH_HADAMARD, n, 0.0f, a, b, c, err, cap);
}
static int webgpu_inv_sqrt(void *ctx, int64_t n, void *x, void *y, char *err, size_t cap) {
    return webgpu_vmath(ctx, _WGPU_VMATH_INV_SQRT, n, 0.0f, x, y, NULL, err, cap);
}
static int webgpu_reduce_dot(
    void *ctx, int64_t n, void *x, void *y, float *out_dot, uint64_t *out_gpu_ns, char *err, size_t cap) {
    webgpu_ctx *w = (webgpu_ctx *)ctx;
    if (n <= 0) {
        if (out_dot)
            *out_dot = 0.0f;
        if (out_gpu_ns)
            *out_gpu_ns = 0;
        return GDFT_GPU_OK;
    }
    int rc = webgpu_vmath(ctx, _WGPU_VMATH_DOT, n, 0.0f, x, y, NULL, err, cap);
    if (rc != GDFT_GPU_OK)
        return rc;
    double sc[3] = { 0, 0, 0 };
    rc = wgpu_flush_ex(w, _WGPU_SYNC_DOT, 0, 0, 0, 0, sc, err, cap);
    if (rc != GDFT_GPU_OK)
        return rc;
    if (out_dot)
        *out_dot = (float)sc[1];
    if (out_gpu_ns)
        *out_gpu_ns = (uint64_t)(sc[0] > 0.0 ? sc[0] : 0.0);
    return GDFT_GPU_OK;
}

static int webgpu_shape(void *ctx, wgpu_shape_op kind, void *in_h, void *out_h, uint32_t d0, uint32_t d1,
    uint32_t d2, uint32_t d3, uint32_t d4, float f0, char *err, size_t cap) {
    webgpu_ctx *w = (webgpu_ctx *)ctx;
    if (wgpu_reserve(w, 10, err, cap) != GDFT_GPU_OK)
        return GDFT_GPU_BACKEND_ERR;
    wgpu_emit_hdr(w, _WGPU_OP_SHAPE, 9);
    w->cmd_buf[w->cmd_len++] = (uint32_t)kind;
    w->cmd_buf[w->cmd_len++] = handle_id(in_h);
    w->cmd_buf[w->cmd_len++] = handle_id(out_h);
    w->cmd_buf[w->cmd_len++] = d0;
    w->cmd_buf[w->cmd_len++] = d1;
    w->cmd_buf[w->cmd_len++] = d2;
    w->cmd_buf[w->cmd_len++] = d3;
    w->cmd_buf[w->cmd_len++] = d4;
    w->cmd_buf[w->cmd_len++] = f32_bits(f0);
    return GDFT_GPU_OK;
}

static int webgpu_sym_unpack(void *ctx, int64_t n, int64_t nbatch, void *packed, void *full, char *err, size_t cap) {
    return webgpu_shape(ctx, _WGPU_SHAPE_SYM_UNPACK, packed, full, (uint32_t)n, (uint32_t)nbatch, 0, 0, 0, 0.0f, err,
        cap);
}
static int webgpu_sym_pack(void *ctx, int64_t n, int64_t nbatch, void *full, void *packed, char *err, size_t cap) {
    return webgpu_shape(ctx, _WGPU_SHAPE_SYM_PACK, full, packed, (uint32_t)n, (uint32_t)nbatch, 0, 0, 0, 0.0f, err,
        cap);
}
static int webgpu_transpose_pni(
    void *ctx, int64_t naux, int64_t n, int64_t nocc, void *in_pni, void *out_npi, char *err, size_t cap) {
    return webgpu_shape(ctx, _WGPU_SHAPE_TRANSPOSE_PNI, in_pni, out_npi, (uint32_t)naux, (uint32_t)n, (uint32_t)nocc,
        0, 0, 0.0f, err, cap);
}
static int webgpu_transpose_onv(
    void *ctx, int64_t nocc, int64_t naux, int64_t nvirt, void *in_onv, void *out_ovn, char *err, size_t cap) {
    return webgpu_shape(ctx, _WGPU_SHAPE_TRANSPOSE_ONV, in_onv, out_ovn, (uint32_t)nocc, (uint32_t)naux,
        (uint32_t)nvirt, 0, 0, 0.0f, err, cap);
}
static int webgpu_transpose_pin(
    void *ctx, int64_t naux, int64_t n, int64_t k, void *in_pnk, void *out_pkn, char *err, size_t cap) {
    return webgpu_shape(ctx, _WGPU_SHAPE_TRANSPOSE_PIN, in_pnk, out_pkn, (uint32_t)naux, (uint32_t)n, (uint32_t)k, 0,
        0, 0.0f, err, cap);
}
static int webgpu_pack_r_batch(
    void *ctx, int64_t cnt, int64_t n, int64_t k, void *in_cnk, void *out_nck, char *err, size_t cap) {
    return webgpu_shape(ctx, _WGPU_SHAPE_PACK_R_BATCH, in_cnk, out_nck, (uint32_t)cnt, (uint32_t)n, (uint32_t)k, 0, 0,
        0.0f, err, cap);
}
static int webgpu_unpack_half_batch(void *ctx, int64_t naux, int64_t n, int64_t cw, int64_t k, int64_t cl,
    void *in_flat, void *out_half, char *err, size_t cap) {
    return webgpu_shape(ctx, _WGPU_SHAPE_UNPACK_HALF_BATCH, in_flat, out_half, (uint32_t)naux, (uint32_t)n,
        (uint32_t)cw, (uint32_t)k, (uint32_t)cl, 0.0f, err, cap);
}
static int webgpu_symmetrize_add_t(void *ctx, int64_t n, void *in_mat, void *out_mat, char *err, size_t cap) {
    return webgpu_shape(ctx, _WGPU_SHAPE_SYMMETRIZE_ADD_T, in_mat, out_mat, (uint32_t)n, 0, 0, 0, 0, 0.0f, err, cap);
}
static int webgpu_reduce_sum_sym(
    void *ctx, int64_t n, int64_t nchunks, int add_transpose, void *partials, void *out_mat, char *err, size_t cap) {
    return webgpu_shape(ctx, _WGPU_SHAPE_REDUCE_SUM_SYM, partials, out_mat, (uint32_t)n, (uint32_t)nchunks,
        add_transpose ? 1u : 0u, 0, 0, 0.0f, err, cap);
}
static int webgpu_reduce_sum_axis0(
    void *ctx, int64_t nbatch, int64_t nelem, float beta, void *in_batched, void *out_acc, char *err, size_t cap) {
    return webgpu_shape(ctx, _WGPU_SHAPE_REDUCE_SUM_AXIS0, in_batched, out_acc, (uint32_t)nbatch, (uint32_t)nelem, 0,
        0, 0, beta, err, cap);
}

static int webgpu_mp2_emit(void *ctx, wgpu_mp2_op kind, void *k_h, void *pij_h, void *eo_h, void *ev_h, void *o0_h,
    void *o1_h, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3, uint32_t d4, uint32_t d5, char *err, size_t cap) {
    webgpu_ctx *w = (webgpu_ctx *)ctx;
    if (wgpu_reserve(w, 14, err, cap) != GDFT_GPU_OK)
        return GDFT_GPU_BACKEND_ERR;
    wgpu_emit_hdr(w, _WGPU_OP_MP2, 13);
    w->cmd_buf[w->cmd_len++] = (uint32_t)kind;
    w->cmd_buf[w->cmd_len++] = handle_id(k_h);
    w->cmd_buf[w->cmd_len++] = handle_id(pij_h);
    w->cmd_buf[w->cmd_len++] = handle_id(eo_h);
    w->cmd_buf[w->cmd_len++] = handle_id(ev_h);
    w->cmd_buf[w->cmd_len++] = handle_id(o0_h);
    w->cmd_buf[w->cmd_len++] = handle_id(o1_h);
    w->cmd_buf[w->cmd_len++] = d0;
    w->cmd_buf[w->cmd_len++] = d1;
    w->cmd_buf[w->cmd_len++] = d2;
    w->cmd_buf[w->cmd_len++] = d3;
    w->cmd_buf[w->cmd_len++] = d4;
    w->cmd_buf[w->cmd_len++] = d5;
    return GDFT_GPU_OK;
}

static int webgpu_mp2_e2_reduce(void *ctx, int64_t nvirt, int64_t npairs, void *k_batch, void *pair_ij, void *eps_occ,
    void *eps_virt, double *out_e_os, double *out_e_ss, uint64_t *out_gpu_ns, char *err, size_t cap) {
    webgpu_ctx *w = (webgpu_ctx *)ctx;
    if (npairs <= 0) {
        if (out_e_os)
            *out_e_os = 0.0;
        if (out_e_ss)
            *out_e_ss = 0.0;
        if (out_gpu_ns)
            *out_gpu_ns = 0;
        return GDFT_GPU_OK;
    }
    int rc = webgpu_mp2_emit(ctx, _WGPU_MP2_E2_REDUCE, k_batch, pair_ij, eps_occ, eps_virt, NULL, NULL, (uint32_t)nvirt, (uint32_t)npairs,
        0, 0, 0, 0, err, cap);
    if (rc != GDFT_GPU_OK)
        return rc;
    double sc[3] = { 0, 0, 0 };
    rc = wgpu_flush_ex(w, _WGPU_SYNC_MP2, 0, 0, 0, (int)npairs, sc, err, cap);
    if (rc != GDFT_GPU_OK)
        return rc;
    if (out_e_os)
        *out_e_os = sc[1];
    if (out_e_ss)
        *out_e_ss = sc[2];
    if (out_gpu_ns)
        *out_gpu_ns = (uint64_t)(sc[0] > 0.0 ? sc[0] : 0.0);
    return GDFT_GPU_OK;
}

static int webgpu_mp2_e2_block(void *ctx, int64_t i0, int64_t bi, int64_t j0, int64_t bj, int64_t nvirt, void *k_blk,
    void *eps_occ, void *eps_virt, void *out_os, void *out_ss, int64_t pair_offset, char *err, size_t cap) {
    return webgpu_mp2_emit(ctx, _WGPU_MP2_E2_BLOCK, k_blk, NULL, eps_occ, eps_virt, out_os, out_ss, (uint32_t)i0, (uint32_t)bi,
        (uint32_t)j0, (uint32_t)bj, (uint32_t)nvirt, (uint32_t)pair_offset, err, cap);
}

static int webgpu_mp2_pair_amp(void *ctx, int64_t i0, int64_t bi, int64_t j0, int64_t bj, int64_t nvirt, void *k_blk,
    void *eps_occ, void *eps_virt, void *t_out, void *tt_out, char *err, size_t cap) {
    return webgpu_mp2_emit(ctx, _WGPU_MP2_PAIR_AMP, k_blk, NULL, eps_occ, eps_virt, t_out, tt_out, (uint32_t)i0, (uint32_t)bi,
        (uint32_t)j0, (uint32_t)bj, (uint32_t)nvirt, tt_out ? 1u : 0u, err, cap);
}

static int webgpu_mp2_pair_amp_sym(void *ctx, int64_t i0, int64_t bi, int64_t j0, int64_t bj, int64_t nocc,
    int64_t nvirt, void *k_blk, void *eps_occ, void *eps_virt, void *t_all, void *tt_all, char *err, size_t cap) {
    return webgpu_mp2_emit(ctx, _WGPU_MP2_PAIR_AMP_SYM, k_blk, NULL, eps_occ, eps_virt, t_all, tt_all, (uint32_t)i0, (uint32_t)bi,
        (uint32_t)j0, (uint32_t)bj, (uint32_t)nocc, (uint32_t)nvirt, err, cap);
}

static int webgpu_xc_rho_grad(void *ctx, int64_t n, int64_t np, int is_gga, void *phi, void *dphi_x, void *dphi_y,
    void *dphi_z, void *xmat, void *rho_out, void *grad_out, char *err, size_t cap) {
    webgpu_ctx *w = (webgpu_ctx *)ctx;
    if (wgpu_reserve(w, 11, err, cap) != GDFT_GPU_OK)
        return GDFT_GPU_BACKEND_ERR;
    wgpu_emit_hdr(w, _WGPU_OP_XC_RHO, 10);
    w->cmd_buf[w->cmd_len++] = handle_id(phi);
    w->cmd_buf[w->cmd_len++] = handle_id(dphi_x);
    w->cmd_buf[w->cmd_len++] = handle_id(dphi_y);
    w->cmd_buf[w->cmd_len++] = handle_id(dphi_z);
    w->cmd_buf[w->cmd_len++] = handle_id(xmat);
    w->cmd_buf[w->cmd_len++] = handle_id(rho_out);
    w->cmd_buf[w->cmd_len++] = handle_id(grad_out);
    w->cmd_buf[w->cmd_len++] = (uint32_t)n;
    w->cmd_buf[w->cmd_len++] = (uint32_t)np;
    w->cmd_buf[w->cmd_len++] = is_gga ? 1u : 0u;
    return GDFT_GPU_OK;
}

static int webgpu_xc_weight_phi(void *ctx, int64_t n, int64_t np, int is_gga, void *phi, void *dphi_x, void *dphi_y,
    void *dphi_z, void *w_rho, void *w_gx, void *w_gy, void *w_gz, void *wphi_out, char *err, size_t cap) {
    webgpu_ctx *w = (webgpu_ctx *)ctx;
    if (wgpu_reserve(w, 15, err, cap) != GDFT_GPU_OK)
        return GDFT_GPU_BACKEND_ERR;
    wgpu_emit_hdr(w, _WGPU_OP_XC_WPHI, 14);
    w->cmd_buf[w->cmd_len++] = (uint32_t)_WGPU_XC_WPHI_DIRECT;
    w->cmd_buf[w->cmd_len++] = handle_id(phi);
    w->cmd_buf[w->cmd_len++] = handle_id(dphi_x);
    w->cmd_buf[w->cmd_len++] = handle_id(dphi_y);
    w->cmd_buf[w->cmd_len++] = handle_id(dphi_z);
    w->cmd_buf[w->cmd_len++] = handle_id(w_rho);
    w->cmd_buf[w->cmd_len++] = handle_id(w_gx);
    w->cmd_buf[w->cmd_len++] = handle_id(w_gy);
    w->cmd_buf[w->cmd_len++] = handle_id(w_gz);
    w->cmd_buf[w->cmd_len++] = handle_id(wphi_out);
    w->cmd_buf[w->cmd_len++] = 0u;
    w->cmd_buf[w->cmd_len++] = (uint32_t)n;
    w->cmd_buf[w->cmd_len++] = (uint32_t)np;
    w->cmd_buf[w->cmd_len++] = is_gga ? 1u : 0u;
    return GDFT_GPU_OK;
}

static int webgpu_xc_weight_phi_t(void *ctx, int64_t n, int64_t np, int is_gga, void *phi, void *dphi_x, void *dphi_y,
    void *dphi_z, void *w_rho, void *w_gx, void *w_gy, void *w_gz, void *phi_t_out, void *wphi_t_out, char *err,
    size_t cap) {
    webgpu_ctx *w = (webgpu_ctx *)ctx;
    if (wgpu_reserve(w, 15, err, cap) != GDFT_GPU_OK)
        return GDFT_GPU_BACKEND_ERR;
    wgpu_emit_hdr(w, _WGPU_OP_XC_WPHI, 14);
    w->cmd_buf[w->cmd_len++] = (uint32_t)_WGPU_XC_WPHI_TRANSPOSED;
    w->cmd_buf[w->cmd_len++] = handle_id(phi);
    w->cmd_buf[w->cmd_len++] = handle_id(dphi_x);
    w->cmd_buf[w->cmd_len++] = handle_id(dphi_y);
    w->cmd_buf[w->cmd_len++] = handle_id(dphi_z);
    w->cmd_buf[w->cmd_len++] = handle_id(w_rho);
    w->cmd_buf[w->cmd_len++] = handle_id(w_gx);
    w->cmd_buf[w->cmd_len++] = handle_id(w_gy);
    w->cmd_buf[w->cmd_len++] = handle_id(w_gz);
    w->cmd_buf[w->cmd_len++] = handle_id(phi_t_out);
    w->cmd_buf[w->cmd_len++] = handle_id(wphi_t_out);
    w->cmd_buf[w->cmd_len++] = (uint32_t)n;
    w->cmd_buf[w->cmd_len++] = (uint32_t)np;
    w->cmd_buf[w->cmd_len++] = is_gga ? 1u : 0u;
    return GDFT_GPU_OK;
}

static int webgpu_td_mo_assemble(void *ctx, int64_t cnt, int64_t nocc, int64_t nvirt, float exx, int has_j, int paired,
    void *eps_occ, void *eps_virt, void *trial_x, void *j_mo, void *ka_mo, void *kb_mo, void *out_apb, void *out_amb,
    char *err, size_t cap) {
    webgpu_ctx *w = (webgpu_ctx *)ctx;
    if (wgpu_reserve(w, 16, err, cap) != GDFT_GPU_OK)
        return GDFT_GPU_BACKEND_ERR;
    wgpu_emit_hdr(w, _WGPU_OP_TD_MO, 15);
    w->cmd_buf[w->cmd_len++] = handle_id(eps_occ);
    w->cmd_buf[w->cmd_len++] = handle_id(eps_virt);
    w->cmd_buf[w->cmd_len++] = handle_id(trial_x);
    w->cmd_buf[w->cmd_len++] = handle_id(j_mo);
    w->cmd_buf[w->cmd_len++] = handle_id(ka_mo);
    w->cmd_buf[w->cmd_len++] = handle_id(kb_mo);
    w->cmd_buf[w->cmd_len++] = handle_id(out_apb);
    w->cmd_buf[w->cmd_len++] = handle_id(out_amb);
    w->cmd_buf[w->cmd_len++] = (uint32_t)cnt;
    w->cmd_buf[w->cmd_len++] = (uint32_t)nocc;
    w->cmd_buf[w->cmd_len++] = (uint32_t)nvirt;
    w->cmd_buf[w->cmd_len++] = has_j ? 1u : 0u;
    w->cmd_buf[w->cmd_len++] = paired ? 1u : 0u;
    w->cmd_buf[w->cmd_len++] = out_amb ? 1u : 0u;
    w->cmd_buf[w->cmd_len++] = f32_bits(exx);
    return GDFT_GPU_OK;
}

static int webgpu_sym_dot_rows(
    void *ctx, int64_t n, int64_t k, float alpha, void *a, void *b, void *out_mat, char *err, size_t cap) {
    webgpu_ctx *w = (webgpu_ctx *)ctx;
    if (wgpu_reserve(w, 7, err, cap) != GDFT_GPU_OK)
        return GDFT_GPU_BACKEND_ERR;
    wgpu_emit_hdr(w, _WGPU_OP_SYM_DOT, 6);
    w->cmd_buf[w->cmd_len++] = handle_id(a);
    w->cmd_buf[w->cmd_len++] = handle_id(b);
    w->cmd_buf[w->cmd_len++] = handle_id(out_mat);
    w->cmd_buf[w->cmd_len++] = (uint32_t)n;
    w->cmd_buf[w->cmd_len++] = (uint32_t)k;
    w->cmd_buf[w->cmd_len++] = f32_bits(alpha);
    return GDFT_GPU_OK;
}

static const gdft_gpu_ops WEBGPU_OPS = {
    .backend_id = GDFT_GPU_BACKEND_WEBGPU,
    .init = webgpu_init,
    .shutdown = webgpu_shutdown,
    .sync = webgpu_sync,
    .alloc = webgpu_alloc,
    .wrap_host = webgpu_wrap_host,
    .free_buf = webgpu_free_buf,
    .upload = webgpu_upload,
    .download = webgpu_download,
    .zero = webgpu_zero,
    .copy = webgpu_copy,
    .copy_offset = webgpu_copy_offset,
    .sgemm = webgpu_sgemm,
    .sgemm_offset = webgpu_sgemm_offset,
    .ssyrk = webgpu_ssyrk,
    .sgemm_strided_batched = webgpu_sgemm_strided_batched,
    .axpy = webgpu_axpy,
    .scale = webgpu_scale,
    .hadamard = webgpu_hadamard,
    .inv_sqrt = webgpu_inv_sqrt,
    .reduce_dot = webgpu_reduce_dot,
    .sym_unpack = webgpu_sym_unpack,
    .sym_pack = webgpu_sym_pack,
    .transpose_pni = webgpu_transpose_pni,
    .transpose_onv = webgpu_transpose_onv,
    .transpose_pin = webgpu_transpose_pin,
    .pack_r_batch = webgpu_pack_r_batch,
    .unpack_half_batch = webgpu_unpack_half_batch,
    .mp2_e2_reduce = webgpu_mp2_e2_reduce,
    .mp2_e2_block = webgpu_mp2_e2_block,
    .mp2_pair_amp = webgpu_mp2_pair_amp,
    .mp2_pair_amp_sym = webgpu_mp2_pair_amp_sym,
    .xc_rho_grad = webgpu_xc_rho_grad,
    .xc_weight_phi = webgpu_xc_weight_phi,
    .xc_weight_phi_t = webgpu_xc_weight_phi_t,
    .symmetrize_add_t = webgpu_symmetrize_add_t,
    .reduce_sum_sym = webgpu_reduce_sum_sym,
    .reduce_sum_axis0 = webgpu_reduce_sum_axis0,
    .td_mo_assemble = webgpu_td_mo_assemble,
    .sym_dot_rows = webgpu_sym_dot_rows,
    .graph_create = NULL,
    .graph_replay = NULL,
    .graph_destroy = NULL,
    .dgemm = NULL,
    .dsyrk = NULL,
    .dgemm_strided_batched = NULL,
};

const gdft_gpu_ops *gdft_gpu_webgpu_ops(void) { return &WEBGPU_OPS; }

int gdft_webgpu_dgemm_df64_dispatch(gdft_gpu_dev *dev, int64_t m, int64_t n, int64_t k,
    const gdft_gpu_buf *in_buf, uint32_t b_off_vec2, gdft_gpu_buf *out_buf) {
    GDFT_SPAN_STAGE(sp, "gpu", "webgpu_dgemm_df64");
    if (!dev || !dev->ctx || !in_buf || !out_buf)
        return GDFT_GPU_INVALID;
    webgpu_ctx *w = (webgpu_ctx *)dev->ctx;
    if (wgpu_reserve(w, 13, dev->err, sizeof(dev->err)) != GDFT_GPU_OK)
        return GDFT_GPU_BACKEND_ERR;
    wgpu_emit_hdr(w, _WGPU_OP_DGEMM_DF64, 12u);
    w->cmd_buf[w->cmd_len++] = handle_id(in_buf->handle);
    w->cmd_buf[w->cmd_len++] = handle_id(in_buf->handle);
    w->cmd_buf[w->cmd_len++] = handle_id(out_buf->handle);
    w->cmd_buf[w->cmd_len++] = (uint32_t)m;
    w->cmd_buf[w->cmd_len++] = (uint32_t)n;
    w->cmd_buf[w->cmd_len++] = (uint32_t)k;
    w->cmd_buf[w->cmd_len++] = (uint32_t)k;
    w->cmd_buf[w->cmd_len++] = (uint32_t)n;
    w->cmd_buf[w->cmd_len++] = (uint32_t)n;
    w->cmd_buf[w->cmd_len++] = 0u;
    w->cmd_buf[w->cmd_len++] = b_off_vec2;
    w->cmd_buf[w->cmd_len++] = 0u;
    return GDFT_GPU_OK;
}

#else
typedef int gdft_webgpu_empty_tu_t;
#endif
