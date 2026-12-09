#ifdef __APPLE__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include "gdft_metal_src.h"
#include "gdft/gdft_trc.h"
#include "priv.h"
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> p_axpy;
    id<MTLComputePipelineState> p_scale;
    id<MTLComputePipelineState> p_hadamard;
    id<MTLComputePipelineState> p_inv_sqrt;
    id<MTLComputePipelineState> p_reduce_dot;
    id<MTLComputePipelineState> p_sym_unpack;
    id<MTLComputePipelineState> p_sym_pack;
    id<MTLComputePipelineState> p_transpose_pni;
    id<MTLComputePipelineState> p_transpose_onv;
    id<MTLComputePipelineState> p_transpose_pin;
    id<MTLComputePipelineState> p_pack_r_batch;
    id<MTLComputePipelineState> p_unpack_half_batch;
    id<MTLComputePipelineState> p_mp2_e2;
    id<MTLComputePipelineState> p_mp2_e2_block;
    id<MTLComputePipelineState> p_mp2_pair_amp;
    id<MTLComputePipelineState> p_mp2_pair_amp_sym;
    id<MTLComputePipelineState> p_xc_rho_grad;
    id<MTLComputePipelineState> p_xc_weight_phi;
    id<MTLComputePipelineState> p_xc_weight_phi_t;
    id<MTLComputePipelineState> p_sym_add_t;
    id<MTLComputePipelineState> p_reduce_sum_sym;
    id<MTLComputePipelineState> p_reduce_sum_axis0;
    id<MTLComputePipelineState> p_td_mo_assemble;
    id<MTLComputePipelineState> p_sym_dot_rows;
    id<MTLComputePipelineState> p_ozaki_split_f64;
    id<MTLComputePipelineState> p_ozaki_accum_p_f64;
    id<MTLComputePipelineState> p_ozaki_accum_sym_p_f64;
    id<MTLComputePipelineState> p_ozaki_accum_kblk_f64;
    id<MTLComputePipelineState> p_ozaki_accum_sym_kblk_f64;
    id<MTLBuffer> dot_partials;
    id<MTLBuffer> mp2_os_buf;
    id<MTLBuffer> mp2_ss_buf;
    size_t mp2_cap;
    id<MTLCommandBuffer> pending_cb;
    uint32_t pending_ops;
    uint64_t acc_gpu_ns;
    struct {
        NSUInteger rows;
        NSUInteger cols;
        NSUInteger inner;
        double alpha;
        double beta;
        uint8_t trans_a;
        uint8_t trans_b;
        uint8_t valid;
        MPSMatrixMultiplication *mm;
    } mps_cache[64];
    uint32_t mps_cache_next;
} metal_ctx;

static MPSMatrixMultiplication *metal_get_mps_mm(metal_ctx *mc, BOOL trans_a, BOOL trans_b, NSUInteger rows,
    NSUInteger cols, NSUInteger inner, double alpha, double beta) {
    const uint8_t ta = trans_a ? 1u : 0u;
    const uint8_t tb = trans_b ? 1u : 0u;
    for (int i = 0; i < 64; i++) {
        if (mc->mps_cache[i].valid && mc->mps_cache[i].rows == rows && mc->mps_cache[i].cols == cols &&
            mc->mps_cache[i].inner == inner && mc->mps_cache[i].trans_a == ta && mc->mps_cache[i].trans_b == tb &&
            mc->mps_cache[i].alpha == alpha && mc->mps_cache[i].beta == beta) {
            return mc->mps_cache[i].mm;
        }
    }
    MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc] initWithDevice:mc->dev
                                                                    transposeLeft:trans_a
                                                                   transposeRight:trans_b
                                                                       resultRows:rows
                                                                    resultColumns:cols
                                                                  interiorColumns:inner
                                                                            alpha:alpha
                                                                             beta:beta];
    if (mm) {
        const uint32_t slot = mc->mps_cache_next++ & 63u;
        mc->mps_cache[slot].rows = rows;
        mc->mps_cache[slot].cols = cols;
        mc->mps_cache[slot].inner = inner;
        mc->mps_cache[slot].alpha = alpha;
        mc->mps_cache[slot].beta = beta;
        mc->mps_cache[slot].trans_a = ta;
        mc->mps_cache[slot].trans_b = tb;
        mc->mps_cache[slot].valid = 1u;
        mc->mps_cache[slot].mm = mm;
    }
    return mm;
}

static id<MTLBuffer> metal_try_wrap_nocopy(id<MTLDevice> dev, const void *ptr, size_t bytes, size_t page_sz) {
    if (!ptr || bytes == 0 || page_sz == 0)
        return nil;
    if ((((uintptr_t)ptr) & (page_sz - 1u)) != 0 || (bytes & (page_sz - 1u)) != 0)
        return nil;
    return [dev newBufferWithBytesNoCopy:(void *)ptr
                                  length:bytes
                                 options:MTLResourceStorageModeShared
                             deallocator:nil];
}

static void metal_copy_nserr(NSError *e, char *err, size_t cap) {
    if (!e)
        return;
    const char *s = [[e localizedDescription] UTF8String];
    gdft_gpu_set_err(err, cap, s ? s : "metal error");
}

static id<MTLComputePipelineState> metal_make_pipe(
    id<MTLDevice> dev, id<MTLLibrary> lib, const char *name, char *err, size_t cap) {
    NSString *ns = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = [lib newFunctionWithName:ns];
    if (!fn) {
        gdft_gpu_set_err(err, cap, name);
        return nil;
    }
    NSError *e = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
    if (!p)
        metal_copy_nserr(e, err, cap);
    return p;
}

static id<MTLCommandBuffer> metal_ensure_cb(metal_ctx *m) {
    if (!m->pending_cb) {
        m->pending_cb = [m->queue commandBuffer];
        m->pending_ops = 0;
    }
    return m->pending_cb;
}

static int metal_flush(metal_ctx *m, uint64_t *out_gpu_ns, char *err, size_t cap) {
    if (!m->pending_cb) {
        if (out_gpu_ns) {
            *out_gpu_ns = m->acc_gpu_ns;
            m->acc_gpu_ns = 0;
        }
        return GDFT_GPU_OK;
    }
    id<MTLCommandBuffer> cb = m->pending_cb;
    m->pending_cb = nil;
    m->pending_ops = 0;
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) {
        metal_copy_nserr(cb.error, err, cap);
        return GDFT_GPU_BACKEND_ERR;
    }
    /* double GPU timestamp difference from Metal CFTimeInterval */
    double dt = cb.GPUEndTime - cb.GPUStartTime;
    if (dt > 0.0)
        m->acc_gpu_ns += (uint64_t)(dt * 1.0e9);
    if (out_gpu_ns) {
        *out_gpu_ns = m->acc_gpu_ns;
        m->acc_gpu_ns = 0;
    }
    return GDFT_GPU_OK;
}

static int metal_maybe_flush(metal_ctx *m, char *err, size_t cap) {
    m->pending_ops++;
    if (m->pending_ops >= 128u)
        return metal_flush(m, NULL, err, cap);
    return GDFT_GPU_OK;
}

static void metal_shutdown(void *ctx);

int gdft_gpu_metal_available(void) {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        return d != nil ? 1 : 0;
    }
}

static int metal_init(int device_index, void **out_ctx, gdft_gpu_info *info, char *err, size_t cap) {
    (void)device_index;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            gdft_gpu_set_err(err, cap, "no Metal device available");
            return GDFT_GPU_UNAVAILABLE;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) {
            gdft_gpu_set_err(err, cap, "failed to create Metal command queue");
            return GDFT_GPU_BACKEND_ERR;
        }
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
        }
        NSString *src = [[NSString alloc] initWithBytes:GDFT_METAL_KERNEL_SRC
                                                 length:sizeof(GDFT_METAL_KERNEL_SRC) - 1
                                               encoding:NSUTF8StringEncoding];
        NSError *e = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&e];
        if (!lib) {
            metal_copy_nserr(e, err, cap);
            return GDFT_GPU_BACKEND_ERR;
        }
        metal_ctx *m = (metal_ctx *)calloc(1, sizeof(metal_ctx));
        if (!m) {
            gdft_gpu_set_err(err, cap, "out of host memory");
            return GDFT_GPU_OOM;
        }
        m->dev = dev;
        m->queue = q;
        m->lib = lib;
        m->p_axpy = metal_make_pipe(dev, lib, "gdft_axpy", err, cap);
        m->p_scale = metal_make_pipe(dev, lib, "gdft_scale", err, cap);
        m->p_hadamard = metal_make_pipe(dev, lib, "gdft_hadamard", err, cap);
        m->p_inv_sqrt = metal_make_pipe(dev, lib, "gdft_inv_sqrt", err, cap);
        m->p_reduce_dot = metal_make_pipe(dev, lib, "gdft_reduce_dot", err, cap);
        m->p_sym_unpack = metal_make_pipe(dev, lib, "gdft_sym_unpack", err, cap);
        m->p_sym_pack = metal_make_pipe(dev, lib, "gdft_sym_pack", err, cap);
        m->p_transpose_pni = metal_make_pipe(dev, lib, "gdft_transpose_pni", err, cap);
        m->p_transpose_onv = metal_make_pipe(dev, lib, "gdft_transpose_onv", err, cap);
        m->p_transpose_pin = metal_make_pipe(dev, lib, "gdft_transpose_pin", err, cap);
        m->p_pack_r_batch = metal_make_pipe(dev, lib, "gdft_pack_r_batch", err, cap);
        m->p_unpack_half_batch = metal_make_pipe(dev, lib, "gdft_unpack_half_batch", err, cap);
        m->p_mp2_e2 = metal_make_pipe(dev, lib, "gdft_mp2_e2_reduce", err, cap);
        m->p_mp2_e2_block = metal_make_pipe(dev, lib, "gdft_mp2_e2_block", err, cap);
        m->p_mp2_pair_amp = metal_make_pipe(dev, lib, "gdft_mp2_pair_amp", err, cap);
        m->p_mp2_pair_amp_sym = metal_make_pipe(dev, lib, "gdft_mp2_pair_amp_sym", err, cap);
        m->p_xc_rho_grad = metal_make_pipe(dev, lib, "gdft_xc_rho_grad", err, cap);
        m->p_xc_weight_phi = metal_make_pipe(dev, lib, "gdft_xc_weight_phi", err, cap);
        m->p_xc_weight_phi_t = metal_make_pipe(dev, lib, "gdft_xc_weight_phi_t", err, cap);
        m->p_sym_add_t = metal_make_pipe(dev, lib, "gdft_symmetrize_add_t", err, cap);
        m->p_reduce_sum_sym = metal_make_pipe(dev, lib, "gdft_reduce_sum_sym", err, cap);
        m->p_reduce_sum_axis0 = metal_make_pipe(dev, lib, "gdft_reduce_sum_axis0", err, cap);
        m->p_td_mo_assemble = metal_make_pipe(dev, lib, "gdft_td_mo_assemble", err, cap);
        m->p_sym_dot_rows = metal_make_pipe(dev, lib, "gdft_sym_dot_rows", err, cap);
        m->p_ozaki_split_f64 = metal_make_pipe(dev, lib, "gdft_ozaki_split_f64", err, cap);
        m->p_ozaki_accum_p_f64 = metal_make_pipe(dev, lib, "gdft_ozaki_accum_p_f64", err, cap);
        m->p_ozaki_accum_sym_p_f64 = metal_make_pipe(dev, lib, "gdft_ozaki_accum_sym_p_f64", err, cap);
        m->p_ozaki_accum_kblk_f64 = metal_make_pipe(dev, lib, "gdft_ozaki_accum_kblk_f64", err, cap);
        m->p_ozaki_accum_sym_kblk_f64 = metal_make_pipe(dev, lib, "gdft_ozaki_accum_sym_kblk_f64", err, cap);
        if (!m->p_axpy || !m->p_scale || !m->p_hadamard || !m->p_inv_sqrt || !m->p_reduce_dot || !m->p_sym_unpack ||
            !m->p_sym_pack || !m->p_transpose_pni || !m->p_transpose_onv || !m->p_pack_r_batch ||
            !m->p_unpack_half_batch || !m->p_mp2_e2 || !m->p_mp2_e2_block || !m->p_mp2_pair_amp ||
            !m->p_mp2_pair_amp_sym || !m->p_xc_rho_grad || !m->p_xc_weight_phi || !m->p_sym_add_t ||
            !m->p_reduce_sum_sym || !m->p_reduce_sum_axis0 || !m->p_td_mo_assemble || !m->p_sym_dot_rows ||
            !m->p_transpose_pin || !m->p_xc_weight_phi_t || !m->p_ozaki_split_f64 ||
            !m->p_ozaki_accum_p_f64 || !m->p_ozaki_accum_sym_p_f64 ||
            !m->p_ozaki_accum_kblk_f64 || !m->p_ozaki_accum_sym_kblk_f64) {
            metal_shutdown(m);
            return GDFT_GPU_BACKEND_ERR;
        }
        m->dot_partials = [dev newBufferWithLength:64 * sizeof(float) options:MTLResourceStorageModeShared];
        m->mp2_cap = 256;
        m->mp2_os_buf = [dev newBufferWithLength:m->mp2_cap * sizeof(float) options:MTLResourceStorageModeShared];
        m->mp2_ss_buf = [dev newBufferWithLength:m->mp2_cap * sizeof(float) options:MTLResourceStorageModeShared];
        if (!m->dot_partials || !m->mp2_os_buf || !m->mp2_ss_buf) {
            gdft_gpu_set_err(err, cap, "Metal scratch buffer allocation failed");
            metal_shutdown(m);
            return GDFT_GPU_OOM;
        }
        if (info) {
            memset(info, 0, sizeof(*info));
            info->backend = GDFT_GPU_BACKEND_METAL;
            info->device_index = 0;
            info->unified_memory = dev.hasUnifiedMemory ? 1 : 0;
            info->max_threads_per_group = (int)dev.maxThreadsPerThreadgroup.width;
            info->vram_bytes = (uint64_t)dev.recommendedMaxWorkingSetSize;
            info->max_buffer_bytes = (uint64_t)dev.maxBufferLength;
            info->fp16_supported = 1;
            info->simdgroup_matrix = [dev supportsFamily:MTLGPUFamilyApple7] ? 1 : 0;
            info->mps_supported = MPSSupportsMTLDevice(dev) ? 1 : 0;
            const char *nm = dev.name.UTF8String;
            if (nm) {
                size_t k = 0;
                for (; k + 1 < sizeof(info->name) && nm[k]; k++)
                    info->name[k] = nm[k];
                info->name[k] = '\0';
            }
            /* Conservative Apple Silicon GPU core & FP32 estimate from working set / family */
            info->compute_units = [dev supportsFamily:MTLGPUFamilyApple7] ? 16 : 8;
            info->peak_fp32_gflops = (float)info->compute_units * 320.0f;
            info->peak_fp16_gflops = info->peak_fp32_gflops * 2.0f;
        }
        *out_ctx = m;
        return GDFT_GPU_OK;
    }
}

static void metal_shutdown(void *ctx) {
    if (!ctx)
        return;
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        if (m->pending_cb) {
            [m->pending_cb commit];
            [m->pending_cb waitUntilCompleted];
            m->pending_cb = nil;
        }
        for (int i = 0; i < 64; i++) {
            m->mps_cache[i].mm = nil;
            m->mps_cache[i].valid = 0u;
        }
        m->dot_partials = nil;
        m->mp2_os_buf = nil;
        m->mp2_ss_buf = nil;
        m->p_axpy = nil;
        m->p_scale = nil;
        m->p_hadamard = nil;
        m->p_inv_sqrt = nil;
        m->p_reduce_dot = nil;
        m->p_sym_unpack = nil;
        m->p_sym_pack = nil;
        m->p_transpose_pni = nil;
        m->p_mp2_e2 = nil;
        m->p_xc_rho_grad = nil;
        m->p_xc_weight_phi = nil;
        m->p_transpose_onv = nil;
        m->p_transpose_pin = nil;
        m->p_xc_weight_phi_t = nil;
        m->p_pack_r_batch = nil;
        m->p_unpack_half_batch = nil;
        m->p_mp2_e2_block = nil;
        m->p_mp2_pair_amp = nil;
        m->p_mp2_pair_amp_sym = nil;
        m->p_sym_add_t = nil;
        m->p_reduce_sum_sym = nil;
        m->p_reduce_sum_axis0 = nil;
        m->p_td_mo_assemble = nil;
        m->p_sym_dot_rows = nil;
        m->p_ozaki_split_f64 = nil;
        m->p_ozaki_accum_p_f64 = nil;
        m->p_ozaki_accum_sym_p_f64 = nil;
        m->p_ozaki_accum_kblk_f64 = nil;
        m->p_ozaki_accum_sym_kblk_f64 = nil;
        m->lib = nil;
        m->queue = nil;
        m->dev = nil;
        free(m);
    }
}

static int metal_sync(void *ctx, uint64_t *out_gpu_ns, char *err, size_t cap) {
    @autoreleasepool {
        return metal_flush((metal_ctx *)ctx, out_gpu_ns, err, cap);
    }
}

static int metal_alloc(
    void *ctx, size_t bytes, void **out_handle, void **out_host_ptr, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        size_t sz = bytes > 0 ? bytes : 16;
        if (sz > (size_t)m->dev.maxBufferLength) {
            gdft_gpu_set_err(err, cap, "allocation exceeds Metal maxBufferLength");
            return GDFT_GPU_OOM;
        }
        id<MTLBuffer> buf = [m->dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
        if (!buf) {
            gdft_gpu_set_err(err, cap, "Metal newBufferWithLength failed");
            return GDFT_GPU_OOM;
        }
        *out_host_ptr = [buf contents];
        *out_handle = (__bridge_retained void *)buf;
        return GDFT_GPU_OK;
    }
}

static int metal_wrap_host(
    void *ctx, void *host_ptr, size_t bytes, void **out_handle, void **out_mapped_ptr, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        if (!host_ptr || bytes == 0) {
            gdft_gpu_set_err(err, cap, "invalid host pointer or size");
            return GDFT_GPU_INVALID;
        }
        size_t ps = (size_t)getpagesize();
        id<MTLBuffer> buf = nil;
        if (((uintptr_t)host_ptr % ps) == 0 && (bytes % ps) == 0) {
            buf = [m->dev newBufferWithBytesNoCopy:host_ptr
                                            length:bytes
                                           options:MTLResourceStorageModeShared
                                       deallocator:nil];
        }
        if (!buf) {
            buf = [m->dev newBufferWithBytes:host_ptr length:bytes options:MTLResourceStorageModeShared];
        }
        if (!buf) {
            gdft_gpu_set_err(err, cap, "Metal wrap_host failed");
            return GDFT_GPU_OOM;
        }
        *out_mapped_ptr = [buf contents];
        *out_handle = (__bridge_retained void *)buf;
        return GDFT_GPU_OK;
    }
}

static void metal_free_buf(void *ctx, void *handle) {
    (void)ctx;
    if (!handle)
        return;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)handle;
        (void)buf;
    }
}

static int metal_upload(void *ctx, void *dst_handle, const void *src, size_t bytes, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        int rc = metal_flush(m, NULL, err, cap);
        if (rc != GDFT_GPU_OK)
            return rc;
        id<MTLBuffer> dst = (__bridge id<MTLBuffer>)dst_handle;
        void *p = [dst contents];
        if (p != src && bytes > 0)
            memcpy(p, src, bytes);
        return GDFT_GPU_OK;
    }
}

static int metal_download(
    void *ctx, void *dst, void *src_handle, size_t bytes, uint64_t *out_gpu_ns, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        int rc = metal_flush(m, out_gpu_ns, err, cap);
        if (rc != GDFT_GPU_OK)
            return rc;
        id<MTLBuffer> src = (__bridge id<MTLBuffer>)src_handle;
        const void *p = [src contents];
        if (dst != p && bytes > 0)
            memcpy(dst, p, bytes);
        return GDFT_GPU_OK;
    }
}

static int metal_zero(void *ctx, void *handle, size_t bytes, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        if (bytes == 0)
            return GDFT_GPU_OK;
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)handle;
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit fillBuffer:buf range:NSMakeRange(0, bytes) value:0];
        [blit endEncoding];
        return metal_maybe_flush(m, err, cap);
    }
}

static int metal_copy_offset(void *ctx, void *dst_handle, size_t dst_off, void *src_handle, size_t src_off,
    size_t bytes, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        if (bytes == 0)
            return GDFT_GPU_OK;
        id<MTLBuffer> dst = (__bridge id<MTLBuffer>)dst_handle;
        id<MTLBuffer> src = (__bridge id<MTLBuffer>)src_handle;
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:src sourceOffset:src_off toBuffer:dst destinationOffset:dst_off size:bytes];
        [blit endEncoding];
        return metal_maybe_flush(m, err, cap);
    }
}

static int metal_copy(void *ctx, void *dst_handle, void *src_handle, size_t bytes, char *err, size_t cap) {
    return metal_copy_offset(ctx, dst_handle, 0, src_handle, 0, bytes, err, cap);
}

static int metal_sgemm_offset(void *ctx, int trans_a, int trans_b, int64_t m_dim, int64_t n_dim, int64_t k_dim,
    float alpha, void *a_h, size_t a_off, int64_t lda, void *b_h, size_t b_off, int64_t ldb, float beta, void *c_h,
    size_t c_off, int64_t ldc, char *err, size_t cap);

static int metal_sgemm(void *ctx, int trans_a, int trans_b, int64_t m_dim, int64_t n_dim, int64_t k_dim, float alpha,
    void *a_h, int64_t lda, void *b_h, int64_t ldb, float beta, void *c_h, int64_t ldc, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a_h;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_h;
        id<MTLBuffer> bc = (__bridge id<MTLBuffer>)c_h;
        if (n_dim == 1 && !trans_b && ldb == 1 && ldc == 1) {
            NSUInteger a_rows = (NSUInteger)(trans_a ? k_dim : m_dim);
            NSUInteger a_cols = (NSUInteger)(trans_a ? m_dim : k_dim);
            MPSMatrixDescriptor *da = [MPSMatrixDescriptor matrixDescriptorWithRows:a_rows
                                                                            columns:a_cols
                                                                           rowBytes:(NSUInteger)lda * sizeof(float)
                                                                           dataType:MPSDataTypeFloat32];
            MPSVectorDescriptor *dx = [MPSVectorDescriptor vectorDescriptorWithLength:(NSUInteger)k_dim
                                                                             dataType:MPSDataTypeFloat32];
            MPSVectorDescriptor *dy = [MPSVectorDescriptor vectorDescriptorWithLength:(NSUInteger)m_dim
                                                                             dataType:MPSDataTypeFloat32];
            MPSMatrix *ma = [[MPSMatrix alloc] initWithBuffer:ba descriptor:da];
            MPSVector *vx = [[MPSVector alloc] initWithBuffer:bb descriptor:dx];
            MPSVector *vy = [[MPSVector alloc] initWithBuffer:bc descriptor:dy];
            /* double API parameters required by MPSMatrixVectorMultiplication */
            MPSMatrixVectorMultiplication *mv =
                [[MPSMatrixVectorMultiplication alloc] initWithDevice:m->dev
                                                            transpose:(trans_a ? YES : NO)
                                                                 rows:(NSUInteger)m_dim
                                                              columns:(NSUInteger)k_dim
                                                                alpha:(double)alpha
                                                                 beta:(double)beta];
            id<MTLCommandBuffer> cb = metal_ensure_cb(m);
            [mv encodeToCommandBuffer:cb inputMatrix:ma inputVector:vx resultVector:vy];
            return metal_maybe_flush(m, err, cap);
        }
        if (m_dim == 1 && !trans_a) {
            /* y^T = alpha * x^T * op(B) + beta * y^T  <=>  y = alpha * op(B)^T * x + beta * y */
            NSUInteger b_rows = (NSUInteger)(trans_b ? n_dim : k_dim);
            NSUInteger b_cols = (NSUInteger)(trans_b ? k_dim : n_dim);
            MPSMatrixDescriptor *db = [MPSMatrixDescriptor matrixDescriptorWithRows:b_rows
                                                                            columns:b_cols
                                                                           rowBytes:(NSUInteger)ldb * sizeof(float)
                                                                           dataType:MPSDataTypeFloat32];
            MPSVectorDescriptor *dx = [MPSVectorDescriptor vectorDescriptorWithLength:(NSUInteger)k_dim
                                                                             dataType:MPSDataTypeFloat32];
            MPSVectorDescriptor *dy = [MPSVectorDescriptor vectorDescriptorWithLength:(NSUInteger)n_dim
                                                                             dataType:MPSDataTypeFloat32];
            MPSMatrix *mb = [[MPSMatrix alloc] initWithBuffer:bb descriptor:db];
            MPSVector *vx = [[MPSVector alloc] initWithBuffer:ba descriptor:dx];
            MPSVector *vy = [[MPSVector alloc] initWithBuffer:bc descriptor:dy];
            /* double API parameters required by MPSMatrixVectorMultiplication */
            MPSMatrixVectorMultiplication *mv =
                [[MPSMatrixVectorMultiplication alloc] initWithDevice:m->dev
                                                            transpose:(trans_b ? NO : YES)
                                                                 rows:(NSUInteger)n_dim
                                                              columns:(NSUInteger)k_dim
                                                                alpha:(double)alpha
                                                                 beta:(double)beta];
            id<MTLCommandBuffer> cb = metal_ensure_cb(m);
            [mv encodeToCommandBuffer:cb inputMatrix:mb inputVector:vx resultVector:vy];
            return metal_maybe_flush(m, err, cap);
        }
    }
    return metal_sgemm_offset(ctx, trans_a, trans_b, m_dim, n_dim, k_dim, alpha, a_h, 0, lda, b_h, 0, ldb, beta, c_h, 0,
        ldc, err, cap);
}

static int metal_sgemm_offset(void *ctx, int trans_a, int trans_b, int64_t m_dim, int64_t n_dim, int64_t k_dim,
    float alpha, void *a_h, size_t a_off, int64_t lda, void *b_h, size_t b_off, int64_t ldb, float beta, void *c_h,
    size_t c_off, int64_t ldc, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a_h;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_h;
        id<MTLBuffer> bc = (__bridge id<MTLBuffer>)c_h;
        NSUInteger a_rows = (NSUInteger)(trans_a ? k_dim : m_dim);
        NSUInteger a_cols = (NSUInteger)(trans_a ? m_dim : k_dim);
        NSUInteger b_rows = (NSUInteger)(trans_b ? n_dim : k_dim);
        NSUInteger b_cols = (NSUInteger)(trans_b ? k_dim : n_dim);
        MPSMatrixDescriptor *da = [MPSMatrixDescriptor matrixDescriptorWithRows:a_rows
                                                                        columns:a_cols
                                                                       rowBytes:(NSUInteger)lda * sizeof(float)
                                                                       dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *db = [MPSMatrixDescriptor matrixDescriptorWithRows:b_rows
                                                                        columns:b_cols
                                                                       rowBytes:(NSUInteger)ldb * sizeof(float)
                                                                       dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *dc = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)m_dim
                                                                        columns:(NSUInteger)n_dim
                                                                       rowBytes:(NSUInteger)ldc * sizeof(float)
                                                                       dataType:MPSDataTypeFloat32];
        MPSMatrix *ma = [[MPSMatrix alloc] initWithBuffer:ba offset:(NSUInteger)a_off descriptor:da];
        MPSMatrix *mb = [[MPSMatrix alloc] initWithBuffer:bb offset:(NSUInteger)b_off descriptor:db];
        MPSMatrix *mc = [[MPSMatrix alloc] initWithBuffer:bc offset:(NSUInteger)c_off descriptor:dc];
        MPSMatrixMultiplication *mm = metal_get_mps_mm(m, trans_a ? YES : NO, trans_b ? YES : NO,
            (NSUInteger)m_dim, (NSUInteger)n_dim, (NSUInteger)k_dim, (double)alpha, (double)beta);
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        [mm encodeToCommandBuffer:cb leftMatrix:ma rightMatrix:mb resultMatrix:mc];
        return metal_maybe_flush(m, err, cap);
    }
}

static int metal_ssyrk(void *ctx, int uplo_lower, int trans, int64_t n_dim, int64_t k_dim, float alpha, void *a_h,
    int64_t lda, float beta, void *c_h, int64_t ldc, char *err, size_t cap) {
    (void)uplo_lower;
    return metal_sgemm(ctx, trans ? 1 : 0, trans ? 0 : 1, n_dim, n_dim, k_dim, alpha, a_h, lda, a_h, lda, beta, c_h,
        ldc, err, cap);
}

static int metal_sgemm_strided_batched(void *ctx, int trans_a, int trans_b, int64_t m_dim, int64_t n_dim,
    int64_t k_dim, float alpha, void *a_h, int64_t lda, int64_t stride_a, void *b_h, int64_t ldb, int64_t stride_b,
    float beta, void *c_h, int64_t ldc, int64_t stride_c, int64_t batch_count, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        if (batch_count <= 0)
            return GDFT_GPU_OK;
        id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a_h;
        id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_h;
        id<MTLBuffer> bc = (__bridge id<MTLBuffer>)c_h;
        NSUInteger a_rows = (NSUInteger)(trans_a ? k_dim : m_dim);
        NSUInteger a_cols = (NSUInteger)(trans_a ? m_dim : k_dim);
        NSUInteger b_rows = (NSUInteger)(trans_b ? n_dim : k_dim);
        NSUInteger b_cols = (NSUInteger)(trans_b ? k_dim : n_dim);
        size_t min_a = (size_t)a_rows * (size_t)lda;
        size_t min_b = (size_t)b_rows * (size_t)ldb;
        size_t min_c = (size_t)m_dim * (size_t)ldc;
        MPSMatrixMultiplication *mm = metal_get_mps_mm(m, trans_a ? YES : NO, trans_b ? YES : NO,
            (NSUInteger)m_dim, (NSUInteger)n_dim, (NSUInteger)k_dim, (double)alpha, (double)beta);
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        if (batch_count > 1 && (size_t)stride_a >= min_a && (size_t)stride_b >= min_b && (size_t)stride_c >= min_c) {
            MPSMatrixDescriptor *da = [MPSMatrixDescriptor matrixDescriptorWithRows:a_rows
                                                                            columns:a_cols
                                                                           matrices:(NSUInteger)batch_count
                                                                           rowBytes:(NSUInteger)lda * sizeof(float)
                                                                        matrixBytes:(NSUInteger)stride_a * sizeof(float)
                                                                           dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor *db = [MPSMatrixDescriptor matrixDescriptorWithRows:b_rows
                                                                            columns:b_cols
                                                                           matrices:(NSUInteger)batch_count
                                                                           rowBytes:(NSUInteger)ldb * sizeof(float)
                                                                        matrixBytes:(NSUInteger)stride_b * sizeof(float)
                                                                           dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor *dc = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)m_dim
                                                                            columns:(NSUInteger)n_dim
                                                                           matrices:(NSUInteger)batch_count
                                                                           rowBytes:(NSUInteger)ldc * sizeof(float)
                                                                        matrixBytes:(NSUInteger)stride_c * sizeof(float)
                                                                           dataType:MPSDataTypeFloat32];
            MPSMatrix *ma = [[MPSMatrix alloc] initWithBuffer:ba descriptor:da];
            MPSMatrix *mb = [[MPSMatrix alloc] initWithBuffer:bb descriptor:db];
            MPSMatrix *mc = [[MPSMatrix alloc] initWithBuffer:bc descriptor:dc];
            [mm encodeToCommandBuffer:cb leftMatrix:ma rightMatrix:mb resultMatrix:mc];
        } else {
            MPSMatrixDescriptor *da = [MPSMatrixDescriptor matrixDescriptorWithRows:a_rows
                                                                            columns:a_cols
                                                                           rowBytes:(NSUInteger)lda * sizeof(float)
                                                                           dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor *db = [MPSMatrixDescriptor matrixDescriptorWithRows:b_rows
                                                                            columns:b_cols
                                                                           rowBytes:(NSUInteger)ldb * sizeof(float)
                                                                           dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor *dc = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)m_dim
                                                                            columns:(NSUInteger)n_dim
                                                                           rowBytes:(NSUInteger)ldc * sizeof(float)
                                                                           dataType:MPSDataTypeFloat32];
            for (int64_t bi = 0; bi < batch_count; bi++) {
                MPSMatrix *ma = [[MPSMatrix alloc] initWithBuffer:ba
                                                           offset:(NSUInteger)(bi * stride_a) * sizeof(float)
                                                       descriptor:da];
                MPSMatrix *mb = [[MPSMatrix alloc] initWithBuffer:bb
                                                           offset:(NSUInteger)(bi * stride_b) * sizeof(float)
                                                       descriptor:db];
                MPSMatrix *mc = [[MPSMatrix alloc] initWithBuffer:bc
                                                           offset:(NSUInteger)(bi * stride_c) * sizeof(float)
                                                       descriptor:dc];
                [mm encodeToCommandBuffer:cb leftMatrix:ma rightMatrix:mb resultMatrix:mc];
            }
        }
        return metal_maybe_flush(m, err, cap);
    }
}

static int metal_axpy(void *ctx, int64_t n, float alpha, void *x_h, void *y_h, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        uint32_t nu = (uint32_t)n;
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m->p_axpy];
        [enc setBuffer:(__bridge id<MTLBuffer>)x_h offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)y_h offset:0 atIndex:1];
        [enc setBytes:&alpha length:sizeof(float) atIndex:2];
        [enc setBytes:&nu length:sizeof(uint32_t) atIndex:3];
        NSUInteger tg = 256;
        [enc dispatchThreads:MTLSizeMake(nu, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        return metal_maybe_flush(m, err, cap);
    }
}

static int metal_scale(void *ctx, int64_t n, float alpha, void *x_h, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        uint32_t nu = (uint32_t)n;
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m->p_scale];
        [enc setBuffer:(__bridge id<MTLBuffer>)x_h offset:0 atIndex:0];
        [enc setBytes:&alpha length:sizeof(float) atIndex:1];
        [enc setBytes:&nu length:sizeof(uint32_t) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(nu, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return metal_maybe_flush(m, err, cap);
    }
}

static int metal_hadamard(void *ctx, int64_t n, void *a_h, void *b_h, void *c_h, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        uint32_t nu = (uint32_t)n;
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m->p_hadamard];
        [enc setBuffer:(__bridge id<MTLBuffer>)a_h offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)b_h offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)c_h offset:0 atIndex:2];
        [enc setBytes:&nu length:sizeof(uint32_t) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(nu, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return metal_maybe_flush(m, err, cap);
    }
}

static int metal_inv_sqrt(void *ctx, int64_t n, void *x_h, void *y_h, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        uint32_t nu = (uint32_t)n;
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m->p_inv_sqrt];
        [enc setBuffer:(__bridge id<MTLBuffer>)x_h offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)y_h offset:0 atIndex:1];
        [enc setBytes:&nu length:sizeof(uint32_t) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(nu, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return metal_maybe_flush(m, err, cap);
    }
}

static int metal_reduce_dot(
    void *ctx, int64_t n, void *x_h, void *y_h, float *out_dot, uint64_t *out_gpu_ns, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        uint32_t nu = (uint32_t)n;
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m->p_reduce_dot];
        [enc setBuffer:(__bridge id<MTLBuffer>)x_h offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)y_h offset:0 atIndex:1];
        [enc setBuffer:m->dot_partials offset:0 atIndex:2];
        [enc setBytes:&nu length:sizeof(uint32_t) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        int rc = metal_flush(m, out_gpu_ns, err, cap);
        if (rc != GDFT_GPU_OK)
            return rc;
        const float *parts = (const float *)[m->dot_partials contents];
        float sum = 0.0f;
        for (int i = 0; i < 64; i++)
            sum += parts[i];
        *out_dot = sum;
        return GDFT_GPU_OK;
    }
}

static int metal_sym_unpack(
    void *ctx, int64_t n, int64_t nbatch, void *packed_h, void *full_h, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        uint32_t nu = (uint32_t)n, nb = (uint32_t)nbatch;
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m->p_sym_unpack];
        [enc setBuffer:(__bridge id<MTLBuffer>)packed_h offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)full_h offset:0 atIndex:1];
        [enc setBytes:&nu length:sizeof(uint32_t) atIndex:2];
        [enc setBytes:&nb length:sizeof(uint32_t) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(nu, nu, nb) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];
        return metal_maybe_flush(m, err, cap);
    }
}

static int metal_sym_pack(
    void *ctx, int64_t n, int64_t nbatch, void *full_h, void *packed_h, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        uint32_t nu = (uint32_t)n, nb = (uint32_t)nbatch;
        uint32_t tri = (nu * (nu + 1u)) >> 1u;
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m->p_sym_pack];
        [enc setBuffer:(__bridge id<MTLBuffer>)full_h offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)packed_h offset:0 atIndex:1];
        [enc setBytes:&nu length:sizeof(uint32_t) atIndex:2];
        [enc setBytes:&nb length:sizeof(uint32_t) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(tri, nb, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return metal_maybe_flush(m, err, cap);
    }
}

static int metal_transpose_pni(
    void *ctx, int64_t naux, int64_t n, int64_t nocc, void *in_h, void *out_h, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        uint32_t na = (uint32_t)naux, nn = (uint32_t)n, no = (uint32_t)nocc;
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m->p_transpose_pni];
        [enc setBuffer:(__bridge id<MTLBuffer>)in_h offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_h offset:0 atIndex:1];
        [enc setBytes:&na length:sizeof(uint32_t) atIndex:2];
        [enc setBytes:&nn length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&no length:sizeof(uint32_t) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(no, nn, na) threadsPerThreadgroup:MTLSizeMake(8, 16, 2)];
        [enc endEncoding];
        return metal_maybe_flush(m, err, cap);
    }
}

static int metal_mp2_e2_reduce(void *ctx, int64_t nvirt, int64_t npairs, void *k_batch_h, void *pair_ij_h,
    void *eps_occ_h, void *eps_virt_h, double *out_e_os, double *out_e_ss, uint64_t *out_gpu_ns, char *err,
    size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        if ((size_t)npairs > m->mp2_cap) {
            size_t nc = (size_t)npairs;
            id<MTLBuffer> new_os = [m->dev newBufferWithLength:nc * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> new_ss = [m->dev newBufferWithLength:nc * sizeof(float) options:MTLResourceStorageModeShared];
            if (!new_os || !new_ss) {
                gdft_gpu_set_err(err, cap, "Metal MP2 reduction buffer allocation failed");
                return GDFT_GPU_OOM;
            }
            m->mp2_os_buf = new_os;
            m->mp2_ss_buf = new_ss;
            m->mp2_cap = nc;
        }
        uint32_t nv = (uint32_t)nvirt, np = (uint32_t)npairs;
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m->p_mp2_e2];
        [enc setBuffer:(__bridge id<MTLBuffer>)k_batch_h offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)pair_ij_h offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)eps_occ_h offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)eps_virt_h offset:0 atIndex:3];
        [enc setBuffer:m->mp2_os_buf offset:0 atIndex:4];
        [enc setBuffer:m->mp2_ss_buf offset:0 atIndex:5];
        [enc setBytes:&nv length:sizeof(uint32_t) atIndex:6];
        [enc setBytes:&np length:sizeof(uint32_t) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(np, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        int rc = metal_flush(m, out_gpu_ns, err, cap);
        if (rc != GDFT_GPU_OK)
            return rc;
        const float *os_p = (const float *)[m->mp2_os_buf contents];
        const float *ss_p = (const float *)[m->mp2_ss_buf contents];
        /* double API energy accumulator matching src/drv/mp2/mp2.c */
        double sos = 0.0, sss = 0.0;
        for (int64_t p = 0; p < npairs; p++) {
            sos += (double)os_p[p];
            sss += (double)ss_p[p];
        }
        *out_e_os = sos;
        *out_e_ss = sss;
        return GDFT_GPU_OK;
    }
}

static int metal_xc_rho_grad(void *ctx, int64_t n, int64_t np, int is_gga, void *phi_h, void *dx_h, void *dy_h,
    void *dz_h, void *xmat_h, void *rho_h, void *grad_h, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        uint32_t nu = (uint32_t)n, npu = (uint32_t)np, gga = is_gga ? 1u : 0u;
        id<MTLBuffer> phi = (__bridge id<MTLBuffer>)phi_h;
        id<MTLBuffer> rho = (__bridge id<MTLBuffer>)rho_h;
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m->p_xc_rho_grad];
        [enc setBuffer:phi offset:0 atIndex:0];
        [enc setBuffer:(dx_h ? (__bridge id<MTLBuffer>)dx_h : phi) offset:0 atIndex:1];
        [enc setBuffer:(dy_h ? (__bridge id<MTLBuffer>)dy_h : phi) offset:0 atIndex:2];
        [enc setBuffer:(dz_h ? (__bridge id<MTLBuffer>)dz_h : phi) offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)xmat_h offset:0 atIndex:4];
        [enc setBuffer:rho offset:0 atIndex:5];
        [enc setBuffer:(grad_h ? (__bridge id<MTLBuffer>)grad_h : rho) offset:0 atIndex:6];
        [enc setBytes:&nu length:sizeof(uint32_t) atIndex:7];
        [enc setBytes:&npu length:sizeof(uint32_t) atIndex:8];
        [enc setBytes:&gga length:sizeof(uint32_t) atIndex:9];
        uint32_t g_np = ((npu & 3u) == 0u) ? (npu >> 2u) : npu;
        [enc dispatchThreads:MTLSizeMake(g_np, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return metal_maybe_flush(m, err, cap);
    }
}

static int metal_xc_weight_phi(void *ctx, int64_t n, int64_t np, int is_gga, void *phi_h, void *dx_h, void *dy_h,
    void *dz_h, void *wr_h, void *wgx_h, void *wgy_h, void *wgz_h, void *out_h, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        uint32_t nu = (uint32_t)n, npu = (uint32_t)np, gga = is_gga ? 1u : 0u;
        id<MTLBuffer> phi = (__bridge id<MTLBuffer>)phi_h;
        id<MTLBuffer> wr = (__bridge id<MTLBuffer>)wr_h;
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m->p_xc_weight_phi];
        [enc setBuffer:phi offset:0 atIndex:0];
        [enc setBuffer:(dx_h ? (__bridge id<MTLBuffer>)dx_h : phi) offset:0 atIndex:1];
        [enc setBuffer:(dy_h ? (__bridge id<MTLBuffer>)dy_h : phi) offset:0 atIndex:2];
        [enc setBuffer:(dz_h ? (__bridge id<MTLBuffer>)dz_h : phi) offset:0 atIndex:3];
        [enc setBuffer:wr offset:0 atIndex:4];
        [enc setBuffer:(wgx_h ? (__bridge id<MTLBuffer>)wgx_h : wr) offset:0 atIndex:5];
        [enc setBuffer:(wgy_h ? (__bridge id<MTLBuffer>)wgy_h : wr) offset:0 atIndex:6];
        [enc setBuffer:(wgz_h ? (__bridge id<MTLBuffer>)wgz_h : wr) offset:0 atIndex:7];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_h offset:0 atIndex:8];
        [enc setBytes:&nu length:sizeof(uint32_t) atIndex:9];
        [enc setBytes:&npu length:sizeof(uint32_t) atIndex:10];
        [enc setBytes:&gga length:sizeof(uint32_t) atIndex:11];
        uint32_t g_np = ((npu & 3u) == 0u) ? (npu >> 2u) : npu;
        [enc dispatchThreads:MTLSizeMake(g_np, nu, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        [enc endEncoding];
        return metal_maybe_flush(m, err, cap);
    }
}

static int metal_symmetrize_add_t(void *ctx, int64_t n, void *in_h, void *out_h, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        uint32_t nu = (uint32_t)n;
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m->p_sym_add_t];
        [enc setBuffer:(__bridge id<MTLBuffer>)in_h offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_h offset:0 atIndex:1];
        [enc setBytes:&nu length:sizeof(uint32_t) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(nu, nu, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];
        return metal_maybe_flush(m, err, cap);
    }
}

static int metal_transpose_onv(
    void *ctx, int64_t nocc, int64_t naux, int64_t nvirt, void *in_h, void *out_h, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        uint32_t no = (uint32_t)nocc, na = (uint32_t)naux, nv = (uint32_t)nvirt;
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m->p_transpose_onv];
        [enc setBuffer:(__bridge id<MTLBuffer>)in_h offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_h offset:0 atIndex:1];
        [enc setBytes:&no length:sizeof(uint32_t) atIndex:2];
        [enc setBytes:&na length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&nv length:sizeof(uint32_t) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(na, nv, no) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];
        return metal_maybe_flush(m, err, cap);
    }
}

static int metal_pack_r_batch(
    void *ctx, int64_t cnt, int64_t n, int64_t k, void *in_h, void *out_h, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        uint32_t cu = (uint32_t)cnt, nu = (uint32_t)n, ku = (uint32_t)k;
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m->p_pack_r_batch];
        [enc setBuffer:(__bridge id<MTLBuffer>)in_h offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_h offset:0 atIndex:1];
        [enc setBytes:&cu length:sizeof(uint32_t) atIndex:2];
        [enc setBytes:&nu length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&ku length:sizeof(uint32_t) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(ku, cu, nu) threadsPerThreadgroup:MTLSizeMake(16, 4, 4)];
        [enc endEncoding];
        return metal_maybe_flush(m, err, cap);
    }
}

static int metal_unpack_half_batch(void *ctx, int64_t naux, int64_t n, int64_t cw, int64_t k, int64_t cl, void *in_h,
    void *out_h, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        uint32_t na = (uint32_t)naux, nu = (uint32_t)n, cwu = (uint32_t)cw, ku = (uint32_t)k, clu = (uint32_t)cl;
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m->p_unpack_half_batch];
        [enc setBuffer:(__bridge id<MTLBuffer>)in_h offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_h offset:0 atIndex:1];
        [enc setBytes:&na length:sizeof(uint32_t) atIndex:2];
        [enc setBytes:&nu length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&cwu length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&ku length:sizeof(uint32_t) atIndex:5];
        [enc setBytes:&clu length:sizeof(uint32_t) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(ku, na, nu) threadsPerThreadgroup:MTLSizeMake(16, 8, 2)];
        [enc endEncoding];
        return metal_maybe_flush(m, err, cap);
    }
}

static int metal_mp2_e2_block(void *ctx, int64_t i0, int64_t bi, int64_t j0, int64_t bj, int64_t nvirt, void *k_h,
    void *eo_h, void *ev_h, void *os_h, void *ss_h, int64_t pair_offset, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        uint32_t i0u = (uint32_t)i0, biu = (uint32_t)bi, j0u = (uint32_t)j0, bju = (uint32_t)bj;
        uint32_t nvu = (uint32_t)nvirt, pou = (uint32_t)pair_offset;
        NSUInteger ntg = (NSUInteger)((i0 == j0) ? (bi * (bi + 1) / 2) : (bi * bj));
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m->p_mp2_e2_block];
        [enc setBuffer:(__bridge id<MTLBuffer>)k_h offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)eo_h offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)ev_h offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)os_h offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)ss_h offset:0 atIndex:4];
        [enc setBytes:&i0u length:sizeof(uint32_t) atIndex:5];
        [enc setBytes:&biu length:sizeof(uint32_t) atIndex:6];
        [enc setBytes:&j0u length:sizeof(uint32_t) atIndex:7];
        [enc setBytes:&bju length:sizeof(uint32_t) atIndex:8];
        [enc setBytes:&nvu length:sizeof(uint32_t) atIndex:9];
        [enc setBytes:&pou length:sizeof(uint32_t) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return metal_maybe_flush(m, err, cap);
    }
}

static int metal_mp2_pair_amp(void *ctx, int64_t i0, int64_t bi, int64_t j0, int64_t bj, int64_t nvirt, void *k_h,
    void *eo_h, void *ev_h, void *t_h, void *tt_h, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        uint32_t i0u = (uint32_t)i0, biu = (uint32_t)bi, j0u = (uint32_t)j0, bju = (uint32_t)bj;
        uint32_t nvu = (uint32_t)nvirt, htt = tt_h ? 1u : 0u;
        id<MTLBuffer> tb = (__bridge id<MTLBuffer>)t_h;
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m->p_mp2_pair_amp];
        [enc setBuffer:(__bridge id<MTLBuffer>)k_h offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)eo_h offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)ev_h offset:0 atIndex:2];
        [enc setBuffer:tb offset:0 atIndex:3];
        [enc setBuffer:(tt_h ? (__bridge id<MTLBuffer>)tt_h : tb) offset:0 atIndex:4];
        [enc setBytes:&i0u length:sizeof(uint32_t) atIndex:5];
        [enc setBytes:&biu length:sizeof(uint32_t) atIndex:6];
        [enc setBytes:&j0u length:sizeof(uint32_t) atIndex:7];
        [enc setBytes:&bju length:sizeof(uint32_t) atIndex:8];
        [enc setBytes:&nvu length:sizeof(uint32_t) atIndex:9];
        [enc setBytes:&htt length:sizeof(uint32_t) atIndex:10];
        [enc dispatchThreads:MTLSizeMake(nvu, nvu, biu * bju) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];
        return metal_maybe_flush(m, err, cap);
    }
}

static int metal_reduce_sum_sym(
    void *ctx, int64_t n, int64_t nchunks, int add_transpose, void *partials_h, void *out_h, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        uint32_t nu = (uint32_t)n, nc = (uint32_t)nchunks, at = add_transpose ? 1u : 0u;
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m->p_reduce_sum_sym];
        [enc setBuffer:(__bridge id<MTLBuffer>)partials_h offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_h offset:0 atIndex:1];
        [enc setBytes:&nu length:sizeof(uint32_t) atIndex:2];
        [enc setBytes:&nc length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&at length:sizeof(uint32_t) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(nu, nu, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];
        return metal_maybe_flush(m, err, cap);
    }
}

static int metal_transpose_pin(
    void *ctx, int64_t naux, int64_t n, int64_t k, void *in_h, void *out_h, char *err, size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        uint32_t na = (uint32_t)naux, nu = (uint32_t)n, ku = (uint32_t)k;
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m->p_transpose_pin];
        [enc setBuffer:(__bridge id<MTLBuffer>)in_h offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_h offset:0 atIndex:1];
        [enc setBytes:&na length:sizeof(uint32_t) atIndex:2];
        [enc setBytes:&nu length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&ku length:sizeof(uint32_t) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(nu, ku, na) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];
        return metal_maybe_flush(m, err, cap);
    }
}

static int metal_xc_weight_phi_t(void *ctx, int64_t n, int64_t np, int is_gga, void *phi_h, void *dx_h, void *dy_h,
    void *dz_h, void *wr_h, void *wgx_h, void *wgy_h, void *wgz_h, void *phi_t_h, void *wphi_t_h, char *err,
    size_t cap) {
    @autoreleasepool {
        metal_ctx *m = (metal_ctx *)ctx;
        uint32_t nu = (uint32_t)n, npu = (uint32_t)np, gga = is_gga ? 1u : 0u;
        id<MTLBuffer> phi = (__bridge id<MTLBuffer>)phi_h;
        id<MTLBuffer> wr = (__bridge id<MTLBuffer>)wr_h;
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m->p_xc_weight_phi_t];
        [enc setBuffer:phi offset:0 atIndex:0];
        [enc setBuffer:(dx_h ? (__bridge id<MTLBuffer>)dx_h : phi) offset:0 atIndex:1];
        [enc setBuffer:(dy_h ? (__bridge id<MTLBuffer>)dy_h : phi) offset:0 atIndex:2];
        [enc setBuffer:(dz_h ? (__bridge id<MTLBuffer>)dz_h : phi) offset:0 atIndex:3];
        [enc setBuffer:wr offset:0 atIndex:4];
        [enc setBuffer:(wgx_h ? (__bridge id<MTLBuffer>)wgx_h : wr) offset:0 atIndex:5];
        [enc setBuffer:(wgy_h ? (__bridge id<MTLBuffer>)wgy_h : wr) offset:0 atIndex:6];
        [enc setBuffer:(wgz_h ? (__bridge id<MTLBuffer>)wgz_h : wr) offset:0 atIndex:7];
        [enc setBuffer:(__bridge id<MTLBuffer>)phi_t_h offset:0 atIndex:8];
        [enc setBuffer:(__bridge id<MTLBuffer>)wphi_t_h offset:0 atIndex:9];
        [enc setBytes:&nu length:sizeof(uint32_t) atIndex:10];
        [enc setBytes:&npu length:sizeof(uint32_t) atIndex:11];
        [enc setBytes:&gga length:sizeof(uint32_t) atIndex:12];
        NSUInteger gx = (NSUInteger)((npu + 15u) / 16u);
        NSUInteger gy = (NSUInteger)((nu + 15u) / 16u);
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];
        return metal_maybe_flush(m, err, cap);
    }
}

static int metal_mp2_pair_amp_sym(void *ctx, int64_t i0, int64_t bi, int64_t j0, int64_t bj, int64_t nocc,
    int64_t nvirt, void *k_h, void *eo_h, void *ev_h, void *t_h, void *tt_h, char *err, size_t cap) {
    metal_ctx *m = (metal_ctx *)ctx;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        if (!cb)
            return GDFT_GPU_BACKEND_ERR;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m->p_mp2_pair_amp_sym];
        [enc setBuffer:(__bridge id<MTLBuffer>)k_h offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)eo_h offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)ev_h offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)t_h offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)tt_h offset:0 atIndex:4];
        uint32_t ui0 = (uint32_t)i0, ubi = (uint32_t)bi, uj0 = (uint32_t)j0, ubj = (uint32_t)bj;
        uint32_t uno = (uint32_t)nocc, unv = (uint32_t)nvirt;
        [enc setBytes:&ui0 length:sizeof(uint32_t) atIndex:5];
        [enc setBytes:&ubi length:sizeof(uint32_t) atIndex:6];
        [enc setBytes:&uj0 length:sizeof(uint32_t) atIndex:7];
        [enc setBytes:&ubj length:sizeof(uint32_t) atIndex:8];
        [enc setBytes:&uno length:sizeof(uint32_t) atIndex:9];
        [enc setBytes:&unv length:sizeof(uint32_t) atIndex:10];
        MTLSize grid = MTLSizeMake((NSUInteger)nvirt, (NSUInteger)nvirt, (NSUInteger)(bi * bj));
        MTLSize tg = MTLSizeMake(16, 16, 1);
        [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        return metal_maybe_flush(m, err, cap);
    }
}

static int metal_reduce_sum_axis0(void *ctx, int64_t nbatch, int64_t nelem, float beta, void *in_h, void *out_h,
    char *err, size_t cap) {
    metal_ctx *m = (metal_ctx *)ctx;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        if (!cb)
            return GDFT_GPU_BACKEND_ERR;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m->p_reduce_sum_axis0];
        [enc setBuffer:(__bridge id<MTLBuffer>)in_h offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_h offset:0 atIndex:1];
        uint32_t unb = (uint32_t)nbatch, une = (uint32_t)nelem;
        [enc setBytes:&unb length:sizeof(uint32_t) atIndex:2];
        [enc setBytes:&une length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&beta length:sizeof(float) atIndex:4];
        NSUInteger tg = m->p_reduce_sum_axis0.maxTotalThreadsPerThreadgroup;
        if (tg > 256)
            tg = 256;
        [enc dispatchThreads:MTLSizeMake((NSUInteger)nelem, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        return metal_maybe_flush(m, err, cap);
    }
}

static int metal_td_mo_assemble(void *ctx, int64_t cnt, int64_t nocc, int64_t nvirt, float exx, int has_j, int paired,
    void *eo_h, void *ev_h, void *x_h, void *j_h, void *ka_h, void *kb_h, void *apb_h, void *amb_h, char *err,
    size_t cap) {
    metal_ctx *m = (metal_ctx *)ctx;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        if (!cb)
            return GDFT_GPU_BACKEND_ERR;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m->p_td_mo_assemble];
        [enc setBuffer:(__bridge id<MTLBuffer>)eo_h offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)ev_h offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)x_h offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)(j_h ? j_h : x_h) offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)(ka_h ? ka_h : x_h) offset:0 atIndex:4];
        [enc setBuffer:(__bridge id<MTLBuffer>)(kb_h ? kb_h : x_h) offset:0 atIndex:5];
        [enc setBuffer:(__bridge id<MTLBuffer>)apb_h offset:0 atIndex:6];
        [enc setBuffer:(__bridge id<MTLBuffer>)(amb_h ? amb_h : apb_h) offset:0 atIndex:7];
        uint32_t ucnt = (uint32_t)cnt, uno = (uint32_t)nocc, unv = (uint32_t)nvirt;
        uint32_t uhj = has_j ? 1u : 0u, up = paired ? 1u : 0u, uwa = (paired && amb_h) ? 1u : 0u;
        [enc setBytes:&ucnt length:sizeof(uint32_t) atIndex:8];
        [enc setBytes:&uno length:sizeof(uint32_t) atIndex:9];
        [enc setBytes:&unv length:sizeof(uint32_t) atIndex:10];
        [enc setBytes:&exx length:sizeof(float) atIndex:11];
        [enc setBytes:&uhj length:sizeof(uint32_t) atIndex:12];
        [enc setBytes:&up length:sizeof(uint32_t) atIndex:13];
        [enc setBytes:&uwa length:sizeof(uint32_t) atIndex:14];
        NSUInteger tot = (NSUInteger)(cnt * nocc * nvirt);
        NSUInteger tg = m->p_td_mo_assemble.maxTotalThreadsPerThreadgroup;
        if (tg > 256)
            tg = 256;
        [enc dispatchThreads:MTLSizeMake(tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        return metal_maybe_flush(m, err, cap);
    }
}

static int metal_sym_dot_rows(
    void *ctx, int64_t n, int64_t k, float alpha, void *a_h, void *b_h, void *out_h, char *err, size_t cap) {
    metal_ctx *m = (metal_ctx *)ctx;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = metal_ensure_cb(m);
        if (!cb)
            return GDFT_GPU_BACKEND_ERR;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:m->p_sym_dot_rows];
        [enc setBuffer:(__bridge id<MTLBuffer>)a_h offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)b_h offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)out_h offset:0 atIndex:2];
        uint32_t un = (uint32_t)n, uk = (uint32_t)k;
        [enc setBytes:&un length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&uk length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&alpha length:sizeof(float) atIndex:5];
        NSUInteger nt = (NSUInteger)((n + 3) / 4);
        NSUInteger ng = nt * (nt + 1) / 2;
        [enc dispatchThreadgroups:MTLSizeMake(ng, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        return metal_maybe_flush(m, err, cap);
    }
}

/* Batched Metal command-buffer graph replay. */
typedef struct {
    gdft_gpu_graph_node *nodes;
    int nnodes;
} metal_graph;

static int metal_graph_create(void *ctx, const void *nodes_in, int nnodes,
    void **out_handle, char *err, size_t err_cap) {
    (void)err;
    (void)err_cap;
    metal_ctx *mc = (metal_ctx *)ctx;
    const gdft_gpu_graph_node *nodes = (const gdft_gpu_graph_node *)nodes_in;
    if (!mc || !nodes || nnodes <= 0 || !out_handle)
        return GDFT_GPU_INVALID;
    metal_graph *mg = calloc(1, sizeof(*mg));
    if (!mg)
        return GDFT_GPU_OOM;
    mg->nnodes = nnodes;
    mg->nodes = malloc((size_t)nnodes * sizeof(gdft_gpu_graph_node));
    if (!mg->nodes) {
        free(mg);
        return GDFT_GPU_OOM;
    }
    memcpy(mg->nodes, nodes, (size_t)nnodes * sizeof(gdft_gpu_graph_node));
    *out_handle = mg;
    return GDFT_GPU_OK;
}

static int metal_graph_replay(void *ctx, void *handle, int n_iters, uint64_t *out_ns,
    char *err, size_t err_cap) {
    metal_ctx *mc = (metal_ctx *)ctx;
    metal_graph *mg = (metal_graph *)handle;
    if (!mc || !mg || n_iters <= 0)
        return GDFT_GPU_INVALID;
    const uint64_t t0 = gdft_gpu_host_ns();
    int rc = GDFT_GPU_OK;
    @autoreleasepool {
        for (int it = 0; it < n_iters && rc == GDFT_GPU_OK; it++) {
            for (int i = 0; i < mg->nnodes && rc == GDFT_GPU_OK; i++) {
                const gdft_gpu_graph_node *nd = &mg->nodes[i];
                if (nd->kind == GDFT_GPU_GRAPH_OP_SGEMM) {
                    const int64_t lda = nd->transa ? nd->m : nd->k;
                    const int64_t ldb = nd->transb ? nd->k : nd->n;
                    rc = metal_sgemm(mc, nd->transa, nd->transb, nd->m, nd->n, nd->k,
                        nd->alpha, nd->a->handle, lda, nd->b->handle, ldb, nd->beta, nd->c->handle, nd->n, err, err_cap);
                } else if (nd->kind == GDFT_GPU_GRAPH_OP_AXPY) {
                    rc = metal_axpy(mc, nd->m, nd->alpha, nd->a->handle, nd->c->handle, err, err_cap);
                } else if (nd->kind == GDFT_GPU_GRAPH_OP_SCALE) {
                    rc = metal_scale(mc, nd->m, nd->alpha, nd->c->handle, err, err_cap);
                }
            }
        }
        if (rc == GDFT_GPU_OK) {
            uint64_t gns = 0;
            rc = metal_sync(mc, &gns, err, err_cap);
            if (out_ns)
                *out_ns = gns > 0 ? gns : (gdft_gpu_host_ns() - t0);
        }
    }
    return rc;
}

static void metal_graph_destroy(void *ctx, void *handle) {
    (void)ctx;
    metal_graph *mg = (metal_graph *)handle;
    if (!mg)
        return;
    free(mg->nodes);
    free(mg);
}

static int metal_ozaki_dgemm(gdft_gpu_dev *dev, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
    double alpha, const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c, int64_t ldc,
    int ns_override, int *out_calls);
static int metal_ozaki_dsyrk(gdft_gpu_dev *dev, int uplo_lower, int trans, int64_t n, int64_t k, double alpha,
    const double *a, int64_t lda, double beta, double *c, int64_t ldc, int *out_calls);

static const gdft_gpu_ops METAL_OPS = {
    .backend_id = GDFT_GPU_BACKEND_METAL,
    .init = metal_init,
    .shutdown = metal_shutdown,
    .sync = metal_sync,
    .alloc = metal_alloc,
    .wrap_host = metal_wrap_host,
    .free_buf = metal_free_buf,
    .upload = metal_upload,
    .download = metal_download,
    .zero = metal_zero,
    .copy = metal_copy,
    .copy_offset = metal_copy_offset,
    .sgemm = metal_sgemm,
    .sgemm_offset = metal_sgemm_offset,
    .ssyrk = metal_ssyrk,
    .sgemm_strided_batched = metal_sgemm_strided_batched,
    .axpy = metal_axpy,
    .scale = metal_scale,
    .hadamard = metal_hadamard,
    .inv_sqrt = metal_inv_sqrt,
    .reduce_dot = metal_reduce_dot,
    .sym_unpack = metal_sym_unpack,
    .sym_pack = metal_sym_pack,
    .transpose_pni = metal_transpose_pni,
    .transpose_onv = metal_transpose_onv,
    .transpose_pin = metal_transpose_pin,
    .pack_r_batch = metal_pack_r_batch,
    .unpack_half_batch = metal_unpack_half_batch,
    .mp2_e2_reduce = metal_mp2_e2_reduce,
    .mp2_e2_block = metal_mp2_e2_block,
    .mp2_pair_amp = metal_mp2_pair_amp,
    .mp2_pair_amp_sym = metal_mp2_pair_amp_sym,
    .xc_rho_grad = metal_xc_rho_grad,
    .xc_weight_phi = metal_xc_weight_phi,
    .xc_weight_phi_t = metal_xc_weight_phi_t,
    .symmetrize_add_t = metal_symmetrize_add_t,
    .reduce_sum_sym = metal_reduce_sum_sym,
    .reduce_sum_axis0 = metal_reduce_sum_axis0,
    .td_mo_assemble = metal_td_mo_assemble,
    .sym_dot_rows = metal_sym_dot_rows,
    .graph_create = metal_graph_create,
    .graph_replay = metal_graph_replay,
    .graph_destroy = metal_graph_destroy,
    .dgemm = NULL,
    .dsyrk = NULL,
    .dgemm_strided_batched = NULL,
    .ozaki_dgemm = metal_ozaki_dgemm,
    .ozaki_dsyrk = metal_ozaki_dsyrk,
};

enum _metal_ozaki_slot {
    _METAL_OZAKI_SLOT_A_SL = 0,
    _METAL_OZAKI_SLOT_B_SL = 1,
    _METAL_OZAKI_SLOT_C_SL = 2,
    _METAL_OZAKI_SLOT_A_F64 = 3,
    _METAL_OZAKI_SLOT_B_F64 = 4,
    _METAL_OZAKI_SLOT_C_F64 = 5,
    _METAL_OZAKI_SLOT_EA = 6,
    _METAL_OZAKI_SLOT_EB = 7,
};

static const int _METAL_OZAKI_NS_MAX = 7;
static const int _METAL_OZAKI_BITS = 9;
static const int _METAL_OZAKI_NS_DEFAULT = 6;
static const int64_t _METAL_OZAKI_KB_MAX = 256;
static const size_t _METAL_OZAKI_KBLK_ACC_CAP = (size_t)384 * 1024 * 1024;
static const NSUInteger _METAL_OZAKI_ACC_TG = 256u;
static const NSUInteger _METAL_OZAKI_SPLIT_TG_HI = 256u;
static const NSUInteger _METAL_OZAKI_SPLIT_TG_MID = 128u;
static const NSUInteger _METAL_OZAKI_SPLIT_TG_LO = 64u;

static void metal_ozaki_pick_params(int64_t k, int ns_override, int *out_bits, int *out_ns, int64_t *out_kb_max) {
    if (ns_override > 0) {
        int ns = ns_override > _METAL_OZAKI_NS_MAX ? _METAL_OZAKI_NS_MAX : ns_override;
        *out_bits = _METAL_OZAKI_BITS;
        *out_ns = ns;
        *out_kb_max = _METAL_OZAKI_KB_MAX;
        return;
    }
    (void)k;
    *out_bits = _METAL_OZAKI_BITS;
    *out_ns = _METAL_OZAKI_NS_DEFAULT;
    *out_kb_max = _METAL_OZAKI_KB_MAX;
}

static inline uint64_t metal_f64_bits(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static int metal_ozaki_dgemm(gdft_gpu_dev *dev, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
    double alpha, const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c, int64_t ldc,
    int ns_override, int *out_calls) {
    GDFT_SPAN_STAGE(sp, "gpu", "metal_ozaki_dgemm");
    if (!dev || !dev->ctx || !a || !b || !c || m <= 0 || n <= 0 || k <= 0)
        return GDFT_GPU_INVALID;
    metal_ctx *mc = (metal_ctx *)dev->ctx;
    int bits = _METAL_OZAKI_BITS, ns = _METAL_OZAKI_NS_DEFAULT;
    int64_t kb_max = _METAL_OZAKI_KB_MAX;
    metal_ozaki_pick_params(k, ns_override, &bits, &ns, &kb_max);
    const int64_t kb_alloc = k < kb_max ? k : kb_max;

    const int64_t a_rows = trans_a ? k : m, a_cols = trans_a ? m : k;
    const int64_t b_rows = trans_b ? n : k, b_cols = trans_b ? k : n;
    const size_t bytesA_sl = (size_t)ns * (size_t)m * (size_t)kb_alloc * sizeof(float);
    const size_t bytesB_sl = (size_t)ns * (size_t)n * (size_t)kb_alloc * sizeof(float);
    const int n_pairs_kblk = ns * (ns + 1) / 2;
    const size_t bytesC_all = (size_t)n_pairs_kblk * (size_t)m * (size_t)n * sizeof(float);
    const int use_kblk_acc = (bytesC_all <= _METAL_OZAKI_KBLK_ACC_CAP);
    const size_t bytesC_sl = use_kblk_acc ? bytesC_all : ((size_t)ns * (size_t)m * (size_t)n * sizeof(float));
    const size_t bytesA_f64 = (size_t)a_rows * (size_t)a_cols * sizeof(double);
    const size_t bytesB_f64 = (size_t)b_rows * (size_t)b_cols * sizeof(double);
    const size_t bytesC_f64 = (size_t)m * (size_t)n * sizeof(double);
    const size_t bytesEa = (size_t)m * sizeof(int);
    const size_t bytesEb = (size_t)n * sizeof(int);

    gdft_gpu_buf *gA_sl = NULL, *gB_sl = NULL, *gC_sl = NULL;
    gdft_gpu_buf *gA_f64 = NULL, *gB_f64 = NULL, *gC_f64 = NULL, *gEa = NULL, *gEb = NULL;
    int rc = gdft_gpu_ensure_ws(dev, _METAL_OZAKI_SLOT_A_SL, bytesA_sl, &gA_sl);
    if (rc == GDFT_GPU_OK) rc = gdft_gpu_ensure_ws(dev, _METAL_OZAKI_SLOT_B_SL, bytesB_sl, &gB_sl);
    if (rc == GDFT_GPU_OK) rc = gdft_gpu_ensure_ws(dev, _METAL_OZAKI_SLOT_C_SL, bytesC_sl, &gC_sl);
    if (rc == GDFT_GPU_OK) rc = gdft_gpu_ensure_ws(dev, _METAL_OZAKI_SLOT_EA, bytesEa, &gEa);
    if (rc == GDFT_GPU_OK) rc = gdft_gpu_ensure_ws(dev, _METAL_OZAKI_SLOT_EB, bytesEb, &gEb);
    if (rc != GDFT_GPU_OK)
        return rc;

    /* Flush any prior asynchronous GPU work before writing shared workspace buffers. */
    rc = metal_flush(mc, NULL, dev->err, sizeof(dev->err));
    if (rc != GDFT_GPU_OK)
        return rc;

    const size_t page_sz = (size_t)getpagesize();
    const uint64_t alpha_u64 = metal_f64_bits(alpha);
    const uint64_t beta_u64 = metal_f64_bits(beta);
    int total_pairs = 0;
    int c_copied = 0;
    double *dstC64 = NULL;

    @autoreleasepool {
        id<MTLBuffer> bA64 = (lda == a_cols) ? metal_try_wrap_nocopy(mc->dev, a, bytesA_f64, page_sz) : nil;
        if (!bA64) {
            rc = gdft_gpu_ensure_ws(dev, _METAL_OZAKI_SLOT_A_F64, bytesA_f64, &gA_f64);
            if (rc != GDFT_GPU_OK)
                return rc;
            double *dstA64 = (double *)gA_f64->host_ptr;
            if (lda == a_cols) {
                memcpy(dstA64, a, bytesA_f64);
            } else {
                for (int64_t i = 0; i < a_rows; i++)
                    memcpy(dstA64 + i * a_cols, a + i * lda, (size_t)a_cols * sizeof(double));
            }
            bA64 = (__bridge id<MTLBuffer>)gA_f64->handle;
        }
        id<MTLBuffer> bB64 = (ldb == b_cols) ? metal_try_wrap_nocopy(mc->dev, b, bytesB_f64, page_sz) : nil;
        if (!bB64) {
            rc = gdft_gpu_ensure_ws(dev, _METAL_OZAKI_SLOT_B_F64, bytesB_f64, &gB_f64);
            if (rc != GDFT_GPU_OK)
                return rc;
            double *dstB64 = (double *)gB_f64->host_ptr;
            if (ldb == b_cols) {
                memcpy(dstB64, b, bytesB_f64);
            } else {
                for (int64_t i = 0; i < b_rows; i++)
                    memcpy(dstB64 + i * b_cols, b + i * ldb, (size_t)b_cols * sizeof(double));
            }
            bB64 = (__bridge id<MTLBuffer>)gB_f64->handle;
        }
        id<MTLBuffer> bC64 = (ldc == n) ? metal_try_wrap_nocopy(mc->dev, c, bytesC_f64, page_sz) : nil;
        if (!bC64) {
            rc = gdft_gpu_ensure_ws(dev, _METAL_OZAKI_SLOT_C_F64, bytesC_f64, &gC_f64);
            if (rc != GDFT_GPU_OK)
                return rc;
            dstC64 = (double *)gC_f64->host_ptr;
            c_copied = 1;
            if (beta != 0.0) {
                if (ldc == n) {
                    memcpy(dstC64, c, bytesC_f64);
                } else {
                    for (int64_t i = 0; i < m; i++)
                        memcpy(dstC64 + i * n, c + i * ldc, (size_t)n * sizeof(double));
                }
            }
            bC64 = (__bridge id<MTLBuffer>)gC_f64->handle;
        }

        id<MTLBuffer> bA_sl = (__bridge id<MTLBuffer>)gA_sl->handle;
        id<MTLBuffer> bB_sl = (__bridge id<MTLBuffer>)gB_sl->handle;
        id<MTLBuffer> bC_sl = (__bridge id<MTLBuffer>)gC_sl->handle;
        id<MTLBuffer> bEa = (__bridge id<MTLBuffer>)gEa->handle;
        id<MTLBuffer> bEb = (__bridge id<MTLBuffer>)gEb->handle;

        id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
        const uint32_t u_m = (uint32_t)m;
        const uint32_t u_n = (uint32_t)n;
        const uint32_t u_ns = (uint32_t)ns;
        const uint32_t u_bits = (uint32_t)bits;
        const uint32_t u_lda = (uint32_t)a_cols;
        const uint32_t u_ldb = (uint32_t)b_cols;
        const uint32_t rm_a = trans_a ? 0u : 1u;
        const uint32_t rm_b = trans_b ? 1u : 0u;
        const NSUInteger total_mn = (NSUInteger)((uint64_t)m * (uint64_t)n);
        const NSUInteger acc_tg = mc->p_ozaki_accum_p_f64.maxTotalThreadsPerThreadgroup < _METAL_OZAKI_ACC_TG
            ? mc->p_ozaki_accum_p_f64.maxTotalThreadsPerThreadgroup : _METAL_OZAKI_ACC_TG;

        MPSMatrixDescriptor *dc_arr[7];
        for (int p = 0; p < ns; p++) {
            const NSUInteger n_wide = (NSUInteger)((int64_t)(ns - p) * n);
            dc_arr[p] = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)m
                                                              columns:n_wide
                                                             rowBytes:n_wide * sizeof(float)
                                                             dataType:MPSDataTypeFloat32];
        }
        MPSMatrixDescriptor *da_cached = nil;
        MPSMatrixDescriptor *db_cached[7];
        for (int p = 0; p < 7; p++) db_cached[p] = nil;
        int64_t cached_kb = 0;

        for (int64_t k0 = 0; k0 < k; k0 += kb_max) {
            const int64_t kb = (k - k0 < kb_max) ? (k - k0) : kb_max;
            const uint32_t u_kb = (uint32_t)kb;
            const uint64_t off_a64 = trans_a ? (uint64_t)k0 * (uint64_t)a_cols : (uint64_t)k0;
            const uint64_t off_b64 = trans_b ? (uint64_t)k0 : (uint64_t)k0 * (uint64_t)b_cols;
            const NSUInteger split_tg = kb >= (int64_t)_METAL_OZAKI_SPLIT_TG_HI
                ? _METAL_OZAKI_SPLIT_TG_HI
                : (kb >= (int64_t)_METAL_OZAKI_SPLIT_TG_MID ? _METAL_OZAKI_SPLIT_TG_MID : _METAL_OZAKI_SPLIT_TG_LO);

            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:mc->p_ozaki_split_f64];
            [enc setBuffer:bA64 offset:0 atIndex:0];
            [enc setBuffer:bA_sl offset:0 atIndex:1];
            [enc setBuffer:bEa offset:0 atIndex:2];
            [enc setBytes:&u_m length:sizeof(u_m) atIndex:3];
            [enc setBytes:&u_kb length:sizeof(u_kb) atIndex:4];
            [enc setBytes:&u_lda length:sizeof(u_lda) atIndex:5];
            [enc setBytes:&rm_a length:sizeof(rm_a) atIndex:6];
            [enc setBytes:&u_ns length:sizeof(u_ns) atIndex:7];
            [enc setBytes:&u_bits length:sizeof(u_bits) atIndex:8];
            [enc setBytes:&off_a64 length:sizeof(off_a64) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)m, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(split_tg, 1, 1)];

            [enc setBuffer:bB64 offset:0 atIndex:0];
            [enc setBuffer:bB_sl offset:0 atIndex:1];
            [enc setBuffer:bEb offset:0 atIndex:2];
            [enc setBytes:&u_n length:sizeof(u_n) atIndex:3];
            [enc setBytes:&u_kb length:sizeof(u_kb) atIndex:4];
            [enc setBytes:&u_ldb length:sizeof(u_ldb) atIndex:5];
            [enc setBytes:&rm_b length:sizeof(rm_b) atIndex:6];
            [enc setBytes:&u_ns length:sizeof(u_ns) atIndex:7];
            [enc setBytes:&u_bits length:sizeof(u_bits) atIndex:8];
            [enc setBytes:&off_b64 length:sizeof(off_b64) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(split_tg, 1, 1)];
            [enc endEncoding];

            const size_t nA = (size_t)m * (size_t)kb;
            const size_t nC_plane = (size_t)m * (size_t)n;
            if (kb != cached_kb) {
                da_cached = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)m
                                                                  columns:(NSUInteger)kb
                                                                 rowBytes:(NSUInteger)kb * sizeof(float)
                                                                 dataType:MPSDataTypeFloat32];
                for (int p = 0; p < ns; p++) {
                    const NSUInteger n_wide = (NSUInteger)((int64_t)(ns - p) * n);
                    db_cached[p] = [MPSMatrixDescriptor matrixDescriptorWithRows:n_wide
                                                                         columns:(NSUInteger)kb
                                                                        rowBytes:(NSUInteger)kb * sizeof(float)
                                                                        dataType:MPSDataTypeFloat32];
                }
                cached_kb = kb;
            }
            size_t p_off = 0;
            for (int p = 0; p < ns; p++) {
                const int cnt = ns - p;
                const NSUInteger n_wide = (NSUInteger)((int64_t)cnt * n);
                MPSMatrix *ma = [[MPSMatrix alloc] initWithBuffer:bA_sl
                                                           offset:(NSUInteger)((size_t)p * nA * sizeof(float))
                                                       descriptor:da_cached];
                MPSMatrix *mb = [[MPSMatrix alloc] initWithBuffer:bB_sl offset:0 descriptor:db_cached[p]];
                const NSUInteger c_off = use_kblk_acc ? (NSUInteger)(p_off * nC_plane * sizeof(float)) : 0u;
                MPSMatrix *mc_mat = [[MPSMatrix alloc] initWithBuffer:bC_sl offset:c_off descriptor:dc_arr[p]];
                MPSMatrixMultiplication *mm = metal_get_mps_mm(mc, NO, YES, (NSUInteger)m, n_wide, (NSUInteger)kb,
                    1.0, 0.0);
                [mm encodeToCommandBuffer:cb leftMatrix:ma rightMatrix:mb resultMatrix:mc_mat];
                p_off += (size_t)cnt;
                total_pairs += cnt;

                if (!use_kblk_acc) {
                    const uint32_t u_p = (uint32_t)p;
                    const uint32_t u_cnt = (uint32_t)cnt;
                    uint32_t init_mode = 0u;
                    if (k0 == 0 && p == 0) {
                        init_mode = (beta == 0.0) ? 1u : (beta != 1.0 ? 2u : 0u);
                    }
                    id<MTLComputeCommandEncoder> aenc = [cb computeCommandEncoder];
                    [aenc setComputePipelineState:mc->p_ozaki_accum_p_f64];
                    [aenc setBuffer:bC_sl offset:0 atIndex:0];
                    [aenc setBuffer:bEa offset:0 atIndex:1];
                    [aenc setBuffer:bEb offset:0 atIndex:2];
                    [aenc setBuffer:bC64 offset:0 atIndex:3];
                    [aenc setBytes:&u_m length:sizeof(u_m) atIndex:4];
                    [aenc setBytes:&u_n length:sizeof(u_n) atIndex:5];
                    [aenc setBytes:&u_p length:sizeof(u_p) atIndex:6];
                    [aenc setBytes:&u_cnt length:sizeof(u_cnt) atIndex:7];
                    [aenc setBytes:&u_bits length:sizeof(u_bits) atIndex:8];
                    [aenc setBytes:&init_mode length:sizeof(init_mode) atIndex:9];
                    [aenc setBytes:&alpha_u64 length:sizeof(alpha_u64) atIndex:10];
                    [aenc setBytes:&beta_u64 length:sizeof(beta_u64) atIndex:11];
                    [aenc dispatchThreads:MTLSizeMake(total_mn, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(acc_tg, 1, 1)];
                    [aenc endEncoding];
                }
            }
            if (use_kblk_acc) {
                uint32_t init_mode = 0u;
                if (k0 == 0) {
                    init_mode = (beta == 0.0) ? 1u : (beta != 1.0 ? 2u : 0u);
                }
                id<MTLComputeCommandEncoder> aenc = [cb computeCommandEncoder];
                [aenc setComputePipelineState:mc->p_ozaki_accum_kblk_f64];
                [aenc setBuffer:bC_sl offset:0 atIndex:0];
                [aenc setBuffer:bEa offset:0 atIndex:1];
                [aenc setBuffer:bEb offset:0 atIndex:2];
                [aenc setBuffer:bC64 offset:0 atIndex:3];
                [aenc setBytes:&u_m length:sizeof(u_m) atIndex:4];
                [aenc setBytes:&u_n length:sizeof(u_n) atIndex:5];
                [aenc setBytes:&u_ns length:sizeof(u_ns) atIndex:6];
                [aenc setBytes:&u_bits length:sizeof(u_bits) atIndex:7];
                [aenc setBytes:&init_mode length:sizeof(init_mode) atIndex:8];
                [aenc setBytes:&alpha_u64 length:sizeof(alpha_u64) atIndex:9];
                [aenc setBytes:&beta_u64 length:sizeof(beta_u64) atIndex:10];
                [aenc dispatchThreads:MTLSizeMake((NSUInteger)n, (NSUInteger)m, 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [aenc endEncoding];
            }
        }

        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            metal_copy_nserr(cb.error, dev->err, sizeof(dev->err));
            return GDFT_GPU_BACKEND_ERR;
        }
        double dt = cb.GPUEndTime - cb.GPUStartTime;
        if (dt > 0.0)
            dev->stats.gpu_time_ns += (uint64_t)(dt * 1.0e9);
        dev->stats.blas_launches += (uint64_t)total_pairs;
    }

    if (c_copied) {
        if (ldc == n) {
            memcpy(c, dstC64, bytesC_f64);
        } else {
            for (int64_t i = 0; i < m; i++)
                memcpy(c + i * ldc, dstC64 + i * n, (size_t)n * sizeof(double));
        }
    }
    if (out_calls)
        *out_calls = total_pairs;
    return GDFT_GPU_OK;
}

static int metal_ozaki_dsyrk(gdft_gpu_dev *dev, int uplo_lower, int trans, int64_t n, int64_t k, double alpha,
    const double *a, int64_t lda, double beta, double *c, int64_t ldc, int *out_calls) {
    GDFT_SPAN_STAGE(sp, "gpu", "metal_ozaki_dsyrk");
    if (!dev || !dev->ctx || !a || !c || n <= 0 || k <= 0)
        return GDFT_GPU_INVALID;
    metal_ctx *mc = (metal_ctx *)dev->ctx;
    int bits = _METAL_OZAKI_BITS, ns = _METAL_OZAKI_NS_DEFAULT;
    int64_t kb_max = _METAL_OZAKI_KB_MAX;
    metal_ozaki_pick_params(k, 0, &bits, &ns, &kb_max);
    const int64_t kb_alloc = k < kb_max ? k : kb_max;

    const int64_t a_rows = trans ? k : n, a_cols = trans ? n : k;
    const size_t bytesA_sl = (size_t)ns * (size_t)n * (size_t)kb_alloc * sizeof(float);
    int n_pairs_sym = 0;
    for (int p = 0; 2 * p < ns; p++) n_pairs_sym += (ns - 2 * p);
    const size_t bytesC_all = (size_t)n_pairs_sym * (size_t)n * (size_t)n * sizeof(float);
    const int use_kblk_acc = (bytesC_all <= _METAL_OZAKI_KBLK_ACC_CAP);
    const size_t bytesC_sl = use_kblk_acc ? bytesC_all : ((size_t)ns * (size_t)n * (size_t)n * sizeof(float));
    const size_t bytesA_f64 = (size_t)a_rows * (size_t)a_cols * sizeof(double);
    const size_t bytesC_f64 = (size_t)n * (size_t)n * sizeof(double);
    const size_t bytesEa = (size_t)n * sizeof(int);

    gdft_gpu_buf *gA_sl = NULL, *gC_sl = NULL, *gA_f64 = NULL, *gC_f64 = NULL, *gEa = NULL;
    int rc = gdft_gpu_ensure_ws(dev, _METAL_OZAKI_SLOT_A_SL, bytesA_sl, &gA_sl);
    if (rc == GDFT_GPU_OK) rc = gdft_gpu_ensure_ws(dev, _METAL_OZAKI_SLOT_C_SL, bytesC_sl, &gC_sl);
    if (rc == GDFT_GPU_OK) rc = gdft_gpu_ensure_ws(dev, _METAL_OZAKI_SLOT_EA, bytesEa, &gEa);
    if (rc != GDFT_GPU_OK)
        return rc;

    rc = metal_flush(mc, NULL, dev->err, sizeof(dev->err));
    if (rc != GDFT_GPU_OK)
        return rc;

    const size_t page_sz = (size_t)getpagesize();
    const uint64_t alpha_u64 = metal_f64_bits(alpha);
    const uint64_t beta_u64 = metal_f64_bits(beta);
    int total_pairs = 0;
    int c_copied = 0;
    double *dstC64 = NULL;

    @autoreleasepool {
        id<MTLBuffer> bA64 = (lda == a_cols) ? metal_try_wrap_nocopy(mc->dev, a, bytesA_f64, page_sz) : nil;
        if (!bA64) {
            rc = gdft_gpu_ensure_ws(dev, _METAL_OZAKI_SLOT_A_F64, bytesA_f64, &gA_f64);
            if (rc != GDFT_GPU_OK)
                return rc;
            double *dstA64 = (double *)gA_f64->host_ptr;
            if (lda == a_cols) {
                memcpy(dstA64, a, bytesA_f64);
            } else {
                for (int64_t i = 0; i < a_rows; i++)
                    memcpy(dstA64 + i * a_cols, a + i * lda, (size_t)a_cols * sizeof(double));
            }
            bA64 = (__bridge id<MTLBuffer>)gA_f64->handle;
        }
        id<MTLBuffer> bC64 = (ldc == n) ? metal_try_wrap_nocopy(mc->dev, c, bytesC_f64, page_sz) : nil;
        if (!bC64) {
            rc = gdft_gpu_ensure_ws(dev, _METAL_OZAKI_SLOT_C_F64, bytesC_f64, &gC_f64);
            if (rc != GDFT_GPU_OK)
                return rc;
            dstC64 = (double *)gC_f64->host_ptr;
            c_copied = 1;
            if (beta != 0.0) {
                if (ldc == n) {
                    memcpy(dstC64, c, bytesC_f64);
                } else {
                    for (int64_t i = 0; i < n; i++)
                        memcpy(dstC64 + i * n, c + i * ldc, (size_t)n * sizeof(double));
                }
            }
            bC64 = (__bridge id<MTLBuffer>)gC_f64->handle;
        }

        id<MTLBuffer> bA_sl = (__bridge id<MTLBuffer>)gA_sl->handle;
        id<MTLBuffer> bC_sl = (__bridge id<MTLBuffer>)gC_sl->handle;
        id<MTLBuffer> bEa = (__bridge id<MTLBuffer>)gEa->handle;

        id<MTLCommandBuffer> cb = [mc->queue commandBuffer];
        const uint32_t u_n = (uint32_t)n;
        const uint32_t u_ns = (uint32_t)ns;
        const uint32_t u_bits = (uint32_t)bits;
        const uint32_t u_lda = (uint32_t)a_cols;
        const uint32_t rm_a = trans ? 0u : 1u;
        const uint32_t u_lo = uplo_lower ? 1u : 0u;
        const NSUInteger total_nn = (NSUInteger)((uint64_t)n * (uint64_t)n);
        const NSUInteger acc_tg = mc->p_ozaki_accum_sym_p_f64.maxTotalThreadsPerThreadgroup < _METAL_OZAKI_ACC_TG
            ? mc->p_ozaki_accum_sym_p_f64.maxTotalThreadsPerThreadgroup : _METAL_OZAKI_ACC_TG;

        MPSMatrixDescriptor *dc_arr[4];
        for (int p = 0; 2 * p < ns; p++) {
            const NSUInteger n_wide = (NSUInteger)((int64_t)(ns - 2 * p) * n);
            dc_arr[p] = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)n
                                                              columns:n_wide
                                                             rowBytes:n_wide * sizeof(float)
                                                             dataType:MPSDataTypeFloat32];
        }
        MPSMatrixDescriptor *da_cached = nil;
        MPSMatrixDescriptor *db_cached[4];
        for (int p = 0; p < 4; p++) db_cached[p] = nil;
        int64_t cached_kb = 0;

        for (int64_t k0 = 0; k0 < k; k0 += kb_max) {
            const int64_t kb = (k - k0 < kb_max) ? (k - k0) : kb_max;
            const uint32_t u_kb = (uint32_t)kb;
            const uint64_t off_a64 = trans ? (uint64_t)k0 * (uint64_t)a_cols : (uint64_t)k0;
            const NSUInteger split_tg = kb >= (int64_t)_METAL_OZAKI_SPLIT_TG_HI
                ? _METAL_OZAKI_SPLIT_TG_HI
                : (kb >= (int64_t)_METAL_OZAKI_SPLIT_TG_MID ? _METAL_OZAKI_SPLIT_TG_MID : _METAL_OZAKI_SPLIT_TG_LO);

            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:mc->p_ozaki_split_f64];
            [enc setBuffer:bA64 offset:0 atIndex:0];
            [enc setBuffer:bA_sl offset:0 atIndex:1];
            [enc setBuffer:bEa offset:0 atIndex:2];
            [enc setBytes:&u_n length:sizeof(u_n) atIndex:3];
            [enc setBytes:&u_kb length:sizeof(u_kb) atIndex:4];
            [enc setBytes:&u_lda length:sizeof(u_lda) atIndex:5];
            [enc setBytes:&rm_a length:sizeof(rm_a) atIndex:6];
            [enc setBytes:&u_ns length:sizeof(u_ns) atIndex:7];
            [enc setBytes:&u_bits length:sizeof(u_bits) atIndex:8];
            [enc setBytes:&off_a64 length:sizeof(off_a64) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(split_tg, 1, 1)];
            [enc endEncoding];

            const size_t nA = (size_t)n * (size_t)kb;
            const size_t nC_plane = (size_t)n * (size_t)n;
            if (kb != cached_kb) {
                da_cached = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)n
                                                                  columns:(NSUInteger)kb
                                                                 rowBytes:(NSUInteger)kb * sizeof(float)
                                                                 dataType:MPSDataTypeFloat32];
                for (int p = 0; 2 * p < ns; p++) {
                    const NSUInteger n_wide = (NSUInteger)((int64_t)(ns - 2 * p) * n);
                    db_cached[p] = [MPSMatrixDescriptor matrixDescriptorWithRows:n_wide
                                                                         columns:(NSUInteger)kb
                                                                        rowBytes:(NSUInteger)kb * sizeof(float)
                                                                        dataType:MPSDataTypeFloat32];
                }
                cached_kb = kb;
            }
            size_t p_off = 0;
            for (int p = 0; 2 * p < ns; p++) {
                const int cnt = ns - 2 * p;
                const NSUInteger n_wide = (NSUInteger)((int64_t)cnt * n);
                const NSUInteger offA = (NSUInteger)((size_t)p * nA * sizeof(float));
                MPSMatrix *ma = [[MPSMatrix alloc] initWithBuffer:bA_sl offset:offA descriptor:da_cached];
                MPSMatrix *mb = [[MPSMatrix alloc] initWithBuffer:bA_sl offset:offA descriptor:db_cached[p]];
                const NSUInteger c_off = use_kblk_acc ? (NSUInteger)(p_off * nC_plane * sizeof(float)) : 0u;
                MPSMatrix *mc_mat = [[MPSMatrix alloc] initWithBuffer:bC_sl offset:c_off descriptor:dc_arr[p]];
                MPSMatrixMultiplication *mm = metal_get_mps_mm(mc, NO, YES, (NSUInteger)n, n_wide, (NSUInteger)kb,
                    1.0, 0.0);
                [mm encodeToCommandBuffer:cb leftMatrix:ma rightMatrix:mb resultMatrix:mc_mat];
                p_off += (size_t)cnt;
                total_pairs += cnt;

                if (!use_kblk_acc) {
                    const uint32_t u_p = (uint32_t)p;
                    const uint32_t u_cnt = (uint32_t)cnt;
                    uint32_t init_mode = 0u;
                    if (k0 == 0 && p == 0) {
                        init_mode = (beta == 0.0) ? 1u : (beta != 1.0 ? 2u : 0u);
                    }
                    id<MTLComputeCommandEncoder> aenc = [cb computeCommandEncoder];
                    [aenc setComputePipelineState:mc->p_ozaki_accum_sym_p_f64];
                    [aenc setBuffer:bC_sl offset:0 atIndex:0];
                    [aenc setBuffer:bEa offset:0 atIndex:1];
                    [aenc setBuffer:bC64 offset:0 atIndex:2];
                    [aenc setBytes:&u_n length:sizeof(u_n) atIndex:3];
                    [aenc setBytes:&u_p length:sizeof(u_p) atIndex:4];
                    [aenc setBytes:&u_cnt length:sizeof(u_cnt) atIndex:5];
                    [aenc setBytes:&u_bits length:sizeof(u_bits) atIndex:6];
                    [aenc setBytes:&u_lo length:sizeof(u_lo) atIndex:7];
                    [aenc setBytes:&init_mode length:sizeof(init_mode) atIndex:8];
                    [aenc setBytes:&alpha_u64 length:sizeof(alpha_u64) atIndex:9];
                    [aenc setBytes:&beta_u64 length:sizeof(beta_u64) atIndex:10];
                    [aenc dispatchThreads:MTLSizeMake(total_nn, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(acc_tg, 1, 1)];
                    [aenc endEncoding];
                }
            }
            if (use_kblk_acc) {
                uint32_t init_mode = 0u;
                if (k0 == 0) {
                    init_mode = (beta == 0.0) ? 1u : (beta != 1.0 ? 2u : 0u);
                }
                id<MTLComputeCommandEncoder> aenc = [cb computeCommandEncoder];
                [aenc setComputePipelineState:mc->p_ozaki_accum_sym_kblk_f64];
                [aenc setBuffer:bC_sl offset:0 atIndex:0];
                [aenc setBuffer:bEa offset:0 atIndex:1];
                [aenc setBuffer:bC64 offset:0 atIndex:2];
                [aenc setBytes:&u_n length:sizeof(u_n) atIndex:3];
                [aenc setBytes:&u_ns length:sizeof(u_ns) atIndex:4];
                [aenc setBytes:&u_bits length:sizeof(u_bits) atIndex:5];
                [aenc setBytes:&u_lo length:sizeof(u_lo) atIndex:6];
                [aenc setBytes:&init_mode length:sizeof(init_mode) atIndex:7];
                [aenc setBytes:&alpha_u64 length:sizeof(alpha_u64) atIndex:8];
                [aenc setBytes:&beta_u64 length:sizeof(beta_u64) atIndex:9];
                [aenc dispatchThreads:MTLSizeMake((NSUInteger)n, (NSUInteger)n, 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [aenc endEncoding];
            }
        }

        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status == MTLCommandBufferStatusError) {
            metal_copy_nserr(cb.error, dev->err, sizeof(dev->err));
            return GDFT_GPU_BACKEND_ERR;
        }
        double dt = cb.GPUEndTime - cb.GPUStartTime;
        if (dt > 0.0)
            dev->stats.gpu_time_ns += (uint64_t)(dt * 1.0e9);
        dev->stats.blas_launches += (uint64_t)total_pairs;
    }

    if (c_copied) {
        for (int64_t i = 0; i < n; i++) {
            const int64_t j0 = uplo_lower ? 0 : i;
            const int64_t j1 = uplo_lower ? (i + 1) : n;
            memcpy(c + i * ldc + j0, dstC64 + i * n + j0, (size_t)(j1 - j0) * sizeof(double));
        }
    }
    if (out_calls)
        *out_calls = total_pairs;
    return GDFT_GPU_OK;
}

const gdft_gpu_ops *gdft_gpu_metal_ops(void) { return &METAL_OPS; }

#endif
