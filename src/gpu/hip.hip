#ifdef GDFT_GPU_HIP
#include "priv.h"
#include "gdft/gdft_trc.h"
#include <hip/hip_runtime.h>
#include <math.h>
#include <rocblas/rocblas.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int dev_id;
    rocblas_handle rblas;
    hipStream_t stream;
    float *dot_partials;
    float *mp2_os;
    float *mp2_ss;
    float *host_os;
    float *host_ss;
    size_t mp2_cap;
} hip_ctx;

__global__ static void k_axpy(const float *x, float *y, float alpha, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        y[i] = fmaf(alpha, x[i], y[i]);
}

__global__ static void k_scale(float *x, float alpha, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        x[i] *= alpha;
}

__global__ static void k_hadamard(const float *a, const float *b, float *c, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        c[i] = a[i] * b[i];
}

__global__ static void k_inv_sqrt(const float *x, float *y, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        y[i] = rsqrtf(x[i]);
}

__global__ static void k_reduce_dot(const float *x, const float *y, float *partials, int64_t n) {
    __shared__ float sm[256];
    int tid = threadIdx.x;
    float acc = 0.0f;
    int64_t stride = (int64_t)blockDim.x * gridDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + tid; i < n; i += stride)
        acc = fmaf(x[i], y[i], acc);
    sm[tid] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s)
            sm[tid] += sm[tid + s];
        __syncthreads();
    }
    if (tid == 0)
        partials[blockIdx.x] = sm[0];
}

__global__ static void k_sym_unpack(const float *packed, float *full, int64_t n, int64_t nbatch) {
    int64_t col = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t row = (int64_t)blockIdx.y * blockDim.y + threadIdx.y;
    int64_t b = (int64_t)blockIdx.z;
    if (b >= nbatch || row >= n || col >= n)
        return;
    int64_t lo = row >= col ? row : col;
    int64_t hi = row >= col ? col : row;
    int64_t tri = n * (n + 1) / 2;
    full[b * n * n + row * n + col] = packed[b * tri + lo * (lo + 1) / 2 + hi];
}

__global__ static void k_sym_pack(const float *full, float *packed, int64_t n, int64_t nbatch) {
    int64_t tri = n * (n + 1) / 2;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t b = (int64_t)blockIdx.y;
    if (b >= nbatch || idx >= tri)
        return;
    int64_t row = (int64_t)floorf((sqrtf(8.0f * (float)idx + 1.0f) - 1.0f) * 0.5f);
    while ((row + 1) * (row + 2) / 2 <= idx)
        row++;
    while (row * (row + 1) / 2 > idx)
        row--;
    int64_t col = idx - row * (row + 1) / 2;
    packed[b * tri + idx] = full[b * n * n + row * n + col];
}

__global__ static void k_transpose_pni(const float *in_pni, float *out_npi, int64_t naux, int64_t n, int64_t nocc) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t mu = (int64_t)blockIdx.y * blockDim.y + threadIdx.y;
    int64_t p = (int64_t)blockIdx.z;
    if (p >= naux || mu >= n || i >= nocc)
        return;
    out_npi[(mu * naux + p) * nocc + i] = in_pni[(p * n + mu) * nocc + i];
}

__global__ static void k_mp2_e2_reduce(const float *k_batch, const int *pair_ij, const float *eps_occ,
    const float *eps_virt, float *out_os, float *out_ss, int64_t nvirt, int64_t npairs, int64_t pair_off) {
    int64_t lp = (int64_t)blockIdx.x;
    int64_t p = pair_off + lp;
    if (p >= npairs)
        return;
    __shared__ float sm_os[256];
    __shared__ float sm_ss[256];
    int tid = threadIdx.x;
    int oi = pair_ij[2 * p], oj = pair_ij[2 * p + 1];
    float sym_wt = (oi == oj) ? 1.0f : 2.0f;
    float eij = eps_occ[oi] + eps_occ[oj];
    int64_t vv = nvirt * nvirt;
    const float *kmat = k_batch + p * vv;
    float aos = 0.0f, ass = 0.0f;
    for (int64_t idx = tid; idx < vv; idx += blockDim.x) {
        int64_t a = idx / nvirt, b = idx - a * nvirt;
        float kab = kmat[idx], kba = kmat[b * nvirt + a];
        float inv_d = 1.0f / (eij - eps_virt[a] - eps_virt[b]);
        aos = fmaf(kab * kab, inv_d, aos);
        ass = fmaf(kab * (kab - kba), inv_d, ass);
    }
    sm_os[tid] = aos;
    sm_ss[tid] = ass;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sm_os[tid] += sm_os[tid + s];
            sm_ss[tid] += sm_ss[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_os[lp] = sym_wt * sm_os[0];
        out_ss[lp] = sym_wt * sm_ss[0];
    }
}

__global__ static void k_xc_rho_grad(const float *phi, const float *dx, const float *dy, const float *dz,
    const float *xmat, float *rho_out, float *grad_out, int64_t n, int64_t np, int is_gga) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= np)
        return;
    float r = 0.0f, gx = 0.0f, gy = 0.0f, gz = 0.0f;
    for (int64_t mu = 0; mu < n; mu++) {
        int64_t idx = mu * np + p;
        float xv = xmat[idx];
        r = fmaf(phi[idx], xv, r);
        if (is_gga) {
            gx = fmaf(dx[idx], xv, gx);
            gy = fmaf(dy[idx], xv, gy);
            gz = fmaf(dz[idx], xv, gz);
        }
    }
    rho_out[p] = r;
    if (is_gga) {
        grad_out[p] = 2.0f * gx;
        grad_out[np + p] = 2.0f * gy;
        grad_out[2 * np + p] = 2.0f * gz;
    }
}

__global__ static void k_xc_weight_phi(const float *phi, const float *dx, const float *dy, const float *dz,
    const float *wr, const float *wgx, const float *wgy, const float *wgz, float *wphi, int64_t n, int64_t np,
    int is_gga) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t mu = (int64_t)blockIdx.y * blockDim.y + threadIdx.y;
    if (p >= np || mu >= n)
        return;
    int64_t idx = mu * np + p;
    if (is_gga) {
        float v = 0.5f * wr[p] * phi[idx];
        v = fmaf(wgx[p], dx[idx], v);
        v = fmaf(wgy[p], dy[idx], v);
        v = fmaf(wgz[p], dz[idx], v);
        wphi[idx] = v;
    } else {
        wphi[idx] = wr[p] * phi[idx];
    }
}

__global__ static void k_transpose_onv(
    const float *in_onv, float *out_ovn, int64_t nocc, int64_t naux, int64_t nvirt) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t a = (int64_t)blockIdx.y * blockDim.y + threadIdx.y;
    int64_t i = (int64_t)blockIdx.z;
    if (i < nocc && a < nvirt && p < naux)
        out_ovn[(i * nvirt + a) * naux + p] = in_onv[(i * naux + p) * nvirt + a];
}

__global__ static void k_pack_r_batch(const float *in_cnk, float *out_nck, int64_t cnt, int64_t n, int64_t k) {
    int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t c = (int64_t)blockIdx.y * blockDim.y + threadIdx.y;
    int64_t mu = (int64_t)blockIdx.z;
    if (mu < n && c < cnt && j < k)
        out_nck[(mu * cnt + c) * k + j] = in_cnk[(c * n + mu) * k + j];
}

__global__ static void k_unpack_half_batch(
    const float *in_flat, float *out_half, int64_t naux, int64_t n, int64_t cw, int64_t k, int64_t cl) {
    int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t p = (int64_t)blockIdx.y * blockDim.y + threadIdx.y;
    int64_t mu = (int64_t)blockIdx.z;
    if (mu < n && p < naux && j < k) {
        int64_t cwk = cw * k;
        out_half[(mu * naux + p) * k + j] = in_flat[(p * n + mu) * cwk + cl * k + j];
    }
}

__global__ static void k_mp2_e2_block(const float *k_blk, const float *eps_occ, const float *eps_virt, float *out_os,
    float *out_ss, int64_t i0, int64_t bi, int64_t j0, int64_t bj, int64_t nvirt, int64_t pair_offset) {
    int64_t tgid = (int64_t)blockIdx.x;
    int64_t li = 0, lj = 0;
    if (i0 == j0) {
        int64_t rem = tgid;
        while (li < bi && rem >= (bi - li)) {
            rem -= (bi - li);
            li++;
        }
        if (li >= bi)
            return;
        lj = li + rem;
    } else {
        if (tgid >= bi * bj)
            return;
        li = tgid / bj;
        lj = tgid - li * bj;
    }
    __shared__ float sm_os[256];
    __shared__ float sm_ss[256];
    int64_t gi = i0 + li, gj = j0 + lj;
    float sym_wt = (gi == gj) ? 1.0f : 2.0f;
    float eij = eps_occ[gi] + eps_occ[gj];
    int64_t ldk = bj * nvirt;
    int64_t row_base = li * nvirt;
    int64_t col_base = lj * nvirt;
    float acc_os = 0.0f, acc_ss = 0.0f;
    int lid = (int)threadIdx.x;
    int stride = (int)blockDim.x;
    for (int64_t a = 0; a < nvirt; a++) {
        float eija = eij - eps_virt[a];
        const float *row_a = k_blk + (row_base + a) * ldk + col_base;
        if (lid == 0) {
            float kaa = row_a[a];
            acc_os += (kaa * kaa) / (eija - eps_virt[a]);
        }
        for (int64_t b = a + 1 + lid; b < nvirt; b += stride) {
            float kab = row_a[b];
            float kba = k_blk[(row_base + b) * ldk + col_base + a];
            float inv_d = 1.0f / (eija - eps_virt[b]);
            float diff = kab - kba;
            acc_os += (kab * kab + kba * kba) * inv_d;
            acc_ss += (diff * diff) * inv_d;
        }
    }
    sm_os[lid] = acc_os;
    sm_ss[lid] = acc_ss;
    __syncthreads();
    for (int s = stride >> 1; s > 0; s >>= 1) {
        if (lid < s) {
            sm_os[lid] += sm_os[lid + s];
            sm_ss[lid] += sm_ss[lid + s];
        }
        __syncthreads();
    }
    if (lid == 0) {
        out_os[pair_offset + tgid] = sym_wt * sm_os[0];
        out_ss[pair_offset + tgid] = sym_wt * sm_ss[0];
    }
}

__global__ static void k_mp2_pair_amp(const float *k_blk, const float *eps_occ, const float *eps_virt, float *t_out,
    float *tt_out, int64_t i0, int64_t bi, int64_t j0, int64_t bj, int64_t nvirt, int has_tt) {
    int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t a = (int64_t)blockIdx.y * blockDim.y + threadIdx.y;
    int64_t p = (int64_t)blockIdx.z;
    if (b >= nvirt || a >= nvirt || p >= bi * bj)
        return;
    int64_t li = p / bj, lj = p - li * bj;
    int64_t ldk = bj * nvirt;
    int64_t idx = (li * nvirt + a) * ldk + lj * nvirt + b;
    float inv_d = 1.0f / (eps_occ[i0 + li] + eps_occ[j0 + lj] - eps_virt[a] - eps_virt[b]);
    float tab = k_blk[idx] * inv_d;
    t_out[idx] = tab;
    if (has_tt) {
        int64_t idx_t = (li * nvirt + b) * ldk + lj * nvirt + a;
        tt_out[idx] = 2.0f * tab - k_blk[idx_t] * inv_d;
    }
}

__global__ static void k_reduce_sum_sym(
    const float *partials, float *out_mat, int64_t n, int64_t nchunks, int add_transpose) {
    int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t i = (int64_t)blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || j >= n)
        return;
    int64_t nn = n * n;
    int64_t ij = i * n + j;
    int64_t ji = j * n + i;
    float acc = 0.0f;
    for (int64_t c = 0; c < nchunks; c++) {
        acc += partials[c * nn + ij];
        if (add_transpose)
            acc += partials[c * nn + ji];
    }
    out_mat[ij] = acc;
}

__global__ static void k_mp2_pair_amp_sym(const float *k_blk, const float *eps_occ, const float *eps_virt, float *t_all,
    float *tt_all, int64_t i0, int64_t bi, int64_t j0, int64_t bj, int64_t nocc, int64_t nvirt) {
    int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t a = (int64_t)blockIdx.y * blockDim.y + threadIdx.y;
    int64_t p = (int64_t)blockIdx.z;
    if (b >= nvirt || a >= nvirt || p >= bi * bj)
        return;
    int64_t li = p / bj, lj = p - li * bj;
    int64_t ii = i0 + li, jj = j0 + lj;
    if (ii > jj)
        return;
    int64_t ldk = bj * nvirt;
    int64_t idx = (li * nvirt + a) * ldk + lj * nvirt + b;
    int64_t idx_t = (li * nvirt + b) * ldk + lj * nvirt + a;
    float inv_d = 1.0f / (eps_occ[ii] + eps_occ[jj] - eps_virt[a] - eps_virt[b]);
    float tab = k_blk[idx] * inv_d;
    float tba = k_blk[idx_t] * inv_d;
    float ttab = 2.0f * tab - tba;
    int64_t ov = nocc * nvirt;
    int64_t dst1 = (ii * nvirt + a) * ov + (jj * nvirt + b);
    t_all[dst1] = tab;
    tt_all[dst1] = ttab;
    if (ii < jj) {
        int64_t dst2 = (jj * nvirt + b) * ov + (ii * nvirt + a);
        t_all[dst2] = tab;
        tt_all[dst2] = ttab;
    }
}

__global__ static void k_reduce_sum_axis0(
    const float *in_batched, float *out_acc, int64_t nbatch, int64_t nelem, float beta) {
    int64_t gid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= nelem)
        return;
    float acc = (beta != 0.0f) ? (beta * out_acc[gid]) : 0.0f;
    for (int64_t b = 0; b < nbatch; b++)
        acc += in_batched[b * nelem + gid];
    out_acc[gid] = acc;
}

__global__ static void k_td_mo_assemble(const float *eps_occ, const float *eps_virt, const float *trial_x,
    const float *j_mo, const float *ka_mo, const float *kb_mo, float *out_apb, float *out_amb, int64_t cnt,
    int64_t nocc, int64_t nvirt, float exx, int has_j, int paired, int write_amb) {
    int64_t dim = nocc * nvirt;
    int64_t gid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= cnt * dim)
        return;
    int64_t rem = gid % dim;
    int64_t i = rem / nvirt;
    int64_t a = rem - i * nvirt;
    float d = (eps_virt[a] - eps_occ[i]) * trial_x[gid];
    float jv = has_j ? j_mo[gid] : 0.0f;
    float apb = d + jv;
    float amb = d;
    if (exx != 0.0f) {
        float ka = ka_mo[gid];
        if (paired) {
            float kb = kb_mo[gid];
            apb -= exx * (ka + kb);
            amb -= exx * (ka - kb);
        } else {
            apb -= exx * ka;
        }
    }
    out_apb[gid] = apb;
    if (write_amb)
        out_amb[gid] = amb;
}

__global__ static void k_sym_dot_rows(
    const float *a, const float *b, float *out_mat, int64_t n, int64_t k, float alpha) {
    int64_t pid = (int64_t)blockIdx.x;
    int64_t i = 0, j = 0, acc = 0;
    for (int64_t r = 0; r < n; r++) {
        int64_t cnt = n - r;
        if (pid < acc + cnt) {
            i = r;
            j = r + (pid - acc);
            break;
        }
        acc += cnt;
    }
    float s = 0.0f;
    for (int64_t e = (int64_t)threadIdx.x; e < k; e += (int64_t)blockDim.x)
        s += a[i * k + e] * b[j * k + e];
    __shared__ float sm[256];
    sm[threadIdx.x] = s;
    __syncthreads();
    for (unsigned off = 128u; off > 0u; off >>= 1u) {
        if (threadIdx.x < off)
            sm[threadIdx.x] += sm[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float val = alpha * sm[0];
        out_mat[i * n + j] = val;
        if (i < j)
            out_mat[j * n + i] = val;
    }
}

__global__ static void k_transpose_pin(const float *in_pnk, float *out_pkn, int64_t naux, int64_t n, int64_t k) {
    int64_t mu = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t i = (int64_t)blockIdx.y * blockDim.y + threadIdx.y;
    int64_t p = (int64_t)blockIdx.z;
    if (p < naux && i < k && mu < n)
        out_pkn[(p * k + i) * n + mu] = in_pnk[(p * n + mu) * k + i];
}

__global__ static void k_xc_weight_phi_t(const float *phi, const float *dx, const float *dy, const float *dz,
    const float *wr, const float *wgx, const float *wgy, const float *wgz, float *phi_t, float *wphi_t, int64_t n,
    int64_t np, int is_gga) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t mu = (int64_t)blockIdx.y * blockDim.y + threadIdx.y;
    if (p >= np || mu >= n)
        return;
    int64_t idx = mu * np + p;
    int64_t oidx = p * n + mu;
    float ph = phi[idx];
    phi_t[oidx] = ph;
    if (is_gga)
        wphi_t[oidx] = 0.5f * wr[p] * ph + wgx[p] * dx[idx] + wgy[p] * dy[idx] + wgz[p] * dz[idx];
    else
        wphi_t[oidx] = wr[p] * ph;
}

__global__ static void k_sym_add_t(const float *in_mat, float *out_mat, int64_t n) {
    int64_t col = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t row = (int64_t)blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n || col >= n)
        return;
    out_mat[row * n + col] = in_mat[row * n + col] + in_mat[col * n + row];
}

extern "C" int gdft_gpu_hip_available(void) {
    int count = 0;
    return (hipGetDeviceCount(&count) == hipSuccess && count > 0) ? 1 : 0;
}

static inline int hip_check(hipError_t e, char *err, size_t cap) {
    if (e != hipSuccess) {
        gdft_gpu_set_err(err, cap, hipGetErrorString(e));
        return GDFT_GPU_BACKEND_ERR;
    }
    return GDFT_GPU_OK;
}

static void hip_shutdown(void *ctx);

static int hip_init(int device_index, void **out_ctx, gdft_gpu_info *info, char *err, size_t cap) {
    GDFT_SPAN_STAGE(sp, "gpu", "hip_init");
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        gdft_gpu_set_err(err, cap, "no HIP device available");
        return GDFT_GPU_UNAVAILABLE;
    }
    int did = (device_index >= 0 && device_index < count) ? device_index : 0;
    if (hipSetDevice(did) != hipSuccess) {
        gdft_gpu_set_err(err, cap, "hipSetDevice failed");
        return GDFT_GPU_BACKEND_ERR;
    }
    hip_ctx *c = (hip_ctx *)calloc(1, sizeof(hip_ctx));
    if (!c)
        return GDFT_GPU_OOM;
    c->dev_id = did;
    c->mp2_cap = 1024;
    c->host_os = (float *)malloc(c->mp2_cap * sizeof(float));
    c->host_ss = (float *)malloc(c->mp2_cap * sizeof(float));
    if (hipStreamCreate(&c->stream) != hipSuccess || rocblas_create_handle(&c->rblas) != rocblas_status_success ||
        rocblas_set_stream(c->rblas, c->stream) != rocblas_status_success ||
        hipMalloc(&c->dot_partials, 64 * sizeof(float)) != hipSuccess ||
        hipMalloc(&c->mp2_os, c->mp2_cap * sizeof(float)) != hipSuccess ||
        hipMalloc(&c->mp2_ss, c->mp2_cap * sizeof(float)) != hipSuccess || !c->host_os || !c->host_ss) {
        if (c->dot_partials) hipFree(c->dot_partials);
        if (c->mp2_os) hipFree(c->mp2_os);
        if (c->mp2_ss) hipFree(c->mp2_ss);
        free(c->host_os);
        free(c->host_ss);
        if (c->rblas) rocblas_destroy_handle(c->rblas);
        if (c->stream) hipStreamDestroy(c->stream);
        free(c);
        gdft_gpu_set_err(err, cap, "HIP context initialization failed");
        return GDFT_GPU_BACKEND_ERR;
    }
    if (info) {
        hipDeviceProp_t prop;
        if (hipGetDeviceProperties(&prop, did) != hipSuccess) {
            hip_shutdown(c);
            gdft_gpu_set_err(err, cap, "hipGetDeviceProperties failed");
            return GDFT_GPU_BACKEND_ERR;
        }
        memset(info, 0, sizeof(*info));
        info->backend = GDFT_GPU_BACKEND_HIP;
        info->device_index = did;
        info->unified_memory = prop.integrated ? 1 : 0;
        info->compute_units = prop.multiProcessorCount;
        info->max_threads_per_group = prop.maxThreadsPerBlock;
        info->fp16_supported = 1;
        info->vram_bytes = (uint64_t)prop.totalGlobalMem;
        info->max_buffer_bytes = (uint64_t)prop.totalGlobalMem;
        strncpy(info->name, prop.name, sizeof(info->name) - 1);
    }
    *out_ctx = c;
    return GDFT_GPU_OK;
}

static void hip_shutdown(void *ctx) {
    if (!ctx)
        return;
    hip_ctx *c = (hip_ctx *)ctx;
    hipStreamSynchronize(c->stream);
    hipFree(c->dot_partials);
    hipFree(c->mp2_os);
    hipFree(c->mp2_ss);
    free(c->host_os);
    free(c->host_ss);
    rocblas_destroy_handle(c->rblas);
    hipStreamDestroy(c->stream);
    free(c);
}

static int hip_sync(void *ctx, uint64_t *out_gpu_ns, char *err, size_t cap) {
    hip_ctx *c = (hip_ctx *)ctx;
    hipError_t e = hipStreamSynchronize(c->stream);
    if (out_gpu_ns)
        *out_gpu_ns = 0;
    if (e != hipSuccess) {
        gdft_gpu_set_err(err, cap, hipGetErrorString(e));
        return GDFT_GPU_BACKEND_ERR;
    }
    return GDFT_GPU_OK;
}

static int hip_alloc(void *ctx, size_t bytes, void **out_handle, void **out_host_ptr, char *err, size_t cap) {
    (void)ctx;
    void *ptr = NULL;
    hipError_t e = hipMalloc(&ptr, bytes > 0 ? bytes : 16);
    if (e != hipSuccess) {
        gdft_gpu_set_err(err, cap, hipGetErrorString(e));
        return GDFT_GPU_OOM;
    }
    *out_handle = ptr;
    *out_host_ptr = NULL;
    return GDFT_GPU_OK;
}

static int hip_wrap_host(
    void *ctx, void *host_ptr, size_t bytes, void **out_handle, void **out_mapped_ptr, char *err, size_t cap) {
    int rc = hip_alloc(ctx, bytes, out_handle, out_mapped_ptr, err, cap);
    if (rc != GDFT_GPU_OK)
        return rc;
    if (bytes > 0) {
        hipError_t e = hipMemcpy(*out_handle, host_ptr, bytes, hipMemcpyHostToDevice);
        if (e != hipSuccess) {
            hipFree(*out_handle);
            *out_handle = NULL;
            gdft_gpu_set_err(err, cap, hipGetErrorString(e));
            return GDFT_GPU_BACKEND_ERR;
        }
    }
    return GDFT_GPU_OK;
}

static void hip_free_buf(void *ctx, void *handle) {
    (void)ctx;
    if (handle)
        hipFree(handle);
}

static int hip_upload(void *ctx, void *dst, const void *src, size_t bytes, char *err, size_t cap) {
    hip_ctx *c = (hip_ctx *)ctx;
    hipError_t e = hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, c->stream);
    if (e != hipSuccess) {
        gdft_gpu_set_err(err, cap, hipGetErrorString(e));
        return GDFT_GPU_BACKEND_ERR;
    }
    return GDFT_GPU_OK;
}

static int hip_download(
    void *ctx, void *dst, void *src, size_t bytes, uint64_t *out_gpu_ns, char *err, size_t cap) {
    hip_ctx *c = (hip_ctx *)ctx;
    hipError_t e = hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, c->stream);
    if (e == hipSuccess)
        e = hipStreamSynchronize(c->stream);
    if (out_gpu_ns)
        *out_gpu_ns = 0;
    if (e != hipSuccess) {
        gdft_gpu_set_err(err, cap, hipGetErrorString(e));
        return GDFT_GPU_BACKEND_ERR;
    }
    return GDFT_GPU_OK;
}

static int hip_zero(void *ctx, void *h, size_t bytes, char *err, size_t cap) {
    hip_ctx *c = (hip_ctx *)ctx;
    hipError_t e = hipMemsetAsync(h, 0, bytes, c->stream);
    if (e != hipSuccess) {
        gdft_gpu_set_err(err, cap, hipGetErrorString(e));
        return GDFT_GPU_BACKEND_ERR;
    }
    return GDFT_GPU_OK;
}

static int hip_copy_offset(
    void *ctx, void *dst, size_t dst_off, void *src, size_t src_off, size_t bytes, char *err, size_t cap) {
    hip_ctx *c = (hip_ctx *)ctx;
    hipError_t e = hipMemcpyAsync(
        (char *)dst + dst_off, (const char *)src + src_off, bytes, hipMemcpyDeviceToDevice, c->stream);
    if (e != hipSuccess) {
        gdft_gpu_set_err(err, cap, hipGetErrorString(e));
        return GDFT_GPU_BACKEND_ERR;
    }
    return GDFT_GPU_OK;
}

static int hip_copy(void *ctx, void *dst, void *src, size_t bytes, char *err, size_t cap) {
    return hip_copy_offset(ctx, dst, 0, src, 0, bytes, err, cap);
}

static int hip_sgemm(void *ctx, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha, void *a,
    int64_t lda, void *b, int64_t ldb, float beta, void *c_h, int64_t ldc, char *err, size_t cap) {
    GDFT_SPAN_STAGE(sp, "gpu", "hip_sgemm");
    hip_ctx *c = (hip_ctx *)ctx;
    rocblas_operation op_b = trans_b ? rocblas_operation_transpose : rocblas_operation_none;
    rocblas_operation op_a = trans_a ? rocblas_operation_transpose : rocblas_operation_none;
    rocblas_status st = rocblas_sgemm(c->rblas, op_b, op_a, (rocblas_int)n, (rocblas_int)m, (rocblas_int)k, &alpha,
        (const float *)b, (rocblas_int)ldb, (const float *)a, (rocblas_int)lda, &beta, (float *)c_h, (rocblas_int)ldc);
    if (st != rocblas_status_success) {
        gdft_gpu_set_err(err, cap, "rocblas_sgemm failed");
        return GDFT_GPU_BACKEND_ERR;
    }
    return GDFT_GPU_OK;
}

static int hip_sgemm_offset(void *ctx, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
    float alpha, void *a, size_t a_off, int64_t lda, void *b, size_t b_off, int64_t ldb, float beta, void *c,
    size_t c_off, int64_t ldc, char *err, size_t cap) {
    return hip_sgemm(ctx, trans_a, trans_b, m, n, k, alpha, (char *)a + a_off, lda, (char *)b + b_off, ldb, beta,
        (char *)c + c_off, ldc, err, cap);
}

static int hip_ssyrk(void *ctx, int uplo_lower, int trans, int64_t n, int64_t k, float alpha, void *a, int64_t lda,
    float beta, void *c_h, int64_t ldc, char *err, size_t cap) {
    GDFT_SPAN_STAGE(sp, "gpu", "hip_ssyrk");
    (void)uplo_lower;
    return hip_sgemm(ctx, trans ? 1 : 0, trans ? 0 : 1, n, n, k, alpha, a, lda, a, lda, beta, c_h, ldc, err, cap);
}

static int hip_sgemm_strided_batched(void *ctx, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, float alpha,
    void *a, int64_t lda, int64_t stride_a, void *b, int64_t ldb, int64_t stride_b, float beta, void *c_h, int64_t ldc,
    int64_t stride_c, int64_t batch_count, char *err, size_t cap) {
    hip_ctx *c = (hip_ctx *)ctx;
    rocblas_operation op_b = trans_b ? rocblas_operation_transpose : rocblas_operation_none;
    rocblas_operation op_a = trans_a ? rocblas_operation_transpose : rocblas_operation_none;
    rocblas_status st = rocblas_sgemm_strided_batched(c->rblas, op_b, op_a, (rocblas_int)n, (rocblas_int)m,
        (rocblas_int)k, &alpha, (const float *)b, (rocblas_int)ldb, stride_b, (const float *)a, (rocblas_int)lda,
        stride_a, &beta, (float *)c_h, (rocblas_int)ldc, stride_c, (rocblas_int)batch_count);
    if (st != rocblas_status_success) {
        gdft_gpu_set_err(err, cap, "rocblas_sgemm_strided_batched failed");
        return GDFT_GPU_BACKEND_ERR;
    }
    return GDFT_GPU_OK;
}

static int hip_dgemm(void *ctx, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, double alpha, void *a,
    int64_t lda, void *b, int64_t ldb, double beta, void *c_h, int64_t ldc, char *err, size_t cap) {
    GDFT_SPAN_STAGE(sp, "gpu", "hip_dgemm");
    hip_ctx *c = (hip_ctx *)ctx;
    rocblas_operation op_b = trans_b ? rocblas_operation_transpose : rocblas_operation_none;
    rocblas_operation op_a = trans_a ? rocblas_operation_transpose : rocblas_operation_none;
    rocblas_status st = rocblas_dgemm(c->rblas, op_b, op_a, (rocblas_int)n, (rocblas_int)m, (rocblas_int)k, &alpha,
        (const double *)b, (rocblas_int)ldb, (const double *)a, (rocblas_int)lda, &beta, (double *)c_h, (rocblas_int)ldc);
    if (st != rocblas_status_success) {
        gdft_gpu_set_err(err, cap, "rocblas_dgemm failed");
        return GDFT_GPU_BACKEND_ERR;
    }
    return GDFT_GPU_OK;
}

static int hip_dsyrk(void *ctx, int uplo_lower, int trans, int64_t n, int64_t k, double alpha, void *a, int64_t lda,
    double beta, void *c_h, int64_t ldc, char *err, size_t cap) {
    GDFT_SPAN_STAGE(sp, "gpu", "hip_dsyrk");
    hip_ctx *c = (hip_ctx *)ctx;
    rocblas_fill uplo = uplo_lower ? rocblas_fill_upper : rocblas_fill_lower;
    rocblas_operation op = trans ? rocblas_operation_none : rocblas_operation_transpose;
    rocblas_status st = rocblas_dsyrk(c->rblas, uplo, op, (rocblas_int)n, (rocblas_int)k, &alpha, (const double *)a,
        (rocblas_int)lda, &beta, (double *)c_h, (rocblas_int)ldc);
    if (st != rocblas_status_success) {
        gdft_gpu_set_err(err, cap, "rocblas_dsyrk failed");
        return GDFT_GPU_BACKEND_ERR;
    }
    return GDFT_GPU_OK;
}

static int hip_dgemm_strided_batched(void *ctx, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k, double alpha,
    void *a, int64_t lda, int64_t stride_a, void *b, int64_t ldb, int64_t stride_b, double beta, void *c_h, int64_t ldc,
    int64_t stride_c, int64_t batch_count, char *err, size_t cap) {
    hip_ctx *c = (hip_ctx *)ctx;
    rocblas_operation op_b = trans_b ? rocblas_operation_transpose : rocblas_operation_none;
    rocblas_operation op_a = trans_a ? rocblas_operation_transpose : rocblas_operation_none;
    rocblas_status st = rocblas_dgemm_strided_batched(c->rblas, op_b, op_a, (rocblas_int)n, (rocblas_int)m,
        (rocblas_int)k, &alpha, (const double *)b, (rocblas_int)ldb, stride_b, (const double *)a, (rocblas_int)lda,
        stride_a, &beta, (double *)c_h, (rocblas_int)ldc, stride_c, (rocblas_int)batch_count);
    if (st != rocblas_status_success) {
        gdft_gpu_set_err(err, cap, "rocblas_dgemm_strided_batched failed");
        return GDFT_GPU_BACKEND_ERR;
    }
    return GDFT_GPU_OK;
}

static int hip_axpy(void *ctx, int64_t n, float alpha, void *x, void *y, char *err, size_t cap) {
    (void)err;
    (void)cap;
    hip_ctx *c = (hip_ctx *)ctx;
    hipLaunchKernelGGL(k_axpy, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, c->stream, (const float *)x,
        (float *)y, alpha, n);
    return GDFT_GPU_OK;
}

static int hip_scale(void *ctx, int64_t n, float alpha, void *x, char *err, size_t cap) {
    (void)err;
    (void)cap;
    hip_ctx *c = (hip_ctx *)ctx;
    hipLaunchKernelGGL(
        k_scale, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, c->stream, (float *)x, alpha, n);
    return GDFT_GPU_OK;
}

static int hip_hadamard(void *ctx, int64_t n, void *a, void *b, void *out, char *err, size_t cap) {
    (void)err;
    (void)cap;
    hip_ctx *c = (hip_ctx *)ctx;
    hipLaunchKernelGGL(k_hadamard, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, c->stream, (const float *)a,
        (const float *)b, (float *)out, n);
    return GDFT_GPU_OK;
}

static int hip_inv_sqrt(void *ctx, int64_t n, void *x, void *y, char *err, size_t cap) {
    (void)err;
    (void)cap;
    hip_ctx *c = (hip_ctx *)ctx;
    hipLaunchKernelGGL(k_inv_sqrt, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, c->stream, (const float *)x,
        (float *)y, n);
    return GDFT_GPU_OK;
}

static int hip_reduce_dot(
    void *ctx, int64_t n, void *x, void *y, float *out_dot, uint64_t *out_gpu_ns, char *err, size_t cap) {
    hip_ctx *c = (hip_ctx *)ctx;
    hipLaunchKernelGGL(k_reduce_dot, dim3(64), dim3(256), 0, c->stream, (const float *)x, (const float *)y,
        c->dot_partials, n);
    hipError_t e = hipGetLastError();
    float host[64];
    if (e == hipSuccess)
        e = hipMemcpyAsync(host, c->dot_partials, 64 * sizeof(float), hipMemcpyDeviceToHost, c->stream);
    if (e == hipSuccess)
        e = hipStreamSynchronize(c->stream);
    if (out_gpu_ns)
        *out_gpu_ns = 0;
    if (e != hipSuccess) {
        gdft_gpu_set_err(err, cap, hipGetErrorString(e));
        return GDFT_GPU_BACKEND_ERR;
    }
    float s = 0.0f;
    for (int i = 0; i < 64; i++)
        s += host[i];
    *out_dot = s;
    return GDFT_GPU_OK;
}
static int hip_sym_unpack(void *ctx, int64_t n, int64_t nb, void *packed, void *full, char *err, size_t cap) {
    (void)err;
    (void)cap;
    hip_ctx *c = (hip_ctx *)ctx;
    dim3 blk(16, 16, 1), grd((unsigned)((n + 15) / 16), (unsigned)((n + 15) / 16), (unsigned)nb);
    hipLaunchKernelGGL(k_sym_unpack, grd, blk, 0, c->stream, (const float *)packed, (float *)full, n, nb);
    return GDFT_GPU_OK;
}

static int hip_sym_pack(void *ctx, int64_t n, int64_t nb, void *full, void *packed, char *err, size_t cap) {
    (void)err;
    (void)cap;
    hip_ctx *c = (hip_ctx *)ctx;
    int64_t tri = n * (n + 1) / 2;
    dim3 grd((unsigned)((tri + 255) / 256), (unsigned)nb, 1);
    hipLaunchKernelGGL(k_sym_pack, grd, dim3(256), 0, c->stream, (const float *)full, (float *)packed, n, nb);
    return GDFT_GPU_OK;
}

static int hip_transpose_pni(
    void *ctx, int64_t naux, int64_t n, int64_t nocc, void *in_pni, void *out_npi, char *err, size_t cap) {
    (void)err;
    (void)cap;
    hip_ctx *c = (hip_ctx *)ctx;
    dim3 blk(16, 16, 1), grd((unsigned)((nocc + 15) / 16), (unsigned)((n + 15) / 16), (unsigned)naux);
    hipLaunchKernelGGL(k_transpose_pni, grd, blk, 0, c->stream, (const float *)in_pni, (float *)out_npi, naux, n, nocc);
    return GDFT_GPU_OK;
}

static int hip_mp2_e2_reduce(void *ctx, int64_t nvirt, int64_t npairs, void *k_batch, void *pair_ij, void *eps_occ,
    void *eps_virt, double *out_e_os, double *out_e_ss, uint64_t *out_gpu_ns, char *err, size_t cap) {
    hip_ctx *c = (hip_ctx *)ctx;
    double sos = 0.0, sss = 0.0;
    for (int64_t off = 0; off < npairs; off += (int64_t)c->mp2_cap) {
        int64_t chunk = npairs - off;
        if (chunk > (int64_t)c->mp2_cap)
            chunk = (int64_t)c->mp2_cap;
        hipLaunchKernelGGL(k_mp2_e2_reduce, dim3((unsigned)chunk), dim3(256), 0, c->stream, (const float *)k_batch,
            (const int *)pair_ij, (const float *)eps_occ, (const float *)eps_virt, c->mp2_os, c->mp2_ss, nvirt, npairs,
            off);
        hipError_t e = hipGetLastError();
        if (e == hipSuccess)
            e = hipMemcpyAsync(c->host_os, c->mp2_os, (size_t)chunk * sizeof(float), hipMemcpyDeviceToHost, c->stream);
        if (e == hipSuccess)
            e = hipMemcpyAsync(c->host_ss, c->mp2_ss, (size_t)chunk * sizeof(float), hipMemcpyDeviceToHost, c->stream);
        if (e == hipSuccess)
            e = hipStreamSynchronize(c->stream);
        if (e != hipSuccess) {
            gdft_gpu_set_err(err, cap, hipGetErrorString(e));
            return GDFT_GPU_BACKEND_ERR;
        }
        for (int64_t p = 0; p < chunk; p++) {
            sos += (double)c->host_os[p];
            sss += (double)c->host_ss[p];
        }
    }
    if (out_gpu_ns)
        *out_gpu_ns = 0;
    *out_e_os = sos;
    *out_e_ss = sss;
    return GDFT_GPU_OK;
}

static int hip_xc_rho_grad(void *ctx, int64_t n, int64_t np, int is_gga, void *phi, void *dx, void *dy, void *dz,
    void *xmat, void *rho_out, void *grad_out, char *err, size_t cap) {
    (void)err;
    (void)cap;
    hip_ctx *c = (hip_ctx *)ctx;
    hipLaunchKernelGGL(k_xc_rho_grad, dim3((unsigned)((np + 255) / 256)), dim3(256), 0, c->stream, (const float *)phi,
        (const float *)dx, (const float *)dy, (const float *)dz, (const float *)xmat, (float *)rho_out,
        (float *)grad_out, n, np, is_gga);
    return GDFT_GPU_OK;
}

static int hip_xc_weight_phi(void *ctx, int64_t n, int64_t np, int is_gga, void *phi, void *dx, void *dy, void *dz,
    void *wr, void *wgx, void *wgy, void *wgz, void *wphi, char *err, size_t cap) {
    (void)err;
    (void)cap;
    hip_ctx *c = (hip_ctx *)ctx;
    dim3 blk(32, 8, 1), grd((unsigned)((np + 31) / 32), (unsigned)((n + 7) / 8), 1);
    hipLaunchKernelGGL(k_xc_weight_phi, grd, blk, 0, c->stream, (const float *)phi, (const float *)dx,
        (const float *)dy, (const float *)dz, (const float *)wr, (const float *)wgx, (const float *)wgy,
        (const float *)wgz, (float *)wphi, n, np, is_gga);
    return GDFT_GPU_OK;
}

static int hip_symmetrize_add_t(void *ctx, int64_t n, void *in_m, void *out_m, char *err, size_t cap) {
    (void)err;
    (void)cap;
    hip_ctx *c = (hip_ctx *)ctx;
    dim3 blk(16, 16, 1), grd((unsigned)((n + 15) / 16), (unsigned)((n + 15) / 16), 1);
    hipLaunchKernelGGL(k_sym_add_t, grd, blk, 0, c->stream, (const float *)in_m, (float *)out_m, n);
    return GDFT_GPU_OK;
}

static int hip_transpose_onv(
    void *ctx, int64_t nocc, int64_t naux, int64_t nvirt, void *in_h, void *out_h, char *err, size_t cap) {
    (void)err;
    (void)cap;
    hip_ctx *c = (hip_ctx *)ctx;
    dim3 blk(16, 16, 1);
    dim3 grd((unsigned)((naux + 15) / 16), (unsigned)((nvirt + 15) / 16), (unsigned)nocc);
    k_transpose_onv<<<grd, blk, 0, c->stream>>>((const float *)in_h, (float *)out_h, nocc, naux, nvirt);
    return GDFT_GPU_OK;
}

static int hip_pack_r_batch(
    void *ctx, int64_t cnt, int64_t n, int64_t k, void *in_h, void *out_h, char *err, size_t cap) {
    (void)err;
    (void)cap;
    hip_ctx *c = (hip_ctx *)ctx;
    dim3 blk(16, 16, 1);
    dim3 grd((unsigned)((k + 15) / 16), (unsigned)((cnt + 15) / 16), (unsigned)n);
    k_pack_r_batch<<<grd, blk, 0, c->stream>>>((const float *)in_h, (float *)out_h, cnt, n, k);
    return GDFT_GPU_OK;
}

static int hip_unpack_half_batch(void *ctx, int64_t naux, int64_t n, int64_t cw, int64_t k, int64_t cl, void *in_h,
    void *out_h, char *err, size_t cap) {
    (void)err;
    (void)cap;
    hip_ctx *c = (hip_ctx *)ctx;
    dim3 blk(16, 16, 1);
    dim3 grd((unsigned)((k + 15) / 16), (unsigned)((naux + 15) / 16), (unsigned)n);
    k_unpack_half_batch<<<grd, blk, 0, c->stream>>>((const float *)in_h, (float *)out_h, naux, n, cw, k, cl);
    return GDFT_GPU_OK;
}

static int hip_mp2_e2_block(void *ctx, int64_t i0, int64_t bi, int64_t j0, int64_t bj, int64_t nvirt, void *k_h,
    void *eo_h, void *ev_h, void *os_h, void *ss_h, int64_t pair_offset, char *err, size_t cap) {
    (void)err;
    (void)cap;
    hip_ctx *c = (hip_ctx *)ctx;
    unsigned ntg = (unsigned)((i0 == j0) ? (bi * (bi + 1) / 2) : (bi * bj));
    k_mp2_e2_block<<<ntg, 256, 0, c->stream>>>((const float *)k_h, (const float *)eo_h, (const float *)ev_h,
        (float *)os_h, (float *)ss_h, i0, bi, j0, bj, nvirt, pair_offset);
    return GDFT_GPU_OK;
}

static int hip_mp2_pair_amp(void *ctx, int64_t i0, int64_t bi, int64_t j0, int64_t bj, int64_t nvirt, void *k_h,
    void *eo_h, void *ev_h, void *t_h, void *tt_h, char *err, size_t cap) {
    (void)err;
    (void)cap;
    hip_ctx *c = (hip_ctx *)ctx;
    dim3 blk(16, 16, 1);
    dim3 grd((unsigned)((nvirt + 15) / 16), (unsigned)((nvirt + 15) / 16), (unsigned)(bi * bj));
    k_mp2_pair_amp<<<grd, blk, 0, c->stream>>>((const float *)k_h, (const float *)eo_h, (const float *)ev_h,
        (float *)t_h, (float *)tt_h, i0, bi, j0, bj, nvirt, tt_h ? 1 : 0);
    return GDFT_GPU_OK;
}

static int hip_reduce_sum_sym(
    void *ctx, int64_t n, int64_t nchunks, int add_transpose, void *partials_h, void *out_h, char *err, size_t cap) {
    (void)err;
    (void)cap;
    hip_ctx *c = (hip_ctx *)ctx;
    dim3 blk(16, 16, 1);
    dim3 grd((unsigned)((n + 15) / 16), (unsigned)((n + 15) / 16), 1);
    k_reduce_sum_sym<<<grd, blk, 0, c->stream>>>((const float *)partials_h, (float *)out_h, n, nchunks, add_transpose);
    return GDFT_GPU_OK;
}

static int hip_transpose_pin(
    void *ctx, int64_t naux, int64_t n, int64_t k, void *in_h, void *out_h, char *err, size_t cap) {
    (void)err;
    (void)cap;
    hip_ctx *c = (hip_ctx *)ctx;
    dim3 blk(16, 16, 1);
    dim3 grd((unsigned)((n + 15) / 16), (unsigned)((k + 15) / 16), (unsigned)naux);
    k_transpose_pin<<<grd, blk, 0, c->stream>>>((const float *)in_h, (float *)out_h, naux, n, k);
    return GDFT_GPU_OK;
}

static int hip_xc_weight_phi_t(void *ctx, int64_t n, int64_t np, int is_gga, void *phi_h, void *dx_h, void *dy_h,
    void *dz_h, void *wr_h, void *wgx_h, void *wgy_h, void *wgz_h, void *phi_t_h, void *wphi_t_h, char *err,
    size_t cap) {
    (void)err;
    (void)cap;
    hip_ctx *c = (hip_ctx *)ctx;
    dim3 blk(16, 16, 1);
    dim3 grd((unsigned)((np + 15) / 16), (unsigned)((n + 15) / 16), 1);
    k_xc_weight_phi_t<<<grd, blk, 0, c->stream>>>((const float *)phi_h, (const float *)dx_h, (const float *)dy_h,
        (const float *)dz_h, (const float *)wr_h, (const float *)wgx_h, (const float *)wgy_h, (const float *)wgz_h,
        (float *)phi_t_h, (float *)wphi_t_h, n, np, is_gga);
    return GDFT_GPU_OK;
}

static int hip_mp2_pair_amp_sym(void *ctx, int64_t i0, int64_t bi, int64_t j0, int64_t bj, int64_t nocc, int64_t nvirt,
    void *k_h, void *eo_h, void *ev_h, void *t_h, void *tt_h, char *err, size_t cap) {
    hip_ctx *c = (hip_ctx *)ctx;
    dim3 blk(16, 16, 1);
    dim3 grd((unsigned)((nvirt + 15) / 16), (unsigned)((nvirt + 15) / 16), (unsigned)(bi * bj));
    k_mp2_pair_amp_sym<<<grd, blk, 0, c->stream>>>((const float *)k_h, (const float *)eo_h, (const float *)ev_h,
        (float *)t_h, (float *)tt_h, i0, bi, j0, bj, nocc, nvirt);
    return hip_check(hipGetLastError(), err, cap);
}

static int hip_reduce_sum_axis0(
    void *ctx, int64_t nbatch, int64_t nelem, float beta, void *in_h, void *out_h, char *err, size_t cap) {
    hip_ctx *c = (hip_ctx *)ctx;
    int blk = 256;
    int grd = (int)((nelem + blk - 1) / blk);
    k_reduce_sum_axis0<<<grd, blk, 0, c->stream>>>((const float *)in_h, (float *)out_h, nbatch, nelem, beta);
    return hip_check(hipGetLastError(), err, cap);
}

static int hip_td_mo_assemble(void *ctx, int64_t cnt, int64_t nocc, int64_t nvirt, float exx, int has_j, int paired,
    void *eo_h, void *ev_h, void *x_h, void *j_h, void *ka_h, void *kb_h, void *apb_h, void *amb_h, char *err,
    size_t cap) {
    hip_ctx *c = (hip_ctx *)ctx;
    int64_t tot = cnt * nocc * nvirt;
    int blk = 256;
    int grd = (int)((tot + blk - 1) / blk);
    k_td_mo_assemble<<<grd, blk, 0, c->stream>>>((const float *)eo_h, (const float *)ev_h, (const float *)x_h,
        (const float *)(j_h ? j_h : x_h), (const float *)(ka_h ? ka_h : x_h), (const float *)(kb_h ? kb_h : x_h),
        (float *)apb_h, (float *)(amb_h ? amb_h : apb_h), cnt, nocc, nvirt, exx, has_j, paired,
        (paired && amb_h) ? 1 : 0);
    return hip_check(hipGetLastError(), err, cap);
}

static int hip_sym_dot_rows(
    void *ctx, int64_t n, int64_t k, float alpha, void *a_h, void *b_h, void *out_h, char *err, size_t cap) {
    hip_ctx *c = (hip_ctx *)ctx;
    int grd = (int)(n * (n + 1) / 2);
    k_sym_dot_rows<<<grd, 256, 0, c->stream>>>((const float *)a_h, (const float *)b_h, (float *)out_h, n, k, alpha);
    return hip_check(hipGetLastError(), err, cap);
}

static int hip_graph_create(void *ctx, const void *nodes_in, int nnodes, void **out_handle, char *err, size_t err_cap);
static int hip_graph_replay(void *ctx, void *handle, int n_iters, uint64_t *out_ns, char *err, size_t err_cap);
static void hip_graph_destroy(void *ctx, void *handle);

static const gdft_gpu_ops HIP_OPS = {
    .backend_id = GDFT_GPU_BACKEND_HIP,
    .init = hip_init,
    .shutdown = hip_shutdown,
    .sync = hip_sync,
    .alloc = hip_alloc,
    .wrap_host = hip_wrap_host,
    .free_buf = hip_free_buf,
    .upload = hip_upload,
    .download = hip_download,
    .zero = hip_zero,
    .copy = hip_copy,
    .copy_offset = hip_copy_offset,
    .sgemm = hip_sgemm,
    .sgemm_offset = hip_sgemm_offset,
    .ssyrk = hip_ssyrk,
    .sgemm_strided_batched = hip_sgemm_strided_batched,
    .axpy = hip_axpy,
    .scale = hip_scale,
    .hadamard = hip_hadamard,
    .inv_sqrt = hip_inv_sqrt,
    .reduce_dot = hip_reduce_dot,
    .sym_unpack = hip_sym_unpack,
    .sym_pack = hip_sym_pack,
    .transpose_pni = hip_transpose_pni,
    .transpose_onv = hip_transpose_onv,
    .transpose_pin = hip_transpose_pin,
    .pack_r_batch = hip_pack_r_batch,
    .unpack_half_batch = hip_unpack_half_batch,
    .mp2_e2_reduce = hip_mp2_e2_reduce,
    .mp2_e2_block = hip_mp2_e2_block,
    .mp2_pair_amp = hip_mp2_pair_amp,
    .mp2_pair_amp_sym = hip_mp2_pair_amp_sym,
    .xc_rho_grad = hip_xc_rho_grad,
    .xc_weight_phi = hip_xc_weight_phi,
    .xc_weight_phi_t = hip_xc_weight_phi_t,
    .symmetrize_add_t = hip_symmetrize_add_t,
    .reduce_sum_sym = hip_reduce_sum_sym,
    .reduce_sum_axis0 = hip_reduce_sum_axis0,
    .td_mo_assemble = hip_td_mo_assemble,
    .sym_dot_rows = hip_sym_dot_rows,
    .graph_create = hip_graph_create,
    .graph_replay = hip_graph_replay,
    .graph_destroy = hip_graph_destroy,
    .dgemm = hip_dgemm,
    .dsyrk = hip_dsyrk,
    .dgemm_strided_batched = hip_dgemm_strided_batched,
};

extern "C" const gdft_gpu_ops *gdft_gpu_hip_ops(void) { return &HIP_OPS; }

/* Native HIP Graph capture and replay (hipStreamBeginCapture / hipGraphLaunch). */
typedef struct {
    hipGraph_t graph;
    hipGraphExec_t exec;
} hip_graph_handle;

static int hip_graph_create(void *ctx, const void *nodes_in, int nnodes,
    void **out_handle, char *err, size_t err_cap) {
    hip_ctx *hc = (hip_ctx *)ctx;
    const gdft_gpu_graph_node *nodes = (const gdft_gpu_graph_node *)nodes_in;
    if (!hc || !nodes || nnodes <= 0 || !out_handle)
        return GDFT_GPU_INVALID;
    hip_graph_handle *gh = (hip_graph_handle *)calloc(1, sizeof(*gh));
    if (!gh)
        return GDFT_GPU_OOM;
    if (hipStreamBeginCapture(hc->stream, hipStreamCaptureModeGlobal) != hipSuccess) {
        free(gh);
        gdft_gpu_set_err(err, err_cap, "hipStreamBeginCapture failed");
        return GDFT_GPU_BACKEND_ERR;
    }
    int rc = GDFT_GPU_OK;
    for (int i = 0; i < nnodes && rc == GDFT_GPU_OK; i++) {
        const gdft_gpu_graph_node *nd = &nodes[i];
        if (nd->kind == GDFT_GPU_GRAPH_OP_SGEMM) {
            const int64_t lda = nd->transa ? nd->m : nd->k;
            const int64_t ldb = nd->transb ? nd->k : nd->n;
            rc = hip_sgemm(hc, nd->transa, nd->transb, nd->m, nd->n, nd->k,
                nd->alpha, nd->a->handle, lda, nd->b->handle, ldb, nd->beta, nd->c->handle, nd->n, err, err_cap);
        } else if (nd->kind == GDFT_GPU_GRAPH_OP_AXPY) {
            rc = hip_axpy(hc, nd->m, nd->alpha, nd->a->handle, nd->c->handle, err, err_cap);
        } else if (nd->kind == GDFT_GPU_GRAPH_OP_SCALE) {
            rc = hip_scale(hc, nd->m, nd->alpha, nd->c->handle, err, err_cap);
        } else {
            gdft_gpu_set_err(err, err_cap, "unsupported HIP graph op kind");
            rc = GDFT_GPU_INVALID;
        }
    }
    hipError_t he = hipStreamEndCapture(hc->stream, &gh->graph);
    if (rc != GDFT_GPU_OK || he != hipSuccess) {
        if (gh->graph) hipGraphDestroy(gh->graph);
        free(gh);
        return rc != GDFT_GPU_OK ? rc : GDFT_GPU_BACKEND_ERR;
    }
    if (hipGraphInstantiate(&gh->exec, gh->graph, NULL, NULL, 0) != hipSuccess) {
        hipGraphDestroy(gh->graph);
        free(gh);
        gdft_gpu_set_err(err, err_cap, "hipGraphInstantiate failed");
        return GDFT_GPU_BACKEND_ERR;
    }
    *out_handle = gh;
    return GDFT_GPU_OK;
}

static int hip_graph_replay(void *ctx, void *handle, int n_iters, uint64_t *out_ns,
    char *err, size_t err_cap) {
    hip_ctx *hc = (hip_ctx *)ctx;
    hip_graph_handle *gh = (hip_graph_handle *)handle;
    if (!hc || !gh || n_iters <= 0)
        return GDFT_GPU_INVALID;
    const uint64_t t0 = gdft_gpu_host_ns();
    for (int it = 0; it < n_iters; it++) {
        if (hipGraphLaunch(gh->exec, hc->stream) != hipSuccess) {
            gdft_gpu_set_err(err, err_cap, "hipGraphLaunch failed");
            return GDFT_GPU_BACKEND_ERR;
        }
    }
    if (hipStreamSynchronize(hc->stream) != hipSuccess) {
        gdft_gpu_set_err(err, err_cap, "hipStreamSynchronize failed");
        return GDFT_GPU_BACKEND_ERR;
    }
    if (out_ns)
        *out_ns = gdft_gpu_host_ns() - t0;
    return GDFT_GPU_OK;
}

static void hip_graph_destroy(void *ctx, void *handle) {
    (void)ctx;
    hip_graph_handle *gh = (hip_graph_handle *)handle;
    if (!gh)
        return;
    if (gh->exec) hipGraphExecDestroy(gh->exec);
    if (gh->graph) hipGraphDestroy(gh->graph);
    free(gh);
}

#endif
