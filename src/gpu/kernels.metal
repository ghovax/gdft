#include <metal_stdlib>
using namespace metal;

kernel void gdft_axpy(
    device const float *x [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant float &alpha [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < n) {
        y[gid] = fma(alpha, x[gid], y[gid]);
    }
}

kernel void gdft_scale(
    device float *x [[buffer(0)]],
    constant float &alpha [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < n) {
        x[gid] *= alpha;
    }
}

kernel void gdft_hadamard(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *c [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < n) {
        c[gid] = a[gid] * b[gid];
    }
}

kernel void gdft_inv_sqrt(
    device const float *x [[buffer(0)]],
    device float *y [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < n) {
        y[gid] = rsqrt(x[gid]);
    }
}

kernel void gdft_reduce_dot(
    device const float *x [[buffer(0)]],
    device const float *y [[buffer(1)]],
    device float *partials [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint num_simds [[simdgroups_per_threadgroup]]) {
    threadgroup float smem[32];
    float acc = 0.0f;
    uint stride = tg_size * 64u;
    for (uint i = gid; i < n; i += stride) {
        acc = fma(x[i], y[i], acc);
    }
    acc = simd_sum(acc);
    if (simd_lane == 0u) {
        smem[simd_id] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float val = (simd_lane < num_simds) ? smem[simd_lane] : 0.0f;
        val = simd_sum(val);
        if (simd_lane == 0u) {
            partials[tgid] = val;
        }
    }
}

kernel void gdft_sym_unpack(
    device const float *packed [[buffer(0)]],
    device float *full [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    constant uint &nbatch [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]) {
    uint col = gid.x;
    uint row = gid.y;
    uint b = gid.z;
    if (b >= nbatch || row >= n || col >= n) return;
    uint lo = (row >= col) ? row : col;
    uint hi = (row >= col) ? col : row;
    uint tri = (n * (n + 1u)) >> 1u;
    uint pidx = b * tri + ((lo * (lo + 1u)) >> 1u) + hi;
    full[b * n * n + row * n + col] = packed[pidx];
}

kernel void gdft_sym_pack(
    device const float *full [[buffer(0)]],
    device float *packed [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    constant uint &nbatch [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint tri = (n * (n + 1u)) >> 1u;
    uint idx = gid.x;
    uint b = gid.y;
    if (b >= nbatch || idx >= tri) return;
    float f = floor((sqrt(8.0f * float(idx) + 1.0f) - 1.0f) * 0.5f);
    uint row = uint(f);
    while (((row + 1u) * (row + 2u)) >> 1u <= idx) row++;
    while (((row * (row + 1u)) >> 1u) > idx) row--;
    uint col = idx - ((row * (row + 1u)) >> 1u);
    packed[b * tri + idx] = full[b * n * n + row * n + col];
}

kernel void gdft_transpose_pni(
    device const float *in_pni [[buffer(0)]],
    device float *out_npi [[buffer(1)]],
    constant uint &naux [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    constant uint &nocc [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]) {
    uint i = gid.x;
    uint mu = gid.y;
    uint p = gid.z;
    if (p >= naux || mu >= n || i >= nocc) return;
    uint src = (p * n + mu) * nocc + i;
    uint dst = (mu * naux + p) * nocc + i;
    out_npi[dst] = in_pni[src];
}

kernel void gdft_mp2_e2_reduce(
    device const float *k_batch [[buffer(0)]],
    device const int *pair_ij [[buffer(1)]],
    device const float *eps_occ [[buffer(2)]],
    device const float *eps_virt [[buffer(3)]],
    device float *out_os [[buffer(4)]],
    device float *out_ss [[buffer(5)]],
    constant uint &nvirt [[buffer(6)]],
    constant uint &npairs [[buffer(7)]],
    uint lid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint num_simds [[simdgroups_per_threadgroup]]) {
    if (tgid >= npairs) return;
    threadgroup float sm_os[32];
    threadgroup float sm_ss[32];
    int oi = pair_ij[2u * tgid];
    int oj = pair_ij[2u * tgid + 1u];
    float sym_wt = (oi == oj) ? 1.0f : 2.0f;
    float eij = eps_occ[oi] + eps_occ[oj];
    uint vv = nvirt * nvirt;
    device const float *kmat = k_batch + tgid * vv;
    float acc_os = 0.0f;
    float acc_ss = 0.0f;
    for (uint idx = lid; idx < vv; idx += tg_size) {
        uint a = idx / nvirt;
        uint b = idx - a * nvirt;
        float kab = kmat[idx];
        float kba = kmat[b * nvirt + a];
        float denom = eij - eps_virt[a] - eps_virt[b];
        float inv_d = 1.0f / denom;
        acc_os = fma(kab * kab, inv_d, acc_os);
        acc_ss = fma(kab * (kab - kba), inv_d, acc_ss);
    }
    acc_os = simd_sum(acc_os);
    acc_ss = simd_sum(acc_ss);
    if (simd_lane == 0u) {
        sm_os[simd_id] = acc_os;
        sm_ss[simd_id] = acc_ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float vos = (simd_lane < num_simds) ? sm_os[simd_lane] : 0.0f;
        float vss = (simd_lane < num_simds) ? sm_ss[simd_lane] : 0.0f;
        vos = simd_sum(vos);
        vss = simd_sum(vss);
        if (simd_lane == 0u) {
            out_os[tgid] = sym_wt * vos;
            out_ss[tgid] = sym_wt * vss;
        }
    }
}

kernel void gdft_xc_rho_grad(
    device const float *phi [[buffer(0)]],
    device const float *dphi_x [[buffer(1)]],
    device const float *dphi_y [[buffer(2)]],
    device const float *dphi_z [[buffer(3)]],
    device const float *xmat [[buffer(4)]],
    device float *rho_out [[buffer(5)]],
    device float *grad_out [[buffer(6)]],
    constant uint &n [[buffer(7)]],
    constant uint &np [[buffer(8)]],
    constant uint &is_gga [[buffer(9)]],
    uint p [[thread_position_in_grid]]) {
    if (p >= np) return;
    float r = 0.0f;
    float gx = 0.0f, gy = 0.0f, gz = 0.0f;
    for (uint mu = 0u; mu < n; mu++) {
        uint idx = mu * np + p;
        float xv = xmat[idx];
        r = fma(phi[idx], xv, r);
        if (is_gga) {
            gx = fma(dphi_x[idx], xv, gx);
            gy = fma(dphi_y[idx], xv, gy);
            gz = fma(dphi_z[idx], xv, gz);
        }
    }
    rho_out[p] = r;
    if (is_gga) {
        grad_out[p] = 2.0f * gx;
        grad_out[np + p] = 2.0f * gy;
        grad_out[2u * np + p] = 2.0f * gz;
    }
}

kernel void gdft_xc_weight_phi(
    device const float *phi [[buffer(0)]],
    device const float *dphi_x [[buffer(1)]],
    device const float *dphi_y [[buffer(2)]],
    device const float *dphi_z [[buffer(3)]],
    device const float *w_rho [[buffer(4)]],
    device const float *w_gx [[buffer(5)]],
    device const float *w_gy [[buffer(6)]],
    device const float *w_gz [[buffer(7)]],
    device float *wphi_out [[buffer(8)]],
    constant uint &n [[buffer(9)]],
    constant uint &np [[buffer(10)]],
    constant uint &is_gga [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint p = gid.x;
    uint mu = gid.y;
    if (p >= np || mu >= n) return;
    uint idx = mu * np + p;
    if (is_gga) {
        float v = 0.5f * w_rho[p] * phi[idx];
        v = fma(w_gx[p], dphi_x[idx], v);
        v = fma(w_gy[p], dphi_y[idx], v);
        v = fma(w_gz[p], dphi_z[idx], v);
        wphi_out[idx] = v;
    } else {
        wphi_out[idx] = w_rho[p] * phi[idx];
    }
}

kernel void gdft_symmetrize_add_t(
    device const float *in_mat [[buffer(0)]],
    device float *out_mat [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= n || col >= n) return;
    out_mat[row * n + col] = in_mat[row * n + col] + in_mat[col * n + row];
}
