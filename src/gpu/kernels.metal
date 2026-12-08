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

kernel void gdft_transpose_onv(
    device const float *in_onv [[buffer(0)]],
    device float *out_ovn [[buffer(1)]],
    constant uint &nocc [[buffer(2)]],
    constant uint &naux [[buffer(3)]],
    constant uint &nvirt [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]) {
    uint p = gid.x;
    uint a = gid.y;
    uint i = gid.z;
    if (i >= nocc || a >= nvirt || p >= naux) return;
    out_ovn[(i * nvirt + a) * naux + p] = in_onv[(i * naux + p) * nvirt + a];
}

kernel void gdft_pack_r_batch(
    device const float *in_cnk [[buffer(0)]],
    device float *out_nck [[buffer(1)]],
    constant uint &cnt [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    constant uint &k [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]) {
    uint j = gid.x;
    uint c = gid.y;
    uint mu = gid.z;
    if (mu >= n || c >= cnt || j >= k) return;
    out_nck[(mu * cnt + c) * k + j] = in_cnk[(c * n + mu) * k + j];
}

kernel void gdft_unpack_half_batch(
    device const float *in_flat [[buffer(0)]],
    device float *out_half [[buffer(1)]],
    constant uint &naux [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    constant uint &cw [[buffer(4)]],
    constant uint &k [[buffer(5)]],
    constant uint &cl [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]) {
    uint j = gid.x;
    uint p = gid.y;
    uint mu = gid.z;
    if (mu >= n || p >= naux || j >= k) return;
    uint cwk = cw * k;
    out_half[(mu * naux + p) * k + j] = in_flat[(p * n + mu) * cwk + cl * k + j];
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
        float inv_d = 1.0f / (eij - eps_virt[a] - eps_virt[b]);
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

kernel void gdft_mp2_e2_block(
    device const float *k_blk [[buffer(0)]],
    device const float *eps_occ [[buffer(1)]],
    device const float *eps_virt [[buffer(2)]],
    device float *out_os [[buffer(3)]],
    device float *out_ss [[buffer(4)]],
    constant uint &i0 [[buffer(5)]],
    constant uint &bi [[buffer(6)]],
    constant uint &j0 [[buffer(7)]],
    constant uint &bj [[buffer(8)]],
    constant uint &nvirt [[buffer(9)]],
    constant uint &pair_offset [[buffer(10)]],
    uint lid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint num_simds [[simdgroups_per_threadgroup]]) {
    uint li, lj;
    if (i0 == j0) {
        uint rem = tgid;
        li = 0u;
        while (li < bi && rem >= (bi - li)) {
            rem -= (bi - li);
            li++;
        }
        if (li >= bi) return;
        lj = li + rem;
    } else {
        if (tgid >= bi * bj) return;
        li = tgid / bj;
        lj = tgid - li * bj;
    }
    threadgroup float sm_os[32];
    threadgroup float sm_ss[32];
    uint gi = i0 + li;
    uint gj = j0 + lj;
    float sym_wt = (gi == gj) ? 1.0f : 2.0f;
    float eij = eps_occ[gi] + eps_occ[gj];
    uint ldk = bj * nvirt;
    uint row_base = li * nvirt;
    uint col_base = lj * nvirt;
    float acc_os = 0.0f;
    float acc_ss = 0.0f;
    for (uint a = simd_id; a < nvirt; a += num_simds) {
        float eija = eij - eps_virt[a];
        device const float *row_a = k_blk + (row_base + a) * ldk + col_base;
        if (simd_lane == 0u) {
            float kaa = row_a[a];
            acc_os = fma(kaa * kaa, 1.0f / (eija - eps_virt[a]), acc_os);
        }
        for (uint b = a + 1u + simd_lane; b < nvirt; b += 32u) {
            float kab = row_a[b];
            float kba = k_blk[(row_base + b) * ldk + col_base + a];
            float inv_d = 1.0f / (eija - eps_virt[b]);
            float diff = kab - kba;
            acc_os = fma(fma(kab, kab, kba * kba), inv_d, acc_os);
            acc_ss = fma(diff * diff, inv_d, acc_ss);
        }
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
            out_os[pair_offset + tgid] = sym_wt * vos;
            out_ss[pair_offset + tgid] = sym_wt * vss;
        }
    }
}

kernel void gdft_mp2_pair_amp(
    device const float *k_blk [[buffer(0)]],
    device const float *eps_occ [[buffer(1)]],
    device const float *eps_virt [[buffer(2)]],
    device float *t_out [[buffer(3)]],
    device float *tt_out [[buffer(4)]],
    constant uint &i0 [[buffer(5)]],
    constant uint &bi [[buffer(6)]],
    constant uint &j0 [[buffer(7)]],
    constant uint &bj [[buffer(8)]],
    constant uint &nvirt [[buffer(9)]],
    constant uint &has_tt [[buffer(10)]],
    uint3 gid [[thread_position_in_grid]]) {
    uint b = gid.x;
    uint a = gid.y;
    uint p = gid.z;
    if (b >= nvirt || a >= nvirt || p >= bi * bj) return;
    uint li = p / bj;
    uint lj = p - li * bj;
    uint ldk = bj * nvirt;
    uint idx = (li * nvirt + a) * ldk + lj * nvirt + b;
    float inv_d = 1.0f / (eps_occ[i0 + li] + eps_occ[j0 + lj] - eps_virt[a] - eps_virt[b]);
    float tab = k_blk[idx] * inv_d;
    t_out[idx] = tab;
    if (has_tt) {
        uint idx_t = (li * nvirt + b) * ldk + lj * nvirt + a;
        float tba = k_blk[idx_t] * inv_d;
        tt_out[idx] = fma(2.0f, tab, -tba);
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
    uint gid [[thread_position_in_grid]]) {
    if ((np & 3u) == 0u) {
        uint np4 = np >> 2u;
        if (gid >= np4) return;
        device const float4 *phi4 = (device const float4 *)phi;
        device const float4 *dx4 = (device const float4 *)dphi_x;
        device const float4 *dy4 = (device const float4 *)dphi_y;
        device const float4 *dz4 = (device const float4 *)dphi_z;
        device const float4 *xm4 = (device const float4 *)xmat;
        float4 r = float4(0.0f);
        float4 gx = float4(0.0f), gy = float4(0.0f), gz = float4(0.0f);
        for (uint mu = 0u; mu < n; mu++) {
            uint idx = mu * np4 + gid;
            float4 xv = xm4[idx];
            r = fma(phi4[idx], xv, r);
            if (is_gga) {
                gx = fma(dx4[idx], xv, gx);
                gy = fma(dy4[idx], xv, gy);
                gz = fma(dz4[idx], xv, gz);
            }
        }
        ((device float4 *)rho_out)[gid] = r;
        if (is_gga) {
            device float4 *g4 = (device float4 *)grad_out;
            g4[gid] = 2.0f * gx;
            g4[np4 + gid] = 2.0f * gy;
            g4[2u * np4 + gid] = 2.0f * gz;
        }
        return;
    }
    uint p = gid;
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
    uint mu = gid.y;
    if (mu >= n) return;
    if ((np & 3u) == 0u) {
        uint np4 = np >> 2u;
        uint p4 = gid.x;
        if (p4 >= np4) return;
        uint idx = mu * np4 + p4;
        float4 wr = ((device const float4 *)w_rho)[p4];
        float4 ph = ((device const float4 *)phi)[idx];
        if (is_gga) {
            float4 v = 0.5f * wr * ph;
            v = fma(((device const float4 *)w_gx)[p4], ((device const float4 *)dphi_x)[idx], v);
            v = fma(((device const float4 *)w_gy)[p4], ((device const float4 *)dphi_y)[idx], v);
            v = fma(((device const float4 *)w_gz)[p4], ((device const float4 *)dphi_z)[idx], v);
            ((device float4 *)wphi_out)[idx] = v;
        } else {
            ((device float4 *)wphi_out)[idx] = wr * ph;
        }
        return;
    }
    uint p = gid.x;
    if (p >= np) return;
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
    uint j = gid.x;
    uint i = gid.y;
    if (i >= n || j >= n) return;
    out_mat[i * n + j] = in_mat[i * n + j] + in_mat[j * n + i];
}

kernel void gdft_reduce_sum_sym(
    device const float *partials [[buffer(0)]],
    device float *out_mat [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    constant uint &nchunks [[buffer(3)]],
    constant uint &add_transpose [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint j = gid.x;
    uint i = gid.y;
    if (i >= n || j >= n) return;
    uint nn = n * n;
    uint ij = i * n + j;
    uint ji = j * n + i;
    float acc = 0.0f;
    for (uint c = 0u; c < nchunks; c++) {
        acc += partials[c * nn + ij];
        if (add_transpose) {
            acc += partials[c * nn + ji];
        }
    }
    out_mat[ij] = acc;
}

kernel void gdft_transpose_pin(
    device const float *in_pnk [[buffer(0)]],
    device float *out_pkn [[buffer(1)]],
    constant uint &naux [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    constant uint &k [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]) {
    uint mu = gid.x;
    uint i = gid.y;
    uint p = gid.z;
    if (p >= naux || i >= k || mu >= n) return;
    out_pkn[(p * k + i) * n + mu] = in_pnk[(p * n + mu) * k + i];
}

kernel void gdft_xc_weight_phi_t(
    device const float *phi [[buffer(0)]],
    device const float *dphi_x [[buffer(1)]],
    device const float *dphi_y [[buffer(2)]],
    device const float *dphi_z [[buffer(3)]],
    device const float *w_rho [[buffer(4)]],
    device const float *w_gx [[buffer(5)]],
    device const float *w_gy [[buffer(6)]],
    device const float *w_gz [[buffer(7)]],
    device float *phi_t_out [[buffer(8)]],
    device float *wphi_t_out [[buffer(9)]],
    constant uint &n [[buffer(10)]],
    constant uint &np [[buffer(11)]],
    constant uint &is_gga [[buffer(12)]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float tile_phi[16][17];
    threadgroup float tile_wphi[16][17];
    uint p_in = tgid.x * 16u + lid.x;
    uint mu_in = tgid.y * 16u + lid.y;
    if (p_in < np && mu_in < n) {
        uint idx = mu_in * np + p_in;
        float ph = phi[idx];
        tile_phi[lid.y][lid.x] = ph;
        if (is_gga) {
            float v = 0.5f * w_rho[p_in] * ph;
            v = fma(w_gx[p_in], dphi_x[idx], v);
            v = fma(w_gy[p_in], dphi_y[idx], v);
            v = fma(w_gz[p_in], dphi_z[idx], v);
            tile_wphi[lid.y][lid.x] = v;
        } else {
            tile_wphi[lid.y][lid.x] = w_rho[p_in] * ph;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint mu_out = tgid.y * 16u + lid.x;
    uint p_out = tgid.x * 16u + lid.y;
    if (p_out < np && mu_out < n) {
        uint oidx = p_out * n + mu_out;
        phi_t_out[oidx] = tile_phi[lid.x][lid.y];
        wphi_t_out[oidx] = tile_wphi[lid.x][lid.y];
    }
}

kernel void gdft_mp2_pair_amp_sym(
    device const float *k_blk [[buffer(0)]],
    device const float *eps_occ [[buffer(1)]],
    device const float *eps_virt [[buffer(2)]],
    device float *t_all [[buffer(3)]],
    device float *tt_all [[buffer(4)]],
    constant uint &i0 [[buffer(5)]],
    constant uint &bi [[buffer(6)]],
    constant uint &j0 [[buffer(7)]],
    constant uint &bj [[buffer(8)]],
    constant uint &nocc [[buffer(9)]],
    constant uint &nvirt [[buffer(10)]],
    uint3 gid [[thread_position_in_grid]]) {
    uint b = gid.x;
    uint a = gid.y;
    uint p = gid.z;
    if (b >= nvirt || a >= nvirt || p >= bi * bj) return;
    uint li = p / bj;
    uint lj = p - li * bj;
    uint ii = i0 + li;
    uint jj = j0 + lj;
    if (ii > jj) return;
    uint ldk = bj * nvirt;
    uint idx = (li * nvirt + a) * ldk + lj * nvirt + b;
    uint idx_t = (li * nvirt + b) * ldk + lj * nvirt + a;
    float inv_d = 1.0f / (eps_occ[ii] + eps_occ[jj] - eps_virt[a] - eps_virt[b]);
    float tab = k_blk[idx] * inv_d;
    float tba = k_blk[idx_t] * inv_d;
    float ttab = fma(2.0f, tab, -tba);
    uint ov = nocc * nvirt;
    uint dst1 = (ii * nvirt + a) * ov + (jj * nvirt + b);
    t_all[dst1] = tab;
    tt_all[dst1] = ttab;
    if (ii < jj) {
        uint dst2 = (jj * nvirt + b) * ov + (ii * nvirt + a);
        t_all[dst2] = tab;
        tt_all[dst2] = ttab;
    }
}

kernel void gdft_reduce_sum_axis0(
    device const float *in_batched [[buffer(0)]],
    device float *out_acc [[buffer(1)]],
    constant uint &nbatch [[buffer(2)]],
    constant uint &nelem [[buffer(3)]],
    constant float &beta [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= nelem) return;
    float acc = (beta != 0.0f) ? (beta * out_acc[gid]) : 0.0f;
    for (uint b = 0u; b < nbatch; b++) {
        acc += in_batched[b * nelem + gid];
    }
    out_acc[gid] = acc;
}

kernel void gdft_td_mo_assemble(
    device const float *eps_occ [[buffer(0)]],
    device const float *eps_virt [[buffer(1)]],
    device const float *trial_x [[buffer(2)]],
    device const float *j_mo [[buffer(3)]],
    device const float *ka_mo [[buffer(4)]],
    device const float *kb_mo [[buffer(5)]],
    device float *out_apb [[buffer(6)]],
    device float *out_amb [[buffer(7)]],
    constant uint &cnt [[buffer(8)]],
    constant uint &nocc [[buffer(9)]],
    constant uint &nvirt [[buffer(10)]],
    constant float &exx [[buffer(11)]],
    constant uint &has_j [[buffer(12)]],
    constant uint &paired [[buffer(13)]],
    constant uint &write_amb [[buffer(14)]],
    uint gid [[thread_position_in_grid]]) {
    uint dim = nocc * nvirt;
    uint tot = cnt * dim;
    if (gid >= tot) return;
    uint rem = gid % dim;
    uint i = rem / nvirt;
    uint a = rem - i * nvirt;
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
    if (write_amb) {
        out_amb[gid] = amb;
    }
}

kernel void gdft_sym_dot_rows(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *out_mat [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    constant uint &k [[buffer(4)]],
    constant float &alpha [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
    uint nt = (n + 3u) >> 2u;
    uint ti = 0u, tj = 0u;
    uint acc_t = 0u;
    for (uint r = 0u; r < nt; r++) {
        uint row_cnt = nt - r;
        if (tgid < acc_t + row_cnt) {
            ti = r;
            tj = r + (tgid - acc_t);
            break;
        }
        acc_t += row_cnt;
    }
    uint i0 = ti * 4u, j0 = tj * 4u;
    float s[16];
    for (uint u = 0u; u < 16u; u++) s[u] = 0.0f;
    if ((k & 3u) == 0u) {
        uint k4 = k >> 2u;
        device const float4 *a4 = (device const float4 *)a;
        device const float4 *b4 = (device const float4 *)b;
        float4 v[16];
        for (uint u = 0u; u < 16u; u++) v[u] = float4(0.0f);
        for (uint e = tid; e < k4; e += 256u) {
            float4 ra0 = (i0 + 0u < n) ? a4[(i0 + 0u) * k4 + e] : float4(0.0f);
            float4 ra1 = (i0 + 1u < n) ? a4[(i0 + 1u) * k4 + e] : float4(0.0f);
            float4 ra2 = (i0 + 2u < n) ? a4[(i0 + 2u) * k4 + e] : float4(0.0f);
            float4 ra3 = (i0 + 3u < n) ? a4[(i0 + 3u) * k4 + e] : float4(0.0f);
            float4 rb0 = (j0 + 0u < n) ? b4[(j0 + 0u) * k4 + e] : float4(0.0f);
            float4 rb1 = (j0 + 1u < n) ? b4[(j0 + 1u) * k4 + e] : float4(0.0f);
            float4 rb2 = (j0 + 2u < n) ? b4[(j0 + 2u) * k4 + e] : float4(0.0f);
            float4 rb3 = (j0 + 3u < n) ? b4[(j0 + 3u) * k4 + e] : float4(0.0f);
            v[0] = fma(ra0, rb0, v[0]); v[1] = fma(ra0, rb1, v[1]); v[2] = fma(ra0, rb2, v[2]); v[3] = fma(ra0, rb3, v[3]);
            v[4] = fma(ra1, rb0, v[4]); v[5] = fma(ra1, rb1, v[5]); v[6] = fma(ra1, rb2, v[6]); v[7] = fma(ra1, rb3, v[7]);
            v[8] = fma(ra2, rb0, v[8]); v[9] = fma(ra2, rb1, v[9]); v[10] = fma(ra2, rb2, v[10]); v[11] = fma(ra2, rb3, v[11]);
            v[12] = fma(ra3, rb0, v[12]); v[13] = fma(ra3, rb1, v[13]); v[14] = fma(ra3, rb2, v[14]); v[15] = fma(ra3, rb3, v[15]);
        }
        for (uint u = 0u; u < 16u; u++) s[u] = v[u].x + v[u].y + v[u].z + v[u].w;
    } else {
        for (uint e = tid; e < k; e += 256u) {
            float ra0 = (i0 + 0u < n) ? a[(i0 + 0u) * k + e] : 0.0f;
            float ra1 = (i0 + 1u < n) ? a[(i0 + 1u) * k + e] : 0.0f;
            float ra2 = (i0 + 2u < n) ? a[(i0 + 2u) * k + e] : 0.0f;
            float ra3 = (i0 + 3u < n) ? a[(i0 + 3u) * k + e] : 0.0f;
            float rb0 = (j0 + 0u < n) ? b[(j0 + 0u) * k + e] : 0.0f;
            float rb1 = (j0 + 1u < n) ? b[(j0 + 1u) * k + e] : 0.0f;
            float rb2 = (j0 + 2u < n) ? b[(j0 + 2u) * k + e] : 0.0f;
            float rb3 = (j0 + 3u < n) ? b[(j0 + 3u) * k + e] : 0.0f;
            s[0] = fma(ra0, rb0, s[0]); s[1] = fma(ra0, rb1, s[1]); s[2] = fma(ra0, rb2, s[2]); s[3] = fma(ra0, rb3, s[3]);
            s[4] = fma(ra1, rb0, s[4]); s[5] = fma(ra1, rb1, s[5]); s[6] = fma(ra1, rb2, s[6]); s[7] = fma(ra1, rb3, s[7]);
            s[8] = fma(ra2, rb0, s[8]); s[9] = fma(ra2, rb1, s[9]); s[10] = fma(ra2, rb2, s[10]); s[11] = fma(ra2, rb3, s[11]);
            s[12] = fma(ra3, rb0, s[12]); s[13] = fma(ra3, rb1, s[13]); s[14] = fma(ra3, rb2, s[14]); s[15] = fma(ra3, rb3, s[15]);
        }
    }
    threadgroup float sm[8][16];
    for (uint u = 0u; u < 16u; u++) {
        float sv = simd_sum(s[u]);
        if (simd_lane == 0u) sm[simd_id][u] = sv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        float tot = 0.0f;
        for (uint w = 0u; w < 8u; w++) tot += sm[w][tid];
        uint di = tid >> 2u;
        uint dj = tid & 3u;
        uint ii = i0 + di, jj = j0 + dj;
        if (ii < n && jj < n && ii <= jj) {
            float val = alpha * tot;
            out_mat[ii * n + jj] = val;
            if (ii < jj) out_mat[jj * n + ii] = val;
        }
    }
}

/* Bit-exact IEEE-754 FP64 helpers using 64-bit unsigned integer arithmetic (unaffected by fast-math). */
static inline ulong gdft_f64_pack_long_exp(long val, int e_shift) {
    if (val == 0L) return 0ul;
    ulong sign = (val < 0L) ? 0x8000000000000000ul : 0ul;
    ulong mag = (val < 0L) ? ulong(-val) : ulong(val);
    int msb = 63 - int(clz(mag));
    int exp_b = msb + e_shift + 1023;
    if (exp_b >= 2047) return sign | 0x7FF0000000000000ul;
    if (exp_b >= 1) {
        ulong mant = (mag << (52 - msb)) & 0x000FFFFFFFFFFFFFul;
        return sign | (ulong(exp_b) << 52) | mant;
    }
    int lsh = (52 - msb) - (1 - exp_b);
    if (lsh >= 0) return sign | (mag << lsh);
    int rsh = -lsh;
    if (rsh >= 63) return sign;
    ulong q = mag >> rsh;
    ulong half_bit = 1ul << (rsh - 1);
    ulong rem = mag & ((1ul << rsh) - 1ul);
    if (rem > half_bit || (rem == half_bit && (q & 1ul) != 0ul)) q++;
    return sign | q;
}

static inline ulong gdft_f64_add(ulong a, ulong b) {
    ulong am = a & 0x7FFFFFFFFFFFFFFFul;
    ulong bm = b & 0x7FFFFFFFFFFFFFFFul;
    if (am == 0ul) return b;
    if (bm == 0ul) return a;
    ulong sa = a >> 63, sb = b >> 63;
    int ea = int((a >> 52) & 0x7FFul);
    int eb = int((b >> 52) & 0x7FFul);
    if (ea == 2047 || eb == 2047) return (ea == 2047) ? a : b;
    ulong ma = a & 0x000FFFFFFFFFFFFFul;
    ulong mb = b & 0x000FFFFFFFFFFFFFul;
    if (ea > 0) ma |= 0x0010000000000000ul; else ea = 1;
    if (eb > 0) mb |= 0x0010000000000000ul; else eb = 1;
    if (ea < eb || (ea == eb && ma < mb)) {
        ulong ts = sa; sa = sb; sb = ts;
        int te = ea; ea = eb; eb = te;
        ulong tm = ma; ma = mb; mb = tm;
    }
    ma <<= 3;
    int diff = ea - eb;
    if (diff == 0) {
        mb <<= 3;
    } else if (diff < 56) {
        ulong mb3 = mb << 3;
        ulong sticky = (mb3 & ((1ul << diff) - 1ul)) != 0ul ? 1ul : 0ul;
        mb = (mb3 >> diff) | sticky;
    } else {
        mb = (mb != 0ul) ? 1ul : 0ul;
    }
    ulong m;
    if (sa == sb) {
        m = ma + mb;
        if (m >= (1ul << 56)) {
            ulong st = m & 1ul;
            m = (m >> 1) | st;
            ea++;
        }
    } else {
        m = ma - mb;
        if (m == 0ul) return 0ul;
        int lz = int(clz(m)) - 8;
        if (lz > 0) {
            if (ea > lz) {
                m <<= lz;
                ea -= lz;
            } else {
                m <<= (ea - 1);
                ea = 0;
            }
        }
    }
    ulong grs = m & 7ul;
    ulong q = m >> 3;
    if (grs > 4ul || (grs == 4ul && (q & 1ul) != 0ul)) {
        q++;
        if (q == (1ul << 53)) {
            q >>= 1;
            ea++;
        }
    }
    if (ea >= 2047) return (sa << 63) | 0x7FF0000000000000ul;
    if (ea == 0) {
        if (q >= (1ul << 52)) return (sa << 63) | (1ul << 52) | (q & 0x000FFFFFFFFFFFFFul);
        return (sa << 63) | q;
    }
    return (sa << 63) | (ulong(ea) << 52) | (q & 0x000FFFFFFFFFFFFFul);
}

static inline ulong gdft_f64_mul(ulong a, ulong b) {
    ulong sr = (a ^ b) & 0x8000000000000000ul;
    ulong am = a & 0x7FFFFFFFFFFFFFFFul;
    ulong bm = b & 0x7FFFFFFFFFFFFFFFul;
    if (am == 0ul || bm == 0ul) return sr;
    int ea = int((a >> 52) & 0x7FFul);
    int eb = int((b >> 52) & 0x7FFul);
    if (ea == 2047 || eb == 2047) return sr | 0x7FF0000000000000ul;
    ulong ma = a & 0x000FFFFFFFFFFFFFul;
    ulong mb = b & 0x000FFFFFFFFFFFFFul;
    if (ea > 0) {
        ma |= 0x0010000000000000ul;
    } else {
        int lz = int(clz(ma)) - 11;
        ma <<= lz;
        ea = 1 - lz;
    }
    if (eb > 0) {
        mb |= 0x0010000000000000ul;
    } else {
        int lz = int(clz(mb)) - 11;
        mb <<= lz;
        eb = 1 - lz;
    }
    int er = ea + eb - 1023;
    ulong ash = ma << 11;
    ulong bsh = mb << 11;
    ulong hi = mulhi(ash, bsh);
    ulong lo = ash * bsh;
    int rsh = 10;
    if ((hi & 0x8000000000000000ul) != 0ul) {
        er++;
        rsh = 11;
    }
    ulong q = hi >> rsh;
    ulong rem = hi & ((1ul << rsh) - 1ul);
    ulong half_bit = 1ul << (rsh - 1);
    if (rem > half_bit || (rem == half_bit && (lo != 0ul || (q & 1ul) != 0ul))) {
        q++;
        if (q == (1ul << 53)) {
            q >>= 1;
            er++;
        }
    }
    if (er >= 2047) return sr | 0x7FF0000000000000ul;
    if (er <= 0) {
        int sub_sh = 1 - er;
        if (sub_sh >= 54) return sr;
        ulong sq = q >> sub_sh;
        ulong srem = q & ((1ul << sub_sh) - 1ul);
        ulong shalf = 1ul << (sub_sh - 1);
        if (srem > shalf || (srem == shalf && (sq & 1ul) != 0ul)) sq++;
        return sr | sq;
    }
    return sr | (ulong(er) << 52) | (q & 0x000FFFFFFFFFFFFFul);
}

/* Split FP64 matrix block (rows x kb) into `ns` balanced `bits`-bit signed FP32 slices + per-row max exponent. */
kernel void gdft_ozaki_split_f64(
    device const ulong *src [[buffer(0)]],
    device float *dst_slices [[buffer(1)]],
    device int *exps [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &kb [[buffer(4)]],
    constant uint &ld [[buffer(5)]],
    constant uint &row_major [[buffer(6)]],
    constant uint &ns [[buffer(7)]],
    constant uint &bits [[buffer(8)]],
    constant ulong &base_off [[buffer(9)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    if (row >= rows) return;
    int local_max = -2000;
    for (uint l = tid; l < kb; l += tg_sz) {
        ulong idx = base_off + (row_major ? (ulong(row) * ulong(ld) + ulong(l))
                                          : (ulong(l) * ulong(ld) + ulong(row)));
        ulong u = src[idx];
        ulong mag = u & 0x7FFFFFFFFFFFFFFFul;
        if (mag != 0ul) {
            int er = int((u >> 52) & 0x7FFul);
            int e;
            if (er > 0 && er < 2047) {
                e = er - 1022;
            } else if (er == 0) {
                int lz = int(clz(mag)) - 11;
                e = -1021 - lz;
            } else {
                e = 1025;
            }
            if (e > local_max) local_max = e;
        }
    }
    int wmax = simd_max(local_max);
    threadgroup int sm[8];
    if (simd_lane == 0u) sm[simd_id] = wmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint nwarps = (tg_sz + 31u) >> 5u;
        int gmax = -2000;
        for (uint w = 0u; w < nwarps; w++) {
            if (sm[w] > gmax) gmax = sm[w];
        }
        sm[0] = gmax;
        exps[row] = gmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int e_max = sm[0];
    ulong plane = ulong(rows) * ulong(kb);
    if (e_max == -2000) {
        for (uint s = 0u; s < ns; s++) {
            ulong off = ulong(s) * plane + ulong(row) * ulong(kb);
            for (uint l = tid; l < kb; l += tg_sz) dst_slices[off + ulong(l)] = 0.0f;
        }
        return;
    }
    int total_bits = int(ns * bits);
    long half_b = 1L << (bits - 1u);
    long mask_b = (1L << bits) - 1L;
    long rad_b = 1L << bits;
    for (uint l = tid; l < kb; l += tg_sz) {
        ulong idx = base_off + (row_major ? (ulong(row) * ulong(ld) + ulong(l))
                                          : (ulong(l) * ulong(ld) + ulong(row)));
        ulong u = src[idx];
        ulong mag = u & 0x7FFFFFFFFFFFFFFFul;
        long m64 = 0L;
        if (mag != 0ul) {
            uint sign = uint(u >> 63);
            int er = int((u >> 52) & 0x7FFul);
            ulong sig;
            int e_l;
            if (er > 0 && er < 2047) {
                sig = (u & 0x000FFFFFFFFFFFFFul) | 0x0010000000000000ul;
                e_l = er - 1022;
            } else if (er == 0) {
                int lz = int(clz(mag)) - 11;
                sig = mag << lz;
                e_l = -1021 - lz;
            } else {
                sig = 0ul;
                e_l = -2000;
            }
            int sh = (e_max - e_l) + 54 - total_bits;
            ulong q = 0ul;
            if (sh <= 0) {
                q = (-sh < 10) ? (sig << (-sh)) : 0ul;
            } else if (sh < 63) {
                q = (sig + (1ul << (sh - 1))) >> sh;
            }
            m64 = sign ? -long(q) : long(q);
        }
        for (int s = int(ns) - 1; s >= 1; s--) {
            long r = m64 & mask_b;
            if (r >= half_b) r -= rad_b;
            m64 = (m64 - r) >> bits;
            dst_slices[ulong(s) * plane + ulong(row) * ulong(kb) + ulong(l)] = float(r);
        }
        dst_slices[ulong(row) * ulong(kb) + ulong(l)] = float(m64);
    }
}

/* Accumulate `cnt = ns - p` exact-integer FP32 product planes from wide MPS SGEMM `p` into FP64 `C`. */
kernel void gdft_ozaki_accum_p_f64(
    device const float *c_p [[buffer(0)]],
    device const int *ea [[buffer(1)]],
    device const int *eb [[buffer(2)]],
    device ulong *c_out [[buffer(3)]],
    constant uint &m [[buffer(4)]],
    constant uint &n [[buffer(5)]],
    constant uint &p_idx [[buffer(6)]],
    constant uint &cnt [[buffer(7)]],
    constant uint &bits [[buffer(8)]],
    constant uint &init_mode [[buffer(9)]],
    constant ulong &alpha_bits [[buffer(10)]],
    constant ulong &beta_bits [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    ulong total = ulong(m) * ulong(n);
    if (ulong(gid) >= total) return;
    uint i = gid / n;
    uint j = gid - i * n;
    int eai = ea[i];
    int ebj = eb[j];
    ulong acc = 0ul;
    if (eai != -2000 && ebj != -2000) {
        int e_base = eai + ebj + 2 - int((p_idx + 2u) * bits);
        ulong row_base = ulong(i) * ulong(cnt) * ulong(n) + ulong(j);
        for (int q = int(cnt) - 1; q >= 0; q--) {
            long v = long(c_p[row_base + ulong(q) * ulong(n)]);
            if (v != 0L) {
                ulong term = gdft_f64_pack_long_exp(v, e_base - q * int(bits));
                acc = gdft_f64_add(acc, term);
            }
        }
        if (acc != 0ul && alpha_bits != 0x3FF0000000000000ul) {
            acc = gdft_f64_mul(acc, alpha_bits);
        }
    }
    if (init_mode == 1u) {
        c_out[gid] = acc;
    } else if (init_mode == 2u) {
        c_out[gid] = gdft_f64_add(gdft_f64_mul(c_out[gid], beta_bits), acc);
    } else {
        if (acc != 0ul) c_out[gid] = gdft_f64_add(c_out[gid], acc);
    }
}

/* Accumulate symmetric rank-k Ozaki slice products for `p` (`q = p..ns-1-p`) into triangle of FP64 `C`. */
kernel void gdft_ozaki_accum_sym_p_f64(
    device const float *c_p [[buffer(0)]],
    device const int *ea [[buffer(1)]],
    device ulong *c_out [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    constant uint &p_idx [[buffer(4)]],
    constant uint &cnt [[buffer(5)]],
    constant uint &bits [[buffer(6)]],
    constant uint &uplo_lower [[buffer(7)]],
    constant uint &init_mode [[buffer(8)]],
    constant ulong &alpha_bits [[buffer(9)]],
    constant ulong &beta_bits [[buffer(10)]],
    uint gid [[thread_position_in_grid]]) {
    ulong total = ulong(n) * ulong(n);
    if (ulong(gid) >= total) return;
    uint i = gid / n;
    uint j = gid - i * n;
    if (uplo_lower ? (j > i) : (j < i)) return;
    int eai = ea[i];
    int eaj = ea[j];
    ulong acc = 0ul;
    if (eai != -2000 && eaj != -2000) {
        int e_base = eai + eaj + 2 - int((2u * p_idx + 2u) * bits);
        ulong row_i = ulong(i) * ulong(cnt) * ulong(n) + ulong(j);
        ulong row_j = ulong(j) * ulong(cnt) * ulong(n) + ulong(i);
        for (int qr = int(cnt) - 1; qr >= 0; qr--) {
            long v = long(c_p[row_i + ulong(qr) * ulong(n)]);
            if (qr > 0) v += long(c_p[row_j + ulong(qr) * ulong(n)]);
            if (v != 0L) {
                ulong term = gdft_f64_pack_long_exp(v, e_base - qr * int(bits));
                acc = gdft_f64_add(acc, term);
            }
        }
        if (acc != 0ul && alpha_bits != 0x3FF0000000000000ul) {
            acc = gdft_f64_mul(acc, alpha_bits);
        }
    }
    if (init_mode == 1u) {
        c_out[gid] = acc;
    } else if (init_mode == 2u) {
        c_out[gid] = gdft_f64_add(gdft_f64_mul(c_out[gid], beta_bits), acc);
    } else {
        if (acc != 0ul) c_out[gid] = gdft_f64_add(c_out[gid], acc);
    }
}

/* 1-pass k-block diagonal accumulator for ns=6 (21 pairs, b=9) or ns=5 (15 pairs, b=10).
 * Combines 3 diagonals into a single 64-bit exact integer (hi_sum, lo_sum), reducing FP64 adds by 10x. */
kernel void gdft_ozaki_accum_kblk_f64(
    device const float *c_all [[buffer(0)]],
    device const int *ea [[buffer(1)]],
    device const int *eb [[buffer(2)]],
    device ulong *c_out [[buffer(3)]],
    constant uint &m [[buffer(4)]],
    constant uint &n [[buffer(5)]],
    constant uint &ns [[buffer(6)]],
    constant uint &bits [[buffer(7)]],
    constant uint &init_mode [[buffer(8)]],
    constant ulong &alpha_bits [[buffer(9)]],
    constant ulong &beta_bits [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint j = gid.x;
    uint i = gid.y;
    if (i >= m || j >= n) return;
    ulong out_idx = ulong(i) * ulong(n) + ulong(j);
    int eai = ea[i];
    int ebj = eb[j];
    ulong acc = 0ul;
    if (eai != -2000 && ebj != -2000) {
        ulong plane_mn = ulong(m) * ulong(n);
        ulong un = ulong(n);
        ulong ui = ulong(i);
        ulong uj = ulong(j);
        int e_base = eai + ebj + 2 - int(2u * bits);
        if (ns == 6u) {
            ulong r0 = (ui * 6ul) * un + uj;
            ulong r1 = 6ul * plane_mn + (ui * 5ul) * un + uj;
            ulong r2 = 11ul * plane_mn + (ui * 4ul) * un + uj;
            ulong r3 = 15ul * plane_mn + (ui * 3ul) * un + uj;
            ulong r4 = 18ul * plane_mn + (ui * 2ul) * un + uj;
            ulong r5 = 20ul * plane_mn + ui * un + uj;
            long d0 = long(c_all[r0]);
            long d1 = long(c_all[r0 + un]) + long(c_all[r1]);
            long d2 = long(c_all[r0 + 2ul * un]) + long(c_all[r1 + un]) + long(c_all[r2]);
            long d3 = long(c_all[r0 + 3ul * un]) + long(c_all[r1 + 2ul * un]) + long(c_all[r2 + un]) + long(c_all[r3]);
            long d4 = long(c_all[r0 + 4ul * un]) + long(c_all[r1 + 3ul * un]) + long(c_all[r2 + 2ul * un]) + long(c_all[r3 + un]) + long(c_all[r4]);
            long d5 = long(c_all[r0 + 5ul * un]) + long(c_all[r1 + 4ul * un]) + long(c_all[r2 + 3ul * un]) + long(c_all[r3 + 2ul * un]) + long(c_all[r4 + un]) + long(c_all[r5]);
            long hi_sum = (d0 << (2u * bits)) + (d1 << bits) + d2;
            long lo_sum = (d3 << (2u * bits)) + (d4 << bits) + d5;
            ulong t_lo = gdft_f64_pack_long_exp(lo_sum, e_base - int(5u * bits));
            ulong t_hi = gdft_f64_pack_long_exp(hi_sum, e_base - int(2u * bits));
            acc = gdft_f64_add(t_lo, t_hi);
        } else if (ns == 5u) {
            ulong r0 = (ui * 5ul) * un + uj;
            ulong r1 = 5ul * plane_mn + (ui * 4ul) * un + uj;
            ulong r2 = 9ul * plane_mn + (ui * 3ul) * un + uj;
            ulong r3 = 12ul * plane_mn + (ui * 2ul) * un + uj;
            ulong r4 = 14ul * plane_mn + ui * un + uj;
            long d0 = long(c_all[r0]);
            long d1 = long(c_all[r0 + un]) + long(c_all[r1]);
            long d2 = long(c_all[r0 + 2ul * un]) + long(c_all[r1 + un]) + long(c_all[r2]);
            long d3 = long(c_all[r0 + 3ul * un]) + long(c_all[r1 + 2ul * un]) + long(c_all[r2 + un]) + long(c_all[r3]);
            long d4 = long(c_all[r0 + 4ul * un]) + long(c_all[r1 + 3ul * un]) + long(c_all[r2 + 2ul * un]) + long(c_all[r3 + un]) + long(c_all[r4]);
            long hi_sum = (d0 << (2u * bits)) + (d1 << bits) + d2;
            long lo_sum = (d3 << bits) + d4;
            ulong t_lo = gdft_f64_pack_long_exp(lo_sum, e_base - int(4u * bits));
            ulong t_hi = gdft_f64_pack_long_exp(hi_sum, e_base - int(2u * bits));
            acc = gdft_f64_add(t_lo, t_hi);
        } else {
            long diag[7];
            for (uint d = 0u; d < ns; d++) diag[d] = 0L;
            ulong p_off = 0ul;
            for (uint p = 0u; p < ns; p++) {
                uint cnt = ns - p;
                ulong row_base = p_off * plane_mn + ui * ulong(cnt) * un + uj;
                for (uint q = 0u; q < cnt; q++) {
                    diag[p + q] += long(c_all[row_base + ulong(q) * un]);
                }
                p_off += ulong(cnt);
            }
            for (int d = int(ns) - 1; d >= 0; d--) {
                if (diag[d] != 0L) {
                    acc = gdft_f64_add(acc, gdft_f64_pack_long_exp(diag[d], e_base - d * int(bits)));
                }
            }
        }
        if (acc != 0ul && alpha_bits != 0x3FF0000000000000ul) {
            acc = gdft_f64_mul(acc, alpha_bits);
        }
    }
    if (init_mode == 1u) {
        c_out[out_idx] = acc;
    } else if (init_mode == 2u) {
        c_out[out_idx] = gdft_f64_add(gdft_f64_mul(c_out[out_idx], beta_bits), acc);
    } else {
        if (acc != 0ul) c_out[out_idx] = gdft_f64_add(c_out[out_idx], acc);
    }
}

/* 1-pass symmetric rank-k diagonal accumulator for dsyrk (12 pairs for ns=6). */
kernel void gdft_ozaki_accum_sym_kblk_f64(
    device const float *c_all [[buffer(0)]],
    device const int *ea [[buffer(1)]],
    device ulong *c_out [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    constant uint &ns [[buffer(4)]],
    constant uint &bits [[buffer(5)]],
    constant uint &uplo_lower [[buffer(6)]],
    constant uint &init_mode [[buffer(7)]],
    constant ulong &alpha_bits [[buffer(8)]],
    constant ulong &beta_bits [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint j = gid.x;
    uint i = gid.y;
    if (i >= n || j >= n) return;
    if (uplo_lower ? (j > i) : (j < i)) return;
    ulong out_idx = ulong(i) * ulong(n) + ulong(j);
    int eai = ea[i];
    int eaj = ea[j];
    ulong acc = 0ul;
    if (eai != -2000 && eaj != -2000) {
        ulong plane_nn = ulong(n) * ulong(n);
        ulong un = ulong(n);
        ulong ui = ulong(i);
        ulong uj = ulong(j);
        int e_base = eai + eaj + 2 - int(2u * bits);
        if (ns == 6u) {
            ulong i0 = (ui * 6ul) * un + uj, j0 = (uj * 6ul) * un + ui;
            ulong i1 = 6ul * plane_nn + (ui * 4ul) * un + uj, j1 = 6ul * plane_nn + (uj * 4ul) * un + ui;
            ulong i2 = 10ul * plane_nn + (ui * 2ul) * un + uj, j2 = 10ul * plane_nn + (uj * 2ul) * un + ui;
            long d0 = long(c_all[i0]);
            long d1 = long(c_all[i0 + un]) + long(c_all[j0 + un]);
            long d2 = long(c_all[i0 + 2ul * un]) + long(c_all[j0 + 2ul * un]) + long(c_all[i1]);
            long d3 = long(c_all[i0 + 3ul * un]) + long(c_all[j0 + 3ul * un]) + long(c_all[i1 + un]) + long(c_all[j1 + un]);
            long d4 = long(c_all[i0 + 4ul * un]) + long(c_all[j0 + 4ul * un]) + long(c_all[i1 + 2ul * un]) + long(c_all[j1 + 2ul * un]) + long(c_all[i2]);
            long d5 = long(c_all[i0 + 5ul * un]) + long(c_all[j0 + 5ul * un]) + long(c_all[i1 + 3ul * un]) + long(c_all[j1 + 3ul * un]) + long(c_all[i2 + un]) + long(c_all[j2 + un]);
            long hi_sum = (d0 << (2u * bits)) + (d1 << bits) + d2;
            long lo_sum = (d3 << (2u * bits)) + (d4 << bits) + d5;
            ulong t_lo = gdft_f64_pack_long_exp(lo_sum, e_base - int(5u * bits));
            ulong t_hi = gdft_f64_pack_long_exp(hi_sum, e_base - int(2u * bits));
            acc = gdft_f64_add(t_lo, t_hi);
        } else {
            long diag[7];
            for (uint d = 0u; d < ns; d++) diag[d] = 0L;
            ulong p_off = 0ul;
            for (uint p = 0u; 2u * p < ns; p++) {
                uint cnt = ns - 2u * p;
                ulong base_p = p_off * plane_nn;
                ulong row_i = base_p + ui * ulong(cnt) * un + uj;
                ulong row_j = base_p + uj * ulong(cnt) * un + ui;
                diag[2u * p] += long(c_all[row_i]);
                for (uint qr = 1u; qr < cnt; qr++) {
                    diag[2u * p + qr] += long(c_all[row_i + ulong(qr) * un]) + long(c_all[row_j + ulong(qr) * un]);
                }
                p_off += ulong(cnt);
            }
            for (int d = int(ns) - 1; d >= 0; d--) {
                if (diag[d] != 0L) {
                    acc = gdft_f64_add(acc, gdft_f64_pack_long_exp(diag[d], e_base - d * int(bits)));
                }
            }
        }
        if (acc != 0ul && alpha_bits != 0x3FF0000000000000ul) {
            acc = gdft_f64_mul(acc, alpha_bits);
        }
    }
    if (init_mode == 1u) {
        c_out[out_idx] = acc;
    } else if (init_mode == 2u) {
        c_out[out_idx] = gdft_f64_add(gdft_f64_mul(c_out[out_idx], beta_bits), acc);
    } else {
        if (acc != 0ul) c_out[out_idx] = gdft_f64_add(c_out[out_idx], acc);
    }
}
