/* Portable WebGPU (WGSL) compute kernels for libgdft.
 * Covers 2D register-blocked SGEMM/SSYRK/strided-batched SGEMM and all 24
 * elementwise, reduction, MP2, XC, DF-K, CPHF, and TD-DFT kernels.
 */

struct GemmParams {
    m: u32,
    n: u32,
    k: u32,
    lda: u32,
    ldb: u32,
    ldc: u32,
    a_off: u32,
    b_off: u32,
    c_off: u32,
    stride_a: u32,
    stride_b: u32,
    stride_c: u32,
    batch_count: u32,
    trans_a: u32,
    trans_b: u32,
    _pad0: u32,
    alpha: f32,
    beta: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<storage, read> g_a: array<f32>;
@group(0) @binding(1) var<storage, read> g_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> g_c: array<f32>;
@group(0) @binding(3) var<uniform> g_p: GemmParams;

/* 2D register-blocked tiled SGEMM: BM=64, BN=64, BK=16, TM=4, TN=4.
 * Workgroup 16x16 = 256 threads; each thread accumulates 4x4 in 4 vec4<f32> regs.
 * Shared memory padded (+1 on As transposed stride 65, +4 on Bs stride 68) to avoid
 * 32-bank conflicts across SIMD lanes. Handles all NN/NT/TN/TT, offsets, and batches.
 */
var<workgroup> sm_a: array<f32, 1040>; /* 16 * 65: As[kk * 65 + local_m] */
var<workgroup> sm_b: array<f32, 1088>; /* 16 * 68: Bs[kk * 68 + local_n] */

@compute @workgroup_size(16, 16, 1)
fn gdft_sgemm_tiled(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let batch = wgid.z;
    if (batch >= g_p.batch_count) {
        return;
    }
    let m = g_p.m;
    let n = g_p.n;
    let k = g_p.k;
    let lda = g_p.lda;
    let ldb = g_p.ldb;
    let ldc = g_p.ldc;
    let a_base = g_p.a_off + batch * g_p.stride_a;
    let b_base = g_p.b_off + batch * g_p.stride_b;
    let c_base = g_p.c_off + batch * g_p.stride_c;
    let ta = g_p.trans_a != 0u;
    let tb = g_p.trans_b != 0u;

    let row0 = wgid.y * 64u;
    let col0 = wgid.x * 64u;
    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 16u + tx;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    let num_tiles = (k + 15u) >> 4u;
    for (var t = 0u; t < num_tiles; t = t + 1u) {
        let k0 = t * 16u;

        /* Load 64x16 tile of op(A) into sm_a[kk * 65 + lm] (4 elements per thread) */
        for (var e = 0u; e < 4u; e = e + 1u) {
            let idx = tid + e * 256u;
            let lm = idx >> 4u;
            let lk = idx & 15u;
            let gm = row0 + lm;
            let gk = k0 + lk;
            var v = 0.0;
            if (gm < m && gk < k) {
                if (ta) {
                    v = g_a[a_base + gk * lda + gm];
                } else {
                    v = g_a[a_base + gm * lda + gk];
                }
            }
            sm_a[lk * 65u + lm] = v;
        }

        /* Load 16x64 tile of op(B) into sm_b[kk * 68 + ln] (4 elements per thread) */
        for (var e = 0u; e < 4u; e = e + 1u) {
            let idx = tid + e * 256u;
            let lk = idx >> 6u;
            let ln = idx & 63u;
            let gk = k0 + lk;
            let gn = col0 + ln;
            var v = 0.0;
            if (gk < k && gn < n) {
                if (tb) {
                    v = g_b[b_base + gn * ldb + gk];
                } else {
                    v = g_b[b_base + gk * ldb + gn];
                }
            }
            sm_b[lk * 68u + ln] = v;
        }

        workgroupBarrier();

        let am_base = ty * 4u;
        let bn_base = tx * 4u;
        for (var kk = 0u; kk < 16u; kk = kk + 1u) {
            let a_off_s = kk * 65u + am_base;
            let b_off_s = kk * 68u + bn_base;
            let a0 = sm_a[a_off_s];
            let a1 = sm_a[a_off_s + 1u];
            let a2 = sm_a[a_off_s + 2u];
            let a3 = sm_a[a_off_s + 3u];
            let bv = vec4<f32>(
                sm_b[b_off_s],
                sm_b[b_off_s + 1u],
                sm_b[b_off_s + 2u],
                sm_b[b_off_s + 3u]
            );
            acc0 = fma(vec4<f32>(a0), bv, acc0);
            acc1 = fma(vec4<f32>(a1), bv, acc1);
            acc2 = fma(vec4<f32>(a2), bv, acc2);
            acc3 = fma(vec4<f32>(a3), bv, acc3);
        }

        workgroupBarrier();
    }

    let alpha = g_p.alpha;
    let beta = g_p.beta;
    let r_base = row0 + ty * 4u;
    let c_col = col0 + tx * 4u;
    let rows = array<vec4<f32>, 4>(acc0, acc1, acc2, acc3);
    for (var dr = 0u; dr < 4u; dr = dr + 1u) {
        let gr = r_base + dr;
        if (gr >= m) {
            break;
        }
        let rv = rows[dr];
        let vals = array<f32, 4>(rv.x, rv.y, rv.z, rv.w);
        for (var dc = 0u; dc < 4u; dc = dc + 1u) {
            let gc = c_col + dc;
            if (gc < n) {
                let ci = c_base + gr * ldc + gc;
                let prod = alpha * vals[dc];
                if (beta == 0.0) {
                    g_c[ci] = prod;
                } else {
                    g_c[ci] = fma(beta, g_c[ci], prod);
                }
            }
        }
    }
}

/* Vectorized vec4<f32> SGEMM fast path for 4-aligned NN / NT matrices (no tail divergence). */
@group(0) @binding(0) var<storage, read> g4_a: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> g4_b: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> g4_c: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> g4_p: GemmParams;

@compute @workgroup_size(16, 16, 1)
fn gdft_sgemm_vec4(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let batch = wgid.z;
    if (batch >= g4_p.batch_count) {
        return;
    }
    let m = g4_p.m;
    let n = g4_p.n;
    let k = g4_p.k;
    let lda4 = g4_p.lda >> 2u;
    let ldb4 = g4_p.ldb >> 2u;
    let ldc4 = g4_p.ldc >> 2u;
    let a_base4 = (g4_p.a_off + batch * g4_p.stride_a) >> 2u;
    let b_base4 = (g4_p.b_off + batch * g4_p.stride_b) >> 2u;
    let c_base4 = (g4_p.c_off + batch * g4_p.stride_c) >> 2u;
    let tb = g4_p.trans_b != 0u;

    let row0 = wgid.y * 64u;
    let col0 = wgid.x * 64u;
    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 16u + tx;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    let num_tiles = k >> 4u;
    for (var t = 0u; t < num_tiles; t = t + 1u) {
        let k0_4 = t * 4u;

        /* 256 threads load 64x4 vec4 = 256 vec4 of A (1 vec4 per thread) */
        let am = tid >> 2u;
        let ak4 = tid & 3u;
        let va = g4_a[a_base4 + (row0 + am) * lda4 + k0_4 + ak4];
        let lk0 = ak4 * 4u;
        sm_a[(lk0 + 0u) * 65u + am] = va.x;
        sm_a[(lk0 + 1u) * 65u + am] = va.y;
        sm_a[(lk0 + 2u) * 65u + am] = va.z;
        sm_a[(lk0 + 3u) * 65u + am] = va.w;

        /* 256 threads load 16x16 vec4 = 256 vec4 of op(B) (1 vec4 per thread) */
        if (tb) {
            let bn = tid >> 2u;
            let bk4 = tid & 3u;
            let vb = g4_b[b_base4 + (col0 + bn) * ldb4 + k0_4 + bk4];
            let bl0 = bk4 * 4u;
            sm_b[(bl0 + 0u) * 68u + bn] = vb.x;
            sm_b[(bl0 + 1u) * 68u + bn] = vb.y;
            sm_b[(bl0 + 2u) * 68u + bn] = vb.z;
            sm_b[(bl0 + 3u) * 68u + bn] = vb.w;
        } else {
            let bk = tid >> 4u;
            let bn4 = tid & 15u;
            let vb = g4_b[b_base4 + (t * 16u + bk) * ldb4 + (col0 >> 2u) + bn4];
            let bo = bk * 68u + bn4 * 4u;
            sm_b[bo + 0u] = vb.x;
            sm_b[bo + 1u] = vb.y;
            sm_b[bo + 2u] = vb.z;
            sm_b[bo + 3u] = vb.w;
        }

        workgroupBarrier();

        let am_base = ty * 4u;
        let bn_base = tx * 4u;
        for (var kk = 0u; kk < 16u; kk = kk + 1u) {
            let a_off_s = kk * 65u + am_base;
            let b_off_s = kk * 68u + bn_base;
            let a0 = sm_a[a_off_s];
            let a1 = sm_a[a_off_s + 1u];
            let a2 = sm_a[a_off_s + 2u];
            let a3 = sm_a[a_off_s + 3u];
            let bv = vec4<f32>(
                sm_b[b_off_s],
                sm_b[b_off_s + 1u],
                sm_b[b_off_s + 2u],
                sm_b[b_off_s + 3u]
            );
            acc0 = fma(vec4<f32>(a0), bv, acc0);
            acc1 = fma(vec4<f32>(a1), bv, acc1);
            acc2 = fma(vec4<f32>(a2), bv, acc2);
            acc3 = fma(vec4<f32>(a3), bv, acc3);
        }

        workgroupBarrier();
    }

    let alpha = vec4<f32>(g4_p.alpha);
    let beta = g4_p.beta;
    let r_base = row0 + ty * 4u;
    let c_col4 = (col0 >> 2u) + tx;
    let rows = array<vec4<f32>, 4>(acc0, acc1, acc2, acc3);
    for (var dr = 0u; dr < 4u; dr = dr + 1u) {
        let ci4 = c_base4 + (r_base + dr) * ldc4 + c_col4;
        let prod = alpha * rows[dr];
        if (beta == 0.0) {
            g4_c[ci4] = prod;
        } else {
            g4_c[ci4] = fma(vec4<f32>(beta), g4_c[ci4], prod);
        }
    }
}

/* Elementwise vector math */
struct VMathParams {
    n: u32,
    alpha: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read_write> vm_a: array<f32>;
@group(0) @binding(1) var<storage, read_write> vm_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> vm_c: array<f32>;
@group(0) @binding(3) var<uniform> vm_p: VMathParams;

@compute @workgroup_size(256, 1, 1)
fn gdft_axpy(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.y * (nwg.x * 256u) + gid.x;
    if (idx < vm_p.n) {
        vm_b[idx] = fma(vm_p.alpha, vm_a[idx], vm_b[idx]);
    }
}

@compute @workgroup_size(256, 1, 1)
fn gdft_scale(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.y * (nwg.x * 256u) + gid.x;
    if (idx < vm_p.n) {
        vm_a[idx] = vm_a[idx] * vm_p.alpha;
    }
}

@compute @workgroup_size(256, 1, 1)
fn gdft_hadamard(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.y * (nwg.x * 256u) + gid.x;
    if (idx < vm_p.n) {
        vm_c[idx] = vm_a[idx] * vm_b[idx];
    }
}

@compute @workgroup_size(256, 1, 1)
fn gdft_inv_sqrt(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.y * (nwg.x * 256u) + gid.x;
    if (idx < vm_p.n) {
        vm_b[idx] = inverseSqrt(vm_a[idx]);
    }
}

/* Parallel dot product reduction (64 workgroups x 256 threads) */
var<workgroup> sm_red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn gdft_reduce_dot(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    var acc = 0.0;
    let stride = 256u * 64u;
    var i = gid.x;
    while (i < vm_p.n) {
        acc = fma(vm_a[i], vm_b[i], acc);
        i = i + stride;
    }
    sm_red[lid.x] = acc;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            sm_red[lid.x] = sm_red[lid.x] + sm_red[lid.x + s];
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        vm_c[wgid.x] = sm_red[0];
    }
}

/* Packing, unpacking, transposes, and matrix reductions */
struct ShapeParams {
    d0: u32,
    d1: u32,
    d2: u32,
    d3: u32,
    d4: u32,
    f0: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> sh_in: array<f32>;
@group(0) @binding(1) var<storage, read_write> sh_out: array<f32>;
@group(0) @binding(2) var<uniform> sh_p: ShapeParams;

@compute @workgroup_size(16, 16, 1)
fn gdft_sym_unpack(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = sh_p.d0;
    let nbatch = sh_p.d1;
    let col = gid.x;
    let row = gid.y;
    let b = gid.z;
    if (b >= nbatch || row >= n || col >= n) {
        return;
    }
    let lo = max(row, col);
    let hi = min(row, col);
    let tri = (n * (n + 1u)) >> 1u;
    let pidx = b * tri + ((lo * (lo + 1u)) >> 1u) + hi;
    sh_out[b * n * n + row * n + col] = sh_in[pidx];
}

@compute @workgroup_size(256, 1, 1)
fn gdft_sym_pack(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = sh_p.d0;
    let nbatch = sh_p.d1;
    let tri = (n * (n + 1u)) >> 1u;
    let idx = gid.x;
    let b = gid.y;
    if (b >= nbatch || idx >= tri) {
        return;
    }
    let f = floor((sqrt(8.0 * f32(idx) + 1.0) - 1.0) * 0.5);
    var row = u32(f);
    while (((row + 1u) * (row + 2u)) >> 1u <= idx) {
        row = row + 1u;
    }
    while (((row * (row + 1u)) >> 1u) > idx) {
        row = row - 1u;
    }
    let col = idx - ((row * (row + 1u)) >> 1u);
    sh_out[b * tri + idx] = sh_in[b * n * n + row * n + col];
}

@compute @workgroup_size(16, 16, 1)
fn gdft_transpose_pni(@builtin(global_invocation_id) gid: vec3<u32>) {
    let naux = sh_p.d0;
    let n = sh_p.d1;
    let nocc = sh_p.d2;
    let i = gid.x;
    let mu = gid.y;
    let p = gid.z;
    if (p >= naux || mu >= n || i >= nocc) {
        return;
    }
    sh_out[(mu * naux + p) * nocc + i] = sh_in[(p * n + mu) * nocc + i];
}

@compute @workgroup_size(16, 16, 1)
fn gdft_transpose_onv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nocc = sh_p.d0;
    let naux = sh_p.d1;
    let nvirt = sh_p.d2;
    let p = gid.x;
    let a = gid.y;
    let i = gid.z;
    if (i >= nocc || a >= nvirt || p >= naux) {
        return;
    }
    sh_out[(i * nvirt + a) * naux + p] = sh_in[(i * naux + p) * nvirt + a];
}

@compute @workgroup_size(16, 16, 1)
fn gdft_transpose_pin(@builtin(global_invocation_id) gid: vec3<u32>) {
    let naux = sh_p.d0;
    let n = sh_p.d1;
    let k = sh_p.d2;
    let mu = gid.x;
    let i = gid.y;
    let p = gid.z;
    if (p >= naux || i >= k || mu >= n) {
        return;
    }
    sh_out[(p * k + i) * n + mu] = sh_in[(p * n + mu) * k + i];
}

@compute @workgroup_size(16, 16, 1)
fn gdft_pack_r_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cnt = sh_p.d0;
    let n = sh_p.d1;
    let k = sh_p.d2;
    let j = gid.x;
    let c = gid.y;
    let mu = gid.z;
    if (mu >= n || c >= cnt || j >= k) {
        return;
    }
    sh_out[(mu * cnt + c) * k + j] = sh_in[(c * n + mu) * k + j];
}

@compute @workgroup_size(16, 16, 1)
fn gdft_unpack_half_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let naux = sh_p.d0;
    let n = sh_p.d1;
    let cw = sh_p.d2;
    let k = sh_p.d3;
    let cl = sh_p.d4;
    let j = gid.x;
    let p = gid.y;
    let mu = gid.z;
    if (mu >= n || p >= naux || j >= k) {
        return;
    }
    let cwk = cw * k;
    sh_out[(mu * naux + p) * k + j] = sh_in[(p * n + mu) * cwk + cl * k + j];
}

@compute @workgroup_size(16, 16, 1)
fn gdft_symmetrize_add_t(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = sh_p.d0;
    let j = gid.x;
    let i = gid.y;
    if (i >= n || j >= n) {
        return;
    }
    sh_out[i * n + j] = sh_in[i * n + j] + sh_in[j * n + i];
}

@compute @workgroup_size(16, 16, 1)
fn gdft_reduce_sum_sym(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = sh_p.d0;
    let nchunks = sh_p.d1;
    let add_t = sh_p.d2 != 0u;
    let j = gid.x;
    let i = gid.y;
    if (i >= n || j >= n) {
        return;
    }
    let nn = n * n;
    let ij = i * n + j;
    let ji = j * n + i;
    var acc = 0.0;
    for (var c = 0u; c < nchunks; c = c + 1u) {
        acc = acc + sh_in[c * nn + ij];
        if (add_t) {
            acc = acc + sh_in[c * nn + ji];
        }
    }
    sh_out[ij] = acc;
}

@compute @workgroup_size(256, 1, 1)
fn gdft_reduce_sum_axis0(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let nbatch = sh_p.d0;
    let nelem = sh_p.d1;
    let beta = sh_p.f0;
    let idx = gid.y * (nwg.x * 256u) + gid.x;
    if (idx >= nelem) {
        return;
    }
    var acc = 0.0;
    if (beta != 0.0) {
        acc = beta * sh_out[idx];
    }
    for (var b = 0u; b < nbatch; b = b + 1u) {
        acc = acc + sh_in[b * nelem + idx];
    }
    sh_out[idx] = acc;
}

/* MP2 energy & amplitude kernels */
struct Mp2Params {
    d0: u32,
    d1: u32,
    d2: u32,
    d3: u32,
    d4: u32,
    d5: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> mp_k: array<f32>;
@group(0) @binding(1) var<storage, read> mp_pij: array<i32>;
@group(0) @binding(2) var<storage, read> mp_eo: array<f32>;
@group(0) @binding(3) var<storage, read> mp_ev: array<f32>;
@group(0) @binding(4) var<storage, read_write> mp_out0: array<f32>;
@group(0) @binding(5) var<storage, read_write> mp_out1: array<f32>;
@group(0) @binding(6) var<uniform> mp_p: Mp2Params;

var<workgroup> sm_os: array<f32, 256>;
var<workgroup> sm_ss: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn gdft_mp2_e2_reduce(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let nvirt = mp_p.d0;
    let npairs = mp_p.d1;
    let tgid = wgid.x;
    if (tgid >= npairs) {
        return;
    }
    let oi = u32(mp_pij[2u * tgid]);
    let oj = u32(mp_pij[2u * tgid + 1u]);
    let sym_wt = select(2.0, 1.0, oi == oj);
    let eij = mp_eo[oi] + mp_eo[oj];
    let vv = nvirt * nvirt;
    let kbase = tgid * vv;
    var acc_os = 0.0;
    var acc_ss = 0.0;
    var idx = lid.x;
    while (idx < vv) {
        let a = idx / nvirt;
        let b = idx - a * nvirt;
        let kab = mp_k[kbase + idx];
        let kba = mp_k[kbase + b * nvirt + a];
        let inv_d = 1.0 / (eij - mp_ev[a] - mp_ev[b]);
        acc_os = fma(kab * kab, inv_d, acc_os);
        acc_ss = fma(kab * (kab - kba), inv_d, acc_ss);
        idx = idx + 256u;
    }
    sm_os[lid.x] = acc_os;
    sm_ss[lid.x] = acc_ss;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            sm_os[lid.x] = sm_os[lid.x] + sm_os[lid.x + s];
            sm_ss[lid.x] = sm_ss[lid.x] + sm_ss[lid.x + s];
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        mp_out0[tgid] = sym_wt * sm_os[0];
        mp_out1[tgid] = sym_wt * sm_ss[0];
    }
}

@compute @workgroup_size(256, 1, 1)
fn gdft_mp2_e2_block(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let i0 = mp_p.d0;
    let bi = mp_p.d1;
    let j0 = mp_p.d2;
    let bj = mp_p.d3;
    let nvirt = mp_p.d4;
    let pair_offset = mp_p.d5;
    let tgid = wgid.x;
    var li = 0u;
    var lj = 0u;
    if (i0 == j0) {
        var rem = tgid;
        while (li < bi && rem >= (bi - li)) {
            rem = rem - (bi - li);
            li = li + 1u;
        }
        if (li >= bi) {
            return;
        }
        lj = li + rem;
    } else {
        if (tgid >= bi * bj) {
            return;
        }
        li = tgid / bj;
        lj = tgid - li * bj;
    }
    let gi = i0 + li;
    let gj = j0 + lj;
    let sym_wt = select(2.0, 1.0, gi == gj);
    let eij = mp_eo[gi] + mp_eo[gj];
    let ldk = bj * nvirt;
    let row_base = li * nvirt;
    let col_base = lj * nvirt;
    let lane = lid.x & 31u;
    let wid = lid.x >> 5u;
    var acc_os = 0.0;
    var acc_ss = 0.0;
    var a = wid;
    while (a < nvirt) {
        let eija = eij - mp_ev[a];
        let row_a = (row_base + a) * ldk + col_base;
        if (lane == 0u) {
            let kaa = mp_k[row_a + a];
            acc_os = fma(kaa * kaa, 1.0 / (eija - mp_ev[a]), acc_os);
        }
        var b = a + 1u + lane;
        while (b < nvirt) {
            let kab = mp_k[row_a + b];
            let kba = mp_k[(row_base + b) * ldk + col_base + a];
            let inv_d = 1.0 / (eija - mp_ev[b]);
            let diff = kab - kba;
            acc_os = fma(fma(kab, kab, kba * kba), inv_d, acc_os);
            acc_ss = fma(diff * diff, inv_d, acc_ss);
            b = b + 32u;
        }
        a = a + 8u;
    }
    sm_os[lid.x] = acc_os;
    sm_ss[lid.x] = acc_ss;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            sm_os[lid.x] = sm_os[lid.x] + sm_os[lid.x + s];
            sm_ss[lid.x] = sm_ss[lid.x] + sm_ss[lid.x + s];
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        mp_out0[pair_offset + tgid] = sym_wt * sm_os[0];
        mp_out1[pair_offset + tgid] = sym_wt * sm_ss[0];
    }
}

@compute @workgroup_size(16, 16, 1)
fn gdft_mp2_pair_amp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i0 = mp_p.d0;
    let bi = mp_p.d1;
    let j0 = mp_p.d2;
    let bj = mp_p.d3;
    let nvirt = mp_p.d4;
    let has_tt = mp_p.d5 != 0u;
    let b = gid.x;
    let a = gid.y;
    let p = gid.z;
    if (b >= nvirt || a >= nvirt || p >= bi * bj) {
        return;
    }
    let li = p / bj;
    let lj = p - li * bj;
    let ldk = bj * nvirt;
    let idx = (li * nvirt + a) * ldk + lj * nvirt + b;
    let inv_d = 1.0 / (mp_eo[i0 + li] + mp_eo[j0 + lj] - mp_ev[a] - mp_ev[b]);
    let tab = mp_k[idx] * inv_d;
    mp_out0[idx] = tab;
    if (has_tt) {
        let idx_t = (li * nvirt + b) * ldk + lj * nvirt + a;
        let tba = mp_k[idx_t] * inv_d;
        mp_out1[idx] = fma(2.0, tab, -tba);
    }
}

@compute @workgroup_size(16, 16, 1)
fn gdft_mp2_pair_amp_sym(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i0 = mp_p.d0;
    let bi = mp_p.d1;
    let j0 = mp_p.d2;
    let bj = mp_p.d3;
    let nocc = mp_p.d4;
    let nvirt = mp_p.d5;
    let b = gid.x;
    let a = gid.y;
    let p = gid.z;
    if (b >= nvirt || a >= nvirt || p >= bi * bj) {
        return;
    }
    let li = p / bj;
    let lj = p - li * bj;
    let ii = i0 + li;
    let jj = j0 + lj;
    if (ii > jj) {
        return;
    }
    let ldk = bj * nvirt;
    let idx = (li * nvirt + a) * ldk + lj * nvirt + b;
    let idx_t = (li * nvirt + b) * ldk + lj * nvirt + a;
    let inv_d = 1.0 / (mp_eo[ii] + mp_eo[jj] - mp_ev[a] - mp_ev[b]);
    let tab = mp_k[idx] * inv_d;
    let tba = mp_k[idx_t] * inv_d;
    let ttab = fma(2.0, tab, -tba);
    let ov = nocc * nvirt;
    let dst1 = (ii * nvirt + a) * ov + (jj * nvirt + b);
    mp_out0[dst1] = tab;
    mp_out1[dst1] = ttab;
    if (ii < jj) {
        let dst2 = (jj * nvirt + b) * ov + (ii * nvirt + a);
        mp_out0[dst2] = tab;
        mp_out1[dst2] = ttab;
    }
}

/* XC grid kernels */
struct XcParams {
    n: u32,
    np: u32,
    is_gga: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<storage, read> xc_phi: array<f32>;
@group(0) @binding(1) var<storage, read> xc_dx: array<f32>;
@group(0) @binding(2) var<storage, read> xc_dy: array<f32>;
@group(0) @binding(3) var<storage, read> xc_dz: array<f32>;
@group(0) @binding(4) var<storage, read> xc_xmat: array<f32>;
@group(0) @binding(5) var<storage, read_write> xc_rho: array<f32>;
@group(0) @binding(6) var<storage, read_write> xc_grad: array<f32>;
@group(0) @binding(7) var<uniform> xc_p: XcParams;

@compute @workgroup_size(256, 1, 1)
fn gdft_xc_rho_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = xc_p.n;
    let np = xc_p.np;
    let is_gga = xc_p.is_gga != 0u;
    let p = gid.x;
    if (p >= np) {
        return;
    }
    var r = 0.0;
    var gx = 0.0;
    var gy = 0.0;
    var gz = 0.0;
    for (var mu = 0u; mu < n; mu = mu + 1u) {
        let idx = mu * np + p;
        let xv = xc_xmat[idx];
        r = fma(xc_phi[idx], xv, r);
        if (is_gga) {
            gx = fma(xc_dx[idx], xv, gx);
            gy = fma(xc_dy[idx], xv, gy);
            gz = fma(xc_dz[idx], xv, gz);
        }
    }
    xc_rho[p] = r;
    if (is_gga) {
        xc_grad[p] = 2.0 * gx;
        xc_grad[np + p] = 2.0 * gy;
        xc_grad[2u * np + p] = 2.0 * gz;
    }
}

/* XC weight_phi & weight_phi_t (split into 2-pass compatible or 10-binding single pass;
 * here we use 7 storage bindings max by passing w_rho+w_gx+w_gy+w_gz or split GGA
 * so it works even on strict 8-storage-buffer WebGPU adapters!).
 * Pass 0 (mode=0): wphi = (is_gga ? 0.5 : 1.0) * w0 * phi + (is_gga ? w1 * dx : 0)
 * Pass 1 (mode=1): wphi += w0 * dy + w1 * dz
 */
struct XcWeightParams {
    n: u32,
    np: u32,
    is_gga: u32,
    mode: u32,
};

@group(0) @binding(0) var<storage, read> xw_a: array<f32>;
@group(0) @binding(1) var<storage, read> xw_b: array<f32>;
@group(0) @binding(2) var<storage, read> xw_w0: array<f32>;
@group(0) @binding(3) var<storage, read> xw_w1: array<f32>;
@group(0) @binding(4) var<storage, read_write> xw_out0: array<f32>;
@group(0) @binding(5) var<storage, read_write> xw_out1: array<f32>;
@group(0) @binding(6) var<uniform> xw_p: XcWeightParams;

@compute @workgroup_size(16, 16, 1)
fn gdft_xc_weight_phi(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = xw_p.n;
    let np = xw_p.np;
    let p = gid.x;
    let mu = gid.y;
    if (mu >= n || p >= np) {
        return;
    }
    let idx = mu * np + p;
    if (xw_p.mode == 0u) {
        if (xw_p.is_gga != 0u) {
            xw_out0[idx] = fma(xw_w1[p], xw_b[idx], 0.5 * xw_w0[p] * xw_a[idx]);
        } else {
            xw_out0[idx] = xw_w0[p] * xw_a[idx];
        }
    } else {
        xw_out0[idx] = fma(xw_w1[p], xw_b[idx], fma(xw_w0[p], xw_a[idx], xw_out0[idx]));
    }
}

var<workgroup> sm_t0: array<f32, 272>; /* 16 * 17 */
var<workgroup> sm_t1: array<f32, 272>; /* 16 * 17 */

@compute @workgroup_size(16, 16, 1)
fn gdft_xc_weight_phi_t(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let n = xw_p.n;
    let np = xw_p.np;
    let p_in = wgid.x * 16u + lid.x;
    let mu_in = wgid.y * 16u + lid.y;
    if (p_in < np && mu_in < n) {
        let idx = mu_in * np + p_in;
        if (xw_p.mode == 0u) {
            let ph = xw_a[idx];
            sm_t0[lid.y * 17u + lid.x] = ph;
            if (xw_p.is_gga != 0u) {
                sm_t1[lid.y * 17u + lid.x] = fma(xw_w1[p_in], xw_b[idx], 0.5 * xw_w0[p_in] * ph);
            } else {
                sm_t1[lid.y * 17u + lid.x] = xw_w0[p_in] * ph;
            }
        } else {
            sm_t1[lid.y * 17u + lid.x] = fma(xw_w1[p_in], xw_b[idx], xw_w0[p_in] * xw_a[idx]);
        }
    }
    workgroupBarrier();
    let mu_out = wgid.y * 16u + lid.x;
    let p_out = wgid.x * 16u + lid.y;
    if (p_out < np && mu_out < n) {
        let oidx = p_out * n + mu_out;
        if (xw_p.mode == 0u) {
            xw_out0[oidx] = sm_t0[lid.x * 17u + lid.y];
            xw_out1[oidx] = sm_t1[lid.x * 17u + lid.y];
        } else {
            xw_out1[oidx] = xw_out1[oidx] + sm_t1[lid.x * 17u + lid.y];
        }
    }
}

/* TD-DFT MO response assembler (8 storage bindings, fits WebGPU minimum spec) */
struct TdParams {
    cnt: u32,
    nocc: u32,
    nvirt: u32,
    has_j: u32,
    paired: u32,
    write_amb: u32,
    exx: f32,
    _pad0: u32,
};

@group(0) @binding(0) var<storage, read> td_eo: array<f32>;
@group(0) @binding(1) var<storage, read> td_ev: array<f32>;
@group(0) @binding(2) var<storage, read> td_x: array<f32>;
@group(0) @binding(3) var<storage, read> td_j: array<f32>;
@group(0) @binding(4) var<storage, read> td_ka: array<f32>;
@group(0) @binding(5) var<storage, read> td_kb: array<f32>;
@group(0) @binding(6) var<storage, read_write> td_apb: array<f32>;
@group(0) @binding(7) var<storage, read_write> td_amb: array<f32>;
@group(0) @binding(8) var<uniform> td_p: TdParams;

@compute @workgroup_size(256, 1, 1)
fn gdft_td_mo_assemble(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let dim = td_p.nocc * td_p.nvirt;
    let tot = td_p.cnt * dim;
    let idx = gid.y * (nwg.x * 256u) + gid.x;
    if (idx >= tot) {
        return;
    }
    let rem = idx % dim;
    let i = rem / td_p.nvirt;
    let a = rem - i * td_p.nvirt;
    let d = (td_ev[a] - td_eo[i]) * td_x[idx];
    let jv = select(0.0, td_j[idx], td_p.has_j != 0u);
    var apb = d + jv;
    var amb = d;
    if (td_p.exx != 0.0) {
        let ka = td_ka[idx];
        if (td_p.paired != 0u) {
            let kb = td_kb[idx];
            apb = apb - td_p.exx * (ka + kb);
            amb = amb - td_p.exx * (ka - kb);
        } else {
            apb = apb - td_p.exx * ka;
        }
    }
    td_apb[idx] = apb;
    if (td_p.write_amb != 0u) {
        td_amb[idx] = amb;
    }
}

/* Symmetric outer dot-product of row blocks: out[i,j] = alpha * sum_e a[i,e]*b[j,e] */
struct SymDotParams {
    n: u32,
    k: u32,
    alpha: f32,
    _pad0: u32,
};

@group(0) @binding(0) var<storage, read> sd_a: array<f32>;
@group(0) @binding(1) var<storage, read> sd_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> sd_out: array<f32>;
@group(0) @binding(3) var<uniform> sd_p: SymDotParams;

var<workgroup> sm_sd: array<f32, 1024>; /* 64 threads * 16 accumulators (4 KB) */

@compute @workgroup_size(64, 1, 1)
fn gdft_sym_dot_rows(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let n = sd_p.n;
    let k = sd_p.k;
    let tid = lid.x;
    let tgid = wgid.x;
    let nt = (n + 3u) >> 2u;
    var ti = 0u;
    var tj = 0u;
    var acc_t = 0u;
    for (var r = 0u; r < nt; r = r + 1u) {
        let row_cnt = nt - r;
        if (tgid < acc_t + row_cnt) {
            ti = r;
            tj = r + (tgid - acc_t);
            break;
        }
        acc_t = acc_t + row_cnt;
    }
    let i0 = ti * 4u;
    let j0 = tj * 4u;
    var s0 = 0.0; var s1 = 0.0; var s2 = 0.0; var s3 = 0.0;
    var s4 = 0.0; var s5 = 0.0; var s6 = 0.0; var s7 = 0.0;
    var s8 = 0.0; var s9 = 0.0; var s10 = 0.0; var s11 = 0.0;
    var s12 = 0.0; var s13 = 0.0; var s14 = 0.0; var s15 = 0.0;
    var e = tid;
    while (e < k) {
        let ra0 = select(0.0, sd_a[(i0 + 0u) * k + e], i0 + 0u < n);
        let ra1 = select(0.0, sd_a[(i0 + 1u) * k + e], i0 + 1u < n);
        let ra2 = select(0.0, sd_a[(i0 + 2u) * k + e], i0 + 2u < n);
        let ra3 = select(0.0, sd_a[(i0 + 3u) * k + e], i0 + 3u < n);
        let rb0 = select(0.0, sd_b[(j0 + 0u) * k + e], j0 + 0u < n);
        let rb1 = select(0.0, sd_b[(j0 + 1u) * k + e], j0 + 1u < n);
        let rb2 = select(0.0, sd_b[(j0 + 2u) * k + e], j0 + 2u < n);
        let rb3 = select(0.0, sd_b[(j0 + 3u) * k + e], j0 + 3u < n);
        s0 = fma(ra0, rb0, s0); s1 = fma(ra0, rb1, s1); s2 = fma(ra0, rb2, s2); s3 = fma(ra0, rb3, s3);
        s4 = fma(ra1, rb0, s4); s5 = fma(ra1, rb1, s5); s6 = fma(ra1, rb2, s6); s7 = fma(ra1, rb3, s7);
        s8 = fma(ra2, rb0, s8); s9 = fma(ra2, rb1, s9); s10 = fma(ra2, rb2, s10); s11 = fma(ra2, rb3, s11);
        s12 = fma(ra3, rb0, s12); s13 = fma(ra3, rb1, s13); s14 = fma(ra3, rb2, s14); s15 = fma(ra3, rb3, s15);
        e = e + 64u;
    }
    let base = tid * 16u;
    sm_sd[base + 0u] = s0; sm_sd[base + 1u] = s1; sm_sd[base + 2u] = s2; sm_sd[base + 3u] = s3;
    sm_sd[base + 4u] = s4; sm_sd[base + 5u] = s5; sm_sd[base + 6u] = s6; sm_sd[base + 7u] = s7;
    sm_sd[base + 8u] = s8; sm_sd[base + 9u] = s9; sm_sd[base + 10u] = s10; sm_sd[base + 11u] = s11;
    sm_sd[base + 12u] = s12; sm_sd[base + 13u] = s13; sm_sd[base + 14u] = s14; sm_sd[base + 15u] = s15;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            let b0 = tid * 16u;
            let b1 = (tid + stride) * 16u;
            for (var u = 0u; u < 16u; u = u + 1u) {
                sm_sd[b0 + u] = sm_sd[b0 + u] + sm_sd[b1 + u];
            }
        }
        workgroupBarrier();
    }
    if (tid < 16u) {
        let di = tid >> 2u;
        let dj = tid & 3u;
        let ii = i0 + di;
        let jj = j0 + dj;
        if (ii < n && jj < n && ii <= jj) {
            let val = sd_p.alpha * sm_sd[tid];
            sd_out[ii * n + jj] = val;
            if (ii < jj) {
                sd_out[jj * n + ii] = val;
            }
        }
    }
}

/* Emulated double-precision (df64 = hi+lo vec2<f32>, ~48-bit mantissa) tiled DGEMM
 * using hardware FMA twoProd + Knuth twoSum so SCF/MP2/Opt converge identically to FP64.
 * Tile: BM=32, BN=32, BK=16, TM=2, TN=2 (@workgroup_size(16, 16, 1)).
 */
@group(0) @binding(0) var<storage, read> df_a: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> df_b: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> df_c: array<vec2<f32>>;
@group(0) @binding(3) var<uniform> df_p: GemmParams;

var<workgroup> sm_dfa: array<vec2<f32>, 528>; /* 16 * 33 */
var<workgroup> sm_dfb: array<vec2<f32>, 528>; /* 16 * 33 */

fn two_sum(a: f32, b: f32, one: f32) -> vec2<f32> {
    let s = fma(a, one, b);
    let v = fma(s, one, -a);
    let e = fma(a, one, -fma(s, one, -v)) + fma(b, one, -v);
    return vec2<f32>(s, e);
}

fn df64_add(a: vec2<f32>, b: vec2<f32>, one: f32) -> vec2<f32> {
    let s = two_sum(a.x, b.x, one);
    return two_sum(s.x, fma(s.y, one, a.y + b.y), one);
}

fn df64_fma(a: vec2<f32>, b: vec2<f32>, c: vec2<f32>, one: f32) -> vec2<f32> {
    let p_hi = a.x * b.x;
    let p_lo = fma(a.x, b.x, -p_hi) + fma(a.x, b.y, a.y * b.x);
    return df64_add(c, vec2<f32>(p_hi, p_lo), one);
}

@compute @workgroup_size(16, 16, 1)
fn gdft_dgemm_df64(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let m = df_p.m;
    let n = df_p.n;
    let k = df_p.k;
    let lda = df_p.lda;
    let ldb = df_p.ldb;
    let ldc = df_p.ldc;
    let a_base = df_p.a_off;
    let b_base = df_p.b_off;
    let c_base = df_p.c_off;

    let row0 = wgid.y * 32u;
    let col0 = wgid.x * 32u;
    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 16u + tx;

    var c00 = vec2<f32>(0.0, 0.0);
    var c01 = vec2<f32>(0.0, 0.0);
    var c10 = vec2<f32>(0.0, 0.0);
    var c11 = vec2<f32>(0.0, 0.0);

    let num_tiles = (k + 15u) >> 4u;
    for (var t = 0u; t < num_tiles; t = t + 1u) {
        let k0 = t * 16u;
        for (var e = 0u; e < 2u; e = e + 1u) {
            let idx = tid + e * 256u;
            let lm = idx >> 4u;
            let lk = idx & 15u;
            let gm = row0 + lm;
            let gk = k0 + lk;
            var va = vec2<f32>(0.0, 0.0);
            if (gm < m && gk < k) {
                va = df_a[a_base + gm * lda + gk];
            }
            sm_dfa[lk * 33u + lm] = va;

            let bk = idx >> 5u;
            let bn = idx & 31u;
            let gbk = k0 + bk;
            let gbn = col0 + bn;
            var vb = vec2<f32>(0.0, 0.0);
            if (gbk < k && gbn < n) {
                vb = df_b[b_base + gbk * ldb + gbn];
            }
            sm_dfb[bk * 33u + bn] = vb;
        }
        workgroupBarrier();

        let am = ty * 2u;
        let bn = tx * 2u;
        for (var kk = 0u; kk < 16u; kk = kk + 1u) {
            let a0 = sm_dfa[kk * 33u + am];
            let a1 = sm_dfa[kk * 33u + am + 1u];
            let b0 = sm_dfb[kk * 33u + bn];
            let b1 = sm_dfb[kk * 33u + bn + 1u];
            let one = df_p.alpha;
            c00 = df64_fma(a0, b0, c00, one);
            c01 = df64_fma(a0, b1, c01, one);
            c10 = df64_fma(a1, b0, c10, one);
            c11 = df64_fma(a1, b1, c11, one);
        }
        workgroupBarrier();
    }

    let r0 = row0 + ty * 2u;
    let r1 = r0 + 1u;
    let col_a = col0 + tx * 2u;
    let col_b = col_a + 1u;
    if (r0 < m && col_a < n) { df_c[c_base + r0 * ldc + col_a] = c00; }
    if (r0 < m && col_b < n) { df_c[c_base + r0 * ldc + col_b] = c01; }
    if (r1 < m && col_a < n) { df_c[c_base + r1 * ldc + col_a] = c10; }
    if (r1 < m && col_b < n) { df_c[c_base + r1 * ldc + col_b] = c11; }
}
