/* Zero-copy O(N) C-ABI bridge kernels for external MD, sampling, and lattice-dynamics ecosystems. */
#include "gdft/gdft_bridge.h"
#include "gdft/gdft_api.h"
#include "gdft/gdft_arena.h"
#include "gdft/gdft_trc.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

static const char _IPI_HDR_POSDATA[12] = {'P', 'O', 'S', 'D', 'A', 'T', 'A', ' ', ' ', ' ', ' ', ' '};
static const char _IPI_HDR_FORCEREADY[12] = {'F', 'O', 'R', 'C', 'E', 'R', 'E', 'A', 'D', 'Y', ' ', ' '};

int gdft_bridge_abi_version(void) {
    return GDFT_BRIDGE_ABI_VERSION;
}

void gdft_bridge_cfg_init(gdft_bridge_cfg *cfg) {
    if (!cfg)
        return;
    cfg->vol_tol = GDFT_BRIDGE_VOL_TOL;
    cfg->dist_tol = GDFT_BRIDGE_DIST_TOL;
    cfg->asr_tol = GDFT_BRIDGE_ASR_TOL;
    cfg->asr_max_iter = GDFT_BRIDGE_ASR_MAX_ITER;
    cfg->nthreads = 1;
}

void gdft_bridge_frame_init(gdft_bridge_frame *frame, int32_t natm, int32_t unit_sys) {
    if (!frame)
        return;
    memset(frame, 0, sizeof(*frame));
    frame->abi_version = GDFT_BRIDGE_ABI_VERSION;
    frame->natm = natm;
    frame->unit_sys = unit_sys;
}

static gdft_bridge_cfg bridge_cfg(const gdft_bridge_cfg *cfg) {
    gdft_bridge_cfg c;
    if (cfg)
        c = *cfg;
    else
        gdft_bridge_cfg_init(&c);
    if (!(c.vol_tol > 0.0) || !isfinite(c.vol_tol))
        c.vol_tol = GDFT_BRIDGE_VOL_TOL;
    if (!(c.dist_tol > 0.0) || !isfinite(c.dist_tol))
        c.dist_tol = GDFT_BRIDGE_DIST_TOL;
    if (!(c.asr_tol > 0.0) || !isfinite(c.asr_tol))
        c.asr_tol = GDFT_BRIDGE_ASR_TOL;
    if (c.asr_max_iter <= 0)
        c.asr_max_iter = GDFT_BRIDGE_ASR_MAX_ITER;
    if (c.nthreads <= 0)
        c.nthreads = 1;
    return c;
}

int gdft_bridge_unit_factors(int unit_sys, double *e_scale, double *l_scale, double *f_scale, double *s_scale) {
    double es = 1.0;
    double ls = 1.0;
    switch (unit_sys) {
    case GDFT_BRIDGE_UNIT_AU:
    case GDFT_BRIDGE_UNIT_IPI:
        es = 1.0;
        ls = 1.0;
        break;
    case GDFT_BRIDGE_UNIT_LAMMPS:
    case GDFT_BRIDGE_UNIT_PHONO3PY:
        es = GDFT_BRIDGE_HARTREE_EV;
        ls = GDFT_BRIDGE_BOHR_ANG;
        break;
    case GDFT_BRIDGE_UNIT_OPENMM:
    case GDFT_BRIDGE_UNIT_PLUMED:
        es = GDFT_BRIDGE_HARTREE_KJ;
        ls = GDFT_BRIDGE_BOHR_ANG * 0.1;
        break;
    default:
        return GDFT_ERR_PARAM;
    }
    if (e_scale)
        *e_scale = es;
    if (l_scale)
        *l_scale = ls;
    if (f_scale)
        *f_scale = es / ls;
    if (s_scale)
        *s_scale = es / (ls * ls * ls);
    return GDFT_OK;
}

static double mat3_det(const double *m) {
    return m[0] * (m[4] * m[8] - m[5] * m[7])
         - m[1] * (m[3] * m[8] - m[5] * m[6])
         + m[2] * (m[3] * m[7] - m[4] * m[6]);
}

static int mat3_inv(const double *m, double *inv, double vol_tol) {
    double det = mat3_det(m);
    if (!isfinite(det) || fabs(det) < vol_tol)
        return GDFT_ERR_PARAM;
    double id = 1.0 / det;
    double c[9];
    c[0] = (m[4] * m[8] - m[5] * m[7]) * id;
    c[1] = (m[2] * m[7] - m[1] * m[8]) * id;
    c[2] = (m[1] * m[5] - m[2] * m[4]) * id;
    c[3] = (m[5] * m[6] - m[3] * m[8]) * id;
    c[4] = (m[0] * m[8] - m[2] * m[6]) * id;
    c[5] = (m[2] * m[3] - m[0] * m[5]) * id;
    c[6] = (m[3] * m[7] - m[4] * m[6]) * id;
    c[7] = (m[1] * m[6] - m[0] * m[7]) * id;
    c[8] = (m[0] * m[4] - m[1] * m[3]) * id;
    memcpy(inv, c, sizeof(c));
    return GDFT_OK;
}

int gdft_bridge_virial_stress(
    const double *cell,
    const double *in_tensor,
    double *out_tensor,
    int invert,
    const gdft_bridge_cfg *cfg) {
    GDFT_SPAN_FN("bridge");
    if (!cell || !in_tensor || !out_tensor)
        return GDFT_ERR_NULL;
    gdft_bridge_cfg c = bridge_cfg(cfg);
    double det = mat3_det(cell);
    double vol = fabs(det);
    if (!isfinite(vol) || vol < c.vol_tol)
        return GDFT_ERR_PARAM;
    double fac = invert ? -vol : (-1.0 / vol);
    for (int i = 0; i < 9; ++i)
        out_tensor[i] = in_tensor[i] * fac;
    return GDFT_OK;
}

static void scale_vec_block(const double *in_arr, double *out_arr, int64_t n, double scale) {
    int64_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    float64x2_t vs = vdupq_n_f64(scale);
    for (; i + 2 <= n; i += 2) {
        float64x2_t v = vld1q_f64(in_arr + i);
        vst1q_f64(out_arr + i, vmulq_f64(v, vs));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    __m256d vs = _mm256_set1_pd(scale);
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_loadu_pd(in_arr + i);
        _mm256_storeu_pd(out_arr + i, _mm256_mul_pd(v, vs));
    }
#endif
    for (; i < n; ++i)
        out_arr[i] = in_arr[i] * scale;
}

int gdft_bridge_scale_forces(
    const double *in_arr,
    double *out_arr,
    int64_t natm,
    double scale,
    int zero_net,
    const gdft_bridge_cfg *cfg) {
    GDFT_SPAN_FN("bridge");
    if (natm < 0 || !isfinite(scale))
        return GDFT_ERR_PARAM;
    if (natm == 0)
        return GDFT_OK;
    if (!in_arr || !out_arr)
        return GDFT_ERR_NULL;
    GDFT_SPAN_N("natm", (double)natm);
    gdft_bridge_cfg c = bridge_cfg(cfg);
    int64_t n3 = natm * 3;
#ifdef _OPENMP
    int nt = c.nthreads;
#pragma omp parallel num_threads(nt)
    {
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        int64_t lo = (n3 * tid) / nth;
        int64_t hi = (n3 * (tid + 1)) / nth;
        scale_vec_block(in_arr + lo, out_arr + lo, hi - lo, scale);
    }
#else
    (void)c;
    scale_vec_block(in_arr, out_arr, n3, scale);
#endif
    if (zero_net) {
        double sx = 0.0, sy = 0.0, sz = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : sx, sy, sz) schedule(static) num_threads(nt)
#endif
        for (int64_t a = 0; a < natm; ++a) {
            sx += out_arr[3 * a + 0];
            sy += out_arr[3 * a + 1];
            sz += out_arr[3 * a + 2];
        }
        double inv_n = 1.0 / (double)natm;
        sx *= inv_n;
        sy *= inv_n;
        sz *= inv_n;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
        for (int64_t a = 0; a < natm; ++a) {
            out_arr[3 * a + 0] -= sx;
            out_arr[3 * a + 1] -= sy;
            out_arr[3 * a + 2] -= sz;
        }
    }
    return GDFT_OK;
}

int gdft_bridge_frame_convert(
    const gdft_bridge_frame *src,
    gdft_bridge_frame *dst,
    int zero_net,
    const gdft_bridge_cfg *cfg) {
    GDFT_SPAN_FN("bridge");
    if (!src || !dst)
        return GDFT_ERR_NULL;
    if (src->abi_version != GDFT_BRIDGE_ABI_VERSION || dst->abi_version != GDFT_BRIDGE_ABI_VERSION)
        return GDFT_ERR_PARAM;
    if (src->natm < 0 || dst->natm != src->natm)
        return GDFT_ERR_PARAM;
    double se_s, sl_s, sf_s, ss_s;
    double de_s, dl_s, df_s, ds_s;
    int rc = gdft_bridge_unit_factors(src->unit_sys, &se_s, &sl_s, &sf_s, &ss_s);
    if (rc != GDFT_OK)
        return rc;
    rc = gdft_bridge_unit_factors(dst->unit_sys, &de_s, &dl_s, &df_s, &ds_s);
    if (rc != GDFT_OK)
        return rc;
    double re = de_s / se_s;
    double rl = dl_s / sl_s;
    double rf = df_s / sf_s;
    double rs = ds_s / ss_s;
    dst->periodic = src->periodic;
    dst->energy = src->energy * re;
    if (src->coords && dst->coords) {
        rc = gdft_bridge_scale_forces(src->coords, dst->coords, (int64_t)src->natm, rl, 0, cfg);
        if (rc != GDFT_OK)
            return rc;
    }
    if (src->cell && dst->cell)
        scale_vec_block(src->cell, dst->cell, 9, rl);
    if (src->forces && dst->forces) {
        rc = gdft_bridge_scale_forces(src->forces, dst->forces, (int64_t)src->natm, rf, zero_net, cfg);
        if (rc != GDFT_OK)
            return rc;
    }
    if (src->stress && dst->stress)
        scale_vec_block(src->stress, dst->stress, 9, rs);
    if (src->virial && dst->virial)
        scale_vec_block(src->virial, dst->virial, 9, re);
    if (src->charges && dst->charges && src->charges != dst->charges && src->natm > 0)
        memcpy(dst->charges, src->charges, (size_t)src->natm * sizeof(double));
    if (src->z_nums && dst->z_nums && src->z_nums != dst->z_nums && src->natm > 0)
        memcpy(dst->z_nums, src->z_nums, (size_t)src->natm * sizeof(int32_t));
    return GDFT_OK;
}

static void put_le_i32(uint8_t *p, int32_t v) {
    uint32_t u = (uint32_t)v;
    p[0] = (uint8_t)(u & 0xffu);
    p[1] = (uint8_t)((u >> 8) & 0xffu);
    p[2] = (uint8_t)((u >> 16) & 0xffu);
    p[3] = (uint8_t)((u >> 24) & 0xffu);
}

static int32_t get_le_i32(const uint8_t *p) {
    uint32_t u = (uint32_t)p[0]
               | ((uint32_t)p[1] << 8)
               | ((uint32_t)p[2] << 16)
               | ((uint32_t)p[3] << 24);
    return (int32_t)u;
}

static void put_le_f64(uint8_t *p, double v) {
    uint64_t u = 0;
    memcpy(&u, &v, sizeof(u));
    for (int i = 0; i < 8; ++i)
        p[i] = (uint8_t)((u >> (8 * i)) & 0xffu);
}

static double get_le_f64(const uint8_t *p) {
    uint64_t u = 0;
    for (int i = 0; i < 8; ++i)
        u |= ((uint64_t)p[i] << (8 * i));
    double v = 0.0;
    memcpy(&v, &u, sizeof(v));
    return v;
}

static void put_le_mat3_t(uint8_t *p, const double *m) {
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            put_le_f64(p + (size_t)(r * 3 + c) * 8u, m[c * 3 + r]);
}

static void get_le_mat3_t(const uint8_t *p, double *m) {
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            m[c * 3 + r] = get_le_f64(p + (size_t)(r * 3 + c) * 8u);
}

size_t gdft_bridge_ipi_bytes(int msg_kind, int32_t natm, int32_t extra_len) {
    if (natm < 0 || extra_len < 0)
        return 0;
    if (msg_kind == GDFT_BRIDGE_IPI_POSDATA)
        return (size_t)160u + (size_t)natm * 24u;
    if (msg_kind == GDFT_BRIDGE_IPI_FORCEREADY)
        return (size_t)100u + (size_t)natm * 24u + (size_t)extra_len;
    return 0;
}

int gdft_bridge_ipi_pack(
    int msg_kind,
    int32_t natm,
    const double *cell,
    const double *coords,
    double energy,
    const double *forces,
    const double *virial,
    const uint8_t *extra,
    int32_t extra_len,
    uint8_t *buf,
    size_t buf_cap,
    size_t *out_len,
    const gdft_bridge_cfg *cfg) {
    GDFT_SPAN_FN("bridge");
    if (!buf)
        return GDFT_ERR_NULL;
    if (natm < 0 || extra_len < 0)
        return GDFT_ERR_PARAM;
    size_t need = gdft_bridge_ipi_bytes(msg_kind, natm, msg_kind == GDFT_BRIDGE_IPI_FORCEREADY ? extra_len : 0);
    if (need == 0 || buf_cap < need)
        return GDFT_ERR_PARAM;
    gdft_bridge_cfg c = bridge_cfg(cfg);
    size_t off = 0;
    if (msg_kind == GDFT_BRIDGE_IPI_POSDATA) {
        if (!cell || (natm > 0 && !coords))
            return GDFT_ERR_NULL;
        double cell_t[9];
        double icell[9];
        for (int r = 0; r < 3; ++r)
            for (int col = 0; col < 3; ++col)
                cell_t[r * 3 + col] = cell[col * 3 + r];
        if (fabs(mat3_det(cell_t)) >= c.vol_tol) {
            int rc = mat3_inv(cell_t, icell, c.vol_tol);
            if (rc != GDFT_OK)
                return rc;
        } else {
            memset(icell, 0, sizeof(icell));
        }
        memcpy(buf + off, _IPI_HDR_POSDATA, GDFT_BRIDGE_IPI_HDR_LEN);
        off += GDFT_BRIDGE_IPI_HDR_LEN;
        for (int i = 0; i < 9; ++i) {
            put_le_f64(buf + off, cell_t[i]);
            off += 8u;
        }
        for (int i = 0; i < 9; ++i) {
            put_le_f64(buf + off, icell[i]);
            off += 8u;
        }
        put_le_i32(buf + off, natm);
        off += 4u;
        for (int64_t i = 0; i < (int64_t)natm * 3; ++i) {
            put_le_f64(buf + off, coords[i]);
            off += 8u;
        }
    } else if (msg_kind == GDFT_BRIDGE_IPI_FORCEREADY) {
        if (!virial || (natm > 0 && !forces) || (extra_len > 0 && !extra))
            return GDFT_ERR_NULL;
        memcpy(buf + off, _IPI_HDR_FORCEREADY, GDFT_BRIDGE_IPI_HDR_LEN);
        off += GDFT_BRIDGE_IPI_HDR_LEN;
        put_le_f64(buf + off, energy);
        off += 8u;
        put_le_i32(buf + off, natm);
        off += 4u;
        for (int64_t i = 0; i < (int64_t)natm * 3; ++i) {
            put_le_f64(buf + off, forces[i]);
            off += 8u;
        }
        put_le_mat3_t(buf + off, virial);
        off += 72u;
        put_le_i32(buf + off, extra_len);
        off += 4u;
        if (extra_len > 0) {
            memcpy(buf + off, extra, (size_t)extra_len);
            off += (size_t)extra_len;
        }
    } else {
        return GDFT_ERR_PARAM;
    }
    if (out_len)
        *out_len = off;
    return GDFT_OK;
}

int gdft_bridge_ipi_unpack(
    const uint8_t *buf,
    size_t buf_len,
    int *msg_kind,
    int32_t *natm,
    double *cell,
    double *coords,
    double *energy,
    double *forces,
    double *virial,
    uint8_t *extra,
    int32_t extra_cap,
    int32_t *extra_len,
    const gdft_bridge_cfg *cfg) {
    GDFT_SPAN_FN("bridge");
    (void)cfg;
    if (!buf)
        return GDFT_ERR_NULL;
    if (buf_len < GDFT_BRIDGE_IPI_HDR_LEN)
        return GDFT_ERR_PARAM;
    int32_t cap_natm = natm ? *natm : 0;
    if (memcmp(buf, _IPI_HDR_POSDATA, GDFT_BRIDGE_IPI_HDR_LEN) == 0) {
        if (buf_len < 160u)
            return GDFT_ERR_PARAM;
        int32_t n = get_le_i32(buf + 156u);
        if (n < 0 || buf_len < (size_t)160u + (size_t)n * 24u)
            return GDFT_ERR_PARAM;
        if (coords && natm && n > cap_natm)
            return GDFT_ERR_PARAM;
        if (msg_kind)
            *msg_kind = GDFT_BRIDGE_IPI_POSDATA;
        if (natm)
            *natm = n;
        if (cell)
            get_le_mat3_t(buf + 12u, cell);
        if (coords) {
            for (int64_t i = 0; i < (int64_t)n * 3; ++i)
                coords[i] = get_le_f64(buf + 160u + (size_t)i * 8u);
        }
        return GDFT_OK;
    }
    if (memcmp(buf, _IPI_HDR_FORCEREADY, GDFT_BRIDGE_IPI_HDR_LEN) == 0) {
        if (buf_len < 100u)
            return GDFT_ERR_PARAM;
        int32_t n = get_le_i32(buf + 20u);
        if (n < 0)
            return GDFT_ERR_PARAM;
        size_t vir_off = (size_t)24u + (size_t)n * 24u;
        if (buf_len < vir_off + 76u)
            return GDFT_ERR_PARAM;
        int32_t elen = get_le_i32(buf + vir_off + 72u);
        if (elen < 0 || buf_len < vir_off + 76u + (size_t)elen)
            return GDFT_ERR_PARAM;
        if (forces && natm && n > cap_natm)
            return GDFT_ERR_PARAM;
        if (extra && elen > extra_cap)
            return GDFT_ERR_PARAM;
        if (msg_kind)
            *msg_kind = GDFT_BRIDGE_IPI_FORCEREADY;
        if (natm)
            *natm = n;
        if (energy)
            *energy = get_le_f64(buf + 12u);
        if (forces) {
            for (int64_t i = 0; i < (int64_t)n * 3; ++i)
                forces[i] = get_le_f64(buf + 24u + (size_t)i * 8u);
        }
        if (virial)
            get_le_mat3_t(buf + vir_off, virial);
        if (extra_len)
            *extra_len = elen;
        if (extra && elen > 0)
            memcpy(extra, buf + vir_off + 76u, (size_t)elen);
        return GDFT_OK;
    }
    return GDFT_ERR_PARAM;
}

static int eval_cv_dist(
    const double *coords,
    int32_t i,
    int32_t j,
    double dist_tol,
    double *s_out,
    double *gi,
    double *gj) {
    double dx = coords[3 * j + 0] - coords[3 * i + 0];
    double dy = coords[3 * j + 1] - coords[3 * i + 1];
    double dz = coords[3 * j + 2] - coords[3 * i + 2];
    double r = sqrt(dx * dx + dy * dy + dz * dz);
    if (!isfinite(r) || r < dist_tol)
        return GDFT_ERR_PARAM;
    double inv_r = 1.0 / r;
    *s_out = r;
    gj[0] = dx * inv_r;
    gj[1] = dy * inv_r;
    gj[2] = dz * inv_r;
    gi[0] = -gj[0];
    gi[1] = -gj[1];
    gi[2] = -gj[2];
    return GDFT_OK;
}

static int eval_cv_angle(
    const double *coords,
    int32_t i,
    int32_t j,
    int32_t k,
    double dist_tol,
    double *s_out,
    double *gi,
    double *gj,
    double *gk) {
    double u[3], v[3];
    for (int d = 0; d < 3; ++d) {
        u[d] = coords[3 * i + d] - coords[3 * j + d];
        v[d] = coords[3 * k + d] - coords[3 * j + d];
    }
    double ru = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    double rv = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (ru < dist_tol || rv < dist_tol)
        return GDFT_ERR_PARAM;
    double uh[3] = {u[0] / ru, u[1] / ru, u[2] / ru};
    double vh[3] = {v[0] / rv, v[1] / rv, v[2] / rv};
    double cos_t = uh[0] * vh[0] + uh[1] * vh[1] + uh[2] * vh[2];
    if (cos_t > 1.0)
        cos_t = 1.0;
    else if (cos_t < -1.0)
        cos_t = -1.0;
    double sin_sq = 1.0 - cos_t * cos_t;
    double sin_t = sqrt(sin_sq > 1e-30 ? sin_sq : 1e-30);
    *s_out = acos(cos_t);
    for (int d = 0; d < 3; ++d) {
        gi[d] = -(vh[d] - cos_t * uh[d]) / (ru * sin_t);
        gk[d] = -(uh[d] - cos_t * vh[d]) / (rv * sin_t);
        gj[d] = -(gi[d] + gk[d]);
    }
    return GDFT_OK;
}

int gdft_bridge_plumed_bias(
    const double *coords,
    int32_t natm,
    int cv_kind,
    const int32_t *atoms,
    const double *cv_params,
    double target,
    double kappa,
    double *cv_val,
    double *bias_energy,
    double *forces,
    const gdft_bridge_cfg *cfg) {
    GDFT_SPAN_FN("bridge");
    if (!coords || !atoms)
        return GDFT_ERR_NULL;
    if (natm <= 0 || !isfinite(target) || !isfinite(kappa))
        return GDFT_ERR_PARAM;
    gdft_bridge_cfg c = bridge_cfg(cfg);
    double s = 0.0;
    double gi[3] = {0.0, 0.0, 0.0};
    double gj[3] = {0.0, 0.0, 0.0};
    double gk[3] = {0.0, 0.0, 0.0};
    int32_t ai = atoms[0];
    int32_t aj = atoms[1];
    int32_t ak = -1;
    if (ai < 0 || ai >= natm || aj < 0 || aj >= natm || ai == aj)
        return GDFT_ERR_PARAM;
    int rc = GDFT_OK;
    if (cv_kind == GDFT_BRIDGE_CV_DIST) {
        rc = eval_cv_dist(coords, ai, aj, c.dist_tol, &s, gi, gj);
    } else if (cv_kind == GDFT_BRIDGE_CV_ANGLE) {
        ak = atoms[2];
        if (ak < 0 || ak >= natm || ak == aj || ak == ai)
            return GDFT_ERR_PARAM;
        rc = eval_cv_angle(coords, ai, aj, ak, c.dist_tol, &s, gi, gj, gk);
    } else if (cv_kind == GDFT_BRIDGE_CV_COORD) {
        double r0 = cv_params ? cv_params[0] : 3.0;
        double nn = cv_params ? cv_params[1] : 6.0;
        double mm = cv_params ? cv_params[2] : 12.0;
        if (!(r0 > 0.0) || !(nn > 0.0) || !(mm > 0.0))
            return GDFT_ERR_PARAM;
        double r = 0.0;
        rc = eval_cv_dist(coords, ai, aj, c.dist_tol, &r, gi, gj);
        if (rc != GDFT_OK)
            return rc;
        double x = r / r0;
        double ds_dx = 0.0;
        if (fabs(x - 1.0) < 1e-5) {
            double dx = x - 1.0;
            double c0 = nn / mm;
            double c1 = (nn * (nn - mm)) / (2.0 * mm);
            double c2 = (nn * (nn - mm) * (2.0 * nn - mm - 3.0)) / (12.0 * mm);
            s = c0 + dx * (c1 + dx * c2);
            ds_dx = c1 + 2.0 * c2 * dx;
        } else {
            double xn = pow(x, nn);
            double xm = pow(x, mm);
            double denom = 1.0 - xm;
            s = (1.0 - xn) / denom;
            ds_dx = (-nn * pow(x, nn - 1.0) * denom + (1.0 - xn) * mm * pow(x, mm - 1.0)) / (denom * denom);
        }
        double pref = ds_dx / r0;
        for (int d = 0; d < 3; ++d) {
            gi[d] *= pref;
            gj[d] *= pref;
        }
    } else {
        return GDFT_ERR_PARAM;
    }
    if (rc != GDFT_OK)
        return rc;
    double diff = s - target;
    double eb = 0.5 * kappa * diff * diff;
    double fscale = -kappa * diff;
    if (cv_val)
        *cv_val = s;
    if (bias_energy)
        *bias_energy = eb;
    if (forces) {
        for (int d = 0; d < 3; ++d) {
            forces[3 * ai + d] += fscale * gi[d];
            forces[3 * aj + d] += fscale * gj[d];
        }
        if (cv_kind == GDFT_BRIDGE_CV_ANGLE) {
            for (int d = 0; d < 3; ++d)
                forces[3 * ak + d] += fscale * gk[d];
        }
    }
    return GDFT_OK;
}

int gdft_bridge_fc2_asr(double *fc2, int32_t natm, double *max_residual, const gdft_bridge_cfg *cfg) {
    GDFT_SPAN_FN("bridge");
    if (!fc2)
        return GDFT_ERR_NULL;
    if (natm <= 0)
        return GDFT_ERR_PARAM;
    gdft_bridge_cfg c = bridge_cfg(cfg);
    double inv_n = 1.0 / (double)natm;
    double res = 0.0;
    for (int iter = 0; iter < c.asr_max_iter; ++iter) {
        double sym_res = 0.0;
        for (int32_t i = 0; i < natm; ++i) {
            for (int32_t j = i; j < natm; ++j) {
                double *bij = fc2 + ((size_t)i * (size_t)natm + (size_t)j) * 9u;
                double *bji = fc2 + ((size_t)j * (size_t)natm + (size_t)i) * 9u;
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        double d = fabs(bij[a * 3 + b] - bji[b * 3 + a]);
                        if (d > sym_res)
                            sym_res = d;
                        double avg = 0.5 * (bij[a * 3 + b] + bji[b * 3 + a]);
                        bij[a * 3 + b] = avg;
                        bji[b * 3 + a] = avg;
                    }
                }
            }
        }
        res = 0.0;
        for (int32_t i = 0; i < natm; ++i) {
            double row_sum[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
            for (int32_t j = 0; j < natm; ++j) {
                const double *bij = fc2 + ((size_t)i * (size_t)natm + (size_t)j) * 9u;
                for (int m = 0; m < 9; ++m)
                    row_sum[m] += bij[m];
            }
            for (int m = 0; m < 9; ++m) {
                double a = fabs(row_sum[m]);
                if (a > res)
                    res = a;
            }
            for (int32_t j = 0; j < natm; ++j) {
                double *bij = fc2 + ((size_t)i * (size_t)natm + (size_t)j) * 9u;
                for (int m = 0; m < 9; ++m)
                    bij[m] -= row_sum[m] * inv_n;
            }
        }
        if (res <= c.asr_tol && sym_res <= c.asr_tol)
            break;
    }
    res = 0.0;
    for (int32_t i = 0; i < natm; ++i) {
        double row_sum[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        for (int32_t j = 0; j < natm; ++j) {
            const double *bij = fc2 + ((size_t)i * (size_t)natm + (size_t)j) * 9u;
            for (int m = 0; m < 9; ++m)
                row_sum[m] += bij[m];
        }
        for (int m = 0; m < 9; ++m) {
            double a = fabs(row_sum[m]);
            if (a > res)
                res = a;
        }
    }
    if (max_residual)
        *max_residual = res;
    return GDFT_OK;
}

static size_t next_pow2_sz(size_t n) {
    size_t p = 16u;
    while (p < n)
        p <<= 1u;
    return p;
}

static size_t pair_slot(uint64_t key, uint64_t *keys, uint8_t *used, size_t mask) {
    uint64_t h = key * 11400714819323198485ULL;
    size_t idx = (size_t)(h ^ (h >> 32)) & mask;
    while (used[idx] && keys[idx] != key)
        idx = (idx + 1u) & mask;
    return idx;
}

int gdft_bridge_fc3_asr(
    double *fc3,
    const int32_t *triplets,
    int64_t n_triplets,
    int32_t natm,
    double *max_residual,
    const gdft_bridge_cfg *cfg) {
    GDFT_SPAN_FN("bridge");
    (void)cfg;
    if (n_triplets < 0 || natm <= 0)
        return GDFT_ERR_PARAM;
    if (n_triplets == 0) {
        if (max_residual)
            *max_residual = 0.0;
        return GDFT_OK;
    }
    if (!fc3 || !triplets)
        return GDFT_ERR_NULL;
    for (int64_t t = 0; t < n_triplets; ++t) {
        int32_t i = triplets[3 * t + 0];
        int32_t j = triplets[3 * t + 1];
        int32_t k = triplets[3 * t + 2];
        if (i < 0 || i >= natm || j < 0 || j >= natm || k < 0 || k >= natm)
            return GDFT_ERR_PARAM;
    }
    size_t cap = next_pow2_sz((size_t)n_triplets * 2u + 1u);
    size_t mask = cap - 1u;
    gdft_mark mk = gdft_arena_mark();
    uint64_t *keys = (uint64_t *)gdft_take_zeros(cap * sizeof(uint64_t));
    uint8_t *used = (uint8_t *)gdft_take_zeros(cap * sizeof(uint8_t));
    int64_t *cnts = (int64_t *)gdft_take_zeros(cap * sizeof(int64_t));
    double *sums = (double *)gdft_take_zeros(cap * 27u * sizeof(double));
    if (!keys || !used || !cnts || !sums) {
        gdft_arena_free(mk);
        return GDFT_ERR_ALLOC;
    }
    for (int64_t t = 0; t < n_triplets; ++t) {
        uint64_t key = ((uint64_t)(uint32_t)triplets[3 * t + 0] << 32) | (uint32_t)triplets[3 * t + 1];
        size_t s = pair_slot(key, keys, used, mask);
        if (!used[s]) {
            used[s] = 1u;
            keys[s] = key;
        }
        cnts[s] += 1;
        double *acc = sums + s * 27u;
        const double *blk = fc3 + (size_t)t * 27u;
        for (int m = 0; m < 27; ++m)
            acc[m] += blk[m];
    }
    for (int64_t t = 0; t < n_triplets; ++t) {
        uint64_t key = ((uint64_t)(uint32_t)triplets[3 * t + 0] << 32) | (uint32_t)triplets[3 * t + 1];
        size_t s = pair_slot(key, keys, used, mask);
        double inv_c = 1.0 / (double)cnts[s];
        const double *acc = sums + s * 27u;
        double *blk = fc3 + (size_t)t * 27u;
        for (int m = 0; m < 27; ++m)
            blk[m] -= acc[m] * inv_c;
    }
    memset(sums, 0, cap * 27u * sizeof(double));
    for (int64_t t = 0; t < n_triplets; ++t) {
        uint64_t key = ((uint64_t)(uint32_t)triplets[3 * t + 0] << 32) | (uint32_t)triplets[3 * t + 1];
        size_t s = pair_slot(key, keys, used, mask);
        double *acc = sums + s * 27u;
        const double *blk = fc3 + (size_t)t * 27u;
        for (int m = 0; m < 27; ++m)
            acc[m] += blk[m];
    }
    double res = 0.0;
    for (size_t s = 0; s < cap; ++s) {
        if (!used[s])
            continue;
        const double *acc = sums + s * 27u;
        for (int m = 0; m < 27; ++m) {
            double a = fabs(acc[m]);
            if (a > res)
                res = a;
        }
    }
    gdft_arena_free(mk);
    if (max_residual)
        *max_residual = res;
    return GDFT_OK;
}
