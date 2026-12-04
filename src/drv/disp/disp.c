/* Grimme D3 zero-damping (GD3) and Becke-Johnson damping (GD3BJ) dispersion energy and analytic gradient.
 * Reference data (c6ab pair table, reference coordination numbers and counts, covalent
 * radii, vdW pair radii, r4r2 factors) in d3_tbl.h match s-dftd3 exactly. */
#include "d3_tbl.h"
#include "gdft_arena.h"
#include "../priv.h"

static const float D3_K1 = 16.0f, D3_K2 = 4.0f / 3.0f, D3_K3 = 4.0f;

/* Reference C6 of the pair, column-major [iref + 7*jref] with the first index
 * always running over the references of the heavier element. */
static float c6_ref(int za, int zb, int i, int j) {
    const int hi = za > zb ? za : zb, lo = za > zb ? zb : za;
    const size_t base = ((size_t)(lo + hi * (hi - 1) / 2) - 1) * (D3_MAXREF * D3_MAXREF);
    return D3_C6AB[base + (size_t)(za > zb ? i + D3_MAXREF * j : j + D3_MAXREF * i)];
}

int gdft_disp_d3(const gdft_job *job, const gdft_mol *m, double *energy, double *grad) {
    if (!job->disp)
        return 0;
    const int natm = m->natm;
    for (int a = 0; a < natm; a++)
        if (m->z[a] <= 0 || m->z[a] > D3_ZMAX)
            return -1;

    const gdft_mark amark = gdft_arena_mark();
    float *cn = gdft_take_zeros((size_t)natm * sizeof(float));
    float *dcn_dr = grad ? gdft_take_zeros((size_t)natm * (size_t)natm * sizeof(float)) : NULL;
    float *dE_dcn = grad ? gdft_take_zeros((size_t)natm * sizeof(float)) : NULL;
    float *wt = gdft_take_zeros((size_t)natm * D3_MAXREF * sizeof(float));
    float *dwt = grad ? gdft_take_zeros((size_t)natm * D3_MAXREF * sizeof(float)) : NULL;

    /* 1. Fractional coordination numbers */
    for (int a = 0; a < natm; a++) {
        const float ra = D3_RCOV[m->z[a]];
        for (int b = a + 1; b < natm; b++) {
            const float dx = m->xyz_f[3 * a + 0] - m->xyz_f[3 * b + 0];
            const float dy = m->xyz_f[3 * a + 1] - m->xyz_f[3 * b + 1];
            const float dz = m->xyz_f[3 * a + 2] - m->xyz_f[3 * b + 2];
            const float r = sqrtf(dx * dx + dy * dy + dz * dz);
            if (r < 1e-6f)
                continue;
            const float rcov = D3_K2 * (ra + D3_RCOV[m->z[b]]);
            const float ex = expf(-D3_K1 * (rcov / r - 1.0f));
            const float f = 1.0f / (1.0f + ex);
            cn[a] += f, cn[b] += f;
            if (grad) {
                const float df_dr = -f * f * ex * D3_K1 * rcov / (r * r);
                dcn_dr[a * natm + b] = dcn_dr[b * natm + a] = df_dr;
            }
        }
    }

    /* 2. Reference state Gaussian weights */
    for (int a = 0; a < natm; a++) {
        const int za = m->z[a], nr = D3_NREF[za];
        float sum_w = 0.0f, sum_dw = 0.0f;
        for (int i = 0; i < nr; i++) {
            const float diff = cn[a] - D3_CNREF[za * D3_MAXREF + i];
            const float w = expf(-D3_K3 * diff * diff);
            wt[a * D3_MAXREF + i] = w;
            sum_w += w;
            if (grad) {
                const float dw = -2.0f * D3_K3 * diff * w;
                dwt[a * D3_MAXREF + i] = dw;
                sum_dw += dw;
            }
        }
        const float inv_w = sum_w > 1e-30f ? 1.0f / sum_w : 0.0f;
        for (int i = 0; i < nr; i++) {
            const float wi = wt[a * D3_MAXREF + i] * inv_w;
            if (grad)
                dwt[a * D3_MAXREF + i] = (dwt[a * D3_MAXREF + i] - wi * sum_dw) * inv_w;
            wt[a * D3_MAXREF + i] = wi;
        }
    }

    /* 3. Pairwise dispersion energy and direct + CN-chain derivatives */
    const int bj = job->disp == 2;
    const float s6 = (float)(job->disp_s6 > 0.0 ? job->disp_s6 : 1.0);
    const float s8 = (float)(job->disp_s8 != 0.0 ? job->disp_s8 : (bj ? 0.7875 : 0.722));
    const float a1 = (float)(job->disp_a1 > 0.0 ? job->disp_a1 : (bj ? 0.4289 : 1.217));
    const float a2 = (float)(job->disp_a2 > 0.0 ? job->disp_a2 : (bj ? 4.4407 : 0.0));
    double e_tot = 0.0;

    for (int a = 0; a < natm; a++) {
        const int za = m->z[a], nra = D3_NREF[za];
        for (int b = a + 1; b < natm; b++) {
            const int zb = m->z[b], nrb = D3_NREF[zb];
            const float dx = m->xyz_f[3 * a + 0] - m->xyz_f[3 * b + 0];
            const float dy = m->xyz_f[3 * a + 1] - m->xyz_f[3 * b + 1];
            const float dz = m->xyz_f[3 * a + 2] - m->xyz_f[3 * b + 2];
            const float r2 = dx * dx + dy * dy + dz * dz, r = sqrtf(r2);
            if (r < 1e-6f)
                continue;

            float c6 = 0.0f, dc6_da = 0.0f, dc6_db = 0.0f;
            for (int i = 0; i < nra; i++) {
                for (int j = 0; j < nrb; j++) {
                    const float c6ij = c6_ref(za, zb, i, j);
                    c6 += c6ij * wt[a * D3_MAXREF + i] * wt[b * D3_MAXREF + j];
                    if (grad) {
                        dc6_da += c6ij * dwt[a * D3_MAXREF + i] * wt[b * D3_MAXREF + j];
                        dc6_db += c6ij * wt[a * D3_MAXREF + i] * dwt[b * D3_MAXREF + j];
                    }
                }
            }
            const float qfac = 3.0f * D3_R2R4[za] * D3_R2R4[zb];
            const float c8 = qfac * c6;
            const float r0 = sqrtf(qfac); /* sqrt(C8 / C6) */
            const float r6 = r2 * r2 * r2, r8 = r6 * r2;

            const int hi = za > zb ? za : zb, lo = za > zb ? zb : za;
            const float rvdw = D3_VDWR[(size_t)(lo + hi * (hi - 1) / 2) - 1];
            float e6 = 0.0f, e8 = 0.0f, de_dr = 0.0f, de_dc6 = 0.0f;
            if (bj) {
                const float r0bj = a1 * r0 + a2;
                const float r0_2 = r0bj * r0bj, r0_6 = r0_2 * r0_2 * r0_2, r0_8 = r0_6 * r0_2;
                const float den6 = r6 + r0_6, den8 = r8 + r0_8;
                e6 = -s6 * c6 / den6;
                e8 = -s8 * c8 / den8;
                if (grad) {
                    de_dr = 6.0f * s6 * c6 * (r6 / r) / (den6 * den6) + 8.0f * s8 * c8 * (r8 / r) / (den8 * den8);
                    de_dc6 = -s6 / den6 - s8 * qfac / den8;
                }
            } else {
                const float sr6 = a1 > 0.0f ? a1 : 1.0f;
                const float t6 = powf(r / (sr6 * rvdw), -14.0f), t8 = powf(r / rvdw, -16.0f);
                const float f6 = 1.0f / (1.0f + 6.0f * t6), f8 = 1.0f / (1.0f + 6.0f * t8);
                e6 = -s6 * c6 * f6 / r6;
                e8 = -s8 * c8 * f8 / r8;
                if (grad) {
                    const float df6 = 84.0f * t6 * f6 * f6 / r;
                    const float df8 = 96.0f * t8 * f8 * f8 / r;
                    de_dr = s6 * c6 * (6.0f * f6 / (r6 * r) - df6 / r6) + s8 * c8 * (8.0f * f8 / (r8 * r) - df8 / r8);
                    de_dc6 = -s6 * f6 / r6 - s8 * qfac * f8 / r8;
                }
            }
            e_tot += (double)(e6 + e8);
            if (grad) {
                const double fac = (double)(de_dr / r);
                grad[3 * a + 0] += fac * dx, grad[3 * a + 1] += fac * dy, grad[3 * a + 2] += fac * dz;
                grad[3 * b + 0] -= fac * dx, grad[3 * b + 1] -= fac * dy, grad[3 * b + 2] -= fac * dz;
                dE_dcn[a] += de_dc6 * dc6_da;
                dE_dcn[b] += de_dc6 * dc6_db;
            }
        }
    }

    if (grad) {
        for (int a = 0; a < natm; a++) {
            for (int b = a + 1; b < natm; b++) {
                const float dx = m->xyz_f[3 * a + 0] - m->xyz_f[3 * b + 0];
                const float dy = m->xyz_f[3 * a + 1] - m->xyz_f[3 * b + 1];
                const float dz = m->xyz_f[3 * a + 2] - m->xyz_f[3 * b + 2];
                const float r = sqrtf(dx * dx + dy * dy + dz * dz);
                if (r < 1e-6f)
                    continue;
                const double c = (double)((dE_dcn[a] + dE_dcn[b]) * dcn_dr[a * natm + b] / r);
                grad[3 * a + 0] += c * dx, grad[3 * a + 1] += c * dy, grad[3 * a + 2] += c * dz;
                grad[3 * b + 0] -= c * dx, grad[3 * b + 1] -= c * dy, grad[3 * b + 2] -= c * dz;
            }
        }
    }
    if (energy)
        *energy += e_tot;
    gdft_arena_free(amark);
    return 0;
}

int gdft_disp_d3_hess(const gdft_job *job, const gdft_mol *m, double *hess) {
    if (!job->disp || !hess)
        return 0;
    const int natm = m->natm, nx = 3 * natm;
    for (int a = 0; a < natm; a++)
        if (m->z[a] <= 0 || m->z[a] > D3_ZMAX)
            return -1;

    const gdft_mark amark = gdft_arena_mark();
    float *cn = gdft_take_zeros((size_t)natm * sizeof(float));
    float *dcn_dr = gdft_take_zeros((size_t)natm * (size_t)natm * sizeof(float));
    float *d2cn_dr2 = gdft_take_zeros((size_t)natm * (size_t)natm * sizeof(float));
    float *dcn_dx = gdft_take_zeros((size_t)natm * (size_t)nx * sizeof(float));
    float *dE_dcn = gdft_take_zeros((size_t)natm * sizeof(float));
    float *d2E_dcn2 = gdft_take_zeros((size_t)natm * (size_t)natm * sizeof(float));
    float *wt = gdft_take_zeros((size_t)natm * D3_MAXREF * sizeof(float));
    float *dwt = gdft_take_zeros((size_t)natm * D3_MAXREF * sizeof(float));
    float *d2wt = gdft_take_zeros((size_t)natm * D3_MAXREF * sizeof(float));

    for (int a = 0; a < natm; a++) {
        const float ra = D3_RCOV[m->z[a]];
        for (int b = a + 1; b < natm; b++) {
            const float dx = m->xyz_f[3 * a + 0] - m->xyz_f[3 * b + 0];
            const float dy = m->xyz_f[3 * a + 1] - m->xyz_f[3 * b + 1];
            const float dz = m->xyz_f[3 * a + 2] - m->xyz_f[3 * b + 2];
            const float r = sqrtf(dx * dx + dy * dy + dz * dz);
            if (r < 1e-6f)
                continue;
            const float rcov = D3_K2 * (ra + D3_RCOV[m->z[b]]);
            const float c = D3_K1 * rcov;
            const float ex = expf(-D3_K1 * (rcov / r - 1.0f));
            const float f = 1.0f / (1.0f + ex);
            const float df_dr = -f * f * ex * c / (r * r);
            const float d2f_dr2 = df_dr * (-2.0f / r - (c / (r * r)) * (1.0f - 2.0f * f));
            cn[a] += f, cn[b] += f;
            dcn_dr[a * natm + b] = dcn_dr[b * natm + a] = df_dr;
            d2cn_dr2[a * natm + b] = d2cn_dr2[b * natm + a] = d2f_dr2;
            const float gx = df_dr * dx / r, gy = df_dr * dy / r, gz = df_dr * dz / r;
            dcn_dx[a * nx + 3 * a + 0] += gx, dcn_dx[a * nx + 3 * a + 1] += gy, dcn_dx[a * nx + 3 * a + 2] += gz;
            dcn_dx[a * nx + 3 * b + 0] -= gx, dcn_dx[a * nx + 3 * b + 1] -= gy, dcn_dx[a * nx + 3 * b + 2] -= gz;
            dcn_dx[b * nx + 3 * b + 0] -= gx, dcn_dx[b * nx + 3 * b + 1] -= gy, dcn_dx[b * nx + 3 * b + 2] -= gz;
            dcn_dx[b * nx + 3 * a + 0] += gx, dcn_dx[b * nx + 3 * a + 1] += gy, dcn_dx[b * nx + 3 * a + 2] += gz;
        }
    }

    for (int a = 0; a < natm; a++) {
        const int za = m->z[a], nr = D3_NREF[za];
        float sum_w = 0.0f, sum_dw = 0.0f, sum_d2w = 0.0f;
        for (int i = 0; i < nr; i++) {
            const float diff = cn[a] - D3_CNREF[za * D3_MAXREF + i];
            const float w = expf(-D3_K3 * diff * diff);
            const float dw = -2.0f * D3_K3 * diff * w;
            const float d2w = (-2.0f * D3_K3 + 4.0f * D3_K3 * D3_K3 * diff * diff) * w;
            wt[a * D3_MAXREF + i] = w;
            dwt[a * D3_MAXREF + i] = dw;
            d2wt[a * D3_MAXREF + i] = d2w;
            sum_w += w, sum_dw += dw, sum_d2w += d2w;
        }
        const float inv_w = sum_w > 1e-30f ? 1.0f / sum_w : 0.0f;
        for (int i = 0; i < nr; i++) {
            const float wi = wt[a * D3_MAXREF + i] * inv_w;
            const float dwi = (dwt[a * D3_MAXREF + i] - wi * sum_dw) * inv_w;
            const float d2wi = (d2wt[a * D3_MAXREF + i] - 2.0f * dwi * sum_dw - wi * sum_d2w) * inv_w;
            wt[a * D3_MAXREF + i] = wi;
            dwt[a * D3_MAXREF + i] = dwi;
            d2wt[a * D3_MAXREF + i] = d2wi;
        }
    }

    const int bj = job->disp == 2;
    const float s6 = (float)(job->disp_s6 > 0.0 ? job->disp_s6 : 1.0);
    const float s8 = (float)(job->disp_s8 != 0.0 ? job->disp_s8 : (bj ? 0.7875 : 0.722));
    const float a1 = (float)(job->disp_a1 > 0.0 ? job->disp_a1 : (bj ? 0.4289 : 1.217));
    const float a2 = (float)(job->disp_a2 > 0.0 ? job->disp_a2 : (bj ? 4.4407 : 0.0));

    for (int a = 0; a < natm; a++) {
        const int za = m->z[a], nra = D3_NREF[za];
        for (int b = a + 1; b < natm; b++) {
            const int zb = m->z[b], nrb = D3_NREF[zb];
            const float dr[3] = {
                m->xyz_f[3 * a + 0] - m->xyz_f[3 * b + 0],
                m->xyz_f[3 * a + 1] - m->xyz_f[3 * b + 1],
                m->xyz_f[3 * a + 2] - m->xyz_f[3 * b + 2],
            };
            const float r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2], r = sqrtf(r2);
            if (r < 1e-6f)
                continue;
            const float u[3] = { dr[0] / r, dr[1] / r, dr[2] / r };

            float c6 = 0.0f, dc6_da = 0.0f, dc6_db = 0.0f, d2c6_da2 = 0.0f, d2c6_db2 = 0.0f, d2c6_dab = 0.0f;
            for (int i = 0; i < nra; i++) {
                const float wa = wt[a * D3_MAXREF + i], dwa = dwt[a * D3_MAXREF + i], d2wa = d2wt[a * D3_MAXREF + i];
                for (int j = 0; j < nrb; j++) {
                    const float c6ij = c6_ref(za, zb, i, j);
                    const float wb = wt[b * D3_MAXREF + j], dwb = dwt[b * D3_MAXREF + j], d2wb = d2wt[b * D3_MAXREF + j];
                    c6 += c6ij * wa * wb;
                    dc6_da += c6ij * dwa * wb;
                    dc6_db += c6ij * wa * dwb;
                    d2c6_da2 += c6ij * d2wa * wb;
                    d2c6_db2 += c6ij * wa * d2wb;
                    d2c6_dab += c6ij * dwa * dwb;
                }
            }
            const float qfac = 3.0f * D3_R2R4[za] * D3_R2R4[zb];
            const float r0 = sqrtf(qfac);
            const float r6 = r2 * r2 * r2, r8 = r6 * r2;
            const int hi = za > zb ? za : zb, lo = za > zb ? zb : za;
            const float rvdw = D3_VDWR[(size_t)(lo + hi * (hi - 1) / 2) - 1];

            float de_dr = 0.0f, d2e_dr2 = 0.0f, de_dc6 = 0.0f, d2e_drdc6 = 0.0f;
            if (bj) {
                const float r0bj = a1 * r0 + a2;
                const float r0_2 = r0bj * r0bj, r0_6 = r0_2 * r0_2 * r0_2, r0_8 = r0_6 * r0_2;
                const float den6 = r6 + r0_6, den8 = r8 + r0_8;
                const float g6_r = 6.0f * s6 * r6 / (r * den6 * den6);
                const float g8_r = 8.0f * s8 * qfac * r8 / (r * den8 * den8);
                const float g6_rr = 6.0f * s6 * (r6 / r2) * (5.0f * r0_6 - 7.0f * r6) / (den6 * den6 * den6);
                const float g8_rr = 8.0f * s8 * qfac * (r8 / r2) * (7.0f * r0_8 - 9.0f * r8) / (den8 * den8 * den8);
                de_dr = c6 * (g6_r + g8_r);
                d2e_dr2 = c6 * (g6_rr + g8_rr);
                de_dc6 = -s6 / den6 - s8 * qfac / den8;
                d2e_drdc6 = g6_r + g8_r;
            } else {
                const float sr6 = a1 > 0.0f ? a1 : 1.0f;
                const float t6 = powf(r / (sr6 * rvdw), -14.0f), t8 = powf(r / rvdw, -16.0f);
                const float f6 = 1.0f / (1.0f + 6.0f * t6), f8 = 1.0f / (1.0f + 6.0f * t8);
                const float df6 = 84.0f * t6 * f6 * f6 / r;
                const float df8 = 96.0f * t8 * f8 * f8 / r;
                const float d2f6 = 84.0f * t6 * f6 * f6 / (r * r) * (12.0f * 14.0f * t6 * f6 - 15.0f);
                const float d2f8 = 96.0f * t8 * f8 * f8 / (r * r) * (12.0f * 16.0f * t8 * f8 - 17.0f);
                const float g6_r = s6 * (6.0f * f6 / (r6 * r) - df6 / r6);
                const float g8_r = s8 * qfac * (8.0f * f8 / (r8 * r) - df8 / r8);
                const float g6_rr = s6 * (-42.0f * f6 / r8 + 12.0f * df6 / (r6 * r) - d2f6 / r6);
                const float g8_rr = s8 * qfac * (-72.0f * f8 / (r8 * r2) + 16.0f * df8 / (r8 * r) - d2f8 / r8);
                de_dr = c6 * (g6_r + g8_r);
                d2e_dr2 = c6 * (g6_rr + g8_rr);
                de_dc6 = -s6 * f6 / r6 - s8 * qfac * f8 / r8;
                d2e_drdc6 = g6_r + g8_r;
            }
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) {
                    const double k = (double)(de_dr / r) * ((i == j ? 1.0 : 0.0) - (double)u[i] * u[j])
                        + (double)d2e_dr2 * (double)u[i] * u[j];
                    hess[(3 * a + i) * nx + 3 * a + j] += k;
                    hess[(3 * b + i) * nx + 3 * b + j] += k;
                    hess[(3 * a + i) * nx + 3 * b + j] -= k;
                    hess[(3 * b + i) * nx + 3 * a + j] -= k;
                }
            const float mix_fac = d2e_drdc6;
            for (int y = 0; y < nx; y++) {
                const double d_c6_y = (double)(dc6_da * dcn_dx[a * nx + y] + dc6_db * dcn_dx[b * nx + y]) * (double)mix_fac;
                for (int i = 0; i < 3; i++) {
                    const double val = d_c6_y * (double)u[i];
                    hess[(3 * a + i) * nx + y] += val;
                    hess[y * nx + 3 * a + i] += val;
                    hess[(3 * b + i) * nx + y] -= val;
                    hess[y * nx + 3 * b + i] -= val;
                }
            }
            dE_dcn[a] += de_dc6 * dc6_da;
            dE_dcn[b] += de_dc6 * dc6_db;
            d2E_dcn2[a * natm + a] += de_dc6 * d2c6_da2;
            d2E_dcn2[b * natm + b] += de_dc6 * d2c6_db2;
            d2E_dcn2[a * natm + b] += de_dc6 * d2c6_dab;
            d2E_dcn2[b * natm + a] += de_dc6 * d2c6_dab;
        }
    }

    for (int x = 0; x < nx; x++)
        for (int y = 0; y < nx; y++) {
            double acc = 0.0;
            for (int a = 0; a < natm; a++)
                for (int b = 0; b < natm; b++)
                    acc += (double)dcn_dx[a * nx + x] * (double)d2E_dcn2[a * natm + b] * (double)dcn_dx[b * nx + y];
            hess[x * nx + y] += acc;
        }

    for (int a = 0; a < natm; a++)
        for (int b = a + 1; b < natm; b++) {
            const float dr[3] = {
                m->xyz_f[3 * a + 0] - m->xyz_f[3 * b + 0],
                m->xyz_f[3 * a + 1] - m->xyz_f[3 * b + 1],
                m->xyz_f[3 * a + 2] - m->xyz_f[3 * b + 2],
            };
            const float r = sqrtf(dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]);
            if (r < 1e-6f)
                continue;
            const float u[3] = { dr[0] / r, dr[1] / r, dr[2] / r };
            const double wcn = (double)(dE_dcn[a] + dE_dcn[b]);
            const double df = (double)dcn_dr[a * natm + b] / (double)r;
            const double d2f = (double)d2cn_dr2[a * natm + b];
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) {
                    const double k = wcn * (df * ((i == j ? 1.0 : 0.0) - (double)u[i] * u[j]) + d2f * (double)u[i] * u[j]);
                    hess[(3 * a + i) * nx + 3 * a + j] += k;
                    hess[(3 * b + i) * nx + 3 * b + j] += k;
                    hess[(3 * a + i) * nx + 3 * b + j] -= k;
                    hess[(3 * b + i) * nx + 3 * a + j] -= k;
                }
        }
    gdft_arena_free(amark);
    return 0;
}
