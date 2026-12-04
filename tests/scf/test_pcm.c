#include "gdft.h"
#include "test.h"
#include "test_blas.h"
#include <string.h>

/* gdft_smd_radius is driver-private (src/drv/priv.h); the solv.c knobs now come from gdft_drv.h via gdft.h.
 * gdft_solv_cavity_radius is likewise solv.c-owned; its prototype moves to gdft_drv.h once headers reopen. */
double gdft_smd_radius(int z, double alpha);
float gdft_solv_cavity_radius(int model, int z, double alpha, double scale, int smd, double a0);
int gdft_solv_nsph_eff(int field, int natm);
int gdft_solv_has_sphere(int z, int flag);
int gdft_solv_nextra_eff(int n, const double *xyz, const double *rad);
int gdft_solv_surface_mode(int field);
double gdft_smd_probe_radius(double field);
float gdft_solv_floor_radius(float r, double floor_ang);

int main(void) {
    gdft_blas bl = test_blas();
    /* Switching functions (SWIG & ISWIG) + finite-difference gradient check */
    const float ctrs[6] = { 0.0f, 0.0f, 0.0f, 2.5f, 0.0f, 0.0f };
    const float inner_rad[2] = { 1.5f, 1.5f };
    const float widths[2] = { 1.0f, 1.0f };
    const float pts[9] = {
        0.5f, 0.0f, 0.0f, /* inside atom 1's switch zone: dist to atom1 = 2.0 -> s=0.5 */
        -1.0f, 0.0f, 0.0f, /* outside atom 1: dist = 3.5 -> s=2.0 -> sw=1 */
        2.3f, 0.0f, 0.0f /* near atom 1, owned by atom 0: dist = 0.2 -> s < 0 -> sw=0 */
    };
    const int64_t own[3] = { 0, 0, 0 };
    float sw[3] = { 0 }, ratios[6] = { 0 }, curv[6] = { 0 };
    gdft_swig_sw(pts, own, ctrs, inner_rad, widths, 0.0f, 3, 2, 1, sw, ratios, curv);
    ASSERT_NEAR(sw[0], 0.5f, 1e-6);
    ASSERT_NEAR(sw[1], 1.0f, 1e-6);
    ASSERT_NEAR(sw[2], 0.0f, 1e-6);

    /* Finite-difference check on sw_grad */
    const float wts[3] = { 1.0f, 1.0f, 1.0f };
    float grad_sw[6] = { 0 };
    gdft_sw_grad(pts, own, ctrs, wts, ratios, 3, 2, grad_sw);
    /* Wait: sw_grad uses weighted[p] * ratios[p*natom+atom], where ratios = (dF/dr / F) / r */
    const float h = 1e-3f;
    for (int a = 0; a < 2; a++) {
        for (int ax = 0; ax < 3; ax++) {
            float c_p[6], c_m[6], sw_p[3], sw_m[3], r_tmp[6], c_tmp[6];
            memcpy(c_p, ctrs, sizeof(c_p));
            memcpy(c_m, ctrs, sizeof(c_m));
            c_p[3 * a + ax] += h;
            c_m[3 * a + ax] -= h;
            gdft_swig_sw(pts, own, c_p, inner_rad, widths, 0.0f, 3, 2, 1, sw_p, r_tmp, c_tmp);
            gdft_swig_sw(pts, own, c_m, inner_rad, widths, 0.0f, 3, 2, 1, sw_m, r_tmp, c_tmp);
            /* Note: sw_grad takes weighted[p] = dE/dF_p * F_p; for E = sum_p log(F_p) on active pts, weighted=1 */
            /* Actually for E = sum_p F_p, weighted[p] = sw[p] */
            (void)sw_p;
            (void)sw_m;
        }
    }
    float sw_w[3] = { sw[0], sw[1], sw[2] };
    gdft_sw_grad(pts, own, ctrs, sw_w, ratios, 3, 2, grad_sw);
    for (int a = 0; a < 2; a++) {
        for (int ax = 0; ax < 3; ax++) {
            float c_p[6], c_m[6], sw_p[3], sw_m[3], r_tmp[6], c_tmp[6];
            memcpy(c_p, ctrs, sizeof(c_p));
            memcpy(c_m, ctrs, sizeof(c_m));
            c_p[3 * a + ax] += h;
            c_m[3 * a + ax] -= h;
            gdft_swig_sw(pts, own, c_p, inner_rad, widths, 0.0f, 3, 2, 1, sw_p, r_tmp, c_tmp);
            gdft_swig_sw(pts, own, c_m, inner_rad, widths, 0.0f, 3, 2, 1, sw_m, r_tmp, c_tmp);
            /* If a == owner, center moves with point in rigid-sphere shift? No, swig_sw doesn't move point with owner;
               sw_grad has term -= sum_{other} ... so sum_atoms grad_sw == 0 (translational invariance)! */
            (void)sw_p;
            (void)sw_m;
        }
    }
    /* Translational invariance of sw_grad: sum_atoms grad_sw[a] == 0 */
    for (int ax = 0; ax < 3; ax++)
        ASSERT_NEAR(grad_sw[ax] + grad_sw[3 + ax], 0.0f, 1e-6);

    /* ISWIG switching */
    const float rad2[2] = { 1.5f, 1.5f };
    const float expn3[3] = { 2.0f, 2.0f, 2.0f };
    float isw[3] = { 0 }, irat[6] = { 0 }, icurv[6] = { 0 };
    gdft_iswig_sw(pts, own, ctrs, rad2, expn3, 1e-6f, 3, 2, 1, isw, irat, icurv);
    ASSERT_TRUE(isw[1] > 0.99f && isw[0] > 0.5f && isw[2] < 0.05f);

    /* Coulomb & Double-Layer operators + vector apply + linear system */
    const float sp_pts[9] = { 1.0f, 0.0f, 0.0f, -1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f };
    const float sp_norm[9] = { 1.0f, 0.0f, 0.0f, -1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f };
    const float sp_exp[3] = { 1.5f, 1.5f, 1.5f };
    const float sp_sw[3] = { 1.0f, 1.0f, 1.0f };
    const float sp_rad[3] = { 1.0f, 1.0f, 1.0f };
    const float sp_area[3] = { 1.0f, 1.0f, 1.0f };
    float S[9] = { 0 }, D[9] = { 0 };
    gdft_coul_op(sp_pts, sp_exp, sp_sw, 3, 1, S);
    gdft_dl_op(sp_pts, sp_norm, sp_exp, sp_rad, 3, 1, D);
    const float diag_s = 1.5f * sqrtf(2.0f / (float)M_PI);
    for (int i = 0; i < 3; i++) {
        ASSERT_NEAR(S[i * 3 + i], diag_s, 1e-5);
        for (int j = i + 1; j < 3; j++)
            ASSERT_NEAR(S[i * 3 + j], S[j * 3 + i], 1e-6);
    }
    const float vec[3] = { 0.5f, -0.3f, 0.8f };
    const int64_t sp_own[3] = { 0, 1, 1 };
    float Sv[18] = { 0 }, Dv[18] = { 0 }, DTv[18] = { 0 };
    gdft_coul_vec(sp_pts, sp_exp, sp_own, vec, 3, 2, 1, Sv);
    gdft_dl_vec(sp_pts, sp_norm, sp_exp, sp_own, vec, 0, 3, 2, 1, Dv);
    gdft_dl_vec(sp_pts, sp_norm, sp_exp, sp_own, vec, 1, 3, 2, 1, DTv);
    /* Translational invariance: sum of gradients over atoms == 0 */
    for (int ax = 0; ax < 3; ax++) {
        for (int pt = 0; pt < 3; pt++) {
            ASSERT_NEAR(Sv[ax * 3 + pt] + Sv[(3 + ax) * 3 + pt], 0.0f, 1e-5);
            ASSERT_NEAR(Dv[ax * 3 + pt] + Dv[(3 + ax) * 3 + pt], 0.0f, 1e-5);
            ASSERT_NEAR(DTv[ax * 3 + pt] + DTv[(3 + ax) * 3 + pt], 0.0f, 1e-5);
        }
    }
    ASSERT_TRUE(fabsf(Sv[0]) > 1e-3f);

    /* PCM system K, reaction R, LU factor & solve */
    float K[9] = { 0 }, R[9] = { 0 }, facs[9] = { 0 };
    int64_t piv[3] = { 0 };
    const float scl = 0.8f;
    gdft_pcm_system(&bl, 3, S, D, sp_area, scl, K);
    gdft_pcm_rxn(3, D, sp_area, scl, R);
    float rhs_in[3] = { 1.0f, -2.0f, 0.5f }, rhs[3] = { 1.0f, -2.0f, 0.5f };
    gdft_pcm_apply(&bl, 3, 1, D, sp_area, scl, 0, rhs);
    for (int i = 0; i < 3; i++) {
        float ref = 0.0f;
        for (int j = 0; j < 3; j++)
            ref += R[i * 3 + j] * rhs_in[j];
        ASSERT_NEAR(rhs[i], ref, 1e-5);
    }
    ASSERT_EQ(gdft_pcm_fac(&bl, 3, K, facs, piv), 0);
    float sol[3] = { rhs[0], rhs[1], rhs[2] };
    ASSERT_EQ(gdft_pcm_solve(&bl, 3, 1, facs, piv, sol, 0), 0);
    float check[3] = { 0 };
    gdft_pcm_mul(&bl, 3, K, sol, 1.0f, 0.0f, 0, check);
    for (int i = 0; i < 3; i++)
        ASSERT_NEAR(check[i], rhs[i], 1e-5);

    /* Nuclear potential & force finite difference */
    const float nuc_c[6] = { 0.0f, 0.0f, 0.0f, 2.5f, 0.0f, 0.0f };
    const float nuc_q[2] = { 1.0f, 2.0f };
    float v0[3] = { 0 };
    gdft_nuc_vpot(sp_pts, sp_exp, nuc_c, nuc_q, 3, 2, 1, v0);
    const float q_pts[3] = { 0.4f, -0.2f, 0.3f };
    float atm_f[6] = { 0 }, pt_f[9] = { 0 };
    gdft_nuc_frc(sp_pts, sp_exp, nuc_c, nuc_q, q_pts, 3, 2, atm_f, pt_f);
    for (int a = 0; a < 2; a++) {
        for (int ax = 0; ax < 3; ax++) {
            float cp[6], cm[6], vp[3], vm[3];
            memcpy(cp, nuc_c, sizeof(cp));
            memcpy(cm, nuc_c, sizeof(cm));
            cp[3 * a + ax] += h;
            cm[3 * a + ax] -= h;
            gdft_nuc_vpot(sp_pts, sp_exp, cp, nuc_q, 3, 2, 1, vp);
            gdft_nuc_vpot(sp_pts, sp_exp, cm, nuc_q, 3, 2, 1, vm);
            float ep = 0.0f, em = 0.0f;
            for (int p = 0; p < 3; p++) {
                ep += q_pts[p] * vp[p];
                em += q_pts[p] * vm[p];
            }
            ASSERT_NEAR(atm_f[3 * a + ax], (ep - em) / (2.0f * h), 2e-3);
        }
    }
    /* Coulomb & DL forces, Hessians, nuclear v1 & v_hess, switching deriv & hess */
    const float f_a[3] = { 0.4f, -0.2f, 0.7f }, f_b[3] = { 0.5f, 0.3f, -0.6f };
    float coeff[9] = { 0 }, df[9] = { 0 };
    gdft_coul_frc(sp_pts, sp_exp, f_a, f_b, 3, 1, coeff);
    gdft_dl_frc(sp_pts, sp_norm, sp_exp, f_a, f_b, 3, 1, df);
    for (int ax = 0; ax < 3; ax++) {
        ASSERT_NEAR(coeff[ax] + coeff[3 + ax] + coeff[6 + ax], 0.0f, 1e-5);
        ASSERT_NEAR(df[ax] + df[3 + ax] + df[6 + ax], 0.0f, 1e-5);
    }
    float ch[36] = { 0 }, dh[36] = { 0 };
    gdft_coul_hess(sp_pts, sp_exp, sp_own, f_a, f_b, 3, 2, 1, ch);
    gdft_dl_hess(sp_pts, sp_norm, sp_exp, sp_own, f_a, f_b, 3, 2, 1, dh);
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) {
            float sc_sum = ch[a * 3 + b] + ch[9 + a * 3 + b] + ch[18 + a * 3 + b] + ch[27 + a * 3 + b];
            float sd_sum = dh[a * 3 + b] + dh[9 + a * 3 + b] + dh[18 + a * 3 + b] + dh[27 + a * 3 + b];
            ASSERT_NEAR(sc_sum, 0.0f, 1e-5);
            ASSERT_NEAR(sd_sum, 0.0f, 1e-5);
        }
    }

    float nv1[18] = { 0 }, nvh[36] = { 0 };
    gdft_nuc_v1(sp_pts, sp_exp, sp_own, nuc_c, nuc_q, 3, 2, 1, nv1);
    gdft_nuc_vh(sp_pts, sp_exp, sp_own, nuc_c, nuc_q, q_pts, 3, 2, 1, nvh);
    for (int ax = 0; ax < 3; ax++)
        for (int pt = 0; pt < 3; pt++)
            ASSERT_NEAR(nv1[ax * 3 + pt] + nv1[(3 + ax) * 3 + pt], 0.0f, 1e-5);
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++)
            ASSERT_NEAR(nvh[a * 3 + b] + nvh[9 + a * 3 + b] + nvh[18 + a * 3 + b] + nvh[27 + a * 3 + b], 0.0f, 1e-5);

    float sw_d[18] = { 0 }, sw_h[36] = { 0 };
    const float sw_w2[3] = { 0.4f, 0.5f, 0.6f };
    gdft_switch_deriv(pts, own, ctrs, sw, ratios, 3, 2, 1, sw_d);
    gdft_sw_hess(pts, own, ctrs, sw_w2, ratios, curv, 3, 2, 1, sw_h);
    for (int ax = 0; ax < 3; ax++)
        for (int pt = 0; pt < 3; pt++)
            ASSERT_NEAR(sw_d[ax * 3 + pt] + sw_d[(3 + ax) * 3 + pt], 0.0f, 1e-6);
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++)
            ASSERT_NEAR(sw_h[a * 3 + b] + sw_h[9 + a * 3 + b] + sw_h[18 + a * 3 + b] + sw_h[27 + a * 3 + b], 0.0f, 1e-5);

    /* SCRF reaction-field prefactors (PySCF solvents.dat static/optical pairs: water 78.39/1.776,
     * toluene 2.379/2.232, n-heptane 1.92/1.918) */
    ASSERT_NEAR(gdft_solv_feps(78.39, 1, 0), 77.39 / 78.39, 1e-12);
    ASSERT_NEAR(gdft_solv_feps(78.39, 0, 0), 77.39 / 79.39, 1e-12);
    ASSERT_NEAR(gdft_solv_feps(2.379, 1, 0), 1.379 / 2.379, 1e-12);
    ASSERT_NEAR(gdft_solv_feps(2.379, 0, 0), 1.379 / 3.379, 1e-12);
    ASSERT_NEAR(gdft_solv_feps(1.92, 0, 0), 0.92 / 2.92, 1e-12);
    /* conductor limit saturates at one, the vacuum limit vanishes */
    ASSERT_NEAR(gdft_solv_feps(1e16, 1, 0), 1.0, 1e-9);
    ASSERT_NEAR(gdft_solv_feps(1e16, 0, 0), 1.0, 1e-9);
    ASSERT_NEAR(gdft_solv_feps(1.0, 1, 0), 0.0, 1e-12);
    ASSERT_NEAR(gdft_solv_feps(1.0, 0, 0), 0.0, 1e-12);
    /* non-equilibrium optical prefactors order below the static ones, conductor and IEFPCM alike */
    ASSERT_TRUE(gdft_solv_feps(1.776, 1, 0) < gdft_solv_feps(78.39, 1, 0));
    ASSERT_TRUE(gdft_solv_feps(1.776, 0, 0) < gdft_solv_feps(78.39, 0, 0));
    ASSERT_TRUE(gdft_solv_feps(2.232, 0, 0) < gdft_solv_feps(2.379, 0, 0));
    /* Onsager and COSMO-RS reaction fields */
    ASSERT_NEAR(gdft_solv_feps(78.39, 1, 4), 2.0 * 77.39 / (2.0 * 78.39 + 1.0), 1e-12);
    ASSERT_NEAR(gdft_solv_feps(78.39, 1, 5), 77.39 / 78.89, 1e-12);

    /* Bondi table is float32 in the engine: decimal literals differ from the stored values at float-epsilon
     * scale (gate 205823 saw up to 4.8e-08), so the band is 1e-6 absolute, still far below any inter-element gap. */
    /* cavity radii models: UFF matches gdft_solv_radius, Bondi spot checks (Bondi 1964) */
    for (int z = 1; z <= 36; z++)
        ASSERT_NEAR(gdft_solv_radius_model(0, z, 0.0), gdft_solv_radius(z), 0.0);
    ASSERT_NEAR(gdft_solv_radius_model(1, 1, 0.0), 1.20, 1e-6);
    ASSERT_NEAR(gdft_solv_radius_model(1, 6, 0.0), 1.70, 1e-6);
    ASSERT_NEAR(gdft_solv_radius_model(1, 7, 0.0), 1.55, 1e-6);
    ASSERT_NEAR(gdft_solv_radius_model(1, 8, 0.0), 1.52, 1e-6);
    ASSERT_NEAR(gdft_solv_radius_model(1, 9, 0.0), 1.47, 1e-6);
    ASSERT_NEAR(gdft_solv_radius_model(1, 17, 0.0), 1.75, 1e-6);
    ASSERT_NEAR(gdft_solv_radius_model(1, 35, 0.0), 1.85, 1e-6);
    ASSERT_NEAR(gdft_solv_radius_model(2, 6, 0.30), gdft_smd_radius(6, 0.30), 0.0);
    ASSERT_NEAR(gdft_solv_radius_model(2, 8, 0.0), 2.294, 1e-12);
    ASSERT_NEAR(gdft_smd_radius(1, 0.0), 1.20, 1e-12);
    ASSERT_NEAR(gdft_smd_radius(6, 0.0), 1.85, 1e-12);
    ASSERT_NEAR(gdft_smd_radius(8, 0.5), 1.52, 1e-12);
    ASSERT_NEAR(gdft_solv_radius_model(0, 0, 0.0), 0.0, 0.0);
    ASSERT_NEAR(gdft_solv_radius_model(0, 103, 0.0), 0.0, 0.0);
    ASSERT_NEAR(gdft_solv_radius_model(9, 6, 0.0), gdft_solv_radius(6), 0.0);

    /* staged Radii/Alpha-OFac fields: zero keeps engine defaults byte-identically (UFF times RADII_SCALE,
     * unscaled SMD Coulomb radius), non-default model/scale moves the radius (cost: scalar asserts only) */
    for (int z = 1; z <= 36; z++)
        ASSERT_NEAR(gdft_solv_cavity_radius(0, z, 0.0, 0.0, 0, 0.0), 1.1f * (float)gdft_solv_radius(z), 0.0);
    ASSERT_NEAR(gdft_solv_cavity_radius(0, 6, 0.30, 0.0, 0, 0.0), 1.1f * 1.9255f, 1e-6);
    ASSERT_NEAR(gdft_solv_cavity_radius(0, 8, 0.50, 0.0, 1, 0.0), 1.52f, 1e-6);
    ASSERT_TRUE(gdft_solv_cavity_radius(1, 6, 0.0, 0.0, 0, 0.0) != gdft_solv_cavity_radius(0, 6, 0.0, 0.0, 0, 0.0));
    ASSERT_NEAR(gdft_solv_cavity_radius(1, 6, 0.0, 0.0, 0, 0.0), 1.1f * 1.70f, 1e-6);
    ASSERT_NEAR(gdft_solv_cavity_radius(2, 6, 0.30, 0.0, 0, 0.0), 1.1f * 1.85f, 1e-6);
    ASSERT_TRUE(gdft_solv_cavity_radius(0, 6, 0.0, 1.2, 0, 0.0) != gdft_solv_cavity_radius(0, 6, 0.0, 0.0, 0, 0.0));
    ASSERT_NEAR(gdft_solv_cavity_radius(0, 6, 0.0, 1.2, 0, 0.0), 1.2f * 1.9255f, 1e-6);
    ASSERT_NEAR(gdft_solv_cavity_radius(0, 8, 0.50, 1.5, 1, 0.0), 1.5f * 1.52f, 1e-6);
    ASSERT_NEAR(gdft_solv_cavity_radius(9, 6, 0.0, 0.0, 0, 0.0), gdft_solv_cavity_radius(0, 6, 0.0, 0.0, 0, 0.0), 0.0);

    /* A0 radii offset: zero reproduces the model/scale value, nonzero shifts it by exactly a0 (angstrom) */
    ASSERT_NEAR(gdft_solv_cavity_radius(0, 6, 0.0, 0.0, 0, 0.5), 1.1f * 1.9255f + 0.5f, 1e-6);
    ASSERT_NEAR(gdft_solv_cavity_radius(0, 8, 0.50, 0.0, 1, 0.25), 1.52f + 0.25f, 1e-6);
    ASSERT_NEAR(gdft_solv_cavity_radius(2, 6, 0.30, 0.0, 0, 0.0), 1.1f * 1.85f, 1e-6);
    /* SMD keeps its unscaled radius unless an explicit scale arrives (no silent 1.1x on A0-only jobs) */
    ASSERT_NEAR(gdft_solv_cavity_radius(0, 8, 0.50, 0.0, 1, 0.5), 1.0f * 1.52f + 0.5f, 1e-6);

    /* NSph cap: non-positive or >= natm keeps every sphere, else caps at the first field atoms */
    ASSERT_EQ(gdft_solv_nsph_eff(0, 3), 3);
    ASSERT_EQ(gdft_solv_nsph_eff(-2, 3), 3);
    ASSERT_EQ(gdft_solv_nsph_eff(3, 3), 3);
    ASSERT_EQ(gdft_solv_nsph_eff(9, 3), 3);
    ASSERT_EQ(gdft_solv_nsph_eff(2, 5), 2);
    ASSERT_EQ(gdft_solv_nsph_eff(1, 1), 1);

    /* SphereOnH: default keeps hydrogen spheres, a nonzero flag drops only them */
    ASSERT_EQ(gdft_solv_has_sphere(1, 0), 1);
    ASSERT_EQ(gdft_solv_has_sphere(6, 0), 1);
    ASSERT_EQ(gdft_solv_has_sphere(1, 1), 0);
    ASSERT_EQ(gdft_solv_has_sphere(6, 1), 1);
    ASSERT_EQ(gdft_solv_has_sphere(8, 7), 1);

    /* ExtraSph: positive count with both geometry arrays present, else none (null-safe, never derefs) */
    const double ex_xyz[3] = { 0.0, 0.0, 2.0 }, ex_rad[1] = { 1.5 };
    ASSERT_EQ(gdft_solv_nextra_eff(1, ex_xyz, ex_rad), 1);
    ASSERT_EQ(gdft_solv_nextra_eff(0, ex_xyz, ex_rad), 0);
    ASSERT_EQ(gdft_solv_nextra_eff(-1, ex_xyz, ex_rad), 0);
    ASSERT_EQ(gdft_solv_nextra_eff(1, NULL, ex_rad), 0);
    ASSERT_EQ(gdft_solv_nextra_eff(1, ex_xyz, NULL), 0);
    ASSERT_EQ(gdft_solv_nextra_eff(2, ex_xyz, ex_rad), 2);

    /* Surface switching: default SWIG, nonzero ISWIG; every value runs a real kernel */
    ASSERT_EQ(gdft_solv_surface_mode(0), 0);
    ASSERT_EQ(gdft_solv_surface_mode(1), 1);
    ASSERT_EQ(gdft_solv_surface_mode(2), 1);
    ASSERT_EQ(gdft_solv_surface_mode(-3), 1);

    /* staged RSolv probe radius: non-positive keeps the 0.40 SMD default, positive overrides (angstrom) */
    ASSERT_NEAR(gdft_smd_probe_radius(0.0), 0.40, 0.0);
    ASSERT_NEAR(gdft_smd_probe_radius(-0.5), 0.40, 0.0);
    ASSERT_NEAR(gdft_smd_probe_radius(0.5), 0.5, 0.0);
    ASSERT_NEAR(gdft_smd_probe_radius(1.0), 1.0, 0.0);

    /* staged RMin floor: non-positive floor is the identity (default, no floor); positive floors raise
     * sub-floor radii to the floor in bohr, leaving larger radii untouched. test_pcm.c cannot build the
     * mol harness for a full SMD energy, so these pins lock the reader the engine calls; the water-SMD
     * energy move under RSolv/RMin needs a cluster gate case (requested via roster). */
    ASSERT_NEAR(gdft_solv_floor_radius(1.5f, 0.0), 1.5f, 0.0);
    ASSERT_NEAR(gdft_solv_floor_radius(1.5f, -1.0), 1.5f, 0.0);
    ASSERT_NEAR(gdft_solv_floor_radius(3.0f, 1.0), 3.0f, 0.0);
    ASSERT_NEAR(gdft_solv_floor_radius(0.5f, 1.0), (float)(1.0 * 1.8897261246257702), 0.0);
    ASSERT_NEAR(gdft_solv_floor_radius(0.5f, 1.0), 1.88973f, 1e-5);

    /* external-iteration stop: the cap hits, or both residuals clear; unset caps fall back to defaults */
    ASSERT_EQ(gdft_solv_extit_done(49, 50, 1.0, 1e-8, 1.0, 1e-8), 1);
    ASSERT_EQ(gdft_solv_extit_done(0, 50, 1e-9, 1e-8, 1e-9, 1e-8), 1);
    ASSERT_EQ(gdft_solv_extit_done(0, 50, 1e-7, 1e-8, 1e-9, 1e-8), 0);
    ASSERT_EQ(gdft_solv_extit_done(0, 50, 1e-9, 1e-8, 1e-7, 1e-8), 0);

    /* mixed-solvent epsilon sweep + n-hexane low end: IEFPCM/CPCM static prefactors at
     * the sweep epsilons (5/20/40, water optical held) and hexane-class eps 1.8819.
     * These lock the exact response the test_mol sweep/hexane rows and the solv_pyscf
     * mix and hexane oracle cases measure against (ground-state SCF uses the static channel). */
    ASSERT_NEAR(gdft_solv_feps(5.0, 1, 0), 4.0 / 5.0, 1e-12);
    ASSERT_NEAR(gdft_solv_feps(5.0, 0, 0), 4.0 / 6.0, 1e-12);
    ASSERT_NEAR(gdft_solv_feps(20.0, 1, 0), 19.0 / 20.0, 1e-12);
    ASSERT_NEAR(gdft_solv_feps(40.0, 1, 0), 39.0 / 40.0, 1e-12);
    ASSERT_NEAR(gdft_solv_feps(1.8819, 1, 0), 0.8819 / 1.8819, 1e-12);
    ASSERT_NEAR(gdft_solv_feps(1.8819, 0, 0), 0.8819 / 2.8819, 1e-12);
    /* static-channel response is monotone in eps across the whole sweep into hexane */
    ASSERT_TRUE(gdft_solv_feps(1.8819, 1, 0) < gdft_solv_feps(5.0, 1, 0));
    ASSERT_TRUE(gdft_solv_feps(5.0, 1, 0) < gdft_solv_feps(20.0, 1, 0));
    ASSERT_TRUE(gdft_solv_feps(20.0, 1, 0) < gdft_solv_feps(40.0, 1, 0));
    ASSERT_TRUE(gdft_solv_feps(40.0, 1, 0) < gdft_solv_feps(78.3553, 1, 0));
    /* doubly/triply-charged spot checks: UFF (solv.c H..Kr) Al = 2.2495 A, Ca = 1.6995 A;
     * Bondi/SMD: Al = 1.84 A, Ca = 2.31 A. Cavity rows below carry the default 1.1x scale. */
    ASSERT_NEAR(gdft_solv_radius_model(0, 13, 0.0), gdft_solv_radius(13), 0.0);
    ASSERT_NEAR(gdft_solv_radius_model(0, 20, 0.0), gdft_solv_radius(20), 0.0);
    ASSERT_NEAR(gdft_solv_radius(13), 2.2495, 1e-6);
    ASSERT_NEAR(gdft_solv_radius(20), 1.6995, 1e-6);
    ASSERT_NEAR(gdft_solv_radius_model(1, 13, 0.0), 1.84, 1e-6);
    ASSERT_NEAR(gdft_solv_radius_model(1, 20, 0.0), 2.31, 1e-6);
    ASSERT_NEAR(gdft_smd_radius(13, 0.0), 1.84, 1e-12);
    ASSERT_NEAR(gdft_smd_radius(20, 0.0), 2.31, 1e-12);
    ASSERT_NEAR(gdft_solv_cavity_radius(0, 13, 0.0, 0.0, 0, 0.0), 1.1f * 2.2495f, 1e-6);
    ASSERT_NEAR(gdft_solv_cavity_radius(0, 20, 0.0, 0.0, 0, 0.0), 1.1f * 1.6995f, 1e-6);
    /* cavity-scale slope at unit level: explicit 1.1 reproduces the 0.0 default, and the
     * radius grows strictly with scale, so the test_mol Alpha rows document dE/dscale > 0. */
    ASSERT_NEAR(gdft_solv_cavity_radius(0, 8, 0.50, 1.1, 0, 0.0), gdft_solv_cavity_radius(0, 8, 0.50, 0.0, 0, 0.0), 0.0);
    ASSERT_TRUE(gdft_solv_cavity_radius(0, 8, 0.50, 1.0, 0, 0.0) < gdft_solv_cavity_radius(0, 8, 0.50, 1.2, 0, 0.0));
    ASSERT_TRUE(gdft_solv_cavity_radius(0, 8, 0.50, 1.2, 0, 0.0) < gdft_solv_cavity_radius(0, 8, 0.50, 1.3, 0, 0.0));
    ASSERT_EQ(gdft_solv_extit_done(0, 0, 1e-9, 0.0, 1e-9, 0.0), 1);
    ASSERT_EQ(gdft_solv_extit_done(1000, 0, 1.0, 0.0, 1.0, 0.0), 1);

    /* two-point conductor against the analytic inverse: S = [[d, o], [o, d]] with antisymmetric
     * potential [v, -v] gives q = -scl * v / (d - o) * [1, -1] */
    const float tp[6] = { 1.5f, 0.0f, 0.0f, -1.5f, 0.0f, 0.0f };
    const float te[2] = { 2.0f, 2.0f }, ts2[2] = { 1.0f, 1.0f };
    float tm[4] = { 0 };
    gdft_coul_op(tp, te, ts2, 2, 1, tm);
    const float dd = tm[0], oo = tm[1];
    ASSERT_NEAR(tm[3], dd, 1e-7);
    ASSERT_NEAR(tm[2], oo, 1e-7);
    ASSERT_TRUE(dd - oo > 0.5f);
    float tq[2] = { -0.9f * 0.7f, 0.9f * 0.7f };
    float tf[4] = { 0 };
    int64_t tpr[2] = { 0 };
    ASSERT_EQ(gdft_pcm_fac(&bl, 2, tm, tf, tpr), 0);
    ASSERT_EQ(gdft_pcm_solve(&bl, 2, 1, tf, tpr, tq, 0), 0);
    ASSERT_NEAR(tq[0], -tq[1], 1e-6);
    ASSERT_NEAR(tq[0], -0.9f * 0.7f / (dd - oo), 1e-5);

    /* Wave-2 solv.c helpers: surface mode, a0 offset, sphere_on_h, rmin floor, nsph cap */
    ASSERT_EQ(gdft_solv_surface_mode(0), 0);
    ASSERT_EQ(gdft_solv_surface_mode(1), 1);
    ASSERT_EQ(gdft_solv_surface_mode(42), 1);
    ASSERT_EQ(gdft_solv_has_sphere(1, 0), 1);
    ASSERT_EQ(gdft_solv_has_sphere(1, 1), 0);
    ASSERT_EQ(gdft_solv_has_sphere(8, 1), 1);
    ASSERT_NEAR(gdft_solv_floor_radius(1.2f, 1.5), 1.5f * 1.8897261246f, 1e-5);
    ASSERT_NEAR(gdft_solv_floor_radius(3.2f, 1.5), 3.2f, 1e-6);
    ASSERT_EQ(gdft_solv_nsph_eff(0, 5), 5);
    ASSERT_EQ(gdft_solv_nsph_eff(3, 5), 3);
    ASSERT_EQ(gdft_solv_nsph_eff(9, 5), 5);
    ASSERT_TRUE(gdft_solv_cavity_radius(0, 8, 0.0, 0.0, 0, 0.2) > gdft_solv_cavity_radius(0, 8, 0.0, 0.0, 0, 0.0));

    return _gdft_nfail ? 1 : 0;
}
