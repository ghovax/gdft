#pragma once
/* Unified public C interface for libgdft. */
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* analysis.c */
int gdft_skew_exp(const void * blas, int64_t n, const float * k_mat, float * out);
int gdft_dav_step(const void * blas, int64_t k, int64_t dim, const float * basis, const float * prods, const float * diag, float precond_flr, float tol, float * out_curv, float * out_lowest, float * out_cand, float * out_corr_norm, int * out_conv);
int gdft_cg_step(int64_t dim, const float * dir_in, const float * prod, const float * diag, float rho, float tgt_norm, float * sol, float * res, float * dir_out, float * out_rho_next);
int gdft_sub_diag(const void * blas, int64_t n, int64_t m, const float * blk, const float * fock, float * out_blk, float * out_evals);
void gdft_dip(int64_t natom, int64_t nao, const float * zeff, const float * xyz, const float * pos, const float * dens, float * out_dip);
void gdft_mull_q(int64_t natom, int64_t nao, const int64_t * ao_atm, const float * zeff, const float * dens, const float * ovlp, float * q_out);
int gdft_lowdin_q(const void * blas, int64_t natom, int64_t nao, const int64_t * ao_atm, const float * zeff, const float * dens, const float * ovlp, float * q_out);
void gdft_stock_q(const void * blas, int64_t natom, int64_t ngrid, int64_t nidx, int64_t nao, const int64_t * idx, const float * vals, const float * grid_points, const float * grid_wts, const float * dens, const float * xyz, const float * zeff, const float * decays, float wt_flr, float elec_tgt, float * q_out);
int gdft_chelpg(const void * blas, int64_t natom, int64_t npts, const float * inv_dist, const float * tgt_pot, float tot_chg, float * q_out);
int gdft_rigid_modes(const void * blas, int64_t natom, const float * masses, const float * xyz, float rank_tol, float * out_basis, int64_t * out_rank);
int gdft_harmonic(const void * blas, int64_t natom, const float * masses, const float * hess, const float * rigid, int64_t rigid_rank, const float * dip_derivs, float wnum_fac, float wnum_e_val, float ir_fac, float * out_wnums, float * out_modes, float * out_zpe, float * out_ir);
int gdft_rot_terms(const void * blas, int64_t natom, const float * masses, const float * xyz, double temperature, int64_t symmetry_num, double lin_tol, double * out_e, double * out_ent);
void gdft_vib_terms(int64_t nmodes, const float * wnums, double temperature, double quasi_rrho_cut, double wnum_e_val, double hz_per_eh, double * out_e, double * out_ent);
void gdft_ana_mo_ov_3comp(const void * blas, int64_t nao, int64_t nocc, int64_t nvirt, const float * occ, const float * virt, const float * op_ao, float * out_ov);
int gdft_tensor_inv(const void * blas, float * tensor, float * out_iso, float * out_aniso, int is_shielding);
void gdft_bpcg_step(int64_t dim, const float * precond, const float * mat_dir, float denom_flr, float * solution, float * residual, float * direction, float * gamma);
void gdft_nmr_dm(const void * blas, int64_t nao, int64_t nocc, int64_t nvirt, float fac, const float * occ, const float * virt, const float * ovlp_mag, const float * amp, float * out_dens_mag);
void gdft_nmr_contract(int64_t nao, float ppm, const float * dia_int, const float * tot_dens, const float * para_int, const float * dens_mag, float * out_tensor);

/* basis.c */
void * gdft_basis_plan_create(const void * record, int order, int comp0);
void gdft_basis_plan_destroy(void * plan);
int64_t gdft_basis_plan_scr(void * plan, const float * points, int64_t npoint);
const int64_t * gdft_basis_plan_shells(const void * plan);
const int64_t * gdft_basis_plan_fns(const void * plan);
int64_t gdft_basis_max_atom(const void * plan);
int gdft_basis_plan_eval(void * plan, const float * points, int64_t npoint, int64_t width, int nthreads, float * out);
int gdft_basis_plan_proj(void * plan, const float * points, int64_t npoint, int64_t width, const int64_t * splits, int nspin, const float * gradient, const float * hessian, const float * weights, const float * axis_targets, int second, int nthreads, float * out);

/* chem.c */
int gdft_chem_inertia_axes(int64_t natom, const float * xyz, const float * masses, const void * blas, float * ctr_out, float * evals_out, float * axes_out);
int gdft_chem_cand_axes(int64_t natom, const float * xyz, const void * blas, float degenerate_len, int64_t max_axes, float * axes_out, int64_t * naxes_out);
int gdft_chem_match_op(int64_t natom, const float * xyz, const int64_t * nums, const float * rot, float tol, int64_t * permutation_out, float * rmsd_out);
int gdft_chem_xform_xyz(int64_t natom, const float * xyz, const float * rot, const float * sh, float * out);
int gdft_chem_disp_map(int64_t natom, int64_t nops, const int64_t * permutations, const float * rots, int64_t * rep_out, int64_t * nrep_out, int64_t * slot_out, float * sign_out, int64_t * op_out);
int gdft_chem_pair_map(int64_t natom, int64_t nops, const int64_t * permutations, const float * rots, int64_t * label_out, float * sign_out, int64_t * rep_out, int64_t * nrep_out);
int gdft_chem_pair_reduce(int64_t cnt, int64_t nrep, const int64_t * label, const float * sign, const float * mat, float * unique_out);
int gdft_chem_pair_expand(int64_t cnt, const int64_t * label, const float * sign, const float * unique, float * mat_out);
int gdft_chem_model_hess(int64_t natom, const int64_t * nums, const float * xyz, float stretch_constant, float bend_constant, float tor_constant, const float * expn, const float * ref_dists, float term_tol, float bend_min_sine, float tor_min_sine, float * hess_out);
void gdft_erf(const float * vals, int64_t cnt, float * out);
int gdft_gcp_e_grad(int64_t natom, const int64_t * nums, const float * xyz, const float * slater, const float * incompleteness, const float * virt_cnts, float sigma, float alpha, float beta, float eta, float cut, float tol, double * e_out, float * grad);
int gdft_srb_e_grad(int64_t natom, const int64_t * nums, const float * xyz, const float * radii, float scale, float gamma, float cut, double * e_out, float * grad);
int gdft_3body(int64_t n, const float * x, const float * distances, const float * c6, const float * slope, const float * radii, float scale, float radius_scale, float alpha, int nthreads, float * e, float * grad, float * dcn);

/* excited.c */
int gdft_dav_orth(const void * blas, int64_t m, int64_t k, int64_t dim, int nthreads, float tol, const float * dirs, const float * basis, float * out, int64_t * out_cnt);
int gdft_dav_tda_ritz(const void * blas, int64_t size, int64_t dim, int64_t blk, int nthreads, const float * basis, const float * image, float * energies, float * coeff, float * vecs, float * res);
int gdft_dav_corr(int64_t blk, int64_t dim, int paired, int nthreads, float flr_val, const float * energies, const int8_t * pending, const float * gaps, const float * res0, const float * res1, float * out, int64_t * out_cnt);
int gdft_dav_rpa_ritz(const void * blas, int64_t size, int64_t dim, int64_t blk, int nthreads, const float * basis, const float * img_sum, const float * img_diff, float * e, float * plus_coeff, float * minus_coeff, float * plus, float * minus, float * res_plus, float * res_minus);
int gdft_mo_ex_f(const void * blas, int64_t naux, int64_t o, int64_t x, int64_t y, int64_t v, int64_t cnt, const float * left, const float * trial, int trial_trans, const float * right, const float * full, const float * virt_, int64_t n, int64_t chunk, int nthreads, float * res);
int gdft_exgrad_ch_blk_f(const void * blas, int64_t n, int64_t o, int64_t v, int nthreads, const float * occ, const float * virt, const float * exc, const float * deexc, float * p_oo, float * p_vv, float * unrel, float * sym_tr, float * asym_tr);
int gdft_exgrad_zvec_rhs_f(const void * blas, int64_t n, int64_t o, int64_t v, int nthreads, const float * fock, const float * occ, const float * virt, const float * p_oo, const float * p_vv, const float * exc, const float * deexc, const float * pot_unrel, const float * third_deriv, const float * pot_sym, const float * pot_asym, float * half_occ, float * half_virt, float * rhs);
int gdft_exgrad_zvec_dm_f(const void * blas, int64_t n, int64_t o, int64_t v, int nthreads, const float * occ, const float * virt, const float * rot, const float * unrel, float * resp_ao, float * diff);
int gdft_exgrad_w_f(const void * blas, int64_t n, int64_t o, int64_t v, int nthreads, const float * fock, const float * occ, const float * virt, const float * rot, const float * half_occ, const float * half_virt, const float * pot_resp, float * ew);
int gdft_exgrad_1e_f(int64_t n, int64_t natoms, int nthreads, const float * core_deriv, const float * ovlp_deriv, const float * tot_diff, const float * ew, const int64_t * ao_atm, float * grad);
int gdft_exgrad_df_j_wt_f(const void * blas, int64_t nfit, int64_t naux, int64_t n, int nthreads, const float * facs, const float * inv_root, const float * dens, const float * diff, const float * sym_trans, float * three_center, float * metric);
int gdft_exgrad_df_k_f(const void * blas, int64_t nfit, int64_t naux, int64_t n, int64_t o, int64_t v, int nthreads, float xfrac, const float * facs, const float * inv_root, const float * occ, const float * virt, const float * diff, const float * exc, const float * deexc, int has_deexc, float * three_center, float * metric);
int gdft_exgrad_sf_conv_f(const void * blas, int64_t n, int64_t o_a, int64_t v_b, int64_t cnt, int nthreads, float xfrac, const float * eri, const float * alpha_occ, const float * beta_virt, const float * alpha_e, const float * beta_e, float * out_e, float * out_amps);
int gdft_exgrad_sf_df_f(const void * blas, int64_t naux, int64_t n, int64_t o_a, int64_t v_b, int64_t cnt, int nthreads, float xfrac, const float * facs, const float * alpha_occ, const float * beta_virt, const float * alpha_e, const float * beta_e, float * out_e, float * out_amps);
int gdft_exgrad_nac_dm_f(const void * blas, int64_t n, int64_t o, int64_t v, int nthreads, const float * occ, const float * virt, const float * amp1, const float * amp2, float * sym_trans);
int gdft_exgrad_nac_atm_f(int64_t n, int64_t atom, float e_gap, const int64_t * ao_atm, const float * sym_trans, const float * core_deriv_bra, const float * nuc_deriv, float * out_atom_3);
int gdft_mo_build_facs_f(const void * blas, int64_t naux, int64_t n, int64_t o, int64_t v, int nthreads, const float * storage, const float * occ, const float * virt, float * b_oo, float * b_ov, float * b_vv);
int gdft_mo_coul_f(const void * blas, int64_t naux, int64_t cnt, int nchannel, float wt, int nthreads, const int64_t * m_in, const float *const * b_in, const float *const * trials, const int64_t * m_a, const float *const * b_a, float *const * out_a, const int64_t * m_b, const float *const * b_b, float *const * out_b);
int gdft_mo_combine_f(int64_t cnt, int64_t dim, int nthreads, const float * gaps, const float * blk, float cw, const float * coul, float dw, const float * dir, float tw, const float * tr, float xw, const float * xc, float * out);

/* geom.c */
int gdft_proj_occ(const void * blas, int64_t naux, int64_t n, int64_t o, const float * facs, const float * c, int nthreads, float * out);
int gdft_expand_occ(const void * blas, int64_t naux, int64_t n, int64_t o, const float * d, const float * c, float scl, int nthreads, float * wts);
int gdft_proj_deriv_f(const void * blas, int64_t npert, int64_t n, int64_t o, int64_t v, int nthreads, const float * occ, const float * virt, const float * ovlp, const float * fock, float * ovlp_oo, float * ovlp_ov, float * fock_oo, float * fock_ov);
int gdft_krylov_orth(const void * blas, int64_t m, int64_t k, int64_t dim, float dir_flr, float rank_flr, float * cands, const float * basis, float * out, int64_t * out_cnt);
int gdft_krylov_res(const void * blas, int64_t cnt, int64_t size, int64_t dim, int nthreads, const float * proj, const float * coeff, const float * prod, const float * wt, float * res, float * norms);
int64_t gdft_geom_detect_bonds(int64_t n_atoms, const float * xyz, const float * rad, float bond_scl, int32_t * bond_left, int32_t * bond_right);
void gdft_geom_eval_q(int64_t n_atoms, const float * xyz, int64_t n_int, const int32_t * specs, float * vals);
void gdft_geom_q_diff(int64_t n_int, const int32_t * specs, const float * tgt, const float * cur, float * delta);
void gdft_geom_wilson_mat(int64_t n_atoms, const float * xyz, int64_t n_int, const int32_t * specs, float * B);
int gdft_geom_pinv(int64_t m, int64_t n, const float * A, float rcond, float * A_pinv);
int gdft_geom_back_xform(const void * blas, int64_t n_atoms, float * xyz, int64_t n_int, const int32_t * specs, const float * delta_int, int max_iter, float tol, float rcond);
int gdft_geom_constr_proj(const void * blas, int64_t n_atoms, const float * xyz, int64_t n_int, const int32_t * specs, const float * tgts, float rcond, float * projector, float * res);
int gdft_geom_proj_bfgs(const void * blas, int64_t n_dof, float * inv_hess, const float * projector, const float * pos, const float * proj_grad, const float * prev_pos, const float * prev_grad, int has_prev, float max_step_norm, float * dir);
int gdft_geom_prfo_step(const void * blas, int64_t n, const float * grad, const float * hess, float trust_rad, float * step);
void gdft_geom_bofill_update(int64_t n, const float * hess, const float * step, const float * grad_change, float * updated);
int gdft_geom_irc_step(const void * blas, int64_t n, const float * grad, const float * hess, const float * displacement, float rad, float * step);
int gdft_geom_int_basis(const void * blas, int64_t n_dof, int64_t n_rigid, const float * rigid, float * basis);
int gdft_geom_proj_hess(const void * blas, int64_t n_dof, int64_t n_int, const float * basis, const float * hess, float * int_hess);
int gdft_geom_min_mode(const void * blas, int64_t n_dof, int64_t n_int, const float * basis, const float * sqrt_masses, const float * hess, float * lowest_eval, float * lowest_mode);
void gdft_geom_neb_frc(int64_t n_images, int64_t n_dof, const float * xyz, const float * e, const float * gradients, float spring_constant, int64_t climb_idx, float * frc, float * max_frc);
void gdft_geom_reparam(int64_t n_images, int64_t n_dof, float * xyz);
void gdft_geom_neb_step(int64_t n_images, int64_t n_dof, float * xyz, const float * frc, float step_size, float max_disp);
void gdft_geom_gsm_perp(int64_t n_dof, const float * new_node, const float * dir, const float * grad, float step_size, float max_disp, float * out_node);

/* integrals/becke.c */
void gdft_becke(const float * points, const int64_t * owners, int64_t npoint, const float * atoms, int64_t natom, const float * inv_dist, const float * adjustment, int64_t niter, float * out, int64_t nthreads);

/* integrals/contract.c */
void gdft_mv_d(const double * matrix, const double * vector, int64_t rows, int64_t columns, double * output, int64_t nthreads);
void gdft_mv_f(const float * matrix, const double * vector, int64_t rows, int64_t columns, double * output, int64_t nthreads);
void gdft_trans_mv_d(const double * matrix, const double * vector, int64_t rows, int64_t columns, int64_t block, double * output, int64_t nthreads);
void gdft_trans_mv_f(const float * matrix, const double * vector, int64_t rows, int64_t columns, int64_t block, double * output, int64_t nthreads);
void gdft_unpack_d(const double * packed, int64_t count, int64_t size, double * output, int64_t nthreads);
void gdft_unpack_f(const double * packed, int64_t count, int64_t size, float * output, int64_t nthreads);
void gdft_unpack_ff(const float * packed, int64_t count, int64_t size, float * output, int64_t nthreads);
void gdft_ex_tensor(const double * eri, const double * density, int64_t n, double * output, int64_t nthreads);
void gdft_conv_coul(const void * blas, const double * eri, const double * dm, int64_t cnt, int64_t n, double * out, int64_t nthreads);
void gdft_conv_k(const double * eri, const double * dm, int64_t cnt, int64_t n, double * out, int64_t nthreads);
void gdft_conv_trans_k(const void * blas, const double * eri, const double * left, const double * right, int64_t cnt, int64_t n, int64_t k, double * out, int64_t nthreads);
void gdft_df_coul(const void * blas, const float * storage, int64_t naux, int64_t n, int64_t pack, const float * rm12, int64_t roots, int64_t nfit, const double * dm, int64_t cnt, double * coeffs_out, double * coul, int64_t nthreads);
void gdft_df_facs(const void * blas, const float * storage, const float * rm12, int64_t naux, int64_t nfit, int64_t n, float * facs, int64_t nthreads);
int gdft_mo_ex_fused(const void * blas, int64_t naux, int64_t o, int64_t v, int64_t n, int64_t count, const float * occupied_occupied, const float * occupied_virtual, const float * trial, const float * virtual_virtual, const float * full, const float * virtual_, int64_t chunk, int nthreads, double * direct, double * transposed);
void gdft_trans_mul(const void * blas, const float * r, const float * x, int64_t naux, int64_t nfit, int64_t m, float * out, int64_t nthreads);
int64_t gdft_metric_inv_fac(const void * blas, const double * metric, int64_t n, double tol, float * fac, int64_t nthreads);
void gdft_trans_ld_d(const double * vals, int64_t a, int64_t b, int64_t c, double * out, int64_t nthreads);
void gdft_trans_ld_f(const float * vals, int64_t a, int64_t b, int64_t c, float * out, int64_t nthreads);
void gdft_df_trans_k(const void * blas, const float * facs, int64_t nfit, int64_t n, const double * left, int64_t k, const double * right, int64_t cnt, int64_t blk, double * out, int64_t nthreads);

/* integrals/df_hess.c */
int gdft_df_coul_blk(const void * blas, int64_t n, int64_t nb, int64_t naux, int64_t natom, int64_t b0, int nthreads, const float * first, const float * second_unused, const float * dens, const float * coeff, const int64_t * owners, float * proj, float * df_orb, float * df_aux, float * aux_coul);
int gdft_df_ch_acc(const void * blas, int64_t n, int64_t o, int64_t nb, int64_t naux, int64_t natom, int64_t b0, int nthreads, const float * first, const float * second_unused, const float * occ, const float * df_blk, const int64_t * owners, const int64_t * function_atoms, float * half, float * aux_pairs, float * orb_part, float * atom_part);
int gdft_df_ch_deriv(const void * blas, int64_t naux, int64_t n, int64_t o, int64_t natom, int nthreads, const float * metric, const float * df, const float * atom_part, const float * orb_part, const int64_t * function_atoms, const int64_t * aux_atm, float * out);
int gdft_df_metric_hess(int64_t naux, int64_t natom, int nthreads, const int64_t * aux_atm, const float * same, const float * mixed, const float * weights, double * hess);
int gdft_df_j_deriv(const void * blas, int64_t naux, int64_t nfit, int64_t n, int64_t natom, int nthreads, const float * rm12, const float * facs, const float * metric_deriv, const float * coeff, const float * df_orb, const float * df_aux, const float * projected, const float * aux_coul, const int64_t * function_atoms, const int64_t * aux_atm, float * coul_out, double * gram_out);
int gdft_df_metric_resp(const void * blas, int64_t naux, int64_t k, int64_t natom, int nthreads, const float * metric, const float * vecs, const int64_t * atoms, float * out);
int gdft_df_ex_gram(const void * blas, int64_t naux, int64_t nfit, int64_t n, int64_t o, int64_t natom, int64_t block, int nthreads, const float * root, const float * metric, const float * half, const float * pairs, const float * coeff, const float * occ, const int64_t * aux_atm, const int64_t * function_atoms, float * gram);
int gdft_df_hess2(int64_t size, int64_t block, int64_t atom_count, int64_t range_count, int nthreads, const int64_t * function_atoms, const int64_t * range_atoms, const int64_t * range_starts, const int64_t * range_stops, const float * weights, const float * same, const float * pair, const float * mixed, const float * auxiliary, double * hess);

/* integrals/ecp.c */
void gdft_ecp_harm(int64_t angular_momentum, const double * dirs, int64_t count, const double * ang_wt, double * output, int64_t nthreads);
void gdft_ecp_points(const double * center, const double * radii, const double * dirs, int64_t nsh, int64_t nang, double * output, int64_t nthreads);
int64_t gdft_ecp_act_shells(const double * radii, const double * rad_wt, int64_t npts, const double * local, const double * proj, int64_t nch, double screening, double * shell_radii, double * shell_weights, double * loc_str, int8_t * active, double * str, int64_t nthreads);
void gdft_ecp_radial(const int64_t * angular, const int64_t * powers, const double * expn, const double * coeff, int64_t term_count, const double * radii, int64_t npts, int64_t local_angular, const int64_t * channels, int64_t nch, double * local, double * proj, int64_t nthreads);
void gdft_ecp_scatter(const double * values, const int64_t * indices, int64_t order_count, int64_t selected, int64_t n, int64_t points, double * output, int64_t nthreads);
void gdft_ecp_ctr_mat(const void * blas, const double * values, const double * ang_wt, const double * loc_str, const int8_t * active, const double * rad_wt, const double * str, const double * ylm, const int64_t * harm_off, int64_t harm_ld, int64_t nsh, int64_t nang, int64_t nch, int64_t n, double * matrix, int64_t nthreads);
void gdft_ecp_sym(double * matrix, int64_t n, int64_t nthreads);
void gdft_ecp_ctr_grad(const void * blas, const double * values, const double * ang_wt, const double * loc_str, const int8_t * active, const double * rad_wt, const double * str, const double * ylm, const int64_t * harm_off, int64_t harm_ld, const double * density, int64_t nsh, int64_t nang, int64_t nch, int64_t n, double * rows, int64_t nthreads);
void gdft_ecp_ctr_hess(const void * blas, const double * values, const double * ang_wt, const double * loc_str, const int8_t * active, const double * rad_wt, const double * str, const double * ylm, const int64_t * harm_off, int64_t harm_ld, const double * density, int64_t nsh, int64_t nang, int64_t nch, int64_t n, double * first_bra, double * bra_ket, double * bra_bra, int64_t nthreads);
void gdft_ecp_atom_grad(const double * rows, const int64_t * ao_atm, int64_t n, int64_t natom, int64_t center_atom, double * grad, int64_t nthreads);
void gdft_ecp_hess_assets(const void * blas, const double * first_bra, const double * bra_ket, const double * bra_bra, const double * density, const int64_t * ao_atm, int64_t n, int64_t natom, int64_t center_atom, double * hessian, double * derivatives, int64_t nthreads);

/* integrals/fmm.c */
void gdft_axis_tbls(const double * first_center, const double * second_center, const double * expnd, double first_exponent, double second_exponent, int64_t first_power, int64_t second_power, int64_t order, double * tables);
void gdft_inter_lvls(const double (*separation)[8], const int64_t * comp, const int64_t * lo, const int64_t * ld, int64_t count, int64_t maximum, double * levels);
void gdft_min_exp(const double * expn, const int64_t * prim0, const int64_t * nprim, int64_t nshells, double * out, int64_t nthreads);
void gdft_pair_ctrs(const double * centers, const int64_t * first, const int64_t * second, int64_t npairs, const double * min_val, double * out, int64_t nthreads);
void gdft_pair_chgs(const double * moms, const int64_t * first, const int64_t * second, int64_t npairs, const int64_t * offs, const double * dens, int64_t n, int64_t max, int64_t cnt, double * output, int64_t nthreads);
void gdft_pair_field(const double * moms, const int64_t * first, const int64_t * second, int64_t npairs, const int64_t * offs, const double * vpot, double * half, int64_t n, int64_t max, int64_t cnt, int64_t nthreads);
void gdft_near_proj(const double * blks, const int64_t * blk0, const int64_t * first, const int64_t * second, const int64_t * aux, const int64_t * order, const int64_t * bnds, int64_t ngroups, const int64_t * offs, int64_t origin, const double * dens, int64_t n, double * out, int64_t nthreads);
void gdft_near_field(const double * blks, const int64_t * blk0, const int64_t * first, const int64_t * second, const int64_t * aux, const int64_t * bnds, int64_t ngroups, const int64_t * offs, int64_t origin, const double * coeff, double * half, int64_t n, int64_t nthreads);
void gdft_inter_lists(const double * src_ctrs, const double * src_rad, const int64_t * src_children, const int64_t * src_starts, const int64_t * src_stops, const int64_t * src_ord, const double * tgt_ctrs, const double * tgt_rad, const int64_t * tgt_children, const int64_t * tgt_starts, const int64_t * tgt_stops, const int64_t * tgt_ord, double opening_ang, int64_t * far_srcs, int64_t * far_tgts, int64_t * near_srcs, int64_t * near_tgts, int64_t * cnts);
void gdft_inter_tensor(const double * seps, int64_t items, int64_t max, const int64_t * comp, const int64_t * lo, const int64_t * ld, int64_t cnt, double * out, int64_t nthreads);
void gdft_pair_moms(const double * centers, const int64_t * momenta, const int64_t * prim0, const int64_t * nprim, const int64_t * nctr, const int64_t * c0, const double * expn, const double * coeff, const double * xform, const int64_t * powers, int64_t max_cart, int64_t max_sph, const int64_t * first, const int64_t * second, int64_t npairs, const double * expnd, const int64_t * comp, int64_t cnt, int64_t order, int64_t max, const double * inv_fact, double * output, int64_t nthreads);
void gdft_pair_mom_grad(const double * centers, const int64_t * ao_off, const int64_t * momenta, const int64_t * prim0, const int64_t * nprim, const int64_t * nctr, const int64_t * c0, const double * expn, const double * coeff, const double * xform, const int64_t * powers, int64_t max_cart, int64_t max_sph, const int64_t * first, const int64_t * second, int64_t npairs, const double * expnd, const int64_t * comp, int64_t cnt, int64_t order, const double * dens, int64_t n, const double * vpot, const double * inv_fact, double * out, int64_t nthreads);
void gdft_pair_scr(const double * centers, const double * min_val, const int64_t * momenta, const int64_t * first, const int64_t * second, int64_t npairs, double pair_tol, double logarithm, int8_t * keep, double * extents, int64_t nthreads);
void gdft_atom_extents(const double * min_val, const int64_t * momenta, const int64_t * sh_atm, int64_t nshells, double logarithm, int64_t natoms, double * extents, int64_t nthreads);
int gdft_metric_inv_chol(const void * blas, const double * metric, int64_t n, double * inv_fac);
void gdft_atom_srcs(const double * coeff, const double * moms, const int64_t * atoms, int64_t cnt, int64_t comp, int64_t natoms, double * out, int64_t nthreads);
void gdft_gather_proj(const double * moms, const double * vpot, const int64_t * atoms, int64_t cnt, int64_t comp, double * out, int64_t nthreads);
void gdft_sym_stack(const double * half, int64_t cnt, int64_t n, double * out, int64_t nthreads);
void gdft_group_rows(const double * rows, const int64_t * owners, int64_t cnt, int64_t wid, int64_t groups, double * out, int64_t nthreads);
void gdft_shell_moms(const int64_t * ao_off, const int64_t * momenta, const int64_t * prim0, const int64_t * nprim, const int64_t * nctr, const int64_t * c0, const double * expn, const double * coeff, const double * xform, const int64_t * powers, int64_t max_cart, int64_t max_sph, int64_t nshell, const int64_t * comp, int64_t cnt, int64_t order, const double * inv_fact, double * output, int64_t nthreads);
void gdft_sh_mom_grad(const int64_t * ao_off, const int64_t * momenta, const int64_t * prim0, const int64_t * nprim, const int64_t * nctr, const int64_t * c0, const double * expn, const double * coeff, const double * xform, const int64_t * powers, int64_t max_cart, int64_t max_sph, int64_t nshell, const int64_t * comp, int64_t cnt, int64_t order, const double * fitting, const double * vpot, const double * inv_fact, double * out, int64_t nthreads);
void gdft_sh_moms(const double * moms, const double * sh, const int64_t * owners, int64_t items, const int64_t * comp, const int64_t * diff, int64_t cnt, double * output, int64_t nthreads);
void gdft_sh_locs(const double * locs, const double * sh, int64_t items, const int64_t * comp, const int64_t * diff, int64_t cnt, double * output, int64_t nthreads);
void gdft_sh_locs_into(const double * locs, const double * sh, const int64_t * owners, int64_t items, const int64_t * comp, const int64_t * diff, int64_t cnt, int64_t acc, double * output, int64_t nthreads);
void gdft_ctr_sh(const double * centers, const int64_t * first, const int64_t * second, int64_t cnt, double * out, int64_t nthreads);
void gdft_ctr_sh_from(const double * centers, const int64_t * first, const double * second, int64_t cnt, double * out, int64_t nthreads);
void gdft_trans_far(const int64_t * bnds, int64_t ntargets, const int64_t * srcs, const double * node_moms, const double * src_ctrs, const double * tgt_ctrs, const int64_t * tensor_comps, const int64_t * lo, const int64_t * ld, int64_t tensor_cnt, int64_t max, const int64_t * sum_idx, const double * parity, int64_t cnt, double * node_locs, int64_t nthreads);

/* integrals/shells.c */
void gdft_shell_maxima(const double * dm, const int64_t * offsets, int64_t count, int64_t nshell, int64_t n, double * output, int64_t nthreads);
void gdft_q_deriv1(int64_t fn, int64_t opt, double * elec, double * operators, const int64_t * offs, const int64_t * sh_atm, const int64_t * point_owners, const int64_t * sh0, const int64_t * sh1, int64_t npairs, const int64_t * blks, int64_t nblocks, double * grp, int64_t len, const double * dens, const double * chgs, int64_t n, int64_t tot_points, int64_t atoms, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
void gdft_chg_hess(int64_t same_fn, int64_t cross_fn, double * hess, const int64_t * offs, const int64_t * sh_atm, const int64_t * point_owners, const int64_t * sh0, const int64_t * sh1, int64_t npairs, const int64_t * blks, int64_t nblocks, double * grp, int64_t len, const double * dens, const double * chgs, int64_t n, int64_t atoms, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
void gdft_chg_vpot(int64_t fn, int64_t opt, float * out, int64_t first_col, int64_t cols, const int64_t * row_off, const int64_t * offs, const int64_t * sh0, const int64_t * sh1, int64_t npairs, const int64_t * blks, int64_t nblocks, double * grp, int64_t len, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
void gdft_chg_grad(int64_t fn, int64_t opt, double * fn_rows, double * point_rows, const int64_t * offs, const int64_t * sh0, const int64_t * sh1, int64_t npairs, const int64_t * blks, int64_t nblocks, double * grp, int64_t len, const double * dens, const double * chgs, int64_t n, int64_t tot_points, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
void gdft_direct_jk(int64_t fn, int64_t opt, int64_t wsize, const double * dj, int64_t nj, const double * dk, const double * dkt, int64_t nk, int64_t general, int64_t n, const int64_t * offs, const double * schwarz, int64_t nshell, double tol, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, double * half, int64_t nthreads);
void gdft_sym_halves(const double * half, int64_t cnt, int64_t n, double * out, int64_t nthreads);
void gdft_sum_mats(const double * mats, int64_t cnt, int64_t n, double * tot);
void gdft_trans_dens(const double * left, const double * right, int64_t cnt, int64_t n, int64_t k, double * transitions, double * trans, int64_t nthreads);
void gdft_trans_comb(const double * half, int64_t cnt, int64_t n, double * out, int64_t nthreads);
void gdft_eri_fock_deriv(int64_t fn, int64_t opt, int64_t wsize, double * coul_out, double * ex_out, const int64_t * offs, const double * dens, const double * ex_dens, int64_t spins, const double * schwarz, int64_t nshell, double tol, int64_t n, int64_t atoms, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
void gdft_grid_vpot(int64_t fn, int64_t opt, double * out, const int64_t * offs, const int64_t * sh0, const int64_t * sh1, int64_t npairs, int64_t n, int64_t points, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
void gdft_grid_ctr(int64_t fn, int64_t opt, double * out, const int64_t * offs, const int64_t * sh0, const int64_t * sh1, int64_t npairs, const double * vecs, int64_t items, int64_t n, int64_t points, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
void gdft_grid_grad(int64_t fn, int64_t opt, double * out, const int64_t * offs, const int64_t * ao_sh, const double * left, const double * right, const double * wts, const int8_t * mask, int64_t points, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
void gdft_int_mat(int64_t fn, int64_t opt, int64_t wsize, double * out, const int64_t * offs, const int64_t * bra_shells, const int64_t * ket_shells, int64_t hermitian, int64_t comp, int64_t rows, int64_t cols, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
void gdft_metric_grad_coeff(const double * deriv, const double * coeff, int64_t naux, double * out, int64_t nthreads);
void gdft_metric_grad(const double * deriv, const double * wts, int64_t naux, double * out, int64_t nthreads);
void gdft_nuc_grad(int64_t fn, int64_t opt, int64_t wsize, float * out, const int64_t * offs, const float * dens, const int64_t * ao_sh, int64_t n, int64_t nparameters, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
void gdft_rep_grad(int64_t fn, int64_t opt, int64_t wsize, double * out, const int64_t * offs, const double * coulomb_first, const double * coulomb_second, const double * coulomb_weights, int64_t ncoulomb, const double * exchange_first, const double * exchange_second, const double * exchange_weights, int64_t nexchange, const double * schwarz, int64_t nshell, double tol, int64_t n, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
void gdft_rep_hess(int64_t fn, int64_t opt, int64_t wsize, double * out, const int64_t * offs, const int64_t * sh_atm, int64_t second_pos, int64_t ket_sym, const double * coulomb_first, const double * coulomb_second, const double * coulomb_weights, int64_t ncoulomb, const double * exchange_first, const double * exchange_second, const double * exchange_weights, int64_t nexchange, const double * schwarz, int64_t nshell, double tol, int64_t n, int64_t atoms, double family_wt, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
void gdft_schwarz(int64_t fn, int64_t opt, int64_t wsize, double * out, const int64_t * offs, const int64_t * sh0, const int64_t * sh1, int64_t npairs, int64_t nshell, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
void gdft_eri(int64_t fn, int64_t opt, int64_t wsize, double * out, const int64_t * offs, const int64_t * sh0, const int64_t * sh1, int64_t npairs, const double * schwarz, int64_t nshell, double tol, int64_t n, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
void gdft_shell_pairs(int64_t start, int64_t stop, int64_t * first, int64_t * second);
int64_t gdft_blk_starts(const int64_t * offs, const int64_t * first, const int64_t * second, const int64_t * third, int64_t cnt, int64_t * starts);
void gdft_chg_params(const double * base, int64_t len, const double * points, int64_t npoints, const double * expn, int64_t groups, int64_t cnt_slot, int64_t pointer_slot, int64_t expo_slot, double * out);
int64_t gdft_scr_pairs(const int64_t * offs, int64_t shells, double tol, int64_t * first, int64_t * second, int64_t * row_off, int * atm, int64_t natm, int * bas, int64_t nbas, double * env);
void gdft_row_fns(const int64_t * offs, const int64_t * first, const int64_t * second, int64_t npairs, int64_t * ao0, int64_t * ao1, float * off_diag);
int64_t gdft_act_pairs(const float * dens, const int64_t * offs, int64_t n, const int64_t * first, const int64_t * second, int64_t npairs, double tol, int64_t * kept_first, int64_t * kept_second, int64_t * row_off, int64_t nthreads);
void gdft_pack_rows(const float * mats, int64_t cnt, int64_t n, const int64_t * ao0, const int64_t * ao1, const float * off_diag, int64_t rows, float * pack, int64_t nthreads);
void gdft_surf_vpot(const void * blas, const float * pack, int64_t cnt, const float * ints, int64_t rows, int64_t points, int64_t start, int64_t tot, float * out);
void gdft_surf_rows(const void * blas, const float * wts, int64_t cnt, int64_t tot, int64_t start, const float * ints, int64_t rows, int64_t points, int64_t acc, float * pack);
void gdft_scatter_rows(const float * pack, int64_t cnt, int64_t rows, const int64_t * ao0, const int64_t * ao1, int64_t n, float * out, int64_t nthreads);
void gdft_3c_blks(int64_t fn, int64_t opt, int64_t wsize, double * out, const int64_t * blk0, const int64_t * bnds, int64_t ngroups, const int64_t * sh0, const int64_t * sh1, const int64_t * aux_sh, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
void gdft_3c_blk_grad(int64_t fn, int64_t opt, int64_t wsize, double * out, const int64_t * bnds, int64_t ngroups, const int64_t * sh0, const int64_t * sh1, const int64_t * aux_sh, const int64_t * offs, int64_t aux_origin, const double * coeff, const double * dens, int64_t n, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
void gdft_3c_wts(int64_t fn, int64_t opt, int64_t wsize, double * out, const int64_t * offs, const int64_t * sh0, const int64_t * sh1, int64_t npairs, const int64_t * aux_sh, const double * wts, int64_t n, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
void gdft_3c_full(int64_t fn, int64_t opt, int64_t wsize, float * out, const int64_t * offs, const int64_t * sh0, const int64_t * sh1, const int64_t * aux_sh, int64_t npairs, int64_t comp, int64_t n, int64_t naux, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
void gdft_3c_deriv(int64_t fn, int64_t opt, int64_t wsize, float * out, const int64_t * offs, const int64_t * ao_sh, const int64_t * aux_sh, int64_t comp, int64_t n, int64_t naux, int64_t pair_symmetry, const float * schwarz, const float * aux_bounds, double tol, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
void gdft_3c_mirror(float * out, int64_t comp, int64_t n, int64_t naux, int64_t trans_axes, int64_t nthreads);
void gdft_3c_pack(int64_t fn, int64_t opt, int64_t wsize, float * out, const int64_t * offs, const int64_t * sh0, const int64_t * sh1, int64_t npairs, const int64_t * aux_sh, int64_t stride, const float * pair_bounds, const float * aux_bounds, double tol, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
void gdft_3c_grad(int64_t fn, int64_t opt, int64_t wsize, const int64_t * offs, const int64_t * ao_sh, const int64_t * aux_sh, const float * wts, const float * coeff, const float * dens, int64_t nao, const float * schwarz, double tol, float * orb_rows, float * aux_rows, int * atm, int64_t natm, int * bas, int64_t nbas, double * env, int64_t nthreads);
int64_t gdft_query_work(int64_t fn, int64_t ctrs, int * atm, int64_t natm, int * bas, int64_t nbas, double * env);

/* integrals/x2c.c */
void gdft_x2c_ham(const void * blas, const double * ovlp, const double * kin, const double * nuc, const double * rel_vpot, int64_t n, double light_speed, double tol, double * out, int64_t nthreads);

/* nddo.c */
float gdft_disp(const void * atoms, const void * constants, const float * coordinates, float * gradient);
float gdft_hbonds(const void * sites, const void * constants, const float * coordinates, float * gradient);
void gdft_pair_ints(const void * atoms, const void * settings, const float * coordinates, int nthreads, float * core_matrix, float * repulsion, float * monopoles);
void gdft_coul_ex(const void * atoms, const float * total, const float * spin, const float * repulsion, int64_t sets, int nthreads, float * output);
float gdft_core_rep(const void * atoms, const void * constants, const float * coordinates, const float * monopoles);
void gdft_pair_grad(const void * atoms, const void * settings, const void * constants, const float * coordinates, const float * total, const float * spin, int64_t spins, float spin_weight, int nthreads, float * gradient);
void gdft_pm7_run(const void * model, const float * coordinates, const float * restart, int nthreads, float * summary, float * densities, float * coefficients, float * orbital_energies, float * fock, float * dip, float * grad, int64_t * converged, int64_t * iterations);
void gdft_pm7_hess(const void * model, const float * coordinates, const float * densities, int nthreads, float * hessian);
float gdft_pm7_lowest_rot(const void * model, const float * coordinates, const float * coefficients, const float * orbital_energies, float angle, int nthreads, float * rotated);
void gdft_pm7_fock(const void * model, const float * matrix, const float * repulsion, const float * densities, int nthreads, float * fock);
void gdft_pm7_grad(const void * model, const float * coordinates, const float * densities, int nthreads, float * grad);
void gdft_pm7_add_1c(const void * model, float * matrix);
void gdft_loc_frame(const float * displacement, float distance, int64_t width, const float * forms, float * out);

/* pcm.c */
void gdft_coul_frc(const float * points, const float * expn, const float * first, const float * second, int64_t n, int nthreads, float * out);
void gdft_dl_frc(const float * points, const float * normals, const float * expn, const float * first, const float * second, int64_t n, int nthreads, float * out);
void gdft_coul_hess(const float * points, const float * expn, const int64_t * owners, const float * first, const float * second, int64_t n, int64_t natom, int nthreads, float * out);
void gdft_dl_hess(const float * points, const float * normals, const float * expn, const int64_t * owners, const float * first, const float * second, int64_t n, int64_t natom, int nthreads, float * out);
int gdft_pcm_fac(const void * blas, int64_t n, const float * mat, float * facs, int64_t * pivots);
int gdft_pcm_solve(const void * blas, int64_t n, int64_t count, const float * facs, const int64_t * pivots, float * right, int64_t trans);
void gdft_nuc_vpot(const float * points, const float * expn, const float * ctrs, const float * chgs, int64_t npoint, int64_t natom, int nthreads, float * out);
void gdft_nuc_frc(const float * points, const float * expn, const float * ctrs, const float * chgs, const float * wts, int64_t npoint, int64_t natom, float * atom_rows, float * point_rows);
void gdft_nuc_v1(const float * points, const float * expn, const int64_t * owners, const float * ctrs, const float * chgs, int64_t npoint, int64_t natom, int nthreads, float * out);
void gdft_nuc_v_hess(const float * points, const float * expn, const int64_t * owners, const float * ctrs, const float * chgs, const float * wts, int64_t npoint, int64_t natom, int nthreads, float * out);
void gdft_coul_op(const float * points, const float * expn, const float * sw, int64_t n, int nthreads, float * output);
void gdft_dl_op(const float * points, const float * normals, const float * expn, const float * rad, int64_t n, int nthreads, float * output);
void gdft_swig_sw(const float * points, const int64_t * owners, const float * ctrs, const float * inner_rad, const float * widths, float cut, int64_t npoint, int64_t natom, int nthreads, float * sw, float * ratios, float * curv);
void gdft_iswig_sw(const float * points, const int64_t * owners, const float * ctrs, const float * rad, const float * expn, float cut, int64_t npoint, int64_t natom, int nthreads, float * sw, float * ratios, float * curv);
void gdft_sw_grad(const float * points, const int64_t * owners, const float * ctrs, const float * weighted, const float * ratios, int64_t npoint, int64_t natom, float * out);
void gdft_switch_deriv(const float * points, const int64_t * owners, const float * ctrs, const float * sw, const float * ratios, int64_t npoint, int64_t natom, int nthreads, float * out);
void gdft_sw_hess(const float * points, const int64_t * owners, const float * ctrs, const float * weighted, const float * ratios, const float * curv, int64_t npoint, int64_t natom, int nthreads, float * out);
void gdft_pcm_system(const void * blas, int64_t n, const float * coul, const float * dl, const float * areas, float scl, float * out);
void gdft_pcm_rxn(int64_t n, const float * dl, const float * areas, float scl, float * out);
void gdft_pcm_rxn_apply(const void * blas, int64_t n, int64_t count, const float * dl, const float * areas, float scl, int64_t trans, float * vals);
void gdft_pcm_mul(const void * blas, int64_t n, const float * mat, const float * vec, float alpha, float beta, int64_t trans, float * out);
void gdft_coul_vec(const float * points, const float * expn, const int64_t * owners, const float * vec, int64_t n, int64_t natom, int nthreads, float * out);
void gdft_dl_vec(const float * points, const float * normals, const float * expn, const int64_t * owners, const float * vec, int64_t trans, int64_t n, int64_t natom, int nthreads, float * out);

/* runtime.c */
void gdft_grouped_sum(float * out, int64_t groups, const int64_t * owners, const float * rows, int64_t items, int64_t wid);

/* scf.c */
int gdft_df_ex_f(const void * blas, int64_t naux, int64_t n, int64_t o, const float * facs, const float * c, int64_t chunk, int nthreads, double * ex);
int gdft_tri_t_mul(const void * blas, int64_t n, int64_t m, const double * r, int nthreads, double * x);
int gdft_scf_diis_f(const void * blas, int64_t cnt, int64_t vec_len, int64_t err_len, const float *const * vecs, const float *const * errors, float * out);
int gdft_scf_diis_d(const void * blas, int64_t cnt, int64_t vec_len, int64_t err_len, const double *const * vecs, const double *const * errors, double * out);
int64_t gdft_scf_orth_f(const void * blas, int64_t n, const float * ovlp, float tol, float * out);
int64_t gdft_scf_orth_d(const void * blas, int64_t n, const double * ovlp, double tol, double * out);
int gdft_scf_diag_f(const void * blas, int64_t nspin, int64_t n, int64_t m, const float * fock, const float * x, float * coeff, float * evals);
void gdft_scf_dens_f(const void * blas, int64_t n, int64_t m, int64_t occ_cnt, const float * c, const int64_t * occ_idx, const float * occ_wts, float * fac, float * dens);
void gdft_scf_grad_f(const void * blas, int64_t nspin, int64_t n, int64_t m, const float * fock, const float * dm, const float * ovlp, const float * x, float * error);
void gdft_scf_lvl_sh_f(const void * blas, int64_t nch, int64_t n, const float * fock, const float * dm, const float * ovlp, float sh, float occ, float * out);
int gdft_scf_orth_occ_f(const void * blas, int64_t n, int64_t m, int64_t occ, const float * c, const float * ovlp, float * out);
void gdft_scf_roks_fock_f(const void * blas, int64_t n, int64_t m, int64_t closed, int64_t open_stop, const float * fock_a, const float * fock_b, const float * orbs, const float * ovlp, const float * x, float * effective_atomic, float * error);
float gdft_scf_max_abs_f(int64_t cnt, const float * a);
double gdft_scf_tr_f(int64_t cnt, const float * a, const float * b);
void gdft_scf_sum_spins_f(int64_t nspin, int64_t nn, const float * a, float * out);
void gdft_cosx_vecs_f(const void * blas, int64_t nspin, int64_t n, int64_t act, int64_t npts, const float * dm, const int64_t * idx, const float * vals, const float * df, float * vecs);
void gdft_cosx_acc_f(const void * blas, int64_t nspin, int64_t n, int64_t act, int64_t npts, const int64_t * idx, const float * vals, const float * df_basis, const float * wts, const float * ctr, float * out);
void gdft_cosx_sym_f(int64_t nspin, int64_t n, float * out);
int64_t gdft_cosx_scr_pairs(int64_t nch, int64_t n, int64_t npts, const float * vecs, int64_t nshells, const int64_t * fn_shells, int64_t npairs, const int64_t * sh0, const int64_t * sh1, const float * pair_bounds, float tol, int64_t * kept_first, int64_t * kept_second);
int gdft_scf_diag_d(const void * blas, int64_t nspin, int64_t n, int64_t m, const double * fock, const double * x, double * coeff, double * evals);
void gdft_scf_grad_d(const void * blas, int64_t nspin, int64_t n, int64_t m, const double * fock, const double * dm, const double * ovlp, const double * x, double * error);
void gdft_scf_dens_d(const void * blas, int64_t n, int64_t m, int64_t occ_cnt, const double * c, const int64_t * occ_idx, const double * occ_wts, double * fac, double * dens);

/* xc.c */
void gdft_xc_combine(const float * vals, int64_t ncomp, int64_t nf, int64_t np, const float * weights, int64_t nitem, float * out);
void gdft_xc_scatter_add(float * tgt, int64_t n, const int64_t * idx, int64_t m, const float * blk, int64_t count);
int gdft_xc_dens(const void * basis, const void * grid, const void * blas, int64_t nmat, int level, const float * density, int nthreads, float * output);
int gdft_basis_eval(const void * b, const float * points, int64_t npoint, int64_t width, int order, const int64_t * shells, int64_t nact_sh, int64_t nactive, int nthreads, float * out);
int gdft_basis_proj(const void * b, const float * points, int64_t npoint, int64_t width, int order, int second, const int64_t * shells, int64_t nact_sh, int64_t nactive, const int64_t * axes, int64_t nspin, const float * gradient, const float * hessian, const float * weights, const float * axis_targets, int nthreads, float * out);
void gdft_xc_eval(const void * xc, int64_t nspin, int64_t np, const float * rho, const float * sigma, const float * tau, float * exc, float * vr, float * vs, float * vt, int nthreads);
int gdft_xc_kernel(const void * handle, int gga, int64_t np, const float * rho, const float * sigma, const void * vxc_fn, const void * fxc_fn, float * potential, float * grad_deriv, float * dens_second_deriv, float * dens_grad_deriv, float * grad_second_deriv);
int gdft_xc_grad(const void * basis, const void * grid, const void * xc, const void * blas, int64_t nspin, int level, const float * density, const float *const * occupied, const int64_t * nocc, int nthreads, float * rows);
int gdft_xc_grad_fields(const void * basis, const void * grid, const void * blas, int64_t nterm, int level, const float * density, const float * fields, int nthreads, float * rows);
int gdft_xc_scr(const void * b, const void * g, int nthreads, int64_t * active);
int gdft_xc_select(const void * b, const void * g, int nthreads, float cutoff, int64_t * functions, int64_t * active);
int gdft_xc_cache(const void * b, const void * g, int nthreads);
int64_t gdft_xc_nuc_size(int64_t n, int64_t natom, int64_t nspin);
int gdft_xc_nuc(const void * basis, const void * grid, const void * blas, int64_t nspin, int gga, int64_t natom, const int64_t * atoms, const float * density, const float * first, const float * map, int nthreads, float * hessian, float * vpot);
int gdft_xc_vpot(const void * basis, const void * grid, const void * xc, const void * blas, int64_t nspin, int level, const float * density, const float *const * occupied, const int64_t * nocc, int nthreads, float * potential, float * tot);
int gdft_xc_integrate(const void * basis, const void * grid, const void * blas, int64_t nmat, int level, const float * fields, int nthreads, float * out);
int gdft_xc_resp(const void * basis, const void * grid, const void * blas, int gga, int64_t nchannel, const float *const * occupied, const int64_t * no, int64_t count, const float *const * left, const float * kernel, int nthreads, int64_t batch, float *const * out);
void gdft_xc_resp_vecs(const float * first, const float * rr, const float * rs, const float * ss, const float * ground, int64_t nin, int64_t count, int64_t np, float sign, const float * rho, const float * gradient, int nthreads, float * potential, float * vector);
float gdft_xc_vv10(const float * x, const float * density, const float * omega, const float * kappa, int64_t n, int nthreads);

#ifdef __cplusplus
}
#endif
