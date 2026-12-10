# Benchmarks

Absolute benchmark measurements for the curated verification matrix recorded from an uncontended serial sweep (`workers=1`, full CPU thread pool per calculation).

## Hardware and Build Configuration

- **Git commit:** `c3b8c54`
- **Operating system:** macOS 27.2 (`26B123`), `arm64`
- **CPU:** Apple M1 Pro (10 physical cores: 8 performance, 2 efficiency)
- **Memory:** 32 GB unified memory (LPDDR5)
- **GPU:** Apple M1 Pro integrated GPU (Metal and MetalPerformanceShaders)
- **Compiler and flags:** Apple clang 21.0.0 (`clang-2100.4.1.1`), CMake `Release` (`-O3`)
- **Libraries:** Apple Accelerate BLAS/LAPACK (AMX), Homebrew `libomp`, `libcint 6`, `libxc 15`, Apple Metal/MPS
- **Parallelism configuration:** `OMP_NUM_THREADS=8`, serial process execution (`--workers 1`, `--timeout 180`)

## Suite Summary

- **Total matrix cells:** 425
- **Completed without error:** 425 / 425
- **Converged:** 423 / 425
- **Cumulative compute wall time:** 863.9 s
- **Median per-cell wall time:** 0.38 s
- **Maximum peak RSS across all cells:** 2.276 GB

## Pure and Hybrid DFT (Medium to Large Molecules)

| Molecule | Atoms | Calculation | Basis | Wall Time (s) | Peak RSS (GB) |
| --- | ---: | --- | --- | ---: | ---: |
| `water_36` | 108 | `sp_pbe` | `def2-svp` | 13.52 | 1.251 |
| `water_36` | 108 | `rijcosx_b3lyp` | `def2-svp` | 34.00 | 1.405 |
| `pd_phosphane_c1` | 70 | `sp_pbe` | `def2-svp` | 22.80 | 1.006 |
| `co_porphyrin_c1` | 43 | `sp_pbe` | `def2-svp` | 17.87 | 0.617 |
| `coronene` | 36 | `sp_pbe` | `def2-svp` | 3.89 | 0.355 |
| `coronene` | 36 | `sp_pbe_tzvp` | `def2-svp` | 73.84 | 1.009 |
| `coronene` | 36 | `rijcosx_b3lyp` | `def2-svp` | 10.73 | 0.516 |
| `ala4_12h2o_c1` | 79 | `sp_pbe` | `def2-svp` | 10.17 | 0.915 |
| `ibuprofen_c1` | 33 | `sp_pbe_tzvp` | `def2-svp` | 7.72 | 0.677 |
| `s_4_f_mandelate_et_c1` | 25 | `sp_pbe0_tzvp` | `def2-svp` | 6.21 | 1.430 |
| `s_2_fluoropropanal_c1` | 10 | `rijcosx_b3lyp_qzvp` | `def2-svp` | 8.45 | 0.480 |
| `l_tryptophan` | 27 | `cpcm_pbe_d3bj` | `def2-svp` | 10.62 | 0.768 |
| `zddp_me` | 27 | `sp_b3lyp` | `def2-svp` | 3.43 | 0.757 |

## Geometry Optimization, Transition States, Gradients, and Analytic Frequencies

| Molecule | Atoms | Calculation | Basis | Wall Time (s) | Peak RSS (GB) |
| --- | ---: | --- | --- | ---: | ---: |
| `s_2_ph_propanoic_c1` | 21 | `opt_freq_b3lyp` | `sto-3g` | 26.28 | 1.278 |
| `malonaldehyde` | 9 | `ts_freq_b3lyp` | `def2-svp` | 11.78 | 0.617 |
| `caffeine` | 24 | `grad_pbe0_d3bj` | `def2-svp` | 2.70 | 0.513 |
| `s_2_chloropropanoic_c1` | 11 | `cpcm_grad_b3lyp` | `def2-svp` | 0.80 | 0.356 |
| `s_2_fluoropropanal_c1` | 10 | `grad_pbe0_tzvp` | `def2-svp` | 0.72 | 0.273 |

## Correlated Wavefunctions and Quantum Monte Carlo

| Molecule | Atoms | Calculation | Basis | Wall Time (s) | Peak RSS (GB) |
| --- | ---: | --- | --- | ---: | ---: |
| `c6h6` | 12 | `ccsd_t` | `def2-svp` | 28.36 | 0.940 |
| `s_2_f_butanol_c1` | 15 | `ccsd_t` | `6-31g` | 6.11 | 0.514 |
| `l_ala_val_dipep_c1` | 29 | `dlpno_ccsdt` | `sto-3g` | 17.93 | 1.010 |
| `chfcl_oh_c1` | 6 | `dlpno_ccsdt` | `def2-svp` | 4.16 | 0.377 |
| `s_2_f_3_mefuran_c1` | 12 | `eom_ccsd` | `6-31g` | 14.97 | 1.489 |
| `h2n_no_c1` | 5 | `eom_ccsd` | `def2-svp` | 1.62 | 0.386 |
| `s_2_f_butyl_rad_c1` | 13 | `uccsd` | `6-31g` | 5.21 | 0.530 |
| `chf_oh_rad_c1` | 5 | `uccsd` | `def2-svp` | 1.83 | 0.257 |
| `ibuprofen_c1` | 33 | `mp2_tzvp` | `def2-svp` | 16.15 | 2.276 |
| `coronene` | 36 | `mp2` | `def2-svp` | 8.83 | 1.815 |
| `s_4_f_mandelate_et_c1` | 25 | `mp2_tzvp` | `def2-svp` | 9.48 | 1.699 |
| `aspirin` | 21 | `mp2_tzvp` | `def2-svp` | 5.43 | 1.415 |
| `chf_noh_c1` | 6 | `adc2_tzvp` | `def2-svp` | 20.65 | 0.870 |
| `s_2_f_ethanol_c1` | 9 | `afqmc_prod` | `sto-3g` | 6.32 | 0.148 |
| `bh_nh2_rad_c1` | 5 | `dmc_fn` | `cc-pvdz` | 9.24 | 0.082 |

## Excited States, Nonlinear Response, Relativistic, and Spectroscopy

| Molecule | Atoms | Calculation | Basis | Wall Time (s) | Peak RSS (GB) |
| --- | ---: | --- | --- | ---: | ---: |
| `p_nitroaniline` | 16 | `nlr_shg_pbe` | `6-31g` | 9.73 | 0.458 |
| `s_2_fluoropropanal_c1` | 10 | `rttddft_b3lyp` | `def2-svp` | 4.05 | 0.138 |
| `chf_cho_rad_c1` | 6 | `td_uks_b3lyp` | `def2-svp` | 0.78 | 0.219 |
| `chf_cn_oh_c1` | 7 | `nmr_pbe0` | `def2-svp` | 0.34 | 0.143 |
| `chcl_nh2_rad_c1` | 6 | `epr_g_hyperfine` | `def2-svp` | 0.73 | 0.103 |
| `as_f_cl_br_c1` | 4 | `dcb_4c` | `sto-3g` | 2.68 | 0.277 |

## Periodic Solids and Supercells

| Molecule | Atoms | Calculation | Basis | Wall Time (s) | Peak RSS (GB) |
| --- | ---: | --- | --- | ---: | ---: |
| `si32_p1_supercell` | 32 | `pbc_pw_pbe_stress` | `sto-3g` | 25.10 | 0.091 |
| `lif16_p1_supercell` | 16 | `pbc_pw_pbe_stress` | `sto-3g` | 12.37 | 0.110 |
| `si16_p1_supercell` | 16 | `pbc_pw_pbe_stress` | `sto-3g` | 11.46 | 0.106 |
| `alp16_p1_supercell` | 16 | `pbc_gw_bse` | `sto-3g` | 9.31 | 1.269 |
| `lif_p1_distorted` | 4 | `pbc_pw_pbe_stress` | `sto-3g` | 0.60 | 0.061 |
| `alp_p1_distorted` | 4 | `pbc_gw_bse` | `sto-3g` | 0.13 | 0.113 |

## Proteins and Large Biomolecular Systems (GFN2-xTB and QM/MM)

| Molecule | Atoms | Calculation | Basis | Wall Time (s) | Peak RSS (GB) |
| --- | ---: | --- | --- | ---: | ---: |
| `solv_bpti_2k_c1` | 2163 | `gfn2_xtb` | `def2-svp` | 13.40 | 0.933 |
| `solv_bpti_2k_c1` | 2163 | `qmmm_pbe_xtb` | `def2-svp` | 13.98 | 0.944 |
| `solv_ubiquitin_c1` | 1461 | `gfn2_xtb` | `def2-svp` | 5.96 | 0.395 |
| `solv_crambin_c1` | 1016 | `qmmm_b3lyp_xtb` | `def2-svp` | 5.13 | 0.383 |
| `solv_miniprotein_c1` | 626 | `gfn2_xtb` | `def2-svp` | 2.68 | 0.238 |
| `solv_miniprotein_c1` | 626 | `qmmm_b3lyp_xtb` | `def2-svp` | 2.65 | 0.246 |
| `prot_ligand_460_c1` | 543 | `gfn2_xtb` | `def2-svp` | 1.92 | 0.235 |
| `helix_bundle_310_c1` | 348 | `qmmm_b3lyp_tzvp_xtb` | `def2-svp` | 1.40 | 0.325 |
| `mg_kinase_solv_c1` | 292 | `qmmm_b3lyp_tzvp_xtb` | `def2-svp` | 1.58 | 0.440 |
| `water_334` | 1002 | `gfn2_xtb` | `def2-svp` | 7.91 | 0.361 |
| `alkane_c340` | 1022 | `gfn2_xtb` | `def2-svp` | 0.61 | 0.228 |

<details>
<summary><strong>Full Matrix Results (425 cells)</strong></summary>

| Molecule | Atoms | Calculation | Basis | Wall Time (s) | Peak RSS (GB) |
| --- | ---: | --- | --- | ---: | ---: |
| `acetaldehyde` | 7 | `td_opt_b3lyp` | `def2-svp` | 5.12 | 0.351 |
| `acetonitrile_105_c1` | 630 | `gfn2_xtb` | `def2-svp` | 4.71 | 0.272 |
| `acetonitrile_105_c1` | 630 | `qmmm_pbe_xtb` | `def2-svp` | 4.86 | 0.299 |
| `adamantane` | 26 | `sp_pbe` | `def2-svp` | 1.36 | 0.239 |
| `agcl_ecp` | 2 | `grad_ecp_lanl2dz_pbe` | `lanl2dz` | 0.11 | 0.117 |
| `ala4_12h2o_c1` | 79 | `sp_pbe` | `def2-svp` | 10.17 | 0.915 |
| `ala5_30h2o_c1` | 143 | `gfn2_xtb` | `def2-svp` | 0.13 | 0.074 |
| `ala6_24h2o_c1` | 135 | `gfn2_xtb` | `def2-svp` | 0.12 | 0.073 |
| `ala7_45h2o_c1` | 208 | `gfn2_xtb` | `def2-svp` | 0.24 | 0.090 |
| `ala_val_phe_leu_tyr` | 89 | `gfn2_xtb` | `def2-svp` | 0.13 | 0.062 |
| `alh3_p1_sc` | 4 | `pbc_anharm_sscha` | `sto-3g` | 0.04 | 0.059 |
| `alh3_p1_sc` | 4 | `pbc_epw_tc` | `sto-3g` | 0.03 | 0.079 |
| `alkane_c340` | 1022 | `gfn2_xtb` | `def2-svp` | 0.61 | 0.228 |
| `aln_p1_polar` | 4 | `pbc_dftu_lr` | `sto-3g` | 1.33 | 0.212 |
| `aln_p1_polar` | 4 | `pbc_gipaw_nmr_efg` | `sto-3g` | 0.08 | 0.077 |
| `aln_p1_polar` | 4 | `pbc_ncmag_mae_dmi` | `sto-3g` | 0.05 | 0.060 |
| `aln_p1_polar` | 4 | `pbc_wannier_mlwf` | `sto-3g` | 0.14 | 0.091 |
| `alp16_p1_supercell` | 16 | `pbc_gw_bse` | `sto-3g` | 9.31 | 1.269 |
| `alp_p1_distorted` | 4 | `mlip_aimd_pbe` | `sto-3g` | 1.58 | 0.107 |
| `alp_p1_distorted` | 4 | `pbc_gw_bse` | `sto-3g` | 0.13 | 0.113 |
| `alpha_helix_14mer_c1` | 185 | `gfn2_xtb` | `def2-svp` | 0.33 | 0.094 |
| `anthracene` | 24 | `mp2` | `def2-svp` | 1.44 | 0.692 |
| `anthracene` | 24 | `sp_b3lyp` | `def2-svp` | 1.35 | 0.489 |
| `anthracene` | 24 | `sp_hf` | `def2-svp` | 0.80 | 0.429 |
| `anthracene` | 24 | `sp_pbe` | `def2-svp` | 1.29 | 0.258 |
| `anthracene_cat` | 24 | `sp_b3lyp` | `def2-svp` | 2.66 | 0.520 |
| `anthracene_cat` | 24 | `sp_pbe` | `def2-svp` | 1.91 | 0.276 |
| `as_f_cl_br_c1` | 4 | `dcb_4c` | `sto-3g` | 2.68 | 0.277 |
| `as_f_cl_br_c1` | 4 | `x2c_b3lyp_tzvp` | `sto-3g` | 0.65 | 0.271 |
| `aspirin` | 21 | `grad_b3lyp` | `def2-svp` | 2.04 | 0.473 |
| `aspirin` | 21 | `grad_pbe` | `def2-svp` | 2.17 | 0.281 |
| `aspirin` | 21 | `mp2` | `def2-svp` | 1.10 | 0.581 |
| `aspirin` | 21 | `mp2_tzvp` | `def2-svp` | 5.43 | 1.415 |
| `aspirin` | 21 | `sp_b3lyp` | `def2-svp` | 1.11 | 0.419 |
| `aspirin` | 21 | `sp_hf` | `def2-svp` | 0.65 | 0.363 |
| `aspirin` | 21 | `sp_pbe` | `def2-svp` | 1.24 | 0.239 |
| `aspirin` | 21 | `sp_r2scan` | `def2-svp` | 1.69 | 0.258 |
| `au_cl_co` | 4 | `g16_wrapper_genecp_5d` | `def2-svp` | 0.15 | 0.127 |
| `au_cl_co` | 4 | `grad_genecp_5d_pbe` | `def2-svp` | 0.32 | 0.163 |
| `au_cl_co` | 4 | `sp_genecp_5d_b3lyp` | `def2-svp` | 0.16 | 0.129 |
| `au_cl_ph2me_c1` | 9 | `x2c_b3lyp` | `def2-svp` | 0.27 | 0.179 |
| `azulene` | 18 | `sp_b3lyp` | `def2-svp` | 0.64 | 0.289 |
| `azulene` | 18 | `sp_pbe` | `def2-svp` | 0.81 | 0.188 |
| `b12h12_2m` | 24 | `sp_b3lyp` | `def2-svp` | 1.26 | 0.484 |
| `b12h12_2m` | 24 | `sp_pbe` | `def2-svp` | 1.62 | 0.253 |
| `b20_cluster` | 20 | `gfn2_xtb` | `def2-svp` | 0.03 | 0.059 |
| `b20_cluster` | 20 | `sp_pbe` | `def2-svp` | 2.16 | 0.282 |
| `beo_p1_quad` | 4 | `pbc_anharm_sscha` | `sto-3g` | 0.04 | 0.057 |
| `beo_p1_quad` | 4 | `pbc_eels_sq_gr` | `sto-3g` | 0.05 | 0.076 |
| `beo_p1_quad` | 4 | `pbc_gipaw_nmr_efg` | `sto-3g` | 0.04 | 0.067 |
| `bh_nh2_rad_c1` | 5 | `afqmc_rhf` | `cc-pvdz` | 1.73 | 0.120 |
| `bh_nh2_rad_c1` | 5 | `dmc_fn` | `cc-pvdz` | 9.24 | 0.082 |
| `bicyclo111pentane` | 13 | `qtaim_elf_nci` | `def2-svp` | 2.44 | 0.133 |
| `binol_c1` | 36 | `sp_pbe` | `def2-svp` | 5.02 | 0.361 |
| `bn_p1_polar` | 4 | `pbc_berry_born_piezo` | `sto-3g` | 0.79 | 0.106 |
| `bn_p1_polar` | 4 | `pbc_eels_sq_gr` | `sto-3g` | 0.06 | 0.079 |
| `bn_p1_polar` | 4 | `pbc_epw_tc` | `sto-3g` | 0.04 | 0.079 |
| `bn_p1_polar` | 4 | `pbc_ncmag_mae_dmi` | `sto-3g` | 0.09 | 0.059 |
| `bn_p1_polar` | 4 | `pbc_topo_chern_z2` | `sto-3g` | 0.01 | 0.057 |
| `bn_p1_polar` | 4 | `pbc_wannier_mlwf` | `sto-3g` | 0.05 | 0.079 |
| `bp_p1_distorted` | 4 | `pbc_anharm_sscha` | `sto-3g` | 0.03 | 0.058 |
| `bp_p1_distorted` | 4 | `pbc_epw_tc` | `sto-3g` | 0.07 | 0.091 |
| `bp_p1_distorted` | 4 | `pbc_gipaw_nmr_efg` | `sto-3g` | 0.06 | 0.077 |
| `c2` | 2 | `sp_b3lyp` | `def2-svp` | 0.02 | 0.071 |
| `c2` | 2 | `sp_pbe` | `def2-svp` | 0.03 | 0.069 |
| `c2h4` | 6 | `ccsd` | `def2-svp` | 0.14 | 0.116 |
| `c2h4` | 6 | `ccsd_t` | `def2-svp` | 0.18 | 0.119 |
| `c2h4` | 6 | `mp2` | `def2-svp` | 0.05 | 0.072 |
| `c2h4_f2` | 8 | `sp_b3lyp` | `def2-svp` | 0.09 | 0.103 |
| `c2h4_f2` | 8 | `sp_pbe` | `def2-svp` | 0.11 | 0.096 |
| `c60` | 60 | `gfn2_xtb` | `def2-svp` | 0.07 | 0.062 |
| `c60_coronene` | 96 | `gfn2_xtb` | `def2-svp` | 0.17 | 0.077 |
| `c6h6` | 12 | `ccsd` | `def2-svp` | 7.43 | 0.953 |
| `c6h6` | 12 | `ccsd_t` | `def2-svp` | 28.36 | 0.940 |
| `c6h6` | 12 | `grad_b3lyp` | `def2-svp` | 0.48 | 0.176 |
| `c6h6` | 12 | `grad_pbe` | `def2-svp` | 0.54 | 0.154 |
| `c6h6` | 12 | `mp2` | `def2-svp` | 0.16 | 0.148 |
| `c6h6` | 12 | `rijcosx_b3lyp` | `def2-svp` | 0.56 | 0.140 |
| `c6h6` | 12 | `rijcosx_b3lyp_tzvp` | `def2-svp` | 2.58 | 0.221 |
| `c6h6` | 12 | `rijcosx_pbe0_tzvp` | `def2-svp` | 2.89 | 0.226 |
| `c6h6` | 12 | `sp_b3lyp` | `def2-svp` | 0.24 | 0.159 |
| `c6h6` | 12 | `sp_hf` | `def2-svp` | 0.22 | 0.113 |
| `c6h6` | 12 | `sp_pbe` | `def2-svp` | 0.32 | 0.112 |
| `c6h6` | 12 | `sp_r2scan` | `def2-svp` | 0.38 | 0.144 |
| `c6h6_h2o_c1` | 15 | `ets_nocv_pbe` | `def2-svp` | 1.95 | 0.221 |
| `c6h6_h2o_c1` | 15 | `sapt0` | `def2-svp` | 2.18 | 0.617 |
| `caffeine` | 24 | `cpcm_pbe0` | `def2-svp` | 1.95 | 0.910 |
| `caffeine` | 24 | `grad_pbe0_d3bj` | `def2-svp` | 2.70 | 0.513 |
| `cdcl2_ecp` | 3 | `grad_ecp_sdd_pbe` | `sdd` | 0.21 | 0.155 |
| `ch2nh2_ci` | 6 | `fssh_ci` | `def2-svp` | 0.29 | 0.156 |
| `ch4_cat` | 5 | `sp_b3lyp` | `def2-svp` | 0.05 | 0.078 |
| `ch4_cat` | 5 | `sp_pbe` | `def2-svp` | 0.05 | 0.078 |
| `chcl_nh2_rad_c1` | 6 | `epr_g_hyperfine` | `def2-svp` | 0.73 | 0.103 |
| `chf_cho_rad_c1` | 6 | `td_uks_b3lyp` | `def2-svp` | 0.78 | 0.219 |
| `chf_cn_oh_c1` | 7 | `nmr_pbe0` | `def2-svp` | 0.34 | 0.143 |
| `chf_noh_c1` | 6 | `adc2_tzvp` | `def2-svp` | 20.65 | 0.870 |
| `chf_noh_c1` | 6 | `eom_ccsd` | `def2-svp` | 4.80 | 0.696 |
| `chf_oh_rad_c1` | 5 | `sp_b3lyp_tzvp` | `def2-svp` | 0.18 | 0.131 |
| `chf_oh_rad_c1` | 5 | `uccsd` | `def2-svp` | 1.83 | 0.257 |
| `chf_oh_rad_c1` | 5 | `ump2` | `def2-svp` | 0.08 | 0.080 |
| `chfcl_oh_c1` | 6 | `ccsd_t` | `def2-svp` | 4.31 | 0.378 |
| `chfcl_oh_c1` | 6 | `dlpno_ccsdt` | `def2-svp` | 4.16 | 0.377 |
| `cholesterol` | 74 | `gfn2_xtb` | `def2-svp` | 0.06 | 0.060 |
| `clf_nh3` | 6 | `ets_nocv_pbe` | `def2-svp` | 0.25 | 0.101 |
| `clf_nh3` | 6 | `sapt2p3` | `def2-svp` | 1.37 | 0.130 |
| `co_nh3_6_3p` | 25 | `sp_pbe` | `def2-svp` | 1.44 | 0.240 |
| `co_porphyrin_c1` | 43 | `sp_pbe` | `def2-svp` | 17.87 | 0.617 |
| `coronene` | 36 | `gfn2_xtb` | `def2-svp` | 0.03 | 0.059 |
| `coronene` | 36 | `mp2` | `def2-svp` | 8.83 | 1.815 |
| `coronene` | 36 | `rijcosx_b3lyp` | `def2-svp` | 10.73 | 0.516 |
| `coronene` | 36 | `sp_pbe` | `def2-svp` | 3.89 | 0.355 |
| `coronene` | 36 | `sp_pbe_tzvp` | `def2-svp` | 73.84 | 1.009 |
| `coronene_dimer` | 72 | `gfn2_xtb` | `def2-svp` | 0.09 | 0.062 |
| `cr2` | 2 | `sp_b3lyp` | `def2-svp` | 0.15 | 0.114 |
| `cr2` | 2 | `sp_pbe` | `def2-svp` | 0.69 | 0.102 |
| `cr_h2o6_3p` | 19 | `sp_pbe` | `def2-svp` | 0.96 | 0.209 |
| `cucl4_2m` | 5 | `sp_b3lyp` | `def2-svp` | 0.34 | 0.170 |
| `cucl4_2m` | 5 | `sp_pbe` | `def2-svp` | 0.36 | 0.145 |
| `da_chiral_ts` | 21 | `grad_b3lyp` | `def2-svp` | 1.51 | 0.363 |
| `erythromycin_frag_c1` | 61 | `sp_pbe` | `def2-svp` | 6.75 | 0.701 |
| `ethanol` | 9 | `opt_freq_pbe` | `def2-svp` | 3.86 | 0.357 |
| `ethanol_80_c1` | 720 | `gfn2_xtb` | `def2-svp` | 2.47 | 0.237 |
| `ethanol_80_c1` | 720 | `qmmm_pbe_xtb` | `def2-svp` | 3.10 | 0.366 |
| `fe2s2_sh4_2m` | 12 | `sp_b3lyp` | `def2-svp` | 4.46 | 0.410 |
| `fe2s2_sh4_2m` | 12 | `sp_pbe` | `def2-svp` | 3.06 | 0.237 |
| `fe_h2o6_2p` | 19 | `sp_b3lyp` | `def2-svp` | 7.27 | 0.316 |
| `fe_h2o6_2p` | 19 | `sp_pbe` | `def2-svp` | 1.89 | 0.223 |
| `fe_his_cys_h2o_c1` | 22 | `sp_b3lyp` | `def2-svp` | 6.39 | 0.518 |
| `ferrocene` | 21 | `sp_b3lyp` | `def2-svp` | 1.44 | 0.454 |
| `formic_h2o_c1` | 8 | `fsapt0` | `def2-svp` | 0.46 | 0.172 |
| `glycine_4h2o_c1` | 22 | `sp_b3lyp` | `def2-svp` | 0.72 | 0.308 |
| `h2` | 2 | `qmmm_pol` | `def2-svp` | 0.01 | 0.059 |
| `h2_stretched` | 2 | `afqmc_multidet` | `cc-pvdz` | 0.28 | 0.061 |
| `h2c_si_hf_c1` | 6 | `cas_dmrg` | `def2-svp` | 0.35 | 0.095 |
| `h2c_si_hf_c1` | 6 | `xms_caspt2` | `def2-svp` | 1.09 | 0.163 |
| `h2n_no_c1` | 5 | `adc2` | `def2-svp` | 0.80 | 0.148 |
| `h2n_no_c1` | 5 | `eom_ccsd` | `def2-svp` | 1.62 | 0.386 |
| `h2o` | 3 | `ad_basis` | `def2-svp` | 0.19 | 0.079 |
| `h2o` | 3 | `ad_field_polar` | `def2-svp` | 0.20 | 0.072 |
| `h2o` | 3 | `adc2` | `def2-svp` | 0.09 | 0.070 |
| `h2o` | 3 | `aimd_nve` | `def2-svp` | 0.09 | 0.066 |
| `h2o` | 3 | `aimd_nvt` | `def2-svp` | 0.19 | 0.072 |
| `h2o` | 3 | `aims_ci` | `def2-svp` | 0.02 | 0.070 |
| `h2o` | 3 | `cas_dmrg` | `def2-svp` | 0.08 | 0.063 |
| `h2o` | 3 | `cas_shci` | `def2-svp` | 0.09 | 0.064 |
| `h2o` | 3 | `casscf` | `def2-svp` | 0.09 | 0.063 |
| `h2o` | 3 | `ccsd` | `def2-svp` | 0.04 | 0.066 |
| `h2o` | 3 | `ccsd_t` | `def2-svp` | 0.04 | 0.066 |
| `h2o` | 3 | `cosmo_rs_pbe` | `def2-svp` | 0.05 | 0.070 |
| `h2o` | 3 | `cvs_rixs` | `def2-svp` | 0.10 | 0.070 |
| `h2o` | 3 | `cvs_xas` | `def2-svp` | 0.04 | 0.072 |
| `h2o` | 3 | `dcb_breit_4c` | `def2-svp` | 1.25 | 0.178 |
| `h2o` | 3 | `dcg_4c` | `def2-svp` | 0.50 | 0.175 |
| `h2o` | 3 | `ddcosmo_b3lyp` | `def2-svp` | 0.03 | 0.075 |
| `h2o` | 3 | `diel_b3lyp` | `def2-svp` | 0.25 | 0.129 |
| `h2o` | 3 | `dipole_b3lyp` | `def2-svp` | 0.02 | 0.069 |
| `h2o` | 3 | `dlpno_ccsdt` | `def2-svp` | 0.04 | 0.066 |
| `h2o` | 3 | `eom_ccsd` | `def2-svp` | 0.08 | 0.072 |
| `h2o` | 3 | `eom_ea_ccsd` | `def2-svp` | 0.07 | 0.069 |
| `h2o` | 3 | `eom_ip_ccsd` | `def2-svp` | 0.07 | 0.066 |
| `h2o` | 3 | `freq_b3lyp` | `def2-svp` | 0.15 | 0.146 |
| `h2o` | 3 | `freq_cam_b3lyp` | `def2-svp` | 0.22 | 0.156 |
| `h2o` | 3 | `freq_hf` | `def2-svp` | 0.04 | 0.085 |
| `h2o` | 3 | `freq_mp2` | `def2-svp` | 0.12 | 0.109 |
| `h2o` | 3 | `freq_pbe` | `def2-svp` | 0.16 | 0.143 |
| `h2o` | 3 | `g16_wrapper_opt_freq` | `def2-svp` | 0.41 | 0.162 |
| `h2o` | 3 | `gcdft_pbe` | `def2-svp` | 0.04 | 0.065 |
| `h2o` | 3 | `grad_b2plyp` | `def2-svp` | 0.17 | 0.122 |
| `h2o` | 3 | `grad_b3lyp` | `def2-svp` | 0.04 | 0.076 |
| `h2o` | 3 | `grad_cc_pvqz_pbe` | `def2-svp` | 0.28 | 0.133 |
| `h2o` | 3 | `grad_ccsd` | `def2-svp` | 0.09 | 0.067 |
| `h2o` | 3 | `grad_def2_qzvp_pbe` | `def2-svp` | 0.18 | 0.125 |
| `h2o` | 3 | `grad_m062x` | `def2-svp` | 0.14 | 0.080 |
| `h2o` | 3 | `grad_pbe` | `def2-svp` | 0.04 | 0.076 |
| `h2o` | 3 | `grad_pople_3df3pd_cart_pbe` | `def2-svp` | 0.12 | 0.102 |
| `h2o` | 3 | `grad_pople_3df3pd_pbe` | `def2-svp` | 0.11 | 0.094 |
| `h2o` | 3 | `grad_pople_cart_pbe` | `def2-svp` | 0.06 | 0.080 |
| `h2o` | 3 | `grad_wb97xd` | `def2-svp` | 0.06 | 0.078 |
| `h2o` | 3 | `instanton_pbe` | `def2-svp` | 0.03 | 0.069 |
| `h2o` | 3 | `lo_ibo` | `def2-svp` | 0.03 | 0.070 |
| `h2o` | 3 | `mlip_aimd_pbe` | `def2-svp` | 0.31 | 0.076 |
| `h2o` | 3 | `mlxc_exhf` | `def2-svp` | 0.69 | 0.089 |
| `h2o` | 3 | `mode_track_pbe` | `def2-svp` | 0.10 | 0.076 |
| `h2o` | 3 | `mp2` | `def2-svp` | 0.06 | 0.066 |
| `h2o` | 3 | `nbo_b3lyp` | `def2-svp` | 0.03 | 0.070 |
| `h2o` | 3 | `neb_pbe` | `def2-svp` | 0.36 | 0.081 |
| `h2o` | 3 | `neo_dft` | `def2-svp` | 0.03 | 0.061 |
| `h2o` | 3 | `nmr_b3lyp` | `def2-svp` | 0.04 | 0.077 |
| `h2o` | 3 | `nmr_pcm_b3lyp` | `def2-svp` | 0.05 | 0.085 |
| `h2o` | 3 | `opt_ase_pbe` | `def2-svp` | 0.70 | 0.122 |
| `h2o` | 3 | `opt_b3lyp` | `def2-svp` | 0.12 | 0.085 |
| `h2o` | 3 | `opt_freq_b3lyp` | `def2-svp` | 0.27 | 0.152 |
| `h2o` | 3 | `opt_freq_pbe` | `def2-svp` | 0.30 | 0.151 |
| `h2o` | 3 | `opt_freq_pcm_b3lyp` | `def2-svp` | 0.42 | 0.172 |
| `h2o` | 3 | `opt_freq_r2scan` | `def2-svp` | 0.49 | 0.175 |
| `h2o` | 3 | `opt_mp2` | `def2-svp` | 0.72 | 0.113 |
| `h2o` | 3 | `pcm_b3lyp` | `def2-svp` | 0.03 | 0.079 |
| `h2o` | 3 | `pcm_freq_b3lyp` | `def2-svp` | 0.23 | 0.164 |
| `h2o` | 3 | `pcm_grad_b3lyp` | `def2-svp` | 0.05 | 0.087 |
| `h2o` | 3 | `pcm_tddft_b3lyp` | `def2-svp` | 0.10 | 0.105 |
| `h2o` | 3 | `polar_b3lyp` | `def2-svp` | 0.15 | 0.146 |
| `h2o` | 3 | `polar_hf` | `def2-svp` | 0.04 | 0.085 |
| `h2o` | 3 | `polar_td_daug_b3lyp` | `def2-svp` | 0.90 | 0.284 |
| `h2o` | 3 | `pop_ext_b3lyp` | `def2-svp` | 0.03 | 0.072 |
| `h2o` | 3 | `pop_full_b3lyp` | `def2-svp` | 0.04 | 0.071 |
| `h2o` | 3 | `qcschema_roundtrip` | `def2-svp` | 0.06 | 0.070 |
| `h2o` | 3 | `rism3d_pbe` | `def2-svp` | 0.04 | 0.071 |
| `h2o` | 3 | `roa_b3lyp` | `def2-svp` | 0.03 | 0.071 |
| `h2o` | 3 | `rttddft_ehrenfest` | `def2-svp` | 0.17 | 0.072 |
| `h2o` | 3 | `scan_b3lyp` | `def2-svp` | 0.60 | 0.094 |
| `h2o` | 3 | `soc_somf` | `def2-svp` | 0.06 | 0.063 |
| `h2o` | 3 | `sp_b3lyp` | `def2-svp` | 0.03 | 0.071 |
| `h2o` | 3 | `sp_b3lyp_d3bj` | `def2-svp` | 0.02 | 0.070 |
| `h2o` | 3 | `sp_b3lyp_diffuse` | `def2-svp` | 0.04 | 0.080 |
| `h2o` | 3 | `sp_hf` | `def2-svp` | 0.04 | 0.062 |
| `h2o` | 3 | `sp_m062x` | `def2-svp` | 0.05 | 0.072 |
| `h2o` | 3 | `sp_pbe` | `def2-svp` | 0.04 | 0.070 |
| `h2o` | 3 | `sp_pbe_qzvp` | `def2-svp` | 0.11 | 0.106 |
| `h2o` | 3 | `sp_r2scan` | `def2-svp` | 0.04 | 0.072 |
| `h2o` | 3 | `sp_r2scan_d3bj` | `def2-svp` | 0.03 | 0.072 |
| `h2o` | 3 | `stab_hf` | `def2-svp` | 0.02 | 0.062 |
| `h2o` | 3 | `stab_opt_b3lyp` | `def2-svp` | 0.06 | 0.121 |
| `h2o` | 3 | `sym_b3lyp` | `def2-svp` | 0.03 | 0.065 |
| `h2o` | 3 | `td_grad_b3lyp` | `def2-svp` | 0.08 | 0.123 |
| `h2o` | 3 | `td_hess_b3lyp` | `def2-svp` | 0.31 | 0.132 |
| `h2o` | 3 | `td_opt_b3lyp` | `def2-svp` | 1.70 | 0.268 |
| `h2o` | 3 | `tddft_cam_b3lyp` | `def2-svp` | 0.09 | 0.108 |
| `h2o` | 3 | `tddft_pbe0` | `def2-svp` | 0.07 | 0.097 |
| `h2o` | 3 | `trexio_roundtrip` | `def2-svp` | 0.03 | 0.069 |
| `h2o` | 3 | `vcd_b3lyp` | `def2-svp` | 0.03 | 0.071 |
| `h2o` | 3 | `vibronic_fc` | `def2-svp` | 0.04 | 0.085 |
| `h2o` | 3 | `vpt2_anharm_b3lyp` | `def2-svp` | 0.41 | 0.154 |
| `h2o` | 3 | `vscf_vci` | `def2-svp` | 0.17 | 0.143 |
| `h2o` | 3 | `xms_caspt2` | `def2-svp` | 0.03 | 0.069 |
| `h2o2_skew_c1` | 4 | `ccsd_aug_dz` | `def2-svp` | 0.75 | 0.183 |
| `h2o2_skew_c1` | 4 | `mp2_qzvp` | `def2-svp` | 0.16 | 0.154 |
| `h2o2_skew_c1` | 4 | `nlr_shg_pbe` | `def2-svp` | 0.51 | 0.179 |
| `h2o2_skew_c1` | 4 | `nlr_tpa_mcd_pbe` | `def2-svp` | 0.31 | 0.134 |
| `h2o2_skew_c1` | 4 | `rijcosx_b3lyp_qzvp` | `def2-svp` | 0.85 | 0.160 |
| `h2o2_skew_c1` | 4 | `rttddft_ehrenfest` | `def2-svp` | 0.40 | 0.091 |
| `h2o2_skew_c1` | 4 | `rttddft_pbe` | `def2-svp` | 0.30 | 0.078 |
| `h2o_h2s_c1` | 6 | `fsapt0` | `def2-svp` | 0.15 | 0.113 |
| `h2o_h2s_c1` | 6 | `sapt2p3` | `def2-svp` | 0.56 | 0.111 |
| `h2o_nh3_c1` | 7 | `almo_eda_pbe` | `def2-svp` | 0.22 | 0.092 |
| `h2o_nh3_c1` | 7 | `qtaim_elf_nci` | `def2-svp` | 0.65 | 0.087 |
| `h2o_nh3_c1` | 7 | `sapt0` | `def2-svp` | 0.15 | 0.112 |
| `h2o_nh3_c1` | 7 | `sapt2p3` | `def2-svp` | 0.54 | 0.109 |
| `h2o_stretched` | 3 | `sp_b3lyp` | `def2-svp` | 0.03 | 0.069 |
| `h2o_stretched` | 3 | `sp_pbe` | `def2-svp` | 0.07 | 0.070 |
| `h2o_tetramer` | 12 | `grad_pbe_d3bj` | `def2-svp` | 0.29 | 0.140 |
| `h2o_tetramer` | 12 | `pcm_pbe0` | `def2-svp` | 0.27 | 0.247 |
| `h2o_tetramer` | 12 | `sp_pbe` | `def2-svp` | 0.16 | 0.111 |
| `h2o_trimer_c1` | 9 | `almo_eda_pbe` | `def2-svp` | 0.31 | 0.106 |
| `h2o_trimer_c1` | 9 | `qtaim_elf_nci` | `def2-svp` | 0.85 | 0.103 |
| `h2s2_skew_c1` | 4 | `mp2_qzvp` | `def2-svp` | 0.27 | 0.209 |
| `h2s2_skew_c1` | 4 | `rijcosx_b3lyp_qzvp` | `def2-svp` | 1.46 | 0.192 |
| `h6_wire` | 6 | `negf_ballistic_iv` | `sto-3g` | 0.04 | 0.060 |
| `h_chain_pbc` | 4 | `pbc_dftu_lr` | `sto-3g` | 0.19 | 0.156 |
| `h_chain_pbc` | 4 | `pbc_dmet_dmft` | `sto-3g` | 0.05 | 0.075 |
| `h_chain_pbc` | 4 | `pbc_wannier_mlwf` | `sto-3g` | 0.02 | 0.075 |
| `hbr` | 2 | `dcb_4c` | `def2-svp` | 0.98 | 0.108 |
| `hbr` | 2 | `x2c_pce_prop` | `def2-svp` | 0.23 | 0.079 |
| `hcn_ts` | 3 | `irc_b3lyp` | `def2-svp` | 0.68 | 0.205 |
| `hcn_ts` | 3 | `ts_b3lyp` | `def2-svp` | 0.48 | 0.200 |
| `hcn_ts` | 3 | `ts_freq_b3lyp` | `def2-svp` | 0.63 | 0.240 |
| `hcooh_hf_dimer_c1` | 7 | `almo_eda_pbe` | `def2-svp` | 0.40 | 0.107 |
| `hcooh_hf_dimer_c1` | 7 | `sapt2p3` | `def2-svp` | 2.79 | 0.162 |
| `he2_dimer` | 2 | `cp_b3lyp` | `def2-svp` | 0.04 | 0.066 |
| `he2_dimer` | 2 | `cp_grad_mp2` | `def2-svp` | 0.27 | 0.065 |
| `he2_dimer` | 2 | `cp_mp2` | `def2-svp` | 0.07 | 0.063 |
| `he2_dimer` | 2 | `fmo_pbe` | `def2-svp` | 0.03 | 0.064 |
| `he2_dimer` | 2 | `oniom_pbe` | `def2-svp` | 0.01 | 0.062 |
| `he2_dimer` | 2 | `wf_in_dft` | `def2-svp` | 0.02 | 0.063 |
| `he_cubic` | 1 | `pbc_gto_scf` | `sto-3g` | 0.03 | 0.083 |
| `he_cubic` | 1 | `pbc_gw_bse` | `sto-3g` | 0.00 | 0.059 |
| `he_cubic` | 1 | `pbc_mp2` | `sto-3g` | 0.03 | 0.084 |
| `he_cubic` | 1 | `pbc_stress` | `sto-3g` | 0.98 | 0.120 |
| `he_cubic` | 1 | `pw_dfpt` | `sto-3g` | 0.63 | 0.121 |
| `helix_bundle_310_c1` | 348 | `qmmm_b3lyp_tzvp_xtb` | `def2-svp` | 1.40 | 0.325 |
| `hf_h2o_c1` | 5 | `mlip_aimd_pbe` | `def2-svp` | 0.78 | 0.091 |
| `hf_h2o_c1` | 5 | `tier2_bridge_rt` | `def2-svp` | 0.05 | 0.082 |
| `ibuprofen_c1` | 33 | `mp2_tzvp` | `def2-svp` | 16.15 | 2.276 |
| `ibuprofen_c1` | 33 | `sp_pbe_tzvp` | `def2-svp` | 7.72 | 0.677 |
| `imidazole_formic_c1` | 14 | `almo_eda_pbe` | `def2-svp` | 1.64 | 0.220 |
| `imidazole_formic_c1` | 14 | `qtaim_elf_nci` | `def2-svp` | 2.63 | 0.151 |
| `imidazole_formic_c1` | 14 | `sapt0` | `def2-svp` | 2.57 | 0.670 |
| `incl3_ecp` | 4 | `grad_ecp_cep31g_pbe` | `cep-31g` | 0.27 | 0.132 |
| `ir_br_co_nh3_ph3_c1` | 12 | `sp_genecp_5d_b3lyp` | `def2-svp` | 1.06 | 0.251 |
| `ir_cl_co_nh3_ph3_c1` | 12 | `grad_b3lyp` | `def2-svp` | 0.99 | 0.309 |
| `ir_cl_co_nh3_ph3_c1` | 12 | `sp_b3lyp` | `def2-svp` | 0.57 | 0.228 |
| `l_ala_val_dipep_c1` | 29 | `dlpno_ccsdt` | `sto-3g` | 17.93 | 1.010 |
| `l_tryptophan` | 27 | `cpcm_pbe_d3bj` | `def2-svp` | 10.62 | 0.768 |
| `l_tryptophan` | 27 | `rijcosx_b3lyp` | `def2-svp` | 5.73 | 0.301 |
| `li4h2_wire_c1` | 6 | `negf_ballistic_iv` | `sto-3g` | 0.05 | 0.063 |
| `li6_wire` | 6 | `negf_ballistic_iv` | `sto-3g` | 0.05 | 0.067 |
| `li_atom` | 1 | `afqmc_rhf` | `cc-pvdz` | 0.35 | 0.063 |
| `li_atom` | 1 | `dmc_fn` | `cc-pvdz` | 0.95 | 0.073 |
| `li_atom` | 1 | `vmc_sj` | `cc-pvdz` | 1.00 | 0.074 |
| `lif16_p1_supercell` | 16 | `pbc_pw_pbe_stress` | `sto-3g` | 12.37 | 0.110 |
| `lif_p1_distorted` | 4 | `mlip_aimd_pbe` | `sto-3g` | 0.80 | 0.086 |
| `lif_p1_distorted` | 4 | `pbc_gw_bse` | `sto-3g` | 0.02 | 0.071 |
| `lif_p1_distorted` | 4 | `pbc_pw_pbe_stress` | `sto-3g` | 0.60 | 0.061 |
| `lih_mol` | 2 | `afqmc_rhf` | `cc-pvdz` | 0.38 | 0.064 |
| `lih_mol` | 2 | `dmc_fn` | `cc-pvdz` | 1.38 | 0.074 |
| `lih_mol` | 2 | `vmc_sj` | `cc-pvdz` | 1.48 | 0.074 |
| `lih_p1_chain` | 4 | `pbc_berry_born_piezo` | `sto-3g` | 0.27 | 0.078 |
| `lih_p1_chain` | 4 | `pbc_gipaw_nmr_efg` | `sto-3g` | 0.01 | 0.060 |
| `lih_p1_chain` | 4 | `pbc_wannier_mlwf` | `sto-3g` | 0.02 | 0.070 |
| `lih_p1_chain` | 4 | `tier2_bridge_rt` | `sto-3g` | 0.06 | 0.079 |
| `malonaldehyde` | 9 | `ts_freq_b3lyp` | `def2-svp` | 11.78 | 0.617 |
| `meoh_100_c1` | 600 | `gfn2_xtb` | `def2-svp` | 1.51 | 0.212 |
| `meoh_100_c1` | 600 | `pm7_sp` | `def2-svp` | 4.52 | 0.526 |
| `meoh_100_c1` | 600 | `qmmm_pbe_xtb` | `def2-svp` | 1.78 | 0.220 |
| `mg_kinase_solv_c1` | 292 | `qmmm_b3lyp_tzvp_xtb` | `def2-svp` | 1.58 | 0.440 |
| `mgo_p1_distorted` | 4 | `pbc_dftu_lr` | `sto-3g` | 1.34 | 0.211 |
| `mgo_p1_distorted` | 4 | `pbc_dmet_dmft` | `sto-3g` | 0.17 | 0.087 |
| `mgo_p1_distorted` | 4 | `pbc_ncmag_mae_dmi` | `sto-3g` | 0.07 | 0.059 |
| `mn2_co10` | 22 | `sp_pbe` | `def2-svp` | 4.27 | 0.370 |
| `mno4_an` | 5 | `sp_b3lyp` | `def2-svp` | 0.21 | 0.134 |
| `mno4_an` | 5 | `sp_pbe` | `def2-svp` | 0.44 | 0.117 |
| `mo_co6_ecp` | 13 | `sp_b3lyp` | `def2-svp` | 0.85 | 0.375 |
| `mo_co6_ecp` | 13 | `sp_pbe` | `def2-svp` | 0.91 | 0.216 |
| `n2o4` | 6 | `sp_b3lyp` | `def2-svp` | 0.10 | 0.114 |
| `n2o4` | 6 | `sp_pbe` | `def2-svp` | 0.13 | 0.098 |
| `naphthalene_dimer` | 36 | `sp_pbe` | `def2-svp` | 3.44 | 0.396 |
| `naproxen_c1` | 31 | `sp_pbe` | `def2-svp` | 2.57 | 0.328 |
| `ni_co4` | 9 | `sp_b3lyp` | `def2-svp` | 0.45 | 0.228 |
| `ni_co4` | 9 | `sp_pbe` | `def2-svp` | 0.75 | 0.160 |
| `o3` | 3 | `sp_b3lyp` | `def2-svp` | 0.04 | 0.077 |
| `o3` | 3 | `sp_pbe` | `def2-svp` | 0.05 | 0.075 |
| `oh_rad` | 2 | `ccsd` | `def2-svp` | 0.09 | 0.065 |
| `oh_rad` | 2 | `ccsd_t` | `def2-svp` | 0.09 | 0.065 |
| `oh_rad` | 2 | `epr_b3lyp` | `def2-svp` | 0.04 | 0.069 |
| `oh_rad` | 2 | `epr_epr3_b3lyp` | `def2-svp` | 0.10 | 0.077 |
| `oh_rad` | 2 | `epr_full_b3lyp` | `def2-svp` | 0.04 | 0.068 |
| `oh_rad` | 2 | `freq_mp2` | `def2-svp` | 0.14 | 0.092 |
| `oh_rad` | 2 | `grad_pbe` | `def2-svp` | 0.04 | 0.076 |
| `oh_rad` | 2 | `mp2` | `def2-svp` | 0.05 | 0.064 |
| `oh_rad` | 2 | `sp_b3lyp` | `def2-svp` | 0.02 | 0.068 |
| `oh_rad` | 2 | `sp_hf` | `def2-svp` | 0.02 | 0.062 |
| `oh_rad` | 2 | `sp_pbe` | `def2-svp` | 0.02 | 0.067 |
| `p4` | 4 | `sp_b3lyp` | `def2-svp` | 0.09 | 0.109 |
| `p4` | 4 | `sp_pbe` | `def2-svp` | 0.09 | 0.096 |
| `p_nitroaniline` | 16 | `nlr_shg_pbe` | `6-31g` | 9.73 | 0.458 |
| `p_nitroaniline` | 16 | `nlr_tpa_mcd_pbe` | `6-31g` | 6.47 | 0.401 |
| `p_nitroaniline` | 16 | `rttddft_pbe` | `6-31g` | 2.77 | 0.201 |
| `pd_co2_ecp` | 5 | `grad_ecp_sddall_pbe` | `sddall` | 0.44 | 0.150 |
| `pd_phosphane_c1` | 70 | `sp_pbe` | `def2-svp` | 22.80 | 1.006 |
| `phenol` | 13 | `pop_full_b3lyp` | `def2-svp` | 0.44 | 0.187 |
| `phenol` | 13 | `sp_b3lyp` | `def2-svp` | 0.29 | 0.178 |
| `phosphorine` | 11 | `sp_b3lyp` | `def2-svp` | 0.24 | 0.157 |
| `phosphorine` | 11 | `sp_pbe` | `def2-svp` | 0.26 | 0.122 |
| `polyala_50` | 503 | `pm7_sp` | `def2-svp` | 3.78 | 0.569 |
| `propylene_oxide` | 10 | `optrot_b3lyp` | `def2-svp` | 3.23 | 0.428 |
| `prot_ligand_460_c1` | 543 | `gfn2_xtb` | `def2-svp` | 1.92 | 0.235 |
| `pt_cl2_nh3_2` | 11 | `grad_genecp_5d_pbe` | `def2-svp` | 0.90 | 0.223 |
| `pt_cl2_nh3_2` | 11 | `sp_genecp_5d_b3lyp` | `def2-svp` | 0.38 | 0.207 |
| `pt_nh3_py_cl_br` | 18 | `sp_genecp_5d_b3lyp` | `def2-svp` | 1.80 | 0.461 |
| `pyridine_h2o_c1` | 14 | `fsapt0` | `def2-svp` | 2.73 | 0.519 |
| `pyridine_h2o_c1` | 14 | `sapt0` | `def2-svp` | 1.95 | 0.575 |
| `r_3methylcyclopentanone` | 17 | `nlr_ord_ecd_pbe` | `6-31g` | 4.19 | 0.370 |
| `rh_cl_co_nh3_ph2me_c1` | 15 | `grad_b3lyp` | `def2-svp` | 1.39 | 0.385 |
| `rh_cl_co_nh3_ph2me_c1` | 15 | `sp_b3lyp` | `def2-svp` | 0.88 | 0.284 |
| `s8` | 8 | `sp_b3lyp` | `def2-svp` | 0.44 | 0.236 |
| `s8` | 8 | `sp_pbe` | `def2-svp` | 0.39 | 0.152 |
| `s_2_chloropropanoic_c1` | 11 | `cpcm_grad_b3lyp` | `def2-svp` | 0.80 | 0.356 |
| `s_2_chloropropanoic_c1` | 11 | `smd_sp_b3lyp` | `def2-svp` | 0.34 | 0.251 |
| `s_2_f_3_mefuran_c1` | 12 | `eom_ccsd` | `6-31g` | 14.97 | 1.489 |
| `s_2_f_butanol_c1` | 15 | `ccsd_t` | `6-31g` | 6.11 | 0.514 |
| `s_2_f_butyl_rad_c1` | 13 | `uccsd` | `6-31g` | 5.21 | 0.530 |
| `s_2_f_ethanol_c1` | 9 | `afqmc_prod` | `sto-3g` | 6.32 | 0.148 |
| `s_2_fluoropropanal_c1` | 10 | `grad_pbe0_tzvp` | `def2-svp` | 0.72 | 0.273 |
| `s_2_fluoropropanal_c1` | 10 | `nlr_shg_pbe` | `def2-svp` | 3.26 | 0.327 |
| `s_2_fluoropropanal_c1` | 10 | `rijcosx_b3lyp_qzvp` | `def2-svp` | 8.45 | 0.480 |
| `s_2_fluoropropanal_c1` | 10 | `rttddft_b3lyp` | `def2-svp` | 4.05 | 0.138 |
| `s_2_ph_propanoic_c1` | 21 | `opt_freq_b3lyp` | `sto-3g` | 26.28 | 1.278 |
| `s_2nitropropanal_c1` | 12 | `nlr_ord_ecd_pbe` | `6-31g` | 2.29 | 0.298 |
| `s_2nitropropanal_c1` | 12 | `nlr_shg_pbe` | `6-31g` | 2.83 | 0.360 |
| `s_2nitropropanal_c1` | 12 | `rttddft_pbe` | `6-31g` | 1.50 | 0.138 |
| `s_4_f_mandelate_et_c1` | 25 | `cpcm_pbe_d3bj` | `def2-svp` | 2.09 | 0.712 |
| `s_4_f_mandelate_et_c1` | 25 | `mp2_tzvp` | `def2-svp` | 9.48 | 1.699 |
| `s_4_f_mandelate_et_c1` | 25 | `sp_pbe0_tzvp` | `def2-svp` | 6.21 | 1.430 |
| `s_alaninol_c1` | 14 | `nlr_ord_ecd_pbe` | `6-31g` | 2.18 | 0.297 |
| `s_fluorooxirane` | 7 | `mp2_aug_dz` | `def2-svp` | 0.17 | 0.147 |
| `s_fluorooxirane` | 7 | `nlr_ord_ecd_pbe` | `def2-svp` | 1.54 | 0.220 |
| `s_fluorooxirane` | 7 | `rttddft_pbe` | `def2-svp` | 1.02 | 0.112 |
| `s_lactic_acid` | 12 | `grad_b3lyp` | `def2-svp` | 0.45 | 0.174 |
| `sb_f6_an_ecp` | 7 | `sp_pbe` | `def2-svp` | 0.21 | 0.131 |
| `sbh3_ecp` | 4 | `grad_ecp_shc_pbe` | `shc` | 0.07 | 0.099 |
| `ser_asp_motif_c1` | 83 | `gfn2_xtb` | `def2-svp` | 0.10 | 0.061 |
| `si16_p1_supercell` | 16 | `pbc_pw_pbe_stress` | `sto-3g` | 11.46 | 0.106 |
| `si32_p1_supercell` | 32 | `pbc_pw_pbe_stress` | `sto-3g` | 25.10 | 0.091 |
| `si_diamond` | 2 | `pw_kb_ibz` | `sto-3g` | 0.11 | 0.059 |
| `sic_p1_defect` | 4 | `pw_upf_multispecies_pbe` | `sto-3g` | 0.56 | 0.061 |
| `sic_zincblende` | 2 | `pw_upf_multispecies_pbe` | `sto-3g` | 0.11 | 0.058 |
| `sio2_ring` | 9 | `sp_b3lyp` | `def2-svp` | 0.48 | 0.204 |
| `sio2_ring` | 9 | `sp_pbe` | `def2-svp` | 0.78 | 0.143 |
| `sn_cl4_ecp` | 5 | `sp_b3lyp` | `def2-svp` | 0.19 | 0.158 |
| `sn_cl4_ecp` | 5 | `sp_pbe` | `def2-svp` | 0.18 | 0.125 |
| `solv_bpti_2k_c1` | 2163 | `gfn2_xtb` | `def2-svp` | 13.40 | 0.933 |
| `solv_bpti_2k_c1` | 2163 | `qmmm_pbe_xtb` | `def2-svp` | 13.98 | 0.944 |
| `solv_crambin_c1` | 1016 | `qmmm_b3lyp_xtb` | `def2-svp` | 5.13 | 0.383 |
| `solv_miniprotein_c1` | 626 | `gfn2_xtb` | `def2-svp` | 2.68 | 0.238 |
| `solv_miniprotein_c1` | 626 | `qmmm_b3lyp_xtb` | `def2-svp` | 2.65 | 0.246 |
| `solv_miniprotein_c1` | 626 | `qmmm_pbe_xtb` | `def2-svp` | 2.73 | 0.247 |
| `solv_ubiquitin_c1` | 1461 | `gfn2_xtb` | `def2-svp` | 5.96 | 0.395 |
| `twisted_c2h2fcl_c1` | 6 | `casscf_tzvp` | `def2-svp` | 0.50 | 0.212 |
| `uracil` | 12 | `grad_cam_b3lyp` | `def2-svp` | 1.02 | 0.251 |
| `uracil` | 12 | `sp_pbe` | `def2-svp` | 0.42 | 0.144 |
| `uracil` | 12 | `tda_pbe0` | `def2-svp` | 1.28 | 0.323 |
| `v_co6_an` | 13 | `sp_pbe` | `def2-svp` | 1.18 | 0.215 |
| `vo_h2o5_2p` | 17 | `sp_b3lyp` | `def2-svp` | 1.01 | 0.301 |
| `vo_h2o5_2p` | 17 | `sp_pbe` | `def2-svp` | 1.06 | 0.212 |
| `w_co6` | 13 | `grad_genecp_5d_pbe` | `def2-svp` | 2.37 | 0.315 |
| `w_co6` | 13 | `sp_genecp_5d_b3lyp` | `def2-svp` | 0.93 | 0.383 |
| `water_170` | 510 | `qmmm_pbe_xtb` | `def2-svp` | 1.70 | 0.279 |
| `water_24_etoh_c1` | 81 | `sp_pbe` | `def2-svp` | 4.20 | 0.825 |
| `water_334` | 1002 | `gfn2_xtb` | `def2-svp` | 7.91 | 0.361 |
| `water_334` | 1002 | `mlip_delta_xtb` | `def2-svp` | 0.48 | 0.097 |
| `water_334` | 1002 | `qmmm_pbe_xtb` | `def2-svp` | 8.00 | 0.485 |
| `water_36` | 108 | `mlip_delta_xtb` | `def2-svp` | 0.45 | 0.095 |
| `water_36` | 108 | `rijcosx_b3lyp` | `def2-svp` | 34.00 | 1.405 |
| `water_36` | 108 | `sp_pbe` | `def2-svp` | 13.52 | 1.251 |
| `zddp_me` | 27 | `sp_b3lyp` | `def2-svp` | 3.43 | 0.757 |
| `zddp_me` | 27 | `sp_pbe` | `def2-svp` | 1.95 | 0.343 |

</details>
