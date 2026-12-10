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
- **Converged:** 425 / 425
- **Cumulative compute wall time:** 863.9 s
- **Median per-cell wall time:** 0.38 s
- **Maximum peak RSS across all cells:** 2330.7 MB

## Pure and Hybrid DFT (Medium to Large Molecules)

| Molecule | Atoms | Calculation | Basis | Wall Time (s) | Peak RSS (MB) |
| --- | ---: | --- | --- | ---: | ---: |
| `water_36` | 108 | `sp_pbe` | `def2-svp` | 13.52 | 1281.1 |
| `water_36` | 108 | `rijcosx_b3lyp` | `def2-svp` | 34.00 | 1439.0 |
| `pd_phosphane_c1` | 70 | `sp_pbe` | `def2-svp` | 22.80 | 1030.3 |
| `co_porphyrin_c1` | 43 | `sp_pbe` | `def2-svp` | 17.87 | 632.1 |
| `coronene` | 36 | `sp_pbe` | `def2-svp` | 3.89 | 363.8 |
| `coronene` | 36 | `sp_pbe_tzvp` | `def2-svp` | 73.84 | 1033.5 |
| `coronene` | 36 | `rijcosx_b3lyp` | `def2-svp` | 10.73 | 528.8 |
| `ala4_12h2o_c1` | 79 | `sp_pbe` | `def2-svp` | 10.17 | 937.2 |
| `ibuprofen_c1` | 33 | `sp_pbe_tzvp` | `def2-svp` | 7.72 | 693.1 |
| `s_4_f_mandelate_et_c1` | 25 | `sp_pbe0_tzvp` | `def2-svp` | 6.21 | 1464.2 |
| `s_2_fluoropropanal_c1` | 10 | `rijcosx_b3lyp_qzvp` | `def2-svp` | 8.45 | 491.5 |
| `l_tryptophan` | 27 | `cpcm_pbe_d3bj` | `def2-svp` | 10.62 | 786.9 |
| `zddp_me` | 27 | `sp_b3lyp` | `def2-svp` | 3.43 | 774.8 |

## Geometry Optimization, Transition States, Gradients, and Analytic Frequencies

| Molecule | Atoms | Calculation | Basis | Wall Time (s) | Peak RSS (MB) |
| --- | ---: | --- | --- | ---: | ---: |
| `s_2_ph_propanoic_c1` | 21 | `opt_freq_b3lyp` | `sto-3g` | 26.28 | 1308.3 |
| `malonaldehyde` | 9 | `ts_freq_b3lyp` | `def2-svp` | 11.78 | 631.4 |
| `caffeine` | 24 | `grad_pbe0_d3bj` | `def2-svp` | 2.70 | 525.6 |
| `s_2_chloropropanoic_c1` | 11 | `cpcm_grad_b3lyp` | `def2-svp` | 0.80 | 364.5 |
| `s_2_fluoropropanal_c1` | 10 | `grad_pbe0_tzvp` | `def2-svp` | 0.72 | 279.9 |

## Correlated Wavefunctions and Quantum Monte Carlo

| Molecule | Atoms | Calculation | Basis | Wall Time (s) | Peak RSS (MB) |
| --- | ---: | --- | --- | ---: | ---: |
| `c6h6` | 12 | `ccsd_t` | `def2-svp` | 28.36 | 962.9 |
| `s_2_f_butanol_c1` | 15 | `ccsd_t` | `6-31g` | 6.11 | 526.0 |
| `l_ala_val_dipep_c1` | 29 | `dlpno_ccsdt` | `sto-3g` | 17.93 | 1034.6 |
| `chfcl_oh_c1` | 6 | `dlpno_ccsdt` | `def2-svp` | 4.16 | 385.6 |
| `s_2_f_3_mefuran_c1` | 12 | `eom_ccsd` | `6-31g` | 14.97 | 1525.0 |
| `h2n_no_c1` | 5 | `eom_ccsd` | `def2-svp` | 1.62 | 395.2 |
| `s_2_f_butyl_rad_c1` | 13 | `uccsd` | `6-31g` | 5.21 | 542.3 |
| `chf_oh_rad_c1` | 5 | `uccsd` | `def2-svp` | 1.83 | 263.3 |
| `ibuprofen_c1` | 33 | `mp2_tzvp` | `def2-svp` | 16.15 | 2330.7 |
| `coronene` | 36 | `mp2` | `def2-svp` | 8.83 | 1858.6 |
| `s_4_f_mandelate_et_c1` | 25 | `mp2_tzvp` | `def2-svp` | 9.48 | 1739.3 |
| `aspirin` | 21 | `mp2_tzvp` | `def2-svp` | 5.43 | 1449.4 |
| `chf_noh_c1` | 6 | `adc2_tzvp` | `def2-svp` | 20.65 | 890.5 |
| `s_2_f_ethanol_c1` | 9 | `afqmc_prod` | `sto-3g` | 6.32 | 151.3 |
| `bh_nh2_rad_c1` | 5 | `dmc_fn` | `cc-pvdz` | 9.24 | 84.3 |

## Excited States, Nonlinear Response, Relativistic, and Spectroscopy

| Molecule | Atoms | Calculation | Basis | Wall Time (s) | Peak RSS (MB) |
| --- | ---: | --- | --- | ---: | ---: |
| `p_nitroaniline` | 16 | `nlr_shg_pbe` | `6-31g` | 9.73 | 468.8 |
| `s_2_fluoropropanal_c1` | 10 | `rttddft_b3lyp` | `def2-svp` | 4.05 | 140.9 |
| `chf_cho_rad_c1` | 6 | `td_uks_b3lyp` | `def2-svp` | 0.78 | 224.4 |
| `chf_cn_oh_c1` | 7 | `nmr_pbe0` | `def2-svp` | 0.34 | 146.1 |
| `chcl_nh2_rad_c1` | 6 | `epr_g_hyperfine` | `def2-svp` | 0.73 | 105.0 |
| `as_f_cl_br_c1` | 4 | `dcb_4c` | `sto-3g` | 2.68 | 283.3 |

## Periodic Solids and Supercells

| Molecule | Atoms | Calculation | Basis | Wall Time (s) | Peak RSS (MB) |
| --- | ---: | --- | --- | ---: | ---: |
| `si32_p1_supercell` | 32 | `pbc_pw_pbe_stress` | `sto-3g` | 25.10 | 92.8 |
| `lif16_p1_supercell` | 16 | `pbc_pw_pbe_stress` | `sto-3g` | 12.37 | 112.3 |
| `si16_p1_supercell` | 16 | `pbc_pw_pbe_stress` | `sto-3g` | 11.46 | 108.6 |
| `alp16_p1_supercell` | 16 | `pbc_gw_bse` | `sto-3g` | 9.31 | 1299.6 |
| `lif_p1_distorted` | 4 | `pbc_pw_pbe_stress` | `sto-3g` | 0.60 | 62.0 |
| `alp_p1_distorted` | 4 | `pbc_gw_bse` | `sto-3g` | 0.13 | 116.2 |

## Proteins and Large Biomolecular Systems (GFN2-xTB and QM/MM)

| Molecule | Atoms | Calculation | Basis | Wall Time (s) | Peak RSS (MB) |
| --- | ---: | --- | --- | ---: | ---: |
| `solv_bpti_2k_c1` | 2163 | `gfn2_xtb` | `def2-svp` | 13.40 | 955.1 |
| `solv_bpti_2k_c1` | 2163 | `qmmm_pbe_xtb` | `def2-svp` | 13.98 | 966.8 |
| `solv_ubiquitin_c1` | 1461 | `gfn2_xtb` | `def2-svp` | 5.96 | 404.2 |
| `solv_crambin_c1` | 1016 | `qmmm_b3lyp_xtb` | `def2-svp` | 5.13 | 392.7 |
| `solv_miniprotein_c1` | 626 | `gfn2_xtb` | `def2-svp` | 2.68 | 244.2 |
| `solv_miniprotein_c1` | 626 | `qmmm_b3lyp_xtb` | `def2-svp` | 2.65 | 251.4 |
| `prot_ligand_460_c1` | 543 | `gfn2_xtb` | `def2-svp` | 1.92 | 240.7 |
| `helix_bundle_310_c1` | 348 | `qmmm_b3lyp_tzvp_xtb` | `def2-svp` | 1.40 | 332.5 |
| `mg_kinase_solv_c1` | 292 | `qmmm_b3lyp_tzvp_xtb` | `def2-svp` | 1.58 | 450.6 |
| `water_334` | 1002 | `gfn2_xtb` | `def2-svp` | 7.91 | 369.4 |
| `alkane_c340` | 1022 | `gfn2_xtb` | `def2-svp` | 0.61 | 233.8 |

## Full Matrix Results

<details>
<summary>All 425 benchmark cells (click to expand)</summary>

| Molecule | Atoms | Calculation | Basis | Wall Time (s) | Peak RSS (MB) |
| --- | ---: | --- | --- | ---: | ---: |
| `acetaldehyde` | 7 | `td_opt_b3lyp` | `def2-svp` | 5.12 | 359.8 |
| `acetonitrile_105_c1` | 630 | `gfn2_xtb` | `def2-svp` | 4.71 | 278.6 |
| `acetonitrile_105_c1` | 630 | `qmmm_pbe_xtb` | `def2-svp` | 4.86 | 306.4 |
| `adamantane` | 26 | `sp_pbe` | `def2-svp` | 1.36 | 244.8 |
| `agcl_ecp` | 2 | `grad_ecp_lanl2dz_pbe` | `lanl2dz` | 0.11 | 119.7 |
| `ala4_12h2o_c1` | 79 | `sp_pbe` | `def2-svp` | 10.17 | 937.2 |
| `ala5_30h2o_c1` | 143 | `gfn2_xtb` | `def2-svp` | 0.13 | 75.4 |
| `ala6_24h2o_c1` | 135 | `gfn2_xtb` | `def2-svp` | 0.12 | 75.0 |
| `ala7_45h2o_c1` | 208 | `gfn2_xtb` | `def2-svp` | 0.24 | 92.5 |
| `ala_val_phe_leu_tyr` | 89 | `gfn2_xtb` | `def2-svp` | 0.13 | 63.2 |
| `alh3_p1_sc` | 4 | `pbc_anharm_sscha` | `sto-3g` | 0.04 | 60.1 |
| `alh3_p1_sc` | 4 | `pbc_epw_tc` | `sto-3g` | 0.03 | 80.9 |
| `alkane_c340` | 1022 | `gfn2_xtb` | `def2-svp` | 0.61 | 233.8 |
| `aln_p1_polar` | 4 | `pbc_dftu_lr` | `sto-3g` | 1.33 | 216.6 |
| `aln_p1_polar` | 4 | `pbc_gipaw_nmr_efg` | `sto-3g` | 0.08 | 78.5 |
| `aln_p1_polar` | 4 | `pbc_ncmag_mae_dmi` | `sto-3g` | 0.05 | 61.0 |
| `aln_p1_polar` | 4 | `pbc_wannier_mlwf` | `sto-3g` | 0.14 | 93.2 |
| `alp16_p1_supercell` | 16 | `pbc_gw_bse` | `sto-3g` | 9.31 | 1299.6 |
| `alp_p1_distorted` | 4 | `mlip_aimd_pbe` | `sto-3g` | 1.58 | 109.5 |
| `alp_p1_distorted` | 4 | `pbc_gw_bse` | `sto-3g` | 0.13 | 116.2 |
| `alpha_helix_14mer_c1` | 185 | `gfn2_xtb` | `def2-svp` | 0.33 | 95.9 |
| `anthracene` | 24 | `mp2` | `def2-svp` | 1.44 | 709.1 |
| `anthracene` | 24 | `sp_b3lyp` | `def2-svp` | 1.35 | 500.8 |
| `anthracene` | 24 | `sp_hf` | `def2-svp` | 0.80 | 438.9 |
| `anthracene` | 24 | `sp_pbe` | `def2-svp` | 1.29 | 264.1 |
| `anthracene_cat` | 24 | `sp_b3lyp` | `def2-svp` | 2.66 | 532.5 |
| `anthracene_cat` | 24 | `sp_pbe` | `def2-svp` | 1.91 | 282.3 |
| `as_f_cl_br_c1` | 4 | `dcb_4c` | `sto-3g` | 2.68 | 283.3 |
| `as_f_cl_br_c1` | 4 | `x2c_b3lyp_tzvp` | `sto-3g` | 0.65 | 277.2 |
| `aspirin` | 21 | `grad_b3lyp` | `def2-svp` | 2.04 | 484.3 |
| `aspirin` | 21 | `grad_pbe` | `def2-svp` | 2.17 | 288.0 |
| `aspirin` | 21 | `mp2` | `def2-svp` | 1.10 | 594.6 |
| `aspirin` | 21 | `mp2_tzvp` | `def2-svp` | 5.43 | 1449.4 |
| `aspirin` | 21 | `sp_b3lyp` | `def2-svp` | 1.11 | 429.4 |
| `aspirin` | 21 | `sp_hf` | `def2-svp` | 0.65 | 372.2 |
| `aspirin` | 21 | `sp_pbe` | `def2-svp` | 1.24 | 244.8 |
| `aspirin` | 21 | `sp_r2scan` | `def2-svp` | 1.69 | 264.6 |
| `au_cl_co` | 4 | `g16_wrapper_genecp_5d` | `def2-svp` | 0.15 | 129.6 |
| `au_cl_co` | 4 | `grad_genecp_5d_pbe` | `def2-svp` | 0.32 | 166.9 |
| `au_cl_co` | 4 | `sp_genecp_5d_b3lyp` | `def2-svp` | 0.16 | 131.8 |
| `au_cl_ph2me_c1` | 9 | `x2c_b3lyp` | `def2-svp` | 0.27 | 183.8 |
| `azulene` | 18 | `sp_b3lyp` | `def2-svp` | 0.64 | 295.7 |
| `azulene` | 18 | `sp_pbe` | `def2-svp` | 0.81 | 192.3 |
| `b12h12_2m` | 24 | `sp_b3lyp` | `def2-svp` | 1.26 | 496.0 |
| `b12h12_2m` | 24 | `sp_pbe` | `def2-svp` | 1.62 | 258.8 |
| `b20_cluster` | 20 | `gfn2_xtb` | `def2-svp` | 0.03 | 60.3 |
| `b20_cluster` | 20 | `sp_pbe` | `def2-svp` | 2.16 | 289.1 |
| `beo_p1_quad` | 4 | `pbc_anharm_sscha` | `sto-3g` | 0.04 | 58.3 |
| `beo_p1_quad` | 4 | `pbc_eels_sq_gr` | `sto-3g` | 0.05 | 78.3 |
| `beo_p1_quad` | 4 | `pbc_gipaw_nmr_efg` | `sto-3g` | 0.04 | 68.5 |
| `bh_nh2_rad_c1` | 5 | `afqmc_rhf` | `cc-pvdz` | 1.73 | 122.4 |
| `bh_nh2_rad_c1` | 5 | `dmc_fn` | `cc-pvdz` | 9.24 | 84.3 |
| `bicyclo111pentane` | 13 | `qtaim_elf_nci` | `def2-svp` | 2.44 | 135.9 |
| `binol_c1` | 36 | `sp_pbe` | `def2-svp` | 5.02 | 369.3 |
| `bn_p1_polar` | 4 | `pbc_berry_born_piezo` | `sto-3g` | 0.79 | 109.0 |
| `bn_p1_polar` | 4 | `pbc_eels_sq_gr` | `sto-3g` | 0.06 | 80.8 |
| `bn_p1_polar` | 4 | `pbc_epw_tc` | `sto-3g` | 0.04 | 81.0 |
| `bn_p1_polar` | 4 | `pbc_ncmag_mae_dmi` | `sto-3g` | 0.09 | 60.6 |
| `bn_p1_polar` | 4 | `pbc_topo_chern_z2` | `sto-3g` | 0.01 | 58.8 |
| `bn_p1_polar` | 4 | `pbc_wannier_mlwf` | `sto-3g` | 0.05 | 80.8 |
| `bp_p1_distorted` | 4 | `pbc_anharm_sscha` | `sto-3g` | 0.03 | 59.8 |
| `bp_p1_distorted` | 4 | `pbc_epw_tc` | `sto-3g` | 0.07 | 93.5 |
| `bp_p1_distorted` | 4 | `pbc_gipaw_nmr_efg` | `sto-3g` | 0.06 | 78.5 |
| `c2` | 2 | `sp_b3lyp` | `def2-svp` | 0.02 | 72.8 |
| `c2` | 2 | `sp_pbe` | `def2-svp` | 0.03 | 71.1 |
| `c2h4` | 6 | `ccsd` | `def2-svp` | 0.14 | 118.9 |
| `c2h4` | 6 | `ccsd_t` | `def2-svp` | 0.18 | 122.2 |
| `c2h4` | 6 | `mp2` | `def2-svp` | 0.05 | 74.2 |
| `c2h4_f2` | 8 | `sp_b3lyp` | `def2-svp` | 0.09 | 105.5 |
| `c2h4_f2` | 8 | `sp_pbe` | `def2-svp` | 0.11 | 98.7 |
| `c60` | 60 | `gfn2_xtb` | `def2-svp` | 0.07 | 64.0 |
| `c60_coronene` | 96 | `gfn2_xtb` | `def2-svp` | 0.17 | 79.1 |
| `c6h6` | 12 | `ccsd` | `def2-svp` | 7.43 | 975.4 |
| `c6h6` | 12 | `ccsd_t` | `def2-svp` | 28.36 | 962.9 |
| `c6h6` | 12 | `grad_b3lyp` | `def2-svp` | 0.48 | 180.6 |
| `c6h6` | 12 | `grad_pbe` | `def2-svp` | 0.54 | 158.2 |
| `c6h6` | 12 | `mp2` | `def2-svp` | 0.16 | 151.3 |
| `c6h6` | 12 | `rijcosx_b3lyp` | `def2-svp` | 0.56 | 143.8 |
| `c6h6` | 12 | `rijcosx_b3lyp_tzvp` | `def2-svp` | 2.58 | 226.1 |
| `c6h6` | 12 | `rijcosx_pbe0_tzvp` | `def2-svp` | 2.89 | 231.3 |
| `c6h6` | 12 | `sp_b3lyp` | `def2-svp` | 0.24 | 163.3 |
| `c6h6` | 12 | `sp_hf` | `def2-svp` | 0.22 | 116.1 |
| `c6h6` | 12 | `sp_pbe` | `def2-svp` | 0.32 | 114.5 |
| `c6h6` | 12 | `sp_r2scan` | `def2-svp` | 0.38 | 147.3 |
| `c6h6_h2o_c1` | 15 | `ets_nocv_pbe` | `def2-svp` | 1.95 | 226.4 |
| `c6h6_h2o_c1` | 15 | `sapt0` | `def2-svp` | 2.18 | 632.0 |
| `caffeine` | 24 | `cpcm_pbe0` | `def2-svp` | 1.95 | 932.1 |
| `caffeine` | 24 | `grad_pbe0_d3bj` | `def2-svp` | 2.70 | 525.6 |
| `cdcl2_ecp` | 3 | `grad_ecp_sdd_pbe` | `sdd` | 0.21 | 158.3 |
| `ch2nh2_ci` | 6 | `fssh_ci` | `def2-svp` | 0.29 | 160.2 |
| `ch4_cat` | 5 | `sp_b3lyp` | `def2-svp` | 0.05 | 79.7 |
| `ch4_cat` | 5 | `sp_pbe` | `def2-svp` | 0.05 | 79.8 |
| `chcl_nh2_rad_c1` | 6 | `epr_g_hyperfine` | `def2-svp` | 0.73 | 105.0 |
| `chf_cho_rad_c1` | 6 | `td_uks_b3lyp` | `def2-svp` | 0.78 | 224.4 |
| `chf_cn_oh_c1` | 7 | `nmr_pbe0` | `def2-svp` | 0.34 | 146.1 |
| `chf_noh_c1` | 6 | `adc2_tzvp` | `def2-svp` | 20.65 | 890.5 |
| `chf_noh_c1` | 6 | `eom_ccsd` | `def2-svp` | 4.80 | 712.9 |
| `chf_oh_rad_c1` | 5 | `sp_b3lyp_tzvp` | `def2-svp` | 0.18 | 133.7 |
| `chf_oh_rad_c1` | 5 | `uccsd` | `def2-svp` | 1.83 | 263.3 |
| `chf_oh_rad_c1` | 5 | `ump2` | `def2-svp` | 0.08 | 81.6 |
| `chfcl_oh_c1` | 6 | `ccsd_t` | `def2-svp` | 4.31 | 387.0 |
| `chfcl_oh_c1` | 6 | `dlpno_ccsdt` | `def2-svp` | 4.16 | 385.6 |
| `cholesterol` | 74 | `gfn2_xtb` | `def2-svp` | 0.06 | 61.2 |
| `clf_nh3` | 6 | `ets_nocv_pbe` | `def2-svp` | 0.25 | 103.4 |
| `clf_nh3` | 6 | `sapt2p3` | `def2-svp` | 1.37 | 133.0 |
| `co_nh3_6_3p` | 25 | `sp_pbe` | `def2-svp` | 1.44 | 245.8 |
| `co_porphyrin_c1` | 43 | `sp_pbe` | `def2-svp` | 17.87 | 632.1 |
| `coronene` | 36 | `gfn2_xtb` | `def2-svp` | 0.03 | 60.8 |
| `coronene` | 36 | `mp2` | `def2-svp` | 8.83 | 1858.6 |
| `coronene` | 36 | `rijcosx_b3lyp` | `def2-svp` | 10.73 | 528.8 |
| `coronene` | 36 | `sp_pbe` | `def2-svp` | 3.89 | 363.8 |
| `coronene` | 36 | `sp_pbe_tzvp` | `def2-svp` | 73.84 | 1033.5 |
| `coronene_dimer` | 72 | `gfn2_xtb` | `def2-svp` | 0.09 | 63.5 |
| `cr2` | 2 | `sp_b3lyp` | `def2-svp` | 0.15 | 117.2 |
| `cr2` | 2 | `sp_pbe` | `def2-svp` | 0.69 | 104.5 |
| `cr_h2o6_3p` | 19 | `sp_pbe` | `def2-svp` | 0.96 | 214.3 |
| `cucl4_2m` | 5 | `sp_b3lyp` | `def2-svp` | 0.34 | 174.2 |
| `cucl4_2m` | 5 | `sp_pbe` | `def2-svp` | 0.36 | 148.9 |
| `da_chiral_ts` | 21 | `grad_b3lyp` | `def2-svp` | 1.51 | 371.5 |
| `erythromycin_frag_c1` | 61 | `sp_pbe` | `def2-svp` | 6.75 | 717.9 |
| `ethanol` | 9 | `opt_freq_pbe` | `def2-svp` | 3.86 | 365.8 |
| `ethanol_80_c1` | 720 | `gfn2_xtb` | `def2-svp` | 2.47 | 242.3 |
| `ethanol_80_c1` | 720 | `qmmm_pbe_xtb` | `def2-svp` | 3.10 | 374.8 |
| `fe2s2_sh4_2m` | 12 | `sp_b3lyp` | `def2-svp` | 4.46 | 420.3 |
| `fe2s2_sh4_2m` | 12 | `sp_pbe` | `def2-svp` | 3.06 | 242.8 |
| `fe_h2o6_2p` | 19 | `sp_b3lyp` | `def2-svp` | 7.27 | 323.3 |
| `fe_h2o6_2p` | 19 | `sp_pbe` | `def2-svp` | 1.89 | 228.6 |
| `fe_his_cys_h2o_c1` | 22 | `sp_b3lyp` | `def2-svp` | 6.39 | 530.7 |
| `ferrocene` | 21 | `sp_b3lyp` | `def2-svp` | 1.44 | 465.3 |
| `formic_h2o_c1` | 8 | `fsapt0` | `def2-svp` | 0.46 | 175.8 |
| `glycine_4h2o_c1` | 22 | `sp_b3lyp` | `def2-svp` | 0.72 | 314.9 |
| `h2` | 2 | `qmmm_pol` | `def2-svp` | 0.01 | 60.6 |
| `h2_stretched` | 2 | `afqmc_multidet` | `cc-pvdz` | 0.28 | 62.2 |
| `h2c_si_hf_c1` | 6 | `cas_dmrg` | `def2-svp` | 0.35 | 97.7 |
| `h2c_si_hf_c1` | 6 | `xms_caspt2` | `def2-svp` | 1.09 | 166.4 |
| `h2n_no_c1` | 5 | `adc2` | `def2-svp` | 0.80 | 152.0 |
| `h2n_no_c1` | 5 | `eom_ccsd` | `def2-svp` | 1.62 | 395.2 |
| `h2o` | 3 | `ad_basis` | `def2-svp` | 0.19 | 81.3 |
| `h2o` | 3 | `ad_field_polar` | `def2-svp` | 0.20 | 73.7 |
| `h2o` | 3 | `adc2` | `def2-svp` | 0.09 | 71.6 |
| `h2o` | 3 | `aimd_nve` | `def2-svp` | 0.09 | 67.8 |
| `h2o` | 3 | `aimd_nvt` | `def2-svp` | 0.19 | 74.2 |
| `h2o` | 3 | `aims_ci` | `def2-svp` | 0.02 | 71.4 |
| `h2o` | 3 | `cas_dmrg` | `def2-svp` | 0.08 | 64.5 |
| `h2o` | 3 | `cas_shci` | `def2-svp` | 0.09 | 65.5 |
| `h2o` | 3 | `casscf` | `def2-svp` | 0.09 | 64.7 |
| `h2o` | 3 | `ccsd` | `def2-svp` | 0.04 | 67.2 |
| `h2o` | 3 | `ccsd_t` | `def2-svp` | 0.04 | 67.6 |
| `h2o` | 3 | `cosmo_rs_pbe` | `def2-svp` | 0.05 | 71.3 |
| `h2o` | 3 | `cvs_rixs` | `def2-svp` | 0.10 | 71.9 |
| `h2o` | 3 | `cvs_xas` | `def2-svp` | 0.04 | 73.7 |
| `h2o` | 3 | `dcb_breit_4c` | `def2-svp` | 1.25 | 182.6 |
| `h2o` | 3 | `dcg_4c` | `def2-svp` | 0.50 | 179.3 |
| `h2o` | 3 | `ddcosmo_b3lyp` | `def2-svp` | 0.03 | 76.4 |
| `h2o` | 3 | `diel_b3lyp` | `def2-svp` | 0.25 | 131.6 |
| `h2o` | 3 | `dipole_b3lyp` | `def2-svp` | 0.02 | 70.7 |
| `h2o` | 3 | `dlpno_ccsdt` | `def2-svp` | 0.04 | 68.0 |
| `h2o` | 3 | `eom_ccsd` | `def2-svp` | 0.08 | 73.7 |
| `h2o` | 3 | `eom_ea_ccsd` | `def2-svp` | 0.07 | 70.7 |
| `h2o` | 3 | `eom_ip_ccsd` | `def2-svp` | 0.07 | 68.0 |
| `h2o` | 3 | `freq_b3lyp` | `def2-svp` | 0.15 | 149.5 |
| `h2o` | 3 | `freq_cam_b3lyp` | `def2-svp` | 0.22 | 159.5 |
| `h2o` | 3 | `freq_hf` | `def2-svp` | 0.04 | 86.7 |
| `h2o` | 3 | `freq_mp2` | `def2-svp` | 0.12 | 111.5 |
| `h2o` | 3 | `freq_pbe` | `def2-svp` | 0.16 | 146.8 |
| `h2o` | 3 | `g16_wrapper_opt_freq` | `def2-svp` | 0.41 | 165.8 |
| `h2o` | 3 | `gcdft_pbe` | `def2-svp` | 0.04 | 67.0 |
| `h2o` | 3 | `grad_b2plyp` | `def2-svp` | 0.17 | 124.8 |
| `h2o` | 3 | `grad_b3lyp` | `def2-svp` | 0.04 | 77.5 |
| `h2o` | 3 | `grad_cc_pvqz_pbe` | `def2-svp` | 0.28 | 136.0 |
| `h2o` | 3 | `grad_ccsd` | `def2-svp` | 0.09 | 69.0 |
| `h2o` | 3 | `grad_def2_qzvp_pbe` | `def2-svp` | 0.18 | 128.4 |
| `h2o` | 3 | `grad_m062x` | `def2-svp` | 0.14 | 81.5 |
| `h2o` | 3 | `grad_pbe` | `def2-svp` | 0.04 | 78.0 |
| `h2o` | 3 | `grad_pople_3df3pd_cart_pbe` | `def2-svp` | 0.12 | 104.1 |
| `h2o` | 3 | `grad_pople_3df3pd_pbe` | `def2-svp` | 0.11 | 96.5 |
| `h2o` | 3 | `grad_pople_cart_pbe` | `def2-svp` | 0.06 | 82.3 |
| `h2o` | 3 | `grad_wb97xd` | `def2-svp` | 0.06 | 79.5 |
| `h2o` | 3 | `instanton_pbe` | `def2-svp` | 0.03 | 70.6 |
| `h2o` | 3 | `lo_ibo` | `def2-svp` | 0.03 | 72.1 |
| `h2o` | 3 | `mlip_aimd_pbe` | `def2-svp` | 0.31 | 77.5 |
| `h2o` | 3 | `mlxc_exhf` | `def2-svp` | 0.69 | 91.0 |
| `h2o` | 3 | `mode_track_pbe` | `def2-svp` | 0.10 | 78.3 |
| `h2o` | 3 | `mp2` | `def2-svp` | 0.06 | 67.4 |
| `h2o` | 3 | `nbo_b3lyp` | `def2-svp` | 0.03 | 71.7 |
| `h2o` | 3 | `neb_pbe` | `def2-svp` | 0.36 | 83.0 |
| `h2o` | 3 | `neo_dft` | `def2-svp` | 0.03 | 62.9 |
| `h2o` | 3 | `nmr_b3lyp` | `def2-svp` | 0.04 | 78.6 |
| `h2o` | 3 | `nmr_pcm_b3lyp` | `def2-svp` | 0.05 | 86.9 |
| `h2o` | 3 | `opt_ase_pbe` | `def2-svp` | 0.70 | 124.6 |
| `h2o` | 3 | `opt_b3lyp` | `def2-svp` | 0.12 | 87.0 |
| `h2o` | 3 | `opt_freq_b3lyp` | `def2-svp` | 0.27 | 155.9 |
| `h2o` | 3 | `opt_freq_pbe` | `def2-svp` | 0.30 | 154.9 |
| `h2o` | 3 | `opt_freq_pcm_b3lyp` | `def2-svp` | 0.42 | 176.4 |
| `h2o` | 3 | `opt_freq_r2scan` | `def2-svp` | 0.49 | 178.8 |
| `h2o` | 3 | `opt_mp2` | `def2-svp` | 0.72 | 116.1 |
| `h2o` | 3 | `pcm_b3lyp` | `def2-svp` | 0.03 | 80.6 |
| `h2o` | 3 | `pcm_freq_b3lyp` | `def2-svp` | 0.23 | 167.8 |
| `h2o` | 3 | `pcm_grad_b3lyp` | `def2-svp` | 0.05 | 88.9 |
| `h2o` | 3 | `pcm_tddft_b3lyp` | `def2-svp` | 0.10 | 107.5 |
| `h2o` | 3 | `polar_b3lyp` | `def2-svp` | 0.15 | 149.6 |
| `h2o` | 3 | `polar_hf` | `def2-svp` | 0.04 | 87.0 |
| `h2o` | 3 | `polar_td_daug_b3lyp` | `def2-svp` | 0.90 | 291.2 |
| `h2o` | 3 | `pop_ext_b3lyp` | `def2-svp` | 0.03 | 73.6 |
| `h2o` | 3 | `pop_full_b3lyp` | `def2-svp` | 0.04 | 72.9 |
| `h2o` | 3 | `qcschema_roundtrip` | `def2-svp` | 0.06 | 71.5 |
| `h2o` | 3 | `rism3d_pbe` | `def2-svp` | 0.04 | 72.5 |
| `h2o` | 3 | `roa_b3lyp` | `def2-svp` | 0.03 | 72.6 |
| `h2o` | 3 | `rttddft_ehrenfest` | `def2-svp` | 0.17 | 73.7 |
| `h2o` | 3 | `scan_b3lyp` | `def2-svp` | 0.60 | 96.4 |
| `h2o` | 3 | `soc_somf` | `def2-svp` | 0.06 | 64.6 |
| `h2o` | 3 | `sp_b3lyp` | `def2-svp` | 0.03 | 72.2 |
| `h2o` | 3 | `sp_b3lyp_d3bj` | `def2-svp` | 0.02 | 71.3 |
| `h2o` | 3 | `sp_b3lyp_diffuse` | `def2-svp` | 0.04 | 81.7 |
| `h2o` | 3 | `sp_hf` | `def2-svp` | 0.04 | 63.5 |
| `h2o` | 3 | `sp_m062x` | `def2-svp` | 0.05 | 73.7 |
| `h2o` | 3 | `sp_pbe` | `def2-svp` | 0.04 | 71.2 |
| `h2o` | 3 | `sp_pbe_qzvp` | `def2-svp` | 0.11 | 108.7 |
| `h2o` | 3 | `sp_r2scan` | `def2-svp` | 0.04 | 73.6 |
| `h2o` | 3 | `sp_r2scan_d3bj` | `def2-svp` | 0.03 | 73.4 |
| `h2o` | 3 | `stab_hf` | `def2-svp` | 0.02 | 64.0 |
| `h2o` | 3 | `stab_opt_b3lyp` | `def2-svp` | 0.06 | 124.0 |
| `h2o` | 3 | `sym_b3lyp` | `def2-svp` | 0.03 | 66.6 |
| `h2o` | 3 | `td_grad_b3lyp` | `def2-svp` | 0.08 | 125.8 |
| `h2o` | 3 | `td_hess_b3lyp` | `def2-svp` | 0.31 | 135.0 |
| `h2o` | 3 | `td_opt_b3lyp` | `def2-svp` | 1.70 | 274.7 |
| `h2o` | 3 | `tddft_cam_b3lyp` | `def2-svp` | 0.09 | 110.5 |
| `h2o` | 3 | `tddft_pbe0` | `def2-svp` | 0.07 | 99.1 |
| `h2o` | 3 | `trexio_roundtrip` | `def2-svp` | 0.03 | 71.1 |
| `h2o` | 3 | `vcd_b3lyp` | `def2-svp` | 0.03 | 72.9 |
| `h2o` | 3 | `vibronic_fc` | `def2-svp` | 0.04 | 86.8 |
| `h2o` | 3 | `vpt2_anharm_b3lyp` | `def2-svp` | 0.41 | 157.9 |
| `h2o` | 3 | `vscf_vci` | `def2-svp` | 0.17 | 146.9 |
| `h2o` | 3 | `xms_caspt2` | `def2-svp` | 0.03 | 70.4 |
| `h2o2_skew_c1` | 4 | `ccsd_aug_dz` | `def2-svp` | 0.75 | 187.4 |
| `h2o2_skew_c1` | 4 | `mp2_qzvp` | `def2-svp` | 0.16 | 157.4 |
| `h2o2_skew_c1` | 4 | `nlr_shg_pbe` | `def2-svp` | 0.51 | 183.3 |
| `h2o2_skew_c1` | 4 | `nlr_tpa_mcd_pbe` | `def2-svp` | 0.31 | 137.5 |
| `h2o2_skew_c1` | 4 | `rijcosx_b3lyp_qzvp` | `def2-svp` | 0.85 | 164.2 |
| `h2o2_skew_c1` | 4 | `rttddft_ehrenfest` | `def2-svp` | 0.40 | 93.6 |
| `h2o2_skew_c1` | 4 | `rttddft_pbe` | `def2-svp` | 0.30 | 80.3 |
| `h2o_h2s_c1` | 6 | `fsapt0` | `def2-svp` | 0.15 | 115.8 |
| `h2o_h2s_c1` | 6 | `sapt2p3` | `def2-svp` | 0.56 | 113.6 |
| `h2o_nh3_c1` | 7 | `almo_eda_pbe` | `def2-svp` | 0.22 | 94.7 |
| `h2o_nh3_c1` | 7 | `qtaim_elf_nci` | `def2-svp` | 0.65 | 89.4 |
| `h2o_nh3_c1` | 7 | `sapt0` | `def2-svp` | 0.15 | 114.3 |
| `h2o_nh3_c1` | 7 | `sapt2p3` | `def2-svp` | 0.54 | 111.5 |
| `h2o_stretched` | 3 | `sp_b3lyp` | `def2-svp` | 0.03 | 71.1 |
| `h2o_stretched` | 3 | `sp_pbe` | `def2-svp` | 0.07 | 71.9 |
| `h2o_tetramer` | 12 | `grad_pbe_d3bj` | `def2-svp` | 0.29 | 143.5 |
| `h2o_tetramer` | 12 | `pcm_pbe0` | `def2-svp` | 0.27 | 252.6 |
| `h2o_tetramer` | 12 | `sp_pbe` | `def2-svp` | 0.16 | 113.2 |
| `h2o_trimer_c1` | 9 | `almo_eda_pbe` | `def2-svp` | 0.31 | 108.8 |
| `h2o_trimer_c1` | 9 | `qtaim_elf_nci` | `def2-svp` | 0.85 | 105.0 |
| `h2s2_skew_c1` | 4 | `mp2_qzvp` | `def2-svp` | 0.27 | 214.2 |
| `h2s2_skew_c1` | 4 | `rijcosx_b3lyp_qzvp` | `def2-svp` | 1.46 | 196.6 |
| `h6_wire` | 6 | `negf_ballistic_iv` | `sto-3g` | 0.04 | 61.4 |
| `h_chain_pbc` | 4 | `pbc_dftu_lr` | `sto-3g` | 0.19 | 159.4 |
| `h_chain_pbc` | 4 | `pbc_dmet_dmft` | `sto-3g` | 0.05 | 77.1 |
| `h_chain_pbc` | 4 | `pbc_wannier_mlwf` | `sto-3g` | 0.02 | 77.3 |
| `hbr` | 2 | `dcb_4c` | `def2-svp` | 0.98 | 111.1 |
| `hbr` | 2 | `x2c_pce_prop` | `def2-svp` | 0.23 | 81.2 |
| `hcn_ts` | 3 | `irc_b3lyp` | `def2-svp` | 0.68 | 210.1 |
| `hcn_ts` | 3 | `ts_b3lyp` | `def2-svp` | 0.48 | 204.4 |
| `hcn_ts` | 3 | `ts_freq_b3lyp` | `def2-svp` | 0.63 | 245.3 |
| `hcooh_hf_dimer_c1` | 7 | `almo_eda_pbe` | `def2-svp` | 0.40 | 109.4 |
| `hcooh_hf_dimer_c1` | 7 | `sapt2p3` | `def2-svp` | 2.79 | 165.8 |
| `he2_dimer` | 2 | `cp_b3lyp` | `def2-svp` | 0.04 | 68.0 |
| `he2_dimer` | 2 | `cp_grad_mp2` | `def2-svp` | 0.27 | 67.0 |
| `he2_dimer` | 2 | `cp_mp2` | `def2-svp` | 0.07 | 64.5 |
| `he2_dimer` | 2 | `fmo_pbe` | `def2-svp` | 0.03 | 65.2 |
| `he2_dimer` | 2 | `oniom_pbe` | `def2-svp` | 0.01 | 63.0 |
| `he2_dimer` | 2 | `wf_in_dft` | `def2-svp` | 0.02 | 64.7 |
| `he_cubic` | 1 | `pbc_gto_scf` | `sto-3g` | 0.03 | 84.9 |
| `he_cubic` | 1 | `pbc_gw_bse` | `sto-3g` | 0.00 | 60.2 |
| `he_cubic` | 1 | `pbc_mp2` | `sto-3g` | 0.03 | 86.3 |
| `he_cubic` | 1 | `pbc_stress` | `sto-3g` | 0.98 | 123.0 |
| `he_cubic` | 1 | `pw_dfpt` | `sto-3g` | 0.63 | 124.1 |
| `helix_bundle_310_c1` | 348 | `qmmm_b3lyp_tzvp_xtb` | `def2-svp` | 1.40 | 332.5 |
| `hf_h2o_c1` | 5 | `mlip_aimd_pbe` | `def2-svp` | 0.78 | 93.0 |
| `hf_h2o_c1` | 5 | `tier2_bridge_rt` | `def2-svp` | 0.05 | 83.8 |
| `ibuprofen_c1` | 33 | `mp2_tzvp` | `def2-svp` | 16.15 | 2330.7 |
| `ibuprofen_c1` | 33 | `sp_pbe_tzvp` | `def2-svp` | 7.72 | 693.1 |
| `imidazole_formic_c1` | 14 | `almo_eda_pbe` | `def2-svp` | 1.64 | 225.5 |
| `imidazole_formic_c1` | 14 | `qtaim_elf_nci` | `def2-svp` | 2.63 | 155.1 |
| `imidazole_formic_c1` | 14 | `sapt0` | `def2-svp` | 2.57 | 686.2 |
| `incl3_ecp` | 4 | `grad_ecp_cep31g_pbe` | `cep-31g` | 0.27 | 135.6 |
| `ir_br_co_nh3_ph3_c1` | 12 | `sp_genecp_5d_b3lyp` | `def2-svp` | 1.06 | 256.7 |
| `ir_cl_co_nh3_ph3_c1` | 12 | `grad_b3lyp` | `def2-svp` | 0.99 | 316.9 |
| `ir_cl_co_nh3_ph3_c1` | 12 | `sp_b3lyp` | `def2-svp` | 0.57 | 233.7 |
| `l_ala_val_dipep_c1` | 29 | `dlpno_ccsdt` | `sto-3g` | 17.93 | 1034.6 |
| `l_tryptophan` | 27 | `cpcm_pbe_d3bj` | `def2-svp` | 10.62 | 786.9 |
| `l_tryptophan` | 27 | `rijcosx_b3lyp` | `def2-svp` | 5.73 | 308.5 |
| `li4h2_wire_c1` | 6 | `negf_ballistic_iv` | `sto-3g` | 0.05 | 65.0 |
| `li6_wire` | 6 | `negf_ballistic_iv` | `sto-3g` | 0.05 | 68.7 |
| `li_atom` | 1 | `afqmc_rhf` | `cc-pvdz` | 0.35 | 64.4 |
| `li_atom` | 1 | `dmc_fn` | `cc-pvdz` | 0.95 | 75.2 |
| `li_atom` | 1 | `vmc_sj` | `cc-pvdz` | 1.00 | 75.8 |
| `lif16_p1_supercell` | 16 | `pbc_pw_pbe_stress` | `sto-3g` | 12.37 | 112.3 |
| `lif_p1_distorted` | 4 | `mlip_aimd_pbe` | `sto-3g` | 0.80 | 87.6 |
| `lif_p1_distorted` | 4 | `pbc_gw_bse` | `sto-3g` | 0.02 | 72.5 |
| `lif_p1_distorted` | 4 | `pbc_pw_pbe_stress` | `sto-3g` | 0.60 | 62.0 |
| `lih_mol` | 2 | `afqmc_rhf` | `cc-pvdz` | 0.38 | 66.0 |
| `lih_mol` | 2 | `dmc_fn` | `cc-pvdz` | 1.38 | 76.0 |
| `lih_mol` | 2 | `vmc_sj` | `cc-pvdz` | 1.48 | 75.4 |
| `lih_p1_chain` | 4 | `pbc_berry_born_piezo` | `sto-3g` | 0.27 | 79.7 |
| `lih_p1_chain` | 4 | `pbc_gipaw_nmr_efg` | `sto-3g` | 0.01 | 61.5 |
| `lih_p1_chain` | 4 | `pbc_wannier_mlwf` | `sto-3g` | 0.02 | 71.4 |
| `lih_p1_chain` | 4 | `tier2_bridge_rt` | `sto-3g` | 0.06 | 80.5 |
| `malonaldehyde` | 9 | `ts_freq_b3lyp` | `def2-svp` | 11.78 | 631.4 |
| `meoh_100_c1` | 600 | `gfn2_xtb` | `def2-svp` | 1.51 | 216.6 |
| `meoh_100_c1` | 600 | `pm7_sp` | `def2-svp` | 4.52 | 538.5 |
| `meoh_100_c1` | 600 | `qmmm_pbe_xtb` | `def2-svp` | 1.78 | 225.1 |
| `mg_kinase_solv_c1` | 292 | `qmmm_b3lyp_tzvp_xtb` | `def2-svp` | 1.58 | 450.6 |
| `mgo_p1_distorted` | 4 | `pbc_dftu_lr` | `sto-3g` | 1.34 | 215.6 |
| `mgo_p1_distorted` | 4 | `pbc_dmet_dmft` | `sto-3g` | 0.17 | 89.6 |
| `mgo_p1_distorted` | 4 | `pbc_ncmag_mae_dmi` | `sto-3g` | 0.07 | 60.4 |
| `mn2_co10` | 22 | `sp_pbe` | `def2-svp` | 4.27 | 379.2 |
| `mno4_an` | 5 | `sp_b3lyp` | `def2-svp` | 0.21 | 136.8 |
| `mno4_an` | 5 | `sp_pbe` | `def2-svp` | 0.44 | 119.6 |
| `mo_co6_ecp` | 13 | `sp_b3lyp` | `def2-svp` | 0.85 | 383.9 |
| `mo_co6_ecp` | 13 | `sp_pbe` | `def2-svp` | 0.91 | 221.0 |
| `n2o4` | 6 | `sp_b3lyp` | `def2-svp` | 0.10 | 116.3 |
| `n2o4` | 6 | `sp_pbe` | `def2-svp` | 0.13 | 100.8 |
| `naphthalene_dimer` | 36 | `sp_pbe` | `def2-svp` | 3.44 | 405.2 |
| `naproxen_c1` | 31 | `sp_pbe` | `def2-svp` | 2.57 | 336.2 |
| `ni_co4` | 9 | `sp_b3lyp` | `def2-svp` | 0.45 | 233.2 |
| `ni_co4` | 9 | `sp_pbe` | `def2-svp` | 0.75 | 163.4 |
| `o3` | 3 | `sp_b3lyp` | `def2-svp` | 0.04 | 78.9 |
| `o3` | 3 | `sp_pbe` | `def2-svp` | 0.05 | 77.2 |
| `oh_rad` | 2 | `ccsd` | `def2-svp` | 0.09 | 66.5 |
| `oh_rad` | 2 | `ccsd_t` | `def2-svp` | 0.09 | 66.8 |
| `oh_rad` | 2 | `epr_b3lyp` | `def2-svp` | 0.04 | 70.8 |
| `oh_rad` | 2 | `epr_epr3_b3lyp` | `def2-svp` | 0.10 | 79.2 |
| `oh_rad` | 2 | `epr_full_b3lyp` | `def2-svp` | 0.04 | 70.0 |
| `oh_rad` | 2 | `freq_mp2` | `def2-svp` | 0.14 | 94.7 |
| `oh_rad` | 2 | `grad_pbe` | `def2-svp` | 0.04 | 78.1 |
| `oh_rad` | 2 | `mp2` | `def2-svp` | 0.05 | 65.7 |
| `oh_rad` | 2 | `sp_b3lyp` | `def2-svp` | 0.02 | 69.2 |
| `oh_rad` | 2 | `sp_hf` | `def2-svp` | 0.02 | 64.0 |
| `oh_rad` | 2 | `sp_pbe` | `def2-svp` | 0.02 | 69.0 |
| `p4` | 4 | `sp_b3lyp` | `def2-svp` | 0.09 | 111.6 |
| `p4` | 4 | `sp_pbe` | `def2-svp` | 0.09 | 98.4 |
| `p_nitroaniline` | 16 | `nlr_shg_pbe` | `6-31g` | 9.73 | 468.8 |
| `p_nitroaniline` | 16 | `nlr_tpa_mcd_pbe` | `6-31g` | 6.47 | 410.6 |
| `p_nitroaniline` | 16 | `rttddft_pbe` | `6-31g` | 2.77 | 205.9 |
| `pd_co2_ecp` | 5 | `grad_ecp_sddall_pbe` | `sddall` | 0.44 | 153.3 |
| `pd_phosphane_c1` | 70 | `sp_pbe` | `def2-svp` | 22.80 | 1030.3 |
| `phenol` | 13 | `pop_full_b3lyp` | `def2-svp` | 0.44 | 191.7 |
| `phenol` | 13 | `sp_b3lyp` | `def2-svp` | 0.29 | 182.7 |
| `phosphorine` | 11 | `sp_b3lyp` | `def2-svp` | 0.24 | 161.1 |
| `phosphorine` | 11 | `sp_pbe` | `def2-svp` | 0.26 | 125.2 |
| `polyala_50` | 503 | `pm7_sp` | `def2-svp` | 3.78 | 582.4 |
| `propylene_oxide` | 10 | `optrot_b3lyp` | `def2-svp` | 3.23 | 438.3 |
| `prot_ligand_460_c1` | 543 | `gfn2_xtb` | `def2-svp` | 1.92 | 240.7 |
| `pt_cl2_nh3_2` | 11 | `grad_genecp_5d_pbe` | `def2-svp` | 0.90 | 228.7 |
| `pt_cl2_nh3_2` | 11 | `sp_genecp_5d_b3lyp` | `def2-svp` | 0.38 | 211.6 |
| `pt_nh3_py_cl_br` | 18 | `sp_genecp_5d_b3lyp` | `def2-svp` | 1.80 | 471.9 |
| `pyridine_h2o_c1` | 14 | `fsapt0` | `def2-svp` | 2.73 | 531.4 |
| `pyridine_h2o_c1` | 14 | `sapt0` | `def2-svp` | 1.95 | 589.2 |
| `r_3methylcyclopentanone` | 17 | `nlr_ord_ecd_pbe` | `6-31g` | 4.19 | 378.9 |
| `rh_cl_co_nh3_ph2me_c1` | 15 | `grad_b3lyp` | `def2-svp` | 1.39 | 394.1 |
| `rh_cl_co_nh3_ph2me_c1` | 15 | `sp_b3lyp` | `def2-svp` | 0.88 | 290.6 |
| `s8` | 8 | `sp_b3lyp` | `def2-svp` | 0.44 | 242.0 |
| `s8` | 8 | `sp_pbe` | `def2-svp` | 0.39 | 156.0 |
| `s_2_chloropropanoic_c1` | 11 | `cpcm_grad_b3lyp` | `def2-svp` | 0.80 | 364.5 |
| `s_2_chloropropanoic_c1` | 11 | `smd_sp_b3lyp` | `def2-svp` | 0.34 | 257.4 |
| `s_2_f_3_mefuran_c1` | 12 | `eom_ccsd` | `6-31g` | 14.97 | 1525.0 |
| `s_2_f_butanol_c1` | 15 | `ccsd_t` | `6-31g` | 6.11 | 526.0 |
| `s_2_f_butyl_rad_c1` | 13 | `uccsd` | `6-31g` | 5.21 | 542.3 |
| `s_2_f_ethanol_c1` | 9 | `afqmc_prod` | `sto-3g` | 6.32 | 151.3 |
| `s_2_fluoropropanal_c1` | 10 | `grad_pbe0_tzvp` | `def2-svp` | 0.72 | 279.9 |
| `s_2_fluoropropanal_c1` | 10 | `nlr_shg_pbe` | `def2-svp` | 3.26 | 334.6 |
| `s_2_fluoropropanal_c1` | 10 | `rijcosx_b3lyp_qzvp` | `def2-svp` | 8.45 | 491.5 |
| `s_2_fluoropropanal_c1` | 10 | `rttddft_b3lyp` | `def2-svp` | 4.05 | 140.9 |
| `s_2_ph_propanoic_c1` | 21 | `opt_freq_b3lyp` | `sto-3g` | 26.28 | 1308.3 |
| `s_2nitropropanal_c1` | 12 | `nlr_ord_ecd_pbe` | `6-31g` | 2.29 | 305.2 |
| `s_2nitropropanal_c1` | 12 | `nlr_shg_pbe` | `6-31g` | 2.83 | 368.4 |
| `s_2nitropropanal_c1` | 12 | `rttddft_pbe` | `6-31g` | 1.50 | 141.4 |
| `s_4_f_mandelate_et_c1` | 25 | `cpcm_pbe_d3bj` | `def2-svp` | 2.09 | 729.4 |
| `s_4_f_mandelate_et_c1` | 25 | `mp2_tzvp` | `def2-svp` | 9.48 | 1739.3 |
| `s_4_f_mandelate_et_c1` | 25 | `sp_pbe0_tzvp` | `def2-svp` | 6.21 | 1464.2 |
| `s_alaninol_c1` | 14 | `nlr_ord_ecd_pbe` | `6-31g` | 2.18 | 304.1 |
| `s_fluorooxirane` | 7 | `mp2_aug_dz` | `def2-svp` | 0.17 | 150.4 |
| `s_fluorooxirane` | 7 | `nlr_ord_ecd_pbe` | `def2-svp` | 1.54 | 225.4 |
| `s_fluorooxirane` | 7 | `rttddft_pbe` | `def2-svp` | 1.02 | 114.3 |
| `s_lactic_acid` | 12 | `grad_b3lyp` | `def2-svp` | 0.45 | 177.9 |
| `sb_f6_an_ecp` | 7 | `sp_pbe` | `def2-svp` | 0.21 | 133.7 |
| `sbh3_ecp` | 4 | `grad_ecp_shc_pbe` | `shc` | 0.07 | 100.9 |
| `ser_asp_motif_c1` | 83 | `gfn2_xtb` | `def2-svp` | 0.10 | 62.8 |
| `si16_p1_supercell` | 16 | `pbc_pw_pbe_stress` | `sto-3g` | 11.46 | 108.6 |
| `si32_p1_supercell` | 32 | `pbc_pw_pbe_stress` | `sto-3g` | 25.10 | 92.8 |
| `si_diamond` | 2 | `pw_kb_ibz` | `sto-3g` | 0.11 | 60.2 |
| `sic_p1_defect` | 4 | `pw_upf_multispecies_pbe` | `sto-3g` | 0.56 | 62.3 |
| `sic_zincblende` | 2 | `pw_upf_multispecies_pbe` | `sto-3g` | 0.11 | 59.9 |
| `sio2_ring` | 9 | `sp_b3lyp` | `def2-svp` | 0.48 | 208.9 |
| `sio2_ring` | 9 | `sp_pbe` | `def2-svp` | 0.78 | 146.5 |
| `sn_cl4_ecp` | 5 | `sp_b3lyp` | `def2-svp` | 0.19 | 162.0 |
| `sn_cl4_ecp` | 5 | `sp_pbe` | `def2-svp` | 0.18 | 127.7 |
| `solv_bpti_2k_c1` | 2163 | `gfn2_xtb` | `def2-svp` | 13.40 | 955.1 |
| `solv_bpti_2k_c1` | 2163 | `qmmm_pbe_xtb` | `def2-svp` | 13.98 | 966.8 |
| `solv_crambin_c1` | 1016 | `qmmm_b3lyp_xtb` | `def2-svp` | 5.13 | 392.7 |
| `solv_miniprotein_c1` | 626 | `gfn2_xtb` | `def2-svp` | 2.68 | 244.2 |
| `solv_miniprotein_c1` | 626 | `qmmm_b3lyp_xtb` | `def2-svp` | 2.65 | 251.4 |
| `solv_miniprotein_c1` | 626 | `qmmm_pbe_xtb` | `def2-svp` | 2.73 | 252.5 |
| `solv_ubiquitin_c1` | 1461 | `gfn2_xtb` | `def2-svp` | 5.96 | 404.2 |
| `twisted_c2h2fcl_c1` | 6 | `casscf_tzvp` | `def2-svp` | 0.50 | 217.0 |
| `uracil` | 12 | `grad_cam_b3lyp` | `def2-svp` | 1.02 | 257.4 |
| `uracil` | 12 | `sp_pbe` | `def2-svp` | 0.42 | 147.8 |
| `uracil` | 12 | `tda_pbe0` | `def2-svp` | 1.28 | 330.4 |
| `v_co6_an` | 13 | `sp_pbe` | `def2-svp` | 1.18 | 220.3 |
| `vo_h2o5_2p` | 17 | `sp_b3lyp` | `def2-svp` | 1.01 | 308.0 |
| `vo_h2o5_2p` | 17 | `sp_pbe` | `def2-svp` | 1.06 | 216.8 |
| `w_co6` | 13 | `grad_genecp_5d_pbe` | `def2-svp` | 2.37 | 322.6 |
| `w_co6` | 13 | `sp_genecp_5d_b3lyp` | `def2-svp` | 0.93 | 391.7 |
| `water_170` | 510 | `qmmm_pbe_xtb` | `def2-svp` | 1.70 | 285.9 |
| `water_24_etoh_c1` | 81 | `sp_pbe` | `def2-svp` | 4.20 | 844.8 |
| `water_334` | 1002 | `gfn2_xtb` | `def2-svp` | 7.91 | 369.4 |
| `water_334` | 1002 | `mlip_delta_xtb` | `def2-svp` | 0.48 | 99.7 |
| `water_334` | 1002 | `qmmm_pbe_xtb` | `def2-svp` | 8.00 | 496.2 |
| `water_36` | 108 | `mlip_delta_xtb` | `def2-svp` | 0.45 | 97.4 |
| `water_36` | 108 | `rijcosx_b3lyp` | `def2-svp` | 34.00 | 1439.0 |
| `water_36` | 108 | `sp_pbe` | `def2-svp` | 13.52 | 1281.1 |
| `zddp_me` | 27 | `sp_b3lyp` | `def2-svp` | 3.43 | 774.8 |
| `zddp_me` | 27 | `sp_pbe` | `def2-svp` | 1.95 | 351.2 |

</details>
