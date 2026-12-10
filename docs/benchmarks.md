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
