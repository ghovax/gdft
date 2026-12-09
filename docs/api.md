# `libgdft` Public C API (`include/gdft.h`)

All exported symbols live in `include/gdft.h` with `gdft_` prefixes and standard C11/`<stdint.h>` types (`int64_t`, `float`, `double`, `void *`).

## Identifier Conventions

| Token | Meaning |
| --- | --- |
| `nao`, `naux`, `nocc`, `nvirt` | Atomic orbitals, auxiliary functions, occupied/virtual orbitals |
| `natom`, `nsh`, `npts`, `nspin`, `nch` | Atoms, shells, grid points, spin channels, response channels |
| `nprim`, `prim0`, `nctr`, `c0`, `nfn`, `fn0` | Primitive/contraction counts and offsets |
| `dens`, `mo`, `ovlp`, `fock`, `evals`, `occ` | Density, MO coefficients, overlap, Fock, eigenvalues, occupations |
| `xyz`, `grad`, `hess`, `vpot`, `res`, `sol` | Coordinates, gradient, Hessian, potential, residual, solution |
| `tol`, `flr`, `niter`, `nthreads` | Tolerance, floor, iteration count, OpenMP thread count |
| `_f` / `_d` | Single-precision (`float`) vs double-precision (`double`) kernel variants |

## `gdft_blas` ABI Contract (`include/gdft/gdft_blas.h`)

Functions taking `const void *blas` expect a pointer to `gdft_blas` populated with ILP64 (`int64_t` integer arguments) CBLAS and Fortran LAPACK entry points:

- **CBLAS**: `dgemm`, `sgemm`, `dsyrk`, `ssyrk`, `ssyr2k` (row-major `ROW_MAJOR = 101`, `NO_TRANS = 111`, `TRANS = 112`, `UPPER = 121`, `LOWER = 122`)
- **LAPACK**: `dsyevd`, `ssyevd`, `dpotrf`, `dtrtri`, `dgesv`, `sgetrf`, `sgetrs`
- **Optional threading hooks**: `set_threads`, `get_threads` (may be `NULL` when caller manages BLAS threads externally)

## Tracing (`include/gdft/gdft_trc.h`)

- Tracing is off until the caller starts it through the C API; there is no environment variable; `g16` starts it only for its `--trace` option.
- `gdft_trc_start(nslot, cap)` preallocates per-thread buffers (0 selects the defaults), `gdft_trc_stop()` ends recording and `gdft_trc_free()` releases the buffers.
- `gdft_trc_events(visit, ctx)` hands each recorded event to the caller as a plain struct.
- Categories name the module of the code (`drv`, `scf`, `ints`, `xc`, `excited`, `linalg` and so on); driver stages sit in `drv`.
- A team of more than one thread records one `<name>/work` span per thread in the category of its parent; a serial region records none.
- `gdft_trc_stats(from, out, cap)` aggregates count, total and self time per span name.
- `gdft_trc_json(sink, ctx)` serializes Chrome trace-event JSON, loadable by Perfetto, into a caller write callback; `gdft_trc_file(path)` is the file convenience.
- `gdft_trc_dropped()` counts events lost to full buffers.
- Call `events`, `stats`, `json`, `file`, `start` and `free` only while no other thread is inside the library.
- The tracer is the one piece of process-wide mutable state; kernels otherwise stay pure.
- `-DGDFT_TRACE=OFF` compiles the spans out.
- `g16 --trace=out.json job.gjf` records a front end run (see [g16.md](g16.md)).
- `test_mol --trace out.json` and `test_mol --trace-dir dir` record a benchmark run.

```c
gdft_trc_start(0, 0);
gdft_job_run(&job, GDFT_SP, NULL, &res);
gdft_trc_stop();
gdft_trc_file("run.json");
gdft_trc_free();
```

## Checkpoints (`include/gdft/gdft_ckpt.h`)

- `gdft_ckpt_save` writes a versioned, checksummed binary file through a temporary file and a rename; it does not call `fsync`.
- `gdft_ckpt_load` fills a zeroed or previously loaded `gdft_ckpt`; `gdft_ckpt_free` releases it.
- An unrestricted wave function adds `mo_b`, `eps_b` and `spin_dens`.
- `gdft_fchk_save` writes the Gaussian formatted checkpoint; `build/formchk in.chk [out.fchk]` is the command line form.
- Errors are `GDFT_CK_*` codes with text from `gdft_ckpt_strerror`.

## Driver job fields (`include/gdft_drv.h`)

- `gdft_elem.ecp`: a semilocal effective core potential (`gdft_ecp`: core electrons, local angular momentum and terms in `float`) that replaces core electrons of the element, or null; its matrix enters the core Hamiltonian and its derivative the gradients. `gdft_ckpt.ncore` records the replaced electrons.
- `smult`, `unres`: spin multiplicity (0 means 1) and separate alpha and beta orbitals, which an open shell needs; unrestricted jobs run energies, gradients and optimizations, not excited states or a `gdft_ref` backend. `gdft_func.xc` then holds spin-polarized libxc objects. `gdft_res.s2` and `s2a` are `<S**2>` before and after annihilation of the first contaminant, and `gdft_prop` needs `eps_b`, `irr_b` and `spin`.
- `cartd`: six Cartesian functions per d shell (libcint's convention). The orbital shells then stop at d, and `gdft_cint` holds the Cartesian integrals with fitting entries (`eri2c`, `eri3c`, `iperi2c`, `iperi3c`) that take Cartesian orbital and spherical fitting shells. `gdft_xcbas.cartd` selects the Cartesian rows of the XC tables, `gdft_nfn` counts the functions of a shell, and `gdft_ckpt.cartd` records the choice.
- `scf_maxit`, `opt_maxit`: cycle and step limits, 0 for the defaults; the step limit counts per run.
- `guess`: checkpoint whose density starts the SCF.
- `ck`, `ck_path`: checkpoint filled and written after each SCF, gradient and optimization step; failures are counted in `res.ck_fail`.
- `opt_restart`: resume the optimizer state held in `ck`.
- `on_scf`, `scf_ctx`: callback after every SCF cycle.
- `gdft_prop.guess`: optional buffer that receives the irrep of every orbital of the initial guess.
- `gdft_res`: `nmo`, `s_kept` and `s_dropped` describe the removal of linear dependencies, `scf_rmsd` and `scf_etol` the SCF convergence; every `gdft_opt_step` points to the result of its geometry.
- `eps`: static permittivity of a polarizable continuum, with `cpcm` for the conductor-like response instead of the integral equation; energies and gradients of ground states, atoms Z=1..102. The surface potential, charges and Fock contribution accumulate in float64 with the SCF state.
- `GDFT_FREQ` needs `res.freq` and `res.grad` and returns the gradient, the Hessian `hess` on `freq` (3 natm, 3 natm), the dipole derivatives `dipd` on `freq` (3 natm, 3) and the static polarizability, all in atomic units; restricted and unrestricted Hartree-Fock, LDA and GGA, including hybrids. Meta-GGA functionals, effective core potentials, and Becke quadrature weight derivatives are supported; excited states and a reference potential are rejected. The density fitting is differentiated with the energy and translational invariance sets the blocks of one atom.
- `on_td`, `td_ctx`: callback after every excited-state iteration (`gdft_td_iter`: spin, subspace sizes, energies, largest residual elements).
- `gdft_scf_orth_d` takes a final `edge` argument (2 values: smallest overlap eigenvalue kept, largest dropped), or null.

## Basis sets (`include/gdft/gdft_gbs.h`)

- `gdft_gbs_next` reads Gaussian general basis input one block at a time (centers, then shells or a basis set name) and returns coefficients as the integral tables take them; `gdft_gbs_free` releases the shells.
- `gdft_gbs_enext` reads the effective core potential input that follows, one block at a time; `gdft_gbs_efree` releases it.
- The `gdft_ecp_*` quadrature kernels (`include/gdft/gdft_ecp.h`) take `float`, and `gdft_ecp_pts` writes the points as `(3, count)`, the layout of `gdft_xc_bas_eval`.
- `basis/` ships 130 basis and ECP files (125 `.gbs` and 5 `.ecp`) providing 100% Gaussian 16 Rev. C.01 built-in basis coverage: 275 `BASES[]` route aliases (STO-2G..6G, 3-21G, 4-31G, 6-21G, 6-31G/6-311G families, CBSB7, def2-SVP..QZVPPD, cc-pV{D,T,Q,5}Z, aug/d-aug/jul/jun/may/apr-cc-pVXZ, D95/D95V, SHC, CEP-4G/31G/121G, LanL2MB/LanL2DZ, SDD/SDDAll, MidiX, EPR-II/III, MTSmall, DGDZVP/DGDZVP2/DGTZVP, UGBS, and def2-universal-jkfit), dynamic Pople and UGBS polarization/diffuse composers, and `Gen`/`GenECP`, with sources and licences in the file headers.
- Both the C API (`gdft_basis_exists`, `gdft_validate_mol`, `gdft_exec_*`) and the Python/PySCF API (`gdft.gto.M`, `gdft.Mole`, `gdft.scf`, `gdft.dft`, `gdft.ase`) resolve the same `gjf_basis_key` registry and honor `GDFT_BASIS_DIR` (automatically pointed to the bundled `basis/` directory when installed from a PyPI wheel via `uv add gdft` or `pip install gdft`).

## Excited states

- `gdft_job_run` with `GDFT_TDA` or `GDFT_RPA` computes `job.nstates` roots (0 means 3) of `job.mult` (singlets, triplets, or that many of each) and writes up to `res.state_cap` of them, ordered by energy, into the caller buffer `res.states`; the `job.nfrozen` lowest occupied orbitals take no part in the excitations (0 correlates all), and root gradients include the response of the rotations between them and the active ones; each `gdft_state` holds the energy, multiplicity and leading orbital pairs (normalized to `sum(X^2) - sum(Y^2) = 1/2`).
- DFT functionals need `gdft_func.fxc`: per component a kind and weight; `GDFT_XC_SLATER`, `GDFT_XC_PBE_X`, `GDFT_XC_PBE_C` and `GDFT_XC_B3LYP` use the built-in `gdft_xc_fxc`, `GDFT_XC_LDA` and `GDFT_XC_GGA` a spin-polarized libxc object with its `vxc` and `fxc` entries.
- `res.td_unconv` counts roots left above the residual limit.
- With `job.root = N` (and `job.root_tda` for Tamm-Dancoff), `GDFT_FORCE` returns the total gradient of excited state N in `res.grad` and its total energy in `res.energy_root`, and `gdft_opt_run` minimizes that energy; both need a fitted (not reference) two-electron backend.
- `gdft_opt_coords` lists the coordinates and starting values an optimization will use; every `gdft_opt_step` carries the quadratic model behind it (`gdft_opt_model`: coordinates, internal gradient, step, Hessian, its eigenvalues, the rational-function shift and the back-transformation residuals) and whether it converged.
- With `gdft_cint.r` set to `int1e_r_sph`, each state also gets `dip` (`<0|r|n>`), `vel` (`<0|nabla|n>`), `osc`, `oscv`, and `has_osc` is set.
- `gdft_exg_tmom` is the kernel behind the moments: `X + Y` amplitudes for the length gauge, `X - Y` for the velocity gauge.
- A wave function that did not converge is reported in `res.scf_unconv`, and no gradient, excited state or further optimization step is derived from it.

## Scans, ONIOM, Molecular Dynamics, and Periodic Drivers

- `gdft_scan_run(job, coords_out, e_out, xyz_out, res)` runs rigid (`scan_mode=1`) or relaxed (`scan_mode=2`) internal-coordinate scans defined in `mods` on `job`.
- `gdft_oniom_run(job, spec, work, opt, xyz_out, res)` evaluates 2-layer or 3-layer subtractive ONIOM energies, Jacobian-projected gradients, `EmbedCharge` polarization, and BFGS optimization.
- `gdft_md_run(job, admp, nvt, maxpoints, stepsize_fs, temp_k, vel_in, trace, ctx, xyz_out, res)` propagates Born-Oppenheimer MD (`admp=0`) or McWeeny-purified ADMP (`admp=1`).
- `gdft_pbc_run(job, work, res)` solves Gamma-point and Monkhorst-Pack k-point periodic GTO SCF and finite-difference forces using `tv` and `pbc_nk` on `job`.

## Anharmonic, Vibronic, Post-HF, and Population Drivers

- `gdft_vpt2_run` computes semi-diagonal VPT2 anharmonic frequencies and ZPE from finite differences of analytical gradients along normal modes.
- `gdft_fcht_run` computes Duschinsky rotation matrices, Huang-Rhys factors, and Franck-Condon / Herzberg-Teller vibronic progressions.
- `opt_conical` on `job` enables Levine-Coe-Martinez conical-intersection seam optimization (`gdft_nac_run` is quarantined and fails loudly).
- `gdft_exec_cc` (with `gdft_job` field `post_hf`), `gdft_cvs_eomcc_run`, and `gdft_eom_ipeasf_run` provide MP3, MP4, MP4(SDQ), CISD, QCISD, QCISD(T), EOM-CCSD, IP/EA/SF-EOM-CCSD, and SAC-CI correlation and excitation energies (`gdft_comp_run` is quarantined and fails loudly).
- `gdft_exec_prop` computes ChelpG, MK, stockholder Hirshfeld, and CM5 atomic charges (AIM fails loud until QTAIM basins are implemented), while `gdft_job` fields `out_wfn` and `cube_kind` select MOLDEN, WFN, WFX, and Gaussian Cube outputs. Additional driver helpers include `gdft_field_fd_run`, `gdft_irc_run`, `gdft_md_sample`, `gdft_solv_extit_done`, `gdft_solv_feps`, `gdft_solv_radius`, `gdft_solv_radius_model`, `gdft_stage_name`, and `gdft_vpt2_finalize`.

## Dielectric Function, Orbital Localization, Fragment Coupling, and GMO

- `gdft_diel_iexp` computes Obara-Saika plane-wave matrix elements `<mu | exp(i q.r) | nu>` in spherical GTO basis (l = 0..4), `gdft_diel_volume` integrates isodensity molecular volumes (`rho > 1e-3`), `gdft_diel_rpa` computes the Adler-Wiser RPA static dielectric constant `eps(q)` and atom-decomposed `eps_a(q)` for closed-shell and open-shell wave functions, and `gdft_diel_sos` computes the exact small-q dipole SOS polarizability and dielectric constant.
- `gdft_ddh_params` and `gdft_ddh_run` implement Shimazaki self-consistent dielectric-dependent hybrid (DDH) and screened-exchange DFT (`DD-SVWN`, `DD-BLYP`, `DS-SVWN`, `DS-EX-VWN`, `DS-EX-LYP`, `DDFT-VWN`).
- `gdft_boys_localize`, `gdft_boys_mulliken_pop`, and `gdft_boys_assign_bonds` provide Foster-Boys orbital localization with exact monotone 2x2 Jacobi sweeps and Mulliken bond/lone-pair center assignment.
- `gdft_coupling_dipro` and `gdft_coupling_prune` compute fragment electronic coupling and charge-transfer integrals (`H`, `S`, pairwise Valeev-Bredas `J_eff`, and full Lowdin `S^(-1/2) H S^(-1/2)`) with optional H-cap removal for covalently linked fragments.
- `gdft_gmo_overlap`, `gdft_gmo_orthonorm`, `gdft_gmo_proj_add`, `gdft_gmo_find_group_lmos`, `gdft_gmo_nn_intra`, and `gdft_gmo_nn_inter` implement Generalized Molecular Orbitals (GMO) fragment orthonormalization, Huzinaga-Cantu level-shift projection matrices, group LMO assignment, and nuclear repulsion kernels.

## Intermolecular EDA and Real-Space Topology

- **SAPT0, SAPT2+(3), and F-SAPT0 (`include/gdft/gdft_sapt.h`, `src/drv/eda/sapt.c`):** `gdft_sapt_level` (`GDFT_SAPT0`, `GDFT_SAPT2P3`) and `gdft_sapt_cfg` (initialized by `gdft_sapt_cfg_init`) expose all CPHF Krylov tolerances and limits, denominator floors, frozen-core selection, delta-HF inclusion, exact non-S^2 versus S^2 exchange mode, and thread count; `gdft_sapt_run` consumes `gdft_sapt_in` (monomer orbitals, 1e integrals, and 3-center DF factors in DCBS or MCBS conventions) and populates `gdft_sapt_res` in Hartree (electrostatics, exchange, uncoupled and coupled CPHF induction, delta-HF residual, dispersion, exchange-dispersion, and SAPT2+(3) intramonomer MP2 and third-order dispersion terms); `gdft_fsapt_run` partitions SAPT0 terms across functional groups via `gdft_fsapt_in` and `gdft_fsapt_res`; `gdft_sapt_rhf_energy` evaluates the DF-consistent closed-shell RHF total energy.
- **ALMO-EDA, COV Charge Transfer, and ETS-NOCV (`include/gdft/gdft_almo.h`, `src/drv/eda/almo.c`):** `gdft_almo_cfg` (initialized by `gdft_almo_cfg_init` with `GDFT_ALMO_SCF_TOL`, `GDFT_ALMO_MAX_ITER`, `GDFT_ALMO_DIIS_SPACE`, `GDFT_ALMO_LEVEL_SHIFT`, `GDFT_ALMO_NOCV_THRESH`, and `GDFT_ALMO_TS_QUAD_PTS`) controls fragment SCF, Stoll-Gianinetti locally projected MI-SCF with DIIS, and Gauss-Legendre transition-state Fock integration; `gdft_almo_run` populates `gdft_almo_res` with isolated, frozen, polarized, full supersystem, charge-transfer, higher-order CT, and orbital interaction energies in Hartree alongside optional caller-allocated directional COV CT matrices, NOCV eigenpairs, and densities; `gdft_ets_nocv` solves the standalone generalized NOCV eigenproblem and pair-energy decomposition.
- **Real-Space Topology: QTAIM (Bader), ELF, and NCI (`include/gdft/gdft_topo.h`, `src/analysis/topology.c`):** `gdft_cp_kind` (`GDFT_CP_NCP`, `GDFT_CP_BCP`, `GDFT_CP_RCP`, `GDFT_CP_CCP`), `gdft_topo_cfg` (initialized by `gdft_topo_cfg_init`), and `gdft_topo_cp` expose Newton-Raphson search tolerances, deduplication radius, RK4 steepest-ascent step controls, ELF and NCI density cutoffs, seeding distance, basin capture radius, and Becke grid level; `gdft_topo_eval` computes real-space density, gradient, Hessian, Laplacian, kinetic energy density, and local virial energy densities (`G`, `V`, `H`), `gdft_topo_elf` evaluates spin-restricted or spin-unrestricted Becke-Edgecombe ELF in `[0, 1]`, `gdft_topo_nci` evaluates the reduced density gradient and signed second Hessian eigenvalue, `gdft_topo_cp_find` locates and classifies critical points with BCP bond-path tracing, and `gdft_topo_bader` integrates atomic basin populations, net charges, and atomic electronic dipoles.

## Real-Time TDDFT and Nonlinear Optical Response

- **Real-Time TDDFT and Ehrenfest dynamics (`include/gdft/gdft_rttddft.h`, `src/drv/td/rttddft.c`):** `gdft_rt_prop` (`GDFT_RT_MAGNUS2`, `GDFT_RT_ETRS`), `gdft_rt_field` (`GDFT_FIELD_DELTA`, `GDFT_FIELD_GAUSS`, `GDFT_FIELD_CW`), and `gdft_rt_cfg` (initialized by `gdft_rt_cfg_init` with `GDFT_RT_DT`, `GDFT_RT_NSTEPS`, `GDFT_RT_PC_TOL`, `GDFT_RT_PC_MAX_ITER`, `GDFT_RT_FIELD_AMP`, `GDFT_RT_DAMP_GAMMA`, `GDFT_RT_SCF_TOL`, `GDFT_RT_DF_CHUNK`, and `GDFT_RT_NUC_STRIDE`) configure unitary propagation, external laser envelopes, spectral damping, and Velocity-Verlet Ehrenfest nuclear coupling in atomic units; `gdft_rt_field_eval` evaluates the time-dependent electric field vector, `gdft_rt_spectrum` computes broadband absorption cross-sections, dipole strength functions, and HHG power spectra via `gdft_fft1d`, and `gdft_rt_run` propagates the complex Lowdin-basis density matrix and populates caller-allocated trajectory, spectrum, density, and nuclear buffers in `gdft_rt_res`.
- **Quadratic and cubic nonlinear optical response (`include/gdft/gdft_nlr.h`, `src/drv/td/nlr.c`):** `gdft_nlr_gauge` (`GDFT_NLR_LEN`, `GDFT_NLR_VEL`, `GDFT_NLR_MODVEL`) and `gdft_nlr_cfg` (initialized by `gdft_nlr_cfg_init`) expose Krylov linear-response tolerances, iteration and subspace limits, excited-state counts, optical damping, gauge selection, XC finite-difference step size, MCD degeneracy cutoffs, gauge origin, and thread count; `gdft_nlr_beta` populates `gdft_nlr_beta_res` with linear polarizabilities and static or dynamic first hyperpolarizabilities (including SHG and EOPE), `gdft_nlr_gamma` populates `gdft_nlr_gamma_res` with the static second hyperpolarizability tensor and isotropic average, `gdft_nlr_ord` populates `gdft_nlr_ord_res` with the gauge-invariant optical rotation tensor `G'(omega)` and specific rotation, and `gdft_nlr_tpa_cd` populates `gdft_nlr_spec_res` with singlet Casida excitation energies, oscillator strengths, symmetric two-photon transition tensors and linear or circular TPA cross-sections, length and velocity ECD rotatory strengths, and MCD Faraday B-terms.

## Wannier Functions, Topological Invariants, and Correlated Solids

- **Maximally Localized Wannier Functions, Berry Polarization, and Topological Invariants (`include/gdft/gdft_wannier.h`, `src/drv/pbc/wannier.c`):** `gdft_wann_gauge` (`GDFT_WANN_GAUGE_PERIODIC`, `GDFT_WANN_GAUGE_LATTICE`), `GDFT_WANN_MAX_NB`, and `gdft_wann_cfg` (initialized by `gdft_wann_cfg_init` with `GDFT_WANN_CONV_TOL`, `GDFT_WANN_DIS_TOL`, `GDFT_WANN_MAX_ITER`, `GDFT_WANN_DIS_MAX_ITER`, `GDFT_WANN_STEP`, `GDFT_WANN_MIX`, `GDFT_WANN_SMEAR`, `GDFT_WANN_FD_DISP`, and `GDFT_WANN_FD_STRAIN`) configure B1 neighbor-shell weights, Souza-Marzari-Vanderbilt disentanglement, Polak-Ribiere CG or steepest-descent spread minimization, finite-difference responses, and broadening in atomic units; `gdft_wann_shells`, `gdft_wann_overlaps`, `gdft_wann_disentangle` (populating `gdft_wann_dis_res`), `gdft_wann_localize` (populating `gdft_wann_res`), `gdft_wann_ham_r`, and `gdft_wann_interp` build MLWFs and Wannier-interpolated band structures; `gdft_wann_berry_pol` (`gdft_wann_pol_res`), `gdft_wann_chern` (`gdft_wann_chern_res`), `gdft_wann_wilson_z2` (`gdft_wann_z2_res`), and `gdft_wann_ahc` (`gdft_wann_ahc_res`) compute King-Smith-Vanderbilt polarization, Fukui-Hatsugai-Suzuki Berry curvature and Chern numbers, Wilson-loop hybrid WCCs and Z2 invariants, and Kubo anomalous Hall conductivity; `gdft_wann_pbc_bloch`, `gdft_wann_pbc_born`, and `gdft_wann_pbc_piezo` extract periodic Bloch eigenstates and evaluate Born effective charges and clamped-ion piezoelectric tensors directly from `gdft_job`.
- **DFT+U/U+V, Linear-Response U, Periodic DMET, and DMFT (`include/gdft/gdft_corr_solid.h`, `src/drv/pbc/corr_solid.c`):** `gdft_dftu_dc` (`GDFT_DFTU_DC_FLL`, `GDFT_DFTU_DC_AMF`) and `gdft_corr_solid_cfg` (initialized by `gdft_corr_solid_cfg_init` with `GDFT_CORR_SOLID_SCF_TOL`, `GDFT_CORR_SOLID_MAX_ITER`, `GDFT_CORR_SOLID_MIX`, `GDFT_CORR_SOLID_MU_TOL`, `GDFT_CORR_SOLID_BETA`, `GDFT_CORR_SOLID_N_MATSUBARA`, `GDFT_CORR_SOLID_N_BATH`, `GDFT_CORR_SOLID_BATH_TOL`, `GDFT_CORR_SOLID_LR_ALPHA`, `GDFT_CORR_SOLID_DIIS_SPACE`, `GDFT_CORR_SOLID_DIIS_REG`, and `GDFT_CORR_SOLID_EIG_CUT`) configure Hubbard corrections, linear-response perturbations, DMET bath truncation, and DMFT self-consistency in atomic units; `gdft_dftu_dudarev`, `gdft_dftu_liechtenstein`, `gdft_dftuv_intersite`, `gdft_dftu_project`, `gdft_dftu_unproject`, `gdft_dftuv_unproject`, `gdft_dftu_lr_invert`, and `gdft_dftu_lr_hubbard` evaluate rotationally invariant DFT+U and DFT+U+V energies, potentials, AO projections, and Cococcioni-de Gironcoli linear-response Hubbard U; `gdft_dmet_bath`, `gdft_dmet_kspace_rdm1`, and `gdft_dmet_hubbard` (populating `gdft_dmet_res`) construct Schmidt baths, k-space 1-RDMs via `gdft_zheev`, and FCI-backed single-shot DMET solutions; `gdft_dmft_matsubara_grid`, `gdft_dmft_gloc`, `gdft_dmft_aim_ed`, `gdft_dmft_fit_bath`, and `gdft_dmft_solve` (populating `gdft_dmft_res`) run single-site Matsubara DMFT with exact-diagonalization Anderson impurity solving and DIIS mixing.

## Quantum Monte Carlo (AFQMC, VMC, and DMC)

- **Phaseless Auxiliary-Field Quantum Monte Carlo (`include/gdft/gdft_afqmc.h`, `src/drv/corr/afqmc.c`):** `gdft_afqmc_cfg` (initialized by `gdft_afqmc_cfg_init` with `GDFT_AFQMC_NWALKERS`, `GDFT_AFQMC_NBLOCKS`, `GDFT_AFQMC_NSTEPS_BLOCK`, `GDFT_AFQMC_NEQUIL_BLOCKS`, `GDFT_AFQMC_DT`, `GDFT_AFQMC_REORTH_STEPS`, `GDFT_AFQMC_POP_CTRL_STEPS`, `GDFT_AFQMC_SEED`, `GDFT_AFQMC_TAYLOR_ORDER`, `GDFT_AFQMC_ENERGY_CAP`, `GDFT_AFQMC_FB_CAP`, `GDFT_AFQMC_OVLP_CUT`, `GDFT_AFQMC_W_MIN`, and `GDFT_AFQMC_W_MAX`) configures walker count, measurement and equilibration blocks, imaginary-time step in inverse Hartree, MGS/QR re-orthogonalization, stochastic comb population control, deterministic `xoshiro256**` PRNG seeding, optional `gdft_gpu_ops` batched GEMM dispatch, Taylor propagator order, local-energy and force-bias caps, overlap cutoffs, weight clamps, and thread count; `gdft_afqmc_local_energy` evaluates exact mixed local energy and overlap from `gdft_afqmc_in` (real or complex 3-index Cholesky/DF vectors and RHF, UHF, or multi-determinant CI/CASSCF trial wavefunctions); `gdft_afqmc_run` runs mean-field background subtraction, hybrid importance-sampled Hubbard-Stratonovich propagation with dynamic force bias, `cos(dtheta)` phaseless projection, and block averaging into `gdft_afqmc_res` in Hartree.
- **Slater-Jastrow VMC and Fixed-Node DMC (`include/gdft/gdft_qmc.h`, `src/drv/corr/qmc.c`):** `gdft_qmc_cfg` (initialized by `gdft_qmc_cfg_init`) configures walker ensemble size, statistical and equilibration blocks, VMC drift-diffusion and DMC imaginary-time steps in inverse Hartree, deterministic PRNG seeding, Pade Kato-cusp Jastrow parameters (`jastrow_b_ud`, `jastrow_b_uu`, `jastrow_c_en`, `jastrow_d_en` in inverse bohr), Stochastic Reconfiguration step, Tikhonov regularization, and iteration count, DMC trial-energy damping, and Gaussian AO exponent screening cutoff; `gdft_qmc_eval_wfn` evaluates log-wavefunction magnitude, sign, drift velocity, Laplacian ratio, and local energy at 3D electron coordinates over spherical or Cartesian GTOs via `gdft_xc_bas_eval`; `gdft_qmc_vmc` runs drift-diffusion Metropolis-Hastings VMC, `gdft_qmc_jastrow_fit` optimizes Pade Jastrow parameters in place via Stochastic Reconfiguration and correlated-sampling line search, and `gdft_qmc_dmc` runs importance-sampled Fixed-Node DMC with Umrigar-Nightingale-Runge drift cutoff and stochastic comb population control, each reporting block-averaged energy, standard error, local-energy variance, acceptance ratio, and final parameters in `gdft_qmc_res`.

## Orthogonal Composable C API (`include/gdft/gdft_api.h`)

The high-level composable C API avoids monolithic configuration objects by splitting molecular geometry, mean-field settings, downstream electronic-structure methods, and multi-step workflows into orthogonal value types and handles.

- Molecular specification: `gdft_mol_spec` mirrors `pyscf.gto.Mole` (atomic numbers, bohr coordinates, charge, `spin = 2S`, spherical or Cartesian shells, basis set, optional ECP, ghost atoms, point charges, and periodic lattice vectors).
- Mean-field configuration and state: `gdft_scf_cfg` configures `RHF`, `UHF`, `ROHF`, `RKS`, `UKS`, or `ROKS` with optional density fitting, COSX, X2C or DKH2, D3 or D3BJ dispersion, and IEFPCM, CPCM, ddCOSMO, or SMD solvation; `gdft_mf_res` returns orbital energies, MO coefficients, occupations, densities, Mulliken charges, dipole moments, and an in-memory `gdft_ckpt` handle for zero-disk handoff.
- Downstream methods: `gdft_grad_cfg` and `gdft_grad_res`, `gdft_hess_cfg` and `gdft_hess_res` (including pure C11 harmonic frequencies, IR intensities, normal modes, ZPE, and thermochemistry), `gdft_mp2_cfg` and `gdft_mp2_res`, `gdft_cc_cfg` and `gdft_cc_res` (CCSD, CCSD(T), EOM-CCSD, CISD, QCISD, MP3, MP4), `gdft_td_cfg` and `gdft_td_res` (TDA and TDDFT), `gdft_cas_cfg` and `gdft_cas_res` (CASSCF and MRCI), `gdft_opt_cfg` and `gdft_opt_res` (minimum and transition state), `gdft_irc_cfg` and `gdft_irc_res`, `gdft_scan_cfg` and `gdft_scan_res`, `gdft_stab_cfg` and `gdft_stab_res`, and `gdft_prop_cfg` and `gdft_prop_res`.
- Batteries-included execution: `app/g16/api_exec.c` (declared in `app/g16/g16.h`) provides `gdft_exec_scf`, `gdft_exec_grad`, `gdft_exec_hess`, `gdft_exec_mp2`, `gdft_exec_mp2_hess`, `gdft_exec_cc`, `gdft_exec_td`, `gdft_exec_cas`, `gdft_exec_opt`, `gdft_exec_irc`, `gdft_exec_scan`, `gdft_exec_stab`, `gdft_exec_prop`, and `gdft_exec_workflow`, together with deterministic table queries `gdft_basis_exists`, `gdft_func_exists`, and `gdft_solvent_exists`.
- Resource lifecycle: every result struct has a dedicated cleanup function (`gdft_mf_res_free`, `gdft_hess_res_free`, `gdft_wf_res_free`, and peers in `src/drv/api.c`).

```c
gdft_mol_spec mol = { .natm = 2, .z = h2_z, .xyz = h2_xyz, .basis = "def2-svp" };
gdft_scf_cfg scf;
gdft_scf_cfg_default(&scf);
gdft_hess_cfg hcfg;
gdft_hess_cfg_default(&hcfg);

gdft_wf_step steps[2] = {
    { .id = "opt", .kind = GDFT_STEP_OPT, .depends_on = GDFT_DEP_NONE, .pass_geom = 1, .pass_wfn = 1 },
    { .id = "freq", .kind = GDFT_STEP_HESS, .depends_on = 0, .pass_geom = 1, .pass_wfn = 1, .hess = &hcfg },
};
gdft_wf_plan plan = { .mol = &mol, .default_scf = &scf, .steps = steps, .nsteps = 2 };
gdft_wf_res out = { 0 };
gdft_diag diag = { 0 };
if (gdft_exec_workflow(&plan, &out, &diag) == GDFT_OK) {
    /* use out.steps[1].hess.freq_cm and out.final_xyz */
}
gdft_wf_res_free(&out);
```

## Upfront Validation and Error Codes (`src/drv/api.c`)

Every public validator runs deterministically before allocation or solver execution and populates `gdft_diag` with an exact `gdft_err_code`, field name, and message:

- Core and SCF validators: `gdft_validate_mol`, `gdft_validate_scf`, `gdft_validate_grad`, `gdft_validate_hess`, `gdft_validate_prop`, and `gdft_validate_job`.
- Correlated and excited-state validators: `gdft_validate_mp2`, `gdft_validate_cc`, `gdft_validate_td`, and `gdft_validate_cas`.
- Potential-energy surface and workflow validators: `gdft_validate_opt`, `gdft_validate_irc`, `gdft_validate_scan`, and `gdft_validate_workflow`.

- Geometry checks: rejects empty atom lists (`GDFT_ERR_GEOM_EMPTY`), invalid atomic numbers outside 1 to 118 (`GDFT_ERR_ATOM_Z`), non-finite coordinates (`GDFT_ERR_GEOM_NONFINITE`), and overlapping atoms closer than `GDFT_ATOM_MIN_DIST_BOHR` (`GDFT_ERR_GEOM_OVERLAP`).
- Electronic structure checks: rejects non-positive electron counts, `spin > nelec`, and incompatible electron-spin parity (`GDFT_ERR_CHARGE_SPIN`), unknown basis sets (`GDFT_ERR_BASIS`), unknown XC functionals (`GDFT_ERR_FUNC`), and unknown solvents or dielectric constants at or below 1.0 (`GDFT_ERR_SOLVENT`).
- Compatibility checks: rejects restricted closed-shell `RHF` or `RKS` on open-shell molecules, non-HF XC functionals on HF methods, MP2 or CC on DFT references (`GDFT_ERR_METHOD_COMPAT`), frozen-core counts at or above occupied orbitals, invalid CASSCF active-space bounds (`GDFT_ERR_POSTHF_BOUNDS`), and IRC without an upstream transition-state optimization or initial Hessian (`GDFT_ERR_WORKFLOW`).
- Workflow DAG checks: rejects empty plans, duplicate or empty step IDs, out-of-range dependencies, cyclic dependency graphs, and missing SCF configurations before executing any step.

## PySCF-Mirrored Python API (`ffi/python/gdft/`)

The Python package generated from `ffi/python/gdft/_gen.py` and `ffi/python/gdft/_ffi.py` mirrors PySCF conventions while executing all numerical loops in compiled C11 kernels with zero disk I/O.

- Molecular specification: `ffi/python/gdft/gto.py` provides `gdft.M(...)` and `gto.Mole` with PySCF atom formats, dict `basis` and `ecp` specifications (`GenECP`, mixed per-element basis sets and ECPs with `def2-universal-jkfit` coverage across `Z=1..86`), `cart=True` (`6d/10f` Cartesian basis functions alongside spherical `5d/7f`), `natm`, `nbas`, `nelec`, `nelectron`, `nao`, `nao_nr()`, `nao_cart()`, `atom_coords()`, `atom_charges()`, `atom_symbol()`, `atom_pure_symbol()`, `atom_mass_list()`, `atom_nelec_core()`, `ao_labels()`, `aoslice_by_atom()`, `search_ao_label()`, `spinor_labels()`, `energy_nuc()`, `set_geom_()`, `copy()`, `tostring(format="xyz")`, `apply()`, compiled C11 1-electron and 2-electron integrals via `intor()`, `intor_symmetric()`, and `intor_by_shell()`, convenience factories (`RHF()`, `UHF()`, `ROHF()`, `RKS()`, `UKS()`, `ROKS()`, `MP2()`, `CCSD()`, `TDDFT()`, `TDA()`, `CASSCF()`, `Gradients()`, `Hessian()`, `Opt()`), and upfront C validation raising `GDFTValidationError` (a `ValueError` subclass).
- Mean-field, DFT, density fitting, and scalar relativity: `ffi/python/gdft/scf.py` (`RHF`, `UHF`, `ROHF`, `SCF`, `HF`, `hf`, `uhf`, `rohf`, `addons` with `density_fit`, `newton`, `sfx2c1e`, `smearing_`, `frac_occ`, `remove_linear_dep_`) and `ffi/python/gdft/dft.py` (`RKS`, `UKS`, `ROKS`, `KS`, `Grids`, `numint`, `libxc`) support fluent chaining (`density_fit()`, `newton()`, `x2c()`, `sfx2c1e()`, `dkh2()`, `PCM()`, `ddCOSMO()`, `CPCM()`, `SMD()`, `D3()`, `dispersion()`, `apply()`), `run()`, `kernel()`, `analyze()`, `make_rdm1()`, `energy_elec()`, `energy_nuc()`, `energy_tot()`, `dip_moment(unit="Debye" | "AU")`, `mulliken_pop()`, `mulliken_meta()`, `spin_square()`, `get_ovlp()`, `get_hcore()`, `get_fock()`, `get_j()`, `get_k()`, `get_jk()`, `get_veff()`, `to_rhf()`, `to_uhf()`, `to_rohf()`, `to_ks()`, `reset()`, `stability()`, `Polarizability()`, `optimize()`, `scan()`, and `as_scanner()`; `ffi/python/gdft/df.py` (`DF`, `density_fit`, `incore`, `auxbasis`) and `ffi/python/gdft/x2c.py` (`X2C`, `x2c`, `sfx2c1e`, `dkh2`, `get_hcore`) expose compiled C11 density-fitting and X2C/DKH2 Hamiltonians directly.
- Derivatives, thermochemistry, correlated methods, and excited states: `ffi/python/gdft/grad.py` (`Gradients`, `rhf`, `uhf`, `rks`, `uks`, `mp2`, `ccsd`, `tdscf`, `tddft`), `ffi/python/gdft/hessian.py` (`Hessian`, `rhf`, `uhf`, `rks`, `uks`, `mp2`, and `hessian.thermo` with `harmonic_analysis`, `thermo`, `dump_normal_mode`, and `dump_thermo`), `ffi/python/gdft/mp.py` (`MP2`, `RMP2`, `UMP2`, `DFMP2`, `DFRMP2`, `DFUMP2`, and analytic `MP2.Hessian()` / `MP2Hessian` backed by `gdft_exec_mp2_hess`), `ffi/python/gdft/cc.py` (`CCSD`, `RCCSD`, `UCCSD`, `CCSDT`, `DFCCSD`, `ccsd_t()`, `eomee_ccsd_singlet()`, `eomee_ccsd_triplet()`, `eomip_ccsd()`, `eomea_ccsd()`), `ffi/python/gdft/tdscf.py` (`TDA`, `TDHF`, `TDDFT`, `RPA`, `dRPA`, `dTDA`), `ffi/python/gdft/mcscf.py` (`CASCI`, `CASSCF`, `UCASSCF`, `MRCI`), and `ffi/python/gdft/prop/__init__.py` (`Properties`, `NMR`, `Polarizability`, `VCD`, `ROA`, `EPR`, `nmr`, `polarizability`, `magnetizability`).
- Symmetry, periodic boundary conditions, localization, solvation, and tools: `ffi/python/gdft/symm.py` (`detect_symm`, `label_orb_symm`, `symmetrize_orb`, `param` backed by C11 `gdft_pg_find` and `gdft_pg_soao_build`), `ffi/python/gdft/pbc/` (`pbc.gto.Cell`, `pbc.gto.M`, `pbc.scf.KRHF`, `pbc.scf.KRKS`, `pbc.scf.RHF`, `pbc.scf.RKS` backed by C11 `gdft_pbc_run`), `ffi/python/gdft/lo.py` (`Boys`, `PipekMezey`, `PM`, `ER`, `orth`, `orth_ao`, `lowdin`, `vec_lowdin`, `schmidt`), `ffi/python/gdft/solvent.py` (`PCM`, `ddCOSMO`, `DDCOSMO`, `ddPCM`, `CPCM`, `SMD`), `ffi/python/gdft/semiempirical.py` (`PM7` in-memory C11 solver plus fail-loud guards for unparameterized `PM6`, `AM1`, `MNDO`), `ffi/python/gdft/tools.py` (in-memory `xyz_string`, `molden_string`, `fchk_string`, `molden`, `cubegen`, `fchk` with zero disk writes), and PEP 561 `py.typed` typing support.
- Centralized solver defaults and shared core C11 primitives: `gdft_job_init` (`src/drv/job.c`) initializes all algorithmic tolerances, iteration caps, screening thresholds, and DIIS depths in one place and is mirrored in Python by `gdft.defaults()`; `include/gdft/gdft_la.h` exposes the shared matrix-free Krylov solvers `gdft_krylov_davidson`, `gdft_krylov_bpcg`, and `gdft_krylov_lin`; `include/gdft/gdft_fft.h` (`src/core/fft.c`) exposes `gdft_fft1d`, `gdft_fft1d_z`, `gdft_fft3d`, and `gdft_fft3d_z`; `include/gdft/gdft_linalg.h` (`src/core/linalg.c`) exposes `gdft_eigh`, `gdft_eigh_cols`, `gdft_zheev`, `gdft_zheev_z`, `gdft_chol`, `gdft_inv_lower`, `gdft_solve`, and `gdft_diis_extrap`; `include/gdft/gdft_x2c.h` (`src/drv/rel/x2c_spinor.c`) exposes `gdft_x2c_spinor_1e`, `gdft_x2c_spinor_decouple`, and `gdft_x2c_spinor_pce_transform`; and `include/gdft/gdft_api.h` (`src/drv/ad_basis.c`) exposes `gdft_ad_basis_eri_fd`.
- Composable ML-XC, zero-copy views, and automatic differentiation (`gdft.ad`): `gdft.define_xc_` (`ffi/python/gdft/dft.py`) registers custom Python or ML-XC functionals that execute directly inside C11 SCF and analytic gradients; `ffi/python/gdft/ad.py` (`gdft.ad`) exposes `grad`, `vjp`, `cphf_response` (nuclear coordinates, `H_core`, and electric-field perturbations), `xc_param_grad` (single-pass Hellmann-Feynman ML-XC parameter gradients with optional exact-exchange mixing), `ADForwardState`, and lazy-imported `torch_energy` and `jax_energy` custom-VJP primitives; `GDFTDLPackTensor` and `as_dlpack` (`ffi/python/gdft/interop.py`) provide zero-copy DLPack and Array-API tensor views alongside `mf.vjp`, `mf.cphf_response`, `scf_vjp`, `mp2_vjp`, `tddft_vjp`, `opt_vjp`, `ddcosmo_vjp`, `ad_dft_vjp`, and `ad_implicit_vjp`.
- Geometry optimization, ecosystem standards, dielectric/fragment kernels, G16, integrated Gaussian parsers, and ASE: `ffi/python/gdft/geomopt.py` (`optimize`, `as_pyscf_solver`, `Optimizer`, `IRC`, `Scan`, `bond_scan_mod`, `angle_scan_mod`, `dihedral_scan_mod`), `ffi/python/gdft/qcschema.py` (`compute`, `qcschema_mol`, `qcschema_load_mol`), `ffi/python/gdft/diel.py` (`ddh_params`, `dielectric`, `dd_dft`, `dipro_coupling`, `gmo_overlap`, `gmo_orthonorm`, `gmo_nn_intra`, `gmo_nn_inter`), `gdft.g16` in `ffi/python/gdft/` (`G16Job`, `G16Result` with compiled `G16Result.parse()`, `parse`, `parse_gjf`, `run`, `eval_mem`, `to_mol`, and the `g16` CLI), `ffi/python/gdft/pgauss.py` (`parse_log`, `parse_fchk`, `parse_cube`, `parse_gjf`, `parse_route`, `parse_sdf`, `parse_symmetry`, and file readers backed by `include/pgauss.h` inside `libgdft`), and `ffi/python/gdft/ase.py` (`GDFTCalculator`, also via `mf.as_ase_calculator()`).
- Correlated excited states, spin-orbit coupling, and multireference spectroscopies: `gdft_adc2_df` (`src/drv/td/adc.c`, `include/gdft/gdft_excited.h`) provides density-fitted ADC(2); `gdft_soc_ao_ints` (`src/drv/td/soc.c`, `include/gdft/gdft_excited.h`) computes spin-orbit mean-field (SOMF) couplings; `gdft_xms_caspt2_run` (`src/drv/mc/xms_caspt2.c`, `include/gdft/gdft_corr.h`) implements XMS-CASPT2; `gdft_vibronic_compress` and `gdft_vibronic_td_run` (`src/analysis/vibronic.c`, `include/gdft/gdft_mat.h`, `include/gdft/gdft_spec_nqd.h`) evaluate Sharp-Rosenstock and FFT Franck-Condon/Herzberg-Teller vibronic spectra; `gdft_cvs_tddft_run` and `gdft_cvs_eomcc_run` (`src/drv/cc/eom.c`, `include/gdft/gdft_spec_nqd.h`, `include/gdft/gdft_x2c.h`) support CVS-TDDFT and CVS-EOM-CCSD XAS and RIXS.
- Fast semi-empirical, local correlation, and hybrid Coulomb/exchange acceleration: `gdft_xtb_run` (`src/drv/semi/xtb.c`) runs GFN2-xTB with analytic gradients and stress; `gdft_cosx_init`, `gdft_cosx_pair_tol`, and `gdft_cosx_acc` (`src/integrals/cosx.c`, `include/gdft_drv.h`, `include/gdft/gdft_scf.h`) accelerate hybrid exchange via chain-of-spheres (RIJCOSX); `gdft_dlpno_mp2_grad`, `gdft_dlpno_cc_run`, and `gdft_dlpno_cc_sp` (`src/drv/mp2/mp2.c`, `src/drv/mp2/sparse_map.c`, `include/gdft/gdft_posthf.h`) provide linear-scaling local-domain SparseMap DLPNO-MP2 and DLPNO-CCSD(T); `gdft_gpu_ops` (`include/gdft/gdft_gpu.h`, `src/gpu/`) dispatches native FP64 on CUDA/ROCm and Ozaki-scheme FP64 emulation on Apple Silicon Metal.
- Multiscale embedding, periodic plane waves, DFPT, and many-body solids: polarizable QM/MM with Thole induced dipoles and Huzinaga WF-in-DFT projection embedding live in `src/drv/embed/embed.c`; plane-wave DFT (`src/drv/pbc/pw.c`, `src/drv/pbc/upf.c`) supports 3D FFTs via `gdft_fft3d`, UPF pseudopotentials, Kleinman-Bylander projectors, and arena-backed IBZ symmetry reduction for arbitrary supercells; `src/drv/pbc/pbc_dfpt.c` computes 3D DFPT phonons and Born effective charges; `src/drv/pbc/pbc_posthf.c` provides G=0 wing-corrected periodic GW and BSE.
- Dynamics, distributed parallelism, relativistic 4c/X2C, ML-XC, reverse-mode AD, and ecosystem interop: BO-AIMD, TD-NACV, and FSSH with energy-based decoherence live in `src/drv/opt/md.c`; 2D block-cyclic MPI communication runs through `gdft_comm_t` (`include/gdft/gdft_parallel.h`, `src/core/mpi_comm.c`); 4-component Dirac-Coulomb-Breit (4c-DCB) Fock builds and picture-change-error-free (PCE-free) spinor X2C property transforms (`gdft_x2c_spinor_1e`) live in `src/drv/rel/` and `src/drv/rel/x2c_spinor.c`; `gdft_mlxc_cb` (`include/gdft/gdft_xc.h`) exposes local exact-exchange density (`e_x^HF`) for ML-XC alongside true reverse-mode AD (`gdft.ad`, `src/drv/ad_basis.c`) for coordinates, electric fields, basis exponents, XC parameters, and analytic CCSD gradients; `ffi/python/gdft/units.py` (`gdft.units`) and `ffi/python/gdft/interop.py` provide CODATA unit conversions, TREXIO, Molden, i-PI socket client (`IPIClient`), and PLUMED (`PlumedHook`) interfaces.
- Intermolecular EDA and real-space topology: `ffi/python/gdft/sapt.py` (`gdft.sapt`: `SAPT`, `FSAPT`, `SAPTResult`, `FSAPTResult`), `ffi/python/gdft/almo.py` (`gdft.almo`: `ALMOEDA`, `ETSNOCV`, `ALMOEDAResult`, `ETSNOCVResult`), and `ffi/python/gdft/topology.py` (`gdft.topology`: `TopoConfig`, `DensityProps`, `NCIResult`, `CriticalPoint`, `BaderResult`, `default_config`, `eval_density`, `eval_elf`, `eval_nci`, `find_cps`, `poincare_hopf`, `bader_charges`).
- Real-time TDDFT and nonlinear optical response: `ffi/python/gdft/rttddft.py` (`gdft.rttddft`: `RTTDDFT`, `RTTDDFTResult`, `MAGNUS2`, `ETRS`, `FIELD_DELTA`, `FIELD_GAUSS`, `FIELD_CW`, `field_eval`, `spectrum`, `isotropic_spectrum`) and `ffi/python/gdft/nlr.py` (`gdft.nlr`: `NLR`, `NLRConfig`, `BetaResult`, `GammaResult`, `ORDResult`, `TPACDResult`, `default_config`, `hyperpolar_beta`, `hyperpolar_gamma`, `optical_rotation`, `tpa_cd`).
- Wannier functions, topological invariants, and correlated solids: `ffi/python/gdft/pbc/wannier.py` (`gdft.pbc.wannier`: `Wannier`, `WannierConfig`, `WannierHam`, `ShellResult`, `DisentangleResult`, `WannierResult`, `BerryPolResult`, `ChernResult`, `WilsonZ2Result`, `AHCResult`, `PBCBlochResult`, `shells`, `overlaps`, `disentangle`, `localize`, `ham_r`, `interp`, `berry_pol`, `chern`, `wilson_z2`, `ahc`, `pbc_bloch`, `born_charges`, `piezo_tensor`) and `ffi/python/gdft/pbc/corr_solid.py` (`gdft.pbc.corr_solid`: `CorrSolidConfig`, `DMET`, `DMETResult`, `DMFT`, `DMFTResult`, `dftu_dudarev`, `dftu_liechtenstein`, `dftuv_intersite`, `dftu_project`, `dftu_unproject`, `dftuv_unproject`, `lowdin_projectors`, `lr_invert`, `lr_hubbard`, `lr_dft`, `dmet_bath`, `dmet_kspace_rdm1`, `dmet_hubbard`, `dmft_matsubara_grid`, `dmft_gloc`, `dmft_aim_ed`, `dmft_fit_bath`, `dmft_solve`, `bethe_dispersion`, `chain_dispersion`).
- Quantum Monte Carlo: `ffi/python/gdft/afqmc.py` (`gdft.afqmc`: `AFQMC` with `local_energy()`, `kernel()`, and `run()` supporting RHF, UHF, and multi-determinant CI/CASSCF trial wavefunctions over DF or explicit 3-index Cholesky integrals) and `ffi/python/gdft/qmc.py` (`gdft.qmc`: `VMC`, `DMC`, `QMCConfig`, `QMCResult`, `WfnEval`, `default_config`, `eval_wfn`, with `VMC.fit_jastrow()` for Stochastic Reconfiguration Pade Jastrow optimization).
- Zero-waste state reuse, serialization, and adversarial verification matrix: `mf.kernel(guess=prev_mf)` and `Optimizer.kernel(guess=prev_mf)` pass converged in-memory densities directly into `gdft_exec_scf` and `gdft_exec_opt`; `Mole`, mean-field objects, `G16Job`, `G16Result`, and `diel` results support `.to_dict()`, `.to_json()`, and `pickle`; `matrix/` runs the curated adversarial verification matrix (`uv run python -m matrix --out <dir>`) under full C-level span tracing.

```python
from gdft import dft, diel, g16, gto, hessian, qcschema, scf

mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp")
mf = scf.RHF(mol).density_fit().run()
grad = mf.nuc_grad_method().kernel()
mp2 = mf.MP2().run()
cc = mf.CCSD().run()
e_t = cc.ccsd_t()

ks = dft.RKS(mol, xc="b3lyp").PCM(solvent="water").dispersion("d3bj")
mol_opt = ks.optimize()
mf_opt = dft.RKS(mol_opt, xc="b3lyp").PCM(solvent="water").run(guess=ks)
harm = hessian.thermo.harmonic_analysis(mol_opt, mf_opt.Hessian().kernel())

# Structured G16Job, Shimazaki dielectric/DDH, and MolSSI QCSchema
job = g16.G16Job.from_mol(mol_opt, method="B3LYP", freq=True)
diel_res = diel.dielectric(mol_opt, method="B3LYP")
qc_res = qcschema.compute(
    {"driver": "energy", "model": {"method": "b3lyp", "basis": "def2-svp"}, "molecule": qcschema.qcschema_mol(mol_opt)}
)
```
