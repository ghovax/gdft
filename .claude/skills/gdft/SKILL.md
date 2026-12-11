---
name: gdft
description: >
  Verification, trace-driven matrix optimization, and <cluster> cluster benchmarking handbook for libgdft. Use for
  gdft development, PySCF oracle validation, matrix tracing, and cluster x86_64/AVX2 build or Gaussian 16 comparison.
---

# `gdft` Handbook

Use this skill for work on `libgdft` (`src/`, `include/`, `tests/`, `tests/matrix/`, `tools/`, `ffi/`, `docs/`) and for building, testing, and benchmarking on the <cluster> Group Slurm cluster.

## Goal and Oracle

- Expand and run a broad sample of molecules (`tests/matrix/molecules.py`) and Python FFI calculations (`tests/matrix/calculations.py`) under full C-level `gdft.trace` (`gdft_trc_*`) tracing with a 2 to 3 minute per-calculation timeout.
- Work through the resulting trace matrix (`benchmarks/<arch>.jsonl`, `tests.matrix.hotspots(...)`, and `traces/*.json`) to surface every failure, crash, timeout, non-convergence, accuracy discrepancy, and performance bottleneck, then analyze and resolve every issue at the root. Every calculation must converge (`0` unconverged, `0` errors, `0` timeouts) before a cycle closes.
- Push wall time and peak RAM down **relentlessly by multiple orders of magnitude with zero artificial ceilings** across **ALL categories** (pure & hybrid DFT, gradients/Hessians/opt/TS/freq, MP2/CCSD/CCSD(T)/ADC(2), TD-DFT/RT-TDDFT/NLR, 4c-DCB/X2C, multireference CASSCF/DMRG/SHCI/CASPT2, GFN2-xTB/PM7/QM-MM, EDA/topology, periodic PW/PAW/DFPT/GW/Wannier/DMFT/NC-Mag/GIPAW/NEGF, and AFQMC/VMC/DMC) — treating every `10x`, `100x`, or `1,000x` milestone strictly as an intermediate lower-bound checkpoint, NEVER a finish line — by systematically eliminating super-linear $O(N^2)$–$O(N^7)$ bottlenecks in favor of **universal linear $O(N)$ and sub-linear unified algorithms** ($O(N)$ CFMM/MARIJ + J-engine, $O(N)$ LinK/OCC-RI-K, $O(N)$ SP2/TRS2/Chebyshev purification, unified $O(N)$ local-orbital/DLPNO/PNO/Laplace MP2/CCSD/CCSD(T)/ADC(2)/SAPT, $O(N)$ density-matrix response, $O(N)$ space-time/Wannier GW & DFPT, and sparse local-orbital QMC) paired with full CPU SIMD (`NEON`/`AVX2+FMA3`) and GPU Ozaki FP64 (`Metal`/`CUDA`/`ROCm`) hardware-roofline execution, whenever it improves wall time and `peak_rss_mb` while holding `< 1e-6` oracle accuracy.
- Match or exceed PySCF accuracy (`< 1e-6` in the corresponding atomic or physical units, if not tighter) on the same basis, functional, grid, and geometry across every computed quantity, not only total and correlation energies (`< 1e-6 Ha`), but also excitation energies, nuclear gradients, Hessians, harmonic vibrational frequencies, NMR shieldings, polarizabilities, magnetizabilities, EPR tensors, dipoles, and all other derived properties and error bounds. Never relax accuracy to gain speed.
- Use PySCF and Gaussian 16 strictly as offline oracles; never call or link external quantum chemistry codes at runtime.
- Zero legacy or backward compatibility requirement: there is no requirement to preserve legacy APIs, old data layouts, compatibility shims, fallback paths, or historical implementation choices. You have full freedom to delete, replace, or rewrite any algorithm, solver, internal interface, or data structure from scratch whenever a cleaner or faster design exists, provided it stays accurate against the PySCF oracle.

## Testing and Matrix Commands

- Fast C unit tests: `ctest --test-dir build --output-on-failure -j` (completes in roughly 1 to 2 seconds).
- Fast Python unit and FFI contract tests: `uv run pytest tests/ -q` (completes in a few seconds).
- Keep `tests/` shallow and strictly in-memory (no `.chk` or temporary files, no heavy molecular suites).
- Run the verification matrix via CLI (`--out <dir>` is required; streams JSONL to stdout and `<dir>/<arch>.jsonl`, and saves each individual Chrome trace to `<dir>/traces/<mol>__<calc>.json`):
  - `uv run python -m tests.matrix --out <dir> [--workers N] [--timeout 180]` (if `<dir>` ends with `gdft-matrix`, the CLI automatically appends `-<commit>[-dirty]`)
- Use the Python API (`tests.matrix.select_molecules`, `tests.matrix.select_calcs`, `tests.matrix.build_matrix`, `tests.matrix.RunnerConfig`, `tests.matrix.run_matrix`, `tests.matrix.load_results`, `tests.matrix.hotspots`, `tests.matrix.load_pyscf_refs`, `tests.matrix.record_pyscf_refs`) for custom ordering (`row`, `col`, `complexity`, `custom`), filtering, basis overrides, and hotspot analysis.
- Regenerate or extend per-architecture reference files in `tests/matrix/refs/<host>.json` on demand via `tests.matrix.record_pyscf_refs(cells, threads=6)` so accuracy (`err_ha`) and `speedup` are recorded per architecture file (`tests/matrix/refs/epyc-7443.json`, `tests/matrix/refs/darwin-arm64.json`) without embedding architecture metadata inside the JSON.
- Adding a core molecule to `MOLECULES` automatically inherits matching `CALCULATIONS`; large-scale tiers (`intermediate_scale` for 60 to 350 atoms and `frontier_scale` for 500 to 1,022 atoms) are tag-scoped in `register_calc` so each atom-count regime runs its scientifically appropriate methods (pure DFT, RIJCOSX, gradients, GFN2-xTB, NDDO, QM/MM).
- Regenerate `ffi/python/gdft/_ffi.py` with `uv run python ffi/python/gdft/_gen.py` whenever public C headers in `include/` change.
- Sanitizer builds (in ignored build trees):
  - ASan and UBSan: `cmake -B build_asan -DCMAKE_BUILD_TYPE=Debug -DGDFT_ASAN=ON && cmake --build build_asan -j && ctest --test-dir build_asan --output-on-failure`
  - TSan: `cmake -B build_tsan -DCMAKE_BUILD_TYPE=Debug -DGDFT_TSAN=ON && cmake --build build_tsan -j && ctest --test-dir build_tsan --output-on-failure`

## Architectural and Engineering Standards

- **Relentless, unbounded multi-order-of-magnitude scaling, breakthrough-first mindset & direct sub-linear/linear collapse (zero artificial ceilings):** Never treat `10x`, `100x`, `1,000x`, PySCF, or any anchor-molecule target as a finish line — every milestone is strictly a lower-bound checkpoint on an open-ended trajectory toward physical/information-theoretic and hardware-roofline limits across the entire codebase. Prioritize **radical algorithmic and data-layout breakthroughs** over 5–15% incremental micro-tweaks, and never introduce new super-linear $O(N^2)$ to $O(N^7)$ prototypes to "fix later." Go **directly to unified sub-linear ($O(1)$ / $O(\log N)$ / $O(N^\alpha)$ with $\alpha < 1$) or linear $O(N)$ algorithms** — incremental-$\Delta D$/$\Delta \rho$/$\Delta F$/$\Delta q$ perturbed-support updates across SCF/AIMD/opt/RT-TDDFT/CPCM, spatially localized active-region/chromophore/defect domains for excited states, correlation, NMR/EPR/GIPAW, and response, hierarchical $O(\log N)$ / THC / ISDF / $\mathcal{H}$-matrix compression with cross-step reuse, $O(N)$ CFMM/MARIJ + J-engine, $O(N)$ LinK/OCC-RI-K, $O(N)$ SP2/TRS2/Chebyshev purification, unified $O(N)$ local-orbital/DLPNO/PNO/Laplace correlation, active-learning $\Delta$-ML/MLIP surrogates, and CPU SIMD + GPU Ozaki FP64 offload — **strictly measurement-gated** (adopted whenever head-to-head A/B proves better wall time and `peak_rss_mb` at `< 1e-6` accuracy, with zero fallback forks).
- **CPU first, ground-up vertical integration, zero pointer-punning & zero boolean-flag trampolines:** Focus on the CPU implementation first (keep `src/gpu/` cleanly separated behind `gdft_gpu_ops`) and keep every layer (`integrals`, `xc`, `scf`, `cc`, `mp2`, `grad`, `hess`, `td`, `opt`, `solv`, `mc`, `corr`, `prop`, `pbc`, `rel`, `embed`, `core`, `ffi`) vertically integrated from the ground up around clean, strongly typed C structs and explicit `enum` modes rather than fragmented across waves or bolted-on local patches. **Strictly forbidden:** smuggling structs behind `double *` or `void *` via magic-number/NaN tags (`memcpy` tag checks + casts), stacking positional boolean-flag forwarding wrappers (`init_foo(..., 0, 1)`), or extending a pre-existing architectural smell just because it was already in the file.
- **Zero fallback paths, zero size-threshold forks, zero hand-tuned magic constants & zero reward-hacking (Critical):** Every solver must run one unified, physically general, parameter-free algorithm across all chemistry and problem sizes. Never switch solvers based on molecule size (`natm`, `nao`, `ndet`, `npts`), thread count (`nthreads > 8`), element number (`Z > 18`), byte-budget thresholds, or hidden environment variables; never insert cache-vs-direct fallbacks, hand-tuned damping/occupation-mixing/trust-radius multiplier ladders (`alpha_f = 0.25/0.50`, `beta_mix = 0.4`, `damp = 0.7`, 7-threshold RFO ladders), hidden tolerance relaxations (`grid_floor`, silent `1e-5` residual floors), silent fixed-size truncations (`natm < 256`, `top < 128`, `f_cap`), test-case/molecule/element-overfitted branches, silent `NaN`/error clamping, or unconditional/fake `converged = 1` flags when an iterative solver hits `maxit` or fails its residual criterion. Replace every heuristic tuning ladder with a mathematically general first-principles method (exact/Armijo energy & free-energy $A = E - TS$ line search, coupled ADIIS/EDIIS + Trust-Region Augmented Hessian / SOSCF, preconditioned GMRES/Krylov, textbook Nocedal–Wright trust-region + exact secular RFO, Eisenstat–Walker inexact-Newton bounds, and "one meaning per number" centralized job/config tolerances). Keep only exact, branch-free physical sparsity (Schwarz screening for integrals, spatial grid-block screening for XC) paired with dense BLAS-3 and SIMD kernels.
- **Explicit `enum` modes & zero boolean-overloaded structs:** Never overload a single `0`/`1` boolean field for distinct physical modes or stack positional boolean flags (`foo(..., 1, 1, 0)`); use strongly typed `enum` and bitmask types (`gdft_scf_init_mode`, `gdft_jk_flags`) routed vertically through core drivers (`gdft_job_run`, `gdft_scf_run`, `gdft_grid_init_job`, `gdft_linalg.h`, `gdft_krylov_*`, `gdft_fft.h`) with zero duplicated call-site `if/else` reconstruction forks.
- **Full structural freedom, pure Gaussian-free C11 `libgdft`, thin Python `gdft.g16` extension, and drastic LOC reduction:** Delete, rename, move, split, merge, and reorganize files freely to eliminate dead code, duplicate drivers, overlapping fallbacks, and unnecessary complexity in favor of a plain, streamlined implementation. Keep `libgdft` 100% pure Gaussian-free C11 (zero `app/`, zero `src/pgauss/`, zero `libgdft_g16`), and keep Gaussian 16 tooling (`solvents`, `logparse`, `formchk`, `parser`, `zmat`, `runner`, `logfmt`) as a thin pure-Python extension (`gdft.g16`) over the PySCF-style `gdft` Python library while compiled C11 `libgdft` remains 100% of the computational core.
- **Modular functions (`<= 250 LOC` max per C function) and zero trampoline wrappers:** Decompose multi-stage computations into cohesive, single-responsibility `static` helper functions (`<= 250 LOC` max per C function) and modular Python packages along natural mathematical and computational stage boundaries (avoiding monolithic functions or giant single-file modules). Never create pointless pass-through `foo` to `foo_impl` or positional boolean-flag forwarding wrappers; place implementations directly in the target function.
- **Strict physics-only public API boundary (all physics and accuracy knobs exposed; zero hardware, memory-budget, or cache-tiling knobs):** Expose every **physics and numerical-accuracy parameter** that affects the mathematical model, convergence, or numerical result (max iterations, convergence tolerances, integral and grid screening cutoffs, DIIS subspace depth, damping and level-shift parameters, smearing, grid accuracy) on public job and config structs (`include/gdft_drv.h`, `include/gdft/*.h`, and Python FFI) initialized centrally (`gdft_job_init` and config init) with clean power-of-2/10 defaults. Never expose — or artificially throttle with — memory-budget caps (`max_memory`, `mem_budget_bytes`, `stream_cache_bytes`, `xc_cache_bytes`, `mp2_batch_bytes`), LRU-cache slots/budgets, or hardware micro-kernel tiling/panel knobs (`df_ex_panel_bytes`, `cc_bblk_t`, `mp2_occ_tile_bytes`); achieve low peak RAM purely through mathematically superior $O(N)$ / L2-resident streaming algorithms while using available hardware resources in full form.
- **Atomic units internally and external Pint boundaries:** Use atomic units (Hartree, bohr, elementary charge times bohr) inside all C11 kernels; users create their own standard `pint.UnitRegistry()` externally, and `gdft` accepts any `pint.Quantity` at Python boundaries via duck-typing while keeping internal CODATA float64 constants strictly private in `gdft._units` (no public `gdft.units` module or custom `from_au`/`to_au`/`quantity` wrappers).
- **Adversarial, production-grade full-spectrum matrix coverage and stress amplification via Python FFI:** Keep `tests/matrix/molecules.py` and `tests/matrix/calculations.py` lean, non-redundant, and chemically diverse across the periodic table (`Z=1..86`, including 5d metals and `GenECP` dicts), basis sets (Pople Cartesian `6D/10F`, high-L `def2-tzvp`/`def2-qzvp`/`cc-pvqz`, diffuse `daug-cc-pvdz`, `epr-iii`, all ECP families), XC/UPF/PAW potentials, realistic Gaussian 16-style compound workflows, **realistic proteins and biomolecular workflows** (miniproteins, $\alpha$-helices/$\beta$-hairpins, solvated enzyme active sites, protein-ligand complexes with QM/MM, dispersion-corrected CPCM/SMD DFT, ligand-binding EDA/counterpoise, and solvated GFN2-xTB/GBSA), strictly asymmetric (`C1` / low-symmetry, non-reducible) geometries (chiral catalysts, mixed-ligand organometallics, asymmetric transition states, disordered solvent shells, distorted bioinorganic sites, and `P1` low-symmetry solids where symmetry reduction cannot simplify the problem), and multi-scale tiers (`intermediate_scale` 60 to 350 atoms and `frontier_scale` 500 to 1,022+ atoms) through the PySCF-like Python FFI API. Expand the matrix on every cycle to cover every newly added capability and **scale up complexity across the board so no category hides behind tiny toy systems** — adding larger realistic `C1` molecules for EOM-CCSD/UCCSD/CCSD(T)/DLPNO-CCSD(T)/ADC(2)/DF-MP2, production-scale AFQMC walker/step counts on larger molecules, larger `16–64+` atom `P1` PBC supercells with denser k-meshes and higher PW cutoffs for PW-PBE/stress/GW-BSE/DFPT, more `def2-tzvp`/`def2-qzvp` medium-to-large organic/organometallic/biomolecular systems, and deliberately multiplying non-redundant stress cases in every regime still above `1s` wall time to expose and crush every scaling wall while pruning trivial duplicates.
- **No meta-comments, operational slang, numbered section comments, or legacy-history comments:** Write only timeless comments that state what the math or code currently does. Never include numbered phases, stages, steps, waves, numbered section comments (`# 1.`, `// 1.`, `/* 1.`), ticket or batch codes (such as `Stage 3`, `Phase 2`, `Step 1.2`, `B017`, `B1`, `B2`), ASCII divider banners, or changelog prose describing what used to be there or what was replaced or removed. Apply the same rule to every struct, field, function, parameter, and file identifier: use precise scientific/technical domain names (e.g. `gdft_scf_state`, `gdft_scf_init_mode`) rather than operational/meta slang (`warm`, `cold`, `fast`, `slow`, `cached`, `reuse`, `reusable`, `fallback`, `helper`, `wrapper`, `clean`, `legacy`) or evolutionary suffixes (`_refined`, `_v2`, `_v3`, `_new`, `_impl`, `_ext`). Follow compact C and PySCF naming conventions: avoid English conjunctions or prepositions (`_and_`, `_of_`, `_for_`, `_with_`, `_to_`, `_from_`) inside function names (prefer compact technical names such as `grad`, `vjp`, `kernel`, `nuc_grad_method`).
- **100% public C header, Python API, reference catalog, and Markdown documentation sync:** Every public declaration in `include/gdft/*.h` and every public module, class, function, and method in `ffi/python/gdft/**/*.py` (excluding generated `_ffi.py`) must carry accurate docstrings covering parameters, return values, and units or defaults. Keep `docs/` (`architecture.md`, `performance.md`, `api.md`, `g16.md`, and complete reference catalogs of ALL supported basis sets from `basis/`, ECPs/pseudopotentials, XC functionals, solvents, and methods) in **100% machine-verified sync** with the C and Python code in uniform canonical lowercase (lists rather than long paragraphs, zero arrow characters, no arbitrary line wraps, no benchmark timings in prose).
- **Portable-first C11, relentless multi-order-of-magnitude peak RAM collapse across all axes, and strict metric priority order:** Every hot kernel must build with 0 warnings under `-Wvla`, provide a portable `#else` C11 scalar path alongside `#if defined(__aarch64__) && defined(__ARM_NEON)` and `#elif defined(__AVX2__) && defined(__FMA__)`, guard POSIX/Windows APIs cleanly (`_WIN32`), keep `#pragma omp for` unconditional across threads, and eliminate multi-GB RAM blowups across **all** scaling axes — basis cardinality/diffuseness (`TZ`/`QZ`/`aug`/`6D10F`), atom count (`60–2,000+`), correlation/CI/walker rank (materialized $O(N_{\text{aux}} N_{\text{ao}}^2)$ 3c DF tensors & $O(N^4)$ intermediates), derivative/Krylov/NLR multiplicity ($3N_{\text{atm}}$ CPHF/Hessian & Davidson subspaces), grid/PW/FFT/k-mesh/solvent caches (global `(npts, nao)` XC/COSX caches), 2c/4c spinor bloat, and per-thread/arena/LRU-cache retention — via L2/L3-resident tiled streaming, sparse local-domain storage, bounded per-thread scratch, and tight `gdft_arena` reclamation, optimizing in strict priority order: (1) `< 1e-6` oracle accuracy, (2) relentless, unbounded multi-order-of-magnitude wall-time speedup via linear $O(N)$ / sub-linear algorithms toward the physical & hardware roofline, (3) relentless, unbounded multi-order-of-magnitude `peak_rss_mb` peak RAM collapse toward the minimal physical working set across all axes (with zero artificial ceilings).
- **Pure kernels, zero environment-variable side channels, and thread/fork-safe Python↔C parallelism:** Never pass or toggle solver options through `os.environ` mutations or custom `GDFT_*` `getenv` calls (`GDFT_COSX`, `GDFT_CAS_SOLVER`, `GDFT_TDDFT_RIS`, `GDFT_NO_PIN`, etc.); every option flows strictly through explicit C struct fields and Python arguments. Centralize one unified thread resolver defaulting to full hardware cores across all Python entry points (zero stray `nthreads=1` defaults), guard C runtime BLAS-thread/pinning state for safe concurrent `ThreadPoolExecutor` calls, and maintain `fork()` safety (`os.register_at_fork` / `pthread_atfork`).
- **Staged optimization hierarchy and terminal LLVM IR inspection:** Always optimize strictly top-down so low-level micro-tuning never crowds out or locks in inferior algorithms: (1) asymptotic complexity collapse ($O(N^2)$ to $O(N^7)$ replaced by unified linear $O(N)$ or sub-linear algorithms), (2) data layout, `peak_rss_mb` collapse, and cache/arena tiling, (3) BLAS-3 or GPU Ozaki FP64 offload and OpenMP load balance, and (4) **only after all higher-level algorithmic, layout, and offload avenues are exhausted**, systematically inspect generated **LLVM IR (`-S -emit-llvm`)** and compiler optimization remarks (`-Rpass=loop-vectorize`, `-Rpass-missed=loop-vectorize`, `-Rpass-analysis=loop-vectorize`, `-Rpass=loop-unroll`) on the surviving hot inner loops to eliminate missed vectorizations, pointer-aliasing barriers (`restrict`), branch or register-spill overhead, scalar `libm` calls, and sub-optimal FMA or load-store codegen.
- **Swarm onboarding, `/python` skill mandate, owner-verified matrix proofs, laptop thermal discipline, two-tier audits, and commit discipline:** Every agent MUST read and follow the `/python` skill (`$HOME/.gemini/config/skills/python/SKILL.md` — batching all independent reads, searches, edits, and checks into maximally dense, minified speculative Python scripts via `uv run --no-sync python`, with zero raw `grep`/`rg`/`sed`/`cat`/`ls`/`find` or under-batched probe chains), never switch models, and read `$HOME/.gemini/config/skills/python/SKILL.md`, this handbook, and the master implementation plan's Non-Negotiable Standards as its very first step before writing code. **Owner-verified matrix proof:** every worker owning a convergence, scaling, or algorithmic fix MUST run the exact impacted `tests.matrix` cases head-to-head against `main` (reporting `wall_s`, `peak_rss_mb`, `conv=True`, and oracle `err_ha`), never relying solely on toy unit tests. **Laptop thermal & resource budget:** run concurrent coding in throttled waves of 4–5 workers (`cmake --build build -j2` and `OMP_NUM_THREADS=1..2` inside workers, zero overlapping 8-thread benchmarks across concurrent workers); full-core (`8T`) benchmarks run strictly one-at-a-time in `@bench` when 0 other workers are active. Pair every commit with independent testing (`verifier`: Release build, CTest, pytest, ASan/UBSan, PySCF accuracy and timings) and strict, rational pre-merge code auditing (`code-auditor`: ground-up vertical integration across shared core primitives such as `gdft_fft.h`, `gdft_linalg.h`, `gdft_krylov_*`, `gdft.ad`, `gdft.GDFTCalculator`, zero bypassed core drivers or duplicated call-site forks, zero hand-tuned magic constants or damping ladders, zero pointer-punning/magic-tag type smuggling, zero boolean-overloaded structs or stacked positional boolean flags, zero operational/meta-slang identifiers, zero Python `_cache_*`/`chkfile`, zero extending legacy smells, anti-reward-hacking & truthful 100% convergence, `<= 250 LOC` modularity, 100% C/Python docstrings, strict physics-only API, zero fallbacks or env-vars, and roofline headroom). Use plain engineering severity labels (**Critical**, **Blocking**, **Minor** — never P0/P1/P2 jargon). After every cycle merges, run multiple fresh, read-only independent post-cycle retrospective auditors (vertical integration, algorithmic forks & magic tuning constants, C11 core, Python FFI + full `pytest`, docs/examples/hygiene — zero shared context with authors or `code-auditor`), repeat fix-and-reaudit loops until ALL auditors report `0 Critical / 0 Blocking / 0 Minor`, run an uncontended benchmark sweep into `benchmarks/<arch>.jsonl`, update `docs/benchmarks.md` with the current commit's absolute measurements, exact machine/hardware/parallelism configuration, and results tables (strictly zero cycle numbers, previous-iteration comparisons, failure-reporting lines, `"matrix cells"` meta-commenting, or `Converged` columns), prune `/tmp/gdft*` retaining only the latest 10 benchmark runs, and compact all completed cycles into the master plan history table. Match repository commit style: imperative, capitalized subject line without `feat:` or `fix:` prefixes, and concise `- ` body bullets stating what changed, why, and measured numbers.

## Unifying Architectural Pillars (Long-Horizon Roadmap)

- **Strict numerical provenance & canonical library string conventions:** Make basis conventions (spherical 5D/7F vs Cartesian 6D/10F), integration grids, screening cutoffs, and solver tolerances explicit, immutable configuration objects initialized in one place (`gdft_job_init` and Python FFI) so there are no silent cross-code traps. Enforce ONE canonical casing/naming standard across `README.md`, `docs/`, `tests/matrix/`, `tests/`, and Python APIs matching the underlying libraries (`libxc` lowercase XC names like `"pbe"`, `"b3lyp"`, `"pbe0"`, `"wb97x-d"`; Basis Set Exchange lowercase basis names like `"def2-svp"`, `"def2-tzvp"`, `"cc-pvdz"`, `"sto-3g"`, `"6-31g*"`; lowercase solvent names), while normalizing case-insensitively at user input boundaries.
- **Unify around density fitting (RI) and matrix-free operator interfaces:** Build molecular GTOs, periodic solids (PBC), excited states (TD-DFT, response, GW), and future GPU backends on shared three-index DF (RI) primitives and clean matrix-free operator actions (`matvec`).
- **First-class differentiability:** Expose clean forward and reverse derivative rules for core integral and XC primitives alongside implicit differentiation hooks through iterative solvers (SCF, Davidson, CPHF) rather than hand-deriving every new method from scratch.
- **Composable backend-agnostic and ML-physics interfaces:** Keep the Python FFI composable with external array and ML ecosystems (Python Array API, PyTorch, JAX, custom ML-XC functionals inside SCF, MLIPs, and ASE calculators) through zero-overhead tensor, density, and grid plugin hooks.
- **Interoperate rather than reimplement everything:** Own the ultra-fast core electronic structure engine (integrals, XC, SCF, DF, TD-DFT, response, correlation, PBC, AD primitives) and plug cleanly into specialized dynamics, sampling, and multiscale ecosystems instead of building a giant monolith.

## Core Constraints

- Hot numerical loops live in compiled C11 under `src/`; CPU arrays and kernels are `float64` (only `src/gpu/` and `src/scf/scf_ctrl.c` MLP weights use `float32`).
- No hot-path `malloc` (use `gdft_scratch.h` and `gdft_arena.h`); kernels are pure (no `stdio`, no global mutable state, traced only via `gdft_trc.h`).

## Performance Diagnostics

When chasing hotspots surfaced by the trace matrix, useful diagnostics to inspect include:

- Compiler vectorization and LLVM IR: pass `-Rpass=loop-vectorize`, `-Rpass-missed=loop-vectorize`, `-Rpass=loop-unroll`, or `-S -emit-llvm` on hot kernels to verify SIMD vector width, FMA contraction, and absence of missed vectorizations or scalar libm calls inside inner loops.
- Resource and memory management: check `peak_rss_mb` in `results.jsonl`, trace dropped-event counts, scratch/arena reuse (`gdft_scratch.h`, `gdft_arena.h`), and cache/NUMA locality on large allocations.
- Threading and BLAS utilization: verify multi-core scaling and check for OpenMP/BLAS oversubscription (`OMP_WAIT_POLICY=PASSIVE`, `OPENBLAS_NUM_THREADS`, `gdft_blas_single_thr()` inside parallel regions, and load balance across threads).

## Cluster Benchmarking and Gaussian 16 Comparison

Use the <cluster> Group Slurm cluster for real wall-time measurements, high-core scaling, full matrix sweeps, and Gaussian 16 comparisons rather than a thermally constrained laptop.

### Safety and Etiquette

- Respect the shared cluster: never run destructive commands, kill other users' jobs, or modify system files.
- Keep concurrent jobs bounded (at most 5 to 10 short jobs at a time) and check idle partitions with `sinfo` before submitting.
- Keep scratch and benchmark workspaces inside `/tmp` on compute nodes (`mktemp -d /tmp/gdft-XXXXXX`) and clean up on exit.

### Connection and Hardware

SSH keys are configured with passphrases in macOS Keychain (`ssh -o BatchMode=yes`).

| Location | Host | Command |
| --- | --- | --- |
| On campus (direct) | `<cluster-host>` (`<login-node>`) | `ssh -o BatchMode=yes <user>@<cluster-host>` |
| Off campus (FortiClient VPN and jump host) | `<cluster-host>` (`<login-node>`) via `<jump-host>` | Connect FortiClient VPN, then `ssh -J <jump-user>@<jump-host> <user>@<cluster-host>` |

| Node class | Hostnames / Partitions | CPU | Cores / RAM | SIMD |
| --- | --- | --- | --- | --- |
| Login node | `<login-node>` | Dual-socket Intel Xeon Gold 5220R (24 cores/socket) | 48 physical (96 logical) | AVX-512, AVX2, FMA |
| Compute nodes | `<compute-node-01>`..`<compute-node-09>` (`r01`..`r09`) | Dual-socket AMD EPYC 7443 (Milan / Zen 3, 24 cores/socket, 256 MiB L3 across 8 CCDs) | 48 physical (`ThreadsPerCore=1`), 190 GB RAM | AVX2, FMA3, BMI2 (no AVX-512) |

- Always compile (`-march=native`) and benchmark on a compute node via `sbatch` (never `srun`, never on `<login-node>`), since `<login-node>` is AVX-512 Xeon while compute nodes are AVX2-only EPYC Zen 3.

### Running the Matrix on Compute Nodes (`<cluster-scratch>`)

- Use `<cluster-scratch>` as the shared cluster scratch/output directory so both `<login-node>` and compute nodes (`r01`..`r09`) can inspect `results.jsonl`, individual `traces/*.json`, and the Slurm log live without touching `$HOME`.
- Before launching a new cluster matrix run, clean up previous entries in `<cluster-scratch>` owned by `$USER`:
  `find <cluster-scratch> -maxdepth 1 -mindepth 1 -user "$USER" -exec rm -rf {} +`
- Always pass `--no-project --with numpy` and `PYTHONPATH="$REPO:$REPO/ffi/python"` to `uv run` on compute nodes so `uv` uses the already-built `Release` shared libraries in `$REPO/build` and avoids triggering a `ninja` rebuild against NFS clock skew:
  ```sh
  ssh -o BatchMode=yes <user>@<cluster-host> "sbatch --wait -p r01 -n 1 -c 48 --mem=64G -t 15 -o <cluster-scratch>/gdft-matrix-%j.out --wrap='
    set -eu
    REPO=<cluster-home>/libraries/gdft
    export PYTHONPATH="\$REPO:\$REPO/ffi/python"
    cd "\$REPO"
    \$HOME/.local/bin/uv run --no-project --with numpy python -m tests.matrix --out <cluster-scratch>/gdft-matrix --workers 24 --timeout 180
  '"
  ```

### Building and Testing on Compute Nodes

The cluster checkout lives at `<cluster-home>/libraries/gdft`.

1. Inspect idle partitions and fast-forward `main`:
   ```sh
   ssh -o BatchMode=yes <user>@<cluster-host> "sinfo -o '%P %a %l %D %C %m %N' && git -C <cluster-home>/libraries/gdft pull --ff-only origin main"
   ```
2. Build natively on an idle compute node (`r01`..`r09`) and run CTest inside `/tmp`:
   ```sh
   ssh -o BatchMode=yes <user>@<cluster-host> "sbatch --wait -p r05 -n 1 -c 48 --mem=64G -t 15 -o /tmp/gdft-build-%j.out --wrap='
     set -euo pipefail
     REPO=<cluster-home>/libraries/gdft
     WORK=\$(mktemp -d /tmp/gdft-XXXXXX)
     trap \"rm -rf \$WORK\" EXIT
     cmake -S \"\$REPO\" -B \"\$REPO/build\" -DCMAKE_BUILD_TYPE=Release
     cmake --build \"\$REPO/build\" -j 48
     cd \"\$WORK\"
     OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=4 ctest --test-dir \"\$REPO/build\" --output-on-failure -j 24
   '"
   ```

### Gaussian 16 Baseline Comparison

- `~/.bashrc` sources `<cluster-home>/library/g16/profile.sh` on line 1 (custom optimized rebuild `<cluster-home>/library/g16/bin/g16`).
- To benchmark stock Gaussian 16 (`/opt/g16/g16`), bypass `~/.bashrc` and source `/opt/g16/bsd/g16.profile` with an isolated `GAUSS_SCRDIR`:
  ```sh
  env -i HOME="$HOME" USER="$USER" PATH="/usr/local/bin:/usr/bin:/bin" \
    bash --noprofile --norc -c '
      export g16root=/opt
      export GAUSS_SCRDIR=/tmp/g16-scr-$$
      mkdir -p "$GAUSS_SCRDIR"
      source /opt/g16/bsd/g16.profile
      which g16
      g16 < input.gjf > output.log
      rm -rf "$GAUSS_SCRDIR"
    '
  ```
- Run `./build/g16` and `g16` serially on the same compute node on identical `.gjf` inputs with matched core counts, memory, basis, functional, grid, and tolerances; record the git commit hash with every timing ratio.

## Git and Workflow

- Use the `/python` skill for repository operations.
- Land atomic commits directly on `main` using explicit file paths (never `git add -A`, never push the repository), with imperative capitalized messages stating why the change is right.
- Require a clean build, CTest, and pytest pass before committing.
