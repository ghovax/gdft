---
name: gdft
description: >
  Verification, trace-driven matrix optimization, and benchmarking handbook for libgdft. Use for
  gdft development, PySCF oracle validation, matrix tracing, and Gaussian 16 comparison.
---

# `gdft` Handbook

Use this skill for work on `libgdft` (`src/`, `include/`, `tests/`, `tests/matrix/`, `tools/`, `ffi/`, `docs/`).

## Priority Order & Anti-Pattern Generalization Mandate

- **Four-pillar priority order:**
  1. `< 1e-6` oracle accuracy vs PySCF/G16 across every computed quantity (never relax accuracy for speed).
  2. `100.0%` convergence across every case (`0` unconverged, `0` errors, `0` timeouts).
  3. Hardware-roofline wall time via unified linear $O(N)$ or sub-linear ($O(\log N)$/$O(1)$) algorithms paired with SIMD and GPU Ozaki FP64, driving continuous orders-of-magnitude (`100x–1000x+`) speedups all the way to the machine's memory-bandwidth and FLOP roofline.
  4. Minimal physical working-set `peak_rss_mb` across all scaling axes via L2/L3-resident streaming (`0` hot-path `malloc`).
- **Generalize every anti-pattern class (never treat examples as a literal string list):** Eradicate the **entire underlying structural class** across `src/`, `include/`, `ffi/`, `tests/`, `docs/`, and `examples/`:
  - **Algorithmic forks & non-linearities:**
    - Size, thread, element, density, or byte-budget switches (`natm >`, `nao >`, `nthreads > 8`, `Z > 18`, `<< 20`).
    - Cache-vs-direct fallbacks and solver/SOSCF/accelerator lockouts.
    - Super-linear $O(N^2..N^7)$ materializations (`(naux, naux)`, `(npts, nao)`, `(nfit, oo)`, `O^2 V^2`, dense supercells).
  - **Hand-tuned magic constants & heuristic ladders:**
    - Fixed damping, mixing, occupation, or trust-radius ladders (`alpha_f`, `beta_mix`, `damp = 0.7`, multi-tier ladders) and iteration/error switching hacks.
    - Hidden tolerance relaxations (`grid_floor`, silent floors) and local magic tolerances.
    - Replace with parameter-free first-principles solvers (exact/Armijo energy & free-energy $A = E - TS$ line search, coupled ADIIS/EDIIS + trust-region SOSCF, preconditioned GMRES/PCG, Nocedal–Wright trust-region + exact secular RFO, Eisenstat–Walker forcing).
  - **Vertical-integration bypasses & leftovers:**
    - Bypassing core drivers/primitives (`gdft_job_run`, `gdft_scf_run`, `gdft_grid_init_job`, `gdft_linalg.h`, `gdft_fft.h`, `gdft_krylov_*`, `gdft_diis_extrap`, `gdft_fock_op`) with duplicated call-site `if/else` forks or ad-hoc LU/Jacobi/Cholesky/DIIS silos.
    - Stateless per-call C11 rebuilds in repeated-call APIs.
    - Leftover dead/superseded helpers, fields, wrappers, or obsolete tests (Zero-Leftovers Cleanup Gate).
  - **Silent caps, safety & concurrency bugs:**
    - Fixed-size truncations (`128`/`256`/`512`/`4096`), `abort()`, unchecked `malloc`/`gdft_take`, hot-path `malloc`, or silent OOM skips.
    - Conditional OpenMP `if(...)` or `#pragma omp for` inside `if`/`else`, `getenv`/`os.environ` side channels, or fake `converged = 1`.
  - **Type, API & Python-boundary leaks:**
    - Boolean-overloaded structs (use explicit `enum`), stacked positional boolean flags (`foo(..., 1, 1, 0)`), and pointer-punning.
    - Hardware/memory-budget API knobs (`max_memory`, tile bytes) and wrappers shadowing external libraries (`ase`, `pint`).
    - Silent defaults or C-only solver knobs (`max_iter`, tolerances, screening cutoffs, thresholds) missing from the Python API surface.
    - Python hot numerics (`np.einsum`, `scipy.linalg`, Python loops), Python `_cache_*`/`chkfile` side-channels, or incomplete PySCF explicit-`dm`/ECP semantics.
  - **Naming, comment & doc hygiene:**
    - Operational/meta-slang (`custom`, `warm`, `cold`, `fast`, `slow`, `cached`, `reuse`, `fallback`, `helper`, `wrapper`, `clean`, `legacy`, `refined`, `fin`, `_v2`/`_impl`/`_ext`; prefer exact technical names like `xc_cb`/`xc_eval` while preserving upstream API identifiers such as `jax.custom_vjp`).
    - Prepositions/conjunctions in function names (`_and_`/`_of_`/`_for_`/`_with_`/`_to_`/`_from_`) and verbose sentence test names (`> 36` chars).
    - Numbered comments (`# 1.`, `// 1.`), `P0`/`P1`/`P2` labels (use `Critical`/`Blocking`/`Minor`), arrows in Markdown/docstrings, `\n`-joined multi-line strings (use `"""..."""`), non-canonical uppercase XC/basis strings, `"matrix cells"`/cycle meta-prose, and absolute user home paths.
- **Compiled C11 `float64` core & zero legacy constraints:** Every hot loop and numerical contraction lives in pure C11 under `src/` in `float64` (only `src/gpu/` uses FP32 hardware primitives with Ozaki FP64 refinement), traced only via `gdft_trc.h`, with full freedom to delete or rewrite superseded designs. Use PySCF and Gaussian 16 strictly as offline oracles.

## Closed-Loop Operational Procedure

1. **Orthogonal fresh read-only audits** (never reusing stale long-context auditors):
   - Vertical integration & zero-leftovers cleanup.
   - Non-linearity & asymptotic complexity (core/DFT, response/correlation, PBC/embedding/Python).
   - Algorithmic forks, silent caps & hand-tuned magic constants.
   - PySCF/ASE/Pint/VASP/G16 API semantics & stateless per-call rebuilds.
   - C11 safety/portability/LLVM-IR roofline & Python/tests/docs/naming hygiene.
2. **Disjoint vertical breakthrough waves:**
   - Throttled waves of 4 workers (`cmake --build build -j2`, `OMP_NUM_THREADS=1..2`, disjoint `workspace:"share"`).
   - Implement shared fixes once at the lowest C11 core layer so every method above inherits the gain automatically; delete 100% of superseded code immediately.
3. **Owner-verified matrix proof & two-tier gates:**
   - Every convergence, scaling, or algorithmic commit runs exact impacted `tests.matrix` cases head-to-head against `main` (`wall_s`, `peak_rss_mb`, `conv=True`, oracle `err_ha`).
   - Passes a rotated fresh `code-auditor` (`0 Critical / 0 Blocking / 0 Minor`) and `verifier` (Release `0`w, `-U_OPENMP` & `-U_OPENMP -U__ARM_NEON` `0`w, `ctest` 100%, ASan clean, `ruff`, `py_compile -W error::SyntaxWarning`, strictly in-memory `pytest`).
4. **Repeat to full green, then benchmark:**
   - Repeat steps 1–3 on selective problematic cases until all fresh independent retrospective auditors report `0 Critical / 0 Blocking / 0 Minor` and selective cases converge with breakthrough speedups.
   - Run the uncontended full-core (`8T`) `@bench` sweep alone into `benchmarks/<arch>.jsonl`, update `docs/benchmarks.md` (Peak RSS in GB, sorted slowest-first, zero `Converged` columns / failure-reporting lines / `"matrix cells"` / cycle refs), prune `/tmp/gdft*` retaining the latest 10 runs, and compact the cycle into the master plan.

## Architectural & Anti-Pattern Standards

- **Vertical integration & zero forks (Critical):** One unified, parameter-free algorithm per solver routed through shared core drivers (`gdft_job_run`, `gdft_scf_run`, `gdft_grid_init_job`, `gdft_linalg.h`, `gdft_fft.h`, `gdft_krylov_*`, `gdft_diis_extrap`, `gdft_fock_op`). Forbidden: duplicated call-site `if/else` reconstruction forks, size/thread/element/byte-budget solver switches (`natm >`, `nthreads > 8`, `Z > 18`, `<< 20`), cache-vs-direct fallbacks, SOSCF/accelerator lockouts, hand-tuned damping/mixing/trust-radius ladders (`alpha_f`, `beta_mix`, `damp = 0.7`, multi-tier ladders), hidden tolerance relaxations (`grid_floor`, silent floors), silent fixed-size truncations (`128`/`256`/`512`), pointer-punning, or fake `converged = 1`.
- **Explicit `enum` modes & physics-only API:** Never overload `0`/`1` integers for distinct physical modes or stack positional boolean flags (`foo(..., 1, 1, 0)`); use explicit `enum`/bitmask types. Expose only physics/accuracy knobs (zero memory-budget, LRU-cache, or tile knobs). Keep internal units in atomic units and accept duck-typed external `pint.Quantity` (`0` public `gdft.units`). Interoperate directly with real `ase.calculators.calculator.Calculator` (`gdft.GDFTCalculator`), `pandas`/`numpy`/`scipy`, and thin pure-Python `gdft.g16`/`gdft.vasp` front ends.
- **Zero Python caches & env-var side channels:** Never retain `_cache_*`/`_mo_cache`/`chkfile` on Python objects or mutate `os.environ` / read `GDFT_*` `getenv` vars. Keep `#pragma omp for` unconditional (`0` `if(...)` clauses, `0` nesting inside `if`/`else`), guard BLAS thread clamps, and keep every touched C function `<= 250 LOC`.
- **Compact technical naming & docs sync:** Use scientific domain names (`gdft_scf_state`, `gdft_scf_init_mode`) and canonical lowercase strings (`"b3lyp"`, `"pbe"`, `"def2-svp"`, `"6-31g*"`). Forbidden: operational/meta-slang (`warm`, `cold`, `fast`, `slow`, `cached`, `reuse`, `reusable`, `fallback`, `helper`, `wrapper`, `clean`, `legacy`, `_v2`/`_v3`/`_impl`/`_ext`), prepositions/conjunctions in function names (`_and_`, `_of_`, `_for_`, `_with_`, `_to_`, `_from_`), numbered section comments (`# 1.`, `// 1.`), `P0`/`P1`/`P2` labels (use `Critical`/`Blocking`/`Minor`), arrows in Markdown/docstrings, `\n`-joined multi-line strings (use `"""..."""`), and absolute user home paths. Keep `include/`, `ffi/`, `docs/`, and `examples/` in 100% sync.
- **Optimization hierarchy:** (1) asymptotic collapse ($O(N^2..N^7)$ to linear $O(N)$ / sub-linear), (2) data layout & `peak_rss_mb` collapse, (3) BLAS-3 / SIMD (`NEON`/`AVX2`/portable `#else`) / GPU Ozaki FP64, (4) LLVM IR (`-S -emit-llvm`, `-Rpass-missed=loop-vectorize`) on surviving hot loops.

## Testing, Matrix & Diagnostics

- **Python workflow:** Always use the `/python` skill (`uv run --no-sync python`, zero raw `grep`/`rg`/`sed`/`cat`/`ls`/`find`).
- **Unit & sanitizer suites:**
  - C unit tests: `ctest --test-dir build --output-on-failure -j`
  - Python tests (strictly in-memory, `0` disk writes): `OMP_NUM_THREADS=2 uv run --no-sync pytest tests/ -q`
  - Regenerate FFI bindings after any `include/` edit: `uv run --no-sync python ffi/python/gdft/_gen.py`
  - ASan/UBSan: `cmake -B build_asan -DCMAKE_BUILD_TYPE=Debug -DGDFT_ASAN=ON && cmake --build build_asan -j2 && ctest --test-dir build_asan --output-on-failure`
  - TSan: `cmake -B build_tsan -DCMAKE_BUILD_TYPE=Debug -DGDFT_TSAN=ON && cmake --build build_tsan -j2 && ctest --test-dir build_tsan --output-on-failure`
- **Verification matrix (`tests/matrix/`):**
  - CLI: `uv run --no-sync python -m tests.matrix --out <dir> [--workers N] [--timeout 180]` (writes `<dir>/<arch>.jsonl` and `<dir>/traces/*.json`; per-arch PySCF refs live in `tests/matrix/refs/<host>.json` with no host key inside the JSON).
  - Python API: `tests.matrix.{select_molecules,select_calcs,build_matrix,RunnerConfig,run_matrix,load_results,hotspots,load_pyscf_refs,record_pyscf_refs}`.
  - Coverage: `Z=1..86`, GenECP dicts, 6D/10F, high-L (`def2-tzvp`/`def2-qzvp`/`cc-pvqz`), diffuse (`daug-cc-pvdz`, `epr-iii`), UPF/PAW, proteins/biomolecules (QM/MM, CPCM/SMD, EDA, GBSA), strictly asymmetric `C1`/`P1` systems, `intermediate_scale` (60–350 atoms), and `frontier_scale` (500–2,163+ atoms).
- **Performance diagnostics:**
  - Vectorization & LLVM IR: `-Rpass=loop-vectorize`, `-Rpass-missed=loop-vectorize`, `-Rpass=loop-unroll`, `-S -emit-llvm`.
  - Memory & threading: check `peak_rss_mb`, trace dropped-event counts, `gdft_scratch.h`/`gdft_arena.h` reuse, `OMP_WAIT_POLICY=PASSIVE`, `OPENBLAS_NUM_THREADS`, and `gdft_blas_single_thr()` inside parallel regions.
- **Unifying architectural pillars:**
  - Strict basis/grid/cutoff provenance in `gdft_job_init` and canonical lowercase library strings.
  - Shared density-fitting (RI) and matrix-free operator interfaces (`gdft_fock_op`, `gdft_krylov_*`) across molecular, PBC, response, and GPU paths.
  - First-class forward/reverse AD and implicit differentiation hooks; zero-overhead composability with Array API, PyTorch, JAX, ML-XC, MLIPs, and ASE.
- **Commits:** Explicit paths (never `git add -A`), imperative capitalized subject without `feat:`/`fix:` prefixes, concise `- ` bullets with measured numbers.

## Gaussian 16 Baseline Comparison

- Compare `gdft.g16` against Gaussian 16 serially on the same machine on identical `.gjf` inputs with matched core counts, memory, basis, functional, grid, and tolerances; record the git commit hash with every timing ratio.
