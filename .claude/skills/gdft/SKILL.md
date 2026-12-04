---
name: gdft
description: >
  Authoritative engineering, verification, HPC, and YCU Shimazaki cluster benchmarking handbook for libgdft. Use for
  every gdft implementation, audit, PySCF oracle validation, C11/OpenMP/SIMD optimization, cross-repo synchronization,
  and cluster x86_64/AVX2 build or Gaussian 16 comparison.
---

# `gdft` Operative Handbook

Use this skill for all work on `libgdft` (`src/`, `include/`, `app/`, `tests/`, `tools/`, `ffi/`, `docs/`) and for building, testing, and benchmarking on the YCU Shimazaki Group Slurm cluster.

## Zero-Trust and PySCF Global Oracle

- Treat every implementation, test, and tolerance as suspect until proven directly against PySCF on the same basis, functional, grid, and geometry.
- Run the fast PySCF oracle suite against the compiled `g16` front end with `uv run pytest tests/ -m "not slow" --g16 build/g16`.
- Run the heavy anthracene and large-molecule oracle suite (`@pytest.mark.slow`) whenever touching SCF, DFT grids, ERI/DF/COSX, gradients, Hessians, NMR, or excited states.
- Enforce tight quantitative tolerances against PySCF: `1e-4` to `1e-5 Ha` for total energies and analytic gradients, `< 0.1 ppm` for GIAO NMR chemical shifts, and sub-`0.1 cm^-1` target agreement for harmonic vibrational frequencies.
- Treat PySCF and Gaussian 16 strictly as offline test oracles; never call or link external quantum chemistry codes at runtime.

## Layer 1 (Theory) Before Layer 2 (Hardware)

- Implement exact first-principles analytic formulations before optimizing for hardware: analytic nuclear gradients, analytic Hessians, CPHF, Z-vector response, GIAO shielding, Ewald electrostatics, and analytic PCM/SMD solvation.
- Never ship finite-difference fallbacks, silent approximations, or placeholder stubs for unimplemented methods.
- Enforce fail-loud capability gating in `src/drv/job.c` so unsupported combinations of method, functional class (such as range-separated hybrid excited gradients or post-HF), solvation, or periodicity return explicit error statuses instead of silently dropping terms.
- Validate every formulation across general angular momentum (`s`, `p`, `d`, `f` shells), closed-shell and open-shell (UKS/UHF), charged ions, and non-orthogonal periodic boundary conditions where applicable.

## C11 and HPC Standards

- Keep all numerical loops over atoms, shell pairs, grid points, and trial vectors in compiled C11 kernels under `src/`.
- Use `float32` everywhere for library arrays, kernels, caller-side buffers, and reductions; permit `double` only at the documented exceptions carrying an inline comment naming the exception (`libcint` environment buffer, `libxc` evaluation calls, double-precision metric factorization and 3-index triangular solve in `src/integrals/metric.c`, SCF fixed-point state in `src/drv/scf/scf.c`, and documented double accumulation in analytic Hessian, CPHF, XC nuclear, and Becke derivative kernels).
- Keep kernels pure: pass pointers, shapes, and a thread count, write only into caller-provided memory, return a status code, emit no `stdio` logging, hold no global mutable state, and trace only via `gdft_trc.h`.
- Enforce zero hot-path `malloc`: allocate scratch buffers through `gdft_scratch.h` and temporaries through `gdft_arena.h`.
- Apply C compiler optimization guarantees consistently: `restrict` on non-aliasing pointer arguments, `const` on read-only inputs, 64-byte cache-line alignment for hot buffers, and `_Static_assert` for layout invariants.
- Maintain portable OpenMP and BLAS discipline across Apple Silicon ARM64 and 32 to 128-core EPYC/Xeon NUMA servers: use `guided` or `static` schedules, call `gdft_blas_single_thr()` inside parallel regions, avoid nested OpenMP and `omp critical` in hot paths, and use NUMA first-touch initialization on large buffers.
- Inspect LLVM vectorization diagnostics (`-Rpass=loop-vectorize`, `-Rpass-missed=loop-vectorize`, `-Rpass=loop-unroll`) on edited hot loops to confirm SIMD code generation and eliminate missed vectorizations.

## Automated Audit Gate and Sanitizers

- Run `uv run python tools/audit_gate.py --mode static` before every commit and require a clean gate (`22 PASS, 0 WARN, 0 FAIL` on the full static matrix).
- Run `uv run python tools/audit_gate.py --mode bench` for strictly serial, isolated timing checks (never mix timing runs with parallel test load).
- Run `uv run python tools/audit_gate.py --mode full` (or `--mode coverage` and `--analyzer`) for full release, static analyzer (`clang --analyze`), LLVM coverage (`xcrun llvm-cov`), and oracle verification.
- Verify changed C paths under sanitizers in dedicated ignored build trees:
  - ASan and UBSan: `cmake -B build_asan -DCMAKE_BUILD_TYPE=Debug -DGDFT_ASAN=ON && cmake --build build_asan -j && ctest --test-dir build_asan --output-on-failure`
  - TSan: `cmake -B build_tsan -DCMAKE_BUILD_TYPE=Debug -DGDFT_TSAN=ON && cmake --build build_tsan -j && ctest --test-dir build_tsan --output-on-failure`
- Run full CTest (`ctest --test-dir build --output-on-failure`) and deterministic per-case tests (`ctest --test-dir build -L per_case --output-on-failure`) before landing.
- Maintain strict zero-`.chk` hygiene: every test must run strictly in memory without writing `.chk` or temporary files to disk or invoking shell `rm`.

## Cross-Repo and Subsystem Sync Rules

- Keep `tools/scf_ctrl/`, `src/scf/scf_ctrl.c`, and `src/drv/scf/scf.c` in lockstep: keep `tools/train_scf_ctrl.py` plain and importable, enforce strictly disjoint in-distribution and out-of-distribution molecule/case splits, and verify `0.0` C-vs-Python parity after any model or weight update.
- Regenerate `ffi/python/gdft/_ffi.py` with `uv run python ffi/python/gdft/_gen.py` whenever public C headers in `include/` or `app/g16/g16.h` change.
- Keep `docs/` (`architecture.md`, `performance.md`, `api.md`, `g16.md`), sibling `pgauss`, and `research-workspace` synchronized with user-visible behavior, route keywords, and output formats.

## Cluster Benchmarking and Gaussian 16 Comparison

Use the YCU Shimazaki Group Slurm cluster for all real wall-time measurements, high-core scaling studies, and Gaussian 16 baseline comparisons; never use a thermally constrained laptop as a benchmark oracle.

### Safety and Etiquette

- Respect the shared university cluster managed by a sysadmin: never run destructive commands, kill other users' jobs, or modify system files.
- Keep concurrent jobs bounded (at most 5 to 10 short jobs at a time) and check idle partitions with `sinfo` before submitting.
- Never send email or contact external users.
- Keep all scratch and benchmark workspaces inside `/tmp` on compute nodes (`mktemp -d /tmp/gdft-XXXXXX`) and clean up on exit.

### Connection

SSH keys are configured with passphrases in macOS Keychain (`ssh -o BatchMode=yes`).

| Location | Host | Command |
| --- | --- | --- |
| On campus (direct) | `163.212.114.10` (`dell-01`) | `ssh -o BatchMode=yes giovanni@163.212.114.10` |
| Off campus (FortiClient VPN and jump host) | `163.212.114.10` (`dell-01`) via `orion.yokohama-cu.ac.jp` | Connect FortiClient VPN, then `ssh -J n265805b@orion.yokohama-cu.ac.jp giovanni@163.212.114.10` |

### Hardware Topology

| Node class | Hostnames / Partitions | CPU | Cores / RAM | SIMD |
| --- | --- | --- | --- | --- |
| Login node | `dell-01` | Dual-socket Intel Xeon Gold 5220R (24 cores/socket) | 48 physical (96 logical) | AVX-512, AVX2, FMA |
| Compute nodes | `r6525-01`..`r6525-09` (`r01`..`r09`) | Dual-socket AMD EPYC 7443 (Milan / Zen 3, 24 cores/socket, 256 MiB L3 across 8 CCDs) | 48 physical (`ThreadsPerCore=1`), 190 GB RAM | AVX2, FMA3, BMI2 (no AVX-512) |

- Always compile (`-march=native`) and benchmark on a compute node exclusively via `sbatch` (never `srun`), never on `dell-01`, because `dell-01` is Intel Xeon (AVX-512) while compute nodes are AMD EPYC Zen 3 (AVX2 only).

### Pulling, Building, and Testing on Compute Nodes

The cluster checkout lives at `/nas3/home/giovanni/libraries/gdft`.

1. Inspect idle partitions and fast-forward the cluster checkout on `main`:
   ```sh
   ssh -o BatchMode=yes giovanni@163.212.114.10 "sinfo -o '%P %a %l %D %C %m %N' && git -C /nas3/home/giovanni/libraries/gdft pull --ff-only origin main"
   ```
2. Build natively (`-march=native`) on an idle EPYC 7443 compute node (`r01`..`r09`) and run tests/benchmarks inside a temporary `/tmp` directory:
   ```sh
   ssh -o BatchMode=yes giovanni@163.212.114.10 "sbatch --wait -p r05 -n 1 -c 48 --mem=64G -t 15 -o /tmp/gdft-build-%j.out --wrap='
     set -euo pipefail
     REPO=/nas3/home/giovanni/libraries/gdft
     WORK=\$(mktemp -d /tmp/gdft-XXXXXX)
     trap \"rm -rf \$WORK\" EXIT
     cmake -S \"\$REPO\" -B \"\$REPO/build\" -DCMAKE_BUILD_TYPE=Release
     cmake --build \"\$REPO/build\" -j 48
     cd \"\$WORK\"
     OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=4 ctest --test-dir \"\$REPO/build\" --output-on-failure -j 24 -LE \"slow|per_case\"
     OMP_WAIT_POLICY=PASSIVE ctest --test-dir \"\$REPO/build\" --output-on-failure -j 48 -L per_case
   '"
   ```
- Always set `OMP_WAIT_POLICY=PASSIVE` and cap `OPENBLAS_NUM_THREADS=4` when running parallel `ctest -j` or multi-process workloads on EPYC 7443 so OpenBLAS and `libgomp` do not spin-wait thrash across CCDs.

### Fair Comparison Against Gaussian 16

- The user's `~/.bashrc` sources `/nas3/home/giovanni/library/g16/profile.sh` on line 1, selecting the custom optimized rebuild (`/nas3/home/giovanni/library/g16/bin/g16`).
- To benchmark the stock system Gaussian 16 (`/opt/g16/g16`), bypass `~/.bashrc` and explicitly source `/opt/g16/bsd/g16.profile` with an isolated `GAUSS_SCRDIR` per run:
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
- Verify `which g16` prints `/opt/g16/g16` for stock comparisons (or `/nas3/home/giovanni/library/g16/bin/g16` for the optimized rebuild).
- Run `./build/g16` directly on the exact same `.gjf` inputs on the same compute node (`r01`..`r09`) with matched core counts (`%nprocshared=N` and Slurm `-c N`), memory, basis set, functional, integration grid, and convergence tolerances.
- Run timings serially on an isolated allocation so competing jobs do not distort wall time; record the exact git commit hash alongside every published speedup or energy delta.
- Format comparison results as valid GitHub-Flavored Markdown tables with matching column counts across header, separator, and data rows, stripping compiler or stderr noise and escaping any literal pipes inside cells.

## Git and Workflow Protocol

- Follow the `/python` skill for all repository operations: batch independent reads, searches, edits, and checks into minified Python scripts in the scratchpad run via `uv run python`, and avoid raw shell `grep`/`sed`/`cat`/`ls`/`find` or native file tools for repo files.
- Land work as sequential, verified atomic commits directly on `main` using explicit file paths (never `git add -A`, never push the repository).
- Write imperative, capitalized commit messages stating why the change is right, with no conventional-commit prefix.
- Require an independent verifier gate (audit gate, build, CTest, and PySCF oracle check) before landing any change.
