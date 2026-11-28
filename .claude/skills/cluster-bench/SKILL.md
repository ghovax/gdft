---
name: cluster-bench
description: >
  Access, build, benchmark, and test libgdft on the YCU Shimazaki Group Slurm cluster (Dual AMD EPYC 7443 compute
  nodes), and run fair baseline comparisons against the system default Gaussian 16 installation. Use when syncing code
  to the cluster, compiling native x86_64/AVX2 CMake targets, running CTest/gdft_bench on high-core CPUs, or comparing
  against Gaussian.
---

# Cluster Access and C Benchmarking

Use this guide when building `libgdft`, running `ctest`, running `gdft_bench`, or comparing against Gaussian 16 on the YCU Shimazaki Group Slurm cluster.

## Safety and Etiquette

- This is a shared university cluster managed by a sysadmin; never run destructive commands, kill other users' jobs, or modify system files.
- Keep concurrent jobs bounded (at most 5-10 short jobs at a time) and target idle partitions/nodes (`sinfo` before submitting).
- Never send email or contact external users.
- Keep all scratch/benchmark workspaces inside `/tmp` on compute nodes (`mktemp -d /tmp/gdft-XXXXXX`) and clean up when done.

## Connection

SSH keys are configured with passphrases in macOS Keychain (`ssh -o BatchMode=yes`).

| Location | Host | Command |
| --- | --- | --- |
| On campus (direct) | `163.212.114.10` (`dell-01`) | `ssh -o BatchMode=yes giovanni@163.212.114.10` |
| Off campus (through FortiClient VPN + jump host) | `163.212.114.10` (`dell-01`) via `orion.yokohama-cu.ac.jp` | Connect FortiClient VPN, then `ssh -J n265805b@orion.yokohama-cu.ac.jp giovanni@163.212.114.10` |

## Hardware Topology

| Node class | Hostnames / Partitions | CPU | Cores / RAM | SIMD |
| --- | --- | --- | --- | --- |
| Login node | `dell-01` | Dual-socket Intel Xeon Gold 5220R (24 cores/socket) | 48 physical (96 logical) | AVX-512, AVX2, FMA |
| Compute nodes | `r6525-01`..`r6525-09` (`r01`..`r09`) | Dual-socket AMD EPYC 7443 (Milan / Zen 3, 24 cores/socket, 256 MiB L3 across 8 CCDs) | 48 physical (`ThreadsPerCore=1`), 190 GB RAM | AVX2, FMA3, BMI2 (no AVX-512) |

Important: **always compile (`-march=native`) and benchmark on a compute node** via `srun` or `sbatch`, never on `dell-01`, because `dell-01` is Intel Xeon (AVX-512) while compute nodes are AMD EPYC Zen 3 (AVX2 only).

## Streaming, Building, and Benchmarking `libgdft`

1. Check idle partitions before running:
   ```sh
   ssh -o BatchMode=yes giovanni@163.212.114.10 "sinfo -o '%P %a %l %D %C %m %N'"
   ```
2. Stream the clean C tree from macOS (stripping AppleDouble `._*` metadata and `.git`/`build`) directly into a compute-node `/tmp` directory, build with CMake, run `ctest -j`, and run `gdft_bench --full`:
   ```sh
   COPYFILE_DISABLE=1 tar --no-xattrs --exclude='.git' --exclude='.venv' --exclude='build' --exclude='._*' -czf - . | \
     ssh -o BatchMode=yes giovanni@163.212.114.10 "srun -p r05 -n 1 -c 32 --mem=64G -t 15 bash -c '
       set -euo pipefail
       WORK=\$(mktemp -d /tmp/gdft-XXXXXX)
       trap \"rm -rf \$WORK\" EXIT
       tar xzf - -C \"\$WORK\"
       cd \"\$WORK\"
       cmake -B build -DCMAKE_BUILD_TYPE=Release
       cmake --build build -j
       OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=4 ctest --test-dir build --output-on-failure -j
       OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=4 ./build/gdft_bench --full
     '"
   ```

## EPYC 7443 Threading Discipline

- Always set `OMP_WAIT_POLICY=PASSIVE` and cap `OPENBLAS_NUM_THREADS=4` when running `ctest -j` or parallel `gdft_bench` processes so OpenBLAS and `libgomp` do not spin-wait thrash across EPYC CCDs.

## Fair Comparison Against Default Gaussian 16

The user's `~/.bashrc` sources `/nas3/home/giovanni/library/g16/profile.sh` on line 1, which selects a custom Gaussian 16 build. To compare against the **default system Gaussian 16** (`/opt/g16`), bypass `~/.bashrc` and explicitly load `/opt/g16`:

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

Verify `which g16` prints `/opt/g16/g16`, and match core counts (`%nprocshared=N` vs Slurm `-c N`), memory, basis set, functional, grid, and convergence tolerances.

# Gaussian 16 Benchmark Comparison

`gdft_mol_bench` benchmarks `gdft` alone. When comparing against Gaussian 16 on the cluster (`r05`), use the standalone script in this skill so `gdft` stays decoupled from any external G16 binary.

## Binaries on `r05`

- Optimized rebuild: `/nas3/home/giovanni/library/g16/bin/g16`
- Stock installation: `/opt/g16/g16`
- Environment: `source /opt/g16/bsd/g16.profile` with an isolated `GAUSS_SCRDIR` per run.

## Running a Comparison on `r05`

1. Build `gdft` in `Release` mode on `r05` via the `cluster` skill (`srun -p r05 -n 1 -c 32 --mem=64G`).
2. Run `OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=4 ./build/gdft_mol_bench --all` (or `--case <name>`) to collect `gdft` timings and energies.
3. Run `uv run python .agents/skills/cluster/scripts/compare_g16.py --bin ./build/gdft_mol_bench --all` (or `--case <name>`) on `r05` to execute `gdft_mol_bench` and both G16 binaries concurrently, terminating stock G16 early once the optimized G16 binary finishes (reporting `—` for terminated stock runs).

## Output Formatting Requirements

- Raw `gdft_mol_bench` output is compact pipe-delimited text that may not be cleanly parsed by strict Markdown renderers if embedded unedited or mixed with stderr lines.
- Always strip compiler/stderr noise, escape literal pipes in headers (`\|dE\|` or use `|dE|` inside backticks/plain text without breaking column count), and emit a valid GitHub-Flavored Markdown table with matching column counts on header, separator (`:---` / `---:`), and every data row.

## Reference Baseline

- See `references/g16_baseline.md` for the `r05` comparison table at commit `c2c14d4`.
