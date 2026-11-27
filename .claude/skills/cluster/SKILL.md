---
name: cluster
description: >
  Access, benchmark, and compile gdft on the YCU Shimazaki Group Slurm cluster (Dual AMD EPYC 7443 compute nodes),
  and run fair baseline comparisons against the system default Gaussian 16 installation. Use when syncing code to
  the cluster, compiling native x86_64/AVX2 kernels, profiling on high-core CPUs, or comparing gdft against Gaussian.
---

# Cluster access and benchmarking

Use this guide when running `gdft` benchmarks, kernel builds, or Gaussian 16 comparisons on the YCU Shimazaki Group Slurm cluster.

## Safety and etiquette

- This is a shared university cluster managed by a sysadmin; never run destructive commands, kill other users' jobs, or modify system files.
- Keep concurrent jobs bounded (at most 5-10 short jobs at a time) and target idle partitions/nodes (`sinfo` before submitting).
- Never send email or contact external users.
- Keep all `gdft` scratch/benchmark workspaces inside `/tmp/gdft-giovanni/` (never touch unrelated research project directories under `~/projects/`).

## Connection

SSH keys are configured with passphrases in macOS Keychain (`ssh -o BatchMode=yes`).

| Location | Host | Command |
| --- | --- | --- |
| On campus (direct) | `163.212.114.10` (`dell-01`) | `ssh -o BatchMode=yes giovanni@163.212.114.10` |
| Off campus (through the FortiClient VPN and a jump host) | `163.212.114.10` (`dell-01`), reached through the jump host `orion.yokohama-cu.ac.jp` | Connect the FortiClient VPN, then `ssh -J n265805b@orion.yokohama-cu.ac.jp giovanni@163.212.114.10` |

## Hardware topology

| Node class | Hostnames / Partitions | CPU | Cores / RAM | SIMD |
| --- | --- | --- | --- | --- |
| Login node | `dell-01` | Dual-socket Intel Xeon Gold 5220R (24 cores per socket) | 48 physical (96 logical) | AVX-512, AVX2, FMA |
| Compute nodes | `r6525-01`..`r6525-09` (`r01`..`r09`) | Dual-socket AMD EPYC 7443 (Milan / Zen 3, 24 cores per socket, 256 MiB L3 across 8 CCDs) | 48 physical (`ThreadsPerCore=1`), 190 GB RAM | AVX2, FMA3, BMI2 (no AVX-512) |

Important: **always compile native kernels and run benchmarks on a compute node** (via `srun` or `sbatch`), never on `dell-01`, because `dell-01` is Intel Xeon (AVX-512) while compute nodes are AMD EPYC Zen 3 (AVX2 only).

## Syncing and running `gdft`

1. Sync source code from the local repo to `/tmp/gdft-giovanni/`:
   ```bash
   rsync -az --delete --exclude='.git' --exclude='.venv' --exclude='.claude/worktrees' \
     --exclude='.pytest_cache' --exclude='.ruff_cache' --exclude='.hypothesis' \
     --exclude='__pycache__' --exclude='dist' --exclude='*.so' --exclude='*.dylib' \
     ./ giovanni@163.212.114.10:/tmp/gdft-giovanni/
   ```
2. Check idle partitions before running:
   ```bash
   ssh -o BatchMode=yes giovanni@163.212.114.10 "sinfo -o '%P %a %l %D %C %m %N'"
   ```
3. Note `/tmp` is local per node. Stream source into a fresh compute-node temp directory (`mktemp -d /tmp/gdft-XXXXXX`) via `tar | srun` so `~` is never touched:
   ```bash
   srun -p r07 -n 1 -c 16 --mem=32G -t 15 bash -c '
     export PATH=$HOME/.local/bin:$PATH
     cd /tmp/gdft-giovanni
     uv run python -m gdft.workflows.kernel_compilation
     uv run python benchmarks/pipeline.py
   '
   ```
4. Use `/tmp` on compute nodes for high-speed local scratch (`GDFT_CACHE=/tmp/gdft-cache-$SLURM_JOB_ID`) to avoid NFS latency on `/nas3`.

## Fair comparison against default Gaussian 16

The user's `~/.bashrc` sources `/nas3/home/giovanni/library/g16/profile.sh` on line 1, which selects a custom rebuilt Gaussian 16 binary. To compare `gdft` fairly against the **default system Gaussian 16** (`/opt/g16`), bypass `~/.bashrc` and explicitly load `/opt/g16`:

```bash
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

Verify `which g16` prints `/opt/g16/g16` (not `/nas3/home/giovanni/library/g16/bin/g16`). Match core counts (`%nprocshared=N` vs Slurm `-c N`), memory, basis set, functional, grid, and SCF/Opt tolerances when comparing wall-clock times.

## EPYC 7443 Threading & `qcint` Best Practices

- `python -m gdft.kernels.build` automatically selects SIMD-vectorized **`qcint` v6.1.3** (`-march=native`, AVX2+FMA3 on EPYC 7443) on `x86_64` hosts and builds `libxc` with native flags.
- Always run with `OMP_WAIT_POLICY=PASSIVE NUMBA_THREADING_LAYER=workqueue NUMBA_NUM_THREADS=16 OPENBLAS_NUM_THREADS=4` (on 16-core allocations) to prevent OpenBLAS + libgomp spin-wait thrashing across EPYC CCDs.
