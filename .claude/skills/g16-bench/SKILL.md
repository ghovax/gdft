---
name: g16-bench
description: Run fair wall-time and accuracy comparisons of gdft against Gaussian 16 (both the rebuilt Zen-3 binary and stock /opt/g16/g16) on the Slurm compute nodes without coupling G16 into gdft's C benchmarks.
---

# Gaussian 16 Benchmark Comparison

`gdft_mol_bench` benchmarks `gdft` alone. When comparing against Gaussian 16 on the cluster (`r05`), use the standalone script in this skill so `gdft` stays decoupled from any external G16 binary.

## Binaries on `r05`

- Optimized rebuild: `/nas3/home/giovanni/library/g16/bin/g16`
- Stock installation: `/opt/g16/g16`
- Environment: `source /opt/g16/bsd/g16.profile` with an isolated `GAUSS_SCRDIR` per run.

## Running a Comparison on `r05`

1. Build `gdft` in `Release` mode on `r05` via the `cluster` skill (`srun -p r05 -n 1 -c 32 --mem=64G`).
2. Run `OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=4 ./build/gdft_mol_bench --all` (or `--case <name>`) to collect `gdft` timings and energies.
3. Run `uv run python .agents/skills/g16-bench/scripts/compare_g16.py --bin ./build/gdft_mol_bench --all` (or `--case <name>`) on `r05` to execute `gdft_mol_bench` and both G16 binaries concurrently, terminating stock G16 early once the optimized G16 binary finishes (reporting `—` for terminated stock runs).

## Output Formatting Requirements

- Raw `gdft_mol_bench` output is compact pipe-delimited text that may not be cleanly parsed by strict Markdown renderers if embedded unedited or mixed with stderr lines.
- Always strip compiler/stderr noise, escape literal pipes in headers (`\|dE\|` or use `|dE|` inside backticks/plain text without breaking column count), and emit a valid GitHub-Flavored Markdown table with matching column counts on header, separator (`:---` / `---:`), and every data row.

## Reference Baseline

- See `references/g16_baseline.md` for the `r05` comparison table at commit `c2c14d4`.
