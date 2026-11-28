# `gdft`

`gdft` is an extremely fast, composable density-functional library: a compiled C11 core with thin front ends, aiming at orders of magnitude less wall time than legacy Gaussian-style programs on the same job.

The shape of the code, the numerics, the memory model and the validation are in [docs/architecture.md](docs/architecture.md), the reasoning behind the hot paths in [docs/performance.md](docs/performance.md), the public signatures in [docs/api.md](docs/api.md), and the Gaussian input front end in [docs/g16.md](docs/g16.md). This file holds the rules a change has to satisfy, and nothing that those documents already state.

## What the library must do

- Cover the core molecular DFT workflows with state-of-the-art algorithms re-engineered for full control: restricted and unrestricted Kohn-Sham and Hartree-Fock single points, analytic gradients and Hessians, geometry optimization through ASE, harmonic frequencies, linear-response excited states and their gradients, solvation, and properties.
- Keep the top of the stack shared across basis types, implementing Gaussian-type orbitals completely before plane waves.
- Use atomic units internally (Hartree, bohr, elementary charge times bohr) and convert only at an input, output, or external-model boundary.
- Interoperate with the ASE calculator protocol from day one.
- Treat other codes as test oracles only: PySCF inside `tests/`, Gaussian 16 through `benchmarks/`, never at runtime.

## Rules for the code

- **Numerics live in C.** Every loop over atoms, shell pairs, grid points, or trial vectors is a compiled kernel under `src/`. Front ends and interfaces compose, validate, allocate, and report; they never carry a hot loop. A calculation written outside the kernels that runs on small systems and is slow on large ones is a defect, not a trade-off.
- **Single precision, everywhere.** Library arrays, kernels, accumulations that a result depends on through a reduction, and caller-side buffers are `float32`. Three exceptions are permitted, and each carries a comment naming it: the `libcint` environment buffer, the `libxc` evaluation calls, and the double-precision metric factorization / 3-index triangular solve in `src/integrals/metric.c` and SCF fixed-point state in `src/drv/scf.c`. There is no second instantiation of a kernel for double, and no `dtype=np.float64` in Python scripts outside those boundaries and the comparison helpers of the test suite.
- **No allocation in a hot path.** Scratch buffers come from `gdft_scratch.h`, temporaries from `gdft_arena.h`; a kernel that allocates per call is a bug.
- **Kernels are pure.** They take pointers, shapes, and a thread count, they write into caller-provided memory, and they return a status. They never log, print, or keep global mutable state, and they trace only through the span tracer of `gdft_trc.h`; the caller reports around them.
- **One meaning per number.** Every tolerance, block size, and cut-off is a named constant or a job field; a call site never invents a threshold of its own.
- **Measure before and after.** A performance change carries the numbers that justify it, from the same tree, the same molecule, and the same preset. If an algorithmic rewrite makes a stage faster, prove it bit-identical or prove the difference is the accuracy the tolerance allows.
- **Radical changes are in scope.** Rewriting an algorithm, replacing a solver, or changing a data layout is fair game when it is measured, verified against the oracle, and faster.

## Rules for the repository

- **Names:** test functions and module-level helper functions use three or four words, no articles and no prepositions (`restricted_potential_matches_pyscf`, not `the_potential_of_a_restricted_density_matches`). File-private constants take a leading underscore; public constants do not.
- **Quality gates before a commit:** a CMake build without new warnings, `uv run ruff format <files>` and `uv run ruff check <files>` for Python files, then the tests that touch the change. Run all of `ctest` for a change to a public signature or to shared machinery.
- **Commits:** one logical unit per commit, explicit paths, a message that states why the change is right, and the trailer `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`. Never `git add -A`, never push this repository.
- **Documentation:** Markdown in this repository uses lists rather than long paragraphs, avoids the arrow character (write the relation in words or in parentheses), and does not wrap a sentence with an arbitrary line break. Measurements belong in the output of `benchmarks/`, not in prose.
- **Benchmarks:** the case table in `benchmarks/mol_bench.c` is data, so a new benchmark is a row. Any published ratio names the commit it came from, and a case whose reference number comes from a different tree is not a comparison.

## How the work is run

- **Delegate by default.** A session works as a coordinator, not as a labourer: any task larger than a single local edit is handed to a sub-agent with a complete, self-contained brief, and the coordinator keeps measurement, integration, review, and the commits that cross scopes. Working alone on a multi-hour task is the failure mode this rule exists to prevent.
- **One owner per path.** Every sub-agent gets a disjoint write scope, named in its brief, and the roster in the shared scratchpad records who owns what and what they are doing. Two agents never write the same file; whoever needs a change in another's scope asks for it through the roster.
- **Briefs stand alone.** A sub-agent sees none of the conversation, so its brief carries the goal, the exact paths, the measured evidence that motivates the work, the acceptance gates with their reference values, the rules of this file, and the report it owes back. A brief that says "continue what we discussed" is useless.
- **Peers are named.** Each brief lists the other running agents and their scopes, so a sub-agent can coordinate instead of colliding.
- **No nesting.** Sub-agents do not spawn sub-agents; the coordinator owns the fan-out, so the number of moving parts stays visible in one place.
- **The cluster measures, the laptop does not.** Benchmarks, timings, and any run longer than a toy case go to the compute nodes through the cluster skill. The development machine is a laptop with a thermal budget; a long local run is a defect in the process, not a shortcut.
- **Sub-agents report numbers, not intentions.** Each report states the commits it made, the measurements before and after with the tree they came from, what is still red, and every file it changed.

## Development preferences

- **Python-driven workflow:** run all repository searches, reads, edits, builds, and checks through minified Python scripts via `uv run python` rather than shell utilities (`grep`, `sed`, `cat`, `ls`, `find`).
- **In-memory tests only:** tests never write `.chk` or temporary files to disk or invoke shell cleanup (`rm`), and benchmark/test geometries live inline in code rather than an external `molecules/` directory.
- **Compact C-style naming:** test cases and helper functions use compact C-style technical names (three to four words, no articles or prepositions).
- **Anti-oscillation and stress coverage:** iterative solvers (SCF, NDDO, geometry optimization, TS, IRC, CC) guard against oscillation with state-of-the-art damping/backtracking/DIIS safeguards, exercised by broad adversarial stress tests.
- **Sanitizers and optimization:** verify changes with ASan/static analysis (keeping auxiliary build directories such as `build_asan/` in `.gitignore`) and optimize newly added or edited hot paths before finalizing.
