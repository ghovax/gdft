# `gdft`

`gdft` is an extremely fast, composable density-functional library: a thin Python interface over a compiled C core, aiming at orders of magnitude less wall time than legacy Gaussian-style programs on the same job.

The shape of the code is in [docs/architecture.md](docs/architecture.md), the equations in [docs/numerics.md](docs/numerics.md), the reasoning behind the hot paths in [docs/performance.md](docs/performance.md), the oracles in [docs/validation.md](docs/validation.md), and the module signatures in [docs/api.md](docs/api.md). This file holds the rules a change has to satisfy, and nothing that those documents already state.

## What the library must do

- Cover the core molecular DFT workflows with state-of-the-art algorithms re-engineered for full control: restricted and unrestricted Kohn-Sham and Hartree-Fock single points, analytic gradients and Hessians, geometry optimization through ASE, harmonic frequencies, linear-response excited states and their gradients, solvation, and properties.
- Keep the top of the stack shared across basis types, implementing Gaussian-type orbitals completely before plane waves.
- Use atomic units internally (Hartree, bohr, elementary charge times bohr) and convert only at an input, output, or external-model boundary.
- Interoperate with the ASE calculator protocol from day one.
- Treat other codes as test oracles only: PySCF inside `tests/`, Gaussian 16 through `benchmarks/`, never at runtime.

## Rules for the code

- **Numerics live in C.** Every loop over atoms, shell pairs, grid points, or trial vectors is a compiled kernel under `src/gdft/<package>/native/`. Python composes, validates, allocates, and reports; it never carries a hot loop. A calculation written in Python that runs on small systems and is slow on large ones is a defect, not a trade-off.
- **Single precision, everywhere.** Library arrays, kernels, accumulations that a result depends on through a reduction, and Python-side buffers are `float32`. Three exceptions are permitted, and each carries a comment naming it: the libcint environment buffer, the libxc evaluation calls, and the integral-direct quartet contraction in `integrals/native/shells/direct_fock.c`, which reads the block libcint writes as double because narrowing it costs more than the traffic it saves (measured at 0.4 to 2.0 percent of an SCF iteration against the shipped double loop, and a narrowing pass into float scratch was a further 0.6 to 2.0 percent slower again). There is no second instantiation of a kernel for double, and no `dtype=np.float64` outside those boundaries and the comparison helpers of the test suite.
- **No allocation in a hot path.** Scratch buffers come from `gdft_scratch.h`, temporaries from `gdft_arena.h`, and sizes come from the memory budget in `gdft.kernels.runtime`; a kernel that allocates per call is a bug.
- **Kernels are pure.** They take pointers, shapes, and a thread count, they write into caller-provided memory, and they return a status. They never log, trace, print, or keep global mutable state; Python reports around them with `log.info(..., extra={"metadata": ...})`.
- **One meaning per number.** Every tolerance, block size, and cut-off is a field of the packaged settings; a call site never invents a threshold of its own.
- **Measure before and after.** A performance change carries the numbers that justify it, from the same tree, the same molecule, and the same preset. If an algorithmic rewrite makes a stage faster, prove it bit-identical or prove the difference is the accuracy the tolerance allows.
- **Radical changes are in scope.** Rewriting an algorithm, replacing a solver, or changing a data layout is fair game when it is measured, verified against the oracle, and faster.

## Rules for the repository

- **Names:** test functions and module-level helper functions use three or four words, no articles and no prepositions (`restricted_potential_matches_pyscf`, not `the_potential_of_a_restricted_density_matches`). File-private constants take a leading underscore; public constants do not.
- **Quality gates before a commit:** `uv run ruff format <files>`, `uv run ruff check <files>`, then the tests that touch the change. Run `uv run pyright` for a change to a public signature, and `uv run pytest` for a change that reaches shared machinery.
- **Commits:** one logical unit per commit, explicit paths, a message that states why the change is right, and the trailer `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`. Never `git add -A`, never push this repository.
- **Documentation:** Markdown in this repository uses lists rather than long paragraphs, avoids the arrow character (write the relation in words or in parentheses), and does not wrap a sentence with an arbitrary line break. Measurements belong in the output of `benchmarks/`, not in prose.
- **Benchmarks:** the case table in `benchmarks/cases.py` is data, so a new benchmark is a row. Any published ratio names the commit it came from, and a case whose reference number comes from a different tree is not a comparison.

## How the work is run

- **Delegate by default.** A session works as a coordinator, not as a labourer: any task larger than a single local edit is handed to a sub-agent with a complete, self-contained brief, and the coordinator keeps measurement, integration, review, and the commits that cross scopes. Working alone on a multi-hour task is the failure mode this rule exists to prevent.
- **One owner per path.** Every sub-agent gets a disjoint write scope, named in its brief, and the roster in the shared scratchpad records who owns what and what they are doing. Two agents never write the same file; whoever needs a change in another's scope asks for it through the roster.
- **Briefs stand alone.** A sub-agent sees none of the conversation, so its brief carries the goal, the exact paths, the measured evidence that motivates the work, the acceptance gates with their reference values, the rules of this file, and the report it owes back. A brief that says "continue what we discussed" is useless.
- **Peers are named.** Each brief lists the other running agents and their scopes, so a sub-agent can coordinate instead of colliding.
- **No nesting.** Sub-agents do not spawn sub-agents; the coordinator owns the fan-out, so the number of moving parts stays visible in one place.
- **The cluster measures, the laptop does not.** Benchmarks, timings, and any run longer than a toy case go to the compute nodes through the cluster skill. The development machine is a laptop with a thermal budget; a long local run is a defect in the process, not a shortcut.
- **Sub-agents report numbers, not intentions.** Each report states the commits it made, the measurements before and after with the tree they came from, what is still red, and every file it changed.
