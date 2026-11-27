# Performance

- **Thread-local arena and scratch**: `gdft_arena.h` and `gdft_scratch.h` eliminate `malloc`/`free` inside SCF, XC, integral, and response loops.
- **Batched contractions**: MO exchange (`excited.c`), Krylov/Davidson subspaces (`geom.c`, `excited.c`), and density-fitted Hessian channels (`integrals/df_hess.c`) tile and batch operations to maximize cache reuse.
- **Screening and symmetry**: Schwarz bounds screen 3-center derivative blocks (`integrals/shells.c`), and translational invariance eliminates redundant derivative passes.
- **Benchmarking**: Build and run `gdft_bench` (`benchmarks/bench.c`) via CMake.
