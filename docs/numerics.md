# Numerics

- **Single precision default**: Density, Fock, XC grid, response, and geometry buffers use `float` (`float32`), with `double` (`float64`) restricted to `libcint` environments, `libxc` evaluations, metric decompositions, and tight SCF orthogonalization/diagonalization (`gdft_scf_*_d`).
- **Atomic units**: Coordinates, energies, gradients, and Hessians use Bohr and Hartree internally.
- **LAPACK layout**: `gdft_linalg.h` wraps row-major symmetric eigendecomposition (`ssyevd`/`dsyevd`) using the lower triangle and returning eigenvectors as rows.
