# Validation

All C modules are verified by the CTest suite under `tests/`:

- `test_runtime`: grouped reductions and arena mark/release
- `test_scf`: FP32/FP64 orthogonalization ($X^T S X = I$), diagonalization, density trace ($\mathrm{tr}(DS) = N_e$), orbital gradient, and DIIS extrapolation
- `test_xc`: grid combination, scatter-add, and nuclear Hessian buffer sizing
- `test_ints`: packed triangle unpacking, Cholesky metric inverse factorization, and Becke atomic weights
- `test_ana`: tensor invariants, vibrational thermodynamics, and Krylov orthonormalization
- `test_chem`: three-body dispersion energy and translational force invariance

Run the full CTest suite with:

```sh
cmake -B build && cmake --build build -j && ctest --test-dir build --output-on-failure
```
