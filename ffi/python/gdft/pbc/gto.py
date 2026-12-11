r"""Periodic unit cell specification mirroring pyscf.pbc.gto.

All periodic lattice vectors, atomic coordinates, and reciprocal lattice vectors use atomic units (bohr, :math:`\mathrm{bohr}^{-1}`).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import _ffi as ffi
from .. import _units
from ..errors import GDFTValidationError
from ..gto import Mole


def _parse_lattice(a: Any, unit: Any) -> np.ndarray:
    if _units.is_pint_quantity(a):
        arr_bohr = np.asarray(_units.to_bohr(a), dtype=np.float64)
    else:
        try:
            scale = _units.bohr_scale(unit)
        except ValueError as exc:
            raise GDFTValidationError(
                f"unknown lattice unit '{unit}'",
                code=ffi.GDFT_ERR_PARAM,
                field="unit",
            ) from exc
        if isinstance(a, str):
            rows = [
                [float(tok) for tok in line.replace(",", " ").split()]
                for line in a.replace(";", "\n").splitlines()
                if line.strip()
            ]
            arr = np.asarray(rows, dtype=np.float64)
        else:
            arr = np.asarray(a, dtype=np.float64)
        arr_bohr = arr * scale
    if arr_bohr.ndim != 2 or arr_bohr.shape[1] != 3 or arr_bohr.shape[0] not in (1, 2, 3):
        raise GDFTValidationError(
            "lattice vectors 'a' must have shape (1..3, 3)",
            code=ffi.GDFT_ERR_PARAM,
            field="a",
        )
    return np.ascontiguousarray(arr_bohr, dtype=np.float64)


class Cell(Mole):
    """Periodic unit cell mirroring pyscf.pbc.gto.Cell (backed by C11 gdft_pbc_run)."""

    def __init__(
        self,
        atom: Any = "",
        a: Any = None,
        basis: str = "sto-3g",
        *,
        charge: int = 0,
        spin: int = 0,
        unit: str = "Angstrom",
        dimension: int | None = None,
        pbc_nk: int = 1,
        cart: bool = False,
        ecp: str | None = None,
        verbose: int = 0,
    ) -> None:
        super().__init__(
            atom=atom,
            basis=basis,
            charge=charge,
            spin=spin,
            unit=unit,
            symmetry=False,
            cart=cart,
            ecp=ecp,
            verbose=verbose,
        )
        self.a = a if a is not None else np.eye(3, dtype=np.float64) * 10.0
        self.dimension = dimension
        self.pbc_nk = int(pbc_nk)
        self._a_bohr = np.zeros((3, 3), dtype=np.float64)
        self._n_tv = 0

    def build(self, **kwargs: Any) -> Cell:
        """Validate and build the periodic ``Cell`` with lattice vectors ``a`` and periodicity ``dimension``."""
        if "a" in kwargs:
            self.a = kwargs.pop("a")
        if "dimension" in kwargs:
            self.dimension = kwargs.pop("dimension")
        if "pbc_nk" in kwargs:
            self.pbc_nk = int(kwargs.pop("pbc_nk"))
        super().build(**kwargs)
        lat = _parse_lattice(self.a, self.unit)
        self._n_tv = int(self.dimension) if self.dimension is not None else int(lat.shape[0])
        if self._n_tv < 1 or self._n_tv > 3 or self._n_tv > lat.shape[0]:
            raise GDFTValidationError("dimension must be in 1..len(a)", code=ffi.GDFT_ERR_PARAM, field="dimension")
        self._a_bohr = lat[: self._n_tv].copy()
        return self

    def lattice_vectors(self) -> np.ndarray:
        """Return periodic lattice vectors in Bohr, shape (dimension, 3)."""
        self._ensure_built()
        return self._a_bohr.copy()

    @property
    def vol(self) -> float:
        """Unit cell volume (3D), area (2D), or length (1D) in atomic units."""
        self._ensure_built()
        if self._n_tv == 3:
            return float(abs(np.linalg.det(self._a_bohr)))
        if self._n_tv == 2:
            return float(np.linalg.norm(np.cross(self._a_bohr[0], self._a_bohr[1])))
        return float(np.linalg.norm(self._a_bohr[0]))

    def reciprocal_vectors(self) -> np.ndarray:
        r"""Return reciprocal lattice vectors :math:`\mathbf{b} = 2\pi(\mathbf{a}^{-1})^T` in :math:`\mathrm{bohr}^{-1}`."""
        self._ensure_built()
        if self._n_tv == 3:
            return 2.0 * np.pi * np.linalg.inv(self._a_bohr).T
        gram = self._a_bohr @ self._a_bohr.T
        return 2.0 * np.pi * (np.linalg.inv(gram) @ self._a_bohr)

    def make_kpts(self, nks: tuple[int, ...] | list[int]) -> np.ndarray:
        r"""Build a uniform :math:`\Gamma`-centered k-point mesh in Cartesian reciprocal coordinates (:math:`\mathrm{bohr}^{-1}`)."""
        self._ensure_built()
        counts = [int(n) for n in nks]
        if len(counts) != self._n_tv:
            counts = counts[: self._n_tv] + [1] * max(0, self._n_tv - len(counts))
        grids = [np.arange(n, dtype=np.float64) / max(n, 1) for n in counts]
        mesh = np.meshgrid(*grids, indexing="ij")
        scaled = np.stack([g.ravel() for g in mesh], axis=1)
        return scaled @ self.reciprocal_vectors()

    def _c_spec(self) -> tuple[ffi.gdft_mol_spec, list[Any]]:
        spec, keep = super()._c_spec()
        spec.n_tv = int(self._n_tv)
        spec.pbc_nk = int(max(1, self.pbc_nk))
        flat = self._a_bohr.reshape(-1)
        for i in range(min(len(flat), 9)):
            spec.tv[i] = float(flat[i])
        return spec, keep

    def to_dict(self) -> dict[str, Any]:
        """Serialize the periodic ``Cell`` including lattice vectors and periodicity dimension to a dictionary."""
        d = super().to_dict()
        d["a"] = self.lattice_vectors().tolist()
        d["dimension"] = int(self._n_tv)
        d["pbc_nk"] = int(self.pbc_nk)
        return d


def M(**kwargs: Any) -> Cell:
    """Build and return a validated periodic Cell (exact mirror of pyscf.pbc.gto.M)."""
    return Cell(**kwargs).build()


__all__ = ["Cell", "M"]
