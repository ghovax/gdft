"""Hartree-Fock and mean-field base classes mirroring pyscf.scf."""

from __future__ import annotations

import copy
import ctypes
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import (
    DEBYE_PER_AU,
    c_str,
    copy_double_ptr,
    require_lib_g16,
    require_lib_gdft,
)
from .errors import GDFTValidationError, check_rc
from .gto import Mole


class _SCFBase:
    """Shared mean-field interface for RHF/UHF/ROHF/RKS/UKS/ROKS (zero God class)."""

    _method_code: int = ffi.GDFT_METHOD_RHF

    def __init__(self, mol: Mole, *, xc: str | None = None, nthreads: int = 0, device: int = 0) -> None:
        if not isinstance(mol, Mole):
            raise GDFTValidationError("mol must be a gdft.gto.Mole instance", code=ffi.GDFT_ERR_NULL, field="mol")
        mol._ensure_built()
        self.mol = mol
        self.xc: str | None = xc
        self.conv_tol: float = 0.0
        self.max_cycle: int = 0
        self.qc: bool = False
        self.fermi: float = 0.0
        self.level_shift: float = 0.0
        self.grid_level: int = 0
        self.with_df: bool = True
        self.auxbasis: str | None = None
        self.cosx: bool = False
        self.rel_model: int = ffi.GDFT_REL_NONE
        self.disp_model: int = ffi.GDFT_DISP_NONE
        self.disp_params: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self.solv_model: int = ffi.GDFT_SOLV_NONE
        self.solvent: str | None = None
        self.solv_eps: float = 0.0
        self.solv_eps_inf: float = 0.0
        self.efield: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.guess_mix: bool = False
        self.nosymm: bool = True
        self.nthreads: int = int(nthreads)
        self.device: int = int(device)

        # Populated by kernel()
        self.converged: bool = False
        self.iters: int = 0
        self.e_tot: float = 0.0
        self.e_nuc: float = 0.0
        self.e_elec: float = 0.0
        self.e_disp: float = 0.0
        self.e_solv: float = 0.0
        self.s2: float = 0.0
        self.s2a: float = 0.0
        self.nao: int = 0
        self.nmo: int = 0
        self.mo_energy: np.ndarray | None = None
        self.mo_coeff: np.ndarray | None = None
        self.mo_occ: np.ndarray | None = None
        self._dm: np.ndarray | None = None
        self._dip_au: np.ndarray | None = None
        self._mulliken: np.ndarray | None = None
        self._c_res: ffi.gdft_mf_res | None = None

    def __del__(self) -> None:
        self._free_c_res()

    def _free_c_res(self) -> None:
        res = getattr(self, "_c_res", None)
        if res is not None and ffi.LIB_GDFT is not None:
            ffi.LIB_GDFT.gdft_mf_res_free(ctypes.byref(res))
            self._c_res = None

    def _to_c_cfg(self) -> tuple[ffi.gdft_scf_cfg, list[Any]]:
        cfg = ffi.gdft_scf_cfg()
        require_lib_gdft().gdft_scf_cfg_default(ctypes.byref(cfg))
        xc_b = c_str(self.xc)
        aux_b = c_str(self.auxbasis)
        solv_b = c_str(self.solvent)
        keep: list[Any] = [xc_b, aux_b, solv_b]

        cfg.method = int(self._method_code)
        cfg.xc = xc_b
        cfg.conv_tol = float(self.conv_tol)
        cfg.max_cycle = int(self.max_cycle)
        cfg.qc = 1 if self.qc else 0
        cfg.fermi = float(self.fermi)
        cfg.level_shift = float(self.level_shift)
        cfg.grid_level = int(self.grid_level)
        cfg.density_fit = 1 if self.with_df else 0
        cfg.aux_basis = aux_b
        cfg.cosx = 1 if self.cosx else 0
        cfg.rel = int(self.rel_model)
        cfg.disp = int(self.disp_model)
        cfg.disp_s6, cfg.disp_s8, cfg.disp_a1, cfg.disp_a2 = (float(x) for x in self.disp_params)
        cfg.solv_model = int(self.solv_model)
        cfg.solvent = solv_b
        cfg.solv_eps = float(self.solv_eps)
        cfg.solv_eps_inf = float(self.solv_eps_inf)
        for i in range(3):
            cfg.efield[i] = float(self.efield[i])
        cfg.guess_mix = 1 if self.guess_mix else 0
        cfg.nosymm = 1 if self.nosymm else 0
        cfg.nthreads = int(self.nthreads)
        cfg.device = int(self.device)
        return cfg, keep

    def validate(self) -> None:
        """Run strict upfront C validation on mol + SCF configuration."""
        spec, _k1 = self.mol._to_c_spec()
        cfg, _k2 = self._to_c_cfg()
        diag = ffi.gdft_diag()
        rc = require_lib_gdft().gdft_validate_scf(ctypes.byref(spec), ctypes.byref(cfg), ctypes.byref(diag))
        check_rc(rc, diag)
        if self._method_code in (
            ffi.GDFT_METHOD_RKS,
            ffi.GDFT_METHOD_UKS,
            ffi.GDFT_METHOD_ROKS,
        ) and not require_lib_g16().gdft_func_exists(c_str(self.xc)):
            raise GDFTValidationError(
                f"unknown xc functional '{self.xc}'",
                code=ffi.GDFT_ERR_FUNC,
                field="xc",
            )
        if (
            self.solv_model != ffi.GDFT_SOLV_NONE
            and self.solvent
            and not require_lib_g16().gdft_solvent_exists(c_str(self.solvent))
        ):
            raise GDFTValidationError(
                f"unknown solvent '{self.solvent}'",
                code=ffi.GDFT_ERR_SOLVENT,
                field="solvent",
            )

    def _clone_cfg(self) -> _SCFBase:
        out = copy.copy(self)
        out._c_res = None
        out.converged = False
        return out

    # PySCF-style fluent modifiers
    def density_fit(self, auxbasis: str | None = None) -> _SCFBase:
        out = self._clone_cfg()
        out.with_df = True
        out.auxbasis = auxbasis
        return out

    def newton(self) -> _SCFBase:
        out = self._clone_cfg()
        out.qc = True
        return out

    def x2c(self) -> _SCFBase:
        out = self._clone_cfg()
        out.rel_model = ffi.GDFT_REL_X2C
        return out

    sfx2c1e = x2c

    def dkh2(self) -> _SCFBase:
        out = self._clone_cfg()
        out.rel_model = ffi.GDFT_REL_DKH2
        return out

    def PCM(self, solvent: str = "water", method: str = "IEFPCM", eps: float = 0.0) -> _SCFBase:
        out = self._clone_cfg()
        m = method.strip().lower()
        if m in ("iefpcm", "pcm"):
            out.solv_model = ffi.GDFT_SOLV_IEFPCM
        elif m in ("cpcm", "c-pcm", "cosmo"):
            out.solv_model = ffi.GDFT_SOLV_CPCM
        elif m == "ddcosmo":
            out.solv_model = ffi.GDFT_SOLV_DDCOSMO
        elif m == "smd":
            out.solv_model = ffi.GDFT_SOLV_SMD
        else:
            raise GDFTValidationError(f"unknown PCM method '{method}'", code=ffi.GDFT_ERR_SOLVENT, field="method")
        out.solvent = solvent
        out.solv_eps = float(eps)
        return out

    def DDCOSMO(self, solvent: str = "water", eps: float = 0.0) -> _SCFBase:
        return self.PCM(solvent=solvent, method="DDCOSMO", eps=eps)

    ddCOSMO = DDCOSMO

    def CPCM(self, solvent: str = "water", eps: float = 0.0) -> _SCFBase:
        return self.PCM(solvent=solvent, method="CPCM", eps=eps)

    def SMD(self, solvent: str = "water", eps: float = 0.0) -> _SCFBase:
        return self.PCM(solvent=solvent, method="SMD", eps=eps)

    def dispersion(self, model: str = "d3bj") -> _SCFBase:
        out = self._clone_cfg()
        m = model.strip().lower()
        if m in ("d3bj", "gd3bj"):
            out.disp_model = ffi.GDFT_DISP_D3BJ
        elif m in ("d3", "gd3"):
            out.disp_model = ffi.GDFT_DISP_D3
        elif m in ("none", ""):
            out.disp_model = ffi.GDFT_DISP_NONE
        else:
            raise GDFTValidationError(
                f"unknown dispersion model '{model}'", code=ffi.GDFT_ERR_METHOD_COMPAT, field="disp"
            )
        return out

    def _populate_from_c_res(self, c_res: ffi.gdft_mf_res) -> None:
        self._free_c_res()
        self._c_res = c_res
        self.converged = bool(c_res.converged)
        self.iters = int(c_res.iters)
        self.e_tot = float(c_res.e_tot)
        self.e_nuc = float(c_res.e_nuc)
        self.e_elec = float(c_res.e_elec)
        self.e_disp = float(c_res.e_disp)
        self.e_solv = float(c_res.e_solv)
        self.s2 = float(c_res.s2)
        self.s2a = float(c_res.s2a)
        self.nao = int(c_res.nao)
        self.nmo = int(c_res.nmo)
        self._dip_au = np.array([c_res.dip[0], c_res.dip[1], c_res.dip[2]], dtype=np.float64)
        self._mulliken = copy_double_ptr(c_res.mulliken, (c_res.natm,))

        if c_res.unres:
            ea = copy_double_ptr(c_res.mo_energy, (c_res.nmo,))
            eb = copy_double_ptr(c_res.mo_energy_b, (c_res.nmo,))
            ca = copy_double_ptr(c_res.mo_coeff, (c_res.nao, c_res.nmo))
            cb = copy_double_ptr(c_res.mo_coeff_b, (c_res.nao, c_res.nmo))
            oa = copy_double_ptr(c_res.mo_occ, (c_res.nmo,))
            ob = copy_double_ptr(c_res.mo_occ_b, (c_res.nmo,))
            da = copy_double_ptr(c_res.dm, (c_res.nao, c_res.nao))
            db = copy_double_ptr(c_res.dm_b, (c_res.nao, c_res.nao))
            self.mo_energy = np.stack([ea, eb], axis=0) if ea is not None and eb is not None else None
            self.mo_coeff = np.stack([ca, cb], axis=0) if ca is not None and cb is not None else None
            self.mo_occ = np.stack([oa, ob], axis=0) if oa is not None and ob is not None else None
            self._dm = np.stack([da, db], axis=0) if da is not None and db is not None else None
        else:
            self.mo_energy = copy_double_ptr(c_res.mo_energy, (c_res.nmo,))
            self.mo_coeff = copy_double_ptr(c_res.mo_coeff, (c_res.nao, c_res.nmo))
            self.mo_occ = copy_double_ptr(c_res.mo_occ, (c_res.nmo,))
            self._dm = copy_double_ptr(c_res.dm, (c_res.nao, c_res.nao))

    def kernel(self, guess: _SCFBase | None = None) -> float:
        """Run SCF in C11 and return total energy in Hartree (exact PySCF convention)."""
        self.validate()
        spec, _k1 = self.mol._to_c_spec()
        cfg, _k2 = self._to_c_cfg()
        guess_ptr = ctypes.byref(guess._c_res.ckpt) if (guess is not None and guess._c_res is not None) else None
        c_res = ffi.gdft_mf_res()
        diag = ffi.gdft_diag()
        rc = require_lib_g16().gdft_exec_scf(
            ctypes.byref(spec),
            ctypes.byref(cfg),
            guess_ptr,
            ctypes.byref(c_res),
            ctypes.byref(diag),
        )
        if rc != ffi.GDFT_OK:
            require_lib_gdft().gdft_mf_res_free(ctypes.byref(c_res))
            check_rc(rc, diag)
        self._populate_from_c_res(c_res)
        return self.e_tot

    scf = kernel

    def run(self, *args: Any, **kwargs: Any) -> _SCFBase:
        self.kernel(*args, **kwargs)
        return self

    def make_rdm1(self) -> np.ndarray:
        if self._dm is None:
            raise GDFTValidationError("SCF has not been run yet", code=ffi.GDFT_ERR_STATE, field="mf")
        return self._dm.copy()

    def energy_nuc(self) -> float:
        return self.mol.energy_nuc()

    def energy_elec(self) -> tuple[float, float]:
        return (self.e_elec, 0.0)

    def energy_tot(self) -> float:
        return self.e_tot

    def dip_moment(self, unit: str = "Debye") -> np.ndarray:
        if self._dip_au is None:
            raise GDFTValidationError("SCF has not been run yet", code=ffi.GDFT_ERR_STATE, field="mf")
        u = unit.strip().lower()
        if u in ("debye", "d"):
            return self._dip_au * DEBYE_PER_AU
        if u in ("au", "a.u."):
            return self._dip_au.copy()
        raise GDFTValidationError(f"unknown dipole unit '{unit}'", code=ffi.GDFT_ERR_PARAM, field="unit")

    def mulliken_pop(self) -> tuple[np.ndarray, np.ndarray]:
        if self._mulliken is None:
            raise GDFTValidationError("SCF has not been run yet", code=ffi.GDFT_ERR_STATE, field="mf")
        chg = self._mulliken.copy()
        pop = self.mol.atom_charges().astype(np.float64) - chg
        return pop, chg

    def stability(self, *, opt: bool = False) -> tuple[int, float]:
        """Check wavefunction stability (and optionally re-optimize with opt=True)."""
        self.validate()
        spec, _k1 = self.mol._to_c_spec()
        cfg, _k2 = self._to_c_cfg()
        scfg = ffi.gdft_stab_cfg()
        scfg.opt_wfn = 1 if opt else 0
        mf_ptr = ctypes.byref(self._c_res) if self._c_res is not None else None
        out = ffi.gdft_stab_res()
        diag = ffi.gdft_diag()
        rc = require_lib_g16().gdft_exec_stab(
            ctypes.byref(spec),
            ctypes.byref(cfg),
            mf_ptr,
            ctypes.byref(scfg),
            ctypes.byref(out),
            ctypes.byref(diag),
        )
        if rc != ffi.GDFT_OK:
            require_lib_gdft().gdft_stab_res_free(ctypes.byref(out))
            check_rc(rc, diag)
        unstable = int(out.unstable)
        eig = float(out.lowest_eig)
        if opt:
            new_mf = ffi.gdft_mf_res()
            ctypes.memmove(ctypes.byref(new_mf), ctypes.byref(out.mf), ctypes.sizeof(ffi.gdft_mf_res))
            ctypes.memset(ctypes.byref(out.mf), 0, ctypes.sizeof(ffi.gdft_mf_res))
            self._populate_from_c_res(new_mf)
        require_lib_gdft().gdft_stab_res_free(ctypes.byref(out))
        return unstable, eig

    def as_scanner(self) -> Any:
        def _scanner(mol_or_geom: Mole | Any) -> float:
            m = mol_or_geom if isinstance(mol_or_geom, Mole) else self.mol.set_geom_(mol_or_geom, inplace=False)
            clone = self._clone_cfg()
            clone.mol = m
            e = clone.kernel()
            self.e_tot = clone.e_tot
            self.converged = clone.converged
            return e

        return _scanner

    # Composable downstream method factories (PySCF conventions)
    def nuc_grad_method(self) -> Any:
        from . import grad

        return grad.Gradients(self)

    Gradients = nuc_grad_method

    def Hessian(self, *, temp_k: float = 298.15, press_atm: float = 1.0) -> Any:
        from . import hessian

        return hessian.Hessian(self, temp_k=temp_k, press_atm=press_atm)

    def MP2(self, frozen: int = 0) -> Any:
        from . import mp

        return mp.MP2(self, frozen=frozen)

    def CCSD(self, frozen: int = 0) -> Any:
        from . import cc

        return cc.CCSD(self, frozen=frozen)

    def TDA(self, nstates: int = 3) -> Any:
        from . import tdscf

        return tdscf.TDA(self, nstates=nstates)

    def TDHF(self, nstates: int = 3) -> Any:
        from . import tdscf

        return tdscf.TDHF(self, nstates=nstates)

    def TDDFT(self, nstates: int = 3) -> Any:
        from . import tdscf

        return tdscf.TDDFT(self, nstates=nstates)

    def CASSCF(self, ncas: int, nelecas: int | tuple[int, int]) -> Any:
        from . import mcscf

        return mcscf.CASSCF(self, ncas, nelecas)

    def NMR(self) -> Any:
        from . import prop

        return prop.NMR(self)

    def Optimizer(self, **kwargs: Any) -> Any:
        from . import geomopt

        return geomopt.Optimizer(self, **kwargs)


class RHF(_SCFBase):
    _method_code = ffi.GDFT_METHOD_RHF


class UHF(_SCFBase):
    _method_code = ffi.GDFT_METHOD_UHF


class ROHF(_SCFBase):
    _method_code = ffi.GDFT_METHOD_ROHF


def SCF(mol: Mole, **kwargs: Any) -> _SCFBase:
    """Return RHF for closed-shell molecules and UHF for open-shell molecules."""
    mol._ensure_built()
    return RHF(mol, **kwargs) if mol.spin == 0 else UHF(mol, **kwargs)


__all__ = ["RHF", "ROHF", "SCF", "UHF", "_SCFBase"]
