"""Composable multi-step DAG workflow engine backed directly by C11 gdft_validate_workflow / gdft_exec_workflow."""

from __future__ import annotations

import ctypes
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import _ffi as ffi
from ._bridge import ANG_PER_BOHR, c_str, copy_double_ptr, require_lib_g16, require_lib_gdft
from .errors import GDFTValidationError, check_rc
from .gto import Mole
from .scf import _SCFBase

DEP_NONE = -1
DEP_PREV = -2


@dataclass
class _StepSpec:
    id: str
    kind: int
    depends_on: int | str = DEP_PREV
    pass_geom: bool = True
    pass_wfn: bool = True
    scf: _SCFBase | None = None
    cfg: Any = None


def _json_val(v: Any) -> Any:
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {str(k): _json_val(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_val(x) for x in v]
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


@dataclass
class StepResult:
    id: str
    kind: int
    converged: bool
    e_tot: float
    e_corr: float = 0.0
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this StepResult into a JSON-compatible dictionary."""
        return {
            "id": self.id,
            "kind": int(self.kind),
            "converged": bool(self.converged),
            "e_tot": float(self.e_tot),
            "e_corr": float(self.e_corr),
            "data": _json_val(self.data),
        }

    def to_json(self) -> str:
        """Serialize this StepResult to a JSON string."""
        return json.dumps(self.to_dict())


@dataclass
class WorkflowResult:
    steps: dict[str, StepResult]
    order: list[str]
    final_mol: Mole

    def to_dict(self) -> dict[str, Any]:
        """Serialize this WorkflowResult into a JSON-compatible dictionary."""
        return {
            "order": list(self.order),
            "final_mol": self.final_mol.to_dict(),
            "steps": {k: v.to_dict() for k, v in self.steps.items()},
        }

    def to_json(self) -> str:
        """Serialize this WorkflowResult to a JSON string."""
        return json.dumps(self.to_dict())


class Workflow:
    """Composable multi-step calculation pipeline (Gaussian Link1 / Opt Freq / TS-IRC / Opt-PostHF)."""

    def __init__(self, mol: Mole, default_scf: _SCFBase | None = None, *, has_init_hess: bool = False) -> None:
        if not isinstance(mol, Mole):
            raise GDFTValidationError("mol must be a gdft.gto.Mole instance", code=ffi.GDFT_ERR_NULL, field="mol")
        mol._ensure_built()
        self.mol = mol
        self.default_scf = default_scf
        self.has_init_hess = bool(has_init_hess)
        self._steps: list[_StepSpec] = []

    def _add(self, spec: _StepSpec) -> Workflow:
        self._steps.append(spec)
        return self

    def add_scf(
        self,
        step_id: str = "scf",
        *,
        scf: _SCFBase | None = None,
        depends_on: int | str = DEP_PREV,
        pass_geom: bool = True,
        pass_wfn: bool = True,
    ) -> Workflow:
        return self._add(_StepSpec(step_id, ffi.GDFT_STEP_SCF, depends_on, pass_geom, pass_wfn, scf))

    def add_grad(
        self,
        step_id: str = "grad",
        *,
        scf: _SCFBase | None = None,
        root: int = 0,
        root_tda: bool = False,
        depends_on: int | str = DEP_PREV,
        pass_geom: bool = True,
        pass_wfn: bool = True,
    ) -> Workflow:
        cfg = ffi.gdft_grad_cfg()
        cfg.root = int(root)
        cfg.root_tda = 1 if root_tda else 0
        return self._add(_StepSpec(step_id, ffi.GDFT_STEP_GRAD, depends_on, pass_geom, pass_wfn, scf, cfg))

    def add_hess(
        self,
        step_id: str = "freq",
        *,
        scf: _SCFBase | None = None,
        temp_k: float = 298.15,
        press_atm: float = 1.0,
        depends_on: int | str = DEP_PREV,
        pass_geom: bool = True,
        pass_wfn: bool = True,
    ) -> Workflow:
        cfg = ffi.gdft_hess_cfg()
        cfg.temp_k = float(temp_k)
        cfg.press_atm = float(press_atm)
        return self._add(_StepSpec(step_id, ffi.GDFT_STEP_HESS, depends_on, pass_geom, pass_wfn, scf, cfg))

    def add_mp2(
        self,
        step_id: str = "mp2",
        *,
        scf: _SCFBase | None = None,
        frozen: int = 0,
        depends_on: int | str = DEP_PREV,
        pass_geom: bool = True,
        pass_wfn: bool = True,
    ) -> Workflow:
        cfg = ffi.gdft_mp2_cfg()
        cfg.frozen = int(frozen)
        cfg.density_fit = 1
        return self._add(_StepSpec(step_id, ffi.GDFT_STEP_MP2, depends_on, pass_geom, pass_wfn, scf, cfg))

    def add_cc(
        self,
        step_id: str = "ccsd",
        *,
        kind: int = ffi.GDFT_CC_CCSD,
        scf: _SCFBase | None = None,
        frozen: int = 0,
        nstates: int = 0,
        depends_on: int | str = DEP_PREV,
        pass_geom: bool = True,
        pass_wfn: bool = True,
    ) -> Workflow:
        cfg = ffi.gdft_cc_cfg()
        cfg.kind = int(kind)
        cfg.frozen = int(frozen)
        cfg.nstates = int(nstates)
        return self._add(_StepSpec(step_id, ffi.GDFT_STEP_CC, depends_on, pass_geom, pass_wfn, scf, cfg))

    def add_td(
        self,
        step_id: str = "tddft",
        *,
        scf: _SCFBase | None = None,
        tda: bool = False,
        nstates: int = 3,
        mult: int = ffi.GDFT_SINGLET,
        depends_on: int | str = DEP_PREV,
        pass_geom: bool = True,
        pass_wfn: bool = True,
    ) -> Workflow:
        cfg = ffi.gdft_td_cfg()
        cfg.tda = 1 if tda else 0
        cfg.nstates = int(nstates)
        cfg.mult = int(mult)
        return self._add(_StepSpec(step_id, ffi.GDFT_STEP_TD, depends_on, pass_geom, pass_wfn, scf, cfg))

    def add_opt(
        self,
        step_id: str = "opt",
        *,
        scf: _SCFBase | None = None,
        ts: bool = False,
        max_steps: int = 100,
        calcfc: int = 0,
        depends_on: int | str = DEP_PREV,
        pass_geom: bool = True,
        pass_wfn: bool = True,
    ) -> Workflow:
        cfg = ffi.gdft_opt_cfg()
        require_lib_gdft().gdft_opt_cfg_default(ctypes.byref(cfg))
        cfg.ts = 1 if ts else 0
        cfg.max_steps = int(max_steps)
        cfg.calcfc = int(calcfc)
        kind = ffi.GDFT_STEP_TS if ts else ffi.GDFT_STEP_OPT
        return self._add(_StepSpec(step_id, kind, depends_on, pass_geom, pass_wfn, scf, cfg))

    def add_ts(
        self,
        step_id: str = "ts",
        *,
        scf: _SCFBase | None = None,
        max_steps: int = 100,
        calcfc: int = 1,
        depends_on: int | str = DEP_PREV,
    ) -> Workflow:
        return self.add_opt(step_id, scf=scf, ts=True, max_steps=max_steps, calcfc=calcfc, depends_on=depends_on)

    def add_irc(
        self,
        step_id: str = "irc",
        *,
        scf: _SCFBase | None = None,
        direction: int = 0,
        max_points: int = 10,
        step_size: float = 0.1,
        depends_on: int | str = DEP_PREV,
        pass_geom: bool = True,
    ) -> Workflow:
        cfg = ffi.gdft_irc_cfg()
        cfg.dir = int(direction)
        cfg.max_points = int(max_points)
        cfg.step_size = float(step_size)
        return self._add(_StepSpec(step_id, ffi.GDFT_STEP_IRC, depends_on, pass_geom, False, scf, cfg))

    def add_stab(
        self,
        step_id: str = "stab",
        *,
        scf: _SCFBase | None = None,
        opt_wfn: bool = False,
        depends_on: int | str = DEP_PREV,
        pass_geom: bool = True,
        pass_wfn: bool = True,
    ) -> Workflow:
        cfg = ffi.gdft_stab_cfg()
        cfg.opt_wfn = 1 if opt_wfn else 0
        return self._add(_StepSpec(step_id, ffi.GDFT_STEP_STAB, depends_on, pass_geom, pass_wfn, scf, cfg))

    def add_prop(
        self,
        step_id: str = "prop",
        *,
        scf: _SCFBase | None = None,
        flags: int = 0,
        depends_on: int | str = DEP_PREV,
        pass_geom: bool = True,
        pass_wfn: bool = True,
    ) -> Workflow:
        cfg = ffi.gdft_prop_cfg()
        cfg.flags = int(flags)
        return self._add(_StepSpec(step_id, ffi.GDFT_STEP_PROP, depends_on, pass_geom, pass_wfn, scf, cfg))

    def _build_c_plan(self) -> tuple[ffi.gdft_wf_plan, list[Any]]:
        keep: list[Any] = []
        mol_spec, k_mol = self.mol._to_c_spec()
        keep.extend(k_mol)
        keep.append(mol_spec)

        plan = ffi.gdft_wf_plan()
        plan.mol = ctypes.pointer(mol_spec)
        plan.has_init_hess = 1 if self.has_init_hess else 0

        if self.default_scf is not None:
            dscf, k_d = self.default_scf._to_c_cfg()
            keep.extend(k_d)
            keep.append(dscf)
            plan.default_scf = ctypes.pointer(dscf)

        id_to_idx = {s.id: i for i, s in enumerate(self._steps)}
        n = len(self._steps)
        if n > 0:
            arr = (ffi.gdft_wf_step * n)()
            keep.append(arr)
            for i, s in enumerate(self._steps):
                st = arr[i]
                id_b = c_str(s.id)
                keep.append(id_b)
                st.id = id_b
                st.kind = int(s.kind)
                if isinstance(s.depends_on, str):
                    if s.depends_on not in id_to_idx:
                        raise GDFTValidationError(
                            f"step '{s.id}' depends on unknown step '{s.depends_on}'",
                            code=ffi.GDFT_ERR_WORKFLOW,
                            field="depends_on",
                        )
                    st.depends_on = id_to_idx[s.depends_on]
                else:
                    st.depends_on = int(s.depends_on)
                st.pass_geom = 1 if s.pass_geom else 0
                st.pass_wfn = 1 if s.pass_wfn else 0
                if s.scf is not None:
                    scfg, k_s = s.scf._to_c_cfg()
                    keep.extend(k_s)
                    keep.append(scfg)
                    st.scf = ctypes.pointer(scfg)
                if s.cfg is not None:
                    keep.append(s.cfg)
                    if s.kind == ffi.GDFT_STEP_GRAD:
                        st.grad = ctypes.pointer(s.cfg)
                    elif s.kind == ffi.GDFT_STEP_HESS:
                        st.hess = ctypes.pointer(s.cfg)
                    elif s.kind == ffi.GDFT_STEP_MP2:
                        st.mp2 = ctypes.pointer(s.cfg)
                    elif s.kind == ffi.GDFT_STEP_CC:
                        st.cc = ctypes.pointer(s.cfg)
                    elif s.kind == ffi.GDFT_STEP_TD:
                        st.td = ctypes.pointer(s.cfg)
                    elif s.kind == ffi.GDFT_STEP_CAS:
                        st.cas = ctypes.pointer(s.cfg)
                    elif s.kind in (ffi.GDFT_STEP_OPT, ffi.GDFT_STEP_TS):
                        st.opt = ctypes.pointer(s.cfg)
                    elif s.kind == ffi.GDFT_STEP_IRC:
                        st.irc = ctypes.pointer(s.cfg)
                    elif s.kind == ffi.GDFT_STEP_SCAN:
                        st.scan = ctypes.pointer(s.cfg)
                    elif s.kind == ffi.GDFT_STEP_STAB:
                        st.stab = ctypes.pointer(s.cfg)
                    elif s.kind == ffi.GDFT_STEP_PROP:
                        st.prop = ctypes.pointer(s.cfg)
            plan.steps = arr
            plan.nsteps = n
        return plan, keep

    def __repr__(self) -> str:
        ids = [s.id for s in self._steps]
        return f"<gdft.workflow.Workflow steps={ids!r} basis={self.mol.basis!r}>"

    def validate(self) -> None:
        """Validate the complete workflow DAG upfront in C."""
        plan, _keep = self._build_c_plan()
        diag = ffi.gdft_diag()
        rc = require_lib_gdft().gdft_validate_workflow(ctypes.byref(plan), ctypes.byref(diag))
        check_rc(rc, diag)

    def run(self) -> WorkflowResult:
        """Validate and execute the entire multi-step workflow in C11."""
        plan, _keep = self._build_c_plan()
        out = ffi.gdft_wf_res()
        diag = ffi.gdft_diag()
        rc = require_lib_g16().gdft_exec_workflow(ctypes.byref(plan), ctypes.byref(out), ctypes.byref(diag))
        try:
            check_rc(rc, diag)
            final_xyz = copy_double_ptr(out.final_xyz, (out.natm, 3))
            assert final_xyz is not None
            final_mol = self.mol.set_geom_(final_xyz * ANG_PER_BOHR, unit="Angstrom", inplace=False)
            results: dict[str, StepResult] = {}
            order: list[str] = []
            for i, spec in enumerate(self._steps):
                so = out.steps[i]
                data: dict[str, Any] = {}
                if spec.kind == ffi.GDFT_STEP_GRAD:
                    data["grad"] = copy_double_ptr(so.grad.grad, (so.grad.natm, 3))
                elif spec.kind == ffi.GDFT_STEP_HESS:
                    data["freq_cm"] = copy_double_ptr(so.hess.freq_cm, (so.hess.nmode,))
                    data["ir_int"] = copy_double_ptr(so.hess.ir_int, (so.hess.nmode,))
                    data["zpe"] = float(so.hess.zpe)
                    data["nimag"] = int(so.hess.nimag)
                    data["g_thermal"] = float(so.hess.g_thermal)
                elif spec.kind in (ffi.GDFT_STEP_OPT, ffi.GDFT_STEP_TS):
                    data["nsteps"] = int(so.opt.nsteps)
                    data["xyz_bohr"] = copy_double_ptr(so.opt.xyz_out, (so.opt.natm, 3))
                elif spec.kind == ffi.GDFT_STEP_TD:
                    data["exc_ha"] = copy_double_ptr(so.td.exc_ha, (so.td.nstates,))
                    data["osc"] = copy_double_ptr(so.td.osc, (so.td.nstates,))
                elif spec.kind == ffi.GDFT_STEP_STAB:
                    data["unstable"] = int(so.stab.unstable)
                    data["lowest_eig"] = float(so.stab.lowest_eig)
                elif spec.kind == ffi.GDFT_STEP_IRC:
                    data["s_pts"] = copy_double_ptr(so.irc.s_pts, (so.irc.npts,))
                    data["e_pts"] = copy_double_ptr(so.irc.e_pts, (so.irc.npts,))
                elif spec.kind == ffi.GDFT_STEP_PROP:
                    data["dip"] = np.array([so.prop.dip[0], so.prop.dip[1], so.prop.dip[2]], dtype=np.float64)
                    data["mulliken"] = copy_double_ptr(so.prop.mulliken, (so.prop.natm,))
                    data["nmr_iso"] = copy_double_ptr(so.prop.nmr_iso, (so.prop.natm,))
                results[spec.id] = StepResult(
                    id=spec.id,
                    kind=spec.kind,
                    converged=bool(so.converged),
                    e_tot=float(so.e_tot),
                    e_corr=float(so.e_corr),
                    data=data,
                )
                order.append(spec.id)
            return WorkflowResult(steps=results, order=order, final_mol=final_mol)
        finally:
            require_lib_gdft().gdft_wf_res_free(ctypes.byref(out))


def opt_freq(mol: Mole, scf: _SCFBase, *, max_steps: int = 100) -> WorkflowResult:
    """Gaussian-style Opt + Freq composable workflow."""
    return Workflow(mol, scf).add_opt("opt", max_steps=max_steps).add_hess("freq").run()


__all__ = ["DEP_NONE", "DEP_PREV", "StepResult", "Workflow", "WorkflowResult", "opt_freq"]
