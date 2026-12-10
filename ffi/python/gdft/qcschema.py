r"""MolSSI QCSchema v1 adapter (AtomicInput / AtomicResult) for QCEngine, QCArchive, QuAcc, and Jobflow.

All QCSchema ``AtomicResult`` energies, gradients, Hessians, and properties follow QCSchema atomic units (Hartree, bohr, :math:`\mathrm{Hartree}/\mathrm{bohr}`, :math:`\mathrm{Hartree}/\mathrm{bohr}^2`).
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from . import cc, dft, mp, scf
from .errors import GDFTValidationError
from .gto import Mole


def qcschema_mol(mol: Mole) -> dict[str, Any]:
    """Export a gdft.gto.Mole to a MolSSI QCSchema Molecule dictionary (coordinates in Bohr)."""
    mol._ensure_built()
    coords = np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64).reshape(-1).tolist()
    return {
        "schema_name": "qcschema_molecule",
        "schema_version": 2,
        "symbols": [mol.atom_symbol(i) for i in range(mol.natm)],
        "geometry": coords,
        "molecular_charge": float(mol.charge),
        "molecular_multiplicity": int(mol.spin) + 1,
    }


def qcschema_load_mol(mol_dict: dict[str, Any], *, basis: str = "def2-svp") -> Mole:
    """Build a gdft.gto.Mole from a MolSSI QCSchema Molecule dictionary (coordinates in Bohr)."""
    symbols = mol_dict.get("symbols")
    geom = mol_dict.get("geometry")
    if not symbols or geom is None or len(geom) != 3 * len(symbols):
        raise GDFTValidationError("QCSchema molecule must define symbols and 3*natm geometry in Bohr")
    atoms = [
        (str(symbols[i]), (float(geom[3 * i]), float(geom[3 * i + 1]), float(geom[3 * i + 2])))
        for i in range(len(symbols))
    ]
    charge = round(float(mol_dict.get("molecular_charge", 0.0)))
    mult = int(mol_dict.get("molecular_multiplicity", 1))
    return Mole(atom=atoms, basis=basis, charge=charge, spin=max(0, mult - 1), unit="Bohr").build()


def compute(atomic_input: dict[str, Any] | str) -> dict[str, Any]:
    """Execute a MolSSI QCSchema AtomicInput (dict or JSON string) and return an AtomicResult dict."""
    inp = json.loads(atomic_input) if isinstance(atomic_input, str) else dict(atomic_input)
    driver = str(inp.get("driver", "energy")).strip().lower()
    if driver not in ("energy", "gradient", "hessian"):
        raise GDFTValidationError(f"Unsupported QCSchema driver {driver!r}; expected energy, gradient, or hessian")
    model = inp.get("model") or {}
    method = str(model.get("method", "hf")).strip().lower()
    basis = str(model.get("basis", "def2-svp")).strip()
    keywords = dict(inp.get("keywords") or {})
    mol = qcschema_load_mol(inp["molecule"], basis=basis)

    nthreads = int(keywords.get("nthreads", 0))
    if method in ("hf", "rhf", "uhf", "rohf", "mp2", "ccsd", "ccsd(t)"):
        mf = scf.RHF(mol, nthreads=nthreads) if mol.spin == 0 else scf.UHF(mol, nthreads=nthreads)
    else:
        mf = dft.RKS(mol, xc=method, nthreads=nthreads) if mol.spin == 0 else dft.UKS(mol, xc=method, nthreads=nthreads)
    if keywords.get("density_fit"):
        mf = mf.density_fit()
    if keywords.get("solvent"):
        solv_model = str(keywords.get("scrf", "iefpcm")).lower()
        if solv_model == "ddcosmo":
            mf = mf.ddCOSMO(solvent=str(keywords["solvent"]))
        elif solv_model == "smd":
            mf = mf.SMD(solvent=str(keywords["solvent"]))
        else:
            mf = mf.PCM(solvent=str(keywords["solvent"]))
    if keywords.get("dispersion"):
        mf = mf.D3()

    e_scf = float(mf.kernel())
    props: dict[str, Any] = {
        "return_energy": e_scf,
        "scf_total_energy": e_scf,
        "scf_iterations": int(mf.iters),
        "calcinfo_natom": int(mol.natm),
        "calcinfo_nbasis": int(mol.nao),
    }

    if method == "mp2":
        m = mp.MP2(mf)
        m.kernel()
        e_tot = float(m.e_tot)
        props["return_energy"] = e_tot
        props["mp2_correlation_energy"] = float(m.e_corr)
        if driver == "energy":
            ret: Any = e_tot
        elif driver == "gradient":
            ret = m.nuc_grad_method().kernel().tolist()
        else:
            ret = m.Hessian().kernel().tolist()
    elif method in ("ccsd", "ccsd(t)"):
        c = cc.CCSD(mf) if method == "ccsd" else cc.CCSDT(mf)
        c.kernel()
        e_tot = float(c.e_tot)
        props["return_energy"] = e_tot
        props["ccsd_correlation_energy"] = float(c.e_corr)
        if driver != "energy":
            raise GDFTValidationError(f"QCSchema driver {driver!r} is not supported for {method}")
        ret = e_tot
    else:
        if driver == "energy":
            ret = e_scf
        elif driver == "gradient":
            ret = mf.Gradients().kernel().tolist()
        else:
            ret = mf.Hessian().kernel().tolist()

    return {
        "schema_name": "qcschema_output",
        "schema_version": 1,
        "driver": driver,
        "model": {"method": model.get("method", "hf"), "basis": basis},
        "molecule": qcschema_mol(mol),
        "keywords": keywords,
        "return_result": ret,
        "properties": props,
        "success": bool(mf.converged),
        "provenance": {"creator": "gdft", "routine": "gdft.qcschema.compute"},
    }


__all__ = ["compute", "qcschema_load_mol", "qcschema_mol"]
