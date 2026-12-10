"""Structured screening pipelines: DataFrames, NumPy arrays, CSV, JSON, QCSchema, and interop."""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import time

import gdft
import numpy as np
import pint
from ase import Atoms
from gdft import ad, dft, qcschema, solvent, tools

_UREG = pint.UnitRegistry()
_UREG.enable_contexts("energy", "spectroscopy", "boltzmann")

_SERIES: list[tuple[str, str]] = [
    (
        "water",
        """
            O   0.000000   0.000000   0.117300
            H   0.000000   0.757200  -0.469200
            H   0.000000  -0.757200  -0.469200
        """,
    ),
    (
        "formaldehyde",
        """
            C   0.000000   0.000000  -0.528800
            O   0.000000   0.000000   0.675600
            H   0.000000   0.937700  -1.116000
            H   0.000000  -0.937700  -1.116000
        """,
    ),
    (
        "methanol",
        """
            C  -0.660000   0.000000   0.000000
            O   0.760000   0.000000   0.000000
            H  -1.050000   1.020000   0.000000
            H  -1.050000  -0.510000   0.890000
            H  -1.050000  -0.510000  -0.890000
            H   1.120000   0.890000   0.000000
        """,
    ),
    (
        "formamide",
        """
            C   0.000000   0.421000   0.000000
            O   0.000000   1.638000   0.000000
            N   1.148000  -0.312000   0.000000
            H  -0.955000  -0.132000   0.000000
            H   2.025000   0.184000   0.000000
            H   1.142000  -1.320000   0.000000
        """,
    ),
]


def _screen_mol(
    name: str, geom: str
) -> tuple[dict[str, float | int | str], gdft.Mole, dft.RKS]:
    """Run gas-phase and CPCM aqueous RKS on one molecule and collect structured observables."""
    mol = gdft.M(atom=geom, basis="6-31g*", unit="Angstrom")
    t0 = time.perf_counter()
    mf_gas = dft.RKS(mol, xc="pbe").run()
    mf_aq = solvent.CPCM(dft.RKS(mol, xc="pbe"), solvent="water").run()
    elapsed_ms = (time.perf_counter() - t0) * 1.0e3
    assert mf_gas.converged and mf_aq.converged

    mo_e = np.asarray(mf_gas.mo_energy, dtype=np.float64)
    mo_occ = np.asarray(mf_gas.mo_occ, dtype=np.float64)
    occ_idx = np.where(mo_occ > 0.5)[0]
    virt_idx = np.where(mo_occ <= 0.5)[0]
    gap_ev = (
        ((float(mo_e[virt_idx[0]] - mo_e[occ_idx[-1]])) * _UREG.hartree)
        .to("eV")
        .magnitude
    )
    dip_debye = float(np.linalg.norm(mf_gas.dip_moment(unit="Debye")))
    dg_solv_kcal = (
        ((float(mf_aq.e_tot - mf_gas.e_tot)) * _UREG.hartree).to("kcal/mol").magnitude
    )

    row: dict[str, float | int | str] = {
        "name": name,
        "natm": int(mol.natm),
        "e_gas_ha": float(mf_gas.e_tot),
        "gap_ev": float(gap_ev),
        "dipole_debye": dip_debye,
        "dg_solv_kcal": float(dg_solv_kcal),
        "wall_ms": float(elapsed_ms),
    }
    return row, mol, mf_gas


def main() -> None:
    """Screen a molecular series into structured tables, DataFrames, JSON, CSV, and interop."""
    rows: list[dict[str, float | int | str]] = []
    last_mol: gdft.Mole | None = None
    last_mf: dft.RKS | None = None
    for name, geom in _SERIES:
        row, mol, mf = _screen_mol(name, geom)
        rows.append(row)
        last_mol, last_mf = mol, mf

    assert last_mol is not None and last_mf is not None
    dtype = np.dtype(
        [
            ("name", "U16"),
            ("natm", "i4"),
            ("e_gas_ha", "f8"),
            ("gap_ev", "f8"),
            ("dipole_debye", "f8"),
            ("dg_solv_kcal", "f8"),
            ("wall_ms", "f8"),
        ]
    )
    arr = np.array([tuple(r[k] for k in dtype.names) for r in rows], dtype=dtype)
    assert len(arr) == len(_SERIES)

    csv_buf = io.StringIO()
    writer = csv.DictWriter(csv_buf, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    csv_text = csv_buf.getvalue()

    qcs_dict = qcschema.qcschema_mol(last_mol)
    json_payload = json.dumps({"series": rows, "qcschema": qcs_dict}, indent=2)
    orb_rows = [
        {"mo_index": i, "energy_ha": float(e), "occ": float(o)}
        for i, (e, o) in enumerate(zip(last_mf.mo_energy, last_mf.mo_occ, strict=True))
    ]
    assert len(orb_rows) == last_mf.mo_energy.shape[0]

    df_backends: list[str] = []
    if importlib.util.find_spec("pandas") is not None:
        import pandas as pd

        df_pd = pd.DataFrame(rows)
        assert df_pd.shape == (len(_SERIES), 7)
        df_backends.append(f"pandas{df_pd.shape}")
    if importlib.util.find_spec("polars") is not None:
        import polars as pl

        df_pl = pl.DataFrame(rows)
        assert df_pl.shape == (len(_SERIES), 7)
        df_backends.append(f"polars{df_pl.shape}")

    atoms = Atoms(
        symbols=[last_mol.atom_symbol(i) for i in range(last_mol.natm)],
        positions=last_mol.atom_coords(unit="Angstrom"),
    )
    molden_text = tools.to_molden(last_mf)
    dl_mo = ad.GDFTDLPackTensor.from_array(np.ascontiguousarray(last_mf.mo_coeff))
    mo_zc = np.from_dlpack(dl_mo)
    assert atoms is not None and np.allclose(mo_zc, last_mf.mo_coeff)

    print("Structured molecular screening pipeline (pbe / def2-svp, CPCM water)")
    for rec in arr:
        print(
            f"  {rec['name']:<13s} E={rec['e_gas_ha']:11.6f} Ha  "
            f"gap={rec['gap_ev']:5.2f} eV  dip={rec['dipole_debye']:4.2f} D  "
            f"dG_solv={rec['dg_solv_kcal']:+6.2f} kcal/mol  t={rec['wall_ms']:6.1f} ms"
        )
    print("In-memory data pipeline exports")
    print(f"  NumPy struct  : shape={arr.shape}, fields={list(dtype.names)}")
    print(
        f"  DataFrames    : {df_backends if df_backends else ['none installed (NumPy/CSV/JSON active)']}"
    )
    print(
        f"  CSV / JSON    : {len(csv_text.splitlines())} CSV lines, {len(json_payload)} JSON chars"
    )
    print(
        f"  QCSchema      : {len(qcs_dict['symbols'])} atoms, orbital table rows={len(orb_rows)}"
    )
    print(
        f"  ASE/Molden/DL : {len(atoms)} atoms, {len(molden_text)} Molden chars, MO {mo_zc.shape}"
    )


if __name__ == "__main__":
    main()
