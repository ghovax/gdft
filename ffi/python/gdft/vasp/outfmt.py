r"""Pure-Python in-memory VASP output formatters (``OUTCAR``, ``OSZICAR``, ``CONTCAR``, ``vasprun.xml``, ``EIGENVAL``).

All formatters accept a :class:`gdft.vasp.runner.VaspResult` and return strings strictly in memory
without writing temporary files to disk.
"""

from __future__ import annotations

from xml.etree import ElementTree as ET

import numpy as np

from .parser import write_poscar
from .runner import VaspResult


def format_contcar(res: VaspResult) -> str:
    """Format the final structure of ``res`` as a VASP5 ``CONTCAR`` string."""
    return write_poscar(res.final_poscar, direct=True, vasp5=True)


def format_oszicar(res: VaspResult) -> str:
    r"""Format ionic relaxation or AIMD step energies as a VASP ``OSZICAR`` string.

    For ``IBRION=0`` AIMD runs, emits ``T``, ``E``, ``F``, ``E0``, ``EK``, ``SP``, and ``SK``
    columns; for static SCF and ionic relaxations, emits ``F``, ``E0``, and ``d E``.
    """
    ibrion = int(res.job.incar.get("IBRION", -1))
    lines: list[str] = []
    prev_f = 0.0
    for st in res.steps:
        if ibrion == 0:
            e_tot_md = st.energy_free + st.energy_kin_ion
            lines.append(
                f"{st.step:4d} T={st.temperature:7.1f} E={e_tot_md:16.8E} "
                f"F={st.energy_free:16.8E} E0={st.energy_tot:16.8E} "
                f"EK={st.energy_kin_ion:12.5E} SP=  0.00E+00 SK=  0.00E+00"
            )
        else:
            de = st.energy_free - prev_f if st.step > 1 else 0.0
            lines.append(f"{st.step:4d} F={st.energy_free:16.8E} E0={st.energy_tot:16.8E}  d E ={de:13.6E}")
            prev_f = st.energy_free
    return "\n".join(lines) + ("\n" if lines else "")


def format_eigenval(res: VaspResult) -> str:
    r"""Format Kohn-Sham band eigenvalues and occupations as a VASP ``EIGENVAL`` string."""
    pos = res.final_poscar
    nk, nb = res.eigvals_ev.shape
    ispin = int(res.extra_tags.get("ispin", 1))
    lines: list[str] = [
        f"{pos.natm:5d}{pos.natm:5d}{1:5d}{ispin:5d}",
        f"  {pos.volume:16.8E}  {res.ecut_au:16.8E}  {res.sigma_au:16.8E}  0.00000000E+00  0.00000000E+00",
        "  1.000000000000000E-004",
        "  CAR",
        f" {pos.comment or 'gdft.vasp'}",
        f"{round(res.nelec):6d}{nk:6d}{nb:6d}",
    ]
    for ik in range(nk):
        kx, ky, kz = res.kpts_frac[ik]
        w = res.kpts_wgt[ik]
        lines.append("")
        lines.append(f"  {kx:14.7E}  {ky:14.7E}  {kz:14.7E}  {w:14.7E}")
        for ib in range(nb):
            lines.append(f"{ib + 1:5d}  {res.eigvals_ev[ik, ib]:14.6f}  {res.occ[ik, ib]:10.6f}")
    return "\n".join(lines) + "\n"


def format_outcar(res: VaspResult) -> str:
    r"""Format a VASP-compatible ``OUTCAR`` report string in memory.

    Includes ``POTCAR`` summary, ``INCAR`` tags, direct and reciprocal lattice vectors,
    cell volume, k-point table, Fermi level and eigenvalues, total/free energy decomposition,
    Cartesian positions and forces (:math:`\mathrm{eV}/\text{\AA}`), Cauchy stress in kBar,
    and finite-difference phonon frequencies (:math:`\mathrm{cm}^{-1}`) when present.
    """
    pos = res.final_poscar
    lat = pos.lattice
    recip = np.linalg.inv(lat).T  # without 2*pi, matching VASP OUTCAR convention
    lines: list[str] = [
        " gdft.vasp native C11 plane-wave DFT front end",
        " -----------------------------------------------------------------------------",
        f" SYSTEM = {res.job.incar.get('SYSTEM', pos.comment or 'gdft.vasp')}",
        f" XC = {res.xc} (kernel={res.xc_kernel})  ENCUT = {res.ecut_au * 27.211386245988:.3f} eV",
        f" NFFT = {res.nfft[0]} {res.nfft[1]} {res.nfft[2]}  NELECT = {res.nelec:.6f}  NSYM = {res.nsym}",
        "",
    ]

    if res.potcar_species:
        for sp in res.potcar_species:
            lines.append(f" POTCAR:   {sp.titel or sp.header}")
            lines.append(
                f"   VRHFIN ={sp.vrhfin}  ZVAL = {sp.zval:.3f}  POMASS = {sp.pomass:.3f}  ENMAX = {sp.enmax:.3f}"
            )
        lines.append("")
    else:
        lines.append(" POTCAR:   built-in open GTH/HGH pseudopotentials (gdft.pbc.pw)")
        lines.append("")

    lines.append(f" volume of cell : {res.final_poscar.volume:12.4f}")
    lines.append("      direct lattice vectors                 reciprocal lattice vectors")
    for i in range(3):
        lines.append(
            f"  {lat[i, 0]:12.9f} {lat[i, 1]:12.9f} {lat[i, 2]:12.9f}    "
            f"{recip[i, 0]:12.9f} {recip[i, 1]:12.9f} {recip[i, 2]:12.9f}"
        )
    lines.append("")

    nk, nb = res.eigvals_ev.shape
    lines.append(f" k-points in reciprocal lattice and weights: {nk} (full BZ: {res.nk_full})")
    for ik in range(nk):
        kx, ky, kz = res.kpts_frac[ik]
        lines.append(f"  {kx:10.6f} {ky:10.6f} {kz:10.6f}  {res.kpts_wgt[ik]:10.6f}")
    lines.append("")

    lines.append(f" E-fermi : {res.e_fermi_ev:10.4f}     XC(G=0):   0.0000     alpha+bet :   0.0000")
    for ik in range(nk):
        kx, ky, kz = res.kpts_frac[ik]
        lines.append(f" k-point {ik + 1:4d} :  {kx:8.4f} {ky:8.4f} {kz:8.4f}")
        lines.append("  band No.  band energies     occupation")
        for ib in range(nb):
            lines.append(f"  {ib + 1:6d}  {res.eigvals_ev[ik, ib]:14.4f}  {res.occ[ik, ib]:12.5f}")
    lines.append("")

    if res.stress_kbar is not None:
        sk = res.stress_kbar
        # VASP order: XX YY ZZ XY YZ ZX
        lines.append(" FORCE on cell =-STRESS in cart. coord.  units (eV):")
        lines.append("  Direction    XX          YY          ZZ          XY          YZ          ZX")
        lines.append(
            f"  in kB    {sk[0, 0]:11.5f} {sk[1, 1]:11.5f} {sk[2, 2]:11.5f} "
            f"{sk[0, 1]:11.5f} {sk[1, 2]:11.5f} {sk[2, 0]:11.5f}"
        )
        lines.append("")

    lines.append(" POSITION                                       TOTAL-FORCE (eV/Angst)")
    lines.append(" -----------------------------------------------------------------------------------")
    for i in range(pos.natm):
        x, y, z = pos.positions[i]
        fx, fy, fz = res.forces_ev_ang[i]
        lines.append(f"  {x:12.5f} {y:12.5f} {z:12.5f}   {fx:14.6f} {fy:14.6f} {fz:14.6f}")
    lines.append(" -----------------------------------------------------------------------------------")
    lines.append("")

    lines.append("  FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)")
    lines.append("  ---------------------------------------------------")
    lines.append(f"  free  energy   TOTEN  = {res.energy_free_ev:18.8f} eV")
    lines.append("")
    lines.append(f"  energy  without entropy= {res.energy_ev:18.8f}  energy(sigma->0) = {res.energy_ev:18.8f}")
    lines.append("")

    if res.phonon_freqs_cm1 is not None:
        lines.append(" Eigenvectors and eigenvalues of the dynamical matrix")
        lines.append(" ----------------------------------------------------")
        for idx, nu in enumerate(res.phonon_freqs_cm1):
            tag = "f/i=" if nu < 0.0 else "f  ="
            thz = abs(nu) * 0.0299792458
            mev = abs(nu) * 0.1239841984
            lines.append(f" {idx + 1:4d} {tag}  {thz:10.6f} THz  {abs(nu):10.6f} cm-1  {mev:10.6f} meV")
        lines.append("")

    lines.append(
        f" General timing and accounting informations for this job: converged={res.converged} scf_iters={res.scf_iters}"
    )
    return "\n".join(lines) + "\n"


def _add_varray(parent: ET.Element, name: str, arr: np.ndarray) -> None:
    """Append a VASP ``<varray name="...">`` block of ``<v>`` rows to an XML element."""
    va = ET.SubElement(parent, "varray", {"name": name})
    for row in np.asarray(arr, dtype=np.float64):
        v = ET.SubElement(va, "v")
        v.text = "  " + "  ".join(f"{float(x):16.8f}" for x in row)


def _add_structure(
    parent: ET.Element, name: str, lattice: np.ndarray, frac_pos: np.ndarray, sd: np.ndarray | None
) -> None:
    """Append a VASP ``<structure name="...">`` element with crystal basis and fractional positions."""
    st = ET.SubElement(parent, "structure", {"name": name})
    cr = ET.SubElement(st, "crystal")
    _add_varray(cr, "basis", lattice)
    vol = ET.SubElement(cr, "i", {"name": "volume"})
    vol.text = f"{abs(float(np.linalg.det(lattice))):16.8f}"
    _add_varray(st, "positions", frac_pos)
    if sd is not None:
        va = ET.SubElement(st, "varray", {"name": "selective", "type": "logical"})
        for row in sd:
            v = ET.SubElement(va, "v")
            v.text = "  " + "  ".join("T" if bool(x) else "F" for x in row)


def format_vasprun_xml(res: VaspResult) -> str:
    r"""Format a complete, well-formed ``vasprun.xml`` document string in memory.

    Includes ``<generator>``, ``<incar>``, ``<kpoints>``, ``<atominfo>``, initial/final
    ``<structure>`` elements, and per-step ``<calculation>`` blocks with energies, forces,
    stress, and Kohn-Sham eigenvalues.
    """
    root = ET.Element("modeling")

    gen = ET.SubElement(root, "generator")
    ET.SubElement(gen, "i", {"name": "program", "type": "string"}).text = "gdft.vasp"
    ET.SubElement(gen, "i", {"name": "version", "type": "string"}).text = "0.1.0"

    incar_el = ET.SubElement(root, "incar")
    for k, v in sorted(res.job.incar.items()):
        if isinstance(v, bool):
            ET.SubElement(incar_el, "i", {"type": "logical", "name": k}).text = "T" if v else "F"
        elif isinstance(v, int):
            ET.SubElement(incar_el, "i", {"type": "int", "name": k}).text = str(v)
        elif isinstance(v, float):
            ET.SubElement(incar_el, "i", {"name": k}).text = f"{v:.10g}"
        elif isinstance(v, list):
            ET.SubElement(incar_el, "v", {"name": k}).text = " ".join(str(x) for x in v)
        else:
            ET.SubElement(incar_el, "i", {"type": "string", "name": k}).text = str(v)

    kp_el = ET.SubElement(root, "kpoints")
    _add_varray(kp_el, "kpointlist", res.kpts_frac)
    w_el = ET.SubElement(kp_el, "varray", {"name": "weights"})
    for w in res.kpts_wgt:
        ET.SubElement(w_el, "v").text = f"{float(w):16.8f}"

    pos0 = res.job.poscar
    ainfo = ET.SubElement(root, "atominfo")
    ET.SubElement(ainfo, "atoms").text = str(pos0.natm)
    ET.SubElement(ainfo, "types").text = str(len(pos0.symbols))
    arr_atoms = ET.SubElement(ainfo, "array", {"name": "atoms"})
    set_atoms = ET.SubElement(arr_atoms, "set")
    sym_to_idx = {s: idx + 1 for idx, s in enumerate(pos0.symbols)}
    for sym in pos0.atom_symbols:
        rc = ET.SubElement(set_atoms, "rc")
        ET.SubElement(rc, "c").text = sym
        ET.SubElement(rc, "c").text = str(sym_to_idx.get(sym, 1))

    _add_structure(root, "initialpos", pos0.lattice, pos0.frac_positions, pos0.selective_dynamics)

    for st in res.steps:
        calc = ET.SubElement(root, "calculation")
        frac = st.positions @ np.linalg.inv(st.lattice)
        _add_structure(calc, "step", st.lattice, frac, pos0.selective_dynamics)
        en = ET.SubElement(calc, "energy")
        ET.SubElement(en, "i", {"name": "e_fr_energy"}).text = f"{st.energy_free:16.8f}"
        ET.SubElement(en, "i", {"name": "e_wo_entrp"}).text = f"{st.energy_tot:16.8f}"
        ET.SubElement(en, "i", {"name": "e_0_energy"}).text = f"{st.energy_tot:16.8f}"
        if st.energy_kin_ion > 0.0:
            ET.SubElement(en, "i", {"name": "kinetic"}).text = f"{st.energy_kin_ion:16.8f}"
        _add_varray(calc, "forces", st.forces)
        if st.stress_kbar is not None:
            _add_varray(calc, "stress", st.stress_kbar)

    # Attach final eigenvalues to last calculation block
    if res.steps:
        last_calc = root.findall("calculation")[-1]
        eig_el = ET.SubElement(last_calc, "eigenvalues")
        arr_e = ET.SubElement(eig_el, "array")
        set_top = ET.SubElement(arr_e, "set")
        set_spin = ET.SubElement(set_top, "set", {"comment": "spin 1"})
        nk, nb = res.eigvals_ev.shape
        for ik in range(nk):
            set_k = ET.SubElement(set_spin, "set", {"comment": f"kpoint {ik + 1}"})
            for ib in range(nb):
                ET.SubElement(set_k, "r").text = f"{res.eigvals_ev[ik, ib]:12.4f} {res.occ[ik, ib]:10.4f}"

    posf = res.final_poscar
    _add_structure(root, "finalpos", posf.lattice, posf.frac_positions, posf.selective_dynamics)

    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="ISO-8859-1"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


__all__ = [
    "format_contcar",
    "format_eigenval",
    "format_oszicar",
    "format_outcar",
    "format_vasprun_xml",
]
