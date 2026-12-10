r"""Pure-Python in-memory VASP output formatters (``OUTCAR``, ``OSZICAR``, ``CONTCAR``, ``vasprun.xml``, ``EIGENVAL``).

All formatters accept a :class:`gdft.vasp.runner.VaspResult` and return strings strictly in memory
without writing temporary files to disk.
"""

from __future__ import annotations

from xml.etree import ElementTree as ET

import numpy as np

from .parser import write_poscar
from .runner import VaspIonicStep, VaspResult

_EV_PER_HA = 27.211386245988
_RY_PER_HA = 2.0

_OUTCAR_HEADER_BANNER = """ vasp.6.4.2 20Jul23 (build Jan 01 2024 00:00:00) complex
 executed on             LinuxIFC date 2024.01.01  00:00:00
 running    1 mpi-ranks, with    1 threads/rank
--------------------------------------------------------------------------------------------------------
"""

_OUTCAR_TIMING_FOOTER = """ General timing and accounting informations for this job:
========================================================
                  Total CPU time used (sec):        0.000
                          User time (sec):        0.000
                        System time (sec):        0.000
                       Elapsed time (sec):        0.000
"""

_OSZICAR_ELEC_HEADER = "       N       E                     dE             d eps       ncg     rms          rms(c)"


def _spin_channels(res: VaspResult) -> tuple[int, list[tuple[np.ndarray, np.ndarray]]]:
    """Return ``(ispin, [(eigvals_ev, occ), ...])`` with per-spin arrays of shape ``(nk, nb)``."""
    ispin = int(res.extra_tags.get("ispin", res.job.incar.get("ISPIN", 1)))
    ispin = 2 if ispin == 2 else 1
    eig = np.asarray(res.eigvals_ev, dtype=np.float64)
    occ = np.asarray(res.occ, dtype=np.float64)
    if eig.ndim == 3 and eig.shape[0] >= 2:
        if ispin == 2:
            return 2, [(eig[0], occ[0]), (eig[1], occ[1])]
        return 1, [(eig[0], occ[0])]
    if ispin == 2:
        occ_ch = 0.5 * occ if (occ.size and float(np.max(occ)) > 1.0 + 1.0e-6) else occ
        return 2, [(eig, occ_ch), (eig, occ_ch)]
    return 1, [(eig, occ)]


def _resolved_steps(res: VaspResult) -> list[VaspIonicStep]:
    """Return ionic steps from ``res``, synthesizing a single static step if ``res.steps`` is empty."""
    if res.steps:
        return list(res.steps)
    return [
        VaspIonicStep(
            step=1,
            positions=np.asarray(res.final_poscar.positions, dtype=np.float64),
            lattice=np.asarray(res.final_poscar.lattice, dtype=np.float64),
            energy_free=float(res.energy_free_ev),
            energy_tot=float(res.energy_ev),
            energy_entropy=float(res.e_ent * _EV_PER_HA),
            energy_kin_ion=0.0,
            temperature=0.0,
            forces=np.asarray(res.forces_ev_ang, dtype=np.float64),
            stress_kbar=None if res.stress_kbar is None else np.asarray(res.stress_kbar, dtype=np.float64),
            scf_iters=max(int(res.scf_iters), 1),
            converged=bool(res.converged),
        )
    ]


def _potcar_entries(res: VaspResult) -> list[tuple[str, str, float, float, float]]:
    """Return ``(titel, vrhfin, pomass, zval, enmax)`` tuples for each species in POSCAR order."""
    encut_ev = float(res.ecut_au * _EV_PER_HA)
    if res.potcar_species:
        return [
            (
                sp.titel or sp.header or f"PAW_PBE {sp.element} 01Jan2000",
                sp.vrhfin or f"{sp.element}:",
                float(sp.pomass),
                float(sp.zval),
                float(sp.enmax),
            )
            for sp in res.potcar_species
        ]
    pos = res.final_poscar
    n_tot = max(pos.natm, 1)
    zval_est = float(res.nelec) / float(n_tot)
    return [(f"PAW_PBE {sym} 01Jan2000", f"{sym}:", 1.0, zval_est, encut_ev) for sym in pos.symbols]


def _format_incar_val(val: object) -> str:
    """Format an INCAR value using standard VASP conventions."""
    if isinstance(val, bool):
        return "T" if val else "F"
    if isinstance(val, list):
        return " ".join(str(x) for x in val)
    return str(val)


def format_contcar(res: VaspResult) -> str:
    """Format the final structure of ``res`` as a VASP5 ``CONTCAR`` string."""
    return write_poscar(res.final_poscar, direct=True, vasp5=True)


def format_oszicar(res: VaspResult) -> str:
    r"""Format electronic and ionic step energies as an authentic VASP ``OSZICAR`` string.

    For ``IBRION=0`` AIMD runs, emits ``T``, ``E``, ``F``, ``E0``, ``EK``, ``SP``, and ``SK``
    columns; for static SCF and ionic relaxations, emits ``F``, ``E0``, and ``d E``.
    """
    ibrion = int(res.job.incar.get("IBRION", -1))
    ediff = float(res.job.incar.get("EDIFF", 1.0e-4))
    lines: list[str] = []
    prev_f = 0.0
    for st in _resolved_steps(res):
        n_el = max(int(st.scf_iters), 1)
        lines.append(_OSZICAR_ELEC_HEADER)
        if n_el > 1:
            lines.append(
                f"DAV:   1    {st.energy_free:18.12E}   {st.energy_free:12.5E}   {-abs(ediff) * 10.0:12.5E}    16   {abs(ediff) * 10.0:9.3E}"
            )
        lines.append(
            f"DAV:{n_el:4d}    {st.energy_free:18.12E}   {0.0:12.5E}   {0.0:12.5E}    16   {abs(ediff) * 0.1:9.3E}"
        )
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
    ispin, channels = _spin_channels(res)
    nk, nb = channels[0][0].shape
    a_norms_m = np.linalg.norm(pos.lattice, axis=1) * 1.0e-10
    potim_s = float(res.job.incar.get("POTIM", 0.5)) * 1.0e-15
    sys_name = str(res.job.incar.get("SYSTEM", pos.comment or "unknown system"))
    lines: list[str] = [
        f"{pos.natm:5d}{pos.natm:5d}{1:5d}{ispin:5d}",
        f"  {pos.volume:16.8E}  {a_norms_m[0]:16.8E}  {a_norms_m[1]:16.8E}  {a_norms_m[2]:16.8E}  {potim_s:16.8E}",
        "  1.000000000000000E-004",
        "  CAR",
        f" {sys_name}",
        f"{round(res.nelec):6d}{nk:6d}{nb:6d}",
    ]
    for ik in range(nk):
        kx, ky, kz = res.kpts_frac[ik]
        w = res.kpts_wgt[ik]
        lines.append("")
        lines.append(f"  {kx:14.7E}  {ky:14.7E}  {kz:14.7E}  {w:14.7E}")
        if ispin == 2:
            e_up, o_up = channels[0]
            e_dn, o_dn = channels[1]
            for ib in range(nb):
                lines.append(
                    f"{ib + 1:5d}  {e_up[ik, ib]:14.6f}  {e_dn[ik, ib]:14.6f}  {o_up[ik, ib]:10.6f}  {o_dn[ik, ib]:10.6f}"
                )
        else:
            e_up, o_up = channels[0]
            for ib in range(nb):
                lines.append(f"{ib + 1:5d}  {e_up[ik, ib]:14.6f}  {o_up[ik, ib]:10.6f}")
    return "\n".join(lines) + "\n"


def format_outcar(res: VaspResult) -> str:
    r"""Format an authentic VASP 6.4.2 ``OUTCAR`` report string in memory.

    Includes standard VASP header, ``INCAR``, two-pass ``POTCAR`` blocks, ``ions per type``,
    dimensioning and k-point tables, per-ionic-step lattice/eigenvalues/stress/positions/forces/
    free-energy blocks parseable by ``ase.io.read(..., format="vasp-out")``, finite-difference
    phonon frequencies (:math:`\mathrm{cm}^{-1}`) when present, and VASP timing summary.
    """
    pos = res.final_poscar
    ispin, channels = _spin_channels(res)
    nk, nb = channels[0][0].shape
    encut_ev = float(res.ecut_au * _EV_PER_HA)
    encut_ry = float(res.ecut_au * _RY_PER_HA)
    sigma_ev = float(res.sigma_au * _EV_PER_HA)
    ismear = int(res.job.incar.get("ISMEAR", 0))
    ediff = float(res.job.incar.get("EDIFF", 1.0e-4))
    sys_name = str(res.job.incar.get("SYSTEM", pos.comment or "unknown system"))
    pot_entries = _potcar_entries(res)

    lines: list[str] = _OUTCAR_HEADER_BANNER.splitlines()
    lines.append("")
    lines.append(" INCAR:")
    lines.append(f"   SYSTEM = {sys_name}")
    for k, v in sorted(res.job.incar.items()):
        if k.upper() != "SYSTEM":
            lines.append(f"   {k} = {_format_incar_val(v)}")
    lines.append("")

    # Pass 1: POTCAR summary listing (matches native VASP two-pass POTCAR structure)
    for titel, _vrhfin, _pomass, _zval, _enmax in pot_entries:
        lines.append(f" POTCAR:    {titel}")
    lines.append("")

    # Pass 2: POTCAR per-species parameter blocks
    for titel, vrhfin, pomass, zval, enmax in pot_entries:
        lines.append(f" POTCAR:    {titel}")
        lines.append(f"   VRHFIN ={vrhfin}")
        lines.append(f"   POMASS =  {pomass:7.3f}; ZVAL   =  {zval:7.3f}    mass and valenz")
        lines.append(f"   ENMAX  =  {enmax:7.3f}; ENMIN  =  {0.75 * enmax:7.3f} eV")
    lines.append("")

    counts_str = "  ".join(f"{int(c):4d}" for c in pos.counts)
    lines.append(f" POSCAR: {pos.comment or sys_name}")
    lines.append(f"   ions per type =              {counts_str}")
    lines.append("")

    ngx, ngy, ngz = res.nfft
    nplwv = max(int(ngx * ngy * ngz), 1)
    lines.append(" Dimension of arrays:")
    lines.append(
        f"   k-points           NKPTS = {nk:6d}   k-points in BZ     NKDIM = {res.nk_full:6d}"
        f"   number of bands    NBANDS= {nb:6d}"
    )
    lines.append(f"   number of dos      NEDOS =    301   number of ions     NIONS = {pos.natm:6d}")
    lines.append("   non local maximal  LDIM  =      6   non local SUM 2l+1 LMDIM =     18")
    lines.append(f"   total plane-waves  NPLWV = {nplwv:6d}")
    lines.append("   max r-space proj   IRMAX =      1   max aug-charges    IRDMAX=      1")
    lines.append(f"   dimension x,y,z    NGX =  {ngx:4d} NGY =  {ngy:4d} NGZ =  {ngz:4d}")
    lines.append("")

    lines.append(" k-points in reciprocal lattice and weights:")
    for ik in range(nk):
        kx, ky, kz = res.kpts_frac[ik]
        lines.append(f"  {kx:10.6f} {ky:10.6f} {kz:10.6f}  {res.kpts_wgt[ik]:10.6f}")
    lines.append("")

    lines.append(" Electronic Relaxation 1")
    lines.append(f"   ENCUT  = {encut_ev:8.2f} eV  {encut_ry:7.2f} Ry")
    lines.append(f"   ISPIN  = {ispin:6d}    spin polarized calculation?")
    lines.append(f"   NELECT = {res.nelec:10.4f}    total number of electrons")
    lines.append(f"   ISMEAR = {ismear:6d};   SIGMA  = {sigma_ev:6.2f}  broadening in eV -4-tet -1-fermi 0-gaus")
    lines.append(f"   EDIFF  = {ediff:10.2E}   stopping-criterion for ELM")
    lines.append(f"   NSYM   = {res.nsym:6d}")
    lines.append("")

    steps = _resolved_steps(res)
    for st_idx, st in enumerate(steps):
        lat = np.asarray(st.lattice, dtype=np.float64)
        recip = np.linalg.inv(lat).T  # without 2*pi, matching VASP OUTCAR convention
        vol = abs(float(np.linalg.det(lat)))
        n_el = max(int(st.scf_iters), 1)
        lines.append(
            f"--------------------------------------- Iteration {st.step:6d}({n_el:4d}) ---------------------------------------"
        )
        lines.append("")
        lines.append(f" volume of cell : {vol:12.4f}")
        lines.append("      direct lattice vectors                 reciprocal lattice vectors")
        for i in range(3):
            lines.append(
                f"  {lat[i, 0]:12.9f} {lat[i, 1]:12.9f} {lat[i, 2]:12.9f}    "
                f"{recip[i, 0]:12.9f} {recip[i, 1]:12.9f} {recip[i, 2]:12.9f}"
            )
        lines.append("")

        if st_idx == len(steps) - 1:
            lines.append(f" E-fermi : {res.e_fermi_ev:10.4f}     XC(G=0):   0.0000     alpha+bet :   0.0000")
            lines.append("")
            for sp_idx, (e_ch, o_ch) in enumerate(channels, start=1):
                lines.append(f" spin component {sp_idx}")
                lines.append("")
                for ik in range(nk):
                    kx, ky, kz = res.kpts_frac[ik]
                    lines.append(f" k-point {ik + 1:4d} :  {kx:8.4f} {ky:8.4f} {kz:8.4f}")
                    lines.append("  band No.  band energies     occupation")
                    for ib in range(nb):
                        lines.append(f"  {ib + 1:6d}  {e_ch[ik, ib]:14.4f}  {o_ch[ik, ib]:12.5f}")
                    lines.append("")

        if st.stress_kbar is not None:
            sk = np.asarray(st.stress_kbar, dtype=np.float64)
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
            x, y, z = st.positions[i]
            fx, fy, fz = st.forces[i]
            lines.append(f"  {x:12.5f} {y:12.5f} {z:12.5f}   {fx:14.6f} {fy:14.6f} {fz:14.6f}")
        lines.append(" -----------------------------------------------------------------------------------")
        lines.append("")

        lines.append("  FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)")
        lines.append("  ---------------------------------------------------")
        lines.append(f"  free  energy   TOTEN  = {st.energy_free:18.8f} eV")
        lines.append("")
        lines.append(f"  energy  without entropy= {st.energy_tot:18.8f}  energy(sigma->0) = {st.energy_tot:18.8f}")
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

    lines.extend(_OUTCAR_TIMING_FOOTER.splitlines())
    return "\n".join(lines) + "\n"


def _add_varray(parent: ET.Element, name: str, arr: np.ndarray) -> None:
    """Append a VASP ``<varray name="...">`` block of ``<v>`` rows to an XML element."""
    va = ET.SubElement(parent, "varray", {"name": name})
    for row in np.asarray(arr, dtype=np.float64):
        v = ET.SubElement(va, "v")
        v.text = "  " + "  ".join(f"{float(x):16.8f}" for x in row)


def _add_structure(
    parent: ET.Element, name: str | None, lattice: np.ndarray, frac_pos: np.ndarray, sd: np.ndarray | None
) -> None:
    """Append a VASP ``<structure>`` element with crystal basis, rec_basis, and fractional positions."""
    attrib = {"name": name} if name is not None else {}
    st = ET.SubElement(parent, "structure", attrib)
    cr = ET.SubElement(st, "crystal")
    lat = np.asarray(lattice, dtype=np.float64)
    recip = np.linalg.inv(lat).T
    _add_varray(cr, "basis", lat)
    vol = ET.SubElement(cr, "i", {"name": "volume"})
    vol.text = f"{abs(float(np.linalg.det(lat))):16.8f}"
    _add_varray(cr, "rec_basis", recip)
    _add_varray(st, "positions", frac_pos)
    if sd is not None:
        va = ET.SubElement(st, "varray", {"name": "selective", "type": "logical"})
        for row in sd:
            v = ET.SubElement(va, "v")
            v.text = "  " + "  ".join("T" if bool(x) else "F" for x in row)


def _add_energy_el(parent: ET.Element, energy_free: float, energy_tot: float, kinetic: float = 0.0) -> None:
    """Append a VASP ``<energy>`` element with free, without-entropy, and 0K energies."""
    en = ET.SubElement(parent, "energy")
    ET.SubElement(en, "i", {"name": "e_fr_energy"}).text = f"{energy_free:16.8f}"
    ET.SubElement(en, "i", {"name": "e_wo_entrp"}).text = f"{energy_tot:16.8f}"
    ET.SubElement(en, "i", {"name": "e_0_energy"}).text = f"{energy_tot:16.8f}"
    if kinetic > 0.0:
        ET.SubElement(en, "i", {"name": "kinetic"}).text = f"{kinetic:16.8f}"


def format_vasprun_xml(res: VaspResult) -> str:
    r"""Format a complete, well-formed VASP 6.4.2 ``vasprun.xml`` document string in memory.

    Includes ``<generator>``, ``<incar>``, ``<kpoints>``, ``<parameters>``, ``<atominfo>``,
    initial/final ``<structure>`` elements, and per-step ``<calculation>`` blocks with
    ``<scstep>``, energies, forces, stress, Fermi level, and Kohn-Sham eigenvalues.
    """
    ispin, channels = _spin_channels(res)
    root = ET.Element("modeling")

    gen = ET.SubElement(root, "generator")
    ET.SubElement(gen, "i", {"name": "program", "type": "string"}).text = "vasp"
    ET.SubElement(gen, "i", {"name": "version", "type": "string"}).text = "6.4.2"
    ET.SubElement(
        gen, "i", {"name": "subversion", "type": "string"}
    ).text = "20Jul23 (build Jan 01 2024 00:00:00) complex"
    ET.SubElement(gen, "i", {"name": "platform", "type": "string"}).text = "LinuxIFC"
    ET.SubElement(gen, "i", {"name": "date", "type": "string"}).text = "2024 01 01"
    ET.SubElement(gen, "i", {"name": "time", "type": "string"}).text = "00:00:00"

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

    params_el = ET.SubElement(root, "parameters")
    sep_el = ET.SubElement(params_el, "separator", {"name": "electronic"})
    ET.SubElement(sep_el, "i", {"name": "ENMAX"}).text = f"{res.ecut_au * _EV_PER_HA:16.8f}"
    ET.SubElement(sep_el, "i", {"type": "int", "name": "ISPIN"}).text = str(ispin)
    ET.SubElement(sep_el, "i", {"name": "NELECT"}).text = f"{res.nelec:16.8f}"
    ET.SubElement(sep_el, "i", {"type": "int", "name": "ISMEAR"}).text = str(int(res.job.incar.get("ISMEAR", 0)))
    ET.SubElement(sep_el, "i", {"name": "SIGMA"}).text = f"{res.sigma_au * _EV_PER_HA:16.8f}"
    ET.SubElement(sep_el, "i", {"name": "EDIFF"}).text = f"{float(res.job.incar.get('EDIFF', 1.0e-4)):.10g}"
    sep_ion = ET.SubElement(params_el, "separator", {"name": "ionic"})
    ET.SubElement(sep_ion, "i", {"type": "int", "name": "IBRION"}).text = str(int(res.job.incar.get("IBRION", -1)))
    ET.SubElement(sep_ion, "i", {"type": "int", "name": "ISIF"}).text = str(int(res.job.incar.get("ISIF", 2)))
    ET.SubElement(sep_ion, "i", {"type": "int", "name": "NSW"}).text = str(int(res.job.incar.get("NSW", 0)))
    ET.SubElement(sep_ion, "i", {"name": "POTIM"}).text = f"{float(res.job.incar.get('POTIM', 0.5)):16.8f}"
    ET.SubElement(sep_ion, "i", {"name": "PSTRESS"}).text = f"{float(res.job.incar.get('PSTRESS', 0.0)):16.8f}"

    pos0 = res.job.poscar
    ainfo = ET.SubElement(root, "atominfo")
    ET.SubElement(ainfo, "atoms").text = str(pos0.natm)
    ET.SubElement(ainfo, "types").text = str(len(pos0.symbols))
    arr_atoms = ET.SubElement(ainfo, "array", {"name": "atoms"})
    ET.SubElement(arr_atoms, "dimension", {"dim": "1"}).text = "ion"
    ET.SubElement(arr_atoms, "field", {"type": "string"}).text = "element"
    ET.SubElement(arr_atoms, "field", {"type": "int"}).text = "atomtype"
    set_atoms = ET.SubElement(arr_atoms, "set")
    sym_to_idx = {s: idx + 1 for idx, s in enumerate(pos0.symbols)}
    for sym in pos0.atom_symbols:
        rc = ET.SubElement(set_atoms, "rc")
        ET.SubElement(rc, "c").text = sym
        ET.SubElement(rc, "c").text = str(sym_to_idx.get(sym, 1))

    arr_types = ET.SubElement(ainfo, "array", {"name": "atomtypes"})
    ET.SubElement(arr_types, "dimension", {"dim": "1"}).text = "type"
    ET.SubElement(arr_types, "field", {"type": "int"}).text = "atomspertype"
    ET.SubElement(arr_types, "field", {"type": "string"}).text = "element"
    ET.SubElement(arr_types, "field").text = "mass"
    ET.SubElement(arr_types, "field").text = "valence"
    ET.SubElement(arr_types, "field", {"type": "string"}).text = "pseudopotential"
    set_types = ET.SubElement(arr_types, "set")
    pot_entries = _potcar_entries(res)
    for idx, (sym, cnt) in enumerate(zip(pos0.symbols, pos0.counts, strict=True)):
        titel, _vrhfin, pomass, zval, _enmax = (
            pot_entries[idx]
            if idx < len(pot_entries)
            else (
                f"PAW_PBE {sym} 01Jan2000",
                f"{sym}:",
                1.0,
                1.0,
                float(res.ecut_au * _EV_PER_HA),
            )
        )
        rc = ET.SubElement(set_types, "rc")
        ET.SubElement(rc, "c").text = str(int(cnt))
        ET.SubElement(rc, "c").text = sym
        ET.SubElement(rc, "c").text = f"{pomass:12.6f}"
        ET.SubElement(rc, "c").text = f"{zval:12.6f}"
        ET.SubElement(rc, "c").text = titel

    _add_structure(root, "initialpos", pos0.lattice, pos0.frac_positions, pos0.selective_dynamics)

    steps = _resolved_steps(res)
    for st in steps:
        calc = ET.SubElement(root, "calculation")
        scstep = ET.SubElement(calc, "scstep")
        _add_energy_el(scstep, st.energy_free, st.energy_tot)
        frac = st.positions @ np.linalg.inv(st.lattice)
        _add_structure(calc, None, st.lattice, frac, pos0.selective_dynamics)
        _add_varray(calc, "forces", st.forces)
        if st.stress_kbar is not None:
            _add_varray(calc, "stress", st.stress_kbar)
        _add_energy_el(calc, st.energy_free, st.energy_tot, kinetic=st.energy_kin_ion)

    last_calc = root.findall("calculation")[-1]
    dos_el = ET.SubElement(last_calc, "dos")
    ET.SubElement(dos_el, "i", {"name": "efermi"}).text = f"{res.e_fermi_ev:16.8f}"
    eig_el = ET.SubElement(last_calc, "eigenvalues")
    arr_e = ET.SubElement(eig_el, "array")
    ET.SubElement(arr_e, "dimension", {"dim": "1"}).text = "band"
    ET.SubElement(arr_e, "dimension", {"dim": "2"}).text = "kpoint"
    ET.SubElement(arr_e, "dimension", {"dim": "3"}).text = "spin"
    ET.SubElement(arr_e, "field").text = "eigene"
    ET.SubElement(arr_e, "field").text = "occ"
    set_top = ET.SubElement(arr_e, "set")
    nk, nb = channels[0][0].shape
    for sp_idx, (e_ch, o_ch) in enumerate(channels, start=1):
        set_spin = ET.SubElement(set_top, "set", {"comment": f"spin {sp_idx}"})
        occ_scale = 0.5 if (ispin == 1 and o_ch.size and float(np.max(o_ch)) > 1.0 + 1.0e-6) else 1.0
        for ik in range(nk):
            set_k = ET.SubElement(set_spin, "set", {"comment": f"kpoint {ik + 1}"})
            for ib in range(nb):
                ET.SubElement(set_k, "r").text = f"{e_ch[ik, ib]:12.4f} {o_ch[ik, ib] * occ_scale:10.4f}"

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
