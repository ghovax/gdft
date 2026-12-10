"""TD-DFT and TDA singlet/triplet excitations, CPCM solvation, and excited-state gradients."""

from __future__ import annotations

import gdft
import numpy as np
from gdft import dft, grad, solvent, tdscf, units


def main() -> None:
    """Compute formaldehyde excited states with TDA, TD-DFT, CPCM, and excited gradients."""
    mol = gdft.M(
        atom="""
            C  0.000000  0.000000 -0.528800
            O  0.000000  0.000000  0.674200
            H  0.000000  0.935600 -1.113200
            H  0.000000 -0.935600 -1.113200
        """,
        basis="def2-svp",
        unit="Angstrom",
    )

    mf = dft.RKS(mol, xc="pbe0").run()
    assert mf.converged and np.isfinite(mf.e_tot)

    # 1. Tamm-Dancoff Approximation (TDA) singlet excitations
    tda_s = mf.TDA(nstates=3).run()
    osc_tda = tda_s.oscillator_strength()
    assert tda_s.converged and np.all(np.isfinite(tda_s.e))

    print("=== Formaldehyde Gas-Phase TDA Singlets (pbe0/def2-svp) ===")
    for i, (e_ha, f_osc) in enumerate(zip(tda_s.e, osc_tda, strict=True), start=1):
        print(
            f"  S{i}: {units.from_au(float(e_ha), 'eV'):6.3f} eV   f = {float(f_osc):.4f}"
        )

    # 2. Full RPA TD-DFT singlet and triplet excitations
    td_s = tdscf.TDDFT(mf, nstates=3).run()
    osc_s = td_s.oscillator_strength()
    td_t = tdscf.TDDFT(mf, nstates=3, singlet=False, triplet=True).run()
    assert td_s.converged and td_t.converged

    print("\n=== Formaldehyde Gas-Phase TD-DFT Singlets & Triplets ===")
    for i, (es, fs, et) in enumerate(zip(td_s.e, osc_s, td_t.e, strict=True), start=1):
        print(
            f"  State {i}: Singlet = {units.from_au(float(es), 'eV'):6.3f} eV (f={float(fs):.4f})   "
            f"Triplet = {units.from_au(float(et), 'eV'):6.3f} eV"
        )

    # 3. Aqueous CPCM solvated TD-DFT
    mf_solv = solvent.CPCM(dft.RKS(mol, xc="pbe0"), solvent="water").run()
    td_solv = mf_solv.TDDFT(nstates=2).run()
    assert mf_solv.converged and td_solv.converged

    shift_ev = units.from_au(float(td_solv.e[0] - td_s.e[0]), "eV")
    print("\n=== CPCM(water) Solvated TD-DFT ===")
    print(
        f"  S1 (water)   : {units.from_au(float(td_solv.e[0]), 'eV'):6.3f} eV "
        f"(solvatochromic shift: {shift_ev:+.3f} eV)"
    )

    # 4. Analytic excited-state nuclear gradient (S1, TDA)
    g_s1 = grad.Gradients(mf, root=1, root_tda=True).kernel()
    assert np.all(np.isfinite(g_s1))
    print("\n=== Excited-State Analytic Gradient (S1 TDA) ===")
    print(f"  Gradient shape : {g_s1.shape} (Ha/bohr)")
    print(f"  RMS gradient   : {float(np.sqrt(np.mean(g_s1**2))):.6f} Ha/bohr")


if __name__ == "__main__":
    main()
