# Dielectric-Dependent Hybrids, Localization, and Fragment Methods

Beyond standard DFT and wavefunction methods, `gdft` implements compiled C11 kernels for **Shimazaki dielectric-dependent hybrid (DDH / DD-DFT) functionals**, **static RPA dielectric decomposition**, **Foster-Boys localization**, **DIPRO fragment electronic coupling**, and **Generalized Molecular Orbital (GMO) fragment kernels** — all exposed cleanly in Python (`gdft.diel`, `gdft.lo`) and through `g16` route extensions.

## Shimazaki Dielectric-Dependent Hybrids (DDH / DD-DFT)

Standard global hybrids use a fixed Hartree-Fock exchange fraction (for example, 20% in `B3LYP`). Dielectric-dependent hybrids determine the screened-exchange mixing parameters self-consistently from the molecule's own static dielectric constant $\varepsilon_\infty$ and average electron density $\bar{\rho}$ (Shimazaki & Asai, *Chem. Phys. Lett.* **466**, 91 (2008); *J. Chem. Phys.* **130**, 164702 (2009); Shimazaki & Nakajima, *J. Chem. Phys.* **141**, 114109 (2014); *Phys. Chem. Chem. Phys.* **17**, 12538 (2015)).

In Python, inspect the analytical Shimazaki screening parameters via `gdft.diel.ddh_params` or run a self-consistent `DD-SVWN` / `DD-BLYP` calculation via `gdft.diel.dd_dft`:

```python
import gdft
from gdft import diel

# Analytical Shimazaki screening parameters for a given dielectric constant
params = diel.ddh_params(eps_inf=4.0, kind="dd-svwn", rho_bar=0.03)
print(params.hyb_x, params.w_slater, params.w_vwn)

# Self-consistent DD-SVWN calculation in memory
mol = gdft.M(
    atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
    basis="def2-svp",
)
res = diel.dd_dft(mol, method="DD-SVWN")
print("DD-SVWN energy (Ha):", res.e_tot)
```

Or via `g16` (`DD-SVWN`, `DD-BLYP`, `DS-SVWN`, `DS-EX-VWN`, `DS-EX-LYP`, `DDFT-VWN`):

```gjf
#P DD-SVWN/def2-SVP SP

Water self-consistent Shimazaki DD-SVWN

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
```

You can also set custom screened-exchange weights and range-separation $\omega$ directly in `G16Job(iops=[...])` or a `.gjf` route via Gaussian `IOp` overlays (`3/76`, `3/78`, `3/107`, `3/119`):

```gjf
#P SVWN/6-31G(d) IOp(3/76=0500005000,3/78=1000010000,3/107=0330000000) SP

Custom screened-exchange SVWN via IOp

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
```

## Static RPA Dielectric Function and Atomic Decomposition

Compute the molecular RPA dielectric constant $\varepsilon(\mathbf{q} \to 0)$, isodensity molecular volume, and per-atom dielectric contributions (Shimazaki & Nakajima, *J. Chem. Phys.* **141**, 114109 (2014)):

```python
import gdft
from gdft import diel

mol = gdft.M(
    atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
    basis="def2-svp",
)
res = diel.dielectric(mol, method="B3LYP")
print("Static RPA dielectric:", res.eps_rpa, "Volume (bohr^3):", res.volume_bohr3)
```

Or via `g16` with `Pop=Dielectric`:

```gjf
#P B3LYP/def2-SVP Pop=Dielectric

Water static RPA dielectric function and atomic decomposition

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
```

## Foster-Boys Orbital Localization

Transform canonical occupied molecular orbitals into spatially localized orbitals minimizing the orbital spread functional $\sum_i \langle \phi_i | (\mathbf{r} - \langle \mathbf{r} \rangle_i)^2 | \phi_i \rangle$ (Foster & Boys, *Rev. Mod. Phys.* **32**, 300 (1960)):

```python
import gdft
from gdft import lo

mol = gdft.M(
    atom="O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692",
    basis="6-31g*",
)
mf = mol.RHF().run()
c_occ = mf.mo_coeff[:, mf.mo_occ > 0]
c_boys = lo.Boys(mol, c_occ).kernel()
```

Or via `g16` with `Pop=Boys`:

```gjf
#P HF/6-31G(d) Pop=Boys

Water Foster-Boys localized orbitals and bond assignment

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
```

## Fragment Electronic Coupling (DIPRO) and GMO Kernels

Evaluate charge-transfer electronic couplings $J_{\text{eff}}$ via the Dimer Projection (DIPRO) method (Valeev et al., *J. Am. Chem. Soc.* **128**, 9882 (2006); Shimazaki & Nakajima, *J. Chem. Phys.* **141**, 114109 (2014)) and Generalized Molecular Orbital (GMO) fragment overlaps, Löwdin orthonormalization, and intra/inter-fragment nuclear repulsions directly from Python:

```python
import numpy as np
import gdft
from gdft import diel

# DIPRO fragment electronic coupling from monomer MOs and dimer Fock/overlap
cpl = diel.dipro_coupling(ca, cb, f_ab, s_ab)
print("Effective transfer integrals J_eff (Ha):", cpl.j_eff)

# GMO fragment overlap and symmetric Lowdin orthonormalization
mol = gdft.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-svp")
mf = mol.RHF().run()
ovlp = mol.intor("int1e_ovlp")
c_orth = diel.gmo_orthonorm(mf.mo_coeff[:, mf.mo_occ > 0], ovlp, lowdin=True)
```

## References

- T. Shimazaki and Y. Asai, *"Band structure calculations based on screened Fock exchange method"*, Chem. Phys. Lett. **466**, 91–94 (2008).
- T. Shimazaki and Y. Asai, *"First principles band structure calculations based on self-consistent screened Hartree-Fock exchange potential"*, J. Chem. Phys. **130**, 164702 (2009).
- T. Shimazaki and T. Nakajima, *"Dielectric-dependent screened Hartree-Fock exchange potential and Slater-exchange with Coulomb-hole interaction for energy band gap calculations"*, J. Chem. Phys. **141**, 114109 (2014).
- T. Shimazaki and T. Nakajima, *"Application of the dielectric-dependent screened exchange potential approach to organic photocell materials"*, Phys. Chem. Chem. Phys. **17**, 12538–12546 (2015).
- E. F. Valeev, V. Coropceanu, D. A. da Silva Filho, S. Salman, and J.-L. Brédas, *"Effect of electronic polarization on charge-transport parameters in molecular organic semiconductors"*, J. Am. Chem. Soc. **128**, 9882–9886 (2006).
- J. M. Foster and S. F. Boys, *"Canonical configurational interaction procedure"*, Rev. Mod. Phys. **32**, 300–302 (1960).
