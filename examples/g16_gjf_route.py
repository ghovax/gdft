"""Gaussian 16 .gjf route execution, G16Job configuration, .log parsing, and .fchk."""

from __future__ import annotations

import numpy as np
from gdft import dft, g16, interop

_GJF_INPUT = """#p b3lyp/def2-svp sp

Formamide single point

0 1
C   0.000000   0.421000   0.000000
O   0.000000   1.638000   0.000000
N   1.148000  -0.312000   0.000000
H  -0.955000  -0.132000   0.000000
H   2.025000   0.184000   0.000000
H   1.142000  -1.320000   0.000000

"""


def main() -> None:
    """Parse a .gjf string, reconfigure G16Job, run in memory, and parse .log and .fchk."""
    job = g16.parse(_GJF_INPUT)
    job_pbe0 = job.configure(method="pbe0", basis="def2-svp", solvent="water")
    res = g16.run(job_pbe0)
    assert "Normal termination" in res.log

    parsed_log = g16.logparse.parse_log(res.log)
    job0 = parsed_log["jobs"][0]
    assert parsed_log["status"]["state"] == "complete"
    scf_e = float(job0["energies"][-1]["energy"])
    assert np.isfinite(scf_e)

    mol = g16.to_mol(job_pbe0)
    mf = dft.RKS(mol, xc="pbe0").run()
    fchk_text = interop.to_fchk(mf, title="formamide pbe0")
    parsed_fchk = g16.logparse.parse_fchk(fchk_text)
    assert parsed_fchk["Number of atoms"] == mol.natm

    print("Gaussian 16 .gjf route execution (strictly in memory)")
    print(f"  parsed route   : {job.method}/{job.basis} ({job.natm} atoms)")
    print(
        f"  reconfigured   : {job_pbe0.method}/{job_pbe0.basis} (solvent={job_pbe0.solvent})"
    )
    print(f"  log status     : {parsed_log['status']['state']}")
    print(f"  SCF energy     : {scf_e:.8f} Ha")
    print(
        f"  FCHK parsed    : {parsed_fchk['Number of atoms']} atoms, {len(fchk_text)} chars"
    )


if __name__ == "__main__":
    main()
