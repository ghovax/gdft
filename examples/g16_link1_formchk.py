"""Multi-step Gaussian 16 --Link1-- compound job, Z-matrix parsing, and logparse."""

from __future__ import annotations

import numpy as np
from gdft import g16, scf, tools

_LINK1_GJF = """%NProcShared=1
%Mem=1GB
#p hf/sto-3g opt

H2 geometry optimization via Z-matrix

0 1
H
H 1 r1

r1=0.82

--Link1--
%NProcShared=1
#p hf/sto-3g freq geom=check

H2 harmonic frequency verification

0 1

"""


def main() -> None:
    """Execute a multi-step --Link1-- Z-matrix Opt+Freq job in memory and parse .log/.fchk."""
    res = g16.run(_LINK1_GJF)
    assert "Normal termination" in res.log

    parsed = g16.logparse.parse_log(res.log)
    jobs = parsed["jobs"]
    assert parsed["status"]["state"] == "complete" and len(jobs) >= 1
    energies = [float(e["energy"]) for e in jobs[0]["energies"]]
    assert len(energies) >= 1 and np.all(np.isfinite(energies))

    mol = g16.to_mol(g16.parse(_LINK1_GJF))
    mf = scf.RHF(mol).run()
    fchk_text = tools.fchk_string(mf, title="h2 link1")
    parsed_fchk = g16.logparse.parse_fchk(fchk_text)
    assert parsed_fchk["Number of atoms"] == 2

    print("Gaussian 16 --Link1-- compound workflow (Z-matrix Opt + Freq, in memory)")
    print(f"  log status  : {parsed['status']['state']} ({len(energies)} SCF energies)")
    print(f"  final E     : {energies[-1]:.8f} Ha")
    print(
        f"  FCHK parsed : {parsed_fchk['Number of atoms']} atoms ({len(fchk_text)} chars)"
    )


if __name__ == "__main__":
    main()
