"""In-memory Gaussian 16 front-end workflow via gdft.g16 (parse, configure, run, logparse)."""

from __future__ import annotations

import numpy as np
from gdft import g16


def main() -> None:
    """Parse a .gjf input, reconfigure G16Job, execute in memory, and parse the .log output."""
    gjf_input = """#p b3lyp/def2-svp sp

Water single-point calculation

0 1
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200

"""

    # 1. Parse .gjf input text strictly in memory
    job = g16.parse(gjf_input)
    print("=== Parsed G16Job ===")
    print(f"Method / Basis : {job.method} / {job.basis}")
    print(f"Atoms / Chg/M  : {job.natm} atoms, charge={job.charge}, mult={job.mult}")

    # 2. Programmatically reconfigure the job and regenerate .gjf text
    job_pbe0 = job.copy(method="pbe0", polar=True, title="Water PBE0 polarizability")
    regenerated_gjf = job_pbe0.to_gjf()
    print("\n=== Reconfigured .gjf Route ===")
    print(regenerated_gjf.splitlines()[0])

    # 3. Execute strictly in memory via gdft.g16.run
    res = g16.run(job_pbe0)
    assert "Normal termination" in res.log

    # 4. Parse the generated Gaussian-formatted .log output in memory
    parsed = g16.logparse.parse_log(res.log)
    job0 = parsed["jobs"][0]
    assert parsed["status"]["state"] == "complete"
    assert job0["normal_termination"] is True and job0["error_termination"] is False

    scf_entry = job0["energies"][-1]
    scf_e = float(scf_entry["energy"])
    assert np.isfinite(scf_e)

    print("\n=== Parsed In-Memory .log Output ===")
    print(
        f"Status         : {parsed['status']['state']} "
        f"(normal_terminations={parsed['status']['normal_terminations']})"
    )
    print(f"SCF energy     : {scf_e:.8f} Ha ({scf_entry['label']})")
    if job0["populations"] and "dipole" in job0["populations"][-1]:
        dip_tot = float(job0["populations"][-1]["dipole"][-1])
        print(f"Dipole total   : {dip_tot:.4f} Debye")


if __name__ == "__main__":
    main()
