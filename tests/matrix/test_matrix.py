"""Unit tests for the automated Molecule x Calculation matrix engine."""

from __future__ import annotations

import argparse
from pathlib import Path

import gdft

from tests.matrix import (
    CALCULATIONS,
    MOLECULES,
    CalcSpec,
    CellResult,
    MoleculeSpec,
    RunnerConfig,
    arch_slug,
    build_matrix,
    default_jsonl_path,
    default_threads,
    default_workers,
    git_tag,
    host_id,
    hotspots,
    load_pyscf_refs,
    run_cell,
    select_calcs,
    select_molecules,
)
from tests.matrix.__main__ import build_parser


def test_registry_valid() -> None:
    assert len(MOLECULES) >= 15
    assert len(CALCULATIONS) >= 20
    assert len({m.name for m in MOLECULES}) == len(MOLECULES)
    assert len({c.name for c in CALCULATIONS}) == len(CALCULATIONS)

    for spec in MOLECULES:
        mol = gdft.M(
            atom=spec.atoms,
            basis="sto-3g",
            charge=spec.charge,
            spin=spec.spin,
            unit="Angstrom",
        )
        assert mol.natm == spec.natm
        assert mol.natm >= 1


def test_auto_propagate() -> None:
    extra_mol = MoleculeSpec(name="li_h", atoms="Li 0 0 0\nH 0 0 1.6", tier="tiny")
    extra_calc = CalcSpec(
        name="custom_mock", category="mock", fn=lambda m, s: {"energy_ha": -1.0}
    )

    mols = [*MOLECULES, extra_mol]
    calcs = [*CALCULATIONS, extra_calc]
    cells = build_matrix(mols, calcs, order="row")

    li_h_calcs = {c.calc.name for c in cells if c.mol.name == "li_h"}
    assert "sp_pbe" in li_h_calcs
    assert "custom_mock" in li_h_calcs

    mock_mols = {c.mol.name for c in cells if c.calc.name == "custom_mock"}
    assert mock_mols == {m.name for m in mols}


def test_matrix_order_filter() -> None:
    mols = select_molecules(["h2", "h2o", "c6h6"])
    calcs = select_calcs(["sp_hf", "sp_pbe", "epr_b3lyp"])

    row_cells = build_matrix(mols, calcs, order="row")
    assert [(c.mol.name, c.calc.name) for c in row_cells] == [
        ("h2", "sp_hf"),
        ("h2", "sp_pbe"),
        ("h2o", "sp_hf"),
        ("h2o", "sp_pbe"),
        ("c6h6", "sp_hf"),
        ("c6h6", "sp_pbe"),
    ]

    col_cells = build_matrix(mols, calcs, order="col")
    assert [(c.mol.name, c.calc.name) for c in col_cells] == [
        ("h2", "sp_hf"),
        ("h2o", "sp_hf"),
        ("c6h6", "sp_hf"),
        ("h2", "sp_pbe"),
        ("h2o", "sp_pbe"),
        ("c6h6", "sp_pbe"),
    ]

    comp_cells = build_matrix(
        select_molecules(["c6h6", "h2"]),
        select_calcs(["sp_pbe", "sp_hf"]),
        order="complexity",
    )
    assert [c.mol.name for c in comp_cells[:2]] == ["h2", "h2"]

    custom_cells = build_matrix(
        mols, calcs, order="custom", custom_pairs=["c6h6:sp_pbe", "h2:sp_hf"]
    )
    assert [(c.mol.name, c.calc.name) for c in custom_cells] == [
        ("c6h6", "sp_pbe"),
        ("h2", "sp_hf"),
    ]

    excluded = build_matrix(mols, calcs, order="row", exclude=["h2o:*", "*:sp_hf"])
    assert [(c.mol.name, c.calc.name) for c in excluded] == [
        ("h2", "sp_pbe"),
        ("c6h6", "sp_pbe"),
    ]


def test_cli_flags() -> None:
    parser = build_parser()
    public_opts = {
        opt
        for action in parser._actions
        if action.help is not argparse.SUPPRESS
        for opt in action.option_strings
    }
    assert public_opts == {"-h", "--help", "--out", "--workers", "--timeout"}
    default_args = parser.parse_args([])
    assert default_args.out is None
    args = parser.parse_args(["--out", "/tmp/gdft_matrix_test"])
    assert args.out == Path("/tmp/gdft_matrix_test")
    assert arch_slug("Apple M1 Pro", "arm64") == "apple-m1-pro-arm64"
    assert (
        arch_slug("AMD EPYC 7443 24-Core Processor", "x86_64") == "amd-epyc-7443-x86_64"
    )
    jp = default_jsonl_path()
    assert jp.parent.name == "benchmarks"
    assert jp.name == f"{arch_slug()}.jsonl"
    rec = CellResult(
        molecule="h2",
        tier="tiny",
        natm=2,
        basis="sto-3g",
        calc="sp_pbe",
        category="scf",
        status="ok",
        wall_s=0.01,
    ).to_dict()
    assert not (
        set(rec) & {"arch", "architecture", "host", "cpu", "platform", "machine"}
    )


def test_mem_cell_hotspots() -> None:
    """Verify matrix cell execution, trace span capture, and hotspot aggregation strictly in memory."""
    mols = select_molecules(["h2", "h2o"])
    calcs = select_calcs(["sp_pbe"])
    cells = build_matrix(mols, calcs, order="row")
    assert len(cells) == 2

    records: list[dict[str, object]] = []
    for cell in cells:
        res = run_cell(cell.mol.name, cell.calc.name, basis_override="sto-3g")
        assert res.status == "ok"
        assert len(res.spans) > 0
        records.append(
            {
                "molecule": cell.mol.name,
                "calc": cell.calc.name,
                "status": res.status,
                "spans": res.spans,
            }
        )

    assert len(hotspots(records)) > 0


def test_git_tag_format() -> None:
    tag = git_tag()
    assert len(tag) >= 7
    assert tag != "unknown"


def test_pyscf_ref_baked_in() -> None:
    """Verify baked-in PySCF reference lookup and live in-memory energy parity."""
    assert host_id()
    refs = load_pyscf_refs()
    assert "h2__sto-3g__sp_pbe" in refs
    assert "h2__sto-3g__sp_pbe" in load_pyscf_refs(host="epyc-7443")
    cell = build_matrix(
        select_molecules(["h2"]), select_calcs(["sp_pbe"]), order="row"
    )[0]
    res = run_cell(cell.mol.name, cell.calc.name, basis_override="sto-3g")
    assert res.status == "ok"
    ref_e = float(refs["h2__sto-3g__sp_pbe"]["energy_ha"])
    assert res.energy_ha is not None
    assert abs(float(res.energy_ha) - ref_e) < 1e-4


def test_default_threading() -> None:
    w = default_workers()
    t = default_threads(w)
    assert w >= 1 and t >= 1
    cfg = RunnerConfig(out_dir=Path("/tmp/unused"))
    assert cfg.threads_per_worker >= 1


def test_expanded_chemical_coverage() -> None:
    tags_present = {tag for m in MOLECULES for tag in m.tags}
    for req in (
        "closed_shell",
        "open_shell",
        "radical",
        "triplet",
        "cation",
        "anion",
        "hbond",
        "pi_stack",
        "nc",
        "strained",
        "ring",
        "row2",
        "row3",
        "heavy",
        "ecp",
        "tm",
        "tribology",
        "hypervalent",
        "multireference",
        "charge_transfer",
        "zwitterion",
    ):
        assert req in tags_present, f"missing molecule tag: {req}"
    ecp_mols = [m for m in MOLECULES if "ecp" in m.tags]
    assert len(ecp_mols) >= 4
    assert all(m.extra.get("ecp") for m in ecp_mols)
    tiers = {m.tier for m in MOLECULES}
    assert {"tiny", "small", "medium", "large"} <= tiers


def test_expanded_calculations_oracles() -> None:
    names = {c.name for c in CALCULATIONS}
    for req in (
        "sp_hf",
        "sp_rohf",
        "sp_lda",
        "sp_pbe",
        "sp_r2scan",
        "sp_b3lyp",
        "sp_pbe0",
        "sp_cam_b3lyp",
        "sp_wb97xd",
        "sp_b3lyp_d3bj",
        "pcm_b3lyp",
        "cpcm_b3lyp",
        "smd_b3lyp",
        "ddcosmo_b3lyp",
        "x2c_b3lyp",
        "dkh2_pbe",
        "grad_hf",
        "grad_pbe",
        "grad_b3lyp",
        "grad_r2scan",
        "grad_mp2",
        "pcm_grad_b3lyp",
        "freq_hf",
        "freq_pbe",
        "freq_b3lyp",
        "freq_r2scan",
        "opt_b3lyp",
        "opt_ase_pbe",
        "tda_b3lyp",
        "tda_triplet_b3lyp",
        "tddft_b3lyp",
        "tddft_triplet_b3lyp",
        "tddft_cam_b3lyp",
        "tda_grad_b3lyp",
        "td_grad_b3lyp",
        "mp2",
        "ccsd",
        "ccsd_t",
        "eom_ccsd",
        "casscf",
        "dipole_b3lyp",
        "polar_hf",
        "polar_b3lyp",
        "nmr_b3lyp",
        "epr_b3lyp",
        "stab_hf",
        "stab_b3lyp",
        "cp_hf",
        "cp_b3lyp",
        "cp_mp2",
        "freq_mp2",
    ):
        assert req in names, f"missing calculation: {req}"
    oracles = [c for c in CALCULATIONS if c.pyscf_fn is not None]
    assert len(oracles) >= 35


def test_in_memory_cell_oracle() -> None:
    res = run_cell("h2", "sp_pbe0", basis_override="sto-3g")
    assert res.status == "ok"
    assert res.energy_ha is not None
    res_dip = run_cell("h2o", "dipole_b3lyp", basis_override="sto-3g")
    assert res_dip.status == "ok"
    assert res_dip.metrics.get("dip_debye", 0.0) > 1.0


def test_matrix_pyscf_oracles() -> None:
    """All derived-quantity PySCF oracles (NMR, polar, PCM grad/freq, MP2 freq, ASE opt) are wired."""
    from tests.matrix.calculations import CALCULATIONS

    by_name = {c.name: c for c in CALCULATIONS}
    for name in (
        "nmr_b3lyp",
        "polar_b3lyp",
        "pcm_grad_b3lyp",
        "pcm_freq_b3lyp",
        "freq_mp2",
        "opt_ase_pbe",
    ):
        assert name in by_name
        assert by_name[name].pyscf_fn is not None, f"missing pyscf_fn for {name}"


def test_niche_stress_matrix() -> None:
    mol_names = {m.name for m in MOLECULES}
    for name in (
        "cr2",
        "ch4_cat",
        "h2o_stretched",
        "vo_h2o5_2p",
        "n2o4",
        "p4",
        "s8",
        "b12h12_2m",
        "ni_co4",
        "nh3_bh3",
    ):
        assert name in mol_names, f"missing niche molecule: {name}"

    by_name = {c.name: c for c in CALCULATIONS}
    for name in (
        "sp_b3lyp_diffuse",
        "opt_freq_b3lyp",
        "sp_m062x",
        "grad_wb97xd",
        "tddft_pbe0",
        "freq_cam_b3lyp",
        "freq_mp2",
    ):
        assert name in by_name, f"missing stress calculation: {name}"
        assert by_name[name].pyscf_fn is not None, f"missing pyscf_fn for {name}"

    oh_spec = select_molecules(["oh_rad"])[0]
    assert by_name["freq_mp2"].matches(oh_spec)

    res_diff = run_cell("h2", "sp_b3lyp_diffuse")
    assert res_diff.status == "ok"
    assert res_diff.energy_ha is not None
    assert res_diff.metrics.get("nao", 0) > 10

    res_of = run_cell("h2", "opt_freq_b3lyp", basis_override="sto-3g")
    assert res_of.status == "ok"
    assert res_of.metrics.get("opt_converged") is True
    assert res_of.metrics.get("zpe_ha", 0.0) > 0.0
    assert res_of.metrics.get("freq_max_cm", 0.0) > 3000.0


def test_zero_duplicate_molecules() -> None:
    """Verify zero duplicate names or redundant (stoichiometry, charge, spin) entries."""
    from collections import Counter, defaultdict

    names = [m.name for m in MOLECULES]
    assert len(names) == len(set(names))
    assert len(MOLECULES) >= 75

    by_key: dict[tuple[tuple[tuple[str, int], ...], int, int], list[str]] = defaultdict(
        list
    )
    for m in MOLECULES:
        counts = Counter(
            line.split()[0] for line in m.atoms.strip().splitlines() if line.split()
        )
        key = (tuple(sorted(counts.items())), m.charge, m.spin)
        by_key[key].append(m.name)
    dups = {k: v for k, v in by_key.items() if len(v) > 1}
    assert set(dups.values() and [tuple(sorted(v)) for v in dups.values()]) <= {
        ("h2", "h2_stretched"),
        ("h2o", "h2o_stretched"),
    }


def test_matrix_registry_full() -> None:
    """Verify all calculation categories and stress systems are registered."""
    mol_names = {m.name for m in MOLECULES}
    for req_mol in (
        "hbr",
        "hi",
        "agh",
        "ag2_ecp",
        "si_diamond",
        "al_fcc",
        "he_cubic",
        "ch2nh2_ci",
        "coronene",
        "ch2o",
        "ru_co5_ecp",
    ):
        assert req_mol in mol_names, f"missing molecule: {req_mol}"

    calc_names = {c.name for c in CALCULATIONS}
    for req_calc in (
        "dcb_4c",
        "x2c_pce_prop",
        "pw_kb_ibz",
        "pbc_gw_bse",
        "pbc_stress",
        "adc2",
        "soc_somf",
        "xms_caspt2",
        "vibronic_fc",
        "cvs_xas",
        "cvs_rixs",
        "rijcosx_b3lyp",
        "dlpno_ccsdt",
        "gfn2_xtb",
        "qmmm_pol",
        "wf_in_dft",
        "aimd_nve",
        "fssh_ci",
        "ad_field_polar",
        "ad_basis",
        "mlxc_exhf",
        "trexio_roundtrip",
        "vcd_b3lyp",
        "roa_b3lyp",
        "vscf_vci",
        "td_hess_b3lyp",
        "diel_b3lyp",
        "grad_ccsd",
        "eom_ip_ccsd",
        "eom_ea_ccsd",
        "cas_dmrg",
        "cas_shci",
        "neo_dft",
        "rism3d_pbe",
        "cosmo_rs_pbe",
        "gcdft_pbe",
        "fmo_pbe",
        "oniom_pbe",
        "instanton_pbe",
        "neb_pbe",
        "aims_ci",
        "mode_track_pbe",
        "aimd_nvt",
        "nbo_b3lyp",
        "pop_ext_b3lyp",
        "lo_ibo",
        "sym_b3lyp",
        "dcg_4c",
        "dcb_breit_4c",
        "pbc_gto_scf",
        "pbc_mp2",
        "qcschema_roundtrip",
    ):
        assert req_calc in calc_names, f"missing calculation: {req_calc}"

    assert len(CALCULATIONS) >= 136
    by_name = {c.name: c for c in CALCULATIONS}
    assert by_name["sp_pbe0_d3bj"].category == "scf"
    assert all("noncovalent" not in m.tags for m in MOLECULES)


def test_matrix_mem_dispatch() -> None:
    """Verify fast in-memory dispatch across relativistic, PBC, spec, multiscale, AD, ML-XC, interop."""
    checks = [
        ("hbr", "dcb_4c", "sto-3g"),
        ("hbr", "x2c_pce_prop", "sto-3g"),
        ("si_diamond", "pw_kb_ibz", None),
        ("he_cubic", "pw_dfpt", None),
        ("si_diamond", "pbc_gw_bse", None),
        ("he_cubic", "pbc_stress", None),
        ("ch2o", "adc2", "sto-3g"),
        ("ch2o", "soc_somf", "sto-3g"),
        ("h2o", "xms_caspt2", "sto-3g"),
        ("h2", "vibronic_fc", "sto-3g"),
        ("h2o", "cvs_xas", "def2-svp"),
        ("h2o", "cvs_rixs", "sto-3g"),
        ("h2o", "rijcosx_b3lyp", "sto-3g"),
        ("h2o", "dlpno_ccsdt", "sto-3g"),
        ("coronene", "gfn2_xtb", "sto-3g"),
        ("h2o", "qmmm_pol", "sto-3g"),
        ("h2o", "wf_in_dft", "sto-3g"),
        ("h2", "aimd_nve", "sto-3g"),
        ("ch2nh2_ci", "fssh_ci", "sto-3g"),
        ("h2o", "ad_field_polar", "sto-3g"),
        ("h2", "ad_basis", "sto-3g"),
        ("h2o", "mlxc_exhf", "sto-3g"),
        ("h2o", "trexio_roundtrip", "sto-3g"),
    ]
    for mname, cname, basis in checks:
        res = run_cell(mname, cname, basis_override=basis)
        assert res.status == "ok", f"{mname}/{cname} failed: {res.error}"
        assert res.energy_ha is not None
        assert res.peak_rss_mb > 0.0


def test_g16_workflow_matrix() -> None:
    """Verify non-redundant G16 benchmark molecules and compound workflow dispatch."""
    mol_names = {m.name for m in MOLECULES}
    new_mols = (
        "propylene_oxide",
        "acetaldehyde",
        "ethanol",
        "malonaldehyde",
        "phenol",
    )
    for mname in new_mols:
        assert mname in mol_names, f"missing G16 molecule: {mname}"
    assert len(MOLECULES) >= 94

    calc_names = {c.name for c in CALCULATIONS}
    new_calcs = (
        "opt_freq_pbe",
        "opt_freq_r2scan",
        "opt_freq_pcm_b3lyp",
        "ts_freq_b3lyp",
        "stab_opt_b3lyp",
        "td_opt_b3lyp",
        "nmr_pcm_b3lyp",
        "vpt2_anharm_b3lyp",
        "optrot_b3lyp",
        "cp_grad_mp2",
        "epr_full_b3lyp",
        "opt_mp2",
        "pcm_tddft_b3lyp",
        "pop_full_b3lyp",
    )
    for cname in new_calcs:
        assert cname in calc_names, f"missing G16 calculation: {cname}"
    assert len(CALCULATIONS) >= 150

    checks = [
        ("h2o", "opt_freq_pbe", "sto-3g"),
        ("h2o", "opt_freq_r2scan", "sto-3g"),
        ("h2o", "opt_freq_pcm_b3lyp", "sto-3g"),
        ("hcn_ts", "ts_freq_b3lyp", "sto-3g"),
        ("o3", "stab_opt_b3lyp", "sto-3g"),
        ("ch2o", "td_opt_b3lyp", "sto-3g"),
        ("ethanol", "nmr_pcm_b3lyp", "sto-3g"),
        ("h2o", "vpt2_anharm_b3lyp", "sto-3g"),
        ("propylene_oxide", "optrot_b3lyp", "sto-3g"),
        ("he2_dimer", "cp_grad_mp2", "sto-3g"),
        ("o2_trip", "epr_full_b3lyp", "sto-3g"),
        ("h2o", "opt_mp2", "sto-3g"),
        ("acetaldehyde", "pcm_tddft_b3lyp", "sto-3g"),
        ("phenol", "pop_full_b3lyp", "sto-3g"),
    ]
    for mname, cname, basis in checks:
        res = run_cell(mname, cname, basis_override=basis)
        assert res.status == "ok", f"{mname}/{cname} failed: {res.error}"
        assert res.energy_ha is not None
        assert res.peak_rss_mb > 0.0


def test_basis_ecp_stress_matrix() -> None:
    """Verify basis-set, ECP family, diverse XC, and multi-species UPF stress entries."""
    mol_names = {m.name for m in MOLECULES}
    new_mols = (
        "agcl_ecp",
        "cdcl2_ecp",
        "pd_co2_ecp",
        "incl3_ecp",
        "sbh3_ecp",
        "sic_zincblende",
    )
    for mname in new_mols:
        assert mname in mol_names, f"missing stress molecule: {mname}"
    assert len(MOLECULES) >= 100
    bases = {m.basis for m in MOLECULES}
    assert {"lanl2dz", "sdd", "sddall", "cep-31g", "shc"} <= bases

    calc_names = {c.name for c in CALCULATIONS}
    new_calcs = (
        "grad_pople_cart_pbe",
        "grad_pople_3df3pd_pbe",
        "grad_def2_qzvp_pbe",
        "grad_cc_pvqz_pbe",
        "polar_td_daug_b3lyp",
        "epr_epr3_b3lyp",
        "grad_ecp_lanl2dz_pbe",
        "grad_ecp_sdd_pbe",
        "grad_ecp_sddall_pbe",
        "grad_ecp_cep31g_pbe",
        "grad_ecp_shc_pbe",
        "grad_m062x",
        "grad_b2plyp",
        "pw_upf_multispecies_pbe",
    )
    for cname in new_calcs:
        assert cname in calc_names, f"missing stress calculation: {cname}"
    assert len(CALCULATIONS) >= 164

    checks = [
        ("h2o", "grad_pople_cart_pbe", None),
        ("h2o", "grad_pople_3df3pd_pbe", None),
        ("hf", "grad_def2_qzvp_pbe", None),
        ("hf", "grad_cc_pvqz_pbe", None),
        ("h2o", "polar_td_daug_b3lyp", None),
        ("no_rad", "epr_epr3_b3lyp", None),
        ("agcl_ecp", "grad_ecp_lanl2dz_pbe", None),
        ("cdcl2_ecp", "grad_ecp_sdd_pbe", None),
        ("pd_co2_ecp", "grad_ecp_sddall_pbe", None),
        ("incl3_ecp", "grad_ecp_cep31g_pbe", None),
        ("sbh3_ecp", "grad_ecp_shc_pbe", None),
        ("h2o", "grad_m062x", "sto-3g"),
        ("h2o", "grad_b2plyp", "sto-3g"),
        ("sic_zincblende", "pw_upf_multispecies_pbe", None),
    ]
    for mname, cname, basis in checks:
        res = run_cell(mname, cname, basis_override=basis)
        assert res.status == "ok", f"{mname}/{cname} failed: {res.error}"
        assert res.energy_ha is not None
        assert res.peak_rss_mb > 0.0


def test_matrix_style_gate() -> None:
    """Verify zero repository naming and comment style violations across matrix sources and tests."""
    import re

    root = Path(__file__).resolve().parents[2]
    targets = [
        root / "tests" / "matrix" / "__init__.py",
        root / "tests" / "matrix" / "__main__.py",
        root / "tests" / "matrix" / "molecules.py",
        root / "tests" / "matrix" / "calculations.py",
        Path(__file__).resolve(),
    ]
    suf_re = re.compile(r"def\s+[a-zA-Z0-9_]*(_v\d+|_fast|_refined|_ext|_impl)\b")
    prep_re = re.compile(
        r"def\s+([a-zA-Z0-9_]*(_and_|_or_|_of_|_for_|_with_|_to_|_from_)[a-zA-Z0-9_]*)"
    )
    numc_re = re.compile(r"#\s*(\d+\.|Step\s+\d+:)", re.IGNORECASE)
    ban_re = re.compile(r"#\s*[-=]{4,}")
    hits: list[str] = []
    for p in targets:
        for i, line in enumerate(p.read_text().splitlines(), 1):
            if suf_re.search(line):
                hits.append(f"SUF {p.name}:{i}")
            m = prep_re.search(line)
            if m and m.group(1) != "save_for_backward":
                hits.append(f"PREP {p.name}:{i}:{m.group(1)}")
            if numc_re.search(line):
                hits.append(f"NUMC {p.name}:{i}")
            if ban_re.search(line):
                hits.append(f"BAN {p.name}:{i}")
    assert hits == [], f"style violations: {hits}"


def test_scale_tiers_matrix() -> None:
    """Verify intermediate (60-350) and frontier (500-1000+) tiers, geometries, and routing."""
    import numpy as np

    inter = [m for m in MOLECULES if "intermediate_scale" in m.tags]
    front = [m for m in MOLECULES if "frontier_scale" in m.tags]
    assert len(MOLECULES) >= 125
    assert len(CALCULATIONS) >= 171
    assert len(inter) >= 18
    assert len(front) >= 4
    assert all(60 <= m.natm <= 350 for m in inter)
    assert all(m.natm >= 500 for m in front)
    assert any(m.natm >= 1000 for m in front)

    for spec in (*inter, *front):
        coords = np.array(
            [
                [float(p) for p in ln.split()[1:4]]
                for ln in spec.atoms.strip().splitlines()
            ],
            dtype=np.float64,
        )
        assert coords.shape == (spec.natm, 3)
        diff = coords[:, None, :] - coords[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))
        np.fill_diagonal(dist, np.inf)
        min_d = float(np.min(dist))
        assert min_d >= 0.90, f"{spec.name} clash detected: min_dist={min_d:.3f} A"

    inter_allowed = {
        "sp_pbe",
        "grad_pbe",
        "rijcosx_b3lyp",
        "sp_r2scan_d3bj",
        "gfn2_xtb",
        "pm7_sp",
        "mlip_delta_xtb",
        "qmmm_b3lyp_tzvp_xtb",
    }
    front_allowed = {
        "gfn2_xtb",
        "pm7_sp",
        "qmmm_pbe_xtb",
        "qmmm_b3lyp_xtb",
        "qmmm_b3lyp_tzvp_xtb",
        "mlip_delta_xtb",
    }
    cells = build_matrix()
    inter_calcs = {c.calc.name for c in cells if "intermediate_scale" in c.mol.tags}
    front_calcs = {c.calc.name for c in cells if "frontier_scale" in c.mol.tags}
    assert inter_calcs == inter_allowed
    assert front_calcs == front_allowed

    res = run_cell("h2o", "td_hess_b3lyp", basis_override="sto-3g")
    assert res.status == "ok", f"h2o/td_hess_b3lyp failed: {res.error}"
    assert res.energy_ha is not None


def test_5d_genecp_cart_3df3pd_matrix() -> None:
    """Verify 5d GenECP workflows, Cartesian 6d/10f 3df3pd, and expanded intermediate tier."""
    mol_names = {m.name for m in MOLECULES}
    calc_names = {c.name for c in CALCULATIONS}
    for mname in (
        "au_cl_co",
        "pt_cl2_nh3_2",
        "w_co6",
        "hexabenzocoronene",
        "ru_bpy3_2p",
        "fe4s4_cys4",
        "cyclodextrin_alpha",
    ):
        assert mname in mol_names, f"missing molecule: {mname}"
    for cname in (
        "grad_genecp_5d_pbe",
        "sp_genecp_5d_b3lyp",
        "grad_pople_3df3pd_cart_pbe",
    ):
        assert cname in calc_names, f"missing calculation: {cname}"

    for mname, cname in (
        ("au_cl_co", "grad_genecp_5d_pbe"),
        ("au_cl_co", "sp_genecp_5d_b3lyp"),
        ("h2o", "grad_pople_3df3pd_cart_pbe"),
    ):
        res = run_cell(mname, cname)
        assert res.status == "ok", f"{mname}/{cname} failed: {res.error}"
        assert res.energy_ha is not None
        assert res.peak_rss_mb > 0.0


def test_intermediate_g16_wrapper_matrix() -> None:
    """Verify expanded intermediate molecules, stoichiometry uniqueness, and g16 wrapper calcs."""
    import collections

    import numpy as np

    mol_by_name = {m.name: m for m in MOLECULES}
    calc_names = {c.name for c in CALCULATIONS}
    new_mols = ("cholesterol", "coronene_dimer", "c60_coronene", "rh_pph3_3_cl")
    for mname in new_mols:
        assert mname in mol_by_name, f"missing molecule: {mname}"
        spec = mol_by_name[mname]
        assert "intermediate_scale" in spec.tags
        assert 60 <= spec.natm <= 350
        coords = np.array(
            [
                [float(p) for p in ln.split()[1:4]]
                for ln in spec.atoms.strip().splitlines()
            ],
            dtype=np.float64,
        )
        diff = coords[:, None, :] - coords[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))
        np.fill_diagonal(dist, np.inf)
        assert float(np.min(dist)) >= 0.90, (
            f"{mname} clash: min_dist={np.min(dist):.3f}"
        )

    seen_stoich: dict[tuple[str, int, int], str] = {}
    for spec in MOLECULES:
        cnt = collections.Counter(
            ln.split()[0] for ln in spec.atoms.strip().splitlines() if ln.strip()
        )
        key = ("".join(f"{el}{cnt[el]}" for el in sorted(cnt)), spec.charge, spec.spin)
        if spec.name in new_mols:
            assert key not in seen_stoich, (
                f"duplicate stoichiometry for {spec.name}: matches {seen_stoich[key]}"
            )
        seen_stoich.setdefault(key, spec.name)

    for cname in ("sp_r2scan_d3bj", "g16_wrapper_opt_freq", "g16_wrapper_genecp_5d"):
        assert cname in calc_names, f"missing calculation: {cname}"

    for mname, cname in (
        ("h2o", "sp_r2scan_d3bj"),
        ("h2o", "g16_wrapper_opt_freq"),
        ("au_cl_co", "g16_wrapper_genecp_5d"),
    ):
        res = run_cell(mname, cname)
        assert res.status == "ok", f"{mname}/{cname} failed: {res.error}"
        assert res.energy_ha is not None
        assert res.peak_rss_mb > 0.0


def test_c1_asym_tier_matrix() -> None:
    """Verify strictly C1/P1 asymmetric tier geometries, zero clashes, and tag-scoped routing."""
    import math

    import gdft
    import numpy as np
    from gdft.pbc.pw import ibz_reduce

    mol_by_name = {m.name: m for m in MOLECULES}
    c1_names = (
        "s_lactic_acid",
        "l_tryptophan",
        "pt_nh3_py_cl_br",
        "da_chiral_ts",
        "glycine_4h2o_c1",
        "fe_his_cys_h2o_c1",
        "ala_val_phe_leu_tyr",
        "sic_p1_defect",
    )
    c1_mols = [m for m in MOLECULES if "c1_asym" in m.tags]
    assert len(c1_mols) >= len(c1_names)
    for mname in c1_names:
        assert mname in mol_by_name, f"missing c1_asym molecule: {mname}"
        assert "c1_asym" in mol_by_name[mname].tags

    def _rot_axis(axis: tuple[float, float, float], deg: float) -> np.ndarray:
        u = np.asarray(axis, dtype=np.float64)
        u = u / np.linalg.norm(u)
        t = math.radians(deg)
        c, s = math.cos(t), math.sin(t)
        x, y, z = float(u[0]), float(u[1]), float(u[2])
        return np.array(
            [
                [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
            ],
            dtype=np.float64,
        )

    tol_ang = 0.15
    for spec in c1_mols:
        lines = [ln.strip() for ln in spec.atoms.strip().splitlines() if ln.strip()]
        elems = [ln.split()[0] for ln in lines]
        coords = np.array(
            [[float(p) for p in ln.split()[1:4]] for ln in lines],
            dtype=np.float64,
        )
        assert coords.shape == (spec.natm, 3)
        diff = coords[:, None, :] - coords[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))
        np.fill_diagonal(dist, np.inf)
        min_d = float(np.min(dist))
        assert min_d >= 0.90, f"{spec.name} clash detected: min_dist={min_d:.3f} A"

        mol_basis = (
            {"Pt": "sdd", "default": "def2-svp"}
            if "Pt" in elems
            else ("sto-3g" if spec.natm > 300 else spec.basis)
        )
        mol = gdft.M(
            atom=spec.atoms,
            basis=mol_basis,
            ecp={"Pt": "sdd"} if "Pt" in elems else spec.extra.get("ecp"),
            charge=spec.charge,
            spin=spec.spin,
            unit="Angstrom",
        )
        gpname, _, _ = gdft.symm.detect_symm(mol, tol=tol_ang)
        assert gpname == "C1", f"{spec.name} expected C1, got {gpname}"

        centered = coords - coords.mean(axis=0)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        proj = centered @ vt.T
        sym_ops: list[tuple[str, np.ndarray]] = [("i", -np.eye(3))]
        for ax_idx in range(3):
            refl = np.eye(3)
            refl[ax_idx, ax_idx] = -1.0
            sym_ops.append((f"sigma_{ax_idx}", refl))
            ax_vec = [0.0, 0.0, 0.0]
            ax_vec[ax_idx] = 1.0
            ax_t = (ax_vec[0], ax_vec[1], ax_vec[2])
            for order in (2, 3, 4, 6):
                rot = _rot_axis(ax_t, 360.0 / order)
                sym_ops.append((f"C{order}_{ax_idx}", rot))
                sym_ops.append((f"S{order}_{ax_idx}", rot @ refl))
        by_el: dict[str, list[int]] = {}
        for idx_el, el in enumerate(elems):
            by_el.setdefault(el, []).append(idx_el)
        for op_name, op in sym_ops:
            mapped = proj @ op.T
            matched = True
            for idxs in by_el.values():
                sub = proj[idxs]
                msub = mapped[idxs]
                dmat = np.linalg.norm(msub[:, None, :] - sub[None, :, :], axis=-1)
                if float(np.max(np.min(dmat, axis=1))) > tol_ang:
                    matched = False
                    break
            assert not matched, f"{spec.name} matched non-trivial symmetry {op_name}"

    pep = mol_by_name["ala_val_phe_leu_tyr"]
    assert "intermediate_scale" in pep.tags
    assert 60 <= pep.natm <= 120

    sic = mol_by_name["sic_p1_defect"]
    assert "pbc" in sic.tags
    lat = np.asarray(sic.extra["a_bohr"], dtype=np.float64)
    nsym, ibz_k, _, _ = ibz_reduce(lat, sic.extra["atoms_bohr"], (2, 2, 2))
    assert nsym == 1, f"sic_p1_defect expected P1 (nsym=1), got {nsym}"
    assert len(ibz_k) == 8

    cells = build_matrix()
    c1_calcs = {c.calc.name for c in cells if "c1_asym" in c.mol.tags}
    expected_c1_calcs = {
        "sp_b3lyp",
        "grad_b3lyp",
        "optrot_b3lyp",
        "nmr_pcm_b3lyp",
        "sp_genecp_5d_b3lyp",
        "grad_genecp_5d_pbe",
        "pw_upf_multispecies_pbe",
        "gfn2_xtb",
        "rijcosx_b3lyp",
        "sapt0",
        "sapt2p3",
        "fsapt0",
        "almo_eda_pbe",
        "ets_nocv_pbe",
        "qtaim_elf_nci",
        "rttddft_pbe",
        "rttddft_ehrenfest",
        "nlr_shg_pbe",
        "nlr_ord_ecd_pbe",
        "nlr_tpa_mcd_pbe",
        "pbc_wannier_mlwf",
        "pbc_berry_born_piezo",
        "pbc_topo_chern_z2",
        "pbc_dftu_lr",
        "pbc_dmet_dmft",
        "pbc_ncmag_mae_dmi",
        "pbc_gipaw_nmr_efg",
        "pbc_eels_sq_gr",
        "negf_ballistic_iv",
        "mlip_aimd_pbe",
        "pbc_anharm_sscha",
        "pbc_epw_tc",
        "tier2_bridge_rt",
        "sp_pbe",
        "pm7_sp",
        "qmmm_pbe_xtb",
        "sp_pbe_tzvp",
        "adc2",
        "afqmc_rhf",
        "cas_dmrg",
        "casscf",
        "casscf_tzvp",
        "ccsd_aug_dz",
        "ccsd_t",
        "cpcm_grad_b3lyp",
        "dcb_4c",
        "dlpno_ccsdt",
        "dmc_fn",
        "eom_ccsd",
        "epr_g_hyperfine",
        "mp2_aug_dz",
        "mp2_qzvp",
        "nmr_pbe0",
        "pbc_gw_bse",
        "rijcosx_b3lyp_qzvp",
        "rijcosx_pbe0_tzvp",
        "smd_sp_b3lyp",
        "sp_b3lyp_tzvp",
        "td_uks_b3lyp",
        "uccsd",
        "ump2",
        "vmc_sj",
        "x2c_b3lyp",
        "x2c_b3lyp_tzvp",
        "x2c_pce_prop",
        "xms_caspt2",
        "adc2_tzvp",
        "cpcm_pbe_d3bj",
        "grad_pbe0_tzvp",
        "mp2_tzvp",
        "pbc_pw_pbe_stress",
        "qmmm_b3lyp_xtb",
        "qmmm_b3lyp_tzvp_xtb",
        "rijcosx_b3lyp_tzvp",
        "rttddft_b3lyp",
        "sp_pbe0_tzvp",
        "sp_pbe_qzvp",
        "opt_freq_b3lyp",
        "afqmc_prod",
        "tda_ris_b3lyp",
        "tddft_ris_b3lyp",
    }
    assert c1_calcs == expected_c1_calcs

    for mname, cname in (
        ("sic_p1_defect", "pw_upf_multispecies_pbe"),
        ("s_lactic_acid", "optrot_b3lyp"),
        ("pt_nh3_py_cl_br", "sp_genecp_5d_b3lyp"),
        ("ala_val_phe_leu_tyr", "gfn2_xtb"),
    ):
        res = run_cell(mname, cname)
        assert res.status == "ok", f"{mname}/{cname} failed: {res.error}"
        assert res.energy_ha is not None
        assert res.peak_rss_mb > 0.0


def test_eda_topology_matrix() -> None:
    import numpy as np

    mol_by_name = {m.name: m for m in MOLECULES}
    calc_by_name = {c.name: c for c in CALCULATIONS}

    assert len(MOLECULES) >= 140
    assert len(CALCULATIONS) >= 177

    eda_mols = (
        "h2o_nh3_c1",
        "formic_h2o_c1",
        "clf_nh3",
        "pyridine_h2o_c1",
        "c6h6_h2o_c1",
        "h2o_trimer_c1",
        "bicyclo111pentane",
    )
    for mname in eda_mols:
        assert mname in mol_by_name, f"missing EDA/topology molecule: {mname}"
        spec = mol_by_name[mname]
        lines = [ln.strip() for ln in spec.atoms.strip().splitlines() if ln.strip()]
        coords = np.array(
            [[float(p) for p in ln.split()[1:4]] for ln in lines],
            dtype=np.float64,
        )
        diff = coords[:, None, :] - coords[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))
        np.fill_diagonal(dist, np.inf)
        assert float(np.min(dist)) >= 0.90, f"{mname} clash detected"
        frags = spec.extra.get("frags")
        if mname != "bicyclo111pentane":
            assert frags is not None and sum(frags) == spec.natm

    assert mol_by_name["h2o_trimer_c1"].extra["frags"] == (3, 3, 3)

    eda_calcs = (
        "sapt0",
        "sapt2p3",
        "fsapt0",
        "almo_eda_pbe",
        "ets_nocv_pbe",
        "qtaim_elf_nci",
    )
    for cname in eda_calcs:
        assert cname in calc_by_name, f"missing EDA/topology calculation: {cname}"

    assert calc_by_name["almo_eda_pbe"].matches(mol_by_name["h2o_trimer_c1"])
    assert calc_by_name["ets_nocv_pbe"].matches(mol_by_name["h2o_trimer_c1"])
    assert not calc_by_name["sapt0"].matches(mol_by_name["h2o_trimer_c1"])
    assert calc_by_name["qtaim_elf_nci"].matches(mol_by_name["bicyclo111pentane"])

    smoke_pairs = (
        ("h2o_nh3_c1", "sapt0"),
        ("clf_nh3", "sapt2p3"),
        ("formic_h2o_c1", "fsapt0"),
        ("h2o_trimer_c1", "almo_eda_pbe"),
        ("nh3_bh3", "ets_nocv_pbe"),
        ("bicyclo111pentane", "qtaim_elf_nci"),
    )
    for mname, cname in smoke_pairs:
        res = run_cell(mname, cname)
        assert res.status == "ok", f"{mname}/{cname} failed: {res.error}"
        assert res.metrics.get("converged") is True, f"{mname}/{cname} not converged"
        assert res.energy_ha is not None and np.isfinite(res.energy_ha)
        assert res.peak_rss_mb > 0.0
        if cname == "fsapt0":
            assert float(res.metrics["sum_rule_err_ha"]) < 1e-8
        if cname == "qtaim_elf_nci":
            assert int(res.metrics["poincare_hopf"]) == 1
            assert int(res.metrics["n_ccp"]) >= 1


def test_rt_nlr_matrix() -> None:
    import gdft
    import numpy as np

    mol_by_name = {m.name: m for m in MOLECULES}
    calc_by_name = {c.name: c for c in CALCULATIONS}

    assert len(MOLECULES) >= 145
    assert len(CALCULATIONS) >= 182

    nlo_mols = (
        "h2o2_skew_c1",
        "s_fluorooxirane",
        "s_alaninol_c1",
        "p_nitroaniline",
        "r_3methylcyclopentanone",
    )
    c1_nlo_mols = {
        "h2o2_skew_c1",
        "s_fluorooxirane",
        "s_alaninol_c1",
        "r_3methylcyclopentanone",
    }
    for mname in nlo_mols:
        assert mname in mol_by_name, f"missing NLO/chiral molecule: {mname}"
        spec = mol_by_name[mname]
        lines = [ln.strip() for ln in spec.atoms.strip().splitlines() if ln.strip()]
        coords = np.array(
            [[float(p) for p in ln.split()[1:4]] for ln in lines],
            dtype=np.float64,
        )
        diff = coords[:, None, :] - coords[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))
        np.fill_diagonal(dist, np.inf)
        assert float(np.min(dist)) >= 0.90, f"{mname} clash detected"
        if mname in c1_nlo_mols:
            assert "c1_asym" in spec.tags
            mol = gdft.M(atom=spec.atoms, basis=spec.basis, unit="Angstrom")
            gpname, _, _ = gdft.symm.detect_symm(mol, tol=0.15)
            assert gpname == "C1", f"{mname} expected C1, got {gpname}"

    rt_nlr_calcs = (
        "rttddft_pbe",
        "rttddft_ehrenfest",
        "nlr_shg_pbe",
        "nlr_ord_ecd_pbe",
        "nlr_tpa_mcd_pbe",
    )
    for cname in rt_nlr_calcs:
        assert cname in calc_by_name, f"missing RT/NLR calculation: {cname}"

    assert calc_by_name["rttddft_pbe"].matches(mol_by_name["s_fluorooxirane"])
    assert calc_by_name["rttddft_ehrenfest"].matches(mol_by_name["h2o2_skew_c1"])
    assert not calc_by_name["rttddft_ehrenfest"].matches(mol_by_name["p_nitroaniline"])
    assert calc_by_name["nlr_shg_pbe"].matches(mol_by_name["p_nitroaniline"])
    assert calc_by_name["nlr_ord_ecd_pbe"].matches(mol_by_name["s_fluorooxirane"])
    assert not calc_by_name["nlr_ord_ecd_pbe"].matches(mol_by_name["p_nitroaniline"])
    assert calc_by_name["nlr_tpa_mcd_pbe"].matches(
        mol_by_name["r_3methylcyclopentanone"]
    )

    smoke_pairs = (
        ("h2o2_skew_c1", "rttddft_pbe"),
        ("h2o2_skew_c1", "rttddft_ehrenfest"),
        ("h2o2_skew_c1", "nlr_ord_ecd_pbe"),
        ("h2o2_skew_c1", "nlr_tpa_mcd_pbe"),
        ("h2o2_skew_c1", "nlr_shg_pbe"),
    )
    for mname, cname in smoke_pairs:
        res = run_cell(mname, cname)
        assert res.status == "ok", f"{mname}/{cname} failed: {res.error}"
        assert res.metrics.get("converged") is True, f"{mname}/{cname} not converged"
        assert (
            res.energy_ha is not None
            and np.isfinite(res.energy_ha)
            and res.energy_ha < 0.0
        )
        assert res.peak_rss_mb > 0.0
        if cname == "rttddft_pbe":
            assert float(res.metrics["strength_max"]) > 0.0
            assert float(res.metrics["max_trace_err"]) < 1e-8
        if cname == "rttddft_ehrenfest":
            assert float(res.metrics["kin_energy_max"]) > 0.0
            assert float(res.metrics["max_energy_drift"]) < 1e-6
        if cname == "nlr_shg_pbe":
            assert float(res.metrics["beta_shg_au"]) > 0.0
            assert float(res.metrics["gamma_iso_au"]) > 0.0
        if cname == "nlr_ord_ecd_pbe":
            assert abs(float(res.metrics["specific_rotation"])) > 1.0
            assert abs(float(res.metrics["ecd_rot_vel_0"])) > 1e-5
        if cname == "nlr_tpa_mcd_pbe":
            assert float(res.metrics["tpa_lin_max"]) > 0.0
            assert float(res.metrics["mcd_b_abs_max"]) > 0.0


def test_solid_wannier_corr_matrix() -> None:
    import numpy as np
    from gdft.pbc.pw import ibz_reduce

    mol_by_name = {m.name: m for m in MOLECULES}
    calc_by_name = {c.name: c for c in CALCULATIONS}

    assert len(MOLECULES) >= 149
    assert len(CALCULATIONS) >= 187

    solid_mols = (
        "bn_p1_polar",
        "lih_p1_chain",
        "mgo_p1_distorted",
        "h_chain_pbc",
    )
    for mname in solid_mols:
        assert mname in mol_by_name, f"missing periodic solid: {mname}"
        spec = mol_by_name[mname]
        assert "pbc" in spec.tags and "c1_asym" in spec.tags
        a_arr = np.asarray(spec.extra["a_bohr"], dtype=np.float64)
        assert a_arr.shape == (3, 3)
        assert abs(float(np.linalg.det(a_arr))) > 10.0
        atoms_bohr = spec.extra["atoms_bohr"]
        pos = np.asarray([xyz for _, xyz in atoms_bohr], dtype=np.float64)
        mind = float("inf")
        for i in range(len(pos)):
            for j in range(len(pos)):
                for n1 in (-1, 0, 1):
                    for n2 in (-1, 0, 1):
                        for n3 in (-1, 0, 1):
                            if i == j and n1 == 0 and n2 == 0 and n3 == 0:
                                continue
                            shift = n1 * a_arr[0] + n2 * a_arr[1] + n3 * a_arr[2]
                            dist = float(np.linalg.norm(pos[j] + shift - pos[i]))
                            mind = min(mind, dist)
        assert mind >= 2.0, f"{mname} periodic clash: min_dist={mind:.3f} bohr"
        nsym, _, _, _ = ibz_reduce(a_arr, atoms_bohr, (2, 2, 2))
        assert nsym == 1, f"{mname} expected P1 (nsym=1), got {nsym}"

    solid_calcs = (
        "pbc_wannier_mlwf",
        "pbc_berry_born_piezo",
        "pbc_topo_chern_z2",
        "pbc_dftu_lr",
        "pbc_dmet_dmft",
    )
    for cname in solid_calcs:
        assert cname in calc_by_name, f"missing periodic calculation: {cname}"

    assert calc_by_name["pbc_wannier_mlwf"].matches(mol_by_name["bn_p1_polar"])
    assert calc_by_name["pbc_wannier_mlwf"].matches(mol_by_name["lih_p1_chain"])
    assert calc_by_name["pbc_wannier_mlwf"].matches(mol_by_name["h_chain_pbc"])
    assert not calc_by_name["pbc_wannier_mlwf"].matches(mol_by_name["h2o"])
    assert calc_by_name["pbc_berry_born_piezo"].matches(mol_by_name["bn_p1_polar"])
    assert calc_by_name["pbc_berry_born_piezo"].matches(mol_by_name["lih_p1_chain"])
    assert not calc_by_name["pbc_berry_born_piezo"].matches(mol_by_name["h_chain_pbc"])
    assert calc_by_name["pbc_topo_chern_z2"].matches(mol_by_name["bn_p1_polar"])
    assert not calc_by_name["pbc_topo_chern_z2"].matches(mol_by_name["lih_p1_chain"])
    assert calc_by_name["pbc_dftu_lr"].matches(mol_by_name["mgo_p1_distorted"])
    assert calc_by_name["pbc_dftu_lr"].matches(mol_by_name["h_chain_pbc"])
    assert calc_by_name["pbc_dmet_dmft"].matches(mol_by_name["h_chain_pbc"])
    assert calc_by_name["pbc_dmet_dmft"].matches(mol_by_name["mgo_p1_distorted"])

    smoke_pairs = (
        ("bn_p1_polar", "pbc_wannier_mlwf"),
        ("lih_p1_chain", "pbc_wannier_mlwf"),
        ("h_chain_pbc", "pbc_wannier_mlwf"),
        ("bn_p1_polar", "pbc_berry_born_piezo"),
        ("lih_p1_chain", "pbc_berry_born_piezo"),
        ("bn_p1_polar", "pbc_topo_chern_z2"),
        ("mgo_p1_distorted", "pbc_dftu_lr"),
        ("h_chain_pbc", "pbc_dftu_lr"),
        ("h_chain_pbc", "pbc_dmet_dmft"),
        ("mgo_p1_distorted", "pbc_dmet_dmft"),
    )
    for mname, cname in smoke_pairs:
        res = run_cell(mname, cname)
        assert res.status == "ok", f"{mname}/{cname} failed: {res.error}"
        assert res.metrics.get("converged") is True, f"{mname}/{cname} not converged"
        assert res.energy_ha is not None and np.isfinite(res.energy_ha)
        assert res.peak_rss_mb > 0.0
        if cname == "pbc_wannier_mlwf":
            assert float(res.metrics["interp_max_err_ha"]) < 1e-10
            assert np.isfinite(float(res.metrics["omega_total"]))
        if cname == "pbc_berry_born_piezo":
            assert float(res.metrics["born_asr_err"]) < 1e-3
            assert abs(float(res.metrics["born_z0_xx"])) > 0.1
            assert float(res.metrics["piezo_max"]) > 0.0
        if cname == "pbc_topo_chern_z2":
            assert abs(int(res.metrics["chern_int"])) == 1
            assert int(res.metrics["z2"]) == 1
            assert abs(float(res.metrics["ahc_xy_e2h"])) > 0.05
        if cname == "pbc_dftu_lr":
            assert float(res.metrics["u_site_ha"]) > 0.0
            assert np.isfinite(float(res.metrics["e_dudarev_ha"]))
            assert np.isfinite(float(res.metrics["e_liechtenstein_ha"]))
            assert np.isfinite(float(res.metrics["e_intersite_ha"]))
        if cname == "pbc_dmet_dmft":
            assert 0.0 < float(res.metrics["dmft_z_qp"]) < 1.0
            assert abs(float(res.metrics["dmet_n_imp"]) - 2.0) < 1e-6
            assert abs(float(res.metrics["dmft_n_imp"]) - 1.0) < 0.05


def test_qmc_matrix() -> None:
    """Verify QMC benchmark systems and AFQMC, VMC, and Fixed-Node DMC cells."""
    import numpy as np

    mol_by_name = {m.name: m for m in MOLECULES}
    calc_by_name = {c.name: c for c in CALCULATIONS}

    assert len(MOLECULES) >= 152
    assert len(CALCULATIONS) >= 191

    qmc_mols = ("li_atom", "lih_mol", "h2_stretched")
    for mname in qmc_mols:
        assert mname in mol_by_name, f"missing QMC molecule: {mname}"
        spec = mol_by_name[mname]
        assert "qmc" in spec.tags
        coords = np.asarray(
            [
                [float(p) for p in line.split()[1:4]]
                for line in spec.atoms.strip().splitlines()
                if line.split()
            ],
            dtype=np.float64,
        )
        for i in range(len(coords)):
            for j in range(i + 1, len(coords)):
                dist = float(np.linalg.norm(coords[j] - coords[i]))
                assert dist >= 1.0, f"{mname} clash: min_dist={dist:.3f} A"

    qmc_calcs = ("afqmc_rhf", "afqmc_multidet", "vmc_sj", "dmc_fn")
    for cname in qmc_calcs:
        assert cname in calc_by_name, f"missing QMC calculation: {cname}"
        assert not calc_by_name[cname].matches(mol_by_name["h2o"])

    assert calc_by_name["afqmc_rhf"].matches(mol_by_name["li_atom"])
    assert calc_by_name["afqmc_rhf"].matches(mol_by_name["lih_mol"])
    assert not calc_by_name["afqmc_rhf"].matches(mol_by_name["h2_stretched"])
    assert calc_by_name["afqmc_multidet"].matches(mol_by_name["h2_stretched"])
    assert not calc_by_name["afqmc_multidet"].matches(mol_by_name["lih_mol"])
    assert calc_by_name["vmc_sj"].matches(mol_by_name["li_atom"])
    assert calc_by_name["vmc_sj"].matches(mol_by_name["lih_mol"])
    assert calc_by_name["dmc_fn"].matches(mol_by_name["li_atom"])
    assert calc_by_name["dmc_fn"].matches(mol_by_name["lih_mol"])

    qmc_cells = (
        ("li_atom", "afqmc_rhf"),
        ("lih_mol", "afqmc_rhf"),
        ("h2_stretched", "afqmc_multidet"),
        ("li_atom", "vmc_sj"),
        ("lih_mol", "vmc_sj"),
        ("li_atom", "dmc_fn"),
        ("lih_mol", "dmc_fn"),
    )
    for mname, cname in qmc_cells:
        res = run_cell(mname, cname)
        assert res.status == "ok", f"{mname}/{cname} failed: {res.error}"
        assert res.metrics.get("converged") is True, f"{mname}/{cname} not converged"
        assert res.energy_ha is not None and np.isfinite(res.energy_ha)
        assert res.wall_s < 5.0, f"{mname}/{cname} too slow: {res.wall_s:.2f}s"
        assert res.peak_rss_mb > 0.0
        stderr = float(res.metrics["stderr_ha"])
        assert np.isfinite(stderr) and 0.0 < stderr < 0.1
        e_hf = float(res.metrics["e_hf_ha"])
        assert res.energy_ha < e_hf, f"{mname}/{cname} E={res.energy_ha} >= HF {e_hf}"
        if cname == "afqmc_multidet":
            e_trial = float(res.metrics["e_trial_ha"])
            assert e_trial < e_hf - 0.05
            assert res.energy_ha < e_trial
        if cname == "vmc_sj":
            assert 0.1 < float(res.metrics["accept_rate"]) < 1.0
            assert float(res.metrics["var_e"]) > 0.0
            assert float(res.metrics["jastrow_b_ud"]) > 0.0
        if cname == "dmc_fn":
            assert res.energy_ha < e_hf - 0.02
            assert float(res.metrics["accept_rate"]) > 0.8


def test_ncmag_gipaw_negf_matrix() -> None:
    """Verify non-collinear magnetism, GIPAW NMR/EFG/EELS/scattering, and NEGF cells."""
    import numpy as np

    mol_by_name = {m.name: m for m in MOLECULES}
    calc_by_name = {c.name: c for c in CALCULATIONS}

    assert len(MOLECULES) >= 155
    assert len(CALCULATIONS) >= 195

    new_mols = ("beo_p1_quad", "h6_wire", "li6_wire")
    for mname in new_mols:
        assert mname in mol_by_name, f"missing molecule: {mname}"
        spec = mol_by_name[mname]
        assert "c1_asym" in spec.tags
        coords = np.asarray(
            [
                [float(p) for p in line.split()[1:4]]
                for line in spec.atoms.strip().splitlines()
                if line.split()
            ],
            dtype=np.float64,
        )
        for i in range(len(coords)):
            for j in range(i + 1, len(coords)):
                dist = float(np.linalg.norm(coords[j] - coords[i]))
                assert dist >= 0.90, f"{mname} clash: min_dist={dist:.3f} A"

    new_calcs = (
        "pbc_ncmag_mae_dmi",
        "pbc_gipaw_nmr_efg",
        "pbc_eels_sq_gr",
        "negf_ballistic_iv",
    )
    for cname in new_calcs:
        assert cname in calc_by_name, f"missing calculation: {cname}"
        assert not calc_by_name[cname].matches(mol_by_name["h2o"])

    assert calc_by_name["pbc_ncmag_mae_dmi"].matches(mol_by_name["mgo_p1_distorted"])
    assert calc_by_name["pbc_ncmag_mae_dmi"].matches(mol_by_name["bn_p1_polar"])
    assert calc_by_name["pbc_gipaw_nmr_efg"].matches(mol_by_name["beo_p1_quad"])
    assert calc_by_name["pbc_gipaw_nmr_efg"].matches(mol_by_name["lih_p1_chain"])
    assert calc_by_name["pbc_eels_sq_gr"].matches(mol_by_name["beo_p1_quad"])
    assert calc_by_name["pbc_eels_sq_gr"].matches(mol_by_name["bn_p1_polar"])
    assert calc_by_name["negf_ballistic_iv"].matches(mol_by_name["h6_wire"])
    assert calc_by_name["negf_ballistic_iv"].matches(mol_by_name["li6_wire"])

    cells = (
        ("mgo_p1_distorted", "pbc_ncmag_mae_dmi"),
        ("bn_p1_polar", "pbc_ncmag_mae_dmi"),
        ("beo_p1_quad", "pbc_gipaw_nmr_efg"),
        ("lih_p1_chain", "pbc_gipaw_nmr_efg"),
        ("beo_p1_quad", "pbc_eels_sq_gr"),
        ("bn_p1_polar", "pbc_eels_sq_gr"),
        ("h6_wire", "negf_ballistic_iv"),
        ("li6_wire", "negf_ballistic_iv"),
    )
    for mname, cname in cells:
        res = run_cell(mname, cname)
        assert res.status == "ok", f"{mname}/{cname} failed: {res.error}"
        assert res.metrics.get("converged") is True, f"{mname}/{cname} not converged"
        assert res.energy_ha is not None and np.isfinite(res.energy_ha)
        assert res.wall_s < 5.0, f"{mname}/{cname} too slow: {res.wall_s:.2f}s"
        assert res.peak_rss_mb > 0.0
        if cname == "pbc_ncmag_mae_dmi":
            assert float(res.metrics["m_tot_norm"]) > 0.05
            assert float(res.metrics["mae_tr_err"]) < 1e-10
            assert float(res.metrics["dmi_asym_err"]) < 1e-10
            assert float(res.metrics["dmi_norm_ha"]) > 1e-5
        if cname == "pbc_gipaw_nmr_efg":
            assert float(res.metrics["sigma_decomp_err"]) < 1e-10
            assert float(res.metrics["efg_trace_err"]) < 1e-10
            assert float(res.metrics["efg_vzz_max_au"]) > 1e-4
        if cname == "pbc_eels_sq_gr":
            assert float(res.metrics["eels_loss_peak"]) > 0.0
            assert float(res.metrics["eels_f_sum"]) > 0.0
            assert float(res.metrics["lindhard_wp_ha"]) > 0.0
            assert float(res.metrics["xray_sq_max"]) > 0.5
            assert float(res.metrics["neutron_sq_max"]) > 0.5
        if cname == "negf_ballistic_iv":
            assert float(res.metrics["trans_max"]) > 0.05
            assert float(res.metrics["iv_zero_err"]) < 1e-12
            assert float(res.metrics["iv_max_au"]) > 1e-4
            assert float(res.metrics["iets_max"]) > 0.0


def test_mlip_anharm_epw_bridge_matrix() -> None:
    """Verify MLIP AIMD/delta-ML, sparse anharmonic/SSCHA, EPW T_c, and Tier-2 bridge cells."""
    import numpy as np

    mol_by_name = {m.name: m for m in MOLECULES}
    calc_by_name = {c.name: c for c in CALCULATIONS}

    assert len(MOLECULES) >= 157
    assert len(CALCULATIONS) >= 200

    for mname in ("hf_h2o_c1", "alh3_p1_sc"):
        assert mname in mol_by_name, f"missing molecule: {mname}"
        spec = mol_by_name[mname]
        assert "c1_asym" in spec.tags
        coords = np.asarray(
            [
                [float(p) for p in line.split()[1:4]]
                for line in spec.atoms.strip().splitlines()
                if line.split()
            ],
            dtype=np.float64,
        )
        for i in range(len(coords)):
            for j in range(i + 1, len(coords)):
                dist = float(np.linalg.norm(coords[j] - coords[i]))
                assert dist >= 0.90, f"{mname} clash: min_dist={dist:.3f} A"

    new_calcs = (
        "mlip_aimd_pbe",
        "mlip_delta_xtb",
        "pbc_anharm_sscha",
        "pbc_epw_tc",
        "tier2_bridge_rt",
    )
    for cname in new_calcs:
        assert cname in calc_by_name, f"missing calculation: {cname}"

    assert calc_by_name["mlip_aimd_pbe"].matches(mol_by_name["h2o"])
    assert calc_by_name["mlip_aimd_pbe"].matches(mol_by_name["hf_h2o_c1"])
    assert not calc_by_name["mlip_aimd_pbe"].matches(mol_by_name["water_36"])
    assert calc_by_name["mlip_delta_xtb"].matches(mol_by_name["water_36"])
    assert calc_by_name["mlip_delta_xtb"].matches(mol_by_name["water_334"])
    assert not calc_by_name["mlip_delta_xtb"].matches(mol_by_name["h2o"])
    assert calc_by_name["pbc_anharm_sscha"].matches(mol_by_name["alh3_p1_sc"])
    assert calc_by_name["pbc_anharm_sscha"].matches(mol_by_name["beo_p1_quad"])
    assert not calc_by_name["pbc_anharm_sscha"].matches(mol_by_name["h2o"])
    assert calc_by_name["pbc_epw_tc"].matches(mol_by_name["alh3_p1_sc"])
    assert calc_by_name["pbc_epw_tc"].matches(mol_by_name["bn_p1_polar"])
    assert not calc_by_name["pbc_epw_tc"].matches(mol_by_name["h2o"])
    assert calc_by_name["tier2_bridge_rt"].matches(mol_by_name["hf_h2o_c1"])
    assert calc_by_name["tier2_bridge_rt"].matches(mol_by_name["lih_p1_chain"])
    assert not calc_by_name["tier2_bridge_rt"].matches(mol_by_name["h2o"])

    cells = (
        ("h2o", "mlip_aimd_pbe"),
        ("hf_h2o_c1", "mlip_aimd_pbe"),
        ("water_36", "mlip_delta_xtb"),
        ("water_334", "mlip_delta_xtb"),
        ("alh3_p1_sc", "pbc_anharm_sscha"),
        ("beo_p1_quad", "pbc_anharm_sscha"),
        ("alh3_p1_sc", "pbc_epw_tc"),
        ("bn_p1_polar", "pbc_epw_tc"),
        ("hf_h2o_c1", "tier2_bridge_rt"),
        ("lih_p1_chain", "tier2_bridge_rt"),
    )
    for mname, cname in cells:
        res = run_cell(mname, cname)
        assert res.status == "ok", f"{mname}/{cname} failed: {res.error}"
        assert res.metrics.get("converged") is True, f"{mname}/{cname} not converged"
        assert res.energy_ha is not None and np.isfinite(res.energy_ha)
        assert res.wall_s < 5.0, f"{mname}/{cname} too slow: {res.wall_s:.2f}s"
        assert res.peak_rss_mb > 0.0
        if cname == "mlip_aimd_pbe":
            assert int(res.metrics["dft_calls"]) >= 2
            assert int(res.metrics["mlip_calls"]) >= 1
            assert float(res.metrics["ace_force_net"]) < 1e-10
        if cname == "mlip_delta_xtb":
            assert float(res.metrics["ace_eval_ms"]) < 10.0
            assert float(res.metrics["ace_force_net"]) < 1e-10
        if cname == "pbc_anharm_sscha":
            assert float(res.metrics["fc3_asr_res"]) < 1e-10
            assert float(res.metrics["fc4_asr_res"]) < 1e-10
            assert float(res.metrics["kappa_xx_wmk"]) > 0.0
            assert float(res.metrics["sscha_omega_ratio"]) > 1.0
        if cname == "pbc_epw_tc":
            assert float(res.metrics["epw_lam"]) > 0.2
            assert float(res.metrics["tc_ad_k"]) > 10.0
            assert float(res.metrics["me_delta0_ha"]) > 0.0
            assert float(res.metrics["me_z0"]) > 1.0
        if cname == "tier2_bridge_rt":
            assert res.metrics["ptr_zero_copy"] is True
            assert float(res.metrics["frame_rt_err"]) < 1e-12
            assert float(res.metrics["lammps_openmm_err"]) < 1e-12
            assert float(res.metrics["phono_rt_err"]) < 1e-12
            assert float(res.metrics["ipi_rt_err"]) == 0.0
            assert float(res.metrics["plumed_fnet"]) < 1e-12
            assert float(res.metrics["wannier_rt_err"]) < 1e-12


def test_stress_amp_matrix() -> None:
    """Verify stress-amplification C1 molecules and large-basis TZVP/QZVP calculations."""
    import gdft
    import numpy as np

    from tests.matrix import CALCULATIONS, MOLECULES, run_cell

    assert len(MOLECULES) >= 166
    assert len(CALCULATIONS) >= 204
    mol_by_name = {m.name: m for m in MOLECULES}
    calc_by_name = {c.name: c for c in CALCULATIONS}

    tier_bounds = {
        "ibuprofen_c1": (20, 45),
        "binol_c1": (20, 45),
        "naproxen_c1": (20, 45),
        "co_porphyrin_c1": (20, 45),
        "erythromycin_frag_c1": (60, 200),
        "ala4_12h2o_c1": (60, 200),
        "pd_phosphane_c1": (60, 200),
        "water_24_etoh_c1": (60, 200),
        "ethanol_80_c1": (500, 1200),
    }
    for mname, (lo, hi) in tier_bounds.items():
        assert mname in mol_by_name, f"missing stress molecule: {mname}"
        spec = mol_by_name[mname]
        assert "c1_asym" in spec.tags
        assert lo <= spec.natm <= hi, f"{mname} natm={spec.natm} not in [{lo}, {hi}]"
        lines = [ln.strip() for ln in spec.atoms.strip().splitlines() if ln.strip()]
        coords = np.array(
            [[float(p) for p in ln.split()[1:4]] for ln in lines], dtype=np.float64
        )
        dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        np.fill_diagonal(dmat, np.inf)
        min_d = float(np.min(dmat))
        assert min_d >= 0.90, f"{mname} clash: min_dist={min_d:.3f} A"
        mol = gdft.M(
            atom=spec.atoms,
            basis="sto-3g" if spec.natm > 300 else spec.basis,
            ecp=spec.extra.get("ecp"),
            charge=spec.charge,
            spin=spec.spin,
            unit="Angstrom",
        )
        gp, _, _ = gdft.symm.detect_symm(mol, tol=0.15)
        assert gp == "C1", f"{mname} expected C1, got {gp}"

    for cname in ("sp_pbe_tzvp", "rijcosx_b3lyp_tzvp", "mp2_tzvp", "sp_pbe_qzvp"):
        assert cname in calc_by_name, f"missing stress calculation: {cname}"

    assert calc_by_name["sp_pbe_tzvp"].matches(mol_by_name["ibuprofen_c1"])
    assert calc_by_name["sp_pbe_tzvp"].matches(mol_by_name["binol_c1"])
    assert not calc_by_name["sp_pbe_tzvp"].matches(mol_by_name["ethanol_80_c1"])
    assert calc_by_name["rijcosx_b3lyp_tzvp"].matches(mol_by_name["c6h6"])
    assert calc_by_name["rijcosx_b3lyp_tzvp"].matches(mol_by_name["aspirin"])
    assert calc_by_name["mp2_tzvp"].matches(mol_by_name["c6h6"])
    assert calc_by_name["mp2_tzvp"].matches(mol_by_name["aspirin"])
    assert not calc_by_name["mp2_tzvp"].matches(mol_by_name["co_porphyrin_c1"])
    assert calc_by_name["sp_pbe_qzvp"].matches(mol_by_name["c6h6"])
    assert calc_by_name["sp_pbe_qzvp"].matches(mol_by_name["uracil"])
    assert calc_by_name["sp_pbe"].matches(mol_by_name["water_24_etoh_c1"])
    assert calc_by_name["rijcosx_b3lyp"].matches(mol_by_name["water_24_etoh_c1"])
    assert calc_by_name["gfn2_xtb"].matches(mol_by_name["ethanol_80_c1"])
    assert calc_by_name["pm7_sp"].matches(mol_by_name["ethanol_80_c1"])
    assert calc_by_name["qmmm_pbe_xtb"].matches(mol_by_name["ethanol_80_c1"])

    live_cells = (
        ("c6h6", "sp_pbe_tzvp"),
        ("ibuprofen_c1", "sp_pbe_tzvp"),
        ("c6h6", "rijcosx_b3lyp_tzvp"),
        ("c6h6", "mp2_tzvp"),
        ("c6h6", "sp_pbe_qzvp"),
        ("uracil", "sp_pbe_qzvp"),
        ("ethanol_80_c1", "gfn2_xtb"),
        ("ethanol_80_c1", "pm7_sp"),
    )
    for mname, cname in live_cells:
        res = run_cell(mname, cname)
        assert res.status == "ok", f"{mname}/{cname} failed: {res.error}"
        assert res.metrics.get("converged") is True, f"{mname}/{cname} not converged"
        assert res.energy_ha is not None and np.isfinite(res.energy_ha)
        assert res.peak_rss_mb > 0.0
        if cname in ("sp_pbe_tzvp", "rijcosx_b3lyp_tzvp", "mp2_tzvp", "sp_pbe_qzvp"):
            assert int(res.metrics["nao"]) > 200
        if cname == "mp2_tzvp":
            assert float(res.metrics["e_corr_ha"]) < -0.5


def test_c35_wide_matrix() -> None:
    """Verify wide-spectrum C1/P1 molecules and non-redundant cross-domain calculations."""
    import gdft
    import numpy as np

    from tests.matrix import CALCULATIONS, MOLECULES, run_cell

    assert len(MOLECULES) >= 175
    assert len(CALCULATIONS) >= 209
    mol_by_name = {m.name: m for m in MOLECULES}
    calc_by_name = {c.name: c for c in CALCULATIONS}

    new_mols = {
        "as_f_cl_br_c1": (4, 4),
        "au_cl_ph2me_c1": (9, 9),
        "twisted_c2h2fcl_c1": (6, 6),
        "imidazole_formic_c1": (14, 14),
        "s_2nitropropanal_c1": (12, 12),
        "aln_p1_polar": (4, 4),
        "li4h2_wire_c1": (6, 6),
        "bh_nh2_rad_c1": (5, 5),
        "ala6_24h2o_c1": (120, 200),
    }
    for mname, (lo, hi) in new_mols.items():
        assert mname in mol_by_name, f"missing wide-matrix molecule: {mname}"
        spec = mol_by_name[mname]
        assert "c1_asym" in spec.tags
        assert lo <= spec.natm <= hi, f"{mname} natm={spec.natm} not in [{lo}, {hi}]"
        lines = [ln.strip() for ln in spec.atoms.strip().splitlines() if ln.strip()]
        coords = np.array(
            [[float(p) for p in ln.split()[1:4]] for ln in lines], dtype=np.float64
        )
        dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        np.fill_diagonal(dmat, np.inf)
        min_d = float(np.min(dmat))
        assert min_d >= 0.90, f"{mname} clash: min_dist={min_d:.3f} A"
        if "pbc" in spec.tags:
            lat = np.asarray(spec.extra["a_bohr"], dtype=np.float64)
            assert lat.shape == (3, 3)
            assert abs(float(np.linalg.det(lat))) > 10.0
            assert np.max(np.abs(lat - np.diag(np.diag(lat)))) > 0.1
        else:
            mol = gdft.M(
                atom=spec.atoms,
                basis="sto-3g" if spec.natm > 100 else spec.basis,
                ecp=spec.extra.get("ecp"),
                charge=spec.charge,
                spin=spec.spin,
                unit="Angstrom",
            )
            gp, _, _ = gdft.symm.detect_symm(mol, tol=0.15)
            assert gp == "C1", f"{mname} expected C1, got {gp}"

    new_calcs = (
        "ccsd_aug_dz",
        "mp2_aug_dz",
        "rijcosx_pbe0_tzvp",
        "x2c_b3lyp_tzvp",
        "casscf_tzvp",
    )
    for cname in new_calcs:
        assert cname in calc_by_name, f"missing wide-matrix calculation: {cname}"

    assert calc_by_name["dcb_4c"].matches(mol_by_name["as_f_cl_br_c1"])
    assert calc_by_name["x2c_pce_prop"].matches(mol_by_name["as_f_cl_br_c1"])
    assert calc_by_name["x2c_b3lyp_tzvp"].matches(mol_by_name["as_f_cl_br_c1"])
    assert calc_by_name["x2c_b3lyp"].matches(mol_by_name["au_cl_ph2me_c1"])
    assert calc_by_name["casscf"].matches(mol_by_name["twisted_c2h2fcl_c1"])
    assert calc_by_name["xms_caspt2"].matches(mol_by_name["twisted_c2h2fcl_c1"])
    assert calc_by_name["casscf_tzvp"].matches(mol_by_name["twisted_c2h2fcl_c1"])
    assert calc_by_name["sapt0"].matches(mol_by_name["imidazole_formic_c1"])
    assert calc_by_name["almo_eda_pbe"].matches(mol_by_name["imidazole_formic_c1"])
    assert calc_by_name["qtaim_elf_nci"].matches(mol_by_name["imidazole_formic_c1"])
    assert calc_by_name["nlr_shg_pbe"].matches(mol_by_name["s_2nitropropanal_c1"])
    assert calc_by_name["nlr_ord_ecd_pbe"].matches(mol_by_name["s_2nitropropanal_c1"])
    assert calc_by_name["rttddft_pbe"].matches(mol_by_name["s_2nitropropanal_c1"])
    assert calc_by_name["pbc_wannier_mlwf"].matches(mol_by_name["aln_p1_polar"])
    assert calc_by_name["pbc_dftu_lr"].matches(mol_by_name["aln_p1_polar"])
    assert calc_by_name["pbc_ncmag_mae_dmi"].matches(mol_by_name["aln_p1_polar"])
    assert calc_by_name["pbc_gipaw_nmr_efg"].matches(mol_by_name["aln_p1_polar"])
    assert calc_by_name["negf_ballistic_iv"].matches(mol_by_name["li4h2_wire_c1"])
    assert calc_by_name["afqmc_rhf"].matches(mol_by_name["bh_nh2_rad_c1"])
    assert calc_by_name["dmc_fn"].matches(mol_by_name["bh_nh2_rad_c1"])
    assert calc_by_name["sp_pbe"].matches(mol_by_name["ala6_24h2o_c1"])
    assert calc_by_name["gfn2_xtb"].matches(mol_by_name["ala6_24h2o_c1"])
    assert calc_by_name["ccsd_aug_dz"].matches(mol_by_name["h2o2_skew_c1"])
    assert calc_by_name["mp2_aug_dz"].matches(mol_by_name["s_2nitropropanal_c1"])
    assert calc_by_name["rijcosx_pbe0_tzvp"].matches(mol_by_name["s_2nitropropanal_c1"])

    live_cells = (
        ("as_f_cl_br_c1", "dcb_4c"),
        ("as_f_cl_br_c1", "x2c_b3lyp_tzvp"),
        ("au_cl_ph2me_c1", "x2c_b3lyp"),
        ("twisted_c2h2fcl_c1", "casscf_tzvp"),
        ("imidazole_formic_c1", "sapt0"),
        ("imidazole_formic_c1", "almo_eda_pbe"),
        ("imidazole_formic_c1", "qtaim_elf_nci"),
        ("s_2nitropropanal_c1", "nlr_shg_pbe"),
        ("s_2nitropropanal_c1", "nlr_ord_ecd_pbe"),
        ("s_2nitropropanal_c1", "rttddft_pbe"),
        ("aln_p1_polar", "pbc_wannier_mlwf"),
        ("aln_p1_polar", "pbc_dftu_lr"),
        ("aln_p1_polar", "pbc_ncmag_mae_dmi"),
        ("aln_p1_polar", "pbc_gipaw_nmr_efg"),
        ("li4h2_wire_c1", "negf_ballistic_iv"),
        ("bh_nh2_rad_c1", "afqmc_rhf"),
        ("bh_nh2_rad_c1", "dmc_fn"),
        ("ala6_24h2o_c1", "gfn2_xtb"),
        ("h2o2_skew_c1", "ccsd_aug_dz"),
        ("s_fluorooxirane", "mp2_aug_dz"),
        ("c6h6", "rijcosx_pbe0_tzvp"),
    )
    for mname, cname in live_cells:
        res = run_cell(mname, cname)
        assert res.status == "ok", f"{mname}/{cname} failed: {res.error}"
        assert res.metrics.get("converged") is True, f"{mname}/{cname} not converged"
        assert res.energy_ha is not None and np.isfinite(res.energy_ha)
        assert res.peak_rss_mb > 0.0


def test_c36_wide_matrix() -> None:
    """Verify non-redundant C1/P1 molecules and wide-spectrum stress calculations."""
    import gdft
    import numpy as np

    from tests.matrix import CALCULATIONS, MOLECULES, run_cell

    assert len(MOLECULES) >= 184
    assert len(CALCULATIONS) >= 214
    mol_by_name = {m.name: m for m in MOLECULES}
    calc_by_name = {c.name: c for c in CALCULATIONS}

    new_mols = {
        "rh_cl_co_nh3_ph2me_c1": (15, 15),
        "ir_cl_co_nh3_ph3_c1": (12, 12),
        "chf_oh_rad_c1": (5, 5),
        "h2o_h2s_c1": (6, 6),
        "h2n_no_c1": (5, 5),
        "bp_p1_distorted": (4, 4),
        "h2s2_skew_c1": (4, 4),
        "ala5_30h2o_c1": (120, 180),
        "meoh_100_c1": (500, 800),
    }
    for mname, (lo, hi) in new_mols.items():
        assert mname in mol_by_name, f"missing wide-matrix molecule: {mname}"
        spec = mol_by_name[mname]
        assert "c1_asym" in spec.tags
        assert lo <= spec.natm <= hi, f"{mname} natm={spec.natm} not in [{lo}, {hi}]"
        lines = [ln.strip() for ln in spec.atoms.strip().splitlines() if ln.strip()]
        coords = np.array(
            [[float(p) for p in ln.split()[1:4]] for ln in lines], dtype=np.float64
        )
        dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        np.fill_diagonal(dmat, np.inf)
        min_d = float(np.min(dmat))
        assert min_d >= 0.90, f"{mname} clash: min_dist={min_d:.3f} A"
        if "pbc" in spec.tags:
            lat = np.asarray(spec.extra["a_bohr"], dtype=np.float64)
            assert lat.shape == (3, 3)
            assert abs(float(np.linalg.det(lat))) > 10.0
            assert np.max(np.abs(lat - np.diag(np.diag(lat)))) > 0.1
        else:
            mol = gdft.M(
                atom=spec.atoms,
                basis="sto-3g" if spec.natm > 100 else spec.basis,
                ecp=spec.extra.get("ecp"),
                charge=spec.charge,
                spin=spec.spin,
                unit="Angstrom",
            )
            gp, _, _ = gdft.symm.detect_symm(mol, tol=0.15)
            assert gp == "C1", f"{mname} expected C1, got {gp}"

    new_calcs = (
        "sp_b3lyp_tzvp",
        "ump2",
        "uccsd",
        "rijcosx_b3lyp_qzvp",
        "mp2_qzvp",
    )
    for cname in new_calcs:
        assert cname in calc_by_name, f"missing wide-matrix calculation: {cname}"

    assert calc_by_name["sp_b3lyp"].matches(mol_by_name["rh_cl_co_nh3_ph2me_c1"])
    assert calc_by_name["grad_b3lyp"].matches(mol_by_name["rh_cl_co_nh3_ph2me_c1"])
    assert calc_by_name["sp_b3lyp_tzvp"].matches(mol_by_name["rh_cl_co_nh3_ph2me_c1"])
    assert calc_by_name["sp_b3lyp"].matches(mol_by_name["ir_cl_co_nh3_ph3_c1"])
    assert calc_by_name["grad_b3lyp"].matches(mol_by_name["ir_cl_co_nh3_ph3_c1"])
    assert calc_by_name["sp_b3lyp_tzvp"].matches(mol_by_name["chf_oh_rad_c1"])
    assert calc_by_name["ump2"].matches(mol_by_name["chf_oh_rad_c1"])
    assert calc_by_name["uccsd"].matches(mol_by_name["chf_oh_rad_c1"])
    assert calc_by_name["sapt2p3"].matches(mol_by_name["h2o_h2s_c1"])
    assert calc_by_name["fsapt0"].matches(mol_by_name["h2o_h2s_c1"])
    assert calc_by_name["adc2"].matches(mol_by_name["h2n_no_c1"])
    assert calc_by_name["eom_ccsd"].matches(mol_by_name["h2n_no_c1"])
    assert calc_by_name["pbc_anharm_sscha"].matches(mol_by_name["bp_p1_distorted"])
    assert calc_by_name["pbc_epw_tc"].matches(mol_by_name["bp_p1_distorted"])
    assert calc_by_name["pbc_gipaw_nmr_efg"].matches(mol_by_name["bp_p1_distorted"])
    assert calc_by_name["rijcosx_b3lyp_qzvp"].matches(mol_by_name["h2o2_skew_c1"])
    assert calc_by_name["mp2_qzvp"].matches(mol_by_name["h2o2_skew_c1"])
    assert calc_by_name["rijcosx_b3lyp_qzvp"].matches(mol_by_name["h2s2_skew_c1"])
    assert calc_by_name["mp2_qzvp"].matches(mol_by_name["h2s2_skew_c1"])
    assert calc_by_name["rijcosx_b3lyp_qzvp"].matches(mol_by_name["s_fluorooxirane"])
    assert calc_by_name["mp2_qzvp"].matches(mol_by_name["s_fluorooxirane"])
    assert calc_by_name["sp_pbe"].matches(mol_by_name["ala5_30h2o_c1"])
    assert calc_by_name["gfn2_xtb"].matches(mol_by_name["ala5_30h2o_c1"])
    assert calc_by_name["gfn2_xtb"].matches(mol_by_name["meoh_100_c1"])
    assert calc_by_name["pm7_sp"].matches(mol_by_name["meoh_100_c1"])
    assert calc_by_name["qmmm_pbe_xtb"].matches(mol_by_name["meoh_100_c1"])

    live_cells = (
        ("rh_cl_co_nh3_ph2me_c1", "sp_b3lyp"),
        ("rh_cl_co_nh3_ph2me_c1", "grad_b3lyp"),
        ("ir_cl_co_nh3_ph3_c1", "sp_b3lyp"),
        ("ir_cl_co_nh3_ph3_c1", "grad_b3lyp"),
        ("chf_oh_rad_c1", "sp_b3lyp_tzvp"),
        ("chf_oh_rad_c1", "ump2"),
        ("chf_oh_rad_c1", "uccsd"),
        ("h2o_h2s_c1", "sapt2p3"),
        ("h2o_h2s_c1", "fsapt0"),
        ("h2n_no_c1", "adc2"),
        ("h2n_no_c1", "eom_ccsd"),
        ("bp_p1_distorted", "pbc_anharm_sscha"),
        ("bp_p1_distorted", "pbc_epw_tc"),
        ("bp_p1_distorted", "pbc_gipaw_nmr_efg"),
        ("h2o2_skew_c1", "rijcosx_b3lyp_qzvp"),
        ("h2o2_skew_c1", "mp2_qzvp"),
        ("h2s2_skew_c1", "rijcosx_b3lyp_qzvp"),
        ("h2s2_skew_c1", "mp2_qzvp"),
        ("ala5_30h2o_c1", "gfn2_xtb"),
        ("meoh_100_c1", "gfn2_xtb"),
        ("meoh_100_c1", "pm7_sp"),
        ("meoh_100_c1", "qmmm_pbe_xtb"),
    )
    for mname, cname in live_cells:
        res = run_cell(mname, cname)
        assert res.status == "ok", f"{mname}/{cname} failed: {res.error}"
        assert res.metrics.get("converged") is True, f"{mname}/{cname} not converged"
        assert res.energy_ha is not None and np.isfinite(res.energy_ha)
        assert res.peak_rss_mb > 0.0


def test_c37_wide_matrix() -> None:
    """Verify wide non-redundant C1/P1 expansion across excited, CC, solvation, MR, EPR/NMR, PBC, and multi-scale tiers."""
    import gdft
    import numpy as np
    from gdft.pbc.pw import ibz_reduce

    mol_by_name = {m.name: m for m in MOLECULES}
    calc_by_name = {c.name: c for c in CALCULATIONS}
    assert len(MOLECULES) >= 193
    assert len(CALCULATIONS) >= 219

    new_mols = (
        "chf_cho_rad_c1",
        "chfcl_oh_c1",
        "s_2_chloropropanoic_c1",
        "h2c_si_hf_c1",
        "chcl_nh2_rad_c1",
        "chf_cn_oh_c1",
        "alp_p1_distorted",
        "ala7_45h2o_c1",
        "acetonitrile_105_c1",
    )
    for mname in new_mols:
        assert mname in mol_by_name, f"missing wide-matrix molecule: {mname}"
        spec = mol_by_name[mname]
        assert "c1_asym" in spec.tags
        lines = [ln.strip() for ln in spec.atoms.strip().splitlines() if ln.strip()]
        coords = np.array(
            [[float(p) for p in ln.split()[1:4]] for ln in lines], dtype=np.float64
        )
        diff = coords[:, None, :] - coords[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))
        np.fill_diagonal(dist, np.inf)
        assert float(np.min(dist)) >= 0.90, f"{mname} clash: min_d={np.min(dist):.3f}"
        if "pbc" in spec.tags:
            lat = np.asarray(spec.extra["a_bohr"], dtype=np.float64)
            nsym, ibz_k, _, _ = ibz_reduce(lat, spec.extra["atoms_bohr"], (2, 2, 2))
            assert nsym == 1, f"{mname} expected P1 (nsym=1), got {nsym}"
            assert len(ibz_k) == 8
        else:
            mol = gdft.M(
                atom=spec.atoms,
                basis="sto-3g" if spec.natm > 100 else spec.basis,
                charge=spec.charge,
                spin=spec.spin,
                unit="Angstrom",
            )
            gp, _, _ = gdft.symm.detect_symm(mol, tol=0.15)
            assert gp == "C1", f"{mname} expected C1, got {gp}"

    assert 180 <= mol_by_name["ala7_45h2o_c1"].natm <= 250
    assert 600 <= mol_by_name["acetonitrile_105_c1"].natm <= 900

    new_calcs = (
        "td_uks_b3lyp",
        "cpcm_grad_b3lyp",
        "smd_sp_b3lyp",
        "epr_g_hyperfine",
        "nmr_pbe0",
    )
    for cname in new_calcs:
        assert cname in calc_by_name, f"missing wide-matrix calculation: {cname}"

    live_cells = (
        ("li4h2_wire_c1", "negf_ballistic_iv"),
        ("chf_cho_rad_c1", "td_uks_b3lyp"),
        ("chfcl_oh_c1", "dlpno_ccsdt"),
        ("chfcl_oh_c1", "ccsd_t"),
        ("s_2_chloropropanoic_c1", "cpcm_grad_b3lyp"),
        ("s_2_chloropropanoic_c1", "smd_sp_b3lyp"),
        ("h2c_si_hf_c1", "xms_caspt2"),
        ("h2c_si_hf_c1", "cas_dmrg"),
        ("chcl_nh2_rad_c1", "epr_g_hyperfine"),
        ("chf_cn_oh_c1", "nmr_pbe0"),
        ("alp_p1_distorted", "pbc_gw_bse"),
        ("alp_p1_distorted", "mlip_aimd_pbe"),
        ("ala7_45h2o_c1", "gfn2_xtb"),
        ("acetonitrile_105_c1", "gfn2_xtb"),
        ("acetonitrile_105_c1", "qmmm_pbe_xtb"),
    )
    for mname, cname in live_cells:
        assert calc_by_name[cname].matches(mol_by_name[mname]), (
            f"{mname}/{cname} mismatch"
        )
        res = run_cell(mname, cname)
        assert res.status == "ok", f"{mname}/{cname} failed: {res.error}"
        assert res.metrics.get("converged") is True, f"{mname}/{cname} not converged"
        assert res.energy_ha is not None and np.isfinite(res.energy_ha)
        assert res.peak_rss_mb > 0.0


def test_c38_wide_matrix() -> None:
    """Verify non-redundant C1/P1 expansion across proteins, TZVP/CC/ADC(2), heavy 5d, EDA, RT-TDDFT, and PBC."""
    import gdft
    import numpy as np
    from gdft.pbc.pw import ibz_reduce

    mol_by_name = {m.name: m for m in MOLECULES}
    calc_by_name = {c.name: c for c in CALCULATIONS}
    assert len(MOLECULES) >= 202
    assert len(CALCULATIONS) >= 224
    assert len(build_matrix()) >= 400

    new_mols = (
        "s_4_f_mandelate_et_c1",
        "chf_noh_c1",
        "ser_asp_motif_c1",
        "alpha_helix_14mer_c1",
        "solv_miniprotein_c1",
        "ir_br_co_nh3_ph3_c1",
        "hcooh_hf_dimer_c1",
        "s_2_fluoropropanal_c1",
        "lif_p1_distorted",
    )
    for mname in new_mols:
        assert mname in mol_by_name, f"missing wide-matrix molecule: {mname}"
        spec = mol_by_name[mname]
        assert "c1_asym" in spec.tags
        lines = [ln.strip() for ln in spec.atoms.strip().splitlines() if ln.strip()]
        coords = np.array(
            [[float(p) for p in ln.split()[1:4]] for ln in lines], dtype=np.float64
        )
        diff = coords[:, None, :] - coords[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))
        np.fill_diagonal(dist, np.inf)
        assert float(np.min(dist)) >= 0.90, f"{mname} clash: min_d={np.min(dist):.3f}"
        if "pbc" in spec.tags:
            lat = np.asarray(spec.extra["a_bohr"], dtype=np.float64)
            nsym, ibz_k, _, _ = ibz_reduce(lat, spec.extra["atoms_bohr"], (2, 2, 2))
            assert nsym == 1, f"{mname} expected P1 (nsym=1), got {nsym}"
            assert len(ibz_k) == 8
        else:
            mol = gdft.M(
                atom=spec.atoms,
                basis="sto-3g" if spec.natm > 100 else spec.basis,
                ecp=spec.extra.get("ecp"),
                charge=spec.charge,
                spin=spec.spin,
                unit="Angstrom",
            )
            gp, _, _ = gdft.symm.detect_symm(mol, tol=0.15)
            assert gp == "C1", f"{mname} expected C1, got {gp}"

    assert 80 <= mol_by_name["ser_asp_motif_c1"].natm <= 120
    assert 150 <= mol_by_name["alpha_helix_14mer_c1"].natm <= 220
    assert 500 <= mol_by_name["solv_miniprotein_c1"].natm <= 750

    new_calcs = (
        "sp_pbe0_tzvp",
        "grad_pbe0_tzvp",
        "rttddft_b3lyp",
        "adc2_tzvp",
        "pbc_pw_pbe_stress",
        "cpcm_pbe_d3bj",
        "qmmm_b3lyp_xtb",
    )
    for cname in new_calcs:
        assert cname in calc_by_name, f"missing wide-matrix calculation: {cname}"

    live_cells = (
        ("s_4_f_mandelate_et_c1", "sp_pbe0_tzvp"),
        ("s_4_f_mandelate_et_c1", "mp2_tzvp"),
        ("s_4_f_mandelate_et_c1", "cpcm_pbe_d3bj"),
        ("chf_noh_c1", "eom_ccsd"),
        ("chf_noh_c1", "adc2_tzvp"),
        ("s_2_fluoropropanal_c1", "grad_pbe0_tzvp"),
        ("s_2_fluoropropanal_c1", "rttddft_b3lyp"),
        ("s_2_fluoropropanal_c1", "nlr_shg_pbe"),
        ("ir_br_co_nh3_ph3_c1", "sp_genecp_5d_b3lyp"),
        ("hcooh_hf_dimer_c1", "sapt2p3"),
        ("hcooh_hf_dimer_c1", "almo_eda_pbe"),
        ("lif_p1_distorted", "pbc_pw_pbe_stress"),
        ("lif_p1_distorted", "pbc_gw_bse"),
        ("lif_p1_distorted", "mlip_aimd_pbe"),
        ("ser_asp_motif_c1", "gfn2_xtb"),
        ("alpha_helix_14mer_c1", "gfn2_xtb"),
        ("solv_miniprotein_c1", "gfn2_xtb"),
        ("solv_miniprotein_c1", "qmmm_pbe_xtb"),
        ("solv_miniprotein_c1", "qmmm_b3lyp_xtb"),
        ("l_tryptophan", "cpcm_pbe_d3bj"),
    )
    for mname, cname in live_cells:
        assert calc_by_name[cname].matches(mol_by_name[mname]), (
            f"{mname}/{cname} mismatch"
        )
        res = run_cell(mname, cname)
        assert res.status == "ok", f"{mname}/{cname} failed: {res.error}"
        assert res.metrics.get("converged") is True, f"{mname}/{cname} not converged"
        assert res.energy_ha is not None and np.isfinite(res.energy_ha)
        assert res.peak_rss_mb > 0.0


def test_scale_canonical_matrix() -> None:
    """Verify production-grade C1/P1 scale-up, giant proteins, and canonical lowercase strings."""
    import re

    import numpy as np
    from gdft.pbc.pw import ibz_reduce

    mol_by_name = {m.name: m for m in MOLECULES}
    calc_by_name = {c.name: c for c in CALCULATIONS}

    required_mols = (
        "s_2_f_3_mefuran_c1",
        "s_2_f_butyl_rad_c1",
        "s_2_f_butanol_c1",
        "l_ala_val_dipep_c1",
        "s_2_f_ethanol_c1",
        "si16_p1_supercell",
        "lif16_p1_supercell",
        "alp16_p1_supercell",
        "si32_p1_supercell",
        "mg_kinase_solv_c1",
        "helix_bundle_310_c1",
        "prot_ligand_460_c1",
        "solv_crambin_c1",
        "solv_ubiquitin_c1",
        "solv_bpti_2k_c1",
        "s_2_ph_propanoic_c1",
    )
    for nm in required_mols:
        assert nm in mol_by_name, f"missing scaled-up molecule: {nm}"
        assert "c1_asym" in mol_by_name[nm].tags

    assert mol_by_name["solv_crambin_c1"].natm >= 1000
    assert mol_by_name["solv_bpti_2k_c1"].natm >= 2000
    assert "afqmc_prod" in calc_by_name
    assert "qmmm_b3lyp_tzvp_xtb" in calc_by_name

    for pbc_nm in (
        "si16_p1_supercell",
        "lif16_p1_supercell",
        "alp16_p1_supercell",
        "si32_p1_supercell",
    ):
        sp = mol_by_name[pbc_nm]
        lat = np.asarray(sp.extra["a_bohr"], dtype=np.float64)
        nsym, _, _, _ = ibz_reduce(lat, sp.extra["atoms_bohr"], (1, 1, 1))
        assert nsym == 1, f"{pbc_nm} must be strictly P1 (nsym={nsym})"

    pairs = {(c.mol.name, c.calc.name) for c in build_matrix()}
    for pair in (
        ("s_2_f_3_mefuran_c1", "eom_ccsd"),
        ("s_2_f_butyl_rad_c1", "uccsd"),
        ("s_2_f_butanol_c1", "ccsd_t"),
        ("l_ala_val_dipep_c1", "dlpno_ccsdt"),
        ("ibuprofen_c1", "mp2_tzvp"),
        ("s_2_f_ethanol_c1", "afqmc_prod"),
        ("si16_p1_supercell", "pbc_pw_pbe_stress"),
        ("lif16_p1_supercell", "pbc_pw_pbe_stress"),
        ("alp16_p1_supercell", "pbc_gw_bse"),
        ("si32_p1_supercell", "pbc_pw_pbe_stress"),
        ("coronene", "sp_pbe_tzvp"),
        ("s_2_fluoropropanal_c1", "rijcosx_b3lyp_qzvp"),
        ("mg_kinase_solv_c1", "qmmm_b3lyp_tzvp_xtb"),
        ("helix_bundle_310_c1", "qmmm_b3lyp_tzvp_xtb"),
        ("solv_crambin_c1", "qmmm_b3lyp_xtb"),
        ("solv_bpti_2k_c1", "gfn2_xtb"),
        ("solv_bpti_2k_c1", "qmmm_pbe_xtb"),
        ("s_2_ph_propanoic_c1", "opt_freq_b3lyp"),
    ):
        assert pair in pairs, f"missing scaled-up matrix cell: {pair}"

    root = Path(__file__).resolve().parents[2]
    calc_src = (root / "tests" / "matrix" / "calculations.py").read_text()
    arg_re = re.compile(r'(?:method|xc|basis|solvent)=["\x27]([^"\x27]+)["\x27]')
    bad_args = [
        m.group(0)
        for m in arg_re.finditer(calc_src)
        if m.group(1) != m.group(1).lower()
    ]
    assert not bad_args, f"non-lowercase canonical args in calculations.py: {bad_args}"


def test_basis_diversity() -> None:
    """Verify broad canonical lowercase basis-set diversity across matrix and examples."""
    import re

    mol_bases = {m.basis for m in MOLECULES}
    assert len(mol_bases) >= 25, (
        f"expected >=25 distinct matrix bases, got {len(mol_bases)}"
    )
    assert all(b == b.lower() for b in mol_bases), "non-lowercase basis in MOLECULES"
    required = {
        "def2-svp",
        "def2-svpd",
        "def2-tzvp",
        "def2-tzvpp",
        "def2-tzvpd",
        "def2-qzvp",
        "cc-pvdz",
        "cc-pvtz",
        "aug-cc-pvdz",
        "aug-cc-pvtz",
        "6-31g*",
        "6-31+g**",
        "6-311g**",
        "6-311++g**",
        "dgdzvp",
        "epr-ii",
        "epr-iii",
        "lanl2dz",
        "sdd",
    }
    missing = required - mol_bases
    assert not missing, (
        f"missing required basis families in MOLECULES: {sorted(missing)}"
    )

    ex_dir = Path(__file__).resolve().parents[2] / "examples"
    pat = re.compile(r'basis\s*=\s*["\']([^"\']+)["\']')
    ex_bases: set[str] = set()
    for path in sorted(ex_dir.glob("*.py")):
        for match in pat.findall(path.read_text(encoding="utf-8")):
            ex_bases.add(match)
    assert len(ex_bases) >= 18, (
        f"expected >=18 distinct example bases, got {len(ex_bases)}"
    )
    assert all(b == b.lower() for b in ex_bases), "non-lowercase basis in examples"


def test_td_ris_matrix() -> None:
    """Verify TDA-ris and TDDFT-ris calculations on organic chromophores."""
    import numpy as np

    mol_by_name = {m.name: m for m in MOLECULES}
    calc_by_name = {c.name: c for c in CALCULATIONS}
    for cname in ("tda_ris_b3lyp", "tddft_ris_b3lyp"):
        assert cname in calc_by_name, f"missing calculation: {cname}"
        for mname in ("l_tryptophan", "caffeine", "azulene", "p_nitroaniline"):
            assert calc_by_name[cname].matches(mol_by_name[mname]), (
                f"{cname} does not match {mname}"
            )

    for cname in ("tda_ris_b3lyp", "tddft_ris_b3lyp"):
        res = run_cell("p_nitroaniline", cname)
        assert res.status == "ok", f"p_nitroaniline/{cname} failed: {res.error}"
        assert res.metrics.get("converged") is True, (
            f"p_nitroaniline/{cname} not converged"
        )
        exc0 = res.metrics.get("exc_ev_0")
        assert exc0 is not None and np.isfinite(exc0) and exc0 > 0.0


def test_veff_loop_cpcm_acn() -> None:
    """Verify persistent fock_op veff loop and acetonitrile CPCM chelate registration."""
    mol_by_name = {m.name for m in MOLECULES}
    calc_by_name = {c.name: c for c in CALCULATIONS}
    mol_map = {m.name: m for m in MOLECULES}
    for cname in (
        "veff_loop_b3lyp",
        "veff_loop_pbe0",
        "veff_loop_wb97xd",
        "veff_loop_m062x",
        "veff_loop_pbe",
        "cpcm_acn_b3lyp",
    ):
        assert cname in calc_by_name, f"missing calculation: {cname}"
        assert calc_by_name[cname].pyscf_fn is not None

    expected_pairs = (
        ("bf2_diket_nh2_no2_0_c1", "veff_loop_b3lyp"),
        ("malonaldehyde", "veff_loop_b3lyp"),
        ("bf2_diket_ome_cn_45_c1", "veff_loop_pbe0"),
        ("uracil", "veff_loop_pbe0"),
        ("bf2_diket_nh2_cn_45_c1", "veff_loop_wb97xd"),
        ("glycine_zwit", "veff_loop_wb97xd"),
        ("bf2_diket_h_no2_90_c1", "veff_loop_m062x"),
        ("phosphorine", "veff_loop_m062x"),
        ("bf2_diket_ome_h_90_c1", "veff_loop_pbe"),
        ("c6h6", "veff_loop_pbe"),
        ("bf2_diket_nh2_no2_0_c1", "cpcm_acn_b3lyp"),
        ("bf2_diket_ome_cn_45_c1", "cpcm_acn_b3lyp"),
        ("bf2_diket_nh2_cn_45_c1", "cpcm_acn_b3lyp"),
        ("bf2_diket_h_no2_90_c1", "cpcm_acn_b3lyp"),
        ("bf2_diket_ome_h_90_c1", "cpcm_acn_b3lyp"),
    )
    for mname, cname in expected_pairs:
        assert mname in mol_by_name, f"missing molecule: {mname}"
        assert calc_by_name[cname].matches(mol_map[mname]), (
            f"{cname} does not match {mname}"
        )

    for mname, cname in (
        ("malonaldehyde", "veff_loop_b3lyp"),
        ("uracil", "veff_loop_pbe0"),
        ("glycine_zwit", "veff_loop_wb97xd"),
        ("phosphorine", "veff_loop_m062x"),
        ("c6h6", "veff_loop_pbe"),
    ):
        res = run_cell(mname, cname, basis_override="sto-3g")
        assert res.status == "ok", f"{mname}/{cname} failed: {res.error}"
        assert res.metrics.get("converged") is True
        assert float(res.metrics.get("veff_err_ha", 1.0)) < 1e-6
        assert float(res.metrics.get("ecoul_err_ha", 1.0)) < 1e-6
        assert res.metrics.get("n_evals") == 4

    res_acn = run_cell(
        "bf2_diket_nh2_no2_0_c1", "cpcm_acn_b3lyp", basis_override="sto-3g"
    )
    assert res_acn.status == "ok", f"cpcm_acn_b3lyp failed: {res_acn.error}"
    assert res_acn.metrics.get("converged") is True
    assert res_acn.energy_ha is not None
