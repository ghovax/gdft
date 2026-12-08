"""Unit tests for the automated Molecule x Calculation matrix engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gdft

from matrix import (
    CALCULATIONS,
    MOLECULES,
    CalcSpec,
    MoleculeSpec,
    RunnerConfig,
    build_matrix,
    default_threads,
    default_workers,
    git_tag,
    host_id,
    hotspots,
    load_pyscf_refs,
    load_results,
    record_pyscf_refs,
    run_cell,
    run_matrix,
    select_calcs,
    select_molecules,
)
from matrix.__main__ import build_parser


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
    args = parser.parse_args(["--out", "/tmp/gdft_matrix_test"])
    assert args.out == Path("/tmp/gdft_matrix_test")


def test_stream_saves_traces(tmp_path: Path, capsys: object) -> None:
    cells = build_matrix(
        select_molecules(["h2"]), select_calcs(["sp_pbe"]), order="row"
    )
    out_dir = tmp_path / "stream_out"
    results = run_matrix(
        cells, RunnerConfig(out_dir=out_dir, workers=1, timeout_s=30.0, basis="sto-3g")
    )
    assert len(results) == 1
    assert results[0].status == "ok"
    assert results[0].trace_file == "traces/h2__sp_pbe.json"
    assert (out_dir / "traces" / "h2__sp_pbe.json").exists()
    assert (out_dir / "results.jsonl").exists()
    assert len(results[0].spans) > 0
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]  # type: ignore[attr-defined]
    assert len(lines) == 1
    assert json.loads(lines[0])["molecule"] == "h2"


def test_bucket_runner_jsonl(tmp_path: Path) -> None:
    mols = select_molecules(["h2", "h2o"])
    calcs = select_calcs(["sp_pbe"])
    cells = build_matrix(mols, calcs, order="row")

    out_dir = tmp_path / "run1"
    cfg = RunnerConfig(
        out_dir=out_dir,
        workers=2,
        timeout_s=30.0,
        threads_per_worker=1,
        basis="sto-3g",
        quiet=True,
    )
    results = run_matrix(cells, cfg)

    assert len(results) == 2
    assert all(r.status == "ok" for r in results)
    assert all(len(r.spans) > 0 for r in results)

    assert sorted(p.name for p in out_dir.iterdir()) == ["results.jsonl", "traces"]
    for cell in cells:
        assert (out_dir / "traces" / f"{cell.cell_id}.json").exists()

    records = load_results(out_dir)
    assert len(records) == 2
    assert len(hotspots(records)) > 0


def test_worker_timeout(tmp_path: Path) -> None:
    mols = select_molecules(["h2"])
    calcs = select_calcs(["ccsd_t"])
    cells = build_matrix(mols, calcs, order="row")
    out_dir = tmp_path / "timeout_run"
    cfg = RunnerConfig(
        out_dir=out_dir,
        workers=1,
        timeout_s=0.001,
        threads_per_worker=1,
        basis="sto-3g",
        quiet=True,
        user_set_timeout=True,
    )
    results = run_matrix(cells, cfg)
    assert len(results) == 1
    assert results[0].status == "timeout"
    rows = load_results(out_dir)
    assert len(rows) == 1
    assert rows[0]["status"] == "timeout"


def test_git_tag_format() -> None:
    tag = git_tag()
    assert len(tag) >= 7
    assert tag != "unknown"


def test_pyscf_ref_baked_in(tmp_path: Path) -> None:
    assert host_id()
    refs = load_pyscf_refs()
    assert "h2__sto-3g__sp_pbe" in refs
    assert "h2__sto-3g__sp_pbe" in load_pyscf_refs(host="epyc-7443")
    cells = build_matrix(
        select_molecules(["h2"]), select_calcs(["sp_pbe"]), order="row"
    )
    results = run_matrix(
        cells,
        RunnerConfig(
            out_dir=tmp_path / "ref_run",
            workers=1,
            timeout_s=30.0,
            basis="sto-3g",
            quiet=True,
        ),
    )
    r = results[0]
    assert r.status == "ok"
    assert r.ref_energy_ha is not None
    assert r.ref_wall_s is not None and r.ref_wall_s > 0.0
    assert r.err_ha is not None and r.err_ha < 1e-4
    assert r.speedup is not None and r.speedup > 0.0


def test_default_threading() -> None:
    w = default_workers()
    t = default_threads(w)
    assert w >= 1 and t >= 1
    cfg = RunnerConfig(out_dir=Path("/tmp/unused"))
    assert cfg.threads_per_worker >= 1


def test_record_pyscf_refs(tmp_path: Path) -> None:
    ref_file = tmp_path / "pyscf_refs.json"
    cells = build_matrix(
        select_molecules(["h2"]), select_calcs(["sp_pbe"]), order="row"
    )
    refs = record_pyscf_refs(
        cells, basis="sto-3g", threads=1, out_path=ref_file, merge=False
    )
    assert "h2__sto-3g__sp_pbe" in refs
    assert refs["h2__sto-3g__sp_pbe"]["wall_s"] > 0.0
    ext = build_matrix(
        select_molecules(["h2"]), select_calcs(["sp_b3lyp"]), order="row"
    )
    refs2 = record_pyscf_refs(
        ext, basis="sto-3g", threads=1, out_path=ref_file, merge=True
    )
    assert "h2__sto-3g__sp_pbe" in refs2
    assert "h2__sto-3g__sp_b3lyp" in refs2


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


def test_expanded_calculations_and_oracles() -> None:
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


def test_in_memory_new_cell_and_oracle() -> None:
    res = run_cell("h2", "sp_pbe0", basis_override="sto-3g")
    assert res.status == "ok"
    assert res.energy_ha is not None
    res_dip = run_cell("h2o", "dipole_b3lyp", basis_override="sto-3g")
    assert res_dip.status == "ok"
    assert res_dip.metrics.get("dip_debye", 0.0) > 1.0


def test_cycle2_pyscf_oracles_registered() -> None:
    """All derived-quantity PySCF oracles (NMR, polar, PCM grad/freq, MP2 freq, ASE opt) are wired."""
    from matrix.calculations import CALCULATIONS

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
