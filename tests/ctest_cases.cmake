# Deterministic per-case CTest registration for heavy test binaries.
# Wire into CMakeLists.txt via: include("${CMAKE_CURRENT_SOURCE_DIR}/tests/ctest_cases.cmake")

set(_gdft_case_env "OMP_NUM_THREADS=1;VECLIB_MAXIMUM_THREADS=1")

if(TARGET test_cli)
    foreach(_c IN ITEMS
        t_cli_bnr
        t_cli_err
        t_bas_mat
        t_xc_mat
        t_row2_mol
        t_spin_ions
        t_scf_stress
        t_nddo_wide
        t_posthf_opt
        t_solv_prop
        t_cli_gaps
        t_cli_closure
        t_cli_edge
        t_cli_caps
        t_cli_cov_ext
        t_cli_cp
    )
        add_test(NAME "test_cli::${_c}" COMMAND test_cli --filter "${_c}")
        set_tests_properties("test_cli::${_c}" PROPERTIES ENVIRONMENT "${_gdft_case_env}" LABELS "per_case")
    endforeach()
endif()

if(TARGET test_drv_mp2)
    foreach(_c IN ITEMS
        t_drv_mp2_grad
        t_drv_mp2_fc
        t_drv_mp2_hess_fd
    )
        add_test(NAME "test_drv_mp2::${_c}" COMMAND test_drv_mp2 --filter "${_c}")
        set_tests_properties("test_drv_mp2::${_c}" PROPERTIES ENVIRONMENT "${_gdft_case_env}" LABELS "per_case")
    endforeach()
endif()

if(TARGET test_drv_hess)
    foreach(_c IN ITEMS
        t_drv_hess
        t_drv_hess_suite
        t_drv_analytic_derivs
    )
        add_test(NAME "test_drv_hess::${_c}" COMMAND test_drv_hess --filter "${_c}")
        set_tests_properties("test_drv_hess::${_c}" PROPERTIES ENVIRONMENT "${_gdft_case_env}" LABELS "per_case")
    endforeach()
endif()

if(TARGET test_mol)
    foreach(_c IN ITEMS
        water_sp_hf
        water_sp_svwn
        water_sp_pbe
        water_sp_b3lyp
        water_sp_pbe0
        water_sp_pbe_631gss
        water_sp_b3lyp_631gss
        water_force_pbe
        water_force_b3lyp
        water_td_tda_b3lyp
        water_td_rpa_b3lyp
        ammonium_sp_b3lyp
        ammonium_force_pbe0
        water_opt_b3lyp
        dimer_opt_pbe0
        water_freq_b3lyp
        water_pcm_b3lyp
        water_pcm_td_b3lyp
        water_pcm_freq_b3lyp
        water_pcm_bondi_b3lyp
        water_pcm_a0_b3lyp
        water_pcm_nsph_b3lyp
        water_pcm_noH_b3lyp
        water_pcm_extra_b3lyp
        water_pcm_iswig_b3lyp
        water_smd_b3lyp
        water_smd_rsolv08_b3lyp
        water_pcm_rmin20_b3lyp
        water_pcm_epsinf3_b3lyp
        water_pcm_noneq_b3lyp
        ca2_gas_b3lyp
        ca2_pcm_water_b3lyp
        al3_gas_b3lyp
        al3_pcm_water_b3lyp
        water_pcm_eps05_b3lyp
        water_pcm_eps20_b3lyp
        water_pcm_eps40_b3lyp
        water_pcm_hexane_b3lyp
        ch4_smd_b3lyp
        benzene_smd_b3lyp
        water_pcm_scale10_b3lyp
        water_pcm_scale12_b3lyp
        water_pcm_scale13_b3lyp
        water_td_force_b3lyp
        water_fc_td_b3lyp
        formaldehyde_pcm_opt_b3lyp
        formaldehyde_td_opt_b3lyp
        water_sp_blyp
        water_sp_bp86
        water_sp_tpss
        water_sp_m062x
        water_sp_cam_b3lyp
        water_force_cam_b3lyp
        water_sp_wb97xd
        water_force_wb97xd
        water_sp_b3lyp_gd3
        water_sp_pbe_gd3bj
        water_force_pbe_gd3bj
        water_sp_mp2
        water_sp_ccsd
        water_sp_b2plyp
        water_sp_casscf
        ammonium_sp_rohf
        water_sp_x2c
        water_sp_dkh2
        water_sp_pm7
        water_sp_pm6
        water_stab_hf
        water_nbo_hf
        ch4_sp_b3lyp
        nh3_sp_pbe0
        c2h4_sp_wb97xd
        c2h4_force_pbe_gd3bj
        co_sp_cam_b3lyp
        hcn_sp_mp2
        hcn_sp_b2plyp
        ch3_sp_uhf_epr
        o2_sp_rohf
        nh3_nbo_hf
        water_charge_hf
        h2_bomd_hf
        h2_admp_hf
        h2_pbc_gamma
        water_force_pm7
        water_opt_pm7
        water_freq_pm7
        ch4_sp_pm7
        nh3_sp_pm7
        c2h4_sp_pm7
        co_sp_pm7
        hcn_sp_pm7
        methanol_opt_pm7
        formaldehyde_force_pm7
        benzene_sp_pm7
        thiophene_sp_pm7
        alanine_sp_pm7
        water_sp_am1
        water_sp_mndo
        water_sp_pm3
        water_sp_zindo
        water_sp_dftb
        water_sp_mp3
        water_sp_mp4
        water_sp_cisd
        water_sp_qcisdt
        water_sp_eomccsd
        water_chelpg_hf
        water_chelpg_b3lyp
        water_cosmors_b3lyp
    )
        add_test(NAME "test_mol::${_c}" COMMAND test_mol --filter "${_c}" --threads 1)
        set_tests_properties("test_mol::${_c}" PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" ENVIRONMENT "${_gdft_case_env}" LABELS "per_case")
    endforeach()
endif()
