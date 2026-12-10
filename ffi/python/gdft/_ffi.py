"""Auto-generated ctypes FFI bindings for libgdft and libgdft_g16. Do not edit by hand."""
from __future__ import annotations
import ctypes
import os
import pathlib as P
import sys

def _load_libs():
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    pkg = P.Path(__file__).resolve().parent
    if not os.environ.get("GDFT_BASIS_DIR"):
        for cand_b in (pkg / "basis", pkg.parents[2] / "basis" if len(pkg.parents) > 2 else pkg / "basis"):
            if cand_b.is_dir():
                os.environ["GDFT_BASIS_DIR"] = str(cand_b)
                break
    dirs = []
    env_dir = os.environ.get("GDFT_LIB_DIR")
    if env_dir:
        dirs.append(P.Path(env_dir))
    dirs.extend([pkg / "_libs", pkg])
    if len(pkg.parents) > 2:
        dirs.append(pkg.parents[2] / "build")
    bdir = None
    for d in dirs:
        if (d / f"libgdft{ext}").exists():
            bdir = d
            break
    if bdir is None:
        raise OSError(f"libgdft{ext} not found in {[str(d) for d in dirs]}")
    lib_gdft = ctypes.CDLL(str(bdir / f"libgdft{ext}"))
    lib_g16_path = bdir / f"libgdft_g16{ext}"
    lib_g16 = ctypes.CDLL(str(lib_g16_path)) if lib_g16_path.exists() else None
    return lib_gdft, lib_g16

LIB_GDFT, LIB_G16 = _load_libs()

ROW_MAJOR = 101
NO_TRANS = 111
TRANS = 112
UPPER = 121
LOWER = 122
NON_UNIT = 131
SIDE_LEFT = 141
SIDE_RIGHT = 142
GDFT_CK_VERSION = 1
GDFT_CK_NAME = 32
GDFT_CK_TITLE = 256
GDFT_CK_OK = 0
GDFT_CK_EOPEN = 1
GDFT_CK_EMAGIC = 2
GDFT_CK_EVERSION = 3
GDFT_CK_ECORRUPT = 4
GDFT_CK_EWRITE = 5
GDFT_CK_ENOMEM = 6
GDFT_MEXPR_OPS = 48
MEX_CONST = 1
MEX_PRIM = 2
MEX_REF = 3
MEX_ADD = 4
MEX_SUB = 5
MEX_MUL = 6
MEX_DIV = 7
MEX_POW = 8
MEX_NEG = 9
MEX_SQRT = 10
MEX_SIN = 11
MEX_COS = 12
MEX_EXP = 13
MEX_LOG = 14
MEX_ABS = 15
GDFT_XC_LDA = 1
GDFT_XC_GGA = 2
GDFT_XC_MGGA = 3
GDFT_XC_SLATER = 4
GDFT_XC_PW92 = 5
GDFT_XC_PBE_X = 6
GDFT_XC_PBE_C = 7
GDFT_XC_CUSTOM = 8
GDFT_XC_B3LYP = 9
GDFT_SINGLET = 0
GDFT_TRIPLET = 1
GDFT_BOTH = 2
GDFT_SP = 0
GDFT_FORCE = 1
GDFT_TDA = 2
GDFT_RPA = 3
GDFT_FREQ = 4
GDFT_STAB = 5
GDFT_STAB_OPT = 6
GDFT_POLAR = 7
GDFT_ST_GRID = 0
GDFT_ST_SETUP = 1
GDFT_ST_JK = 2
GDFT_ST_XC = 3
GDFT_ST_LINALG = 4
GDFT_ST_GRAD1 = 5
GDFT_ST_GRAD2 = 6
GDFT_ST_GRADXC = 7
GDFT_ST_TD = 8
GDFT_ST_COUNT = 9
GDFT_PROP_NMR = 1
GDFT_PROP_EPR = 2
GDFT_PROP_VCD = 4
GDFT_PROP_ROA = 8
GDFT_PROP_NBO = 16
GDFT_PROP_CHELPG = 32
GDFT_PROP_MK = 64
GDFT_PROP_HIRSH = 128
GDFT_PROP_CM5 = 256
GDFT_PROP_AIM = 512
GDFT_PROP_DIEL = 1024
GDFT_PROP_BOYS = 2048
GDFT_IC_BOND = 0
GDFT_IC_ANGLE = 1
GDFT_IC_LIN = 2
GDFT_IC_TORS = 3
GDFT_IC_CART = 4
GDFT_SOLV_RADII_UFF = 0
GDFT_SOLV_RADII_BONDI = 1
GDFT_SOLV_RADII_SMD = 2
GDFT_DDH_NONE = 0
GDFT_DDH_SVWN = 1
GDFT_DDH_BLYP = 2
GDFT_DDH_DS_SVWN = 3
GDFT_DDH_DS_EX_VWN = 4
GDFT_DDH_DS_EX_LYP = 5
GDFT_DDH_DDFT_VWN = 6
GDFT_SOC_BP1E = 0
GDFT_SOC_ZEFF = 1
GDFT_SOC_SOMF = 2
GDFT_GBS_MAXCTR = 128
GDFT_GBS_MAXPRIM = 64
GDFT_GBS_MAXTERM = 128
GDFT_GBS_MAXECPL = 6
GDFT_GPU_BACKEND_AUTO = 0
GDFT_GPU_BACKEND_NONE = 1
GDFT_GPU_BACKEND_METAL = 2
GDFT_GPU_BACKEND_CUDA = 3
GDFT_GPU_BACKEND_HIP = 4
GDFT_GPU_BACKEND_WEBGPU = 5
GDFT_GPU_OK = 0
GDFT_GPU_UNAVAILABLE = 1
GDFT_GPU_OOM = 2
GDFT_GPU_INVALID = 3
GDFT_GPU_BACKEND_ERR = 4
GDFT_GPU_AUX_JKFIT = 0
GDFT_GPU_AUX_RIFIT = 1
GDFT_GPU_OP_SGEMM = 0
GDFT_GPU_OP_SSYRK = 1
GDFT_GPU_OP_SGEMM_BATCHED = 2
GDFT_GPU_OP_VMATH = 3
GDFT_GPU_OP_PACK = 4
GDFT_GPU_OP_DF_J = 5
GDFT_GPU_OP_DF_K = 6
GDFT_GPU_OP_MP2_E2 = 7
GDFT_GPU_OP_XC_RHO = 8
GDFT_GPU_OP_XC_VXC = 9
GDFT_GPU_OP_DF_TK = 10
GDFT_GPU_OP_MP2_PDM = 11
GDFT_GPU_OP_CPHF = 12
GDFT_GPU_OP_TD_APPLY = 13
GDFT_GPU_OP_COUNT = 14
GDFT_NLR_LEN = 0
GDFT_NLR_VEL = 1
GDFT_NLR_MODVEL = 2
GDFT_SCRF_DDCOSMO = 6
GDFT_SCRF_DDPCM = 7
GDFT_PG_ABEL = 8
GDFT_SAPT0 = 0
GDFT_SAPT2P3 = 1
GDFT_TRC_NARG = 3
GDFT_TRC_SPAN = 0
GDFT_TRC_COUNT = 1
GDFT_MEM_ARENA = 0
GDFT_MEM_SCR = 1
GDFT_MEM_BIG = 2
GDFT_MEM_KINDS = 3
GDFT_DCB_COULOMB = 0
GDFT_DCB_GAUNT = 1
GDFT_DCB_BREIT = 2
GDFT_CP_NCP = 0
GDFT_CP_BCP = 1
GDFT_CP_RCP = 2
GDFT_CP_CCP = 3
GDFT_RT_MAGNUS2 = 0
GDFT_RT_ETRS = 1
GDFT_FIELD_DELTA = 0
GDFT_FIELD_GAUSS = 1
GDFT_FIELD_CW = 2
GDFT_WANN_MAX_NB = 26
GDFT_WANN_GAUGE_PERIODIC = 0
GDFT_WANN_GAUGE_LATTICE = 1
GDFT_NEGF_LEAD_RIGHT = 0
GDFT_NEGF_LEAD_LEFT = 1
GDFT_GIPAW_SCAT_XRAY = 0
GDFT_GIPAW_SCAT_NEUTRON = 1
GDFT_DFTU_DC_FLL = 0
GDFT_DFTU_DC_AMF = 1
GDFT_NCMAG_SPIRAL_SCF = 0
GDFT_NCMAG_SPIRAL_FORCE_N = 1
GDFT_NCMAG_SPIRAL_FORCE_MU = 2
GDFT_ANHARM_SMEAR_LORENTZ = 0
GDFT_ANHARM_SMEAR_GAUSS = 1
GDFT_BRIDGE_UNIT_AU = 0
GDFT_BRIDGE_UNIT_LAMMPS = 1
GDFT_BRIDGE_UNIT_OPENMM = 2
GDFT_BRIDGE_UNIT_PHONO3PY = 3
GDFT_BRIDGE_UNIT_IPI = 4
GDFT_BRIDGE_UNIT_PLUMED = 5
GDFT_BRIDGE_IPI_POSDATA = 0
GDFT_BRIDGE_IPI_FORCEREADY = 1
GDFT_BRIDGE_CV_DIST = 0
GDFT_BRIDGE_CV_ANGLE = 1
GDFT_BRIDGE_CV_COORD = 2
GDFT_VIB_ABS = 0
GDFT_VIB_EMI = 1
GDFT_VIB_ECD = 2
GDFT_VIB_CPL = 3
GDFT_NEO_BAS_PB4D = 0
GDFT_NEO_BAS_PB4S = 1
GDFT_REV_ADVANCE = 0
GDFT_REV_TAKE_CKPT = 1
GDFT_REV_RESTORE_CKPT = 2
GDFT_REV_FIRST_TURN = 3
GDFT_REV_YOU_TURN = 4
GDFT_REV_TERMINATE = 5
GDFT_OK = 0
GDFT_ERR_NULL = 1
GDFT_ERR_GEOM_EMPTY = 2
GDFT_ERR_GEOM_NONFINITE = 3
GDFT_ERR_GEOM_OVERLAP = 4
GDFT_ERR_ATOM_Z = 5
GDFT_ERR_CHARGE_SPIN = 6
GDFT_ERR_BASIS = 7
GDFT_ERR_FUNC = 8
GDFT_ERR_METHOD_COMPAT = 9
GDFT_ERR_SOLVENT = 10
GDFT_ERR_GRID = 11
GDFT_ERR_PARAM = 12
GDFT_ERR_STATE = 13
GDFT_ERR_POSTHF_BOUNDS = 14
GDFT_ERR_WORKFLOW = 15
GDFT_ERR_RUNTIME = 16
GDFT_ERR_NOT_CONVERGED = 17
GDFT_ERR_ALLOC = 18
GDFT_METHOD_RHF = 0
GDFT_METHOD_UHF = 1
GDFT_METHOD_ROHF = 2
GDFT_METHOD_RKS = 3
GDFT_METHOD_UKS = 4
GDFT_METHOD_ROKS = 5
GDFT_SOLV_NONE = 0
GDFT_SOLV_IEFPCM = 1
GDFT_SOLV_CPCM = 2
GDFT_SOLV_DDCOSMO = 3
GDFT_SOLV_SMD = 4
GDFT_DISP_NONE = 0
GDFT_DISP_D3 = 1
GDFT_DISP_D3BJ = 2
GDFT_REL_NONE = 0
GDFT_REL_X2C = 1
GDFT_REL_DKH2 = 2
GDFT_CC_CCSD = 0
GDFT_CC_CCSDT = 1
GDFT_CC_EOM_CCSD = 2
GDFT_CC_CISD = 3
GDFT_CC_QCISD = 4
GDFT_CC_QCISDT = 5
GDFT_CC_MP3 = 6
GDFT_CC_MP4 = 7
GDFT_CC_MP4SDQ = 8
GDFT_CC_EOM_IP = 9
GDFT_CC_EOM_EA = 10
GDFT_STEP_SCF = 0
GDFT_STEP_GRAD = 1
GDFT_STEP_HESS = 2
GDFT_STEP_MP2 = 3
GDFT_STEP_CC = 4
GDFT_STEP_TD = 5
GDFT_STEP_CAS = 6
GDFT_STEP_OPT = 7
GDFT_STEP_TS = 8
GDFT_STEP_IRC = 9
GDFT_STEP_SCAN = 10
GDFT_STEP_STAB = 11
GDFT_STEP_PROP = 12
GDFT_DL_CPU = 1
GDFT_DL_CUDA = 2
GDFT_DL_METAL = 8
GDFT_DL_ROCM = 10
PG_NULL = 0
PG_BOOL = 1
PG_INT = 2
PG_NUM = 3
PG_STR = 4
PG_ARR = 5
PG_OBJ = 6
PG_VEC = 7
PG_IVEC = 8
PG_RE_I = 1
PG_RE_M = 2
PG_RE_S = 4
PG_RE_MAXG = 12
PG_NELEM = 118
GJF_MAXATM = 512
GJF_TEXT = 1024
GJF_MAXMOD = 16
GJF_MAXCHG = 256
GJF_MAXIOP = 64
GJF_HF = 0
GJF_SVWN5 = 1
GJF_PBE = 2
GJF_BLYP = 3
GJF_BP86 = 4
GJF_OLYP = 5
GJF_PW91 = 6
GJF_B3LYP = 7
GJF_PBE0 = 8
GJF_B3PW91 = 9
GJF_B3P86 = 10
GJF_O3LYP = 11
GJF_BHANDHLYP = 12
GJF_CAM_B3LYP = 13
GJF_WB97XD = 14
GJF_B2PLYP = 15
GJF_B2PLYPD3 = 16
GJF_MP2 = 17
GJF_CCSD = 18
GJF_CCSDT = 19
GJF_CASSCF = 20
GJF_MRCI = 21
GJF_MP3 = 22
GJF_MP4 = 23
GJF_MP4SDQ = 24
GJF_CISD = 25
GJF_QCISD = 26
GJF_QCISDT = 27
GJF_EOMCCSD = 28
GJF_SACCI = 29
GJF_G3 = 30
GJF_G4 = 31
GJF_CBSQB3 = 32
GJF_W1U = 33
GJF_TPSS = 34
GJF_SCAN = 35
GJF_M06L = 36
GJF_TPSSH = 37
GJF_M06 = 38
GJF_M062X = 39
GJF_LC_WPBE = 40
GJF_LC_WHPBE = 41
GJF_LC_BLYP = 42
GJF_HSE06 = 43
GJF_B97D = 44
GJF_B97D3 = 45
GJF_MPW1PW91 = 46
GJF_MPW1PBE = 47
GJF_MPW1LYP = 48
GJF_MPW1K = 49
GJF_R2SCAN = 50
GJF_BMK = 51
GJF_MN15 = 52
GJF_MN15L = 53
GJF_M11 = 54
GJF_M11L = 55
GJF_M06HF = 56
GJF_M05 = 57
GJF_M052X = 58
GJF_WB97X = 59
GJF_WB97 = 60
GJF_X3LYP = 61
GJF_SOGGA11 = 62
GJF_SOGGA11X = 63
GJF_PBE0DH = 64
GJF_MPW2PLYP = 65
GJF_PM7 = 66
GJF_PM6 = 67
GJF_AM1 = 68
GJF_MNDO = 69
GJF_PM3 = 70
GJF_ZINDO = 71
GJF_INDO = 72
GJF_CNDO = 73
GJF_DFTB = 74
GJF_DD_SVWN = 75
GJF_DD_BLYP = 76
GJF_DS_SVWN = 77
GJF_DS_EX_VWN = 78
GJF_DS_EX_LYP = 79
GJF_DDFT_VWN = 80
GJF_FUNC_COUNT = 81
GJF_SP = 0
GJF_FORCE = 1
GJF_OPT = 2
GJF_TD = 3
GJF_TDA = 4
GJF_STAB = 5
GJF_IRC = 6
GJF_SCAN_JOB = 7
GJF_BOMD = 8
GJF_ADMP = 9
GJF_POLAR = 10
GJF_TERSE = 0
GJF_NORMAL = 1
GJF_VERBOSE = 2
GJF_GEOM_INPUT = 0
GJF_GEOM_CHECK = 1
GJF_GEOM_ALL = 2
G16_PATH = 4096

gdft_anharm_force_fn = ctypes.c_void_p
gdft_cphf_hook = ctypes.c_void_p
gdft_cv_fn = ctypes.c_void_p
gdft_dcpscf_g_fn = ctypes.c_void_p
gdft_fp64_apply_fn = ctypes.c_void_p
gdft_fssh_cb = ctypes.c_void_p
gdft_hv_cb = ctypes.c_void_p
gdft_inst_pes_fn = ctypes.c_void_p
gdft_irc_trace = ctypes.c_void_p
gdft_md_trace = ctypes.c_void_p
gdft_mlxc_cb = ctypes.c_void_p
gdft_na_pes_fn = ctypes.c_void_p
gdft_opt_pes_fn = ctypes.c_void_p
gdft_opt_trace = ctypes.c_void_p
gdft_optfn = ctypes.c_void_p
gdft_pes_cb = ctypes.c_void_p
gdft_rpc_pes_fn = ctypes.c_void_p
gdft_scf_hook = ctypes.c_void_p
gdft_td_hook = ctypes.c_void_p
gdft_trc_sink = ctypes.c_void_p
gdft_trc_visit = ctypes.c_void_p
gdft_vscf_pes_fn = ctypes.c_void_p
class FILE(ctypes.Structure): pass
class __darwin_pthread_attr_t(ctypes.Structure): pass
class __darwin_pthread_cond_t(ctypes.Structure): pass
class __darwin_pthread_condattr_t(ctypes.Structure): pass
class __darwin_pthread_mutex_t(ctypes.Structure): pass
class __darwin_pthread_mutexattr_t(ctypes.Structure): pass
class __darwin_pthread_once_t(ctypes.Structure): pass
class __darwin_pthread_rwlock_t(ctypes.Structure): pass
class __darwin_pthread_rwlockattr_t(ctypes.Structure): pass
class g16_func(ctypes.Structure): pass
class gdft_active_opt_ctx(ctypes.Structure): pass
class gdft_adc2_cfg(ctypes.Structure): pass
class gdft_afqmc_cfg(ctypes.Structure): pass
class gdft_afqmc_in(ctypes.Structure): pass
class gdft_afqmc_res(ctypes.Structure): pass
class gdft_aims_cfg(ctypes.Structure): pass
class gdft_aims_res(ctypes.Structure): pass
class gdft_almo_cfg(ctypes.Structure): pass
class gdft_almo_res(ctypes.Structure): pass
class gdft_anharm_cfg(ctypes.Structure): pass
class gdft_bcsr(ctypes.Structure): pass
class gdft_bcsr_solv_cfg(ctypes.Structure): pass
class gdft_be_ctx(ctypes.Structure): pass
class gdft_blas(ctypes.Structure): pass
class gdft_bridge_cfg(ctypes.Structure): pass
class gdft_bridge_frame(ctypes.Structure): pass
class gdft_cas_cfg(ctypes.Structure): pass
class gdft_cas_res(ctypes.Structure): pass
class gdft_cc_cfg(ctypes.Structure): pass
class gdft_cc_res(ctypes.Structure): pass
class gdft_cint(ctypes.Structure): pass
class gdft_ckopt(ctypes.Structure): pass
class gdft_ckpt(ctypes.Structure): pass
class gdft_coord(ctypes.Structure): pass
class gdft_corr_solid_cfg(ctypes.Structure): pass
class gdft_cosmo_rs_cfg(ctypes.Structure): pass
class gdft_cosmo_rs_res(ctypes.Structure): pass
class gdft_csr(ctypes.Structure): pass
class gdft_cvs_cfg(ctypes.Structure): pass
class gdft_cvs_res(ctypes.Structure): pass
class gdft_dcb_cfg(ctypes.Structure): pass
class gdft_dcb_cint(ctypes.Structure): pass
class gdft_dcb_res(ctypes.Structure): pass
class gdft_ddcosmo_t(ctypes.Structure): pass
class gdft_ddh_opt(ctypes.Structure): pass
class gdft_ddh_param(ctypes.Structure): pass
class gdft_ddh_res(ctypes.Structure): pass
class gdft_diag(ctypes.Structure): pass
class gdft_dlpack_view(ctypes.Structure): pass
class gdft_dmet_res(ctypes.Structure): pass
class gdft_dmft_res(ctypes.Structure): pass
class gdft_dmrg_opts(ctypes.Structure): pass
class gdft_dmrg_res(ctypes.Structure): pass
class gdft_dpd_table(ctypes.Structure): pass
class gdft_ecp(ctypes.Structure): pass
class gdft_elem(ctypes.Structure): pass
class gdft_epr_gtensor_res(ctypes.Structure): pass
class gdft_epr_zfs_res(ctypes.Structure): pass
class gdft_excont(ctypes.Structure): pass
class gdft_fmo_graph(ctypes.Structure): pass
class gdft_fmo_opts(ctypes.Structure): pass
class gdft_freq(ctypes.Structure): pass
class gdft_fsapt_in(ctypes.Structure): pass
class gdft_fsapt_res(ctypes.Structure): pass
class gdft_fssh_cfg(ctypes.Structure): pass
class gdft_fssh_res(ctypes.Structure): pass
class gdft_func(ctypes.Structure): pass
class gdft_gbs_block(ctypes.Structure): pass
class gdft_gbs_eblock(ctypes.Structure): pass
class gdft_gcdft_cfg(ctypes.Structure): pass
class gdft_gcdft_res(ctypes.Structure): pass
class gdft_gipaw_cfg(ctypes.Structure): pass
class gdft_gipaw_eels_res(ctypes.Structure): pass
class gdft_gipaw_efg_atom(ctypes.Structure): pass
class gdft_gipaw_nmr_atom(ctypes.Structure): pass
class gdft_gpr(ctypes.Structure): pass
class gdft_gpr_sparse(ctypes.Structure): pass
class gdft_gpu_buf(ctypes.Structure): pass
class gdft_gpu_dev(ctypes.Structure): pass
class gdft_gpu_info(ctypes.Structure): pass
class gdft_gpu_op_prof(ctypes.Structure): pass
class gdft_gpu_ops(ctypes.Structure): pass
class gdft_gpu_scf_ws(ctypes.Structure): pass
class gdft_gpu_shell_bin(ctypes.Structure): pass
class gdft_gpu_shell_bins(ctypes.Structure): pass
class gdft_gpu_stats(ctypes.Structure): pass
class gdft_grad_cfg(ctypes.Structure): pass
class gdft_grad_res(ctypes.Structure): pass
class gdft_hess_cfg(ctypes.Structure): pass
class gdft_hess_res(ctypes.Structure): pass
class gdft_hutchpp_cfg(ctypes.Structure): pass
class gdft_hutchpp_res(ctypes.Structure): pass
class gdft_inst_cfg(ctypes.Structure): pass
class gdft_inst_res(ctypes.Structure): pass
class gdft_irc_cfg(ctypes.Structure): pass
class gdft_irc_pt(ctypes.Structure): pass
class gdft_irc_res(ctypes.Structure): pass
class gdft_job(ctypes.Structure): pass
class gdft_marij(ctypes.Structure): pass
class gdft_mash_cfg(ctypes.Structure): pass
class gdft_mash_res(ctypes.Structure): pass
class gdft_mash_respa_ctx(ctypes.Structure): pass
class gdft_mcd_res(ctypes.Structure): pass
class gdft_md_pt(ctypes.Structure): pass
class gdft_meci_cfg(ctypes.Structure): pass
class gdft_meci_res(ctypes.Structure): pass
class gdft_metfac(ctypes.Structure): pass
class gdft_mexop(ctypes.Structure): pass
class gdft_mf_res(ctypes.Structure): pass
class gdft_mlip_cfg(ctypes.Structure): pass
class gdft_mlip_opt_cfg(ctypes.Structure): pass
class gdft_mod(ctypes.Structure): pass
class gdft_mode_track_cfg(ctypes.Structure): pass
class gdft_mode_track_res(ctypes.Structure): pass
class gdft_mol_spec(ctypes.Structure): pass
class gdft_mp2_cfg(ctypes.Structure): pass
class gdft_mp2_res(ctypes.Structure): pass
class gdft_ncmag_cfg(ctypes.Structure): pass
class gdft_ncmag_lkag_res(ctypes.Structure): pass
class gdft_ncmag_scf_res(ctypes.Structure): pass
class gdft_negf_cfg(ctypes.Structure): pass
class gdft_neo_cfg(ctypes.Structure): pass
class gdft_neo_local_ctx(ctypes.Structure): pass
class gdft_neo_res(ctypes.Structure): pass
class gdft_nlr_beta_res(ctypes.Structure): pass
class gdft_nlr_cfg(ctypes.Structure): pass
class gdft_nlr_gamma_res(ctypes.Structure): pass
class gdft_nlr_ord_res(ctypes.Structure): pass
class gdft_nlr_spec_res(ctypes.Structure): pass
class gdft_nmr_pes(ctypes.Structure): pass
class gdft_oniom_spec(ctypes.Structure): pass
class gdft_opt_cfg(ctypes.Structure): pass
class gdft_opt_gpr_cfg(ctypes.Structure): pass
class gdft_opt_model(ctypes.Structure): pass
class gdft_opt_res(ctypes.Structure): pass
class gdft_opt_step(ctypes.Structure): pass
class gdft_path_cfg(ctypes.Structure): pass
class gdft_path_res(ctypes.Structure): pass
class gdft_pbc_dfpt_cfg(ctypes.Structure): pass
class gdft_pbc_dfpt_coarse(ctypes.Structure): pass
class gdft_pbc_dfpt_res(ctypes.Structure): pass
class gdft_pbc_ifc(ctypes.Structure): pass
class gdft_pbc_isdf(ctypes.Structure): pass
class gdft_pbc_posthf_cfg(ctypes.Structure): pass
class gdft_pbc_posthf_res(ctypes.Structure): pass
class gdft_pg(ctypes.Structure): pass
class gdft_pg_orb(ctypes.Structure): pass
class gdft_prop(ctypes.Structure): pass
class gdft_prop_cfg(ctypes.Structure): pass
class gdft_prop_res(ctypes.Structure): pass
class gdft_qmc_cfg(ctypes.Structure): pass
class gdft_qmc_res(ctypes.Structure): pass
class gdft_ref(ctypes.Structure): pass
class gdft_res(ctypes.Structure): pass
class gdft_revolve_ctx(ctypes.Structure): pass
class gdft_rism3d_cfg(ctypes.Structure): pass
class gdft_rism3d_res(ctypes.Structure): pass
class gdft_rpc_ctx(ctypes.Structure): pass
class gdft_rpmd_cfg(ctypes.Structure): pass
class gdft_rpmd_res(ctypes.Structure): pass
class gdft_rt_cfg(ctypes.Structure): pass
class gdft_rt_res(ctypes.Structure): pass
class gdft_sapt_cfg(ctypes.Structure): pass
class gdft_sapt_in(ctypes.Structure): pass
class gdft_sapt_res(ctypes.Structure): pass
class gdft_scan_cfg(ctypes.Structure): pass
class gdft_scan_res(ctypes.Structure): pass
class gdft_scf_cfg(ctypes.Structure): pass
class gdft_sella_cfg(ctypes.Structure): pass
class gdft_sella_ctx(ctypes.Structure): pass
class gdft_sella_res(ctypes.Structure): pass
class gdft_sh(ctypes.Structure): pass
class gdft_shci_opts(ctypes.Structure): pass
class gdft_shci_res(ctypes.Structure): pass
class gdft_soao(ctypes.Structure): pass
class gdft_spatial_grid(ctypes.Structure): pass
class gdft_spec(ctypes.Structure): pass
class gdft_stab_cfg(ctypes.Structure): pass
class gdft_stab_res(ctypes.Structure): pass
class gdft_state(ctypes.Structure): pass
class gdft_stream_cfg(ctypes.Structure): pass
class gdft_tbls(ctypes.Structure): pass
class gdft_td_cfg(ctypes.Structure): pass
class gdft_td_iter(ctypes.Structure): pass
class gdft_td_res(ctypes.Structure): pass
class gdft_topo_cfg(ctypes.Structure): pass
class gdft_topo_cp(ctypes.Structure): pass
class gdft_trc_ev(ctypes.Structure): pass
class gdft_trc_stat(ctypes.Structure): pass
class gdft_tt_vib(ctypes.Structure): pass
class gdft_tt_vib_cfg(ctypes.Structure): pass
class gdft_vibronic_cfg(ctypes.Structure): pass
class gdft_vibronic_ctx(ctypes.Structure): pass
class gdft_vibronic_res(ctypes.Structure): pass
class gdft_vscf_cfg(ctypes.Structure): pass
class gdft_vscf_res(ctypes.Structure): pass
class gdft_wann_ahc_res(ctypes.Structure): pass
class gdft_wann_cfg(ctypes.Structure): pass
class gdft_wann_chern_res(ctypes.Structure): pass
class gdft_wann_dis_res(ctypes.Structure): pass
class gdft_wann_pol_res(ctypes.Structure): pass
class gdft_wann_res(ctypes.Structure): pass
class gdft_wann_z2_res(ctypes.Structure): pass
class gdft_warm(ctypes.Structure): pass
class gdft_wf_plan(ctypes.Structure): pass
class gdft_wf_res(ctypes.Structure): pass
class gdft_wf_step(ctypes.Structure): pass
class gdft_wf_step_out(ctypes.Structure): pass
class gdft_wtmetad_cfg(ctypes.Structure): pass
class gdft_wtmetad_res(ctypes.Structure): pass
class gdft_xcbas(ctypes.Structure): pass
class gdft_xcfun(ctypes.Structure): pass
class gdft_xcfxc(ctypes.Structure): pass
class gdft_xcgrid(ctypes.Structure): pass
class gdft_xtb_cfg(ctypes.Structure): pass
class gdft_xtb_res(ctypes.Structure): pass
class gjf_iop(ctypes.Structure): pass
class gjf_job(ctypes.Structure): pass
class gjf_mod(ctypes.Structure): pass
class gjf_solvent(ctypes.Structure): pass
class pg_arena(ctypes.Structure): pass
class pg_class(ctypes.Structure): pass
class pg_class_geom(ctypes.Structure): pass
class pg_classes(ctypes.Structure): pass
class pg_config(ctypes.Structure): pass
class pg_cube(ctypes.Structure): pass
class pg_cube_stats(ctypes.Structure): pass
class pg_element(ctypes.Structure): pass
class pg_fchk(ctypes.Structure): pass
class pg_frec(ctypes.Structure): pass
class pg_geom(ctypes.Structure): pass
class pg_group(ctypes.Structure): pass
class pg_irc(ctypes.Structure): pass
class pg_irrep(ctypes.Structure): pass
class pg_kv(ctypes.Structure): pass
class pg_logopt(ctypes.Structure): pass
class pg_match(ctypes.Structure): pass
class pg_matrix(ctypes.Structure): pass
class pg_npy(ctypes.Structure): pass
class pg_npz(ctypes.Structure): pass
class pg_orbset(ctypes.Structure): pass
class pg_orbsym(ctypes.Structure): pass
class pg_re(ctypes.Structure): pass
class pg_span(ctypes.Structure): pass
class pg_text(ctypes.Structure): pass
class pg_val(ctypes.Structure): pass
class pg_vib(ctypes.Structure): pass

FILE._fields_ = [
    ("_p", ctypes.POINTER(ctypes.c_ubyte)),
    ("_r", ctypes.c_int),
    ("_w", ctypes.c_int),
    ("_flags", ctypes.c_short),
    ("_file", ctypes.c_short),
    ("_bf", ctypes.c_void_p),
    ("_lbfsize", ctypes.c_int),
    ("_cookie", ctypes.c_void_p),
    ("_ub", ctypes.c_void_p),
    ("_extra", ctypes.POINTER(ctypes.c_void_p)),
    ("_ur", ctypes.c_int),
    ("_ubuf", (ctypes.c_ubyte * 3)),
    ("_nbuf", (ctypes.c_ubyte * 1)),
    ("_lb", ctypes.c_void_p),
    ("_blksize", ctypes.c_int),
    ("_offset", ctypes.c_void_p),
]
gdft_active_opt_ctx._fields_ = [
    ("natm_tot", ctypes.c_int),
    ("n_act", ctypes.c_int),
    ("n_buf", ctypes.c_int),
    ("nbas_tot", ctypes.c_int),
    ("n_gblk_tot", ctypes.c_int),
    ("act_idx", ctypes.POINTER(ctypes.c_int)),
    ("buf_idx", ctypes.POINTER(ctypes.c_int)),
    ("ref_xyz", ctypes.POINTER(ctypes.c_double)),
    ("dirty_shell", ctypes.POINTER(ctypes.c_uint8)),
    ("dirty_gblk", ctypes.POINTER(ctypes.c_uint8)),
    ("step_since_refresh", ctypes.c_int),
    ("k_refresh", ctypes.c_int),
    ("r_buf_bohr", ctypes.c_double),
    ("tau_geom", ctypes.c_double),
]
gdft_adc2_cfg._fields_ = [
    ("nstates", ctypes.c_int),
    ("triplet", ctypes.c_int),
    ("frozen", ctypes.c_int),
    ("max_cycle", ctypes.c_int),
    ("max_macro", ctypes.c_int),
    ("conv_tol", ctypes.c_double),
]
gdft_afqmc_cfg._fields_ = [
    ("n_walkers", ctypes.c_int),
    ("n_blocks", ctypes.c_int),
    ("n_steps_block", ctypes.c_int),
    ("n_equil_blocks", ctypes.c_int),
    ("dt", ctypes.c_double),
    ("reorth_steps", ctypes.c_int),
    ("pop_ctrl_steps", ctypes.c_int),
    ("seed", ctypes.c_uint64),
    ("use_gpu", ctypes.c_int),
    ("taylor_order", ctypes.c_int),
    ("energy_cap", ctypes.c_double),
    ("fb_cap", ctypes.c_double),
    ("ovlp_cut", ctypes.c_double),
    ("w_min", ctypes.c_double),
    ("w_max", ctypes.c_double),
    ("orth_cut", ctypes.c_double),
    ("lu_pivot_cut", ctypes.c_double),
    ("nthreads", ctypes.c_int),
]
gdft_afqmc_in._fields_ = [
    ("nmo", ctypes.c_int64),
    ("nchol", ctypes.c_int64),
    ("na", ctypes.c_int64),
    ("nb", ctypes.c_int64),
    ("enuc", ctypes.c_double),
    ("h1", ctypes.POINTER(ctypes.c_double)),
    ("chol_re", ctypes.POINTER(ctypes.c_double)),
    ("chol_im", ctypes.POINTER(ctypes.c_double)),
    ("psi_a", ctypes.POINTER(ctypes.c_double)),
    ("psi_b", ctypes.POINTER(ctypes.c_double)),
    ("n_det", ctypes.c_int64),
    ("det_a", ctypes.POINTER(ctypes.c_int64)),
    ("det_b", ctypes.POINTER(ctypes.c_int64)),
    ("det_c", ctypes.POINTER(ctypes.c_double)),
]
gdft_afqmc_res._fields_ = [
    ("e_tot", ctypes.c_double),
    ("e_err", ctypes.c_double),
    ("e_trial", ctypes.c_double),
    ("e_corr", ctypes.c_double),
    ("e_imag", ctypes.c_double),
    ("avg_weight", ctypes.c_double),
    ("n_killed", ctypes.c_int64),
    ("e_blocks", ctypes.POINTER(ctypes.c_double)),
]
gdft_aims_cfg._fields_ = [
    ("dof", ctypes.c_int),
    ("nstates", ctypes.c_int),
    ("init_state", ctypes.c_int),
    ("nsteps", ctypes.c_int),
    ("max_tbf", ctypes.c_int),
    ("nthreads", ctypes.c_int),
    ("dt", ctypes.c_double),
    ("spawn_thresh", ctypes.c_double),
    ("min_overlap", ctypes.c_double),
    ("mass", ctypes.POINTER(ctypes.c_double)),
    ("alpha", ctypes.POINTER(ctypes.c_double)),
    ("x0", ctypes.POINTER(ctypes.c_double)),
    ("p0", ctypes.POINTER(ctypes.c_double)),
]
gdft_aims_res._fields_ = [
    ("nstates", ctypes.c_int),
    ("n_tbf_final", ctypes.c_int),
    ("n_spawns", ctypes.c_int),
    ("norm_final", ctypes.c_double),
    ("e_init", ctypes.c_double),
    ("e_final", ctypes.c_double),
    ("pop_final", ctypes.POINTER(ctypes.c_double)),
]
gdft_almo_cfg._fields_ = [
    ("scf_tol", ctypes.c_double),
    ("max_iter", ctypes.c_int),
    ("diis_space", ctypes.c_int),
    ("level_shift", ctypes.c_double),
    ("nocv_thresh", ctypes.c_double),
    ("ts_quad_pts", ctypes.c_int),
    ("df_chunk", ctypes.c_int),
    ("eig_cut", ctypes.c_double),
    ("virt_cut", ctypes.c_double),
    ("gap_min", ctypes.c_double),
    ("diis_reg", ctypes.c_double),
    ("shift_step", ctypes.c_double),
    ("shift_max", ctypes.c_double),
    ("damp_init", ctypes.c_double),
    ("damp_step", ctypes.c_double),
    ("damp_max", ctypes.c_double),
    ("osc_de_tol", ctypes.c_double),
    ("shift_relax_grad", ctypes.c_double),
    ("damp_relax_grad", ctypes.c_double),
    ("xc_dens_cut", ctypes.c_double),
    ("nthreads", ctypes.c_int),
]
gdft_almo_res._fields_ = [
    ("e_iso", ctypes.c_double),
    ("e_frz_tot", ctypes.c_double),
    ("e_mi_tot", ctypes.c_double),
    ("e_full", ctypes.c_double),
    ("e_int", ctypes.c_double),
    ("e_frz", ctypes.c_double),
    ("e_pol", ctypes.c_double),
    ("e_ct", ctypes.c_double),
    ("e_ct_ho", ctypes.c_double),
    ("e_orb", ctypes.c_double),
    ("e_orb_sum", ctypes.c_double),
    ("nocv_trace", ctypes.c_double),
    ("nfrag", ctypes.c_int),
    ("nao", ctypes.c_int64),
    ("nocc", ctypes.c_int64),
    ("mi_iter", ctypes.c_int),
    ("mi_converged", ctypes.c_int),
    ("mi_grad", ctypes.c_double),
    ("n_nocv_pairs", ctypes.c_int),
    ("frag_e", ctypes.POINTER(ctypes.c_double)),
    ("ct_mat", ctypes.POINTER(ctypes.c_double)),
    ("ct_q", ctypes.POINTER(ctypes.c_double)),
    ("nocv_eig", ctypes.POINTER(ctypes.c_double)),
    ("nocv_vec", ctypes.POINTER(ctypes.c_double)),
    ("nocv_pair_nu", ctypes.POINTER(ctypes.c_double)),
    ("nocv_pair_de", ctypes.POINTER(ctypes.c_double)),
    ("dm_frz", ctypes.POINTER(ctypes.c_double)),
    ("dm_mi", ctypes.POINTER(ctypes.c_double)),
    ("dm_full", ctypes.POINTER(ctypes.c_double)),
]
gdft_anharm_cfg._fields_ = [
    ("temp_k", ctypes.c_double),
    ("smear", ctypes.c_double),
    ("smear_kind", ctypes.c_int),
    ("sscha_samples", ctypes.c_int),
    ("sscha_max_iter", ctypes.c_int),
    ("sscha_tol", ctypes.c_double),
    ("sscha_step", ctypes.c_double),
    ("mu_star", ctypes.c_double),
    ("n_matsubara", ctypes.c_int),
    ("me_tol", ctypes.c_double),
    ("me_max_iter", ctypes.c_int),
    ("me_mix", ctypes.c_double),
    ("freq_cut", ctypes.c_double),
    ("asr_tol", ctypes.c_double),
    ("asr_max_iter", ctypes.c_int),
    ("seed", ctypes.c_uint64),
    ("nthreads", ctypes.c_int),
    ("exp_clamp", ctypes.c_double),
    ("delta_init", ctypes.c_double),
    ("taylor_cut", ctypes.c_double),
    ("deg_cut", ctypes.c_double),
    ("diag_floor", ctypes.c_double),
]
gdft_bcsr._fields_ = [
    ("n", ctypes.c_int64),
    ("nblk", ctypes.c_int64),
    ("blk_sz", ctypes.c_int64),
    ("nnz_blk", ctypes.c_int64),
    ("blk_off", ctypes.POINTER(ctypes.c_int64)),
    ("blk_dim", ctypes.POINTER(ctypes.c_int64)),
    ("row_ptr", ctypes.POINTER(ctypes.c_int64)),
    ("col_idx", ctypes.POINTER(ctypes.c_int64)),
    ("val_off", ctypes.POINTER(ctypes.c_int64)),
    ("frob", ctypes.POINTER(ctypes.c_double)),
    ("data", ctypes.POINTER(ctypes.c_double)),
]
gdft_bcsr_solv_cfg._fields_ = [
    ("tau_blk", ctypes.c_double),
    ("ns_tol", ctypes.c_double),
    ("ns_maxit", ctypes.c_int),
    ("ns_damp", ctypes.c_double),
    ("sp2_tol", ctypes.c_double),
    ("sp2_maxit", ctypes.c_int),
    ("sp2_trace_tol", ctypes.c_double),
    ("sp2_degen_iter", ctypes.c_int),
    ("sp2_degen_tol", ctypes.c_double),
    ("lanczos_k", ctypes.c_int),
    ("lanczos_tol", ctypes.c_double),
    ("lanczos_pad", ctypes.c_double),
    ("fermi_tol", ctypes.c_double),
    ("fermi_maxit", ctypes.c_int),
    ("fermi_ns_iter", ctypes.c_int),
    ("fermi_max_depth", ctypes.c_int),
    ("fermi_hw_cut", ctypes.c_double),
    ("slot_u", ctypes.c_int),
    ("slot_panel", ctypes.c_int),
]
gdft_be_ctx._fields_ = [
    ("n_frag", ctypes.c_int),
    ("n_ao", ctypes.c_int),
    ("be_order", ctypes.c_int),
    ("center_ptr", ctypes.POINTER(ctypes.c_int)),
    ("center_lo", ctypes.POINTER(ctypes.c_int)),
    ("edge_ptr", ctypes.POINTER(ctypes.c_int)),
    ("edge_lo", ctypes.POINTER(ctypes.c_int)),
    ("env_ptr", ctypes.POINTER(ctypes.c_int)),
    ("env_lo", ctypes.POINTER(ctypes.c_int)),
    ("lambda_pot", ctypes.POINTER(ctypes.c_double)),
    ("n_lambda", ctypes.c_int),
    ("tau_bath", ctypes.c_double),
    ("max_be_iter", ctypes.c_int),
]
gdft_blas._fields_ = [
    ("dgemm", ctypes.c_void_p),
    ("sgemm", ctypes.c_void_p),
    ("set_threads", ctypes.c_void_p),
    ("get_threads", ctypes.c_void_p),
    ("dsyrk", ctypes.c_void_p),
    ("ssyrk", ctypes.c_void_p),
    ("dsyevd", ctypes.c_void_p),
    ("dpotrf", ctypes.c_void_p),
    ("dtrtri", ctypes.c_void_p),
    ("dgesv", ctypes.c_void_p),
    ("sgetrf", ctypes.c_void_p),
    ("sgetrs", ctypes.c_void_p),
    ("ssyevd", ctypes.c_void_p),
    ("ssyr2k", ctypes.c_void_p),
    ("dtrsm", ctypes.c_void_p),
    ("strsm", ctypes.c_void_p),
    ("dgetrf", ctypes.c_void_p),
    ("dgetrs", ctypes.c_void_p),
    ("dsyr2k", ctypes.c_void_p),
]
gdft_bridge_cfg._fields_ = [
    ("vol_tol", ctypes.c_double),
    ("dist_tol", ctypes.c_double),
    ("asr_tol", ctypes.c_double),
    ("asr_max_iter", ctypes.c_int),
    ("nthreads", ctypes.c_int),
    ("angle_floor", ctypes.c_double),
    ("rat_cut", ctypes.c_double),
]
gdft_bridge_frame._fields_ = [
    ("abi_version", ctypes.c_int32),
    ("natm", ctypes.c_int32),
    ("unit_sys", ctypes.c_int32),
    ("periodic", ctypes.c_int32),
    ("energy", ctypes.c_double),
    ("coords", ctypes.POINTER(ctypes.c_double)),
    ("cell", ctypes.POINTER(ctypes.c_double)),
    ("forces", ctypes.POINTER(ctypes.c_double)),
    ("stress", ctypes.POINTER(ctypes.c_double)),
    ("virial", ctypes.POINTER(ctypes.c_double)),
    ("charges", ctypes.POINTER(ctypes.c_double)),
    ("z_nums", ctypes.POINTER(ctypes.c_int32)),
]
gdft_cas_cfg._fields_ = [
    ("nelecas", ctypes.c_int),
    ("ncas", ctypes.c_int),
    ("mrci", ctypes.c_int),
    ("max_cycle", ctypes.c_int),
    ("conv_tol", ctypes.c_double),
]
gdft_cas_res._fields_ = [
    ("converged", ctypes.c_int),
    ("e_hf", ctypes.c_double),
    ("e_cas", ctypes.c_double),
    ("e_tot", ctypes.c_double),
]
gdft_cc_cfg._fields_ = [
    ("kind", ctypes.c_int),
    ("frozen", ctypes.c_int),
    ("conv_tol", ctypes.c_double),
    ("max_cycle", ctypes.c_int),
    ("nstates", ctypes.c_int),
    ("diis_space", ctypes.c_int),
    ("schwarz_tol", ctypes.c_double),
]
gdft_cc_res._fields_ = [
    ("converged", ctypes.c_int),
    ("nstates", ctypes.c_int),
    ("e_hf", ctypes.c_double),
    ("e_corr", ctypes.c_double),
    ("e_tot", ctypes.c_double),
    ("exc_ha", ctypes.POINTER(ctypes.c_double)),
]
gdft_cint._fields_ = [
    ("ovlp", ctypes.c_int64),
    ("kin", ctypes.c_int64),
    ("nuc", ctypes.c_int64),
    ("rinv", ctypes.c_int64),
    ("pnucp", ctypes.c_int64),
    ("ipovlp", ctypes.c_int64),
    ("ipkin", ctypes.c_int64),
    ("ipnuc", ctypes.c_int64),
    ("iprinv", ctypes.c_int64),
    ("eri", ctypes.c_int64),
    ("iperi", ctypes.c_int64),
    ("eri2c", ctypes.c_int64),
    ("eri3c", ctypes.c_int64),
    ("iperi2c", ctypes.c_int64),
    ("iperi3c", ctypes.c_int64),
    ("r", ctypes.c_int64),
    ("rr", ctypes.c_int64),
    ("rrr", ctypes.c_int64),
    ("rrrr", ctypes.c_int64),
    ("irp", ctypes.c_int64),
    ("rxp", ctypes.c_int64),
    ("ipkinip", ctypes.c_int64),
    ("ipnucip", ctypes.c_int64),
    ("ipovlpip", ctypes.c_int64),
    ("ipiprinv", ctypes.c_int64),
    ("iprinvip", ctypes.c_int64),
    ("eri3c_ipip", ctypes.c_int64),
    ("eri3c_ipvip", ctypes.c_int64),
    ("eri2c_ipip", ctypes.c_int64),
    ("eri2c_ipvip", ctypes.c_int64),
    ("giao_irjxp", ctypes.c_int64),
    ("giao_a11", ctypes.c_int64),
    ("prinvxp", ctypes.c_int64),
    ("igovlp", ctypes.c_int64),
    ("igkin", ctypes.c_int64),
    ("ignuc", ctypes.c_int64),
    ("opt_eri", gdft_optfn),
    ("opt_iperi", gdft_optfn),
    ("opt_eri3c", gdft_optfn),
    ("opt_iperi3c", gdft_optfn),
    ("opt_del", ctypes.c_void_p),
]
gdft_ckopt._fields_ = [
    ("nstep", ctypes.c_int32),
    ("converged", ctypes.c_int32),
    ("nq", ctypes.c_int32),
    ("internals", ctypes.c_int32),
    ("update", ctypes.c_int32),
    ("clamped", ctypes.c_int32),
    ("icsize", ctypes.c_int32),
    ("trust", ctypes.c_double),
    ("pred", ctypes.c_double),
    ("fmax", ctypes.c_double),
    ("e_last", ctypes.c_double),
    ("hess", ctypes.POINTER(ctypes.c_double)),
    ("q_prev", ctypes.POINTER(ctypes.c_double)),
    ("g_prev", ctypes.POINTER(ctypes.c_double)),
    ("ic", ctypes.c_void_p),
    ("at", ctypes.POINTER(ctypes.c_double)),
]
gdft_ckpt._fields_ = [
    ("natm", ctypes.c_int32),
    ("charge", ctypes.c_int32),
    ("mult", ctypes.c_int32),
    ("basis", (ctypes.c_char * 32)),
    ("label", (ctypes.c_char * 32)),
    ("method", (ctypes.c_char * 32)),
    ("jobtype", (ctypes.c_char * 32)),
    ("title", (ctypes.c_char * 256)),
    ("z", ctypes.POINTER(ctypes.c_int32)),
    ("ncore", ctypes.POINTER(ctypes.c_int32)),
    ("xyz", ctypes.POINTER(ctypes.c_double)),
    ("cartd", ctypes.POINTER(ctypes.c_int32)),
    ("energy", ctypes.c_double),
    ("nao", ctypes.c_int32),
    ("nmo", ctypes.c_int32),
    ("mo", ctypes.POINTER(ctypes.c_double)),
    ("eps", ctypes.POINTER(ctypes.c_double)),
    ("dens", ctypes.POINTER(ctypes.c_double)),
    ("mo_b", ctypes.POINTER(ctypes.c_double)),
    ("eps_b", ctypes.POINTER(ctypes.c_double)),
    ("spin_dens", ctypes.POINTER(ctypes.c_double)),
    ("grad", ctypes.POINTER(ctypes.c_double)),
    ("nshell", ctypes.c_int32),
    ("nprim", ctypes.c_int32),
    ("sh_atom", ctypes.POINTER(ctypes.c_int32)),
    ("sh_l", ctypes.POINTER(ctypes.c_int32)),
    ("sh_nprim", ctypes.POINTER(ctypes.c_int32)),
    ("expn", ctypes.POINTER(ctypes.c_double)),
    ("coeffs", ctypes.POINTER(ctypes.c_double)),
    ("opt", gdft_ckopt),
]
gdft_coord._fields_ = [
    ("kind", ctypes.c_int),
    ("at", (ctypes.c_int * 4)),
]
gdft_corr_solid_cfg._fields_ = [
    ("scf_tol", ctypes.c_double),
    ("max_iter", ctypes.c_int),
    ("mix", ctypes.c_double),
    ("mu_tol", ctypes.c_double),
    ("beta", ctypes.c_double),
    ("n_matsubara", ctypes.c_int),
    ("n_bath", ctypes.c_int),
    ("bath_tol", ctypes.c_double),
    ("lr_alpha", ctypes.c_double),
    ("diis_space", ctypes.c_int),
    ("diis_reg", ctypes.c_double),
    ("eig_cut", ctypes.c_double),
    ("nthreads", ctypes.c_int),
    ("boltz_cut", ctypes.c_double),
    ("exp_cut", ctypes.c_double),
    ("lr_neutral_tol", ctypes.c_double),
    ("bath_lm_init", ctypes.c_double),
    ("bath_lm_max_tries", ctypes.c_int),
    ("bath_lm_shrink", ctypes.c_double),
    ("bath_lm_grow", ctypes.c_double),
    ("bath_lm_sing_grow", ctypes.c_double),
    ("bath_lm_tol", ctypes.c_double),
]
gdft_cosmo_rs_cfg._fields_ = [
    ("temp_k", ctypes.c_double),
    ("solvent_id", ctypes.c_int),
    ("nthreads", ctypes.c_int),
]
gdft_cosmo_rs_res._fields_ = [
    ("area_ang2", ctypes.c_double),
    ("dg_solv_ha", ctypes.c_double),
    ("dg_solv_kcal", ctypes.c_double),
    ("log_p", ctypes.c_double),
    ("pka_shift", ctypes.c_double),
    ("sigma_profile_n", ctypes.c_int),
    ("sigma_profile", ctypes.POINTER(ctypes.c_double)),
]
gdft_csr._fields_ = [
    ("nrows", ctypes.c_int64),
    ("ncols", ctypes.c_int64),
    ("nnz", ctypes.c_int64),
    ("row_ptr", ctypes.POINTER(ctypes.c_int64)),
    ("col_idx", ctypes.POINTER(ctypes.c_int32)),
    ("val", ctypes.POINTER(ctypes.c_double)),
]
gdft_cvs_cfg._fields_ = [
    ("core_lo", ctypes.c_int),
    ("core_hi", ctypes.c_int),
    ("atom_idx", ctypes.c_int),
    ("shell_l", ctypes.c_int),
    ("nstates", ctypes.c_int),
    ("paired", ctypes.c_int),
    ("triplet", ctypes.c_int),
    ("use_rel_shift", ctypes.c_int),
    ("n_rixs_out", ctypes.c_int),
    ("rixs_w_in", ctypes.c_double),
    ("rixs_w_min", ctypes.c_double),
    ("rixs_w_max", ctypes.c_double),
    ("rixs_gamma", ctypes.c_double),
]
gdft_cvs_res._fields_ = [
    ("nstates", ctypes.c_int),
    ("n_core", ctypes.c_int),
    ("rel_shift", ctypes.c_double),
    ("exc_e", ctypes.POINTER(ctypes.c_double)),
    ("osc", ctypes.POINTER(ctypes.c_double)),
    ("dip", ctypes.POINTER(ctypes.c_double)),
    ("xps_ip", ctypes.POINTER(ctypes.c_double)),
    ("n_rixs_out", ctypes.c_int),
    ("rixs_w_out", ctypes.POINTER(ctypes.c_double)),
    ("rixs_sigma", ctypes.POINTER(ctypes.c_double)),
    ("rixs_tensor", (ctypes.c_double * 9)),
]
gdft_dcb_cfg._fields_ = [
    ("natm", ctypes.c_int),
    ("nbas", ctypes.c_int),
    ("nelec", ctypes.c_int),
    ("mode", ctypes.c_int),
    ("max_iter", ctypes.c_int),
    ("nthreads", ctypes.c_int),
    ("light_speed", ctypes.c_double),
    ("e_nuc", ctypes.c_double),
    ("conv_tol", ctypes.c_double),
    ("lin_dep_tol", ctypes.c_double),
]
gdft_dcb_cint._fields_ = [
    ("cgto_spinor", ctypes.c_int64),
    ("ovlp_spinor", ctypes.c_int64),
    ("nuc_spinor", ctypes.c_int64),
    ("spsp_spinor", ctypes.c_int64),
    ("spnucsp_spinor", ctypes.c_int64),
    ("eri_llll", ctypes.c_int64),
    ("eri_ssll", ctypes.c_int64),
    ("eri_ssss", ctypes.c_int64),
    ("eri_gaunt_lsls", ctypes.c_int64),
    ("eri_gaunt_lssl", ctypes.c_int64),
    ("eri_breit_lsls", ctypes.c_int64),
    ("eri_breit_lssl", ctypes.c_int64),
]
gdft_dcb_res._fields_ = [
    ("e_tot", ctypes.c_double),
    ("e_elec", ctypes.c_double),
    ("e_1e", ctypes.c_double),
    ("e_2e", ctypes.c_double),
    ("n2c", ctypes.c_int),
    ("n4c", ctypes.c_int),
    ("niter", ctypes.c_int),
    ("converged", ctypes.c_int),
]
gdft_ddcosmo_t._fields_ = [
    ("natm", ctypes.c_int64),
    ("lmax", ctypes.c_int),
    ("nlm", ctypes.c_int),
    ("ngrid", ctypes.c_int),
    ("eta", ctypes.c_double),
    ("is_ddpcm", ctypes.c_int),
    ("nthreads", ctypes.c_int),
    ("ctrs", ctypes.POINTER(ctypes.c_double)),
    ("rad", ctypes.POINTER(ctypes.c_double)),
    ("pts_1sph", ctypes.POINTER(ctypes.c_double)),
    ("wts_1sph", ctypes.POINTER(ctypes.c_double)),
    ("ylm_1sph", ctypes.POINTER(ctypes.c_double)),
    ("fi", ctypes.POINTER(ctypes.c_double)),
    ("ui", ctypes.POINTER(ctypes.c_double)),
    ("part_w", ctypes.POINTER(ctypes.c_double)),
    ("nbr_off", ctypes.POINTER(ctypes.c_int64)),
    ("nbr_idx", ctypes.POINTER(ctypes.c_int64)),
    ("nnz", ctypes.c_int64),
    ("L_diag", ctypes.POINTER(ctypes.c_double)),
    ("L_inv_diag", ctypes.POINTER(ctypes.c_double)),
    ("L_off", ctypes.POINTER(ctypes.c_double)),
    ("A_diag", ctypes.POINTER(ctypes.c_double)),
    ("A_off", ctypes.POINTER(ctypes.c_double)),
]
gdft_ddh_opt._fields_ = [
    ("kind", ctypes.c_int),
    ("sc_eps", ctypes.c_int),
    ("max_outer", ctypes.c_int),
    ("eps_init", ctypes.c_double),
    ("eps_tol", ctypes.c_double),
    ("b_bechstedt", ctypes.c_double),
]
gdft_ddh_param._fields_ = [
    ("hyb_x", ctypes.c_double),
    ("hyb_lr", ctypes.c_double),
    ("omega", ctypes.c_double),
    ("w_slater", ctypes.c_double),
    ("w_b88", ctypes.c_double),
    ("w_vwn", ctypes.c_double),
    ("w_lyp", ctypes.c_double),
    ("k_f", ctypes.c_double),
    ("k_tf", ctypes.c_double),
    ("k_tf_tilde", ctypes.c_double),
    ("f_scr", ctypes.c_double),
]
gdft_ddh_res._fields_ = [
    ("eps_inf", ctypes.c_double),
    ("eps_sos", ctypes.c_double),
    ("volume", ctypes.c_double),
    ("omega", ctypes.c_double),
    ("hyb_x", ctypes.c_double),
    ("hyb_lr", ctypes.c_double),
    ("w_slater", ctypes.c_double),
    ("w_b88", ctypes.c_double),
    ("w_vwn", ctypes.c_double),
    ("w_lyp", ctypes.c_double),
    ("outer_iters", ctypes.c_int),
    ("converged", ctypes.c_int),
    ("eps_atm", (ctypes.c_double * 512)),
]
gdft_diag._fields_ = [
    ("code", ctypes.c_int),
    ("field", (ctypes.c_char * 64)),
    ("msg", (ctypes.c_char * 256)),
]
gdft_dlpack_view._fields_ = [
    ("data", ctypes.c_void_p),
    ("device_type", ctypes.c_int),
    ("device_id", ctypes.c_int),
    ("ndim", ctypes.c_int),
    ("shape", (ctypes.c_int64 * 4)),
    ("strides", (ctypes.c_int64 * 4)),
    ("dtype_code", ctypes.c_int),
    ("dtype_bits", ctypes.c_int),
    ("dtype_lanes", ctypes.c_int),
]
gdft_dmet_res._fields_ = [
    ("e_site", ctypes.c_double),
    ("e_frag", ctypes.c_double),
    ("mu", ctypes.c_double),
    ("n_imp_elec", ctypes.c_double),
    ("n_bath", ctypes.c_int64),
    ("n_emb", ctypes.c_int64),
    ("mu_iters", ctypes.c_int),
    ("converged", ctypes.c_int),
]
gdft_dmft_res._fields_ = [
    ("z_qp", ctypes.c_double),
    ("n_imp", ctypes.c_double),
    ("double_occ", ctypes.c_double),
    ("e_imp", ctypes.c_double),
    ("bath_err", ctypes.c_double),
    ("sigma_err", ctypes.c_double),
    ("iters", ctypes.c_int),
    ("converged", ctypes.c_int),
]
gdft_dmrg_opts._fields_ = [
    ("n_act_e", ctypes.c_int),
    ("n_act_o", ctypes.c_int),
    ("max_bond", ctypes.c_int),
    ("max_sweeps", ctypes.c_int),
    ("tol", ctypes.c_double),
    ("svd_cut", ctypes.c_double),
]
gdft_dmrg_res._fields_ = [
    ("e_dmrg", ctypes.c_double),
    ("e_tot", ctypes.c_double),
    ("max_trunc_err", ctypes.c_double),
    ("sweeps_done", ctypes.c_int),
]
gdft_dpd_table._fields_ = [
    ("nirr", ctypes.c_int),
    ("nmo", ctypes.c_int64),
    ("nocc", ctypes.c_int64),
    ("nvirt", ctypes.c_int64),
    ("mo_irrep", ctypes.POINTER(ctypes.c_int)),
    ("mo_loc", ctypes.POINTER(ctypes.c_int64)),
    ("occ_n", (ctypes.c_int64 * 8)),
    ("vir_n", (ctypes.c_int64 * 8)),
    ("occ_off", (ctypes.c_int64 * 9)),
    ("vir_off", (ctypes.c_int64 * 9)),
    ("ov_cnt", (ctypes.c_int64 * 8)),
    ("oo_cnt", (ctypes.c_int64 * 8)),
    ("vv_cnt", (ctypes.c_int64 * 8)),
]
gdft_ecp._fields_ = [
    ("ncore", ctypes.c_int),
    ("lmax", ctypes.c_int),
    ("nterm", ctypes.c_int),
    ("ang", ctypes.POINTER(ctypes.c_int64)),
    ("power", ctypes.POINTER(ctypes.c_int64)),
    ("expn", ctypes.POINTER(ctypes.c_double)),
    ("coeff", ctypes.POINTER(ctypes.c_double)),
]
gdft_elem._fields_ = [
    ("z", ctypes.c_int),
    ("basis", ctypes.c_char_p),
    ("nshell", ctypes.c_int),
    ("shs", ctypes.POINTER(gdft_sh)),
    ("ecp", ctypes.POINTER(gdft_ecp)),
]
gdft_epr_gtensor_res._fields_ = [
    ("g_tot", (ctypes.c_double * 9)),
    ("g_rmc", (ctypes.c_double * 9)),
    ("g_gc", (ctypes.c_double * 9)),
    ("g_ozsoc", (ctypes.c_double * 9)),
    ("g_princ", (ctypes.c_double * 3)),
    ("dg_ppm", (ctypes.c_double * 3)),
    ("dg_iso_ppm", ctypes.c_double),
]
gdft_epr_zfs_res._fields_ = [
    ("d_tot", (ctypes.c_double * 9)),
    ("d_soc", (ctypes.c_double * 9)),
    ("d_ss", (ctypes.c_double * 9)),
    ("d_princ", (ctypes.c_double * 3)),
    ("D_cm", ctypes.c_double),
    ("E_cm", ctypes.c_double),
    ("e_over_d", ctypes.c_double),
]
gdft_excont._fields_ = [
    ("occ", ctypes.c_int32),
    ("virt", ctypes.c_int32),
    ("deexc", ctypes.c_int32),
    ("coeff", ctypes.c_double),
]
gdft_fmo_graph._fields_ = [
    ("n_frag", ctypes.c_int),
    ("n_dimers", ctypes.c_int),
    ("n_trimers", ctypes.c_int),
    ("dimer_ij", ctypes.POINTER(ctypes.c_int)),
    ("trimer_ijk", ctypes.POINTER(ctypes.c_int)),
    ("fmm_lmax", ctypes.c_int),
    ("r_cut_dimer", ctypes.c_double),
    ("r_cut_trimer", ctypes.c_double),
]
gdft_fmo_opts._fields_ = [
    ("n_frag", ctypes.c_int),
    ("atom_frag", ctypes.POINTER(ctypes.c_int)),
    ("order", ctypes.c_int),
    ("corr_method", ctypes.c_int),
    ("r_cut_dimer", ctypes.c_double),
    ("r_cut_trimer", ctypes.c_double),
]
gdft_freq._fields_ = [
    ("hess", ctypes.POINTER(ctypes.c_double)),
    ("dipd", ctypes.POINTER(ctypes.c_double)),
    ("polard", ctypes.POINTER(ctypes.c_double)),
    ("polar", (ctypes.c_double * 9)),
]
gdft_fsapt_in._fields_ = [
    ("base", ctypes.POINTER(gdft_sapt_in)),
    ("nfrag_a", ctypes.c_int64),
    ("nfrag_b", ctypes.c_int64),
    ("wa", ctypes.POINTER(ctypes.c_double)),
    ("wb", ctypes.POINTER(ctypes.c_double)),
    ("va_frag", ctypes.POINTER(ctypes.c_double)),
    ("vb_frag", ctypes.POINTER(ctypes.c_double)),
    ("enuc_frag", ctypes.POINTER(ctypes.c_double)),
]
gdft_sapt_res._fields_ = [
    ("e10_elst", ctypes.c_double),
    ("e10_exch", ctypes.c_double),
    ("e10_exch_s2", ctypes.c_double),
    ("e20_ind", ctypes.c_double),
    ("e20_ind_r", ctypes.c_double),
    ("e20_exch_ind_r", ctypes.c_double),
    ("delta_hf", ctypes.c_double),
    ("e20_disp", ctypes.c_double),
    ("e20_exch_disp", ctypes.c_double),
    ("e12_elst_r", ctypes.c_double),
    ("e11_exch", ctypes.c_double),
    ("e12_exch", ctypes.c_double),
    ("e22_ind", ctypes.c_double),
    ("e22_exch_ind", ctypes.c_double),
    ("e21_disp", ctypes.c_double),
    ("e22_disp", ctypes.c_double),
    ("e30_disp", ctypes.c_double),
    ("e_hf_int", ctypes.c_double),
    ("e_elst", ctypes.c_double),
    ("e_exch", ctypes.c_double),
    ("e_ind", ctypes.c_double),
    ("e_disp", ctypes.c_double),
    ("e_tot", ctypes.c_double),
    ("cphf_iters_a", ctypes.c_int),
    ("cphf_iters_b", ctypes.c_int),
]
gdft_fsapt_res._fields_ = [
    ("tot", gdft_sapt_res),
    ("elst", ctypes.POINTER(ctypes.c_double)),
    ("exch", ctypes.POINTER(ctypes.c_double)),
    ("ind", ctypes.POINTER(ctypes.c_double)),
    ("disp", ctypes.POINTER(ctypes.c_double)),
    ("total", ctypes.POINTER(ctypes.c_double)),
]
gdft_fssh_cfg._fields_ = [
    ("nstates", ctypes.c_int),
    ("init_state", ctypes.c_int),
    ("nsteps", ctypes.c_int),
    ("elec_substeps", ctypes.c_int),
    ("dt_fs", ctypes.c_double),
    ("edc_c", ctypes.c_double),
    ("rng_seed", ctypes.c_uint64),
    ("eval", gdft_fssh_cb),
    ("eval_ctx", ctypes.c_void_p),
]
gdft_fssh_res._fields_ = [
    ("final_state", ctypes.c_int),
    ("n_hops", ctypes.c_int),
    ("n_frustrated", ctypes.c_int),
    ("e_init", ctypes.c_double),
    ("e_final", ctypes.c_double),
    ("max_edrift", ctypes.c_double),
    ("pops", ctypes.POINTER(ctypes.c_double)),
]
gdft_xcfun._fields_ = [
    ("cnt", ctypes.c_int64),
    ("kind", ctypes.POINTER(ctypes.c_int64)),
    ("wt", ctypes.POINTER(ctypes.c_double)),
    ("handle", ctypes.POINTER(ctypes.c_void_p)),
    ("fn", ctypes.POINTER(ctypes.c_void_p)),
]
gdft_xcfxc._fields_ = [
    ("cnt", ctypes.c_int),
    ("wt", ctypes.POINTER(ctypes.c_double)),
    ("kind", ctypes.POINTER(ctypes.c_int)),
    ("handle", ctypes.POINTER(ctypes.c_void_p)),
    ("vxc", ctypes.POINTER(ctypes.c_void_p)),
    ("fxc", ctypes.POINTER(ctypes.c_void_p)),
    ("kxc", ctypes.POINTER(ctypes.c_void_p)),
]
gdft_func._fields_ = [
    ("is_dft", ctypes.c_int),
    ("level", ctypes.c_int),
    ("hyb_x", ctypes.c_double),
    ("xc", gdft_xcfun),
    ("fxc", gdft_xcfxc),
    ("hyb_lr", ctypes.c_double),
    ("omega", ctypes.c_double),
    ("mp2_wt", ctypes.c_double),
]
gdft_gbs_block._fields_ = [
    ("nctr", ctypes.c_int),
    ("ctr", (ctypes.c_int * 128)),
    ("set", (ctypes.c_char * 64)),
    ("nshell", ctypes.c_int),
    ("shs", ctypes.POINTER(gdft_sh)),
]
gdft_gbs_eblock._fields_ = [
    ("nctr", ctypes.c_int),
    ("ctr", (ctypes.c_int * 128)),
    ("ecp", gdft_ecp),
]
gdft_gcdft_cfg._fields_ = [
    ("mu_e_ha", ctypes.c_double),
    ("u_she_v", ctypes.c_double),
    ("use_u_she", ctypes.c_int),
    ("temp_k", ctypes.c_double),
    ("smear_ha", ctypes.c_double),
    ("eps_solv", ctypes.c_double),
    ("kappa_bohr", ctypes.c_double),
    ("max_iter", ctypes.c_int),
    ("tol", ctypes.c_double),
]
gdft_gcdft_res._fields_ = [
    ("converged", ctypes.c_int),
    ("iters", ctypes.c_int),
    ("mu_e_ha", ctypes.c_double),
    ("nelec", ctypes.c_double),
    ("e_tot", ctypes.c_double),
    ("e_lpb", ctypes.c_double),
    ("ts_el", ctypes.c_double),
    ("omega", ctypes.c_double),
    ("capacitance", ctypes.c_double),
]
gdft_gipaw_cfg._fields_ = [
    ("q_fd", ctypes.c_double),
    ("eta", ctypes.c_double),
    ("ewald_alpha", ctypes.c_double),
    ("ewald_rmax", ctypes.c_double),
    ("ewald_gmax", ctypes.c_double),
    ("n_omega", ctypes.c_int),
    ("n_q", ctypes.c_int),
    ("n_r", ctypes.c_int),
    ("omega_max", ctypes.c_double),
    ("q_max", ctypes.c_double),
    ("r_max", ctypes.c_double),
    ("sigma_q", ctypes.c_double),
    ("deg_tol", ctypes.c_double),
    ("zero_tol", ctypes.c_double),
    ("eps", ctypes.c_double),
    ("mic_tol", ctypes.c_double),
    ("sinc_cut_lo", ctypes.c_double),
    ("sinc_cut_hi", ctypes.c_double),
    ("nthreads", ctypes.c_int),
]
gdft_gipaw_eels_res._fields_ = [
    ("q_norm", ctypes.c_double),
    ("omega_peak", ctypes.c_double),
    ("loss_peak", ctypes.c_double),
    ("f_sum_loss", ctypes.c_double),
    ("f_sum_eps", ctypes.c_double),
    ("omega_p_eff", ctypes.c_double),
]
gdft_gipaw_efg_atom._fields_ = [
    ("tensor", (ctypes.c_double * 9)),
    ("tensor_ion", (ctypes.c_double * 9)),
    ("tensor_val", (ctypes.c_double * 9)),
    ("tensor_paw", (ctypes.c_double * 9)),
    ("eigvals", (ctypes.c_double * 3)),
    ("eigvecs", (ctypes.c_double * 9)),
    ("v_zz", ctypes.c_double),
    ("eta_q", ctypes.c_double),
    ("cq_au", ctypes.c_double),
    ("trace", ctypes.c_double),
]
gdft_gipaw_nmr_atom._fields_ = [
    ("sigma", (ctypes.c_double * 9)),
    ("sigma_dia", (ctypes.c_double * 9)),
    ("sigma_para", (ctypes.c_double * 9)),
    ("sigma_macro", (ctypes.c_double * 9)),
    ("eigvals_hb", (ctypes.c_double * 3)),
    ("sigma_iso", ctypes.c_double),
    ("delta_sigma", ctypes.c_double),
    ("eta", ctypes.c_double),
    ("span", ctypes.c_double),
    ("skew", ctypes.c_double),
]
gdft_gpr._fields_ = [
    ("dim", ctypes.c_int),
    ("n_obs", ctypes.c_int),
    ("max_obs", ctypes.c_int),
    ("length_scale", ctypes.c_double),
    ("sigma_f", ctypes.c_double),
    ("noise_e", ctypes.c_double),
    ("noise_g", ctypes.c_double),
    ("e_mean", ctypes.c_double),
    ("q_obs", ctypes.POINTER(ctypes.c_double)),
    ("e_obs", ctypes.POINTER(ctypes.c_double)),
    ("g_obs", ctypes.POINTER(ctypes.c_double)),
    ("m_tot", ctypes.c_int),
    ("chol_L", ctypes.POINTER(ctypes.c_double)),
    ("alpha", ctypes.POINTER(ctypes.c_double)),
]
gdft_gpr_sparse._fields_ = [
    ("dim", ctypes.c_int),
    ("n_obs", ctypes.c_int),
    ("cap_obs", ctypes.c_int),
    ("n_ind", ctypes.c_int),
    ("max_ind", ctypes.c_int),
    ("win_exact", ctypes.c_int),
    ("ell", ctypes.c_double),
    ("sf2", ctypes.c_double),
    ("sn2", ctypes.c_double),
    ("q_obs", ctypes.POINTER(ctypes.c_double)),
    ("e_obs", ctypes.POINTER(ctypes.c_double)),
    ("g_obs", ctypes.POINTER(ctypes.c_double)),
    ("z_ind", ctypes.POINTER(ctypes.c_double)),
    ("k_uu_chol", ctypes.POINTER(ctypes.c_double)),
    ("k_xu", ctypes.POINTER(ctypes.c_double)),
    ("diag_fitc", ctypes.POINTER(ctypes.c_double)),
    ("alpha", ctypes.POINTER(ctypes.c_double)),
    ("w_ind", ctypes.POINTER(ctypes.c_double)),
    ("e_mean", ctypes.c_double),
    ("fitted", ctypes.c_int),
]
gdft_gpu_info._fields_ = [
    ("backend", ctypes.c_int),
    ("device_index", ctypes.c_int),
    ("unified_memory", ctypes.c_int),
    ("compute_units", ctypes.c_int),
    ("max_threads_per_group", ctypes.c_int),
    ("fp16_supported", ctypes.c_int),
    ("simdgroup_matrix", ctypes.c_int),
    ("mps_supported", ctypes.c_int),
    ("vram_bytes", ctypes.c_uint64),
    ("max_buffer_bytes", ctypes.c_uint64),
    ("peak_fp32_gflops", ctypes.c_float),
    ("peak_fp16_gflops", ctypes.c_float),
    ("name", (ctypes.c_char * 128)),
]
gdft_gpu_op_prof._fields_ = [
    ("calls", ctypes.c_uint64),
    ("flops", ctypes.c_uint64),
    ("bytes", ctypes.c_uint64),
    ("host_ns", ctypes.c_uint64),
    ("gpu_ns", ctypes.c_uint64),
    ("gflops", ctypes.c_float),
    ("bw_gbs", ctypes.c_float),
    ("ai_flop_per_byte", ctypes.c_float),
]
gdft_gpu_ops._fields_ = [
    ("backend_id", ctypes.c_int),
    ("init", ctypes.c_void_p),
    ("shutdown", ctypes.c_void_p),
    ("sync", ctypes.c_void_p),
    ("alloc", ctypes.c_void_p),
    ("wrap_host", ctypes.c_void_p),
    ("free_buf", ctypes.c_void_p),
    ("upload", ctypes.c_void_p),
    ("download", ctypes.c_void_p),
    ("zero", ctypes.c_void_p),
    ("copy", ctypes.c_void_p),
    ("copy_offset", ctypes.c_void_p),
    ("sgemm", ctypes.c_void_p),
    ("sgemm_offset", ctypes.c_void_p),
    ("ssyrk", ctypes.c_void_p),
    ("sgemm_strided_batched", ctypes.c_void_p),
    ("axpy", ctypes.c_void_p),
    ("scale", ctypes.c_void_p),
    ("hadamard", ctypes.c_void_p),
    ("inv_sqrt", ctypes.c_void_p),
    ("reduce_dot", ctypes.c_void_p),
    ("sym_unpack", ctypes.c_void_p),
    ("sym_pack", ctypes.c_void_p),
    ("transpose_pni", ctypes.c_void_p),
    ("transpose_onv", ctypes.c_void_p),
    ("transpose_pin", ctypes.c_void_p),
    ("pack_r_batch", ctypes.c_void_p),
    ("unpack_half_batch", ctypes.c_void_p),
    ("mp2_e2_reduce", ctypes.c_void_p),
    ("mp2_e2_block", ctypes.c_void_p),
    ("mp2_pair_amp", ctypes.c_void_p),
    ("mp2_pair_amp_sym", ctypes.c_void_p),
    ("xc_rho_grad", ctypes.c_void_p),
    ("xc_weight_phi", ctypes.c_void_p),
    ("xc_weight_phi_t", ctypes.c_void_p),
    ("symmetrize_add_t", ctypes.c_void_p),
    ("reduce_sum_sym", ctypes.c_void_p),
    ("reduce_sum_axis0", ctypes.c_void_p),
    ("td_mo_assemble", ctypes.c_void_p),
    ("sym_dot_rows", ctypes.c_void_p),
    ("graph_create", ctypes.c_void_p),
    ("graph_replay", ctypes.c_void_p),
    ("graph_destroy", ctypes.c_void_p),
    ("dgemm", ctypes.c_void_p),
    ("dsyrk", ctypes.c_void_p),
    ("dgemm_strided_batched", ctypes.c_void_p),
    ("ozaki_dgemm", ctypes.c_void_p),
    ("ozaki_dsyrk", ctypes.c_void_p),
]
gdft_gpu_scf_ws._fields_ = [
    ("dev", ctypes.POINTER(gdft_gpu_dev)),
    ("naux", ctypes.c_int64),
    ("n", ctypes.c_int64),
    ("max_occ", ctypes.c_int64),
    ("b_full", ctypes.POINTER(gdft_gpu_buf)),
    ("d_dens", ctypes.POINTER(gdft_gpu_buf)),
    ("d_cocc", ctypes.POINTER(gdft_gpu_buf)),
    ("d_j", ctypes.POINTER(gdft_gpu_buf)),
    ("d_k", ctypes.POINTER(gdft_gpu_buf)),
    ("d_scratch", ctypes.POINTER(gdft_gpu_buf)),
    ("h_tmp", ctypes.POINTER(ctypes.c_float)),
]
gdft_gpu_shell_bin._fields_ = [
    ("la", ctypes.c_int),
    ("lb", ctypes.c_int),
    ("offset", ctypes.c_int64),
    ("count", ctypes.c_int64),
]
gdft_gpu_shell_bins._fields_ = [
    ("nshells", ctypes.c_int),
    ("max_l", ctypes.c_int),
    ("nbins", ctypes.c_int),
    ("npairs", ctypes.c_int64),
    ("bins", ctypes.POINTER(gdft_gpu_shell_bin)),
    ("pair_i", ctypes.POINTER(ctypes.c_int32)),
    ("pair_j", ctypes.POINTER(ctypes.c_int32)),
]
gdft_gpu_stats._fields_ = [
    ("h2d_bytes", ctypes.c_uint64),
    ("d2h_bytes", ctypes.c_uint64),
    ("kernel_launches", ctypes.c_uint64),
    ("blas_launches", ctypes.c_uint64),
    ("gpu_time_ns", ctypes.c_uint64),
    ("fallback_count", ctypes.c_uint64),
    ("active_alloc_bytes", ctypes.c_uint64),
    ("peak_alloc_bytes", ctypes.c_uint64),
]
gdft_grad_cfg._fields_ = [
    ("root", ctypes.c_int),
    ("root_tda", ctypes.c_int),
    ("td_noneq", ctypes.c_int),
]
gdft_grad_res._fields_ = [
    ("natm", ctypes.c_int),
    ("converged", ctypes.c_int),
    ("e_tot", ctypes.c_double),
    ("grad_max", ctypes.c_double),
    ("grad", ctypes.POINTER(ctypes.c_double)),
]
gdft_hess_cfg._fields_ = [
    ("temp_k", ctypes.c_double),
    ("press_atm", ctypes.c_double),
    ("cphf_maxit", ctypes.c_int),
    ("cphf_tol", ctypes.c_double),
]
gdft_hess_res._fields_ = [
    ("natm", ctypes.c_int),
    ("nmode", ctypes.c_int),
    ("nimag", ctypes.c_int),
    ("converged", ctypes.c_int),
    ("e_tot", ctypes.c_double),
    ("zpe", ctypes.c_double),
    ("e_thermal", ctypes.c_double),
    ("h_thermal", ctypes.c_double),
    ("g_thermal", ctypes.c_double),
    ("s_tot", ctypes.c_double),
    ("polar", (ctypes.c_double * 9)),
    ("grad", ctypes.POINTER(ctypes.c_double)),
    ("hess", ctypes.POINTER(ctypes.c_double)),
    ("dipd", ctypes.POINTER(ctypes.c_double)),
    ("freq_cm", ctypes.POINTER(ctypes.c_double)),
    ("ir_int", ctypes.POINTER(ctypes.c_double)),
    ("modes", ctypes.POINTER(ctypes.c_double)),
]
gdft_hutchpp_cfg._fields_ = [
    ("n_sketch", ctypes.c_int),
    ("n_probes", ctypes.c_int),
    ("lanczos_steps", ctypes.c_int),
    ("rng_seed", ctypes.c_uint64),
    ("fd_step", ctypes.c_double),
    ("hv_cb", gdft_hv_cb),
    ("hv_ctx", ctypes.c_void_p),
]
gdft_hutchpp_res._fields_ = [
    ("n_hv", ctypes.c_int),
    ("rank_q", ctypes.c_int),
    ("zpe_ha", ctypes.c_double),
    ("zpe_sub_ha", ctypes.c_double),
    ("zpe_rem_ha", ctypes.c_double),
]
gdft_inst_cfg._fields_ = [
    ("dof", ctypes.c_int),
    ("n_beads", ctypes.c_int),
    ("max_iter", ctypes.c_int),
    ("nthreads", ctypes.c_int),
    ("temp_k", ctypes.c_double),
    ("tol", ctypes.c_double),
    ("v_react", ctypes.c_double),
    ("w_react_prod", ctypes.c_double),
    ("mass", ctypes.POINTER(ctypes.c_double)),
    ("x_ts", ctypes.POINTER(ctypes.c_double)),
    ("ts_mode", ctypes.POINTER(ctypes.c_double)),
    ("init_spread", ctypes.c_double),
]
gdft_inst_res._fields_ = [
    ("converged", ctypes.c_int),
    ("iters", ctypes.c_int),
    ("n_beads", ctypes.c_int),
    ("t_cross_k", ctypes.c_double),
    ("action_s", ctypes.c_double),
    ("b_norm", ctypes.c_double),
    ("k_inst_au", ctypes.c_double),
    ("k_inst_s", ctypes.c_double),
    ("k_cl_s", ctypes.c_double),
    ("kappa_tun", ctypes.c_double),
    ("split_cm", ctypes.c_double),
    ("beads", ctypes.POINTER(ctypes.c_double)),
]
gdft_irc_cfg._fields_ = [
    ("dir", ctypes.c_int),
    ("max_points", ctypes.c_int),
    ("step_size", ctypes.c_double),
]
gdft_irc_pt._fields_ = [
    ("point", ctypes.c_int),
    ("dir", ctypes.c_int),
    ("path", ctypes.c_int),
    ("energy", ctypes.c_double),
    ("rxcoord", ctypes.c_double),
    ("grad_max", ctypes.c_double),
    ("xyz", ctypes.POINTER(ctypes.c_double)),
]
gdft_irc_res._fields_ = [
    ("natm", ctypes.c_int),
    ("npts", ctypes.c_int),
    ("converged", ctypes.c_int),
    ("s_pts", ctypes.POINTER(ctypes.c_double)),
    ("e_pts", ctypes.POINTER(ctypes.c_double)),
    ("xyz_pts", ctypes.POINTER(ctypes.c_double)),
]
gdft_job._fields_ = [
    ("bl", ctypes.POINTER(gdft_blas)),
    ("ci", ctypes.POINTER(gdft_cint)),
    ("func", ctypes.POINTER(gdft_func)),
    ("natm", ctypes.c_int),
    ("z", ctypes.POINTER(ctypes.c_int)),
    ("xyz", ctypes.POINTER(ctypes.c_double)),
    ("charge", ctypes.c_int),
    ("smult", ctypes.c_int),
    ("unres", ctypes.c_int),
    ("rohf", ctypes.c_int),
    ("cartd", ctypes.c_int),
    ("basis", ctypes.c_char_p),
    ("elems", ctypes.POINTER(gdft_elem)),
    ("nelem", ctypes.c_int),
    ("aux", ctypes.POINTER(gdft_elem)),
    ("naux", ctypes.c_int),
    ("aux_ri", ctypes.POINTER(gdft_elem)),
    ("naux_ri", ctypes.c_int),
    ("ref", ctypes.POINTER(gdft_ref)),
    ("chk", ctypes.POINTER(gdft_ref)),
    ("scf_err", ctypes.c_double),
    ("nthreads", ctypes.c_int),
    ("scf_maxit", ctypes.c_int),
    ("scf_qc", ctypes.c_int),
    ("grid_lvl", ctypes.c_int),
    ("scf_fermi", ctypes.c_double),
    ("efield", (ctypes.c_double * 3)),
    ("opt_maxit", ctypes.c_int),
    ("opt_maxtot", ctypes.c_int),
    ("opt_maxstep", ctypes.c_double),
    ("opt_restart", ctypes.c_int),
    ("opt_ts", ctypes.c_int),
    ("opt_conical", ctypes.c_int),
    ("nac", ctypes.c_int),
    ("ghost", ctypes.POINTER(ctypes.c_int)),
    ("qst_xyz2", ctypes.POINTER(ctypes.c_double)),
    ("qst_xyz3", ctypes.POINTER(ctypes.c_double)),
    ("mods", ctypes.POINTER(gdft_mod)),
    ("nmods", ctypes.c_int),
    ("scan_mode", ctypes.c_int),
    ("prop_flags", ctypes.c_int),
    ("nchg", ctypes.c_int),
    ("chg_xyz", ctypes.POINTER(ctypes.c_double)),
    ("chg_q", ctypes.POINTER(ctypes.c_double)),
    ("n_tv", ctypes.c_int),
    ("pbc_nk", ctypes.c_int),
    ("tv", (ctypes.c_double * 9)),
    ("opt_calcfc", ctypes.c_int),
    ("guess_mix", ctypes.c_int),
    ("guess_alter", ctypes.POINTER(ctypes.c_int)),
    ("n_alter", ctypes.c_int),
    ("guess", ctypes.POINTER(gdft_ckpt)),
    ("ck", ctypes.POINTER(gdft_ckpt)),
    ("ck_path", ctypes.c_char_p),
    ("nstates", ctypes.c_int),
    ("mult", ctypes.c_int),
    ("nfrozen", ctypes.c_int),
    ("root", ctypes.c_int),
    ("root_tda", ctypes.c_int),
    ("td_noneq", ctypes.c_int),
    ("nosymm", ctypes.c_int),
    ("rel", ctypes.c_int),
    ("nddo", ctypes.c_int),
    ("comp", ctypes.c_int),
    ("disp", ctypes.c_int),
    ("disp_s6", ctypes.c_double),
    ("disp_s8", ctypes.c_double),
    ("disp_a1", ctypes.c_double),
    ("disp_a2", ctypes.c_double),
    ("post_hf", ctypes.c_int),
    ("cas_elec", ctypes.c_int),
    ("cas_orb", ctypes.c_int),
    ("cc_maxcyc", ctypes.c_int),
    ("cc_tol", ctypes.c_double),
    ("eom_maxcyc", ctypes.c_int),
    ("eom_conv", ctypes.c_double),
    ("nzcore", ctypes.c_int),
    ("cas_maxcyc", ctypes.c_int),
    ("cas_conv", ctypes.c_double),
    ("cas_nroot", ctypes.c_int),
    ("cphf_maxit", ctypes.c_int),
    ("cphf_conv", ctypes.c_double),
    ("dfit_tol", ctypes.c_double),
    ("dfit_metric_tol", ctypes.c_double),
    ("int_acc2e", ctypes.c_double),
    ("int_ecpacc", ctypes.c_double),
    ("int_basistransform", ctypes.c_double),
    ("admp_mass", ctypes.c_double),
    ("md_dke", ctypes.c_double),
    ("md_ntraj", ctypes.c_int),
    ("md_seed", ctypes.c_uint64),
    ("md_rtemp", ctypes.c_double),
    ("solv_radii_model", ctypes.c_int),
    ("solv_radii_scale", ctypes.c_double),
    ("solv_maxextit", ctypes.c_int),
    ("solv_qconv", ctypes.c_double),
    ("solv_pdens", ctypes.c_double),
    ("solv_a0", ctypes.c_double),
    ("solv_nsph", ctypes.c_int),
    ("solv_sphere_on_h", ctypes.c_int),
    ("solv_surface", ctypes.c_int),
    ("solv_nextra", ctypes.c_int),
    ("solv_extra_xyz", ctypes.POINTER(ctypes.c_double)),
    ("solv_extra_rad", ctypes.POINTER(ctypes.c_double)),
    ("solv_rsolv", ctypes.c_double),
    ("solv_rmin", ctypes.c_double),
    ("oniom_scale", ctypes.c_double),
    ("pbc_ncell_dft", ctypes.c_int),
    ("pbc_ncell_max", ctypes.c_int),
    ("pbc_ncell_min", ctypes.c_int),
    ("pbc_cell_range", ctypes.c_double),
    ("polar_step", ctypes.c_double),
    ("pop_mo", ctypes.c_int),
    ("vpt2_k11min", ctypes.c_double),
    ("vpt2_k11mini", ctypes.c_double),
    ("vpt2_k12min", ctypes.c_double),
    ("vpt2_k13min", ctypes.c_double),
    ("vpt2_k13mini", ctypes.c_double),
    ("scf_vshift", ctypes.c_double),
    ("scf_diis_max", ctypes.c_int),
    ("scf_diis_mode", ctypes.c_int),
    ("td_print_cut", ctypes.c_double),
    ("td_conv", ctypes.c_double),
    ("td_maxit", ctypes.c_int),
    ("opt_hess_upd", ctypes.c_int),
    ("opt_cart", ctypes.c_int),
    ("vpt2_k22min", ctypes.c_double),
    ("vpt2_reddim_n", ctypes.c_int),
    ("vpt2_reddim_idx", ctypes.POINTER(ctypes.c_int)),
    ("eps", ctypes.c_double),
    ("eps_inf", ctypes.c_double),
    ("cpcm", ctypes.c_int),
    ("scrf_mode", ctypes.c_int),
    ("out_wfn", ctypes.c_int),
    ("cube_kind", ctypes.c_int),
    ("smd", ctypes.c_int),
    ("smd_aq", ctypes.c_int),
    ("smd_a", ctypes.c_double),
    ("smd_b", ctypes.c_double),
    ("smd_g", ctypes.c_double),
    ("smd_phi", ctypes.c_double),
    ("smd_psi", ctypes.c_double),
    ("on_scf", gdft_scf_hook),
    ("scf_ctx", ctypes.c_void_p),
    ("on_td", gdft_td_hook),
    ("td_ctx", ctypes.c_void_p),
    ("on_cphf", gdft_cphf_hook),
    ("cphf_ctx", ctypes.c_void_p),
    ("opt_conv", ctypes.c_double),
    ("grid_prune_tol", ctypes.c_double),
    ("xc_ao_cut", ctypes.c_double),
    ("xc_dens_cut", ctypes.c_double),
    ("xc_fxc_cut", ctypes.c_double),
    ("scf_e_tol", ctypes.c_double),
    ("scf_diis_cmax", ctypes.c_double),
    ("scf_inc_max", ctypes.c_int),
    ("cosx", ctypes.c_int),
    ("dfit_grad_tol", ctypes.c_double),
    ("cosx_screen_tol", ctypes.c_double),
    ("becke_cut", ctypes.c_double),
    ("cc_diis_max", ctypes.c_int),
    ("cc_schwarz_tol", ctypes.c_double),
    ("cphf_tol", ctypes.c_double),
    ("td_tol", ctypes.c_double),
    ("nmr_tol", ctypes.c_double),
    ("cas_maxit", ctypes.c_int),
    ("scan_maxit", ctypes.c_int),
    ("scan_gtol", ctypes.c_double),
    ("scf_grid_grad_min", ctypes.c_double),
    ("scf_grid_grad_rel", ctypes.c_double),
    ("scf_grid_de_min", ctypes.c_double),
    ("scf_grid_de_rel", ctypes.c_double),
    ("scf_grid_fine_reserve", ctypes.c_int),
    ("scf_grid_diis_keep", ctypes.c_int),
    ("scf_inc_k_reset", ctypes.c_double),
    ("scf_inc_k_dd_min", ctypes.c_double),
    ("scf_cosx_inc_min_tol", ctypes.c_double),
    ("scf_cosx_inc_rel_tol", ctypes.c_double),
    ("scf_floor_err_ratio", ctypes.c_double),
    ("scf_floor_de_fac", ctypes.c_double),
    ("scf_floor_rmsd_fac", ctypes.c_double),
    ("scf_floor_err_fac", ctypes.c_double),
    ("grid_coarse_rad_h", ctypes.c_int),
    ("grid_coarse_rad_x", ctypes.c_int),
    ("grid_coarse_nang", ctypes.c_int),
    ("grid_coarse_unpruned", ctypes.c_int),
    ("stream_qqr_ext_fac", ctypes.c_double),
    ("stream_dtol_fac", ctypes.c_double),
    ("marij_cell_h", ctypes.c_double),
    ("marij_ovlp_max", ctypes.c_double),
    ("marij_mp_fac", ctypes.c_double),
    ("marij_ws", (ctypes.c_double * 5)),
    ("cc_dlpno", ctypes.c_int),
    ("cc_pno_preset", ctypes.c_int),
    ("cas_solver", ctypes.c_int),
    ("td_ris", ctypes.c_int),
]
gdft_marij._fields_ = [
    ("natm", ctypes.c_int64),
    ("lmax", ctypes.c_int64),
    ("ncomp", ctypes.c_int64),
    ("ntens", ctypes.c_int64),
    ("n_far_pairs", ctypes.c_int64),
    ("comp", ctypes.POINTER(ctypes.c_int64)),
    ("tcomp", ctypes.POINTER(ctypes.c_int64)),
    ("tlo", ctypes.POINTER(ctypes.c_int64)),
    ("tld", ctypes.POINTER(ctypes.c_int64)),
    ("sum_idx", ctypes.POINTER(ctypes.c_int64)),
    ("parity", ctypes.POINTER(ctypes.c_double)),
    ("extents", ctypes.POINTER(ctypes.c_double)),
    ("far_bnds", ctypes.POINTER(ctypes.c_int64)),
    ("far_srcs", ctypes.POINTER(ctypes.c_int64)),
    ("atom_xyz", ctypes.POINTER(ctypes.c_double)),
]
gdft_mash_cfg._fields_ = [
    ("dof", ctypes.c_int),
    ("nstates", ctypes.c_int),
    ("init_state", ctypes.c_int),
    ("nsteps", ctypes.c_int),
    ("elec_substeps", ctypes.c_int),
    ("n_traj", ctypes.c_int),
    ("nthreads", ctypes.c_int),
    ("seed", ctypes.c_uint64),
    ("dt", ctypes.c_double),
    ("mass", ctypes.POINTER(ctypes.c_double)),
    ("x0", ctypes.POINTER(ctypes.c_double)),
    ("v0", ctypes.POINTER(ctypes.c_double)),
]
gdft_mash_res._fields_ = [
    ("nstates", ctypes.c_int),
    ("n_traj", ctypes.c_int),
    ("total_hops", ctypes.c_int),
    ("total_frust", ctypes.c_int),
    ("max_edrift", ctypes.c_double),
    ("pop_final", ctypes.POINTER(ctypes.c_double)),
    ("trans_prob", ctypes.POINTER(ctypes.c_double)),
    ("refl_prob", ctypes.POINTER(ctypes.c_double)),
]
gdft_mash_respa_ctx._fields_ = [
    ("dof", ctypes.c_int),
    ("n_states", ctypes.c_int),
    ("active_state", ctypes.c_int),
    ("n_respa", ctypes.c_int),
    ("dt_inner_au", ctypes.c_double),
    ("gap_qm_thresh", ctypes.c_double),
    ("sigma_ml_thresh", ctypes.c_double),
    ("mass_au", ctypes.POINTER(ctypes.c_double)),
    ("c_re", ctypes.POINTER(ctypes.c_double)),
    ("c_im", ctypes.POINTER(ctypes.c_double)),
    ("p_aux_xl", ctypes.POINTER(ctypes.c_double)),
    ("xl_dim", ctypes.c_int),
    ("qm_eval_count", ctypes.c_int),
    ("surr_eval_count", ctypes.c_int),
    ("n_hops", ctypes.c_int),
]
gdft_mcd_res._fields_ = [
    ("nstates", ctypes.c_int),
    ("exc_e", ctypes.POINTER(ctypes.c_double)),
    ("osc", ctypes.POINTER(ctypes.c_double)),
    ("A_term", ctypes.POINTER(ctypes.c_double)),
    ("B_term", ctypes.POINTER(ctypes.c_double)),
    ("C_term", ctypes.POINTER(ctypes.c_double)),
]
gdft_md_pt._fields_ = [
    ("step", ctypes.c_int),
    ("time_fs", ctypes.c_double),
    ("e_pot", ctypes.c_double),
    ("e_kin", ctypes.c_double),
    ("e_tot", ctypes.c_double),
    ("temp_k", ctypes.c_double),
    ("e_fict", ctypes.c_double),
]
gdft_meci_cfg._fields_ = [
    ("state_i", ctypes.c_int),
    ("state_j", ctypes.c_int),
    ("nstates", ctypes.c_int),
    ("max_steps", ctypes.c_int),
    ("gap_tol", ctypes.c_double),
    ("gmax_tol", ctypes.c_double),
    ("max_step", ctypes.c_double),
    ("eval", gdft_fssh_cb),
    ("eval_ctx", ctypes.c_void_p),
]
gdft_meci_res._fields_ = [
    ("converged", ctypes.c_int),
    ("steps", ctypes.c_int),
    ("e_i", ctypes.c_double),
    ("e_j", ctypes.c_double),
    ("gap", ctypes.c_double),
    ("gmax", ctypes.c_double),
]
gdft_metfac._fields_ = [
    ("naux", ctypes.c_int64),
    ("nfit", ctypes.c_int64),
    ("low", ctypes.POINTER(ctypes.c_double)),
    ("scl", ctypes.POINTER(ctypes.c_double)),
    ("lowf", ctypes.POINTER(ctypes.c_double)),
    ("rm12", ctypes.POINTER(ctypes.c_double)),
    ("h2_ulv", ctypes.c_void_p),
]
gdft_mexop._fields_ = [
    ("op", ctypes.c_int),
    ("kind", ctypes.c_int),
    ("atm", (ctypes.c_int * 4)),
    ("v", ctypes.c_double),
]
gdft_mf_res._fields_ = [
    ("converged", ctypes.c_int),
    ("iters", ctypes.c_int),
    ("nao", ctypes.c_int),
    ("nmo", ctypes.c_int),
    ("nalpha", ctypes.c_int),
    ("nbeta", ctypes.c_int),
    ("unres", ctypes.c_int),
    ("e_tot", ctypes.c_double),
    ("e_nuc", ctypes.c_double),
    ("e_elec", ctypes.c_double),
    ("e_disp", ctypes.c_double),
    ("e_solv", ctypes.c_double),
    ("s2", ctypes.c_double),
    ("s2a", ctypes.c_double),
    ("dip", (ctypes.c_double * 3)),
    ("mo_energy", ctypes.POINTER(ctypes.c_double)),
    ("mo_energy_b", ctypes.POINTER(ctypes.c_double)),
    ("mo_coeff", ctypes.POINTER(ctypes.c_double)),
    ("mo_coeff_b", ctypes.POINTER(ctypes.c_double)),
    ("mo_occ", ctypes.POINTER(ctypes.c_double)),
    ("mo_occ_b", ctypes.POINTER(ctypes.c_double)),
    ("dm", ctypes.POINTER(ctypes.c_double)),
    ("dm_b", ctypes.POINTER(ctypes.c_double)),
    ("mulliken", ctypes.POINTER(ctypes.c_double)),
    ("natm", ctypes.c_int),
    ("ckpt", gdft_ckpt),
]
gdft_mlip_cfg._fields_ = [
    ("r_cut", ctypes.c_double),
    ("n_rad", ctypes.c_int),
    ("l_max", ctypes.c_int),
    ("n_species", ctypes.c_int),
    ("prior_alpha", ctypes.c_double),
    ("noise_beta", ctypes.c_double),
    ("force_weight", ctypes.c_double),
    ("unc_thresh", ctypes.c_double),
    ("dt_au", ctypes.c_double),
    ("diag_jitter", ctypes.c_double),
    ("friction_au", ctypes.c_double),
    ("temp_k", ctypes.c_double),
    ("nthreads", ctypes.c_int),
    ("rng_seed", ctypes.c_uint64),
    ("det_tol", ctypes.c_double),
    ("hash_cap", ctypes.c_int),
]
gdft_mlip_opt_cfg._fields_ = [
    ("max_steps", ctypes.c_int),
    ("fmax_tol", ctypes.c_double),
    ("mlip", gdft_pes_cb),
    ("mlip_ctx", ctypes.c_void_p),
    ("mlip_prerelax", ctypes.c_int),
    ("use_gpr", ctypes.c_int),
    ("abinitio", gdft_pes_cb),
    ("abinitio_ctx", ctypes.c_void_p),
]
gdft_mod._fields_ = [
    ("kind", ctypes.c_int),
    ("atm", (ctypes.c_int * 4)),
    ("nsteps", ctypes.c_int),
    ("step", ctypes.c_double),
    ("x", (gdft_mexop * 48)),
    ("nx", ctypes.c_int),
]
gdft_mode_track_cfg._fields_ = [
    ("max_iter", ctypes.c_int),
    ("track_lowest", ctypes.c_int),
    ("res_tol", ctypes.c_double),
    ("fd_step", ctypes.c_double),
    ("use_analytic_hv", ctypes.c_int),
    ("hv_cb", gdft_hv_cb),
    ("hv_ctx", ctypes.c_void_p),
]
gdft_mode_track_res._fields_ = [
    ("converged", ctypes.c_int),
    ("iters", ctypes.c_int),
    ("n_hv", ctypes.c_int),
    ("eval_au", ctypes.c_double),
    ("freq_cm", ctypes.c_double),
    ("res_norm", ctypes.c_double),
]
gdft_mol_spec._fields_ = [
    ("natm", ctypes.c_int),
    ("z", ctypes.POINTER(ctypes.c_int)),
    ("xyz", ctypes.POINTER(ctypes.c_double)),
    ("charge", ctypes.c_int),
    ("spin", ctypes.c_int),
    ("cart", ctypes.c_int),
    ("basis", ctypes.c_char_p),
    ("ecp", ctypes.c_char_p),
    ("ghost", ctypes.POINTER(ctypes.c_int)),
    ("nchg", ctypes.c_int),
    ("chg_xyz", ctypes.POINTER(ctypes.c_double)),
    ("chg_q", ctypes.POINTER(ctypes.c_double)),
    ("n_tv", ctypes.c_int),
    ("tv", (ctypes.c_double * 9)),
    ("pbc_nk", ctypes.c_int),
]
gdft_mp2_cfg._fields_ = [
    ("frozen", ctypes.c_int),
    ("density_fit", ctypes.c_int),
    ("aux_basis", ctypes.c_char_p),
]
gdft_mp2_res._fields_ = [
    ("converged", ctypes.c_int),
    ("e_hf", ctypes.c_double),
    ("e_corr", ctypes.c_double),
    ("e_tot", ctypes.c_double),
]
gdft_ncmag_cfg._fields_ = [
    ("scf_tol", ctypes.c_double),
    ("max_iter", ctypes.c_int),
    ("mix", ctypes.c_double),
    ("smear", ctypes.c_double),
    ("n_contour", ctypes.c_int),
    ("eta", ctypes.c_double),
    ("diis_space", ctypes.c_int),
    ("diis_reg", ctypes.c_double),
    ("n_matsubara", ctypes.c_int),
    ("eps", ctypes.c_double),
    ("s_min", ctypes.c_double),
    ("mu_tol", ctypes.c_double),
    ("mu_maxit", ctypes.c_int),
    ("fd_clip", ctypes.c_double),
    ("gl_tol", ctypes.c_double),
    ("gl_maxit", ctypes.c_int),
    ("m_norm_cut", ctypes.c_double),
    ("nthreads", ctypes.c_int),
]
gdft_ncmag_lkag_res._fields_ = [
    ("j_iso", ctypes.c_double),
    ("j_tensor", (ctypes.c_double * 9)),
    ("j_sym", (ctypes.c_double * 9)),
    ("dmi", (ctypes.c_double * 3)),
]
gdft_ncmag_scf_res._fields_ = [
    ("e_tot", ctypes.c_double),
    ("e_band", ctypes.c_double),
    ("e_dc", ctypes.c_double),
    ("e_ent", ctypes.c_double),
    ("mu", ctypes.c_double),
    ("m_tot", (ctypes.c_double * 3)),
    ("residual", ctypes.c_double),
    ("n_iter", ctypes.c_int),
    ("converged", ctypes.c_int),
]
gdft_negf_cfg._fields_ = [
    ("sr_tol", ctypes.c_double),
    ("sr_max_iter", ctypes.c_int),
    ("eta", ctypes.c_double),
    ("eta_dev", ctypes.c_double),
    ("temp_k", ctypes.c_double),
    ("n_quad", ctypes.c_int),
    ("fermi_cut", ctypes.c_double),
    ("spin_deg", ctypes.c_double),
    ("gl_tol", ctypes.c_double),
    ("gl_max_iter", ctypes.c_int),
    ("bose_taylor", ctypes.c_double),
    ("exp_clamp", ctypes.c_double),
    ("nthreads", ctypes.c_int),
]
gdft_neo_cfg._fields_ = [
    ("n_qprot", ctypes.c_int),
    ("qprot_idx", ctypes.POINTER(ctypes.c_int)),
    ("p_basis", ctypes.c_int),
    ("use_epc17_2", ctypes.c_int),
    ("do_mp2", ctypes.c_int),
    ("do_tddft", ctypes.c_int),
    ("tddft_nstates", ctypes.c_int),
    ("do_grad", ctypes.c_int),
    ("max_iter", ctypes.c_int),
    ("nthreads", ctypes.c_int),
    ("tol", ctypes.c_double),
    ("p_mass", ctypes.c_double),
]
gdft_neo_local_ctx._fields_ = [
    ("n_qprot", ctypes.c_int),
    ("n_grid_tot", ctypes.c_int),
    ("prot_atom_idx", ctypes.POINTER(ctypes.c_int)),
    ("e_shell_list", ctypes.POINTER(ctypes.c_int)),
    ("e_shell_ptr", ctypes.POINTER(ctypes.c_int)),
    ("gpts_list", ctypes.POINTER(ctypes.c_int)),
    ("gpts_ptr", ctypes.POINTER(ctypes.c_int)),
    ("r_cut_prot", ctypes.c_double),
]
gdft_neo_res._fields_ = [
    ("converged", ctypes.c_int),
    ("iters", ctypes.c_int),
    ("n_pbas", ctypes.c_int),
    ("e_neo", ctypes.c_double),
    ("e_epc", ctypes.c_double),
    ("e_mp2_ee", ctypes.c_double),
    ("e_mp2_ep", ctypes.c_double),
    ("e_mp2_pp", ctypes.c_double),
    ("e_mp2_tot", ctypes.c_double),
    ("p_kin", ctypes.c_double),
    ("p_eps", ctypes.POINTER(ctypes.c_double)),
    ("grad", ctypes.POINTER(ctypes.c_double)),
    ("tddft_n", ctypes.c_int),
    ("tddft_e", ctypes.POINTER(ctypes.c_double)),
]
gdft_nlr_beta_res._fields_ = [
    ("omega1", ctypes.c_double),
    ("omega2", ctypes.c_double),
    ("alpha_w1", (ctypes.c_double * 9)),
    ("alpha_w2", (ctypes.c_double * 9)),
    ("alpha_ws", (ctypes.c_double * 9)),
    ("beta", (ctypes.c_double * 27)),
    ("beta_vec", (ctypes.c_double * 3)),
    ("beta_tot", ctypes.c_double),
]
gdft_nlr_cfg._fields_ = [
    ("resp_tol", ctypes.c_double),
    ("resp_max_iter", ctypes.c_int),
    ("resp_subspace", ctypes.c_int),
    ("n_states", ctypes.c_int),
    ("damping", ctypes.c_double),
    ("gauge", ctypes.c_int),
    ("res_slop", ctypes.c_double),
    ("diag_flr", ctypes.c_double),
    ("dir_flr", ctypes.c_double),
    ("rank_flr", ctypes.c_double),
    ("xc_fd_step", ctypes.c_double),
    ("mcd_deg_cut", ctypes.c_double),
    ("op_cap", ctypes.c_int),
    ("tk_blk", ctypes.c_int),
    ("xc_blk", ctypes.c_int),
    ("freq_cut", ctypes.c_double),
    ("freq_eq", ctypes.c_double),
    ("origin", (ctypes.c_double * 3)),
    ("use_origin", ctypes.c_int),
    ("nthreads", ctypes.c_int),
]
gdft_nlr_gamma_res._fields_ = [
    ("alpha", (ctypes.c_double * 9)),
    ("beta", (ctypes.c_double * 27)),
    ("gamma", (ctypes.c_double * 81)),
    ("gamma_iso", ctypes.c_double),
]
gdft_nlr_ord_res._fields_ = [
    ("omega", ctypes.c_double),
    ("g_prime", (ctypes.c_double * 9)),
    ("beta_opt", ctypes.c_double),
    ("alpha_iso", ctypes.c_double),
]
gdft_nlr_spec_res._fields_ = [
    ("n_states", ctypes.c_int),
    ("exc_e", ctypes.POINTER(ctypes.c_double)),
    ("osc", ctypes.POINTER(ctypes.c_double)),
    ("rot_len", ctypes.POINTER(ctypes.c_double)),
    ("rot_vel", ctypes.POINTER(ctypes.c_double)),
    ("tpa_tensor", ctypes.POINTER(ctypes.c_double)),
    ("tpa_lin", ctypes.POINTER(ctypes.c_double)),
    ("tpa_circ", ctypes.POINTER(ctypes.c_double)),
    ("mcd_b", ctypes.POINTER(ctypes.c_double)),
]
gdft_nmr_pes._fields_ = [
    ("n_modes", ctypes.c_int),
    ("n_gh", ctypes.c_int),
    ("n_pairs", ctypes.c_int),
    ("pair_ij", ctypes.POINTER(ctypes.c_int)),
    ("wnum_cm", ctypes.POINTER(ctypes.c_double)),
    ("gh_x", ctypes.POINTER(ctypes.c_double)),
    ("gh_w", ctypes.POINTER(ctypes.c_double)),
    ("v1_grid", ctypes.POINTER(ctypes.c_double)),
    ("v2_grid", ctypes.POINTER(ctypes.c_double)),
]
gdft_oniom_spec._fields_ = [
    ("nlayers", ctypes.c_int),
    ("embed", ctypes.c_int),
    ("funcs", (ctypes.POINTER(gdft_func) * 3)),
    ("bases", (ctypes.c_char_p * 3)),
    ("elems", (ctypes.POINTER(gdft_elem) * 3)),
    ("nelems", (ctypes.c_int * 3)),
    ("nddo", (ctypes.c_int * 3)),
    ("layer", ctypes.POINTER(ctypes.c_int)),
    ("link_host", ctypes.POINTER(ctypes.c_int)),
    ("link_z", ctypes.POINTER(ctypes.c_int)),
    ("link_scale", ctypes.POINTER(ctypes.c_double)),
]
gdft_opt_cfg._fields_ = [
    ("ts", ctypes.c_int),
    ("conical", ctypes.c_int),
    ("max_steps", ctypes.c_int),
    ("max_step", ctypes.c_double),
    ("fmax", ctypes.c_double),
    ("frms", ctypes.c_double),
    ("dmax", ctypes.c_double),
    ("drms", ctypes.c_double),
    ("calcfc", ctypes.c_int),
    ("root", ctypes.c_int),
    ("root_tda", ctypes.c_int),
    ("mods", ctypes.POINTER(gdft_mod)),
    ("nmods", ctypes.c_int),
]
gdft_opt_gpr_cfg._fields_ = [
    ("max_steps", ctypes.c_int),
    ("ts", ctypes.c_int),
    ("fmax_tol", ctypes.c_double),
    ("trust_rad", ctypes.c_double),
    ("max_std", ctypes.c_double),
    ("length_scale", ctypes.c_double),
    ("pes", gdft_pes_cb),
    ("pes_ctx", ctypes.c_void_p),
]
gdft_opt_model._fields_ = [
    ("nq", ctypes.c_int),
    ("neig", ctypes.c_int),
    ("nbx", ctypes.c_int),
    ("crd", ctypes.POINTER(gdft_coord)),
    ("q", ctypes.POINTER(ctypes.c_double)),
    ("grad", ctypes.POINTER(ctypes.c_double)),
    ("dq", ctypes.POINTER(ctypes.c_double)),
    ("hess", ctypes.POINTER(ctypes.c_double)),
    ("eig", ctypes.POINTER(ctypes.c_double)),
    ("bx_cart", ctypes.POINTER(ctypes.c_double)),
    ("bx_int", ctypes.POINTER(ctypes.c_double)),
    ("lambda", ctypes.c_double),
    ("trust", ctypes.c_double),
    ("scale", ctypes.c_double),
    ("pred", ctypes.c_double),
    ("de", ctypes.c_double),
    ("depred", ctypes.c_double),
]
gdft_opt_res._fields_ = [
    ("natm", ctypes.c_int),
    ("converged", ctypes.c_int),
    ("nsteps", ctypes.c_int),
    ("e_tot", ctypes.c_double),
    ("grad_max", ctypes.c_double),
    ("xyz_out", ctypes.POINTER(ctypes.c_double)),
    ("grad_out", ctypes.POINTER(ctypes.c_double)),
    ("ckpt", gdft_ckpt),
]
gdft_opt_step._fields_ = [
    ("step", ctypes.c_int),
    ("maxstep", ctypes.c_int),
    ("iters", ctypes.c_int),
    ("scf_unconv", ctypes.c_int),
    ("opt_conv", ctypes.c_double),
    ("energy", ctypes.c_double),
    ("energy_root", ctypes.c_double),
    ("n_ex", ctypes.c_int),
    ("has_osc", ctypes.c_int),
    ("states", ctypes.POINTER(gdft_state)),
    ("fmax", ctypes.c_double),
    ("frms", ctypes.c_double),
    ("dmax", ctypes.c_double),
    ("drms", ctypes.c_double),
    ("xyz", ctypes.POINTER(ctypes.c_double)),
    ("grad", ctypes.POINTER(ctypes.c_double)),
    ("converged", ctypes.c_int),
    ("model", ctypes.POINTER(gdft_opt_model)),
    ("res", ctypes.POINTER(gdft_res)),
]
gdft_path_cfg._fields_ = [
    ("n_images", ctypes.c_int),
    ("max_iter", ctypes.c_int),
    ("ci_start", ctypes.c_int),
    ("use_tric", ctypes.c_int),
    ("k_spring", ctypes.c_double),
    ("fmax_tol", ctypes.c_double),
    ("max_step", ctypes.c_double),
    ("nthreads", ctypes.c_int),
    ("pes", gdft_pes_cb),
    ("pes_ctx", ctypes.c_void_p),
]
gdft_path_res._fields_ = [
    ("converged", ctypes.c_int),
    ("iters", ctypes.c_int),
    ("ts_idx", ctypes.c_int),
    ("e_ts", ctypes.c_double),
    ("max_force", ctypes.c_double),
]
gdft_pbc_dfpt_cfg._fields_ = [
    ("disp_bohr", ctypes.c_double),
    ("loto_dir", (ctypes.c_double * 3)),
]
gdft_pbc_dfpt_coarse._fields_ = [
    ("natm_uc", ctypes.c_int),
    ("nq1", ctypes.c_int),
    ("nq2", ctypes.c_int),
    ("nq3", ctypes.c_int),
    ("n_q_coarse", ctypes.c_int),
    ("tv", (ctypes.c_double * 9)),
    ("mass_amu", ctypes.POINTER(ctypes.c_double)),
    ("xyz_uc", ctypes.POINTER(ctypes.c_double)),
    ("q_coarse", ctypes.POINTER(ctypes.c_double)),
    ("dyn_re", ctypes.POINTER(ctypes.c_double)),
    ("dyn_im", ctypes.POINTER(ctypes.c_double)),
    ("z_born", ctypes.POINTER(ctypes.c_double)),
    ("eps_inf", (ctypes.c_double * 9)),
]
gdft_pbc_dfpt_res._fields_ = [
    ("natm", ctypes.c_int),
    ("nq", ctypes.c_int),
    ("freqs_cm", ctypes.POINTER(ctypes.c_double)),
    ("dyn_re", ctypes.POINTER(ctypes.c_double)),
    ("dyn_im", ctypes.POINTER(ctypes.c_double)),
    ("z_born", ctypes.POINTER(ctypes.c_double)),
    ("eps_inf", (ctypes.c_double * 9)),
    ("loto_freqs_cm", ctypes.POINTER(ctypes.c_double)),
]
gdft_pbc_ifc._fields_ = [
    ("natm_uc", ctypes.c_int),
    ("n_ws_r", ctypes.c_int),
    ("ws_r", ctypes.POINTER(ctypes.c_int)),
    ("ws_wgt", ctypes.POINTER(ctypes.c_double)),
    ("ifc_sr", ctypes.POINTER(ctypes.c_double)),
    ("mass_amu", ctypes.POINTER(ctypes.c_double)),
    ("xyz_uc", ctypes.POINTER(ctypes.c_double)),
    ("z_born", ctypes.POINTER(ctypes.c_double)),
    ("eps_inf", (ctypes.c_double * 9)),
    ("tv", (ctypes.c_double * 9)),
    ("bvec", (ctypes.c_double * 9)),
    ("cell_vol", ctypes.c_double),
    ("has_polar", ctypes.c_int),
]
gdft_pbc_isdf._fields_ = [
    ("n_ip", ctypes.c_int64),
    ("n_ao", ctypes.c_int64),
    ("n_grid", ctypes.c_int64),
    ("n_k_ibz", ctypes.c_int64),
    ("n_k_full", ctypes.c_int64),
    ("nk1", ctypes.c_int),
    ("nk2", ctypes.c_int),
    ("nk3", ctypes.c_int),
    ("tv", (ctypes.c_double * 9)),
    ("bvec", (ctypes.c_double * 9)),
    ("cell_vol", ctypes.c_double),
    ("r_ip", ctypes.POINTER(ctypes.c_double)),
    ("u_ip_re", ctypes.POINTER(ctypes.c_double)),
    ("u_ip_im", ctypes.POINTER(ctypes.c_double)),
    ("m_q_re", ctypes.POINTER(ctypes.c_double)),
    ("m_q_im", ctypes.POINTER(ctypes.c_double)),
    ("k_to_ibz", ctypes.POINTER(ctypes.c_int)),
    ("ibz_wgt", ctypes.POINTER(ctypes.c_double)),
    ("madelung_xi", ctypes.c_double),
    ("eps_inf", (ctypes.c_double * 9)),
]
gdft_pbc_posthf_cfg._fields_ = [
    ("nk", (ctypes.c_int * 3)),
    ("n_omega", ctypes.c_int),
    ("do_mp2", ctypes.c_int),
    ("do_rpa", ctypes.c_int),
    ("do_gw", ctypes.c_int),
]
gdft_pbc_posthf_res._fields_ = [
    ("nk", ctypes.c_int),
    ("e_hf", ctypes.c_double),
    ("e_kmp2", ctypes.c_double),
    ("e_krpa", ctypes.c_double),
    ("qp_homo", ctypes.c_double),
    ("qp_lumo", ctypes.c_double),
    ("gw_gap", ctypes.c_double),
    ("bse_e1", ctypes.c_double),
    ("eps_head", ctypes.c_double),
]
gdft_pg._fields_ = [
    ("name", (ctypes.c_char * 8)),
    ("abel", (ctypes.c_char * 8)),
    ("conc", (ctypes.c_char * 8)),
    ("nop", ctypes.c_int),
    ("nabel", ctypes.c_int),
    ("nconc", ctypes.c_int),
    ("linear", ctypes.c_int),
    ("dof", ctypes.c_int),
    ("frame", (ctypes.c_char * 160)),
    ("ctr", (ctypes.c_double * 3)),
    ("rot", (ctypes.c_double * 9)),
    ("aop", ((ctypes.c_int * 3) * 8)),
]
gdft_pg_orb._fields_ = [
    ("natm", ctypes.c_int),
    ("nabel", ctypes.c_int),
    ("nu", ctypes.c_int64),
    ("nx_u", ctypes.c_int64),
    ("u_map", ctypes.POINTER(ctypes.c_int)),
    ("rep_atm", ctypes.POINTER(ctypes.c_int)),
    ("atm_orbit", ctypes.POINTER(ctypes.c_int)),
    ("atm_g", ctypes.POINTER(ctypes.c_int)),
    ("perm", ctypes.POINTER(ctypes.c_int)),
    ("r_mat", ctypes.POINTER(ctypes.c_double)),
]
gdft_prop._fields_ = [
    ("eps", ctypes.POINTER(ctypes.c_double)),
    ("irr", ctypes.POINTER(ctypes.c_int)),
    ("cond", ctypes.POINTER(ctypes.c_double)),
    ("cap", ctypes.c_int),
    ("nmo", ctypes.c_int),
    ("nocc", ctypes.c_int),
    ("guess", ctypes.POINTER(ctypes.c_int)),
    ("nirr", ctypes.c_int),
    ("irr_name", ((ctypes.c_char * 4) * 8)),
    ("prod", ((ctypes.c_ubyte * 8) * 8)),
    ("eps_b", ctypes.POINTER(ctypes.c_double)),
    ("irr_b", ctypes.POINTER(ctypes.c_int)),
    ("guess_b", ctypes.POINTER(ctypes.c_int)),
    ("spin", ctypes.POINTER(ctypes.c_double)),
    ("mopop", ctypes.POINTER(ctypes.c_double)),
    ("nbeta", ctypes.c_int),
    ("nspin", ctypes.c_int),
    ("sym_ke", (ctypes.c_double * 8)),
    ("ke", ctypes.c_double),
    ("en", ctypes.c_double),
    ("r2", ctypes.c_double),
    ("mom", (ctypes.c_double * 34)),
]
gdft_prop_cfg._fields_ = [
    ("flags", ctypes.c_int),
    ("nmr_tol", ctypes.c_double),
]
gdft_prop_res._fields_ = [
    ("natm", ctypes.c_int),
    ("flags", ctypes.c_int),
    ("dip", (ctypes.c_double * 3)),
    ("mulliken", ctypes.POINTER(ctypes.c_double)),
    ("nmr_iso", ctypes.POINTER(ctypes.c_double)),
    ("nmr_aniso", ctypes.POINTER(ctypes.c_double)),
    ("esp_q", ctypes.POINTER(ctypes.c_double)),
]
gdft_qmc_cfg._fields_ = [
    ("n_walkers", ctypes.c_int),
    ("n_blocks", ctypes.c_int),
    ("n_steps_block", ctypes.c_int),
    ("n_equil_blocks", ctypes.c_int),
    ("vmc_step", ctypes.c_double),
    ("dmc_dt", ctypes.c_double),
    ("seed", ctypes.c_uint64),
    ("use_jastrow", ctypes.c_int),
    ("jastrow_b_ud", ctypes.c_double),
    ("jastrow_b_uu", ctypes.c_double),
    ("jastrow_c_en", ctypes.c_double),
    ("jastrow_d_en", ctypes.c_double),
    ("jastrow_sr_step", ctypes.c_double),
    ("jastrow_sr_reg", ctypes.c_double),
    ("jastrow_sr_iter", ctypes.c_int),
    ("dmc_et_damp", ctypes.c_double),
    ("ao_exp_cut", ctypes.c_double),
    ("r_min", ctypes.c_double),
    ("det_min", ctypes.c_double),
    ("init_retries", ctypes.c_int),
    ("jastrow_b_min", ctypes.c_double),
    ("jastrow_b_max", ctypes.c_double),
    ("jastrow_c_max", ctypes.c_double),
    ("sr_pivot_cut", ctypes.c_double),
    ("sr_ess_min", ctypes.c_double),
    ("sr_diag_shift", ctypes.c_double),
    ("sr_bt_steps", ctypes.c_int),
    ("sr_bt_scale", ctypes.c_double),
    ("dmc_ecut_min", ctypes.c_double),
    ("dmc_ecut_scale", ctypes.c_double),
    ("dmc_exp_clamp", ctypes.c_double),
]
gdft_qmc_res._fields_ = [
    ("energy", ctypes.c_double),
    ("stderr_e", ctypes.c_double),
    ("var_e", ctypes.c_double),
    ("accept_rate", ctypes.c_double),
    ("e_trial", ctypes.c_double),
    ("jastrow_b_ud", ctypes.c_double),
    ("jastrow_b_uu", ctypes.c_double),
    ("jastrow_c_en", ctypes.c_double),
    ("n_samples", ctypes.c_int),
]
gdft_ref._fields_ = [
    ("open", ctypes.c_void_p),
    ("fock", ctypes.c_void_p),
    ("resp", ctypes.c_void_p),
    ("grad", ctypes.c_void_p),
    ("close", ctypes.c_void_p),
]
gdft_res._fields_ = [
    ("energy", ctypes.c_double),
    ("e_corr", ctypes.c_double),
    ("s2", ctypes.c_double),
    ("s2a", ctypes.c_double),
    ("grad_max", ctypes.c_double),
    ("stab_eig", ctypes.c_double),
    ("stab_unstable", ctypes.c_int),
    ("energy_root", ctypes.c_double),
    ("grad", ctypes.POINTER(ctypes.c_double)),
    ("nac_vec", ctypes.POINTER(ctypes.c_double)),
    ("prop", ctypes.POINTER(gdft_prop)),
    ("freq", ctypes.POINTER(gdft_freq)),
    ("spec", ctypes.POINTER(gdft_spec)),
    ("chg_grad", ctypes.POINTER(ctypes.c_double)),
    ("states", ctypes.POINTER(gdft_state)),
    ("state_cap", ctypes.c_int),
    ("n_ex", ctypes.c_int),
    ("has_osc", ctypes.c_int),
    ("td_unconv", ctypes.c_int),
    ("iters", ctypes.c_int),
    ("scf_unconv", ctypes.c_int),
    ("nmo", ctypes.c_int64),
    ("s_kept", ctypes.c_double),
    ("s_dropped", ctypes.c_double),
    ("scf_rmsd", ctypes.c_double),
    ("scf_etol", ctypes.c_double),
    ("steps", ctypes.c_int),
    ("converged", ctypes.c_int),
    ("ck_fail", ctypes.c_int),
    ("gradchk_err", ctypes.c_double),
    ("smd_cds", ctypes.c_double),
    ("e_disp", ctypes.c_double),
    ("stage_ms", (ctypes.c_double * 9)),
]
gdft_revolve_ctx._fields_ = [
    ("n_steps", ctypes.c_int),
    ("n_ckpts", ctypes.c_int),
    ("state_doubles", ctypes.c_int64),
    ("ckpt_buf", ctypes.POINTER(ctypes.c_double)),
    ("ckpt_step", ctypes.POINTER(ctypes.c_int)),
    ("cur_step", ctypes.c_int),
    ("target_rev", ctypes.c_int),
    ("phase", ctypes.c_int),
    ("n_fwd_evals", ctypes.c_int),
]
gdft_rism3d_cfg._fields_ = [
    ("ngrid", ctypes.c_int),
    ("box_bohr", ctypes.c_double),
    ("temp_k", ctypes.c_double),
    ("tol", ctypes.c_double),
    ("max_iter", ctypes.c_int),
    ("nthreads", ctypes.c_int),
    ("fixed_origin", ctypes.c_int),
    ("origin", (ctypes.c_double * 3)),
]
gdft_rism3d_res._fields_ = [
    ("converged", ctypes.c_int),
    ("iters", ctypes.c_int),
    ("residual", ctypes.c_double),
    ("dg_solv_ha", ctypes.c_double),
    ("dg_solv_kcal", ctypes.c_double),
]
gdft_rpc_ctx._fields_ = [
    ("natm", ctypes.c_int),
    ("n_beads", ctypes.c_int),
    ("n_contract", ctypes.c_int),
    ("beta_au", ctypes.c_double),
    ("t_mat", ctypes.POINTER(ctypes.c_double)),
    ("q_beads", ctypes.POINTER(ctypes.c_double)),
    ("p_beads", ctypes.POINTER(ctypes.c_double)),
]
gdft_rpmd_cfg._fields_ = [
    ("nbeads", ctypes.c_int),
    ("nsteps", ctypes.c_int),
    ("dt_fs", ctypes.c_double),
    ("temp_k", ctypes.c_double),
    ("tau_cent", ctypes.c_double),
    ("rng_seed", ctypes.c_uint64),
    ("nthreads", ctypes.c_int),
    ("pes", gdft_pes_cb),
    ("pes_ctx", ctypes.c_void_p),
]
gdft_rpmd_res._fields_ = [
    ("steps", ctypes.c_int),
    ("avg_ekin_vir", ctypes.c_double),
    ("avg_ekin_prim", ctypes.c_double),
    ("avg_epot", ctypes.c_double),
    ("avg_temp_k", ctypes.c_double),
]
gdft_rt_cfg._fields_ = [
    ("dt", ctypes.c_double),
    ("n_steps", ctypes.c_int64),
    ("pc_tol", ctypes.c_double),
    ("pc_max_iter", ctypes.c_int),
    ("propagator", ctypes.c_int),
    ("field_type", ctypes.c_int),
    ("field_amp", ctypes.c_double),
    ("field_pol", (ctypes.c_double * 3)),
    ("field_omega", ctypes.c_double),
    ("field_t0", ctypes.c_double),
    ("field_sigma", ctypes.c_double),
    ("field_chirp", ctypes.c_double),
    ("field_phase", ctypes.c_double),
    ("damp_gamma", ctypes.c_double),
    ("ehrenfest", ctypes.c_int),
    ("nuc_stride", ctypes.c_int),
    ("scf_tol", ctypes.c_double),
    ("df_chunk", ctypes.c_int),
    ("eig_cut", ctypes.c_double),
    ("norm_cut", ctypes.c_double),
    ("im_cut", ctypes.c_double),
    ("xc_dens_cut", ctypes.c_double),
    ("nthreads", ctypes.c_int),
    ("vel_init", ctypes.POINTER(ctypes.c_double)),
]
gdft_rt_res._fields_ = [
    ("nao", ctypes.c_int64),
    ("nocc", ctypes.c_int64),
    ("n_steps", ctypes.c_int64),
    ("n_freq", ctypes.c_int64),
    ("e_init", ctypes.c_double),
    ("e_final", ctypes.c_double),
    ("max_energy_drift", ctypes.c_double),
    ("max_trace_err", ctypes.c_double),
    ("max_herm_err", ctypes.c_double),
    ("max_idemp_err", ctypes.c_double),
    ("pc_unconv_steps", ctypes.c_int),
    ("time", ctypes.POINTER(ctypes.c_double)),
    ("dipole", ctypes.POINTER(ctypes.c_double)),
    ("energy", ctypes.POINTER(ctypes.c_double)),
    ("kin_energy", ctypes.POINTER(ctypes.c_double)),
    ("field", ctypes.POINTER(ctypes.c_double)),
    ("freq", ctypes.POINTER(ctypes.c_double)),
    ("sigma", ctypes.POINTER(ctypes.c_double)),
    ("strength", ctypes.POINTER(ctypes.c_double)),
    ("hhg", ctypes.POINTER(ctypes.c_double)),
    ("dm_re", ctypes.POINTER(ctypes.c_double)),
    ("dm_im", ctypes.POINTER(ctypes.c_double)),
    ("xyz_traj", ctypes.POINTER(ctypes.c_double)),
    ("vel_traj", ctypes.POINTER(ctypes.c_double)),
]
gdft_sapt_cfg._fields_ = [
    ("cphf_tol", ctypes.c_double),
    ("cphf_res_slop", ctypes.c_double),
    ("cphf_diag_flr", ctypes.c_double),
    ("cphf_dir_flr", ctypes.c_double),
    ("cphf_rank_flr", ctypes.c_double),
    ("denom_flr", ctypes.c_double),
    ("cphf_max_iter", ctypes.c_int),
    ("cphf_subspace", ctypes.c_int),
    ("freeze_core", ctypes.c_int),
    ("level", ctypes.c_int),
    ("use_delta_hf", ctypes.c_int),
    ("exch_s2", ctypes.c_int),
    ("nthreads", ctypes.c_int),
]
gdft_sapt_in._fields_ = [
    ("nao", ctypes.c_int64),
    ("nfit", ctypes.c_int64),
    ("oa", ctypes.c_int64),
    ("va", ctypes.c_int64),
    ("ncore_a", ctypes.c_int64),
    ("ob", ctypes.c_int64),
    ("vb", ctypes.c_int64),
    ("ncore_b", ctypes.c_int64),
    ("ca_o", ctypes.POINTER(ctypes.c_double)),
    ("ca_v", ctypes.POINTER(ctypes.c_double)),
    ("ea_o", ctypes.POINTER(ctypes.c_double)),
    ("ea_v", ctypes.POINTER(ctypes.c_double)),
    ("cb_o", ctypes.POINTER(ctypes.c_double)),
    ("cb_v", ctypes.POINTER(ctypes.c_double)),
    ("eb_o", ctypes.POINTER(ctypes.c_double)),
    ("eb_v", ctypes.POINTER(ctypes.c_double)),
    ("ovlp", ctypes.POINTER(ctypes.c_double)),
    ("va_nuc", ctypes.POINTER(ctypes.c_double)),
    ("vb_nuc", ctypes.POINTER(ctypes.c_double)),
    ("df_b", ctypes.POINTER(ctypes.c_double)),
    ("enuc_ab", ctypes.c_double),
    ("e_hf_int", ctypes.c_double),
]
gdft_scan_cfg._fields_ = [
    ("relaxed", ctypes.c_int),
    ("mods", ctypes.POINTER(gdft_mod)),
    ("nmods", ctypes.c_int),
    ("max_cycle", ctypes.c_int),
    ("gtol", ctypes.c_double),
]
gdft_scan_res._fields_ = [
    ("natm", ctypes.c_int),
    ("npts", ctypes.c_int),
    ("coords", ctypes.POINTER(ctypes.c_double)),
    ("energies", ctypes.POINTER(ctypes.c_double)),
    ("xyz_pts", ctypes.POINTER(ctypes.c_double)),
]
gdft_scf_cfg._fields_ = [
    ("method", ctypes.c_int),
    ("xc", ctypes.c_char_p),
    ("conv_tol", ctypes.c_double),
    ("max_cycle", ctypes.c_int),
    ("qc", ctypes.c_int),
    ("fermi", ctypes.c_double),
    ("level_shift", ctypes.c_double),
    ("grid_level", ctypes.c_int),
    ("density_fit", ctypes.c_int),
    ("aux_basis", ctypes.c_char_p),
    ("cosx", ctypes.c_int),
    ("rel", ctypes.c_int),
    ("disp", ctypes.c_int),
    ("disp_s6", ctypes.c_double),
    ("disp_s8", ctypes.c_double),
    ("disp_a1", ctypes.c_double),
    ("disp_a2", ctypes.c_double),
    ("solv_model", ctypes.c_int),
    ("solvent", ctypes.c_char_p),
    ("solv_eps", ctypes.c_double),
    ("solv_eps_inf", ctypes.c_double),
    ("efield", (ctypes.c_double * 3)),
    ("guess_mix", ctypes.c_int),
    ("nosymm", ctypes.c_int),
    ("nthreads", ctypes.c_int),
    ("device", ctypes.c_int),
    ("grid_prune_tol", ctypes.c_double),
    ("xc_ao_cut", ctypes.c_double),
    ("xc_dens_cut", ctypes.c_double),
    ("xc_fxc_cut", ctypes.c_double),
    ("scf_e_tol", ctypes.c_double),
    ("diis_space", ctypes.c_int),
    ("diis_cmax", ctypes.c_double),
    ("scf_inc_max", ctypes.c_int),
    ("dfit_tol", ctypes.c_double),
    ("dfit_metric_tol", ctypes.c_double),
    ("dfit_grad_tol", ctypes.c_double),
    ("cosx_screen_tol", ctypes.c_double),
    ("becke_cut", ctypes.c_double),
]
gdft_sella_cfg._fields_ = [
    ("dof", ctypes.c_int),
    ("max_iter", ctypes.c_int),
    ("diag_iter", ctypes.c_int),
    ("nthreads", ctypes.c_int),
    ("tol_gmax", ctypes.c_double),
    ("tol_grms", ctypes.c_double),
    ("trust_r", ctypes.c_double),
    ("fd_step", ctypes.c_double),
]
gdft_sella_ctx._fields_ = [
    ("dim_ic", ctypes.c_int),
    ("max_ritz", ctypes.c_int),
    ("trust_r", ctypes.c_double),
    ("use_nddo_precond", ctypes.c_int),
    ("h_approx", ctypes.POINTER(ctypes.c_double)),
    ("ritz_v", ctypes.POINTER(ctypes.c_double)),
    ("q_prev", ctypes.POINTER(ctypes.c_double)),
    ("g_prev", ctypes.POINTER(ctypes.c_double)),
    ("ts_mode", ctypes.POINTER(ctypes.c_double)),
    ("eig_min", ctypes.c_double),
    ("has_prev", ctypes.c_int),
]
gdft_sella_res._fields_ = [
    ("converged", ctypes.c_int),
    ("iters", ctypes.c_int),
    ("n_evals", ctypes.c_int),
    ("e_final", ctypes.c_double),
    ("gmax_final", ctypes.c_double),
    ("grms_final", ctypes.c_double),
    ("min_eig", ctypes.c_double),
    ("sec_eig", ctypes.c_double),
]
gdft_sh._fields_ = [
    ("l", ctypes.c_int),
    ("nprim", ctypes.c_int),
    ("nctr", ctypes.c_int),
    ("expn", ctypes.POINTER(ctypes.c_double)),
    ("coeffs", ctypes.POINTER(ctypes.c_double)),
]
gdft_shci_opts._fields_ = [
    ("n_act_e", ctypes.c_int),
    ("n_act_o", ctypes.c_int),
    ("eps1", ctypes.c_double),
    ("eps2", ctypes.c_double),
    ("max_dets", ctypes.c_int),
    ("max_iter", ctypes.c_int),
    ("n_roots", ctypes.c_int),
]
gdft_shci_res._fields_ = [
    ("e_var", ctypes.c_double),
    ("e_pt2", ctypes.c_double),
    ("e_tot", ctypes.c_double),
    ("n_dets", ctypes.c_int64),
    ("n_pt2_dets", ctypes.c_int64),
]
gdft_soao._fields_ = [
    ("nirr", ctypes.c_int),
    ("nao", ctypes.c_int64),
    ("blk_off", (ctypes.c_int64 * 9)),
    ("blk_n", (ctypes.c_int64 * 8)),
    ("mo_off", (ctypes.c_int64 * 9)),
    ("mo_n", (ctypes.c_int64 * 8)),
    ("chi", ((ctypes.c_int * 8) * 8)),
    ("U_so", ctypes.POINTER(ctypes.c_double)),
    ("ao_perm", ctypes.POINTER(ctypes.c_int64)),
    ("ao_sign", ctypes.POINTER(ctypes.c_byte)),
    ("atm_orbit", ctypes.POINTER(ctypes.c_int)),
    ("rep_atm", ctypes.POINTER(ctypes.c_int)),
    ("orb_mult", ctypes.POINTER(ctypes.c_int)),
    ("natm", ctypes.c_int),
    ("nu", ctypes.c_int),
]
gdft_spatial_grid._fields_ = [
    ("natm", ctypes.c_int),
    ("hmask", ctypes.c_int),
    ("inv_cell", ctypes.c_double),
    ("ox", ctypes.c_double),
    ("oy", ctypes.c_double),
    ("oz", ctypes.c_double),
    ("head", ctypes.POINTER(ctypes.c_int)),
    ("next", ctypes.POINTER(ctypes.c_int)),
    ("cxyz", ctypes.POINTER(ctypes.c_int)),
]
gdft_spec._fields_ = [
    ("nmr_iso", (ctypes.c_double * 512)),
    ("nmr_aniso", (ctypes.c_double * 512)),
    ("epr_aiso", (ctypes.c_double * 512)),
    ("epr_dg", (ctypes.c_double * 3)),
    ("vcd_r", (ctypes.c_double * 1536)),
    ("roa_cid", (ctypes.c_double * 1536)),
    ("nbo_chg", (ctypes.c_double * 512)),
    ("pop_chg", (ctypes.c_double * 512)),
    ("nbo_nbond", ctypes.c_int),
    ("nbo_b_atm", (ctypes.c_int * 1024)),
    ("nbo_b_occ", (ctypes.c_double * 512)),
    ("nbo_e2_max", ctypes.c_double),
    ("diel_eps_inf", ctypes.c_double),
    ("diel_eps_sos", ctypes.c_double),
    ("diel_volume", ctypes.c_double),
    ("diel_eps_atm", (ctypes.c_double * 512)),
    ("boys_spread", ctypes.c_double),
    ("boys_nocc", ctypes.c_int),
    ("boys_iters", ctypes.c_int),
    ("boys_ncent", (ctypes.c_int * 512)),
    ("boys_cent", (ctypes.c_int * 1024)),
]
gdft_stab_cfg._fields_ = [
    ("opt_wfn", ctypes.c_int),
]
gdft_stab_res._fields_ = [
    ("unstable", ctypes.c_int),
    ("lowest_eig", ctypes.c_double),
    ("mf", gdft_mf_res),
]
gdft_state._fields_ = [
    ("ha", ctypes.c_double),
    ("mult", ctypes.c_int),
    ("dip", (ctypes.c_double * 3)),
    ("vel", (ctypes.c_double * 3)),
    ("mag", (ctypes.c_double * 3)),
    ("quad", (ctypes.c_double * 6)),
    ("rot_len", (ctypes.c_double * 3)),
    ("rot_vel", (ctypes.c_double * 3)),
    ("em_angle", ctypes.c_double),
    ("sym", (ctypes.c_char * 8)),
    ("osc", ctypes.c_double),
    ("oscv", ctypes.c_double),
    ("ncont", ctypes.c_int),
    ("cont", (gdft_excont * 50)),
]
gdft_stream_cfg._fields_ = [
    ("qqr_ext_fac", ctypes.c_double),
    ("dtol_fac", ctypes.c_double),
    ("marij_cell_h", ctypes.c_double),
    ("marij_ovlp_max", ctypes.c_double),
    ("marij_mp_fac", ctypes.c_double),
    ("marij_ws", (ctypes.c_double * 5)),
]
gdft_tbls._fields_ = [
    ("natm", ctypes.c_int),
    ("nbas", ctypes.c_int),
    ("n", ctypes.c_int64),
    ("atm", ctypes.POINTER(ctypes.c_int)),
    ("bas", ctypes.POINTER(ctypes.c_int)),
    ("env", ctypes.POINTER(ctypes.c_double)),
    ("ao_offs", ctypes.POINTER(ctypes.c_int64)),
    ("sh_atm", ctypes.POINTER(ctypes.c_int64)),
]
gdft_td_cfg._fields_ = [
    ("tda", ctypes.c_int),
    ("nstates", ctypes.c_int),
    ("mult", ctypes.c_int),
    ("frozen", ctypes.c_int),
    ("conv_tol", ctypes.c_double),
    ("max_cycle", ctypes.c_int),
    ("noneq_solv", ctypes.c_int),
]
gdft_td_iter._fields_ = [
    ("mult", ctypes.c_int),
    ("iter", ctypes.c_int),
    ("dim", ctypes.c_int64),
    ("nnew", ctypes.c_int64),
    ("cap", ctypes.c_int64),
    ("npair", ctypes.c_int64),
    ("nroot", ctypes.c_int),
    ("ha", ctypes.POINTER(ctypes.c_double)),
    ("delta", ctypes.POINTER(ctypes.c_double)),
    ("tol", ctypes.c_double),
    ("done", ctypes.c_int),
]
gdft_td_res._fields_ = [
    ("converged", ctypes.c_int),
    ("nstates", ctypes.c_int),
    ("has_osc", ctypes.c_int),
    ("e_gs", ctypes.c_double),
    ("exc_ha", ctypes.POINTER(ctypes.c_double)),
    ("osc", ctypes.POINTER(ctypes.c_double)),
    ("trans_dip", ctypes.POINTER(ctypes.c_double)),
    ("mult", ctypes.POINTER(ctypes.c_int)),
]
gdft_topo_cfg._fields_ = [
    ("cp_grad_tol", ctypes.c_double),
    ("cp_max_iter", ctypes.c_int),
    ("cp_step_max", ctypes.c_double),
    ("cp_dedup_bohr", ctypes.c_double),
    ("ascent_step", ctypes.c_double),
    ("ascent_step_min", ctypes.c_double),
    ("ascent_max_steps", ctypes.c_int),
    ("elf_rho_cut", ctypes.c_double),
    ("nci_rho_cut", ctypes.c_double),
    ("seed_bond_max", ctypes.c_double),
    ("basin_capture_bohr", ctypes.c_double),
    ("grid_lvl", ctypes.c_int),
    ("batch_size", ctypes.c_int),
    ("rank_tol", ctypes.c_double),
    ("vac_rho_cut", ctypes.c_double),
    ("wt_rho_skip", ctypes.c_double),
    ("jacobi_max_iter", ctypes.c_int),
    ("max_nbr_quad", ctypes.c_int),
    ("bond_disp_bohr", ctypes.c_double),
    ("exp_cut", ctypes.c_double),
    ("cp_rho_cut", ctypes.c_double),
    ("hess_eig_flr", ctypes.c_double),
]
gdft_topo_cp._fields_ = [
    ("xyz", (ctypes.c_double * 3)),
    ("rho", ctypes.c_double),
    ("lap", ctypes.c_double),
    ("eig", (ctypes.c_double * 3)),
    ("ellipticity", ctypes.c_double),
    ("g_kin", ctypes.c_double),
    ("v_pot", ctypes.c_double),
    ("h_tot", ctypes.c_double),
    ("rank", ctypes.c_int),
    ("sig", ctypes.c_int),
    ("kind", ctypes.c_int),
    ("atom_a", ctypes.c_int),
    ("atom_b", ctypes.c_int),
]
gdft_trc_ev._fields_ = [
    ("name", ctypes.c_char_p),
    ("cat", ctypes.c_char_p),
    ("ts", ctypes.c_double),
    ("dur", ctypes.c_double),
    ("tid", ctypes.c_int),
    ("kind", ctypes.c_int),
    ("narg", ctypes.c_int),
    ("key", (ctypes.c_char_p * 3)),
    ("val", (ctypes.c_double * 3)),
]
gdft_trc_stat._fields_ = [
    ("name", ctypes.c_char_p),
    ("cat", ctypes.c_char_p),
    ("cnt", ctypes.c_int64),
    ("total", ctypes.c_double),
    ("self", ctypes.c_double),
]
gdft_tt_vib._fields_ = [
    ("n_modes", ctypes.c_int),
    ("d_modal", ctypes.c_int),
    ("max_rank", ctypes.c_int),
    ("ranks", ctypes.POINTER(ctypes.c_int)),
    ("mode_order", ctypes.POINTER(ctypes.c_int)),
    ("cores", ctypes.POINTER(ctypes.POINTER(ctypes.c_double))),
]
gdft_tt_vib_cfg._fields_ = [
    ("d_modal", ctypes.c_int),
    ("max_rank", ctypes.c_int),
    ("n_sweeps", ctypes.c_int),
    ("n_states", ctypes.c_int),
    ("target_cm", ctypes.c_double),
]
gdft_vibronic_cfg._fields_ = [
    ("nmodes", ctypes.c_int),
    ("spec_type", ctypes.c_int),
    ("n_fft", ctypes.c_int),
    ("nthreads", ctypes.c_int),
    ("use_ht", ctypes.c_int),
    ("temp_k", ctypes.c_double),
    ("e_00", ctypes.c_double),
    ("gamma_hwhm", ctypes.c_double),
    ("sigma_gauss", ctypes.c_double),
    ("dt", ctypes.c_double),
    ("w_init", ctypes.POINTER(ctypes.c_double)),
    ("w_final", ctypes.POINTER(ctypes.c_double)),
    ("J_dusch", ctypes.POINTER(ctypes.c_double)),
    ("K_shift", ctypes.POINTER(ctypes.c_double)),
    ("mu_0", (ctypes.c_double * 3)),
    ("m_0", (ctypes.c_double * 3)),
    ("dmu_dq", ctypes.POINTER(ctypes.c_double)),
]
gdft_vibronic_ctx._fields_ = [
    ("n_modes_tot", ctypes.c_int),
    ("n_loc", ctypes.c_int),
    ("n_fft", ctypes.c_int),
    ("temp_k", ctypes.c_double),
    ("dt_au", ctypes.c_double),
    ("e_ad_au", ctypes.c_double),
    ("gamma_l", ctypes.c_double),
    ("sigma_g", ctypes.c_double),
    ("w_gs_loc", ctypes.POINTER(ctypes.c_double)),
    ("w_es_loc", ctypes.POINTER(ctypes.c_double)),
    ("j_loc", ctypes.POINTER(ctypes.c_double)),
    ("k_loc", ctypes.POINTER(ctypes.c_double)),
    ("w_gs_spec", ctypes.POINTER(ctypes.c_double)),
    ("w_es_spec", ctypes.POINTER(ctypes.c_double)),
    ("k_spec", ctypes.POINTER(ctypes.c_double)),
    ("mu0", (ctypes.c_double * 3)),
    ("dmu_dq", ctypes.POINTER(ctypes.c_double)),
]
gdft_vibronic_res._fields_ = [
    ("n_pts", ctypes.c_int),
    ("fc_00", ctypes.c_double),
    ("moment_0", ctypes.c_double),
    ("moment_1", ctypes.c_double),
    ("omega", ctypes.POINTER(ctypes.c_double)),
    ("intensity", ctypes.POINTER(ctypes.c_double)),
]
gdft_vscf_cfg._fields_ = [
    ("nmodes", ctypes.c_int),
    ("n_grid", ctypes.c_int),
    ("n_modals", ctypes.c_int),
    ("max_exc", ctypes.c_int),
    ("max_sum", ctypes.c_int),
    ("n_states", ctypes.c_int),
    ("mr_order", ctypes.c_int),
    ("max_iter", ctypes.c_int),
    ("nthreads", ctypes.c_int),
    ("tol", ctypes.c_double),
    ("omega", ctypes.POINTER(ctypes.c_double)),
]
gdft_vscf_res._fields_ = [
    ("nmodes", ctypes.c_int),
    ("n_states", ctypes.c_int),
    ("vci_dim", ctypes.c_int),
    ("vscf_iters", ctypes.c_int),
    ("zpe_harm", ctypes.c_double),
    ("zpe_vscf", ctypes.c_double),
    ("zpe_vmp2", ctypes.c_double),
    ("zpe_vci", ctypes.c_double),
    ("fund_vscf", ctypes.POINTER(ctypes.c_double)),
    ("fund_vmp2", ctypes.POINTER(ctypes.c_double)),
    ("fund_vci", ctypes.POINTER(ctypes.c_double)),
    ("vci_e", ctypes.POINTER(ctypes.c_double)),
    ("vci_cm", ctypes.POINTER(ctypes.c_double)),
]
gdft_wann_ahc_res._fields_ = [
    ("sigma", (ctypes.c_double * 9)),
    ("sigma_e2h", (ctypes.c_double * 9)),
    ("omega_int", (ctypes.c_double * 9)),
]
gdft_wann_cfg._fields_ = [
    ("conv_tol", ctypes.c_double),
    ("dis_tol", ctypes.c_double),
    ("max_iter", ctypes.c_int),
    ("dis_max_iter", ctypes.c_int),
    ("step", ctypes.c_double),
    ("mix", ctypes.c_double),
    ("smear", ctypes.c_double),
    ("fd_disp", ctypes.c_double),
    ("fd_strain", ctypes.c_double),
    ("use_cg", ctypes.c_int),
    ("nthreads", ctypes.c_int),
    ("dis_win_min", ctypes.c_double),
    ("dis_win_max", ctypes.c_double),
    ("dis_froz_min", ctypes.c_double),
    ("dis_froz_max", ctypes.c_double),
    ("eps", ctypes.c_double),
    ("deg_tol", ctypes.c_double),
    ("shell_tol", ctypes.c_double),
    ("zero_tol", ctypes.c_double),
    ("shell_sv_tol", ctypes.c_double),
    ("shell_res_tol", ctypes.c_double),
    ("grad_tol", ctypes.c_double),
]
gdft_wann_chern_res._fields_ = [
    ("chern", ctypes.c_double),
    ("chern_int", ctypes.c_int),
    ("max_plaq", ctypes.c_double),
    ("area_bz", ctypes.c_double),
]
gdft_wann_dis_res._fields_ = [
    ("omega_i", ctypes.c_double),
    ("iters", ctypes.c_int),
    ("converged", ctypes.c_int),
]
gdft_wann_pol_res._fields_ = [
    ("berry_phase", (ctypes.c_double * 3)),
    ("pol_el", (ctypes.c_double * 3)),
    ("pol_ion", (ctypes.c_double * 3)),
    ("pol_tot", (ctypes.c_double * 3)),
    ("pol_quant", (ctypes.c_double * 9)),
    ("volume", ctypes.c_double),
]
gdft_wann_res._fields_ = [
    ("omega_total", ctypes.c_double),
    ("omega_i", ctypes.c_double),
    ("omega_d", ctypes.c_double),
    ("omega_od", ctypes.c_double),
    ("grad_norm", ctypes.c_double),
    ("iters", ctypes.c_int),
    ("converged", ctypes.c_int),
]
gdft_wann_z2_res._fields_ = [
    ("z2", ctypes.c_int),
    ("winding", ctypes.c_double),
    ("max_gap", ctypes.c_double),
]
gdft_warm._fields_ = [
    ("dens", ctypes.POINTER(ctypes.c_double)),
    ("size", ctypes.c_int64),
]
gdft_wf_plan._fields_ = [
    ("mol", ctypes.POINTER(gdft_mol_spec)),
    ("default_scf", ctypes.POINTER(gdft_scf_cfg)),
    ("steps", ctypes.POINTER(gdft_wf_step)),
    ("nsteps", ctypes.c_int),
    ("has_init_hess", ctypes.c_int),
]
gdft_wf_res._fields_ = [
    ("nsteps", ctypes.c_int),
    ("completed", ctypes.c_int),
    ("natm", ctypes.c_int),
    ("final_xyz", ctypes.POINTER(ctypes.c_double)),
    ("steps", ctypes.POINTER(gdft_wf_step_out)),
]
gdft_wf_step._fields_ = [
    ("id", ctypes.c_char_p),
    ("kind", ctypes.c_int),
    ("depends_on", ctypes.c_int),
    ("pass_geom", ctypes.c_int),
    ("pass_wfn", ctypes.c_int),
    ("scf", ctypes.POINTER(gdft_scf_cfg)),
    ("grad", ctypes.POINTER(gdft_grad_cfg)),
    ("hess", ctypes.POINTER(gdft_hess_cfg)),
    ("mp2", ctypes.POINTER(gdft_mp2_cfg)),
    ("cc", ctypes.POINTER(gdft_cc_cfg)),
    ("td", ctypes.POINTER(gdft_td_cfg)),
    ("cas", ctypes.POINTER(gdft_cas_cfg)),
    ("opt", ctypes.POINTER(gdft_opt_cfg)),
    ("irc", ctypes.POINTER(gdft_irc_cfg)),
    ("scan", ctypes.POINTER(gdft_scan_cfg)),
    ("stab", ctypes.POINTER(gdft_stab_cfg)),
    ("prop", ctypes.POINTER(gdft_prop_cfg)),
]
gdft_wf_step_out._fields_ = [
    ("kind", ctypes.c_int),
    ("status", ctypes.c_int),
    ("converged", ctypes.c_int),
    ("e_tot", ctypes.c_double),
    ("e_corr", ctypes.c_double),
    ("mf", gdft_mf_res),
    ("grad", gdft_grad_res),
    ("hess", gdft_hess_res),
    ("mp2", gdft_mp2_res),
    ("cc", gdft_cc_res),
    ("td", gdft_td_res),
    ("cas", gdft_cas_res),
    ("opt", gdft_opt_res),
    ("irc", gdft_irc_res),
    ("scan", gdft_scan_res),
    ("stab", gdft_stab_res),
    ("prop", gdft_prop_res),
]
gdft_wtmetad_cfg._fields_ = [
    ("dof", ctypes.c_int),
    ("n_cv", ctypes.c_int),
    ("nsteps", ctypes.c_int),
    ("deposit_stride", ctypes.c_int),
    ("nthreads", ctypes.c_int),
    ("dt", ctypes.c_double),
    ("temp_k", ctypes.c_double),
    ("delta_t_k", ctypes.c_double),
    ("hill_h0", ctypes.c_double),
    ("hill_sigma", ctypes.POINTER(ctypes.c_double)),
    ("gamma_langevin", ctypes.c_double),
    ("seed", ctypes.c_uint64),
    ("mass", ctypes.POINTER(ctypes.c_double)),
    ("x0", ctypes.POINTER(ctypes.c_double)),
    ("v0", ctypes.POINTER(ctypes.c_double)),
]
gdft_wtmetad_res._fields_ = [
    ("n_hills", ctypes.c_int),
    ("n_cv", ctypes.c_int),
    ("hill_centers", ctypes.POINTER(ctypes.c_double)),
    ("hill_heights", ctypes.POINTER(ctypes.c_double)),
    ("x_final", ctypes.POINTER(ctypes.c_double)),
    ("v_final", ctypes.POINTER(ctypes.c_double)),
    ("e_bias_final", ctypes.c_double),
]
gdft_xcbas._fields_ = [
    ("ctrs", ctypes.POINTER(ctypes.c_double)),
    ("atoms", ctypes.POINTER(ctypes.c_int64)),
    ("lmom", ctypes.POINTER(ctypes.c_int64)),
    ("prim0", ctypes.POINTER(ctypes.c_int64)),
    ("nprim", ctypes.POINTER(ctypes.c_int64)),
    ("c0", ctypes.POINTER(ctypes.c_int64)),
    ("nctr", ctypes.POINTER(ctypes.c_int64)),
    ("expn", ctypes.POINTER(ctypes.c_double)),
    ("coeffs", ctypes.POINTER(ctypes.c_double)),
    ("min_exp", ctypes.POINTER(ctypes.c_double)),
    ("fn0", ctypes.POINTER(ctypes.c_int64)),
    ("nfn", ctypes.POINTER(ctypes.c_int64)),
    ("nmono", ctypes.POINTER(ctypes.c_int64)),
    ("mpow", ctypes.POINTER(ctypes.c_int64)),
    ("row_offs", ctypes.POINTER(ctypes.c_int64)),
    ("term0", ctypes.POINTER(ctypes.c_int64)),
    ("term_c", ctypes.POINTER(ctypes.c_double)),
    ("term_mono", ctypes.POINTER(ctypes.c_int64)),
    ("term_nr", ctypes.POINTER(ctypes.c_int64)),
    ("nshell", ctypes.c_int64),
    ("nao", ctypes.c_int64),
    ("nmono_tot", ctypes.c_int64),
    ("exp_cut", ctypes.c_double),
    ("cartd", ctypes.c_int64),
]
gdft_xcgrid._fields_ = [
    ("nblk", ctypes.c_int64),
    ("blks", ctypes.POINTER(ctypes.c_int64)),
    ("pts", ctypes.POINTER(ctypes.c_double)),
    ("wts", ctypes.POINTER(ctypes.c_double)),
    ("act", ctypes.POINTER(ctypes.c_int64)),
    ("fns", ctypes.POINTER(ctypes.c_int64)),
    ("starts", ctypes.POINTER(ctypes.c_int64)),
    ("offs", ctypes.POINTER(ctypes.c_int64)),
    ("cache", ctypes.POINTER(ctypes.c_double)),
    ("cache_ord", ctypes.c_int64),
]
gdft_xtb_cfg._fields_ = [
    ("charge", ctypes.c_int),
    ("spin", ctypes.c_int),
    ("max_iter", ctypes.c_int),
    ("nthreads", ctypes.c_int),
    ("diis_max", ctypes.c_int),
    ("bcsr_blk", ctypes.c_int),
    ("ns_maxit", ctypes.c_int),
    ("sp2_maxit", ctypes.c_int),
    ("sp2_degen_iter", ctypes.c_int),
    ("lanczos_k", ctypes.c_int),
    ("fermi_maxit", ctypes.c_int),
    ("fermi_ns_iter", ctypes.c_int),
    ("fermi_max_depth", ctypes.c_int),
    ("hash_cap", ctypes.c_int),
    ("etol", ctypes.c_double),
    ("qtol", ctypes.c_double),
    ("temp_k", ctypes.c_double),
    ("r_tol", ctypes.c_double),
    ("diis_reg", ctypes.c_double),
    ("bcsr_tau", ctypes.c_double),
    ("ns_tol", ctypes.c_double),
    ("ns_damp", ctypes.c_double),
    ("sp2_tol", ctypes.c_double),
    ("sp2_trace_tol", ctypes.c_double),
    ("sp2_degen_tol", ctypes.c_double),
    ("sp2_adapt_scale", ctypes.c_double),
    ("sp2_adapt_cap", ctypes.c_double),
    ("lanczos_tol", ctypes.c_double),
    ("lanczos_pad", ctypes.c_double),
    ("fermi_tol", ctypes.c_double),
    ("fermi_hw_cut", ctypes.c_double),
    ("ovlp_cut", ctypes.c_double),
    ("rep_cut", ctypes.c_double),
]
gdft_xtb_res._fields_ = [
    ("e_tot", ctypes.c_double),
    ("e_h0", ctypes.c_double),
    ("e_scc", ctypes.c_double),
    ("e_rep", ctypes.c_double),
    ("e_disp", ctypes.c_double),
    ("dipole", (ctypes.c_double * 3)),
    ("iters", ctypes.c_int),
    ("converged", ctypes.c_int),
    ("nao", ctypes.c_int),
]
gjf_iop._fields_ = [
    ("ov", ctypes.c_int),
    ("op", ctypes.c_int),
    ("val", ctypes.c_int),
]
gjf_mod._fields_ = [
    ("kind", ctypes.c_int),
    ("atm", (ctypes.c_int * 4)),
    ("nsteps", ctypes.c_int),
    ("step", ctypes.c_double),
    ("x", (gdft_mexop * 48)),
    ("nx", ctypes.c_int),
]
gjf_job._fields_ = [
    ("nproc", ctypes.c_int),
    ("route", (ctypes.c_char * 1024)),
    ("title", (ctypes.c_char * 1024)),
    ("chk", (ctypes.c_char * 1024)),
    ("oldchk", (ctypes.c_char * 1024)),
    ("link0", (ctypes.c_char * 1024)),
    ("func", ctypes.c_int),
    ("spin_flag", ctypes.c_int),
    ("unres", ctypes.c_int),
    ("rohf", ctypes.c_int),
    ("basis", ctypes.c_char_p),
    ("label", ctypes.c_char_p),
    ("work", ctypes.c_int),
    ("level", ctypes.c_int),
    ("geom", ctypes.c_int),
    ("nstates", ctypes.c_int),
    ("tight", ctypes.c_int),
    ("guess_read", ctypes.c_int),
    ("guess_mix", ctypes.c_int),
    ("guess_alter", ctypes.c_int),
    ("n_alter", ctypes.c_int),
    ("opt_restart", ctypes.c_int),
    ("opt_ts", ctypes.c_int),
    ("opt_calcfc", ctypes.c_int),
    ("stab_opt", ctypes.c_int),
    ("irc_dir", ctypes.c_int),
    ("irc_maxpoints", ctypes.c_int),
    ("irc_stepsize", ctypes.c_double),
    ("alter", ((ctypes.c_int * 3) * 64)),
    ("spin", ctypes.c_int),
    ("exc", ctypes.c_int),
    ("root", ctypes.c_int),
    ("full", ctypes.c_int),
    ("td_eq", ctypes.c_int),
    ("nfrozen", ctypes.c_int),
    ("nosymm", ctypes.c_int),
    ("rel", ctypes.c_int),
    ("disp", ctypes.c_int),
    ("cas_elec", ctypes.c_int),
    ("cas_orb", ctypes.c_int),
    ("cc_maxcyc", ctypes.c_int),
    ("eom_maxcyc", ctypes.c_int),
    ("cas_maxcyc", ctypes.c_int),
    ("cas_conv", ctypes.c_double),
    ("cas_nroot", ctypes.c_int),
    ("cc_tol", ctypes.c_double),
    ("eom_conv", ctypes.c_double),
    ("cphf_maxit", ctypes.c_int),
    ("cphf_conv", ctypes.c_double),
    ("dfit_tol", ctypes.c_double),
    ("dfit_metric_tol", ctypes.c_double),
    ("nzcore", ctypes.c_int),
    ("freq", ctypes.c_int),
    ("raman", ctypes.c_int),
    ("temp", ctypes.c_double),
    ("press", ctypes.c_double),
    ("freq_scale", ctypes.c_double),
    ("solvent", ctypes.POINTER(gjf_solvent)),
    ("cpcm", ctypes.c_int),
    ("smd", ctypes.c_int),
    ("cartd", ctypes.c_int),
    ("gfinput", ctypes.c_int),
    ("gfprint", ctypes.c_int),
    ("scf_maxit", ctypes.c_int),
    ("opt_maxit", ctypes.c_int),
    ("scf_qc", ctypes.c_int),
    ("grid_lvl", ctypes.c_int),
    ("scf_conv", ctypes.c_double),
    ("opt_maxtot", ctypes.c_int),
    ("opt_maxstep", ctypes.c_double),
    ("scf_fermi", ctypes.c_double),
    ("efield", (ctypes.c_double * 3)),
    ("charge", ctypes.c_int),
    ("mult", ctypes.c_int),
    ("natm", ctypes.c_int),
    ("zmatrix", ctypes.c_int),
    ("mol", ctypes.c_char_p),
    ("mol_len", ctypes.c_size_t),
    ("connectivity", ctypes.c_int),
    ("gen", ctypes.c_char_p),
    ("pseudo", ctypes.c_int),
    ("ecp", ctypes.c_char_p),
    ("z", (ctypes.c_int * 512)),
    ("ghost", (ctypes.c_int * 512)),
    ("ncore", (ctypes.c_int * 512)),
    ("xyz", (ctypes.c_double * 1536)),
    ("xyz2", (ctypes.c_double * 1536)),
    ("xyz3", (ctypes.c_double * 1536)),
    ("mods", (gjf_mod * 16)),
    ("nmods", ctypes.c_int),
    ("scan_mode", ctypes.c_int),
    ("gic", ctypes.c_int),
    ("prop_flags", ctypes.c_int),
    ("charge_flag", ctypes.c_int),
    ("nchg", ctypes.c_int),
    ("chg_xyz", (ctypes.c_double * 768)),
    ("chg_q", (ctypes.c_double * 256)),
    ("oniom_layers", ctypes.c_int),
    ("oniom_embed", ctypes.c_int),
    ("oniom_func", (ctypes.c_int * 3)),
    ("oniom_scale", ctypes.c_double),
    ("oniom_basis", (ctypes.c_char_p * 3)),
    ("oniom_layer", (ctypes.c_int * 512)),
    ("oniom_link_host", (ctypes.c_int * 512)),
    ("oniom_link_z", (ctypes.c_int * 512)),
    ("oniom_link_scale", (ctypes.c_double * 512)),
    ("md_maxpt", ctypes.c_int),
    ("md_nvt", ctypes.c_int),
    ("md_readv", ctypes.c_int),
    ("admp_mass", ctypes.c_double),
    ("md_dke", ctypes.c_double),
    ("md_rtemp", ctypes.c_double),
    ("md_ntraj", ctypes.c_int),
    ("int_acc2e", ctypes.c_double),
    ("int_ecpacc", ctypes.c_double),
    ("int_basistransform", ctypes.c_double),
    ("vpt2_k11min", ctypes.c_double),
    ("vpt2_k11mini", ctypes.c_double),
    ("vpt2_k12min", ctypes.c_double),
    ("vpt2_k13min", ctypes.c_double),
    ("vpt2_k13mini", ctypes.c_double),
    ("vpt2_k22min", ctypes.c_double),
    ("vpt2_reddim_n", ctypes.c_int),
    ("vpt2_reddim_idx", (ctypes.c_int * 1536)),
    ("polar_step", ctypes.c_double),
    ("pop_thresh", ctypes.c_double),
    ("pop_mo", ctypes.c_int),
    ("solv_surface", ctypes.c_int),
    ("md_step", ctypes.c_double),
    ("md_temp", ctypes.c_double),
    ("md_vel", (ctypes.c_double * 1536)),
    ("n_tv", ctypes.c_int),
    ("pbc_nk", ctypes.c_int),
    ("pbc_ncell_dft", ctypes.c_int),
    ("pbc_ncell_max", ctypes.c_int),
    ("pbc_ncell_min", ctypes.c_int),
    ("pbc_cell_range", ctypes.c_double),
    ("tv", (ctypes.c_double * 9)),
    ("freq_isotopes", ctypes.c_int),
    ("freq_anharm", ctypes.c_int),
    ("freq_fc", ctypes.c_int),
    ("nac", ctypes.c_int),
    ("opt_conical", ctypes.c_int),
    ("counterpoise", ctypes.c_int),
    ("frag_count", ctypes.c_int),
    ("iso_mass", (ctypes.c_double * 512)),
    ("frag_idx", (ctypes.c_int * 512)),
    ("frag_chg", (ctypes.c_int * 16)),
    ("frag_mult", (ctypes.c_int * 16)),
    ("external_cmd", (ctypes.c_char * 1024)),
    ("scrf_mode", ctypes.c_int),
    ("out_wfn", ctypes.c_int),
    ("cube_kind", ctypes.c_int),
    ("eps_ovr", ctypes.c_double),
    ("eps_inf_ovr", ctypes.c_double),
    ("scrf_read", ctypes.c_int),
    ("smd_ovr_mask", ctypes.c_int),
    ("smd_a_ovr", ctypes.c_double),
    ("smd_b_ovr", ctypes.c_double),
    ("smd_g_ovr", ctypes.c_double),
    ("smd_phi_ovr", ctypes.c_double),
    ("smd_psi_ovr", ctypes.c_double),
    ("solv_a0", ctypes.c_double),
    ("solv_rsolv", ctypes.c_double),
    ("solv_rmin", ctypes.c_double),
    ("solv_nsph", ctypes.c_int),
    ("solv_sphere_on_h", ctypes.c_int),
    ("scrf_extra", ctypes.c_int),
    ("solv_nextra", ctypes.c_int),
    ("solv_extra_xyz", (ctypes.c_double * 768)),
    ("solv_extra_rad", (ctypes.c_double * 256)),
    ("solv_radii_model", ctypes.c_int),
    ("solv_radii_scale", ctypes.c_double),
    ("solv_maxextit", ctypes.c_int),
    ("solv_qconv", ctypes.c_double),
    ("solv_pdens", ctypes.c_double),
    ("nmr_sel", ctypes.c_int),
    ("nmr_nsel", ctypes.c_int),
    ("nmr_sel_idx", (ctypes.c_int * 512)),
    ("iops", (gjf_iop * 64)),
    ("niops", ctypes.c_int),
    ("iop_custom", ctypes.c_int),
    ("iop_hfx", ctypes.c_double),
    ("iop_sr_hfx", ctypes.c_double),
    ("iop_lr_hfx", ctypes.c_double),
    ("iop_omega", ctypes.c_double),
    ("iop_dfx", (ctypes.c_double * 4)),
    ("iop_pt2", ctypes.c_double),
    ("opt_conv", ctypes.c_double),
    ("opt_hess_upd", ctypes.c_int),
    ("opt_cart", ctypes.c_int),
    ("opt_noeigentest", ctypes.c_int),
    ("scf_noconv", ctypes.c_int),
    ("scf_diis_max", ctypes.c_int),
    ("scf_diis_mode", ctypes.c_int),
    ("scf_vshift", ctypes.c_double),
    ("disp_ovr_mask", ctypes.c_int),
    ("disp_s6", ctypes.c_double),
    ("disp_s8", ctypes.c_double),
    ("disp_a1", ctypes.c_double),
    ("disp_a2", ctypes.c_double),
    ("guess_mode", ctypes.c_int),
    ("pop_level", ctypes.c_int),
    ("freq_hpmodes", ctypes.c_int),
    ("freq_noprint_fc", ctypes.c_int),
    ("td_print_cut", ctypes.c_double),
    ("td_conv", ctypes.c_double),
    ("td_maxit", ctypes.c_int),
    ("no_archive", ctypes.c_int),
    ("iop_print_dist", ctypes.c_int),
]
gjf_solvent._fields_ = [
    ("name", ctypes.c_char_p),
    ("eps", ctypes.c_double),
    ("index", ctypes.c_double),
    ("alpha", ctypes.c_double),
    ("beta", ctypes.c_double),
    ("gamma", ctypes.c_double),
    ("phi", ctypes.c_double),
    ("psi", ctypes.c_double),
]
pg_class._fields_ = [
    ("label", ctypes.c_char_p),
    ("symbol", ctypes.c_char_p),
    ("count", ctypes.c_int),
    ("operations", ctypes.POINTER(ctypes.c_int)),
]
pg_class_geom._fields_ = [
    ("kind", ctypes.c_char_p),
    ("relation", ctypes.c_char_p),
    ("coordinate", ctypes.c_char_p),
    ("count", ctypes.c_int),
    ("lines", ctypes.c_int),
    ("both", ctypes.c_int),
    ("order", ctypes.c_int),
    ("nwithin", ctypes.c_int),
    ("ncontaining", ctypes.c_int),
    ("angle", ctypes.c_double),
    ("within", ctypes.POINTER(ctypes.c_int)),
    ("containing", ctypes.POINTER(ctypes.c_int)),
]
pg_classes._fields_ = [
    ("v", ctypes.POINTER(pg_class)),
    ("n", ctypes.c_int),
]
pg_config._fields_ = [
    ("occupied", ctypes.c_int),
    ("virtual_", ctypes.c_int),
    ("amplitude", ctypes.c_double),
]
pg_cube._fields_ = [
    ("comment", (ctypes.c_char_p * 2)),
    ("natom", ctypes.c_int),
    ("nval", ctypes.c_int),
    ("angstrom", ctypes.c_int),
    ("origin", (ctypes.c_double * 3)),
    ("axis", ((ctypes.c_double * 3) * 3)),
    ("n", (ctypes.c_int * 3)),
    ("z", ctypes.POINTER(ctypes.c_int)),
    ("charge", ctypes.POINTER(ctypes.c_double)),
    ("xyz", ctypes.POINTER(ctypes.c_double)),
    ("nid", ctypes.c_int),
    ("ids", ctypes.POINTER(ctypes.c_int)),
    ("ndata", ctypes.c_size_t),
    ("data", ctypes.POINTER(ctypes.c_double)),
]
pg_cube_stats._fields_ = [
    ("minimum", ctypes.c_double),
    ("maximum", ctypes.c_double),
    ("sum", ctypes.c_double),
    ("integral", ctypes.c_double),
    ("boundary_max", ctypes.c_double),
    ("finite", ctypes.c_int),
]
pg_element._fields_ = [
    ("kind", ctypes.c_int),
    ("direction", (ctypes.c_double * 3)),
    ("order", ctypes.c_int),
    ("operation", ctypes.c_int),
    ("symmetry_class", ctypes.c_int),
]
pg_fchk._fields_ = [
    ("title", ctypes.c_char_p),
    ("type", ctypes.c_char_p),
    ("method", ctypes.c_char_p),
    ("basis", ctypes.c_char_p),
    ("rec", ctypes.POINTER(pg_frec)),
    ("nrec", ctypes.c_size_t),
    ("hash", ctypes.POINTER(ctypes.c_int)),
    ("nhash", ctypes.c_int),
]
pg_frec._fields_ = [
    ("name", ctypes.c_char_p),
    ("type", ctypes.c_char),
    ("array", ctypes.c_int),
    ("n", ctypes.c_size_t),
    ("i", ctypes.POINTER(ctypes.c_int64)),
    ("r", ctypes.POINTER(ctypes.c_double)),
]
pg_geom._fields_ = [
    ("natom", ctypes.c_int),
    ("numbers", ctypes.POINTER(ctypes.c_int64)),
    ("xyz", ctypes.POINTER(ctypes.c_double)),
]
pg_group._fields_ = [
    ("name", ctypes.c_char_p),
    ("order", ctypes.c_int),
    ("natom", ctypes.c_int),
    ("nirrep", ctypes.c_int),
    ("linear", ctypes.c_int),
    ("planar", ctypes.c_int),
    ("operations", ctypes.POINTER(ctypes.c_double)),
    ("permutations", ctypes.POINTER(ctypes.c_int)),
    ("frame", (ctypes.c_double * 9)),
    ("normal", (ctypes.c_double * 3)),
    ("irreps", ctypes.POINTER(pg_irrep)),
]
pg_irc._fields_ = [
    ("natom", ctypes.c_int),
    ("npoint", ctypes.c_int),
    ("numbers", ctypes.POINTER(ctypes.c_int64)),
    ("xyz", ctypes.POINTER(ctypes.c_double)),
    ("coordinate", ctypes.POINTER(ctypes.c_double)),
    ("energy", ctypes.POINTER(ctypes.c_double)),
    ("gradient", ctypes.POINTER(ctypes.c_double)),
    ("rms", ctypes.POINTER(ctypes.c_double)),
]
pg_irrep._fields_ = [
    ("label", ctypes.c_char_p),
    ("dimension", ctypes.c_int),
    ("characters", ctypes.POINTER(ctypes.c_double)),
    ("dipole", ctypes.c_char_p),
]
pg_kv._fields_ = [
    ("k", ctypes.c_char_p),
    ("v", ctypes.POINTER(pg_val)),
]
pg_logopt._fields_ = [
    ("job_id", ctypes.c_char_p),
    ("process_id", ctypes.c_long),
    ("expected_jobs", ctypes.c_int),
]
pg_match._fields_ = [
    ("b", (ctypes.c_size_t * 12)),
    ("e", (ctypes.c_size_t * 12)),
]
pg_matrix._fields_ = [
    ("m", ctypes.POINTER(ctypes.c_double)),
    ("rows", ctypes.c_int),
    ("cols", ctypes.c_int),
    ("labels", ctypes.POINTER(ctypes.c_char_p)),
    ("end", ctypes.c_size_t),
]
pg_npy._fields_ = [
    ("name", ctypes.c_char_p),
    ("ndim", ctypes.c_int),
    ("shape", (ctypes.c_size_t * 4)),
    ("n", ctypes.c_size_t),
    ("data", ctypes.POINTER(ctypes.c_double)),
]
pg_npz._fields_ = [
    ("v", ctypes.POINTER(pg_npy)),
    ("n", ctypes.c_int),
]
pg_orbset._fields_ = [
    ("first", ctypes.c_int),
    ("count", ctypes.c_int),
    ("energy", ctypes.c_double),
    ("occupied", ctypes.c_int),
    ("homo", ctypes.c_int),
    ("irrep", ctypes.c_int),
    ("number", ctypes.c_int),
    ("character", ctypes.c_char_p),
    ("matrices", ctypes.POINTER(ctypes.c_double)),
    ("components", ctypes.POINTER(ctypes.c_char_p)),
    ("rotation", ctypes.POINTER(ctypes.c_double)),
]
pg_orbsym._fields_ = [
    ("group", ctypes.POINTER(pg_group)),
    ("sets", ctypes.POINTER(pg_orbset)),
    ("nset", ctypes.c_int),
]
pg_span._fields_ = [
    ("s", ctypes.c_char_p),
    ("n", ctypes.c_size_t),
]
pg_text._fields_ = [
    ("s", ctypes.c_char_p),
    ("n", ctypes.c_size_t),
    ("off", ctypes.POINTER(ctypes.c_size_t)),
    ("nl", ctypes.c_size_t),
]
pg_vib._fields_ = [
    ("geom", pg_geom),
    ("nmode", ctypes.c_int),
    ("frequency", ctypes.POINTER(ctypes.c_double)),
    ("mass", ctypes.POINTER(ctypes.c_double)),
    ("constant", ctypes.POINTER(ctypes.c_double)),
    ("intensity", ctypes.POINTER(ctypes.c_double)),
    ("modes", ctypes.POINTER(ctypes.c_double)),
]

def _bind():
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_core_orbs"):
        fn = getattr(LIB_G16, "g16_core_orbs")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_func_close"):
        fn = getattr(LIB_G16, "g16_func_close")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(g16_func)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_func_get"):
        fn = getattr(LIB_G16, "g16_func_get")
        fn.restype = ctypes.POINTER(gdft_func)
        fn.argtypes = [ctypes.POINTER(g16_func), ctypes.c_int]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_func_open"):
        fn = getattr(LIB_G16, "g16_func_open")
        fn.restype = ctypes.POINTER(g16_func)
        fn.argtypes = [ctypes.c_int]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_job_init"):
        fn = getattr(LIB_G16, "g16_job_init")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gjf_job), ctypes.POINTER(g16_func), ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_parse_mem"):
        fn = getattr(LIB_G16, "g16_parse_mem")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_char_p, ctypes.POINTER(gjf_job), ctypes.POINTER(gdft_diag)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_run_gjf_mem"):
        fn = getattr(LIB_G16, "g16_run_gjf_mem")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(gdft_diag)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_symbol"):
        fn = getattr(LIB_G16, "g16_symbol")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_3body"):
        fn = getattr(LIB_GDFT, "gdft_3body")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_3c_blk_grad"):
        fn = getattr(LIB_GDFT, "gdft_3c_blk_grad")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_3c_blks"):
        fn = getattr(LIB_GDFT, "gdft_3c_blks")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_3c_deriv"):
        fn = getattr(LIB_GDFT, "gdft_3c_deriv")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_3c_full"):
        fn = getattr(LIB_GDFT, "gdft_3c_full")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_3c_grad"):
        fn = getattr(LIB_GDFT, "gdft_3c_grad")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_3c_mirror"):
        fn = getattr(LIB_GDFT, "gdft_3c_mirror")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_3c_pack"):
        fn = getattr(LIB_GDFT, "gdft_3c_pack")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_3c_pack_d"):
        fn = getattr(LIB_GDFT, "gdft_3c_pack_d")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_3c_stream_set_cfg"):
        fn = getattr(LIB_GDFT, "gdft_3c_stream_set_cfg")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(gdft_stream_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_3c_wts"):
        fn = getattr(LIB_GDFT, "gdft_3c_wts")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_act_pairs"):
        fn = getattr(LIB_GDFT, "gdft_act_pairs")
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_double, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_active_opt_free"):
        fn = getattr(LIB_GDFT, "gdft_active_opt_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_active_opt_ctx)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_active_opt_init"):
        fn = getattr(LIB_GDFT, "gdft_active_opt_init")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_active_opt_ctx), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_active_opt_update_dirty"):
        fn = getattr(LIB_GDFT, "gdft_active_opt_update_dirty")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_active_opt_ctx), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ad_basis_eri_fd"):
        fn = getattr(LIB_GDFT, "gdft_ad_basis_eri_fd")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ad_eri_full"):
        fn = getattr(LIB_GDFT, "gdft_ad_eri_full")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ad_implicit_vjp"):
        fn = getattr(LIB_GDFT, "gdft_ad_implicit_vjp")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_adc2_df"):
        fn = getattr(LIB_GDFT, "gdft_adc2_df")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_adc2_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_afqmc_cfg_init"):
        fn = getattr(LIB_GDFT, "gdft_afqmc_cfg_init")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_afqmc_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_afqmc_local_energy"):
        fn = getattr(LIB_GDFT, "gdft_afqmc_local_energy")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_afqmc_in), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_afqmc_run"):
        fn = getattr(LIB_GDFT, "gdft_afqmc_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_afqmc_in), ctypes.POINTER(gdft_afqmc_cfg), ctypes.POINTER(gdft_afqmc_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_aims_res_free"):
        fn = getattr(LIB_GDFT, "gdft_aims_res_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_aims_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_aims_run"):
        fn = getattr(LIB_GDFT, "gdft_aims_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_aims_cfg), gdft_na_pes_fn, ctypes.c_void_p, ctypes.POINTER(gdft_aims_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_almo_cfg_init"):
        fn = getattr(LIB_GDFT, "gdft_almo_cfg_init")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_almo_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_almo_run"):
        fn = getattr(LIB_GDFT, "gdft_almo_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(gdft_almo_cfg), ctypes.POINTER(gdft_almo_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ana_mov3"):
        fn = getattr(LIB_GDFT, "gdft_ana_mov3")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_anharm_a2f"):
        fn = getattr(LIB_GDFT, "gdft_anharm_a2f")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_anharm_cfg), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_anharm_cfg_init"):
        fn = getattr(LIB_GDFT, "gdft_anharm_cfg_init")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_anharm_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_anharm_eliashberg"):
        fn = getattr(LIB_GDFT, "gdft_anharm_eliashberg")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(gdft_anharm_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_anharm_epw_interp"):
        fn = getattr(LIB_GDFT, "gdft_anharm_epw_interp")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_anharm_cfg), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_anharm_fc3_asr"):
        fn = getattr(LIB_GDFT, "gdft_anharm_fc3_asr")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(gdft_anharm_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_anharm_fc4_asr"):
        fn = getattr(LIB_GDFT, "gdft_anharm_fc4_asr")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_anharm_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_anharm_gruneisen"):
        fn = getattr(LIB_GDFT, "gdft_anharm_gruneisen")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_anharm_cfg), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_anharm_kappa_rta"):
        fn = getattr(LIB_GDFT, "gdft_anharm_kappa_rta")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_anharm_cfg), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_anharm_linewidth"):
        fn = getattr(LIB_GDFT, "gdft_anharm_linewidth")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_anharm_cfg), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_anharm_sscha_eval"):
        fn = getattr(LIB_GDFT, "gdft_anharm_sscha_eval")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_anharm_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_anharm_sscha_sample"):
        fn = getattr(LIB_GDFT, "gdft_anharm_sscha_sample")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(gdft_anharm_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_anharm_sscha_solve"):
        fn = getattr(LIB_GDFT, "gdft_anharm_sscha_solve")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, gdft_anharm_force_fn, ctypes.c_void_p, ctypes.POINTER(gdft_anharm_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_anharm_tc_ad"):
        fn = getattr(LIB_GDFT, "gdft_anharm_tc_ad")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_anharm_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_api_batch_run"):
        fn = getattr(LIB_GDFT, "gdft_api_batch_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(gdft_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_api_ddcosmo_vjp"):
        fn = getattr(LIB_GDFT, "gdft_api_ddcosmo_vjp")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_api_dlpack_view"):
        fn = getattr(LIB_GDFT, "gdft_api_dlpack_view")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(gdft_dlpack_view)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_api_mp2_vjp"):
        fn = getattr(LIB_GDFT, "gdft_api_mp2_vjp")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_api_opt_vjp"):
        fn = getattr(LIB_GDFT, "gdft_api_opt_vjp")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_api_scf_vjp"):
        fn = getattr(LIB_GDFT, "gdft_api_scf_vjp")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_api_tddft_vjp"):
        fn = getattr(LIB_GDFT, "gdft_api_tddft_vjp")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_atom_extents"):
        fn = getattr(LIB_GDFT, "gdft_atom_extents")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_double, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_atom_srcs"):
        fn = getattr(LIB_GDFT, "gdft_atom_srcs")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_autoaux_build"):
        fn = getattr(LIB_GDFT, "gdft_autoaux_build")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_elem), ctypes.POINTER(gdft_elem)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_autoaux_free"):
        fn = getattr(LIB_GDFT, "gdft_autoaux_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_elem)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_axis_tbls"):
        fn = getattr(LIB_GDFT, "gdft_axis_tbls")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bas_eval"):
        fn = getattr(LIB_GDFT, "gdft_bas_eval")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bas_fn"):
        fn = getattr(LIB_GDFT, "gdft_bas_fn")
        fn.restype = ctypes.POINTER(ctypes.c_int64)
        fn.argtypes = [ctypes.c_void_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bas_free"):
        fn = getattr(LIB_GDFT, "gdft_bas_free")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bas_maxatm"):
        fn = getattr(LIB_GDFT, "gdft_bas_maxatm")
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.c_void_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bas_new"):
        fn = getattr(LIB_GDFT, "gdft_bas_new")
        fn.restype = ctypes.c_void_p
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bas_proj"):
        fn = getattr(LIB_GDFT, "gdft_bas_proj")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bas_scr"):
        fn = getattr(LIB_GDFT, "gdft_bas_scr")
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bas_sh"):
        fn = getattr(LIB_GDFT, "gdft_bas_sh")
        fn.restype = ctypes.POINTER(ctypes.c_int64)
        fn.argtypes = [ctypes.c_void_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_basis_exists"):
        fn = getattr(LIB_GDFT, "gdft_basis_exists")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_add_sym_slot"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_add_sym_slot")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_bcsr), ctypes.POINTER(gdft_bcsr), ctypes.c_double, ctypes.c_int, ctypes.POINTER(gdft_bcsr)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_axpy"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_axpy")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_double, ctypes.POINTER(gdft_bcsr), ctypes.c_double, ctypes.POINTER(gdft_bcsr), ctypes.c_double, ctypes.POINTER(gdft_bcsr)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_axpy_slot"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_axpy_slot")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_double, ctypes.POINTER(gdft_bcsr), ctypes.c_double, ctypes.POINTER(gdft_bcsr), ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.POINTER(gdft_bcsr)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_commutator"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_commutator")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_bcsr), ctypes.POINTER(gdft_bcsr), ctypes.POINTER(gdft_bcsr), ctypes.c_double, ctypes.POINTER(gdft_bcsr), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_copy"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_copy")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_bcsr), ctypes.POINTER(gdft_bcsr)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_diag_prod"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_diag_prod")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_bcsr), ctypes.POINTER(gdft_bcsr), ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_eye"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_eye")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.POINTER(gdft_bcsr)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_fermi_slot"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_fermi_slot")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.POINTER(gdft_bcsr), ctypes.c_double, ctypes.POINTER(gdft_bcsr_solv_cfg), ctypes.c_int, ctypes.POINTER(gdft_bcsr), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_find_blk"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_find_blk")
        fn.restype = ctypes.POINTER(ctypes.c_double)
        fn.argtypes = [ctypes.POINTER(gdft_bcsr), ctypes.c_int64, ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_frob"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_frob")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.POINTER(gdft_bcsr)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_from_dense"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_from_dense")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(gdft_bcsr)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_gemm"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_gemm")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_bcsr), ctypes.POINTER(gdft_bcsr), ctypes.c_double, ctypes.c_double, ctypes.POINTER(gdft_bcsr), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_gemm_slot"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_gemm_slot")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_bcsr), ctypes.POINTER(gdft_bcsr), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(gdft_bcsr)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_gershgorin"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_gershgorin")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_bcsr), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_get"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_get")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.POINTER(gdft_bcsr), ctypes.c_int64, ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_hl_bounds"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_hl_bounds")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_bcsr), ctypes.POINTER(gdft_bcsr), ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_matvec"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_matvec")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_bcsr), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_max_abs"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_max_abs")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.POINTER(gdft_bcsr)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_save"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_save")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_bcsr), ctypes.c_int, ctypes.POINTER(gdft_bcsr)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_sinvhalf"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_sinvhalf")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_bcsr), ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.POINTER(gdft_bcsr), ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_sinvhalf_slot"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_sinvhalf_slot")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_bcsr), ctypes.POINTER(gdft_bcsr_solv_cfg), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(gdft_bcsr)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_solv_cfg_init"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_solv_cfg_init")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_bcsr_solv_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_sp2"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_sp2")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.POINTER(gdft_bcsr), ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.POINTER(gdft_bcsr), ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_sp2_acc_slot"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_sp2_acc_slot")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.POINTER(gdft_bcsr), ctypes.c_double, ctypes.POINTER(gdft_bcsr_solv_cfg), ctypes.c_int, ctypes.c_int, ctypes.POINTER(gdft_bcsr), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_sp2_bounds_slot"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_sp2_bounds_slot")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.POINTER(gdft_bcsr), ctypes.c_double, ctypes.POINTER(gdft_bcsr_solv_cfg), ctypes.c_int, ctypes.c_int, ctypes.POINTER(gdft_bcsr), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_sp2_slot"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_sp2_slot")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.POINTER(gdft_bcsr), ctypes.c_double, ctypes.POINTER(gdft_bcsr_solv_cfg), ctypes.c_int, ctypes.c_int, ctypes.POINTER(gdft_bcsr)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_spec_bounds"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_spec_bounds")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_bcsr), ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_syrk_slot"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_syrk_slot")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_bcsr), ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(gdft_bcsr), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_to_dense"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_to_dense")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_bcsr), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_trace"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_trace")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.POINTER(gdft_bcsr)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_trace_prod"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_trace_prod")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.POINTER(gdft_bcsr), ctypes.POINTER(gdft_bcsr)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bcsr_transpose"):
        fn = getattr(LIB_GDFT, "gdft_bcsr_transpose")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_bcsr), ctypes.POINTER(gdft_bcsr)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_be_ctx_free"):
        fn = getattr(LIB_GDFT, "gdft_be_ctx_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_be_ctx)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_be_ctx_init"):
        fn = getattr(LIB_GDFT, "gdft_be_ctx_init")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_be_ctx), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(gdft_bcsr), ctypes.c_int, ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_be_l_dmet_run"):
        fn = getattr(LIB_GDFT, "gdft_be_l_dmet_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_bcsr), ctypes.POINTER(gdft_bcsr), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_be_ctx), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_becke"):
        fn = getattr(LIB_GDFT, "gdft_becke")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_becke_grad"):
        fn = getattr(LIB_GDFT, "gdft_becke_grad")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_becke_hess"):
        fn = getattr(LIB_GDFT, "gdft_becke_hess")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_becke_octree"):
        fn = getattr(LIB_GDFT, "gdft_becke_octree")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_becke_pts_d1"):
        fn = getattr(LIB_GDFT, "gdft_becke_pts_d1")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_big_alloc"):
        fn = getattr(LIB_GDFT, "gdft_big_alloc")
        fn.restype = ctypes.c_void_p
        fn.argtypes = [ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_big_free"):
        fn = getattr(LIB_GDFT, "gdft_big_free")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_blas_clamp_enter"):
        fn = getattr(LIB_GDFT, "gdft_blas_clamp_enter")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_blas)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_blas_clamp_leave"):
        fn = getattr(LIB_GDFT, "gdft_blas_clamp_leave")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_blas)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_blk_starts"):
        fn = getattr(LIB_GDFT, "gdft_blk_starts")
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_boys_assign_bonds"):
        fn = getattr(LIB_GDFT, "gdft_boys_assign_bonds")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_boys_centers"):
        fn = getattr(LIB_GDFT, "gdft_boys_centers")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_boys_localize"):
        fn = getattr(LIB_GDFT, "gdft_boys_localize")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_boys_localize_sparse"):
        fn = getattr(LIB_GDFT, "gdft_boys_localize_sparse")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_boys_mulliken_pop"):
        fn = getattr(LIB_GDFT, "gdft_boys_mulliken_pop")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bpcg_step"):
        fn = getattr(LIB_GDFT, "gdft_bpcg_step")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bridge_abi_version"):
        fn = getattr(LIB_GDFT, "gdft_bridge_abi_version")
        fn.restype = ctypes.c_int
        fn.argtypes = []
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bridge_cfg_init"):
        fn = getattr(LIB_GDFT, "gdft_bridge_cfg_init")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_bridge_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bridge_fc2_asr"):
        fn = getattr(LIB_GDFT, "gdft_bridge_fc2_asr")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int32, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_bridge_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bridge_fc3_asr"):
        fn = getattr(LIB_GDFT, "gdft_bridge_fc3_asr")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.c_int64, ctypes.c_int32, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_bridge_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bridge_frame_convert"):
        fn = getattr(LIB_GDFT, "gdft_bridge_frame_convert")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_bridge_frame), ctypes.POINTER(gdft_bridge_frame), ctypes.c_int, ctypes.POINTER(gdft_bridge_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bridge_frame_init"):
        fn = getattr(LIB_GDFT, "gdft_bridge_frame_init")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_bridge_frame), ctypes.c_int32, ctypes.c_int32]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bridge_ipi_bytes"):
        fn = getattr(LIB_GDFT, "gdft_bridge_ipi_bytes")
        fn.restype = ctypes.c_size_t
        fn.argtypes = [ctypes.c_int, ctypes.c_int32, ctypes.c_int32]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bridge_ipi_pack"):
        fn = getattr(LIB_GDFT, "gdft_bridge_ipi_pack")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.c_int32, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint8), ctypes.c_int32, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(gdft_bridge_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bridge_ipi_unpack"):
        fn = getattr(LIB_GDFT, "gdft_bridge_ipi_unpack")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint8), ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(gdft_bridge_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bridge_plumed_bias"):
        fn = getattr(LIB_GDFT, "gdft_bridge_plumed_bias")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int32, ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_bridge_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bridge_scale_forces"):
        fn = getattr(LIB_GDFT, "gdft_bridge_scale_forces")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_double, ctypes.c_int, ctypes.POINTER(gdft_bridge_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bridge_unit_factors"):
        fn = getattr(LIB_GDFT, "gdft_bridge_unit_factors")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bridge_virial_stress"):
        fn = getattr(LIB_GDFT, "gdft_bridge_virial_stress")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(gdft_bridge_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_cas_res_free"):
        fn = getattr(LIB_GDFT, "gdft_cas_res_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_cas_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_cc_res_free"):
        fn = getattr(LIB_GDFT, "gdft_cc_res_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_cc_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_cd_enrich"):
        fn = getattr(LIB_GDFT, "gdft_cd_enrich")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_cd_twostep"):
        fn = getattr(LIB_GDFT, "gdft_cd_twostep")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_double, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_cg_step"):
        fn = getattr(LIB_GDFT, "gdft_cg_step")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chelpg"):
        fn = getattr(LIB_GDFT, "gdft_chelpg")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chem_caxes"):
        fn = getattr(LIB_GDFT, "gdft_chem_caxes")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_void_p, ctypes.c_double, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chem_dmap"):
        fn = getattr(LIB_GDFT, "gdft_chem_dmap")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chem_iaxes"):
        fn = getattr(LIB_GDFT, "gdft_chem_iaxes")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chem_mhess"):
        fn = getattr(LIB_GDFT, "gdft_chem_mhess")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chem_mop"):
        fn = getattr(LIB_GDFT, "gdft_chem_mop")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chem_pexp"):
        fn = getattr(LIB_GDFT, "gdft_chem_pexp")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chem_pmap"):
        fn = getattr(LIB_GDFT, "gdft_chem_pmap")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chem_pred"):
        fn = getattr(LIB_GDFT, "gdft_chem_pred")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chem_xform"):
        fn = getattr(LIB_GDFT, "gdft_chem_xform")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chg_grad"):
        fn = getattr(LIB_GDFT, "gdft_chg_grad")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chg_hess"):
        fn = getattr(LIB_GDFT, "gdft_chg_hess")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chg_params"):
        fn = getattr(LIB_GDFT, "gdft_chg_params")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chg_vpot"):
        fn = getattr(LIB_GDFT, "gdft_chg_vpot")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ckopt_free"):
        fn = getattr(LIB_GDFT, "gdft_ckopt_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_ckopt)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ckpt_free"):
        fn = getattr(LIB_GDFT, "gdft_ckpt_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_ckpt)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ckpt_load"):
        fn = getattr(LIB_GDFT, "gdft_ckpt_load")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_ckpt), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ckpt_save"):
        fn = getattr(LIB_GDFT, "gdft_ckpt_save")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_ckpt), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ckpt_strerror"):
        fn = getattr(LIB_GDFT, "gdft_ckpt_strerror")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_comp_run"):
        fn = getattr(LIB_GDFT, "gdft_comp_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_int, ctypes.POINTER(gdft_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_conv_coul"):
        fn = getattr(LIB_GDFT, "gdft_conv_coul")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_conv_k"):
        fn = getattr(LIB_GDFT, "gdft_conv_k")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_conv_tk"):
        fn = getattr(LIB_GDFT, "gdft_conv_tk")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_core_rep"):
        fn = getattr(LIB_GDFT, "gdft_core_rep")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_corr_solid_cfg_init"):
        fn = getattr(LIB_GDFT, "gdft_corr_solid_cfg_init")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_corr_solid_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_cosmo_rs_run"):
        fn = getattr(LIB_GDFT, "gdft_cosmo_rs_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_cosmo_rs_cfg), ctypes.POINTER(gdft_cosmo_rs_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_cosx_acc"):
        fn = getattr(LIB_GDFT, "gdft_cosx_acc")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_cosx_pairs"):
        fn = getattr(LIB_GDFT, "gdft_cosx_pairs")
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_cosx_sym"):
        fn = getattr(LIB_GDFT, "gdft_cosx_sym")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_cosx_vecs"):
        fn = getattr(LIB_GDFT, "gdft_cosx_vecs")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_coul_ex"):
        fn = getattr(LIB_GDFT, "gdft_coul_ex")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_coul_frc"):
        fn = getattr(LIB_GDFT, "gdft_coul_frc")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_coul_hess"):
        fn = getattr(LIB_GDFT, "gdft_coul_hess")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_coul_op"):
        fn = getattr(LIB_GDFT, "gdft_coul_op")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_coul_vec"):
        fn = getattr(LIB_GDFT, "gdft_coul_vec")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_coupling_dipro"):
        fn = getattr(LIB_GDFT, "gdft_coupling_dipro")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int8), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int8), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_coupling_prune"):
        fn = getattr(LIB_GDFT, "gdft_coupling_prune")
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_csr_free"):
        fn = getattr(LIB_GDFT, "gdft_csr_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_csr)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_csr_matvec"):
        fn = getattr(LIB_GDFT, "gdft_csr_matvec")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_csr), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_csr_rmatvec"):
        fn = getattr(LIB_GDFT, "gdft_csr_rmatvec")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_csr), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ctr_sh"):
        fn = getattr(LIB_GDFT, "gdft_ctr_sh")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ctr_shf"):
        fn = getattr(LIB_GDFT, "gdft_ctr_shf")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_cvs_eomcc_run"):
        fn = getattr(LIB_GDFT, "gdft_cvs_eomcc_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_cvs_res_free"):
        fn = getattr(LIB_GDFT, "gdft_cvs_res_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_cvs_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_cvs_tddft_run"):
        fn = getattr(LIB_GDFT, "gdft_cvs_tddft_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_cvs_cfg), ctypes.POINTER(gdft_cvs_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dav_corr"):
        fn = getattr(LIB_GDFT, "gdft_dav_corr")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dav_gather"):
        fn = getattr(LIB_GDFT, "gdft_dav_gather")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dav_orth"):
        fn = getattr(LIB_GDFT, "gdft_dav_orth")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dav_rpa"):
        fn = getattr(LIB_GDFT, "gdft_dav_rpa")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dav_scatter"):
        fn = getattr(LIB_GDFT, "gdft_dav_scatter")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dav_step"):
        fn = getattr(LIB_GDFT, "gdft_dav_step")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dav_sym_lowest"):
        fn = getattr(LIB_GDFT, "gdft_dav_sym_lowest")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dav_tda"):
        fn = getattr(LIB_GDFT, "gdft_dav_tda")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dcb_scf"):
        fn = getattr(LIB_GDFT, "gdft_dcb_scf")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(gdft_dcb_cint), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_dcb_cfg), ctypes.POINTER(gdft_dcb_res), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dcpscf_solve"):
        fn = getattr(LIB_GDFT, "gdft_dcpscf_solve")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), gdft_dcpscf_g_fn, ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ddcosmo_L1_vec"):
        fn = getattr(LIB_GDFT, "gdft_ddcosmo_L1_vec")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_ddcosmo_t), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ddcosmo_apply_L"):
        fn = getattr(LIB_GDFT, "gdft_ddcosmo_apply_L")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_ddcosmo_t), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ddcosmo_free"):
        fn = getattr(LIB_GDFT, "gdft_ddcosmo_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_ddcosmo_t)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ddcosmo_grad_L"):
        fn = getattr(LIB_GDFT, "gdft_ddcosmo_grad_L")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_ddcosmo_t), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ddcosmo_grad_ui"):
        fn = getattr(LIB_GDFT, "gdft_ddcosmo_grad_ui")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_ddcosmo_t), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ddcosmo_hess_L"):
        fn = getattr(LIB_GDFT, "gdft_ddcosmo_hess_L")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_ddcosmo_t), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ddcosmo_init"):
        fn = getattr(LIB_GDFT, "gdft_ddcosmo_init")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_ddcosmo_t), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ddcosmo_solid_harm"):
        fn = getattr(LIB_GDFT, "gdft_ddcosmo_solid_harm")
        fn.restype = None
        fn.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ddcosmo_solve"):
        fn = getattr(LIB_GDFT, "gdft_ddcosmo_solve")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_ddcosmo_t), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ddcosmo_switch"):
        fn = getattr(LIB_GDFT, "gdft_ddcosmo_switch")
        fn.restype = None
        fn.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ddh_coh_energy"):
        fn = getattr(LIB_GDFT, "gdft_ddh_coh_energy")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ddh_coh_mod"):
        fn = getattr(LIB_GDFT, "gdft_ddh_coh_mod")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ddh_coh_potential"):
        fn = getattr(LIB_GDFT, "gdft_ddh_coh_potential")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ddh_f_screened_slater"):
        fn = getattr(LIB_GDFT, "gdft_ddh_f_screened_slater")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ddh_g_screened_slater"):
        fn = getattr(LIB_GDFT, "gdft_ddh_g_screened_slater")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ddh_k_f"):
        fn = getattr(LIB_GDFT, "gdft_ddh_k_f")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ddh_k_tf"):
        fn = getattr(LIB_GDFT, "gdft_ddh_k_tf")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ddh_k_tf_tilde"):
        fn = getattr(LIB_GDFT, "gdft_ddh_k_tf_tilde")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ddh_omega_x"):
        fn = getattr(LIB_GDFT, "gdft_ddh_omega_x")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ddh_params"):
        fn = getattr(LIB_GDFT, "gdft_ddh_params")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(gdft_ddh_param)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ddh_run"):
        fn = getattr(LIB_GDFT, "gdft_ddh_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_ddh_opt), ctypes.POINTER(gdft_ddh_res), ctypes.POINTER(gdft_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ddlpb_pot"):
        fn = getattr(LIB_GDFT, "gdft_ddlpb_pot")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ddpcm_apply_A_ratio"):
        fn = getattr(LIB_GDFT, "gdft_ddpcm_apply_A_ratio")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_ddcosmo_t), ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_chacc"):
        fn = getattr(LIB_GDFT, "gdft_df_chacc")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_chd"):
        fn = getattr(LIB_GDFT, "gdft_df_chd")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_coul"):
        fn = getattr(LIB_GDFT, "gdft_df_coul")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_metfac), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_csr_occ_rik"):
        fn = getattr(LIB_GDFT, "gdft_df_csr_occ_rik")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_ex_f"):
        fn = getattr(LIB_GDFT, "gdft_df_ex_f")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_ex_pair"):
        fn = getattr(LIB_GDFT, "gdft_df_ex_pair")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_facs"):
        fn = getattr(LIB_GDFT, "gdft_df_facs")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_grad"):
        fn = getattr(LIB_GDFT, "gdft_df_grad")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_metfac), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.POINTER(ctypes.c_double)), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_gram"):
        fn = getattr(LIB_GDFT, "gdft_df_gram")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(gdft_metfac), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_gwts"):
        fn = getattr(LIB_GDFT, "gdft_df_gwts")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_metfac), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.POINTER(ctypes.c_double)), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_hess2"):
        fn = getattr(LIB_GDFT, "gdft_df_hess2")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_jblk"):
        fn = getattr(LIB_GDFT, "gdft_df_jblk")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_jd"):
        fn = getattr(LIB_GDFT, "gdft_df_jd")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_make"):
        fn = getattr(LIB_GDFT, "gdft_df_make")
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(gdft_metfac), ctypes.POINTER(ctypes.POINTER(ctypes.c_double)), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_mhess"):
        fn = getattr(LIB_GDFT, "gdft_df_mhess")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_mresp"):
        fn = getattr(LIB_GDFT, "gdft_df_mresp")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_occ_rik_d"):
        fn = getattr(LIB_GDFT, "gdft_df_occ_rik_d")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_res_diag"):
        fn = getattr(LIB_GDFT, "gdft_df_res_diag")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_tk"):
        fn = getattr(LIB_GDFT, "gdft_df_tk")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dftu_dudarev"):
        fn = getattr(LIB_GDFT, "gdft_dftu_dudarev")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dftu_liechtenstein"):
        fn = getattr(LIB_GDFT, "gdft_dftu_liechtenstein")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dftu_lr_hubbard"):
        fn = getattr(LIB_GDFT, "gdft_dftu_lr_hubbard")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(gdft_corr_solid_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dftu_lr_invert"):
        fn = getattr(LIB_GDFT, "gdft_dftu_lr_invert")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_corr_solid_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dftu_lr_job"):
        fn = getattr(LIB_GDFT, "gdft_dftu_lr_job")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(gdft_corr_solid_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dftu_project"):
        fn = getattr(LIB_GDFT, "gdft_dftu_project")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dftu_unproject"):
        fn = getattr(LIB_GDFT, "gdft_dftu_unproject")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dftuv_intersite"):
        fn = getattr(LIB_GDFT, "gdft_dftuv_intersite")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dftuv_unproject"):
        fn = getattr(LIB_GDFT, "gdft_dftuv_unproject")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_diel_iexp"):
        fn = getattr(LIB_GDFT, "gdft_diel_iexp")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_diel_rpa"):
        fn = getattr(LIB_GDFT, "gdft_diel_rpa")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_diel_sos"):
        fn = getattr(LIB_GDFT, "gdft_diel_sos")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_diel_volume"):
        fn = getattr(LIB_GDFT, "gdft_diel_volume")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dip"):
        fn = getattr(LIB_GDFT, "gdft_dip")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_disp"):
        fn = getattr(LIB_GDFT, "gdft_disp")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dkh2_ham"):
        fn = getattr(LIB_GDFT, "gdft_dkh2_ham")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dl_frc"):
        fn = getattr(LIB_GDFT, "gdft_dl_frc")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dl_hess"):
        fn = getattr(LIB_GDFT, "gdft_dl_hess")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dl_op"):
        fn = getattr(LIB_GDFT, "gdft_dl_op")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dl_vec"):
        fn = getattr(LIB_GDFT, "gdft_dl_vec")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dmet_bath"):
        fn = getattr(LIB_GDFT, "gdft_dmet_bath")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_corr_solid_cfg), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dmet_hubbard"):
        fn = getattr(LIB_GDFT, "gdft_dmet_hubbard")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.POINTER(gdft_corr_solid_cfg), ctypes.POINTER(gdft_dmet_res), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dmet_kspace_rdm1"):
        fn = getattr(LIB_GDFT, "gdft_dmet_kspace_rdm1")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dmft_aim_ed"):
        fn = getattr(LIB_GDFT, "gdft_dmft_aim_ed")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_corr_solid_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dmft_fit_bath"):
        fn = getattr(LIB_GDFT, "gdft_dmft_fit_bath")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(gdft_corr_solid_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dmft_gloc"):
        fn = getattr(LIB_GDFT, "gdft_dmft_gloc")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dmft_matsubara_grid"):
        fn = getattr(LIB_GDFT, "gdft_dmft_matsubara_grid")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dmft_solve"):
        fn = getattr(LIB_GDFT, "gdft_dmft_solve")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.POINTER(gdft_corr_solid_cfg), ctypes.POINTER(gdft_dmft_res), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dpd_block_3c"):
        fn = getattr(LIB_GDFT, "gdft_dpd_block_3c")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_dpd_table), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dpd_contract_ov"):
        fn = getattr(LIB_GDFT, "gdft_dpd_contract_ov")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_dpd_table), ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dpd_free"):
        fn = getattr(LIB_GDFT, "gdft_dpd_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_dpd_table)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dpd_init"):
        fn = getattr(LIB_GDFT, "gdft_dpd_init")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_dpd_table), ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dpd_irrep_from_soao"):
        fn = getattr(LIB_GDFT, "gdft_dpd_irrep_from_soao")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ecp_act"):
        fn = getattr(LIB_GDFT, "gdft_ecp_act")
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ecp_agrad"):
        fn = getattr(LIB_GDFT, "gdft_ecp_agrad")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ecp_cgrad"):
        fn = getattr(LIB_GDFT, "gdft_ecp_cgrad")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ecp_chess"):
        fn = getattr(LIB_GDFT, "gdft_ecp_chess")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ecp_cmat"):
        fn = getattr(LIB_GDFT, "gdft_ecp_cmat")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ecp_harm"):
        fn = getattr(LIB_GDFT, "gdft_ecp_harm")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ecp_hprep"):
        fn = getattr(LIB_GDFT, "gdft_ecp_hprep")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ecp_pts"):
        fn = getattr(LIB_GDFT, "gdft_ecp_pts")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ecp_radial"):
        fn = getattr(LIB_GDFT, "gdft_ecp_radial")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ecp_scatter"):
        fn = getattr(LIB_GDFT, "gdft_ecp_scatter")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ecp_sym"):
        fn = getattr(LIB_GDFT, "gdft_ecp_sym")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_epr_gtensor_run"):
        fn = getattr(LIB_GDFT, "gdft_epr_gtensor_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_epr_gtensor_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_epr_hyperfine_run"):
        fn = getattr(LIB_GDFT, "gdft_epr_hyperfine_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_epr_zfs_run"):
        fn = getattr(LIB_GDFT, "gdft_epr_zfs_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_int, ctypes.POINTER(gdft_epr_zfs_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_erf"):
        fn = getattr(LIB_GDFT, "gdft_erf")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_err_str"):
        fn = getattr(LIB_GDFT, "gdft_err_str")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ets_nocv"):
        fn = getattr(LIB_GDFT, "gdft_ets_nocv")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ex_tensor"):
        fn = getattr(LIB_GDFT, "gdft_ex_tensor")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exec_cas"):
        fn = getattr(LIB_GDFT, "gdft_exec_cas")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mol_spec), ctypes.POINTER(gdft_scf_cfg), ctypes.POINTER(gdft_mf_res), ctypes.POINTER(gdft_cas_cfg), ctypes.POINTER(gdft_cas_res), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exec_cc"):
        fn = getattr(LIB_GDFT, "gdft_exec_cc")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mol_spec), ctypes.POINTER(gdft_scf_cfg), ctypes.POINTER(gdft_mf_res), ctypes.POINTER(gdft_cc_cfg), ctypes.POINTER(gdft_cc_res), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exec_grad"):
        fn = getattr(LIB_GDFT, "gdft_exec_grad")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mol_spec), ctypes.POINTER(gdft_scf_cfg), ctypes.POINTER(gdft_mf_res), ctypes.POINTER(gdft_grad_cfg), ctypes.POINTER(gdft_grad_res), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exec_hess"):
        fn = getattr(LIB_GDFT, "gdft_exec_hess")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mol_spec), ctypes.POINTER(gdft_scf_cfg), ctypes.POINTER(gdft_mf_res), ctypes.POINTER(gdft_hess_cfg), ctypes.POINTER(gdft_hess_res), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exec_irc"):
        fn = getattr(LIB_GDFT, "gdft_exec_irc")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mol_spec), ctypes.POINTER(gdft_scf_cfg), ctypes.POINTER(gdft_irc_cfg), ctypes.c_int, ctypes.POINTER(gdft_irc_res), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exec_mp2"):
        fn = getattr(LIB_GDFT, "gdft_exec_mp2")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mol_spec), ctypes.POINTER(gdft_scf_cfg), ctypes.POINTER(gdft_mf_res), ctypes.POINTER(gdft_mp2_cfg), ctypes.POINTER(gdft_mp2_res), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exec_mp2_hess"):
        fn = getattr(LIB_GDFT, "gdft_exec_mp2_hess")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mol_spec), ctypes.POINTER(gdft_scf_cfg), ctypes.POINTER(gdft_mf_res), ctypes.POINTER(gdft_mp2_cfg), ctypes.POINTER(gdft_hess_cfg), ctypes.POINTER(gdft_hess_res), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exec_opt"):
        fn = getattr(LIB_GDFT, "gdft_exec_opt")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mol_spec), ctypes.POINTER(gdft_scf_cfg), ctypes.POINTER(gdft_ckpt), ctypes.POINTER(gdft_opt_cfg), ctypes.POINTER(gdft_opt_res), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exec_prop"):
        fn = getattr(LIB_GDFT, "gdft_exec_prop")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mol_spec), ctypes.POINTER(gdft_scf_cfg), ctypes.POINTER(gdft_mf_res), ctypes.POINTER(gdft_prop_cfg), ctypes.POINTER(gdft_prop_res), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exec_scan"):
        fn = getattr(LIB_GDFT, "gdft_exec_scan")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mol_spec), ctypes.POINTER(gdft_scf_cfg), ctypes.POINTER(gdft_scan_cfg), ctypes.POINTER(gdft_scan_res), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exec_scf"):
        fn = getattr(LIB_GDFT, "gdft_exec_scf")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mol_spec), ctypes.POINTER(gdft_scf_cfg), ctypes.POINTER(gdft_ckpt), ctypes.POINTER(gdft_mf_res), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exec_stab"):
        fn = getattr(LIB_GDFT, "gdft_exec_stab")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mol_spec), ctypes.POINTER(gdft_scf_cfg), ctypes.POINTER(gdft_mf_res), ctypes.POINTER(gdft_stab_cfg), ctypes.POINTER(gdft_stab_res), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exec_td"):
        fn = getattr(LIB_GDFT, "gdft_exec_td")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mol_spec), ctypes.POINTER(gdft_scf_cfg), ctypes.POINTER(gdft_mf_res), ctypes.POINTER(gdft_td_cfg), ctypes.POINTER(gdft_td_res), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exec_workflow"):
        fn = getattr(LIB_GDFT, "gdft_exec_workflow")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_wf_plan), ctypes.POINTER(gdft_wf_res), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_1e"):
        fn = getattr(LIB_GDFT, "gdft_exg_1e")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_chblk"):
        fn = getattr(LIB_GDFT, "gdft_exg_chblk")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_dfjw"):
        fn = getattr(LIB_GDFT, "gdft_exg_dfjw")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_dfk"):
        fn = getattr(LIB_GDFT, "gdft_exg_dfk")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_jwts"):
        fn = getattr(LIB_GDFT, "gdft_exg_jwts")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_nacatm"):
        fn = getattr(LIB_GDFT, "gdft_exg_nacatm")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_nacdm"):
        fn = getattr(LIB_GDFT, "gdft_exg_nacdm")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_sfconv"):
        fn = getattr(LIB_GDFT, "gdft_exg_sfconv")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_sfdf"):
        fn = getattr(LIB_GDFT, "gdft_exg_sfdf")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_tmom"):
        fn = getattr(LIB_GDFT, "gdft_exg_tmom")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_w"):
        fn = getattr(LIB_GDFT, "gdft_exg_w")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_zdm"):
        fn = getattr(LIB_GDFT, "gdft_exg_zdm")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_zrhs"):
        fn = getattr(LIB_GDFT, "gdft_exg_zrhs")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_expand_occ"):
        fn = getattr(LIB_GDFT, "gdft_expand_occ")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_fchk_save"):
        fn = getattr(LIB_GDFT, "gdft_fchk_save")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_ckpt), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_fcht_run"):
        fn = getattr(LIB_GDFT, "gdft_fcht_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_field_fd_run"):
        fn = getattr(LIB_GDFT, "gdft_field_fd_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_fmm_marij_coul"):
        fn = getattr(LIB_GDFT, "gdft_fmm_marij_coul")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_marij), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_fmm_marij_coul_apply"):
        fn = getattr(LIB_GDFT, "gdft_fmm_marij_coul_apply")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_marij), ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_fmm_marij_free"):
        fn = getattr(LIB_GDFT, "gdft_fmm_marij_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_marij)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_fmm_marij_grad"):
        fn = getattr(LIB_GDFT, "gdft_fmm_marij_grad")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_marij), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_fmm_marij_grad_apply"):
        fn = getattr(LIB_GDFT, "gdft_fmm_marij_grad_apply")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_marij), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_fmm_marij_hess"):
        fn = getattr(LIB_GDFT, "gdft_fmm_marij_hess")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_marij), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_fmm_marij_hess_apply"):
        fn = getattr(LIB_GDFT, "gdft_fmm_marij_hess_apply")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_marij), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_fmm_marij_init"):
        fn = getattr(LIB_GDFT, "gdft_fmm_marij_init")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_marij), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_fmm_marij_should_use"):
        fn = getattr(LIB_GDFT, "gdft_fmm_marij_should_use")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_fmm_sh_coul"):
        fn = getattr(LIB_GDFT, "gdft_fmm_sh_coul")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_fmm_sh_grad"):
        fn = getattr(LIB_GDFT, "gdft_fmm_sh_grad")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_fmm_sh_hess"):
        fn = getattr(LIB_GDFT, "gdft_fmm_sh_hess")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_fmo_fmm_run"):
        fn = getattr(LIB_GDFT, "gdft_fmo_fmm_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_fmo_graph_build"):
        fn = getattr(LIB_GDFT, "gdft_fmo_graph_build")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.POINTER(gdft_fmo_graph)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_fmo_graph_free"):
        fn = getattr(LIB_GDFT, "gdft_fmo_graph_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_fmo_graph)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_fsapt_run"):
        fn = getattr(LIB_GDFT, "gdft_fsapt_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_fsapt_in), ctypes.POINTER(gdft_sapt_cfg), ctypes.POINTER(gdft_fsapt_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_fssh_run"):
        fn = getattr(LIB_GDFT, "gdft_fssh_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_fssh_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_fssh_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_func_exists"):
        fn = getattr(LIB_GDFT, "gdft_func_exists")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gather_proj"):
        fn = getattr(LIB_GDFT, "gdft_gather_proj")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gbs_efree"):
        fn = getattr(LIB_GDFT, "gdft_gbs_efree")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_gbs_eblock)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gbs_enext"):
        fn = getattr(LIB_GDFT, "gdft_gbs_enext")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(gdft_gbs_eblock), ctypes.c_char_p, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gbs_free"):
        fn = getattr(LIB_GDFT, "gdft_gbs_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_gbs_block)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gbs_next"):
        fn = getattr(LIB_GDFT, "gdft_gbs_next")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(gdft_gbs_block), ctypes.c_char_p, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gcdft_run"):
        fn = getattr(LIB_GDFT, "gdft_gcdft_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_gcdft_cfg), ctypes.POINTER(gdft_gcdft_res), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gcp_e_grad"):
        fn = getattr(LIB_GDFT, "gdft_gcp_e_grad")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_bmat"):
        fn = getattr(LIB_GDFT, "gdft_geom_bmat")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_bmat_csr"):
        fn = getattr(LIB_GDFT, "gdft_geom_bmat_csr")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(gdft_csr)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_bofill"):
        fn = getattr(LIB_GDFT, "gdft_geom_bofill")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_bonds"):
        fn = getattr(LIB_GDFT, "gdft_geom_bonds")
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_bxf"):
        fn = getattr(LIB_GDFT, "gdft_geom_bxf")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_double, ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_cproj"):
        fn = getattr(LIB_GDFT, "gdft_geom_cproj")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_dq"):
        fn = getattr(LIB_GDFT, "gdft_geom_dq")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_hinv"):
        fn = getattr(LIB_GDFT, "gdft_geom_hinv")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_ibasis"):
        fn = getattr(LIB_GDFT, "gdft_geom_ibasis")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_irc"):
        fn = getattr(LIB_GDFT, "gdft_geom_irc")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_kabsch"):
        fn = getattr(LIB_GDFT, "gdft_geom_kabsch")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_minm"):
        fn = getattr(LIB_GDFT, "gdft_geom_minm")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_nebf"):
        fn = getattr(LIB_GDFT, "gdft_geom_nebf")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_nebs"):
        fn = getattr(LIB_GDFT, "gdft_geom_nebs")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_pbfgs"):
        fn = getattr(LIB_GDFT, "gdft_geom_pbfgs")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_perp"):
        fn = getattr(LIB_GDFT, "gdft_geom_perp")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_phess"):
        fn = getattr(LIB_GDFT, "gdft_geom_phess")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_pinv"):
        fn = getattr(LIB_GDFT, "gdft_geom_pinv")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_prfo"):
        fn = getattr(LIB_GDFT, "gdft_geom_prfo")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_q"):
        fn = getattr(LIB_GDFT, "gdft_geom_q")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_reparam"):
        fn = getattr(LIB_GDFT, "gdft_geom_reparam")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_tric_rot"):
        fn = getattr(LIB_GDFT, "gdft_geom_tric_rot")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gic_prim"):
        fn = getattr(LIB_GDFT, "gdft_gic_prim")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gipaw_cfg_init"):
        fn = getattr(LIB_GDFT, "gdft_gipaw_cfg_init")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_gipaw_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gipaw_eels"):
        fn = getattr(LIB_GDFT, "gdft_gipaw_eels")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gipaw_cfg), ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_gipaw_eels_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gipaw_eels_lindhard"):
        fn = getattr(LIB_GDFT, "gdft_gipaw_eels_lindhard")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gipaw_cfg), ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_gipaw_eels_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gipaw_efg"):
        fn = getattr(LIB_GDFT, "gdft_gipaw_efg")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gipaw_cfg), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_gipaw_efg_atom)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gipaw_neutron_b"):
        fn = getattr(LIB_GDFT, "gdft_gipaw_neutron_b")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gipaw_nmr"):
        fn = getattr(LIB_GDFT, "gdft_gipaw_nmr")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gipaw_cfg), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_gipaw_nmr_atom), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gipaw_nmr_pbc"):
        fn = getattr(LIB_GDFT, "gdft_gipaw_nmr_pbc")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_gipaw_cfg), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(gdft_gipaw_nmr_atom), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gipaw_scat"):
        fn = getattr(LIB_GDFT, "gdft_gipaw_scat")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gipaw_cfg), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gipaw_xray_ff"):
        fn = getattr(LIB_GDFT, "gdft_gipaw_xray_ff")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_int, ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gmo_find_group_lmos"):
        fn = getattr(LIB_GDFT, "gdft_gmo_find_group_lmos")
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8), ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_int8)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gmo_nn_inter"):
        fn = getattr(LIB_GDFT, "gdft_gmo_nn_inter")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gmo_nn_intra"):
        fn = getattr(LIB_GDFT, "gdft_gmo_nn_intra")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gmo_orthonorm"):
        fn = getattr(LIB_GDFT, "gdft_gmo_orthonorm")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gmo_overlap"):
        fn = getattr(LIB_GDFT, "gdft_gmo_overlap")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gmo_proj_add"):
        fn = getattr(LIB_GDFT, "gdft_gmo_proj_add")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpr_add"):
        fn = getattr(LIB_GDFT, "gdft_gpr_add")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpr), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpr_fit"):
        fn = getattr(LIB_GDFT, "gdft_gpr_fit")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpr)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpr_free"):
        fn = getattr(LIB_GDFT, "gdft_gpr_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_gpr)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpr_init"):
        fn = getattr(LIB_GDFT, "gdft_gpr_init")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpr), ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpr_predict"):
        fn = getattr(LIB_GDFT, "gdft_gpr_predict")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpr), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpr_sparse_add"):
        fn = getattr(LIB_GDFT, "gdft_gpr_sparse_add")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpr_sparse), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpr_sparse_fit"):
        fn = getattr(LIB_GDFT, "gdft_gpr_sparse_fit")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_gpr_sparse), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpr_sparse_free"):
        fn = getattr(LIB_GDFT, "gdft_gpr_sparse_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_gpr_sparse)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpr_sparse_init"):
        fn = getattr(LIB_GDFT, "gdft_gpr_sparse_init")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpr_sparse), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpr_sparse_predict"):
        fn = getattr(LIB_GDFT, "gdft_gpr_sparse_predict")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_gpr_sparse), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_alloc"):
        fn = getattr(LIB_GDFT, "gdft_gpu_alloc")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_size_t, ctypes.POINTER(ctypes.POINTER(gdft_gpu_buf))]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_aux_role_name"):
        fn = getattr(LIB_GDFT, "gdft_gpu_aux_role_name")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_available"):
        fn = getattr(LIB_GDFT, "gdft_gpu_available")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_axpy"):
        fn = getattr(LIB_GDFT, "gdft_gpu_axpy")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int64, ctypes.c_float, ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_buf_bytes"):
        fn = getattr(LIB_GDFT, "gdft_gpu_buf_bytes")
        fn.restype = ctypes.c_size_t
        fn.argtypes = [ctypes.POINTER(gdft_gpu_buf)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_copy"):
        fn = getattr(LIB_GDFT, "gdft_gpu_copy")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_copy_offset"):
        fn = getattr(LIB_GDFT, "gdft_gpu_copy_offset")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.POINTER(gdft_gpu_buf), ctypes.c_size_t, ctypes.POINTER(gdft_gpu_buf), ctypes.c_size_t, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_cphf_refine_d"):
        fn = getattr(LIB_GDFT, "gdft_gpu_cphf_refine_d")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(ctypes.c_double), gdft_fp64_apply_fn, ctypes.c_void_p, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_cphf_solve_f"):
        fn = getattr(LIB_GDFT, "gdft_gpu_cphf_solve_f")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_float, ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.c_float, ctypes.c_int, ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_default_dev"):
        fn = getattr(LIB_GDFT, "gdft_gpu_default_dev")
        fn.restype = ctypes.POINTER(gdft_gpu_dev)
        fn.argtypes = []
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_df_j_f"):
        fn = getattr(LIB_GDFT, "gdft_gpu_df_j_f")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_df_k_f"):
        fn = getattr(LIB_GDFT, "gdft_gpu_df_k_f")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_df_tk_f"):
        fn = getattr(LIB_GDFT, "gdft_gpu_df_tk_f")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_dgemm"):
        fn = getattr(LIB_GDFT, "gdft_gpu_dgemm")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.POINTER(gdft_gpu_buf), ctypes.c_int64, ctypes.POINTER(gdft_gpu_buf), ctypes.c_int64, ctypes.c_double, ctypes.POINTER(gdft_gpu_buf), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_dgemm_strided_batched"):
        fn = getattr(LIB_GDFT, "gdft_gpu_dgemm_strided_batched")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.POINTER(gdft_gpu_buf), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(gdft_gpu_buf), ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.POINTER(gdft_gpu_buf), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_download"):
        fn = getattr(LIB_GDFT, "gdft_gpu_download")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_void_p, ctypes.POINTER(gdft_gpu_buf), ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_dsyrk"):
        fn = getattr(LIB_GDFT, "gdft_gpu_dsyrk")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.POINTER(gdft_gpu_buf), ctypes.c_int64, ctypes.c_double, ctypes.POINTER(gdft_gpu_buf), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_dsyrk_ozaki"):
        fn = getattr(LIB_GDFT, "gdft_gpu_dsyrk_ozaki")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_dsyrk_ozaki_try"):
        fn = getattr(LIB_GDFT, "gdft_gpu_dsyrk_ozaki_try")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_free"):
        fn = getattr(LIB_GDFT, "gdft_gpu_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.POINTER(gdft_gpu_buf)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_get_info"):
        fn = getattr(LIB_GDFT, "gdft_gpu_get_info")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.POINTER(gdft_gpu_info)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_get_op_prof"):
        fn = getattr(LIB_GDFT, "gdft_gpu_get_op_prof")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int, ctypes.POINTER(gdft_gpu_op_prof)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_get_ops"):
        fn = getattr(LIB_GDFT, "gdft_gpu_get_ops")
        fn.restype = ctypes.POINTER(gdft_gpu_ops)
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_get_stats"):
        fn = getattr(LIB_GDFT, "gdft_gpu_get_stats")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.POINTER(gdft_gpu_stats)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_hadamard"):
        fn = getattr(LIB_GDFT, "gdft_gpu_hadamard")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int64, ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_host_ptr"):
        fn = getattr(LIB_GDFT, "gdft_gpu_host_ptr")
        fn.restype = ctypes.c_void_p
        fn.argtypes = [ctypes.POINTER(gdft_gpu_buf)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_init"):
        fn = getattr(LIB_GDFT, "gdft_gpu_init")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.POINTER(gdft_gpu_dev))]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_init_hw"):
        fn = getattr(LIB_GDFT, "gdft_gpu_init_hw")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.POINTER(gdft_gpu_dev))]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_inv_sqrt"):
        fn = getattr(LIB_GDFT, "gdft_gpu_inv_sqrt")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int64, ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_last_error"):
        fn = getattr(LIB_GDFT, "gdft_gpu_last_error")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_mo_df_build_f"):
        fn = getattr(LIB_GDFT, "gdft_gpu_mo_df_build_f")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_mp2_e2_f"):
        fn = getattr(LIB_GDFT, "gdft_gpu_mp2_e2_f")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_mp2_pair_f"):
        fn = getattr(LIB_GDFT, "gdft_gpu_mp2_pair_f")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_mp2_pdm_f"):
        fn = getattr(LIB_GDFT, "gdft_gpu_mp2_pdm_f")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_ozaki_dgemm"):
        fn = getattr(LIB_GDFT, "gdft_gpu_ozaki_dgemm")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_ozaki_dgemm_try"):
        fn = getattr(LIB_GDFT, "gdft_gpu_ozaki_dgemm_try")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_reduce_dot"):
        fn = getattr(LIB_GDFT, "gdft_gpu_reduce_dot")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int64, ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(ctypes.c_float)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_reset_stats"):
        fn = getattr(LIB_GDFT, "gdft_gpu_reset_stats")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_scale"):
        fn = getattr(LIB_GDFT, "gdft_gpu_scale")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int64, ctypes.c_float, ctypes.POINTER(gdft_gpu_buf)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_scf_ws_free"):
        fn = getattr(LIB_GDFT, "gdft_gpu_scf_ws_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_gpu_scf_ws)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_scf_ws_init"):
        fn = getattr(LIB_GDFT, "gdft_gpu_scf_ws_init")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_gpu_scf_ws)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_scf_ws_jk"):
        fn = getattr(LIB_GDFT, "gdft_gpu_scf_ws_jk")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_scf_ws), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_set_default_dev"):
        fn = getattr(LIB_GDFT, "gdft_gpu_set_default_dev")
        fn.restype = ctypes.POINTER(gdft_gpu_dev)
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_sgemm"):
        fn = getattr(LIB_GDFT, "gdft_gpu_sgemm")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_float, ctypes.POINTER(gdft_gpu_buf), ctypes.c_int64, ctypes.POINTER(gdft_gpu_buf), ctypes.c_int64, ctypes.c_float, ctypes.POINTER(gdft_gpu_buf), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_sgemm_offset"):
        fn = getattr(LIB_GDFT, "gdft_gpu_sgemm_offset")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_float, ctypes.POINTER(gdft_gpu_buf), ctypes.c_size_t, ctypes.c_int64, ctypes.POINTER(gdft_gpu_buf), ctypes.c_size_t, ctypes.c_int64, ctypes.c_float, ctypes.POINTER(gdft_gpu_buf), ctypes.c_size_t, ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_sgemm_strided_batched"):
        fn = getattr(LIB_GDFT, "gdft_gpu_sgemm_strided_batched")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_float, ctypes.POINTER(gdft_gpu_buf), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(gdft_gpu_buf), ctypes.c_int64, ctypes.c_int64, ctypes.c_float, ctypes.POINTER(gdft_gpu_buf), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_shell_bins_build"):
        fn = getattr(LIB_GDFT, "gdft_gpu_shell_bins_build")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float), ctypes.c_float, ctypes.POINTER(gdft_gpu_shell_bins)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_shell_bins_free"):
        fn = getattr(LIB_GDFT, "gdft_gpu_shell_bins_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_gpu_shell_bins)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_shutdown"):
        fn = getattr(LIB_GDFT, "gdft_gpu_shutdown")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_ssyrk"):
        fn = getattr(LIB_GDFT, "gdft_gpu_ssyrk")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_float, ctypes.POINTER(gdft_gpu_buf), ctypes.c_int64, ctypes.c_float, ctypes.POINTER(gdft_gpu_buf), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_sym_pack"):
        fn = getattr(LIB_GDFT, "gdft_gpu_sym_pack")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_sym_unpack"):
        fn = getattr(LIB_GDFT, "gdft_gpu_sym_unpack")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_sync"):
        fn = getattr(LIB_GDFT, "gdft_gpu_sync")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_td_apply_f"):
        fn = getattr(LIB_GDFT, "gdft_gpu_td_apply_f")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_td_apply_mo_f"):
        fn = getattr(LIB_GDFT, "gdft_gpu_td_apply_mo_f")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_upload"):
        fn = getattr(LIB_GDFT, "gdft_gpu_upload")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.POINTER(gdft_gpu_buf), ctypes.c_void_p, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_wrap_host"):
        fn = getattr(LIB_GDFT, "gdft_gpu_wrap_host")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.POINTER(gdft_gpu_buf))]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_xc_rho_f"):
        fn = getattr(LIB_GDFT, "gdft_gpu_xc_rho_f")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_xc_vxc_f"):
        fn = getattr(LIB_GDFT, "gdft_gpu_xc_vxc_f")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf), ctypes.POINTER(gdft_gpu_buf)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gpu_zero"):
        fn = getattr(LIB_GDFT, "gdft_gpu_zero")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_gpu_dev), ctypes.POINTER(gdft_gpu_buf), ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_grad_res_free"):
        fn = getattr(LIB_GDFT, "gdft_grad_res_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_grad_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_grid_ctr"):
        fn = getattr(LIB_GDFT, "gdft_grid_ctr")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_grid_grad"):
        fn = getattr(LIB_GDFT, "gdft_grid_grad")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int8), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_grid_vpot"):
        fn = getattr(LIB_GDFT, "gdft_grid_vpot")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_grp_moms"):
        fn = getattr(LIB_GDFT, "gdft_grp_moms")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_grp_rows"):
        fn = getattr(LIB_GDFT, "gdft_grp_rows")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_grp_sum"):
        fn = getattr(LIB_GDFT, "gdft_grp_sum")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gsm_run"):
        fn = getattr(LIB_GDFT, "gdft_gsm_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_path_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_path_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_harm"):
        fn = getattr(LIB_GDFT, "gdft_harm")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_hbonds"):
        fn = getattr(LIB_GDFT, "gdft_hbonds")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_hess_cfg_default"):
        fn = getattr(LIB_GDFT, "gdft_hess_cfg_default")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_hess_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_hess_res_free"):
        fn = getattr(LIB_GDFT, "gdft_hess_res_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_hess_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_hutchpp_zpe"):
        fn = getattr(LIB_GDFT, "gdft_hutchpp_zpe")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_hutchpp_cfg), ctypes.POINTER(gdft_hutchpp_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ibo_localize"):
        fn = getattr(LIB_GDFT, "gdft_ibo_localize")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_inertia"):
        fn = getattr(LIB_GDFT, "gdft_inertia")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_inst_res_free"):
        fn = getattr(LIB_GDFT, "gdft_inst_res_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_inst_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_instanton_logdet_banded"):
        fn = getattr(LIB_GDFT, "gdft_instanton_logdet_banded")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_instanton_run"):
        fn = getattr(LIB_GDFT, "gdft_instanton_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_inst_cfg), gdft_inst_pes_fn, ctypes.c_void_p, ctypes.POINTER(gdft_inst_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_int_mat"):
        fn = getattr(LIB_GDFT, "gdft_int_mat")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_inter_levels"):
        fn = getattr(LIB_GDFT, "gdft_inter_levels")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_inter_lists"):
        fn = getattr(LIB_GDFT, "gdft_inter_lists")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_double, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_inter_tensor"):
        fn = getattr(LIB_GDFT, "gdft_inter_tensor")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_irc_cfg_default"):
        fn = getattr(LIB_GDFT, "gdft_irc_cfg_default")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_irc_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_irc_res_free"):
        fn = getattr(LIB_GDFT, "gdft_irc_res_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_irc_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_irc_run"):
        fn = getattr(LIB_GDFT, "gdft_irc_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_int, ctypes.c_int, ctypes.c_double, gdft_irc_trace, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_iswig_sw"):
        fn = getattr(LIB_GDFT, "gdft_iswig_sw")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_iswig_sw_count"):
        fn = getattr(LIB_GDFT, "gdft_iswig_sw_count")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_iswig_sw_fill"):
        fn = getattr(LIB_GDFT, "gdft_iswig_sw_fill")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_job_init"):
        fn = getattr(LIB_GDFT, "gdft_job_init")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_job)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_job_run"):
        fn = getattr(LIB_GDFT, "gdft_job_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_int, ctypes.POINTER(gdft_warm), ctypes.POINTER(gdft_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_krylov_orth"):
        fn = getattr(LIB_GDFT, "gdft_krylov_orth")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_krylov_res"):
        fn = getattr(LIB_GDFT, "gdft_krylov_res")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_loc_frame"):
        fn = getattr(LIB_GDFT, "gdft_loc_frame")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_lowdin_q"):
        fn = getattr(LIB_GDFT, "gdft_lowdin_q")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mash_job_run"):
        fn = getattr(LIB_GDFT, "gdft_mash_job_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_mash_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mash_res_free"):
        fn = getattr(LIB_GDFT, "gdft_mash_res_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_mash_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mash_respa_free"):
        fn = getattr(LIB_GDFT, "gdft_mash_respa_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_mash_respa_ctx)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mash_respa_init"):
        fn = getattr(LIB_GDFT, "gdft_mash_respa_init")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mash_respa_ctx), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mash_respa_step"):
        fn = getattr(LIB_GDFT, "gdft_mash_respa_step")
        fn.restype = ctypes.c_int
        fn.argtypes = [gdft_na_pes_fn, ctypes.c_void_p, gdft_na_pes_fn, ctypes.c_void_p, ctypes.POINTER(gdft_mash_respa_ctx), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mash_run"):
        fn = getattr(LIB_GDFT, "gdft_mash_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mash_cfg), gdft_na_pes_fn, ctypes.c_void_p, ctypes.POINTER(gdft_mash_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mcd_res_free"):
        fn = getattr(LIB_GDFT, "gdft_mcd_res_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_mcd_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mcd_run"):
        fn = getattr(LIB_GDFT, "gdft_mcd_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_int, ctypes.c_int, ctypes.POINTER(gdft_mcd_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mctdh_tdvp_step"):
        fn = getattr(LIB_GDFT, "gdft_mctdh_tdvp_step")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_nmr_pes), ctypes.POINTER(gdft_tt_vib), ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_md_run"):
        fn = getattr(LIB_GDFT, "gdft_md_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double), gdft_md_trace, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_md_sample"):
        fn = getattr(LIB_GDFT, "gdft_md_sample")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double), gdft_md_trace, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metfac_atten_init"):
        fn = getattr(LIB_GDFT, "gdft_metfac_atten_init")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(gdft_metfac)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metfac_coeff"):
        fn = getattr(LIB_GDFT, "gdft_metfac_coeff")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_metfac), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metfac_facs"):
        fn = getattr(LIB_GDFT, "gdft_metfac_facs")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_metfac), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metfac_facs_d"):
        fn = getattr(LIB_GDFT, "gdft_metfac_facs_d")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_metfac), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metfac_free"):
        fn = getattr(LIB_GDFT, "gdft_metfac_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_metfac)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metfac_init"):
        fn = getattr(LIB_GDFT, "gdft_metfac_init")
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_double, ctypes.POINTER(gdft_metfac), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metfac_init_h2"):
        fn = getattr(LIB_GDFT, "gdft_metfac_init_h2")
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_double, ctypes.POINTER(gdft_metfac), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metfac_rtx_d"):
        fn = getattr(LIB_GDFT, "gdft_metfac_rtx_d")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_metfac), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metfac_rx"):
        fn = getattr(LIB_GDFT, "gdft_metfac_rx")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_metfac), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metfac_rx_d"):
        fn = getattr(LIB_GDFT, "gdft_metfac_rx_d")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_metfac), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metfac_solve"):
        fn = getattr(LIB_GDFT, "gdft_metfac_solve")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_metfac), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metric_gcoeff"):
        fn = getattr(LIB_GDFT, "gdft_metric_gcoeff")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metric_grad"):
        fn = getattr(LIB_GDFT, "gdft_metric_grad")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metric_ichol"):
        fn = getattr(LIB_GDFT, "gdft_metric_ichol")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metric_ifac"):
        fn = getattr(LIB_GDFT, "gdft_metric_ifac")
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mex_eval"):
        fn = getattr(LIB_GDFT, "gdft_mex_eval")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.POINTER(gdft_mexop), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mf_res_free"):
        fn = getattr(LIB_GDFT, "gdft_mf_res_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_mf_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_min_exp"):
        fn = getattr(LIB_GDFT, "gdft_min_exp")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mlip_bayes_frame"):
        fn = getattr(LIB_GDFT, "gdft_mlip_bayes_frame")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_mlip_cfg), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mlip_bayes_init"):
        fn = getattr(LIB_GDFT, "gdft_mlip_bayes_init")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mlip_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mlip_bayes_solve"):
        fn = getattr(LIB_GDFT, "gdft_mlip_bayes_solve")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_mlip_cfg), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mlip_bayes_unc"):
        fn = getattr(LIB_GDFT, "gdft_mlip_bayes_unc")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_mlip_cfg), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mlip_bayes_update"):
        fn = getattr(LIB_GDFT, "gdft_mlip_bayes_update")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_mlip_cfg), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mlip_cfg_init"):
        fn = getattr(LIB_GDFT, "gdft_mlip_cfg_init")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_mlip_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mlip_desc"):
        fn = getattr(LIB_GDFT, "gdft_mlip_desc")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mlip_cfg), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mlip_dim"):
        fn = getattr(LIB_GDFT, "gdft_mlip_dim")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mlip_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mlip_eval"):
        fn = getattr(LIB_GDFT, "gdft_mlip_eval")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mlip_cfg), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mlip_md_step"):
        fn = getattr(LIB_GDFT, "gdft_mlip_md_step")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mlip_cfg), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mo_comb"):
        fn = getattr(LIB_GDFT, "gdft_mo_comb")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mo_coul"):
        fn = getattr(LIB_GDFT, "gdft_mo_coul")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.POINTER(ctypes.c_double)), ctypes.POINTER(ctypes.POINTER(ctypes.c_double)), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.POINTER(ctypes.c_double)), ctypes.POINTER(ctypes.POINTER(ctypes.c_double)), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.POINTER(ctypes.c_double)), ctypes.POINTER(ctypes.POINTER(ctypes.c_double))]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mo_ex"):
        fn = getattr(LIB_GDFT, "gdft_mo_ex")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mo_exf"):
        fn = getattr(LIB_GDFT, "gdft_mo_exf")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mo_facs"):
        fn = getattr(LIB_GDFT, "gdft_mo_facs")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mode_track_run"):
        fn = getattr(LIB_GDFT, "gdft_mode_track_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_mode_track_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_mode_track_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_morton_order"):
        fn = getattr(LIB_GDFT, "gdft_morton_order")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mp2_res_free"):
        fn = getattr(LIB_GDFT, "gdft_mp2_res_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_mp2_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mull_q"):
        fn = getattr(LIB_GDFT, "gdft_mull_q")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mv_d"):
        fn = getattr(LIB_GDFT, "gdft_mv_d")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mv_f"):
        fn = getattr(LIB_GDFT, "gdft_mv_f")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_nac_run"):
        fn = getattr(LIB_GDFT, "gdft_nac_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ncmag_cfg_init"):
        fn = getattr(LIB_GDFT, "gdft_ncmag_cfg_init")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_ncmag_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ncmag_lkag"):
        fn = getattr(LIB_GDFT, "gdft_ncmag_lkag")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_ncmag_cfg), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(gdft_ncmag_lkag_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ncmag_mae"):
        fn = getattr(LIB_GDFT, "gdft_ncmag_mae")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_ncmag_cfg), ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ncmag_pauli_decomp"):
        fn = getattr(LIB_GDFT, "gdft_ncmag_pauli_decomp")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ncmag_scf"):
        fn = getattr(LIB_GDFT, "gdft_ncmag_scf")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_ncmag_cfg), ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_ncmag_scf_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ncmag_soc_ls"):
        fn = getattr(LIB_GDFT, "gdft_ncmag_soc_ls")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ncmag_spiral"):
        fn = getattr(LIB_GDFT, "gdft_ncmag_spiral")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_ncmag_cfg), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ncmag_vxc_grid"):
        fn = getattr(LIB_GDFT, "gdft_ncmag_vxc_grid")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_ncmag_cfg), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_near_field"):
        fn = getattr(LIB_GDFT, "gdft_near_field")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_near_proj"):
        fn = getattr(LIB_GDFT, "gdft_near_proj")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_neb_run"):
        fn = getattr(LIB_GDFT, "gdft_neb_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_path_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_path_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_negf_cfg_init"):
        fn = getattr(LIB_GDFT, "gdft_negf_cfg_init")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_negf_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_negf_device_gf"):
        fn = getattr(LIB_GDFT, "gdft_negf_device_gf")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(gdft_negf_cfg), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_negf_iv"):
        fn = getattr(LIB_GDFT, "gdft_negf_iv")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_negf_cfg), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_negf_loe_iets"):
        fn = getattr(LIB_GDFT, "gdft_negf_loe_iets")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_negf_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_negf_self_energy"):
        fn = getattr(LIB_GDFT, "gdft_negf_self_energy")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(gdft_negf_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_negf_spectrum"):
        fn = getattr(LIB_GDFT, "gdft_negf_spectrum")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_negf_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_negf_surface_gf"):
        fn = getattr(LIB_GDFT, "gdft_negf_surface_gf")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int, ctypes.POINTER(gdft_negf_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_negf_trans_point"):
        fn = getattr(LIB_GDFT, "gdft_negf_trans_point")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_neo_epc17_2_local"):
        fn = getattr(LIB_GDFT, "gdft_neo_epc17_2_local")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_neo_local_ctx), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_neo_local_free"):
        fn = getattr(LIB_GDFT, "gdft_neo_local_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_neo_local_ctx)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_neo_local_init"):
        fn = getattr(LIB_GDFT, "gdft_neo_local_init")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_neo_local_ctx), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_neo_mp2_local"):
        fn = getattr(LIB_GDFT, "gdft_neo_mp2_local")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_neo_local_ctx), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_neo_res_free"):
        fn = getattr(LIB_GDFT, "gdft_neo_res_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_neo_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_neo_run"):
        fn = getattr(LIB_GDFT, "gdft_neo_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_neo_cfg), ctypes.POINTER(gdft_neo_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_nlr_beta"):
        fn = getattr(LIB_GDFT, "gdft_nlr_beta")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_nlr_cfg), ctypes.c_double, ctypes.c_double, ctypes.POINTER(gdft_nlr_beta_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_nlr_cfg_init"):
        fn = getattr(LIB_GDFT, "gdft_nlr_cfg_init")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_nlr_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_nlr_gamma"):
        fn = getattr(LIB_GDFT, "gdft_nlr_gamma")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_nlr_cfg), ctypes.POINTER(gdft_nlr_gamma_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_nlr_ord"):
        fn = getattr(LIB_GDFT, "gdft_nlr_ord")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_nlr_cfg), ctypes.c_double, ctypes.POINTER(gdft_nlr_ord_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_nlr_tpa_cd"):
        fn = getattr(LIB_GDFT, "gdft_nlr_tpa_cd")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_nlr_cfg), ctypes.POINTER(gdft_nlr_spec_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_nmr_contract"):
        fn = getattr(LIB_GDFT, "gdft_nmr_contract")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_nmr_dens"):
        fn = getattr(LIB_GDFT, "gdft_nmr_dens")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_nuc_frc"):
        fn = getattr(LIB_GDFT, "gdft_nuc_frc")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_nuc_grad"):
        fn = getattr(LIB_GDFT, "gdft_nuc_grad")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_nuc_v1"):
        fn = getattr(LIB_GDFT, "gdft_nuc_v1")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_nuc_vh"):
        fn = getattr(LIB_GDFT, "gdft_nuc_vh")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_nuc_vpot"):
        fn = getattr(LIB_GDFT, "gdft_nuc_vpot")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_numa_alloc_touch"):
        fn = getattr(LIB_GDFT, "gdft_numa_alloc_touch")
        fn.restype = ctypes.c_void_p
        fn.argtypes = [ctypes.c_size_t, ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_numa_fill"):
        fn = getattr(LIB_GDFT, "gdft_numa_fill")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_double, ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_numa_zero"):
        fn = getattr(LIB_GDFT, "gdft_numa_zero")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_oniom_run"):
        fn = getattr(LIB_GDFT, "gdft_oniom_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_oniom_spec), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_opt_cfg_default"):
        fn = getattr(LIB_GDFT, "gdft_opt_cfg_default")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_opt_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_opt_coords"):
        fn = getattr(LIB_GDFT, "gdft_opt_coords")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_int, ctypes.POINTER(gdft_coord), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_opt_gpr_run"):
        fn = getattr(LIB_GDFT, "gdft_opt_gpr_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_opt_gpr_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_opt_meci_run"):
        fn = getattr(LIB_GDFT, "gdft_opt_meci_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_meci_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_meci_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_opt_mlip_run"):
        fn = getattr(LIB_GDFT, "gdft_opt_mlip_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_mlip_opt_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_opt_res_free"):
        fn = getattr(LIB_GDFT, "gdft_opt_res_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_opt_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_opt_run"):
        fn = getattr(LIB_GDFT, "gdft_opt_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(ctypes.c_double), gdft_opt_trace, ctypes.c_void_p, ctypes.POINTER(gdft_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_opt_sella_pes"):
        fn = getattr(LIB_GDFT, "gdft_opt_sella_pes")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_sella_cfg), gdft_opt_pes_fn, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_sella_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_opt_sella_run"):
        fn = getattr(LIB_GDFT, "gdft_opt_sella_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_sella_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_sella_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pack_rows"):
        fn = getattr(LIB_GDFT, "gdft_pack_rows")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pair_chgs"):
        fn = getattr(LIB_GDFT, "gdft_pair_chgs")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pair_ctrs"):
        fn = getattr(LIB_GDFT, "gdft_pair_ctrs")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pair_field"):
        fn = getattr(LIB_GDFT, "gdft_pair_field")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pair_grad"):
        fn = getattr(LIB_GDFT, "gdft_pair_grad")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pair_ints"):
        fn = getattr(LIB_GDFT, "gdft_pair_ints")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pair_moms"):
        fn = getattr(LIB_GDFT, "gdft_pair_moms")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pair_scr"):
        fn = getattr(LIB_GDFT, "gdft_pair_scr")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_path_geodesic"):
        fn = getattr(LIB_GDFT, "gdft_path_geodesic")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_path_geodesic_init"):
        fn = getattr(LIB_GDFT, "gdft_path_geodesic_init")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pbc_dfpt_res_free"):
        fn = getattr(LIB_GDFT, "gdft_pbc_dfpt_res_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_pbc_dfpt_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pbc_dfpt_run"):
        fn = getattr(LIB_GDFT, "gdft_pbc_dfpt_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(gdft_pbc_dfpt_cfg), ctypes.POINTER(gdft_pbc_dfpt_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pbc_ifc_build"):
        fn = getattr(LIB_GDFT, "gdft_pbc_ifc_build")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_pbc_dfpt_coarse), ctypes.c_double, ctypes.c_int, ctypes.POINTER(gdft_pbc_ifc)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pbc_ifc_eval_batch"):
        fn = getattr(LIB_GDFT, "gdft_pbc_ifc_eval_batch")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_pbc_ifc), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pbc_ifc_eval_q"):
        fn = getattr(LIB_GDFT, "gdft_pbc_ifc_eval_q")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_pbc_ifc), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pbc_ifc_free"):
        fn = getattr(LIB_GDFT, "gdft_pbc_ifc_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_pbc_ifc)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pbc_isdf_build"):
        fn = getattr(LIB_GDFT, "gdft_pbc_isdf_build")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_double, ctypes.c_int, ctypes.POINTER(gdft_pbc_isdf)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pbc_isdf_free"):
        fn = getattr(LIB_GDFT, "gdft_pbc_isdf_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_pbc_isdf)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pbc_isdf_kexx"):
        fn = getattr(LIB_GDFT, "gdft_pbc_isdf_kexx")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_pbc_isdf), ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pbc_isdf_kgw"):
        fn = getattr(LIB_GDFT, "gdft_pbc_isdf_kgw")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_pbc_isdf), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pbc_isdf_kmp2"):
        fn = getattr(LIB_GDFT, "gdft_pbc_isdf_kmp2")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_pbc_isdf), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pbc_posthf_run"):
        fn = getattr(LIB_GDFT, "gdft_pbc_posthf_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_pbc_posthf_cfg), ctypes.POINTER(gdft_pbc_posthf_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pbc_run"):
        fn = getattr(LIB_GDFT, "gdft_pbc_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_int, ctypes.POINTER(gdft_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pcm_apply"):
        fn = getattr(LIB_GDFT, "gdft_pcm_apply")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int64, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pcm_apply_mf"):
        fn = getattr(LIB_GDFT, "gdft_pcm_apply_mf")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pcm_d_matvec"):
        fn = getattr(LIB_GDFT, "gdft_pcm_d_matvec")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pcm_fac"):
        fn = getattr(LIB_GDFT, "gdft_pcm_fac")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pcm_mul"):
        fn = getattr(LIB_GDFT, "gdft_pcm_mul")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.c_int64, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pcm_rxn"):
        fn = getattr(LIB_GDFT, "gdft_pcm_rxn")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pcm_s_matvec"):
        fn = getattr(LIB_GDFT, "gdft_pcm_s_matvec")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pcm_solve"):
        fn = getattr(LIB_GDFT, "gdft_pcm_solve")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pcm_solve_iter"):
        fn = getattr(LIB_GDFT, "gdft_pcm_solve_iter")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int, ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pcm_solve_mf"):
        fn = getattr(LIB_GDFT, "gdft_pcm_solve_mf")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_double, ctypes.c_int64, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pcm_system"):
        fn = getattr(LIB_GDFT, "gdft_pcm_system")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pg_adapt"):
        fn = getattr(LIB_GDFT, "gdft_pg_adapt")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_pg), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pg_find"):
        fn = getattr(LIB_GDFT, "gdft_pg_find")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_blas), ctypes.c_double, ctypes.POINTER(gdft_pg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pg_irreps"):
        fn = getattr(LIB_GDFT, "gdft_pg_irreps")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_pg), ctypes.c_void_p, ctypes.c_void_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pg_mass"):
        fn = getattr(LIB_GDFT, "gdft_pg_mass")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pg_orbits"):
        fn = getattr(LIB_GDFT, "gdft_pg_orbits")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_blas), ctypes.c_double, ctypes.POINTER(gdft_pg_orb)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pg_orbits_free"):
        fn = getattr(LIB_GDFT, "gdft_pg_orbits_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_pg_orb)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pg_rotc"):
        fn = getattr(LIB_GDFT, "gdft_pg_rotc")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_blas), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pg_soao_build"):
        fn = getattr(LIB_GDFT, "gdft_pg_soao_build")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_blas), ctypes.c_double, ctypes.POINTER(gdft_soao)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pg_soao_free"):
        fn = getattr(LIB_GDFT, "gdft_pg_soao_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_soao)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pg_sym_mat"):
        fn = getattr(LIB_GDFT, "gdft_pg_sym_mat")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_soao), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pg_symbol"):
        fn = getattr(LIB_GDFT, "gdft_pg_symbol")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pm7_1c"):
        fn = getattr(LIB_GDFT, "gdft_pm7_1c")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pm7_fock"):
        fn = getattr(LIB_GDFT, "gdft_pm7_fock")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pm7_grad"):
        fn = getattr(LIB_GDFT, "gdft_pm7_grad")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pm7_hess"):
        fn = getattr(LIB_GDFT, "gdft_pm7_hess")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pm7_lrot"):
        fn = getattr(LIB_GDFT, "gdft_pm7_lrot")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pm7_run"):
        fn = getattr(LIB_GDFT, "gdft_pm7_run")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pmom_grad"):
        fn = getattr(LIB_GDFT, "gdft_pmom_grad")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_prim_norm"):
        fn = getattr(LIB_GDFT, "gdft_prim_norm")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_int, ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_proj_d"):
        fn = getattr(LIB_GDFT, "gdft_proj_d")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_proj_occ"):
        fn = getattr(LIB_GDFT, "gdft_proj_occ")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_prop_res_free"):
        fn = getattr(LIB_GDFT, "gdft_prop_res_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_prop_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_q_deriv1"):
        fn = getattr(LIB_GDFT, "gdft_q_deriv1")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_qmc_cfg_init"):
        fn = getattr(LIB_GDFT, "gdft_qmc_cfg_init")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_qmc_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_qmc_dmc"):
        fn = getattr(LIB_GDFT, "gdft_qmc_dmc")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_qmc_cfg), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_qmc_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_qmc_eval_wfn"):
        fn = getattr(LIB_GDFT, "gdft_qmc_eval_wfn")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_qmc_cfg), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_qmc_jastrow_fit"):
        fn = getattr(LIB_GDFT, "gdft_qmc_jastrow_fit")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_qmc_cfg), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_qmc_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_qmc_vmc"):
        fn = getattr(LIB_GDFT, "gdft_qmc_vmc")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_qmc_cfg), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_qmc_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_qqr_bound"):
        fn = getattr(LIB_GDFT, "gdft_qqr_bound")
        fn.restype = ctypes.c_void_p
        fn.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_void_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_query_work"):
        fn = getattr(LIB_GDFT, "gdft_query_work")
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_rcb_order"):
        fn = getattr(LIB_GDFT, "gdft_rcb_order")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_revolve_free"):
        fn = getattr(LIB_GDFT, "gdft_revolve_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_revolve_ctx)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_revolve_init"):
        fn = getattr(LIB_GDFT, "gdft_revolve_init")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_revolve_ctx), ctypes.c_int, ctypes.c_int, ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_revolve_next_action"):
        fn = getattr(LIB_GDFT, "gdft_revolve_next_action")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_revolve_ctx), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_rigid_modes"):
        fn = getattr(LIB_GDFT, "gdft_rigid_modes")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ris_apply"):
        fn = getattr(LIB_GDFT, "gdft_ris_apply")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_rism3d_run"):
        fn = getattr(LIB_GDFT, "gdft_rism3d_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_rism3d_cfg), ctypes.POINTER(gdft_rism3d_res), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_rot_terms"):
        fn = getattr(LIB_GDFT, "gdft_rot_terms")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int64, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_row_fns"):
        fn = getattr(LIB_GDFT, "gdft_row_fns")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_rpc_force_eval"):
        fn = getattr(LIB_GDFT, "gdft_rpc_force_eval")
        fn.restype = ctypes.c_int
        fn.argtypes = [gdft_rpc_pes_fn, ctypes.c_void_p, gdft_rpc_pes_fn, ctypes.c_void_p, ctypes.POINTER(gdft_rpc_ctx), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_rpc_free"):
        fn = getattr(LIB_GDFT, "gdft_rpc_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_rpc_ctx)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_rpc_init"):
        fn = getattr(LIB_GDFT, "gdft_rpc_init")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_rpc_ctx), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_rpmd_run"):
        fn = getattr(LIB_GDFT, "gdft_rpmd_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_rpmd_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_rpmd_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_rt_cfg_init"):
        fn = getattr(LIB_GDFT, "gdft_rt_cfg_init")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_rt_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_rt_field_eval"):
        fn = getattr(LIB_GDFT, "gdft_rt_field_eval")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.POINTER(gdft_rt_cfg), ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_rt_run"):
        fn = getattr(LIB_GDFT, "gdft_rt_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_rt_cfg), ctypes.POINTER(gdft_rt_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_rt_spectrum"):
        fn = getattr(LIB_GDFT, "gdft_rt_spectrum")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_runtime_after_fork"):
        fn = getattr(LIB_GDFT, "gdft_runtime_after_fork")
        fn.restype = None
        fn.argtypes = []
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_runtime_dgemm"):
        fn = getattr(LIB_GDFT, "gdft_runtime_dgemm")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_runtime_dsyrk"):
        fn = getattr(LIB_GDFT, "gdft_runtime_dsyrk")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sapt_cfg_init"):
        fn = getattr(LIB_GDFT, "gdft_sapt_cfg_init")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_sapt_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sapt_rhf_energy"):
        fn = getattr(LIB_GDFT, "gdft_sapt_rhf_energy")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sapt_run"):
        fn = getattr(LIB_GDFT, "gdft_sapt_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_sapt_in), ctypes.POINTER(gdft_sapt_cfg), ctypes.POINTER(gdft_sapt_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scan_res_free"):
        fn = getattr(LIB_GDFT, "gdft_scan_res_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_scan_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scan_run"):
        fn = getattr(LIB_GDFT, "gdft_scan_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scatter_rows"):
        fn = getattr(LIB_GDFT, "gdft_scatter_rows")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_cfg_default"):
        fn = getattr(LIB_GDFT, "gdft_scf_cfg_default")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_scf_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_dens_d"):
        fn = getattr(LIB_GDFT, "gdft_scf_dens_d")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_dens_f"):
        fn = getattr(LIB_GDFT, "gdft_scf_dens_f")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_diag_d"):
        fn = getattr(LIB_GDFT, "gdft_scf_diag_d")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_diag_f"):
        fn = getattr(LIB_GDFT, "gdft_scf_diag_f")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_diag_soao_d"):
        fn = getattr(LIB_GDFT, "gdft_scf_diag_soao_d")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_diis_cmax_d"):
        fn = getattr(LIB_GDFT, "gdft_scf_diis_cmax_d")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.POINTER(ctypes.c_double)), ctypes.POINTER(ctypes.POINTER(ctypes.c_double)), ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_diis_d"):
        fn = getattr(LIB_GDFT, "gdft_scf_diis_d")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.POINTER(ctypes.c_double)), ctypes.POINTER(ctypes.POINTER(ctypes.c_double)), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_grad_d"):
        fn = getattr(LIB_GDFT, "gdft_scf_grad_d")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_grad_f"):
        fn = getattr(LIB_GDFT, "gdft_scf_grad_f")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_lsh_f"):
        fn = getattr(LIB_GDFT, "gdft_scf_lsh_f")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_max_f"):
        fn = getattr(LIB_GDFT, "gdft_scf_max_f")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_oocc_f"):
        fn = getattr(LIB_GDFT, "gdft_scf_oocc_f")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_orth_d"):
        fn = getattr(LIB_GDFT, "gdft_scf_orth_d")
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_orth_soao_d"):
        fn = getattr(LIB_GDFT, "gdft_scf_orth_soao_d")
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_purify_sp2_d"):
        fn = getattr(LIB_GDFT, "gdft_scf_purify_sp2_d")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_roks_f"):
        fn = getattr(LIB_GDFT, "gdft_scf_roks_f")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_sspin_f"):
        fn = getattr(LIB_GDFT, "gdft_scf_sspin_f")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_tr_f"):
        fn = getattr(LIB_GDFT, "gdft_scf_tr_f")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_schwarz"):
        fn = getattr(LIB_GDFT, "gdft_schwarz")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scope_open"):
        fn = getattr(LIB_GDFT, "gdft_scope_open")
        fn.restype = ctypes.c_void_p
        fn.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scope_push"):
        fn = getattr(LIB_GDFT, "gdft_scope_push")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scr_pairs"):
        fn = getattr(LIB_GDFT, "gdft_scr_pairs")
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_double, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sella_free"):
        fn = getattr(LIB_GDFT, "gdft_sella_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_sella_ctx)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sella_init"):
        fn = getattr(LIB_GDFT, "gdft_sella_init")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_sella_ctx), ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sella_step"):
        fn = getattr(LIB_GDFT, "gdft_sella_step")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_sella_ctx), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sgemm"):
        fn = getattr(LIB_GDFT, "gdft_sgemm")
        fn.restype = None
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_float, ctypes.POINTER(ctypes.c_float), ctypes.c_int64, ctypes.POINTER(ctypes.c_float), ctypes.c_int64, ctypes.c_float, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sh_locs"):
        fn = getattr(LIB_GDFT, "gdft_sh_locs")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sh_locsi"):
        fn = getattr(LIB_GDFT, "gdft_sh_locsi")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sh_mgrad"):
        fn = getattr(LIB_GDFT, "gdft_sh_mgrad")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sh_moms"):
        fn = getattr(LIB_GDFT, "gdft_sh_moms")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sh_pairs"):
        fn = getattr(LIB_GDFT, "gdft_sh_pairs")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_shell_extents"):
        fn = getattr(LIB_GDFT, "gdft_shell_extents")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_skew_exp"):
        fn = getattr(LIB_GDFT, "gdft_skew_exp")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_soc_ao_ints"):
        fn = getattr(LIB_GDFT, "gdft_soc_ao_ints")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int64, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_soc_st"):
        fn = getattr(LIB_GDFT, "gdft_soc_st")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_solv_extit_done"):
        fn = getattr(LIB_GDFT, "gdft_solv_extit_done")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_solv_feps"):
        fn = getattr(LIB_GDFT, "gdft_solv_feps")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_solv_radius"):
        fn = getattr(LIB_GDFT, "gdft_solv_radius")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_solv_radius_model"):
        fn = getattr(LIB_GDFT, "gdft_solv_radius_model")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_solvent_exists"):
        fn = getattr(LIB_GDFT, "gdft_solvent_exists")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_spatial_cell_hash"):
        fn = getattr(LIB_GDFT, "gdft_spatial_cell_hash")
        fn.restype = ctypes.c_void_p
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_srb_e_grad"):
        fn = getattr(LIB_GDFT, "gdft_srb_e_grad")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ssyrk"):
        fn = getattr(LIB_GDFT, "gdft_ssyrk")
        fn.restype = None
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_float, ctypes.POINTER(ctypes.c_float), ctypes.c_int64, ctypes.c_float, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_stab_res_free"):
        fn = getattr(LIB_GDFT, "gdft_stab_res_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_stab_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_stage_name"):
        fn = getattr(LIB_GDFT, "gdft_stage_name")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_stock_q"):
        fn = getattr(LIB_GDFT, "gdft_stock_q")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_stream_cfg_init"):
        fn = getattr(LIB_GDFT, "gdft_stream_cfg_init")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_stream_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sub_diag"):
        fn = getattr(LIB_GDFT, "gdft_sub_diag")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sum_mats"):
        fn = getattr(LIB_GDFT, "gdft_sum_mats")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_surf_rows"):
        fn = getattr(LIB_GDFT, "gdft_surf_rows")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_surf_vpot"):
        fn = getattr(LIB_GDFT, "gdft_surf_vpot")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sw_grad"):
        fn = getattr(LIB_GDFT, "gdft_sw_grad")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sw_grad_sparse"):
        fn = getattr(LIB_GDFT, "gdft_sw_grad_sparse")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sw_hess"):
        fn = getattr(LIB_GDFT, "gdft_sw_hess")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sw_hess_sparse"):
        fn = getattr(LIB_GDFT, "gdft_sw_hess_sparse")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_swig_sw"):
        fn = getattr(LIB_GDFT, "gdft_swig_sw")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_swig_sw_count"):
        fn = getattr(LIB_GDFT, "gdft_swig_sw_count")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_swig_sw_fill"):
        fn = getattr(LIB_GDFT, "gdft_swig_sw_fill")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_switch_deriv"):
        fn = getattr(LIB_GDFT, "gdft_switch_deriv")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_switch_deriv_sparse"):
        fn = getattr(LIB_GDFT, "gdft_switch_deriv_sparse")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sym_stack"):
        fn = getattr(LIB_GDFT, "gdft_sym_stack")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_symz"):
        fn = getattr(LIB_GDFT, "gdft_symz")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_td_cfg_default"):
        fn = getattr(LIB_GDFT, "gdft_td_cfg_default")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_td_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_td_res_free"):
        fn = getattr(LIB_GDFT, "gdft_td_res_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_td_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_td_ris_run"):
        fn = getattr(LIB_GDFT, "gdft_td_ris_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_int, ctypes.POINTER(gdft_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_td_xy_run"):
        fn = getattr(LIB_GDFT, "gdft_td_xy_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_tensor_contract"):
        fn = getattr(LIB_GDFT, "gdft_tensor_contract")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_tensor_inv"):
        fn = getattr(LIB_GDFT, "gdft_tensor_inv")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_tensor_rsvd"):
        fn = getattr(LIB_GDFT, "gdft_tensor_rsvd")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_topo_bader"):
        fn = getattr(LIB_GDFT, "gdft_topo_bader")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_topo_cfg), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_topo_cfg_init"):
        fn = getattr(LIB_GDFT, "gdft_topo_cfg_init")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_topo_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_topo_cp_find"):
        fn = getattr(LIB_GDFT, "gdft_topo_cp_find")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_topo_cfg), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(gdft_topo_cp), ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_topo_elf"):
        fn = getattr(LIB_GDFT, "gdft_topo_elf")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_topo_cfg), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_topo_eval"):
        fn = getattr(LIB_GDFT, "gdft_topo_eval")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_topo_cfg), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_topo_nci"):
        fn = getattr(LIB_GDFT, "gdft_topo_nci")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_topo_cfg), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trans_dens"):
        fn = getattr(LIB_GDFT, "gdft_trans_dens")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trans_far"):
        fn = getattr(LIB_GDFT, "gdft_trans_far")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trans_ld_d"):
        fn = getattr(LIB_GDFT, "gdft_trans_ld_d")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trans_ld_f"):
        fn = getattr(LIB_GDFT, "gdft_trans_ld_f")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trans_mul"):
        fn = getattr(LIB_GDFT, "gdft_trans_mul")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trans_mv_d"):
        fn = getattr(LIB_GDFT, "gdft_trans_mv_d")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trans_mv_f"):
        fn = getattr(LIB_GDFT, "gdft_trans_mv_f")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trc_count"):
        fn = getattr(LIB_GDFT, "gdft_trc_count")
        fn.restype = None
        fn.argtypes = [ctypes.c_char_p, ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trc_dropped"):
        fn = getattr(LIB_GDFT, "gdft_trc_dropped")
        fn.restype = ctypes.c_int64
        fn.argtypes = []
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trc_events"):
        fn = getattr(LIB_GDFT, "gdft_trc_events")
        fn.restype = ctypes.c_int
        fn.argtypes = [gdft_trc_visit, ctypes.c_void_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trc_file"):
        fn = getattr(LIB_GDFT, "gdft_trc_file")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trc_flush"):
        fn = getattr(LIB_GDFT, "gdft_trc_flush")
        fn.restype = ctypes.c_int
        fn.argtypes = []
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trc_free"):
        fn = getattr(LIB_GDFT, "gdft_trc_free")
        fn.restype = None
        fn.argtypes = []
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trc_json"):
        fn = getattr(LIB_GDFT, "gdft_trc_json")
        fn.restype = ctypes.c_int
        fn.argtypes = [gdft_trc_sink, ctypes.c_void_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trc_mem"):
        fn = getattr(LIB_GDFT, "gdft_trc_mem")
        fn.restype = None
        fn.argtypes = [ctypes.c_int, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trc_now"):
        fn = getattr(LIB_GDFT, "gdft_trc_now")
        fn.restype = ctypes.c_double
        fn.argtypes = []
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trc_reset"):
        fn = getattr(LIB_GDFT, "gdft_trc_reset")
        fn.restype = None
        fn.argtypes = []
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trc_span"):
        fn = getattr(LIB_GDFT, "gdft_trc_span")
        fn.restype = None
        fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_double, ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trc_start"):
        fn = getattr(LIB_GDFT, "gdft_trc_start")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trc_stats"):
        fn = getattr(LIB_GDFT, "gdft_trc_stats")
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.c_double, ctypes.POINTER(gdft_trc_stat), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trc_stop"):
        fn = getattr(LIB_GDFT, "gdft_trc_stop")
        fn.restype = None
        fn.argtypes = []
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trc_stream"):
        fn = getattr(LIB_GDFT, "gdft_trc_stream")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trc_work"):
        fn = getattr(LIB_GDFT, "gdft_trc_work")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_tri_tmul"):
        fn = getattr(LIB_GDFT, "gdft_tri_tmul")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_tric_active_step"):
        fn = getattr(LIB_GDFT, "gdft_tric_active_step")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_active_opt_ctx), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_tric_backtransform"):
        fn = getattr(LIB_GDFT, "gdft_tric_backtransform")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_tric_project"):
        fn = getattr(LIB_GDFT, "gdft_tric_project")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_csr), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_tric_solve_step"):
        fn = getattr(LIB_GDFT, "gdft_tric_solve_step")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_csr), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_tt_vci_solve"):
        fn = getattr(LIB_GDFT, "gdft_tt_vci_solve")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_nmr_pes), ctypes.POINTER(gdft_tt_vib_cfg), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_tt_vib)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_tt_vib_free"):
        fn = getattr(LIB_GDFT, "gdft_tt_vib_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_tt_vib)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_unpack_d"):
        fn = getattr(LIB_GDFT, "gdft_unpack_d")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_unpack_f"):
        fn = getattr(LIB_GDFT, "gdft_unpack_f")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_unpack_ff"):
        fn = getattr(LIB_GDFT, "gdft_unpack_ff")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_validate_cas"):
        fn = getattr(LIB_GDFT, "gdft_validate_cas")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mol_spec), ctypes.POINTER(gdft_scf_cfg), ctypes.POINTER(gdft_cas_cfg), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_validate_cc"):
        fn = getattr(LIB_GDFT, "gdft_validate_cc")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mol_spec), ctypes.POINTER(gdft_scf_cfg), ctypes.POINTER(gdft_cc_cfg), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_validate_grad"):
        fn = getattr(LIB_GDFT, "gdft_validate_grad")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mol_spec), ctypes.POINTER(gdft_scf_cfg), ctypes.POINTER(gdft_grad_cfg), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_validate_hess"):
        fn = getattr(LIB_GDFT, "gdft_validate_hess")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mol_spec), ctypes.POINTER(gdft_scf_cfg), ctypes.POINTER(gdft_hess_cfg), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_validate_irc"):
        fn = getattr(LIB_GDFT, "gdft_validate_irc")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mol_spec), ctypes.POINTER(gdft_scf_cfg), ctypes.POINTER(gdft_irc_cfg), ctypes.c_int, ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_validate_job"):
        fn = getattr(LIB_GDFT, "gdft_validate_job")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_int, ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_validate_mol"):
        fn = getattr(LIB_GDFT, "gdft_validate_mol")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mol_spec), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_validate_mp2"):
        fn = getattr(LIB_GDFT, "gdft_validate_mp2")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mol_spec), ctypes.POINTER(gdft_scf_cfg), ctypes.POINTER(gdft_mp2_cfg), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_validate_opt"):
        fn = getattr(LIB_GDFT, "gdft_validate_opt")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mol_spec), ctypes.POINTER(gdft_scf_cfg), ctypes.POINTER(gdft_opt_cfg), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_validate_prop"):
        fn = getattr(LIB_GDFT, "gdft_validate_prop")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mol_spec), ctypes.POINTER(gdft_scf_cfg), ctypes.POINTER(gdft_prop_cfg), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_validate_scan"):
        fn = getattr(LIB_GDFT, "gdft_validate_scan")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mol_spec), ctypes.POINTER(gdft_scf_cfg), ctypes.POINTER(gdft_scan_cfg), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_validate_scf"):
        fn = getattr(LIB_GDFT, "gdft_validate_scf")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mol_spec), ctypes.POINTER(gdft_scf_cfg), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_validate_td"):
        fn = getattr(LIB_GDFT, "gdft_validate_td")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_mol_spec), ctypes.POINTER(gdft_scf_cfg), ctypes.POINTER(gdft_td_cfg), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_validate_workflow"):
        fn = getattr(LIB_GDFT, "gdft_validate_workflow")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_wf_plan), ctypes.POINTER(gdft_diag)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_vib_terms"):
        fn = getattr(LIB_GDFT, "gdft_vib_terms")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_vibronic_compress"):
        fn = getattr(LIB_GDFT, "gdft_vibronic_compress")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(gdft_vibronic_ctx)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_vibronic_free"):
        fn = getattr(LIB_GDFT, "gdft_vibronic_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_vibronic_ctx)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_vibronic_res_free"):
        fn = getattr(LIB_GDFT, "gdft_vibronic_res_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_vibronic_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_vibronic_td_fcht"):
        fn = getattr(LIB_GDFT, "gdft_vibronic_td_fcht")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_vibronic_ctx), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_vibronic_td_run"):
        fn = getattr(LIB_GDFT, "gdft_vibronic_td_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_vibronic_cfg), ctypes.POINTER(gdft_vibronic_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_vpt2_finalize"):
        fn = getattr(LIB_GDFT, "gdft_vpt2_finalize")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_vpt2_run"):
        fn = getattr(LIB_GDFT, "gdft_vpt2_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_vscf_res_free"):
        fn = getattr(LIB_GDFT, "gdft_vscf_res_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_vscf_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_vscf_vci_qff"):
        fn = getattr(LIB_GDFT, "gdft_vscf_vci_qff")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_vscf_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_vscf_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_vscf_vci_run"):
        fn = getattr(LIB_GDFT, "gdft_vscf_vci_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_vscf_cfg), gdft_vscf_pes_fn, ctypes.c_void_p, ctypes.POINTER(gdft_vscf_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_wann_ahc"):
        fn = getattr(LIB_GDFT, "gdft_wann_ahc")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_wann_cfg), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.c_double, ctypes.c_double, ctypes.POINTER(gdft_wann_ahc_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_wann_berry_pol"):
        fn = getattr(LIB_GDFT, "gdft_wann_berry_pol")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_wann_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_wann_pol_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_wann_cfg_init"):
        fn = getattr(LIB_GDFT, "gdft_wann_cfg_init")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_wann_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_wann_chern"):
        fn = getattr(LIB_GDFT, "gdft_wann_chern")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_wann_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_wann_chern_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_wann_disentangle"):
        fn = getattr(LIB_GDFT, "gdft_wann_disentangle")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_wann_cfg), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_wann_dis_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_wann_ham_r"):
        fn = getattr(LIB_GDFT, "gdft_wann_ham_r")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_wann_interp"):
        fn = getattr(LIB_GDFT, "gdft_wann_interp")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_wann_localize"):
        fn = getattr(LIB_GDFT, "gdft_wann_localize")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_wann_cfg), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_wann_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_wann_overlaps"):
        fn = getattr(LIB_GDFT, "gdft_wann_overlaps")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_wann_cfg), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_wann_pbc_bloch"):
        fn = getattr(LIB_GDFT, "gdft_wann_pbc_bloch")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_wann_cfg), ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_wann_pol_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_wann_pbc_born"):
        fn = getattr(LIB_GDFT, "gdft_wann_pbc_born")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_wann_cfg), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_wann_pbc_piezo"):
        fn = getattr(LIB_GDFT, "gdft_wann_pbc_piezo")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_wann_cfg), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_wann_shells"):
        fn = getattr(LIB_GDFT, "gdft_wann_shells")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_wann_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_wann_wilson_z2"):
        fn = getattr(LIB_GDFT, "gdft_wann_wilson_z2")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.POINTER(gdft_wann_cfg), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_wann_z2_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_wf_res_free"):
        fn = getattr(LIB_GDFT, "gdft_wf_res_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_wf_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_wtmetad_eval_fes"):
        fn = getattr(LIB_GDFT, "gdft_wtmetad_eval_fes")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.POINTER(gdft_wtmetad_cfg), ctypes.POINTER(gdft_wtmetad_res), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_wtmetad_res_free"):
        fn = getattr(LIB_GDFT, "gdft_wtmetad_res_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_wtmetad_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_wtmetad_run"):
        fn = getattr(LIB_GDFT, "gdft_wtmetad_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_wtmetad_cfg), gdft_opt_pes_fn, ctypes.c_void_p, gdft_cv_fn, ctypes.c_void_p, ctypes.POINTER(gdft_wtmetad_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_x2c_decouple"):
        fn = getattr(LIB_GDFT, "gdft_x2c_decouple")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_x2c_pce_transform"):
        fn = getattr(LIB_GDFT, "gdft_x2c_pce_transform")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_x2c_spinor_1e"):
        fn = getattr(LIB_GDFT, "gdft_x2c_spinor_1e")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_x2c_spinor_decouple"):
        fn = getattr(LIB_GDFT, "gdft_x2c_spinor_decouple")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_x2c_spinor_pce_transform"):
        fn = getattr(LIB_GDFT, "gdft_x2c_spinor_pce_transform")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_bas_eval"):
        fn = getattr(LIB_GDFT, "gdft_xc_bas_eval")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_bas_proj"):
        fn = getattr(LIB_GDFT, "gdft_xc_bas_proj")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_cache"):
        fn = getattr(LIB_GDFT, "gdft_xc_cache")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_combine"):
        fn = getattr(LIB_GDFT, "gdft_xc_combine")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_dens"):
        fn = getattr(LIB_GDFT, "gdft_xc_dens")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_eval"):
        fn = getattr(LIB_GDFT, "gdft_xc_eval")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_ex_hf"):
        fn = getattr(LIB_GDFT, "gdft_xc_ex_hf")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_fxc"):
        fn = getattr(LIB_GDFT, "gdft_xc_fxc")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.c_double, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_gfld"):
        fn = getattr(LIB_GDFT, "gdft_xc_gfld")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_grad"):
        fn = getattr(LIB_GDFT, "gdft_xc_grad")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.POINTER(ctypes.c_double)), ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_grad_mol"):
        fn = getattr(LIB_GDFT, "gdft_xc_grad_mol")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.POINTER(ctypes.c_double)), ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_integrate"):
        fn = getattr(LIB_GDFT, "gdft_xc_integrate")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_kernel"):
        fn = getattr(LIB_GDFT, "gdft_xc_kernel")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_kxc_dir"):
        fn = getattr(LIB_GDFT, "gdft_xc_kxc_dir")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_kxc_dir_fd"):
        fn = getattr(LIB_GDFT, "gdft_xc_kxc_dir_fd")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_map"):
        fn = getattr(LIB_GDFT, "gdft_xc_map")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.POINTER(ctypes.c_double)), ctypes.POINTER(ctypes.POINTER(ctypes.c_double))]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_mgga_kernel"):
        fn = getattr(LIB_GDFT, "gdft_xc_mgga_kernel")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_mlxc_eval"):
        fn = getattr(LIB_GDFT, "gdft_xc_mlxc_eval")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, gdft_mlxc_cb, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_nsz"):
        fn = getattr(LIB_GDFT, "gdft_xc_nsz")
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_nuc"):
        fn = getattr(LIB_GDFT, "gdft_xc_nuc")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_nuc_mov"):
        fn = getattr(LIB_GDFT, "gdft_xc_nuc_mov")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_resp"):
        fn = getattr(LIB_GDFT, "gdft_xc_resp")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.POINTER(ctypes.POINTER(ctypes.c_double)), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.POINTER(ctypes.c_double)), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int64, ctypes.POINTER(ctypes.POINTER(ctypes.c_double))]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_resp_ao"):
        fn = getattr(LIB_GDFT, "gdft_xc_resp_ao")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int64, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_rvec"):
        fn = getattr(LIB_GDFT, "gdft_xc_rvec")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_rvv10_fft"):
        fn = getattr(LIB_GDFT, "gdft_xc_rvv10_fft")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_sadd"):
        fn = getattr(LIB_GDFT, "gdft_xc_sadd")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_scr"):
        fn = getattr(LIB_GDFT, "gdft_xc_scr")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_select"):
        fn = getattr(LIB_GDFT, "gdft_xc_select")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_vpot"):
        fn = getattr(LIB_GDFT, "gdft_xc_vpot")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.POINTER(ctypes.c_double)), ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_vpot_sym"):
        fn = getattr(LIB_GDFT, "gdft_xc_vpot_sym")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.POINTER(ctypes.c_double)), ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_byte), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_vv10"):
        fn = getattr(LIB_GDFT, "gdft_xc_vv10")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_wt_hess"):
        fn = getattr(LIB_GDFT, "gdft_xc_wt_hess")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xtb_cfg_init"):
        fn = getattr(LIB_GDFT, "gdft_xtb_cfg_init")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_xtb_cfg)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xtb_run"):
        fn = getattr(LIB_GDFT, "gdft_xtb_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_blas), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(gdft_xtb_cfg), ctypes.POINTER(gdft_xtb_res), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_G16 is not None and hasattr(LIB_G16, "gjf_basis_key"):
        fn = getattr(LIB_G16, "gjf_basis_key")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.c_char_p]
    if LIB_G16 is not None and hasattr(LIB_G16, "gjf_check"):
        fn = getattr(LIB_G16, "gjf_check")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gjf_job), ctypes.c_char_p, ctypes.c_size_t]
    if LIB_G16 is not None and hasattr(LIB_G16, "gjf_next"):
        fn = getattr(LIB_G16, "gjf_next")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(gjf_job), ctypes.c_char_p, ctypes.c_size_t]
    if LIB_G16 is not None and hasattr(LIB_G16, "gjf_nmr_check"):
        fn = getattr(LIB_G16, "gjf_nmr_check")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gjf_job), ctypes.c_char_p, ctypes.c_size_t]
    if LIB_G16 is not None and hasattr(LIB_G16, "gjf_solvent_find"):
        fn = getattr(LIB_G16, "gjf_solvent_find")
        fn.restype = ctypes.POINTER(gjf_solvent)
        fn.argtypes = [ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_account"):
        fn = getattr(LIB_GDFT, "pg_account")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(pg_val)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_add"):
        fn = getattr(LIB_GDFT, "pg_add")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_val), ctypes.c_char_p, ctypes.POINTER(pg_val)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_alloc"):
        fn = getattr(LIB_GDFT, "pg_alloc")
        fn.restype = ctypes.c_void_p
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_alloc_raw"):
        fn = getattr(LIB_GDFT, "pg_alloc_raw")
        fn.restype = ctypes.c_void_p
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_archive_entry"):
        fn = getattr(LIB_GDFT, "pg_archive_entry")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_arena_free"):
        fn = getattr(LIB_GDFT, "pg_arena_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(pg_arena)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_arena_in"):
        fn = getattr(LIB_GDFT, "pg_arena_in")
        fn.restype = ctypes.POINTER(pg_arena)
        fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_arena_new"):
        fn = getattr(LIB_GDFT, "pg_arena_new")
        fn.restype = ctypes.POINTER(pg_arena)
        fn.argtypes = []
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_arena_reset"):
        fn = getattr(LIB_GDFT, "pg_arena_reset")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(pg_arena)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_arena_used"):
        fn = getattr(LIB_GDFT, "pg_arena_used")
        fn.restype = ctypes.c_size_t
        fn.argtypes = [ctypes.POINTER(pg_arena)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_arr"):
        fn = getattr(LIB_GDFT, "pg_arr")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_at"):
        fn = getattr(LIB_GDFT, "pg_at")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_val), ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_atod"):
        fn = getattr(LIB_GDFT, "pg_atod")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_atoi"):
        fn = getattr(LIB_GDFT, "pg_atoi")
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_atom_selection"):
        fn = getattr(LIB_GDFT, "pg_atom_selection")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_span), ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_atom_values"):
        fn = getattr(LIB_GDFT, "pg_atom_values")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_atomic_number"):
        fn = getattr(LIB_GDFT, "pg_atomic_number")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_b"):
        fn = getattr(LIB_GDFT, "pg_b")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(pg_val)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_balanced"):
        fn = getattr(LIB_GDFT, "pg_balanced")
        fn.restype = ctypes.c_long
        fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_basis_move"):
        fn = getattr(LIB_GDFT, "pg_basis_move")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(pg_fchk), ctypes.POINTER(pg_group), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_blocked_matrix"):
        fn = getattr(LIB_GDFT, "pg_blocked_matrix")
        fn.restype = pg_matrix
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_text), ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_bool"):
        fn = getattr(LIB_GDFT, "pg_bool")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_cholesky"):
        fn = getattr(LIB_GDFT, "pg_cholesky")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_class_geometry"):
        fn = getattr(LIB_GDFT, "pg_class_geometry")
        fn.restype = ctypes.POINTER(pg_class_geom)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_group), ctypes.POINTER(pg_classes)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_collapse"):
        fn = getattr(LIB_GDFT, "pg_collapse")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_connectivity"):
        fn = getattr(LIB_GDFT, "pg_connectivity")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_span), ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_contains"):
        fn = getattr(LIB_GDFT, "pg_contains")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_cube_measure"):
        fn = getattr(LIB_GDFT, "pg_cube_measure")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(pg_cube), ctypes.POINTER(pg_cube_stats)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_cube_parse"):
        fn = getattr(LIB_GDFT, "pg_cube_parse")
        fn.restype = ctypes.POINTER(pg_cube)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_cube_read"):
        fn = getattr(LIB_GDFT, "pg_cube_read")
        fn.restype = ctypes.POINTER(pg_cube)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_cube_registration"):
        fn = getattr(LIB_GDFT, "pg_cube_registration")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.POINTER(pg_cube), ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_cube_same_grid"):
        fn = getattr(LIB_GDFT, "pg_cube_same_grid")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(pg_cube), ctypes.POINTER(pg_cube)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_cube_value"):
        fn = getattr(LIB_GDFT, "pg_cube_value")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_cube)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_cube_write"):
        fn = getattr(LIB_GDFT, "pg_cube_write")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(pg_cube), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_describe"):
        fn = getattr(LIB_GDFT, "pg_describe")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_dihedral"):
        fn = getattr(LIB_GDFT, "pg_dihedral")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_doubles"):
        fn = getattr(LIB_GDFT, "pg_doubles")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(pg_val), ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_dup"):
        fn = getattr(LIB_GDFT, "pg_dup")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_eigh"):
        fn = getattr(LIB_GDFT, "pg_eigh")
        fn.restype = None
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_eq"):
        fn = getattr(LIB_GDFT, "pg_eq")
        fn.restype = ctypes.c_int
        fn.argtypes = [pg_span, ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_f"):
        fn = getattr(LIB_GDFT, "pg_f")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.POINTER(pg_val)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_fchk_find"):
        fn = getattr(LIB_GDFT, "pg_fchk_find")
        fn.restype = ctypes.POINTER(pg_frec)
        fn.argtypes = [ctypes.POINTER(pg_fchk), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_fchk_geometry"):
        fn = getattr(LIB_GDFT, "pg_fchk_geometry")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(pg_fchk), ctypes.POINTER(pg_geom)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_fchk_int"):
        fn = getattr(LIB_GDFT, "pg_fchk_int")
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.POINTER(pg_fchk), ctypes.c_char_p, ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_fchk_ints"):
        fn = getattr(LIB_GDFT, "pg_fchk_ints")
        fn.restype = ctypes.POINTER(ctypes.c_int64)
        fn.argtypes = [ctypes.POINTER(pg_fchk), ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_fchk_irc"):
        fn = getattr(LIB_GDFT, "pg_fchk_irc")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_fchk), ctypes.POINTER(pg_irc)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_fchk_is_nto"):
        fn = getattr(LIB_GDFT, "pg_fchk_is_nto")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(pg_fchk)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_fchk_nspin"):
        fn = getattr(LIB_GDFT, "pg_fchk_nspin")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(pg_fchk)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_fchk_parse"):
        fn = getattr(LIB_GDFT, "pg_fchk_parse")
        fn.restype = ctypes.POINTER(pg_fchk)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_fchk_read"):
        fn = getattr(LIB_GDFT, "pg_fchk_read")
        fn.restype = ctypes.POINTER(pg_fchk)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_fchk_real"):
        fn = getattr(LIB_GDFT, "pg_fchk_real")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.POINTER(pg_fchk), ctypes.c_char_p, ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_fchk_reals"):
        fn = getattr(LIB_GDFT, "pg_fchk_reals")
        fn.restype = ctypes.POINTER(ctypes.c_double)
        fn.argtypes = [ctypes.POINTER(pg_fchk), ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_fchk_spin"):
        fn = getattr(LIB_GDFT, "pg_fchk_spin")
        fn.restype = ctypes.POINTER(ctypes.c_double)
        fn.argtypes = [ctypes.POINTER(pg_fchk), ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_fchk_value"):
        fn = getattr(LIB_GDFT, "pg_fchk_value")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_fchk)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_fchk_vibrations"):
        fn = getattr(LIB_GDFT, "pg_fchk_vibrations")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(pg_fchk), ctypes.POINTER(pg_vib)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_fi"):
        fn = getattr(LIB_GDFT, "pg_fi")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.POINTER(pg_val), ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_frontier_label"):
        fn = getattr(LIB_GDFT, "pg_frontier_label")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_int, ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_get"):
        fn = getattr(LIB_GDFT, "pg_get")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_val), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_gic_latex"):
        fn = getattr(LIB_GDFT, "pg_gic_latex")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_gic_line"):
        fn = getattr(LIB_GDFT, "pg_gic_line")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_gic_merge"):
        fn = getattr(LIB_GDFT, "pg_gic_merge")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_val), ctypes.POINTER(pg_val)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_gic_mode"):
        fn = getattr(LIB_GDFT, "pg_gic_mode")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_gic_problems"):
        fn = getattr(LIB_GDFT, "pg_gic_problems")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_val), ctypes.c_long]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_gic_section"):
        fn = getattr(LIB_GDFT, "pg_gic_section")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_span), ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_gic_values"):
        fn = getattr(LIB_GDFT, "pg_gic_values")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_val), ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_group_assign"):
        fn = getattr(LIB_GDFT, "pg_group_assign")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(pg_group), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_group_reduce"):
        fn = getattr(LIB_GDFT, "pg_group_reduce")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(pg_group), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_group_value"):
        fn = getattr(LIB_GDFT, "pg_group_value")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_group)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_grow"):
        fn = getattr(LIB_GDFT, "pg_grow")
        fn.restype = ctypes.c_void_p
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_i"):
        fn = getattr(LIB_GDFT, "pg_i")
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.POINTER(pg_val)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_identifier"):
        fn = getattr(LIB_GDFT, "pg_identifier")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_ieq"):
        fn = getattr(LIB_GDFT, "pg_ieq")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_index"):
        fn = getattr(LIB_GDFT, "pg_index")
        fn.restype = pg_text
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_inflate"):
        fn = getattr(LIB_GDFT, "pg_inflate")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(ctypes.c_ubyte), ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte), ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_input_routes"):
        fn = getattr(LIB_GDFT, "pg_input_routes")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_int"):
        fn = getattr(LIB_GDFT, "pg_int")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_irc_frames"):
        fn = getattr(LIB_GDFT, "pg_irc_frames")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_irc)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_isdigits"):
        fn = getattr(LIB_GDFT, "pg_isdigits")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_isint"):
        fn = getattr(LIB_GDFT, "pg_isint")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_isnum"):
        fn = getattr(LIB_GDFT, "pg_isnum")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_ivec"):
        fn = getattr(LIB_GDFT, "pg_ivec")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(ctypes.c_int64), ctypes.c_size_t, ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_json"):
        fn = getattr(LIB_GDFT, "pg_json")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_val), ctypes.POINTER(ctypes.c_size_t)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_json_write"):
        fn = getattr(LIB_GDFT, "pg_json_write")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(pg_val), ctypes.c_void_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_keyword_options"):
        fn = getattr(LIB_GDFT, "pg_keyword_options")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_len"):
        fn = getattr(LIB_GDFT, "pg_len")
        fn.restype = ctypes.c_size_t
        fn.argtypes = [ctypes.POINTER(pg_val)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_line"):
        fn = getattr(LIB_GDFT, "pg_line")
        fn.restype = pg_span
        fn.argtypes = [ctypes.POINTER(pg_text), ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_line_coverage"):
        fn = getattr(LIB_GDFT, "pg_line_coverage")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_lineno"):
        fn = getattr(LIB_GDFT, "pg_lineno")
        fn.restype = ctypes.c_size_t
        fn.argtypes = [ctypes.POINTER(pg_text), ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_lower"):
        fn = getattr(LIB_GDFT, "pg_lower")
        fn.restype = None
        fn.argtypes = [ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_mark"):
        fn = getattr(LIB_GDFT, "pg_mark")
        fn.restype = ctypes.c_size_t
        fn.argtypes = [ctypes.POINTER(pg_arena)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_measure"):
        fn = getattr(LIB_GDFT, "pg_measure")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_memfind"):
        fn = getattr(LIB_GDFT, "pg_memfind")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_merge"):
        fn = getattr(LIB_GDFT, "pg_merge")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_val), ctypes.POINTER(pg_val)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_mm"):
        fn = getattr(LIB_GDFT, "pg_mm")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int, ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_modredundant_echo"):
        fn = getattr(LIB_GDFT, "pg_modredundant_echo")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_modredundant_line"):
        fn = getattr(LIB_GDFT, "pg_modredundant_line")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_modredundant_merge"):
        fn = getattr(LIB_GDFT, "pg_modredundant_merge")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_val), ctypes.POINTER(pg_val)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_modredundant_problems"):
        fn = getattr(LIB_GDFT, "pg_modredundant_problems")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_val), ctypes.c_long]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_modredundant_section"):
        fn = getattr(LIB_GDFT, "pg_modredundant_section")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_span), ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_modredundant_values"):
        fn = getattr(LIB_GDFT, "pg_modredundant_values")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_val), ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_npz_find"):
        fn = getattr(LIB_GDFT, "pg_npz_find")
        fn.restype = ctypes.POINTER(pg_npy)
        fn.argtypes = [ctypes.POINTER(pg_npz), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_npz_parse"):
        fn = getattr(LIB_GDFT, "pg_npz_parse")
        fn.restype = ctypes.POINTER(pg_npz)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(ctypes.c_ubyte), ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_npz_read"):
        fn = getattr(LIB_GDFT, "pg_npz_read")
        fn.restype = ctypes.POINTER(pg_npz)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_null"):
        fn = getattr(LIB_GDFT, "pg_null")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_num"):
        fn = getattr(LIB_GDFT, "pg_num")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_numlen"):
        fn = getattr(LIB_GDFT, "pg_numlen")
        fn.restype = ctypes.c_size_t
        fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_nums"):
        fn = getattr(LIB_GDFT, "pg_nums")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_numvec"):
        fn = getattr(LIB_GDFT, "pg_numvec")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_obj"):
        fn = getattr(LIB_GDFT, "pg_obj")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_orbital_label"):
        fn = getattr(LIB_GDFT, "pg_orbital_label")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_orbital_symmetry"):
        fn = getattr(LIB_GDFT, "pg_orbital_symmetry")
        fn.restype = ctypes.POINTER(pg_orbsym)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_fchk), ctypes.c_double, ctypes.c_double, ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_orbset_character"):
        fn = getattr(LIB_GDFT, "pg_orbset_character")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_orbset)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_orbset_label"):
        fn = getattr(LIB_GDFT, "pg_orbset_label")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_orbsym), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_parse_gjf"):
        fn = getattr(LIB_GDFT, "pg_parse_gjf")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_parse_job"):
        fn = getattr(LIB_GDFT, "pg_parse_job")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_parse_log"):
        fn = getattr(LIB_GDFT, "pg_parse_log")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.POINTER(pg_logopt)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_parse_sdf"):
        fn = getattr(LIB_GDFT, "pg_parse_sdf")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_parse_xyz"):
        fn = getattr(LIB_GDFT, "pg_parse_xyz")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.POINTER(ctypes.c_int)), ctypes.POINTER(ctypes.POINTER(ctypes.c_double))]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_partners"):
        fn = getattr(LIB_GDFT, "pg_partners")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_group), ctypes.c_int, ctypes.POINTER(ctypes.POINTER(ctypes.c_char_p)), ctypes.POINTER(ctypes.POINTER(ctypes.c_double))]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_path"):
        fn = getattr(LIB_GDFT, "pg_path")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_val), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_pf"):
        fn = getattr(LIB_GDFT, "pg_pf")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_pinv"):
        fn = getattr(LIB_GDFT, "pg_pinv")
        fn.restype = None
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_plane_angle"):
        fn = getattr(LIB_GDFT, "pg_plane_angle")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_point_group"):
        fn = getattr(LIB_GDFT, "pg_point_group")
        fn.restype = ctypes.POINTER(pg_group)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_push"):
        fn = getattr(LIB_GDFT, "pg_push")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_val), ctypes.POINTER(pg_val)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_rank"):
        fn = getattr(LIB_GDFT, "pg_rank")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_re_at"):
        fn = getattr(LIB_GDFT, "pg_re_at")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(pg_re), ctypes.c_char_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(pg_match)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_re_first"):
        fn = getattr(LIB_GDFT, "pg_re_first")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(pg_re), ctypes.POINTER(ctypes.c_ubyte), ctypes.POINTER(ctypes.c_int)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_re_free"):
        fn = getattr(LIB_GDFT, "pg_re_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(pg_re)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_re_has"):
        fn = getattr(LIB_GDFT, "pg_re_has")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_re_new"):
        fn = getattr(LIB_GDFT, "pg_re_new")
        fn.restype = ctypes.POINTER(pg_re)
        fn.argtypes = [ctypes.c_char_p, ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_re_search"):
        fn = getattr(LIB_GDFT, "pg_re_search")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(pg_re), ctypes.c_char_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(pg_match)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_read_gjf"):
        fn = getattr(LIB_GDFT, "pg_read_gjf")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_read_log"):
        fn = getattr(LIB_GDFT, "pg_read_log")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p, ctypes.POINTER(pg_logopt)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_read_sdf"):
        fn = getattr(LIB_GDFT, "pg_read_sdf")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_read_xyz"):
        fn = getattr(LIB_GDFT, "pg_read_xyz")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p, ctypes.POINTER(ctypes.POINTER(ctypes.c_int)), ctypes.POINTER(ctypes.POINTER(ctypes.c_double))]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_release"):
        fn = getattr(LIB_GDFT, "pg_release")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_request"):
        fn = getattr(LIB_GDFT, "pg_request")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_resolve_selection"):
        fn = getattr(LIB_GDFT, "pg_resolve_selection")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_val), ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_rfind"):
        fn = getattr(LIB_GDFT, "pg_rfind")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_route_keywords"):
        fn = getattr(LIB_GDFT, "pg_route_keywords")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_route_sections"):
        fn = getattr(LIB_GDFT, "pg_route_sections")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_rx"):
        fn = getattr(LIB_GDFT, "pg_rx")
        fn.restype = ctypes.POINTER(pg_re)
        fn.argtypes = [ctypes.c_char_p, ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_s"):
        fn = getattr(LIB_GDFT, "pg_s")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.POINTER(pg_val)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_set"):
        fn = getattr(LIB_GDFT, "pg_set")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_val), ctypes.c_char_p, ctypes.POINTER(pg_val)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_sha256"):
        fn = getattr(LIB_GDFT, "pg_sha256")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_slurp"):
        fn = getattr(LIB_GDFT, "pg_slurp")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_solve"):
        fn = getattr(LIB_GDFT, "pg_solve")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_sort"):
        fn = getattr(LIB_GDFT, "pg_sort")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_speed_level"):
        fn = getattr(LIB_GDFT, "pg_speed_level")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_split_items"):
        fn = getattr(LIB_GDFT, "pg_split_items")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p, ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_starts"):
        fn = getattr(LIB_GDFT, "pg_starts")
        fn.restype = ctypes.c_int
        fn.argtypes = [pg_span, ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_state_symmetry"):
        fn = getattr(LIB_GDFT, "pg_state_symmetry")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(pg_orbsym), ctypes.POINTER(ctypes.POINTER(pg_config)), ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_str"):
        fn = getattr(LIB_GDFT, "pg_str")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_strip"):
        fn = getattr(LIB_GDFT, "pg_strip")
        fn.restype = pg_span
        fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_strn"):
        fn = getattr(LIB_GDFT, "pg_strn")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_svd"):
        fn = getattr(LIB_GDFT, "pg_svd")
        fn.restype = None
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_symbol"):
        fn = getattr(LIB_GDFT, "pg_symbol")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_symmetry_classes"):
        fn = getattr(LIB_GDFT, "pg_symmetry_classes")
        fn.restype = pg_classes
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_group)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_symmetry_elements"):
        fn = getattr(LIB_GDFT, "pg_symmetry_elements")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_group), ctypes.POINTER(pg_classes), ctypes.POINTER(ctypes.POINTER(pg_element))]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_symmetry_value"):
        fn = getattr(LIB_GDFT, "pg_symmetry_value")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_fchk), ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_tfree"):
        fn = getattr(LIB_GDFT, "pg_tfree")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_tmalloc"):
        fn = getattr(LIB_GDFT, "pg_tmalloc")
        fn.restype = ctypes.c_void_p
        fn.argtypes = [ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_tmp"):
        fn = getattr(LIB_GDFT, "pg_tmp")
        fn.restype = ctypes.POINTER(pg_arena)
        fn.argtypes = []
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_trealloc"):
        fn = getattr(LIB_GDFT, "pg_trealloc")
        fn.restype = ctypes.c_void_p
        fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_tzalloc"):
        fn = getattr(LIB_GDFT, "pg_tzalloc")
        fn.restype = ctypes.c_void_p
        fn.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_unwrap"):
        fn = getattr(LIB_GDFT, "pg_unwrap")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_vec"):
        fn = getattr(LIB_GDFT, "pg_vec")
        fn.restype = ctypes.POINTER(pg_val)
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(ctypes.c_double), ctypes.c_size_t, ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_vib_trajectory"):
        fn = getattr(LIB_GDFT, "pg_vib_trajectory")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(pg_vib), ctypes.c_int, ctypes.c_double, ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_warning_code"):
        fn = getattr(LIB_GDFT, "pg_warning_code")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.c_char_p, ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_words"):
        fn = getattr(LIB_GDFT, "pg_words")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(pg_span), ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "pg_xyz_frames"):
        fn = getattr(LIB_GDFT, "pg_xyz_frames")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.POINTER(pg_arena), ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
_bind()
