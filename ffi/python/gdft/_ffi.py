"""Auto-generated ctypes FFI bindings for libgdft and libgdft_g16. Do not edit by hand."""

from __future__ import annotations
import ctypes
import pathlib as P
import sys


def _load_libs():
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    root = P.Path(__file__).resolve().parents[3]
    bdir = root / "build"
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
GDFT_IC_BOND = 0
GDFT_IC_ANGLE = 1
GDFT_IC_LIN = 2
GDFT_IC_TORS = 3
GDFT_IC_CART = 4
GDFT_SOLV_RADII_UFF = 0
GDFT_SOLV_RADII_BONDI = 1
GDFT_SOLV_RADII_SMD = 2
GDFT_GBS_MAXCTR = 128
GDFT_GBS_MAXPRIM = 64
GDFT_GBS_MAXTERM = 128
GDFT_GBS_MAXECPL = 6
GDFT_PG_ABEL = 8
GDFT_TRC_NARG = 3
GDFT_TRC_SPAN = 0
GDFT_TRC_COUNT = 1
GDFT_MEM_ARENA = 0
GDFT_MEM_SCR = 1
GDFT_MEM_BIG = 2
GDFT_MEM_KINDS = 3
GJF_MAXATM = 512
GJF_TEXT = 1024
GJF_MAXMOD = 16
GJF_MAXCHG = 256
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
GJF_PM7 = 40
GJF_PM6 = 41
GJF_AM1 = 42
GJF_MNDO = 43
GJF_PM3 = 44
GJF_ZINDO = 45
GJF_INDO = 46
GJF_CNDO = 47
GJF_DFTB = 48
GJF_FUNC_COUNT = 49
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
G16_MAXCYC = 512

gdft_irc_trace = ctypes.c_void_p
gdft_md_trace = ctypes.c_void_p
gdft_opt_trace = ctypes.c_void_p
gdft_optfn = ctypes.c_void_p
gdft_scf_hook = ctypes.c_void_p
gdft_td_hook = ctypes.c_void_p
gdft_trc_sink = ctypes.c_void_p
gdft_trc_visit = ctypes.c_void_p


class FILE(ctypes.Structure):
    pass


class __darwin_pthread_attr_t(ctypes.Structure):
    pass


class __darwin_pthread_cond_t(ctypes.Structure):
    pass


class __darwin_pthread_condattr_t(ctypes.Structure):
    pass


class __darwin_pthread_mutex_t(ctypes.Structure):
    pass


class __darwin_pthread_mutexattr_t(ctypes.Structure):
    pass


class __darwin_pthread_once_t(ctypes.Structure):
    pass


class __darwin_pthread_rwlock_t(ctypes.Structure):
    pass


class __darwin_pthread_rwlockattr_t(ctypes.Structure):
    pass


class g16_frame(ctypes.Structure):
    pass


class g16_func(ctypes.Structure):
    pass


class g16_trace(ctypes.Structure):
    pass


class gdft_blas(ctypes.Structure):
    pass


class gdft_cint(ctypes.Structure):
    pass


class gdft_ckopt(ctypes.Structure):
    pass


class gdft_ckpt(ctypes.Structure):
    pass


class gdft_coord(ctypes.Structure):
    pass


class gdft_ecp(ctypes.Structure):
    pass


class gdft_elem(ctypes.Structure):
    pass


class gdft_excont(ctypes.Structure):
    pass


class gdft_freq(ctypes.Structure):
    pass


class gdft_func(ctypes.Structure):
    pass


class gdft_gbs_block(ctypes.Structure):
    pass


class gdft_gbs_eblock(ctypes.Structure):
    pass


class gdft_irc_pt(ctypes.Structure):
    pass


class gdft_job(ctypes.Structure):
    pass


class gdft_md_pt(ctypes.Structure):
    pass


class gdft_metfac(ctypes.Structure):
    pass


class gdft_mexop(ctypes.Structure):
    pass


class gdft_mod(ctypes.Structure):
    pass


class gdft_oniom_spec(ctypes.Structure):
    pass


class gdft_opt_model(ctypes.Structure):
    pass


class gdft_opt_step(ctypes.Structure):
    pass


class gdft_pg(ctypes.Structure):
    pass


class gdft_pg_orb(ctypes.Structure):
    pass


class gdft_prop(ctypes.Structure):
    pass


class gdft_ref(ctypes.Structure):
    pass


class gdft_res(ctypes.Structure):
    pass


class gdft_sh(ctypes.Structure):
    pass


class gdft_spec(ctypes.Structure):
    pass


class gdft_state(ctypes.Structure):
    pass


class gdft_tbls(ctypes.Structure):
    pass


class gdft_td_iter(ctypes.Structure):
    pass


class gdft_trc_ev(ctypes.Structure):
    pass


class gdft_trc_stat(ctypes.Structure):
    pass


class gdft_warm(ctypes.Structure):
    pass


class gdft_xcbas(ctypes.Structure):
    pass


class gdft_xcfun(ctypes.Structure):
    pass


class gdft_xcfxc(ctypes.Structure):
    pass


class gdft_xcgrid(ctypes.Structure):
    pass


class gjf_job(ctypes.Structure):
    pass


class gjf_mod(ctypes.Structure):
    pass


class gjf_solvent(ctypes.Structure):
    pass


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
    ("ctr", (ctypes.c_float * 3)),
    ("rot", (ctypes.c_float * 9)),
    ("aop", ((ctypes.c_int * 3) * 8)),
]
g16_frame._fields_ = [
    ("pg", gdft_pg),
    ("rot", (ctypes.c_double * 9)),
    ("ctr", (ctypes.c_double * 3)),
]
g16_trace._fields_ = [
    ("out", ctypes.c_void_p),
    ("in", ctypes.POINTER(gjf_job)),
    ("frame", ctypes.POINTER(g16_frame)),
    ("bl", ctypes.POINTER(gdft_blas)),
    ("prop", ctypes.POINTER(gdft_prop)),
    ("job", ctypes.POINTER(gdft_job)),
    ("exe", ctypes.c_char_p),
    ("nn", ctypes.c_double),
    ("link", ctypes.c_int),
    ("wall", ctypes.c_double),
    ("cpu", ctypes.c_double),
    ("nadapt", ctypes.c_int),
    ("adapted", (ctypes.c_int * 8)),
    ("nstep", ctypes.c_int),
    ("ncycle", ctypes.c_int),
    ("energy", (ctypes.c_double * 512)),
    ("err", (ctypes.c_double * 512)),
    ("tdlog", ctypes.c_void_p),
    ("tdha", ctypes.POINTER(ctypes.c_float)),
    ("nimag", ctypes.c_int),
    ("zpe", ctypes.c_double),
    ("thermal", ctypes.c_double),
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
    ("trust", ctypes.c_float),
    ("pred", ctypes.c_float),
    ("fmax", ctypes.c_float),
    ("e_last", ctypes.c_double),
    ("hess", ctypes.POINTER(ctypes.c_float)),
    ("q_prev", ctypes.POINTER(ctypes.c_float)),
    ("g_prev", ctypes.POINTER(ctypes.c_float)),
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
    ("mo", ctypes.POINTER(ctypes.c_float)),
    ("eps", ctypes.POINTER(ctypes.c_float)),
    ("dens", ctypes.POINTER(ctypes.c_float)),
    ("mo_b", ctypes.POINTER(ctypes.c_float)),
    ("eps_b", ctypes.POINTER(ctypes.c_float)),
    ("spin_dens", ctypes.POINTER(ctypes.c_float)),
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
gdft_ecp._fields_ = [
    ("ncore", ctypes.c_int),
    ("lmax", ctypes.c_int),
    ("nterm", ctypes.c_int),
    ("ang", ctypes.POINTER(ctypes.c_int64)),
    ("power", ctypes.POINTER(ctypes.c_int64)),
    ("expn", ctypes.POINTER(ctypes.c_float)),
    ("coeff", ctypes.POINTER(ctypes.c_float)),
]
gdft_elem._fields_ = [
    ("z", ctypes.c_int),
    ("basis", ctypes.c_char_p),
    ("nshell", ctypes.c_int),
    ("shs", ctypes.POINTER(gdft_sh)),
    ("ecp", ctypes.POINTER(gdft_ecp)),
]
gdft_excont._fields_ = [
    ("occ", ctypes.c_int32),
    ("virt", ctypes.c_int32),
    ("deexc", ctypes.c_int32),
    ("coeff", ctypes.c_float),
]
gdft_freq._fields_ = [
    ("hess", ctypes.POINTER(ctypes.c_double)),
    ("dipd", ctypes.POINTER(ctypes.c_double)),
    ("polard", ctypes.POINTER(ctypes.c_double)),
    ("polar", (ctypes.c_double * 9)),
]
gdft_xcfun._fields_ = [
    ("cnt", ctypes.c_int64),
    ("kind", ctypes.POINTER(ctypes.c_int64)),
    ("wt", ctypes.POINTER(ctypes.c_float)),
    ("handle", ctypes.POINTER(ctypes.c_void_p)),
    ("fn", ctypes.POINTER(ctypes.c_void_p)),
]
gdft_xcfxc._fields_ = [
    ("cnt", ctypes.c_int),
    ("wt", ctypes.POINTER(ctypes.c_float)),
    ("kind", ctypes.POINTER(ctypes.c_int)),
    ("handle", ctypes.POINTER(ctypes.c_void_p)),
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
gdft_irc_pt._fields_ = [
    ("point", ctypes.c_int),
    ("dir", ctypes.c_int),
    ("path", ctypes.c_int),
    ("energy", ctypes.c_double),
    ("rxcoord", ctypes.c_double),
    ("grad_max", ctypes.c_double),
    ("xyz", ctypes.POINTER(ctypes.c_double)),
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
    ("opt_maxstep", ctypes.c_float),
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
    ("cc_tol", ctypes.c_float),
    ("eom_maxcyc", ctypes.c_int),
    ("eom_conv", ctypes.c_float),
    ("nzcore", ctypes.c_int),
    ("cas_maxcyc", ctypes.c_int),
    ("cas_conv", ctypes.c_float),
    ("cas_nroot", ctypes.c_int),
    ("cphf_maxit", ctypes.c_int),
    ("cphf_conv", ctypes.c_float),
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
    ("on_freq", ctypes.c_void_p),
    ("freq_ctx", ctypes.c_void_p),
    ("opt_conv", ctypes.c_float),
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
gdft_metfac._fields_ = [
    ("naux", ctypes.c_int64),
    ("nfit", ctypes.c_int64),
    ("low", ctypes.POINTER(ctypes.c_double)),
    ("scl", ctypes.POINTER(ctypes.c_double)),
    ("lowf", ctypes.POINTER(ctypes.c_float)),
    ("rm12", ctypes.POINTER(ctypes.c_float)),
]
gdft_mexop._fields_ = [
    ("op", ctypes.c_int),
    ("kind", ctypes.c_int),
    ("atm", (ctypes.c_int * 4)),
    ("v", ctypes.c_double),
]
gdft_mod._fields_ = [
    ("kind", ctypes.c_int),
    ("atm", (ctypes.c_int * 4)),
    ("nsteps", ctypes.c_int),
    ("step", ctypes.c_double),
    ("x", (gdft_mexop * 48)),
    ("nx", ctypes.c_int),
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
gdft_opt_model._fields_ = [
    ("nq", ctypes.c_int),
    ("neig", ctypes.c_int),
    ("nbx", ctypes.c_int),
    ("crd", ctypes.POINTER(gdft_coord)),
    ("q", ctypes.POINTER(ctypes.c_float)),
    ("grad", ctypes.POINTER(ctypes.c_float)),
    ("dq", ctypes.POINTER(ctypes.c_float)),
    ("hess", ctypes.POINTER(ctypes.c_float)),
    ("eig", ctypes.POINTER(ctypes.c_float)),
    ("bx_cart", ctypes.POINTER(ctypes.c_float)),
    ("bx_int", ctypes.POINTER(ctypes.c_float)),
    ("lambda", ctypes.c_float),
    ("trust", ctypes.c_float),
    ("scale", ctypes.c_float),
    ("pred", ctypes.c_float),
    ("de", ctypes.c_float),
    ("depred", ctypes.c_float),
]
gdft_opt_step._fields_ = [
    ("step", ctypes.c_int),
    ("maxstep", ctypes.c_int),
    ("iters", ctypes.c_int),
    ("scf_unconv", ctypes.c_int),
    ("opt_conv", ctypes.c_float),
    ("energy", ctypes.c_double),
    ("energy_root", ctypes.c_double),
    ("n_ex", ctypes.c_int),
    ("has_osc", ctypes.c_int),
    ("states", ctypes.POINTER(gdft_state)),
    ("fmax", ctypes.c_float),
    ("frms", ctypes.c_float),
    ("dmax", ctypes.c_float),
    ("drms", ctypes.c_float),
    ("xyz", ctypes.POINTER(ctypes.c_double)),
    ("grad", ctypes.POINTER(ctypes.c_double)),
    ("converged", ctypes.c_int),
    ("model", ctypes.POINTER(gdft_opt_model)),
    ("res", ctypes.POINTER(gdft_res)),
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
    ("r_mat", ctypes.POINTER(ctypes.c_float)),
]
gdft_prop._fields_ = [
    ("eps", ctypes.POINTER(ctypes.c_float)),
    ("irr", ctypes.POINTER(ctypes.c_int)),
    ("cond", ctypes.POINTER(ctypes.c_float)),
    ("cap", ctypes.c_int),
    ("nmo", ctypes.c_int),
    ("nocc", ctypes.c_int),
    ("guess", ctypes.POINTER(ctypes.c_int)),
    ("nirr", ctypes.c_int),
    ("irr_name", ((ctypes.c_char * 4) * 8)),
    ("prod", ((ctypes.c_ubyte * 8) * 8)),
    ("eps_b", ctypes.POINTER(ctypes.c_float)),
    ("irr_b", ctypes.POINTER(ctypes.c_int)),
    ("guess_b", ctypes.POINTER(ctypes.c_int)),
    ("spin", ctypes.POINTER(ctypes.c_float)),
    ("mopop", ctypes.POINTER(ctypes.c_float)),
    ("nbeta", ctypes.c_int),
    ("nspin", ctypes.c_int),
    ("sym_ke", (ctypes.c_float * 8)),
    ("ke", ctypes.c_float),
    ("en", ctypes.c_float),
    ("r2", ctypes.c_float),
    ("mom", (ctypes.c_float * 34)),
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
    ("stage_ms", (ctypes.c_double * 9)),
]
gdft_sh._fields_ = [
    ("l", ctypes.c_int),
    ("nprim", ctypes.c_int),
    ("nctr", ctypes.c_int),
    ("expn", ctypes.POINTER(ctypes.c_double)),
    ("coeffs", ctypes.POINTER(ctypes.c_double)),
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
]
gdft_state._fields_ = [
    ("ha", ctypes.c_double),
    ("mult", ctypes.c_int),
    ("dip", (ctypes.c_float * 3)),
    ("vel", (ctypes.c_float * 3)),
    ("mag", (ctypes.c_float * 3)),
    ("quad", (ctypes.c_float * 6)),
    ("rot_len", (ctypes.c_float * 3)),
    ("rot_vel", (ctypes.c_float * 3)),
    ("em_angle", ctypes.c_float),
    ("sym", (ctypes.c_char * 8)),
    ("osc", ctypes.c_float),
    ("oscv", ctypes.c_float),
    ("ncont", ctypes.c_int),
    ("cont", (gdft_excont * 50)),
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
gdft_td_iter._fields_ = [
    ("mult", ctypes.c_int),
    ("iter", ctypes.c_int),
    ("dim", ctypes.c_int64),
    ("nnew", ctypes.c_int64),
    ("cap", ctypes.c_int64),
    ("npair", ctypes.c_int64),
    ("nroot", ctypes.c_int),
    ("ha", ctypes.POINTER(ctypes.c_float)),
    ("delta", ctypes.POINTER(ctypes.c_float)),
    ("tol", ctypes.c_float),
    ("done", ctypes.c_int),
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
gdft_warm._fields_ = [
    ("dens", ctypes.POINTER(ctypes.c_double)),
    ("size", ctypes.c_int64),
]
gdft_xcbas._fields_ = [
    ("ctrs", ctypes.POINTER(ctypes.c_float)),
    ("atoms", ctypes.POINTER(ctypes.c_int64)),
    ("lmom", ctypes.POINTER(ctypes.c_int64)),
    ("prim0", ctypes.POINTER(ctypes.c_int64)),
    ("nprim", ctypes.POINTER(ctypes.c_int64)),
    ("c0", ctypes.POINTER(ctypes.c_int64)),
    ("nctr", ctypes.POINTER(ctypes.c_int64)),
    ("expn", ctypes.POINTER(ctypes.c_float)),
    ("coeffs", ctypes.POINTER(ctypes.c_float)),
    ("min_exp", ctypes.POINTER(ctypes.c_float)),
    ("fn0", ctypes.POINTER(ctypes.c_int64)),
    ("nfn", ctypes.POINTER(ctypes.c_int64)),
    ("nmono", ctypes.POINTER(ctypes.c_int64)),
    ("mpow", ctypes.POINTER(ctypes.c_int64)),
    ("row_offs", ctypes.POINTER(ctypes.c_int64)),
    ("term0", ctypes.POINTER(ctypes.c_int64)),
    ("term_c", ctypes.POINTER(ctypes.c_float)),
    ("term_mono", ctypes.POINTER(ctypes.c_int64)),
    ("term_nr", ctypes.POINTER(ctypes.c_int64)),
    ("nshell", ctypes.c_int64),
    ("nao", ctypes.c_int64),
    ("nmono_tot", ctypes.c_int64),
    ("exp_cut", ctypes.c_float),
    ("cartd", ctypes.c_int64),
]
gdft_xcgrid._fields_ = [
    ("nblk", ctypes.c_int64),
    ("blks", ctypes.POINTER(ctypes.c_int64)),
    ("pts", ctypes.POINTER(ctypes.c_float)),
    ("wts", ctypes.POINTER(ctypes.c_float)),
    ("act", ctypes.POINTER(ctypes.c_int64)),
    ("fns", ctypes.POINTER(ctypes.c_int64)),
    ("starts", ctypes.POINTER(ctypes.c_int64)),
    ("offs", ctypes.POINTER(ctypes.c_int64)),
    ("cache", ctypes.POINTER(ctypes.c_float)),
    ("cache_ord", ctypes.c_int64),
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
    ("iop376", ctypes.c_int),
    ("iop377", ctypes.c_int),
    ("iop378", ctypes.c_int),
    ("iop17", ctypes.c_int),
    ("iop1152", ctypes.c_int),
    ("iop_custom", ctypes.c_int),
    ("iop_hfx", ctypes.c_double),
    ("iop_dfx", (ctypes.c_double * 4)),
    ("opt_conv", ctypes.c_double),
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


def _bind():
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_block_back"):
        fn = getattr(LIB_G16, "g16_block_back")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(g16_frame), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_elem"):
        fn = getattr(LIB_G16, "g16_elem")
        fn.restype = ctypes.POINTER(gdft_elem)
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_int]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_eval_mem"):
        fn = getattr(LIB_G16, "g16_eval_mem")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_size_t)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_formula"):
        fn = getattr(LIB_G16, "g16_formula")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gjf_job), ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_frac"):
        fn = getattr(LIB_G16, "g16_frac")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_frame_back"):
        fn = getattr(LIB_G16, "g16_frame_back")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(g16_frame),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_frame_set"):
        fn = getattr(LIB_G16, "g16_frame_set")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(g16_frame), ctypes.POINTER(gjf_job), ctypes.POINTER(gdft_blas)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_freq_step"):
        fn = getattr(LIB_G16, "g16_freq_step")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gjf_job)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_func_close"):
        fn = getattr(LIB_G16, "g16_func_close")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(g16_func)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_func_get"):
        fn = getattr(LIB_G16, "g16_func_get")
        fn.restype = ctypes.POINTER(gdft_func)
        fn.argtypes = [ctypes.POINTER(g16_func), ctypes.c_int]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_func_name"):
        fn = getattr(LIB_G16, "g16_func_name")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.c_int]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_func_open"):
        fn = getattr(LIB_G16, "g16_func_open")
        fn.restype = ctypes.POINTER(g16_func)
        fn.argtypes = [ctypes.c_int]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_func_open_iop"):
        fn = getattr(LIB_G16, "g16_func_open_iop")
        fn.restype = ctypes.POINTER(g16_func)
        fn.argtypes = [ctypes.POINTER(gjf_job), ctypes.c_char_p, ctypes.c_size_t]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_gjf_parse_str"):
        fn = getattr(LIB_G16, "g16_gjf_parse_str")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_char_p, ctypes.POINTER(gjf_job), ctypes.c_char_p, ctypes.c_size_t]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_job_init"):
        fn = getattr(LIB_G16, "g16_job_init")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(gdft_job),
            ctypes.POINTER(gjf_job),
            ctypes.POINTER(g16_func),
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_link"):
        fn = getattr(LIB_G16, "g16_link")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(g16_trace), ctypes.c_int]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_method"):
        fn = getattr(LIB_G16, "g16_method")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.c_int, ctypes.c_int]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_method_job"):
        fn = getattr(LIB_G16, "g16_method_job")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.POINTER(gjf_job), ctypes.c_int]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_nbas"):
        fn = getattr(LIB_G16, "g16_nbas")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gjf_job), ctypes.POINTER(gdft_job)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_nn_energy"):
        fn = getattr(LIB_G16, "g16_nn_energy")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.POINTER(gjf_job), ctypes.POINTER(ctypes.c_double)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_on_cycle"):
        fn = getattr(LIB_G16, "g16_on_cycle")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_double]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_on_freq"):
        fn = getattr(LIB_G16, "g16_on_freq")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_on_step"):
        fn = getattr(LIB_G16, "g16_on_step")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(gdft_opt_step)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_on_td"):
        fn = getattr(LIB_G16, "g16_on_td")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(gdft_td_iter)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_on_td_js"):
        fn = getattr(LIB_G16, "g16_on_td_js")
        fn.restype = None
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_oniom_run"):
        fn = getattr(LIB_G16, "g16_oniom_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(gjf_job),
            ctypes.POINTER(gdft_job),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(gdft_res),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_print_archive"):
        fn = getattr(LIB_G16, "g16_print_archive")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(g16_trace), ctypes.POINTER(gdft_res), ctypes.POINTER(ctypes.c_double)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_print_banner"):
        fn = getattr(LIB_G16, "g16_print_banner")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_print_basis"):
        fn = getattr(LIB_G16, "g16_print_basis")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(gjf_job), ctypes.POINTER(gdft_job)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_print_berny"):
        fn = getattr(LIB_G16, "g16_print_berny")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(gdft_opt_step)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_print_dexp"):
        fn = getattr(LIB_G16, "g16_print_dexp")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_double]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_print_end"):
        fn = getattr(LIB_G16, "g16_print_end")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_print_forces"):
        fn = getattr(LIB_G16, "g16_print_forces")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(gjf_job),
            ctypes.POINTER(g16_frame),
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_print_freq"):
        fn = getattr(LIB_G16, "g16_print_freq")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(g16_trace), ctypes.POINTER(gdft_res), ctypes.POINTER(ctypes.c_double)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_print_geom"):
        fn = getattr(LIB_G16, "g16_print_geom")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(gjf_job),
            ctypes.POINTER(g16_frame),
            ctypes.POINTER(gdft_blas),
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_print_header"):
        fn = getattr(LIB_G16, "g16_print_header")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(g16_trace)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_print_irreps"):
        fn = getattr(LIB_G16, "g16_print_irreps")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(gdft_prop),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_print_orbsym"):
        fn = getattr(LIB_G16, "g16_print_orbsym")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(gdft_prop)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_print_pop"):
        fn = getattr(LIB_G16, "g16_print_pop")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(gjf_job), ctypes.POINTER(gdft_prop), ctypes.c_double]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_print_scf"):
        fn = getattr(LIB_G16, "g16_print_scf")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(g16_trace), ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_res)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_print_scf_error"):
        fn = getattr(LIB_G16, "g16_print_scf_error")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_print_start"):
        fn = getattr(LIB_G16, "g16_print_start")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(gdft_job)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_print_states"):
        fn = getattr(LIB_G16, "g16_print_states")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(gjf_job), ctypes.POINTER(gdft_res)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_print_system"):
        fn = getattr(LIB_G16, "g16_print_system")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(g16_trace), ctypes.POINTER(gdft_job)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_print_td_iters"):
        fn = getattr(LIB_G16, "g16_print_td_iters")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(g16_trace), ctypes.POINTER(gdft_res)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_print_times"):
        fn = getattr(LIB_G16, "g16_print_times")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_print_vib_ext"):
        fn = getattr(LIB_G16, "g16_print_vib_ext")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(g16_trace),
            ctypes.POINTER(gdft_job),
            ctypes.POINTER(gdft_res),
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_res_free"):
        fn = getattr(LIB_G16, "g16_res_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_res)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_restart"):
        fn = getattr(LIB_G16, "g16_restart")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(gjf_job),
            ctypes.c_char_p,
            ctypes.POINTER(gdft_ckpt),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_run"):
        fn = getattr(LIB_G16, "g16_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(gjf_job), ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_run_step"):
        fn = getattr(LIB_G16, "g16_run_step")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(gjf_job),
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_same_shells"):
        fn = getattr(LIB_G16, "g16_same_shells")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gjf_job), ctypes.POINTER(gdft_job), ctypes.POINTER(gdft_ckpt)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_scratch_path"):
        fn = getattr(LIB_G16, "g16_scratch_path")
        fn.restype = None
        fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_state_irr"):
        fn = getattr(LIB_G16, "g16_state_irr")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_prop), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_step_raw"):
        fn = getattr(LIB_G16, "g16_step_raw")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(gjf_job),
            ctypes.c_int,
            ctypes.POINTER(gdft_res),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
    if LIB_G16 is not None and hasattr(LIB_G16, "g16_symbol"):
        fn = getattr(LIB_G16, "g16_symbol")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_3body"):
        fn = getattr(LIB_GDFT, "gdft_3body")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_3c_blk_grad"):
        fn = getattr(LIB_GDFT, "gdft_3c_blk_grad")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_3c_blks"):
        fn = getattr(LIB_GDFT, "gdft_3c_blks")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_3c_deriv"):
        fn = getattr(LIB_GDFT, "gdft_3c_deriv")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_3c_full"):
        fn = getattr(LIB_GDFT, "gdft_3c_full")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_3c_grad"):
        fn = getattr(LIB_GDFT, "gdft_3c_grad")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_3c_mirror"):
        fn = getattr(LIB_GDFT, "gdft_3c_mirror")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_3c_pack"):
        fn = getattr(LIB_GDFT, "gdft_3c_pack")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_3c_pack_d"):
        fn = getattr(LIB_GDFT, "gdft_3c_pack_d")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_3c_wts"):
        fn = getattr(LIB_GDFT, "gdft_3c_wts")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_act_pairs"):
        fn = getattr(LIB_GDFT, "gdft_act_pairs")
        fn.restype = ctypes.c_int64
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ana_mov3"):
        fn = getattr(LIB_GDFT, "gdft_ana_mov3")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_atom_extents"):
        fn = getattr(LIB_GDFT, "gdft_atom_extents")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_double,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_atom_srcs"):
        fn = getattr(LIB_GDFT, "gdft_atom_srcs")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_axis_tbls"):
        fn = getattr(LIB_GDFT, "gdft_axis_tbls")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bas_eval"):
        fn = getattr(LIB_GDFT, "gdft_bas_eval")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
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
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bas_scr"):
        fn = getattr(LIB_GDFT, "gdft_bas_scr")
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bas_sh"):
        fn = getattr(LIB_GDFT, "gdft_bas_sh")
        fn.restype = ctypes.POINTER(ctypes.c_int64)
        fn.argtypes = [ctypes.c_void_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_becke"):
        fn = getattr(LIB_GDFT, "gdft_becke")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_becke_grad"):
        fn = getattr(LIB_GDFT, "gdft_becke_grad")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_becke_hess"):
        fn = getattr(LIB_GDFT, "gdft_becke_hess")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_becke_pts_d1"):
        fn = getattr(LIB_GDFT, "gdft_becke_pts_d1")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_big_alloc"):
        fn = getattr(LIB_GDFT, "gdft_big_alloc")
        fn.restype = ctypes.c_void_p
        fn.argtypes = [ctypes.c_size_t]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_big_free"):
        fn = getattr(LIB_GDFT, "gdft_big_free")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_blk_starts"):
        fn = getattr(LIB_GDFT, "gdft_blk_starts")
        fn.restype = ctypes.c_int64
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_bpcg_step"):
        fn = getattr(LIB_GDFT, "gdft_bpcg_step")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_cg_step"):
        fn = getattr(LIB_GDFT, "gdft_cg_step")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chelpg"):
        fn = getattr(LIB_GDFT, "gdft_chelpg")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chem_caxes"):
        fn = getattr(LIB_GDFT, "gdft_chem_caxes")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chem_dmap"):
        fn = getattr(LIB_GDFT, "gdft_chem_dmap")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chem_iaxes"):
        fn = getattr(LIB_GDFT, "gdft_chem_iaxes")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chem_mhess"):
        fn = getattr(LIB_GDFT, "gdft_chem_mhess")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chem_mop"):
        fn = getattr(LIB_GDFT, "gdft_chem_mop")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chem_pexp"):
        fn = getattr(LIB_GDFT, "gdft_chem_pexp")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chem_pmap"):
        fn = getattr(LIB_GDFT, "gdft_chem_pmap")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chem_pred"):
        fn = getattr(LIB_GDFT, "gdft_chem_pred")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chem_xform"):
        fn = getattr(LIB_GDFT, "gdft_chem_xform")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chg_grad"):
        fn = getattr(LIB_GDFT, "gdft_chg_grad")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chg_hess"):
        fn = getattr(LIB_GDFT, "gdft_chg_hess")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chg_params"):
        fn = getattr(LIB_GDFT, "gdft_chg_params")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_chg_vpot"):
        fn = getattr(LIB_GDFT, "gdft_chg_vpot")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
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
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_conv_k"):
        fn = getattr(LIB_GDFT, "gdft_conv_k")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_conv_tk"):
        fn = getattr(LIB_GDFT, "gdft_conv_tk")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_core_rep"):
        fn = getattr(LIB_GDFT, "gdft_core_rep")
        fn.restype = ctypes.c_float
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_cosx_acc"):
        fn = getattr(LIB_GDFT, "gdft_cosx_acc")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_cosx_pairs"):
        fn = getattr(LIB_GDFT, "gdft_cosx_pairs")
        fn.restype = ctypes.c_int64
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_cosx_sym"):
        fn = getattr(LIB_GDFT, "gdft_cosx_sym")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_float)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_cosx_vecs"):
        fn = getattr(LIB_GDFT, "gdft_cosx_vecs")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_coul_ex"):
        fn = getattr(LIB_GDFT, "gdft_coul_ex")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_coul_frc"):
        fn = getattr(LIB_GDFT, "gdft_coul_frc")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_coul_hess"):
        fn = getattr(LIB_GDFT, "gdft_coul_hess")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_coul_op"):
        fn = getattr(LIB_GDFT, "gdft_coul_op")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_coul_vec"):
        fn = getattr(LIB_GDFT, "gdft_coul_vec")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ctr_sh"):
        fn = getattr(LIB_GDFT, "gdft_ctr_sh")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ctr_shf"):
        fn = getattr(LIB_GDFT, "gdft_ctr_shf")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dav_corr"):
        fn = getattr(LIB_GDFT, "gdft_dav_corr")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dav_orth"):
        fn = getattr(LIB_GDFT, "gdft_dav_orth")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dav_rpa"):
        fn = getattr(LIB_GDFT, "gdft_dav_rpa")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dav_step"):
        fn = getattr(LIB_GDFT, "gdft_dav_step")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dav_tda"):
        fn = getattr(LIB_GDFT, "gdft_dav_tda")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_chacc"):
        fn = getattr(LIB_GDFT, "gdft_df_chacc")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_chd"):
        fn = getattr(LIB_GDFT, "gdft_df_chd")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_coul"):
        fn = getattr(LIB_GDFT, "gdft_df_coul")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(gdft_metfac),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_ex_f"):
        fn = getattr(LIB_GDFT, "gdft_df_ex_f")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_facs"):
        fn = getattr(LIB_GDFT, "gdft_df_facs")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_grad"):
        fn = getattr(LIB_GDFT, "gdft_df_grad")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(gdft_metfac),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_gram"):
        fn = getattr(LIB_GDFT, "gdft_df_gram")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(gdft_blas),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(gdft_metfac),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_gwts"):
        fn = getattr(LIB_GDFT, "gdft_df_gwts")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(gdft_metfac),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_hess2"):
        fn = getattr(LIB_GDFT, "gdft_df_hess2")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_jblk"):
        fn = getattr(LIB_GDFT, "gdft_df_jblk")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_jd"):
        fn = getattr(LIB_GDFT, "gdft_df_jd")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_make"):
        fn = getattr(LIB_GDFT, "gdft_df_make")
        fn.restype = ctypes.c_int64
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.POINTER(gdft_metfac),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_mhess"):
        fn = getattr(LIB_GDFT, "gdft_df_mhess")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_mresp"):
        fn = getattr(LIB_GDFT, "gdft_df_mresp")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_df_tk"):
        fn = getattr(LIB_GDFT, "gdft_df_tk")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dip"):
        fn = getattr(LIB_GDFT, "gdft_dip")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_disp"):
        fn = getattr(LIB_GDFT, "gdft_disp")
        fn.restype = ctypes.c_float
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dkh2_ham"):
        fn = getattr(LIB_GDFT, "gdft_dkh2_ham")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dl_frc"):
        fn = getattr(LIB_GDFT, "gdft_dl_frc")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dl_hess"):
        fn = getattr(LIB_GDFT, "gdft_dl_hess")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dl_op"):
        fn = getattr(LIB_GDFT, "gdft_dl_op")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_dl_vec"):
        fn = getattr(LIB_GDFT, "gdft_dl_vec")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ecp_act"):
        fn = getattr(LIB_GDFT, "gdft_ecp_act")
        fn.restype = ctypes.c_int64
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ecp_agrad"):
        fn = getattr(LIB_GDFT, "gdft_ecp_agrad")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ecp_cgrad"):
        fn = getattr(LIB_GDFT, "gdft_ecp_cgrad")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ecp_chess"):
        fn = getattr(LIB_GDFT, "gdft_ecp_chess")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ecp_cmat"):
        fn = getattr(LIB_GDFT, "gdft_ecp_cmat")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ecp_harm"):
        fn = getattr(LIB_GDFT, "gdft_ecp_harm")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ecp_hprep"):
        fn = getattr(LIB_GDFT, "gdft_ecp_hprep")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ecp_pts"):
        fn = getattr(LIB_GDFT, "gdft_ecp_pts")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ecp_radial"):
        fn = getattr(LIB_GDFT, "gdft_ecp_radial")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ecp_scatter"):
        fn = getattr(LIB_GDFT, "gdft_ecp_scatter")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ecp_sym"):
        fn = getattr(LIB_GDFT, "gdft_ecp_sym")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int64, ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_erf"):
        fn = getattr(LIB_GDFT, "gdft_erf")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int64, ctypes.POINTER(ctypes.c_float)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ex_tensor"):
        fn = getattr(LIB_GDFT, "gdft_ex_tensor")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_1e"):
        fn = getattr(LIB_GDFT, "gdft_exg_1e")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_chblk"):
        fn = getattr(LIB_GDFT, "gdft_exg_chblk")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_dfjw"):
        fn = getattr(LIB_GDFT, "gdft_exg_dfjw")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_dfk"):
        fn = getattr(LIB_GDFT, "gdft_exg_dfk")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_jwts"):
        fn = getattr(LIB_GDFT, "gdft_exg_jwts")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_nacatm"):
        fn = getattr(LIB_GDFT, "gdft_exg_nacatm")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_nacdm"):
        fn = getattr(LIB_GDFT, "gdft_exg_nacdm")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_sfconv"):
        fn = getattr(LIB_GDFT, "gdft_exg_sfconv")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_sfdf"):
        fn = getattr(LIB_GDFT, "gdft_exg_sfdf")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_tmom"):
        fn = getattr(LIB_GDFT, "gdft_exg_tmom")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_w"):
        fn = getattr(LIB_GDFT, "gdft_exg_w")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_zdm"):
        fn = getattr(LIB_GDFT, "gdft_exg_zdm")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_exg_zrhs"):
        fn = getattr(LIB_GDFT, "gdft_exg_zrhs")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_expand_occ"):
        fn = getattr(LIB_GDFT, "gdft_expand_occ")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_fchk_save"):
        fn = getattr(LIB_GDFT, "gdft_fchk_save")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_ckpt), ctypes.c_char_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_fcht_run"):
        fn = getattr(LIB_GDFT, "gdft_fcht_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(gdft_blas),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_double,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_field_fd_run"):
        fn = getattr(LIB_GDFT, "gdft_field_fd_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gather_proj"):
        fn = getattr(LIB_GDFT, "gdft_gather_proj")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gbs_efree"):
        fn = getattr(LIB_GDFT, "gdft_gbs_efree")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_gbs_eblock)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gbs_enext"):
        fn = getattr(LIB_GDFT, "gdft_gbs_enext")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(gdft_gbs_eblock),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gbs_free"):
        fn = getattr(LIB_GDFT, "gdft_gbs_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_gbs_block)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gbs_next"):
        fn = getattr(LIB_GDFT, "gdft_gbs_next")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(gdft_gbs_block),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gcp_e_grad"):
        fn = getattr(LIB_GDFT, "gdft_gcp_e_grad")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_bmat"):
        fn = getattr(LIB_GDFT, "gdft_geom_bmat")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_bofill"):
        fn = getattr(LIB_GDFT, "gdft_geom_bofill")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_bonds"):
        fn = getattr(LIB_GDFT, "gdft_geom_bonds")
        fn.restype = ctypes.c_int64
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_bxf"):
        fn = getattr(LIB_GDFT, "gdft_geom_bxf")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_cproj"):
        fn = getattr(LIB_GDFT, "gdft_geom_cproj")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_dq"):
        fn = getattr(LIB_GDFT, "gdft_geom_dq")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_hinv"):
        fn = getattr(LIB_GDFT, "gdft_geom_hinv")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_ibasis"):
        fn = getattr(LIB_GDFT, "gdft_geom_ibasis")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_irc"):
        fn = getattr(LIB_GDFT, "gdft_geom_irc")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_minm"):
        fn = getattr(LIB_GDFT, "gdft_geom_minm")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_nebf"):
        fn = getattr(LIB_GDFT, "gdft_geom_nebf")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_nebs"):
        fn = getattr(LIB_GDFT, "gdft_geom_nebs")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_pbfgs"):
        fn = getattr(LIB_GDFT, "gdft_geom_pbfgs")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_perp"):
        fn = getattr(LIB_GDFT, "gdft_geom_perp")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_phess"):
        fn = getattr(LIB_GDFT, "gdft_geom_phess")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_pinv"):
        fn = getattr(LIB_GDFT, "gdft_geom_pinv")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_prfo"):
        fn = getattr(LIB_GDFT, "gdft_geom_prfo")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_q"):
        fn = getattr(LIB_GDFT, "gdft_geom_q")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_geom_reparam"):
        fn = getattr(LIB_GDFT, "gdft_geom_reparam")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_float)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_gic_prim"):
        fn = getattr(LIB_GDFT, "gdft_gic_prim")
        fn.restype = ctypes.c_double
        fn.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_grid_ctr"):
        fn = getattr(LIB_GDFT, "gdft_grid_ctr")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_grid_grad"):
        fn = getattr(LIB_GDFT, "gdft_grid_grad")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_grid_vpot"):
        fn = getattr(LIB_GDFT, "gdft_grid_vpot")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_grp_moms"):
        fn = getattr(LIB_GDFT, "gdft_grp_moms")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_grp_rows"):
        fn = getattr(LIB_GDFT, "gdft_grp_rows")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_grp_sum"):
        fn = getattr(LIB_GDFT, "gdft_grp_sum")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_harm"):
        fn = getattr(LIB_GDFT, "gdft_harm")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_hbonds"):
        fn = getattr(LIB_GDFT, "gdft_hbonds")
        fn.restype = ctypes.c_float
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_inertia"):
        fn = getattr(LIB_GDFT, "gdft_inertia")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_int_mat"):
        fn = getattr(LIB_GDFT, "gdft_int_mat")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_inter_levels"):
        fn = getattr(LIB_GDFT, "gdft_inter_levels")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_inter_lists"):
        fn = getattr(LIB_GDFT, "gdft_inter_lists")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_inter_tensor"):
        fn = getattr(LIB_GDFT, "gdft_inter_tensor")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_irc_run"):
        fn = getattr(LIB_GDFT, "gdft_irc_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(gdft_job),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            gdft_irc_trace,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(gdft_res),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_iswig_sw"):
        fn = getattr(LIB_GDFT, "gdft_iswig_sw")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_job_run"):
        fn = getattr(LIB_GDFT, "gdft_job_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_int, ctypes.POINTER(gdft_warm), ctypes.POINTER(gdft_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_krylov_orth"):
        fn = getattr(LIB_GDFT, "gdft_krylov_orth")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_krylov_res"):
        fn = getattr(LIB_GDFT, "gdft_krylov_res")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_loc_frame"):
        fn = getattr(LIB_GDFT, "gdft_loc_frame")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_lowdin_q"):
        fn = getattr(LIB_GDFT, "gdft_lowdin_q")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_md_run"):
        fn = getattr(LIB_GDFT, "gdft_md_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(gdft_job),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            gdft_md_trace,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(gdft_res),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_md_sample"):
        fn = getattr(LIB_GDFT, "gdft_md_sample")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(gdft_job),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            gdft_md_trace,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(gdft_res),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metfac_coeff"):
        fn = getattr(LIB_GDFT, "gdft_metfac_coeff")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(gdft_blas),
            ctypes.POINTER(gdft_metfac),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metfac_facs"):
        fn = getattr(LIB_GDFT, "gdft_metfac_facs")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(gdft_blas),
            ctypes.POINTER(gdft_metfac),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metfac_facs_d"):
        fn = getattr(LIB_GDFT, "gdft_metfac_facs_d")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(gdft_blas),
            ctypes.POINTER(gdft_metfac),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metfac_free"):
        fn = getattr(LIB_GDFT, "gdft_metfac_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_metfac)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metfac_init"):
        fn = getattr(LIB_GDFT, "gdft_metfac_init")
        fn.restype = ctypes.c_int64
        fn.argtypes = [
            ctypes.POINTER(gdft_blas),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_double,
            ctypes.POINTER(gdft_metfac),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metfac_rtx_d"):
        fn = getattr(LIB_GDFT, "gdft_metfac_rtx_d")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(gdft_blas),
            ctypes.POINTER(gdft_metfac),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metfac_rx"):
        fn = getattr(LIB_GDFT, "gdft_metfac_rx")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(gdft_blas),
            ctypes.POINTER(gdft_metfac),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metfac_rx_d"):
        fn = getattr(LIB_GDFT, "gdft_metfac_rx_d")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(gdft_blas),
            ctypes.POINTER(gdft_metfac),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metfac_solve"):
        fn = getattr(LIB_GDFT, "gdft_metfac_solve")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(gdft_blas),
            ctypes.POINTER(gdft_metfac),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metric_gcoeff"):
        fn = getattr(LIB_GDFT, "gdft_metric_gcoeff")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metric_grad"):
        fn = getattr(LIB_GDFT, "gdft_metric_grad")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metric_ichol"):
        fn = getattr(LIB_GDFT, "gdft_metric_ichol")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_metric_ifac"):
        fn = getattr(LIB_GDFT, "gdft_metric_ifac")
        fn.restype = ctypes.c_int64
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mex_eval"):
        fn = getattr(LIB_GDFT, "gdft_mex_eval")
        fn.restype = ctypes.c_double
        fn.argtypes = [
            ctypes.POINTER(gdft_mexop),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_min_exp"):
        fn = getattr(LIB_GDFT, "gdft_min_exp")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mo_comb"):
        fn = getattr(LIB_GDFT, "gdft_mo_comb")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mo_coul"):
        fn = getattr(LIB_GDFT, "gdft_mo_coul")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mo_ex"):
        fn = getattr(LIB_GDFT, "gdft_mo_ex")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mo_exf"):
        fn = getattr(LIB_GDFT, "gdft_mo_exf")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mo_facs"):
        fn = getattr(LIB_GDFT, "gdft_mo_facs")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mull_q"):
        fn = getattr(LIB_GDFT, "gdft_mull_q")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mv_d"):
        fn = getattr(LIB_GDFT, "gdft_mv_d")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_mv_f"):
        fn = getattr(LIB_GDFT, "gdft_mv_f")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_nac_run"):
        fn = getattr(LIB_GDFT, "gdft_nac_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(gdft_job),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_near_field"):
        fn = getattr(LIB_GDFT, "gdft_near_field")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_near_proj"):
        fn = getattr(LIB_GDFT, "gdft_near_proj")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_nmr_contract"):
        fn = getattr(LIB_GDFT, "gdft_nmr_contract")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_nmr_dens"):
        fn = getattr(LIB_GDFT, "gdft_nmr_dens")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_nuc_frc"):
        fn = getattr(LIB_GDFT, "gdft_nuc_frc")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_nuc_grad"):
        fn = getattr(LIB_GDFT, "gdft_nuc_grad")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_nuc_v1"):
        fn = getattr(LIB_GDFT, "gdft_nuc_v1")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_nuc_vh"):
        fn = getattr(LIB_GDFT, "gdft_nuc_vh")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_nuc_vpot"):
        fn = getattr(LIB_GDFT, "gdft_nuc_vpot")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_oniom_run"):
        fn = getattr(LIB_GDFT, "gdft_oniom_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(gdft_job),
            ctypes.POINTER(gdft_oniom_spec),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(gdft_res),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_opt_coords"):
        fn = getattr(LIB_GDFT, "gdft_opt_coords")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(gdft_job),
            ctypes.c_int,
            ctypes.POINTER(gdft_coord),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_opt_run"):
        fn = getattr(LIB_GDFT, "gdft_opt_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(gdft_job),
            ctypes.POINTER(ctypes.c_double),
            gdft_opt_trace,
            ctypes.c_void_p,
            ctypes.POINTER(gdft_res),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pack_rows"):
        fn = getattr(LIB_GDFT, "gdft_pack_rows")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pair_chgs"):
        fn = getattr(LIB_GDFT, "gdft_pair_chgs")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pair_ctrs"):
        fn = getattr(LIB_GDFT, "gdft_pair_ctrs")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pair_field"):
        fn = getattr(LIB_GDFT, "gdft_pair_field")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pair_grad"):
        fn = getattr(LIB_GDFT, "gdft_pair_grad")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pair_ints"):
        fn = getattr(LIB_GDFT, "gdft_pair_ints")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pair_moms"):
        fn = getattr(LIB_GDFT, "gdft_pair_moms")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pair_scr"):
        fn = getattr(LIB_GDFT, "gdft_pair_scr")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pbc_run"):
        fn = getattr(LIB_GDFT, "gdft_pbc_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_job), ctypes.c_int, ctypes.POINTER(gdft_res)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pcm_apply"):
        fn = getattr(LIB_GDFT, "gdft_pcm_apply")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pcm_fac"):
        fn = getattr(LIB_GDFT, "gdft_pcm_fac")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pcm_mul"):
        fn = getattr(LIB_GDFT, "gdft_pcm_mul")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pcm_rxn"):
        fn = getattr(LIB_GDFT, "gdft_pcm_rxn")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pcm_solve"):
        fn = getattr(LIB_GDFT, "gdft_pcm_solve")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pcm_system"):
        fn = getattr(LIB_GDFT, "gdft_pcm_system")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pg_adapt"):
        fn = getattr(LIB_GDFT, "gdft_pg_adapt")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(gdft_pg),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pg_find"):
        fn = getattr(LIB_GDFT, "gdft_pg_find")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(gdft_blas),
            ctypes.c_float,
            ctypes.POINTER(gdft_pg),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pg_irreps"):
        fn = getattr(LIB_GDFT, "gdft_pg_irreps")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.POINTER(gdft_pg), ctypes.c_void_p, ctypes.c_void_p]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pg_mass"):
        fn = getattr(LIB_GDFT, "gdft_pg_mass")
        fn.restype = ctypes.c_float
        fn.argtypes = [ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pg_orbits"):
        fn = getattr(LIB_GDFT, "gdft_pg_orbits")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(gdft_blas),
            ctypes.c_float,
            ctypes.POINTER(gdft_pg_orb),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pg_orbits_free"):
        fn = getattr(LIB_GDFT, "gdft_pg_orbits_free")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(gdft_pg_orb)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pg_rotc"):
        fn = getattr(LIB_GDFT, "gdft_pg_rotc")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(gdft_blas),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pg_symbol"):
        fn = getattr(LIB_GDFT, "gdft_pg_symbol")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pm7_1c"):
        fn = getattr(LIB_GDFT, "gdft_pm7_1c")
        fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pm7_fock"):
        fn = getattr(LIB_GDFT, "gdft_pm7_fock")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pm7_grad"):
        fn = getattr(LIB_GDFT, "gdft_pm7_grad")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pm7_hess"):
        fn = getattr(LIB_GDFT, "gdft_pm7_hess")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pm7_lrot"):
        fn = getattr(LIB_GDFT, "gdft_pm7_lrot")
        fn.restype = ctypes.c_float
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pm7_run"):
        fn = getattr(LIB_GDFT, "gdft_pm7_run")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_pmom_grad"):
        fn = getattr(LIB_GDFT, "gdft_pmom_grad")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_prim_norm"):
        fn = getattr(LIB_GDFT, "gdft_prim_norm")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_int, ctypes.c_double]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_proj_d"):
        fn = getattr(LIB_GDFT, "gdft_proj_d")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_proj_occ"):
        fn = getattr(LIB_GDFT, "gdft_proj_occ")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_q_deriv1"):
        fn = getattr(LIB_GDFT, "gdft_q_deriv1")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_query_work"):
        fn = getattr(LIB_GDFT, "gdft_query_work")
        fn.restype = ctypes.c_int64
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_rigid_modes"):
        fn = getattr(LIB_GDFT, "gdft_rigid_modes")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_rot_terms"):
        fn = getattr(LIB_GDFT, "gdft_rot_terms")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_double,
            ctypes.c_int64,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_row_fns"):
        fn = getattr(LIB_GDFT, "gdft_row_fns")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scan_run"):
        fn = getattr(LIB_GDFT, "gdft_scan_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(gdft_job),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(gdft_res),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scatter_rows"):
        fn = getattr(LIB_GDFT, "gdft_scatter_rows")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_ctrl_f"):
        fn = getattr(LIB_GDFT, "gdft_scf_ctrl_f")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_ctrl_v2_f"):
        fn = getattr(LIB_GDFT, "gdft_scf_ctrl_v2_f")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_dens_d"):
        fn = getattr(LIB_GDFT, "gdft_scf_dens_d")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_dens_f"):
        fn = getattr(LIB_GDFT, "gdft_scf_dens_f")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_diag_d"):
        fn = getattr(LIB_GDFT, "gdft_scf_diag_d")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_diag_f"):
        fn = getattr(LIB_GDFT, "gdft_scf_diag_f")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_diis_d"):
        fn = getattr(LIB_GDFT, "gdft_scf_diis_d")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_double)),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_double)),
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_diis_f"):
        fn = getattr(LIB_GDFT, "gdft_scf_diis_f")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_grad_d"):
        fn = getattr(LIB_GDFT, "gdft_scf_grad_d")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_grad_f"):
        fn = getattr(LIB_GDFT, "gdft_scf_grad_f")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_lsh_f"):
        fn = getattr(LIB_GDFT, "gdft_scf_lsh_f")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_max_f"):
        fn = getattr(LIB_GDFT, "gdft_scf_max_f")
        fn.restype = ctypes.c_float
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_float)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_oocc_f"):
        fn = getattr(LIB_GDFT, "gdft_scf_oocc_f")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_orth_d"):
        fn = getattr(LIB_GDFT, "gdft_scf_orth_d")
        fn.restype = ctypes.c_int64
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_orth_f"):
        fn = getattr(LIB_GDFT, "gdft_scf_orth_f")
        fn.restype = ctypes.c_int64
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_roks_f"):
        fn = getattr(LIB_GDFT, "gdft_scf_roks_f")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_sspin_f"):
        fn = getattr(LIB_GDFT, "gdft_scf_sspin_f")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scf_tr_f"):
        fn = getattr(LIB_GDFT, "gdft_scf_tr_f")
        fn.restype = ctypes.c_double
        fn.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_schwarz"):
        fn = getattr(LIB_GDFT, "gdft_schwarz")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scope_open"):
        fn = getattr(LIB_GDFT, "gdft_scope_open")
        fn.restype = ctypes.c_void_p
        fn.argtypes = [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scope_push"):
        fn = getattr(LIB_GDFT, "gdft_scope_push")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_scr_pairs"):
        fn = getattr(LIB_GDFT, "gdft_scr_pairs")
        fn.restype = ctypes.c_int64
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sgemm"):
        fn = getattr(LIB_GDFT, "gdft_sgemm")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sh_locs"):
        fn = getattr(LIB_GDFT, "gdft_sh_locs")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sh_locsi"):
        fn = getattr(LIB_GDFT, "gdft_sh_locsi")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sh_mgrad"):
        fn = getattr(LIB_GDFT, "gdft_sh_mgrad")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sh_moms"):
        fn = getattr(LIB_GDFT, "gdft_sh_moms")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sh_pairs"):
        fn = getattr(LIB_GDFT, "gdft_sh_pairs")
        fn.restype = None
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_skew_exp"):
        fn = getattr(LIB_GDFT, "gdft_skew_exp")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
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
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_srb_e_grad"):
        fn = getattr(LIB_GDFT, "gdft_srb_e_grad")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_ssyrk"):
        fn = getattr(LIB_GDFT, "gdft_ssyrk")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_stage_name"):
        fn = getattr(LIB_GDFT, "gdft_stage_name")
        fn.restype = ctypes.c_char_p
        fn.argtypes = [ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_stock_q"):
        fn = getattr(LIB_GDFT, "gdft_stock_q")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sub_diag"):
        fn = getattr(LIB_GDFT, "gdft_sub_diag")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sum_mats"):
        fn = getattr(LIB_GDFT, "gdft_sum_mats")
        fn.restype = None
        fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_double)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_surf_rows"):
        fn = getattr(LIB_GDFT, "gdft_surf_rows")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_surf_vpot"):
        fn = getattr(LIB_GDFT, "gdft_surf_vpot")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sw_grad"):
        fn = getattr(LIB_GDFT, "gdft_sw_grad")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sw_hess"):
        fn = getattr(LIB_GDFT, "gdft_sw_hess")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_swig_sw"):
        fn = getattr(LIB_GDFT, "gdft_swig_sw")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_switch_deriv"):
        fn = getattr(LIB_GDFT, "gdft_switch_deriv")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_sym_stack"):
        fn = getattr(LIB_GDFT, "gdft_sym_stack")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_symz"):
        fn = getattr(LIB_GDFT, "gdft_symz")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_tensor_inv"):
        fn = getattr(LIB_GDFT, "gdft_tensor_inv")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trans_dens"):
        fn = getattr(LIB_GDFT, "gdft_trans_dens")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trans_far"):
        fn = getattr(LIB_GDFT, "gdft_trans_far")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trans_ld_d"):
        fn = getattr(LIB_GDFT, "gdft_trans_ld_d")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trans_ld_f"):
        fn = getattr(LIB_GDFT, "gdft_trans_ld_f")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trans_mul"):
        fn = getattr(LIB_GDFT, "gdft_trans_mul")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trans_mv_d"):
        fn = getattr(LIB_GDFT, "gdft_trans_mv_d")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_trans_mv_f"):
        fn = getattr(LIB_GDFT, "gdft_trans_mv_f")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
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
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_unpack_d"):
        fn = getattr(LIB_GDFT, "gdft_unpack_d")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_unpack_f"):
        fn = getattr(LIB_GDFT, "gdft_unpack_f")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_unpack_ff"):
        fn = getattr(LIB_GDFT, "gdft_unpack_ff")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_vib_terms"):
        fn = getattr(LIB_GDFT, "gdft_vib_terms")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_vpt2_finalize"):
        fn = getattr(LIB_GDFT, "gdft_vpt2_finalize")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(gdft_job),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_vpt2_run"):
        fn = getattr(LIB_GDFT, "gdft_vpt2_run")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(gdft_job),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_bas_eval"):
        fn = getattr(LIB_GDFT, "gdft_xc_bas_eval")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_bas_proj"):
        fn = getattr(LIB_GDFT, "gdft_xc_bas_proj")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_cache"):
        fn = getattr(LIB_GDFT, "gdft_xc_cache")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_combine"):
        fn = getattr(LIB_GDFT, "gdft_xc_combine")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_dens"):
        fn = getattr(LIB_GDFT, "gdft_xc_dens")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_eval"):
        fn = getattr(LIB_GDFT, "gdft_xc_eval")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_fxc"):
        fn = getattr(LIB_GDFT, "gdft_xc_fxc")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_gfld"):
        fn = getattr(LIB_GDFT, "gdft_xc_gfld")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_grad"):
        fn = getattr(LIB_GDFT, "gdft_xc_grad")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_integrate"):
        fn = getattr(LIB_GDFT, "gdft_xc_integrate")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_kernel"):
        fn = getattr(LIB_GDFT, "gdft_xc_kernel")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_kxc_dir"):
        fn = getattr(LIB_GDFT, "gdft_xc_kxc_dir")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_kxc_dir_fd"):
        fn = getattr(LIB_GDFT, "gdft_xc_kxc_dir_fd")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_map"):
        fn = getattr(LIB_GDFT, "gdft_xc_map")
        fn.restype = None
        fn.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_mgga_kernel"):
        fn = getattr(LIB_GDFT, "gdft_xc_mgga_kernel")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_nsz"):
        fn = getattr(LIB_GDFT, "gdft_xc_nsz")
        fn.restype = ctypes.c_int64
        fn.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_nuc"):
        fn = getattr(LIB_GDFT, "gdft_xc_nuc")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_resp"):
        fn = getattr(LIB_GDFT, "gdft_xc_resp")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_resp_ao"):
        fn = getattr(LIB_GDFT, "gdft_xc_resp_ao")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_double),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_rvec"):
        fn = getattr(LIB_GDFT, "gdft_xc_rvec")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_sadd"):
        fn = getattr(LIB_GDFT, "gdft_xc_sadd")
        fn.restype = None
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_scr"):
        fn = getattr(LIB_GDFT, "gdft_xc_scr")
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_select"):
        fn = getattr(LIB_GDFT, "gdft_xc_select")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_vpot"):
        fn = getattr(LIB_GDFT, "gdft_xc_vpot")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_vv10"):
        fn = getattr(LIB_GDFT, "gdft_xc_vv10")
        fn.restype = ctypes.c_float
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int64,
            ctypes.c_int,
        ]
    if LIB_GDFT is not None and hasattr(LIB_GDFT, "gdft_xc_wt_hess"):
        fn = getattr(LIB_GDFT, "gdft_xc_wt_hess")
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_float),
        ]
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


_bind()
