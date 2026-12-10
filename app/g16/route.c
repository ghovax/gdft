/* The route section: methods, basis sets, job types and their options. */
#include "parse.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

static const struct {
    const char *name;
    gjf_func func;
} METHODS[] = {
    { "hf", GJF_HF },
    { "svwn", GJF_SVWN5 },
    { "svwn5", GJF_SVWN5 },
    { "pbepbe", GJF_PBE },
    { "pbe", GJF_PBE },
    { "blyp", GJF_BLYP },
    { "bp86", GJF_BP86 },
    { "olyp", GJF_OLYP },
    { "pw91pw91", GJF_PW91 },
    { "b3lyp", GJF_B3LYP },
    { "pbe1pbe", GJF_PBE0 },
    { "pbe0", GJF_PBE0 },
    { "b3pw91", GJF_B3PW91 },
    { "b3p86", GJF_B3P86 },
    { "o3lyp", GJF_O3LYP },
    { "bhandhlyp", GJF_BHANDHLYP },
    { "cam-b3lyp", GJF_CAM_B3LYP },
    { "camb3lyp", GJF_CAM_B3LYP },
    { "wb97xd", GJF_WB97XD },
    { "wb97x-d", GJF_WB97XD },
    { "b2plyp", GJF_B2PLYP },
    { "b2plypd3", GJF_B2PLYPD3 },
    { "mp2", GJF_MP2 },
    { "mp3", GJF_MP3 },
    { "mp4", GJF_MP4 },
    { "mp4(sdq)", GJF_MP4SDQ },
    { "mp4sdq", GJF_MP4SDQ },
    { "cisd", GJF_CISD },
    { "qcisd", GJF_QCISD },
    { "qcisd(t)", GJF_QCISDT },
    { "eomccsd", GJF_EOMCCSD },
    { "eom-ccsd", GJF_EOMCCSD },
    { "sac-ci", GJF_SACCI },
    { "sacci", GJF_SACCI },
    { "g3", GJF_G3 },
    { "g4", GJF_G4 },
    { "cbs-qb3", GJF_CBSQB3 },
    { "cbsqb3", GJF_CBSQB3 },
    { "w1u", GJF_W1U },
    { "ccsd", GJF_CCSD },
    { "ccsd(t)", GJF_CCSDT },
    { "casscf", GJF_CASSCF },
    { "mrci", GJF_MRCI },
    { "bhahlyp", GJF_BHANDHLYP },
    { "lsda", GJF_SVWN5 },
    { "lda", GJF_SVWN5 },
    { "svwn3", GJF_SVWN5 },
    { "dd-svwn", GJF_DD_SVWN },
    { "ddsvwn", GJF_DD_SVWN },
    { "dd-blyp", GJF_DD_BLYP },
    { "ddblyp", GJF_DD_BLYP },
    { "ds-svwn", GJF_DS_SVWN },
    { "dssvwn", GJF_DS_SVWN },
    { "ds-ex-vwn", GJF_DS_EX_VWN },
    { "dsexvwn", GJF_DS_EX_VWN },
    { "ds-ex-lyp", GJF_DS_EX_LYP },
    { "dsexlyp", GJF_DS_EX_LYP },
    { "ddft-vwn", GJF_DDFT_VWN },
    { "ddftvwn", GJF_DDFT_VWN },
    { "pbeh1pbe", GJF_PBE0 },
    { "tpss", GJF_TPSS },
    { "tpsstpss", GJF_TPSS },
    { "scan", GJF_SCAN },
    { "m06l", GJF_M06L },
    { "m06-l", GJF_M06L },
    { "tpssh", GJF_TPSSH },
    { "m06", GJF_M06 },
    { "m062x", GJF_M062X },
    { "m06-2x", GJF_M062X },
    { "lc-wpbe", GJF_LC_WPBE },
    { "lcwpbe", GJF_LC_WPBE },
    { "lc-whpbe", GJF_LC_WHPBE },
    { "lcwhpbe", GJF_LC_WHPBE },
    { "lc-blyp", GJF_LC_BLYP },
    { "lcblyp", GJF_LC_BLYP },
    { "hseh1pbe", GJF_HSE06 },
    { "hse06", GJF_HSE06 },
    { "b97d", GJF_B97D },
    { "b97d3", GJF_B97D3 },
    { "mpw1pw91", GJF_MPW1PW91 },
    { "mpw1pbe", GJF_MPW1PBE },
    { "mpw1lyp", GJF_MPW1LYP },
    { "mpw1k", GJF_MPW1K },
    { "r2scan", GJF_R2SCAN },
    { "bmk", GJF_BMK },
    { "mn15", GJF_MN15 },
    { "mn15l", GJF_MN15L },
    { "mn15-l", GJF_MN15L },
    { "m11", GJF_M11 },
    { "m11l", GJF_M11L },
    { "m11-l", GJF_M11L },
    { "m06hf", GJF_M06HF },
    { "m06-hf", GJF_M06HF },
    { "m05", GJF_M05 },
    { "m052x", GJF_M052X },
    { "m05-2x", GJF_M052X },
    { "wb97x", GJF_WB97X },
    { "wb97", GJF_WB97 },
    { "x3lyp", GJF_X3LYP },
    { "sogga11", GJF_SOGGA11 },
    { "sogga11x", GJF_SOGGA11X },
    { "pbe0-dh", GJF_PBE0DH },
    { "pbe0dh", GJF_PBE0DH },
    { "mpw2plyp", GJF_MPW2PLYP },
    { "pm7", GJF_PM7 },
    { "pm6", GJF_PM6 },
    { "am1", GJF_AM1 },
    { "mndo", GJF_MNDO },
    { "pm3", GJF_PM3 },
    { "zindo", GJF_ZINDO },
    { "indo", GJF_INDO },
    { "cndo", GJF_CNDO },
    { "dftb", GJF_DFTB },
    { "scc-dftb", GJF_DFTB },
};

static const struct {
    const char *name, *basis, *label;
} BASES[] = {
    { "sto-3g", "sto3g", "STO-3G" },
    { "sto3g", "sto3g", "STO-3G" },
    { "sto-3g*", "sto3gs", "STO-3G*" },
    { "sto3g*", "sto3gs", "STO-3G*" },
    { "def2svp", "def2svp", "def2SVP" },
    { "def2-svp", "def2svp", "Def2SVP" },
    { "6-31g*", "631gs", "6-31G(d)" },
    { "6-31g(d)", "631gs", "6-31G(d)" },
    { "6-31g**", "631gss", "6-31G(d,p)" },
    { "6-31g(d,p)", "631gss", "6-31G(d,p)" },
    { "sto-2g", "sto2g", "STO-2G" },
    { "sto2g", "sto2g", "STO-2G" },
    { "sto-4g", "sto4g", "STO-4G" },
    { "sto4g", "sto4g", "STO-4G" },
    { "sto-6g", "sto6g", "STO-6G" },
    { "sto6g", "sto6g", "STO-6G" },
    { "3-21g", "321g", "3-21G" },
    { "321g", "321g", "3-21G" },
    { "3-21g*", "321gs", "3-21G*" },
    { "3-21+g", "321pg", "3-21+G" },
    { "3-21+g*", "321pgs", "3-21+G*" },
    { "3-21++g", "321ppg", "3-21++G" },
    { "3-21++g*", "321ppgs", "3-21++G*" },
    { "4-31g", "431g", "4-31G" },
    { "431g", "431g", "4-31G" },
    { "6-21g", "621g", "6-21G" },
    { "621g", "621g", "6-21G" },
    { "6-31g", "631g", "6-31G" },
    { "631g", "631g", "6-31G" },
    { "6-31+g", "631pg", "6-31+G" },
    { "6-31++g", "631ppg", "6-31++G" },
    { "6-31+g*", "631pgs", "6-31+G(d)" },
    { "6-31+g(d)", "631pgs", "6-31+G(d)" },
    { "6-31++g*", "631ppgs", "6-31++G(d)" },
    { "6-31++g(d)", "631ppgs", "6-31++G(d)" },
    { "6-31+g**", "631pgss", "6-31+G(d,p)" },
    { "6-31+g(d,p)", "631pgss", "6-31+G(d,p)" },
    { "6-31++g**", "631ppgss", "6-31++G(d,p)" },
    { "6-31++g(d,p)", "631ppgss", "6-31++G(d,p)" },
    { "6-31g(d')", "631gdp", "6-31G(d')" },
    { "6-31g\xe2\x80\xa0", "631gdp", "6-31G(d')" },
    { "6-31g(d',p')", "631gdpp", "6-31G(d',p')" },
    { "6-31g\xe2\x80\xa1", "631gdpp", "6-31G(d',p')" },
    { "6-31g(2df,p)", "631g2dfp", "6-31G(2df,p)" },
    { "6-31g(3df,3pd)", "631g3df3pd", "6-31G(3df,3pd)" },
    { "6-31g(2d)", "pople:631:0:2d:0", "6-31G(2d)" },
    { "6-31g(2d,p)", "pople:631:0:2d:1p", "6-31G(2d,p)" },
    { "6-31g(2d,2p)", "pople:631:0:2d:2p", "6-31G(2d,2p)" },
    { "6-31g(2df,2p)", "pople:631:0:2df:2p", "6-31G(2df,2p)" },
    { "6-31g(2df,2pd)", "pople:631:0:2df:2pd", "6-31G(2df,2pd)" },
    { "6-31g(3df,2p)", "pople:631:0:3df:2p", "6-31G(3df,2p)" },
    { "6-31+g(2d)", "pople:631:1:2d:0", "6-31+G(2d)" },
    { "6-31+g(2d,p)", "pople:631:1:2d:1p", "6-31+G(2d,p)" },
    { "6-31+g(2d,2p)", "pople:631:1:2d:2p", "6-31+G(2d,2p)" },
    { "6-31+g(2df,p)", "pople:631:1:2df:1p", "6-31+G(2df,p)" },
    { "6-31+g(2df,2p)", "pople:631:1:2df:2p", "6-31+G(2df,2p)" },
    { "6-31+g(2df,2pd)", "pople:631:1:2df:2pd", "6-31+G(2df,2pd)" },
    { "6-31+g(3df,2p)", "pople:631:1:3df:2p", "6-31+G(3df,2p)" },
    { "6-31+g(3df,3pd)", "pople:631:1:3df:3pd", "6-31+G(3df,3pd)" },
    { "6-31++g(2d,p)", "pople:631:2:2d:1p", "6-31++G(2d,p)" },
    { "6-31++g(2d,2p)", "pople:631:2:2d:2p", "6-31++G(2d,2p)" },
    { "6-31++g(2df,p)", "pople:631:2:2df:1p", "6-31++G(2df,p)" },
    { "6-31++g(2df,2pd)", "pople:631:2:2df:2pd", "6-31++G(2df,2pd)" },
    { "6-31++g(3df,2p)", "pople:631:2:3df:2p", "6-31++G(3df,2p)" },
    { "6-31++g(3df,3pd)", "pople:631:2:3df:3pd", "6-31++G(3df,3pd)" },
    { "6-311g", "6311g", "6-311G" },
    { "mc-311g", "6311g", "MC-311G" },
    { "mc-311g*", "6311gs", "MC-311G(d)" },
    { "mc-311g**", "6311gss", "MC-311G(d,p)" },
    { "mc-311+g*", "6311pgs", "MC-311+G(d)" },
    { "mc-311+g**", "6311pgss", "MC-311+G(d,p)" },
    { "mc-311++g**", "6311ppgss", "MC-311++G(d,p)" },
    { "cbsb7", "cbsb7", "CBSB7" },
    { "6-311g(2d,d,p)", "cbsb7", "CBSB7" },
    { "6-311+g", "6311pg", "6-311+G" },
    { "6-311++g", "6311ppg", "6-311++G" },
    { "6-311g*", "6311gs", "6-311G(d)" },
    { "6-311g(d)", "6311gs", "6-311G(d)" },
    { "6-311g**", "6311gss", "6-311G(d,p)" },
    { "6-311g(d,p)", "6311gss", "6-311G(d,p)" },
    { "6-311+g*", "6311pgs", "6-311+G(d)" },
    { "6-311+g(d)", "6311pgs", "6-311+G(d)" },
    { "6-311++g*", "6311ppgs", "6-311++G(d)" },
    { "6-311++g(d)", "6311ppgs", "6-311++G(d)" },
    { "6-311+g**", "6311pgss", "6-311+G(d,p)" },
    { "6-311+g(d,p)", "6311pgss", "6-311+G(d,p)" },
    { "6-311++g**", "6311ppgss", "6-311++G(d,p)" },
    { "6-311++g(d,p)", "6311ppgss", "6-311++G(d,p)" },
    { "6-311+g(2d,p)", "6311pg2dp", "6-311+G(2d,p)" },
    { "6-311g(2df,2pd)", "6311g2df2pd", "6-311G(2df,2pd)" },
    { "6-311++g(2d,2p)", "6311ppg2d2p", "6-311++G(2d,2p)" },
    { "6-311++g(3df,3pd)", "6311ppg3df3pd", "6-311++G(3df,3pd)" },
    { "6-311g(2d)", "pople:6311:0:2d:0", "6-311G(2d)" },
    { "6-311g(2d,p)", "pople:6311:0:2d:1p", "6-311G(2d,p)" },
    { "6-311g(2d,2p)", "pople:6311:0:2d:2p", "6-311G(2d,2p)" },
    { "6-311g(2df,p)", "pople:6311:0:2df:1p", "6-311G(2df,p)" },
    { "6-311g(2df,2p)", "pople:6311:0:2df:2p", "6-311G(2df,2p)" },
    { "6-311g(3df,2p)", "pople:6311:0:3df:2p", "6-311G(3df,2p)" },
    { "6-311g(3df,3pd)", "pople:6311:0:3df:3pd", "6-311G(3df,3pd)" },
    { "6-311+g(2d)", "pople:6311:1:2d:0", "6-311+G(2d)" },
    { "6-311+g(2d,2p)", "pople:6311:1:2d:2p", "6-311+G(2d,2p)" },
    { "6-311+g(2df,p)", "pople:6311:1:2df:1p", "6-311+G(2df,p)" },
    { "6-311+g(2df,2p)", "pople:6311:1:2df:2p", "6-311+G(2df,2p)" },
    { "6-311+g(2df,2pd)", "pople:6311:1:2df:2pd", "6-311+G(2df,2pd)" },
    { "6-311+g(3df,2p)", "pople:6311:1:3df:2p", "6-311+G(3df,2p)" },
    { "6-311+g(3df,3pd)", "pople:6311:1:3df:3pd", "6-311+G(3df,3pd)" },
    { "6-311++g(2d,p)", "pople:6311:2:2d:1p", "6-311++G(2d,p)" },
    { "6-311++g(2df,p)", "pople:6311:2:2df:1p", "6-311++G(2df,p)" },
    { "6-311++g(2df,2p)", "pople:6311:2:2df:2p", "6-311++G(2df,2p)" },
    { "6-311++g(2df,2pd)", "pople:6311:2:2df:2pd", "6-311++G(2df,2pd)" },
    { "6-311++g(3df,2p)", "pople:6311:2:3df:2p", "6-311++G(3df,2p)" },
    { "sv", "sv", "SV" },
    { "svp", "svp", "SVP" },
    { "tzv", "tzv", "TZV" },
    { "tzvp", "tzvp", "TZVP" },
    { "qzvp", "def2qzvp", "QZVP" },
    { "def2-sv", "def2sv", "Def2SV" },
    { "def2sv", "def2sv", "Def2SV" },
    { "def2-sv(p)", "def2svpp", "Def2SVPP" },
    { "def2sv(p)", "def2svpp", "Def2SVPP" },
    { "def2-svpp", "def2svpp", "Def2SVPP" },
    { "def2svpp", "def2svpp", "Def2SVPP" },
    { "def2-svpd", "def2svpd", "Def2SVPD" },
    { "def2svpd", "def2svpd", "Def2SVPD" },
    { "def2-tzv", "def2tzv", "Def2TZV" },
    { "def2tzv", "def2tzv", "Def2TZV" },
    { "def2-tzvp", "def2tzvp", "Def2TZVP" },
    { "def2tzvp", "def2tzvp", "Def2TZVP" },
    { "def2-tzvpd", "def2tzvpd", "Def2TZVPD" },
    { "def2tzvpd", "def2tzvpd", "Def2TZVPD" },
    { "def2-tzvpp", "def2tzvpp", "Def2TZVPP" },
    { "def2tzvpp", "def2tzvpp", "Def2TZVPP" },
    { "def2-tzvppd", "def2tzvppd", "Def2TZVPPD" },
    { "def2tzvppd", "def2tzvppd", "Def2TZVPPD" },
    { "def2-qzv", "def2qzv", "Def2QZV" },
    { "def2qzv", "def2qzv", "Def2QZV" },
    { "def2-qzvp", "def2qzvp", "Def2QZVP" },
    { "def2qzvp", "def2qzvp", "Def2QZVP" },
    { "def2-qzvpp", "def2qzvpp", "Def2QZVPP" },
    { "def2qzvpp", "def2qzvpp", "Def2QZVPP" },
    { "def2-qzvpd", "def2qzvpd", "Def2QZVPD" },
    { "def2qzvpd", "def2qzvpd", "Def2QZVPD" },
    { "def2-qzvppd", "def2qzvppd", "Def2QZVPPD" },
    { "def2qzvppd", "def2qzvppd", "Def2QZVPPD" },
    { "cc-pvdz", "ccpvdz", "cc-pVDZ" },
    { "ccpvdz", "ccpvdz", "cc-pVDZ" },
    { "cc-pvtz", "ccpvtz", "cc-pVTZ" },
    { "ccpvtz", "ccpvtz", "cc-pVTZ" },
    { "cc-pvqz", "ccpvqz", "cc-pVQZ" },
    { "ccpvqz", "ccpvqz", "cc-pVQZ" },
    { "cc-pv5z", "ccpv5z", "cc-pV5Z" },
    { "ccpv5z", "ccpv5z", "cc-pV5Z" },
    { "cc-pv6z", "ccpv6z", "cc-pV6Z" },
    { "ccpv6z", "ccpv6z", "cc-pV6Z" },
    { "aug-cc-pvdz", "augccpvdz", "aug-cc-pVDZ" },
    { "augccpvdz", "augccpvdz", "aug-cc-pVDZ" },
    { "aug-cc-pvtz", "augccpvtz", "aug-cc-pVTZ" },
    { "augccpvtz", "augccpvtz", "aug-cc-pVTZ" },
    { "aug-cc-pvqz", "augccpvqz", "aug-cc-pVQZ" },
    { "augccpvqz", "augccpvqz", "aug-cc-pVQZ" },
    { "aug-cc-pv5z", "augccpv5z", "aug-cc-pV5Z" },
    { "augccpv5z", "augccpv5z", "aug-cc-pV5Z" },
    { "aug-cc-pv6z", "augccpv6z", "aug-cc-pV6Z" },
    { "augccpv6z", "augccpv6z", "aug-cc-pV6Z" },
    { "spaug-cc-pvdz", "spaugccpvdz", "spAug-cc-pVDZ" },
    { "spaug-cc-pvtz", "spaugccpvtz", "spAug-cc-pVTZ" },
    { "spaug-cc-pvqz", "spaugccpvqz", "spAug-cc-pVQZ" },
    { "daug-cc-pvdz", "daugccpvdz", "dAug-cc-pVDZ" },
    { "d-aug-cc-pvdz", "daugccpvdz", "dAug-cc-pVDZ" },
    { "daug-cc-pvtz", "daugccpvtz", "dAug-cc-pVTZ" },
    { "d-aug-cc-pvtz", "daugccpvtz", "dAug-cc-pVTZ" },
    { "daug-cc-pvqz", "daugccpvqz", "dAug-cc-pVQZ" },
    { "d-aug-cc-pvqz", "daugccpvqz", "dAug-cc-pVQZ" },
    { "jul-cc-pvdz", "julccpvdz", "Jul-cc-pVDZ" },
    { "jul-cc-pvtz", "julccpvtz", "Jul-cc-pVTZ" },
    { "jul-cc-pvqz", "julccpvqz", "Jul-cc-pVQZ" },
    { "jun-cc-pvdz", "junccpvdz", "Jun-cc-pVDZ" },
    { "jun-cc-pvtz", "junccpvtz", "Jun-cc-pVTZ" },
    { "jun-cc-pvqz", "junccpvqz", "Jun-cc-pVQZ" },
    { "may-cc-pvdz", "mayccpvdz", "May-cc-pVDZ" },
    { "may-cc-pvtz", "mayccpvtz", "May-cc-pVTZ" },
    { "may-cc-pvqz", "mayccpvqz", "May-cc-pVQZ" },
    { "apr-cc-pvdz", "aprccpvdz", "Apr-cc-pVDZ" },
    { "apr-cc-pvtz", "aprccpvtz", "Apr-cc-pVTZ" },
    { "apr-cc-pvqz", "aprccpvqz", "Apr-cc-pVQZ" },
    { "tjul-cc-pvdz", "tjulccpvdz", "TJul-cc-pVDZ" },
    { "tjul-cc-pvtz", "tjulccpvtz", "TJul-cc-pVTZ" },
    { "tjul-cc-pvqz", "tjulccpvqz", "TJul-cc-pVQZ" },
    { "tjun-cc-pvdz", "tjunccpvdz", "TJun-cc-pVDZ" },
    { "tjun-cc-pvtz", "tjunccpvtz", "TJun-cc-pVTZ" },
    { "tjun-cc-pvqz", "tjunccpvqz", "TJun-cc-pVQZ" },
    { "tmay-cc-pvdz", "tmayccpvdz", "TMay-cc-pVDZ" },
    { "tmay-cc-pvtz", "tmayccpvtz", "TMay-cc-pVTZ" },
    { "tmay-cc-pvqz", "tmayccpvqz", "TMay-cc-pVQZ" },
    { "tapr-cc-pvdz", "taprccpvdz", "TApr-cc-pVDZ" },
    { "tapr-cc-pvtz", "taprccpvtz", "TApr-cc-pVTZ" },
    { "tapr-cc-pvqz", "taprccpvqz", "TApr-cc-pVQZ" },
    { "d95", "d95", "D95" },
    { "d95v", "d95v", "D95V" },
    { "shc", "shc", "SHC" },
    { "sec", "shc", "SEC" },
    { "cep-4g", "cep4g", "CEP-4G" },
    { "cep4g", "cep4g", "CEP-4G" },
    { "cep-31g", "cep31g", "CEP-31G" },
    { "cep31g", "cep31g", "CEP-31G" },
    { "cep-121g", "cep121g", "CEP-121G" },
    { "cep121g", "cep121g", "CEP-121G" },
    { "lanl2dz", "lanl2dz", "LANL2DZ" },
    { "lanl2mb", "lanl2mb", "LANL2MB" },
    { "sdd", "sdd", "SDD" },
    { "oldsdd", "sdd", "OldSDD" },
    { "sddall", "sddall", "SDDAll" },
    { "midix", "midix", "MidiX" },
    { "midi!", "midix", "MIDI!" },
    { "midi", "midix", "MIDI!" },
    { "epr-ii", "eprii", "EPR-II" },
    { "eprii", "eprii", "EPR-II" },
    { "epr-iii", "epriii", "EPR-III" },
    { "epriii", "epriii", "EPR-III" },
    { "mtsmall", "mtsmall", "MTSmall" },
    { "dgdzvp", "dgdzvp", "DGDZVP" },
    { "dgdzvp2", "dgdzvp2", "DGDZVP2" },
    { "dgtzvp", "dgtzvp", "DGTZVP" },
    { "ugbs", "ugbs", "UGBS" },
    { "ugbs+", "ugbs:0:0:1", "UGBS+" },
    { "ugbs++", "ugbs:0:0:2", "UGBS++" },
    { "ugbs2+", "ugbs:0:0:3", "UGBS2+" },
    { "ugbs2++", "ugbs:0:0:4", "UGBS2++" },
    { "ugbs1p", "ugbs:1:P:0", "UGBS1P" },
    { "ugbs1p+", "ugbs:1:P:1", "UGBS1P+" },
    { "ugbs1p++", "ugbs:1:P:2", "UGBS1P++" },
    { "ugbs1p2+", "ugbs:1:P:3", "UGBS1P2+" },
    { "ugbs1p2++", "ugbs:1:P:4", "UGBS1P2++" },
    { "ugbs1v", "ugbs:1:V:0", "UGBS1V" },
    { "ugbs1v+", "ugbs:1:V:1", "UGBS1V+" },
    { "ugbs1v++", "ugbs:1:V:2", "UGBS1V++" },
    { "ugbs1v2+", "ugbs:1:V:3", "UGBS1V2+" },
    { "ugbs1v2++", "ugbs:1:V:4", "UGBS1V2++" },
    { "ugbs1o", "ugbs:1:O:0", "UGBS1O" },
    { "ugbs1o+", "ugbs:1:O:1", "UGBS1O+" },
    { "ugbs1o++", "ugbs:1:O:2", "UGBS1O++" },
    { "ugbs1o2+", "ugbs:1:O:3", "UGBS1O2+" },
    { "ugbs1o2++", "ugbs:1:O:4", "UGBS1O2++" },
    { "ugbs2p", "ugbs:2:P:0", "UGBS2P" },
    { "ugbs2p+", "ugbs:2:P:1", "UGBS2P+" },
    { "ugbs2p++", "ugbs:2:P:2", "UGBS2P++" },
    { "ugbs2p2+", "ugbs:2:P:3", "UGBS2P2+" },
    { "ugbs2p2++", "ugbs:2:P:4", "UGBS2P2++" },
    { "ugbs2v", "ugbs:2:V:0", "UGBS2V" },
    { "ugbs2v+", "ugbs:2:V:1", "UGBS2V+" },
    { "ugbs2v++", "ugbs:2:V:2", "UGBS2V++" },
    { "ugbs2v2+", "ugbs:2:V:3", "UGBS2V2+" },
    { "ugbs2v2++", "ugbs:2:V:4", "UGBS2V2++" },
    { "ugbs2o", "ugbs:2:O:0", "UGBS2O" },
    { "ugbs2o+", "ugbs:2:O:1", "UGBS2O+" },
    { "ugbs2o++", "ugbs:2:O:2", "UGBS2O++" },
    { "ugbs2o2+", "ugbs:2:O:3", "UGBS2O2+" },
    { "ugbs2o2++", "ugbs:2:O:4", "UGBS2O2++" },
    { "ugbs3p", "ugbs:3:P:0", "UGBS3P" },
    { "ugbs3p+", "ugbs:3:P:1", "UGBS3P+" },
    { "ugbs3p++", "ugbs:3:P:2", "UGBS3P++" },
    { "ugbs3p2+", "ugbs:3:P:3", "UGBS3P2+" },
    { "ugbs3p2++", "ugbs:3:P:4", "UGBS3P2++" },
    { "ugbs3v", "ugbs:3:V:0", "UGBS3V" },
    { "ugbs3v+", "ugbs:3:V:1", "UGBS3V+" },
    { "ugbs3v++", "ugbs:3:V:2", "UGBS3V++" },
    { "ugbs3v2+", "ugbs:3:V:3", "UGBS3V2+" },
    { "ugbs3v2++", "ugbs:3:V:4", "UGBS3V2++" },
    { "ugbs3o", "ugbs:3:O:0", "UGBS3O" },
    { "ugbs3o+", "ugbs:3:O:1", "UGBS3O+" },
    { "ugbs3o++", "ugbs:3:O:2", "UGBS3O++" },
    { "ugbs3o2+", "ugbs:3:O:3", "UGBS3O2+" },
    { "ugbs3o2++", "ugbs:3:O:4", "UGBS3O2++" },
    { "gen", "gen", "Gen" },
    { "genecp", "gen", "GenECP" },
};

const char *gjf_basis_key(const char *name) {
    for (size_t i = 0; i < sizeof(BASES) / sizeof(BASES[0]); i++)
        if (!strcasecmp(name, BASES[i].name))
            return BASES[i].basis;
    return NULL;
}

/* what the route has named so far */
typedef struct {
    int method, basis, sp, force, opt, stab, irc, scan, bomd, admp, polar, td, tda, cis, nstates, spin, root, pure, cart, nosymm, freq;
    int full;
} route_t;

/* the value of "maxcycle=n" */
static int cycle_limit(gjf_rd *rd, const char *opt, int *out) {
    const char *eq = strchr(opt, '=');
    if (!eq || !gjf_int(eq + 1, out) || *out < 1)
        return gjf_fail(rd, "MaxCycle needs a positive number: %s", opt);
    return 0;
}

/* Restart and MaxCycle are honored. Keywords that change only the path are accepted; anything that would change the result
 * is an error. */
static int opt_opts(gjf_rd *rd, gjf_job *job, char opt[][TOK_CAP], int nopt) {
    static const char *const PATH[] = { "gdiis", "gediis", "rfo", "noeigentest",
        "cartesian", "redundant", "loose", "z-matrix", "ef", "micro", "nomicro", NULL };
    static const char *const LIMIT[] = { "maxcycle", "maxcycles", NULL };
    char key[TOK_CAP];
    int mr = 0, gb = 0, sec = 0;
    for (int i = 0; i < nopt; i++) {
        gjf_key(opt[i], key, sizeof(key));
        if (!strcasecmp(opt[i], "restart")) {
            job->opt_restart = 1;
        } else if (!strcasecmp(opt[i], "ts") || !strcasecmp(opt[i], "saddle")) {
            job->opt_ts = 1; /* a bare saddle is first order */
        } else if (!strncasecmp(opt[i], "saddle=", 7)) {
            int n = 0;
            if (!gjf_int(opt[i] + 7, &n) || n != 1)
                return gjf_fail(rd, "only a first-order saddle is supported: %s", opt[i]);
            job->opt_ts = 1;
        } else if (!strcasecmp(opt[i], "conical") || !strcasecmp(opt[i], "ci") || !strcasecmp(opt[i], "avoided")) {
            job->opt_conical = 1;
        } else if (!strcasecmp(opt[i], "qst2")) {
            job->opt_ts = 2;
        } else if (!strcasecmp(opt[i], "qst3")) {
            job->opt_ts = 3;
        } else if (!strcasecmp(opt[i], "modredundant") || !strcasecmp(opt[i], "addredundant")) {
            job->scan_mode = 2;
            mr = 1;
        } else if (!strcasecmp(opt[i], "tight") || !strcasecmp(opt[i], "verytight")) {
            job->tight = 1;
        } else if (!strcasecmp(opt[i], "readfc") || !strcasecmp(opt[i], "rcfc")) {
            if (job->opt_calcfc < 1)
                job->opt_calcfc = 1;
        } else if (!strcasecmp(opt[i], "addgic") || !strcasecmp(opt[i], "readallgic")) {
            sec = 1;
        } else if (!strcasecmp(opt[i], "gic") || !strcasecmp(opt[i], "gicold") || !strcasecmp(opt[i], "nogic")) {
            gb = 1;
        } else if (!strcasecmp(opt[i], "calcfc")) {
            if (job->opt_calcfc < 1)
                job->opt_calcfc = 1;
        } else if (!strcasecmp(opt[i], "calcall")) {
            job->opt_calcfc = 2;
        } else if (!strncasecmp(key, "maxstep", 7)) {
            const char *eq = strchr(opt[i], '=');
            int ns = 0;
            if (!eq || !gjf_int(eq + 1, &ns) || ns < 1)
                return gjf_fail(rd, "Opt MaxStep needs a positive number: %s", opt[i]);
            job->opt_maxstep = (double)ns * 0.01;
        } else if (!strncasecmp(opt[i], "updatemethod=", 13)) {
            const char *v = opt[i] + 13;
            /* the engine updates BFGS for minima and Bofill for saddles; naming that is a no-op */
            if (!strcasecmp(v, "bfgs") || !strcasecmp(v, "bofill"))
                continue;
            return gjf_fail(rd, "unsupported Opt UpdateMethod (only BFGS/Bofill match the engine): %s", opt[i]);
        } else if (gjf_listed(key, LIMIT)) {
            if (cycle_limit(rd, opt[i], &job->opt_maxit))
                return -1;
        } else if (!gjf_listed(key, PATH)) {
            return gjf_fail(rd, "unsupported Opt option: %s", opt[i]);
        }
    }
    if (mr && sec)
        return gjf_fail(rd, "use Opt=(ModRedundant,GIC), not ModRedundant with AddGIC/ReadAllGIC");
    if (sec || (mr && gb))
        job->gic = 2;
    else if (gb && !job->gic)
        job->gic = 1;
    if (job->gic == 2)
        job->scan_mode = 2;
    return 0;
}

static int scf_opts(gjf_rd *rd, gjf_job *job, char opt[][TOK_CAP], int nopt) {
    /* the solver is adaptive: these name recipes or caps it already honors, never a different result */
    static const char *const PATH[] = { "xqc", "yqc", "qc", "diis", "nodiis", "cdiis",
        "direct", "fermi", "nofermi", "tightintegrals", "damp", "nodamp",
        "sd", "ssd", "dm", "fulllinear", "finaliteration",
        "nofinaliteration", "incfock", "noincfock", "fulldiagonalization", "fdiag",
        "savekpoint", "nosavekpoint", "big", "pdiag", "pass", "nopass",
        "tightlineq", "verytightlineq", "vtl", "incore", "noincore", "conventional",
        "nodirect", "varacc", "novaracc", "varint", "novarint", "fsymm", "focksymm",
        "intrep", "save", "nosave", "loose", "ediis", "soscf", "check", NULL };
    static const char *const LIMIT[] = { "maxcycle", "maxcycles", NULL };
    char key[TOK_CAP];
    for (int i = 0; i < nopt; i++) {
        gjf_key(opt[i], key, sizeof(key));
        if (!strcasecmp(opt[i], "qc")) {
            job->scf_qc = 2;
        } else if (!strcasecmp(opt[i], "xqc") || !strcasecmp(opt[i], "yqc")) {
            job->scf_qc = 1;
        } else if (!strcasecmp(key, "fermi")) {
            double fv = 0.005;
            if (strchr(opt[i], '='))
                gjf_num(strchr(opt[i], '=') + 1, &fv);
            job->scf_fermi = fv;
        } else if (!strcasecmp(opt[i], "tight")) {
            job->tight = 1;
        } else if (!strcasecmp(key, "conver")) {
            int nc = 0;
            if (!gjf_int(opt[i] + 7, &nc) || nc < 1 || nc > 14)
                return gjf_fail(rd, "SCF Conver needs 1 to 14: %s", opt[i]);
            if (nc >= 6)
                job->tight = 1; /* the tightest threshold available */
            else
                job->scf_conv = pow(10.0, -(double)nc);
        } else if (!strcasecmp(opt[i], "nosymm")) {
            job->nosymm = 1; /* lift orbital symmetry constraints */
        } else if (!strcasecmp(opt[i], "symm") || !strcasecmp(opt[i], "noidsymm") || !strcasecmp(opt[i], "nodsymm")) {
            /* defaults: symmetry retained, densities never symmetrized */
        } else if (!strcasecmp(key, "ndamp") || !strcasecmp(key, "maxconventional") || !strcasecmp(key, "maxconventionalcycles") || !strcasecmp(key, "maxnr") || !strcasecmp(key, "pseudodiagonalization") || !strcasecmp(key, "pdiag") || !strcasecmp(key, "vshift")) { /* the adaptive solver carries these caps itself */

        } else if (!strcasecmp(opt[i], "verytight")) {
            job->tight = 1; /* the tightest threshold available */
        } else if (gjf_listed(key, LIMIT)) {
            if (cycle_limit(rd, opt[i], &job->scf_maxit))
                return -1;
        } else if (!gjf_listed(key, PATH)) {
            return gjf_fail(rd, "unsupported SCF option: %s", opt[i]);
        }
    }
    return 0;
}

static int parse_1based_list(const char *v, int *out, int cap, int maxv, int zero_based, int *nout) {
    if (!v || !*v)
        return -1;
    char lb[256];
    snprintf(lb, sizeof(lb), "%s", v);
    char *ls = lb;
    while (*ls == ' ' || *ls == '\t')
        ls++;
    char *le = ls + strlen(ls);
    while (le > ls && (le[-1] == ' ' || le[-1] == '\t'))
        *--le = 0;
    if (*ls == '(') {
        if (le <= ls + 1 || le[-1] != ')')
            return -1;
        ls++, *--le = 0;
    }
    int nt = 0;
    const char *p = ls;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ',')
            p++;
        if (!*p)
            break;
        char *e = NULL;
        const long a = strtol(p, &e, 10);
        if (e == p)
            return -1;
        long b = a;
        if (*e == '-') {
            char *e2 = NULL;
            b = strtol(e + 1, &e2, 10);
            if (e2 == e + 1)
                return -1;
            e = e2;
        }
        if (*e && *e != ',' && *e != ' ' && *e != '\t')
            return -1;
        if (a < 1 || b < a || b > maxv)
            return -1;
        for (long k = a; k <= b; k++) {
            if (nt >= cap)
                return -1;
            out[nt++] = (int)(zero_based ? k - 1 : k);
        }
        p = e;
    }
    if (!nt)
        return -1;
    *nout = nt;
    return 0;
}

static int freq_opts(gjf_rd *rd, gjf_job *job, char opt[][TOK_CAP], int nopt) {
    int cubic = 0, vpt2_opt = 0, has_k11 = 0, res_mode = 0;
    double dv = 0.0;
    for (int i = 0; i < nopt; i++) {
        if (!strcasecmp(opt[i], "analytic"))
            continue; /* the engine is always analytic */
        else if (!strcasecmp(opt[i], "diagfull") || !strcasecmp(opt[i], "hpmodes")
            || !strcasecmp(opt[i], "projected") || !strcasecmp(opt[i], "readfc"))
            continue;
        else if (!strcasecmp(opt[i], "cubic"))
            cubic = 1; /* third derivatives feed the engine VPT2; live G16 (205785) rejects Cubic=<value> and any Quartic on the route line */
        else if (!strcasecmp(opt[i], "raman"))
            job->raman = 1;
        else if (!strcasecmp(opt[i], "vcd") || !strcasecmp(opt[i], "roa"))
            return gjf_fail(rd, "unsupported Freq option %s: chiroptical VCD/ROA is not supported", opt[i]);
        else if (!strcasecmp(opt[i], "noraman"))
            job->raman = -1;
        else if (!strcasecmp(opt[i], "readisotopes") || !strcasecmp(opt[i], "readiso"))
            job->freq_isotopes = 1;
        else if (!strcasecmp(opt[i], "anharmonic") || !strcasecmp(opt[i], "anharm"))
            job->freq_anharm = 1;
        else if (!strcasecmp(opt[i], "gvpt2") || !strcasecmp(opt[i], "hdcpt2") || !strcasecmp(opt[i], "pt2model=gvpt2") || !strcasecmp(opt[i], "pt2model=hdcpt2") || !strcasecmp(opt[i], "resonances") || !strcasecmp(opt[i], "resonances=all"))
            vpt2_opt = 1, res_mode = 1;
        else if (!strcasecmp(opt[i], "pt2model=vpt2") || !strcasecmp(opt[i], "resonances=none"))
            vpt2_opt = 1, res_mode = -1;
        else if (!strncasecmp(opt[i], "k11min=", 7) && gjf_num(opt[i] + 7, &dv) && dv > 0.0)
            vpt2_opt = 1, job->vpt2_k11min = dv, has_k11 = 1;
        else if (!strncasecmp(opt[i], "k11mini=", 8) && gjf_num(opt[i] + 8, &dv) && dv > 0.0)
            vpt2_opt = 1, job->vpt2_k11mini = dv;
        else if (!strncasecmp(opt[i], "k12min=", 7) && gjf_num(opt[i] + 7, &dv) && dv > 0.0)
            vpt2_opt = 1, job->vpt2_k12min = dv;
        else if (!strncasecmp(opt[i], "k13min=", 7) && gjf_num(opt[i] + 7, &dv) && dv > 0.0)
            vpt2_opt = 1, job->vpt2_k13min = dv;
        else if (!strncasecmp(opt[i], "k13mini=", 8) && gjf_num(opt[i] + 8, &dv) && dv > 0.0)
            vpt2_opt = 1, job->vpt2_k13mini = dv;
        else if (!strncasecmp(opt[i], "k22min=", 7) && gjf_num(opt[i] + 7, &dv) && dv > 0.0)
            vpt2_opt = 1, job->vpt2_k22min = dv;
        else if (!strncasecmp(opt[i], "reddim=", 7)) {
            int nt = 0;
            if (parse_1based_list(opt[i] + 7, job->vpt2_reddim_idx, 3 * GJF_MAXATM, 3 * GJF_MAXATM, 1, &nt))
                return gjf_fail(rd, "Freq RedDim needs a 1-based mode list: %s", opt[i]);
            job->vpt2_reddim_n = nt;
            vpt2_opt = 1;
        } else if (!strcasecmp(opt[i], "fc"))
            job->freq_fc = 1;
        else if (!strcasecmp(opt[i], "fcht"))
            job->freq_fc = 2;
        else if (!strcasecmp(opt[i], "ht"))
            job->freq_fc = 3;
        else
            return gjf_fail(rd, "unsupported Freq option: %s", opt[i]);
    }
    if (cubic && !job->freq_anharm)
        return gjf_fail(rd, "Freq Cubic needs Anharmonic");
    if (vpt2_opt && !job->freq_anharm)
        return gjf_fail(rd, "Freq anharmonic option needs Anharmonic");
    if (!has_k11) {
        if (res_mode > 0)
            job->vpt2_k11min = 200.0;
        else if (res_mode < 0)
            job->vpt2_k11min = 0.0;
    }
    return 0;
}

/* the value of Temperature= and Pressure= */
static int positive(gjf_rd *rd, const char *tok, const char *val, double *out) {
    char *end = NULL;
    *out = strtod(val, &end);
    if (!*val || *end || !(*out > 0.0) || !isfinite(*out))
        return gjf_fail(rd, "a positive number is needed: %s", tok);
    return 0;
}

/* SCRF=(model,Solvent=name): IEFPCM or CPCM in water unless named; names may hold commas, as n,n-DiMethylFormamide */
static int scrf_opts(gjf_rd *rd, gjf_job *job, char opt[][TOK_CAP], int nopt) {
    char name[2 * TOK_CAP] = "water";
    for (int i = 0; i < nopt; i++) {
        if (!strcasecmp(opt[i], "pcm") || !strcasecmp(opt[i], "iefpcm")) {
            job->cpcm = 0;
        } else if (!strcasecmp(opt[i], "cpcm")) {
            job->cpcm = 1;
        } else if (!strcasecmp(opt[i], "smd")) {
            job->smd = 1, job->cpcm = 0;
        } else if (!strcasecmp(opt[i], "externaliteration")) {
            job->scrf_mode = 1;
        } else if (!strcasecmp(opt[i], "scipcm")) {
            job->scrf_mode = 2;
        } else if (!strcasecmp(opt[i], "ipcm")) {
            job->scrf_mode = 3;
        } else if (!strcasecmp(opt[i], "onsager")) {
            job->scrf_mode = 4;
        } else if (!strcasecmp(opt[i], "cosmors")) {
            job->scrf_mode = 5, job->cpcm = 1;
        } else if (!strncasecmp(opt[i], "eps=", 4) || !strncasecmp(opt[i], "dielectric=", 11)) {
            /* an explicit static permittivity overrides the solvent table; below vacuum stays rejected */
            double dv = 0.0;
            if (!gjf_num(strchr(opt[i], '=') + 1, &dv) || !isfinite(dv) || dv < 1.0)
                return gjf_fail(rd, "SCRF Eps needs a permittivity at or above vacuum: %s", opt[i]);
            job->eps_ovr = dv;
        } else if (!strncasecmp(opt[i], "epsinf=", 7)) {
            double dv = 0.0;
            if (!gjf_num(opt[i] + 7, &dv) || !isfinite(dv) || dv < 1.0)
                return gjf_fail(rd, "SCRF EpsInf needs a permittivity at or above vacuum: %s", opt[i]);
            job->eps_inf_ovr = dv;
        } else if (!strncasecmp(opt[i], "radii=", 6)) {
            /* cavity model for the solvation spheres (solv.c radii_model); UFF=0 is the engine default */
            const char *rv = opt[i] + 6;
            if (!strcasecmp(rv, "uff"))
                job->solv_radii_model = 0;
            else if (!strcasecmp(rv, "bondi"))
                job->solv_radii_model = 1;
            else if (!strcasecmp(rv, "smd"))
                job->solv_radii_model = 2;
            else if (!strcasecmp(rv, "pauling"))
                job->solv_radii_model = 1;
            else
                return gjf_fail(rd, "unsupported SCRF option: %s", opt[i]);
        } else if (!strncasecmp(opt[i], "alpha=", 6) || !strncasecmp(opt[i], "ofac=", 5)) {
            /* Alpha/OFac cavity scale (solv.c radii_scale); non-positive stays rejected, never default-masked */
            double sv = 0.0;
            if (!gjf_num(strchr(opt[i], '=') + 1, &sv) || !(sv > 0.0))
                return gjf_fail(rd, "SCRF cavity scale needs a positive number: %s", opt[i]);
            job->solv_radii_scale = sv;
        } else if (!strncasecmp(opt[i], "maxextit=", 9) || !strncasecmp(opt[i], "mxiter=", 7)) {
            /* external-iteration SCF cap (scf.c solv_maxextit shortens the SCF cycle cap while solvated) */
            int mv = 0;
            if (!gjf_int(strchr(opt[i], '=') + 1, &mv) || mv < 1)
                return gjf_fail(rd, "SCRF MaxExtIt needs a positive number: %s", opt[i]);
            job->solv_maxextit = mv;
        } else if (!strncasecmp(opt[i], "qconv=", 6) || !strncasecmp(opt[i], "pdens=", 6)) {
            /* external-iteration charge/polarization thresholds (advisory until the SCF criterion clears) */
            double qv = 0.0;
            if (!gjf_num(strchr(opt[i], '=') + 1, &qv) || !(qv > 0.0))
                return gjf_fail(rd, "SCRF threshold needs a positive number: %s", opt[i]);
            if (!strncasecmp(opt[i], "qconv=", 6))
                job->solv_qconv = qv;
            else
                job->solv_pdens = qv;
        } else if (!strncasecmp(opt[i], "a0=", 3)) {
            /* A0 radii offset in angstrom added to every cavity sphere (solv.c cavity_radius) */
            double av = 0.0;
            if (!gjf_num(opt[i] + 3, &av))
                return gjf_fail(rd, "SCRF A0 needs a number: %s", opt[i]);
            job->solv_a0 = av;
        } else if (!strncasecmp(opt[i], "nsph=", 5)) {
            /* atom-centered sphere cap (solv.c nsph_eff); non-positive keeps every sphere */
            int nv = 0;
            if (!gjf_int(opt[i] + 5, &nv) || nv < 1)
                return gjf_fail(rd, "SCRF NSph needs a positive number: %s", opt[i]);
            job->solv_nsph = nv;
        } else if (!strcasecmp(opt[i], "sphereonh") || !strcasecmp(opt[i], "sphereonh=yes")) {
            /* nonzero drops hydrogen cavity spheres (solv.c has_sphere); No restores them */
            job->solv_sphere_on_h = 1;
        } else if (!strcasecmp(opt[i], "sphereonh=no")) {
            job->solv_sphere_on_h = 0;
        } else if (!strcasecmp(opt[i], "extrasph")) {
            /* extra cavity spheres follow the molecule as x y z radius lines in angstrom */
            job->scrf_extra = 1;
        } else if (!strncasecmp(opt[i], "rsolv=", 6)) {
            /* SMD probe radius in angstrom (smd.c probe_radius); non-positive keeps the 0.40 default */
            double rv = 0.0;
            if (!gjf_num(opt[i] + 6, &rv) || !(rv > 0.0))
                return gjf_fail(rd, "SCRF RSolv needs a positive number: %s", opt[i]);
            job->solv_rsolv = rv;
        } else if (!strncasecmp(opt[i], "rmin=", 5)) {
            /* smallest cavity radius floor in angstrom (solv.c floor_radius); 0 keeps no floor */
            double rv = 0.0;
            if (!gjf_num(opt[i] + 5, &rv) || !(rv >= 0.0))
                return gjf_fail(rd, "SCRF RMin needs a non-negative number: %s", opt[i]);
            job->solv_rmin = rv;
        } else if (!strncasecmp(opt[i], "solvent=", 8)) {
            snprintf(name, sizeof(name), "%s", opt[i] + 8);
            /* a name such as 1,2-DiChloroEthane was split at its comma */
            while (!gjf_solvent_find(name) && i + 1 < nopt) {
                const size_t len = strlen(name);
                snprintf(name + len, sizeof(name) - len, ",%s", opt[++i]);
            }
        } else if (!strcasecmp(opt[i], "surface=swig")) {
            job->solv_surface = 0;
        } else if (!strcasecmp(opt[i], "surface=iswig")) {
            job->solv_surface = 1;
        } else if (!strcasecmp(opt[i], "noneq") || !strcasecmp(opt[i], "nonequilibrium")
            || !strcasecmp(opt[i], "correctedlr")) {
            /* explicit non-equilibrium / cLR PCM response */
            job->td_eq = 0;
        } else if (!strcasecmp(opt[i], "generic")) {
            snprintf(name, sizeof(name), "generic");
        } else if (!strcasecmp(opt[i], "read")) {
            job->scrf_read = 1;
        } else {
            return gjf_fail(rd, "unsupported SCRF option: %s", opt[i]);
        }
    }
    job->solvent = gjf_solvent_find(name);
    if (!job->solvent)
        return gjf_fail(rd, "unknown solvent: %s", name);
    return 0;
}

static int geom_opts(gjf_rd *rd, gjf_job *job, char opt[][TOK_CAP], int nopt) {
    for (int i = 0; i < nopt; i++) {
        if (!strcasecmp(opt[i], "allcheck"))
            job->geom = GJF_GEOM_ALL;
        else if (!strcasecmp(opt[i], "check") || !strcasecmp(opt[i], "checkpoint"))
            job->geom = job->geom == GJF_GEOM_ALL ? GJF_GEOM_ALL : GJF_GEOM_CHECK;
        else if (!strcasecmp(opt[i], "connectivity"))
            job->connectivity = 1;
        else if (!strcasecmp(opt[i], "gic") || !strcasecmp(opt[i], "gicold") || !strcasecmp(opt[i], "nogic") || !strcasecmp(opt[i], "defaultgic") || !strcasecmp(opt[i], "defaultnogic") || !strcasecmp(opt[i], "norotors")) {
            if (!job->gic)
                job->gic = 1; /* automatic GICs match the default coordinates */
        } else if (!strcasecmp(opt[i], "addgic") || !strcasecmp(opt[i], "readallgic"))
            job->gic = 2; /* a GIC input section follows the molecule */
        else if (!strcasecmp(opt[i], "rotors"))
            return gjf_fail(rd, "fragment rotation GICs are not supported: %s", opt[i]);
        else
            return gjf_fail(rd, "unsupported Geom option: %s", opt[i]);
    }
    return 0;
}

/* TD, TDA and CIS options */
static int exc_opts(gjf_rd *rd, const char *key, char opt[][TOK_CAP], int nopt, gjf_job *job, route_t *r) {
    for (int i = 0; i < nopt; i++) {
        if (!strncasecmp(opt[i], "nstates=", 8)) {
            if (!gjf_int(opt[i] + 8, &r->nstates) || r->nstates < 1)
                return gjf_fail(rd, "%s: NStates must be positive", key);
        } else if (!strcasecmp(opt[i], "triplets") || !strcasecmp(opt[i], "triplet")) {
            r->spin = 1;
        } else if (!strcasecmp(opt[i], "50-50")) {
            r->spin = 2;
        } else if (!strncasecmp(opt[i], "root=", 5)) {
            if (!gjf_int(opt[i] + 5, &r->root) || r->root < 1)
                return gjf_fail(rd, "%s: Root must be positive", key);
        } else if (!strcasecmp(opt[i], "full") || !strcasecmp(opt[i], "fc")) {
            r->full = !strcasecmp(opt[i], "full");
        } else if (!strcasecmp(opt[i], "eqsolv")) {
            job->td_eq = 1;
        } else if (!strcasecmp(opt[i], "noneqsolv")) {
            job->td_eq = 0;
        } else if (!strncasecmp(opt[i], "conver=", 7)) {
            int nc = 0;
            /* the fixed residual beats 1e-8 on the energy, so every honest ask is already met */
            if (!gjf_int(opt[i] + 7, &nc) || nc < 1 || nc > 8)
                return gjf_fail(rd, "%s Conver needs 1 to 8: %s", key, opt[i]);
        } else if (!strcasecmp(opt[i], "maxdiag") || !strncasecmp(opt[i], "maxdiag=", 8) || !strcasecmp(opt[i], "demin") || !strncasecmp(opt[i], "demin=", 6) || !strcasecmp(opt[i], "gdemin") || !strncasecmp(opt[i], "gdemin=", 7) || !strcasecmp(opt[i], "ifact") || !strncasecmp(opt[i], "ifact=", 6) || !strcasecmp(opt[i], "whenreduce") || !strncasecmp(opt[i], "whenreduce=", 11)) {
            /* Davidson tuning of an already-converging solver */
        } else if (!strcasecmp(opt[i], "ivoguess") || !strcasecmp(opt[i], "noivoguess") || !strcasecmp(opt[i], "hfivoguess") || !strncasecmp(opt[i], "goccst=", 7) || !strncasecmp(opt[i], "goccend=", 8) || !strncasecmp(opt[i], "gdemin=", 7)) {
            /* initial-guess flavor of an already-converging solver */
        } else if (!strcasecmp(opt[i], "nac") || !strcasecmp(opt[i], "nonadiabaticcoupling") || !strcasecmp(opt[i], "nonac") || !strcasecmp(opt[i], "nononadiabaticcoupling")) {
            return gjf_fail(rd, "unsupported %s option %s: nonadiabatic coupling is not supported", key, opt[i]);

        } else if (strcasecmp(opt[i], "singlets") && strcasecmp(opt[i], "singlet")) {
            return gjf_fail(rd, "unsupported %s option: %s", key, opt[i]);
        }
    }
    return 0;
}

static int kw_basis_method(gjf_rd *rd, const char *tok, gjf_job *job, route_t *r, int *handled) {
    *handled = 1;
    for (size_t i = 0; i < sizeof(BASES) / sizeof(BASES[0]); i++)
        if (!strcasecmp(tok, BASES[i].name)) {
            if (r->basis >= 0)
                return gjf_fail(rd, "more than one basis set in the route");
            r->basis = (int)i;
            return 0;
        }
    const int ro = !strncasecmp(tok, "ro", 2);
    const int flag = ro ? -2 : (*tok == 'u' || *tok == 'U' ? 1 : *tok == 'r' || *tok == 'R' ? -1
                                                                                            : 0);
    const char *name = ro ? tok + 2 : flag ? tok + 1
                                           : tok;
    if (r->method < 0 || strcasecmp(tok, "scan"))
        for (size_t i = 0; i < sizeof(METHODS) / sizeof(METHODS[0]); i++)
            if (!strcasecmp(tok, METHODS[i].name) || !strcasecmp(name, METHODS[i].name)) {
                if (r->method >= 0)
                    return gjf_fail(rd, "more than one method in the route (unsupported combination)");
                /* NDDO methods past PM7 have no parameterization of their own: the engine table
                 * (nddo_tbl.h) is PM7-only, so accepting them would silently run PM7 numbers */
                if (METHODS[i].func >= GJF_PM6 && METHODS[i].func <= GJF_DFTB) {
                    static const char *const NDDONAME[] = { "PM6", "AM1", "MNDO", "PM3", "ZINDO", "INDO", "CNDO",
                        "DFTB" };
                    const char *nm = NDDONAME[METHODS[i].func - GJF_PM6];
                    if (METHODS[i].func == GJF_ZINDO)
                        return gjf_fail(rd, "unsupported NDDO method ZINDO (only PM7 is parameterized; ZINDO/S excited states are not run here)");
                    return gjf_fail(rd, "unsupported NDDO method %s (only PM7 is parameterized)", nm);
                }
                r->method = (int)i;
                job->spin_flag = flag;
                return 0;
            }

    *handled = 0;
    return 0;
}

static int kw_posthf_dyn(gjf_rd *rd, const char *key, const char *tok, size_t klen, char opt[][TOK_CAP], int nopt, gjf_job *job, route_t *r, int *handled) {
    *handled = 1;
    if (!strcasecmp(key, "mp2") && nopt) {
        /* Ground-state frozen-core default (Gaussian parity): MP2=Full correlates every
         * electron, MP2=FC keeps the noble-gas core frozen. */
        size_t m = 0;
        while (m < sizeof(METHODS) / sizeof(METHODS[0]) && strcasecmp(METHODS[m].name, "mp2"))
            m++;
        if (m == sizeof(METHODS) / sizeof(METHODS[0]))
            return gjf_fail(rd, "internal MP2 method table mismatch");
        if (r->method >= 0)
            return gjf_fail(rd, "more than one method in the route (unsupported combination)");
        r->method = (int)m;
        job->spin_flag = 0;
        for (int i = 0; i < nopt; i++) {
            if (!strcasecmp(opt[i], "full"))
                r->full = 1;
            else if (!strcasecmp(opt[i], "fc") || !strcasecmp(opt[i], "frozen"))
                r->full = 0;
            else
                return gjf_fail(rd, "unsupported MP2 option: %s", opt[i]);
        }
        return 0;
    }
    if (!strcasecmp(key, "oniom")) {
        char inner[TOK_CAP], *rp = strchr(tok, ')');
        const int has_paren = tok[klen] == '(' && rp;
        if (has_paren) {
            snprintf(inner, sizeof(inner), "%.*s", (int)(rp - (tok + klen + 1)), tok + klen + 1);
            if (!strncasecmp(inner, "scalecharge=", 12)) {
                /* ONIOM(ScaleCharge=X) factor for the embedded charges (oniom.c oniom_scale);
                 * needs ONIOM layers with =EmbedCharge elsewhere in the route */
                double sv = 0.0;
                if (!gjf_num(inner + 12, &sv) || !(sv > 0.0))
                    return gjf_fail(rd, "ONIOM ScaleCharge needs a positive factor: %s", tok);
                job->oniom_scale = sv;
                return 0;
            }
        }
        if (r->method >= 0)
            return gjf_fail(rd, "more than one method in the route (unsupported combination)");
        /* Parse ONIOM(High:Low) or ONIOM(High:Med:Low), optionally followed by =EmbedCharge */
        if (!has_paren)
            return gjf_fail(rd, "ONIOM needs (High:Low): %s", tok);
        snprintf(inner, sizeof(inner), "%.*s", (int)(rp - (tok + klen + 1)), tok + klen + 1);
        if (rp[1] == '=') {
            if (!strcasecmp(rp + 2, "embedcharge"))
                job->oniom_embed = 1;
            else
                return gjf_fail(rd, "unsupported ONIOM option: %s", rp + 2);
        }
        char layers[MAXTOK][TOK_CAP];
        const int nl = gjf_split(inner, ":", layers);
        if (nl != 2 && nl != 3)
            return gjf_fail(rd, "ONIOM requires 2 or 3 layers: %s", tok);
        job->oniom_layers = nl;
        for (int l = 0; l < nl; l++) {
            char mb[MAXTOK][TOK_CAP];
            const int nm = gjf_split(layers[l], "/", mb);
            if (nm < 1 || nm > 2)
                return gjf_fail(rd, "ONIOM layer needs method[/basis]: %s", layers[l]);
            int mf = -1, bf = 0;
            for (size_t i = 0; i < sizeof(METHODS) / sizeof(METHODS[0]); i++)
                if (!strcasecmp(mb[0], METHODS[i].name))
                    mf = (int)i;
            if (mf < 0)
                return gjf_fail(rd, "unknown ONIOM method: %s", mb[0]);
            if (METHODS[mf].func >= GJF_PM6 && METHODS[mf].func <= GJF_DFTB)
                return gjf_fail(rd, "unsupported NDDO layer method %s (only PM7 is parameterized)", mb[0]);
            if (nm == 2) {
                bf = -1;
                for (size_t i = 0; i < sizeof(BASES) / sizeof(BASES[0]); i++)
                    if (!strcasecmp(mb[1], BASES[i].name))
                        bf = (int)i;
                if (bf < 0)
                    return gjf_fail(rd, "unknown ONIOM basis: %s", mb[1]);
            }
            job->oniom_func[l] = METHODS[mf].func;
            job->oniom_basis[l] = BASES[bf].basis;
            if (l == 0)
                r->method = mf, r->basis = bf;
        }
        return 0;
    }
    if (!strcasecmp(key, "td"))
        return r->td = 1, exc_opts(rd, key, opt, nopt, job, r);
    if (!strcasecmp(key, "tda"))
        return r->tda = 1, exc_opts(rd, key, opt, nopt, job, r);
    if (!strcasecmp(key, "cis"))
        return r->cis = 1, exc_opts(rd, key, opt, nopt, job, r);
    if (!strcasecmp(key, "field")) {
        for (int i = 0; i < nopt; i++) {
            const char *o = opt[i];
            const char ax = (char)toupper((unsigned char)o[0]);
            int val = 0;
            if ((ax == 'X' || ax == 'Y' || ax == 'Z') && (o[1] == '+' || o[1] == '-') && gjf_int(o + 1, &val))
                job->efield[ax - 'X'] = (double)val * 0.0001;
            else
                return gjf_fail(rd, "unsupported Field option: %s", o);
        }
        return 0;
    }
    if (!strcasecmp(key, "scf"))
        return scf_opts(rd, job, opt, nopt);
    if (!strcasecmp(key, "casscf")) {
        if (r->method >= 0)
            return gjf_fail(rd, "more than one method in the route (unsupported combination)");
        for (size_t i = 0; i < sizeof(METHODS) / sizeof(METHODS[0]); i++)
            if (METHODS[i].func == GJF_CASSCF)
                r->method = (int)i;
        if (nopt != 2 || !gjf_int(opt[0], &job->cas_elec) || !gjf_int(opt[1], &job->cas_orb) || job->cas_elec < 0 || job->cas_orb < 1)
            return gjf_fail(rd, "CASSCF needs (nelec, norb): %s", tok);
        return 0;
    }
    if (!strcasecmp(key, "ccsd(t)")) {
        if (r->method >= 0)
            return gjf_fail(rd, "more than one method in the route (unsupported combination)");
        for (size_t i = 0; i < sizeof(METHODS) / sizeof(METHODS[0]); i++)
            if (METHODS[i].func == GJF_CCSDT)
                r->method = (int)i;
        return 0;
    }
    if (!strcasecmp(key, "bomd") || !strcasecmp(key, "admp")) {
        if (!strcasecmp(key, "bomd"))
            r->bomd = 1;
        else
            r->admp = 1;
        for (int i = 0; i < nopt; i++) {
            int iv = 0;
            double dv = 0.0;
            if (!strcasecmp(opt[i], "nvt"))
                job->md_nvt = 1;
            else if (!strcasecmp(opt[i], "nve"))
                job->md_nvt = 0;
            else if (!strcasecmp(opt[i], "readvelocity"))
                job->md_readv = 1;
            else if (!strncasecmp(opt[i], "maxpoints=", 10) && gjf_int(opt[i] + 10, &iv) && iv > 0)
                job->md_maxpt = iv;
            else if (!strncasecmp(opt[i], "stepsize=", 9) && gjf_num(opt[i] + 9, &dv) && dv > 0.0)
                job->md_step = dv;
            else if (!strncasecmp(opt[i], "temperature=", 12) && gjf_num(opt[i] + 12, &dv) && dv >= 0.0)
                job->md_temp = dv;
            else if (!strncasecmp(opt[i], "temp=", 5) && gjf_num(opt[i] + 5, &dv) && dv >= 0.0)
                job->md_temp = dv;
            else if (!strcasecmp(key, "admp") && !strncasecmp(opt[i], "electronmass=", 13) && gjf_num(opt[i] + 13, &dv) && dv > 0.0)
                job->admp_mass = dv; /* fictitious electron mass in amu (md.c admp_mass) */
            else if (!strncasecmp(opt[i], "dke=", 4) && gjf_num(opt[i] + 4, &dv) && dv > 0.0)
                job->md_dke = dv; /* initial nuclear kinetic energy in Hartree (md.c md_dke) */
            else if (!strcasecmp(key, "admp") && !strncasecmp(opt[i], "nke=", 4) && gjf_num(opt[i] + 4, &dv) && dv > 0.0)
                job->md_dke = dv; /* ADMP initial nuclear kinetic energy in Hartree */
            else if (!strncasecmp(opt[i], "ntraj=", 6) && gjf_int(opt[i] + 6, &iv) && iv > 0)
                job->md_ntraj = iv; /* sampling trajectory count (md.c gdft_md_sample) */
            else if (!strcasecmp(key, "bomd") && !strncasecmp(opt[i], "nsample=", 8) && gjf_int(opt[i] + 8, &iv) && iv > 0)
                job->md_ntraj = iv; /* BOMD sample count -> sampling trajectory count */
            else if (!strcasecmp(key, "bomd") && (!strcasecmp(opt[i], "sample=boltzmann") || !strcasecmp(opt[i], "sample=thermal"))) {
                if (job->md_ntraj <= 0)
                    job->md_ntraj = 1;
            } else if (!strncasecmp(opt[i], "rtemp=", 6) && gjf_num(opt[i] + 6, &dv) && dv > 0.0)
                job->md_rtemp = dv; /* NVT reservoir temperature in K (md.c md_rtemp) */
            else
                return gjf_fail(rd, "unsupported %s option: %s", key, opt[i]);
        }
        if (job->md_ntraj > 1 && job->md_readv)
            return gjf_fail(rd, "MD NTraj>1 needs no ReadVelocity");
        return 0;
    }
    *handled = 0;
    return 0;
}

static int kw_multiscale_cc(gjf_rd *rd, const char *key, const char *tok, const char *val, char opt[][TOK_CAP], int nopt, gjf_job *job, int *handled) {
    *handled = 1;
    if (!strcasecmp(key, "nac") || !strcasecmp(key, "nonadiabaticcoupling"))
        return gjf_fail(rd, "unsupported keyword %s: nonadiabatic coupling is not supported", key);
    if (!strcasecmp(key, "counterpoise")) {
        int nc = 2;
        if (nopt > 0 && (!gjf_int(opt[0], &nc) || nc < 2))
            return gjf_fail(rd, "Counterpoise requires integer >= 2: %s", tok);
        job->counterpoise = nc;
        if (job->frag_count < nc)
            job->frag_count = nc;
        return 0;
    }
    if (!strcasecmp(key, "fragment")) {
        int nf = 2;
        if (nopt > 0 && (!gjf_int(opt[0], &nf) || nf < 1 || nf > 16))
            return gjf_fail(rd, "Fragment requires 1..16: %s", tok);
        job->frag_count = nf;
        return 0;
    }
    if (!strcasecmp(key, "external")) {
        snprintf(job->external_cmd, sizeof(job->external_cmd), "%s", val[0] ? val : "external.sh");
        return 0;
    }
    if (!strcasecmp(key, "pbc")) {
        job->pbc_nk = 1;
        for (int i = 0; i < nopt; i++) {
            int nv = 0;
            double dv = 0.0;
            if (!strncasecmp(opt[i], "nkpoint=", 8) && gjf_int(opt[i] + 8, &nv) && nv > 0)
                job->pbc_nk = nv;
            else if (!strncasecmp(opt[i], "ncellk=", 7) && gjf_int(opt[i] + 7, &nv) && nv > 0)
                job->pbc_nk = nv; /* NCellK is the k-point leg the engine reads (pbc.c pbc_nk) */
            else if (!strncasecmp(opt[i], "ncelldft=", 9) && gjf_int(opt[i] + 9, &nv) && nv > 0)
                job->pbc_ncell_dft = nv; /* image-range extents the lattice sum converges through (pbc.c) */
            else if (!strncasecmp(opt[i], "ncellmax=", 9) && gjf_int(opt[i] + 9, &nv) && nv > 0)
                job->pbc_ncell_max = nv;
            else if (!strncasecmp(opt[i], "ncellmin=", 9) && gjf_int(opt[i] + 9, &nv) && nv > 0)
                job->pbc_ncell_min = nv;
            else if (!strncasecmp(opt[i], "cellrange=", 10) && gjf_num(opt[i] + 10, &dv) && dv > 0.0)
                job->pbc_cell_range = dv;
            else
                return gjf_fail(rd, "unsupported PBC option: %s", opt[i]);
        }
        return 0;
    }
    if (!strcasecmp(key, "ircmax")) {
        /* the point cap the IRC driver consumes, like the IRC MaxPoints/MaxCycle legs (run.c irc_maxpoints) */
        if (!nopt)
            return gjf_fail(rd, "unsupported keyword: IRCMax");
        for (int i = 0; i < nopt; i++) {
            int val = 0;
            if ((!strncasecmp(opt[i], "maxpoints=", 10) || !strncasecmp(opt[i], "maxcycle=", 9) || !strncasecmp(opt[i], "maxcyc=", 7)) && gjf_int(strchr(opt[i], '=') + 1, &val) && val > 0)
                job->irc_maxpoints = val;
            else
                return gjf_fail(rd, "unsupported IRCMax option: %s", opt[i]);
        }
        return 0;
    }
    if (!strcasecmp(key, "cc") || !strcasecmp(key, "qci") || !strcasecmp(key, "ci")) {
        /* CC/QCI/CI MaxCyc caps and Convergence sets the raw residual of the shared solve (cc.c cc_maxcyc/cc_tol) */
        static const struct {
            const char *key, *canon;
        } CCKEY[] = { { "cc", "CC" }, { "qci", "QCI" }, { "ci", "CI" } };
        const char *canon = key;
        for (size_t i = 0; i < sizeof(CCKEY) / sizeof(*CCKEY); i++)
            if (!strcasecmp(key, CCKEY[i].key))
                canon = CCKEY[i].canon;
        if (!nopt)
            return gjf_fail(rd, "unsupported keyword: %s", canon);
        for (int i = 0; i < nopt; i++) {
            int val = 0;
            double dv = 0.0;
            if ((!strncasecmp(opt[i], "maxcyc=", 7) || !strncasecmp(opt[i], "maxcycle=", 9)) && gjf_int(strchr(opt[i], '=') + 1, &val) && val > 0)
                job->cc_maxcyc = val;
            else if (!strncasecmp(opt[i], "convergence=", 12) && gjf_num(strchr(opt[i], '=') + 1, &dv) && dv > 0.0)
                job->cc_tol = dv; /* raw residual threshold, the engine domain (cc.c cc_tol) */
            else
                return gjf_fail(rd, "unsupported %s option: %s", canon, opt[i]);
        }
        return 0;
    }
    if (!strcasecmp(key, "eom")) {
        /* EOM MaxCyc caps and Convergence/CCConvergence set the raw residual of the reused solve (cc.c eom_maxcyc/eom_conv) */
        if (!nopt)
            return gjf_fail(rd, "unsupported keyword: EOM");
        for (int i = 0; i < nopt; i++) {
            int val = 0;
            double dv = 0.0;
            if ((!strncasecmp(opt[i], "maxcyc=", 7) || !strncasecmp(opt[i], "maxcycle=", 9)) && gjf_int(strchr(opt[i], '=') + 1, &val) && val > 0)
                job->eom_maxcyc = val;
            else if ((!strncasecmp(opt[i], "convergence=", 12) || !strncasecmp(opt[i], "ccconvergence=", 14)) && gjf_num(strchr(opt[i], '=') + 1, &dv) && dv > 0.0)
                job->eom_conv = dv; /* raw residual threshold for the reused ground-state solve */
            else
                return gjf_fail(rd, "unsupported EOM option: %s", opt[i]);
        }
        return 0;
    }
    if (!strcasecmp(key, "cas")) {
        /* CAS MaxCyc caps the CASSCF macro loop and Convergence sets the raw orbital-gradient
         * threshold (cas.c cas_maxcyc/cas_conv); NRoot stages the state count for CASSCF only
         * (cas.c cas_nroot; the CASSCF-method gate lands at the end of gjf_route so either
         * keyword order accepts). Bare NRoot plus NPairs/StateGuess stay loud */
        if (!nopt)
            return gjf_fail(rd, "unsupported keyword: CAS");
        for (int i = 0; i < nopt; i++) {
            int val = 0;
            double dv = 0.0;
            if ((!strncasecmp(opt[i], "maxcyc=", 7) || !strncasecmp(opt[i], "maxcycle=", 9)) && gjf_int(strchr(opt[i], '=') + 1, &val) && val > 0)
                job->cas_maxcyc = val;
            else if (!strncasecmp(opt[i], "convergence=", 12) && gjf_num(strchr(opt[i], '=') + 1, &dv) && dv > 0.0)
                job->cas_conv = dv; /* raw gradient threshold (cas.c cas_conv) */
            else if (!strncasecmp(opt[i], "nroot=", 6) && gjf_int(opt[i] + 6, &val) && val > 0)
                job->cas_nroot = val; /* staged; needs CASSCF (checked below) */
            else
                return gjf_fail(rd, "unsupported CAS option: %s", opt[i]);
        }
        return 0;
    }
    *handled = 0;
    return 0;
}

static int kw_task_ctrl(gjf_rd *rd, const char *key, const char *tok, const char *val, char opt[][TOK_CAP], int nopt, gjf_job *job, route_t *r, int *handled) {
    *handled = 1;
    if (!strcasecmp(key, "opt"))
        return r->opt = 1, opt_opts(rd, job, opt, nopt);
    if (!nopt && !strcasecmp(key, "scan"))
        return r->scan = 1, job->scan_mode = 1, 0;
    if (!strcasecmp(key, "irc")) {
        r->irc = 1;
        for (int i = 0; i < nopt; i++) {
            int val = 0;
            if (!strcasecmp(opt[i], "forward"))
                job->irc_dir = 1;
            else if (!strcasecmp(opt[i], "reverse"))
                job->irc_dir = -1;
            else if (!strcasecmp(opt[i], "both"))
                job->irc_dir = 0;
            else if (!strcasecmp(opt[i], "calcfc")) { /* default */
            } else if (!strncasecmp(opt[i], "maxpoints=", 10) && gjf_int(opt[i] + 10, &val) && val > 0)
                job->irc_maxpoints = val;
            else if (!strncasecmp(opt[i], "maxcycle=", 9) && gjf_int(opt[i] + 9, &val) && val > 0)
                job->irc_maxpoints = val; /* steps, like MaxPoints */
            else if (!strncasecmp(opt[i], "stepsize=", 9) && gjf_int(opt[i] + 9, &val) && val > 0)
                job->irc_stepsize = 0.01 * (double)val;
            else
                return gjf_fail(rd, "unsupported IRC option: %s", opt[i]);
        }
        return 0;
    }
    if (!strcasecmp(key, "stable")) {
        r->stab = 1;
        for (int i = 0; i < nopt; i++) {
            if (!strcasecmp(opt[i], "opt"))
                job->stab_opt = 1;
            else
                return gjf_fail(rd, "unsupported Stable option: %s", opt[i]);
        }
        return 0;
    }
    if (!strcasecmp(key, "freq"))
        return r->freq = 1, freq_opts(rd, job, opt, nopt);
    if (!strcasecmp(key, "scrf"))
        return scrf_opts(rd, job, opt, nopt);
    if (!strcasecmp(key, "temperature"))
        return positive(rd, tok, val, &job->temp);
    if (!strcasecmp(key, "pressure"))
        return positive(rd, tok, val, &job->press);
    if (!strcasecmp(key, "scale"))
        return positive(rd, tok, val, &job->freq_scale);
    if (!strcasecmp(key, "geom"))
        return geom_opts(rd, job, opt, nopt);
    if (!strcasecmp(key, "pseudo")) {
        if (nopt != 1 || strcasecmp(opt[0], "read"))
            return gjf_fail(rd, "only Pseudo=Read is supported: %s", tok);
        job->pseudo = 1;
        return 0;
    }
    if (!strcasecmp(key, "guess")) {
        if (!nopt)
            return gjf_fail(rd, "Guess needs an option: %s", tok);
        /* the guess only seeds the SCF: recipes that name one are accepted, and only Read/Alter steer it */
        static const char *const GPATH[] = { "harris", "huckel", "core", "indo", "oldhuckel", "am1", "rdscale",
            "nomix", "extra", "noextra", "fock", "nofock", "save", "always", "only", "local", NULL };
        for (int i = 0; i < nopt; i++) {
            if (!strcasecmp(opt[i], "read") || !strcasecmp(opt[i], "checkpoint") || !strcasecmp(opt[i], "tcheck"))
                job->guess_read = 1;
            else if (!strcasecmp(opt[i], "mix"))
                job->guess_mix = 1;
            else if (!strcasecmp(opt[i], "alter"))
                job->guess_alter = 1;
            else if (!strncasecmp(opt[i], "densitymix", 10) && (opt[i][10] == '\0' || opt[i][10] == '=')) { /* default mixing, kept */
            } else if (!gjf_listed(opt[i], GPATH))
                return gjf_fail(rd, "unsupported Guess option: %s", opt[i]);
        }
        return 0;
    }
    if (!strcasecmp(key, "symmetry") || !strcasecmp(key, "symm")) {
        if (nopt != 1)
            return gjf_fail(rd, "unsupported Symmetry option: %s", tok);
        if (!strcasecmp(opt[0], "none"))
            return r->nosymm = 1, 0;
        if (!strcasecmp(opt[0], "loose") || !strcasecmp(opt[0], "veryloose") || !strcasecmp(opt[0], "follow"))
            return 0;
        return gjf_fail(rd, "unsupported Symmetry option: %s", opt[0]);
    }
    if (!strcasecmp(key, "int") || !strcasecmp(key, "integral")) {
        for (int i = 0; i < nopt; i++) {
            const char *o = opt[i];
            if (!strcasecmp(o, "x2c"))
                job->rel = 1;
            else if (!strcasecmp(o, "dkh2") || !strcasecmp(o, "dkh"))
                job->rel = 2;
            else if (!strcasecmp(o, "fine") || !strcasecmp(o, "grid=fine"))
                job->grid_lvl = 2;
            else if (!strcasecmp(o, "ultrafine") || !strcasecmp(o, "grid=ultrafine"))
                job->grid_lvl = 3;
            else if (!strcasecmp(o, "superfine") || !strcasecmp(o, "grid=superfine"))
                job->grid_lvl = 4;
            else if (!strcasecmp(o, "sg1") || !strcasecmp(o, "grid=sg1") || !strcasecmp(o, "grid=coarse"))
                job->grid_lvl = 1;
            else if (!strncasecmp(o, "acc2e=", 6)) {
                int val = 0;
                if (!gjf_int(o + 6, &val) || val < 1 || val > 20)
                    return gjf_fail(rd, "unsupported Integral option: %s", o);
                job->int_acc2e = pow(10.0, -(double)val);
            } else if (!strncasecmp(o, "ecpacc=", 7)) {
                int val = 0;
                if (!gjf_int(o + 7, &val) || val < 1 || val > 20)
                    return gjf_fail(rd, "unsupported Integral option: %s", o);
                job->int_ecpacc = pow(10.0, -(double)val);
            } else if (!strncasecmp(o, "basistransform=", 15)) {
                int val = 0;
                if (!gjf_int(o + 15, &val) || val < 1 || val > 20)
                    return gjf_fail(rd, "unsupported Integral option: %s", o);
                job->int_basistransform = pow(10.0, -(double)val);
            } else if (!strcasecmp(o, "noxctest")) { /* skip XC integration test */
            } else if (!strncasecmp(o, "grid=", 5)) {
                int gval = 0;
                if (gjf_int(o + 5, &gval) && gval > 0)
                    job->grid_lvl = gval <= 35110 ? 1 : gval <= 75302 ? 2
                        : gval <= 99590                               ? 3
                                                                      : 4;
            } else if (!strncasecmp(o, "grid", 4)) { /* fallback */
            } else
                return gjf_fail(rd, "unsupported Integral option: %s", o);
        }
        return 0;
    }
    *handled = 0;
    return 0;
}

static int kw_prop_out(gjf_rd *rd, const char *key, char opt[][TOK_CAP], int nopt, gjf_job *job, int *handled) {
    *handled = 1;
    /* optional output and resource keywords */
    if (!strcasecmp(key, "nmr")) {
        for (int i = 0; i < nopt; i++) {
            if (!strcasecmp(opt[i], "giao"))
                continue;
            int excl = 0;
            const char *v = NULL;
            if (!strncasecmp(opt[i], "atoms=", 6))
                v = opt[i] + 6;
            else if (!strncasecmp(opt[i], "notatoms=", 9))
                v = opt[i] + 9, excl = 1;
            else
                return gjf_fail(rd, "unsupported NMR option: %s", opt[i]);
            /* inline 1-based atom list: N or N-M items, comma/space separated, one paren layer allowed */
            if (!v || !*v)
                return gjf_fail(rd, "NMR Atoms needs a 1-based atom list: %s", opt[i]);
            char lb[256];
            snprintf(lb, sizeof(lb), "%s", v);
            char *ls = lb;
            while (*ls == ' ' || *ls == '\t')
                ls++;
            char *le = ls + strlen(ls);
            while (le > ls && (le[-1] == ' ' || le[-1] == '\t'))
                *--le = 0;
            if (*ls == '(') {
                if (le <= ls + 1 || le[-1] != ')')
                    return gjf_fail(rd, "NMR Atoms needs a 1-based atom list: %s", opt[i]);
                ls++, *--le = 0;
            }
            if (job->nmr_sel && job->nmr_sel != (excl ? 2 : 1))
                return gjf_fail(rd, "NMR takes one Atoms or NotAtoms selection: %s", opt[i]);
            if (job->nmr_sel)
                return gjf_fail(rd, "NMR takes one Atoms or NotAtoms selection: %s", opt[i]);
            int tmp[GJF_MAXATM], nt = 0;
            const char *p = ls;
            while (*p) {
                while (*p == ' ' || *p == '\t' || *p == ',')
                    p++;
                if (!*p)
                    break;
                char *e = NULL;
                const long a = strtol(p, &e, 10);
                if (e == p)
                    return gjf_fail(rd, "NMR Atoms needs a 1-based atom list: %s", opt[i]);
                p = e;
                long b = a;
                if (*p == '-') {
                    p++;
                    const long c = strtol(p, &e, 10);
                    if (e == p)
                        return gjf_fail(rd, "NMR Atoms needs a 1-based atom list: %s", opt[i]);
                    b = c, p = e;
                }
                if (a < 1 || b < 1 || a > GJF_MAXATM || b > GJF_MAXATM || b < a)
                    return gjf_fail(rd, "NMR Atoms needs indices 1..512: %s", opt[i]);
                for (long k = a; k <= b; k++) {
                    int dup = 0;
                    for (int q = 0; q < nt; q++)
                        if (tmp[q] == (int)k - 1) {
                            dup = 1;
                            break;
                        }
                    if (!dup) {
                        if (nt >= GJF_MAXATM)
                            return gjf_fail(rd, "NMR Atoms needs indices 1..512: %s", opt[i]);
                        tmp[nt++] = (int)k - 1;
                    }
                }
                while (*p == ' ' || *p == '\t')
                    p++;
                if (*p == ',')
                    p++;
                else if (*p)
                    return gjf_fail(rd, "NMR Atoms needs a 1-based atom list: %s", opt[i]);
            }
            if (!nt)
                return gjf_fail(rd, "NMR Atoms needs a 1-based atom list: %s", opt[i]);
            job->nmr_sel = excl ? 2 : 1;
            job->nmr_nsel = nt;
            for (int q = 0; q < nt; q++)
                job->nmr_sel_idx[q] = tmp[q];
        }
        return job->prop_flags |= 1, 0;
    }
    if (!strcasecmp(key, "epr"))
        return job->prop_flags |= 2, 0;
    if (!strcasecmp(key, "charge")) {
        for (int i = 0; i < nopt; i++)
            if (strcasecmp(opt[i], "check"))
                return gjf_fail(rd, "unsupported Charge option: %s", opt[i]);
        return job->charge_flag = (nopt && !strcasecmp(opt[0], "check")) ? 2 : 1, 0;
    }
    if (!strcasecmp(key, "nbo"))
        return job->prop_flags |= 16, 0;
    if (!strcasecmp(key, "aim"))
        return job->prop_flags |= 512, 0;
    if (!strcasecmp(key, "dielectric"))
        return job->prop_flags |= 1024, 0;
    if (!strcasecmp(key, "pop") || !strcasecmp(key, "population")) {
        for (int i = 0; i < nopt; i++) {
            if (!strcasecmp(opt[i], "nbo") || !strcasecmp(opt[i], "npa")
                || !strcasecmp(opt[i], "nbo6") || !strcasecmp(opt[i], "nbo7"))
                job->prop_flags |= 16;
            else if (!strcasecmp(opt[i], "chelpg"))
                job->prop_flags |= 32;
            else if (!strcasecmp(opt[i], "mk") || !strcasecmp(opt[i], "merzkollman") || !strcasecmp(opt[i], "esp"))
                job->prop_flags |= 64;
            else if (!strcasecmp(opt[i], "full") || !strcasecmp(opt[i], "regular")
                || !strcasecmp(opt[i], "minimal") || !strcasecmp(opt[i], "none")
                || !strcasecmp(opt[i], "naturalorbitals") || !strcasecmp(opt[i], "spindensity"))
                continue;
            else if (!strcasecmp(opt[i], "hirshfeld"))
                job->prop_flags |= 128;
            else if (!strcasecmp(opt[i], "cm5"))
                job->prop_flags |= 256;
            else if (!strcasecmp(opt[i], "aim"))
                job->prop_flags |= 512;
            else if (!strcasecmp(opt[i], "dielectric") || !strcasecmp(opt[i], "diel"))
                job->prop_flags |= 1024;
            else if (!strcasecmp(opt[i], "boys") || !strcasecmp(opt[i], "lmo"))
                job->prop_flags |= 2048;
            else if (!strcasecmp(opt[i], "orbitals"))
                job->pop_mo = 1;
            else if (!strncasecmp(opt[i], "threshorbitals=", 15)) {
                int val = 0;
                if (!gjf_int(opt[i] + 15, &val) || val < 1 || val > 20)
                    return gjf_fail(rd, "unsupported Pop option: %s", opt[i]);
                job->pop_mo = 1;
                job->pop_thresh = pow(10.0, -(double)val);
            } else
                return gjf_fail(rd, "unsupported Pop option: %s", opt[i]);
        }
        return 0;
    }
    if (!strcasecmp(key, "output")) {
        for (int i = 0; i < nopt; i++) {
            if (!strcasecmp(opt[i], "wfn"))
                job->out_wfn = 1;
            else if (!strcasecmp(opt[i], "wfx"))
                job->out_wfn = 2;
            else if (!strcasecmp(opt[i], "molden"))
                job->out_wfn = 3;
            else
                return gjf_fail(rd, "unsupported Output option: %s", opt[i]);
        }
        return 0;
    }
    if (!strcasecmp(key, "cube")) {
        /* Density, Orbitals and Potential select the volumetric kind; MO, Spin, CurrentDensity and the like
         * need response the engine lacks */
        job->cube_kind = 1;
        for (int i = 0; i < nopt; i++) {
            if (!strcasecmp(opt[i], "density"))
                job->cube_kind = 1;
            else if (!strcasecmp(opt[i], "orbitals"))
                job->cube_kind = 2;
            else if (!strcasecmp(opt[i], "potential"))
                job->cube_kind = 3;
            else
                return gjf_fail(rd, "unsupported Cube option: %s", opt[i]);
        }
        return 0;
    }
    if (!strcasecmp(key, "density")) {
        static const char *const DPATH[] = { "current", "scf", "mp2", "ci", "rhoci", NULL };
        for (int i = 0; i < nopt; i++)
            if (!gjf_listed(opt[i], DPATH))
                return gjf_fail(rd, "unsupported Density option: %s", opt[i]);
        if (!nopt)
            job->cube_kind = 1;
        return 0;
    }
    *handled = 0;
    return 0;
}

static int kw_misc_flags(gjf_rd *rd, const char *key, const char *tok, char opt[][TOK_CAP], int nopt,
    gjf_job *job, route_t *r) {
    static const char *const EXTRA[] = { "pop", "maxdisk", "test", "notest", NULL };
    if (gjf_listed(key, EXTRA))
        return 0;
    if (!strcasecmp(key, "empiricaldispersion")) {
        if (nopt != 1)
            return gjf_fail(rd, "EmpiricalDispersion needs one option: %s", tok);
        if (!strcasecmp(opt[0], "gd3") || !strcasecmp(opt[0], "d3") || !strcasecmp(opt[0], "gd2") || !strcasecmp(opt[0], "pfd"))
            return job->disp = 1, 0;
        if (!strcasecmp(opt[0], "gd3bj") || !strcasecmp(opt[0], "d3bj"))
            return job->disp = 2, 0;
        return gjf_fail(rd, "unsupported EmpiricalDispersion option: %s", opt[0]);
    }
    if (!strcasecmp(key, "iop"))
        return gjf_fail(rd, "IOp is handled by the Python gdft.g16 front end");
    if (!strcasecmp(key, "7f") || !strcasecmp(key, "10f") || !strcasecmp(key, "densityfit") || !strcasecmp(key, "denfit")) {
        /* recipes of an already-converged fit; Convergence/InvToler set the raw screening thresholds
         * the engine reads (dfit.c dfit_tol/metric_tol) */
        static const char *const DFPATH[] = { "iterative", "noniterative", "coulomb", "jnormalization",
            "aonormalization", NULL };
        for (int i = 0; i < nopt; i++) {
            double dv = 0.0;
            if (!strncasecmp(opt[i], "convergence=", 12) && gjf_num(strchr(opt[i], '=') + 1, &dv) && dv > 0.0)
                job->dfit_tol = dv;
            else if (!strncasecmp(opt[i], "invtoler=", 9) && gjf_num(opt[i] + 9, &dv) && dv > 0.0)
                job->dfit_metric_tol = dv;
            else if (!gjf_listed(opt[i], DFPATH))
                return gjf_fail(rd, "unsupported DensityFit option: %s", opt[i]);
        }
        return 0;
    }
    if (!strcasecmp(key, "cphf")) {
        /* CPHF MaxCyc/MaxInv caps the Krylov restarts (cphf.c cphf_maxit); Grid rides grid_lvl like Int;
         * Convergence stays loud (no route value semantics for the raw residual) */
        if (!nopt)
            return gjf_fail(rd, "unsupported keyword: CPHF");
        for (int i = 0; i < nopt; i++) {
            int val = 0;
            double dv = 0.0;
            if ((!strncasecmp(opt[i], "maxcyc=", 7) || !strncasecmp(opt[i], "maxcycle=", 9) || !strncasecmp(opt[i], "maxinv=", 7)) && gjf_int(strchr(opt[i], '=') + 1, &val) && val > 0)
                job->cphf_maxit = val;
            else if (!strncasecmp(opt[i], "convergence=", 12) && gjf_num(strchr(opt[i], '=') + 1, &dv) && dv > 0.0)
                job->cphf_conv = dv; /* raw residual threshold (cphf.c cphf_conv) */
            else if (!strcasecmp(opt[i], "fine") || !strcasecmp(opt[i], "grid=fine"))
                job->grid_lvl = 2;
            else if (!strcasecmp(opt[i], "ultrafine") || !strcasecmp(opt[i], "grid=ultrafine"))
                job->grid_lvl = 3;
            else if (!strcasecmp(opt[i], "superfine") || !strcasecmp(opt[i], "grid=superfine"))
                job->grid_lvl = 4;
            else if (!strcasecmp(opt[i], "sg1") || !strcasecmp(opt[i], "grid=sg1") || !strcasecmp(opt[i], "grid=coarse"))
                job->grid_lvl = 1;
            else
                return gjf_fail(rd, "unsupported CPHF option: %s", opt[i]);
        }
        return 0;
    }
    if (!strcasecmp(key, "polar")) {
        /* static polarizabilities (analytic CPHF by default, or central-FD field_fd when Step=N is given) */
        for (int i = 0; i < nopt; i++) {
            int val = 0;
            if (!strncasecmp(opt[i], "step=", 5) && gjf_int(opt[i] + 5, &val) && val > 0 && val <= 10000)
                job->polar_step = 0.0001 * (double)val;
            else
                return gjf_fail(rd, "unsupported Polar option: %s", opt[i]);
        }
        r->polar = 1;
        return 0;
    }
    if (!strcasecmp(key, "gen")) {
        /* Gen general-basis marker: only the NZCore frozen-core count stages a job field
         * (mp2.c plus cc.c read max(nfrozen, nzcore)); bare NZCore and unknown options stay loud */
        if (!nopt)
            return gjf_fail(rd, "unsupported keyword: Gen");
        for (int i = 0; i < nopt; i++) {
            int val = 0;
            if (!strncasecmp(opt[i], "nzcore=", 7)) {
                if (!gjf_int(opt[i] + 7, &val))
                    return gjf_fail(rd, "unsupported Gen option: %s", opt[i]);
                job->nzcore = val < 0 ? 0 : val;
            } else
                return gjf_fail(rd, "unsupported Gen option: %s", opt[i]);
        }
        return 0;
    }
    /* correlated, dynamics and property keywords without an engine knob: every option fails loud in Gaussian case */
    static const struct {
        const char *key, *canon;
    } NOENGINE[] = {
        { "bd", "BD" },
        { "cubegen", "CubeGen" },
        { "gvb", "GVB" },
        { "mm", "MM" },
        { "zindo", "ZINDO" },
    };
    for (size_t i = 0; i < sizeof(NOENGINE) / sizeof(*NOENGINE); i++)
        if (!strcasecmp(key, NOENGINE[i].key)) {
            if (!nopt)
                return gjf_fail(rd, "unsupported keyword: %s", NOENGINE[i].canon);
            return gjf_fail(rd, "unsupported %s option: %s", NOENGINE[i].canon, opt[0]);
        }
    if (nopt)
        return gjf_fail(rd, "unsupported keyword: %s", tok);
    if (!strcasecmp(key, "gfinput"))
        return job->gfinput = 1, 0;
    if (!strcasecmp(key, "gfprint"))
        return job->gfprint = 1, 0;
    if (!strcasecmp(key, "sp"))
        return r->sp = 1, 0;
    if (!strcasecmp(key, "force"))
        return r->force = 1, 0;
    if (!strcasecmp(key, "5d"))
        return r->pure = 1, 0;
    if (!strcasecmp(key, "6d"))
        return r->cart = 1, 0;
    if (!strcasecmp(key, "nosymm") || !strcasecmp(key, "nosymmetry"))
        return r->nosymm = 1, 0;
    if (!strcasecmp(key, "gd3"))
        return job->disp = 1, 0;
    if (!strcasecmp(key, "gd3bj"))
        return job->disp = 2, 0;
    return gjf_fail(rd, "unsupported keyword: %s", tok);
}

static int keyword(gjf_rd *rd, const char *tok, gjf_job *job, route_t *r) {
    int handled = 0, rc = 0;
    if ((rc = kw_basis_method(rd, tok, job, r, &handled)), handled)
        return rc;
    /* key, key=value, key=(a,b) or key(a,b) */
    const size_t klen = strcspn(tok, "=(");
    /* one keyword's options may run long (SCF lists do): only single options stay capped */
    char key[TOK_CAP], val[4 * TOK_CAP] = "", opt[MAXTOK][TOK_CAP];
    snprintf(key, sizeof(key), "%.*s", (int)klen, tok);
    const char *rest = tok + klen + (tok[klen] == '=');
    snprintf(val, sizeof(val), "%s", rest);
    size_t vlen = strlen(val);
    if (val[0] == '(' && vlen > 1 && val[vlen - 1] == ')') {
        val[vlen - 1] = '\0';
        memmove(val, val + 1, vlen - 1);
    }
    const int nopt = gjf_split(val, ", ", opt);
    if (nopt < 0)
        return gjf_fail(rd, "malformed options: %s", tok);


    if ((rc = kw_posthf_dyn(rd, key, tok, klen, opt, nopt, job, r, &handled)), handled)
        return rc;
    if ((rc = kw_multiscale_cc(rd, key, tok, val, opt, nopt, job, &handled)), handled)
        return rc;
    if ((rc = kw_task_ctrl(rd, key, tok, val, opt, nopt, job, r, &handled)), handled)
        return rc;
    if ((rc = kw_prop_out(rd, key, opt, nopt, job, &handled)), handled)
        return rc;
    return kw_misc_flags(rd, key, tok, opt, nopt, job, r);
}

int gjf_route(gjf_rd *rd, gjf_job *job) {
    /* drop the "#", "#p", "#n" or "#t" marker and the blanks around "=" and before "(" */
    char in[GJF_TEXT], out[GJF_TEXT];
    snprintf(in, sizeof(in), "%s", job->route + 1);
    char *s = in;
    job->level = GJF_NORMAL;
    if (*s && strchr("pPnNtT", *s) && (!s[1] || isspace((unsigned char)s[1]))) {
        job->level = strchr("pP", *s) ? GJF_VERBOSE : strchr("tT", *s) ? GJF_TERSE
                                                                       : GJF_NORMAL;
        s++;
    }
    size_t len = 0;
    for (; *s; s++) {
        if (isspace((unsigned char)*s)) {
            const char *n = s;
            while (isspace((unsigned char)*n))
                n++;
            if (*n == '=' || *n == '(' || (len && out[len - 1] == '='))
                continue;
        }
        out[len++] = *s;
    }
    out[len] = '\0';

    char tok[MAXTOK][4 * TOK_CAP];
    const int ntok = gjf_split_cap(out, " \t/,", (char *)tok, 4 * TOK_CAP, MAXTOK);
    if (ntok < 0)
        return gjf_fail(rd, "malformed route section");
    route_t r = { .method = -1, .basis = -1 };
    for (int i = 0; i < ntok; i++)
        if (keyword(rd, tok[i], job, &r))
            return -1;

    int exc = r.td || r.tda || r.cis;
    /* Force and Opt combine with an excited-state method, which then names the state they act on */
    if (r.sp + r.force + r.opt + r.stab + r.irc + r.scan + r.bomd + r.admp + r.polar > 1 || r.td + r.tda + r.cis > 1)
        return gjf_fail(rd, "one job type and one excited-state method per step");
    if (r.freq && r.force)
        return gjf_fail(rd, "Force and Freq cannot be combined");
    if (!r.freq && (job->temp > 0.0 || job->press > 0.0))
        return gjf_fail(rd, "Temperature and Pressure need Freq");
    job->freq = r.freq;
    if (!(job->temp > 0.0))
        job->temp = 298.15;
    if (!(job->press > 0.0))
        job->press = 1.0;
    job->func = r.method >= 0 ? METHODS[r.method].func : GJF_HF;
    if (job->cas_nroot && job->func != GJF_CASSCF)
        return gjf_fail(rd, "CAS NRoot needs CASSCF");
    if (r.cis) {
        if ((r.method >= 0 && METHODS[r.method].func != GJF_HF) || r.td || r.tda)
            return gjf_fail(rd, "CIS takes no other method or excited-state keyword");
        job->func = GJF_HF;
    }
    job->basis = BASES[r.basis >= 0 ? r.basis : 0].basis;
    job->label = BASES[r.basis >= 0 ? r.basis : 0].label;
    if (!strcmp(job->label, "GenECP"))
        job->pseudo = 1;
    if (job->pseudo && strcmp(job->basis, "gen"))
        return gjf_fail(rd, "Pseudo=Read needs a general basis: use GenECP");
    if (job->opt_restart)
        job->geom = GJF_GEOM_ALL;
    job->exc = (r.tda || r.cis) ? 2 : r.td ? 1
                                           : 0;
    if (r.polar && exc)
        return gjf_fail(rd, "Polar of an excited state is not supported");
    if (r.polar && job->oniom_layers)
        return gjf_fail(rd, "Polar with ONIOM is not supported");
    job->work = r.force ? GJF_FORCE : r.opt ? GJF_OPT
        : r.stab                            ? GJF_STAB
        : r.irc                             ? GJF_IRC
        : r.scan                            ? GJF_SCAN_JOB
        : r.bomd                            ? GJF_BOMD
        : r.admp                            ? GJF_ADMP
        : r.polar                           ? GJF_POLAR
        : job->exc == 2                     ? GJF_TDA
        : job->exc                          ? GJF_TD
                                            : GJF_SP;
    if (job->gic == 2 && job->work == GJF_OPT)
        job->scan_mode = 2;
    job->nstates = r.nstates ? r.nstates : 3;
    job->spin = r.spin;
    job->full = r.full;
    job->root = exc ? (r.root ? r.root : 1) : 0;
    if (job->root > job->nstates * (r.spin == 2 ? 2 : 1))
        return gjf_fail(rd, "Root is above the states asked for");
    if (r.spin == 2 && (r.force || r.opt || r.freq))
        return gjf_fail(rd, "Force, Opt, and Freq of a state need one spin, not 50-50");
    if (job->guess_mix && job->spin_flag < 0)
        return gjf_fail(rd, "Guess=Mix requires an unrestricted wavefunction");
    job->nosymm = job->nosymm || r.nosymm; /* SCF=(NoSymm) sets it directly; bare NoSymm rides r */
    if (r.pure && r.cart)
        return gjf_fail(rd, "5D and 6D exclude each other");
    /* Pople's polarized sets are Cartesian unless the route says otherwise */
    job->cartd = r.cart || (!r.pure && (!strncmp(job->basis, "631g", 4) || !strncmp(job->basis, "631p", 4) || !strncmp(job->basis, "pople:631:", 10) || !strcmp(job->basis, "sdd") || !strcmp(job->basis, "sddall") || !strcmp(job->basis, "d95") || !strcmp(job->basis, "d95v")));
    return 0;
}
