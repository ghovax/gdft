"""Tiered SCF stress suite separating fast local cases from heavy cluster cases."""

import argparse
import re
import subprocess
import sys
import time

CHEAP_CASES = [
    (
        "cr2_pbe_sto3g",
        "# pbepbe/sto-3g scf=maxcycle=128\n\ncr2\n\n0 1\nCr 0 0 0\nCr 0 0 1.68\n\n",
        64,
    ),
    (
        "cr2_b3lyp_sto3g",
        "# b3lyp/sto-3g scf=maxcycle=128\n\ncr2\n\n0 1\nCr 0 0 0\nCr 0 0 1.68\n\n",
        64,
    ),
    (
        "cr2_m062x_sto3g",
        "# m062x/sto-3g scf=maxcycle=128\n\ncr2\n\n0 1\nCr 0 0 0\nCr 0 0 1.68\n\n",
        64,
    ),
    (
        "feo_q_pbe_def2svp",
        "# pbepbe/def2-svp scf=maxcycle=128\n\nfeo\n\n0 5\nFe 0 0 0\nO 0 0 1.62\n\n",
        64,
    ),
    (
        "feo_q_b3lyp_def2svp",
        "# b3lyp/def2-svp scf=maxcycle=128\n\nfeo\n\n0 5\nFe 0 0 0\nO 0 0 1.62\n\n",
        64,
    ),
    (
        "feo_x2c_pbe_sto3g",
        "# pbepbe/sto-3g int=x2c scf=maxcycle=128\n\nfeo_x2c\n\n0 5\nFe 0 0 0\nO 0 0 1.62\n\n",
        64,
    ),
    (
        "feo_dkh_b3lyp_sto3g",
        "# b3lyp/sto-3g int=dkh2 scf=maxcycle=128\n\nfeo_dkh\n\n0 5\nFe 0 0 0\nO 0 0 1.62\n\n",
        64,
    ),
    (
        "feco5_pbe_sto3g",
        "# pbepbe/sto-3g scf=maxcycle=128\n\nfeco5\n\n0 1\nFe 0 0 0\nC 0 0 1.81\nO 0 0 2.95\nC 0 0 -1.81\nO 0 0 -2.95\nC 1.81 0 0\nO 2.95 0 0\nC -0.905 1.567 0\nO -1.475 2.555 0\nC -0.905 -1.567 0\nO -1.475 -2.555 0\n\n",
        64,
    ),
    (
        "feco5_wb97xd_sto3g",
        "# wb97xd/sto-3g scf=maxcycle=128\n\nfeco5\n\n0 1\nFe 0 0 0\nC 0 0 1.81\nO 0 0 2.95\nC 0 0 -1.81\nO 0 0 -2.95\nC 1.81 0 0\nO 2.95 0 0\nC -0.905 1.567 0\nO -1.475 2.555 0\nC -0.905 -1.567 0\nO -1.475 -2.555 0\n\n",
        64,
    ),
    (
        "fe2_m9_pbe_sto3g",
        "# pbepbe/sto-3g scf=maxcycle=128\n\nfe2\n\n0 9\nFe 0 0 0\nFe 0 0 2.02\n\n",
        64,
    ),
    (
        "cuh_pbe_def2svp",
        "# pbepbe/def2-svp scf=maxcycle=128\n\ncuh\n\n0 1\nCu 0 0 0\nH 0 0 1.46\n\n",
        64,
    ),
    (
        "mno4m_pbe_def2svp",
        "# pbepbe/def2-svp scf=maxcycle=128\n\nmno4m\n\n-1 1\nMn 0 0 0\nO 0.92 0.92 0.92\nO -0.92 -0.92 0.92\nO -0.92 0.92 -0.92\nO 0.92 -0.92 -0.92\n\n",
        64,
    ),
    (
        "mno4m_b3lyp_def2svp",
        "# b3lyp/def2-svp scf=maxcycle=128\n\nmno4m\n\n-1 1\nMn 0 0 0\nO 0.92 0.92 0.92\nO -0.92 -0.92 0.92\nO -0.92 0.92 -0.92\nO 0.92 -0.92 -0.92\n\n",
        64,
    ),
    (
        "ticl4_pbe_def2svp",
        "# pbepbe/def2-svp scf=maxcycle=128\n\nticl4\n\n0 1\nTi 0 0 0\nCl 1.25 1.25 1.25\nCl -1.25 -1.25 1.25\nCl -1.25 1.25 -1.25\nCl 1.25 -1.25 -1.25\n\n",
        64,
    ),
    (
        "zn_h2o4_pbe_sto3g",
        "# pbepbe/sto-3g scf=maxcycle=128\n\nznh2o4\n\n2 1\nZn 0 0 0\nO 1.15 1.15 1.15\nH 1.7 1.7 0.5\nH 1.7 0.5 1.7\nO -1.15 -1.15 1.15\nH -1.7 -1.7 0.5\nH -1.7 -0.5 1.7\nO -1.15 1.15 -1.15\nH -1.7 0.5 -1.7\nH -0.5 1.7 -1.7\nO 1.15 -1.15 -1.15\nH 0.5 -1.7 -1.7\nH 1.7 -1.7 -0.5\n\n",
        64,
    ),
    (
        "o3_b3lyp_def2svp",
        "# b3lyp/def2-svp scf=maxcycle=128\n\no3\n\n0 1\nO 0 0 0\nO 1.09 0.65 0\nO -1.09 0.65 0\n\n",
        64,
    ),
    (
        "o3_pbe_def2svp",
        "# pbepbe/def2-svp scf=maxcycle=128\n\no3\n\n0 1\nO 0 0 0\nO 1.09 0.65 0\nO -1.09 0.65 0\n\n",
        64,
    ),
    (
        "n2_str_pbe_def2svp",
        "# pbepbe/def2-svp scf=maxcycle=128\n\nn2str\n\n0 1\nN 0 0 0\nN 0 0 2.5\n\n",
        64,
    ),
    (
        "co_str_pbe_def2svp",
        "# pbepbe/def2-svp scf=maxcycle=128\n\ncostr\n\n0 1\nC 0 0 0\nO 0 0 2.2\n\n",
        64,
    ),
    (
        "ni_t_pbe_sto3g",
        "# pbepbe/sto-3g scf=maxcycle=128\n\nni_t\n\n0 3\nNi 0 0 0\n\n",
        90,
    ),
    (
        "fe_co_x2c_pbe",
        "# pbepbe/sto-3g int=x2c scf=maxcycle=128\n\nfeco\n\n0 3\nFe 0 0 0\nC 0 0 1.75\nO 0 0 2.90\n\n",
        64,
    ),
    (
        "gly_zwit_pcm_pbe",
        "# pbepbe/6-31g* scrf=(pcm,solvent=water) scf=maxcycle=128\n\ngly\n\n0 1\nN -1.35 0.05 0.0\nC -0.05 -0.65 0.0\nC 1.15 0.30 0.0\nO 1.05 1.55 0.0\nO 2.25 -0.30 0.0\nH -2.10 -0.65 0.0\nH -1.40 0.65 0.82\nH -1.40 0.65 -0.82\nH -0.05 -1.30 0.89\nH -0.05 -1.30 -0.89\n\n",
        64,
    ),
    (
        "p_benzyne_pbe_svp",
        "# pbepbe/def2-svp scf=maxcycle=128\n\npbenzyne\n\n0 1\nC 1.38 0 0\nC -1.38 0 0\nC 0.69 1.21 0\nC -0.69 1.21 0\nC 0.69 -1.21 0\nC -0.69 -1.21 0\nH 1.24 2.15 0\nH -1.24 2.15 0\nH 1.24 -2.15 0\nH -1.24 -2.15 0\n\n",
        64,
    ),
    (
        "no_rohf_sto3g",
        "# rohf/sto-3g scf=maxcycle=128\n\nno\n\n0 2\nN 0 0 0\nO 0 0 1.15\n\n",
        64,
    ),
    (
        "o2_rohf_def2svp",
        "# rohf/def2-svp scf=maxcycle=128\n\no2\n\n0 3\nO 0 0 0\nO 0 0 1.21\n\n",
        64,
    ),
    (
        "fe_h2o6_q_pbe_sto3g",
        "# pbepbe/sto-3g scf=maxcycle=128\n\nfeh2o6\n\n2 5\nFe 0 0 0\nO 2.1 0 0\nO -2.1 0 0\nO 0 2.1 0\nO 0 -2.1 0\nO 0 0 2.1\nO 0 0 -2.1\nH 2.65 0.76 0\nH 2.65 -0.76 0\nH -2.65 0.76 0\nH -2.65 -0.76 0\nH 0.76 2.65 0\nH -0.76 2.65 0\nH 0.76 -2.65 0\nH -0.76 -2.65 0\nH 0 0.76 2.65\nH 0 -0.76 2.65\nH 0 0.76 -2.65\nH 0 -0.76 -2.65\n\n",
        64,
    ),
    (
        "cu_nh3_4_pbe_sto3g",
        "# pbepbe/sto-3g scf=maxcycle=128\n\ncunh34\n\n2 2\nCu 0 0 0\nN 2.0 0 0\nN -2.0 0 0\nN 0 2.0 0\nN 0 -2.0 0\nH 2.4 0.8 0\nH 2.4 -0.4 0.7\nH 2.4 -0.4 -0.7\nH -2.4 0.8 0\nH -2.4 -0.4 0.7\nH -2.4 -0.4 -0.7\nH 0.8 2.4 0\nH -0.4 2.4 0.7\nH -0.4 2.4 -0.7\nH 0.8 -2.4 0\nH -0.4 -2.4 0.7\nH -0.4 -2.4 -0.7\n\n",
        64,
    ),
    (
        "crco6_pbe_sto3g",
        "# pbepbe/sto-3g scf=maxcycle=128\n\ncrco6\n\n0 1\nCr 0 0 0\nC 1.91 0 0\nO 3.05 0 0\nC -1.91 0 0\nO -3.05 0 0\nC 0 1.91 0\nO 0 3.05 0\nC 0 -1.91 0\nO 0 -3.05 0\nC 0 0 1.91\nO 0 0 3.05\nC 0 0 -1.91\nO 0 0 -3.05\n\n",
        64,
    ),
    (
        "vcl4_d_pbe_sto3g",
        "# pbepbe/sto-3g scf=maxcycle=128\n\nvcl4\n\n0 2\nV 0 0 0\nCl 1.23 1.23 1.23\nCl -1.23 -1.23 1.23\nCl -1.23 1.23 -1.23\nCl 1.23 -1.23 -1.23\n\n",
        64,
    ),
    (
        "cucl2_d_pbe_def2svp",
        "# pbepbe/def2-svp scf=maxcycle=128\n\ncucl2\n\n0 2\nCu 0 0 0\nCl 0 0 2.05\nCl 0 0 -2.05\n\n",
        64,
    ),
    (
        "nico4_pbe_sto3g",
        "# pbepbe/sto-3g scf=maxcycle=128\n\nnico4\n\n0 1\nNi 0 0 0\nC 1.05 1.05 1.05\nO 1.71 1.71 1.71\nC -1.05 -1.05 1.05\nO -1.71 -1.71 1.71\nC -1.05 1.05 -1.05\nO -1.71 1.71 -1.71\nC 1.05 -1.05 -1.05\nO 1.71 -1.71 -1.71\n\n",
        64,
    ),
    (
        "sf6_pbe_631gs",
        "# pbepbe/6-31g* scf=maxcycle=128\n\nsf6\n\n0 1\nS 0 0 0\nF 1.56 0 0\nF -1.56 0 0\nF 0 1.56 0\nF 0 -1.56 0\nF 0 0 1.56\nF 0 0 -1.56\n\n",
        64,
    ),
    (
        "so4_2m_pbe_631pgs",
        "# pbepbe/6-31+g* scf=maxcycle=128\n\nso4\n\n-2 1\nS 0 0 0\nO 0.86 0.86 0.86\nO -0.86 -0.86 0.86\nO -0.86 0.86 -0.86\nO 0.86 -0.86 -0.86\n\n",
        64,
    ),
    (
        "cbd_sq_pbe_def2svp",
        "# pbepbe/def2-svp scf=maxcycle=128\n\ncbd\n\n0 1\nC 0.72 0.72 0\nC -0.72 0.72 0\nC -0.72 -0.72 0\nC 0.72 -0.72 0\nH 1.48 1.48 0\nH -1.48 1.48 0\nH -1.48 -1.48 0\nH 1.48 -1.48 0\n\n",
        64,
    ),
    (
        "cbd_sq_b3lyp_def2svp",
        "# b3lyp/def2-svp scf=maxcycle=128\n\ncbd\n\n0 1\nC 0.72 0.72 0\nC -0.72 0.72 0\nC -0.72 -0.72 0\nC 0.72 -0.72 0\nH 1.48 1.48 0\nH -1.48 1.48 0\nH -1.48 -1.48 0\nH 1.48 -1.48 0\n\n",
        64,
    ),
    (
        "pentacene_pbe_sto3g",
        "# pbepbe/sto-3g scf=maxcycle=128\n\npentacene\n\n0 1\nC -6.10 0.71 0\nC -6.10 -0.71 0\nC -4.90 1.40 0\nC -4.90 -1.40 0\nC -3.66 0.72 0\nC -3.66 -0.72 0\nC -2.45 1.40 0\nC -2.45 -1.40 0\nC -1.22 0.72 0\nC -1.22 -0.72 0\nC 0.00 1.40 0\nC 0.00 -1.40 0\nC 1.22 0.72 0\nC 1.22 -0.72 0\nC 2.45 1.40 0\nC 2.45 -1.40 0\nC 3.66 0.72 0\nC 3.66 -0.72 0\nC 4.90 1.40 0\nC 4.90 -1.40 0\nC 6.10 0.71 0\nC 6.10 -0.71 0\nH -7.04 1.25 0\nH -7.04 -1.25 0\nH -4.90 2.49 0\nH -4.90 -2.49 0\nH -2.45 2.49 0\nH -2.45 -2.49 0\nH 0.00 2.49 0\nH 0.00 -2.49 0\nH 2.45 2.49 0\nH 2.45 -2.49 0\nH 4.90 2.49 0\nH 4.90 -2.49 0\nH 7.04 1.25 0\nH 7.04 -1.25 0\n\n",
        64,
    ),
    (
        "ferrocene_pbe_sto3g",
        "# pbepbe/sto-3g scf=maxcycle=128\n\nferrocene\n\n0 1\nFe 0 0 0\nC 1.21 0 1.66\nC 0.374 1.151 1.66\nC -0.979 0.711 1.66\nC -0.979 -0.711 1.66\nC 0.374 -1.151 1.66\nC 1.21 0 -1.66\nC 0.374 1.151 -1.66\nC -0.979 0.711 -1.66\nC -0.979 -0.711 -1.66\nC 0.374 -1.151 -1.66\nH 2.29 0 1.66\nH 0.708 2.18 1.66\nH -1.85 1.35 1.66\nH -1.85 -1.35 1.66\nH 0.708 -2.18 1.66\nH 2.29 0 -1.66\nH 0.708 2.18 -1.66\nH -1.85 1.35 -1.66\nH -1.85 -1.35 -1.66\nH 0.708 -2.18 -1.66\n\n",
        64,
    ),
    (
        "fe_s4_pbe_sto3g",
        "# pbepbe/sto-3g scf=maxcycle=128\n\nfes4\n\n-2 5\nFe 0 0 0\nS 1.33 1.33 1.33\nS -1.33 -1.33 1.33\nS -1.33 1.33 -1.33\nS 1.33 -1.33 -1.33\n\n",
        125,
    ),
    (
        "fe_s4_b3lyp_sto3g",
        "# b3lyp/sto-3g scf=maxcycle=128\n\nfes4\n\n-2 5\nFe 0 0 0\nS 1.33 1.33 1.33\nS -1.33 -1.33 1.33\nS -1.33 1.33 -1.33\nS 1.33 -1.33 -1.33\n\n",
        125,
    ),
    (
        "co_nh3_6_pbe_sto3g",
        "# pbepbe/sto-3g scf=maxcycle=128\n\nconh36\n\n3 1\nCo 0 0 0\nN 1.97 0 0\nN -1.97 0 0\nN 0 1.97 0\nN 0 -1.97 0\nN 0 0 1.97\nN 0 0 -1.97\nH 2.35 0.94 0\nH 2.35 -0.47 0.81\nH 2.35 -0.47 -0.81\nH -2.35 0.94 0\nH -2.35 -0.47 0.81\nH -2.35 -0.47 -0.81\nH 0.94 2.35 0\nH -0.47 2.35 0.81\nH -0.47 2.35 -0.81\nH 0.94 -2.35 0\nH -0.47 -2.35 0.81\nH -0.47 -2.35 -0.81\nH 0.94 0 2.35\nH -0.47 0.81 2.35\nH -0.47 -0.81 2.35\nH 0.94 0 -2.35\nH -0.47 0.81 -2.35\nH -0.47 -0.81 -2.35\n\n",
        64,
    ),
    (
        "clf3_pbe_631gs",
        "# pbepbe/6-31g* scf=maxcycle=128\n\nclf3\n\n0 1\nCl 0 0 0\nF 0 1.60 0\nF 1.69 -0.15 0\nF -1.69 -0.15 0\n\n",
        64,
    ),
    (
        "pf5_pbe_631gs",
        "# pbepbe/6-31g* scf=maxcycle=128\n\npf5\n\n0 1\nP 0 0 0\nF 0 0 1.58\nF 0 0 -1.58\nF 1.53 0 0\nF -0.765 1.325 0\nF -0.765 -1.325 0\n\n",
        64,
    ),
    (
        "vo2_p_pbe_sto3g",
        "# pbepbe/sto-3g scf=maxcycle=128\n\nvo2p\n\n1 1\nV 0 0 0\nO 0.85 0 1.30\nO -0.85 0 1.30\n\n",
        64,
    ),
    (
        "cro4_2m_pbe_sto3g",
        "# pbepbe/sto-3g scf=maxcycle=128\n\ncro4\n\n-2 1\nCr 0 0 0\nO 0.96 0.96 0.96\nO -0.96 -0.96 0.96\nO -0.96 0.96 -0.96\nO 0.96 -0.96 -0.96\n\n",
        64,
    ),
    (
        "fecn6_3m_pbe_sto3g",
        "# pbepbe/sto-3g scf=maxcycle=128\n\nfecn6\n\n-3 2\nFe 0 0 0\nC 1.93 0 0\nN 3.09 0 0\nC -1.93 0 0\nN -3.09 0 0\nC 0 1.93 0\nN 0 3.09 0\nC 0 -1.93 0\nN 0 -3.09 0\nC 0 0 1.93\nN 0 0 3.09\nC 0 0 -1.93\nN 0 0 -3.09\n\n",
        64,
    ),
    (
        "nicn4_2m_pbe_sto3g",
        "# pbepbe/sto-3g scf=maxcycle=128\n\nnicn4\n\n-2 1\nNi 0 0 0\nC 1.86 0 0\nN 3.02 0 0\nC -1.86 0 0\nN -3.02 0 0\nC 0 1.86 0\nN 0 3.02 0\nC 0 -1.86 0\nN 0 -3.02 0\n\n",
        64,
    ),
    (
        "br2_x2c_pbe_def2svp",
        "# pbepbe/def2-svp int=x2c scf=maxcycle=128\n\nbr2\n\n0 1\nBr 0 0 0\nBr 0 0 2.28\n\n",
        64,
    ),
    (
        "beh2_str_pbe_def2svp",
        "# pbepbe/def2-svp scf=maxcycle=128\n\nbeh2\n\n0 1\nBe 0 0 0\nH 0 0 2.50\nH 0 0 -2.50\n\n",
        64,
    ),
    (
        "c2h4_tw_b3lyp_svp",
        "# b3lyp/def2-svp scf=maxcycle=128\n\nc2h4tw\n\n0 1\nC 0 0 0.72\nC 0 0 -0.72\nH 0.93 0 1.28\nH -0.93 0 1.28\nH 0 0.93 -1.28\nH 0 -0.93 -1.28\n\n",
        64,
    ),
    (
        "li2_str_pbe_def2svp",
        "# pbepbe/def2-svp scf=maxcycle=128\n\nli2\n\n0 1\nLi 0 0 0\nLi 0 0 4.50\n\n",
        64,
    ),
    (
        "mno4m_pbe0_def2svp",
        "# pbe1pbe/def2-svp scf=maxcycle=128\n\nmno4m\n\n-1 1\nMn 0 0 0\nO 0.92 0.92 0.92\nO -0.92 -0.92 0.92\nO -0.92 0.92 -0.92\nO 0.92 -0.92 -0.92\n\n",
        64,
    ),
    (
        "py_no_pbe_631gs",
        "# pbepbe/6-31g* scf=maxcycle=128\n\npyno\n\n0 1\nN 0 0 1.38\nO 0 0 2.66\nC 1.19 0 0.70\nC -1.19 0 0.70\nC 1.20 0 -0.69\nC -1.20 0 -0.69\nC 0 0 -1.39\nH 2.11 0 1.27\nH -2.11 0 1.27\nH 2.15 0 -1.22\nH -2.15 0 -1.22\nH 0 0 -2.47\n\n",
        64,
    ),
]

HEAVY_CASES = [
    ("mof5_node_sp_pbe", 65),
    ("fe_porphyrin_sp_pbe", 65),
    ("fe_porphyrin_sp_x2c", 65),
    ("zn_acac2_sp_pbe", 65),
    ("fe_coronene_pbe", 65),
    ("glycyl_limonene_o2ppo2_sp_pbe", 65),
    ("glycyl_limonene_o2ppo2_sp_b3lyp", 65),
    ("coronene_dimer_pbe_gd3bj", 65),
]


def run_cheap(g16_bin: str) -> int:
    from pathlib import Path

    common_dir = str(Path(__file__).resolve().parents[2] / "common")
    if common_dir not in sys.path:
        sys.path.insert(0, common_dir)
    from df_report import render_table

    fails = 0
    rows = []
    for name, gjf, limit in CHEAP_CASES:
        t0 = time.time()
        r = subprocess.run(
            [g16_bin], check=False, input=gjf, text=True, capture_output=True
        )
        dt = time.time() - t0
        m = re.search(
            r"SCF Done:\s+E\([^)]+\)\s*=\s*([-\d.]+)\s+A\.U\. after\s+(\d+)\s+cycles",
            r.stdout,
        )
        if r.returncode == 0 and m and int(m.group(2)) <= limit:
            rows.append(
                {
                    "case": name,
                    "status": "OK",
                    "energy": f"{float(m.group(1)):.8f}",
                    "iter": f"{int(m.group(2))}/{limit}",
                    "time_s": f"{dt:.2f}",
                }
            )
        else:
            fails += 1
            it = int(m.group(2)) if m else -1
            rows.append(
                {
                    "case": name,
                    "status": f"FAIL (rc={r.returncode})",
                    "energy": "",
                    "iter": f"{it}/{limit}",
                    "time_s": f"{dt:.2f}",
                }
            )
    print(
        render_table(
            rows, ["case", "status", "energy", "iter", "time_s"], title="SCF STRESS"
        )
    )
    return fails


def run_heavy(test_mol_bin: str, threads: int) -> int:
    fails = 0
    for name, limit in HEAVY_CASES:
        r = subprocess.run(
            [test_mol_bin, "--threads", str(threads), "--only", name],
            check=False,
            text=True,
        )
        if r.returncode != 0:
            fails += 1
    return fails


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=["cheap", "heavy", "all"], default="cheap")
    ap.add_argument("--g16", default="./build/g16")
    ap.add_argument("--test-mol", default="./build/test_mol")
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()
    fails = 0
    if args.tier in ("cheap", "all"):
        fails += run_cheap(args.g16)
    if args.tier in ("heavy", "all"):
        fails += run_heavy(args.test_mol, args.threads)
    return 1 if fails else 0


import pytest as _pytest


@_pytest.mark.slow
def test_scf_stress_cheap(g16_bin: str) -> None:
    ok, total = run_cheap(g16_bin)
    assert ok == total, f"SCF stress: {ok}/{total} passed"


if __name__ == "__main__":
    sys.exit(main())
