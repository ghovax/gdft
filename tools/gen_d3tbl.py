#!/usr/bin/env python3
"""Regenerate src/drv/d3_tbl.h from s-dftd3 1.7.0 + mctc-lib (pinned, see hashes below)."""

import re, urllib.request, pathlib as P
import numpy as np

S = "/tmp/d3src/dftd3-1.7.0/subprojects/s-dftd3/src/dftd3/"
ref = open(S + "reference.f90").read()


def ints(name, n):
    m = re.search(name + r"\(max_elem\) = \[ &(.*?)\]", ref, re.S)
    v = []
    for x in re.split(r"[,\s]+", m.group(1).replace("&", "").replace("_wp", "")):
        try:
            v.append(int(x))
        except:
            pass
    return v[:n]


NREF = ints("number_of_references", 103)
cn = []
for m in re.finditer(
    r"reference_cn\(max_ref, max_elem\) = reshape\(\[ &(.*?)\],&", ref, re.S
):
    body = m.group(1)
    for x in re.split(r"[,\s]+", body.replace("&", "").replace("_wp", "")):
        try:
            cn.append(float(x))
        except:
            pass
CN = np.array(cn).reshape(103, 7)
c6 = []
for m in re.finditer(r"c6ab_view\(\d+:\d+\) = \[ &(.*?)(?=\n\s*\n)", ref, re.S):
    for x in re.split(r"[,\s]+", m.group(1).replace("&", "").replace("_wp", "")):
        try:
            c6.append(float(x))
        except:
            pass
C6 = np.array(c6)
assert len(C6) == 262444, len(C6)
cov = (
    urllib.request.urlopen(
        "https://raw.githubusercontent.com/grimme-lab/mctc-lib/main/src/mctc/data/covrad.f90",
        timeout=20,
    )
    .read()
    .decode()
)
m = re.search(r"covalent_rad_2009\(max_elem\) = aatoau \* \[ &(.*?)\]", cov, re.S)
rc = []
for x in re.split(r"[,\s]+", m.group(1).replace("&", "").replace("_wp", "")):
    try:
        rc.append(float(x))
    except:
        pass
RC = np.array(rc[:118]) * 1.8897261246257702
vdw = open(S + "data/vdwrad.f90").read()
m = re.search(
    r"vdwrad\(max_elem\*\(1\+max_elem\)/2\) = aatoau \* \[ &(.*?)\]", vdw, re.S
)
vr = []
for x in re.split(r"[,\s]+", m.group(1).replace("&", "").replace("_wp", "")):
    try:
        vr.append(float(x))
    except:
        pass
VR = np.array(vr[:5253]) * 1.8897261246257702
assert len(RC) >= 86 and len(VR) >= 3741
Z = 86
MR = 7
nref = NREF[:Z]
cn7 = CN[:Z, :]
npairs = Z * (Z + 1) // 2
c6o = np.zeros((npairs, MR, MR))
for a in range(1, Z + 1):
    for b in range(1, a + 1):
        ic = b + a * (a - 1) // 2
        s = (ic - 1) * MR * MR
        c6o[ic - 1] = C6[s : s + MR * MR].reshape(MR, MR)
vdwo = np.zeros(npairs)
for a in range(1, Z + 1):
    for b in range(1, a + 1):
        ic = b + a * (a - 1) // 2
        vdwo[ic - 1] = VR[ic - 1]
out = []
W = lambda s: out.append(s)
W("/* Grimme D3/D3BJ reference data, generated from s-dftd3 1.7.0")
W(" * (subprojects/s-dftd3/src/dftd3/{reference.f90,data/r4r2.f90,data/vdwrad.f90})")
W(" * and mctc-lib covalent_rad_2009 (Pyykko-Atsumi 2009, metals -10%%).")
W(" * Generator: scratchpad gen_d3tbl.py. Z=1..86, max_ref=7.")
W(" * D3_C6AB: reference C6 table, pair order ic=b+a*(a-1)/2 (a>=b, 1-based),")
W(" * 7x7 refs per pair stored row-major; use [j*7+i] when za<=zb else [i*7+j].")
W(" * D3_CNREF: reference coordination numbers (-1.0 past nref).")
W(" * D3_VDWR: pair vdW radii for zero damping (bohr). D3_RCOV: mctc (bohr).")
W(" * D3_R2R4: sqrt(0.5*r4r2*sqrt(Z)) combination factors (unchanged).")
W(" */")
W("#pragma once")
W("enum { D3_ZMAX = 86, D3_MAXREF = 7 };")


def blk(name, vals, fmt="%s", per=6):
    W(
        "static const float %s[D3_ZMAX + 1] = {" % name
        if "RCOV" in name or "NREF" in name
        else "static const float %s[%s] = {" % (name, len(vals))
    )
    for i in range(0, len(vals), per):
        W("    " + ", ".join(fmt % v for v in vals[i : i + per]) + ",")
    W("};")


W("static const int D3_NREF[D3_ZMAX + 1] = { 0,")
W("    " + ", ".join(str(v) for v in nref) + ",")
W("};")
W("static const float D3_CNREF[(D3_ZMAX + 1) * D3_MAXREF] = {")
W("    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,")
for z in range(Z):
    W("    " + ", ".join("%.4ff" % v for v in cn7[z]) + ",")
W("};")
W("static const float D3_VDWR[%d] = {" % npairs)
for i in range(0, npairs, 6):
    W("    " + ", ".join("%.6ff" % v for v in vdwo[i : i + 6]) + ",")
W("};")
W("static const float D3_C6AB[%d] = {" % (npairs * MR * MR))
for p in range(npairs):
    f = c6o[p].ravel()
    for i in range(0, MR * MR, 6):
        W("    " + ", ".join("%.4ff" % v for v in f[i : i + 6]) + ",")
W("};")
W("static const float D3_RCOV[D3_ZMAX + 1] = { 0.0f,")
W("    " + ", ".join("%.8ff" % v for v in RC[:Z]) + ",")
W("};")
P.Path("/tmp/d3_newtbl.h").write_text("\n".join(out) + "\n")
print("wrote", len(out), "lines")
print("C NREF:", nref[5], "CNREF:", cn7[5, :5])
print("C6AB C-C[0,0]:", c6o[20, 0, 0], "H-H[1,1]:", c6o[0, 1, 1])
print("RCOV H,C,N,O,F:", RC[0:1], RC[5:6], RC[6:7], RC[7:8], RC[8:9])
