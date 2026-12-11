"""Curated array of molecules ordered from simple to complex across chemical space."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

_TIER_RANK = {"tiny": 0, "small": 1, "medium": 2, "large": 3}


@dataclass(frozen=True)
class MoleculeSpec:
    """Specification for a benchmark or verification molecule."""

    name: str
    atoms: str
    charge: int = 0
    spin: int = 0
    basis: str = "def2-svp"
    tier: str = "small"
    tags: frozenset[str] = frozenset()
    description: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def natm(self) -> int:
        return sum(1 for ln in self.atoms.strip().splitlines() if ln.strip())

    @property
    def heavy_atoms(self) -> int:
        count = 0
        for ln in self.atoms.strip().splitlines():
            parts = ln.strip().split()
            if parts and parts[0].upper() not in {"H", "1"}:
                count += 1
        return count

    @property
    def complexity(self) -> int:
        tier_base = _TIER_RANK.get(self.tier, 2) * 100
        return tier_base + self.heavy_atoms * 4 + self.natm


def _fmt_xyz(atoms: list[tuple[str, float, float, float]]) -> str:
    return "\n".join(f"{s:2s} {x:10.5f} {y:10.5f} {z:10.5f}" for s, x, y, z in atoms)


_GCN_PTCL_2L_RAW: tuple[tuple[str, int, float, float, float], ...] = (
    ("C", -1, -1.082062, 6.663735, -0.238759),
    ("C", -1, -1.958268, 4.551117, -0.230532),
    ("C", -1, -2.701257, 2.394564, -0.247541),
    ("C", -1, 0.417802, 4.937080, -0.238145),
    ("C", -1, -0.436245, 2.687222, -0.241264),
    ("C", -1, -3.611132, -0.004255, -0.251584),
    ("C", -1, -2.443770, 0.920576, 3.006915),
    ("C", -1, 1.803427, 3.128440, -0.260833),
    ("C", -1, -4.484774, -2.108919, -0.237917),
    ("C", -1, -0.197667, 1.352096, 2.999894),
    ("C", -1, -5.230252, -4.271149, -0.250931),
    ("C", -1, -2.110459, -1.724168, -0.245555),
    ("C", -1, -1.050113, -0.892299, 2.997386),
    ("C", -1, 2.068812, 1.654387, 2.992535),
    ("C", -1, 1.320692, -0.507493, 2.989837),
    ("C", -1, -2.962502, -3.973720, -0.248103),
    ("C", -1, 3.431079, 1.134031, -0.275169),
    ("C", -1, 0.447115, -2.620216, 2.987763),
    ("C", -1, -0.724136, -3.538839, -0.269282),
    ("C", -1, 2.547543, -0.966535, -0.261328),
    ("C", -1, 1.800808, -3.129164, -0.273395),
    ("C", -1, 4.922340, -0.580870, -0.267956),
    ("C", -1, 4.068541, -2.831635, -0.270566),
    ("C", -1, 6.313781, -2.395989, -0.287813),
    ("N", -1, -2.150540, 5.866633, -0.233822),
    ("N", -1, -2.974706, 3.694091, -0.236939),
    ("N", -1, 0.183780, 6.245801, -0.241279),
    ("N", -1, -3.844734, 1.457525, -0.242040),
    ("N", -1, -0.658798, 4.058138, -0.231058),
    ("N", -1, 1.653191, 4.445827, -0.252911),
    ("N", 0, -1.467133, 1.872536, -0.256176),
    ("N", -1, -4.677037, -0.793425, -0.242175),
    ("N", -1, -1.447516, 1.807092, 3.005512),
    ("N", 0, 0.801402, 2.241710, -0.259836),
    ("N", -1, -5.501229, -2.965954, -0.243631),
    ("N", -1, 0.841717, 2.178850, 2.998206),
    ("N", 0, -2.363003, -0.431437, -0.248650),
    ("N", -1, -2.286232, -0.403853, 3.003099),
    ("N", -1, 0.024029, -0.015492, 2.995770),
    ("N", -1, -3.185281, -2.601930, -0.239318),
    ("N", -1, 3.186263, 2.599547, -0.263427),
    ("N", -1, -0.817857, -2.201670, 2.993323),
    ("N", 0, -0.902937, -2.196162, -0.269236),
    ("N", -1, 2.338308, 0.348518, 2.988264),
    ("N", -1, -4.005697, -4.797954, -0.253652),
    ("N", 0, 2.380442, 0.340081, -0.269090),
    ("N", -1, 1.514577, -1.822802, 2.985870),
    ("N", -1, -1.712109, -4.425400, -0.261768),
    ("N", 0, 1.550180, -1.796155, -0.277000),
    ("N", -1, 4.688302, 0.727814, -0.274383),
    ("N", -1, 0.659791, -4.060215, -0.273436),
    ("N", -1, 3.845716, -1.459870, -0.260883),
    ("N", -1, 6.157752, -1.072129, -0.280880),
    ("N", -1, 3.025354, -3.655856, -0.276123),
    ("N", -1, 5.318936, -3.283307, -0.283443),
    ("H", -1, -1.256293, 7.736318, -0.241897),
    ("H", -1, -3.459244, 1.305663, 3.005205),
    ("H", -1, -4.788263, 1.815477, -0.267211),
    ("H", -1, 2.909960, 2.340344, 2.984737),
    ("H", -1, -6.072035, -4.958303, -0.256026),
    ("H", -1, 3.967831, 3.237725, -0.295458),
    ("H", -1, 0.621292, -3.692714, 2.978027),
    ("H", -1, 0.821448, -5.056129, -0.304033),
    ("H", -1, 7.329730, -2.781382, -0.298838),
    ("Pt", 0, 0.035031, -0.212096, -0.319981),
    ("Cl", 0, 0.035031, -0.212096, -2.599981),
)
_GCN_2L_FROZEN: tuple[int, ...] = tuple(
    i for i, row in enumerate(_GCN_PTCL_2L_RAW) if row[1] == -1
)
_GCN_1L_RAW: tuple[tuple[str, int, float, float, float], ...] = tuple(
    row for row in _GCN_PTCL_2L_RAW if row[4] < 1.0
)
_GCN_1L_FROZEN: tuple[int, ...] = tuple(
    i for i, row in enumerate(_GCN_1L_RAW) if row[1] == -1
)
_GCN_PT_POS: tuple[float, float, float] = (0.035031, -0.212096, -0.319981)
_GCN_CL_POS: tuple[float, float, float] = (0.035031, -0.212096, -2.599981)


def _fmt_gcn(rows: tuple[tuple[str, int, float, float, float], ...]) -> str:
    return "\n".join(
        f"{sym:2s} {x:11.6f} {y:11.6f} {z:11.6f}" for sym, _, x, y, z in rows
    )


_GCN_HEP_RAW: tuple[tuple[str, float, float, float], ...] = tuple(
    (sym, x, y, z - 3.0) for sym, _, x, y, z in _GCN_PTCL_2L_RAW if z > 1.0
)
_GCN_HEP_M_POS: tuple[float, float, float] = (-0.369883, 3.743835, 0.000000)
_GCN_HEP_OUT: tuple[float, float, float] = (-0.037748, 0.999287, 0.000000)


def _build_gcn_hep_site(
    metal: str,
    adsorbate: tuple[tuple[str, float, float, float], ...] = (),
) -> str:
    """Compact 16-atom heptazine (tri-s-triazine) N,N-bay pocket coordinated to metal + adsorbate."""
    base = list(_GCN_HEP_RAW)
    base.append((metal, *_GCN_HEP_M_POS))
    base.extend(adsorbate)
    return "\n".join(f"{s:2s} {x:11.6f} {y:11.6f} {z:11.6f}" for s, x, y, z in base)


def _build_ni_n4_porphine() -> str:
    """Square-planar Ni-N4 porphyrinoid single-atom catalyst model."""
    rows: list[tuple[str, float, float, float]] = [
        ("Ni", 0.000000, 0.000000, 0.020000),
        ("N", 2.050000, 0.000000, 0.000000),
        ("N", -2.050000, 0.000000, 0.000000),
        ("N", 0.000000, 2.050000, 0.000000),
        ("N", 0.000000, -2.050000, 0.000000),
        ("C", 2.860000, 1.090000, 0.000000),
        ("C", 2.860000, -1.090000, 0.000000),
        ("C", -2.860000, 1.090000, 0.000000),
        ("C", -2.860000, -1.090000, 0.000000),
        ("C", 1.090000, 2.860000, 0.000000),
        ("C", -1.090000, 2.860000, 0.000000),
        ("C", 1.090000, -2.860000, 0.000000),
        ("C", -1.090000, -2.860000, 0.000000),
        ("C", 4.210000, 0.680000, 0.000000),
        ("C", 4.210000, -0.680000, 0.000000),
        ("C", -4.210000, 0.680000, 0.000000),
        ("C", -4.210000, -0.680000, 0.000000),
        ("C", 0.680000, 4.210000, 0.000000),
        ("C", -0.680000, 4.210000, 0.000000),
        ("C", 0.680000, -4.210000, 0.000000),
        ("C", -0.680000, -4.210000, 0.000000),
        ("C", 2.420000, 2.420000, 0.000000),
        ("C", -2.420000, 2.420000, 0.000000),
        ("C", 2.420000, -2.420000, 0.000000),
        ("C", -2.420000, -2.420000, 0.000000),
        ("H", 5.050000, 1.360000, 0.000000),
        ("H", 5.050000, -1.360000, 0.000000),
        ("H", -5.050000, 1.360000, 0.000000),
        ("H", -5.050000, -1.360000, 0.000000),
        ("H", 1.360000, 5.050000, 0.000000),
        ("H", -1.360000, 5.050000, 0.000000),
        ("H", 1.360000, -5.050000, 0.000000),
        ("H", -1.360000, -5.050000, 0.000000),
        ("H", 3.180000, 3.180000, 0.000000),
        ("H", -3.180000, 3.180000, 0.000000),
        ("H", 3.180000, -3.180000, 0.000000),
        ("H", -3.180000, -3.180000, 0.000000),
    ]
    return "\n".join(f"{s:2s} {x:11.6f} {y:11.6f} {z:11.6f}" for s, x, y, z in rows)


def _build_c70() -> str:
    """Deterministic D5h C70 fullerene cage built from 5-fold ring layers."""
    upper = (
        (3.4644, 1.4288, 23.15),
        (3.4644, 1.4288, 71.22),
        (3.0098, 2.6498, 33.88),
        (3.0098, 2.6498, 60.47),
        (2.3990, 3.4051, 11.17),
        (1.2217, 4.1333, 11.17),
    )
    eq = ((3.4644, 0.0, 23.15), (3.4644, 0.0, 71.22))
    out: list[tuple[str, float, float, float]] = []
    for rad, z, a0 in upper:
        for k in range(5):
            th = math.radians(a0 + 72.0 * k)
            x, y = rad * math.cos(th), rad * math.sin(th)
            out.append(("C", x, y, z))
            out.append(("C", x, y, -z))
    for rad, _, a0 in eq:
        for k in range(5):
            th = math.radians(a0 + 72.0 * k)
            out.append(("C", rad * math.cos(th), rad * math.sin(th), 0.0))
    return _fmt_xyz(out)


def _build_pd_pph3_2_cl2() -> str:
    """Deterministic trans-square-planar Pd(PPh3)2Cl2 organometallic catalyst."""
    out: list[tuple[str, float, float, float]] = [
        ("Pd", 0.0, 0.0, 0.0),
        ("Cl", 0.0, 2.31, 0.0),
        ("Cl", 0.0, -2.31, 0.0),
    ]
    rc, rh = 1.395, 1.085
    for sgn in (1.0, -1.0):
        px = sgn * 2.34
        out.append(("P", px, 0.0, 0.0))
        for k in range(3):
            az = k * 2.0 * math.pi / 3.0 + (0.35 if sgn > 0 else 0.85)
            ux, uy, uz = sgn * 0.52, 0.854 * math.cos(az), 0.854 * math.sin(az)
            un = math.sqrt(ux * ux + uy * uy + uz * uz)
            ux, uy, uz = ux / un, uy / un, uz / un
            t1x, t1y, t1z = 0.0, -math.sin(az), math.cos(az)
            t2x = uy * t1z - uz * t1y
            t2y = uz * t1x - ux * t1z
            t2z = ux * t1y - uy * t1x
            t2n = math.sqrt(t2x * t2x + t2y * t2y + t2z * t2z)
            t2x, t2y, t2z = t2x / t2n, t2y / t2n, t2z / t2n
            c75, s75 = math.cos(0.75), math.sin(0.75)
            vx, vy, vz = (
                c75 * t1x + s75 * t2x,
                c75 * t1y + s75 * t2y,
                c75 * t1z + s75 * t2z,
            )
            cx, cy, cz = px + (1.83 + rc) * ux, (1.83 + rc) * uy, (1.83 + rc) * uz
            for m in range(6):
                th = math.pi + m * math.pi / 3.0
                ct, st = math.cos(th), math.sin(th)
                out.append(
                    (
                        "C",
                        cx + rc * (ct * ux + st * vx),
                        cy + rc * (ct * uy + st * vy),
                        cz + rc * (ct * uz + st * vz),
                    )
                )
                if m > 0:
                    out.append(
                        (
                            "H",
                            cx + (rc + rh) * (ct * ux + st * vx),
                            cy + (rc + rh) * (ct * uy + st * vy),
                            cz + (rc + rh) * (ct * uz + st * vz),
                        )
                    )
    return _fmt_xyz(out)


def _build_squalene() -> str:
    """Deterministic all-trans squalene triterpene (C30H50, 80 atoms)."""
    n_bb = 24
    rcc = 1.48
    th = math.radians(59.0)
    dx, dz = rcc * math.sin(th), rcc * math.cos(th)
    me_idx = {1, 5, 9, 14, 18, 22}
    ch_idx = {2, 6, 10, 13, 17, 21}
    out: list[tuple[str, float, float, float]] = []
    for i in range(n_bb):
        x = i * dx
        s = 1.0 if i % 2 == 0 else -1.0
        z = 0.5 * dz * s
        out.append(("C", x, 0.0, z))
        if i in (0, n_bb - 1):
            out.append(("H", x, 0.89, z + s * 0.63))
            out.append(("H", x, -0.89, z + s * 0.63))
            out.append(("H", x + (-0.95 if i == 0 else 0.95), 0.0, z - s * 0.54))
        elif i in me_idx:
            cz = z + s * 1.51
            out.append(("C", x, 0.0, cz))
            for j in range(3):
                a = j * 2.0 * math.pi / 3.0
                out.append(
                    ("H", x + 1.02 * math.cos(a), 1.02 * math.sin(a), cz + s * 0.38)
                )
        elif i in ch_idx:
            out.append(("H", x, 0.0, z + s * 1.085))
        else:
            out.append(("H", x, 0.89, z + s * 0.63))
            out.append(("H", x, -0.89, z + s * 0.63))
    return _fmt_xyz(out)


def _build_heme_im() -> str:
    """Deterministic low-spin Fe(II)-etioporphyrin with axial imidazole (82 atoms)."""
    out: list[tuple[str, float, float, float]] = [("Fe", 0.0, 0.0, 0.0)]
    for k in range(4):
        ang = k * math.pi / 2.0
        ca, sa = math.cos(ang), math.sin(ang)

        def _rot(
            x: float, y: float, z: float = 0.0, *, c: float = ca, s: float = sa
        ) -> tuple[float, float, float]:
            return (x * c - y * s, x * s + y * c, z)

        out.append(("N", *_rot(2.01, 0.0)))
        out.append(("C", *_rot(2.85, 1.10)))
        out.append(("C", *_rot(2.85, -1.10)))
        out.append(("C", *_rot(4.21, 0.68)))
        out.append(("C", *_rot(4.21, -0.68)))
        ma = ang + math.pi / 4.0
        out.append(("C", 3.44 * math.cos(ma), 3.44 * math.sin(ma), 0.0))
        out.append(("H", 4.52 * math.cos(ma), 4.52 * math.sin(ma), 0.0))
        mx, my, mz = _rot(5.48, 1.48)
        out.append(("C", mx, my, mz))
        mn = math.hypot(mx, my)
        ux, uy = mx / mn, my / mn
        w1x, w1y = -uy, ux
        for j in range(3):
            a = j * 2.0 * math.pi / 3.0
            out.append(
                (
                    "H",
                    mx + 1.09 * (0.35 * ux + 0.94 * math.cos(a) * w1x),
                    my + 1.09 * (0.35 * uy + 0.94 * math.cos(a) * w1y),
                    mz + 1.09 * (0.94 * math.sin(a)),
                )
            )
        ex, ey, ez = _rot(5.48, -1.48)
        out.append(("C", ex, ey, ez))
        en = math.hypot(ex, ey)
        uex, uey = ex / en, ey / en
        we1x, we1y = -uey, uex
        sz = 1.0 if k % 2 == 0 else -1.0
        e2x = ex + 1.53 * 0.50 * uex
        e2y = ey + 1.53 * 0.50 * uey
        e2z = ez + 1.53 * 0.866 * sz
        out.append(("C", e2x, e2y, e2z))
        for sh in (-1.0, 1.0):
            out.append(
                (
                    "H",
                    ex + 1.09 * (0.30 * uex + 0.82 * sh * we1x),
                    ey + 1.09 * (0.30 * uey + 0.82 * sh * we1y),
                    ez - 1.09 * 0.48 * sz,
                )
            )
        dx, dy, dz = e2x - ex, e2y - ey, e2z - ez
        dn = math.sqrt(dx * dx + dy * dy + dz * dz)
        dx, dy, dz = dx / dn, dy / dn, dz / dn
        w2x = -dz * we1y
        w2y = dz * we1x
        w2z = dx * we1y - dy * we1x
        w2n = math.sqrt(w2x * w2x + w2y * w2y + w2z * w2z)
        w2x, w2y, w2z = w2x / w2n, w2y / w2n, w2z / w2n
        for j in range(3):
            a = j * 2.0 * math.pi / 3.0 + 0.4
            cj, sj = math.cos(a), math.sin(a)
            out.append(
                (
                    "H",
                    e2x + 1.09 * (0.35 * dx + 0.94 * (cj * we1x + sj * w2x)),
                    e2y + 1.09 * (0.35 * dy + 0.94 * (cj * we1y + sj * w2y)),
                    e2z + 1.09 * (0.35 * dz + 0.94 * (sj * w2z)),
                )
            )
    out.extend(
        [
            ("N", 0.0, 0.0, 2.05),
            ("C", 1.10, 0.0, 2.78),
            ("N", 0.68, 0.0, 4.04),
            ("C", -0.68, 0.0, 4.04),
            ("C", -1.10, 0.0, 2.78),
            ("H", 2.12, 0.0, 2.42),
            ("H", 1.32, 0.0, 4.82),
            ("H", -1.38, 0.0, 4.86),
            ("H", -2.12, 0.0, 2.42),
        ]
    )
    return _fmt_xyz(out)


def _build_water_cluster(n_mol: int) -> str:
    """Deterministic 3D water droplet ordered radially from center for clean QM/MM cores."""
    spacing = 3.05
    rad = math.ceil((n_mol ** (1.0 / 3.0)) / 2.0) + 2
    pts = [
        (i * i + j * j + k * k, i, j, k)
        for i in range(-rad, rad + 1)
        for j in range(-rad, rad + 1)
        for k in range(-rad, rad + 1)
    ]
    pts.sort()
    oh = 0.9572
    half = math.radians(104.52 / 2.0)
    dx, dy = oh * math.cos(half), oh * math.sin(half)
    out: list[tuple[str, float, float, float]] = []
    for _, i, j, k in pts[:n_mol]:
        ox, oy, oz = i * spacing, j * spacing, k * spacing
        th = 0.7 * (i + 2 * j + 3 * k)
        ph = 0.5 * (i - j + 2 * k)
        ux = math.cos(th) * math.cos(ph)
        uy = math.sin(th) * math.cos(ph)
        uz = math.sin(ph)
        vx, vy = -math.sin(th), math.cos(th)
        out.append(("O", ox, oy, oz))
        out.append(("H", ox + dx * ux + dy * vx, oy + dx * uy + dy * vy, oz + dx * uz))
        out.append(("H", ox + dx * ux - dy * vx, oy + dx * uy - dy * vy, oz + dx * uz))
    return _fmt_xyz(out)


def _nerf_pos(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    c: tuple[float, float, float],
    bond: float,
    ang_deg: float,
    dih_deg: float,
) -> tuple[float, float, float]:
    """Place atom D using standard NeRF internal coordinates (bond, angle, dihedral)."""
    bcx, bcy, bcz = c[0] - b[0], c[1] - b[1], c[2] - b[2]
    bcn = math.sqrt(bcx * bcx + bcy * bcy + bcz * bcz)
    bcx, bcy, bcz = bcx / bcn, bcy / bcn, bcz / bcn
    abx, aby, abz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    nx = aby * bcz - abz * bcy
    ny = abz * bcx - abx * bcz
    nz = abx * bcy - aby * bcx
    nn = math.sqrt(nx * nx + ny * ny + nz * nz)
    nx, ny, nz = nx / nn, ny / nn, nz / nn
    mx = ny * bcz - nz * bcy
    my = nz * bcx - nx * bcz
    mz = nx * bcy - ny * bcx
    th = math.radians(180.0 - ang_deg)
    ph = math.radians(dih_deg)
    ct, st = math.cos(th), math.sin(th)
    cp, sp = math.cos(ph), math.sin(ph)
    return (
        c[0] + bond * (bcx * ct + mx * st * cp + nx * st * sp),
        c[1] + bond * (bcy * ct + my * st * cp + ny * st * sp),
        c[2] + bond * (bcz * ct + mz * st * cp + nz * st * sp),
    )


def _build_polyala(n_res: int) -> str:
    """Deterministic right-handed polyalanine alpha-helix H-(Ala)_n-OH via NeRF (-60, -45)."""
    phi, psi = -60.0, -45.0
    n0 = (0.0, 0.0, 0.0)
    ca0 = (1.458, 0.0, 0.0)
    c0 = _nerf_pos((-1.0, 1.0, 0.0), n0, ca0, 1.525, 111.2, 180.0)
    out: list[tuple[str, float, float, float]] = []
    prev_n = prev_ca = prev_c = n0
    for i in range(n_res):
        if i == 0:
            rn, rca, rc = n0, ca0, c0
            h1 = _nerf_pos(rc, rca, rn, 1.010, 110.0, -60.0)
            h2 = _nerf_pos(rc, rca, rn, 1.010, 110.0, 60.0)
            out.extend([("N", *rn), ("H", *h1), ("H", *h2)])
        else:
            rn = _nerf_pos(prev_n, prev_ca, prev_c, 1.329, 116.2, psi)
            rca = _nerf_pos(prev_ca, prev_c, rn, 1.458, 121.7, 180.0)
            rc = _nerf_pos(prev_c, rn, rca, 1.525, 111.2, phi)
            hn = _nerf_pos(prev_ca, prev_c, rn, 1.010, 119.5, 0.0)
            out.extend([("N", *rn), ("H", *hn)])
        ha = _nerf_pos(rn, rc, rca, 1.090, 109.5, 121.0)
        cb = _nerf_pos(rn, rc, rca, 1.521, 110.5, -122.0)
        hb1 = _nerf_pos(rn, rca, cb, 1.090, 109.5, 60.0)
        hb2 = _nerf_pos(rn, rca, cb, 1.090, 109.5, 180.0)
        hb3 = _nerf_pos(rn, rca, cb, 1.090, 109.5, -60.0)
        out.extend(
            [
                ("C", *rca),
                ("H", *ha),
                ("C", *cb),
                ("H", *hb1),
                ("H", *hb2),
                ("H", *hb3),
            ]
        )
        ro = _nerf_pos(rn, rca, rc, 1.231, 120.5, psi + 180.0)
        out.extend([("C", *rc), ("O", *ro)])
        if i == n_res - 1:
            roh = _nerf_pos(rn, rca, rc, 1.340, 115.0, psi)
            rho = _nerf_pos(ro, rc, roh, 0.970, 108.0, 0.0)
            out.extend([("O", *roh), ("H", *rho)])
        prev_n, prev_ca, prev_c = rn, rca, rc
    return _fmt_xyz(out)


def _build_alkane(n_c: int) -> str:
    """Deterministic all-trans linear n-alkane C_n H_{2n+2}."""
    rcc, rch = 1.530, 1.090
    th = math.radians(56.0)
    phi = math.radians(54.75)
    dx, dz = rcc * math.sin(th), rcc * math.cos(th)
    hy = rch * math.sin(phi)
    out: list[tuple[str, float, float, float]] = []
    for i in range(n_c):
        x = i * dx
        s = 1.0 if i % 2 == 0 else -1.0
        z = 0.5 * dz * s
        out.append(("C", x, 0.0, z))
        hz = z + s * rch * math.cos(phi)
        out.append(("H", x, hy, hz))
        out.append(("H", x, -hy, hz))
        if i == 0:
            out.append(("H", x - rch * math.sin(th), 0.0, z - s * rch * math.cos(th)))
        if i == n_c - 1:
            out.append(("H", x + rch * math.sin(th), 0.0, z - s * rch * math.cos(th)))
    return _fmt_xyz(out)


def _build_hexabenzocoronene() -> str:
    """Build planar D6h peri-hexabenzocoronene nanographene C42H18 (60 atoms)."""
    a = 1.42
    a1x, a1y = math.sqrt(3.0) * a, 0.0
    a2x, a2y = 0.5 * math.sqrt(3.0) * a, 1.5 * a
    centers = (
        (0, 0),
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1, -1),
        (-1, 1),
        (1, 1),
        (-1, -1),
        (2, -1),
        (-2, 1),
        (1, -2),
        (-1, 2),
    )
    pts: list[tuple[float, float]] = []
    for m, n in centers:
        cx = m * a1x + n * a2x
        cy = m * a1y + n * a2y
        for k in range(6):
            th = math.radians(30.0 + 60.0 * k)
            px = round(cx + a * math.cos(th), 4)
            py = round(cy + a * math.sin(th), 4)
            if all(math.hypot(px - qx, py - qy) > 0.2 for qx, qy in pts):
                pts.append((px, py))
    atoms: list[tuple[str, float, float, float]] = [("C", x, y, 0.0) for x, y in pts]
    for i, (xi, yi) in enumerate(pts):
        nbrs = [
            j
            for j, (xj, yj) in enumerate(pts)
            if j != i and math.hypot(xj - xi, yj - yi) < 1.6
        ]
        if len(nbrs) == 2:
            x0, y0 = pts[nbrs[0]]
            x1, y1 = pts[nbrs[1]]
            vx = 2.0 * xi - x0 - x1
            vy = 2.0 * yi - y0 - y1
            vn = math.hypot(vx, vy)
            atoms.append(("H", xi + 1.09 * vx / vn, yi + 1.09 * vy / vn, 0.0))
    return _fmt_xyz(atoms)


def _build_ru_bpy3() -> str:
    """Build D3 octahedral [Ru(bpy)3]^2+ photoredox complex (61 atoms)."""

    def _half_bpy(sign: float) -> list[tuple[str, float, float, float]]:
        nx, ny = 1.590, sign * 1.310
        cx2, cy2 = 2.825, sign * 0.740
        ux, uy = cx2 - nx, cy2 - ny
        un = math.hypot(ux, uy)
        ux, uy = ux / un, uy / un
        ox, oy = -uy * sign, ux * sign
        r = 1.385
        ctrx = 0.5 * (nx + cx2) + 0.5 * math.sqrt(3.0) * r * ox
        ctry = 0.5 * (ny + cy2) + 0.5 * math.sqrt(3.0) * r * oy
        vnx, vny = nx - ctrx, ny - ctry
        vcx, vcy = cx2 - ctrx, cy2 - ctry
        step = math.radians(60.0) * (1.0 if (vnx * vcy - vny * vcx) > 0.0 else -1.0)
        vs: list[tuple[float, float]] = []
        for k in range(6):
            ca, sa = math.cos(k * step), math.sin(k * step)
            vs.append((ctrx + ca * vnx - sa * vny, ctry + sa * vnx + ca * vny))
        res: list[tuple[str, float, float, float]] = [
            ("N", vs[0][0], vs[0][1], 0.0),
            ("C", vs[1][0], vs[1][1], 0.0),
            ("C", vs[2][0], vs[2][1], 0.0),
            ("C", vs[3][0], vs[3][1], 0.0),
            ("C", vs[4][0], vs[4][1], 0.0),
            ("C", vs[5][0], vs[5][1], 0.0),
        ]
        for k in (2, 3, 4, 5):
            dx, dy = vs[k][0] - ctrx, vs[k][1] - ctry
            dn = math.hypot(dx, dy)
            res.append(("H", vs[k][0] + 1.09 * dx / dn, vs[k][1] + 1.09 * dy / dn, 0.0))
        return res

    lig = _half_bpy(1.0) + _half_bpy(-1.0)
    s2 = 1.0 / math.sqrt(2.0)
    frames = (
        ((s2, s2, 0.0), (-s2, s2, 0.0)),
        ((-s2, 0.0, s2), (s2, 0.0, s2)),
        ((0.0, -s2, -s2), (0.0, s2, -s2)),
    )
    atoms: list[tuple[str, float, float, float]] = [("Ru", 0.0, 0.0, 0.0)]
    for ex, ey in frames:
        ez = (
            ex[1] * ey[2] - ex[2] * ey[1],
            ex[2] * ey[0] - ex[0] * ey[2],
            ex[0] * ey[1] - ex[1] * ey[0],
        )
        for el, lx, ly, lz in lig:
            atoms.append(
                (
                    el,
                    lx * ex[0] + ly * ey[0] + lz * ez[0],
                    lx * ex[1] + ly * ey[1] + lz * ez[1],
                    lx * ex[2] + ly * ey[2] + lz * ez[2],
                )
            )
    return _fmt_xyz(atoms)


def _build_fe4s4_cys4() -> str:
    """Build Td [Fe4S4(Cys)4]^2- iron-sulfur cubane bioinorganic cluster (60 atoms)."""
    a, b = 0.96, 1.32
    fe_dirs = ((1.0, 1.0, 1.0), (1.0, -1.0, -1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0))
    atoms: list[tuple[str, float, float, float]] = []
    for dx, dy, dz in fe_dirs:
        atoms.append(("Fe", a * dx, a * dy, a * dz))
    for dx, dy, dz in fe_dirs:
        atoms.append(("S", -b * dx, -b * dy, -b * dz))
    loc = (
        ("S", 0.00, 0.00, 2.28),
        ("C", 1.48, 0.00, 3.34),
        ("H", 2.05, 0.89, 3.08),
        ("H", 2.05, -0.89, 3.08),
        ("C", 1.48, 0.00, 4.87),
        ("H", 1.48, -1.03, 5.22),
        ("N", 2.73, 0.65, 5.36),
        ("H", 2.75, 0.65, 6.38),
        ("H", 3.55, 0.12, 5.05),
        ("C", 0.26, 0.76, 5.40),
        ("O", -0.82, 0.20, 5.42),
        ("O", 0.42, 2.05, 5.82),
        ("H", -0.45, 2.45, 6.12),
    )
    inv_s3 = 1.0 / math.sqrt(3.0)
    for dx, dy, dz in fe_dirs:
        ez = (dx * inv_s3, dy * inv_s3, dz * inv_s3)
        rx, ry, rz = (1.0, 0.0, 0.0) if abs(ez[0]) < 0.8 else (0.0, 1.0, 0.0)
        ex0 = (
            ez[1] * rz - ez[2] * ry,
            ez[2] * rx - ez[0] * rz,
            ez[0] * ry - ez[1] * rx,
        )
        en = math.sqrt(ex0[0] ** 2 + ex0[1] ** 2 + ex0[2] ** 2)
        ex = (ex0[0] / en, ex0[1] / en, ex0[2] / en)
        ey = (
            ez[1] * ex[2] - ez[2] * ex[1],
            ez[2] * ex[0] - ez[0] * ex[2],
            ez[0] * ex[1] - ez[1] * ex[0],
        )
        fx, fy, fz = a * dx, a * dy, a * dz
        for el, lx, ly, lz in loc:
            atoms.append(
                (
                    el,
                    fx + lx * ex[0] + ly * ey[0] + lz * ez[0],
                    fy + lx * ex[1] + ly * ey[1] + lz * ez[1],
                    fz + lx * ex[2] + ly * ey[2] + lz * ez[2],
                )
            )
    return _fmt_xyz(atoms)


def _build_cyclodextrin_alpha() -> str:
    """Build C6-symmetric alpha-cyclodextrin cyclic hexasaccharide (126 atoms)."""
    unit = (
        ("C", 5.20, 1.28, -0.35),
        ("C", 5.70, 0.72, -1.68),
        ("C", 5.30, -0.75, -1.80),
        ("C", 5.40, -1.45, -0.45),
        ("C", 4.90, -0.68, 0.78),
        ("O", 5.35, 0.68, 0.82),
        ("O", 4.77, -2.72, -0.55),
        ("O", 7.11, 0.85, -1.72),
        ("O", 6.05, -1.38, -2.82),
        ("C", 5.30, -1.32, 2.10),
        ("O", 4.80, -0.55, 3.18),
        ("H", 4.13, 1.45, -0.42),
        ("H", 5.27, 1.28, -2.52),
        ("H", 4.25, -0.82, -2.10),
        ("H", 6.47, -1.62, -0.30),
        ("H", 3.81, -0.62, 0.75),
        ("H", 6.39, -1.42, 2.15),
        ("H", 4.87, -2.32, 2.18),
        ("H", 7.40, 1.76, -1.58),
        ("H", 5.67, -2.25, -3.02),
        ("H", 5.20, -0.95, 3.98),
    )
    atoms: list[tuple[str, float, float, float]] = []
    for k in range(6):
        ang = math.radians(60.0 * k)
        ca, sa = math.cos(ang), math.sin(ang)
        for el, x, y, z in unit:
            atoms.append((el, ca * x - sa * y, sa * x + ca * y, z))
    return _fmt_xyz(atoms)


def _coronene_atoms() -> list[tuple[str, float, float, float]]:
    """Planar D6h coronene C24H12 coordinates (36 atoms)."""
    a = 1.42
    s3 = math.sqrt(3.0)
    pts: dict[tuple[float, float], tuple[float, float]] = {}

    def add_hex(cx: float, cy: float) -> None:
        for k in range(6):
            th = math.pi / 6.0 + k * math.pi / 3.0
            x, y = cx + a * math.cos(th), cy + a * math.sin(th)
            pts[(round(x, 4), round(y, 4))] = (x, y)

    add_hex(0.0, 0.0)
    for k in range(6):
        th = k * math.pi / 3.0
        add_hex(s3 * a * math.cos(th), s3 * a * math.sin(th))
    cs = sorted(pts.values())
    out: list[tuple[str, float, float, float]] = [("C", x, y, 0.0) for x, y in cs]
    for i, (x, y) in enumerate(cs):
        nbrs = [
            (nx, ny)
            for j, (nx, ny) in enumerate(cs)
            if i != j and math.hypot(x - nx, y - ny) < 1.6
        ]
        if len(nbrs) == 2:
            vx = 2.0 * x - nbrs[0][0] - nbrs[1][0]
            vy = 2.0 * y - nbrs[0][1] - nbrs[1][1]
            vn = math.hypot(vx, vy)
            out.append(("H", x + 1.085 * vx / vn, y + 1.085 * vy / vn, 0.0))
    return out


def _build_coronene_dimer() -> str:
    """Parallel-displaced pi-stacked coronene dimer C48H24 (72 atoms)."""
    base = _coronene_atoms()
    out = list(base) + [(el, x + 1.42, y, z + 3.45) for el, x, y, z in base]
    return _fmt_xyz(out)


def _build_c60_coronene() -> str:
    """Supramolecular C60-on-coronene host-guest pi-stacking complex C84H12 (96 atoms)."""
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    raw: list[tuple[float, float, float]] = []
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            raw.append((0.0, s1 * 1.0, s2 * 3.0 * phi))
            raw.append((s1 * 1.0, s2 * 3.0 * phi, 0.0))
            raw.append((s2 * 3.0 * phi, 0.0, s1 * 1.0))
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            for s3 in (-1.0, 1.0):
                for a, b, c in (
                    (2.0, 1.0 + 2.0 * phi, phi),
                    (1.0 + 2.0 * phi, phi, 2.0),
                    (phi, 2.0, 1.0 + 2.0 * phi),
                    (1.0, 2.0 + phi, 2.0 * phi),
                    (2.0 + phi, 2.0 * phi, 1.0),
                    (2.0 * phi, 1.0, 2.0 + phi),
                ):
                    raw.append((s1 * a, s2 * b, s3 * c))
    scale = 1.42 / 2.0
    c60 = [(x * scale, y * scale, z * scale) for x, y, z in raw]
    zmin = min(p[2] for p in c60)
    shift = 3.25 - zmin
    out = list(_coronene_atoms()) + [("C", x, y, z + shift) for x, y, z in c60]
    return _fmt_xyz(out)


def _build_cholesterol() -> str:
    """Fused tetracyclic steroid natural product cholesterol C27H46O (74 atoms)."""
    s3 = math.sqrt(3.0)
    r = 1.53

    def hpt(cx: float, cy: float, ang: float, z: float) -> tuple[float, float, float]:
        rad = math.radians(ang)
        return (cx + r * math.cos(rad), cy + r * math.sin(rad), z)

    c: dict[int, tuple[float, float, float]] = {
        3: hpt(0.0, 0.0, 210.0, 0.25),
        2: hpt(0.0, 0.0, 150.0, -0.25),
        1: hpt(0.0, 0.0, 90.0, 0.25),
        10: hpt(0.0, 0.0, 30.0, -0.20),
        5: hpt(0.0, 0.0, 330.0, 0.05),
        4: hpt(0.0, 0.0, 270.0, -0.25),
    }
    bx, by = s3 * r, 0.0
    c[9] = hpt(bx, by, 90.0, 0.25)
    c[8] = hpt(bx, by, 30.0, -0.25)
    c[7] = hpt(bx, by, 330.0, 0.25)
    c[6] = hpt(bx, by, 270.0, 0.05)
    cx, cy = 1.5 * s3 * r, 1.5 * r
    c[11] = hpt(cx, cy, 150.0, -0.25)
    c[12] = hpt(cx, cy, 90.0, 0.25)
    c[13] = hpt(cx, cy, 30.0, -0.25)
    c[14] = hpt(cx, cy, 330.0, 0.25)
    x13, y13, _ = c[13]
    x14, y14, _ = c[14]
    mx, my = 0.5 * (x13 + x14), 0.5 * (y13 + y14)
    c[17] = (x13 + 1.45, y13 + 0.47, 0.15)
    c[15] = (x14 + 1.45, y14 - 0.47, -0.15)
    c[16] = (mx + 2.35, my, -0.25)
    c[19] = (c[10][0], c[10][1], c[10][2] + 1.54)
    c[18] = (c[13][0], c[13][1], c[13][2] + 1.54)
    c[20] = (c[17][0] + 1.25, c[17][1] + 0.88, c[17][2] + 0.10)
    c[21] = (c[20][0], c[20][1] + 1.53, c[20][2] - 0.20)
    c[22] = (c[20][0] + 1.32, c[20][1] - 0.75, c[20][2] + 0.20)
    c[23] = (c[22][0] + 1.32, c[22][1] + 0.75, c[22][2] - 0.20)
    c[24] = (c[23][0] + 1.32, c[23][1] - 0.75, c[23][2] + 0.20)
    c[25] = (c[24][0] + 1.32, c[24][1] + 0.75, c[24][2] - 0.20)
    c[26] = (c[25][0] + 1.32, c[25][1] - 0.75, c[25][2] + 0.20)
    c[27] = (c[25][0], c[25][1] + 1.53, c[25][2] + 0.10)
    o3 = (c[3][0] - 1.23, c[3][1] - 0.71, c[3][2] + 0.15)
    ho3 = (o3[0] - 0.85, o3[1] + 0.45, o3[2] + 0.15)

    bonds: dict[int, list[tuple[float, float, float]]] = {i: [] for i in range(1, 28)}
    edges = (
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 10),
        (10, 1),
        (5, 6),
        (6, 7),
        (7, 8),
        (8, 9),
        (9, 10),
        (9, 11),
        (11, 12),
        (12, 13),
        (13, 14),
        (14, 8),
        (13, 17),
        (17, 16),
        (16, 15),
        (15, 14),
        (10, 19),
        (13, 18),
        (17, 20),
        (20, 21),
        (20, 22),
        (22, 23),
        (23, 24),
        (24, 25),
        (25, 26),
        (25, 27),
    )
    for u, v in edges:
        bonds[u].append(c[v])
        bonds[v].append(c[u])
    bonds[3].append(o3)

    def vnorm(vx: float, vy: float, vz: float) -> tuple[float, float, float]:
        n = math.sqrt(vx * vx + vy * vy + vz * vz)
        return (vx / n, vy / n, vz / n)

    def vcross(
        a: tuple[float, float, float], b: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        return (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )

    out: list[tuple[str, float, float, float]] = [("C", *c[i]) for i in range(1, 28)]
    out.append(("O", *o3))
    out.append(("H", *ho3))
    rh = 1.09
    for i in range(1, 28):
        nh = 0 if i == 5 else (1 if i == 6 else 4 - len(bonds[i]))
        if nh == 0:
            continue
        p0 = c[i]
        vs = [vnorm(nb[0] - p0[0], nb[1] - p0[1], nb[2] - p0[2]) for nb in bonds[i]]
        if nh == 1:
            dx, dy, dz = vnorm(
                -sum(v[0] for v in vs), -sum(v[1] for v in vs), -sum(v[2] for v in vs)
            )
            out.append(("H", p0[0] + rh * dx, p0[1] + rh * dy, p0[2] + rh * dz))
        elif nh == 2:
            bis = vnorm(
                -(vs[0][0] + vs[1][0]), -(vs[0][1] + vs[1][1]), -(vs[0][2] + vs[1][2])
            )
            pr = vcross(vs[0], vs[1])
            pn = math.sqrt(pr[0] ** 2 + pr[1] ** 2 + pr[2] ** 2)
            perp = (
                (0.0, 0.0, 1.0) if pn < 1e-3 else (pr[0] / pn, pr[1] / pn, pr[2] / pn)
            )
            ca, sa = math.cos(math.radians(54.7)), math.sin(math.radians(54.7))
            for sgn in (1.0, -1.0):
                out.append(
                    (
                        "H",
                        p0[0] + rh * (ca * bis[0] + sgn * sa * perp[0]),
                        p0[1] + rh * (ca * bis[1] + sgn * sa * perp[1]),
                        p0[2] + rh * (ca * bis[2] + sgn * sa * perp[2]),
                    )
                )
        elif nh == 3:
            u = (-vs[0][0], -vs[0][1], -vs[0][2])
            ref = (0.0, 0.0, 1.0) if abs(u[2]) < 0.9 else (1.0, 0.0, 0.0)
            e1 = vnorm(*vcross(u, ref))
            e2 = vcross(u, e1)
            ca, sa = math.cos(math.radians(70.5)), math.sin(math.radians(70.5))
            for k in range(3):
                az = k * 2.0 * math.pi / 3.0 + 0.4
                caz, saz = math.cos(az), math.sin(az)
                out.append(
                    (
                        "H",
                        p0[0] + rh * (ca * u[0] + sa * (caz * e1[0] + saz * e2[0])),
                        p0[1] + rh * (ca * u[1] + sa * (caz * e1[1] + saz * e2[1])),
                        p0[2] + rh * (ca * u[2] + sa * (caz * e1[2] + saz * e2[2])),
                    )
                )
    return _fmt_xyz(out)


def _build_rh_pph3_3_cl() -> str:
    """Wilkinson hydrogenation catalyst [RhCl(PPh3)3] C54H45ClP3Rh (104 atoms)."""
    out: list[tuple[str, float, float, float]] = [
        ("Rh", 0.0, 0.0, 0.0),
        ("Cl", -2.38, 0.0, 0.0),
    ]
    rc, rh = 1.395, 1.085
    cone = 0.68
    sc = math.sqrt(1.0 - cone * cone)
    p_dirs = (
        (0.0, 1.0, 0.18, 2.35),
        (0.0, -1.0, -0.18, 2.35),
        (1.0, 0.0, 0.0, 2.26),
    )
    for dx, dy, dz, dp in p_dirs:
        dn = math.sqrt(dx * dx + dy * dy + dz * dz)
        dx, dy, dz = dx / dn, dy / dn, dz / dn
        px, py, pz = dx * dp, dy * dp, dz * dp
        out.append(("P", px, py, pz))
        rx, ry, rz = (1.0, 0.0, 0.0) if abs(dx) < 0.9 else (0.0, 1.0, 0.0)
        e1x, e1y, e1z = dy * rz - dz * ry, dz * rx - dx * rz, dx * ry - dy * rx
        n1 = math.sqrt(e1x * e1x + e1y * e1y + e1z * e1z)
        e1x, e1y, e1z = e1x / n1, e1y / n1, e1z / n1
        e2x, e2y, e2z = dy * e1z - dz * e1y, dz * e1x - dx * e1z, dx * e1y - dy * e1x
        for k in range(3):
            az = k * 2.0 * math.pi / 3.0
            ca, sa = math.cos(az), math.sin(az)
            ux = cone * dx + sc * (ca * e1x + sa * e2x)
            uy = cone * dy + sc * (ca * e1y + sa * e2y)
            uz = cone * dz + sc * (ca * e1z + sa * e2z)
            un = math.sqrt(ux * ux + uy * uy + uz * uz)
            ux, uy, uz = ux / un, uy / un, uz / un
            t1x, t1y, t1z = (
                -sa * e1x + ca * e2x,
                -sa * e1y + ca * e2y,
                -sa * e1z + ca * e2z,
            )
            t2x, t2y, t2z = (
                uy * t1z - uz * t1y,
                uz * t1x - ux * t1z,
                ux * t1y - uy * t1x,
            )
            n2 = math.sqrt(t2x * t2x + t2y * t2y + t2z * t2z)
            t2x, t2y, t2z = t2x / n2, t2y / n2, t2z / n2
            c75, s75 = math.cos(0.75), math.sin(0.75)
            vx, vy, vz = (
                c75 * t1x + s75 * t2x,
                c75 * t1y + s75 * t2y,
                c75 * t1z + s75 * t2z,
            )
            cx, cy, cz = (
                px + (1.84 + rc) * ux,
                py + (1.84 + rc) * uy,
                pz + (1.84 + rc) * uz,
            )
            for m in range(6):
                th = math.pi + m * math.pi / 3.0
                ct, st = math.cos(th), math.sin(th)
                out.append(
                    (
                        "C",
                        cx + rc * (ct * ux + st * vx),
                        cy + rc * (ct * uy + st * vy),
                        cz + rc * (ct * uz + st * vz),
                    )
                )
                if m > 0:
                    out.append(
                        (
                            "H",
                            cx + (rc + rh) * (ct * ux + st * vx),
                            cy + (rc + rh) * (ct * uy + st * vy),
                            cz + (rc + rh) * (ct * uz + st * vz),
                        )
                    )
    return _fmt_xyz(out)


def _build_ala_val_phe_leu_tyr() -> str:
    """Asymmetric chiral L-pentapeptide Ala-Val-Phe-Leu-Tyr (89 atoms, strictly C1)."""
    out: list[tuple[str, float, float, float]] = []
    residues = ("Ala", "Val", "Phe", "Leu", "Tyr")

    def _unit(v: tuple[float, float, float]) -> tuple[float, float, float]:
        n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        return (v[0] / n, v[1] / n, v[2] / n)

    def _cross(
        a: tuple[float, float, float], b: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        return (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )

    def _add(
        a: tuple[float, float, float], b: tuple[float, float, float], scale: float = 1.0
    ) -> tuple[float, float, float]:
        return (a[0] + scale * b[0], a[1] + scale * b[1], a[2] + scale * b[2])

    def _sub(
        a: tuple[float, float, float], b: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

    def _lin(
        c1: float,
        v1: tuple[float, float, float],
        c2: float,
        v2: tuple[float, float, float],
        c3: float = 0.0,
        v3: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> tuple[float, float, float]:
        return (
            c1 * v1[0] + c2 * v2[0] + c3 * v3[0],
            c1 * v1[1] + c2 * v2[1] + c3 * v3[1],
            c1 * v1[2] + c2 * v2[2] + c3 * v3[2],
        )

    def _add_me(
        center: tuple[float, float, float],
        axis: tuple[float, float, float],
        phase_deg: float,
    ) -> None:
        uu = _unit(axis)
        ref = (0.0, 0.0, 1.0) if abs(uu[2]) < 0.8 else (1.0, 0.0, 0.0)
        p1 = _unit(_cross(uu, ref))
        p2 = _cross(uu, p1)
        for deg in (phase_deg, phase_deg + 120.0, phase_deg + 240.0):
            rad = math.radians(deg)
            d = _lin(0.35, uu, 0.937 * math.cos(rad), p1, 0.937 * math.sin(rad), p2)
            out.append(("H", *_add(center, d, 1.09)))

    for idx, res in enumerate(residues):
        x0 = idx * 3.65
        y0 = 0.45 * math.sin(idx * 1.15)
        z0 = 0.35 * math.cos(idx * 0.95)
        sgn = 1.0 if idx % 2 == 0 else -1.0
        n_pos = (x0, y0 + 0.25 * sgn, z0 + 0.15)
        ca_pos = (x0 + 1.25, y0 - 0.20 * sgn, z0 - 0.18)
        c_pos = (x0 + 2.52, y0 + 0.22 * sgn, z0 + 0.12)
        o_pos = _add(c_pos, (0.10, 1.22 * sgn, 0.18))
        out.extend(
            [
                ("N", *n_pos),
                ("C", *ca_pos),
                ("C", *c_pos),
                ("O", *o_pos),
            ]
        )
        if idx == 0:
            out.append(("H", *_add(n_pos, (-0.72, 0.58, 0.42))))
            out.append(("H", *_add(n_pos, (-0.68, -0.62, -0.40))))
        else:
            out.append(("H", *_add(n_pos, (-0.10, -0.98 * sgn, -0.22))))
        if idx == len(residues) - 1:
            oh_pos = _add(c_pos, (1.22, -0.52 * sgn, -0.25))
            out.append(("O", *oh_pos))
            out.append(("H", *_add(oh_pos, _unit((0.82, 0.35, 0.32)), 0.96)))
        out.append(("H", *_add(ca_pos, (0.05, 0.38 * sgn, -1.02))))
        sd = _unit((0.15, -0.85 * sgn, 0.50))
        cb = _add(ca_pos, sd, 1.53)
        out.append(("C", *cb))
        v1 = _unit(_cross(sd, (1.0, 0.0, 0.0)))
        v2 = _cross(sd, v1)
        if res == "Ala":
            _add_me(cb, sd, 20.0)
        elif res == "Val":
            out.append(("H", *_add(cb, _lin(0.25, sd, -0.96, v1), 1.09)))
            cg1 = _add(cb, _lin(0.50, sd, 0.62, v1, 0.60, v2), 1.53)
            cg2 = _add(cb, _lin(0.50, sd, 0.42, v1, -0.75, v2), 1.53)
            for cg in (cg1, cg2):
                out.append(("C", *cg))
                _add_me(cg, _sub(cg, cb), 30.0)
        elif res == "Phe":
            out.append(("H", *_add(cb, _lin(0.15, sd, 0.80, v1, 0.58, v2), 1.09)))
            out.append(("H", *_add(cb, _lin(0.15, sd, -0.78, v1, 0.60, v2), 1.09)))
            cg = _add(cb, sd, 1.51)
            rp = _unit(_lin(0.60, v1, 0.80, v2))
            ring_c = [
                cg,
                _add(cg, _lin(0.5, sd, 0.866, rp), 1.39),
                _add(cg, _lin(1.5, sd, 0.866, rp), 1.39),
                _add(cg, sd, 2.78),
                _add(cg, _lin(1.5, sd, -0.866, rp), 1.39),
                _add(cg, _lin(0.5, sd, -0.866, rp), 1.39),
            ]
            for pt in ring_c:
                out.append(("C", *pt))
            hdirs = (
                _lin(-0.5, sd, 0.866, rp),
                _lin(0.5, sd, 0.866, rp),
                sd,
                _lin(0.5, sd, -0.866, rp),
                _lin(-0.5, sd, -0.866, rp),
            )
            for pt, hd in zip(ring_c[1:], hdirs):
                out.append(("H", *_add(pt, _unit(hd), 1.08)))
        elif res == "Leu":
            out.append(("H", *_add(cb, _lin(0.15, sd, 0.82, v1, 0.55, v2), 1.09)))
            out.append(("H", *_add(cb, _lin(0.15, sd, -0.80, v1, 0.58, v2), 1.09)))
            cg = _add(cb, _lin(0.92, sd, -0.39, v2), 1.53)
            out.append(("C", *cg))
            out.append(("H", *_add(cg, _lin(0.20, sd, 0.98, v2), 1.09)))
            cd1 = _add(cg, _lin(0.55, sd, 0.78, v1, -0.30, v2), 1.53)
            cd2 = _add(cg, _lin(0.55, sd, -0.78, v1, -0.30, v2), 1.53)
            for cd in (cd1, cd2):
                out.append(("C", *cd))
                _add_me(cd, _sub(cd, cg), 10.0)
        elif res == "Tyr":
            out.append(("H", *_add(cb, _lin(0.15, sd, 0.80, v1, -0.58, v2), 1.09)))
            out.append(("H", *_add(cb, _lin(0.15, sd, -0.78, v1, -0.60, v2), 1.09)))
            cg = _add(cb, sd, 1.51)
            rp = _unit(_lin(0.75, v1, -0.66, v2))
            ring_c = [
                cg,
                _add(cg, _lin(0.5, sd, 0.866, rp), 1.39),
                _add(cg, _lin(1.5, sd, 0.866, rp), 1.39),
                _add(cg, sd, 2.78),
                _add(cg, _lin(1.5, sd, -0.866, rp), 1.39),
                _add(cg, _lin(0.5, sd, -0.866, rp), 1.39),
            ]
            for pt in ring_c:
                out.append(("C", *pt))
            hdirs = (
                _lin(-0.5, sd, 0.866, rp),
                _lin(0.5, sd, 0.866, rp),
                _lin(0.5, sd, -0.866, rp),
                _lin(-0.5, sd, -0.866, rp),
            )
            for pt, hd in zip((ring_c[1], ring_c[2], ring_c[4], ring_c[5]), hdirs):
                out.append(("H", *_add(pt, _unit(hd), 1.08)))
            oh = _add(ring_c[3], sd, 1.37)
            out.append(("O", *oh))
            out.append(("H", *_add(oh, _lin(0.35, sd, 0.937, rp), 0.96)))
    return _fmt_xyz(out)


def _unit_vec(vec: tuple[float, float, float] | np.ndarray) -> np.ndarray:
    """Return unit vector in R^3."""
    arr = np.asarray(vec, dtype=np.float64)
    return arr / float(np.linalg.norm(arr))


def _rot_mat(axis: tuple[float, float, float] | np.ndarray, deg: float) -> np.ndarray:
    """Return 3x3 Rodrigues rotation matrix about axis by deg degrees."""
    ang = math.radians(deg)
    ux, uy, uz = _unit_vec(axis)
    c, s = math.cos(ang), math.sin(ang)
    k = 1.0 - c
    return np.array(
        [
            [c + ux * ux * k, ux * uy * k - uz * s, ux * uz * k + uy * s],
            [uy * ux * k + uz * s, c + uy * uy * k, uy * uz * k - ux * s],
            [uz * ux * k - uy * s, uz * uy * k + ux * s, c + uz * uz * k],
        ],
        dtype=np.float64,
    )


def _tet_dirs(
    b1: tuple[float, float, float] | np.ndarray,
    b2: tuple[float, float, float] | np.ndarray | None = None,
) -> list[np.ndarray]:
    """Return remaining tetrahedral unit bond directions given one or two bonds."""
    u1 = _unit_vec(b1)
    if b2 is None:
        ref = (
            np.array([1.0, 0.0, 0.0]) if abs(u1[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        )
        e1 = _unit_vec(np.cross(u1, ref))
        e2 = np.cross(u1, e1)
        ca, sa = -1.0 / 3.0, math.sqrt(8.0 / 9.0)
        return [
            ca * u1
            + sa
            * (
                math.cos(k * 2.0 * math.pi / 3.0) * e1
                + math.sin(k * 2.0 * math.pi / 3.0) * e2
            )
            for k in range(3)
        ]
    u2 = _unit_vec(b2)
    bis = _unit_vec(u1 + u2)
    n = _unit_vec(np.cross(u1, u2))
    c, s = math.cos(math.radians(54.735)), math.sin(math.radians(54.735))
    return [-c * bis + s * n, -c * bis - s * n]


def _add_methyl(
    atoms: list[tuple[str, float, float, float]],
    origin: np.ndarray,
    direction: np.ndarray | tuple[float, float, float],
    bond_len: float = 1.53,
) -> np.ndarray:
    """Attach a tetrahedral methyl group along direction and return carbon position."""
    u = _unit_vec(direction)
    c_pos = origin + bond_len * u
    atoms.append(("C", float(c_pos[0]), float(c_pos[1]), float(c_pos[2])))
    for h_dir in _tet_dirs(-u):
        hp = c_pos + 1.09 * h_dir
        atoms.append(("H", float(hp[0]), float(hp[1]), float(hp[2])))
    return c_pos


def _add_hydroxyl(
    atoms: list[tuple[str, float, float, float]],
    origin: np.ndarray,
    direction: np.ndarray | tuple[float, float, float],
    bond_len: float = 1.43,
    phi: float = 0.6,
) -> np.ndarray:
    """Attach a hydroxyl group along direction with dihedral angle phi."""
    u = _unit_vec(direction)
    o_pos = origin + bond_len * u
    atoms.append(("O", float(o_pos[0]), float(o_pos[1]), float(o_pos[2])))
    back = -u
    ref = np.array([0.0, 0.0, 1.0]) if abs(back[2]) < 0.8 else np.array([1.0, 0.0, 0.0])
    e1 = _unit_vec(np.cross(back, ref))
    e2 = np.cross(back, e1)
    h_dir = math.cos(math.radians(109.5)) * back + math.sin(math.radians(109.5)) * (
        math.cos(phi) * e1 + math.sin(phi) * e2
    )
    hp = o_pos + 0.96 * h_dir
    atoms.append(("H", float(hp[0]), float(hp[1]), float(hp[2])))
    return o_pos


def _add_carboxyl(
    atoms: list[tuple[str, float, float, float]],
    origin: np.ndarray,
    direction: np.ndarray | tuple[float, float, float],
    phi: float = 0.4,
) -> None:
    """Attach a carboxylic acid group along direction rotated by phi."""
    u = _unit_vec(direction)
    c_pos = origin + 1.52 * u
    atoms.append(("C", float(c_pos[0]), float(c_pos[1]), float(c_pos[2])))
    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.8 else np.array([1.0, 0.0, 0.0])
    e1 = _unit_vec(np.cross(u, ref))
    e2 = np.cross(u, e1)
    pl = math.cos(phi) * e1 + math.sin(phi) * e2
    o1 = c_pos + 1.22 * _unit_vec(0.5 * u + 0.866 * pl)
    o2 = c_pos + 1.35 * _unit_vec(0.5 * u - 0.866 * pl)
    oh = o2 + 0.97 * _unit_vec(u - 0.3 * pl)
    atoms.append(("O", float(o1[0]), float(o1[1]), float(o1[2])))
    atoms.append(("O", float(o2[0]), float(o2[1]), float(o2[2])))
    atoms.append(("H", float(oh[0]), float(oh[1]), float(oh[2])))


def _add_phenyl(
    atoms: list[tuple[str, float, float, float]],
    origin: np.ndarray,
    direction: np.ndarray | tuple[float, float, float],
    twist: float = 0.0,
    bond_len: float = 1.83,
) -> None:
    """Attach a phenyl ring along direction with plane twist angle."""
    u = _unit_vec(direction)
    c1 = origin + bond_len * u
    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.8 else np.array([1.0, 0.0, 0.0])
    e1 = _unit_vec(np.cross(u, ref))
    e2 = np.cross(u, e1)
    n = math.cos(twist) * e1 + math.sin(twist) * e2
    r = 1.395
    cen = c1 + r * u
    for k in range(6):
        ang = math.pi + k * math.pi / 3.0
        pos = cen + r * (math.cos(ang) * u + math.sin(ang) * n)
        atoms.append(("C", float(pos[0]), float(pos[1]), float(pos[2])))
        if k > 0:
            hp = cen + (r + 1.085) * (math.cos(ang) * u + math.sin(ang) * n)
            atoms.append(("H", float(hp[0]), float(hp[1]), float(hp[2])))


def _build_ibuprofen_c1() -> str:
    """Build chiral (S)-ibuprofen (C13H18O2, 33 atoms, C1)."""
    atoms: list[tuple[str, float, float, float]] = []
    r = 1.395
    ring = [
        np.array(
            [r * math.cos(k * math.pi / 3.0), r * math.sin(k * math.pi / 3.0), 0.0]
        )
        for k in range(6)
    ]
    for k, pos in enumerate(ring):
        atoms.append(("C", float(pos[0]), float(pos[1]), float(pos[2])))
        if k not in (0, 3):
            hp = pos * (r + 1.085) / r
            atoms.append(("H", float(hp[0]), float(hp[1]), float(hp[2])))
    ca = ring[0] + np.array([1.51, 0.0, 0.0])
    atoms.append(("C", float(ca[0]), float(ca[1]), float(ca[2])))
    d0 = _tet_dirs((-1.0, 0.0, 0.0))
    hp = ca + 1.09 * d0[0]
    atoms.append(("H", float(hp[0]), float(hp[1]), float(hp[2])))
    _add_methyl(atoms, ca, d0[1])
    _add_carboxyl(atoms, ca, d0[2], phi=0.8)
    cb = ring[3] + np.array([-1.51, 0.0, 0.0])
    atoms.append(("C", float(cb[0]), float(cb[1]), float(cb[2])))
    d2 = _tet_dirs((1.0, 0.0, 0.0))
    for h_dir in (d2[0], d2[1]):
        hp = cb + 1.09 * h_dir
        atoms.append(("H", float(hp[0]), float(hp[1]), float(hp[2])))
    cc = cb + 1.53 * d2[2]
    atoms.append(("C", float(cc[0]), float(cc[1]), float(cc[2])))
    d3 = _tet_dirs(-d2[2])
    hp = cc + 1.09 * d3[0]
    atoms.append(("H", float(hp[0]), float(hp[1]), float(hp[2])))
    _add_methyl(atoms, cc, d3[1])
    _add_methyl(atoms, cc, d3[2])
    return _fmt_xyz(atoms)


def _build_binol_c1() -> str:
    """Build axial-chiral (R)-1,1'-bi-2-naphthol (C20H14O2, 36 atoms, C1)."""
    r = 1.40
    s = r * math.sqrt(3.0) / 2.0
    pts = [
        np.array(p, dtype=np.float64)
        for p in (
            (0.0, 0.0, 0.0),
            (r, 0.0, 0.0),
            (1.5 * r, s, 0.0),
            (r, 2.0 * s, 0.0),
            (0.0, 2.0 * s, 0.0),
            (-0.5 * r, s, 0.0),
            (-1.5 * r, s, 0.0),
            (-2.0 * r, 2.0 * s, 0.0),
            (-1.5 * r, 3.0 * s, 0.0),
            (-0.5 * r, 3.0 * s, 0.0),
        )
    ]
    n1: list[tuple[str, float, float, float]] = [
        ("C", float(p[0]), float(p[1]), float(p[2])) for p in pts
    ]
    for idx, dv in (
        (2, (1.0, 0.0, 0.0)),
        (3, (0.5, 0.866, 0.0)),
        (6, (-0.5, -0.866, 0.0)),
        (7, (-1.0, 0.0, 0.0)),
        (8, (-0.5, 0.866, 0.0)),
        (9, (0.5, 0.866, 0.0)),
    ):
        hp = pts[idx] + 1.085 * _unit_vec(dv)
        n1.append(("H", float(hp[0]), float(hp[1]), float(hp[2])))
    o_pos = pts[1] + 1.37 * _unit_vec((0.5, -0.866, 0.0))
    oh = o_pos + 0.96 * _unit_vec((0.9, -0.2, 0.35))
    n1.append(("O", float(o_pos[0]), float(o_pos[1]), float(o_pos[2])))
    n1.append(("H", float(oh[0]), float(oh[1]), float(oh[2])))
    rot = (
        _rot_mat((0.0, 0.0, 1.0), 9.0)
        @ _rot_mat((0.0, 1.0, 0.0), 78.0)
        @ _rot_mat((1.0, 0.0, 0.0), 180.0)
    )
    off = np.array([0.0, -1.49, 0.0])
    n2: list[tuple[str, float, float, float]] = []
    for i, (el, x, y, z) in enumerate(n1):
        v = rot @ np.array([x, y, z]) + off
        if i == len(n1) - 1:
            v = v + np.array([0.15, 0.08, -0.25])
        n2.append((el, float(v[0]), float(v[1]), float(v[2])))
    return _fmt_xyz(n1 + n2)


def _build_naproxen_c1() -> str:
    """Build chiral (S)-naproxen (C14H14O3, 31 atoms, C1)."""
    r = 1.40
    s = r * math.sqrt(3.0) / 2.0
    pts = [
        np.array(p, dtype=np.float64)
        for p in (
            (0.0, 0.0, 0.0),
            (r, 0.0, 0.0),
            (1.5 * r, s, 0.0),
            (r, 2.0 * s, 0.0),
            (0.0, 2.0 * s, 0.0),
            (-0.5 * r, s, 0.0),
            (-1.5 * r, s, 0.0),
            (-2.0 * r, 2.0 * s, 0.0),
            (-1.5 * r, 3.0 * s, 0.0),
            (-0.5 * r, 3.0 * s, 0.0),
        )
    ]
    atoms: list[tuple[str, float, float, float]] = [
        ("C", float(p[0]), float(p[1]), float(p[2])) for p in pts
    ]
    for idx, dv in (
        (0, (-0.5, -0.866, 0.0)),
        (1, (0.5, -0.866, 0.0)),
        (3, (0.5, 0.866, 0.0)),
        (6, (-0.5, -0.866, 0.0)),
        (8, (-0.5, 0.866, 0.0)),
        (9, (0.5, 0.866, 0.0)),
    ):
        hp = pts[idx] + 1.085 * _unit_vec(dv)
        atoms.append(("H", float(hp[0]), float(hp[1]), float(hp[2])))
    o_pos = pts[7] + 1.37 * _unit_vec((-1.0, 0.0, 0.0))
    atoms.append(("O", float(o_pos[0]), float(o_pos[1]), float(o_pos[2])))
    _add_methyl(atoms, o_pos, (-0.5, 0.866, 0.2), bond_len=1.42)
    ca = pts[2] + 1.51 * _unit_vec((1.0, 0.0, 0.0))
    atoms.append(("C", float(ca[0]), float(ca[1]), float(ca[2])))
    ds = _tet_dirs((-1.0, 0.0, 0.0))
    hp = ca + 1.09 * ds[0]
    atoms.append(("H", float(hp[0]), float(hp[1]), float(hp[2])))
    _add_methyl(atoms, ca, ds[1])
    _add_carboxyl(atoms, ca, ds[2], phi=1.1)
    return _fmt_xyz(atoms)


def _build_co_porphyrin_c1() -> str:
    """Build ruffled C1 meso-methyl Co(II)-porphyrin aqua complex (C21CoH16N4O, 43 atoms)."""
    atoms: list[tuple[str, float, float, float]] = [("Co", 0.02, -0.01, 0.12)]
    base_ring = (
        ("N", 2.05, 0.00, 0.00),
        ("N", -2.05, 0.00, 0.00),
        ("N", 0.00, 2.05, 0.00),
        ("N", 0.00, -2.05, 0.00),
        ("C", 2.86, 1.11, 0.00),
        ("C", 2.86, -1.11, 0.00),
        ("C", -2.86, 1.11, 0.00),
        ("C", -2.86, -1.11, 0.00),
        ("C", 1.11, 2.86, 0.00),
        ("C", -1.11, 2.86, 0.00),
        ("C", 1.11, -2.86, 0.00),
        ("C", -1.11, -2.86, 0.00),
        ("C", 4.24, 0.68, 0.00),
        ("C", 4.24, -0.68, 0.00),
        ("C", -4.24, 0.68, 0.00),
        ("C", -4.24, -0.68, 0.00),
        ("C", 0.68, 4.24, 0.00),
        ("C", -0.68, 4.24, 0.00),
        ("C", 0.68, -4.24, 0.00),
        ("C", -0.68, -4.24, 0.00),
        ("C", 2.43, 2.43, 0.00),
        ("C", -2.43, 2.43, 0.00),
        ("C", 2.43, -2.43, 0.00),
        ("C", -2.43, -2.43, 0.00),
        ("H", 5.09, 1.35, 0.00),
        ("H", 5.09, -1.35, 0.00),
        ("H", -5.09, 1.35, 0.00),
        ("H", -5.09, -1.35, 0.00),
        ("H", 1.35, 5.09, 0.00),
        ("H", -1.35, 5.09, 0.00),
        ("H", 1.35, -5.09, 0.00),
        ("H", -1.35, -5.09, 0.00),
        ("H", 3.20, 3.20, 0.00),
        ("H", -3.20, 3.20, 0.00),
        ("H", 3.20, -3.20, 0.00),
        ("H", -3.20, -3.20, 0.00),
    )
    for i, (el, x, y, z) in enumerate(base_ring):
        dz = 0.14 * math.sin(2.0 * math.atan2(y, x) + 0.3)
        if i == 32:
            pos = np.array([x, y, z + dz])
            d = _unit_vec(pos)
            _add_methyl(atoms, pos - 1.08 * d, d, bond_len=1.51)
        else:
            atoms.append((el, x, y, z + dz))
    o_pos = np.array([0.08, -0.06, 2.22])
    atoms.append(("O", float(o_pos[0]), float(o_pos[1]), float(o_pos[2])))
    h1 = o_pos + np.array([0.78, 0.22, 0.52])
    h2 = o_pos + np.array([-0.42, 0.72, 0.48])
    atoms.append(("H", float(h1[0]), float(h1[1]), float(h1[2])))
    atoms.append(("H", float(h2[0]), float(h2[1]), float(h2[2])))
    return _fmt_xyz(atoms)


def _build_erythromycin_frag_c1() -> str:
    """Build chiral 14-membered macrolactone erythronolide core (61 atoms, C1)."""
    atoms: list[tuple[str, float, float, float]] = []
    ring: list[np.ndarray] = []
    for k in range(14):
        th = 2.0 * math.pi * k / 14.0
        r = 3.45 + 0.12 * math.cos(2.0 * th + 0.3)
        z = 0.32 * math.sin(2.0 * th + 0.25) + 0.16 * math.cos(3.0 * th - 0.4)
        ring.append(np.array([r * math.cos(th), r * math.sin(th), z]))
    avg = float(
        np.mean([np.linalg.norm(ring[(k + 1) % 14] - ring[k]) for k in range(14)])
    )
    ring = [p * (1.53 / avg) for p in ring]
    for k, pos in enumerate(ring):
        atoms.append(
            ("O" if k == 13 else "C", float(pos[0]), float(pos[1]), float(pos[2]))
        )
    out = _unit_vec(-(_unit_vec(ring[1] - ring[0]) + _unit_vec(ring[13] - ring[0])))
    co = ring[0] + 1.22 * out
    atoms.append(("O", float(co[0]), float(co[1]), float(co[2])))
    for k in range(1, 13):
        pos = ring[k]
        d1, d2 = _tet_dirs(ring[(k - 1) % 14] - pos, ring[(k + 1) % 14] - pos)
        rad = _unit_vec(np.array([pos[0], pos[1], 0.0]))
        if float(np.dot(d1, rad)) < float(np.dot(d2, rad)):
            d1, d2 = d2, d1
        tilt = _unit_vec(d1 + np.array([0.0, 0.0, 0.35 if k % 2 else -0.35]))
        if k in (1, 4, 7, 10):
            _add_methyl(atoms, pos, tilt)
            hp = pos + 1.09 * d2
            atoms.append(("H", float(hp[0]), float(hp[1]), float(hp[2])))
        elif k in (2, 5, 8, 11):
            _add_hydroxyl(atoms, pos, tilt, phi=0.7 * k)
            hp = pos + 1.09 * d2
            atoms.append(("H", float(hp[0]), float(hp[1]), float(hp[2])))
        elif k == 12:
            c1 = pos + 1.53 * tilt
            atoms.append(("C", float(c1[0]), float(c1[1]), float(c1[2])))
            ds = sorted(_tet_dirs(-tilt), key=lambda v: float(np.dot(v, rad)))
            for h_dir in (ds[0], ds[1]):
                hp = c1 + 1.09 * h_dir
                atoms.append(("H", float(hp[0]), float(hp[1]), float(hp[2])))
            _add_methyl(atoms, c1, ds[2])
            hp = pos + 1.09 * d2
            atoms.append(("H", float(hp[0]), float(hp[1]), float(hp[2])))
        else:
            for h_dir in (d1, d2):
                hp = pos + 1.09 * h_dir
                atoms.append(("H", float(hp[0]), float(hp[1]), float(hp[2])))
    return _fmt_xyz(atoms)


def _build_ala6_24h2o_c1() -> str:
    """Build C1 solvated Ala6 hexapeptide with 24 explicit water molecules (135 atoms)."""
    atoms = [
        (p[0], float(p[1]), float(p[2]), float(p[3]))
        for ln in _build_polyala(6).strip().splitlines()
        if (p := ln.split())
    ]
    cen = np.array([[x, y, z] for _, x, y, z in atoms]).mean(axis=0)
    rng = np.random.default_rng(3501)
    added = 0
    for _ in range(40000):
        if added >= 24:
            break
        v = _unit_vec(rng.normal(size=3))
        o_pos = cen + v * rng.uniform(4.5, 8.6) + rng.uniform(-2.0, 2.0, 3)
        cur = np.array([[x, y, z] for _, x, y, z in atoms])
        if float(np.min(np.linalg.norm(cur - o_pos, axis=1))) < 2.75:
            continue
        u1 = _unit_vec(rng.normal(size=3))
        ref = (
            np.array([1.0, 0.0, 0.0]) if abs(u1[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        )
        e1 = _unit_vec(np.cross(u1, ref))
        u2 = math.cos(math.radians(104.5)) * u1 + math.sin(math.radians(104.5)) * e1
        h1, h2 = o_pos + 0.96 * u1, o_pos + 0.96 * u2
        if (
            float(np.min(np.linalg.norm(cur - h1, axis=1))) < 1.85
            or float(np.min(np.linalg.norm(cur - h2, axis=1))) < 1.85
        ):
            continue
        atoms.append(("O", float(o_pos[0]), float(o_pos[1]), float(o_pos[2])))
        atoms.append(("H", float(h1[0]), float(h1[1]), float(h1[2])))
        atoms.append(("H", float(h2[0]), float(h2[1]), float(h2[2])))
        added += 1
    return _fmt_xyz(atoms)


def _build_ala4_12h2o_c1() -> str:
    """Build C1 solvated Ala4 tetrapeptide with 12 explicit water molecules (79 atoms)."""
    atoms = [
        (p[0], float(p[1]), float(p[2]), float(p[3]))
        for ln in _build_polyala(4).strip().splitlines()
        if (p := ln.split())
    ]
    cen = np.array([[x, y, z] for _, x, y, z in atoms]).mean(axis=0)
    rng = np.random.default_rng(3401)
    added = 0
    for _ in range(20000):
        if added >= 12:
            break
        v = _unit_vec(rng.normal(size=3))
        o_pos = cen + v * rng.uniform(4.2, 7.2) + rng.uniform(-1.5, 1.5, 3)
        cur = np.array([[x, y, z] for _, x, y, z in atoms])
        if float(np.min(np.linalg.norm(cur - o_pos, axis=1))) < 2.75:
            continue
        u1 = _unit_vec(rng.normal(size=3))
        ref = (
            np.array([1.0, 0.0, 0.0]) if abs(u1[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        )
        e1 = _unit_vec(np.cross(u1, ref))
        u2 = math.cos(math.radians(104.5)) * u1 + math.sin(math.radians(104.5)) * e1
        h1, h2 = o_pos + 0.96 * u1, o_pos + 0.96 * u2
        if (
            float(np.min(np.linalg.norm(cur - h1, axis=1))) < 1.85
            or float(np.min(np.linalg.norm(cur - h2, axis=1))) < 1.85
        ):
            continue
        atoms.append(("O", float(o_pos[0]), float(o_pos[1]), float(o_pos[2])))
        atoms.append(("H", float(h1[0]), float(h1[1]), float(h1[2])))
        atoms.append(("H", float(h2[0]), float(h2[1]), float(h2[2])))
        added += 1
    return _fmt_xyz(atoms)


def _build_pd_phosphane_c1() -> str:
    """Build C1 Pd(II) mixed-phosphane complex [Pd(PPh3)(PMePh2)(Cl)(Et)] (70 atoms)."""
    atoms: list[tuple[str, float, float, float]] = [("Pd", 0.0, 0.0, 0.0)]
    p1 = np.array([2.32, 0.08, 0.05])
    p2 = np.array([-2.30, 0.12, -0.08])
    cl = np.array([0.05, 2.34, 0.14])
    ce1 = np.array([-0.06, -2.06, -0.12])
    atoms.append(("P", float(p1[0]), float(p1[1]), float(p1[2])))
    atoms.append(("P", float(p2[0]), float(p2[1]), float(p2[2])))
    atoms.append(("Cl", float(cl[0]), float(cl[1]), float(cl[2])))
    atoms.append(("C", float(ce1[0]), float(ce1[1]), float(ce1[2])))
    de = _tet_dirs(-_unit_vec(ce1))
    for h_dir in (de[0], de[1]):
        hp = ce1 + 1.09 * h_dir
        atoms.append(("H", float(hp[0]), float(hp[1]), float(hp[2])))
    _add_methyl(atoms, ce1, de[2])
    for k, dv in enumerate(_tet_dirs(-_unit_vec(p1))):
        _add_phenyl(atoms, p1, dv, twist=0.45 + 0.9 * k)
    d2 = _tet_dirs(-_unit_vec(p2))
    _add_methyl(atoms, p2, d2[0], bond_len=1.84)
    _add_phenyl(atoms, p2, d2[1], twist=0.3)
    _add_phenyl(atoms, p2, d2[2], twist=1.4)
    return _fmt_xyz(atoms)


def _build_water_24_etoh_c1() -> str:
    """Build C1 disordered cluster of 24 H2O and 1 ethanol (81 atoms)."""
    atoms: list[tuple[str, float, float, float]] = [
        ("C", 0.0, 0.0, 0.0),
        ("C", 1.52, 0.0, 0.0),
    ]
    for dv in _tet_dirs((1.0, 0.0, 0.0)):
        hp = 1.09 * dv
        atoms.append(("H", float(hp[0]), float(hp[1]), float(hp[2])))
    d1 = _tet_dirs((-1.0, 0.0, 0.0))
    c2 = np.array([1.52, 0.0, 0.0])
    for h_dir in (d1[0], d1[1]):
        hp = c2 + 1.09 * h_dir
        atoms.append(("H", float(hp[0]), float(hp[1]), float(hp[2])))
    _add_hydroxyl(atoms, c2, d1[2], bond_len=1.43, phi=0.7)
    rng = np.random.default_rng(3402)
    added = 0
    for _ in range(30000):
        if added >= 24:
            break
        o_pos = rng.normal(scale=3.4, size=3)
        cur = np.array([[x, y, z] for _, x, y, z in atoms])
        if float(np.min(np.linalg.norm(cur - o_pos, axis=1))) < 2.75:
            continue
        u1 = _unit_vec(rng.normal(size=3))
        ref = (
            np.array([1.0, 0.0, 0.0]) if abs(u1[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        )
        e1 = _unit_vec(np.cross(u1, ref))
        u2 = math.cos(math.radians(104.5)) * u1 + math.sin(math.radians(104.5)) * e1
        h1, h2 = o_pos + 0.96 * u1, o_pos + 0.96 * u2
        if (
            float(np.min(np.linalg.norm(cur - h1, axis=1))) < 1.85
            or float(np.min(np.linalg.norm(cur - h2, axis=1))) < 1.85
        ):
            continue
        atoms.append(("O", float(o_pos[0]), float(o_pos[1]), float(o_pos[2])))
        atoms.append(("H", float(h1[0]), float(h1[1]), float(h1[2])))
        atoms.append(("H", float(h2[0]), float(h2[1]), float(h2[2])))
        added += 1
    return _fmt_xyz(atoms)


def _build_ala5_30h2o_c1() -> str:
    """Build C1 solvated Ala5 pentapeptide with 30 explicit water molecules (143 atoms)."""
    atoms = [
        (p[0], float(p[1]), float(p[2]), float(p[3]))
        for ln in _build_polyala(5).strip().splitlines()
        if (p := ln.split())
    ]
    cen = np.array([[x, y, z] for _, x, y, z in atoms]).mean(axis=0)
    rng = np.random.default_rng(3601)
    added = 0
    for _ in range(50000):
        if added >= 30:
            break
        v = _unit_vec(rng.normal(size=3))
        o_pos = cen + v * rng.uniform(4.2, 9.2) + rng.uniform(-2.0, 2.0, 3)
        cur = np.array([[x, y, z] for _, x, y, z in atoms])
        if float(np.min(np.linalg.norm(cur - o_pos, axis=1))) < 2.75:
            continue
        d1 = _unit_vec(rng.normal(size=3))
        d2 = _unit_vec(np.cross(d1, rng.normal(size=3)))
        h1 = o_pos + 0.96 * d1
        h2 = o_pos + 0.96 * (
            np.cos(np.radians(104.5)) * d1 + np.sin(np.radians(104.5)) * d2
        )
        if (
            float(np.min(np.linalg.norm(cur - h1, axis=1))) < 1.95
            or float(np.min(np.linalg.norm(cur - h2, axis=1))) < 1.95
        ):
            continue
        atoms.extend(
            [
                ("O", float(o_pos[0]), float(o_pos[1]), float(o_pos[2])),
                ("H", float(h1[0]), float(h1[1]), float(h1[2])),
                ("H", float(h2[0]), float(h2[1]), float(h2[2])),
            ]
        )
        added += 1
    return _fmt_xyz(atoms)


def _build_meoh_100_c1() -> str:
    """Build C1 disordered 100-methanol frontier cluster (600 atoms)."""
    base: list[tuple[str, float, float, float]] = [
        ("C", 0.0, 0.0, 0.0),
        ("O", 1.425, 0.0, 0.0),
    ]
    for dv in _tet_dirs((1.0, 0.0, 0.0)):
        hp = 1.09 * dv
        base.append(("H", float(hp[0]), float(hp[1]), float(hp[2])))
    base.append(("H", 1.76, 0.89, 0.12))
    bc = np.array([[x, y, z] for _, x, y, z in base])
    bc -= bc.mean(axis=0)
    els = [e for e, _, _, _ in base]
    rng = np.random.default_rng(3602)
    atoms: list[tuple[str, float, float, float]] = []
    centers: list[np.ndarray] = []
    for _ in range(200000):
        if len(centers) >= 100:
            break
        pos = rng.uniform(-11.5, 11.5, size=3)
        if (
            centers
            and float(np.min(np.linalg.norm(np.array(centers) - pos, axis=1))) < 3.55
        ):
            continue
        ax = _unit_vec(rng.normal(size=3))
        rmat = _rot_mat(ax, float(rng.uniform(0.0, 360.0)))
        pts = (bc @ rmat.T) + pos
        if atoms:
            cur = np.array([[x, y, z] for _, x, y, z in atoms])
            if (
                float(
                    np.min(np.linalg.norm(cur[:, None, :] - pts[None, :, :], axis=-1))
                )
                < 1.85
            ):
                continue
        centers.append(pos)
        for el, pt in zip(els, pts):
            atoms.append((el, float(pt[0]), float(pt[1]), float(pt[2])))
    return _fmt_xyz(atoms)


def _build_ala7_45h2o_c1() -> str:
    """Build C1 solvated Ala7 heptapeptide with 45 explicit water molecules (208 atoms)."""
    atoms = [
        (p[0], float(p[1]), float(p[2]), float(p[3]))
        for ln in _build_polyala(7).strip().splitlines()
        if (p := ln.split())
    ]
    cen = np.array([[x, y, z] for _, x, y, z in atoms]).mean(axis=0)
    rng = np.random.default_rng(3701)
    added = 0
    for _ in range(80000):
        if added >= 45:
            break
        v = _unit_vec(rng.normal(size=3))
        o_pos = cen + v * rng.uniform(4.5, 11.0) + rng.uniform(-2.5, 2.5, 3)
        cur = np.array([[x, y, z] for _, x, y, z in atoms])
        if float(np.min(np.linalg.norm(cur - o_pos, axis=1))) < 2.75:
            continue
        d1 = _unit_vec(rng.normal(size=3))
        d2 = _unit_vec(np.cross(d1, rng.normal(size=3)))
        h1 = o_pos + 0.96 * d1
        h2 = o_pos + 0.96 * (
            np.cos(np.radians(104.5)) * d1 + np.sin(np.radians(104.5)) * d2
        )
        if (
            float(np.min(np.linalg.norm(cur - h1, axis=1))) < 1.95
            or float(np.min(np.linalg.norm(cur - h2, axis=1))) < 1.95
        ):
            continue
        atoms.extend(
            [
                ("O", float(o_pos[0]), float(o_pos[1]), float(o_pos[2])),
                ("H", float(h1[0]), float(h1[1]), float(h1[2])),
                ("H", float(h2[0]), float(h2[1]), float(h2[2])),
            ]
        )
        added += 1
    return _fmt_xyz(atoms)


def _build_acetonitrile_105_c1() -> str:
    """Build C1 disordered 105-acetonitrile frontier solvent cluster (630 atoms)."""
    base: list[tuple[str, float, float, float]] = [
        ("C", 0.0, 0.0, 0.0),
        ("C", 1.458, 0.0, 0.0),
        ("N", 2.615, 0.0, 0.0),
    ]
    for dv in _tet_dirs((1.0, 0.0, 0.0)):
        hp = 1.09 * dv
        base.append(("H", float(hp[0]), float(hp[1]), float(hp[2])))
    bc = np.array([[x, y, z] for _, x, y, z in base])
    bc -= bc.mean(axis=0)
    els = [e for e, _, _, _ in base]
    rng = np.random.default_rng(3702)
    atoms: list[tuple[str, float, float, float]] = []
    centers: list[np.ndarray] = []
    for _ in range(250000):
        if len(centers) >= 105:
            break
        pos = rng.uniform(-12.5, 12.5, size=3)
        if (
            centers
            and float(np.min(np.linalg.norm(np.array(centers) - pos, axis=1))) < 3.85
        ):
            continue
        ax = _unit_vec(rng.normal(size=3))
        rmat = _rot_mat(ax, float(rng.uniform(0.0, 360.0)))
        pts = (bc @ rmat.T) + pos
        if atoms:
            cur = np.array([[x, y, z] for _, x, y, z in atoms])
            if (
                float(
                    np.min(np.linalg.norm(cur[:, None, :] - pts[None, :, :], axis=-1))
                )
                < 1.90
            ):
                continue
        centers.append(pos)
        for el, pt in zip(els, pts):
            atoms.append((el, float(pt[0]), float(pt[1]), float(pt[2])))
    return _fmt_xyz(atoms)


def _build_ethanol_80_c1() -> str:
    """Build C1 disordered 80-ethanol cluster (720 atoms) for frontier scaling."""
    base: list[tuple[str, float, float, float]] = [
        ("C", 0.0, 0.0, 0.0),
        ("C", 1.52, 0.0, 0.0),
    ]
    for dv in _tet_dirs((1.0, 0.0, 0.0)):
        hp = 1.09 * dv
        base.append(("H", float(hp[0]), float(hp[1]), float(hp[2])))
    d1 = _tet_dirs((-1.0, 0.0, 0.0))
    c2 = np.array([1.52, 0.0, 0.0])
    for h_dir in (d1[0], d1[1]):
        hp = c2 + 1.09 * h_dir
        base.append(("H", float(hp[0]), float(hp[1]), float(hp[2])))
    _add_hydroxyl(base, c2, d1[2], bond_len=1.43, phi=0.7)
    bc = np.array([[x, y, z] for _, x, y, z in base])
    bc -= bc.mean(axis=0)
    be = [el for el, _, _, _ in base]
    rng = np.random.default_rng(3403)
    atoms: list[tuple[str, float, float, float]] = []
    for ix in range(4):
        for iy in range(4):
            for iz in range(5):
                cen = np.array([ix * 5.2, iy * 5.2, iz * 5.2]) + rng.uniform(
                    -0.45, 0.45, 3
                )
                rot = _rot_mat(rng.normal(size=3), float(rng.uniform(0.0, 360.0)))
                pts = (bc @ rot.T) + cen
                for el, pt in zip(be, pts):
                    atoms.append((el, float(pt[0]), float(pt[1]), float(pt[2])))
    return _fmt_xyz(atoms)


def _build_s_4_f_mandelate_et_c1() -> str:
    """Build 25-atom chiral C1 ethyl (S)-4-fluoromandelate (C10H11FO3)."""
    atoms: list[tuple[str, float, float, float]] = []
    ca = np.array([0.0, 0.0, 0.0])
    atoms.append(("C", float(ca[0]), float(ca[1]), float(ca[2])))
    d_ph = _unit_vec((1.0, 0.12, -0.08))
    d_co = _unit_vec((-0.38, 0.92, 0.14))
    d_oh = _unit_vec((-0.34, -0.52, 0.78))
    d_h = _unit_vec((-0.32, -0.54, -0.77))
    h_pos = ca + 1.09 * d_h
    atoms.append(("H", float(h_pos[0]), float(h_pos[1]), float(h_pos[2])))
    o_h = ca + 1.43 * d_oh
    atoms.append(("O", float(o_h[0]), float(o_h[1]), float(o_h[2])))
    h_oh = o_h + 0.97 * _unit_vec((0.25, -0.78, 0.57))
    atoms.append(("H", float(h_oh[0]), float(h_oh[1]), float(h_oh[2])))
    u = d_ph
    v = _unit_vec(np.cross(u, np.array([0.15, 0.22, 0.96])))
    c1 = ca + 1.52 * u
    r_cc = 1.395
    center = c1 + r_cc * u
    for k in range(6):
        ang = math.radians(180 + k * 60)
        p = center + r_cc * (math.cos(ang) * u + math.sin(ang) * v)
        atoms.append(("C", float(p[0]), float(p[1]), float(p[2])))
        radial = _unit_vec(p - center)
        if k == 3:
            fp = p + 1.35 * radial
            atoms.append(("F", float(fp[0]), float(fp[1]), float(fp[2])))
        elif k != 0:
            hp = p + 1.08 * radial
            atoms.append(("H", float(hp[0]), float(hp[1]), float(hp[2])))
    c_carb = ca + 1.52 * d_co
    atoms.append(("C", float(c_carb[0]), float(c_carb[1]), float(c_carb[2])))
    u2 = d_co
    v2 = _unit_vec(np.cross(u2, np.array([0.05, -0.18, 0.98])))
    w2 = np.cross(u2, v2)
    o_dbl = c_carb + 1.21 * _unit_vec(0.5 * u2 + 0.866 * v2)
    atoms.append(("O", float(o_dbl[0]), float(o_dbl[1]), float(o_dbl[2])))
    d_oest = _unit_vec(0.5 * u2 - 0.866 * v2 + 0.12 * w2)
    o_est = c_carb + 1.35 * d_oest
    atoms.append(("O", float(o_est[0]), float(o_est[1]), float(o_est[2])))
    d_et1 = _unit_vec(0.75 * d_oest + 0.55 * u2 - 0.36 * w2)
    c_et1 = o_est + 1.44 * d_et1
    atoms.append(("C", float(c_et1[0]), float(c_et1[1]), float(c_et1[2])))
    t1, t2, t3 = _tet_dirs(-d_et1)
    h1 = c_et1 + 1.09 * t1
    h2 = c_et1 + 1.09 * t2
    atoms.append(("H", float(h1[0]), float(h1[1]), float(h1[2])))
    atoms.append(("H", float(h2[0]), float(h2[1]), float(h2[2])))
    _add_methyl(atoms, c_et1, t3)
    return _fmt_xyz(atoms)


def _build_helix_protein(
    seq: str,
    n_water: int = 0,
    seed: float = 1.0,
    prepend_ligand: bool = False,
) -> str:
    """Build rotamer-packed C1 alpha-helical polypeptide with optional bound active-site ligand and waters."""
    phi_deg = -57.0
    psi_deg = -47.0
    atoms: list[tuple[str, float, float, float]] = []
    n_pos = np.array([0.0, 0.0, 0.0])
    ca_prev = np.array([-2.20, 1.25, 0.0])
    c_prev = np.array([-1.33, 0.0, 0.0])
    o_prev = np.array([-1.95, -1.05, 0.0])
    for idx, res in enumerate(seq):
        if idx == 0:
            ca_pos = np.array([1.46, 0.0, 0.0])
            c_pos = np.array([2.01, 1.42, 0.0])
            h1, h2, _ = _tet_dirs(_unit_vec(ca_pos - n_pos))
            atoms.append(("N", float(n_pos[0]), float(n_pos[1]), float(n_pos[2])))
            p1 = n_pos + 1.01 * h1
            p2 = n_pos + 1.01 * h2
            atoms.append(("H", float(p1[0]), float(p1[1]), float(p1[2])))
            atoms.append(("H", float(p2[0]), float(p2[1]), float(p2[2])))
        else:
            n_pos = np.array(
                _nerf_pos(ca_prev, c_prev, o_prev, 1.33, 116.2, psi_deg + 180.0)
            )
            ca_pos = np.array(_nerf_pos(c_prev, o_prev, n_pos, 1.46, 121.7, 180.0))
            c_pos = np.array(_nerf_pos(o_prev, n_pos, ca_pos, 1.52, 111.2, phi_deg))
            atoms.append(("N", float(n_pos[0]), float(n_pos[1]), float(n_pos[2])))
            h_dir = _unit_vec(-_unit_vec(c_prev - n_pos) - _unit_vec(ca_pos - n_pos))
            hp = n_pos + 1.01 * h_dir
            atoms.append(("H", float(hp[0]), float(hp[1]), float(hp[2])))
        o_pos = np.array(_nerf_pos(n_pos, ca_pos, c_pos, 1.23, 120.8, psi_deg))
        atoms.append(("C", float(ca_pos[0]), float(ca_pos[1]), float(ca_pos[2])))
        d1 = _unit_vec(n_pos - ca_pos)
        d2 = _unit_vec(c_pos - ca_pos)
        s1, s2 = _tet_dirs(d1, d2)
        if float(np.dot(np.cross(d1, d2), s1)) < 0.0:
            s1, s2 = s2, s1
        ha = ca_pos + 1.09 * s2
        atoms.append(("H", float(ha[0]), float(ha[1]), float(ha[2])))
        if res == "G":
            hg = ca_pos + 1.09 * s1
            atoms.append(("H", float(hg[0]), float(hg[1]), float(hg[2])))
        elif res == "A":
            _add_methyl(atoms, ca_pos, s1)
        else:
            cb = ca_pos + 1.53 * s1
            sc_base: list[tuple[str, float, float, float]] = []
            t1, t2, t3 = _tet_dirs(-s1)
            if res == "S":
                hb1 = cb + 1.09 * t1
                hb2 = cb + 1.09 * t2
                sc_base.append(("H", float(hb1[0]), float(hb1[1]), float(hb1[2])))
                sc_base.append(("H", float(hb2[0]), float(hb2[1]), float(hb2[2])))
                _add_hydroxyl(sc_base, cb, t3)
            elif res == "V":
                hb1 = cb + 1.09 * t1
                sc_base.append(("H", float(hb1[0]), float(hb1[1]), float(hb1[2])))
                _add_methyl(sc_base, cb, t2)
                _add_methyl(sc_base, cb, t3)
            elif res == "L":
                hb1 = cb + 1.09 * t1
                hb2 = cb + 1.09 * t2
                sc_base.append(("H", float(hb1[0]), float(hb1[1]), float(hb1[2])))
                sc_base.append(("H", float(hb2[0]), float(hb2[1]), float(hb2[2])))
                cg = cb + 1.53 * t3
                sc_base.append(("C", float(cg[0]), float(cg[1]), float(cg[2])))
                u1, u2, u3 = _tet_dirs(-t3)
                hg1 = cg + 1.09 * u1
                sc_base.append(("H", float(hg1[0]), float(hg1[1]), float(hg1[2])))
                _add_methyl(sc_base, cg, u2)
                _add_methyl(sc_base, cg, u3)
            elif res == "D":
                hb1 = cb + 1.09 * t1
                hb2 = cb + 1.09 * t2
                sc_base.append(("H", float(hb1[0]), float(hb1[1]), float(hb1[2])))
                sc_base.append(("H", float(hb2[0]), float(hb2[1]), float(hb2[2])))
                _add_carboxyl(sc_base, cb, t3)
            elif res == "F":
                hb1 = cb + 1.09 * t1
                hb2 = cb + 1.09 * t2
                sc_base.append(("H", float(hb1[0]), float(hb1[1]), float(hb1[2])))
                sc_base.append(("H", float(hb2[0]), float(hb2[1]), float(hb2[2])))
                _add_phenyl(sc_base, cb, t3)
            existing = np.array(
                [[x, y, z] for _, x, y, z in atoms] + [list(c_pos), list(o_pos)]
            )
            best_sc = sc_base
            best_d = -1.0
            for deg in range(0, 360, 30):
                rmat = _rot_mat(s1, float(deg))
                rot_sc: list[tuple[str, float, float, float]] = []
                for el, x, y, z in sc_base:
                    rp = cb + rmat @ (np.array([x, y, z]) - cb)
                    rot_sc.append((el, float(rp[0]), float(rp[1]), float(rp[2])))
                pts_sc = np.array([[x, y, z] for _, x, y, z in rot_sc])
                dmin = float(
                    np.min(
                        np.linalg.norm(
                            pts_sc[:, None, :] - existing[None, :, :], axis=-1
                        )
                    )
                )
                if dmin > best_d:
                    best_d = dmin
                    best_sc = rot_sc
            atoms.append(("C", float(cb[0]), float(cb[1]), float(cb[2])))
            atoms.extend(best_sc)
        atoms.append(("C", float(c_pos[0]), float(c_pos[1]), float(c_pos[2])))
        atoms.append(("O", float(o_pos[0]), float(o_pos[1]), float(o_pos[2])))
        if idx == len(seq) - 1:
            d_oh = _unit_vec(-_unit_vec(ca_pos - c_pos) - _unit_vec(o_pos - c_pos))
            _add_hydroxyl(atoms, c_pos, d_oh)
        ca_prev, c_prev, o_prev = ca_pos, c_pos, o_pos

    if prepend_ligand:
        pts_prot = np.array([[x, y, z] for _, x, y, z in atoms])
        ctr = pts_prot.mean(axis=0)
        rad_max = float(np.max(np.linalg.norm(pts_prot - ctr, axis=1)))
        lig_origin = ctr + np.array([rad_max + 3.4, 0.8, -0.6])
        lig_tmpl = [
            ("C", 0.00, 0.00, 0.00),
            ("O", 1.22, 0.08, 0.04),
            ("N", -0.69, 1.16, -0.08),
            ("H", -0.14, 2.01, -0.11),
            ("H", -1.69, 1.15, -0.06),
            ("C", -0.78, -1.30, 0.08),
            ("H", -1.85, -1.14, 0.16),
            ("H", -0.46, -1.86, 0.96),
            ("H", -0.58, -1.91, -0.80),
            ("O", 3.12, 1.15, 0.55),
            ("H", 2.48, 0.65, 0.05),
            ("H", 3.86, 0.56, 0.68),
        ]
        lig_atoms = [
            (
                el,
                float(lig_origin[0] + x),
                float(lig_origin[1] + y),
                float(lig_origin[2] + z),
            )
            for el, x, y, z in lig_tmpl
        ]
        atoms = lig_atoms + atoms

    if n_water > 0:
        arr = np.array([[x, y, z] for _, x, y, z in atoms], dtype=float)
        ctr = arr.mean(axis=0)
        rad_max = float(np.max(np.linalg.norm(arr - ctr, axis=1)))
        ga = math.pi * (3.0 - math.sqrt(5.0))
        n_placed = len(arr)
        placed = np.empty((n_placed + 3 * n_water, 3), dtype=float)
        placed[:n_placed] = arr
        cos_w = math.cos(math.radians(104.5))
        sin_w = math.sin(math.radians(104.5))
        ref_v = np.array([0.31, 0.73, 0.61])
        k = 0
        attempt = 0
        while k < n_water:
            r = rad_max + 2.6 + 2.95 * (attempt // 48)
            j = attempt % 48
            z = 1.0 - 2.0 * (j + 0.5) / 48.0
            rr = math.sqrt(max(0.0, 1.0 - z * z))
            th = ga * (attempt + 1) + 0.41 * seed
            pos = (
                ctr
                + r * np.array([rr * math.cos(th), rr * math.sin(th), z])
                + np.array(
                    [
                        0.18 * math.sin(attempt * 1.7),
                        0.22 * math.cos(attempt * 2.3),
                        0.16 * math.sin(attempt * 3.1),
                    ]
                )
            )
            attempt += 1
            cur = placed[:n_placed]
            d_o = cur - pos
            if float(np.min(np.einsum("ij,ij->i", d_o, d_o))) < 2.65 * 2.65:
                continue
            u1 = _unit_vec(
                (
                    math.sin(k * 1.3 + 0.4),
                    math.cos(k * 2.1 + 0.7),
                    math.sin(k * 0.9 + 1.1),
                )
            )
            u2 = _unit_vec(np.cross(u1, ref_v))
            h1 = pos + 0.96 * u1
            h2 = pos + 0.96 * (cos_w * u1 + sin_w * u2)
            d_h1 = cur - h1
            if float(np.min(np.einsum("ij,ij->i", d_h1, d_h1))) < 1.8 * 1.8:
                continue
            d_h2 = cur - h2
            if float(np.min(np.einsum("ij,ij->i", d_h2, d_h2))) < 1.8 * 1.8:
                continue
            atoms.append(("O", float(pos[0]), float(pos[1]), float(pos[2])))
            atoms.append(("H", float(h1[0]), float(h1[1]), float(h1[2])))
            atoms.append(("H", float(h2[0]), float(h2[1]), float(h2[2])))
            placed[n_placed] = pos
            placed[n_placed + 1] = h1
            placed[n_placed + 2] = h2
            n_placed += 3
            k += 1
    return _fmt_xyz(atoms)


def _build_p1_supercell(
    a_bohr: float,
    base_atoms: list[tuple[str, tuple[float, float, float]]],
    nx: int,
    ny: int,
    nz: int,
    jitter: tuple[float, float, float],
    masses_map: dict[str, float],
    shear: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ],
) -> tuple[
    str, list[list[float]], list[tuple[str, tuple[float, float, float]]], list[float]
]:
    """Build a distorted triclinic P1 periodic supercell with zero point symmetry."""
    bohr_ang = 0.529177210903
    lat = [
        [nx * a_bohr + shear[0][0], shear[0][1], shear[0][2]],
        [shear[1][0], ny * a_bohr + shear[1][1], shear[1][2]],
        [shear[2][0], shear[2][1], nz * a_bohr + shear[2][2]],
    ]
    atoms_bohr: list[tuple[str, tuple[float, float, float]]] = []
    masses: list[float] = []
    xyz_lines: list[str] = []
    k = 0
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                for el, (fx, fy, fz) in base_atoms:
                    k += 1
                    u = (ix + fx) / nx
                    v = (iy + fy) / ny
                    w = (iz + fz) / nz
                    px = (
                        u * lat[0][0]
                        + v * lat[1][0]
                        + w * lat[2][0]
                        + jitter[0] * math.sin(k * 1.3)
                    )
                    py = (
                        u * lat[0][1]
                        + v * lat[1][1]
                        + w * lat[2][1]
                        + jitter[1] * math.cos(k * 1.7)
                    )
                    pz = (
                        u * lat[0][2]
                        + v * lat[1][2]
                        + w * lat[2][2]
                        + jitter[2] * math.sin(k * 2.1)
                    )
                    atoms_bohr.append((el, (round(px, 5), round(py, 5), round(pz, 5))))
                    masses.append(masses_map[el])
                    xyz_lines.append(
                        f"{el:2s} {px * bohr_ang:10.5f} {py * bohr_ang:10.5f} {pz * bohr_ang:10.5f}"
                    )
    return "\n".join(xyz_lines), lat, atoms_bohr, masses


def _build_mg_kinase_solv() -> str:
    """Build a C1 solvated Mg(II) kinase active-site metalloprotein (292 atoms)."""
    qm_core = [
        ("Mg", 0.000, 0.000, 0.000),
        ("O", 1.920, 0.120, 0.080),
        ("H", 2.550, 0.820, 0.220),
        ("O", -1.910, -0.100, 0.090),
        ("H", -2.540, -0.800, 0.250),
        ("N", 0.080, 2.140, -0.120),
        ("H", 0.920, 2.550, -0.520),
        ("H", -0.700, 2.580, -0.580),
        ("H", 0.060, 2.440, 0.840),
        ("N", -0.090, -2.120, -0.140),
        ("H", -0.930, -2.530, -0.540),
        ("H", 0.690, -2.560, -0.600),
        ("H", -0.070, -2.420, 0.820),
        ("O", 0.120, 0.180, 2.160),
        ("H", 0.860, 0.520, 2.680),
        ("H", -0.640, 0.480, 2.660),
    ]
    helix = _build_helix_protein(
        "AVLGSDFAVGSL", n_water=38, seed=13.0, prepend_ligand=False
    )
    lines = [f"{el:2s} {x:10.5f} {y:10.5f} {z:10.5f}" for el, x, y, z in qm_core]
    for ln in helix.strip().splitlines():
        parts = ln.split()
        x, y, z = float(parts[1]) + 7.5, float(parts[2]) + 1.2, float(parts[3]) - 0.8
        lines.append(f"{parts[0]:2s} {x:10.5f} {y:10.5f} {z:10.5f}")
    return "\n".join(lines)


_SI16_XYZ, _SI16_LAT, _SI16_ATOMS, _SI16_MASS = _build_p1_supercell(
    10.26,
    [
        ("Si", (0.0, 0.0, 0.0)),
        ("Si", (0.25, 0.25, 0.25)),
        ("Si", (0.0, 0.5, 0.5)),
        ("Si", (0.25, 0.75, 0.75)),
        ("Si", (0.5, 0.0, 0.5)),
        ("Si", (0.75, 0.25, 0.75)),
        ("Si", (0.5, 0.5, 0.0)),
        ("Si", (0.75, 0.75, 0.25)),
    ],
    2,
    1,
    1,
    (0.07, 0.06, 0.05),
    {"Si": 28.085},
    ((0.0, 0.25, -0.18), (0.19, 0.0, 0.22), (-0.21, 0.16, 0.0)),
)
_SI32_XYZ, _SI32_LAT, _SI32_ATOMS, _SI32_MASS = _build_p1_supercell(
    10.26,
    [
        ("Si", (0.0, 0.0, 0.0)),
        ("Si", (0.25, 0.25, 0.25)),
        ("Si", (0.0, 0.5, 0.5)),
        ("Si", (0.25, 0.75, 0.75)),
        ("Si", (0.5, 0.0, 0.5)),
        ("Si", (0.75, 0.25, 0.75)),
        ("Si", (0.5, 0.5, 0.0)),
        ("Si", (0.75, 0.75, 0.25)),
    ],
    2,
    2,
    1,
    (0.06, 0.05, 0.04),
    {"Si": 28.085},
    ((0.0, 0.25, -0.18), (0.19, 0.0, 0.22), (-0.21, 0.16, 0.0)),
)
_LIF16_XYZ, _LIF16_LAT, _LIF16_ATOMS, _LIF16_MASS = _build_p1_supercell(
    7.60,
    [
        ("Li", (0.0, 0.0, 0.0)),
        ("Li", (0.0, 0.5, 0.5)),
        ("Li", (0.5, 0.0, 0.5)),
        ("Li", (0.5, 0.5, 0.0)),
        ("F", (0.5, 0.0, 0.0)),
        ("F", (0.0, 0.5, 0.0)),
        ("F", (0.0, 0.0, 0.5)),
        ("F", (0.5, 0.5, 0.5)),
    ],
    2,
    1,
    1,
    (0.38, 0.34, 0.31),
    {"Li": 6.941, "F": 18.998},
    ((0.0, 0.22, -0.16), (0.18, 0.0, 0.23), (-0.20, 0.15, 0.0)),
)
_ALP16_XYZ, _ALP16_LAT, _ALP16_ATOMS, _ALP16_MASS = _build_p1_supercell(
    10.30,
    [
        ("Al", (0.0, 0.0, 0.0)),
        ("Al", (0.0, 0.5, 0.5)),
        ("Al", (0.5, 0.0, 0.5)),
        ("Al", (0.5, 0.5, 0.0)),
        ("P", (0.25, 0.25, 0.25)),
        ("P", (0.25, 0.75, 0.75)),
        ("P", (0.75, 0.25, 0.75)),
        ("P", (0.75, 0.75, 0.25)),
    ],
    2,
    1,
    1,
    (0.07, 0.06, 0.05),
    {"Al": 26.982, "P": 30.974},
    ((0.0, 0.24, -0.18), (0.19, 0.0, 0.26), (-0.22, 0.17, 0.0)),
)


MOLECULES: tuple[MoleculeSpec, ...] = (
    MoleculeSpec(
        name="h2",
        tier="tiny",
        atoms="""
H 0.0000 0.0000 0.0000
H 0.0000 0.0000 0.7414
""",
        tags=frozenset(("closed_shell", "diatomic")),
    ),
    MoleculeSpec(
        name="hf",
        tier="tiny",
        atoms="""
H 0.0000 0.0000 0.0000
F 0.0000 0.0000 0.9168
""",
        tags=frozenset(("closed_shell", "diatomic", "polar")),
    ),
    MoleculeSpec(
        name="h2o",
        tier="tiny",
        atoms="""
O  0.0000  0.0000  0.1173
H  0.0000  0.7572 -0.4692
H  0.0000 -0.7572 -0.4692
""",
        tags=frozenset(("closed_shell", "hbond", "polar")),
        extra={"mlip_aimd": True},
    ),
    MoleculeSpec(
        name="oh_rad",
        tier="tiny",
        atoms="""
O 0.0000 0.0000 0.0000
H 0.0000 0.0000 0.9697
""",
        spin=1,
        tags=frozenset(("open_shell", "radical")),
    ),
    MoleculeSpec(
        name="o2_trip",
        basis="def2-qzvp",
        tier="tiny",
        atoms="""
O 0.0000 0.0000 -0.6037
O 0.0000 0.0000 0.6037
""",
        spin=2,
        tags=frozenset(("open_shell", "triplet")),
    ),
    MoleculeSpec(
        name="nh3",
        tier="tiny",
        atoms="""
N  0.0000  0.0000  0.1128
H  0.0000  0.9377 -0.2631
H  0.8121 -0.4689 -0.2631
H -0.8121 -0.4689 -0.2631
""",
        tags=frozenset(("closed_shell", "polar")),
    ),
    MoleculeSpec(
        name="ch4",
        tier="tiny",
        atoms="""
C  0.0000  0.0000  0.0000
H  0.6291  0.6291  0.6291
H -0.6291 -0.6291  0.6291
H -0.6291  0.6291 -0.6291
H  0.6291 -0.6291 -0.6291
""",
        tags=frozenset(("alkane", "closed_shell")),
    ),
    MoleculeSpec(
        name="hcn_ts",
        basis="aug-cc-pvtz",
        tier="tiny",
        atoms="""
C  0.0000  0.0000 -0.5900
N  0.0000  0.0000  0.6000
H  1.1200  0.0000 -0.1200
""",
        tags=frozenset(("closed_shell", "ts_guess")),
    ),
    MoleculeSpec(
        name="no_rad",
        basis="daug-cc-pvdz",
        tier="tiny",
        atoms="""
N 0.0000 0.0000 -0.5754
O 0.0000 0.0000 0.5754
""",
        spin=1,
        tags=frozenset(("diatomic", "open_shell", "radical")),
    ),
    MoleculeSpec(
        name="he2_dimer",
        basis="def2-tzvpd",
        tier="tiny",
        atoms="""
He 0.0000 0.0000 0.0000
He 0.0000 0.0000 2.9700
""",
        tags=frozenset(("closed_shell", "dimer", "dispersion", "nc", "noble_gas")),
        extra={"frags": (1, 1)},
    ),
    MoleculeSpec(
        name="c2h4",
        basis="def2-tzvp",
        tier="small",
        atoms="""
C  0.0000  0.0000  0.6650
C  0.0000  0.0000 -0.6650
H  0.0000  0.9230  1.2380
H  0.0000 -0.9230  1.2380
H  0.0000  0.9230 -1.2380
H  0.0000 -0.9230 -1.2380
""",
        tags=frozenset(("alkene", "closed_shell")),
    ),
    MoleculeSpec(
        name="formic_dimer",
        basis="cc-pvtz",
        tier="small",
        atoms="""
C -1.9000  0.0000  0.0000
O -1.2900  1.0600  0.0000
O -1.2900 -1.1800  0.0000
H -2.9900  0.0000  0.0000
H -0.2900 -1.1000  0.0000
C  1.9000  0.0000  0.0000
O  1.2900 -1.0600  0.0000
O  1.2900  1.1800  0.0000
H  2.9900  0.0000  0.0000
H  0.2900  1.1000  0.0000
""",
        tags=frozenset(("closed_shell", "dimer", "hbond", "nc")),
        extra={"frags": (5, 5)},
    ),
    MoleculeSpec(
        name="c6h6",
        basis="cc-pvdz",
        tier="small",
        atoms="""
C  1.3960  0.0000  0.0000
C  0.6980  1.2090  0.0000
C -0.6980  1.2090  0.0000
C -1.3960  0.0000  0.0000
C -0.6980 -1.2090  0.0000
C  0.6980 -1.2090  0.0000
H  2.4820  0.0000  0.0000
H  1.2410  2.1490  0.0000
H -1.2410  2.1490  0.0000
H -2.4820  0.0000  0.0000
H -1.2410 -2.1490  0.0000
H  1.2410 -2.1490  0.0000
""",
        tags=frozenset(("aromatic", "closed_shell")),
    ),
    MoleculeSpec(
        name="cubane",
        basis="6-31g*",
        tier="medium",
        atoms="""
C  0.7850  0.7850  0.7850
C  0.7850  0.7850 -0.7850
C  0.7850 -0.7850  0.7850
C  0.7850 -0.7850 -0.7850
C -0.7850  0.7850  0.7850
C -0.7850  0.7850 -0.7850
C -0.7850 -0.7850  0.7850
C -0.7850 -0.7850 -0.7850
H  1.4140  1.4140  1.4140
H  1.4140  1.4140 -1.4140
H  1.4140 -1.4140  1.4140
H  1.4140 -1.4140 -1.4140
H -1.4140  1.4140  1.4140
H -1.4140  1.4140 -1.4140
H -1.4140 -1.4140  1.4140
H -1.4140 -1.4140 -1.4140
""",
        tags=frozenset(("cage", "closed_shell", "ring", "strained")),
    ),
    MoleculeSpec(
        name="aspirin",
        basis="6-31g**",
        tier="medium",
        atoms="""
C  1.1500 -0.6500  0.0200
C  2.3800  0.0100  0.0300
C  2.4200  1.4000 -0.0200
C  1.2300  2.1300 -0.0800
C  0.0000  1.4700 -0.0900
C -0.0400  0.0800 -0.0400
C -1.3500 -0.6300 -0.0500
O -1.4200 -1.8400 -0.1400
O -2.4700  0.1300  0.0400
O  1.1100 -2.0200  0.0800
C  1.6500 -2.7600 -0.9400
O  2.1800 -2.2600 -1.9100
C  1.5200 -4.2500 -0.7500
H  3.3100 -0.5500  0.0800
H  3.3800  1.9100 -0.0100
H  1.2600  3.2200 -0.1200
H -0.9400  2.0100 -0.1400
H -3.2700 -0.4200  0.0200
H  1.9600 -4.7700 -1.6100
H  2.0400 -4.5500  0.1600
H  0.4600 -4.5200 -0.6600
""",
        tags=frozenset(("aromatic", "closed_shell", "organic")),
    ),
    MoleculeSpec(
        name="anthracene",
        basis="6-31g**",
        tier="medium",
        atoms="""
C -3.6580  0.7060  0.0000
C -3.6580 -0.7060  0.0000
C -2.4700 -1.4040  0.0000
C -1.2240 -0.7220  0.0000
C -1.2240  0.7220  0.0000
C -2.4700  1.4040  0.0000
C  0.0000 -1.4040  0.0000
C  1.2240 -0.7220  0.0000
C  1.2240  0.7220  0.0000
C  0.0000  1.4040  0.0000
C  2.4700 -1.4040  0.0000
C  3.6580 -0.7060  0.0000
C  3.6580  0.7060  0.0000
C  2.4700  1.4040  0.0000
H -4.6020  1.2460  0.0000
H -4.6020 -1.2460  0.0000
H -2.4680 -2.4910  0.0000
H -2.4680  2.4910  0.0000
H  0.0000 -2.4910  0.0000
H  0.0000  2.4910  0.0000
H  2.4680 -2.4910  0.0000
H  4.6020 -1.2460  0.0000
H  4.6020  1.2460  0.0000
H  2.4680  2.4910  0.0000
""",
        tags=frozenset(("aromatic", "closed_shell", "g16_20261201", "pah")),
        description="Anthracene linear acene PAH (G16 20261201)",
    ),
    MoleculeSpec(
        name="anthracene_cat",
        basis="cc-pvdz",
        tier="medium",
        atoms="""
C -3.6580  0.7060  0.0000
C -3.6580 -0.7060  0.0000
C -2.4700 -1.4040  0.0000
C -1.2240 -0.7220  0.0000
C -1.2240  0.7220  0.0000
C -2.4700  1.4040  0.0000
C  0.0000 -1.4040  0.0000
C  1.2240 -0.7220  0.0000
C  1.2240  0.7220  0.0000
C  0.0000  1.4040  0.0000
C  2.4700 -1.4040  0.0000
C  3.6580 -0.7060  0.0000
C  3.6580  0.7060  0.0000
C  2.4700  1.4040  0.0000
H -4.6020  1.2460  0.0000
H -4.6020 -1.2460  0.0000
H -2.4680 -2.4910  0.0000
H -2.4680  2.4910  0.0000
H  0.0000 -2.4910  0.0000
H  0.0000  2.4910  0.0000
H  2.4680 -2.4910  0.0000
H  4.6020 -1.2460  0.0000
H  4.6020  1.2460  0.0000
H  2.4680  2.4910  0.0000
""",
        charge=1,
        spin=1,
        tags=frozenset(("aromatic", "cation", "ion", "open_shell", "pah", "radical")),
    ),
    MoleculeSpec(
        name="phosphorine",
        basis="6-311g**",
        tier="small",
        atoms="""
C    -0.719392   -1.154837    0.000000
C     0.686856   -1.196939    0.000000
C     1.389956    0.009167    0.000000
C     0.671377    1.205994    0.000000
C    -0.734273    1.145227    0.000000
P    -1.428669   -0.009461    0.000000
H     2.489198    0.016051    0.000000
H    -1.313079   -2.086309    0.000000
H     1.213003   -2.160017    0.000000
H     1.184670    2.175992    0.000000
H    -1.340254    2.068838    0.000000
""",
        tags=frozenset(
            ("aromatic", "closed_shell", "g16_20261201", "heterocycle", "row2")
        ),
        description="Phosphorine heterocycle (G16 20261201)",
    ),
    MoleculeSpec(
        name="azulene",
        basis="def2-svpd",
        tier="medium",
        atoms="""
C     0.733741    0.534264    0.000000
C     1.584690   -0.522194    0.000000
C     1.136561    1.935037    0.000000
C     1.263159   -1.900978    0.000000
H     2.670249   -0.293104    0.000000
C    -0.750536    0.540963    0.000000
C     0.001974    2.721850    0.000000
H     2.173004    2.264953    0.000000
C     0.037614   -2.492270    0.000000
H     2.141954   -2.576343    0.000000
C    -1.164580    1.869796    0.000000
C    -1.595517   -0.589309    0.000000
H    -0.038167    3.810343    0.000000
C    -1.250475   -1.904703    0.000000
H     0.028319   -3.602193    0.000000
H    -2.191496    2.228442    0.000000
H    -2.679462   -0.351542    0.000000
H    -2.084183   -2.635276    0.000000
""",
        tags=frozenset(
            ("aromatic", "closed_shell", "g16_20261201", "non_alternant", "organic")
        ),
        description="Azulene non-alternant aromatic (G16 20261201)",
    ),
    MoleculeSpec(
        name="phosphorine_dimer",
        basis="def2-svpp",
        tier="medium",
        atoms="""
C     0.000000   -1.382048    0.000000
C     1.307595   -0.906373    0.000000
C     1.626141    0.450694    0.000000
C     0.654474    1.450184    0.000000
C    -0.711423    1.184904    0.000000
P    -1.432700   -0.397100    0.000000
H     2.668711    0.739642    0.000000
H    -0.149943   -2.455663    0.000000
H     2.120784   -1.622799    0.000000
H     0.982867    2.482997    0.000000
H    -1.392647    2.028151    0.000000
C     0.452442   -1.256647    4.730501
C     0.423290   -1.151467    6.117642
C     0.096720    0.026798    6.787078
C    -0.229855    1.205083    6.117667
C    -0.259016    1.310295    4.730538
P     0.096720    0.026798    3.612923
H     0.096723    0.026786    7.868948
H     0.718083   -2.215078    4.299251
H     0.665703   -2.026091    6.709936
H    -0.472264    2.079692    6.709987
H    -0.524657    2.268726    4.299287
""",
        tags=frozenset(
            (
                "aromatic",
                "closed_shell",
                "dimer",
                "g16_20261201",
                "heterocycle",
                "nc",
                "pi_stack",
                "row2",
            )
        ),
        description="T-shaped phosphorine dimer (5.2 A, G16 20261201)",
        extra={"frags": (11, 11), "g16_name": "phosphorine-tshaped-52"},
    ),
    MoleculeSpec(
        name="c6h6_dimer",
        basis="dgdzvp",
        tier="medium",
        atoms="""
C     0.000000    1.393280    0.000000
C     1.206616    0.696640    0.000000
C     1.206616   -0.696640    0.000000
C     0.000000   -1.393280    0.000000
C    -1.206616   -0.696640    0.000000
C    -1.206616    0.696640    0.000000
H     0.000000    2.474240    0.000000
H     2.142755    1.237120    0.000000
H     2.142755   -1.237120    0.000000
H     0.000000   -2.474240    0.000000
H    -2.142755   -1.237120    0.000000
H    -2.142755    1.237120    0.000000
C     0.000000   -0.331884    3.385825
C    -1.206616   -1.028524    3.385825
C    -1.206616   -2.421804    3.385825
C     0.000000   -3.118444    3.385825
C     1.206616   -2.421804    3.385825
C     1.206616   -1.028524    3.385825
H     0.000000    0.749076    3.385825
H    -2.142755   -0.488044    3.385825
H    -2.142755   -2.962284    3.385825
H     0.000000   -4.199404    3.385825
H     2.142755   -2.962284    3.385825
H     2.142755   -0.488044    3.385825
""",
        tags=frozenset(
            ("aromatic", "closed_shell", "dimer", "g16_20261201", "nc", "pi_stack")
        ),
        description="Slipped-parallel benzene dimer (3.8 A, G16 20261201)",
        extra={"frags": (12, 12), "g16_name": "benzene-slippedparalell-38"},
    ),
    MoleculeSpec(
        name="mno4_an",
        basis="def2-tzvpp",
        tier="tiny",
        atoms="""
Mn   0.000000   0.000000   0.000000
O    0.940504   0.940504   0.940504
O    0.940504  -0.940504  -0.940504
O   -0.940504   0.940504  -0.940504
O   -0.940504  -0.940504   0.940504
""",
        charge=-1,
        tags=frozenset(("anion", "closed_shell", "ion", "oxo", "tm")),
    ),
    MoleculeSpec(
        name="cucl4_2m",
        basis="tzvp",
        tier="tiny",
        atoms="""
Cu   0.000000   0.000000   0.000000
Cl   2.039193   0.000000   0.950891
Cl  -2.039193   0.000000   0.950891
Cl   0.000000   2.039193  -0.950891
Cl   0.000000  -2.039193  -0.950891
""",
        charge=-2,
        spin=1,
        tags=frozenset(("anion", "ion", "open_shell", "radical", "row2", "tm")),
    ),
    MoleculeSpec(
        name="fe_co5",
        basis="6-31++g**",
        tier="small",
        atoms="""
Fe  0.0000  0.0000  0.0000
C   0.0000  0.0000  1.8100
O   0.0000  0.0000  2.9500
C   0.0000  0.0000 -1.8100
O   0.0000  0.0000 -2.9500
C   1.8200  0.0000  0.0000
O   2.9600  0.0000  0.0000
C  -0.9100  1.5762  0.0000
O  -1.4800  2.5634  0.0000
C  -0.9100 -1.5762  0.0000
O  -1.4800 -2.5634  0.0000
""",
        tags=frozenset(("closed_shell", "organometallic", "tm")),
    ),
    MoleculeSpec(
        name="pd_cl2_nh3_2_ecp",
        tier="small",
        atoms="""
Pd  0.0000  0.0000  0.0000
Cl  1.6400  1.6400  0.0000
Cl -1.6400  1.6400  0.0000
N   1.4500 -1.4500  0.0000
N  -1.4500 -1.4500  0.0000
H   2.3600 -1.0000  0.0000
H   1.3600 -2.0200  0.8300
H   1.3600 -2.0200 -0.8300
H  -2.3600 -1.0000  0.0000
H  -1.3600 -2.0200  0.8300
H  -1.3600 -2.0200 -0.8300
""",
        tags=frozenset(("closed_shell", "ecp", "heavy", "tm")),
        extra={"ecp": "def2-svp"},
    ),
    MoleculeSpec(
        name="fe2s2_sh4_2m",
        basis="def2-svp",
        tier="small",
        atoms="""
Fe  -1.350000   0.000000   0.000000
Fe   1.350000   0.000000   0.000000
S    0.000000   1.780000   0.000000
S    0.000000  -1.780000   0.000000
S   -2.650000   0.000000  -1.850000
H   -3.100000   0.000000  -3.110000
S   -2.650000   0.000000   1.850000
H   -3.100000   0.000000   3.110000
S    2.650000   0.000000  -1.850000
H    3.100000   0.000000  -3.110000
S    2.650000   0.000000   1.850000
H    3.100000   0.000000   3.110000
""",
        charge=-2,
        spin=10,
        tags=frozenset(("anion", "cluster", "ion", "open_shell", "row2", "tm")),
    ),
    MoleculeSpec(
        name="cr_co6",
        basis="dgdzvp2",
        tier="medium",
        atoms="""
Cr  0.0000  0.0000  0.0000
C   1.9150  0.0000  0.0000
O   3.0550  0.0000  0.0000
C  -1.9150  0.0000  0.0000
O  -3.0550  0.0000  0.0000
C   0.0000  1.9150  0.0000
O   0.0000  3.0550  0.0000
C   0.0000 -1.9150  0.0000
O   0.0000 -3.0550  0.0000
C   0.0000  0.0000  1.9150
O   0.0000  0.0000  3.0550
C   0.0000  0.0000 -1.9150
O   0.0000  0.0000 -3.0550
""",
        tags=frozenset(("closed_shell", "organometallic", "tm")),
    ),
    MoleculeSpec(
        name="mo_co6_ecp",
        tier="medium",
        atoms="""
Mo   0.000000   0.000000   0.000000
C    2.063000   0.000000   0.000000
O    3.208000   0.000000   0.000000
C   -2.063000   0.000000   0.000000
O   -3.208000   0.000000   0.000000
C    0.000000   2.063000   0.000000
O    0.000000   3.208000   0.000000
C    0.000000  -2.063000   0.000000
O    0.000000  -3.208000   0.000000
C    0.000000   0.000000   2.063000
O    0.000000   0.000000   3.208000
C    0.000000   0.000000  -2.063000
O    0.000000   0.000000  -3.208000
""",
        tags=frozenset(("closed_shell", "ecp", "heavy", "organometallic", "tm")),
        extra={"ecp": "def2-svp"},
    ),
    MoleculeSpec(
        name="fe_h2o6_2p",
        tier="medium",
        atoms="""
Fe   0.000000   0.000000   0.000000
O    2.120000   0.000000   0.000000
H    2.703761   0.774676   0.000000
H    2.703761  -0.774676   0.000000
O   -2.120000   0.000000   0.000000
H   -2.703761   0.774676   0.000000
H   -2.703761  -0.774676   0.000000
O    0.000000   2.120000   0.000000
H    0.000000   2.703761   0.774676
H    0.000000   2.703761  -0.774676
O    0.000000  -2.120000   0.000000
H    0.000000  -2.703761   0.774676
H    0.000000  -2.703761  -0.774676
O    0.000000   0.000000   2.120000
H    0.774676   0.000000   2.703761
H   -0.774676   0.000000   2.703761
O    0.000000   0.000000  -2.120000
H    0.774676   0.000000  -2.703761
H   -0.774676   0.000000  -2.703761
""",
        charge=2,
        spin=4,
        tags=frozenset(("cation", "coordination", "ion", "open_shell", "tm")),
    ),
    MoleculeSpec(
        name="ferrocene",
        basis="svp",
        tier="medium",
        atoms="""
Fe  0.0000  0.0000  0.0000
C   1.2100  0.0000  1.6600
C   0.3740  1.1510  1.6600
C  -0.9790  0.7110  1.6600
C  -0.9790 -0.7110  1.6600
C   0.3740 -1.1510  1.6600
H   2.2900  0.0000  1.6600
H   0.7080  2.1780  1.6600
H  -1.8520  1.3460  1.6600
H  -1.8520 -1.3460  1.6600
H   0.7080 -2.1780  1.6600
C   1.2100  0.0000 -1.6600
C   0.3740  1.1510 -1.6600
C  -0.9790  0.7110 -1.6600
C  -0.9790 -0.7110 -1.6600
C   0.3740 -1.1510 -1.6600
H   2.2900  0.0000 -1.6600
H   0.7080  2.1780 -1.6600
H  -1.8520  1.3460 -1.6600
H  -1.8520 -1.3460 -1.6600
H   0.7080 -2.1780 -1.6600
""",
        tags=frozenset(("closed_shell", "organometallic", "tm")),
    ),
    MoleculeSpec(
        name="zddp_me",
        basis="dgdzvp",
        tier="medium",
        atoms="""
Zn   0.000000   0.000000   0.000000
S    1.718681   0.000000   1.602696
S    1.718681   0.000000  -1.602696
P    2.915078   0.000000   0.000000
O    3.900136   1.260817   0.000000
C    5.281410   1.630928   0.000000
H    5.402559   2.584603   0.513740
H    5.863165   0.865596   0.513740
H    5.632862   1.725100  -1.027479
O    3.900136  -1.260817   0.000000
C    5.281410  -1.630928   0.000000
H    5.863165  -0.865596   0.513740
H    5.402559  -2.584603   0.513740
H    5.632862  -1.725100  -1.027479
S   -1.718681  -1.602696   0.000000
S   -1.718681   1.602696   0.000000
P   -2.915078  -0.000000   0.000000
O   -3.900136  -0.000000   1.260817
C   -5.281410  -0.000000   1.630928
H   -5.402559  -0.513740   2.584603
H   -5.863165  -0.513740   0.865596
H   -5.632862   1.027479   1.725100
O   -3.900136  -0.000000  -1.260817
C   -5.281410  -0.000000  -1.630928
H   -5.863165  -0.513740  -0.865596
H   -5.402559  -0.513740  -2.584603
H   -5.632862   1.027479  -1.725100
""",
        tags=frozenset(("chelate", "closed_shell", "row2", "tm", "tribology")),
    ),
    MoleculeSpec(
        name="lif",
        basis="6-311++g**",
        tier="tiny",
        atoms="""
Li  0.000000  0.000000  0.000000
F   0.000000  0.000000  1.564000
""",
        tags=frozenset(("closed_shell", "diatomic", "ionic", "polar")),
    ),
    MoleculeSpec(
        name="mgo",
        basis="6-311+g**",
        tier="tiny",
        atoms="""
Mg  0.000000  0.000000  0.000000
O   0.000000  0.000000  1.749000
""",
        tags=frozenset(("closed_shell", "diatomic", "ionic", "oxide", "row2")),
    ),
    MoleculeSpec(
        name="h2se",
        basis="cbsb7",
        tier="tiny",
        atoms="""
Se 0.0000  0.0000  0.0600
H  0.0000  1.0450 -0.9700
H  0.0000 -1.0450 -0.9700
""",
        tags=frozenset(("closed_shell", "heavy", "polar", "row3")),
    ),
    MoleculeSpec(
        name="i2_ecp",
        tier="tiny",
        atoms="""
I 0.0000 0.0000 -1.3330
I 0.0000 0.0000 1.3330
""",
        tags=frozenset(("closed_shell", "diatomic", "ecp", "heavy")),
        extra={"ecp": "def2-svp"},
    ),
    MoleculeSpec(
        name="clf3",
        basis="dgtzvp",
        tier="tiny",
        atoms="""
Cl  0.000000  0.000000  0.000000
F   0.000000  0.000000  1.598000
F   0.000000  1.696000 -0.074000
F   0.000000 -1.696000 -0.074000
""",
        tags=frozenset(("closed_shell", "hypervalent", "interhalogen", "row2")),
    ),
    MoleculeSpec(
        name="sif4",
        basis="6-31+g**",
        tier="tiny",
        atoms="""
Si  0.000000  0.000000  0.000000
F   0.900000  0.900000  0.900000
F  -0.900000 -0.900000  0.900000
F  -0.900000  0.900000 -0.900000
F   0.900000 -0.900000 -0.900000
""",
        tags=frozenset(("closed_shell", "row2", "tetrahedral")),
    ),
    MoleculeSpec(
        name="xef4_ecp",
        tier="tiny",
        atoms="""
Xe  0.000000  0.000000  0.000000
F   1.953000  0.000000  0.000000
F  -1.953000  0.000000  0.000000
F   0.000000  1.953000  0.000000
F   0.000000 -1.953000  0.000000
""",
        tags=frozenset(("closed_shell", "ecp", "heavy", "hypervalent", "noble_gas")),
        extra={"ecp": "def2-svp"},
    ),
    MoleculeSpec(
        name="ti2o4",
        basis="jul-cc-pvdz",
        tier="small",
        atoms="""
Ti -1.380000  0.000000  0.000000
Ti  1.380000  0.000000  0.000000
O   0.000000  1.200000  0.000000
O   0.000000 -1.200000  0.000000
O  -2.200000  0.000000  1.400000
O   2.200000  0.000000 -1.400000
""",
        tags=frozenset(("closed_shell", "cluster", "oxide", "tm")),
    ),
    MoleculeSpec(
        name="sf6",
        basis="apr-cc-pvdz",
        tier="small",
        atoms="""
S  0.0000  0.0000  0.0000
F  1.5640  0.0000  0.0000
F -1.5640  0.0000  0.0000
F  0.0000  1.5640  0.0000
F  0.0000 -1.5640  0.0000
F  0.0000  0.0000  1.5640
F  0.0000  0.0000 -1.5640
""",
        tags=frozenset(("closed_shell", "hypervalent", "row2")),
    ),
    MoleculeSpec(
        name="b2h6",
        basis="epr-ii",
        tier="small",
        atoms="""
B  -0.885000  0.000000  0.000000
B   0.885000  0.000000  0.000000
H   0.000000  0.000000  0.970000
H   0.000000  0.000000 -0.970000
H  -1.480000  1.030000  0.000000
H  -1.480000 -1.030000  0.000000
H   1.480000  1.030000  0.000000
H   1.480000 -1.030000  0.000000
""",
        tags=frozenset(("closed_shell", "electron_deficient", "inorganic")),
    ),
    MoleculeSpec(
        name="al2cl6",
        basis="d95",
        tier="small",
        atoms="""
Al -1.605000  0.000000  0.000000
Al  1.605000  0.000000  0.000000
Cl  0.000000  0.000000  1.610000
Cl  0.000000  0.000000 -1.610000
Cl -2.655000  1.785000  0.000000
Cl -2.655000 -1.785000  0.000000
Cl  2.655000  1.785000  0.000000
Cl  2.655000 -1.785000  0.000000
""",
        tags=frozenset(("closed_shell", "dimer", "inorganic", "row2")),
    ),
    MoleculeSpec(
        name="nh3_bh3",
        tier="small",
        basis="epr-iii",
        atoms="""
N    0.000000   0.000000  -0.829000
H    0.955838   0.000000  -1.167480
H   -0.477919   0.827780  -1.167480
H   -0.477919  -0.827780  -1.167480
B    0.000000   0.000000   0.829000
H    0.584385   1.012185   1.142171
H   -1.168770   0.000000   1.142171
H    0.584385  -1.012185   1.142171
""",
        tags=frozenset(("closed_shell", "nc", "dative", "polar", "eda", "topology")),
        description="Ammonia-borane dative donor-acceptor adduct",
        extra={"frags": (4, 4)},
    ),
    MoleculeSpec(
        name="f_an",
        tier="tiny",
        atoms="""
F   0.000000  0.000000  0.000000
""",
        charge=-1,
        tags=frozenset(("anion", "atom", "closed_shell", "ion")),
    ),
    MoleculeSpec(
        name="c2",
        basis="def2-qzvp",
        tier="tiny",
        atoms="""
C   0.000000  0.000000  0.000000
C   0.000000  0.000000  1.242500
""",
        tags=frozenset(("closed_shell", "diatomic", "multireference")),
    ),
    MoleculeSpec(
        name="be2",
        basis="aug-cc-pvtz",
        tier="tiny",
        atoms="""
Be  0.000000  0.000000  0.000000
Be  0.000000  0.000000  2.450000
""",
        tags=frozenset(("closed_shell", "correlation", "diatomic")),
    ),
    MoleculeSpec(
        name="bn",
        basis="daug-cc-pvdz",
        tier="tiny",
        atoms="""
B   0.000000  0.000000  0.000000
N   0.000000  0.000000  1.281000
""",
        tags=frozenset(("closed_shell", "diatomic", "multireference")),
    ),
    MoleculeSpec(
        name="n2_stretched",
        basis="epr-iii",
        tier="tiny",
        atoms="""
N   0.000000  0.000000  0.000000
N   0.000000  0.000000  2.200000
""",
        tags=frozenset(("closed_shell", "diatomic", "multireference", "static_corr")),
    ),
    MoleculeSpec(
        name="ar2",
        basis="def2-tzvpd",
        tier="tiny",
        atoms="""
Ar  0.000000  0.000000  0.000000
Ar  0.000000  0.000000  3.760000
""",
        tags=frozenset(
            ("closed_shell", "dimer", "dispersion", "nc", "noble_gas", "row2")
        ),
        extra={"frags": (1, 1)},
    ),
    MoleculeSpec(
        name="o3",
        basis="epr-ii",
        tier="tiny",
        atoms="""
O   0.000000  0.000000  0.435000
O   0.000000  1.084000 -0.218000
O   0.000000 -1.084000 -0.218000
""",
        tags=frozenset(("closed_shell", "diradicaloid", "multireference")),
    ),
    MoleculeSpec(
        name="so4_di_an",
        basis="midix",
        tier="tiny",
        atoms="""
S  0.0000  0.0000  0.0000
O  0.8600  0.8600  0.8600
O -0.8600 -0.8600  0.8600
O -0.8600  0.8600 -0.8600
O  0.8600 -0.8600 -0.8600
""",
        charge=-2,
        tags=frozenset(("anion", "closed_shell", "ion", "row2", "tetrahedral")),
    ),
    MoleculeSpec(
        name="c2h4_f2",
        basis="d95v",
        tier="small",
        atoms="""
C  -0.665000  0.000000  0.000000
C   0.665000  0.000000  0.000000
H  -1.230000  0.924000  0.000000
H  -1.230000 -0.924000  0.000000
H   1.230000  0.924000  0.000000
H   1.230000 -0.924000  0.000000
F   0.000000  0.000000  4.000000
F   0.000000  0.000000  5.412000
""",
        tags=frozenset(("charge_transfer", "closed_shell", "dimer", "nc")),
        extra={"frags": (6, 2)},
    ),
    MoleculeSpec(
        name="glycine_zwit",
        basis="def2-tzvp",
        tier="small",
        atoms="""
N  -1.460000 -0.100000  0.000000
C  -0.020000  0.280000  0.000000
C   0.920000 -0.940000  0.000000
O   0.440000 -2.080000  0.000000
O   2.130000 -0.640000  0.000000
H  -2.050000  0.730000  0.000000
H  -1.660000 -0.660000  0.830000
H  -1.660000 -0.660000 -0.830000
H   0.160000  0.890000  0.880000
H   0.160000  0.890000 -0.880000
""",
        tags=frozenset(
            ("amino_acid", "closed_shell", "polar", "solvation", "zwitterion")
        ),
    ),
    MoleculeSpec(
        name="porphyrin",
        basis="6-311g*",
        tier="large",
        atoms="""
N  0.0000  2.0500  0.0000
N  2.0500  0.0000  0.0000
N  0.0000 -2.0500  0.0000
N -2.0500  0.0000  0.0000
C -1.0900  2.8600  0.0000
C  1.0900  2.8600  0.0000
C -0.6800  4.2400  0.0000
C  0.6800  4.2400  0.0000
C  2.8600  1.0900  0.0000
C  2.8600 -1.0900  0.0000
C  4.2400  0.6800  0.0000
C  4.2400 -0.6800  0.0000
C  1.0900 -2.8600  0.0000
C -1.0900 -2.8600  0.0000
C  0.6800 -4.2400  0.0000
C -0.6800 -4.2400  0.0000
C -2.8600 -1.0900  0.0000
C -2.8600  1.0900  0.0000
C -4.2400 -0.6800  0.0000
C -4.2400  0.6800  0.0000
C  2.4200  2.4200  0.0000
C  2.4200 -2.4200  0.0000
C -2.4200 -2.4200  0.0000
C -2.4200  2.4200  0.0000
H  0.0000  1.0400  0.0000
H  0.0000 -1.0400  0.0000
H -1.3500  5.0900  0.0000
H  1.3500  5.0900  0.0000
H  5.0900  1.3500  0.0000
H  5.0900 -1.3500  0.0000
H  1.3500 -5.0900  0.0000
H -1.3500 -5.0900  0.0000
H -5.0900 -1.3500  0.0000
H -5.0900  1.3500  0.0000
H  3.1800  3.1800  0.0000
H  3.1800 -3.1800  0.0000
H -3.1800 -3.1800  0.0000
H -3.1800  3.1800  0.0000
""",
        tags=frozenset(("aromatic", "closed_shell", "macrocycle")),
    ),
    MoleculeSpec(
        name="c60",
        basis="3-21g",
        tier="large",
        atoms="""
C 2.210195 0.586663 2.666950
C 3.107639 0.157701 1.630029
C 1.328443 -0.315894 3.236323
C 3.090871 -1.158500 1.201424
C 3.187924 -1.457460 -0.199701
C 3.221462 1.223097 0.673944
C 3.316121 0.935159 -0.676515
C 3.298498 -0.430114 -1.120414
C -0.448084 1.359148 3.208102
C 0.467206 2.294983 2.617526
C -0.025657 0.076422 3.508626
C 1.772792 1.917658 2.352969
C 2.395462 2.309569 1.118954
C -0.261020 3.082094 1.662312
C 0.340773 3.459239 0.474597
C 1.695117 3.069245 0.197662
C -2.125839 -0.845885 2.670096
C -2.562099 0.485520 2.353172
C -0.878152 -1.046199 3.236730
C -1.741510 1.567996 2.619733
C -1.626247 2.635703 1.664181
C -3.298481 0.430187 1.120421
C -3.187947 1.457389 0.199603
C -2.336026 2.581363 0.476091
C -0.500521 -2.979777 1.794031
C -1.794434 -2.772909 1.204789
C -0.051424 -2.132884 2.793883
C -2.589147 -1.722583 1.632972
C -3.316070 -0.935064 0.676527
C -1.695192 -3.069258 -0.197656
C -2.395490 -2.309685 -1.118986
C -3.221418 -1.223183 -0.673958
C 2.175823 -2.094626 1.792253
C 1.711862 -2.974968 0.755720
C 1.313066 -1.682942 2.794389
C 0.395902 -3.405140 0.755764
C -0.340822 -3.459188 -0.474561
C 2.336006 -2.581450 -0.476105
C 1.626376 -2.635735 -1.664231
C 0.261135 -3.082127 -1.662262
C -2.210084 -0.586864 -2.667030
C -1.772697 -1.917897 -2.353047
C -0.467072 -2.295051 -2.617510
C -1.328350 0.315768 -3.236238
C -2.175988 2.094538 -1.792329
C -3.090966 1.158347 -1.201575
C -3.107609 -0.157845 -1.630163
C -1.313136 1.682829 -2.794364
C 0.500322 2.979964 -1.794020
C -0.396115 3.405282 -0.755727
C -1.712063 2.974912 -0.755799
C 0.051282 2.132948 -2.793745
C 2.125863 0.846081 -2.670053
C 2.589185 1.722774 -1.632956
C 1.794301 2.773068 -1.204826
C 0.878132 1.046351 -3.236531
C 0.448245 -1.359106 -3.208051
C 1.741695 -1.567956 -2.619771
C 2.562172 -0.485353 -2.353203
C 0.025790 -0.076357 -3.508445
""",
        tags=frozenset(("cage", "closed_shell", "fullerene")),
    ),
    MoleculeSpec(
        name="mof5_node",
        basis="def2-sv",
        tier="large",
        atoms="""
O 0.000000 0.000000 0.000000
Zn 1.120060 1.120060 1.120060
Zn 1.120060 -1.120060 -1.120060
Zn -1.120060 1.120060 -1.120060
Zn -1.120060 -1.120060 1.120060
O 2.000000 0.791960 0.791960
O 2.000000 -0.791960 -0.791960
C 2.620000 0.000000 0.000000
C 4.100000 0.000000 0.000000
C 4.800000 -0.855599 -0.855599
C 4.800000 0.855599 0.855599
C 6.190000 -0.855599 -0.855599
C 6.190000 0.855599 0.855599
C 6.890000 0.000000 0.000000
H 4.260000 -1.520280 -1.520280
H 4.260000 1.520280 1.520280
H 6.730000 -1.520280 -1.520280
H 6.730000 1.520280 1.520280
H 7.970000 0.000000 0.000000
O 0.791960 2.000000 0.791960
O -0.791960 2.000000 -0.791960
C 0.000000 2.620000 0.000000
C 0.000000 4.100000 0.000000
C -0.855599 4.800000 -0.855599
C 0.855599 4.800000 0.855599
C -0.855599 6.190000 -0.855599
C 0.855599 6.190000 0.855599
C 0.000000 6.890000 0.000000
H -1.520280 4.260000 -1.520280
H 1.520280 4.260000 1.520280
H -1.520280 6.730000 -1.520280
H 1.520280 6.730000 1.520280
H 0.000000 7.970000 0.000000
O 0.791960 0.791960 2.000000
O -0.791960 -0.791960 2.000000
C 0.000000 0.000000 2.620000
C 0.000000 0.000000 4.100000
C -0.855599 -0.855599 4.800000
C 0.855599 0.855599 4.800000
C -0.855599 -0.855599 6.190000
C 0.855599 0.855599 6.190000
C 0.000000 0.000000 6.890000
H -1.520280 -1.520280 4.260000
H 1.520280 1.520280 4.260000
H -1.520280 -1.520280 6.730000
H 1.520280 1.520280 6.730000
H 0.000000 0.000000 7.970000
O 0.791960 -0.791960 -2.000000
O -0.791960 0.791960 -2.000000
C 0.000000 0.000000 -2.620000
C 0.000000 0.000000 -4.100000
C -0.855599 0.855599 -4.800000
C 0.855599 -0.855599 -4.800000
C -0.855599 0.855599 -6.190000
C 0.855599 -0.855599 -6.190000
C 0.000000 0.000000 -6.890000
H -1.520280 1.520280 -4.260000
H 1.520280 -1.520280 -4.260000
H -1.520280 1.520280 -6.730000
H 1.520280 -1.520280 -6.730000
H 0.000000 0.000000 -7.970000
O 0.791960 -2.000000 -0.791960
O -0.791960 -2.000000 0.791960
C 0.000000 -2.620000 0.000000
C 0.000000 -4.100000 0.000000
C -0.855599 -4.800000 0.855599
C 0.855599 -4.800000 -0.855599
C -0.855599 -6.190000 0.855599
C 0.855599 -6.190000 -0.855599
C 0.000000 -6.890000 0.000000
H -1.520280 -4.260000 1.520280
H 1.520280 -4.260000 -1.520280
H -1.520280 -6.730000 1.520280
H 1.520280 -6.730000 -1.520280
H 0.000000 -7.970000 0.000000
O -2.000000 0.791960 -0.791960
O -2.000000 -0.791960 0.791960
C -2.620000 0.000000 0.000000
C -4.100000 0.000000 0.000000
C -4.800000 -0.855599 0.855599
C -4.800000 0.855599 -0.855599
C -6.190000 -0.855599 0.855599
C -6.190000 0.855599 -0.855599
C -6.890000 0.000000 0.000000
H -4.260000 -1.520280 1.520280
H -4.260000 1.520280 -1.520280
H -6.730000 -1.520280 1.520280
H -6.730000 1.520280 -1.520280
H -7.970000 0.000000 0.000000
""",
        tags=frozenset(("closed_shell", "cluster", "mof", "tm")),
    ),
    MoleculeSpec(
        name="cr2",
        tier="tiny",
        atoms="""
Cr  0.000000  0.000000 -0.840000
Cr  0.000000  0.000000  0.840000
""",
        tags=frozenset(("closed_shell", "diatomic", "multireference", "tm")),
        description="Chromium dimer at 1.68 A (sextuple-bond multireference and SCF stressor)",
    ),
    MoleculeSpec(
        name="ch4_cat",
        tier="tiny",
        atoms="""
C   0.000000  0.000000  0.000000
H   0.000000  0.968000  0.506000
H   0.000000 -0.968000  0.506000
H   0.590000  0.000000 -1.022000
H  -0.590000  0.000000 -1.022000
""",
        charge=1,
        spin=1,
        tags=frozenset(("cation", "ion", "jahn_teller", "open_shell", "radical")),
        description="Jahn-Teller C2v distorted methane radical cation doublet",
    ),
    MoleculeSpec(
        name="h2o_stretched",
        tier="tiny",
        atoms="""
O   0.000000  0.000000  0.000000
H   0.000000  1.423200 -1.102000
H   0.000000 -1.423200 -1.102000
""",
        tags=frozenset(("closed_shell", "multireference", "polar", "static_corr")),
        description="Symmetrically stretched water (O-H 1.80 A, static correlation and UHF symmetry-breaking stressor)",
    ),
    MoleculeSpec(
        name="vo_h2o5_2p",
        tier="medium",
        atoms="""
V   0.000000  0.000000  0.000000
O   0.000000  0.000000  1.580000
O   2.020000  0.000000 -0.150000
H   2.600000  0.770000 -0.150000
H   2.600000 -0.770000 -0.150000
O  -2.020000  0.000000 -0.150000
H  -2.600000  0.770000 -0.150000
H  -2.600000 -0.770000 -0.150000
O   0.000000  2.020000 -0.150000
H   0.770000  2.600000 -0.150000
H  -0.770000  2.600000 -0.150000
O   0.000000 -2.020000 -0.150000
H   0.770000 -2.600000 -0.150000
H  -0.770000 -2.600000 -0.150000
O   0.000000  0.000000 -2.200000
H   0.770000  0.000000 -2.780000
H  -0.770000  0.000000 -2.780000
""",
        charge=2,
        spin=1,
        tags=frozenset(
            ("cation", "coordination", "ion", "open_shell", "oxo", "radical", "tm")
        ),
        description="Vanadyl pentaaquo [VO(H2O)5]2+ d1 doublet oxo-coordination complex",
    ),
    MoleculeSpec(
        name="n2o4",
        tier="tiny",
        atoms="""
N  0.000000  0.000000 -0.890000
N  0.000000  0.000000  0.890000
O  0.000000  1.095401 -1.354970
O  0.000000 -1.095401 -1.354970
O  0.000000  1.095401  1.354970
O  0.000000 -1.095401  1.354970
""",
        tags=frozenset(("closed_shell", "multireference", "oxide", "weak_bond")),
        description="Dinitrogen tetroxide D2h planar dimer (long weak N-N bond stressor)",
    ),
    MoleculeSpec(
        name="p4",
        tier="tiny",
        atoms="""
P  0.781353  0.781353  0.781353
P  0.781353 -0.781353 -0.781353
P -0.781353  0.781353 -0.781353
P -0.781353 -0.781353  0.781353
""",
        tags=frozenset(
            ("cage", "closed_shell", "inorganic", "row2", "strained", "tetrahedral")
        ),
        description="White phosphorus strained tetrahedral P4 cluster",
    ),
    MoleculeSpec(
        name="s8",
        tier="small",
        atoms="""
S  2.045000  0.000000  0.495000
S  1.446033  1.446033 -0.495000
S  0.000000  2.045000  0.495000
S -1.446033  1.446033 -0.495000
S -2.045000  0.000000  0.495000
S -1.446033 -1.446033 -0.495000
S -0.000000 -2.045000  0.495000
S  1.446033 -1.446033 -0.495000
""",
        tags=frozenset(("closed_shell", "inorganic", "ring", "row2")),
        description="Cyclooctasulfur D4d crown ring",
    ),
    MoleculeSpec(
        name="b12h12_2m",
        tier="medium",
        atoms="""
B  0.000000 -0.890000 -1.440050
B -0.890000 -1.440050  0.000000
B -1.440050  0.000000 -0.890000
B  0.000000 -0.890000  1.440050
B -0.890000  1.440050  0.000000
B  1.440050  0.000000 -0.890000
B  0.000000  0.890000 -1.440050
B  0.890000 -1.440050  0.000000
B -1.440050  0.000000  0.890000
B  0.000000  0.890000  1.440050
B  0.890000  1.440050  0.000000
B  1.440050  0.000000  0.890000
H  0.000000 -1.520877 -2.460831
H -1.520877 -2.460831  0.000000
H -2.460831  0.000000 -1.520877
H  0.000000 -1.520877  2.460831
H -1.520877  2.460831  0.000000
H  2.460831  0.000000 -1.520877
H  0.000000  1.520877 -2.460831
H  1.520877 -2.460831  0.000000
H -2.460831  0.000000  1.520877
H  0.000000  1.520877  2.460831
H  1.520877  2.460831  0.000000
H  2.460831  0.000000  1.520877
""",
        charge=-2,
        tags=frozenset(
            ("anion", "cage", "closed_shell", "electron_deficient", "inorganic", "ion")
        ),
        description="Icosahedral closo-dodecaborate [B12H12]2- di-anion",
    ),
    MoleculeSpec(
        name="ni_co4",
        tier="small",
        atoms="""
Ni  0.000000  0.000000  0.000000
C  1.061170  1.061170  1.061170
O  1.719926  1.719926  1.719926
C  1.061170 -1.061170 -1.061170
O  1.719926 -1.719926 -1.719926
C -1.061170  1.061170 -1.061170
O -1.719926  1.719926 -1.719926
C -1.061170 -1.061170  1.061170
O -1.719926 -1.719926  1.719926
""",
        tags=frozenset(("closed_shell", "organometallic", "tetrahedral", "tm")),
        description="Nickel tetracarbonyl d10 tetrahedral transition-metal carbonyl",
    ),
    MoleculeSpec(
        name="hbr",
        basis="def2-tzvpp",
        tier="tiny",
        atoms="""
H   0.000000  0.000000  0.000000
Br  0.000000  0.000000  1.414000
""",
        tags=frozenset(("closed_shell", "diatomic", "heavy", "polar", "rel")),
        description="Hydrogen bromide all-electron 4p heavy relativistic diatomic (Z=35)",
    ),
    MoleculeSpec(
        name="hi",
        tier="tiny",
        atoms="""
H   0.000000  0.000000  0.000000
I   0.000000  0.000000  1.609000
""",
        tags=frozenset(("closed_shell", "diatomic", "ecp", "heavy", "polar", "rel")),
        description="Hydrogen iodide 5p heavy relativistic diatomic (Z=53)",
        extra={"ecp": "def2-svp"},
    ),
    MoleculeSpec(
        name="agh",
        tier="tiny",
        atoms="""
Ag  0.000000  0.000000  0.000000
H   0.000000  0.000000  1.618000
""",
        tags=frozenset(("closed_shell", "diatomic", "ecp", "heavy", "rel", "tm")),
        description="Silver hydride 4d coinage-metal relativistic diatomic (Z=47)",
        extra={"ecp": "def2-svp"},
    ),
    MoleculeSpec(
        name="ag2_ecp",
        tier="tiny",
        atoms="""
Ag  0.000000  0.000000 -1.265000
Ag  0.000000  0.000000  1.265000
""",
        tags=frozenset(("closed_shell", "diatomic", "ecp", "heavy", "rel", "tm")),
        description="Silver dimer 4d relativistic coinage-metal dimer (Z=47)",
        extra={"ecp": "def2-svp"},
    ),
    MoleculeSpec(
        name="si_diamond",
        tier="tiny",
        atoms="""
Si  0.000000  0.000000  0.000000
Si  1.357500  1.357500  1.357500
""",
        basis="sto-3g",
        tags=frozenset(("closed_shell", "pbc", "semiconductor", "solid")),
        description="Bulk diamond silicon 2-atom FCC primitive cell (a = 10.26 bohr)",
        extra={
            "pbc": True,
            "element": "Si",
            "a_bohr": [
                [0.0, 5.13, 5.13],
                [5.13, 0.0, 5.13],
                [5.13, 5.13, 0.0],
            ],
            "atoms_bohr": [
                ("Si", (0.0, 0.0, 0.0)),
                ("Si", (2.565, 2.565, 2.565)),
            ],
            "mass_amu": [28.0855, 28.0855],
        },
    ),
    MoleculeSpec(
        name="al_fcc",
        tier="tiny",
        atoms="""
Al  0.000000  0.000000  0.000000
""",
        spin=1,
        basis="sto-3g",
        tags=frozenset(("metal", "open_shell", "pbc", "solid")),
        description="Metallic FCC aluminum 1-atom primitive cell (a = 7.65 bohr)",
        extra={
            "pbc": True,
            "element": "Al",
            "a_bohr": [
                [0.0, 3.825, 3.825],
                [3.825, 0.0, 3.825],
                [3.825, 3.825, 0.0],
            ],
            "atoms_bohr": [("Al", (0.0, 0.0, 0.0))],
            "mass_amu": [26.9815],
        },
    ),
    MoleculeSpec(
        name="he_cubic",
        tier="tiny",
        atoms="""
He  0.000000  0.000000  0.000000
""",
        basis="sto-3g",
        tags=frozenset(("closed_shell", "noble_gas", "pbc", "solid")),
        description="Simple-cubic solid helium 1-atom primitive cell (a = 4.0 bohr)",
        extra={
            "pbc": True,
            "gto_pbc": True,
            "element": "He",
            "a_bohr": [
                [4.0, 0.0, 0.0],
                [0.0, 4.0, 0.0],
                [0.0, 0.0, 4.0],
            ],
            "atoms_bohr": [("He", (0.0, 0.0, 0.0))],
            "mass_amu": [4.0026],
        },
    ),
    MoleculeSpec(
        name="ch2nh2_ci",
        basis="cc-pvtz",
        tier="small",
        atoms="""
C   0.000000  0.000000 -0.680000
N   0.000000  0.000000  0.680000
H   0.935000  0.000000 -1.230000
H  -0.935000  0.000000 -1.230000
H   0.088000  0.880000  1.190000
H  -0.088000 -0.880000  1.190000
""",
        charge=1,
        tags=frozenset(
            ("cation", "ci", "closed_shell", "dyn", "ion", "organic", "spec")
        ),
        description="Twisted methaniminium cation CH2NH2+ near S1/S0 conical intersection",
    ),
    MoleculeSpec(
        name="coronene",
        tier="large",
        atoms="""
C    1.42000    0.00000  0.00000
C    0.71000    1.22976  0.00000
C   -0.71000    1.22976  0.00000
C   -1.42000    0.00000  0.00000
C   -0.71000   -1.22976  0.00000
C    0.71000   -1.22976  0.00000
C    2.84000    0.00000  0.00000
C    1.42000    2.45951  0.00000
C   -1.42000    2.45951  0.00000
C   -2.84000    0.00000  0.00000
C   -1.42000   -2.45951  0.00000
C    1.42000   -2.45951  0.00000
C    3.48686   -1.20743  0.00000
C    3.48686    1.20743  0.00000
C    2.78910    2.41599  0.00000
C    0.69776    3.62343  0.00000
C   -0.69776    3.62343  0.00000
C   -2.78910    2.41599  0.00000
C   -3.48686    1.20743  0.00000
C   -3.48686   -1.20743  0.00000
C   -2.78910   -2.41599  0.00000
C   -0.69776   -3.62343  0.00000
C    0.69776   -3.62343  0.00000
C    2.78910   -2.41599  0.00000
H    4.51686   -1.56410  0.00000
H    4.51686    1.56410  0.00000
H    3.61298    3.12966  0.00000
H    0.90388    4.69376  0.00000
H   -0.90388    4.69376  0.00000
H   -3.61298    3.12966  0.00000
H   -4.51686    1.56410  0.00000
H   -4.51686   -1.56410  0.00000
H   -3.61298   -3.12966  0.00000
H   -0.90388   -4.69376  0.00000
H    0.90388   -4.69376  0.00000
H    3.61298   -3.12966  0.00000
""",
        tags=frozenset(("aromatic", "closed_shell", "large", "multiscale", "pah")),
        description="Coronene C24H12 planar PAH for RIJCOSX/DLPNO/GFN2-xTB scaling",
    ),
    MoleculeSpec(
        name="ch2o",
        basis="dgtzvp",
        tier="tiny",
        atoms="""
C   0.000000  0.000000 -0.528000
O   0.000000  0.000000  0.677000
H   0.000000  0.939000 -1.115000
H   0.000000 -0.939000 -1.115000
""",
        tags=frozenset(("closed_shell", "organic", "polar", "spec")),
        description="Formaldehyde CH2O benchmark for El-Sayed SOC, ADC(2), and vibronics",
    ),
    MoleculeSpec(
        name="ru_co5_ecp",
        tier="small",
        atoms="""
Ru  0.000000  0.000000  0.000000
C   0.000000  0.000000  1.950000
O   0.000000  0.000000  3.090000
C   0.000000  0.000000 -1.950000
O   0.000000  0.000000 -3.090000
C   1.970000  0.000000  0.000000
O   3.110000  0.000000  0.000000
C  -0.985000  1.706070  0.000000
O  -1.555000  2.693339  0.000000
C  -0.985000 -1.706070  0.000000
O  -1.555000 -2.693339  0.000000
""",
        tags=frozenset(("closed_shell", "ecp", "heavy", "organometallic", "rel", "tm")),
        description="Ruthenium pentacarbonyl 4d trigonal-bipyramidal organometallic complex",
        extra={"ecp": "def2-svp"},
    ),
    MoleculeSpec(
        name="b20_cluster",
        basis="sto-6g",
        tier="medium",
        atoms="""
B   2.620000  0.000000  0.800000
B   2.119625  1.539997  0.800000
B   0.809625  2.491768  0.800000
B  -0.809625  2.491768  0.800000
B  -2.119625  1.539997  0.800000
B  -2.620000  0.000000  0.800000
B  -2.119625 -1.539997  0.800000
B  -0.809625 -2.491768  0.800000
B   0.809625 -2.491768  0.800000
B   2.119625 -1.539997  0.800000
B   2.491768  0.809625 -0.800000
B   1.539997  2.119625 -0.800000
B   0.000000  2.620000 -0.800000
B  -1.539997  2.119625 -0.800000
B  -2.491768  0.809625 -0.800000
B  -2.491768 -0.809625 -0.800000
B  -1.539997 -2.119625 -0.800000
B  -0.000000 -2.620000 -0.800000
B   1.539997 -2.119625 -0.800000
B   2.491768 -0.809625 -0.800000
""",
        tags=frozenset(("boron", "closed_shell", "cluster", "inorganic", "multiscale")),
        description="Double-ring D10d B20 all-boron cluster with multicenter delocalized bonding",
    ),
    MoleculeSpec(
        name="sio2_ring",
        basis="aug-cc-pvdz",
        tier="small",
        atoms="""
Si   1.480000  0.000000  0.000000
Si  -0.740000  1.281718  0.000000
Si  -0.740000 -1.281718  0.000000
O    0.740000  1.281718  0.000000
O   -1.480000  0.000000  0.000000
O    0.740000 -1.281718  0.000000
O    2.990000  0.000000  0.000000
O   -1.495000  2.589416  0.000000
O   -1.495000 -2.589416  0.000000
""",
        tags=frozenset(("closed_shell", "inorganic", "oxide", "polar", "silicate")),
        description="Cyclic trisilicate Si3O6 ring with bridging and terminal Si-O bonds",
    ),
    MoleculeSpec(
        name="sn_cl4_ecp",
        tier="tiny",
        atoms="""
Sn  0.000000  0.000000  0.000000
Cl  1.316359  1.316359  1.316359
Cl  1.316359 -1.316359 -1.316359
Cl -1.316359  1.316359 -1.316359
Cl -1.316359 -1.316359  1.316359
""",
        tags=frozenset(("closed_shell", "ecp", "heavy", "inorganic", "rel")),
        description="Tetrahedral tin(IV) chloride SnCl4 5th-period main-group ECP benchmark",
        extra={"ecp": "def2-svp"},
    ),
    MoleculeSpec(
        name="mn2_co10",
        basis="6-31g",
        tier="medium",
        atoms="""
Mn   0.000000   0.000000   1.450000
Mn   0.000000   0.000000  -1.450000
C    0.000000   0.000000   3.260000
O    0.000000   0.000000   4.400000
C    0.000000   0.000000  -3.260000
O    0.000000   0.000000  -4.400000
C    1.840000   0.000000   1.380000
O    2.980000   0.000000   1.340000
C   -1.840000   0.000000   1.380000
O   -2.980000   0.000000   1.340000
C    0.000000   1.840000   1.380000
O    0.000000   2.980000   1.340000
C    0.000000  -1.840000   1.380000
O    0.000000  -2.980000   1.340000
C    1.301076   1.301076  -1.380000
O    2.107178   2.107178  -1.340000
C   -1.301076   1.301076  -1.380000
O   -2.107178   2.107178  -1.340000
C   -1.301076  -1.301076  -1.380000
O   -2.107178  -2.107178  -1.340000
C    1.301076  -1.301076  -1.380000
O    2.107178  -2.107178  -1.340000
""",
        tags=frozenset(("closed_shell", "metal_metal", "organometallic", "tm")),
        description="Staggered D4d dimanganese decacarbonyl Mn2(CO)10 binuclear 3d metal-metal bond benchmark",
    ),
    MoleculeSpec(
        name="sb_f6_an_ecp",
        tier="tiny",
        charge=-1,
        atoms="""
Sb   0.000000   0.000000   0.000000
F    1.880000   0.000000   0.000000
F   -1.880000   0.000000   0.000000
F    0.000000   1.880000   0.000000
F    0.000000  -1.880000   0.000000
F    0.000000   0.000000   1.880000
F    0.000000   0.000000  -1.880000
""",
        tags=frozenset(
            ("anion", "closed_shell", "ecp", "heavy", "hypervalent", "inorganic", "rel")
        ),
        description="Octahedral Oh hexafluoroantimonate(V) [SbF6]- 5th-period hypervalent ECP anion",
        extra={"ecp": "def2-svp"},
    ),
    MoleculeSpec(
        name="caffeine",
        basis="6-31g*",
        tier="medium",
        atoms="""
N   -1.268200   0.528400   0.000000
C   -1.305900  -0.865700   0.000000
N   -0.118000  -1.563700   0.000000
C    1.097000  -0.916300   0.000000
C    1.070600   0.483200   0.000000
C   -0.088200   1.279700   0.000000
O   -2.387100  -1.441400   0.000000
O   -0.123500   2.502700   0.000000
N    2.385300   0.922500   0.000000
C    3.136900  -0.214700   0.000000
N    2.404800  -1.345200   0.000000
C   -2.551500   1.239100   0.000000
C   -0.175700  -3.025800   0.000000
C    2.878000   2.297400   0.000000
H    4.218000  -0.181500   0.000000
H   -2.371400   2.312700   0.000000
H   -3.123500   0.962800   0.889100
H   -3.123500   0.962800  -0.889100
H    0.838400  -3.425300   0.000000
H   -0.703000  -3.388600   0.886100
H   -0.703000  -3.388600  -0.886100
H    3.967500   2.275600   0.000000
H    2.548000   2.825600   0.896500
H    2.548000   2.825600  -0.896500
""",
        tags=frozenset(("closed_shell", "heterocycle", "organic", "polar")),
        description="Caffeine C8H10N4O2 heterocyclic purine alkaloid bio-organic benchmark",
    ),
    MoleculeSpec(
        name="co_nh3_6_3p",
        basis="6-31g**",
        tier="medium",
        charge=3,
        atoms="""
Co   0.000000   0.000000   0.000000
N    1.970000   0.000000   0.000000
H    2.320000   0.955000   0.000000
H    2.320000  -0.477500   0.827054
H    2.320000  -0.477500  -0.827054
N   -1.970000   0.000000   0.000000
H   -2.320000  -0.955000   0.000000
H   -2.320000   0.477500   0.827054
H   -2.320000   0.477500  -0.827054
N    0.000000   1.970000   0.000000
H    0.000000   2.320000   0.955000
H    0.827054   2.320000  -0.477500
H   -0.827054   2.320000  -0.477500
N    0.000000  -1.970000   0.000000
H    0.000000  -2.320000  -0.955000
H    0.827054  -2.320000   0.477500
H   -0.827054  -2.320000   0.477500
N    0.000000   0.000000   1.970000
H    0.955000   0.000000   2.320000
H   -0.477500   0.827054   2.320000
H   -0.477500  -0.827054   2.320000
N    0.000000   0.000000  -1.970000
H   -0.955000   0.000000  -2.320000
H    0.477500   0.827054  -2.320000
H    0.477500  -0.827054  -2.320000
""",
        tags=frozenset(("cation", "closed_shell", "coordination", "inorganic", "tm")),
        description="Octahedral low-spin hexaamminecobalt(III) [Co(NH3)6]3+ Werner coordination complex",
    ),
    MoleculeSpec(
        name="uracil",
        basis="6-311g**",
        tier="small",
        atoms="""
N   -1.224000  -0.678000   0.000000
C   -1.229000   0.692000   0.000000
N    0.042000   1.264000   0.000000
C    1.281000   0.619000   0.000000
C    1.179000  -0.822000   0.000000
C   -0.029000  -1.404000   0.000000
O   -2.251000   1.346000   0.000000
O    2.323000   1.248000   0.000000
H   -2.104000  -1.172000   0.000000
H    0.095000   2.275000   0.000000
H    2.101000  -1.391000   0.000000
H   -0.140000  -2.482000   0.000000
""",
        tags=frozenset(
            ("closed_shell", "heterocycle", "nucleobase", "organic", "polar")
        ),
        description="Planar Cs uracil C4H4N2O2 pyrimidine RNA nucleobase benchmark",
    ),
    MoleculeSpec(
        name="adamantane",
        basis="6-31+g*",
        tier="medium",
        atoms="""
C    0.889000   0.889000   0.889000
C    0.889000  -0.889000  -0.889000
C   -0.889000   0.889000  -0.889000
C   -0.889000  -0.889000   0.889000
C    1.778000   0.000000   0.000000
C   -1.778000   0.000000   0.000000
C    0.000000   1.778000   0.000000
C    0.000000  -1.778000   0.000000
C    0.000000   0.000000   1.778000
C    0.000000   0.000000  -1.778000
H    1.525000   1.525000   1.525000
H    1.525000  -1.525000  -1.525000
H   -1.525000   1.525000  -1.525000
H   -1.525000  -1.525000   1.525000
H    2.419000   0.635000  -0.635000
H    2.419000  -0.635000   0.635000
H   -2.419000   0.635000   0.635000
H   -2.419000  -0.635000  -0.635000
H    0.635000   2.419000  -0.635000
H   -0.635000   2.419000   0.635000
H    0.635000  -2.419000   0.635000
H   -0.635000  -2.419000  -0.635000
H    0.635000  -0.635000   2.419000
H   -0.635000   0.635000   2.419000
H    0.635000   0.635000  -2.419000
H   -0.635000  -0.635000  -2.419000
""",
        tags=frozenset(("aliphatic", "cage", "closed_shell", "organic")),
        description="Tetrahedral Td adamantane C10H16 diamondoid tricyclic hydrocarbon cage",
    ),
    MoleculeSpec(
        name="v_co6_an",
        basis="cc-pvdz",
        tier="medium",
        charge=-1,
        atoms="""
V    0.000000   0.000000   0.000000
C    1.930000   0.000000   0.000000
O    3.080000   0.000000   0.000000
C   -1.930000   0.000000   0.000000
O   -3.080000   0.000000   0.000000
C    0.000000   1.930000   0.000000
O    0.000000   3.080000   0.000000
C    0.000000  -1.930000   0.000000
O    0.000000  -3.080000   0.000000
C    0.000000   0.000000   1.930000
O    0.000000   0.000000   3.080000
C    0.000000   0.000000  -1.930000
O    0.000000   0.000000  -3.080000
""",
        tags=frozenset(("anion", "closed_shell", "organometallic", "tm")),
        description="Octahedral Oh hexacarbonylvanadate(-I) [V(CO)6]- 18-electron 3d carbonyl anion",
    ),
    MoleculeSpec(
        name="h2o_tetramer",
        basis="6-311+g**",
        tier="medium",
        atoms="""
O    1.390000   1.390000   0.000000
H    0.420000   1.440000   0.000000
H    1.620000   1.810000   0.830000
O   -1.390000   1.390000   0.000000
H   -1.440000   0.420000   0.000000
H   -1.810000   1.620000  -0.830000
O   -1.390000  -1.390000   0.000000
H   -0.420000  -1.440000   0.000000
H   -1.620000  -1.810000   0.830000
O    1.390000  -1.390000   0.000000
H    1.440000  -0.420000   0.000000
H    1.810000  -1.620000  -0.830000
""",
        tags=frozenset(("closed_shell", "cluster", "hbond", "nc")),
        description="Cyclic S4-symmetric water tetramer (H2O)4 cooperative hydrogen-bond cluster",
    ),
    MoleculeSpec(
        name="cr_h2o6_3p",
        basis="def2-svpd",
        tier="medium",
        charge=3,
        spin=3,
        atoms="""
Cr   0.000000   0.000000   0.000000
O    1.980000   0.000000   0.000000
H    2.563761   0.774676   0.000000
H    2.563761  -0.774676   0.000000
O   -1.980000   0.000000   0.000000
H   -2.563761   0.774676   0.000000
H   -2.563761  -0.774676   0.000000
O    0.000000   1.980000   0.000000
H    0.000000   2.563761   0.774676
H    0.000000   2.563761  -0.774676
O    0.000000  -1.980000   0.000000
H    0.000000  -2.563761   0.774676
H    0.000000  -2.563761  -0.774676
O    0.000000   0.000000   1.980000
H    0.774676   0.000000   2.563761
H   -0.774676   0.000000   2.563761
O    0.000000   0.000000  -1.980000
H    0.774676   0.000000  -2.563761
H   -0.774676   0.000000  -2.563761
""",
        tags=frozenset(("cation", "coordination", "ion", "open_shell", "tm")),
        description="High-spin quartet octahedral hexaaquachromium(III) [Cr(H2O)6]3+ d3 complex",
    ),
    MoleculeSpec(
        name="naphthalene_dimer",
        basis="def2-svpp",
        tier="large",
        atoms="""
C    0.000000   0.710000   0.000000
C    0.000000  -0.710000   0.000000
C    1.242000   1.404000   0.000000
C    2.435000   0.708000   0.000000
C    2.435000  -0.708000   0.000000
C    1.242000  -1.404000   0.000000
C   -1.242000   1.404000   0.000000
C   -2.435000   0.708000   0.000000
C   -2.435000  -0.708000   0.000000
C   -1.242000  -1.404000   0.000000
H    1.244000   2.492000   0.000000
H    3.377000   1.249000   0.000000
H    3.377000  -1.249000   0.000000
H    1.244000  -2.492000   0.000000
H   -1.244000   2.492000   0.000000
H   -3.377000   1.249000   0.000000
H   -3.377000  -1.249000   0.000000
H   -1.244000  -2.492000   0.000000
C    1.200000   0.710000   3.450000
C    1.200000  -0.710000   3.450000
C    2.442000   1.404000   3.450000
C    3.635000   0.708000   3.450000
C    3.635000  -0.708000   3.450000
C    2.442000  -1.404000   3.450000
C   -0.042000   1.404000   3.450000
C   -1.235000   0.708000   3.450000
C   -1.235000  -0.708000   3.450000
C   -0.042000  -1.404000   3.450000
H    2.444000   2.492000   3.450000
H    4.577000   1.249000   3.450000
H    4.577000  -1.249000   3.450000
H    2.444000  -2.492000   3.450000
H   -0.044000   2.492000   3.450000
H   -2.177000   1.249000   3.450000
H   -2.177000  -1.249000   3.450000
H   -0.044000  -2.492000   3.450000
""",
        tags=frozenset(
            ("aromatic", "closed_shell", "dimer", "nc", "organic", "pi_stack")
        ),
        description="Parallel-displaced pi-stacked naphthalene dimer (C10H8)2 dispersion complex",
    ),
    MoleculeSpec(
        name="propylene_oxide",
        basis="6-311++g**",
        tier="small",
        atoms="""
C  -0.1419   0.5256   0.0439
C   0.6929  -0.6305  -0.3125
O   0.9228   0.5621   0.4275
C  -1.5764   0.1422   0.0149
H   0.1931   1.4841  -0.3478
H   0.4660  -1.4547   0.3621
H   1.2016  -0.8404  -1.2512
H  -2.0695   0.7204  -0.7720
H  -2.1049   0.3688   0.9462
H  -1.6901  -0.9228  -0.2131
""",
        tags=frozenset(("chiral", "closed_shell", "organic", "polar", "spec")),
        description="(R)-Propylene oxide chiral epoxide benchmark for VCD, ROA, and optical rotation",
    ),
    MoleculeSpec(
        name="acetaldehyde",
        basis="tzvp",
        tier="small",
        atoms="""
C  -0.2361   0.3982   0.0000
O  -1.2389  -0.2816   0.0000
C   1.1618  -0.1499   0.0000
H  -0.3189   1.5031   0.0000
H   1.8942   0.6594   0.0000
H   1.3187  -0.7764   0.8834
H   1.3187  -0.7764  -0.8834
""",
        tags=frozenset(("closed_shell", "organic", "polar", "spec")),
        description="Acetaldehyde carbonyl benchmark for excited-state geometry optimization and GIAO-NMR",
    ),
    MoleculeSpec(
        name="ethanol",
        basis="cbsb7",
        tier="small",
        atoms="""
C  -1.1862  -0.2286   0.0000
C   0.2225   0.3318   0.0000
O   1.1489  -0.7510   0.0000
H  -1.9261   0.5772   0.0000
H  -1.3519  -0.8482   0.8878
H  -1.3519  -0.8482  -0.8878
H   0.3958   0.9585   0.8859
H   0.3958   0.9585  -0.8859
H   2.0422  -0.3886   0.0000
""",
        tags=frozenset(("closed_shell", "hbond", "organic", "polar")),
        description="Ethanol polar protic benchmark for continuum solvation, GIAO-NMR, and VPT2",
    ),
    MoleculeSpec(
        name="malonaldehyde",
        basis="cc-pvdz",
        tier="small",
        atoms="""
C   0.0000   0.0000  -0.7120
C   1.2210   0.0000  -0.0250
C  -1.2210   0.0000  -0.0250
O   1.1890   0.0000   1.2420
O  -1.1890   0.0000   1.2420
H   0.0000   0.0000   1.3650
H   0.0000   0.0000  -1.7980
H   2.1820   0.0000  -0.5420
H  -2.1820   0.0000  -0.5420
""",
        tags=frozenset(("closed_shell", "hbond", "organic", "polar", "ts_guess")),
        description="Malonaldehyde C2v intramolecular proton-transfer transition-state benchmark",
    ),
    MoleculeSpec(
        name="phenol",
        basis="dgdzvp",
        tier="small",
        atoms="""
C   0.0000   1.3910   0.0000
C   1.2090   0.6920   0.0000
C   1.2050  -0.7030   0.0000
C   0.0000  -1.4020   0.0000
C  -1.2050  -0.7030   0.0000
C  -1.2090   0.6920   0.0000
O   0.0000   2.7580   0.0000
H   0.9090   3.0810   0.0000
H   2.1480   1.2380   0.0000
H   2.1450  -1.2460   0.0000
H   0.0000  -2.4870   0.0000
H  -2.1450  -1.2460   0.0000
H  -2.1480   1.2380   0.0000
""",
        tags=frozenset(("aromatic", "closed_shell", "hbond", "organic", "polar")),
        description="Phenol polarizable aromatic fragment for PCM solvation, NMR, and TD-Opt workflows",
    ),
    MoleculeSpec(
        name="agcl_ecp",
        basis="lanl2dz",
        tier="tiny",
        atoms="""
Ag   0.0000   0.0000   0.0000
Cl   0.0000   0.0000   2.2810
""",
        tags=frozenset(("closed_shell", "diatomic", "ecp", "heavy", "polar", "tm")),
        description="Silver chloride 4d diatomic benchmark for LANL2DZ effective core potential",
        extra={"ecp": "lanl2dz"},
    ),
    MoleculeSpec(
        name="cdcl2_ecp",
        basis="sdd",
        tier="tiny",
        atoms="""
Cd   0.0000   0.0000   0.0000
Cl   0.0000   0.0000   2.2350
Cl   0.0000   0.0000  -2.2350
""",
        tags=frozenset(("closed_shell", "ecp", "heavy", "inorganic", "tm")),
        description="Linear cadmium dichloride 4d complex benchmark for Stuttgart-Dresden SDD ECP",
        extra={"ecp": "sdd"},
    ),
    MoleculeSpec(
        name="pd_co2_ecp",
        basis="sddall",
        tier="tiny",
        atoms="""
Pd   0.0000   0.0000   0.0000
C    0.0000   0.0000   1.9300
O    0.0000   0.0000   3.0650
C    0.0000   0.0000  -1.9300
O    0.0000   0.0000  -3.0650
""",
        tags=frozenset(("closed_shell", "ecp", "heavy", "organometallic", "tm")),
        description="Linear palladium dicarbonyl 4d organometallic complex for SDDALL ECP",
        extra={"ecp": "sddall"},
    ),
    MoleculeSpec(
        name="incl3_ecp",
        basis="cep-31g",
        tier="small",
        atoms="""
In   0.0000   0.0000   0.0000
Cl   2.3300   0.0000   0.0000
Cl  -1.1650   2.0180   0.0000
Cl  -1.1650  -2.0180   0.0000
""",
        tags=frozenset(("closed_shell", "ecp", "heavy", "inorganic")),
        description="Trigonal-planar indium trichloride heavy main-group benchmark for CEP-31G ECP",
        extra={"ecp": "cep-31g"},
    ),
    MoleculeSpec(
        name="sbh3_ecp",
        basis="shc",
        tier="tiny",
        atoms="""
Sb   0.0000   0.0000   0.0000
H    1.2450   0.0000  -1.1700
H   -0.6220   1.0780  -1.1700
H   -0.6220  -1.0780  -1.1700
""",
        tags=frozenset(("closed_shell", "ecp", "heavy", "inorganic", "polar")),
        description="Stibine C3v heavy pnictogen hydride benchmark for SHC effective core potential",
        extra={"ecp": "shc"},
    ),
    MoleculeSpec(
        name="sic_zincblende",
        basis="sto-3g",
        tier="tiny",
        atoms="""
Si   0.0000   0.0000   0.0000
C    1.0900   1.0900   1.0900
""",
        tags=frozenset(
            ("closed_shell", "multispecies", "pbc", "semiconductor", "solid")
        ),
        description="Zincblende silicon carbide primitive cell for multi-species UPF plane-wave DFT",
        extra={
            "pbc": True,
            "multispecies": True,
            "elements": ("Si", "C"),
            "a_bohr": [
                [0.0, 4.12, 4.12],
                [4.12, 0.0, 4.12],
                [4.12, 4.12, 0.0],
            ],
            "atoms_bohr": [
                ("Si", (0.0, 0.0, 0.0)),
                ("C", (2.06, 2.06, 2.06)),
            ],
            "mass_amu": [28.0855, 12.011],
        },
    ),
    MoleculeSpec(
        name="c70_fullerene",
        tier="large",
        basis="svp",
        atoms=_build_c70(),
        tags=frozenset(
            ("closed_shell", "cage", "fullerene", "pah", "intermediate_scale")
        ),
        description="D5h C70 fullerene cage (70 atoms)",
    ),
    MoleculeSpec(
        name="pd_pph3_2_cl2",
        tier="large",
        basis="def2-svp",
        atoms=_build_pd_pph3_2_cl2(),
        tags=frozenset(
            (
                "closed_shell",
                "organometallic",
                "tm",
                "ecp",
                "coordination",
                "intermediate_scale",
            )
        ),
        description="Trans-Pd(PPh3)2Cl2 4d organometallic catalyst (71 atoms)",
        extra={"ecp": "def2-svp"},
    ),
    MoleculeSpec(
        name="squalene",
        tier="large",
        basis="3-21g",
        atoms=_build_squalene(),
        tags=frozenset(
            ("closed_shell", "organic", "aliphatic", "alkene", "intermediate_scale")
        ),
        description="All-trans squalene triterpene natural product (80 atoms)",
    ),
    MoleculeSpec(
        name="heme_im",
        tier="large",
        basis="def2-sv",
        atoms=_build_heme_im(),
        tags=frozenset(
            ("closed_shell", "macrocycle", "tm", "coordination", "intermediate_scale")
        ),
        description="Fe(II)-etioporphyrin with axial imidazole active site (82 atoms)",
    ),
    MoleculeSpec(
        name="water_36",
        tier="large",
        basis="6-31g",
        atoms=_build_water_cluster(36),
        tags=frozenset(
            ("closed_shell", "hbond", "cluster", "polar", "intermediate_scale")
        ),
        description="3D H-bonded 36-water droplet (108 atoms)",
        extra={"mlip_delta": True},
    ),
    MoleculeSpec(
        name="polyala_15",
        tier="large",
        basis="sto-6g",
        atoms=_build_polyala(15),
        tags=frozenset(
            ("closed_shell", "organic", "amino_acid", "hbond", "intermediate_scale")
        ),
        description="Right-handed polyalanine-15 alpha-helix (153 atoms)",
    ),
    MoleculeSpec(
        name="water_64",
        tier="large",
        basis="6-31g*",
        atoms=_build_water_cluster(64),
        tags=frozenset(
            ("closed_shell", "hbond", "cluster", "polar", "intermediate_scale")
        ),
        description="3D H-bonded 64-water droplet (192 atoms)",
    ),
    MoleculeSpec(
        name="polyala_25",
        tier="large",
        basis="6-31g**",
        atoms=_build_polyala(25),
        tags=frozenset(
            ("closed_shell", "organic", "amino_acid", "hbond", "intermediate_scale")
        ),
        description="Right-handed polyalanine-25 alpha-helix (253 atoms)",
    ),
    MoleculeSpec(
        name="water_100",
        tier="large",
        basis="cc-pvdz",
        atoms=_build_water_cluster(100),
        tags=frozenset(
            ("closed_shell", "hbond", "cluster", "polar", "intermediate_scale")
        ),
        description="3D H-bonded 100-water solvent cluster (300 atoms)",
    ),
    MoleculeSpec(
        name="alkane_c110",
        tier="large",
        basis="dgdzvp",
        atoms=_build_alkane(110),
        tags=frozenset(
            ("closed_shell", "alkane", "aliphatic", "organic", "intermediate_scale")
        ),
        description="Linear n-alkane C110H222 aliphatic chain (332 atoms)",
    ),
    MoleculeSpec(
        name="polyala_50",
        tier="large",
        basis="svp",
        atoms=_build_polyala(50),
        tags=frozenset(
            ("closed_shell", "organic", "amino_acid", "hbond", "frontier_scale")
        ),
        description="Right-handed polyalanine-50 alpha-helix (503 atoms)",
    ),
    MoleculeSpec(
        name="water_170",
        tier="large",
        basis="3-21g",
        atoms=_build_water_cluster(170),
        tags=frozenset(("closed_shell", "hbond", "cluster", "polar", "frontier_scale")),
        description="3D 170-water frontier solvent cluster (510 atoms)",
        extra={"qm_natm": 24},
    ),
    MoleculeSpec(
        name="water_334",
        tier="large",
        basis="def2-sv",
        atoms=_build_water_cluster(334),
        tags=frozenset(("closed_shell", "hbond", "cluster", "polar", "frontier_scale")),
        description="3D 334-water thousand-atom solvent cluster (1002 atoms)",
        extra={"qm_natm": 27, "mlip_delta": True},
    ),
    MoleculeSpec(
        name="alkane_c340",
        tier="large",
        basis="def2-svpp",
        atoms=_build_alkane(340),
        tags=frozenset(
            ("closed_shell", "alkane", "aliphatic", "organic", "frontier_scale")
        ),
        description="Linear n-alkane C340H682 thousand-atom chain (1022 atoms)",
    ),
    MoleculeSpec(
        name="au_cl_co",
        tier="small",
        basis="def2-svp",
        atoms="""
Au  0.0000  0.0000  0.0000
Cl  0.0000  0.0000 -2.2600
C   0.0000  0.0000  1.9300
O   0.0000  0.0000  3.0600
""",
        tags=frozenset(
            ("closed_shell", "tm", "organometallic", "heavy", "ecp", "ecp_5d")
        ),
        description="Linear 5d gold(I) carbonyl chloride AuCl(CO) GenECP complex",
        extra={"ecp": "def2-svp"},
    ),
    MoleculeSpec(
        name="pt_cl2_nh3_2",
        tier="small",
        basis="def2-svp",
        atoms="""
Pt  0.0000  0.0000  0.0000
Cl  1.6500  1.6500  0.0000
Cl -1.6500  1.6500  0.0000
N   1.4500 -1.4500  0.0000
N  -1.4500 -1.4500  0.0000
H   2.3600 -1.0000  0.0000
H   1.3600 -2.0200  0.8300
H   1.3600 -2.0200 -0.8300
H  -2.3600 -1.0000  0.0000
H  -1.3600 -2.0200  0.8300
H  -1.3600 -2.0200 -0.8300
""",
        tags=frozenset(
            ("closed_shell", "tm", "coordination", "heavy", "ecp", "ecp_5d")
        ),
        description="Square-planar 5d cisplatin cis-[PtCl2(NH3)2] GenECP complex",
        extra={"ecp": "def2-svp"},
    ),
    MoleculeSpec(
        name="w_co6",
        tier="small",
        basis="def2-svp",
        atoms="""
W   0.0000  0.0000  0.0000
C   2.0600  0.0000  0.0000
O   3.2100  0.0000  0.0000
C  -2.0600  0.0000  0.0000
O  -3.2100  0.0000  0.0000
C   0.0000  2.0600  0.0000
O   0.0000  3.2100  0.0000
C   0.0000 -2.0600  0.0000
O   0.0000 -3.2100  0.0000
C   0.0000  0.0000  2.0600
O   0.0000  0.0000  3.2100
C   0.0000  0.0000 -2.0600
O   0.0000  0.0000 -3.2100
""",
        tags=frozenset(
            ("closed_shell", "tm", "organometallic", "heavy", "ecp", "ecp_5d")
        ),
        description="Octahedral 5d tungsten hexacarbonyl W(CO)6 GenECP complex",
        extra={"ecp": "def2-svp"},
    ),
    MoleculeSpec(
        name="hexabenzocoronene",
        tier="large",
        basis="6-31g",
        atoms=_build_hexabenzocoronene(),
        tags=frozenset(("closed_shell", "aromatic", "pah", "intermediate_scale")),
        description="Planar D6h peri-hexabenzocoronene C42H18 nanographene (60 atoms)",
    ),
    MoleculeSpec(
        name="ru_bpy3_2p",
        tier="large",
        basis="def2-svp",
        charge=2,
        atoms=_build_ru_bpy3(),
        tags=frozenset(
            (
                "closed_shell",
                "tm",
                "coordination",
                "cation",
                "ecp",
                "intermediate_scale",
            )
        ),
        description="D3 octahedral [Ru(bpy)3]^2+ photoredox catalyst (61 atoms)",
        extra={"ecp": "def2-svp"},
    ),
    MoleculeSpec(
        name="fe4s4_cys4",
        tier="large",
        basis="sto-6g",
        charge=-2,
        atoms=_build_fe4s4_cys4(),
        tags=frozenset(
            (
                "closed_shell",
                "tm",
                "cluster",
                "coordination",
                "anion",
                "intermediate_scale",
            )
        ),
        description="Td [Fe4S4(Cys)4]^2- iron-sulfur cubane bioinorganic cluster (60 atoms)",
    ),
    MoleculeSpec(
        name="cyclodextrin_alpha",
        tier="large",
        basis="6-31g*",
        atoms=_build_cyclodextrin_alpha(),
        tags=frozenset(
            ("closed_shell", "organic", "macrocycle", "hbond", "intermediate_scale")
        ),
        description="C6-symmetric alpha-cyclodextrin cyclic hexasaccharide macrocycle (126 atoms)",
    ),
    MoleculeSpec(
        name="cholesterol",
        tier="large",
        basis="6-31g**",
        atoms=_build_cholesterol(),
        tags=frozenset(
            ("closed_shell", "organic", "natural_product", "intermediate_scale")
        ),
        description="Fused tetracyclic steroid natural product cholesterol C27H46O (74 atoms)",
    ),
    MoleculeSpec(
        name="coronene_dimer",
        tier="large",
        basis="cc-pvdz",
        atoms=_build_coronene_dimer(),
        tags=frozenset(
            ("closed_shell", "aromatic", "pah", "nci", "pi_stack", "intermediate_scale")
        ),
        description="Parallel-displaced pi-stacked coronene dimer C48H24 (72 atoms)",
    ),
    MoleculeSpec(
        name="c60_coronene",
        tier="large",
        basis="dgdzvp",
        atoms=_build_c60_coronene(),
        tags=frozenset(
            (
                "closed_shell",
                "fullerene",
                "pah",
                "nci",
                "pi_stack",
                "supramolecular",
                "intermediate_scale",
            )
        ),
        description="Supramolecular C60-on-coronene host-guest pi-stacking complex C84H12 (96 atoms)",
    ),
    MoleculeSpec(
        name="rh_pph3_3_cl",
        tier="large",
        basis="def2-svp",
        atoms=_build_rh_pph3_3_cl(),
        tags=frozenset(
            (
                "closed_shell",
                "tm",
                "organometallic",
                "coordination",
                "ecp",
                "intermediate_scale",
            )
        ),
        description="Wilkinson hydrogenation catalyst [RhCl(PPh3)3] C54H45ClP3Rh (104 atoms)",
        extra={"ecp": "def2-svp"},
    ),
    MoleculeSpec(
        name="s_lactic_acid",
        tier="small",
        basis="6-31++g**",
        atoms="""
C     0.00000    0.00000    0.00000
H     0.08000   -0.12000   -1.08000
C    -1.25000    0.78000   -0.42000
H    -0.97097    1.72208   -0.89252
H    -1.84108    0.20018   -1.12929
H    -1.87173    1.00041    0.44806
O    -0.12000   -1.28000    0.56000
H    -0.84000   -1.76000    0.98000
C     1.28000    0.62000    0.45000
O     2.32576    0.28592   -0.05874
O     1.27162    1.55382    1.42484
H     1.74374    2.16757    1.99228
""",
        tags=frozenset(
            ("closed_shell", "c1_asym", "chiral", "organic", "polar", "hbond")
        ),
        description="Chiral (S)-lactic acid C3H6O3 (12 atoms, C1) for chiroptical response",
    ),
    MoleculeSpec(
        name="l_tryptophan",
        tier="medium",
        basis="dgdzvp2",
        atoms="""
N     0.00000    0.00000    0.00000
C     1.37500    0.00000    0.00000
C     1.81000    1.30000    0.00000
C     0.65000    2.15000    0.00000
C    -0.46000    1.29000    0.00000
C     0.49000    3.54000    0.00000
C    -0.80000    4.07000    0.00000
C    -1.91000    3.22000    0.00000
C    -1.76000    1.83000    0.00000
H    -0.62000   -0.80000    0.00000
H     1.98000   -0.89500    0.00000
H     1.35000    4.20000    0.00000
H    -0.94000    5.14500    0.00000
H    -2.90000    3.66000    0.00000
H    -2.62000    1.17000    0.00000
C     3.24000    1.65000    0.35000
H     3.52000    2.61000   -0.10000
H     3.56000    1.50000   -0.63000
C     3.92000    0.56000    1.18000
H     3.50000    1.14000    2.00000
N     5.20000    1.28000    1.46000
H     5.65000    2.10000    1.08000
H     5.72000    1.16000    2.32000
C     4.17000   -0.26000    1.80000
O     5.32000   -1.31000    1.50000
O     3.62000   -1.98000    2.75000
H     3.74000   -2.80000    3.27000
""",
        tags=frozenset(
            ("closed_shell", "c1_asym", "chiral", "amino_acid", "organic", "aromatic")
        ),
        description="Chiral L-tryptophan aromatic amino acid C11H12N2O2 (27 atoms, C1)",
    ),
    MoleculeSpec(
        name="pt_nh3_py_cl_br",
        tier="medium",
        basis="def2-svp",
        atoms="""
Pt    0.00000    0.00000    0.00000
Cl    2.31000    0.04000    0.08000
Br   -0.06000   -2.44000   -0.12000
N    -2.06000   -0.05000    0.07000
H    -2.44000    0.80193    0.46726
H    -2.44000   -0.82000    0.60916
H    -2.44000   -0.13193   -0.86642
N     0.04000    2.04000   -0.06000
C     0.68286    2.87343   -0.88282
C     0.58814    4.25547   -0.76159
C    -0.19820    4.79295    0.24488
C    -0.86287    3.92424    1.09562
C    -0.71939    2.55333    0.91197
H     1.28821    2.41582   -1.65763
H     1.12277    4.90262   -1.44589
H    -0.29117    5.86739    0.36387
H    -1.48661    4.30696    1.89398
H    -1.22363    1.84243    1.55737
""",
        tags=frozenset(
            (
                "closed_shell",
                "c1_asym",
                "tm",
                "coordination",
                "heavy",
                "ecp",
                "ecp_5d",
            )
        ),
        description="Mixed-ligand 5d complex [Pt(NH3)(py)ClBr] PtC5H8N2ClBr (18 atoms, C1)",
        extra={"ecp": "def2-svp"},
    ),
    MoleculeSpec(
        name="da_chiral_ts",
        tier="medium",
        basis="may-cc-pvdz",
        atoms="""
C    -1.42000    0.72000    0.00000
C    -0.71000   -0.48000    0.05000
C     0.71000   -0.48000   -0.03000
C     1.42000    0.72000    0.04000
C    -2.86000    0.85000   -0.32000
C    -1.28000    1.05000    2.32000
C     0.10000    1.08000    2.10000
C     0.82000   -0.16000    2.38000
O     0.25000   -1.22000    2.55000
H     1.91000   -0.08000    2.42000
H    -0.98000    1.68000   -0.25000
H    -1.26000   -1.41000    0.14000
H     1.26000   -1.41000   -0.12000
H     2.48000    0.68000   -0.18000
H     1.04000    1.66000   -0.32000
H    -3.42000    0.04000    0.14000
H    -3.02000    0.78000   -1.40000
H    -3.28000    1.80000    0.02000
H    -1.85000    0.22000    2.72000
H    -1.72000    2.02000    2.48000
H     0.58000    2.04000    2.26000
""",
        tags=frozenset(("closed_shell", "c1_asym", "ts_guess", "organic")),
        description="Asynchronous endo Diels-Alder TS (1-methylbutadiene + acrolein) C8H12O (21 atoms, C1)",
    ),
    MoleculeSpec(
        name="glycine_4h2o_c1",
        tier="medium",
        basis="jun-cc-pvdz",
        atoms="""
N    -1.28000    0.12000    0.18000
C    -0.02000   -0.48000   -0.32000
C     1.18000    0.36000    0.12000
O     1.02000    1.58000    0.34000
O     2.28000   -0.22000    0.22000
H    -1.98000   -0.60000    0.38000
H    -1.68000    0.78000   -0.48000
H    -1.08000    0.64000    1.04000
H     0.02000   -1.48000    0.12000
H    -0.06000   -0.54000   -1.41000
O     3.25000    1.92000    1.15000
H     2.62061    1.29061    0.79035
H     3.53598    1.52746    1.97809
O    -3.25000   -1.55000    1.10000
H    -3.05091   -2.34638    1.59774
H    -4.06432   -1.22138    1.48792
O    -1.85000    2.45000   -1.75000
H    -1.23944    2.24648   -1.03768
H    -2.36809    3.18739   -1.41918
O     2.65000   -2.55000   -1.15000
H     2.54881   -1.74046   -0.64404
H     3.46287   -2.42408   -1.64496
""",
        tags=frozenset(
            ("closed_shell", "c1_asym", "solvation", "hbond", "zwitterion", "polar")
        ),
        description="Microsolvated glycine zwitterion with four disordered waters C2H13NO6 (22 atoms, C1)",
    ),
    MoleculeSpec(
        name="fe_his_cys_h2o_c1",
        tier="medium",
        basis="def2-svp",
        charge=0,
        spin=4,
        atoms="""
Fe    0.00000    0.00000    0.00000
N     2.06000    0.15000    0.28000
C     3.15063    0.62613    0.86474
N     4.18591   -0.14431    0.53454
C     3.74040   -1.14243   -0.28630
C     2.41524   -0.95665   -0.44328
H     3.17453    1.50116    1.50368
H     5.13459   -0.00124    0.84684
H     4.38380   -1.90775   -0.69900
H     1.71443   -1.54327   -1.02227
S    -1.72000    1.48000    0.38000
C    -3.17000    2.43000   -0.17000
H    -2.86666    3.41066   -0.53734
H    -3.68726    1.90551   -0.97375
H    -3.86859    2.57167    0.65496
O    -0.22000   -1.96000   -0.45000
C     0.13000   -3.14000   -0.77000
O     1.31000   -3.50000   -0.55000
H    -0.15000   -4.02000   -1.35000
O    -0.92000   -0.28000    1.92000
H    -1.64022   -0.47206    2.52498
H    -0.30400   -1.00624    2.04136
""",
        tags=frozenset(("open_shell", "c1_asym", "tm", "coordination")),
        description="High-spin distorted tetrahedral bioinorganic site [Fe(Im)(SMe)(HCOO)(H2O)] (22 atoms, C1)",
    ),
    MoleculeSpec(
        name="ala_val_phe_leu_tyr",
        tier="large",
        basis="svp",
        atoms=_build_ala_val_phe_leu_tyr(),
        tags=frozenset(
            (
                "closed_shell",
                "c1_asym",
                "intermediate_scale",
                "amino_acid",
                "organic",
                "hbond",
                "chiral",
            )
        ),
        description="Chiral asymmetric pentapeptide Ala-Val-Phe-Leu-Tyr C32H45N5O7 (89 atoms, C1)",
    ),
    MoleculeSpec(
        name="sic_p1_defect",
        tier="small",
        basis="sto-3g",
        atoms="""
Si    0.09525    0.18521    0.12700
C     1.66691    1.42878    1.61399
Si    2.19609    0.43393    2.35484
C     0.57151    2.30192    2.72526
""",
        tags=frozenset(
            ("closed_shell", "c1_asym", "multispecies", "pbc", "semiconductor", "solid")
        ),
        description="Strained triclinic Si2C2 defect cell for P1 unreduced-IBZ plane-wave DFT",
        extra={
            "pbc": True,
            "multispecies": True,
            "elements": ("Si", "C"),
            "a_bohr": [[7.45, 0.42, 0.28], [0.34, 7.72, 0.51], [0.25, 0.39, 8.08]],
            "atoms_bohr": [
                ("Si", (0.18, 0.35, 0.24)),
                ("C", (3.15, 2.7, 3.05)),
                ("Si", (4.15, 0.82, 4.45)),
                ("C", (1.08, 4.35, 5.15)),
            ],
            "mass_amu": [28.0855, 12.011, 28.0855, 12.011],
        },
    ),
    MoleculeSpec(
        name="h2o_nh3_c1",
        tier="tiny",
        basis="apr-cc-pvdz",
        atoms="""
O   -1.48000    0.06000   -0.08000
H   -0.52000    0.02000    0.04000
H   -1.76000    0.88000    0.34000
N    1.46000   -0.05000    0.07000
H    1.88000   -0.82000   -0.44000
H    1.76000    0.79000   -0.41000
H    1.86000   -0.08000    1.01000
""",
        tags=frozenset(
            (
                "closed_shell",
                "c1_asym",
                "dimer",
                "hbond",
                "nc",
                "polar",
                "eda",
                "topology",
            )
        ),
        description="Asymmetric C1 water-ammonia hydrogen-bonded heterodimer",
        extra={"frags": (3, 4)},
    ),
    MoleculeSpec(
        name="formic_h2o_c1",
        tier="small",
        basis="d95",
        atoms="""
C   -1.35000   -0.08000    0.02000
O   -0.88000    1.04000   -0.11000
O   -0.64000   -1.20000    0.16000
H   -2.43000   -0.20000    0.02000
H    0.31000   -0.96000    0.14000
O    1.98000    0.21000   -0.14000
H    1.28000    0.88000   -0.02000
H    2.54000    0.34000    0.63000
""",
        tags=frozenset(
            (
                "closed_shell",
                "c1_asym",
                "dimer",
                "hbond",
                "nc",
                "polar",
                "eda",
                "topology",
            )
        ),
        description="Asymmetric C1 formic acid-water cyclic hydrogen-bonded heterodimer",
        extra={"frags": (5, 3)},
    ),
    MoleculeSpec(
        name="clf_nh3",
        tier="tiny",
        basis="midix",
        atoms="""
F   -2.63000    0.00000    0.00000
Cl  -1.00000    0.00000    0.00000
N    1.55000    0.00000    0.00000
H    1.93000    0.94000    0.00000
H    1.93000   -0.47000    0.81406
H    1.93000   -0.47000   -0.81406
""",
        tags=frozenset(
            ("closed_shell", "dimer", "halogen_bond", "nc", "polar", "row2", "eda")
        ),
        description="ClF-NH3 sigma-hole halogen-bonded complex",
        extra={"frags": (2, 4)},
    ),
    MoleculeSpec(
        name="pyridine_h2o_c1",
        tier="small",
        basis="6-311g*",
        atoms="""
N    0.00000    0.00000    1.34000
C    1.14200    0.00000    0.66000
C    1.19500    0.00000   -0.73000
C    0.00000    0.00000   -1.44000
C   -1.19500    0.00000   -0.73000
C   -1.14200    0.00000    0.66000
H    2.06000    0.00000    1.24000
H    2.15500    0.00000   -1.23500
H    0.00000    0.00000   -2.52500
H   -2.15500    0.00000   -1.23500
H   -2.06000    0.00000    1.24000
O    0.36000    0.72000    4.02000
H    0.15000    0.32000    3.15000
H    1.22000    0.38000    4.29000
""",
        tags=frozenset(
            (
                "closed_shell",
                "c1_asym",
                "dimer",
                "hbond",
                "aromatic",
                "heterocycle",
                "nc",
                "polar",
                "eda",
                "topology",
            )
        ),
        description="Asymmetric C1 pyridine-water hydrogen-bonded heterodimer",
        extra={"frags": (11, 3)},
    ),
    MoleculeSpec(
        name="c6h6_h2o_c1",
        tier="small",
        basis="d95v",
        atoms="""
C    1.39500    0.00000    0.00000
C    0.69750    1.20811    0.00000
C   -0.69750    1.20811    0.00000
C   -1.39500    0.00000    0.00000
C   -0.69750   -1.20811    0.00000
C    0.69750   -1.20811    0.00000
H    2.48000    0.00000    0.00000
H    1.24000    2.14774    0.00000
H   -1.24000    2.14774    0.00000
H   -2.48000    0.00000    0.00000
H   -1.24000   -2.14774    0.00000
H    1.24000   -2.14774    0.00000
O    0.42000    0.28000    3.24000
H    0.16000   -0.14000    2.40000
H    1.31000    0.02000    3.48000
""",
        tags=frozenset(
            (
                "closed_shell",
                "c1_asym",
                "dimer",
                "pi_stack",
                "aromatic",
                "nc",
                "eda",
                "topology",
            )
        ),
        description="Asymmetric C1 benzene-water OH-pi heterodimer",
        extra={"frags": (12, 3)},
    ),
    MoleculeSpec(
        name="h2o_trimer_c1",
        tier="small",
        basis="def2-tzvp",
        atoms="""
O   -1.61000   -0.88000    0.08000
H   -0.78000   -1.38000   -0.02000
H   -2.18000   -1.26000   -0.59000
O    1.24000   -1.08000   -0.12000
H    1.28000   -0.12000   -0.04000
H    1.86000   -1.36000    0.56000
O    0.34000    1.62000    0.06000
H   -0.46000    1.08000    0.10000
H    0.58000    1.94000    0.94000
""",
        tags=frozenset(
            (
                "closed_shell",
                "c1_asym",
                "trimer",
                "cluster",
                "hbond",
                "nc",
                "polar",
                "eda",
                "topology",
            )
        ),
        description="Asymmetric C1 cyclic water trimer for three-fragment EDA and QTAIM",
        extra={"frags": (3, 3, 3)},
    ),
    MoleculeSpec(
        name="bicyclo111pentane",
        tier="small",
        basis="6-31+g*",
        atoms="""
C     0.00000    0.00000    0.92500
C     0.00000    0.00000   -0.92500
H     0.00000    0.00000    2.01500
H     0.00000    0.00000   -2.01500
C     1.24000    0.00000    0.00000
H     1.92000    0.00000   -0.86000
H     1.92000    0.00000    0.86000
C    -0.62000    1.07387    0.00000
H    -0.96000    1.66277   -0.86000
H    -0.96000    1.66277    0.86000
C    -0.62000   -1.07387    0.00000
H    -0.96000   -1.66277   -0.86000
H    -0.96000   -1.66277    0.86000
""",
        tags=frozenset(
            ("closed_shell", "cage", "ring", "strained", "organic", "topology")
        ),
        description="Bicyclo[1.1.1]pentane strained cage for QTAIM ring and cage critical points",
    ),
    MoleculeSpec(
        name="h2o2_skew_c1",
        tier="tiny",
        basis="def2-qzvp",
        atoms="""
O     0.00000    0.00000    0.00000
O     1.45600    0.00000    0.00000
H    -0.13361    0.95066    0.00000
H     1.97328   -0.39730    0.98335
""",
        tags=frozenset(("closed_shell", "polar", "chiral", "nlo", "c1_asym")),
        description="Asymmetric skewed C1 hydrogen peroxide for RT-TDDFT, Ehrenfest, SHG, ORD, and ECD",
    ),
    MoleculeSpec(
        name="s_fluorooxirane",
        tier="small",
        basis="cc-pvtz",
        atoms="""
O     0.00000    1.23800    0.00000
C    -0.73500    0.00000    0.00000
C     0.73500    0.00000    0.00000
F    -1.45500   -0.50000   -1.05000
H    -1.28500   -0.45000    0.82000
H     1.28500   -0.45000    0.82000
H     1.28500   -0.45000   -0.82000
""",
        tags=frozenset(
            ("closed_shell", "organic", "polar", "chiral", "nlo", "c1_asym")
        ),
        description="Chiral C1 (S)-2-fluorooxirane for gauge-invariant ORD, ECD, SHG, and RT-TDDFT",
    ),
    MoleculeSpec(
        name="s_alaninol_c1",
        tier="small",
        basis="def2-svpd",
        atoms="""
C     0.00000    0.00000    0.00000
C     1.52500    0.00000    0.00000
C    -0.50833   -0.71889    1.24516
N    -0.48833    1.38122    0.00000
O     2.00035    1.06955    0.81286
H    -0.36500   -0.51619   -0.89406
H     1.89090   -0.90010    0.50494
H     1.89051    0.05483   -1.03074
H     1.08664    1.18397    0.51442
H    -0.99670    1.73707    0.80322
H    -0.99670    1.73707   -0.80322
H    -1.09512   -0.02615    1.85200
H    -1.13478   -1.56276    0.94865
H     0.34038   -1.08328    1.82771
""",
        tags=frozenset(
            ("closed_shell", "organic", "polar", "chiral", "nlo", "c1_asym")
        ),
        description="Chiral C1 (S)-2-aminopropan-1-ol for ORD, ECD, TPA, and RT-TDDFT",
    ),
    MoleculeSpec(
        name="p_nitroaniline",
        tier="small",
        basis="dgdzvp2",
        atoms="""
C    -1.39500    0.00000    0.00000
C    -0.69750    1.20811    0.00000
C     0.69750    1.20811    0.00000
C     1.39500    0.00000    0.00000
C     0.69750   -1.20811    0.00000
C    -0.69750   -1.20811    0.00000
H    -1.23950    2.14688    0.00000
H     1.23950    2.14688    0.00000
H     1.23950   -2.14688    0.00000
H    -1.23950   -2.14688    0.00000
N    -2.77000    0.00000    0.00000
H    -3.29000    0.86000    0.12000
H    -3.29000   -0.86000    0.12000
N     2.85000    0.00000    0.00000
O     3.44000    1.08000    0.00000
O     3.44000   -1.08000    0.00000
""",
        tags=frozenset(("closed_shell", "organic", "polar", "push_pull", "nlo")),
        description="Push-pull donor-acceptor p-nitroaniline chromophore for SHG, gamma, and TPA",
    ),
    MoleculeSpec(
        name="r_3methylcyclopentanone",
        tier="small",
        basis="may-cc-pvdz",
        atoms="""
C     1.22000    0.00000    0.00000
C     0.38000    1.18000    0.12000
C    -1.05000    0.72000   -0.26000
C    -1.02000   -0.76000    0.15000
C     0.36000   -1.19000   -0.05000
O     2.43500    0.00000    0.02000
C    -1.30552    0.87742   -1.75518
H     0.72292    1.96327   -0.56404
H     0.39842    1.55822    1.14744
H    -1.80974    1.27417    0.30099
H    -1.69850   -1.34546   -0.47921
H    -1.30758   -0.87219    1.20059
H     0.45888   -1.67866   -1.02491
H     0.64887   -1.89016    0.74079
H    -0.53468    1.51611   -2.19145
H    -1.27925   -0.10330   -2.23471
H    -2.28586    1.33234   -1.91153
""",
        tags=frozenset(
            ("closed_shell", "organic", "polar", "chiral", "nlo", "c1_asym")
        ),
        description="Chiral C1 (R)-3-methylcyclopentanone for carbonyl ORD, ECD, TPA, and MCD",
    ),
    MoleculeSpec(
        name="bn_p1_polar",
        tier="tiny",
        basis="sto-3g",
        atoms="""
B     0.05292    0.10584    0.07938
N     1.41819    0.97898    0.75143
B     1.98441    2.16963    1.56107
N     0.71439    2.61943    2.40776
""",
        tags=frozenset(
            (
                "c1_asym",
                "closed_shell",
                "multispecies",
                "pbc",
                "polar",
                "semiconductor",
                "solid",
            )
        ),
        description="Distorted P1 polar boron nitride cell for MLWF, Berry polarization, Born charges, piezoelectricity, and topology",
        extra={
            "pbc": True,
            "epw_pbc": True,
            "wannier_pbc": True,
            "polar_pbc": True,
            "ncmag_pbc": True,
            "eels_pbc": True,
            "ncmag_soc_xi": 0.035,
            "ncmag_rashba": 0.020,
            "ncmag_stoner": 0.42,
            "elements": ["B", "N"],
            "a_bohr": [
                [6.9, 0.18, -0.12],
                [0.14, 6.75, 0.22],
                [-0.16, 0.19, 6.65],
            ],
            "atoms_bohr": [
                ("B", (0.1, 0.2, 0.15)),
                ("N", (2.68, 1.85, 1.42)),
                ("B", (3.75, 4.1, 2.95)),
                ("N", (1.35, 4.95, 4.55)),
            ],
            "chain_a_bohr": [[5.6, 0.0, 0.0]],
            "chain_atoms_bohr": [
                ("B", (0.0, 0.0, 0.0)),
                ("N", (2.75, 0.12, -0.08)),
            ],
            "mass_amu": [10.81, 14.007, 10.81, 14.007],
        },
    ),
    MoleculeSpec(
        name="lih_p1_chain",
        tier="tiny",
        basis="sto-3g",
        atoms="""
Li    0.04233    0.07938    0.05292
H     1.56107    0.66147    0.44980
Li    2.19609    2.03733    1.27003
H     0.76731    2.46067    2.30192
""",
        tags=frozenset(
            (
                "c1_asym",
                "closed_shell",
                "ionic",
                "multispecies",
                "pbc",
                "polar",
                "solid",
            )
        ),
        description="Distorted P1 ionic LiH periodic chain for MLWF, Berry-phase polarization, Born ASR, and piezoelectric response",
        extra={
            "pbc": True,
            "bridge_rt": True,
            "wannier_pbc": True,
            "polar_pbc": True,
            "gipaw_pbc": True,
            "q_nuc_barn": [-0.0401, 0.0, -0.0401, 0.0],
            "elements": ["Li", "H"],
            "a_bohr": [
                [7.8, 0.16, -0.1],
                [0.12, 7.5, 0.18],
                [-0.14, 0.15, 7.3],
            ],
            "atoms_bohr": [
                ("Li", (0.08, 0.15, 0.1)),
                ("H", (2.95, 1.25, 0.85)),
                ("Li", (4.15, 3.85, 2.4)),
                ("H", (1.45, 4.65, 4.35)),
            ],
            "chain_a_bohr": [[6.2, 0.0, 0.0]],
            "chain_atoms_bohr": [
                ("Li", (0.0, 0.0, 0.0)),
                ("H", (3.05, 0.08, -0.05)),
            ],
            "mass_amu": [6.94, 1.008, 6.94, 1.008],
        },
    ),
    MoleculeSpec(
        name="mgo_p1_distorted",
        tier="tiny",
        basis="sto-3g",
        atoms="""
Mg    0.06350    0.09525    0.07408
O     1.82566    0.87314    0.63501
Mg    2.32838    2.30192    1.71983
O     0.82022    2.69880    2.61943
""",
        tags=frozenset(
            (
                "c1_asym",
                "closed_shell",
                "correlated",
                "ionic",
                "multispecies",
                "oxide",
                "pbc",
                "solid",
            )
        ),
        description="Distorted P1 magnesium oxide cell for DFT+U+V, linear-response U, periodic DMET, and DMFT",
        extra={
            "pbc": True,
            "corr_pbc": True,
            "ncmag_pbc": True,
            "ncmag_soc_xi": 0.045,
            "ncmag_rashba": 0.025,
            "ncmag_stoner": 0.45,
            "elements": ["Mg", "O"],
            "a_bohr": [
                [8.1, 0.2, -0.15],
                [0.16, 7.85, 0.24],
                [-0.18, 0.21, 7.7],
            ],
            "atoms_bohr": [
                ("Mg", (0.12, 0.18, 0.14)),
                ("O", (3.45, 1.65, 1.2)),
                ("Mg", (4.4, 4.35, 3.25)),
                ("O", (1.55, 5.1, 4.95)),
            ],
            "chain_a_bohr": [[7.4, 0.0, 0.0]],
            "chain_atoms_bohr": [
                ("Mg", (0.0, 0.0, 0.0)),
                ("O", (3.65, 0.1, -0.06)),
            ],
            "mass_amu": [24.305, 15.999, 24.305, 15.999],
        },
    ),
    MoleculeSpec(
        name="h_chain_pbc",
        tier="tiny",
        basis="sto-3g",
        atoms="""
H     0.00000    0.00000    0.00000
H     1.27003    0.32809   -0.13229
H     2.93693   -0.29105    0.41276
H     4.28634    0.25401   -0.34397
""",
        tags=frozenset(("c1_asym", "closed_shell", "correlated", "pbc", "solid")),
        description="Peierls-dimerized P1 periodic hydrogen chain for MLWF, linear-response U, DMET, and DMFT",
        extra={
            "pbc": True,
            "wannier_pbc": True,
            "corr_pbc": True,
            "elements": ["H"],
            "a_bohr": [
                [11.2, 0.18, -0.12],
                [0.14, 9.6, 0.16],
                [-0.15, 0.12, 9.4],
            ],
            "atoms_bohr": [
                ("H", (0.0, 0.0, 0.0)),
                ("H", (2.4, 0.62, -0.25)),
                ("H", (5.55, -0.55, 0.78)),
                ("H", (8.1, 0.48, -0.65)),
            ],
            "chain_a_bohr": [[11.2, 0.0, 0.0]],
            "chain_atoms_bohr": [
                ("H", (0.0, 0.0, 0.0)),
                ("H", (2.4, 0.06, -0.04)),
                ("H", (5.6, -0.05, 0.03)),
                ("H", (8.0, 0.04, -0.03)),
            ],
            "mass_amu": [1.008, 1.008, 1.008, 1.008],
        },
    ),
    MoleculeSpec(
        name="li_atom",
        tier="tiny",
        basis="aug-cc-pvtz",
        atoms="""
Li    0.00000    0.00000    0.00000
""",
        spin=1,
        tags=frozenset(("atom", "open_shell", "qmc")),
        description="Open-shell doublet Li atom for UHF AFQMC, Slater-Jastrow VMC, and Fixed-Node DMC",
        extra={"qmc": True},
    ),
    MoleculeSpec(
        name="lih_mol",
        tier="tiny",
        basis="def2-tzvpd",
        atoms="""
Li    0.00000    0.00000    0.00000
H     0.00000    0.00000    1.59500
""",
        tags=frozenset(("closed_shell", "diatomic", "polar", "qmc")),
        description="Polar LiH diatomic for RHF AFQMC, Slater-Jastrow VMC, and Fixed-Node DMC",
        extra={"qmc": True},
    ),
    MoleculeSpec(
        name="h2_stretched",
        tier="tiny",
        basis="daug-cc-pvdz",
        atoms="""
H     0.00000    0.00000    0.00000
H     0.00000    0.00000    2.00000
""",
        tags=frozenset(
            ("closed_shell", "diatomic", "multireference", "qmc", "static_corr")
        ),
        description="Stretched H2 bond (2.0 A) for multi-determinant phaseless AFQMC",
        extra={"qmc": True, "qmc_multidet": True},
    ),
    MoleculeSpec(
        name="beo_p1_quad",
        tier="tiny",
        basis="sto-3g",
        atoms="""
Be     0.05292   0.07408   0.06350
O      1.56107   0.66147   0.34397
Be     1.93150   2.03733   1.29648
O      0.60855   1.87858   2.56651
""",
        tags=frozenset(
            (
                "c1_asym",
                "closed_shell",
                "ionic",
                "multispecies",
                "pbc",
                "polar",
                "solid",
            )
        ),
        description="Distorted P1 BeO polar quadrupolar crystal for GIPAW NMR, EFG/NQR, EELS, and scattering",
        extra={
            "pbc": True,
            "anharm_pbc": True,
            "gipaw_pbc": True,
            "eels_pbc": True,
            "elements": ["Be", "O"],
            "a_bohr": [
                [6.4, 0.18, -0.12],
                [0.14, 6.3, 0.16],
                [-0.15, 0.12, 6.2],
            ],
            "atoms_bohr": [
                ("Be", (0.10, 0.14, 0.12)),
                ("O", (2.95, 1.25, 0.65)),
                ("Be", (3.65, 3.85, 2.45)),
                ("O", (1.15, 3.55, 4.85)),
            ],
            "chain_a_bohr": [[6.2, 0.0, 0.0]],
            "chain_atoms_bohr": [
                ("Be", (0.0, 0.0, 0.0)),
                ("O", (2.85, 0.08, -0.05)),
            ],
            "q_nuc_barn": [0.05288, -0.02558, 0.05288, -0.02558],
            "mass_amu": [9.012, 15.999, 9.012, 15.999],
        },
    ),
    MoleculeSpec(
        name="h6_wire",
        tier="tiny",
        basis="sto-3g",
        atoms="""
H      0.00000   0.00000   0.00000
H      0.95000   0.00000   0.00000
H      1.92000   0.45000   0.20000
H      2.84000  -0.18000   0.58000
H      3.85000   0.00000   0.00000
H      4.80000   0.00000   0.00000
""",
        tags=frozenset(("c1_asym", "closed_shell", "negf", "wire")),
        description="Non-orthogonal GTO H6 molecular wire with C1 scattering core for NEGF transport",
        extra={
            "negf": True,
            "left_bulk_ao": [0],
            "left_ao": [1],
            "dev_ao": [2, 3],
            "right_ao": [4],
            "right_bulk_ao": [5],
            "ep_pair": [0, 1],
        },
    ),
    MoleculeSpec(
        name="li6_wire",
        tier="tiny",
        basis="sto-3g",
        atoms="""
Li     0.00000   0.00000   0.00000
Li     2.80000   0.00000   0.00000
Li     5.65000   0.52000   0.24000
Li     8.28000  -0.22000   0.68000
Li    11.20000   0.00000   0.00000
Li    14.00000   0.00000   0.00000
""",
        tags=frozenset(("c1_asym", "closed_shell", "metal", "negf", "wire")),
        description="Multi-channel non-orthogonal GTO Li6 metallic wire with C1 core for NEGF transport",
        extra={
            "negf": True,
            "left_bulk_ao": [0, 1, 2, 3, 4],
            "left_ao": [5, 6, 7, 8, 9],
            "dev_ao": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
            "right_ao": [20, 21, 22, 23, 24],
            "right_bulk_ao": [25, 26, 27, 28, 29],
            "ep_pair": [1, 6],
        },
    ),
    MoleculeSpec(
        name="hf_h2o_c1",
        tier="tiny",
        basis="6-311+g**",
        atoms="""
O      0.00000   0.00000   0.00000
H      0.95720   0.00000   0.00000
H     -0.23999   0.92663   0.00000
H      0.85000  -1.15000   1.12000
F      1.35000  -1.82000   1.56000
""",
        tags=frozenset(("c1_asym", "closed_shell", "dimer", "hbond", "mlip", "polar")),
        description="Asymmetric C1 H-bonded HF-H2O complex for active-learning MLIP AIMD and Tier-2 bridge roundtrips",
        extra={"mlip_aimd": True, "bridge_rt": True},
    ),
    MoleculeSpec(
        name="alh3_p1_sc",
        tier="tiny",
        basis="sto-3g",
        atoms="""
Al     0.06350   0.09525   0.07938
H      1.71983   0.13229   0.09525
H      0.22225   1.93150   0.44980
H     -0.18521   0.29105   2.09025
""",
        tags=frozenset(
            (
                "c1_asym",
                "closed_shell",
                "hydride",
                "multispecies",
                "pbc",
                "solid",
                "superconductor",
            )
        ),
        description="Distorted P1 AlH3 hydride crystal for sparse anharmonic FC3/FC4, SSCHA, and Wannier EPW superconductivity",
        extra={
            "pbc": True,
            "anharm_pbc": True,
            "epw_pbc": True,
            "elements": ["Al", "H"],
            "a_bohr": [
                [7.4, 0.22, -0.14],
                [0.16, 7.2, 0.19],
                [-0.18, 0.15, 7.3],
            ],
            "atoms_bohr": [
                ("Al", (0.12, 0.18, 0.15)),
                ("H", (3.25, 0.25, 0.18)),
                ("H", (0.42, 3.65, 0.85)),
                ("H", (-0.35, 0.55, 3.95)),
            ],
            "chain_a_bohr": [[7.4, 0.0, 0.0]],
            "chain_atoms_bohr": [
                ("Al", (0.0, 0.0, 0.0)),
                ("H", (3.20, 0.12, -0.08)),
            ],
            "mass_amu": [26.982, 1.008, 1.008, 1.008],
        },
    ),
    MoleculeSpec(
        name="ibuprofen_c1",
        tier="medium",
        basis="6-31g*",
        atoms=_build_ibuprofen_c1(),
        tags=frozenset(("aromatic", "c1_asym", "chiral", "closed_shell", "organic")),
        description="Chiral (S)-ibuprofen drug for large-basis TZVP DFT, RIJCOSX, and MP2 stress",
    ),
    MoleculeSpec(
        name="binol_c1",
        tier="medium",
        basis="def2-svpp",
        atoms=_build_binol_c1(),
        tags=frozenset(
            ("aromatic", "c1_asym", "chiral", "closed_shell", "nlo", "organic")
        ),
        description="Axial-chiral (R)-BINOL for TZVP DFT, RIJCOSX, and chiroptical stress",
    ),
    MoleculeSpec(
        name="naproxen_c1",
        tier="medium",
        basis="apr-cc-pvdz",
        atoms=_build_naproxen_c1(),
        tags=frozenset(
            ("aromatic", "c1_asym", "chiral", "closed_shell", "nlo", "organic")
        ),
        description="Chiral (S)-naproxen drug for large-basis TZVP DFT and chiroptical stress",
    ),
    MoleculeSpec(
        name="co_porphyrin_c1",
        tier="medium",
        basis="3-21g",
        spin=1,
        atoms=_build_co_porphyrin_c1(),
        tags=frozenset(("c1_asym", "coordination", "macrocycle", "open_shell", "tm")),
        description="Ruffled C1 open-shell 3d Co(II) meso-methyl porphyrin aqua complex for UKS stress",
    ),
    MoleculeSpec(
        name="erythromycin_frag_c1",
        tier="large",
        basis="def2-sv",
        atoms=_build_erythromycin_frag_c1(),
        tags=frozenset(
            (
                "c1_asym",
                "chiral",
                "closed_shell",
                "intermediate_scale",
                "macrocycle",
                "organic",
            )
        ),
        description="Chiral 14-membered macrolactone erythronolide core for intermediate C1 DFT and RIJCOSX stress",
    ),
    MoleculeSpec(
        name="ala4_12h2o_c1",
        tier="large",
        basis="def2-svpp",
        atoms=_build_ala4_12h2o_c1(),
        tags=frozenset(
            (
                "amino_acid",
                "c1_asym",
                "closed_shell",
                "hbond",
                "intermediate_scale",
                "organic",
                "solvation",
            )
        ),
        description="C1 solvated Ala4 tetrapeptide with 12 explicit water molecules for intermediate DFT and RIJCOSX stress",
    ),
    MoleculeSpec(
        name="pd_phosphane_c1",
        tier="large",
        basis="def2-svp",
        atoms=_build_pd_phosphane_c1(),
        tags=frozenset(
            (
                "c1_asym",
                "closed_shell",
                "coordination",
                "ecp",
                "intermediate_scale",
                "organometallic",
                "tm",
            )
        ),
        description="Asymmetric C1 Pd(II) mixed-phosphane catalyst for intermediate ECP DFT stress",
        extra={"ecp": "def2-svp"},
    ),
    MoleculeSpec(
        name="water_24_etoh_c1",
        tier="large",
        basis="6-31g",
        atoms=_build_water_24_etoh_c1(),
        tags=frozenset(
            (
                "c1_asym",
                "closed_shell",
                "cluster",
                "hbond",
                "intermediate_scale",
                "polar",
            )
        ),
        description="Disordered C1 24-water ethanol cluster for intermediate DFT and RIJCOSX stress",
    ),
    MoleculeSpec(
        name="ethanol_80_c1",
        tier="large",
        basis="sto-6g",
        atoms=_build_ethanol_80_c1(),
        tags=frozenset(
            (
                "c1_asym",
                "closed_shell",
                "cluster",
                "frontier_scale",
                "hbond",
                "organic",
                "polar",
            )
        ),
        description="Disordered C1 80-ethanol cluster (720 atoms) for frontier GFN2-xTB, PM7, and QM/MM scaling stress",
        extra={"qm_natm": 27},
    ),
    MoleculeSpec(
        name="as_f_cl_br_c1",
        tier="tiny",
        basis="cc-pvdz",
        atoms="""
As   0.00000    0.00000    0.00000
F    1.72000    0.11000   -0.58000
Cl  -0.98000    1.62000   -0.78000
Br  -0.89000   -1.74000   -1.02000
""",
        tags=frozenset(
            ("c1_asym", "chiral", "closed_shell", "heavy", "inorganic", "polar", "rel")
        ),
        description="Chiral pyramidal C1 AsFClBr for all-electron 4c-DCB, X2C spinor decoupling, and X2C-TZVP",
    ),
    MoleculeSpec(
        name="au_cl_ph2me_c1",
        tier="small",
        basis="def2-svp",
        atoms="""
Au   0.00000    0.00000    0.00000
Cl  -2.29000    0.08000   -0.05000
P    2.25000   -0.06000    0.04000
H    2.78000    1.18000    0.45000
H    2.82000   -0.38000   -1.22000
C    2.96000   -1.28000    1.22000
H    4.04000   -1.16000    1.31000
H    2.52000   -1.15000    2.21000
H    2.72000   -2.28000    0.85000
""",
        tags=frozenset(
            (
                "c1_asym",
                "closed_shell",
                "coordination",
                "ecp",
                "ecp_5d",
                "heavy",
                "organometallic",
                "rel",
                "tm",
            )
        ),
        description="Asymmetric C1 Au(I) chloro-methylphosphine complex for 5d relativistic X2C and ECP DFT",
        extra={"ecp": "def2-svp"},
    ),
    MoleculeSpec(
        name="twisted_c2h2fcl_c1",
        tier="tiny",
        basis="def2-svp",
        atoms="""
C   -0.71000    0.04000    0.02000
C    0.72000   -0.05000   -0.03000
F   -1.38000    1.19000    0.21000
H   -1.24000   -0.88000   -0.24000
Cl   1.46000    0.26000   -1.56000
H    1.21000   -0.25000    0.92000
""",
        tags=frozenset(
            (
                "alkene",
                "c1_asym",
                "closed_shell",
                "diradicaloid",
                "multireference",
                "organic",
                "static_corr",
            )
        ),
        description="Twisted C1 1-chloro-2-fluoroethene diradicaloid for CASSCF, XMS-CASPT2, and CASSCF-TZVP",
    ),
    MoleculeSpec(
        name="imidazole_formic_c1",
        tier="small",
        basis="6-311g*",
        atoms="""
N    0.00000    0.00000    0.00000
C    1.32000    0.04000    0.05000
N    1.76000    1.31000    0.12000
C    0.65000    2.11000    0.10000
C   -0.44000    1.28000    0.02000
H    1.95000   -0.83000    0.03000
H    2.72000    1.61000    0.19000
H    0.72000    3.19000    0.15000
H   -1.48000    1.56000   -0.01000
H   -1.45000   -1.40000    0.72000
O   -2.14000   -2.06000    0.96000
C   -1.81000   -3.27000    1.39000
O   -2.65000   -4.11000    1.63000
H   -0.73000   -3.43000    1.50000
""",
        tags=frozenset(
            (
                "aromatic",
                "c1_asym",
                "closed_shell",
                "dimer",
                "eda",
                "hbond",
                "heterocycle",
                "nc",
                "polar",
                "topology",
            )
        ),
        description="Asymmetric C1 imidazole-formic acid H-bonded donor-acceptor complex for SAPT0, ALMO-EDA, and QTAIM/ELF/NCI",
        extra={"frags": (9, 5)},
    ),
    MoleculeSpec(
        name="s_2nitropropanal_c1",
        tier="small",
        basis="epr-ii",
        atoms="""
C    0.00000    0.00000    0.00000
H   -0.28000   -0.98000    0.38000
C    1.49000    0.18000    0.18000
O    2.02000    1.26000    0.35000
H    2.09000   -0.75000    0.15000
C   -0.44000    0.12000   -1.46000
H   -0.04000   -0.70000   -2.06000
H   -1.53000    0.11000   -1.56000
H   -0.06000    1.07000   -1.85000
N   -0.72000    1.06000    0.82000
O   -1.93000    1.14000    0.66000
O   -0.04000    1.76000    1.56000
""",
        tags=frozenset(
            (
                "c1_asym",
                "chiral",
                "closed_shell",
                "nlo",
                "organic",
                "polar",
                "push_pull",
            )
        ),
        description="Chiral C1 (S)-2-nitropropanal push-pull chromophore for RT-TDDFT, SHG, ORD/ECD, and aug-cc-pVDZ MP2",
    ),
    MoleculeSpec(
        name="aln_p1_polar",
        tier="tiny",
        basis="sto-3g",
        atoms="""
Al    0.06350    0.09525    0.07408
N     1.65103    1.06894    0.79377
Al    2.25429    2.45538    1.77803
N     0.85727    2.93164    2.78347
""",
        tags=frozenset(
            (
                "c1_asym",
                "closed_shell",
                "correlated",
                "multispecies",
                "pbc",
                "polar",
                "semiconductor",
                "solid",
            )
        ),
        description="Distorted P1 polar aluminum nitride cell for MLWF, DFT+U linear response, NC-Mag MAE/DMI, and GIPAW NMR/EFG",
        extra={
            "pbc": True,
            "wannier_pbc": True,
            "polar_pbc": True,
            "corr_pbc": True,
            "ncmag_pbc": True,
            "gipaw_pbc": True,
            "eels_pbc": True,
            "ncmag_soc_xi": 0.040,
            "ncmag_rashba": 0.022,
            "ncmag_stoner": 0.44,
            "elements": ["Al", "N"],
            "a_bohr": [
                [7.6, 0.19, -0.14],
                [0.15, 7.45, 0.21],
                [-0.17, 0.18, 7.35],
            ],
            "atoms_bohr": [
                ("Al", (0.12, 0.18, 0.14)),
                ("N", (3.12, 2.02, 1.50)),
                ("Al", (4.26, 4.64, 3.36)),
                ("N", (1.62, 5.54, 5.26)),
            ],
            "chain_a_bohr": [[6.8, 0.0, 0.0]],
            "chain_atoms_bohr": [
                ("Al", (0.0, 0.0, 0.0)),
                ("N", (3.35, 0.11, -0.07)),
            ],
            "q_nuc_barn": [0.1466, 0.02044, 0.1466, 0.02044],
            "mass_amu": [26.982, 14.007, 26.982, 14.007],
        },
    ),
    MoleculeSpec(
        name="li4h2_wire_c1",
        tier="tiny",
        basis="sto-3g",
        atoms="""
Li   0.00000    0.18000    0.09000
Li   2.55000    0.62000    0.45000
H    4.32000   -0.44000   -0.31000
H    5.88000    0.34000    0.58000
Li   7.92000    0.52000   -0.49000
Li  10.74000   -0.28000    0.36000
""",
        tags=frozenset(("c1_asym", "closed_shell", "metal", "negf", "wire")),
        description="Asymmetric C1 Li2-H2-Li2 heteroatomic molecular junction for NEGF ballistic transport and LOE-IETS",
        extra={
            "negf": True,
            "left_bulk_ao": [0, 1, 2, 3, 4],
            "left_ao": [5, 6, 7, 8, 9],
            "dev_ao": [10, 11],
            "right_ao": [12, 13, 14, 15, 16],
            "right_bulk_ao": [17, 18, 19, 20, 21],
            "ep_pair": [0, 1],
        },
    ),
    MoleculeSpec(
        name="bh_nh2_rad_c1",
        tier="tiny",
        basis="epr-iii",
        spin=1,
        atoms="""
B    0.00000    0.00000    0.00000
H   -0.96000    0.68000    0.25000
N    1.38000   -0.12000    0.08000
H    1.88000    0.72000   -0.21000
H    1.76000   -0.95000   -0.38000
""",
        tags=frozenset(("c1_asym", "open_shell", "polar", "qmc", "radical")),
        description="Non-planar C1 open-shell doublet aminoboryl radical for UHF AFQMC, Slater-Jastrow VMC, and Fixed-Node DMC",
        extra={"qmc": True},
    ),
    MoleculeSpec(
        name="ala6_24h2o_c1",
        tier="large",
        basis="6-31g*",
        atoms=_build_ala6_24h2o_c1(),
        tags=frozenset(
            (
                "amino_acid",
                "c1_asym",
                "chiral",
                "closed_shell",
                "hbond",
                "intermediate_scale",
                "organic",
                "solvation",
            )
        ),
        description="C1 solvated Ala6 hexapeptide with 24 explicit water molecules (135 atoms) for intermediate-scale DFT, RIJCOSX, and xTB stress",
    ),
    MoleculeSpec(
        name="rh_cl_co_nh3_ph2me_c1",
        tier="small",
        basis="def2-svp",
        atoms="""
Rh   0.00000    0.00000    0.00000
Cl   2.34000    0.12000   -0.08000
C   -1.84000   -0.09000    0.11000
O   -2.99000   -0.16000    0.18000
N    0.05000    2.12000    0.14000
H    0.88000    2.55000   -0.25000
H   -0.76000    2.54000   -0.31000
H    0.02000    2.36000    1.13000
P   -0.11000   -2.26000   -0.15000
H    0.92000   -2.95000   -0.83000
H   -1.26000   -2.83000   -0.74000
C   -0.04000   -2.92000    1.56000
H    0.85000   -2.55000    2.07000
H   -0.92000   -2.61000    2.13000
H   -0.01000   -4.01000    1.51000
""",
        tags=frozenset(
            (
                "c1_asym",
                "chiral",
                "closed_shell",
                "coordination",
                "ecp",
                "heavy",
                "organometallic",
                "tm",
            )
        ),
        description="Chiral C1 4d Rh(I) mixed-ligand catalyst RhCl(CO)(NH3)(PH2Me) with ECP for hybrid DFT and gradients",
        extra={"ecp": "def2-svp"},
    ),
    MoleculeSpec(
        name="ir_cl_co_nh3_ph3_c1",
        tier="small",
        basis="def2-svp",
        atoms="""
Ir   0.00000    0.00000    0.00000
Cl   2.36000    0.14000   -0.11000
C   -1.86000   -0.10000    0.13000
O   -3.01000   -0.18000    0.24000
N    0.08000    2.14000    0.19000
H    0.94000    2.54000   -0.18000
H   -0.71000    2.58000   -0.28000
H    0.03000    2.38000    1.18000
P   -0.14000   -2.29000   -0.18000
H    0.84000   -3.04000   -0.86000
H   -1.34000   -2.81000   -0.72000
H   -0.02000   -2.84000    1.12000
""",
        tags=frozenset(
            (
                "c1_asym",
                "chiral",
                "closed_shell",
                "coordination",
                "ecp",
                "ecp_5d",
                "heavy",
                "organometallic",
                "tm",
            )
        ),
        description="Chiral C1 5d Ir(I) mixed-ligand catalyst IrCl(CO)(NH3)(PH3) with ECP for hybrid DFT and gradients",
        extra={"ecp": "def2-svp"},
    ),
    MoleculeSpec(
        name="chf_oh_rad_c1",
        tier="tiny",
        basis="dgtzvp",
        spin=1,
        atoms="""
C    0.00000    0.00000    0.00000
F    1.33000    0.11000   -0.18000
O   -0.68000    1.17000    0.26000
H   -0.44000   -0.89000   -0.44000
H   -1.58000    1.09000   -0.08000
""",
        tags=frozenset(
            (
                "c1_asym",
                "chiral",
                "open_shell",
                "organic",
                "polar",
                "radical",
            )
        ),
        description="Pyramidalized C1 fluorohydroxymethyl doublet radical for UMP2, UCCSD, and def2-TZVP UKS",
    ),
    MoleculeSpec(
        name="h2o_h2s_c1",
        tier="tiny",
        basis="cbsb7",
        atoms="""
O    0.00000    0.00000    0.00000
H    0.95700    0.04000   -0.05000
H   -0.24000    0.92700    0.11000
S   -1.52000   -2.68000    0.92000
H   -0.96000   -1.56000    0.43000
H   -2.64000   -2.18000    0.37000
""",
        tags=frozenset(
            (
                "c1_asym",
                "closed_shell",
                "dimer",
                "eda",
                "hbond",
                "nc",
                "polar",
                "row2",
                "sapt",
            )
        ),
        description="Skewed C1 H2O-H2S hydrogen-bonded dimer for DCBS SAPT2+(3) and F-SAPT0 decomposition",
        extra={"frags": (3, 3)},
    ),
    MoleculeSpec(
        name="h2n_no_c1",
        tier="tiny",
        basis="6-31+g**",
        atoms="""
N    0.00000    0.00000    0.00000
N    1.33000    0.08000   -0.06000
O    1.94000    1.13000    0.19000
H   -0.46000    0.79000   -0.46000
H   -0.42000   -0.88000    0.29000
""",
        tags=frozenset(
            (
                "c1_asym",
                "closed_shell",
                "nlo",
                "polar",
                "spec",
            )
        ),
        description="Pyramidalized C1 nitrosamine chromophore for DF-ADC(2) and EOM-EE-CCSD excited states",
    ),
    MoleculeSpec(
        name="bp_p1_distorted",
        tier="tiny",
        basis="sto-3g",
        atoms="""
B    0.05292    0.07938    0.06350
P    1.58753    1.03190    0.84668
B    2.32838    2.48713    1.85212
P    0.89960    2.96339    2.80464
""",
        tags=frozenset(
            (
                "c1_asym",
                "closed_shell",
                "multispecies",
                "pbc",
                "polar",
                "semiconductor",
                "solid",
                "superconductor",
            )
        ),
        description="Distorted P1 boron phosphide 3D solid for sparse anharmonic SSCHA, Wannier EPW Tc, and GIPAW NMR/EFG",
        extra={
            "pbc": True,
            "anharm_pbc": True,
            "epw_pbc": True,
            "gipaw_pbc": True,
            "elements": ["B", "P"],
            "a_bohr": [
                [7.85, 0.21, -0.15],
                [0.17, 7.70, 0.22],
                [-0.19, 0.16, 7.60],
            ],
            "atoms_bohr": [
                ("B", (0.10, 0.15, 0.12)),
                ("P", (3.00, 1.95, 1.60)),
                ("B", (4.40, 4.70, 3.50)),
                ("P", (1.70, 5.60, 5.30)),
            ],
            "chain_a_bohr": [[7.0, 0.0, 0.0]],
            "chain_atoms_bohr": [
                ("B", (0.0, 0.0, 0.0)),
                ("P", (3.45, 0.12, -0.08)),
            ],
            "q_nuc_barn": [0.04059, 0.0, 0.04059, 0.0],
            "mass_amu": [10.811, 30.974, 10.811, 30.974],
        },
    ),
    MoleculeSpec(
        name="h2s2_skew_c1",
        tier="tiny",
        basis="6-31++g**",
        atoms="""
S    0.00000    0.00000    0.00000
S    2.06000    0.04000   -0.03000
H   -0.12000    1.33000    0.16000
H    2.18000   -0.18000    1.37000
""",
        tags=frozenset(
            (
                "c1_asym",
                "chiral",
                "closed_shell",
                "polar",
                "row2",
            )
        ),
        description="Skewed C1 chiral disulfide for high-L def2-QZVP RIJCOSX-B3LYP and DF-MP2",
    ),
    MoleculeSpec(
        name="ala5_30h2o_c1",
        tier="large",
        basis="6-31g**",
        atoms=_build_ala5_30h2o_c1(),
        tags=frozenset(
            (
                "amino_acid",
                "c1_asym",
                "chiral",
                "closed_shell",
                "hbond",
                "intermediate_scale",
                "organic",
                "solvation",
            )
        ),
        description="Solvated C1 Ala5 pentapeptide with 30 explicit water molecules (143 atoms) for intermediate-scale stress",
    ),
    MoleculeSpec(
        name="meoh_100_c1",
        tier="huge",
        basis="cc-pvdz",
        atoms=_build_meoh_100_c1(),
        tags=frozenset(
            (
                "c1_asym",
                "closed_shell",
                "cluster",
                "frontier_scale",
                "hbond",
                "organic",
                "polar",
            )
        ),
        description="Disordered C1 100-methanol frontier cluster (600 atoms) for GFN2-xTB, PM7, and PBE/xTB QM/MM",
        extra={"qm_natm": 12},
    ),
    MoleculeSpec(
        name="chf_cho_rad_c1",
        tier="tiny",
        basis="d95",
        spin=1,
        atoms="""
C   0.00000    0.00000    0.00000
C   1.41000    0.06000    0.04000
O   2.18000    1.03000   -0.19000
F  -0.78000    1.08000    0.34000
H  -0.48000   -0.96000   -0.22000
H   1.89000   -0.91000    0.36000
""",
        tags=frozenset(("c1_asym", "chromophore", "open_shell", "polar", "radical")),
        description="Twisted C1 open-shell doublet fluorovinoxy radical chromophore for UKS TD-B3LYP excited states",
    ),
    MoleculeSpec(
        name="chfcl_oh_c1",
        tier="tiny",
        basis="midix",
        atoms="""
C   0.00000    0.00000    0.00000
F  -0.52000    1.18000   -0.46000
Cl -0.62000   -1.36000   -0.94000
O   1.38000    0.05000    0.06000
H   1.72000    0.91000    0.32000
H  -0.31000   -0.12000    1.04000
""",
        tags=frozenset(("c1_asym", "chiral", "closed_shell", "organic", "polar")),
        description="Asymmetric C1 chiral chlorofluoromethanol for DLPNO-CCSD(T) and canonical CCSD(T)",
    ),
    MoleculeSpec(
        name="s_2_chloropropanoic_c1",
        tier="small",
        basis="def2-tzvp",
        atoms="""
C   0.00000    0.00000    0.00000
C   1.52000    0.05000    0.02000
O   2.16000    1.08000    0.19000
O   2.12000   -1.15000   -0.18000
H   3.08000   -1.02000   -0.11000
Cl -0.58000    1.62000   -0.48000
C  -0.61000   -1.04000   -0.93000
H  -0.31000   -0.18000    1.03000
H  -0.25000   -2.04000   -0.67000
H  -1.70000   -1.02000   -0.86000
H  -0.32000   -0.84000   -1.97000
""",
        tags=frozenset(
            ("c1_asym", "chiral", "closed_shell", "organic", "polar", "solvation")
        ),
        description="Asymmetric C1 chiral 2-chloropropanoic acid for CPCM analytic gradient and SMD solvation",
    ),
    MoleculeSpec(
        name="h2c_si_hf_c1",
        tier="tiny",
        basis="cc-pvtz",
        atoms="""
C   0.00000    0.00000    0.00000
Si  1.76000    0.09000   -0.06000
H  -0.52000    0.94000    0.26000
H  -0.56000   -0.91000   -0.29000
F   2.48000    1.12000   -0.98000
H   2.42000   -0.86000    0.88000
""",
        tags=frozenset(("c1_asym", "closed_shell", "multireference", "polar", "row2")),
        description="Twisted C1 fluorosilaethene diradicaloid for XMS-CASPT2 and DMRG-CASSCF",
    ),
    MoleculeSpec(
        name="chcl_nh2_rad_c1",
        tier="tiny",
        basis="6-31g**",
        spin=1,
        atoms="""
C   0.00000    0.00000    0.00000
N   1.39000    0.08000   -0.05000
Cl -0.78000    1.51000    0.34000
H  -0.49000   -0.94000   -0.26000
H   1.84000    0.91000   -0.42000
H   1.88000   -0.76000    0.29000
""",
        tags=frozenset(("c1_asym", "epr", "open_shell", "polar", "radical")),
        description="Pyramidalized C1 open-shell doublet chloroaminomethyl radical for EPR g-tensor and hyperfine coupling",
    ),
    MoleculeSpec(
        name="chf_cn_oh_c1",
        tier="tiny",
        basis="d95v",
        atoms="""
C   0.00000    0.00000    0.00000
C   1.46000    0.04000   -0.04000
N   2.61000    0.09000   -0.09000
F  -0.53000    1.22000   -0.38000
O  -0.56000   -0.99000   -0.83000
H  -0.24000   -1.84000   -0.46000
H  -0.31000   -0.21000    1.03000
""",
        tags=frozenset(("c1_asym", "chiral", "closed_shell", "organic", "polar")),
        description="Asymmetric C1 chiral cyanofluoromethanol for PBE0 GIAO NMR shielding and NLO response",
    ),
    MoleculeSpec(
        name="alp_p1_distorted",
        tier="tiny",
        basis="sto-3g",
        atoms="""
Al   0.06350    0.09525    0.07938
P    1.71983    1.13773    0.97898
Al   2.56651    2.69880    2.01087
P    1.03190    3.25444    3.04277
""",
        tags=frozenset(
            (
                "c1_asym",
                "closed_shell",
                "multispecies",
                "pbc",
                "polar",
                "semiconductor",
                "solid",
            )
        ),
        description="Distorted P1 aluminum phosphide 3D solid for periodic G0W0/BSE and active-learning MLIP AIMD",
        extra={
            "pbc": True,
            "mlip_aimd": True,
            "elements": ["Al", "P"],
            "a_bohr": [
                [8.65, 0.24, -0.18],
                [0.19, 8.48, 0.26],
                [-0.22, 0.17, 8.35],
            ],
            "atoms_bohr": [
                ("Al", (0.12, 0.18, 0.15)),
                ("P", (3.25, 2.15, 1.85)),
                ("Al", (4.85, 5.10, 3.80)),
                ("P", (1.95, 6.15, 5.75)),
            ],
            "mass_amu": [26.982, 30.974, 26.982, 30.974],
        },
    ),
    MoleculeSpec(
        name="ala7_45h2o_c1",
        tier="large",
        basis="dgdzvp",
        atoms=_build_ala7_45h2o_c1(),
        tags=frozenset(
            (
                "c1_asym",
                "closed_shell",
                "intermediate_scale",
                "organic",
                "peptide",
                "polar",
                "solvation",
            )
        ),
        description="208-atom C1 solvated Ala7 heptapeptide with 45 explicit waters for intermediate DFT and GFN2-xTB stress",
    ),
    MoleculeSpec(
        name="acetonitrile_105_c1",
        tier="huge",
        basis="svp",
        atoms=_build_acetonitrile_105_c1(),
        tags=frozenset(
            (
                "c1_asym",
                "closed_shell",
                "frontier_scale",
                "organic",
                "polar",
                "qmmm",
            )
        ),
        description="630-atom C1 disordered acetonitrile frontier solvent shell for GFN2-xTB, PM7, and QM/MM PBE/xTB",
        extra={"qm_natm": 12},
    ),
    MoleculeSpec(
        name="s_4_f_mandelate_et_c1",
        tier="medium",
        basis="6-31+g*",
        atoms=_build_s_4_f_mandelate_et_c1(),
        tags=frozenset(
            (
                "basis_stress",
                "c1_asym",
                "chiral",
                "closed_shell",
                "organic",
                "polar",
                "solvation",
            )
        ),
        description="25-atom chiral C1 ethyl (S)-4-fluoromandelate drug ester for TZVP MP2, PBE0, and CPCM-PBE-D3BJ",
    ),
    MoleculeSpec(
        name="chf_noh_c1",
        tier="tiny",
        basis="6-311g**",
        atoms="""
C   0.00000    0.00000    0.00000
N   1.28000    0.05000    0.04000
O   2.18000    1.04000   -0.28000
H   2.84000    0.82000    0.39000
F  -0.68000    1.16000    0.26000
H  -0.54000   -0.93000   -0.19000
""",
        tags=frozenset(("c1_asym", "closed_shell", "organic", "polar", "spec")),
        description="Twisted 6-atom C1 fluoroxime for EOM-CCSD, TZVP ADC(2), and TZVP PBE0 analytic gradient",
    ),
    MoleculeSpec(
        name="ser_asp_motif_c1",
        tier="large",
        basis="3-21g",
        atoms=_build_helix_protein("SDAVGS", n_water=4, seed=1.0),
        tags=frozenset(
            (
                "c1_asym",
                "chiral",
                "closed_shell",
                "intermediate_scale",
                "organic",
                "peptide",
                "polar",
                "protein",
                "solvation",
            )
        ),
        description="83-atom C1 Ser-Asp-Ala-Val-Gly-Ser catalytic-motif alpha-helix with 4 active-site waters",
    ),
    MoleculeSpec(
        name="alpha_helix_14mer_c1",
        tier="large",
        basis="def2-sv",
        atoms=_build_helix_protein("AVLGSDFAVGSLAD", n_water=0, seed=2.0),
        tags=frozenset(
            (
                "c1_asym",
                "chiral",
                "closed_shell",
                "intermediate_scale",
                "organic",
                "peptide",
                "polar",
                "protein",
            )
        ),
        description="185-atom C1 heterogeneous 14-residue alpha-helical miniprotein for intermediate GFN2-xTB and DFT stress",
    ),
    MoleculeSpec(
        name="solv_miniprotein_c1",
        tier="huge",
        basis="def2-svpp",
        atoms=_build_helix_protein(
            "AVLGSDFAVGSLADFVGS", n_water=125, seed=3.0, prepend_ligand=True
        ),
        tags=frozenset(
            (
                "c1_asym",
                "chiral",
                "closed_shell",
                "frontier_scale",
                "organic",
                "peptide",
                "polar",
                "protein",
                "qmmm",
                "solvation",
            )
        ),
        description="626-atom C1 solvated 18-residue miniprotein with bound acetamide-water active site for GFN2-xTB and QM/MM",
        extra={"qm_natm": 12},
    ),
    MoleculeSpec(
        name="ir_br_co_nh3_ph3_c1",
        tier="small",
        basis="def2-svp",
        atoms="""
Ir  0.00000    0.00000    0.00000
Br  2.50000    0.08000    0.11000
C  -1.85000    0.04000   -0.09000
O  -2.99000    0.11000   -0.18000
N   0.06000    2.12000   -0.14000
H   0.92000    2.51000    0.24000
H  -0.71000    2.56000    0.36000
H   0.02000    2.42000   -1.11000
P  -0.09000   -2.29000    0.16000
H   0.98000   -2.98000   -0.44000
H  -1.18000   -2.96000   -0.46000
H  -0.12000   -2.82000    1.48000
""",
        tags=frozenset(
            (
                "c1_asym",
                "closed_shell",
                "coordination",
                "ecp",
                "ecp_5d",
                "heavy",
                "organometallic",
                "rel",
                "tm",
            )
        ),
        description="Asymmetric C1 5d Ir(I) bromo-carbonyl-ammine-phosphane complex for GenECP B3LYP and PBE gradient",
        extra={"ecp": "def2-svp"},
    ),
    MoleculeSpec(
        name="hcooh_hf_dimer_c1",
        tier="tiny",
        basis="6-311+g**",
        atoms="""
C   0.00000    0.00000    0.00000
O   1.20000    0.06000    0.04000
O  -0.68000    1.15000   -0.09000
H  -0.04000    1.88000   -0.02000
H  -0.62000   -0.90000    0.05000
H   2.68000   -0.44000    0.58000
F   3.54000   -0.78000    0.84000
""",
        tags=frozenset(
            ("c1_asym", "closed_shell", "dimer", "eda", "hbond", "nci", "polar", "sapt")
        ),
        description="Twisted C1 H-bonded formic acid-HF dimer for SAPT2+(3), F-SAPT0, and ALMO-EDA",
        extra={"frags": [5, 2]},
    ),
    MoleculeSpec(
        name="s_2_fluoropropanal_c1",
        tier="tiny",
        basis="6-311++g**",
        atoms="""
C   0.00000    0.00000    0.00000
C   1.51000    0.08000    0.05000
O   2.22000    1.03000   -0.19000
H   1.96000   -0.89000    0.34000
F  -0.48000    1.26000   -0.38000
H  -0.34000   -0.18000    1.03000
C  -0.62000   -1.08000   -0.88000
H  -0.25000   -2.06000   -0.57000
H  -1.71000   -1.05000   -0.82000
H  -0.34000   -0.91000   -1.92000
""",
        tags=frozenset(
            (
                "c1_asym",
                "chiral",
                "chromophore",
                "closed_shell",
                "nlo",
                "organic",
                "polar",
                "rttddft",
            )
        ),
        description="Chiral C1 (S)-2-fluoropropanal carbonyl chromophore for hybrid RT-TDDFT, SHG NLO, and TZVP PBE0 gradient",
    ),
    MoleculeSpec(
        name="lif_p1_distorted",
        tier="tiny",
        basis="sto-3g",
        atoms="""
Li     0.05821    0.08996    0.07408
F      1.51345    1.02660    0.88902
Li     2.28605    2.41305    1.78862
F      0.92077    2.89989    2.70939
""",
        tags=frozenset(
            (
                "c1_asym",
                "closed_shell",
                "multispecies",
                "pbc",
                "polar",
                "semiconductor",
                "solid",
            )
        ),
        description="Distorted P1 lithium fluoride 3D ionic insulator solid for PW-PBE stress, G0W0/BSE, and MLIP AIMD",
        extra={
            "pbc": True,
            "mlip_aimd": True,
            "pw_pbe_stress": True,
            "elements": ["Li", "F"],
            "a_bohr": [
                [7.68, 0.22, -0.16],
                [0.18, 7.54, 0.23],
                [-0.20, 0.15, 7.42],
            ],
            "atoms_bohr": [
                ("Li", (0.11, 0.17, 0.14)),
                ("F", (2.86, 1.94, 1.68)),
                ("Li", (4.32, 4.56, 3.38)),
                ("F", (1.74, 5.48, 5.12)),
            ],
        },
    ),
    MoleculeSpec(
        name="s_2_f_3_mefuran_c1",
        tier="small",
        basis="6-31g*",
        atoms="""
O   0.00000    0.00000    0.00000
C   1.34000    0.06000    0.04000
C   1.82000    1.34000   -0.05000
C   0.68000    2.21000    0.08000
C  -0.39000    1.33000    0.02000
F   2.09000   -1.04000    0.19000
C   3.27000    1.72000   -0.18000
H   0.65000    3.28000    0.19000
H  -1.44000    1.54000   -0.05000
H   3.86000    0.91000   -0.61000
H   3.69000    1.94000    0.80000
H   3.41000    2.61000   -0.80000
""",
        tags=frozenset(("c1_asym", "chiral", "closed_shell", "heterocycle", "organic")),
        description="Twisted 12-atom C1 2-fluoro-3-methylfuran heterocycle chromophore for large EOM-CCSD",
    ),
    MoleculeSpec(
        name="s_2_f_butyl_rad_c1",
        tier="small",
        basis="def2-svpd",
        spin=1,
        atoms="""
C   0.00000    0.00000    0.00000
C   1.50000    0.05000    0.04000
C   2.10000    1.43000   -0.22000
C   3.62000    1.46000   -0.14000
F   1.99000   -0.85000   -0.92000
H  -0.54000    0.92000   -0.14000
H  -0.52000   -0.92000    0.19000
H   1.83000   -0.33000    1.01000
H   1.76000    2.14000    0.54000
H   1.72000    1.78000   -1.18000
H   4.03000    2.46000   -0.30000
H   4.04000    0.80000   -0.91000
H   3.99000    1.12000    0.83000
""",
        tags=frozenset(("c1_asym", "chiral", "open_shell", "organic", "radical")),
        description="Chiral 13-atom C1 (S)-2-fluorobut-1-yl doublet radical for large UCCSD",
    ),
    MoleculeSpec(
        name="s_2_f_butanol_c1",
        tier="small",
        basis="dgdzvp2",
        atoms="""
C   0.00000    0.00000    0.00000
C   1.52000    0.04000    0.05000
C   2.12000    1.43000   -0.21000
C   3.64000    1.45000   -0.11000
F   1.99000   -0.86000   -0.91000
O  -0.52000    1.31000    0.18000
H  -0.36000   -0.45000   -0.93000
H  -0.37000   -0.64000    0.80000
H  -1.48000    1.28000    0.12000
H   1.86000   -0.33000    1.02000
H   1.77000    2.14000    0.55000
H   1.75000    1.79000   -1.17000
H   4.05000    2.45000   -0.27000
H   4.07000    0.79000   -0.88000
H   4.01000    1.10000    0.86000
""",
        tags=frozenset(("c1_asym", "chiral", "closed_shell", "organic", "polar")),
        description="Chiral 15-atom C1 (S)-2-fluorobutan-1-ol for large CCSD(T)",
    ),
    MoleculeSpec(
        name="l_ala_val_dipep_c1",
        tier="medium",
        basis="sto-6g",
        atoms=_build_helix_protein("AV", n_water=0, seed=7.0, prepend_ligand=False),
        tags=frozenset(
            ("c1_asym", "chiral", "closed_shell", "organic", "peptide", "polar")
        ),
        description="29-atom C1 capped L-alanyl-L-valine dipeptide for large DLPNO-CCSD(T)",
    ),
    MoleculeSpec(
        name="s_2_f_ethanol_c1",
        tier="small",
        basis="6-31g**",
        atoms="""
C   0.00000    0.00000    0.00000
C   1.51500    0.04000    0.03000
F  -0.49000    1.29000   -0.14000
O   2.03000   -1.24000    0.34000
H  -0.37000   -0.62000   -0.82000
H  -0.41000   -0.41000    0.93000
H   1.87000    0.76000    0.77000
H   1.91000    0.37000   -0.94000
H   2.96000   -1.18000    0.54000
""",
        tags=frozenset(
            ("c1_asym", "chiral", "closed_shell", "organic", "polar", "qmc")
        ),
        description="9-atom C1 gauche-2-fluoroethanol for production-scale AFQMC",
    ),
    MoleculeSpec(
        name="si16_p1_supercell",
        tier="medium",
        basis="sto-3g",
        atoms=_SI16_XYZ,
        tags=frozenset(("c1_asym", "closed_shell", "pbc", "semiconductor", "solid")),
        description="16-atom distorted P1 silicon diamond supercell for periodic pw-pbe stress",
        extra={
            "pbc": True,
            "pw_pbe_stress": True,
            "elements": ["Si"],
            "a_bohr": _SI16_LAT,
            "atoms_bohr": _SI16_ATOMS,
            "mass_amu": _SI16_MASS,
            "pw_ecut": 7.0,
            "pw_nk": (2, 2, 1),
            "pw_nfft": (16, 12, 12),
            "pw_nbands": 36,
            "pw_tol_e": 1.0e-8,
            "pw_tol_rho": 1.0e-6,
        },
    ),
    MoleculeSpec(
        name="lif16_p1_supercell",
        tier="medium",
        basis="sto-3g",
        atoms=_LIF16_XYZ,
        tags=frozenset(
            (
                "c1_asym",
                "closed_shell",
                "multispecies",
                "pbc",
                "polar",
                "semiconductor",
                "solid",
            )
        ),
        description="16-atom distorted P1 lithium fluoride supercell for dense-k pw-pbe stress",
        extra={
            "pbc": True,
            "pw_pbe_stress": True,
            "elements": ["Li", "F"],
            "a_bohr": _LIF16_LAT,
            "atoms_bohr": _LIF16_ATOMS,
            "mass_amu": _LIF16_MASS,
            "pw_ecut": 8.0,
            "pw_nk": (2, 2, 2),
            "pw_nfft": (16, 12, 12),
            "pw_nbands": 36,
            "pw_tol_e": 1.0e-8,
            "pw_tol_rho": 1.0e-6,
        },
    ),
    MoleculeSpec(
        name="alp16_p1_supercell",
        tier="medium",
        basis="sto-3g",
        atoms=_ALP16_XYZ,
        tags=frozenset(
            (
                "c1_asym",
                "closed_shell",
                "multispecies",
                "pbc",
                "polar",
                "semiconductor",
                "solid",
            )
        ),
        description="16-atom distorted P1 aluminum phosphide supercell for periodic gw-bse",
        extra={
            "pbc": True,
            "elements": ["Al", "P"],
            "a_bohr": _ALP16_LAT,
            "atoms_bohr": _ALP16_ATOMS,
            "mass_amu": _ALP16_MASS,
        },
    ),
    MoleculeSpec(
        name="si32_p1_supercell",
        tier="medium",
        basis="sto-3g",
        atoms=_SI32_XYZ,
        tags=frozenset(("c1_asym", "closed_shell", "pbc", "semiconductor", "solid")),
        description="32-atom distorted P1 silicon supercell for large periodic pw-pbe stress",
        extra={
            "pbc": True,
            "pw_pbe_stress": True,
            "elements": ["Si"],
            "a_bohr": _SI32_LAT,
            "atoms_bohr": _SI32_ATOMS,
            "mass_amu": _SI32_MASS,
            "pw_ecut": 4.5,
            "pw_nk": (1, 1, 1),
            "pw_nfft": (12, 12, 12),
            "pw_nbands": 66,
            "pw_tol_e": 1.0e-7,
            "pw_tol_rho": 1.0e-5,
        },
    ),
    MoleculeSpec(
        name="mg_kinase_solv_c1",
        tier="large",
        basis="6-31g",
        atoms=_build_mg_kinase_solv(),
        tags=frozenset(
            (
                "c1_asym",
                "chiral",
                "closed_shell",
                "intermediate_scale",
                "organic",
                "peptide",
                "polar",
                "protein",
                "qmmm",
                "solvation",
                "tm",
            )
        ),
        description="292-atom C1 solvated Mg(II) kinase active-site metalloprotein for def2-tzvp qmmm and gfn2-xtb",
        extra={"qm_natm": 16},
    ),
    MoleculeSpec(
        name="helix_bundle_310_c1",
        tier="large",
        basis="6-31g*",
        atoms=_build_helix_protein(
            "AVLGSDFAVGSLADFVGSAVLG", n_water=15, seed=19.0, prepend_ligand=True
        ),
        tags=frozenset(
            (
                "c1_asym",
                "chiral",
                "closed_shell",
                "intermediate_scale",
                "organic",
                "peptide",
                "polar",
                "protein",
                "qmmm",
                "solvation",
            )
        ),
        description="348-atom C1 solvated 22-residue helical bundle with active site for def2-tzvp qmmm and gfn2-xtb",
        extra={"qm_natm": 12},
    ),
    MoleculeSpec(
        name="prot_ligand_460_c1",
        tier="huge",
        basis="6-31g**",
        atoms=_build_helix_protein(
            "AVLGSDFAVGSLADFVGSAVLGSD", n_water=72, seed=23.0, prepend_ligand=True
        ),
        tags=frozenset(
            (
                "c1_asym",
                "chiral",
                "closed_shell",
                "organic",
                "peptide",
                "polar",
                "protein",
                "qmmm",
                "solvation",
            )
        ),
        description="543-atom C1 solvated protein-ligand binding complex for def2-tzvp qmmm, pm7, and gfn2-xtb",
        extra={"qm_natm": 12},
    ),
    MoleculeSpec(
        name="solv_crambin_c1",
        tier="huge",
        basis="cc-pvdz",
        atoms=_build_helix_protein(
            "AVLGSDFAVGSLADFVGSAVLGSDFAVG", n_water=212, seed=29.0, prepend_ligand=True
        ),
        tags=frozenset(
            (
                "c1_asym",
                "chiral",
                "closed_shell",
                "frontier_scale",
                "organic",
                "peptide",
                "polar",
                "protein",
                "qmmm",
                "solvation",
            )
        ),
        description="1016-atom C1 crambin-scale solvated protein-water box for gfn2-xtb and qmmm",
        extra={"qm_natm": 12},
    ),
    MoleculeSpec(
        name="solv_ubiquitin_c1",
        tier="huge",
        basis="dgdzvp",
        atoms=_build_helix_protein(
            "AVLGSDFAVGSLADFVGSAVLGSDFAVGSLADFVGSAV",
            n_water=316,
            seed=31.0,
            prepend_ligand=True,
        ),
        tags=frozenset(
            (
                "c1_asym",
                "chiral",
                "closed_shell",
                "frontier_scale",
                "organic",
                "peptide",
                "polar",
                "protein",
                "qmmm",
                "solvation",
            )
        ),
        description="1461-atom C1 ubiquitin-scale solvated protein-water box for gfn2-xtb and qmmm",
        extra={"qm_natm": 12},
    ),
    MoleculeSpec(
        name="solv_bpti_2k_c1",
        tier="huge",
        basis="svp",
        atoms=_build_helix_protein(
            "AVLGSDFAVGSLADFVGSAVLGSDFAVGSLADFVGSAVLGSDFAVGSLADFVGS",
            n_water=480,
            seed=17.0,
            prepend_ligand=True,
        ),
        tags=frozenset(
            (
                "c1_asym",
                "chiral",
                "closed_shell",
                "frontier_scale",
                "organic",
                "peptide",
                "polar",
                "protein",
                "qmmm",
                "solvation",
            )
        ),
        description="2163-atom C1 BPTI-scale solvated protein-water box for linear-scaling gfn2-xtb and qmmm",
        extra={"qm_natm": 12},
    ),
    MoleculeSpec(
        name="s_2_ph_propanoic_c1",
        tier="medium",
        basis="sto-6g",
        atoms="""
C     0.14491   -0.02083   -0.05504
C     1.29143    0.16182    0.73887
C     1.89130    1.43941    0.83754
C     1.35157    2.53142    0.10798
C     0.21021    2.33410   -0.68853
C    -0.39176    1.07403   -0.78488
H     1.70961   -0.67174    1.30965
H     2.78851    1.56999    1.45472
H     1.83431    3.51284    0.18560
H    -0.20141    3.19192   -1.26528
H    -1.27401    0.90589   -1.41968
C    -0.55535   -1.41634   -0.12453
H     0.16498   -2.17706    0.22470
C    -1.81675   -1.45258    0.79146
H    -2.26805   -2.46151    0.78496
H    -1.55511   -1.18699    1.82849
H    -2.58014   -0.72689    0.43237
C    -0.96236   -1.77789   -1.59825
O    -1.73034   -1.13622   -2.35950
O    -0.29871   -2.97089   -1.99932
H    -0.64513   -3.09776   -2.97064
""",
        tags=frozenset(
            ("aromatic", "c1_asym", "chiral", "closed_shell", "organic", "polar")
        ),
        description="Chiral 21-atom C1 (S)-2-phenylpropanoic acid for full opt_freq_b3lyp and opt_freq_pcm_b3lyp workflows",
    ),
    MoleculeSpec(
        name="gcn_ptcl_2l_c1",
        tier="large",
        basis="def2-svp",
        charge=0,
        spin=1,
        atoms=_fmt_gcn(_GCN_PTCL_2L_RAW),
        tags=frozenset(
            (
                "sac",
                "gcn",
                "genecp",
                "ecp",
                "tm",
                "heavy",
                "open_shell",
                "fermi",
            )
        ),
        description="66-atom bilayer g-C3N4 + PtCl doublet single-atom catalyst with 58 frozen support atoms and 8 active N6+PtCl atoms",
        extra={
            "basis_map": {
                "C": "6-31g*",
                "N": "6-31g*",
                "H": "6-31g*",
                "Cl": "6-31g*",
                "Pt": "lanl2dz",
            },
            "ecp": {"Pt": "lanl2dz"},
            "frozen_atoms": _GCN_2L_FROZEN,
        },
    ),
    MoleculeSpec(
        name="gcn_pt_2l_c1",
        tier="large",
        basis="def2-svp",
        charge=0,
        spin=0,
        atoms=_fmt_gcn(tuple(row for row in _GCN_PTCL_2L_RAW if row[0] != "Cl")),
        tags=frozenset(
            (
                "sac",
                "gcn",
                "genecp",
                "ecp",
                "tm",
                "heavy",
                "closed_shell",
                "fermi",
            )
        ),
        description="65-atom bilayer g-C3N4 + bare Pt open-shell singlet single-atom catalyst for UB3LYP-D3 Fermi and nstates=30 TDA-ris",
        extra={
            "basis_map": {
                "C": "6-31g*",
                "N": "6-31g*",
                "H": "6-31g*",
                "Pt": "lanl2dz",
            },
            "ecp": {"Pt": "lanl2dz"},
            "frozen_atoms": _GCN_2L_FROZEN,
        },
    ),
    MoleculeSpec(
        name="gcn_ptcl_2l_cat_c1",
        tier="large",
        basis="def2-svp",
        charge=1,
        spin=0,
        atoms=_fmt_gcn(_GCN_PTCL_2L_RAW),
        tags=frozenset(
            (
                "sac",
                "gcn",
                "genecp",
                "ecp",
                "tm",
                "heavy",
                "closed_shell",
                "cation",
            )
        ),
        description="66-atom oxidized closed-shell cationic bilayer g-C3N4 + PtCl+ single-atom catalyst",
        extra={
            "basis_map": {
                "C": "6-31g*",
                "N": "6-31g*",
                "H": "6-31g*",
                "Cl": "6-31g*",
                "Pt": "lanl2dz",
            },
            "ecp": {"Pt": "lanl2dz"},
            "frozen_atoms": _GCN_2L_FROZEN,
        },
    ),
    MoleculeSpec(
        name="gcn_ptcl_1l_c1",
        tier="large",
        basis="def2-svp",
        charge=0,
        spin=1,
        atoms=_fmt_gcn(_GCN_1L_RAW),
        tags=frozenset(
            (
                "sac",
                "gcn",
                "genecp",
                "ecp",
                "tm",
                "heavy",
                "open_shell",
                "fermi",
            )
        ),
        description="50-atom monolayer g-C3N4 + PtCl doublet single-atom catalyst for frozen-support optimization and aqueous CPCM",
        extra={
            "basis_map": {
                "C": "6-31g*",
                "N": "6-31g*",
                "H": "6-31g*",
                "Cl": "6-31g*",
                "Pt": "lanl2dz",
            },
            "ecp": {"Pt": "lanl2dz"},
            "frozen_atoms": _GCN_1L_FROZEN,
        },
    ),
    MoleculeSpec(
        name="gcn_pt_1l_c1",
        tier="large",
        basis="def2-svp",
        charge=0,
        spin=0,
        atoms=_fmt_gcn(tuple(row for row in _GCN_1L_RAW if row[0] != "Cl")),
        tags=frozenset(
            (
                "sac",
                "gcn",
                "genecp",
                "ecp",
                "tm",
                "heavy",
                "closed_shell",
            )
        ),
        description="49-atom monolayer g-C3N4 + bare Pt singlet single-atom catalyst for TDDFT-ris nstates=30 and Root=1 TD gradient",
        extra={
            "basis_map": {
                "C": "6-31g*",
                "N": "6-31g*",
                "H": "6-31g*",
                "Pt": "lanl2dz",
            },
            "ecp": {"Pt": "lanl2dz"},
            "frozen_atoms": _GCN_1L_FROZEN,
        },
    ),
    MoleculeSpec(
        name="gcn_pdcl_1l_c1",
        tier="large",
        basis="def2-svp",
        charge=0,
        spin=1,
        atoms=_build_gcn_hep_site("Pd", (("Cl", -0.455948, 6.022209, -0.350000),)),
        tags=frozenset(
            (
                "sac",
                "gcn",
                "genecp",
                "ecp",
                "tm",
                "open_shell",
            )
        ),
        description="50-atom monolayer g-C3N4 + PdCl doublet single-atom catalyst with def2-svp ECP",
        extra={"ecp": {"Pd": "def2-svp"}},
    ),
    MoleculeSpec(
        name="gcn_rucl_1l_c1",
        tier="large",
        basis="def2-svp",
        charge=0,
        spin=1,
        atoms=_build_gcn_hep_site("Ru", (("Cl", -0.455948, 6.022209, -0.350000),)),
        tags=frozenset(
            (
                "sac",
                "gcn",
                "genecp",
                "ecp",
                "tm",
                "open_shell",
                "fermi",
            )
        ),
        description="50-atom monolayer g-C3N4 + RuCl doublet single-atom catalyst with def2-svp ECP for UTPSSh-D3BJ Fermi",
        extra={"ecp": {"Ru": "def2-svp"}},
    ),
    MoleculeSpec(
        name="gcn_aucl_1l_c1",
        tier="large",
        basis="def2-svp",
        charge=0,
        spin=0,
        atoms=_build_gcn_hep_site("Au", (("Cl", -0.455948, 6.022209, -0.350000),)),
        tags=frozenset(
            (
                "sac",
                "gcn",
                "genecp",
                "ecp",
                "tm",
                "heavy",
                "closed_shell",
            )
        ),
        description="50-atom monolayer g-C3N4 + AuCl closed-shell singlet single-atom catalyst with lanl2dz ECP",
        extra={
            "basis_map": {
                "C": "6-31g*",
                "N": "6-31g*",
                "H": "6-31g*",
                "Cl": "6-31g*",
                "Au": "lanl2dz",
            },
            "ecp": {"Au": "lanl2dz"},
        },
    ),
    MoleculeSpec(
        name="gcn_fecl_1l_c1",
        tier="large",
        basis="def2-svp",
        charge=0,
        spin=5,
        atoms=_build_gcn_hep_site("Fe", (("Cl", -0.455948, 6.022209, -0.350000),)),
        tags=frozenset(
            (
                "sac",
                "gcn",
                "tm",
                "open_shell",
                "fermi",
            )
        ),
        description="50-atom monolayer g-C3N4 + FeCl high-spin sextet all-electron def2-svp single-atom catalyst",
    ),
    MoleculeSpec(
        name="gcn_pt_co_1l_c1",
        tier="large",
        basis="def2-svp",
        charge=0,
        spin=0,
        atoms=_build_gcn_hep_site(
            "Pt",
            (
                ("C", -0.441604, 5.642480, -0.150000),
                ("O", -0.485014, 6.791660, -0.250000),
            ),
        ),
        tags=frozenset(
            (
                "sac",
                "gcn",
                "genecp",
                "ecp",
                "tm",
                "heavy",
                "closed_shell",
            )
        ),
        description="51-atom monolayer g-C3N4 + Pt-CO adsorbed intermediate for closed-shell B3LYP-D3 genECP gradient",
        extra={
            "basis_map": {
                "C": "6-31g*",
                "N": "6-31g*",
                "H": "6-31g*",
                "O": "6-31g*",
                "Pt": "lanl2dz",
            },
            "ecp": {"Pt": "lanl2dz"},
        },
    ),
    MoleculeSpec(
        name="gcn_pt_h2_1l_c1",
        tier="large",
        basis="def2-svp",
        charge=0,
        spin=0,
        atoms=_build_gcn_hep_site(
            "Pt",
            (
                ("H", -1.207836, 5.263286, -0.150000),
                ("H", 0.351051, 5.322173, -0.150000),
            ),
        ),
        tags=frozenset(
            (
                "sac",
                "gcn",
                "genecp",
                "ecp",
                "tm",
                "heavy",
                "closed_shell",
            )
        ),
        description="51-atom monolayer g-C3N4 + Pt-H2 oxidative-addition intermediate for wB97X-D genECP",
        extra={
            "basis_map": {
                "C": "6-31g*",
                "N": "6-31g*",
                "H": "6-31g*",
                "Pt": "lanl2dz",
            },
            "ecp": {"Pt": "lanl2dz"},
        },
    ),
    MoleculeSpec(
        name="gcn_pt_oh_1l_c1",
        tier="large",
        basis="def2-svp",
        charge=0,
        spin=1,
        atoms=_build_gcn_hep_site(
            "Pt",
            (
                ("O", -0.445379, 5.742409, -0.200000),
                ("H", 0.440768, 6.126133, -0.250000),
            ),
        ),
        tags=frozenset(
            (
                "sac",
                "gcn",
                "genecp",
                "ecp",
                "tm",
                "heavy",
                "open_shell",
                "fermi",
            )
        ),
        description="51-atom monolayer g-C3N4 + Pt-OH doublet intermediate for aqueous CPCM UB3LYP-D3 Fermi genECP",
        extra={
            "basis_map": {
                "C": "6-31g*",
                "N": "6-31g*",
                "H": "6-31g*",
                "O": "6-31g*",
                "Pt": "lanl2dz",
            },
            "ecp": {"Pt": "lanl2dz"},
        },
    ),
    MoleculeSpec(
        name="gcn_rhcl_1l_c1",
        tier="large",
        basis="def2-svp",
        charge=0,
        spin=2,
        atoms=_build_gcn_hep_site("Rh", (("Cl", -0.455948, 6.022209, -0.350000),)),
        tags=frozenset(
            (
                "sac",
                "gcn",
                "genecp",
                "ecp",
                "tm",
                "open_shell",
                "fermi",
            )
        ),
        description="50-atom monolayer g-C3N4 + RhCl triplet single-atom catalyst with lanl2dz ECP for UM06-D3 Fermi",
        extra={
            "basis_map": {
                "C": "6-31g*",
                "N": "6-31g*",
                "H": "6-31g*",
                "Cl": "6-31g*",
                "Rh": "lanl2dz",
            },
            "ecp": {"Rh": "lanl2dz"},
        },
    ),
    MoleculeSpec(
        name="gcn_ni_n4_c1",
        tier="large",
        basis="def2-svp",
        charge=0,
        spin=0,
        atoms=_build_ni_n4_porphine(),
        tags=frozenset(
            (
                "sac",
                "gcn",
                "genecp",
                "tm",
                "closed_shell",
            )
        ),
        description="37-atom Ni-N4 porphyrinoid single-atom catalyst with mixed def2-tzvp (Ni) and 6-31g* (C/N/H) basis",
        extra={
            "basis_map": {
                "Ni": "def2-tzvp",
                "C": "6-31g*",
                "N": "6-31g*",
                "H": "6-31g*",
            },
        },
    ),
    MoleculeSpec(
        name="cr_co5_c1",
        tier="small",
        basis="def2-svp",
        atoms="""
Cr  0.0000  0.0000  0.0000
C   0.0420  0.0680  1.8750
O   0.0890  0.1410  3.0280
C   1.9050 -0.0550 -0.1420
O   3.0580 -0.1120 -0.2650
C  -1.8820  0.1180 -0.0950
O  -3.0340  0.2210 -0.1840
C   0.0740  1.9120 -0.1180
O   0.1550  3.0650 -0.2320
C  -0.1120 -1.8940 -0.1760
O  -0.2140 -3.0460 -0.3150
""",
        tags=frozenset(("gen_stress", "tm", "organometallic", "closed_shell")),
        description="C1-distorted square-pyramidal Cr(CO)5 near-degenerate 3d carbonyl",
    ),
    MoleculeSpec(
        name="fe_h2o5_oh_hs_c1",
        tier="medium",
        charge=2,
        spin=5,
        basis="def2-svp",
        atoms="""
Fe  0.0000  0.0000  0.0000
O   0.0450  0.0320  1.8250
H   0.5120  0.7280  2.2950
O   0.0680 -0.0940 -2.0850
H   0.8120 -0.5850 -2.4680
H  -0.6680 -0.3420 -2.6620
O   2.0650  0.0720 -0.0480
H   2.5920  0.7680  0.3750
H   2.6150 -0.7150 -0.1850
O  -2.0820 -0.0850  0.0620
H  -2.6450  0.4820  0.6080
H  -2.5580 -0.8850 -0.2050
O   0.0920  2.0950 -0.0750
H   0.7850  2.5820 -0.5480
H  -0.6950  2.6350  0.0680
O  -0.0880 -2.0780  0.0950
H  -0.8450 -2.5480  0.4850
H   0.6420 -2.6520 -0.1650
""",
        tags=frozenset(("gen_stress", "tm", "coordination", "cation", "open_shell")),
        description="High-spin sextet C1 [Fe(III)(H2O)5(OH)]2+ aquo-hydroxo complex",
    ),
    MoleculeSpec(
        name="fe_cn5_nh3_ls_c1",
        tier="medium",
        charge=-2,
        spin=1,
        basis="def2-svp",
        atoms="""
Fe  0.0000  0.0000  0.0000
N   0.0580  0.0420  2.0250
H   0.7950  0.5820  2.4750
H  -0.8120  0.4580  2.3650
H   0.1450 -0.8950  2.4120
C  -0.0450 -0.0720 -1.9150
N  -0.0920 -0.1480 -3.0880
C   1.9450  0.0650 -0.0520
N   3.1180  0.1320 -0.1050
C  -1.9320 -0.0880  0.0480
N  -3.1050 -0.1650  0.0950
C   0.0820  1.9520 -0.0380
N   0.1680  3.1240 -0.0820
C  -0.0680 -1.9420  0.0650
N  -0.1420 -3.1150  0.1280
""",
        tags=frozenset(("gen_stress", "tm", "coordination", "anion", "open_shell")),
        description="Low-spin doublet C1 [Fe(III)(CN)5(NH3)]2- cyano-ammine complex",
    ),
    MoleculeSpec(
        name="cu_h2o4_2p_c1",
        tier="small",
        charge=2,
        spin=1,
        basis="def2-svp",
        atoms="""
Cu  0.0000  0.0000  0.0000
O   1.9650  0.0820  0.1450
H   2.5120  0.7950  0.5120
H   2.5380 -0.6820 -0.0480
O  -1.9820 -0.1150 -0.1280
H  -2.5580  0.5280 -0.5850
H  -2.5150 -0.8620  0.1850
O   0.0950  1.9950 -0.1650
H   0.8120  2.5480 -0.5120
H  -0.6680  2.5650  0.0480
O  -0.1120 -1.9750  0.1850
H  -0.8650 -2.4950  0.5620
H   0.6180 -2.5820 -0.0680
""",
        tags=frozenset(("gen_stress", "tm", "coordination", "cation", "open_shell")),
        description="Jahn-Teller C1 doublet [Cu(II)(H2O)4]2+ tetraaquo complex",
    ),
    MoleculeSpec(
        name="ir_co3_cl_ecp_c1",
        tier="small",
        basis="def2-svp",
        extra={"ecp": {"Ir": "def2-svp"}},
        atoms="""
Ir  0.0000  0.0000  0.0000
Cl  0.1450  0.1820  2.3450
C  -0.0950 -0.1180 -1.8950
O  -0.1850 -0.2280 -3.0420
C   1.9250 -0.0720  0.1150
O   3.0720 -0.1450  0.2280
C  -1.9150  0.1350 -0.0880
O  -3.0620  0.2580 -0.1950
""",
        tags=frozenset(
            ("gen_stress", "tm", "ecp", "heavy", "organometallic", "closed_shell")
        ),
        description="C1-distorted 5d Ir(CO)3Cl heavy-atom ECP complex",
    ),
    MoleculeSpec(
        name="os_co4_h2_ecp_c1",
        tier="small",
        basis="def2-svp",
        extra={"ecp": {"Os": "def2-svp"}},
        atoms="""
Os  0.0000  0.0000  0.0000
H   0.1250  1.2450  1.0850
H  -0.0950 -1.1950  1.1650
C   1.9450  0.0680 -0.0550
O   3.0950  0.1420 -0.1280
C  -1.9380 -0.0950  0.0480
O  -3.0880 -0.1820  0.1120
C   0.0780  1.4250 -1.3650
O   0.1650  2.2850 -2.1450
C  -0.0850 -1.3950 -1.3950
O  -0.1750 -2.2480 -2.1850
""",
        tags=frozenset(
            ("gen_stress", "tm", "ecp", "heavy", "organometallic", "closed_shell")
        ),
        description="C1-distorted 5d cis-Os(CO)4H2 heavy-atom ECP dihydride",
    ),
    MoleculeSpec(
        name="c2h3f_twisted_c1",
        tier="tiny",
        basis="def2-svp",
        atoms="""
C  -0.7150  0.0000  0.0000
C   0.7150  0.0420  0.0380
F  -1.3850  1.1580  0.1250
H  -1.2650 -0.9280 -0.1450
H   1.2850  0.1850  0.9620
H   1.2450 -0.1250 -0.9050
""",
        tags=frozenset(
            ("gen_stress", "biradicaloid", "multireference", "closed_shell")
        ),
        description="Twisted C1 fluoroethylene small-gap biradicaloid",
    ),
    MoleculeSpec(
        name="p_xylylene_f_c1",
        tier="medium",
        basis="def2-svp",
        atoms="""
C  -1.4150  0.0120  0.0450
C  -0.6820  1.2380  0.0950
C   0.6780  1.2250  0.0250
C   1.4250 -0.0080 -0.0550
C   0.6850 -1.2350 -0.0850
C  -0.6750 -1.2280 -0.0150
C  -2.7950  0.0450  0.1650
C   2.8050 -0.0320 -0.1450
F  -1.3650  2.3950  0.2450
H   1.2150  2.1680  0.0650
H   1.2250 -2.1750 -0.1650
H  -1.2150 -2.1650 -0.0450
H  -3.3680  0.9520  0.3450
H  -3.3450 -0.8850  0.1250
H   3.3750  0.8850 -0.2850
H   3.3580 -0.9580 -0.0950
""",
        tags=frozenset(
            ("gen_stress", "biradicaloid", "multireference", "closed_shell")
        ),
        description="C1-puckered fluorinated para-quinodimethane biradicaloid",
    ),
    MoleculeSpec(
        name="n2h2_stretched_c1",
        tier="tiny",
        basis="def2-svp",
        atoms="""
N  -1.0250  0.0000  0.0000
N   1.0250  0.0350  0.0280
H  -1.3850  0.9450  0.1850
H   1.3650  0.8250 -0.5250
""",
        tags=frozenset(("gen_stress", "biradicaloid", "static_corr", "closed_shell")),
        description="C1-twisted stretched cis-diazene static-correlation stress",
    ),
    MoleculeSpec(
        name="acetate_an_c1",
        tier="tiny",
        charge=-1,
        basis="aug-cc-pvdz",
        atoms="""
C  -0.1850  0.0250  0.0150
O  -0.7850  1.1250  0.0650
O  -0.7150 -1.1150 -0.0450
C   1.3450  0.0150  0.0120
H   1.7250  0.9850  0.3450
H   1.7550 -0.7650  0.6580
H   1.7150 -0.1950 -0.9950
""",
        tags=frozenset(("gen_stress", "diffuse", "anion", "solvation", "closed_shell")),
        description="C1 acetate anion diffuse aug-cc-pvdz near-linear-dependency stress",
    ),
    MoleculeSpec(
        name="alanine_zwit_c1",
        tier="small",
        basis="def2-svpd",
        atoms="""
N  -1.2450  0.6850  0.1850
H  -1.8950  0.1250  0.7450
H  -1.6950  0.8850 -0.7150
H  -0.9850  1.5650  0.6450
C  -0.0250 -0.0950 -0.0850
H  -0.2850 -1.0450 -0.5550
C   0.6250 -0.3850  1.2650
H   1.5450 -0.9550  1.1250
H   0.8650  0.5450  1.7850
H  -0.0550 -0.9650  1.8950
C   0.9450  0.6850 -0.9850
O   1.9850  0.1250 -1.3950
O   0.5850  1.8650 -1.2450
""",
        tags=frozenset(
            ("gen_stress", "diffuse", "zwitterion", "solvation", "closed_shell")
        ),
        description="Chiral C1 L-alanine zwitterion diffuse def2-svpd stress",
    ),
    MoleculeSpec(
        name="formate_h2o_an_c1",
        tier="tiny",
        charge=-1,
        basis="6-311++g**",
        atoms="""
C  -1.3250  0.0450  0.0250
H  -2.4250  0.1150  0.0850
O  -0.7650  1.1650  0.0950
O  -0.7950 -1.0950 -0.1150
O   1.8450 -0.1250  0.0850
H   0.9250 -0.5250 -0.0450
H   1.6850  0.8250  0.1650
""",
        tags=frozenset(("gen_stress", "diffuse", "anion", "solvation", "closed_shell")),
        description="C1 microsolvated formate anion diffuse 6-311++g** stress",
    ),
    MoleculeSpec(
        name="bf2_diket_nh2_no2_0_c1",
        tier="large",
        basis="6-31g*",
        atoms="""
C    0.0000   0.0000   0.0250
H    0.0120  -1.0850   0.0750
C   -1.2250   0.6850  -0.0200
C    1.2300   0.6800   0.0150
O   -1.2550   1.9850  -0.0650
O    1.2600   1.9800   0.0450
B    0.0050   2.7550   0.1400
F    0.0450   3.6250   1.2050
F   -0.0350   3.5550  -0.9450
C   -2.6950   0.6850  -0.0200
C   -3.3925   1.8901   0.0643
C   -4.7875   1.8901   0.0643
C   -5.4850   0.6850  -0.0200
C   -4.7875  -0.5201  -0.1043
C   -3.3925  -0.5201  -0.1043
H   -2.8525   2.8264   0.1498
H   -5.3275   2.8292   0.1099
H   -5.3275  -1.4592  -0.1499
H   -2.8525  -1.4564  -0.1898
N   -6.8650   0.6815   0.0299
H   -7.4050   1.4793   0.3764
H   -7.4050  -0.1525   0.2021
C    2.7000   0.6800   0.0150
C    3.3975   1.8815   0.1413
C    4.7925   1.8815   0.1413
C    5.4900   0.6800   0.0150
C    4.7925  -0.5215  -0.1113
C    3.3975  -0.5215  -0.1113
H    2.8575   2.8142   0.2594
H    5.3325   2.8184   0.2196
H    5.3325  -1.4584  -0.1896
H    2.8575  -1.4542  -0.2294
N    6.9600   0.6758   0.0548
O    7.5700   1.7394   0.2671
O    7.5700  -0.3857  -0.1775
""",
        tags=frozenset(("gen_stress", "chromophore", "excited", "closed_shell")),
        description="Near-planar C1 NH2/NO2 push-pull BF2-diketonate chromophore (theta~0 deg)",
    ),
    MoleculeSpec(
        name="bf2_diket_ome_cn_45_c1",
        tier="large",
        basis="def2-svp",
        atoms="""
C    0.0000   0.0000   0.0250
H    0.0120  -1.0850   0.0750
C   -1.2250   0.6850  -0.0200
C    1.2300   0.6800   0.0150
O   -1.2550   1.9850  -0.0650
O    1.2600   1.9800   0.0450
B    0.0050   2.7550   0.1400
F    0.0450   3.6250   1.2050
F   -0.0350   3.5550  -0.9450
C   -2.6950   0.6850  -0.0200
C   -3.3925   1.5392   0.8342
C   -4.7875   1.5392   0.8342
C   -5.4850   0.6850  -0.0200
C   -4.7875  -0.1692  -0.8742
C   -3.3925  -0.1692  -0.8742
H   -2.8525   2.1898   1.5131
H   -5.3275   2.2181   1.4848
H   -5.3275  -0.8481  -1.5248
H   -2.8525  -0.8198  -1.5531
O   -6.8450   0.6567   0.0083
C   -7.5650   1.4770   0.9417
H   -8.6250   1.2507   0.8992
H   -7.2350   1.3143   1.9670
H   -7.4050   2.5235   0.7154
C    2.7000   0.6800   0.0150
C    3.3975   1.8617   0.2662
C    4.7925   1.8617   0.2662
C    5.4900   0.6800   0.0150
C    4.7925  -0.5017  -0.2362
C    3.3975  -0.5017  -0.2362
H    2.8575   2.7770   0.4812
H    5.3325   2.7853   0.4420
H    5.3325  -1.4253  -0.4120
H    2.8575  -1.4170  -0.4512
C    6.9300   0.6758   0.0346
N    8.0900   0.6696   0.0639
""",
        tags=frozenset(("gen_stress", "chromophore", "excited", "closed_shell")),
        description="Twisted C1 OMe/CN push-pull BF2-diketonate chromophore (theta=45 deg)",
    ),
    MoleculeSpec(
        name="bf2_diket_h_no2_90_c1",
        tier="large",
        basis="6-31+g*",
        atoms="""
C    0.0000   0.0000   0.0250
H    0.0120  -1.0850   0.0750
C   -1.2250   0.6850  -0.0200
C    1.2300   0.6800   0.0150
O   -1.2550   1.9850  -0.0650
O    1.2600   1.9800   0.0450
B    0.0050   2.7550   0.1400
F    0.0450   3.6250   1.2050
F   -0.0350   3.5550  -0.9450
C   -2.6950   0.6850  -0.0200
C   -3.3925   1.8813   0.1481
C   -4.7875   1.8813   0.1481
C   -5.4850   0.6850  -0.0200
C   -4.7875  -0.5113  -0.1881
C   -3.3925  -0.5113  -0.1881
H   -2.8525   2.8094   0.2988
H   -5.3275   2.8149   0.2591
H   -5.3275  -1.4449  -0.2991
H   -2.8525  -1.4394  -0.3388
H   -6.5750   0.6808   0.0097
C    2.7000   0.6800   0.0150
C    3.3975   0.7222   1.2223
C    4.7925   0.7222   1.2223
C    5.4900   0.6800   0.0150
C    4.7925   0.6378  -1.1923
C    3.3975   0.6378  -1.1923
H    2.8575   0.7350   2.1625
H    5.3325   0.7750   2.1611
H    5.3325   0.5850  -2.1311
H    2.8575   0.6250  -2.1325
N    6.9600   0.6400   0.0164
O    7.5700   0.5778   1.0992
O    7.5700   0.7223  -1.0671
""",
        tags=frozenset(("gen_stress", "chromophore", "excited", "closed_shell")),
        description="Orthogonal C1 H/NO2 push-pull BF2-diketonate chromophore (theta~90 deg)",
    ),
    MoleculeSpec(
        name="bf2_diket_nh2_cn_45_c1",
        tier="large",
        basis="cc-pvdz",
        atoms="""
C    0.0000   0.0000   0.0250
H    0.0120  -1.0850   0.0750
C   -1.2250   0.6850  -0.0200
C    1.2300   0.6800   0.0150
O   -1.2550   1.9850  -0.0650
O    1.2600   1.9800   0.0450
B    0.0050   2.7550   0.1400
F    0.0450   3.6250   1.2050
F   -0.0350   3.5550  -0.9450
C   -2.6950   0.6850  -0.0200
C   -3.3925   1.5392   0.8342
C   -4.7875   1.5392   0.8342
C   -5.4850   0.6850  -0.0200
C   -4.7875  -0.1692  -0.8742
C   -3.3925  -0.1692  -0.8742
H   -2.8525   2.1898   1.5131
H   -5.3275   2.2181   1.4848
H   -5.3275  -0.8481  -1.5248
H   -2.8525  -0.8198  -1.5531
N   -6.8650   0.6496   0.0154
H   -7.4050   1.0244   0.8002
H   -7.4050  -0.0928  -0.4018
C    2.7000   0.6800   0.0150
C    3.3975   1.8697   0.2248
C    4.7925   1.8697   0.2248
C    5.4900   0.6800   0.0150
C    4.7925  -0.5097  -0.1948
C    3.3975  -0.5097  -0.1948
H    2.8575   2.7920   0.4077
H    5.3325   2.7989   0.3683
H    5.3325  -1.4389  -0.3383
H    2.8575  -1.4320  -0.3777
C    6.9300   0.6765   0.0347
N    8.0900   0.6713   0.0642
""",
        tags=frozenset(("gen_stress", "chromophore", "excited", "closed_shell")),
        description="Twisted C1 NH2/CN push-pull BF2-diketonate chromophore (theta=45 deg)",
    ),
    MoleculeSpec(
        name="bf2_diket_ome_h_90_c1",
        tier="large",
        basis="def2-tzvp",
        atoms="""
C    0.0000   0.0000   0.0250
H    0.0120  -1.0850   0.0750
C   -1.2250   0.6850  -0.0200
C    1.2300   0.6800   0.0150
O   -1.2550   1.9850  -0.0650
O    1.2600   1.9800   0.0450
B    0.0050   2.7550   0.1400
F    0.0450   3.6250   1.2050
F   -0.0350   3.5550  -0.9450
C   -2.6950   0.6850  -0.0200
C   -3.3925   0.7482   1.1864
C   -4.7875   0.7482   1.1864
C   -5.4850   0.6850  -0.0200
C   -4.7875   0.6218  -1.2264
C   -3.3925   0.6218  -1.2264
H   -2.8525   0.7774   2.1262
H   -5.3275   0.8174   2.1241
H   -5.3275   0.5526  -2.1641
H   -2.8525   0.5926  -2.1662
O   -6.8450   0.6451  -0.0179
C   -7.5650   0.6301   1.2246
H   -8.6250   0.4903   1.0416
H   -7.2350  -0.1769   1.8777
H   -7.4050   1.5592   1.7567
C    2.7000   0.6800   0.0150
C    3.3975   1.8791   0.1622
C    4.7925   1.8791   0.1622
C    5.4900   0.6800   0.0150
C    4.7925  -0.5191  -0.1322
C    3.3975  -0.5191  -0.1322
H    2.8575   2.8096   0.2966
H    5.3325   2.8145   0.2569
H    5.3325  -1.4545  -0.2269
H    2.8575  -1.4496  -0.2666
H    6.5800   0.6763   0.0448
""",
        tags=frozenset(("gen_stress", "chromophore", "excited", "closed_shell")),
        description="Orthogonal C1 OMe/H push-pull BF2-diketonate chromophore (theta~90 deg)",
    ),
    MoleculeSpec(
        name="bf2_chelate_no2_0",
        tier="large",
        basis="6-31g*",
        atoms="""
C    2.550968   1.300835   0.338480
C    2.481424  -0.043096  -0.073346
C    1.197495  -0.776370  -0.112014
C   -0.047835  -0.156498  -0.047525
O    7.218951   1.358211  -0.340574
N    6.211173   1.981752   0.001636
O    6.224018   3.160573   0.365084
C    4.919564   1.279422  -0.025102
C    4.884955  -0.054140  -0.434509
C    3.659979  -0.712200  -0.453075
C   -1.209018  -0.941988   0.017194
O   -1.129517  -2.242640  -0.067657
B    0.125802  -2.957818  -0.435880
F    0.247003  -4.083844   0.362890
F    0.071433  -3.291595  -1.788711
O    1.304713  -2.076361  -0.203823
C   -2.561443  -0.395523   0.201879
C   -2.785348   0.975673   0.436028
C   -4.080603   1.455071   0.603872
C   -5.198282   0.598706   0.548404
B   -6.647973   1.189358   0.746570
O   -6.762245   2.541871   0.933631
O   -7.802361   0.447868   0.745985
C   -4.958275  -0.768739   0.314770
C   -3.668886  -1.263697   0.144473
C    3.770422   1.968708   0.365246
H    5.794716  -0.560865  -0.731362
H    3.611194  -1.747136  -0.769879
H   -0.116649   0.918707  -0.015756
H   -1.958260   1.674189   0.497811
H   -4.230996   2.514893   0.784505
H   -7.683356   2.827411   1.048947
H   -7.695948  -0.506270   0.619340
H   -5.782889  -1.475342   0.258645
H   -3.511284  -2.320592  -0.037585
H    1.663395   1.832152   0.661293
H    3.832355   3.000517   0.687414
""",
        tags=frozenset(
            ("gen_stress", "chromophore", "chelate", "excited", "closed_shell")
        ),
        description="Planar bis-BF2 nitro (-NO2) donor-acceptor chelate (37 atoms, theta=14.9 deg)",
    ),
    MoleculeSpec(
        name="bf2_chelate_ph_45",
        tier="large",
        basis="cc-pvdz",
        atoms="""
C    2.688987   1.027392   0.824463
C    2.480067  -0.043714  -0.067457
C    1.204703  -0.774183  -0.110893
C   -0.051293  -0.158977  -0.053600
H    5.882508   1.848679  -0.020611
C    4.933476   1.319840  -0.033847
C    4.736800   0.255772  -0.921449
C    3.521402  -0.424727  -0.937451
C   -1.204906  -0.942844   0.018173
O   -1.130919  -2.248662  -0.060539
B    0.122431  -2.949842  -0.446680
F    0.247345  -4.098405   0.322907
F    0.068449  -3.256001  -1.809407
O    1.301625  -2.077167  -0.196165
C   -2.560284  -0.394748   0.195697
C   -2.777401   0.950244   0.552456
C   -4.073206   1.434819   0.703781
C   -5.198366   0.608990   0.508503
B   -6.648256   1.202373   0.687203
O   -6.759732   2.537373   0.976880
O   -7.809293   0.479140   0.572691
C   -4.964343  -0.733677   0.156526
C   -3.673946  -1.233765   0.004183
C    3.908362   1.701179   0.839579
H    5.529951  -0.041611  -1.601333
H    3.365403  -1.246898  -1.626845
H   -0.126538   0.916420  -0.037516
H   -1.942780   1.619697   0.731214
H   -4.218142   2.473894   0.983296
H   -7.683045   2.822732   1.073432
H   -7.704498  -0.463859   0.378905
H   -5.794307  -1.416337  -0.010392
H   -3.520948  -2.270806  -0.272527
H    1.914352   1.327052   1.521923
H    4.060871   2.520454   1.536004
""",
        tags=frozenset(
            ("gen_stress", "chromophore", "chelate", "excited", "closed_shell")
        ),
        description="Twisted bis-BF2 phenyl (-H) donor-acceptor chelate (35 atoms, theta=42.5 deg)",
    ),
    MoleculeSpec(
        name="bf2_chelate_ome_0",
        tier="large",
        basis="def2-svp",
        atoms="""
C    2.541756   1.350617   0.102955
C    2.467248  -0.034748  -0.176974
C    1.207493  -0.768685  -0.142672
C   -0.044499  -0.177375   0.097217
C    7.317901   1.430474  -0.572162
O    6.068088   2.061904  -0.255857
C    4.937292   1.322954  -0.249857
C    4.883735  -0.053432  -0.534566
C    3.660651  -0.712795  -0.497889
C   -1.204476  -0.939364  -0.011906
O   -1.143445  -2.230964  -0.241958
B    0.138445  -2.977610  -0.175179
F    0.152452  -3.933713  -1.184122
F    0.251092  -3.576484   1.085240
O    1.288122  -2.057677  -0.375206
C   -2.565973  -0.384896   0.103454
C   -3.656869  -1.259543   0.262321
C   -4.951384  -0.758021   0.371045
C   -5.211528   0.625878   0.330416
B   -6.682605   1.189533   0.449323
O   -6.976162   2.387001   1.050173
O   -7.777607   0.525441  -0.041385
C   -4.108925   1.488887   0.171759
C   -2.810420   1.000228   0.054427
C    3.752279   2.017869   0.067339
H    7.297622   1.014913  -1.585018
H    8.064978   2.221676  -0.512556
H    7.550706   0.645023   0.154400
H    5.780166  -0.610485  -0.779215
H    3.625701  -1.774699  -0.713829
H   -0.111070   0.872824   0.331886
H   -3.481869  -2.328654   0.307253
H   -5.767872  -1.463668   0.506214
H   -6.217222   2.824515   1.462623
H   -7.569894  -0.281732  -0.534309
H   -4.260218   2.564239   0.114682
H   -1.997359   1.702292  -0.096159
H    1.648928   1.918969   0.338798
H    3.808766   3.081238   0.277714
""",
        tags=frozenset(
            ("gen_stress", "chromophore", "chelate", "excited", "closed_shell")
        ),
        description="Planar bis-BF2 methoxy (-OCH3) donor-acceptor chelate (39 atoms, theta=3.4 deg)",
    ),
    MoleculeSpec(
        name="bf2_chelate_nh2_45",
        tier="large",
        basis="def2-tzvp",
        atoms="""
C    2.698306   1.018863   0.836121
C    2.468118  -0.049637  -0.066583
C    1.214796  -0.769868  -0.113094
C   -0.057267  -0.160961  -0.055319
H    6.858753   1.789135  -0.677062
N    6.151190   1.969508   0.021685
H    6.272892   2.801803   0.582050
C    4.954102   1.326276  -0.018751
C    4.732578   0.258255  -0.926605
C    3.523065  -0.406429  -0.944145
C   -1.201068  -0.942190   0.018866
O   -1.133123  -2.256215  -0.056662
B    0.119552  -2.941205  -0.454280
F    0.246743  -4.111735   0.289519
F    0.066194  -3.230120  -1.826588
O    1.298749  -2.081236  -0.189216
C   -2.560470  -0.394015   0.192321
C   -2.779811   0.933748   0.606155
C   -4.076000   1.419877   0.751238
C   -5.201965   0.612167   0.493311
B   -6.651181   1.203098   0.669670
O   -6.767444   2.521446   1.028944
O   -7.812888   0.492380   0.490301
C   -4.965962  -0.714018   0.085452
C   -3.674325  -1.215114  -0.060431
C    3.903796   1.691087   0.862868
H    5.524100  -0.032144  -1.612392
H    3.372034  -1.217585  -1.647775
H   -0.140954   0.913759  -0.031274
H   -1.944305   1.586444   0.836937
H   -4.220692   2.445516   1.077387
H   -7.692604   2.802743   1.119157
H   -7.704432  -0.438247   0.245317
H   -5.795410  -1.383746  -0.130720
H   -3.520804  -2.239898  -0.379801
H    1.927692   1.328926   1.533487
H    4.055671   2.505433   1.566002
""",
        tags=frozenset(
            ("gen_stress", "chromophore", "chelate", "excited", "closed_shell")
        ),
        description="Twisted bis-BF2 amino (-NH2) donor-acceptor chelate (37 atoms, theta=43.2 deg)",
    ),
    MoleculeSpec(
        name="bf2_chelate_nme2_90",
        tier="large",
        basis="6-311++g**",
        atoms="""
C    2.625620  -0.207452   0.988499
C    1.908148  -0.500063  -0.198110
C    0.661688  -1.227893  -0.195543
C   -0.615130  -0.624275  -0.153773
C    6.284298   1.906046   0.938563
N    5.558525   1.621764  -0.299001
C    6.121942   2.069306  -1.572397
C    4.382585   0.938906  -0.267385
C    3.659876   0.643676  -1.462888
C    2.468817  -0.050900  -1.420099
C   -1.751774  -1.406799  -0.022436
O   -1.676053  -2.723726  -0.031502
B   -0.425682  -3.417314  -0.418527
F   -0.282636  -4.556965   0.370276
F   -0.496239  -3.764427  -1.777467
O    0.751969  -2.542459  -0.205073
C   -3.112801  -0.860219   0.145753
C   -3.336974   0.486543   0.489419
C   -4.634613   0.968774   0.634355
C   -5.757623   0.138015   0.446221
B   -7.208382   0.724222   0.621040
O   -7.332165   2.061694   0.897878
O   -8.364738  -0.009911   0.516939
C   -5.517072  -1.206553   0.107427
C   -4.223724  -1.703449  -0.038120
C    3.818383   0.485761   0.963423
H    5.682349   2.518243   1.621204
H    7.193272   2.456291   0.698040
H    6.568999   0.981093   1.455118
H    5.441217   2.756545  -2.089425
H    7.056615   2.595288  -1.381106
H    6.333848   1.220896  -2.234759
H    4.040398   0.965504  -2.424298
H    1.944568  -0.255824  -2.347166
H   -0.704920   0.449961  -0.184740
H   -2.503341   1.158384   0.665331
H   -4.782997   2.009952   0.905005
H   -8.258189   2.337904   0.994909
H   -8.246724  -0.953242   0.332251
H   -6.344347  -1.894339  -0.054176
H   -4.066612  -2.743100  -0.302920
H    2.251887  -0.533414   1.953256
H    4.325545   0.678743   1.900424
""",
        tags=frozenset(
            ("gen_stress", "chromophore", "chelate", "excited", "closed_shell")
        ),
        description="Orthogonal bis-BF2 dimethylamino (-N(CH3)2) donor-acceptor chelate (43 atoms, theta=93.3 deg)",
    ),
    MoleculeSpec(
        name="bf2_chelate_ph_0_cat",
        tier="large",
        basis="6-31g*",
        charge=1,
        spin=1,
        atoms="""
C    2.541223   1.316848   0.295269
C    2.480067  -0.043714  -0.067457
C    1.204703  -0.774183  -0.110893
C   -0.051293  -0.158977  -0.053600
H    5.895332   1.824293   0.012965
C    4.942692   1.302283  -0.009182
C    4.892825  -0.049544  -0.368122
C    3.672340  -0.720558  -0.394269
C   -1.204906  -0.942844   0.018173
O   -1.130919  -2.248662  -0.060539
B    0.122431  -2.949842  -0.446680
F    0.247345  -4.098405   0.322907
F    0.068449  -3.256001  -1.809407
O    1.301625  -2.077167  -0.196165
C   -2.560284  -0.394748   0.195697
C   -2.777401   0.950244   0.552456
C   -4.073206   1.434819   0.703781
C   -5.198366   0.608990   0.508503
B   -6.648256   1.202373   0.687203
O   -6.759732   2.537373   0.976880
O   -7.809293   0.479140   0.572691
C   -4.964343  -0.733677   0.156526
C   -3.673946  -1.233765   0.004183
C    3.765284   1.981612   0.324547
H    5.804643  -0.579037  -0.628876
H    3.630785  -1.766799  -0.675720
H   -0.126538   0.916420  -0.037516
H   -1.942780   1.619697   0.731214
H   -4.218142   2.473894   0.983296
H   -7.683045   2.822732   1.073432
H   -7.704498  -0.463859   0.378905
H   -5.794307  -1.416337  -0.010392
H   -3.520948  -2.270806  -0.272527
H    1.643167   1.856840   0.574926
H    3.801533   3.028163   0.612460
""",
        tags=frozenset(
            ("gen_stress", "chromophore", "chelate", "excited", "open_shell")
        ),
        description="Planar bis-BF2 phenyl (-H) chelate radical cation (35 atoms, charge=+1, spin=1)",
    ),
)
