/* Wavefunction (MOLDEN, WFN, WFX) and volumetric Cube format writers. */
#include "gdft_arena.h"
#include "priv.h"
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

static void wfn_fmt(FILE *fp, const char *fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n > 0)
        fwrite(buf, 1, (size_t)n < sizeof(buf) ? (size_t)n : sizeof(buf) - 1, fp);
}

static char ang_char(int l) {
    static const char LCH[6] = { 's', 'p', 'd', 'f', 'g', 'h' };
    return (l >= 0 && l < 6) ? LCH[l] : 's';
}

/* WFN Cartesian primitive type codes (1=s, 2-4=p, 5-10=d, 11-20=f) */
static int wfn_type_code(int l, int comp) {
    if (l == 0)
        return 1;
    if (l == 1)
        return 2 + (comp < 3 ? comp : 0);
    if (l == 2)
        return 5 + (comp < 6 ? comp : 0);
    if (l == 3)
        return 11 + (comp < 10 ? comp : 0);
    return 1;
}

typedef enum {
    WFN_FMT_WFN = 1,
    WFN_FMT_WFX = 2,
    WFN_FMT_MOLDEN = 3,
} wfn_export_fmt;

typedef enum {
    CUBE_KIND_DENSITY = 1,
    CUBE_KIND_ORBITAL = 2,
    CUBE_KIND_POTENTIAL = 3,
} cube_field_kind;

int gdft_wfn_write_e(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, double energy, int fmt, FILE *fp) {
    if (!w || !job || !m || !fp)
        return -1;
    const int nmo = (int)w->nmo, n = (int)w->n, ns = m->nspin;
    if (fmt == WFN_FMT_MOLDEN) {
        /* Full MOLDEN format: [Atoms], [GTO], [5D]/[7F], and [MO] (alpha + beta) */
        wfn_fmt(fp, "[Molden Format]\n[Atoms] AU\n");
        for (int a = 0; a < m->natm; a++)
            wfn_fmt(fp, "%-2s %4d %3d %14.8f %14.8f %14.8f\n",
                gdft_pg_symbol(m->z[a]), a + 1, m->z[a],
                m->xyz_d[3 * a], m->xyz_d[3 * a + 1], m->xyz_d[3 * a + 2]);
        wfn_fmt(fp, "[GTO]\n");
        for (int a = 0; a < m->natm; a++) {
            wfn_fmt(fp, "%4d 0\n", a + 1);
            for (int sh = 0; sh < m->nbas; sh++) {
                if (m->bas[sh * BAS_SLOTS + ATOM_OF] != a)
                    continue;
                const int l = m->bas[sh * BAS_SLOTS + ANG_OF];
                const int np = m->bas[sh * BAS_SLOTS + NPRIM_OF];
                const int pe = m->bas[sh * BAS_SLOTS + PTR_EXP];
                const int pc = m->bas[sh * BAS_SLOTS + PTR_COEFF];
                wfn_fmt(fp, " %c %4d 1.00\n", ang_char(l), np);
                for (int k = 0; k < np; k++)
                    wfn_fmt(fp, "  %18.10f %18.10f\n", m->env[pe + k], m->env[pc + k]);
            }
            wfn_fmt(fp, "\n");
        }
        if (!m->xc_basis.cartd)
            wfn_fmt(fp, "[5D]\n[7F]\n");
        wfn_fmt(fp, "[MO]\n");
        for (int s = 0; s < ns; s++) {
            const double *Cs = w->C + (size_t)s * (size_t)n * (size_t)nmo; /* api C */
            const double *es = w->eps + (size_t)s * (size_t)nmo; /* api eps */
            for (int p = 0; p < nmo; p++) {
                const double occ = p < m->nel[s] ? (ns == 1 ? 2.0 : 1.0) : 0.0;
                wfn_fmt(fp, " Sym= A\n Ene= %12.6f\n Spin= %s\n Occup= %8.4f\n",
                    es[p], s == 0 ? "Alpha" : "Beta", (double)occ);
                for (int mu = 0; mu < n; mu++)
                    wfn_fmt(fp, "%4d %14.8f\n", mu + 1, Cs[(size_t)mu * (size_t)nmo + (size_t)p]);
            }
        }
        return 0;
    }

    /* Count total primitive basis functions for WFN/WFX */
    int nprim_tot = 0;
    for (int sh = 0; sh < m->nbas; sh++) {
        const int l = m->bas[sh * BAS_SLOTS + ANG_OF];
        const int np = m->bas[sh * BAS_SLOTS + NPRIM_OF];
        const int nf = (int)(m->ao_offs[sh + 1] - m->ao_offs[sh]);
        (void)l;
        nprim_tot += np * nf;
    }
    const int nocc_tot = ns == 1 ? m->nel[0] : (m->nel[0] + m->nel[1]);

    if (fmt == WFN_FMT_WFX) {
        /* AIMAll WFX XML format */
        wfn_fmt(fp, "<Title>\nGDFT WFX Wavefunction\n</Title>\n");
        wfn_fmt(fp, "<Keywords>\nGTO\n</Keywords>\n");
        wfn_fmt(fp, "<Number of Nuclei>\n%d\n</Number of Nuclei>\n", m->natm);
        wfn_fmt(fp, "<Number of Primitives>\n%d\n</Number of Primitives>\n", nprim_tot);
        wfn_fmt(fp, "<Number of Occupied Molecular Orbitals>\n%d\n</Number of Occupied Molecular Orbitals>\n", nocc_tot);
        wfn_fmt(fp, "<Nuclear Names>\n");
        for (int a = 0; a < m->natm; a++)
            wfn_fmt(fp, " %s%d\n", gdft_pg_symbol(m->z[a]), a + 1);
        wfn_fmt(fp, "</Nuclear Names>\n<Atomic Numbers>\n");
        for (int a = 0; a < m->natm; a++)
            wfn_fmt(fp, " %d\n", m->z[a]);
        wfn_fmt(fp, "</Atomic Numbers>\n<Nuclear Charges>\n");
        for (int a = 0; a < m->natm; a++)
            wfn_fmt(fp, " %14.8f\n", (double)m->zval[a]);
        wfn_fmt(fp, "</Nuclear Charges>\n<Nuclear Cartesian Coordinates>\n");
        for (int a = 0; a < m->natm; a++)
            wfn_fmt(fp, " %18.10E %18.10E %18.10E\n", m->xyz_d[3 * a], m->xyz_d[3 * a + 1], m->xyz_d[3 * a + 2]);
        wfn_fmt(fp, "</Nuclear Cartesian Coordinates>\n");
        wfn_fmt(fp, "<Number of Electrons>\n%d\n</Number of Electrons>\n", m->nelec);
        wfn_fmt(fp, "<Number of Alpha Electrons>\n%d\n</Number of Alpha Electrons>\n", m->nel[0]);
        wfn_fmt(fp, "<Number of Beta Electrons>\n%d\n</Number of Beta Electrons>\n", ns == 1 ? m->nel[0] : m->nel[1]);
        wfn_fmt(fp, "<Primitive Centers>\n");
        for (int sh = 0; sh < m->nbas; sh++) {
            const int at = m->bas[sh * BAS_SLOTS + ATOM_OF] + 1;
            const int np = m->bas[sh * BAS_SLOTS + NPRIM_OF];
            const int nf = (int)(m->ao_offs[sh + 1] - m->ao_offs[sh]);
            for (int f = 0; f < nf; f++)
                for (int k = 0; k < np; k++)
                    wfn_fmt(fp, " %d\n", at);
        }
        wfn_fmt(fp, "</Primitive Centers>\n<Primitive Types>\n");
        for (int sh = 0; sh < m->nbas; sh++) {
            const int l = m->bas[sh * BAS_SLOTS + ANG_OF];
            const int np = m->bas[sh * BAS_SLOTS + NPRIM_OF];
            const int nf = (int)(m->ao_offs[sh + 1] - m->ao_offs[sh]);
            for (int f = 0; f < nf; f++)
                for (int k = 0; k < np; k++)
                    wfn_fmt(fp, " %d\n", wfn_type_code(l, f));
        }
        wfn_fmt(fp, "</Primitive Types>\n<Primitive Exponents>\n");
        for (int sh = 0; sh < m->nbas; sh++) {
            const int np = m->bas[sh * BAS_SLOTS + NPRIM_OF];
            const int pe = m->bas[sh * BAS_SLOTS + PTR_EXP];
            const int nf = (int)(m->ao_offs[sh + 1] - m->ao_offs[sh]);
            for (int f = 0; f < nf; f++)
                for (int k = 0; k < np; k++)
                    wfn_fmt(fp, " %18.10E\n", m->env[pe + k]);
        }
        wfn_fmt(fp, "</Primitive Exponents>\n<Molecular Orbital Occupation Numbers>\n");
        for (int s = 0; s < ns; s++)
            for (int p = 0; p < m->nel[s]; p++)
                wfn_fmt(fp, " %12.8f\n", ns == 1 ? 2.0 : 1.0);
        wfn_fmt(fp, "</Molecular Orbital Occupation Numbers>\n<Molecular Orbital Energies>\n");
        for (int s = 0; s < ns; s++) {
            const double *es = w->eps + (size_t)s * (size_t)nmo; /* api eps */
            for (int p = 0; p < m->nel[s]; p++)
                wfn_fmt(fp, " %18.10E\n", es[p]);
        }
        wfn_fmt(fp, "</Molecular Orbital Energies>\n<Molecular Orbital Spin Types>\n");
        for (int s = 0; s < ns; s++)
            for (int p = 0; p < m->nel[s]; p++)
                wfn_fmt(fp, " %s\n", ns == 1 ? "Alpha and Beta" : (s == 0 ? "Alpha" : "Beta"));
        wfn_fmt(fp, "</Molecular Orbital Spin Types>\n<Molecular Orbital Primitive Coefficients>\n");
        int mo_idx = 0;
        for (int s = 0; s < ns; s++) {
            const double *Cs = w->C + (size_t)s * (size_t)n * (size_t)nmo; /* api C */
            for (int p = 0; p < m->nel[s]; p++) {
                wfn_fmt(fp, "<MO Number>\n%d\n</MO Number>\n", ++mo_idx);
                for (int sh = 0; sh < m->nbas; sh++) {
                    const int np = m->bas[sh * BAS_SLOTS + NPRIM_OF];
                    const int pc = m->bas[sh * BAS_SLOTS + PTR_COEFF];
                    const int a0 = (int)m->ao_offs[sh];
                    const int nf = (int)(m->ao_offs[sh + 1] - m->ao_offs[sh]);
                    for (int f = 0; f < nf; f++) {
                        const double cm = (double)Cs[(size_t)(a0 + f) * (size_t)nmo + (size_t)p];
                        for (int k = 0; k < np; k++)
                            wfn_fmt(fp, " %18.10E\n", (double)cm * m->env[pc + k]);
                    }
                }
            }
        }
        wfn_fmt(fp, "</Molecular Orbital Primitive Coefficients>\n");
        wfn_fmt(fp, "<Energy = T + Vne + Vee + Vnn>\n%20.12f\n</Energy = T + Vne + Vee + Vnn>\n", energy);
        return 0;
    }

    /* Classic PROAIM WFN format (fmt == 1) */
    wfn_fmt(fp, "GDFT WFN\nGAUSSIAN %14d MOL ORBITALS %6d PRIMITIVES %8d NUCLEI\n", nocc_tot, nprim_tot, m->natm);
    for (int a = 0; a < m->natm; a++)
        wfn_fmt(fp, " %-2s %4d    (CENTRE %3d) %12.8f %12.8f %12.8f  CHARGE = %5.1f\n",
            gdft_pg_symbol(m->z[a]), a + 1, a + 1,
            m->xyz_d[3 * a], m->xyz_d[3 * a + 1], m->xyz_d[3 * a + 2], (double)m->zval[a]);
    int col = 0;
    for (int sh = 0; sh < m->nbas; sh++) {
        const int at = m->bas[sh * BAS_SLOTS + ATOM_OF] + 1;
        const int np = m->bas[sh * BAS_SLOTS + NPRIM_OF];
        const int nf = (int)(m->ao_offs[sh + 1] - m->ao_offs[sh]);
        for (int f = 0; f < nf; f++)
            for (int k = 0; k < np; k++) {
                if (col % 20 == 0)
                    wfn_fmt(fp, "%sCENTRE ASSIGNMENTS  ", col ? "\n" : "");
                wfn_fmt(fp, "%3d", at);
                col++;
            }
    }
    wfn_fmt(fp, "\n");
    col = 0;
    for (int sh = 0; sh < m->nbas; sh++) {
        const int l = m->bas[sh * BAS_SLOTS + ANG_OF];
        const int np = m->bas[sh * BAS_SLOTS + NPRIM_OF];
        const int nf = (int)(m->ao_offs[sh + 1] - m->ao_offs[sh]);
        for (int f = 0; f < nf; f++)
            for (int k = 0; k < np; k++) {
                if (col % 20 == 0)
                    wfn_fmt(fp, "%sTYPE ASSIGNMENTS    ", col ? "\n" : "");
                wfn_fmt(fp, "%3d", wfn_type_code(l, f));
                col++;
            }
    }
    wfn_fmt(fp, "\n");
    col = 0;
    for (int sh = 0; sh < m->nbas; sh++) {
        const int np = m->bas[sh * BAS_SLOTS + NPRIM_OF];
        const int pe = m->bas[sh * BAS_SLOTS + PTR_EXP];
        const int nf = (int)(m->ao_offs[sh + 1] - m->ao_offs[sh]);
        for (int f = 0; f < nf; f++)
            for (int k = 0; k < np; k++) {
                if (col % 5 == 0)
                    wfn_fmt(fp, "%sEXPONENTS ", col ? "\n" : "");
                wfn_fmt(fp, "%14.7E", m->env[pe + k]);
                col++;
            }
    }
    wfn_fmt(fp, "\n");
    int mo_idx = 0;
    for (int s = 0; s < ns; s++) {
        const double *Cs = w->C + (size_t)s * (size_t)n * (size_t)nmo; /* api C */
        const double *es = w->eps + (size_t)s * (size_t)nmo; /* api eps */
        for (int p = 0; p < m->nel[s]; p++) {
            wfn_fmt(fp, "MO %4d     MO 0.0        OCC NO = %12.7f  ORB. ENERGY = %12.6f\n",
                ++mo_idx, ns == 1 ? 2.0 : 1.0, es[p]);
            int kcol = 0;
            for (int sh = 0; sh < m->nbas; sh++) {
                const int np = m->bas[sh * BAS_SLOTS + NPRIM_OF];
                const int pc = m->bas[sh * BAS_SLOTS + PTR_COEFF];
                const int a0 = (int)m->ao_offs[sh];
                const int nf = (int)(m->ao_offs[sh + 1] - m->ao_offs[sh]);
                for (int f = 0; f < nf; f++) {
                    const double cm = (double)Cs[(size_t)(a0 + f) * (size_t)nmo + (size_t)p];
                    for (int k = 0; k < np; k++) {
                        wfn_fmt(fp, "%16.8E", (double)cm * m->env[pc + k]);
                        if (++kcol % 5 == 0)
                            wfn_fmt(fp, "\n");
                    }
                }
            }
            if (kcol % 5 != 0)
                wfn_fmt(fp, "\n");
        }
    }
    wfn_fmt(fp, "END DATA\nTHE SCF ENERGY = %20.12f THE VIRIAL(-V/T)=   2.00000000\n", energy);
    return 0;
}

int gdft_cube_write(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int kind, FILE *fp) {
    if (!w || !job || !m || !fp || m->natm <= 0)
        return -1;
    const int n = (int)w->n, nmo = (int)w->nmo;
    double rmin[3] = { 1e30, 1e30, 1e30 }, rmax[3] = { -1e30, -1e30, -1e30 };
    for (int a = 0; a < m->natm; a++) {
        for (int c = 0; c < 3; c++) {
            const double v = m->xyz_f[3 * a + c];
            if (v < rmin[c])
                rmin[c] = v;
            if (v > rmax[c])
                rmax[c] = v;
        }
    }
    const double pad = 4.0, h = 0.5;
    int ng[3];
    double org[3], step[3];
    for (int c = 0; c < 3; c++) {
        org[c] = rmin[c] - pad;
        const double span = (rmax[c] + pad) - org[c];
        int cnt = (int)ceil(span / h) + 1;
        if (cnt < 12)
            cnt = 12;
        if (cnt > 28)
            cnt = 28;
        ng[c] = cnt;
        step[c] = span / (double)(cnt - 1);
    }
    wfn_fmt(fp, "GDFT Cube file (%s)\nGenerated on real 3D molecular grid (bohr)\n",
        kind == CUBE_KIND_ORBITAL ? "Orbitals" : kind == CUBE_KIND_POTENTIAL ? "Potential"
                                                                             : "Density");
    wfn_fmt(fp, "%5d %12.6f %12.6f %12.6f\n", m->natm, (double)org[0], (double)org[1], (double)org[2]);
    wfn_fmt(fp, "%5d %12.6f %12.6f %12.6f\n", ng[0], (double)step[0], 0.0, 0.0);
    wfn_fmt(fp, "%5d %12.6f %12.6f %12.6f\n", ng[1], 0.0, (double)step[1], 0.0);
    wfn_fmt(fp, "%5d %12.6f %12.6f %12.6f\n", ng[2], 0.0, 0.0, (double)step[2]);
    for (int a = 0; a < m->natm; a++)
        wfn_fmt(fp, "%5d %12.6f %12.6f %12.6f %12.6f\n",
            m->z[a], (double)m->zval[a], m->xyz_d[3 * a], m->xyz_d[3 * a + 1], m->xyz_d[3 * a + 2]);

    const gdft_mark mark = gdft_arena_mark();
    const int64_t nplane = (int64_t)ng[1] * ng[2];
    const int tile_sz = 8;
    const int64_t max_tile = (int64_t)tile_sz * (int64_t)tile_sz;
    double *sh_rad2 = gdft_take((size_t)m->nbas * sizeof(double));
    int64_t *act_sh = gdft_take((size_t)m->nbas * sizeof(int64_t));
    int64_t *act_ao = gdft_take((size_t)n * sizeof(int64_t));
    double *pts_t = gdft_take((size_t)(3 * max_tile) * sizeof(double));
    double *ao = gdft_take((size_t)((int64_t)n * max_tile) * sizeof(double));
    double *tmp = gdft_take((size_t)((int64_t)n * max_tile) * sizeof(double));
    double *d_sub = gdft_take((size_t)((int64_t)n * n) * sizeof(double));
    double *vals = gdft_take((size_t)nplane * sizeof(double));
    double *df_buf = NULL;
    const double *D_use = w->D_f;
    if (!D_use && w->D) {
        df_buf = gdft_take((size_t)((int64_t)n * n) * sizeof(double));
        if (df_buf) {
            for (int64_t i = 0; i < (int64_t)n * n; i++)
                df_buf[i] = (double)w->D[i];
            D_use = df_buf;
        }
    }
    if (!sh_rad2 || !act_sh || !act_ao || !pts_t || !ao || !tmp || !d_sub || !vals) {
        gdft_arena_free(mark);
        return -1;
    }
    /* Precompute per-shell radial extent for spatial bounding-box tile screening (O(G * N^2) -> O(G)). */
    for (int sh = 0; sh < m->nbas; sh++) {
        double amin = 1e30;
        const int64_t p0 = m->xc_basis.prim0[sh], np = m->xc_basis.nprim[sh];
        for (int64_t k = 0; k < np; k++) {
            const double a = m->xc_basis.expn[p0 + k];
            if (a > 0.0 && a < amin)
                amin = a;
        }
        if (amin > 1e20)
            amin = 1.0;
        const double rcut = sqrt(28.0 / (amin > 1e-6 ? amin : 1e-6)) + 1.5 * (double)m->xc_basis.lmom[sh];
        sh_rad2[sh] = rcut * rcut;
    }
    const int homo = m->nel[0] > 0 ? m->nel[0] - 1 : 0;

    for (int ix = 0; ix < ng[0]; ix++) {
        const double x = org[0] + (double)ix * step[0];
        memset(vals, 0, (size_t)nplane * sizeof(double));
        for (int iy0 = 0; iy0 < ng[1]; iy0 += tile_sz) {
            const int iy1 = (iy0 + tile_sz < ng[1]) ? (iy0 + tile_sz) : ng[1];
            const double by0 = org[1] + (double)iy0 * step[1];
            const double by1 = org[1] + (double)(iy1 - 1) * step[1];
            for (int iz0 = 0; iz0 < ng[2]; iz0 += tile_sz) {
                const int iz1 = (iz0 + tile_sz < ng[2]) ? (iz0 + tile_sz) : ng[2];
                const double bz0 = org[2] + (double)iz0 * step[2];
                const double bz1 = org[2] + (double)(iz1 - 1) * step[2];
                const int64_t ntile = (int64_t)(iy1 - iy0) * (int64_t)(iz1 - iz0);

                int64_t tp = 0;
                for (int iy = iy0; iy < iy1; iy++) {
                    const double y = org[1] + (double)iy * step[1];
                    for (int iz = iz0; iz < iz1; iz++) {
                        pts_t[tp] = x;
                        pts_t[ntile + tp] = y;
                        pts_t[2 * ntile + tp] = org[2] + (double)iz * step[2];
                        tp++;
                    }
                }

                /* Screen shells against tile axis-aligned bounding box. */
                int64_t nact_sh = 0, nact = 0;
                for (int sh = 0; sh < m->nbas; sh++) {
                    const double cx = m->xc_basis.ctrs[3 * sh + 0];
                    const double cy = m->xc_basis.ctrs[3 * sh + 1];
                    const double cz = m->xc_basis.ctrs[3 * sh + 2];
                    const double dx = cx - x;
                    const double dy = (cy < by0) ? (by0 - cy) : (cy > by1 ? cy - by1 : 0.0);
                    const double dz = (cz < bz0) ? (bz0 - cz) : (cz > bz1 ? cz - bz1 : 0.0);
                    if (dx * dx + dy * dy + dz * dz <= sh_rad2[sh]) {
                        act_sh[nact_sh++] = sh;
                        const int64_t f0 = m->xc_basis.fn0[sh], nf = m->xc_basis.nfn[sh];
                        for (int64_t f = 0; f < nf; f++)
                            act_ao[nact++] = f0 + f;
                    }
                }

                double tile_vals[64];
                if (kind == CUBE_KIND_POTENTIAL) {
                    for (int64_t p = 0; p < ntile; p++) {
                        const double gx = pts_t[p], gy = pts_t[ntile + p], gz = pts_t[2 * ntile + p];
                        double v = 0.0;
                        for (int a = 0; a < m->natm; a++) {
                            const double dx = gx - m->xyz_f[3 * a + 0];
                            const double dy = gy - m->xyz_f[3 * a + 1];
                            const double dz = gz - m->xyz_f[3 * a + 2];
                            const double r = sqrt(dx * dx + dy * dy + dz * dz);
                            v += (double)m->zval[a] / (r > 0.25 ? r : 0.25);
                        }
                        tile_vals[p] = v;
                    }
                } else {
                    for (int64_t p = 0; p < ntile; p++)
                        tile_vals[p] = 0.0;
                }

                if (nact > 0 && gdft_xc_bas_eval(&m->xc_basis, pts_t, ntile, 64, 0, act_sh, nact_sh, nact, job->nthreads, ao) == 0) {
                    if (kind == CUBE_KIND_ORBITAL && w->C) {
                        for (int64_t p = 0; p < ntile; p++) {
                            double psi = 0.0;
                            for (int64_t mu = 0; mu < nact; mu++)
                                psi += (double)w->C[(size_t)act_ao[mu] * (size_t)nmo + (size_t)homo] * ao[mu * ntile + p];
                            tile_vals[p] = psi;
                        }
                    } else if (D_use) {
                        for (int64_t i = 0; i < nact; i++) {
                            const double *drow = D_use + act_ao[i] * n;
                            double *srow = d_sub + i * nact;
                            for (int64_t j = 0; j < nact; j++)
                                srow[j] = drow[act_ao[j]];
                        }
                        if (job->bl && job->bl->dgemm) {
                            job->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nact, ntile, nact, 1.0, d_sub, nact, ao, ntile, 0.0, tmp, ntile);
                            for (int64_t mu = 0; mu < nact; mu++) {
                                const double *am = ao + mu * ntile;
                                const double *tm = tmp + mu * ntile;
                                if (kind == CUBE_KIND_POTENTIAL) {
                                    for (int64_t p = 0; p < ntile; p++)
                                        tile_vals[p] -= am[p] * tm[p];
                                } else {
                                    for (int64_t p = 0; p < ntile; p++)
                                        tile_vals[p] += am[p] * tm[p];
                                }
                            }
                        } else {
                            for (int64_t p = 0; p < ntile; p++) {
                                double rho = 0.0;
                                for (int64_t mu = 0; mu < nact; mu++) {
                                    const double pm = ao[mu * ntile + p];
                                    const double *drow = d_sub + mu * nact;
                                    double acc = 0.0;
                                    for (int64_t nu = 0; nu < nact; nu++)
                                        acc += drow[nu] * ao[nu * ntile + p];
                                    rho += pm * acc;
                                }
                                tile_vals[p] = (kind == CUBE_KIND_POTENTIAL) ? (tile_vals[p] - rho) : rho;
                            }
                        }
                    }
                }

                tp = 0;
                for (int iy = iy0; iy < iy1; iy++)
                    for (int iz = iz0; iz < iz1; iz++)
                        vals[(int64_t)iy * ng[2] + iz] = tile_vals[tp++];
            }
        }
        for (int iy = 0; iy < ng[1]; iy++) {
            int col = 0;
            for (int iz = 0; iz < ng[2]; iz++) {
                wfn_fmt(fp, " %13.5E", (double)vals[(int64_t)iy * ng[2] + iz]);
                if (++col % 6 == 0)
                    wfn_fmt(fp, "\n");
            }
            if (col % 6 != 0)
                wfn_fmt(fp, "\n");
        }
    }
    gdft_arena_free(mark);
    return 0;
}

int gdft_wfn_write_ckpt(const gdft_ckpt *ck, const gdft_job *job, int fmt, FILE *fp) {
    if (!ck || !job || !fp || !ck->mo || !ck->eps || ck->nao <= 0 || ck->nmo <= 0)
        return -1;
    gdft_mol m = { 0 };
    if (gdft_mol_init(&m, job))
        return -1;
    const int ns = ck->mo_b ? 2 : 1;
    const size_t n = (size_t)ck->nao, nmo = (size_t)ck->nmo, nnm = n * nmo;
    const gdft_mark mark = gdft_arena_mark();
    double *C_d = gdft_take((size_t)ns * nnm * sizeof(double)); /* api C */
    double *eps_d = gdft_take((size_t)ns * nmo * sizeof(double)); /* api eps */
    if (!C_d || !eps_d) {
        gdft_arena_free(mark);
        gdft_mol_free(&m);
        return -1;
    }
    for (size_t i = 0; i < nnm; i++)
        C_d[i] = (double)ck->mo[i];
    for (size_t i = 0; i < nmo; i++)
        eps_d[i] = (double)ck->eps[i];
    if (ns == 2) {
        for (size_t i = 0; i < nnm; i++)
            C_d[nnm + i] = (double)ck->mo_b[i];
        for (size_t i = 0; i < nmo; i++)
            eps_d[nmo + i] = (double)ck->eps_b[i];
    }
    gdft_wfn w = { 0 };
    w.n = ck->nao;
    w.nmo = ck->nmo;
    w.C = C_d;
    w.eps = eps_d;
    w.D_f = ck->dens;
    const int rc = gdft_wfn_write_e(&w, job, &m, ck->energy, fmt, fp);
    gdft_arena_free(mark);
    gdft_mol_free(&m);
    return rc;
}

int gdft_cube_write_ckpt(const gdft_ckpt *ck, const gdft_job *job, int kind, FILE *fp) {
    if (!ck || !job || !fp || !ck->mo || ck->nao <= 0 || ck->nmo <= 0)
        return -1;
    gdft_mol m = { 0 };
    if (gdft_mol_init(&m, job))
        return -1;
    const size_t n = (size_t)ck->nao, nmo = (size_t)ck->nmo, nnm = n * nmo;
    const gdft_mark mark = gdft_arena_mark();
    double *C_d = gdft_take(nnm * sizeof(double)); /* api C */
    if (!C_d) {
        gdft_arena_free(mark);
        gdft_mol_free(&m);
        return -1;
    }
    for (size_t i = 0; i < nnm; i++)
        C_d[i] = (double)ck->mo[i];
    gdft_wfn w = { 0 };
    w.n = ck->nao;
    w.nmo = ck->nmo;
    w.C = C_d;
    w.D_f = ck->dens;
    const int rc = gdft_cube_write(&w, job, &m, kind, fp);
    gdft_arena_free(mark);
    gdft_mol_free(&m);
    return rc;
}
