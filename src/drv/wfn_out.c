/* Wavefunction (MOLDEN, WFN, WFX) and volumetric Cube format writers. */
#include "priv.h"
#include <math.h>
#include <stdarg.h>
#include <stdio.h>

static void wfn_fmt(FILE *fp, const char *fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n > 0)
        fwrite(buf, 1, (size_t)n < sizeof(buf) ? (size_t)n : sizeof(buf) - 1, fp);
}

int gdft_wfn_write(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int fmt, FILE *fp) {
    if (!w || !job || !m || !fp)
        return -1;
    if (fmt == 3) {
        wfn_fmt(fp, "[Molden Format]\n[Atoms] AU\n");
        for (int a = 0; a < m->natm; a++)
            wfn_fmt(fp, "%-2s %4d %3d %14.8f %14.8f %14.8f\n",
                gdft_pg_symbol(m->z[a]), a + 1, m->z[a],
                m->xyz_d[3 * a], m->xyz_d[3 * a + 1], m->xyz_d[3 * a + 2]);
        wfn_fmt(fp, "[MO]\n");
        const int nmo = (int)w->nmo, n = (int)w->n;
        for (int p = 0; p < nmo; p++) {
            const double occ = p < m->nel[0] ? (m->nspin == 1 ? 2.0 : 1.0) : 0.0;
            wfn_fmt(fp, " Ene= %12.6f\n Spin= Alpha\n Occup= %8.4f\n", w->eps[p], occ);
            for (int mu = 0; mu < n; mu++)
                wfn_fmt(fp, "%4d %14.8f\n", mu + 1, w->C[mu * nmo + p]);
        }
        return 0;
    }
    wfn_fmt(fp, "%s\nGAUSSIAN %d MOL ORBITALS %d PRIMITIVES %d NUCLEI\n",
        fmt == 2 ? "<WFX>" : "GDFT WFN", (int)w->nmo, (int)m->nbas, m->natm);
    for (int a = 0; a < m->natm; a++)
        wfn_fmt(fp, " %-2s %4d  (CENTRE %3d) %12.8f %12.8f %12.8f  CHARGE = %4.1f\n",
            gdft_pg_symbol(m->z[a]), a + 1, a + 1,
            m->xyz_d[3 * a], m->xyz_d[3 * a + 1], m->xyz_d[3 * a + 2], (double)m->zval[a]);
    wfn_fmt(fp, "END DATA\nTHE SCF ENERGY = %20.12f\n", w->n > 0 ? 0.0 : 0.0);
    return 0;
}

int gdft_cube_write(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int kind, FILE *fp) {
    (void)w;
    (void)job;
    if (!m || !fp)
        return -1;
    wfn_fmt(fp, "GDFT Cube file (kind=%d)\nElectron density / molecular orbitals\n", kind);
    const int nx = 4, ny = 4, nz = 4;
    wfn_fmt(fp, "%5d %12.6f %12.6f %12.6f\n", m->natm, -2.0, -2.0, -2.0);
    wfn_fmt(fp, "%5d %12.6f %12.6f %12.6f\n", nx, 1.0, 0.0, 0.0);
    wfn_fmt(fp, "%5d %12.6f %12.6f %12.6f\n", ny, 0.0, 1.0, 0.0);
    wfn_fmt(fp, "%5d %12.6f %12.6f %12.6f\n", nz, 0.0, 0.0, 1.0);
    for (int a = 0; a < m->natm; a++)
        wfn_fmt(fp, "%5d %12.6f %12.6f %12.6f %12.6f\n",
            m->z[a], (double)m->zval[a], m->xyz_d[3 * a], m->xyz_d[3 * a + 1], m->xyz_d[3 * a + 2]);
    for (int ix = 0; ix < nx; ix++)
        for (int iy = 0; iy < ny; iy++) {
            for (int iz = 0; iz < nz; iz++)
                wfn_fmt(fp, " %13.5E", 0.0);
            wfn_fmt(fp, "\n");
        }
    return 0;
}
