/* What a step reads from a checkpoint, and where the unnamed one lives. */
#include "g16.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

void g16_scratch_path(char *out, size_t cap) {
    const char *dir = getenv("GAUSS_SCRDIR");
    if (!dir || !*dir)
        dir = getenv("TMPDIR");
    if (!dir || !*dir)
        dir = "/tmp";
    size_t len = strlen(dir);
    while (len > 1 && dir[len - 1] == '/')
        len--;
    const char *sep = (len == 1 && dir[0] == '/') ? "" : "/";
    snprintf(out, cap, "%.*s%sGau-%ld.chk", (int)len, dir, sep, (long)getpid());
}

/* same atoms and basis, so that the stored density is a density of this calculation */
static int same_bas(const gjf_job *in, const gdft_ckpt *src) {
    if (!src->dens || src->natm != in->natm || strcmp(src->basis, in->basis) || !src->cartd != !in->cartd)
        return 0;
    for (int a = 0; a < in->natm; a++)
        if (src->z[a] != in->z[a])
            return 0;
    return 1;
}

static int take_mol(gjf_job *in, const gdft_ckpt *src, char *err, size_t cap) {
    if (src->natm > GJF_MAXATM)
        return snprintf(err, cap, "the checkpoint holds too many atoms"), -1;
    in->natm = src->natm;
    const double *xyz = in->opt_restart ? src->opt.at : src->xyz;
    for (int a = 0; a < in->natm; a++) {
        const int z = src->z[a];
        if (!*gdft_pg_symbol(z))
            return snprintf(err, cap, "the checkpoint holds an unknown element"), -1;
        in->z[a] = z;
    }
    memcpy(in->xyz, xyz, (size_t)(3 * in->natm) * sizeof(double));
    if (in->geom == GJF_GEOM_ALL) {
        in->charge = src->charge, in->mult = src->mult;
        snprintf(in->title, sizeof(in->title), "%s", src->title);
    }
    return gjf_check(in, err, cap);
}

int g16_same_shells(const gjf_job *in, const gdft_job *job, const gdft_ckpt *src) {
    int s = 0, p = 0;
    for (int a = 0; a < in->natm; a++) {
        const gdft_elem *el = g16_elem(job, in->z[a]);
        for (int k = 0; el && k < el->nshell; k++, s++) {
            const gdft_sh *sh = &el->shs[k];
            if (s >= src->nshell || src->sh_atom[s] != a || src->sh_l[s] != sh->l || src->sh_nprim[s] != sh->nprim)
                return 0;
            for (int i = 0; i < sh->nprim; i++, p++)
                if (fabs(src->expn[p] - sh->expn[i]) > 1e-6 * sh->expn[i] || fabs(src->coeffs[p] - sh->coeffs[i]) > 1e-6 * fabs(sh->coeffs[i]))
                    return 0;
        }
    }
    return s == src->nshell;
}

int g16_restart(gjf_job *in, const char *path, gdft_ckpt *src, char *err, size_t cap) {
    if (in->geom == GJF_GEOM_INPUT && !in->guess_read)
        return 0;
    const char *from = in->oldchk[0] ? in->oldchk : path;
    const int bad = gdft_ckpt_load(src, from);
    if (bad == GDFT_CK_EOPEN)
        return snprintf(err, cap, "FileIO operation on non-existent file."), -1;
    if (bad)
        return snprintf(err, cap, "cannot read checkpoint %.200s: %s", from, gdft_ckpt_strerror(bad)), -1;
    if (in->opt_restart && !src->opt.nq)
        return snprintf(err, cap, "the checkpoint holds no optimization to restart"), -1;
    if (in->geom != GJF_GEOM_INPUT && take_mol(in, src, err, cap))
        return -1;
    if (in->opt_restart && (strcmp(src->method, g16_method_job(in, in->unres)) || !same_bas(in, src) || src->charge != in->charge || src->mult != in->mult))
        return snprintf(err, cap, "Opt=Restart needs the method, basis and charge of the stopped optimization (%s/%s)",
                   src->method, src->label),
               -1;
    if (in->guess_read && !same_bas(in, src))
        return snprintf(err, cap, "Guess=Read needs the same atoms and basis set as the checkpoint"), -1;
    return 0;
}
