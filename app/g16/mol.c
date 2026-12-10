/* Elements, Cartesian geometry and molecule checks. */
#include "gdft/gdft_pg.h"
#include "parse.h"
#include <ctype.h>
#include <stdio.h>
#include <string.h>
#include <strings.h>

#define MIN_DIST 0.2 /* bohr; closer nuclei are an input mistake */

const char *g16_symbol(int z) { return *gdft_pg_symbol(z) ? gdft_pg_symbol(z) : "X"; }

/* Parses and strips "(Fragment=1,Iso=13,Spin=...,Freeze,...)" from an atom label. */
typedef struct {
    int frag_idx;
    double iso_mass;
    int frozen;
} gjf_ameta;

static int atom_params(gjf_rd *rd, gjf_job *job, char *head, gjf_ameta *meta) {
    static const char *const INERT[] = { "fragment", "pdbname", "pdbatom", "resname", "resnum", NULL };
    char *open = strchr(head, '('), *close = open ? strrchr(open, ')') : NULL;
    if (!open)
        return 0;
    if (!close)
        return gjf_fail(rd, "malformed atom parameters: %s", head);
    char in[TOK_CAP], opt[MAXTOK][TOK_CAP], key[TOK_CAP];
    snprintf(in, sizeof(in), "%.*s", (int)(close - open - 1), open + 1);
    const int n = gjf_split(in, ", ", opt);
    if (n < 0)
        return gjf_fail(rd, "malformed atom parameters: %s", head);
    for (int i = 0; i < n; i++) {
        gjf_key(opt[i], key, sizeof(key));
        const char *eq = strchr(opt[i], '=');
        if (!strcasecmp(key, "fragment") && eq) {
            int fid = 0;
            if (!gjf_int(eq + 1, &fid) || fid < 1)
                return gjf_fail(rd, "bad Fragment index: %s", opt[i]);
            if (meta)
                meta->frag_idx = fid;
        } else if (!strcasecmp(key, "iso") && eq) {
            double mass = 0.0;
            if (!gjf_num(eq + 1, &mass) || !(mass > 0.0))
                return gjf_fail(rd, "bad Iso value: %s", opt[i]);
            if (meta)
                meta->iso_mass = mass;
        } else if (!strcasecmp(key, "spin") && eq) {
            int sp = 0;
            if (!gjf_int(eq + 1, &sp))
                return gjf_fail(rd, "bad Spin value: %s", opt[i]);
        } else if (!strcasecmp(key, "freeze")) {
            int frz = -1;
            if (eq && (!gjf_int(eq + 1, &frz) || (frz != 0 && frz != -1)))
                return gjf_fail(rd, "bad Freeze value: %s", opt[i]);
            if (frz && job->work == GJF_OPT)
                return gjf_fail(rd, "frozen atoms are not supported in Opt");
            if (meta)
                meta->frozen = frz;
        } else if (!gjf_listed(key, INERT)) {
            return gjf_fail(rd, "unsupported atom parameter: %s", opt[i]);
        }
    }
    memmove(open, close + 1, strlen(close + 1) + 1);
    return 0;
}

/* Element of a label such as "C", "6", "C12", "X", "XX", or "C-CT--0.1". */
static int gjf_elem_meta(gjf_rd *rd, gjf_job *job, const char *tok, gjf_ameta *meta) {
    if (meta)
        memset(meta, 0, sizeof(*meta));
    char head[TOK_CAP];
    snprintf(head, sizeof(head), "%s", tok);
    if (atom_params(rd, job, head, meta))
        return -1;
    char *dash = strchr(head, '-');
    if (dash) {
        if (strncasecmp(dash, "-Bq", 3) == 0 || strncasecmp(dash, "-Ghost", 6) == 0)
            return gjf_fail(rd, "ghost atoms are not supported: %s", tok);
        *dash = '\0'; /* molecular mechanics type and charge have no effect on these methods */
    } else if (!strcasecmp(head, "Bq")) {
        return gjf_fail(rd, "ghost atoms are not supported: %s", tok);
    }
    int z;
    if (!gjf_int(head, &z)) {
        size_t len = 0;
        while (isalpha((unsigned char)head[len]))
            len++;
        for (size_t i = len; head[i]; i++)
            if (!isdigit((unsigned char)head[i]))
                return gjf_fail(rd, "unknown atom label: %s", tok);
        head[len] = '\0';
        /* z = 0 ("X" or "XX") names a dummy atom */
        if (!strcasecmp(head, "xx"))
            return 0;
        for (z = 0; strcasecmp(head, g16_symbol(z));)
            if (!*gdft_pg_symbol(++z))
                return gjf_fail(rd, "unknown element: %s", tok);
    }
    if (z != 0 && !*gdft_pg_symbol(z))
        return gjf_fail(rd, "unknown element: %s", tok);
    return z;
}

static int gjf_elem(gjf_rd *rd, gjf_job *job, const char *tok) {
    gjf_ameta meta;
    const int z = gjf_elem_meta(rd, job, tok, &meta);
    if (z > 0 && job->natm < GJF_MAXATM) {
        if (meta.frag_idx)
            job->frag_idx[job->natm] = meta.frag_idx;
        if (meta.iso_mass > 0.0)
            job->iso_mass[job->natm] = meta.iso_mass;
    }
    return z;
}

static int gjf_addat(gjf_rd *rd, gjf_job *job, int z, const double *r_ang) {
    if (z == 0)
        return 0;
    if (job->natm == GJF_MAXATM)
        return gjf_fail(rd, "more than %d atoms", GJF_MAXATM);
    for (int k = 0; k < 3; k++)
        job->xyz[3 * job->natm + k] = r_ang[k] * BOHR_ANG;
    job->z[job->natm++] = z;
    return 0;
}

int gjf_cart(gjf_rd *rd, gjf_job *job, char *line) {
    char tok[MAXTOK][TOK_CAP];
    do {
        const int ntok = gjf_split(line, " \t,", tok);
        if (ntok < 4)
            return gjf_fail(rd, "expected an element and three coordinates: %s", gjf_trim(line));
        if (!strcasecmp(tok[0], "tv")) {
            if (ntok != 4)
                return gjf_fail(rd, "Tv requires x y z translation vector");
            if (job->n_tv >= 3)
                return gjf_fail(rd, "at most 3 Tv lattice vectors are supported");
            for (int k = 0; k < 3; k++) {
                double v = 0.0;
                if (!gjf_num(tok[1 + k], &v))
                    return gjf_fail(rd, "bad Tv coordinate: %s", tok[1 + k]);
                job->tv[3 * job->n_tv + k] = v * BOHR_ANG;
            }
            job->n_tv++;
            continue;
        }
        const int z = gjf_elem(rd, job, tok[0]);
        if (z < 0)
            return -1;
        int coord_start = 1, layer = 0, link_host = -1, link_z = 1;
        double link_scale = 0.723886;
        if (job->oniom_layers > 0 && ntok >= 5) {
            /* elem x y z [H|M|L] [link_el host_1based [scale]] */
            const char *lt = tok[4];
            if (!strcasecmp(lt, "h"))
                layer = 0;
            else if (!strcasecmp(lt, "m"))
                layer = 1;
            else if (!strcasecmp(lt, "l"))
                layer = (job->oniom_layers == 2) ? 1 : 2;
            else
                return gjf_fail(rd, "ONIOM layer must be H, M, or L: %s", lt);
            if (ntok >= 7) {
                link_z = gjf_elem(rd, job, tok[5]);
                int h1 = 0;
                if (link_z < 1 || !gjf_int(tok[6], &h1) || h1 < 1)
                    return gjf_fail(rd, "ONIOM link atom needs element and 1-based host: %s", gjf_trim(line));
                link_host = h1 - 1;
                if (ntok >= 8 && !gjf_num(tok[7], &link_scale))
                    return gjf_fail(rd, "bad ONIOM link scale: %s", tok[7]);
            }
        } else if (ntok == 5) {
            int frozen;
            if (!gjf_int(tok[1], &frozen) || (frozen != 0 && frozen != -1))
                return gjf_fail(rd, "unsupported coordinate fields: %s", gjf_trim(line));
            if (frozen && job->work == GJF_OPT)
                return gjf_fail(rd, "frozen atoms are not supported in Opt");
            coord_start = 2;
        } else if (ntok > 5) {
            return gjf_fail(rd, "expected an element and three coordinates: %s", gjf_trim(line));
        }
        double r[3];
        for (int k = 0; k < 3; k++)
            if (!gjf_num(tok[coord_start + k], &r[k]))
                return gjf_fail(rd, "bad coordinate: %s", tok[coord_start + k]);
        const int idx = job->natm;
        if (gjf_addat(rd, job, z, r))
            return -1;
        job->oniom_layer[idx] = layer;
        job->oniom_link_host[idx] = link_host;
        job->oniom_link_z[idx] = link_z;
        job->oniom_link_scale[idx] = link_scale;
    } while (gjf_line(rd, line) && !gjf_blank(line));
    return 0;
}

int gjf_check(gjf_job *job, char *err, size_t cap) {
    gjf_rd at = { "", err, cap }, *rd = &at;
    if (job->natm <= 0 || job->natm > GJF_MAXATM)
        return gjf_fail(rd, "no atoms in the molecule specification");
    int nelec = -job->charge;
    for (int a = 0; a < job->natm; a++)
        if (!job->ghost[a])
            nelec += job->z[a];
    const int unpaired = job->mult - 1;
    if (nelec < 1 || unpaired < 0 || unpaired > nelec || (nelec - unpaired) % 2)
        return gjf_fail(rd, "The combination of multiplicity %d and %5d electrons is impossible.", job->mult, nelec);
    if (unpaired && job->spin_flag == -1)
        return gjf_fail(rd, "restricted open-shell calculations require RO prefix (e.g. ROHF)");
    if (job->spin_flag == -2 && job->guess_mix)
        return gjf_fail(rd, "Guess=Mix cannot be combined with RO");
    job->rohf = job->spin_flag == -2 && unpaired;
    job->unres = !job->rohf && (unpaired || job->spin_flag > 0 || job->guess_mix);
    if (job->rohf && job->exc)
        return gjf_fail(rd, "excited states do not support restricted open-shell references");
    for (int a = 0; a < job->natm; a++)
        for (int b = 0; b < a; b++) {
            double r2 = 0.0;
            for (int k = 0; k < 3; k++) {
                const double d = job->xyz[3 * a + k] - job->xyz[3 * b + k];
                r2 += d * d;
            }
            if (r2 < MIN_DIST * MIN_DIST)
                return gjf_fail(rd, "small interatomic distance: atoms %d and %d", b + 1, a + 1);
        }
    return 0;
}
