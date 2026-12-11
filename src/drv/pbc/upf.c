/* Zero-dependency in-memory UPF v2 and PAW-XML pseudopotential parser (Hartree atomic units). */
#include "pw.h"
#include "gdft/gdft_trc.h"
#include <ctype.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double _UPF_RY_TO_HA = 0.5;
enum {
    _UPF_MAX_MESH = 100000,
    _UPF_MAX_PROJ = 64,
    _UPF_MAX_L = 8
};

static int upf_sym_z(const char *sym) {
    static const char *const tbl[] = {
        "",   "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne",
        "Na", "Mg", "Al", "Si", "P",  "S",  "Cl", "Ar", "K",  "Ca", "Sc",
        "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
        "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc",
        "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I",  "Xe",
        "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
        "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",  "Re", "Os",
        "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn"
    };
    char clean[8];
    int n = 0;
    for (int i = 0; sym && sym[i] && n < 7; i++) {
        if (isalpha((unsigned char)sym[i])) clean[n++] = sym[i];
    }
    clean[n] = '\0';
    if (n == 0) return 0;
    clean[0] = (char)toupper((unsigned char)clean[0]);
    for (int i = 1; i < n; i++) clean[i] = (char)tolower((unsigned char)clean[i]);
    const int ntbl = (int)(sizeof(tbl) / sizeof(tbl[0]));
    for (int z = 1; z < ntbl; z++) {
        if (strcmp(clean, tbl[z]) == 0) return z;
    }
    return 0;
}

static const char *upf_find_substr(const char *hay, const char *end, const char *needle) {
    const size_t nlen = strlen(needle);
    if (nlen == 0 || !hay || hay >= end) return NULL;
    for (const char *p = hay; p + nlen <= end; p++) {
        if (p[0] == needle[0] && memcmp(p, needle, nlen) == 0) return p;
    }
    return NULL;
}

static int upf_find_tag(const char *start, const char *end, const char *tag,
    const char **attr_s, const char **attr_e, const char **body_s, const char **body_e,
    const char **after_out) {
    const size_t tlen = strlen(tag);
    const char *p = start;
    while (p < end) {
        p = upf_find_substr(p, end, "<");
        if (!p || p + 1 + tlen >= end) return 0;
        p++;
        if (memcmp(p, tag, tlen) == 0) {
            const char c = p[tlen];
            if (c == '>' || c == '/' || isspace((unsigned char)c)) {
                const char *as = p + tlen;
                const char *gt = upf_find_substr(as, end, ">");
                if (!gt) return 0;
                if (attr_s) *attr_s = as;
                if (attr_e) *attr_e = gt;
                if (gt > as && gt[-1] == '/') {
                    if (body_s) *body_s = gt;
                    if (body_e) *body_e = gt;
                    if (after_out) *after_out = gt + 1;
                    return 1;
                }
                const char *bs = gt + 1;
                char close_tag[96];
                if (tlen + 4 >= sizeof(close_tag)) return 0;
                close_tag[0] = '<';
                close_tag[1] = '/';
                memcpy(close_tag + 2, tag, tlen);
                close_tag[2 + tlen] = '>';
                close_tag[3 + tlen] = '\0';
                const char *be = upf_find_substr(bs, end, close_tag);
                if (!be) return 0;
                if (body_s) *body_s = bs;
                if (body_e) *body_e = be;
                if (after_out) *after_out = be + tlen + 3;
                return 1;
            }
        }
    }
    return 0;
}

static int upf_parse_attr(const char *as, const char *ae, const char *name, char *dst, size_t dst_cap) {
    const size_t nlen = strlen(name);
    const char *p = as;
    while (p < ae) {
        while (p < ae && (isspace((unsigned char)*p) || *p == '/')) p++;
        if (p >= ae) break;
        const char *ks = p;
        while (p < ae && *p != '=' && !isspace((unsigned char)*p) && *p != '/' && *p != '>') p++;
        const char *ke = p;
        while (p < ae && isspace((unsigned char)*p)) p++;
        if (p >= ae || *p != '=') {
            while (p < ae && !isspace((unsigned char)*p)) p++;
            continue;
        }
        p++;
        while (p < ae && isspace((unsigned char)*p)) p++;
        if (p >= ae) break;
        char q = (*p == '"' || *p == '\'') ? *p++ : '\0';
        const char *vs = p;
        if (q) {
            while (p < ae && *p != q) p++;
        } else {
            while (p < ae && !isspace((unsigned char)*p) && *p != '/' && *p != '>') p++;
        }
        const char *ve = p;
        if (q && p < ae && *p == q) p++;
        if ((size_t)(ke - ks) == nlen && memcmp(ks, name, nlen) == 0) {
            while (vs < ve && isspace((unsigned char)*vs)) vs++;
            while (ve > vs && isspace((unsigned char)ve[-1])) ve--;
            size_t len = (size_t)(ve - vs);
            if (len >= dst_cap) len = dst_cap - 1;
            memcpy(dst, vs, len);
            dst[len] = '\0';
            return 1;
        }
    }
    return 0;
}

static int upf_parse_floats(const char *bs, const char *be, double *dst, int cap) {
    int cnt = 0;
    const char *p = bs;
    while (p < be && cnt < cap) {
        while (p < be && (isspace((unsigned char)*p) || *p == ',')) p++;
        if (p >= be) break;
        char num[64];
        int k = 0;
        while (p < be && !isspace((unsigned char)*p) && *p != ',' && k < 63) {
            char c = *p++;
            if (c == 'D' || c == 'd') c = 'e';
            num[k++] = c;
        }
        num[k] = '\0';
        if (k == 0) break;
        char *ep = NULL;
        const double v = strtod(num, &ep);
        if (ep == num) return -1;
        dst[cnt++] = v;
    }
    return cnt;
}

static void upf_compute_rab(int n, const double *r, double *rab) {
    if (n <= 0) return;
    if (n == 1) {
        rab[0] = 0.0;
        return;
    }
    rab[0] = r[1] - r[0];
    for (int i = 1; i < n - 1; i++) rab[i] = 0.5 * (r[i + 1] - r[i - 1]);
    rab[n - 1] = r[n - 1] - r[n - 2];
}

static int upf_parse_nonlocal(const char *nl_s, const char *nl_e, gdft_upf_t *out) {
    const int nproj = out->nproj;
    const int nmesh = out->nmesh;
    if (nproj == 0) return 0;
    if (nproj < 0 || nproj > _UPF_MAX_PROJ || nmesh <= 1 || nmesh > _UPF_MAX_MESH) return -1;
    out->proj_l = calloc((size_t)nproj, sizeof(int));
    out->proj_rcut_idx = calloc((size_t)nproj, sizeof(int));
    out->beta = calloc((size_t)nproj * (size_t)nmesh, sizeof(double));
    out->dij = calloc((size_t)nproj * (size_t)nproj, sizeof(double));
    if (!out->proj_l || !out->proj_rcut_idx || !out->beta || !out->dij) return -1;

    int found = 0;
    const char *p = nl_s;
    while (p < nl_e && found < nproj) {
        const char *ts = upf_find_substr(p, nl_e, "<PP_BETA.");
        if (!ts) break;
        const char *name_s = ts + 1;
        const char *name_e = name_s;
        while (name_e < nl_e && !isspace((unsigned char)*name_e) && *name_e != '>') name_e++;
        char tag[64];
        size_t tlen = (size_t)(name_e - name_s);
        if (tlen >= sizeof(tag)) return -1;
        memcpy(tag, name_s, tlen);
        tag[tlen] = '\0';
        const char *as = NULL, *ae = NULL, *bs = NULL, *be = NULL, *after = NULL;
        if (!upf_find_tag(ts, nl_e, tag, &as, &ae, &bs, &be, &after)) return -1;
        char val[64];
        int idx = found;
        if (upf_parse_attr(as, ae, "index", val, sizeof(val))) {
            int iv = atoi(val) - 1;
            if (iv >= 0 && iv < nproj) idx = iv;
        }
        int lval = 0;
        if (upf_parse_attr(as, ae, "angular_momentum", val, sizeof(val))) lval = atoi(val);
        if (lval < 0 || lval > _UPF_MAX_L) return -1;
        int cut = nmesh;
        if (upf_parse_attr(as, ae, "cutoff_radius_index", val, sizeof(val))) {
            int cv = atoi(val);
            if (cv > 0 && cv <= nmesh) cut = cv;
        }
        out->proj_l[idx] = lval;
        out->proj_rcut_idx[idx] = cut;
        if (lval > out->l_max) out->l_max = lval;
        const int nread = upf_parse_floats(bs, be, out->beta + (size_t)idx * (size_t)nmesh, nmesh);
        if (nread <= 0) return -1;
        if (nread < cut) out->proj_rcut_idx[idx] = nread;
        found++;
        p = after;
    }
    if (found != nproj) return -1;

    const char *ds = NULL, *de = NULL;
    if (upf_find_tag(nl_s, nl_e, "PP_DIJ", NULL, NULL, &ds, &de, NULL)) {
        const int nd = upf_parse_floats(ds, de, out->dij, nproj * nproj);
        if (nd != nproj * nproj) return -1;
        for (int i = 0; i < nproj * nproj; i++) out->dij[i] *= _UPF_RY_TO_HA;
    }
    return 0;
}

static int upf_parse_xml(const char *buf, const char *end, gdft_upf_t *out) {
    const char *as = NULL, *ae = NULL, *bs = NULL, *be = NULL;
    if (!upf_find_tag(buf, end, "PP_HEADER", &as, &ae, &bs, &be, NULL)) return -1;
    char val[64];
    if (upf_parse_attr(as, ae, "element", val, sizeof(val))) {
        strncpy(out->symbol, val, sizeof(out->symbol) - 1);
        out->symbol[sizeof(out->symbol) - 1] = '\0';
        out->z = upf_sym_z(out->symbol);
    }
    if (upf_parse_attr(as, ae, "z_valence", val, sizeof(val))) out->z_valence = strtod(val, NULL);
    if (upf_parse_attr(as, ae, "l_max", val, sizeof(val))) out->l_max = atoi(val);
    if (upf_parse_attr(as, ae, "mesh_size", val, sizeof(val))) out->nmesh = atoi(val);
    if (upf_parse_attr(as, ae, "number_of_proj", val, sizeof(val))) out->nproj = atoi(val);
    if (upf_parse_attr(as, ae, "is_paw", val, sizeof(val)))
        out->is_paw = (val[0] == 'T' || val[0] == 't' || val[0] == '1') ? 1 : 0;
    if (upf_parse_attr(as, ae, "is_ultrasoft", val, sizeof(val)))
        out->is_ultrasoft = (val[0] == 'T' || val[0] == 't' || val[0] == '1') ? 1 : 0;
    if (out->nmesh <= 1 || out->nmesh > _UPF_MAX_MESH || out->nproj < 0 || out->nproj > _UPF_MAX_PROJ || out->l_max < 0 || out->l_max > _UPF_MAX_L || out->z_valence <= 0.0) return -1;

    out->r = calloc((size_t)out->nmesh, sizeof(double));
    out->rab = calloc((size_t)out->nmesh, sizeof(double));
    out->v_loc = calloc((size_t)out->nmesh, sizeof(double));
    if (!out->r || !out->rab || !out->v_loc) return -1;

    const char *ms = NULL, *me = NULL;
    if (!upf_find_tag(buf, end, "PP_MESH", NULL, NULL, &ms, &me, NULL)) {
        ms = buf;
        me = end;
    }
    const char *rs = NULL, *re = NULL;
    if (!upf_find_tag(ms, me, "PP_R", NULL, NULL, &rs, &re, NULL)) return -1;
    if (upf_parse_floats(rs, re, out->r, out->nmesh) != out->nmesh) return -1;
    if (upf_find_tag(ms, me, "PP_RAB", NULL, NULL, &rs, &re, NULL)) {
        if (upf_parse_floats(rs, re, out->rab, out->nmesh) != out->nmesh) return -1;
    } else {
        upf_compute_rab(out->nmesh, out->r, out->rab);
    }

    if (!upf_find_tag(buf, end, "PP_LOCAL", NULL, NULL, &rs, &re, NULL)) return -1;
    if (upf_parse_floats(rs, re, out->v_loc, out->nmesh) != out->nmesh) return -1;
    for (int i = 0; i < out->nmesh; i++) out->v_loc[i] *= _UPF_RY_TO_HA;

    if (out->nproj > 0) {
        const char *nls = NULL, *nle = NULL;
        if (!upf_find_tag(buf, end, "PP_NONLOCAL", NULL, NULL, &nls, &nle, NULL)) return -1;
        if (upf_parse_nonlocal(nls, nle, out) != 0) return -1;
    }

    if (upf_find_tag(buf, end, "PP_RHOATOM", NULL, NULL, &rs, &re, NULL)) {
        out->rho_atom = calloc((size_t)out->nmesh, sizeof(double));
        if (!out->rho_atom) return -1;
        if (upf_parse_floats(rs, re, out->rho_atom, out->nmesh) != out->nmesh) return -1;
    }
    return 0;
}

static int upf_parse_paw_grid(const char *buf, const char *end, gdft_upf_t *out) {
    const char *as = NULL, *ae = NULL, *bs = NULL, *be = NULL;
    if (!upf_find_tag(buf, end, "radial_grid", &as, &ae, &bs, &be, NULL)) return -1;
    char eq[64] = { 0 }, val[64] = { 0 };
    int istart = 0, iend = 0;
    if (upf_parse_attr(as, ae, "istart", val, sizeof(val))) istart = atoi(val);
    if (upf_parse_attr(as, ae, "iend", val, sizeof(val))) iend = atoi(val);
    if (iend <= istart || (int64_t)iend - (int64_t)istart + 1 > _UPF_MAX_MESH) return -1;
    out->nmesh = iend - istart + 1;
    out->r = calloc((size_t)out->nmesh, sizeof(double));
    out->rab = calloc((size_t)out->nmesh, sizeof(double));
    if (!out->r || !out->rab) return -1;

    if (upf_parse_attr(as, ae, "eq", eq, sizeof(eq))) {
        double a = 0.0, d = 0.0, n_param = (double)out->nmesh;
        if (upf_parse_attr(as, ae, "a", val, sizeof(val))) a = strtod(val, NULL);
        if (upf_parse_attr(as, ae, "d", val, sizeof(val))) d = strtod(val, NULL);
        if (upf_parse_attr(as, ae, "n", val, sizeof(val))) n_param = strtod(val, NULL);
        if (strstr(eq, "exp") != NULL) {
            for (int k = 0; k < out->nmesh; k++) {
                const double idx = (double)(istart + k);
                out->r[k] = a * (exp(d * idx) - 1.0);
                out->rab[k] = a * d * exp(d * idx);
            }
            return 0;
        }
        if (strstr(eq, "n-i") != NULL || strstr(eq, "n - i") != NULL) {
            for (int k = 0; k < out->nmesh; k++) {
                const double idx = (double)(istart + k);
                const double den = n_param - idx;
                out->r[k] = (den > 1.0e-12) ? (a * idx / den) : (a * idx);
                out->rab[k] = (den > 1.0e-12) ? (a * n_param / (den * den)) : a;
            }
            return 0;
        }
        if (strstr(eq, "a*i") != NULL || strstr(eq, "d*i") != NULL) {
            const double step = (a > 0.0) ? a : d;
            for (int k = 0; k < out->nmesh; k++) {
                out->r[k] = step * (double)(istart + k);
                out->rab[k] = step;
            }
            return 0;
        }
    }
    const char *vs = NULL, *ve = NULL;
    if (upf_find_tag(bs, be, "values", NULL, NULL, &vs, &ve, NULL)) {
        if (upf_parse_floats(vs, ve, out->r, out->nmesh) != out->nmesh) return -1;
        upf_compute_rab(out->nmesh, out->r, out->rab);
        return 0;
    }
    return -1;
}

static int upf_parse_paw_xml(const char *buf, const char *end, gdft_upf_t *out) {
    out->is_paw = 1;
    const char *as = NULL, *ae = NULL, *bs = NULL, *be = NULL;
    if (!upf_find_tag(buf, end, "atom", &as, &ae, NULL, NULL, NULL)) return -1;
    char val[64];
    if (upf_parse_attr(as, ae, "symbol", val, sizeof(val))) {
        strncpy(out->symbol, val, sizeof(out->symbol) - 1);
        out->symbol[sizeof(out->symbol) - 1] = '\0';
        out->z = upf_sym_z(out->symbol);
    }
    if (upf_parse_attr(as, ae, "Z", val, sizeof(val)) && out->z == 0) out->z = atoi(val);
    if (upf_parse_attr(as, ae, "valence", val, sizeof(val))) out->z_valence = strtod(val, NULL);
    if (out->z_valence <= 0.0) return -1;
    if (upf_parse_paw_grid(buf, end, out) != 0) return -1;

    out->v_loc = calloc((size_t)out->nmesh, sizeof(double));
    if (!out->v_loc) return -1;
    if (upf_find_tag(buf, end, "zero_potential", NULL, NULL, &bs, &be, NULL)) {
        const int nread = upf_parse_floats(bs, be, out->v_loc, out->nmesh);
        if (nread <= 0) return -1;
    }

    int nstates = 0;
    const char *vs_s = NULL, *vs_e = NULL;
    if (upf_find_tag(buf, end, "valence_states", NULL, NULL, &vs_s, &vs_e, NULL)) {
        const char *p = vs_s;
        while (p < vs_e) {
            const char *sas = NULL, *sae = NULL, *after = NULL;
            if (!upf_find_tag(p, vs_e, "state", &sas, &sae, NULL, NULL, &after)) break;
            if (upf_parse_attr(sas, sae, "id", val, sizeof(val))) nstates++;
            p = after;
        }
    }

    if (nstates > 0) {
        char (*state_ids)[32] = calloc((size_t)nstates, sizeof(*state_ids));
        int *state_l = calloc((size_t)nstates, sizeof(int));
        if (!state_ids || !state_l) {
            free(state_ids);
            free(state_l);
            return -1;
        }
        int si = 0;
        const char *p = vs_s;
        while (p < vs_e && si < nstates) {
            const char *sas = NULL, *sae = NULL, *after = NULL;
            if (!upf_find_tag(p, vs_e, "state", &sas, &sae, NULL, NULL, &after)) break;
            if (upf_parse_attr(sas, sae, "id", state_ids[si], sizeof(state_ids[0]))) {
                state_l[si] = upf_parse_attr(sas, sae, "l", val, sizeof(val)) ? atoi(val) : 0;
                if (state_l[si] > out->l_max) out->l_max = state_l[si];
                si++;
            }
            p = after;
        }
        nstates = si;

        out->nproj = nstates;
        out->proj_l = calloc((size_t)nstates, sizeof(int));
        out->proj_rcut_idx = calloc((size_t)nstates, sizeof(int));
        out->beta = calloc((size_t)nstates * (size_t)out->nmesh, sizeof(double));
        out->dij = calloc((size_t)nstates * (size_t)nstates, sizeof(double));
        if (!out->proj_l || !out->proj_rcut_idx || !out->beta || !out->dij) {
            free(state_ids);
            free(state_l);
            return -1;
        }
        for (int i = 0; i < nstates; i++) {
            out->proj_l[i] = state_l[i];
            out->proj_rcut_idx[i] = out->nmesh;
        }
        p = buf;
        while (p < end) {
            const char *pas = NULL, *pae = NULL, *pbs = NULL, *pbe = NULL, *after = NULL;
            if (!upf_find_tag(p, end, "projector_function", &pas, &pae, &pbs, &pbe, &after)) break;
            if (upf_parse_attr(pas, pae, "state", val, sizeof(val))) {
                int idx = -1;
                for (int i = 0; i < nstates; i++) {
                    if (strcmp(state_ids[i], val) == 0) { idx = i; break; }
                }
                if (idx >= 0) {
                    double *dst = out->beta + (size_t)idx * (size_t)out->nmesh;
                    const int nr = upf_parse_floats(pbs, pbe, dst, out->nmesh);
                    if (nr > 0) {
                        /* PAW-XML projector_function is p_i(r); convert to r*p_i(r) matching UPF beta */
                        for (int k = 0; k < nr; k++) dst[k] *= out->r[k];
                        out->proj_rcut_idx[idx] = nr;
                    }
                }
            }
            p = after;
        }
        free(state_ids);
        free(state_l);
        if (upf_find_tag(buf, end, "kinetic_energy_differences", NULL, NULL, &bs, &be, NULL)) {
            const int nd = upf_parse_floats(bs, be, out->dij, nstates * nstates);
            if (nd != nstates * nstates) return -1;
        }
    }
    return 0;
}

int gdft_upf_parse_buf(const char *buf, size_t len, gdft_upf_t *out) {
    GDFT_SPAN_STAGE(sp, "pw", "upf_parse");
    if (!buf || !out) return -1;
    memset(out, 0, sizeof(*out));
    if (len == 0) len = strlen(buf);
    const char *end = buf + len;
    int rc = -1;
    if (upf_find_substr(buf, end, "<paw_setup") != NULL) {
        rc = upf_parse_paw_xml(buf, end, out);
    } else if (upf_find_substr(buf, end, "<UPF") != NULL || upf_find_substr(buf, end, "<PP_HEADER") != NULL) {
        rc = upf_parse_xml(buf, end, out);
    }
    if (rc != 0) gdft_upf_free(out);
    return rc;
}

void gdft_upf_free(gdft_upf_t *upf) {
    if (!upf) return;
    free(upf->r);
    free(upf->rab);
    free(upf->v_loc);
    free(upf->rho_atom);
    free(upf->proj_l);
    free(upf->proj_rcut_idx);
    free(upf->beta);
    free(upf->dij);
    memset(upf, 0, sizeof(*upf));
}
