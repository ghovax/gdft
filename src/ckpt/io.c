/* Binary checkpoint: a header with length and checksum, then tagged arrays. */
#include "../../include/gdft/gdft_ckpt.h"
#include "../../include/gdft/gdft_trc.h"
#include "mkdirp.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static const char MAGIC[8] = { 'G', 'D', 'F', 'T', 'C', 'K', 'P', 'T' };
static const uint32_t BYTE_ORDER_MARK = 0x01020304u;
enum { TAG_LEN = 8,
    NFIELD = 24,
    MAX_ATOMS = 1 << 20,
    MAX_AO = 1 << 17,
    MAX_XYZ = 1 << 22 };

typedef struct {
    char magic[8];
    uint32_t version, order;
    uint64_t len, sum;
} head_t;

typedef struct {
    char tag[TAG_LEN];
    uint64_t bytes;
} rec_t;

/* one array of the checkpoint: where it lives, its size in bytes and whether a complete file must hold it */
typedef struct {
    const char *tag;
    void **ptr; /* null for a fixed field */
    void *fixed;
    size_t bytes;
    int required;
} field_t;

/* fixed fields first: the sizes of the arrays follow from them */
static int list_fixed(gdft_ckpt *c, field_t *f) {
    int n = 0;
#define FIXED(tag, x) f[n++] = (field_t) { tag, NULL, &(x), sizeof(x), 1 }
    FIXED("natm", c->natm);
    FIXED("charge", c->charge);
    FIXED("mult", c->mult);
    FIXED("basis", c->basis);
    FIXED("label", c->label);
    FIXED("method", c->method);
    FIXED("jobtype", c->jobtype);
    FIXED("title", c->title);
    FIXED("energy", c->energy);
    FIXED("nao", c->nao);
    FIXED("nmo", c->nmo);
    FIXED("nshell", c->nshell);
    FIXED("nprim", c->nprim);
    FIXED("ostep", c->opt.nstep);
    FIXED("oconv", c->opt.converged);
    FIXED("onq", c->opt.nq);
    FIXED("ointern", c->opt.internals);
    FIXED("oupdate", c->opt.update);
    FIXED("oclamp", c->opt.clamped);
    FIXED("oicsize", c->opt.icsize);
    FIXED("otrust", c->opt.trust);
    FIXED("opred", c->opt.pred);
    FIXED("ofmax", c->opt.fmax);
    FIXED("oelast", c->opt.e_last);
#undef FIXED
    return n;
}

static int list_arrays(gdft_ckpt *c, field_t *f) {
    const size_t natm = (size_t)c->natm, nao = (size_t)c->nao, nmo = (size_t)c->nmo, nq = (size_t)c->opt.nq;
    const size_t nsh = (size_t)c->nshell, npr = (size_t)c->nprim;
    int n = 0;
#define ARRAY(tag, x, count, need) f[n++] = (field_t) { tag, (void **)&(x), NULL, (size_t)(count) * sizeof(*(x)), need }
    ARRAY("z", c->z, natm, 1);
    ARRAY("ncore", c->ncore, natm, 0);
    ARRAY("cartd", c->cartd, 1, 0);
    ARRAY("xyz", c->xyz, 3 * natm, 1);
    ARRAY("mo", c->mo, nao * nmo, 1);
    ARRAY("eps", c->eps, nmo, 1);
    ARRAY("dens", c->dens, nao * nao, 1);
    ARRAY("mob", c->mo_b, nao * nmo, 0);
    ARRAY("epsb", c->eps_b, nmo, 0);
    ARRAY("sdens", c->spin_dens, nao * nao, 0);
    ARRAY("grad", c->grad, 3 * natm, 0);
    ARRAY("shatom", c->sh_atom, nsh, 1);
    ARRAY("shl", c->sh_l, nsh, 1);
    ARRAY("shnprim", c->sh_nprim, nsh, 1);
    ARRAY("exps", c->expn, npr, 1);
    ARRAY("coeffs", c->coeffs, npr, 1);
    ARRAY("ohess", c->opt.hess, nq * nq, 1);
    ARRAY("oqprev", c->opt.q_prev, nq, 1);
    ARRAY("ogprev", c->opt.g_prev, nq, 1);
    ARRAY("oat", c->opt.at, nq ? 3 * natm : 0, 1);
#undef ARRAY
    f[n++] = (field_t) { "oic", &c->opt.ic, NULL, c->opt.internals ? nq * (size_t)c->opt.icsize : 0, 1 };
    return n;
}

static uint64_t checksum_bytes(const unsigned char *p, size_t n) {
    uint64_t h = 1469598103934665603ull; /* FNV-1a */
    for (size_t i = 0; i < n; i++)
        h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

void gdft_ckopt_free(gdft_ckopt *o) {
    free(o->hess), free(o->q_prev), free(o->g_prev), free(o->ic), free(o->at);
    memset(o, 0, sizeof(*o));
}

void gdft_ckpt_free(gdft_ckpt *c) {
    free(c->z), free(c->ncore), free(c->cartd), free(c->xyz), free(c->mo), free(c->eps), free(c->dens), free(c->grad);
    free(c->mo_b), free(c->eps_b), free(c->spin_dens);
    free(c->sh_atom), free(c->sh_l), free(c->sh_nprim), free(c->expn), free(c->coeffs);
    gdft_ckopt_free(&c->opt);
    memset(c, 0, sizeof(*c));
}

const char *gdft_ckpt_strerror(int code) {
    static const char *const TEXT[] = { "no error", "cannot open the file", "not a gdft checkpoint",
        "unsupported checkpoint version or byte order", "corrupt or truncated checkpoint",
        "cannot write the file", "out of memory" };
    return code >= 0 && code <= GDFT_CK_ENOMEM ? TEXT[code] : "unknown error";
}

static unsigned char *put_record(unsigned char *at, const char *tag, const void *data, size_t bytes) {
    rec_t r = { { 0 }, bytes };
    memcpy(r.tag, tag, strlen(tag));
    memcpy(at, &r, sizeof(r));
    memcpy(at + sizeof(r), data, bytes);
    return at + sizeof(r) + bytes;
}

static int write_atomic(const char *path, const head_t *h, const unsigned char *body) {
    const size_t cap = strlen(path) + 32;
    char *tmp = malloc(cap);
    if (!tmp)
        return GDFT_CK_ENOMEM;
    ckpt_mkdirp(path);
    snprintf(tmp, cap, "%s.tmp%ld", path, (long)getpid());
    FILE *fp = fopen(tmp, "wb");
    int bad = !fp;
    if (fp) {
        bad = fwrite(h, sizeof(*h), 1, fp) != 1 || fwrite(body, 1, h->len, fp) != h->len;
        bad |= fclose(fp) != 0;
        bad = bad || rename(tmp, path) != 0;
        if (bad)
            remove(tmp);
    }
    free(tmp);
    return bad ? GDFT_CK_EWRITE : GDFT_CK_OK;
}

int gdft_ckpt_save(const gdft_ckpt *ck, const char *path) {
    GDFT_SPAN_FN("ckpt");
    gdft_ckpt *c = (gdft_ckpt *)ck; /* the field lists are shared with the loader and only read here */
    field_t f[2 * NFIELD];
    int n = list_fixed(c, f);
    n += list_arrays(c, f + n);
    size_t len = 0;
    for (int i = 0; i < n; i++) {
        const void *data = f[i].ptr ? *f[i].ptr : f[i].fixed;
        if (data && f[i].bytes)
            len += sizeof(rec_t) + f[i].bytes;
    }
    unsigned char *body = malloc(len), *at = body;
    if (!body)
        return GDFT_CK_ENOMEM;
    for (int i = 0; i < n; i++) {
        const void *data = f[i].ptr ? *f[i].ptr : f[i].fixed;
        if (data && f[i].bytes)
            at = put_record(at, f[i].tag, data, f[i].bytes);
    }
    head_t h = { .version = GDFT_CK_VERSION, .order = BYTE_ORDER_MARK, .len = len, .sum = checksum_bytes(body, len) };
    memcpy(h.magic, MAGIC, sizeof(MAGIC));
    GDFT_SPAN_N("bytes", len);
    const int status = write_atomic(path, &h, body);
    free(body);
    return status;
}

/* payload of the record named tag, null when the file has none */
static const unsigned char *find_record(const unsigned char *body, size_t len, const char *tag, size_t *bytes) {
    char key[TAG_LEN] = { 0 };
    memcpy(key, tag, strlen(tag));
    for (size_t at = 0; at + sizeof(rec_t) <= len;) {
        rec_t r;
        memcpy(&r, body + at, sizeof(r));
        at += sizeof(r);
        if (r.bytes > len - at)
            return NULL;
        if (!memcmp(r.tag, key, TAG_LEN))
            return *bytes = r.bytes, body + at;
        at += r.bytes;
    }
    return NULL;
}

static int read_fields(gdft_ckpt *c, const unsigned char *body, size_t len) {
    field_t f[NFIELD];
    int n = list_fixed(c, f);
    for (int i = 0; i < n; i++) {
        size_t bytes = 0;
        const unsigned char *p = find_record(body, len, f[i].tag, &bytes);
        if (!p || bytes != f[i].bytes)
            return GDFT_CK_ECORRUPT;
        memcpy(f[i].fixed, p, bytes);
    }
    if (c->natm <= 0 || c->natm > MAX_ATOMS || c->nao < 0 || c->nao > MAX_AO || c->nmo < 0 || c->nmo > c->nao || c->nshell < 0 || c->nshell > MAX_AO || c->nprim < 0 || c->nprim > MAX_XYZ || c->opt.nq < 0 || c->opt.nq > MAX_XYZ || c->opt.icsize < 0 || c->opt.icsize > 1024)
        return GDFT_CK_ECORRUPT;
    c->basis[GDFT_CK_NAME - 1] = c->label[GDFT_CK_NAME - 1] = c->method[GDFT_CK_NAME - 1] = '\0';
    c->jobtype[GDFT_CK_NAME - 1] = c->title[GDFT_CK_TITLE - 1] = '\0';
    n = list_arrays(c, f);
    for (int i = 0; i < n; i++) {
        size_t bytes = 0;
        const unsigned char *p = find_record(body, len, f[i].tag, &bytes);
        if (!p) {
            if (f[i].required && f[i].bytes)
                return GDFT_CK_ECORRUPT;
            continue;
        }
        if (bytes != f[i].bytes)
            return GDFT_CK_ECORRUPT;
        *f[i].ptr = malloc(bytes);
        if (!*f[i].ptr)
            return GDFT_CK_ENOMEM;
        memcpy(*f[i].ptr, p, bytes);
    }
    return GDFT_CK_OK;
}

int gdft_ckpt_load(gdft_ckpt *ck, const char *path) {
    GDFT_SPAN_FN("ckpt");
    gdft_ckpt_free(ck);
    FILE *fp = fopen(path, "rb");
    if (!fp)
        return GDFT_CK_EOPEN;
    head_t h;
    int status = GDFT_CK_OK;
    unsigned char *body = NULL;
    if (fread(&h, sizeof(h), 1, fp) != 1 || memcmp(h.magic, MAGIC, sizeof(MAGIC)))
        status = GDFT_CK_EMAGIC;
    else if (h.version != GDFT_CK_VERSION || h.order != BYTE_ORDER_MARK)
        status = GDFT_CK_EVERSION;
    else {
        long end = -1;
        if (!fseek(fp, 0, SEEK_END))
            end = ftell(fp);
        if (end < 0 || (uint64_t)end - sizeof(h) != h.len || fseek(fp, (long)sizeof(h), SEEK_SET))
            status = GDFT_CK_ECORRUPT;
        else if (!(body = malloc(h.len ? h.len : 1)))
            status = GDFT_CK_ENOMEM;
        else if (fread(body, 1, h.len, fp) != h.len || checksum_bytes(body, h.len) != h.sum)
            status = GDFT_CK_ECORRUPT;
        else
            status = read_fields(ck, body, h.len);
    }
    free(body);
    fclose(fp);
    if (status)
        gdft_ckpt_free(ck);
    return status;
}
