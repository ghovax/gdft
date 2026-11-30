#include "gdft.h"
#include "test.h"
#include <string.h>
#include <unistd.h>

enum { NATM = 2,
    NAO = 4,
    NMO = 3,
    NSHELL = 2,
    NPRIM = 3,
    NQ = 2 };

static void *copy_of(const void *data, size_t bytes) {
    void *out = malloc(bytes);
    if (out)
        memcpy(out, data, bytes);
    return out;
}

/* an s shell and a d-free p shell on two atoms, with an optimizer state */
static gdft_ckpt sample_ckpt_make(void) {
    static const int32_t z[NATM] = { 1, 8 }, atom[NSHELL] = { 0, 1 }, l[NSHELL] = { 0, 1 }, np[NSHELL] = { 2, 1 };
    static const double xyz[3 * NATM] = { 0, 0, 0, 0, 0, 1.8 }, expn[NPRIM] = { 3.0, 0.5, 1.2 }, coeff[NPRIM] = { 1, 2, 3 };
    float mo[NAO * NMO], dens[NAO * NAO], eps[NMO] = { -1.0f, -0.5f, 0.3f }, hess[NQ * NQ] = { 1, 2, 3, 4 };
    for (int i = 0; i < NAO * NMO; i++)
        mo[i] = 0.1f * i;
    for (int i = 0; i < NAO; i++)
        for (int j = 0; j < NAO; j++)
            dens[i * NAO + j] = (float)(10 * (i < j ? i : j) + (i < j ? j : i));
    gdft_ckpt c = { .natm = NATM, .charge = 1, .mult = 1, .energy = -1.5, .nao = NAO, .nmo = NMO, .nshell = NSHELL, .nprim = NPRIM };
    snprintf(c.basis, sizeof(c.basis), "sto3g");
    snprintf(c.label, sizeof(c.label), "STO-3G");
    snprintf(c.method, sizeof(c.method), "RHF");
    snprintf(c.jobtype, sizeof(c.jobtype), "SP");
    snprintf(c.title, sizeof(c.title), "sample");
    c.z = copy_of(z, sizeof(z)), c.xyz = copy_of(xyz, sizeof(xyz));
    c.mo = copy_of(mo, sizeof(mo)), c.eps = copy_of(eps, sizeof(eps)), c.dens = copy_of(dens, sizeof(dens));
    c.sh_atom = copy_of(atom, sizeof(atom)), c.sh_l = copy_of(l, sizeof(l)), c.sh_nprim = copy_of(np, sizeof(np));
    c.expn = copy_of(expn, sizeof(expn)), c.coeffs = copy_of(coeff, sizeof(coeff));
    c.opt = (gdft_ckopt) { .nstep = 3, .nq = NQ, .internals = 0, .update = 1, .trust = 0.25f, .e_last = -1.4 };
    c.opt.hess = copy_of(hess, sizeof(hess)), c.opt.q_prev = copy_of(eps, NQ * sizeof(float));
    c.opt.g_prev = copy_of(eps + 1, NQ * sizeof(float)), c.opt.at = copy_of(xyz, sizeof(xyz));
    return c;
}

static long file_size(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp)
        return -1;
    fseek(fp, 0, SEEK_END);
    const long n = ftell(fp);
    fclose(fp);
    return n;
}

static void patch_file_byte(const char *path, long at, int delta) {
    FILE *fp = fopen(path, "r+b");
    if (!fp)
        return;
    fseek(fp, at, SEEK_SET);
    const int c = fgetc(fp);
    fseek(fp, at, SEEK_SET);
    fputc(c + delta, fp);
    fclose(fp);
}

static void checkpoint_round_trips(const char *path) {
    gdft_ckpt a = sample_ckpt_make(), b = { 0 };
    ASSERT_EQ(gdft_ckpt_save(&a, path), GDFT_CK_OK);
    ASSERT_EQ(gdft_ckpt_load(&b, path), GDFT_CK_OK);
    ASSERT_EQ(b.natm, NATM);
    ASSERT_EQ(b.charge, 1);
    ASSERT_EQ(b.nmo, NMO);
    ASSERT_NEAR(b.energy, -1.5, 0.0);
    ASSERT_TRUE(!strcmp(b.method, "RHF") && !strcmp(b.title, "sample"));
    ASSERT_TRUE(!memcmp(a.mo, b.mo, NAO * NMO * sizeof(float)));
    ASSERT_TRUE(!memcmp(a.dens, b.dens, NAO * NAO * sizeof(float)));
    ASSERT_TRUE(!memcmp(a.xyz, b.xyz, 3 * NATM * sizeof(double)));
    ASSERT_TRUE(!memcmp(a.expn, b.expn, NPRIM * sizeof(double)));
    ASSERT_EQ(b.opt.nstep, 3);
    ASSERT_NEAR(b.opt.trust, 0.25f, 0.0);
    ASSERT_TRUE(!memcmp(a.opt.hess, b.opt.hess, NQ * NQ * sizeof(float)));
    ASSERT_TRUE(b.grad == NULL && b.opt.ic == NULL);
    gdft_ckpt_free(&a), gdft_ckpt_free(&b);
}

static void damaged_files_fail(const char *path) {
    gdft_ckpt a = sample_ckpt_make(), b = { 0 };
    ASSERT_EQ(gdft_ckpt_save(&a, path), GDFT_CK_OK);
    const long size = file_size(path);
    patch_file_byte(path, size - 3, 1);
    ASSERT_EQ(gdft_ckpt_load(&b, path), GDFT_CK_ECORRUPT);
    ASSERT_EQ(b.natm, 0);
    gdft_ckpt_save(&a, path);
    ASSERT_EQ(truncate(path, size - 10), 0);
    ASSERT_EQ(gdft_ckpt_load(&b, path), GDFT_CK_ECORRUPT);
    gdft_ckpt_save(&a, path);
    patch_file_byte(path, 8, 1); /* version */
    ASSERT_EQ(gdft_ckpt_load(&b, path), GDFT_CK_EVERSION);
    gdft_ckpt_save(&a, path);
    patch_file_byte(path, 0, 1);
    ASSERT_EQ(gdft_ckpt_load(&b, path), GDFT_CK_EMAGIC);
    ASSERT_EQ(gdft_ckpt_load(&b, "/nonexistent/file.chk"), GDFT_CK_EOPEN);
    ASSERT_EQ(gdft_ckpt_save(&a, "/nonexistent/file.chk"), GDFT_CK_EWRITE);
    gdft_ckpt_free(&a);
}

static void fchk_layout_matches(const char *path) {
    gdft_ckpt a = sample_ckpt_make();
    ASSERT_EQ(gdft_fchk_save(&a, path), GDFT_CK_OK);
    FILE *fp = fopen(path, "r");
    ASSERT_TRUE(fp != NULL);
    char line[256], dens[256] = "";
    int found = 0, grab = 0;
    while (fp && fgets(line, sizeof(line), fp)) {
        if (grab)
            snprintf(dens, sizeof(dens), "%s", line), grab = 0;
        found += !strcmp(line, "Number of atoms                            I                2\n");
        found += !strncmp(line, "Alpha MO coefficients                      R   N=          12", 61);
        found += !strncmp(line, "SCF Energy                                 R     -1.500000000000000E+00", 70);
        if (!strncmp(line, "Total SCF Density", 17))
            grab = 1, found++;
    }
    if (fp)
        fclose(fp);
    ASSERT_EQ(found, 4);
    /* lower triangle by rows, five values of sixteen columns */
    ASSERT_EQ((int)strlen(dens), 81);
    a.nshell = 1;
    ASSERT_EQ(gdft_fchk_save(&a, path), GDFT_CK_ECORRUPT);
    a.nshell = NSHELL;
    gdft_ckpt_free(&a);
}

static void missing_parents_save(void) {
    char dir[] = "/tmp/gdft_ck_sub_XXXXXX";
    char cpath[256], fpath[256];
    gdft_ckpt a = sample_ckpt_make(), b = { 0 };
    FILE *fp;
    ASSERT_TRUE(mkdtemp(dir) != NULL);
    snprintf(cpath, sizeof(cpath), "%s/a/b/c.chk", dir);
    snprintf(fpath, sizeof(fpath), "%s/a/b/c.fchk", dir);
    ASSERT_EQ(gdft_ckpt_save(&a, cpath), GDFT_CK_OK);
    ASSERT_EQ(gdft_ckpt_load(&b, cpath), GDFT_CK_OK);
    ASSERT_EQ(b.natm, NATM);
    ASSERT_NEAR(b.energy, -1.5, 0.0);
    gdft_ckpt_free(&b);
    ASSERT_EQ(gdft_fchk_save(&a, fpath), GDFT_CK_OK);
    ASSERT_TRUE((fp = fopen(fpath, "r")) != NULL);
    if (fp)
        fclose(fp);
    gdft_ckpt_free(&a);
    remove(fpath), remove(cpath);
    snprintf(cpath, sizeof(cpath), "%s/a/b", dir);
    rmdir(cpath), snprintf(cpath, sizeof(cpath), "%s/a", dir);
    rmdir(cpath), rmdir(dir);
}

int main(void) {
    char path[] = "/tmp/gdft_ck_XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0)
        return EXIT_FAILURE;
    close(fd);
    checkpoint_round_trips(path);
    missing_parents_save();
    damaged_files_fail(path);
    fchk_layout_matches(path);
    remove(path);
    return _gdft_nfail ? EXIT_FAILURE : EXIT_SUCCESS;
}
