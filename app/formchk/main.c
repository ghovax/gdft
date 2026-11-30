/* formchk: converts a gdft checkpoint into a Gaussian formatted checkpoint.
 * Usage: formchk job.chk [job.fchk] */
#include "gdft.h"
#include <stdio.h>
#include <string.h>
#include <unistd.h>

enum { PATH_CAP = 4096 };

/* path with its extension replaced by ext */
static void swap_ext(const char *path, const char *ext, char *out, size_t cap) {
    const char *slash = strrchr(path, '/'), *dot = strrchr(path, '.');
    const int stem = dot && (!slash || dot > slash + 1) ? (int)(dot - path) : (int)strlen(path);
    snprintf(out, cap, "%.*s%s", stem, path, ext);
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3 || argv[1][0] == '-') {
        fprintf(stderr, "usage: formchk input.chk [output.fchk]\n");
        return 2;
    }
    char ipath[PATH_CAP], opath[PATH_CAP];
    snprintf(ipath, sizeof(ipath), "%s", argv[1]);
    if (access(ipath, F_OK))
        snprintf(ipath, sizeof(ipath), "%s.chk", argv[1]);
    if (argc > 2)
        snprintf(opath, sizeof(opath), "%s", argv[2]);
    else
        swap_ext(ipath, ".fchk", opath, sizeof(opath));
    gdft_ckpt ck = { 0 };
    int status = strcmp(ipath, opath) ? gdft_ckpt_load(&ck, ipath) : GDFT_CK_EWRITE;
    if (!status)
        status = gdft_fchk_save(&ck, opath);
    if (status)
        fprintf(stderr, "formchk: %s: %s\n", argv[1], gdft_ckpt_strerror(status));
    gdft_ckpt_free(&ck);
    return status ? 1 : 0;
}
