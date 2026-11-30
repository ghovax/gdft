/* Make the parent folders of a file path, so a checkpoint or formatted checkpoint in a fresh folder
 * (or the browser MEMFS) saves instead of failing with a file error. Unwritable parents stay an error
 * of the later open, so callers keep their diagnostics. */
#ifndef GDFT_CKPT_MKDIRP_H
#define GDFT_CKPT_MKDIRP_H
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
static inline void ckpt_mkdirp(const char *path) {
    const char *slash = strrchr(path, '/');
    char *dir, *p;
    if (!slash || slash == path)
        return;
    dir = malloc((size_t)(slash - path) + 1u);
    if (!dir)
        return;
    memcpy(dir, path, (size_t)(slash - path));
    dir[slash - path] = 0;
    for (p = dir + 1; *p; p++) {
        if (*p != '/')
            continue;
        *p = 0;
        mkdir(dir, 0755);
        *p = '/';
    }
    mkdir(dir, 0755);
    free(dir);
}
#endif
