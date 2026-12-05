/* pgauss: dumps what the library reads from Gaussian files, as JSON. */
#include "pgauss.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *slurp_stdin(pg_arena *a, size_t *out_n) {
    size_t cap = 4096, len = 0;
    char *buf = pg_alloc_raw(a, cap);
    for (;;) {
        if (len + 4096 > cap) {
            size_t ncap = cap * 2;
            buf = pg_grow(a, buf, cap, ncap);
            cap = ncap;
        }
        size_t got = fread(buf + len, 1, cap - len - 1, stdin);
        len += got;
        if (got == 0) break;
    }
    buf[len] = '\0';
    *out_n = len;
    return buf;
}

static pg_val *group_of_xyz_mem(pg_arena *a, const char *text, size_t len) {
    int *z;
    double *x;
    const int n = pg_parse_xyz(a, text, len, &z, &x);
    if (n < 0) return NULL;
    int64_t *numbers = pg_alloc(a, (size_t)n * sizeof(*numbers));
    for (int i = 0; i < n; i++) numbers[i] = z[i];
    for (int i = 0; i < 3 * n; i++) x[i] /= PG_BOHR_ANGSTROM;
    const pg_group *g = pg_point_group(a, numbers, x, n, 0);
    return g ? pg_group_value(a, g) : NULL;
}

static pg_val *group_of_xyz(pg_arena *a, const char *path) {
    int *z;
    double *x;
    const int n = pg_read_xyz(a, path, &z, &x);
    if (n < 0) return NULL;
    int64_t *numbers = pg_alloc(a, (size_t)n * sizeof(*numbers));
    for (int i = 0; i < n; i++) numbers[i] = z[i];
    for (int i = 0; i < 3 * n; i++) x[i] /= PG_BOHR_ANGSTROM;
    const pg_group *g = pg_point_group(a, numbers, x, n, 0);
    return g ? pg_group_value(a, g) : NULL;
}

static int usage(void) {
    fprintf(stderr, "usage: pgauss log|lines|gjf|sdf|fchk|cube|sym|group FILE...\n");
    return 2;
}

int main(int argc, char **argv) {
    if (argc < 3) return usage();
    const char *cmd = argv[1];
    pg_arena *a = pg_arena_new();
    int status = 0;
    for (int i = 2; i < argc; i++) {
        pg_arena_reset(a);
        pg_val *v = NULL;
        const int is_stdin = !strcmp(argv[i], "-");
        if (is_stdin) {
            size_t len = 0;
            char *text = slurp_stdin(a, &len);
            if (!strcmp(cmd, "log")) v = pg_parse_log(a, text, len, "-", NULL);
            else if (!strcmp(cmd, "lines")) {
                pg_val *parsed = pg_parse_log(a, text, len, "-", NULL);
                v = parsed ? pg_account(a, text, len, pg_get(parsed, "jobs")) : NULL;
            } else if (!strcmp(cmd, "gjf")) v = pg_parse_gjf(a, text, len);
            else if (!strcmp(cmd, "sdf")) v = pg_parse_sdf(a, text, len);
            else if (!strcmp(cmd, "fchk")) { pg_fchk *f = pg_fchk_parse(a, text, len); v = f ? pg_fchk_value(a, f) : NULL; }
            else if (!strcmp(cmd, "cube")) { pg_cube *c = pg_cube_parse(a, text, len); v = c ? pg_cube_value(a, c) : NULL; }
            else if (!strcmp(cmd, "sym")) { pg_fchk *f = pg_fchk_parse(a, text, len); v = f ? pg_symmetry_value(a, f, 0) : NULL; }
            else if (!strcmp(cmd, "group")) v = group_of_xyz_mem(a, text, len);
            else { pg_arena_free(a); return usage(); }
        } else {
            if (!strcmp(cmd, "log")) v = pg_read_log(a, argv[i], NULL);
            else if (!strcmp(cmd, "lines")) v = pg_line_coverage(a, argv[i]);
            else if (!strcmp(cmd, "gjf")) v = pg_read_gjf(a, argv[i]);
            else if (!strcmp(cmd, "sdf")) v = pg_read_sdf(a, argv[i]);
            else if (!strcmp(cmd, "fchk")) { pg_fchk *f = pg_fchk_read(a, argv[i]); v = f ? pg_fchk_value(a, f) : NULL; }
            else if (!strcmp(cmd, "cube")) { pg_cube *c = pg_cube_read(a, argv[i]); v = c ? pg_cube_value(a, c) : NULL; }
            else if (!strcmp(cmd, "sym")) { pg_fchk *f = pg_fchk_read(a, argv[i]); v = f ? pg_symmetry_value(a, f, 0) : NULL; }
            else if (!strcmp(cmd, "group")) v = group_of_xyz(a, argv[i]);
            else { pg_arena_free(a); return usage(); }
        }
        if (!v) { fprintf(stderr, "pgauss: cannot read %s\n", argv[i]); status = 1; continue; }
        pg_json_write(v, stdout);
        putchar('\n');
    }
    pg_arena_free(a);
    return status;
}
