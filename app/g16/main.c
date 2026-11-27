/* g16: runs Gaussian input files on libgdft and writes a Gaussian-style log.
 * Usage: g16 job.gjf [job.log], or g16 < job.gjf > job.log */
#include "g16.h"
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static char *read_all(FILE *fp) {
    size_t len = 0, cap = 1 << 16;
    char *text = malloc(cap);
    while (text) {
        len += fread(text + len, 1, cap - len - 1, fp);
        if (len < cap - 1) break;
        char *more = realloc(text, cap *= 2);
        if (!more) free(text);
        text = more;
    }
    if (text) text[len] = '\0';
    return text;
}

/* path as given, then with .gjf and .com appended; the name found goes to found */
static FILE *open_input(const char *path, char *found, size_t cap) {
    static const char *const EXT[] = {"", ".gjf", ".com"};
    for (int i = 0; i < 3; i++) {
        snprintf(found, cap, "%s%s", path, EXT[i]);
        FILE *fp = fopen(found, "rb");
        if (fp) return fp;
    }
    return NULL;
}

/* the input name with its extension replaced by .log */
static void log_name(const char *input, char *out, size_t cap) {
    const char *slash = strrchr(input, '/'), *dot = strrchr(input, '.');
    const int stem = dot && (!slash || dot > slash + 1) ? (int)(dot - input) : (int)strlen(input);
    snprintf(out, cap, "%.*s.log", stem, input);
}

/* runs every step; the message of an input error stays in err */
static int run_steps(FILE *out, const char *text, const char *scratch, const char *exe, char *err, size_t cap) {
    gjf_job *job = malloc(sizeof(*job));
    if (!job) return snprintf(err, cap, "out of memory"), -1;
    const char *cur = text;
    int status = 0, nsteps = 0;
    while (!status) {
        const int got = gjf_next(&cur, job, err, cap);
        if (got == 0) break;
        if (got < 0) {
            status = -1;
            break;
        }
        nsteps++;
        const char *env = getenv("GAUSS_PDEF");
        int nthreads = job->nproc ? job->nproc : env ? atoi(env) : 1;
        nthreads = nthreads > 0 ? nthreads : 1;
#ifdef _OPENMP
        omp_set_num_threads(nthreads);
#endif
        err[0] = '\0';
        if (nsteps > 1) fprintf(out, " Link1:  Proceeding to internal job step number %2d.\n", nsteps);
        status = g16_run(out, job, scratch, nthreads);
        if (!status) g16_print_end(out, 0, exe);
    }
    if (!status && !nsteps) snprintf(err, cap, "the input is empty"), status = -1;
    free(job);
    return status;
}

int main(int argc, char **argv) {
    if (argc > 3 || (argc > 1 && argv[1][0] == '-')) {
        fprintf(stderr, "usage: g16 input.gjf [output.log]\n       g16 < input.gjf > output.log\n");
        return 2;
    }
    FILE *in = stdin, *out = stdout;
    char ipath[G16_PATH] = "", opath[G16_PATH] = "", scratch[G16_PATH];
    if (argc > 1 && !(in = open_input(argv[1], ipath, sizeof(ipath)))) {
        fprintf(stderr, "g16: cannot open input file %s\n", argv[1]);
        return 1;
    }
    char *text = read_all(in);
    if (in != stdin) fclose(in);
    if (!text) {
        fprintf(stderr, "g16: cannot read the input\n");
        return 1;
    }
    if (argc > 1) {
        if (argc > 2)
            snprintf(opath, sizeof(opath), "%s", argv[2]);
        else
            log_name(ipath, opath, sizeof(opath));
        if (!strcmp(opath, ipath) || !(out = fopen(opath, "w"))) {
            fprintf(stderr, "g16: cannot write output file %s\n", opath);
            free(text);
            return 1;
        }
    }
    g16_scratch_path(scratch, sizeof(scratch));
    remove(scratch); /* a leftover of an earlier process with the same id */

    fprintf(out, " Entering g16 (gdft): a Gaussian-compatible front end of libgdft. This is not Gaussian.\n");
    char err[512] = "", exe[PATH_MAX];
    if (!realpath(argv[0], exe)) snprintf(exe, sizeof(exe), "%s", argv[0]);
    if (argc > 1) fprintf(out, " Input=%s\n Output=%s\n", ipath, opath);
    fprintf(out, " Initial command:\n %s\n", exe);
    int status = run_steps(out, text, scratch, exe, err, sizeof(err));
    if (status) {
        if (err[0]) fprintf(out, " QPErr --- A syntax error was detected in the input line.\n %s\n", err);
        g16_print_end(out, 1, exe);
    } else {
        remove(scratch); /* kept after a failure for a restart */
    }
    free(text);
    if (out != stdout && fclose(out)) status = -1;
    return status ? 1 : 0;
}
