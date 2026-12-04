#define _GNU_SOURCE
/* g16: runs Gaussian input files on libgdft and writes a Gaussian-style log.
 * Usage: g16 [--trace=file.json] job.gjf [job.log], or g16 [--trace=file.json] < job.gjf > job.log */
#include "g16.h"
#include "gdft/gdft_trc.h"
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#if !defined(__APPLE__) && !defined(__wasm__)
#ifdef GDFT_HAVE_OPENBLAS
extern void openblas_set_num_threads(int);
#else
#include <dlfcn.h>
#endif
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

static char *read_all(FILE *fp) {
    size_t len = 0, cap = 1 << 16;
    char *text = malloc(cap);
    while (text) {
        len += fread(text + len, 1, cap - len - 1, fp);
        if (len < cap - 1)
            break;
        char *more = realloc(text, cap *= 2);
        if (!more)
            free(text);
        text = more;
    }
    if (text)
        text[len] = '\0';
    return text;
}

/* path as given, then with .gjf and .com appended; the name found goes to found */
static FILE *open_input(const char *path, char *found, size_t cap) {
    static const char *const EXT[] = { "", ".gjf", ".com" };
    for (int i = 0; i < 3; i++) {
        snprintf(found, cap, "%s%s", path, EXT[i]);
        FILE *fp = fopen(found, "rb");
        if (fp)
            return fp;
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
    if (!job)
        return snprintf(err, cap, "out of memory"), -1;
    const char *cur = text;
    int status = 0, nsteps = 0;
    while (!status) {
        const int got = gjf_next(&cur, job, err, cap);
        if (got == 0)
            break;
        if (got < 0) {
            status = -1;
            break;
        }
        nsteps++;
        /* Ignore restrictive %nprocshared directives and pick full available hardware concurrency unless capped via env. */
        int nthreads = 0;
        const char *env_vars[] = { "GDFT_NTHREADS", "OMP_NUM_THREADS", "SLURM_CPUS_PER_TASK" };
        for (int ei = 0; ei < 3 && nthreads <= 0; ei++) {
            const char *v = getenv(env_vars[ei]);
            if (v && *v) {
                int parsed = atoi(v);
                if (parsed > 0)
                    nthreads = parsed;
            }
        }
        if (nthreads <= 0) {
#ifdef _OPENMP
            nthreads = omp_get_num_procs();
#else
            long nprocs = sysconf(_SC_NPROCESSORS_ONLN);
            nthreads = nprocs > 0 ? (int)nprocs : 1;
#endif
        }
        nthreads = nthreads > 0 ? nthreads : 1;
        job->nproc = nthreads;
#ifdef _OPENMP
        omp_set_num_threads(nthreads);
#endif
        err[0] = '\0';
        if (nsteps > 1)
            fprintf(out, " Link1:  Proceeding to internal job step number %2d.\n", nsteps);
        const int then_freq = job->freq && job->work == GJF_OPT;
        status = g16_run(out, job, scratch, exe, nthreads);
        if (!status)
            g16_print_end(out, 0, exe);
        /* Opt Freq: the frequencies are a step of their own at the optimized geometry of the checkpoint */
        if (!status && then_freq) {
            g16_freq_step(job);
            fprintf(out, " Link1:  Proceeding to internal job step number %2d.\n", ++nsteps);
            status = g16_run(out, job, scratch, exe, nthreads);
            if (!status)
                g16_print_end(out, 0, exe);
        }
    }
    if (!status && !nsteps)
        snprintf(err, cap, "the input is empty"), status = -1;
    free(job);
    return status;
}

static const char *const USAGE = "usage: g16 [options] input.gjf [output.log]\n"
                                 "       g16 [options] < input.gjf > output.log\n"
                                 "options:\n"
                                 "  --trace=file, --trace file  write a Chrome trace-event JSON of the run\n"
                                 "  -h, --help                  print this text\n"
                                 "  --                          end of options\n";

static int usage_error(const char *what, const char *arg) {
    fprintf(stderr, "g16: %s%s%s\n%s", what, arg ? " " : "", arg ? arg : "", USAGE);
    return 2;
}

/* removes the options from argv; returns -1 to go on, otherwise the exit status */
static int take_options(int *argc, char **argv, const char **trace) {
    int kept = 1, done = 0;
    for (int i = 1; i < *argc; i++) {
        const char *arg = argv[i];
        if (done || arg[0] != '-' || !arg[1]) {
            argv[kept++] = argv[i];
        } else if (!strcmp(arg, "--")) {
            done = 1;
        } else if (!strcmp(arg, "-h") || !strcmp(arg, "--help")) {
            fputs(USAGE, stdout);
            return 0;
        } else if (!strncmp(arg, "--trace=", 8) || !strcmp(arg, "--trace")) {
            *trace = arg[7] ? arg + 8 : i + 1 < *argc ? argv[++i]
                                                      : "";
            if (!**trace)
                return usage_error("missing file name for option", "--trace");
        } else {
            return usage_error("unknown option", arg);
        }
    }
    *argc = kept;
    return -1;
}

int main(int argc, char **argv) {
#if defined(__APPLE__)
    setenv("VECLIB_MAXIMUM_THREADS", "1", 0);
#elif !defined(__wasm__)
    /* Cap BLAS default threads to 1 so OpenBLAS does not spin-thrash on small matrices or inside OpenMP regions;
     * large outer-level BLAS-3/LAPACK calls scale threads adaptively via blas->set_threads. */
    const int user_ob = getenv("OPENBLAS_NUM_THREADS") != NULL;
    setenv("OPENBLAS_NUM_THREADS", "1", 0);
    if (!user_ob) {
#ifdef GDFT_HAVE_OPENBLAS
        openblas_set_num_threads(1);
#else
        typedef void (*ob_set_fn)(int);
        ob_set_fn set_ob = (ob_set_fn)(uintptr_t)dlsym(RTLD_DEFAULT, "openblas_set_num_threads");
        if (!set_ob)
            set_ob = (ob_set_fn)(uintptr_t)dlsym(RTLD_DEFAULT, "goto_set_num_threads");
        if (set_ob)
            set_ob(1);
#endif
    }
#endif
    const char *trace = NULL;
    const int done = take_options(&argc, argv, &trace);
    if (done >= 0)
        return done;
    if (argc > 3)
        return usage_error("too many arguments, from", argv[3]);
    /* a lone "-" stands for standard input */
    if (argc == 2 && !strcmp(argv[1], "-"))
        argc = 1;
    FILE *in = stdin, *out = stdout;
    char ipath[G16_PATH] = "", opath[G16_PATH] = "", scratch[G16_PATH];
    if (argc > 1 && !(in = open_input(argv[1], ipath, sizeof(ipath)))) {
        fprintf(stderr, "g16: cannot open input file %s\n", argv[1]);
        return 1;
    }
    char *text = read_all(in);
    if (argc > 1)
        fclose(in);
    if (!text) {
        fprintf(stderr, "g16: cannot read the input\n");
        return 1;
    }
    if (argc > 1) {
        if (argc > 2)
            snprintf(opath, sizeof(opath), "%s", argv[2]);
        else
            log_name(ipath, opath, sizeof(opath));
        if (trace && (!strcmp(trace, ipath) || !strcmp(trace, opath))) {
            free(text);
            return usage_error("the trace would overwrite the input or the log:", trace);
        }
        if (!strcmp(opath, ipath) || !(out = fopen(opath, "w"))) {
            fprintf(stderr, "g16: cannot write output file %s\n", opath);
            free(text);
            return 1;
        }
    }
    int trc_err = 0;
    if (trace && gdft_trc_stream(trace)) {
        fprintf(stderr, "g16: cannot write trace file %s\n", trace);
        trc_err = 1;
    }
    g16_scratch_path(scratch, sizeof(scratch));
    remove(scratch); /* a leftover of an earlier process with the same id */

    char err[512] = "", exe[PATH_MAX];
    if (!realpath(argv[0], exe))
        snprintf(exe, sizeof(exe), "%s", argv[0]);
    g16_print_banner(out, exe, argc > 1 ? ipath : NULL, argc > 1 ? opath : NULL, scratch);
    int status = run_steps(out, text, scratch, exe, err, sizeof(err));
    if (status) {
        if (err[0])
            fprintf(out, " QPErr --- A syntax error was detected in the input line.\n %s\n", err);
        g16_print_end(out, 1, exe);
    }
    remove(scratch);
    free(text);
    if (out != stdout && fclose(out))
        status = -1;
    if (trace && !trc_err) {
        /* flushed and closed after a failed run too, which is when it is wanted most */
        gdft_trc_stop();
        gdft_trc_free();
    }
    return (status || trc_err) ? 1 : 0;
}
