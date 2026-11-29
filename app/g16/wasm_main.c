/* Browser WASM entry point for the G16 front end. */
#include "g16.h"
#include "gjf.h"
#include <emscripten.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

EM_JS(void, rw_on_stage_js, (const char *stage, int step, int work), {
    if (Module.onProgress) Module.onProgress({ stage: UTF8ToString(stage), step, work });
});
static char *read_all_file(FILE *fp) {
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

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    setvbuf(stderr, NULL, _IOLBF, 0);
    const char *ipath = argc > 1 ? argv[1] : "/input.gjf";
    const char *fchk_path = argc > 2 ? argv[2] : "/out.fchk";
    FILE *fp = fopen(ipath, "rb");
    if (!fp) {
        fprintf(stderr, "g16: cannot open %s\n", ipath);
        return 1;
    }
    char *text = read_all_file(fp);
    fclose(fp);
    if (!text) return 1;

    gjf_job *job = malloc(sizeof(*job));
    if (!job) { free(text); return 1; }
    const char *cur = text;
    char err[512] = "";
    char last_chk[G16_PATH] = "/tmp_run.chk";
    int status = 0, nsteps = 0;

    g16_print_banner(stdout, "g16", ipath, "-", "/tmp");
    fflush(stdout);
    while (!status) {
        const int got = gjf_next(&cur, job, err, sizeof(err));
        if (got == 0) break;
        if (got < 0) {
            fprintf(stderr, "%s\n", err);
            status = 1;
            break;
        }
        nsteps++;
        if (job->chk[0]) snprintf(last_chk, sizeof(last_chk), "%s", job->chk);
        if (nsteps > 1) fprintf(stdout, " Link1:  Proceeding to internal job step number %2d.\n", nsteps);
        rw_on_stage_js("step", nsteps, (int)job->work);
        const int then_freq = job->freq && job->work == GJF_OPT;
        status = g16_run(stdout, job, "/tmp_run.chk", "g16", 1);
        g16_print_end(stdout, status != 0, "g16");
        fflush(stdout);
        if (!status && then_freq) {
            g16_freq_step(job);
            fprintf(stdout, " Link1:  Proceeding to internal job step number %2d.\n", ++nsteps);
            rw_on_stage_js("freq", nsteps, (int)job->work);
            status = g16_run(stdout, job, "/tmp_run.chk", "g16", 1);
            if (!status) g16_print_end(stdout, 0, "g16");
            fflush(stdout);
        }
    }
    if (!status && !nsteps) status = 1;
    if (!status && access(last_chk, F_OK) == 0) {
        gdft_ckpt ck = {0};
        if (!gdft_ckpt_load(&ck, last_chk)) {
            gdft_fchk_save(&ck, fchk_path);
            gdft_ckpt_free(&ck);
        }
    }
    free(job);
    free(text);
    return status ? 1 : 0;
}
