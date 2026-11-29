/* Browser WASM session driver for Gaussian/gdft with valid-point pause/resume and live callbacks. */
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

typedef struct {
    char *text;
    const char *cur;
    gjf_job job;
    int has_job;
    int nsteps;
    int opt_substep;
    int pending_freq;
    char last_chk[G16_PATH];
} rw_session;

static rw_session *g_sess = NULL;

static void write_fchk(const char *chk_path, const char *fchk_path) {
    if (access(chk_path, F_OK) != 0) return;
    gdft_ckpt ck = {0};
    if (!gdft_ckpt_load(&ck, chk_path)) {
        gdft_fchk_save(&ck, fchk_path);
        gdft_ckpt_free(&ck);
    }
}

EMSCRIPTEN_KEEPALIVE
int rw_g16_start(const char *gjf_text) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    setvbuf(stderr, NULL, _IOLBF, 0);
    if (g_sess) { free(g_sess->text); free(g_sess); g_sess = NULL; }
    if (!gjf_text || !*gjf_text) return -1;
    char *text = strdup(gjf_text);
    if (!text) return -1;

    g_sess = calloc(1, sizeof(*g_sess));
    if (!g_sess) { free(text); return -1; }
    g_sess->text = text;
    g_sess->cur = text;
    snprintf(g_sess->last_chk, sizeof(g_sess->last_chk), "/tmp_run.chk");
    remove("/tmp_run.chk");
    remove("/out.fchk");
    g16_print_banner(stdout, "g16", "-", "-", "/tmp");
    fflush(stdout);
    return 0;
}

/* Returns: 0 = finished all steps, 2 = completed valid step (pausable/resumable), -1 = error */
EMSCRIPTEN_KEEPALIVE
int rw_g16_step(const char *fchk_path) {
    if (!g_sess) return -1;
    char err[512] = "";
    const char *out_fchk = fchk_path ? fchk_path : "/out.fchk";

    if (g_sess->pending_freq) {
        g_sess->pending_freq = 0;
        g16_freq_step(&g_sess->job);
        fprintf(stdout, " Link1:  Proceeding to internal job step number %2d.\n", ++g_sess->nsteps);
        rw_on_stage_js("freq", g_sess->nsteps, (int)g_sess->job.work);
        int paused = 0;
        const int st = g16_run_step(stdout, &g_sess->job, g_sess->last_chk, "g16", 1, 1, &paused);
        g16_print_end(stdout, st != 0, "g16");
        fflush(stdout);
        write_fchk(g_sess->last_chk, out_fchk);
        if (st) return -1;
        g_sess->has_job = 0;
        return 2; /* check if another Link1 step follows */
    }

    if (!g_sess->has_job) {
        const int got = gjf_next(&g_sess->cur, &g_sess->job, err, sizeof(err));
        if (got == 0) return g_sess->nsteps > 0 ? 0 : -1;
        if (got < 0) {
            fprintf(stderr, "%s\n", err);
            return -1;
        }
        g_sess->has_job = 1;
        g_sess->opt_substep = 0;
        g_sess->nsteps++;
        if (g_sess->job.chk[0]) snprintf(g_sess->last_chk, sizeof(g_sess->last_chk), "%s", g_sess->job.chk);
        if (g_sess->nsteps > 1)
            fprintf(stdout, " Link1:  Proceeding to internal job step number %2d.\n", g_sess->nsteps);
        rw_on_stage_js("step", g_sess->nsteps, (int)g_sess->job.work);
    }

    const int is_first_sub = (g_sess->opt_substep == 0);
    if (!is_first_sub && g_sess->job.work == GJF_OPT) {
        g_sess->job.opt_restart = 1;
        g_sess->job.guess_read = 1;
        g_sess->job.geom = GJF_GEOM_CHECK;
        snprintf(g_sess->job.oldchk, sizeof(g_sess->job.oldchk), "%s", g_sess->last_chk);
    }
    const int then_freq = is_first_sub && g_sess->job.freq && g_sess->job.work == GJF_OPT;
    int paused = 0;
    const int st = g16_run_step(stdout, &g_sess->job, g_sess->last_chk, "g16", 1, is_first_sub, &paused);
    write_fchk(g_sess->last_chk, out_fchk);
    if (st) {
        g16_print_end(stdout, 1, "g16");
        fflush(stdout);
        return -1;
    }
    if (paused) {
        g_sess->opt_substep++;
        if (then_freq) g_sess->pending_freq = 1;
        return 2;
    }
    g16_print_end(stdout, 0, "g16");
    fflush(stdout);
    if (then_freq || g_sess->pending_freq) {
        g_sess->pending_freq = 1;
        return 2;
    }
    g_sess->has_job = 0;
    return 2;
}

EMSCRIPTEN_KEEPALIVE
void rw_g16_free(void) {
    if (!g_sess) return;
    free(g_sess->text);
    free(g_sess);
    g_sess = NULL;
}
