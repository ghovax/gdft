/* Unit tests for the tracing subsystem (strictly in-memory, zero disk writes). */
#include "gdft.h"
#include "gdft/gdft_parallel.h"
#include "test.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    char *data;
    size_t len, cap;
} mem_t;

static int mem_sink(void *ctx, const void *data, size_t len) {
    mem_t *m = ctx;
    if (m->len + len + 1 > m->cap) {
        size_t cap = m->cap ? m->cap * 2 : 4096;
        while (cap < m->len + len + 1)
            cap *= 2;
        char *buf = realloc(m->data, cap);
        if (!buf)
            return -1;
        m->data = buf, m->cap = cap;
    }
    memcpy(m->data + m->len, data, len);
    m->len += len, m->data[m->len] = '\0';
    return 0;
}

static int failing_sink(void *ctx, const void *data, size_t len) { return (void)ctx, (void)data, (void)len, -1; }

typedef struct {
    int spans, counts, inner, args;
} seen_t;

static int count_events(void *ctx, const gdft_trc_ev *ev) {
    seen_t *s = ctx;
    if (ev->kind == GDFT_TRC_SPAN)
        s->spans++;
    else
        s->counts++;
    s->inner += !strcmp(ev->name, "inner");
    if (!strcmp(ev->name, "outer"))
        s->args = ev->narg == 1 && !strcmp(ev->key[0], "n") && ev->val[0] == 42.0;
    return 0;
}

static const char *skip_json(const char *p) {
    while (*p == ' ' || *p == '\n')
        p++;
    if (*p == '{' || *p == '[') {
        const char open = *p++, close = open == '{' ? '}' : ']';
        while (*p == ' ' || *p == '\n')
            p++;
        if (*p == close)
            return p + 1;
        for (;;) {
            if (open == '{') {
                if (!(p = skip_json(p)))
                    return NULL;
                while (*p == ' ' || *p == '\n')
                    p++;
                if (*p++ != ':')
                    return NULL;
            }
            if (!(p = skip_json(p)))
                return NULL;
            while (*p == ' ' || *p == '\n')
                p++;
            if (*p == close)
                return p + 1;
            if (*p++ != ',')
                return NULL;
        }
    }
    if (*p == '"') {
        const char *end = strchr(p + 1, '"');
        return end ? end + 1 : NULL;
    }
    if (!strncmp(p, "null", 4))
        return p + 4;
    char *end;
    strtod(p, &end);
    return end != p ? end : NULL;
}

static void record_sample_spans(int reps) {
    GDFT_SPAN(outer, "test", "outer");
    GDFT_SPAN_ARG(outer, "n", 42);
    for (int i = 0; i < reps; i++) {
        GDFT_SPAN(inner, "test", "inner");
        GDFT_COUNTER("step", i);
        usleep(100);
    }
}

/* Verify tracer state when stopped drops/ignores spans safely. */
static void t_trc_off(void) {
    record_sample_spans(3);
    seen_t s = { 0 };
    gdft_trc_events(count_events, &s);
    ASSERT_EQ(s.spans + s.counts, 0);
    ASSERT_EQ(gdft_trc_events(NULL, NULL), 0);
    ASSERT_EQ(gdft_trc_stats(0.0, NULL, 0), 0);
    ASSERT_EQ(gdft_trc_stats(0.0, NULL, 4), -1);
    ASSERT_EQ(gdft_trc_stats(0.0, NULL, -1), -1);
}

/* Verify recorded trace spans reach registered visitor and stats API. */
static void t_trc_vis(void) {
    ASSERT_EQ(gdft_trc_start(0, 0), 0);
    record_sample_spans(5);
    gdft_trc_stop();
    record_sample_spans(5);
    seen_t s = { 0 };
    gdft_trc_events(count_events, &s);
#ifndef GDFT_NO_TRACE
    ASSERT_EQ(s.spans, 6);
    ASSERT_EQ(s.inner, 5);
    ASSERT_EQ(s.counts, 5);
    ASSERT_TRUE(s.args);
    ASSERT_EQ(gdft_trc_stats(0.0, NULL, 0), 2);
    gdft_trc_stat stats[8];
    ASSERT_EQ(gdft_trc_stats(0.0, stats, 8), 2);
    ASSERT_TRUE(!strcmp(stats[0].name, "outer"));
    ASSERT_EQ(stats[1].cnt, 5);
    ASSERT_NEAR(stats[0].self, stats[0].total - stats[1].total, 1e-9);
    ASSERT_EQ(gdft_trc_stats(gdft_trc_now(), stats, 8), 0);
#endif
}

/* Verify trace JSON output reaches configured sink and sanitizes edge inputs. */
static void t_trc_json(void) {
    mem_t m = { 0 };
    ASSERT_EQ(gdft_trc_json(mem_sink, &m), 0);
    const char *end = m.data ? skip_json(m.data) : NULL;
    ASSERT_TRUE(end != NULL);
    while (end && *end == '\n')
        end++;
    ASSERT_TRUE(end && !*end);
    ASSERT_TRUE(m.data && strstr(m.data, "\"traceEvents\""));
#ifndef GDFT_NO_TRACE
    ASSERT_TRUE(m.data && strstr(m.data, "\"name\":\"outer\",\"cat\":\"test\",\"ph\":\"X\""));
    ASSERT_TRUE(m.data && strstr(m.data, "\"ph\":\"C\""));
#endif
    ASSERT_TRUE(gdft_trc_json(failing_sink, NULL) != 0);
    ASSERT_TRUE(gdft_trc_json(NULL, NULL) != 0);
    ASSERT_EQ(gdft_trc_file("/dev/null"), 0);
    ASSERT_TRUE(gdft_trc_file(NULL) != 0);
    ASSERT_TRUE(gdft_trc_file("") != 0);
    ASSERT_TRUE(gdft_trc_file("/nonexistent/dir/trace.json") != 0);
    free(m.data);
    gdft_trc_free();
}

/* Verify subsystem.stage macro, special-char escaping, non-finite args, and reset lifecycle. */
static void t_trc_stage_reset(void) {
#ifndef GDFT_NO_TRACE
    ASSERT_EQ(gdft_trc_start(0, 0), 0);
    {
        GDFT_SPAN_STAGE(sp, "scf", "diis");
        GDFT_SPAN_ARG(sp, "bad\"key", NAN);
        GDFT_SPAN_ARG(sp, "inf", INFINITY);
        GDFT_COUNTER("esc\\cnt\n", 1.5);
        GDFT_MEM(GDFT_MEM_ARENA, 1024);
        GDFT_MEM(-1, 64);
        GDFT_MEM(GDFT_MEM_KINDS, 64);
        gdft_trc_span(NULL, NULL, 2.0, 1.0);
        usleep(50);
    }
    gdft_trc_stop();
    mem_t m = { 0 };
    ASSERT_EQ(gdft_trc_json(mem_sink, &m), 0);
    const char *end = m.data ? skip_json(m.data) : NULL;
    ASSERT_TRUE(end != NULL);
    while (end && *end == '\n')
        end++;
    ASSERT_TRUE(end && !*end);
    ASSERT_TRUE(strstr(m.data, "\"name\":\"scf.diis\",\"cat\":\"scf\",\"ph\":\"X\"") != NULL);
    ASSERT_TRUE(strstr(m.data, "\"bad_key\":null") != NULL);
    ASSERT_TRUE(strstr(m.data, "\"inf\":null") != NULL);
    ASSERT_TRUE(strstr(m.data, "\"name\":\"esc_cnt_\"") != NULL);
    ASSERT_TRUE(strstr(m.data, "\"name\":\"arena_bytes\"") != NULL);
    free(m.data);

    gdft_trc_reset();
    seen_t s = { 0 };
    gdft_trc_events(count_events, &s);
    ASSERT_EQ(s.spans + s.counts, 0);
    ASSERT_EQ(gdft_trc_dropped(), 0);
    ASSERT_EQ(gdft_trc_stats(0.0, NULL, 0), 0);
    gdft_trc_free();
#endif
}

static void idle_work(void *ctx, int thr) {
    (void)ctx, (void)thr;
    usleep(100);
}

/* Verify nested/parallel trace regions record separately. */
static void t_trc_reg(void) {
    GDFT_SPAN(outer, "test", "launch");
    parallel_run(1, idle_work, NULL);
    parallel_run(2, idle_work, NULL);
}

/* workers carry the category and name of their parent, and a team of one records nothing */
static void t_trc_thr(void) {
#ifndef GDFT_NO_TRACE
    ASSERT_EQ(gdft_trc_start(0, 0), 0);
    t_trc_reg();
    gdft_trc_stop();
    gdft_trc_stat stats[4];
    ASSERT_EQ(gdft_trc_stats(0.0, stats, 4), 2);
    const gdft_trc_stat *work = !strcmp(stats[0].name, "launch") ? &stats[1] : &stats[0];
    ASSERT_TRUE(!strcmp(work->name, "launch/work") && !strcmp(work->cat, "test"));
    ASSERT_EQ(work->cnt, 2);
    ASSERT_TRUE(gdft_trc_work(NULL) == NULL);
    gdft_trc_free();
#endif
}

/* Verify concurrent OpenMP tracing records cleanly with valid JSON and zero lost events. */
static void t_trc_omp(void) {
#ifndef GDFT_NO_TRACE
    ASSERT_EQ(gdft_trc_start(16, 1024), 0);
    const int niter = 32;
#pragma omp parallel num_threads(4)
    {
        GDFT_SPAN_WORK("scf");
        for (int i = 0; i < niter; i++) {
            GDFT_SPAN_STAGE(sp, "ints", "eri");
            GDFT_COUNTER("blk", (double)i);
        }
    }
    gdft_trc_stop();
    ASSERT_EQ(gdft_trc_dropped(), 0);
    seen_t s = { 0 };
    gdft_trc_events(count_events, &s);
    ASSERT_TRUE(s.spans >= niter);
    ASSERT_TRUE(s.counts >= niter);
    mem_t m = { 0 };
    ASSERT_EQ(gdft_trc_json(mem_sink, &m), 0);
    const char *end = m.data ? skip_json(m.data) : NULL;
    ASSERT_TRUE(end != NULL);
    while (end && *end == '\n')
        end++;
    ASSERT_TRUE(end && !*end);
    ASSERT_TRUE(strstr(m.data, "\"name\":\"ints.eri\"") != NULL);
    free(m.data);
    gdft_trc_free();
#endif
}

/* Verify ring-buffer overflow drops cleanly without crash. */
static void t_trc_drop(void) {
#ifndef GDFT_NO_TRACE
    ASSERT_EQ(gdft_trc_start(1, 4), 0);
    record_sample_spans(10);
    gdft_trc_stop();
    seen_t s = { 0 };
    gdft_trc_events(count_events, &s);
    ASSERT_EQ(s.spans + s.counts, 4);
    ASSERT_EQ(gdft_trc_dropped(), 21 - 4);
    gdft_trc_free();
#endif
}

/* Verify stream flush emits complete JSON trace array to /dev/null (no disk writes). */
static void t_trc_stm(void) {
#ifndef GDFT_NO_TRACE
    ASSERT_EQ(gdft_trc_stream("/dev/null"), 0);
    GDFT_COUNTER("scf_e", -75.0);
    ASSERT_EQ(gdft_trc_flush(), 0);
    GDFT_COUNTER("opt_fm", 1e-4);
    ASSERT_EQ(gdft_trc_flush(), 0);
    gdft_trc_stop();
    gdft_trc_free();
    ASSERT_TRUE(gdft_trc_stream(NULL) != 0);
    ASSERT_TRUE(gdft_trc_stream("") != 0);
    ASSERT_TRUE(gdft_trc_stream("/nonexistent/dir/stream.json") != 0);
#endif
}

int main(void) {
    t_trc_stm();
    t_trc_off();
    t_trc_vis();
    t_trc_json();
    t_trc_stage_reset();
    t_trc_drop();
    t_trc_thr();
    t_trc_omp();
    return _gdft_nfail ? EXIT_FAILURE : EXIT_SUCCESS;
}
