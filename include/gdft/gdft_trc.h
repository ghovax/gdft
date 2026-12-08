/* Opt-in tracer. Spans and counters go to per-thread preallocated buffers; nothing is recorded until gdft_trc_start.
 * This is the one process-wide mutable state of the library. Start, stop, reset, export and free require that no other
 * thread is inside a traced call. Names, categories and argument keys must outlive the trace (string literals, __func__).
 * Canonical span naming uses "subsystem.stage" (see GDFT_SPAN_STAGE); worker spans append "/work".
 * Compile with GDFT_NO_TRACE (CMake -DGDFT_TRACE=OFF) to remove every span from the library. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum { GDFT_TRC_NARG = 3 };
enum { GDFT_TRC_SPAN,
    GDFT_TRC_COUNT };
/* allocation counters, cumulative bytes since the start of the trace */
enum { GDFT_MEM_ARENA,
    GDFT_MEM_SCR,
    GDFT_MEM_BIG,
    GDFT_MEM_KINDS };

/** @brief Single trace event record stored in the ring-buffer span tracer. */
typedef struct {
    const char *name, *cat;
    double ts, dur; /* seconds on CLOCK_MONOTONIC */
    int tid, kind; /* recording slot, GDFT_TRC_SPAN or GDFT_TRC_COUNT */
    int narg;
    const char *key[GDFT_TRC_NARG];
    double val[GDFT_TRC_NARG]; /* val[0] is the value of a counter */
} gdft_trc_ev;

/* one (category, name) pair summed over all threads; self excludes spans nested inside on the same thread */
typedef struct {
    const char *name, *cat;
    int64_t cnt;
    double total, self; /* seconds */
} gdft_trc_stat;

/* serialized bytes leave through this; non-zero aborts the export */
typedef int (*gdft_trc_sink)(void *ctx, const void *data, size_t len);
typedef int (*gdft_trc_visit)(void *ctx, const gdft_trc_ev *ev);

/* Preallocates nslot buffers of cap events each (0 selects the defaults) and starts recording; 0 on success. */
int gdft_trc_start(int nslot, int64_t cap);
void gdft_trc_stop(void); /* recorded events stay readable */
void gdft_trc_reset(void); /* clears recorded events, drop count, and memory counters; keeps buffers */
void gdft_trc_free(void);
/* Return current monotonic wall-clock timestamp in microseconds since trace initialization. */
double gdft_trc_now(void);
int64_t gdft_trc_dropped(void); /* events lost to full buffers or more threads than slots */
/* Recorded events, thread by thread in recording order; returns the first non-zero value of the visitor. */
int gdft_trc_events(gdft_trc_visit fn, void *ctx);
/* Fills up to cap rows over spans starting at or after `from`, largest total first; returns the number of distinct
 * pairs, negative on failure. */
int64_t gdft_trc_stats(double from, gdft_trc_stat *out, int64_t cap);
/* Chrome Trace Event Format JSON, readable by Perfetto and chrome://tracing; 0 on success. */
int gdft_trc_json(gdft_trc_sink fn, void *ctx);
/* gdft_trc_json into a file. */
int gdft_trc_file(const char *path);
/* Stream Chrome Trace Event Format JSON incrementally to path; every gdft_trc_flush leaves a valid JSON file. */
int gdft_trc_stream(const char *path);
/* Flush all buffered trace events to the active trace output stream; returns 0 on success. */
int gdft_trc_flush(void);

/* span over an interval the caller timed with gdft_trc_now's clock */
void gdft_trc_span(const char *cat, const char *name, double t0, double t1);
/* Record a counter trace sample with label `name` and scalar value `val`. */
void gdft_trc_count(const char *name, double val);
/* Record a memory allocation or high-water trace event for allocator `kind` and size `bytes`. */
void gdft_trc_mem(int kind, size_t bytes);

extern int gdft_trc_flag; /* recording; read through gdft_trc_on */
/* category and name of the innermost open span of this thread, which the workers it launches inherit */
extern _Thread_local const char *gdft_trc_cat, *gdft_trc_name;
/* the lasting "<name>/work" string of a worker span */
const char *gdft_trc_work(const char *name);

/* Return non-zero if trace recording is currently enabled. */
static inline int gdft_trc_on(void) {
    return __builtin_expect(__atomic_load_n(&gdft_trc_flag, __ATOMIC_RELAXED), 0);
}

/** @brief Active trace-span scope pushed onto the per-thread span stack. */
typedef struct {
    const char *name, *cat; /* name is null while tracing is off */
    double t0;
    int narg;
    const char *key[GDFT_TRC_NARG];
    double val[GDFT_TRC_NARG];
    const char *up_cat, *up_name; /* the span around this one */
} gdft_scope;

/* Opens a tracing span; pairs with the matching pop when the scope closes. */
void gdft_scope_push(const gdft_scope *s);

/* Open a timed trace scope with category `cat` and event `name`, capturing its start timestamp. */
static inline gdft_scope gdft_scope_open(const char *cat, const char *name) {
    gdft_scope s;
    s.name = 0, s.narg = 0;
    if (gdft_trc_on() && name) {
        s.name = name, s.cat = cat, s.t0 = gdft_trc_now();
        s.up_cat = gdft_trc_cat, s.up_name = gdft_trc_name;
        gdft_trc_cat = cat, gdft_trc_name = name;
    }
    return s;
}

/* Attach a named numeric metadata pair (`key`, `val`) to an open trace scope `s`. */
static inline void gdft_scope_arg(gdft_scope *s, const char *key, double val) {
    if (__builtin_expect(s->name != 0, 0) && s->narg < GDFT_TRC_NARG)
        s->key[s->narg] = key, s->val[s->narg++] = val;
}

/* Close trace scope `s` and emit its duration event when tracing is active. */
static inline void gdft_scope_close(gdft_scope *s) {
    if (__builtin_expect(s->name != 0, 0)) {
        gdft_trc_cat = s->up_cat, gdft_trc_name = s->up_name;
        gdft_scope_push(s);
    }
}

#ifndef GDFT_NO_TRACE
/* a span from this line to the end of the enclosing block, closed on every exit path */
#define GDFT_SPAN(var, cat, name) __attribute__((cleanup(gdft_scope_close), unused)) gdft_scope var = gdft_scope_open(cat, name)
/* canonical subsystem.stage span using string literal concatenation */
#define GDFT_SPAN_STAGE(var, sub, stage) GDFT_SPAN(var, sub, sub "." stage)
#define GDFT_SPAN_ARG(var, key, val) gdft_scope_arg(&var, key, (double)(val))
#define GDFT_COUNTER(name, val) (gdft_trc_on() ? gdft_trc_count(name, val) : (void)0)
#define GDFT_MEM(kind, bytes) (gdft_trc_on() ? gdft_trc_mem(kind, bytes) : (void)0)
#define GDFT_INTERVAL(cat, name, t0, t1) (gdft_trc_on() ? gdft_trc_span(cat, name, t0, t1) : (void)0)
#else
#define GDFT_SPAN(var, cat, name) ((void)0)
#define GDFT_SPAN_STAGE(var, sub, stage) ((void)0)
#define GDFT_SPAN_ARG(var, key, val) ((void)0)
#define GDFT_COUNTER(name, val) ((void)0)
#define GDFT_MEM(kind, bytes) ((void)0)
#define GDFT_INTERVAL(cat, name, t0, t1) ((void)0)
#endif
#define GDFT_SPAN_FN(cat) GDFT_SPAN(gdft_sp, cat, __func__)
/* one worker's share of a parallel region, recorded only when the team really has more than one thread */
#ifdef _OPENMP
#define GDFT_SPAN_WORK(cat) GDFT_SPAN(gdft_wk, cat, gdft_trc_on() && omp_get_num_threads() > 1 ? gdft_trc_work(__func__) : 0)
#else
#define GDFT_SPAN_WORK(cat) ((void)0)
#endif
#define GDFT_SPAN_N(key, val) GDFT_SPAN_ARG(gdft_sp, key, val)

#ifdef __cplusplus
}
#endif
