#pragma once
/* Gaussian logs: every supported measurement of every linked job, as a value tree. */
#include "pgauss/pg_val.h"

typedef struct {
    const char *job_id; /* Slurm job to verify activity with, or NULL */
    long process_id;    /* local process to verify activity with, or 0 */
    int expected_jobs;  /* intended linked-job count, or 0 */
} pg_logopt;

/* {status, scan, jobs}; a missing file gives no jobs. NULL with errno-style failure only on a bad option. */
pg_val *pg_read_log(pg_arena *a, const char *path, const pg_logopt *opt);
pg_val *pg_parse_log(pg_arena *a, const char *text, size_t n, const char *path, const pg_logopt *opt);
pg_val *pg_parse_job(pg_arena *a, const char *block, size_t n);
pg_val *pg_archive_entry(pg_arena *a, const char *text, size_t n); /* from the entry's first line on; NULL if cut */
const char *pg_warning_code(pg_arena *a, const char *text, const char *program);

/* Account for every line against the compiled line catalogue:
 * {lines, rules, reasons, decoded, unaccounted, unverified}. */
pg_val *pg_account(pg_arena *a, const char *text, size_t n, const pg_val *jobs);
pg_val *pg_line_coverage(pg_arena *a, const char *path);
