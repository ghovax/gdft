#pragma once
/* Tables compiled from data/ by app/gentbl. */
typedef struct { const char *code, *pattern; } pg_codepat;
typedef struct { const char *category, *key, *sub, *heading, *const *requested; } pg_cover;
typedef struct {
    const char *id, *start, *ignore, *rows, *const *fields, *const *until, *skip, *ahead, *repeat, *epi_until, *epi_ignore;
    int within, joined;
} pg_rule;

extern const char *const pg_tbl_sections[];                 /* NULL-terminated */
extern const pg_codepat pg_tbl_errors[], pg_tbl_warn_gaussian[], pg_tbl_warn_runflow[]; /* NULL-terminated */
extern const pg_cover pg_tbl_coverage[];                    /* ends with a NULL category */
extern const pg_codepat pg_tbl_reasons[];
extern const pg_rule pg_tbl_rules[];
extern const int pg_tbl_nrules;
