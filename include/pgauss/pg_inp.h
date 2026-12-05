#pragma once
/* Gaussian inputs: every linked job, with the ModRedundant, connectivity, ReadOptimize and GIC sections. */
#include "pgauss/pg_text.h"

/* one mapping per linked job; NULL when the file cannot be read */
pg_val *pg_read_gjf(pg_arena *a, const char *path);
pg_val *pg_parse_gjf(pg_arena *a, const char *text, size_t n);

pg_val *pg_modredundant_line(pg_arena *a, const char *text, size_t n, int number);
pg_val *pg_modredundant_section(pg_arena *a, const pg_span *lines, size_t n);
pg_val *pg_modredundant_problems(pg_arena *a, const pg_val *entries, long atom_count); /* atom_count < 0: unknown */
pg_val *pg_modredundant_values(pg_arena *a, const pg_val *entries, const double *xyz, int natom); /* xyz in angstrom */
pg_val *pg_modredundant_merge(pg_arena *a, const pg_val *entries, const pg_val *table);
pg_val *pg_modredundant_echo(pg_arena *a, const char *text, size_t n); /* the section a log echoes */
pg_val *pg_connectivity(pg_arena *a, const pg_span *lines, size_t n);
pg_val *pg_atom_selection(pg_arena *a, const pg_span *lines, size_t n);
pg_val *pg_resolve_selection(pg_arena *a, const pg_val *rules, const int *numbers, int natom); /* NULL when unknown */

pg_val *pg_gic_line(pg_arena *a, const char *text, size_t n, int number);
pg_val *pg_gic_section(pg_arena *a, const pg_span *lines, size_t n);
pg_val *pg_gic_problems(pg_arena *a, const pg_val *entries, long atom_count);
/* label -> value in bohr, radian or bohr^2; xyz in angstrom */
pg_val *pg_gic_values(pg_arena *a, const pg_val *entries, const double *xyz, int natom);
pg_val *pg_gic_merge(pg_arena *a, const pg_val *entries, const pg_val *table);
const char *pg_gic_latex(pg_arena *a, const char *expression); /* NULL when it is not a formula */
