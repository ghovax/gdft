#pragma once
/* Gaussian route sections: keywords with their options and the request each linked job makes. */
#include "pgauss/pg_val.h"

pg_val *pg_route_keywords(pg_arena *a, const char *route);   /* [[name, options], ...] in route order */
pg_val *pg_keyword_options(pg_arena *a, const char *options); /* {lowercase name: value} */
pg_val *pg_request(pg_arena *a, const char *route);          /* {jobs, options, excited, speed} */
const char *pg_speed_level(pg_arena *a, const char *route);  /* "exact", "fast" or NULL */
pg_val *pg_input_routes(pg_arena *a, const char *text);      /* one route per linked job of an input */
pg_val *pg_route_sections(pg_arena *a, const char *route);   /* {connectivity, read_optimize, modredundant, structures} */
const char *pg_gic_mode(pg_arena *a, const char *route);     /* "read-all", "add", "old", "automatic" or NULL */
