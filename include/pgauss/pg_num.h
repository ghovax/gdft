#pragma once
/* Correctly rounded decimal reading without locale, allocation or a copy; Fortran D exponents are accepted. */
#include <stdint.h>

/* the number that starts at p (sign, digits, point, exponent); *next is left at p when there is none */
double pg_atod(const char *p, const char *end, const char **next);
int64_t pg_atoi(const char *p, const char *end, const char **next);
