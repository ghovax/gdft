#pragma once
/* Assertions that report and count; a test file ends with return TEST_END(). */
#include "pgauss.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static int _nfail = 0;

#define ASSERT_TRUE(cond)                                                      \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            _nfail++;                                                          \
        }                                                                      \
    } while (0)
#define ASSERT_EQ(a, b)                                                        \
    do {                                                                       \
        const long long _va = (long long)(a), _vb = (long long)(b);            \
        if (_va != _vb) {                                                      \
            fprintf(stderr, "FAIL %s:%d: %s (%lld) != %s (%lld)\n", __FILE__, __LINE__, #a, _va, #b, _vb); \
            _nfail++;                                                          \
        }                                                                      \
    } while (0)
#define ASSERT_NEAR(a, b, tol)                                                 \
    do {                                                                       \
        const double _va = (double)(a), _vb = (double)(b);                     \
        if (!(fabs(_va - _vb) <= (double)(tol))) {                             \
            fprintf(stderr, "FAIL %s:%d: %s (%.17g) != %s (%.17g)\n", __FILE__, __LINE__, #a, _va, #b, _vb); \
            _nfail++;                                                          \
        }                                                                      \
    } while (0)
#define ASSERT_STR(a, b)                                                       \
    do {                                                                       \
        const char *_va = (a), *_vb = (b);                                     \
        if (!_va || strcmp(_va, _vb)) {                                        \
            fprintf(stderr, "FAIL %s:%d: %s \"%s\" != \"%s\"\n", __FILE__, __LINE__, #a, _va ? _va : "(null)", _vb); \
            _nfail++;                                                          \
        }                                                                      \
    } while (0)
#define TEST_END() (_nfail ? (fprintf(stderr, "%d failed\n", _nfail), 1) : 0)

/* the value at a dotted path, as a number or a string */
#define NUMAT(v, p) pg_f(pg_path((v), (p)))
#define STRAT(v, p) pg_s(pg_path((v), (p)))
#define LENAT(v, p) pg_len(pg_path((v), (p)))
