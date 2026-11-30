#pragma once
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int _gdft_nfail = 0;

#define ASSERT_TRUE(cond)                                                   \
    do {                                                                    \
        if (!(cond)) {                                                      \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            _gdft_nfail++;                                                  \
        }                                                                   \
    } while (0)

#define ASSERT_EQ(a, b)                                                                                    \
    do {                                                                                                   \
        long long _va = (long long)(a), _vb = (long long)(b);                                              \
        if (_va != _vb) {                                                                                  \
            fprintf(stderr, "FAIL %s:%d: %s (%lld) != %s (%lld)\n", __FILE__, __LINE__, #a, _va, #b, _vb); \
            _gdft_nfail++;                                                                                 \
        }                                                                                                  \
    } while (0)

#define ASSERT_NEAR(a, b, tol)                                                      \
    do {                                                                            \
        double _va = (double)(a), _vb = (double)(b), _dt = fabs(_va - _vb);         \
        if (!isfinite(_va) || !isfinite(_vb) || _dt > (double)(tol)) {              \
            fprintf(stderr, "FAIL %s:%d: |%s - %s| = %.6e > %.6e (%.8g vs %.8g)\n", \
                __FILE__, __LINE__, #a, #b, _dt, (double)(tol), _va, _vb);          \
            _gdft_nfail++;                                                          \
        }                                                                           \
    } while (0)
