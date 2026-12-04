#pragma once
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

typedef struct {
    const char *name;
    void (*fn)(void);
} gdft_test_case_t;

#define GDFT_TEST_CASE(fn) { #fn, (fn) }

static inline int gdft_test_run(int argc, char **argv, const gdft_test_case_t *cases, size_t ncases) {
    int list_only = 0;
    const char *filter = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--list") == 0) {
            list_only = 1;
        } else if ((strcmp(argv[i], "--filter") == 0 || strcmp(argv[i], "--case") == 0) && i + 1 < argc) {
            filter = argv[++i];
        } else if (strncmp(argv[i], "--filter=", 9) == 0) {
            filter = argv[i] + 9;
        }
    }
    if (list_only) {
        for (size_t i = 0; i < ncases; i++)
            printf("%s\n", cases[i].name);
        return EXIT_SUCCESS;
    }
    size_t ran = 0;
    for (size_t i = 0; i < ncases; i++) {
        if (filter && strcmp(cases[i].name, filter) != 0)
            continue;
        cases[i].fn();
        ran++;
    }
    if (filter && ran == 0) {
        fprintf(stderr, "FAIL: no test case matching --filter '%s'\n", filter);
        return EXIT_FAILURE;
    }
    return _gdft_nfail ? EXIT_FAILURE : EXIT_SUCCESS;
}

#define GDFT_TEST_RUN(argc, argv, ...)                                                                        \
    do {                                                                                                      \
        static const gdft_test_case_t _gdft_cases[] = { __VA_ARGS__ };                                        \
        return gdft_test_run((argc), (argv), _gdft_cases, sizeof(_gdft_cases) / sizeof(_gdft_cases[0]));      \
    } while (0)
