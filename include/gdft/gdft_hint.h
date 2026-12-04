/**
 * @file gdft_hint.h
 * @brief Hints to the tools: facts about a path that the static analyzer cannot derive (no code in a normal build) and
 * vectorization requests that only one compiler honours.
 */
#pragma once

#ifdef __clang_analyzer__
#define GDFT_ASSUME(c) ((c) ? (void)0 : __builtin_trap())
#define GDFT_ANALYZER_ZERO(p, bytes) __builtin_memset((p), 0, (bytes))
#else
#define GDFT_ASSUME(c) ((void)0)
#define GDFT_ANALYZER_ZERO(p, bytes) ((void)0)
#endif

/* a loop that gcc vectorizes under this pragma and clang turns down with a warning */
#ifdef __clang__
#define GDFT_SIMD_GCC(...)
#else
#define GDFT_SIMD_GCC(...) _Pragma(#__VA_ARGS__)
#endif
