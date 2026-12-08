/* Generalized internal coordinates: RPN expression operations shared by the
 * input reader (which compiles them) and the drivers (which evaluate them). */
#pragma once
#include <stddef.h>

/** @brief Maximum RPN operations of one expression coordinate. */
enum { GDFT_MEXPR_OPS = 48 };

/** @brief RPN operation codes of an expression coordinate. */
enum {
    MEX_CONST = 1, /**< v holds the literal */
    MEX_PRIM, /**< kind B/A/D/L with 0-based atm[] */
    MEX_REF, /**< atm[0] holds the earlier coordinate's index */
    MEX_ADD,
    MEX_SUB,
    MEX_MUL,
    MEX_DIV,
    MEX_POW,
    MEX_NEG,
    MEX_SQRT,
    MEX_SIN,
    MEX_COS,
    MEX_EXP,
    MEX_LOG,
    MEX_ABS
};

/** @brief One RPN operation of an expression coordinate. */
typedef struct {
    int op; /**< one of MEX_* above */
    int kind; /**< primitive kind for MEX_PRIM */
    int atm[4]; /**< 0-based atoms for MEX_PRIM, coordinate index in atm[0] for MEX_REF */
    double v; /**< literal for MEX_CONST */
} gdft_mexop;

/* Value and, when g is not null, Cartesian gradient of the RPN program x[0..nx)
 * at xyz (natm atoms); g holds dof = 3*natm doubles. nmods and mods give the
 * coordinates MEX_REF steps resolve against. Returns NaN on domain errors. */
/* Value of one B/A/D/L primitive at xyz (natm atoms); gradient into g when not null. */
double gdft_gic_prim(int kind, const int *atm, const double *xyz, int natm, double *g);

/* Evaluate a generalized internal coordinate expression `x` at geometry `xyz` (bohr), optionally writing its Cartesian gradient `g`. */
double gdft_mex_eval(const gdft_mexop *x, int nx, const double *xyz, int natm,
    const void *mods, int nmods, int self, double *g);
