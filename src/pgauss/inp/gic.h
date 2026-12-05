#pragma once
#include "pgauss/pg_inp.h"

/* a formula tree */
enum { GIC_NUM, GIC_REF, GIC_NEG, GIC_BIN, GIC_MATH, GIC_COORD };
typedef struct gnode {
    int kind, nargs;
    double value;
    char op;                 /* '+', '-', '*', '/', '^' for a binary node */
    const char *name;        /* reference (lower case), math function or coordinate function */
    struct gnode *left, *right, **args;
    const char **text;       /* argument texts of a coordinate call */
} gnode;
gnode *pg_gic_tree(pg_arena *a, const char *expression, const char **error);
/* atoms of a coordinate call's arguments: numbers, or text for "*" and Cartesian components */
pg_val *pg_gic_atoms(pg_arena *a, const gnode *call);
const char *pg_gic_component(const char *text); /* "X", "Y", "Z" for a spelling of a component, or NULL */
