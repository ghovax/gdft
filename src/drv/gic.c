/* Linear bends and RPN expression coordinates for scans and constraints. */
#include "gdft_arena.h"
#include "priv.h"

static double ic_bond(const double *x, int a, int b, double *g, int dof) {
    const double dx = x[3 * a + 0] - x[3 * b + 0];
    const double dy = x[3 * a + 1] - x[3 * b + 1];
    const double dz = x[3 * a + 2] - x[3 * b + 2];
    const double r = sqrt(dx * dx + dy * dy + dz * dz);
    if (g) {
        memset(g, 0, (size_t)dof * sizeof(double));
        if (r > 1e-12) {
            const double inv = 1.0 / r;
            g[3 * a + 0] = dx * inv;
            g[3 * a + 1] = dy * inv;
            g[3 * a + 2] = dz * inv;
            g[3 * b + 0] = -dx * inv;
            g[3 * b + 1] = -dy * inv;
            g[3 * b + 2] = -dz * inv;
        }
    }
    return r;
}

static double ic_angle(const double *x, int a, int b, int c, double *g, int dof) {
    double u[3], v[3];
    for (int k = 0; k < 3; k++)
        u[k] = x[3 * a + k] - x[3 * b + k], v[k] = x[3 * c + k] - x[3 * b + k];
    const double ru = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    const double rv = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (ru < 1e-12 || rv < 1e-12) {
        if (g)
            memset(g, 0, (size_t)dof * sizeof(double));
        return 0.0;
    }
    for (int k = 0; k < 3; k++)
        u[k] /= ru, v[k] /= rv;
    double ct = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    if (ct > 1.0)
        ct = 1.0;
    if (ct < -1.0)
        ct = -1.0;
    const double th = acos(ct);
    if (g) {
        memset(g, 0, (size_t)dof * sizeof(double));
        const double st = sin(th);
        if (st > 1e-8) {
            for (int k = 0; k < 3; k++) {
                const double ga = (ct * u[k] - v[k]) / (ru * st);
                const double gc = (ct * v[k] - u[k]) / (rv * st);
                g[3 * a + k] = ga;
                g[3 * c + k] = gc;
                g[3 * b + k] = -(ga + gc);
            }
        }
    }
    return th;
}

static double ic_dihedral(const double *x, int a, int b, int c, int d, double *g, int dof) {
    double b1[3], b2[3], b3[3], n1[3], n2[3], m1[3];
    for (int k = 0; k < 3; k++) {
        b1[k] = x[3 * b + k] - x[3 * a + k];
        b2[k] = x[3 * c + k] - x[3 * b + k];
        b3[k] = x[3 * d + k] - x[3 * c + k];
    }
    const double rb2 = sqrt(dot3(b2, b2));
    if (rb2 < 1e-12) {
        if (g)
            memset(g, 0, (size_t)dof * sizeof(double));
        return 0.0;
    }
    double b2u[3] = { b2[0] / rb2, b2[1] / rb2, b2[2] / rb2 };
    cross3(b1, b2u, n1);
    cross3(b2u, b3, n2);
    cross3(n1, b2u, m1);
    const double phi = atan2(dot3(m1, n2), dot3(n1, n2));
    if (g) {
        /* Numerical gradient in 1e-5 bohr for robustness across collinear edge cases */
        memset(g, 0, (size_t)dof * sizeof(double));
        const int idx[4] = { a, b, c, d };
        double tmp[4 * 3];
        for (int n = 0; n < 4; n++) {
            for (int k = 0; k < 3; k++) {
                double xp[12], xm[12];
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 3; j++)
                        xp[3 * i + j] = xm[3 * i + j] = x[3 * idx[i] + j];
                xp[3 * n + k] += 1e-5;
                xm[3 * n + k] -= 1e-5;
                const double vp = ic_dihedral(xp, 0, 1, 2, 3, NULL, 12);
                const double vm = ic_dihedral(xm, 0, 1, 2, 3, NULL, 12);
                double dv = vp - vm;
                if (dv > M_PI)
                    dv -= 2.0 * M_PI;
                if (dv < -M_PI)
                    dv += 2.0 * M_PI;
                tmp[3 * n + k] = dv / 2e-5;
            }
        }
        for (int n = 0; n < 4; n++)
            for (int k = 0; k < 3; k++)
                g[3 * idx[n] + k] += tmp[3 * n + k];
    }
    return phi;
} /* Linear bends and RPN expression coordinates for scans and constraints. */
#include "gdft/gdft_gic.h"
#include "gdft_arena.h"
#include "priv.h"

static double ic_linear(const double *x, int a, int b, int c, double *g, int dof) {
    double u[3], v[3];
    for (int k = 0; k < 3; k++)
        u[k] = x[3 * a + k] - x[3 * b + k], v[k] = x[3 * c + k] - x[3 * b + k];
    const double ru = sqrt(dot3(u, u)), rv = sqrt(dot3(v, v));
    if (ru < 1e-12 || rv < 1e-12) {
        if (g)
            memset(g, 0, (size_t)dof * sizeof(double));
        return 0.0;
    }
    double w[3];
    cross3(u, v, w);
    const double cr = sqrt(dot3(w, w));
    const double th = atan2(cr, dot3(u, v));
    if (!g)
        return th;
    memset(g, 0, (size_t)dof * sizeof(double));
    if (cr > 1e-6 * ru * rv) {
        const double ct = dot3(u, v) / (ru * rv);
        const double st = cr / (ru * rv);
        for (int k = 0; k < 3; k++) {
            const double uk = u[k] / ru, vk = v[k] / rv;
            const double ga = (ct * uk - vk) / (ru * st);
            const double gc = (ct * vk - uk) / (rv * st);
            g[3 * a + k] = ga;
            g[3 * c + k] = gc;
            g[3 * b + k] = -(ga + gc);
        }
        return th;
    }
    /* through-linear: analytic gradient is singular, finite differences are exact to first order */
    const int idx[3] = { a, b, c };
    double tmp[3 * 3];
    for (int n = 0; n < 3; n++) {
        for (int k = 0; k < 3; k++) {
            double xp[3 * 3], xm[3 * 3];
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    xp[3 * i + j] = xm[3 * i + j] = x[3 * idx[i] + j];
            xp[3 * n + k] += 1e-5;
            xm[3 * n + k] -= 1e-5;
            double up[3], vp[3];
            for (int j = 0; j < 3; j++)
                up[j] = xp[j] - xp[3 + j], vp[j] = xp[6 + j] - xp[3 + j];
            double um[3], vm[3];
            for (int j = 0; j < 3; j++)
                um[j] = xm[j] - xm[3 + j], vm[j] = xm[6 + j] - xm[3 + j];
            double wp[3], wm[3];
            cross3(up, vp, wp);
            cross3(um, vm, wm);
            const double tp = atan2(sqrt(dot3(wp, wp)), dot3(up, vp));
            const double tm = atan2(sqrt(dot3(wm, wm)), dot3(um, vm));
            tmp[3 * n + k] = (tp - tm) / 2e-5;
        }
    }
    for (int n = 0; n < 3; n++)
        for (int k = 0; k < 3; k++)
            g[3 * idx[n] + k] += tmp[3 * n + k];
    return th;
}

double gdft_gic_prim(int kind, const int *atm, const double *x, int natm, double *g) {
    const int dof = 3 * natm;
    if (kind == 'B')
        return ic_bond(x, atm[0], atm[1], g, dof);
    if (kind == 'A')
        return ic_angle(x, atm[0], atm[1], atm[2], g, dof);
    if (kind == 'L')
        return ic_linear(x, atm[0], atm[1], atm[2], g, dof);
    return ic_dihedral(x, atm[0], atm[1], atm[2], atm[3], g, dof);
}

/* one forward-AD frame over rows [base, base+nx) of the arena gradient stack */
static double mex_run(const gdft_mexop *x, int nx, const double *xyz, int natm, const gdft_mod *mods, int nmods,
    double *vals, double *grad, int dof, int self) {
    int sp = 0;
    for (int i = 0; i < nx; i++) {
        const gdft_mexop *o = &x[i];
        double a, b;
        double *ga, *gb, *go;
        switch (o->op) {
        case MEX_CONST:
            vals[sp] = o->v;
            if (grad)
                memset(grad + (size_t)sp * dof, 0, (size_t)dof * sizeof(double));
            sp++;
            break;
        case MEX_PRIM:
            vals[sp] = gdft_gic_prim(o->kind, o->atm, xyz, natm, grad ? grad + (size_t)sp * dof : NULL);
            sp++;
            break;
        case MEX_REF: {
            const int r = o->atm[0];
            if (!mods || r < 0 || r >= nmods || r == self)
                return NAN;
            vals[sp] = gdft_mex_eval(mods[r].x, mods[r].nx, xyz, natm, mods, nmods, r, grad ? grad + (size_t)sp * dof : NULL);
            sp++;
            break;
        }
#define POP2()                                        \
    b = vals[--sp];                                   \
    a = vals[--sp];                                   \
    ga = grad ? grad + (size_t)sp * dof : NULL;       \
    gb = grad ? grad + (size_t)(sp + 1) * dof : NULL; \
    go = ga
        case MEX_ADD:
            POP2();
            vals[sp] = a + b;
            if (grad)
                for (int k = 0; k < dof; k++)
                    go[k] = ga[k] + gb[k];
            sp++;
            break;
        case MEX_SUB:
            POP2();
            vals[sp] = a - b;
            if (grad)
                for (int k = 0; k < dof; k++)
                    go[k] = ga[k] - gb[k];
            sp++;
            break;
        case MEX_MUL:
            POP2();
            vals[sp] = a * b;
            if (grad)
                for (int k = 0; k < dof; k++)
                    go[k] = b * ga[k] + a * gb[k];
            sp++;
            break;
        case MEX_DIV:
            POP2();
            vals[sp] = a / b;
            if (grad)
                for (int k = 0; k < dof; k++)
                    go[k] = (ga[k] * b - a * gb[k]) / (b * b);
            sp++;
            break;
        case MEX_POW:
            POP2();
            vals[sp] = pow(a, b);
            if (grad) {
                const double da = (a > 0.0) ? b * pow(a, b - 1.0) : NAN;
                const double db = (a > 0.0) ? vals[sp] * log(a) : NAN;
                for (int k = 0; k < dof; k++)
                    go[k] = da * ga[k] + db * gb[k];
            }
            sp++;
            break;
#undef POP2
#define POP1()      \
    a = vals[--sp]; \
    ga = grad ? grad + (size_t)sp * dof : NULL
        case MEX_NEG:
            POP1();
            vals[sp] = -a;
            if (grad)
                for (int k = 0; k < dof; k++)
                    grad[(size_t)sp * dof + k] = -ga[k];
            sp++;
            break;
        case MEX_SQRT:
            POP1();
            vals[sp] = sqrt(a);
            if (grad)
                for (int k = 0; k < dof; k++)
                    grad[(size_t)sp * dof + k] = ga[k] / (2.0 * vals[sp]);
            sp++;
            break;
        case MEX_SIN:
            POP1();
            vals[sp] = sin(a);
            if (grad) {
                const double c = cos(a);
                for (int k = 0; k < dof; k++)
                    grad[(size_t)sp * dof + k] = c * ga[k];
            }
            sp++;
            break;
        case MEX_COS:
            POP1();
            vals[sp] = cos(a);
            if (grad) {
                const double c = -sin(a);
                for (int k = 0; k < dof; k++)
                    grad[(size_t)sp * dof + k] = c * ga[k];
            }
            sp++;
            break;
        case MEX_EXP:
            POP1();
            vals[sp] = exp(a);
            if (grad)
                for (int k = 0; k < dof; k++)
                    grad[(size_t)sp * dof + k] = vals[sp] * ga[k];
            sp++;
            break;
        case MEX_LOG:
            POP1();
            vals[sp] = log(a);
            if (grad)
                for (int k = 0; k < dof; k++)
                    grad[(size_t)sp * dof + k] = ga[k] / a;
            sp++;
            break;
        case MEX_ABS:
            POP1();
            vals[sp] = fabs(a);
            if (grad) {
                const double s = (a > 0.0) - (a < 0.0);
                for (int k = 0; k < dof; k++)
                    grad[(size_t)sp * dof + k] = s * ga[k];
            }
            sp++;
            break;
#undef POP1
        default:
            return NAN;
        }
    }
    if (sp != 1)
        return NAN;
    return vals[0];
}

double gdft_mex_eval(const gdft_mexop *x, int nx, const double *xyz, int natm, const void *mods, int nmods, int self,
    double *g) {
    const int dof = 3 * natm;
    if (!x || nx < 1 || nx > GDFT_MEXPR_OPS || !xyz || natm < 1)
        return NAN;
    double vals[GDFT_MEXPR_OPS];
    if (!g)
        return mex_run(x, nx, xyz, natm, mods, nmods, vals, NULL, dof, self);
    const gdft_mark mk = gdft_arena_mark();
    double *grad = gdft_take((size_t)nx * (size_t)dof * sizeof(double));
    const double v = mex_run(x, nx, xyz, natm, mods, nmods, vals, grad, dof, self);
    if (g)
        memcpy(g, grad, (size_t)dof * sizeof(double));
    gdft_arena_free(mk);
    return v;
}
