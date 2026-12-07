#include "../../include/gdft/gdft_trc.h"
#include "gdft/gdft_bcsr.h"
#include "gdft/gdft_align.h"
#include "gdft_arena.h"
#include "gdft_hint.h"
#include "gdft_linalg.h"
#include "gdft_parallel.h"
#include "gdft_scratch.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Shared types of the PM7 NDDO kernels. Atomic units; conventions follow MOPAC (see the Python modules). */
#ifndef GDFT_NDDO_H
#define GDFT_NDDO_H

enum { WIDTH = 9,
    WIDTH2 = 81,
    GEN_ORD = 12 };
/* Atom count below which the work of one molecule is smaller than the hand-off cost of a thread team. */
enum { PAR_NATM = 48 };

/* Resolved thread count of a molecule: the caller passes what gdft.kernels.locate resolved and the kernel decides
 * whether the work justifies it, so no size heuristic lives in Python. */
static inline int nddo_thrs(int64_t atom_count, int nthreads) {
    return atom_count < PAR_NATM ? 1 : nthreads;
}

static const int LMOM[9] __attribute__((unused)) = { 0, 1, 1, 1, 2, 2, 2, 2, 2 };
static const int PROJS[9] __attribute__((unused)) = { 0, 1, -1, 0, 2, 1, 0, -1, -2 };
static const int SH_STARTS[4] __attribute__((unused)) = { 0, 1, 4, 9 };

typedef struct {
    int64_t mpoles, slots;
    const double *wts, *pos, *rad, *coeffs;
} bas_t;

typedef struct {
    int64_t atom_cnt, wid;
    const int64_t *nums, *offs, *cnts, *prin_nums, *coul_bal, *light_ovlp,
        *full_core_attr, *pair_quad, *sat_bonds;
    const double *core_chgs, *slater_expn, *resons, *core_rad, *one_ctr, *gto_amps,
        *gto_expn, *gto_ctrs, *pair_expn, *pair_scls, *corr_amps,
        *corr_expn, *gto_corr_amps, *gto_corr_expn,
        *gto_corr_ctrs, *disp_coeffs, *disp_rad, *disp_elec,
        *sat_coeffs, *cov_rad, *bond_tol, *diff_forms;
    bas_t basis[3]; /* s-p repulsion, s-p attraction, spd */
} atoms_t;

typedef struct {
    double feather_cut, feather_steep, ovlp_cut;
} pair_set_t;

typedef struct {
    double sextic_coeff, gen_scl, gen_expn, gto_cut, contact_scl, contact_limit,
        contact_rat;
} core_const_t;

typedef struct {
    int64_t chgs, mpoles, padded;
    double *x, *y, *z, *w, *rho;
    int64_t *h0; /* multipoles + 1 charge ranges */
    int64_t *start; /* WIDTH2 + 1 ranges into the sparse coefficient list of products (a, b) */
    int64_t *idx;
    double *val;
} chg_t;

typedef struct {
    chg_t *model[3];
} prep_t;

typedef struct {
    int ns, np, wid;
    double dist, monop;
    double xform[WIDTH][WIDTH];
    double reson[WIDTH2]; /* [ns][np] */
    double attr_src[WIDTH2]; /* [ns][ns] */
    double attr_prt[WIDTH2]; /* [np][np] */
    double tensor[WIDTH2 * WIDTH2]; /* [ns][ns][np][np] */
} pair_t;

static inline int64_t pair_idx(int64_t natom, int64_t src, int64_t prt) {
    return src * natom - src * (src + 1) / 2 + prt - src - 1;
}

void prepare(const atoms_t *atoms, prep_t *prepared, int slot);
void ctr_rep(const chg_t *source, const chg_t *partner, int ns, int np, int stride_ns,
    int stride_np, int skip_source, int skip_partner, double dist, double *tensor,
    double *slp);
void core_int(const chg_t *charges, double toward_core, double core_rad, double dist, double *out,
    double *slp);
double expand_prod(const chg_t *charges, int a, int b, const double *inter);
void local_overlap(const int64_t *pr_src, const int64_t *prin_pt,
    const double *exp_src, const double *expn_prt, int ns, int np,
    double dist, int highest, double *out, double *slp);
void local_frame(const double *disp, double dist, int width, const double *forms,
    double xform[WIDTH][WIDTH]);
void local_pair(const atoms_t *atoms, const prep_t *prepared, const pair_set_t *cfg, int64_t source,
    int64_t partner, const double *disp, pair_t *pair, pair_t *slp);
void rot_idx(double *data, int outer, int n, int inner, const double xform[WIDTH][WIDTH],
    int trans);
void pair_to_mol(pair_t *pair);
void pair_offs(const atoms_t *atoms, int64_t *offs);
void nddo_gather(const double *mat, int64_t norb, int64_t row, int64_t col, int rows, int cols,
    double *out);
double pair_crep(const atoms_t *atoms, const core_const_t *csts, int64_t source, int64_t partner,
    double dist, double monop, double mono_slp, double *slp);

#endif

/* Constants and kernels of the pairwise terms added to the SCF energy: dispersion and hydrogen bonds. */
#ifndef GDFT_PM7_TERMS_H
#define GDFT_PM7_TERMS_H

typedef struct {
    double steep, rad_scl, e_scl, cut;
} disp_const_t;

typedef struct {
    double donor_dist, acc_cut, mid_dist, asym_tol, mid_steep,
        contact_dist, contact_steep, range_dist, range_steep, o2_amp,
        o2_expn, o2_dist, tet_ang, tet_tor, trigonal_ang,
        pyr_tor_span, pyr_ang_span, deriv_step;
} bond_const_t;

typedef struct {
    int64_t atom_cnt;
    const double *scls;
    const int64_t *trigonal_nbrs, *terminal, *pyr, *paired, *donors;
    const double *rad;
} sites_t;

double gdft_disp(const atoms_t *atoms, const disp_const_t *csts, const double *xyz,
    double *grad);
double gdft_hbonds(const sites_t *sites, const bond_const_t *csts, const double *xyz,
    double *grad);
void gdft_pair_ints(const atoms_t *atoms, const pair_set_t *cfg, const double *xyz, int nthreads,
    double *core_mat, double *rep, double *monops);
void gdft_coul_ex(const atoms_t *atoms, const double *total, const double *spin, const double *rep,
    int64_t sets, int nthreads, double *output);
double gdft_core_rep(const atoms_t *atoms, const core_const_t *csts, const double *xyz,
    const double *monops);
void gdft_pair_grad(const atoms_t *atoms, const pair_set_t *cfg, const core_const_t *csts,
    const double *xyz, const double *total, const double *spin, int64_t spins,
    double spin_wt, int nthreads, double *grad);
#endif

/* One PM7 molecule as the driver sees it, and the self-consistent field entry points. */
#ifndef GDFT_PM7_MODEL_H
#define GDFT_PM7_MODEL_H

typedef struct {
    int64_t max_iter, diis_space, diis_start, stab_tries, dense_dim, max_sub,
        dav_iter;
    double e_tol, err_tol, damp, hess_step, asym, stab_tol,
        eval_tol, ang, precond_flr;
} scf_set_t;

typedef struct {
    const atoms_t *atoms;
    const sites_t *sites;
    const pair_set_t *pairs;
    const core_const_t *core;
    const disp_const_t *disp;
    const bond_const_t *bonds;
    const scf_set_t *scf;
    const gdft_blas *blas;
    const double *e_1c; /* per orbital */
    const double *hybrid_dips; /* [atom][width][width][3] */
    const double *masses; /* per atom, for the dipole origin of ions */
    const int64_t *trans; /* 1 for transition metals */
    int64_t chg, spins, occ[2];
} model_t;

/* Geometry-dependent quantities shared by every SCF at one geometry. */
typedef struct {
    int64_t atom_cnt, orb_cnt;
    int nthreads;
    const double *xyz;
    double *mat, *rep, *monops;
    double core_rep, disp, hbonds;
} geom_t;

typedef struct {
    double energy, elec;
    int64_t conv, niter;
    double *dens, *vecs, *orb_e, *fock; /* spins blocks; vectors hold one orbital per row */
} state_t;

typedef struct {
    int64_t cap, size, cnt, next;
    double *vecs, *errors, *ovlp;
} diis_t;

/* The buffers of diis_alloc, geom_build, and state_alloc live in the arena until the caller's mark. */
void diis_alloc(diis_t *diis, int64_t cap, int64_t size);
void diis_push(diis_t *diis, const double *vec, const double *error);
void diis_xtrap(const gdft_blas *blas, const diis_t *diis, double *output);

void geom_build(const model_t *model, const double *xyz, int nthreads, geom_t *geom);
void state_alloc(const model_t *model, state_t *state);

/* Converge from `densities`, then follow negative orbital-rotation curvatures down to a minimum. */
void scf_run(const model_t *model, const geom_t *geom, const double *dens, int64_t stab_tries,
    state_t *state);
void scf_init_dens(const model_t *model, double *dens);
void fock_mats(const model_t *model, const geom_t *geom, const double *dens, double *fock);
void orb_dens(const model_t *model, const double *vecs, double *dens);
static void diag(const model_t *model, int64_t norb, const double *fock, double *vecs, double *energies);
void tot_grad(const model_t *model, const double *xyz, const double *dens, int nthreads,
    double *grad);

/* Lowest eigenpair of the orbital-rotation Hessian and the orbitals rotated by `angle` along it (rows). */
double low_rot(const model_t *model, const geom_t *geom, const double *vecs,
    const double *mo_eps, double angle, double *rot);

static inline void mul(const gdft_blas *blas, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
    const double *a, const double *b, double *c) {
    if (m == 0 || n == 0)
        return;
    if (k == 0) {
        memset(c, 0, (size_t)(m * n) * sizeof(double));
        return;
    }
    blas->dgemm(ROW_MAJOR, trans_a ? TRANS : NO_TRANS, trans_b ? TRANS : NO_TRANS, m, n, k, 1.0, a,
        trans_a ? m : k, b, trans_b ? k : n, 0.0, c, n);
}

static inline double dot_prod(const double *a, const double *b, int64_t n) {
    double total = 0.0;
    _Pragma("omp simd reduction(+ : total)") for (int64_t i = 0; i < n; i++) total += a[i] * b[i];
    return total;
}
#endif

/* PM7 core-core repulsion (MOPAC ccrep). */

static double core_gto(const atoms_t *atoms, int64_t atom, double chg_prod, double dist, int extra_terms,
    double cut, double *slp) {
    double total = 0.0;
    for (int term = -1; term < extra_terms; term++) {
        const int64_t idx = 4 * atom + (term > 0 ? term : 0);
        const double off = dist - atoms->gto_ctrs[idx];
        const double arg = atoms->gto_expn[idx] * off * off;
        if (arg <= cut) {
            const double value = chg_prod / dist * atoms->gto_amps[idx] * exp(-arg);
            total += value;
            *slp -= value * (1.0 / dist + 2.0 * atoms->gto_expn[idx] * off);
        }
    }
    return total;
}

/* Core-core repulsion of one pair; slope receives its derivative in the distance when given. */
double pair_crep(const atoms_t *atoms, const core_const_t *csts, int64_t src, int64_t prt,
    double dist, double monop, double monop_slp, double *slp) {
    const double chg_prod = atoms->core_chgs[src] * atoms->core_chgs[prt];
    const double nuc = chg_prod * monop, nuclear_slp = chg_prod * monop_slp;
    const int64_t pair = src * atoms->atom_cnt + prt;
    const int gen = atoms->pair_scls[pair] == 0.0;
    double e, deriv;
    if (gen) {
        const double screen = csts->gen_scl * exp(-csts->gen_expn * dist);
        const double scr = screen * nuc;
        e = fabs(scr) + nuc;
        deriv = copysign(1.0, scr) * screen * (nuclear_slp - csts->gen_expn * nuc) + nuclear_slp;
    } else {
        const double square = dist * dist;
        const int quad = atoms->pair_quad[pair] != 0;
        const double decay = quad ? square : dist + csts->sextic_coeff * square * square * square;
        const double decay_slp = quad ? 2.0 * dist : 1.0 + 6.0 * csts->sextic_coeff * square * square * dist;
        const double off = dist - atoms->gto_corr_ctrs[pair];
        const double screen = 2.0 * atoms->pair_scls[pair] * exp(-atoms->pair_expn[pair] * decay);
        const double corr = atoms->corr_amps[pair] * exp(-atoms->corr_expn[pair] * dist);
        const double gto = atoms->gto_corr_amps[pair] * exp(-atoms->gto_corr_expn[pair] * off * off);
        const double fac = 1.0 + screen + corr + gto;
        const double fac_slp = -screen * atoms->pair_expn[pair] * decay_slp - corr * atoms->corr_expn[pair] - gto * 2.0 * atoms->gto_corr_expn[pair] * off;
        e = nuc * fac;
        deriv = nuclear_slp * fac + nuc * fac_slp;
    }
    const int extra_terms = gen ? 4 : 0;
    e += core_gto(atoms, src, chg_prod, dist, extra_terms, csts->gto_cut,
        &deriv);
    e += core_gto(atoms, prt, chg_prod, dist, extra_terms, csts->gto_cut,
        &deriv);
    const double rat = dist / (pow(atoms->nums[src], 0.3333) + pow(atoms->nums[prt], 0.3333));
    if (rat < csts->contact_rat) {
        const double square = rat * rat, h3 = square * square;
        const double contact = csts->contact_scl / (h3 * h3 * h3);
        e += contact < csts->contact_limit ? contact : csts->contact_limit;
        if (contact < csts->contact_limit)
            deriv -= 12.0 * contact / dist;
    }
    if (slp)
        *slp = deriv;
    return e;
}

double gdft_core_rep(const atoms_t *atoms, const core_const_t *csts, const double *xyz,
    const double *monops) {
    GDFT_SPAN_FN("nddo");
    double e = 0.0;
    const int64_t na_rep = atoms->atom_cnt;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) reduction(+ : e) if (na_rep >= PAR_NATM)
#endif
    for (int64_t src = 0; src < na_rep; src++)
        for (int64_t prt = src + 1; prt < atoms->atom_cnt; prt++) {
            double square = 0.0;
            for (int axis = 0; axis < 3; axis++) {
                const double d = xyz[3 * prt + axis] - xyz[3 * src + axis];
                square += d * d;
            }
            e += pair_crep(atoms, csts, src, prt, sqrt(square),
                monops[src * atoms->atom_cnt + prt], 0.0, NULL);
        }
    return e;
}

/* Pulay DIIS: extrapolate the stored vectors with the coefficients minimizing the error subject to unit sum. */

void diis_alloc(diis_t *diis, int64_t cap_vecs, int64_t size) {
    diis->cap = cap_vecs;
    diis->size = size;
    diis->cnt = diis->next = 0;
    diis->vecs = gdft_take((size_t)(cap_vecs * size) * sizeof(double));
    diis->errors = gdft_take((size_t)(cap_vecs * size) * sizeof(double));
    diis->ovlp = gdft_take_zeros((size_t)(cap_vecs * cap_vecs) * sizeof(double));
}

void diis_push(diis_t *diis, const double *vec, const double *error) {
    const int64_t slot = diis->next, size = diis->size;
    memcpy(diis->vecs + slot * size, vec, (size_t)size * sizeof(double));
    memcpy(diis->errors + slot * size, error, (size_t)size * sizeof(double));
    if (diis->cnt < diis->cap)
        diis->cnt++;
    diis->next = (slot + 1) % diis->cap;
    for (int64_t i = 0; i < diis->cnt; i++)
        diis->ovlp[slot * diis->cap + i] = diis->ovlp[i * diis->cap + slot] = dot_prod(diis->errors + i * size, error, size);
}

/* The bordered system is solved by its pseudo-inverse, dropping eigenvalues below 1e-6 of the largest: that is the
 * noise floor of the single-precision commutator overlaps, so a smaller cutoff would divide by rounding error. */
void diis_xtrap(const gdft_blas *blas, const diis_t *diis, double *output) {
    const int64_t count = diis->cnt, n = count + 1, size = diis->size;
    const gdft_mark mark = gdft_arena_mark();
    double *system = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *coeffs = gdft_take_zeros((size_t)count * sizeof(double));
    double scl = 0.0;
    for (int64_t i = 0; i < count; i++)
        for (int64_t j = 0; j < count; j++) {
            const double value = fabs(diis->ovlp[i * diis->cap + j]);
            if (value > scl)
                scl = value;
        }
    if (!(scl > 0.0))
        scl = 1.0;
    for (int64_t i = 0; i < count; i++) {
        for (int64_t j = 0; j < count; j++)
            system[i * n + j] = diis->ovlp[i * diis->cap + j] / scl;

        system[i * n + count] = system[count * n + i] = -1.0;
    }
    double *sys_d = gdft_take((size_t)(n * n) * sizeof(double));
    double *val_d = gdft_take((size_t)n * sizeof(double));
    for (int64_t i = 0; i < n * n; i++)
        sys_d[i] = (double)system[i];
    for (int64_t i = 0; i < count; i++)
        sys_d[i * n + i] += 1e-9;
    gdft_eigh(blas, n, sys_d, val_d);
    double maxd = 0.0;
    for (int64_t k = 0; k < n; k++)
        if (fabs(val_d[k]) > maxd)
            maxd = fabs(val_d[k]);
    for (int64_t k = 0; k < n; k++) {
        if (fabs(val_d[k]) <= 1.0e-10 * maxd)
            continue;
        const double proj = -sys_d[k * n + count] / val_d[k];
        for (int64_t i = 0; i < count; i++)
            coeffs[i] += (double)(proj * sys_d[k * n + i]);
    }
    memset(output, 0, (size_t)size * sizeof(double));
    double csum = 0.0;
    for (int64_t i = 0; i < count; i++)
        csum += coeffs[i];
    if (fabs(csum) > 1e-6)
        for (int64_t i = 0; i < count; i++)
            coeffs[i] /= csum;
    for (int64_t i = 0; i < count; i++) {
        const double wt = coeffs[i], *restrict vec = diis->vecs + i * size;
        for (int64_t e = 0; e < size; e++)
            output[e] += wt * vec[e];
    }
    gdft_arena_free(mark);
}

/* PM7 pairwise dispersion and its gradient. */

double gdft_disp(const atoms_t *atoms, const disp_const_t *csts, const double *xyz,
    double *grad) {
    GDFT_SPAN_FN("nddo");
    const int64_t natom = atoms->atom_cnt;
    const gdft_mark mark = gdft_arena_mark();
    int64_t *bonds = gdft_take_zeros((size_t)natom * sizeof(int64_t));
    double *zeff = gdft_take((size_t)natom * sizeof(double));
    for (int64_t src = 0; src < natom; src++)
        for (int64_t prt = 0; prt < src; prt++) {
            double square = 0.0;
            for (int axis = 0; axis < 3; axis++) {
                const double d = xyz[3 * src + axis] - xyz[3 * prt + axis];
                square += d * d;
            }
            const double limit = atoms->bond_tol[src * natom + prt] * (atoms->cov_rad[src] + atoms->cov_rad[prt]);
            if (square < limit * limit && (bonds[src] > bonds[prt] ? bonds[src] : bonds[prt]) < 15) {
                bonds[src]++;
                bonds[prt]++;
            }
        }
    for (int64_t atom = 0; atom < natom; atom++)
        zeff[atom] = atoms->sat_bonds[atom] > 0 && bonds[atom] == atoms->sat_bonds[atom]
            ? atoms->sat_coeffs[atom]
            : atoms->disp_coeffs[atom];
    memset(grad, 0, (size_t)(3 * natom) * sizeof(double));
    double e = 0.0;
    for (int64_t src = 0; src < natom; src++) {
        const double h0 = zeff[src];
        if (h0 == 0.0)
            continue;
        for (int64_t prt = src + 1; prt < natom; prt++) {
            const double h1 = zeff[prt];
            double disp[3], square = 0.0;
            for (int axis = 0; axis < 3; axis++) {
                disp[axis] = xyz[3 * prt + axis] - xyz[3 * src + axis];
                square += disp[axis] * disp[axis];
            }
            const double dist = sqrt(square);
            if (h1 == 0.0 || dist >= csts->cut)
                continue;
            const double es = atoms->disp_elec[src], ep = atoms->disp_elec[prt];
            const double coeff = 2.0 * pow(h0 * h0 * (h1 * h1) * es * ep, 1.0 / 3.0) / (pow(h0 * (ep * ep), 1.0 / 3.0) + pow(h1 * (es * es), 1.0 / 3.0));
            const double rs = atoms->disp_rad[src], rp = atoms->disp_rad[prt];
            const double ref = csts->rad_scl * 2.0 * (rs * rs * rs + rp * rp * rp) / (rs * rs + rp * rp);
            const double damp = 1.0 / (1.0 + exp(-csts->steep * (dist / ref - 1.0)));
            const double damp_slp = csts->steep / ref * damp * (1.0 - damp);
            const double sixth = square * square * square;
            e += -csts->e_scl * coeff * damp / sixth;
            const double slp = -csts->e_scl * coeff * (damp_slp / sixth - 6.0 * damp / (sixth * dist));
            for (int axis = 0; axis < 3; axis++) {
                const double frc = slp / dist * disp[axis];
                grad[3 * prt + axis] += frc;
                grad[3 * src + axis] -= frc;
            }
        }
    }
    gdft_arena_free(mark);
    return e;
}

/* PM7 entry points: single points, gradients, dipoles, and the finite-difference Hessian. */

void tot_grad(const model_t *model, const double *xyz, const double *dens, int nthreads,
    double *grad) {
    const int64_t natom = model->atoms->atom_cnt, norb = model->atoms->offs[natom], square = norb * norb;
    nthreads = nddo_thrs(natom, nthreads);
    const gdft_mark mark = gdft_arena_mark();
    double *total = gdft_take((size_t)square * sizeof(double));
    double *spin = gdft_take((size_t)(model->spins * square) * sizeof(double));
    double *term = gdft_take((size_t)(3 * natom) * sizeof(double));
    for (int64_t i = 0; i < square; i++)
        total[i] = model->spins == 1 ? dens[i] : dens[i] + dens[square + i];
    for (int64_t i = 0; i < model->spins * square; i++)
        spin[i] = model->spins == 1 ? 0.5 * dens[i] : dens[i];
    gdft_pair_grad(model->atoms, model->pairs, model->core, xyz, total, spin, model->spins,
        model->spins == 1 ? 2.0 : 1.0, nthreads, grad);
    gdft_disp(model->atoms, model->disp, xyz, term);
    for (int64_t i = 0; i < 3 * natom; i++)
        grad[i] += term[i];
    gdft_hbonds(model->sites, model->bonds, xyz, term);
    for (int64_t i = 0; i < 3 * natom; i++)
        grad[i] += term[i];
    gdft_arena_free(mark);
}

/* Net atomic charges plus every atom's hybridization dipole; ions are taken about their center of mass (MOPAC). */
static void dip_mom(const model_t *model, const double *xyz, const double *dens, double *dip) {
    const atoms_t *atoms = model->atoms;
    const int64_t natom = atoms->atom_cnt, norb = atoms->offs[natom], width = atoms->wid;
    double ctr[3] = { 0.0, 0.0, 0.0 }, mass = 0.0;
    if (model->chg) {
        for (int64_t atom = 0; atom < natom; atom++) {
            mass += model->masses[atom];
            for (int axis = 0; axis < 3; axis++)
                ctr[axis] += model->masses[atom] * xyz[3 * atom + axis];
        }
        for (int axis = 0; axis < 3; axis++)
            ctr[axis] /= mass;
    }
    memset(dip, 0, 3 * sizeof(double));
    for (int64_t atom = 0; atom < natom; atom++) {
        const int64_t start = atoms->offs[atom], count = atoms->cnts[atom];
        double charge = atoms->core_chgs[atom];
        for (int64_t a = 0; a < count; a++)
            for (int64_t b = 0; b < count; b++) {
                double total = dens[(start + a) * norb + start + b];
                if (model->spins == 2)
                    total += dens[norb * norb + (start + a) * norb + start + b];
                if (a == b)
                    charge -= total;
                for (int axis = 0; axis < 3; axis++)
                    dip[axis] -= total * model->hybrid_dips[((atom * width + a) * width + b) * 3 + axis];
            }
        for (int axis = 0; axis < 3; axis++)
            dip[axis] += charge * (xyz[3 * atom + axis] - ctr[axis]);
    }
}

/* One single point. `restart` may be NULL (atomic-population guess); `gradient` may be NULL. Coefficients are returned
 * with orbitals as columns. summary = {energy, electronic, core repulsion, dispersion, hydrogen bonds}. */
void gdft_pm7_run(const model_t *model, const double *xyz, const double *restart, int nthreads, double *summary,
    double *dens, double *coeffs, double *mo_eps, double *fock, double *dip,
    double *grad, int64_t *converged, int64_t *iters) {
    GDFT_SPAN_FN("nddo");
    const int64_t natom = model->atoms->atom_cnt, norb = model->atoms->offs[natom], square = norb * norb;
    const size_t size = (size_t)(model->spins * square) * sizeof(double);
    nthreads = nddo_thrs(natom, nthreads);
    const gdft_mark mark = gdft_arena_mark();
    geom_t geom;
    geom_build(model, xyz, nthreads, &geom);
    state_t state;
    state_alloc(model, &state);
    double *init = gdft_take(size);
    if (restart)
        memcpy(init, restart, size);
    else
        scf_init_dens(model, init);
    scf_run(model, &geom, init, model->scf->stab_tries, &state);
    if (state.conv && norb >= 256 && model->scf->stab_tries == 0 && (coeffs || mo_eps))
        diag(model, norb, state.fock, state.vecs, state.orb_e);
    summary[0] = state.energy;
    summary[1] = state.elec;
    summary[2] = geom.core_rep;
    summary[3] = geom.disp;
    summary[4] = geom.hbonds;
    if (dens)
        memcpy(dens, state.dens, size);
    if (fock)
        memcpy(fock, state.fock, size);
    if (mo_eps)
        memcpy(mo_eps, state.orb_e, (size_t)(model->spins * norb) * sizeof(double));
    if (coeffs) {
        for (int64_t s = 0; s < model->spins; s++)
            for (int64_t i = 0; i < norb; i++)
                for (int64_t k = 0; k < norb; k++)
                    coeffs[s * square + i * norb + k] = state.vecs[s * square + k * norb + i];
    }
    dip_mom(model, xyz, state.dens, dip);
    if (grad)
        tot_grad(model, xyz, state.dens, nthreads, grad);
    *converged = state.conv;
    *iters = state.niter;
    gdft_arena_free(mark);
}

typedef struct {
    const model_t *model;
    const double *xyz, *dens;
    double *hess;
    int64_t next;
} hess_task_t;

static void hess_wrk(void *ctx, int thr) {
    (void)thr;
    hess_task_t *task = ctx;
    const model_t *model = task->model;
    const int64_t natom = model->atoms->atom_cnt, dim = 3 * natom;
    const double step = model->scf->hess_step;
    const gdft_mark mark = gdft_arena_mark();
    double *shft = gdft_take((size_t)dim * sizeof(double));
    double *forward = gdft_take((size_t)dim * sizeof(double));
    double *backward = gdft_take((size_t)dim * sizeof(double));
    state_t state;
    state_alloc(model, &state);
    FOR_EACH(idx, task->next, dim) {
        for (int side = 0; side < 2; side++) {
            memcpy(shft, task->xyz, (size_t)dim * sizeof(double));
            shft[idx] += side ? -step : step;
            const gdft_mark disp = gdft_arena_mark();
            geom_t geom;
            geom_build(model, shft, 1, &geom);
            scf_run(model, &geom, task->dens, 0, &state);
            tot_grad(model, shft, state.dens, 1, side ? backward : forward);
            gdft_arena_free(disp);
        }
        for (int64_t k = 0; k < dim; k++)
            task->hess[idx * dim + k] = (forward[k] - backward[k]) / (2.0 * step);
    }
    gdft_arena_free(mark);
}

/* Symmetrized central differences of the gradient; each displacement restarts from the stable base densities, so it
 * needs no stability analysis. Displacements run in parallel, each single-threaded. */
void gdft_pm7_hess(const model_t *model, const double *xyz, const double *dens, int nthreads,
    double *hess) {
    GDFT_SPAN_FN("nddo");
    const int64_t dim = 3 * model->atoms->atom_cnt;
    const int blas_thrs = model->blas->get_threads ? model->blas->get_threads() : 0;
    if (nthreads > 1 && model->blas->set_threads)
        model->blas->set_threads(1);
    hess_task_t task = { model, xyz, dens, hess, 0 };
    parallel_run(nthreads, hess_wrk, &task);
    if (nthreads > 1 && model->blas->set_threads)
        model->blas->set_threads(blas_thrs);
    for (int64_t i = 0; i < dim; i++)
        for (int64_t j = 0; j < i; j++)
            hess[i * dim + j] = hess[j * dim + i] = 0.5 * (hess[i * dim + j] + hess[j * dim + i]);
}

/* Lowest orbital-rotation curvature of a converged state (coefficients with orbitals as columns) and the
 * coefficients rotated by `angle` along its eigenvector. */
double gdft_pm7_lrot(const model_t *model, const double *xyz, const double *coeffs,
    const double *mo_eps, double angle, int nthreads, double *rot) {
    GDFT_SPAN_FN("nddo");
    const int64_t natom = model->atoms->atom_cnt, norb = model->atoms->offs[natom], square = norb * norb;
    const size_t size = (size_t)(model->spins * square) * sizeof(double);
    nthreads = nddo_thrs(natom, nthreads);
    const gdft_mark mark = gdft_arena_mark();
    double *vecs = gdft_take(size), *turned = gdft_take(size);
    for (int64_t s = 0; s < model->spins; s++)
        for (int64_t i = 0; i < norb; i++)
            for (int64_t k = 0; k < norb; k++)
                vecs[s * square + k * norb + i] = coeffs[s * square + i * norb + k];
    geom_t geom;
    geom_build(model, xyz, nthreads, &geom);
    const double curv = low_rot(model, &geom, vecs, mo_eps, angle, turned);
    for (int64_t s = 0; s < model->spins; s++)
        for (int64_t i = 0; i < norb; i++)
            for (int64_t k = 0; k < norb; k++)
                rot[s * square + i * norb + k] = turned[s * square + k * norb + i];
    gdft_arena_free(mark);
    return curv;
}

/* G[total, spin] plus the core Hamiltonian for every spin density (closed shells store the total). */
void gdft_pm7_fock(const model_t *model, const double *mat, const double *rep, const double *dens,
    int nthreads, double *fock) {
    GDFT_SPAN_FN("nddo");
    const int64_t natom = model->atoms->atom_cnt, norb = model->atoms->offs[natom];
    geom_t geom = { natom, norb, nthreads, NULL, (double *)mat, (double *)rep, NULL, 0.0, 0.0, 0.0 };
    fock_mats(model, &geom, dens, fock);
}

void gdft_pm7_grad(const model_t *model, const double *xyz, const double *dens, int nthreads,
    double *grad) {
    GDFT_SPAN_FN("nddo");
    tot_grad(model, xyz, dens, nthreads, grad);
}

void gdft_pm7_1c(const model_t *model, double *mat) {
    GDFT_SPAN_FN("nddo");
    const int64_t norb = model->atoms->offs[model->atoms->atom_cnt];
    for (int64_t i = 0; i < norb; i++)
        mat[i * norb + i] += model->e_1c[i];
}

/* Coulomb and exchange contraction of the one- and two-center integrals. */

#define INLINE static inline __attribute__((always_inline))

/* One block (ab|cd): J_source += W P_cd, J_partner += W^T P_ab for the totals of every set, K_ac += W_abcd S_bd. */
INLINE void fock_blk(const int ns, const int np, const double *restrict w, int64_t sets, const double *tot_src,
    const double *tot_prt, const double *spin_cross, double *coul_src,
    double *coul_prt, double *ex) {
    for (int64_t set = 0; set < sets; set++) {
        const double *restrict ps = tot_src + set * WIDTH2, *restrict pp = tot_prt + set * WIDTH2;
        const double *restrict cross = spin_cross + set * WIDTH2;
        double js[WIDTH2], jp[WIDTH2], k[WIDTH2];
        GDFT_ANALYZER_ZERO(js, sizeof(js));
        memset(jp, 0, (size_t)(np * np) * sizeof(double));
        memset(k, 0, (size_t)(ns * np) * sizeof(double));
        for (int a = 0; a < ns; a++)
            for (int b = 0; b < ns; b++) {
                const double *restrict blk = w + (size_t)(a * ns + b) * np * np;
                const double wt = ps[a * ns + b];
                double sum = 0.0;
                _Pragma("omp simd reduction(+ : sum)") for (int cd = 0; cd < np * np; cd++) {
                    sum += blk[cd] * pp[cd];
                    jp[cd] += blk[cd] * wt;
                }
                js[a * ns + b] = sum;
                for (int c = 0; c < np; c++) {
                    double value = 0.0;
                    _Pragma("omp simd reduction(+ : value)") for (int d = 0; d < np; d++) value += blk[c * np + d] * cross[b * np + d];
                    k[a * np + c] += value;
                }
            }
        for (int i = 0; i < ns * ns; i++)
            coul_src[set * WIDTH2 + i] += js[i];
        for (int i = 0; i < np * np; i++)
            coul_prt[set * WIDTH2 + i] += jp[i];
        for (int i = 0; i < ns * np; i++)
            ex[set * WIDTH2 + i] = k[i];
    }
}

/* Four single-precision lanes: sixteen bytes, the width the s-p ket path assumes. */
typedef double f32x4_t __attribute__((vector_size(32)));
#ifdef __clang__
#define SHUFFLE(a, b, i, j, k, l) __builtin_shufflevector(a, b, i, j, k, l)
#else
/* GCC selects four lanes of a and b by one 4-int vector, so the mask is int and not long long. */
typedef long long mask_t __attribute__((vector_size(32)));
#define SHUFFLE(a, b, i, j, k, l) __builtin_shuffle(a, b, (mask_t) { i, j, k, l })
#endif

INLINE f32x4_t load(const double *src) {
    f32x4_t value;
    __builtin_memcpy(&value, src, sizeof value);
    return value;
}

/* The lane sums of four vectors, as one vector. */
INLINE f32x4_t lane_sums(f32x4_t a, f32x4_t b, f32x4_t c, f32x4_t d) {
    const f32x4_t h0 = SHUFFLE(a, b, 0, 4, 2, 6) + SHUFFLE(a, b, 1, 5, 3, 7);
    const f32x4_t h1 = SHUFFLE(c, d, 0, 4, 2, 6) + SHUFFLE(c, d, 1, 5, 3, 7);
    return SHUFFLE(h0, h1, 0, 1, 4, 5) + SHUFFLE(h0, h1, 2, 3, 6, 7);
}

/* fock_blk for an s-p ket (np = 4): each row (ab|c.) is one vector, so J, J^T, and K are all vertical products. */
INLINE void fock_blk4(const int ns, const double *restrict w, int64_t sets, const double *tot_src,
    const double *tot_prt, const double *spin_cross, double *coul_src,
    double *coul_prt, double *ex) {
    for (int64_t set = 0; set < sets; set++) {
        const double *restrict ps = tot_src + set * WIDTH2, *restrict pp = tot_prt + set * WIDTH2;
        const double *restrict cross = spin_cross + set * WIDTH2;
        double *restrict js = coul_src + set * WIDTH2;
        const f32x4_t p0 = load(pp), p1 = load(pp + 4), p2 = load(pp + 8), p3 = load(pp + 12);
        f32x4_t j0 = { 0 }, j1 = { 0 }, j2 = { 0 }, j3 = { 0 };
        for (int a = 0; a < ns; a++) {
            f32x4_t k0 = { 0 }, k1 = { 0 }, k2 = { 0 }, k3 = { 0 };
            f32x4_t coul[WIDTH];
            for (int b = 0; b < ns; b++) {
                const double *restrict blk = w + (size_t)(a * ns + b) * 16;
                const f32x4_t r0 = load(blk), r1 = load(blk + 4), r2 = load(blk + 8), r3 = load(blk + 12);
                const f32x4_t spin = load(cross + 4 * b);
                const double wt = ps[a * ns + b];
                coul[b] = r0 * p0 + r1 * p1 + r2 * p2 + r3 * p3;
                j0 += r0 * wt, j1 += r1 * wt, j2 += r2 * wt, j3 += r3 * wt;
                k0 += r0 * spin, k1 += r1 * spin, k2 += r2 * spin, k3 += r3 * spin;
            }
            if (ns == 4) {
                const f32x4_t sums = load(js + 4 * a) + lane_sums(coul[0], coul[1], coul[2], coul[3]);
                __builtin_memcpy(js + 4 * a, &sums, sizeof sums);
            } else {
                for (int b = 0; b < ns; b++)
                    js[a * ns + b] += coul[b][0] + coul[b][1] + coul[b][2] + coul[b][3];
            }
            const f32x4_t row = lane_sums(k0, k1, k2, k3);
            __builtin_memcpy(ex + set * WIDTH2 + 4 * a, &row, sizeof row);
        }
        double *restrict jp = coul_prt + set * WIDTH2;
        const f32x4_t t0 = load(jp) + j0, t1 = load(jp + 4) + j1, t2 = load(jp + 8) + j2, t3 = load(jp + 12) + j3;
        __builtin_memcpy(jp, &t0, sizeof t0);
        __builtin_memcpy(jp + 4, &t1, sizeof t1);
        __builtin_memcpy(jp + 8, &t2, sizeof t2);
        __builtin_memcpy(jp + 12, &t3, sizeof t3);
    }
}

static void fock_dispatch(int ns, int np, const double *w, int64_t sets, const double *ts, const double *tp,
    const double *cross, double *js, double *jp, double *k) {
#define CASE(S, P)                                         \
    case (S) * 16 + (P):                                   \
        fock_blk(S, P, w, sets, ts, tp, cross, js, jp, k); \
        break;
    switch (ns * 16 + np) {
        CASE(1, 1)
        CASE(4, 1)
        CASE(1, 9)
        CASE(9, 1)
        CASE(4, 9)
        CASE(9, 9)
    case 1 * 16 + 4:
        fock_blk4(1, w, sets, ts, tp, cross, js, jp, k);
        break;
    case 4 * 16 + 4:
        fock_blk4(4, w, sets, ts, tp, cross, js, jp, k);
        break;
    case 9 * 16 + 4:
        fock_blk4(9, w, sets, ts, tp, cross, js, jp, k);
        break;
    default:
        fock_blk(ns, np, w, sets, ts, tp, cross, js, jp, k);
    }
#undef CASE
}

void nddo_gather(const double *mat, int64_t norb, int64_t row, int64_t col, int rows, int cols,
    double *out) {
    for (int a = 0; a < rows; a++)
        memcpy(out + a * cols, mat + (row + a) * norb + col, (size_t)cols * sizeof(double));
}

typedef struct {
    const atoms_t *atoms;
    const double *spin, *rep, *pack;
    const int64_t *offs;
    int64_t sets;
    double *out, *accs, *bufs;
    int64_t next;
} fock_task_t;

static void fock_wrk(void *ctx, int thr) {
    fock_task_t *task = ctx;
    const atoms_t *atoms = task->atoms;
    const int64_t natom = atoms->atom_cnt, norb = atoms->offs[natom], width = atoms->wid, sets = task->sets;
    const int64_t square = norb * norb, stride = natom * sets * WIDTH2;
    const double *packed = task->pack, *spin = task->spin;
    double *acc = task->accs + (size_t)thr * stride;
    memset(acc, 0, (size_t)stride * sizeof(double));
    double *cross = task->bufs + (size_t)thr * 2 * sets * WIDTH2, *ex = cross + sets * WIDTH2;
    FOR_EACH(source, task->next, natom) {
        const int ns = (int)atoms->cnts[source];
        const int64_t h0 = atoms->offs[source];
        const double *restrict one = atoms->one_ctr + (size_t)source * width * width * width * width;
        for (int64_t set = 0; set < sets; set++) {
            const double *restrict dens = packed + (source * sets + set) * WIDTH2;
            double *restrict out = acc + (source * sets + set) * WIDTH2;
            for (int a = 0; a < ns; a++)
                for (int b = 0; b < ns; b++) {
                    double coul = 0.0, swp = 0.0;
                    for (int c = 0; c < ns; c++)
                        for (int d = 0; d < ns; d++) {
                            coul += one[((a * width + b) * width + c) * width + d] * dens[c * ns + d];
                            swp += one[((a * width + c) * width + b) * width + d] * spin[set * square + (h0 + c) * norb + h0 + d];
                        }
                    out[a * ns + b] += coul - swp;
                }
        }
        for (int64_t prt = source + 1; prt < natom; prt++) {
            const int np = (int)atoms->cnts[prt];
            const int64_t h1 = atoms->offs[prt];
            for (int64_t set = 0; set < sets; set++)
                nddo_gather(spin + set * square, norb, h0, h1, ns, np, cross + set * WIDTH2);
            fock_dispatch(ns, np, task->rep + task->offs[pair_idx(natom, source, prt)], sets,
                packed + source * sets * WIDTH2, packed + prt * sets * WIDTH2, cross,
                acc + source * sets * WIDTH2, acc + prt * sets * WIDTH2, ex);
            for (int64_t set = 0; set < sets; set++) {
                double *out = task->out + set * square;
                for (int a = 0; a < ns; a++)
                    for (int c = 0; c < np; c++)
                        out[(h0 + a) * norb + h1 + c] = out[(h1 + c) * norb + h0 + a] = -ex[set * WIDTH2 + a * np + c];
            }
        }
    }
}

/* output_s = G[total_s, spin_s] for `sets` symmetric density pairs at once. */
void gdft_coul_ex(const atoms_t *atoms, const double *total, const double *spin, const double *rep,
    int64_t sets, int nthreads, double *output) {
    GDFT_SPAN_FN("nddo");
    const int64_t natom = atoms->atom_cnt, norb = atoms->offs[natom], npair = natom * (natom - 1) / 2;
    const int64_t square = norb * norb, stride = natom * sets * WIDTH2;
    nthreads = nddo_thrs(natom, nthreads);
    /* one block: packed diagonal totals, per-thread accumulators and cross/exchange buffers; the pair offsets are
     * int64 indices, so they come from their own slot rather than from the float block. */
    const size_t len = (size_t)(stride + nthreads * (stride + 2 * sets * WIDTH2));
    double *mem = gdft_scr(0, len * sizeof(double));
    int64_t *offs = gdft_scr(1, (size_t)(npair + 1) * sizeof(int64_t));
    pair_offs(atoms, offs);
    double *packed = mem, *acc = packed + stride, *bufs = acc + nthreads * stride;
    memset(output, 0, (size_t)(sets * square) * sizeof(double));
    for (int64_t atom = 0; atom < natom; atom++)
        for (int64_t set = 0; set < sets; set++)
            nddo_gather(total + set * square, norb, atoms->offs[atom], atoms->offs[atom], (int)atoms->cnts[atom],
                (int)atoms->cnts[atom], packed + (atom * sets + set) * WIDTH2);
    fock_task_t task = { atoms, spin, rep, packed, offs, sets, output, acc, bufs, 0 };
    parallel_run(nthreads, fock_wrk, &task);
    for (int64_t atom = 0; atom < natom; atom++) {
        const int count = (int)atoms->cnts[atom];
        const int64_t h0 = atoms->offs[atom];
        for (int t = 0; t < nthreads; t++)
            for (int64_t set = 0; set < sets; set++) {
                const double *blk = acc + (size_t)t * stride + (atom * sets + set) * WIDTH2;
                for (int a = 0; a < count; a++)
                    for (int b = 0; b < count; b++)
                        output[set * square + (h0 + a) * norb + h0 + b] += blk[a * count + b];
            }
    }
}

#undef INLINE
#undef SHUFFLE

/* Analytic nuclear gradient of the pair energies at fixed densities.
 *
 * A pair energy depends on the geometry through the interatomic distance r, which enters the local-frame integrals,
 * and through the bond direction, which rotates the densities into that frame. The radial component contracts the
 * differentiated integrals with the local densities; each perpendicular component contracts the energy's derivative
 * with respect to the local densities with their change under an infinitesimal rotation of the frame, divided by r.
 * No energy is differenced, so the single-precision result carries the relative error of one evaluation. */

typedef struct {
    double total_source[WIDTH2], total_partner[WIDTH2], total_cross[WIDTH2], cross[2][WIDTH2];
} dens_set_t;

/* Orbital generators of the two rotations that tilt the local bond axis toward local x and toward local y. */
typedef struct {
    double turn[2][WIDTH][WIDTH];
} gen_t;

static void gen_build(const double *forms, gen_t *gens) {
    memset(gens, 0, sizeof *gens);
    for (int dir = 0; dir < 2; dir++) {
        double axes[3][3] = { { 0.0 } };
        axes[dir][2] = 1.0;
        axes[2][dir] = -1.0;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                gens->turn[dir][1 + i][1 + j] = axes[i][j];
        for (int n = 0; n < 5; n++)
            for (int m = 0; m < 5; m++) {
                double total = 0.0;
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) {
                        double change = 0.0;
                        for (int k = 0; k < 3; k++)
                            change += axes[i][k] * forms[9 * n + 3 * k + j] + forms[9 * n + 3 * i + k] * axes[j][k];
                        total += forms[9 * m + 3 * i + j] * change;
                    }
                gens->turn[dir][4 + m][4 + n] = total;
            }
    }
}

static void loc_dens(const pair_t *pair, int64_t spins, dens_set_t *loc) {
    if (pair->wid == 1)
        return;
    const int ns = pair->ns, np = pair->np;
    rot_idx(loc->total_source, 1, ns, ns, pair->xform, 1);
    rot_idx(loc->total_source, ns, ns, 1, pair->xform, 1);
    rot_idx(loc->total_partner, 1, np, np, pair->xform, 1);
    rot_idx(loc->total_partner, np, np, 1, pair->xform, 1);
    rot_idx(loc->total_cross, 1, ns, np, pair->xform, 1);
    rot_idx(loc->total_cross, ns, np, 1, pair->xform, 1);
    for (int64_t spin = 0; spin < spins; spin++) {
        rot_idx(loc->cross[spin], 1, ns, np, pair->xform, 1);
        rot_idx(loc->cross[spin], ns, np, 1, pair->xform, 1);
    }
}

/* Contract one set of pair integrals with the local densities. gradient, when given, receives the derivative of the
 * contraction with respect to every density block, which the perpendicular components need. */
static double ctr_pair(const pair_t *pair, const dens_set_t *loc, int64_t spins, double spin_wt,
    dens_set_t *grad) {
    const int ns = pair->ns, np = pair->np;
    double e = 0.0;
    for (int i = 0; i < ns * np; i++)
        e += 2.0 * loc->total_cross[i] * pair->reson[i];
    for (int i = 0; i < ns * ns; i++)
        e += loc->total_source[i] * pair->attr_src[i];
    for (int i = 0; i < np * np; i++)
        e += loc->total_partner[i] * pair->attr_prt[i];
    if (grad) {
        for (int i = 0; i < ns * np; i++)
            grad->total_cross[i] = 2.0 * pair->reson[i];
        for (int i = 0; i < ns * ns; i++)
            grad->total_source[i] = pair->attr_src[i];
        for (int i = 0; i < np * np; i++)
            grad->total_partner[i] = pair->attr_prt[i];
        for (int64_t spin = 0; spin < spins; spin++)
            memset(grad->cross[spin], 0, sizeof grad->cross[spin]);
    }
    for (int a = 0; a < ns; a++)
        for (int b = 0; b < ns; b++) {
            const double *restrict blk = pair->tensor + (size_t)(a * ns + b) * np * np;
            double sum = 0.0;
            _Pragma("omp simd reduction(+ : sum)") for (int cd = 0; cd < np * np; cd++) sum += blk[cd] * loc->total_partner[cd];
            e += loc->total_source[a * ns + b] * sum;
            if (grad) {
                grad->total_source[a * ns + b] += sum;
                const double dens = loc->total_source[a * ns + b];
                _Pragma("omp simd") for (int cd = 0; cd < np * np; cd++) grad->total_partner[cd] += blk[cd] * dens;
            }
            for (int64_t spin = 0; spin < spins; spin++) {
                double ex = 0.0;
                for (int c = 0; c < np; c++) {
                    double value = 0.0;
                    _Pragma("omp simd reduction(+ : value)") for (int d = 0; d < np; d++) value += blk[c * np + d] * loc->cross[spin][b * np + d];
                    ex += loc->cross[spin][a * np + c] * value;
                    if (grad)
                        grad->cross[spin][a * np + c] -= 2.0 * spin_wt * value;
                }
                e -= spin_wt * ex;
            }
        }
    return e;
}

/* sum gradient[a c] (K_row^T X + X K_column)[a c] */
static double turned_ctr(const double *grad, const double *mat, int rows, int cols,
    const double row_turn[WIDTH][WIDTH], const double col_turn[WIDTH][WIDTH]) {
    double total = 0.0;
    for (int a = 0; a < rows; a++)
        for (int c = 0; c < cols; c++) {
            double change = 0.0;
            for (int k = 0; k < rows; k++)
                change += row_turn[k][a] * mat[k * cols + c];
            for (int k = 0; k < cols; k++)
                change += mat[a * cols + k] * col_turn[k][c];
            total += grad[a * cols + c] * change;
        }
    return total;
}

typedef struct {
    const atoms_t *atoms;
    const prep_t *prepared;
    const pair_set_t *cfg;
    const core_const_t *csts;
    const gen_t *gens;
    const double *xyz, *tot, *spin;
    int64_t spins;
    double spin_wt, *partial;
    int64_t next;
} grad_task_t;

static void grad_wrk(void *ctx, int thr) {
    grad_task_t *task = ctx;
    const atoms_t *atoms = task->atoms;
    const int64_t natom = atoms->atom_cnt, norb = atoms->offs[natom], spins = task->spins;
    double *own = task->partial + (size_t)thr * gdft_rows((size_t)(natom * 3));
    pair_t pair, slp;
    dens_set_t loc, deriv;
    FOR_EACH(source, task->next, natom) {
        const int ns = (int)atoms->cnts[source];
        const int64_t h0 = atoms->offs[source];
        for (int64_t prt = source + 1; prt < natom; prt++) {
            const int np = (int)atoms->cnts[prt];
            const int64_t h1 = atoms->offs[prt];
            double disp[3];
            for (int axis = 0; axis < 3; axis++)
                disp[axis] = task->xyz[3 * prt + axis] - task->xyz[3 * source + axis];
            local_pair(atoms, task->prepared, task->cfg, source, prt, disp, &pair, &slp);
            nddo_gather(task->tot, norb, h0, h0, ns, ns, loc.total_source);
            nddo_gather(task->tot, norb, h1, h1, np, np, loc.total_partner);
            nddo_gather(task->tot, norb, h0, h1, ns, np, loc.total_cross);
            for (int64_t s = 0; s < spins; s++)
                nddo_gather(task->spin + s * norb * norb, norb, h0, h1, ns, np, loc.cross[s]);
            loc_dens(&pair, spins, &loc);
            double core_slp;
            pair_crep(atoms, task->csts, source, prt, pair.dist, pair.monop, slp.monop,
                &core_slp);
            const double radial = ctr_pair(&slp, &loc, spins, task->spin_wt, NULL) + core_slp;
            double frc[3];
            for (int axis = 0; axis < 3; axis++)
                frc[axis] = radial * disp[axis] / pair.dist;
            if (pair.wid > 1) {
                ctr_pair(&pair, &loc, spins, task->spin_wt, &deriv);
                for (int dir = 0; dir < 2; dir++) {
                    const double (*turn)[WIDTH] = task->gens->turn[dir];
                    double change = turned_ctr(deriv.total_source, loc.total_source, ns, ns, turn, turn) + turned_ctr(deriv.total_partner, loc.total_partner, np, np, turn, turn) + turned_ctr(deriv.total_cross, loc.total_cross, ns, np, turn, turn);
                    for (int64_t s = 0; s < spins; s++)
                        change += turned_ctr(deriv.cross[s], loc.cross[s], ns, np, turn, turn);
                    for (int axis = 0; axis < 3; axis++)
                        frc[axis] += change / pair.dist * pair.xform[1 + axis][1 + dir];
                }
            }
            for (int axis = 0; axis < 3; axis++) {
                own[3 * prt + axis] += frc[axis];
                own[3 * source + axis] -= frc[axis];
            }
        }
    }
}

void gdft_pair_grad(const atoms_t *atoms, const pair_set_t *cfg, const core_const_t *csts,
    const double *xyz, const double *total, const double *spin, int64_t spins,
    double spin_wt, int nthreads, double *grad) {
    GDFT_SPAN_FN("nddo");
    const int64_t natom = atoms->atom_cnt;
    nthreads = nddo_thrs(natom, nthreads);
    prep_t prepared;
    prepare(atoms, &prepared, 1);
    gen_t gens;
    gen_build(atoms->diff_forms, &gens);
    const size_t pstride = gdft_rows((size_t)(natom * 3));
    const size_t bytes = (size_t)nthreads * pstride * sizeof(double);
    double *partial = gdft_scr(0, bytes);
    memset(partial, 0, bytes);
    grad_task_t task = { atoms, &prepared, cfg, csts, &gens, xyz,
        total, spin, spins, spin_wt, partial, 0 };
    parallel_run(nthreads, grad_wrk, &task);
    for (int64_t i = 0; i < 3 * natom; i++) {
        grad[i] = 0.0;
        for (int t = 0; t < nthreads; t++)
            grad[i] += partial[(size_t)t * pstride + i];
    }
}

/* PM7 hydrogen-bond correction (MOPAC EH_plus) and its gradient. */

typedef struct {
    int64_t donor, acc, hyd, att[2][3], cnts[2], excluded;
} bond_t;

static double dot3(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

static void diff(const double *x, int64_t h0, int64_t h1, double *out) {
    for (int axis = 0; axis < 3; axis++)
        out[axis] = x[3 * h0 + axis] - x[3 * h1 + axis];
}

static double atom_dist(const double *x, int64_t h0, int64_t h1) {
    double d[3];
    diff(x, h0, h1, d);
    return sqrt(dot3(d, d));
}

static double clip_acos(double value) { return acos(value < -1.0 ? -1.0 : (value > 1.0 ? 1.0 : value)); }

static double bond_ang(const double *x, int64_t h0, int64_t ctr, int64_t last) {
    double left[3], right[3];
    diff(x, h0, ctr, left);
    diff(x, last, ctr, right);
    const double prod = sqrt(dot3(left, left) * dot3(right, right));
    if (prod == 0.0)
        return 0.0;
    return clip_acos(dot3(left, right) / prod);
}

static double tor(const double *x, int64_t h0, int64_t h1, int64_t h2, int64_t h3) {
    double axis[3], start[3], end[3];
    diff(x, h1, h2, axis);
    const double len = sqrt(dot3(axis, axis));
    for (int i = 0; i < 3; i++)
        axis[i] /= len;
    diff(x, h3, h2, start);
    diff(x, h0, h2, end);
    const double along_start = dot3(start, axis), along_end = dot3(end, axis);
    for (int i = 0; i < 3; i++)
        start[i] -= along_start * axis[i], end[i] -= along_end * axis[i];
    const double start_len = sqrt(dot3(start, start)), end_len = sqrt(dot3(end, end));
    if (start_len < 1.0e-6 || end_len < 1.0e-6)
        return 0.0;
    const double turn = clip_acos(dot3(start, end) / (start_len * end_len));
    if (turn < 4.0e-4)
        return 0.0;
    double cross[3];
    for (int i = 0; i < 3; i++)
        cross[i] = start[(i + 1) % 3] * end[(i + 2) % 3] - start[(i + 2) % 3] * end[(i + 1) % 3];
    return dot3(axis, cross) > 0.0 ? turn : 2.0 * M_PI - turn;
}

static double wrapped(double angle) {
    if (angle <= -M_PI)
        return angle + 2.0 * M_PI;
    if (angle > M_PI)
        return angle - 2.0 * M_PI;
    return angle;
}

static double refl(double angle) { return angle < 0.0 ? -M_PI - angle : M_PI - angle; }

static int contains(const int64_t *vals, int64_t count, int64_t value) {
    for (int64_t i = 0; i < count; i++)
        if (vals[i] == value)
            return 1;
    return 0;
}

static int bonded(const double *x, const sites_t *sites, int64_t atom, int64_t ctr) {
    return atom != ctr && atom_dist(x, atom, ctr) < sites->rad[atom] + sites->rad[ctr];
}

/* Bonded atoms in atom order, keeping at most the four nearest. */
static int64_t near_nbrs(const double *x, const sites_t *sites, int64_t ctr, int64_t *found) {
    int64_t count = 0;
    for (int64_t atom = 0; atom < sites->atom_cnt; atom++) {
        if (!bonded(x, sites, atom, ctr))
            continue;
        found[count++] = atom;
        if (count == 5) {
            int farthest = 0;
            double longest = 0.0;
            for (int slot = 0; slot < count; slot++) {
                const double len = atom_dist(x, ctr, found[slot]);
                if (longest < len)
                    farthest = slot, longest = len;
            }
            for (int slot = farthest; slot < 4; slot++)
                found[slot] = found[slot + 1];
            count = 4;
        }
    }
    return count;
}

static int64_t far_cand(const double *x, const int64_t *cands, int64_t count, int64_t hyd,
    const int64_t *taken, int64_t taken_cnt) {
    int64_t chosen = -1;
    double longest = -1.0;
    for (int64_t slot = 0; slot < count; slot++) {
        const int64_t atom = cands[slot];
        if (contains(taken, taken_cnt, atom))
            continue;
        const double len = atom_dist(x, atom, hyd);
        if (len > longest)
            chosen = atom, longest = len;
    }
    return chosen;
}

static void att_atoms(const double *x, const sites_t *sites, int64_t heavy, int64_t hyd,
    const int64_t *nbrs, int64_t count, int64_t *scr, int64_t *chosen) {
    chosen[0] = chosen[1] = chosen[2] = -1;
    const int64_t own = atom_dist(x, heavy, hyd) < sites->rad[heavy] + sites->rad[hyd] ? hyd : heavy;
    if (count >= 3) {
        for (int slot = 0; slot < 3; slot++)
            chosen[slot] = far_cand(x, nbrs, count, hyd, chosen, slot);
    } else if (count == 2) {
        chosen[0] = far_cand(x, nbrs, count, hyd, chosen, 0);
        chosen[1] = nbrs[1] != chosen[0] ? nbrs[1] : nbrs[0];
        chosen[2] = own;
    } else if (count == 1) {
        chosen[0] = nbrs[0];
        int64_t h1 = 0;
        for (int64_t atom = 0; atom < sites->atom_cnt; atom++)
            if (bonded(x, sites, atom, nbrs[0]))
                scr[h1++] = atom;
        chosen[1] = far_cand(x, scr, h1, hyd, chosen, 0);
        chosen[2] = own;
    } else {
        chosen[0] = chosen[1] = chosen[2] = own;
    }
    for (int slot = 0; slot < 3; slot++)
        if (chosen[slot] < 0)
            chosen[slot] += sites->atom_cnt;
}

/* Whether `acceptor` accepts a bond from the donor `heavy` through `hydrogen`. */
static int accepts(const double *x, const sites_t *sites, const bond_const_t *csts, int64_t heavy, int64_t hyd,
    int64_t acc) {
    return sites->scls[acc] != 0.0 && acc != heavy && atom_dist(x, acc, heavy) < csts->acc_cut && bond_ang(x, acc, hyd, heavy) > 0.5 * M_PI;
}

/* Every hydrogen bond of a geometry, in MOPAC's order, in the arena. */
static bond_t *find_bonds(const double *x, const sites_t *sites, const bond_const_t *csts, int64_t *bond_cnt) {
    const int64_t natom = sites->atom_cnt;
    int64_t *hyds = gdft_take((size_t)natom * sizeof(int64_t));
    int64_t *used = gdft_take_zeros((size_t)natom * sizeof(int64_t));
    int64_t *scr = gdft_take((size_t)natom * sizeof(int64_t));
    int64_t donors = 0;
    for (int64_t heavy = 0; heavy < natom; heavy++) {
        if (sites->scls[heavy] == 0.0)
            continue;
        for (int64_t atom = 0; atom < natom; atom++)
            if (sites->donors[atom] && !used[atom] && atom_dist(x, heavy, atom) < csts->donor_dist) {
                hyds[donors++] = atom;
                used[atom] = 1;
            }
    }
    int64_t count = 0, cap = 0; /* candidates including repeats bound the number of bonds */
    for (int64_t heavy = 0; heavy < natom; heavy++) {
        if (sites->scls[heavy] == 0.0)
            continue;
        for (int64_t h = 0; h < donors; h++) {
            if (atom_dist(x, heavy, hyds[h]) >= csts->donor_dist)
                continue;
            for (int64_t acc_val = 0; acc_val < natom; acc_val++)
                cap += accepts(x, sites, csts, heavy, hyds[h], acc_val);
        }
    }
    bond_t *bonds = gdft_take((size_t)cap * sizeof(bond_t));
    for (int64_t heavy = 0; heavy < natom; heavy++) {
        if (sites->scls[heavy] == 0.0)
            continue;
        for (int64_t h = 0; h < donors; h++) {
            const int64_t hyd = hyds[h];
            if (atom_dist(x, heavy, hyd) >= csts->donor_dist)
                continue;
            for (int64_t acc_val = 0; acc_val < natom; acc_val++) {
                if (!accepts(x, sites, csts, heavy, hyd, acc_val))
                    continue;
                int repeated = 0;
                for (int64_t i = 0; i < count && !repeated; i++)
                    repeated = bonds[i].hyd == hyd && ((bonds[i].donor == heavy && bonds[i].acc == acc_val) || (bonds[i].donor == acc_val && bonds[i].acc == heavy));
                if (repeated)
                    continue;
                bonds[count].donor = heavy, bonds[count].hyd = hyd, bonds[count].acc = acc_val;
                count++;
            }
        }
    }
    for (int64_t b = 0; b < count; b++) {
        bond_t *bond = &bonds[b];
        const int64_t heavies[2] = { bond->donor, bond->acc };
        int64_t found[2][8], found_count[2];
        for (int side = 0; side < 2; side++) {
            found_count[side] = near_nbrs(x, sites, heavies[side], found[side]);
            bond->cnts[side] = found_count[side];
            att_atoms(x, sites, heavies[side], bond->hyd, found[side], found_count[side], scr,
                bond->att[side]);
        }
        bond->excluded = 0;
        for (int64_t slot = 0; slot < found_count[0]; slot++) {
            const int64_t atom = found[0][slot];
            if (atom == bond->acc || (atom != bond->hyd && contains(found[1], found_count[1], atom)))
                bond->excluded = 1;
        }
    }
    *bond_cnt = count;
    return bonds;
}

static void env_fac(const double *x, const sites_t *sites, const bond_const_t *csts, int64_t heavy,
    int64_t hyd, const int64_t *attached, int64_t count, double *ang,
    double *tor_out) {
    const int64_t anchor = attached[0], partner = attached[1], outer = attached[2];
    double sh = csts->tet_ang, alt = csts->tet_ang;
    double tor_sh = csts->tet_tor, pyramid = 0.0;
    int terminal = 0;
    if (count == sites->trigonal_nbrs[heavy]) {
        tor_sh = 0.0;
        if (sites->terminal[heavy]) {
            sh = M_PI, alt = csts->trigonal_ang, terminal = 1;
        } else {
            sh = alt = csts->trigonal_ang;
        }
    } else if (sites->pyr[heavy]) {
        pyramid = refl(wrapped(tor(x, partner, anchor, heavy, outer)));
        const double degrees = fabs(pyramid) * 180.0 / M_PI;
        const double fraction = (csts->tet_tor * 180.0 / M_PI - degrees) / (csts->tet_tor * 180.0 / M_PI);
        tor_sh += fraction * csts->pyr_tor_span;
        sh = alt = sh - fraction * csts->pyr_ang_span;
    }
    const double bend = bond_ang(x, anchor, heavy, hyd);
    const double h0 = cos(sh - bend), h1 = cos(alt - bend);
    *ang = h0 > h1 ? h0 : h1;
    double corr = wrapped(tor(x, partner, anchor, heavy, hyd));
    if (!terminal || fabs(corr) > 0.5 * M_PI)
        corr = refl(corr);
    double tors;
    if (pyramid < 0.0) {
        tors = cos(wrapped(tor_sh - corr));
    } else if (pyramid > 0.0) {
        tors = cos(wrapped(-tor_sh - corr));
    } else {
        const double a = cos(wrapped(tor_sh - corr)), b = cos(wrapped(-tor_sh - corr));
        tors = a > b ? a : b;
    }
    if (terminal && atom_dist(x, hyd, heavy) > atom_dist(x, hyd, anchor))
        tors = 0.0;
    if (outer == partner || outer == hyd)
        tors = 1.0;
    *tor_out = tors;
}

static double fermi_sw(double value, double steep) { return 1.0 / (1.0 + exp(-steep * (value - 1.0))); }

static double bond_e(const double *x, const sites_t *sites, const bond_const_t *csts, const bond_t *bond) {
    if (bond->excluded)
        return 0.0;
    const int64_t hyd = bond->hyd, donor = bond->donor, acc_val = bond->acc;
    const double lin = -cos(bond_ang(x, donor, hyd, acc_val));
    if (lin <= 0.0)
        return 0.0;
    double fit = 1.0;
    for (int side = 0; side < 2; side++) {
        double ang, tors;
        env_fac(x, sites, csts, side ? acc_val : donor, hyd, bond->att[side],
            bond->cnts[side], &ang, &tors);
        if (ang <= 0.0 || (side == 0 && tors < 0.0))
            return 0.0;
        fit *= ang * fabs(tors);
    }
    const double scl = 0.5 * (sites->scls[donor] + sites->scls[acc_val]);
    const double donor_len = atom_dist(x, hyd, donor);
    const double acc_len = atom_dist(x, hyd, acc_val);
    const double near = donor_len < acc_len ? donor_len : acc_len;
    const double longest = donor_len < acc_len ? acc_len : donor_len;
    double damp = 1.0;
    if (longest - near > csts->asym_tol)
        damp = 1.0 - fermi_sw(near / csts->mid_dist, csts->mid_steep);
    const double sep = atom_dist(x, donor, acc_val);
    damp *= fermi_sw(sep / csts->contact_dist, csts->contact_steep);
    damp *= 1.0 - fermi_sw(sep / csts->range_dist, csts->range_steep);
    const double square = lin * lin;
    double e = scl / (sep * sep) * square * (1.0 - (1.0 - fit) * (1.0 - fit)) * damp;
    if (sites->paired[donor] && sites->paired[acc_val]) {
        double excess = sep - csts->o2_dist;
        if (excess < 0.0)
            excess = 0.0;
        e += csts->o2_amp * exp(-csts->o2_expn * excess * excess) * square * square;
    }
    return e;
}

/* Energy and the gradient of every bond at fixed topology (central differences of the involved atoms). */
double gdft_hbonds(const sites_t *sites, const bond_const_t *csts, const double *xyz,
    double *grad) {
    GDFT_SPAN_FN("nddo");
    const int64_t natom = sites->atom_cnt;
    int64_t count;
    const gdft_mark mark = gdft_arena_mark();
    bond_t *bonds = find_bonds(xyz, sites, csts, &count);
    double *shft = gdft_take((size_t)(3 * natom) * sizeof(double));
    memcpy(shft, xyz, (size_t)(3 * natom) * sizeof(double));
    memset(grad, 0, (size_t)(3 * natom) * sizeof(double));
    const double step = csts->deriv_step;
    double e = 0.0;
    for (int64_t b = 0; b < count; b++) {
        const bond_t *bond = &bonds[b];
        e += bond_e(xyz, sites, csts, bond);
        const int64_t inv[9] = { bond->donor, bond->acc, bond->hyd,
            bond->att[0][0], bond->att[0][1], bond->att[0][2],
            bond->att[1][0], bond->att[1][1], bond->att[1][2] };
        for (int idx = 0; idx < 9; idx++) {
            const int64_t atom = inv[idx];
            if (contains(inv, idx, atom))
                continue;
            for (int axis = 0; axis < 3; axis++) {
                const double origin = shft[3 * atom + axis];
                shft[3 * atom + axis] = origin + step;
                const double forward = bond_e(shft, sites, csts, bond);
                shft[3 * atom + axis] = origin + step - 2.0 * step;
                const double backward = bond_e(shft, sites, csts, bond);
                shft[3 * atom + axis] = origin;
                grad[3 * atom + axis] += (forward - backward) / (2.0 * step);
            }
        }
    }
    gdft_arena_free(mark);
    return e;
}

/* Core Hamiltonian and molecular-frame repulsion blocks of every atom pair. */

void pair_offs(const atoms_t *atoms, int64_t *offs) {
    int64_t total = 0, idx = 0;
    for (int64_t src = 0; src < atoms->atom_cnt; src++)
        for (int64_t prt = src + 1; prt < atoms->atom_cnt; prt++) {
            offs[idx++] = total;
            total += atoms->cnts[src] * atoms->cnts[src] * atoms->cnts[prt] * atoms->cnts[prt];
        }
    offs[idx] = total;
}

typedef struct {
    const atoms_t *atoms;
    const prep_t *prepared;
    const pair_set_t *cfg;
    const double *xyz;
    double *core_mat, *rep, *monops, *diag;
    const int64_t *offs;
    int64_t next;
} int_task_t;

static void int_wrk(void *ctx, int thr) {
    int_task_t *task = ctx;
    const atoms_t *atoms = task->atoms;
    const int64_t natom = atoms->atom_cnt, norb = atoms->offs[natom];
    double *diag_thr = task->diag + (size_t)thr * natom * WIDTH2;
    pair_t pair;
    FOR_EACH(source, task->next, natom) {
        for (int64_t prt = source + 1; prt < natom; prt++) {
            double disp[3];
            for (int axis = 0; axis < 3; axis++)
                disp[axis] = task->xyz[3 * prt + axis] - task->xyz[3 * source + axis];
            local_pair(atoms, task->prepared, task->cfg, source, prt, disp, &pair, NULL);
            pair_to_mol(&pair);
            const int ns = pair.ns, np = pair.np;
            const int64_t h0 = atoms->offs[source], h1 = atoms->offs[prt];
            memcpy(task->rep + task->offs[pair_idx(natom, source, prt)], pair.tensor,
                (size_t)(ns * ns * np * np) * sizeof(double));
            task->monops[source * natom + prt] = task->monops[prt * natom + source] = pair.monop;
            for (int a = 0; a < ns * ns; a++)
                diag_thr[source * WIDTH2 + a] += pair.attr_src[a];
            for (int c = 0; c < np * np; c++)
                diag_thr[prt * WIDTH2 + c] += pair.attr_prt[c];
            for (int a = 0; a < ns; a++)
                for (int c = 0; c < np; c++)
                    task->core_mat[(h0 + a) * norb + h1 + c] = task->core_mat[(h1 + c) * norb + h0 + a] = pair.reson[a * np + c];
        }
    }
}

/* core_matrix, packed repulsion ([ns][ns][np][np] per source < partner pair), and core monopoles. */
void gdft_pair_ints(const atoms_t *atoms, const pair_set_t *cfg, const double *xyz, int nthreads,
    double *core_mat, double *rep, double *monops) {
    GDFT_SPAN_FN("nddo");
    const int64_t natom = atoms->atom_cnt, norb = atoms->offs[natom], npair = natom * (natom - 1) / 2;
    nthreads = nddo_thrs(natom, nthreads);
    int64_t *offs = gdft_scr(0, (size_t)(npair + 1) * sizeof(int64_t));
    pair_offs(atoms, offs);
    prep_t prepared;
    prepare(atoms, &prepared, 2);
    memset(core_mat, 0, (size_t)(norb * norb) * sizeof(double));
    memset(monops, 0, (size_t)(natom * natom) * sizeof(double));
    const size_t bytes = (size_t)(nthreads * natom * WIDTH2) * sizeof(double);
    double *diags = gdft_scr(1, bytes);
    memset(diags, 0, bytes);
    int_task_t task = { atoms, &prepared, cfg, xyz, core_mat, rep,
        monops, diags, offs, 0 };
    parallel_run(nthreads, int_wrk, &task);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthreads) if (nthreads > 1 && natom >= PAR_NATM)
#endif
    for (int64_t atom = 0; atom < natom; atom++) {
        const int64_t h0 = atoms->offs[atom];
        const int count = (int)atoms->cnts[atom];
        for (int t = 0; t < nthreads; t++) {
            const double *diag = diags + (size_t)t * natom * WIDTH2 + atom * WIDTH2;
            for (int a = 0; a < count; a++)
                for (int b = 0; b < count; b++)
                    core_mat[(h0 + a) * norb + h0 + b] += diag[a * count + b];
        }
    }
}

/* Dewar-Thiel point-charge multipoles, compacted per atom, and their Klopman-Ohno interactions. */

/* All lists of one molecule are carved from one scratch block, in the caller's slot: the scan is long-lived, so it may
 * not share a slot with the caller's own buffers. Each atom's charges are padded with zero weights to a multiple of
 * four so the interaction loops run without scalar remainders. */
void prepare(const atoms_t *atoms, prep_t *prepared, int slot) {
    const int64_t natom = atoms->atom_cnt, width = atoms->wid;
    size_t bytes = 0;
    for (int m = 0; m < 3; m++) {
        const int64_t nm = atoms->basis[m].mpoles, total = (nm * atoms->basis[m].slots + 3) & ~(int64_t)3;
        bytes += (size_t)natom * (sizeof(chg_t) + (size_t)(5 * total) * sizeof(double) + (size_t)(nm + 1 + WIDTH2 + 1 + width * width * nm) * sizeof(int64_t) + (size_t)((width * width * nm + 1) & ~(int64_t)1) * sizeof(double));
    }
    char *mem = gdft_scr(slot, bytes + 64);
#define CARVE(type, count) (type *)(mem += (size_t)(count) * sizeof(type), mem - (size_t)(count) * sizeof(type))
    for (int m = 0; m < 3; m++) {
        const bas_t *basis = &atoms->basis[m];
        const int64_t nm = basis->mpoles, slots = basis->slots, total = (nm * slots + 3) & ~(int64_t)3;
        chg_t *list = CARVE(chg_t, natom);
        prepared->model[m] = list;
        for (int64_t atom = 0; atom < natom; atom++) {
            chg_t *c = &list[atom];
            c->x = CARVE(double, total), c->y = CARVE(double, total), c->z = CARVE(double, total);
            c->w = CARVE(double, total), c->rho = CARVE(double, total);
            c->h0 = CARVE(int64_t, nm + 1);
            c->mpoles = nm;
            int64_t n = 0;
            for (int64_t k = 0; k < nm; k++) {
                c->h0[k] = n;
                for (int64_t s = 0; s < slots; s++) {
                    const int64_t src = (atom * nm + k) * slots + s;
                    if (basis->wts[src] == 0.0)
                        continue;
                    c->w[n] = basis->wts[src];
                    c->x[n] = basis->pos[3 * src];
                    c->y[n] = basis->pos[3 * src + 1];
                    c->z[n] = basis->pos[3 * src + 2];
                    c->rho[n] = basis->rad[src];
                    n++;
                }
            }
            c->h0[nm] = n;
            c->chgs = n;
            for (c->padded = n; c->padded % 4; c->padded++) {
                c->w[c->padded] = c->x[c->padded] = c->y[c->padded] = c->z[c->padded] = 0.0;
                c->rho[c->padded] = 1.0;
            }
            c->start = CARVE(int64_t, WIDTH2 + 1);
            c->idx = CARVE(int64_t, width * width * nm);
            c->val = CARVE(double, (width * width * nm + 1) & ~(int64_t)1); /* the next int64 stays aligned */
            int64_t ents = 0;
            for (int a = 0; a < WIDTH; a++)
                for (int b = 0; b < WIDTH; b++) {
                    c->start[a * WIDTH + b] = ents;
                    if (a >= width || b >= width)
                        continue;
                    for (int64_t k = 0; k < nm; k++) {
                        const double value = basis->coeffs[((atom * width + a) * width + b) * nm + k];
                        if (value == 0.0)
                            continue;
                        c->idx[ents] = k;
                        c->val[ents] = value;
                        ents++;
                    }
                }
            c->start[WIDTH2] = ents;
        }
    }
#undef CARVE
}

/* Klopman-Ohno interaction of two atoms' multipoles, the partner centred at distance on z, and its derivative in
 * that distance when derive is set. The source charges of a multipole accumulate into one row over the partner's
 * (padded) charges, which is then summed per multipole. */
static inline __attribute__((always_inline)) void mom_rows(const chg_t *src, const chg_t *prt,
    double dist, double *restrict out,
    double *restrict slp, const int derive) {
    const int64_t nk = src->mpoles, nl = prt->mpoles, nj = prt->padded;
    _Alignas(64) double buf[512], steep[512];
    for (int64_t k = 0; k < nk; k++) {
        _Pragma("omp simd") for (int64_t j = 0; j < nj; j++) buf[j] = steep[j] = 0.0;
        for (int64_t i = src->h0[k]; i < src->h0[k + 1]; i++) {
            const double x = src->x[i], y = src->y[i], z = src->z[i] - dist, w = src->w[i],
                        rho = src->rho[i];
            _Pragma("omp simd") for (int64_t j = 0; j < nj; j++) {
                const double dx = prt->x[j] - x, dy = prt->y[j] - y, dz = prt->z[j] - z;
                const double rad = rho + prt->rho[j];
                const double square = dx * dx + dy * dy + dz * dz + rad * rad;
                const double term = w * prt->w[j] / sqrt(square);
                buf[j] += term;
                if (derive)
                    steep[j] -= term * dz / square;
            }
        }
        for (int64_t l = 0; l < nl; l++) {
            double total = 0.0, change = 0.0;
            for (int64_t j = prt->h0[l]; j < prt->h0[l + 1]; j++)
                total += buf[j], change += steep[j];
            out[k * nl + l] = total;
            if (derive)
                slp[k * nl + l] = change;
        }
    }
}

/* tensor[a b c d] = C_source M C_partner^T over the first counts of both atoms; products with a, b < skip_source and
 * c, d < skip_partner are left to the s-p model. */
static void ctr_prods(const chg_t *src, const chg_t *prt, int ns, int np, int stride_ns,
    int stride_np, int skip_src, int skip_prt, const double *inter,
    double *tensor) {
    const int64_t nk = src->mpoles, nl = prt->mpoles;
    double half[64 * 45]; /* [multipole][ket pair] */
    int pairs = 0, bra_c[45], ket_d[45];
    for (int c = 0; c < np; c++)
        for (int d = c; d < np; d++)
            bra_c[pairs] = c, ket_d[pairs] = d, pairs++;
    for (int p = 0; p < pairs; p++) {
        const int key = bra_c[p] * WIDTH + ket_d[p];
        double col[64];
        memset(col, 0, (size_t)nk * sizeof(double));
        for (int64_t e = prt->start[key]; e < prt->start[key + 1]; e++) {
            const int64_t l = prt->idx[e];
            const double value = prt->val[e];
            for (int64_t k = 0; k < nk; k++)
                col[k] += inter[k * nl + l] * value;
        }
        for (int64_t k = 0; k < nk; k++)
            half[k * 45 + p] = col[k];
    }
    for (int a = 0; a < ns; a++)
        for (int b = a; b < ns; b++) {
            const int key = a * WIDTH + b;
            double row[45] = { 0.0 };
            for (int64_t e = src->start[key]; e < src->start[key + 1]; e++) {
                const double value = src->val[e];
                const double *restrict line = half + src->idx[e] * 45;
                for (int p = 0; p < pairs; p++)
                    row[p] += value * line[p];
            }
            for (int p = 0; p < pairs; p++) {
                const int c = bra_c[p], d = ket_d[p];
                if (b < skip_src && d < skip_prt)
                    continue;
                const double value = row[p];
                tensor[((a * stride_ns + b) * stride_np + c) * stride_np + d] = value;
                tensor[((b * stride_ns + a) * stride_np + c) * stride_np + d] = value;
                tensor[((a * stride_ns + b) * stride_np + d) * stride_np + c] = value;
                tensor[((b * stride_ns + a) * stride_np + d) * stride_np + c] = value;
            }
        }
}

void ctr_rep(const chg_t *src, const chg_t *prt, int ns, int np, int stride_ns,
    int stride_np, int skip_src, int skip_prt, double dist, double *tensor,
    double *slp) {
    double inter[64 * 64], change[64 * 64];
    if (slp) {
        mom_rows(src, prt, dist, inter, change, 1);
        ctr_prods(src, prt, ns, np, stride_ns, stride_np, skip_src, skip_prt, change, slp);
    } else {
        mom_rows(src, prt, dist, inter, NULL, 0);
    }
    ctr_prods(src, prt, ns, np, stride_ns, stride_np, skip_src, skip_prt, inter, tensor);
}

void core_int(const chg_t *charges, double toward_core, double core_rad, double dist, double *out,
    double *slp) {
    for (int64_t k = 0; k < charges->mpoles; k++) {
        double total = 0.0, change = 0.0;
        for (int64_t i = charges->h0[k]; i < charges->h0[k + 1]; i++) {
            const double z = toward_core * charges->z[i] - dist, rad = charges->rho[i] + core_rad;
            const double square = charges->x[i] * charges->x[i] + charges->y[i] * charges->y[i] + z * z + rad * rad;
            const double term = charges->w[i] / sqrt(square);
            total += term;
            change += term * z / square;
        }
        out[k] = total;
        if (slp)
            slp[k] = change;
    }
}

double expand_prod(const chg_t *charges, int a, int b, const double *inter) {
    const int key = a * WIDTH + b;
    double total = 0.0;
    for (int64_t e = charges->start[key]; e < charges->start[key + 1]; e++)
        total += charges->val[e] * inter[charges->idx[e]];
    return total;
}

/* Slater overlaps of the valence orbitals in the diatomic frame, and the local frame itself. */

enum { RADIAL = 20 };
#define INLINE static inline __attribute__((always_inline))

static const double FACT[24] = {
    1.0, 1.0, 2.0, 6.0, 24.0, 120.0, 720.0, 5040.0, 40320.0, 362880.0, 3628800.0, 39916800.0, 479001600.0, 6.22702080e+09, 8.71782912e+10, 1.30767437e+12, 2.09227899e+13, 3.55687428e+14, 6.40237371e+15, 1.21645100e+17, 2.43290201e+18, 5.10909422e+19, 1.12400073e+21, 2.58520167e+22
};

INLINE double binomial(int total, int chosen) { return FACT[total] / (FACT[chosen] * FACT[total - chosen]); }

static double ipow(double base, int expn) {
    double res = 1.0;
    for (int i = 0; i < expn; i++)
        res *= base;
    return res;
}

static int series_terms(double mag, int highest) {
    if (mag > 3.0)
        return 0;
    if (mag > 2.0)
        return highest <= 10 ? 0 : 15;
    if (mag > 1.0)
        return highest <= 7 ? 0 : 12;
    if (mag > 0.5)
        return highest <= 5 ? 0 : 7;
    return 6;
}

static void ang_ints(double arg, int highest, double *out) {
    const double mag = fabs(arg);
    const int terms = series_terms(mag, highest);
    if (terms == 0) {
        const double growing = exp(arg);
        out[0] = (growing - 1.0 / growing) / arg;
        for (int ord = 1; ord <= GEN_ORD + 1; ord++)
            out[ord] = (ord * out[ord - 1] + (ord % 2 ? -1.0 : 1.0) * growing - 1.0 / growing) / arg;
        return;
    }
    for (int ord = 0; ord <= GEN_ORD + 1; ord++) {
        if (mag <= 1.0e-6) {
            out[ord] = 2.0 * ((ord + 1) % 2) / (ord + 1.0);
            continue;
        }
        double total = 0.0, power = 1.0;
        for (int term = 0; term <= terms; term++) {
            total += power * (2.0 * ((term + ord + 1) % 2)) / (FACT[term] * (term + ord + 1));
            power *= -arg;
        }
        out[ord] = total;
    }
}

static double legendre_coeff(int lmom, int proj, int ord) {
    return sqrt(FACT[lmom - proj] / FACT[lmom + proj]) * (1.0 - 2.0 * (ord % 2)) * FACT[2 * lmom - 2 * ord] / (ipow(2.0, lmom) * FACT[ord] * FACT[lmom - ord] * FACT[lmom - 2 * ord - proj]);
}

static double rad_ang_sum(int radial_src, int radial_prt, int polar_src, int polar_prt,
    int proj, const double *radial, const double *ang) {
    double total = 0.0;
    for (int h0 = 0; h0 <= radial_src; h0++)
        for (int h1 = 0; h1 <= radial_prt; h1++) {
            const double outer = binomial(radial_src, h0) * binomial(radial_prt, h1);
            for (int h2 = 0; h2 <= polar_src; h2++)
                for (int h3 = 0; h3 <= polar_prt; h3++) {
                    const double middle = outer * binomial(polar_src, h2) * binomial(polar_prt, h3);
                    for (int fifth = 0; fifth <= proj; fifth++)
                        for (int sixth = 0; sixth <= proj; sixth++) {
                            const double wt = middle * binomial(proj, fifth) * binomial(proj, sixth) * (1.0 - 2.0 * ((proj + h1 + h3 + fifth + sixth) % 2));
                            const int radial_ord = radial_src + radial_prt - h0 - h1 + h2 + h3 + 2 * fifth;
                            total += wt * radial[radial_ord] * ang[h0 + h1 + h2 + h3 + 2 * sixth];
                        }
                }
        }
    return total;
}

/* Local-frame overlap matrix of two atoms and, when slope is given, its derivative in the distance. The auxiliary
 * integrals obey dA_n/dp = -A_{n+1} and dB_n/dq = -B_{n+1}, so the derivative is the same sum one order higher. */
void local_overlap(const int64_t *prin_src, const int64_t *prin_prt,
    const double *expn_src, const double *expn_prt, int ns, int np,
    double dist, int highest, double *out, double *slp) {
    memset(out, 0, (size_t)(ns * np) * sizeof(double));
    if (slp)
        memset(slp, 0, (size_t)(ns * np) * sizeof(double));
    const int shs_src = ns == 1 ? 1 : (ns == 4 ? 2 : 3), sh_pt = np == 1 ? 1 : (np == 4 ? 2 : 3);
    for (int ls = 0; ls < shs_src; ls++)
        for (int lp = 0; lp < sh_pt; lp++) {
            const int n_src = prin_src[ls] > ls + 1 ? (int)prin_src[ls] : ls + 1;
            const int n_prt = prin_prt[lp] > lp + 1 ? (int)prin_prt[lp] : lp + 1;
            const double zs = expn_src[ls], zp = expn_prt[lp];
            const double avg = (zs + zp) * dist * 0.5;
            double radial[RADIAL], ang[GEN_ORD + 2];
            radial[0] = exp(-avg) / avg;
            for (int ord = 1; ord < RADIAL; ord++)
                radial[ord] = ord / avg * radial[ord - 1] + radial[0];
            ang_ints((zs - zp) * dist * 0.5, highest, ang);
            const double norm = sqrt(zs * zp / (FACT[2 * n_src] * FACT[2 * n_prt]) * ((2 * ls + 1) * (2 * lp + 1)));
            const double scl = norm * ipow(dist, n_src + n_prt + 1) * ipow(zs, n_src) * ipow(zp, n_prt);
            const int lowest = ls < lp ? ls : lp;
            double value[3], deriv[3];
            for (int m = 0; m <= lowest; m++) {
                double total = 0.0, higher = 0.0;
                for (int s = 0; s <= ls - m; s += 2)
                    for (int p = 0; p <= lp - m; p += 2) {
                        const double wt = legendre_coeff(ls, m, s / 2) * legendre_coeff(lp, m, p / 2);
                        const int h0 = n_src - ls + s, h1 = n_prt - lp + p;
                        const int h2 = ls - m - s, h3 = lp - m - p;
                        total += wt * rad_ang_sum(h0, h1, h2, h3, m, radial, ang);
                        if (slp)
                            higher -= wt * 0.5 * ((zs + zp) * rad_ang_sum(h0, h1, h2, h3, m, radial + 1, ang) + (zs - zp) * rad_ang_sum(h0, h1, h2, h3, m, radial, ang + 1));
                    }
                const double fac = 0.5 * scl * (1.0 - 2.0 * ((lp - m) % 2));
                value[m] = fac * total;
                deriv[m] = fac * (higher + total * (n_src + n_prt + 1) / dist);
            }
            for (int row = SH_STARTS[ls]; row < SH_STARTS[ls + 1]; row++)
                for (int col = SH_STARTS[lp]; col < SH_STARTS[lp + 1]; col++)
                    if (PROJS[row] == PROJS[col]) {
                        out[row * np + col] = value[abs(PROJS[row])];
                        if (slp)
                            slp[row * np + col] = deriv[abs(PROJS[row])];
                    }
        }
}

/* transform[width][width] with molecular orbital a = sum_k T_ak local orbital k. */
void local_frame(const double *disp, double dist, int width, const double *forms,
    double xform[WIDTH][WIDTH]) {
    memset(xform, 0, sizeof(double) * WIDTH * WIDTH);
    xform[0][0] = 1.0;
    if (width == 1)
        return;
    double bond[3], h0[3], axes[3][3];
    for (int axis = 0; axis < 3; axis++)
        bond[axis] = disp[axis] / dist;
    int min_val = 0;
    for (int axis = 1; axis < 3; axis++)
        if (fabs(bond[axis]) < fabs(bond[min_val]))
            min_val = axis;
    for (int axis = 0; axis < 3; axis++)
        h0[axis] = -bond[min_val] * bond[axis];
    h0[min_val] += 1.0;
    const double len = sqrt(h0[0] * h0[0] + h0[1] * h0[1] + h0[2] * h0[2]);
    for (int axis = 0; axis < 3; axis++)
        h0[axis] /= len;
    for (int axis = 0; axis < 3; axis++) {
        const int next = (axis + 1) % 3, last = (axis + 2) % 3;
        axes[axis][0] = h0[axis];
        axes[axis][1] = bond[next] * h0[last] - bond[last] * h0[next];
        axes[axis][2] = bond[axis];
    }
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            xform[1 + i][1 + j] = axes[i][j];
    if (width <= 4)
        return;
    for (int n = 0; n < 5; n++) {
        const double *form = forms + 9 * n;
        double prod[3][3], rot[3][3];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                prod[i][j] = axes[i][0] * form[j] + axes[i][1] * form[3 + j] + axes[i][2] * form[6 + j];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                rot[i][j] = prod[i][0] * axes[j][0] + prod[i][1] * axes[j][1] + prod[i][2] * axes[j][2];
        for (int m = 0; m < 5; m++) {
            double total = 0.0;
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    total += forms[9 * m + 3 * i + j] * rot[i][j];
            xform[4 + m][4 + n] = total;
        }
    }
}

/* Resonance, core attraction, repulsion, and core monopole of one atom pair in its local frame. */

/* Core attraction of one atom's orbital products and, when slope is given, its derivative in the distance. */
static void loc_attr(const atoms_t *atoms, const prep_t *prepared, int64_t atom, int64_t core, double dist,
    double toward_core, double wt, double wt_slp, double *attr, double *slp) {
    const int count = (int)atoms->cnts[atom];
    const int act = atoms->full_core_attr[atom] ? count : 1;
    const double core_rad = atoms->core_rad[core], charge = -atoms->core_chgs[core];
    double inter[64], change[64];
    double *const steep = slp ? change : NULL;
    memset(attr, 0, (size_t)(count * count) * sizeof(double));
    if (slp)
        memset(slp, 0, (size_t)(count * count) * sizeof(double));
    if (count > 4) {
        const chg_t *c = &prepared->model[2][atom];
        core_int(c, toward_core, core_rad, dist, inter, steep);
        for (int a = 0; a < count; a++)
            for (int b = 0; b < count; b++) {
                attr[a * count + b] = expand_prod(c, a, b, inter);
                if (slp)
                    slp[a * count + b] = expand_prod(c, a, b, change);
            }
    }
    const int sharp = act < 4 ? act : 4;
    const chg_t *c = &prepared->model[1][atom];
    core_int(c, toward_core, core_rad, dist, inter, steep);
    for (int a = 0; a < sharp; a++)
        for (int b = 0; b < sharp; b++) {
            attr[a * count + b] = expand_prod(c, a, b, inter);
            if (slp)
                slp[a * count + b] = expand_prod(c, a, b, change);
        }
    if (slp) {
        for (int a = 0; a < count * count; a++)
            slp[a] = wt_slp * attr[a] + wt * slp[a];
        for (int a = 0; a < act; a++)
            slp[a * count + a] -= wt_slp / dist + (1.0 - wt) / (dist * dist);
        for (int a = 0; a < count * count; a++)
            slp[a] *= charge;
    }
    for (int a = 0; a < count * count; a++)
        attr[a] *= wt;
    for (int a = 0; a < act; a++)
        attr[a * count + a] += (1.0 - wt) / dist;
    for (int a = 0; a < count * count; a++)
        attr[a] *= charge;
}

static void sh_range(int count, int lmom, int *start, int *stop) {
    *start = SH_STARTS[lmom];
    const int end = SH_STARTS[lmom + 1] < count ? SH_STARTS[lmom + 1] : count;
    *stop = end > *start ? end : *start;
}

static void coul_shft(double *tensor, int ns, int np, int bra_lmom, int ket_lmom) {
    int bra0, bra1, ket0, ket1;
    sh_range(ns, bra_lmom, &bra0, &bra1);
    sh_range(np, ket_lmom, &ket0, &ket1);
    const int size = (bra1 - bra0) * (ket1 - ket0);
    if (size == 0)
        return;
    double total = 0.0;
    for (int a = bra0; a < bra1; a++)
        for (int c = ket0; c < ket1; c++)
            total += tensor[((a * ns + a) * np + c) * np + c];
    const double sh = tensor[0] - total / size;
    for (int a = bra0; a < bra1; a++)
        for (int c = ket0; c < ket1; c++)
            tensor[((a * ns + a) * np + c) * np + c] += sh;
}

static void attr_shft(double *attr, int count, int lmom) {
    int start, stop;
    sh_range(count, lmom, &start, &stop);
    const int size = stop - start;
    if (size == 0)
        return;
    double trace = 0.0;
    for (int a = start; a < stop; a++)
        trace += attr[a * count + a];
    const double sh = attr[0] - trace / size;
    for (int a = start; a < stop; a++)
        attr[a * count + a] += sh;
}

static void bal_terms(const atoms_t *atoms, int64_t src, int64_t prt, pair_t *pair) {
    const int ns = pair->ns, np = pair->np;
    if (atoms->coul_bal[src]) {
        if (np > 1) {
            coul_shft(pair->tensor, ns, np, 2, 1);
            attr_shft(pair->attr_src, ns, 1);
        }
        coul_shft(pair->tensor, ns, np, 2, 0);
        attr_shft(pair->attr_src, ns, 2);
    }
    if (atoms->coul_bal[prt]) {
        if (atoms->coul_bal[src])
            coul_shft(pair->tensor, ns, np, 2, 2);
        if (ns > 1) {
            coul_shft(pair->tensor, ns, np, 1, 2);
            attr_shft(pair->attr_prt, np, 1);
        }
        coul_shft(pair->tensor, ns, np, 0, 2);
        attr_shft(pair->attr_prt, np, 2);
    }
}

/* Every integral of one pair in its local frame; slope, when given, receives their derivatives in the distance. */
void local_pair(const atoms_t *atoms, const prep_t *prepared, const pair_set_t *cfg, int64_t src,
    int64_t prt, const double *disp, pair_t *pair, pair_t *slp) {
    const double dst = sqrt(disp[0] * disp[0] + disp[1] * disp[1] + disp[2] * disp[2]);
    const int ns = (int)atoms->cnts[src], np = (int)atoms->cnts[prt];
    pair->ns = ns, pair->np = np, pair->dist = dst, pair->wid = ns > np ? ns : np;
    local_frame(disp, dst, pair->wid, atoms->diff_forms, pair->xform);
    if (slp)
        slp->ns = ns, slp->np = np, slp->dist = dst, slp->wid = pair->wid;

    int highest = GEN_ORD;
    if (atoms->light_ovlp[src] && atoms->light_ovlp[prt])
        highest = (int)(atoms->prin_nums[3 * src] + atoms->prin_nums[3 * prt]);
    memset(pair->reson, 0, (size_t)(ns * np) * sizeof(double));
    if (slp)
        memset(slp->reson, 0, (size_t)(ns * np) * sizeof(double));
    if (dst < cfg->ovlp_cut) {
        local_overlap(atoms->prin_nums + 3 * src, atoms->prin_nums + 3 * prt,
            atoms->slater_expn + 3 * src, atoms->slater_expn + 3 * prt, ns, np, dst,
            highest, pair->reson, slp ? slp->reson : NULL);
        for (int a = 0; a < ns; a++)
            for (int c = 0; c < np; c++) {
                const double stren = 0.5 * (atoms->resons[3 * src + LMOM[a]] + atoms->resons[3 * prt + LMOM[c]]);
                pair->reson[a * np + c] *= stren;
                if (slp)
                    slp->reson[a * np + c] *= stren;
            }
    }

    const double off = dst - cfg->feather_cut;
    const double decay = off < 0.0 ? exp(-off * off * cfg->feather_steep) : 1.0;
    const double wt = off < 0.0 ? 1.0 - decay : 0.0;
    const double wt_slp = off < 0.0 ? 2.0 * cfg->feather_steep * off * decay : 0.0;
    const int size = ns * ns * np * np;
    const int sharp_src = ns < 4 ? ns : 4, sharp_partner = np < 4 ? np : 4;
    double *const change = slp ? slp->tensor : NULL;
    memset(pair->tensor, 0, (size_t)size * sizeof(double));
    if (slp)
        memset(change, 0, (size_t)size * sizeof(double));
    if (pair->wid > 4)
        ctr_rep(&prepared->model[2][src], &prepared->model[2][prt], ns, np, ns, np, sharp_src,
            sharp_partner, dst, pair->tensor, change);
    ctr_rep(&prepared->model[0][src], &prepared->model[0][prt], sharp_src, sharp_partner, ns, np,
        0, 0, dst, pair->tensor, change);
    const double pt = (1.0 - wt) / dst;
    const double pt_slp = -wt_slp / dst - (1.0 - wt) / (dst * dst);
    if (slp)
        for (int i = 0; i < size; i++)
            change[i] = wt_slp * pair->tensor[i] + wt * change[i];
    for (int i = 0; i < size; i++)
        pair->tensor[i] *= wt;
    for (int a = 0; a < ns; a++)
        for (int c = 0; c < np; c++) {
            const int idx = ((a * ns + a) * np + c) * np + c;
            pair->tensor[idx] += pt;
            if (slp)
                change[idx] += pt_slp;
        }

    loc_attr(atoms, prepared, src, prt, dst, 1.0, wt, wt_slp, pair->attr_src,
        slp ? slp->attr_src : NULL);
    loc_attr(atoms, prepared, prt, src, dst, -1.0, wt, wt_slp,
        pair->attr_prt, slp ? slp->attr_prt : NULL);
    /* the shifts are linear in the integrals, so they apply to the derivatives unchanged */
    bal_terms(atoms, src, prt, pair);
    if (slp)
        bal_terms(atoms, src, prt, slp);

    const double rad = atoms->core_rad[src] + atoms->core_rad[prt];
    const double square = dst * dst + rad * rad, inv = 1.0 / sqrt(square);
    pair->monop = wt * inv + pt;
    if (slp)
        slp->monop = wt_slp * inv - wt * dst * inv / square + pt_slp;
}

/* Rotations between the local and molecular frames, block diagonal in the s, p, and d shells. */

/* data[outer][n][inner]: x_a <- sum_k T[a][k] x_k (forward) or sum_k T[k][a] x_k (transposed) within each shell. */
void rot_idx(double *data, int outer, int n, int inner, const double xform[WIDTH][WIDTH],
    int trans) {
    for (int sh = 1; sh < 3; sh++) {
        const int start = SH_STARTS[sh], size = SH_STARTS[sh + 1] - start;
        if (n <= start)
            return;
        double mat[5][5], scr[5 * 729];
        for (int a = 0; a < size; a++)
            for (int k = 0; k < size; k++)
                mat[a][k] = trans ? xform[start + k][start + a] : xform[start + a][start + k];
        for (int o = 0; o < outer; o++) {
            double *blk = data + (size_t)(o * n + start) * inner;
            memcpy(scr, blk, (size_t)(size * inner) * sizeof(double));
            for (int a = 0; a < size; a++) {
                double *restrict out = blk + a * inner;
                const double h0 = mat[a][0];
                for (int i = 0; i < inner; i++)
                    out[i] = h0 * scr[i];
                for (int k = 1; k < size; k++) {
                    const double fac = mat[a][k];
                    const double *restrict in = scr + k * inner;
                    for (int i = 0; i < inner; i++)
                        out[i] += fac * in[i];
                }
            }
        }
    }
}

void pair_to_mol(pair_t *pair) {
    const int ns = pair->ns, np = pair->np;
    if (pair->wid == 1)
        return;
    rot_idx(pair->reson, 1, ns, np, pair->xform, 0);
    rot_idx(pair->reson, ns, np, 1, pair->xform, 0);
    rot_idx(pair->attr_src, 1, ns, ns, pair->xform, 0);
    rot_idx(pair->attr_src, ns, ns, 1, pair->xform, 0);
    rot_idx(pair->attr_prt, 1, np, np, pair->xform, 0);
    rot_idx(pair->attr_prt, np, np, 1, pair->xform, 0);
    rot_idx(pair->tensor, 1, ns, ns * np * np, pair->xform, 0);
    rot_idx(pair->tensor, ns, ns, np * np, pair->xform, 0);
    rot_idx(pair->tensor, ns * ns, np, np, pair->xform, 0);
    rot_idx(pair->tensor, ns * ns * np, np, 1, pair->xform, 0);
}

void gdft_loc_frame(const double *disp, double dist, int64_t width, const double *forms, double *out) {
    GDFT_SPAN_FN("nddo");
    double xform[WIDTH][WIDTH];
    local_frame(disp, dist, (int)width, forms, xform);
    for (int64_t a = 0; a < width; a++)
        memcpy(out + a * width, xform[a], (size_t)width * sizeof(double));
}

/* The NDDO self-consistent field: DIIS with initial damping, then the descent along unstable orbital rotations. */

void geom_build(const model_t *model, const double *xyz_at, int nthreads, geom_t *geom) {
    const atoms_t *atoms = model->atoms;
    const int64_t natom = atoms->atom_cnt, norb = atoms->offs[natom];
    nthreads = nddo_thrs(natom, nthreads);
    int64_t len = 0;
    for (int64_t src = 0; src < natom; src++)
        for (int64_t prt = src + 1; prt < natom; prt++)
            len += atoms->cnts[src] * atoms->cnts[src] * atoms->cnts[prt] * atoms->cnts[prt];
    geom->atom_cnt = natom;
    geom->orb_cnt = norb;
    geom->nthreads = nthreads;
    geom->xyz = xyz_at;
    geom->mat = gdft_take((size_t)(norb * norb) * sizeof(double));
    geom->rep = gdft_take((size_t)(len + 1) * sizeof(double));
    geom->monops = gdft_take((size_t)(natom * natom) * sizeof(double));
    gdft_pair_ints(atoms, model->pairs, xyz_at, nthreads, geom->mat, geom->rep,
        geom->monops);
    for (int64_t i = 0; i < norb; i++)
        geom->mat[i * norb + i] += model->e_1c[i];
    const gdft_mark mark = gdft_arena_mark();
    double *scr = gdft_take((size_t)(3 * natom) * sizeof(double));
    geom->core_rep = gdft_core_rep(atoms, model->core, xyz_at, geom->monops);
    geom->disp = gdft_disp(atoms, model->disp, xyz_at, scr);
    geom->hbonds = gdft_hbonds(model->sites, model->bonds, xyz_at, scr);
    gdft_arena_free(mark);
}

void state_alloc(const model_t *model, state_t *state) {
    const int64_t norb = model->atoms->offs[model->atoms->atom_cnt], spins = model->spins;
    state->dens = gdft_take_zeros((size_t)(spins * norb * norb) * sizeof(double));
    state->vecs = gdft_take_zeros((size_t)(spins * norb * norb) * sizeof(double));
    state->fock = gdft_take_zeros((size_t)(spins * norb * norb) * sizeof(double));
    state->orb_e = gdft_take_zeros((size_t)(spins * norb) * sizeof(double));
}

/* O(N log N) spatial-hash near-field + Barnes-Hut far-field monopole Coulomb/exchange for large NDDO systems. */
typedef struct {
    double cx, cy, cz, half, q;
    double qx, qy, qz;
    int child[8];
    int64_t a0, a1;
} nddo_oct_t;

static int nddo_oct_build(nddo_oct_t *nodes, int *n_used, int cap, int64_t *idx, const double *xyz,
    const double *q, int64_t a0, int64_t a1, double cx, double cy, double cz, double half, int depth) {
    if (*n_used >= cap) return -1;
    const int id = (*n_used)++;
    nddo_oct_t *nd = &nodes[id];
    nd->cx = cx, nd->cy = cy, nd->cz = cz, nd->half = half;
    nd->a0 = a0, nd->a1 = a1;
    for (int c = 0; c < 8; c++) nd->child[c] = -1;
    double qt = 0.0, qx = 0.0, qy = 0.0, qz = 0.0;
    for (int64_t k = a0; k < a1; k++) {
        const int64_t a = idx[k];
        const double qa = q[a];
        qt += qa;
        qx += qa * xyz[3 * a + 0];
        qy += qa * xyz[3 * a + 1];
        qz += qa * xyz[3 * a + 2];
    }
    nd->q = qt;
    if (fabs(qt) > 1e-14) {
        nd->qx = qx / qt, nd->qy = qy / qt, nd->qz = qz / qt;
    } else {
        nd->qx = cx, nd->qy = cy, nd->qz = cz;
    }
    if (a1 - a0 <= 8 || depth >= 14 || half < 1e-3)
        return id;
    int64_t cnt[8] = { 0 }, off[9] = { 0 };
    for (int64_t k = a0; k < a1; k++) {
        const int64_t a = idx[k];
        const int oct = (xyz[3 * a + 0] >= cx ? 1 : 0) | (xyz[3 * a + 1] >= cy ? 2 : 0) | (xyz[3 * a + 2] >= cz ? 4 : 0);
        cnt[oct]++;
    }
    off[0] = a0;
    for (int c = 0; c < 8; c++) off[c + 1] = off[c] + cnt[c];
    int64_t cur[8];
    for (int c = 0; c < 8; c++) cur[c] = off[c];
    for (int c = 0; c < 8; c++) {
        while (cur[c] < off[c + 1]) {
            const int64_t a = idx[cur[c]];
            const int oct = (xyz[3 * a + 0] >= cx ? 1 : 0) | (xyz[3 * a + 1] >= cy ? 2 : 0) | (xyz[3 * a + 2] >= cz ? 4 : 0);
            if (oct == c) {
                cur[c]++;
            } else {
                const int64_t tmp = idx[cur[oct]];
                idx[cur[oct]++] = a;
                idx[cur[c]] = tmp;
            }
        }
    }
    const double nh = 0.5 * half;
    for (int c = 0; c < 8; c++) {
        if (off[c] < off[c + 1]) {
            const double ncx = cx + ((c & 1) ? nh : -nh);
            const double ncy = cy + ((c & 2) ? nh : -nh);
            const double ncz = cz + ((c & 4) ? nh : -nh);
            nd->child[c] = nddo_oct_build(nodes, n_used, cap, idx, xyz, q, off[c], off[c + 1], ncx, ncy, ncz, nh, depth + 1);
        }
    }
    return id;
}

static double nddo_oct_eval_far(const nddo_oct_t *nodes, int root, const int64_t *idx, const double *xyz,
    const double *q, int64_t a, double rcut2) {
    if (root < 0) return 0.0;
    const double ax = xyz[3 * a + 0], ay = xyz[3 * a + 1], az = xyz[3 * a + 2];
    int stack[128];
    int sp = 0;
    stack[sp++] = root;
    double pot = 0.0;
    while (sp > 0) {
        const nddo_oct_t *nd = &nodes[stack[--sp]];
        const double dx = nd->qx - ax, dy = nd->qy - ay, dz = nd->qz - az;
        const double r2 = dx * dx + dy * dy + dz * dz;
        const double sz = 2.0 * nd->half;
        int has_child = 0;
        for (int c = 0; c < 8; c++) if (nd->child[c] >= 0) { has_child = 1; break; }
        /* Accept monopole MAC only when entire box is strictly outside near-field cutoff rcut */
        const double d_box = sqrt(r2) - 1.73205080757 * nd->half;
        if (d_box > 16.0 && sz * sz < 0.25 * r2) {
            pot += nd->q / sqrt(r2);
            continue;
        }
        if (has_child) {
            for (int c = 0; c < 8; c++)
                if (nd->child[c] >= 0 && sp < 128)
                    stack[sp++] = nd->child[c];
        } else {
            for (int64_t k = nd->a0; k < nd->a1; k++) {
                const int64_t b = idx[k];
                if (b == a) continue;
                const double rx = xyz[3 * b + 0] - ax, ry = xyz[3 * b + 1] - ay, rz = xyz[3 * b + 2] - az;
                const double d2 = rx * rx + ry * ry + rz * rz;
                if (d2 > rcut2)
                    pot += q[b] / sqrt(d2);
            }
        }
    }
    return pot;
}

static void nddo_coul_ex_fmm(const atoms_t *atoms, const double *xyz, const double *total, const double *spin,
    const double *rep, int64_t sets, int nthreads, double *output) {
    const int64_t natom = atoms->atom_cnt, norb = atoms->offs[natom], width = atoms->wid;
    const int64_t square = norb * norb, stride = natom * sets * WIDTH2;
    const int nth = nddo_thrs(natom, nthreads);
    const gdft_mark mk = gdft_arena_mark();
    const int64_t npair = natom * (natom - 1) / 2;
    int64_t *offs = gdft_take((size_t)(npair + 1) * sizeof(int64_t));
    pair_offs(atoms, offs);
    double *packed = gdft_take_zeros((size_t)stride * sizeof(double));
    double *acc_all = gdft_take_zeros((size_t)nth * (size_t)stride * sizeof(double));
    double *q_elec = gdft_take_zeros((size_t)natom * sizeof(double));
    memset(output, 0, (size_t)(sets * square) * sizeof(double));
    for (int64_t atom = 0; atom < natom; atom++) {
        const int cnt = (int)atoms->cnts[atom];
        const int64_t h0 = atoms->offs[atom];
        double qa = 0.0;
        for (int i = 0; i < cnt; i++)
            qa += total[(h0 + i) * norb + (h0 + i)];
        q_elec[atom] = qa;
        for (int64_t set = 0; set < sets; set++)
            nddo_gather(total + set * square, norb, h0, h0, cnt, cnt, packed + (atom * sets + set) * WIDTH2);
    }
    /* Spatial hash cell list for exact near-field pairs (r <= 16 bohr) */
    const double rcut = 16.0, rcut2 = rcut * rcut, inv_cw = 1.0 / rcut;
    int64_t nbuck = 256;
    while (nbuck < 2 * natom && nbuck < (1LL << 26)) nbuck <<= 1;
    const int64_t hmask = nbuck - 1;
    int64_t *ch_head = gdft_take((size_t)nbuck * sizeof(int64_t));
    int64_t *ch_next = gdft_take((size_t)natom * sizeof(int64_t));
    int64_t *acx = gdft_take((size_t)natom * sizeof(int64_t));
    int64_t *acy = gdft_take((size_t)natom * sizeof(int64_t));
    int64_t *acz = gdft_take((size_t)natom * sizeof(int64_t));
    for (int64_t h = 0; h < nbuck; h++) ch_head[h] = -1;
    double xmin = xyz[0], xmax = xyz[0], ymin = xyz[1], ymax = xyz[1], zmin = xyz[2], zmax = xyz[2];
    for (int64_t a = 0; a < natom; a++) {
        const double x = xyz[3 * a + 0], y = xyz[3 * a + 1], z = xyz[3 * a + 2];
        if (x < xmin) xmin = x; if (x > xmax) xmax = x;
        if (y < ymin) ymin = y; if (y > ymax) ymax = y;
        if (z < zmin) zmin = z; if (z > zmax) zmax = z;
        const int64_t gx = (int64_t)floor(x * inv_cw);
        const int64_t gy = (int64_t)floor(y * inv_cw);
        const int64_t gz = (int64_t)floor(z * inv_cw);
        acx[a] = gx, acy[a] = gy, acz[a] = gz;
        const uint64_t h = ((uint64_t)gx * 73856093ULL ^ (uint64_t)gy * 19349663ULL ^ (uint64_t)gz * 83492791ULL) & (uint64_t)hmask;
        ch_next[a] = ch_head[h];
        ch_head[h] = a;
    }
    /* Barnes-Hut octree for O(N log N) far-field monopole Coulomb (r > 16 bohr) */
    const int oct_cap = (int)(4 * natom + 64);
    nddo_oct_t *nodes = gdft_take((size_t)oct_cap * sizeof(nddo_oct_t));
    int64_t *oidx = gdft_take((size_t)natom * sizeof(int64_t));
    for (int64_t a = 0; a < natom; a++) oidx[a] = a;
    int n_used = 0;
    const double cx0 = 0.5 * (xmin + xmax), cy0 = 0.5 * (ymin + ymax), cz0 = 0.5 * (zmin + zmax);
    double half0 = 0.5 * fmax(fmax(xmax - xmin, ymax - ymin), zmax - zmin) + 1.0;
    const int root = nddo_oct_build(nodes, &n_used, oct_cap, oidx, xyz, q_elec, 0, natom, cx0, cy0, cz0, half0, 0);

#ifdef _OPENMP
#pragma omp parallel num_threads(nth) if (nth > 1)
#endif
    {
#ifdef _OPENMP
        const int thr = omp_get_thread_num();
#else
        const int thr = 0;
#endif
        double *acc = acc_all + (size_t)thr * (size_t)stride;
        double cross_buf[2 * WIDTH2], ex_buf[2 * WIDTH2];
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int64_t source = 0; source < natom; source++) {
            const int ns = (int)atoms->cnts[source];
            const int64_t h0 = atoms->offs[source];
            const double *restrict one = atoms->one_ctr + (size_t)source * width * width * width * width;
            const double vfar = nddo_oct_eval_far(nodes, root, oidx, xyz, q_elec, source, rcut2);
            for (int64_t set = 0; set < sets; set++) {
                const double *restrict dens = packed + (source * sets + set) * WIDTH2;
                double *restrict out = acc + (source * sets + set) * WIDTH2;
                for (int a = 0; a < ns; a++) {
                    out[a * ns + a] += vfar;
                    for (int b = 0; b < ns; b++) {
                        double coul = 0.0, swp = 0.0;
                        for (int c = 0; c < ns; c++)
                            for (int d = 0; d < ns; d++) {
                                coul += one[((a * width + b) * width + c) * width + d] * dens[c * ns + d];
                                swp += one[((a * width + c) * width + b) * width + d] * spin[set * square + (h0 + c) * norb + h0 + d];
                            }
                        out[a * ns + b] += coul - swp;
                    }
                }
            }
            const double sx = xyz[3 * source + 0], sy = xyz[3 * source + 1], sz = xyz[3 * source + 2];
            for (int64_t dcx = -1; dcx <= 1; dcx++)
                for (int64_t dcy = -1; dcy <= 1; dcy++)
                    for (int64_t dcz = -1; dcz <= 1; dcz++) {
                        const int64_t nx = acx[source] + dcx, ny = acy[source] + dcy, nz = acz[source] + dcz;
                        const uint64_t h = ((uint64_t)nx * 73856093ULL ^ (uint64_t)ny * 19349663ULL ^ (uint64_t)nz * 83492791ULL) & (uint64_t)hmask;
                        for (int64_t prt = ch_head[h]; prt >= 0; prt = ch_next[prt]) {
                            if (prt <= source || acx[prt] != nx || acy[prt] != ny || acz[prt] != nz)
                                continue;
                            const double dx = xyz[3 * prt + 0] - sx;
                            const double dy = xyz[3 * prt + 1] - sy;
                            const double dz = xyz[3 * prt + 2] - sz;
                            if (dx * dx + dy * dy + dz * dz > rcut2)
                                continue;
                            const int np = (int)atoms->cnts[prt];
                            const int64_t h1 = atoms->offs[prt];
                            for (int64_t set = 0; set < sets; set++)
                                nddo_gather(spin + set * square, norb, h0, h1, ns, np, cross_buf + set * WIDTH2);
                            fock_dispatch(ns, np, rep + offs[pair_idx(natom, source, prt)], sets,
                                packed + source * sets * WIDTH2, packed + prt * sets * WIDTH2, cross_buf,
                                acc + source * sets * WIDTH2, acc + prt * sets * WIDTH2, ex_buf);
                            for (int64_t set = 0; set < sets; set++) {
                                double *out = output + set * square;
                                for (int a = 0; a < ns; a++)
                                    for (int c = 0; c < np; c++)
                                        out[(h0 + a) * norb + h1 + c] = out[(h1 + c) * norb + h0 + a] = -ex_buf[set * WIDTH2 + a * np + c];
                            }
                        }
                    }
        }
    }
    for (int64_t atom = 0; atom < natom; atom++) {
        const int count = (int)atoms->cnts[atom];
        const int64_t h0 = atoms->offs[atom];
        for (int t = 0; t < nth; t++)
            for (int64_t set = 0; set < sets; set++) {
                const double *blk = acc_all + (size_t)t * (size_t)stride + (atom * sets + set) * WIDTH2;
                for (int a = 0; a < count; a++)
                    for (int b = 0; b < count; b++)
                        output[set * square + (h0 + a) * norb + h0 + b] += blk[a * count + b];
            }
    }
    gdft_arena_free(mk);
}

/* Closed-shell channels store the total density; every spin sees half of it. */
void fock_mats(const model_t *model, const geom_t *geom, const double *dens, double *fock) {
    const int64_t norb = geom->orb_cnt, square = norb * norb, spins = model->spins;
    const gdft_mark mark = gdft_arena_mark();
    double *total = gdft_take((size_t)(spins * square) * sizeof(double));
    double *spin = gdft_take((size_t)(spins * square) * sizeof(double));
    for (int64_t i = 0; i < square; i++)
        total[i] = spins == 1 ? dens[i] : dens[i] + dens[square + i];
    if (spins == 2)
        memcpy(total + square, total, (size_t)square * sizeof(double));
    for (int64_t i = 0; i < spins * square; i++)
        spin[i] = spins == 1 ? 0.5 * dens[i] : dens[i];
    if (model->atoms->atom_cnt >= 128 && geom->xyz)
        nddo_coul_ex_fmm(model->atoms, geom->xyz, total, spin, geom->rep, spins, geom->nthreads, fock);
    else
        gdft_coul_ex(model->atoms, total, spin, geom->rep, spins, geom->nthreads, fock);
    for (int64_t s = 0; s < spins; s++) {
        double *fs = fock + s * square;
        for (int64_t i = 0; i < square; i++)
            fs[i] += geom->mat[i];
        const int64_t na_f = model->atoms->atom_cnt;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(geom->nthreads) if (geom->nthreads > 1 && na_f >= PAR_NATM)
#endif
        for (int64_t a = 0; a < na_f; a++) {
            const int64_t h0 = model->atoms->offs[a], cnt = model->atoms->cnts[a];
            for (int64_t i = 0; i < cnt; i++)
                for (int64_t j = 0; j < i; j++) {
                    const double v = 0.5 * (fs[(h0 + i) * norb + h0 + j] + fs[(h0 + j) * norb + h0 + i]);
                    fs[(h0 + i) * norb + h0 + j] = fs[(h0 + j) * norb + h0 + i] = v;
                }
        }
    }
    gdft_arena_free(mark);
}

/* P = (2 for closed shells) V_occ^T V_occ with one orbital per row of V. */
void orb_dens(const model_t *model, const double *vecs, double *dens) {
    const int64_t norb = model->atoms->offs[model->atoms->atom_cnt], square = norb * norb;
    for (int64_t s = 0; s < model->spins; s++) {
        double *spin = dens + s * square;
        memset(spin, 0, (size_t)square * sizeof(double));
        if (model->occ[s] == 0)
            continue;
        model->blas->dsyrk(ROW_MAJOR, UPPER, TRANS, norb, model->occ[s], model->spins == 1 ? 2.0 : 1.0,
            vecs + s * square, norb, 0.0, spin, norb);
        for (int64_t i = 0; i < norb; i++)
            for (int64_t j = 0; j < i; j++)
                spin[i * norb + j] = spin[j * norb + i];
    }
}

/* MOPAC's diagonal atomic populations (moldat), shared between the spins; an unrestricted singlet alternates factors
 * across orbitals to break the spin symmetry (MOPAC iter). */
void scf_init_dens(const model_t *model, double *dens) {
    const atoms_t *atoms = model->atoms;
    const int64_t norb = atoms->offs[atoms->atom_cnt];
    const double sh = model->chg / norb;
    const gdft_mark mark = gdft_arena_mark();
    double *pops = gdft_take_zeros((size_t)norb * sizeof(double));
    for (int64_t atom = 0; atom < atoms->atom_cnt; atom++) {
        const int64_t start = atoms->offs[atom], count = atoms->cnts[atom];
        const double charge = atoms->core_chgs[atom];
        if (count == 1) {
            pops[start] = charge - sh;
        } else if (!model->trans[atom]) {
            for (int64_t i = 0; i < count; i++)
                pops[start + i] = i < 4 ? 0.25 * charge - sh : -sh;
        } else { /* a transition metal fills s, then d, then p, at most two electrons per orbital */
            double rem = charge - count * sh;
            pops[start] = fmin(fmax(rem, 0.0), 2.0);
            rem -= 2.0;
            if (rem <= 0.0)
                continue;
            for (int i = 4; i < 9; i++)
                pops[start + i] = fmin(fmax(rem / 5, 0.0), 2.0);
            rem -= 5 * 2.0;
            if (rem > 0.0)
                for (int i = 1; i < 4; i++)
                    pops[start + i] = rem / 3;
        }
    }
    memset(dens, 0, (size_t)(model->spins * norb * norb) * sizeof(double));
    const double alpha = model->occ[0], beta = model->occ[1];
    for (int64_t i = 0; i < norb; i++) {
        if (model->spins == 1) {
            dens[i * norb + i] = pops[i];
            continue;
        }
        const double up = alpha + beta > 0.0 ? alpha / (alpha + beta) : 0.5;
        const double down = alpha + beta > 0.0 ? beta / (alpha + beta) : 0.5;
        const double fac = alpha == beta ? (i % 2 == 0 ? model->scf->asym : 1.0 / model->scf->asym) : 1.0;
        const double pattern = norb % 2 == 0 ? fac : 1.0 / fac;
        dens[i * norb + i] = pops[i] * up * fac;
        dens[norb * norb + i * norb + i] = pops[i] * down / pattern;
    }
    gdft_arena_free(mark);
}

static int nddo_sp2_dens(const model_t *model, int64_t norb, const double *fock, double *dens_out, int nthreads) {
    const double fac = (model->spins == 1) ? 2.0 : 1.0;
    const int nth = nthreads > 0 ? nthreads : 1;
    const gdft_mark mk = gdft_arena_mark();
    for (int64_t s = 0; s < model->spins; s++) {
        gdft_bcsr fb = { 0 }, pb = { 0 };
        if (gdft_bcsr_from_dense(norb, 16, fock + s * norb * norb, 1e-8, &fb) != 0
            || gdft_bcsr_sp2(model->blas, model->occ[s], &fb, 1e-8, 1e-8, 60, &pb, NULL, nth) != 0
            || gdft_bcsr_to_dense(&pb, dens_out + s * norb * norb) != 0) {
            gdft_arena_free(mk);
            return -1;
        }
        if (fac != 1.0) {
            double *ds = dens_out + s * norb * norb;
            for (int64_t k = 0; k < norb * norb; k++) ds[k] *= fac;
        }
    }
    gdft_arena_free(mk);
    return 0;
}

static void diag(const model_t *model, int64_t norb, const double *fock, double *vecs, double *energies) {
    for (int64_t s = 0; s < model->spins; s++) {
        memcpy(vecs + s * norb * norb, fock + s * norb * norb, (size_t)(norb * norb) * sizeof(double));
        gdft_eigh(model->blas, norb, vecs + s * norb * norb, energies + s * norb);
    }
}

static void converge(const model_t *model, const geom_t *geom, const double *init, int need_vecs, state_t *state) {
    const scf_set_t *cfg = model->scf;
    const int64_t norb = geom->orb_cnt, square = norb * norb, size = model->spins * square;
    const int nth = geom->nthreads > 0 ? geom->nthreads : 1;
    const gdft_mark mark = gdft_arena_mark();
    diis_t diis;
    diis_alloc(&diis, cfg->diis_space, size);
    double *error = gdft_take((size_t)size * sizeof(double));
    double *prod = gdft_take((size_t)square * sizeof(double));
    double *zeff = gdft_take((size_t)size * sizeof(double));
    double *fprev = gdft_take((size_t)size * sizeof(double));
    memcpy(state->dens, init, (size_t)size * sizeof(double));
    const double cst = geom->core_rep + geom->disp + geom->hbonds;
    double prev = 0.0, prev_err = 1e9;
    state->conv = 0;
    state->elec = 0.0;
    int64_t iter = 0;
    int high_err = 0;
    for (; iter < cfg->max_iter; iter++) {
        fock_mats(model, geom, state->dens, state->fock);
        double elec_sum = 0.0, largest = 0.0;
        for (int64_t s = 0; s < model->spins; s++) {
            const double *dens = state->dens + s * square, *fock = state->fock + s * square;
            elec_sum += dot_prod(dens, geom->mat, square) + dot_prod(dens, fock, square);
            /* the Pulay commutator FP - PF of symmetric F and P (BCSR for norb >= 256) */
            int used_bcsr = 0;
            if (norb >= 256) {
                const gdft_mark cm = gdft_arena_mark();
                gdft_bcsr fb = { 0 }, pb = { 0 }, fpb = { 0 };
                if (gdft_bcsr_from_dense(norb, 16, fock, 1e-8, &fb) == 0
                    && gdft_bcsr_from_dense(norb, 16, dens, 1e-8, &pb) == 0
                    && gdft_bcsr_gemm(model->blas, &fb, &pb, 1.0, 1e-8, &fpb, nth) == 0
                    && gdft_bcsr_to_dense(&fpb, prod) == 0)
                    used_bcsr = 1;
                gdft_arena_free(cm);
            }
            if (!used_bcsr)
                mul(model->blas, 0, 0, norb, norb, norb, fock, dens, prod);
            for (int64_t i = 0; i < norb; i++)
                for (int64_t j = 0; j < norb; j++) {
                    const double value = prod[i * norb + j] - prod[j * norb + i];
                    error[s * square + i * norb + j] = value;
                    if (fabs(value) > largest)
                        largest = fabs(value);
                }
        }
        state->elec = 0.5 * elec_sum;
        const double e = state->elec + cst;
        const double etol = fmax(cfg->e_tol, 2e-6 * fmax(1.0, fabs(e)));
        const double gtol = iter >= 40 ? fmax(cfg->err_tol, 3e-4) : cfg->err_tol;
        if (iter > 0 && largest < 0.08 && fabs(e - prev) <= etol && largest < gtol) {
            state->conv = 1;
            if (need_vecs || norb < 256)
                diag(model, norb, state->fock, state->vecs, state->orb_e);
            break;
        }
        const int bad = (iter > 0 && (e > prev + 0.05 || (iter >= 2 && largest > 1.5 * prev_err)));
        if (bad && iter >= 2)
            high_err = 1;
        const double dcut = high_err ? 0.08 : 0.52;
        if (bad)
            diis.cnt = diis.next = 0;
        if (iter > 0 && (bad || largest > dcut)) {
            const double fwt = bad ? 0.15 : 0.35;
            for (int64_t i = 0; i < size; i++)
                zeff[i] = fwt * state->fock[i] + (1.0 - fwt) * fprev[i];
            memcpy(fprev, zeff, (size_t)size * sizeof(double));
        } else {
            memcpy(fprev, state->fock, (size_t)size * sizeof(double));
        }
        if (iter == 0 || !bad)
            diis_push(&diis, fprev, error);
        const double *tgt = fprev;
        if (diis.cnt >= 2 && !bad && largest < dcut) {
            diis_xtrap(model->blas, &diis, zeff);
            tgt = zeff;
        }
        if (norb < 256 || nddo_sp2_dens(model, norb, tgt, state->dens, nth) != 0) {
            diag(model, norb, tgt, state->vecs, state->orb_e);
            orb_dens(model, state->vecs, state->dens);
        }
        prev = e;
        prev_err = largest;
    }
    state->energy = state->elec + cst;
    state->niter = iter < cfg->max_iter ? iter + 1 : iter;
    gdft_arena_free(mark);
}

static void state_copy(const model_t *model, const geom_t *geom, const state_t *src, state_t *tgt) {
    const int64_t norb = geom->orb_cnt;
    const size_t size = (size_t)(model->spins * norb * norb) * sizeof(double);
    tgt->energy = src->energy;
    tgt->elec = src->elec;
    tgt->conv = src->conv;
    tgt->niter = src->niter;
    memcpy(tgt->dens, src->dens, size);
    memcpy(tgt->vecs, src->vecs, size);
    memcpy(tgt->fock, src->fock, size);
    memcpy(tgt->orb_e, src->orb_e, (size_t)(model->spins * norb) * sizeof(double));
}

void scf_run(const model_t *model, const geom_t *geom, const double *dens, int64_t stab_tries,
    state_t *state) {
    converge(model, geom, dens, stab_tries > 0 ? 1 : 0, state);
    if (stab_tries == 0)
        return;
    const int64_t size = model->spins * geom->orb_cnt * geom->orb_cnt;
    const gdft_mark mark = gdft_arena_mark();
    double *rot = gdft_take((size_t)size * sizeof(double));
    double *start = gdft_take((size_t)size * sizeof(double));
    state_t cand;
    state_alloc(model, &cand);
    for (int64_t attempt = 0; attempt < stab_tries && state->conv; attempt++) {
        const double curv = low_rot(model, geom, state->vecs, state->orb_e,
            model->scf->ang, rot);
        if (curv >= -model->scf->stab_tol)
            break;
        orb_dens(model, rot, start);
        converge(model, geom, start, 1, &cand);
        if (!cand.conv || cand.energy >= state->energy)
            break;
        state_copy(model, geom, &cand, state);
    }
    gdft_arena_free(mark);
}

/* Stability of SCF solutions under real orbital rotations.
 *
 * E(k) - E(0) = sum_s [ sum_ai (e_a - e_i) k_ai^2 + k . Cv^T G[dP] Co ],  dP_s = Cv k_s Co^T + Co k_s^T Cv^T,
 *
 * so a converged state is a minimum when this form is positive. Its lowest eigenpair comes from dense
 * diagonalization for small spaces or preconditioned Davidson iterations, each product costing one Fock contraction.
 * Closed-shell states rotate both spins together. Orbitals are stored one per row. */

typedef struct {
    const model_t *model;
    const geom_t *geom;
    const double *vecs, *e;
    int64_t norb, dim;
} space_t;

static int64_t ch_size(const space_t *space, int64_t s) {
    return (space->norb - space->model->occ[s]) * space->model->occ[s];
}

/* products[k] = H trials[k] for `count` flattened rotations (per channel: virtual x occupied, row-major). */
static void hess_prods(const space_t *space, const double *trials, int64_t count, double *prods) {
    const model_t *model = space->model;
    const int64_t norb = space->norb, square = norb * norb, spins = model->spins, sets = spins * count;
    const gdft_mark mark = gdft_arena_mark();
    double *change = gdft_take_zeros((size_t)(sets * square) * sizeof(double));
    double *total = gdft_take((size_t)(sets * square) * sizeof(double));
    double *resp = gdft_take((size_t)(sets * square) * sizeof(double));
    double *half = gdft_take((size_t)square * sizeof(double));
    double *full = gdft_take((size_t)square * sizeof(double));
    for (int64_t k = 0; k < count; k++) {
        const double *trial = trials + k * space->dim;
        for (int64_t s = 0; s < spins; s++) {
            const int64_t nocc = model->occ[s], virts = norb - nocc;
            const double *orbs = space->vecs + s * square;
            double *out = change + (k * spins + s) * square;
            if (ch_size(space, s) > 0) {
                mul(model->blas, 1, 0, norb, nocc, virts, orbs + nocc * norb, trial, half);
                mul(model->blas, 0, 0, norb, norb, nocc, half, orbs, full);
                for (int64_t i = 0; i < norb; i++)
                    for (int64_t j = 0; j < norb; j++)
                        out[i * norb + j] = full[i * norb + j] + full[j * norb + i];
            }
            trial += ch_size(space, s);
        }
        const double *h0 = change + k * spins * square;
        for (int64_t s = 0; s < spins; s++)
            for (int64_t i = 0; i < square; i++)
                total[(k * spins + s) * square + i] = spins == 1 ? 2.0 * h0[i] : h0[i] + h0[square + i];
    }
    gdft_coul_ex(model->atoms, total, change, space->geom->rep, sets, space->geom->nthreads,
        resp);
    for (int64_t k = 0; k < count; k++) {
        const double *trial = trials + k * space->dim;
        double *prod = prods + k * space->dim;
        for (int64_t s = 0; s < spins; s++) {
            const int64_t nocc = model->occ[s], virts = norb - nocc;
            const double *orbs = space->vecs + s * square, *energies = space->e + s * norb;
            if (ch_size(space, s) > 0) {
                mul(model->blas, 0, 0, virts, norb, norb, orbs + nocc * norb,
                    resp + (k * spins + s) * square, half);
                mul(model->blas, 0, 1, virts, nocc, norb, half, orbs, prod);
                for (int64_t a = 0; a < virts; a++)
                    for (int64_t i = 0; i < nocc; i++)
                        prod[a * nocc + i] += (energies[nocc + a] - energies[i]) * trial[a * nocc + i];
            }
            trial += ch_size(space, s);
            prod += ch_size(space, s);
        }
    }
    gdft_arena_free(mark);
}

static double eig_lowest(const space_t *space, double *lowest) {
    const int64_t n = space->dim;
    const gdft_mark mark = gdft_arena_mark();
    double *identity = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *mat = gdft_take((size_t)(n * n) * sizeof(double));
    double *vals = gdft_take((size_t)n * sizeof(double));
    for (int64_t i = 0; i < n; i++)
        identity[i * n + i] = 1.0;
    hess_prods(space, identity, n, mat);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < i; j++)
            mat[i * n + j] = mat[j * n + i] = 0.5 * (mat[i * n + j] + mat[j * n + i]);
    gdft_eigh(space->model->blas, n, mat, vals);
    const double curv = vals[0];
    memcpy(lowest, mat, (size_t)n * sizeof(double));
    gdft_arena_free(mark);
    return curv;
}

static void normalize(double *vec, int64_t n) {
    const double inv = 1.0 / sqrt(dot_prod(vec, vec, n));
    for (int64_t i = 0; i < n; i++)
        vec[i] *= inv;
}

static double dav_lowest(const space_t *space, double *lowest) {
    const model_t *model = space->model;
    const scf_set_t *cfg = model->scf;
    const int64_t n = space->dim, norb = space->norb;
    GDFT_ASSUME(n > 0);
    const int64_t seeds = n < 4 ? n : 4;
    const int64_t cap = cfg->max_sub > seeds ? cfg->max_sub : seeds;
    const gdft_mark mark = gdft_arena_mark();
    double *diag = gdft_take((size_t)n * sizeof(double));
    int64_t off = 0;
    for (int64_t s = 0; s < model->spins; s++) {
        const int64_t nocc = model->occ[s];
        const double *energies = space->e + s * norb;
        for (int64_t a = 0; a < norb - nocc; a++)
            for (int64_t i = 0; i < nocc; i++)
                diag[off++] = energies[nocc + a] - energies[i];
    }
    double *basis = gdft_take_zeros((size_t)(cap * n) * sizeof(double));
    double *prods = gdft_take((size_t)(cap * n) * sizeof(double));
    double *proj = gdft_take((size_t)(cap * cap) * sizeof(double));
    double *square = gdft_take((size_t)(cap * cap) * sizeof(double));
    double *vals = gdft_take((size_t)cap * sizeof(double));
    double *res = gdft_take((size_t)n * sizeof(double));
    int64_t chosen[4];
    double curv = 0.0;
    for (int64_t seed = 0; seed < seeds; seed++) { /* unit vectors of the smallest orbital gaps */
        int64_t best = -1;
        for (int64_t i = 0; i < n; i++) {
            int used = 0;
            for (int64_t k = 0; k < seed; k++)
                used |= chosen[k] == i;
            if (!used && (best < 0 || diag[i] < diag[best]))
                best = i;
        }
        chosen[seed] = best;
        basis[seed * n + best] = 1.0;
    }
    int64_t count = seeds, known = seeds; /* `known` rows of `projected` still to fill start at count - known */
    hess_prods(space, basis, seeds, prods);
    curv = diag[chosen[0]];
    memcpy(lowest, basis, (size_t)n * sizeof(double));
    for (int64_t iter = 0; iter < cfg->dav_iter; iter++) {
        for (int64_t i = count - known; i < count; i++)
            for (int64_t j = 0; j <= i; j++)
                proj[i * cap + j] = proj[j * cap + i] = 0.5 * (dot_prod(basis + i * n, prods + j * n, n) + dot_prod(basis + j * n, prods + i * n, n));
        for (int64_t i = 0; i < count; i++)
            memcpy(square + i * count, proj + i * cap, (size_t)count * sizeof(double));
        gdft_eigh(model->blas, count, square, vals);
        curv = vals[0];
        mul(model->blas, 0, 0, 1, n, count, square, basis, lowest);
        mul(model->blas, 0, 0, 1, n, count, square, prods, res);
        for (int64_t i = 0; i < n; i++)
            res[i] -= curv * lowest[i];
        if (sqrt(dot_prod(res, res, n)) <= cfg->eval_tol)
            break;
        for (int64_t i = 0; i < n; i++) {
            const double sh = diag[i] - curv;
            const double denom = fabs(sh) > cfg->precond_flr ? sh : copysign(cfg->precond_flr, sh);
            res[i] = -res[i] / denom;
        }
        for (int64_t k = 0; k < count; k++) {
            const double overlap = dot_prod(basis + k * n, res, n);
            for (int64_t i = 0; i < n; i++)
                res[i] -= overlap * basis[k * n + i];
        }
        const double norm = sqrt(dot_prod(res, res, n));
        if (norm <= cfg->eval_tol)
            break;
        if (count >= cfg->max_sub) {
            memcpy(basis, lowest, (size_t)n * sizeof(double));
            normalize(basis, n);
            hess_prods(space, basis, 1, prods);
            count = known = 1;
            continue;
        }
        for (int64_t i = 0; i < n; i++)
            basis[count * n + i] = res[i] / norm;
        hess_prods(space, basis + count * n, 1, prods + count * n);
        count++;
        known = 1;
    }
    normalize(lowest, n);
    gdft_arena_free(mark);
    return curv;
}

/* exp(K) by scaling and squaring of the Taylor series. */
static void expn(const gdft_blas *blas, int64_t n, const double *gen, double *res) {
    double norm = 0.0;
    for (int64_t i = 0; i < n; i++) {
        double row = 0.0;
        for (int64_t j = 0; j < n; j++)
            row += fabs(gen[i * n + j]);
        if (row > norm)
            norm = row;
    }
    int squarings = 0;
    while (norm > 0.25)
        norm *= 0.5, squarings++;
    const double fac = ldexp(1.0, -squarings);
    const gdft_mark mark = gdft_arena_mark();
    double *scl = gdft_take((size_t)(n * n) * sizeof(double));
    double *term = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *next = gdft_take((size_t)(n * n) * sizeof(double));
    for (int64_t i = 0; i < n * n; i++)
        scl[i] = fac * gen[i];
    memset(res, 0, (size_t)(n * n) * sizeof(double));
    for (int64_t i = 0; i < n; i++)
        res[i * n + i] = term[i * n + i] = 1.0;
    for (int ord = 1; ord <= 14; ord++) {
        mul(blas, 0, 0, n, n, n, term, scl, next);
        for (int64_t i = 0; i < n * n; i++) {
            term[i] = next[i] / ord;
            res[i] += term[i];
        }
    }
    for (int k = 0; k < squarings; k++) {
        mul(blas, 0, 0, n, n, n, res, res, next);
        memcpy(res, next, (size_t)(n * n) * sizeof(double));
    }
    gdft_arena_free(mark);
}

double low_rot(const model_t *model, const geom_t *geom, const double *vecs,
    const double *mo_eps, double angle, double *rot_val) {
    space_t space = { model, geom, vecs, mo_eps, geom->orb_cnt, 0 };
    const int64_t norb = space.norb, square = norb * norb;
    for (int64_t s = 0; s < model->spins; s++)
        space.dim += ch_size(&space, s);
    memcpy(rot_val, vecs, (size_t)(model->spins * square) * sizeof(double));
    if (space.dim == 0)
        return 0.0;
    const gdft_mark mark = gdft_arena_mark();
    double *lowest = gdft_take((size_t)space.dim * sizeof(double));
    const double curv = space.dim <= model->scf->dense_dim ? eig_lowest(&space, lowest)
                                                          : dav_lowest(&space, lowest);
    double *gen = gdft_take((size_t)square * sizeof(double));
    double *rot = gdft_take((size_t)square * sizeof(double));
    const double *blk = lowest;
    for (int64_t s = 0; s < model->spins; s++) {
        const int64_t nocc = model->occ[s], virts = norb - nocc;
        memset(gen, 0, (size_t)square * sizeof(double));
        for (int64_t a = 0; a < virts; a++)
            for (int64_t i = 0; i < nocc; i++) {
                gen[(nocc + a) * norb + i] = angle * blk[a * nocc + i];
                gen[i * norb + nocc + a] = -angle * blk[a * nocc + i];
            }
        expn(model->blas, norb, gen, rot);
        /* columns rotate as C exp(K), so rows rotate as exp(K)^T V */
        mul(model->blas, 1, 0, norb, norb, norb, rot, vecs + s * square, rot_val + s * square);
        blk += virts * nocc;
    }
    gdft_arena_free(mark);
    return curv;
}
