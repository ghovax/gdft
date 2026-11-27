#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "gdft_linalg.h"
#include "gdft_arena.h"
#include "gdft_parallel.h"
#include "gdft_scratch.h"

/* Shared types of the PM7 NDDO kernels. Atomic units; conventions follow MOPAC (see the Python modules). */
#ifndef GDFT_NDDO_H
#define GDFT_NDDO_H

enum { WIDTH = 9, WIDTH2 = 81, GENERAL_ORDER = 12 };
/* Atom count below which the work of one molecule is smaller than the hand-off cost of a thread team. */
enum { PARALLEL_ATOMS = 48 };

/* Resolved thread count of a molecule: the caller passes what gdft.kernels.locate resolved and the kernel decides
 * whether the work justifies it, so no size heuristic lives in Python. */
static inline int nddo_thrs(int64_t atom_count, int nthreads) {
    return atom_count < PARALLEL_ATOMS ? 1 : nthreads;
}

static const int MOMENTA[9] __attribute__((unused)) = {0, 1, 1, 1, 2, 2, 2, 2, 2};
static const int PROJECTIONS[9] __attribute__((unused)) = {0, 1, -1, 0, 2, 1, 0, -1, -2};
static const int SHELL_STARTS[4] __attribute__((unused)) = {0, 1, 4, 9};

typedef struct {
    int64_t mpoles, slots;
    const float *wts, *pos, *rad, *coeffs;
} bas_t;

typedef struct {
    int64_t atom_cnt, wid;
    const int64_t *nums, *offs, *cnts, *prin_nums, *coul_bal, *light_ovlp,
        *full_core_attr, *pair_quadratic, *sat_bonds;
    const float *core_chgs, *slater_exps, *resonances, *core_rad, *one_center, *gto_amps,
        *gto_exps, *gto_ctrs, *pair_exps, *pair_scales, *corr_amps,
        *corr_exps, *gto_corr_amps, *gto_corr_exps,
        *gto_corr_ctrs, *disp_coeffs, *disp_rad, *disp_elec,
        *sat_coeffs, *covalent_rad, *bond_tol, *diff_forms;
    bas_t basis[3]; /* s-p repulsion, s-p attraction, spd */
} atoms_t;

typedef struct {
    float feather_cut, feather_steep, ovlp_cut;
} pair_set_t;

typedef struct {
    float sextic_coeff, gen_scl, gen_expo, gto_cut, contact_scl, contact_limit,
        contact_rat;
} core_const_t;

typedef struct {
    int64_t chgs, mpoles, padded;
    float *x, *y, *z, *w, *rho;
    int64_t *first; /* multipoles + 1 charge ranges */
    int64_t *start; /* WIDTH2 + 1 ranges into the sparse coefficient list of products (a, b) */
    int64_t *idx;
    float *val;
} chg_t;

typedef struct {
    chg_t *model[3];
} prep_t;

typedef struct {
    int ns, np, wid;
    float dist, monopole;
    float transform[WIDTH][WIDTH];
    float resonance[WIDTH2];            /* [ns][np] */
    float attr_src[WIDTH2];   /* [ns][ns] */
    float attr_prt[WIDTH2];   /* [np][np] */
    float tensor[WIDTH2 * WIDTH2];     /* [ns][ns][np][np] */
} pair_t;

static inline int64_t pair_idx(int64_t natom, int64_t src, int64_t prt) {
    return src * natom - src * (src + 1) / 2 + prt - src - 1;
}

void prepare(const atoms_t *atoms, prep_t *prepared, int slot);
void ctr_rep(const chg_t *source, const chg_t *partner, int ns, int np, int stride_ns,
                                 int stride_np, int skip_source, int skip_partner, float distance, float *tensor,
                                 float *slope);
void core_interaction(const chg_t *charges, float toward_core, float core_radius, float distance, float *out,
                      float *slope);
float expand_product(const chg_t *charges, int a, int b, const float *interaction);
void local_overlap(const int64_t *principal_source, const int64_t *principal_partner,
                          const float *exponents_source, const float *exps_prt, int ns, int np,
                          float distance, int highest, float *out, float *slope);
void local_frame(const float *displacement, float distance, int width, const float *forms,
                        float transform[WIDTH][WIDTH]);
void local_pair(const atoms_t *atoms, const prep_t *prepared, const pair_set_t *settings, int64_t source,
                       int64_t partner, const float *displacement, pair_t *pair, pair_t *slope);
void rotate_index(float *data, int outer, int n, int inner, const float transform[WIDTH][WIDTH],
                         int trans);
void pair_to_molecular(pair_t *pair);
void pair_offsets(const atoms_t *atoms, int64_t *offsets);
void nddo_gather(const float *matrix, int64_t norb, int64_t row, int64_t column, int rows, int columns,
                   float *out);
float pair_core_rep(const atoms_t *atoms, const core_const_t *constants, int64_t source, int64_t partner,
                                  float distance, float monopole, float monopole_slope, float *slope);

#endif

/* Constants and kernels of the pairwise terms added to the SCF energy: dispersion and hydrogen bonds. */
#ifndef GDFT_PM7_TERMS_H
#define GDFT_PM7_TERMS_H

typedef struct {
    float steep, rad_scl, e_scl, cut;
} disp_const_t;

typedef struct {
    float donor_dist, acc_cut, mid_dist, asym_tol, mid_steep,
        contact_dist, contact_steep, range_dist, range_steep, oxygen_pair_amp,
        oxygen_pair_expo, oxygen_pair_dist, tet_ang, tet_tor, trigonal_ang,
        pyr_tor_span, pyr_ang_span, deriv_step;
} bond_const_t;

typedef struct {
    int64_t atom_cnt;
    const float *scales;
    const int64_t *trigonal_nbrs, *terminal, *pyr, *paired, *donors;
    const float *rad;
} sites_t;

float gdft_disp(const atoms_t *atoms, const disp_const_t *constants, const float *coordinates,
                       float *gradient);
float gdft_hbonds(const sites_t *sites, const bond_const_t *constants, const float *coordinates,
                           float *gradient);
void gdft_pair_ints(const atoms_t *atoms, const pair_set_t *settings, const float *coordinates, int nthreads,
                         float *core_matrix, float *repulsion, float *monopoles);
void gdft_coul_ex(const atoms_t *atoms, const float *total, const float *spin, const float *repulsion,
                           int64_t sets, int nthreads, float *output);
float gdft_core_rep(const atoms_t *atoms, const core_const_t *constants, const float *coordinates,
                           const float *monopoles);
void gdft_pair_grad(const atoms_t *atoms, const pair_set_t *settings, const core_const_t *constants,
                        const float *coordinates, const float *total, const float *spin, int64_t spins,
                        float spin_weight, int nthreads, float *gradient);
#endif


/* One PM7 molecule as the driver sees it, and the self-consistent field entry points. */
#ifndef GDFT_PM7_MODEL_H
#define GDFT_PM7_MODEL_H

typedef struct {
    int64_t max_iter, diis_space, diis_start, stab_tries, dense_dim, max_sub,
        dav_iter;
    float e_tol, err_tol, damping, hess_step, asym, stab_tol,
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
    const float *e_1c; /* per orbital */
    const float *hybrid_dips;      /* [atom][width][width][3] */
    const float *masses;              /* per atom, for the dipole origin of ions */
    const int64_t *trans;         /* 1 for transition metals */
    int64_t chg, spins, occ[2];
} model_t;

/* Geometry-dependent quantities shared by every SCF at one geometry. */
typedef struct {
    int64_t atom_cnt, orb_cnt;
    int nthreads;
    const float *coords;
    float *mat, *rep, *monopoles;
    float core_rep, disp, hbonds;
} geom_t;

typedef struct {
    float energy, elec;
    int64_t conv, niter;
    float *dens, *vecs, *orb_e, *fock; /* spins blocks; vectors hold one orbital per row */
} state_t;

typedef struct {
    int64_t cap, size, cnt, next;
    float *vecs, *errors, *ovlp;
} diis_t;

/* The buffers of diis_allocate, geometry_build, and state_allocate live in the arena until the caller's mark. */
void diis_allocate(diis_t *diis, int64_t capacity, int64_t size);
void diis_push(diis_t *diis, const float *vector, const float *error);
void diis_extrapolate(const gdft_blas *blas, const diis_t *diis, float *output);

void geometry_build(const model_t *model, const float *coordinates, int nthreads, geom_t *geometry);
void state_allocate(const model_t *model, state_t *state);

/* Converge from `densities`, then follow negative orbital-rotation curvatures down to a minimum. */
void scf_run(const model_t *model, const geom_t *geometry, const float *densities, int64_t stab_tries,
             state_t *state);
void scf_init_dens(const model_t *model, float *densities);
void fock_matrices(const model_t *model, const geom_t *geometry, const float *densities, float *fock);
void orbital_densities(const model_t *model, const float *vectors, float *densities);
void total_gradient(const model_t *model, const float *coordinates, const float *densities, int nthreads,
                    float *gradient);

/* Lowest eigenpair of the orbital-rotation Hessian and the orbitals rotated by `angle` along it (rows). */
float lowest_rotation(const model_t *model, const geom_t *geometry, const float *vectors,
                       const float *orbital_energies, float angle, float *rotated);

static inline void mul(const gdft_blas *blas, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
                            const float *a, const float *b, float *c) {
    if (m == 0 || n == 0) return;
    if (k == 0) {
        memset(c, 0, (size_t)(m * n) * sizeof(float));
        return;
    }
    blas->sgemm(ROW_MAJOR, trans_a ? TRANS : NO_TRANS, trans_b ? TRANS : NO_TRANS, m, n, k, 1.0f, a,
                trans_a ? m : k, b, trans_b ? k : n, 0.0f, c, n);
}

static inline float dot_prod(const float *a, const float *b, int64_t n) {
    float total = 0.0f;
    _Pragma("omp simd reduction(+ : total)")
    for (int64_t i = 0; i < n; i++) total += a[i] * b[i];
    return total;
}
#endif

/* PM7 core-core repulsion (MOPAC ccrep). */

static float core_gto(const atoms_t *atoms, int64_t atom, float chg_prod, float distance, int extra_terms,
                            float cutoff, float *slp) {
    float total = 0.0f;
    for (int term = -1; term < extra_terms; term++) {
        const int64_t index = 4 * atom + (term > 0 ? term : 0);
        const float off = distance - atoms->gto_ctrs[index];
        const float argument = atoms->gto_exps[index] * off * off;
        if (argument <= cutoff) {
            const float value = chg_prod / distance * atoms->gto_amps[index] * expf(-argument);
            total += value;
            *slp -= value * (1.0f / distance + 2.0f * atoms->gto_exps[index] * off);
        }
    }
    return total;
}

/* Core-core repulsion of one pair; slope receives its derivative in the distance when given. */
float pair_core_rep(const atoms_t *atoms, const core_const_t *constants, int64_t src, int64_t prt,
                          float distance, float monopole, float monopole_slp, float *slp) {
    const float chg_prod = atoms->core_chgs[src] * atoms->core_chgs[prt];
    const float nuc = chg_prod * monopole, nuclear_slope = chg_prod * monopole_slp;
    const int64_t pair = src * atoms->atom_cnt + prt;
    const int gen = atoms->pair_scales[pair] == 0.0f;
    float e, derivative;
    if (gen) {
        const float screening = constants->gen_scl * expf(-constants->gen_expo * distance);
        const float scr = screening * nuc;
        e = fabsf(scr) + nuc;
        derivative = copysignf(1.0f, scr) * screening * (nuclear_slope - constants->gen_expo * nuc) +
                     nuclear_slope;
    } else {
        const float square = distance * distance;
        const int quadratic = atoms->pair_quadratic[pair] != 0;
        const float decay =
            quadratic ? square : distance + constants->sextic_coeff * square * square * square;
        const float decay_slp =
            quadratic ? 2.0f * distance : 1.0f + 6.0f * constants->sextic_coeff * square * square * distance;
        const float off = distance - atoms->gto_corr_ctrs[pair];
        const float screening = 2.0f * atoms->pair_scales[pair] * expf(-atoms->pair_exps[pair] * decay);
        const float corr =
            atoms->corr_amps[pair] * expf(-atoms->corr_exps[pair] * distance);
        const float gto = atoms->gto_corr_amps[pair] *
                               expf(-atoms->gto_corr_exps[pair] * off * off);
        const float fac = 1.0f + screening + corr + gto;
        const float fac_slp = -screening * atoms->pair_exps[pair] * decay_slp -
                                   corr * atoms->corr_exps[pair] -
                                   gto * 2.0f * atoms->gto_corr_exps[pair] * off;
        e = nuc * fac;
        derivative = nuclear_slope * fac + nuc * fac_slp;
    }
    const int extra_terms = gen ? 4 : 0;
    e += core_gto(atoms, src, chg_prod, distance, extra_terms, constants->gto_cut,
                             &derivative);
    e += core_gto(atoms, prt, chg_prod, distance, extra_terms, constants->gto_cut,
                             &derivative);
    const float rat =
        distance / (powf(atoms->nums[src], 0.3333f) + powf(atoms->nums[prt], 0.3333f));
    if (rat < constants->contact_rat) {
        const float square = rat * rat, fourth = square * square;
        const float contact = constants->contact_scl / (fourth * fourth * fourth);
        e += contact < constants->contact_limit ? contact : constants->contact_limit;
        if (contact < constants->contact_limit) derivative -= 12.0f * contact / distance;
    }
    if (slp) *slp = derivative;
    return e;
}

float gdft_core_rep(const atoms_t *atoms, const core_const_t *constants, const float *coordinates,
                           const float *monopoles) {
    float e = 0.0f;
    for (int64_t src = 0; src < atoms->atom_cnt; src++)
        for (int64_t prt = src + 1; prt < atoms->atom_cnt; prt++) {
            float square = 0.0f;
            for (int axis = 0; axis < 3; axis++) {
                const float d = coordinates[3 * prt + axis] - coordinates[3 * src + axis];
                square += d * d;
            }
            e += pair_core_rep(atoms, constants, src, prt, sqrtf(square),
                                          monopoles[src * atoms->atom_cnt + prt], 0.0f, NULL);
        }
    return e;
}

/* Pulay DIIS: extrapolate the stored vectors with the coefficients minimizing the error subject to unit sum. */

void diis_allocate(diis_t *diis, int64_t capacity, int64_t size) {
    diis->cap = capacity;
    diis->size = size;
    diis->cnt = diis->next = 0;
    diis->vecs = gdft_take((size_t)(capacity * size) * sizeof(float));
    diis->errors = gdft_take((size_t)(capacity * size) * sizeof(float));
    diis->ovlp = gdft_take_zeros((size_t)(capacity * capacity) * sizeof(float));
}

void diis_push(diis_t *diis, const float *vec, const float *error) {
    const int64_t slot = diis->next, size = diis->size;
    memcpy(diis->vecs + slot * size, vec, (size_t)size * sizeof(float));
    memcpy(diis->errors + slot * size, error, (size_t)size * sizeof(float));
    if (diis->cnt < diis->cap) diis->cnt++;
    diis->next = (slot + 1) % diis->cap;
    for (int64_t i = 0; i < diis->cnt; i++)
        diis->ovlp[slot * diis->cap + i] = diis->ovlp[i * diis->cap + slot] =
            dot_prod(diis->errors + i * size, error, size);
}

/* The bordered system is solved by its pseudo-inverse, dropping eigenvalues below 1e-6 of the largest: that is the
 * noise floor of the single-precision commutator overlaps, so a smaller cutoff would divide by rounding error. */
void diis_extrapolate(const gdft_blas *blas, const diis_t *diis, float *output) {
    const int64_t count = diis->cnt, n = count + 1, size = diis->size;
    const gdft_mark mark = gdft_arena_mark();
    float *system = gdft_take_zeros((size_t)(n * n) * sizeof(float));
    float *vals = gdft_take((size_t)n * sizeof(float));
    float *coefficients = gdft_take_zeros((size_t)count * sizeof(float));
    float scl = 0.0f;
    for (int64_t i = 0; i < count; i++)
        for (int64_t j = 0; j < count; j++) {
            const float value = fabsf(diis->ovlp[i * diis->cap + j]);
            if (value > scl) scl = value;
        }
    if (!(scl > 0.0f)) scl = 1.0f;
    for (int64_t i = 0; i < count; i++) {
        for (int64_t j = 0; j < count; j++) system[i * n + j] = diis->ovlp[i * diis->cap + j] / scl;
        system[i * n + count] = system[count * n + i] = -1.0f;
    }
    gdft_eigh_f32(blas, n, system, vals);
    float max = 0.0f;
    for (int64_t k = 0; k < n; k++)
        if (fabsf(vals[k]) > max) max = fabsf(vals[k]);
    for (int64_t k = 0; k < n; k++) {
        if (fabsf(vals[k]) <= 1.0e-6f * max) continue;
        const float proj = -system[k * n + count] / vals[k]; /* right-hand side (0, ..., -1) */
        for (int64_t i = 0; i < count; i++) coefficients[i] += proj * system[k * n + i];
    }
    memset(output, 0, (size_t)size * sizeof(float));
    for (int64_t i = 0; i < count; i++) {
        const float wt = coefficients[i], *restrict vec = diis->vecs + i * size;
        for (int64_t e = 0; e < size; e++) output[e] += wt * vec[e];
    }
    gdft_arena_free(mark);
}

/* PM7 pairwise dispersion and its gradient. */

float gdft_disp(const atoms_t *atoms, const disp_const_t *constants, const float *coordinates,
                       float *grad) {
    const int64_t natom = atoms->atom_cnt;
    const gdft_mark mark = gdft_arena_mark();
    int64_t *bonds = gdft_take_zeros((size_t)natom * sizeof(int64_t));
    float *zeff = gdft_take((size_t)natom * sizeof(float));
    for (int64_t src = 0; src < natom; src++)
        for (int64_t prt = 0; prt < src; prt++) {
            float square = 0.0f;
            for (int axis = 0; axis < 3; axis++) {
                const float d = coordinates[3 * src + axis] - coordinates[3 * prt + axis];
                square += d * d;
            }
            const float limit = atoms->bond_tol[src * natom + prt] *
                                 (atoms->covalent_rad[src] + atoms->covalent_rad[prt]);
            if (square < limit * limit && (bonds[src] > bonds[prt] ? bonds[src] : bonds[prt]) < 15) {
                bonds[src]++;
                bonds[prt]++;
            }
        }
    for (int64_t atom = 0; atom < natom; atom++)
        zeff[atom] = atoms->sat_bonds[atom] > 0 && bonds[atom] == atoms->sat_bonds[atom]
                              ? atoms->sat_coeffs[atom]
                              : atoms->disp_coeffs[atom];
    memset(grad, 0, (size_t)(3 * natom) * sizeof(float));
    float e = 0.0f;
    for (int64_t src = 0; src < natom; src++) {
        const float first = zeff[src];
        if (first == 0.0f) continue;
        for (int64_t prt = src + 1; prt < natom; prt++) {
            const float second = zeff[prt];
            float displacement[3], square = 0.0f;
            for (int axis = 0; axis < 3; axis++) {
                displacement[axis] = coordinates[3 * prt + axis] - coordinates[3 * src + axis];
                square += displacement[axis] * displacement[axis];
            }
            const float distance = sqrtf(square);
            if (second == 0.0f || distance >= constants->cut) continue;
            const float es = atoms->disp_elec[src], ep = atoms->disp_elec[prt];
            const float coeff = 2.0f * powf(first * first * (second * second) * es * ep, 1.0f / 3.0f) /
                                       (powf(first * (ep * ep), 1.0f / 3.0f) + powf(second * (es * es), 1.0f / 3.0f));
            const float rs = atoms->disp_rad[src], rp = atoms->disp_rad[prt];
            const float ref =
                constants->rad_scl * 2.0f * (rs * rs * rs + rp * rp * rp) / (rs * rs + rp * rp);
            const float damping = 1.0f / (1.0f + expf(-constants->steep * (distance / ref - 1.0f)));
            const float damping_slp = constants->steep / ref * damping * (1.0f - damping);
            const float sixth = square * square * square;
            e += -constants->e_scl * coeff * damping / sixth;
            const float slp = -constants->e_scl * coeff *
                                 (damping_slp / sixth - 6.0f * damping / (sixth * distance));
            for (int axis = 0; axis < 3; axis++) {
                const float frc = slp / distance * displacement[axis];
                grad[3 * prt + axis] += frc;
                grad[3 * src + axis] -= frc;
            }
        }
    }
    gdft_arena_free(mark);
    return e;
}

/* PM7 entry points: single points, gradients, dipoles, and the finite-difference Hessian. */

void total_gradient(const model_t *model, const float *coordinates, const float *densities, int nthreads,
                    float *grad) {
    const int64_t natom = model->atoms->atom_cnt, norb = model->atoms->offs[natom], square = norb * norb;
    nthreads = nddo_thrs(natom, nthreads);
    const gdft_mark mark = gdft_arena_mark();
    float *total = gdft_take((size_t)square * sizeof(float));
    float *spin = gdft_take((size_t)(model->spins * square) * sizeof(float));
    float *term = gdft_take((size_t)(3 * natom) * sizeof(float));
    for (int64_t i = 0; i < square; i++)
        total[i] = model->spins == 1 ? densities[i] : densities[i] + densities[square + i];
    for (int64_t i = 0; i < model->spins * square; i++) spin[i] = model->spins == 1 ? 0.5f * densities[i] : densities[i];
    gdft_pair_grad(model->atoms, model->pairs, model->core, coordinates, total, spin, model->spins,
                       model->spins == 1 ? 2.0f : 1.0f, nthreads, grad);
    gdft_disp(model->atoms, model->disp, coordinates, term);
    for (int64_t i = 0; i < 3 * natom; i++) grad[i] += term[i];
    gdft_hbonds(model->sites, model->bonds, coordinates, term);
    for (int64_t i = 0; i < 3 * natom; i++) grad[i] += term[i];
    gdft_arena_free(mark);
}

/* Net atomic charges plus every atom's hybridization dipole; ions are taken about their center of mass (MOPAC). */
static void dip_mom(const model_t *model, const float *coordinates, const float *densities, float *dip) {
    const atoms_t *atoms = model->atoms;
    const int64_t natom = atoms->atom_cnt, norb = atoms->offs[natom], width = atoms->wid;
    float ctr[3] = {0.0f, 0.0f, 0.0f}, mass = 0.0f;
    if (model->chg) {
        for (int64_t atom = 0; atom < natom; atom++) {
            mass += model->masses[atom];
            for (int axis = 0; axis < 3; axis++) ctr[axis] += model->masses[atom] * coordinates[3 * atom + axis];
        }
        for (int axis = 0; axis < 3; axis++) ctr[axis] /= mass;
    }
    memset(dip, 0, 3 * sizeof(float));
    for (int64_t atom = 0; atom < natom; atom++) {
        const int64_t start = atoms->offs[atom], count = atoms->cnts[atom];
        float charge = atoms->core_chgs[atom];
        for (int64_t a = 0; a < count; a++)
            for (int64_t b = 0; b < count; b++) {
                float dens = densities[(start + a) * norb + start + b];
                if (model->spins == 2) dens += densities[norb * norb + (start + a) * norb + start + b];
                if (a == b) charge -= dens;
                for (int axis = 0; axis < 3; axis++)
                    dip[axis] -= dens * model->hybrid_dips[((atom * width + a) * width + b) * 3 + axis];
            }
        for (int axis = 0; axis < 3; axis++) dip[axis] += charge * (coordinates[3 * atom + axis] - ctr[axis]);
    }
}

/* One single point. `restart` may be NULL (atomic-population guess); `gradient` may be NULL. Coefficients are returned
 * with orbitals as columns. summary = {energy, electronic, core repulsion, dispersion, hydrogen bonds}. */
void gdft_pm7_run(const model_t *model, const float *coordinates, const float *restart, int nthreads, float *summary,
                  float *densities, float *coefficients, float *orbital_energies, float *fock, float *dip,
                  float *grad, int64_t *converged, int64_t *iterations) {
    const int64_t natom = model->atoms->atom_cnt, norb = model->atoms->offs[natom], square = norb * norb;
    const size_t size = (size_t)(model->spins * square) * sizeof(float);
    nthreads = nddo_thrs(natom, nthreads);
    const gdft_mark mark = gdft_arena_mark();
    geom_t geometry;
    geometry_build(model, coordinates, nthreads, &geometry);
    state_t state;
    state_allocate(model, &state);
    float *init = gdft_take(size);
    if (restart)
        memcpy(init, restart, size);
    else
        scf_init_dens(model, init);
    scf_run(model, &geometry, init, model->scf->stab_tries, &state);
    summary[0] = state.energy;
    summary[1] = state.elec;
    summary[2] = geometry.core_rep;
    summary[3] = geometry.disp;
    summary[4] = geometry.hbonds;
    memcpy(densities, state.dens, size);
    memcpy(fock, state.fock, size);
    memcpy(orbital_energies, state.orb_e, (size_t)(model->spins * norb) * sizeof(float));
    for (int64_t s = 0; s < model->spins; s++)
        for (int64_t i = 0; i < norb; i++)
            for (int64_t k = 0; k < norb; k++)
                coefficients[s * square + i * norb + k] = state.vecs[s * square + k * norb + i];
    dip_mom(model, coordinates, state.dens, dip);
    if (grad) total_gradient(model, coordinates, state.dens, nthreads, grad);
    *converged = state.conv;
    *iterations = state.niter;
    gdft_arena_free(mark);
}

typedef struct {
    const model_t *model;
    const float *coords, *dens;
    float *hess;
    int64_t next;
} hess_task_t;

static void hess_worker(void *context, int thr) {
    (void)thr;
    hess_task_t *task = context;
    const model_t *model = task->model;
    const int64_t natom = model->atoms->atom_cnt, dimension = 3 * natom;
    const float step = model->scf->hess_step;
    const gdft_mark mark = gdft_arena_mark();
    float *shifted = gdft_take((size_t)dimension * sizeof(float));
    float *forward = gdft_take((size_t)dimension * sizeof(float));
    float *backward = gdft_take((size_t)dimension * sizeof(float));
    state_t state;
    state_allocate(model, &state);
    FOR_EACH(index, task->next, dimension) {
        for (int side = 0; side < 2; side++) {
            memcpy(shifted, task->coords, (size_t)dimension * sizeof(float));
            shifted[index] += side ? -step : step;
            const gdft_mark displaced = gdft_arena_mark();
            geom_t geometry;
            geometry_build(model, shifted, 1, &geometry);
            scf_run(model, &geometry, task->dens, 0, &state);
            total_gradient(model, shifted, state.dens, 1, side ? backward : forward);
            gdft_arena_free(displaced);
        }
        for (int64_t k = 0; k < dimension; k++)
            task->hess[index * dimension + k] = (forward[k] - backward[k]) / (2.0f * step);
    }
    gdft_arena_free(mark);
}

/* Symmetrized central differences of the gradient; each displacement restarts from the stable base densities, so it
 * needs no stability analysis. Displacements run in parallel, each single-threaded. */
void gdft_pm7_hess(const model_t *model, const float *coordinates, const float *densities, int nthreads,
                      float *hessian) {
    const int64_t dimension = 3 * model->atoms->atom_cnt;
    const int blas_thrs = model->blas->get_threads ? model->blas->get_threads() : 0;
    if (nthreads > 1 && model->blas->set_threads) model->blas->set_threads(1);
    hess_task_t task = {model, coordinates, densities, hessian, 0};
    parallel_run(nthreads, hess_worker, &task);
    if (nthreads > 1 && model->blas->set_threads) model->blas->set_threads(blas_thrs);
    for (int64_t i = 0; i < dimension; i++)
        for (int64_t j = 0; j < i; j++)
            hessian[i * dimension + j] = hessian[j * dimension + i] =
                0.5f * (hessian[i * dimension + j] + hessian[j * dimension + i]);
}

/* Lowest orbital-rotation curvature of a converged state (coefficients with orbitals as columns) and the
 * coefficients rotated by `angle` along its eigenvector. */
float gdft_pm7_lrot(const model_t *model, const float *coordinates, const float *coefficients,
                                const float *orbital_energies, float angle, int nthreads, float *rotated) {
    const int64_t natom = model->atoms->atom_cnt, norb = model->atoms->offs[natom], square = norb * norb;
    const size_t size = (size_t)(model->spins * square) * sizeof(float);
    nthreads = nddo_thrs(natom, nthreads);
    const gdft_mark mark = gdft_arena_mark();
    float *vectors = gdft_take(size), *turned = gdft_take(size);
    for (int64_t s = 0; s < model->spins; s++)
        for (int64_t i = 0; i < norb; i++)
            for (int64_t k = 0; k < norb; k++) vectors[s * square + k * norb + i] = coefficients[s * square + i * norb + k];
    geom_t geometry;
    geometry_build(model, coordinates, nthreads, &geometry);
    const float curv = lowest_rotation(model, &geometry, vectors, orbital_energies, angle, turned);
    for (int64_t s = 0; s < model->spins; s++)
        for (int64_t i = 0; i < norb; i++)
            for (int64_t k = 0; k < norb; k++) rotated[s * square + i * norb + k] = turned[s * square + k * norb + i];
    gdft_arena_free(mark);
    return curv;
}

/* G[total, spin] plus the core Hamiltonian for every spin density (closed shells store the total). */
void gdft_pm7_fock(const model_t *model, const float *matrix, const float *repulsion, const float *densities,
                   int nthreads, float *fock) {
    const int64_t natom = model->atoms->atom_cnt, norb = model->atoms->offs[natom];
    geom_t geometry = {natom, norb, nthreads, NULL, (float *)matrix, (float *)repulsion, NULL, 0.0f, 0.0f, 0.0f};
    fock_matrices(model, &geometry, densities, fock);
}

void gdft_pm7_grad(const model_t *model, const float *coordinates, const float *densities, int nthreads,
                       float *grad) {
    total_gradient(model, coordinates, densities, nthreads, grad);
}

void gdft_pm7_1c(const model_t *model, float *matrix) {
    const int64_t norb = model->atoms->offs[model->atoms->atom_cnt];
    for (int64_t i = 0; i < norb; i++) matrix[i * norb + i] += model->e_1c[i];
}

/* Coulomb and exchange contraction of the one- and two-center integrals. */

#define INLINE static inline __attribute__((always_inline))

/* One block (ab|cd): J_source += W P_cd, J_partner += W^T P_ab for the totals of every set, K_ac += W_abcd S_bd. */
INLINE void fock_block(const int ns, const int np, const float *restrict w, int64_t sets, const float *tot_src,
                       const float *tot_prt, const float *spin_cross, float *coul_src,
                       float *coul_prt, float *ex) {
    for (int64_t set = 0; set < sets; set++) {
        const float *restrict ps = tot_src + set * WIDTH2, *restrict pp = tot_prt + set * WIDTH2;
        const float *restrict cross = spin_cross + set * WIDTH2;
        float js[WIDTH2], jp[WIDTH2], k[WIDTH2];
        memset(jp, 0, (size_t)(np * np) * sizeof(float));
        memset(k, 0, (size_t)(ns * np) * sizeof(float));
        for (int a = 0; a < ns; a++)
            for (int b = 0; b < ns; b++) {
                const float *restrict blk = w + (size_t)(a * ns + b) * np * np;
                const float wt = ps[a * ns + b];
                float sum = 0.0f;
                _Pragma("omp simd reduction(+ : sum)")
                for (int cd = 0; cd < np * np; cd++) {
                    sum += blk[cd] * pp[cd];
                    jp[cd] += blk[cd] * wt;
                }
                js[a * ns + b] = sum;
                for (int c = 0; c < np; c++) {
                    float value = 0.0f;
                    _Pragma("omp simd reduction(+ : value)")
                    for (int d = 0; d < np; d++) value += blk[c * np + d] * cross[b * np + d];
                    k[a * np + c] += value;
                }
            }
        for (int i = 0; i < ns * ns; i++) coul_src[set * WIDTH2 + i] += js[i];
        for (int i = 0; i < np * np; i++) coul_prt[set * WIDTH2 + i] += jp[i];
        for (int i = 0; i < ns * np; i++) ex[set * WIDTH2 + i] = k[i];
    }
}

/* Four single-precision lanes: sixteen bytes, the width the s-p ket path assumes. */
typedef float f32x4_t __attribute__((vector_size(16)));
#ifdef __clang__
#define SHUFFLE(a, b, i, j, k, l) __builtin_shufflevector(a, b, i, j, k, l)
#else
/* GCC selects four lanes of a and b by one 4-int vector, so the mask is int and not long long. */
typedef int mask_t __attribute__((vector_size(16)));
#define SHUFFLE(a, b, i, j, k, l) __builtin_shuffle(a, b, (mask_t){i, j, k, l})
#endif

INLINE f32x4_t load(const float *src) {
    f32x4_t value;
    __builtin_memcpy(&value, src, sizeof value);
    return value;
}

/* The lane sums of four vectors, as one vector. */
INLINE f32x4_t lane_sums(f32x4_t a, f32x4_t b, f32x4_t c, f32x4_t d) {
    const f32x4_t first = SHUFFLE(a, b, 0, 4, 2, 6) + SHUFFLE(a, b, 1, 5, 3, 7);
    const f32x4_t second = SHUFFLE(c, d, 0, 4, 2, 6) + SHUFFLE(c, d, 1, 5, 3, 7);
    return SHUFFLE(first, second, 0, 1, 4, 5) + SHUFFLE(first, second, 2, 3, 6, 7);
}

/* fock_block for an s-p ket (np = 4): each row (ab|c.) is one vector, so J, J^T, and K are all vertical products. */
INLINE void fock_block_four(const int ns, const float *restrict w, int64_t sets, const float *tot_src,
                            const float *tot_prt, const float *spin_cross, float *coul_src,
                            float *coul_prt, float *ex) {
    for (int64_t set = 0; set < sets; set++) {
        const float *restrict ps = tot_src + set * WIDTH2, *restrict pp = tot_prt + set * WIDTH2;
        const float *restrict cross = spin_cross + set * WIDTH2;
        float *restrict js = coul_src + set * WIDTH2;
        const f32x4_t p0 = load(pp), p1 = load(pp + 4), p2 = load(pp + 8), p3 = load(pp + 12);
        f32x4_t j0 = {0}, j1 = {0}, j2 = {0}, j3 = {0};
        for (int a = 0; a < ns; a++) {
            f32x4_t k0 = {0}, k1 = {0}, k2 = {0}, k3 = {0};
            f32x4_t coul[WIDTH];
            for (int b = 0; b < ns; b++) {
                const float *restrict blk = w + (size_t)(a * ns + b) * 16;
                const f32x4_t r0 = load(blk), r1 = load(blk + 4), r2 = load(blk + 8), r3 = load(blk + 12);
                const f32x4_t spin = load(cross + 4 * b);
                const float wt = ps[a * ns + b];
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
        float *restrict jp = coul_prt + set * WIDTH2;
        const f32x4_t t0 = load(jp) + j0, t1 = load(jp + 4) + j1, t2 = load(jp + 8) + j2, t3 = load(jp + 12) + j3;
        __builtin_memcpy(jp, &t0, sizeof t0);
        __builtin_memcpy(jp + 4, &t1, sizeof t1);
        __builtin_memcpy(jp + 8, &t2, sizeof t2);
        __builtin_memcpy(jp + 12, &t3, sizeof t3);
    }
}

static void fock_dispatch(int ns, int np, const float *w, int64_t sets, const float *ts, const float *tp,
                          const float *cross, float *js, float *jp, float *k) {
#define CASE(S, P)                                                                                                     \
    case (S) * 16 + (P): fock_block(S, P, w, sets, ts, tp, cross, js, jp, k); break;
    switch (ns * 16 + np) {
        CASE(1, 1) CASE(4, 1) CASE(1, 9) CASE(9, 1) CASE(4, 9) CASE(9, 9)
        case 1 * 16 + 4: fock_block_four(1, w, sets, ts, tp, cross, js, jp, k); break;
        case 4 * 16 + 4: fock_block_four(4, w, sets, ts, tp, cross, js, jp, k); break;
        case 9 * 16 + 4: fock_block_four(9, w, sets, ts, tp, cross, js, jp, k); break;
        default: fock_block(ns, np, w, sets, ts, tp, cross, js, jp, k);
    }
#undef CASE
}

void nddo_gather(const float *matrix, int64_t norb, int64_t row, int64_t col, int rows, int cols,
                   float *out) {
    for (int a = 0; a < rows; a++)
        memcpy(out + a * cols, matrix + (row + a) * norb + col, (size_t)cols * sizeof(float));
}

typedef struct {
    const atoms_t *atoms;
    const float *spin, *rep, *pack;
    const int64_t *offs;
    int64_t sets;
    float *out, *accumulators, *buffers;
    int64_t next;
} fock_task_t;

static void fock_worker(void *context, int thr) {
    fock_task_t *task = context;
    const atoms_t *atoms = task->atoms;
    const int64_t natom = atoms->atom_cnt, norb = atoms->offs[natom], width = atoms->wid, sets = task->sets;
    const int64_t square = norb * norb, stride = natom * sets * WIDTH2;
    const float *packed = task->pack, *spin = task->spin;
    float *acc = task->accumulators + (size_t)thr * stride;
    float *cross = task->buffers + (size_t)thr * 2 * sets * WIDTH2, *ex = cross + sets * WIDTH2;
    FOR_EACH(source, task->next, natom) {
        const int ns = (int)atoms->cnts[source];
        const int64_t first = atoms->offs[source];
        const float *restrict one = atoms->one_center + (size_t)source * width * width * width * width;
        for (int64_t set = 0; set < sets; set++) {
            const float *restrict dens = packed + (source * sets + set) * WIDTH2;
            float *restrict out = acc + (source * sets + set) * WIDTH2;
            for (int a = 0; a < ns; a++)
                for (int b = 0; b < ns; b++) {
                    float coul = 0.0f, exchanged = 0.0f;
                    for (int c = 0; c < ns; c++)
                        for (int d = 0; d < ns; d++) {
                            coul += one[((a * width + b) * width + c) * width + d] * dens[c * ns + d];
                            exchanged += one[((a * width + c) * width + b) * width + d] *
                                         spin[set * square + (first + c) * norb + first + d];
                        }
                    out[a * ns + b] += coul - exchanged;
                }
        }
        for (int64_t prt = source + 1; prt < natom; prt++) {
            const int np = (int)atoms->cnts[prt];
            const int64_t second = atoms->offs[prt];
            for (int64_t set = 0; set < sets; set++)
                nddo_gather(spin + set * square, norb, first, second, ns, np, cross + set * WIDTH2);
            fock_dispatch(ns, np, task->rep + task->offs[pair_idx(natom, source, prt)], sets,
                          packed + source * sets * WIDTH2, packed + prt * sets * WIDTH2, cross,
                          acc + source * sets * WIDTH2, acc + prt * sets * WIDTH2, ex);
            for (int64_t set = 0; set < sets; set++) {
                float *out = task->out + set * square;
                for (int a = 0; a < ns; a++)
                    for (int c = 0; c < np; c++)
                        out[(first + a) * norb + second + c] = out[(second + c) * norb + first + a] =
                            -ex[set * WIDTH2 + a * np + c];
            }
        }
    }
}

/* output_s = G[total_s, spin_s] for `sets` symmetric density pairs at once. */
void gdft_coul_ex(const atoms_t *atoms, const float *total, const float *spin, const float *repulsion,
                           int64_t sets, int nthreads, float *output) {
    const int64_t natom = atoms->atom_cnt, norb = atoms->offs[natom], npair = natom * (natom - 1) / 2;
    const int64_t square = norb * norb, stride = natom * sets * WIDTH2;
    nthreads = nddo_thrs(natom, nthreads);
    /* one block: packed diagonal totals, per-thread accumulators and cross/exchange buffers; the pair offsets are
     * int64 indices, so they come from their own slot rather than from the float block. */
    const size_t len = (size_t)(stride + nthreads * (stride + 2 * sets * WIDTH2));
    float *memory = gdft_scr(0, len * sizeof(float));
    int64_t *offsets = gdft_scr(1, (size_t)(npair + 1) * sizeof(int64_t));
    pair_offsets(atoms, offsets);
    float *packed = memory, *acc = packed + stride, *buffers = acc + nthreads * stride;
    memset(output, 0, (size_t)(sets * square) * sizeof(float));
    memset(acc, 0, (size_t)(nthreads * stride) * sizeof(float));
    for (int64_t atom = 0; atom < natom; atom++)
        for (int64_t set = 0; set < sets; set++)
            nddo_gather(total + set * square, norb, atoms->offs[atom], atoms->offs[atom], (int)atoms->cnts[atom],
                   (int)atoms->cnts[atom], packed + (atom * sets + set) * WIDTH2);
    fock_task_t task = {atoms, spin, repulsion, packed, offsets, sets, output, acc, buffers, 0};
    parallel_run(nthreads, fock_worker, &task);
    for (int64_t atom = 0; atom < natom; atom++) {
        const int count = (int)atoms->cnts[atom];
        const int64_t first = atoms->offs[atom];
        for (int t = 0; t < nthreads; t++)
            for (int64_t set = 0; set < sets; set++) {
                const float *blk = acc + (size_t)t * stride + (atom * sets + set) * WIDTH2;
                for (int a = 0; a < count; a++)
                    for (int b = 0; b < count; b++)
                        output[set * square + (first + a) * norb + first + b] += blk[a * count + b];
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
    float total_source[WIDTH2], total_partner[WIDTH2], total_cross[WIDTH2], cross[2][WIDTH2];
} dens_set_t;

/* Orbital generators of the two rotations that tilt the local bond axis toward local x and toward local y. */
typedef struct {
    float turn[2][WIDTH][WIDTH];
} gen_t;

static void generators_build(const float *forms, gen_t *generators) {
    memset(generators, 0, sizeof *generators);
    for (int dir = 0; dir < 2; dir++) {
        float axes[3][3] = {{0.0f}};
        axes[dir][2] = 1.0f;
        axes[2][dir] = -1.0f;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) generators->turn[dir][1 + i][1 + j] = axes[i][j];
        for (int n = 0; n < 5; n++)
            for (int m = 0; m < 5; m++) {
                float total = 0.0f;
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++) {
                        float change = 0.0f;
                        for (int k = 0; k < 3; k++)
                            change += axes[i][k] * forms[9 * n + 3 * k + j] + forms[9 * n + 3 * i + k] * axes[j][k];
                        total += forms[9 * m + 3 * i + j] * change;
                    }
                generators->turn[dir][4 + m][4 + n] = total;
            }
    }
}

static void loc_dens(const pair_t *pair, int64_t spins, dens_set_t *loc) {
    if (pair->wid == 1) return;
    const int ns = pair->ns, np = pair->np;
    rotate_index(loc->total_source, 1, ns, ns, pair->transform, 1);
    rotate_index(loc->total_source, ns, ns, 1, pair->transform, 1);
    rotate_index(loc->total_partner, 1, np, np, pair->transform, 1);
    rotate_index(loc->total_partner, np, np, 1, pair->transform, 1);
    rotate_index(loc->total_cross, 1, ns, np, pair->transform, 1);
    rotate_index(loc->total_cross, ns, np, 1, pair->transform, 1);
    for (int64_t spin = 0; spin < spins; spin++) {
        rotate_index(loc->cross[spin], 1, ns, np, pair->transform, 1);
        rotate_index(loc->cross[spin], ns, np, 1, pair->transform, 1);
    }
}

/* Contract one set of pair integrals with the local densities. gradient, when given, receives the derivative of the
 * contraction with respect to every density block, which the perpendicular components need. */
static float contract_pair(const pair_t *pair, const dens_set_t *loc, int64_t spins, float spin_weight,
                           dens_set_t *grad) {
    const int ns = pair->ns, np = pair->np;
    float e = 0.0f;
    for (int i = 0; i < ns * np; i++) e += 2.0f * loc->total_cross[i] * pair->resonance[i];
    for (int i = 0; i < ns * ns; i++) e += loc->total_source[i] * pair->attr_src[i];
    for (int i = 0; i < np * np; i++) e += loc->total_partner[i] * pair->attr_prt[i];
    if (grad) {
        for (int i = 0; i < ns * np; i++) grad->total_cross[i] = 2.0f * pair->resonance[i];
        for (int i = 0; i < ns * ns; i++) grad->total_source[i] = pair->attr_src[i];
        for (int i = 0; i < np * np; i++) grad->total_partner[i] = pair->attr_prt[i];
        for (int64_t spin = 0; spin < spins; spin++) memset(grad->cross[spin], 0, sizeof grad->cross[spin]);
    }
    for (int a = 0; a < ns; a++)
        for (int b = 0; b < ns; b++) {
            const float *restrict blk = pair->tensor + (size_t)(a * ns + b) * np * np;
            float sum = 0.0f;
            _Pragma("omp simd reduction(+ : sum)")
            for (int cd = 0; cd < np * np; cd++) sum += blk[cd] * loc->total_partner[cd];
            e += loc->total_source[a * ns + b] * sum;
            if (grad) {
                grad->total_source[a * ns + b] += sum;
                const float dens = loc->total_source[a * ns + b];
                _Pragma("omp simd")
                for (int cd = 0; cd < np * np; cd++) grad->total_partner[cd] += blk[cd] * dens;
            }
            for (int64_t spin = 0; spin < spins; spin++) {
                float ex = 0.0f;
                for (int c = 0; c < np; c++) {
                    float value = 0.0f;
                    _Pragma("omp simd reduction(+ : value)")
                    for (int d = 0; d < np; d++) value += blk[c * np + d] * loc->cross[spin][b * np + d];
                    ex += loc->cross[spin][a * np + c] * value;
                    if (grad) grad->cross[spin][a * np + c] -= 2.0f * spin_weight * value;
                }
                e -= spin_weight * ex;
            }
        }
    return e;
}

/* sum gradient[a c] (K_row^T X + X K_column)[a c] */
static float turned_ctr(const float *grad, const float *matrix, int rows, int cols,
                                const float row_turn[WIDTH][WIDTH], const float col_turn[WIDTH][WIDTH]) {
    float total = 0.0f;
    for (int a = 0; a < rows; a++)
        for (int c = 0; c < cols; c++) {
            float change = 0.0f;
            for (int k = 0; k < rows; k++) change += row_turn[k][a] * matrix[k * cols + c];
            for (int k = 0; k < cols; k++) change += matrix[a * cols + k] * col_turn[k][c];
            total += grad[a * cols + c] * change;
        }
    return total;
}

typedef struct {
    const atoms_t *atoms;
    const prep_t *prepared;
    const pair_set_t *settings;
    const core_const_t *constants;
    const gen_t *generators;
    const float *coords, *tot, *spin;
    int64_t spins;
    float spin_wt, *partial;
    int64_t next;
} grad_task_t;

static void grad_worker(void *context, int thr) {
    grad_task_t *task = context;
    const atoms_t *atoms = task->atoms;
    const int64_t natom = atoms->atom_cnt, norb = atoms->offs[natom], spins = task->spins;
    float *own = task->partial + (size_t)thr * natom * 3;
    pair_t pair, slope;
    dens_set_t loc, derivative;
    FOR_EACH(source, task->next, natom) {
        const int ns = (int)atoms->cnts[source];
        const int64_t first = atoms->offs[source];
        for (int64_t prt = source + 1; prt < natom; prt++) {
            const int np = (int)atoms->cnts[prt];
            const int64_t second = atoms->offs[prt];
            float displacement[3];
            for (int axis = 0; axis < 3; axis++)
                displacement[axis] = task->coords[3 * prt + axis] - task->coords[3 * source + axis];
            local_pair(atoms, task->prepared, task->settings, source, prt, displacement, &pair, &slope);
            nddo_gather(task->tot, norb, first, first, ns, ns, loc.total_source);
            nddo_gather(task->tot, norb, second, second, np, np, loc.total_partner);
            nddo_gather(task->tot, norb, first, second, ns, np, loc.total_cross);
            for (int64_t s = 0; s < spins; s++)
                nddo_gather(task->spin + s * norb * norb, norb, first, second, ns, np, loc.cross[s]);
            loc_dens(&pair, spins, &loc);
            float core_slp;
            pair_core_rep(atoms, task->constants, source, prt, pair.dist, pair.monopole, slope.monopole,
                                &core_slp);
            const float radial = contract_pair(&slope, &loc, spins, task->spin_wt, NULL) + core_slp;
            float frc[3];
            for (int axis = 0; axis < 3; axis++) frc[axis] = radial * displacement[axis] / pair.dist;
            if (pair.wid > 1) {
                contract_pair(&pair, &loc, spins, task->spin_wt, &derivative);
                for (int dir = 0; dir < 2; dir++) {
                    const float(*turn)[WIDTH] = task->generators->turn[dir];
                    float change =
                        turned_ctr(derivative.total_source, loc.total_source, ns, ns, turn, turn) +
                        turned_ctr(derivative.total_partner, loc.total_partner, np, np, turn, turn) +
                        turned_ctr(derivative.total_cross, loc.total_cross, ns, np, turn, turn);
                    for (int64_t s = 0; s < spins; s++)
                        change += turned_ctr(derivative.cross[s], loc.cross[s], ns, np, turn, turn);
                    for (int axis = 0; axis < 3; axis++)
                        frc[axis] += change / pair.dist * pair.transform[1 + axis][1 + dir];
                }
            }
            for (int axis = 0; axis < 3; axis++) {
                own[3 * prt + axis] += frc[axis];
                own[3 * source + axis] -= frc[axis];
            }
        }
    }
}

void gdft_pair_grad(const atoms_t *atoms, const pair_set_t *settings, const core_const_t *constants,
                        const float *coordinates, const float *total, const float *spin, int64_t spins,
                        float spin_weight, int nthreads, float *grad) {
    const int64_t natom = atoms->atom_cnt;
    nthreads = nddo_thrs(natom, nthreads);
    prep_t prepared;
    prepare(atoms, &prepared, 1);
    gen_t generators;
    generators_build(atoms->diff_forms, &generators);
    const size_t bytes = (size_t)(nthreads * natom * 3) * sizeof(float);
    float *partial = gdft_scr(0, bytes);
    memset(partial, 0, bytes);
    grad_task_t task = {atoms, &prepared, settings, constants,   &generators, coordinates,
                         total, spin,      spins,    spin_weight, partial,     0};
    parallel_run(nthreads, grad_worker, &task);
    for (int64_t i = 0; i < 3 * natom; i++) {
        grad[i] = 0.0f;
        for (int t = 0; t < nthreads; t++) grad[i] += partial[(size_t)t * natom * 3 + i];
    }
}

/* PM7 hydrogen-bond correction (MOPAC EH_plus) and its gradient. */

typedef struct {
    int64_t donor, acc, hydrogen, att[2][3], cnts[2], excluded;
} bond_t;

static float dot3(const float *a, const float *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

static void diff(const float *x, int64_t first, int64_t second, float *out) {
    for (int axis = 0; axis < 3; axis++) out[axis] = x[3 * first + axis] - x[3 * second + axis];
}

static float atom_dist(const float *x, int64_t first, int64_t second) {
    float d[3];
    diff(x, first, second, d);
    return sqrtf(dot3(d, d));
}

static float clip_acos(float value) { return acosf(value < -1.0f ? -1.0f : (value > 1.0f ? 1.0f : value)); }

static float bond_ang(const float *x, int64_t first, int64_t ctr, int64_t last) {
    float left[3], right[3];
    diff(x, first, ctr, left);
    diff(x, last, ctr, right);
    const float prod = sqrtf(dot3(left, left) * dot3(right, right));
    if (prod == 0.0f) return 0.0f;
    return clip_acos(dot3(left, right) / prod);
}

static float tor(const float *x, int64_t first, int64_t second, int64_t third, int64_t fourth) {
    float axis[3], start[3], end[3];
    diff(x, second, third, axis);
    const float len = sqrtf(dot3(axis, axis));
    for (int i = 0; i < 3; i++) axis[i] /= len;
    diff(x, fourth, third, start);
    diff(x, first, third, end);
    const float along_start = dot3(start, axis), along_end = dot3(end, axis);
    for (int i = 0; i < 3; i++) start[i] -= along_start * axis[i], end[i] -= along_end * axis[i];
    const float start_len = sqrtf(dot3(start, start)), end_length = sqrtf(dot3(end, end));
    if (start_len < 1.0e-6f || end_length < 1.0e-6f) return 0.0f;
    const float turn = clip_acos(dot3(start, end) / (start_len * end_length));
    if (turn < 4.0e-4f) return 0.0f;
    float cross[3];
    for (int i = 0; i < 3; i++)
        cross[i] = start[(i + 1) % 3] * end[(i + 2) % 3] - start[(i + 2) % 3] * end[(i + 1) % 3];
    return dot3(axis, cross) > 0.0f ? turn : 2.0f * M_PI - turn;
}

static float wrapped(float angle) {
    if (angle <= -M_PI) return angle + 2.0f * M_PI;
    if (angle > M_PI) return angle - 2.0f * M_PI;
    return angle;
}

static float refl(float angle) { return angle < 0.0f ? -M_PI - angle : M_PI - angle; }

static int contains(const int64_t *vals, int64_t count, int64_t value) {
    for (int64_t i = 0; i < count; i++)
        if (vals[i] == value) return 1;
    return 0;
}

static int bonded(const float *x, const sites_t *sites, int64_t atom, int64_t ctr) {
    return atom != ctr && atom_dist(x, atom, ctr) < sites->rad[atom] + sites->rad[ctr];
}

/* Bonded atoms in atom order, keeping at most the four nearest. */
static int64_t nearest_nbrs(const float *x, const sites_t *sites, int64_t ctr, int64_t *found) {
    int64_t count = 0;
    for (int64_t atom = 0; atom < sites->atom_cnt; atom++) {
        if (!bonded(x, sites, atom, ctr)) continue;
        found[count++] = atom;
        if (count == 5) {
            int farthest = 0;
            float longest = 0.0f;
            for (int slot = 0; slot < count; slot++) {
                const float len = atom_dist(x, ctr, found[slot]);
                if (longest < len) farthest = slot, longest = len;
            }
            for (int slot = farthest; slot < 4; slot++) found[slot] = found[slot + 1];
            count = 4;
        }
    }
    return count;
}

static int64_t farthest_cand(const float *x, const int64_t *cands, int64_t count, int64_t hydrogen,
                                  const int64_t *taken, int64_t taken_cnt) {
    int64_t chosen = -1;
    float longest = -1.0f;
    for (int64_t slot = 0; slot < count; slot++) {
        const int64_t atom = cands[slot];
        if (contains(taken, taken_cnt, atom)) continue;
        const float len = atom_dist(x, atom, hydrogen);
        if (len > longest) chosen = atom, longest = len;
    }
    return chosen;
}

static void att_atoms(const float *x, const sites_t *sites, int64_t heavy, int64_t hydrogen,
                           const int64_t *nbrs, int64_t count, int64_t *scr, int64_t *chosen) {
    chosen[0] = chosen[1] = chosen[2] = -1;
    const int64_t own =
        atom_dist(x, heavy, hydrogen) < sites->rad[heavy] + sites->rad[hydrogen] ? hydrogen : heavy;
    if (count >= 3) {
        for (int slot = 0; slot < 3; slot++)
            chosen[slot] = farthest_cand(x, nbrs, count, hydrogen, chosen, slot);
    } else if (count == 2) {
        chosen[0] = farthest_cand(x, nbrs, count, hydrogen, chosen, 0);
        chosen[1] = nbrs[1] != chosen[0] ? nbrs[1] : nbrs[0];
        chosen[2] = own;
    } else if (count == 1) {
        chosen[0] = nbrs[0];
        int64_t second = 0;
        for (int64_t atom = 0; atom < sites->atom_cnt; atom++)
            if (bonded(x, sites, atom, nbrs[0])) scr[second++] = atom;
        chosen[1] = farthest_cand(x, scr, second, hydrogen, chosen, 0);
        chosen[2] = own;
    } else {
        chosen[0] = chosen[1] = chosen[2] = own;
    }
    for (int slot = 0; slot < 3; slot++)
        if (chosen[slot] < 0) chosen[slot] += sites->atom_cnt;
}

/* Whether `acceptor` accepts a bond from the donor `heavy` through `hydrogen`. */
static int accepts(const float *x, const sites_t *sites, const bond_const_t *constants, int64_t heavy, int64_t hydrogen,
                   int64_t acceptor) {
    return sites->scales[acceptor] != 0.0f && acceptor != heavy &&
           atom_dist(x, acceptor, heavy) < constants->acc_cut &&
           bond_ang(x, acceptor, hydrogen, heavy) > 0.5f * M_PI;
}

/* Every hydrogen bond of a geometry, in MOPAC's order, in the arena. */
static bond_t *find_bonds(const float *x, const sites_t *sites, const bond_const_t *constants, int64_t *bond_cnt) {
    const int64_t natom = sites->atom_cnt;
    int64_t *hydrogens = gdft_take((size_t)natom * sizeof(int64_t));
    int64_t *used = gdft_take_zeros((size_t)natom * sizeof(int64_t));
    int64_t *scr = gdft_take((size_t)natom * sizeof(int64_t));
    int64_t donors = 0;
    for (int64_t heavy = 0; heavy < natom; heavy++) {
        if (sites->scales[heavy] == 0.0f) continue;
        for (int64_t atom = 0; atom < natom; atom++)
            if (sites->donors[atom] && !used[atom] && atom_dist(x, heavy, atom) < constants->donor_dist) {
                hydrogens[donors++] = atom;
                used[atom] = 1;
            }
    }
    int64_t count = 0, capacity = 0; /* candidates including repeats bound the number of bonds */
    for (int64_t heavy = 0; heavy < natom; heavy++) {
        if (sites->scales[heavy] == 0.0f) continue;
        for (int64_t h = 0; h < donors; h++) {
            if (atom_dist(x, heavy, hydrogens[h]) >= constants->donor_dist) continue;
            for (int64_t acceptor = 0; acceptor < natom; acceptor++)
                capacity += accepts(x, sites, constants, heavy, hydrogens[h], acceptor);
        }
    }
    bond_t *bonds = gdft_take((size_t)capacity * sizeof(bond_t));
    for (int64_t heavy = 0; heavy < natom; heavy++) {
        if (sites->scales[heavy] == 0.0f) continue;
        for (int64_t h = 0; h < donors; h++) {
            const int64_t hydrogen = hydrogens[h];
            if (atom_dist(x, heavy, hydrogen) >= constants->donor_dist) continue;
            for (int64_t acceptor = 0; acceptor < natom; acceptor++) {
                if (!accepts(x, sites, constants, heavy, hydrogen, acceptor)) continue;
                int repeated = 0;
                for (int64_t i = 0; i < count && !repeated; i++)
                    repeated = bonds[i].hydrogen == hydrogen &&
                               ((bonds[i].donor == heavy && bonds[i].acc == acceptor) ||
                                (bonds[i].donor == acceptor && bonds[i].acc == heavy));
                if (repeated) continue;
                bonds[count].donor = heavy, bonds[count].hydrogen = hydrogen, bonds[count].acc = acceptor;
                count++;
            }
        }
    }
    for (int64_t b = 0; b < count; b++) {
        bond_t *bond = &bonds[b];
        const int64_t heavies[2] = {bond->donor, bond->acc};
        int64_t found[2][8], found_count[2];
        for (int side = 0; side < 2; side++) {
            found_count[side] = nearest_nbrs(x, sites, heavies[side], found[side]);
            bond->cnts[side] = found_count[side];
            att_atoms(x, sites, heavies[side], bond->hydrogen, found[side], found_count[side], scr,
                           bond->att[side]);
        }
        bond->excluded = 0;
        for (int64_t slot = 0; slot < found_count[0]; slot++) {
            const int64_t atom = found[0][slot];
            if (atom == bond->acc || (atom != bond->hydrogen && contains(found[1], found_count[1], atom)))
                bond->excluded = 1;
        }
    }
    *bond_cnt = count;
    return bonds;
}

static void env_fac(const float *x, const sites_t *sites, const bond_const_t *constants, int64_t heavy,
                               int64_t hydrogen, const int64_t *attached, int64_t count, float *angular,
                               float *tor_out) {
    const int64_t anchor = attached[0], partner = attached[1], outer = attached[2];
    float sh = constants->tet_ang, alternative = constants->tet_ang;
    float tor_sh = constants->tet_tor, pyramid = 0.0f;
    int terminal = 0;
    if (count == sites->trigonal_nbrs[heavy]) {
        tor_sh = 0.0f;
        if (sites->terminal[heavy]) {
            sh = M_PI, alternative = constants->trigonal_ang, terminal = 1;
        } else {
            sh = alternative = constants->trigonal_ang;
        }
    } else if (sites->pyr[heavy]) {
        pyramid = refl(wrapped(tor(x, partner, anchor, heavy, outer)));
        const float degrees = fabsf(pyramid) * 180.0f / M_PI;
        const float fraction = (constants->tet_tor * 180.0f / M_PI - degrees) /
                                (constants->tet_tor * 180.0f / M_PI);
        tor_sh += fraction * constants->pyr_tor_span;
        sh = alternative = sh - fraction * constants->pyr_ang_span;
    }
    const float bend = bond_ang(x, anchor, heavy, hydrogen);
    const float first = cosf(sh - bend), second = cosf(alternative - bend);
    *angular = first > second ? first : second;
    float corr = wrapped(tor(x, partner, anchor, heavy, hydrogen));
    if (!terminal || fabsf(corr) > 0.5f * M_PI) corr = refl(corr);
    float torsional;
    if (pyramid < 0.0f) {
        torsional = cosf(wrapped(tor_sh - corr));
    } else if (pyramid > 0.0f) {
        torsional = cosf(wrapped(-tor_sh - corr));
    } else {
        const float a = cosf(wrapped(tor_sh - corr)), b = cosf(wrapped(-tor_sh - corr));
        torsional = a > b ? a : b;
    }
    if (terminal && atom_dist(x, hydrogen, heavy) > atom_dist(x, hydrogen, anchor)) torsional = 0.0f;
    if (outer == partner || outer == hydrogen) torsional = 1.0f;
    *tor_out = torsional;
}

static float fermi_switch(float value, float steepness) { return 1.0f / (1.0f + expf(-steepness * (value - 1.0f))); }

static float bond_e(const float *x, const sites_t *sites, const bond_const_t *constants, const bond_t *bond) {
    if (bond->excluded) return 0.0f;
    const int64_t hydrogen = bond->hydrogen, donor = bond->donor, acceptor = bond->acc;
    const float lin = -cosf(bond_ang(x, donor, hydrogen, acceptor));
    if (lin <= 0.0f) return 0.0f;
    float fit = 1.0f;
    for (int side = 0; side < 2; side++) {
        float angular, torsional;
        env_fac(x, sites, constants, side ? acceptor : donor, hydrogen, bond->att[side],
                           bond->cnts[side], &angular, &torsional);
        if (angular <= 0.0f || (side == 0 && torsional < 0.0f)) return 0.0f;
        fit *= angular * fabsf(torsional);
    }
    const float scl = 0.5f * (sites->scales[donor] + sites->scales[acceptor]);
    const float donor_len = atom_dist(x, hydrogen, donor);
    const float acc_len = atom_dist(x, hydrogen, acceptor);
    const float nearest = donor_len < acc_len ? donor_len : acc_len;
    const float longest = donor_len < acc_len ? acc_len : donor_len;
    float damping = 1.0f;
    if (longest - nearest > constants->asym_tol)
        damping = 1.0f - fermi_switch(nearest / constants->mid_dist, constants->mid_steep);
    const float sep = atom_dist(x, donor, acceptor);
    damping *= fermi_switch(sep / constants->contact_dist, constants->contact_steep);
    damping *= 1.0f - fermi_switch(sep / constants->range_dist, constants->range_steep);
    const float square = lin * lin;
    float e = scl / (sep * sep) * square * (1.0f - (1.0f - fit) * (1.0f - fit)) * damping;
    if (sites->paired[donor] && sites->paired[acceptor]) {
        float excess = sep - constants->oxygen_pair_dist;
        if (excess < 0.0f) excess = 0.0f;
        e += constants->oxygen_pair_amp * expf(-constants->oxygen_pair_expo * excess * excess) * square *
                  square;
    }
    return e;
}

/* Energy and the gradient of every bond at fixed topology (central differences of the involved atoms). */
float gdft_hbonds(const sites_t *sites, const bond_const_t *constants, const float *coordinates,
                           float *grad) {
    const int64_t natom = sites->atom_cnt;
    int64_t count;
    const gdft_mark mark = gdft_arena_mark();
    bond_t *bonds = find_bonds(coordinates, sites, constants, &count);
    float *shifted = gdft_take((size_t)(3 * natom) * sizeof(float));
    memcpy(shifted, coordinates, (size_t)(3 * natom) * sizeof(float));
    memset(grad, 0, (size_t)(3 * natom) * sizeof(float));
    const float step = constants->deriv_step;
    float e = 0.0f;
    for (int64_t b = 0; b < count; b++) {
        const bond_t *bond = &bonds[b];
        e += bond_e(coordinates, sites, constants, bond);
        const int64_t inv[9] = {bond->donor,          bond->acc,       bond->hydrogen,
                                     bond->att[0][0], bond->att[0][1], bond->att[0][2],
                                     bond->att[1][0], bond->att[1][1], bond->att[1][2]};
        for (int index = 0; index < 9; index++) {
            const int64_t atom = inv[index];
            if (contains(inv, index, atom)) continue;
            for (int axis = 0; axis < 3; axis++) {
                const float origin = shifted[3 * atom + axis];
                shifted[3 * atom + axis] = origin + step;
                const float forward = bond_e(shifted, sites, constants, bond);
                shifted[3 * atom + axis] = origin + step - 2.0f * step;
                const float backward = bond_e(shifted, sites, constants, bond);
                shifted[3 * atom + axis] = origin;
                grad[3 * atom + axis] += (forward - backward) / (2.0f * step);
            }
        }
    }
    gdft_arena_free(mark);
    return e;
}

/* Core Hamiltonian and molecular-frame repulsion blocks of every atom pair. */

void pair_offsets(const atoms_t *atoms, int64_t *offsets) {
    int64_t total = 0, index = 0;
    for (int64_t src = 0; src < atoms->atom_cnt; src++)
        for (int64_t prt = src + 1; prt < atoms->atom_cnt; prt++) {
            offsets[index++] = total;
            total += atoms->cnts[src] * atoms->cnts[src] * atoms->cnts[prt] * atoms->cnts[prt];
        }
    offsets[index] = total;
}

typedef struct {
    const atoms_t *atoms;
    const prep_t *prepared;
    const pair_set_t *settings;
    const float *coords;
    float *core_mat, *rep, *monopoles, *diag;
    const int64_t *offs;
    int64_t next;
} int_task_t;

static void int_worker(void *context, int thr) {
    int_task_t *task = context;
    const atoms_t *atoms = task->atoms;
    const int64_t natom = atoms->atom_cnt, norb = atoms->offs[natom];
    float *diagonal = task->diag + (size_t)thr * natom * WIDTH2;
    pair_t pair;
    FOR_EACH(source, task->next, natom) {
        for (int64_t prt = source + 1; prt < natom; prt++) {
            float displacement[3];
            for (int axis = 0; axis < 3; axis++)
                displacement[axis] = task->coords[3 * prt + axis] - task->coords[3 * source + axis];
            local_pair(atoms, task->prepared, task->settings, source, prt, displacement, &pair, NULL);
            pair_to_molecular(&pair);
            const int ns = pair.ns, np = pair.np;
            const int64_t first = atoms->offs[source], second = atoms->offs[prt];
            memcpy(task->rep + task->offs[pair_idx(natom, source, prt)], pair.tensor,
                   (size_t)(ns * ns * np * np) * sizeof(float));
            task->monopoles[source * natom + prt] = task->monopoles[prt * natom + source] = pair.monopole;
            for (int a = 0; a < ns * ns; a++) diagonal[source * WIDTH2 + a] += pair.attr_src[a];
            for (int c = 0; c < np * np; c++) diagonal[prt * WIDTH2 + c] += pair.attr_prt[c];
            for (int a = 0; a < ns; a++)
                for (int c = 0; c < np; c++)
                    task->core_mat[(first + a) * norb + second + c] =
                        task->core_mat[(second + c) * norb + first + a] = pair.resonance[a * np + c];
        }
    }
}

/* core_matrix, packed repulsion ([ns][ns][np][np] per source < partner pair), and core monopoles. */
void gdft_pair_ints(const atoms_t *atoms, const pair_set_t *settings, const float *coordinates, int nthreads,
                         float *core_matrix, float *repulsion, float *monopoles) {
    const int64_t natom = atoms->atom_cnt, norb = atoms->offs[natom], npair = natom * (natom - 1) / 2;
    nthreads = nddo_thrs(natom, nthreads);
    int64_t *offsets = gdft_scr(0, (size_t)(npair + 1) * sizeof(int64_t));
    pair_offsets(atoms, offsets);
    prep_t prepared;
    prepare(atoms, &prepared, 2);
    memset(core_matrix, 0, (size_t)(norb * norb) * sizeof(float));
    memset(monopoles, 0, (size_t)(natom * natom) * sizeof(float));
    const size_t bytes = (size_t)(nthreads * natom * WIDTH2) * sizeof(float);
    float *diagonals = gdft_scr(1, bytes);
    memset(diagonals, 0, bytes);
    int_task_t task = {atoms,     &prepared, settings, coordinates, core_matrix, repulsion,
                         monopoles, diagonals, offsets,  0};
    parallel_run(nthreads, int_worker, &task);
    for (int64_t atom = 0; atom < natom; atom++) {
        const int64_t first = atoms->offs[atom];
        const int count = (int)atoms->cnts[atom];
        for (int t = 0; t < nthreads; t++) {
            const float *diagonal = diagonals + (size_t)t * natom * WIDTH2 + atom * WIDTH2;
            for (int a = 0; a < count; a++)
                for (int b = 0; b < count; b++)
                    core_matrix[(first + a) * norb + first + b] += diagonal[a * count + b];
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
        bytes += (size_t)natom * (sizeof(chg_t) + (size_t)(5 * total) * sizeof(float) +
                                  (size_t)(nm + 1 + WIDTH2 + 1 + width * width * nm) * sizeof(int64_t) +
                                  (size_t)(width * width * nm) * sizeof(float));
    }
    char *memory = gdft_scr(slot, bytes + 64);
#define CARVE(type, count) (type *)(memory += (size_t)(count) * sizeof(type), memory - (size_t)(count) * sizeof(type))
    for (int m = 0; m < 3; m++) {
        const bas_t *basis = &atoms->basis[m];
        const int64_t nm = basis->mpoles, slots = basis->slots, total = (nm * slots + 3) & ~(int64_t)3;
        chg_t *list = CARVE(chg_t, natom);
        prepared->model[m] = list;
        for (int64_t atom = 0; atom < natom; atom++) {
            chg_t *c = &list[atom];
            c->x = CARVE(float, total), c->y = CARVE(float, total), c->z = CARVE(float, total);
            c->w = CARVE(float, total), c->rho = CARVE(float, total);
            c->first = CARVE(int64_t, nm + 1);
            c->mpoles = nm;
            int64_t n = 0;
            for (int64_t k = 0; k < nm; k++) {
                c->first[k] = n;
                for (int64_t s = 0; s < slots; s++) {
                    const int64_t src = (atom * nm + k) * slots + s;
                    if (basis->wts[src] == 0.0f) continue;
                    c->w[n] = basis->wts[src];
                    c->x[n] = basis->pos[3 * src];
                    c->y[n] = basis->pos[3 * src + 1];
                    c->z[n] = basis->pos[3 * src + 2];
                    c->rho[n] = basis->rad[src];
                    n++;
                }
            }
            c->first[nm] = n;
            c->chgs = n;
            for (c->padded = n; c->padded % 4; c->padded++) {
                c->w[c->padded] = c->x[c->padded] = c->y[c->padded] = c->z[c->padded] = 0.0f;
                c->rho[c->padded] = 1.0f;
            }
            c->start = CARVE(int64_t, WIDTH2 + 1);
            c->idx = CARVE(int64_t, width * width * nm);
            c->val = CARVE(float, width * width * nm);
            int64_t ents = 0;
            for (int a = 0; a < WIDTH; a++)
                for (int b = 0; b < WIDTH; b++) {
                    c->start[a * WIDTH + b] = ents;
                    if (a >= width || b >= width) continue;
                    for (int64_t k = 0; k < nm; k++) {
                        const float value = basis->coeffs[((atom * width + a) * width + b) * nm + k];
                        if (value == 0.0f) continue;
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
static inline __attribute__((always_inline)) void multipole_rows(const chg_t *src, const chg_t *prt,
                                                                float distance, float *restrict out,
                                                                float *restrict slp, const int derive) {
    const int64_t nk = src->mpoles, nl = prt->mpoles, nj = prt->padded;
    _Alignas(64) float buf[512], steep[512];
    for (int64_t k = 0; k < nk; k++) {
        _Pragma("omp simd")
        for (int64_t j = 0; j < nj; j++) buf[j] = steep[j] = 0.0f;
        for (int64_t i = src->first[k]; i < src->first[k + 1]; i++) {
            const float x = src->x[i], y = src->y[i], z = src->z[i] - distance, w = src->w[i],
                         rho = src->rho[i];
            _Pragma("omp simd")
            for (int64_t j = 0; j < nj; j++) {
                const float dx = prt->x[j] - x, dy = prt->y[j] - y, dz = prt->z[j] - z;
                const float rad = rho + prt->rho[j];
                const float square = dx * dx + dy * dy + dz * dz + rad * rad;
                const float term = w * prt->w[j] / sqrtf(square);
                buf[j] += term;
                if (derive) steep[j] -= term * dz / square;
            }
        }
        for (int64_t l = 0; l < nl; l++) {
            float total = 0.0f, change = 0.0f;
            for (int64_t j = prt->first[l]; j < prt->first[l + 1]; j++) total += buf[j], change += steep[j];
            out[k * nl + l] = total;
            if (derive) slp[k * nl + l] = change;
        }
    }
}

/* tensor[a b c d] = C_source M C_partner^T over the first counts of both atoms; products with a, b < skip_source and
 * c, d < skip_partner are left to the s-p model. */
static void contract_prods(const chg_t *src, const chg_t *prt, int ns, int np, int stride_ns,
                              int stride_np, int skip_src, int skip_prt, const float *inter,
                              float *tensor) {
    const int64_t nk = src->mpoles, nl = prt->mpoles;
    float half[64 * 45]; /* [multipole][ket pair] */
    int pairs = 0, bra_c[45], ket_d[45];
    for (int c = 0; c < np; c++)
        for (int d = c; d < np; d++) bra_c[pairs] = c, ket_d[pairs] = d, pairs++;
    for (int p = 0; p < pairs; p++) {
        const int key = bra_c[p] * WIDTH + ket_d[p];
        float col[64];
        memset(col, 0, (size_t)nk * sizeof(float));
        for (int64_t e = prt->start[key]; e < prt->start[key + 1]; e++) {
            const int64_t l = prt->idx[e];
            const float value = prt->val[e];
            for (int64_t k = 0; k < nk; k++) col[k] += inter[k * nl + l] * value;
        }
        for (int64_t k = 0; k < nk; k++) half[k * 45 + p] = col[k];
    }
    for (int a = 0; a < ns; a++)
        for (int b = a; b < ns; b++) {
            const int key = a * WIDTH + b;
            float row[45] = {0.0f};
            for (int64_t e = src->start[key]; e < src->start[key + 1]; e++) {
                const float value = src->val[e];
                const float *restrict line = half + src->idx[e] * 45;
                for (int p = 0; p < pairs; p++) row[p] += value * line[p];
            }
            for (int p = 0; p < pairs; p++) {
                const int c = bra_c[p], d = ket_d[p];
                if (b < skip_src && d < skip_prt) continue;
                const float value = row[p];
                tensor[((a * stride_ns + b) * stride_np + c) * stride_np + d] = value;
                tensor[((b * stride_ns + a) * stride_np + c) * stride_np + d] = value;
                tensor[((a * stride_ns + b) * stride_np + d) * stride_np + c] = value;
                tensor[((b * stride_ns + a) * stride_np + d) * stride_np + c] = value;
            }
        }
}

void ctr_rep(const chg_t *src, const chg_t *prt, int ns, int np, int stride_ns,
                          int stride_np, int skip_src, int skip_prt, float distance, float *tensor,
                          float *slp) {
    float inter[64 * 64], change[64 * 64];
    if (slp) {
        multipole_rows(src, prt, distance, inter, change, 1);
        contract_prods(src, prt, ns, np, stride_ns, stride_np, skip_src, skip_prt, change, slp);
    } else {
        multipole_rows(src, prt, distance, inter, NULL, 0);
    }
    contract_prods(src, prt, ns, np, stride_ns, stride_np, skip_src, skip_prt, inter, tensor);
}

void core_interaction(const chg_t *charges, float toward_core, float core_rad, float distance, float *out,
                      float *slp) {
    for (int64_t k = 0; k < charges->mpoles; k++) {
        float total = 0.0f, change = 0.0f;
        for (int64_t i = charges->first[k]; i < charges->first[k + 1]; i++) {
            const float z = toward_core * charges->z[i] - distance, rad = charges->rho[i] + core_rad;
            const float square =
                charges->x[i] * charges->x[i] + charges->y[i] * charges->y[i] + z * z + rad * rad;
            const float term = charges->w[i] / sqrtf(square);
            total += term;
            change += term * z / square;
        }
        out[k] = total;
        if (slp) slp[k] = change;
    }
}

float expand_product(const chg_t *charges, int a, int b, const float *inter) {
    const int key = a * WIDTH + b;
    float total = 0.0f;
    for (int64_t e = charges->start[key]; e < charges->start[key + 1]; e++)
        total += charges->val[e] * inter[charges->idx[e]];
    return total;
}

/* Slater overlaps of the valence orbitals in the diatomic frame, and the local frame itself. */

enum { RADIAL = 20 };
#define INLINE static inline __attribute__((always_inline))

static float FACTORIAL[24];
__attribute__((constructor)) static void fill_factorials(void) {
    FACTORIAL[0] = 1.0f;
    for (int i = 1; i < 24; i++) FACTORIAL[i] = FACTORIAL[i - 1] * i;
}

INLINE float binomial(int total, int chosen) { return FACTORIAL[total] / (FACTORIAL[chosen] * FACTORIAL[total - chosen]); }

static float integer_power(float base, int expo) {
    float res = 1.0f;
    for (int i = 0; i < expo; i++) res *= base;
    return res;
}

static int series_terms(float magnitude, int highest) {
    if (magnitude > 3.0f) return 0;
    if (magnitude > 2.0f) return highest <= 10 ? 0 : 15;
    if (magnitude > 1.0f) return highest <= 7 ? 0 : 12;
    if (magnitude > 0.5f) return highest <= 5 ? 0 : 7;
    return 6;
}

static void angular_ints(float argument, int highest, float *out) {
    const float magnitude = fabsf(argument);
    const int terms = series_terms(magnitude, highest);
    if (terms == 0) {
        const float growing = expf(argument);
        out[0] = (growing - 1.0f / growing) / argument;
        for (int ord = 1; ord <= GENERAL_ORDER + 1; ord++)
            out[ord] = (ord * out[ord - 1] + (ord % 2 ? -1.0f : 1.0f) * growing - 1.0f / growing) / argument;
        return;
    }
    for (int ord = 0; ord <= GENERAL_ORDER + 1; ord++) {
        if (magnitude <= 1.0e-6f) {
            out[ord] = 2.0f * ((ord + 1) % 2) / (ord + 1.0f);
            continue;
        }
        float total = 0.0f, power = 1.0f;
        for (int term = 0; term <= terms; term++) {
            total += power * (2.0f * ((term + ord + 1) % 2)) / (FACTORIAL[term] * (term + ord + 1));
            power *= -argument;
        }
        out[ord] = total;
    }
}

static float legendre_coeff(int momentum, int proj, int ord) {
    return sqrtf(FACTORIAL[momentum - proj] / FACTORIAL[momentum + proj]) * (1.0f - 2.0f * (ord % 2)) *
           FACTORIAL[2 * momentum - 2 * ord] /
           (integer_power(2.0f, momentum) * FACTORIAL[ord] * FACTORIAL[momentum - ord] *
            FACTORIAL[momentum - 2 * ord - proj]);
}

static float rad_ang_sum(int radial_src, int radial_prt, int polar_src, int polar_prt,
                                 int proj, const float *radial, const float *angular) {
    float total = 0.0f;
    for (int first = 0; first <= radial_src; first++)
        for (int second = 0; second <= radial_prt; second++) {
            const float outer = binomial(radial_src, first) * binomial(radial_prt, second);
            for (int third = 0; third <= polar_src; third++)
                for (int fourth = 0; fourth <= polar_prt; fourth++) {
                    const float middle = outer * binomial(polar_src, third) * binomial(polar_prt, fourth);
                    for (int fifth = 0; fifth <= proj; fifth++)
                        for (int sixth = 0; sixth <= proj; sixth++) {
                            const float wt = middle * binomial(proj, fifth) * binomial(proj, sixth) *
                                                  (1.0f - 2.0f * ((proj + second + fourth + fifth + sixth) % 2));
                            const int radial_ord =
                                radial_src + radial_prt - first - second + third + fourth + 2 * fifth;
                            total += wt * radial[radial_ord] *
                                     angular[first + second + third + fourth + 2 * sixth];
                        }
                }
        }
    return total;
}

/* Local-frame overlap matrix of two atoms and, when slope is given, its derivative in the distance. The auxiliary
 * integrals obey dA_n/dp = -A_{n+1} and dB_n/dq = -B_{n+1}, so the derivative is the same sum one order higher. */
void local_overlap(const int64_t *prin_src, const int64_t *prin_prt,
                          const float *exps_src, const float *exps_prt, int ns, int np,
                          float distance, int highest, float *out, float *slp) {
    memset(out, 0, (size_t)(ns * np) * sizeof(float));
    if (slp) memset(slp, 0, (size_t)(ns * np) * sizeof(float));
    const int shells_src = ns == 1 ? 1 : (ns == 4 ? 2 : 3), shells_partner = np == 1 ? 1 : (np == 4 ? 2 : 3);
    for (int ls = 0; ls < shells_src; ls++)
        for (int lp = 0; lp < shells_partner; lp++) {
            const int n_src = prin_src[ls] > ls + 1 ? (int)prin_src[ls] : ls + 1;
            const int n_prt = prin_prt[lp] > lp + 1 ? (int)prin_prt[lp] : lp + 1;
            const float zs = exps_src[ls], zp = exps_prt[lp];
            const float mean = (zs + zp) * distance * 0.5f;
            float radial[RADIAL], angular[GENERAL_ORDER + 2];
            radial[0] = expf(-mean) / mean;
            for (int ord = 1; ord < RADIAL; ord++) radial[ord] = ord / mean * radial[ord - 1] + radial[0];
            angular_ints((zs - zp) * distance * 0.5f, highest, angular);
            const float norm = sqrtf(zs * zp / (FACTORIAL[2 * n_src] * FACTORIAL[2 * n_prt]) *
                                              ((2 * ls + 1) * (2 * lp + 1)));
            const float scl = norm * integer_power(distance, n_src + n_prt + 1) *
                                 integer_power(zs, n_src) * integer_power(zp, n_prt);
            const int lowest = ls < lp ? ls : lp;
            float value[3], derivative[3];
            for (int m = 0; m <= lowest; m++) {
                float total = 0.0f, higher = 0.0f;
                for (int s = 0; s <= ls - m; s += 2)
                    for (int p = 0; p <= lp - m; p += 2) {
                        const float wt = legendre_coeff(ls, m, s / 2) * legendre_coeff(lp, m, p / 2);
                        const int first = n_src - ls + s, second = n_prt - lp + p;
                        const int third = ls - m - s, fourth = lp - m - p;
                        total += wt * rad_ang_sum(first, second, third, fourth, m, radial, angular);
                        if (slp)
                            higher -= wt * 0.5f *
                                      ((zs + zp) * rad_ang_sum(first, second, third, fourth, m, radial + 1,
                                                                      angular) +
                                       (zs - zp) * rad_ang_sum(first, second, third, fourth, m, radial,
                                                                      angular + 1));
                    }
                const float fac = 0.5f * scl * (1.0f - 2.0f * ((lp - m) % 2));
                value[m] = fac * total;
                derivative[m] = fac * (higher + total * (n_src + n_prt + 1) / distance);
            }
            for (int row = SHELL_STARTS[ls]; row < SHELL_STARTS[ls + 1]; row++)
                for (int col = SHELL_STARTS[lp]; col < SHELL_STARTS[lp + 1]; col++)
                    if (PROJECTIONS[row] == PROJECTIONS[col]) {
                        out[row * np + col] = value[abs(PROJECTIONS[row])];
                        if (slp) slp[row * np + col] = derivative[abs(PROJECTIONS[row])];
                    }
        }
}

/* transform[width][width] with molecular orbital a = sum_k T_ak local orbital k. */
void local_frame(const float *displacement, float distance, int width, const float *forms,
                        float transform[WIDTH][WIDTH]) {
    memset(transform, 0, sizeof(float) * WIDTH * WIDTH);
    transform[0][0] = 1.0f;
    if (width == 1) return;
    float bond[3], first[3], axes[3][3];
    for (int axis = 0; axis < 3; axis++) bond[axis] = displacement[axis] / distance;
    int min_val = 0;
    for (int axis = 1; axis < 3; axis++)
        if (fabsf(bond[axis]) < fabsf(bond[min_val])) min_val = axis;
    for (int axis = 0; axis < 3; axis++) first[axis] = -bond[min_val] * bond[axis];
    first[min_val] += 1.0f;
    const float len = sqrtf(first[0] * first[0] + first[1] * first[1] + first[2] * first[2]);
    for (int axis = 0; axis < 3; axis++) first[axis] /= len;
    for (int axis = 0; axis < 3; axis++) {
        const int next = (axis + 1) % 3, last = (axis + 2) % 3;
        axes[axis][0] = first[axis];
        axes[axis][1] = bond[next] * first[last] - bond[last] * first[next];
        axes[axis][2] = bond[axis];
    }
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) transform[1 + i][1 + j] = axes[i][j];
    if (width <= 4) return;
    for (int n = 0; n < 5; n++) {
        const float *form = forms + 9 * n;
        float prod[3][3], rotated[3][3];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                prod[i][j] = axes[i][0] * form[j] + axes[i][1] * form[3 + j] + axes[i][2] * form[6 + j];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                rotated[i][j] =
                    prod[i][0] * axes[j][0] + prod[i][1] * axes[j][1] + prod[i][2] * axes[j][2];
        for (int m = 0; m < 5; m++) {
            float total = 0.0f;
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) total += forms[9 * m + 3 * i + j] * rotated[i][j];
            transform[4 + m][4 + n] = total;
        }
    }
}

/* Resonance, core attraction, repulsion, and core monopole of one atom pair in its local frame. */

/* Core attraction of one atom's orbital products and, when slope is given, its derivative in the distance. */
static void loc_attr(const atoms_t *atoms, const prep_t *prepared, int64_t atom, int64_t core, float distance,
                             float toward_core, float wt, float wt_slp, float *attr, float *slp) {
    const int count = (int)atoms->cnts[atom];
    const int act = atoms->full_core_attr[atom] ? count : 1;
    const float core_rad = atoms->core_rad[core], charge = -atoms->core_chgs[core];
    float inter[64], change[64];
    float *const steep = slp ? change : NULL;
    memset(attr, 0, (size_t)(count * count) * sizeof(float));
    if (slp) memset(slp, 0, (size_t)(count * count) * sizeof(float));
    if (count > 4) {
        const chg_t *c = &prepared->model[2][atom];
        core_interaction(c, toward_core, core_rad, distance, inter, steep);
        for (int a = 0; a < count; a++)
            for (int b = 0; b < count; b++) {
                attr[a * count + b] = expand_product(c, a, b, inter);
                if (slp) slp[a * count + b] = expand_product(c, a, b, change);
            }
    }
    const int sharp = act < 4 ? act : 4;
    const chg_t *c = &prepared->model[1][atom];
    core_interaction(c, toward_core, core_rad, distance, inter, steep);
    for (int a = 0; a < sharp; a++)
        for (int b = 0; b < sharp; b++) {
            attr[a * count + b] = expand_product(c, a, b, inter);
            if (slp) slp[a * count + b] = expand_product(c, a, b, change);
        }
    if (slp) {
        for (int a = 0; a < count * count; a++) slp[a] = wt_slp * attr[a] + wt * slp[a];
        for (int a = 0; a < act; a++)
            slp[a * count + a] -= wt_slp / distance + (1.0f - wt) / (distance * distance);
        for (int a = 0; a < count * count; a++) slp[a] *= charge;
    }
    for (int a = 0; a < count * count; a++) attr[a] *= wt;
    for (int a = 0; a < act; a++) attr[a * count + a] += (1.0f - wt) / distance;
    for (int a = 0; a < count * count; a++) attr[a] *= charge;
}

static void shell_range(int count, int momentum, int *start, int *stop) {
    *start = SHELL_STARTS[momentum];
    const int end = SHELL_STARTS[momentum + 1] < count ? SHELL_STARTS[momentum + 1] : count;
    *stop = end > *start ? end : *start;
}

static void coul_shifted(float *tensor, int ns, int np, int bra_momentum, int ket_momentum) {
    int bra0, bra1, ket0, ket1;
    shell_range(ns, bra_momentum, &bra0, &bra1);
    shell_range(np, ket_momentum, &ket0, &ket1);
    const int size = (bra1 - bra0) * (ket1 - ket0);
    if (size == 0) return;
    float total = 0.0f;
    for (int a = bra0; a < bra1; a++)
        for (int c = ket0; c < ket1; c++) total += tensor[((a * ns + a) * np + c) * np + c];
    const float sh = tensor[0] - total / size;
    for (int a = bra0; a < bra1; a++)
        for (int c = ket0; c < ket1; c++) tensor[((a * ns + a) * np + c) * np + c] += sh;
}

static void attr_shifted(float *attr, int count, int momentum) {
    int start, stop;
    shell_range(count, momentum, &start, &stop);
    const int size = stop - start;
    if (size == 0) return;
    float trace = 0.0f;
    for (int a = start; a < stop; a++) trace += attr[a * count + a];
    const float sh = attr[0] - trace / size;
    for (int a = start; a < stop; a++) attr[a * count + a] += sh;
}

static void bal_terms(const atoms_t *atoms, int64_t src, int64_t prt, pair_t *pair) {
    const int ns = pair->ns, np = pair->np;
    if (atoms->coul_bal[src]) {
        if (np > 1) {
            coul_shifted(pair->tensor, ns, np, 2, 1);
            attr_shifted(pair->attr_src, ns, 1);
        }
        coul_shifted(pair->tensor, ns, np, 2, 0);
        attr_shifted(pair->attr_src, ns, 2);
    }
    if (atoms->coul_bal[prt]) {
        if (atoms->coul_bal[src]) coul_shifted(pair->tensor, ns, np, 2, 2);
        if (ns > 1) {
            coul_shifted(pair->tensor, ns, np, 1, 2);
            attr_shifted(pair->attr_prt, np, 1);
        }
        coul_shifted(pair->tensor, ns, np, 0, 2);
        attr_shifted(pair->attr_prt, np, 2);
    }
}

/* Every integral of one pair in its local frame; slope, when given, receives their derivatives in the distance. */
void local_pair(const atoms_t *atoms, const prep_t *prepared, const pair_set_t *settings, int64_t src,
                int64_t prt, const float *displacement, pair_t *pair, pair_t *slp) {
    const float distance = sqrtf(displacement[0] * displacement[0] + displacement[1] * displacement[1] +
                                 displacement[2] * displacement[2]);
    const int ns = (int)atoms->cnts[src], np = (int)atoms->cnts[prt];
    pair->ns = ns, pair->np = np, pair->dist = distance, pair->wid = ns > np ? ns : np;
    local_frame(displacement, distance, pair->wid, atoms->diff_forms, pair->transform);
    if (slp) slp->ns = ns, slp->np = np, slp->dist = distance, slp->wid = pair->wid;

    int highest = GENERAL_ORDER;
    if (atoms->light_ovlp[src] && atoms->light_ovlp[prt])
        highest = (int)(atoms->prin_nums[3 * src] + atoms->prin_nums[3 * prt]);
    memset(pair->resonance, 0, (size_t)(ns * np) * sizeof(float));
    if (slp) memset(slp->resonance, 0, (size_t)(ns * np) * sizeof(float));
    if (distance < settings->ovlp_cut) {
        local_overlap(atoms->prin_nums + 3 * src, atoms->prin_nums + 3 * prt,
                      atoms->slater_exps + 3 * src, atoms->slater_exps + 3 * prt, ns, np, distance,
                      highest, pair->resonance, slp ? slp->resonance : NULL);
        for (int a = 0; a < ns; a++)
            for (int c = 0; c < np; c++) {
                const float strength = 0.5f * (atoms->resonances[3 * src + MOMENTA[a]] +
                                               atoms->resonances[3 * prt + MOMENTA[c]]);
                pair->resonance[a * np + c] *= strength;
                if (slp) slp->resonance[a * np + c] *= strength;
            }
    }

    const float off = distance - settings->feather_cut;
    const float decay = off < 0.0f ? expf(-off * off * settings->feather_steep) : 1.0f;
    const float wt = off < 0.0f ? 1.0f - decay : 0.0f;
    const float wt_slp = off < 0.0f ? 2.0f * settings->feather_steep * off * decay : 0.0f;
    const int size = ns * ns * np * np;
    const int sharp_src = ns < 4 ? ns : 4, sharp_partner = np < 4 ? np : 4;
    float *const change = slp ? slp->tensor : NULL;
    memset(pair->tensor, 0, (size_t)size * sizeof(float));
    if (slp) memset(change, 0, (size_t)size * sizeof(float));
    if (pair->wid > 4)
        ctr_rep(&prepared->model[2][src], &prepared->model[2][prt], ns, np, ns, np, sharp_src,
                             sharp_partner, distance, pair->tensor, change);
    ctr_rep(&prepared->model[0][src], &prepared->model[0][prt], sharp_src, sharp_partner, ns, np,
                         0, 0, distance, pair->tensor, change);
    const float point = (1.0f - wt) / distance;
    const float point_slp = -wt_slp / distance - (1.0f - wt) / (distance * distance);
    if (slp)
        for (int i = 0; i < size; i++) change[i] = wt_slp * pair->tensor[i] + wt * change[i];
    for (int i = 0; i < size; i++) pair->tensor[i] *= wt;
    for (int a = 0; a < ns; a++)
        for (int c = 0; c < np; c++) {
            const int index = ((a * ns + a) * np + c) * np + c;
            pair->tensor[index] += point;
            if (slp) change[index] += point_slp;
        }

    loc_attr(atoms, prepared, src, prt, distance, 1.0f, wt, wt_slp, pair->attr_src,
                     slp ? slp->attr_src : NULL);
    loc_attr(atoms, prepared, prt, src, distance, -1.0f, wt, wt_slp,
                     pair->attr_prt, slp ? slp->attr_prt : NULL);
    /* the shifts are linear in the integrals, so they apply to the derivatives unchanged */
    bal_terms(atoms, src, prt, pair);
    if (slp) bal_terms(atoms, src, prt, slp);

    const float rad = atoms->core_rad[src] + atoms->core_rad[prt];
    const float square = distance * distance + rad * rad, inverse = 1.0f / sqrtf(square);
    pair->monopole = wt * inverse + point;
    if (slp) slp->monopole = wt_slp * inverse - wt * distance * inverse / square + point_slp;
}

/* Rotations between the local and molecular frames, block diagonal in the s, p, and d shells. */

/* data[outer][n][inner]: x_a <- sum_k T[a][k] x_k (forward) or sum_k T[k][a] x_k (transposed) within each shell. */
void rotate_index(float *data, int outer, int n, int inner, const float transform[WIDTH][WIDTH],
                         int trans) {
    for (int shell = 1; shell < 3; shell++) {
        const int start = SHELL_STARTS[shell], size = SHELL_STARTS[shell + 1] - start;
        if (n <= start) return;
        float matrix[5][5], scr[5 * 729];
        for (int a = 0; a < size; a++)
            for (int k = 0; k < size; k++)
                matrix[a][k] = trans ? transform[start + k][start + a] : transform[start + a][start + k];
        for (int o = 0; o < outer; o++) {
            float *blk = data + (size_t)(o * n + start) * inner;
            memcpy(scr, blk, (size_t)(size * inner) * sizeof(float));
            for (int a = 0; a < size; a++) {
                float *restrict out = blk + a * inner;
                const float first = matrix[a][0];
                for (int i = 0; i < inner; i++) out[i] = first * scr[i];
                for (int k = 1; k < size; k++) {
                    const float fac = matrix[a][k];
                    const float *restrict in = scr + k * inner;
                    for (int i = 0; i < inner; i++) out[i] += fac * in[i];
                }
            }
        }
    }
}

void pair_to_molecular(pair_t *pair) {
    const int ns = pair->ns, np = pair->np;
    if (pair->wid == 1) return;
    rotate_index(pair->resonance, 1, ns, np, pair->transform, 0);
    rotate_index(pair->resonance, ns, np, 1, pair->transform, 0);
    rotate_index(pair->attr_src, 1, ns, ns, pair->transform, 0);
    rotate_index(pair->attr_src, ns, ns, 1, pair->transform, 0);
    rotate_index(pair->attr_prt, 1, np, np, pair->transform, 0);
    rotate_index(pair->attr_prt, np, np, 1, pair->transform, 0);
    rotate_index(pair->tensor, 1, ns, ns * np * np, pair->transform, 0);
    rotate_index(pair->tensor, ns, ns, np * np, pair->transform, 0);
    rotate_index(pair->tensor, ns * ns, np, np, pair->transform, 0);
    rotate_index(pair->tensor, ns * ns * np, np, 1, pair->transform, 0);
}

void gdft_loc_frame(const float *displacement, float distance, int64_t width, const float *forms, float *out) {
    float xform[WIDTH][WIDTH];
    local_frame(displacement, distance, (int)width, forms, xform);
    for (int64_t a = 0; a < width; a++) memcpy(out + a * width, xform[a], (size_t)width * sizeof(float));
}

/* The NDDO self-consistent field: DIIS with initial damping, then the descent along unstable orbital rotations. */

void geometry_build(const model_t *model, const float *coordinates, int nthreads, geom_t *geometry) {
    const atoms_t *atoms = model->atoms;
    const int64_t natom = atoms->atom_cnt, norb = atoms->offs[natom];
    nthreads = nddo_thrs(natom, nthreads);
    int64_t len = 0;
    for (int64_t src = 0; src < natom; src++)
        for (int64_t prt = src + 1; prt < natom; prt++)
            len += atoms->cnts[src] * atoms->cnts[src] * atoms->cnts[prt] * atoms->cnts[prt];
    geometry->atom_cnt = natom;
    geometry->orb_cnt = norb;
    geometry->nthreads = nthreads;
    geometry->coords = coordinates;
    geometry->mat = gdft_take((size_t)(norb * norb) * sizeof(float));
    geometry->rep = gdft_take((size_t)(len + 1) * sizeof(float));
    geometry->monopoles = gdft_take((size_t)(natom * natom) * sizeof(float));
    gdft_pair_ints(atoms, model->pairs, coordinates, nthreads, geometry->mat, geometry->rep,
                        geometry->monopoles);
    for (int64_t i = 0; i < norb; i++) geometry->mat[i * norb + i] += model->e_1c[i];
    const gdft_mark mark = gdft_arena_mark();
    float *scr = gdft_take((size_t)(3 * natom) * sizeof(float));
    geometry->core_rep = gdft_core_rep(atoms, model->core, coordinates, geometry->monopoles);
    geometry->disp = gdft_disp(atoms, model->disp, coordinates, scr);
    geometry->hbonds = gdft_hbonds(model->sites, model->bonds, coordinates, scr);
    gdft_arena_free(mark);
}

void state_allocate(const model_t *model, state_t *state) {
    const int64_t norb = model->atoms->offs[model->atoms->atom_cnt], spins = model->spins;
    state->dens = gdft_take_zeros((size_t)(spins * norb * norb) * sizeof(float));
    state->vecs = gdft_take_zeros((size_t)(spins * norb * norb) * sizeof(float));
    state->fock = gdft_take_zeros((size_t)(spins * norb * norb) * sizeof(float));
    state->orb_e = gdft_take_zeros((size_t)(spins * norb) * sizeof(float));
}

/* Closed-shell channels store the total density; every spin sees half of it. */
void fock_matrices(const model_t *model, const geom_t *geometry, const float *densities, float *fock) {
    const int64_t norb = geometry->orb_cnt, square = norb * norb, spins = model->spins;
    const gdft_mark mark = gdft_arena_mark();
    float *total = gdft_take((size_t)(spins * square) * sizeof(float));
    float *spin = gdft_take((size_t)(spins * square) * sizeof(float));
    for (int64_t i = 0; i < square; i++) total[i] = spins == 1 ? densities[i] : densities[i] + densities[square + i];
    if (spins == 2) memcpy(total + square, total, (size_t)square * sizeof(float));
    for (int64_t i = 0; i < spins * square; i++) spin[i] = spins == 1 ? 0.5f * densities[i] : densities[i];
    gdft_coul_ex(model->atoms, total, spin, geometry->rep, spins, geometry->nthreads, fock);
    for (int64_t s = 0; s < spins; s++)
        for (int64_t i = 0; i < square; i++) fock[s * square + i] += geometry->mat[i];
    gdft_arena_free(mark);
}

/* P = (2 for closed shells) V_occ^T V_occ with one orbital per row of V. */
void orbital_densities(const model_t *model, const float *vectors, float *densities) {
    const int64_t norb = model->atoms->offs[model->atoms->atom_cnt], square = norb * norb;
    for (int64_t s = 0; s < model->spins; s++) {
        float *dens = densities + s * square;
        memset(dens, 0, (size_t)square * sizeof(float));
        if (model->occ[s] == 0) continue;
        model->blas->ssyrk(ROW_MAJOR, UPPER, TRANS, norb, model->occ[s], model->spins == 1 ? 2.0f : 1.0f,
                           vectors + s * square, norb, 0.0f, dens, norb);
        for (int64_t i = 0; i < norb; i++)
            for (int64_t j = 0; j < i; j++) dens[i * norb + j] = dens[j * norb + i];
    }
}

/* MOPAC's diagonal atomic populations (moldat), shared between the spins; an unrestricted singlet alternates factors
 * across orbitals to break the spin symmetry (MOPAC iter). */
void scf_init_dens(const model_t *model, float *densities) {
    const atoms_t *atoms = model->atoms;
    const int64_t norb = atoms->offs[atoms->atom_cnt];
    const float sh =model->chg / norb;
    const gdft_mark mark = gdft_arena_mark();
    float *pops = gdft_take_zeros((size_t)norb * sizeof(float));
    for (int64_t atom = 0; atom < atoms->atom_cnt; atom++) {
        const int64_t start = atoms->offs[atom], count = atoms->cnts[atom];
        const float charge = atoms->core_chgs[atom];
        if (count == 1) {
            pops[start] = charge - sh;
        } else if (!model->trans[atom]) {
            for (int64_t i = 0; i < count; i++) pops[start + i] = i < 4 ? 0.25f * charge - sh : -sh;
        } else { /* a transition metal fills s, then d, then p, at most two electrons per orbital */
            float rem = charge - count * sh;
            pops[start] = fmin(fmax(rem, 0.0f), 2.0f);
            rem -= 2.0f;
            if (rem <= 0.0f) continue;
            for (int i = 4; i < 9; i++) pops[start + i] = fmin(fmax(rem / 5, 0.0f), 2.0f);
            rem -= 5 * 2.0f;
            if (rem > 0.0f)
                for (int i = 1; i < 4; i++) pops[start + i] = rem / 3;
        }
    }
    memset(densities, 0, (size_t)(model->spins * norb * norb) * sizeof(float));
    const float alpha =model->occ[0], beta =model->occ[1];
    for (int64_t i = 0; i < norb; i++) {
        if (model->spins == 1) {
            densities[i * norb + i] = pops[i];
            continue;
        }
        const float up = alpha + beta > 0.0f ? alpha / (alpha + beta) : 0.5f;
        const float down = alpha + beta > 0.0f ? beta / (alpha + beta) : 0.5f;
        const float fac = alpha == beta ? (i % 2 == 0 ? model->scf->asym : 1.0f / model->scf->asym) : 1.0f;
        const float pattern = norb % 2 == 0 ? fac : 1.0f / fac;
        densities[i * norb + i] = pops[i] * up * fac;
        densities[norb * norb + i * norb + i] = pops[i] * down / pattern;
    }
    gdft_arena_free(mark);
}

static void diag(const model_t *model, int64_t norb, const float *fock, float *vectors, float *energies) {
    for (int64_t s = 0; s < model->spins; s++) {
        memcpy(vectors + s * norb * norb, fock + s * norb * norb, (size_t)(norb * norb) * sizeof(float));
        gdft_eigh_f32(model->blas, norb, vectors + s * norb * norb, energies + s * norb);
    }
}

static void converge(const model_t *model, const geom_t *geometry, const float *init, state_t *state) {
    const scf_set_t *settings = model->scf;
    const int64_t norb = geometry->orb_cnt, square = norb * norb, size = model->spins * square;
    const gdft_mark mark = gdft_arena_mark();
    diis_t diis;
    diis_allocate(&diis, settings->diis_space, size);
    float *error = gdft_take((size_t)size * sizeof(float));
    float *prod = gdft_take((size_t)square * sizeof(float));
    float *zeff = gdft_take((size_t)size * sizeof(float));
    float *updated = gdft_take((size_t)size * sizeof(float));
    memcpy(state->dens, init, (size_t)size * sizeof(float));
    const float constant = geometry->core_rep + geometry->disp + geometry->hbonds;
    float prev = 0.0f;
    state->conv = 0;
    state->elec = 0.0f;
    int64_t iter = 0;
    for (; iter < settings->max_iter; iter++) {
        fock_matrices(model, geometry, state->dens, state->fock);
        float electronic = 0.0f, largest = 0.0f;
        for (int64_t s = 0; s < model->spins; s++) {
            const float *dens = state->dens + s * square, *fock = state->fock + s * square;
            electronic += dot_prod(dens, geometry->mat, square) + dot_prod(dens, fock, square);
            /* the Pulay commutator FP - PF of symmetric F and P */
            mul(model->blas, 0, 0, norb, norb, norb, fock, dens, prod);
            for (int64_t i = 0; i < norb; i++)
                for (int64_t j = 0; j < norb; j++) {
                    const float value = prod[i * norb + j] - prod[j * norb + i];
                    error[s * square + i * norb + j] = value;
                    if (fabsf(value) > largest) largest = fabsf(value);
                }
        }
        state->elec = 0.5f * electronic;
        const float e = state->elec + constant;
        if (iter > 0 && fabsf(e - prev) < settings->e_tol &&
            largest < settings->err_tol) {
            state->conv = 1;
            diag(model, norb, state->fock, state->vecs, state->orb_e);
            break;
        }
        diis_push(&diis, state->fock, error);
        const float *tgt = state->fock;
        if (iter >= settings->diis_start) {
            diis_extrapolate(model->blas, &diis, zeff);
            tgt = zeff;
        }
        diag(model, norb, tgt, state->vecs, state->orb_e);
        orbital_densities(model, state->vecs, updated);
        const float wt = iter < settings->diis_start ? settings->damping : 1.0f;
        for (int64_t i = 0; i < size; i++)
            state->dens[i] = wt * updated[i] + (1.0f - wt) * state->dens[i];
        prev = e;
    }
    state->energy = state->elec + constant;
    state->niter = iter < settings->max_iter ? iter + 1 : iter;
    gdft_arena_free(mark);
}

static void state_copy(const model_t *model, const geom_t *geometry, const state_t *src, state_t *tgt) {
    const int64_t norb = geometry->orb_cnt;
    const size_t size = (size_t)(model->spins * norb * norb) * sizeof(float);
    tgt->energy = src->energy;
    tgt->elec = src->elec;
    tgt->conv = src->conv;
    tgt->niter = src->niter;
    memcpy(tgt->dens, src->dens, size);
    memcpy(tgt->vecs, src->vecs, size);
    memcpy(tgt->fock, src->fock, size);
    memcpy(tgt->orb_e, src->orb_e, (size_t)(model->spins * norb) * sizeof(float));
}

void scf_run(const model_t *model, const geom_t *geometry, const float *densities, int64_t stab_tries,
             state_t *state) {
    converge(model, geometry, densities, state);
    if (stab_tries == 0) return;
    const int64_t size = model->spins * geometry->orb_cnt * geometry->orb_cnt;
    const gdft_mark mark = gdft_arena_mark();
    float *rotated = gdft_take((size_t)size * sizeof(float));
    float *start = gdft_take((size_t)size * sizeof(float));
    state_t cand;
    state_allocate(model, &cand);
    for (int64_t attempt = 0; attempt < stab_tries && state->conv; attempt++) {
        const float curv = lowest_rotation(model, geometry, state->vecs, state->orb_e,
                                                 model->scf->ang, rotated);
        if (curv >= -model->scf->stab_tol) break;
        orbital_densities(model, rotated, start);
        converge(model, geometry, start, &cand);
        if (!cand.conv || cand.energy >= state->energy) break;
        state_copy(model, geometry, &cand, state);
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
    const float *vecs, *e;
    int64_t norb, dim;
} space_t;

static int64_t ch_size(const space_t *space, int64_t s) {
    return (space->norb - space->model->occ[s]) * space->model->occ[s];
}

/* products[k] = H trials[k] for `count` flattened rotations (per channel: virtual x occupied, row-major). */
static void hess_prods(const space_t *space, const float *trials, int64_t count, float *prods) {
    const model_t *model = space->model;
    const int64_t norb = space->norb, square = norb * norb, spins = model->spins, sets = spins * count;
    const gdft_mark mark = gdft_arena_mark();
    float *change = gdft_take_zeros((size_t)(sets * square) * sizeof(float));
    float *total = gdft_take((size_t)(sets * square) * sizeof(float));
    float *resp = gdft_take((size_t)(sets * square) * sizeof(float));
    float *half = gdft_take((size_t)square * sizeof(float));
    float *full = gdft_take((size_t)square * sizeof(float));
    for (int64_t k = 0; k < count; k++) {
        const float *trial = trials + k * space->dim;
        for (int64_t s = 0; s < spins; s++) {
            const int64_t occupied = model->occ[s], virtuals = norb - occupied;
            const float *orbs = space->vecs + s * square;
            float *out = change + (k * spins + s) * square;
            if (ch_size(space, s) > 0) {
                mul(model->blas, 1, 0, norb, occupied, virtuals, orbs + occupied * norb, trial, half);
                mul(model->blas, 0, 0, norb, norb, occupied, half, orbs, full);
                for (int64_t i = 0; i < norb; i++)
                    for (int64_t j = 0; j < norb; j++) out[i * norb + j] = full[i * norb + j] + full[j * norb + i];
            }
            trial += ch_size(space, s);
        }
        const float *first = change + k * spins * square;
        for (int64_t s = 0; s < spins; s++)
            for (int64_t i = 0; i < square; i++)
                total[(k * spins + s) * square + i] = spins == 1 ? 2.0f * first[i] : first[i] + first[square + i];
    }
    gdft_coul_ex(model->atoms, total, change, space->geom->rep, sets, space->geom->nthreads,
                          resp);
    for (int64_t k = 0; k < count; k++) {
        const float *trial = trials + k * space->dim;
        float *prod = prods + k * space->dim;
        for (int64_t s = 0; s < spins; s++) {
            const int64_t occupied = model->occ[s], virtuals = norb - occupied;
            const float *orbs = space->vecs + s * square, *energies = space->e + s * norb;
            if (ch_size(space, s) > 0) {
                mul(model->blas, 0, 0, virtuals, norb, norb, orbs + occupied * norb,
                         resp + (k * spins + s) * square, half);
                mul(model->blas, 0, 1, virtuals, occupied, norb, half, orbs, prod);
                for (int64_t a = 0; a < virtuals; a++)
                    for (int64_t i = 0; i < occupied; i++)
                        prod[a * occupied + i] += (energies[occupied + a] - energies[i]) * trial[a * occupied + i];
            }
            trial += ch_size(space, s);
            prod += ch_size(space, s);
        }
    }
    gdft_arena_free(mark);
}

static float dense_lowest(const space_t *space, float *lowest) {
    const int64_t n = space->dim;
    const gdft_mark mark = gdft_arena_mark();
    float *identity = gdft_take_zeros((size_t)(n * n) * sizeof(float));
    float *matrix = gdft_take((size_t)(n * n) * sizeof(float));
    float *vals = gdft_take((size_t)n * sizeof(float));
    for (int64_t i = 0; i < n; i++) identity[i * n + i] = 1.0f;
    hess_prods(space, identity, n, matrix);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < i; j++)
            matrix[i * n + j] = matrix[j * n + i] = 0.5f * (matrix[i * n + j] + matrix[j * n + i]);
    gdft_eigh_f32(space->model->blas, n, matrix, vals);
    const float curv = vals[0];
    memcpy(lowest, matrix, (size_t)n * sizeof(float));
    gdft_arena_free(mark);
    return curv;
}

static void normalize(float *vec, int64_t n) {
    const float inv = 1.0f / sqrtf(dot_prod(vec, vec, n));
    for (int64_t i = 0; i < n; i++) vec[i] *= inv;
}

static float dav_lowest(const space_t *space, float *lowest) {
    const model_t *model = space->model;
    const scf_set_t *settings = model->scf;
    const int64_t n = space->dim, norb = space->norb;
    const int64_t seeds = n < 4 ? n : 4;
    const int64_t capacity = settings->max_sub > seeds ? settings->max_sub : seeds;
    const gdft_mark mark = gdft_arena_mark();
    float *diagonal = gdft_take((size_t)n * sizeof(float));
    int64_t off = 0;
    for (int64_t s = 0; s < model->spins; s++) {
        const int64_t occupied = model->occ[s];
        const float *energies = space->e + s * norb;
        for (int64_t a = 0; a < norb - occupied; a++)
            for (int64_t i = 0; i < occupied; i++) diagonal[off++] = energies[occupied + a] - energies[i];
    }
    float *basis = gdft_take_zeros((size_t)(capacity * n) * sizeof(float));
    float *prods = gdft_take((size_t)(capacity * n) * sizeof(float));
    float *proj = gdft_take((size_t)(capacity * capacity) * sizeof(float));
    float *square = gdft_take((size_t)(capacity * capacity) * sizeof(float));
    float *vals = gdft_take((size_t)capacity * sizeof(float));
    float *res = gdft_take((size_t)n * sizeof(float));
    int64_t chosen[4];
    float curv = 0.0f;
    for (int64_t seed = 0; seed < seeds; seed++) { /* unit vectors of the smallest orbital gaps */
        int64_t best = -1;
        for (int64_t i = 0; i < n; i++) {
            int used = 0;
            for (int64_t k = 0; k < seed; k++) used |= chosen[k] == i;
            if (!used && (best < 0 || diagonal[i] < diagonal[best])) best = i;
        }
        chosen[seed] = best;
        basis[seed * n + best] = 1.0f;
    }
    int64_t count = seeds, known = seeds; /* `known` rows of `projected` still to fill start at count - known */
    hess_prods(space, basis, seeds, prods);
    curv = diagonal[chosen[0]];
    memcpy(lowest, basis, (size_t)n * sizeof(float));
    for (int64_t iter = 0; iter < settings->dav_iter; iter++) {
        for (int64_t i = count - known; i < count; i++)
            for (int64_t j = 0; j <= i; j++)
                proj[i * capacity + j] = proj[j * capacity + i] =
                    0.5f * (dot_prod(basis + i * n, prods + j * n, n) +
                           dot_prod(basis + j * n, prods + i * n, n));
        for (int64_t i = 0; i < count; i++)
            memcpy(square + i * count, proj + i * capacity, (size_t)count * sizeof(float));
        gdft_eigh_f32(model->blas, count, square, vals);
        curv = vals[0];
        mul(model->blas, 0, 0, 1, n, count, square, basis, lowest);
        mul(model->blas, 0, 0, 1, n, count, square, prods, res);
        for (int64_t i = 0; i < n; i++) res[i] -= curv * lowest[i];
        if (sqrtf(dot_prod(res, res, n)) <= settings->eval_tol) break;
        for (int64_t i = 0; i < n; i++) {
            const float sh = diagonal[i] - curv;
            const float denom =
                fabsf(sh) > settings->precond_flr ? sh : copysign(settings->precond_flr, sh);
            res[i] = -res[i] / denom;
        }
        for (int64_t k = 0; k < count; k++) {
            const float overlap = dot_prod(basis + k * n, res, n);
            for (int64_t i = 0; i < n; i++) res[i] -= overlap * basis[k * n + i];
        }
        const float norm = sqrtf(dot_prod(res, res, n));
        if (norm <= settings->eval_tol) break;
        if (count >= settings->max_sub) {
            memcpy(basis, lowest, (size_t)n * sizeof(float));
            normalize(basis, n);
            hess_prods(space, basis, 1, prods);
            count = known = 1;
            continue;
        }
        for (int64_t i = 0; i < n; i++) basis[count * n + i] = res[i] / norm;
        hess_prods(space, basis + count * n, 1, prods + count * n);
        count++;
        known = 1;
    }
    normalize(lowest, n);
    gdft_arena_free(mark);
    return curv;
}

/* exp(K) by scaling and squaring of the Taylor series. */
static void exponential(const gdft_blas *blas, int64_t n, const float *generator, float *res) {
    float norm = 0.0f;
    for (int64_t i = 0; i < n; i++) {
        float row = 0.0f;
        for (int64_t j = 0; j < n; j++) row += fabsf(generator[i * n + j]);
        if (row > norm) norm = row;
    }
    int squarings = 0;
    while (norm > 0.25f) norm *= 0.5f, squarings++;
    const float fac = ldexp(1.0f, -squarings);
    const gdft_mark mark = gdft_arena_mark();
    float *scl = gdft_take((size_t)(n * n) * sizeof(float));
    float *term = gdft_take_zeros((size_t)(n * n) * sizeof(float));
    float *next = gdft_take((size_t)(n * n) * sizeof(float));
    for (int64_t i = 0; i < n * n; i++) scl[i] = fac * generator[i];
    memset(res, 0, (size_t)(n * n) * sizeof(float));
    for (int64_t i = 0; i < n; i++) res[i * n + i] = term[i * n + i] = 1.0f;
    for (int ord = 1; ord <= 14; ord++) {
        mul(blas, 0, 0, n, n, n, term, scl, next);
        for (int64_t i = 0; i < n * n; i++) {
            term[i] = next[i] / ord;
            res[i] += term[i];
        }
    }
    for (int k = 0; k < squarings; k++) {
        mul(blas, 0, 0, n, n, n, res, res, next);
        memcpy(res, next, (size_t)(n * n) * sizeof(float));
    }
    gdft_arena_free(mark);
}

float lowest_rotation(const model_t *model, const geom_t *geometry, const float *vectors,
                       const float *orbital_energies, float angle, float *rotated) {
    space_t space = {model, geometry, vectors, orbital_energies, geometry->orb_cnt, 0};
    const int64_t norb = space.norb, square = norb * norb;
    for (int64_t s = 0; s < model->spins; s++) space.dim += ch_size(&space, s);
    memcpy(rotated, vectors, (size_t)(model->spins * square) * sizeof(float));
    if (space.dim == 0) return 0.0f;
    const gdft_mark mark = gdft_arena_mark();
    float *lowest = gdft_take((size_t)space.dim * sizeof(float));
    const float curv = space.dim <= model->scf->dense_dim ? dense_lowest(&space, lowest)
                                                                           : dav_lowest(&space, lowest);
    float *generator = gdft_take((size_t)square * sizeof(float));
    float *rot = gdft_take((size_t)square * sizeof(float));
    const float *blk = lowest;
    for (int64_t s = 0; s < model->spins; s++) {
        const int64_t occupied = model->occ[s], virtuals = norb - occupied;
        memset(generator, 0, (size_t)square * sizeof(float));
        for (int64_t a = 0; a < virtuals; a++)
            for (int64_t i = 0; i < occupied; i++) {
                generator[(occupied + a) * norb + i] = angle * blk[a * occupied + i];
                generator[i * norb + occupied + a] = -angle * blk[a * occupied + i];
            }
        exponential(model->blas, norb, generator, rot);
        /* columns rotate as C exp(K), so rows rotate as exp(K)^T V */
        mul(model->blas, 1, 0, norb, norb, norb, rot, vectors + s * square, rotated + s * square);
        blk += virtuals * occupied;
    }
    gdft_arena_free(mark);
    return curv;
}
