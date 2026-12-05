#include "log.h"
#include "pgauss/pg_inp.h"
#include "pgauss/pg_tbl.h"
#include <sys/stat.h>

static void prepare(J *j, pg_arena *a, const char *block, size_t n, const char *nul) {
    j->a = a;
    /* the block is searched as a NUL-terminated text of its own; one that ends at a known NUL needs no copy */
    j->s = block + n == nul ? block : pg_dup(pg_tmp(), block, n);
    j->n = n;
    j->t = pg_index(pg_tmp(), j->s, n);
    j->has_ready = 0; j->has[0] = 0; j->has[1] = 0;
    j->sec_v = NULL; j->sec_n = 0; j->sec_cap = 0;
    pg_doc_scan(j);
}
static pg_val *parse_job(J *j) {
    pg_val *job = OBJ();
    offs geo_off = {0}, force_off = {0}, ev_off = {0}, opt_off = {0};
    pg_val *geometries, *forces;
    pg_read_cartesian(j, job, &geo_off, &force_off, &geometries, &forces);
    long *ev_geom, *opt_eval, *opt_point;
    int nopt;
    pg_val *evaluations = pg_read_evaluations(j, &geo_off, &force_off, &ev_off, &ev_geom);
    pg_val *optimization = pg_read_optimization(j, &ev_off, &opt_eval, &opt_point, &opt_off, &nopt);
    pg_val *analyses = pg_read_frequency_sets(j);
    pg_val *thermo_holder = OBJ();
    pg_read_thermo(j, thermo_holder);
    const char *route = pg_s(pg_read_route(j));
    pg_read_settings(j, job, route);
    pg_read_excited(j, job);
    pg_read_irc(j, job, &ev_off);
    pg_val *archives = pg_read_archives(j);
    ADD(job, "archive", archives->n ? archives->u.a[0] : NUL());
    ADD(job, "archives", archives);
    ADD(job, "scf_history", pg_read_scf(j));
    ADD(job, "geometries", geometries);
    ADD(job, "forces", forces);
    ADD(job, "evaluations", evaluations);
    ADD(job, "optimization_history", optimization);
    ADD(job, "optimization_checks", pg_read_checks(j, 0, j->n));
    ADD(job, "scan_points", pg_read_scan_points(j, &ev_off, nopt, opt_eval, opt_point));
    ADD(job, "internal_coordinates", pg_read_internal(j));
    ADD(job, "gic_counts", pg_read_gic_counts(j));
    ADD(job, "modredundant_input", pg_modredundant_echo(j->a, j->s, j->n));
    static const char *const keys[] = {"frequency", "reduced_mass", "force_constant", "ir_intensity"};
    static const char *const names[] = {"frequencies", "reduced_masses", "force_constants", "ir_intensities"};
    for (int k = 0; k < 4; k++) {
        pg_val *list = ARR();
        for (size_t g = 0; g < pg_len(analyses); g++) {
            pg_val *set = pg_at(analyses, g);
            for (size_t i = 0; i < pg_len(set); i++) {
                pg_val *v = pg_get(pg_at(set, i), keys[k]);
                PUSH(list, v ? v : NUL());
            }
        }
        ADD(job, names[k], list);
    }
    ADD(job, "frequency_sets", analyses);
    ADD(job, "populations", pg_read_populations(j, &ev_off, ev_geom, &geo_off));
    pg_merge(j->a, job, thermo_holder);
    pg_read_stability(j, job);
    pg_read_response(j, job);
    ADD(job, "energies", pg_read_energies(j));
    ADD(job, "basis", pg_read_basis(j));
    ADD(job, "orbital_data", pg_read_orbitals(j));
    ADD(job, "solvent", pg_read_solvent(j));
    ADD(job, "bonds", pg_read_bonds(j));
    ADD(job, "hessians", pg_read_hessians(j));
    ADD(job, "nmr", pg_read_nmr(j));
    ADD(job, "dielectric", pg_read_dielectric(j));
    ADD(job, "boys", pg_read_boys(j));
    ADD(job, "coverage", OBJ());
    ADD(job, "sections", ARR());
    return job;
}
pg_val *pg_parse_job(pg_arena *a, const char *block, size_t n) {
    const size_t mark = pg_mark(pg_tmp());
    J j;
    prepare(&j, a, block, n, NULL);
    pg_val *job = parse_job(&j);
    pg_release(pg_tmp(), mark);
    return job;
}
static int same_geometry(const pg_val *a, const pg_val *b) {
    if (a->n != b->n) return 0;
    for (uint32_t i = 0; i < a->n; i++) if (!(fabs(a->u.f[i] - b->u.f[i]) <= 1e-8)) return 0;
    return 1;
}
static int duplicate(const pg_val *list, const pg_val *coords, double energy) {
    for (size_t i = 0; i < pg_len(list); i++) {
        pg_val *r = pg_at(list, i);
        if (same_geometry(pg_get(r, "coordinates"), coords) && fabs(pg_f(pg_get(r, "energy")) - energy) < 1e-9) return 1;
    }
    return 0;
}
/* distinct relaxed-scan targets of one job */
static pg_val *scan_records(pg_arena *a, pg_val *job) {
    pg_val *records = pg_arr(a), *points = pg_get(job, "scan_points");
    for (size_t i = 0; i < pg_len(points); i++) {
        pg_val *point = pg_at(points, i), *ev = pg_get(point, "evaluation");
        if (!ev) continue;
        pg_val *evaluation = pg_at(pg_get(job, "evaluations"), (size_t)pg_i(ev)), *g = pg_get(evaluation, "geometry");
        if (!g) continue;
        pg_val *geometry = pg_at(pg_get(job, "geometries"), (size_t)pg_i(g)), *coords = pg_get(geometry, "vectors");
        double energy = pg_f(pg_get(evaluation, "energy"));
        if (duplicate(records, coords, energy)) continue;
        pg_val *o = pg_obj(a), *v;
        pg_add(a, o, "point", pg_get(point, "point"));
        pg_add(a, o, "converged", pg_get(point, "converged"));
        pg_add(a, o, "energy", pg_num(a, energy));
        pg_add(a, o, "excited_energy", (v = pg_get(evaluation, "excited_energy")) ? v : pg_null(a));
        pg_add(a, o, "force_rms", (v = pg_get(evaluation, "force_rms")) ? v : pg_null(a));
        pg_add(a, o, "atomic_numbers", pg_get(geometry, "atomic_numbers"));
        pg_add(a, o, "coordinates", coords);
        pg_add(a, o, "parameters", pg_get(point, "parameters"));
        pg_push(a, records, o);
    }
    return records;
}
static int starts_command(const char *s, size_t at) {
    /* ^\s*Initial command: or ^\s*Link1: */
    while (at && (s[at - 1] == ' ' || s[at - 1] == '\t')) at--;
    return !at || s[at - 1] == '\n';
}
static int is_link1(const char *s, size_t n, size_t at) {
    if (!starts_command(s, at)) return 0;
    size_t p = at + 6;
    while (p < n && (s[p] == ' ' || s[p] == '\t')) p++;
    static const char msg[] = "Proceeding to internal job step number";
    return n - p >= sizeof(msg) - 1 && !memcmp(s + p, msg, sizeof(msg) - 1);
}
static size_t rewind_blank(const char *s, size_t at) {
    while (at && strchr(" \t\n\f", s[at - 1])) at--;
    if (at && s[at - 1] != '\n') { while (s[at] != '\n') at++; at++; }
    return at;
}
/* nul is the byte of text known to hold zero, or NULL */
static pg_val *parse_log(pg_arena *a, const char *text, size_t n, const char *nul, const char *path, const pg_logopt *opt) {
    static const pg_logopt none = {0};
    if (!opt) opt = &none;
    if (opt->expected_jobs < 0 || opt->process_id < 0) return NULL;
    if (opt->job_id && !pg_re_has("^[0-9]+(?:_[0-9]+)?$", 0, opt->job_id, strlen(opt->job_id))) return NULL;
    const size_t mark = pg_mark(pg_tmp());
    /* a line still being written is left out */
    if (n && text[n - 1] != '\n') {
        size_t last = n;
        while (last && text[last - 1] != '\n') last--;
        if (!pg_contains(text + last, n - last, "Normal termination") && !pg_contains(text + last, n - last, "Error termination"))
            n = last ? last - 1 : 0;
    }
    offs bounds = {0};
    offs_push(&bounds, 0);
    int seen = 0, pending_link1 = 0;
    const char *p = text, *end = text + n;
    while (p < end) {
        const char *ic = pg_memfind(p, (size_t)(end - p), "Initial command:");
        const char *l1 = pg_memfind(p, (size_t)(end - p), "Link1:");
        if (!ic && !l1) break;
        if (l1 && (!ic || l1 < ic)) {
            size_t at = (size_t)(l1 - text);
            p = l1 + 6;
            if (!is_link1(text, n, at)) continue;
            at = rewind_blank(text, at);
            if (at > bounds.v[bounds.n - 1]) offs_push(&bounds, at);
            seen = 1;
            pending_link1 = 1;
        } else {
            size_t at = (size_t)(ic - text);
            p = ic + 16;
            if (!starts_command(text, at)) continue;
            at = rewind_blank(text, at);
            if (pending_link1) {
                size_t prev = bounds.v[bounds.n - 1];
                if (!pg_contains(text + prev, at - prev, "Normal termination") &&
                    !pg_contains(text + prev, at - prev, "Error termination")) {
                    pending_link1 = 0;
                    continue;
                }
                pending_link1 = 0;
            }
            if (seen++ && at > bounds.v[bounds.n - 1]) offs_push(&bounds, at);
        }
    }
    const int njobs = n ? (int)bounds.n : 0;
    if (n) offs_push(&bounds, n);
    pg_val **jobs = pg_tmalloc((size_t)(njobs + 1) * sizeof(*jobs));
    /* one linked job at a time, so scratch memory holds a single job's temporaries */
    for (int i = 0; i < njobs; i++) {
        const size_t inner = pg_mark(pg_tmp());
        J block;
        prepare(&block, a, text + bounds.v[i], bounds.v[i + 1] - bounds.v[i], nul);
        jobs[i] = parse_job(&block);
        pg_set(a, jobs[i], "scan", scan_records(a, jobs[i]));
        pg_val *coverage = pg_obj(a);
        pg_val *sections = pg_get(jobs[i], "sections");
        if (!sections) { sections = pg_arr(a); pg_set(a, jobs[i], "sections", sections); }
        pg_log_coverage_and_sections(&block, jobs[i], i + 1, coverage, sections);
        pg_set(a, jobs[i], "coverage", coverage);
        pg_release(pg_tmp(), inner);
    }
    pg_val *state = pg_log_status(a, path, jobs, njobs, opt);
    pg_val *list = pg_arr(a), *scan = pg_arr(a);
    for (int i = 0; i < njobs; i++) {
        pg_set(a, jobs[i], "state", pg_get(pg_at(pg_get(state, "jobs"), (size_t)i), "state"));
        pg_push(a, list, jobs[i]);
        pg_val *own = pg_get(jobs[i], "scan");
        for (size_t k = 0; k < pg_len(own); k++) {
            pg_val *r = pg_at(own, k);
            if (duplicate(scan, pg_get(r, "coordinates"), pg_f(pg_get(r, "energy")))) continue;
            pg_val *copy = pg_obj(a);
            pg_merge(a, copy, r);
            for (uint32_t q = 0; q < r->n; q++) if (r->u.o[q].v->t == PG_NULL) pg_set(a, copy, r->u.o[q].k, r->u.o[q].v);
            pg_set(a, copy, "point", pg_int(a, (long long)pg_len(scan) + 1));
            pg_push(a, scan, copy);
        }
    }
    pg_val *out = pg_obj(a);
    pg_add(a, out, "status", state);
    pg_add(a, out, "scan", scan);
    pg_add(a, out, "jobs", list);
    pg_release(pg_tmp(), mark);
    return out;
}
pg_val *pg_parse_log(pg_arena *a, const char *text, size_t n, const char *path, const pg_logopt *opt) {
    return parse_log(a, text, n, NULL, path, opt);
}
pg_val *pg_read_log(pg_arena *a, const char *path, const pg_logopt *opt) {
    const size_t mark = pg_mark(pg_tmp());
    size_t n = 0;
    const char *text = pg_slurp(pg_tmp(), path, &n);
    pg_val *out = parse_log(a, text ? text : "", text ? n : 0, text ? text + n : NULL, path, opt);
    pg_release(pg_tmp(), mark);
    return out;
}
