#include "gdft.h"
#include "test_blas.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static int load_xyz(const char *path, float **xyz_out, int64_t *natom_out) {
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    int natom = 0;
    if (fscanf(fp, "%d", &natom) != 1 || natom <= 0) { fclose(fp); return -1; }
    int ch;
    while ((ch = fgetc(fp)) != '\n' && ch != EOF) {}
    while ((ch = fgetc(fp)) != '\n' && ch != EOF) {}
    float *xyz = calloc((size_t)(3 * natom), sizeof(float));
    char sym[16];
    for (int i = 0; i < natom; i++) {
        float x = 0, y = 0, z = 0;
        if (fscanf(fp, "%15s %f %f %f", sym, &x, &y, &z) != 4) { free(xyz); fclose(fp); return -1; }
        const float bohr = 1.8897261246f;
        xyz[3 * i + 0] = x * bohr;
        xyz[3 * i + 1] = y * bohr;
        xyz[3 * i + 2] = z * bohr;
    }
    fclose(fp);
    *xyz_out = xyz;
    *natom_out = natom;
    return 0;
}

static void bench_scf(const gdft_blas *bl, int64_t n, int iters) {
    double *S = calloc((size_t)(n * n), sizeof(double));
    double *F = calloc((size_t)(n * n), sizeof(double));
    double *X = calloc((size_t)(n * n), sizeof(double));
    double *C = calloc((size_t)(n * n), sizeof(double));
    double *E = calloc((size_t)n, sizeof(double));
    float *Sf = calloc((size_t)(n * n), sizeof(float));
    float *Ff = calloc((size_t)(n * n), sizeof(float));
    float *Xf = calloc((size_t)(n * n), sizeof(float));
    float *Cf = calloc((size_t)(n * n), sizeof(float));
    float *Ef = calloc((size_t)n, sizeof(float));
    float *Df = calloc((size_t)(n * n), sizeof(float));
    float *err = calloc((size_t)(n * n), sizeof(float));
    int64_t nocc = n / 4 > 0 ? n / 4 : 1;
    int64_t *occ_idx = calloc((size_t)nocc, sizeof(int64_t));
    float *occ_wt = calloc((size_t)nocc, sizeof(float));
    float *fac = calloc((size_t)(n * nocc), sizeof(float));
    for (int64_t i = 0; i < nocc; i++) { occ_idx[i] = i; occ_wt[i] = 1.41421356f; }
    for (int64_t i = 0; i < n; i++) {
        S[i * n + i] = 1.0; Sf[i * n + i] = 1.0f;
        F[i * n + i] = -1.0 + 0.01 * (double)i; Ff[i * n + i] = (float)F[i * n + i];
        if (i + 1 < n) {
            S[i * n + i + 1] = S[(i + 1) * n + i] = 0.1; Sf[i * n + i + 1] = Sf[(i + 1) * n + i] = 0.1f;
            F[i * n + i + 1] = F[(i + 1) * n + i] = -0.05; Ff[i * n + i + 1] = Ff[(i + 1) * n + i] = -0.05f;
        }
    }
    double t0 = now_sec();
    int64_t m = gdft_scf_orth_d(bl, n, S, 1e-8, X, NULL);
    double t1 = now_sec();
    for (int it = 0; it < iters; it++) gdft_scf_diag_d(bl, 1, n, m, F, X, C, E);
    double t2 = now_sec();
    int64_t mf = gdft_scf_orth_f(bl, n, Sf, 1e-6f, Xf);
    double t3 = now_sec();
    for (int it = 0; it < iters; it++) {
        gdft_scf_diag_f(bl, 1, n, mf, Ff, Xf, Cf, Ef);
        gdft_scf_dens_f(bl, n, mf, nocc, Cf, occ_idx, occ_wt, fac, Df);
        gdft_scf_grad_f(bl, 1, n, mf, Ff, Df, Sf, Xf, err);
    }
    double t4 = now_sec();
    printf("[scf] n=%lld (%d iters): orth_d=%.3f ms | diag_d=%.3f ms/it | orth_f=%.3f ms | diag+dens+grad_f=%.3f ms/it\n",
           (long long)n, iters, (t1 - t0) * 1e3, (t2 - t1) * 1e3 / iters, (t3 - t2) * 1e3, (t4 - t3) * 1e3 / iters);
    fflush(stdout);
    free(S); free(F); free(X); free(C); free(E);
    free(Sf); free(Ff); free(Xf); free(Cf); free(Ef); free(Df); free(err);
    free(occ_idx); free(occ_wt); free(fac);
}

static void bench_df_mo(const gdft_blas *bl, int64_t nao, int64_t naux, int64_t nocc, int64_t nvirt) {
    double *metric = calloc((size_t)(naux * naux), sizeof(double));
    float *fac = calloc((size_t)(naux * naux), sizeof(float));
    for (int64_t i = 0; i < naux; i++) {
        metric[i * naux + i] = 2.0;
        if (i + 1 < naux) metric[i * naux + i + 1] = metric[(i + 1) * naux + i] = 0.2;
    }
    double t0 = now_sec();
    int64_t rank = gdft_metric_ifac(bl, metric, naux, 1e-10, fac, 1);
    double t1 = now_sec();

    float *stor = calloc((size_t)(naux * nao * nao), sizeof(float));
    float *occ = calloc((size_t)(nao * nocc), sizeof(float));
    float *virt = calloc((size_t)(nao * nvirt), sizeof(float));
    float *b_oo = calloc((size_t)(naux * nocc * nocc), sizeof(float));
    float *b_ov = calloc((size_t)(naux * nocc * nvirt), sizeof(float));
    float *b_vv = calloc((size_t)(naux * nvirt * nvirt), sizeof(float));
    for (int64_t i = 0; i < nocc; i++) occ[i * nocc + i] = 1.0f;
    for (int64_t i = 0; i < nvirt; i++) virt[(nocc + i) * nvirt + i] = 1.0f;
    double t2 = now_sec();
    gdft_mo_facs(bl, naux, nao, nocc, nvirt, 1, stor, occ, virt, b_oo, b_ov, b_vv);
    double t3 = now_sec();

    int64_t ntrial = 4, dim = nocc * nvirt;
    float *trial = calloc((size_t)(ntrial * dim), sizeof(float));
    double *dir = calloc((size_t)(ntrial * dim), sizeof(double));
    double *tr = calloc((size_t)(ntrial * dim), sizeof(double));
    for (int64_t i = 0; i < ntrial * dim; i++) trial[i] = 0.01f;
    double t4 = now_sec();
    gdft_mo_exf(bl, naux, nocc, nvirt, nao, ntrial, b_oo, b_ov, trial, b_vv, stor, virt, 16, 1, dir, tr);
    double t5 = now_sec();

    printf("[df/mo] nao=%lld naux=%lld nocc=%lld nvirt=%lld (rank=%lld): metric_inv=%.3f ms | build_facs=%.3f ms | mo_ex_fused=%.3f ms\n",
           (long long)nao, (long long)naux, (long long)nocc, (long long)nvirt, (long long)rank,
           (t1 - t0) * 1e3, (t3 - t2) * 1e3, (t5 - t4) * 1e3);
    fflush(stdout);
    free(metric); free(fac); free(stor); free(occ); free(virt);
    free(b_oo); free(b_ov); free(b_vv); free(trial); free(dir); free(tr);
}

static void bench_mol(const char *label, const char *xyz_path) {
    float *xyz = NULL;
    int64_t natom = 0;
    if (load_xyz(xyz_path, &xyz, &natom) != 0) {
        printf("[mol] %s: skipped (%s not found)\n", label, xyz_path);
        fflush(stdout);
        return;
    }
    float *dist = calloc((size_t)(natom * natom), sizeof(float));
    float *c6 = calloc((size_t)(natom * natom), sizeof(float));
    float *slp = calloc((size_t)(natom * natom), sizeof(float));
    float *radii = calloc((size_t)(natom * natom), sizeof(float));
    float *grad = calloc((size_t)(3 * natom), sizeof(float));
    float *dcn = calloc((size_t)natom, sizeof(float));
    float energy = 0.0f;
    for (int64_t i = 0; i < natom; i++) {
        for (int64_t j = 0; j < natom; j++) {
            float dx = xyz[3 * i] - xyz[3 * j], dy = xyz[3 * i + 1] - xyz[3 * j + 1], dz = xyz[3 * i + 2] - xyz[3 * j + 2];
            dist[i * natom + j] = sqrtf(dx * dx + dy * dy + dz * dz);
            c6[i * natom + j] = 12.0f;
            radii[i * natom + j] = 2.0f;
        }
    }
    double t0 = now_sec();
    gdft_3body(natom, xyz, dist, c6, slp, radii, 1.0f, 1.0f, 16.0f, 1, &energy, grad, dcn);
    double t1 = now_sec();
    printf("[mol] %s (natom=%lld): three_body=%.3f ms (E=%.6f Eh)\n", label, (long long)natom, (t1 - t0) * 1e3, energy);
    fflush(stdout);
    free(xyz); free(dist); free(c6); free(slp); free(radii); free(grad); free(dcn);
}

int main(int argc, char **argv) {
    int full = 0;
    const char *trace_path = NULL; /* each case writes <path>.<case>.json */
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--full") == 0) full = 1;
        else if (strcmp(argv[i], "--trace") == 0 && i + 1 < argc) trace_path = argv[++i];
    }
    printf("=== libgdft C benchmark (%s, parallel) ===\n", full ? "full" : "quick");
    fflush(stdout);
    pid_t pids[4];
    int nproc = 0;
    for (int case_id = 0; case_id < 4; case_id++) {
        pid_t pid = fork();
        if (pid == 0) {
            gdft_blas bl = test_blas();
            char path[512] = "";
            if (trace_path) {
                snprintf(path, sizeof(path), "%s.%d.json", trace_path, case_id);
                if (gdft_trc_stream(path)) _exit(1);
            }
            if (case_id == 0) bench_scf(&bl, full ? 256 : 128, full ? 25 : 10);
            else if (case_id == 1) bench_df_mo(&bl, full ? 120 : 64, full ? 320 : 160, full ? 30 : 16, full ? 90 : 48);
            else if (case_id == 2) bench_mol("indigo", "benchmarks/molecules/indigo.xyz");
            else bench_mol("zinc_acetylacetonate", "benchmarks/molecules/zinc_acetylacetonate.xyz");
            if (trace_path) {
                char path[1024];
                snprintf(path, sizeof(path), "%s.%d.json", trace_path, case_id);
                gdft_trc_stop();
                if (gdft_trc_file(path)) _exit(1);
            }
            _exit(0);
        }
        if (pid > 0) pids[nproc++] = pid;
    }
    int rc = 0;
    for (int i = 0; i < nproc; i++) {
        int st = 0;
        if (waitpid(pids[i], &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) rc = 1;
    }
    return rc;
}
