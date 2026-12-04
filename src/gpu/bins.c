/**
 * @file bins.c
 * @brief Angular-momentum shell-pair (la, lb) binning plan for GPU 3c-ERI and derivatives.
 */
#include "gdft/gdft_gpu.h"
#include "gdft/gdft_trc.h"
#include <stdlib.h>
#include <string.h>

int gdft_gpu_shell_bins_build(
    int nshells, const int *shell_l, const float *pair_screen, float thresh, gdft_gpu_shell_bins *out_bins) {
    GDFT_SPAN_STAGE(sp, "gpu", "shell_bins");
    if (!shell_l || !out_bins || nshells <= 0)
        return GDFT_GPU_INVALID;
    memset(out_bins, 0, sizeof(*out_bins));
    int max_l = 0;
    for (int i = 0; i < nshells; i++) {
        if (shell_l[i] < 0)
            return GDFT_GPU_INVALID;
        if (shell_l[i] > max_l)
            max_l = shell_l[i];
    }
    int ncls = (max_l + 1) * (max_l + 2) / 2;
    int64_t *counts = (int64_t *)calloc((size_t)ncls, sizeof(int64_t));
    if (!counts)
        return GDFT_GPU_OOM;
    int64_t total = 0;
    for (int i = 0; i < nshells; i++) {
        for (int j = 0; j <= i; j++) {
            if (pair_screen && pair_screen[(size_t)i * (size_t)nshells + (size_t)j] < thresh)
                continue;
            int la = shell_l[i] >= shell_l[j] ? shell_l[i] : shell_l[j];
            int lb = shell_l[i] >= shell_l[j] ? shell_l[j] : shell_l[i];
            int cls = la * (la + 1) / 2 + lb;
            counts[cls]++;
            total++;
        }
    }
    int nbins = 0;
    for (int c = 0; c < ncls; c++) {
        if (counts[c] > 0)
            nbins++;
    }
    gdft_gpu_shell_bin *bins =
        nbins > 0 ? (gdft_gpu_shell_bin *)calloc((size_t)nbins, sizeof(gdft_gpu_shell_bin)) : NULL;
    int32_t *pi = total > 0 ? (int32_t *)malloc((size_t)total * sizeof(int32_t)) : NULL;
    int32_t *pj = total > 0 ? (int32_t *)malloc((size_t)total * sizeof(int32_t)) : NULL;
    int64_t *cursor = (int64_t *)calloc((size_t)ncls, sizeof(int64_t));
    if ((nbins > 0 && !bins) || (total > 0 && (!pi || !pj)) || !cursor) {
        free(counts);
        free(bins);
        free(pi);
        free(pj);
        free(cursor);
        return GDFT_GPU_OOM;
    }
    int bi = 0;
    int64_t off = 0;
    for (int la = 0; la <= max_l; la++) {
        for (int lb = 0; lb <= la; lb++) {
            int cls = la * (la + 1) / 2 + lb;
            if (counts[cls] == 0)
                continue;
            bins[bi].la = la;
            bins[bi].lb = lb;
            bins[bi].offset = off;
            bins[bi].count = counts[cls];
            cursor[cls] = off;
            off += counts[cls];
            bi++;
        }
    }
    for (int i = 0; i < nshells; i++) {
        for (int j = 0; j <= i; j++) {
            if (pair_screen && pair_screen[(size_t)i * (size_t)nshells + (size_t)j] < thresh)
                continue;
            int si = shell_l[i] >= shell_l[j] ? i : j;
            int sj = shell_l[i] >= shell_l[j] ? j : i;
            int la = shell_l[si], lb = shell_l[sj];
            int cls = la * (la + 1) / 2 + lb;
            int64_t pos = cursor[cls]++;
            pi[pos] = (int32_t)si;
            pj[pos] = (int32_t)sj;
        }
    }
    free(counts);
    free(cursor);
    out_bins->nshells = nshells;
    out_bins->max_l = max_l;
    out_bins->nbins = nbins;
    out_bins->npairs = total;
    out_bins->bins = bins;
    out_bins->pair_i = pi;
    out_bins->pair_j = pj;
    return GDFT_GPU_OK;
}

void gdft_gpu_shell_bins_free(gdft_gpu_shell_bins *bins) {
    if (!bins)
        return;
    free(bins->bins);
    free(bins->pair_i);
    free(bins->pair_j);
    memset(bins, 0, sizeof(*bins));
}
