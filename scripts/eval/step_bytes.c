/* How many bytes of weights a writing step of 1 to 4 rows reads, by kind, and how long the step takes. The bytes divided by the speed of
   the memory are the least time a step can take with these weights. It counts what the kernels read of the matrices, not activations,
   attention keys, norms, convolutions, the second look at the best output tokens or drafts, so the real least time is a little longer.
     cc -std=gnu2x -O2 -I.lake/build/cuda scripts/eval/step_bytes.c -o step_bytes -ldl -lm -pthread
     ./step_bytes model.lmn5 ids.bin [GB/s]   # ids.bin: at least 3,000 tokens of ordinary text as int32; needs a quiet GPU */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "../../cuda/mistral5_cuda.h"

enum { SB_IDS = 3000, SB_PROMPT = 1500, SB_TIMED = 30, SB_COUNTED = 20, SB_LAYERS = 64, SB_KINDS = 6 };
static const char *const sb_kind[SB_KINDS] = {"4-bit dense", "8-bit dense", "BF16 dense", "experts, first product", "experts, second product", "screen of the output list"};

static LinferMistral5 *sb_r;
static __typeof__(((LinferMistral5 *)0)->cuLaunchKernel) sb_launch;
static double sb_bytes[SB_KINDS], sb_experts[SB_LAYERS], sb_pairs[SB_LAYERS];
static int sb_layer;
static float *sb_mid; /* activations between the two products: 4 rows x 10 experts x 4,096 */

static double sb_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }

/* The second product reads 768 bytes for every pair of activations with a value other than 0, and 768 of scales per 16 such pairs. */
static void sb_expert_layer(void **a, int slots) {
    int32_t act[LMN5_EXPERTS], off[LMN5_EXPERTS], cnt[LMN5_EXPERTS];
    LinferMistral5 *r = sb_r;
    if (sb_layer >= SB_LAYERS || r->cuMemcpyDtoH_v2(sb_mid, *(Dev *)a[2], (size_t)slots * LMN5_EXP_INTERM * 4) ||
        r->cuMemcpyDtoH_v2(act, *(Dev *)a[3], (size_t)slots * 4) || r->cuMemcpyDtoH_v2(off, *(Dev *)a[4], sizeof off) ||
        r->cuMemcpyDtoH_v2(cnt, *(Dev *)a[5], sizeof cnt)) { fprintf(stderr, "cannot read the experts in use\n"); exit(1); }
    for (int i = 0; i < slots; ++i) {
        const int e = act[i];
        if (e < 0 || cnt[e] < 1) continue;
        int pairs = 0, groups = 0;
        for (int g = 0; g < LMN5_EXP_INTERM / 32; ++g) {
            int found = 0;
            for (int p = 0; p < 16; ++p) {
                int used = 0;
                for (int m = 0; m < cnt[e]; ++m) {
                    const float *x = sb_mid + (size_t)(off[e] + m) * LMN5_EXP_INTERM + (g * 16 + p) * 2;
                    used |= x[0] != 0.f || x[1] != 0.f;
                }
                found += used;
            }
            pairs += found;
            groups += found > 0;
        }
        sb_bytes[3] += (double)LMN5_EXP_INTERM * LMN5_LATENT * 17 / 32;
        sb_bytes[4] += (double)(pairs + groups) * LMN5_LATENT;
        sb_experts[sb_layer] += 1;
        sb_pairs[sb_layer] += pairs / (LMN5_EXP_INTERM / 2.);
    }
    ++sb_layer;
}

static int sb_count(void *k, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned mem, void *stream, void **a, void **extra) {
    LinferMistral5 *r = sb_r;
    const int e = sb_launch(k, gx, gy, gz, bx, by, bz, mem, stream, a, extra);
#define SB_IS(name) (k == r->k[M5K_##name])
#define SB_INT(i) ((double)*(const int32_t *)a[i])
    if (e) return e;
    if (SB_IS(gemv_mxfp4) || SB_IS(gemm_mxfp4_m8) || SB_IS(gemm_mxfp4_m8_small)) sb_bytes[0] += SB_INT(5) * SB_INT(6) * 17 / 32;
    else if (SB_IS(gemv_mxfp8)) sb_bytes[1] += SB_INT(5) * SB_INT(6) * 33 / 32;
    else if (SB_IS(linear_bf16)) sb_bytes[2] += SB_INT(3) * SB_INT(4) * 2;
    else if (SB_IS(q2_screen)) sb_bytes[5] += (double)LMN5_VOCAB * LMN5_HIDDEN * 5 / 16; /* 2 bits and a pair of 16-bit numbers per 64 */
    else if (SB_IS(moe_w2_sparse)) {
        if (r->cuStreamSynchronize(stream)) return 1;
        sb_expert_layer(a, (int)gy);
    }
    return 0;
}

int main(int argc, char **argv) {
    static int32_t ids[SB_IDS];
    int32_t next[M5_STEP];
    FILE *in = argc > 2 ? fopen(argv[2], "rb") : NULL;
    const double speed = argc > 3 ? atof(argv[3]) : 225.;
    if (!in || fread(ids, 4, SB_IDS, in) != SB_IDS || !(speed > 0)) { fprintf(stderr, "usage: step_bytes model.lmn5 ids.bin [GB/s]\n"); return 2; }
    fclose(in);
    if (linfer_m5_open(&sb_r, argv[1])) { fprintf(stderr, "%s\n", sb_r ? sb_r->err : "cannot open the model"); return 1; }
    LinferMistral5 *r = sb_r;
    r->fresh = 1;
    sb_mid = malloc((size_t)4 * LMN5_TOPK * LMN5_EXP_INTERM * 4);
    if (!sb_mid) return 1;
    for (int rows = 1; rows <= 4; ++rows) {
        int at = SB_PROMPT;
        double best = 1e30, all = 0;
        if (linfer_m5_prefill(r, ids, SB_PROMPT, 0, 0, next)) goto failed;
        for (int i = 0; i < SB_TIMED; ++i, at += rows) {
            const double t = sb_ms();
            if (linfer_m5_verify(r, ids + at, rows, next, NULL)) goto failed;
            const double d = sb_ms() - t;
            if (linfer_m5_accept(r, rows)) goto failed;
            if (i > 4 && d < best) best = d; /* the first steps record the graph */
        }
        /* hide the recorded graphs and leave no room for new ones: every kernel is then launched by itself and can be counted */
        const int graphs = r->ngraphs, room = (int)(sizeof r->graphs / sizeof *r->graphs);
        for (int i = 0; i < room; ++i) r->graphs[i].kind = i < graphs ? ~r->graphs[i].kind : -1000;
        r->ngraphs = room;
        memset(sb_bytes, 0, sizeof sb_bytes); memset(sb_experts, 0, sizeof sb_experts); memset(sb_pairs, 0, sizeof sb_pairs);
        sb_launch = r->cuLaunchKernel;
        r->cuLaunchKernel = sb_count;
        for (int i = 0; i < SB_COUNTED; ++i, at += rows) {
            sb_layer = 0;
            if (linfer_m5_verify(r, ids + at, rows, next, NULL) || linfer_m5_accept(r, rows)) goto failed;
        }
        r->cuLaunchKernel = sb_launch;
        for (int i = 0; i < graphs; ++i) r->graphs[i].kind = ~r->graphs[i].kind;
        r->ngraphs = graphs;
        printf("%d row%s: %.2f ms\n", rows, rows > 1 ? "s" : "", best);
        for (int i = 0; i < SB_KINDS; ++i) { printf("  %-26s %6.0f MB\n", sb_kind[i], sb_bytes[i] / SB_COUNTED / 1e6); all += sb_bytes[i] / SB_COUNTED; }
        printf("  together %.0f MB, %.2f ms at %.0f GB/s = %.0f%% of the step\n", all / 1e6, all / speed / 1e6, speed, all / speed / 1e4 / best);
        printf("  experts used per layer (pairs read):");
        for (int i = 0; i < sb_layer; ++i) printf(" %.1f (%.0f%%)", sb_experts[i] / SB_COUNTED, 100 * sb_pairs[i] / sb_experts[i]);
        puts("");
    }
    fflush(stdout);
    _exit(0); /* the driver frees the memory faster */
failed:
    fprintf(stderr, "%s\n", r->err);
    return 1;
}
