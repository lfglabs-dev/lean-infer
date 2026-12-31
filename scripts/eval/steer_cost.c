/* What activation steering costs in time: the same work at strength 0 (the kernel skips it), at 1e-30 (all of the arithmetic, too small
   to change a value) and at 1, taking turns. Prints for each kind of step the median and the mean change against strength 0 with its
   95% interval over the rounds. Strength 1 also changes the activations and with them the experts that are used, so 1e-30 isolates
   the arithmetic. Chats up to 2,048 tokens replay a recorded CUDA graph, longer ones launch each kernel: both are timed.
     cc -std=gnu2x -O2 -I.lake/build/cuda scripts/eval/steer_cost.c -o steer_cost -ldl -lm -pthread
     ./steer_cost model.lmn5       # loads the whole model; needs a quiet GPU */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "../../cuda/mistral5_cuda.h"

enum { SC_READS = 12, SC_STEPS = 120, SC_PROMPT = 2048, SC_KINDS = 7, SC_SHORT = 2048 };

static double sc_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }
static int sc_cmp(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double sc_median(const double *v, int n) {
    double w[SC_STEPS];
    memcpy(w, v, n * sizeof *v);
    qsort(w, n, sizeof *w, sc_cmp);
    return n % 2 ? w[n / 2] : (w[n / 2 - 1] + w[n / 2]) / 2;
}

int main(int argc, char **argv) {
    static const float strength[3] = {0.f, 1e-30f, 1.f};
    static const char *const kind[SC_KINDS] = {"reading 2048", "long, 1 row", "long, 2 rows", "long, 4 rows", "short, 1 row", "short, 2 rows", "short, 4 rows"};
    static const int rows[SC_KINDS] = {0, 1, 2, 4, 1, 2, 4};
    static double ms[SC_KINDS][3][SC_STEPS];
    static int32_t tok[SC_PROMPT];
    int32_t next[8], first[3] = {0};
    LinferMistral5 *r;
    if (argc != 2) { fprintf(stderr, "usage: %s model.lmn5\n", argv[0]); return 2; }
    if (linfer_m5_open(&r, argv[1])) { fprintf(stderr, "%s\n", r ? r->err : "no memory"); return 1; }
    r->fresh = 1; /* read every prompt in full, also a repeated one */
    srand(1);
    for (int i = 0; i < SC_PROMPT; ++i) tok[i] = 1000 + rand() % 60000;
    for (int w = 0; w < SC_KINDS; ++w) {
        const int rounds = w ? SC_STEPS : SC_READS;
        for (int k = -1; k < rounds; ++k) { /* round -1 warms up; the order rotates and turns around */
            if (w > 3 && r->len + 6 * rows[w] > SC_SHORT && linfer_m5_prefill(r, tok, 64, 0, 0, next)) goto fail;
            for (int j = 0; j < 3; ++j) {
                const int a = ((k & 1 ? 2 - j : j) + (k + 1) / 2) % 3;
                uint32_t bits;
                double t = 0;
                memcpy(&bits, strength + a, 4);
                if (!w) {
                    t = sc_ms();
                    if (linfer_m5_prefill(r, tok, SC_PROMPT, 0, bits, next)) goto fail;
                    first[a] = next[0];
                } else {
                    r->alpha = strength[a]; /* the first of the two steps also sends the new strength to the GPU: not timed */
                    for (int i = 0; i < 2; ++i) {
                        t = sc_ms();
                        if (linfer_m5_verify(r, tok + (k + 1) * 4, rows[w], next, NULL) || linfer_m5_accept(r, rows[w])) goto fail;
                    }
                }
                if (k >= 0) ms[w][a][k] = sc_ms() - t;
            }
        }
        for (int a = 1; a < 3; ++a) {
            double d[SC_STEPS], mean = 0, var = 0;
            for (int k = 0; k < rounds; ++k) mean += (d[k] = 100 * (ms[w][a][k] / ms[w][0][k] - 1)) / rounds;
            for (int k = 0; k < rounds; ++k) var += (d[k] - mean) * (d[k] - mean) / (rounds - 1);
            const double half = (w ? 1.980 : 2.201) * sqrt(var / rounds); /* Student's t, 119 or 11 degrees of freedom */
            printf("%-13s  strength %-5g  %8.3f ms against %8.3f  %+.2f%% [%+.2f, %+.2f]\n", kind[w], strength[a],
                   sc_median(ms[w][a], rounds), sc_median(ms[w][0], rounds), mean, mean - half, mean + half);
        }
    }
    printf("same first token at 0 and 1e-30: %s\n", first[0] == first[1] ? "yes" : "no");
    fflush(stdout);
    _exit(0);
fail:
    fprintf(stderr, "%s\n", r->err);
    fflush(stderr);
    _exit(1);
}
