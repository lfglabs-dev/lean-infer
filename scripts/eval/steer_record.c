/* Records the residual updates of a Mistral 5 pack, the input of steer_fit.py: for the last token of every prompt, what each
   mixer (0) and feed-forward layer (1) of the 40 blocks adds to the stream, float32 [prompts, 40, 2, 3072], zero where a block has no
   such layer. Steering is off. It copies what the engine's own prefill hands to its write kernel, so it holds no second copy of the
   model. Input: one prompt per line, as token ids. Prompts and token ids are never printed, and the output file is private.
     cc -std=gnu2x -O2 -I.lake/build/cuda scripts/eval/steer_record.c -o steer_record -ldl -lm -pthread
     ./steer_record model.lmn5 prompts.ids updates.f32       # loads the whole model */
#include <stdint.h>
#include <sys/stat.h>
#include "../../cuda/share.h"
#include "../../cuda/mistral5_cuda.h"

enum { SR_H = LMN5_HIDDEN, SR_LAYERS = LMN5_NUM_BLOCKS * 2 };
static struct { LinferMistral5 *r; __typeof__(((LinferMistral5 *)0)->cuLaunchKernel) launch; float out[SR_LAYERS][SR_H], extra[SR_H]; int seen, failed; } sr;

static int sr_launch(void *k, unsigned a, unsigned b, unsigned c, unsigned d, unsigned e, unsigned f, unsigned g, void *s, void **v, void **x) {
    LinferMistral5 *r = sr.r;
    if (k == r->k[M5K_wide_write_read] && *(int32_t *)v[17]) { /* a write: update, extra update, .., direction, strengths, .., rows */
        const int half = *(int32_t *)v[17] & 2; /* the update holds BF16, the extra one never */
        const Dev up = *(Dev *)v[1], extra = *(Dev *)v[2], last = (Dev)(*(int32_t *)v[18] - 1) * SR_H * 4;
        uint16_t part[SR_H];
        const uint64_t layer = (*(Dev *)v[5] - r->G - r->hdr.off_refusal_dirs) / (SR_H * 4);
        if (layer >= SR_LAYERS || r->cuStreamSynchronize(s) || (half ? r->cuMemcpyDtoH_v2(part, up + last / 2, sizeof part) : r->cuMemcpyDtoH_v2(sr.out[layer], up + last, SR_H * 4)) ||
            (extra && r->cuMemcpyDtoH_v2(sr.extra, extra + last, SR_H * 4))) sr.failed = 1;
        else for (int i = 0; i < SR_H; ++i) {
            if (half) { const uint32_t u = (uint32_t)part[i] << 16; memcpy(&sr.out[layer][i], &u, 4); }
            if (extra) sr.out[layer][i] += sr.extra[i];
        }
        ++sr.seen;
    }
    return sr.launch(k, a, b, c, d, e, f, g, s, v, x);
}

/* The updates at the last of `n` tokens, in sr.out. A long prompt runs in chunks; the last one stays. */
static int sr_record(LinferMistral5 *r, const int32_t *tok, int n) {
    int32_t next;
    sr.r = r; sr.launch = r->cuLaunchKernel; sr.seen = sr.failed = 0;
    memset(sr.out, 0, sizeof sr.out);
    r->cuLaunchKernel = sr_launch;
    const int fresh = r->fresh;
    r->fresh = 1; /* a prompt that begins like an earlier one must run as well */
    const int rc = linfer_m5_prefill(r, tok, n, 0, 0u, &next);
    r->fresh = fresh;
    r->cuLaunchKernel = sr.launch;
    return rc ? rc : sr.failed || !sr.seen ? EIO : 0;
}

/* Token ids of one line; -1 if it holds anything else or more than `room`. */
static int sr_line(const char *p, int32_t *tok, int room) {
    for (int n = 0;;) {
        while (*p == ' ' || *p == '\n') ++p;
        if (!*p) return n;
        if (*p < '0' || *p > '9') return -1;
        char *end; errno = 0;
        const long v = strtol(p, &end, 10);
        if ((*end && *end != ' ' && *end != '\n') || errno || v >= LMN5_VOCAB || n == room) return -1;
        tok[n++] = (int32_t)v; p = end;
    }
}

/* One record per line of `in`. Returns the number of prompts, or -1 after a message. */
static int sr_all(LinferMistral5 *r, FILE *in, FILE *out) {
    enum { ROOM = 1 << 15 };
    static int32_t tok[ROOM];
    char *line = NULL; size_t cap = 0;
    int prompts = 0;
    for (ssize_t got; (got = getline(&line, &cap, in)) > 0; ++prompts) {
        const int n = strlen(line) == (size_t)got ? sr_line(line, tok, ROOM) : -1;
        if (n < 1) { fprintf(stderr, "line %d is not a list of token ids\n", prompts + 1); goto bad; }
        const int rc = sr_record(r, tok, n);
        if (rc) { fprintf(stderr, "prompt %d failed (%d)\n", prompts + 1, rc); goto bad; }
        if (fwrite(sr.out, sizeof sr.out, 1, out) != 1) { perror("writing"); goto bad; }
    }
    if (!feof(in) || ferror(in) || fflush(out)) { perror("reading or writing"); goto bad; }
    free(line);
    return prompts;
bad:
    free(line);
    return -1;
}

#ifndef STEER_RECORD_TEST
int main(int c, char **v) {
    if (c != 4) { fprintf(stderr, "usage: %s model.lmn5 prompts.ids updates.f32\n", v[0]); return 2; }
    umask(077);
    FILE *in = fopen(v[2], "r"), *out = in ? fopen(v[3], "wbx") : NULL;
    if (!out) { perror(in ? v[3] : v[2]); return 1; }
    LinferMistral5 *r = NULL;
    const int rc = linfer_m5_open(&r, v[1]);
    if (rc || !r) fprintf(stderr, "the model does not open (%d)\n", rc);
    int prompts = rc || !r ? -1 : sr_all(r, in, out);
    if (fclose(out) && prompts >= 0) { perror(v[3]); prompts = -1; }
    if (prompts < 0) { remove(v[3]); return 1; } /* no half-written records */
    printf("%d prompts\n", prompts);
    return 0;
}
#endif
