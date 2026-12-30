/* Steering strength of parallel Mistral 5 chats. Without arguments: the real host code over a stub driver, no GPU; every row of
   every step must carry the strength its own chat was opened with. With `gpu`: rows of mixed strength through the write kernel
   against one row at a time, and strength 0 against no steering at all, bit for bit. */
#include <stdint.h>
#include "../cuda/share.h"
#include "../cuda/mistral5_cuda.h"
#define STEER_RECORD_TEST
#include "../scripts/eval/steer_record.c"

static LinferMistral5 *r;
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s [%s]\n", __FILE__, __LINE__, #x, r ? r->err : ""); exit(1); } } while (0)
static uint32_t bits(float a) { uint32_t b; memcpy(&b, &a, 4); return b; }

static float device[M5_CHUNK], want[M5_CHUNK]; /* what the kernels read, and what they must read */
static int rows, launches, inner;
static void same(int M) { CHECK(M == rows); for (int m = 0; m < M; ++m) CHECK(device[m] == want[m]); ++launches; }
static void expect(int M, float a) { rows = M; for (int m = 0; m < M; ++m) want[m] = a; }
#define X(name, args) static int ok_##name args { return 0; }
RDRIVER(X)
#undef X
static int ok_event(void *a, void *b) { (void)a; (void)b; return 0; }
static int ok_wait(void *a, void *b, unsigned c) { (void)a; (void)b; (void)c; return 0; }
static int broken, idle;
static int upload(Dev to, const void *from, size_t n, void *s) {
    (void)s;
    if (broken && to == r->d_alpha) return 1;
    if (to >= r->d_alpha && to < r->d_alpha + sizeof device) memcpy((char *)device + (to - r->d_alpha), from, n);
    return 0;
}
static int launch(void *k, unsigned a, unsigned b, unsigned c, unsigned d, unsigned e, unsigned f, unsigned g, void *s, void **args, void **x) {
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)s; (void)x;
    if (k == r->k[M5K_wide_write_read] && *(int32_t *)args[17]) { CHECK(*(Dev *)args[6] == r->d_alpha); same(*(int32_t *)args[18]); }
    idle = 0;
    return 0;
}
static int any(void *k, unsigned a, unsigned b, unsigned c, unsigned d, unsigned e, unsigned f, unsigned g, void *s, void **args, void **x) {
    (void)k; (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)s; (void)args; (void)x; idle = 0; return 0;
}
static int replay(void *exec, void *s) { /* a captured step reads the strengths of this launch; drafting has none */
    (void)s; const int kind = r->graphs[(char *)exec - (char *)r].kind;
    if (kind == M5_G_VERIFY || kind == M5_G_PAR) same(rows);
    return 0;
}
static int instantiate(void **exec, void *g, unsigned f) { (void)g; (void)f; *exec = (char *)r + r->ngraphs; return 0; }

/* One shared step. `width` drafts are kept because the stub reports probability 0.9. */
static void step(int n, const int *slot, const float *alpha, int width) {
    RAsk a[M5_CHATS] = { 0 };
    rows = 0;
    for (int i = 0; i < n; ++i) {
        a[i] = (RAsk){ .slot = slot[i], .width = width, .tok = { 7 } };
        const int w = r->chat[slot[i]].hid ? width : 1;
        for (int k = 0; k < w; ++k) want[rows++] = alpha[i];
    }
    const int before = launches;
    CHECK(!linfer_m5_shared(r, n, a) && launches > before);
    for (int i = 0; i < n; ++i) CHECK(!linfer_m5_keep(r, slot[i], 1 + i % a[i].n));
}
static float opened, waiting;
static void between(void *arg) { (void)arg; const int M = rows; step(1, (int[]){ 0 }, &waiting, 3); expect(M, opened); ++inner; }

/* steer_record.c: the last row of the last chunk, shared plus routed update, at the place of its layer. Device memory reads as
   f(address, number of the write), because the layers share their buffers, and only while no kernel is running. */
static int wait_idle(void *s) { (void)s; idle = 1; return 0; }
static float at(Dev a, int write) { return (float)((a / 4 + (Dev)write * 7919) % 1000003); }
static int download(void *to, Dev from, size_t n) { CHECK(idle); for (size_t i = 0; i < n / 4; ++i) ((float *)to)[i] = at(from + i * 4, sr.seen); return broken; }
static void recorder(const int32_t *prompt) {
    int32_t t[4];
    CHECK(sr_line("5 6 7\n", t, 4) == 3 && t[2] == 7 && sr_line("\n", t, 4) == 0 && sr_line("1 2 3 4 5", t, 4) == -1);
    CHECK(sr_line("5 x", t, 4) == -1 && sr_line("5,6", t, 4) == -1 && sr_line("-1", t, 4) == -1 && sr_line("99999999", t, 4) == -1);
    CHECK(sr_line("-0", t, 4) == -1 && sr_line("+5", t, 4) == -1 && sr_line("\t5", t, 4) == -1 && sr_line("99999999999999999999", t, 4) == -1);
    r->cuMemcpyDtoH_v2 = download; r->cuStreamSynchronize = wait_idle; r->hdr.off_refusal_dirs = 1 << 20;
    r->d_mix_out = 3ull << 41; r->d_shared_out = 5ull << 41; r->d_routed_out = 7ull << 41;
    for (int b = 0; b < LMN5_NUM_BLOCKS; ++b) r->blks[b].ffn_kind = b % 3 == 0 ? LMN5_FFN_NONE : b % 3 == 1 ? LMN5_FFN_DENSE : LMN5_FFN_LATENT_MOE;
    for (int k = 0; k < 2; ++k) {
        const int n = k ? M5_CHUNK + 5 : 9; const Dev last = (k ? 4 : 8) * LMN5_HIDDEN * 4ull;
        __typeof__(r->cuLaunchKernel) before = r->cuLaunchKernel;
        expect(k ? M5_CHUNK : n, 0.f);
        if (k) r->cuLaunchKernel = any; /* chunks of two sizes */
        CHECK(!sr_record(r, prompt, n) && r->cuLaunchKernel != sr_launch);
        r->cuLaunchKernel = before;
        for (int b = 0, w = k * sr.seen / 2; b < LMN5_NUM_BLOCKS; ++b, ++w) { /* w: writes before this one, in both chunks */
            for (int i = 0; i < LMN5_HIDDEN; ++i) CHECK(sr.out[b * 2][i] == at(r->d_mix_out + last + i * 4, w));
            if (b % 3) ++w;
            for (int i = 0; i < LMN5_HIDDEN; ++i)
                CHECK(sr.out[b * 2 + 1][i] == (b % 3 ? at(r->d_shared_out + last + i * 4, w) : 0.f) + (b % 3 == 2 ? at(r->d_routed_out + last + i * 4, w) : 0.f));
        }
    }
    broken = 1; expect(9, 0.f); CHECK(sr_record(r, prompt, 9) == EIO && r->cuLaunchKernel != sr_launch); broken = 0;
    const struct { const char *text; size_t n; int want; } file[] = { { "1 2 3 4 5 6 7 8 9\n9 8 7 6 5 4 3 2 1\n", 36, 2 }, { "1 2 3 4 5 6 7 8 9\n\n", 19, -1 }, { "1 2\0bad\n", 8, -1 }, { "", 0, 0 } };
    for (int k = 0; k < 4; ++k) {
        FILE *in = tmpfile(), *out = tmpfile(); CHECK(in && out && fwrite(file[k].text, 1, file[k].n, in) == file[k].n); rewind(in);
        CHECK(sr_all(r, in, out) == file[k].want && (file[k].want < 0 || ftell(out) == file[k].want * (long)sizeof sr.out)); fclose(in); fclose(out);
    }
    memset(r->blks, 0, sizeof r->blks);
}

static int host(void) {
    enum { MAXPOS = 3 * M5_CHUNK };
    r = calloc(1, sizeof *r); CHECK(r);
#define X(name, args) r->name = ok_##name;
    RDRIVER(X)
#undef X
    r->cuEventRecord = ok_event; r->cuStreamWaitEvent = ok_wait;
    r->cuMemcpyHtoDAsync_v2 = upload; r->cuLaunchKernel = launch; r->cuGraphLaunch = replay; r->cuGraphInstantiateWithFlags = instantiate;
    for (int i = 0; i < M5K_COUNT; ++i) r->k[i] = (char *)r + i + 1;
    r->G = 1ull << 40; r->d_alpha = 1ull << 41; r->d_streams = 1ull << 42; r->maxpos = MAXPOS; r->chats = 8; r->num_slots_alloc = 9; r->par_cn_width = 4;
    r->score_rows_cap = 64;
    r->hist = calloc(MAXPOS + M5_STEP, 4); r->h_tok = calloc(M5_CHUNK, 4); r->h_pos = calloc(M5_CHUNK, sizeof *r->h_pos);
    r->h_out_tok = calloc(M5_CHUNK, 4); r->h_alpha = calloc(M5_CHUNK, 4); r->h_out_prob = malloc(M5_CHUNK * 4); int32_t *prompt = calloc(MAXPOS, 4), next[M5_STEP];
    CHECK(r->hist && r->h_tok && r->h_pos && r->h_out_tok && r->h_alpha && r->h_out_prob && prompt);
    for (int i = 0; i < M5_CHUNK; ++i) r->h_out_prob[i] = 0.9f;

    /* strengths outside [0, 1] never reach the kernel */
    const float in[] = { 0.f, -0.f, 0.25f, 1.f, 1.5f, -3.f, INFINITY, -INFINITY, NAN }, out[] = { 0.f, 0.f, 0.25f, 1.f, 1.f, 0.f, 1.f, 0.f, 0.f };
    for (size_t i = 0; i < sizeof in / 4; ++i) CHECK(m5_alpha(bits(in[i])) == out[i]);

    /* eight chats of different strengths, opened one after the other while the earlier ones keep stepping */
    const float alpha[8] = { 0.f, 1.f, 0.f, 0.5f, 1.f, 0.f, 0.25f, 1.f };
    int slot[8];
    for (int c = 0; c < 8; ++c) {
        slot[c] = c; expect(100 + c, alpha[c]);
        CHECK(!linfer_m5_prefill(r, prompt, 100 + c, 1, bits(alpha[c]), next));
        expect(2, alpha[c]); CHECK(!linfer_m5_verify(r, prompt, 2, next, NULL) && !linfer_m5_accept(r, 2));
        r->mtpos = r->hpos;
        CHECK(!linfer_m5_move(r, c));
        for (int k = 0; k < 6; ++k) step(c + 1, slot, alpha, 1 + k % 3);
        const int back[2] = { c, 0 }; const float ab[2] = { alpha[c], alpha[0] }; /* another order, fewer chats */
        step(c ? 2 : 1, back, ab, 2);
    }
    /* a chat steps between the chunks of another prompt, whose later chunks must keep their own strength */
    r->between = between;
    for (int k = 0; k < 2; ++k) {
        CHECK(!linfer_m5_drop(r, 0));
        waiting = (float)k; expect(50, waiting); CHECK(!linfer_m5_prefill(r, prompt, 50, 1, bits(waiting), next) && !linfer_m5_move(r, 0));
        opened = 1.f - waiting; expect(M5_CHUNK, opened);
        CHECK(!linfer_m5_prefill(r, prompt, 2 * M5_CHUNK, 1, bits(opened), next));
        CHECK(!linfer_m5_drop(r, 1) && !linfer_m5_move(r, 1));
        step(2, (int[]){ 0, 1 }, (float[]){ waiting, opened }, 3);
    }
    CHECK(inner == 2);
    /* an image prompt with sampled decoding, while a chat of the other strength steps */
    for (int k = 0; k < 2; ++k) {
        static float logits[LMN5_VOCAB]; opened = 1.f - k; waiting = 0.f;
        CHECK(!linfer_m5_drop(r, 0)); expect(9, waiting); CHECK(!linfer_m5_prefill(r, prompt, 9, 0, bits(waiting), next) && !linfer_m5_move(r, 0));
        expect(M5_CHUNK, opened); r->between = k ? NULL : between;
        CHECK(!linfer_m5_prefill_ext(r, prompt, 2 * M5_CHUNK, 1ull << 43, prompt, 0, bits(opened), next));
        for (int i = 0; i < 3; ++i) {
            step(1, (int[]){ 0 }, &waiting, 1); expect(1, opened);
            CHECK(!linfer_m5_verify(r, prompt, 1, next, logits) && !linfer_m5_accept(r, 1));
        }
    }
    r->between = NULL; recorder(prompt);
    /* a failed upload ends the session: no step runs with strengths the kernels did not get, neither a fresh nor a captured one */
    waiting = 0.f; expect(1, 1.f); CHECK(!linfer_m5_prefill(r, prompt, 1, 0, bits(1.f), next));
    expect(2, 1.f); for (int i = 0; i < 2; ++i) CHECK(!linfer_m5_verify(r, prompt, 2, next, NULL) && !linfer_m5_accept(r, 2)); /* captured */
    step(1, (int[]){ 0 }, &waiting, 1); step(1, (int[]){ 0 }, &waiting, 1);
    const int before = launches;
    for (int k = 0; k < 3; ++k) {
        RAsk a = { .slot = 0, .width = 1, .tok = { 7 } };
        const float now = device[0]; r->chat[0].alpha = r->alpha = 0.75f; broken = 1; expect(-1, 0.f); /* any launch fails the test */
        CHECK((k == 0 ? linfer_m5_prefill(r, prompt, 5, 0, bits(0.75f), next) : k == 1 ? linfer_m5_verify(r, prompt, 2, next, NULL) : linfer_m5_shared(r, 1, &a)) == EIO);
        broken = 0; CHECK(linfer_m5_prefill(r, prompt, 5, 0, bits(0.75f), next) == EIO && launches == before && device[0] == now);
        r->err[0] = 0; r->verified = 0; r->chat[0].open = 0; for (int m = 0; m < M5_CHUNK; ++m) r->h_alpha[m] = device[m]; /* only for the next case */
    }
    printf("%d launches and replays, every row with the strength of its own chat\n", launches);
    return 0;
}

static uint64_t state = 88172645463325252ull;
static float rnd(void) { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return (float)((int)(state >> 40) - (1 << 23)) / (1 << 23); }
static Dev room(size_t n) { Dev d = m5_alloc(r, n); CHECK(!r->err[0]); return d; }
static Dev fill(size_t n) { float *h = malloc(n * 4); CHECK(h); for (size_t i = 0; i < n; ++i) h[i] = rnd(); Dev d = room(n * 4); CHECK(!r->cuMemcpyHtoD_v2(d, h, n * 4)); free(h); return d; }
static void unit(Dev d) { float h[LMN5_HIDDEN], s = 0; CHECK(!r->cuMemcpyDtoH_v2(h, d, sizeof h)); for (int i = 0; i < LMN5_HIDDEN; ++i) s += h[i] * h[i]; s = sqrtf(s); for (int i = 0; i < LMN5_HIDDEN; ++i) h[i] /= s; CHECK(!r->cuMemcpyHtoD_v2(d, h, sizeof h)); }

static int gpu(void) {
    enum { H = LMN5_HIDDEN, ROWS = 24, S = 3 * H * 4, Q = H + H / 32 };
    int dev; r = calloc(1, sizeof *r); CHECK(r && (r->lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL)));
#define X(name, args) CHECK(*(void **)&r->name = dlsym(r->lib, #name));
    RDRIVER(X)
#undef X
    CHECK(!r->cuInit(0) && !r->cuDeviceGet(&dev, 0) && !r->cuCtxCreate_v2(&r->ctx, 0, dev) && !r->cuModuleLoadData(&r->mod, linfer_mistral5_ptx));
    CHECK(!r->cuModuleGetFunction(&r->k[M5K_wide_write_read], r->mod, "k_m5_wide_write_read") && !r->cuStreamCreate(&r->s, 0));
    Dev base = fill(ROWS * 3 * H), up = fill(ROWS * H), extra = fill(ROWS * H), w = fill(3), ret = fill(3), rd = fill(3), nw = fill(H), u = fill(H), zero = 0;
    unit(u);
    float a[ROWS]; for (int m = 0; m < ROWS; ++m) a[m] = (float)(m % 3) / 2; /* 0, 0.5 and 1 side by side */
    Dev al = room(sizeof a), one = room(4), st[3], f[3], q[3]; CHECK(!r->cuMemcpyHtoD_v2(al, a, sizeof a));
    for (int i = 0; i < 3; ++i) { st[i] = room(ROWS * S); f[i] = room(ROWS * H * 4); q[i] = room(ROWS * Q); CHECK(!r->cuMemcpyDtoDAsync_v2(st[i], base, ROWS * S, r->s)); }
#define P(x) &(Dev){ x }
#define GO(i, m, n, dir, str) do { m5_launch(r, r->s, M5K_wide_write_read, n, 1, 256, (void *[]){ P(st[i] + (m) * (uint64_t)S), P(up + (m) * 4ull * H), P(extra + (m) * 4ull * H), &w, &ret, P(dir), P(str), \
        &rd, &nw, P(f[i] + (m) * 4ull * H), P(q[i] + (m) * (uint64_t)H), P(q[i] + (uint64_t)ROWS * H + (m) * (uint64_t)(H / 32)), &zero, &zero, &zero, &zero, &zero, &(int32_t){ 1 }, &(int32_t){ n } }); \
        CHECK(!r->err[0] && !r->cuStreamSynchronize(r->s)); } while (0)
    GO(0, 0, ROWS, u, al);
    for (int m = 0; m < ROWS; ++m) { CHECK(!r->cuMemcpyHtoD_v2(one, a + m, 4)); GO(1, m, 1, u, one); GO(2, m, 1, zero, one); }
    static uint8_t h[3][ROWS * (S + H * 4 + Q)];
    for (int i = 0; i < 3; ++i) CHECK(!r->cuMemcpyDtoH_v2(h[i], st[i], ROWS * S) && !r->cuMemcpyDtoH_v2(h[i] + ROWS * S, f[i], ROWS * H * 4) && !r->cuMemcpyDtoH_v2(h[i] + ROWS * (S + H * 4), q[i], ROWS * Q));
    CHECK(!memcmp(h[0], h[1], sizeof h[0]));
    for (int m = 0; m < ROWS; ++m) {
        const int s = memcmp(h[0] + m * S, h[2] + m * S, S), o = memcmp(h[0] + ROWS * S + m * H * 4, h[2] + ROWS * S + m * H * 4, H * 4);
        CHECK(a[m] == 0.f ? !s && !o : s && o);
    }
    puts("rows of mixed strength equal single rows, strength 0 equals no steering");
    return 0;
}

int main(int c, char **v) { return c > 1 && !strcmp(v[1], "gpu") ? gpu() : host(); }
