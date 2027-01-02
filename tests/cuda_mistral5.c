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
/* copies read their source late: at the next wait it must still hold what it held when the copy was asked for */
static struct { const uint8_t *from; uint8_t *was; size_t n; } copy[64];
static int copies;
static int agreed[2]; /* reads of 32-bit and of BF16 results */
static int clearing; /* a clear without a stream runs on the default stream, for which the engine's own streams do not wait */
static int clear(Dev d, unsigned char v, size_t n) { (void)d; (void)v; (void)n; clearing = 1; return 0; }
static int settle(void *s) {
    if (!s) { clearing = 0; return 0; } /* does not wait for the engine's own streams */
    for (int i = 0; i < copies; ++i) { CHECK(!memcmp(copy[i].from, copy[i].was, copy[i].n)); free(copy[i].was); }
    copies = 0; return 0;
}
static int upload(Dev to, const void *from, size_t n, void *s) {
    (void)s;
    if (broken && to == r->d_alpha) return 1;
    CHECK(copies < 64 && (copy[copies].was = malloc(n))); memcpy(copy[copies].was, from, n); copy[copies].from = from; copy[copies++].n = n;
    if (to >= r->d_alpha && to < r->d_alpha + sizeof device) memcpy((char *)device + (to - r->d_alpha), from, n);
    return 0;
}
/* every kernel must read a result in the form, BF16 or 32 bits, in which the last one wrote it */
static void forms(void *k, void **args) {
    static struct { Dev at; int half, set; } last[4];
    const Dev buffer[4] = { r->d_qkvg, r->d_ffn_mid, r->d_mix_out, r->d_shared_out };
    for (int i = 0; i < 4; ++i) if (last[i].at != buffer[i]) { last[i].at = buffer[i]; last[i].set = 0; }
    const struct { int kernel, result, half; } write[] = { { M5K_gemv_mxfp8, 4, 0 }, { M5K_gemm_mxfp8_tc, 4, 8 }, { M5K_gemv_mxfp4, 4, 0 }, { M5K_gemm_mxfp4_m8, 4, 0 }, { M5K_gemm_mxfp4_m8_small, 4, 0 },
        { M5K_gemm_mxfp4_m16, 4, 0 }, { M5K_gemm_mxfp4_tc, 4, 8 }, { M5K_gdp_rec_prefill, 6, 0 } },
        read[] = { { M5K_clamped_relu2_q, 0, 5 }, { M5K_gdp_conv_prefill, 0, 9 }, { M5K_gdp_conv_state, 0, 4 }, { M5K_gdp_gate_q, 1, 6 }, { M5K_gdp_gate_q, 0, 0 }, { M5K_gdp_conv, 0, 0 }, { M5K_gdp_recurrence, 1, 0 },
        { M5K_dsa_cache_write, 0, 0 }, { M5K_dsa_mqa, 0, 0 }, { M5K_dsa_mqa_batch, 0, 0 } };
    for (size_t j = 0; j < sizeof write / sizeof *write; ++j) if (k == r->k[write[j].kernel])
        for (int i = 0; i < 4; ++i) if (*(Dev *)args[write[j].result] == buffer[i]) { last[i].half = write[j].half ? *(int32_t *)args[write[j].half] : 0; last[i].set = 1; }
    for (size_t j = 0; j < sizeof read / sizeof *read; ++j) if (k == r->k[read[j].kernel])
        for (int i = 0; i < 4; ++i) if (*(Dev *)args[read[j].result] == buffer[i]) { CHECK(last[i].set && last[i].half == (read[j].half ? *(int32_t *)args[read[j].half] : 0)); ++agreed[last[i].half]; }
    if (k == r->k[M5K_wide_write_read] && *(int32_t *)args[17])
        for (int i = 2; i < 4; ++i) if (*(Dev *)args[1] == buffer[i]) { CHECK(last[i].set && last[i].half == !!(*(int32_t *)args[17] & 2)); ++agreed[last[i].half]; }
}
static int launch(void *k, unsigned a, unsigned b, unsigned c, unsigned d, unsigned e, unsigned f, unsigned g, void *s, void **args, void **x) {
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)s; (void)x;
    if (k == r->k[M5K_wide_write_read] && *(int32_t *)args[17]) { CHECK(*(Dev *)args[6] == r->d_alpha); same(*(int32_t *)args[18]); }
    idle = 0; CHECK(!clearing); forms(k, args);
    return 0;
}
static int form(void *k, unsigned a, unsigned b, unsigned c, unsigned d, unsigned e, unsigned f, unsigned g, void *s, void **args, void **x) {
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)s; (void)x; forms(k, args); return 0;
}
static int any(void *k, unsigned a, unsigned b, unsigned c, unsigned d, unsigned e, unsigned f, unsigned g, void *s, void **args, void **x) {
    (void)k; (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)s; (void)args; (void)x; idle = 0; CHECK(!clearing); return 0;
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
/* Sampled steps: the scores that the stub copies to the host name their row, and each chat must get the lists of its own rows. */
static int scored; /* rows copied by the last step */
static int fetch(void *to, Dev from, size_t n, void *s) {
    (void)s; if (from != r->d_logits || to != r->h_logits) return 0;
    scored = (int)(n / 4 / LMN5_VOCAB); memset(to, 0, n);
    for (int m = 0; m < scored; ++m) for (int k = 0; k < 3; ++k) r->h_logits[(size_t)m * LMN5_VOCAB + 1000 * k + m] = 9.f - k;
    return 0;
}
static int host_rooms;
static int host_room(void **p, size_t n, unsigned f) { (void)f; ++host_rooms; return !(*p = malloc(n)); }
static int host_free(void *p) { free(p); return 0; }
static int lists(const RTop *t, int row) { return t[0].tok == (uint32_t)row && t[1].tok == 1000u + row && t[2].tok == 2000u + row && t[0].score == 9.f && t[2].score == 7.f && t[3].score == 0.f; }
static void sampled(const int32_t *prompt) {
    static RTop top[3][M5_STEP * RTOP]; int32_t next[M5_STEP];
    r->cuMemcpyDtoHAsync_v2 = fetch; r->cuMemHostAlloc = host_room; r->cuMemFreeHost = host_free;
    for (int c = 0; c < 3; ++c) { expect(60, 0.f); r->chat[c].used = 0; CHECK(!linfer_m5_prefill(r, prompt, 60, 1, 0, next) && !linfer_m5_move(r, c)); }
    for (int mask = 0; mask < 8; ++mask) { /* which of the three chats sample; the stub's drafts make rows of 3, 1 and 2 */
        RAsk a[3]; int off = 0; scored = 0; expect(6, 0.f); memset(top, 0xee, sizeof top);
        for (int c = 0; c < 3; ++c) { r->chat[c].hid = 1; r->mtpos = r->hpos; a[c] = (RAsk){ .slot = c, .width = (int[]){ 3, 1, 2 }[c], .tok = { 7 }, .top = mask >> c & 1 ? top[c] : NULL }; }
        CHECK(!linfer_m5_shared(r, 3, a) && a[0].n == 3 && a[1].n == 1 && a[2].n == 2 && scored == (mask ? 6 : 0));
        for (int c = 0; c < 3; off += a[c++].n) {
            for (int k = 0; k < a[c].n; ++k) CHECK(!(mask >> c & 1) || lists(top[c] + (size_t)k * RTOP, off + k));
            const RTop *end = top[c] + (mask >> c & 1 ? (size_t)a[c].n * RTOP : 0); CHECK(end->tok == 0xeeeeeeeeu);
            CHECK(!linfer_m5_keep(r, c, 1));
        }
    }
    expect(20, 0.f); CHECK(!linfer_m5_prefill(r, prompt, 20, 0, 0, next)); expect(4, 0.f);
    CHECK(!linfer_m5_verify_top(r, prompt, 4, next, NULL, top[0]) && scored == 4 && !linfer_m5_accept(r, 2));
    for (int k = 0; k < 4; ++k) CHECK(lists(top[0] + (size_t)k * RTOP, k));
    host_free(r->h_logits); r->h_logits = NULL; snprintf(r->err, sizeof r->err, "x"); m5_scores(r, 1); CHECK(host_rooms == 1 && !r->h_logits); r->err[0] = 0; r->cuMemcpyDtoHAsync_v2 = ok_cuMemcpyDtoHAsync_v2;
}
static int order(const void *a, const void *b) { const RTop *x = a, *y = b; return r_top_after(*x, *y) ? 1 : r_top_after(*y, *x) ? -1 : 0; }
static void best(void) { /* r_top against sorting everything */
    enum { N = 5000 }; uint32_t s = 1; RTop got[RTOP];
    for (int kind = 0; kind < 6; ++kind) for (int n = 1; n <= N; n = n < 40 ? n + 1 : n * 2 + 3) {
        float *x = malloc((size_t)n * 4); RTop *all = malloc((size_t)n * sizeof *all); CHECK(x && all); int k = 0;
        for (int i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u; const float u = (float)(s >> 8);
            x[i] = kind == 0 ? u : kind == 1 ? -(float)(s >> 27) : kind == 2 ? (float)i : kind == 3 ? -(float)i : kind == 4 ? (s >> 28 < 5 ? NAN : s >> 28 < 8 ? -INFINITY : -u) : 1.5f;
            if (x[i] > -INFINITY) all[k++] = (RTop){ (uint32_t)i, x[i] };
        }
        r_top(x, n, got); qsort(all, (size_t)k, sizeof *all, order);
        for (int i = 0; i < RTOP; ++i) CHECK(i < k ? got[i].tok == all[i].tok && got[i].score == all[i].score : got[i].tok == 0 && got[i].score == -INFINITY);
        free(x); free(all);
    }
}
static void between(void *arg) { (void)arg; const int M = rows; step(1, (int[]){ 0 }, &waiting, 3); expect(M, opened); ++inner; }

/* steer_record.c: the last row of the last chunk, shared plus routed update, at the place of its layer. Device memory reads as
   f(address, number of the write), because the layers share their buffers, and only while no kernel is running. */
static int wait_idle(void *s) { idle = 1; return settle(s); }
static float at(Dev a, int write) { return (float)((a / 4 + (Dev)write * 7919) % 1000003); }
static int download(void *to, Dev from, size_t n) { CHECK(idle); for (size_t i = 0; i < n / 4; ++i) ((float *)to)[i] = at(from + i * 4, sr.seen); return broken; }
/* number `i` of an update whose last row is `row`: 32 bits, or BF16 where the engine stores it so */
static float update(Dev a, Dev row, int i, int write, int half) {
    if (!half) return at(a + row * LMN5_HIDDEN * 4 + i * 4, write);
    float f = at(a + row * LMN5_HIDDEN * 2 + i / 2 * 4, write); uint32_t u; memcpy(&u, &f, 4);
    u = (i & 1 ? u >> 16 : u & 0xffff) << 16; memcpy(&f, &u, 4); return f;
}
static int equal(float a, float b) { return a == b || (isnan(a) && isnan(b)); } /* half of a made-up number may be NaN */
static void recorder(const int32_t *prompt) {
    int32_t t[4];
    CHECK(sr_line("5 6 7\n", t, 4) == 3 && t[2] == 7 && sr_line("\n", t, 4) == 0 && sr_line("1 2 3 4 5", t, 4) == -1);
    CHECK(sr_line("5 x", t, 4) == -1 && sr_line("5,6", t, 4) == -1 && sr_line("-1", t, 4) == -1 && sr_line("99999999", t, 4) == -1);
    CHECK(sr_line("-0", t, 4) == -1 && sr_line("+5", t, 4) == -1 && sr_line("\t5", t, 4) == -1 && sr_line("99999999999999999999", t, 4) == -1);
    r->cuMemcpyDtoH_v2 = download; r->cuStreamSynchronize = wait_idle; r->hdr.off_refusal_dirs = 1 << 20;
    r->d_mix_out = 3ull << 41; r->d_shared_out = 5ull << 41; r->d_routed_out = 7ull << 41;
    for (int b = 0; b < LMN5_NUM_BLOCKS; ++b) r->blks[b].mixer_kind = b % 4 == 3 ? LMN5_MIXER_DSA : LMN5_MIXER_GDP;
    for (int b = 0; b < LMN5_NUM_BLOCKS; ++b) r->blks[b].ffn_kind = b % 3 == 0 ? LMN5_FFN_NONE : b % 3 == 1 ? LMN5_FFN_DENSE : LMN5_FFN_LATENT_MOE;
    r->kept_cap = 1 << 30;
    for (int k = 0; k < 2; ++k) {
        const int n = k ? M5_CHUNK + 5 : 9; const Dev row = k ? M5_SHORT : 8, last = row * LMN5_HIDDEN * 4; /* no short piece at the end */
        __typeof__(r->cuLaunchKernel) before = r->cuLaunchKernel;
        expect(k ? M5_CHUNK : n, 0.f);
        if (k) r->cuLaunchKernel = any; /* chunks of two sizes */
        CHECK(!sr_record(r, prompt, n) && r->cuLaunchKernel != sr_launch);
        r->cuLaunchKernel = before;
        for (int b = 0, w = k * sr.seen / 2; b < LMN5_NUM_BLOCKS; ++b, ++w) { /* w: writes before this one, in both chunks */
            for (int i = 0; i < LMN5_HIDDEN; ++i) CHECK(equal(sr.out[b * 2][i], update(r->d_mix_out, row, i, w, row >= 16 && b % 4 != 3)));
            if (b % 3) ++w;
            for (int i = 0; i < LMN5_HIDDEN; ++i)
                CHECK(equal(sr.out[b * 2 + 1][i], (b % 3 ? update(r->d_shared_out, row, i, w, row >= 16) : 0.f) + (b % 3 == 2 ? at(r->d_routed_out + last + i * 4, w) : 0.f)));
        }
    }
    CHECK(!r->kept_clock && !r->fresh); r->kept_cap = 0; /* it keeps and uses no kept states */
    broken = 1; expect(9, 0.f); CHECK(sr_record(r, prompt, 9) == EIO && r->cuLaunchKernel != sr_launch); broken = 0;
    const struct { const char *text; size_t n; int want; } file[] = { { "1 2 3 4 5 6 7 8 9\n9 8 7 6 5 4 3 2 1\n", 36, 2 }, { "1 2 3 4 5 6 7 8 9\n\n", 19, -1 }, { "1 2\0bad\n", 8, -1 }, { "", 0, 0 } };
    for (int k = 0; k < 4; ++k) {
        FILE *in = tmpfile(), *out = tmpfile(); CHECK(in && out && fwrite(file[k].text, 1, file[k].n, in) == file[k].n); rewind(in);
        CHECK(sr_all(r, in, out) == file[k].want && (file[k].want < 0 || ftell(out) == file[k].want * (long)sizeof sr.out)); fclose(in); fclose(out);
    }
    memset(r->blks, 0, sizeof r->blks);
}

/* Kept starts of prompts (m5_kept_*): the kernels write nothing here, so a state painted `v` before a prompt shows which bytes were loaded. */
enum { KMAX = 5 * M5_CHUNK, STATES = 32 * 2 + 8 * 4 + 3 };
static struct { uint8_t *p; size_t row; int drafter; } painted[STATES]; /* row 0: one state for all tokens */
static int no_memory, allocs, frees, copies_left, first_pos, drafter_pos, shortest, longest;
static uint8_t *rows_h; /* d_final_h with the row before it */
static int k_alloc(Dev *d, size_t n) { if (no_memory) return 2; ++allocs; return !(*d = (Dev)(uintptr_t)malloc(n)); }
static int k_free(Dev d) { ++frees; free((void *)(uintptr_t)d); return 0; }
static int k_copy(Dev to, Dev from, size_t n, void *s) { (void)s; CHECK(!clearing); if (copies_left && !--copies_left) return 1; memcpy((void *)(uintptr_t)to, (void *)(uintptr_t)from, n); return 0; }
static int k_upload(Dev to, const void *from, size_t n, void *s) {
    if (to == r->d_pos) { /* trunk and drafter take turns, if there is a drafter */
        const int pos = ((const M5SlotPosH *)from)->pos, rows = (int)(n / sizeof(M5SlotPosH));
        if (first_pos < 0) { first_pos = pos; shortest = longest = rows; } else if (drafter_pos < 0) drafter_pos = pos;
        if (rows < shortest) shortest = rows;
        if (rows > longest) longest = rows;
    }
    return upload(to, from, n, s);
}
static Dev drafter_from; /* the hidden rows of the drafter's first pass */
static int k_launch(void *k, unsigned a, unsigned b, unsigned c, unsigned d, unsigned e, unsigned f, unsigned g, void *s, void **args, void **x) {
    if (k == r->k[M5K_mtp_concat_norm_q] && !drafter_from) drafter_from = *(Dev *)args[2];
    return any(k, a, b, c, d, e, f, g, s, args, x);
}
static size_t whole(int i) { return i < 64 ? (i % 2 ? 24 * 64 * 128 * 4 : 16896 * 3 * 2) : painted[i].row * KMAX; }
static void paint(int v) { for (int i = 0; i < STATES; ++i) memset(painted[i].p, v, whole(i)); memset(rows_h, v, (M5_CHUNK + 1) * LMN5_HIDDEN * 4); }
static int all(const uint8_t *p, size_t n, int v) { return !n || (p[0] == v && !memcmp(p, p + 1, n - 1)); }
static int holds(int n, int mtp, int old, int new) { /* the state of n tokens is `old`, everything after it is untouched; the drafter's last entry is still to come */
    for (int i = 0; i < STATES; ++i) {
        const size_t k = i < 64 ? whole(i) : painted[i].drafter && !mtp ? 0 : painted[i].row * (size_t)(n - painted[i].drafter);
        if (!all(painted[i].p, k, old) || !all(painted[i].p + k, whole(i) - k, new)) return 0;
    }
    return 1;
}
static int kept(void) { int n = 0; for (int i = 0; i < M5_KEPT; ++i) n += r->kept[i].d != 0; return n; }
static void none(void) { for (int i = 0; i < M5_KEPT; ++i) m5_kept_free(r, r->kept + i); CHECK(!r->err[0]); }
static int start(const int32_t *t, int n, int mtp, float a, int v) { /* returns where the prompt started */
    static uint8_t row[LMN5_HIDDEN * 4]; static int answer; int32_t next; paint(v); first_pos = drafter_pos = -1; drafter_from = 0; r->h_out_tok[0] = ++answer;
    CHECK(!linfer_m5_prefill(r, t, n, mtp, bits(a), &next) && r->len == n && r->hpos == n - 1 && r->hcount == 1 && r->mtpos == (mtp ? n - 1 : 0) && !memcmp(r->hist, t, 4 * (size_t)n));
    const int whole = r->reused == n; int old = 0; /* a whole prompt again runs nothing and gives its first answer */
    for (int i = 0; i < M5_KEPT; ++i) if (r->kept[i].n == n && r->kept[i].used == r->kept_clock) { old = r->kept[i].next; CHECK(r->hoff == r->kept[i].hoff); }
    CHECK(whole ? first_pos < 0 && next == old && old && old < answer : first_pos == r->reused && next == answer && r->hoff < M5_CHUNK);
    if (!whole && n > M5_SHORT) CHECK(shortest >= M5_SHORT);
    if (!whole && mtp) CHECK(drafter_pos == (r->reused ? r->reused - 1 : 0) && drafter_from == r->d_final_h - (r->reused ? LMN5_HIDDEN * 4 : 0));
    if (r->reused) { /* the last hidden row: before the others, where the drafter takes it from, or where the prompt left it */
        const uint8_t *at = rows_h + (whole ? 1 + r->hoff : 0) * (size_t)LMN5_HIDDEN * 4;
        memcpy(row, at, sizeof row); CHECK(all(row, sizeof row, row[0]) && row[0] != v);
    }
    return r->reused;
}
static M5Kept *kept_at(int n) { M5Kept *k = NULL; for (int i = 0; i < M5_KEPT; ++i) if (r->kept[i].d && r->kept[i].n == n) k = r->kept + i; return k; }
static void reuse(void) {
    enum { C = M5_CHUNK };
    static int32_t a[KMAX], b[KMAX]; int32_t next; for (int i = 0; i < KMAX; ++i) a[i] = b[i] = 1 + i;
    LinferMistral5 *const other = r; r = malloc(sizeof *r); CHECK(r); *r = *other; r->err[0] = 0; r->between = NULL; r->maxpos = KMAX; r->score_rows_cap = 1 << 20; r->d_pos = 1ull << 44;
    CHECK((rows_h = malloc((C + 1) * LMN5_HIDDEN * 4))); r->d_final_h = (Dev)(uintptr_t)rows_h + LMN5_HIDDEN * 4;
    r->hist = calloc(KMAX + M5_STEP, 4); r->cuMemAlloc_v2 = k_alloc; r->cuMemFree_v2 = k_free; r->cuMemcpyDtoDAsync_v2 = k_copy; r->cuMemcpyHtoDAsync_v2 = k_upload; r->cuLaunchKernel = k_launch; r->kept_cap = 1ull << 40;
    int at = 0;
#define STATE(d, bytes, dr) do { painted[at].row = bytes; painted[at].drafter = dr; CHECK((painted[at].p = malloc(whole(at)))); (d) = (Dev)(uintptr_t)painted[at++].p; } while (0)
    for (int g = 0; g < 32; ++g) { STATE(r->gdp_conv[g], 0, 0); STATE(r->gdp_ssm[g], 0, 0); }
    for (int d = 0; d < 8; ++d) { STATE(r->dsa_kv[d], 512, 0); STATE(r->dsa_kvs[d], 4, 0); STATE(r->dsa_ik[d], 128, 0); STATE(r->dsa_iks[d], 1, 0); }
    STATE(r->mtp_kv_bf16, 1024, 1); STATE(r->mtp_ik, 128, 1); STATE(r->mtp_iks, 1, 1); CHECK(at == STATES);
    /* pieces cover the prompt, fit, and are not short */
    for (int most = C - 1; most <= C; ++most) for (int left = 1; left < 3 * C; ++left) for (int x = left, m; x; x -= m) { m = m5_piece(x, most); CHECK(m > 0 && m <= most && m <= x && (left <= M5_SHORT || m > M5_SHORT)); }
    /* pieces are long, but not while another chat waits for its next step */
    const M5Chat was = r->chat[1]; r->chat[0].used = 0; r->chat[1].used = 1;
    for (int c = 0; c < 3; ++c) { r->chats = c; CHECK(!start(a, C + 700, 1, 1, 1) && longest == (c == 2 ? M5_CHUNK_BUSY : C)); none(); }
    r->chat[1] = was; r->chats = 0;
    /* a prompt is kept at its end; the next one starts there if more than 64 tokens follow, whatever they are */
    CHECK(!start(a, 700, 1, 1, 1) && kept() == 1 && kept_at(700)); b[700] = 9;
    CHECK(start(b, 765, 1, 1, 2) == 700 && holds(700, 1, 1, 2) && kept() == 2); CHECK(start(a, 764, 1, 1, 3) == 0); b[700] = a[700]; none();
    CHECK(!start(a, 700, 1, 1, 1) && start(a, 3 * C, 1, 1, 2) == 700 && start(a, 3 * C + 65, 1, 1, 3) == 3 * C);
    /* a kept state that itself began with one */
    for (int i = 64; i < STATES; ++i) CHECK(all(painted[i].p, painted[i].row * (size_t)(700 - painted[i].drafter), 1) && painted[i].p[painted[i].row * 700] == 2);
    none();
    /* the same prompt again */
    CHECK(!start(a, 2 * C + 5, 1, 1, 1) && start(a, 2 * C + 5, 1, 1, 2) == 2 * C + 5 && holds(2 * C + 5, 1, 1, 2) && kept() == 1); none();
    /* another strength is another state; the same one again is found, also 0 */
    CHECK(!start(a, 700, 1, 1, 1) && !start(a, 700, 1, 0, 2) && !start(a, 700, 1, .5f, 3) && kept() == 3);
    CHECK(start(a, 800, 1, 0, 4) == 700 && holds(700, 1, 2, 4) && start(a, 800, 1, 1, 5) == 700 && holds(700, 1, 1, 5) && start(a, 900, 1, -3, 6) == 800); none();
    /* two prompts part: the second one is cut there, so the third one starts there. Not for less than 256 tokens, nor with a short rest */
    b[500] = 9; CHECK(!start(a, 700, 1, 1, 1) && !start(b, 700, 1, 1, 2) && kept() == 3 && kept_at(500) && kept_at(500)->next < 0); b[500] = 8; CHECK(start(b, 2 * C, 1, 1, 3) == 500 && holds(500, 1, 2, 3)); none();
    CHECK(!start(a, 700, 1, 1, 1) && !start(b, 564, 1, 1, 2) && kept() == 2 && !start(b, 500, 1, 1, 3) && kept() == 3); none(); b[500] = a[500];
    b[255] = 9; CHECK(!start(a, 700, 1, 1, 1) && !start(b, 700, 1, 1, 2) && kept() == 2); none(); b[255] = a[255];
    CHECK(!start(a, 700, 1, 1, 1) && start(a, 1500, 1, 1, 2) == 700); b[900] = 9; CHECK(start(b, 1500, 1, 1, 3) == 700 && !kept_at(900)); b[900] = a[900]; b[956] = 9; CHECK(start(b, 1500, 1, 1, 4) == 700 && kept_at(956)); b[956] = a[956]; none();
    /* a state cut inside a prompt has no answer: the prompt that ends there runs in full */
    b[500] = 9; CHECK(!start(a, 700, 1, 1, 1) && !start(b, 700, 1, 1, 2) && !start(a, 500, 1, 1, 3) && start(a, 500, 1, 1, 4) == 500); b[500] = a[500]; none();
    /* a state without the drafter's cache does not serve a prompt that drafts, the other way round it does */
    CHECK(!start(a, 700, 0, 1, 1) && start(a, 800, 0, 1, 2) == 700 && holds(700, 0, 1, 2) && !start(a, 900, 1, 1, 3)); none();
    CHECK(!start(a, 700, 1, 1, 1) && start(a, 800, 0, 1, 2) == 700 && holds(700, 1, 1, 2)); none();
    /* nothing short, nothing with a wrong token */
    CHECK(!start(a, 255, 1, 1, 1) && !start(a, 30, 1, 1, 1) && !kept() && !start(a, 256, 1, 1, 1) && kept() == 1); b[0] = 9; CHECK(!start(b, 700, 1, 1, 2)); none();
    /* images: their tokens do not name them */
    CHECK(!start(a, 700, 1, 1, 1)); CHECK(!linfer_m5_prefill_ext(r, a, 800, 1ull << 43, a, 1, bits(1), &next) && !r->reused && kept() == 1); none();
    CHECK(!linfer_m5_prefill_ext(r, a, 800, 1ull << 43, a, 1, bits(1), &next) && !kept());
    /* the budget holds two: the least recently used one goes. Too small a budget, none, and no memory keep nothing and fail nothing */
    CHECK(!start(a, 700, 1, 1, 1)); r->kept_cap = 2 * kept_at(700)->bytes; CHECK(!start(b, 700, 1, 1, 2) && start(a, 700, 1, 1, 3) == 700); b[0] = 8; CHECK(!start(b, 700, 1, 1, 4) && kept() == 2 && start(a, 700, 1, 1, 5) == 700);
    b[0] = 9; CHECK(!start(b, 700, 1, 1, 6)); none(); r->kept_cap = 1000; CHECK(!start(a, 700, 1, 1, 1) && !kept()); r->kept_cap = 0; CHECK(!start(a, 700, 1, 1, 1) && !kept());
    r->kept_cap = 1ull << 40; no_memory = 1; CHECK(!start(a, 700, 1, 1, 1) && !kept()); no_memory = 0;
    /* a whole run on request; more prompts than places */
    CHECK(!start(a, 700, 1, 1, 1)); r->fresh = 1; CHECK(!start(a, 900, 1, 1, 2) && kept() == 1); r->fresh = 0; CHECK(start(a, 900, 1, 1, 3) == 700); none();
    for (int i = 0; i < M5_KEPT + 3; ++i) { b[0] = 100 + i; CHECK(!start(b, 300, 1, 1, 1)); } CHECK(kept() == M5_KEPT && start(b, 400, 1, 1, 1 + 1) == 300); b[0] = 102; CHECK(!start(b, 300, 1, 1, 1));
    /* a refused request leaves the kept states alone; a failed copy ends the session */
    b[0] = LMN5_VOCAB; CHECK(linfer_m5_prefill(r, b, 700, 1, bits(1), &next) == EINVAL && kept() == M5_KEPT); b[0] = 102; copies_left = 40; CHECK(linfer_m5_prefill(r, b, 700, 1, bits(1), &next) == EIO); copies_left = 0; r->err[0] = 0;
    none(); CHECK(allocs == frees); for (int i = 0; i < STATES; ++i) free(painted[i].p);
    free(rows_h); free(r->hist); free(r); r = other;
}

/* LINFER_STEER_TABLE: only a file of the right size with rows of length 0 to 1 replaces the pack's table, and only in memory */
static Dev table_to; static size_t table_size; static uint32_t table_sum;
static int table_copy(Dev to, const void *from, size_t n) { table_to = to; table_size = n; for (size_t i = 0; i < n / 4; ++i) table_sum += ((const uint32_t *)from)[i]; return 0; }
static void table(void) {
    enum { N = LMN5_NUM_BLOCKS * 2 * LMN5_HIDDEN };
    static float t[N + 1]; uint32_t sum = 0; char path[] = "/tmp/linfer-table-XXXXXX"; const int fd = mkstemp(path); CHECK(fd >= 0); close(fd);
    for (int i = 0; i < LMN5_NUM_BLOCKS * 2; i += 3) for (int d = 0; d < LMN5_HIDDEN; d += 2) t[i * LMN5_HIDDEN + d] = (i % 2 ? .5f : 1.f) * sqrtf(2.f / LMN5_HIDDEN);
    for (int i = 0; i < N; ++i) { uint32_t u; memcpy(&u, t + i, 4); sum += u; }
    __typeof__(r->cuMemcpyHtoD_v2) before = r->cuMemcpyHtoD_v2; r->cuMemcpyHtoD_v2 = table_copy; r->G = 1ull << 40; r->hdr.off_refusal_dirs = 1 << 20;
    for (int k = 0; k < 6; ++k) { /* right; too short; too long; a row too long; NaN; no file */
        const float was = t[N - 1]; if (k == 3) t[N - 1] = 1.1f;
        if (k == 4) t[N - 1] = NAN;
        FILE *f = fopen(path, "wb"); CHECK(f && fwrite(t, 1, sizeof(float) * N + (k == 2) - (k == 1), f) && !fclose(f)); t[N - 1] = was;
        if (k == 5) CHECK(!remove(path));
        table_size = 0; table_sum = 0; r->err[0] = 0; m5_steer_table(r, path);
        if (k) CHECK(r->err[0] && !table_size); else CHECK(!r->err[0] && table_to == r->G + (1 << 20) && table_size == sizeof(float) * N && table_sum == sum);
    }
    r->err[0] = 0; r->cuMemcpyHtoD_v2 = before; r->hdr.off_refusal_dirs = 0;
}

static int host(void) {
    enum { MAXPOS = 3 * M5_CHUNK };
    r = calloc(1, sizeof *r); CHECK(r);
#define X(name, args) r->name = ok_##name;
    RDRIVER(X)
#undef X
    r->cuEventRecord = ok_event; r->cuStreamWaitEvent = ok_wait;
    r->s = r; r->s_moe = &r->s_moe; r->cuMemsetD8_v2 = clear; r->cuMemcpyHtoDAsync_v2 = upload; r->cuLaunchKernel = launch; r->cuStreamSynchronize = settle; r->cuGraphLaunch = replay; r->cuGraphInstantiateWithFlags = instantiate;
    for (int i = 0; i < M5K_COUNT; ++i) r->k[i] = (char *)r + i + 1;
    r->d_qkvg = 9ull << 41; r->d_ffn_mid = 11ull << 41; r->d_mix_out = 13ull << 41; r->d_shared_out = 15ull << 41; /* for forms */
    for (int b = 0; b < LMN5_NUM_BLOCKS; ++b) { r->blks[b].mixer_kind = (b % 4 == 3 ? LMN5_MIXER_DSA : LMN5_MIXER_GDP) | (b % 2 ? LMN5_FLAG_MXFP4 : 0); r->blks[b].ffn_kind = (b % 3 == 0 ? LMN5_FFN_NONE : b % 3 == 1 ? LMN5_FFN_DENSE : LMN5_FFN_LATENT_MOE) | (b % 5 ? LMN5_FLAG_MXFP4 : 0); }
    r->G = 1ull << 40; r->d_alpha = 1ull << 41; r->d_streams = 1ull << 42; r->maxpos = MAXPOS; r->chats = 8; r->num_slots_alloc = 9; r->par_cn_width = 4;
    r->score_rows_cap = 64;
    r->hist = calloc(MAXPOS + M5_STEP, 4); r->h_stage = calloc(M5_STAGES, M5_STAGE_BYTES);
    r->h_out_tok = calloc(M5_CHUNK, 4); r->h_alpha = calloc(M5_CHUNK, 4); r->h_out_prob = malloc(M5_CHUNK * 4); int32_t *prompt = calloc(MAXPOS, 4), next[M5_STEP];
    CHECK(r->hist && r->h_stage && r->h_out_tok && r->h_alpha && r->h_out_prob && prompt);
    for (int i = 0; i < M5_CHUNK; ++i) r->h_out_prob[i] = 0.9f;
    for (int i = 0; i < MAXPOS; ++i) prompt[i] = i; /* all different, for settle */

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
        for (int k = 0; k < 6; ++k) step(c + 1, slot, alpha, 3 - k / 2); /* width 1 ends drafting */
        const int back[2] = { c, 0 }; const float ab[2] = { alpha[c], alpha[0] }; /* another order, fewer chats */
        step(c ? 2 : 1, back, ab, 2);
    }
    /* a chat steps between the chunks of another prompt, whose later chunks must keep their own strength */
    r->between = between;
    for (int k = 0; k < 2; ++k) {
        CHECK(!linfer_m5_drop(r, 0));
        waiting = (float)k; expect(50, waiting); CHECK(!linfer_m5_prefill(r, prompt, 50, 1, bits(waiting), next) && !linfer_m5_move(r, 0));
        opened = 1.f - waiting; expect(M5_CHUNK_BUSY, opened);
        CHECK(!linfer_m5_prefill(r, prompt, 2 * M5_CHUNK_BUSY, 1, bits(opened), next));
        CHECK(!linfer_m5_drop(r, 1) && !linfer_m5_move(r, 1));
        step(2, (int[]){ 0, 1 }, (float[]){ waiting, opened }, 3);
    }
    CHECK(inner == 2);
    /* an image prompt with sampled decoding, while a chat of the other strength steps */
    for (int k = 0; k < 2; ++k) {
        static float logits[LMN5_VOCAB]; opened = 1.f - k; waiting = 0.f;
        CHECK(!linfer_m5_drop(r, 0)); expect(9, waiting); CHECK(!linfer_m5_prefill(r, prompt, 9, 0, bits(waiting), next) && !linfer_m5_move(r, 0));
        expect(M5_CHUNK_BUSY, opened); r->between = k ? NULL : between;
        CHECK(!linfer_m5_prefill_ext(r, prompt, 2 * M5_CHUNK_BUSY, 1ull << 43, prompt, 0, bits(opened), next));
        for (int i = 0; i < 3; ++i) {
            step(1, (int[]){ 0 }, &waiting, 1); expect(1, opened);
            CHECK(!linfer_m5_verify(r, prompt, 1, next, logits) && !linfer_m5_accept(r, 1));
        }
    }
    /* chunks that follow each other without a wait, with drafter and without */
    r->between = NULL; opened = 1.f;
    for (int k = 0; k < 2; ++k) { expect(M5_CHUNK_BUSY, opened); CHECK(!linfer_m5_prefill(r, prompt, MAXPOS, k, bits(opened), next)); }
    best(); sampled(prompt);
    r->chats = 0; recorder(prompt); reuse(); r->chats = 8; /* nobody else is waiting: long pieces */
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
    { /* and for every kind of step around the limits of the products */
        static const int M[] = { 1, 2, 4, 5, 8, 9, 16, 17, 24, 32 }; __typeof__(r->cuLaunchKernel) before = r->cuLaunchKernel; r->cuLaunchKernel = form;
        for (int b = 0; b < LMN5_NUM_BLOCKS; ++b) { r->blks[b].mixer_kind = (b % 4 == 3 ? LMN5_MIXER_DSA : LMN5_MIXER_GDP) | (b % 2 ? LMN5_FLAG_MXFP4 : 0); r->blks[b].ffn_kind = (b % 3 == 0 ? LMN5_FFN_NONE : b % 3 == 1 ? LMN5_FFN_DENSE : LMN5_FFN_LATENT_MOE) | (b % 5 ? LMN5_FLAG_MXFP4 : 0); }
        for (size_t i = 0; i < sizeof M / sizeof *M; ++i) for (int k = 0; k < 4; ++k) m5_trunk_forward(r, M[i], k & 1, k >> 1, 3000, 0, 0, 0, 0);
        CHECK(!r->err[0]); r->cuLaunchKernel = before;
    }
    table();
    CHECK(agreed[0] > 1000 && agreed[1] > 1000);
    printf("%d launches and replays, every row with the strength of its own chat\n", launches);
    return 0;
}

static uint64_t state = 88172645463325252ull;
static float rnd(void) { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return (float)((int)(state >> 40) - (1 << 23)) / (1 << 23); }
static Dev room(size_t n) { Dev d = m5_alloc(r, n); CHECK(!r->err[0]); return d; }
static Dev fill(size_t n) { float *h = malloc(n * 4); CHECK(h); for (size_t i = 0; i < n; ++i) h[i] = rnd(); Dev d = room(n * 4); CHECK(!r->cuMemcpyHtoD_v2(d, h, n * 4)); free(h); return d; }
static Dev fill16(size_t n) { uint16_t *h = malloc(n * 2); CHECK(h); for (size_t i = 0; i < n; ++i) { const float f = rnd(); memcpy(h + i, (const char *)&f + 2, 2); } Dev d = room(n * 2); CHECK(!r->cuMemcpyHtoD_v2(d, h, n * 2)); free(h); return d; }
static void unit(Dev d) { float h[LMN5_HIDDEN], s = 0; CHECK(!r->cuMemcpyDtoH_v2(h, d, sizeof h)); for (int i = 0; i < LMN5_HIDDEN; ++i) s += h[i] * h[i]; s = sqrtf(s); for (int i = 0; i < LMN5_HIDDEN; ++i) h[i] /= s; CHECK(!r->cuMemcpyHtoD_v2(d, h, sizeof h)); }

#define P(x) &(Dev){ x }
#define RUN(name, block, x, y, ...) do { CHECK(!r->cuModuleGetFunction(&r->k[M5K_##name], r->mod, "k_m5_" #name)); m5_launch(r, r->s, M5K_##name, x, y, block, (void *[]){ __VA_ARGS__ }); \
        CHECK(!r->err[0] && !r->cuStreamSynchronize(r->s)); } while (0)
static int rising(const void *a, const void *b) { return *(const int32_t *)a - *(const int32_t *)b; }
/* tokens near the best one: all of them if they fit, else a smaller margin, and always the same ones */
static void shortlist(void) {
    enum { V = 262144, MAX = 2048 };
    static float row[V]; static int32_t first[MAX], ids[MAX]; int32_t n, n0 = 0;
    Dev d = room(sizeof row), out = room(sizeof ids), cnt = room(4);
    const struct { int near; float below; int want; } of[] = { { 1500, 10.f, 1501 }, { 9000, 10.f, 1 }, { 9000, 3.f, 1 }, { 9000, 0.f, MAX } };
    for (int k = 0; k < 4; ++k) {
        for (int i = 0; i < V; ++i) row[i] = -50.f;
        for (int i = 0; i < of[k].near; ++i) row[(i * 29 + 7) % V] = 20.f - of[k].below; /* 29 and V share no factor: all different */
        row[V - 3] = 20.f;
        CHECK(!r->cuMemcpyHtoD_v2(d, row, sizeof row));
        for (int again = 0; again < 50; ++again) {
            memset(ids, 0, sizeof ids);
            RUN(q2_candidates, 256, 1, 1, P(d), P(out), P(cnt), &(int32_t){ 1 });
            CHECK(!r->cuMemcpyDtoH_v2(&n, cnt, 4) && n > 0 && n <= MAX && !r->cuMemcpyDtoH_v2(ids, out, n * 4ull));
            qsort(ids, n, 4, rising);
            if (!again) { memcpy(first, ids, sizeof ids); n0 = n; }
            CHECK(n == n0 && !memcmp(first, ids, sizeof ids));
        }
        CHECK(k == 3 ? n > 1000 : n == of[k].want);
        for (int i = 0; i < n; ++i) CHECK(row[ids[i]] >= 20.f - 11.f && (!i || ids[i] > ids[i - 1]));
        CHECK(k == 3 || ids[n - 1] == V - 3);
    }
}
/* ten experts add to each of four tokens; a value that is no number or too large must show in the result */
static void sums(void) {
    enum { T = 4 };
    static uint8_t w[2048 * 768], sc[128 * 768]; static float in[T * 4096], got[T * 768]; static const int64_t none[T * 768];
    for (size_t i = 0; i < sizeof w; ++i) w[i] = (uint8_t)(i * 37 % 251);
    memset(sc, 120, sizeof sc);
    for (int i = 0; i < T * 4096; ++i) in[i] = i % 7 ? 0.f : fabsf(rnd());
    Dev dw = room(sizeof w), ds = room(sizeof sc), di = room(sizeof in), zero = room(4), four = room(4), tok = room(16), pw = room(16), sum = room(sizeof none), out = room(sizeof got);
    CHECK(!r->cuMemcpyHtoD_v2(dw, w, sizeof w) && !r->cuMemcpyHtoD_v2(ds, sc, sizeof sc) && !r->cuMemcpyHtoD_v2(di, in, sizeof in));
    CHECK(!r->cuMemcpyHtoD_v2(zero, &(int32_t){ 0 }, 4) && !r->cuMemcpyHtoD_v2(four, &(int32_t){ T }, 4) && !r->cuMemcpyHtoD_v2(tok, (int32_t[]){ 0, 1, 2, 3 }, 16));
    float one[768]; for (int i = 0; i < 768; ++i) one[i] = 1.f;
    Dev gain = room(sizeof one), good = room(16); CHECK(!r->cuMemcpyHtoD_v2(gain, one, sizeof one));
    /* 1 to 10 experts with a bad weight (8 blocks each add to every sum), the others with ordinary ones of either sign */
    CHECK(!r->cuMemcpyHtoD_v2(pw, (float[]){ NAN, -INFINITY, -1e30f, 0.1f }, 16));
    for (int bad = 1; bad <= LMN5_TOPK; ++bad) for (int sign = -1; sign < 2; sign += 2) {
        CHECK(!r->cuMemcpyHtoD_v2(sum, none, sizeof none) && !r->cuMemcpyHtoD_v2(good, (float[]){ sign, sign * 100.f, sign * .5f, sign }, 16));
        for (int e = 0; e < LMN5_TOPK; ++e) RUN(moe_w2_sparse, 192, 8, 1, P(dw), P(ds), P(di), P(zero), P(zero), P(four), P(tok), P(e < bad ? pw : good), P(sum));
        RUN(moe_norm, 256, T, 1, P(sum), P(gain), P(out), &(float){ 1e-5f }, &(int32_t){ T });
        CHECK(!r->cuMemcpyDtoH_v2(got, out, sizeof got));
        for (int i = 0; i < T * 768; ++i) CHECK(i < 3 * 768 ? isnan(got[i]) : isfinite(got[i]));
    }
    /* the bounds themselves: 128 values, given as sums of integers */
    const int64_t B = 1ll << 55, v = (1ll << 47) - (1 << 23); /* the largest float below 2^15 */
    CHECK(128 * v < 1ll << 54 && B - 127 * v > 1ll << 54 && (INT64_MAX - 128 * B) > 0);
    int64_t edge[768]; for (int i = 0; i < 768; ++i) edge[i] = i % 2 ? 128 * v : -128 * v;
    for (int k = 0; k < 3; ++k) {
        if (k) edge[5] = k == 1 ? B - 127 * v : 128 * B;
        CHECK(!r->cuMemcpyHtoD_v2(sum, edge, sizeof edge));
        RUN(moe_norm, 256, 1, 1, P(sum), P(gain), P(out), &(float){ 1e-5f }, &(int32_t){ 1 });
        CHECK(!r->cuMemcpyDtoH_v2(got, out, sizeof edge / 2));
        for (int i = 0; i < 768; ++i) CHECK(k ? isnan(got[i]) : isfinite(got[i]));
    }
}

static float e4m3(uint8_t b) { const int e = b >> 3 & 15, m = b & 7; const float v = e ? ldexpf(8 + m, e - 10) : ldexpf(m, -9); return b & 0x80 ? -v : v; }
static float ue8(uint8_t b) { return ldexpf(1, b - 127); }
/* the product of many tokens against the kernel for up to 16, bit for bit; 300 tokens leave a tile partly empty */
static void product(void) {
    enum { N = 256, K = 384, M = 300 };
    static uint8_t w[N * K / 2], ws[N * K / 32], x[M * K], xs[M * K / 32]; static float a[M * N], b[M * N];
    for (size_t i = 0; i < sizeof w; ++i) w[i] = (uint8_t)(rnd() * 127.f + 128.f);
    for (size_t i = 0; i < sizeof x; ++i) x[i] = (uint8_t)(rnd() * 63.f + 64.f) % 0x78 | (i * 7 % 3 ? 0 : 0x80);
    for (size_t i = 0; i < sizeof ws; ++i) ws[i] = (uint8_t)(120 + i * 5 % 11);
    for (size_t i = 0; i < sizeof xs; ++i) xs[i] = (uint8_t)(118 + i * 3 % 13);
    Dev dw = room(sizeof w), dws = room(sizeof ws), dx = room(sizeof x), dxs = room(sizeof xs), da = room(sizeof a), db = room(sizeof b);
    CHECK(!r->cuMemcpyHtoD_v2(dw, w, sizeof w) && !r->cuMemcpyHtoD_v2(dws, ws, sizeof ws) && !r->cuMemcpyHtoD_v2(dx, x, sizeof x) && !r->cuMemcpyHtoD_v2(dxs, xs, sizeof xs));
    RUN(gemm_mxfp4_tc, 256, (N + 127) / 128, (M + 127) / 128, P(dw), P(dws), P(dx), P(dxs), P(da), &(int32_t){ N }, &(int32_t){ K }, &(int32_t){ M }, &(int32_t){ 0 });
    for (int m = 0; m < M; m += 16) {
        const int n = M - m < 16 ? M - m : 16;
        RUN(gemm_mxfp4_m16, 128, (N + 63) / 64, 1, P(dw), P(dws), P(dx + (uint64_t)m * K), P(dxs + (uint64_t)m * K / 32), P(db + (uint64_t)m * N * 4), &(int32_t){ N }, &(int32_t){ K }, &(int32_t){ n });
    }
    CHECK(!r->cuMemcpyDtoH_v2(a, da, sizeof a) && !r->cuMemcpyDtoH_v2(b, db, sizeof b) && !memcmp(a, b, sizeof a));
    int busy = 0; for (int i = 0; i < M * N; ++i) busy += a[i] != 0.f && isfinite(a[i]);
    CHECK(busy > M * N * 9 / 10);
    /* stored as BF16: the same numbers, nothing past them; also for 8-bit weights, whose kernel is compared with plain C below */
    static uint8_t w8[N * K]; for (size_t i = 0; i < sizeof w8; ++i) w8[i] = (uint8_t)((i * 37 + i / 5) % 0x78 | (i % 3 ? 0 : 0x80));
    Dev dw8 = room(sizeof w8); CHECK(!r->cuMemcpyHtoD_v2(dw8, w8, sizeof w8));
    for (int eight = 0; eight < 2; ++eight) {
        static uint32_t full[M * N]; static uint16_t half[M * N * 2]; int set = 0;
        for (int h = 0; h < 2; ++h) {
            memset(half, 0x55, sizeof half); CHECK(!r->cuMemcpyHtoD_v2(db, half, sizeof half));
            if (eight) RUN(gemm_mxfp8_tc, 256, (N + 63) / 64, (M + 63) / 64, P(dw8), P(dws), P(dx), P(dxs), P(db), &(int32_t){ N }, &(int32_t){ K }, &(int32_t){ M }, &(int32_t){ h });
            else RUN(gemm_mxfp4_tc, 256, (N + 127) / 128, (M + 127) / 128, P(dw), P(dws), P(dx), P(dxs), P(db), &(int32_t){ N }, &(int32_t){ K }, &(int32_t){ M }, &(int32_t){ h });
            CHECK(!r->cuMemcpyDtoH_v2(h ? (void *)half : (void *)full, db, sizeof half));
        }
        for (int i = 0; i < M * N; ++i) { CHECK(full[i] == (uint32_t)half[i] << 16 && half[M * N + i] == 0x5555); set += half[i] != 0; }
        CHECK(set > M * N * 9 / 10);
        if (eight) for (int m = 0; m < M; m += 7) for (int n = 0; n < N; ++n) {
            double sum = 0, size = 0;
            for (int c = 0; c < K; ++c) { const double v = (double)e4m3(w8[n * K + c]) * ue8(ws[(n * K + c) / 32]) * e4m3(x[m * K + c]) * ue8(xs[(m * K + c) / 32]); sum += v; size += fabs(v); }
            float f; memcpy(&f, full + m * N + n, 4); CHECK(fabs(f - sum) <= size * 1e-4 + fabs(sum) * 0.0040);
        }
        if (eight) for (int few = 196; few > 0; few -= 65) { /* fewer weight rows than whole tiles of 64: the same numbers, nothing past them */
            static uint32_t part[M * N]; memset(part, 0x55, sizeof part); CHECK(!r->cuMemcpyHtoD_v2(db, part, sizeof b));
            RUN(gemm_mxfp8_tc, 256, (few + 63) / 64, (M + 63) / 64, P(dw8), P(dws), P(dx), P(dxs), P(db), &(int32_t){ few }, &(int32_t){ K }, &(int32_t){ M }, &(int32_t){ 0 });
            CHECK(!r->cuMemcpyDtoH_v2(part, db, sizeof b));
            for (int i = 0; i < M * N; ++i) CHECK(part[i] == (i < M * few ? full[i / few * N + i % few] : 0x55555555u));
        }
    }
    for (int kind = 0; kind < 3; ++kind) for (int n = 1; n <= (kind == 2 ? 16 : 8); ++n) { // the kernels of a writing step, for every number of rows
        memset(b, 0x55, sizeof b); CHECK(!r->cuMemcpyHtoD_v2(db, b, sizeof b));
        if (kind == 2) RUN(gemm_mxfp4_m16, 128, (N + 63) / 64, 1, P(dw), P(dws), P(dx), P(dxs), P(db), &(int32_t){ N }, &(int32_t){ K }, &(int32_t){ n });
        else if (kind) RUN(gemm_mxfp4_m8_small, 128, (N + 63) / 64, 1, P(dw), P(dws), P(dx), P(dxs), P(db), &(int32_t){ N }, &(int32_t){ K }, &(int32_t){ n });
        else RUN(gemm_mxfp4_m8, 128, (N + 63) / 64, 1, P(dw), P(dws), P(dx), P(dxs), P(db), &(int32_t){ N }, &(int32_t){ K }, &(int32_t){ n });
        CHECK(!r->cuMemcpyDtoH_v2(b, db, sizeof b) && !memcmp(a, b, (size_t)n * N * 4));
        uint32_t next; memcpy(&next, b + n * N, 4); CHECK(next == 0x55555555u); // nothing written past the last row
    }
}

/* one expert with 200 tokens, which both kernels take 64 at a time, against the same tokens in separate calls, bit for bit */
static void crowd(void) {
    enum { T = 200 };
    static uint8_t w1[4096 * 384], s1[4096 * 24], w2[2048 * 768], s2[128 * 768], x[T * 768], xs[T * 24];
    static uint8_t mid[3][T * 4096], ms[3][T * 128]; static int64_t sum[3][T * 768];
    for (size_t i = 0; i < sizeof w1; ++i) w1[i] = (uint8_t)(rnd() * 127.f + 128.f), w2[i] = (uint8_t)(rnd() * 127.f + 128.f);
    for (size_t i = 0; i < sizeof s1; ++i) s1[i] = (uint8_t)(120 + i * 5 % 7), s2[i] = (uint8_t)(118 + i * 3 % 7);
    for (size_t i = 0; i < sizeof x; ++i) x[i] = (uint8_t)(rnd() * 63.f + 64.f) % 0x78 | (i * 7 % 3 ? 0 : 0x80);
    for (size_t i = 0; i < sizeof xs; ++i) xs[i] = (uint8_t)(118 + i * 3 % 5);
    int32_t tok[T]; float pw[T]; for (int i = 0; i < T; ++i) { tok[i] = (i * 77 + 5) % T; pw[i] = 0.01f + 0.001f * i; }
    Dev dw1 = room(sizeof w1), ds1 = room(sizeof s1), dw2 = room(sizeof w2), ds2 = room(sizeof s2), dx = room(sizeof x), dxs = room(sizeof xs);
    Dev dtok = room(sizeof tok), dpw = room(sizeof pw), id = room(4), off = room(4), cnt = room(4), dm = room(sizeof mid[0]), dms = room(sizeof ms[0]), dsum = room(sizeof sum[0]), none = 0;
    CHECK(!r->cuMemcpyHtoD_v2(dw1, w1, sizeof w1) && !r->cuMemcpyHtoD_v2(ds1, s1, sizeof s1) && !r->cuMemcpyHtoD_v2(dw2, w2, sizeof w2) && !r->cuMemcpyHtoD_v2(ds2, s2, sizeof s2));
    CHECK(!r->cuMemcpyHtoD_v2(dx, x, sizeof x) && !r->cuMemcpyHtoD_v2(dxs, xs, sizeof xs) && !r->cuMemcpyHtoD_v2(dtok, tok, sizeof tok) && !r->cuMemcpyHtoD_v2(dpw, pw, sizeof pw) && !r->cuMemcpyHtoD_v2(id, &(int32_t){ 0 }, 4));
    static const int size[] = { 65, 96, 128, 129, 193, T };
    for (int z = 0; z < 6; ++z) for (int again = 0; again < 20; ++again) for (int k = again ? 1 : 0; k < 3; ++k) { /* 0: in parts, 1: at once, 2: at once with the wide W2 */
        CHECK(!r->cuMemsetD8_v2(dm, 0x55, sizeof mid[0]) && !r->cuMemsetD8_v2(dms, 0x55, sizeof ms[0]) && !r->cuMemsetD8_v2(dsum, 0, sizeof sum[0]) && !r->cuStreamSynchronize(NULL)); /* the kernels do not wait for these */
        for (int a = 0, n, N = size[z]; a < N; a += n) {
            n = k ? N : N - a < 64 ? N - a : 64;
            CHECK(!r->cuMemcpyHtoD_v2(off, &a, 4) && !r->cuMemcpyHtoD_v2(cnt, &n, 4));
            RUN(moe_w1_prefill_tc, 256, 32, 1, P(dw1), P(ds1), P(dx), P(dxs), P(id), P(off), P(cnt), P(dtok), &none, P(dm), P(dms), &(int32_t){ 2 });
            RUN(moe_w2_tc, 256, 6, 1, P(dw2), P(ds2), P(dm), P(dms), P(id), P(off), P(cnt), P(dtok), P(dpw), P(dsum), &(int32_t){ 1 }, &(int32_t){ k == 1 ? T : 64 });
            if (k != 1) RUN(moe_w2_wide, 512, 6, 1, P(dw2), P(ds2), P(dm), P(dms), P(id), P(off), P(cnt), P(dtok), P(dpw), P(dsum));
        }
        CHECK(!r->cuMemcpyDtoH_v2(mid[k], dm, sizeof mid[0]) && !r->cuMemcpyDtoH_v2(ms[k], dms, sizeof ms[0]) && !r->cuMemcpyDtoH_v2(sum[k], dsum, sizeof sum[0]));
        if (k) CHECK(!memcmp(mid[0], mid[k], sizeof mid[0]) && !memcmp(ms[0], ms[k], sizeof ms[0]) && !memcmp(sum[0], sum[k], sizeof sum[0]));
    }
    int busy = 0; for (int i = 0; i < T * 768; ++i) busy += sum[0][i] != 0 && sum[0][i] < 1ll << 54;
    CHECK(busy > T * 768 * 9 / 10);
}

/* the first screen of the output list for up to 32 rows at once: every row as if it were screened 8 at a time, nothing past the last row */
static void screen(void) {
    enum { BLOCKS = 8, TILES = BLOCKS * 8, ROWS = 33, V = 262144 };
    static uint32_t codes[TILES * 48 * 64], scales[TILES * 48 * 16]; static float h[ROWS * 3072], y[2][ROWS][TILES * 16];
    for (size_t i = 0; i < sizeof codes / 4; ++i) codes[i] = bits(rnd()) * 2654435761u;
    for (size_t i = 0; i < sizeof scales / 4; ++i) scales[i] = (0x2c00u + (uint32_t)(i * 7 % 512)) | (0xb000u + (uint32_t)(i * 5 % 512)) << 16; /* step 0.06 to 0.09, offset -0.13 to -0.19 */
    for (int i = 0; i < ROWS * 3072; ++i) h[i] = rnd();
    Dev dc = room(sizeof codes), ds = room(sizeof scales), dh = room(sizeof h), dy = room((size_t)ROWS * V * 4);
    CHECK(!r->cuMemcpyHtoD_v2(dc, codes, sizeof codes) && !r->cuMemcpyHtoD_v2(ds, scales, sizeof scales) && !r->cuMemcpyHtoD_v2(dh, h, sizeof h));
    const int count[] = { 9, 16, 17, 24, 31, 32 };
    for (int z = 0; z < 6; ++z) {
        const int n = count[z];
        for (int k = 0; k < 2; ++k) {
            CHECK(!r->cuMemsetD8_v2(dy, 0x55, (size_t)ROWS * V * 4) && !r->cuStreamSynchronize(NULL));
            if (k) RUN(q2_screen_wide, 256, BLOCKS, 1, P(dh), P(dc), P(ds), P(dy), &(int32_t){ n });
            else for (int o = 0; o < n; o += 8) RUN(q2_screen, 256, BLOCKS, 1, P(dh + (uint64_t)o * 3072 * 4), P(dc), P(ds), P(dy + (uint64_t)o * V * 4), &(int32_t){ n - o < 8 ? n - o : 8 });
            for (int m = 0; m < ROWS; ++m) CHECK(!r->cuMemcpyDtoH_v2(y[k][m], dy + (uint64_t)m * V * 4, sizeof y[k][m]));
        }
        CHECK(!memcmp(y[0], y[1], sizeof y[0]));
        for (int m = 0; m < ROWS; ++m) for (int i = 0; i < TILES * 16; ++i) CHECK((bits(y[1][m][i]) == 0x55555555u) == (m >= n));
    }
}

/* the BF16 product in small blocks has the bits of the one in large blocks, writes nothing else, and adds to its output if told to */
static void few(void) {
    enum { MAXN = 200, MAXK = 800, MAXM = 32, OUT = MAXN * MAXM + 64 };
    static uint16_t w[MAXN * MAXK]; static float x[MAXM * MAXK], first[OUT], y[2][OUT];
    for (int i = 0; i < MAXN * MAXK; ++i) w[i] = (uint16_t)(bits(rnd()) >> 16);
    const uint32_t upper = 0xffff0000u;
    for (int i = 0; i < MAXM * MAXK; ++i) x[i] = rnd(); /* both round them to BF16 */
    for (int i = 0; i < OUT; ++i) { uint32_t u = bits(rnd()) & upper; memcpy(first + i, &u, 4); }
    Dev dw = room(sizeof w), dx = room(sizeof x), dy = room(sizeof first);
    CHECK(!r->cuMemcpyHtoD_v2(dw, w, sizeof w) && !r->cuMemcpyHtoD_v2(dx, x, sizeof x));
    const int size[][3] = { { 200, 800, 5 }, { 96, 768, 16 }, { 100, 736, 17 }, { 16, 32, 32 }, { 7, 288, 1 } }; /* N, K, M */
    for (int z = 0; z < 5; ++z) for (int add = 0; add < 2; ++add) {
        const int N = size[z][0], K = size[z][1], M = size[z][2]; int moved = 0;
        for (int k = 0; k < 2; ++k) {
            CHECK(!r->cuMemcpyHtoD_v2(dy, first, sizeof first));
            if (k) RUN(gemm_bf16_few, 64, (N + 15) / 16, (M + 15) / 16, P(dw), P(dx), P(dy), &(int32_t){ N }, &(int32_t){ K }, &(int32_t){ M }, &(int32_t){ add });
            else RUN(gemm_bf16_tc, 256, (N + 63) / 64, (M + 63) / 64, P(dw), P(dx), P(dy), &(int32_t){ N }, &(int32_t){ K }, &(int32_t){ M }, &(int32_t){ add });
            CHECK(!r->cuMemcpyDtoH_v2(y[k], dy, sizeof y[k]));
        }
        CHECK(!memcmp(y[0], y[1], sizeof y[0]) && !memcmp(y[1] + N * M, first + N * M, (size_t)(OUT - N * M) * 4));
        for (int i = 0; i < N * M; ++i) { /* and is the product */
            double s = add ? first[i] : 0, size = fabs(s); const int m = i / N, n = i % N;
            for (int c = 0; c < K; ++c) { const uint32_t u = (uint32_t)w[n * K + c] << 16; float f; memcpy(&f, &u, 4); s += (double)f * x[m * K + c]; size += fabs((double)f * x[m * K + c]); }
            CHECK(fabs(y[1][i] - s) <= size * 0.002 + fabs(s) * 0.0040); moved += y[1][i] != first[i];
        }
        CHECK(moved > N * M / 2);
    }
}

/* the decay product's convolution for prompts: against the kernel of writing steps, for both forms of its input, from a state of its own */
static float wide(uint16_t b) { const uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
static uint16_t narrow(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)(u >> 16); }
static void convolution(void) {
    enum { C = 16896, IN = 18432, M = 21, SLOT = 1, HEADS = 24 };
    static uint16_t w[C * 4], st[2][(SLOT + 1) * C * 3], in16[M * IN]; static float in[M * IN], db[M * 96], a_log[HEADS], bias[HEADS], step[M * C], out[2][M * C], got[2][M * 96];
    const M5SlotPosH pos[M] = { { .slot = SLOT } };
    for (int i = 0; i < C * 4; ++i) w[i] = narrow(rnd());
    for (int i = 0; i < (SLOT + 1) * C * 3; ++i) st[0][i] = narrow(rnd() * 3.f);
    for (int i = 0; i < M * IN; ++i) { in16[i] = narrow(rnd() * 3.f); in[i] = wide(in16[i]); }
    for (int i = 0; i < M * 96; ++i) db[i] = rnd() * 2.f;
    for (int i = 0; i < HEADS; ++i) { a_log[i] = rnd(); bias[i] = rnd(); }
    Dev dw = room(sizeof w), ds = room(sizeof st[0]), di = room(sizeof in), dd = room(sizeof db), da = room(sizeof a_log), dt = room(sizeof bias), dp = room(sizeof pos), dy = room(sizeof step), none = 0;
    CHECK(!r->cuMemcpyHtoD_v2(dw, w, sizeof w) && !r->cuMemcpyHtoD_v2(da, a_log, sizeof a_log) && !r->cuMemcpyHtoD_v2(dt, bias, sizeof bias) && !r->cuMemcpyHtoD_v2(dp, pos, sizeof pos));
    CHECK(!r->cuMemcpyHtoD_v2(ds, st[0], sizeof st[0]) && !r->cuMemcpyHtoD_v2(di, in, sizeof in));
    RUN(gdp_conv, 256, (C + 255) / 256, 1, P(di), P(dw), P(ds), &none, P(dp), P(dy), &(int32_t){ M }, &(int32_t){ 1 });
    CHECK(!r->cuMemcpyDtoH_v2(step, dy, sizeof step) && !r->cuMemcpyDtoH_v2(st[1], ds, sizeof st[1]));
    for (int half = 0; half < 2; ++half) {
        static uint16_t left[(SLOT + 1) * C * 3];
        CHECK(!r->cuMemcpyHtoD_v2(ds, st[0], sizeof st[0]) && !r->cuMemcpyHtoD_v2(dd, db, sizeof db) && !(half ? r->cuMemcpyHtoD_v2(di, in16, sizeof in16) : r->cuMemcpyHtoD_v2(di, in, sizeof in)));
        RUN(gdp_conv_prefill, 192, HEADS, M, P(di), P(dw), P(ds), P(dp), P(dy), P(dd), P(da), P(dt), &(int32_t){ M }, &(int32_t){ half });
        RUN(gdp_conv_state, 256, (C + 255) / 256, 1, P(di), P(ds), P(dp), &(int32_t){ M }, &(int32_t){ half });
        CHECK(!r->cuMemcpyDtoH_v2(out[half], dy, sizeof out[half]) && !r->cuMemcpyDtoH_v2(got[half], dd, sizeof got[half]) && !r->cuMemcpyDtoH_v2(left, ds, sizeof left));
        CHECK(!memcmp(left, st[1], sizeof left)); /* the same last three tokens, and the other chat untouched */
    }
    CHECK(!memcmp(out[0], out[1], sizeof out[0]) && !memcmp(got[0], got[1], sizeof got[0]));
    for (int t = 0; t < M; ++t) {
        const float *s = step + t * C, *o = out[0] + t * C, *d = db + t * 96, *g = got[0] + t * 96;
        CHECK(!memcmp(s + 12288, o + 12288, (C - 12288) * 4)); /* v is not scaled */
        for (int v = 0; v < 96; ++v) { /* 24 q, 72 k */
            double sq = 1e-6; for (int i = 0; i < 128; ++i) sq += (double)s[v * 128 + i] * s[v * 128 + i];
            const double scale = (v < HEADS ? sqrt(1. / 128) : 1.) / sqrt(sq);
            for (int i = 0; i < 128; ++i) CHECK(fabs(o[v * 128 + i] - s[v * 128 + i] * scale) <= 1e-6 * fabs(s[v * 128 + i] * scale));
        }
        for (int h = 0; h < HEADS; ++h) {
            CHECK(fabs(g[h] - exp(-exp(a_log[h]) * log1p(exp((double)d[h] + bias[h])))) < 2e-6);
            for (int k = 0; k < 3; ++k) CHECK(fabs(g[HEADS + h * 3 + k] - 1 / (1 + exp(-(double)d[HEADS + h * 3 + k]))) < 1e-6);
        }
    }
}

/* sparse attention of prompts against plain C: two chats, rows with few, a partly empty last tile of, and chosen positions */
static void attention(void) {
    enum { MAX = 4096, ROWS = 12, SLOTS = 2, TOP = 2048 };
    static uint8_t ik[SLOTS * MAX * 128], iks[SLOTS * MAX], iq[ROWS * 512], kv8[SLOTS * MAX * 512], kvs[SLOTS * MAX * 4], q8[ROWS * 4096], qs[ROWS * 128];
    static uint16_t kv16[SLOTS * MAX * 512]; static float iw[ROWS * 4], qkv[ROWS * 4608], score[ROWS * MAX]; static int32_t top[ROWS * TOP];
    static const int len[ROWS] = { 1, 2, 31, 32, 33, 300, 2047, 2048, 2049, 3000, 4000, 4096 };
    M5SlotPosH pos[ROWS]; for (int m = 0; m < ROWS; ++m) pos[m] = (M5SlotPosH){ .slot = m & 1, .pos = len[m] - 1, .seq_len = len[m] };
#define BYTE ((uint8_t)((int)(rnd() * 59.f + 60.f) | (rnd() > 0 ? 0x80 : 0)))
    for (size_t i = 0; i < sizeof ik; ++i) ik[i] = BYTE;
    for (size_t i = 0; i < sizeof iq; ++i) iq[i] = BYTE;
    for (size_t i = 0; i < sizeof kv8; ++i) kv8[i] = BYTE;
    for (size_t i = 0; i < sizeof iks; ++i) iks[i] = (uint8_t)(120 + i * 5 % 11);
    for (size_t i = 0; i < sizeof kvs; ++i) kvs[i] = (uint8_t)(122 + i * 7 % 5);
    for (int i = 0; i < ROWS * 4; ++i) iw[i] = rnd() + 1.f;
    for (int i = 0; i < ROWS * 4608; ++i) qkv[i] = wide(narrow(rnd()));
    for (size_t i = 0; i < sizeof kv16 / 2; ++i) kv16[i] = narrow(e4m3(kv8[i]) * ue8(kvs[i / 512 * 4 + i % 512 / 128]));
    for (int m = 0; m < ROWS; ++m) for (int i = 0; i < TOP; ++i) top[m * TOP + i] = len[m] <= TOP ? 0 : (int)((long)i * len[m] / TOP); /* rising; 0 must not be read */
    Dev dik = room(sizeof ik), diks = room(sizeof iks), diq = room(sizeof iq), diw = room(sizeof iw), dp = room(sizeof pos), ds = room(sizeof score), dq = room(sizeof qkv), dt = room(sizeof top),
        d8 = room(sizeof kv8), dks = room(sizeof kvs), d16 = room(sizeof kv16), dout = room(sizeof q8), dos = room(sizeof qs);
    memset(score, 0x55, sizeof score);
    CHECK(!r->cuMemcpyHtoD_v2(dik, ik, sizeof ik) && !r->cuMemcpyHtoD_v2(diks, iks, sizeof iks) && !r->cuMemcpyHtoD_v2(diq, iq, sizeof iq) && !r->cuMemcpyHtoD_v2(diw, iw, sizeof iw) && !r->cuMemcpyHtoD_v2(dp, pos, sizeof pos));
    CHECK(!r->cuMemcpyHtoD_v2(ds, score, sizeof score) && !r->cuMemcpyHtoD_v2(dq, qkv, sizeof qkv) && !r->cuMemcpyHtoD_v2(dt, top, sizeof top) && !r->cuMemcpyHtoD_v2(d8, kv8, sizeof kv8) && !r->cuMemcpyHtoD_v2(dks, kvs, sizeof kvs) && !r->cuMemcpyHtoD_v2(d16, kv16, sizeof kv16));
    RUN(dsa_scores, 256, (MAX + 127) / 128, ROWS, P(diq), P(diw), P(dik), P(diks), P(dp), P(ds), &(int32_t){ MAX }, &(int32_t){ MAX }, &(int32_t){ ROWS });
    CHECK(!r->cuMemcpyDtoH_v2(score, ds, sizeof score));
    for (int m = 0; m < ROWS; ++m) for (int p = 0; p < MAX; ++p) {
        uint32_t u; memcpy(&u, score + m * MAX + p, 4);
        if (len[m] <= TOP || p >= len[m]) { CHECK(u == 0x55555555u); continue; } /* none written where none is needed */
        const int at = (m & 1) * MAX + p; double sum = 0, size = 0;
        for (int h = 0; h < 4; ++h) { double d = 0, a = 0; for (int i = 0; i < 128; ++i) { const double v = (double)e4m3(iq[m * 512 + h * 128 + i]) * e4m3(ik[at * 128 + i]); d += v; a += fabs(v); } sum += iw[m * 4 + h] * fmax(d, 0); size += iw[m * 4 + h] * a; }
        CHECK(fabs(score[m * MAX + p] - sum * ue8(iks[at])) <= size * ue8(iks[at]) * 1e-5);
    }
    for (int eight = 0; eight < 2; ++eight) {
        memset(q8, 0, sizeof q8); CHECK(!r->cuMemcpyHtoD_v2(dout, q8, sizeof q8));
        RUN(dsa_mqa_batch, 128, 1, ROWS, P(dq), P(dt), P(d8), P(dks), P(d16), P(dp), P(dout), P(dos), &(int32_t){ MAX }, &(int32_t){ eight }, &(int32_t){ ROWS });
        CHECK(!r->cuMemcpyDtoH_v2(q8, dout, sizeof q8) && !r->cuMemcpyDtoH_v2(qs, dos, sizeof qs));
        for (int m = 0; m < ROWS; ++m) for (int h = 0; h < 16; ++h) {
            const int n = len[m] < TOP ? len[m] : TOP; static double w[TOP]; double best = -1e9, all = 0, want[256] = { 0 };
#define AT(k) ((size_t)((m & 1) * MAX + (len[m] <= TOP ? (k) : top[m * TOP + (k)])) * 512)
            for (int k = 0; k < n; ++k) { w[k] = 0; for (int i = 0; i < 256; ++i) w[k] += (double)qkv[m * 4608 + h * 256 + i] / 16 * wide(kv16[AT(k) + i]); if (w[k] > best) best = w[k]; }
            for (int k = 0; k < n; ++k) { w[k] = exp(w[k] - best); all += w[k]; for (int i = 0; i < 256; ++i) want[i] += w[k] * wide(kv16[AT(k) + 256 + i]); }
            for (int i = 0; i < 256; ++i) { /* the result has 4 significant bits, and at least 2^-9 of its group's largest */
                double big = 0; for (int j = i & ~31, e = j + 32; j < e; ++j) big = fmax(big, fabs(want[j] / all));
                const float got = e4m3(q8[m * 4096 + h * 256 + i]) * ue8(qs[m * 128 + h * 8 + i / 32]);
                CHECK(fabs(got - want[i] / all) <= fabs(want[i] / all) * 0.065 + big * 0.02);
            }
        }
    }
}

static int gpu(void) {
    enum { H = LMN5_HIDDEN, ROWS = 24, S = 3 * H * 2, Q = H + H / 32 };
    int dev; r = calloc(1, sizeof *r); CHECK(r && (r->lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL)));
#define X(name, args) CHECK(*(void **)&r->name = dlsym(r->lib, #name));
    RDRIVER(X)
#undef X
    CHECK(!r->cuInit(0) && !r->cuDeviceGet(&dev, 0) && !r->cuCtxCreate_v2(&r->ctx, 0, dev) && !r->cuModuleLoadData(&r->mod, linfer_mistral5_ptx));
    CHECK(!r->cuModuleGetFunction(&r->k[M5K_wide_write_read], r->mod, "k_m5_wide_write_read") && !r->cuStreamCreate(&r->s, 0));
    Dev base = fill16(ROWS * 3 * H), up = fill(ROWS * H), extra = fill(ROWS * H), w = fill(3), ret = fill(3), rd = fill(3), nw = fill(H), u = fill(H), zero = 0;
    unit(u);
    float a[ROWS]; for (int m = 0; m < ROWS; ++m) a[m] = (float)(m % 3) / 2; /* 0, 0.5 and 1 side by side */
    Dev al = room(sizeof a), one = room(4), st[3], f[3], q[3]; CHECK(!r->cuMemcpyHtoD_v2(al, a, sizeof a));
    for (int i = 0; i < 3; ++i) { st[i] = room(ROWS * S); f[i] = room(ROWS * H * 4); q[i] = room(ROWS * Q); CHECK(!r->cuMemcpyDtoDAsync_v2(st[i], base, ROWS * S, r->s)); }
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
    /* an update stored as BF16 is the same update */
    static uint32_t wide_up[ROWS * H]; static uint16_t half_up[ROWS * H]; CHECK(!r->cuMemcpyDtoH_v2(wide_up, up, sizeof wide_up));
    for (int i = 0; i < ROWS * H; ++i) { half_up[i] = (uint16_t)(wide_up[i] >> 16); wide_up[i] &= 0xffff0000u; }
    Dev up16 = room(sizeof half_up); CHECK(!r->cuMemcpyHtoD_v2(up16, half_up, sizeof half_up) && !r->cuMemcpyHtoD_v2(up, wide_up, sizeof wide_up));
    for (int i = 0; i < 2; ++i) {
        CHECK(!r->cuMemcpyDtoDAsync_v2(st[i], base, ROWS * S, r->s));
        RUN(wide_write_read, 256, ROWS, 1, P(st[i]), P(i ? up16 : up), P(extra), &w, &ret, P(u), P(al), &rd, &nw, P(f[i]), P(q[i]), P(q[i] + (uint64_t)ROWS * H), &zero, &zero, &zero, &zero, &zero, &(int32_t){ i ? 3 : 1 }, &(int32_t){ ROWS });
        CHECK(!r->cuMemcpyDtoH_v2(h[i], st[i], ROWS * S) && !r->cuMemcpyDtoH_v2(h[i] + ROWS * S, f[i], ROWS * H * 4) && !r->cuMemcpyDtoH_v2(h[i] + ROWS * (S + H * 4), q[i], ROWS * Q));
    }
    CHECK(!memcmp(h[0], h[1], sizeof h[0]));
    shortlist(); sums(); product(); convolution(); attention(); crowd(); few(); screen();
    puts("rows of mixed strength equal single rows, strength 0 equals no steering");
    return 0;
}

int main(int c, char **v) { return c > 1 && !strcmp(v[1], "gpu") ? gpu() : host(); }
