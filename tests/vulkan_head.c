/* The two-stage output head against the full product on a Vulkan device: random and crafted matrices, no model. argv[1]: loader or driver library. */
#define _GNU_SOURCE
#include "../vulkan/resident.h"

static LinferVulkan *r;
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s [%s]\n", __FILE__, __LINE__, #x, r ? r->err : ""); exit(1); } } while (0)
enum { G = VH / 64, ROWS = 6 }; /* tile rows with crafted content; all others repeat one random tile */
static const int place[ROWS] = { 0, 1, 487, 488, 2000, VVOCAB / 64 - 1 }; /* both sides of a cut between buffers, first and last */
static uint8_t (*tile)[G][64][64]; static uint16_t (*scale)[G][64]; static int8_t code[VSTEP][G][64]; static float xs[VSTEP][G]; static VTensor head;
static uint64_t state = 88172645463325252ull; static uint32_t rnd(void) { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return (uint32_t)(state >> 20); }
static void write_row(int k, int at) { /* one row of 32 tiles in the order of v_unplane */
    for (int g = 0; g < G; ++g) { uint8_t o[4224]; for (int i = 0; i < 64; ++i) for (int c = 0; c < 64; ++c) o[i * 64 + 32 * (c >> 5) + 4 * (c & 7) + (c >> 3 & 3)] = tile[k][g][i][c];
        for (int i = 0; i < 64; ++i) memcpy(o + 4096 + 2 * i, &scale[k][g][i], 2);
        v_split(o, v_tile(r, &head, (uint64_t)at * G + g)); }
}
static void activations(int M) {
    for (int m = 0; m < M; ++m) for (int g = 0; g < G; ++g) { uint32_t *q = (uint32_t *)(void *)r->S.p + r->qpl + (m * G + g) * 36; int8_t *b = (int8_t *)(q + 16); int sum = 0; memset(q, 0, 144);
        for (int c = 0; c < 64; ++c) { b[32 * (c >> 5) + 16 * (c & 1) + (c % 32 >> 1)] = code[m][g][c]; sum += code[m][g][c]; }
        memcpy(q + 32, &xs[m][g], 4); q[33] = (uint32_t)sum; }
}
static long rows_scored;
static int compare(const char *what, int M) {
    int32_t a[VSTEP], b[VSTEP]; activations(M);
    for (int full = 0; full < 2; ++full) { VProg p = { .key = 0 }; v_begin(r, &p); if (!full) v_pick(r, M); else { v_gemm(r, r->head, 1, r->qpl, 32, r->lg, VVOCAB, M, V_TO_S); v_barrier(r, 0); const uint32_t arg[] = { r->lg, VVOCAB, r->h_out, 0, 0 }; v_weights(r, 0); v_dispatch(r, VP_ARGMAX, M, 1, 5, arg); v_barrier(r, 1); }
        v_end(r); r->tmp = p; v_submit(r, p.c[0], 1); v_done(r); CHECK(!r->err[0]); for (int m = 0; m < M; ++m) (full ? b : a)[m] = (int32_t)r->hi[r->h_out + 2 * m];
        for (int i = 0; !full && i < 8; ++i) rows_scored += ((uint32_t *)(void *)r->S.p)[r->hargs + 4 * i + 3]; }
    int bad = 0; for (int m = 0; m < M; ++m) if (a[m] != b[m]) { printf("%s: token %d of %d: head %d, full product %d (score %g)\n", what, m, M, a[m], b[m], ((float *)(void *)r->S.p)[r->lg + (size_t)m * VVOCAB + b[m]]); bad = 1; }
    return bad;
}
static uint16_t half(void) { return (uint16_t)((rnd() & 1) << 15 | (8 + rnd() % 6) << 10 | (rnd() & 1023)); } /* 2^-7 to 2^-2 */
static void random_case(float unit) {
    for (int k = 0; k < ROWS; ++k) for (int g = 0; g < G; ++g) for (int i = 0; i < 64; ++i) { scale[k][g][i] = half(); for (int c = 0; c < 64; ++c) tile[k][g][i][c] = (uint8_t)rnd(); }
    for (int m = 0; m < VSTEP; ++m) for (int g = 0; g < G; ++g) { xs[m][g] = unit * (float)(1 + rnd() % 1000) / 1000; for (int c = 0; c < 64; ++c) code[m][g][c] = (int8_t)((int)(rnd() % 255) - 127); }
}
static void align(int k, int row, int m, int sign, int low) { /* a row along token m: its score is large and has a sign; low nibbles along it too, where the bound is tight */
    for (int g = 0; g < G; ++g) { scale[k][g][row] = (uint16_t)(half() & 0x7fff); for (int c = 0; c < 64; ++c) { const int s = code[m][g][c] < 0 ? -sign : sign; tile[k][g][row][c] = (uint8_t)((s > 0 ? 12 : 3) << 4 | (7 + (s > 0) + (low ? s > 0 ? 7 : -7 : 0))); } }
}
static void write_all(void) { for (int k = 0; k < ROWS; ++k) write_row(k, place[k]); }

int main(int argc, char **argv) {
    CHECK(argc == 2); r = v_new(); CHECK(r && (r->lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL)));
    PFN_vkGetInstanceProcAddr gi; *(void **)&gi = dlsym(r->lib, "vkGetInstanceProcAddr"); if (!gi) *(void **)&gi = dlsym(r->lib, "vk_icdGetInstanceProcAddr");
    CHECK(gi && !v_device(r, gi)); head = (VTensor){ .cols = VH, .w = 0 }; r->head = (VMat){ 0, VVOCAB, G, 8, 1 };
    uint64_t *s = &r->sused, *h = &r->hused; r->qpl = v_take(s, VSTEP * 32 * 36); r->lg = v_take(s, (uint64_t)VSTEP * VVOCAB); r->hnrm = v_take(s, VSTEP * 32); r->hbest = v_take(s, 2 * VSTEP * VVOCAB / 64); r->hwin = v_take(s, 2 * VSTEP * VVOCAB / 64); r->hthr = v_take(s, 2 * VSTEP); r->hlist = v_take(s, VVOCAB); r->hargs = v_take(s, 4 * VPIECES); r->h_out = v_take(h, 2 * VSTEP);
    r->S = v_buffer(r, r->sused * 4, 0); r->Hb = v_buffer(r, r->hused * 4, 1); r->E[0] = v_buffer(r, 4096, 0); CHECK(!r->err[0]); r->hf = (float *)(void *)r->Hb.p; r->hi = (uint32_t *)(void *)r->Hb.p;
    uint32_t left = VVOCAB / 64; const uint32_t per = VPIECE / (G * VST); for (int c = 0; left; ++c) { const uint32_t n = left < per ? left : per; r->wused[c] = (uint64_t)n * G * VST; r->W[c] = v_buffer(r, r->wused[c], 0); left -= n; }
    for (int i = 0; i < VPIECES; ++i) { v_bind(r, r->ws[i], 0, 0, r->W[r->wused[i] ? i : 0]); for (int c = 0; c < VBANKS; ++c) v_bind(r, r->ws[i], 1, c, r->E[0]); v_bind(r, r->ws[i], 2, 0, r->S); v_bind(r, r->ws[i], 3, 0, r->Hb); v_bind(r, r->ws[i], 4, 0, r->S); }
    CHECK(!v_pipelines(r)); tile = malloc(ROWS * sizeof *tile); scale = malloc(ROWS * sizeof *scale); CHECK(tile && scale); int bad = 0;
    random_case(1); for (int g = 0; g < G; ++g) for (int i = 0; i < 64; ++i) scale[0][g][i] = (uint16_t)(scale[0][g][i] - (5 << 10)); /* the background has small scales */
    for (int t = 0; t < VVOCAB / 64; ++t) write_row(0, t);
    const uint16_t nan = 0x7e00, inf = 0x7c00; static const int width[] = { 1, 2, 3, 4, 8 };
    for (int i = 0; i < 40; ++i) { random_case(i % 4 == 3 ? 1e-4f : 1); write_all(); bad += compare("random", width[i % 5]); }
    for (int i = 0; i < 20; ++i) { /* a NaN row in lane 0 of a tile whose other lanes hold the winner */
        random_case(1); const int k = i % ROWS, M = width[i / 4 % 5]; for (int m = 0; m < M; ++m) align(k, 1 + 7 * m, m, 1, 0); scale[k][rnd() % G][0] = nan; if (i & 1) for (int j = 0; j < 64; j += 9) scale[(k + 1) % ROWS][3][j] = nan; write_all(); bad += compare("NaN row", M); }
    for (int i = 0; i < 20; ++i) { /* infinite scale: the coarse score is infinite, the exact one inf * 0 = NaN, and the row leads its tile */
        random_case(1); const int k = i % ROWS, M = width[i / 4 % 5]; for (int m = 0; m < M; ++m) { align((k + (i & 1)) % ROWS, 1 + 7 * m, m, 1, 0); int n = 0; for (int c = 0; c < 64; ++c) n += code[m][5][c]; if (n <= 0) for (int c = 0; c < 64; ++c) code[m][5][c] = (int8_t)(c % 3 + 1); }
        scale[k][5][0] = inf; memset(tile[k][5][0], 128, 64); write_all(); bad += compare("infinite scale, NaN score", M); }
    for (int i = 0; i < 20; ++i) { /* the other way round: the coarse score is inf * 0 = NaN, the exact one +inf and the winner */
        random_case(1); const int k = i % ROWS, M = width[i / 4 % 5]; for (int m = 0; m < M; ++m) { align((k + 1) % ROWS, 3, m, 1, 0); for (int c = 0; c < 64; ++c) code[m][5][c] = (int8_t)(c & 1 ? -9 : 9); }
        scale[k][5][17] = inf; for (int c = 0; c < 64; ++c) tile[k][5][17][c] = (uint8_t)(128 + (c & 1 ? 2 : 11)); write_all(); bad += compare("infinite winner", M); }
    for (int i = 0; i < 10; ++i) { random_case(1); const int M = 1 + i % 8; xs[i % M][i] = i & 1 ? NAN : INFINITY; write_all(); bad += compare("NaN or infinite activation", M); } /* one token of several */
    for (int i = 0; i < 10; ++i) { random_case(1); for (int m = 0; m < 3; ++m) { align(4, 40 - m, m, 1, i & 1); for (int g = 0; g < G; ++g) for (int k = 0; k < ROWS; k += 1 + i % 3) { memcpy(tile[k][g][50 + m], tile[4][g][40 - m], 64); scale[k][g][50 + m] = scale[4][g][40 - m]; } } write_all(); bad += compare("ties", 3); }
    for (int i = 0; i < 2; ++i) { random_case(1); for (int m = 0; m < 2; ++m) memset(code[m], 0, sizeof code[m]); write_all(); bad += compare("all scores zero", 2); }
    for (int i = 0; i < 10; ++i) { /* every score finite and below -1e30 (e.g. ~ -1e34), unique maximum in a non-zero row */
        random_case(1); const int M = 1 + i % 8;
        for (int m = 0; m < M; ++m) for (int g = 0; g < G; ++g) { xs[m][g] = 1e31f; for (int c = 0; c < 64; ++c) code[m][g][c] = 100; }
        for (int k = 0; k < ROWS; ++k) for (int g = 0; g < G; ++g) for (int j = 0; j < 64; ++j) { scale[k][g][j] = 0x3c00; memset(tile[k][g][j], 10, 64); }
        for (int m = 0; m < M; ++m) for (int g = 0; g < G; ++g) memset(tile[3 + m % 3][g][19 + m], 60, 64); /* still negative (-68 vs -118), so score ~ -1.4e36 > -2.4e36 */
        write_all(); bad += compare("all scores below -1e30", M); }
    for (int i = 0; i < 4; ++i) { /* all -infinity, or all NaN except one row <= -1e30 */
        random_case(1); for (int m = 0; m < 3; ++m) for (int g = 0; g < G; ++g) { xs[m][g] = i < 2 ? INFINITY : 1e31f; for (int c = 0; c < 64; ++c) code[m][g][c] = 64; }
        for (int k = 0; k < ROWS; ++k) for (int g = 0; g < G; ++g) for (int j = 0; j < 64; ++j) { scale[k][g][j] = i < 2 ? 0xbc00 : nan; memset(tile[k][g][j], 200, 64); }
        if (i == 3) for (int g = 0; g < G; ++g) { scale[4][g][23] = 0xbc00; memset(tile[4][g][23], 200, 64); }
        write_all(); bad += compare("all -inf or NaN", 3); }
    for (int i = 0; i < 60; ++i) { /* large terms that cancel: half of the groups against the token, tight low nibbles, near copies of the winner */
        random_case(powf(10, (float)(i % 10))); const int M = width[i % 5]; for (int m = 0; m < M; ++m) for (int k = 0; k < ROWS; ++k) { align(k, 8 + m, m, 1, i & 1);
            for (int g = 0; g < G; g += 2) { scale[k][g + 1][8 + m] = scale[k][g][8 + m] = 0x3000; memcpy(code[m][g + 1], code[m][g], 64); xs[m][g + 1] = xs[m][g]; for (int c = 0; c < 64; ++c) tile[k][g + 1][8 + m][c] = (uint8_t)(255 - tile[k][g][8 + m][c]); tile[k][g][8 + m][rnd() % 64] ^= (uint8_t)(1 + rnd() % 3); } }
        for (int k = 0; k < ROWS; ++k) for (int g = 0; g < G; ++g) for (int j = 0; j < 64; ++j) if (j < 8 || j >= 8 + M) scale[k][g][j] = 0;
        write_all(); bad += compare("cancelling terms", M); }
    CHECK(!linfer_vulkan_close(r)); r = NULL; free(tile); free(scale); if (bad) { printf("vulkan output head: %d of 196 cases differ\n", bad); return 1; }
    printf("vulkan output head: ok, 196 cases, %ld rows scored exactly\n", rows_scored); return 0;
}
