/* The two-stage output head against the full product on a GPU: random and crafted matrices, no model. */
#include "../cuda/resident.h"
#include <math.h>

static LinferResident *r;
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s [%s]\n", __FILE__, __LINE__, #x, r ? r->err : ""); exit(1); } } while (0)
#define DO(call) CHECK(!r->call)
enum { G = RH / 64, ROWS = 6, TILE = 4224, NT = RVOCAB / 64 }; /* tile rows with crafted content; all others repeat one random tile row */
static const int place[ROWS] = { 0, 1, 487, 488, 2000, NT - 1 };
static uint8_t tile[ROWS][G][64][64]; static uint16_t scale[ROWS][G][64]; static int8_t code[RSTEP][G][64]; static float xs[RSTEP][G];
static uint64_t state = 88172645463325252ull; static uint32_t rnd(void) { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return (uint32_t)(state >> 20); }
static int wrong;

static void encode(int k, uint8_t *o) { /* one row of tiles in the container's order: 8 bit planes of 8 bytes per row, then the scales */
    memset(o, 0, G * TILE);
    for (int g = 0; g < G; ++g, o += TILE) { memcpy(o + 4096, scale[k][g], 128); for (int i = 0; i < 64; ++i) for (int c = 0; c < 64; ++c) for (int b = 0; b < 8; ++b) o[i * 64 + b * 8 + c / 8] |= (uint8_t)((tile[k][g][i][c] >> b & 1) << c % 8); }
}
static void derive(int at, int n) { /* what linfer_resident_open does with the output matrix */
    const Dev w = r->head.w + (uint64_t)at * G * TILE;
    r_tiles(r, RK_repack8, w, TILE, 0, 0, (uint64_t)n * G); r_tiles(r, RK_headc, w, TILE, r->headc + (uint64_t)at * G * RHCT, RHCT, (uint64_t)n * G); DO(cuStreamSynchronize(r->s)); CHECK(!r->err[0]);
}
static void write_all(void) { static uint8_t o[G * TILE]; for (int k = 0; k < ROWS; ++k) { encode(k, o); DO(cuMemcpyHtoD_v2(r->head.w + (uint64_t)place[k] * sizeof o, o, sizeof o)); derive(place[k], 1); } }
static void activations(int M) {
    static uint32_t buf[RSTEP * G][RQA / 4]; memset(buf, 0, sizeof buf);
    for (int m = 0; m < M; ++m) for (int g = 0; g < G; ++g) { uint32_t *q = buf[m * G + g]; int8_t *p = (int8_t *)q, *b = (int8_t *)(q + 16); int sum = 0, e = 0;
        for (int c = 0; c < 64; ++c) { const int8_t x = code[m][g][c]; sum += x; e += x * x; p[32 * (c / 32) + 4 * (c % 8) + c % 32 / 8] = x; b[8 * (c / 8) + 4 * (c & 1) + c % 8 / 2] = x; }
        const float n = sqrtf((float)e) * xs[m][g] * 1.00001f; memcpy(q + 32, &xs[m][g], 4); q[33] = (uint32_t)sum; memcpy(q + 34, &n, 4); }
    DO(cuMemcpyHtoD_v2(r->qp, buf, sizeof buf));
}
static long scored;
static void compare(const char *what, int M) {
    int32_t a[RSTEP], b[RSTEP], n; write_all(); activations(M);
    r_head(r, M, 0); DO(cuStreamSynchronize(r->s)); DO(cuMemcpyDtoH_v2(a, r->amax, 4 * M)); DO(cuMemcpyDtoH_v2(&n, r->cnt, 4)); scored += n;
    r_head(r, M, 1); DO(cuStreamSynchronize(r->s)); DO(cuMemcpyDtoH_v2(b, r->amax, 4 * M)); CHECK(!r->err[0]);
    int bad = 0; for (int m = 0; m < M; ++m) if (a[m] != b[m]) { float s; DO(cuMemcpyDtoH_v2(&s, r->lg + ((uint64_t)m * RVOCAB + b[m]) * 4, 4)); if (!bad) printf("%s: token %d of %d: head %d, full product %d (score %g)\n", what, m, M, a[m], b[m], s); bad = 1; }
    wrong += bad;
}
static double half_value(uint16_t h) { const double m = (h & 1023) / 1024. + 1; return ldexp(h & 0x8000 ? -m : m, (h >> 10 & 31) - 15); }
static void layout(void) { /* the full product itself, against plain arithmetic */
    static const int row[4] = { 0, 31, 32, 63 };
    for (int k = 0; k < ROWS; ++k) for (int i = 0; i < 4; ++i) { double s = 0, t = 0; float x;
        for (int g = 0; g < G; ++g) { int d = 0; for (int c = 0; c < 64; ++c) d += (tile[k][g][row[i]][c] - 128) * code[0][g][c]; const double v = half_value(scale[k][g][row[i]]) * xs[0][g] * d; s += v; t += fabs(v); }
        DO(cuMemcpyDtoH_v2(&x, r->lg + (uint64_t)(place[k] * 64 + row[i]) * 4, 4)); CHECK(fabs(x - s) <= 1e-5 * t); }
}
static uint16_t half(void) { return (uint16_t)((rnd() & 1) << 15 | (8 + rnd() % 6) << 10 | (rnd() & 1023)); } /* 2^-7 to 2^-2 */
static void random_case(float unit) {
    for (int k = 0; k < ROWS; ++k) for (int g = 0; g < G; ++g) for (int i = 0; i < 64; ++i) { scale[k][g][i] = half(); for (int c = 0; c < 64; ++c) tile[k][g][i][c] = (uint8_t)rnd(); }
    for (int m = 0; m < RSTEP; ++m) for (int g = 0; g < G; ++g) { xs[m][g] = unit * (float)(1 + rnd() % 1000) / 1000; for (int c = 0; c < 64; ++c) code[m][g][c] = (int8_t)((int)(rnd() % 255) - 127); }
}
static void align(int k, int row, int m, int low) { /* a row along token m: its score is large; with `low` its low nibbles follow the token too, where the bound is tight */
    for (int g = 0; g < G; ++g) { scale[k][g][row] = (uint16_t)(half() & 0x7fff); for (int c = 0; c < 64; ++c) { const int up = code[m][g][c] >= 0; tile[k][g][row][c] = (uint8_t)((up ? 12 : 3) << 4 | (7 + up + (low ? up ? 7 : -7 : 0))); } }
}

static void background(void) { /* every tile row becomes a copy of crafted row 0 */
    uint8_t *all = malloc((size_t)NT * G * TILE); CHECK(all); encode(0, all); for (int t = 1; t < NT; ++t) memcpy(all + (size_t)t * G * TILE, all, G * TILE);
    DO(cuMemcpyHtoD_v2(r->head.w, all, (size_t)NT * G * TILE)); free(all); derive(0, NT);
}

int main(void) {
    r = calloc(1, sizeof *r); CHECK(r); int dev; CHECK(r->lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL));
#define X(name, args) CHECK(*(void **)&r->name = dlsym(r->lib, #name));
    RDRIVER(X)
#undef X
    DO(cuInit(0)); DO(cuDeviceGet(&dev, 0)); DO(cuCtxCreate_v2(&r->ctx, 0, dev)); r_kernels(r); CHECK(!r->err[0]); DO(cuStreamCreate(&r->s, 0));
    r->head = (RMat){ r_new(r, (uint64_t)NT * G * TILE), RVOCAB, G, 8, -128.f }; r->headc = r_new(r, (uint64_t)NT * G * RHCT); r->qp = r_new(r, RSTEP * G * RQA);
    r->lg = r_new(r, 4ull * RSTEP * RVOCAB); r->ub = r_new(r, 4ull * RSTEP * RVOCAB); r->ba = r_new(r, 4 * RSTEP * NT); r->bv = r_new(r, 4 * RSTEP * NT); r->bi = r_new(r, 4 * RSTEP * NT); r->list = r_new(r, 4 * RVOCAB);
    r->amax = r_new(r, 4 * RSTEP); r->thr = r_new(r, 4 * RSTEP); r->cnt = r_new(r, 4); CHECK(!r->err[0]);
    random_case(1); for (int g = 0; g < G; ++g) for (int i = 0; i < 64; ++i) scale[0][g][i] = (uint16_t)(scale[0][g][i] - (5 << 10)); /* the background has small scales */
    background();
    static const int width[] = { 1, 2, 3, 4, 8 }; const uint16_t nan = 0x7e00, inf = 0x7c00;
    for (int i = 0; i < 40; ++i) { random_case(i % 4 == 3 ? 1e-4f : 1); compare("random", width[i % 5]); if (!i) layout(); }
    for (int i = 0; i < 20; ++i) { /* a NaN row in lane 0 of a tile whose other lanes hold the winner */
        random_case(1); const int k = i % ROWS, M = width[i / 4 % 5]; for (int m = 0; m < M; ++m) align(k, 1 + 7 * m, m, 0);
        scale[k][rnd() % G][0] = nan; if (i & 1) for (int j = 0; j < 64; j += 9) scale[(k + 1) % ROWS][3][j] = nan; compare("NaN row", M); }
    for (int i = 0; i < 20; ++i) { /* infinite scale: the coarse score is infinite, the exact one inf * 0 = NaN, and the row leads its tile */
        random_case(1); const int k = i % ROWS, M = width[i / 4 % 5];
        for (int m = 0; m < M; ++m) { align((k + (i & 1)) % ROWS, 1 + 7 * m, m, 0); int n = 0; for (int c = 0; c < 64; ++c) n += code[m][5][c]; if (n <= 0) for (int c = 0; c < 64; ++c) code[m][5][c] = (int8_t)(c % 3 + 1); }
        scale[k][5][0] = inf; memset(tile[k][5][0], 128, 64); compare("infinite scale, NaN score", M); }
    for (int i = 0; i < 20; ++i) { /* the other way round: the coarse score is inf * 0 = NaN, the exact one +inf and the winner */
        random_case(1); const int k = i % ROWS, M = width[i / 4 % 5]; for (int m = 0; m < M; ++m) { align((k + 1) % ROWS, 3, m, 0); for (int c = 0; c < 64; ++c) code[m][5][c] = (int8_t)(c & 1 ? -9 : 9); }
        scale[k][5][17] = inf; for (int c = 0; c < 64; ++c) tile[k][5][17][c] = (uint8_t)(128 + (c & 1 ? 2 : 11)); compare("infinite winner", M); }
    for (int i = 0; i < 10; ++i) { random_case(1); const int M = 1 + i % 8; xs[i % M][i] = i & 1 ? NAN : INFINITY; compare("NaN or infinite activation", M); }
    for (int i = 0; i < 10; ++i) { random_case(1); for (int m = 0; m < 3; ++m) { align(4, 40 - m, m, i & 1); for (int g = 0; g < G; ++g) for (int k = 0; k < ROWS; k += 1 + i % 3) { memcpy(tile[k][g][50 + m], tile[4][g][40 - m], 64); scale[k][g][50 + m] = scale[4][g][40 - m]; } } compare("ties", 3); }
    for (int i = 0; i < 2; ++i) { random_case(1); for (int m = 0; m < 2; ++m) memset(code[m], 0, sizeof code[m]); compare("all scores zero", 2); }
    for (int i = 0; i < 20; ++i) { /* scores of -inf, in one row or in every crafted one, and finite scores beyond 1e30 of both signs */
        random_case(i & 1 ? 1e33f : 1); const int M = width[i / 4 % 5]; for (int k = 0; k < ROWS; ++k) for (int j = 0; j < 64; j += i & 2 ? 1 : 17) scale[k][7][j] = i & 1 ? half() : 0xfc00;
        compare("infinite or huge scores", M); }
    memset(scale, 0, sizeof scale); background(); /* from here on only the crafted rows score */
    for (int i = 0; i < 60; ++i) { /* large terms that cancel: half of the groups against the token, tight low nibbles, near copies of the winner */
        random_case(powf(10, (float)(i % 10))); const int M = width[i % 5];
        for (int m = 0; m < M; ++m) for (int k = 0; k < ROWS; ++k) { align(k, 8 + m, m, i & 1);
            for (int g = 0; g < G; g += 2) { scale[k][g + 1][8 + m] = scale[k][g][8 + m] = 0x3000; memcpy(code[m][g + 1], code[m][g], 64); xs[m][g + 1] = xs[m][g];
                for (int c = 0; c < 64; ++c) tile[k][g + 1][8 + m][c] = (uint8_t)(255 - tile[k][g][8 + m][c]);
                tile[k][g][8 + m][rnd() % 64] ^= (uint8_t)(1 + rnd() % 3); } }
        for (int k = 0; k < ROWS; ++k) for (int g = 0; g < G; ++g) for (int j = 0; j < 64; ++j) if (j < 8 || j >= 8 + M) scale[k][g][j] = 0;
        compare("cancelling terms", M); }
    CHECK(!linfer_resident_close(r)); r = NULL; if (wrong) { printf("cuda output head: %d of 202 cases differ\n", wrong); return 1; }
    printf("cuda output head: ok, 202 cases, %ld rows scored exactly\n", scored); return 0;
}
