/* The expert kernels of prompt chunks (k_items, k_expertw) against the one-hit kernel k_expert on a GPU: every output must have the same bits. No model. */
#include "../cuda/resident.h"
#include <math.h>

static LinferResident *r;
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s [%s]\n", __FILE__, __LINE__, #x, r ? r->err : ""); exit(1); } } while (0)
#define DO(call) CHECK(!r->call)
enum { E = 8, HITS = RCHUNK * RTK }; /* experts with random weights; the hits choose among them */
static uint64_t state = 88172645463325252ull; static uint32_t rnd(void) { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return (uint32_t)(state >> 20); }

int main(void) {
    r = calloc(1, sizeof *r); CHECK(r); int dev, wrong = 0, cases = 0; CHECK(r->lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL));
#define X(name, args) CHECK(*(void **)&r->name = dlsym(r->lib, #name));
    RDRIVER(X)
#undef X
    DO(cuInit(0)); DO(cuDeviceGet(&dev, 0)); DO(cuCtxCreate_v2(&r->ctx, 0, dev)); r_kernels(r); CHECK(!r->err[0]); DO(cuStreamCreate(&r->s, 0));
    const size_t out = (size_t)HITS * RH, wmax = (size_t)E * 512 * 2432, qn = (size_t)HITS * 32 * RQA; uint8_t *w = malloc(wmax), *q = malloc(qn); float *a = malloc(4 * out), *b = malloc(4 * out); int32_t sel[HITS] = { 0 }; CHECK(w && q && a && b);
    Dev W = r_new(r, wmax), Q = r_new(r, qn), S = r_new(r, sizeof sel), T = r_new(r, 4 * RGI * 18), Y = r_new(r, 4 * out); CHECK(!r->err[0]);
    for (size_t i = 0; i < qn / RQA; ++i) { uint8_t *p = q + i * RQA; for (int k = 0; k < 128; ++k) p[k] = (uint8_t)rnd(); const float f[4] = { (float)(1 + rnd() % 1000) / 999, 0, 1, 0 }; memcpy(p + 128, f, 16); const int32_t sum = (int)(rnd() % 8001) - 4000; memcpy(p + 132, &sum, 4); }
    DO(cuMemcpyHtoD_v2(Q, q, qn));
    static const int bit_list[3] = { 2, 3, 7 };
    for (int bi = 0; bi < 3; ++bi) for (int down = 0; down < 2; ++down) { /* gate and up: 1024 x 2048, one activation row per token; down: 2048 x 512, one per hit */
        int bits = bit_list[bi];
        int32_t rows = down ? RH : 2 * REI, groups = down ? REI / 64 : RH / 64, per = down; float off = bits == 2 ? -1.5f : bits == 3 ? -4.f : 0.f; const int tile = bits == 7 ? 2432 : 512 * bits + 128, nt = rows / 64 * groups; uint64_t pitch = (uint64_t)nt * tile;
        for (int i = 0; i < E * nt; ++i) {
            uint8_t *p = w + (size_t)i * tile;
            if (bits == 7) {
                for (int k = 0; k < 2048; ++k) p[k] = (uint8_t)rnd();
                for (int k = 0; k < 256; ++k) p[2048 + k] = (uint8_t)(8 + rnd() % 64); /* valid positive UE4M3 */
                for (int k = 0; k < 16; ++k) { float s2 = 0.0625f * (float)(1 + rnd() % 8); memcpy(p + 2304 + 4 * k, &s2, 4); }
                memset(p + 2368, 0, 64);
            } else {
                for (int k = 0; k < 512 * bits; ++k) p[k] = (uint8_t)rnd();
                for (int k = 0; k < 64; ++k) { const uint16_t h = (uint16_t)((rnd() & 1) << 15 | (8 + rnd() % 6) << 10 | (rnd() & 1023)); memcpy(p + 512 * bits + 2 * k, &h, 2); }
            }
        }
        DO(cuMemcpyHtoD_v2(W, w, E * pitch));
        static const int width[] = { 9, 16, 33, 100, RCHUNK };
        for (int c = 0; c < 10; ++c) { /* few to many hits per expert: full and partial work items of every size */
            int32_t M = width[c % 5], n = M * RTK; for (int m = 0; m < M; ++m) for (int k = 0; k < RTK; ++k) sel[m * RTK + k] = c < 5 ? k : (int32_t)(rnd() % (k + 1));
            DO(cuMemcpyHtoD_v2(S, sel, sizeof sel));
            for (int wide = 0; wide < 2; ++wide) {
                DO(cuMemsetD8_v2(Y, 0xff, 4 * out)); Dev h = wide ? T : S; void *arg[] = { &W, &pitch, &rows, &groups, &off, &h, &Q, &per, &Y };
                if (wide) r_go(r, RK_items, 1, 1, 512, (void *[]){ &S, &M, &T });
                static const int kern[3][2][2] = { { { RK_gu2, RK_ex2 }, { RK_guw2, RK_exw2 } }, { { RK_gu3, RK_ex3 }, { RK_guw3, RK_exw3 } }, { { RK_gu7, RK_ex7 }, { RK_guw7, RK_exw7 } } };
                r_go(r, kern[bi][wide][down], rows / 64, wide ? RGI : n, (down ? 128 : 256) >> wide, arg);
                DO(cuStreamSynchronize(r->s)); CHECK(!r->err[0]); DO(cuMemcpyDtoH_v2(wide ? b : a, Y, 4 * out));
            }
            for (size_t i = 0; i < (size_t)n * rows; ++i) CHECK(isfinite(a[i]));
            ++cases; if (memcmp(a, b, 4 * out)) { ++wrong; printf("%d bits, %s, %d tokens: outputs differ\n", bits, down ? "down" : "gate and up", M); }
        }
    }
    free(w); free(q); free(a); free(b); CHECK(!linfer_resident_close(r)); r = NULL;
    printf("cuda experts: %d of %d cases differ\n", wrong, cases); return wrong != 0;
}
