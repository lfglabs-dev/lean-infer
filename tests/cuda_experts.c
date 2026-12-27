/* The expert kernels of prompt chunks (k_items, k_expertw) against the one-hit kernel k_expert on a GPU: every output must have the same bits. No model. */
#include "../cuda/resident.h"
#include <math.h>

static LinferResident *r;
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s [%s]\n", __FILE__, __LINE__, #x, r ? r->err : ""); exit(1); } } while (0)
#define DO(call) CHECK(!r->call)
enum { E = 8, HITS = RCHUNK * RTK }; /* experts with random weights; the hits choose among them */
static uint64_t state = 88172645463325252ull; static uint32_t rnd(void) { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return (uint32_t)(state >> 20); }
static float ref_e2m1(uint32_t c) { static const float t[8] = { 0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f }; return (c & 8u) ? -t[c & 7u] : t[c & 7u]; }
static float ref_ue4m3(uint8_t b) { uint32_t e = (b >> 3) & 15u, m = b & 7u; return e ? ldexpf((float)(8u + m), (int)e - 10) : ldexpf((float)m, -9); }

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
        if (bits == 7) r_tiles(r, RK_repack7, W, 2432, 0, 0, (uint64_t)E * nt);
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
            if (bits == 7) {
                DO(cuMemsetD8_v2(Y, 0xff, 4 * out));
                void *tc_arg[] = { &W, &pitch, &rows, &groups, &off, &T, &Q, &per, &Y };
                r_go(r, RK_exwtc7, rows / 64, M * RTK < RGI ? M * RTK : RGI, 128, tc_arg);
                DO(cuStreamSynchronize(r->s)); CHECK(!r->err[0]);
                float *tc_out = malloc(4 * out); CHECK(tc_out);
                DO(cuMemcpyDtoH_v2(tc_out, Y, 4 * out));
                int tc_bad = 0;
                for (size_t i = 0; i < (size_t)n * rows; ++i) {
                    if (!isfinite(tc_out[i]) || fabsf(a[i] - tc_out[i]) > 1e-3f * (1.f + fabsf(a[i]))) { tc_bad = 1; break; }
                }
                ++cases; if (tc_bad) { ++wrong; printf("7 bits tc7, %s, %d tokens: outputs differ\n", down ? "down" : "gate and up", M); }
                free(tc_out);
            }
            if (bits == 7 && c == 0) {
                /* Independent scalar CPU E2M1 + UE4M3 oracle on pre-repack w vs repacked GPU output a */
                int ex = sel[0];
                for (int row = 0; row < 64; ++row) {
                    float ref = 0.f;
                    for (int g = 0; g < groups; ++g) {
                        const uint8_t *st = w + (size_t)ex * pitch + ((size_t)(row >> 6) * groups + g) * 2432;
                        const uint8_t *qa = q + (size_t)g * RQA;
                        float xs, s2; memcpy(&xs, qa + 128, 4); memcpy(&s2, st + 2304 + ((row & 63) >> 2) * 4, 4);
                        int8_t xq[64];
                        for (int n0 = 0; n0 < 16; ++n0) {
                            int tt = n0 >> 1, o = n0 & 1; uint32_t qw; memcpy(&qw, qa + 64 + 4 * n0, 4);
                            for (int bb = 0; bb < 4; ++bb) xq[8 * tt + 2 * bb + o] = (int8_t)((qw >> (8 * bb)) & 0xffu);
                        }
                        float gacc = 0.f;
                        for (int blk = 0; blk < 4; ++blk) {
                            float bsc = ref_ue4m3(st[2048 + (row & 63) * 4 + blk]), bdot = 0.f;
                            for (int j = 0; j < 8; ++j) {
                                uint8_t nb = st[(row & 63) * 32 + blk * 8 + j];
                                bdot += 2.f * ref_e2m1(nb & 15u) * (float)xq[blk * 16 + 2 * j]
                                      + 2.f * ref_e2m1(nb >> 4)  * (float)xq[blk * 16 + 2 * j + 1];
                            }
                            gacc += bdot * bsc;
                        }
                        ref += 0.5f * s2 * xs * gacc;
                    }
                    CHECK(fabsf(a[row] - ref) <= 1e-3f * (1.f + fabsf(ref)));
                }
            }
            for (size_t i = 0; i < (size_t)n * rows; ++i) CHECK(isfinite(a[i]));
            ++cases; if (memcmp(a, b, 4 * out)) { ++wrong; printf("%d bits, %s, %d tokens: outputs differ\n", bits, down ? "down" : "gate and up", M); }
        }
    }
    free(w); free(q); free(a); free(b); CHECK(!linfer_resident_close(r)); r = NULL;
    printf("cuda experts: %d of %d cases differ\n", wrong, cases); return wrong != 0;
}
