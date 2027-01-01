/* The attention kernels of prompt chunks (k_attnw, k_attnw_i8) against the usual ones (k_attn, k_attn_i8) on a GPU: every output must have the same bits. No model. */
#include "../cuda/resident.h"
#include <math.h>
#include <time.h>

static LinferResident *r;
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s [%s]\n", __FILE__, __LINE__, #x, r ? r->err : ""); exit(1); } } while (0)
#define DO(call) CHECK(!r->call)
static uint64_t state = 88172645463325252ull;
static float rnd(void) { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return (float)((double)(state >> 11) / 4503599627370496. - 1); } /* -1 to 1 */
static Dev fill(size_t n, float scale) { float *p = malloc(4 * n); CHECK(p); for (size_t i = 0; i < n; ++i) p[i] = scale * rnd(); Dev d = r_new(r, 4 * n); CHECK(!r->err[0]); DO(cuMemcpyHtoD_v2(d, p, 4 * n)); free(p); return d; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

int main(void) {
    r = calloc(1, sizeof *r); CHECK(r); int dev, wrong = 0, cases = 0; CHECK(r->lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL));
#define X(name, args) CHECK(*(void **)&r->name = dlsym(r->lib, #name));
    RDRIVER(X)
#undef X
    DO(cuInit(0)); DO(cuDeviceGet(&dev, 0)); DO(cuCtxCreate_v2(&r->ctx, 0, dev)); r_kernels(r); CHECK(!r->err[0]); DO(cuStreamCreate(&r->s, 0));
    const size_t N = (size_t)RCHUNK * 16 * 256; float *a = malloc(4 * N), *b = malloc(4 * N), *w = malloc((RMAXPOS + 64) * 64 * 4); CHECK(a && b && w);
    for (int p = 0; p < RMAXPOS + 64; ++p) for (int k = 0; k < 32; ++k) { const double t = p / pow(1e6, k / 32.); w[64 * p + 2 * k] = (float)cos(t); w[64 * p + 2 * k + 1] = (float)sin(t); }
    Dev rope = r_new(r, (RMAXPOS + 64) * 64 * 4), out = r_new(r, 4 * N), st = r_new(r, sizeof(RStep)); CHECK(!r->err[0]); DO(cuMemcpyHtoD_v2(rope, w, (RMAXPOS + 64) * 64 * 4));
    static const int pos[] = { 0, 1, 23, 31, 32, 127, 128, 250, 511, 896, 1500, RMAXPOS - RCHUNK }, width[] = { 9, 17, 100, RCHUNK };
    for (int round = 0; round < 3; ++round) { /* flat, usual and very sharp attention */
        static const float sharp[] = { .01f, 1, 40 }; const float s = sharp[round];
        Dev q = fill(2 * N, 1), qn = fill(256, .5f), K = fill((size_t)RMAXPOS * 512, s), V = fill((size_t)RMAXPOS * 512, 3);
        for (int i = 0; i < 12; ++i) for (int j = 0; j < 4; ++j) {
            const int M = width[j]; int32_t off = 0; RStep h = { pos[i], 0, 0 }; double t[2]; DO(cuMemcpyHtoD_v2(st, &h, sizeof h));
            for (int k = 0; k < 2; ++k) {
                DO(cuMemsetD8_v2(out, 0xff, 4 * N)); DO(cuStreamSynchronize(r->s)); t[k] = now();
                if (k) r_go(r, RK_attnw, 4, M, 256, (void *[]){ &q, &qn, &K, &V, &out, &st, &rope }); else r_go(r, RK_attn, 16, M, 256, (void *[]){ &q, &qn, &K, &V, &out, &st, &off, &rope });
                DO(cuStreamSynchronize(r->s)); t[k] = now() - t[k]; CHECK(!r->err[0]); DO(cuMemcpyDtoH_v2(k ? b : a, out, 4 * N));
            }
            for (size_t x = 0; x < (size_t)M * 4096; ++x) CHECK(isfinite(a[x]));
            ++cases; if (memcmp(a, b, 4 * N)) { ++wrong; printf("position %d, %d tokens: outputs differ\n", pos[i], M); }
            if (round == 1 && j == 3 && i % 3 == 2) printf("position %4d, %d tokens: %.3f -> %.3f ms\n", pos[i], M, t[0], t[1]);
        }
    }
    { /* 8-bit keys and values: k_attnw_i8 against k_attn_i8, with noise behind the last position */
        const int mp = 40000; static const int at[] = { 0, 1, 23, 31, 32, 127, 250, 1500, 8192, 32001 }, wide[] = { 1, 8, 9, 17, 100, 127, RCHUNK }; float *rp = malloc(((size_t)mp + 64) * 256); CHECK(rp);
        for (int p = 0; p < mp + 64; ++p) for (int k = 0; k < 32; ++k) { const double t = p / pow(1e6, k / 32.); rp[64 * p + 2 * k] = (float)cos(t); rp[64 * p + 2 * k + 1] = (float)sin(t); }
        Dev ro = r_new(r, ((size_t)mp + 64) * 256); CHECK(!r->err[0]); DO(cuMemcpyHtoD_v2(ro, rp, ((size_t)mp + 64) * 256)); free(rp);
        for (int round = 0; round < 3; ++round) {
            static const float sharp[] = { .01f, 1, 40 }; Dev q = fill(2 * N, 1), qn = fill(256, .5f), c[2]; const size_t by = (size_t)mp * 520; uint8_t *u = malloc(by); CHECK(u);
            for (int z = 0; z < 2; ++z) { for (size_t x = 0; x < (size_t)mp * 512; ++x) u[x] = (uint8_t)(int8_t)(127 * rnd()); float *f = (float *)(u + (size_t)mp * 512); for (int x = 0; x < 2 * mp; ++x) f[x] = (z ? 3 : sharp[round]) * (1.1f + rnd()) / 127;
                c[z] = r_new(r, by); CHECK(!r->err[0]); DO(cuMemcpyHtoD_v2(c[z], u, by)); }
            free(u);
            for (int i = 0; i < 10; ++i) for (int j = 0; j < 7; ++j) {
                int M = wide[j], off = 0, m = mp, rot = 0; RStep h = { at[i], 0, 0 }; Dev none = 0; double t[2]; DO(cuMemcpyHtoD_v2(st, &h, sizeof h));
                for (int k = 0; k < 2; ++k) {
                    DO(cuMemsetD8_v2(out, 0xff, 4 * N)); DO(cuStreamSynchronize(r->s)); t[k] = now();
                    if (!k) r_go(r, RK_attni8, 16, M, 256, (void *[]){ &q, &qn, &c[0], &c[1], &out, &st, &off, &ro, &m, &none, &rot }); else r_go(r, RK_attnwi8, 2, M, 256, (void *[]){ &q, &qn, &c[0], &c[1], &out, &st, &ro, &m });
                    DO(cuStreamSynchronize(r->s)); t[k] = now() - t[k]; CHECK(!r->err[0]); DO(cuMemcpyDtoH_v2(k ? b : a, out, 4 * N));
                    }
                ++cases; if (memcmp(a, b, 4 * N)) { ++wrong; printf("8 bits, position %d, %d tokens: outputs differ\n", at[i], M); }
                for (size_t x = 0; x < (size_t)M * 4096; ++x) CHECK(isfinite(a[x]));
                if (round == 1 && j == 6 && i > 6) printf("8 bits, position %5d, %d tokens: %.2f -> %.2f ms\n", at[i], M, t[0], t[1]);
            }
        }
    }
    free(a); free(b); free(w); CHECK(!linfer_resident_close(r)); r = NULL;
    printf("cuda attention: %d of %d cases differ\n", wrong, cases); return wrong != 0;
}
