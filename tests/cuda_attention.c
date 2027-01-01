/* The attention kernels of prompt chunks (k_attnw, k_attnw_i8) against the usual ones (k_attn, k_attn_i8) on a GPU: every output must have the same bits. k_attn_i8 and its form for parallel chats also against plain C. No model. */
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

/* k_attn_i8 and k_attn_par_i8 against the same attention in plain C and double precision: plain, quantized and rotated outputs, shifted positions (off), three chats in slots. */
static int reference(int *cases) {
    enum { MP = 2400, ROWS = 3, SLOTS = 5, HEADS = 16, D = 256, BY = MP * 520 }; static const int at[] = { 0, 1, 30, 31, 32, 254, 255, 256, 700, 2300 }, slot[ROWS] = { 3, 1, 4 }; static const float sharp[] = { .01f, 1, 6 };
    float *rp = malloc((MP + 64) * 256), *qg = malloc(ROWS * HEADS * 512 * 4), *o = malloc(ROWS * HEADS * D * 4); uint8_t *qa = malloc(ROWS * 64 * RQA), *u[2][ROWS], *big = malloc((size_t)SLOTS * BY); double *score = malloc(MP * sizeof *score), *want = malloc(ROWS * HEADS * D * sizeof *want); CHECK(rp && qg && o && qa && big && score && want); int wrong = 0; float qn[D];
    memset(big, 0x42, (size_t)SLOTS * BY); /* other slots: junk */
    for (int p = 0; p < MP + 64; ++p) for (int k = 0; k < 32; ++k) { const double t = p / pow(1e6, k / 32.); rp[64 * p + 2 * k] = (float)cos(t); rp[64 * p + 2 * k + 1] = (float)sin(t); }
    for (int i = 0; i < ROWS * HEADS * 512; ++i) qg[i] = rnd();
    for (int i = 0; i < D; ++i) qn[i] = .5f * rnd();
    Dev ro = r_new(r, (MP + 64) * 256), q = r_new(r, ROWS * HEADS * 512 * 4), n = r_new(r, sizeof qn), out = r_new(r, ROWS * HEADS * D * 4), qo = r_new(r, ROWS * 64 * RQA), st = r_new(r, sizeof(RStep)), row = r_new(r, ROWS * sizeof(RRow)), one[2], all[2]; CHECK(!r->err[0]);
    DO(cuMemcpyHtoD_v2(ro, rp, (MP + 64) * 256)); DO(cuMemcpyHtoD_v2(q, qg, ROWS * HEADS * 512 * 4)); DO(cuMemcpyHtoD_v2(n, qn, sizeof qn));
    for (int round = 0; round < 3; ++round) {
        for (int z = 0; z < 2; ++z) { /* codes [position, key head, 256], then scales [position, key head]; in `all` every chat has its own values and its slot in both parts */
            for (int k = 0; k < ROWS; ++k) { uint8_t *c = u[z][k] = malloc(BY); CHECK(c); for (int x = 0; x < MP * 512; ++x) c[x] = (uint8_t)(int8_t)(127 * rnd());
                float *f = (float *)(c + MP * 512); for (int x = 0; x < 2 * MP; ++x) f[x] = (z ? 3 : sharp[round]) * (1.1f + rnd()) / 127;
                memcpy(big + (size_t)slot[k] * MP * 512, c, MP * 512); memcpy(big + (size_t)SLOTS * MP * 512 + (size_t)slot[k] * MP * 8, f, MP * 8); }
            one[z] = r_new(r, BY); all[z] = r_new(r, (size_t)SLOTS * BY); CHECK(!r->err[0]); DO(cuMemcpyHtoD_v2(one[z], u[z][0], BY)); DO(cuMemcpyHtoD_v2(all[z], big, (size_t)SLOTS * BY)); }
        for (int a = 0; a < 10; ++a) for (int par = 0; par < 2; ++par) { /* one chat (the first) with three tokens, or three chats with one token each */
            for (int m = 0; m < ROWS; ++m) for (int h = 0; h < HEADS; ++h) { const float *x = qg + (m * HEADS + h) * 512; double v[D], w[D], sq = 0, top = -1e300, sum = 0, *y = want + (m * HEADS + h) * D; const int pos = at[a] + m;
                for (int i = 0; i < D; ++i) sq += (double)x[i] * x[i];
                for (int i = 0; i < D; ++i) { v[i] = w[i] = x[i] / sqrt(sq / 256 + 1e-6) * (1 + (double)qn[i]); y[i] = 0; }
                for (int i = 0; i < 32; ++i) { const double co = rp[64 * pos + 2 * i], si = rp[64 * pos + 2 * i + 1]; w[i] = v[i] * co - v[i + 32] * si; w[i + 32] = v[i + 32] * co + v[i] * si; }
#define CODE(z, p) ((const int8_t *)u[z][par ? m : 0] + ((p) * 2 + h / 8) * 256)
#define SCALE(z, p) ((const float *)(u[z][par ? m : 0] + MP * 512))[(p) * 2 + h / 8]
                for (int p = 0; p <= pos; ++p) { double d = 0; for (int i = 0; i < D; ++i) d += w[i] * CODE(0, p)[i]; score[p] = d * SCALE(0, p) / 16; top = fmax(top, score[p]); }
                for (int p = 0; p <= pos; ++p) { const double e = exp(score[p] - top); sum += e; for (int i = 0; i < D; ++i) y[i] += e * SCALE(1, p) * CODE(1, p)[i]; }
                for (int i = 0; i < D; ++i) y[i] = y[i] / sum / (1 + exp(-(double)x[256 + i])); }
            for (int form = 0; form < 3; ++form) { /* plain, quantized, rotated and quantized */
                int off = a % 2 ? 1 : 0, mp = MP, slots = SLOTS, rot = form == 2, M = ROWS, bad = 0; Dev to = form ? qo : 0; const RStep h = { at[a] - off, 0, 0 }; RRow w[ROWS]; for (int m = 0; m < ROWS; ++m) w[m] = (RRow){ { at[a] + m, 0, 0 }, slot[m], 0, 1 };
                DO(cuMemcpyHtoD_v2(st, &h, sizeof h)); DO(cuMemcpyHtoD_v2(row, w, sizeof w)); DO(cuMemsetD8_v2(out, 0xff, ROWS * HEADS * D * 4)); DO(cuMemsetD8_v2(qo, 0xff, ROWS * 64 * RQA));
                if (par) r_go(r, RK_attnpi8, 16, M, 256, (void *[]){ &q, &n, &all[0], &all[1], &out, &row, &ro, &mp, &slots, &to, &rot }); else r_go(r, RK_attni8, 16, M, 256, (void *[]){ &q, &n, &one[0], &one[1], &out, &st, &off, &ro, &mp, &to, &rot });
                DO(cuStreamSynchronize(r->s)); CHECK(!r->err[0]); DO(cuMemcpyDtoH_v2(o, out, ROWS * HEADS * D * 4)); DO(cuMemcpyDtoH_v2(qa, qo, ROWS * 64 * RQA));
                for (int g = 0; g < ROWS * 64; ++g) { double v[64], top = 0; for (int i = 0; i < 64; ++i) { const double *y = want + g * 64; v[i] = y[i]; if (rot) { v[i] = 0; for (int k = 0; k < 64; ++k) v[i] += __builtin_parity(i & k) ? -y[k] : y[k]; v[i] /= 8; } top = fmax(top, fabs(v[i])); }
                    if (!form) { for (int i = 0; i < 64; ++i) bad |= !(fabs(o[g * 64 + i] - v[i]) <= 2e-4); continue; }
                    /* QA: bytes x[32h + 8b + k] at 32h + 4k + b, bytes x[8(n / 2) + 2b + n % 2] at 64 + 4n + b, scale, sum, bound on the norm */
                    const uint8_t *q8 = qa + g * RQA; float xs, norm; int32_t sum, s1 = 0, s2 = 0; memcpy(&xs, q8 + 128, 4); memcpy(&sum, q8 + 132, 4); memcpy(&norm, q8 + 136, 4); bad |= !(fabs(xs - top / 127) <= 2e-4 / 127);
                    for (int i = 0; i < 64; ++i) { const int x = (int8_t)q8[i / 32 * 32 + 4 * (i % 8) + i % 32 / 8]; s1 += x; s2 += x * x; bad |= !(fabs(x * (double)xs - v[i]) <= 2e-4 + .5001 * top / 127) || x != (int8_t)q8[64 + 4 * (i / 8 * 2 + i % 2) + i % 8 / 2]; }
                    bad |= sum != s1 || !(norm >= sqrt(s2) * xs && norm <= sqrt(s2) * xs * 1.0001); }
                ++*cases; if (bad) { ++wrong; printf("against plain C: position %d, %s, form %d: wrong values\n", at[a], par ? "parallel chats" : "one chat", form); }
            }
        }
        for (int k = 0; k < ROWS; ++k) { free(u[0][k]); free(u[1][k]); }
    }
    free(rp); free(qg); free(o); free(qa); free(big); free(score); free(want); return wrong;
}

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
    wrong += reference(&cases);
    free(a); free(b); free(w); CHECK(!linfer_resident_close(r)); r = NULL;
    printf("cuda attention: %d of %d cases differ\n", wrong, cases); return wrong != 0;
}
