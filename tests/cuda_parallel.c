/* Parallel chats on a GPU, no model: the state kernels with 1 to 8 rows per chat, of which a part is rejected, and one state slot each, and a full step of 64 rows through the
   hyper-connection kernels, against one chat at a time. Every output and state must have the same bits, and nothing may be written past a buffer. */
#include "../cuda/resident.h"
#include <math.h>

static LinferResident *r;
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s [%s]\n", __FILE__, __LINE__, #x, r ? r->err : ""); exit(1); } } while (0)
#define DO(call) CHECK(!r->call)
enum { CHATS = 5, STEPS = 24, ROWS = CHATS * RSTEP, ROOM = STEPS * RSTEP, PMAX = RMAXPOS, REC = 32 * 128 * 128, PEND = RSPEND * 32 * RPU, KV = RMAXPOS * 512 };
static const int start[CHATS] = { 0, 1, 5, 130, PMAX - ROOM }, pending[CHATS] = { 0, 3, 16, 9, 15 }, slot[CHATS] = { 3, 0, 6, 1, 4 };
static uint64_t state = 88172645463325252ull; static float rnd(void) { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return (float)((int)(state >> 40) - (1 << 23)) / (1 << 23); }
static float *host; static Dev fill(size_t n) { Dev d = r_new(r, n * 4); CHECK(!r->err[0]); for (size_t i = 0; i < n; ++i) host[i] = rnd(); DO(cuMemcpyHtoD_v2(d, host, n * 4)); return d; }
static void copy(Dev to, Dev from, size_t n) { DO(cuMemcpyDtoDAsync_v2(to, from, n * 4, r->s)); }
static float x[32 * 128 * 128 * 2], y[32 * 128 * 128 * 2];
static int differ(Dev a, Dev b, size_t n) { CHECK(n <= sizeof x / 4); DO(cuStreamSynchronize(r->s)); DO(cuMemcpyDtoH_v2(x, a, n * 4)); DO(cuMemcpyDtoH_v2(y, b, n * 4)); int finite = 1; for (size_t i = 0; i < n; ++i) finite &= isfinite(x[i]) != 0; CHECK(finite); return memcmp(x, y, n * 4) != 0; }

static Dev tiles(int bits, int n) { /* random codes, scales between 2^-7 and 2^-2 */
    const size_t t = 512 * bits + 128; uint8_t *w = malloc(n * t); CHECK(w); Dev d = r_new(r, n * t); CHECK(!r->err[0]);
    for (int i = 0; i < n; ++i) { uint8_t *p = w + i * t; for (int k = 0; k < 512 * bits; ++k) p[k] = (uint8_t)((rnd() + 1) * 127); for (int k = 0; k < 64; ++k) { const uint16_t h = (uint16_t)((rnd() < 0) << 15 | (8 + (int)((rnd() + 1) * 2.49f)) << 10 | (int)((rnd() + 1) * 511)); memcpy(p + 512 * bits + 2 * k, &h, 2); } }
    DO(cuMemcpyHtoD_v2(d, w, n * t)); free(w); return d;
}
static int hyper(int *cases) {
    enum { PAD = RCHATS * 8 * 260 }; const size_t qn = (size_t)RCHATS * 32 * RQA; int wrong = 0; Dev hy = fill(RCHATS * RHW), inj[2], qp[2], qr[2]; uint8_t *a = malloc(qn), *b = malloc(qn); static float pad[PAD]; CHECK(a && b);
    r->part = r_new(r, (RPART + PAD) * 4); r->nr = r_new(r, RCHATS * RHW * 4); for (int i = 0; i < 2; ++i) { inj[i] = r_new(r, RCHATS * 16); qp[i] = r_new(r, qn); qr[i] = r_new(r, qn); } CHECK(!r->err[0]);
    for (int bits = 4; bits <= 8; bits += 4) {
        const float off = bits == 4 ? -8.f : -128.f; const RHyper h = { fill(RHW), { tiles(bits, 4 * 128), 256, 128, bits, off }, { tiles(bits, 128 * 4), RHW, 4, bits, off }, { tiles(8, 128), RHC, 128, 8, -128.f }, 1 };
        DO(cuMemsetD8_v2(r->part + RPART * 4ull, 0x5a, PAD * 4)); r->par = 1; r_hyper_step(r, &h, RCHATS, hy, inj[0], qp[0], qr[0]); r->par = 0;
        for (int m = 0; m < RCHATS; ++m) r_hyper_step(r, &h, 1, hy + m * RHW * 4ull, inj[1] + m * 16ull, qp[1] + m * 32ull * RQA, qr[1] + m * 32ull * RQA);
        *cases += 4; wrong += differ(inj[1], inj[0], RCHATS * RHC); DO(cuMemcpyDtoH_v2(a, qp[0], qn)); DO(cuMemcpyDtoH_v2(b, qp[1], qn)); wrong += memcmp(a, b, qn) != 0; DO(cuMemcpyDtoH_v2(a, qr[0], qn)); DO(cuMemcpyDtoH_v2(b, qr[1], qn)); wrong += memcmp(a, b, qn) != 0;
        DO(cuMemcpyDtoH_v2(pad, r->part + RPART * 4ull, sizeof pad)); int spilled = 0; for (size_t i = 0; i < sizeof pad; ++i) spilled |= ((uint8_t *)pad)[i] != 0x5a; wrong += spilled; if (spilled) printf("a step of %d rows writes past `part`\n", RCHATS);
    }
    free(a); free(b); return wrong;
}

int main(void) {
    r = calloc(1, sizeof *r); CHECK(r); int dev, wrong = 0, cases = 0; CHECK(r->lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL));
#define X(name, args) CHECK(*(void **)&r->name = dlsym(r->lib, #name));
    RDRIVER(X)
#undef X
    DO(cuInit(0)); DO(cuDeviceGet(&dev, 0)); DO(cuCtxCreate_v2(&r->ctx, 0, dev)); r_kernels(r); CHECK(!r->err[0]); DO(cuStreamCreate(&r->s, 0)); CHECK(host = malloc((size_t)(RMAXPOS + 9) * RHW * 4));
    /* weights and the inputs of one step */
    Dev cw = fill(4 * RHW), pcw = fill(4 * RHW), alog = fill(32), dtb = fill(32), dn = fill(128), kn = fill(256), qn = fill(256), rope = fill((RMAXPOS + 64) * 64);
    Dev qkv = fill(ROWS * RHW), a = fill(ROWS * 32), b = fill(ROWS * 32), z = fill(ROWS * 4096), kr = fill(ROWS * 512), vr = fill(ROWS * 512), qg = fill(ROWS * RHW), gv = fill(ROWS * RHW), eng = fill(ROWS * RHW), hy = fill(ROWS * RHW), hy1 = r_new(r, ROWS * RHW * 4), hyp = r_new(r, ROWS * RHW * 4);
    Dev out1 = r_new(r, ROWS * 4096 * 4), outp = r_new(r, ROWS * 4096 * 4), st = r_new(r, sizeof(RStep)), row = r_new(r, ROWS * sizeof(RRow));
    /* single-chat states and the same states in slots of a larger allocation */
    enum { SLOTS = 7 }; Dev rec[CHATS], pend[CHATS], K[CHATS], V[CHATS], cv = fill((RMAXPOS + 3) * RHW), ple = fill((RMAXPOS + 9) * RHW), cvs[CHATS], ples[CHATS];
    Dev crec = fill(SLOTS * REC), cpend = fill(SLOTS * PEND), cK = r_new(r, (size_t)SLOTS * KV * 4), cV = r_new(r, (size_t)SLOTS * KV * 4), ccv = fill(SLOTS * RCR * RHW), cple = fill(SLOTS * RPR * RHW); int np[CHATS], pos[CHATS];
    for (int c = 0; c < CHATS; ++c) { const uint64_t o = (uint64_t)slot[c] * 4; const int p = start[c]; np[c] = pending[c]; pos[c] = p;
        rec[c] = fill(REC); pend[c] = fill(PEND); K[c] = fill(KV); V[c] = fill(KV); cvs[c] = r_new(r, (ROOM + 3) * RHW * 4); ples[c] = r_new(r, (ROOM + 9) * RHW * 4); CHECK(!r->err[0]); /* only the rows from the start position on */
        copy(cvs[c], cv + p * (uint64_t)RHW * 4, 3 * RHW); copy(ples[c], ple + p * (uint64_t)RHW * 4, 9 * RHW);
        copy(crec + o * REC, rec[c], REC); copy(cpend + o * PEND, pend[c], PEND); copy(cK + o * KV, K[c], KV); copy(cV + o * KV, V[c], KV);
        for (int i = 0; i < 3; ++i) copy(ccv + (o * RCR + ((p - 3 + i) & (RCR - 1)) * 4) * RHW, cvs[c] + i * RHW * 4, RHW);
        for (int i = 0; i < 9; ++i) copy(cple + (o * RPR + ((p - 9 + i) & (RPR - 1)) * 4) * RHW, ples[c] + i * RHW * 4, RHW); }
    int32_t one = 1, zero = 0, pmax = PMAX; Dev none = 0;
    for (int s = 0; s < STEPS; ++s) {
        RRow w[ROWS]; int32_t M = 0, first[CHATS], n[CHATS]; for (int c = 0; c < CHATS; ++c) { first[c] = M; n[c] = 1 + (s * 3 + c * 5) % RSTEP; for (int i = 0; i < n[c]; ++i) w[M++] = (RRow){ { pos[c] + i, np[c], np[c] >= RPEND }, slot[c], i, i ? 0 : n[c] }; }
        copy(hy1, hy, M * RHW); copy(hyp, hy, M * RHW); DO(cuStreamSynchronize(r->s)); DO(cuMemcpyHtoD_v2(row, w, M * sizeof *w));
        r_go(r, RK_kvp, M, 2, 256, (void *[]){ &kr, &vr, &kn, &cK, &cV, &row, &rope, &pmax });
        r_go(r, RK_ple_outp, M * RHW / 256, 1, 256, (void *[]){ &hyp, &gv, &eng, &pcw, &M, &row, &cple });
        for (int k = 0; k < 2; ++k) { /* attention, then the recurrent layer */
            if (k) r_go(r, RK_deltanetp, 32, M, 512, (void *[]){ &qkv, &cw, &a, &b, &z, &alog, &dtb, &dn, &crec, &cpend, &row, &one, &outp, &one, &ccv });
            else r_go(r, RK_attnp, 16, M, 256, (void *[]){ &qg, &qn, &cK, &cV, &outp, &row, &rope, &pmax });
            for (int c = 0; c < CHATS; ++c) {
#define ROW(d, n) &(Dev){ d + (uint64_t)first[c] * (n) * 4 }
                DO(cuStreamSynchronize(r->s)); DO(cuMemcpyHtoD_v2(st, &w[first[c]].s, sizeof(RStep))); const Dev o = out1 + (uint64_t)first[c] * 4096 * 4; const int at = pos[c] - start[c];
                if (!k) { r_go(r, RK_kv, n[c], 2, 256, (void *[]){ ROW(kr, 512), ROW(vr, 512), &kn, K + c, V + c, &st, &rope });
                    r_go(r, RK_attn, 16, n[c], 256, (void *[]){ ROW(qg, RHW), &qn, K + c, V + c, (void *)&o, &st, &zero, &rope });
                    Dev t = ples[c] + (at + 9) * RHW * 4, base = t - (uint64_t)pos[c] * RHW * 4; copy(t, eng + first[c] * RHW * 4, n[c] * RHW); /* the kernel adds pos rows */
                    r_go(r, RK_ple_out, n[c] * RHW / 256, 1, 256, (void *[]){ ROW(hy1, RHW), ROW(gv, RHW), &base, &pcw, n + c, &st, &none });
                } else { Dev t = cvs[c] + (at + 3) * RHW * 4, base = t - (uint64_t)pos[c] * RHW * 4; copy(t, qkv + first[c] * RHW * 4, n[c] * RHW);
                    r_go(r, RK_deltanet, 32, 1, 512, (void *[]){ &base, &cw, ROW(a, 32), ROW(b, 32), ROW(z, 4096), &alog, &dtb, &dn, rec + c, pend + c, &st, &one, (void *)&o, n + c, &none }); }
                CHECK(!r->err[0]);
            }
            ++cases; if (differ(out1, outp, M * 4096)) { ++wrong; printf("step %d: %s outputs differ\n", s, k ? "recurrent" : "attention"); }
        }
        ++cases; if (differ(hy1, hyp, M * RHW)) { ++wrong; printf("step %d: Engram outputs differ\n", s); }
        for (int c = 0; c < CHATS; ++c) { const int k = 1 + (s + c) % n[c]; np[c] = (np[c] >= RPEND ? 0 : np[c]) + k; pos[c] += k; } /* the rest was rejected */
        copy(qkv, z, RHW); copy(a, dtb, 32); copy(z, qg, 4096); copy(qkv + s % ROWS * RHW * 4, out1, 4096); copy(eng, hy1, RHW); copy(kr + s % ROWS * 2048, out1, 512); /* new inputs */
    }
    for (int c = 0; c < CHATS; ++c) { const uint64_t o = (uint64_t)slot[c] * 4; cases += 4; wrong += differ(rec[c], crec + o * REC, REC) + differ(pend[c], cpend + o * PEND, np[c] * 32 * RPU) + differ(K[c], cK + o * KV, pos[c] * 512) + differ(V[c], cV + o * KV, pos[c] * 512); }
    wrong += hyper(&cases); free(host); CHECK(!linfer_resident_close(r)); r = NULL;
    printf("cuda parallel chats: %d of %d comparisons differ\n", wrong, cases); return wrong != 0;
}
