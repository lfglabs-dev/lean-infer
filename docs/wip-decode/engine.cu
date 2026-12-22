// Prototype: resident Qwen4-35B-A3B on one GPU. usage: engine model.linfer engram.hqpage {eval TRACE REF windows | bench n}
#include "kern.h"
#include <cstdio>
#include <type_traits>
#include <tuple>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <map>
#include <regex>
#include <string>
#include <vector>
#include <chrono>
#include <ctime>
#include <algorithm>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct T { int fmt, had, rows, cols; const uint8_t *d; };
static std::map<std::string, T> tens; static cudaStream_t SM;
template <class X> static X *ga(size_t n) { X *p; CK(cudaMalloc(&p, n * sizeof(X))); CK(cudaMemset(p, 0, n * sizeof(X))); return p; }
static uint8_t *load(const char *path, const uint8_t **host, size_t *sz) {
    int fd = open(path, O_RDONLY); struct stat s; if (fd < 0 || fstat(fd, &s)) { perror(path); exit(1); }
    uint8_t *h = (uint8_t *)mmap(0, s.st_size, PROT_READ, MAP_PRIVATE, fd, 0), *g; CK(cudaMalloc(&g, s.st_size));
    void *pin; CK(cudaHostAlloc(&pin, 64 << 20, 0));
    for (size_t o = 0; o < (size_t)s.st_size; o += 64 << 20) { size_t n = std::min<size_t>(64 << 20, s.st_size - o); if (pread(fd, pin, n, o) != (ssize_t)n) { perror("pread"); exit(1); } CK(cudaMemcpy(g + o, pin, n, cudaMemcpyHostToDevice)); posix_fadvise(fd, o, n, POSIX_FADV_DONTNEED); }
    cudaFreeHost(pin); *host = h; *sz = s.st_size; return g;
}
static Mat mat(const std::string &n) {
    auto i = tens.find(n); if (i == tens.end()) { fprintf(stderr, "missing %s\n", n.c_str()); exit(1); }
    T &t = i->second; int b = t.fmt == 0 ? 2 : t.fmt == 1 ? 3 : t.fmt == 2 ? 4 : t.fmt == 3 ? 8 : 0; if (!b) { fprintf(stderr, "format %s\n", n.c_str()); exit(1); }
    static std::regex rx(getenv("COARSE") ? getenv("COARSE") : "^$");
    if (b == 8 && std::regex_search(n, rx)) { size_t c = (size_t)((t.rows + 63) / 64) * ((t.cols + 63) / 64); for (size_t o = 0; o < c; o += 60000) k_coarse<<<(int)std::min<size_t>(60000, c - o), 64, 0, SM>>>((uint8_t *)t.d + o * 4224); static size_t tot; tot += c * 2048; fprintf(stderr, "coarse %s, %.0f MiB saved so far\n", n.c_str(), tot / 1048576.); return { t.d, t.rows, (t.cols + 63) / 64, 8, -128.5f }; }
    return { t.d, t.rows, (t.cols + 63) / 64, b, b == 2 ? -1.5f : b == 3 ? -4.f : b == 4 ? -8.f : -128.f };
}
static const float *vec(const std::string &n) { return (const float *)tens.at(n).d; }
struct HyperW { const float *norm; Mat down, up, inj; bool has; };
struct Layer { HyperW a, m; bool sa; Mat qkv, z, da, db, dout; const float *cw, *alog, *dtb, *dn; Mat q, k, v, o; const float *qn, *kn;
               Mat gate, shg, shu, shd, shw, gu, ex; size_t gup, dnp; float *cv, *rec, *pend, *K, *V; };
static HyperW hw(const std::string &p, bool inj) { HyperW h; h.norm = vec(p + ".norm"); h.down = mat(p + ".down"); h.up = mat(p + ".up"); h.has = inj; if (inj) h.inj = mat(p + ".inj"); return h; }
static std::vector<Layer> L;
static float *hy, *nr, *dn, *up, *mix, *inj, *bufA, *bufZ, *buf32a, *buf32b, *br, *att, *exg, *exo, *shg, *shu, *sho, *shw, *rl, *lg, *wt, *gv, *kp, *vp, *qnm, *knm, *plecv;
static QA *qn4, *qs, *qp, *qr, *qe, *qsh, *qo; static int *sel, *tokd, *amax; static long long *rows;
static const uint8_t *G, *E; static HyperW fin; static Mat head4, head, pk, pv; static const float *pnk, *pnq, *pnc, *pcw; static const uint8_t *emb;
static long nlaunch; static Step *stp;
#define GO(k, gx, gy, th, ...) do { k<<<dim3(gx, gy), th, 0, SM>>>(__VA_ARGS__); ++nlaunch; } while (0)
static void gemm(int M, int seg, std::initializer_list<Job> js) {
    Jobs J; J.n = 0; J.M = M; J.first[0] = 0;
    for (auto &j : js) { J.j[J.n] = j; J.first[J.n + 1] = J.first[J.n] + (j.m.rows + 63) / 64; ++J.n; }
    ++nlaunch;
    auto go = [&](auto nt) { constexpr int NT = decltype(nt)::value; dim3 g(J.first[J.n], (M + NT - 1) / NT);
        if (seg == 1) k_gemm<1, NT><<<g, 64, 0, SM>>>(J); else if (seg == 2) k_gemm<2, NT><<<g, 128, 0, SM>>>(J); else if (seg == 4) k_gemm<4, NT><<<g, 256, 0, SM>>>(J); else k_gemm<8, NT><<<g, 512, 0, SM>>>(J); };
    if (M == 1) go(std::integral_constant<int, 1>()); else if (M == 2) go(std::integral_constant<int, 2>()); else if (M <= 4) go(std::integral_constant<int, 4>()); else go(std::integral_constant<int, 8>());
}
static float *part;
static void hyper(const HyperW &h, int M, float *out, QA *plain, QA *rot) {
    if (M <= 8) { GO(k_hdown, h.has ? 40 : 32, M, 256, hy, h.norm, h.down, h.has ? h.inj : h.down, nr, part); GO(k_hup, 32, M, 256, part, nr, h.up, h.has, inj, plain, rot ? rot : qr); return; }
    GO(k_hnorm, M * HC, 1, 256, hy, h.norm, M * HC, HC, nr, qn4, 0, (const Step *)0);
    if (h.has) gemm(M, 8, { { h.down, qn4, 128, dn, 256 }, { h.inj, qn4, 128, inj, HC } }); else gemm(M, 8, { { h.down, qn4, 128, dn, 256 } });
    GO(k_silu_quant, M, 1, 32, dn, qs);
    gemm(M, 1, { { h.up, qs, 4, up, HW } });
    GO(k_hmix, M, 1, 256, nr, up, out, plain, rot);
}
static uint64_t mult[3], vs[16], vo[16];
static uint64_t sm64(uint64_t v) { v += 0x9E3779B97F4A7C15ull; v = (v ^ v >> 30) * 0xBF58476D1CE4E5B9ull; v = (v ^ v >> 27) * 0x94D049BB133111EBull; return v ^ v >> 31; }
static void tables() {
    uint64_t half = std::max<uint64_t>(1, 0x7FFFFFFFFFFFFFFFull / 248320 / 2), p = 9999999, tot = 0;
    for (int i = 0; i < 3; ++i) mult[i] = 2 * (sm64(1234 + 0x9E3779B97F4A7C15ull * (i + 1)) % half) + 1;
    for (int h = 0; h < 16; ++h) { for (;;) { ++p; bool ok = p % 2; for (uint64_t d = 3; ok && d * d <= p; d += 2) ok = p % d; if (ok) break; } vs[h] = p; vo[h] = tot; tot += p; }
    fprintf(stderr, "engram multipliers %lu %lu %lu, last offset %lu\n", mult[0], mult[1], mult[2], vo[15]);
}
static int p1 = 248044, p2 = 248044;
static void rowids(int cur, long long *r) {
    const uint64_t e = 248044; uint64_t s1 = p1, s2 = (p1 == (int)e || p2 == (int)e) ? e : p2, x = (uint64_t)cur * mult[0] ^ s1 * mult[1];
    for (int h = 0; h < 8; ++h) r[h] = x % vs[h] + vo[h];
    x ^= s2 * mult[2];
    for (int h = 8; h < 16; ++h) r[h] = x % vs[h] + vo[h];
    p2 = p1; p1 = cur;
}
static const char *dbg; static int dbl;
static void st(const char *n, int l, const float *g, size_t c, int M) { if (!dbg || M != MAXM) return; std::vector<float> a(c); CK(cudaMemcpy(a.data(), g, c * 4, cudaMemcpyDeviceToHost)); double s = 0; size_t bad = 0; for (float v : a) if (std::isfinite(v)) s += (double)v * v; else ++bad; printf("  L%d %s rms %.5g bad %zu/%zu\n", l, n, sqrt(s / c), bad, c); }
static void cmp(int l, int M, int pos) { if (!dbg || pos) return; std::string p = dbg; char b[32]; snprintf(b, 32, "/layer-%03d.f32", l); FILE *f = fopen((p + b).c_str(), "rb"); std::vector<float> a((size_t)M * HW), r((size_t)M * HW); if (!f || fread(r.data(), 4, r.size(), f) != r.size()) exit(3); fclose(f); CK(cudaMemcpy(a.data(), hy, a.size() * 4, cudaMemcpyDeviceToHost));
  printf("layer %d rel err by token:", l); for (int t : {0, 1, 2, 5, 17, M - 1}) { double e = 0, s = 0; for (int i = 0; i < HW; ++i) { double x = a[(size_t)t * HW + i], y = r[(size_t)t * HW + i]; e += (x - y) * (x - y); s += y * y; } printf(" %.2e", sqrt(e / s)); } printf("\n"); fflush(stdout); }
enum { MAXR = 64 }; static int maxr = 16, pbase; static int draftrows = 65536; static bool draft8; static int npend; static float *mhy, *emb1, *embp; static QA *qh; static Layer mt; static HyperW mix40; static Mat fce, fch; static const float *nemb, *nhid;
static std::vector<int> hist; static float2 *rope;
static void attention(Layer &y, int M, int off) {
            gemm(M, 4, { { y.q, qr, 32, bufA, HW }, { y.k, qr, 32, buf32a, 512 }, { y.v, qr, 32, buf32b, 512 } });
            GO(k_kv, M, 2, 256, buf32a, buf32b, y.kn, y.K, y.V, stp, rope);

    GO(k_attn, 16, M, 256, bufA, y.qn, y.K, y.V, att, stp, off, rope);
            GO(k_quant, 8, M, 64, att, 4096, 64, (QA *)0, qo);
            gemm(M, 8, { { y.o, qo, 64, br, H } });
}
static FILE *ovl; static bool grouped = false; // routing trace; one load per distinct expert
static void moe(Layer &y, int M) {
        gemm(M, 4, { { y.shg, qr, 32, shg, EI }, { y.shu, qr, 32, shu, EI }, { y.gate, qp, 32, rl, NE }, { y.shw, qp, 32, shw, 1 } });
        GO(k_route, M, 1, 256, rl, sel, wt);
        if (ovl) { std::vector<int> s(M * TK); CK(cudaMemcpy(s.data(), sel, 4 * M * TK, cudaMemcpyDeviceToHost)); fwrite(s.data(), 4, M * TK, ovl); }
        GO(k_swiglu, M, 1, 64, shg, shu, EI, qsh);
        dim3 g1(2 * EI / 64, M * TK), g2(H / 64, M * TK); nlaunch += 2;
        const bool grp = grouped && M > 1 && M <= 8;
        if (grp) k_expertg<3, 4><<<g1, 256, 0, SM>>>(y.gu.w, y.gup, 2 * EI, 32, -4.f, sel, qr, 0, exg, M); else k_expert<3, 4><<<g1, 256, 0, SM>>>(y.gu.w, y.gup, 2 * EI, 32, -4.f, sel, qr, 0, exg);
        GO(k_swiglu, M * TK, 1, 64, exg, exg + EI, 2 * EI, qe);
        if (grp) k_expertg<3, 2><<<g2, 128, 0, SM>>>(y.ex.w, y.dnp, H, 8, -4.f, sel, qe, 1, exo, M); else k_expert<3, 2><<<g2, 128, 0, SM>>>(y.ex.w, y.dnp, H, 8, -4.f, sel, qe, 1, exo);
        gemm(M, 2, { { y.shd, qsh, 8, sho, H } });
        GO(k_moe_out, M * H / 256, 1, 256, hy, inj, sho, shw, exo, wt, M);
}
struct Key { int kind, M, flag; const void *p; bool operator<(const Key &o) const { return std::tie(kind, M, flag, p) < std::tie(o.kind, o.M, o.flag, o.p); } };
static std::map<Key, cudaGraphExec_t> graphs; static bool nograph;
template <class F> static void replay(Key k, bool ok, F f) {
    if (!ok || nograph || dbg) { f(); return; }
    auto i = graphs.find(k);
    if (i == graphs.end()) { cudaGraph_t g; cudaGraphExec_t x; CK(cudaStreamBeginCapture(SM, cudaStreamCaptureModeRelaxed)); f(); CK(cudaStreamEndCapture(SM, &g)); CK(cudaGraphInstantiate(&x, g, 0)); CK(cudaGraphDestroy(g)); i = graphs.emplace(k, x).first; }
    CK(cudaGraphLaunch(i->second, SM));
}
static void setstep(int pos, int np, int flush) {
    enum { SL = 32 }; static Step *hb; static int slot; static cudaEvent_t ev[SL]; if (!hb) { CK(cudaHostAlloc(&hb, sizeof(Step) * SL, 0)); for (auto &x : ev) CK(cudaEventCreate(&x)); }
    int sl = slot++ % SL; CK(cudaEventSynchronize(ev[sl])); hb[sl] = { pos, np, flush }; CK(cudaMemcpyAsync(stp, hb + sl, sizeof(Step), cudaMemcpyHostToDevice, SM)); CK(cudaEventRecord(ev[sl], SM));
}
static uint8_t *head5; static bool h5; static float *h5ub, *h5lb, *h5thr, *h5bv; static int *h5bi, *h5cnt;
static void headfull(int n) { gemm(n, 4, { { head, qp, 32, lg, head.rows } }); GO(k_argmax, n, 1, 512, lg, head.rows, amax, (float *)0); }
static void headexact(int n, int *cnt) { // same argmax as headfull, from 5 of 8 bits plus an error bound; writes no logits
    const int nb = head.rows / 64;
    auto go = [&](auto nt) { constexpr int NT = decltype(nt)::value; GO(k_h5scan<NT>, nb, 1, 256, head5, head.groups, qp, n, h5ub, h5lb, nb); GO(k_h5thr, n, 1, 256, h5lb, nb, h5thr); GO(k_h5exact<NT>, nb, 1, 256, head, qp, n, h5ub, h5thr, nb, h5bv, h5bi, cnt); };
    if (n == 1) go(std::integral_constant<int, 1>()); else if (n == 2) go(std::integral_constant<int, 2>()); else if (n <= 4) go(std::integral_constant<int, 4>()); else go(std::integral_constant<int, 8>());
    GO(k_h5pick, n, 1, 256, h5bv, h5bi, nb, amax);
}
static void body(int M, int pos, bool all);
static void forward(const int *tok, int M, int pos, bool all) {
    enum { SL = 16 }; static int *hb, slot; static long long *rb; static cudaEvent_t ev[SL]; // a slot is reused only after its copies finished
    if (!hb) { CK(cudaHostAlloc(&hb, 4 * MAXM * SL, 0)); CK(cudaHostAlloc(&rb, 8 * 16 * MAXM * SL, 0)); for (auto &x : ev) CK(cudaEventCreate(&x)); }
    int sl = slot++ % SL; CK(cudaEventSynchronize(ev[sl])); int *ht = hb + sl * MAXM; long long *hr = rb + sl * MAXM * 16;
    hist.resize(pos); p1 = pos > 0 ? hist[pos - 1] : 248044; p2 = pos > 1 ? hist[pos - 2] : 248044; hist.insert(hist.end(), tok, tok + M);
    for (int i = 0; i < M; ++i) { ht[i] = tok[i]; rowids(tok[i], hr + 16 * i); }
    CK(cudaMemcpyAsync(tokd, ht, 4 * M, cudaMemcpyHostToDevice, SM)); CK(cudaMemcpyAsync(rows, hr, 128 * M, cudaMemcpyHostToDevice, SM)); CK(cudaEventRecord(ev[sl], SM));
    int fl = npend >= maxr; pbase = fl || M > 8 ? 0 : npend; setstep(pos, npend, fl);
    replay({ 0, M, all + 2 * h5 + 4 * grouped, 0 }, M <= 8, [&] { body(M, pos, all); });
    npend = M <= 8 ? pbase + M : 0; // accept() lowers this to the accepted length
}
static void body(int M, int pos, bool all) {
    GO(k_embed, (M * H + 255) / 256, 1, 256, emb, tokd, M, hy, HC);
    for (size_t l = 0; l < L.size(); ++l) {
        Layer &y = L[l];
        if (l == 1) {
            GO(k_engram, M, 1, 256, E, rows, qr);
            gemm(M, 4, { { pk, qr, 32, kp, HW }, { pv, qr, 32, vp, H } });
            GO(k_hnorm, M * HC, 1, 256, kp, pnk, M * HC, HC, knm, (QA *)0, 0, (const Step *)0);
            GO(k_hnorm, M * HC, 1, 256, hy, pnq, M * HC, HC, qnm, (QA *)0, 0, (const Step *)0);
            GO(k_ple_gate, M * HC, 1, 256, knm, qnm, vp, gv);
            float *c = plecv + (size_t)9 * HW;
            GO(k_hnorm, M * HC, 1, 256, gv, pnc, M * HC, HC, c, (QA *)0, 0, stp);
            GO(k_ple_out, M * HW / 256, 1, 256, hy, gv, c, pcw, M, stp);
        }
        hyper(y.a, M, 0, qp, qr);
        if (y.sa) {
            attention(y, M, 0);
        } else {
            float *c = y.cv + (size_t)3 * HW;
            gemm(M, 4, { { y.qkv, qr, 32, c, HW, stp }, { y.z, qr, 32, bufZ, 4096 }, { y.da, qp, 32, buf32a, 32 }, { y.db, qp, 32, buf32b, 32 } });
            GO(k_deltanet, 32, 1, 512, c, y.cw, buf32a, buf32b, bufZ, y.alog, y.dtb, y.dn, y.rec, y.pend, stp, M <= 8, att, M);
            GO(k_quant, 8, M, 64, att, 4096, 64, (QA *)0, qo);
            gemm(M, 8, { { y.dout, qo, 64, br, H } });
        }
        if (dbg && l == (size_t)dbl && !pos && getenv("DUMP")) { auto dp = [&](const char *n, const float *g, size_t c) { std::vector<float> h(c); CK(cudaMemcpy(h.data(), g, c * 4, cudaMemcpyDeviceToHost)); FILE *f = fopen((std::string(getenv("DUMP")) + "/" + n).c_str(), "wb"); fwrite(h.data(), 4, c, f); fclose(f); };
            dp("br", br, M * H); dp("inja", inj, M * 4); dp("att", att, M * 4096); dp("a", buf32a, M * 32); dp("b", buf32b, M * 32); dp("z", bufZ, M * 4096); dp("cv", y.cv, (M + 3) * HW); dp("hy0", hy, M * HW); }
        if (dbg && l == (size_t)dbl) { st("att", l, att, M * 4096, M); st("br", l, br, M * H, M); st("a", l, buf32a, M * 32, M); st("z", l, bufZ, M * 4096, M); st("dn", l, dn, M * 256, M); st("up", l, up, M * HW, M); st("nr", l, nr, M * HW, M); st("hy", l, hy, M * HW, M); if (!y.sa) { st("cv", l, y.cv + 3 * HW, M * HW, M); st("rec", l, y.rec, 32 * 128 * 128, M); } }
        GO(k_inject, M * H / 256, 1, 256, hy, br, inj, M);
        hyper(y.m, M, 0, qp, qr);
        moe(y, M);
        if (dbg && l == (size_t)dbl) { st("exg", l, exg, (size_t)M * TK * 1024, M); st("exo", l, exo, (size_t)M * TK * H, M); st("sho", l, sho, M * H, M); st("shw", l, shw, M, M); st("wt", l, wt, M * TK, M); st("rl", l, rl, M * NE, M); st("inj", l, inj, M * 4, M); st("up", l, up, M * HW, M); st("nr", l, nr, M * HW, M); }
        if (dbg && l == (size_t)dbl && !pos && getenv("DUMP")) { std::vector<float> h(M * HW); std::string d = getenv("DUMP"); CK(cudaMemcpy(h.data(), hy, h.size() * 4, cudaMemcpyDeviceToHost)); FILE *f = fopen((d + "/hy1").c_str(), "wb"); fwrite(h.data(), 4, h.size(), f); fclose(f); CK(cudaMemcpy(h.data(), inj, M * 16, cudaMemcpyDeviceToHost)); f = fopen((d + "/injm").c_str(), "wb"); fwrite(h.data(), 4, M * 4, f); fclose(f); exit(0); }
        cmp(l, M, pos);
    }
    int n = all ? M : 1; float *save = hy; hy += (size_t)(M - n) * HW;
    hyper(fin, n, 0, qp, 0); hy = save;
    if (h5 && n <= 8) headexact(n, nullptr); else headfull(n);
}
static void mtpbody(const float *hid, int M, bool draft);
// MTP: entries (hidden of token pos+i, tok[i]); all M enter the cache, the last one is drafted when `draft`.
static void mtp(const int *tok, const float *hid, int M, int pos, bool draft) {
    enum { SL = 16 }; static int *hb, slot; static cudaEvent_t ev[SL]; if (!hb) { CK(cudaHostAlloc(&hb, 4 * MAXM * SL, 0)); for (auto &x : ev) CK(cudaEventCreate(&x)); }
    int sl = slot++ % SL; CK(cudaEventSynchronize(ev[sl])); int *h = hb + MAXM * sl; for (int i = 0; i < M; ++i) h[i] = tok[i];
    CK(cudaMemcpyAsync(tokd, h, 4 * M, cudaMemcpyHostToDevice, SM)); CK(cudaEventRecord(ev[sl], SM));
    setstep(pos, 0, 0);
    replay({ 1, M, draft + 2 * draft8, hid }, M <= 8, [&] { mtpbody(hid, M, draft); });
}
static void mtpbody(const float *hid, int M, bool draft) {
    GO(k_embed, (M * H + 255) / 256, 1, 256, emb, tokd, M, emb1, 1);
    GO(k_hnorm, M, 1, 256, emb1, nemb, M, 1, (float *)0, qr, 1, (const Step *)0);
    GO(k_hnorm, M * HC, 1, 256, hid, nhid, M * HC, HC, (float *)0, qh, 1, (const Step *)0);
    gemm(M, 4, { { fce, qr, 32, embp, H } });
    gemm(M * HC, 4, { { fch, qh, 32, mhy, H } });
    GO(k_bcast_add, M * H / 256, 1, 256, mhy, embp, M);
    float *shy = hy, *sinj = inj; hy = mhy;
    hyper(mt.a, M, 0, qp, qr);
    if (!draft || M > 1) {
        gemm(M, 4, { { mt.k, qr, 32, buf32a, 512 }, { mt.v, qr, 32, buf32b, 512 } });
        GO(k_kv, M, 2, 256, buf32a, buf32b, mt.kn, mt.K, mt.V, stp, rope);
    }
    if (draft) {
        QA *sq = qr; int o = M - 1; qr += o * 32; hy += (size_t)o * HW; inj += o * HC;
        attention(mt, 1, o); GO(k_inject, H / 256, 1, 256, hy, br, inj, 1); qr = sq;
        hyper(mt.m, 1, 0, qp, qr); moe(mt, 1);
        hyper(mix40, 1, 0, qp, qr); Mat dh = draft8 ? head : head4; dh.rows = draftrows; gemm(1, 4, { { dh, qp, 32, lg, dh.rows } }); GO(k_argmax, 1, 1, 512, lg, dh.rows, amax, (float *)amax + 1);
        if (o) CK(cudaMemcpyAsync(mhy, hy, HW * 4, cudaMemcpyDeviceToDevice, SM));
    }
    hy = shy; inj = sinj;
}
static void top4(FILE *f, int pi, int at, int k) { // draft trace: the four best draft tokens with their probabilities
    static std::vector<float> l; l.resize(draftrows); CK(cudaMemcpy(l.data(), lg, 4ul * draftrows, cudaMemcpyDeviceToHost)); float m = *std::max_element(l.begin(), l.end()); double z = 0; for (float x : l) z += exp(x - m);
    fprintf(f, "D %d %d %d", pi, at, k); for (int j = 0; j < 4; ++j) { int i = std::max_element(l.begin(), l.end()) - l.begin(); fprintf(f, " %d %.4f", i, exp(l[i] - m) / z); l[i] = -1e30f; } fprintf(f, "\n");
}
static void accept(int n) { npend = pbase + n; }
static void reset() { npend = 0; hist.clear(); p1 = p2 = 248044; for (auto &y : L) { if (y.sa) continue; CK(cudaMemset(y.rec, 0, 32 * 128 * 128 * 4)); CK(cudaMemset(y.cv, 0, 3 * HW * 4)); } CK(cudaMemset(plecv, 0, 9 * HW * 4)); }
__global__ void k_read(const uint8_t *w, size_t bytes, unsigned *out) { // control: every thread streams 64-byte lines
    size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x, n = (size_t)gridDim.x * blockDim.x; unsigned long long a = 0;
    for (size_t o = id * 16; o + 16 <= bytes; o += n * 16) { ulonglong2 v = *(const ulonglong2 *)(w + o); a ^= v.x ^ v.y; }
    if (a == 0x123456789abcdefull) *out = 1;
}
template <int SEG> __global__ void k_readtile(const uint8_t *w, int groups, unsigned *out) { // control: k_gemm's HQ8 addresses, no arithmetic
    int r = threadIdx.x & 63, sg = threadIdx.x >> 6; unsigned long long a = 0;
    for (int g = sg; g < groups; g += SEG) { const uint8_t *b = w + ((size_t)blockIdx.x * groups + g) * 4224; const ulonglong2 *p = (const ulonglong2 *)(b + r * 64), u0 = p[0], u1 = p[1], u2 = p[2], u3 = p[3]; a ^= u0.x ^ u0.y ^ u1.x ^ u1.y ^ u2.x ^ u2.y ^ u3.x ^ u3.y ^ ((const uint16_t *)(b + 4096))[r]; }
    if (a == 0x123456789abcdefull) *out = 1;
}
// V bit0: warp-contiguous 16-byte chunks; bit1: read scales; bit2: 2 tiles per thread segment kept adjacent
template <int SEG, int V> __global__ void k_readv(const uint8_t *w, int groups, unsigned *out) {
    int r = threadIdx.x & 63, sg = threadIdx.x >> 6; unsigned long long a = 0;
    int span = (V & 4) ? groups / SEG : 1;
    for (int i = 0; i < groups / SEG; ++i) { int g = (V & 4) ? sg * span + i : sg + i * SEG;
        const uint8_t *b = w + ((size_t)blockIdx.x * groups + g) * 4224; ulonglong2 u[4];
        for (int c = 0; c < 4; ++c) u[c] = *(const ulonglong2 *)((V & 1) ? b + ((r >> 5) * 4 + c) * 512 + (r & 31) * 16 : b + r * 64 + c * 16);
        for (int c = 0; c < 4; ++c) a ^= u[c].x ^ u[c].y;
        if (V & 2) a ^= ((const uint16_t *)(b + 4096))[r]; }
    if (a == 0x123456789abcdefull) *out = 1;
}
template <int WR> __global__ void k_state(float *rec) { // control: DeltaNet state traffic only
    int j = threadIdx.x & 127, sg = threadIdx.x >> 7; float *rj = rec + ((size_t)blockIdx.x * 128 + j) * 128 + sg * 32; float r[32], s = 0;
    for (int i = 0; i < 32; ++i) { r[i] = rj[i]; s += r[i]; }
    if (WR) { for (int i = 0; i < 32; ++i) rj[i] = r[i]; } else if (s == 1.2345f) rj[0] = s;
}
static void micro() {
    { std::vector<double> t[4]; const char *nn[4] = { "k_deltanet, one pending", "k_deltanet, none pending", "state read+write only", "state read only" }; std::vector<Layer *> D; for (auto &y : L) if (!y.sa) D.push_back(&y);
      for (int r = 0; r < 30; ++r) for (int v = 0; v < 4; ++v) { setstep(130, v == 0, 1); CK(cudaStreamSynchronize(SM)); double a = now();
        for (Layer *y : D) { if (v < 2) k_deltanet<<<32, 512, 0, SM>>>(y->cv + 3 * HW, y->cw, buf32a, buf32b, bufZ, y->alog, y->dtb, y->dn, y->rec, y->pend, stp, 1, att, 1); else if (v == 2) k_state<1><<<32, 512, 0, SM>>>(y->rec); else k_state<0><<<32, 512, 0, SM>>>(y->rec); }
        CK(cudaStreamSynchronize(SM)); t[v].push_back((now() - a) / D.size()); }
      for (int v = 0; v < 4; ++v) { std::sort(t[v].begin(), t[v].end()); printf("%-26s per layer min %.1f median %.1f us\n", nn[v], t[v][0] * 1e6, t[v][15] * 1e6); } if (getenv("CTL")) return; }
    { std::vector<double> t[8]; const char *nn[8] = { "row, no scales", "warp-contig, no scales", "row, scales", "warp-contig, scales", "row, scales, SEG1", "warp-contig, scales, SEG1", "warp-contig, scales, adjacent tiles", "linear read" };
      for (int r = 0; r < 25; ++r) for (int v = 0; v < 8; ++v) { CK(cudaDeviceSynchronize()); double a = now(); unsigned *o = (unsigned *)amax; const uint8_t *w = head.w; int G = head.groups;
        switch (v) { case 0: k_readv<4, 0><<<3880, 256, 0, SM>>>(w, G, o); break; case 1: k_readv<4, 1><<<3880, 256, 0, SM>>>(w, G, o); break; case 2: k_readv<4, 2><<<3880, 256, 0, SM>>>(w, G, o); break; case 3: k_readv<4, 3><<<3880, 256, 0, SM>>>(w, G, o); break;
          case 4: k_readv<1, 2><<<3880, 64, 0, SM>>>(w, G, o); break; case 5: k_readv<1, 3><<<3880, 64, 0, SM>>>(w, G, o); break; case 6: k_readv<4, 7><<<3880, 256, 0, SM>>>(w, G, o); break; case 7: k_read<<<1536, 256, 0, SM>>>(w, 524451840, o); }
        CK(cudaDeviceSynchronize()); t[v].push_back(now() - a); }
      for (int v = 0; v < 8; ++v) { std::sort(t[v].begin(), t[v].end()); printf("%-38s min %7.1f median %7.1f us\n", nn[v], t[v][0] * 1e6, t[v][12] * 1e6); } if (getenv("CTL")) return; }
    { std::vector<double> t; for (int r = 0; r < 25; ++r) { CK(cudaDeviceSynchronize()); double a = now(); k_readtile<4><<<3880, 256, 0, SM>>>(head.w, head.groups, (unsigned *)amax); CK(cudaDeviceSynchronize()); t.push_back(now() - a); } std::sort(t.begin(), t.end()); printf("lm_head same addresses, no arithmetic: min %.1f median %.1f us\n", t[0] * 1e6, t[12] * 1e6); }
    struct C { const char *n; Mat m; const QA *q; int qs; }; Layer &y = L[0];
    std::vector<C> cs = { { "lm_head HQ8", head, qp, 32 }, { "qkv HQ4", y.qkv, qr, 32 }, { "out HQ4", y.dout, qo, 64 } };
    for (auto &c : cs) { size_t by = (size_t)((c.m.rows + 63) / 64) * c.m.groups * (512 * c.m.bits + 128); std::vector<double> t[6]; int reps = by > (100 << 20) ? 1 : 40;
        for (int r = 0; r < 25; ++r) for (int v = 0; v < 6; ++v) {
            CK(cudaDeviceSynchronize()); double a = now();
            for (int i = 0; i < reps; ++i) { if (v < 4) gemm(1, 1 << v, { { c.m, c.q, c.qs, lg, c.m.rows } }); else k_read<<<v == 4 ? 48 * 8 : 48 * 32, 256, 0, SM>>>(c.m.w, by, (unsigned *)amax); }
            CK(cudaDeviceSynchronize()); t[v].push_back((now() - a) / reps); }
        const char *nn[] = { "SEG1", "SEG2", "SEG4", "SEG8", "read 384x256", "read 1536x256" };
        for (int v = 0; v < 6; ++v) { std::sort(t[v].begin(), t[v].end()); printf("%-12s %-14s min %8.1f us  median %8.1f us  %6.1f GB/s at min\n", c.n, nn[v], t[v][0] * 1e6, t[v][12] * 1e6, by / t[v][0] / 1e9); } }
}
int main(int ac, char **av) {
    if (ac < 5) return 2;
    CK(cudaStreamCreate(&SM)); stp = ga<Step>(1); double t0 = now(); const uint8_t *h, *eh; size_t hs, es; G = load(av[1], &h, &hs); E = load(av[2], &eh, &es);
    uint32_t nb = *(uint32_t *)(h + 16), nt = *(uint32_t *)(h + 20); std::map<uint32_t, uint64_t> bo;
    for (uint32_t i = 0; i < nb; ++i) { const uint8_t *b = h + 64 + 32 * i; bo[*(uint32_t *)b] = *(uint64_t *)(b + 16); }
    for (uint32_t i = 0; i < nt; ++i) { const uint8_t *r = h + 64 + 32 * nb + 128 * i; char n[65] = {0}; memcpy(n, r, 64);
        tens[n] = { *(uint16_t *)(r + 68), (int)*(uint32_t *)(r + 72), (int)*(uint32_t *)(r + 76), (int)*(uint32_t *)(r + 80), G + bo[*(uint32_t *)(r + 84)] + *(uint64_t *)(r + 88) }; }
    part = ga<float>(8 * PS); rope = ga<float2>((MAXPOS + 64) * 32); k_rope<<<MAXPOS + 64, 32, 0, SM>>>(rope);
    for (auto &x : tens) { T &v = x.second; if (v.fmt < 1 || v.fmt > 3 || x.first == "tok_embd") continue;
        if ((uintptr_t)v.d & 15) { fprintf(stderr, "unaligned %s\n", x.first.c_str()); return 5; }
        size_t n = (size_t)((v.rows + 63) / 64) * ((v.cols + 63) / 64), by = v.fmt == 1 ? 1664 : v.fmt == 2 ? 2176 : 4224;
        for (size_t o = 0; o < n; o += 60000) { int c = std::min<size_t>(60000, n - o); uint8_t *p = (uint8_t *)v.d + o * by;
            if (v.fmt == 1) k_repack<3><<<c, 64, 0, SM>>>(p); else if (v.fmt == 2) k_repack<4><<<c, 64, 0, SM>>>(p); else k_repack<8><<<c, 64, 0, SM>>>(p); } }
    CK(cudaDeviceSynchronize());
    if (getenv("REQ")) { // "bits had regex" triples separated by ';': HQ8 tensors re-quantized for a quality probe
        std::string q = getenv("REQ"); size_t p = 0; while (p < q.size()) { size_t z = q.find(';', p); if (z == std::string::npos) z = q.size(); std::string one = q.substr(p, z - p); p = z + 1; int bits = atoi(one.c_str()), hd = one[2] - '0'; std::regex rx(one.substr(4)); size_t tot = 0; int cnt = 0;
            for (auto &x : tens) { T &v = x.second; if (v.fmt != 3 || !std::regex_search(x.first, rx)) continue; ++cnt; size_t n = (size_t)((v.rows + 63) / 64) * ((v.cols + 63) / 64); tot += n * 512 * (8 - bits); for (size_t o = 0; o < n; o += 60000) k_requant<<<(int)std::min<size_t>(60000, n - o), 64, 0, SM>>>((uint8_t *)v.d + o * 4224, bits, hd); }
            CK(cudaDeviceSynchronize()); fprintf(stderr, "requant %d bits had %d /%s/: %d tensors, %.0f MiB fewer\n", bits, hd, one.substr(4).c_str(), cnt, tot / 1048576.); } }
    tables(); emb = tens.at("tok_embd").d; if (tens.at("tok_embd").fmt != 2) exit(4); head = mat("lm_head"); { size_t n = (size_t)((head.rows + 63) / 64) * head.groups; uint8_t *d = ga<uint8_t>(n * 2176); for (size_t o = 0; o < n; o += 60000) k_head4<<<(int)std::min<size_t>(60000, n - o), 64, 0, SM>>>(head.w + o * 4224, d + o * 2176); head4 = head; head4.w = d; head4.bits = 4; head4.off = -8.f + 7.5f / 16; CK(cudaDeviceSynchronize()); }
    { size_t n = (size_t)(head.rows / 64) * head.groups; if (head.rows % 64) exit(4); head5 = ga<uint8_t>(n * H5T); for (size_t o = 0; o < n; o += 60000) k_head5<<<(int)std::min<size_t>(60000, n - o), 64, 0, SM>>>(head.w + o * 4224, head5 + o * H5T);
      h5ub = ga<float>(8ul * head.rows); h5lb = ga<float>(head.rows / 8); h5bv = ga<float>(head.rows / 8); h5bi = ga<int>(head.rows / 8); h5thr = ga<float>(8); h5cnt = ga<int>(1); CK(cudaDeviceSynchronize()); h5 = getenv("H5") ? atoi(getenv("H5")) : 0; }
    fin = hw("hc_mix", false);
    auto mkmoe = [](Layer &y, std::string b) { b += ".moe"; y.gate = mat(b + ".gate"); y.shg = mat(b + ".sh_g"); y.shu = mat(b + ".sh_u"); y.shd = mat(b + ".sh_d"); y.shw = mat(b + ".sh_w"); y.gu = mat(b + ".exp_gu"); y.ex = mat(b + ".exp_dn"); y.gup = 2 * EI / 64 * 32 * 1664; y.dnp = H / 64 * 8 * 1664; };
    memset((void *)&mt, 0, sizeof mt); mt.sa = true; mt.a = hw("mtp.l.ahc", true); mt.m = hw("mtp.l.mhc", true); mt.q = mat("mtp.l.sa.q"); mt.k = mat("mtp.l.sa.k"); mt.v = mat("mtp.l.sa.v"); mt.o = mat("mtp.l.sa.o"); mt.qn = vec("mtp.l.sa.qn"); mt.kn = vec("mtp.l.sa.kn");
    mt.K = ga<float>(MAXPOS * 512); mt.V = ga<float>(MAXPOS * 512); mkmoe(mt, "mtp.l"); mix40 = hw("mtp.mix", false); fce = mat("mtp.fc_emb"); fch = mat("mtp.fc_hid"); nemb = vec("mtp.n_emb"); nhid = vec("mtp.n_hid");
    mhy = ga<float>((size_t)MAXM * HW); emb1 = ga<float>((size_t)MAXM * H); embp = ga<float>((size_t)MAXM * H); qh = ga<QA>(MAXM * 4 * 32);
    for (int l = 0; l < 40; ++l) {
        std::string b = "b." + std::to_string(l); Layer y; memset((void *)&y, 0, sizeof y);
        y.a = hw(b + ".ahc", true); y.m = hw(b + ".mhc", true); y.sa = tens.count(b + ".sa.q");
        if (y.sa) { y.q = mat(b + ".sa.q"); y.k = mat(b + ".sa.k"); y.v = mat(b + ".sa.v"); y.o = mat(b + ".sa.o"); y.qn = vec(b + ".sa.qn"); y.kn = vec(b + ".sa.kn"); y.K = ga<float>(MAXPOS * 512); y.V = ga<float>(MAXPOS * 512); }
        else { y.qkv = mat(b + ".dn.qkv"); y.z = mat(b + ".dn.z"); y.da = mat(b + ".dn.a"); y.db = mat(b + ".dn.b"); y.dout = mat(b + ".dn.out"); y.cw = vec(b + ".dn.conv"); y.alog = vec(b + ".dn.alog"); y.dtb = vec(b + ".dn.dtb"); y.dn = vec(b + ".dn.norm"); y.cv = ga<float>((size_t)(MAXPOS + 3) * HW); y.rec = ga<float>(32 * 128 * 128); y.pend = ga<float>((MAXR + 8) * 32 * PU); }
        b += ".moe"; y.gate = mat(b + ".gate"); y.shg = mat(b + ".sh_g"); y.shu = mat(b + ".sh_u"); y.shd = mat(b + ".sh_d"); y.shw = mat(b + ".sh_w"); y.gu = mat(b + ".exp_gu"); y.ex = mat(b + ".exp_dn");
        y.gup = 2 * EI / 64 * 32 * 1664; y.dnp = H / 64 * 8 * 1664; if (y.gu.bits != 3 || y.ex.bits != 3) exit(4); L.push_back(y);
    }
    pk = mat("b.1.ple.k_proj"); pv = mat("b.1.ple.v_proj"); pnk = vec("b.1.ple.n_key"); pnq = vec("b.1.ple.n_qry"); pnc = vec("b.1.ple.n_cnv"); pcw = vec("b.1.ple.conv"); plecv = ga<float>((size_t)(MAXPOS + 9) * HW);
    size_t m = MAXM; hy = ga<float>(m * HW); nr = ga<float>(m * HW); up = ga<float>(m * HW); bufA = ga<float>(m * HW); gv = ga<float>(m * HW); kp = ga<float>(m * HW); qnm = ga<float>(m * HW); knm = ga<float>(m * HW);
    dn = ga<float>(m * 256); inj = ga<float>(m * 4); bufZ = ga<float>(m * 4096); att = ga<float>(m * 4096); buf32a = ga<float>(m * 512); buf32b = ga<float>(m * 512); br = ga<float>(m * H); vp = ga<float>(m * H);
    exg = ga<float>(m * TK * 1024); exo = ga<float>(m * TK * H); shg = ga<float>(m * EI); shu = ga<float>(m * EI); sho = ga<float>(m * H); shw = ga<float>(m); rl = ga<float>(m * NE); wt = ga<float>(m * TK); lg = ga<float>(m * 248320);
    qn4 = ga<QA>(m * 128); qs = ga<QA>(m * 4); qp = ga<QA>(m * 32); qr = ga<QA>(m * 32); qe = ga<QA>(m * TK * 8); qsh = ga<QA>(m * 8); qo = ga<QA>(m * 64); sel = ga<int>(m * TK); tokd = ga<int>(m); amax = ga<int>(m); rows = ga<long long>(m * 16);
    CK(cudaDeviceSynchronize()); fprintf(stderr, "loaded in %.1f s\n", now() - t0);
    if (getenv("GRP")) grouped = atoi(getenv("GRP")); if (!getenv("H5")) h5 = true;
    if (getenv("DBG")) { dbg = av[4]; dbl = atoi(getenv("DBG")); }
    if (!strcmp(av[3], "micro")) { micro(); return 0; }
    if (!strcmp(av[3], "routes")) { // expert ids of 8 windows: window, 64-token chunk, layer, token, slot
        std::vector<int> tk(4096); FILE *f = fopen(av[4], "rb"); if (fread(tk.data(), 4, 4096, f) != 4096) return 1; fclose(f); nograph = true; ovl = fopen(av[5], "wb");
        for (int w = 0; w < 8; ++w) { reset(); for (int p = 0; p < 512; p += 64) forward(&tk[w * 512 + p], 64, p, true); } fclose(ovl); return 0; }
    if (!strcmp(av[3], "ab")) { // verify cost by width at 12 text positions, grouped expert dispatch off and on, interleaved; argmax must agree
        std::vector<int> tk(512); FILE *f = fopen(av[4], "rb"); if (fread(tk.data(), 4, 512, f) != 512) return 1; fclose(f); std::vector<double> t[2][9]; int bad = 0;
        reset(); for (int p = 0; p < 128; p += MAXM) forward(&tk[p], MAXM, p, false);
        for (int r = 0; r < 60; ++r) for (int w = 1; w <= 8; ++w) { int o[2][8]; int po = 128; for (int g = 0; g < 2; ++g) { grouped = g ^ (r & 1); int sv = npend; CK(cudaStreamSynchronize(SM)); double a = now(); forward(&tk[128 + (r % 12) * 16], w, po, true); CK(cudaMemcpy(o[grouped], amax, 4 * w, cudaMemcpyDeviceToHost)); if (r) t[grouped][w].push_back(now() - a); accept(0); (void)sv; } for (int i = 0; i < w; ++i) bad += o[0][i] != o[1][i]; }
        for (int w = 1; w <= 8; ++w) { for (int g : { 0, 1 }) std::sort(t[g][w].begin(), t[g][w].end()); printf("AB w=%d off p10 %.2f median %.2f | on p10 %.2f median %.2f ms\n", w, t[0][w][6] * 1e3, t[0][w][30] * 1e3, t[1][w][6] * 1e3, t[1][w][30] * 1e3); } printf("AB argmax differences %d\n", bad); return 0; }
    if (!strcmp(av[3], "headtest")) { // exact 5-bit argmax against the full HQ8 argmax on every position of the eval windows, widths 1-8
        std::vector<int> tk(4096), hist2; FILE *f = fopen(av[4], "rb"); if (fread(tk.data(), 4, 4096, f) != 4096) return 1; fclose(f); int bad = 0, n = 0, wd = 1; std::vector<int> cn; h5 = false;
        for (int w = 0; w < 8; ++w) { reset(); for (int p = 0; p < 511;) { int M = std::min(511 - p, wd); wd = wd % 8 + 1; forward(&tk[w * 512 + p], M, p, true); int a[8], b[8], c; CK(cudaMemcpy(a, amax, 4 * M, cudaMemcpyDeviceToHost)); CK(cudaMemset(h5cnt, 0, 4)); headexact(M, h5cnt); CK(cudaMemcpy(b, amax, 4 * M, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&c, h5cnt, 4, cudaMemcpyDeviceToHost)); for (int i = 0; i < M; ++i) bad += a[i] != b[i]; n += M; cn.push_back(c); p += M; } }
        std::sort(cn.begin(), cn.end()); double s = 0; for (int c : cn) s += c; printf("HEADTEST positions %d, argmax differs %d; rows rescored per call: mean %.0f median %d p90 %d max %d of %d\n", n, bad, s / cn.size(), cn[cn.size() / 2], cn[cn.size() * 9 / 10], cn.back(), head.rows);
        for (int k : { 1, 2, 3, 4, 8 }) { std::vector<double> t[2]; for (int i = 0; i < 80; ++i) { CK(cudaDeviceSynchronize()); double x = now(); if (i & 1) headexact(k, nullptr); else headfull(k); CK(cudaDeviceSynchronize()); t[i & 1].push_back(now() - x); } for (auto &v : t) std::sort(v.begin(), v.end()); printf("HEADTIME w=%d full p10 %.3f median %.3f ms, 5-bit exact p10 %.3f median %.3f ms\n", k, t[0][4] * 1e3, t[0][20] * 1e3, t[1][4] * 1e3, t[1][20] * 1e3); }
        return 0; }
    if (!strcmp(av[3], "cost")) { // time of one verify step per width and of one draft, interleaved
        std::vector<int> tk(200); FILE *f = fopen(av[4], "rb"); if (fread(tk.data(), 4, 200, f) != 200) return 1; fclose(f); std::vector<double> t[10]; int o[8];
        reset(); for (int p = 0; p < 128; p += MAXM) { forward(&tk[p], MAXM, p, false); mtp(&tk[p + 1], hy, std::min((int)MAXM, 127 - p), p, false); }
        for (int r = 0; r < 60; ++r) for (int w = 1; w <= 9; ++w) { CK(cudaStreamSynchronize(SM)); double a = now(); if (w < 9) { forward(&tk[128], w, 128, true); CK(cudaMemcpy(o, amax, 4 * w, cudaMemcpyDeviceToHost)); accept(1); if (r % 4) npend = r % 16; } else { mtp(&tk[128], mhy, 1, 127, true); CK(cudaMemcpy(o, amax, 8, cudaMemcpyDeviceToHost)); } t[w].push_back(now() - a); }
        for (int w = 1; w <= 9; ++w) { std::sort(t[w].begin(), t[w].end()); printf("COST %s%d p10 %.3f ms median %.3f ms\n", w < 9 ? "verify " : "draft ", w < 9 ? w : 1, t[w][6] * 1e3, t[w][30] * 1e3); } return 0; }
    if (!strcmp(av[3], "consist")) { // the same tokens one at a time, in groups, and with rejected drafts: hidden and logits must match bit for bit
        std::vector<int> tk(200); FILE *f = fopen(av[4], "rb"); if (fread(tk.data(), 4, 200, f) != 200) return 1; fclose(f); const int V = 248320, N = 24; bool bad = false;
        auto run = [&](int g, int junk) { std::vector<std::vector<float>> o(N); reset(); for (int p = 0; p < 128; p += MAXM) forward(&tk[p], MAXM, p, false);
            for (int p = 0; p < N; p += g) { int k = std::min(g, N - p), ch[8]; for (int i = 0; i < k + junk; ++i) ch[i] = i < k ? tk[128 + p + i] : 1000 + 37 * i; forward(ch, k + junk, 128 + p, true); accept(k); int am[8]; CK(cudaMemcpy(am, amax, 4 * k, cudaMemcpyDeviceToHost)); if (h5) headfull(k + junk); // the 5-bit head writes no logits
                for (int i = 0; i < k; ++i) { o[p + i].resize(HW + V + 1); o[p + i][HW + V] = (float)am[i]; CK(cudaMemcpy(o[p + i].data(), hy + (size_t)i * HW, HW * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(o[p + i].data() + HW, lg + (size_t)i * V, V * 4, cudaMemcpyDeviceToHost)); } } return o; };
        auto ref = run(1, 0); struct { int g, j; } cs[] = { { 1, 0 }, { 2, 0 }, { 3, 0 }, { 4, 0 }, { 8, 0 }, { 1, 1 }, { 1, 2 }, { 2, 3 } };
        for (auto c : cs) { auto o = run(c.g, c.j); int first = -1, n = 0; double mx = 0; for (int i = 0; i < N; ++i) { if (memcmp(o[i].data(), ref[i].data(), o[i].size() * 4)) { if (first < 0) first = i; ++n; } for (int v = HW; v < HW + V; ++v) mx = std::max(mx, (double)fabs(o[i][v] - ref[i][v])); }
            bad |= n > 0; printf("group %d rejected %d: %d/%d tokens differ, first %d, max logit difference %.4g\n", c.g, c.j, n, N, first, mx); }
        return bad; }
    if (!strcmp(av[3], "eval")) {
        std::string tr = av[4]; int wn = atoi(av[5]); std::vector<int> tok(4096); FILE *f = fopen((tr + "/tokens.u32").c_str(), "rb"); if (fread(tok.data(), 4, 4096, f) != 4096) return 1; fclose(f);
        f = fopen((tr + "/logits.f32").c_str(), "rb"); const int V = 248320; std::vector<float> a((size_t)MAXM * V), b(V); double nll = 0, rnll = 0, se = 0, sr = 0, mx = 0; int n = 0, agree = 0; double tt = 0;
        for (int w = 0; w < wn; ++w) { reset();
            const int SP = getenv("STEP") ? atoi(getenv("STEP")) : MAXM;
            for (int p = 0; p < 511; p += SP) { int M = std::min(511 - p, SP); double x = now(); forward(&tok[w * 512 + p], M, p, true); CK(cudaDeviceSynchronize()); tt += now() - x; if (p + M <= 256) continue; CK(cudaMemcpy(a.data(), lg, (size_t)M * V * 4, cudaMemcpyDeviceToHost));
                for (int i = 0; i < M; ++i) { if (p + i < 256) continue; if (fread(b.data(), 4, V, f) != (size_t)V) return 1; const float *g = &a[(size_t)i * V]; int t = tok[w * 512 + p + i + 1];
                    auto ce = [&](const float *l) { double m = *std::max_element(l, l + V), s = 0; for (int v = 0; v < V; ++v) s += exp(l[v] - m); return m - l[t] + log(s); };
                    nll += ce(g); rnll += ce(b.data()); agree += std::max_element(g, g + V) - g == std::max_element(b.begin(), b.end()) - b.begin(); for (int v = 0; v < V; ++v) { double e = g[v] - b[v]; se += e * e; sr += (double)b[v] * b[v]; mx = std::max(mx, fabs(e)); } ++n; } } }
        printf("scored %d: PPL gpu %.6f trace %.6f, top-1 agreement %d/%d, relative RMS error %.3e, max abs %.4f, forward %.0f tok/s\n", n, exp(nll / n), exp(rnll / n), agree, n, sqrt(se / sr), mx, wn * 511 / tt);
    } else {
        int n = atoi(av[4]); const int NP = getenv("NP") ? atoi(getenv("NP")) : 6; std::vector<std::vector<int>> prs(NP, std::vector<int>(128)); { FILE *f = fopen(av[5], "rb"); for (int i = 0; i < NP; ++i) { fseek(f, 2048L * i, SEEK_SET); if (fread(prs[i].data(), 4, 128, f) != 128) return 1; } fclose(f); } // 128 tokens from the start of each 512-token window
        std::map<std::pair<int, int>, std::vector<int>> refs; std::vector<int> Ws; for (const char *s = getenv("WS") ? getenv("WS") : "1"; *s; ++s) Ws.push_back(*s - '0');
        FILE *trf = getenv("DTRACE") ? fopen(getenv("DTRACE"), "w") : nullptr;
        const int R0 = getenv("MAXR") ? atoi(getenv("MAXR")) : 16; const int R = getenv("RUNS") ? atoi(getenv("RUNS")) : 5; std::map<int, std::vector<double>> tps, pps;
        for (int r = 0; r <= R; ++r) for (int pi = 0; pi < (r ? NP : 1); ++pi) for (int V : Ws) { auto &pr = prs[pi]; // digit = fixed width; a-h = adaptive, up to 8 tokens per step, stop when the chain's probability falls below thr
            const double thrs[] = { 0, .05, .1, .15, .2, .25, .3, .4, .5 }; int vc = V > 9 ? V - 48 : 0, W = V > 9 ? 8 : V; maxr = R0; const double thr = thrs[vc];
            reset(); double a = now(); int t = 0, am[8];
            for (int p = 0; p < 128; p += MAXM) { forward(&pr[p], MAXM, p, false); if (W > 1) { int k = std::min((int)MAXM, 127 - p); mtp(&pr[p + 1], hy, k, p, false); } }
            // argmax of the final position was computed before the cache warm-up, which does not touch amax
            CK(cudaMemcpy(&t, amax, 4, cudaMemcpyDeviceToHost)); double b = now(); std::vector<int> out{ t }; nlaunch = 0; long wh[9] = { 0 }; long steps = 0, acc = 0, drafted = 0;
            int pos = 128, na = 1; const float *hh = hy + (size_t)(MAXM - 1) * HW; std::vector<int> em{ t }; int hp = 127;
            while ((int)out.size() <= n) { ++steps;
                int w = std::min(W, n + 1 - (int)out.size() + 1); if (w > W) w = W; int ch[8]; ch[0] = t; double cum = 1;
                if (W > 1) { for (int k = 1; k < w; ++k) { if (k == 1) mtp(em.data(), hh, na, hp, true); else mtp(&ch[k - 1], mhy, 1, hp + na + k - 2, true); int o[2]; CK(cudaMemcpy(o, amax, 8, cudaMemcpyDeviceToHost)); ch[k] = o[0]; if (trf) top4(trf, pi, (int)out.size(), k); ++drafted; cum *= *(float *)&o[1]; if (cum < thr) { w = k + (cum >= .5 * thr); break; } } }
                if (trf) w = 1; // draft trace: verify one token, keep the chain's candidates
                ++wh[w]; forward(ch, w, pos, true); CK(cudaMemcpy(am, amax, 4 * w, cudaMemcpyDeviceToHost));
                na = 1; while (na < w && ch[na] == am[na - 1]) ++na;
                em.assign(am, am + na); for (int v : em) out.push_back(v); acc += na - 1; hp = pos; pos += na; accept(na); t = am[na - 1]; hh = hy; }
            double c = now(); out.resize(n + 1); if (trf) { fprintf(trf, "T %d", pi); for (int v : out) fprintf(trf, " %d", v); fprintf(trf, "\n"); fflush(trf); } auto &ref = refs[{ 0, pi }]; if (ref.empty()) ref = out; int same = 0; while (same <= n && out[same] == ref[same]) ++same;
            double v = n / (c - b); if (r) { tps[V].push_back(v); pps[V].push_back(128 / (b - a)); }
            timespec ts; clock_gettime(CLOCK_REALTIME, &ts); double te = ts.tv_sec + ts.tv_nsec * 1e-9; printf("RUN %d %c %d %.3f %.3f %.2f %.1f %ld %d %d %ld %ld\n", r, "0abcdefgh"[V > 9 ? V - 48 : 0], W, te - (now() - a), te, v, 128 / (b - a), steps, pi, same == n + 1, acc, drafted); printf("WIDTHS %c %d %d", V > 9 ? "0abcdefgh"[V - 48] : '0', W, pi); for (int q = 1; q <= 8; ++q) printf(" %ld", wh[q]); printf(" %d\n", r);
            printf("%s W=%d pp128 %.0f tg%d %.2f tok/s  steps %ld  accepted %ld/%ld  launches/step %ld  %s\n", r ? "run " : "warm", W, 128 / (b - a), n, v, steps, acc, drafted, nlaunch / steps, same == n + 1 ? "output equal to first run" : "OUTPUT DIFFERS"); if (same <= n) printf("   first difference at %d\n", same); fflush(stdout); }
        for (auto &x : tps) { auto s = x.second, q = pps[x.first]; std::sort(s.begin(), s.end()); std::sort(q.begin(), q.end()); printf("MEDIAN %c W=%d tg%d %.2f tok/s (min %.2f max %.2f), pp128 %.0f, n=%zu\n", "0abcdefgh"[x.first > 9 ? x.first - 48 : 0], x.first > 9 ? 8 : x.first, n, s[s.size() / 2], s[0], s.back(), q[q.size() / 2], s.size()); }
    }
}
