#ifndef LINFER_CUDA_RESIDENT_H
#define LINFER_CUDA_RESIDENT_H
// GPU-resident Qwen4-35B-A3B + Engram + MTP on one CUDA device, through the driver API.
// Contract: SPEC_CARDS/CUDA_RESIDENT.md. Kernels: cuda/resident.cu, built and embedded by cuda/embed.py.
// All weights, caches and recurrent states live on the device; a step is one replayed graph.
// One session per process, one call at a time. A refused request leaves the session usable; a failed driver call ends it.
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <linfer_resident_ptx.h>
#include <linfer_sm121a_ptx.h>
#include "vit.h"

enum { RH = 2048, RHC = 4, RHW = 8192, RNE = 256, RTK = 8, REI = 512, RLAYERS = 40, RVOCAB = 248320, RCHUNK = 128, RSTEP = 8,
       RMAXPOS = 2048, RPEND = 16, RPU = 260, RHCT = 2240, RDRAFT = 65536, RSLOTS = 32, RPAD = 248044, RQA = 144, RQA4 = 64,
       RGN = 16, RGW = RGN + 2, RGI = RNE + RCHUNK * RTK / RGN, // work items of a prompt chunk: kern GN, GW, GI
       RCHATS = 64, RSPEND = RPEND + RSTEP, RPART = RCHATS * 8 * 260, RCR = 16, RPR = 32, RDCHATS = 8 }; // RPART: partial sums of k_hdown for a step of up to RCHATS rows, kern PS each. RSPEND: kern SPEND. RCR, RPR: kern CR, PR. RDCHATS: with more chats than that, nobody drafts
typedef uint64_t Dev; // device address
typedef struct { Dev w; int32_t rows, groups, bits; float off; } RMat;            // kern: Mat
typedef struct { RMat m; Dev q; int32_t qstride; Dev y; int32_t ystride; Dev ring; } RJob; // kern: Job
typedef struct { int32_t n, M, first[5]; RJob j[4]; } RJobs;                       // kern: Jobs
typedef struct { int32_t pos, np, flush; } RStep;                                  // kern: Step
typedef struct { RStep s; int32_t slot, i, n; } RRow;                                    // kern: Row
_Static_assert(sizeof(RMat) == 24 && sizeof(RJob) == 64 && sizeof(RJobs) == 288 && sizeof(RStep) == 12 && sizeof(RRow) == 24, "kernel ABI");

#define RKERNELS(X) \
    X(quant, "_Z7k_quantPKfiiP2QAS2_") X(hnorm, "_Z7k_hnormPKfS0_iiPfP2QAiPK4Step") X(hdown, "_Z7k_hdownPKfS0_3MatS1_PfS2_") \
    X(silu, "_Z12k_silu_quantPKfP2QAi") X(hmix, "_Z6k_hmixPKfS0_PfS1_P2QAS3_") \
    X(hup4, "_Z5k_hupILi4EEvPKfS1_3MatiPfS3_P2QAS5_") X(hup8, "_Z5k_hupILi8EEvPKfS1_3MatiPfS3_P2QAS5_") X(inject, "_Z8k_injectPfPKfS1_i") \
    X(deltanet, "_Z10k_deltanetILi0EEvPKfS1_S1_S1_S1_S1_S1_S1_PfS2_PK4StepiS2_iS2_") X(deltanetp, "_Z10k_deltanetILi1EEvPKfS1_S1_S1_S1_S1_S1_S1_PfS2_PK4StepiS2_iS2_") \
    X(deltanetq, "_Z12k_deltanet_qILi0EEvPKfS1_S1_S1_S1_S1_S1_S1_PfS2_PK4StepiS2_iS2_P2QAi") X(deltanetqp, "_Z12k_deltanet_qILi1EEvPKfS1_S1_S1_S1_S1_S1_S1_PfS2_PK4StepiS2_iS2_P2QAi") \
    X(kv, "_Z4k_kvILi0EEvPKfS1_S1_PfS2_PK4StepPK6float2") X(kvp, "_Z8k_kv_parPKfS0_S0_PfS1_PK4StepPK6float2i") \
    X(kvi8, "_Z7k_kv_i8PKfS0_S0_PhS1_PK4StepPK6float2i") X(kvpi8, "_Z11k_kv_par_i8PKfS0_S0_PhS1_PK4StepPK6float2ii") \
    X(attn, "_Z6k_attnILi0EEvPKfS1_S1_S1_PfPK4StepiPK6float2") X(attnp, "_Z10k_attn_parPKfS0_S0_S0_PfPK4StepPK6float2i") X(attnw, "_Z7k_attnwPKfS0_S0_S0_PfPK4StepPK6float2") \
    X(attni8, "_Z9k_attn_i8PKfS0_PKhS2_PfPK4StepiPK6float2iP2QAi") X(attnpi8, "_Z13k_attn_par_i8PKfS0_PKhS2_PfPK4StepPK6float2iiP2QAi") X(attnwi8, "_Z10k_attnw_i8PKfS0_PKhS2_PfPK4StepPK6float2i") \
    X(route, "_Z7k_routePKfPiPf") X(route_swiglu, "_Z14k_route_swigluPKfPiPfS0_S0_iP2QAif") \
    X(swiglu, "_Z8k_swigluPKfS0_iP2QAi") X(moe_out, "_Z9k_moe_outPfPKfS1_S1_S1_S1_i") X(embed, "_Z7k_embedPKhPKiiPfi") \
    X(engram, "_Z8k_engramPKhPKxP2QAi") X(ple_gate, "_Z10k_ple_gatePKfS0_S0_Pf") X(ple_out, "_Z9k_ple_outILi0EEvPfPKfS2_S2_iPK4StepS0_") X(ple_outp, "_Z9k_ple_outILi1EEvPfPKfS2_S2_iPK4StepS0_") \
    X(argmax, "_Z8k_argmaxPKfiPiPf") X(bcast, "_Z11k_bcast_addPfPKfi") X(head4, "_Z7k_head4PKhPh") X(headc, "_Z7k_headcPKhPh") \
    X(hthr, "_Z6k_hthrPKfPKii3MatPK2QAPfPi") X(hlist, "_Z7k_hlistPKfS0_iiPiS1_") X(hpick, "_Z7k_hpickPKfPKiiPi") \
    X(gu2, "_Z8k_expertILi2ELi4EEvPKhmiifPKiPK2QAiPf") X(ex2, "_Z8k_expertILi2ELi2EEvPKhmiifPKiPK2QAiPf") \
    X(gu3, "_Z8k_expertILi3ELi4EEvPKhmiifPKiPK2QAiPf") X(ex3, "_Z8k_expertILi3ELi2EEvPKhmiifPKiPK2QAiPf") \
    X(gu7, "_Z8k_expertILi7ELi4EEvPKhmiifPKiPK2QAiPf") X(ex7, "_Z8k_expertILi7ELi2EEvPKhmiifPKiPK2QAiPf") \
    X(items, "_Z7k_itemsPKiiPi") X(guw2, "_Z9k_expertwILi2ELi4EEvPKhmiifPKiPK2QAiPf") X(exw2, "_Z9k_expertwILi2ELi2EEvPKhmiifPKiPK2QAiPf") \
    X(guw3, "_Z9k_expertwILi3ELi4EEvPKhmiifPKiPK2QAiPf") X(exw3, "_Z9k_expertwILi3ELi2EEvPKhmiifPKiPK2QAiPf") \
    X(guw7, "_Z9k_expertwILi7ELi4EEvPKhmiifPKiPK2QAiPf") X(exw7, "_Z9k_expertwILi7ELi2EEvPKhmiifPKiPK2QAiPf") X(exwtc7, "_Z13k_expertw_tc7PKhmiifPKiPK2QAiPf") \
    X(gemmtc8, "_Z9k_gemm_tcILi8EEv4Jobs") X(gemmtc16, "_Z9k_gemm_tcILi16EEv4Jobs") X(gemmtc32, "_Z9k_gemm_tcILi32EEv4Jobs") \
    X(repack2, "_Z8k_repackILi2EEvPh") X(repack3, "_Z8k_repackILi3EEvPh") X(repack4, "_Z8k_repackILi4EEvPh") X(repack7, "_Z8k_repackILi7EEvPh") X(repack8, "_Z8k_repackILi8EEvPh") \
    X(df_pack_taps, "k_df_pack_taps") X(df_rms_quant, "k_df_rms_quant") X(df_kv_store, "k_df_kv_store") X(df_blk_k, "k_df_blk_k") \
    X(df_conv_prep, "k_df_conv_prep") X(df_conv_fin_rms, "k_df_conv_fin_rms") X(df_attn, "k_df_attn") X(df_swiglu, "k_df_swiglu") \
    X(df_top16_part, "k_df_top16_part") X(df_select_walk, "k_df_select_walk") X(inject_vis, "k_inject_vis")
enum {
#define X(id, name) RK_##id,
    RKERNELS(X)
#undef X
    RK_COUNT
};
#define RDRIVER(X) \
    X(cuInit, (unsigned)) X(cuDeviceGet, (int *, int)) X(cuCtxCreate_v2, (void **, unsigned, int)) X(cuCtxDestroy_v2, (void *)) \
    X(cuCtxPushCurrent_v2, (void *)) X(cuCtxPopCurrent_v2, (void **)) X(cuModuleLoadData, (void **, const void *)) \
    X(cuModuleGetFunction, (void **, void *, const char *)) X(cuMemAlloc_v2, (Dev *, size_t)) X(cuMemsetD8_v2, (Dev, unsigned char, size_t)) \
    X(cuMemHostAlloc, (void **, size_t, unsigned)) X(cuMemcpyHtoD_v2, (Dev, const void *, size_t)) X(cuMemcpyDtoH_v2, (void *, Dev, size_t)) \
    X(cuMemcpyHtoDAsync_v2, (Dev, const void *, size_t, void *)) X(cuMemcpyDtoHAsync_v2, (void *, Dev, size_t, void *)) \
    X(cuMemcpyDtoDAsync_v2, (Dev, Dev, size_t, void *)) \
    X(cuLaunchKernel, (void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **)) \
    X(cuStreamCreate, (void **, unsigned)) X(cuStreamSynchronize, (void *)) X(cuStreamBeginCapture_v2, (void *, int)) X(cuStreamEndCapture, (void *, void **)) \
    X(cuGraphInstantiateWithFlags, (void **, void *, unsigned)) X(cuGraphDestroy, (void *)) X(cuGraphLaunch, (void *, void *))

typedef struct { char name[64]; int bits, had, rows, cols; Dev d; uint64_t bytes; } RTensor;
typedef struct { Dev norm; RMat down, up, inj; int has; } RHyper;
typedef struct { RHyper a, m; int sa; RMat qkv, z, da, db, out, q, k, v, o, gate, shg, shu, shd, shw, gu, ex; Dev cw, alog, dtb, dn, qn, kn, cv, rec, pend, K, V, ccv, crec, cpend, cK, cV; } RLayer; // c...: one part per parallel chat
typedef struct { int32_t tok[RCHUNK]; int64_t rows[RCHUNK * 16]; RStep st; RRow row[RCHATS]; } RSlot; // pinned staging

typedef struct { int used, pos, np, base, open, hid; int32_t last[2], t[RSTEP]; } RChat; // last: newest first. open: tokens of a step that waits for keep. hid: rows in chid that the drafter has not seen, 0 if the chat cannot draft; t: the tokens after them, all but the newest (with an open step: its tokens)
// The best RTOP tokens after a row for a sampler on the host: highest score first, equal scores by token.
// What is not a number or -inf is left out; the rest of `out` is then filled with token 0 at -inf.
enum { RTOP = 256 };
typedef struct { uint32_t tok; float score; } RTop;
static inline int r_top_after(RTop a, RTop b) { return a.score < b.score || (a.score == b.score && a.tok > b.tok); }
static inline void r_top_sink(RTop *h, int n, RTop x) { // heap with the worst on top: x takes its place
    int i = 0;
    for (int c; (c = 2 * i + 1) < n; i = c) {
        if (c + 1 < n && r_top_after(h[c + 1], h[c])) ++c;
        if (!r_top_after(h[c], x)) break;
        h[i] = h[c];
    }
    h[i] = x;
}
static inline void r_top(const float *x, int n, RTop *out) {
    typedef float V __attribute__((vector_size(16)));
    typedef int64_t W __attribute__((vector_size(16)));
    for (int i = 0; i < RTOP; ++i) out[i] = (RTop){ 0, -INFINITY };
    for (int i = 0; i < n; i += 16) {
        float worst = out[0].score;
        if (i + 16 <= n) { // most blocks hold nothing better
            V v[4];
            memcpy(v, x + i, sizeof v);
            W any = (W)((v[0] > worst) | (v[1] > worst) | (v[2] > worst) | (v[3] > worst));
            if (!(any[0] | any[1])) continue;
        }
        for (int j = i; j < n && j < i + 16; ++j) // tokens come in rising order, so an equal score never replaces one
            if (x[j] > out[0].score) r_top_sink(out, RTOP, (RTop){ (uint32_t)j, x[j] });
    }
    for (int k = RTOP - 1; k > 0; --k) { RTop t = out[k]; out[k] = out[0]; r_top_sink(out, k, t); }
}
typedef struct { int slot, width, n, drafted; int32_t tok[RSTEP], next[RSTEP]; RTop *top; } RAsk; // top: NULL, or room for the best RTOP tokens after each

typedef struct {
    Dev in_norm, post_norm, qn, kn, ac_base, mc_base, K, V;
    RMat ac_proj, mc_proj, k, v, q, o, gate, up, down;
} RDfLayer;

typedef struct {
    int on, ready, cpos, ccount, kpos, df_prob;
    int32_t props[RSTEP]; float probs[RSTEP];
    RTensor *t; int nt; Dev G;
    RMat fc, sel_proj, head_m;
    Dev hidden_norm, norm, pred_cb, succ_cb, rope;
    RDfLayer l[5];
    Dev tap, q160, ctx, q32, q96, h, hn, dyn, qr, kr, vr, kb, vb, sub, g0, u0, hproj, pvals, pids, tok, props_d, st;
} RDFlash;

enum { RKEPT = 16, RKEPT_MIN = 2 * RCHUNK, RKEPT_TAIL = 16 }; // RKEPT_TAIL: the end of a prompt opens the answer and differs in the next one, so it is not kept
typedef struct { Dev d; int32_t *tok; int n, mtp; uint64_t bytes, used; } RKept; // the session's state after the first n tokens of a prompt, a multiple of RCHUNK. tok: n + 1 tokens, as the drafter's last entry depends on the next one. mtp: with the drafter's cache. d: 0 if free

typedef struct LinferResident {
    void *lib, *ctx, *mod, *s, *k[RK_COUNT], *gemm[4][6], *scan[4], *exact[4];
#define X(name, args) int (*name) args;
    RDRIVER(X)
#undef X
    char err[160]; // first driver or model error; ends the session
    const char *bad; // why the last request was refused
    RTensor *t; int nt; RLayer l[RLAYERS], mt; RHyper fin, mix; RMat head, head4, pk, pv, fce, fch;
    Dev G, E, emb, headc, pnk, pnq, pnc, pcw, nemb, nhid, st, rope, part;
    Dev hy, nr, dn, up, inj, bufA, bufZ, b32a, b32b, br, att, exg, exo, shg, shu, sho, shw, rl, lg, wt, gv, kp, vp, qnm, knm, plecv, mhy, emb1, embp;
    Dev qn4, qs, qp, qr, qe, qsh, qo, qh, sel, tok, amax, rows, ub, ba, bv, bi, thr, cnt, list, items;
    RSlot *slot; int32_t *out; unsigned nslot; float *scores; // scores: pinned, RSTEP x RVOCAB, made for the first sampled step
    uint64_t mult[3], vs[16], vo[16], launches;
    int32_t hist[RMAXPOS]; int len;       // tokens whose state is committed
    int verified, pbase, npend;           // tokens of the open step; pending recurrent updates
    int hpos, hoff, hcount, chain, mtpos; // hidden states usable by the drafter: position, row, count; next chained entry; MTP cache length
    RChat chat[RCHATS]; int chats, par; Dev crow, cplecv, chid, phy, pmhy; // parallel chats: slots allocated, set while a shared step is launched; phy and pmhy stand for hy and mhy there
    RKept kept[RKEPT]; uint64_t kept_cap, kept_clock; int fresh, reused; // fresh: run the next prompts in full and keep nothing; starts of earlier prompts: most bytes in all (0: keep none), time of last use; tokens the last prompt did not have to run
    void (*between)(void *); void *between_arg; // called between the chunks of a prompt
    struct { int kind, M, a, b; void *x; } g[192]; int ng;
    int maxpos, kv_i8, zero_copy, cv_epoch, has_sm121a, omma_all;
    float router_tau;
    int32_t *dhist; char bad_buf[64];
    void *mod_sm121a, *k_qfp4, *k_gomma, *k_eomma, *k_swfp4;
    int (*cuDeviceGetAttribute)(int *, int, int);
    int (*cuMemHostGetDevicePointer_v2)(Dev *, void *, unsigned);
    int (*cuMemFreeHost)(void *);
    void *mapped_host[4]; int nmapped;
    Dev qp4, qr4, qo4, qe4;
    RDFlash df;
    LinferVit vit;
    int vit_on, vis_active, rope_dirty;
    Dev vis_buf, vis_mtp;
    float *rope_1d;
    int (*cuMemFree_v2)(Dev);
    int (*cuModuleUnload)(void *);
} LinferResident;

static inline int r_maxpos(const LinferResident *r) { return r->maxpos ? r->maxpos : RMAXPOS; }
static inline int32_t *r_hist_ptr(LinferResident *r) { return r->dhist ? r->dhist : r->hist; }

__attribute__((format(printf, 2, 3))) static inline int RF(LinferResident *r, const char *f, ...) { va_list a; va_start(a, f); vsnprintf(r->err, sizeof r->err, f, a); va_end(a); return EIO; }
#define RC(call) do { int rc_ = r->call; if (rc_ && !r->err[0]) RF(r, "%.60s: CUDA error %d", #call, rc_); } while (0)
static inline void r_go(LinferResident *r, int k, int gx, int gy, int th, void **a) { ++r->launches; if (!r->err[0]) RC(cuLaunchKernel(r->k[k], gx, gy, 1, th, 1, 1, 0, r->s, a, NULL)); }
#define A(x) &(Dev){(x)}
#define I(x) &(int32_t){(x)}
#define FL(x) &(float){(x)}
#define SZ(x) &(uint64_t){(x)}
#define GO(k, gx, gy, th, ...) r_go(r, RK_##k, gx, gy, th, (void *[]){ __VA_ARGS__ })
static inline Dev r_new(LinferResident *r, size_t n) { Dev p = 0; if (r->err[0]) return 0; RC(cuMemAlloc_v2(&p, n)); if (!r->err[0]) RC(cuMemsetD8_v2(p, 0, n)); return p; }

static inline RTensor *r_find(LinferResident *r, const char *a, const char *b) {
    char n[80]; snprintf(n, sizeof n, "%s%s", a, b);
    for (int i = 0; i < r->nt; ++i) if (!strncmp(r->t[i].name, n, 64)) return r->t + i;
    return NULL;
}
static inline Dev r_vec(LinferResident *r, const char *a, const char *b, int n) {
    RTensor *t = r_find(r, a, b); if (r->err[0]) return 0;
    if (!t || t->bits != 32 || t->bytes < 4ull * n) { RF(r, "tensor %s%s: need %d float32", a, b, n); return 0; }
    return t->d;
}
static inline RMat r_mat_in(LinferResident *r, const char *a, const char *b, int bits, int had, int rows, int cols) { // had 64: rows are stored in the Hadamard-64 basis, 0: as they are
    static const float off[9] = { [2] = -1.5f, [3] = -4.f, [4] = -8.f, [7] = 0.f, [8] = -128.f }; RTensor *t = r_find(r, a, b); RMat z = { 0, rows, cols / 64, bits, (bits == 7 && had) ? 1.f : off[bits] };
    if (r->err[0]) return z;
    if (!t || t->bits != bits || t->had != had || t->rows != rows || t->cols != cols) { RF(r, "tensor %s%s: need %dx%d at %d bits, %srotated", a, b, rows, cols, bits, had ? "" : "un"); return z; }
    z.w = t->d; return z;
}
static inline int r_is_rot(RMat m) { return m.bits == 2 || m.bits == 3 || m.bits == 4 || (m.bits == 7 && m.off != 0.f); }
static inline RMat r_mat(LinferResident *r, const char *a, const char *b, int bits, int rows, int cols) {
    RTensor *t = r_find(r, a, b);
    int had = (bits == 7) ? (t ? t->had : 0) : (bits < 8 ? 64 : 0);
    return r_mat_in(r, a, b, bits, had, rows, cols);
}
static inline int r_bits(LinferResident *r, const char *a, const char *b, int alt, int bits) { RTensor *t = r_find(r, a, b); return t && t->bits == alt ? alt : bits; } // alt if stored so, else the usual width
static inline RMat r_dense(LinferResident *r, const char *a, const char *b, int rows, int cols) {
    RTensor *t = r_find(r, a, b);
    int bits = (t && (t->bits == 3 || t->bits == 7 || t->bits == 8)) ? t->bits : 4;
    return r_mat(r, a, b, bits, rows, cols);
}
static inline RHyper r_hyper(LinferResident *r, const char *p, const char *s, int inj) {
    char b[64]; snprintf(b, sizeof b, "%s%s", p, s);
    RHyper h = { r_vec(r, b, ".norm", RHW), r_mat_in(r, b, ".down", r_bits(r, b, ".down", 4, 8), 0, 256, RHW), r_mat(r, b, ".up", r_bits(r, b, ".up", 4, 8), RHW, 256), { 0, 0, 0, 0, 0 }, inj };
    if (inj) h.inj = r_mat(r, b, ".inj", 8, RHC, RHW);
    return h;
}
static inline void r_moe_weights(LinferResident *r, RLayer *y, const char *b) {
    y->gate = r_mat(r, b, ".moe.gate", 8, RNE, RH); y->shw = r_mat(r, b, ".moe.sh_w", 8, 1, RH);
    y->shg = r_dense(r, b, ".moe.sh_g", REI, RH); y->shu = r_dense(r, b, ".moe.sh_u", REI, RH); y->shd = r_dense(r, b, ".moe.sh_d", RH, REI);
    RTensor *et = r_find(r, b, ".moe.exp_gu");
    const int e = (et && (et->bits == 2 || et->bits == 7)) ? et->bits : 3; // one width per layer
    y->gu = r_mat(r, b, ".moe.exp_gu", e, RNE * 2 * REI, RH); y->ex = r_mat(r, b, ".moe.exp_dn", e, RNE * RH, REI);
}
static inline void r_attn_weights(LinferResident *r, RLayer *y, const char *b) {
    const size_t mp = (size_t)r_maxpos(r), kv_by = r->kv_i8 ? mp * 520 : mp * 512 * 4;
    y->sa = 1; y->q = r_dense(r, b, ".sa.q", RHW, RH); y->k = r_dense(r, b, ".sa.k", 512, RH); y->v = r_dense(r, b, ".sa.v", 512, RH); y->o = r_dense(r, b, ".sa.o", RH, 4096);
    y->qn = r_vec(r, b, ".sa.qn", 256); y->kn = r_vec(r, b, ".sa.kn", 256); y->K = r_new(r, kv_by); y->V = r_new(r, kv_by);
}

typedef struct { int fd; uint8_t *dst; uint64_t base_off; size_t total, chunk; uint64_t next; int bad; pthread_mutex_t mu; } RPreadPool;
static inline void *r_pread_worker(void *arg) {
    RPreadPool *p = (RPreadPool *)arg;
    for (;;) {
        uint64_t o;
        pthread_mutex_lock(&p->mu); o = p->next; p->next += p->chunk; pthread_mutex_unlock(&p->mu);
        if (o >= p->total) break;
        size_t n = p->total - o < p->chunk ? p->total - o : p->chunk, k = 0;
        while (k < n) {
            ssize_t g = pread(p->fd, (char *)p->dst + o + k, n - k, (off_t)(p->base_off + o + k));
            if (g <= 0) { if (g < 0 && errno == EINTR) continue; __sync_fetch_and_or(&p->bad, 1); break; }
            k += (size_t)g;
        }
        posix_fadvise(p->fd, (off_t)(p->base_off + o), (off_t)n, POSIX_FADV_DONTNEED);
    }
    return NULL;
}

// Copy a whole file to the device (or map directly into unified LPDDR5X via 8-thread parallel pread).
static inline Dev r_load(LinferResident *r, const char *path, uint64_t *size, uint8_t **head, size_t nhead) {
    enum { B = 64 << 20, PB = 256 << 20 }; struct stat s; int fd = open(path, O_RDONLY | O_CLOEXEC); Dev d = 0;
    if (r->err[0]) { if (fd >= 0) close(fd); return 0; }
    if (fd < 0 || fstat(fd, &s) || s.st_size < 64) { RF(r, "%.100s: cannot read", path); if (fd >= 0) close(fd); return 0; }
    *size = (uint64_t)s.st_size;
    if (head) { if (nhead > *size) nhead = *size; *head = malloc(nhead); if (!*head || pread(fd, *head, nhead, 0) != (ssize_t)nhead) RF(r, "%.100s: short read", path); }
    if (!r->err[0] && r->zero_copy && r->nmapped < 4 && r->cuMemHostGetDevicePointer_v2) {
        void *hp = NULL;
        if (r->cuMemHostAlloc(&hp, (size_t)s.st_size, 0x02u /* CU_MEMHOSTALLOC_DEVICEMAP */) == 0 && hp) {
            if (r->cuMemHostGetDevicePointer_v2(&d, hp, 0) == 0 && d) {
                r->mapped_host[r->nmapped++] = hp;
                RPreadPool pool = { fd, (uint8_t *)hp, 0, (size_t)s.st_size, 32 << 20, 0, 0, PTHREAD_MUTEX_INITIALIZER };
                pthread_t th[8];
                for (int i = 0; i < 8; ++i) pthread_create(&th[i], NULL, r_pread_worker, &pool);
                for (int i = 0; i < 8; ++i) pthread_join(th[i], NULL);
                if (pool.bad) RF(r, "%.100s: short read", path);
                close(fd);
                return d;
            }
            if (r->cuMemFreeHost) r->cuMemFreeHost(hp);
        }
    }
    RC(cuMemAlloc_v2(&d, s.st_size));
    uint8_t *pbuf = (!r->err[0] && s.st_size >= PB) ? (uint8_t *)malloc(PB) : NULL;
    if (pbuf) {
        for (off_t o = 0; o < s.st_size && !r->err[0]; o += PB) {
            size_t n = s.st_size - o < PB ? (size_t)(s.st_size - o) : (size_t)PB;
            RPreadPool pool = { fd, pbuf, (uint64_t)o, n, 32 << 20, 0, 0, PTHREAD_MUTEX_INITIALIZER };
            pthread_t th[8];
            for (int i = 0; i < 8; ++i) pthread_create(&th[i], NULL, r_pread_worker, &pool);
            for (int i = 0; i < 8; ++i) pthread_join(th[i], NULL);
            if (pool.bad) { RF(r, "%.100s: short read", path); break; }
            RC(cuMemcpyHtoD_v2(d + o, pbuf, n));
        }
        free(pbuf);
        close(fd); return d;
    }
    for (off_t o = 0; o < s.st_size && !r->err[0]; o += B) {
        size_t n = s.st_size - o < B ? (size_t)(s.st_size - o) : B, k = 0;
        while (k < n) { ssize_t g = pread(fd, (char *)r->slot + k, n - k, o + k); if (g <= 0) { RF(r, "%.100s: short read", path); break; } k += g; }
        if (!r->err[0]) RC(cuMemcpyHtoD_v2(d + o, r->slot, n));
        posix_fadvise(fd, o, n, POSIX_FADV_DONTNEED);
    }
    close(fd); return d;
}
static inline uint32_t r_u32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline uint64_t r_u64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static inline uint64_t r_mix64(uint64_t v) { v += 0x9E3779B97F4A7C15ull; v = (v ^ v >> 30) * 0xBF58476D1CE4E5B9ull; v = (v ^ v >> 27) * 0x94D049BB133111EBull; return v ^ v >> 31; }
static inline uint64_t r_tile_count(const RTensor *t) { return ((uint64_t)t->rows + 63) / 64 * (((uint64_t)t->cols + 63) / 64); }
static inline void r_table(LinferResident *r, const char *path) { // tensor records; every span must lie inside its bank and the file
    enum { HEAD = 1 << 20 }; uint8_t *h = NULL; uint64_t size = 0; r->G = r_load(r, path, &size, &h, HEAD);
    if (r->err[0]) { free(h); return; }
    uint32_t nb = r_u32(h + 16), nt = r_u32(h + 20);
    if (nb > 4096 || nt > 4096 || 64 + 32ull * nb + 128ull * nt > (size < HEAD ? size : HEAD)) { RF(r, "%.100s: bad header", path); free(h); return; }
    r->t = calloc(nt, sizeof *r->t); if (!r->t) RF(r, "out of memory");
    for (uint32_t i = 0; i < nt && !r->err[0]; ++i) {
        const uint8_t *p = h + 64 + 32 * nb + 128 * i; RTensor *t = r->t + i; uint64_t off = r_u64(p + 88), len = r_u64(p + 96), bo = 0; uint32_t bank = r_u32(p + 84), k = 0; uint16_t f;
        memcpy(t->name, p, 64); t->name[63] = 0; memcpy(&f, p + 68, 2); t->bits = f == 0 ? 2 : f == 1 ? 3 : f == 2 ? 4 : f == 3 ? 8 : f == 6 ? 32 : f == 7 ? 7 : 0; t->had = r_u32(p + 72); t->rows = r_u32(p + 76); t->cols = r_u32(p + 80); t->bytes = len;
        for (; k < nb; ++k) if (r_u32(h + 64 + 32 * k) == bank) { bo = r_u64(h + 64 + 32 * k + 16); break; }
        if (k == nb || bo > size || off > size - bo || len > size - bo - off || t->rows <= 0 || t->cols <= 0) { RF(r, "tensor %s: bad span", t->name); break; }
        t->d = r->G + bo + off;
        const uint64_t tby = t->bits == 7 ? 2432ull : 512ull * t->bits + 128ull;
        if ((t->d & 15) || (t->bits && t->bits <= 8 && r_tile_count(t) * tby > len)) { RF(r, "tensor %s: short or unaligned", t->name); break; }
        r->nt = i + 1;
    }
    free(h);
}
static inline void r_tiles(LinferResident *r, int k, Dev w, int by, Dev d, int dby, uint64_t n) { // one block per tile
    for (uint64_t o = 0; o < n; o += 60000) r_go(r, k, n - o < 60000 ? (int)(n - o) : 60000, 1, 64, (void *[]){ A(w + o * by), A(d + o * dby) });
}

static inline int linfer_resident_close(LinferResident *r) {
    if (!r) return 0;
    if (r->ctx && r->nmapped && r->cuMemFreeHost) {
        r->cuCtxPushCurrent_v2(r->ctx);
        for (int i = 0; i < r->nmapped; ++i) if (r->mapped_host[i]) r->cuMemFreeHost(r->mapped_host[i]);
    }
    int rc = r->ctx ? r->cuCtxDestroy_v2(r->ctx) : 0; // frees the module, memory, graphs and stream
    if (r->lib) dlclose(r->lib);
    for (int i = 0; i < RKEPT; ++i) free(r->kept[i].tok);
    free(r->rope_1d); free(r->df.t); free(r->dhist); free(r->t); free(r); return rc ? EIO : 0;
}
static inline int r_leave(LinferResident *r) { void *c; if (r->ctx) r->cuCtxPopCurrent_v2(&c); return r->err[0] ? EIO : 0; }
static inline int r_enter(LinferResident *r) { if (!r->err[0]) RC(cuCtxPushCurrent_v2(r->ctx)); return r->err[0] != 0; }

static inline int linfer_resident_reset(LinferResident *r) {
    if (r_enter(r)) return EIO;
    RC(cuStreamSynchronize(r->s)); r->len = r->verified = r->npend = r->pbase = r->hcount = r->chain = r->mtpos = r->cv_epoch = r->reused = 0;
    r->df.ready = r->df.cpos = r->df.ccount = r->df.kpos = 0;
    r->vis_active = 0;
    if (r->rope_dirty && r->rope_1d) {
        size_t rcnt = (size_t)r_maxpos(r) + 64ull;
        RC(cuMemcpyHtoD_v2(r->rope, r->rope_1d, rcnt * 32 * 8));
        r->rope_dirty = 0;
    }
    for (int l = 0; l < RLAYERS; ++l) if (!r->l[l].sa) { RC(cuMemsetD8_v2(r->l[l].rec, 0, 32 * 128 * 128 * 4)); RC(cuMemsetD8_v2(r->l[l].cv, 0, 3 * RHW * 4)); }
    RC(cuMemsetD8_v2(r->plecv, 0, 9 * RHW * 4)); return r_leave(r);
}

static inline void r_kernels(LinferResident *r) {
    RC(cuModuleLoadData(&r->mod, linfer_resident_ptx));
#define X(id, name) if (!r->err[0]) RC(cuModuleGetFunction(&r->k[RK_##id], r->mod, name));
    RKERNELS(X)
#undef X
    for (int i = 0; i < 4 && !r->err[0]; ++i) { // kernels compiled for 1, 2, 4 or 8 tokens, products also for 16 and 32, except that 512 threads leave too few registers
        char n[64]; for (int j = 0; j < (i < 3 ? 6 : 4) && !r->err[0]; ++j) { snprintf(n, sizeof n, "_Z6k_gemmILi%dELi%dEEv4Jobs", 1 << i, 1 << j); RC(cuModuleGetFunction(&r->gemm[i][j], r->mod, n)); }
        snprintf(n, sizeof n, "_Z7k_hscanILi%dEEvPKhiPK2QAiPfS5_Pii", 1 << i); if (!r->err[0]) RC(cuModuleGetFunction(&r->scan[i], r->mod, n));
        snprintf(n, sizeof n, "_Z8k_hexactILi%dEEv3MatPK2QAiPKiS5_iPfPi", 1 << i); if (!r->err[0]) RC(cuModuleGetFunction(&r->exact[i], r->mod, n));
    }
    if (r->cuDeviceGetAttribute && r->cuDeviceGet) {
        int dev = 0, cc_maj = 0;
        if (r->cuDeviceGet(&dev, 0) == 0 && r->cuDeviceGetAttribute(&cc_maj, 75 /* CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR */, dev) == 0 && cc_maj >= 12) {
            if (!r->err[0] && r->cuModuleLoadData(&r->mod_sm121a, linfer_sm121a_ptx) == 0 && r->mod_sm121a) {
                if (r->cuModuleGetFunction(&r->k_qfp4, r->mod_sm121a, "k_quant_fp4") == 0 &&
                    r->cuModuleGetFunction(&r->k_gomma, r->mod_sm121a, "k_gemm_omma32") == 0 &&
                    r->cuModuleGetFunction(&r->k_eomma, r->mod_sm121a, "k_expertw_omma") == 0 &&
                    r->cuModuleGetFunction(&r->k_swfp4, r->mod_sm121a, "k_swiglu_fp4") == 0) {
                    r->has_sm121a = 1;
                }
            }
        }
    }
}
enum { G_STEP, G_DRAFT, G_CHAIN, G_PAR, G_PFILL, G_PDRAFT, G_DFLASH };

static inline RTensor *r_df_find(const RDFlash *df, const char *a, const char *b) {
    char n[80]; snprintf(n, sizeof n, "%s%s", a, b);
    for (int i = 0; i < df->nt; ++i) if (!strncmp(df->t[i].name, n, 64)) return df->t + i;
    return NULL;
}
static inline Dev r_df_vec(LinferResident *r, const char *a, const char *b, int n) {
    RTensor *t = r_df_find(&r->df, a, b); if (r->err[0]) return 0;
    if (!t || t->bits != 32 || t->bytes < 4ull * (uint64_t)n) { RF(r, "dflash tensor %s%s: need %d float32", a, b, n); return 0; }
    return t->d;
}
static inline Dev r_df_bf16(LinferResident *r, const char *a, int rows, int cols) {
    RTensor *t = r_df_find(&r->df, a, ""); if (r->err[0]) return 0;
    if (!t || t->bits != 16 || t->rows != rows || t->cols != cols || t->bytes < 2ull * (uint64_t)rows * (uint64_t)cols) {
        RF(r, "dflash tensor %s: need %dx%d bf16", a, rows, cols); return 0;
    }
    return t->d;
}
static inline RMat r_df_mat(LinferResident *r, const char *a, const char *b, int rows, int cols) {
    RTensor *t = r_df_find(&r->df, a, b);
    int bits = t ? t->bits : 0;
    RMat z = { 0, rows, cols / 64, bits, bits == 8 ? -128.f : 0.f };
    if (r->err[0]) return z;
    if (!t || (bits != 7 && bits != 8) || t->had != 0 || t->rows != rows || t->cols != cols) {
        RF(r, "dflash tensor %s%s: need %dx%d nvfp4/hq8", a, b, rows, cols); return z;
    }
    z.w = t->d; return z;
}
static inline void r_df_open(LinferResident *r, const char *model, int mp, uint64_t hf) {
    const char *env = getenv("LINFER_DFLASH2");
    if (env && !strcmp(env, "0")) return;
    char path[512];
    if (env && env[0] && strcmp(env, "1")) snprintf(path, sizeof path, "%s", env);
    else snprintf(path, sizeof path, "%s.dflash2", model);
    if (access(path, R_OK) != 0) {
        if (env && env[0] && strcmp(env, "1")) RF(r, "%.100s: cannot read", path);
        return;
    }
    enum { HEAD = 1 << 20 }; uint8_t *h = NULL; uint64_t size = 0;
    RDFlash *df = &r->df;
    df->G = r_load(r, path, &size, &h, HEAD);
    if (r->err[0]) { free(h); return; }
    uint32_t nb = r_u32(h + 16), nt = r_u32(h + 20);
    if (nb > 256 || nt > 1024 || 64 + 32ull * nb + 128ull * nt > (size < HEAD ? size : HEAD)) {
        RF(r, "%.100s: bad dflash2 header", path); free(h); return;
    }
    df->t = calloc(nt, sizeof *df->t);
    if (!df->t) { RF(r, "out of memory"); free(h); return; }
    for (uint32_t i = 0; i < nt && !r->err[0]; ++i) {
        const uint8_t *p = h + 64 + 32 * nb + 128 * i; RTensor *t = df->t + i;
        uint64_t off = r_u64(p + 88), len = r_u64(p + 96), bo = 0; uint32_t bank = r_u32(p + 84), k = 0; uint16_t f;
        memcpy(t->name, p, 64); t->name[63] = 0; memcpy(&f, p + 68, 2);
        t->bits = f == 3 ? 8 : f == 4 ? 16 : f == 6 ? 32 : f == 7 ? 7 : 0;
        t->had = r_u32(p + 72); t->rows = r_u32(p + 76); t->cols = r_u32(p + 80); t->bytes = len;
        for (; k < nb; ++k) if (r_u32(h + 64 + 32 * k) == bank) { bo = r_u64(h + 64 + 32 * k + 16); break; }
        if (k == nb || !t->bits || bo > size || off > size - bo || len > size - bo - off || t->rows <= 0 || t->cols <= 0) {
            RF(r, "dflash tensor %s: bad span", t->name); break;
        }
        t->d = df->G + bo + off;
        const uint64_t tby = t->bits == 7 ? 2432ull : 512ull * t->bits + 128ull;
        if ((t->d & 15) || (t->bits <= 8 && r_tile_count(t) * tby > len)) {
            RF(r, "dflash tensor %s: short or unaligned", t->name); break;
        }
        df->nt = i + 1;
    }
    free(h);
    if (r->err[0]) return;
    for (int i = 0; i < df->nt && !r->err[0]; ++i) {
        RTensor *t = df->t + i;
        if (t->bits == 7 || t->bits == 8)
            r_tiles(r, t->bits == 7 ? RK_repack7 : RK_repack8, t->d, t->bits == 7 ? 2432 : 4224, 0, 0, r_tile_count(t));
    }
    df->fc = r_df_mat(r, "df.fc", "", RH, 5 * RH);
    df->hidden_norm = r_df_vec(r, "df.hidden_norm", "", RH);
    df->norm = r_df_vec(r, "df.norm", "", RH);
    df->sel_proj = r_df_mat(r, "df.sel_proj", "", 256, RH);
    df->pred_cb = r_df_bf16(r, "df.pred_cb", RVOCAB, 256);
    df->succ_cb = r_df_bf16(r, "df.succ_cb", RVOCAB, 256);
    for (int l = 0; l < 5 && !r->err[0]; ++l) {
        RDfLayer *y = df->l + l; char b[16]; snprintf(b, sizeof b, "df.%d", l);
        y->in_norm = r_df_vec(r, b, ".in_norm", RH);
        y->post_norm = r_df_vec(r, b, ".post_norm", RH);
        y->qn = r_df_vec(r, b, ".qn", 128);
        y->kn = r_df_vec(r, b, ".kn", 128);
        y->ac_base = r_df_vec(r, b, ".ac_base", 4 * RH);
        y->mc_base = r_df_vec(r, b, ".mc_base", 4 * RH);
        y->ac_proj = r_df_mat(r, b, ".ac_proj", 512, RH);
        y->mc_proj = r_df_mat(r, b, ".mc_proj", 512, RH);
        y->k = r_df_mat(r, b, ".k", 256, RH);
        y->v = r_df_mat(r, b, ".v", 256, RH);
        y->q = r_df_mat(r, b, ".q", RH, RH);
        y->o = r_df_mat(r, b, ".o", RH, RH);
        y->gate = r_df_mat(r, b, ".gate", 6144, RH);
        y->up = r_df_mat(r, b, ".up", 6144, RH);
        y->down = r_df_mat(r, b, ".down", RH, 6144);
        y->K = r_new(r, 2048ull * 256 * 4);
        y->V = r_new(r, 2048ull * 256 * 4);
    }
    const char *h8 = getenv("LINFER_DFLASH_HEAD8");
    if (h8 && h8[0] == '1') {
        df->head_m = r->head;
    } else {
        df->head_m = r->head;
        df->head_m.bits = 4;
        df->head_m.off = -8.f + 7.5f / 16;
        df->head_m.rows = RVOCAB;
        df->head_m.w = r_new(r, hf * 2176);
        if (!r->err[0]) r_tiles(r, RK_head4, r->head.w, 4224, df->head_m.w, 2176, hf);
    }
    size_t rcnt = (size_t)mp + 64ull;
    df->rope = r_new(r, rcnt * 64 * 8);
    if (!r->err[0]) {
        float *dr = malloc(rcnt * 128 * sizeof(float));
        if (!dr) RF(r, "out of memory");
        else {
            for (size_t p = 0; p < rcnt; ++p) {
                double pd = (double)p;
                for (int k = 0; k < 64; ++k) {
                    double ang = pd / pow(1e7, (double)(2 * k) / 128.0);
                    dr[p * 128 + 2 * k]     = (float)cos(ang);
                    dr[p * 128 + 2 * k + 1] = (float)sin(ang);
                }
            }
            RC(cuMemcpyHtoD_v2(df->rope, dr, rcnt * 64 * 8));
            free(dr);
        }
    }
    df->tap = r_new(r, 5ull * RCHUNK * RH * 4);
    df->q160 = r_new(r, (size_t)RCHUNK * 160 * RQA);
    df->ctx = r_new(r, (size_t)RCHUNK * RH * 4);
    df->q32 = r_new(r, (size_t)RCHUNK * 32 * RQA);
    df->q96 = r_new(r, 8ull * 96 * RQA);
    df->h = r_new(r, 8ull * RH * 4);
    df->hn = r_new(r, 8ull * RH * 4);
    df->sub = r_new(r, 8ull * RH * 4);
    df->qr = r_new(r, 8ull * RH * 4);
    df->dyn = r_new(r, 8ull * 512 * 4);
    df->kr = r_new(r, (size_t)RCHUNK * 256 * 4);
    df->vr = r_new(r, (size_t)RCHUNK * 256 * 4);
    df->kb = r_new(r, 8ull * 256 * 4);
    df->vb = r_new(r, 8ull * 256 * 4);
    df->g0 = r_new(r, 8ull * 6144 * 4);
    df->u0 = r_new(r, 8ull * 6144 * 4);
    df->hproj = r_new(r, 7ull * 256 * 4);
    df->pvals = r_new(r, 7ull * 64 * 16 * 4);
    df->pids = r_new(r, 7ull * 64 * 16 * 4);
    df->tok = r_new(r, 8 * 4);
    df->props_d = r_new(r, 16 * 4);
    df->st = r_new(r, 2 * sizeof(RStep));
    const char *prob_env = getenv("LINFER_DFLASH_PROB");
    df->df_prob = (!prob_env || prob_env[0] != '0') ? 1 : 0;
    const char *l2_env = getenv("LINFER_L2_PERSIST");
    if (l2_env && l2_env[0] == '1' && !r->err[0] && r->cuDeviceGetAttribute && r->cuDeviceGet) {
        int (*set_lim)(int, size_t) = dlsym(r->lib, "cuCtxSetLimit");
        int (*set_attr)(void *, int, const void *) = dlsym(r->lib, "cuStreamSetAttribute");
        int dev = 0, max_l2 = 0, max_win = 0;
        if (set_lim && set_attr && r->cuDeviceGet(&dev, 0) == 0 &&
            r->cuDeviceGetAttribute(&max_l2, 108 /* CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE */, dev) == 0 &&
            r->cuDeviceGetAttribute(&max_win, 109 /* CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE */, dev) == 0 &&
            max_l2 > 0 && max_win > 0) {
            size_t p_sz = (size_t)max_l2;
            if (set_lim(0x05 /* CU_LIMIT_PERSISTING_L2_CACHE_SIZE */, p_sz) == 0) {
                struct { Dev base_ptr; size_t num_bytes; float hitRatio; int hitProp; int missProp; } win;
                memset(&win, 0, sizeof win);
                win.base_ptr = df->fc.w;
                size_t span = p_sz < (size_t)max_win ? p_sz : (size_t)max_win;
                win.num_bytes = span;
                win.hitRatio = 1.0f;
                win.hitProp = 2;  /* CU_ACCESS_PROPERTY_PERSISTING */
                win.missProp = 0; /* CU_ACCESS_PROPERTY_NORMAL */
                (void)set_attr(r->s, 1 /* CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW */, &win);
            }
        }
    }
    if (!r->err[0]) { RC(cuStreamSynchronize(r->s)); df->on = !r->err[0]; }
}
// `rope`: RMAXPOS + 64 rows of 32 (cos, sin) pairs, computed by the caller. On error *out still holds the message.
static inline int linfer_resident_open(LinferResident **out, const char *model, const char *engram, const float *rope) {
    LinferResident *r = *out = calloc(1, sizeof *r); int dev = 0; if (!r) return ENOMEM;
    if (!(r->lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL))) return RF(r, "libcuda.so.1 not found");
#define X(name, args) if (!(*(void **)&r->name = dlsym(r->lib, #name))) return RF(r, "driver lacks %s", #name);
    RDRIVER(X)
#undef X
    *(void **)&r->cuDeviceGetAttribute = dlsym(r->lib, "cuDeviceGetAttribute");
    *(void **)&r->cuMemHostGetDevicePointer_v2 = dlsym(r->lib, "cuMemHostGetDevicePointer_v2");
    *(void **)&r->cuMemFreeHost = dlsym(r->lib, "cuMemFreeHost");
    *(void **)&r->cuMemFree_v2 = dlsym(r->lib, "cuMemFree_v2");
    *(void **)&r->cuModuleUnload = dlsym(r->lib, "cuModuleUnload");
    const char *mc_env = getenv("LINFER_MAX_CONTEXT");
    int mp = 65536;
    if (mc_env && *mc_env >= '0' && *mc_env <= '9') {
        mp = 0;
        for (const char *p = mc_env; *p >= '0' && *p <= '9' && mp < 262144; ++p) mp = mp * 10 + (*p - '0');
    }
    if (mp < RMAXPOS) mp = RMAXPOS;
    if (mp > 131072) mp = 131072;
    r->maxpos = mp;
    const char *kv_env = getenv("LINFER_KV_INT8");
    r->kv_i8 = (!kv_env || kv_env[0] != '0') ? 1 : 0;
    const char *omma_env = getenv("LINFER_OMMA");
    r->omma_all = (!omma_env || strcmp(omma_env, "0") != 0) ? 1 : 0;
    const char *tau_env = getenv("LINFER_ROUTER_TAU");
    r->router_tau = 1.0f;
    if (tau_env && *tau_env) {
        float tv = strtof(tau_env, NULL);
        if (tv >= 0.5f && tv <= 1.0f) r->router_tau = tv;
    }
    const char *re_env = getenv("LINFER_REUSE_MIB"); r->kept_cap = 1024; // MiB
    if (re_env && *re_env) {
        const char *q = re_env; for (r->kept_cap = 0; *q >= '0' && *q <= '9' && r->kept_cap <= 65536; ++q) r->kept_cap = r->kept_cap * 10 + (uint64_t)(*q - '0');
        if (*q || r->kept_cap > 65536) return RF(r, "LINFER_REUSE_MIB must be 0 to 65536");
    }
    r->kept_cap = r->cuMemFree_v2 ? r->kept_cap << 20 : 0;
    r->dhist = calloc((size_t)mp, sizeof(int32_t));
    if (!r->dhist) return RF(r, "out of memory");
    RC(cuInit(0)); if (!r->err[0]) RC(cuDeviceGet(&dev, 0)); if (!r->err[0]) RC(cuCtxCreate_v2(&r->ctx, 0, dev)); if (r->err[0]) return EIO;
    {
        const char *zc_env = getenv("LINFER_ZERO_COPY");
        r->zero_copy = (zc_env && zc_env[0] == '1') ? 1 : 0;
    }
    r_kernels(r);
    if (!r->err[0]) RC(cuStreamCreate(&r->s, 0));
    if (!r->err[0]) RC(cuMemHostAlloc((void **)&r->slot, 64 << 20, 0)); // staging for the load, then the step slots
    if (r->err[0]) return r_leave(r);
    uint64_t es = 0; r_table(r, model); r->E = r_load(r, engram, &es, NULL, 0);
    // Engram hash: odd multipliers and the first 16 primes above 9,999,999.
    uint64_t half = 0x7FFFFFFFFFFFFFFFull / RVOCAB / 2, p = 9999999, tot = 0;
    for (int i = 0; i < 3; ++i) r->mult[i] = 2 * (r_mix64(1234 + 0x9E3779B97F4A7C15ull * (i + 1)) % half) + 1;
    for (int h = 0; h < 16; ++h) { for (;;) { ++p; int ok = p % 2; for (uint64_t d = 3; ok && d * d <= p; d += 2) ok = p % d != 0; if (ok) break; } r->vs[h] = p; r->vo[h] = tot; tot += p; }
    if (!r->err[0] && es / 4096 < (tot + 59) / 60) RF(r, "Engram shard: %llu bytes, need %llu", (unsigned long long)es, (unsigned long long)((tot + 59) / 60 * 4096)); // 60 rows per page
    RTensor *te = r_find(r, "tok_embd", ""); if (!r->err[0] && (!te || te->bits != 4 || te->had || te->rows != RVOCAB || te->cols != RH)) RF(r, "tensor tok_embd: unexpected format"); r->emb = te ? te->d : 0;
    r->head = r_mat(r, "lm_head", "", 8, RVOCAB, RH); r->head4 = r->head; r->head4.bits = 4; r->head4.off = -8.f + 7.5f / 16; r->head4.rows = RDRAFT;
    uint64_t ht = RDRAFT / 64 * (RH / 64), hf = RVOCAB / 64 * (RH / 64);
    r->head4.w = r_new(r, ht * 2176); r->headc = r_new(r, hf * RHCT);
    r->fin = r_hyper(r, "hc_mix", "", 0);
    for (int l = 0; l < RLAYERS && !r->err[0]; ++l) {
        RLayer *y = r->l + l; char b[32]; snprintf(b, sizeof b, "b.%d", l);
        y->a = r_hyper(r, b, ".ahc", 1); y->m = r_hyper(r, b, ".mhc", 1); r_moe_weights(r, y, b);
        if (r_find(r, b, ".sa.q")) { r_attn_weights(r, y, b); continue; }
        y->qkv = r_dense(r, b, ".dn.qkv", RHW, RH); y->z = r_dense(r, b, ".dn.z", 4096, RH); y->da = r_mat(r, b, ".dn.a", 8, 32, RH); y->db = r_mat(r, b, ".dn.b", 8, 32, RH); y->out = r_dense(r, b, ".dn.out", RH, 4096);
        y->cw = r_vec(r, b, ".dn.conv", 4 * RHW); y->alog = r_vec(r, b, ".dn.alog", 32); y->dtb = r_vec(r, b, ".dn.dtb", 32); y->dn = r_vec(r, b, ".dn.norm", 128);
        y->cv = r_new(r, (3ull + 2048ull + RCHUNK) * RHW * 4); y->rec = r_new(r, 32 * 128 * 128 * 4); y->pend = r_new(r, (RPEND + RSTEP) * 32 * RPU * 4);
    }
    r_attn_weights(r, &r->mt, "mtp.l"); r->mt.a = r_hyper(r, "mtp.l", ".ahc", 1); r->mt.m = r_hyper(r, "mtp.l", ".mhc", 1); r_moe_weights(r, &r->mt, "mtp.l"); r->mix = r_hyper(r, "mtp.mix", "", 0);
    r->fce = r_dense(r, "mtp.fc_emb", "", RH, RH); r->fch = r_dense(r, "mtp.fc_hid", "", RH, RH); r->nemb = r_vec(r, "mtp.n_emb", "", RH); r->nhid = r_vec(r, "mtp.n_hid", "", RHW);
    r->pk = r_dense(r, "b.1.ple.k_proj", "", RHW, RH); r->pv = r_dense(r, "b.1.ple.v_proj", "", RH, RH); r->pnk = r_vec(r, "b.1.ple.n_key", "", RHW); r->pnq = r_vec(r, "b.1.ple.n_qry", "", RHW); r->pnc = r_vec(r, "b.1.ple.n_cnv", "", RHW); r->pcw = r_vec(r, "b.1.ple.conv", "", 4 * RHW);
    r->plecv = r_new(r, (9ull + 2048ull + RCHUNK) * RHW * 4); r->rope = r_new(r, ((size_t)mp + 64ull) * 32 * 8); r->part = r_new(r, RPART * 4); r->st = r_new(r, sizeof(RStep));
    const size_t m = RCHUNK;
#define N(x, n) r->x = r_new(r, m * (n) * 4)
    N(hy, RHW); N(nr, RHW); N(up, RHW); N(bufA, RHW); N(gv, RHW); N(kp, RHW); N(qnm, RHW); N(knm, RHW); N(mhy, RHW); N(emb1, RH); N(embp, RH); N(dn, 256); N(inj, 4); N(bufZ, 4096); N(att, 4096); N(b32a, 512); N(b32b, 512); N(br, RH); N(vp, RH);
    N(exg, RTK * 1024); N(exo, RTK * RH); N(shg, REI); N(shu, REI); N(sho, RH); N(shw, 1); N(rl, RNE); N(wt, RTK); N(lg, RVOCAB / 8); N(sel, RTK); N(tok, 1); N(amax, 1); N(rows, 32); N(ub, RVOCAB / 8); N(ba, RVOCAB / 512); N(bv, RVOCAB / 512); N(bi, RVOCAB / 512); N(thr, 1); N(cnt, 1); N(list, RVOCAB / 64); r->items = r_new(r, RGI * RGW * 4);
#undef N
#define N(x, n) r->x = r_new(r, m * (n) * RQA)
    N(qn4, 128); N(qs, 4); N(qp, 32); N(qr, 32); N(qh, 128); N(qe, RTK * 8); N(qsh, 8); N(qo, 64);
#undef N
    if (r->has_sm121a) {
        r->qp4 = r_new(r, m * 32 * RQA4);
        r->qr4 = r_new(r, m * 32 * RQA4);
        r->qo4 = r_new(r, m * 64 * RQA4);
        r->qe4 = r_new(r, m * RTK * 8 * RQA4);
    }
    // Every tensor and size has been checked. Interleave the tiles, then derive the two reduced output matrices.
    for (int i = 0; i < r->nt && !r->err[0]; ++i) { RTensor *t = r->t + i; const int bits = t->bits;
        if (!bits || bits > 8 || !strcmp(t->name, "tok_embd")) continue;
        r_tiles(r, bits == 2 ? RK_repack2 : bits == 3 ? RK_repack3 : bits == 4 ? RK_repack4 : bits == 7 ? RK_repack7 : RK_repack8, t->d, bits == 7 ? 2432 : 512 * bits + 128, 0, 0, r_tile_count(t)); }
    if (!r->err[0]) { r_tiles(r, RK_head4, r->head.w, 4224, r->head4.w, 2176, ht); r_tiles(r, RK_headc, r->head.w, 4224, r->headc, RHCT, hf); }
    if (!r->err[0]) RC(cuStreamSynchronize(r->s));
    if (!r->err[0]) {
        size_t rcnt = (size_t)mp + 64ull;
        r->rope_1d = malloc(rcnt * 64 * sizeof(float));
        if (!r->rope_1d) RF(r, "out of memory");
        else {
            memcpy(r->rope_1d, rope, (RMAXPOS + 64) * 32 * 8);
            if (mp > RMAXPOS) {
                size_t ext = (size_t)(mp - RMAXPOS);
                float *er = r->rope_1d + (size_t)(RMAXPOS + 64) * 64;
                for (size_t i = 0; i < ext; ++i) {
                    double pos_d = (double)(RMAXPOS + 64 + i);
                    for (int k = 0; k < 32; ++k) {
                        double ang = pos_d / pow(1e7, (double)(2 * k) / 64.0);
                        er[i * 64 + 2 * k]     = (float)cos(ang);
                        er[i * 64 + 2 * k + 1] = (float)sin(ang);
                    }
                }
            }
            RC(cuMemcpyHtoD_v2(r->rope, r->rope_1d, rcnt * 32 * 8));
        }
    }
    if (!r->err[0]) r_df_open(r, model, mp, hf);
    if (!r->err[0]) {
        const char *dv = getenv("LINFER_DISABLE_VIT");
        if (!dv || dv[0] != '1') {
            char vpath[1024];
            const char *vp_env = getenv("LINFER_VIT_PATH");
            if (vp_env && *vp_env) snprintf(vpath, sizeof vpath, "%s", vp_env);
            else snprintf(vpath, sizeof vpath, "%s.vit", model);
            struct stat vst;
            if (stat(vpath, &vst) == 0 && vst.st_size >= 4096) {
                LinferVitCuApi vapi = {
                    .cuMemAlloc_v2        = r->cuMemAlloc_v2,
                    .cuMemFree_v2         = r->cuMemFree_v2,
                    .cuMemcpyHtoD_v2      = r->cuMemcpyHtoD_v2,
                    .cuMemcpyHtoDAsync_v2 = r->cuMemcpyHtoDAsync_v2,
                    .cuMemcpyDtoH_v2      = r->cuMemcpyDtoH_v2,
                    .cuModuleLoadData     = r->cuModuleLoadData,
                    .cuModuleUnload       = r->cuModuleUnload,
                    .cuModuleGetFunction  = r->cuModuleGetFunction,
                    .cuLaunchKernel       = r->cuLaunchKernel,
                    .cuStreamSynchronize  = r->cuStreamSynchronize,
                };
                if (linfer_vit_open(&r->vit, &vapi, vpath, LVIT_MAX_PATCHES) != 0)
                    RF(r, "failed to load vision sidecar %.96s", vpath);
                else if (r->vit.out_dim != RH) {
                    linfer_vit_close(&r->vit);
                    RF(r, "vision out_dim != %d", (int)RH);
                } else {
                    r->vis_buf = r_new(r, (size_t)RCHUNK * RH * 4);
                    r->vis_mtp = r_new(r, (size_t)RCHUNK * RH * 4);
                    if (!r->err[0]) r->vit_on = 1;
                }
            }
        }
    }
    r->out = (int32_t *)(r->slot + RSLOTS); if (r_leave(r)) return EIO;
    return linfer_resident_reset(r);
}

// --- one step ---------------------------------------------------------------------------------------
static inline int r_width(int M) { return M <= 1 ? 0 : M <= 2 ? 1 : M <= 4 ? 2 : M <= 8 ? 3 : M <= 16 ? 4 : 5; } // log2 of the compiled token count
static inline void r_launch(LinferResident *r, void *f, int gx, int gy, int th, void **a) { ++r->launches; if (!r->err[0]) RC(cuLaunchKernel(f, gx, gy, 1, th, 1, 1, 0, r->s, a, NULL)); }
#define JOB(m, q, qs, y, ys) (RJob){ m, q, qs, y, ys, 0 }
#define GEMM(M, seg, ...) do { RJob j_[] = { __VA_ARGS__ }; r_gemm(r, M, seg, sizeof j_ / sizeof *j_, j_); } while (0)
static inline void r_gemm(LinferResident *r, int M, int seg, int n, const RJob *j) { // matrices that share activations
    RJobs J; memset(&J, 0, sizeof J); J.n = n; J.M = M;
    // The tensor cores add in another order. A shared step must give each chat the bits of its own step of at most RSTEP rows, so it does without them.
    int tc_ok = (M > RSTEP && !r->par), omma_ok = (M >= 16 && !r->par && r->has_sm121a);
    for (int i = 0; i < n; ++i) {
        J.j[i] = j[i];
        J.first[i + 1] = J.first[i] + (j[i].m.rows + 63) / 64;
        int b = j[i].m.bits;
        if (b != 8 && b != 7) tc_ok = 0;
        if (b != 7 || (!r->omma_all && !r_is_rot(j[i].m))) omma_ok = 0;
    }
    if (omma_ok && (j[0].q == r->qp || j[0].q == r->qr || j[0].q == r->qo)) {
        if (j[0].q == r->qo) {
            int rot_o = r_is_rot(j[0].m);
            r_launch(r, r->k_qfp4, 8, M, 64, (void *[]){ A(r->att), I(4096), I(64), A(rot_o ? 0 : r->qo4), A(rot_o ? r->qo4 : 0) });
            for (int i = 0; i < n; ++i) J.j[i].q = r->qo4;
        } else {
            int need_p = 0, need_r = 0;
            for (int i = 0; i < n; ++i) { if (j[i].q == r->qr) need_r = 1; else need_p = 1; }
            r_launch(r, r->k_qfp4, 4, M, 64, (void *[]){ A(r->embp), I(RH), I(32), A(need_p ? r->qp4 : 0), A(need_r ? r->qr4 : 0) });
            for (int i = 0; i < n; ++i) J.j[i].q = (j[i].q == r->qr) ? r->qr4 : r->qp4;
        }
        r_launch(r, r->k_gomma, J.first[n], (M + 31) / 32, 128, (void *[]){ &J });
        return;
    }
    if (tc_ok) {
        int bm = M <= 8 ? 8 : M <= 16 ? 16 : 32;
        int ktc = bm == 8 ? RK_gemmtc8 : bm == 16 ? RK_gemmtc16 : RK_gemmtc32;
        r_launch(r, r->k[ktc], J.first[n], (M + bm - 1) / bm, 128, (void *[]){ &J });
        return;
    }
    int w = r_width(M); if (seg == 8 && w > 3) w = 3;
    r_launch(r, r->gemm[__builtin_ctz(seg)][w], J.first[n], (M + (1 << w) - 1) >> w, 64 * seg, (void *[]){ &J });
}
static inline void r_hyper_tap(LinferResident *r, const RHyper *h, int M, Dev hy, Dev inj, Dev tap, Dev plain, Dev rot) {
    if (M <= RSTEP || r->par) {
        GO(hdown, h->has ? 40 : 32, M, 256, A(hy), A(h->norm), (void *)&h->down, (void *)(h->has ? &h->inj : &h->down), A(r->nr), A(r->part));
        r_launch(r, r->k[h->up.bits == 4 ? RK_hup4 : RK_hup8], 32, M, 256, (void *[]){ A(r->part), A(r->nr), (void *)&h->up, I(h->has), A(inj), A(tap), A(plain), A(rot) }); return;
    }
    GO(hnorm, M * RHC, 1, 256, A(hy), A(h->norm), I(M * RHC), I(RHC), A(r->nr), A(r->qn4), I(0), A(0));
    if (h->has) GEMM(M, 8, JOB(h->down, r->qn4, 128, r->dn, 256), JOB(h->inj, r->qn4, 128, inj, RHC)); else GEMM(M, 8, JOB(h->down, r->qn4, 128, r->dn, 256));
    GO(silu, M, 1, 32, A(r->dn), A(r->qs), I(h->up.bits == 4));
    GEMM(M, 1, JOB(h->up, r->qs, 4, r->up, RHW));
    GO(hmix, M, 1, 256, A(r->nr), A(r->up), A(r->has_sm121a ? r->embp : 0), A(tap), A(plain), A(rot));
}
static inline void r_hyper_step(LinferResident *r, const RHyper *h, int M, Dev hy, Dev inj, Dev plain, Dev rot) {
    r_hyper_tap(r, h, M, hy, inj, 0, plain, rot);
}
static inline void r_kv(LinferResident *r, const RLayer *y, int M) {
    int mp = r_maxpos(r);
    if (r->kv_i8) {
        if (r->par) GO(kvpi8, M, 2, 256, A(r->b32a), A(r->b32b), A(y->kn), A(y->cK), A(y->cV), A(r->crow), A(r->rope), I(mp), I(r->chats));
        else GO(kvi8, M, 2, 256, A(r->b32a), A(r->b32b), A(y->kn), A(y->K), A(y->V), A(r->st), A(r->rope), I(mp));
        return;
    }
    if (r->par) GO(kvp, M, 2, 256, A(r->b32a), A(r->b32b), A(y->kn), A(y->cK), A(y->cV), A(r->crow), A(r->rope), I(mp));
    else GO(kv, M, 2, 256, A(r->b32a), A(r->b32b), A(y->kn), A(y->K), A(y->V), A(r->st), A(r->rope));
}
static inline int r_will_omma(const LinferResident *r, int M, RMat m) {
    return M >= 16 && !r->par && r->has_sm121a && m.bits == 7 && (r->omma_all || r_is_rot(m));
}
static inline void r_attend(LinferResident *r, const RLayer *y, int M, int off) { // off: token index of the only query (keys are cached already)
    Dev qq = (r_is_rot(y->q) ? r->qr : r->qp) + (uint64_t)off * 32 * RQA;
    Dev qk = (r_is_rot(y->k) ? r->qr : r->qp) + (uint64_t)off * 32 * RQA;
    Dev qv = (r_is_rot(y->v) ? r->qr : r->qp) + (uint64_t)off * 32 * RQA;
    if (off) GEMM(M, 4, JOB(y->q, qq, 32, r->bufA, RHW));
    else { GEMM(M, 4, JOB(y->q, qq, 32, r->bufA, RHW), JOB(y->k, qk, 32, r->b32a, 512), JOB(y->v, qv, 32, r->b32b, 512)); r_kv(r, y, M); }
    int mp = r_maxpos(r), rot_o = r_is_rot(y->o), skip_qo = r_will_omma(r, M, y->o);
    if (r->kv_i8) {
        if (r->par) GO(attnpi8, 16, M, 256, A(r->bufA), A(y->qn), A(y->cK), A(y->cV), A(r->att), A(r->crow), A(r->rope), I(mp), I(r->chats), A(r->qo), I(rot_o));
        else if (M > RSTEP) {
            GO(attnwi8, 4, M, 256, A(r->bufA), A(y->qn), A(y->K), A(y->V), A(r->att), A(r->st), A(r->rope), I(mp));
            if (!skip_qo) GO(quant, 8, M, 64, A(r->att), I(4096), I(64), A(rot_o ? 0 : r->qo), A(rot_o ? r->qo : 0));
        } else GO(attni8, 16, M, 256, A(r->bufA), A(y->qn), A(y->K), A(y->V), A(r->att), A(r->st), I(off), A(r->rope), I(mp), A(r->qo), I(rot_o));
    } else {
        if (r->par) GO(attnp, 16, M, 256, A(r->bufA), A(y->qn), A(y->cK), A(y->cV), A(r->att), A(r->crow), A(r->rope), I(mp));
        else if (M > RSTEP) GO(attnw, 4, M, 256, A(r->bufA), A(y->qn), A(y->K), A(y->V), A(r->att), A(r->st), A(r->rope));
        else GO(attn, 16, M, 256, A(r->bufA), A(y->qn), A(y->K), A(y->V), A(r->att), A(r->st), I(off), A(r->rope));
        if (!skip_qo) GO(quant, 8, M, 64, A(r->att), I(4096), I(64), A(rot_o ? 0 : r->qo), A(rot_o ? r->qo : 0));
    }
    GEMM(M, 8, JOB(y->o, r->qo, 64, r->br, RH));
}
static inline void r_moe(LinferResident *r, const RLayer *y, int M, Dev hy, Dev inj) {
    const int eb = y->gu.bits;
    const uint64_t tile = eb == 7 ? 2432ull : 512ull * eb + 128ull, gup = 2 * REI / 64 * 32 * tile, exp = RH / 64 * 8 * tile;
    Dev qshg = r_is_rot(y->shg) ? r->qr : r->qp, qshu = r_is_rot(y->shu) ? r->qr : r->qp, qex_in = r_is_rot(y->gu) ? r->qr : r->qp;
    GEMM(M, 4, JOB(y->shg, qshg, 32, r->shg, REI), JOB(y->shu, qshu, 32, r->shu, REI), JOB(y->gate, r->qp, 32, r->rl, RNE), JOB(y->shw, r->qp, 32, r->shw, 1));
    GO(route_swiglu, M, 2, 256, A(r->rl), A(r->sel), A(r->wt), A(r->shg), A(r->shu), I(REI), A(r->qsh), I(r_is_rot(y->shd)), FL(r->router_tau));
    const int wide = M > RSTEP, n = wide ? (M * RTK < RGI ? M * RTK : RGI) : M * RTK;
    const Dev hits = wide ? r->items : r->sel; // a prompt/verify chunk reads each expert once per 16 hits
    if (wide) GO(items, 1, 1, 512, A(r->sel), I(M), A(r->items));
    if (wide && eb == 7 && M >= 16 && !r->par && r->has_sm121a && (r->omma_all || r_is_rot(y->gu))) {
        int rot_gu = r_is_rot(y->gu);
        r_launch(r, r->k_qfp4, 4, M, 64, (void *[]){ A(r->embp), I(RH), I(32), A(rot_gu ? 0 : r->qp4), A(rot_gu ? r->qr4 : 0) });
        r_launch(r, r->k_eomma, 2 * REI / 64, n, 128, (void *[]){ A(y->gu.w), SZ(gup), I(2 * REI), I(32), FL(y->gu.off), A(hits), A(rot_gu ? r->qr4 : r->qp4), I(0), A(r->exg) });
    } else if (wide && eb == 7 && !r->par) {
        r_launch(r, r->k[RK_exwtc7], 2 * REI / 64, n, 128, (void *[]){ A(y->gu.w), SZ(gup), I(2 * REI), I(32), FL(y->gu.off), A(hits), A(qex_in), I(0), A(r->exg) });
    } else {
        const int kgu = wide ? (eb == 2 ? RK_guw2 : eb == 7 ? RK_guw7 : RK_guw3) : (eb == 2 ? RK_gu2 : eb == 7 ? RK_gu7 : RK_gu3);
        r_launch(r, r->k[kgu], 2 * REI / 64, n, wide ? 128 : 256, (void *[]){ A(y->gu.w), SZ(gup), I(2 * REI), I(32), FL(y->gu.off), A(hits), A(qex_in), I(0), A(r->exg) });
    }
    if (wide && eb == 7 && M >= 16 && !r->par && r->has_sm121a && (r->omma_all || r_is_rot(y->ex)) && r->k_swfp4) {
        r_launch(r, r->k_swfp4, M * RTK, 1, 64, (void *[]){ A(r->exg), A(r->exg + REI * 4), I(2 * REI), A(r->qe4), I(r_is_rot(y->ex)) });
        r_launch(r, r->k_eomma, RH / 64, n, 128, (void *[]){ A(y->ex.w), SZ(exp), I(RH), I(8), FL(y->ex.off), A(hits), A(r->qe4), I(1), A(r->exo) });
    } else {
        GO(swiglu, M * RTK, 1, 64, A(r->exg), A(r->exg + REI * 4), I(2 * REI), A(r->qe), I(r_is_rot(y->ex)));
        if (wide && eb == 7 && !r->par) {
            r_launch(r, r->k[RK_exwtc7], RH / 64, n, 128, (void *[]){ A(y->ex.w), SZ(exp), I(RH), I(8), FL(y->ex.off), A(hits), A(r->qe), I(1), A(r->exo) });
        } else {
            const int kex = wide ? (eb == 2 ? RK_exw2 : eb == 7 ? RK_exw7 : RK_exw3) : (eb == 2 ? RK_ex2 : eb == 7 ? RK_ex7 : RK_ex3);
            r_launch(r, r->k[kex], RH / 64, n, wide ? 64 : 128, (void *[]){ A(y->ex.w), SZ(exp), I(RH), I(8), FL(y->ex.off), A(hits), A(r->qe), I(1), A(r->exo) });
        }
    }
    GEMM(M, 2, JOB(y->shd, r->qsh, 8, r->sho, RH));
    GO(moe_out, M * RH / 256, 1, 256, A(hy), A(inj), A(r->sho), A(r->shw), A(r->exo), A(r->wt), I(M));
}
static inline void r_head8(LinferResident *r, int n, int logits, Dev qp, Dev amax) {
    if (logits) { GEMM(n, 4, JOB(r->head, qp, 32, r->lg, RVOCAB)); GO(argmax, n, 1, 512, A(r->lg), I(RVOCAB), A(amax), A(0)); return; }
    const int nb = RVOCAB / 64, w = r_width(n); // same argmax from half the bits, an error bound and an exact pass over the rows it cannot exclude
    r_launch(r, r->scan[w], nb, 1, 256, (void *[]){ A(r->headc), I(r->head.groups), A(qp), I(n), A(r->ub), A(r->ba), A(r->bi), I(nb) });
    GO(hthr, n, 1, 256, A(r->ba), A(r->bi), I(nb), (void *)&r->head, A(qp), A(r->thr), A(r->cnt));
    GO(hlist, (RVOCAB + 255) / 256, 1, 256, A(r->ub), A(r->thr), I(n), I(RVOCAB), A(r->list), A(r->cnt));
    r_launch(r, r->exact[w], nb, 1, 256, (void *[]){ (void *)&r->head, A(qp), I(n), A(r->list), A(r->cnt), I(nb), A(r->bv), A(r->bi) });
    GO(hpick, n, 1, 256, A(r->bv), A(r->bi), I(nb), A(amax));
}
static inline void r_head(LinferResident *r, int n, int logits) {
    const int step = (!logits && n <= RSTEP) ? 4 : RSTEP;
    for (int i = 0; i < n; i += step) r_head8(r, n - i < step ? n - i : step, logits, r->qp + (uint64_t)i * 32 * RQA, r->amax + i * 4);
} // more than RSTEP only without logits
// For sampling, after a step has run: the best tokens after row m go to to[m], unless it is NULL. Reads the whole output matrix again, for RSTEP rows at a time.
static inline void r_tops(LinferResident *r, int n, RTop *const *to) {
    for (int i = 0; i < n; i += RSTEP) {
        const int m = n - i < RSTEP ? n - i : RSTEP; int any = 0; for (int k = 0; k < m; ++k) any |= to[i + k] != NULL;
        if (!any || r->err[0]) continue;
        if (!r->scores) { void *h = NULL; RC(cuMemHostAlloc(&h, 4ull * RSTEP * RVOCAB, 0)); if (r->err[0]) return; r->scores = h; }
        GEMM(m, 4, JOB(r->head, r->qp + (uint64_t)i * 32 * RQA, 32, r->lg, RVOCAB));
        RC(cuMemcpyDtoHAsync_v2(r->scores, r->lg, 4ull * m * RVOCAB, r->s)); RC(cuStreamSynchronize(r->s)); if (r->err[0]) return;
        for (int k = 0; k < m; ++k) if (to[i + k]) r_top(r->scores + (size_t)k * RVOCAB, RVOCAB, to[i + k]);
    }
}
static inline void r_backbone(LinferResident *r, int M, int n, int logits) { // the last n of M tokens reach the output head
    const Dev hy = r->par ? r->phy : r->hy;
    GO(embed, (M * RH + 255) / 256, 1, 256, A(r->emb), A(r->tok), I(M), A(hy), I(RHC));
    if (r->vis_active && !r->par) GO(inject_vis, (M * RH + 255) / 256, 1, 256, A(hy), A(r->tok), A(r->vis_buf), I(M), I(RHC));
    for (int l = 0; l < RLAYERS; ++l) {
        const RLayer *y = r->l + l;
        if (l == 1) { // Engram memory
            const Dev c = r->par ? r->knm : r->plecv + 9ull * RHW * 4; // knm is free after the gate
            GO(engram, M, 1, 256, A(r->E), A(r->rows), A(r->qr), I(r_is_rot(r->pk)));
            GEMM(M, 4, JOB(r->pk, r->qr, 32, r->kp, RHW), JOB(r->pv, r->qr, 32, r->vp, RH));
            GO(hnorm, M * RHC, 1, 256, A(r->kp), A(r->pnk), I(M * RHC), I(RHC), A(r->knm), A(0), I(0), A(0));
            GO(hnorm, M * RHC, 1, 256, A(hy), A(r->pnq), I(M * RHC), I(RHC), A(r->qnm), A(0), I(0), A(0));
            GO(ple_gate, M * RHC, 1, 256, A(r->knm), A(r->qnm), A(r->vp), A(r->gv));
            GO(hnorm, M * RHC, 1, 256, A(r->gv), A(r->pnc), I(M * RHC), I(RHC), A(c), A(0), I(0), A(r->par ? 0 : r->st));
            r_go(r, r->par ? RK_ple_outp : RK_ple_out, M * RHW / 256, 1, 256, (void *[]){ A(hy), A(r->gv), A(c), A(r->pcw), I(M), A(r->par ? r->crow : r->st), A(r->cplecv) });
        }
        int rot_a = y->sa ? (r_is_rot(y->q) || r_is_rot(y->k) || r_is_rot(y->v)) : (r_is_rot(y->qkv) || r_is_rot(y->z));
        Dev tap = 0;
        if (r->df.on && !r->par && l >= 20 && l <= 36 && ((l - 20) & 3) == 0)
            tap = r->df.tap + (uint64_t)((l - 20) >> 2) * RCHUNK * RH * 4;
        r_hyper_tap(r, &y->a, M, hy, r->inj, tap, r->qp, rot_a ? r->qr : 0);
        if (y->sa) r_attend(r, y, M, 0);
        else {
            const Dev c = r->par ? r->bufA : y->cv + 3ull * RHW * 4;
            Dev qqkv = r_is_rot(y->qkv) ? r->qr : r->qp, qz = r_is_rot(y->z) ? r->qr : r->qp;
            RJob qkv = JOB(y->qkv, qqkv, 32, c, RHW); qkv.ring = r->par ? 0 : r->st;
            GEMM(M, 4, qkv, JOB(y->z, qz, 32, r->bufZ, 4096), JOB(y->da, r->qp, 32, r->b32a, 32), JOB(y->db, r->qp, 32, r->b32b, 32));
            int rot_out = r_is_rot(y->out);
            if (r->par) GO(deltanetqp, 32, M, 512, A(c), A(y->cw), A(r->b32a), A(r->b32b), A(r->bufZ), A(y->alog), A(y->dtb), A(y->dn), A(y->crec), A(y->cpend), A(r->crow), I(1), A(r->att), I(1), A(y->ccv), A(r->qo), I(rot_out));
            else if (M <= RSTEP) GO(deltanetq, 32, 1, 512, A(c), A(y->cw), A(r->b32a), A(r->b32b), A(r->bufZ), A(y->alog), A(y->dtb), A(y->dn), A(y->rec), A(y->pend), A(r->st), I(1), A(r->att), I(M), A(0), A(r->qo), I(rot_out));
            else {
                GO(deltanet, 32, 1, 512, A(c), A(y->cw), A(r->b32a), A(r->b32b), A(r->bufZ), A(y->alog), A(y->dtb), A(y->dn), A(y->rec), A(y->pend), A(r->st), I(0), A(r->att), I(M), A(0));
                if (!r_will_omma(r, M, y->out)) GO(quant, 8, M, 64, A(r->att), I(4096), I(64), A(rot_out ? 0 : r->qo), A(rot_out ? r->qo : 0));
            }
            GEMM(M, 8, JOB(y->out, r->qo, 64, r->br, RH));
        }
        GO(inject, M * RH / 256, 1, 256, A(hy), A(r->br), A(r->inj), I(M));
        int rot_m = r_is_rot(y->shg) || r_is_rot(y->shu) || r_is_rot(y->gu);
        r_hyper_step(r, &y->m, M, hy, r->inj, r->qp, rot_m ? r->qr : 0);
        r_moe(r, y, M, hy, r->inj);
    }
    r_hyper_step(r, &r->fin, n, hy + (uint64_t)(M - n) * RHW * 4, r->inj, r->qp, 0);
    r_head(r, n, logits);
}
// MTP layer over M entries (backbone state of token p, token p + 1). All enter its cache; the last one is drafted, in a shared step every one.
static inline void r_mtp(LinferResident *r, Dev hid, int M, int draft) {
    const RLayer *y = &r->mt; const int o = r->par ? 0 : M - 1, n = r->par ? M : 1; const Dev mhy = r->par ? r->pmhy : r->mhy, hy = mhy + (uint64_t)o * RHW * 4, inj = r->inj + o * RHC * 4;
    GO(embed, (M * RH + 255) / 256, 1, 256, A(r->emb), A(r->tok), I(M), A(r->emb1), I(1));
    if (r->vis_active && !r->par) GO(inject_vis, (M * RH + 255) / 256, 1, 256, A(r->emb1), A(r->tok), A(r->vis_mtp), I(M), I(1));
    GO(hnorm, M, 1, 256, A(r->emb1), A(r->nemb), I(M), I(1), A(0), A(r->qr), I(r_is_rot(r->fce)), A(0));
    GO(hnorm, M * RHC, 1, 256, A(hid), A(r->nhid), I(M * RHC), I(RHC), A(0), A(r->qh), I(r_is_rot(r->fch)), A(0));
    GEMM(M, 4, JOB(r->fce, r->qr, 32, r->embp, RH));
    GEMM(M * RHC, 4, JOB(r->fch, r->qh, 32, mhy, RH));
    GO(bcast, M * RH / 256, 1, 256, A(mhy), A(r->embp), I(M));
    int rot_ma = r_is_rot(y->q) || r_is_rot(y->k) || r_is_rot(y->v);
    r_hyper_step(r, &y->a, M, mhy, r->inj, r->qp, rot_ma ? r->qr : 0);
    if (!draft || o) {
        Dev qmk = r_is_rot(y->k) ? r->qr : r->qp, qmv = r_is_rot(y->v) ? r->qr : r->qp;
        GEMM(M, 4, JOB(y->k, qmk, 32, r->b32a, 512), JOB(y->v, qmv, 32, r->b32b, 512));
        r_kv(r, y, M);
    }
    if (!draft) return;
    r_attend(r, y, n, o);
    GO(inject, n * RH / 256, 1, 256, A(hy), A(r->br), A(inj), I(n));
    int rot_mm = r_is_rot(y->shg) || r_is_rot(y->shu) || r_is_rot(y->gu);
    r_hyper_step(r, &y->m, n, hy, inj, r->qp, rot_mm ? r->qr : 0); r_moe(r, y, n, hy, inj);
    r_hyper_step(r, &r->mix, n, hy, inj, r->qp, 0);
    GEMM(n, 4, JOB(r->head4, r->qp, 32, r->lg, RDRAFT)); GO(argmax, n, 1, 512, A(r->lg), I(RDRAFT), A(r->amax), A(r->amax + n * 4));
    if (o) RC(cuMemcpyDtoDAsync_v2(r->mhy, hy, RHW * 4, r->s));
}

static inline void r_dflash_ctx(LinferResident *r, int M, Dev st_dev) {
    const RDFlash *df = &r->df;
    GO(df_pack_taps, 20, M, 64, A(df->tap), A(df->q160));
    GEMM(M, 4, JOB(df->fc, df->q160, 160, df->ctx, RH));
    GO(df_rms_quant, M, 1, 256, A(df->ctx), A(df->hidden_norm), A(0), A(df->q32));
    for (int l = 0; l < 5; ++l) {
        const RDfLayer *y = df->l + l;
        GEMM(M, 4, JOB(y->k, df->q32, 32, df->kr, 256), JOB(y->v, df->q32, 32, df->vr, 256));
        GO(df_kv_store, M, 2, 128, A(df->kr), A(df->vr), A(y->kn), A(y->K), A(y->V), A(st_dev), A(df->rope));
    }
}

static inline void r_dflash_block(LinferResident *r) {
    const RDFlash *df = &r->df;
    const Dev bst = df->st + sizeof(RStep);
    GO(embed, (8 * RH + 255) / 256, 1, 256, A(r->emb), A(df->tok), I(8), A(df->h), I(1));
    GO(df_rms_quant, 8, 1, 256, A(df->h), A(df->l[0].in_norm), A(df->hn), A(df->q32));
    for (int l = 0; l < 5; ++l) {
        const RDfLayer *y = df->l + l;
        GEMM(8, 4, JOB(y->ac_proj, df->q32, 32, df->dyn, 512));
        GO(df_conv_prep, 8, 1, 256, A(df->hn), A(df->dyn), A(y->ac_base), A(df->q32));
        GEMM(8, 4, JOB(y->q, df->q32, 32, df->qr, RH), JOB(y->k, df->q32, 32, df->kr, 256), JOB(y->v, df->q32, 32, df->vb, 256));
        GO(df_blk_k, 8, 2, 128, A(df->kr), A(y->kn), A(df->kb), A(bst), A(df->rope));
        GO(df_attn, 16, 8, 128, A(df->qr), A(df->kb), A(df->vb), A(y->qn), A(y->K), A(y->V), A(bst), A(df->rope), A(df->q32));
        GEMM(8, 4, JOB(y->o, df->q32, 32, df->sub, RH));
        GO(df_conv_fin_rms, 8, 1, 256, A(df->h), A(df->sub), A(df->dyn), A(y->ac_base), A(y->post_norm), A(df->hn), A(df->q32));
        GEMM(8, 4, JOB(y->mc_proj, df->q32, 32, df->dyn, 512));
        GO(df_conv_prep, 8, 1, 256, A(df->hn), A(df->dyn), A(y->mc_base), A(df->q32));
        GEMM(8, 4, JOB(y->gate, df->q32, 32, df->g0, 6144), JOB(y->up, df->q32, 32, df->u0, 6144));
        GO(df_swiglu, 12, 8, 64, A(df->g0), A(df->u0), A(df->q96));
        GEMM(8, 4, JOB(y->down, df->q96, 96, df->sub, RH));
        Dev next_nw = (l + 1 < 5) ? df->l[l + 1].in_norm : df->norm;
        GO(df_conv_fin_rms, 8, 1, 256, A(df->h), A(df->sub), A(df->dyn), A(y->mc_base), A(next_nw), A(df->hn), A(df->q32));
    }
    GEMM(7, 4, JOB(df->head_m, df->q32 + 32 * RQA, 32, r->lg, RVOCAB), JOB(df->sel_proj, df->q32 + 32 * RQA, 32, df->hproj, 256));
    GO(df_top16_part, 64, 7, 256, A(r->lg), I(RVOCAB), A(df->pvals), A(df->pids));
    GO(df_select_walk, 1, 1, 256, A(df->pvals), A(df->pids), A(df->hproj), A(df->pred_cb), A(df->succ_cb), A(df->tok), A(df->props_d));
}
static inline RSlot *r_stage(LinferResident *r, const int32_t *tok, int M, RStep st) { // staging slots are reused only after a full synchronization
    if (r->nslot == RSLOTS) { r->nslot = 0; RC(cuStreamSynchronize(r->s)); }
    RSlot *h = r->slot + r->nslot++; memcpy(h->tok, tok, 4 * M); h->st = st;
    RC(cuMemcpyHtoDAsync_v2(r->tok, h->tok, 4 * M, r->s)); RC(cuMemcpyHtoDAsync_v2(r->st, &h->st, sizeof h->st, r->s)); return h;
}
// Replay the graph of (kind, M, a); record it on first use.
static inline int r_replay(LinferResident *r, int kind, int M, int *record) {
    *record = 0; for (int i = 0; i < r->ng; ++i) if (r->g[i].kind == kind && r->g[i].M == M) { RC(cuGraphLaunch(r->g[i].x, r->s)); return 1; }
    if (r->ng < 192) { RC(cuStreamBeginCapture_v2(r->s, 2)); *record = 1; }
    return 0;
}
static inline void r_recorded(LinferResident *r, int kind, int M) {
    void *g = NULL, *x = NULL; int e = r->cuStreamEndCapture(r->s, &g); if (r->err[0]) return;
    if (e) { RF(r, "cuStreamEndCapture: CUDA error %d", e); return; }
    RC(cuGraphInstantiateWithFlags(&x, g, 0)); RC(cuGraphDestroy(g)); if (r->err[0]) return;
    r->g[r->ng].kind = kind; r->g[r->ng].M = M; r->g[r->ng++].x = x; RC(cuGraphLaunch(x, r->s));
}
static inline void r_ngrams(const LinferResident *r, int64_t *o, int32_t t, int32_t a, int32_t b) { // Engram rows of the 2-gram and 3-gram (b, a, t); an end-of-document token cuts the history
    uint64_t s2 = a == RPAD || b == RPAD ? RPAD : b, x = (uint64_t)t * r->mult[0] ^ (uint64_t)a * r->mult[1];
    for (int k = 0; k < 8; ++k) o[k] = x % r->vs[k] + r->vo[k];
    x ^= s2 * r->mult[2]; for (int k = 8; k < 16; ++k) o[k] = x % r->vs[k] + r->vo[k];
}
#define COPY(to, from, floats) RC(cuMemcpyDtoDAsync_v2(to, from, (uint64_t)(floats) * 4, r->s))
#define HROW(d, i) ((d) + (uint64_t)(i) * RHW * 4)
static inline void r_run(LinferResident *r, const int32_t *tok, int M, int all, int logits) { // backbone over M tokens at position len
    int32_t *hist = r_hist_ptr(r);
    const int flush = r->npend >= RPEND, pos = r->len;
    if ((pos >> 11) != r->cv_epoch) {
        const int rem = pos & 2047;
        for (int l = 0; l < RLAYERS; ++l) if (!r->l[l].sa) COPY(r->l[l].cv, HROW(r->l[l].cv, 2048), (3 + rem) * RHW);
        COPY(r->plecv, HROW(r->plecv, 2048), (9 + rem) * RHW);
        r->cv_epoch = pos >> 11;
    }
    RSlot *h = r_stage(r, tok, M, (RStep){ pos, r->npend, flush });
    memcpy(hist + pos, tok, 4 * M); r->pbase = flush || M > RSTEP ? 0 : r->npend; r->verified = M;
    for (int i = 0; i < M; ++i) {
        const int p = pos + i; r_ngrams(r, h->rows + 16 * i, hist[p], p > 0 ? hist[p - 1] : RPAD, p > 1 ? hist[p - 2] : RPAD);
    }
    RC(cuMemcpyHtoDAsync_v2(r->rows, h->rows, 128 * M, r->s));
    int rec = 0; if (all && !logits && r_replay(r, G_STEP, M, &rec)) return;
    r_backbone(r, M, all ? M : 1, logits); if (rec) r_recorded(r, G_STEP, M);
}

static inline const char *r_ctx_msg(LinferResident *r, int mp) {
    snprintf(r->bad_buf, sizeof r->bad_buf, "context limit of %d tokens", mp);
    return r->bad_buf;
}
// A refused request sets `bad` and returns EINVAL; it launches nothing and the session stays usable. Driver errors set `err` and stick.
static inline int r_refuse(LinferResident *r) { int e = r_leave(r); return e ? e : EINVAL; }
static inline int r_tokens_ok(LinferResident *r, const int32_t *t, int n) {
    int mp = r_maxpos(r);
    r->bad = r->verified ? "a step is still open" : n > mp - r->len ? r_ctx_msg(r, mp) : NULL;
    for (int i = 0; i < n && !r->bad; ++i) if (t[i] < 0 || t[i] >= RVOCAB) r->bad = "token out of range";
    return !r->bad;
}
// All state after k->n tokens, in one order: 0 counts the bytes, 1 saves into k->d, 2 loads from it. The session must be at k->n, with no pending updates.
static inline uint64_t r_kept_copy(LinferResident *r, const RKept *k, int mode) {
    uint64_t at = 0; const uint64_t n = (uint64_t)k->n, mp = (uint64_t)r_maxpos(r), row = n - (uint64_t)r->cv_epoch * 2048; // row: that of position n - 3 in cv, n - 9 in plecv
#define KEPT(state, bytes) do { const uint64_t b_ = (bytes); if (mode) RC(cuMemcpyDtoDAsync_v2(mode == 1 ? k->d + at : (state), mode == 1 ? (state) : k->d + at, b_, r->s)); at += b_; } while (0)
    for (int l = 0; l < RLAYERS + (k->mtp != 0); ++l) {
        const RLayer *y = l < RLAYERS ? r->l + l : &r->mt;
        if (l < RLAYERS && !y->sa) { KEPT(y->rec, 32 * 128 * 128 * 4); KEPT(HROW(y->cv, row), 3 * RHW * 4); }
        else if (r->kv_i8) { KEPT(y->K, n * 512); KEPT(y->V, n * 512); KEPT(y->K + mp * 512, n * 8); KEPT(y->V + mp * 512, n * 8); }
        else { KEPT(y->K, n * 512 * 4); KEPT(y->V, n * 512 * 4); }
    }
    KEPT(HROW(r->plecv, row), 9 * RHW * 4);
#undef KEPT
    return at;
}
static inline void r_kept_free(LinferResident *r, RKept *k) { if (!k->d) return; RC(cuStreamSynchronize(r->s)); RC(cuMemFree_v2(k->d)); free(k->tok); *k = (RKept){ 0 }; }
static inline void r_kept_save(LinferResident *r, const int32_t *tok, int mtp) { // keep the state at len, before the end of the prompt; the least recently used make room. Without memory nothing is kept
    RKept z = { .n = r->len, .mtp = mtp, .used = ++r->kept_clock }; z.bytes = r_kept_copy(r, &z, 0); if (z.bytes > r->kept_cap || r->err[0]) return;
    RKept *to;
    for (;;) {
        RKept *old = NULL; uint64_t sum = z.bytes; to = NULL;
        for (int i = 0; i < RKEPT; ++i) { RKept *k = r->kept + i; if (!k->d) to = k; else { sum += k->bytes; if (!old || k->used < old->used) old = k; } }
        if (to && sum <= r->kept_cap) break;
        r_kept_free(r, old); if (r->err[0]) return;
    }
    if (!(z.tok = malloc(4 * ((size_t)z.n + 1)))) return;
    if (r->cuMemAlloc_v2(&z.d, z.bytes)) { free(z.tok); return; }
    memcpy(z.tok, tok, 4 * ((size_t)z.n + 1)); *to = z; r_kept_copy(r, to, 1);
}
// The longest kept start of this prompt that has the same next token, NULL if none. `fork`: the last such place that this prompt shares with another kept one, if later; otherwise 0.
static inline RKept *r_kept_find(LinferResident *r, const int32_t *tok, int n, int mtp, int *fork) {
    RKept *best = NULL; *fork = 0;
    for (int i = 0; i < RKEPT; ++i) {
        RKept *k = r->kept + i; int same = 0; if (!k->d || (mtp && !k->mtp)) continue;
        while (same <= k->n && same < n && k->tok[same] == tok[same]) ++same;
        if (same > k->n) { if (!best || k->n > best->n) best = k; } else if (same && (same - 1) / RCHUNK * RCHUNK > *fork) *fork = (same - 1) / RCHUNK * RCHUNK;
    }
    if (best && *fork <= best->n) *fork = 0;
    return best;
}
// Reset, run the prompt, return the token after it. With `mtp` the drafter's cache is filled as well.
// A start that an earlier prompt shares is loaded instead. Kept states end on a chunk, so the rest runs in the same chunks as without them.
static inline int linfer_resident_prefill(LinferResident *r, const int32_t *tok, int n, int mtp, int32_t *next) {
    if (n < 1) return EINVAL;
    if (linfer_resident_reset(r) || r_enter(r)) return EIO;
    if (!r_tokens_ok(r, tok, n)) return r_refuse(r);
    const int keep = r->kept_cap && !r->fresh && !r->df.on, tail = n > RKEPT_TAIL ? (n - RKEPT_TAIL) / RCHUNK * RCHUNK : 0; int fork = 0;
    RKept *k0 = keep ? r_kept_find(r, tok, n, mtp, &fork) : NULL;
    if (k0) {
        r->len = r->reused = k0->n; r->cv_epoch = k0->n >> 11; if (mtp) r->mtpos = k0->n;
        r_kept_copy(r, k0, 2); k0->used = ++r->kept_clock; memcpy(r_hist_ptr(r), tok, 4 * (size_t)k0->n);
    }
    for (int p = r->reused; p < n; p += RCHUNK) {
        const int M = n - p < RCHUNK ? n - p : RCHUNK, k = p + M < n ? M : M - 1;
        r_run(r, tok + p, M, 0, 0); RC(cuMemcpyDtoHAsync_v2(r->out, r->amax, 4, r->s));
        r->len += M; r->npend = M > RSTEP ? 0 : r->pbase + M; r->verified = 0; r->hpos = p + M - 1; r->hoff = M - 1; r->hcount = 1; r->chain = 0;
        if (r->df.on && mtp) {
            if (r->nslot == RSLOTS) { r->nslot = 0; RC(cuStreamSynchronize(r->s)); }
            RSlot *hs = r->slot + r->nslot++; hs->st = (RStep){ p, 0, 0 };
            RC(cuMemcpyHtoDAsync_v2(r->df.st, &hs->st, sizeof hs->st, r->s));
            r_dflash_ctx(r, M, r->df.st);
            r->df.kpos = p + M; r->df.ready = 1; r->df.ccount = 0;
        }
        if (mtp && k && (!r->df.on || r->chats)) { r_stage(r, tok + p + 1, k, (RStep){ p, 0, 0 }); r_mtp(r, r->hy, k, 0); r->mtpos = p + k; }
        if (keep && p + M >= RKEPT_MIN && (p + M == tail || p + M == fork)) r_kept_save(r, tok, mtp);
        if (r->between && p + M < n) { RC(cuStreamSynchronize(r->s)); if (!r->err[0]) r->between(r->between_arg); }
    }
    RC(cuStreamSynchronize(r->s)); *next = r->out[0]; return r_leave(r);
}

// Multimodal prefill: expands single `<|image_pad|>` (248056) placeholders using `r->vit`, configures
// 3D interleaved M-RoPE [11, 11, 10] in `r->rope`, injects merged visual vectors across all 4 HC streams,
// and returns both the greedy next token and the expanded prompt token count.
static inline int linfer_resident_prefill_mm(
    LinferResident *r, const int32_t *pre_tok, int n_pre,
    const uint8_t *imgs_blob, size_t imgs_len, int mtp,
    int32_t *next, int32_t *out_exp_len
) {
    if (n_pre < 1 || !pre_tok || !next || !out_exp_len) return EINVAL;
    uint32_t n_img = 0;
    if (imgs_blob && imgs_len >= 4) memcpy(&n_img, imgs_blob, 4);
    if (!imgs_blob || imgs_len == 0 || n_img == 0) {
        *out_exp_len = n_pre;
        return linfer_resident_prefill(r, pre_tok, n_pre, mtp, next);
    }
    if (!r->vit_on) { r->bad = "vision sidecar (.vit) not loaded"; return EINVAL; }
    if (n_img > 64) { r->bad = "too many images in prompt"; return EINVAL; }

    int n_pads = 0;
    for (int i = 0; i < n_pre; ++i) {
        if (pre_tok[i] < 0 || pre_tok[i] >= RVOCAB) { r->bad = "token out of range"; return EINVAL; }
        if (pre_tok[i] == 248056) ++n_pads;
    }
    if (n_pads != (int)n_img) { r->bad = "image count does not match <|image_pad|> placeholders"; return EINVAL; }
    if (pre_tok[n_pre - 1] == 248056) { r->bad = "prompt cannot end on <|image_pad|>"; return EINVAL; }

    if (linfer_resident_reset(r) || r_enter(r)) return EIO;
    const int mp = r_maxpos(r);

    float *img_vis[64];
    int img_gh[64], img_gw[64], img_nvis[64];
    memset(img_vis, 0, sizeof(img_vis));
    size_t boff = 4;
    int total_extra = 0;
    int fail_rc = 0;

    for (uint32_t i = 0; i < n_img; ++i) {
        if (boff + 4 > imgs_len) { r->bad = "truncated image blob"; fail_rc = EINVAL; goto cleanup_mm; }
        uint32_t blen = 0;
        memcpy(&blen, imgs_blob + boff, 4);
        boff += 4;
        if (blen == 0 || blen > imgs_len - boff) { r->bad = "invalid image slice"; fail_rc = EINVAL; goto cleanup_mm; }
        int max_nvis = r->vit.max_patches / (r->vit.merge_size * r->vit.merge_size);
        img_vis[i] = (float *)malloc((size_t)max_nvis * RH * sizeof(float));
        if (!img_vis[i]) { fail_rc = ENOMEM; goto cleanup_mm; }
        int gh = 0, gw = 0, nvis = 0;
        int vrc = linfer_vit_decode_and_encode(&r->vit, r->s, imgs_blob + boff, blen, 0, &gh, &gw, &nvis, img_vis[i]);
        if (vrc != 0 || nvis < 1) {
            r->bad = "image decode or ViT encode failed";
            fail_rc = vrc ? vrc : EINVAL;
            goto cleanup_mm;
        }
        img_gh[i] = gh;
        img_gw[i] = gw;
        img_nvis[i] = nvis;
        total_extra += (nvis - 1);
        boff += blen;
    }

    {
        const int n_exp = n_pre + total_extra;
        if (n_exp > mp) { r->bad = r_ctx_msg(r, mp); fail_rc = EINVAL; goto cleanup_mm; }
        int32_t *exp_tok = (int32_t *)malloc((size_t)n_exp * sizeof(int32_t));
        const float **vis_rows = (const float **)calloc((size_t)n_exp, sizeof(const float *));
        float *mrope = (float *)malloc((size_t)n_exp * 64 * sizeof(float));
        float *chunk_vis = (float *)malloc((size_t)RCHUNK * RH * sizeof(float));
        if (!exp_tok || !vis_rows || !mrope || !chunk_vis) {
            free(exp_tok); free(vis_rows); free(mrope); free(chunk_vis);
            fail_rc = ENOMEM;
            goto cleanup_mm;
        }

        int out_i = 0, cur_pos = 0;
        uint32_t img_idx = 0;
        for (int i = 0; i < n_pre; ++i) {
            if (pre_tok[i] != 248056) {
                exp_tok[out_i] = pre_tok[i];
                vis_rows[out_i] = NULL;
                memcpy(mrope + (size_t)out_i * 64, r->rope_1d + (size_t)cur_pos * 64, 64 * sizeof(float));
                ++out_i;
                ++cur_pos;
            } else {
                const int msz = r->vit.merge_size;
                const int ny = img_gh[img_idx] / msz, nx = img_gw[img_idx] / msz;
                const int nv = img_nvis[img_idx];
                for (int j = 0; j < nv; ++j) {
                    const int pt = cur_pos, ph = cur_pos + (j / nx), pw = cur_pos + (j % nx);
                    exp_tok[out_i] = 248056;
                    vis_rows[out_i] = img_vis[img_idx] + (size_t)j * RH;
                    float *dst_r = mrope + (size_t)out_i * 64;
                    for (int k = 0; k < 32; ++k) {
                        int coord = (k < 33 && (k % 3) == 1) ? ph : (k < 30 && (k % 3) == 2) ? pw : pt;
                        dst_r[2 * k]     = r->rope_1d[(size_t)coord * 64 + 2 * k];
                        dst_r[2 * k + 1] = r->rope_1d[(size_t)coord * 64 + 2 * k + 1];
                    }
                    ++out_i;
                }
                cur_pos += (nx > ny ? nx : ny);
                ++img_idx;
            }
        }

        RC(cuMemcpyHtoD_v2(r->rope, mrope, (size_t)n_exp * 32 * 8));
        size_t tail_cnt = (size_t)(mp + 64 - n_exp);
        RC(cuMemcpyHtoD_v2(r->rope + (uint64_t)n_exp * 32 * 8, r->rope_1d + (size_t)cur_pos * 64, tail_cnt * 32 * 8));
        r->rope_dirty = 1;

        for (int p = 0; p < n_exp && !r->err[0]; p += RCHUNK) {
            const int M = n_exp - p < RCHUNK ? n_exp - p : RCHUNK, k = p + M < n_exp ? M : M - 1;
            int has_v = 0;
            for (int m = 0; m < M; ++m) if (vis_rows[p + m]) { has_v = 1; break; }
            if (has_v) {
                for (int m = 0; m < M; ++m) {
                    if (vis_rows[p + m]) memcpy(chunk_vis + (size_t)m * RH, vis_rows[p + m], RH * sizeof(float));
                    else memset(chunk_vis + (size_t)m * RH, 0, RH * sizeof(float));
                }
                RC(cuMemcpyHtoD_v2(r->vis_buf, chunk_vis, (size_t)M * RH * sizeof(float)));
                if (mtp && k && (!r->df.on || r->chats)) {
                    for (int m = 0; m < k; ++m) {
                        if (vis_rows[p + 1 + m]) memcpy(chunk_vis + (size_t)m * RH, vis_rows[p + 1 + m], RH * sizeof(float));
                        else memset(chunk_vis + (size_t)m * RH, 0, RH * sizeof(float));
                    }
                    RC(cuMemcpyHtoD_v2(r->vis_mtp, chunk_vis, (size_t)k * RH * sizeof(float)));
                }
                r->vis_active = 1;
            } else {
                r->vis_active = 0;
            }
            r_run(r, exp_tok + p, M, 0, 0);
            RC(cuMemcpyDtoHAsync_v2(r->out, r->amax, 4, r->s));
            r->len += M; r->npend = M > RSTEP ? 0 : r->pbase + M; r->verified = 0;
            r->hpos = p + M - 1; r->hoff = M - 1; r->hcount = 1; r->chain = 0;
            if (r->df.on && mtp) {
                if (r->nslot == RSLOTS) { r->nslot = 0; RC(cuStreamSynchronize(r->s)); }
                RSlot *hs = r->slot + r->nslot++; hs->st = (RStep){ p, 0, 0 };
                RC(cuMemcpyHtoDAsync_v2(r->df.st, &hs->st, sizeof hs->st, r->s));
                r_dflash_ctx(r, M, r->df.st);
                r->df.kpos = p + M; r->df.ready = 1; r->df.ccount = 0;
            }
            if (mtp && k && (!r->df.on || r->chats)) {
                r_stage(r, exp_tok + p + 1, k, (RStep){ p, 0, 0 });
                r_mtp(r, r->hy, k, 0);
                r->mtpos = p + k;
            }
            r->vis_active = 0;
            if (r->between && p + M < n_exp) { RC(cuStreamSynchronize(r->s)); if (!r->err[0]) r->between(r->between_arg); }
        }
        RC(cuStreamSynchronize(r->s));
        *next = r->out[0];
        *out_exp_len = n_exp;
        free(exp_tok); free(vis_rows); free(mrope); free(chunk_vis);
    }

cleanup_mm:
    r->vis_active = 0;
    for (uint32_t i = 0; i < n_img; ++i) free(img_vis[i]);
    if (fail_rc) { int e = r_leave(r); return e ? e : fail_rc; }
    return r_leave(r);
}
// Draft the token after `tok`. The first call after a prefill or accept takes the anchor (the next token to verify); later calls take the last draft.
static inline int linfer_resident_draft(LinferResident *r, int32_t tok, int32_t *next, float *prob) {
    int32_t t[RSTEP], *hist = r_hist_ptr(r); int mp = r_maxpos(r), M = 1, rec, first = !r->chain, pos = first ? r->hpos : r->len + r->chain - 1;
    if (r_enter(r)) return EIO;
    if (!r_tokens_ok(r, &tok, 1)) return r_refuse(r);
    if (r->df.on) {
        int exp_kpos = r->df.ccount ? r->df.cpos : r->len;
        if (!r->df.ready || r->chain >= RSTEP - 1 || r->len + r->chain >= mp || (first && r->df.kpos != exp_kpos)) {
            r->bad = "the drafter is behind or full"; return r_refuse(r);
        }
        if (first) {
            if (r->nslot == RSLOTS) { r->nslot = 0; RC(cuStreamSynchronize(r->s)); }
            RSlot *hs = r->slot + r->nslot++;
            hs->tok[0] = tok;
            for (int i = 1; i < 8; ++i) hs->tok[i] = 248077;
            hs->row[0].s = (RStep){ r->df.cpos, 0, 0 };
            hs->row[0].slot = r->len; hs->row[0].i = 0; hs->row[0].n = 0;
            RC(cuMemcpyHtoDAsync_v2(r->df.tok, hs->tok, 8 * 4, r->s));
            RC(cuMemcpyHtoDAsync_v2(r->df.st, &hs->row[0], 2 * sizeof(RStep), r->s));
            int cc = r->df.ccount;
            if (!r_replay(r, G_DFLASH, cc, &rec)) {
                if (cc) r_dflash_ctx(r, cc, r->df.st);
                r_dflash_block(r);
                if (rec) r_recorded(r, G_DFLASH, cc);
            }
            RC(cuMemcpyDtoHAsync_v2(r->out, r->df.props_d, 14 * 4, r->s));
            RC(cuStreamSynchronize(r->s));
            memcpy(r->df.props, r->out, 7 * 4);
            memcpy(r->df.probs, r->out + 7, 7 * 4);
            r->df.ccount = 0; r->df.kpos = r->len;
        }
        int ci = r->chain++;
        *next = r->df.props[ci];
        *prob = r->df.df_prob ? r->df.probs[ci] : 1.f;
        return r_leave(r);
    }
    if (pos >= mp || r->hcount < 1 || (first && r->mtpos != r->hpos)) { r->bad = "the drafter is behind or full"; return r_refuse(r); }
    if (first) { M = r->hcount; memcpy(t, hist + r->hpos + 1, 4 * (M - 1)); }
    t[M - 1] = tok; r_stage(r, t, M, (RStep){ pos, 0, 0 });
    const int kind = first ? G_DRAFT : G_CHAIN; const Dev hid = first ? r->hy + (uint64_t)r->hoff * RHW * 4 : r->mhy;
    if (first && r->hoff) r_mtp(r, hid, M, 1); // the prompt's last state sits at a varying offset
    else if (!r_replay(r, kind, M, &rec)) { r_mtp(r, hid, M, 1); if (rec) r_recorded(r, kind, M); }
    RC(cuMemcpyDtoHAsync_v2(r->out, r->amax, 8, r->s)); RC(cuStreamSynchronize(r->s));
    if (first) r->mtpos = r->len;
    ++r->chain; *next = r->out[0]; memcpy(prob, r->out + 1, 4); return r_leave(r);
}
// Run 1..8 tokens and return the greedy token after each. `logits`, if set, receives n x RVOCAB floats. Must be followed by an accept.
// `top`, if set, receives the best RTOP tokens after each.
static inline int linfer_resident_verify_top(LinferResident *r, const int32_t *tok, int n, int32_t *next, float *logits, RTop *top) {
    if (n < 1 || n > RSTEP) return EINVAL;
    if (r_enter(r)) return EIO;
    if (!r_tokens_ok(r, tok, n)) return r_refuse(r);
    r_run(r, tok, n, 1, logits != NULL); RC(cuMemcpyDtoHAsync_v2(r->out, r->amax, 4 * n, r->s)); RC(cuStreamSynchronize(r->s));
    memcpy(next, r->out, 4 * n); if (logits) RC(cuMemcpyDtoH_v2(logits, r->lg, 4ull * n * RVOCAB));
    if (top) { RTop *to[RSTEP]; for (int i = 0; i < n; ++i) to[i] = top + (size_t)i * RTOP; r_tops(r, n, to); }
    return r_leave(r);
}
static inline int linfer_resident_verify(LinferResident *r, const int32_t *tok, int n, int32_t *next, float *logits) { return linfer_resident_verify_top(r, tok, n, next, logits, NULL); }
// Keep the first n verified tokens.
static inline int linfer_resident_accept(LinferResident *r, int n) {
    if (r->err[0]) return EIO;
    if (n < 1 || n > r->verified) return EINVAL;
    if (r->df.on && r->df.ready) { r->df.cpos = r->len; r->df.ccount = n; }
    r->hpos = r->len; r->hoff = 0; r->hcount = n; r->chain = 0; r->len += n; r->npend = r->pbase + n; r->verified = 0; return 0;
}
// --- parallel chats: each has a slot with its own state; a shared step runs the next token of several of them, with drafts --------
static inline int linfer_resident_chats(LinferResident *r, int n) { // allocate n slots
    if (n < 1 || n > RCHATS || r->chats) return EINVAL;
    if (r_enter(r)) return EIO;
    const size_t c = (size_t)n * 4, mp = (size_t)r_maxpos(r), kv_by = r->kv_i8 ? (size_t)n * mp * 520 : c * mp * 512;
    for (int l = 0; l <= RLAYERS; ++l) { RLayer *y = l < RLAYERS ? r->l + l : &r->mt;
        if (y->sa) { y->cK = r_new(r, kv_by); y->cV = r_new(r, kv_by); }
        else { y->ccv = r_new(r, c * RCR * RHW); y->crec = r_new(r, c * 32 * 128 * 128); y->cpend = r_new(r, c * RSPEND * 32 * RPU); } }
    r->cplecv = r_new(r, c * RPR * RHW); r->chid = r_new(r, c * RSTEP * RHW); r->crow = r_new(r, RCHATS * sizeof(RRow)); r->phy = r_new(r, RCHATS * 4 * RHW); r->pmhy = r_new(r, RCHATS * 4 * RHW);
    if (r_leave(r)) return EIO;
    r->chats = n; r->df.on = 0; return 0;
}
// Copy the session, which must have no open step, into a free slot. The session itself stays as it is.
static inline int linfer_resident_move(LinferResident *r, int slot) {
    r->bad = r->verified ? "a step is still open" : !r->len ? "the session is empty" : NULL;
    if (r->bad || slot < 0 || slot >= r->chats || r->chat[slot].used) return EINVAL;
    if (r_enter(r)) return EIO;
    const uint64_t o = (uint64_t)slot * 4, mp = (uint64_t)r_maxpos(r); const int n = r->len, drafts = r->hcount > 0 && r->mtpos == r->hpos;
    const int ep_base = r->cv_epoch * 2048;
    int32_t *hist = r_hist_ptr(r);
    for (int l = 0; l < RLAYERS; ++l) { const RLayer *y = r->l + l;
        if (y->sa) {
            if (r->kv_i8) {
                const uint64_t sb = (uint64_t)r->chats * mp * 512;
                RC(cuMemcpyDtoDAsync_v2(y->cK + (uint64_t)slot * mp * 512, y->K, (size_t)n * 512, r->s));
                RC(cuMemcpyDtoDAsync_v2(y->cV + (uint64_t)slot * mp * 512, y->V, (size_t)n * 512, r->s));
                RC(cuMemcpyDtoDAsync_v2(y->cK + sb + (uint64_t)slot * mp * 8, y->K + mp * 512, (size_t)n * 8, r->s));
                RC(cuMemcpyDtoDAsync_v2(y->cV + sb + (uint64_t)slot * mp * 8, y->V + mp * 512, (size_t)n * 8, r->s));
            } else {
                COPY(y->cK + o * mp * 512, y->K, n * 512); COPY(y->cV + o * mp * 512, y->V, n * 512);
            }
            continue;
        }
        COPY(y->crec + o * 32 * 128 * 128, y->rec, 32 * 128 * 128); if (r->npend) COPY(y->cpend + o * RSPEND * 32 * RPU, y->pend, r->npend * 32 * RPU);
        for (int p = n - 3; p < n; ++p) COPY(HROW(y->ccv, slot * RCR + (p & (RCR - 1))), HROW(y->cv, (p - ep_base) + 3), RHW); }
    for (int p = n - 9; p < n; ++p) COPY(HROW(r->cplecv, slot * RPR + (p & (RPR - 1))), HROW(r->plecv, (p - ep_base) + 9), RHW);
    if (drafts) {
        if (r->mtpos) {
            if (r->kv_i8) {
                const uint64_t sb = (uint64_t)r->chats * mp * 512;
                RC(cuMemcpyDtoDAsync_v2(r->mt.cK + (uint64_t)slot * mp * 512, r->mt.K, (size_t)r->mtpos * 512, r->s));
                RC(cuMemcpyDtoDAsync_v2(r->mt.cV + (uint64_t)slot * mp * 512, r->mt.V, (size_t)r->mtpos * 512, r->s));
                RC(cuMemcpyDtoDAsync_v2(r->mt.cK + sb + (uint64_t)slot * mp * 8, r->mt.K + mp * 512, (size_t)r->mtpos * 8, r->s));
                RC(cuMemcpyDtoDAsync_v2(r->mt.cV + sb + (uint64_t)slot * mp * 8, r->mt.V + mp * 512, (size_t)r->mtpos * 8, r->s));
            } else {
                COPY(r->mt.cK + o * mp * 512, r->mt.K, r->mtpos * 512); COPY(r->mt.cV + o * mp * 512, r->mt.V, r->mtpos * 512);
            }
        }
        COPY(HROW(r->chid, slot * RSTEP), HROW(r->hy, r->hoff), r->hcount * RHW); }
    if (r->err[0]) return r_leave(r); // the slot stays free
    RChat *c = r->chat + slot; *c = (RChat){ .used = 1, .pos = n, .np = r->npend, .hid = drafts ? r->hcount : 0, .last = { hist[n - 1], n > 1 ? hist[n - 2] : RPAD } };
    if (drafts) memcpy(c->t, hist + r->hpos + 1, 4 * (r->hcount - 1));
    return r_leave(r);
}
static inline int linfer_resident_drop(LinferResident *r, int slot) { if (slot < 0 || slot >= r->chats || !r->chat[slot].used) return EINVAL; r->chat[slot].used = 0; return 0; }
static inline int r_same(LinferResident *r, int kind, int M, void (*launch)(LinferResident *, int)) { int rec = 0; r->par = 1; if (!r_replay(r, kind, M, &rec)) { launch(r, M); if (rec) r_recorded(r, kind, M); } r->par = 0; return 0; }
static inline void r_pstep(LinferResident *r, int M) { r_backbone(r, M, M, 0); }
static inline void r_pfill(LinferResident *r, int M) { r_mtp(r, r->pmhy, M, 0); }
static inline void r_pdraft(LinferResident *r, int M) { r_mtp(r, r->pmhy, M, 1); }
static inline RSlot *r_rows(LinferResident *r, const int32_t *tok, const RRow *w, int M) { RSlot *h = r_stage(r, tok, M, (RStep){ 0, 0, 0 }); memcpy(h->row, w, M * sizeof *w); RC(cuMemcpyHtoDAsync_v2(r->crow, h->row, M * sizeof *w, r->s)); return h; }
// Extend the chains of the chats that can draft. p is the probability that a whole chain is right: a draft joins if p >= keep, and the chain grows on if p >= more.
// A row costs about 1.25 ms and a pass of the drafter 0.6 ms, while the time per token falls with the number of chats, so the limits rise with it.
static inline void r_drafts(LinferResident *r, int n, RAsk *a) {
    const float keep = .2f + .05f * n, more = 1.3f * keep; int32_t t[RCHATS]; RRow w[RCHATS]; int who[RCHATS], M = 0, m = 0; float p[RCHATS];
    for (int i = 0; i < n; ++i) { const RChat *c = r->chat + a[i].slot; if (a[i].width < 2 || !c->hid) continue; // the cache of the drafter gets the tokens accepted last
        if (c->hid > 1) COPY(HROW(r->pmhy, M), HROW(r->chid, a[i].slot * RSTEP), (c->hid - 1) * RHW);
        for (int k = 0; k + 1 < c->hid; ++k) { t[M] = c->t[k]; w[M++] = (RRow){ { c->pos - c->hid + k, 0, 0 }, a[i].slot, 0, 1 }; }
        p[m] = 1; who[m++] = i; }
    if (M) { r_rows(r, t, w, M); r_same(r, G_PFILL, M, r_pfill); }
    for (int j = 0; j < m; ++j) { const int s = a[who[j]].slot; COPY(HROW(r->pmhy, j), HROW(r->chid, s * RSTEP + r->chat[s].hid - 1), RHW); }
    while (m && !r->err[0]) {
        for (int j = 0; j < m; ++j) { const RAsk *q = a + who[j]; t[j] = q->tok[q->n - 1]; w[j] = (RRow){ { r->chat[q->slot].pos + q->n - 2, 0, 0 }, q->slot, 0, 1 }; }
        r_rows(r, t, w, m); r_same(r, G_PDRAFT, m, r_pdraft); RC(cuMemcpyDtoHAsync_v2(r->out, r->amax, 8 * m, r->s)); RC(cuStreamSynchronize(r->s)); if (r->err[0]) return;
        int k = 0; for (int j = 0; j < m; ++j) { RAsk *q = a + who[j]; float x; memcpy(&x, r->out + m + j, 4); x *= p[j]; ++q->drafted;
            if (!(x >= keep)) continue; // also NaN
            q->tok[q->n++] = r->out[j]; if (q->n >= q->width || !(x >= more)) continue;
            if (k < j) COPY(HROW(r->pmhy, k), HROW(r->pmhy, j), RHW);
            who[k] = who[j]; p[k++] = x; }
        m = k;
    }
}
// Run the next token a[i].tok[0] of n different chats with up to width - 1 drafts each: tok gets the chain of n tokens and next the greedy token after each.
// Every chat must then keep a part of its chain. The session is not touched.
static inline int linfer_resident_shared(LinferResident *r, int n, RAsk *a) {
    int mp = r_maxpos(r);
    uint64_t seen = 0; r->bad = NULL; if (n < 1 || n > r->chats) return EINVAL;
    for (int i = 0; i < n; ++i) { const int s = a[i].slot;
        if (s < 0 || s >= r->chats || !r->chat[s].used || seen >> s & 1 || a[i].width < 1 || a[i].width > RSTEP) return EINVAL;
        seen |= 1ull << s; const RChat *c = r->chat + s; if (c->open) r->bad = "a step is still open"; if (a[i].tok[0] < 0 || a[i].tok[0] >= RVOCAB) r->bad = "token out of range"; if (c->pos > mp - a[i].width) r->bad = r_ctx_msg(r, mp);
    }
    if (r->bad) return EINVAL;
    if (r_enter(r)) return EIO;
    for (int i = 0; i < n; ++i) { a[i].n = 1; a[i].drafted = 0; }
    if (n <= RDCHATS) r_drafts(r, n, a);
    int32_t t[RCHATS]; RRow w[RCHATS]; int M = 0;
    for (int i = 0; i < n; ++i) { RChat *c = r->chat + a[i].slot; const int flush = c->np >= RPEND; c->base = flush ? 0 : c->np;
        for (int k = 0; k < a[i].n; ++k) { t[M] = a[i].tok[k]; w[M++] = (RRow){ { c->pos + k, c->np, flush }, a[i].slot, k, k ? 0 : a[i].n }; } }
    RSlot *h = r_rows(r, t, w, M);
    for (int i = 0, m = 0; i < n; ++i) { const int32_t *l = r->chat[a[i].slot].last, *q = a[i].tok; for (int k = 0; k < a[i].n; ++k) r_ngrams(r, h->rows + 16 * m++, q[k], k ? q[k - 1] : l[0], k > 1 ? q[k - 2] : l[1 - k]); }
    RC(cuMemcpyHtoDAsync_v2(r->rows, h->rows, 128 * M, r->s)); r_same(r, G_PAR, M, r_pstep); RC(cuMemcpyDtoHAsync_v2(r->out, r->amax, 4 * M, r->s));
    for (int i = 0, m = 0; i < n; m += a[i++].n) if (r->chat[a[i].slot].hid && n <= RDCHATS) COPY(HROW(r->chid, a[i].slot * RSTEP), HROW(r->phy, m), a[i].n * RHW);
    RC(cuStreamSynchronize(r->s)); if (r->err[0]) return r_leave(r);
    RTop *to[RCHATS]; for (int i = 0, m = 0; i < n; ++i) for (int k = 0; k < a[i].n; ++k) to[m++] = a[i].top ? a[i].top + (size_t)k * RTOP : NULL;
    r_tops(r, M, to); if (r->err[0]) return r_leave(r); // greedy chats keep the tokens found above
    for (int i = 0, m = 0; i < n; m += a[i++].n) { RChat *c = r->chat + a[i].slot; memcpy(a[i].next, r->out + m, 4 * a[i].n); memcpy(c->t, a[i].tok, 4 * a[i].n); c->open = a[i].n; if (n > RDCHATS || a[i].width < 2) c->hid = 0; }
    return r_leave(r);
}
// Keep the first k tokens of the chat's last step; the others leave no trace.
static inline int linfer_resident_keep(LinferResident *r, int slot, int k) {
    if (slot < 0 || slot >= r->chats || !r->chat[slot].used || k < 1 || k > r->chat[slot].open) return EINVAL;
    RChat *c = r->chat + slot; const int32_t b = c->last[0]; c->last[0] = c->t[k - 1]; c->last[1] = k > 1 ? c->t[k - 2] : b;
    c->pos += k; c->np = c->base + k; c->open = 0; if (c->hid) { c->hid = k; memmove(c->t, c->t + 1, 4 * (k - 1)); } return 0;
}
#undef COPY
#undef HROW
#undef A
#undef I
#undef FL
#undef SZ
#undef GO
#undef GEMM
#undef JOB
#undef RC
#endif
