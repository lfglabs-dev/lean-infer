#ifndef LINFER_CUDA_MISTRAL5_CUDA_H
#define LINFER_CUDA_MISTRAL5_CUDA_H
// GPU-resident Blackwell sm_121a (GB10) host runner for Mistral 5 Nano (.lmn5).
// Contract: SPEC_CARDS/MISTRAL5_NANO.md. Kernels: cuda/mistral5_cuda.cu -> linfer_mistral5_ptx.h.

#include "mistral5_format.h"
#include "resident.h"
#include <linfer_mistral5_ptx.h>

enum {
    M5_CHUNK      = 4096, // most tokens of a prompt in one pass: the more, the more of them share one reading of the expert weights
    M5_CHUNK_BUSY = 2048, // the same while other chats are waiting for their next step
    M5_STEP       = 8,
    M5_CHATS      = 16,
    M5_DCHATS     = 8,
    M5_DEFAULT_MP = 65536,
    M5_SHORT_PART = 128,
    M5_MAX_VIT_P  = 12100 // 1540/14 = 110 -> 110x110 = 12,100 patches max
};

enum {
    M5_G_VERIFY = 1,
    M5_G_DRAFT  = 2,
    M5_G_CHAIN  = 3,
    M5_G_PAR    = 4,
    M5_G_PDRAFT = 5,
    M5_G_PFILL  = 6,
    M5_SNAP_MAX = 32
};

#define M5_KERNELS(X) \
    X(embed_streams,      "k_m5_embed_streams") \
    X(wide_write_read,    "k_m5_wide_write_read") \
    X(rmsnorm_q,          "k_m5_rmsnorm_q") \
    X(moe_norm,           "k_m5_moe_norm") \
    X(layernorm_q,        "k_m5_layernorm_q") \
    X(mtp_concat_norm_q,  "k_m5_mtp_concat_norm_q") \
    X(clamped_relu2_q,    "k_m5_clamped_relu2_q") \
    X(gemv_mxfp8,         "k_m5_gemv_mxfp8") \
    X(gemm_mxfp8_tc,      "k_m5_gemm_mxfp8_tc") \
    X(gemv_mxfp4,         "k_m5_gemv_mxfp4") \
    X(gemm_mxfp4_m8,      "k_m5_gemm_mxfp4_m8") \
    X(gemm_mxfp4_m8_small, "k_m5_gemm_mxfp4_m8_small") \
    X(gemm_mxfp4_m16,     "k_m5_gemm_mxfp4_m16") \
    X(gemm_mxfp4_tc,      "k_m5_gemm_mxfp4_tc") \
    X(gemm_bf16_tc,       "k_m5_gemm_bf16_tc") \
    X(gemm_bf16_few,      "k_m5_gemm_bf16_few") \
    X(linear_bf16,        "k_m5_linear_bf16") \
    X(gdp_conv,           "k_m5_gdp_conv") \
    X(gdp_conv_prefill,   "k_m5_gdp_conv_prefill") \
    X(gdp_conv_state,     "k_m5_gdp_conv_state") \
    X(gdp_recurrence,     "k_m5_gdp_recurrence") \
    X(gdp_rec_prefill,    "k_m5_gdp_rec_prefill") \
    X(gdp_gate_q,         "k_m5_gdp_gate_q") \
    X(dsa_cache_write,    "k_m5_dsa_cache_write") \
    X(dsa_scores,         "k_m5_dsa_scores") \
    X(dsa_topk,           "k_m5_dsa_topk") \
    X(dsa_mqa,            "k_m5_dsa_mqa") \
    X(dsa_mqa_batch,      "k_m5_dsa_mqa_batch") \
    X(moe_route_quant,    "k_m5_moe_route_quant") \
    X(moe_build_dispatch, "k_m5_moe_build_dispatch") \
    X(moe_w1_tc,          "k_m5_moe_w1_tc") \
    X(moe_w1_prefill_tc,  "k_m5_moe_w1_prefill_tc") \
    X(moe_w2_sparse,      "k_m5_moe_w2_sparse") \
    X(moe_w2_tc,          "k_m5_moe_w2_tc") \
    X(moe_w2_wide,        "k_m5_moe_w2_wide") \
    X(q2_screen,          "k_m5_q2_screen") \
    X(q2_screen_wide,     "k_m5_q2_screen_wide") \
    X(q2_candidates,      "k_m5_q2_candidates") \
    X(rescore_argmax,     "k_m5_rescore_argmax") \
    X(rescore_pick,       "k_m5_rescore_pick") \
    X(argmax_full,        "k_m5_argmax_full") \
    X(mtp_shortlist_part, "k_m5_mtp_shortlist_part") \
    X(mtp_shortlist_pick, "k_m5_mtp_shortlist_pick") \
    X(vit_rope2d,         "k_m5_vit_rope2d") \
    X(vit_attn,           "k_m5_vit_attn") \
    X(vit_swiglu,         "k_m5_vit_swiglu") \
    X(vit_merge2x2,       "k_m5_vit_merge2x2") \
    X(vit_gelu,           "k_m5_vit_gelu")

enum {
#define X(id, name) M5K_##id,
    M5_KERNELS(X)
#undef X
    M5K_COUNT
};

typedef struct {
    int32_t slot, pos, seq_len, pad;
} M5SlotPosH;

typedef struct {
    int used, pos, open, hid, snap_base;
    float alpha; // steering strength of this chat, fixed by its prompt
    int32_t t[M5_STEP];
} M5Chat;

// The main session's state after the first `n` tokens of a prompt. The drafter's entry for the last of them depends on the token that
// follows, so it is made later, from the last hidden row, which is kept as well. `mtp`: with the drafter's cache. `alpha`: the strength
// it was read with. `next`, `hoff`: the token after it and the place of the hidden row if the prompt ended here, else -1. d: 0 if free.
enum { M5_KEPT = 16, M5_KEPT_MIN = 256 };
typedef struct { Dev d; int32_t *tok; int n, mtp, next, hoff; float alpha; uint64_t bytes, used; } M5Kept;

typedef struct {
    void *lib, *ctx, *mod, *s, *s_moe, *ev_fork, *ev_join;
    void *k[M5K_COUNT];
#define X(name, args) int (*name) args;
    RDRIVER(X)
#undef X
    int (*cuDeviceGetAttribute)(int *, int, int);
    int (*cuMemHostGetDevicePointer_v2)(Dev *, void *, unsigned);
    int (*cuMemFreeHost)(void *);
    int (*cuMemFree_v2)(Dev);
    int (*cuModuleUnload)(void *);
    int (*cuEventCreate)(void **, unsigned);
    int (*cuEventDestroy_v2)(void *);
    int (*cuEventRecord)(void *, void *);
    int (*cuStreamWaitEvent)(void *, void *, unsigned);

    char err[160];
    const char *bad;
    char bad_buf[64];

    Lmn5Header hdr;
    Lmn5BlockOffsets blks[LMN5_NUM_BLOCKS];
    Lmn5MtpOffsets mtp_off;
    Lmn5VitOffsets vit_off;

    void *mapped_host;
    Dev G; // Base device address of mapped/loaded .lmn5 file
    int zero_copy, maxpos, use_moe_overlap, use_q2_head, par_cn_width;
    float router_tau;

    // Persistent state for slot 0 (main session) + up to M5_CHATS parallel slots:
    // Slot 0 = main session; slots 1..chats = parallel chat slots!
    int gdp_idx[LMN5_NUM_BLOCKS]; // 0..31 for GDP blocks, -1 otherwise
    int dsa_idx[LMN5_NUM_BLOCKS]; // 0..7 for DSA blocks, -1 otherwise
    int num_slots_alloc;          // 1 initially, 1 + chats when chats enabled
    Dev gdp_conv[32];             // [num_slots_alloc, 16896, 3] BF16
    Dev gdp_ssm[32];              // [num_slots_alloc, 24, 64, 128] F32
    Dev gdp_snap_conv[32];        // [M5_STEP, 16896, 3] BF16 (speculative rollback snapshots for slot 0)
    Dev gdp_snap_ssm[32];         // [M5_STEP, 24, 64, 128] F32
    Dev dsa_kv[8];                // [num_slots_alloc, maxpos, 512] U8
    Dev dsa_kvs[8];               // [num_slots_alloc, maxpos, 4] U8
    Dev dsa_ik[8];                // [num_slots_alloc, maxpos, 128] U8
    Dev dsa_iks[8];               // [num_slots_alloc, maxpos] U8
    Dev mtp_kv_bf16;              // [num_slots_alloc, maxpos, 512] BF16
    Dev mtp_ik;                   // [num_slots_alloc, maxpos, 128] U8
    Dev mtp_iks;                  // [num_slots_alloc, maxpos] U8

    // Dynamic activation workspace (sized for M5_CHUNK tokens)
    Dev d_tokens;                 // I32[M5_CHUNK]
    Dev d_pos;                    // M5SlotPosH[M5_CHUNK]
    Dev d_alpha;                  // F32[M5_CHUNK], steering strength of each row
    Dev d_streams;                // BF16[M5_CHUNK, 3, 3072]
    Dev d_norm1_f, d_norm1_q, d_norm1_s; // [M5_CHUNK, 3072]
    Dev d_norm2_f, d_norm2_q, d_norm2_s; // [M5_CHUNK, 3072] (shortcut MoE input)
    Dev d_qkvg;                   // F32[M5_CHUNK, 18432]; BF16 in the same memory while a prompt of more than 16 tokens runs the decay product
    Dev d_gdp_db;                 // F32[M5_CHUNK, 96]
    Dev d_gdp_conv_out;           // F32[M5_CHUNK, 16896]
    Dev d_mix_q, d_mix_s;         // E4M3[M5_CHUNK, 4096], UE8M0[M5_CHUNK, 128]
    Dev d_mix_out;                // F32[M5_CHUNK, 3072]
    Dev d_dsa_iq, d_dsa_ikw;      // F32[M5_CHUNK, 512], F32[M5_CHUNK, 132]
    Dev d_dsa_iq8, d_dsa_iw;      // U8[M5_CHUNK, 512], F32[M5_CHUNK, 4]
    Dev d_dsa_scores;             // F32[M5_STEP * 8, maxpos] or chunked for prefill
    int score_rows_cap;
    Dev d_dsa_topk;               // I32[M5_CHUNK, 2048]
    Dev d_ffn_mid;                // F32[M5_CHUNK, 12288]
    Dev d_ffn_q, d_ffn_s;         // E4M3[M5_CHUNK, 12288], UE8M0[M5_CHUNK, 384]
    Dev d_shared_out;             // F32[M5_CHUNK, 3072]
    // Routed MoE workspace (independent buffers so s_moe runs concurrently with s!)
    Dev d_moe_logits;             // F32[M5_CHUNK, 512]
    Dev d_moe_lat_in;             // F32[M5_CHUNK, 768]
    Dev d_moe_lat_q, d_moe_lat_s; // E4M3[M5_CHUNK, 768], UE8M0[M5_CHUNK, 24]
    Dev d_moe_top_ids;            // I32[M5_CHUNK, 10]
    Dev d_moe_top_w;              // F32[M5_CHUNK, 10]
    Dev d_moe_cnt, d_moe_off, d_moe_act, d_moe_nact;
    Dev d_moe_ptok, d_moe_pw;     // I32[M5_CHUNK * 10], F32[M5_CHUNK * 10]
    Dev d_moe_interm_f;           // F32[64 * 10, 4096], only for passes of up to 64 tokens
    Dev d_moe_interm_q;           // E4M3[M5_CHUNK * 10, 4096]
    Dev d_moe_interm_s;           // UE8M0[M5_CHUNK * 10, 128]
    Dev d_moe_lat_out;            // I64[M5_CHUNK, 768], steps of 2^-32
    Dev d_moe_lat_norm;           // F32[M5_CHUNK, 768]
    Dev d_routed_out;             // F32[M5_CHUNK, 3072]
    // Final hidden, logits, Q2 screen & MTP workspace
    Dev d_final_h;                // F32[M5_CHUNK, 3072], and one row before it: the last one of a kept state
    Dev d_final_q, d_final_s;     // E4M3[M5_CHUNK, 3072], UE8M0[M5_CHUNK, 96]
    Dev d_logits;                 // F32[M5_STEP * 4, LMN5_VOCAB]
    Dev d_cand_ids, d_cand_cnt;   // I32[M5_STEP * 4, 2048], I32[M5_STEP * 4]
    Dev d_best_tok, d_best_prob;  // I32[M5_CHUNK], F32[M5_CHUNK]
    Dev d_mtp_in_q, d_mtp_in_s;   // E4M3[M5_CHUNK, 6144], UE8M0[M5_CHUNK, 192]
    Dev d_mtp_h;                  // F32[M5_CHUNK, 3072] (chained MTP hidden state)
    Dev d_mtp_part_v, d_mtp_part_i, d_mtp_part_s;

    // Pixtral ViT workspace (allocated lazily on first image request!)
    int vit_ready;
    Dev d_vit_p_in, d_vit_h, d_vit_norm, d_vit_qkv, d_vit_attn, d_vit_w13, d_vit_mid;
    Dev d_vit_rc, d_vit_midx, d_vit_merged, d_vit_win, d_vit_vis, d_vis_map;

    // Pinned host staging. A copy may still wait for the stream when the next step is prepared, so steps take turns (m5_stage_next)
#define M5_STAGES 4
#define M5_STAGE_BYTES (M5_CHUNK * (4 + sizeof(M5SlotPosH)))
    uint8_t *h_stage;             // M5_STAGES times tokens and positions
    int      staged;              // how many of them may still be read
    int32_t *h_tok;               // those of the step being prepared
    M5SlotPosH *h_pos;
    int32_t *h_out_tok;
    float   *h_out_prob;
    float   *h_logits;            // pinned, F32[M5_SNAP_MAX, LMN5_VOCAB], made for the first sampled step
    float   *h_alpha;             // host copy of d_alpha
    float    alpha;               // strength of the main session

    // Session tracking
    int32_t *hist;
    int len, verified, hpos, hoff, hcount, chain, mtpos;
    M5Chat chat[M5_CHATS];
    int chats;
    Dev d_chid; // F32[M5_CHATS * M5_STEP, 3072] saved target hidden states for parallel MTP
    Dev d_pmhy; // F32[M5_CHUNK, 3072] parallel MTP staging hidden buffer
    void (*between)(void *);
    void *between_arg;

    struct { int kind, M; void *exec; } graphs[64];
    int ngraphs;

    // Kept starts of earlier prompts
    M5Kept kept[M5_KEPT];
    uint64_t kept_cap, kept_clock; // most bytes in all (0: keep none), time of the last use
    int fresh, reused;             // fresh: run the next prompts in full and keep nothing; tokens the last prompt did not have to run
} LinferMistral5;

__attribute__((format(printf, 2, 3))) static inline int M5F(LinferMistral5 *r, const char *f, ...) {
    va_list a;
    va_start(a, f);
    vsnprintf(r->err, sizeof r->err, f, a);
    va_end(a);
    return EIO;
}

#define M5C(call) do { int rc_ = r->call; if (rc_ && !r->err[0]) M5F(r, "%.64s: CUDA error %d", #call, rc_); } while (0)

static inline int m5_enter(LinferMistral5 *r) { if (!r->err[0]) M5C(cuCtxPushCurrent_v2(r->ctx)); return r->err[0] != 0; }
static inline int m5_leave(LinferMistral5 *r) { void *c; if (r->ctx) r->cuCtxPopCurrent_v2(&c); return r->err[0] ? EIO : 0; }
static inline int m5_refuse(LinferMistral5 *r) { int e = m5_leave(r); return e ? e : EINVAL; }

// Clears and copies without a stream only start on the default stream, and `s` and `s_moe` are non-blocking: they do not wait for it.
// So wait here before either of them touches that memory.
static inline void m5_settle(LinferMistral5 *r) { M5C(cuStreamSynchronize(NULL)); }

static inline Dev m5_alloc(LinferMistral5 *r, size_t n) {
    Dev p = 0;
    if (r->err[0] || !n) return 0;
    M5C(cuMemAlloc_v2(&p, n));
    if (!r->err[0]) M5C(cuMemsetD8_v2(p, 0, n));
    if (!r->err[0]) m5_settle(r);
    return p;
}

// Another steering table for this process in place of the pack's: float32 [40, 2, 3072], the output of scripts/eval/steer_fit.py. Only the
// copy in memory changes. A row is zero (no steering there) or at most a unit vector: length sqrt(a) gives the strength a at alpha 1.
static inline void m5_steer_table(LinferMistral5 *r, const char *path) {
    enum { ROWS = LMN5_NUM_BLOCKS * 2 };
    float (*t)[LMN5_HIDDEN] = malloc(sizeof(float[ROWS][LMN5_HIDDEN]));
    FILE *f = fopen(path, "rb");
    if (!t || !f || fread(t, sizeof *t, ROWS, f) != ROWS || fgetc(f) != EOF || ferror(f)) M5F(r, "LINFER_STEER_TABLE: %.100s is not a table of %d x %d numbers", path, ROWS, LMN5_HIDDEN);
    for (int i = 0; i < ROWS && !r->err[0]; ++i) {
        double size = 0;
        for (int d = 0; d < LMN5_HIDDEN; ++d) size += (double)t[i][d] * t[i][d];
        if (!(size <= 1.0001)) M5F(r, "LINFER_STEER_TABLE: row %d is longer than 1 or not finite", i); // NaN fails as well
    }
    if (!r->err[0]) {
        M5C(cuMemcpyHtoD_v2(r->G + r->hdr.off_refusal_dirs, t, sizeof(float[ROWS][LMN5_HIDDEN])));
        m5_settle(r);
    }
    if (f) fclose(f);
    free(t);
}

static inline void m5_launch(LinferMistral5 *r, void *stream, int kid, unsigned gx, unsigned gy, unsigned th, void **args) {
    if (!r->err[0] && gx > 0 && gy > 0)
        M5C(cuLaunchKernel(r->k[kid], gx, gy, 1, th, 1, 1, 0, stream, args, NULL));
}

#define M5A(x)  &(Dev){(x)}
#define M5I(x)  &(int32_t){(x)}
#define M5FL(x) &(float){(x)}
#define M5GO(st, k, gx, gy, th, ...) m5_launch(r, (st), M5K_##k, (unsigned)(gx), (unsigned)(gy), (unsigned)(th), (void *[]){ __VA_ARGS__ })

// `half`: the result is stored as BF16 instead of 32-bit numbers that are rounded to BF16; only the kernels for more than 16 rows can
static inline void m5_linear_mxfp8(LinferMistral5 *r, void *st, Dev w, Dev ws, Dev xq, Dev xs, Dev y, int N, int K, int M, int half) {
    if (M <= 4) {
        M5GO(st, gemv_mxfp8, (N + 31) / 32, 1, 256, M5A(w), M5A(ws), M5A(xq), M5A(xs), M5A(y), M5I(N), M5I(K), M5I(M));
    } else {
        M5GO(st, gemm_mxfp8_tc, (N + 63) / 64, (M + 63) / 64, 256, M5A(w), M5A(ws), M5A(xq), M5A(xs), M5A(y), M5I(N), M5I(K), M5I(M), M5I(half));
    }
}

static inline void m5_linear_mxfp(LinferMistral5 *r, void *st, int is_fp4, Dev w, Dev ws, Dev xq, Dev xs, Dev y, int N, int K, int M, int half) {
    if (!is_fp4) {
        m5_linear_mxfp8(r, st, w, ws, xq, xs, y, N, K, M, half);
    } else if (M == 1) {
        M5GO(st, gemv_mxfp4, (N + 31) / 32, 1, 256, M5A(w), M5A(ws), M5A(xq), M5A(xs), M5A(y), M5I(N), M5I(K), M5I(M));
    } else if (M <= 8) {
        if (N <= 4096) M5GO(st, gemm_mxfp4_m8_small, (N + 63) / 64, 1, 128, M5A(w), M5A(ws), M5A(xq), M5A(xs), M5A(y), M5I(N), M5I(K), M5I(M));
        else M5GO(st, gemm_mxfp4_m8, (N + 63) / 64, 1, 128, M5A(w), M5A(ws), M5A(xq), M5A(xs), M5A(y), M5I(N), M5I(K), M5I(M));
    } else if (M <= 16) {
        M5GO(st, gemm_mxfp4_m16, (N + 63) / 64, 1, 128, M5A(w), M5A(ws), M5A(xq), M5A(xs), M5A(y), M5I(N), M5I(K), M5I(M));
    } else {
        M5GO(st, gemm_mxfp4_tc, (N + 127) / 128, (M + 127) / 128, 256, M5A(w), M5A(ws), M5A(xq), M5A(xs), M5A(y), M5I(N), M5I(K), M5I(M), M5I(half));
    }
}

static inline void m5_linear_bf16(LinferMistral5 *r, void *st, Dev w_bf16, Dev x_f32, Dev y_f32, int N, int K, int M, int accum) {
    if (M > 4 && M <= 32 && (K & 31) == 0) { // with fewer rows whole steps were up to 4% slower than with linear_bf16
        M5GO(st, gemm_bf16_few, (N + 15) / 16, (M + 15) / 16, 64, M5A(w_bf16), M5A(x_f32), M5A(y_f32), M5I(N), M5I(K), M5I(M), M5I(accum));
    } else if (M > 8 && (K & 31) == 0) {
        M5GO(st, gemm_bf16_tc, (N + 63) / 64, (M + 63) / 64, 256, M5A(w_bf16), M5A(x_f32), M5A(y_f32), M5I(N), M5I(K), M5I(M), M5I(accum));
    } else {
        M5GO(st, linear_bf16, (N + 7) / 8, (M + 7) / 8, 256, M5A(w_bf16), M5A(x_f32), M5A(y_f32), M5I(N), M5I(K), M5I(M), M5I(accum));
    }
}

// Steering strength from its Binary32 bits: `[0, 1]`, anything else is brought into that range and NaN is off.
static inline float m5_alpha(uint32_t alpha_bits) {
    float a = 0.0f;
    memcpy(&a, &alpha_bits, 4);
    return a > 0.0f ? (a < 1.0f ? a : 1.0f) : 0.0f;
}

// Strengths of rows `0..M-1`: one per row, or `all` for every row. `h_alpha` is pinned and equals `d_alpha` once the stream has run.
// A value may only change while the stream is idle; every step and every call of `between` leaves it idle.
static inline void m5_sync_alpha(LinferMistral5 *r, const float *row, float all, int M) {
    int same = 1;
    for (int m = 0; m < M; ++m) {
        const float a = row ? row[m] : all;
        if (r->h_alpha[m] == a) continue; // an unchanged value may still be read by an earlier copy
        r->h_alpha[m] = a;
        same = 0;
    }
    if (!same) M5C(cuMemcpyHtoDAsync_v2(r->d_alpha, r->h_alpha, (size_t)M * 4, r->s));
}

static inline int m5_graph_replay(LinferMistral5 *r, int kind, int M, int *recording) {
    *recording = 0;
    if (r->err[0]) return 1; // nothing runs after an error, e.g. a failed upload of this step's inputs
    for (int i = 0; i < r->ngraphs; ++i) {
        if (r->graphs[i].kind == kind && r->graphs[i].M == M) {
            M5C(cuGraphLaunch(r->graphs[i].exec, r->s));
            return 1;
        }
    }
    if (r->ngraphs < 64) {
        // Mode 2 = CU_STREAM_CAPTURE_MODE_RELAXED (supports s -> s_moe event fork/join!)
        M5C(cuStreamBeginCapture_v2(r->s, 2));
        *recording = 1;
    }
    return 0;
}

static inline void m5_graph_end(LinferMistral5 *r, int kind, int M) {
    void *g = NULL, *ex = NULL;
    int e = r->cuStreamEndCapture(r->s, &g);
    if (r->err[0]) return;
    if (e) { M5F(r, "cuStreamEndCapture: CUDA error %d", e); return; }
    M5C(cuGraphInstantiateWithFlags(&ex, g, 0));
    M5C(cuGraphDestroy(g));
    if (r->err[0]) return;
    r->graphs[r->ngraphs].kind = kind;
    r->graphs[r->ngraphs].M = M;
    r->graphs[r->ngraphs++].exec = ex;
    M5C(cuGraphLaunch(ex, r->s));
}

// Run routed MoE branch on stream `st`: gate + down_proj -> route -> w1_tc -> w2_{sparse|tc} -> lat_norm -> up_proj
static inline void m5_run_routed_moe(LinferMistral5 *r, void *st, const Lmn5BlockOffsets *bo, Dev sc_in_f32, int M) {
    Dev B = r->G;
    m5_linear_bf16(r, st, B + bo->moe_gate_bf16, sc_in_f32, r->d_moe_logits, LMN5_EXPERTS, LMN5_HIDDEN, M, 0);
    m5_linear_bf16(r, st, B + bo->moe_down_bf16, sc_in_f32, r->d_moe_lat_in, LMN5_LATENT, LMN5_HIDDEN, M, 0);

    M5GO(st, moe_route_quant, M, 1, 256,
         M5A(r->d_moe_logits), M5A(B + bo->moe_router_biases), M5A(r->d_moe_lat_in),
         M5A(r->d_moe_top_ids), M5A(r->d_moe_top_w),
         M5A(r->d_moe_lat_q), M5A(r->d_moe_lat_s), M5A(r->d_moe_lat_out),
         M5FL(r->router_tau), M5I(M));

    M5GO(st, moe_build_dispatch, 1, 1, 256,
         M5A(r->d_moe_top_ids), M5A(r->d_moe_top_w),
         M5A(r->d_moe_cnt), M5A(r->d_moe_off), M5A(r->d_moe_act), M5A(r->d_moe_nact),
         M5A(r->d_moe_ptok), M5A(r->d_moe_pw), M5I(M));

    int max_act = M * LMN5_TOPK < LMN5_EXPERTS ? M * LMN5_TOPK : LMN5_EXPERTS;
    const int few = M < 64 ? M : 64; // experts with more tokens run moe_w2_wide
    int need_tc_w2 = (M > 64) ? 2 : ((M > 4) ? 1 : 0);

    if (M <= 16) {
        M5GO(st, moe_w1_tc, 64, max_act, 128,
             M5A(B + bo->moe_exp_w1_w), M5A(B + bo->moe_exp_w1_s),
             M5A(r->d_moe_lat_q), M5A(r->d_moe_lat_s),
             M5A(r->d_moe_act), M5A(r->d_moe_off), M5A(r->d_moe_cnt), M5A(r->d_moe_ptok),
             M5A(r->d_moe_interm_f), M5A(r->d_moe_interm_q), M5A(r->d_moe_interm_s), M5I(need_tc_w2));
    } else {
        M5GO(st, moe_w1_prefill_tc, 32, max_act, 256,
             M5A(B + bo->moe_exp_w1_w), M5A(B + bo->moe_exp_w1_s),
             M5A(r->d_moe_lat_q), M5A(r->d_moe_lat_s),
             M5A(r->d_moe_act), M5A(r->d_moe_off), M5A(r->d_moe_cnt), M5A(r->d_moe_ptok),
             M5A(r->d_moe_interm_f), M5A(r->d_moe_interm_q), M5A(r->d_moe_interm_s), M5I(need_tc_w2));
    }

    if (!need_tc_w2) {
        M5GO(st, moe_w2_sparse, 8, max_act, 192,
             M5A(B + bo->moe_exp_w2_w), M5A(B + bo->moe_exp_w2_s),
             M5A(r->d_moe_interm_f),
             M5A(r->d_moe_act), M5A(r->d_moe_off), M5A(r->d_moe_cnt),
             M5A(r->d_moe_ptok), M5A(r->d_moe_pw), M5A(r->d_moe_lat_out));
    } else if (M <= 64) {
        // Hybrid: experts with 1..4 tokens use 8-way K-split zero-skip sparse w2; experts with >= 5 tokens use Tensor Core w2!
        M5GO(st, moe_w2_sparse, 8, max_act, 192,
             M5A(B + bo->moe_exp_w2_w), M5A(B + bo->moe_exp_w2_s),
             M5A(r->d_moe_interm_f),
             M5A(r->d_moe_act), M5A(r->d_moe_off), M5A(r->d_moe_cnt),
             M5A(r->d_moe_ptok), M5A(r->d_moe_pw), M5A(r->d_moe_lat_out));
        M5GO(st, moe_w2_tc, 6, max_act, 256,
             M5A(B + bo->moe_exp_w2_w), M5A(B + bo->moe_exp_w2_s),
             M5A(r->d_moe_interm_q), M5A(r->d_moe_interm_s),
             M5A(r->d_moe_act), M5A(r->d_moe_off), M5A(r->d_moe_cnt),
             M5A(r->d_moe_ptok), M5A(r->d_moe_pw), M5A(r->d_moe_lat_out), M5I(5), M5I(M));
    } else {
        // Prefill (M > 64): run 100% sm_121a FP4 Tensor Cores across all active experts!
        M5GO(st, moe_w2_tc, 6, max_act, 256,
             M5A(B + bo->moe_exp_w2_w), M5A(B + bo->moe_exp_w2_s),
             M5A(r->d_moe_interm_q), M5A(r->d_moe_interm_s),
             M5A(r->d_moe_act), M5A(r->d_moe_off), M5A(r->d_moe_cnt),
             M5A(r->d_moe_ptok), M5A(r->d_moe_pw), M5A(r->d_moe_lat_out), M5I(1), M5I(few));
        if (few < M) M5GO(st, moe_w2_wide, 6, max_act, 512,
             M5A(B + bo->moe_exp_w2_w), M5A(B + bo->moe_exp_w2_s),
             M5A(r->d_moe_interm_q), M5A(r->d_moe_interm_s),
             M5A(r->d_moe_act), M5A(r->d_moe_off), M5A(r->d_moe_cnt),
             M5A(r->d_moe_ptok), M5A(r->d_moe_pw), M5A(r->d_moe_lat_out));
    }

    M5GO(st, moe_norm, M, 1, 256,
         M5A(r->d_moe_lat_out), M5A(B + bo->moe_lat_norm), M5A(r->d_moe_lat_norm), M5FL(1e-5f), M5I(M));
    m5_linear_bf16(r, st, B + bo->moe_up_bf16, r->d_moe_lat_norm, r->d_routed_out, LMN5_HIDDEN, LMN5_LATENT, M, 0);
}

// Run DSA Sparse MQA on stream `st` (works for both 8 trunk FP8-KV layers and 1 MTP BF16-KV layer!)
// `cache_only`: write the tokens' keys and values and stop, d_mix_out is then not valid
static inline void m5_run_dsa(LinferMistral5 *r, void *st, const Lmn5BlockOffsets *bo,
                              Dev norm_f, Dev norm_q, Dev norm_s,
                              Dev kv_fp8, Dev kv_s, Dev kv_bf16, Dev ik_fp8, Dev ik_s,
                              int is_fp8_kv, int max_seq_hint, int M, int cache_only) {
    Dev B = r->G, zero = 0;
    m5_linear_mxfp8(r, st, B + bo->mix_qkv_w, B + bo->mix_qkv_s, norm_q, norm_s, r->d_qkvg, 4608, LMN5_HIDDEN, M, 0);

    M5GO(st, layernorm_q, M, 1, 256,
         M5A(norm_f), M5A(B + bo->dsa_q_norm_w), M5A(B + bo->dsa_q_norm_b),
         M5A(zero), M5A(r->d_ffn_q), M5A(r->d_ffn_s), M5I(LMN5_HIDDEN), M5FL(1e-6f), M5I(M));
    m5_linear_mxfp8(r, st, B + bo->dsa_wqb_w, B + bo->dsa_wqb_s, r->d_ffn_q, r->d_ffn_s, r->d_dsa_iq, 512, LMN5_HIDDEN, M, 0);
    m5_linear_bf16(r, st, B + bo->dsa_wkw_bf16, norm_f, r->d_dsa_ikw, 132, LMN5_HIDDEN, M, 0);

    M5GO(st, dsa_cache_write, M, 1, 128,
         M5A(r->d_qkvg), M5A(r->d_dsa_iq), M5A(r->d_dsa_ikw),
         M5A(B + bo->dsa_k_norm_w), M5A(B + bo->dsa_k_norm_b),
         M5A(kv_fp8), M5A(kv_s), M5A(kv_bf16),
         M5A(ik_fp8), M5A(ik_s), M5A(r->d_dsa_iq8), M5A(r->d_dsa_iw),
         M5A(r->d_pos), M5I(r->maxpos), M5I(is_fp8_kv), M5I(M));
    if (cache_only) return;

    // Score & top-2048 in sub-batches of score_rows_cap so prefill M=256 never needs 256*64K*4B = 64MB*8!
    int score_grid_x = (max_seq_hint + 127) / 128;
    if (score_grid_x < 1) score_grid_x = 1;
    for (int m0 = 0; m0 < M; m0 += r->score_rows_cap) {
        int mb = (M - m0 < r->score_rows_cap) ? (M - m0) : r->score_rows_cap;
        Dev pos_sub  = r->d_pos + (uint64_t)m0 * sizeof(M5SlotPosH);
        Dev iq8_sub  = r->d_dsa_iq8 + (uint64_t)m0 * 512;
        Dev iw_sub   = r->d_dsa_iw + (uint64_t)m0 * 16;
        Dev topk_sub = r->d_dsa_topk + (uint64_t)m0 * 2048 * 4;
        if (max_seq_hint > 2048) {
            M5GO(st, dsa_scores, score_grid_x, mb, 256,
                 M5A(iq8_sub), M5A(iw_sub), M5A(ik_fp8), M5A(ik_s),
                 M5A(pos_sub), M5A(r->d_dsa_scores), M5I(r->maxpos), M5I(r->maxpos), M5I(mb));
        }
        M5GO(st, dsa_topk, mb, 1, 256,
             M5A(r->d_dsa_scores), M5A(pos_sub), M5A(topk_sub), M5I(r->maxpos), M5I(mb));
    }

    if (M <= 8) {
        M5GO(st, dsa_mqa, 16, M, 128,
             M5A(r->d_qkvg), M5A(r->d_dsa_topk),
             M5A(kv_fp8), M5A(kv_s), M5A(kv_bf16),
             M5A(r->d_pos), M5A(r->d_mix_q), M5A(r->d_mix_s),
             M5I(r->maxpos), M5I(is_fp8_kv), M5I(M));
    } else {
        M5GO(st, dsa_mqa_batch, 1, M, 128,
             M5A(r->d_qkvg), M5A(r->d_dsa_topk),
             M5A(kv_fp8), M5A(kv_s), M5A(kv_bf16),
             M5A(r->d_pos), M5A(r->d_mix_q), M5A(r->d_mix_s),
             M5I(r->maxpos), M5I(is_fp8_kv), M5I(M));
    }

    m5_linear_mxfp8(r, st, B + bo->mix_wo_w, B + bo->mix_wo_s, r->d_mix_q, r->d_mix_s, r->d_mix_out, LMN5_HIDDEN, 4096, M, 0);
}

// Forward pass through all 40 fused Wide-Residual trunk blocks!
// - seq_mode = 1: M tokens are consecutive positions of slot 0 (prefill or single-stream verify)
// - seq_mode = 0: M tokens belong to independent parallel chat slots (d_pos[m].slot)
// - save_snaps = 1: snapshot GDP states at each step t = 0..M-1 for speculative rollback
static inline void m5_trunk_forward(LinferMistral5 *r, int M, int seq_mode, int save_snaps,
                                    int max_seq_hint, Dev vis_emb, Dev vis_map,
                                    int eval_last_only, int want_full_logits) {
    Dev B = r->G, zero = 0;

    M5GO(r->s, embed_streams, M, 1, 256,
         M5A(B + r->hdr.off_tok_emb_bf16), M5A(r->d_tokens),
         M5A(vis_emb), M5A(vis_map), M5A(r->d_streams), M5I(M));

    // Initial Wide-Residual read for Block 0
    const Lmn5BlockOffsets *b0 = &r->blks[0];
    Dev b0_rl2 = ((b0->ffn_kind & LMN5_KIND_MASK) == LMN5_FFN_LATENT_MOE) ? (B + b0->moe_sc_read_logit) : 0;
    Dev b0_nw2 = ((b0->ffn_kind & LMN5_KIND_MASK) == LMN5_FFN_LATENT_MOE) ? (B + b0->moe_sc_norm) : 0;
    M5GO(r->s, wide_write_read, M, 1, 256,
         M5A(r->d_streams), M5A(zero), M5A(zero), M5A(zero), M5A(zero), M5A(zero), M5A(r->d_alpha),
         M5A(B + b0->attn_read_logit), M5A(B + b0->attn_norm),
         M5A(r->d_norm1_f), M5A(r->d_norm1_q), M5A(r->d_norm1_s),
         M5A(b0_rl2), M5A(b0_nw2), M5A(r->d_norm2_f), M5A(zero), M5A(zero),
         M5I(0), M5I(M));

    for (int bi = 0; bi < LMN5_NUM_BLOCKS; ++bi) {
        const Lmn5BlockOffsets *bo = &r->blks[bi];
        uint32_t mkind = bo->mixer_kind & LMN5_KIND_MASK;
        uint32_t fkind = bo->ffn_kind & LMN5_KIND_MASK;
        int mix_fp4 = (bo->mixer_kind & LMN5_FLAG_MXFP4) != 0;
        int ffn_fp4 = (bo->ffn_kind & LMN5_FLAG_MXFP4) != 0;
        int is_moe = (fkind == LMN5_FFN_LATENT_MOE);
        int overlap = is_moe && r->use_moe_overlap && r->s_moe;

        if (overlap) {
            M5C(cuEventRecord(r->ev_fork, r->s));
            M5C(cuStreamWaitEvent(r->s_moe, r->ev_fork, 0));
            m5_run_routed_moe(r, r->s_moe, bo, r->d_norm2_f, M);
        }

        // Mixer (GDP or DSA) on main stream r->s
        if (mkind == LMN5_MIXER_GDP) {
            const int half = seq_mode && M > 16 && !save_snaps; // the products for fewer rows write 32-bit numbers
            int gi = r->gdp_idx[bi];
            m5_linear_mxfp(r, r->s, mix_fp4, B + bo->mix_qkv_w, B + bo->mix_qkv_s,
                           r->d_norm1_q, r->d_norm1_s, r->d_qkvg, 18432, LMN5_HIDDEN, M, half);
            m5_linear_bf16(r, r->s, B + bo->gdp_decay_beta, r->d_norm1_f, r->d_gdp_db, 96, LMN5_HIDDEN, M, 0);

            if (seq_mode && M > 8 && !save_snaps) {
                M5GO(r->s, gdp_conv_prefill, 24, M, 192,
                     M5A(r->d_qkvg), M5A(B + bo->gdp_conv1d), M5A(r->gdp_conv[gi]),
                     M5A(r->d_pos), M5A(r->d_gdp_conv_out), M5A(r->d_gdp_db),
                     M5A(B + bo->gdp_a_log), M5A(B + bo->gdp_dt_bias), M5I(M), M5I(half));
                M5GO(r->s, gdp_conv_state, (16896 + 255) / 256, 1, 256,
                     M5A(r->d_qkvg), M5A(r->gdp_conv[gi]), M5A(r->d_pos), M5I(M), M5I(half));
                M5GO(r->s, gdp_rec_prefill, 24, 4, 128,
                     M5A(r->d_gdp_conv_out), M5A(r->d_gdp_db),
                     M5A(B + bo->gdp_a_log), M5A(B + bo->gdp_dt_bias),
                     M5A(r->gdp_ssm[gi]), M5A(r->d_pos),
                     M5A(r->d_mix_out), M5I(M));
                M5GO(r->s, gdp_gate_q, M, 6, 256,
                     M5A(r->d_mix_out), M5A(r->d_qkvg), M5A(B + bo->gdp_o_norm),
                     M5A(r->d_mix_q), M5A(r->d_mix_s), M5I(M), M5I(half));
            } else {
                Dev snap_c = save_snaps ? r->gdp_snap_conv[gi] : 0;
                Dev snap_s = save_snaps ? r->gdp_snap_ssm[gi]  : 0;
                M5GO(r->s, gdp_conv, (16896 + 255) / 256, 1, 256,
                     M5A(r->d_qkvg), M5A(B + bo->gdp_conv1d), M5A(r->gdp_conv[gi]), M5A(snap_c),
                     M5A(r->d_pos), M5A(r->d_gdp_conv_out), M5I(M), M5I(seq_mode));
                M5GO(r->s, gdp_recurrence, 24, seq_mode ? 1 : M, 128,
                     M5A(r->d_gdp_conv_out), M5A(r->d_qkvg), M5A(r->d_gdp_db),
                     M5A(B + bo->gdp_a_log), M5A(B + bo->gdp_dt_bias), M5A(B + bo->gdp_o_norm),
                     M5A(r->gdp_ssm[gi]), M5A(snap_s), M5A(r->d_pos),
                     M5A(r->d_mix_q), M5A(r->d_mix_s), M5I(M), M5I(seq_mode));
            }

            m5_linear_mxfp(r, r->s, mix_fp4, B + bo->mix_wo_w, B + bo->mix_wo_s,
                           r->d_mix_q, r->d_mix_s, r->d_mix_out, LMN5_HIDDEN, 1536, M, M > 16);
        } else {
            int di = r->dsa_idx[bi];
            m5_run_dsa(r, r->s, bo, r->d_norm1_f, r->d_norm1_q, r->d_norm1_s,
                       r->dsa_kv[di], r->dsa_kvs[di], 0, r->dsa_ik[di], r->dsa_iks[di],
                       1, max_seq_hint, M, 0);
        }

        // Reversible refusal vector address for block `bi` (slot 0 = post-attn, slot 1 = post-ffn)
        Dev u_attn = B + r->hdr.off_refusal_dirs + (uint64_t)(bi * 2 + 0) * LMN5_HIDDEN * 4;
        Dev u_ffn  = B + r->hdr.off_refusal_dirs + (uint64_t)(bi * 2 + 1) * LMN5_HIDDEN * 4;

        if (fkind == LMN5_FFN_NONE) {
            // Write attention update + read next block (or final readout!)
            int is_last = (bi + 1 == LMN5_NUM_BLOCKS);
            const Lmn5BlockOffsets *nb = is_last ? NULL : &r->blks[bi + 1];
            Dev rl1 = is_last ? (B + r->hdr.off_readout_logit) : (B + nb->attn_read_logit);
            Dev nw1 = is_last ? (B + r->hdr.off_final_norm)    : (B + nb->attn_norm);
            Dev rl2 = (!is_last && (nb->ffn_kind & LMN5_KIND_MASK) == LMN5_FFN_LATENT_MOE) ? (B + nb->moe_sc_read_logit) : 0;
            Dev nw2 = (!is_last && (nb->ffn_kind & LMN5_KIND_MASK) == LMN5_FFN_LATENT_MOE) ? (B + nb->moe_sc_norm) : 0;
            Dev of1 = is_last ? r->d_final_h : r->d_norm1_f;
            Dev oq1 = is_last ? r->d_final_q : r->d_norm1_q;
            Dev os1 = is_last ? r->d_final_s : r->d_norm1_s;

            M5GO(r->s, wide_write_read, M, 1, 256,
                 M5A(r->d_streams), M5A(r->d_mix_out), M5A(zero),
                 M5A(B + bo->attn_write_logit), M5A(B + bo->attn_ret_logit),
                 M5A(u_attn), M5A(r->d_alpha),
                 M5A(rl1), M5A(nw1), M5A(of1), M5A(oq1), M5A(os1),
                 M5A(rl2), M5A(nw2), M5A(r->d_norm2_f), M5A(zero), M5A(zero),
                 M5I(mkind == LMN5_MIXER_GDP && M > 16 ? 3 : 1), M5I(M));
        } else {
            // Write attention update + read FFN norm into MXFP8 (d_norm1_q/s)
            M5GO(r->s, wide_write_read, M, 1, 256,
                 M5A(r->d_streams), M5A(r->d_mix_out), M5A(zero),
                 M5A(B + bo->attn_write_logit), M5A(B + bo->attn_ret_logit),
                 M5A(u_attn), M5A(r->d_alpha),
                 M5A(B + bo->ffn_read_logit), M5A(B + bo->ffn_norm),
                 M5A(zero), M5A(r->d_norm1_q), M5A(r->d_norm1_s),
                 M5A(zero), M5A(zero), M5A(zero), M5A(zero), M5A(zero),
                 M5I(mkind == LMN5_MIXER_GDP && M > 16 ? 3 : 1), M5I(M));

            int interm_d = (fkind == LMN5_FFN_DENSE) ? LMN5_DENSE_INTERM : LMN5_EXP_INTERM;
            m5_linear_mxfp(r, r->s, ffn_fp4, B + bo->ffn_w1_w, B + bo->ffn_w1_s,
                           r->d_norm1_q, r->d_norm1_s, r->d_ffn_mid, interm_d, LMN5_HIDDEN, M, M > 16);
            M5GO(r->s, clamped_relu2_q, M, (interm_d / 32 + 7) / 8, 256,
                 M5A(r->d_ffn_mid), M5A(r->d_ffn_q), M5A(r->d_ffn_s), M5I(interm_d), M5I(M), M5I(M > 16));
            m5_linear_mxfp(r, r->s, ffn_fp4, B + bo->ffn_w2_w, B + bo->ffn_w2_s,
                           r->d_ffn_q, r->d_ffn_s, r->d_shared_out, LMN5_HIDDEN, interm_d, M, M > 16);

            Dev extra_up = 0;
            if (is_moe) {
                if (overlap) {
                    M5C(cuEventRecord(r->ev_join, r->s_moe));
                    M5C(cuStreamWaitEvent(r->s, r->ev_join, 0));
                } else {
                    m5_run_routed_moe(r, r->s, bo, r->d_norm2_f, M);
                }
                extra_up = r->d_routed_out;
            }

            int is_last = (bi + 1 == LMN5_NUM_BLOCKS);
            const Lmn5BlockOffsets *nb = is_last ? NULL : &r->blks[bi + 1];
            Dev rl1 = is_last ? (B + r->hdr.off_readout_logit) : (B + nb->attn_read_logit);
            Dev nw1 = is_last ? (B + r->hdr.off_final_norm)    : (B + nb->attn_norm);
            Dev rl2 = (!is_last && (nb->ffn_kind & LMN5_KIND_MASK) == LMN5_FFN_LATENT_MOE) ? (B + nb->moe_sc_read_logit) : 0;
            Dev nw2 = (!is_last && (nb->ffn_kind & LMN5_KIND_MASK) == LMN5_FFN_LATENT_MOE) ? (B + nb->moe_sc_norm) : 0;
            Dev of1 = is_last ? r->d_final_h : r->d_norm1_f;
            Dev oq1 = is_last ? r->d_final_q : r->d_norm1_q;
            Dev os1 = is_last ? r->d_final_s : r->d_norm1_s;

            M5GO(r->s, wide_write_read, M, 1, 256,
                 M5A(r->d_streams), M5A(r->d_shared_out), M5A(extra_up),
                 M5A(B + bo->ffn_write_logit), M5A(B + bo->ffn_ret_logit),
                 M5A(u_ffn), M5A(r->d_alpha),
                 M5A(rl1), M5A(nw1), M5A(of1), M5A(oq1), M5A(os1),
                 M5A(rl2), M5A(nw2), M5A(r->d_norm2_f), M5A(zero), M5A(zero),
                 M5I(M > 16 ? 3 : 1), M5I(M));
        }
    }

    if (eval_last_only == 2) return; // Non-tail prefill chunk: only d_final_h needed (for MTP catch-up)!

    // LM Head evaluation on either last row (prefill) or all M rows (verify / shared)
    int hm = eval_last_only ? 1 : M;
    int h_off = eval_last_only ? (M - 1) : 0;
    Dev hf = r->d_final_h + (uint64_t)h_off * LMN5_HIDDEN * 4;
    Dev hq = r->d_final_q + (uint64_t)h_off * LMN5_HIDDEN;
    Dev hs = r->d_final_s + (uint64_t)h_off * (LMN5_HIDDEN / 32);

    if (!want_full_logits && r->use_q2_head && hm <= M5_SNAP_MAX) {
        // more than 8 rows share one reading of the screen
        m5_launch(r, r->s, hm > 8 ? M5K_q2_screen_wide : M5K_q2_screen, 2048, 1, 256, (void *[]){
                  M5A(hf), M5A(B + r->hdr.off_q2_codes), M5A(B + r->hdr.off_q2_scales), M5A(r->d_logits), M5I(hm) });
        M5GO(r->s, q2_candidates, hm, 1, 256,
             M5A(r->d_logits), M5A(r->d_cand_ids), M5A(r->d_cand_cnt), M5I(hm));
        Dev pval = r->d_logits;
        Dev pidx = r->d_logits + (uint64_t)(M5_SNAP_MAX * 32 * 4);
        M5GO(r->s, rescore_argmax, 32, hm, 256,
             M5A(B + r->hdr.off_lm_head_w), M5A(B + r->hdr.off_lm_head_s), M5A(hf),
             M5A(r->d_cand_ids), M5A(r->d_cand_cnt), M5A(pval), M5A(pidx), M5I(hm));
        M5GO(r->s, rescore_pick, hm, 1, 32,
             M5A(pval), M5A(pidx), M5A(r->d_best_tok), M5I(hm));
    } else {
        m5_linear_mxfp8(r, r->s, B + r->hdr.off_lm_head_w, B + r->hdr.off_lm_head_s,
                        hq, hs, r->d_logits, LMN5_VOCAB, LMN5_HIDDEN, hm, 0);
        M5GO(r->s, argmax_full, hm, 1, 256,
             M5A(r->d_logits), M5A(r->d_best_tok), M5I(LMN5_VOCAB), M5I(hm));
    }
}

// Forward pass through built-in mtp_layers.0 (single-stream residual DSA + Shortcut LatentMoE + 40,704 shortlist head!)
// `emit_draft`: 0 only takes the tokens into the attention cache, 1 drafts after the last row, 2 after every row
static inline void m5_mtp_forward(LinferMistral5 *r, Dev target_h, int M, int max_seq_hint, int emit_draft) {
    Dev B = r->G, zero = 0;
    const Lmn5MtpOffsets *mo = &r->mtp_off;
    const Lmn5BlockOffsets *bo = &mo->blk;

    M5GO(r->s, mtp_concat_norm_q, M, 1, 256,
         M5A(B + r->hdr.off_tok_emb_bf16), M5A(r->d_tokens), M5A(target_h),
         M5A(B + mo->norm_e), M5A(B + mo->norm_h),
         M5A(r->d_mtp_in_q), M5A(r->d_mtp_in_s), M5I(M));

    // x = mtp_linear([e || h]) -> d_mtp_h
    m5_linear_mxfp8(r, r->s, B + mo->linear_w, B + mo->linear_s,
                    r->d_mtp_in_q, r->d_mtp_in_s, r->d_mtp_h, LMN5_HIDDEN, 6144, M, 0);

    // attention_norm(d_mtp_h) -> d_norm1_{f,q,s}
    M5GO(r->s, rmsnorm_q, M, 1, 256,
         M5A(r->d_mtp_h), M5A(zero), M5A(zero), M5A(B + bo->attn_norm),
         M5A(r->d_norm1_f), M5A(r->d_norm1_q), M5A(r->d_norm1_s),
         M5I(LMN5_HIDDEN), M5FL(1e-5f), M5I(M));

    // DSA Sparse MQA (BF16 KV cache!)
    m5_run_dsa(r, r->s, bo, r->d_norm1_f, r->d_norm1_q, r->d_norm1_s,
               0, 0, r->mtp_kv_bf16, r->mtp_ik, r->mtp_iks, 0, max_seq_hint, M, !emit_draft);
    if (!emit_draft) return; // later drafts read only this layer's keys and values of these tokens, nothing else of this pass

    // d_mtp_h += d_mix_out, then shortcut_moe_pre_norm(d_mtp_h) -> d_norm2_f AND ffn_norm(d_mtp_h) -> d_norm1_{q,s}
    M5GO(r->s, rmsnorm_q, M, 1, 256,
         M5A(r->d_mtp_h), M5A(r->d_mix_out), M5A(zero), M5A(B + bo->moe_sc_norm),
         M5A(r->d_norm2_f), M5A(zero), M5A(zero), M5I(LMN5_HIDDEN), M5FL(1e-5f), M5I(M));
    M5GO(r->s, rmsnorm_q, M, 1, 256,
         M5A(r->d_mtp_h), M5A(zero), M5A(zero), M5A(B + bo->ffn_norm),
         M5A(zero), M5A(r->d_norm1_q), M5A(r->d_norm1_s), M5I(LMN5_HIDDEN), M5FL(1e-5f), M5I(M));

    int overlap = r->use_moe_overlap && r->s_moe;
    if (overlap) {
        M5C(cuEventRecord(r->ev_fork, r->s));
        M5C(cuStreamWaitEvent(r->s_moe, r->ev_fork, 0));
        m5_run_routed_moe(r, r->s_moe, bo, r->d_norm2_f, M);
    } else {
        m5_run_routed_moe(r, r->s, bo, r->d_norm2_f, M);
    }

    // Shared expert on r->s
    int mtp_ffn_fp4 = (bo->ffn_kind & LMN5_FLAG_MXFP4) != 0;
    m5_linear_mxfp(r, r->s, mtp_ffn_fp4, B + bo->ffn_w1_w, B + bo->ffn_w1_s,
                   r->d_norm1_q, r->d_norm1_s, r->d_ffn_mid, LMN5_EXP_INTERM, LMN5_HIDDEN, M, 0);
    M5GO(r->s, clamped_relu2_q, M, (LMN5_EXP_INTERM / 32 + 7) / 8, 256,
         M5A(r->d_ffn_mid), M5A(r->d_ffn_q), M5A(r->d_ffn_s), M5I(LMN5_EXP_INTERM), M5I(M), M5I(0));
    m5_linear_mxfp(r, r->s, mtp_ffn_fp4, B + bo->ffn_w2_w, B + bo->ffn_w2_s,
                   r->d_ffn_q, r->d_ffn_s, r->d_shared_out, LMN5_HIDDEN, LMN5_EXP_INTERM, M, 0);

    if (overlap) {
        M5C(cuEventRecord(r->ev_join, r->s_moe));
        M5C(cuStreamWaitEvent(r->s, r->ev_join, 0));
    }

    // d_mtp_h += d_shared_out + d_routed_out -> mtp_norm -> d_norm1_{q,s}
    // Note: d_mtp_h keeps the un-normed post-layer hidden state (matching Eagle3/Megatron MTP chaining!)
    M5GO(r->s, rmsnorm_q, M, 1, 256,
         M5A(r->d_mtp_h), M5A(r->d_shared_out), M5A(r->d_routed_out), M5A(B + mo->final_norm),
         M5A(zero), M5A(r->d_norm1_q), M5A(r->d_norm1_s),
         M5I(LMN5_HIDDEN), M5FL(1e-5f), M5I(M));

    if (emit_draft) {
        // When M > 1 during initial catch-up + draft, only the last row (or all M rows in parallel mode) needs draft argmax!
        int dm = (emit_draft == 2) ? M : 1;
        int doff = (emit_draft == 2) ? 0 : (M - 1);
        Dev dq = r->d_norm1_q + (uint64_t)doff * LMN5_HIDDEN;
        Dev ds = r->d_norm1_s + (uint64_t)doff * (LMN5_HIDDEN / 32);
        M5GO(r->s, mtp_shortlist_part, M5_SHORT_PART, dm, 256,
             M5A(B + r->hdr.off_lm_head_w), M5A(B + r->hdr.off_lm_head_s),
             M5A(B + r->hdr.off_shortlist_ids), M5A(dq), M5A(ds),
             M5A(r->d_mtp_part_v), M5A(r->d_mtp_part_i), M5A(r->d_mtp_part_s),
             M5I(LMN5_SHORTLIST), M5I(dm));
        M5GO(r->s, mtp_shortlist_pick, dm, 1, 128,
             M5A(r->d_mtp_part_v), M5A(r->d_mtp_part_i), M5A(r->d_mtp_part_s),
             M5A(r->d_best_tok), M5A(r->d_best_prob), M5I(M5_SHORT_PART), M5I(dm));
    }
}

static inline int m5_alloc_state_buffers(LinferMistral5 *r, int nslots) {
    for (int g = 0; g < 32; ++g) {
        if (r->gdp_conv[g]) r->cuMemFree_v2(r->gdp_conv[g]);
        if (r->gdp_ssm[g])  r->cuMemFree_v2(r->gdp_ssm[g]);
        r->gdp_conv[g] = m5_alloc(r, (size_t)nslots * 16896 * 3 * 2);
        r->gdp_ssm[g]  = m5_alloc(r, (size_t)nslots * 24 * 64 * 128 * 4);
    }
    for (int d = 0; d < 8; ++d) {
        if (r->dsa_kv[d])  r->cuMemFree_v2(r->dsa_kv[d]);
        if (r->dsa_kvs[d]) r->cuMemFree_v2(r->dsa_kvs[d]);
        if (r->dsa_ik[d])  r->cuMemFree_v2(r->dsa_ik[d]);
        if (r->dsa_iks[d]) r->cuMemFree_v2(r->dsa_iks[d]);
        r->dsa_kv[d]  = m5_alloc(r, (size_t)nslots * r->maxpos * 512);
        r->dsa_kvs[d] = m5_alloc(r, (size_t)nslots * r->maxpos * 4);
        r->dsa_ik[d]  = m5_alloc(r, (size_t)nslots * r->maxpos * 128);
        r->dsa_iks[d] = m5_alloc(r, (size_t)nslots * r->maxpos);
    }
    if (r->mtp_kv_bf16) r->cuMemFree_v2(r->mtp_kv_bf16);
    if (r->mtp_ik)      r->cuMemFree_v2(r->mtp_ik);
    if (r->mtp_iks)     r->cuMemFree_v2(r->mtp_iks);
    r->mtp_kv_bf16 = m5_alloc(r, (size_t)nslots * r->maxpos * 512 * 2);
    r->mtp_ik      = m5_alloc(r, (size_t)nslots * r->maxpos * 128);
    r->mtp_iks     = m5_alloc(r, (size_t)nslots * r->maxpos);
    r->num_slots_alloc = nslots;
    // Invalidate captured graphs because state base pointers moved!
    for (int i = 0; i < r->ngraphs; ++i) if (r->graphs[i].exec) r->cuGraphDestroy(r->graphs[i].exec);
    r->ngraphs = 0;
    return r->err[0] ? EIO : 0;
}

static inline int linfer_m5_close(LinferMistral5 *r) {
    if (!r) return 0;
    if (r->ctx) {
        r->cuCtxPushCurrent_v2(r->ctx);
        for (int i = 0; i < r->ngraphs; ++i) if (r->graphs[i].exec) r->cuGraphDestroy(r->graphs[i].exec);
        if (r->ev_fork && r->cuEventDestroy_v2) r->cuEventDestroy_v2(r->ev_fork);
        if (r->ev_join && r->cuEventDestroy_v2) r->cuEventDestroy_v2(r->ev_join);
        if (r->mapped_host && r->cuMemFreeHost) r->cuMemFreeHost(r->mapped_host);
        if (r->h_stage && r->cuMemFreeHost)     r->cuMemFreeHost(r->h_stage);
        if (r->h_logits && r->cuMemFreeHost)    r->cuMemFreeHost(r->h_logits);
    }
    int rc = r->ctx ? r->cuCtxDestroy_v2(r->ctx) : 0;
    if (r->lib) dlclose(r->lib);
    for (int i = 0; i < M5_KEPT; ++i) free(r->kept[i].tok);
    free(r->hist);
    free(r);
    return rc ? EIO : 0;
}

static inline int m5_parse_int(const char *s, int def_val) {
    if (!s || !*s) return def_val;
    int sign = 1, v = 0;
    if (*s == '-') { sign = -1; ++s; }
    if (*s < '0' || *s > '9') return def_val;
    while (*s >= '0' && *s <= '9' && v < 10000000) { v = v * 10 + (*s - '0'); ++s; }
    return sign * v;
}

static inline float m5_parse_f32(const char *s) {
    if (!s || !*s) return 0.0f;
    float sign = 1.0f, v = 0.0f, frac = 0.1f;
    if (*s == '-') { sign = -1.0f; ++s; }
    while (*s >= '0' && *s <= '9') { v = v * 10.0f + (float)(*s - '0'); ++s; }
    if (*s == '.') {
        ++s;
        while (*s >= '0' && *s <= '9') { v += (float)(*s - '0') * frac; frac *= 0.1f; ++s; }
    }
    return sign * v;
}

static inline int linfer_m5_open(LinferMistral5 **out, const char *model_path) {
    LinferMistral5 *r = (LinferMistral5 *)calloc(1, sizeof(*r));
    *out = r;
    if (!r) return ENOMEM;

    const char *env_mp = getenv("LINFER_MAX_CONTEXT");
    if (!env_mp) env_mp = getenv("LINFER_MAXPOS");
    int mp_parsed = m5_parse_int(env_mp, M5_DEFAULT_MP);
    r->maxpos = (mp_parsed >= 2048) ? mp_parsed : M5_DEFAULT_MP;
    const char *env_zc = getenv("LINFER_ZERO_COPY");
    r->zero_copy = (env_zc && m5_parse_int(env_zc, 0) != 0) ? 1 : 0;
    const char *env_ov = getenv("LINFER_M5_OVERLAP");
    r->use_moe_overlap = (!env_ov || m5_parse_int(env_ov, 1) != 0) ? 1 : 0;
    const char *env_q2 = getenv("LINFER_M5_Q2_HEAD");
    r->use_q2_head = (!env_q2 || m5_parse_int(env_q2, 1) != 0) ? 1 : 0;
    const char *env_cnw = getenv("LINFER_M5_CN_WIDTH");
    int cnw_parsed = m5_parse_int(env_cnw, 2);
    r->par_cn_width = (cnw_parsed >= 1 && cnw_parsed <= 4) ? cnw_parsed : 2;
    const char *env_tau = getenv("LINFER_ROUTER_TAU");
    r->router_tau = env_tau ? m5_parse_f32(env_tau) : 0.0f;

    const char *env_re = getenv("LINFER_REUSE_MIB");
    r->kept_cap = 1024; // MiB
    if (env_re && *env_re) {
        const char *q = env_re;
        for (r->kept_cap = 0; *q >= '0' && *q <= '9' && r->kept_cap <= 65536; ++q) r->kept_cap = r->kept_cap * 10 + (uint64_t)(*q - '0');
        if (*q || r->kept_cap > 65536) return M5F(r, "LINFER_REUSE_MIB must be 0 to 65536");
    }
    r->kept_cap <<= 20;

    r->hist = (int32_t *)calloc((size_t)r->maxpos + 64, sizeof(int32_t));
    if (!r->hist) return M5F(r, "out of host memory");

    // 1. Validate .lmn5 header & metadata
    int fd = open(model_path, O_RDONLY | O_CLOEXEC);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0 || (uint64_t)st.st_size < 32768) {
        if (fd >= 0) close(fd);
        return M5F(r, "%.100s: cannot read .lmn5", model_path);
    }
    if (lvit_pread_full(fd, &r->hdr, sizeof(r->hdr), 0) != 0 ||
        r->hdr.magic != LMN5_MAGIC || r->hdr.version != LMN5_VERSION ||
        r->hdr.total_bytes != (uint64_t)st.st_size || r->hdr.num_blocks != LMN5_NUM_BLOCKS) {
        close(fd);
        return M5F(r, "%.100s: invalid LMN5 v1 header", model_path);
    }
    if (lvit_pread_full(fd, r->blks, sizeof(r->blks), r->hdr.off_blocks_meta) != 0 ||
        lvit_pread_full(fd, &r->mtp_off, sizeof(r->mtp_off), r->hdr.off_mtp_meta) != 0 ||
        lvit_pread_full(fd, &r->vit_off, sizeof(r->vit_off), r->hdr.off_vit_meta) != 0) {
        close(fd);
        return M5F(r, "%.100s: truncated LMN5 metadata", model_path);
    }

    int ng = 0, nd = 0;
    for (int b = 0; b < LMN5_NUM_BLOCKS; ++b) {
        if ((r->blks[b].mixer_kind & LMN5_KIND_MASK) == LMN5_MIXER_GDP) { r->gdp_idx[b] = ng++; r->dsa_idx[b] = -1; }
        else { r->gdp_idx[b] = -1; r->dsa_idx[b] = nd++; }
    }
    if (ng != 32 || nd != 8) { close(fd); return M5F(r, "unexpected GDP/DSA block counts (%d/%d)", ng, nd); }

    // 2. Initialize CUDA Driver API + Blackwell sm_121a PTX module
    r->lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!r->lib) { close(fd); return M5F(r, "cannot open libcuda.so.1"); }
#define X(name, args) *(void **)&r->name = dlsym(r->lib, #name); if (!r->name) { close(fd); return M5F(r, "missing symbol %s", #name); }
    RDRIVER(X)
#undef X
    *(void **)&r->cuDeviceGetAttribute         = dlsym(r->lib, "cuDeviceGetAttribute");
    *(void **)&r->cuMemHostGetDevicePointer_v2 = dlsym(r->lib, "cuMemHostGetDevicePointer_v2");
    *(void **)&r->cuMemFreeHost                = dlsym(r->lib, "cuMemFreeHost");
    *(void **)&r->cuMemFree_v2                 = dlsym(r->lib, "cuMemFree_v2");
    if (!r->cuMemFree_v2) r->kept_cap = 0;
    *(void **)&r->cuModuleUnload               = dlsym(r->lib, "cuModuleUnload");
    *(void **)&r->cuEventCreate                = dlsym(r->lib, "cuEventCreate");
    *(void **)&r->cuEventDestroy_v2            = dlsym(r->lib, "cuEventDestroy_v2");
    *(void **)&r->cuEventRecord                = dlsym(r->lib, "cuEventRecord");
    *(void **)&r->cuStreamWaitEvent            = dlsym(r->lib, "cuStreamWaitEvent");

    int dev = 0;
    M5C(cuInit(0));
    M5C(cuDeviceGet(&dev, 0));
    // Flag 0x08 = CU_CTX_MAP_HOST so unified LPDDR5X zero-copy mapping works!
    M5C(cuCtxCreate_v2(&r->ctx, 0x08u, dev));
    M5C(cuStreamCreate(&r->s, 1u)); // non-blocking
    if (r->use_moe_overlap && r->cuEventCreate && r->cuEventRecord && r->cuStreamWaitEvent) {
        M5C(cuStreamCreate(&r->s_moe, 1u));
        M5C(cuEventCreate(&r->ev_fork, 0x02u)); // CU_EVENT_DISABLE_TIMING
        M5C(cuEventCreate(&r->ev_join, 0x02u));
    }

    M5C(cuModuleLoadData(&r->mod, linfer_mistral5_ptx));
#define X(id, name) if (!r->err[0]) M5C(cuModuleGetFunction(&r->k[M5K_##id], r->mod, name));
    M5_KERNELS(X)
#undef X
    if (r->err[0]) { close(fd); return m5_leave(r); }

    // 3. Load .lmn5 into unified LPDDR5X via 8-thread parallel pread + POSIX_FADV_DONTNEED
    size_t fsz = (size_t)st.st_size;
    int mapped_ok = 0;
    if (r->zero_copy && r->cuMemHostGetDevicePointer_v2) {
        void *hp = NULL;
        if (r->cuMemHostAlloc(&hp, fsz, 0x02u /* CU_MEMHOSTALLOC_DEVICEMAP */) == 0 && hp) {
            if (r->cuMemHostGetDevicePointer_v2(&r->G, hp, 0) == 0 && r->G) {
                r->mapped_host = hp;
                RPreadPool pool = { fd, (uint8_t *)hp, 0, fsz, 32 << 20, 0, 0, PTHREAD_MUTEX_INITIALIZER };
                pthread_t th[8];
                for (int i = 0; i < 8; ++i) pthread_create(&th[i], NULL, r_pread_worker, &pool);
                for (int i = 0; i < 8; ++i) pthread_join(th[i], NULL);
                if (pool.bad) M5F(r, "%.100s: short parallel pread", model_path);
                mapped_ok = 1;
            } else if (r->cuMemFreeHost) {
                r->cuMemFreeHost(hp);
            }
        }
    }
    if (!mapped_ok && !r->err[0]) {
        M5C(cuMemAlloc_v2(&r->G, fsz));
        size_t PB = 256 << 20;
        uint8_t *pbuf = (uint8_t *)malloc(PB);
        if (!pbuf) { close(fd); return M5F(r, "out of staging memory"); }
        for (size_t o = 0; o < fsz && !r->err[0]; o += PB) {
            size_t n = (fsz - o < PB) ? (fsz - o) : PB;
            RPreadPool pool = { fd, pbuf, o, n, 32 << 20, 0, 0, PTHREAD_MUTEX_INITIALIZER };
            pthread_t th[8];
            for (int i = 0; i < 8; ++i) pthread_create(&th[i], NULL, r_pread_worker, &pool);
            for (int i = 0; i < 8; ++i) pthread_join(th[i], NULL);
            if (pool.bad) { M5F(r, "%.100s: short read", model_path); break; }
            M5C(cuMemcpyHtoD_v2(r->G + o, pbuf, n));
        }
        free(pbuf);
        m5_settle(r);
    }
    close(fd);
    const char *env_st = getenv("LINFER_STEER_TABLE");
    if (env_st && *env_st && !r->err[0]) m5_steer_table(r, env_st);
    if (r->err[0]) return m5_leave(r);

    // 4. Allocate state & workspace buffers
    m5_alloc_state_buffers(r, 1);
    for (int g = 0; g < 32; ++g) {
        r->gdp_snap_conv[g] = m5_alloc(r, (size_t)M5_SNAP_MAX * 16896 * 3 * 2);
        r->gdp_snap_ssm[g]  = m5_alloc(r, (size_t)M5_SNAP_MAX * 24 * 64 * 128 * 4);
    }

    r->d_tokens      = m5_alloc(r, M5_CHUNK * 4);
    r->d_pos         = m5_alloc(r, M5_CHUNK * sizeof(M5SlotPosH));
    r->d_alpha       = m5_alloc(r, (size_t)M5_CHUNK * 4);
    r->d_streams     = m5_alloc(r, (size_t)M5_CHUNK * 3 * LMN5_HIDDEN * 2);
    r->d_norm1_f     = m5_alloc(r, (size_t)M5_CHUNK * LMN5_HIDDEN * 4);
    r->d_norm1_q     = m5_alloc(r, (size_t)M5_CHUNK * LMN5_HIDDEN);
    r->d_norm1_s     = m5_alloc(r, (size_t)M5_CHUNK * (LMN5_HIDDEN / 32));
    r->d_norm2_f     = m5_alloc(r, (size_t)M5_CHUNK * LMN5_HIDDEN * 4);
    r->d_norm2_q     = m5_alloc(r, (size_t)M5_CHUNK * LMN5_HIDDEN);
    r->d_norm2_s     = m5_alloc(r, (size_t)M5_CHUNK * (LMN5_HIDDEN / 32));
    r->d_qkvg        = m5_alloc(r, (size_t)M5_CHUNK * 18432 * 4);
    r->d_gdp_db      = m5_alloc(r, (size_t)M5_CHUNK * 96 * 4);
    r->d_gdp_conv_out= m5_alloc(r, (size_t)M5_CHUNK * 16896 * 4);
    r->d_mix_q       = m5_alloc(r, (size_t)M5_CHUNK * 4096);
    r->d_mix_s       = m5_alloc(r, (size_t)M5_CHUNK * 128);
    r->d_mix_out     = m5_alloc(r, (size_t)M5_CHUNK * LMN5_HIDDEN * 4);
    r->d_dsa_iq      = m5_alloc(r, (size_t)M5_CHUNK * 512 * 4);
    r->d_dsa_ikw     = m5_alloc(r, (size_t)M5_CHUNK * 132 * 4);
    r->d_dsa_iq8     = m5_alloc(r, (size_t)M5_CHUNK * 512);
    r->d_dsa_iw      = m5_alloc(r, (size_t)M5_CHUNK * 4 * 4);
    r->score_rows_cap= 256;
    r->d_dsa_scores  = m5_alloc(r, (size_t)r->score_rows_cap * r->maxpos * 4);
    r->d_dsa_topk    = m5_alloc(r, (size_t)M5_CHUNK * 2048 * 4);
    r->d_ffn_mid     = m5_alloc(r, (size_t)M5_CHUNK * LMN5_DENSE_INTERM * 4);
    r->d_ffn_q       = m5_alloc(r, (size_t)M5_CHUNK * LMN5_DENSE_INTERM);
    r->d_ffn_s       = m5_alloc(r, (size_t)M5_CHUNK * (LMN5_DENSE_INTERM / 32));
    r->d_shared_out  = m5_alloc(r, (size_t)M5_CHUNK * LMN5_HIDDEN * 4);

    r->d_moe_logits  = m5_alloc(r, (size_t)M5_CHUNK * LMN5_EXPERTS * 4);
    r->d_moe_lat_in  = m5_alloc(r, (size_t)M5_CHUNK * LMN5_LATENT * 4);
    r->d_moe_lat_q   = m5_alloc(r, (size_t)M5_CHUNK * LMN5_LATENT);
    r->d_moe_lat_s   = m5_alloc(r, (size_t)M5_CHUNK * (LMN5_LATENT / 32));
    r->d_moe_top_ids = m5_alloc(r, (size_t)M5_CHUNK * LMN5_TOPK * 4);
    r->d_moe_top_w   = m5_alloc(r, (size_t)M5_CHUNK * LMN5_TOPK * 4);
    r->d_moe_cnt     = m5_alloc(r, (LMN5_EXPERTS + 1) * 4);
    r->d_moe_off     = m5_alloc(r, (LMN5_EXPERTS + 1) * 4);
    r->d_moe_act     = m5_alloc(r, (LMN5_EXPERTS + 1) * 4);
    r->d_moe_nact    = m5_alloc(r, 16);
    r->d_moe_ptok    = m5_alloc(r, (size_t)M5_CHUNK * LMN5_TOPK * 4);
    r->d_moe_pw      = m5_alloc(r, (size_t)M5_CHUNK * LMN5_TOPK * 4);
    r->d_moe_interm_f= m5_alloc(r, (size_t)64 * LMN5_TOPK * LMN5_EXP_INTERM * 4);
    r->d_moe_interm_q= m5_alloc(r, (size_t)M5_CHUNK * LMN5_TOPK * LMN5_EXP_INTERM);
    r->d_moe_interm_s= m5_alloc(r, (size_t)M5_CHUNK * LMN5_TOPK * (LMN5_EXP_INTERM / 32));
    r->d_moe_lat_out = m5_alloc(r, (size_t)M5_CHUNK * LMN5_LATENT * 8);
    r->d_moe_lat_norm= m5_alloc(r, (size_t)M5_CHUNK * LMN5_LATENT * 4);
    r->d_routed_out  = m5_alloc(r, (size_t)M5_CHUNK * LMN5_HIDDEN * 4);

    r->d_final_h     = m5_alloc(r, (size_t)(M5_CHUNK + 1) * LMN5_HIDDEN * 4) + LMN5_HIDDEN * 4;
    r->d_final_q     = m5_alloc(r, (size_t)M5_CHUNK * LMN5_HIDDEN);
    r->d_final_s     = m5_alloc(r, (size_t)M5_CHUNK * (LMN5_HIDDEN / 32));
    r->d_logits      = m5_alloc(r, (size_t)M5_CHATS * M5_STEP * LMN5_VOCAB * 4);
    r->d_cand_ids    = m5_alloc(r, (size_t)M5_CHATS * M5_STEP * 2048 * 4);
    r->d_cand_cnt    = m5_alloc(r, (size_t)M5_CHATS * M5_STEP * 4);
    r->d_best_tok    = m5_alloc(r, M5_CHUNK * 4);
    r->d_best_prob   = m5_alloc(r, M5_CHUNK * 4);
    r->d_mtp_in_q    = m5_alloc(r, (size_t)M5_CHUNK * 6144);
    r->d_mtp_in_s    = m5_alloc(r, (size_t)M5_CHUNK * 192);
    r->d_mtp_h       = m5_alloc(r, (size_t)M5_CHUNK * LMN5_HIDDEN * 4);
    r->d_mtp_part_v  = m5_alloc(r, (size_t)M5_CHATS * M5_SHORT_PART * 4);
    r->d_mtp_part_i  = m5_alloc(r, (size_t)M5_CHATS * M5_SHORT_PART * 4);
    r->d_mtp_part_s  = m5_alloc(r, (size_t)M5_CHATS * M5_SHORT_PART * 4);

    void *h_stage = NULL;
    size_t h_sz = M5_STAGES * M5_STAGE_BYTES + M5_CHUNK * 4 + M5_CHUNK * 4 + M5_CHUNK * 4;
    M5C(cuMemHostAlloc(&h_stage, h_sz, 0));
    if (!r->err[0] && h_stage) {
        uint8_t *p = (uint8_t *)h_stage;
        r->h_stage    = p; p += M5_STAGES * M5_STAGE_BYTES;
        r->h_out_tok  = (int32_t *)p; p += M5_CHUNK * 4;
        r->h_out_prob = (float *)p; p += M5_CHUNK * 4;
        r->h_alpha    = memset(p, 0, M5_CHUNK * 4);
    }

    return m5_leave(r);
}

static inline int linfer_m5_reset(LinferMistral5 *r) {
    if (m5_enter(r)) return EIO;
    M5C(cuStreamSynchronize(r->s));
    r->len = r->verified = r->hpos = r->hoff = r->hcount = r->chain = r->mtpos = r->reused = 0;
    for (int g = 0; g < 32; ++g) {
        M5C(cuMemsetD8_v2(r->gdp_conv[g], 0, 16896 * 3 * 2));
        M5C(cuMemsetD8_v2(r->gdp_ssm[g],  0, 24 * 64 * 128 * 4));
    }
    m5_settle(r);
    return m5_leave(r);
}

static inline int m5_tokens_ok(LinferMistral5 *r, const int32_t *t, int n) {
    if (r->verified) { r->bad = "a step is still open"; return 0; }
    if (n > r->maxpos - r->len) {
        snprintf(r->bad_buf, sizeof r->bad_buf, "context limit of %d tokens", r->maxpos);
        r->bad = r->bad_buf;
        return 0;
    }
    for (int i = 0; i < n; ++i) {
        if (t[i] < 0 || t[i] >= LMN5_VOCAB) { r->bad = "token out of range"; return 0; }
    }
    return 1;
}

// Point h_tok and h_pos at memory that no pending copy reads.
static inline void m5_stage_next(LinferMistral5 *r) {
    if (r->staged == M5_STAGES) {
        M5C(cuStreamSynchronize(r->s));
        r->staged = 0;
    }
    uint8_t *p = r->h_stage + (size_t)r->staged++ * M5_STAGE_BYTES;
    r->h_tok = (int32_t *)p;
    r->h_pos = (M5SlotPosH *)(p + M5_CHUNK * 4);
}

static inline void m5_stage_seq(LinferMistral5 *r, const int32_t *tok, int pos0, int M, int slot) {
    m5_stage_next(r);
    memcpy(r->h_tok, tok, (size_t)M * 4);
    for (int i = 0; i < M; ++i) {
        r->h_pos[i].slot    = slot;
        r->h_pos[i].pos     = pos0 + i;
        r->h_pos[i].seq_len = pos0 + i + 1;
        r->h_pos[i].pad     = 0;
    }
    M5C(cuMemcpyHtoDAsync_v2(r->d_tokens, r->h_tok, (size_t)M * 4, r->s));
    M5C(cuMemcpyHtoDAsync_v2(r->d_pos, r->h_pos, (size_t)M * sizeof(M5SlotPosH), r->s));
}

// All state after k->n tokens, in one order: 0 counts the bytes, 1 saves into k->d, 2 loads from it. The same state as in linfer_m5_move.
// `row`: where the last hidden row is or shall be.
static inline uint64_t m5_kept_copy(LinferMistral5 *r, const M5Kept *k, int mode, Dev row) {
    const uint64_t n = (uint64_t)k->n;
    uint64_t at = 0;
#define KEPT(state, bytes) do { \
        const uint64_t b_ = (bytes); \
        if (mode) M5C(cuMemcpyDtoDAsync_v2(mode == 1 ? k->d + at : (state), mode == 1 ? (state) : k->d + at, b_, r->s)); \
        at += b_; \
    } while (0)
    for (int g = 0; g < 32; ++g) {
        KEPT(r->gdp_conv[g], 16896 * 3 * 2);
        KEPT(r->gdp_ssm[g], 24 * 64 * 128 * 4);
    }
    for (int d = 0; d < 8; ++d) {
        KEPT(r->dsa_kv[d], n * 512);
        KEPT(r->dsa_kvs[d], n * 4);
        KEPT(r->dsa_ik[d], n * 128);
        KEPT(r->dsa_iks[d], n);
    }
    if (k->mtp) {
        KEPT(r->mtp_kv_bf16, (n - 1) * 512 * 2);
        KEPT(r->mtp_ik, (n - 1) * 128);
        KEPT(r->mtp_iks, n - 1);
    }
    KEPT(row, LMN5_HIDDEN * 4);
#undef KEPT
    return at;
}

static inline void m5_kept_free(LinferMistral5 *r, M5Kept *k) {
    if (!k->d) return;
    M5C(cuStreamSynchronize(r->s));
    M5C(cuMemFree_v2(k->d));
    free(k->tok);
    *k = (M5Kept){ 0 };
}

// Keep the state at `len`. The least recently used ones make room. Without memory nothing is kept.
static inline M5Kept *m5_kept_save(LinferMistral5 *r, const int32_t *tok, int mtp) {
    const Dev row = r->d_final_h + (uint64_t)r->hoff * LMN5_HIDDEN * 4;
    M5Kept z = { .n = r->len, .mtp = mtp, .next = -1, .hoff = r->hoff, .alpha = r->alpha, .used = ++r->kept_clock };
    z.bytes = m5_kept_copy(r, &z, 0, row);
    if (z.bytes > r->kept_cap || r->err[0]) return NULL;
    M5Kept *to;
    for (;;) {
        M5Kept *old = NULL;
        uint64_t sum = z.bytes;
        to = NULL;
        for (int i = 0; i < M5_KEPT; ++i) {
            M5Kept *k = r->kept + i;
            if (!k->d) { to = k; continue; }
            sum += k->bytes;
            if (!old || k->used < old->used) old = k;
        }
        if (to && sum <= r->kept_cap) break;
        m5_kept_free(r, old);
        if (r->err[0]) return NULL;
    }
    if (!(z.tok = (int32_t *)malloc(4 * (size_t)z.n))) return NULL;
    if (r->cuMemAlloc_v2(&z.d, z.bytes)) { free(z.tok); return NULL; }
    memcpy(z.tok, tok, 4 * (size_t)z.n);
    *to = z;
    m5_kept_copy(r, to, 1, row);
    return to;
}

// The bits of a result do not depend on where a prompt is cut into pieces, except that pieces of up to 64 tokens run other kernels.
// So no piece is that short, unless the prompt is: then a kept state changes nothing but the time.
enum { M5_SHORT = 64 };
static inline int m5_piece(int left, int most) {
    if (left <= most) return left;
    return left - most > M5_SHORT ? most : left - M5_SHORT - 1;
}

static inline int m5_busy(const LinferMistral5 *r) {
    for (int i = 0; i < r->chats; ++i) if (r->chat[i].used) return 1;
    return 0;
}

// The longest kept start of this prompt with the same strength that leaves nothing or a whole piece to run, NULL if none.
// `fork`: how many tokens this prompt shares with another kept one, if it is worth a cut there; otherwise 0.
static inline M5Kept *m5_kept_find(LinferMistral5 *r, const int32_t *tok, int n, int mtp, int *fork) {
    M5Kept *best = NULL;
    *fork = 0;
    for (int i = 0; i < M5_KEPT; ++i) {
        M5Kept *k = r->kept + i;
        int same = 0;
        if (!k->d || (mtp && !k->mtp) || k->alpha != r->alpha) continue;
        while (same < k->n && same < n && k->tok[same] == tok[same]) ++same;
        if (same == k->n && (n == k->n ? k->next >= 0 : n - k->n > M5_SHORT)) { if (!best || k->n > best->n) best = k; }
        else if (n - same > M5_SHORT && same > *fork) *fork = same;
    }
    if (*fork < (best ? best->n : 0) + M5_KEPT_MIN) *fork = 0;
    return best;
}

// Reset, run the prompt, return the token after it. A start that an earlier prompt shares is loaded instead.
// Prompts with images are always run in full: their tokens do not name the image.
static inline int linfer_m5_prefill_ext(LinferMistral5 *r, const int32_t *tok, int n,
                                        Dev vis_emb, const int32_t *host_vis_map,
                                        int mtp, uint32_t alpha_bits, int32_t *next) {
    if (n < 1) return EINVAL;
    if (linfer_m5_reset(r) || m5_enter(r)) return EIO;
    if (!m5_tokens_ok(r, tok, n)) return m5_refuse(r);
    r->alpha = m5_alpha(alpha_bits);

    const int keep = r->kept_cap && !r->fresh && !vis_emb;
    const Dev before = r->d_final_h - LMN5_HIDDEN * 4;
    int fork = 0, lead = 0; // lead: 1 if the drafter still has to take in the last token of the kept state
    M5Kept *k0 = keep ? m5_kept_find(r, tok, n, mtp, &fork) : NULL;
    if (k0) {
        const int whole = k0->n == n;
        m5_kept_copy(r, k0, 2, whole ? r->d_final_h + (uint64_t)k0->hoff * LMN5_HIDDEN * 4 : before);
        k0->used = ++r->kept_clock;
        memcpy(r->hist, tok, (size_t)k0->n * 4);
        r->len = r->reused = k0->n;
        if (mtp) r->mtpos = k0->n - 1;
        if (whole) {
            r->hpos = n - 1;
            r->hoff = k0->hoff;
            r->hcount = 1;
            M5C(cuStreamSynchronize(r->s));
            *next = k0->next;
            return m5_leave(r);
        }
        lead = mtp != 0;
    }

    M5Kept *end = NULL;
    for (int p = r->reused, M; p < n; p += M) {
        M = m5_piece((fork > p ? fork : n) - p, (m5_busy(r) ? M5_CHUNK_BUSY : M5_CHUNK) - lead);
        m5_sync_alpha(r, NULL, r->alpha, M); // chats may have stepped since the last chunk
        int is_tail = (p + M == n);
        m5_stage_seq(r, tok + p, p, M, 0);
        memcpy(r->hist + p, tok + p, (size_t)M * 4);

        Dev vmap_d = 0;
        if (vis_emb && host_vis_map) {
            M5C(cuMemcpyHtoDAsync_v2(r->d_vis_map, host_vis_map + p, (size_t)M * 4, r->s));
            vmap_d = r->d_vis_map;
        }

        m5_trunk_forward(r, M, 1, 0, p + M, vis_emb, vmap_d, is_tail ? 1 : 2, 0);
        if (is_tail) {
            M5C(cuMemcpyDtoHAsync_v2(r->h_out_tok, r->d_best_tok, 4, r->s));
        }

        int k_mtp = (is_tail ? (M - 1) : M) + lead;
        if (mtp && k_mtp > 0) {
            const int q = p - lead;
            m5_stage_seq(r, tok + q + 1, q, k_mtp, 0);
            m5_mtp_forward(r, lead ? before : r->d_final_h, k_mtp, q + k_mtp, 0);
            r->mtpos = q + k_mtp;
        }
        lead = 0;

        r->len = p + M;
        r->hpos = p + M - 1;
        r->hoff = M - 1;
        r->hcount = 1;
        r->chain = 0;
        if (keep && r->len >= M5_KEPT_MIN && (is_tail || r->len == fork)) end = m5_kept_save(r, tok, mtp);

        if (r->between && !is_tail) {
            M5C(cuStreamSynchronize(r->s));
            if (!r->err[0]) r->between(r->between_arg);
        }
    }
    M5C(cuStreamSynchronize(r->s));
    *next = r->h_out_tok[0];
    if (end && end->n == n && !r->err[0]) end->next = *next;
    return m5_leave(r);
}

static inline int linfer_m5_prefill(LinferMistral5 *r, const int32_t *tok, int n, int mtp, uint32_t alpha_bits, int32_t *next) {
    return linfer_m5_prefill_ext(r, tok, n, 0, NULL, mtp, alpha_bits, next);
}

// Ensure Pixtral ViT GPU scratch buffers exist (lazy allocation: 0 bytes used for text-only workloads!)
static inline int m5_ensure_vit(LinferMistral5 *r) {
    if (r->vit_ready) return 0;
    size_t mp = M5_MAX_VIT_P;
    size_t mm = mp / 4;
    r->d_vit_p_in   = m5_alloc(r, mp * 588 * 4);
    r->d_vit_h      = m5_alloc(r, mp * 2048 * 4);
    r->d_vit_norm   = m5_alloc(r, mp * 2048 * 4);
    r->d_vit_qkv    = m5_alloc(r, mp * 6144 * 4);
    r->d_vit_attn   = m5_alloc(r, mp * 2048 * 4);
    r->d_vit_w13    = m5_alloc(r, mp * 12288 * 4);
    r->d_vit_mid    = m5_alloc(r, mp * 6144 * 4);
    r->d_vit_rc     = m5_alloc(r, mp * 2 * 4);
    r->d_vit_midx   = m5_alloc(r, mm * 4 * 4);
    r->d_vit_merged = m5_alloc(r, mm * 8192 * 4);
    r->d_vit_win    = m5_alloc(r, mm * 3072 * 4);
    r->d_vit_vis    = m5_alloc(r, (size_t)16384 * 3072 * 4); // up to 16,384 merged visual tokens across multi-image prompts
    r->d_vis_map    = m5_alloc(r, M5_CHUNK * 4);
    if (r->err[0]) return EIO;
    r->vit_ready = 1;
    return 0;
}

// Exact OpenCV INTER_AREA box-filter resize + CLIP RGB normalization + 14x14 patch unfold!
static inline int m5_pixtral_preprocess(const uint8_t *rgb, int sh, int sw,
                                        int *out_htok, int *out_wtok,
                                        float **out_patches, int32_t **out_rc, int32_t **out_midx) {
    // 1. Scale down longest side to <= 1540, then snap up/ceil to patch_size=14, even patches (spatial_merge_size=2 -> 28px unit)
    double ratio = (double)(sh > sw ? sh : sw) / 1540.0;
    int th = sh, tw = sw;
    if (ratio > 1.0) {
        th = (int)floor((double)sh / ratio);
        tw = (int)floor((double)sw / ratio);
        if (th < 1) th = 1;
        if (tw < 1) tw = 1;
    }
    int h_tok = (th + 27) / 28;
    int w_tok = (tw + 27) / 28;
    if (h_tok < 1) h_tok = 1;
    if (w_tok < 1) w_tok = 1;
    if (h_tok > 55) h_tok = 55;
    if (w_tok > 55) w_tok = 55;
    int dh = h_tok * 28, dw = w_tok * 28;
    int hp = h_tok * 2, wp = w_tok * 2;
    int np = hp * wp, nm = h_tok * w_tok;

    uint8_t *resized = lvit_resize_bilinear(rgb, sh, sw, dh, dw);
    if (!resized) return ENOMEM;

    float *patches = (float *)malloc((size_t)np * 588 * sizeof(float));
    int32_t *rc_arr = (int32_t *)malloc((size_t)np * 2 * sizeof(int32_t));
    int32_t *midx = (int32_t *)malloc((size_t)nm * 4 * sizeof(int32_t));
    if (!patches || !rc_arr || !midx) {
        free(resized); free(patches); free(rc_arr); free(midx);
        return ENOMEM;
    }

    static const float mean[3] = { 0.48145466f, 0.4578275f, 0.40821073f };
    static const float inv_std[3] = { 1.0f / 0.26862954f, 1.0f / 0.26130258f, 1.0f / 0.27577711f };

    // Unfold into (np, 3, 14, 14) matching F.linear(patches, patch_conv.weight.reshape(2048, -1))!
    for (int pr = 0; pr < hp; ++pr) {
        for (int pc = 0; pc < wp; ++pc) {
            int p_idx = pr * wp + pc;
            rc_arr[p_idx * 2 + 0] = pr;
            rc_arr[p_idx * 2 + 1] = pc;
            float *dst = patches + (size_t)p_idx * 588;
            for (int c = 0; c < 3; ++c) {
                for (int ky = 0; ky < 14; ++ky) {
                    for (int kx = 0; kx < 14; ++kx) {
                        int py = pr * 14 + ky, px = pc * 14 + kx;
                        float pix = (float)resized[((size_t)py * dw + px) * 3 + c] * (1.0f / 255.0f);
                        dst[(c * 14 + ky) * 14 + kx] = (pix - mean[c]) * inv_std[c];
                    }
                }
            }
        }
    }
    free(resized);

    for (int mr = 0; mr < h_tok; ++mr) {
        for (int mc = 0; mc < w_tok; ++mc) {
            int m_idx = mr * w_tok + mc;
            int r0 = mr * 2, c0 = mc * 2;
            midx[m_idx * 4 + 0] = r0 * wp + c0;
            midx[m_idx * 4 + 1] = r0 * wp + (c0 + 1);
            midx[m_idx * 4 + 2] = (r0 + 1) * wp + c0;
            midx[m_idx * 4 + 3] = (r0 + 1) * wp + (c0 + 1);
        }
    }

    *out_htok = h_tok; *out_wtok = w_tok;
    *out_patches = patches; *out_rc = rc_arr; *out_midx = midx;
    return 0;
}

static inline int m5_encode_one_image_gpu(LinferMistral5 *r, const float *patches, const int32_t *rc_arr,
                                          const int32_t *midx, int np, int nm, int vis_offset) {
    Dev B = r->G, zero = 0;
    const Lmn5VitOffsets *vo = &r->vit_off;

    M5C(cuMemcpyHtoDAsync_v2(r->d_vit_p_in, patches, (size_t)np * 588 * 4, r->s));
    M5C(cuMemcpyHtoDAsync_v2(r->d_vit_rc,   rc_arr,  (size_t)np * 2 * 4, r->s));
    M5C(cuMemcpyHtoDAsync_v2(r->d_vit_midx, midx,    (size_t)nm * 4 * 4, r->s));

    // patch_conv [2048, 588] -> ln_pre
    m5_linear_bf16(r, r->s, B + vo->patch_conv_bf16, r->d_vit_p_in, r->d_vit_h, 2048, 588, np, 0);
    M5GO(r->s, rmsnorm_q, np, 1, 256,
         M5A(r->d_vit_h), M5A(zero), M5A(zero), M5A(B + vo->ln_pre),
         M5A(r->d_vit_h), M5A(zero), M5A(zero), M5I(2048), M5FL(1e-5f), M5I(np));

    for (int l = 0; l < LMN5_VIT_LAYERS; ++l) {
        const Lmn5VitLayerOffsets *vl = &vo->layers[l];
        M5GO(r->s, rmsnorm_q, np, 1, 256,
             M5A(r->d_vit_h), M5A(zero), M5A(zero), M5A(B + vl->attn_norm),
             M5A(r->d_vit_norm), M5A(zero), M5A(zero), M5I(2048), M5FL(1e-5f), M5I(np));
        m5_linear_bf16(r, r->s, B + vl->wqkv_bf16, r->d_vit_norm, r->d_vit_qkv, 6144, 2048, np, 0);
        M5GO(r->s, vit_rope2d, np, 1, 256, M5A(r->d_vit_qkv), M5A(r->d_vit_rc), M5I(np));
        M5GO(r->s, vit_attn, 16, np, 128, M5A(r->d_vit_qkv), M5A(r->d_vit_attn), M5I(np));
        m5_linear_bf16(r, r->s, B + vl->wo_bf16, r->d_vit_attn, r->d_vit_h, 2048, 2048, np, 1);

        M5GO(r->s, rmsnorm_q, np, 1, 256,
             M5A(r->d_vit_h), M5A(zero), M5A(zero), M5A(B + vl->ffn_norm),
             M5A(r->d_vit_norm), M5A(zero), M5A(zero), M5I(2048), M5FL(1e-5f), M5I(np));
        m5_linear_bf16(r, r->s, B + vl->w13_bf16, r->d_vit_norm, r->d_vit_w13, 12288, 2048, np, 0);
        M5GO(r->s, vit_swiglu, (np * 6144 + 255) / 256, 1, 256, M5A(r->d_vit_w13), M5A(r->d_vit_mid), M5I(np));
        m5_linear_bf16(r, r->s, B + vl->w2_bf16, r->d_vit_mid, r->d_vit_h, 2048, 6144, np, 1);
    }

    // pre_mm_projector_norm -> channel-major 2x2 merge -> merging_layer -> w_in -> tanh-GELU -> w_out
    M5GO(r->s, rmsnorm_q, np, 1, 256,
         M5A(r->d_vit_h), M5A(zero), M5A(zero), M5A(B + vo->pre_mm_norm),
         M5A(r->d_vit_norm), M5A(zero), M5A(zero), M5I(2048), M5FL(1e-5f), M5I(np));
    M5GO(r->s, vit_merge2x2, nm, 1, 256, M5A(r->d_vit_norm), M5A(r->d_vit_midx), M5A(r->d_vit_merged), M5I(nm));
    m5_linear_bf16(r, r->s, B + vo->merger_bf16, r->d_vit_merged, r->d_vit_attn, 2048, 8192, nm, 0);
    m5_linear_bf16(r, r->s, B + vo->w_in_bf16, r->d_vit_attn, r->d_vit_win, 3072, 2048, nm, 0);
    M5GO(r->s, vit_gelu, (nm * 3072 + 255) / 256, 1, 256, M5A(r->d_vit_win), M5I(nm * 3072));
    Dev vis_dst = r->d_vit_vis + (uint64_t)vis_offset * 3072 * 4;
    m5_linear_bf16(r, r->s, B + vo->w_out_bf16, r->d_vit_win, vis_dst, 3072, 3072, nm, 0);
    return r->err[0] ? EIO : 0;
}

static inline int linfer_m5_prefill_mm(LinferMistral5 *r, const int32_t *pre_tok, int n_pre,
                                       const uint8_t *imgs_blob, size_t imgs_len, int mtp,
                                       uint32_t alpha_bits, int32_t *next, int32_t *out_exp_len) {
    if (n_pre < 1 || !pre_tok || !next || !out_exp_len) return EINVAL;
    uint32_t n_img = 0;
    if (imgs_blob && imgs_len >= 4) memcpy(&n_img, imgs_blob, 4);
    if (!imgs_blob || imgs_len == 0 || n_img == 0) {
        *out_exp_len = n_pre;
        return linfer_m5_prefill(r, pre_tok, n_pre, mtp, alpha_bits, next);
    }
    if (n_img > 64) { r->bad = "too many images in prompt"; return EINVAL; }

    int n_pads = 0;
    for (int i = 0; i < n_pre; ++i) {
        if (pre_tok[i] < 0 || pre_tok[i] >= LMN5_VOCAB) { r->bad = "token out of range"; return EINVAL; }
        if (pre_tok[i] == 10) ++n_pads; // Tekken [IMG] = 10
    }
    if (n_pads != (int)n_img) { r->bad = "image count does not match [IMG] placeholders"; return EINVAL; }

    if (m5_enter(r)) return EIO;
    if (m5_ensure_vit(r) != 0) return m5_leave(r);

    int img_ht[64], img_wt[64];
    int total_vis = 0, total_extra_toks = 0;
    size_t boff = 4;

    for (uint32_t i = 0; i < n_img; ++i) {
        if (boff + 4 > imgs_len) { r->bad = "truncated image blob"; return m5_refuse(r); }
        uint32_t blen = 0;
        memcpy(&blen, imgs_blob + boff, 4);
        boff += 4;
        if (blen == 0 || blen > imgs_len - boff) { r->bad = "invalid image slice"; return m5_refuse(r); }
        const uint8_t *ibytes = imgs_blob + boff;
        boff += blen;

        uint8_t *rgb = NULL;
        int sh = 0, sw = 0;
        int drc = lvit_try_decode_png(ibytes, blen, &rgb, &sh, &sw);
        if (drc < 0) drc = lvit_try_decode_ppm(ibytes, blen, &rgb, &sh, &sw);
        if (drc < 0) drc = lvit_try_decode_bmp(ibytes, blen, &rgb, &sh, &sw);
        if (drc < 0) drc = lvit_decode_via_ffmpeg(ibytes, blen, &rgb, &sh, &sw);
        if (drc != 0 || !rgb) { r->bad = "failed to decode image"; return m5_refuse(r); }

        float *patches = NULL;
        int32_t *rc_arr = NULL, *midx = NULL;
        int ht = 0, wt = 0;
        int prc = m5_pixtral_preprocess(rgb, sh, sw, &ht, &wt, &patches, &rc_arr, &midx);
        free(rgb);
        if (prc != 0) { r->bad = "image preprocess OOM"; return m5_refuse(r); }

        int np = (ht * 2) * (wt * 2), nm = ht * wt;
        if (total_vis + nm > 16384) {
            free(patches); free(rc_arr); free(midx);
            r->bad = "exceeded 16384 visual tokens";
            return m5_refuse(r);
        }
        int erc = m5_encode_one_image_gpu(r, patches, rc_arr, midx, np, nm, total_vis);
        M5C(cuStreamSynchronize(r->s));
        free(patches); free(rc_arr); free(midx);
        if (erc != 0) return m5_leave(r);

        img_ht[i] = ht;
        img_wt[i] = wt;
        total_vis += nm;
        // Single [IMG] (1) expands to ht * (wt + 1) tokens ([IMG]*wt + [IMG_BREAK]/[IMG_END])
        total_extra_toks += ht * (wt + 1) - 1;
    }
    void * dummy_c = NULL;
    r->cuCtxPopCurrent_v2(&dummy_c);

    int exp_len = n_pre + total_extra_toks;
    int32_t *exp_tok = (int32_t *)malloc((size_t)exp_len * sizeof(int32_t));
    int32_t *vis_map = (int32_t *)malloc((size_t)exp_len * sizeof(int32_t));
    if (!exp_tok || !vis_map) { free(exp_tok); free(vis_map); return ENOMEM; }

    int o = 0, img_i = 0, v_cursor = 0;
    for (int i = 0; i < n_pre; ++i) {
        if (pre_tok[i] == 10) {
            int ht = img_ht[img_i], wt = img_wt[img_i];
            ++img_i;
            for (int rr = 0; rr < ht; ++rr) {
                for (int cc = 0; cc < wt; ++cc) {
                    exp_tok[o] = 10;
                    vis_map[o] = v_cursor++;
                    ++o;
                }
                exp_tok[o] = (rr + 1 == ht) ? 13 : 12; // [IMG_END]=13 on last row, else [IMG_BREAK]=12
                vis_map[o] = -1;
                ++o;
            }
        } else {
            exp_tok[o] = pre_tok[i];
            vis_map[o] = -1;
            ++o;
        }
    }
    *out_exp_len = exp_len;
    int rc = linfer_m5_prefill_ext(r, exp_tok, exp_len, r->d_vit_vis, vis_map, mtp, alpha_bits, next);
    free(exp_tok);
    free(vis_map);
    return rc;
}

static inline int linfer_m5_draft(LinferMistral5 *r, int32_t tok, int32_t *next, float *prob) {
    int first = !r->chain;
    int pos = first ? r->hpos : (r->len + r->chain - 1);
    if (m5_enter(r)) return EIO;
    if (!m5_tokens_ok(r, &tok, 1)) return m5_refuse(r);
    if (pos >= r->maxpos || r->hcount < 1 || (first && r->mtpos != r->hpos)) {
        r->bad = "the drafter is behind or full";
        return m5_refuse(r);
    }

    int32_t t[M5_STEP];
    int M = 1;
    if (first) {
        M = r->hcount;
        if (M > 1) memcpy(t, r->hist + r->hpos + 1, (size_t)(M - 1) * 4);
    }
    t[M - 1] = tok;
    m5_stage_seq(r, t, pos, M, 0);

    Dev hid = first ? (r->d_final_h + (uint64_t)r->hoff * LMN5_HIDDEN * 4) : r->d_mtp_h;
    int max_seq = pos + M;
    int rec = 0;
    int g_kind = first ? M5_G_DRAFT : M5_G_CHAIN;
    // Use CUDA Graph replay whenever context <= 2048 and hoff == 0 (fixed device addresses & grid sizes!)
    if (!first || (r->hoff == 0 && max_seq <= 2048)) {
        if (max_seq <= 2048) {
            if (!m5_graph_replay(r, g_kind, M, &rec)) {
                m5_mtp_forward(r, hid, M, 2048, 1);
                if (rec) m5_graph_end(r, g_kind, M);
            }
        } else {
            m5_mtp_forward(r, hid, M, max_seq, 1);
        }
    } else {
        m5_mtp_forward(r, hid, M, max_seq, 1);
    }

    M5C(cuMemcpyDtoHAsync_v2(r->h_out_tok,  r->d_best_tok,  4, r->s));
    M5C(cuMemcpyDtoHAsync_v2(r->h_out_prob, r->d_best_prob, 4, r->s));
    M5C(cuStreamSynchronize(r->s));
    if (first) r->mtpos = r->len;
    ++r->chain;
    *next = r->h_out_tok[0];
    *prob = (r->h_out_prob[0] > 0.55f) ? r->h_out_prob[0] : 0.55f;
    return m5_leave(r);
}

// Scores of all tokens after the M rows of the step just started, from the whole output matrix; ready after the next wait for r->s
static inline void m5_scores(LinferMistral5 *r, int M) {
    if (r->err[0]) return;
    void *h = r->h_logits;
    if (!h) M5C(cuMemHostAlloc(&h, (size_t)M5_SNAP_MAX * LMN5_VOCAB * 4, 0));
    if (r->err[0]) return;
    r->h_logits = (float *)h;
    m5_linear_mxfp8(r, r->s, r->G + r->hdr.off_lm_head_w, r->G + r->hdr.off_lm_head_s,
                    r->d_final_q, r->d_final_s, r->d_logits, LMN5_VOCAB, LMN5_HIDDEN, M, 0);
    M5C(cuMemcpyDtoHAsync_v2(h, r->d_logits, (size_t)M * LMN5_VOCAB * 4, r->s));
}

// `top`: NULL, or room for the best RTOP tokens after each of the n
static inline int linfer_m5_verify_top(LinferMistral5 *r, const int32_t *tok, int n,
                                       int32_t *next, float *logits, RTop *top) {
    if (n < 1 || n > M5_STEP) return EINVAL;
    if (m5_enter(r)) return EIO;
    if (!m5_tokens_ok(r, tok, n)) return m5_refuse(r);
    m5_sync_alpha(r, NULL, r->alpha, n);

    int pos = r->len;
    m5_stage_seq(r, tok, pos, n, 0);
    memcpy(r->hist + pos, tok, (size_t)n * 4);
    r->verified = n;

    int max_seq = pos + n;
    int save_snaps = (n > 1) ? 1 : 0;
    int rec = 0;
    if (!logits && max_seq <= 2048) {
        if (!m5_graph_replay(r, M5_G_VERIFY, n, &rec)) {
            m5_trunk_forward(r, n, 1, save_snaps, 2048, 0, 0, 0, 0);
            if (rec) m5_graph_end(r, M5_G_VERIFY, n);
        }
    } else {
        m5_trunk_forward(r, n, 1, save_snaps, max_seq, 0, 0, 0, logits != NULL);
    }

    M5C(cuMemcpyDtoHAsync_v2(r->h_out_tok, r->d_best_tok, (size_t)n * 4, r->s));
    if (top) m5_scores(r, n);
    M5C(cuStreamSynchronize(r->s));
    memcpy(next, r->h_out_tok, (size_t)n * 4);
    if (top && !r->err[0]) for (int i = 0; i < n; ++i) r_top(r->h_logits + (size_t)i * LMN5_VOCAB, LMN5_VOCAB, top + (size_t)i * RTOP);
    if (logits) {
        M5C(cuMemcpyDtoH_v2(logits, r->d_logits, (size_t)n * LMN5_VOCAB * 4));
    }
    return m5_leave(r);
}
static inline int linfer_m5_verify(LinferMistral5 *r, const int32_t *tok, int n, int32_t *next, float *logits) {
    return linfer_m5_verify_top(r, tok, n, next, logits, NULL);
}

static inline int linfer_m5_accept(LinferMistral5 *r, int n) {
    if (r->err[0]) return EIO;
    if (n < 1 || n > r->verified) return EINVAL;
    // If draft tokens after `n` were rejected, restore exact GDP state snapshot from step `n - 1`!
    if (n < r->verified) {
        if (m5_enter(r)) return EIO;
        size_t c_bytes = 16896 * 3 * 2;
        size_t s_bytes = 24 * 64 * 128 * 4;
        for (int g = 0; g < 32; ++g) {
            M5C(cuMemcpyDtoDAsync_v2(r->gdp_conv[g], r->gdp_snap_conv[g] + (uint64_t)(n - 1) * c_bytes, c_bytes, r->s));
            M5C(cuMemcpyDtoDAsync_v2(r->gdp_ssm[g],  r->gdp_snap_ssm[g]  + (uint64_t)(n - 1) * s_bytes, s_bytes, r->s));
        }
        M5C(cuStreamSynchronize(r->s));
        if (m5_leave(r)) return EIO;
    }
    r->hpos = r->len;
    r->hoff = 0;
    r->hcount = n;
    r->chain = 0;
    r->len += n;
    r->verified = 0;
    return 0;
}

// --- Parallel Multi-Slot Execution (`--parallel 8`) ---
// Slot 0 = main prefill session; parallel chat `slot` (0 .. chats-1) lives at physical state index `slot + 1`!
static inline int linfer_m5_chats(LinferMistral5 *r, int n) {
    if (n < 1 || n > M5_CHATS || r->chats) return EINVAL;
    if (m5_enter(r)) return EIO;
    if (m5_alloc_state_buffers(r, 1 + n) != 0) return m5_leave(r);
    r->d_chid = m5_alloc(r, (size_t)M5_CHATS * M5_STEP * LMN5_HIDDEN * 4);
    r->d_pmhy = m5_alloc(r, (size_t)M5_CHUNK * LMN5_HIDDEN * 4);
    if (m5_leave(r)) return EIO;
    r->chats = n;
    return 0;
}

static inline int linfer_m5_move(LinferMistral5 *r, int slot) {
    r->bad = r->verified ? "a step is still open" : !r->len ? "the session is empty" : NULL;
    if (r->bad || slot < 0 || slot >= r->chats || r->chat[slot].used) return EINVAL;
    if (m5_enter(r)) return EIO;

    int phys = slot + 1;
    int n = r->len;
    int has_mtp = (r->hcount >= 1 && r->mtpos == r->hpos);
    size_t c_bytes = 16896 * 3 * 2;
    size_t s_bytes = 24 * 64 * 128 * 4;
    for (int g = 0; g < 32; ++g) {
        M5C(cuMemcpyDtoDAsync_v2(r->gdp_conv[g] + (uint64_t)phys * c_bytes, r->gdp_conv[g], c_bytes, r->s));
        M5C(cuMemcpyDtoDAsync_v2(r->gdp_ssm[g]  + (uint64_t)phys * s_bytes, r->gdp_ssm[g],  s_bytes, r->s));
    }
    for (int d = 0; d < 8; ++d) {
        M5C(cuMemcpyDtoDAsync_v2(r->dsa_kv[d]  + (uint64_t)phys * r->maxpos * 512, r->dsa_kv[d],  (size_t)n * 512, r->s));
        M5C(cuMemcpyDtoDAsync_v2(r->dsa_kvs[d] + (uint64_t)phys * r->maxpos * 4,   r->dsa_kvs[d], (size_t)n * 4,   r->s));
        M5C(cuMemcpyDtoDAsync_v2(r->dsa_ik[d]  + (uint64_t)phys * r->maxpos * 128, r->dsa_ik[d],  (size_t)n * 128, r->s));
        M5C(cuMemcpyDtoDAsync_v2(r->dsa_iks[d] + (uint64_t)phys * r->maxpos,       r->dsa_iks[d], (size_t)n,       r->s));
    }
    if (has_mtp) {
        if (r->mtpos > 0) {
            M5C(cuMemcpyDtoDAsync_v2(r->mtp_kv_bf16 + (uint64_t)phys * r->maxpos * 512 * 2, r->mtp_kv_bf16, (size_t)r->mtpos * 512 * 2, r->s));
            M5C(cuMemcpyDtoDAsync_v2(r->mtp_ik      + (uint64_t)phys * r->maxpos * 128,     r->mtp_ik,      (size_t)r->mtpos * 128,     r->s));
            M5C(cuMemcpyDtoDAsync_v2(r->mtp_iks     + (uint64_t)phys * r->maxpos,           r->mtp_iks,     (size_t)r->mtpos,           r->s));
        }
        M5C(cuMemcpyDtoDAsync_v2(r->d_chid + (uint64_t)(slot * M5_STEP) * LMN5_HIDDEN * 4,
                                 r->d_final_h + (uint64_t)r->hoff * LMN5_HIDDEN * 4,
                                 (size_t)r->hcount * LMN5_HIDDEN * 4, r->s));
    }
    M5C(cuStreamSynchronize(r->s));
    if (r->err[0]) return m5_leave(r);

    M5Chat *c = &r->chat[slot];
    *c = (M5Chat){ .used = 1, .pos = n, .open = 0, .hid = has_mtp ? r->hcount : 0, .snap_base = 0, .alpha = r->alpha };
    if (has_mtp && r->hcount > 1) {
        memcpy(c->t, r->hist + r->hpos + 1, (size_t)(r->hcount - 1) * 4);
    }
    return m5_leave(r);
}

static inline int linfer_m5_drop(LinferMistral5 *r, int slot) {
    if (slot < 0 || slot >= r->chats || !r->chat[slot].used) return EINVAL;
    r->chat[slot].used = 0;
    return 0;
}

// Batched multi-slot MTP speculative drafting across `1..M5_DCHATS` concurrent chats!
// - When n == 1 (c1 under --parallel 8), drafts up to a[0].width - 1 tokens (`MTP=1..3`).
// - When n >= 2 (c8 under --parallel 8), drafts up to min(a[i].width, r->par_cn_width) - 1 tokens in parallel (`MTP=1` across 8 chats -> M=16 Tensor Core tile!).
static inline void m5_shared_drafts(LinferMistral5 *r, int n, RAsk *a) {
    const size_t hbytes = (size_t)LMN5_HIDDEN * 4;
    const float keep = 0.0f;
    const float more = (n == 1) ? 0.0f : 0.25f;
    int who[M5_CHATS], m = 0, M_fill = 0, max_fill_seq = 0;
    float p_acc[M5_CHATS];

    m5_stage_next(r);
    for (int i = 0; i < n; ++i) {
        int s = a[i].slot;
        const M5Chat *c = &r->chat[s];
        int eff_w = a[i].width;
        if (n > 1 && eff_w > r->par_cn_width) eff_w = r->par_cn_width;
        if (eff_w > 4) eff_w = 4;
        if (eff_w < 2 || !c->hid) continue;

        if (c->hid > 1) {
            M5C(cuMemcpyDtoDAsync_v2(r->d_pmhy + (uint64_t)M_fill * hbytes,
                                     r->d_chid + (uint64_t)(s * M5_STEP) * hbytes,
                                     (size_t)(c->hid - 1) * hbytes, r->s));
            for (int k = 0; k + 1 < c->hid; ++k) {
                int p = c->pos - c->hid + k;
                r->h_tok[M_fill] = c->t[k];
                r->h_pos[M_fill] = (M5SlotPosH){ .slot = s + 1, .pos = p, .seq_len = p + 1, .pad = 0 };
                if (p + 1 > max_fill_seq) max_fill_seq = p + 1;
                ++M_fill;
            }
        }
        p_acc[m] = 1.0f;
        who[m++] = i;
    }

    if (M_fill > 0) {
        M5C(cuMemcpyHtoDAsync_v2(r->d_tokens, r->h_tok, (size_t)M_fill * 4, r->s));
        M5C(cuMemcpyHtoDAsync_v2(r->d_pos, r->h_pos, (size_t)M_fill * sizeof(M5SlotPosH), r->s));
        int rec = 0;
        if (max_fill_seq <= 2048) {
            if (!m5_graph_replay(r, M5_G_PFILL, M_fill, &rec)) {
                m5_mtp_forward(r, r->d_pmhy, M_fill, 2048, 0);
                if (rec) m5_graph_end(r, M5_G_PFILL, M_fill);
            }
        } else {
            m5_mtp_forward(r, r->d_pmhy, M_fill, max_fill_seq, 0);
        }
    }

    for (int j = 0; j < m; ++j) {
        int s = a[who[j]].slot;
        M5C(cuMemcpyDtoDAsync_v2(r->d_pmhy + (uint64_t)j * hbytes,
                                 r->d_chid + (uint64_t)(s * M5_STEP + r->chat[s].hid - 1) * hbytes,
                                 hbytes, r->s));
    }

    while (m > 0 && !r->err[0]) {
        int max_dseq = 0;
        m5_stage_next(r);
        for (int j = 0; j < m; ++j) {
            const RAsk *q = &a[who[j]];
            int s = q->slot;
            int p = r->chat[s].pos + q->n - 2;
            r->h_tok[j] = q->tok[q->n - 1];
            r->h_pos[j] = (M5SlotPosH){ .slot = s + 1, .pos = p, .seq_len = p + 1, .pad = 0 };
            if (p + 1 > max_dseq) max_dseq = p + 1;
        }
        M5C(cuMemcpyHtoDAsync_v2(r->d_tokens, r->h_tok, (size_t)m * 4, r->s));
        M5C(cuMemcpyHtoDAsync_v2(r->d_pos, r->h_pos, (size_t)m * sizeof(M5SlotPosH), r->s));

        int rec = 0;
        if (max_dseq <= 2048) {
            if (!m5_graph_replay(r, M5_G_PDRAFT, m, &rec)) {
                m5_mtp_forward(r, r->d_pmhy, m, 2048, 2);
                if (rec) m5_graph_end(r, M5_G_PDRAFT, m);
            }
        } else {
            m5_mtp_forward(r, r->d_pmhy, m, max_dseq, 2);
        }

        M5C(cuMemcpyDtoHAsync_v2(r->h_out_tok,  r->d_best_tok,  (size_t)m * 4, r->s));
        M5C(cuMemcpyDtoHAsync_v2(r->h_out_prob, r->d_best_prob, (size_t)m * 4, r->s));
        M5C(cuStreamSynchronize(r->s));
        if (r->err[0]) return;

        int k = 0;
        for (int j = 0; j < m; ++j) {
            RAsk *q = &a[who[j]];
            int eff_w = q->width;
            if (n > 1 && eff_w > r->par_cn_width) eff_w = r->par_cn_width;
            if (eff_w > 4) eff_w = 4;

            float x = r->h_out_prob[j] * p_acc[j];
            ++q->drafted;
            if (!(x >= keep)) continue;
            q->tok[q->n++] = r->h_out_tok[j];
            if (q->n >= eff_w || !(x >= more)) continue;
            M5C(cuMemcpyDtoDAsync_v2(r->d_pmhy + (uint64_t)k * hbytes,
                                     r->d_mtp_h + (uint64_t)j * hbytes,
                                     hbytes, r->s));
            who[k] = who[j];
            p_acc[k++] = x;
        }
        m = k;
    }
}

// Batched multi-slot step across `n` concurrent streams (with batched MTP speculative drafting & verification!)
static inline int linfer_m5_shared(LinferMistral5 *r, int n, RAsk *a) {
    uint64_t seen = 0;
    r->bad = NULL;
    if (n < 1 || n > r->chats) return EINVAL;
    for (int i = 0; i < n; ++i) {
        int s = a[i].slot;
        if (s < 0 || s >= r->chats || !r->chat[s].used || ((seen >> s) & 1ull) || a[i].width < 1 || a[i].width > M5_STEP)
            return EINVAL;
        seen |= 1ull << s;
        const M5Chat *c = &r->chat[s];
        if (c->open) r->bad = "a step is still open";
        if (a[i].tok[0] < 0 || a[i].tok[0] >= LMN5_VOCAB) r->bad = "token out of range";
        if (c->pos > r->maxpos - a[i].width) {
            snprintf(r->bad_buf, sizeof r->bad_buf, "context limit of %d tokens", r->maxpos);
            r->bad = r->bad_buf;
        }
    }
    if (r->bad) return EINVAL;
    if (m5_enter(r)) return EIO;

    for (int i = 0; i < n; ++i) {
        a[i].n = 1;
        a[i].drafted = 0;
    }
    if (n <= M5_DCHATS) {
        m5_shared_drafts(r, n, a);
        if (r->err[0]) return m5_leave(r);
    }

    int M = 0, max_seq = 0;
    float row[M5_CHATS * M5_STEP];
    m5_stage_next(r);
    for (int i = 0; i < n; ++i) {
        int s = a[i].slot;
        M5Chat *c = &r->chat[s];
        c->snap_base = M;
        for (int k = 0; k < a[i].n; ++k) {
            row[M] = c->alpha;
            int p = c->pos + k;
            r->h_tok[M] = a[i].tok[k];
            r->h_pos[M] = (M5SlotPosH){
                .slot    = s + 1,
                .pos     = p,
                .seq_len = p + 1,
                .pad     = (k == 0) ? a[i].n : -1
            };
            if (p + 1 > max_seq) max_seq = p + 1;
            ++M;
        }
    }
    if (M > M5_SNAP_MAX) {
        r->bad = "parallel verify batch exceeds snapshot capacity";
        return m5_refuse(r);
    }
    m5_sync_alpha(r, row, 0.0f, M);
    M5C(cuMemcpyHtoDAsync_v2(r->d_tokens, r->h_tok, (size_t)M * 4, r->s));
    M5C(cuMemcpyHtoDAsync_v2(r->d_pos, r->h_pos, (size_t)M * sizeof(M5SlotPosH), r->s));

    int save_snaps = (M > n) ? 1 : 0;
    int seq = (n == 1) ? 1 : 0;
    int rec = 0;
    if (max_seq <= 2048) {
        int gkey = (M * 2 + save_snaps) * 2 + seq;
        if (!m5_graph_replay(r, M5_G_PAR, gkey, &rec)) {
            m5_trunk_forward(r, M, seq, save_snaps, 2048, 0, 0, 0, 0);
            if (rec) m5_graph_end(r, M5_G_PAR, gkey);
        }
    } else {
        m5_trunk_forward(r, M, seq, save_snaps, max_seq, 0, 0, 0, 0);
    }

    M5C(cuMemcpyDtoHAsync_v2(r->h_out_tok, r->d_best_tok, (size_t)M * 4, r->s));
    int sampled = 0;
    for (int i = 0; i < n; ++i) sampled |= a[i].top != NULL;
    if (sampled) m5_scores(r, M); // greedy chats keep the tokens found above, whoever shares their step
    for (int i = 0, off = 0; i < n; off += a[i++].n) {
        int s = a[i].slot;
        if (r->chat[s].hid && n <= M5_DCHATS) {
            M5C(cuMemcpyDtoDAsync_v2(r->d_chid + (uint64_t)(s * M5_STEP) * LMN5_HIDDEN * 4,
                                     r->d_final_h + (uint64_t)off * LMN5_HIDDEN * 4,
                                     (size_t)a[i].n * LMN5_HIDDEN * 4, r->s));
        }
    }
    M5C(cuStreamSynchronize(r->s));
    if (r->err[0]) return m5_leave(r);

    for (int i = 0, off = 0; i < n; off += a[i++].n) {
        int s = a[i].slot;
        M5Chat *c = &r->chat[s];
        memcpy(a[i].next, r->h_out_tok + off, (size_t)a[i].n * 4);
        for (int k = 0; a[i].top && k < a[i].n; ++k)
            r_top(r->h_logits + (size_t)(off + k) * LMN5_VOCAB, LMN5_VOCAB, (RTop *)a[i].top + (size_t)k * RTOP);
        memcpy(c->t, a[i].tok, (size_t)a[i].n * 4);
        c->open = a[i].n;
        if (n > M5_DCHATS || a[i].width < 2) c->hid = 0;
    }
    return m5_leave(r);
}

static inline int linfer_m5_keep(LinferMistral5 *r, int slot, int k) {
    if (r->err[0]) return EIO;
    if (slot < 0 || slot >= r->chats || !r->chat[slot].used || k < 1 || k > r->chat[slot].open)
        return EINVAL;
    M5Chat *c = &r->chat[slot];
    if (k < c->open) {
        if (m5_enter(r)) return EIO;
        int phys = slot + 1;
        int snap_idx = c->snap_base + (k - 1);
        size_t c_bytes = 16896 * 3 * 2;
        size_t s_bytes = 24 * 64 * 128 * 4;
        for (int g = 0; g < 32; ++g) {
            M5C(cuMemcpyDtoDAsync_v2(r->gdp_conv[g] + (uint64_t)phys * c_bytes,
                                     r->gdp_snap_conv[g] + (uint64_t)snap_idx * c_bytes, c_bytes, r->s));
            M5C(cuMemcpyDtoDAsync_v2(r->gdp_ssm[g]  + (uint64_t)phys * s_bytes,
                                     r->gdp_snap_ssm[g]  + (uint64_t)snap_idx * s_bytes,  s_bytes, r->s));
        }
        M5C(cuStreamSynchronize(r->s));
        if (m5_leave(r)) return EIO;
    }
    c->pos += k;
    c->open = 0;
    if (c->hid) {
        c->hid = k;
        if (k > 1) memmove(c->t, c->t + 1, (size_t)(k - 1) * 4);
    }
    return 0;
}

#undef M5GO
#undef M5FL
#undef M5I
#undef M5A
#undef M5C
#endif // LINFER_CUDA_MISTRAL5_CUDA_H
