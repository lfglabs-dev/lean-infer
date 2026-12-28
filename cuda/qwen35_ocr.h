#ifndef LINFER_CUDA_QWEN35_OCR_H
#define LINFER_CUDA_QWEN35_OCR_H
// GPU-resident LightOnOCR-3-4B (Qwen3_5ForConditionalGeneration: 24L ViT + 32L 3:1 Gated DeltaNet
// + Full GQA Attention, H=2560, I=9216, V=248320) persistent OCR engine with:
//   - 512B warp-coalesced `dp4a.s32.s32` + `LA=1` prefetched `nvfp4Tile` execution
//   - Lossless W=4 speculative batch verification (100% greedy-exact, CUDA-Graphed M=1..4)
//   - Zero-restart hot-swappable LoRA (`LLRA` v1) adapters across both ViT and LLM (`< 250 ms/page`).
// Zero buffered stdio streams and zero C23 integer parser redirects (safe with elan lld).

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "vit.h"
#include "linfer_qwen35_ocr_ptx.h"

enum {
    LOCR_NUM_LAYERS = 32,
    LOCR_H = 2560,
    LOCR_I = 9216,
    LOCR_VOCAB = 248320,
    LOCR_MAX_POS = 4096,
    LOCR_PREFILL_CHUNK = 512,
    LOCR_MAX_GEN = 2048,
    LOCR_MAX_LORA_RANK = 128,
    LOCR_QA_BYTES = 80,
    LOCR_NGRAM_CAP = 8192
};

typedef uint64_t OcrDev;
typedef void (*LinferOcrPieceFn)(const char *piece, size_t len, void *user);

typedef struct {
    OcrDev w;
    OcrDev y;
    int32_t rows;
    int32_t groups;
    int32_t mode;
    int32_t pad;
} LOcrJob;

typedef struct {
    OcrDev q;
    int32_t qstride;
    int32_t n;
    int32_t M;
    int32_t first[4];
    int32_t pad;
    LOcrJob j[3];
} LOcrJobs;

typedef struct {
    OcrDev kv_state;
    OcrDev d_h;
    OcrDev d_mtp_last_h;
    OcrDev d_tok_ids;
    int32_t max_pos;
    int32_t kv_pos;
    int32_t end_node;
    int32_t has_mtp;
    int32_t src1, src2, src3, pad0;
    int32_t h_copy1, h_copy2, tok1, tok2;
    int32_t tok3, pad1;
} LOcrCompactArgs;

_Static_assert(sizeof(LOcrJob) == 32 && sizeof(LOcrJobs) == 136, "OcrJobs kernel ABI");
_Static_assert(sizeof(LOcrCompactArgs) == 88, "OcrCompactArgs kernel ABI");

typedef struct {
    OcrDev d_A;
    OcrDev d_B;
    int rank;
    int out_f;
    int in_f;
    float scale;
} LOcrLoraSlot;

typedef struct {
    int is_sa; // 0 = Gated DeltaNet, 1 = Full GQA Attention
    OcrDev in_norm, post_norm;
    // GDN weights + contiguous GDN state offsets (when is_sa == 0)
    OcrDev gdn_qkv, gdn_z, gdn_a, gdn_b, gdn_conv, gdn_alog, gdn_dtb, gdn_norm, gdn_out;
    OcrDev conv_hist; // [3, 8192] F32 inside d_gdn_state
    OcrDev rec_state; // [32, 128, 128] F32 inside d_gdn_state
    size_t gdn_hist_off;
    size_t gdn_rec_off;
    size_t snap_hist_off;
    size_t snap_rec_off;
    // FullAttn weights (when is_sa == 1)
    OcrDev sa_q, sa_k, sa_v, sa_o, sa_qn, sa_kn;
    OcrDev kv_k, kv_v; // [LOCR_MAX_POS, 4 * 256] F32
    // Dense SwiGLU MLP
    OcrDev mlp_gate, mlp_up, mlp_down;
} LOcrLayer;

typedef struct {
    char name[56];
    uint16_t fmt, is_gpu;
    uint32_t rows, cols;
    uint64_t offset, bytes;
    uint32_t crc32;
} LOcrDirEntry;

typedef struct {
    void *lib;
    int (*cuInit)(unsigned);
    int (*cuDeviceGet)(int *, int);
    int (*cuDevicePrimaryCtxRetain)(void **, int);
    int (*cuDevicePrimaryCtxRelease)(int);
    int (*cuCtxSetCurrent)(void *);
    int (*cuStreamCreate)(void **, unsigned);
    int (*cuStreamDestroy_v2)(void *);
    int (*cuStreamSynchronize)(void *);
    int (*cuStreamBeginCapture_v2)(void *, int);
    int (*cuStreamEndCapture)(void *, void **);
    int (*cuGraphInstantiateWithFlags)(void **, void *, unsigned long long);
    int (*cuGraphLaunch)(void *, void *);
    int (*cuGraphExecDestroy)(void *);
    int (*cuGraphDestroy)(void *);
    int (*cuMemAlloc_v2)(OcrDev *, size_t);
    int (*cuMemFree_v2)(OcrDev);
    int (*cuMemsetD8Async)(OcrDev, unsigned char, size_t, void *);
    int (*cuMemcpyHtoD_v2)(OcrDev, const void *, size_t);
    int (*cuMemcpyDtoH_v2)(void *, OcrDev, size_t);
    int (*cuMemcpyHtoDAsync_v2)(OcrDev, const void *, size_t, void *);
    int (*cuMemcpyDtoHAsync_v2)(void *, OcrDev, size_t, void *);
    int (*cuMemcpyDtoDAsync_v2)(OcrDev, OcrDev, size_t, void *);
    int (*cuModuleLoadData)(void **, const void *);
    int (*cuModuleUnload)(void *);
    int (*cuModuleGetFunction)(void **, void *, const char *);
    int (*cuLaunchKernel)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
    int (*cuEventCreate)(void **, unsigned);
    int (*cuEventDestroy_v2)(void *);
    int (*cuEventRecord)(void *, void *);
    int (*cuEventElapsedTime)(float *, void *, void *);
} LOcrCuApi;

typedef struct {
    pthread_mutex_t mu;
    LOcrCuApi cu;
    int dev;
    void *ctx;
    void *stream;
    void *mod;
    void *ev_vit0, *ev_vit1, *ev_pf1;

    // Kernels
    void *k_repack_nvfp4, *k_embed, *k_rmsnorm_p1_fwht64, *k_fwht64, *k_swiglu_fwht64;
    void *k_gemm_omma64, *k_gemm_omma8_s4, *k_gemm_dp4a_1, *k_gemm_dp4a_8_1, *k_gemm_dp4a_2, *k_gemm_dp4a_4;
    void *k_gdn_ab_bf16, *k_gdn_step, *k_gdn_restore_snap;
    void *k_gdn_conv_prefill, *k_gdn_rec_prefill, *k_gdn_norm_prefill;
    void *k_sa_prep_prefill, *k_sa_flash_prefill, *k_sa_kv_write_m, *k_sa_decode_m;
    void *k_lora_down, *k_lora_up, *k_vit_apply_lora;
    void *k_argmax_part, *k_argmax_pick;
    void *k_mtp_concat_norm_fwht64, *k_mtp_top2_part, *k_mtp_pick, *k_tree_compact;

    // Base LLM weights
    OcrDev d_weights;
    size_t weights_bytes;
    OcrDev embed_q, embed_sc, lm_head_w, final_norm_w;
    LOcrLayer layers[LOCR_NUM_LAYERS];

    // Official Qwen3.5-4B 1-layer MTP drafter + active OCR draft head (32,768 or 65,536 tokens)
    int has_mtp;
    int mtp_head_rows;
    OcrDev mtp_n_emb, mtp_n_hid, mtp_fc, mtp_norm, mtp_head_w, mtp_head_ids;
    LOcrLayer mtp_layer;

    // 24-layer ViT + base BF16 backup of all 50 linear_fc1/fc2 matrices for drift-free LoRA hot-swap
    LinferVit vit;
    OcrDev d_vit_fc_base;
    uint64_t vit_fc_off[25][2];
    size_t vit_fc_bytes[25][2];
    size_t vit_fc_total_bytes;

    // Hot-swappable LoRA state
    int lora_active;
    int lora_num_entries;
    char lora_path[512];
    char lora_name[128];
    uint64_t lora_ino;
    int64_t lora_mtime_sec;
    int64_t lora_mtime_nsec;
    int64_t lora_fsize;
    OcrDev d_lora_buf;
    LOcrLoraSlot lora_llm[LOCR_NUM_LAYERS][10];

    // Contiguous GDN recurrent+conv state + 3-slot O(1) BF16 speculative snapshot buffer + KV cache
    OcrDev d_gdn_state;
    size_t gdn_state_bytes;
    size_t gdn_snap_bytes;
    OcrDev d_gdn_snaps; // 3 * gdn_snap_bytes (for M=2..4 rollback after m=0,1,2)
    OcrDev d_kv_state;

    // Device scratch
    OcrDev d_scratch;
    OcrDev d_tok_ids;       // [LOCR_PREFILL_CHUNK] int32
    OcrDev d_vis_buf;       // [LOCR_PREFILL_CHUNK, 2560] F32
    OcrDev d_rope;          // [LOCR_MAX_POS + 64, 64] F32
    OcrDev d_h;             // [LOCR_PREFILL_CHUNK, 2560] F32
    OcrDev d_norm_raw_f32;  // [LOCR_PREFILL_CHUNK, 9216] F32
    OcrDev d_norm_had_bf16; // [LOCR_PREFILL_CHUNK, 9216] BF16
    OcrDev d_qa;            // [4, 144] OcrQA (up to 4 tokens x 144 groups of 64)
    OcrDev d_qkv;           // [LOCR_PREFILL_CHUNK, 8192] F32
    OcrDev d_z_or_k;        // [LOCR_PREFILL_CHUNK, 4096] F32
    OcrDev d_v_or_ab;       // [LOCR_PREFILL_CHUNK, 4096] F32
    OcrDev d_gdn_a;         // [LOCR_PREFILL_CHUNK, 32] F32
    OcrDev d_gdn_b;         // [LOCR_PREFILL_CHUNK, 32] F32
    OcrDev d_q_rot;         // [LOCR_PREFILL_CHUNK, 4096] F32
    OcrDev d_attn_out;      // [LOCR_PREFILL_CHUNK, 4096] F32
    OcrDev d_mlp_gate;      // [LOCR_PREFILL_CHUNK, 9216] F32
    OcrDev d_mlp_up;        // [LOCR_PREFILL_CHUNK, 9216] F32
    OcrDev d_lora_tmp;      // [LOCR_PREFILL_CHUNK, LOCR_MAX_LORA_RANK] F32
    OcrDev d_logits;        // [4, LOCR_VOCAB] F32
    OcrDev d_part_v;        // [4, 64] F32
    OcrDev d_part_i;        // [4, 64] int32
    OcrDev d_preds;         // [4] int32
    OcrDev d_ctl;           // [4] int32: [0]=cur_tok, [1]=pos, [2]=mtp_tok, [3]=mtp_pos
    OcrDev d_out_tokens;    // [LOCR_MAX_GEN] int32
    OcrDev d_mtp_e;         // [LOCR_PREFILL_CHUNK, 2560] F32
    OcrDev d_mtp_h;         // [LOCR_PREFILL_CHUNK, 2560] F32
    OcrDev d_mtp_last_h;    // [2560] F32

    float *rope_1d;

    // Captured CUDA Graphs for M = 1..16 (16-node Top-3 MTP tree!) + 4-pass parallel MTP draft + MTP KV refresh!
    void *g_step[17];
    void *g_mtp_draft4;
    void *g_mtp_refresh[5];

    // Persistent cross-page + intra-page N-gram memory (pre-seeded with common LaTeX/OCR token patterns)
    int32_t ngram_ring[LOCR_NGRAM_CAP];
    int ngram_len;
    int ngram_head;

    // Host vocab decoder table
    uint32_t vocab_size;
    uint32_t *vocab_offsets;
    uint8_t *vocab_special;
    uint8_t *vocab_bytes;
} LinferOcrSession;

typedef struct {
    char *text;
    int visual_tokens;
    int prompt_tokens;
    int generated_tokens;
    int verify_steps;
    int lora_active;
    char lora_name[128];
    double vit_ms;
    double prefill_ms;
    double decode_ms;
    double elapsed_ms;
} LinferOcrResult;

static inline double locr_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static inline uint32_t locr_crc32(const uint8_t *p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int k = 0; k < 8; ++k) c = (c & 1u) ? ((c >> 1) ^ 0xEDB88320u) : (c >> 1);
    }
    return c ^ 0xFFFFFFFFu;
}

static inline uint64_t locr_align256(uint64_t x) { return (x + 255ull) & ~255ull; }

static inline int locr_pread_full(int fd, void *dst, size_t len, uint64_t off) {
    uint8_t *p = (uint8_t *)dst;
    size_t got = 0;
    while (got < len) {
        ssize_t r = pread(fd, p + got, len - got, (off_t)(off + got));
        if (r < 0) { if (errno == EINTR) continue; return errno ? errno : EIO; }
        if (r == 0) return EIO;
        got += (size_t)r;
    }
    return 0;
}

typedef struct {
    int fd;
    uint8_t *dst;
    uint64_t base_off;
    size_t total_len;
    size_t chunk_sz;
    size_t next_off;
    int bad;
    pthread_mutex_t mu;
} LOcrPreadPool;

static inline void *locr_pread_worker(void *arg) {
    LOcrPreadPool *p = (LOcrPreadPool *)arg;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        size_t off = p->next_off;
        if (off >= p->total_len || p->bad) {
            pthread_mutex_unlock(&p->mu);
            return NULL;
        }
        size_t n = p->total_len - off < p->chunk_sz ? (p->total_len - off) : p->chunk_sz;
        p->next_off = off + n;
        pthread_mutex_unlock(&p->mu);
        if (locr_pread_full(p->fd, p->dst + off, n, p->base_off + off) != 0) {
            pthread_mutex_lock(&p->mu);
            p->bad = 1;
            pthread_mutex_unlock(&p->mu);
            return NULL;
        }
    }
}

static inline int locr_parallel_pread(int fd, void *dst, size_t len, uint64_t off) {
    if (len < (16u << 20)) return locr_pread_full(fd, dst, len, off);
    LOcrPreadPool pool = { fd, (uint8_t *)dst, off, len, 16u << 20, 0, 0, PTHREAD_MUTEX_INITIALIZER };
    pthread_t th[8];
    for (int i = 0; i < 8; ++i) pthread_create(&th[i], NULL, locr_pread_worker, &pool);
    for (int i = 0; i < 8; ++i) pthread_join(th[i], NULL);
    return pool.bad ? EIO : 0;
}

static inline int locr_load_cu(LOcrCuApi *cu) {
    memset(cu, 0, sizeof(*cu));
    cu->lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!cu->lib) return ENOENT;
    #define LOCR_SYM(fn) do { \
        *(void **)(&cu->fn) = dlsym(cu->lib, #fn); \
        if (!cu->fn) { dlclose(cu->lib); memset(cu, 0, sizeof(*cu)); return EINVAL; } \
    } while (0)
    LOCR_SYM(cuInit);
    LOCR_SYM(cuDeviceGet);
    LOCR_SYM(cuDevicePrimaryCtxRetain);
    LOCR_SYM(cuDevicePrimaryCtxRelease);
    LOCR_SYM(cuCtxSetCurrent);
    LOCR_SYM(cuStreamCreate);
    LOCR_SYM(cuStreamDestroy_v2);
    LOCR_SYM(cuStreamSynchronize);
    LOCR_SYM(cuStreamBeginCapture_v2);
    LOCR_SYM(cuStreamEndCapture);
    LOCR_SYM(cuGraphInstantiateWithFlags);
    LOCR_SYM(cuGraphLaunch);
    LOCR_SYM(cuGraphExecDestroy);
    LOCR_SYM(cuGraphDestroy);
    LOCR_SYM(cuMemAlloc_v2);
    LOCR_SYM(cuMemFree_v2);
    LOCR_SYM(cuMemsetD8Async);
    LOCR_SYM(cuMemcpyHtoD_v2);
    LOCR_SYM(cuMemcpyDtoH_v2);
    LOCR_SYM(cuMemcpyHtoDAsync_v2);
    LOCR_SYM(cuMemcpyDtoHAsync_v2);
    LOCR_SYM(cuMemcpyDtoDAsync_v2);
    LOCR_SYM(cuModuleLoadData);
    LOCR_SYM(cuModuleUnload);
    LOCR_SYM(cuModuleGetFunction);
    LOCR_SYM(cuLaunchKernel);
    LOCR_SYM(cuEventCreate);
    LOCR_SYM(cuEventDestroy_v2);
    LOCR_SYM(cuEventRecord);
    LOCR_SYM(cuEventElapsedTime);
    #undef LOCR_SYM
    return 0;
}

static inline const LOcrDirEntry *locr_find(const LOcrDirEntry *dir, uint32_t n, const char *name) {
    for (uint32_t i = 0; i < n; ++i) {
        if (strcmp(dir[i].name, name) == 0) return &dir[i];
    }
    return NULL;
}

static inline void locr_fmt_layer_key(char *dst, int l, const char *suffix) {
    dst[0] = 'l';
    dst[1] = '.';
    int p = 2;
    if (l >= 10) dst[p++] = (char)('0' + (l / 10));
    dst[p++] = (char)('0' + (l % 10));
    dst[p++] = '.';
    size_t sl = strlen(suffix);
    memcpy(dst + p, suffix, sl + 1);
}

static inline void locr_destroy_graphs(LinferOcrSession *s) {
    for (int m = 1; m <= 16; ++m) {
        if (s->g_step[m]) {
            s->cu.cuGraphExecDestroy(s->g_step[m]);
            s->g_step[m] = NULL;
        }
    }
    if (s->g_mtp_draft4) {
        s->cu.cuGraphExecDestroy(s->g_mtp_draft4);
        s->g_mtp_draft4 = NULL;
    }
    for (int k = 1; k <= 4; ++k) {
        if (s->g_mtp_refresh[k]) {
            s->cu.cuGraphExecDestroy(s->g_mtp_refresh[k]);
            s->g_mtp_refresh[k] = NULL;
        }
    }
}

static inline void locr_emit_verify_step_m(LinferOcrSession *s, int M);
static inline void locr_emit_mtp_draft4(LinferOcrSession *s);
static inline void locr_mtp_refresh_kv(LinferOcrSession *s, int k_refresh);

static inline void locr_prewarm_graphs(LinferOcrSession *s) {
    locr_destroy_graphs(s);
    for (int m = 1; m <= 4; ++m) {
        void *graph = NULL;
        if (s->cu.cuStreamBeginCapture_v2(s->stream, 2) == 0) {
            locr_emit_verify_step_m(s, m);
            if (s->cu.cuStreamEndCapture(s->stream, &graph) == 0 && graph) {
                s->cu.cuGraphInstantiateWithFlags(&s->g_step[m], graph, 0ull);
                s->cu.cuGraphDestroy(graph);
            }
        }
    }
    if (s->has_mtp) {
        void *tgraph = NULL;
        if (s->cu.cuStreamBeginCapture_v2(s->stream, 2) == 0) {
            locr_emit_verify_step_m(s, 8);
            if (s->cu.cuStreamEndCapture(s->stream, &tgraph) == 0 && tgraph) {
                s->cu.cuGraphInstantiateWithFlags(&s->g_step[8], tgraph, 0ull);
                s->cu.cuGraphDestroy(tgraph);
            }
        }
        void *graph = NULL;
        if (s->cu.cuStreamBeginCapture_v2(s->stream, 2) == 0) {
            locr_emit_mtp_draft4(s);
            if (s->cu.cuStreamEndCapture(s->stream, &graph) == 0 && graph) {
                s->cu.cuGraphInstantiateWithFlags(&s->g_mtp_draft4, graph, 0ull);
                s->cu.cuGraphDestroy(graph);
            }
        }
        for (int k = 1; k <= 4; ++k) {
            void *rgraph = NULL;
            if (s->cu.cuStreamBeginCapture_v2(s->stream, 2) == 0) {
                locr_mtp_refresh_kv(s, k);
                if (s->cu.cuStreamEndCapture(s->stream, &rgraph) == 0 && rgraph) {
                    s->cu.cuGraphInstantiateWithFlags(&s->g_mtp_refresh[k], rgraph, 0ull);
                    s->cu.cuGraphDestroy(rgraph);
                }
            }
        }
    }
}

static inline int locr_restore_vit_base(LinferOcrSession *s) {
    if (!s->d_vit_fc_base || !s->vit.weights_buf) return 0;
    size_t cur = 0;
    for (int l = 0; l <= s->vit.depth; ++l) {
        for (int slot = 0; slot < 2; ++slot) {
            size_t nb = s->vit_fc_bytes[l][slot];
            if (nb > 0) {
                int rc = s->cu.cuMemcpyDtoDAsync_v2(
                    s->vit.weights_buf + s->vit_fc_off[l][slot],
                    s->d_vit_fc_base + cur,
                    nb,
                    s->stream
                );
                if (rc != 0) return EIO;
                cur += nb;
            }
        }
    }
    return 0;
}

static inline void locr_ngram_push(LinferOcrSession *s, int32_t tok) {
    s->ngram_ring[s->ngram_head] = tok;
    s->ngram_head = (s->ngram_head + 1) % LOCR_NGRAM_CAP;
    if (s->ngram_len < LOCR_NGRAM_CAP) ++s->ngram_len;
}

// Greedy longest-match tokenizer over host.vocab solely to pre-seed N-gram memory with canonical LaTeX/OCR sequences.
static inline void locr_seed_phrase(LinferOcrSession *s, const char *phrase) {
    size_t plen = strlen(phrase), pos = 0;
    while (pos < plen) {
        int best_id = -1;
        size_t best_l = 0;
        for (uint32_t tid = 0; tid < 151643u && tid < s->vocab_size; ++tid) {
            if (s->vocab_special[tid]) continue;
            uint32_t b0 = s->vocab_offsets[tid], b1 = s->vocab_offsets[tid + 1];
            size_t l = (size_t)(b1 - b0);
            if (l > best_l && pos + l <= plen && memcmp(s->vocab_bytes + b0, phrase + pos, l) == 0) {
                best_l = l;
                best_id = (int)tid;
            }
        }
        if (best_id < 0 || best_l == 0) break;
        locr_ngram_push(s, best_id);
        pos += best_l;
    }
    locr_ngram_push(s, -1); // separator so cross-phrase spurious n-grams never match
}

// Propose up to 3 draft tokens [d1, d2, d3] from intra-page history + persistent cross-page LaTeX/OCR N-gram ring.
static inline int locr_propose_drafts(
    const LinferOcrSession *s, const int32_t *cur_gen, int cur_len, int32_t anchor, int32_t *out_drafts
) {
    int32_t ctx[3];
    ctx[2] = anchor;
    ctx[1] = (cur_len >= 1) ? cur_gen[cur_len - 1] : -2;
    ctx[0] = (cur_len >= 2) ? cur_gen[cur_len - 2] : -2;

    // 1. Search current page output first (3-gram, then 2-gram, then 1-gram on structural tokens)
    for (int order = 3; order >= 2; --order) {
        if (order == 3 && ctx[0] < 0) continue;
        if (order == 2 && ctx[1] < 0) continue;
        for (int i = cur_len - 1; i >= order - 1; --i) {
            int ok = 1;
            if (cur_gen[i] != ctx[2]) ok = 0;
            if (ok && order >= 2 && cur_gen[i - 1] != ctx[1]) ok = 0;
            if (ok && order >= 3 && cur_gen[i - 2] != ctx[0]) ok = 0;
            if (ok && i + 1 <= cur_len) {
                int nd = 0;
                for (int k = 1; k <= 3 && i + k <= cur_len; ++k) {
                    int32_t cand = (i + k < cur_len) ? cur_gen[i + k] : anchor;
                    if (cand < 0 || cand == 248046 || cand == 248044) break;
                    out_drafts[nd++] = cand;
                }
                if (nd > 0) return nd;
            }
        }
    }

    // 2. Search persistent cross-page / LaTeX-seeded N-gram ring (most recent first: 3-gram, then 2-gram)
    if (s->ngram_len >= 4) {
        for (int order = 3; order >= 2; --order) {
            if (order == 3 && ctx[0] < 0) continue;
            if (order == 2 && ctx[1] < 0) continue;
            for (int back = 4; back <= s->ngram_len - order; ++back) {
                int p = (s->ngram_head - back + LOCR_NGRAM_CAP * 2) % LOCR_NGRAM_CAP;
                if (s->ngram_ring[p] != ctx[2]) continue;
                int p1 = (p - 1 + LOCR_NGRAM_CAP) % LOCR_NGRAM_CAP;
                if (s->ngram_ring[p1] != ctx[1]) continue;
                if (order == 3) {
                    int p2 = (p - 2 + LOCR_NGRAM_CAP) % LOCR_NGRAM_CAP;
                    if (s->ngram_ring[p2] != ctx[0]) continue;
                }
                int nd = 0;
                for (int k = 1; k <= 3 && k < back; ++k) {
                    int pk = (p + k) % LOCR_NGRAM_CAP;
                    int32_t cand = s->ngram_ring[pk];
                    if (cand < 0 || cand == 248046 || cand == 248044) break;
                    out_drafts[nd++] = cand;
                }
                if (nd > 0) return nd;
            }
        }
    }
    return 0;
}

static inline int linfer_qwen35_ocr_reload_lora_locked(
    LinferOcrSession *s, const char *lora_path, int force
) {
    if (!s) return EINVAL;
    if (s->cu.cuCtxSetCurrent(s->ctx) != 0) return EIO;

    if (!lora_path || lora_path[0] == '\0') {
        if (s->lora_active) {
            locr_destroy_graphs(s);
            locr_restore_vit_base(s);
            s->cu.cuStreamSynchronize(s->stream);
            if (s->d_lora_buf) {
                s->cu.cuMemFree_v2(s->d_lora_buf);
                s->d_lora_buf = 0;
            }
            memset(s->lora_llm, 0, sizeof(s->lora_llm));
            s->lora_active = 0;
            s->lora_num_entries = 0;
            s->lora_path[0] = '\0';
            s->lora_name[0] = '\0';
            s->lora_ino = 0;
            locr_prewarm_graphs(s);
        }
        return 0;
    }

    struct stat st;
    if (stat(lora_path, &st) != 0) return errno ? errno : ENOENT;
    if (!force && s->lora_active && strcmp(s->lora_path, lora_path) == 0 &&
        (uint64_t)st.st_ino == s->lora_ino &&
        (int64_t)st.st_mtim.tv_sec == s->lora_mtime_sec &&
        (int64_t)st.st_mtim.tv_nsec == s->lora_mtime_nsec &&
        (int64_t)st.st_size == s->lora_fsize) {
        return 0;
    }

    if (st.st_size < 4096) return EINVAL;
    int fd = open(lora_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return errno ? errno : ENOENT;

    uint8_t hdr[256];
    if (locr_pread_full(fd, hdr, sizeof(hdr), 0) != 0) { close(fd); return EIO; }
    if (memcmp(hdr, "LLRA", 4) != 0) { close(fd); return EINVAL; }

    uint32_t ver = 0, n_ent = 0, max_rank = 0, payload_crc = 0, rec_crc = 0, hdr_crc = 0;
    uint64_t data_base = 0, payload_bytes = 0;
    memcpy(&ver, hdr + 4, 4);
    memcpy(&n_ent, hdr + 8, 4);
    memcpy(&max_rank, hdr + 12, 4);
    memcpy(&data_base, hdr + 16, 8);
    memcpy(&payload_bytes, hdr + 24, 8);
    memcpy(&payload_crc, hdr + 32, 4);
    memcpy(&rec_crc, hdr + 36, 4);
    memcpy(&hdr_crc, hdr + 168, 4);
    if (ver != 1 || max_rank > LOCR_MAX_LORA_RANK || n_ent > 1024 ||
        locr_crc32(hdr, 168) != hdr_crc ||
        data_base < 256ull + (uint64_t)n_ent * 40ull ||
        (uint64_t)st.st_size != data_base + payload_bytes) {
        close(fd);
        return EINVAL;
    }

    size_t rec_bytes = (size_t)n_ent * 40u;
    uint8_t *rec_buf = (uint8_t *)malloc(rec_bytes ? rec_bytes : 1u);
    uint8_t *pay_buf = (uint8_t *)malloc(payload_bytes ? (size_t)payload_bytes : 1u);
    if (!rec_buf || !pay_buf) {
        free(rec_buf); free(pay_buf); close(fd);
        return ENOMEM;
    }
    int rc = 0;
    if (rec_bytes > 0) rc = locr_pread_full(fd, rec_buf, rec_bytes, 256);
    if (rc == 0 && payload_bytes > 0) rc = locr_pread_full(fd, pay_buf, (size_t)payload_bytes, data_base);
    close(fd);
    if (rc != 0 || locr_crc32(rec_buf, rec_bytes) != rec_crc ||
        locr_crc32(pay_buf, (size_t)payload_bytes) != payload_crc) {
        free(rec_buf); free(pay_buf);
        return EINVAL;
    }

    OcrDev new_d_lora = 0;
    if (payload_bytes > 0) {
        if (s->cu.cuMemAlloc_v2(&new_d_lora, (size_t)payload_bytes) != 0) {
            free(rec_buf); free(pay_buf);
            return ENOMEM;
        }
        if (s->cu.cuMemcpyHtoD_v2(new_d_lora, pay_buf, (size_t)payload_bytes) != 0) {
            s->cu.cuMemFree_v2(new_d_lora);
            free(rec_buf); free(pay_buf);
            return EIO;
        }
    }
    free(pay_buf);

    locr_destroy_graphs(s);
    locr_restore_vit_base(s);
    LOcrLoraSlot new_llm[LOCR_NUM_LAYERS][10];
    memset(new_llm, 0, sizeof(new_llm));

    size_t vit_base_cur[25][2];
    memset(vit_base_cur, 0, sizeof(vit_base_cur));
    {
        size_t cur = 0;
        for (int l = 0; l <= s->vit.depth; ++l) {
            for (int slot = 0; slot < 2; ++slot) {
                vit_base_cur[l][slot] = cur;
                cur += s->vit_fc_bytes[l][slot];
            }
        }
    }

    for (uint32_t i = 0; i < n_ent; ++i) {
        const uint8_t *e = rec_buf + (size_t)i * 40u;
        uint16_t kind = 0, layer = 0, slot = 0, rank = 0;
        uint32_t out_f = 0, in_f = 0;
        float scale = 0.f;
        uint64_t a_off = 0, b_off = 0;
        memcpy(&kind, e + 0, 2);
        memcpy(&layer, e + 2, 2);
        memcpy(&slot, e + 4, 2);
        memcpy(&rank, e + 6, 2);
        memcpy(&out_f, e + 8, 4);
        memcpy(&in_f, e + 12, 4);
        memcpy(&scale, e + 16, 4);
        memcpy(&a_off, e + 24, 8);
        memcpy(&b_off, e + 32, 8);

        uint64_t a_len = (uint64_t)rank * in_f * 2ull;
        uint64_t b_len = (uint64_t)out_f * rank * 2ull;
        if (rank == 0 || rank > LOCR_MAX_LORA_RANK ||
            a_off + a_len > payload_bytes || b_off + b_len > payload_bytes) {
            if (new_d_lora) s->cu.cuMemFree_v2(new_d_lora);
            free(rec_buf);
            return EINVAL;
        }

        if (kind == 0) {
            if (layer >= LOCR_NUM_LAYERS || slot >= 10) {
                if (new_d_lora) s->cu.cuMemFree_v2(new_d_lora);
                free(rec_buf);
                return EINVAL;
            }
            new_llm[layer][slot] = (LOcrLoraSlot){
                new_d_lora + a_off, new_d_lora + b_off,
                (int)rank, (int)out_f, (int)in_f, scale
            };
        } else if (kind == 1) {
            if (layer > (uint16_t)s->vit.depth || slot >= 2 ||
                (uint64_t)out_f * in_f * 2ull != s->vit_fc_bytes[layer][slot]) {
                if (new_d_lora) s->cu.cuMemFree_v2(new_d_lora);
                free(rec_buf);
                return EINVAL;
            }
            OcrDev w_base = s->d_vit_fc_base + vit_base_cur[layer][slot];
            OcrDev w_dst = s->vit.weights_buf + s->vit_fc_off[layer][slot];
            OcrDev d_a = new_d_lora + a_off;
            OcrDev d_b = new_d_lora + b_off;
            int N = (int)out_f, K = (int)in_f, R = (int)rank;
            void *args[] = { &w_base, &d_a, &d_b, &w_dst, &N, &K, &R, &scale };
            s->cu.cuLaunchKernel(
                s->k_vit_apply_lora,
                (unsigned)((K + 31) / 32), (unsigned)((N + 7) / 8), 1,
                256, 1, 1, 0, s->stream, args, NULL
            );
        }
    }
    free(rec_buf);
    s->cu.cuStreamSynchronize(s->stream);

    if (s->d_lora_buf) s->cu.cuMemFree_v2(s->d_lora_buf);
    s->d_lora_buf = new_d_lora;
    memcpy(s->lora_llm, new_llm, sizeof(new_llm));
    s->lora_active = (n_ent > 0) ? 1 : 0;
    s->lora_num_entries = (int)n_ent;
    size_t plen = strlen(lora_path);
    if (plen >= sizeof(s->lora_path)) plen = sizeof(s->lora_path) - 1;
    memcpy(s->lora_path, lora_path, plen);
    s->lora_path[plen] = '\0';
    memcpy(s->lora_name, hdr + 40, 127);
    s->lora_name[127] = '\0';
    s->lora_ino = (uint64_t)st.st_ino;
    s->lora_mtime_sec = (int64_t)st.st_mtim.tv_sec;
    s->lora_mtime_nsec = (int64_t)st.st_mtim.tv_nsec;
    s->lora_fsize = (int64_t)st.st_size;
    locr_prewarm_graphs(s);
    return 0;
}

static inline int linfer_qwen35_ocr_reload_lora(
    LinferOcrSession *s, const char *lora_path, int force
) {
    if (!s) return EINVAL;
    pthread_mutex_lock(&s->mu);
    const char *target = (lora_path && strcmp(lora_path, "__CURRENT__") == 0) ? s->lora_path : lora_path;
    int rc = linfer_qwen35_ocr_reload_lora_locked(s, target, force);
    pthread_mutex_unlock(&s->mu);
    return rc;
}

static inline void linfer_qwen35_ocr_close(LinferOcrSession *s) {
    if (!s) return;
    if (s->cu.lib && s->ctx) {
        s->cu.cuCtxSetCurrent(s->ctx);
        locr_destroy_graphs(s);
        linfer_vit_close(&s->vit);
        if (s->d_vit_fc_base) s->cu.cuMemFree_v2(s->d_vit_fc_base);
        if (s->d_lora_buf) s->cu.cuMemFree_v2(s->d_lora_buf);
        if (s->d_scratch) s->cu.cuMemFree_v2(s->d_scratch);
        if (s->d_gdn_snaps) s->cu.cuMemFree_v2(s->d_gdn_snaps);
        if (s->d_gdn_state) s->cu.cuMemFree_v2(s->d_gdn_state);
        if (s->d_kv_state) s->cu.cuMemFree_v2(s->d_kv_state);
        if (s->d_weights) s->cu.cuMemFree_v2(s->d_weights);
        if (s->ev_vit0) s->cu.cuEventDestroy_v2(s->ev_vit0);
        if (s->ev_vit1) s->cu.cuEventDestroy_v2(s->ev_vit1);
        if (s->ev_pf1) s->cu.cuEventDestroy_v2(s->ev_pf1);
        if (s->mod) s->cu.cuModuleUnload(s->mod);
        if (s->stream) s->cu.cuStreamDestroy_v2(s->stream);
        s->cu.cuDevicePrimaryCtxRelease(s->dev);
        dlclose(s->cu.lib);
    }
    free(s->rope_1d);
    free(s->vocab_offsets);
    free(s->vocab_special);
    free(s->vocab_bytes);
    pthread_mutex_destroy(&s->mu);
    free(s);
}

static inline void locr_repack_matrix(LinferOcrSession *s, OcrDev w, uint32_t rows, uint32_t cols) {
    uint64_t tiles = ((uint64_t)(rows + 63u) / 64ull) * ((uint64_t)(cols + 63u) / 64ull);
    unsigned gy = (unsigned)((tiles + 59999ull) / 60000ull);
    unsigned gx = (gy > 1u) ? 60000u : (unsigned)tiles;
    void *args[] = { &w, &tiles };
    s->cu.cuLaunchKernel(s->k_repack_nvfp4, gx, gy, 1, 64, 1, 1, 0, s->stream, args, NULL);
}

static inline int linfer_qwen35_ocr_open(
    LinferOcrSession **out_s, const char *locr_path, const char *vit_path_opt, const char *lora_path_opt
) {
    if (!out_s || !locr_path) return EINVAL;
    *out_s = NULL;

    int fd = open(locr_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return errno ? errno : ENOENT;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 4096) { close(fd); return EINVAL; }

    uint8_t hdr[128];
    if (locr_pread_full(fd, hdr, sizeof(hdr), 0) != 0) { close(fd); return EIO; }
    if (memcmp(hdr, "LOCR", 4) != 0) { close(fd); return EINVAL; }

    uint32_t ver = 0, n_rec = 0, n_layers = 0, hidden = 0, inter = 0, vocab = 0, rec_crc = 0, hdr_crc = 0;
    uint64_t data_base = 0, gpu_bytes = 0, host_off = 0, host_bytes = 0;
    memcpy(&ver, hdr + 4, 4);
    memcpy(&n_rec, hdr + 8, 4);
    memcpy(&n_layers, hdr + 12, 4);
    memcpy(&hidden, hdr + 16, 4);
    memcpy(&inter, hdr + 20, 4);
    memcpy(&vocab, hdr + 24, 4);
    memcpy(&data_base, hdr + 28, 8);
    memcpy(&gpu_bytes, hdr + 36, 8);
    memcpy(&host_off, hdr + 44, 8);
    memcpy(&host_bytes, hdr + 52, 8);
    memcpy(&rec_crc, hdr + 60, 4);
    memcpy(&hdr_crc, hdr + 64, 4);
    if (ver != 1 || locr_crc32(hdr, 64) != hdr_crc ||
        n_layers != LOCR_NUM_LAYERS || hidden != LOCR_H || inter != LOCR_I || vocab != LOCR_VOCAB ||
        n_rec == 0 || n_rec > 2048 || data_base < 128ull + (uint64_t)n_rec * 96ull ||
        (uint64_t)st.st_size != host_off + host_bytes || host_off != data_base + gpu_bytes) {
        close(fd);
        return EINVAL;
    }

    size_t raw_dir_bytes = (size_t)n_rec * 96u;
    uint8_t *raw_dir = (uint8_t *)malloc(raw_dir_bytes);
    LOcrDirEntry *dir = (LOcrDirEntry *)calloc(n_rec, sizeof(LOcrDirEntry));
    if (!raw_dir || !dir) { free(raw_dir); free(dir); close(fd); return ENOMEM; }
    if (locr_pread_full(fd, raw_dir, raw_dir_bytes, 128) != 0 ||
        locr_crc32(raw_dir, raw_dir_bytes) != rec_crc) {
        free(raw_dir); free(dir); close(fd);
        return EINVAL;
    }
    for (uint32_t i = 0; i < n_rec; ++i) {
        const uint8_t *e = raw_dir + (size_t)i * 96u;
        memcpy(dir[i].name, e, 56);
        dir[i].name[55] = '\0';
        memcpy(&dir[i].fmt, e + 56, 2);
        memcpy(&dir[i].is_gpu, e + 58, 2);
        memcpy(&dir[i].rows, e + 60, 4);
        memcpy(&dir[i].cols, e + 64, 4);
        memcpy(&dir[i].offset, e + 72, 8);
        memcpy(&dir[i].bytes, e + 80, 8);
        memcpy(&dir[i].crc32, e + 88, 4);
        uint64_t lim = dir[i].is_gpu ? gpu_bytes : host_bytes;
        if (dir[i].offset > lim || dir[i].bytes > lim - dir[i].offset) {
            free(raw_dir); free(dir); close(fd);
            return EINVAL;
        }
    }
    free(raw_dir);

    LinferOcrSession *s = (LinferOcrSession *)calloc(1, sizeof(LinferOcrSession));
    if (!s) { free(dir); close(fd); return ENOMEM; }
    pthread_mutex_init(&s->mu, NULL);

    int rc = locr_load_cu(&s->cu);
    if (rc != 0) { free(dir); close(fd); linfer_qwen35_ocr_close(s); return rc; }
    if (s->cu.cuInit(0) != 0 ||
        s->cu.cuDeviceGet(&s->dev, 0) != 0 ||
        s->cu.cuDevicePrimaryCtxRetain(&s->ctx, s->dev) != 0 ||
        s->cu.cuCtxSetCurrent(s->ctx) != 0 ||
        s->cu.cuStreamCreate(&s->stream, 1u) != 0 ||
        s->cu.cuEventCreate(&s->ev_vit0, 0u) != 0 ||
        s->cu.cuEventCreate(&s->ev_vit1, 0u) != 0 ||
        s->cu.cuEventCreate(&s->ev_pf1, 0u) != 0 ||
        s->cu.cuModuleLoadData(&s->mod, linfer_qwen35_ocr_ptx) != 0) {
        free(dir); close(fd); linfer_qwen35_ocr_close(s);
        return EIO;
    }

    #define LOCR_FN(dst, sym) do { \
        if (s->cu.cuModuleGetFunction(&(s->dst), s->mod, sym) != 0) { \
            free(dir); close(fd); linfer_qwen35_ocr_close(s); return EINVAL; \
        } \
    } while (0)
    LOCR_FN(k_repack_nvfp4, "k_ocr_repack_nvfp4");
    LOCR_FN(k_embed, "k_ocr_embed");
    LOCR_FN(k_rmsnorm_p1_fwht64, "k_ocr_rmsnorm_p1_fwht64");
    LOCR_FN(k_fwht64, "k_ocr_fwht64");
    LOCR_FN(k_swiglu_fwht64, "k_ocr_swiglu_fwht64");
    LOCR_FN(k_gemm_omma64, "k_ocr_gemm_omma64");
    LOCR_FN(k_gemm_omma8_s4, "k_ocr_gemm_omma8_s4");
    LOCR_FN(k_gemm_dp4a_1, "k_ocr_gemm_dp4a_1");
    LOCR_FN(k_gemm_dp4a_8_1, "k_ocr_gemm_dp4a_8_1");
    LOCR_FN(k_gemm_dp4a_2, "k_ocr_gemm_dp4a_2");
    LOCR_FN(k_gemm_dp4a_4, "k_ocr_gemm_dp4a_4");
    LOCR_FN(k_gdn_ab_bf16, "k_ocr_gdn_ab_bf16");
    LOCR_FN(k_gdn_step, "k_ocr_gdn_step");
    LOCR_FN(k_gdn_restore_snap, "k_ocr_gdn_restore_snap");
    LOCR_FN(k_gdn_conv_prefill, "k_ocr_gdn_conv_prefill");
    LOCR_FN(k_gdn_rec_prefill, "k_ocr_gdn_rec_prefill");
    LOCR_FN(k_gdn_norm_prefill, "k_ocr_gdn_norm_prefill");
    LOCR_FN(k_sa_prep_prefill, "k_ocr_sa_prep_prefill");
    LOCR_FN(k_sa_flash_prefill, "k_ocr_sa_flash_prefill");
    LOCR_FN(k_sa_kv_write_m, "k_ocr_sa_kv_write_m");
    LOCR_FN(k_sa_decode_m, "k_ocr_sa_decode_m");
    LOCR_FN(k_lora_down, "k_ocr_lora_down");
    LOCR_FN(k_lora_up, "k_ocr_lora_up");
    LOCR_FN(k_vit_apply_lora, "k_ocr_vit_apply_lora");
    LOCR_FN(k_argmax_part, "k_ocr_argmax_part");
    LOCR_FN(k_argmax_pick, "k_ocr_argmax_pick");
    LOCR_FN(k_mtp_concat_norm_fwht64, "k_ocr_mtp_concat_norm_fwht64");
    LOCR_FN(k_mtp_top2_part, "k_ocr_mtp_top2_part");
    LOCR_FN(k_mtp_pick, "k_ocr_mtp_pick");
    LOCR_FN(k_tree_compact, "k_ocr_tree_compact");
    #undef LOCR_FN

    uint8_t *gpu_host = (uint8_t *)malloc((size_t)gpu_bytes);
    uint8_t *host_blob = (uint8_t *)malloc((size_t)host_bytes);
    if (!gpu_host || !host_blob) {
        free(gpu_host); free(host_blob); free(dir); close(fd);
        linfer_qwen35_ocr_close(s);
        return ENOMEM;
    }
    if (locr_parallel_pread(fd, gpu_host, (size_t)gpu_bytes, data_base) != 0 ||
        locr_pread_full(fd, host_blob, (size_t)host_bytes, host_off) != 0) {
        free(gpu_host); free(host_blob); free(dir); close(fd);
        linfer_qwen35_ocr_close(s);
        return EIO;
    }
    close(fd);

    if (s->cu.cuMemAlloc_v2(&s->d_weights, (size_t)gpu_bytes) != 0 ||
        s->cu.cuMemcpyHtoD_v2(s->d_weights, gpu_host, (size_t)gpu_bytes) != 0) {
        free(gpu_host); free(host_blob); free(dir);
        linfer_qwen35_ocr_close(s);
        return ENOMEM;
    }
    s->weights_bytes = (size_t)gpu_bytes;
    free(gpu_host);

    // Repack every FMT_NVFP4_HAD64 (fmt == 8) tensor in-place on GPU into 512B warp-coalesced chunk order!
    for (uint32_t i = 0; i < n_rec; ++i) {
        if (dir[i].is_gpu && (dir[i].fmt == 7 || dir[i].fmt == 8)) {
            locr_repack_matrix(s, s->d_weights + dir[i].offset, dir[i].rows, dir[i].cols);
        }
    }
    s->cu.cuStreamSynchronize(s->stream);

    #define LOCR_REQ_GPU(dst, key) do { \
        const LOcrDirEntry *ent = locr_find(dir, n_rec, key); \
        if (!ent || !ent->is_gpu) { free(host_blob); free(dir); linfer_qwen35_ocr_close(s); return EINVAL; } \
        (dst) = s->d_weights + ent->offset; \
    } while (0)

    LOCR_REQ_GPU(s->embed_q, "embed.q");
    LOCR_REQ_GPU(s->embed_sc, "embed.sc");
    LOCR_REQ_GPU(s->lm_head_w, "lm_head.w");
    LOCR_REQ_GPU(s->final_norm_w, "final_norm.w");

    char kbuf[64];
    for (int l = 0; l < LOCR_NUM_LAYERS; ++l) {
        LOcrLayer *ly = &s->layers[l];
        ly->is_sa = ((l & 3) == 3) ? 1 : 0;
        locr_fmt_layer_key(kbuf, l, "in_norm");   LOCR_REQ_GPU(ly->in_norm, kbuf);
        locr_fmt_layer_key(kbuf, l, "post_norm"); LOCR_REQ_GPU(ly->post_norm, kbuf);
        if (!ly->is_sa) {
            locr_fmt_layer_key(kbuf, l, "gdn.qkv");  LOCR_REQ_GPU(ly->gdn_qkv, kbuf);
            locr_fmt_layer_key(kbuf, l, "gdn.z");    LOCR_REQ_GPU(ly->gdn_z, kbuf);
            locr_fmt_layer_key(kbuf, l, "gdn.a");    LOCR_REQ_GPU(ly->gdn_a, kbuf);
            locr_fmt_layer_key(kbuf, l, "gdn.b");    LOCR_REQ_GPU(ly->gdn_b, kbuf);
            locr_fmt_layer_key(kbuf, l, "gdn.conv"); LOCR_REQ_GPU(ly->gdn_conv, kbuf);
            locr_fmt_layer_key(kbuf, l, "gdn.alog"); LOCR_REQ_GPU(ly->gdn_alog, kbuf);
            locr_fmt_layer_key(kbuf, l, "gdn.dtb");  LOCR_REQ_GPU(ly->gdn_dtb, kbuf);
            locr_fmt_layer_key(kbuf, l, "gdn.norm"); LOCR_REQ_GPU(ly->gdn_norm, kbuf);
            locr_fmt_layer_key(kbuf, l, "gdn.out");  LOCR_REQ_GPU(ly->gdn_out, kbuf);
        } else {
            locr_fmt_layer_key(kbuf, l, "sa.q");  LOCR_REQ_GPU(ly->sa_q, kbuf);
            locr_fmt_layer_key(kbuf, l, "sa.k");  LOCR_REQ_GPU(ly->sa_k, kbuf);
            locr_fmt_layer_key(kbuf, l, "sa.v");  LOCR_REQ_GPU(ly->sa_v, kbuf);
            locr_fmt_layer_key(kbuf, l, "sa.o");  LOCR_REQ_GPU(ly->sa_o, kbuf);
            locr_fmt_layer_key(kbuf, l, "sa.qn"); LOCR_REQ_GPU(ly->sa_qn, kbuf);
            locr_fmt_layer_key(kbuf, l, "sa.kn"); LOCR_REQ_GPU(ly->sa_kn, kbuf);
        }
        locr_fmt_layer_key(kbuf, l, "mlp.gate"); LOCR_REQ_GPU(ly->mlp_gate, kbuf);
        locr_fmt_layer_key(kbuf, l, "mlp.up");   LOCR_REQ_GPU(ly->mlp_up, kbuf);
        locr_fmt_layer_key(kbuf, l, "mlp.down"); LOCR_REQ_GPU(ly->mlp_down, kbuf);
    }

    if (locr_find(dir, n_rec, "mtp.fc") != NULL) {
        s->has_mtp = 1;
        s->mtp_layer.is_sa = 1;
        LOCR_REQ_GPU(s->mtp_n_emb, "mtp.n_emb");
        LOCR_REQ_GPU(s->mtp_n_hid, "mtp.n_hid");
        LOCR_REQ_GPU(s->mtp_fc, "mtp.fc");
        LOCR_REQ_GPU(s->mtp_layer.in_norm, "mtp.in_norm");
        LOCR_REQ_GPU(s->mtp_layer.post_norm, "mtp.post_norm");
        LOCR_REQ_GPU(s->mtp_layer.sa_q, "mtp.sa.q");
        LOCR_REQ_GPU(s->mtp_layer.sa_k, "mtp.sa.k");
        LOCR_REQ_GPU(s->mtp_layer.sa_v, "mtp.sa.v");
        LOCR_REQ_GPU(s->mtp_layer.sa_o, "mtp.sa.o");
        LOCR_REQ_GPU(s->mtp_layer.sa_qn, "mtp.sa.qn");
        LOCR_REQ_GPU(s->mtp_layer.sa_kn, "mtp.sa.kn");
        LOCR_REQ_GPU(s->mtp_layer.mlp_gate, "mtp.mlp.gate");
        LOCR_REQ_GPU(s->mtp_layer.mlp_up, "mtp.mlp.up");
        LOCR_REQ_GPU(s->mtp_layer.mlp_down, "mtp.mlp.down");
        LOCR_REQ_GPU(s->mtp_norm, "mtp.norm");
        LOCR_REQ_GPU(s->mtp_head_w, "mtp.head.w");
        LOCR_REQ_GPU(s->mtp_head_ids, "mtp.head.ids");
        const LOcrDirEntry *mh = locr_find(dir, n_rec, "mtp.head.w");
        s->mtp_head_rows = mh ? (int)mh->rows : 32768;
    }
    #undef LOCR_REQ_GPU

    const LOcrDirEntry *vent = locr_find(dir, n_rec, "host.vocab");
    if (!vent || vent->is_gpu || vent->bytes < 16) {
        free(host_blob); free(dir); linfer_qwen35_ocr_close(s);
        return EINVAL;
    }
    {
        const uint8_t *vb = host_blob + vent->offset;
        uint32_t vsz = 0;
        memcpy(&vsz, vb, 4);
        size_t off_bytes = (size_t)(vsz + 1u) * 4u;
        size_t hdr_end = ((4u + off_bytes + (size_t)vsz) + 3u) & ~3u;
        if (vsz != LOCR_VOCAB || hdr_end > vent->bytes) {
            free(host_blob); free(dir); linfer_qwen35_ocr_close(s);
            return EINVAL;
        }
        s->vocab_size = vsz;
        s->vocab_offsets = (uint32_t *)malloc(off_bytes);
        s->vocab_special = (uint8_t *)malloc(vsz);
        size_t raw_len = (size_t)vent->bytes - hdr_end;
        s->vocab_bytes = (uint8_t *)malloc(raw_len ? raw_len : 1u);
        if (!s->vocab_offsets || !s->vocab_special || !s->vocab_bytes) {
            free(host_blob); free(dir); linfer_qwen35_ocr_close(s);
            return ENOMEM;
        }
        memcpy(s->vocab_offsets, vb + 4, off_bytes);
        memcpy(s->vocab_special, vb + 4 + off_bytes, vsz);
        if (raw_len > 0) memcpy(s->vocab_bytes, vb + hdr_end, raw_len);
        if (s->vocab_offsets[vsz] > raw_len) {
            free(host_blob); free(dir); linfer_qwen35_ocr_close(s);
            return EINVAL;
        }
    }
    free(host_blob);
    free(dir);

    // Pre-seed cross-page N-gram memory with canonical LaTeX/Markdown OCR structural macros
    static const char *const k_seed_phrases[] = {
        "\\frac{1}{2}", "\\sqrt{x^2 + y^2}",
        "\\begin{aligned}\n", "\n\\end{aligned}", "\\begin{pmatrix}\n", "\n\\end{pmatrix}",
        "\\int_{0}^{\\infty}", "\\sum_{i=1}^{n}", "\\forall x \\in \\mathbb{R}"
    };
    for (size_t i = 0; i < sizeof(k_seed_phrases) / sizeof(k_seed_phrases[0]); ++i) {
        locr_seed_phrase(s, k_seed_phrases[i]);
    }

    char auto_vit_path[1024];
    const char *vit_path = vit_path_opt;
    if (!vit_path || vit_path[0] == '\0') {
        size_t n = strlen(locr_path);
        if (n + 16 >= sizeof(auto_vit_path)) { linfer_qwen35_ocr_close(s); return EINVAL; }
        const char *dot = strrchr(locr_path, '.');
        size_t stem_len = (dot && strcmp(dot, ".locr") == 0) ? (size_t)(dot - locr_path) : n;
        memcpy(auto_vit_path, locr_path, stem_len);
        memcpy(auto_vit_path + stem_len, ".linfer.vit", 12);
        vit_path = auto_vit_path;
    }

    LinferVitCuApi vapi = {
        s->cu.cuMemAlloc_v2,
        s->cu.cuMemFree_v2,
        s->cu.cuMemcpyHtoD_v2,
        s->cu.cuMemcpyHtoDAsync_v2,
        s->cu.cuMemcpyDtoH_v2,
        s->cu.cuModuleLoadData,
        s->cu.cuModuleUnload,
        s->cu.cuModuleGetFunction,
        s->cu.cuLaunchKernel,
        s->cu.cuStreamSynchronize
    };
    rc = linfer_vit_open(&s->vit, &vapi, vit_path, 4096);
    if (rc != 0 || s->vit.out_dim != LOCR_H || s->vit.depth != 24) {
        linfer_qwen35_ocr_close(s);
        return rc ? rc : EINVAL;
    }

    {
        size_t tot = 0;
        for (int l = 0; l < s->vit.depth; ++l) {
            s->vit_fc_off[l][0] = s->vit.blk[l].fc1_w - s->vit.weights_buf;
            s->vit_fc_bytes[l][0] = (size_t)s->vit.ffn_dim * (size_t)s->vit.hidden * 2u;
            s->vit_fc_off[l][1] = s->vit.blk[l].fc2_w - s->vit.weights_buf;
            s->vit_fc_bytes[l][1] = (size_t)s->vit.hidden * (size_t)s->vit.ffn_dim * 2u;
            tot += s->vit_fc_bytes[l][0] + s->vit_fc_bytes[l][1];
        }
        size_t hm = (size_t)s->vit.hidden * (size_t)s->vit.merge_size * (size_t)s->vit.merge_size;
        s->vit_fc_off[s->vit.depth][0] = s->vit.mm0_w - s->vit.weights_buf;
        s->vit_fc_bytes[s->vit.depth][0] = hm * hm * 2u;
        s->vit_fc_off[s->vit.depth][1] = s->vit.mm2_w - s->vit.weights_buf;
        s->vit_fc_bytes[s->vit.depth][1] = (size_t)s->vit.out_dim * hm * 2u;
        tot += s->vit_fc_bytes[s->vit.depth][0] + s->vit_fc_bytes[s->vit.depth][1];
        s->vit_fc_total_bytes = tot;
        if (s->cu.cuMemAlloc_v2(&s->d_vit_fc_base, tot) != 0) {
            linfer_qwen35_ocr_close(s);
            return ENOMEM;
        }
        size_t cur = 0;
        for (int l = 0; l <= s->vit.depth; ++l) {
            for (int slot = 0; slot < 2; ++slot) {
                size_t nb = s->vit_fc_bytes[l][slot];
                s->cu.cuMemcpyDtoDAsync_v2(
                    s->d_vit_fc_base + cur,
                    s->vit.weights_buf + s->vit_fc_off[l][slot],
                    nb,
                    s->stream
                );
                cur += nb;
            }
        }
        s->cu.cuStreamSynchronize(s->stream);
    }

    // Allocate contiguous GDN state + 3 speculative snapshot slots + FullAttn KV caches
    {
        uint64_t gdn_sz = 0, snap_sz = 0, kv_sz = 0;
        for (int l = 0; l < LOCR_NUM_LAYERS; ++l) {
            LOcrLayer *ly = &s->layers[l];
            if (!ly->is_sa) {
                ly->gdn_hist_off = (size_t)gdn_sz;
                gdn_sz = locr_align256(gdn_sz + 3ull * 8192ull * 4ull);
                ly->gdn_rec_off = (size_t)gdn_sz;
                gdn_sz = locr_align256(gdn_sz + 32ull * 128ull * 128ull * 2ull);
                ly->snap_hist_off = (size_t)snap_sz;
                snap_sz = locr_align256(snap_sz + 3ull * 8192ull * 4ull);
                ly->snap_rec_off = (size_t)snap_sz;
                snap_sz = locr_align256(snap_sz + 32ull * 128ull * 128ull * 2ull);
            } else {
                kv_sz = locr_align256(kv_sz + (uint64_t)LOCR_MAX_POS * 4ull * 256ull * 4ull);
                kv_sz = locr_align256(kv_sz + (uint64_t)LOCR_MAX_POS * 4ull * 256ull * 4ull);
            }
        }
        if (s->has_mtp) {
            kv_sz = locr_align256(kv_sz + (uint64_t)LOCR_MAX_POS * 4ull * 256ull * 4ull);
            kv_sz = locr_align256(kv_sz + (uint64_t)LOCR_MAX_POS * 4ull * 256ull * 4ull);
        }
        s->gdn_state_bytes = (size_t)gdn_sz;
        s->gdn_snap_bytes = (size_t)snap_sz;
        if (s->cu.cuMemAlloc_v2(&s->d_gdn_state, s->gdn_state_bytes) != 0 ||
            s->cu.cuMemAlloc_v2(&s->d_gdn_snaps, 8u * s->gdn_snap_bytes) != 0 ||
            s->cu.cuMemAlloc_v2(&s->d_kv_state, (size_t)kv_sz) != 0) {
            linfer_qwen35_ocr_close(s);
            return ENOMEM;
        }
        uint64_t kv_cur = 0;
        for (int l = 0; l < LOCR_NUM_LAYERS; ++l) {
            LOcrLayer *ly = &s->layers[l];
            if (!ly->is_sa) {
                ly->conv_hist = s->d_gdn_state + ly->gdn_hist_off;
                ly->rec_state = s->d_gdn_state + ly->gdn_rec_off;
            } else {
                ly->kv_k = s->d_kv_state + kv_cur; kv_cur = locr_align256(kv_cur + (uint64_t)LOCR_MAX_POS * 4ull * 256ull * 4ull);
                ly->kv_v = s->d_kv_state + kv_cur; kv_cur = locr_align256(kv_cur + (uint64_t)LOCR_MAX_POS * 4ull * 256ull * 4ull);
            }
        }
        if (s->has_mtp) {
            s->mtp_layer.kv_k = s->d_kv_state + kv_cur; kv_cur = locr_align256(kv_cur + (uint64_t)LOCR_MAX_POS * 4ull * 256ull * 4ull);
            s->mtp_layer.kv_v = s->d_kv_state + kv_cur; kv_cur = locr_align256(kv_cur + (uint64_t)LOCR_MAX_POS * 4ull * 256ull * 4ull);
        }
    }

    // Allocate scratch buffers
    {
        uint64_t sc = 0;
        const uint64_t M = LOCR_PREFILL_CHUNK;
        #define LOCR_ALLOC_SC(dst, bytes) do { \
            (dst) = sc; sc = locr_align256(sc + (uint64_t)(bytes)); \
        } while (0)
        LOCR_ALLOC_SC(s->d_tok_ids, M * 4ull);
        LOCR_ALLOC_SC(s->d_vis_buf, M * LOCR_H * 4ull);
        LOCR_ALLOC_SC(s->d_rope, (uint64_t)(LOCR_MAX_POS + 64) * 64ull * 4ull);
        LOCR_ALLOC_SC(s->d_h, M * LOCR_H * 4ull);
        LOCR_ALLOC_SC(s->d_norm_raw_f32, M * LOCR_I * 4ull);
        LOCR_ALLOC_SC(s->d_norm_had_bf16, M * 144ull * 64ull); // holds OcrQA4 [M, 144] for OMMA.SF.16864 prefill!
        LOCR_ALLOC_SC(s->d_qa, 16ull * 144ull * LOCR_QA_BYTES);
        LOCR_ALLOC_SC(s->d_qkv, M * 8192ull * 4ull);
        LOCR_ALLOC_SC(s->d_z_or_k, M * 4096ull * 4ull);
        LOCR_ALLOC_SC(s->d_v_or_ab, M * 4096ull * 4ull);
        LOCR_ALLOC_SC(s->d_gdn_a, M * 32ull * 4ull);
        LOCR_ALLOC_SC(s->d_gdn_b, M * 32ull * 4ull);
        LOCR_ALLOC_SC(s->d_q_rot, M * 4096ull * 4ull);
        LOCR_ALLOC_SC(s->d_attn_out, M * 4096ull * 4ull);
        LOCR_ALLOC_SC(s->d_mlp_gate, M * LOCR_I * 4ull);
        LOCR_ALLOC_SC(s->d_mlp_up, M * LOCR_I * 4ull);
        LOCR_ALLOC_SC(s->d_lora_tmp, M * LOCR_MAX_LORA_RANK * 4ull);
        LOCR_ALLOC_SC(s->d_logits, 16ull * (uint64_t)LOCR_VOCAB * 4ull);
        LOCR_ALLOC_SC(s->d_part_v, 16ull * 256ull * 4ull);
        LOCR_ALLOC_SC(s->d_part_i, 16ull * 256ull * 4ull);
        LOCR_ALLOC_SC(s->d_preds, 128ull);
        LOCR_ALLOC_SC(s->d_ctl, 64ull);
        LOCR_ALLOC_SC(s->d_out_tokens, (uint64_t)LOCR_MAX_GEN * 4ull);
        LOCR_ALLOC_SC(s->d_mtp_e, M * LOCR_H * 4ull);
        LOCR_ALLOC_SC(s->d_mtp_h, M * LOCR_H * 4ull);
        LOCR_ALLOC_SC(s->d_mtp_last_h, LOCR_H * 4ull);
        #undef LOCR_ALLOC_SC

        if (s->cu.cuMemAlloc_v2(&s->d_scratch, (size_t)sc) != 0) {
            linfer_qwen35_ocr_close(s);
            return ENOMEM;
        }
        s->d_tok_ids += s->d_scratch;
        s->d_vis_buf += s->d_scratch;
        s->d_rope += s->d_scratch;
        s->d_h += s->d_scratch;
        s->d_norm_raw_f32 += s->d_scratch;
        s->d_norm_had_bf16 += s->d_scratch;
        s->d_qa += s->d_scratch;
        s->d_qkv += s->d_scratch;
        s->d_z_or_k += s->d_scratch;
        s->d_v_or_ab += s->d_scratch;
        s->d_gdn_a += s->d_scratch;
        s->d_gdn_b += s->d_scratch;
        s->d_q_rot += s->d_scratch;
        s->d_attn_out += s->d_scratch;
        s->d_mlp_gate += s->d_scratch;
        s->d_mlp_up += s->d_scratch;
        s->d_lora_tmp += s->d_scratch;
        s->d_logits += s->d_scratch;
        s->d_part_v += s->d_scratch;
        s->d_part_i += s->d_scratch;
        s->d_preds += s->d_scratch;
        s->d_ctl += s->d_scratch;
        s->d_out_tokens += s->d_scratch;
        s->d_mtp_e += s->d_scratch;
        s->d_mtp_h += s->d_scratch;
        s->d_mtp_last_h += s->d_scratch;
    }

    s->rope_1d = (float *)malloc((size_t)(LOCR_MAX_POS + 64) * 64u * sizeof(float));
    if (!s->rope_1d) { linfer_qwen35_ocr_close(s); return ENOMEM; }
    for (int p = 0; p < LOCR_MAX_POS + 64; ++p) {
        for (int k = 0; k < 32; ++k) {
            double inv_freq = pow(10000000.0, -(double)(2 * k) / 64.0);
            double ang = (double)p * inv_freq;
            s->rope_1d[(size_t)p * 64 + 2 * k]     = (float)cos(ang);
            s->rope_1d[(size_t)p * 64 + 2 * k + 1] = (float)sin(ang);
        }
    }

    if (lora_path_opt && lora_path_opt[0] != '\0') {
        rc = linfer_qwen35_ocr_reload_lora_locked(s, lora_path_opt, 1);
        if (rc != 0) {
            linfer_qwen35_ocr_close(s);
            return rc;
        }
    } else {
        locr_prewarm_graphs(s);
    }

    *out_s = s;
    return 0;
}

static inline void locr_apply_lora(
    LinferOcrSession *s, const LOcrLoraSlot *sl, OcrDev x_raw_f32, OcrDev y_f32, int M
) {
    if (!s->lora_active || !sl || sl->rank <= 0) return;
    int K = sl->in_f, N = sl->out_f, R = sl->rank;
    float sc = sl->scale;
    OcrDev dA = sl->d_A, dB = sl->d_B, tmp = s->d_lora_tmp;
    void *a_dn[] = { &x_raw_f32, &dA, &tmp, &K, &R, &sc };
    s->cu.cuLaunchKernel(s->k_lora_down, (unsigned)R, (unsigned)M, 1, 128, 1, 1, 0, s->stream, a_dn, NULL);
    void *a_up[] = { &tmp, &dB, &y_f32, &N, &R };
    s->cu.cuLaunchKernel(s->k_lora_up, (unsigned)((N + 255) / 256), (unsigned)M, 1, 256, 1, 1, 0, s->stream, a_up, NULL);
}

static inline void locr_launch_dp4a(
    LinferOcrSession *s, int M, OcrDev qa, int K,
    OcrDev W0, OcrDev y0, int N0, int mode0,
    OcrDev W1, OcrDev y1, int N1, int mode1,
    OcrDev W2, OcrDev y2, int N2, int mode2
) {
    LOcrJobs J;
    memset(&J, 0, sizeof(J));
    J.q = qa;
    J.qstride = K / 64;
    J.M = M;
    int cur = 0, n = 0;
    J.first[0] = 0;
    J.j[0] = (LOcrJob){ W0, y0, N0, K / 64, mode0, 0 };
    cur += N0 / 64;
    n = 1;
    J.first[1] = cur;
    if (W1 && N1 > 0) {
        J.j[1] = (LOcrJob){ W1, y1, N1, K / 64, mode1, 0 };
        cur += N1 / 64;
        n = 2;
        J.first[2] = cur;
    }
    if (W2 && N2 > 0) {
        J.j[2] = (LOcrJob){ W2, y2, N2, K / 64, mode2, 0 };
        cur += N2 / 64;
        n = 3;
        J.first[3] = cur;
    }
    J.n = n;
    void *args[] = { &J };
    if (M == 1) {
        if (cur <= 160) {
            s->cu.cuLaunchKernel(s->k_gemm_dp4a_8_1, (unsigned)cur, 1, 1, 512, 1, 1, 0, s->stream, args, NULL);
        } else {
            s->cu.cuLaunchKernel(s->k_gemm_dp4a_1, (unsigned)cur, 1, 1, 256, 1, 1, 0, s->stream, args, NULL);
        }
    } else if (M == 2) {
        s->cu.cuLaunchKernel(s->k_gemm_dp4a_2, (unsigned)cur, 1, 1, 256, 1, 1, 0, s->stream, args, NULL);
    } else if (M <= 4) {
        s->cu.cuLaunchKernel(s->k_gemm_dp4a_4, (unsigned)cur, 1, 1, 256, 1, 1, 0, s->stream, args, NULL);
    } else if (M <= 8) {
        s->cu.cuLaunchKernel(s->k_gemm_omma8_s4, (unsigned)(cur * 2), 1, 1, 512, 1, 1, 0, s->stream, args, NULL);
    } else {
        s->cu.cuLaunchKernel(s->k_gemm_omma64, (unsigned)((M + 31) / 32), (unsigned)cur, 1, 128, 1, 1, 0, s->stream, args, NULL);
    }
}

static inline void locr_launch_omma8(
    LinferOcrSession *s, int M, OcrDev qa4, int K,
    OcrDev W0, OcrDev y0, int N0, int mode0,
    OcrDev W1, OcrDev y1, int N1, int mode1,
    OcrDev W2, OcrDev y2, int N2, int mode2
) {
    LOcrJobs J;
    memset(&J, 0, sizeof(J));
    J.q = qa4;
    J.qstride = K / 64;
    J.M = M;
    int cur = 0, n = 0;
    J.first[0] = 0;
    J.j[0] = (LOcrJob){ W0, y0, N0, K / 64, mode0, 0 };
    cur += N0 / 64;
    n = 1;
    J.first[1] = cur;
    if (W1 && N1 > 0) {
        J.j[1] = (LOcrJob){ W1, y1, N1, K / 64, mode1, 0 };
        cur += N1 / 64;
        n = 2;
        J.first[2] = cur;
    }
    if (W2 && N2 > 0) {
        J.j[2] = (LOcrJob){ W2, y2, N2, K / 64, mode2, 0 };
        cur += N2 / 64;
        n = 3;
        J.first[3] = cur;
    }
    J.n = n;
    void *args[] = { &J };
    s->cu.cuLaunchKernel(s->k_gemm_omma8_s4, (unsigned)(cur * 2), 1, 1, 512, 1, 1, 0, s->stream, args, NULL);
}

static inline void locr_prefill_chunk(
    LinferOcrSession *s, int M, int pos_base, int vis_offset
) {
    int H = LOCR_H, I = LOCR_I;
    float eps = 1e-6f, sa_scale = 1.f / 16.f;
    OcrDev vis_ptr = s->vit.d_vis;
    OcrDev zero = 0;
    size_t zero_sz = 0;
    OcrDev qa_dp4a = (M <= 4) ? s->d_qa : 0;
    OcrDev qa_omma = (M > 4) ? s->d_norm_had_bf16 : 0;
    OcrDev qa_act = (M <= 4) ? s->d_qa : s->d_norm_had_bf16;

    {
        void *args[] = { &s->embed_q, &s->embed_sc, &s->d_tok_ids, &vis_ptr, &vis_offset, &s->d_h, &M, &H };
        s->cu.cuLaunchKernel(s->k_embed, (unsigned)((M * H + 255) / 256), 1, 1, 256, 1, 1, 0, s->stream, args, NULL);
    }

    for (int l = 0; l < LOCR_NUM_LAYERS; ++l) {
        LOcrLayer *ly = &s->layers[l];
        {
            OcrDev raw_in = (!ly->is_sa || s->lora_active) ? s->d_norm_raw_f32 : 0;
            void *args[] = { &s->d_h, &ly->in_norm, &raw_in, &qa_dp4a, &qa_omma, &H, &eps };
            s->cu.cuLaunchKernel(s->k_rmsnorm_p1_fwht64, (unsigned)M, 1, 1, 512, 1, 1, 0, s->stream, args, NULL);
        }

        if (!ly->is_sa) {
            locr_launch_dp4a(
                s, M, qa_act, H,
                ly->gdn_qkv, s->d_qkv, 8192, 0,
                ly->gdn_z, s->d_z_or_k, 4096, 0,
                0, 0, 0, 0
            );
            locr_apply_lora(s, &s->lora_llm[l][4], s->d_norm_raw_f32, s->d_qkv, M);
            locr_apply_lora(s, &s->lora_llm[l][5], s->d_norm_raw_f32, s->d_z_or_k, M);
            {
                void *args[] = { &s->d_norm_raw_f32, &ly->gdn_a, &ly->gdn_b, &s->d_gdn_a, &s->d_gdn_b, &H };
                s->cu.cuLaunchKernel(s->k_gdn_ab_bf16, 2, (unsigned)M, 1, 256, 1, 1, 0, s->stream, args, NULL);
            }
            if (M > 4) {
                {
                    void *args[] = { &s->d_qkv, &ly->gdn_conv, &ly->conv_hist, &s->d_q_rot, &s->d_v_or_ab };
                    s->cu.cuLaunchKernel(s->k_gdn_conv_prefill, 64, (unsigned)M, 1, 128, 1, 1, 0, s->stream, args, NULL);
                }
                {
                    void *args[] = {
                        &s->d_q_rot, &s->d_v_or_ab,
                        &s->d_gdn_a, &s->d_gdn_b,
                        &ly->gdn_alog, &ly->gdn_dtb,
                        &s->d_qkv, &ly->conv_hist, &ly->rec_state,
                        &s->d_attn_out, &M
                    };
                    s->cu.cuLaunchKernel(s->k_gdn_rec_prefill, 32, 4, 1, 128, 1, 1, 0, s->stream, args, NULL);
                }
                {
                    void *args[] = { &s->d_attn_out, &s->d_z_or_k, &ly->gdn_norm };
                    s->cu.cuLaunchKernel(s->k_gdn_norm_prefill, 32, (unsigned)M, 1, 128, 1, 1, 0, s->stream, args, NULL);
                }
            } else {
                void *args[] = {
                    &s->d_qkv, &ly->gdn_conv, &s->d_gdn_a, &s->d_gdn_b, &s->d_z_or_k,
                    &ly->gdn_alog, &ly->gdn_dtb, &ly->gdn_norm,
                    &ly->conv_hist, &ly->rec_state,
                    &zero, &zero_sz, &zero_sz, &zero_sz,
                    &s->d_attn_out, &M, &zero
                };
                s->cu.cuLaunchKernel(s->k_gdn_step, 32, 1, 1, 512, 1, 1, 0, s->stream, args, NULL);
            }
            int c4096 = 4096;
            {
                void *args[] = { &s->d_attn_out, &qa_dp4a, &qa_omma, &c4096 };
                s->cu.cuLaunchKernel(s->k_fwht64, 8, (unsigned)M, 1, 256, 1, 1, 0, s->stream, args, NULL);
            }
            locr_launch_dp4a(s, M, qa_act, 4096, ly->gdn_out, s->d_h, H, 1, 0, 0, 0, 0, 0, 0, 0, 0);
            locr_apply_lora(s, &s->lora_llm[l][6], s->d_attn_out, s->d_h, M);
        } else {
            locr_launch_dp4a(
                s, M, qa_act, H,
                ly->sa_q, s->d_qkv, 8192, 0,
                ly->sa_k, s->d_z_or_k, 1024, 0,
                ly->sa_v, s->d_v_or_ab, 1024, 0
            );
            locr_apply_lora(s, &s->lora_llm[l][0], s->d_norm_raw_f32, s->d_qkv, M);
            locr_apply_lora(s, &s->lora_llm[l][1], s->d_norm_raw_f32, s->d_z_or_k, M);
            locr_apply_lora(s, &s->lora_llm[l][2], s->d_norm_raw_f32, s->d_v_or_ab, M);
            {
                void *args[] = {
                    &s->d_qkv, &s->d_z_or_k, &s->d_v_or_ab,
                    &ly->sa_qn, &ly->sa_kn, &s->d_rope,
                    &s->d_q_rot, &ly->kv_k, &ly->kv_v, &pos_base, &eps
                };
                s->cu.cuLaunchKernel(s->k_sa_prep_prefill, 20, (unsigned)M, 1, 256, 1, 1, 0, s->stream, args, NULL);
            }
            {
                void *args[] = {
                    &s->d_q_rot, &s->d_qkv, &ly->kv_k, &ly->kv_v,
                    &s->d_attn_out, &pos_base, &sa_scale
                };
                s->cu.cuLaunchKernel(s->k_sa_flash_prefill, 16, (unsigned)M, 1, 256, 1, 1, 0, s->stream, args, NULL);
            }
            int c4096 = 4096;
            {
                void *args[] = { &s->d_attn_out, &qa_dp4a, &qa_omma, &c4096 };
                s->cu.cuLaunchKernel(s->k_fwht64, 8, (unsigned)M, 1, 256, 1, 1, 0, s->stream, args, NULL);
            }
            locr_launch_dp4a(s, M, qa_act, 4096, ly->sa_o, s->d_h, H, 1, 0, 0, 0, 0, 0, 0, 0, 0);
            locr_apply_lora(s, &s->lora_llm[l][3], s->d_attn_out, s->d_h, M);
        }

        {
            OcrDev raw_mlp_in = s->lora_active ? s->d_norm_raw_f32 : 0;
            void *args[] = { &s->d_h, &ly->post_norm, &raw_mlp_in, &qa_dp4a, &qa_omma, &H, &eps };
            s->cu.cuLaunchKernel(s->k_rmsnorm_p1_fwht64, (unsigned)M, 1, 1, 512, 1, 1, 0, s->stream, args, NULL);
        }
        locr_launch_dp4a(
            s, M, qa_act, H,
            ly->mlp_gate, s->d_mlp_gate, I, 0,
            ly->mlp_up, s->d_mlp_up, I, 0,
            0, 0, 0, 0
        );
        locr_apply_lora(s, &s->lora_llm[l][7], s->d_norm_raw_f32, s->d_mlp_gate, M);
        locr_apply_lora(s, &s->lora_llm[l][8], s->d_norm_raw_f32, s->d_mlp_up, M);
        {
            OcrDev raw_swi = (s->lora_active && s->lora_llm[l][9].rank > 0) ? s->d_norm_raw_f32 : 0;
            void *args[] = { &s->d_mlp_gate, &s->d_mlp_up, &raw_swi, &qa_dp4a, &qa_omma, &I };
            s->cu.cuLaunchKernel(s->k_swiglu_fwht64, (unsigned)((I / 64 + 7) / 8), (unsigned)M, 1, 256, 1, 1, 0, s->stream, args, NULL);
        }
        locr_launch_dp4a(s, M, qa_act, I, ly->mlp_down, s->d_h, H, 1, 0, 0, 0, 0, 0, 0, 0, 0);
        locr_apply_lora(s, &s->lora_llm[l][9], s->d_norm_raw_f32, s->d_h, M);
    }
}

// Emit an M-token (M in 1..8) CUDA-Graphed dp4a / OMMA.SF.16864 Tensor-Core speculative verify step!
static inline void locr_emit_verify_step_m(LinferOcrSession *s, int M) {
    int H = LOCR_H, I = LOCR_I, V = LOCR_VOCAB, zero_i = 0;
    float eps = 1e-6f, sa_scale = 1.f / 16.f;
    OcrDev zero = 0;
    OcrDev d_pos = s->d_ctl + 4;
    OcrDev snap_base = (M > 1) ? s->d_gdn_snaps : 0;
    size_t snap_stride = s->gdn_snap_bytes;
    OcrDev qa_dp4a = (M <= 4) ? s->d_qa : 0;
    OcrDev qa_omma = (M > 4) ? s->d_norm_had_bf16 : 0;
    OcrDev qa_act = (M <= 4) ? s->d_qa : s->d_norm_had_bf16;

    {
        void *args[] = { &s->embed_q, &s->embed_sc, &s->d_tok_ids, &zero, &zero_i, &s->d_h, &M, &H };
        s->cu.cuLaunchKernel(s->k_embed, (unsigned)((M * H + 255) / 256), 1, 1, 256, 1, 1, 0, s->stream, args, NULL);
    }

    for (int l = 0; l < LOCR_NUM_LAYERS; ++l) {
        LOcrLayer *ly = &s->layers[l];
        {
            OcrDev raw_in = (!ly->is_sa || s->lora_active) ? s->d_norm_raw_f32 : 0;
            void *args[] = { &s->d_h, &ly->in_norm, &raw_in, &qa_dp4a, &qa_omma, &H, &eps };
            s->cu.cuLaunchKernel(s->k_rmsnorm_p1_fwht64, (unsigned)M, 1, 1, 512, 1, 1, 0, s->stream, args, NULL);
        }

        if (!ly->is_sa) {
            locr_launch_dp4a(
                s, M, qa_act, H,
                ly->gdn_qkv, s->d_qkv, 8192, 0,
                ly->gdn_z, s->d_z_or_k, 4096, 0,
                0, 0, 0, 0
            );
            locr_apply_lora(s, &s->lora_llm[l][4], s->d_norm_raw_f32, s->d_qkv, M);
            locr_apply_lora(s, &s->lora_llm[l][5], s->d_norm_raw_f32, s->d_z_or_k, M);
            {
                void *args[] = { &s->d_norm_raw_f32, &ly->gdn_a, &ly->gdn_b, &s->d_gdn_a, &s->d_gdn_b, &H };
                s->cu.cuLaunchKernel(s->k_gdn_ab_bf16, 2, (unsigned)M, 1, 256, 1, 1, 0, s->stream, args, NULL);
            }
            {
                OcrDev d_ng_mode = (M == 8) ? (s->d_ctl + 28ull) : 0;
                void *args[] = {
                    &s->d_qkv, &ly->gdn_conv, &s->d_gdn_a, &s->d_gdn_b, &s->d_z_or_k,
                    &ly->gdn_alog, &ly->gdn_dtb, &ly->gdn_norm,
                    &ly->conv_hist, &ly->rec_state,
                    &snap_base, &snap_stride, &ly->snap_hist_off, &ly->snap_rec_off,
                    &s->d_attn_out, &M, &d_ng_mode
                };
                s->cu.cuLaunchKernel(s->k_gdn_step, 32, 1, 1, 512, 1, 1, 0, s->stream, args, NULL);
            }
            int c4096 = 4096;
            {
                void *args[] = { &s->d_attn_out, &qa_dp4a, &qa_omma, &c4096 };
                s->cu.cuLaunchKernel(s->k_fwht64, 8, (unsigned)M, 1, 256, 1, 1, 0, s->stream, args, NULL);
            }
            locr_launch_dp4a(s, M, qa_act, 4096, ly->gdn_out, s->d_h, H, 1, 0, 0, 0, 0, 0, 0, 0, 0);
            locr_apply_lora(s, &s->lora_llm[l][6], s->d_attn_out, s->d_h, M);
        } else {
            locr_launch_dp4a(
                s, M, qa_act, H,
                ly->sa_q, s->d_qkv, 8192, 0,
                ly->sa_k, s->d_z_or_k, 1024, 0,
                ly->sa_v, s->d_v_or_ab, 1024, 0
            );
            locr_apply_lora(s, &s->lora_llm[l][0], s->d_norm_raw_f32, s->d_qkv, M);
            locr_apply_lora(s, &s->lora_llm[l][1], s->d_norm_raw_f32, s->d_z_or_k, M);
            locr_apply_lora(s, &s->lora_llm[l][2], s->d_norm_raw_f32, s->d_v_or_ab, M);
            int tree_mode = (M == 8) ? 1 : 0;
            {
                void *args[] = {
                    &s->d_z_or_k, &s->d_v_or_ab, &ly->sa_kn,
                    &s->d_rope, &ly->kv_k, &ly->kv_v, &d_pos, &eps, &tree_mode
                };
                s->cu.cuLaunchKernel(s->k_sa_kv_write_m, 4, (unsigned)M, 1, 256, 1, 1, 0, s->stream, args, NULL);
            }
            {
                void *args[] = {
                    &s->d_qkv, &ly->sa_qn, &s->d_rope,
                    &ly->kv_k, &ly->kv_v, &d_pos,
                    &s->d_attn_out, &eps, &sa_scale, &tree_mode
                };
                s->cu.cuLaunchKernel(s->k_sa_decode_m, 16, (unsigned)M, 1, 256, 1, 1, 0, s->stream, args, NULL);
            }
            int c4096 = 4096;
            {
                void *args[] = { &s->d_attn_out, &qa_dp4a, &qa_omma, &c4096 };
                s->cu.cuLaunchKernel(s->k_fwht64, 8, (unsigned)M, 1, 256, 1, 1, 0, s->stream, args, NULL);
            }
            locr_launch_dp4a(s, M, qa_act, 4096, ly->sa_o, s->d_h, H, 1, 0, 0, 0, 0, 0, 0, 0, 0);
            locr_apply_lora(s, &s->lora_llm[l][3], s->d_attn_out, s->d_h, M);
        }

        // Dense SwiGLU MLP
        {
            OcrDev raw_mlp = s->lora_active ? s->d_norm_raw_f32 : 0;
            void *args[] = { &s->d_h, &ly->post_norm, &raw_mlp, &qa_dp4a, &qa_omma, &H, &eps };
            s->cu.cuLaunchKernel(s->k_rmsnorm_p1_fwht64, (unsigned)M, 1, 1, 512, 1, 1, 0, s->stream, args, NULL);
        }
        locr_launch_dp4a(
            s, M, qa_act, H,
            ly->mlp_gate, s->d_mlp_gate, I, 0,
            ly->mlp_up, s->d_mlp_up, I, 0,
            0, 0, 0, 0
        );
        locr_apply_lora(s, &s->lora_llm[l][7], s->d_norm_raw_f32, s->d_mlp_gate, M);
        locr_apply_lora(s, &s->lora_llm[l][8], s->d_norm_raw_f32, s->d_mlp_up, M);
        {
            OcrDev raw_swi = (s->lora_active && s->lora_llm[l][9].rank > 0) ? s->d_norm_raw_f32 : 0;
            void *args[] = { &s->d_mlp_gate, &s->d_mlp_up, &raw_swi, &qa_dp4a, &qa_omma, &I };
            s->cu.cuLaunchKernel(s->k_swiglu_fwht64, (unsigned)((I / 64 + 7) / 8), (unsigned)M, 1, 256, 1, 1, 0, s->stream, args, NULL);
        }
        locr_launch_dp4a(s, M, qa_act, I, ly->mlp_down, s->d_h, H, 1, 0, 0, 0, 0, 0, 0, 0, 0);
        locr_apply_lora(s, &s->lora_llm[l][9], s->d_norm_raw_f32, s->d_h, M);
    }

    // Final RMSNorm + H_64 + full 248,320-row lm_head + 64-CTA parallel argmax (100% lossless greedy parity!)
    {
        void *args[] = { &s->d_h, &s->final_norm_w, &zero, &qa_dp4a, &qa_omma, &H, &eps };
        s->cu.cuLaunchKernel(s->k_rmsnorm_p1_fwht64, (unsigned)M, 1, 1, 512, 1, 1, 0, s->stream, args, NULL);
    }
    locr_launch_dp4a(s, M, qa_act, H, s->lm_head_w, s->d_logits, V, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    {
        void *args[] = { &s->d_logits, &V, &s->d_part_v, &s->d_part_i };
        s->cu.cuLaunchKernel(s->k_argmax_part, 64, (unsigned)M, 1, 256, 1, 1, 0, s->stream, args, NULL);
    }
    {
        void *args[] = { &s->d_part_v, &s->d_part_i, &s->d_preds, &zero, &zero };
        s->cu.cuLaunchKernel(s->k_argmax_pick, (unsigned)M, 1, 1, 64, 1, 1, 0, s->stream, args, NULL);
    }
}

// Populate MTP KV cache [pos_base .. pos_base + M_mtp - 1] from shifted next-token inputs (already in d_tok_ids)
// and backbone hidden states s->d_h[0 .. M_mtp - 1], computing ONLY sa_k & sa_v (skipping unused 8192x2560 sa_q!).
static inline void locr_mtp_prefill_chunk(
    LinferOcrSession *s, int M_mtp, int pos_base, int vis_offset
) {
    int H = LOCR_H, zero_i = 0;
    float eps = 1e-6f;
    OcrDev zero = 0;
    OcrDev vis_ptr = s->vit.d_vis;
    OcrDev qa_dp4a = (M_mtp <= 4) ? s->d_qa : 0;
    OcrDev qa_omma = (M_mtp > 4) ? s->d_norm_had_bf16 : 0;
    OcrDev qa_act = (M_mtp <= 4) ? s->d_qa : s->d_norm_had_bf16;
    LOcrLayer *ly = &s->mtp_layer;

    s->cu.cuMemcpyHtoDAsync_v2(s->d_ctl, &pos_base, sizeof(int32_t), s->stream);
    {
        void *args[] = { &s->embed_q, &s->embed_sc, &s->d_tok_ids, &vis_ptr, &vis_offset, &s->d_mtp_e, &M_mtp, &H };
        s->cu.cuLaunchKernel(s->k_embed, (unsigned)((M_mtp * H + 255) / 256), 1, 1, 256, 1, 1, 0, s->stream, args, NULL);
    }
    {
        void *args[] = { &s->d_mtp_e, &s->d_h, &s->mtp_n_emb, &s->mtp_n_hid, &qa_dp4a, &qa_omma, &eps, &zero_i };
        s->cu.cuLaunchKernel(s->k_mtp_concat_norm_fwht64, (unsigned)M_mtp, 2, 1, 512, 1, 1, 0, s->stream, args, NULL);
    }
    locr_launch_dp4a(s, M_mtp, qa_act, 5120, s->mtp_fc, s->d_mtp_h, H, 0, 0, 0, 0, 0, 0, 0, 0, 0);

    {
        void *args[] = { &s->d_mtp_h, &ly->in_norm, &zero, &qa_dp4a, &qa_omma, &H, &eps };
        s->cu.cuLaunchKernel(s->k_rmsnorm_p1_fwht64, (unsigned)M_mtp, 1, 1, 512, 1, 1, 0, s->stream, args, NULL);
    }
    locr_launch_dp4a(
        s, M_mtp, qa_act, H,
        ly->sa_k, s->d_z_or_k, 1024, 0,
        ly->sa_v, s->d_v_or_ab, 1024, 0,
        0, 0, 0, 0
    );
    {
        void *args[] = {
            &s->d_z_or_k, &s->d_v_or_ab, &ly->sa_kn,
            &s->d_rope, &ly->kv_k, &ly->kv_v, &s->d_ctl, &eps, &zero_i
        };
        s->cu.cuLaunchKernel(s->k_sa_kv_write_m, 4, (unsigned)M_mtp, 1, 256, 1, 1, 0, s->stream, args, NULL);
    }
}

// Refresh MTP KV cache for k_refresh (1..3) newly accepted draft positions [kv_pos .. kv_pos + k_refresh - 1]
// using TRUE tokens s->d_tok_ids[1 .. k_refresh] and TRUE target hidden states s->d_h[0 .. k_refresh - 1] via dp4a!
static inline void locr_mtp_refresh_kv(LinferOcrSession *s, int k_refresh) {
    int H = LOCR_H, zero_i = 0;
    float eps = 1e-6f;
    OcrDev zero = 0;
    OcrDev d_tok_next = s->d_tok_ids + 4;
    OcrDev d_pos = s->d_ctl + 4; // still holds kv_pos!
    LOcrLayer *ly = &s->mtp_layer;

    {
        void *args[] = { &s->embed_q, &s->embed_sc, &d_tok_next, &zero, &zero_i, &s->d_mtp_e, &k_refresh, &H };
        s->cu.cuLaunchKernel(s->k_embed, (unsigned)((k_refresh * H + 255) / 256), 1, 1, 256, 1, 1, 0, s->stream, args, NULL);
    }
    {
        void *args[] = { &s->d_mtp_e, &s->d_h, &s->mtp_n_emb, &s->mtp_n_hid, &s->d_qa, &zero, &eps, &zero_i };
        s->cu.cuLaunchKernel(s->k_mtp_concat_norm_fwht64, (unsigned)k_refresh, 2, 1, 512, 1, 1, 0, s->stream, args, NULL);
    }
    locr_launch_dp4a(s, k_refresh, s->d_qa, 5120, s->mtp_fc, s->d_mtp_h, H, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    {
        void *args[] = { &s->d_mtp_h, &ly->in_norm, &zero, &s->d_qa, &zero, &H, &eps };
        s->cu.cuLaunchKernel(s->k_rmsnorm_p1_fwht64, (unsigned)k_refresh, 1, 1, 512, 1, 1, 0, s->stream, args, NULL);
    }
    locr_launch_dp4a(
        s, k_refresh, s->d_qa, H,
        ly->sa_k, s->d_z_or_k, 1024, 0,
        ly->sa_v, s->d_v_or_ab, 1024, 0,
        0, 0, 0, 0
    );
    {
        void *args[] = {
            &s->d_z_or_k, &s->d_v_or_ab, &ly->sa_kn,
            &s->d_rope, &ly->kv_k, &ly->kv_v, &d_pos, &eps, &zero_i
        };
        s->cu.cuLaunchKernel(s->k_sa_kv_write_m, 4, (unsigned)k_refresh, 1, 256, 1, 1, 0, s->stream, args, NULL);
    }
}

// Device-resident 3-Pass Top-2/Top-3/Top-2 Spine MTP drafter CUDA Graph (8-node tree in ONE OMMA.SF.16864 tile!):
//   Pass 0 (M=1): anchor (0) -> slots [1, 2]    (Top-2!)
//   Pass 1 (M=1): slot 1     -> slots [3, 4, 5] (Top-3!)
//   Pass 2 (M=1): slot 3     -> slots [6, 7]    (Top-2!)
// Tree parent = [-1, 0, 0, 1, 1, 1, 3, 3]!
static inline void locr_emit_mtp_draft4(LinferOcrSession *s) {
    int H = LOCR_H, I = LOCR_I, zero_i = 0, c4096 = 4096, Mp = 1;
    int V_sub = (s->mtp_head_rows > 36864) ? 36864 : s->mtp_head_rows;
    float eps = 1e-6f, sa_scale = 1.f / 16.f;
    OcrDev zero = 0;
    OcrDev d_mtp_tok = s->d_ctl + 8;
    OcrDev d_mtp_pos = s->d_ctl + 12;
    LOcrLayer *ly = &s->mtp_layer;

    for (int pass = 0; pass < 3; ++pass) {
        int tmode = 10 + pass;
        OcrDev tok_src = (pass == 0) ? d_mtp_tok
                       : (pass == 1) ? (s->d_tok_ids + 1ull * 4ull)
                                     : (s->d_tok_ids + 3ull * 4ull);
        OcrDev h_src = (pass == 0) ? s->d_mtp_last_h : s->d_mtp_h;

        {
            void *args[] = { &s->embed_q, &s->embed_sc, &tok_src, &zero, &zero_i, &s->d_mtp_e, &Mp, &H };
            s->cu.cuLaunchKernel(s->k_embed, (unsigned)((H + 255) / 256), 1, 1, 256, 1, 1, 0, s->stream, args, NULL);
        }
        {
            void *args[] = { &s->d_mtp_e, &h_src, &s->mtp_n_emb, &s->mtp_n_hid, &s->d_qa, &zero, &eps, &zero_i };
            s->cu.cuLaunchKernel(s->k_mtp_concat_norm_fwht64, 1, 2, 1, 512, 1, 1, 0, s->stream, args, NULL);
        }
        locr_launch_dp4a(s, 1, s->d_qa, 5120, s->mtp_fc, s->d_mtp_h, H, 0, 0, 0, 0, 0, 0, 0, 0, 0);

        {
            void *args[] = { &s->d_mtp_h, &ly->in_norm, &zero, &s->d_qa, &zero, &H, &eps };
            s->cu.cuLaunchKernel(s->k_rmsnorm_p1_fwht64, 1, 1, 1, 512, 1, 1, 0, s->stream, args, NULL);
        }
        locr_launch_dp4a(s, 1, s->d_qa, H, ly->sa_q, s->d_qkv, 8192, 0, ly->sa_k, s->d_z_or_k, 1024, 0, ly->sa_v, s->d_v_or_ab, 1024, 0);
        {
            void *args[] = {
                &s->d_z_or_k, &s->d_v_or_ab, &ly->sa_kn,
                &s->d_rope, &ly->kv_k, &ly->kv_v, &d_mtp_pos, &eps, &tmode
            };
            s->cu.cuLaunchKernel(s->k_sa_kv_write_m, 4, 1, 1, 256, 1, 1, 0, s->stream, args, NULL);
        }
        {
            void *args[] = {
                &s->d_qkv, &ly->sa_qn, &s->d_rope,
                &ly->kv_k, &ly->kv_v, &d_mtp_pos,
                &s->d_attn_out, &eps, &sa_scale, &tmode
            };
            s->cu.cuLaunchKernel(s->k_sa_decode_m, 16, 1, 1, 256, 1, 1, 0, s->stream, args, NULL);
        }
        {
            void *args[] = { &s->d_attn_out, &s->d_qa, &zero, &c4096 };
            s->cu.cuLaunchKernel(s->k_fwht64, 8, 1, 1, 256, 1, 1, 0, s->stream, args, NULL);
        }
        locr_launch_dp4a(s, 1, s->d_qa, 4096, ly->sa_o, s->d_mtp_h, H, 1, 0, 0, 0, 0, 0, 0, 0, 0);

        {
            void *args[] = { &s->d_mtp_h, &ly->post_norm, &zero, &s->d_qa, &zero, &H, &eps };
            s->cu.cuLaunchKernel(s->k_rmsnorm_p1_fwht64, 1, 1, 1, 512, 1, 1, 0, s->stream, args, NULL);
        }
        locr_launch_dp4a(s, 1, s->d_qa, H, ly->mlp_gate, s->d_mlp_gate, I, 0, ly->mlp_up, s->d_mlp_up, I, 0, 0, 0, 0, 0);
        {
            void *args[] = { &s->d_mlp_gate, &s->d_mlp_up, &zero, &s->d_qa, &zero, &I };
            s->cu.cuLaunchKernel(s->k_swiglu_fwht64, (unsigned)((I / 64 + 7) / 8), 1, 1, 256, 1, 1, 0, s->stream, args, NULL);
        }
        locr_launch_dp4a(s, 1, s->d_qa, I, ly->mlp_down, s->d_mtp_h, H, 1, 0, 0, 0, 0, 0, 0, 0, 0);

        {
            void *args[] = { &s->d_mtp_h, &s->mtp_norm, &zero, &s->d_qa, &zero, &H, &eps };
            s->cu.cuLaunchKernel(s->k_rmsnorm_p1_fwht64, 1, 1, 1, 512, 1, 1, 0, s->stream, args, NULL);
        }
        locr_launch_dp4a(s, 1, s->d_qa, H, s->mtp_head_w, s->d_logits, V_sub, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        {
            void *a_ap[] = { &s->d_logits, &V_sub, &s->d_part_v, &s->d_part_i };
            s->cu.cuLaunchKernel(s->k_mtp_top2_part, 64, 1, 1, 256, 1, 1, 0, s->stream, a_ap, NULL);
        }
        OcrDev d_ng_ctl = s->d_ctl + 16ull;
        OcrDev out1 = s->d_tok_ids + (uint64_t)(pass == 0 ? 1 : (pass == 1 ? 3 : 6)) * 4ull;
        OcrDev out2 = s->d_tok_ids + (uint64_t)(pass == 0 ? 2 : (pass == 1 ? 4 : 7)) * 4ull;
        OcrDev out3 = (pass == 1) ? (s->d_tok_ids + 5ull * 4ull) : 0;
        void *a_pk[] = { &s->d_part_v, &s->d_part_i, &s->mtp_head_ids, &out1, &out2, &out3, &d_ng_ctl, &pass };
        s->cu.cuLaunchKernel(s->k_mtp_pick, 1, 1, 1, 64, 1, 1, 0, s->stream, a_pk, NULL);
    }
}

static inline int linfer_qwen35_ocr_run(
    LinferOcrSession *s,
    const uint8_t *img_bytes,
    size_t img_len,
    const int32_t *user_toks,
    int user_tok_len,
    int max_new_tokens,
    int max_edge,
    const char *lora_override,
    LinferOcrPieceFn stream_cb,
    void *stream_user,
    LinferOcrResult *out_res
) {
    if (!s || !img_bytes || img_len < 8 || !out_res) return EINVAL;
    memset(out_res, 0, sizeof(*out_res));
    double t_start = locr_now_ms();

    if (max_new_tokens <= 0) max_new_tokens = 1024;
    if (max_new_tokens > LOCR_MAX_GEN) max_new_tokens = LOCR_MAX_GEN;
    if (max_edge <= 0) max_edge = 1024;
    if (user_tok_len < 0 || user_tok_len > 1024) return EINVAL;

    pthread_mutex_lock(&s->mu);
    if (s->cu.cuCtxSetCurrent(s->ctx) != 0) {
        pthread_mutex_unlock(&s->mu);
        return EIO;
    }

    if (lora_override != NULL) {
        int lrc = linfer_qwen35_ocr_reload_lora_locked(s, lora_override, 0);
        if (lrc != 0) {
            pthread_mutex_unlock(&s->mu);
            return lrc;
        }
    } else if (s->lora_path[0] != '\0') {
        linfer_qwen35_ocr_reload_lora_locked(s, s->lora_path, 0);
    }

    // 1. Decode image + thumbnail(max_edge) + 24L ViT
    double t_vit0 = locr_now_ms();
    uint8_t *raw_rgb = NULL;
    int sh = 0, sw = 0;
    int rc = lvit_try_decode_png(img_bytes, img_len, &raw_rgb, &sh, &sw);
    if (rc < 0) rc = lvit_try_decode_ppm(img_bytes, img_len, &raw_rgb, &sh, &sw);
    if (rc < 0) rc = lvit_try_decode_bmp(img_bytes, img_len, &raw_rgb, &sh, &sw);
    if (rc < 0) rc = lvit_decode_via_ffmpeg(img_bytes, img_len, &raw_rgb, &sh, &sw);
    if (rc != 0 || !raw_rgb) {
        pthread_mutex_unlock(&s->mu);
        return rc ? rc : EINVAL;
    }

    int th = sh, tw = sw;
    int longest = (sh > sw) ? sh : sw;
    if (longest > max_edge) {
        double sc = (double)max_edge / (double)longest;
        th = (int)((double)sh * sc + 0.5);
        tw = (int)((double)sw * sc + 0.5);
        if (th < 1) th = 1;
        if (tw < 1) tw = 1;
    }
    int dh = 0, dw = 0;
    lvit_smart_dims(th, tw, s->vit.patch_size * s->vit.merge_size, s->vit.max_patches, s->vit.patch_size, &dh, &dw);
    uint8_t *resized = (dh == sh && dw == sw) ? raw_rgb : lvit_resize_bilinear(raw_rgb, sh, sw, dh, dw);
    if (resized != raw_rgb) free(raw_rgb);
    if (!resized) {
        pthread_mutex_unlock(&s->mu);
        return ENOMEM;
    }

    int gh = 0, gw = 0, nvis = 0;
    s->cu.cuMemsetD8Async(s->d_gdn_state, 0, s->gdn_state_bytes, s->stream);
    s->cu.cuEventRecord(s->ev_vit0, s->stream);
    rc = linfer_vit_encode_rgb(&s->vit, s->stream, resized, dh, dw, &gh, &gw, &nvis, NULL);
    if (rc != 0 || nvis < 1) {
        s->cu.cuStreamSynchronize(s->stream);
        free(resized);
        pthread_mutex_unlock(&s->mu);
        return rc ? rc : EINVAL;
    }
    s->cu.cuEventRecord(s->ev_vit1, s->stream);

    // 2. Assemble expanded prompt tokens + 3D interleaved M-RoPE [11, 11, 10] ON CPU IN PARALLEL WITH GPU ViT!
    static const int32_t k_prefix[4] = { 248045, 846, 198, 248053 };
    static const int32_t k_suffix[9] = { 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271 };
    int n_exp = 4 + nvis + 1 + user_tok_len + 9;
    if (n_exp + 16 >= LOCR_MAX_POS) {
        s->cu.cuStreamSynchronize(s->stream);
        free(resized);
        pthread_mutex_unlock(&s->mu);
        return EINVAL;
    }
    if (n_exp + max_new_tokens >= LOCR_MAX_POS - 8) {
        max_new_tokens = LOCR_MAX_POS - n_exp - 10;
    }

    int32_t *exp_tok = (int32_t *)malloc((size_t)n_exp * sizeof(int32_t));
    float *mrope = (float *)malloc((size_t)n_exp * 64u * sizeof(float));
    if (!exp_tok || !mrope) {
        s->cu.cuStreamSynchronize(s->stream);
        free(resized);
        free(exp_tok); free(mrope);
        pthread_mutex_unlock(&s->mu);
        return ENOMEM;
    }

    int idx = 0, cur_pos = 0;
    for (int i = 0; i < 4; ++i) {
        exp_tok[idx] = k_prefix[i];
        memcpy(mrope + (size_t)idx * 64u, s->rope_1d + (size_t)cur_pos * 64u, 64u * sizeof(float));
        ++idx; ++cur_pos;
    }
    const int msz = s->vit.merge_size;
    const int ny = gh / msz, nx = gw / msz;
    const int vis_start_idx = idx;
    for (int j = 0; j < nvis; ++j) {
        int pt = cur_pos, ph = cur_pos + (j / nx), pw = cur_pos + (j % nx);
        exp_tok[idx] = 248056;
        float *dst_r = mrope + (size_t)idx * 64u;
        for (int k = 0; k < 32; ++k) {
            int coord = (k < 33 && (k % 3) == 1) ? ph : (k < 30 && (k % 3) == 2) ? pw : pt;
            dst_r[2 * k]     = s->rope_1d[(size_t)coord * 64u + 2 * k];
            dst_r[2 * k + 1] = s->rope_1d[(size_t)coord * 64u + 2 * k + 1];
        }
        ++idx;
    }
    cur_pos += (nx > ny ? nx : ny);

    exp_tok[idx] = 248054;
    memcpy(mrope + (size_t)idx * 64u, s->rope_1d + (size_t)cur_pos * 64u, 64u * sizeof(float));
    ++idx; ++cur_pos;

    for (int i = 0; i < user_tok_len; ++i) {
        exp_tok[idx] = user_toks[i];
        memcpy(mrope + (size_t)idx * 64u, s->rope_1d + (size_t)cur_pos * 64u, 64u * sizeof(float));
        ++idx; ++cur_pos;
    }
    for (int i = 0; i < 9; ++i) {
        exp_tok[idx] = k_suffix[i];
        memcpy(mrope + (size_t)idx * 64u, s->rope_1d + (size_t)cur_pos * 64u, 64u * sizeof(float));
        ++idx; ++cur_pos;
    }

    // Zero-stall pipeline: queue d_rope + entire 32L prefill + MTP prefill + first_pred while GPU runs ViT!
    s->cu.cuMemcpyHtoDAsync_v2(s->d_rope, mrope, (size_t)n_exp * 64u * sizeof(float), s->stream);
    int max_pos_need = n_exp + max_new_tokens + 16;
    if (max_pos_need > LOCR_MAX_POS) max_pos_need = LOCR_MAX_POS;
    size_t tail_cnt = (size_t)(max_pos_need > n_exp ? (max_pos_need - n_exp) : 0);
    if (tail_cnt > 0) {
        s->cu.cuMemcpyHtoDAsync_v2(
            s->d_rope + (uint64_t)n_exp * 64ull * sizeof(float),
            s->rope_1d + (size_t)cur_pos * 64u,
            tail_cnt * 64u * sizeof(float),
            s->stream
        );
    }

    // 3. Chunked Tensor-Core prefill (GPU-direct s->vit.d_vis, zero DtoH/HtoD!)
    int last_chunk_m = 0;
    for (int p = 0; p < n_exp; p += LOCR_PREFILL_CHUNK) {
        int M = (n_exp - p < LOCR_PREFILL_CHUNK) ? (n_exp - p) : LOCR_PREFILL_CHUNK;
        last_chunk_m = M;
        s->cu.cuMemcpyHtoDAsync_v2(s->d_tok_ids, exp_tok + p, (size_t)M * sizeof(int32_t), s->stream);
        locr_prefill_chunk(s, M, p, p - vis_start_idx);
        if (s->has_mtp) {
            int M_mtp = (p + M < n_exp) ? M : (M - 1);
            if (M_mtp > 0) {
                s->cu.cuMemcpyHtoDAsync_v2(s->d_tok_ids, exp_tok + p + 1, (size_t)M_mtp * sizeof(int32_t), s->stream);
                locr_mtp_prefill_chunk(s, M_mtp, p, (p + 1) - vis_start_idx);
            }
            if (p + M >= n_exp) {
                s->cu.cuMemcpyDtoDAsync_v2(
                    s->d_mtp_last_h,
                    s->d_h + (uint64_t)(M - 1) * LOCR_H * sizeof(float),
                    LOCR_H * sizeof(float),
                    s->stream
                );
            }
        }
    }

    // Evaluate final_norm + full 248,320-row lm_head + argmax on last prefill hidden state
    int32_t first_pred = 248046;
    {
        int H = LOCR_H, V = LOCR_VOCAB;
        float eps = 1e-6f;
        OcrDev zero = 0;
        OcrDev h_last = s->d_h + (uint64_t)(last_chunk_m - 1) * LOCR_H * sizeof(float);
        void *a_norm[] = { &h_last, &s->final_norm_w, &zero, &s->d_qa, &zero, &H, &eps };
        s->cu.cuLaunchKernel(s->k_rmsnorm_p1_fwht64, 1, 1, 1, 512, 1, 1, 0, s->stream, a_norm, NULL);
        locr_launch_dp4a(s, 1, s->d_qa, H, s->lm_head_w, s->d_logits, V, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        void *a_ap[] = { &s->d_logits, &V, &s->d_part_v, &s->d_part_i };
        s->cu.cuLaunchKernel(s->k_argmax_part, 64, 1, 1, 256, 1, 1, 0, s->stream, a_ap, NULL);
        void *a_pk[] = { &s->d_part_v, &s->d_part_i, &s->d_preds, &zero, &zero };
        s->cu.cuLaunchKernel(s->k_argmax_pick, 1, 1, 1, 64, 1, 1, 0, s->stream, a_pk, NULL);
        s->cu.cuMemcpyDtoHAsync_v2(&first_pred, s->d_preds, sizeof(int32_t), s->stream);
        s->cu.cuEventRecord(s->ev_pf1, s->stream);
        s->cu.cuStreamSynchronize(s->stream);
    }
    free(resized);
    free(exp_tok);
    free(mrope);
    float gpu_vit_ms = 0.f, gpu_pf_ms = 0.f;
    s->cu.cuEventElapsedTime(&gpu_vit_ms, s->ev_vit0, s->ev_vit1);
    s->cu.cuEventElapsedTime(&gpu_pf_ms, s->ev_vit1, s->ev_pf1);
    double t_prefill1 = locr_now_ms();
    double t_vit1 = t_prefill1 - (double)gpu_pf_ms;
    (void)t_vit0;

    int32_t *gen_toks = (int32_t *)malloc((size_t)LOCR_MAX_GEN * sizeof(int32_t));
    if (!gen_toks) {
        pthread_mutex_unlock(&s->mu);
        return ENOMEM;
    }
    int gen_cnt = 0, verify_steps = 0, kv_pos = n_exp;
    int32_t anchor = first_pred;

    #define LOCR_EMIT_TOK(tk_val) do { \
        int32_t _tk = (tk_val); \
        gen_toks[gen_cnt++] = _tk; \
        locr_ngram_push(s, _tk); \
        if (stream_cb && _tk >= 0 && (uint32_t)_tk < s->vocab_size && !s->vocab_special[_tk]) { \
            uint32_t _b0 = s->vocab_offsets[_tk], _b1 = s->vocab_offsets[_tk + 1]; \
            if (_b1 > _b0) stream_cb((const char *)(s->vocab_bytes + _b0), (size_t)(_b1 - _b0), stream_user); \
        } \
    } while (0)

    if (anchor != 248046 && anchor != 248044 && gen_cnt < max_new_tokens) {
        LOCR_EMIT_TOK(anchor);

        // 4. Lossless CUDA-Graphed Hybrid MTP + N-gram 8-Node Tree Speculative Verify Loop!
        static const int k_par8_m[3][8] = {
            { -1, 0, 0, 1, 1, 1, 3, 3 },
            { -1, 0, 0, 1, 1, 2, 3, 5 },
            { -1, 0, 0, 1, 1, 1, 3, 5 }
        };
        while (gen_cnt < max_new_tokens && kv_pos + 8 < LOCR_MAX_POS) {
            int32_t batch[8];
            memset(batch, 0, sizeof(batch));
            batch[0] = anchor;
            int M = 1;
            int is_tree = 0;
            int32_t ng_mode = 0;

            if (s->has_mtp && gen_cnt + 4 <= max_new_tokens) {
                M = 8;
                is_tree = 1;
                int32_t ng[3] = { -1, -1, -1 };
                locr_propose_drafts(s, gen_toks, gen_cnt - 1, anchor, ng);
                int32_t ctl_in[8] = { anchor, kv_pos, anchor, kv_pos - 1, ng[0], ng[1], ng[2], 0 };
                s->cu.cuMemcpyHtoDAsync_v2(s->d_tok_ids, &anchor, sizeof(int32_t), s->stream);
                s->cu.cuMemcpyHtoDAsync_v2(s->d_ctl, ctl_in, sizeof(ctl_in), s->stream);
                if (s->g_mtp_draft4) {
                    s->cu.cuGraphLaunch(s->g_mtp_draft4, s->stream);
                } else {
                    locr_emit_mtp_draft4(s);
                }
                if (s->g_step[8]) {
                    s->cu.cuGraphLaunch(s->g_step[8], s->stream);
                } else {
                    locr_emit_verify_step_m(s, 8);
                }
                s->cu.cuMemcpyDtoHAsync_v2(batch, s->d_tok_ids, 8 * sizeof(int32_t), s->stream);
                s->cu.cuMemcpyDtoHAsync_v2(&ng_mode, s->d_ctl + 28ull, sizeof(int32_t), s->stream);
            } else {
                int nd = locr_propose_drafts(s, gen_toks, gen_cnt - 1, anchor, batch + 1);
                if (gen_cnt + nd > max_new_tokens) nd = max_new_tokens - gen_cnt;
                M = 1 + nd;
                int32_t ctl_in[4] = { anchor, kv_pos, anchor, kv_pos - 1 };
                s->cu.cuMemcpyHtoDAsync_v2(s->d_tok_ids, batch, (size_t)M * sizeof(int32_t), s->stream);
                s->cu.cuMemcpyHtoDAsync_v2(s->d_ctl, ctl_in, sizeof(ctl_in), s->stream);
                if (s->g_step[M]) {
                    s->cu.cuGraphLaunch(s->g_step[M], s->stream);
                } else {
                    locr_emit_verify_step_m(s, M);
                }
            }

            int32_t preds[8];
            for (int z = 0; z < 8; ++z) preds[z] = 248046;
            s->cu.cuMemcpyDtoHAsync_v2(preds, s->d_preds, (size_t)M * sizeof(int32_t), s->stream);
            s->cu.cuStreamSynchronize(s->stream);
            ++verify_steps;

            int k_acc = 0;
            int hit_eos = 0;
            int end_node = 0;
            int32_t next_anchor = preds[0];
            int path_nodes[4] = { 0, 0, 0, 0 };

            if (is_tree) {
                if (ng_mode < 0 || ng_mode > 2) ng_mode = 0;
                const int *k_par8 = k_par8_m[ng_mode];
                int cur_n = 0;
                for (int depth = 0; depth < 4; ++depth) {
                    path_nodes[depth] = cur_n;
                    int32_t pn = preds[cur_n];
                    end_node = cur_n;
                    k_acc = depth + 1;
                    if (pn == 248046 || pn == 248044) {
                        hit_eos = 1;
                        break;
                    }
                    LOCR_EMIT_TOK(pn);
                    next_anchor = pn;
                    if (gen_cnt >= max_new_tokens) {
                        hit_eos = 1;
                        break;
                    }
                    int next_n = -1;
                    for (int cand = cur_n + 1; cand < 8; ++cand) {
                        if (k_par8[cand] == cur_n && batch[cand] == pn) {
                            next_n = cand;
                            break;
                        }
                    }
                    if (next_n < 0) break;
                    cur_n = next_n;
                }
            } else {
                for (int j = 0; j < M; ++j) {
                    path_nodes[j] = j;
                    int32_t pj = preds[j];
                    end_node = j;
                    k_acc = j + 1;
                    if (pj == 248046 || pj == 248044) {
                        hit_eos = 1;
                        break;
                    }
                    LOCR_EMIT_TOK(pj);
                    next_anchor = pj;
                    if (gen_cnt >= max_new_tokens) {
                        hit_eos = 1;
                        break;
                    }
                    if (j + 1 < M && pj != batch[j + 1]) break;
                }
            }

            if (!hit_eos) {
                if (is_tree) {
                    int s1 = (1 < k_acc && path_nodes[1] != 1) ? path_nodes[1] : -1;
                    int s2 = (2 < k_acc && path_nodes[2] != 2) ? path_nodes[2] : -1;
                    int s3 = (3 < k_acc && path_nodes[3] != 3) ? path_nodes[3] : -1;
                    LOcrCompactArgs C;
                    memset(&C, 0, sizeof(C));
                    C.kv_state = s->d_kv_state;
                    C.d_h = s->d_h;
                    C.d_mtp_last_h = s->d_mtp_last_h;
                    C.d_tok_ids = s->d_tok_ids;
                    C.max_pos = LOCR_MAX_POS;
                    C.kv_pos = kv_pos;
                    C.end_node = end_node;
                    C.has_mtp = s->has_mtp;
                    C.src1 = s1; C.src2 = s2; C.src3 = s3;
                    C.h_copy1 = (s1 >= 0 && 1 < k_acc - 1 && s->has_mtp) ? 1 : 0;
                    C.h_copy2 = (s2 >= 0 && 2 < k_acc - 1 && s->has_mtp) ? 1 : 0;
                    C.tok1 = (s1 >= 0) ? batch[s1] : 0;
                    C.tok2 = (s2 >= 0) ? batch[s2] : 0;
                    C.tok3 = (s3 >= 0) ? batch[s3] : 0;
                    if (s->has_mtp || s1 >= 0 || s2 >= 0 || s3 >= 0) {
                        void *a_cp[] = { &C };
                        s->cu.cuLaunchKernel(s->k_tree_compact, 16, 4, 1, 256, 1, 1, 0, s->stream, a_cp, NULL);
                    }
                } else if (s->has_mtp) {
                    s->cu.cuMemcpyDtoDAsync_v2(
                        s->d_mtp_last_h,
                        s->d_h + (uint64_t)end_node * LOCR_H * sizeof(float),
                        LOCR_H * sizeof(float),
                        s->stream
                    );
                }
                if (s->has_mtp && k_acc > 1) {
                    int kr = k_acc - 1;
                    if (kr <= 4 && s->g_mtp_refresh[kr]) s->cu.cuGraphLaunch(s->g_mtp_refresh[kr], s->stream);
                    else locr_mtp_refresh_kv(s, kr);
                }
                if (is_tree ? (end_node != 6) : (k_acc < M)) {
                    OcrDev snap_slot = s->d_gdn_snaps + (size_t)end_node * s->gdn_snap_bytes;
                    void *a_rs[] = { &s->d_gdn_state, &snap_slot };
                    s->cu.cuLaunchKernel(s->k_gdn_restore_snap, 32, 24, 1, 512, 1, 1, 0, s->stream, a_rs, NULL);
                }
            }
            kv_pos += k_acc;
            anchor = next_anchor;
            if (hit_eos) break;
        }
    }
    locr_ngram_push(s, -1); // page boundary separator
    #undef LOCR_EMIT_TOK

    size_t text_cap = 256, text_len = 0;
    char *text = (char *)malloc(text_cap);
    if (!text) {
        free(gen_toks);
        pthread_mutex_unlock(&s->mu);
        return ENOMEM;
    }
    for (int i = 0; i < gen_cnt; ++i) {
        int32_t tk = gen_toks[i];
        if (tk == 248046 || tk == 248044) break;
        if (tk >= 0 && (uint32_t)tk < s->vocab_size && !s->vocab_special[tk]) {
            uint32_t b0 = s->vocab_offsets[tk], b1 = s->vocab_offsets[tk + 1];
            size_t plen = (size_t)(b1 - b0);
            if (text_len + plen + 1 > text_cap) {
                while (text_len + plen + 1 > text_cap) text_cap *= 2;
                char *nt = (char *)realloc(text, text_cap);
                if (!nt) { free(text); free(gen_toks); pthread_mutex_unlock(&s->mu); return ENOMEM; }
                text = nt;
            }
            memcpy(text + text_len, s->vocab_bytes + b0, plen);
            text_len += plen;
        }
    }
    free(gen_toks);

    size_t start_i = 0;
    while (start_i < text_len && (text[start_i] == ' ' || text[start_i] == '\n' || text[start_i] == '\r' || text[start_i] == '\t')) {
        ++start_i;
    }
    while (text_len > start_i && (text[text_len - 1] == ' ' || text[text_len - 1] == '\n' || text[text_len - 1] == '\r' || text[text_len - 1] == '\t')) {
        --text_len;
    }
    size_t clean_len = text_len - start_i;
    if (start_i > 0 && clean_len > 0) memmove(text, text + start_i, clean_len);
    text[clean_len] = '\0';

    double t_end = locr_now_ms();
    out_res->text = text;
    out_res->visual_tokens = nvis;
    out_res->prompt_tokens = n_exp;
    out_res->generated_tokens = gen_cnt;
    out_res->verify_steps = verify_steps;
    out_res->lora_active = s->lora_active;
    memcpy(out_res->lora_name, s->lora_name, sizeof(out_res->lora_name));
    out_res->vit_ms = t_vit1 - t_vit0;
    out_res->prefill_ms = t_prefill1 - t_vit1;
    out_res->decode_ms = t_end - t_prefill1;
    out_res->elapsed_ms = t_end - t_start;

    pthread_mutex_unlock(&s->mu);
    return 0;
}

static inline void linfer_qwen35_ocr_free_result(LinferOcrResult *r) {
    if (!r) return;
    free(r->text);
    memset(r, 0, sizeof(*r));
}

#endif // LINFER_CUDA_QWEN35_OCR_H
