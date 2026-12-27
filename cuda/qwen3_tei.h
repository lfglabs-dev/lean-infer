#ifndef LINFER_CUDA_QWEN3_TEI_H
#define LINFER_CUDA_QWEN3_TEI_H
// Shared Qwen3-0.6B Dual-Backbone TEI Engine (`Qwen/Qwen3-Embedding-0.6B` + `tomaarsen/Qwen3-Reranker-0.6B-seq-cls`:
// 28L dense GQA 16/8, head_dim=128, H=1024, I=3072, V=151669, NeoX RoPE theta=1e6) in H_64 FourOverSix nvfp4Tile.
// Serves both 1024d L2-normalized embeddings and official ChatML `<Instruct>/<Query>/<Document>` sequence-classification
// reranking in < 0.9 GiB combined GPU memory using shared scratch buffers and varlen causal FlashAttention.
// Zero buffered stdio streams and zero C23 integer parser redirects (safe with elan lld).

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "linfer_qwen3_tei_ptx.h"

enum {
    LTEI_NUM_LAYERS = 28,
    LTEI_H = 1024,
    LTEI_I = 3072,
    LTEI_VOCAB = 151669,
    LTEI_MAX_SEQ = 2048,
    LTEI_BATCH_TOKENS = 2048,
    LTEI_MAX_SUB_BATCH = 256,
    LTEI_QA_BYTES = 80,
    LTEI_QA4_BYTES = 64,
    LTEI_EOS_EMBED_ID = 151643
};

typedef uint64_t TeiDev;

typedef struct {
    TeiDev w;
    TeiDev y;
    int32_t rows;
    int32_t groups;
    int32_t mode;
    int32_t pad;
} LTeiJob;

typedef struct {
    TeiDev q;
    int32_t qstride;
    int32_t n;
    int32_t M;
    int32_t first[4];
    int32_t pad;
    LTeiJob j[3];
} LTeiJobs;

_Static_assert(sizeof(LTeiJob) == 32 && sizeof(LTeiJobs) == 136, "LTeiJobs kernel ABI");

typedef struct {
    TeiDev in_norm, post_norm;
    TeiDev sa_q, sa_k, sa_v, sa_o, sa_qn, sa_kn;
    TeiDev mlp_gate, mlp_up, mlp_down;
    int32_t sa_q_fmt, sa_k_fmt, sa_v_fmt, sa_o_fmt;
    int32_t mlp_gate_fmt, mlp_up_fmt, mlp_down_fmt;
} LTeiLayer;

typedef struct {
    const int8_t *embed_q;  // [151669, 1024] INT8 in host_blob
    const float *embed_sc;  // [151669] F32 in host_blob
    TeiDev final_norm;      // [1024] F32 on GPU
    TeiDev score_w;         // [1024] F32 on GPU (0 for embedding backbone)
    LTeiLayer layers[LTEI_NUM_LAYERS];
} LTeiBackbone;

typedef struct {
    char name[56];
    uint16_t fmt, is_gpu;
    uint32_t rows, cols;
    uint64_t offset, bytes;
    uint32_t crc32;
} LTeiDirEntry;

typedef struct {
    uint32_t id;
    uint32_t len;
    const uint8_t *bytes;
} LTeiSpecialTok;

typedef struct {
    uint32_t byte_to_id[256];
    uint32_t hash_mask;
    uint64_t *pair_keys;   // ((uint64_t)left << 32) | right, 0xFFFFFFFFFFFFFFFFULL = empty
    uint32_t *pair_vals;   // merged_id
    uint32_t n_specials;
    LTeiSpecialTok specials[64];
} LTeiBpe;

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
    int (*cuMemAlloc_v2)(TeiDev *, size_t);
    int (*cuMemFree_v2)(TeiDev);
    int (*cuMemcpyHtoD_v2)(TeiDev, const void *, size_t);
    int (*cuMemcpyHtoDAsync_v2)(TeiDev, const void *, size_t, void *);
    int (*cuMemcpyDtoHAsync_v2)(void *, TeiDev, size_t, void *);
    int (*cuModuleLoadData)(void **, const void *);
    int (*cuModuleUnload)(void *);
    int (*cuModuleGetFunction)(void **, void *, const char *);
    int (*cuLaunchKernel)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
} LTeiCuApi;

typedef struct {
    pthread_mutex_t mu;
    LTeiCuApi cu;
    int dev;
    void *ctx;
    void *stream;
    void *mod;

    void *k_repack_nvfp4;
    void *k_rmsnorm_fwht64;
    void *k_fwht64;
    void *k_swiglu_fwht64;
    void *k_gemm_omma64;
    void *k_gemm_dp4a_4;
    void *k_qk_norm_rope;
    void *k_varlen_causal_attn;
    void *k_pool_head;

    TeiDev d_weights;
    size_t weights_bytes;
    size_t scratch_bytes;
    void *host_map;
    size_t host_map_bytes;
    const uint8_t *host_blob;
    size_t host_bytes;

    LTeiBackbone emb;
    LTeiBackbone rerank;
    LTeiBpe bpe;

    TeiDev d_scratch;
    TeiDev d_h;          // [LTEI_BATCH_TOKENS, 1024] F32
    TeiDev d_qa;         // [LTEI_BATCH_TOKENS, 48] TeiQA (80 B)
    TeiDev d_qkv;        // [LTEI_BATCH_TOKENS, 4096] F32 (q/attn_out + k + v, or chunked mlp_gate + mlp_up)
    TeiDev d_rope;       // [LTEI_MAX_SEQ, 64] float2
    TeiDev d_pos_ids;    // [LTEI_BATCH_TOKENS] int32
    TeiDev d_seq_starts; // [LTEI_BATCH_TOKENS] int32
    TeiDev d_last_idx;   // [LTEI_MAX_SUB_BATCH] int32
    TeiDev d_out;        // [LTEI_MAX_SUB_BATCH, 1024] F32

    float *h_stage_emb;  // [LTEI_BATCH_TOKENS, 1024] F32 host gather buffer
} LinferTeiSession;

static inline uint32_t ltei_crc32(const uint8_t *p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int k = 0; k < 8; ++k) c = (c & 1u) ? ((c >> 1) ^ 0xEDB88320u) : (c >> 1);
    }
    return c ^ 0xFFFFFFFFu;
}

static inline uint64_t ltei_align256(uint64_t x) { return (x + 255ull) & ~255ull; }

static inline int ltei_pread_full(int fd, void *dst, size_t len, uint64_t off) {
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

static inline int ltei_load_cu(LTeiCuApi *cu) {
    memset(cu, 0, sizeof(*cu));
    cu->lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!cu->lib) return ENOENT;
    #define LTEI_SYM(fn) do { \
        *(void **)(&cu->fn) = dlsym(cu->lib, #fn); \
        if (!cu->fn) { dlclose(cu->lib); memset(cu, 0, sizeof(*cu)); return EINVAL; } \
    } while (0)
    LTEI_SYM(cuInit);
    LTEI_SYM(cuDeviceGet);
    LTEI_SYM(cuDevicePrimaryCtxRetain);
    LTEI_SYM(cuDevicePrimaryCtxRelease);
    LTEI_SYM(cuCtxSetCurrent);
    LTEI_SYM(cuStreamCreate);
    LTEI_SYM(cuStreamDestroy_v2);
    LTEI_SYM(cuStreamSynchronize);
    LTEI_SYM(cuMemAlloc_v2);
    LTEI_SYM(cuMemFree_v2);
    LTEI_SYM(cuMemcpyHtoD_v2);
    LTEI_SYM(cuMemcpyHtoDAsync_v2);
    LTEI_SYM(cuMemcpyDtoHAsync_v2);
    LTEI_SYM(cuModuleLoadData);
    LTEI_SYM(cuModuleUnload);
    LTEI_SYM(cuModuleGetFunction);
    LTEI_SYM(cuLaunchKernel);
    #undef LTEI_SYM
    return 0;
}

static inline const LTeiDirEntry *ltei_find(const LTeiDirEntry *dir, uint32_t n, const char *name) {
    for (uint32_t i = 0; i < n; ++i) {
        if (strcmp(dir[i].name, name) == 0) return &dir[i];
    }
    return NULL;
}

static inline void ltei_fmt_layer_key(char *dst, char prefix, int layer, const char *suffix) {
    char *p = dst;
    *p++ = prefix; *p++ = '.'; *p++ = 'l'; *p++ = '.';
    if (layer >= 10) *p++ = (char)('0' + (layer / 10));
    *p++ = (char)('0' + (layer % 10));
    *p++ = '.';
    while (*suffix) *p++ = *suffix++;
    *p = '\0';
}

static inline uint64_t ltei_hash_pair(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

static inline int ltei_init_bpe(LTeiBpe *bpe, const uint8_t *blob, size_t len) {
    if (len < 16u + 256u * 4u) return EINVAL;
    uint32_t magic = 0, n_merges = 0, n_spec = 0;
    memcpy(&magic, blob + 0, 4);
    memcpy(&n_merges, blob + 4, 4);
    memcpy(&n_spec, blob + 8, 4);
    if (magic != 0x31455042u || n_merges > 500000u || n_spec > 64u) return EINVAL;
    size_t merges_off = 16u + 256u * 4u;
    size_t spec_off = merges_off + (size_t)n_merges * 12u;
    if (spec_off > len) return EINVAL;

    memcpy(bpe->byte_to_id, blob + 16u, 256u * 4u);
    uint32_t cap = 16u;
    while (cap < n_merges * 2u + 16u) cap <<= 1;
    bpe->hash_mask = cap - 1u;
    bpe->pair_keys = (uint64_t *)malloc((size_t)cap * sizeof(uint64_t));
    bpe->pair_vals = (uint32_t *)malloc((size_t)cap * sizeof(uint32_t));
    if (!bpe->pair_keys || !bpe->pair_vals) return ENOMEM;
    memset(bpe->pair_keys, 0xFF, (size_t)cap * sizeof(uint64_t));

    const uint32_t *mp = (const uint32_t *)(blob + merges_off);
    for (uint32_t i = 0; i < n_merges; ++i) {
        uint32_t lid = mp[i * 3u + 0u];
        uint32_t rid = mp[i * 3u + 1u];
        uint32_t mid = mp[i * 3u + 2u];
        uint64_t key = ((uint64_t)lid << 32) | (uint64_t)rid;
        uint32_t idx = (uint32_t)ltei_hash_pair(key) & bpe->hash_mask;
        while (bpe->pair_keys[idx] != 0xFFFFFFFFFFFFFFFFULL && bpe->pair_keys[idx] != key) {
            idx = (idx + 1u) & bpe->hash_mask;
        }
        bpe->pair_keys[idx] = key;
        bpe->pair_vals[idx] = mid;
    }

    size_t cur = spec_off;
    bpe->n_specials = n_spec;
    for (uint32_t i = 0; i < n_spec; ++i) {
        if (cur + 8u > len) return EINVAL;
        uint32_t sid = 0, slen = 0;
        memcpy(&sid, blob + cur, 4);
        memcpy(&slen, blob + cur + 4u, 4);
        cur += 8u;
        if (cur + slen > len) return EINVAL;
        bpe->specials[i].id = sid;
        bpe->specials[i].len = slen;
        bpe->specials[i].bytes = blob + cur;
        cur += slen;
    }
    return 0;
}

static inline uint32_t ltei_bpe_lookup(const LTeiBpe *bpe, uint32_t l, uint32_t r) {
    uint64_t key = ((uint64_t)l << 32) | (uint64_t)r;
    uint32_t idx = (uint32_t)ltei_hash_pair(key) & bpe->hash_mask;
    for (;;) {
        uint64_t k = bpe->pair_keys[idx];
        if (k == key) return bpe->pair_vals[idx];
        if (k == 0xFFFFFFFFFFFFFFFFULL) return 0xFFFFFFFFu;
        idx = (idx + 1u) & bpe->hash_mask;
    }
}

static inline uint32_t ltei_decode_utf8(const uint8_t *s, size_t rem, size_t *adv) {
    uint8_t b0 = s[0];
    if (b0 < 0x80u) { *adv = 1; return b0; }
    if ((b0 & 0xE0u) == 0xC0u && rem >= 2 && (s[1] & 0xC0u) == 0x80u) {
        *adv = 2;
        return ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(s[1] & 0x3Fu);
    }
    if ((b0 & 0xF0u) == 0xE0u && rem >= 3 && (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u) {
        *adv = 3;
        return ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(s[1] & 0x3Fu) << 6) | (uint32_t)(s[2] & 0x3Fu);
    }
    if ((b0 & 0xF8u) == 0xF0u && rem >= 4 && (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u && (s[3] & 0xC0u) == 0x80u) {
        *adv = 4;
        return ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(s[1] & 0x3Fu) << 12) | ((uint32_t)(s[2] & 0x3Fu) << 6) | (uint32_t)(s[3] & 0x3Fu);
    }
    *adv = 1;
    return 0xFFFDu;
}

static inline int ltei_is_nl(uint32_t cp) { return cp == '\r' || cp == '\n'; }

static inline int ltei_is_ws(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n' || cp == 0x0Bu || cp == 0x0Cu ||
           cp == 0xA0u || cp == 0x1680u || (cp >= 0x2000u && cp <= 0x200Au) ||
           cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u;
}

static inline int ltei_is_num(uint32_t cp) {
    return (cp >= '0' && cp <= '9') || cp == 0x00B2u || cp == 0x00B3u || cp == 0x00B9u ||
           (cp >= 0x00BCu && cp <= 0x00BEu) || (cp >= 0x0660u && cp <= 0x0669u) ||
           (cp >= 0x2070u && cp <= 0x2079u) || (cp >= 0x2080u && cp <= 0x2089u);
}

static inline int ltei_is_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return 1;
    if (cp >= 0x00C0u && cp <= 0x02AFu && cp != 0x00D7u && cp != 0x00F7u) return 1;
    if (cp >= 0x0370u && cp <= 0x052Fu) return 1;
    if (cp >= 0x0590u && cp <= 0x1FFFu && !ltei_is_ws(cp) && !ltei_is_num(cp)) return 1;
    if (cp >= 0x3040u && cp <= 0xD7AFu) return 1;
    if (cp >= 0xF900u && cp <= 0xFAFFu) return 1;
    if (cp >= 0xFF21u && cp <= 0xFF5Au) return 1;
    return 0;
}

static inline int ltei_bpe_encode_piece(
    const LTeiBpe *bpe, const uint8_t *piece, size_t len,
    int32_t *out, int out_len, int max_toks
) {
    if (len == 0 || out_len >= max_toks) return out_len;
    uint32_t stack_buf[512];
    uint32_t *ids = (len <= 512u) ? stack_buf : (uint32_t *)malloc(len * sizeof(uint32_t));
    if (!ids) return out_len;
    for (size_t i = 0; i < len; ++i) ids[i] = bpe->byte_to_id[piece[i]];
    size_t n = len;
    while (n >= 2u) {
        uint32_t best_mid = 0xFFFFFFFFu;
        size_t best_i = 0;
        for (size_t i = 0; i + 1u < n; ++i) {
            uint32_t mid = ltei_bpe_lookup(bpe, ids[i], ids[i + 1u]);
            if (mid < best_mid) {
                best_mid = mid;
                best_i = i;
            }
        }
        if (best_mid == 0xFFFFFFFFu) break;
        ids[best_i] = best_mid;
        for (size_t i = best_i + 1u; i + 1u < n; ++i) ids[i] = ids[i + 1u];
        --n;
    }
    for (size_t i = 0; i < n && out_len < max_toks; ++i) {
        out[out_len++] = (int32_t)ids[i];
    }
    if (ids != stack_buf) free(ids);
    return out_len;
}

// Qwen3 regex pre-tokenizer + BPE over a non-special UTF-8 span.
static inline int ltei_bpe_encode_span(
    const LTeiBpe *bpe, const uint8_t *s, size_t n,
    int32_t *out, int out_len, int max_toks
) {
    size_t i = 0;
    while (i < n && out_len < max_toks) {
        size_t l0 = 1;
        uint32_t c0 = ltei_decode_utf8(s + i, n - i, &l0);

        // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (c0 == '\'' && i + 1u < n) {
            uint8_t a = (uint8_t)(s[i + 1u] | 0x20u);
            if (a == 's' || a == 't' || a == 'm' || a == 'd') {
                out_len = ltei_bpe_encode_piece(bpe, s + i, 2u, out, out_len, max_toks);
                i += 2u;
                continue;
            }
            if (i + 2u < n) {
                uint8_t b = (uint8_t)(s[i + 2u] | 0x20u);
                if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) {
                    out_len = ltei_bpe_encode_piece(bpe, s + i, 3u, out, out_len, max_toks);
                    i += 3u;
                    continue;
                }
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if (ltei_is_letter(c0)) {
            size_t j = i + l0;
            while (j < n) {
                size_t lj = 1;
                uint32_t cj = ltei_decode_utf8(s + j, n - j, &lj);
                if (!ltei_is_letter(cj)) break;
                j += lj;
            }
            out_len = ltei_bpe_encode_piece(bpe, s + i, j - i, out, out_len, max_toks);
            i = j;
            continue;
        }
        if (!ltei_is_nl(c0) && !ltei_is_num(c0) && i + l0 < n) {
            size_t l1 = 1;
            uint32_t c1 = ltei_decode_utf8(s + i + l0, n - (i + l0), &l1);
            if (ltei_is_letter(c1)) {
                size_t j = i + l0 + l1;
                while (j < n) {
                    size_t lj = 1;
                    uint32_t cj = ltei_decode_utf8(s + j, n - j, &lj);
                    if (!ltei_is_letter(cj)) break;
                    j += lj;
                }
                out_len = ltei_bpe_encode_piece(bpe, s + i, j - i, out, out_len, max_toks);
                i = j;
                continue;
            }
        }

        // 3. \p{N} (single digit!)
        if (ltei_is_num(c0)) {
            out_len = ltei_bpe_encode_piece(bpe, s + i, l0, out, out_len, max_toks);
            i += l0;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        if (!ltei_is_ws(c0)) {
            size_t j = i + l0;
            while (j < n) {
                size_t lj = 1;
                uint32_t cj = ltei_decode_utf8(s + j, n - j, &lj);
                if (ltei_is_ws(cj) || ltei_is_letter(cj) || ltei_is_num(cj)) break;
                j += lj;
            }
            while (j < n) {
                size_t lj = 1;
                uint32_t cj = ltei_decode_utf8(s + j, n - j, &lj);
                if (!ltei_is_nl(cj)) break;
                j += lj;
            }
            out_len = ltei_bpe_encode_piece(bpe, s + i, j - i, out, out_len, max_toks);
            i = j;
            continue;
        }
        if (c0 == ' ' && i + 1u < n) {
            size_t l1 = 1;
            uint32_t c1 = ltei_decode_utf8(s + i + 1u, n - (i + 1u), &l1);
            if (!ltei_is_ws(c1) && !ltei_is_letter(c1) && !ltei_is_num(c1)) {
                size_t j = i + 1u + l1;
                while (j < n) {
                    size_t lj = 1;
                    uint32_t cj = ltei_decode_utf8(s + j, n - j, &lj);
                    if (ltei_is_ws(cj) || ltei_is_letter(cj) || ltei_is_num(cj)) break;
                    j += lj;
                }
                while (j < n) {
                    size_t lj = 1;
                    uint32_t cj = ltei_decode_utf8(s + j, n - j, &lj);
                    if (!ltei_is_nl(cj)) break;
                    j += lj;
                }
                out_len = ltei_bpe_encode_piece(bpe, s + i, j - i, out, out_len, max_toks);
                i = j;
                continue;
            }
        }

        // 5. \s*[\r\n]+ | \s+(?!\S) | \s+
        {
            size_t j = i, last_ws_start = i, nl_end = 0;
            int seen_nl = 0;
            while (j < n) {
                size_t lj = 1;
                uint32_t cj = ltei_decode_utf8(s + j, n - j, &lj);
                if (!ltei_is_ws(cj)) break;
                if (ltei_is_nl(cj)) {
                    seen_nl = 1;
                    nl_end = j + lj;
                } else if (seen_nl) {
                    // Stop right after contiguous [\r\n]+ unless more [\r\n] follow later in \s*[\r\n]+
                }
                last_ws_start = j;
                j += lj;
            }
            if (nl_end > i) {
                out_len = ltei_bpe_encode_piece(bpe, s + i, nl_end - i, out, out_len, max_toks);
                i = nl_end;
            } else if (j < n && last_ws_start > i) {
                out_len = ltei_bpe_encode_piece(bpe, s + i, last_ws_start - i, out, out_len, max_toks);
                i = last_ws_start;
            } else {
                out_len = ltei_bpe_encode_piece(bpe, s + i, j - i, out, out_len, max_toks);
                i = j;
            }
        }
    }
    return out_len;
}

static inline int ltei_tokenize(
    const LTeiBpe *bpe, const char *text, size_t text_len,
    int allow_specials, int append_eos_151643,
    int32_t *out, int max_toks
) {
    const uint8_t *s = (const uint8_t *)text;
    int cap = append_eos_151643 ? (max_toks - 1) : max_toks;
    if (cap <= 0) return 0;
    int out_len = 0;
    if (!allow_specials || bpe->n_specials == 0) {
        out_len = ltei_bpe_encode_span(bpe, s, text_len, out, 0, cap);
    } else {
        size_t span_start = 0, i = 0;
        while (i < text_len && out_len < cap) {
            int matched = -1;
            if (s[i] == '<') {
                for (uint32_t k = 0; k < bpe->n_specials; ++k) {
                    uint32_t sl = bpe->specials[k].len;
                    if (i + sl <= text_len && memcmp(s + i, bpe->specials[k].bytes, sl) == 0) {
                        matched = (int)k;
                        break;
                    }
                }
            }
            if (matched >= 0) {
                if (i > span_start) {
                    out_len = ltei_bpe_encode_span(bpe, s + span_start, i - span_start, out, out_len, cap);
                }
                if (out_len < cap) out[out_len++] = (int32_t)bpe->specials[matched].id;
                i += bpe->specials[matched].len;
                span_start = i;
            } else {
                ++i;
            }
        }
        if (span_start < text_len && out_len < cap) {
            out_len = ltei_bpe_encode_span(bpe, s + span_start, text_len - span_start, out, out_len, cap);
        }
    }
    if (append_eos_151643 && out_len < max_toks) {
        out[out_len++] = LTEI_EOS_EMBED_ID;
    }
    if (out_len == 0 && max_toks > 0) {
        out[out_len++] = LTEI_EOS_EMBED_ID;
    }
    return out_len;
}

static inline void linfer_qwen3_tei_close(LinferTeiSession *s) {
    if (!s) return;
    if (s->cu.lib && s->ctx) {
        s->cu.cuCtxSetCurrent(s->ctx);
        if (s->d_scratch) s->cu.cuMemFree_v2(s->d_scratch);
        if (s->d_weights) s->cu.cuMemFree_v2(s->d_weights);
        if (s->mod) s->cu.cuModuleUnload(s->mod);
        if (s->stream) s->cu.cuStreamDestroy_v2(s->stream);
        s->cu.cuDevicePrimaryCtxRelease(s->dev);
        dlclose(s->cu.lib);
    }
    free(s->h_stage_emb);
    free(s->bpe.pair_keys);
    free(s->bpe.pair_vals);
    if (s->host_map && s->host_map_bytes > 0) munmap(s->host_map, s->host_map_bytes);
    pthread_mutex_destroy(&s->mu);
    free(s);
}

static inline void ltei_repack_matrix(LinferTeiSession *s, TeiDev w, uint32_t rows, uint32_t cols) {
    uint64_t tiles = ((uint64_t)(rows + 63u) / 64ull) * ((uint64_t)(cols + 63u) / 64ull);
    unsigned gy = (unsigned)((tiles + 59999ull) / 60000ull);
    unsigned gx = (gy > 1u) ? 60000u : (unsigned)tiles;
    void *args[] = { &w, &tiles };
    s->cu.cuLaunchKernel(s->k_repack_nvfp4, gx, gy, 1, 64, 1, 1, 0, s->stream, args, NULL);
}

static inline int ltei_bind_backbone(
    LinferTeiSession *s, LTeiBackbone *bb,
    const LTeiDirEntry *dir, uint32_t n_rec, char prefix, int has_score
) {
    char kbuf[64];
    #define LTEI_REQ_GPU(dst, key) do { \
        const LTeiDirEntry *ent = ltei_find(dir, n_rec, (key)); \
        if (!ent || !ent->is_gpu) return EINVAL; \
        (dst) = s->d_weights + ent->offset; \
    } while (0)
    #define LTEI_REQ_HOST(dst, T, key) do { \
        const LTeiDirEntry *ent = ltei_find(dir, n_rec, (key)); \
        if (!ent || ent->is_gpu) return EINVAL; \
        (dst) = (const T *)(s->host_blob + ent->offset); \
    } while (0)

    kbuf[0] = prefix;
    memcpy(kbuf + 1, ".embed.q", 9);
    LTEI_REQ_HOST(bb->embed_q, int8_t, kbuf);
    memcpy(kbuf + 1, ".embed.sc", 10);
    LTEI_REQ_HOST(bb->embed_sc, float, kbuf);
    memcpy(kbuf + 1, ".norm", 6);
    LTEI_REQ_GPU(bb->final_norm, kbuf);
    if (has_score) {
        memcpy(kbuf + 1, ".score", 7);
        LTEI_REQ_GPU(bb->score_w, kbuf);
    } else {
        bb->score_w = 0;
    }

    #define LTEI_REQ_GPU_FMT(dst, dfmt, key) do { \
        const LTeiDirEntry *ent = ltei_find(dir, n_rec, (key)); \
        if (!ent || !ent->is_gpu) return EINVAL; \
        (dst) = s->d_weights + ent->offset; \
        (dfmt) = (int32_t)ent->fmt; \
    } while (0)
    for (int l = 0; l < LTEI_NUM_LAYERS; ++l) {
        LTeiLayer *ly = &bb->layers[l];
        ltei_fmt_layer_key(kbuf, prefix, l, "in_norm");   LTEI_REQ_GPU(ly->in_norm, kbuf);
        ltei_fmt_layer_key(kbuf, prefix, l, "post_norm"); LTEI_REQ_GPU(ly->post_norm, kbuf);
        ltei_fmt_layer_key(kbuf, prefix, l, "sa.qn");     LTEI_REQ_GPU(ly->sa_qn, kbuf);
        ltei_fmt_layer_key(kbuf, prefix, l, "sa.kn");     LTEI_REQ_GPU(ly->sa_kn, kbuf);
        ltei_fmt_layer_key(kbuf, prefix, l, "sa.q");      LTEI_REQ_GPU_FMT(ly->sa_q, ly->sa_q_fmt, kbuf);
        ltei_fmt_layer_key(kbuf, prefix, l, "sa.k");      LTEI_REQ_GPU_FMT(ly->sa_k, ly->sa_k_fmt, kbuf);
        ltei_fmt_layer_key(kbuf, prefix, l, "sa.v");      LTEI_REQ_GPU_FMT(ly->sa_v, ly->sa_v_fmt, kbuf);
        ltei_fmt_layer_key(kbuf, prefix, l, "sa.o");      LTEI_REQ_GPU_FMT(ly->sa_o, ly->sa_o_fmt, kbuf);
        ltei_fmt_layer_key(kbuf, prefix, l, "mlp.gate");  LTEI_REQ_GPU_FMT(ly->mlp_gate, ly->mlp_gate_fmt, kbuf);
        ltei_fmt_layer_key(kbuf, prefix, l, "mlp.up");    LTEI_REQ_GPU_FMT(ly->mlp_up, ly->mlp_up_fmt, kbuf);
        ltei_fmt_layer_key(kbuf, prefix, l, "mlp.down");  LTEI_REQ_GPU_FMT(ly->mlp_down, ly->mlp_down_fmt, kbuf);
    }
    #undef LTEI_REQ_GPU_FMT
    #undef LTEI_REQ_GPU
    #undef LTEI_REQ_HOST
    return 0;
}

static inline int linfer_qwen3_tei_open(LinferTeiSession **out_s, const char *ltei_path) {
    if (!out_s || !ltei_path) return EINVAL;
    *out_s = NULL;

    int fd = open(ltei_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return errno ? errno : ENOENT;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 4096) { close(fd); return EINVAL; }

    uint8_t hdr[128];
    if (ltei_pread_full(fd, hdr, sizeof(hdr), 0) != 0 || memcmp(hdr, "LTEI", 4) != 0) {
        close(fd); return EINVAL;
    }
    uint32_t ver = 0, flags = 0, n_rec = 0, n_lay = 0, h_sz = 0, i_sz = 0, v_sz = 0;
    uint64_t gpu_bytes = 0, host_off = 0, host_bytes = 0;
    uint32_t gpu_crc = 0, host_crc = 0, dir_crc = 0, hdr_crc = 0;
    memcpy(&ver, hdr + 4, 4);
    memcpy(&flags, hdr + 8, 4);
    memcpy(&n_rec, hdr + 12, 4);
    memcpy(&n_lay, hdr + 16, 4);
    memcpy(&h_sz, hdr + 20, 4);
    memcpy(&i_sz, hdr + 24, 4);
    memcpy(&v_sz, hdr + 28, 4);
    memcpy(&gpu_bytes, hdr + 32, 8);
    memcpy(&host_off, hdr + 40, 8);
    memcpy(&host_bytes, hdr + 48, 8);
    memcpy(&gpu_crc, hdr + 56, 4);
    memcpy(&host_crc, hdr + 60, 4);
    memcpy(&dir_crc, hdr + 64, 4);
    memcpy(&hdr_crc, hdr + 124, 4);
    (void)flags; (void)gpu_crc; (void)host_crc;

    if (ver != 1 || n_lay != LTEI_NUM_LAYERS || h_sz != LTEI_H || i_sz != LTEI_I ||
        v_sz != LTEI_VOCAB || n_rec == 0 || n_rec > 4096 || ltei_crc32(hdr, 124) != hdr_crc) {
        close(fd); return EINVAL;
    }

    size_t dir_bytes = (size_t)n_rec * 96u;
    uint64_t data_base = ((128ull + (uint64_t)dir_bytes) + 4095ull) & ~4095ull;
    if (host_off + host_bytes > (uint64_t)st.st_size || data_base + gpu_bytes > host_off) {
        close(fd); return EINVAL;
    }

    uint8_t *raw_dir = (uint8_t *)malloc(dir_bytes);
    LTeiDirEntry *dir = (LTeiDirEntry *)calloc(n_rec, sizeof(LTeiDirEntry));
    if (!raw_dir || !dir) { free(raw_dir); free(dir); close(fd); return ENOMEM; }
    if (ltei_pread_full(fd, raw_dir, dir_bytes, 128) != 0 || ltei_crc32(raw_dir, dir_bytes) != dir_crc) {
        free(raw_dir); free(dir); close(fd); return EINVAL;
    }
    for (uint32_t i = 0; i < n_rec; ++i) {
        const uint8_t *rp = raw_dir + (size_t)i * 96u;
        memcpy(dir[i].name, rp, 55);
        dir[i].name[55] = '\0';
        memcpy(&dir[i].fmt, rp + 56, 2);
        memcpy(&dir[i].is_gpu, rp + 58, 2);
        memcpy(&dir[i].rows, rp + 60, 4);
        memcpy(&dir[i].cols, rp + 64, 4);
        memcpy(&dir[i].offset, rp + 68, 8);
        memcpy(&dir[i].bytes, rp + 76, 8);
        memcpy(&dir[i].crc32, rp + 84, 4);
        uint64_t lim = dir[i].is_gpu ? gpu_bytes : host_bytes;
        if (dir[i].offset > lim || dir[i].bytes > lim - dir[i].offset) {
            free(raw_dir); free(dir); close(fd); return EINVAL;
        }
    }
    free(raw_dir);

    LinferTeiSession *s = (LinferTeiSession *)calloc(1, sizeof(LinferTeiSession));
    if (!s) { free(dir); close(fd); return ENOMEM; }
    pthread_mutex_init(&s->mu, NULL);

    int rc = ltei_load_cu(&s->cu);
    if (rc != 0) { free(dir); close(fd); linfer_qwen3_tei_close(s); return rc; }
    if (s->cu.cuInit(0) != 0 ||
        s->cu.cuDeviceGet(&s->dev, 0) != 0 ||
        s->cu.cuDevicePrimaryCtxRetain(&s->ctx, s->dev) != 0 ||
        s->cu.cuCtxSetCurrent(s->ctx) != 0 ||
        s->cu.cuStreamCreate(&s->stream, 1u) != 0 ||
        s->cu.cuModuleLoadData(&s->mod, linfer_qwen3_tei_ptx) != 0) {
        free(dir); close(fd); linfer_qwen3_tei_close(s); return EIO;
    }

    #define LTEI_FN(dst, sym) do { \
        if (s->cu.cuModuleGetFunction(&(s->dst), s->mod, (sym)) != 0) { \
            free(dir); close(fd); linfer_qwen3_tei_close(s); return EINVAL; \
        } \
    } while (0)
    LTEI_FN(k_repack_nvfp4, "k_tei_repack_nvfp4");
    LTEI_FN(k_rmsnorm_fwht64, "k_tei_rmsnorm_fwht64");
    LTEI_FN(k_fwht64, "k_tei_fwht64");
    LTEI_FN(k_swiglu_fwht64, "k_tei_swiglu_fwht64");
    LTEI_FN(k_gemm_omma64, "k_tei_gemm_omma64");
    LTEI_FN(k_gemm_dp4a_4, "k_tei_gemm_dp4a_4");
    LTEI_FN(k_qk_norm_rope, "k_tei_qk_norm_rope");
    LTEI_FN(k_varlen_causal_attn, "k_tei_varlen_causal_attn");
    LTEI_FN(k_pool_head, "k_tei_pool_head");
    #undef LTEI_FN

    {
        void *file_map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (file_map == MAP_FAILED) {
            free(dir); linfer_qwen3_tei_close(s); return ENOMEM;
        }
        s->host_map = file_map;
        s->host_map_bytes = (size_t)st.st_size;
        s->host_blob = (const uint8_t *)file_map + host_off;
        s->host_bytes = (size_t)host_bytes;
        if (s->cu.cuMemAlloc_v2(&s->d_weights, (size_t)gpu_bytes) != 0 ||
            s->cu.cuMemcpyHtoD_v2(s->d_weights, (const uint8_t *)file_map + data_base, (size_t)gpu_bytes) != 0) {
            free(dir); linfer_qwen3_tei_close(s); return ENOMEM;
        }
        s->weights_bytes = (size_t)gpu_bytes;
        madvise((uint8_t *)file_map, (size_t)host_off, MADV_DONTNEED);
    }

    for (uint32_t i = 0; i < n_rec; ++i) {
        if (dir[i].is_gpu && (dir[i].fmt == 7 || dir[i].fmt == 8)) {
            ltei_repack_matrix(s, s->d_weights + dir[i].offset, dir[i].rows, dir[i].cols);
        }
    }
    s->cu.cuStreamSynchronize(s->stream);

    const LTeiDirEntry *bpe_ent = ltei_find(dir, n_rec, "host.bpe");
    if (!bpe_ent || bpe_ent->is_gpu ||
        ltei_init_bpe(&s->bpe, s->host_blob + bpe_ent->offset, (size_t)bpe_ent->bytes) != 0 ||
        ltei_bind_backbone(s, &s->emb, dir, n_rec, 'e', 0) != 0 ||
        ltei_bind_backbone(s, &s->rerank, dir, n_rec, 'r', 1) != 0) {
        free(dir); linfer_qwen3_tei_close(s); return EINVAL;
    }
    free(dir);

    // Allocate shared GPU scratch (98.1 MiB shared across both 28L models -> nvidia-smi < 0.90 GiB!)
    {
        uint64_t sc = 0;
        const uint64_t M = LTEI_BATCH_TOKENS;
        #define LTEI_SC(dst, bytes) do { (dst) = sc; sc = ltei_align256(sc + (uint64_t)(bytes)); } while (0)
        LTEI_SC(s->d_h,          M * LTEI_H * 4ull);
        LTEI_SC(s->d_qa,         M * 48ull * LTEI_QA_BYTES);
        LTEI_SC(s->d_qkv,        M * 4096ull * 4ull);
        LTEI_SC(s->d_rope,       (uint64_t)LTEI_MAX_SEQ * 64ull * 8ull);
        LTEI_SC(s->d_pos_ids,    M * 4ull);
        LTEI_SC(s->d_seq_starts, M * 4ull);
        LTEI_SC(s->d_last_idx,   (uint64_t)LTEI_MAX_SUB_BATCH * 4ull);
        LTEI_SC(s->d_out,        (uint64_t)LTEI_MAX_SUB_BATCH * LTEI_H * 4ull);
        #undef LTEI_SC
        if (s->cu.cuMemAlloc_v2(&s->d_scratch, (size_t)sc) != 0) {
            linfer_qwen3_tei_close(s); return ENOMEM;
        }
        s->scratch_bytes = (size_t)sc;
        s->d_h          += s->d_scratch;
        s->d_qa         += s->d_scratch;
        s->d_qkv        += s->d_scratch;
        s->d_rope       += s->d_scratch;
        s->d_pos_ids    += s->d_scratch;
        s->d_seq_starts += s->d_scratch;
        s->d_last_idx   += s->d_scratch;
        s->d_out        += s->d_scratch;
    }

    s->h_stage_emb = (float *)malloc((size_t)LTEI_BATCH_TOKENS * LTEI_H * sizeof(float));
    float *rope_host = (float *)malloc((size_t)LTEI_MAX_SEQ * 128u * sizeof(float));
    if (!s->h_stage_emb || !rope_host) {
        free(rope_host); linfer_qwen3_tei_close(s); return ENOMEM;
    }
    for (int p = 0; p < LTEI_MAX_SEQ; ++p) {
        for (int k = 0; k < 64; ++k) {
            double inv_freq = pow(1000000.0, -(double)(2 * k) / 128.0);
            double ang = (double)p * inv_freq;
            rope_host[(size_t)p * 128u + 2u * (size_t)k]      = (float)cos(ang);
            rope_host[(size_t)p * 128u + 2u * (size_t)k + 1u] = (float)sin(ang);
        }
    }
    if (s->cu.cuMemcpyHtoD_v2(s->d_rope, rope_host, (size_t)LTEI_MAX_SEQ * 128u * sizeof(float)) != 0) {
        free(rope_host); linfer_qwen3_tei_close(s); return EIO;
    }
    free(rope_host);

    *out_s = s;
    return 0;
}

static inline void ltei_launch_gemm(
    LinferTeiSession *s, int M, TeiDev qa_act, int K,
    TeiDev W0, TeiDev y0, int N0, int mode0, int fmt0,
    TeiDev W1, TeiDev y1, int N1, int mode1, int fmt1,
    TeiDev W2, TeiDev y2, int N2, int mode2, int fmt2
) {
    LTeiJobs J;
    memset(&J, 0, sizeof(J));
    J.q = qa_act;
    J.qstride = K / 64;
    J.M = M;
    int cur = 0, n = 1;
    J.first[0] = 0;
    J.j[0] = (LTeiJob){ W0, y0, N0, K / 64, mode0, fmt0 };
    cur += N0 / 64;
    J.first[1] = cur;
    if (W1 && N1 > 0) {
        J.j[1] = (LTeiJob){ W1, y1, N1, K / 64, mode1, fmt1 };
        cur += N1 / 64;
        n = 2;
        J.first[2] = cur;
    }
    if (W2 && N2 > 0) {
        J.j[2] = (LTeiJob){ W2, y2, N2, K / 64, mode2, fmt2 };
        cur += N2 / 64;
        n = 3;
        J.first[3] = cur;
    }
    J.n = n;
    void *args[] = { &J };
    s->cu.cuLaunchKernel(s->k_gemm_dp4a_4, (unsigned)cur, (unsigned)((M + 3) / 4), 1, 256, 1, 1, 0, s->stream, args, NULL);
}

// Run one varlen sub-batch of `B_sub` sequences (`total_toks <= LTEI_BATCH_TOKENS`).
static inline int ltei_forward_subbatch(
    LinferTeiSession *s, const LTeiBackbone *bb,
    const int32_t *all_toks, const int32_t *pos_ids, const int32_t *seq_starts, const int32_t *last_idx,
    int total_toks, int B_sub, int mode, int normalize, float *out_host
) {
    for (int m = 0; m < total_toks; ++m) {
        int32_t tid = all_toks[m];
        if (tid < 0 || tid >= LTEI_VOCAB) tid = LTEI_EOS_EMBED_ID;
        const int8_t *qr = bb->embed_q + (size_t)tid * LTEI_H;
        float sc = bb->embed_sc[tid];
        float *dst = s->h_stage_emb + (size_t)m * LTEI_H;
        for (int d = 0; d < LTEI_H; ++d) dst[d] = (float)qr[d] * sc;
    }

    s->cu.cuMemcpyHtoDAsync_v2(s->d_h, s->h_stage_emb, (size_t)total_toks * LTEI_H * sizeof(float), s->stream);
    s->cu.cuMemcpyHtoDAsync_v2(s->d_pos_ids, pos_ids, (size_t)total_toks * sizeof(int32_t), s->stream);
    s->cu.cuMemcpyHtoDAsync_v2(s->d_seq_starts, seq_starts, (size_t)total_toks * sizeof(int32_t), s->stream);
    s->cu.cuMemcpyHtoDAsync_v2(s->d_last_idx, last_idx, (size_t)B_sub * sizeof(int32_t), s->stream);

    int H = LTEI_H, I = LTEI_I, c2048 = 2048;
    float eps = 1e-6f, attn_scale = 0.08838834764831845f; // 1 / sqrt(128)
    TeiDev qa_dp4a = s->d_qa, qa_omma = 0;
    TeiDev d_q = s->d_qkv;
    TeiDev d_k = s->d_qkv + (uint64_t)LTEI_BATCH_TOKENS * 2048ull * 4ull;
    TeiDev d_v = s->d_qkv + (uint64_t)LTEI_BATCH_TOKENS * 3072ull * 4ull;
    TeiDev d_gate = s->d_qkv;
    const int mlp_chunk = LTEI_BATCH_TOKENS / 2;
    TeiDev d_up   = s->d_qkv + (uint64_t)mlp_chunk * (uint64_t)LTEI_I * 4ull;

    for (int l = 0; l < LTEI_NUM_LAYERS; ++l) {
        const LTeiLayer *ly = &bb->layers[l];
        TeiDev in_norm = ly->in_norm, post_norm = ly->post_norm;
        TeiDev sa_qn = ly->sa_qn, sa_kn = ly->sa_kn;
        {
            void *args[] = { &s->d_h, &in_norm, &qa_dp4a, &qa_omma, &H, &eps };
            s->cu.cuLaunchKernel(s->k_rmsnorm_fwht64, (unsigned)total_toks, 1, 1, 512, 1, 1, 0, s->stream, args, NULL);
        }
        ltei_launch_gemm(
            s, total_toks, s->d_qa, H,
            ly->sa_q, d_q, 2048, 0, ly->sa_q_fmt,
            ly->sa_k, d_k, 1024, 0, ly->sa_k_fmt,
            ly->sa_v, d_v, 1024, 0, ly->sa_v_fmt
        );
        {
            void *args[] = { &d_q, &d_k, &sa_qn, &sa_kn, &s->d_rope, &s->d_pos_ids, &eps };
            s->cu.cuLaunchKernel(s->k_qk_norm_rope, 24, (unsigned)total_toks, 1, 128, 1, 1, 0, s->stream, args, NULL);
        }
        {
            void *args[] = { &d_q, &d_k, &d_v, &s->d_seq_starts, &d_q, &attn_scale };
            s->cu.cuLaunchKernel(s->k_varlen_causal_attn, 16, (unsigned)total_toks, 1, 256, 1, 1, 0, s->stream, args, NULL);
        }
        {
            void *args[] = { &d_q, &qa_dp4a, &qa_omma, &c2048 };
            s->cu.cuLaunchKernel(s->k_fwht64, 4, (unsigned)total_toks, 1, 256, 1, 1, 0, s->stream, args, NULL);
        }
        ltei_launch_gemm(s, total_toks, s->d_qa, 2048, ly->sa_o, s->d_h, H, 1, ly->sa_o_fmt, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);

        for (int m0 = 0; m0 < total_toks; m0 += mlp_chunk) {
            int mc = (total_toks - m0 < mlp_chunk) ? (total_toks - m0) : mlp_chunk;
            TeiDev h_sub = s->d_h + (uint64_t)m0 * (uint64_t)H * 4ull;
            {
                void *args[] = { &h_sub, &post_norm, &qa_dp4a, &qa_omma, &H, &eps };
                s->cu.cuLaunchKernel(s->k_rmsnorm_fwht64, (unsigned)mc, 1, 1, 512, 1, 1, 0, s->stream, args, NULL);
            }
            ltei_launch_gemm(
                s, mc, s->d_qa, H,
                ly->mlp_gate, d_gate, I, 0, ly->mlp_gate_fmt,
                ly->mlp_up,   d_up,   I, 0, ly->mlp_up_fmt,
                0, 0, 0, 0, 0
            );
            {
                void *args[] = { &d_gate, &d_up, &qa_dp4a, &qa_omma, &I };
                s->cu.cuLaunchKernel(s->k_swiglu_fwht64, 6, (unsigned)mc, 1, 256, 1, 1, 0, s->stream, args, NULL);
            }
            ltei_launch_gemm(s, mc, s->d_qa, I, ly->mlp_down, h_sub, H, 1, ly->mlp_down_fmt, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        }
    }

    {
        TeiDev fn = bb->final_norm, sw = bb->score_w;
        void *args[] = { &s->d_h, &s->d_last_idx, &fn, &sw, &s->d_out, &mode, &normalize, &eps };
        s->cu.cuLaunchKernel(s->k_pool_head, (unsigned)B_sub, 1, 1, 256, 1, 1, 0, s->stream, args, NULL);
    }
    size_t out_floats = (mode == 0) ? (size_t)B_sub : ((size_t)B_sub * LTEI_H);
    s->cu.cuMemcpyDtoHAsync_v2(out_host, s->d_out, out_floats * sizeof(float), s->stream);
    if (s->cu.cuStreamSynchronize(s->stream) != 0) return EIO;
    return 0;
}

static inline int ltei_run_sequences(
    LinferTeiSession *s, int is_embed,
    const char *const *texts, const size_t *text_lens, int n_texts,
    int max_len, int allow_specials, int normalize_or_raw,
    float *out_floats, int *out_total_tokens
) {
    if (!s || n_texts < 0 || (n_texts > 0 && (!texts || !out_floats))) return EINVAL;
    if (out_total_tokens) *out_total_tokens = 0;
    if (n_texts == 0) return 0;
    if (max_len <= 0 || max_len > LTEI_MAX_SEQ) max_len = is_embed ? LTEI_MAX_SEQ : 1024;

    int32_t *seq_tok = (int32_t *)malloc((size_t)max_len * sizeof(int32_t));
    int32_t *all_toks = (int32_t *)malloc((size_t)LTEI_BATCH_TOKENS * sizeof(int32_t));
    int32_t *pos_ids = (int32_t *)malloc((size_t)LTEI_BATCH_TOKENS * sizeof(int32_t));
    int32_t *seq_starts = (int32_t *)malloc((size_t)LTEI_BATCH_TOKENS * sizeof(int32_t));
    int32_t *last_idx = (int32_t *)malloc((size_t)LTEI_MAX_SUB_BATCH * sizeof(int32_t));
    if (!seq_tok || !all_toks || !pos_ids || !seq_starts || !last_idx) {
        free(seq_tok); free(all_toks); free(pos_ids); free(seq_starts); free(last_idx);
        return ENOMEM;
    }

    pthread_mutex_lock(&s->mu);
    if (s->cu.cuCtxSetCurrent(s->ctx) != 0) {
        pthread_mutex_unlock(&s->mu);
        free(seq_tok); free(all_toks); free(pos_ids); free(seq_starts); free(last_idx);
        return EIO;
    }

    const LTeiBackbone *bb = is_embed ? &s->emb : &s->rerank;
    int mode = is_embed ? 1 : 0;
    int norm_flag = is_embed ? (normalize_or_raw != 0 ? 1 : 0) : 0;
    int raw_scores = (!is_embed && normalize_or_raw != 0) ? 1 : 0;

    int cur_b = 0, cur_m = 0, out_base = 0, grand_toks = 0;
    int rc = 0;

    for (int i = 0; i < n_texts; ++i) {
        size_t tlen = text_lens ? text_lens[i] : strlen(texts[i]);
        int nt = ltei_tokenize(&s->bpe, texts[i], tlen, allow_specials, is_embed ? 1 : 0, seq_tok, max_len);
        grand_toks += nt;

        if (cur_b > 0 && (cur_m + nt > LTEI_BATCH_TOKENS || cur_b >= LTEI_MAX_SUB_BATCH)) {
            float *dst = is_embed ? (out_floats + (size_t)out_base * LTEI_H) : (out_floats + out_base);
            rc = ltei_forward_subbatch(s, bb, all_toks, pos_ids, seq_starts, last_idx, cur_m, cur_b, mode, norm_flag, dst);
            if (rc != 0) break;
            out_base += cur_b;
            cur_b = 0;
            cur_m = 0;
        }

        int s0 = cur_m;
        for (int t = 0; t < nt; ++t) {
            all_toks[cur_m] = seq_tok[t];
            pos_ids[cur_m] = t;
            seq_starts[cur_m] = s0;
            ++cur_m;
        }
        last_idx[cur_b++] = cur_m - 1;
    }

    if (rc == 0 && cur_b > 0) {
        float *dst = is_embed ? (out_floats + (size_t)out_base * LTEI_H) : (out_floats + out_base);
        rc = ltei_forward_subbatch(s, bb, all_toks, pos_ids, seq_starts, last_idx, cur_m, cur_b, mode, norm_flag, dst);
    }

    pthread_mutex_unlock(&s->mu);
    free(seq_tok); free(all_toks); free(pos_ids); free(seq_starts); free(last_idx);

    if (rc == 0 && !is_embed && !raw_scores) {
        for (int i = 0; i < n_texts; ++i) {
            double x = (double)out_floats[i];
            double prob = (x >= 0.0) ? (1.0 / (1.0 + exp(-x))) : (exp(x) / (1.0 + exp(x)));
            out_floats[i] = (float)prob;
        }
    }
    if (out_total_tokens) *out_total_tokens = grand_toks;
    return rc;
}

// Official Qwen3-Reranker ChatML `<Instruct> / <Query> / <Document>` formatter + scorer.
static inline int linfer_qwen3_tei_rerank(
    LinferTeiSession *s,
    const char *query, size_t query_len,
    const char *instruction, size_t inst_len,
    const char *const *docs, const size_t *doc_lens, int n_docs,
    int max_len, int raw_scores,
    float *out_scores, int *out_total_tokens
) {
    static const char k_default_inst[] =
        "Given a search query, retrieve relevant personal memory passages that answer or relate to the query";
    static const char k_p0[] =
        "<|im_start|>system\n"
        "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
        "Note that the answer can only be \"yes\" or \"no\"."
        "<|im_end|>\n<|im_start|>user\n<Instruct>: ";
    static const char k_p1[] = "\n<Query>: ";
    static const char k_p2[] = "\n<Document>: ";
    static const char k_p3[] = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

    if (!s || !query || n_docs < 0 || (n_docs > 0 && (!docs || !out_scores))) return EINVAL;
    if (n_docs == 0) { if (out_total_tokens) *out_total_tokens = 0; return 0; }

    const char *inst = k_default_inst;
    size_t ilen = sizeof(k_default_inst) - 1u;
    if (instruction && inst_len > 0) {
        size_t a = 0, b = inst_len;
        while (a < b && (instruction[a] == ' ' || instruction[a] == '\t' || instruction[a] == '\r' || instruction[a] == '\n')) ++a;
        while (b > a && (instruction[b - 1] == ' ' || instruction[b - 1] == '\t' || instruction[b - 1] == '\r' || instruction[b - 1] == '\n')) --b;
        if (b > a) { inst = instruction + a; ilen = b - a; }
    }

    char **formatted = (char **)calloc((size_t)n_docs, sizeof(char *));
    size_t *flens = (size_t *)calloc((size_t)n_docs, sizeof(size_t));
    if (!formatted || !flens) { free(formatted); free(flens); return ENOMEM; }

    const size_t l0 = sizeof(k_p0) - 1u, l1 = sizeof(k_p1) - 1u, l2 = sizeof(k_p2) - 1u, l3 = sizeof(k_p3) - 1u;
    for (int i = 0; i < n_docs; ++i) {
        size_t dlen = doc_lens ? doc_lens[i] : strlen(docs[i]);
        size_t tot = l0 + ilen + l1 + query_len + l2 + dlen + l3;
        char *buf = (char *)malloc(tot + 1u);
        if (!buf) {
            for (int j = 0; j < i; ++j) free(formatted[j]);
            free(formatted); free(flens);
            return ENOMEM;
        }
        size_t o = 0;
        memcpy(buf + o, k_p0, l0); o += l0;
        memcpy(buf + o, inst, ilen); o += ilen;
        memcpy(buf + o, k_p1, l1); o += l1;
        memcpy(buf + o, query, query_len); o += query_len;
        memcpy(buf + o, k_p2, l2); o += l2;
        memcpy(buf + o, docs[i], dlen); o += dlen;
        memcpy(buf + o, k_p3, l3); o += l3;
        buf[o] = '\0';
        formatted[i] = buf;
        flens[i] = o;
    }

    int rc = ltei_run_sequences(
        s, 0, (const char *const *)formatted, flens, n_docs,
        max_len > 0 ? max_len : 1024, 1, raw_scores, out_scores, out_total_tokens
    );
    for (int i = 0; i < n_docs; ++i) free(formatted[i]);
    free(formatted);
    free(flens);
    return rc;
}

static inline int linfer_qwen3_tei_embed(
    LinferTeiSession *s,
    const char *const *texts, const size_t *text_lens, int n_texts,
    int max_len, int normalize,
    float *out_emb_1024, int *out_total_tokens
) {
    return ltei_run_sequences(
        s, 1, texts, text_lens, n_texts,
        max_len > 0 ? max_len : LTEI_MAX_SEQ, 0, normalize, out_emb_1024, out_total_tokens
    );
}

#endif // LINFER_CUDA_QWEN3_TEI_H
