#ifndef LINFER_CUDA_COHERE_ASR_H
#define LINFER_CUDA_COHERE_ASR_H
// GPU-resident Cohere Transcribe 2.0 (cohere_asr_v2) Speech-to-Text engine (`< 1.8 GiB` VRAM).
// Zero buffered stdio (`FILE*`) and zero `fcntl` usage: strictly POSIX fds + pthread ffmpeg fallback + CUDA Driver API.

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include "linfer_cohere_asr_ptx.h"

enum {
    LCAS_ENC_LAYERS = 48,
    LCAS_ENC_H = 1280,
    LCAS_ENC_I = 3840,
    LCAS_DEC_LAYERS = 8,
    LCAS_DEC_H = 1024,
    LCAS_DEC_I = 3072,
    LCAS_VOCAB = 16384,
    LCAS_CTC_VOCAB = 14965,
    LCAS_CTC_BLANK = 14964,
    LCAS_MAX_MEL = 3600,   // > 35.0s max chunk @ 10 ms hop
    LCAS_MAX_ENC = 456,    // ceil(3600 / 8) + margin
    LCAS_MAX_DEC = 512
};

typedef uint64_t CasDev;
typedef void (*LinferAsrPieceFn)(const char *piece, size_t len, void *user);

typedef struct {
    char *word;
    float start_s;
    float end_s;
} LinferAsrWord;

typedef struct {
    char *text;
    char detected_lang[8];
    int lang_was_auto;
    float duration_s;
    LinferAsrWord *words;
    int n_words;
} LinferAsrResult;

typedef struct {
    CasDev n_ff1, n_sa, n_conv, n_ff2;
    CasDev ff1_gate, ff1_gate_b, ff1_up, ff1_up_b, ff1_down, ff1_down_b;
    CasDev sa_q, sa_k, sa_v, sa_o, sa_o_b, sa_qn, sa_kn;
    CasDev cv_pw1, cv_pw1_b, cv_dw, cv_dw_b, cv_pw2, cv_pw2_b;
    CasDev ff2_gate, ff2_gate_b, ff2_up, ff2_up_b, ff2_down, ff2_down_b;
} LCasEncLayer;

typedef struct {
    CasDev n_sa, n_ca, n_ffn;
    CasDev sa_q, sa_k, sa_v, sa_o, sa_qn, sa_kn;
    CasDev ca_q, ca_k, ca_v, ca_o, ca_qn, ca_kn;
    CasDev ffn_gate, ffn_up, ffn_down;
    CasDev kv_k, kv_v;       // [LCAS_MAX_DEC, 4 * 128] F32
    CasDev cross_k, cross_v; // [LCAS_MAX_ENC, 8 * 128] F32
} LCasDecLayer;

typedef struct {
    char name[64];
    uint64_t offset, bytes;
    uint32_t rows, cols;
    uint16_t fmt, flags;
    uint32_t crc32;
} LCasDirEntry;

typedef struct {
    uint32_t left, right, merged;
} LCasBpeMerge;

typedef struct {
    char code[8];
    int id;
} LCasLangEntry;

typedef struct {
    void *lib;
    int (*cuInit)(unsigned);
    int (*cuDeviceGet)(int *, int);
    int (*cuDevicePrimaryCtxRetain)(void **, int);
    int (*cuDevicePrimaryCtxRelease_v2)(int);
    int (*cuCtxPushCurrent_v2)(void *);
    int (*cuCtxPopCurrent_v2)(void **);
    int (*cuModuleLoadData)(void **, const void *);
    int (*cuModuleUnload)(void *);
    int (*cuModuleGetFunction)(void **, void *, const char *);
    int (*cuMemAlloc_v2)(CasDev *, size_t);
    int (*cuMemFree_v2)(CasDev);
    int (*cuMemsetD8_v2)(CasDev, unsigned char, size_t);
    int (*cuMemcpyHtoD_v2)(CasDev, const void *, size_t);
    int (*cuMemcpyDtoH_v2)(void *, CasDev, size_t);
    int (*cuMemcpyHtoDAsync_v2)(CasDev, const void *, size_t, void *);
    int (*cuMemcpyDtoHAsync_v2)(void *, CasDev, size_t, void *);
    int (*cuLaunchKernel)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
    int (*cuStreamCreate)(void **, unsigned);
    int (*cuStreamDestroy_v2)(void *);
    int (*cuStreamSynchronize)(void *);
    int (*cuStreamBeginCapture_v2)(void *, int);
    int (*cuStreamEndCapture)(void *, void **);
    int (*cuGraphInstantiateWithFlags)(void **, void *, unsigned);
    int (*cuGraphExecDestroy)(void *);
    int (*cuGraphDestroy)(void *);
    int (*cuGraphLaunch)(void *, void *);

    int dev;
    void *ctx;
    void *stream;
    void *mod;
    void *dec_graph_exec;
    void *dec_graph8_exec;
    pthread_mutex_t mu;

    // Kernel handles
    void *k_rmsnorm, *k_fwht64, *k_gemm_nvfp4, *k_gemm_bf16, *k_gemv_nvfp4, *k_gemv_nvfp4_multi, *k_gemv_bf16;
    void *k_swiglu, *k_f32_to_bf16, *k_sub_conv3x3, *k_sub_pw1x1, *k_glu, *k_dwconv9;
    void *k_qknorm_rope, *k_flash_attn, *k_embed, *k_dec_kv_w1, *k_dec_sa2, *k_dec_ca1;
    void *k_copy_f32, *k_argmax_inc, *k_wb_proj, *k_wb_gn, *k_wb_conv5, *k_wb_pw;

    // Contiguous GPU allocations
    CasDev weights_buf, scratch_buf;
    size_t weights_bytes, scratch_bytes;

    // Bound weight addresses
    CasDev sub_w[7], sub_b[7], sub_out_w, sub_out_b;
    LCasEncLayer enc[LCAS_ENC_LAYERS];
    CasDev enc_final_norm, dec_bridge, dec_embed, dec_final_norm;
    LCasDecLayer dec[LCAS_DEC_LAYERS];
    CasDev aln_ctc_w, aln_ctc_b, aln_enc_w, aln_enc_b, aln_sub, aln_mel_w, aln_mel_b;
    CasDev aln_nw[4], aln_nb[4], aln_cw[4], aln_cb[4], aln_pw[4], aln_pb[4], aln_out_w, aln_out_b;

    // Scratch addresses (subsampler ping-pong aliases encoder/alignment arena)
    CasDev d_mel, d_arena_a, d_arena_b;
    CasDev d_enc_h, d_enc_h8, d_enc_h24, d_enc_proj;
    CasDev d_x_bf16, d_ff_gate, d_ff_up, d_ff_mid, d_q, d_k, d_v, d_attn_bf16;
    CasDev d_dec_h, d_dec_xn, d_dec_q, d_dec_k, d_dec_v, d_dec_attn, d_dec_gate, d_dec_up, d_dec_mid, d_logits;
    CasDev d_tok_buf, d_pos, d_enc_len;

    // Host frontend & tokenizer tables
    float mel_filters[128 * 257];
    int mel_f_lo[128], mel_f_hi[128];
    float hann_win[400];
    float fft_cos[256], fft_sin[256];
    uint32_t *dec_offs;
    uint8_t *dec_bytes;
    uint8_t *dec_special;
    LCasLangEntry langs[256];
    int n_langs;
    uint32_t *ctc_offs;
    uint8_t *ctc_bytes;
    LCasBpeMerge *ctc_merges;
    int n_ctc_merges;
    int32_t ctc_piece_ht[32768];
    uint64_t ctc_merge_hk[65536];
    int32_t ctc_merge_hr[65536];
    int32_t ctc_merge_hm[65536];
} LinferCohereAsr;

static inline uint32_t lcas_crc32(const uint8_t *p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int k = 0; k < 8; ++k) c = (c & 1u) ? ((c >> 1) ^ 0xEDB88320u) : (c >> 1);
    }
    return c ^ 0xFFFFFFFFu;
}

static inline int lcas_pread_full(int fd, void *dst, size_t len, uint64_t off) {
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

static inline uint64_t lcas_align256(uint64_t x) { return (x + 255ull) & ~255ull; }

static inline void lcas_fmt_key(char *dst, size_t cap, const char *p1, int idx, const char *p2) {
    size_t o = 0;
    while (*p1 && o + 1 < cap) dst[o++] = *p1++;
    if (idx >= 0) {
        char digits[16];
        int nd = 0, v = idx;
        if (v == 0) digits[nd++] = '0';
        else { while (v > 0 && nd < 16) { digits[nd++] = (char)('0' + (v % 10)); v /= 10; } }
        while (nd > 0 && o + 1 < cap) dst[o++] = digits[--nd];
    }
    while (*p2 && o + 1 < cap) dst[o++] = *p2++;
    dst[o] = '\0';
}

static inline const LCasDirEntry *lcas_find_ent(const LCasDirEntry *dir, uint32_t n, const char *name) {
    for (uint32_t i = 0; i < n; ++i) {
        if (strncmp(dir[i].name, name, 64) == 0) return &dir[i];
    }
    return NULL;
}

static inline void linfer_cohere_asr_free_result(LinferAsrResult *r) {
    if (!r) return;
    free(r->text);
    if (r->words) {
        for (int i = 0; i < r->n_words; ++i) free(r->words[i].word);
        free(r->words);
    }
    memset(r, 0, sizeof(*r));
}

static inline void linfer_cohere_asr_close(LinferCohereAsr *s) {
    if (!s) return;
    if (s->ctx && s->cuCtxPushCurrent_v2) {
        void *popped = NULL;
        if (s->cuCtxPushCurrent_v2(s->ctx) == 0) {
            if (s->dec_graph8_exec && s->cuGraphExecDestroy) s->cuGraphExecDestroy(s->dec_graph8_exec);
            if (s->dec_graph_exec && s->cuGraphExecDestroy) s->cuGraphExecDestroy(s->dec_graph_exec);
            if (s->stream && s->cuStreamDestroy_v2) s->cuStreamDestroy_v2(s->stream);
            if (s->scratch_buf && s->cuMemFree_v2) s->cuMemFree_v2(s->scratch_buf);
            if (s->weights_buf && s->cuMemFree_v2) s->cuMemFree_v2(s->weights_buf);
            if (s->mod && s->cuModuleUnload) s->cuModuleUnload(s->mod);
            s->cuCtxPopCurrent_v2(&popped);
        }
        if (s->cuDevicePrimaryCtxRelease_v2) s->cuDevicePrimaryCtxRelease_v2(s->dev);
    }
    if (s->lib) dlclose(s->lib);
    free(s->dec_offs);
    free(s->dec_bytes);
    free(s->dec_special);
    free(s->ctc_offs);
    free(s->ctc_bytes);
    free(s->ctc_merges);
    pthread_mutex_destroy(&s->mu);
    memset(s, 0, sizeof(*s));
}

// Launch one M=1 decode step on stream `st` (used both to capture `dec_graph_exec` and as fallback).
static inline int lcas_record_decode_step(LinferCohereAsr *s, void *st, CasDev ring_slot) {
    int one = 1, h_dec = LCAS_DEC_H, i_dec = LCAS_DEC_I, vocab = LCAS_VOCAB;
    int zero = 0, add_res = 1;
    float eps = 2.44140625e-10f, scale1 = 1.0f;
    CasDev null_dev = 0;

    void *p_emb[] = { &s->dec_embed, &s->d_tok_buf, &s->d_dec_h, &one, &h_dec };
    if (s->cuLaunchKernel(s->k_embed, (LCAS_DEC_H + 255) / 256, 1, 1, 256, 1, 1, 0, st, p_emb, NULL) != 0) return EIO;

    for (int l = 0; l < LCAS_DEC_LAYERS; ++l) {
        LCasDecLayer *dl = &s->dec[l];
        // 1. Self-attention
        void *p_n1[] = { &s->d_dec_h, &dl->n_sa, &s->d_dec_xn, &null_dev, &h_dec, &eps };
        if (s->cuLaunchKernel(s->k_rmsnorm, 1, 1, 1, 256, 1, 1, 0, st, p_n1, NULL) != 0) return EIO;

        int kv_dim = 512, zero_n = 0;
        void *p_sqkv[] = {
            &s->d_dec_xn,
            &dl->sa_q, &s->d_dec_q, &h_dec,
            &dl->sa_k, &s->d_dec_k, &kv_dim,
            &dl->sa_v, &s->d_dec_v, &kv_dim,
            &h_dec
        };
        if (s->cuLaunchKernel(s->k_gemv_nvfp4_multi, (h_dec + 2 * kv_dim) / 32, 1, 1, 256, 1, 1, 0, st, p_sqkv, NULL) != 0) return EIO;

        void *p_kw[] = { &s->d_dec_k, &s->d_dec_v, &dl->sa_kn, &dl->kv_k, &dl->kv_v, &s->d_pos, &eps };
        if (s->cuLaunchKernel(s->k_dec_kv_w1, 4, 1, 1, 128, 1, 1, 0, st, p_kw, NULL) != 0) return EIO;

        void *p_sa[] = { &s->d_dec_q, &dl->sa_qn, &dl->kv_k, &dl->kv_v, &s->d_pos, &s->d_dec_attn, &eps };
        if (s->cuLaunchKernel(s->k_dec_sa2, 8, 1, 1, 128, 1, 1, 0, st, p_sa, NULL) != 0) return EIO;

        void *p_so[] = { &s->d_dec_attn, &dl->sa_o, &null_dev, &s->d_dec_h, &h_dec, &h_dec, &add_res, &scale1 };
        if (s->cuLaunchKernel(s->k_gemv_nvfp4, h_dec / 32, 1, 1, 256, 1, 1, 0, st, p_so, NULL) != 0) return EIO;

        // 2. Cross-attention
        void *p_n2[] = { &s->d_dec_h, &dl->n_ca, &s->d_dec_xn, &null_dev, &h_dec, &eps };
        if (s->cuLaunchKernel(s->k_rmsnorm, 1, 1, 1, 256, 1, 1, 0, st, p_n2, NULL) != 0) return EIO;

        void *p_cq[] = { &s->d_dec_xn, &dl->ca_q, &null_dev, &s->d_dec_q, &h_dec, &h_dec, &zero, &scale1 };
        if (s->cuLaunchKernel(s->k_gemv_nvfp4, h_dec / 32, 1, 1, 256, 1, 1, 0, st, p_cq, NULL) != 0) return EIO;

        void *p_ca[] = { &s->d_dec_q, &dl->ca_qn, &dl->cross_k, &dl->cross_v, &s->d_enc_len, &s->d_dec_attn, &eps };
        if (s->cuLaunchKernel(s->k_dec_ca1, 8, 1, 1, 128, 1, 1, 0, st, p_ca, NULL) != 0) return EIO;

        void *p_co[] = { &s->d_dec_attn, &dl->ca_o, &null_dev, &s->d_dec_h, &h_dec, &h_dec, &add_res, &scale1 };
        if (s->cuLaunchKernel(s->k_gemv_nvfp4, h_dec / 32, 1, 1, 256, 1, 1, 0, st, p_co, NULL) != 0) return EIO;

        // 3. SwiGLU FFN + FWHT-64 down_proj
        void *p_n3[] = { &s->d_dec_h, &dl->n_ffn, &s->d_dec_xn, &null_dev, &h_dec, &eps };
        if (s->cuLaunchKernel(s->k_rmsnorm, 1, 1, 1, 256, 1, 1, 0, st, p_n3, NULL) != 0) return EIO;

        void *p_fgu[] = {
            &s->d_dec_xn,
            &dl->ffn_gate, &s->d_dec_gate, &i_dec,
            &dl->ffn_up, &s->d_dec_up, &i_dec,
            &null_dev, &null_dev, &zero_n,
            &h_dec
        };
        if (s->cuLaunchKernel(s->k_gemv_nvfp4_multi, (2 * i_dec) / 32, 1, 1, 256, 1, 1, 0, st, p_fgu, NULL) != 0) return EIO;

        void *p_sw[] = { &s->d_dec_gate, &s->d_dec_up, &s->d_dec_mid, &null_dev, &i_dec };
        if (s->cuLaunchKernel(s->k_swiglu, (i_dec + 255) / 256, 1, 1, 256, 1, 1, 0, st, p_sw, NULL) != 0) return EIO;

        void *p_fw[] = { &s->d_dec_mid, &s->d_dec_gate, &null_dev, &i_dec };
        if (s->cuLaunchKernel(s->k_fwht64, (i_dec + 63) / 64, 1, 1, 64, 1, 1, 0, st, p_fw, NULL) != 0) return EIO;

        void *p_fd[] = { &s->d_dec_gate, &dl->ffn_down, &null_dev, &s->d_dec_h, &h_dec, &i_dec, &add_res, &scale1 };
        if (s->cuLaunchKernel(s->k_gemv_nvfp4, h_dec / 32, 1, 1, 256, 1, 1, 0, st, p_fd, NULL) != 0) return EIO;
    }

    void *p_nf[] = { &s->d_dec_h, &s->dec_final_norm, &s->d_dec_xn, &null_dev, &h_dec, &eps };
    if (s->cuLaunchKernel(s->k_rmsnorm, 1, 1, 1, 256, 1, 1, 0, st, p_nf, NULL) != 0) return EIO;

    void *p_lm[] = { &s->d_dec_xn, &s->dec_embed, &null_dev, &s->d_logits, &vocab, &h_dec };
    if (s->cuLaunchKernel(s->k_gemv_bf16, vocab / 32, 1, 1, 256, 1, 1, 0, st, p_lm, NULL) != 0) return EIO;

    void *p_am[] = { &s->d_logits, &vocab, &s->d_tok_buf, &s->d_pos, &ring_slot };
    if (s->cuLaunchKernel(s->k_argmax_inc, 1, 1, 1, 256, 1, 1, 0, st, p_am, NULL) != 0) return EIO;
    return 0;
}

static inline int linfer_cohere_asr_open(LinferCohereAsr *s, const char *lcas_path) {
    memset(s, 0, sizeof(*s));
    pthread_mutex_init(&s->mu, NULL);

    int fd = open(lcas_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return errno ? errno : ENOENT;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 4096) { close(fd); return EINVAL; }

    uint8_t hdr[64];
    if (lcas_pread_full(fd, hdr, 64, 0) != 0 || memcmp(hdr, "LCAS", 4) != 0) { close(fd); return EINVAL; }
    uint32_t ver = 0, n_tensors = 0, dir_crc = 0, hdr_crc = 0, data_start = 0;
    uint64_t gpu_blob_bytes = 0;
    memcpy(&ver, hdr + 4, 4);
    memcpy(&n_tensors, hdr + 8, 4);
    memcpy(&gpu_blob_bytes, hdr + 44, 8);
    memcpy(&dir_crc, hdr + 52, 4);
    memcpy(&hdr_crc, hdr + 56, 4);
    memcpy(&data_start, hdr + 60, 4);
    if (ver != 1 || lcas_crc32(hdr, 56) != hdr_crc || n_tensors < 100 || n_tensors > 4096) {
        close(fd);
        return EINVAL;
    }

    size_t dir_bytes = (size_t)n_tensors * 96u;
    uint8_t *dir_raw = (uint8_t *)malloc(dir_bytes);
    if (!dir_raw) { close(fd); return ENOMEM; }
    if (lcas_pread_full(fd, dir_raw, dir_bytes, 64) != 0 || lcas_crc32(dir_raw, dir_bytes) != dir_crc) {
        free(dir_raw);
        close(fd);
        return EINVAL;
    }
    LCasDirEntry *dir = (LCasDirEntry *)calloc(n_tensors, sizeof(LCasDirEntry));
    if (!dir) { free(dir_raw); close(fd); return ENOMEM; }
    for (uint32_t i = 0; i < n_tensors; ++i) {
        const uint8_t *e = dir_raw + (size_t)i * 96u;
        memcpy(dir[i].name, e, 64);
        dir[i].name[63] = '\0';
        memcpy(&dir[i].offset, e + 64, 8);
        memcpy(&dir[i].bytes, e + 72, 8);
        memcpy(&dir[i].rows, e + 80, 4);
        memcpy(&dir[i].cols, e + 84, 4);
        memcpy(&dir[i].fmt, e + 88, 2);
        memcpy(&dir[i].flags, e + 90, 2);
        memcpy(&dir[i].crc32, e + 92, 4);
    }
    free(dir_raw);

    // Load libcuda.so.1 and retain primary context on device 0
    s->lib = dlopen("libcuda.so.1", RTLD_NOW);
    if (!s->lib) { free(dir); close(fd); return ENOSYS; }
#define LCAS_SYM(fn) do { *(void **)(&s->fn) = dlsym(s->lib, #fn); if (!s->fn) { free(dir); close(fd); linfer_cohere_asr_close(s); return ENOSYS; } } while (0)
    LCAS_SYM(cuInit);
    LCAS_SYM(cuDeviceGet);
    LCAS_SYM(cuDevicePrimaryCtxRetain);
    LCAS_SYM(cuDevicePrimaryCtxRelease_v2);
    LCAS_SYM(cuCtxPushCurrent_v2);
    LCAS_SYM(cuCtxPopCurrent_v2);
    LCAS_SYM(cuModuleLoadData);
    LCAS_SYM(cuModuleUnload);
    LCAS_SYM(cuModuleGetFunction);
    LCAS_SYM(cuMemAlloc_v2);
    LCAS_SYM(cuMemFree_v2);
    LCAS_SYM(cuMemsetD8_v2);
    LCAS_SYM(cuMemcpyHtoD_v2);
    LCAS_SYM(cuMemcpyDtoH_v2);
    LCAS_SYM(cuMemcpyHtoDAsync_v2);
    LCAS_SYM(cuMemcpyDtoHAsync_v2);
    LCAS_SYM(cuLaunchKernel);
    LCAS_SYM(cuStreamCreate);
    LCAS_SYM(cuStreamDestroy_v2);
    LCAS_SYM(cuStreamSynchronize);
    LCAS_SYM(cuStreamBeginCapture_v2);
    LCAS_SYM(cuStreamEndCapture);
    LCAS_SYM(cuGraphInstantiateWithFlags);
    LCAS_SYM(cuGraphExecDestroy);
    LCAS_SYM(cuGraphDestroy);
    LCAS_SYM(cuGraphLaunch);
#undef LCAS_SYM

    if (s->cuInit(0) != 0 || s->cuDeviceGet(&s->dev, 0) != 0 ||
        s->cuDevicePrimaryCtxRetain(&s->ctx, s->dev) != 0 ||
        s->cuCtxPushCurrent_v2(s->ctx) != 0) {
        free(dir);
        close(fd);
        linfer_cohere_asr_close(s);
        return EIO;
    }

    void *popped = NULL;
    int rc = EIO;
    if (s->cuStreamCreate(&s->stream, 1u /* CU_STREAM_NON_BLOCKING */) != 0) goto fail;
    if (s->cuModuleLoadData(&s->mod, linfer_cohere_asr_ptx) != 0) goto fail;

#define LCAS_K(dst, nm) if (s->cuModuleGetFunction(&s->dst, s->mod, nm) != 0) goto fail
    LCAS_K(k_rmsnorm, "k_cas_rmsnorm");
    LCAS_K(k_fwht64, "k_cas_fwht64");
    LCAS_K(k_gemm_nvfp4, "k_cas_gemm_nvfp4");
    LCAS_K(k_gemm_bf16, "k_cas_gemm_bf16");
    LCAS_K(k_gemv_nvfp4, "k_cas_gemv_nvfp4");
    LCAS_K(k_gemv_nvfp4_multi, "k_cas_gemv_nvfp4_multi");
    LCAS_K(k_gemv_bf16, "k_cas_gemv_bf16");
    LCAS_K(k_swiglu, "k_cas_swiglu");
    LCAS_K(k_f32_to_bf16, "k_cas_f32_to_bf16");
    LCAS_K(k_sub_conv3x3, "k_cas_sub_conv3x3_s2");
    LCAS_K(k_sub_pw1x1, "k_cas_sub_pw1x1_silu");
    LCAS_K(k_glu, "k_cas_glu");
    LCAS_K(k_dwconv9, "k_cas_dwconv9_silu_bf16");
    LCAS_K(k_qknorm_rope, "k_cas_qknorm_rope");
    LCAS_K(k_flash_attn, "k_cas_flash_attn_bf16");
    LCAS_K(k_embed, "k_cas_embed");
    LCAS_K(k_dec_kv_w1, "k_cas_dec_kv_write_1");
    LCAS_K(k_dec_sa2, "k_cas_dec_self_attn_2");
    LCAS_K(k_dec_ca1, "k_cas_dec_cross_attn_1");
    LCAS_K(k_copy_f32, "k_cas_copy_f32");
    LCAS_K(k_argmax_inc, "k_cas_argmax_inc");
    LCAS_K(k_wb_proj, "k_cas_wb_proj");
    LCAS_K(k_wb_gn, "k_cas_wb_groupnorm");
    LCAS_K(k_wb_conv5, "k_cas_wb_conv5_gelu");
    LCAS_K(k_wb_pw, "k_cas_wb_pw");
#undef LCAS_K

    // Allocate single contiguous GPU weight buffer and upload in 64 MiB chunks
    s->weights_bytes = (size_t)gpu_blob_bytes;
    if (s->cuMemAlloc_v2(&s->weights_buf, s->weights_bytes) != 0) { rc = ENOMEM; goto fail; }
    {
        const size_t CH = 64ull * 1024ull * 1024ull;
        uint8_t *stage = (uint8_t *)malloc(CH);
        if (!stage) { rc = ENOMEM; goto fail; }
        size_t rem = s->weights_bytes, off = 0;
        while (rem > 0) {
            size_t take = rem < CH ? rem : CH;
            if (lcas_pread_full(fd, stage, take, (uint64_t)data_start + off) != 0 ||
                s->cuMemcpyHtoD_v2(s->weights_buf + off, stage, take) != 0) {
                free(stage);
                goto fail;
            }
            off += take;
            rem -= take;
        }
        free(stage);
    }

    // Bind GPU weight pointers
#define LCAS_DEV(nm) ({ \
    const LCasDirEntry *_e = lcas_find_ent(dir, n_tensors, (nm)); \
    if (!_e || !(_e->flags & 1u) || _e->offset < data_start) { rc = EINVAL; goto fail; } \
    s->weights_buf + (_e->offset - (uint64_t)data_start); \
})
    {
        const int sidx[5] = { 0, 2, 3, 5, 6 };
        char key[64];
        for (int i = 0; i < 5; ++i) {
            int ci = sidx[i];
            lcas_fmt_key(key, sizeof(key), "sub.c", ci, ".w"); s->sub_w[ci] = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "sub.c", ci, ".b"); s->sub_b[ci] = LCAS_DEV(key);
        }
        s->sub_out_w = LCAS_DEV("sub.out.w");
        s->sub_out_b = LCAS_DEV("sub.out.b");

        for (int l = 0; l < LCAS_ENC_LAYERS; ++l) {
            LCasEncLayer *el = &s->enc[l];
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".n_ff1"); el->n_ff1 = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".n_sa"); el->n_sa = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".n_conv"); el->n_conv = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".n_ff2"); el->n_ff2 = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".ff1.gate"); el->ff1_gate = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".ff1.gate.b"); el->ff1_gate_b = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".ff1.up"); el->ff1_up = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".ff1.up.b"); el->ff1_up_b = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".ff1.down"); el->ff1_down = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".ff1.down.b"); el->ff1_down_b = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".sa.q"); el->sa_q = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".sa.k"); el->sa_k = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".sa.v"); el->sa_v = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".sa.o"); el->sa_o = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".sa.o.b"); el->sa_o_b = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".sa.qn"); el->sa_qn = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".sa.kn"); el->sa_kn = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".cv.pw1"); el->cv_pw1 = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".cv.pw1.b"); el->cv_pw1_b = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".cv.dw"); el->cv_dw = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".cv.dw.b"); el->cv_dw_b = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".cv.pw2"); el->cv_pw2 = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".cv.pw2.b"); el->cv_pw2_b = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".ff2.gate"); el->ff2_gate = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".ff2.gate.b"); el->ff2_gate_b = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".ff2.up"); el->ff2_up = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".ff2.up.b"); el->ff2_up_b = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".ff2.down"); el->ff2_down = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "enc.", l, ".ff2.down.b"); el->ff2_down_b = LCAS_DEV(key);
        }
        s->enc_final_norm = LCAS_DEV("enc.final_norm");
        s->dec_bridge = LCAS_DEV("dec.bridge");
        s->dec_embed = LCAS_DEV("dec.embed");
        s->dec_final_norm = LCAS_DEV("dec.final_norm");

        for (int l = 0; l < LCAS_DEC_LAYERS; ++l) {
            LCasDecLayer *dl = &s->dec[l];
            lcas_fmt_key(key, sizeof(key), "dec.", l, ".n_sa"); dl->n_sa = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "dec.", l, ".n_ca"); dl->n_ca = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "dec.", l, ".n_ffn"); dl->n_ffn = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "dec.", l, ".sa.q"); dl->sa_q = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "dec.", l, ".sa.k"); dl->sa_k = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "dec.", l, ".sa.v"); dl->sa_v = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "dec.", l, ".sa.o"); dl->sa_o = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "dec.", l, ".sa.qn"); dl->sa_qn = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "dec.", l, ".sa.kn"); dl->sa_kn = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "dec.", l, ".ca.q"); dl->ca_q = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "dec.", l, ".ca.k"); dl->ca_k = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "dec.", l, ".ca.v"); dl->ca_v = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "dec.", l, ".ca.o"); dl->ca_o = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "dec.", l, ".ca.qn"); dl->ca_qn = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "dec.", l, ".ca.kn"); dl->ca_kn = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "dec.", l, ".ffn.gate"); dl->ffn_gate = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "dec.", l, ".ffn.up"); dl->ffn_up = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "dec.", l, ".ffn.down"); dl->ffn_down = LCAS_DEV(key);
        }

        s->aln_ctc_w = LCAS_DEV("aln.ctc.w");
        s->aln_ctc_b = LCAS_DEV("aln.ctc.b");
        s->aln_enc_w = LCAS_DEV("aln.enc_proj.w");
        s->aln_enc_b = LCAS_DEV("aln.enc_proj.b");
        s->aln_sub = LCAS_DEV("aln.sub");
        s->aln_mel_w = LCAS_DEV("aln.mel_proj.w");
        s->aln_mel_b = LCAS_DEV("aln.mel_proj.b");
        for (int b = 0; b < 4; ++b) {
            lcas_fmt_key(key, sizeof(key), "aln.blk.", b, ".nw"); s->aln_nw[b] = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "aln.blk.", b, ".nb"); s->aln_nb[b] = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "aln.blk.", b, ".cw"); s->aln_cw[b] = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "aln.blk.", b, ".cb"); s->aln_cb[b] = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "aln.blk.", b, ".pw"); s->aln_pw[b] = LCAS_DEV(key);
            lcas_fmt_key(key, sizeof(key), "aln.blk.", b, ".pb"); s->aln_pb[b] = LCAS_DEV(key);
        }
        s->aln_out_w = LCAS_DEV("aln.out.w");
        s->aln_out_b = LCAS_DEV("aln.out.b");
    }
#undef LCAS_DEV

    // Read host frontend & tokenizer tables
#define LCAS_HOST_LOAD(nm, dst_ptr, expected_bytes) do { \
    const LCasDirEntry *_e = lcas_find_ent(dir, n_tensors, (nm)); \
    if (!_e || ((expected_bytes) > 0 && _e->bytes != (uint64_t)(expected_bytes))) { rc = EINVAL; goto fail; } \
    if (lcas_pread_full(fd, (dst_ptr), (size_t)_e->bytes, _e->offset) != 0 || \
        lcas_crc32((const uint8_t *)(dst_ptr), (size_t)_e->bytes) != _e->crc32) { rc = EINVAL; goto fail; } \
} while (0)
#define LCAS_HOST_ALLOC(nm, out_ptr, out_len) do { \
    const LCasDirEntry *_e = lcas_find_ent(dir, n_tensors, (nm)); \
    if (!_e || _e->bytes == 0) { rc = EINVAL; goto fail; } \
    void *_buf = malloc((size_t)_e->bytes + 1u); \
    if (!_buf) { rc = ENOMEM; goto fail; } \
    if (lcas_pread_full(fd, _buf, (size_t)_e->bytes, _e->offset) != 0 || \
        lcas_crc32((const uint8_t *)_buf, (size_t)_e->bytes) != _e->crc32) { free(_buf); rc = EINVAL; goto fail; } \
    ((uint8_t *)_buf)[_e->bytes] = 0; \
    *(void **)&(out_ptr) = _buf; \
    (out_len) = (size_t)_e->bytes; \
} while (0)

    LCAS_HOST_LOAD("aux.mel_filters", s->mel_filters, 128 * 257 * 4);
    LCAS_HOST_LOAD("aux.hann_win", s->hann_win, 400 * 4);
    {
        size_t dummy = 0;
        LCAS_HOST_ALLOC("tok.dec_offs", s->dec_offs, dummy);
        LCAS_HOST_ALLOC("tok.dec_bytes", s->dec_bytes, dummy);
        LCAS_HOST_ALLOC("tok.dec_special", s->dec_special, dummy);
        char *lang_txt = NULL;
        size_t lang_len = 0;
        LCAS_HOST_ALLOC("tok.lang_table", lang_txt, lang_len);
        (void)lang_len;
        char *p = lang_txt;
        while (*p && s->n_langs < 256) {
            char *nl = strchr(p, '\n');
            if (nl) *nl = '\0';
            char *col = strchr(p, ':');
            if (col) {
                *col = '\0';
                size_t cl = strlen(p);
                if (cl > 0 && cl < 8) {
                    int id_v = 0;
                    for (const char *q = col + 1; *q >= '0' && *q <= '9'; ++q) id_v = id_v * 10 + (*q - '0');
                    memcpy(s->langs[s->n_langs].code, p, cl + 1);
                    s->langs[s->n_langs].id = id_v;
                    s->n_langs++;
                }
            }
            if (!nl) break;
            p = nl + 1;
        }
        free(lang_txt);

        LCAS_HOST_ALLOC("tok.ctc_offs", s->ctc_offs, dummy);
        LCAS_HOST_ALLOC("tok.ctc_bytes", s->ctc_bytes, dummy);
        size_t mbytes = 0;
        LCAS_HOST_ALLOC("tok.ctc_merges", s->ctc_merges, mbytes);
        s->n_ctc_merges = (int)(mbytes / sizeof(LCasBpeMerge));
        (void)dummy;

        // Build O(1) open-addressed hash tables for CTC pieces and BPE merges
        for (int i = 0; i < 32768; ++i) s->ctc_piece_ht[i] = -1;
        for (int id = 0; id < LCAS_CTC_VOCAB; ++id) {
            uint32_t a = s->ctc_offs[id], b = s->ctc_offs[id + 1];
            if (b > a) {
                uint32_t h = 2166136261u;
                for (uint32_t k = a; k < b; ++k) { h ^= s->ctc_bytes[k]; h *= 16777619u; }
                uint32_t slot = h & 32767u;
                while (s->ctc_piece_ht[slot] >= 0) slot = (slot + 1u) & 32767u;
                s->ctc_piece_ht[slot] = id;
            }
        }
        for (int i = 0; i < 65536; ++i) { s->ctc_merge_hk[i] = ~0ull; s->ctc_merge_hr[i] = -1; s->ctc_merge_hm[i] = -1; }
        for (int r = 0; r < s->n_ctc_merges; ++r) {
            uint64_t key64 = ((uint64_t)s->ctc_merges[r].left << 32) | (uint64_t)s->ctc_merges[r].right;
            uint32_t slot = (uint32_t)((key64 * 11400714819323198485ull) >> 48) & 65535u;
            while (s->ctc_merge_hr[slot] >= 0 && s->ctc_merge_hk[slot] != key64) slot = (slot + 1u) & 65535u;
            if (s->ctc_merge_hr[slot] < 0) {
                s->ctc_merge_hk[slot] = key64;
                s->ctc_merge_hr[slot] = r;
                s->ctc_merge_hm[slot] = (int32_t)s->ctc_merges[r].merged;
            }
        }
    }
#undef LCAS_HOST_LOAD
#undef LCAS_HOST_ALLOC

    for (int k = 0; k < 256; ++k) {
        double ang = -2.0 * 3.14159265358979323846 * (double)k / 512.0;
        s->fft_cos[k] = (float)cos(ang);
        s->fft_sin[k] = (float)sin(ang);
    }
    for (int m = 0; m < 128; ++m) {
        const float *fb = s->mel_filters + (size_t)m * 257;
        int lo = 0, hi = -1;
        while (lo <= 256 && fb[lo] == 0.f) ++lo;
        for (int f = 256; f >= lo; --f) { if (fb[f] != 0.f) { hi = f; break; } }
        s->mel_f_lo[m] = lo;
        s->mel_f_hi[m] = hi;
    }

    // Allocate shared GPU scratch + KV cache (< 136 MiB total -> weights + scratch = 1.69 GiB < 1.8 GiB!)
    {
        uint64_t off = 0;
        uint64_t o_mel = off; off += lcas_align256((uint64_t)LCAS_MAX_MEL * 128ull * 4ull);
        // Subsampler c0 [256, 1800, 64] = 117.96 MB, c2/c3 [256, 900, 32] = 29.49 MB:
        // Reuse this 148 MB arena for encoder FFN/attention/alignment temporaries after subsampler finishes!
        uint64_t sub_need = lcas_align256(256ull * 1802ull * 64ull * 4ull) + lcas_align256(256ull * 902ull * 32ull * 4ull);
        uint64_t enc_tmp_need =
            lcas_align256((uint64_t)LCAS_MAX_ENC * 4096ull * 2ull) +      // d_x_bf16 (holds up to 4096 cols)
            lcas_align256((uint64_t)LCAS_MAX_ENC * LCAS_ENC_I * 4ull) +   // d_ff_gate (also holds ctc logits [456, 14965] = 27.3 MB!)
            27400000ull +
            lcas_align256((uint64_t)LCAS_MAX_ENC * LCAS_ENC_I * 4ull) +   // d_ff_up
            lcas_align256((uint64_t)LCAS_MAX_ENC * LCAS_ENC_I * 4ull) +   // d_ff_mid
            lcas_align256((uint64_t)LCAS_MAX_ENC * LCAS_ENC_H * 4ull) +   // d_q
            lcas_align256((uint64_t)LCAS_MAX_ENC * LCAS_ENC_H * 4ull) +   // d_k
            lcas_align256((uint64_t)LCAS_MAX_ENC * LCAS_ENC_H * 4ull) +   // d_v
            lcas_align256((uint64_t)LCAS_MAX_ENC * LCAS_ENC_H * 2ull);    // d_attn_bf16
        uint64_t arena_sz = sub_need > enc_tmp_need ? sub_need : enc_tmp_need;
        uint64_t o_arena = off; off += arena_sz;

        uint64_t o_enc_h = off;   off += lcas_align256((uint64_t)LCAS_MAX_ENC * LCAS_ENC_H * 4ull);
        uint64_t o_enc_h8 = off;  off += lcas_align256((uint64_t)LCAS_MAX_ENC * LCAS_ENC_H * 4ull);
        uint64_t o_enc_h24 = off; off += lcas_align256((uint64_t)LCAS_MAX_ENC * LCAS_ENC_H * 4ull);
        uint64_t o_enc_prj = off; off += lcas_align256((uint64_t)LCAS_MAX_ENC * LCAS_DEC_H * 4ull);

        uint64_t o_kv[LCAS_DEC_LAYERS][4];
        for (int l = 0; l < LCAS_DEC_LAYERS; ++l) {
            o_kv[l][0] = off; off += lcas_align256((uint64_t)LCAS_MAX_DEC * 512ull * 4ull);
            o_kv[l][1] = off; off += lcas_align256((uint64_t)LCAS_MAX_DEC * 512ull * 4ull);
            o_kv[l][2] = off; off += lcas_align256((uint64_t)LCAS_MAX_ENC * 1024ull * 4ull);
            o_kv[l][3] = off; off += lcas_align256((uint64_t)LCAS_MAX_ENC * 1024ull * 4ull);
        }
        uint64_t o_dec_h = off;    off += lcas_align256(32ull * LCAS_DEC_H * 4ull);
        uint64_t o_dec_xn = off;   off += lcas_align256(32ull * LCAS_DEC_H * 4ull);
        uint64_t o_dec_q = off;    off += lcas_align256(32ull * LCAS_DEC_H * 4ull);
        uint64_t o_dec_k = off;    off += lcas_align256(32ull * 512ull * 4ull);
        uint64_t o_dec_v = off;    off += lcas_align256(32ull * 512ull * 4ull);
        uint64_t o_dec_at = off;   off += lcas_align256(32ull * LCAS_DEC_H * 4ull);
        uint64_t o_dec_gt = off;   off += lcas_align256(32ull * LCAS_DEC_I * 4ull);
        uint64_t o_dec_up = off;   off += lcas_align256(32ull * LCAS_DEC_I * 4ull);
        uint64_t o_dec_md = off;   off += lcas_align256(32ull * LCAS_DEC_I * 4ull);
        uint64_t o_logits = off;   off += lcas_align256((uint64_t)LCAS_VOCAB * 4ull);
        uint64_t o_tok = off;      off += 256ull;
        uint64_t o_pos = off;      off += 256ull;
        uint64_t o_elen = off;     off += 256ull;

        s->scratch_bytes = (size_t)off;
        if (s->cuMemAlloc_v2(&s->scratch_buf, s->scratch_bytes) != 0) { rc = ENOMEM; goto fail; }
        s->cuMemsetD8_v2(s->scratch_buf, 0, s->scratch_bytes);

        CasDev base = s->scratch_buf;
        s->d_mel = base + o_mel;
        s->d_arena_a = base + o_arena;
        s->d_arena_b = s->d_arena_a + lcas_align256(256ull * 1802ull * 64ull * 4ull);

        uint64_t ao = o_arena;
        s->d_x_bf16 = base + ao;    ao += lcas_align256((uint64_t)LCAS_MAX_ENC * 4096ull * 2ull);
        s->d_ff_gate = base + ao;   ao += lcas_align256(28000000ull); // >= max(456*3840*4, 456*14965*4)
        s->d_ff_up = base + ao;     ao += lcas_align256((uint64_t)LCAS_MAX_ENC * LCAS_ENC_I * 4ull);
        s->d_ff_mid = base + ao;    ao += lcas_align256((uint64_t)LCAS_MAX_ENC * LCAS_ENC_I * 4ull);
        s->d_q = base + ao;         ao += lcas_align256((uint64_t)LCAS_MAX_ENC * LCAS_ENC_H * 4ull);
        s->d_k = base + ao;         ao += lcas_align256((uint64_t)LCAS_MAX_ENC * LCAS_ENC_H * 4ull);
        s->d_v = base + ao;         ao += lcas_align256((uint64_t)LCAS_MAX_ENC * LCAS_ENC_H * 4ull);
        s->d_attn_bf16 = base + ao;

        s->d_enc_h = base + o_enc_h;
        s->d_enc_h8 = base + o_enc_h8;
        s->d_enc_h24 = base + o_enc_h24;
        s->d_enc_proj = base + o_enc_prj;
        for (int l = 0; l < LCAS_DEC_LAYERS; ++l) {
            s->dec[l].kv_k = base + o_kv[l][0];
            s->dec[l].kv_v = base + o_kv[l][1];
            s->dec[l].cross_k = base + o_kv[l][2];
            s->dec[l].cross_v = base + o_kv[l][3];
        }
        s->d_dec_h = base + o_dec_h;
        s->d_dec_xn = base + o_dec_xn;
        s->d_dec_q = base + o_dec_q;
        s->d_dec_k = base + o_dec_k;
        s->d_dec_v = base + o_dec_v;
        s->d_dec_attn = base + o_dec_at;
        s->d_dec_gate = base + o_dec_gt;
        s->d_dec_up = base + o_dec_up;
        s->d_dec_mid = base + o_dec_md;
        s->d_logits = base + o_logits;
        s->d_tok_buf = base + o_tok;
        s->d_pos = base + o_pos;
        s->d_enc_len = base + o_elen;
    }

    // Capture device-resident CUDA Graphs (1-step for live SSE streaming, 8-step unrolled for non-streaming!)
    {
        void *graph = NULL;
        if (s->cuStreamBeginCapture_v2(s->stream, 0) == 0) {
            if (lcas_record_decode_step(s, s->stream, 0) == 0 &&
                s->cuStreamEndCapture(s->stream, &graph) == 0 && graph) {
                s->cuGraphInstantiateWithFlags(&s->dec_graph_exec, graph, 0);
                s->cuGraphDestroy(graph);
            } else {
                void *aborted = NULL;
                s->cuStreamEndCapture(s->stream, &aborted);
                if (aborted) s->cuGraphDestroy(aborted);
            }
        }
        void *graph8 = NULL;
        if (s->cuStreamBeginCapture_v2(s->stream, 0) == 0) {
            int ok8 = 1;
            for (int k = 0; k < 8; ++k) {
                if (lcas_record_decode_step(s, s->stream, s->d_tok_buf + 64ull + (uint64_t)(k * 4)) != 0) { ok8 = 0; break; }
            }
            if (ok8 && s->cuStreamEndCapture(s->stream, &graph8) == 0 && graph8) {
                s->cuGraphInstantiateWithFlags(&s->dec_graph8_exec, graph8, 0);
                s->cuGraphDestroy(graph8);
            } else {
                void *aborted = NULL;
                s->cuStreamEndCapture(s->stream, &aborted);
                if (aborted) s->cuGraphDestroy(aborted);
            }
        }
    }

    s->cuCtxPopCurrent_v2(&popped);
    free(dir);
    close(fd);
    return 0;

fail:
    s->cuCtxPopCurrent_v2(&popped);
    free(dir);
    close(fd);
    linfer_cohere_asr_close(s);
    return rc;
}

// ---------------- Audio Decode (WAV + pthread ffmpeg 16 kHz mono f32le fallback) ----------------

typedef struct {
    int fd;
    const uint8_t *data;
    size_t len;
} LCasPipeWriter;

static inline void *lcas_pipe_writer_fn(void *arg) {
    LCasPipeWriter *w = (LCasPipeWriter *)arg;
    size_t off = 0;
    while (off < w->len) {
        ssize_t n = write(w->fd, w->data + off, w->len - off);
        if (n > 0) off += (size_t)n;
        else if (n < 0 && errno == EINTR) continue;
        else break;
    }
    close(w->fd);
    return NULL;
}

static inline int lcas_decode_wav_16k(const uint8_t *buf, size_t len, float **out_pcm, int *out_n) {
    if (len < 44 || memcmp(buf, "RIFF", 4) != 0 || memcmp(buf + 8, "WAVE", 4) != 0) return EINVAL;
    uint16_t fmt_tag = 0, ch = 0, bits = 0;
    uint32_t sr = 0;
    const uint8_t *data_p = NULL;
    size_t data_len = 0;
    size_t off = 12;
    while (off + 8 <= len) {
        uint32_t cid = 0, csz = 0;
        memcpy(&cid, buf + off, 4);
        memcpy(&csz, buf + off + 4, 4);
        off += 8;
        if (off + csz > len) csz = (uint32_t)(len - off);
        if (memcmp(&cid, "fmt ", 4) == 0 && csz >= 16) {
            memcpy(&fmt_tag, buf + off, 2);
            memcpy(&ch, buf + off + 2, 2);
            memcpy(&sr, buf + off + 4, 4);
            memcpy(&bits, buf + off + 14, 2);
            if (fmt_tag == 0xFFFEu && csz >= 40) {
                memcpy(&fmt_tag, buf + off + 24, 2);
            }
        } else if (memcmp(&cid, "data", 4) == 0) {
            data_p = buf + off;
            data_len = csz;
            break;
        }
        off += (size_t)csz + (csz & 1u);
    }
    if (!data_p || ch < 1 || ch > 8 || sr < 4000 || sr > 192000) return EINVAL;
    if (!((fmt_tag == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32)) ||
          (fmt_tag == 3 && (bits == 32 || bits == 64)))) return EINVAL;

    size_t bytes_per_frame = (size_t)ch * (bits / 8u);
    size_t n_frames = data_len / bytes_per_frame;
    if (n_frames == 0) return EINVAL;

    float *mono = (float *)malloc(n_frames * sizeof(float));
    if (!mono) return ENOMEM;
    const float inv_ch = 1.f / (float)ch;
    for (size_t i = 0; i < n_frames; ++i) {
        const uint8_t *fp = data_p + i * bytes_per_frame;
        float sum = 0.f;
        for (uint16_t c = 0; c < ch; ++c) {
            const uint8_t *sp = fp + (size_t)c * (bits / 8u);
            float v = 0.f;
            if (fmt_tag == 1 && bits == 16) {
                int16_t s16; memcpy(&s16, sp, 2); v = (float)s16 * (1.f / 32768.f);
            } else if (fmt_tag == 1 && bits == 8) {
                v = ((float)sp[0] - 128.f) * (1.f / 128.f);
            } else if (fmt_tag == 1 && bits == 24) {
                int32_t s24 = (int32_t)((uint32_t)sp[0] | ((uint32_t)sp[1] << 8) | ((uint32_t)sp[2] << 16));
                if (s24 & 0x800000) s24 |= ~0xFFFFFF;
                v = (float)s24 * (1.f / 8388608.f);
            } else if (fmt_tag == 1 && bits == 32) {
                int32_t s32; memcpy(&s32, sp, 4); v = (float)((double)s32 * (1.0 / 2147483648.0));
            } else if (fmt_tag == 3 && bits == 32) {
                memcpy(&v, sp, 4);
            } else {
                double d64; memcpy(&d64, sp, 8); v = (float)d64;
            }
            sum += v;
        }
        mono[i] = sum * inv_ch;
    }

    if (sr == 16000u) {
        *out_pcm = mono;
        *out_n = (int)n_frames;
        return 0;
    }

    // Windowed-sinc resample to 16 kHz
    size_t out_len = (size_t)((double)n_frames * 16000.0 / (double)sr + 0.5);
    if (out_len == 0) { free(mono); return EINVAL; }
    float *res = (float *)malloc(out_len * sizeof(float));
    if (!res) { free(mono); return ENOMEM; }
    double ratio = (double)sr / 16000.0;
    double cutoff = ratio > 1.0 ? (1.0 / ratio) : 1.0;
    int taps = 16;
    for (size_t o = 0; o < out_len; ++o) {
        double center = (double)o * ratio;
        int c0 = (int)floor(center);
        double acc = 0.0, wsum = 0.0;
        for (int k = -taps; k <= taps; ++k) {
            int idx = c0 + k;
            if (idx < 0 || (size_t)idx >= n_frames) continue;
            double x = ((double)idx - center) * cutoff;
            double sinc = fabs(x) < 1e-9 ? 1.0 : sin(3.14159265358979323846 * x) / (3.14159265358979323846 * x);
            double u = ((double)idx - center) / (double)taps;
            double win = fabs(u) >= 1.0 ? 0.0 : (0.5 + 0.5 * cos(3.14159265358979323846 * u));
            double w = sinc * win;
            acc += (double)mono[idx] * w;
            wsum += w;
        }
        res[o] = wsum > 0.0 ? (float)(acc / wsum) : 0.f;
    }
    free(mono);
    *out_pcm = res;
    *out_n = (int)out_len;
    return 0;
}

static inline int lcas_decode_audio_16k(const uint8_t *buf, size_t len, float **out_pcm, int *out_n) {
    if (!buf || len < 16) return EINVAL;
    if (lcas_decode_wav_16k(buf, len, out_pcm, out_n) == 0) return 0;

    // Fallback to /usr/bin/ffmpeg -> 16 kHz mono f32le over pipe
    int in_p[2], out_p[2];
    if (pipe(in_p) != 0) return EIO;
    if (pipe(out_p) != 0) { close(in_p[0]); close(in_p[1]); return EIO; }
    pid_t pid = fork();
    if (pid < 0) {
        close(in_p[0]); close(in_p[1]); close(out_p[0]); close(out_p[1]);
        return EIO;
    }
    if (pid == 0) {
        dup2(in_p[0], STDIN_FILENO);
        dup2(out_p[1], STDOUT_FILENO);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) { dup2(devnull, STDERR_FILENO); close(devnull); }
        close(in_p[0]); close(in_p[1]); close(out_p[0]); close(out_p[1]);
        char *const argv[] = {
            (char *)"/usr/bin/ffmpeg", (char *)"-nostdin", (char *)"-v", (char *)"error",
            (char *)"-i", (char *)"pipe:0", (char *)"-ac", (char *)"1",
            (char *)"-ar", (char *)"16000", (char *)"-f", (char *)"f32le",
            (char *)"pipe:1", NULL
        };
        char *const envp[] = { (char *)"PATH=/usr/bin:/bin", NULL };
        execve("/usr/bin/ffmpeg", argv, envp);
        _exit(127);
    }
    close(in_p[0]);
    close(out_p[1]);
    LCasPipeWriter pw = { in_p[1], buf, len };
    pthread_t wth;
    int has_wth = (pthread_create(&wth, NULL, lcas_pipe_writer_fn, &pw) == 0);
    if (!has_wth) close(in_p[1]);

    size_t cap = 16000u * 30u * sizeof(float), got = 0;
    uint8_t *raw = (uint8_t *)malloc(cap);
    if (!raw) {
        close(out_p[0]);
        if (has_wth) pthread_join(wth, NULL);
        waitpid(pid, NULL, 0);
        return ENOMEM;
    }
    for (;;) {
        if (got == cap) {
            size_t ncap = cap * 2u;
            uint8_t *nb = (uint8_t *)realloc(raw, ncap);
            if (!nb) { free(raw); close(out_p[0]); if (has_wth) pthread_join(wth, NULL); waitpid(pid, NULL, 0); return ENOMEM; }
            raw = nb; cap = ncap;
        }
        ssize_t r = read(out_p[0], raw + got, cap - got);
        if (r > 0) got += (size_t)r;
        else if (r == 0) break;
        else if (errno == EINTR) continue;
        else break;
    }
    close(out_p[0]);
    if (has_wth) pthread_join(wth, NULL);
    int st = 0;
    waitpid(pid, &st, 0);
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0 || got < sizeof(float)) {
        free(raw);
        return EINVAL;
    }
    *out_pcm = (float *)raw;
    *out_n = (int)(got / sizeof(float));
    return 0;
}

// ---------------- 512-pt Radix-2 FFT + CohereAsrFeatureExtractor ----------------

static inline void lcas_fft512(const LinferCohereAsr *s, float re[512], float im[512]) {
    for (int i = 1, j = 0; i < 512; ++i) {
        int bit = 256;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= 512; len <<= 1) {
        int half = len >> 1, step = 512 / len;
        for (int i = 0; i < 512; i += len) {
            for (int j = 0; j < half; ++j) {
                int tw = j * step;
                float wr = s->fft_cos[tw], wi = s->fft_sin[tw];
                float ur = re[i + j], ui = im[i + j];
                float vr = re[i + j + half] * wr - im[i + j + half] * wi;
                float vi = re[i + j + half] * wi + im[i + j + half] * wr;
                re[i + j] = ur + vr;
                im[i + j] = ui + vi;
                re[i + j + half] = ur - vr;
                im[i + j + half] = ui - vi;
            }
        }
    }
}

static inline int lcas_extract_chunk_mel(
    const LinferCohereAsr *s, const float *pcm, int n_samples, float *out_mel, int *out_t_mel
) {
    int t_mel = n_samples / 160;
    if (t_mel < 1) return EINVAL;
    if (t_mel > LCAS_MAX_MEL) t_mel = LCAS_MAX_MEL;

    float *pre = (float *)malloc((size_t)n_samples * sizeof(float));
    if (!pre) return ENOMEM;
    pre[0] = pcm[0];
    for (int i = 1; i < n_samples; ++i) pre[i] = pcm[i] - 0.97f * pcm[i - 1];

    float re[512], im[512], pwr[257];
    for (int t = 0; t < t_mel; ++t) {
        memset(re, 0, sizeof(re));
        memset(im, 0, sizeof(im));
        int base = t * 160 - 200;
        for (int i = 0; i < 400; ++i) {
            int idx = base + i;
            if (idx >= 0 && idx < n_samples) re[56 + i] = s->hann_win[i] * pre[idx];
        }
        lcas_fft512(s, re, im);
        for (int f = 0; f <= 256; ++f) pwr[f] = re[f] * re[f] + im[f] * im[f];
        float *mrow = out_mel + (size_t)t * 128;
        for (int m = 0; m < 128; ++m) {
            const float *fb = s->mel_filters + (size_t)m * 257;
            int flo = s->mel_f_lo[m], fhi = s->mel_f_hi[m];
            float dot = 0.f;
            for (int f = flo; f <= fhi; ++f) dot += fb[f] * pwr[f];
            mrow[m] = logf(dot + 5.9604644775390625e-8f); // 2^-24
        }
    }
    free(pre);

    // Per-bin sample mean & Bessel (t_mel - 1) std normalization
    double denom_var = t_mel > 1 ? (double)(t_mel - 1) : 1.0;
    for (int m = 0; m < 128; ++m) {
        double sum = 0.0;
        for (int t = 0; t < t_mel; ++t) sum += (double)out_mel[(size_t)t * 128 + m];
        double mean = sum / (double)t_mel;
        double vsum = 0.0;
        for (int t = 0; t < t_mel; ++t) {
            double d = (double)out_mel[(size_t)t * 128 + m] - mean;
            vsum += d * d;
        }
        float inv_std = (float)(1.0 / (sqrt(vsum / denom_var) + 1e-5));
        float fmean = (float)mean;
        for (int t = 0; t < t_mel; ++t) {
            out_mel[(size_t)t * 128 + m] = (out_mel[(size_t)t * 128 + m] - fmean) * inv_std;
        }
    }
    *out_t_mel = t_mel;
    return 0;
}

// Energy-based split matching CohereAsrFeatureExtractor._split_audio_chunks_energy
static inline int lcas_split_chunks(const float *pcm, int total, int (*spans)[2], int max_spans) {
    const int fast_thresh = 30 * 16000; // (35 - 5) * 16000
    const int chunk_sz = 35 * 16000;
    const int ctx_sz = 5 * 16000;
    const int win_sz = 1600;
    if (total <= fast_thresh) {
        spans[0][0] = 0; spans[0][1] = total;
        return 1;
    }
    int n = 0, idx = 0;
    while (idx < total && n < max_spans) {
        if (idx + chunk_sz >= total) {
            spans[n][0] = idx; spans[n][1] = total; n++;
            break;
        }
        int s_start = idx + chunk_sz - ctx_sz;
        if (s_start < idx) s_start = idx;
        int s_end = idx + chunk_sz;
        if (s_end > total) s_end = total;
        int split = idx + chunk_sz;
        if (s_end - s_start > win_sz) {
            double min_e = 1e38;
            split = s_start;
            int upper = (s_end - s_start) - win_sz;
            for (int i = 0; i < upper; i += win_sz) {
                double sq = 0.0;
                const float *w = pcm + s_start + i;
                for (int k = 0; k < win_sz; ++k) sq += (double)w[k] * (double)w[k];
                double e = sqrt(sq / (double)win_sz);
                if (e < min_e) { min_e = e; split = s_start + i; }
            }
        } else {
            split = (s_start + s_end) / 2;
        }
        if (split <= idx) split = idx + 1;
        if (split > total) split = total;
        spans[n][0] = idx; spans[n][1] = split; n++;
        idx = split;
    }
    return n;
}

// ---------------- CTC + 10 ms Word-Boundary Alignment (Pure C) ----------------

static inline int lcas_is_cjk_cp(uint32_t cp) {
    return (cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0x3400u && cp <= 0x4DBFu) ||
           (cp >= 0x20000u && cp <= 0x2CEAFu) || (cp >= 0xF900u && cp <= 0xFAFFu) ||
           (cp >= 0x3040u && cp <= 0x30FFu) || (cp >= 0x31F0u && cp <= 0x31FFu) ||
           (cp >= 0xFF66u && cp <= 0xFF9Fu);
}

static inline uint32_t lcas_next_utf8(const char **p) {
    const uint8_t *u = (const uint8_t *)(*p);
    if (!u[0]) return 0;
    if (u[0] < 0x80u) { *p += 1; return u[0]; }
    if ((u[0] & 0xE0u) == 0xC0u && u[1]) { *p += 2; return ((uint32_t)(u[0] & 0x1Fu) << 6) | (u[1] & 0x3Fu); }
    if ((u[0] & 0xF0u) == 0xE0u && u[1] && u[2]) {
        *p += 3;
        return ((uint32_t)(u[0] & 0x0Fu) << 12) | ((uint32_t)(u[1] & 0x3Fu) << 6) | (u[2] & 0x3Fu);
    }
    if ((u[0] & 0xF8u) == 0xF0u && u[1] && u[2] && u[3]) {
        *p += 4;
        return ((uint32_t)(u[0] & 0x07u) << 18) | ((uint32_t)(u[1] & 0x3Fu) << 12) |
               ((uint32_t)(u[2] & 0x3Fu) << 6) | (u[3] & 0x3Fu);
    }
    *p += 1;
    return u[0];
}

static inline int lcas_ctc_find_piece(const LinferCohereAsr *s, const char *piece, size_t plen) {
    if (plen == 0) return -1;
    uint32_t h = 2166136261u;
    for (size_t k = 0; k < plen; ++k) { h ^= (uint8_t)piece[k]; h *= 16777619u; }
    uint32_t slot = h & 32767u;
    while (s->ctc_piece_ht[slot] >= 0) {
        int id = s->ctc_piece_ht[slot];
        uint32_t a = s->ctc_offs[id], b = s->ctc_offs[id + 1];
        if ((size_t)(b - a) == plen && memcmp(s->ctc_bytes + a, piece, plen) == 0) return id;
        slot = (slot + 1u) & 32767u;
    }
    return -1;
}

// Encode a single word into CTC label IDs (normalizes ASCII/Latin1 case + strips punctuation except decimal '.')
static inline int lcas_ctc_encode_word(const LinferCohereAsr *s, const char *word, int *out_ids, int max_ids) {
    char norm[256];
    size_t nlen = 0;
    // Prepend SentencePiece word-start '▁' (\xe2\x96\x81)
    norm[nlen++] = '\xe2'; norm[nlen++] = '\x96'; norm[nlen++] = '\x81';

    size_t wlen = strlen(word);
    for (size_t i = 0; i < wlen && nlen + 6 < sizeof(norm); ) {
        uint8_t c = (uint8_t)word[i];
        if (c < 0x80u) {
            if (c >= 'A' && c <= 'Z') { norm[nlen++] = (char)(c + 32); }
            else if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) { norm[nlen++] = (char)c; }
            else if (c == '.' && i > 0 && i + 1 < wlen &&
                     word[i - 1] >= '0' && word[i - 1] <= '9' &&
                     word[i + 1] >= '0' && word[i + 1] <= '9') {
                norm[nlen++] = '.';
            }
            i += 1;
        } else {
            const char *cur = word + i, *nxt = cur;
            uint32_t cp = lcas_next_utf8(&nxt);
            size_t clen = (size_t)(nxt - cur);
            // Drop common Unicode punctuation ranges (General/Arabic/CJK quotes & punctuation)
            int is_punct = (cp >= 0x2000u && cp <= 0x206Fu) || (cp >= 0x3000u && cp <= 0x303Fu) ||
                           (cp == 0x00ABu || cp == 0x00BBu || cp == 0x060Cu || cp == 0x061Bu || cp == 0x061Fu ||
                            cp == 0xFF01u || cp == 0xFF0Cu || cp == 0xFF0Eu || cp == 0xFF1Au || cp == 0xFF1Bu || cp == 0xFF1Fu);
            if (!is_punct) {
                if (cp >= 0x00C0u && cp <= 0x00DEu && cp != 0x00D7u) {
                    cp += 32u;
                    norm[nlen++] = (char)(0xC0u | (cp >> 6));
                    norm[nlen++] = (char)(0x80u | (cp & 0x3Fu));
                } else {
                    memcpy(norm + nlen, cur, clen);
                    nlen += clen;
                }
            }
            i += clen;
        }
    }
    if (nlen <= 3) return 0; // punctuation-only word

    // Fast path: whole normalized word is a single CTC vocab piece!
    int whole = lcas_ctc_find_piece(s, norm, nlen);
    if (whole >= 0 && whole != LCAS_CTC_BLANK) {
        out_ids[0] = whole;
        return 1;
    }

    // Initial UTF-8 codepoint pieces -> BPE merges
    int seq[128], nseq = 0;
    for (size_t i = 0; i < nlen && nseq < 120; ) {
        const char *cur = norm + i, *nxt = cur;
        (void)lcas_next_utf8(&nxt);
        size_t clen = (size_t)(nxt - cur);
        int pid = lcas_ctc_find_piece(s, cur, clen);
        if (pid >= 0) {
            seq[nseq++] = pid;
        } else {
            for (size_t b = 0; b < clen && nseq < 120; ++b) {
                const char hex[] = "0123456789ABCDEF";
                uint8_t bv = (uint8_t)cur[b];
                char bf[7] = { '<', '0', 'x', hex[bv >> 4], hex[bv & 15], '>', '\0' };
                int bid = lcas_ctc_find_piece(s, bf, 6);
                if (bid >= 0) seq[nseq++] = bid;
            }
        }
        i += clen;
    }

    while (nseq > 1) {
        int best_rank = s->n_ctc_merges, best_pos = -1, best_merged = -1;
        for (int pos = 0; pos + 1 < nseq; ++pos) {
            uint64_t key64 = ((uint64_t)(uint32_t)seq[pos] << 32) | (uint64_t)(uint32_t)seq[pos + 1];
            uint32_t slot = (uint32_t)((key64 * 11400714819323198485ull) >> 48) & 65535u;
            while (s->ctc_merge_hr[slot] >= 0) {
                if (s->ctc_merge_hk[slot] == key64) {
                    if (s->ctc_merge_hr[slot] < best_rank) {
                        best_rank = s->ctc_merge_hr[slot];
                        best_pos = pos;
                        best_merged = s->ctc_merge_hm[slot];
                    }
                    break;
                }
                slot = (slot + 1u) & 65535u;
            }
        }
        if (best_pos < 0) break;
        seq[best_pos] = best_merged;
        for (int k = best_pos + 1; k + 1 < nseq; ++k) seq[k] = seq[k + 1];
        nseq--;
    }

    int out_n = 0;
    for (int i = 0; i < nseq && out_n < max_ids; ++i) {
        if (seq[i] != LCAS_CTC_BLANK && seq[i] > 0) out_ids[out_n++] = seq[i];
    }
    return out_n;
}

static inline void lcas_align_chunk_words(
    const LinferCohereAsr *s,
    const char *chunk_text,
    int no_space,
    const float *ctc_logits, // [T_enc, 14965]
    int t_enc,
    const float *wb_logits,  // [T_mel, 2]
    int t_mel,
    float chunk_offset_s,
    LinferAsrWord **io_words,
    int *io_n_words,
    int *io_cap_words
) {
    if (!chunk_text || !chunk_text[0] || t_enc < 1 || t_mel < 1) return;

    // 1. Split words and encode CTC labels
    char **w_strs = NULL;
    int (*w_lbls)[16] = NULL;
    int *w_nlbls = NULL;
    int nw = 0, wcap = 64;
    w_strs = (char **)calloc((size_t)wcap, sizeof(char *));
    w_lbls = (int (*)[16])calloc((size_t)wcap, sizeof(*w_lbls));
    w_nlbls = (int *)calloc((size_t)wcap, sizeof(int));
    if (!w_strs || !w_lbls || !w_nlbls) { free(w_strs); free(w_lbls); free(w_nlbls); return; }

    const char *p = chunk_text;
    while (*p) {
        while (*p == ' ') ++p;
        if (!*p) break;
        const char *start = p;
        if (no_space) {
            (void)lcas_next_utf8(&p);
        } else {
            while (*p && *p != ' ') ++p;
        }
        size_t wl = (size_t)(p - start);
        if (wl == 0) continue;
        if (nw == wcap) {
            wcap *= 2;
            w_strs = (char **)realloc(w_strs, (size_t)wcap * sizeof(char *));
            w_lbls = (int (*)[16])realloc(w_lbls, (size_t)wcap * sizeof(*w_lbls));
            w_nlbls = (int *)realloc(w_nlbls, (size_t)wcap * sizeof(int));
        }
        char *ws = (char *)malloc(wl + 1);
        memcpy(ws, start, wl); ws[wl] = '\0';
        int nl = lcas_ctc_encode_word(s, ws, w_lbls[nw], 16);
        if (nl > 0) {
            w_strs[nw] = ws;
            w_nlbls[nw] = nl;
            nw++;
        } else {
            free(ws);
        }
    }

    int total_lbls = 0;
    for (int i = 0; i < nw; ++i) total_lbls += w_nlbls[i];
    if (nw == 0 || total_lbls == 0) {
        for (int i = 0; i < nw; ++i) free(w_strs[i]);
        free(w_strs); free(w_lbls); free(w_nlbls);
        return;
    }

    int *labels = (int *)malloc((size_t)total_lbls * sizeof(int));
    int li = 0, repeats = 0;
    for (int i = 0; i < nw; ++i) {
        for (int k = 0; k < w_nlbls[i]; ++k) {
            labels[li] = w_lbls[i][k];
            if (li > 0 && labels[li] == labels[li - 1]) repeats++;
            li++;
        }
    }

    int split = (t_enc >= total_lbls + repeats) ? 1 : ((t_enc * 2 >= total_lbls + repeats) ? 2 : 0);
    if (split == 0) {
        free(labels);
        for (int i = 0; i < nw; ++i) free(w_strs[i]);
        free(w_strs); free(w_lbls); free(w_nlbls);
        return;
    }

    // 2. Compute log_softmax only for needed classes + blank -> exact CTC Viterbi forced_align
    int T = t_enc * split;
    int S = 2 * total_lbls + 1; // interleaved [blank, l_0, blank, l_1, ..., blank]
    double *dp = (double *)malloc((size_t)T * (size_t)S * sizeof(double));
    int *bp = (int *)calloc((size_t)T * (size_t)S, sizeof(int));
    float *lse = (float *)malloc((size_t)t_enc * sizeof(float));
    for (int te = 0; te < t_enc; ++te) {
        const float *row = ctc_logits + (size_t)te * LCAS_CTC_VOCAB;
        float mx = row[0];
        for (int v = 1; v < LCAS_CTC_VOCAB; ++v) if (row[v] > mx) mx = row[v];
        double sum = 0.0;
        for (int v = 0; v < LCAS_CTC_VOCAB; ++v) sum += exp((double)(row[v] - mx));
        lse[te] = mx + (float)log(sum);
    }

    const double NEG_INF = -1e30;
    for (int i = 0; i < T * S; ++i) dp[i] = NEG_INF;
    {
        const float *r0 = ctc_logits;
        dp[0] = (double)(r0[LCAS_CTC_BLANK] - lse[0]);
        dp[1] = (double)(r0[labels[0]] - lse[0]);
    }
    for (int t = 1; t < T; ++t) {
        int te = t / split;
        const float *row = ctc_logits + (size_t)te * LCAS_CTC_VOCAB;
        float z = lse[te];
        for (int st = 0; st < S; ++st) {
            int cls = (st & 1) ? labels[st >> 1] : LCAS_CTC_BLANK;
            double emit = (double)(row[cls] - z);
            double best = dp[(size_t)(t - 1) * S + st];
            int best_prev = st;
            if (st > 0 && dp[(size_t)(t - 1) * S + (st - 1)] > best) {
                best = dp[(size_t)(t - 1) * S + (st - 1)];
                best_prev = st - 1;
            }
            if ((st & 1) && st >= 2 && labels[st >> 1] != labels[(st >> 1) - 1]) {
                if (dp[(size_t)(t - 1) * S + (st - 2)] > best) {
                    best = dp[(size_t)(t - 1) * S + (st - 2)];
                    best_prev = st - 2;
                }
            }
            if (best > NEG_INF * 0.5) {
                dp[(size_t)t * S + st] = best + emit;
                bp[(size_t)t * S + st] = best_prev;
            }
        }
    }

    int cur_st = (dp[(size_t)(T - 1) * S + (S - 1)] >= dp[(size_t)(T - 1) * S + (S - 2)]) ? (S - 1) : (S - 2);
    int *st_path = (int *)malloc((size_t)T * sizeof(int));
    for (int t = T - 1; t >= 0; --t) {
        st_path[t] = cur_st;
        cur_st = bp[(size_t)t * S + cur_st];
    }

    int step = 8 / split;
    int (*lbl_spans)[2] = (int (*)[2])calloc((size_t)total_lbls, sizeof(*lbl_spans));
    for (int l = 0; l < total_lbls; ++l) { lbl_spans[l][0] = -1; lbl_spans[l][1] = -1; }
    for (int t = 0; t < T; ++t) {
        if (st_path[t] & 1) {
            int l = st_path[t] >> 1;
            if (lbl_spans[l][0] < 0) lbl_spans[l][0] = t * step;
            lbl_spans[l][1] = (t + 1) * step;
        }
    }
    free(dp); free(bp); free(lse); free(st_path); free(labels);

    int (*word_anchors)[2] = (int (*)[2])malloc((size_t)nw * sizeof(*word_anchors));
    int loff = 0;
    for (int w = 0; w < nw; ++w) {
        int s0 = lbl_spans[loff][0];
        int e0 = lbl_spans[loff + w_nlbls[w] - 1][1];
        if (s0 < 0) s0 = 0;
        if (e0 <= s0) e0 = s0 + step;
        word_anchors[w][0] = s0;
        word_anchors[w][1] = e0;
        loff += w_nlbls[w];
    }
    free(lbl_spans);

    // 3. Exact _place_word_boundaries DP (window=48, penalty=0.05, min_duration=6 on logsigmoid(wb_logits))
    int n_pos = t_mel + 1;
    double *start_sc = (double *)malloc((size_t)n_pos * sizeof(double));
    double *end_sc = (double *)malloc((size_t)n_pos * sizeof(double));
    for (int t = 0; t < t_mel; ++t) {
        double a = (double)wb_logits[2 * t], b = (double)wb_logits[2 * t + 1];
        start_sc[t] = a >= 0.0 ? -log1p(exp(-a)) : (a - log1p(exp(a)));
        end_sc[t]   = b >= 0.0 ? -log1p(exp(-b)) : (b - log1p(exp(b)));
    }
    start_sc[t_mel] = start_sc[t_mel - 1];
    end_sc[t_mel]   = end_sc[t_mel - 1];

    const int WIN = 48, MIN_DUR = 6;
    const double PEN = 0.05, UNR = -1e18;
    int nbnd = 2 * nw;
    int *b_low = (int *)malloc((size_t)nbnd * sizeof(int));
    int *b_len = (int *)malloc((size_t)nbnd * sizeof(int));
    int **b_back = (int **)calloc((size_t)nbnd, sizeof(int *));
    double *prev_vals = NULL, *prev_best = NULL;
    int *prev_bidx = NULL, prev_start = 0, prev_len = 0;
    int dp_ok = 1;

    for (int b = 0; b < nbnd; ++b) {
        int anchor = word_anchors[b >> 1][b & 1];
        int low = anchor - WIN < 0 ? 0 : anchor - WIN;
        int high = anchor + WIN > n_pos - 1 ? n_pos - 1 : anchor + WIN;
        if (low > high) { dp_ok = 0; break; }
        int len = high - low + 1;
        b_low[b] = low; b_len[b] = len;
        double *vals = (double *)malloc((size_t)len * sizeof(double));
        const double *sc_arr = (b & 1) ? end_sc : start_sc;
        if (b == 0) {
            for (int i = 0; i < len; ++i) vals[i] = sc_arr[low + i] - PEN * fabs((double)(low + i - anchor));
        } else {
            int gap = (b & 1) ? MIN_DUR : 0;
            b_back[b] = (int *)calloc((size_t)len, sizeof(int));
            for (int i = 0; i < len; ++i) {
                int pos = low + i;
                double sc = sc_arr[pos] - PEN * fabs((double)(pos - anchor));
                int latest = (pos - gap < prev_start + prev_len - 1 ? pos - gap : prev_start + prev_len - 1) - prev_start;
                if (latest >= 0 && prev_best[latest] > UNR * 0.5) {
                    vals[i] = sc + prev_best[latest];
                    b_back[b][i] = prev_bidx[latest];
                } else {
                    vals[i] = UNR;
                    b_back[b][i] = 0;
                }
            }
        }
        double vmax = UNR;
        for (int i = 0; i < len; ++i) if (vals[i] > vmax) vmax = vals[i];
        if (vmax < UNR * 0.5) { free(vals); dp_ok = 0; break; }

        free(prev_vals); free(prev_best); free(prev_bidx);
        prev_vals = vals;
        prev_best = (double *)malloc((size_t)len * sizeof(double));
        prev_bidx = (int *)malloc((size_t)len * sizeof(int));
        double run = UNR; int ridx = 0;
        for (int i = 0; i < len; ++i) {
            if (vals[i] >= run) { run = vals[i]; ridx = i; }
            prev_best[i] = run;
            prev_bidx[i] = ridx;
        }
        prev_start = low; prev_len = len;
    }

    if (dp_ok && prev_vals) {
        int best_i = 0;
        for (int i = 1; i < prev_len; ++i) if (prev_vals[i] > prev_vals[best_i]) best_i = i;
        int *path = (int *)malloc((size_t)nbnd * sizeof(int));
        int pos = prev_start + best_i;
        path[nbnd - 1] = pos;
        int w_start = prev_start;
        for (int b = nbnd - 1; b > 0; --b) {
            pos = b_low[b - 1] + b_back[b][pos - w_start];
            w_start = b_low[b - 1];
            path[b - 1] = pos;
        }
        for (int w = 0; w < nw; ++w) {
            word_anchors[w][0] = path[2 * w];
            word_anchors[w][1] = path[2 * w + 1];
        }
        free(path);
    } else {
        for (int w = 0; w < nw; ++w) {
            if (word_anchors[w][1] > t_mel) word_anchors[w][1] = t_mel;
        }
    }

    free(prev_vals); free(prev_best); free(prev_bidx);
    for (int b = 0; b < nbnd; ++b) free(b_back[b]);
    free(b_back); free(b_low); free(b_len); free(start_sc); free(end_sc);

    // Append timed words (rounded to 10 ms = 0.01 s frames)
    for (int w = 0; w < nw; ++w) {
        if (*io_n_words == *io_cap_words) {
            int ncap = *io_cap_words ? (*io_cap_words * 2) : 64;
            *io_words = (LinferAsrWord *)realloc(*io_words, (size_t)ncap * sizeof(LinferAsrWord));
            *io_cap_words = ncap;
        }
        LinferAsrWord *dst = &(*io_words)[(*io_n_words)++];
        dst->word = w_strs[w];
        dst->start_s = roundf((chunk_offset_s + (float)word_anchors[w][0] * 0.01f) * 100.f) * 0.01f;
        dst->end_s   = roundf((chunk_offset_s + (float)word_anchors[w][1] * 0.01f) * 100.f) * 0.01f;
    }
    free(word_anchors);
    free(w_strs); free(w_lbls); free(w_nlbls);
}

// ---------------- End-to-End GPU Transcription ----------------

static inline int lcas_lookup_lang(const LinferCohereAsr *s, const char *lang, char out_norm[8]) {
    out_norm[0] = '\0';
    if (!lang || !lang[0]) return 21; // <|unklang|>
    char low[8];
    size_t i = 0;
    while (lang[i] && lang[i] != '-' && lang[i] != '_' && i < 7) {
        char c = lang[i];
        if (c >= 'A' && c <= 'Z') c = (char)(c + 32);
        low[i++] = c;
    }
    low[i] = '\0';
    if (i == 0 || strcmp(low, "auto") == 0) return 21;
    for (int k = 0; k < s->n_langs; ++k) {
        if (strcmp(s->langs[k].code, low) == 0) {
            memcpy(out_norm, low, i + 1);
            return s->langs[k].id;
        }
    }
    return -1;
}

static inline int linfer_cohere_asr_transcribe(
    LinferCohereAsr *s,
    const uint8_t *audio_bytes,
    size_t audio_len,
    const char *req_lang,
    int clean_mode,
    int want_words,
    LinferAsrPieceFn on_piece,
    void *piece_user,
    LinferAsrResult *out_res
) {
    memset(out_res, 0, sizeof(*out_res));
    if (!s || !s->ctx) return EINVAL;

    char norm_lang[8];
    int lang_id = lcas_lookup_lang(s, req_lang, norm_lang);
    if (lang_id < 0) return EINVAL;
    out_res->lang_was_auto = (lang_id == 21);
    if (!out_res->lang_was_auto) memcpy(out_res->detected_lang, norm_lang, sizeof(norm_lang));

    float *pcm = NULL;
    int n_samples = 0;
    int rc = lcas_decode_audio_16k(audio_bytes, audio_len, &pcm, &n_samples);
    if (rc != 0) return rc;
    out_res->duration_s = (float)n_samples / 16000.0f;

    int spans[256][2];
    int n_chunks = lcas_split_chunks(pcm, n_samples, spans, 256);

    float *mel_host = (float *)malloc((size_t)LCAS_MAX_MEL * 128u * sizeof(float));
    if (!mel_host) { free(pcm); return ENOMEM; }

    pthread_mutex_lock(&s->mu);
    void *popped = NULL;
    if (s->cuCtxPushCurrent_v2(s->ctx) != 0) {
        pthread_mutex_unlock(&s->mu);
        free(mel_host); free(pcm);
        return EIO;
    }

    size_t txt_cap = 1024, txt_len = 0;
    char *full_txt = (char *)malloc(txt_cap);
    full_txt[0] = '\0';
    int w_cap = 0;
    float chunk_offset_s = 0.f;
    void *st = s->stream;
    CasDev null_dev = 0;
    float eps = 2.44140625e-10f;

    for (int ci = 0; ci < n_chunks; ++ci) {
        int c_samples = spans[ci][1] - spans[ci][0];
        int t_mel = 0;
        if (lcas_extract_chunk_mel(s, pcm + spans[ci][0], c_samples, mel_host, &t_mel) != 0) continue;

        if (s->cuMemcpyHtoDAsync_v2(s->d_mel, mel_host, (size_t)t_mel * 128u * 4u, st) != 0) { rc = EIO; goto done; }

        // 1. Subsampler Conv2d (8x -> [T_enc, 1280])
        int L1 = (t_mel - 1) / 2 + 1, F1 = 64;
        int L2 = (L1 - 1) / 2 + 1, F2 = 32;
        int T_enc = (L2 - 1) / 2 + 1, F3 = 16;
        int C256 = 256, zero = 0, one = 1, w128 = 128;

        {
            void *p0[] = { &s->d_mel, &s->sub_w[0], &s->sub_b[0], &s->d_arena_a, &t_mel, &w128, &L1, &F1, &C256, &zero, &one };
            s->cuLaunchKernel(s->k_sub_conv3x3, (C256 * L1 * F1 + 255) / 256, 1, 1, 256, 1, 1, 0, st, p0, NULL);

            void *p2[] = { &s->d_arena_a, &s->sub_w[2], &s->sub_b[2], &s->d_arena_b, &L1, &F1, &L2, &F2, &C256, &one, &zero };
            s->cuLaunchKernel(s->k_sub_conv3x3, (C256 * L2 * F2 + 255) / 256, 1, 1, 256, 1, 1, 0, st, p2, NULL);

            void *p3[] = { &s->d_arena_b, &s->sub_w[3], &s->sub_b[3], &s->d_arena_a, &null_dev, &L2, &F2, &C256 };
            s->cuLaunchKernel(s->k_sub_pw1x1, L2 * F2, 1, 1, 256, 1, 1, 0, st, p3, NULL);

            void *p5[] = { &s->d_arena_a, &s->sub_w[5], &s->sub_b[5], &s->d_arena_b, &L2, &F2, &T_enc, &F3, &C256, &one, &zero };
            s->cuLaunchKernel(s->k_sub_conv3x3, (C256 * T_enc * F3 + 255) / 256, 1, 1, 256, 1, 1, 0, st, p5, NULL);

            // Note: wait to write flat_bf16 into d_x_bf16 until d_arena_b is read! d_x_bf16 is at start of d_arena_a, non-overlapping with d_arena_b!
            void *p6[] = { &s->d_arena_b, &s->sub_w[6], &s->sub_b[6], &null_dev, &s->d_x_bf16, &T_enc, &F3, &C256 };
            s->cuLaunchKernel(s->k_sub_pw1x1, T_enc * F3, 1, 1, 256, 1, 1, 0, st, p6, NULL);

            int H_enc = LCAS_ENC_H, K4096 = 4096;
            void *po[] = { &s->d_x_bf16, &s->sub_out_w, &s->sub_out_b, &s->d_enc_h, &null_dev, &T_enc, &H_enc, &K4096, &zero };
            s->cuLaunchKernel(s->k_gemm_bf16, (H_enc + 63) / 64, (T_enc + 31) / 32, 1, 128, 1, 1, 0, st, po, NULL);
        }

        // 2. 48-Layer Macaron FastConformer Encoder
        int H_enc = LCAS_ENC_H, I_enc = LCAS_ENC_I, H2_enc = 2 * LCAS_ENC_H;
        int nq8 = 8, hd160 = 160;
        float half_res = 0.5f, full_res = 1.0f;
        int gm32 = (T_enc + 31) / 32;
        int gm64 = (T_enc + 63) / 64;

        for (int l = 0; l < LCAS_ENC_LAYERS; ++l) {
            LCasEncLayer *el = &s->enc[l];
            // 2a. 0.5 * FFN1
            void *pn1[] = { &s->d_enc_h, &el->n_ff1, &null_dev, &s->d_x_bf16, &H_enc, &eps };
            s->cuLaunchKernel(s->k_rmsnorm, T_enc, 1, 1, 256, 1, 1, 0, st, pn1, NULL);

            void *pg1[] = { &s->d_x_bf16, &el->ff1_gate, &el->ff1_gate_b, &s->d_ff_gate, &T_enc, &I_enc, &H_enc, &zero, &full_res };
            void *pu1[] = { &s->d_x_bf16, &el->ff1_up, &el->ff1_up_b, &s->d_ff_up, &T_enc, &I_enc, &H_enc, &zero, &full_res };
            s->cuLaunchKernel(s->k_gemm_nvfp4, (I_enc + 63) / 64, gm64, 1, 128, 1, 1, 0, st, pg1, NULL);
            s->cuLaunchKernel(s->k_gemm_nvfp4, (I_enc + 63) / 64, gm64, 1, 128, 1, 1, 0, st, pu1, NULL);

            int n_mid = T_enc * I_enc;
            void *psw1[] = { &s->d_ff_gate, &s->d_ff_up, &s->d_ff_mid, &null_dev, &n_mid };
            s->cuLaunchKernel(s->k_swiglu, (n_mid + 255) / 256, 1, 1, 256, 1, 1, 0, st, psw1, NULL);

            void *pfw1[] = { &s->d_ff_mid, &null_dev, &s->d_x_bf16, &I_enc };
            s->cuLaunchKernel(s->k_fwht64, (I_enc + 63) / 64, T_enc, 1, 64, 1, 1, 0, st, pfw1, NULL);

            void *pd1[] = { &s->d_x_bf16, &el->ff1_down, &el->ff1_down_b, &s->d_enc_h, &T_enc, &H_enc, &I_enc, &one, &half_res };
            s->cuLaunchKernel(s->k_gemm_nvfp4, (H_enc + 63) / 64, gm64, 1, 128, 1, 1, 0, st, pd1, NULL);

            // 2b. Bidirectional Self-Attention with QK-RMSNorm + 1D RoPE
            void *pnsa[] = { &s->d_enc_h, &el->n_sa, &null_dev, &s->d_x_bf16, &H_enc, &eps };
            s->cuLaunchKernel(s->k_rmsnorm, T_enc, 1, 1, 256, 1, 1, 0, st, pnsa, NULL);

            void *psq[] = { &s->d_x_bf16, &el->sa_q, &null_dev, &s->d_q, &T_enc, &H_enc, &H_enc, &zero, &full_res };
            void *psk[] = { &s->d_x_bf16, &el->sa_k, &null_dev, &s->d_k, &T_enc, &H_enc, &H_enc, &zero, &full_res };
            void *psv[] = { &s->d_x_bf16, &el->sa_v, &null_dev, &s->d_v, &T_enc, &H_enc, &H_enc, &zero, &full_res };
            s->cuLaunchKernel(s->k_gemm_nvfp4, (H_enc + 63) / 64, gm64, 1, 128, 1, 1, 0, st, psq, NULL);
            s->cuLaunchKernel(s->k_gemm_nvfp4, (H_enc + 63) / 64, gm64, 1, 128, 1, 1, 0, st, psk, NULL);
            s->cuLaunchKernel(s->k_gemm_nvfp4, (H_enc + 63) / 64, gm64, 1, 128, 1, 1, 0, st, psv, NULL);

            void *pqn[] = { &s->d_q, &el->sa_qn, &nq8, &hd160, &one, &zero, &eps };
            void *pkn[] = { &s->d_k, &el->sa_kn, &nq8, &hd160, &one, &zero, &eps };
            s->cuLaunchKernel(s->k_qknorm_rope, T_enc, nq8, 1, 160, 1, 1, 0, st, pqn, NULL);
            s->cuLaunchKernel(s->k_qknorm_rope, T_enc, nq8, 1, 160, 1, 1, 0, st, pkn, NULL);

            void *pfa[] = { &s->d_q, &s->d_k, &s->d_v, &s->d_attn_bf16, &T_enc, &T_enc, &nq8, &nq8, &hd160, &zero };
            s->cuLaunchKernel(s->k_flash_attn, (T_enc + 7) / 8, nq8, 1, 256, 1, 1, 0, st, pfa, NULL);

            void *pso[] = { &s->d_attn_bf16, &el->sa_o, &el->sa_o_b, &s->d_enc_h, &T_enc, &H_enc, &H_enc, &one, &full_res };
            s->cuLaunchKernel(s->k_gemm_nvfp4, (H_enc + 63) / 64, gm64, 1, 128, 1, 1, 0, st, pso, NULL);

            // 2c. Conformer Conv1d module (H_64 nvfp4Tile pw1 -> GLU -> folded DepthwiseConv9 + SiLU -> H_64 nvfp4Tile pw2)
            void *pncv[] = { &s->d_enc_h, &el->n_conv, &s->d_k, &null_dev, &H_enc, &eps };
            s->cuLaunchKernel(s->k_rmsnorm, T_enc, 1, 1, 256, 1, 1, 0, st, pncv, NULL);

            void *pfwc1[] = { &s->d_k, &null_dev, &s->d_x_bf16, &H_enc };
            s->cuLaunchKernel(s->k_fwht64, (H_enc + 63) / 64, T_enc, 1, 64, 1, 1, 0, st, pfwc1, NULL);

            void *ppw1[] = { &s->d_x_bf16, &el->cv_pw1, &el->cv_pw1_b, &s->d_ff_gate, &T_enc, &H2_enc, &H_enc, &zero, &full_res };
            s->cuLaunchKernel(s->k_gemm_nvfp4, (H2_enc + 63) / 64, gm64, 1, 128, 1, 1, 0, st, ppw1, NULL);

            int n_th = T_enc * H_enc;
            void *pglu[] = { &s->d_ff_gate, &s->d_q, &T_enc, &H_enc };
            s->cuLaunchKernel(s->k_glu, (n_th + 255) / 256, 1, 1, 256, 1, 1, 0, st, pglu, NULL);

            void *pdw[] = { &s->d_q, &el->cv_dw, &el->cv_dw_b, &s->d_k, &null_dev, &T_enc, &H_enc };
            s->cuLaunchKernel(s->k_dwconv9, (n_th + 255) / 256, 1, 1, 256, 1, 1, 0, st, pdw, NULL);

            void *pfwc2[] = { &s->d_k, &null_dev, &s->d_x_bf16, &H_enc };
            s->cuLaunchKernel(s->k_fwht64, (H_enc + 63) / 64, T_enc, 1, 64, 1, 1, 0, st, pfwc2, NULL);

            void *ppw2[] = { &s->d_x_bf16, &el->cv_pw2, &el->cv_pw2_b, &s->d_enc_h, &T_enc, &H_enc, &H_enc, &one, &full_res };
            s->cuLaunchKernel(s->k_gemm_nvfp4, (H_enc + 63) / 64, gm64, 1, 128, 1, 1, 0, st, ppw2, NULL);

            // 2d. 0.5 * FFN2
            void *pn2[] = { &s->d_enc_h, &el->n_ff2, &null_dev, &s->d_x_bf16, &H_enc, &eps };
            s->cuLaunchKernel(s->k_rmsnorm, T_enc, 1, 1, 256, 1, 1, 0, st, pn2, NULL);

            void *pg2[] = { &s->d_x_bf16, &el->ff2_gate, &el->ff2_gate_b, &s->d_ff_gate, &T_enc, &I_enc, &H_enc, &zero, &full_res };
            void *pu2[] = { &s->d_x_bf16, &el->ff2_up, &el->ff2_up_b, &s->d_ff_up, &T_enc, &I_enc, &H_enc, &zero, &full_res };
            s->cuLaunchKernel(s->k_gemm_nvfp4, (I_enc + 63) / 64, gm64, 1, 128, 1, 1, 0, st, pg2, NULL);
            s->cuLaunchKernel(s->k_gemm_nvfp4, (I_enc + 63) / 64, gm64, 1, 128, 1, 1, 0, st, pu2, NULL);

            void *psw2[] = { &s->d_ff_gate, &s->d_ff_up, &s->d_ff_mid, &null_dev, &n_mid };
            s->cuLaunchKernel(s->k_swiglu, (n_mid + 255) / 256, 1, 1, 256, 1, 1, 0, st, psw2, NULL);

            void *pfw2[] = { &s->d_ff_mid, &null_dev, &s->d_x_bf16, &I_enc };
            s->cuLaunchKernel(s->k_fwht64, (I_enc + 63) / 64, T_enc, 1, 64, 1, 1, 0, st, pfw2, NULL);

            void *pd2[] = { &s->d_x_bf16, &el->ff2_down, &el->ff2_down_b, &s->d_enc_h, &T_enc, &H_enc, &I_enc, &one, &half_res };
            s->cuLaunchKernel(s->k_gemm_nvfp4, (H_enc + 63) / 64, gm64, 1, 128, 1, 1, 0, st, pd2, NULL);

            if (want_words && (l == 8 || l == 24)) {
                CasDev dst = (l == 8) ? s->d_enc_h8 : s->d_enc_h24;
                void *pcp[] = { &s->d_enc_h, &dst, &n_th };
                s->cuLaunchKernel(s->k_copy_f32, (n_th + 255) / 256, 1, 1, 256, 1, 1, 0, st, pcp, NULL);
            }
        }

        // Encoder final RMSNorm -> BF16 -> Multimodal Bridge [T_enc, 1024] -> BF16
        int H_dec = LCAS_DEC_H, I_dec = LCAS_DEC_I;
        {
            void *penf[] = { &s->d_enc_h, &s->enc_final_norm, &null_dev, &s->d_x_bf16, &H_enc, &eps };
            s->cuLaunchKernel(s->k_rmsnorm, T_enc, 1, 1, 256, 1, 1, 0, st, penf, NULL);

            int mode_bf16 = 2;
            void *pbr[] = { &s->d_x_bf16, &s->dec_bridge, &null_dev, &null_dev, &s->d_attn_bf16, &T_enc, &H_dec, &H_enc, &mode_bf16 };
            s->cuLaunchKernel(s->k_gemm_bf16, (H_dec + 63) / 64, gm32, 1, 128, 1, 1, 0, st, pbr, NULL);
        }

        // Precompute Cross-Attention K & V (with k_norm, no RoPE) for all 8 decoder layers
        int hd128 = 128;
        for (int l = 0; l < LCAS_DEC_LAYERS; ++l) {
            LCasDecLayer *dl = &s->dec[l];
            void *pck[] = { &s->d_attn_bf16, &dl->ca_k, &null_dev, &dl->cross_k, &T_enc, &H_dec, &H_dec, &zero, &full_res };
            void *pcv[] = { &s->d_attn_bf16, &dl->ca_v, &null_dev, &dl->cross_v, &T_enc, &H_dec, &H_dec, &zero, &full_res };
            s->cuLaunchKernel(s->k_gemm_nvfp4, (H_dec + 63) / 64, gm64, 1, 128, 1, 1, 0, st, pck, NULL);
            s->cuLaunchKernel(s->k_gemm_nvfp4, (H_dec + 63) / 64, gm64, 1, 128, 1, 1, 0, st, pcv, NULL);

            void *pckn[] = { &dl->cross_k, &dl->ca_kn, &nq8, &hd128, &zero, &zero, &eps };
            s->cuLaunchKernel(s->k_qknorm_rope, T_enc, nq8, 1, 160, 1, 1, 0, st, pckn, NULL);
        }
        s->cuMemcpyHtoDAsync_v2(s->d_enc_len, &T_enc, 4, st);

        // 3. Decoder Prefill: [13764 ('▁'), 7, 4, 5, mode_id, lang_id]
        // If auto-language and ci == 0: also inspect logits at position 4 to populate detected_lang!
        int mode_tok = clean_mode ? 222 : 221;
        int prompt[6] = { 13764, 7, 4, 5, mode_tok, lang_id };
        int M_p = 6, nkv4 = 4;
        s->cuMemcpyHtoDAsync_v2(s->d_tok_buf, prompt, sizeof(prompt), st);
        {
            void *pemb[] = { &s->dec_embed, &s->d_tok_buf, &s->d_dec_h, &M_p, &H_dec };
            s->cuLaunchKernel(s->k_embed, (M_p * H_dec + 255) / 256, 1, 1, 256, 1, 1, 0, st, pemb, NULL);

            for (int l = 0; l < LCAS_DEC_LAYERS; ++l) {
                LCasDecLayer *dl = &s->dec[l];
                // Self-attn prefill
                void *pn1[] = { &s->d_dec_h, &dl->n_sa, &null_dev, &s->d_x_bf16, &H_dec, &eps };
                s->cuLaunchKernel(s->k_rmsnorm, M_p, 1, 1, 256, 1, 1, 0, st, pn1, NULL);

                int kv512 = 512;
                void *psq[] = { &s->d_x_bf16, &dl->sa_q, &null_dev, &s->d_dec_q, &M_p, &H_dec, &H_dec, &zero, &full_res };
                void *psk[] = { &s->d_x_bf16, &dl->sa_k, &null_dev, &dl->kv_k, &M_p, &kv512, &H_dec, &zero, &full_res };
                void *psv[] = { &s->d_x_bf16, &dl->sa_v, &null_dev, &dl->kv_v, &M_p, &kv512, &H_dec, &zero, &full_res };
                s->cuLaunchKernel(s->k_gemm_nvfp4, (H_dec + 63) / 64, 1, 1, 128, 1, 1, 0, st, psq, NULL);
                s->cuLaunchKernel(s->k_gemm_nvfp4, (kv512 + 63) / 64, 1, 1, 128, 1, 1, 0, st, psk, NULL);
                s->cuLaunchKernel(s->k_gemm_nvfp4, (kv512 + 63) / 64, 1, 1, 128, 1, 1, 0, st, psv, NULL);

                void *pqn[] = { &s->d_dec_q, &dl->sa_qn, &nq8, &hd128, &one, &zero, &eps };
                void *pkn[] = { &dl->kv_k, &dl->sa_kn, &nkv4, &hd128, &one, &zero, &eps };
                s->cuLaunchKernel(s->k_qknorm_rope, M_p, nq8, 1, 160, 1, 1, 0, st, pqn, NULL);
                s->cuLaunchKernel(s->k_qknorm_rope, M_p, nkv4, 1, 160, 1, 1, 0, st, pkn, NULL);

                void *pfa[] = { &s->d_dec_q, &dl->kv_k, &dl->kv_v, &s->d_x_bf16, &M_p, &M_p, &nq8, &nkv4, &hd128, &one };
                s->cuLaunchKernel(s->k_flash_attn, 1, nq8, 1, 256, 1, 1, 0, st, pfa, NULL);

                void *pso[] = { &s->d_x_bf16, &dl->sa_o, &null_dev, &s->d_dec_h, &M_p, &H_dec, &H_dec, &one, &full_res };
                s->cuLaunchKernel(s->k_gemm_nvfp4, (H_dec + 63) / 64, 1, 1, 128, 1, 1, 0, st, pso, NULL);

                // Cross-attn prefill
                void *pn2[] = { &s->d_dec_h, &dl->n_ca, &null_dev, &s->d_x_bf16, &H_dec, &eps };
                s->cuLaunchKernel(s->k_rmsnorm, M_p, 1, 1, 256, 1, 1, 0, st, pn2, NULL);

                void *pcq[] = { &s->d_x_bf16, &dl->ca_q, &null_dev, &s->d_dec_q, &M_p, &H_dec, &H_dec, &zero, &full_res };
                s->cuLaunchKernel(s->k_gemm_nvfp4, (H_dec + 63) / 64, 1, 1, 128, 1, 1, 0, st, pcq, NULL);

                void *pcqn[] = { &s->d_dec_q, &dl->ca_qn, &nq8, &hd128, &zero, &zero, &eps };
                s->cuLaunchKernel(s->k_qknorm_rope, M_p, nq8, 1, 160, 1, 1, 0, st, pcqn, NULL);

                void *pca[] = { &s->d_dec_q, &dl->cross_k, &dl->cross_v, &s->d_x_bf16, &M_p, &T_enc, &nq8, &nq8, &hd128, &zero };
                s->cuLaunchKernel(s->k_flash_attn, 1, nq8, 1, 256, 1, 1, 0, st, pca, NULL);

                void *pco[] = { &s->d_x_bf16, &dl->ca_o, &null_dev, &s->d_dec_h, &M_p, &H_dec, &H_dec, &one, &full_res };
                s->cuLaunchKernel(s->k_gemm_nvfp4, (H_dec + 63) / 64, 1, 1, 128, 1, 1, 0, st, pco, NULL);

                // FFN prefill
                void *pn3[] = { &s->d_dec_h, &dl->n_ffn, &null_dev, &s->d_x_bf16, &H_dec, &eps };
                s->cuLaunchKernel(s->k_rmsnorm, M_p, 1, 1, 256, 1, 1, 0, st, pn3, NULL);

                void *pfg[] = { &s->d_x_bf16, &dl->ffn_gate, &null_dev, &s->d_dec_gate, &M_p, &I_dec, &H_dec, &zero, &full_res };
                void *pfu[] = { &s->d_x_bf16, &dl->ffn_up, &null_dev, &s->d_dec_up, &M_p, &I_dec, &H_dec, &zero, &full_res };
                s->cuLaunchKernel(s->k_gemm_nvfp4, (I_dec + 63) / 64, 1, 1, 128, 1, 1, 0, st, pfg, NULL);
                s->cuLaunchKernel(s->k_gemm_nvfp4, (I_dec + 63) / 64, 1, 1, 128, 1, 1, 0, st, pfu, NULL);

                int n_dm = M_p * I_dec;
                void *psw[] = { &s->d_dec_gate, &s->d_dec_up, &s->d_dec_mid, &null_dev, &n_dm };
                s->cuLaunchKernel(s->k_swiglu, (n_dm + 255) / 256, 1, 1, 256, 1, 1, 0, st, psw, NULL);

                void *pfw[] = { &s->d_dec_mid, &null_dev, &s->d_x_bf16, &I_dec };
                s->cuLaunchKernel(s->k_fwht64, (I_dec + 63) / 64, M_p, 1, 64, 1, 1, 0, st, pfw, NULL);

                void *pfd[] = { &s->d_x_bf16, &dl->ffn_down, &null_dev, &s->d_dec_h, &M_p, &H_dec, &I_dec, &one, &full_res };
                s->cuLaunchKernel(s->k_gemm_nvfp4, (H_dec + 63) / 64, 1, 1, 128, 1, 1, 0, st, pfd, NULL);
            }

            // If auto-language on first chunk: score position 4 (`mode_tok`) across the 14 supported languages!
            if (out_res->lang_was_auto && ci == 0) {
                CasDev h_pos4 = s->d_dec_h + 4ull * LCAS_DEC_H * 4ull;
                void *pn4[] = { &h_pos4, &s->dec_final_norm, &s->d_dec_xn, &null_dev, &H_dec, &eps };
                s->cuLaunchKernel(s->k_rmsnorm, 1, 1, 1, 256, 1, 1, 0, st, pn4, NULL);
                int vocab = LCAS_VOCAB;
                void *pl4[] = { &s->d_dec_xn, &s->dec_embed, &null_dev, &s->d_logits, &vocab, &H_dec };
                s->cuLaunchKernel(s->k_gemv_bf16, vocab / 32, 1, 1, 256, 1, 1, 0, st, pl4, NULL);
                float host_logits[LCAS_VOCAB];
                s->cuStreamSynchronize(st);
                s->cuMemcpyDtoH_v2(host_logits, s->d_logits, sizeof(host_logits));
                static const struct { const char *c; int id; } SUPP[14] = {
                    {"ar", 28}, {"de", 76}, {"el", 77}, {"en", 62}, {"es", 169}, {"fr", 69}, {"it", 97},
                    {"ja", 98}, {"ko", 110}, {"nl", 60}, {"pl", 148}, {"pt", 149}, {"vi", 194}, {"zh", 50}
                };
                int best_k = 3; // default "en"
                float best_v = -1e30f;
                for (int k = 0; k < 14; ++k) {
                    if (host_logits[SUPP[k].id] > best_v) { best_v = host_logits[SUPP[k].id]; best_k = k; }
                }
                memcpy(out_res->detected_lang, SUPP[best_k].c, strlen(SUPP[best_k].c) + 1);
            }

            // Compute first generated token from position 5 (`lang_id`) and set `*d_pos = 6`
            CasDev h_last = s->d_dec_h + 5ull * LCAS_DEC_H * 4ull;
            void *pnf[] = { &h_last, &s->dec_final_norm, &s->d_dec_xn, &null_dev, &H_dec, &eps };
            s->cuLaunchKernel(s->k_rmsnorm, 1, 1, 1, 256, 1, 1, 0, st, pnf, NULL);
            int vocab = LCAS_VOCAB;
            void *plm[] = { &s->d_dec_xn, &s->dec_embed, &null_dev, &s->d_logits, &vocab, &H_dec };
            s->cuLaunchKernel(s->k_gemv_bf16, vocab / 32, 1, 1, 256, 1, 1, 0, st, plm, NULL);

            int start_pos = M_p;
            s->cuMemcpyHtoDAsync_v2(s->d_pos, &start_pos, 4, st);
            void *pam[] = { &s->d_logits, &vocab, &s->d_tok_buf, &null_dev, &null_dev };
            s->cuLaunchKernel(s->k_argmax_inc, 1, 1, 1, 256, 1, 1, 0, st, pam, NULL);
        }

        // 4. Autoregressive CUDA-Graphed Decode Loop (8-step unrolled graph when !on_piece, 1-step when streaming!)
        size_t c_cap = 512, c_len = 0;
        char *chunk_txt = (char *)malloc(c_cap);
        chunk_txt[0] = '\0';
        int prev_tok = -1, rep_run = 0;
        int max_gen = LCAS_MAX_DEC - M_p - 10;

        int batch_toks[9];
        int n_ready = 0, idx_ready = 0;
        {
            s->cuStreamSynchronize(st);
            s->cuMemcpyDtoH_v2(&batch_toks[0], s->d_tok_buf, 4);
            n_ready = 1;
            idx_ready = 0;
        }

        for (int step = 0; step < max_gen; ++step) {
            if (idx_ready >= n_ready) {
                if (!on_piece && s->dec_graph8_exec && step + 8 <= max_gen) {
                    if (s->cuGraphLaunch(s->dec_graph8_exec, st) != 0) break;
                    s->cuStreamSynchronize(st);
                    s->cuMemcpyDtoH_v2(batch_toks, s->d_tok_buf + 64ull, 8 * 4);
                    n_ready = 8;
                    idx_ready = 0;
                } else {
                    if (s->dec_graph_exec) {
                        if (s->cuGraphLaunch(s->dec_graph_exec, st) != 0) break;
                    } else {
                        if (lcas_record_decode_step(s, st, 0) != 0) break;
                    }
                    s->cuStreamSynchronize(st);
                    s->cuMemcpyDtoH_v2(&batch_toks[0], s->d_tok_buf, 4);
                    n_ready = 1;
                    idx_ready = 0;
                }
            }
            int tok = batch_toks[idx_ready++];
            if (tok == 3 /* <|endoftext|> */ || tok == 1 /* <|nospeech|> */) break;
            if (tok == prev_tok) { if (++rep_run >= 16) break; } else { prev_tok = tok; rep_run = 0; }

            if (tok >= 0 && tok < LCAS_VOCAB && !s->dec_special[tok]) {
                uint32_t a = s->dec_offs[tok], b = s->dec_offs[tok + 1];
                const char *piece = (const char *)(s->dec_bytes + a);
                size_t plen = (size_t)(b - a);
                if (c_len == 0 && plen > 0 && piece[0] == ' ') {
                    piece++; plen--;
                }
                if (plen > 0) {
                    if (c_len + plen + 2 >= c_cap) {
                        c_cap = (c_cap + plen) * 2;
                        chunk_txt = (char *)realloc(chunk_txt, c_cap);
                    }
                    memcpy(chunk_txt + c_len, piece, plen);
                    c_len += plen;
                    chunk_txt[c_len] = '\0';
                    if (on_piece) {
                        if (ci > 0 && c_len == plen && full_txt[0] != '\0') {
                            int ns = (strcmp(out_res->detected_lang, "ja") == 0 || strcmp(out_res->detected_lang, "zh") == 0);
                            if (!ns) on_piece(" ", 1, piece_user);
                        }
                        on_piece(piece, plen, piece_user);
                    }
                }
            }
        }

        // Trim trailing whitespace on chunk_txt
        while (c_len > 0 && (chunk_txt[c_len - 1] == ' ' || chunk_txt[c_len - 1] == '\n')) {
            chunk_txt[--c_len] = '\0';
        }

        // Determine CJK no_space rule
        int no_space = (strcmp(out_res->detected_lang, "ja") == 0 || strcmp(out_res->detected_lang, "zh") == 0);
        if (!no_space && out_res->lang_was_auto && c_len > 0) {
            int n_let = 0, n_cjk = 0;
            const char *cp_p = chunk_txt;
            while (*cp_p) {
                uint32_t cp = lcas_next_utf8(&cp_p);
                if (cp > 0x40u) { n_let++; if (lcas_is_cjk_cp(cp)) n_cjk++; }
            }
            if (2 * n_cjk > n_let) no_space = 1;
        }

        // 5. Optional 10 ms CTC + Word-Boundary Alignment Head on GPU
        if (want_words && c_len > 0) {
            int V_ctc = LCAS_CTC_VOCAB;
            void *p_enc8[] = { &s->d_enc_h8, &s->d_x_bf16, &T_enc };
            int n_h8 = T_enc * H_enc;
            p_enc8[2] = &n_h8;
            s->cuLaunchKernel(s->k_f32_to_bf16, (n_h8 + 255) / 256, 1, 1, 256, 1, 1, 0, st, p_enc8, NULL);

            void *p_ctc[] = { &s->d_x_bf16, &s->aln_ctc_w, &s->aln_ctc_b, &s->d_ff_gate, &null_dev, &T_enc, &V_ctc, &H_enc, &zero };
            s->cuLaunchKernel(s->k_gemm_bf16, (V_ctc + 63) / 64, gm32, 1, 128, 1, 1, 0, st, p_ctc, NULL);

            void *p_enc24[] = { &s->d_enc_h24, &s->d_x_bf16, &n_h8 };
            s->cuLaunchKernel(s->k_f32_to_bf16, (n_h8 + 255) / 256, 1, 1, 256, 1, 1, 0, st, p_enc24, NULL);

            void *p_ep[] = { &s->d_x_bf16, &s->aln_enc_w, &s->aln_enc_b, &s->d_q, &null_dev, &T_enc, &C256, &H_enc, &zero };
            s->cuLaunchKernel(s->k_gemm_bf16, 4, gm32, 1, 128, 1, 1, 0, st, p_ep, NULL);

            // d_ff_up [t_mel, 256], d_ff_mid [t_mel, 256], d_k [t_mel, 256], d_v [t_mel, 2]
            void *p_wbp[] = { &s->d_q, &s->aln_sub, &s->d_mel, &s->aln_mel_w, &s->aln_mel_b, &s->d_ff_up, &t_mel, &T_enc };
            s->cuLaunchKernel(s->k_wb_proj, t_mel, 1, 1, 256, 1, 1, 0, st, p_wbp, NULL);

            for (int b = 0; b < 4; ++b) {
                int dil = 1 << b;
                void *p_gn[] = { &s->d_ff_up, &s->aln_nw[b], &s->aln_nb[b], &s->d_ff_mid, &t_mel };
                s->cuLaunchKernel(s->k_wb_gn, 1, 1, 1, 256, 1, 1, 0, st, p_gn, NULL);

                void *p_c5[] = { &s->d_ff_mid, &s->aln_cw[b], &s->aln_cb[b], &s->d_k, &t_mel, &dil };
                s->cuLaunchKernel(s->k_wb_conv5, t_mel, 1, 1, 256, 1, 1, 0, st, p_c5, NULL);

                void *p_pw[] = { &s->d_k, &s->aln_pw[b], &s->aln_pb[b], &s->d_ff_up, &C256, &one };
                s->cuLaunchKernel(s->k_wb_pw, t_mel, 1, 1, 256, 1, 1, 0, st, p_pw, NULL);
            }
            int two = 2;
            void *p_wbo[] = { &s->d_ff_up, &s->aln_out_w, &s->aln_out_b, &s->d_v, &two, &zero };
            s->cuLaunchKernel(s->k_wb_pw, t_mel, 1, 1, 256, 1, 1, 0, st, p_wbo, NULL);

            s->cuStreamSynchronize(st);
            size_t ctc_sz = (size_t)T_enc * LCAS_CTC_VOCAB * sizeof(float);
            size_t wb_sz = (size_t)t_mel * 2u * sizeof(float);
            float *h_ctc = (float *)malloc(ctc_sz);
            float *h_wb = (float *)malloc(wb_sz);
            if (h_ctc && h_wb) {
                s->cuMemcpyDtoH_v2(h_ctc, s->d_ff_gate, ctc_sz);
                s->cuMemcpyDtoH_v2(h_wb, s->d_v, wb_sz);
                lcas_align_chunk_words(
                    s, chunk_txt, no_space, h_ctc, T_enc, h_wb, t_mel,
                    chunk_offset_s, &out_res->words, &out_res->n_words, &w_cap
                );
            }
            free(h_ctc);
            free(h_wb);
        }

        if (c_len > 0) {
            size_t sep = (txt_len > 0 && !no_space) ? 1u : 0u;
            if (txt_len + sep + c_len + 2 >= txt_cap) {
                txt_cap = (txt_cap + c_len + 64) * 2;
                full_txt = (char *)realloc(full_txt, txt_cap);
            }
            if (sep) full_txt[txt_len++] = ' ';
            memcpy(full_txt + txt_len, chunk_txt, c_len);
            txt_len += c_len;
            full_txt[txt_len] = '\0';
        }
        free(chunk_txt);
        chunk_offset_s += (float)t_mel * 0.01f;
    }

    out_res->text = full_txt;
    rc = 0;

done:
    if (rc != 0) free(full_txt);
    s->cuCtxPopCurrent_v2(&popped);
    pthread_mutex_unlock(&s->mu);
    free(mel_host);
    free(pcm);
    return rc;
}

#endif // LINFER_CUDA_COHERE_ASR_H
