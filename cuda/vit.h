#ifndef LINFER_CUDA_VIT_H
#define LINFER_CUDA_VIT_H
// Parameterized Qwen4-VL / Qwen3.5-VL (LightOnOCR-3) CUDA Vision Transformer host runner & image decoder.
// Zero buffered stdio usage (strictly POSIX fds / dlopen("libpng16.so.16") / pipe+execve fallback).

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
#include "linfer_vit_ptx.h"

enum {
    LVIT_MAX_DEPTH = 32,
    LVIT_MAX_PATCHES = 4096 // up to 1024x1024 px = 64x64 patches = 1024 merged visual tokens
};

typedef uint64_t VitDev;

typedef struct {
    int (*cuMemAlloc_v2)(VitDev *, size_t);
    int (*cuMemFree_v2)(VitDev);
    int (*cuMemcpyHtoD_v2)(VitDev, const void *, size_t);
    int (*cuMemcpyHtoDAsync_v2)(VitDev, const void *, size_t, void *);
    int (*cuMemcpyDtoH_v2)(void *, VitDev, size_t);
    int (*cuModuleLoadData)(void **, const void *);
    int (*cuModuleUnload)(void *);
    int (*cuModuleGetFunction)(void **, void *, const char *);
    int (*cuLaunchKernel)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
    int (*cuStreamSynchronize)(void *);
} LinferVitCuApi;

typedef struct {
    VitDev ln1_w, ln1_b, qkv_w, qkv_b, proj_w, proj_b;
    VitDev ln2_w, ln2_b, fc1_w, fc1_b, fc2_w, fc2_b;
} LinferVitLayer;

typedef struct {
    LinferVitCuApi api;
    void *mod;
    void *k_patch_pos, *k_ln_bf16, *k_gemm_bf16, *k_rope2d, *k_flash_attn, *k_flash_attn_tc64;
    int depth, hidden, ffn_dim, num_heads, head_dim, patch_size, merge_size, pos_grid, out_dim, max_patches;
    VitDev weights_buf, scratch_buf;
    VitDev patch_w, patch_b, pos_emb;
    LinferVitLayer blk[LVIT_MAX_DEPTH];
    VitDev post_ln_w, post_ln_b, mm0_w, mm0_b, mm2_w, mm2_b;
    VitDev d_rgb, d_h, d_xbf16, d_qkv, d_mlp_bf16, d_mm_bf16, d_vis;
} LinferVit;

static inline uint32_t lvit_crc32(const uint8_t *p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int k = 0; k < 8; ++k) c = (c & 1u) ? ((c >> 1) ^ 0xEDB88320u) : (c >> 1);
    }
    return c ^ 0xFFFFFFFFu;
}

static inline uint64_t lvit_align256(uint64_t x) { return (x + 255ull) & ~255ull; }

static inline int lvit_pread_full(int fd, void *dst, size_t len, uint64_t off) {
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

static inline void linfer_vit_close(LinferVit *v) {
    if (!v) return;
    if (v->scratch_buf) v->api.cuMemFree_v2(v->scratch_buf);
    if (v->weights_buf) v->api.cuMemFree_v2(v->weights_buf);
    if (v->mod) v->api.cuModuleUnload(v->mod);
    memset(v, 0, sizeof(*v));
}

static inline int linfer_vit_open(LinferVit *v, const LinferVitCuApi *api, const char *vit_path, int max_patches) {
    memset(v, 0, sizeof(*v));
    v->api = *api;
    v->max_patches = (max_patches > 0 && max_patches <= 16384) ? max_patches : LVIT_MAX_PATCHES;

    int fd = open(vit_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return errno ? errno : ENOENT;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 4096) { close(fd); return EINVAL; }

    uint8_t hdr[64];
    if (lvit_pread_full(fd, hdr, sizeof(hdr), 0) != 0) { close(fd); return EIO; }
    if (memcmp(hdr, "LVIT", 4) != 0) { close(fd); return EINVAL; }
    uint32_t ver = 0, depth = 0, hidden = 0, ffn = 0, heads = 0, ps = 0, merge = 0, pgrid = 0, out_dim = 0;
    uint64_t payload_bytes = 0;
    uint32_t payload_crc = 0, hdr_crc = 0;
    memcpy(&ver, hdr + 4, 4);
    memcpy(&depth, hdr + 8, 4);
    memcpy(&hidden, hdr + 12, 4);
    memcpy(&ffn, hdr + 16, 4);
    memcpy(&heads, hdr + 20, 4);
    memcpy(&ps, hdr + 24, 4);
    memcpy(&merge, hdr + 28, 4);
    memcpy(&pgrid, hdr + 32, 4);
    memcpy(&out_dim, hdr + 36, 4);
    memcpy(&payload_bytes, hdr + 40, 8);
    memcpy(&payload_crc, hdr + 48, 4);
    memcpy(&hdr_crc, hdr + 56, 4);
    if (ver != 1 || lvit_crc32(hdr, 56) != hdr_crc) { close(fd); return EINVAL; }
    if (depth < 1 || depth > LVIT_MAX_DEPTH || heads < 1 || hidden % heads != 0 ||
        (hidden % 16) != 0 || (ffn % 16) != 0 || (out_dim % 16) != 0 ||
        ps < 8 || ps > 16 || merge < 1 || merge > 4 || pgrid < 2 || pgrid > 256 ||
        (uint64_t)st.st_size != 4096ull + payload_bytes) {
        close(fd);
        return EINVAL;
    }

    int head_dim = (int)(hidden / heads);
    if ((head_dim & 3) != 0 || head_dim > 80) { close(fd); return EINVAL; }

    v->depth = (int)depth;
    v->hidden = (int)hidden;
    v->ffn_dim = (int)ffn;
    v->num_heads = (int)heads;
    v->head_dim = head_dim;
    v->patch_size = (int)ps;
    v->merge_size = (int)merge;
    v->pos_grid = (int)pgrid;
    v->out_dim = (int)out_dim;

    uint8_t *host_buf = (uint8_t *)malloc((size_t)payload_bytes);
    if (!host_buf) { close(fd); return ENOMEM; }
    int rc = lvit_pread_full(fd, host_buf, (size_t)payload_bytes, 4096);
    close(fd);
    if (rc != 0) { free(host_buf); return rc; }
    if (lvit_crc32(host_buf, (size_t)payload_bytes) != payload_crc) {
        free(host_buf);
        return EINVAL;
    }

    // Verify exact deterministic tensor layout against payload_bytes before uploading.
    uint64_t off = 0;
    uint64_t hm = (uint64_t)hidden * merge * merge;
    #define LVIT_SLICE(dst, nbytes) do { \
        if (off + (uint64_t)(nbytes) > payload_bytes) { free(host_buf); return EINVAL; } \
        (dst) = off; off = lvit_align256(off + (uint64_t)(nbytes)); \
    } while (0)

    LVIT_SLICE(v->patch_w, (uint64_t)hidden * 3ull * ps * ps * 4ull);
    LVIT_SLICE(v->patch_b, (uint64_t)hidden * 4ull);
    LVIT_SLICE(v->pos_emb, (uint64_t)pgrid * pgrid * hidden * 4ull);
    for (int l = 0; l < v->depth; ++l) {
        LVIT_SLICE(v->blk[l].ln1_w, (uint64_t)hidden * 4ull);
        LVIT_SLICE(v->blk[l].ln1_b, (uint64_t)hidden * 4ull);
        LVIT_SLICE(v->blk[l].qkv_w, 3ull * hidden * hidden * 2ull);
        LVIT_SLICE(v->blk[l].qkv_b, 3ull * hidden * 4ull);
        LVIT_SLICE(v->blk[l].proj_w, (uint64_t)hidden * hidden * 2ull);
        LVIT_SLICE(v->blk[l].proj_b, (uint64_t)hidden * 4ull);
        LVIT_SLICE(v->blk[l].ln2_w, (uint64_t)hidden * 4ull);
        LVIT_SLICE(v->blk[l].ln2_b, (uint64_t)hidden * 4ull);
        LVIT_SLICE(v->blk[l].fc1_w, (uint64_t)ffn * hidden * 2ull);
        LVIT_SLICE(v->blk[l].fc1_b, (uint64_t)ffn * 4ull);
        LVIT_SLICE(v->blk[l].fc2_w, (uint64_t)hidden * ffn * 2ull);
        LVIT_SLICE(v->blk[l].fc2_b, (uint64_t)hidden * 4ull);
    }
    LVIT_SLICE(v->post_ln_w, (uint64_t)hidden * 4ull);
    LVIT_SLICE(v->post_ln_b, (uint64_t)hidden * 4ull);
    LVIT_SLICE(v->mm0_w, hm * hm * 2ull);
    LVIT_SLICE(v->mm0_b, hm * 4ull);
    LVIT_SLICE(v->mm2_w, (uint64_t)out_dim * hm * 2ull);
    LVIT_SLICE(v->mm2_b, (uint64_t)out_dim * 4ull);
    #undef LVIT_SLICE
    if (off != payload_bytes) { free(host_buf); return EINVAL; }

    if (v->api.cuMemAlloc_v2(&v->weights_buf, (size_t)payload_bytes) != 0 ||
        v->api.cuMemcpyHtoD_v2(v->weights_buf, host_buf, (size_t)payload_bytes) != 0) {
        free(host_buf);
        linfer_vit_close(v);
        return EIO;
    }
    free(host_buf);

    // Rebase tensor offsets to GPU virtual addresses.
    VitDev base = v->weights_buf;
    v->patch_w += base; v->patch_b += base; v->pos_emb += base;
    for (int l = 0; l < v->depth; ++l) {
        v->blk[l].ln1_w += base; v->blk[l].ln1_b += base;
        v->blk[l].qkv_w += base; v->blk[l].qkv_b += base;
        v->blk[l].proj_w += base; v->blk[l].proj_b += base;
        v->blk[l].ln2_w += base; v->blk[l].ln2_b += base;
        v->blk[l].fc1_w += base; v->blk[l].fc1_b += base;
        v->blk[l].fc2_w += base; v->blk[l].fc2_b += base;
    }
    v->post_ln_w += base; v->post_ln_b += base;
    v->mm0_w += base; v->mm0_b += base;
    v->mm2_w += base; v->mm2_b += base;

    // Allocate reusable activation workspace for up to max_patches.
    uint64_t mp = (uint64_t)v->max_patches;
    uint64_t mv = mp / (uint64_t)(merge * merge);
    uint64_t s_off = 0, o_rgb, o_h, o_xbf, o_qkv, o_mlp, o_mm, o_vis;
    o_rgb = s_off; s_off = lvit_align256(s_off + mp * (uint64_t)ps * ps * 3ull);
    o_h   = s_off; s_off = lvit_align256(s_off + mp * (uint64_t)hidden * 4ull);
    o_xbf = s_off; s_off = lvit_align256(s_off + mp * (uint64_t)hidden * 2ull);
    o_qkv = s_off; s_off = lvit_align256(s_off + mp * 3ull * hidden * 4ull);
    o_mlp = s_off; s_off = lvit_align256(s_off + mp * (uint64_t)ffn * 2ull);
    o_mm  = s_off; s_off = lvit_align256(s_off + mv * hm * 2ull);
    o_vis = s_off; s_off = lvit_align256(s_off + mv * (uint64_t)out_dim * 4ull);

    if (v->api.cuMemAlloc_v2(&v->scratch_buf, (size_t)s_off) != 0) {
        linfer_vit_close(v);
        return EIO;
    }
    v->d_rgb = v->scratch_buf + o_rgb;
    v->d_h = v->scratch_buf + o_h;
    v->d_xbf16 = v->scratch_buf + o_xbf;
    v->d_qkv = v->scratch_buf + o_qkv;
    v->d_mlp_bf16 = v->scratch_buf + o_mlp;
    v->d_mm_bf16 = v->scratch_buf + o_mm;
    v->d_vis = v->scratch_buf + o_vis;

    if (v->api.cuModuleLoadData(&v->mod, linfer_vit_ptx) != 0 ||
        v->api.cuModuleGetFunction(&v->k_patch_pos, v->mod, "k_vit_patch_pos") != 0 ||
        v->api.cuModuleGetFunction(&v->k_ln_bf16, v->mod, "k_vit_ln_bf16") != 0 ||
        v->api.cuModuleGetFunction(&v->k_gemm_bf16, v->mod, "k_vit_gemm_bf16") != 0 ||
        v->api.cuModuleGetFunction(&v->k_rope2d, v->mod, "k_vit_rope2d") != 0 ||
        v->api.cuModuleGetFunction(&v->k_flash_attn, v->mod, "k_vit_flash_attn_bf16") != 0 ||
        v->api.cuModuleGetFunction(&v->k_flash_attn_tc64, v->mod, "k_vit_flash_attn_tc64") != 0) {
        linfer_vit_close(v);
        return EIO;
    }
    return 0;
}

static inline int lvit_launch_gemm(
    LinferVit *v, void *stream, VitDev X, VitDev W, VitDev bias,
    VitDev y_f32, VitDev y_bf16, int M, int N, int K, int mode
) {
    void *args[] = { &X, &W, &bias, &y_f32, &y_bf16, &M, &N, &K, &mode };
    unsigned gx = (unsigned)((M + 31) / 32), gy = (unsigned)((N + 63) / 64);
    return v->api.cuLaunchKernel(v->k_gemm_bf16, gx, gy, 1, 128, 1, 1, 0, stream, args, NULL);
}

// Encode one RGB image of dimensions (H_px, W_px), where H_px and W_px are multiples of patch_size * merge_size.
// Writes N_vis = (gh / merge) * (gw / merge) x out_dim floats into device buffer `v->d_vis` (and optionally host `vis_host`).
static inline int linfer_vit_encode_rgb(
    LinferVit *v, void *stream, const uint8_t *rgb_host, int H_px, int W_px,
    int *out_gh, int *out_gw, int *out_nvis, float *vis_host
) {
    if (!v || !v->mod || !rgb_host) return EINVAL;
    int unit = v->patch_size * v->merge_size;
    if (H_px < unit || W_px < unit || (H_px % unit) != 0 || (W_px % unit) != 0) return EINVAL;
    int gh = H_px / v->patch_size, gw = W_px / v->patch_size;
    int N = gh * gw;
    if (N < 1 || N > v->max_patches) return EINVAL;
    int mm = v->merge_size * v->merge_size;
    int n_vis = N / mm;
    int hm = v->hidden * mm;

    size_t rgb_bytes = (size_t)H_px * (size_t)W_px * 3u;
    if (v->api.cuMemcpyHtoDAsync_v2(v->d_rgb, rgb_host, rgb_bytes, stream) != 0) return EIO;

    {
        void *args[] = {
            &v->d_rgb, &v->patch_w, &v->patch_b, &v->pos_emb, &v->d_h,
            &gh, &gw, &v->patch_size, &v->merge_size, &v->pos_grid, &v->hidden
        };
        if (v->api.cuLaunchKernel(v->k_patch_pos, (unsigned)N, 1, 1, 256, 1, 1, 0, stream, args, NULL) != 0)
            return EIO;
    }

    VitDev zero_dev = 0;
    for (int l = 0; l < v->depth; ++l) {
        LinferVitLayer *b = &v->blk[l];
        // norm1 -> xbf16
        {
            void *args[] = { &v->d_h, &b->ln1_w, &b->ln1_b, &v->d_xbf16, &v->hidden };
            if (v->api.cuLaunchKernel(v->k_ln_bf16, (unsigned)N, 1, 1, 256, 1, 1, 0, stream, args, NULL) != 0)
                return EIO;
        }
        // qkv = xbf16 @ qkv_w^T + qkv_b
        if (lvit_launch_gemm(v, stream, v->d_xbf16, b->qkv_w, b->qkv_b, v->d_qkv, zero_dev, N, 3 * v->hidden, v->hidden, 0) != 0)
            return EIO;
        // 2D RoPE on Q, K
        {
            void *args[] = { &v->d_qkv, &gw, &v->merge_size, &v->num_heads, &v->head_dim };
            if (v->api.cuLaunchKernel(v->k_rope2d, (unsigned)N, (unsigned)v->num_heads, 1, 64, 1, 1, 0, stream, args, NULL) != 0)
                return EIO;
        }
        // Bidirectional FlashAttention -> xbf16 (Tensor-Core FA2 fast path when head_dim == 64)
        if (v->head_dim == 64) {
            void *args[] = { &v->d_qkv, &v->d_xbf16, &N, &v->num_heads };
            if (v->api.cuLaunchKernel(v->k_flash_attn_tc64, (unsigned)((N + 63) / 64), (unsigned)v->num_heads, 1, 128, 1, 1, 0, stream, args, NULL) != 0)
                return EIO;
        } else {
            void *args[] = { &v->d_qkv, &v->d_xbf16, &N, &v->num_heads, &v->head_dim };
            if (v->api.cuLaunchKernel(v->k_flash_attn, (unsigned)((N + 7) / 8), (unsigned)v->num_heads, 1, 256, 1, 1, 0, stream, args, NULL) != 0)
                return EIO;
        }
        // h += attn_out @ proj_w^T + proj_b
        if (lvit_launch_gemm(v, stream, v->d_xbf16, b->proj_w, b->proj_b, v->d_h, zero_dev, N, v->hidden, v->hidden, 1) != 0)
            return EIO;
        // norm2 -> xbf16
        {
            void *args[] = { &v->d_h, &b->ln2_w, &b->ln2_b, &v->d_xbf16, &v->hidden };
            if (v->api.cuLaunchKernel(v->k_ln_bf16, (unsigned)N, 1, 1, 256, 1, 1, 0, stream, args, NULL) != 0)
                return EIO;
        }
        // mlp_bf16 = gelu_tanh(xbf16 @ fc1_w^T + fc1_b)
        if (lvit_launch_gemm(v, stream, v->d_xbf16, b->fc1_w, b->fc1_b, zero_dev, v->d_mlp_bf16, N, v->ffn_dim, v->hidden, 2) != 0)
            return EIO;
        // h += mlp_bf16 @ fc2_w^T + fc2_b
        if (lvit_launch_gemm(v, stream, v->d_mlp_bf16, b->fc2_w, b->fc2_b, v->d_h, zero_dev, N, v->hidden, v->ffn_dim, 1) != 0)
            return EIO;
    }

    // Merger: post_ln(N, hidden) -> view(n_vis, hm) -> gelu_erf(mm0) -> mm2 -> d_vis[n_vis, out_dim]
    {
        void *args[] = { &v->d_h, &v->post_ln_w, &v->post_ln_b, &v->d_xbf16, &v->hidden };
        if (v->api.cuLaunchKernel(v->k_ln_bf16, (unsigned)N, 1, 1, 256, 1, 1, 0, stream, args, NULL) != 0)
            return EIO;
    }
    if (lvit_launch_gemm(v, stream, v->d_xbf16, v->mm0_w, v->mm0_b, zero_dev, v->d_mm_bf16, n_vis, hm, hm, 3) != 0)
        return EIO;
    if (lvit_launch_gemm(v, stream, v->d_mm_bf16, v->mm2_w, v->mm2_b, v->d_vis, zero_dev, n_vis, v->out_dim, hm, 0) != 0)
        return EIO;

    if (out_gh) *out_gh = gh;
    if (out_gw) *out_gw = gw;
    if (out_nvis) *out_nvis = n_vis;
    if (vis_host) {
        if (v->api.cuStreamSynchronize(stream) != 0) return EIO;
        if (v->api.cuMemcpyDtoH_v2(vis_host, v->d_vis, (size_t)n_vis * (size_t)v->out_dim * 4u) != 0) return EIO;
    }
    return 0;
}

// --- In-memory RGB image decoding & QwenVL smart_resize (PNG via libpng16 dlopen, PPM P6, BMP, ffmpeg fallback) ---

typedef struct {
    void *opaque;
    uint32_t version, width, height, format, flags, colormap_entries, warning_or_error;
    char message[64];
} LvitPngImage;

static inline int lvit_try_decode_png(const uint8_t *raw, size_t len, uint8_t **rgb_out, int *H_out, int *W_out) {
    static const uint8_t sig[8] = { 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A };
    if (len < 24 || memcmp(raw, sig, 8) != 0) return -1;
    static void *h_png = NULL;
    static int (*fn_begin)(LvitPngImage *, const void *, size_t) = NULL;
    static int (*fn_finish)(LvitPngImage *, const void *, void *, int32_t, void *) = NULL;
    static int (*fn_free)(LvitPngImage *) = NULL;
    static int tried = 0;
    if (!tried) {
        tried = 1;
        h_png = dlopen("libpng16.so.16", RTLD_LAZY | RTLD_LOCAL);
        if (!h_png) h_png = dlopen("libpng16.so", RTLD_LAZY | RTLD_LOCAL);
        if (h_png) {
            *(void **)&fn_begin  = dlsym(h_png, "png_image_begin_read_from_memory");
            *(void **)&fn_finish = dlsym(h_png, "png_image_finish_read");
            *(void **)&fn_free   = dlsym(h_png, "png_image_free");
        }
    }
    if (!fn_begin || !fn_finish) return -1;
    LvitPngImage im;
    memset(&im, 0, sizeof(im));
    im.version = 1;
    if (!fn_begin(&im, raw, len)) { if (fn_free) fn_free(&im); return -1; }
    if (im.width < 1 || im.height < 1 || im.width > 16384 || im.height > 16384) {
        if (fn_free) fn_free(&im);
        return EINVAL;
    }
    im.format = 2; // PNG_FORMAT_RGB
    size_t sz = (size_t)im.width * (size_t)im.height * 3u;
    uint8_t *buf = (uint8_t *)malloc(sz);
    if (!buf) { if (fn_free) fn_free(&im); return ENOMEM; }
    if (!fn_finish(&im, NULL, buf, 0, NULL)) {
        free(buf);
        if (fn_free) fn_free(&im);
        return EINVAL;
    }
    *W_out = (int)im.width;
    *H_out = (int)im.height;
    *rgb_out = buf;
    return 0;
}

static inline int lvit_try_decode_ppm(const uint8_t *raw, size_t len, uint8_t **rgb_out, int *H_out, int *W_out) {
    if (len < 11 || raw[0] != 'P' || raw[1] != '6') return -1;
    size_t i = 2;
    int vals[3] = { 0, 0, 0 };
    for (int k = 0; k < 3; ++k) {
        while (i < len) {
            if (raw[i] == '#') { while (i < len && raw[i] != '\n') ++i; }
            else if (raw[i] == ' ' || raw[i] == '\t' || raw[i] == '\r' || raw[i] == '\n') ++i;
            else break;
        }
        if (i >= len || raw[i] < '0' || raw[i] > '9') return EINVAL;
        int v = 0;
        while (i < len && raw[i] >= '0' && raw[i] <= '9') {
            v = v * 10 + (raw[i] - '0');
            if (v > 65535) return EINVAL;
            ++i;
        }
        vals[k] = v;
    }
    if (i >= len || !(raw[i] == ' ' || raw[i] == '\t' || raw[i] == '\r' || raw[i] == '\n')) return EINVAL;
    ++i;
    if (vals[0] < 1 || vals[1] < 1 || vals[0] > 16384 || vals[1] > 16384 || vals[2] != 255) return EINVAL;
    size_t need = (size_t)vals[0] * (size_t)vals[1] * 3u;
    if (len - i < need) return EINVAL;
    uint8_t *buf = (uint8_t *)malloc(need);
    if (!buf) return ENOMEM;
    memcpy(buf, raw + i, need);
    *W_out = vals[0];
    *H_out = vals[1];
    *rgb_out = buf;
    return 0;
}

static inline int lvit_try_decode_bmp(const uint8_t *raw, size_t len, uint8_t **rgb_out, int *H_out, int *W_out) {
    if (len < 54 || raw[0] != 'B' || raw[1] != 'M') return -1;
    uint32_t off = 0, dib = 0, comp = 0;
    int32_t w = 0, h = 0;
    uint16_t bpp = 0;
    memcpy(&off, raw + 10, 4);
    memcpy(&dib, raw + 14, 4);
    memcpy(&w, raw + 18, 4);
    memcpy(&h, raw + 22, 4);
    memcpy(&bpp, raw + 28, 2);
    memcpy(&comp, raw + 30, 4);
    int top_down = (h < 0);
    int ah = top_down ? -h : h;
    if (dib < 40 || w < 1 || ah < 1 || w > 16384 || ah > 16384 || (bpp != 24 && bpp != 32) || comp != 0)
        return EINVAL;
    size_t bytes_pp = bpp / 8u;
    size_t row_stride = ((size_t)w * bytes_pp + 3u) & ~3ull;
    if (off > len || (size_t)ah * row_stride > len - off) return EINVAL;
    uint8_t *buf = (uint8_t *)malloc((size_t)w * (size_t)ah * 3u);
    if (!buf) return ENOMEM;
    for (int y = 0; y < ah; ++y) {
        int sy = top_down ? y : (ah - 1 - y);
        const uint8_t *src = raw + off + (size_t)sy * row_stride;
        uint8_t *dst = buf + (size_t)y * (size_t)w * 3u;
        for (int x = 0; x < w; ++x) {
            dst[3 * x + 0] = src[bytes_pp * (size_t)x + 2];
            dst[3 * x + 1] = src[bytes_pp * (size_t)x + 1];
            dst[3 * x + 2] = src[bytes_pp * (size_t)x + 0];
        }
    }
    *W_out = w;
    *H_out = ah;
    *rgb_out = buf;
    return 0;
}

typedef struct {
    int fd;
    const uint8_t *data;
    size_t len;
} LvitPipeWriter;

static inline void *lvit_pipe_writer_fn(void *arg) {
    LvitPipeWriter *w = (LvitPipeWriter *)arg;
    size_t sent = 0;
    while (sent < w->len) {
        ssize_t n = write(w->fd, w->data + sent, w->len - sent);
        if (n > 0) sent += (size_t)n;
        else if (n < 0 && errno == EINTR) continue;
        else break;
    }
    close(w->fd);
    return NULL;
}

// Convert any other format (JPEG, WebP, GIF, TIFF) to PPM P6 in memory via `/usr/bin/ffmpeg` pipes (no stdio, no shell).
static inline int lvit_decode_via_ffmpeg(const uint8_t *raw, size_t len, uint8_t **rgb_out, int *H_out, int *W_out) {
    int in_p[2], out_p[2];
    if (pipe(in_p) != 0) return EIO;
    if (pipe(out_p) != 0) { close(in_p[0]); close(in_p[1]); return EIO; }
    pid_t pid = fork();
    if (pid < 0) {
        close(in_p[0]); close(in_p[1]); close(out_p[0]); close(out_p[1]);
        return EIO;
    }
    if (pid == 0) {
        close(in_p[1]);
        close(out_p[0]);
        dup2(in_p[0], STDIN_FILENO);
        dup2(out_p[1], STDOUT_FILENO);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) { dup2(devnull, STDERR_FILENO); close(devnull); }
        close(in_p[0]);
        close(out_p[1]);
        char *const argv[] = {
            (char *)"ffmpeg", (char *)"-nostdin", (char *)"-v", (char *)"error",
            (char *)"-i", (char *)"pipe:0", (char *)"-frames:v", (char *)"1",
            (char *)"-f", (char *)"image2pipe", (char *)"-vcodec", (char *)"ppm",
            (char *)"pipe:1", NULL
        };
        execv("/usr/bin/ffmpeg", argv);
        _exit(127);
    }
    close(in_p[0]);
    close(out_p[1]);
    LvitPipeWriter pw = { in_p[1], raw, len };
    pthread_t wth;
    int has_th = (pthread_create(&wth, NULL, lvit_pipe_writer_fn, &pw) == 0);
    if (!has_th) close(in_p[1]);
    size_t cap = 65536, out_len = 0;
    uint8_t *ppm = (uint8_t *)malloc(cap);
    if (!ppm) {
        close(out_p[0]);
        if (has_th) pthread_join(wth, NULL);
        waitpid(pid, NULL, 0);
        return ENOMEM;
    }
    while (1) {
        if (out_len + 32768 > cap) {
            cap *= 2;
            uint8_t *np = (uint8_t *)realloc(ppm, cap);
            if (!np) {
                free(ppm);
                close(out_p[0]);
                if (has_th) pthread_join(wth, NULL);
                waitpid(pid, NULL, 0);
                return ENOMEM;
            }
            ppm = np;
        }
        ssize_t r = read(out_p[0], ppm + out_len, cap - out_len);
        if (r > 0) out_len += (size_t)r;
        else if (r == 0) break;
        else if (errno != EINTR) break;
    }
    close(out_p[0]);
    if (has_th) pthread_join(wth, NULL);
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) { free(ppm); return EINVAL; }
    int rc = lvit_try_decode_ppm(ppm, out_len, rgb_out, H_out, W_out);
    free(ppm);
    return rc == 0 ? 0 : EINVAL;
}

static inline void lvit_smart_dims(int H, int W, int factor, int max_patches, int ps, int *out_H, int *out_W) {
    double max_px = (double)max_patches * (double)ps * (double)ps;
    double min_px = (double)factor * (double)factor * 4.0;
    int hbar = ((H + factor / 2) / factor) * factor;
    int wbar = ((W + factor / 2) / factor) * factor;
    if (hbar < factor) hbar = factor;
    if (wbar < factor) wbar = factor;
    double area = (double)hbar * (double)wbar;
    if (area > max_px) {
        double beta = sqrt(((double)H * (double)W) / max_px);
        hbar = ((int)floor((double)H / beta / (double)factor)) * factor;
        wbar = ((int)floor((double)W / beta / (double)factor)) * factor;
        if (hbar < factor) hbar = factor;
        if (wbar < factor) wbar = factor;
        while ((double)hbar * (double)wbar > max_px) {
            if (hbar >= wbar && hbar > factor) hbar -= factor;
            else if (wbar > factor) wbar -= factor;
            else break;
        }
    } else if (area < min_px) {
        double beta = sqrt(min_px / ((double)H * (double)W));
        hbar = ((int)ceil((double)H * beta / (double)factor)) * factor;
        wbar = ((int)ceil((double)W * beta / (double)factor)) * factor;
        if ((double)hbar * (double)wbar > max_px) {
            hbar = factor;
            wbar = factor;
        }
    }
    *out_H = hbar;
    *out_W = wbar;
}

static inline uint8_t *lvit_resize_bilinear(const uint8_t *src, int sh, int sw, int dh, int dw) {
    uint8_t *dst = (uint8_t *)malloc((size_t)dh * (size_t)dw * 3u);
    if (!dst) return NULL;
    if (sh == dh && sw == dw) {
        memcpy(dst, src, (size_t)dh * (size_t)dw * 3u);
        return dst;
    }
    for (int y = 0; y < dh; ++y) {
        float fy = (((float)y + 0.5f) * (float)sh / (float)dh) - 0.5f;
        if (fy < 0.f) fy = 0.f;
        int y0 = (int)fy;
        if (y0 >= sh) y0 = sh - 1;
        int y1 = (y0 + 1 < sh) ? (y0 + 1) : y0;
        float wy1 = fy - (float)y0, wy0 = 1.f - wy1;
        for (int x = 0; x < dw; ++x) {
            float fx = (((float)x + 0.5f) * (float)sw / (float)dw) - 0.5f;
            if (fx < 0.f) fx = 0.f;
            int x0 = (int)fx;
            if (x0 >= sw) x0 = sw - 1;
            int x1 = (x0 + 1 < sw) ? (x0 + 1) : x0;
            float wx1 = fx - (float)x0, wx0 = 1.f - wx1;
            const uint8_t *p00 = src + ((size_t)y0 * (size_t)sw + (size_t)x0) * 3u;
            const uint8_t *p01 = src + ((size_t)y0 * (size_t)sw + (size_t)x1) * 3u;
            const uint8_t *p10 = src + ((size_t)y1 * (size_t)sw + (size_t)x0) * 3u;
            const uint8_t *p11 = src + ((size_t)y1 * (size_t)sw + (size_t)x1) * 3u;
            uint8_t *out = dst + ((size_t)y * (size_t)dw + (size_t)x) * 3u;
            for (int c = 0; c < 3; ++c) {
                float v = wy0 * (wx0 * p00[c] + wx1 * p01[c]) + wy1 * (wx0 * p10[c] + wx1 * p11[c]);
                int iv = (int)(v + 0.5f);
                out[c] = (uint8_t)(iv < 0 ? 0 : iv > 255 ? 255 : iv);
            }
        }
    }
    return dst;
}

static inline int linfer_vit_decode_and_encode(
    LinferVit *v, void *stream, const uint8_t *img_bytes, size_t img_len,
    int max_patches_override, int *out_gh, int *out_gw, int *out_nvis, float *vis_host
) {
    if (!v || !img_bytes || img_len < 8) return EINVAL;
    uint8_t *raw_rgb = NULL;
    int sh = 0, sw = 0;
    int rc = lvit_try_decode_png(img_bytes, img_len, &raw_rgb, &sh, &sw);
    if (rc < 0) rc = lvit_try_decode_ppm(img_bytes, img_len, &raw_rgb, &sh, &sw);
    if (rc < 0) rc = lvit_try_decode_bmp(img_bytes, img_len, &raw_rgb, &sh, &sw);
    if (rc < 0) rc = lvit_decode_via_ffmpeg(img_bytes, img_len, &raw_rgb, &sh, &sw);
    if (rc != 0 || !raw_rgb) return rc ? rc : EINVAL;

    int mp = (max_patches_override > 0 && max_patches_override <= v->max_patches)
             ? max_patches_override : v->max_patches;
    int dh = 0, dw = 0;
    lvit_smart_dims(sh, sw, v->patch_size * v->merge_size, mp, v->patch_size, &dh, &dw);
    uint8_t *resized = lvit_resize_bilinear(raw_rgb, sh, sw, dh, dw);
    free(raw_rgb);
    if (!resized) return ENOMEM;

    rc = linfer_vit_encode_rgb(v, stream, resized, dh, dw, out_gh, out_gw, out_nvis, vis_host);
    free(resized);
    return rc;
}

#endif // LINFER_CUDA_VIT_H
