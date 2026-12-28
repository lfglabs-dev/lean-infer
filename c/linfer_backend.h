#ifndef LINFER_BACKEND_H
#define LINFER_BACKEND_H

#include <stdint.h>
#include <stddef.h>

/* Unified per-backend plugin vtable ABI sharing one .linfer v2 container and BlockGraph IR.
   Line + FNV-1a-64 locked in TRUSTED.md. */

typedef enum {
    LINFER_BACKEND_CPU          = 0,
    LINFER_BACKEND_CDSP         = 1,
    LINFER_BACKEND_CUDA         = 2,
    LINFER_BACKEND_AMX          = 3,
    LINFER_BACKEND_ANE          = 4,
    LINFER_BACKEND_METAL_VULKAN = 5,
    LINFER_BACKEND_COUNT        = 6
} LinferBackendKind;

/* Bitmask of supported QuantFormat tags matching BlockGraph.QuantFormat:
   0=hq2Had, 1=hq3Had, 2=hq4Tile, 3=hq8Tile, 4=hqPage4K (Engram-only), 5=bf16, 6=f32, 7=nvfp4Tile. */
enum {
    LINFER_QMASK_HQ2   = 1u << 0,
    LINFER_QMASK_HQ3   = 1u << 1,
    LINFER_QMASK_HQ4   = 1u << 2,
    LINFER_QMASK_HQ8   = 1u << 3,
    LINFER_QMASK_BF16  = 1u << 5,
    LINFER_QMASK_F32   = 1u << 6,
    LINFER_QMASK_NVFP4 = 1u << 7,
    LINFER_QMASK_ALL   = 0x6fu
};

enum {
    LINFER_BFLAG_PERSISTENT_VA = 1u << 0,
    LINFER_BFLAG_UNIFIED_MEM   = 1u << 1,
    LINFER_BFLAG_CHUNKED_PREFILL = 1u << 2
};

typedef struct {
    LinferBackendKind kind;
    const char *name;
    uint64_t sram_budget_bytes;
    uint32_t tile_align_bytes;
    uint32_t dma_granularity_bytes;
    uint32_t m_threshold;
    uint32_t quant_mask;
    uint32_t flags;
} LinferBackendCaps;

typedef struct {
    uint32_t fmt_tag;
    uint32_t cdsp_fmt;
    uint32_t bits;
    uint32_t had_block;
    uint32_t m_tokens;
    uint32_t rows;
    uint32_t cols;
    float offset;
    void *bank;              /* leased LinferBank, held by the caller for the whole call */
    const uint8_t *bank_ptr; /* bank base, NULL when paged */
    uint64_t bank_id;
    uint64_t bank_bytes;
    uint32_t bank_slot;
    uint64_t in_bank_off;
    uint64_t need_w;
    const float *x_in;
    float *y_out;
    uint64_t cdsp_h64;
    int is_rpcmem;
    int paged;
} LinferGemmDesc;

/* One routed expert call after routing. The caller holds both bank leases. */
typedef struct {
    void *ctx;               /* MoeRoutedCtx, without quantized activations */
    const float *x_in;
    uint64_t gu_bank_id, dn_bank_id;
    uint32_t fmt_tag, m_tokens, num_experts, hits;
    int paged;
    uint64_t cdsp_h64;       /* nonzero requests the CDSP */
    int use_cuda;            /* nonzero requests CUDA */
} LinferMoeDesc;

/* gemm returns 0 to decline: *rc is untouched and the next backend may overwrite
   y_out. It returns 1 when it took the work: *rc is 0 or an error, and an error
   ends dispatch. Declining is separate from *rc because CDSP codes are arbitrary. */
typedef struct {
    LinferBackendCaps caps;
    int (*available)(void);
    int (*gemm)(const LinferGemmDesc *d, int *rc);
    int (*moe)(const LinferMoeDesc *d, int *rc); /* same return contract as gemm */
} LinferBackendVtable;

static const LinferBackendVtable *g_linfer_backends[LINFER_BACKEND_COUNT];

static inline int linfer_backend_register(const LinferBackendVtable *vt) {
    if (!vt || !vt->available || (unsigned)vt->caps.kind >= LINFER_BACKEND_COUNT || !vt->caps.name ||
        !vt->caps.sram_budget_bytes || !vt->caps.tile_align_bytes ||
        !vt->caps.dma_granularity_bytes || !vt->caps.m_threshold || !vt->caps.quant_mask)
        return -1;
    g_linfer_backends[vt->caps.kind] = vt;
    return 0;
}

static inline const LinferBackendVtable *linfer_backend_get(LinferBackendKind kind) {
    if ((unsigned)kind >= LINFER_BACKEND_COUNT) return NULL;
    return g_linfer_backends[kind];
}

static inline uint32_t linfer_backend_registered_count(void) {
    uint32_t n = 0u;
    for (unsigned i = 0; i < LINFER_BACKEND_COUNT; ++i)
        if (g_linfer_backends[i]) ++n;
    return n;
}

static inline int linfer_backend_supports_fmt(const LinferBackendVtable *vt, uint32_t fmt_tag) {
    if (!vt || fmt_tag > 7u) return 0;
    return (vt->caps.quant_mask & (1u << fmt_tag)) != 0u;
}

/* Dense GEMM and expert priority. The CPU is last and takes every format. AMX and ANE
   have no dense kernel here (gemm == NULL) and are skipped. */
static const LinferBackendKind linfer_gemm_order[LINFER_BACKEND_COUNT] = {
    LINFER_BACKEND_METAL_VULKAN, LINFER_BACKEND_CDSP, LINFER_BACKEND_CUDA,
    LINFER_BACKEND_ANE, LINFER_BACKEND_AMX, LINFER_BACKEND_CPU
};

/* Run the first backend that takes `d` and return it with its result in *rc.
   NULL means that no backend took the work. */
static inline const LinferBackendVtable *linfer_backend_dispatch_gemm(const LinferGemmDesc *d, int *rc) {
    for (unsigned i = 0; i < LINFER_BACKEND_COUNT; ++i) {
        const LinferBackendVtable *vt = linfer_backend_get(linfer_gemm_order[i]);
        if (vt && vt->gemm && linfer_backend_supports_fmt(vt, d->fmt_tag) && vt->available() && vt->gemm(d, rc))
            return vt;
    }
    return NULL;
}

/* Expert backends are requested per call, so available() is not consulted: a
   requested device that is missing must fail in its own entry, not run on the CPU. */
static inline const LinferBackendVtable *linfer_backend_dispatch_moe(const LinferMoeDesc *d, int *rc) {
    for (unsigned i = 0; i < LINFER_BACKEND_COUNT; ++i) {
        const LinferBackendVtable *vt = linfer_backend_get(linfer_gemm_order[i]);
        if (vt && vt->moe && linfer_backend_supports_fmt(vt, d->fmt_tag) && vt->moe(d, rc)) return vt;
    }
    return NULL;
}

#endif
