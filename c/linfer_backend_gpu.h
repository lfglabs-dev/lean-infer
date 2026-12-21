#ifndef LINFER_BACKEND_GPU_H
#define LINFER_BACKEND_GPU_H

#include "linfer_backend.h"

/* Unified-memory Apple Metal 3.0 / Linux Vulkan compute (Honeykrisp / MoltenVK)
   dense projection plugin hook. Line + FNV-1a-64 locked in TRUSTED.md. */

typedef struct {
    uint32_t use_vulkan;
    uint32_t tile_m;
    uint32_t tile_n;
    uint32_t tile_k;
    uint32_t shared_mem_bytes;
} LinferGpuUnifiedSpec;

static inline int linfer_gpu_unified_dense_eligible(const LinferGpuUnifiedSpec *spec,
                                                    uint32_t rows, uint32_t cols,
                                                    uint32_t fmt_tag) {
    if (!spec || !rows || !cols || (rows & 63u) || (cols & 63u)) return 0;
    if (spec->shared_mem_bytes > 32u * 1024u) return 0;
    uint32_t mask = LINFER_QMASK_HQ4 | LINFER_QMASK_HQ8 | LINFER_QMASK_BF16 | LINFER_QMASK_F32;
    return fmt_tag <= 6u && ((mask & (1u << fmt_tag)) != 0u);
}

static int linfer_gpu_plugin_available(void) {
#if defined(LINFER_ENABLE_METAL) || defined(LINFER_ENABLE_VULKAN)
    return 1;
#else
    return 0;
#endif
}

static const LinferBackendVtable g_linfer_backend_gpu = {
    .caps = {
        .kind                  = LINFER_BACKEND_METAL_VULKAN,
        .name                  = "metal-vulkan-unified",
        .sram_budget_bytes     = 32ULL * 1024ULL,
        .tile_align_bytes      = 128u,
        .dma_granularity_bytes = 4096u,
        .m_threshold           = 1u,
        .quant_mask            = LINFER_QMASK_HQ4 | LINFER_QMASK_HQ8 | LINFER_QMASK_BF16 | LINFER_QMASK_F32,
        .flags                 = LINFER_BFLAG_UNIFIED_MEM,
    },
    .available = linfer_gpu_plugin_available,
    .gemm      = NULL,
};

#endif
