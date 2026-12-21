#ifndef LINFER_BACKEND_GPU_H
#define LINFER_BACKEND_GPU_H

#include "linfer_backend.h"

/* Unified-memory Metal / Vulkan compute dense projection plugin hook. */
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
