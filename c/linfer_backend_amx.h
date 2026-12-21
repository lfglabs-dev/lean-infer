#ifndef LINFER_BACKEND_AMX_H
#define LINFER_BACKEND_AMX_H

#include "linfer_backend.h"

/* Apple Silicon AMX tile GEMM plugin hook (fleshed out with AMX/I8MM kernels in PR 3). */
static int linfer_amx_plugin_available(void) {
#if defined(__aarch64__) && defined(LINFER_ENABLE_AMX)
    return 1;
#else
    return 0;
#endif
}

static const LinferBackendVtable g_linfer_backend_amx = {
    .caps = {
        .kind                  = LINFER_BACKEND_AMX,
        .name                  = "apple-amx",
        .sram_budget_bytes     = 4ULL * 1024ULL * 1024ULL,
        .tile_align_bytes      = 64u,
        .dma_granularity_bytes = 4096u,
        .m_threshold           = 1u,
        .quant_mask            = LINFER_QMASK_ALL,
        .flags                 = LINFER_BFLAG_UNIFIED_MEM,
    },
    .available = linfer_amx_plugin_available,
    .gemm      = NULL,
};

#endif
