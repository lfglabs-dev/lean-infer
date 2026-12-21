#ifndef LINFER_BACKEND_ANE_H
#define LINFER_BACKEND_ANE_H

#include "linfer_backend.h"

/* Opt-in Apple ANE Linux /dev/accel/accel* ioctl plugin hook (-DLINFER_ENABLE_ANE). */
static int linfer_ane_plugin_available(void) {
#ifdef LINFER_ENABLE_ANE
    const char *env = getenv("LINFER_ANE_DEV");
    return env && env[0] == '/';
#else
    return 0;
#endif
}

static const LinferBackendVtable g_linfer_backend_ane = {
    .caps = {
        .kind                  = LINFER_BACKEND_ANE,
        .name                  = "apple-ane-accel",
        .sram_budget_bytes     = 8ULL * 1024ULL * 1024ULL,
        .tile_align_bytes      = 64u,
        .dma_granularity_bytes = 16384u,
        .m_threshold           = 16u,
        .quant_mask            = LINFER_QMASK_HQ4 | LINFER_QMASK_HQ8 | LINFER_QMASK_BF16,
        .flags                 = LINFER_BFLAG_UNIFIED_MEM | LINFER_BFLAG_CHUNKED_PREFILL,
    },
    .available = linfer_ane_plugin_available,
    .gemm      = NULL,
};

#endif
