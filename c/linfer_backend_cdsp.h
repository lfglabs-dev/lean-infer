#ifndef LINFER_BACKEND_CDSP_H
#define LINFER_BACKEND_CDSP_H

#include "linfer_backend.h"

/* Defined in linfer_host_shim.c next to the FastRPC session. */
static int linfer_cdsp_gemm(const LinferGemmDesc *d, int *rc);
static int linfer_cdsp_moe(const LinferMoeDesc *d, int *rc);

static int linfer_cdsp_plugin_available(void) {
    return __atomic_load_n(&g_cdsp, __ATOMIC_ACQUIRE) != NULL;
}

static const LinferBackendVtable g_linfer_backend_cdsp = {
    .caps = {
        .kind                  = LINFER_BACKEND_CDSP,
        .name                  = "cdsp-hexagon-v79",
        .sram_budget_bytes     = 8ULL * 1024ULL * 1024ULL,
        .tile_align_bytes      = 128u,
        .dma_granularity_bytes = 4096u,
        .m_threshold           = 4u,
        .quant_mask            = LINFER_QMASK_HQ2 | LINFER_QMASK_HQ3 | LINFER_QMASK_HQ4 | LINFER_QMASK_HQ8,
        .flags                 = LINFER_BFLAG_PERSISTENT_VA,
    },
    .available = linfer_cdsp_plugin_available,
    .gemm      = linfer_cdsp_gemm,
    .moe       = linfer_cdsp_moe,
};

#endif
