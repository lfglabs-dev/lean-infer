#ifndef LINFER_BACKEND_CUDA_H
#define LINFER_BACKEND_CUDA_H

#include "linfer_backend.h"

#ifdef LINFER_ENABLE_CUDA
/* Defined in linfer_host_shim.c next to the bank pager. */
static int linfer_cuda_gemm(const LinferGemmDesc *d, int *rc);
static int linfer_cuda_moe(const LinferMoeDesc *d, int *rc);
#endif

static int linfer_cuda_plugin_available(void) {
#ifdef LINFER_ENABLE_CUDA
    /* Set means requested. cuda_budget rejects an empty, zero or malformed value,
       which must surface as an error instead of a CPU run. */
    return getenv("LINFER_CUDA_MIB") != NULL;
#else
    return 0;
#endif
}

static const LinferBackendVtable g_linfer_backend_cuda = {
    .caps = {
        .kind                  = LINFER_BACKEND_CUDA,
        .name                  = "cuda-ptx8",
        .sram_budget_bytes     = 128ULL * 1024ULL,
        .tile_align_bytes      = 128u,
        .dma_granularity_bytes = 4096u,
        .m_threshold           = 1u,
        .quant_mask            = LINFER_QMASK_ALL | LINFER_QMASK_NVFP4,
        .flags                 = LINFER_BFLAG_PERSISTENT_VA | LINFER_BFLAG_UNIFIED_MEM,
    },
    .available = linfer_cuda_plugin_available,
#ifdef LINFER_ENABLE_CUDA
    .gemm      = linfer_cuda_gemm,
    .moe       = linfer_cuda_moe,
#else
    .gemm      = NULL,
#endif
};

#endif
