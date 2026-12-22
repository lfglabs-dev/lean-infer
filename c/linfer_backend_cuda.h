#ifndef LINFER_BACKEND_CUDA_H
#define LINFER_BACKEND_CUDA_H

#include "linfer_backend.h"

#ifdef LINFER_ENABLE_CUDA
/* Defined in linfer_host_shim.c next to the bank pager. */
static int linfer_cuda_gemm(const LinferGemmDesc *d);
#endif

static int linfer_cuda_plugin_available(void) {
#ifdef LINFER_ENABLE_CUDA
    const char *env = getenv("LINFER_CUDA_MIB");
    return env && env[0] && strcmp(env, "0") != 0;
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
        .quant_mask            = LINFER_QMASK_ALL,
        .flags                 = LINFER_BFLAG_PERSISTENT_VA | LINFER_BFLAG_UNIFIED_MEM,
    },
    .available = linfer_cuda_plugin_available,
#ifdef LINFER_ENABLE_CUDA
    .gemm      = linfer_cuda_gemm,
#else
    .gemm      = NULL,
#endif
};

#endif
