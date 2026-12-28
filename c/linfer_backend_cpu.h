#ifndef LINFER_BACKEND_CPU_H
#define LINFER_BACKEND_CPU_H

#include "linfer_backend.h"

/* Defined in linfer_host_shim.c next to the ARM/x86 row kernels. */
static int linfer_cpu_gemm(const LinferGemmDesc *d, int *rc);
static int linfer_cpu_moe(const LinferMoeDesc *d, int *rc);

static int linfer_cpu_available(void) { return 1; }

static const LinferBackendVtable g_linfer_backend_cpu = {
    .caps = {
        .kind                  = LINFER_BACKEND_CPU,
        .name                  = "cpu-arm64-host",
        .sram_budget_bytes     = 8ULL * 1024ULL * 1024ULL,
        .tile_align_bytes      = 64u,
        .dma_granularity_bytes = 4096u,
        .m_threshold           = 1u,
        .quant_mask            = LINFER_QMASK_ALL | LINFER_QMASK_NVFP4,
        .flags                 = LINFER_BFLAG_UNIFIED_MEM,
    },
    .available = linfer_cpu_available,
    .gemm      = linfer_cpu_gemm,
    .moe       = linfer_cpu_moe,
};

#endif
