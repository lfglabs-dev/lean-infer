#define _GNU_SOURCE
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "../c/linfer_host_shim.c"

int main(void) {
    pthread_once(&g_gemm_once, gemm_init_once);
    assert(linfer_backend_registered_count() == LINFER_BACKEND_COUNT);
    const LinferBackendVtable *cpu = linfer_backend_get(LINFER_BACKEND_CPU);
    const LinferBackendVtable *cdsp = linfer_backend_get(LINFER_BACKEND_CDSP);
    const LinferBackendVtable *cuda = linfer_backend_get(LINFER_BACKEND_CUDA);
    const LinferBackendVtable *amx = linfer_backend_get(LINFER_BACKEND_AMX);
    const LinferBackendVtable *ane = linfer_backend_get(LINFER_BACKEND_ANE);
    const LinferBackendVtable *gpu = linfer_backend_get(LINFER_BACKEND_METAL_VULKAN);
    assert(cpu && cdsp && cuda && amx && ane && gpu);
    assert(cpu->available() == 1);
    assert(cdsp->caps.m_threshold == 4u && (cdsp->caps.flags & LINFER_BFLAG_PERSISTENT_VA));
    assert(ane->caps.m_threshold == 16u && ane->caps.dma_granularity_bytes == 16384u);
    assert(linfer_backend_supports_fmt(cpu, 0u) && !linfer_backend_supports_fmt(cpu, 4u) &&
           linfer_backend_supports_fmt(cpu, 5u) && linfer_backend_supports_fmt(cpu, 6u));
    assert(linfer_backend_supports_fmt(cdsp, 0u) && !linfer_backend_supports_fmt(cdsp, 4u) &&
           !linfer_backend_supports_fmt(cdsp, 5u) && !linfer_backend_supports_fmt(cdsp, 6u));
    assert(linfer_backend_supports_fmt(ane, 2u) && !linfer_backend_supports_fmt(ane, 0u) &&
           !linfer_backend_supports_fmt(ane, 4u) && linfer_backend_supports_fmt(ane, 5u) &&
           !linfer_backend_supports_fmt(ane, 6u));
    LinferBackendVtable bad_vt = *cpu;
    bad_vt.available = NULL;
    assert(linfer_backend_register(&bad_vt) == -1);
    assert(linfer_backend_get(LINFER_BACKEND_COUNT) == NULL);
    puts("backend vtable registry PASS count=6");
    return 0;
}
