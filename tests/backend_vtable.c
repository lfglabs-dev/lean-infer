#define _GNU_SOURCE
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "../c/linfer_host_shim.c"

static int calls[LINFER_BACKEND_COUNT], reply[LINFER_BACKEND_COUNT];
static int yes(void) { return 1; }
static int no(void) { return 0; }
static int fake_gpu(const LinferGemmDesc *d) { (void)d; ++calls[LINFER_BACKEND_METAL_VULKAN]; return reply[LINFER_BACKEND_METAL_VULKAN]; }
static int fake_cdsp(const LinferGemmDesc *d) { (void)d; ++calls[LINFER_BACKEND_CDSP]; return reply[LINFER_BACKEND_CDSP]; }
static int fake_cpu(const LinferGemmDesc *d) { (void)d; ++calls[LINFER_BACKEND_CPU]; return reply[LINFER_BACKEND_CPU]; }

static void dispatch_contract(void) {
    const LinferBackendVtable *saved[LINFER_BACKEND_COUNT], *used;
    memcpy(saved, g_linfer_backends, sizeof saved);
    memset(g_linfer_backends, 0, sizeof g_linfer_backends);
    LinferGemmDesc d = { .fmt_tag = 1u };
    assert(linfer_backend_dispatch_gemm(&d, &used) == LINFER_GEMM_DECLINED && !used);
    LinferBackendVtable gpu = *saved[LINFER_BACKEND_METAL_VULKAN], cdsp = *saved[LINFER_BACKEND_CDSP],
                        cpu = *saved[LINFER_BACKEND_CPU];
    gpu.available = cdsp.available = cpu.available = yes;
    gpu.gemm = fake_gpu; cdsp.gemm = fake_cdsp; cpu.gemm = fake_cpu;
    assert(!linfer_backend_register(&gpu) && !linfer_backend_register(&cdsp) && !linfer_backend_register(&cpu));
    /* A decline moves on, success stops. */
    reply[LINFER_BACKEND_METAL_VULKAN] = LINFER_GEMM_DECLINED;
    assert(linfer_backend_dispatch_gemm(&d, &used) == 0 && used == &cdsp);
    assert(calls[LINFER_BACKEND_METAL_VULKAN] == 1 && calls[LINFER_BACKEND_CDSP] == 1 && !calls[LINFER_BACKEND_CPU]);
    /* A hard failure stops and never reaches the CPU. */
    reply[LINFER_BACKEND_CDSP] = EIO;
    assert(linfer_backend_dispatch_gemm(&d, &used) == EIO && used == &cdsp && !calls[LINFER_BACKEND_CPU]);
    /* Unavailable backends and unsupported formats are never called. */
    int seen = calls[LINFER_BACKEND_CDSP];
    cdsp.available = no;
    assert(linfer_backend_dispatch_gemm(&d, &used) == 0 && used == &cpu);
    cdsp.available = yes;
    d.fmt_tag = 5u;
    assert(linfer_backend_dispatch_gemm(&d, &used) == 0 && used == &cpu);
    assert(calls[LINFER_BACKEND_CDSP] == seen);
    memcpy(g_linfer_backends, saved, sizeof saved);
    /* Every backend appears exactly once in the priority order. */
    unsigned mask = 0;
    for (unsigned i = 0; i < LINFER_BACKEND_COUNT; ++i) mask |= 1u << linfer_gemm_order[i];
    assert(mask == (1u << LINFER_BACKEND_COUNT) - 1u);
    assert(linfer_gemm_order[LINFER_BACKEND_COUNT - 1] == LINFER_BACKEND_CPU);
}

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
    assert(cpu->gemm && cdsp->gemm && gpu->gemm && !amx->gemm && !ane->gemm);
#ifdef LINFER_ENABLE_CUDA
    assert(cuda->gemm);
#else
    assert(!cuda->gemm);
#endif
    dispatch_contract();
    puts("backend vtable registry and dispatch PASS count=6");
    return 0;
}
