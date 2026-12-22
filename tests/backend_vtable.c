#define _GNU_SOURCE
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "../c/linfer_host_shim.c"

static int calls[LINFER_BACKEND_COUNT], takes[LINFER_BACKEND_COUNT], result[LINFER_BACKEND_COUNT];
static int yes(void) { return 1; }
static int no(void) { return 0; }
#define FAKE(name, kind) static int name(const LinferGemmDesc *d, int *rc) { \
    (void)d; ++calls[kind]; if (!takes[kind]) return 0; *rc = result[kind]; return 1; }
FAKE(fake_cpu, LINFER_BACKEND_CPU)
FAKE(fake_cdsp, LINFER_BACKEND_CDSP)
FAKE(fake_cuda, LINFER_BACKEND_CUDA)
FAKE(fake_amx, LINFER_BACKEND_AMX)
FAKE(fake_ane, LINFER_BACKEND_ANE)
FAKE(fake_gpu, LINFER_BACKEND_METAL_VULKAN)

static int moe_calls[LINFER_BACKEND_COUNT];
#define FAKE_MOE(name, kind) static int name(const LinferMoeDesc *d, int *rc) { \
    (void)d; ++moe_calls[kind]; if (!takes[kind]) return 0; *rc = result[kind]; return 1; }
FAKE_MOE(moe_cpu, LINFER_BACKEND_CPU)
FAKE_MOE(moe_cdsp, LINFER_BACKEND_CDSP)
FAKE_MOE(moe_cuda, LINFER_BACKEND_CUDA)

/* CDSP, then CUDA, then the CPU. A requested device that is missing must fail. */
static void moe_contract(void) {
    const LinferBackendKind want[] = { LINFER_BACKEND_CDSP, LINFER_BACKEND_CUDA, LINFER_BACKEND_CPU };
    int (*fakes[])(const LinferMoeDesc *, int *) = { moe_cdsp, moe_cuda, moe_cpu };
    const LinferBackendVtable *saved[LINFER_BACKEND_COUNT];
    LinferBackendVtable vt[3];
    memcpy(saved, g_linfer_backends, sizeof saved);
    memset(g_linfer_backends, 0, sizeof g_linfer_backends);
    LinferMoeDesc d = { .fmt_tag = 1u };
    int rc = -7;
    assert(!linfer_backend_dispatch_moe(&d, &rc) && rc == -7);
    for (int i = 0; i < 3; ++i) {
        vt[i] = *saved[want[i]];
        vt[i].available = no;
        vt[i].moe = fakes[i];
        assert(!linfer_backend_register(&vt[i]));
    }
    memset(result, 0, sizeof result);
    for (int i = 0; i < 3; ++i) {
        memset(moe_calls, 0, sizeof moe_calls);
        memset(takes, 0, sizeof takes);
        takes[want[i]] = 1;
        assert(linfer_backend_dispatch_moe(&d, &rc) == &vt[i] && rc == 0);
        for (int j = 0; j < 3; ++j) assert(moe_calls[want[j]] == (j <= i));
    }
    for (int i = 0; i < 2; ++i) {
        memset(moe_calls, 0, sizeof moe_calls);
        memset(takes, 0, sizeof takes);
        takes[want[i]] = takes[LINFER_BACKEND_CPU] = 1;
        result[want[i]] = ENODEV;
        assert(linfer_backend_dispatch_moe(&d, &rc) == &vt[i] && rc == ENODEV);
        assert(!moe_calls[LINFER_BACKEND_CPU]);
        result[want[i]] = 0;
    }
    memcpy(g_linfer_backends, saved, sizeof saved);
}

static void dispatch_contract(void) {
    int (*fakes[])(const LinferGemmDesc *, int *) = { fake_cpu, fake_cdsp, fake_cuda, fake_amx, fake_ane, fake_gpu };
    const LinferBackendKind want[] = { LINFER_BACKEND_METAL_VULKAN, LINFER_BACKEND_CDSP, LINFER_BACKEND_CUDA,
                                       LINFER_BACKEND_ANE, LINFER_BACKEND_AMX, LINFER_BACKEND_CPU };
    const LinferBackendVtable *saved[LINFER_BACKEND_COUNT];
    LinferBackendVtable vt[LINFER_BACKEND_COUNT];
    memcpy(saved, g_linfer_backends, sizeof saved);
    memset(g_linfer_backends, 0, sizeof g_linfer_backends);
    LinferGemmDesc d = { .fmt_tag = 2u };
    int rc = -7;
    assert(!linfer_backend_dispatch_gemm(&d, &rc) && rc == -7);
    for (int k = 0; k < LINFER_BACKEND_COUNT; ++k) {
        vt[k] = *saved[k];
        vt[k].available = yes;
        vt[k].gemm = fakes[k];
        assert(!linfer_backend_register(&vt[k]));
    }
    /* Each decline hands over to the next backend in this exact order. */
    for (int i = 0; i < LINFER_BACKEND_COUNT; ++i) {
        memset(calls, 0, sizeof calls);
        memset(takes, 0, sizeof takes);
        takes[want[i]] = 1;
        assert(linfer_backend_dispatch_gemm(&d, &rc) == &vt[want[i]] && rc == 0);
        for (int j = 0; j < LINFER_BACKEND_COUNT; ++j) assert(calls[want[j]] == (j <= i));
    }
    /* Any error value ends dispatch and never reaches the CPU. */
    const int codes[] = { EIO, -1, 0x4c494e46, 1 };
    for (unsigned i = 0; i < sizeof codes / sizeof *codes; ++i) {
        memset(calls, 0, sizeof calls);
        memset(takes, 0, sizeof takes);
        takes[LINFER_BACKEND_CDSP] = takes[LINFER_BACKEND_CPU] = 1;
        result[LINFER_BACKEND_CDSP] = codes[i];
        assert(linfer_backend_dispatch_gemm(&d, &rc) == &vt[LINFER_BACKEND_CDSP] && rc == codes[i]);
        assert(!calls[LINFER_BACKEND_CPU]);
    }
    /* Unavailable backends and unsupported formats are never called. */
    memset(calls, 0, sizeof calls);
    vt[LINFER_BACKEND_CDSP].available = no;
    assert(linfer_backend_dispatch_gemm(&d, &rc) == &vt[LINFER_BACKEND_CPU]);
    vt[LINFER_BACKEND_CDSP].available = yes;
    d.fmt_tag = 5u;
    assert(linfer_backend_dispatch_gemm(&d, &rc) == &vt[LINFER_BACKEND_CPU] && rc == 0);
    assert(!calls[LINFER_BACKEND_CDSP]);
    memcpy(g_linfer_backends, saved, sizeof saved);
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
    assert(cpu->moe && cdsp->moe && !amx->moe && !ane->moe && !gpu->moe);
    dispatch_contract();
    moe_contract();
    puts("backend vtable registry and dispatch PASS count=6");
    return 0;
}
